/*
 * Cinder: formats/gguf/config_parse_hybrid.cpp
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

int parse_gguf_hybrid_and_encoder(const GgufFile &g, const std::string &p, bool is_hybrid_arch,
                                  bool has_linear, uint32_t first_linear_layer, bool has_mamba2,
                                  uint32_t first_mamba2_layer, uint32_t first_moe_layer,
                                  bool has_output_weight, ModelConfig &out, std::string *err)
{
	auto find_tensor = [&](const std::string &k) { return g.find_tensor(k); };
	auto find_meta = [&](const std::string &k) { return g.find_meta(k); };
	auto get_string = [&](const std::string &k, std::string &v) { return g.get_string(k, v); };
	auto get_u32 = [&](const std::string &k, uint32_t &v) { return g.get_u32(k, v); };
	auto get_i32 = [&](const std::string &k, int32_t &v) { return g.get_i32(k, v); };
	auto get_f32 = [&](const std::string &k, float &v) { return g.get_f32(k, v); };
	auto get_bool = [&](const std::string &k, bool &v) { return g.get_bool(k, v); };
	auto get_u32_array = [&](const std::string &k, std::vector<uint32_t> &v) {
		return g.get_u32_array(k, v);
	};
	auto get_f32_array = [&](const std::string &k, std::vector<float> &v) {
		return g.get_f32_array(k, v);
	};
	auto get_u64_array = [&](const std::string &k, std::vector<uint64_t> &v) {
		return g.get_u64_array(k, v);
	};
	auto materialize_tensor = [&](const TensorView &tv, std::vector<uint8_t> &sc,
	                              const uint8_t **ptr, size_t *nb, std::string *e) {
		return g.materialize_tensor(tv, sc, ptr, nb, e);
	};
	(void)find_tensor;
	(void)find_meta;
	(void)get_string;
	(void)get_u32;
	(void)get_i32;
	(void)get_f32;
	(void)get_bool;
	(void)get_u32_array;
	(void)get_f32_array;
	(void)get_u64_array;
	(void)materialize_tensor;

	/* Parse Qwen3.5 / Qwen3.6 / Qwen3.8 Gated DeltaNet SSM fields with tensor fallback. */
	out.ssm_gate_sigmoid = (out.arch == ArchKind::Qwen4Exp);
	if (is_hybrid_arch || has_linear) {
		std::string lin_blk = "blk." + std::to_string(first_linear_layer) + ".";
		const TensorView *conv_w =
			has_linear ? find_tensor(lin_blk + "ssm_conv1d.weight") : nullptr;
		const TensorView *qkv_w =
			has_linear ? find_tensor(lin_blk + "attn_qkv.weight") : nullptr;
		const TensorView *gate_w =
			has_linear ? find_tensor(lin_blk + "attn_gate.weight") : nullptr;
		const TensorView *out_w =
			has_linear ? find_tensor(lin_blk + "ssm_out.weight") : nullptr;
		const TensorView *ssm_a = has_linear ? find_tensor(lin_blk + "ssm_a") : nullptr;

		out.ssm_conv_kernel = 4;
		if (!get_u32(p + "ssm.conv_kernel", out.ssm_conv_kernel) && conv_w) {
			if (conv_w->dims[0] > std::numeric_limits<uint32_t>::max()) {
				set_err(err, "ssm_conv1d.weight dims[0] "
				             "overflows uint32_t");
				return -EOVERFLOW;
			}
			out.ssm_conv_kernel = static_cast<uint32_t>(conv_w->dims[0]);
		}

		get_u32(p + "ssm.state_size", out.ssm_key_dim);
		get_u32(p + "ssm.group_count", out.ssm_key_heads);
		get_u32(p + "ssm.time_step_rank", out.ssm_val_heads);
		get_u32(p + "ssm.inner_size", out.ssm_inner_dim);

		if (out.ssm_val_heads == 0 && ssm_a &&
		    ssm_a->dims[0] <= std::numeric_limits<uint32_t>::max()) {
			out.ssm_val_heads = static_cast<uint32_t>(ssm_a->dims[0]);
		}

		if (out.ssm_inner_dim == 0) {
			if (out_w && out_w->dims[0] <= std::numeric_limits<uint32_t>::max())
				out.ssm_inner_dim = static_cast<uint32_t>(out_w->dims[0]);
			else if (gate_w && gate_w->ndims >= 2 &&
			         gate_w->dims[1] <= std::numeric_limits<uint32_t>::max())
				out.ssm_inner_dim = static_cast<uint32_t>(gate_w->dims[1]);
		}

		uint32_t qkv_from_tensor = 0;
		if (qkv_w && qkv_w->ndims >= 2 &&
		    qkv_w->dims[1] <= std::numeric_limits<uint32_t>::max()) {
			qkv_from_tensor = static_cast<uint32_t>(qkv_w->dims[1]);
		} else if (conv_w && conv_w->ndims >= 2 &&
		           conv_w->dims[1] <= std::numeric_limits<uint32_t>::max()) {
			qkv_from_tensor = static_cast<uint32_t>(conv_w->dims[1]);
		}

		if (out.ssm_val_heads > 0 && out.ssm_inner_dim > 0)
			out.ssm_val_dim = out.ssm_inner_dim / out.ssm_val_heads;

		if (qkv_from_tensor > out.ssm_inner_dim) {
			const uint64_t qk_total =
				static_cast<uint64_t>(qkv_from_tensor - out.ssm_inner_dim);
			if (out.ssm_key_dim == 0 && out.ssm_key_heads > 0) {
				const uint64_t denom =
					2ull * static_cast<uint64_t>(out.ssm_key_heads);
				if ((qk_total % denom) == 0) {
					const uint64_t q = qk_total / denom;
					if (q <= std::numeric_limits<uint32_t>::max())
						out.ssm_key_dim = static_cast<uint32_t>(q);
				}
			} else if (out.ssm_key_heads == 0 && out.ssm_key_dim > 0) {
				const uint64_t denom =
					2ull * static_cast<uint64_t>(out.ssm_key_dim);
				if ((qk_total % denom) == 0) {
					const uint64_t q = qk_total / denom;
					if (q <= std::numeric_limits<uint32_t>::max())
						out.ssm_key_heads = static_cast<uint32_t>(q);
				}
			} else if (out.ssm_key_heads == 0 && out.ssm_key_dim == 0 &&
			           out.ssm_val_dim > 0) {
				const uint64_t denom =
					2ull * static_cast<uint64_t>(out.ssm_val_dim);
				if ((qk_total % denom) == 0) {
					const uint64_t q = qk_total / denom;
					if (q <= std::numeric_limits<uint32_t>::max()) {
						out.ssm_key_dim = out.ssm_val_dim;
						out.ssm_key_heads = static_cast<uint32_t>(q);
					}
				}
			}
		}

		uint64_t kh_kd = 0;
		uint64_t qkv_calc = 0;
		if (__builtin_mul_overflow(static_cast<uint64_t>(out.ssm_key_heads),
		                           static_cast<uint64_t>(out.ssm_key_dim), &kh_kd) ||
		    __builtin_mul_overflow(2ull, kh_kd, &qkv_calc) ||
		    __builtin_add_overflow(qkv_calc, static_cast<uint64_t>(out.ssm_inner_dim),
		                           &qkv_calc) ||
		    qkv_calc > std::numeric_limits<uint32_t>::max()) {
			set_err(err, "computed ssm_qkv_dim overflows uint32_t");
			return -EOVERFLOW;
		}
		out.ssm_qkv_dim = static_cast<uint32_t>(qkv_calc);
		if (out.ssm_qkv_dim == 0 && qkv_from_tensor > 0)
			out.ssm_qkv_dim = qkv_from_tensor;

		if (qkv_from_tensor > 0 && out.ssm_qkv_dim != qkv_from_tensor) {
			set_err(err, "ssm_qkv_dim (" + std::to_string(out.ssm_qkv_dim) +
			                     ") does not match "
			                     "linear-attention tensor dim (" +
			                     std::to_string(qkv_from_tensor) + ")");
			return -EINVAL;
		}
		if (ssm_a && out.ssm_val_heads > 0 && ssm_a->nelements() != out.ssm_val_heads) {
			set_err(err, "ssm_val_heads (" + std::to_string(out.ssm_val_heads) +
			                     ") does not match ssm_a element "
			                     "count (" +
			                     std::to_string(ssm_a->nelements()) + ")");
			return -EINVAL;
		}
	}

	/* Parse Mamba-2 SSM geometry (Nemotron-H, Granite 4.0 Hybrid, Bamba). */
	if (has_mamba2) {
		const std::string m2_blk = "blk." + std::to_string(first_mamba2_layer) + ".";
		const TensorView *conv_w = find_tensor(m2_blk + "ssm_conv1d.weight");
		const TensorView *out_w = find_tensor(m2_blk + "ssm_out.weight");
		const TensorView *ssm_a = find_tensor(m2_blk + "ssm_a");
		const TensorView *snorm = find_tensor(m2_blk + "ssm_norm.weight");

		out.ssm_conv_kernel = 4u;
		if (!get_u32(p + "ssm.conv_kernel", out.ssm_conv_kernel) && conv_w &&
		    conv_w->dims[0] <= std::numeric_limits<uint32_t>::max())
			out.ssm_conv_kernel = static_cast<uint32_t>(conv_w->dims[0]);

		get_u32(p + "ssm.state_size", out.ssm_key_dim);
		get_u32(p + "ssm.group_count", out.ssm_key_heads);
		get_u32(p + "ssm.time_step_rank", out.ssm_val_heads);
		get_u32(p + "ssm.inner_size", out.ssm_inner_dim);
		get_f32(p + "ssm.norm_epsilon", out.ssm_norm_eps);

		if (out.ssm_val_heads == 0u && ssm_a &&
		    ssm_a->nelements() <= std::numeric_limits<uint32_t>::max())
			out.ssm_val_heads = static_cast<uint32_t>(ssm_a->nelements());
		if (out.ssm_inner_dim == 0u && out_w &&
		    out_w->dims[0] <= std::numeric_limits<uint32_t>::max())
			out.ssm_inner_dim = static_cast<uint32_t>(out_w->dims[0]);
		if (out.ssm_key_heads == 0u)
			out.ssm_key_heads = 1u;
		if (out.ssm_val_heads > 0u && out.ssm_inner_dim > 0u)
			out.ssm_val_dim = out.ssm_inner_dim / out.ssm_val_heads;

		uint64_t kh_kd = 0u;
		uint64_t conv64 = 0u;
		if (__builtin_mul_overflow(static_cast<uint64_t>(out.ssm_key_heads),
		                           static_cast<uint64_t>(out.ssm_key_dim), &kh_kd) ||
		    __builtin_mul_overflow(2ull, kh_kd, &conv64) ||
		    __builtin_add_overflow(conv64, static_cast<uint64_t>(out.ssm_inner_dim),
		                           &conv64) ||
		    conv64 > std::numeric_limits<uint32_t>::max()) {
			set_err(err, "computed Mamba-2 conv_dim overflows "
			             "uint32_t");
			return -EOVERFLOW;
		}
		out.ssm_qkv_dim = static_cast<uint32_t>(conv64);

		if (snorm && snorm->ndims >= 2u && snorm->dims[1] > 0u &&
		    snorm->dims[1] <= std::numeric_limits<uint32_t>::max()) {
			out.ssm_norm_groups = static_cast<uint32_t>(snorm->dims[1]);
		} else {
			out.ssm_norm_groups =
				(out.arch == ArchKind::NemotronH) ? out.ssm_key_heads : 1u;
		}

		if (out.ssm_val_heads == 0u || out.ssm_val_dim == 0u || out.ssm_key_dim == 0u ||
		    out.ssm_key_heads == 0u || out.ssm_conv_kernel == 0u ||
		    (out.ssm_val_heads % out.ssm_key_heads) != 0u ||
		    static_cast<uint64_t>(out.ssm_val_heads) * out.ssm_val_dim !=
		            out.ssm_inner_dim) {
			set_err(err, "invalid or incomplete Mamba-2 SSM "
			             "dimensions in GGUF");
			return -EINVAL;
		}
	}

	/* Low-rank Hyper-Connections (qwen4exp mHC) */
	out.hc_mult = 1u;
	get_u32(p + "hyper_connection.count", out.hc_mult);
	if (!get_u32(p + "hyper_connection.low_rank", out.hc_low_rank)) {
		if (const TensorView *hc_down = find_tensor("blk.0.hc_attn_down.weight");
		    hc_down && hc_down->ndims >= 2 &&
		    hc_down->dims[1] <= std::numeric_limits<uint32_t>::max()) {
			out.hc_low_rank = static_cast<uint32_t>(hc_down->dims[1]);
		}
	}

	/* Sparse Indexer Attention (qwen4exp QSA) */
	get_u32(p + "attention.indexer.head_count", out.indexer_n_heads);
	get_u32(p + "attention.indexer.key_length", out.indexer_head_dim);
	get_u32(p + "attention.indexer.top_k", out.indexer_top_k);
	if (get_u32_array(p + "attention.compress_ratios", out.compress_ratios)) {
		for (uint32_t ratio : out.compress_ratios) {
			if (ratio > 0u) {
				out.indexer_kpool = ratio;
				break;
			}
		}
	}

	/* Per-Layer N-Gram Hash Embeddings (qwen4exp PLE) */
	if (out.arch != ArchKind::Gemma4 && out.arch != ArchKind::Gemma3n &&
	    get_u32_array(p + "ple.layers", out.ple_layers) && !out.ple_layers.empty()) {
		get_u32(p + "ple.ngram_size", out.ple_ngram_size);
		get_u32(p + "ple.heads_per_ngram", out.ple_heads_per_ngram);
		constexpr uint32_t kMaxPleNgram = 64u;
		constexpr uint32_t kMaxPleHeadsPerNgram = 256u;
		constexpr uint32_t kMaxPleConvKernel = 64u;
		if (out.ple_ngram_size > kMaxPleNgram ||
		    out.ple_heads_per_ngram > kMaxPleHeadsPerNgram) {
			set_err(err, "excessive PLE "
			             "ngram_size/heads_per_ngram");
			return -EINVAL;
		}
		if (out.ple_ngram_size > 1u && out.ple_heads_per_ngram > 0u) {
			uint32_t n_heads_tmp = 0u;
			if (__builtin_mul_overflow(out.ple_ngram_size - 1u, out.ple_heads_per_ngram,
			                           &n_heads_tmp)) {
				set_err(err, "PLE head count overflow");
				return -EINVAL;
			}
			out.ple_n_heads = n_heads_tmp;
		}
		get_u32(p + "embedding_length_per_layer_input", out.ple_head_dim);
		get_u32(p + "ple.conv_kernel", out.ple_conv_kernel);
		if (out.ple_conv_kernel > kMaxPleConvKernel) {
			set_err(err, "excessive PLE conv_kernel (" +
			                     std::to_string(out.ple_conv_kernel) + ")");
			return -EINVAL;
		}
		get_i32(p + "ple.eos_token_id", out.ple_eos_token_id);
		if (!get_i32(p + "ple.image_token_id", out.ple_image_token_id)) {
			out.ple_image_token_id = out.ple_eos_token_id;
		}
		get_u64_array(p + "ple.layer_multipliers", out.ple_layer_multipliers);
		get_u32_array(p + "ple.head_offsets", out.ple_head_offsets);
		get_u32_array(p + "ple.head_vocab_sizes", out.ple_head_vocab_sizes);
	}

	if (out.is_inkling2()) {
		const int irc = parse_inkling2_params(g, p, out, err);
		if (irc != 0)
			return irc;
	}

	if (out.is_deepseek_mla()) {
		const int mrc = parse_deepseek_mla_params(g, p, first_moe_layer, out, err);
		if (mrc != 0)
			return mrc;
	}

	/* Configure bidirectional encoder / embedding / reranker GGUF metadata */
	if (out.arch == ArchKind::Bert || out.arch == ArchKind::ModernBert ||
	    out.arch == ArchKind::Gemma3) {
		EncoderParams &enc = out.encoder;
		bool causal = false;
		if (get_bool(p + "attention.causal", causal) && causal) {
			set_err(err, "causal mode is not supported for "
			             "encoder architecture '" +
			                     out.arch_name + "'");
			return -ENOTSUP;
		}
		enc.bidirectional = true;
		enc.task = ModelTask::Embedding;
		enc.normalize_embeddings = true;
		if (out.arch == ArchKind::Bert) {
			/* llama.cpp exports XLM-RoBERTa under general.architecture="bert" with a pre-sliced
			 * position_embd table (offset 0) and a SentencePiece/T5 tokenizer with <s> CLS token. */
			std::string tok_model;
			get_string("tokenizer.ggml.model", tok_model);
			bool has_s_cls = false;
			if (const GgufMetaEntry *toks = find_meta("tokenizer.ggml.tokens");
			    toks && toks->type == GgufValType::Array &&
			    toks->elem_type == GgufValType::String) {
				uint32_t cid = 0u;
				if (get_u32("tokenizer.ggml.bos_token_id", cid) &&
				    cid < toks->str_arr.size() && toks->str_arr[cid] == "<s>")
					has_s_cls = true;
				if (get_u32("tokenizer.ggml.cls_token_id", cid) &&
				    cid < toks->str_arr.size() && toks->str_arr[cid] == "<s>")
					has_s_cls = true;
			}
			const bool is_roberta =
				(tok_model != "bert" && !tok_model.empty()) || has_s_cls;
			enc.use_layer_norm = true;
			enc.norm_has_bias = true;
			enc.post_norm = true;
			enc.ffn_act = FfnActivation::GeluExact;
			enc.use_rope = false;
			enc.has_pos_embd = (find_tensor("position_embd.weight") != nullptr);
			enc.has_token_type_embd =
				(find_tensor("token_type_embd.weight") != nullptr ||
			         find_tensor("token_types.weight") != nullptr);
			enc.has_embd_norm = (find_tensor("token_embd_norm.weight") != nullptr);
			enc.is_roberta_framing = is_roberta;
			enc.pos_embd_offset =
				0u; /* llama.cpp pre-slices padding rows out of position_embd */
			enc.default_pool = EmbedPoolMode::Cls;
			out.rotary_dim = 0u;
			if (const TensorView *pe = find_tensor("position_embd.weight");
			    pe && pe->ndims >= 2u)
				enc.max_pos_embeddings = static_cast<uint32_t>(pe->dims[1]);
			const TensorView *tt = find_tensor("token_type_embd.weight");
			if (!tt)
				tt = find_tensor("token_types.weight");
			if (tt && tt->ndims >= 2u)
				enc.type_vocab_size = static_cast<uint32_t>(tt->dims[1]);
		} else if (out.arch == ArchKind::ModernBert) {
			enc.use_layer_norm = true;
			enc.norm_has_bias = false;
			enc.post_norm = false;
			enc.skip_layer0_attn_norm =
				(find_tensor("blk.0.attn_norm.weight") == nullptr);
			enc.ffn_act = FfnActivation::GeGluExact;
			enc.use_rope = true;
			enc.has_embd_norm = (find_tensor("token_embd_norm.weight") != nullptr);
			enc.swa_inclusive_half = true;
			enc.default_pool = EmbedPoolMode::Mean;
			if (!get_f32(p + "rope.freq_base_swa", out.rope_theta_local))
				get_f32(p + "rope.freq_base_local", out.rope_theta_local);
			if (out.rope_theta_local <= 0.0f)
				out.rope_theta_local = 10000.0f;
		} else if (out.arch == ArchKind::Gemma3) {
			enc.use_layer_norm = false;
			enc.norm_has_bias = false;
			enc.post_norm = false;
			enc.has_post_sublayer_norm = true;
			enc.ffn_act = FfnActivation::GeGluTanh;
			enc.use_rope = true;
			enc.swa_inclusive_half = true; /* symmetric |q - k| <= sliding_window / 2 */
			enc.embed_scale = std::sqrt(static_cast<float>(out.d_model));
			enc.default_pool = EmbedPoolMode::Mean;
			if (!get_f32(p + "rope.freq_base_swa", out.rope_theta_local))
				get_f32(p + "rope.freq_base_local", out.rope_theta_local);
			if (out.rope_theta_local <= 0.0f)
				out.rope_theta_local = 10000.0f;
		}
		uint32_t pool_t = 0u;
		if (get_u32(p + "pooling_type", pool_t)) {
			if (pool_t == 1u)
				enc.default_pool = EmbedPoolMode::Mean;
			else if (pool_t == 2u)
				enc.default_pool = EmbedPoolMode::Cls;
			else if (pool_t == 3u)
				enc.default_pool = EmbedPoolMode::LastToken;
		}
		/* Discover llama.cpp GGUF SentenceTransformers Dense layers (dense_2 / dense_3). */
		enc.st_dense_layers.clear();
		for (uint32_t d_idx : {2u, 3u}) {
			const std::string p_d = "dense_" + std::to_string(d_idx) + ".";
			const TensorView *dw = find_tensor(p_d + "weight");
			if (dw && dw->ndims >= 2u &&
			    dw->dims[0] <= std::numeric_limits<uint32_t>::max() &&
			    dw->dims[1] <= std::numeric_limits<uint32_t>::max()) {
				StDenseLayerSpec spec{};
				spec.in_features = static_cast<uint32_t>(dw->dims[0]);
				spec.out_features = static_cast<uint32_t>(dw->dims[1]);
				spec.has_bias = (find_tensor(p_d + "bias") != nullptr);
				spec.activation = StDenseActivation::Identity;
				enc.st_dense_layers.push_back(spec);
			}
		}
		const TensorView *cls_out_explicit = find_tensor("cls.output.weight");
		const TensorView *cls_base = find_tensor("cls.weight");
		const TensorView *cls_out = cls_out_explicit ? cls_out_explicit : cls_base;
		/* llama.cpp GGUF cross-encoders store the dense/pooler layer in cls.weight and out_proj in cls.output.weight. */
		const bool has_cls_pooler = (find_tensor("cls.pooler.weight") != nullptr) ||
		                            (cls_out_explicit != nullptr && cls_base != nullptr);
		const uint32_t cls_labels =
			(cls_out && cls_out->ndims >= 2u &&
		         cls_out->dims[1] <= std::numeric_limits<uint32_t>::max())
				? static_cast<uint32_t>(cls_out->dims[1])
				: 0u;
		encoder_reconcile_post_load(out, has_output_weight, has_cls_pooler,
		                            find_tensor("cls.norm.weight") != nullptr,
		                            cls_out != nullptr, cls_labels,
		                            find_tensor("position_embd.weight") != nullptr,
		                            enc.has_token_type_embd, enc.has_embd_norm);
		if (!has_output_weight)
			out.tied_embeddings = false;
	} else {
		uint32_t pool_t = 0u;
		if (get_u32(p + "pooling_type", pool_t) && pool_t > 0u) {
			if (pool_t == 4u) {
				/* llama.cpp LLAMA_POOLING_TYPE_RANK on causal models (e.g. Qwen3-Reranker). */
				if (!has_output_weight &&
				    find_tensor("cls.output.weight") != nullptr) {
					set_err(err, "causal GGUF RANK head "
					             "(cls.output.weight "
					             "without lm_head) is not "
					             "supported");
					return -ENOTSUP;
				}
				out.encoder.task = ModelTask::CausalRerank;
			} else {
				out.encoder.task = ModelTask::Embedding;
				if (pool_t == 1u)
					out.encoder.default_pool = EmbedPoolMode::Mean;
				else if (pool_t == 2u)
					out.encoder.default_pool = EmbedPoolMode::Cls;
				else if (pool_t == 3u) {
					out.encoder.default_pool = EmbedPoolMode::LastToken;
					if (out.arch == ArchKind::Qwen3)
						out.encoder.append_eos_for_embed = true;
				}
				if (!has_output_weight)
					out.tied_embeddings = false;
			}
		}
	}

	return 0;
}

} /* namespace gguf_detail */

} /* namespace cinder */
