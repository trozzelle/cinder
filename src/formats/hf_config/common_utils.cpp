/*
 * Cinder: formats/hf_config/common_utils.cpp
 */

#include "formats/hf_config/internal/hf_config_internal.h"
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cinder
{
using namespace cinder::hf_detail;

bool hf_read_file_string(const std::string &path, std::string &out)
{
	constexpr uint64_t kMaxHfConfigFileBytes = 256ULL * 1024ULL * 1024ULL;
	const int fd = ::open(path.c_str(), O_RDONLY);
	if (fd < 0)
		return false;
	struct stat st{};
	if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
	    static_cast<uint64_t>(st.st_size) > kMaxHfConfigFileBytes) {
		::close(fd);
		return false;
	}
	const size_t total = static_cast<size_t>(st.st_size);
	out.assign(total, '\0');
	size_t off = 0u;
	while (off < total) {
		const ssize_t n = ::read(fd, out.data() + off, total - off);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			::close(fd);
			out.clear();
			return false;
		}
		if (n == 0)
			break;
		off += static_cast<size_t>(n);
	}
	::close(fd);
	out.resize(off);
	return true;
}

std::string hf_join_path(const std::string &dir, const std::string &name)
{
	if (dir.empty())
		return name;
	if (dir.back() == '/')
		return dir + name;
	return dir + "/" + name;
}

std::string hf_parent_dir(const std::string &path)
{
	size_t slash = path.find_last_of('/');
	if (slash == std::string::npos)
		return ".";
	if (slash == 0)
		return "/";
	return path.substr(0, slash);
}

std::string hf_strip_prefix(const std::string &raw)
{
	std::string s = raw;
	for (;;) {
		if (starts_with(s, "language_model.")) {
			s.erase(0, std::strlen("language_model."));
			continue;
		}
		if (starts_with(s, "thinker.")) {
			s.erase(0, std::strlen("thinker."));
			continue;
		}
		if (starts_with(s, "model.")) {
			s.erase(0, std::strlen("model."));
			continue;
		}
		if (starts_with(s, "backbone.")) {
			s.erase(0, std::strlen("backbone."));
			continue;
		}
		if (starts_with(s, "bert.")) {
			s.erase(0, std::strlen("bert."));
			continue;
		}
		if (starts_with(s, "roberta.")) {
			s.erase(0, std::strlen("roberta."));
			continue;
		}
		if (starts_with(s, "xlm_roberta.")) {
			s.erase(0, std::strlen("xlm_roberta."));
			continue;
		}
		if (starts_with(s, "modernbert.")) {
			s.erase(0, std::strlen("modernbert."));
			continue;
		}
		if (starts_with(s, "distilbert.")) {
			s.erase(0, std::strlen("distilbert."));
			continue;
		}
		break;
	}
	return s;
}

bool hf_split_quant_suffix(const std::string &name, std::string &stem, std::string &suffix)
{
	if (ends_with(name, ".weight")) {
		stem = name.substr(0, name.size() - 7u);
		suffix = "weight";
		return true;
	}
	if (ends_with(name, ".scales")) {
		stem = name.substr(0, name.size() - 7u);
		suffix = "scales";
		return true;
	}
	if (ends_with(name, ".biases")) {
		stem = name.substr(0, name.size() - 7u);
		suffix = "biases";
		return true;
	}
	if (ends_with(name, ".bias")) {
		stem = name.substr(0, name.size() - 5u);
		suffix = "bias";
		return true;
	}
	return false;
}

uint64_t hf_expected_in_dim_for_canonical(const std::string &canon, const ModelConfig &cfg)
{
	if (cfg.arch == ArchKind::Kokoro) {
		if (canon == "bert.embeddings.word_embeddings.weight" ||
		    canon == "bert.embeddings.position_embeddings.weight" ||
		    canon == "bert.embeddings.token_type_embeddings.weight" ||
		    canon == "bert.encoder.embedding_hidden_mapping_in.weight")
			return cfg.kokoro.plbert.embedding_size;
		if (canon == "bert.encoder.albert_layer_groups.0.albert_layers.0.ffn_output.weight")
			return cfg.kokoro.plbert.intermediate_size;
		if (starts_with(canon, "bert.encoder.albert_layer_groups.") ||
		    canon == "bert.pooler.weight" || canon == "bert_encoder.weight")
			return cfg.kokoro.plbert.hidden_size;
		if (canon == "text_encoder.embedding.weight")
			return cfg.kokoro.hidden_dim;
		if (starts_with(canon, "text_encoder.lstm.Wx_"))
			return cfg.kokoro.hidden_dim;
		if (starts_with(canon, "text_encoder.lstm.Wh_"))
			return cfg.kokoro.hidden_dim / 2u;
		if (starts_with(canon, "predictor.text_encoder.lstms.") &&
		    ends_with(canon, ".fc.weight"))
			return cfg.kokoro.style_dim;
		if (canon == "predictor.duration_proj.linear_layer.weight")
			return cfg.kokoro.hidden_dim;
		if (starts_with(canon, "predictor.") && (canon.find(".Wx_") != std::string::npos))
			return static_cast<uint64_t>(cfg.kokoro.hidden_dim) + cfg.kokoro.style_dim;
		if (starts_with(canon, "predictor.") && (canon.find(".Wh_") != std::string::npos))
			return cfg.kokoro.hidden_dim / 2u;
		if (ends_with(canon, ".fc.weight"))
			return cfg.kokoro.style_dim;
		if (canon == "decoder.generator.m_source.l_linear.weight")
			return 9u;
		return 0u;
	}
	if (cfg.arch == ArchKind::Parakeet || starts_with(canon, "vision."))
		return 0u; /* Parakeet & ViT widths are validated by their own loaders */
	if (starts_with(canon, "audio_vlm."))
		return 0u; /* Audio-in-VLM encoder widths are unrelated to LLM d_model */
	if (starts_with(canon, "speaker_encoder."))
		return 0u; /* ECAPA-TDNN Conv1d widths are unrelated to Talker d_model */
	if (starts_with(canon, "talker.")) {
		if (canon == "talker.model.text_embedding.weight" ||
		    canon == "talker.text_projection.linear_fc1.weight" ||
		    canon == "talker.text_projection.linear_fc2.weight")
			return cfg.tts.text_hidden_size;
		if (starts_with(canon, "talker.code_predictor.")) {
			if (canon == "talker.code_predictor.small_to_mtp_projection.weight" ||
			    starts_with(canon, "talker.code_predictor.model.codec_embedding."))
				return cfg.tts.hidden_size;
			if (ends_with(canon, ".self_attn.o_proj.weight"))
				return static_cast<uint64_t>(cfg.tts.cp_num_attention_heads) *
				       cfg.tts.cp_head_dim;
			if (ends_with(canon, ".mlp.down_proj.weight"))
				return cfg.tts.cp_intermediate_size;
			if (ends_with(canon, ".weight"))
				return cfg.tts.cp_hidden_size;
			return 0u;
		}
		if (ends_with(canon, ".self_attn.o_proj.weight"))
			return static_cast<uint64_t>(cfg.tts.num_attention_heads) *
			       cfg.tts.head_dim;
		if (ends_with(canon, ".mlp.down_proj.weight"))
			return cfg.tts.intermediate_size;
		if (ends_with(canon, ".weight"))
			return cfg.tts.hidden_size;
		return 0u;
	}
	if (starts_with(canon, "whisper.")) {
		if (ends_with(canon, ".fc2.weight")) {
			return starts_with(canon, "whisper.encoder.") ? cfg.whisper.encoder_ffn_dim
			                                              : cfg.whisper.decoder_ffn_dim;
		}
		if (canon == "whisper.decoder.embed_tokens.weight" ||
		    canon == "whisper.proj_out.weight" || ends_with(canon, "_proj.weight") ||
		    ends_with(canon, ".fc1.weight")) {
			return cfg.whisper.d_model;
		}
		return 0u;
	}
	if (canon == "token_embd.weight" || canon == "output.weight" ||
	    canon == "position_embd.weight" || canon == "token_type_embd.weight" ||
	    canon == "cls.pooler.weight" || canon == "cls.output.weight")
		return cfg.d_model;
	if (ends_with(canon, ".ffn_up_exps.weight") && cfg.moe_latent_size > 0u)
		return cfg.moe_latent_size;
	if (ends_with(canon, ".ffn_latent_up.weight"))
		return cfg.moe_latent_size;
	if (ends_with(canon, ".attn_q.weight") || ends_with(canon, ".attn_k.weight") ||
	    ends_with(canon, ".attn_v.weight") || ends_with(canon, ".attn_qkv.weight") ||
	    ends_with(canon, ".attn_qkvz.weight") || ends_with(canon, ".attn_gate.weight") ||
	    ends_with(canon, ".ssm_in.weight") || ends_with(canon, ".ssm_alpha.weight") ||
	    ends_with(canon, ".ssm_beta.weight") || ends_with(canon, ".ssm_ba.weight") ||
	    ends_with(canon, ".shortconv.in_proj.weight") ||
	    ends_with(canon, ".shortconv.out_proj.weight") ||
	    ends_with(canon, ".ffn_latent_down.weight") || ends_with(canon, ".ffn_gate.weight") ||
	    ends_with(canon, ".ffn_up.weight") || ends_with(canon, ".ffn_gate_up.weight") ||
	    ends_with(canon, ".ffn_gate_inp.weight") || ends_with(canon, ".ffn_gate_exps.weight") ||
	    ends_with(canon, ".ffn_up_exps.weight") ||
	    ends_with(canon, ".ffn_gate_up_exps.weight") ||
	    ends_with(canon, ".ffn_gate_shexp.weight") ||
	    ends_with(canon, ".ffn_up_shexp.weight") ||
	    ends_with(canon, ".ffn_gate_up_shexp.weight") ||
	    ends_with(canon, ".ffn_gate_inp_shexp.weight")) {
		return cfg.d_model;
	}
	if (ends_with(canon, ".attn_q_a.weight") || ends_with(canon, ".attn_kv_a_mqa.weight"))
		return cfg.d_model;
	if (ends_with(canon, ".attn_q_b.weight"))
		return cfg.mla.q_lora_rank;
	if (ends_with(canon, ".attn_kv_b.weight"))
		return cfg.mla.kv_lora_rank;
	/* mlx-lm pre-split kv_b (MultiLinear): embed_q [H][kv_lora][nope], unembed_out [H][v][kv_lora]; quantized along the last axis. */
	if (ends_with(canon, ".attn_k_b.weight"))
		return cfg.mla.qk_nope_head_dim;
	if (ends_with(canon, ".attn_v_b.weight"))
		return cfg.mla.kv_lora_rank;
	if (ends_with(canon, ".attn_output.weight")) {
		uint32_t layer = 0u;
		const bool has_layer = canonical_layer(canon, layer) && layer < cfg.n_layers;
		if (cfg.is_glm5() && has_layer &&
		    cfg.layer_kind(layer) == LayerKind::KdaLinearAttention) {
			return cfg.glm5.kda
			        .width(); /* a KDA layer's o_proj reads the heads' concatenated values */
		}
		const uint32_t hd =
			cfg.uses_mla() ? cfg.mla.v_head_dim
				       : (has_layer ? cfg.head_dim_for_layer(layer) : cfg.head_dim);
		return static_cast<uint64_t>(cfg.n_heads) * hd;
	}
	if (canon == "per_layer_token_embd.weight" && cfg.has_gemma4_ple())
		return static_cast<uint64_t>(cfg.n_layers) * cfg.gemma4_ple_dim;
	if (canon == "per_layer_model_proj.weight" || ends_with(canon, ".inp_gate.weight"))
		return cfg.d_model;
	if (ends_with(canon, ".proj.weight") && cfg.has_gemma4_ple())
		return cfg.gemma4_ple_dim;
	if (canon == "altup_proj.weight" || canon == "altup_unembd_proj.weight" ||
	    starts_with(canon, "altup_proj.") || starts_with(canon, "altup_unembd_proj.") ||
	    ends_with(canon, ".altup_router.weight") || ends_with(canon, ".laurel_l.weight"))
		return cfg.d_model;
	if (ends_with(canon, ".altup_predict_coef.weight") ||
	    ends_with(canon, ".altup_correct_coef.weight"))
		return cfg.altup_num_inputs;
	if (ends_with(canon, ".laurel_r.weight"))
		return cfg.laurel_rank;
	if (ends_with(canon, ".kda_f_a.weight") || ends_with(canon, ".kda_g_a.weight") ||
	    ends_with(canon, ".kda_b.weight") || ends_with(canon, ".indexer.wk.weight") ||
	    ends_with(canon, ".indexer.weights_proj.weight") ||
	    ends_with(canon, ".indexer.qk_proj.weight") ||
	    ends_with(
		    canon,
		    ".indexer.index_kpool_compress_gate")) { /* canonical names carry no `.weight` here */
		return cfg.d_model;
	}
	if (canon == "output_hc_down.weight" || ends_with(canon, ".hc_attn_down.weight") ||
	    ends_with(canon, ".hc_ffn_down.weight") || ends_with(canon, ".hc_attn_inject.weight") ||
	    ends_with(canon, ".hc_ffn_inject.weight") ||
	    ends_with(canon, ".nextn.hc_head_down.weight")) {
		return static_cast<uint64_t>(cfg.d_model) * cfg.hc_mult;
	}
	if (canon == "output_hc_up.weight" || ends_with(canon, ".hc_attn_up.weight") ||
	    ends_with(canon, ".hc_ffn_up.weight") || ends_with(canon, ".nextn.hc_head_up.weight")) {
		return cfg.hc_low_rank;
	}
	if (ends_with(canon, ".ple_key.weight") || ends_with(canon, ".ple_value.weight"))
		return static_cast<uint64_t>(cfg.ple_n_heads) * cfg.ple_head_dim;
	if (ends_with(canon, ".kda_f_b.weight") || ends_with(canon, ".kda_g_b.weight"))
		return cfg.glm5.kda.head_dim;
	if (ends_with(canon, ".indexer.wq_b.weight"))
		return cfg.mla.q_lora_rank;
	if (ends_with(canon, ".ssm_out.weight"))
		return cfg.ssm_inner_dim;
	if (ends_with(canon, ".ffn_down.weight")) {
		uint32_t layer = 0u;
		if (canonical_layer(canon, layer) && layer < cfg.n_layers)
			return cfg.d_ff_for_layer(layer);
		return cfg.d_ff;
	}
	if (ends_with(canon, ".ffn_down_exps.weight"))
		return cfg.d_ff_expert;
	if (ends_with(canon, ".ffn_down_shexp.weight"))
		return cfg.d_ff_shared;
	if (ends_with(canon, ".nextn.eh_proj.weight"))
		return static_cast<uint64_t>(cfg.d_model) * 2u;
	return 0u;
}

bool hf_is_zero_centered_norm(ArchKind arch, const std::string &canon)
{
	if (arch == ArchKind::Gemma3) {
		return canon == "output_norm.weight" || ends_with(canon, ".attn_norm.weight") ||
		       ends_with(canon, ".attn_post_norm.weight") ||
		       ends_with(canon, ".ffn_norm.weight") ||
		       ends_with(canon, ".ffn_post_norm.weight") ||
		       ends_with(canon, ".attn_q_norm.weight") ||
		       ends_with(canon, ".attn_k_norm.weight");
	}
	if (arch != ArchKind::Qwen35 && arch != ArchKind::Qwen35Moe && arch != ArchKind::Qwen4Exp &&
	    arch != ArchKind::Gemma)
		return false;
	if (canon == "output_norm.weight" || ends_with(canon, ".attn_norm.weight") ||
	    ends_with(canon, ".post_attention_norm.weight") ||
	    ends_with(canon, ".attn_q_norm.weight") || ends_with(canon, ".attn_k_norm.weight") ||
	    ends_with(canon, ".nextn.enorm.weight") || ends_with(canon, ".nextn.hnorm.weight") ||
	    ends_with(canon, ".nextn.shared_head_norm.weight"))
		return true;
	if (arch == ArchKind::Gemma) {
		return ends_with(canon, ".attn_post_norm.weight") ||
		       ends_with(canon, ".ffn_norm.weight") ||
		       ends_with(canon, ".ffn_post_norm.weight");
	}
	if (arch == ArchKind::Qwen4Exp) {
		return canon == "output_hc_norm.weight" ||
		       ends_with(canon, ".hc_attn_norm.weight") ||
		       ends_with(canon, ".hc_ffn_norm.weight") ||
		       ends_with(canon, ".nextn.hc_head_norm.weight") ||
		       ends_with(canon, ".ple_norm_key.weight") ||
		       ends_with(canon, ".ple_norm_query.weight") ||
		       ends_with(canon, ".ple_norm_conv.weight") ||
		       ends_with(canon, ".indexer.q_norm.weight") ||
		       ends_with(canon, ".indexer.k_norm.weight");
	}
	return false;
}

} /* namespace cinder */
