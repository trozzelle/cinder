/*
 * Cinder: engine/hf_config.cpp
 *
 * Container-agnostic HuggingFace config.json parser, tokenizer loader,
 * filesystem helpers, and canonical HF -> GGML tensor-name mapper.
 */

#include "hf_config.h"
#include "encoder_model.h"
#include "glm5_model.h"
#include "mla_model.h"
#include "rope_math.h"
#include "tokenizer.h"

#include <cerrno>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cinder {
namespace {

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool ends_with(const std::string &s, const std::string &suf)
{
	return s.size() >= suf.size() &&
	       s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

bool starts_with(const std::string &s, const std::string &pre)
{
	return s.size() >= pre.size() &&
	       s.compare(0, pre.size(), pre) == 0;
}

const JsonValue *pick_text_config(const JsonValue &root)
{
	if (const JsonValue *tc = root.find("text_config"); tc && tc->is_object())
		return tc;
	if (const JsonValue *th = root.find("thinker_config"); th && th->is_object()) {
		if (const JsonValue *tc = th->find("text_config"); tc && tc->is_object())
			return tc;
		return th;
	}
	return &root;
}

bool get_u32_any(const JsonValue *a, const JsonValue *b, const char *key, uint32_t &out)
{
	if (a) {
		if (const JsonValue *v = a->find(key); v && v->is_number()) {
			int64_t x = v->as_int(-1);
			if (x >= 0 && x <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
				out = static_cast<uint32_t>(x);
				return true;
			}
		}
	}
	if (b && b != a) {
		if (const JsonValue *v = b->find(key); v && v->is_number()) {
			int64_t x = v->as_int(-1);
			if (x >= 0 && x <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
				out = static_cast<uint32_t>(x);
				return true;
			}
		}
	}
	return false;
}

bool get_f32_any(const JsonValue *a, const JsonValue *b, const char *key, float &out)
{
	if (a) {
		if (const JsonValue *v = a->find(key); v && v->is_number()) {
			out = static_cast<float>(v->as_double(0.0));
			return true;
		}
	}
	if (b && b != a) {
		if (const JsonValue *v = b->find(key); v && v->is_number()) {
			out = static_cast<float>(v->as_double(0.0));
			return true;
		}
	}
	return false;
}

bool get_bool_any(const JsonValue *a, const JsonValue *b, const char *key, bool &out)
{
	if (a) {
		if (const JsonValue *v = a->find(key); v && v->is_bool()) {
			out = v->as_bool(false);
			return true;
		}
	}
	if (b && b != a) {
		if (const JsonValue *v = b->find(key); v && v->is_bool()) {
			out = v->as_bool(false);
			return true;
		}
	}
	return false;
}

bool get_str_any(const JsonValue *a, const JsonValue *b, const char *key, std::string &out)
{
	if (a) {
		if (const JsonValue *v = a->find(key); v && v->is_string()) {
			out = v->as_string();
			return true;
		}
	}
	if (b && b != a) {
		if (const JsonValue *v = b->find(key); v && v->is_string()) {
			out = v->as_string();
			return true;
		}
	}
	return false;
}

/* Layer index of a canonical `blk.<n>.` name; false for other names. */
bool canonical_layer(const std::string &canon, uint32_t &layer)
{
	if (!starts_with(canon, "blk."))
		return false;
	uint64_t v = 0u;
	size_t i = 4u;
	for (; i < canon.size() && canon[i] >= '0' && canon[i] <= '9'; i++) {
		v = v * 10u + static_cast<uint64_t>(canon[i] - '0');
		if (v > std::numeric_limits<uint32_t>::max())
			return false;
	}
	if (i == 4u || i >= canon.size() || canon[i] != '.')
		return false;
	layer = static_cast<uint32_t>(v);
	return true;
}

} /* namespace */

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

bool hf_is_audio_vlm_key(const std::string &raw)
{
	std::string s = raw;
	if (starts_with(s, "model."))
		s.erase(0, std::strlen("model."));
	if (starts_with(s, "thinker."))
		s.erase(0, std::strlen("thinker."));
	return starts_with(s, "audio_tower.") || starts_with(s, "embed_audio.");
}

bool hf_map_audio_vlm_tensor_name(const std::string &raw, std::string &out_canon)
{
	std::string s = raw;
	if (starts_with(s, "model."))
		s.erase(0, std::strlen("model."));
	if (starts_with(s, "thinker."))
		s.erase(0, std::strlen("thinker."));
	if (starts_with(s, "audio_tower.")) {
		out_canon = "audio_vlm." + s.substr(std::strlen("audio_tower."));
		return true;
	}
	if (starts_with(s, "embed_audio.embedding_projection.")) {
		out_canon = "audio_vlm.embed_projection." +
		            s.substr(std::strlen("embed_audio.embedding_projection."));
		return true;
	}
	if (starts_with(s, "embed_audio.")) {
		out_canon = "audio_vlm." + s.substr(std::strlen("embed_audio."));
		return true;
	}
	return false;
}

bool hf_is_vision_key(const std::string &raw)
{
	std::string s = raw;
	if (starts_with(s, "model."))
		s.erase(0, std::strlen("model."));
	if (starts_with(s, "thinker."))
		s.erase(0, std::strlen("thinker."));
	return starts_with(s, "vision_tower.") || starts_with(s, "visual.") ||
	       starts_with(s, "vision_model.") || starts_with(s, "mm_projector.") ||
	       starts_with(s, "multi_modal_projector.") || starts_with(s, "audio_tower.") ||
	       starts_with(s, "embed_vision.") || starts_with(s, "embed_audio.");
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

bool hf_map_whisper_tensor_name(const std::string &raw, std::string &out_canon)
{
	std::string s = raw;
	if (starts_with(s, "model."))
		s.erase(0u, 6u);

	if (s == "proj_out.weight") {
		out_canon = "whisper.proj_out.weight";
		return true;
	}
	if (s == "encoder.conv1.weight" || s == "encoder.conv1.bias" ||
	    s == "encoder.conv2.weight" || s == "encoder.conv2.bias") {
		out_canon = "whisper." + s;
		return true;
	}
	if (s == "encoder.embed_positions.weight" || s == "encoder.positional_embedding") {
		out_canon = "whisper.encoder.embed_positions.weight";
		return true;
	}
	if (s == "encoder.layer_norm.weight" || s == "encoder.ln_post.weight") {
		out_canon = "whisper.encoder.layer_norm.weight";
		return true;
	}
	if (s == "encoder.layer_norm.bias" || s == "encoder.ln_post.bias") {
		out_canon = "whisper.encoder.layer_norm.bias";
		return true;
	}
	if (s == "decoder.embed_tokens.weight" || s == "decoder.token_embedding.weight") {
		out_canon = "whisper.decoder.embed_tokens.weight";
		return true;
	}
	if (s == "decoder.embed_positions.weight" || s == "decoder.positional_embedding") {
		out_canon = "whisper.decoder.embed_positions.weight";
		return true;
	}
	if (s == "decoder.layer_norm.weight" || s == "decoder.ln.weight") {
		out_canon = "whisper.decoder.layer_norm.weight";
		return true;
	}
	if (s == "decoder.layer_norm.bias" || s == "decoder.ln.bias") {
		out_canon = "whisper.decoder.layer_norm.bias";
		return true;
	}

	auto map_layer_sub = [](const std::string &sub, bool is_decoder,
	                        std::string &mapped) -> bool {
		/* Standard HF naming */
		if (sub == "self_attn_layer_norm.weight" || sub == "self_attn_layer_norm.bias" ||
		    sub == "final_layer_norm.weight" || sub == "final_layer_norm.bias" ||
		    sub == "self_attn.q_proj.weight" || sub == "self_attn.q_proj.bias" ||
		    sub == "self_attn.k_proj.weight" || sub == "self_attn.k_proj.bias" ||
		    sub == "self_attn.v_proj.weight" || sub == "self_attn.v_proj.bias" ||
		    sub == "self_attn.out_proj.weight" || sub == "self_attn.out_proj.bias" ||
		    sub == "fc1.weight" || sub == "fc1.bias" || sub == "fc2.weight" ||
		    sub == "fc2.bias") {
			mapped = sub;
			return true;
		}
		if (is_decoder &&
		    (sub == "encoder_attn_layer_norm.weight" ||
		     sub == "encoder_attn_layer_norm.bias" || sub == "encoder_attn.q_proj.weight" ||
		     sub == "encoder_attn.q_proj.bias" || sub == "encoder_attn.k_proj.weight" ||
		     sub == "encoder_attn.k_proj.bias" || sub == "encoder_attn.v_proj.weight" ||
		     sub == "encoder_attn.v_proj.bias" || sub == "encoder_attn.out_proj.weight" ||
		     sub == "encoder_attn.out_proj.bias")) {
			mapped = sub;
			return true;
		}
		/* MLX Whisper naming */
		static const struct {
			const char *mlx;
			const char *hf;
			bool dec_only;
		} kMlxMap[] = {
			{"attn_ln.weight", "self_attn_layer_norm.weight", false},
			{"attn_ln.bias", "self_attn_layer_norm.bias", false},
			{"attn.query.weight", "self_attn.q_proj.weight", false},
			{"attn.query.bias", "self_attn.q_proj.bias", false},
			{"attn.key.weight", "self_attn.k_proj.weight", false},
			{"attn.key.bias", "self_attn.k_proj.bias", false},
			{"attn.value.weight", "self_attn.v_proj.weight", false},
			{"attn.value.bias", "self_attn.v_proj.bias", false},
			{"attn.out.weight", "self_attn.out_proj.weight", false},
			{"attn.out.bias", "self_attn.out_proj.bias", false},
			{"mlp_ln.weight", "final_layer_norm.weight", false},
			{"mlp_ln.bias", "final_layer_norm.bias", false},
			{"mlp1.weight", "fc1.weight", false},
			{"mlp1.bias", "fc1.bias", false},
			{"mlp2.weight", "fc2.weight", false},
			{"mlp2.bias", "fc2.bias", false},
			{"cross_attn_ln.weight", "encoder_attn_layer_norm.weight", true},
			{"cross_attn_ln.bias", "encoder_attn_layer_norm.bias", true},
			{"cross_attn.query.weight", "encoder_attn.q_proj.weight", true},
			{"cross_attn.query.bias", "encoder_attn.q_proj.bias", true},
			{"cross_attn.key.weight", "encoder_attn.k_proj.weight", true},
			{"cross_attn.key.bias", "encoder_attn.k_proj.bias", true},
			{"cross_attn.value.weight", "encoder_attn.v_proj.weight", true},
			{"cross_attn.value.bias", "encoder_attn.v_proj.bias", true},
			{"cross_attn.out.weight", "encoder_attn.out_proj.weight", true},
			{"cross_attn.out.bias", "encoder_attn.out_proj.bias", true},
		};
		for (const auto &e : kMlxMap) {
			if (e.dec_only && !is_decoder)
				continue;
			if (sub == e.mlx) {
				mapped = e.hf;
				return true;
			}
		}
		return false;
	};

	const struct {
		const char *pfx;
		bool is_dec;
	} kPrefixes[] = {
		{"encoder.layers.", false},
		{"encoder.blocks.", false},
		{"decoder.layers.", true},
		{"decoder.blocks.", true},
	};
	for (const auto &p : kPrefixes) {
		const size_t plen = std::strlen(p.pfx);
		if (!starts_with(s, p.pfx))
			continue;
		const size_t dot = s.find('.', plen);
		if (dot == std::string::npos || dot <= plen)
			return false;
		uint64_t lidx = 0u;
		for (size_t i = plen; i < dot; ++i) {
			if (s[i] < '0' || s[i] > '9')
				return false;
			lidx = lidx * 10u + static_cast<uint64_t>(s[i] - '0');
			if (lidx > 1024u)
				return false;
		}
		std::string mapped;
		if (!map_layer_sub(s.substr(dot + 1u), p.is_dec, mapped))
			return false;
		out_canon = std::string(p.is_dec ? "whisper.decoder.layers."
		                                 : "whisper.encoder.layers.") +
		            std::to_string(lidx) + "." + mapped;
		return true;
	}
	return false;
}

bool hf_map_parakeet_tensor_name(const std::string &raw, std::string &out_canon)
{
	std::string s = raw;
	if (starts_with(s, "model."))
		s.erase(0u, std::strlen("model."));
	if (starts_with(s, "encoder.") || starts_with(s, "decoder.") || starts_with(s, "joint.")) {
		out_canon = std::move(s);
		return true;
	}
	return false;
}

bool hf_map_qwen3_tts_tensor_name(const std::string &raw, std::string &out_canon)
{
	std::string s = raw;
	if (starts_with(s, "model."))
		s = s.substr(6u);
	if (starts_with(s, "talker.") || starts_with(s, "speaker_encoder.")) {
		out_canon = s;
		return true;
	}
	return false;
}

bool hf_map_kokoro_tensor_name(const std::string &raw, std::string &out_canon)
{
	if (starts_with(raw, "bert.") || starts_with(raw, "bert_encoder.") ||
	    starts_with(raw, "text_encoder.") || starts_with(raw, "predictor.") ||
	    starts_with(raw, "decoder.")) {
		out_canon = raw;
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
			return cfg.glm5.kda.width(); /* a KDA layer's o_proj reads the heads' concatenated values */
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
	    ends_with(canon, ".indexer.index_kpool_compress_gate")) { /* canonical names carry no `.weight` here */
		return cfg.d_model;
	}
	if (canon == "output_hc_down.weight" ||
	    ends_with(canon, ".hc_attn_down.weight") || ends_with(canon, ".hc_ffn_down.weight") ||
	    ends_with(canon, ".hc_attn_inject.weight") || ends_with(canon, ".hc_ffn_inject.weight") ||
	    ends_with(canon, ".nextn.hc_head_down.weight")) {
		return static_cast<uint64_t>(cfg.d_model) * cfg.hc_mult;
	}
	if (canon == "output_hc_up.weight" ||
	    ends_with(canon, ".hc_attn_up.weight") || ends_with(canon, ".hc_ffn_up.weight") ||
	    ends_with(canon, ".nextn.hc_head_up.weight")) {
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

bool hf_map_to_canonical(const std::string &stripped,
			 const ModelConfig &cfg,
			 std::string &out_canon,
			 int32_t *out_expert_idx,
			 std::string *out_expert_kind,
			 uint32_t *out_expert_layer)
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
	if (stripped == "lm_head.weight")      { out_canon = "output.weight"; return true; }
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
		out_canon = "output_hc_norm.weight"; return true;
	}
	if (stripped == "hyper_connection_mixer.input_mix_weight_down.weight") {
		out_canon = "output_hc_down.weight"; return true;
	}
	if (stripped == "hyper_connection_mixer.input_mix_weight_up.weight") {
		out_canon = "output_hc_up.weight"; return true;
	}
	if (stripped == "per_layer_token_embd.weight" || stripped == "per_layer_tok_embd.weight" ||
	    stripped == "per_layer_token_embd.scale"  || stripped == "per_layer_tok_embd.scale") {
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
			out_canon = pfx + "nextn.enorm.weight"; return true;
		}
		if (rest == "hnorm.weight" || rest == "pre_fc_norm_hidden.weight") {
			out_canon = pfx + "nextn.hnorm.weight"; return true;
		}
		if (rest == "eh_proj.weight" || rest == "fc.weight") {
			out_canon = pfx + "nextn.eh_proj.weight"; return true;
		}
		if (rest == "shared_head.norm.weight" || rest == "norm.weight") {
			out_canon = pfx + "nextn.shared_head_norm.weight"; return true;
		}
		if (rest == "hyper_connection_mixer.hc_norm.weight") {
			out_canon = pfx + "nextn.hc_head_norm.weight"; return true;
		}
		if (rest == "hyper_connection_mixer.input_mix_weight_down.weight") {
			out_canon = pfx + "nextn.hc_head_down.weight"; return true;
		}
		if (rest == "hyper_connection_mixer.input_mix_weight_up.weight") {
			out_canon = pfx + "nextn.hc_head_up.weight"; return true;
		}
		if (starts_with(rest, "layers.0."))
			rest.erase(0, 9u);
		else if (starts_with(rest, "layer."))
			rest.erase(0, 6u);
		std::string fake = "layers." + std::to_string(cfg.n_layers) + "." + rest;
		return hf_map_to_canonical(fake, cfg, out_canon, out_expert_idx,
					   out_expert_kind, out_expert_layer);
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
		static const struct { const char *hf; const char *canon; } kKda[] = {
			{"self_attn.q_conv1d.weight", "kda_q_conv1d.weight"},
			{"self_attn.k_conv1d.weight", "kda_k_conv1d.weight"},
			{"self_attn.v_conv1d.weight", "kda_v_conv1d.weight"},
			{"self_attn.conv1d.weight",   "kda_conv1d.weight"},
			{"self_attn.f_a_proj.weight", "kda_f_a.weight"},
			{"self_attn.f_b_proj.weight", "kda_f_b.weight"},
			{"self_attn.g_a_proj.weight", "kda_g_a.weight"},
			{"self_attn.g_b_proj.weight", "kda_g_b.weight"},
			{"self_attn.b_proj.weight",   "kda_b.weight"},
			{"self_attn.A_log",           "kda_a_log"},
			{"self_attn.dt_bias",         "kda_dt.bias"},
			{"self_attn.o_norm.weight",   "kda_o_norm.weight"},
			/* DeepSeek Sparse Attention indexer */
			{"self_attn.indexer.wq_b.weight",         "indexer.wq_b.weight"},
			{"self_attn.indexer.wk.weight",           "indexer.wk.weight"},
			{"self_attn.indexer.weights_proj.weight", "indexer.weights_proj.weight"},
			{"self_attn.indexer.k_norm.weight",       "indexer.k_norm.weight"},
			{"self_attn.indexer.k_norm.bias",         "indexer.k_norm.bias"},
			{"self_attn.indexer.index_kpool_compress_ape",         "indexer.index_kpool_compress_ape"},
			{"self_attn.indexer.index_kpool_compress_ape.weight",  "indexer.index_kpool_compress_ape"},
			{"self_attn.indexer.index_kpool_compress_gate",        "indexer.index_kpool_compress_gate"},
			{"self_attn.indexer.index_kpool_compress_gate.weight", "indexer.index_kpool_compress_gate"},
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
	if (sub == "attn_hyper_connection.hc_norm.weight")               { out_canon = pfx + "hc_attn_norm.weight"; return true; }
	if (sub == "attn_hyper_connection.input_mix_weight_down.weight") { out_canon = pfx + "hc_attn_down.weight"; return true; }
	if (sub == "attn_hyper_connection.input_mix_weight_up.weight")   { out_canon = pfx + "hc_attn_up.weight"; return true; }
	if (sub == "attn_hyper_connection.block_inject_weight.weight")   { out_canon = pfx + "hc_attn_inject.weight"; return true; }
	if (sub == "mlp_hyper_connection.hc_norm.weight")                { out_canon = pfx + "hc_ffn_norm.weight"; return true; }
	if (sub == "mlp_hyper_connection.input_mix_weight_down.weight")  { out_canon = pfx + "hc_ffn_down.weight"; return true; }
	if (sub == "mlp_hyper_connection.input_mix_weight_up.weight")    { out_canon = pfx + "hc_ffn_up.weight"; return true; }
	if (sub == "mlp_hyper_connection.block_inject_weight.weight")    { out_canon = pfx + "hc_ffn_inject.weight"; return true; }

	/* Qwen4 QSA Sparse Indexer (fused Q+K projection & Q/K norms) */
	if (sub == "self_attn.indexer.index_qk_proj.weight") { out_canon = pfx + "indexer.qk_proj.weight"; return true; }
	if (sub == "self_attn.indexer.q_layernorm.weight")   { out_canon = pfx + "indexer.q_norm.weight"; return true; }
	if (sub == "self_attn.indexer.k_layernorm.weight")   { out_canon = pfx + "indexer.k_norm.weight"; return true; }

	/* Qwen4 PLE per-layer projections, norms, dilated conv1d, metadata & sharded n-gram tables */
	if (sub == "ple.key_proj.weight")   { out_canon = pfx + "ple_key.weight"; return true; }
	if (sub == "ple.value_proj.weight") { out_canon = pfx + "ple_value.weight"; return true; }
	if (sub == "ple.conv1d.weight")     { out_canon = pfx + "ple_conv1d.weight"; return true; }
	if (sub == "ple.norm_key.weight")   { out_canon = pfx + "ple_norm_key.weight"; return true; }
	if (sub == "ple.norm_query.weight") { out_canon = pfx + "ple_norm_query.weight"; return true; }
	if (sub == "ple.norm_conv.weight")  { out_canon = pfx + "ple_norm_conv.weight"; return true; }
	if (sub == "ple.ple_embedding.layer_multipliers")       { out_canon = pfx + "ple_layer_multipliers"; return true; }
	if (sub == "ple.ple_embedding.ngram_heads_offsets")     { out_canon = pfx + "ple_head_offsets"; return true; }
	if (sub == "ple.ple_embedding.ngram_heads_vocab_sizes") { out_canon = pfx + "ple_head_vocab_sizes"; return true; }
	{
		static constexpr const char kPleShardPfx[] = "ple.ple_embedding.ngram_embedding.shard_";
		static constexpr const char kPleShardSuf[] = ".weight";
		const size_t sp_len = sizeof(kPleShardPfx) - 1u;
		const size_t ss_len = sizeof(kPleShardSuf) - 1u;
		if (starts_with(sub, kPleShardPfx) && ends_with(sub, kPleShardSuf) &&
		    sub.size() > sp_len + ss_len) {
			const std::string digits = sub.substr(sp_len, sub.size() - sp_len - ss_len);
			uint64_t sid = 0u;
			bool ok = !digits.empty() && !(digits.size() > 1u && digits[0] == '0');
			for (char c : digits) {
				if (c < '0' || c > '9') { ok = false; break; }
				sid = sid * 10u + static_cast<uint64_t>(c - '0');
				if (sid > 65535u) { ok = false; break; }
			}
			if (ok) {
				out_canon = "per_layer_token_embd.shard." + std::to_string(sid) + ".weight";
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
	if (sub == "self_attn.q_proj.weight") { out_canon = pfx + "attn_q.weight"; return true; }
	if (sub == "self_attn.q_proj.bias")   { out_canon = pfx + "attn_q.bias"; return true; }
	if (sub == "self_attn.k_proj.weight") { out_canon = pfx + "attn_k.weight"; return true; }
	if (sub == "self_attn.k_proj.bias")   { out_canon = pfx + "attn_k.bias"; return true; }
	if (sub == "self_attn.v_proj.weight") { out_canon = pfx + "attn_v.weight"; return true; }
	if (sub == "self_attn.v_proj.bias")   { out_canon = pfx + "attn_v.bias"; return true; }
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

	/* Mamba-2 (Nemotron-H mixer.*, Granite 4.0 Hybrid & Bamba mamba.*) */
	if (sub == "mixer.in_proj.weight" || sub == "mamba.in_proj.weight") {
		out_canon = pfx + "ssm_in.weight";
		return true;
	}
	if (sub == "mixer.in_proj.bias" || sub == "mamba.in_proj.bias") {
		out_canon = pfx + "ssm_in.bias";
		return true;
	}
	if (sub == "mixer.out_proj.weight" || sub == "mamba.out_proj.weight") {
		out_canon = pfx + "ssm_out.weight";
		return true;
	}
	if (sub == "mixer.out_proj.bias" || sub == "mamba.out_proj.bias") {
		out_canon = pfx + "ssm_out.bias";
		return true;
	}
	if (sub == "mixer.conv1d.weight" || sub == "mamba.conv1d.weight") {
		out_canon = pfx + "ssm_conv1d.weight";
		return true;
	}
	if (sub == "mixer.conv1d.bias" || sub == "mamba.conv1d.bias") {
		out_canon = pfx + "ssm_conv1d.bias";
		return true;
	}
	if (sub == "mixer.A_log" || sub == "mamba.A_log") {
		out_canon = pfx + "ssm_a";
		return true;
	}
	if (sub == "mixer.dt_bias" || sub == "mamba.dt_bias") {
		out_canon = pfx + "ssm_dt.bias";
		return true;
	}
	if (sub == "mixer.D" || sub == "mamba.D") {
		out_canon = pfx + "ssm_d";
		return true;
	}
	if (sub == "mixer.norm.weight" || sub == "mamba.norm.weight") {
		out_canon = pfx + "ssm_norm.weight";
		return true;
	}

	/* LFM2 / LFM2.5 ShortConv (conv.*) */
	if (sub == "conv.in_proj.weight") {
		out_canon = pfx + "shortconv.in_proj.weight";
		return true;
	}
	if (sub == "conv.in_proj.bias") {
		out_canon = pfx + "shortconv.in_proj.bias";
		return true;
	}
	if (sub == "conv.conv.weight") {
		out_canon = pfx + "shortconv.conv.weight";
		return true;
	}
	if (sub == "conv.conv.bias") {
		out_canon = pfx + "shortconv.conv.bias";
		return true;
	}
	if (sub == "conv.out_proj.weight") {
		out_canon = pfx + "shortconv.out_proj.weight";
		return true;
	}
	if (sub == "conv.out_proj.bias") {
		out_canon = pfx + "shortconv.out_proj.bias";
		return true;
	}

	/* Nemotron-H attention, MLP, and MoE (mixer.*) */
	if (sub == "mixer.q_proj.weight") {
		out_canon = pfx + "attn_q.weight";
		return true;
	}
	if (sub == "mixer.q_proj.bias") {
		out_canon = pfx + "attn_q.bias";
		return true;
	}
	if (sub == "mixer.k_proj.weight") {
		out_canon = pfx + "attn_k.weight";
		return true;
	}
	if (sub == "mixer.k_proj.bias") {
		out_canon = pfx + "attn_k.bias";
		return true;
	}
	if (sub == "mixer.v_proj.weight") {
		out_canon = pfx + "attn_v.weight";
		return true;
	}
	if (sub == "mixer.v_proj.bias") {
		out_canon = pfx + "attn_v.bias";
		return true;
	}
	if (sub == "mixer.o_proj.weight") {
		out_canon = pfx + "attn_output.weight";
		return true;
	}
	if (sub == "mixer.o_proj.bias") {
		out_canon = pfx + "attn_output.bias";
		return true;
	}
	if (sub == "mixer.up_proj.weight") {
		out_canon = pfx + "ffn_up.weight";
		return true;
	}
	if (sub == "mixer.up_proj.bias") {
		out_canon = pfx + "ffn_up.bias";
		return true;
	}
	if (sub == "mixer.down_proj.weight") {
		out_canon = pfx + "ffn_down.weight";
		return true;
	}
	if (sub == "mixer.down_proj.bias") {
		out_canon = pfx + "ffn_down.bias";
		return true;
	}
	if (sub == "mixer.gate.weight") {
		out_canon = pfx + "ffn_gate_inp.weight";
		return true;
	}
	if (sub == "mixer.gate.e_score_correction_bias") {
		out_canon = pfx + "exp_probs_b.bias";
		return true;
	}
	if (sub == "mixer.fc1_latent_proj.weight") {
		out_canon = pfx + "ffn_latent_down.weight";
		return true;
	}
	if (sub == "mixer.fc1_latent_proj.bias") {
		out_canon = pfx + "ffn_latent_down.bias";
		return true;
	}
	if (sub == "mixer.fc2_latent_proj.weight") {
		out_canon = pfx + "ffn_latent_up.weight";
		return true;
	}
	if (sub == "mixer.fc2_latent_proj.bias") {
		out_canon = pfx + "ffn_latent_up.bias";
		return true;
	}
	if (sub == "mixer.shared_experts.up_proj.weight") {
		out_canon = pfx + "ffn_up_shexp.weight";
		return true;
	}
	if (sub == "mixer.shared_experts.down_proj.weight") {
		out_canon = pfx + "ffn_down_shexp.weight";
		return true;
	}
	if (sub == "mixer.experts.up_proj" || sub == "mixer.experts.up_proj.weight" ||
	    sub == "mixer.switch_mlp.up_proj.weight") {
		out_canon = pfx + "ffn_up_exps.weight";
		return true;
	}
	if (sub == "mixer.experts.down_proj" || sub == "mixer.experts.down_proj.weight" ||
	    sub == "mixer.switch_mlp.down_proj.weight") {
		out_canon = pfx + "ffn_down_exps.weight";
		return true;
	}
	if (starts_with(sub, "mixer.experts.")) {
		constexpr size_t kPfxLen = 14u; /* strlen("mixer.experts.") */
		size_t edot = sub.find('.', kPfxLen);
		if (edot != std::string::npos) {
			uint64_t eidx_u64 = 0u;
			bool ok = (edot > kPfxLen);
			for (size_t i = kPfxLen; i < edot; i++) {
				char c = sub[i];
				if (c < '0' || c > '9') {
					ok = false;
					break;
				}
				eidx_u64 = eidx_u64 * 10u + static_cast<uint64_t>(c - '0');
				if (eidx_u64 >
				    static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
					ok = false;
					break;
				}
			}
			if (ok) {
				std::string proj = sub.substr(edot + 1u);
				std::string kind;
				if (proj == "up_proj.weight")
					kind = "up";
				else if (proj == "down_proj.weight")
					kind = "down";
				if (!kind.empty()) {
					out_canon = pfx + "ffn_" + kind + "_exps.weight";
					if (out_expert_idx)
						*out_expert_idx = static_cast<int32_t>(eidx_u64);
					if (out_expert_kind)
						*out_expert_kind = kind;
					if (out_expert_layer)
						*out_expert_layer = layer;
					return true;
				}
			}
		}
	}
	if (sub == "self_attn.sinks" || sub == "self_attn.sinks.weight") {
		out_canon = pfx + "attn_sinks.weight";
		return true;
	}

	/* DeepSeek-family MLA attention (kv_a_proj_with_mqa emits [kv_lora_rank | rope] rows). */
	if (sub == "self_attn.q_a_proj.weight")           { out_canon = pfx + "attn_q_a.weight"; return true; }
	if (sub == "self_attn.q_a_proj.bias")             { out_canon = pfx + "attn_q_a.bias"; return true; }
	if (sub == "self_attn.q_a_layernorm.weight")      { out_canon = pfx + "attn_q_a_norm.weight"; return true; }
	if (sub == "self_attn.q_b_proj.weight")           { out_canon = pfx + "attn_q_b.weight"; return true; }
	if (sub == "self_attn.kv_a_proj_with_mqa.weight") { out_canon = pfx + "attn_kv_a_mqa.weight"; return true; }
	if (sub == "self_attn.kv_a_proj_with_mqa.bias")   { out_canon = pfx + "attn_kv_a_mqa.bias"; return true; }
	if (sub == "self_attn.kv_a_layernorm.weight")     { out_canon = pfx + "attn_kv_a_norm.weight"; return true; }
	if (sub == "self_attn.kv_b_proj.weight")          { out_canon = pfx + "attn_kv_b.weight"; return true; }
	if (sub == "self_attn.embed_q.weight")            { out_canon = pfx + "attn_k_b.weight"; return true; }
	if (sub == "self_attn.unembed_out.weight")        { out_canon = pfx + "attn_v_b.weight"; return true; }

	if (sub == "linear_attn.in_proj_qkv.weight")  { out_canon = pfx + "attn_qkv.weight"; return true; }
	if (sub == "linear_attn.in_proj_qkvz.weight") { out_canon = pfx + "attn_qkvz.weight"; return true; }
	if (sub == "linear_attn.in_proj_z.weight")    { out_canon = pfx + "attn_gate.weight"; return true; }
	if (sub == "linear_attn.in_proj_a.weight")    { out_canon = pfx + "ssm_alpha.weight"; return true; }
	if (sub == "linear_attn.in_proj_b.weight")    { out_canon = pfx + "ssm_beta.weight"; return true; }
	if (sub == "linear_attn.in_proj_ba.weight")   { out_canon = pfx + "ssm_ba.weight"; return true; }
	if (sub == "linear_attn.out_proj.weight")     { out_canon = pfx + "ssm_out.weight"; return true; }
	if (sub == "linear_attn.conv1d.weight")       { out_canon = pfx + "ssm_conv1d.weight"; return true; }
	if (sub == "linear_attn.A_log")               { out_canon = pfx + "ssm_a"; return true; }
	if (sub == "linear_attn.dt_bias")             { out_canon = pfx + "ssm_dt.bias"; return true; }
	if (sub == "linear_attn.norm.weight")         { out_canon = pfx + "ssm_norm.weight"; return true; }

	if (sub == "mlp.gate_up_proj.weight") {
		out_canon = pfx + "ffn_gate_up.weight";
		return true;
	}
	if (sub == "mlp.gate_up_proj.bias") {
		out_canon = pfx + "ffn_gate_up.bias";
		return true;
	}
	if (sub == "mlp.gate_proj.weight") { out_canon = pfx + "ffn_gate.weight"; return true; }
	if (sub == "mlp.gate_proj.bias") {
		out_canon = pfx + "ffn_gate.bias";
		return true;
	}
	if (sub == "mlp.up_proj.weight")   { out_canon = pfx + "ffn_up.weight"; return true; }
	if (sub == "mlp.up_proj.bias") {
		out_canon = pfx + "ffn_up.bias";
		return true;
	}
	if (sub == "mlp.down_proj.weight") { out_canon = pfx + "ffn_down.weight"; return true; }
	if (sub == "mlp.down_proj.bias") {
		out_canon = pfx + "ffn_down.bias";
		return true;
	}

	/* Meta Llama 4 dense & MoE feed_forward.* naming */
	if (sub == "feed_forward.gate_up_proj.weight") {
		out_canon = pfx + "ffn_gate_up.weight";
		return true;
	}
	if (sub == "feed_forward.gate_up_proj.bias") {
		out_canon = pfx + "ffn_gate_up.bias";
		return true;
	}
	if (sub == "feed_forward.gate_proj.weight") {
		out_canon = pfx + "ffn_gate.weight";
		return true;
	}
	if (sub == "feed_forward.gate_proj.bias") {
		out_canon = pfx + "ffn_gate.bias";
		return true;
	}
	if (sub == "feed_forward.up_proj.weight") {
		out_canon = pfx + "ffn_up.weight";
		return true;
	}
	if (sub == "feed_forward.up_proj.bias") {
		out_canon = pfx + "ffn_up.bias";
		return true;
	}
	if (sub == "feed_forward.down_proj.weight") {
		out_canon = pfx + "ffn_down.weight";
		return true;
	}
	if (sub == "feed_forward.down_proj.bias") {
		out_canon = pfx + "ffn_down.bias";
		return true;
	}
	if (sub == "feed_forward.w1.weight") {
		out_canon = pfx + "ffn_gate.weight";
		return true;
	}
	if (sub == "feed_forward.w3.weight") {
		out_canon = pfx + "ffn_up.weight";
		return true;
	}
	if (sub == "feed_forward.w2.weight") {
		out_canon = pfx + "ffn_down.weight";
		return true;
	}
	if (sub == "feed_forward.router.weight" || sub == "feed_forward.gate.weight") {
		out_canon = pfx + "ffn_gate_inp.weight";
		return true;
	}
	if (sub == "feed_forward.expert_bias") {
		out_canon = pfx + "exp_probs_b.bias";
		return true;
	}
	if (starts_with(sub, "feed_forward.experts.")) {
		constexpr size_t kPfxLen = 21u; /* strlen("feed_forward.experts.") */
		size_t edot = sub.find('.', kPfxLen);
		if (edot != std::string::npos) {
			uint64_t eidx_u64 = 0u;
			bool ok = (edot > kPfxLen);
			for (size_t i = kPfxLen; i < edot; i++) {
				char c = sub[i];
				if (c < '0' || c > '9') {
					ok = false;
					break;
				}
				eidx_u64 = eidx_u64 * 10u + static_cast<uint64_t>(c - '0');
				if (eidx_u64 >
				    static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
					ok = false;
					break;
				}
			}
			if (ok) {
				std::string proj = sub.substr(edot + 1u);
				std::string kind;
				if (proj == "w1.weight" || proj == "gate_proj.weight")
					kind = "gate";
				else if (proj == "w3.weight" || proj == "up_proj.weight")
					kind = "up";
				else if (proj == "w2.weight" || proj == "down_proj.weight")
					kind = "down";
				if (!kind.empty()) {
					out_canon = pfx + "ffn_" + kind + "_exps.weight";
					if (out_expert_idx)
						*out_expert_idx = static_cast<int32_t>(eidx_u64);
					if (out_expert_kind)
						*out_expert_kind = kind;
					if (out_expert_layer)
						*out_expert_layer = layer;
					return true;
				}
			}
		}
	}
	if (sub == "feed_forward.shared_expert.gate_proj.weight") {
		out_canon = pfx + "ffn_gate_shexp.weight";
		return true;
	}
	if (sub == "feed_forward.shared_expert.up_proj.weight") {
		out_canon = pfx + "ffn_up_shexp.weight";
		return true;
	}
	if (sub == "feed_forward.shared_expert.down_proj.weight") {
		out_canon = pfx + "ffn_down_shexp.weight";
		return true;
	}
	if (sub == "feed_forward.experts.gate_up_proj" ||
	    sub == "feed_forward.experts.gate_up_proj.weight" ||
	    sub == "feed_forward.switch_mlp.gate_up_proj.weight") {
		out_canon = pfx + "ffn_gate_up_exps.weight";
		return true;
	}
	if (sub == "feed_forward.experts.gate_proj" ||
	    sub == "feed_forward.experts.gate_proj.weight" ||
	    sub == "feed_forward.switch_mlp.gate_proj.weight") {
		out_canon = pfx + "ffn_gate_exps.weight";
		return true;
	}
	if (sub == "feed_forward.experts.up_proj" || sub == "feed_forward.experts.up_proj.weight" ||
	    sub == "feed_forward.switch_mlp.up_proj.weight") {
		out_canon = pfx + "ffn_up_exps.weight";
		return true;
	}
	if (sub == "feed_forward.experts.down_proj" ||
	    sub == "feed_forward.experts.down_proj.weight" ||
	    sub == "feed_forward.switch_mlp.down_proj.weight") {
		out_canon = pfx + "ffn_down_exps.weight";
		return true;
	}

	/* Google Gemma 4 per-layer output scalar, router, parallel experts, and token PLE */
	if (sub == "layer_scalar" || sub == "layer_scalar.weight") {
		out_canon = pfx + "layer_output_scale.weight";
		return true;
	}
	if (sub == "router.proj.weight") {
		out_canon = pfx + "ffn_gate_inp.weight";
		return true;
	}
	if (sub == "router.scale" || sub == "router.scale.weight") {
		out_canon = pfx + "ffn_gate_inp.scale";
		return true;
	}
	if (sub == "router.per_expert_scale" || sub == "router.per_expert_scale.weight") {
		out_canon = pfx + "ffn_down_exps.scale";
		return true;
	}
	if (sub == "experts.gate_up_proj" || sub == "experts.gate_up_proj.weight" ||
	    sub == "experts.switch_glu.gate_up_proj.weight") {
		out_canon = pfx + "ffn_gate_up_exps.weight";
		return true;
	}
	if (sub == "experts.gate_proj" || sub == "experts.gate_proj.weight" ||
	    sub == "experts.switch_glu.gate_proj.weight") {
		out_canon = pfx + "ffn_gate_exps.weight";
		return true;
	}
	if (sub == "experts.up_proj" || sub == "experts.up_proj.weight" ||
	    sub == "experts.switch_glu.up_proj.weight") {
		out_canon = pfx + "ffn_up_exps.weight";
		return true;
	}
	if (sub == "experts.down_proj" || sub == "experts.down_proj.weight" ||
	    sub == "experts.switch_glu.down_proj.weight") {
		out_canon = pfx + "ffn_down_exps.weight";
		return true;
	}
	if (sub == "per_layer_input_gate.weight") {
		out_canon = pfx + "inp_gate.weight";
		return true;
	}
	if (sub == "per_layer_projection.weight") {
		out_canon = pfx + "proj.weight";
		return true;
	}
	if (sub == "post_per_layer_input_norm.weight") {
		out_canon = pfx + "post_norm.weight";
		return true;
	}
	if (sub == "altup.correct_output_scale" || sub == "altup.correct_output_scale.weight") {
		out_canon = pfx + "altup_correct_scale.weight";
		return true;
	}
	if (sub == "altup.correction_coefs.weight") {
		out_canon = pfx + "altup_correct_coef.weight";
		return true;
	}
	if (sub == "altup.prediction_coefs.weight") {
		out_canon = pfx + "altup_predict_coef.weight";
		return true;
	}
	if (sub == "altup.modality_router.weight") {
		out_canon = pfx + "altup_router.weight";
		return true;
	}
	if (sub == "altup.router_norm.weight") {
		out_canon = pfx + "altup_router_norm.weight";
		return true;
	}
	if (sub == "laurel.linear_left.weight") {
		out_canon = pfx + "laurel_l.weight";
		return true;
	}
	if (sub == "laurel.linear_right.weight") {
		out_canon = pfx + "laurel_r.weight";
		return true;
	}
	if (sub == "laurel.post_laurel_norm.weight") {
		out_canon = pfx + "laurel_post_norm.weight";
		return true;
	}

	if (sub == "mlp.gate.weight")                   { out_canon = pfx + "ffn_gate_inp.weight"; return true; }
	if (sub == "mlp.router.weight") {
		out_canon = pfx + "ffn_gate_inp.weight";
		return true;
	}
	if (sub == "mlp.router.bias") {
		out_canon = pfx + "ffn_gate_inp.bias";
		return true;
	}
	if (sub == "mlp.switch_mlp.gate_up_proj.weight") {
		out_canon = pfx + "ffn_gate_up_exps.weight";
		return true;
	}
	if (sub == "mlp.switch_mlp.gate_up_proj.bias") {
		out_canon = pfx + "ffn_gate_up_exps.bias";
		return true;
	}
	if (sub == "mlp.switch_mlp.gate_proj.weight")   { out_canon = pfx + "ffn_gate_exps.weight"; return true; }
	if (sub == "mlp.switch_mlp.gate_proj.bias") {
		out_canon = pfx + "ffn_gate_exps.bias";
		return true;
	}
	if (sub == "mlp.switch_mlp.up_proj.weight")     { out_canon = pfx + "ffn_up_exps.weight"; return true; }
	if (sub == "mlp.switch_mlp.up_proj.bias") {
		out_canon = pfx + "ffn_up_exps.bias";
		return true;
	}
	if (sub == "mlp.switch_mlp.down_proj.weight")   { out_canon = pfx + "ffn_down_exps.weight"; return true; }
	if (sub == "mlp.switch_mlp.down_proj.bias") {
		out_canon = pfx + "ffn_down_exps.bias";
		return true;
	}
	if (sub == "mlp.experts.gate_up_proj" || sub == "mlp.experts.gate_up_proj.weight") {
		out_canon = pfx + "ffn_gate_up_exps.weight";
		return true;
	}
	if (sub == "mlp.experts.gate_up_proj.bias" || sub == "mlp.experts.gate_up_proj_bias") {
		out_canon = pfx + "ffn_gate_up_exps.bias";
		return true;
	}
	if (sub == "mlp.experts.gate_proj.weight") {
		out_canon = pfx + "ffn_gate_exps.weight";
		return true;
	}
	if (sub == "mlp.experts.gate_proj.bias" || sub == "mlp.experts.gate_proj_bias") {
		out_canon = pfx + "ffn_gate_exps.bias";
		return true;
	}
	if (sub == "mlp.experts.up_proj.weight") {
		out_canon = pfx + "ffn_up_exps.weight";
		return true;
	}
	if (sub == "mlp.experts.up_proj.bias" || sub == "mlp.experts.up_proj_bias") {
		out_canon = pfx + "ffn_up_exps.bias";
		return true;
	}
	if (sub == "mlp.experts.down_proj" || sub == "mlp.experts.down_proj.weight") {
		out_canon = pfx + "ffn_down_exps.weight";
		return true;
	}
	if (sub == "mlp.experts.down_proj.bias" || sub == "mlp.experts.down_proj_bias") {
		out_canon = pfx + "ffn_down_exps.bias";
		return true;
	}
	if (sub == "mlp.shared_expert_gate.weight")     { out_canon = pfx + "ffn_gate_inp_shexp.weight"; return true; }
	if (sub == "mlp.shared_expert.gate_proj.weight"){ out_canon = pfx + "ffn_gate_shexp.weight"; return true; }
	if (sub == "mlp.shared_expert.up_proj.weight")  { out_canon = pfx + "ffn_up_shexp.weight"; return true; }
	if (sub == "mlp.shared_expert.down_proj.weight"){ out_canon = pfx + "ffn_down_shexp.weight"; return true; }

	/* DeepSeek / MiniMax-M2 routed-expert score correction and (ungated) shared experts. */
	if (sub == "mlp.gate.e_score_correction_bias" || sub == "mlp.e_score_correction_bias" ||
	    sub == "block_sparse_moe.e_score_correction_bias") {
		out_canon = pfx + "exp_probs_b.bias";
		return true;
	}
	if (sub == "mlp.shared_experts.gate_proj.weight")   { out_canon = pfx + "ffn_gate_shexp.weight"; return true; }
	if (sub == "mlp.shared_experts.up_proj.weight")     { out_canon = pfx + "ffn_up_shexp.weight"; return true; }
	if (sub == "mlp.shared_experts.down_proj.weight")   { out_canon = pfx + "ffn_down_shexp.weight"; return true; }

	/* Mixtral / Granite 4.0 Hybrid MoE router, parallel experts, and shared_mlp */
	if (sub == "block_sparse_moe.gate.weight" ||
	    sub == "block_sparse_moe.router.layer.weight") {
		out_canon = pfx + "ffn_gate_inp.weight";
		return true;
	}
	if (sub == "block_sparse_moe.input_linear.weight") {
		out_canon = pfx + "ffn_gate_up_exps.weight";
		return true;
	}
	if (sub == "block_sparse_moe.output_linear.weight") {
		out_canon = pfx + "ffn_down_exps.weight";
		return true;
	}
	if (sub == "shared_mlp.input_linear.weight") {
		out_canon =
			pfx + (cfg.is_moe() ? "ffn_gate_up_shexp.weight" : "ffn_gate_up.weight");
		return true;
	}
	if (sub == "shared_mlp.output_linear.weight") {
		out_canon = pfx + (cfg.is_moe() ? "ffn_down_shexp.weight" : "ffn_down.weight");
		return true;
	}
	if (sub == "block_sparse_moe.switch_mlp.gate_proj.weight") {
		out_canon = pfx + "ffn_gate_exps.weight";
		return true;
	}
	if (sub == "block_sparse_moe.switch_mlp.up_proj.weight") {
		out_canon = pfx + "ffn_up_exps.weight";
		return true;
	}
	if (sub == "block_sparse_moe.switch_mlp.down_proj.weight") {
		out_canon = pfx + "ffn_down_exps.weight";
		return true;
	}
	if (sub == "block_sparse_moe.switch_mlp.gate_up_proj.weight") {
		out_canon = pfx + "ffn_gate_up_exps.weight";
		return true;
	}
	if (sub == "block_sparse_moe.experts.gate_up_proj" ||
	    sub == "block_sparse_moe.experts.gate_up_proj.weight") {
		out_canon = pfx + "ffn_gate_up_exps.weight";
		return true;
	}
	if (sub == "block_sparse_moe.experts.gate_proj" ||
	    sub == "block_sparse_moe.experts.gate_proj.weight") {
		out_canon = pfx + "ffn_gate_exps.weight";
		return true;
	}
	if (sub == "block_sparse_moe.experts.up_proj" ||
	    sub == "block_sparse_moe.experts.up_proj.weight") {
		out_canon = pfx + "ffn_up_exps.weight";
		return true;
	}
	if (sub == "block_sparse_moe.experts.down_proj" ||
	    sub == "block_sparse_moe.experts.down_proj.weight") {
		out_canon = pfx + "ffn_down_exps.weight";
		return true;
	}
	if (starts_with(sub, "block_sparse_moe.experts.")) {
		constexpr size_t kPfxLen = 25u; /* strlen("block_sparse_moe.experts.") */
		size_t edot = sub.find('.', kPfxLen);
		if (edot != std::string::npos) {
			uint64_t eidx_u64 = 0u;
			bool ok = (edot > kPfxLen);
			for (size_t i = kPfxLen; i < edot; i++) {
				char c = sub[i];
				if (c < '0' || c > '9') {
					ok = false;
					break;
				}
				eidx_u64 = eidx_u64 * 10u + static_cast<uint64_t>(c - '0');
				if (eidx_u64 >
				    static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
					ok = false;
					break;
				}
			}
			if (ok) {
				std::string proj = sub.substr(edot + 1u);
				std::string kind;
				if (proj == "w1.weight" || proj == "gate_proj.weight")
					kind = "gate";
				else if (proj == "w3.weight" || proj == "up_proj.weight")
					kind = "up";
				else if (proj == "w2.weight" || proj == "down_proj.weight")
					kind = "down";
				if (!kind.empty()) {
					out_canon = pfx + "ffn_" + kind + "_exps.weight";
					if (out_expert_idx)
						*out_expert_idx = static_cast<int32_t>(eidx_u64);
					if (out_expert_kind)
						*out_expert_kind = kind;
					if (out_expert_layer)
						*out_expert_layer = layer;
					return true;
				}
			}
		}
	}

	/*
	 * DeepSeek-family embedded multi-token-prediction block: layer index n_layers carries the
	 * usual transformer weights plus the nextn projections. Its embed_tokens / shared_head.head
	 * duplicate the trunk tensors and are left unmapped.
	 */
	if (cfg.uses_mla() && layer == cfg.n_layers) {
		if (sub == "enorm.weight")             { out_canon = pfx + "nextn.enorm.weight"; return true; }
		if (sub == "hnorm.weight")             { out_canon = pfx + "nextn.hnorm.weight"; return true; }
		if (sub == "eh_proj.weight")           { out_canon = pfx + "nextn.eh_proj.weight"; return true; }
		if (sub == "shared_head.norm.weight")  { out_canon = pfx + "nextn.shared_head_norm.weight"; return true; }
	}

	size_t exp_pfx_len = 0u;
	if (starts_with(sub, "mlp.experts."))
		exp_pfx_len = 12u;
	else if (starts_with(sub, "feed_forward.experts."))
		exp_pfx_len = 21u;
	else if (starts_with(sub, "experts."))
		exp_pfx_len = 8u;
	if (exp_pfx_len > 0u) {
		size_t edot = sub.find('.', exp_pfx_len);
		if (edot != std::string::npos) {
			uint64_t eidx_u64 = 0u;
			bool ok = (edot > exp_pfx_len);
			for (size_t i = exp_pfx_len; i < edot; i++) {
				char c = sub[i];
				if (c < '0' || c > '9') { ok = false; break; }
				eidx_u64 = eidx_u64 * 10u + static_cast<uint64_t>(c - '0');
				if (eidx_u64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
					ok = false;
					break;
				}
			}
			if (ok) {
				std::string proj = sub.substr(edot + 1u);
				std::string kind;
				if (proj == "gate_proj.weight") kind = "gate";
				else if (proj == "up_proj.weight") kind = "up";
				else if (proj == "down_proj.weight" || proj == "down" || proj == "down.weight") kind = "down";
				else if (proj == "gate_up" || proj == "gate_up.weight" ||
				         proj == "gate_up_proj.weight")
					kind = "gate_up";
				if (!kind.empty()) {
					out_canon = pfx + "ffn_" + kind + "_exps.weight";
					if (out_expert_idx)   *out_expert_idx   = static_cast<int32_t>(eidx_u64);
					if (out_expert_kind)  *out_expert_kind  = kind;
					if (out_expert_layer) *out_expert_layer = layer;
					return true;
				}
			}
		}
	}

	if (starts_with(sub, "hc_") || starts_with(sub, "ple_") ||
	    starts_with(sub, "indexer_") || starts_with(sub, "indexer.")) {
		out_canon = pfx + sub;
		return true;
	}

	return false;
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
	if (canon == "output_norm.weight" ||
	    ends_with(canon, ".attn_norm.weight") ||
	    ends_with(canon, ".post_attention_norm.weight") ||
	    ends_with(canon, ".attn_q_norm.weight") ||
	    ends_with(canon, ".attn_k_norm.weight") ||
	    ends_with(canon, ".nextn.enorm.weight") ||
	    ends_with(canon, ".nextn.hnorm.weight") ||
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

namespace {
bool json_i32_any(const JsonValue *a, const JsonValue *b, const char *key, int32_t &out);
} /* namespace */

int hf_parse_model_config_json(const JsonValue &config_json,
			       ModelConfig &out_cfg,
			       std::string *err)
{
	out_cfg = ModelConfig{};
	const JsonValue *tc = pick_text_config(config_json);
	const JsonValue *rt = &config_json;

	std::string mtype;
	if (const JsonValue *mt = tc->find("model_type"); mt && mt->is_string())
		mtype = mt->as_string();
	else if (const JsonValue *mt2 = rt->find("model_type"); mt2 && mt2->is_string())
		mtype = mt2->as_string();

	bool is_whisper_arch = (mtype == "whisper");
	if (!is_whisper_arch) {
		if (const JsonValue *archs = rt->find("architectures");
		    archs && archs->is_array()) {
			for (const JsonValue &a : archs->as_array()) {
				if (a.is_string() &&
				    a.as_string() == "WhisperForConditionalGeneration") {
					is_whisper_arch = true;
					break;
				}
			}
		}
		/* MLX Whisper exports may omit model_type and use n_audio_state + n_text_state + n_mels. */
		if (!is_whisper_arch && mtype.empty() && rt->find("n_mels") &&
		    rt->find("n_audio_state") && rt->find("n_text_state")) {
			is_whisper_arch = true;
		}
	}
	if (is_whisper_arch) {
		out_cfg.arch = ArchKind::Whisper;
		out_cfg.arch_name = "whisper";
		out_cfg.encoder.task = ModelTask::SpeechToText;
		WhisperConfig &w = out_cfg.whisper;
		w = WhisperConfig{};

		get_u32_any(rt, tc, "num_mel_bins", w.num_mel_bins);
		get_u32_any(rt, tc, "n_mels", w.num_mel_bins);
		get_u32_any(rt, tc, "max_source_positions", w.max_source_positions);
		get_u32_any(rt, tc, "n_audio_ctx", w.max_source_positions);
		get_u32_any(rt, tc, "max_target_positions", w.max_target_positions);
		get_u32_any(rt, tc, "n_text_ctx", w.max_target_positions);
		get_u32_any(rt, tc, "d_model", w.d_model);
		if (w.d_model == 0u)
			get_u32_any(rt, tc, "n_audio_state", w.d_model);
		if (w.d_model == 0u)
			get_u32_any(rt, tc, "n_text_state", w.d_model);
		get_u32_any(rt, tc, "encoder_layers", w.encoder_layers);
		if (w.encoder_layers == 0u)
			get_u32_any(rt, tc, "n_audio_layer", w.encoder_layers);
		get_u32_any(rt, tc, "encoder_attention_heads", w.encoder_attention_heads);
		if (w.encoder_attention_heads == 0u)
			get_u32_any(rt, tc, "n_audio_head", w.encoder_attention_heads);
		get_u32_any(rt, tc, "encoder_ffn_dim", w.encoder_ffn_dim);
		if (w.encoder_ffn_dim == 0u && w.d_model > 0u)
			w.encoder_ffn_dim = w.d_model * 4u;
		get_u32_any(rt, tc, "decoder_layers", w.decoder_layers);
		if (w.decoder_layers == 0u)
			get_u32_any(rt, tc, "n_text_layer", w.decoder_layers);
		get_u32_any(rt, tc, "decoder_attention_heads", w.decoder_attention_heads);
		if (w.decoder_attention_heads == 0u)
			get_u32_any(rt, tc, "n_text_head", w.decoder_attention_heads);
		get_u32_any(rt, tc, "decoder_ffn_dim", w.decoder_ffn_dim);
		if (w.decoder_ffn_dim == 0u && w.d_model > 0u)
			w.decoder_ffn_dim = w.d_model * 4u;
		get_u32_any(rt, tc, "vocab_size", w.vocab_size);
		if (w.vocab_size == 0u)
			get_u32_any(rt, tc, "n_vocab", w.vocab_size);

		json_i32_any(rt, tc, "bos_token_id", w.bos_token_id);
		json_i32_any(rt, tc, "eos_token_id", w.eos_token_id);
		json_i32_any(rt, tc, "decoder_start_token_id", w.decoder_start_token_id);
		json_i32_any(rt, tc, "pad_token_id", w.pad_token_id);
		if (w.vocab_size > 0u)
			w.is_multilingual = (w.vocab_size >= 51865u);
		if (const JsonValue *ml = rt->find("is_multilingual"); ml && ml->is_bool())
			w.is_multilingual = ml->as_bool();

		auto parse_i32_vec = [](const JsonValue *arr, std::vector<int32_t> &dst) {
			if (!arr || !arr->is_array())
				return;
			dst.clear();
			for (const JsonValue &v : arr->as_array()) {
				if (v.is_number())
					dst.push_back(static_cast<int32_t>(v.as_int(0)));
			}
		};
		parse_i32_vec(rt->find("suppress_tokens"), w.suppress_tokens);
		parse_i32_vec(rt->find("begin_suppress_tokens"), w.begin_suppress_tokens);

		if (!w.valid()) {
			set_err(err, "incomplete or invalid Whisper config.json");
			return -EINVAL;
		}
		/* Mirror key dimensions on ModelConfig for shared telemetry/metadata. */
		out_cfg.vocab_size = w.vocab_size;
		out_cfg.d_model = w.d_model;
		out_cfg.n_layers = w.decoder_layers;
		out_cfg.n_heads = w.decoder_attention_heads;
		out_cfg.n_kv_heads = w.decoder_attention_heads;
		out_cfg.head_dim = w.decoder_head_dim();
		out_cfg.d_ff = w.decoder_ffn_dim;
		out_cfg.max_seq_len = w.max_target_positions;
		out_cfg.tied_embeddings = w.tied_embeddings;
		return 0;
	}

	if (mtype == "qwen3_tts") {
		out_cfg.arch = ArchKind::Qwen3Tts;
		out_cfg.arch_name = "qwen3_tts";
		out_cfg.encoder.task = ModelTask::TextToSpeech;
		Qwen3TtsConfig &t = out_cfg.tts;
		t = Qwen3TtsConfig{};

		if (const JsonValue *ms = rt->find("tts_model_size"); ms && ms->is_string())
			t.model_size = ms->as_string();
		if (const JsonValue *mt = rt->find("tts_model_type"); mt && mt->is_string()) {
			const std::string mts = tts_ascii_lower(mt->as_string());
			if (mts == "voice_design")
				t.mode = Qwen3TtsMode::VoiceDesign;
			else if (mts == "base")
				t.mode = Qwen3TtsMode::Base;
			else
				t.mode = Qwen3TtsMode::CustomVoice;
		}
		json_i32_any(rt, rt, "im_start_token_id", t.im_start_token_id);
		json_i32_any(rt, rt, "im_end_token_id", t.im_end_token_id);
		json_i32_any(rt, rt, "assistant_token_id", t.assistant_token_id);
		json_i32_any(rt, rt, "tts_bos_token_id", t.tts_bos_token_id);
		json_i32_any(rt, rt, "tts_eos_token_id", t.tts_eos_token_id);
		json_i32_any(rt, rt, "tts_pad_token_id", t.tts_pad_token_id);

		const JsonValue *tk = rt->find("talker_config");
		if (!tk || !tk->is_object()) {
			set_err(err, "missing talker_config in qwen3_tts config.json");
			return -EINVAL;
		}
		get_u32_any(tk, tk, "hidden_size", t.hidden_size);
		get_u32_any(tk, tk, "text_hidden_size", t.text_hidden_size);
		get_u32_any(tk, tk, "intermediate_size", t.intermediate_size);
		get_u32_any(tk, tk, "num_hidden_layers", t.num_hidden_layers);
		get_u32_any(tk, tk, "num_attention_heads", t.num_attention_heads);
		get_u32_any(tk, tk, "num_key_value_heads", t.num_key_value_heads);
		get_u32_any(tk, tk, "head_dim", t.head_dim);
		get_u32_any(tk, tk, "vocab_size", t.vocab_size);
		get_u32_any(tk, tk, "text_vocab_size", t.text_vocab_size);
		get_u32_any(tk, tk, "max_position_embeddings", t.max_position_embeddings);
		get_u32_any(tk, tk, "num_code_groups", t.num_code_groups);
		get_f32_any(tk, tk, "rms_norm_eps", t.rms_norm_eps);
		get_f32_any(tk, tk, "rope_theta", t.rope_theta);

		if (const JsonValue *rs = tk->find("rope_scaling"); rs && rs->is_object()) {
			if (const JsonValue *iv = rs->find("interleaved"); iv && iv->is_bool())
				t.mrope_interleaved = iv->as_bool();
			if (const JsonValue *ms = rs->find("mrope_section");
			    ms && ms->is_array() && ms->as_array().size() == 3u) {
				for (size_t i = 0u; i < 3u; ++i) {
					if (ms->as_array()[i].is_number())
						t.mrope_section[i] = static_cast<uint32_t>(
							ms->as_array()[i].as_int(0));
				}
			}
		}

		json_i32_any(tk, tk, "codec_pad_id", t.codec_pad_id);
		json_i32_any(tk, tk, "codec_bos_id", t.codec_bos_id);
		json_i32_any(tk, tk, "codec_eos_token_id", t.codec_eos_token_id);
		json_i32_any(tk, tk, "codec_think_id", t.codec_think_id);
		json_i32_any(tk, tk, "codec_nothink_id", t.codec_nothink_id);
		json_i32_any(tk, tk, "codec_think_bos_id", t.codec_think_bos_id);
		json_i32_any(tk, tk, "codec_think_eos_id", t.codec_think_eos_id);

		if (const JsonValue *sp = tk->find("spk_id"); sp && sp->is_object()) {
			for (const auto &kv : sp->as_object()) {
				if (kv.second.is_number()) {
					t.spk_id[tts_ascii_lower(kv.first)] =
						static_cast<int32_t>(kv.second.as_int(-1));
				}
			}
		}
		if (const JsonValue *sd = tk->find("spk_is_dialect"); sd && sd->is_object()) {
			for (const auto &kv : sd->as_object()) {
				if (kv.second.is_string() && !kv.second.as_string().empty()) {
					t.spk_is_dialect[tts_ascii_lower(kv.first)] =
						tts_ascii_lower(kv.second.as_string());
				}
			}
		}
		if (const JsonValue *cl = tk->find("codec_language_id"); cl && cl->is_object()) {
			for (const auto &kv : cl->as_object()) {
				if (kv.second.is_number()) {
					t.codec_language_id[tts_ascii_lower(kv.first)] =
						static_cast<int32_t>(kv.second.as_int(-1));
				}
			}
		}

		if (const JsonValue *cp = tk->find("code_predictor_config");
		    cp && cp->is_object()) {
			get_u32_any(cp, cp, "hidden_size", t.cp_hidden_size);
			get_u32_any(cp, cp, "intermediate_size", t.cp_intermediate_size);
			get_u32_any(cp, cp, "num_hidden_layers", t.cp_num_hidden_layers);
			get_u32_any(cp, cp, "num_attention_heads", t.cp_num_attention_heads);
			get_u32_any(cp, cp, "num_key_value_heads", t.cp_num_key_value_heads);
			get_u32_any(cp, cp, "head_dim", t.cp_head_dim);
			get_u32_any(cp, cp, "vocab_size", t.cp_vocab_size);
			get_u32_any(cp, cp, "num_code_groups", t.num_code_groups);
			get_f32_any(cp, cp, "rms_norm_eps", t.cp_rms_norm_eps);
			get_f32_any(cp, cp, "rope_theta", t.cp_rope_theta);
		}
		t.has_small_to_mtp_projection = (t.hidden_size != t.cp_hidden_size);

		if (const JsonValue *se = rt->find("speaker_encoder_config");
		    se && se->is_object()) {
			get_u32_any(se, se, "enc_dim", t.spk_enc_dim);
			get_u32_any(se, se, "sample_rate", t.spk_sample_rate);
			get_u32_any(se, se, "mel_dim", t.spk_mel_dim);
			get_u32_any(se, se, "enc_attention_channels", t.spk_attention_channels);
			get_u32_any(se, se, "enc_res2net_scale", t.spk_res2net_scale);
			get_u32_any(se, se, "enc_se_channels", t.spk_se_channels);
			auto parse_u32_arr5 = [](const JsonValue *a, std::array<uint32_t, 5> &dst) {
				if (!a || !a->is_array() || a->as_array().size() != 5u)
					return;
				for (size_t i = 0u; i < 5u; ++i) {
					if (a->as_array()[i].is_number() &&
					    a->as_array()[i].as_int(0) > 0)
						dst[i] = static_cast<uint32_t>(
							a->as_array()[i].as_int(0));
				}
			};
			parse_u32_arr5(se->find("enc_channels"), t.spk_channels);
			parse_u32_arr5(se->find("enc_kernel_sizes"), t.spk_kernel_sizes);
			parse_u32_arr5(se->find("enc_dilations"), t.spk_dilations);
		}
		if (t.spk_enc_dim == 0u)
			t.spk_enc_dim = t.hidden_size;

		if (!t.valid()) {
			set_err(err, "incomplete or invalid qwen3_tts config.json");
			return -EINVAL;
		}
		out_cfg.vocab_size = t.vocab_size;
		out_cfg.d_model = t.hidden_size;
		out_cfg.n_layers = t.num_hidden_layers;
		out_cfg.n_heads = t.num_attention_heads;
		out_cfg.n_kv_heads = t.num_key_value_heads;
		out_cfg.head_dim = t.head_dim;
		out_cfg.d_ff = t.intermediate_size;
		out_cfg.max_seq_len = t.max_position_embeddings;
		out_cfg.tied_embeddings = false;
		return 0;
	}

	if ((mtype.empty() || mtype == "kokoro") && rt->find("plbert") && rt->find("istftnet") &&
	    rt->find("vocab") && rt->find("n_token")) {
		out_cfg.arch = ArchKind::Kokoro;
		out_cfg.arch_name = "kokoro";
		out_cfg.encoder.task = ModelTask::TextToSpeech;
		KokoroConfig &k = out_cfg.kokoro;
		k = KokoroConfig{};

		get_u32_any(rt, rt, "dim_in", k.dim_in);
		get_u32_any(rt, rt, "hidden_dim", k.hidden_dim);
		get_u32_any(rt, rt, "max_conv_dim", k.max_conv_dim);
		get_u32_any(rt, rt, "max_dur", k.max_dur);
		get_bool_any(rt, rt, "multispeaker", k.multispeaker);
		get_u32_any(rt, rt, "n_layer", k.n_layer);
		get_u32_any(rt, rt, "n_mels", k.n_mels);
		get_u32_any(rt, rt, "n_token", k.n_token);
		get_u32_any(rt, rt, "style_dim", k.style_dim);
		get_u32_any(rt, rt, "text_encoder_kernel_size", k.text_encoder_kernel_size);

		const JsonValue *pb = rt->find("plbert");
		if (pb && pb->is_object()) {
			get_u32_any(pb, pb, "embedding_size", k.plbert.embedding_size);
			get_u32_any(pb, pb, "hidden_size", k.plbert.hidden_size);
			get_u32_any(pb, pb, "num_attention_heads", k.plbert.num_attention_heads);
			get_u32_any(pb, pb, "intermediate_size", k.plbert.intermediate_size);
			get_u32_any(pb, pb, "max_position_embeddings",
			            k.plbert.max_position_embeddings);
			get_u32_any(pb, pb, "num_hidden_layers", k.plbert.num_hidden_layers);
			get_u32_any(pb, pb, "type_vocab_size", k.plbert.type_vocab_size);
		}
		const JsonValue *ist = rt->find("istftnet");
		if (ist && ist->is_object()) {
			auto parse_u32_arr = [](const JsonValue *arr, std::vector<uint32_t> &dst) {
				if (!arr || !arr->is_array())
					return;
				dst.clear();
				for (const JsonValue &v : arr->as_array()) {
					if (v.is_number() && v.as_int(0) > 0)
						dst.push_back(static_cast<uint32_t>(v.as_int(0)));
				}
			};
			parse_u32_arr(ist->find("upsample_rates"), k.istftnet.upsample_rates);
			parse_u32_arr(ist->find("upsample_kernel_sizes"),
			              k.istftnet.upsample_kernel_sizes);
			parse_u32_arr(ist->find("resblock_kernel_sizes"),
			              k.istftnet.resblock_kernel_sizes);
			get_u32_any(ist, ist, "gen_istft_hop_size", k.istftnet.gen_istft_hop_size);
			get_u32_any(ist, ist, "gen_istft_n_fft", k.istftnet.gen_istft_n_fft);
			get_u32_any(ist, ist, "upsample_initial_channel",
			            k.istftnet.upsample_initial_channel);
			if (const JsonValue *rds = ist->find("resblock_dilation_sizes");
			    rds && rds->is_array()) {
				k.istftnet.resblock_dilation_sizes.clear();
				for (const JsonValue &row : rds->as_array()) {
					std::vector<uint32_t> drow;
					parse_u32_arr(&row, drow);
					k.istftnet.resblock_dilation_sizes.push_back(
						std::move(drow));
				}
			}
		}
		const JsonValue *vb = rt->find("vocab");
		if (vb && vb->is_object()) {
			for (const auto &kv : vb->as_object()) {
				if (kv.second.is_number()) {
					const int64_t tid = kv.second.as_int(-1);
					if (tid > 0 && tid < static_cast<int64_t>(k.n_token))
						k.vocab[kv.first] = static_cast<int32_t>(tid);
				}
			}
		}
		if (!k.valid()) {
			set_err(err, "incomplete or invalid Kokoro config.json");
			return -EINVAL;
		}
		out_cfg.vocab_size = k.n_token;
		out_cfg.d_model = k.hidden_dim;
		out_cfg.n_layers = k.plbert.num_hidden_layers;
		out_cfg.n_heads = k.plbert.num_attention_heads;
		out_cfg.n_kv_heads = k.plbert.num_attention_heads;
		out_cfg.head_dim = k.plbert.hidden_size / k.plbert.num_attention_heads;
		out_cfg.d_ff = k.plbert.intermediate_size;
		out_cfg.max_seq_len = k.plbert.max_position_embeddings;
		out_cfg.tied_embeddings = false;
		return 0;
	}

	bool is_parakeet_arch = (mtype == "parakeet");
	if (!is_parakeet_arch) {
		const JsonValue *tgt = rt->find("target");
		if (!tgt || !tgt->is_string())
			tgt = rt->find("_target_");
		if (tgt && tgt->is_string()) {
			const std::string &ts = tgt->as_string();
			if (ts == "nemo.collections.asr.models.rnnt_bpe_models."
			          "EncDecRNNTBPEModel" ||
			    ends_with(ts, ".EncDecRNNTBPEModel")) {
				is_parakeet_arch = true;
			}
		}
	}
	if (is_parakeet_arch) {
		out_cfg.arch = ArchKind::Parakeet;
		out_cfg.arch_name = "parakeet";
		out_cfg.encoder.task = ModelTask::SpeechToText;
		ParakeetConfig &p = out_cfg.parakeet;
		p = ParakeetConfig{};

		get_u32_any(rt, rt, "sample_rate", p.mel.sample_rate);
		if (const JsonValue *pp = rt->find("preprocessor"); pp && pp->is_object()) {
			get_u32_any(pp, pp, "sample_rate", p.mel.sample_rate);
			get_u32_any(pp, pp, "features", p.mel.features);
			get_u32_any(pp, pp, "n_fft", p.mel.n_fft);
			get_f32_any(pp, pp, "window_size", p.mel.window_size_sec);
			get_f32_any(pp, pp, "window_stride", p.mel.window_stride_sec);
			if (const JsonValue *pe = pp->find("preemph"); pe && pe->is_null())
				p.mel.preemph = 0.0f;
			else
				get_f32_any(pp, pp, "preemph", p.mel.preemph);
			get_bool_any(pp, pp, "periodic_window", p.mel.periodic_window);
			get_f32_any(pp, pp, "log_zero_guard_value", p.mel.log_zero_guard_value);
			get_bool_any(pp, pp, "log", p.mel.log);
			if (const JsonValue *norm = pp->find("normalize");
			    norm && norm->is_null()) {
				p.mel.normalize_per_feature = false;
			} else if (norm && norm->is_string()) {
				const std::string &ns = norm->as_string();
				if (ns == "per_feature") {
					p.mel.normalize_per_feature = true;
				} else if (ns == "none" || ns == "NA" || ns.empty()) {
					p.mel.normalize_per_feature = false;
				} else {
					set_err(err,
					        "unsupported Parakeet preprocessor.normalize: '" +
					                ns + "'");
					return -ENOTSUP;
				}
			} else if (norm) {
				set_err(err, "invalid Parakeet preprocessor.normalize type");
				return -EINVAL;
			}
			if (const JsonValue *win = pp->find("window"); win && win->is_string()) {
				if (win->as_string() != "hann") {
					set_err(err, "unsupported Parakeet preprocessor.window: '" +
					                     win->as_string() + "'");
					return -ENOTSUP;
				}
			}
		}
		p.feat_in = p.mel.features;

		if (const JsonValue *enc = rt->find("encoder"); enc && enc->is_object()) {
			get_u32_any(enc, enc, "feat_in", p.feat_in);
			get_u32_any(enc, enc, "n_layers", p.n_layers);
			get_u32_any(enc, enc, "d_model", p.d_model);
			get_u32_any(enc, enc, "n_heads", p.n_heads);
			get_u32_any(enc, enc, "ff_expansion_factor", p.ff_expansion_factor);
			get_u32_any(enc, enc, "subsampling_factor", p.subsampling_factor);
			get_u32_any(enc, enc, "subsampling_conv_channels",
			            p.subsampling_conv_channels);
			get_u32_any(enc, enc, "conv_kernel_size", p.conv_kernel_size);
			get_u32_any(enc, enc, "pos_emb_max_len", p.pos_emb_max_len);
			get_bool_any(enc, enc, "use_bias", p.use_bias);
			get_bool_any(enc, enc, "xscaling", p.xscaling);
			if (const JsonValue *sub = enc->find("subsampling");
			    sub && sub->is_string() && sub->as_string() != "dw_striding") {
				set_err(err, "unsupported Parakeet encoder.subsampling: '" +
				                     sub->as_string() + "'");
				return -ENOTSUP;
			}
			if (const JsonValue *cn = enc->find("conv_norm_type");
			    cn && cn->is_string() && cn->as_string() != "batch_norm") {
				set_err(err, "unsupported Parakeet encoder.conv_norm_type: '" +
				                     cn->as_string() + "'");
				return -ENOTSUP;
			}
			if (const JsonValue *sa = enc->find("self_attention_model");
			    sa && sa->is_string() && sa->as_string() != "rel_pos") {
				set_err(err,
				        "unsupported Parakeet encoder.self_attention_model: '" +
				                sa->as_string() + "'");
				return -ENOTSUP;
			}
		}

		if (const JsonValue *dec = rt->find("decoder"); dec && dec->is_object()) {
			get_u32_any(dec, dec, "vocab_size", p.vocab_size);
			get_bool_any(dec, dec, "blank_as_pad", p.blank_as_pad);
			if (const JsonValue *pn = dec->find("prednet"); pn && pn->is_object()) {
				get_u32_any(pn, pn, "pred_hidden", p.pred_hidden);
				get_u32_any(pn, pn, "pred_rnn_layers", p.pred_rnn_layers);
			}
		}

		p.joint_encoder_hidden = p.d_model;
		p.joint_pred_hidden = p.pred_hidden;
		if (const JsonValue *jnt = rt->find("joint"); jnt && jnt->is_object()) {
			get_u32_any(jnt, jnt, "num_classes", p.num_classes);
			get_u32_any(jnt, jnt, "num_extra_outputs", p.num_extra_outputs);
			if (const JsonValue *jn = jnt->find("jointnet"); jn && jn->is_object()) {
				get_u32_any(jn, jn, "joint_hidden", p.joint_hidden);
				get_u32_any(jn, jn, "encoder_hidden", p.joint_encoder_hidden);
				get_u32_any(jn, jn, "pred_hidden", p.joint_pred_hidden);
				if (const JsonValue *act = jn->find("activation");
				    act && act->is_string() && act->as_string() != "relu") {
					set_err(err, "unsupported Parakeet jointnet.activation: '" +
					                     act->as_string() + "'");
					return -ENOTSUP;
				}
			}
			const JsonValue *voc = jnt->find("vocabulary");
			if (!voc) {
				if (const JsonValue *dec2 = rt->find("decoder");
				    dec2 && dec2->is_object())
					voc = dec2->find("vocabulary");
			}
			if (!voc || !voc->is_array() || voc->as_array().empty()) {
				set_err(err, "missing or invalid Parakeet vocabulary array");
				return -EINVAL;
			}
			{
				p.vocabulary.clear();
				p.vocabulary.reserve(voc->as_array().size());
				for (const JsonValue &item : voc->as_array()) {
					if (!item.is_string()) {
						set_err(err, "non-string entry in Parakeet "
						             "joint.vocabulary");
						return -EINVAL;
					}
					p.vocabulary.push_back(item.as_string());
				}
			}
		}

		if (p.vocab_size == 0u && p.num_classes > 0u)
			p.vocab_size = p.num_classes;
		if (p.num_classes == 0u && p.vocab_size > 0u)
			p.num_classes = p.vocab_size;
		p.blank_id = static_cast<int32_t>(p.vocab_size);

		const JsonValue *dur_arr = nullptr;
		if (const JsonValue *dk = rt->find("decoding"); dk && dk->is_object())
			dur_arr = dk->find("durations");
		if (!dur_arr) {
			if (const JsonValue *md = rt->find("model_defaults"); md && md->is_object())
				dur_arr = md->find("tdt_durations");
		}
		if (dur_arr) {
			if (!dur_arr->is_array() || dur_arr->as_array().empty()) {
				set_err(err, "invalid Parakeet TDT durations array");
				return -EINVAL;
			}
			p.durations.clear();
			for (const JsonValue &dv : dur_arr->as_array()) {
				if (!dv.is_int() || dv.as_int(-1) < 0 || dv.as_int(-1) > 1000) {
					set_err(err, "invalid duration entry in Parakeet config");
					return -EINVAL;
				}
				p.durations.push_back(static_cast<uint32_t>(dv.as_int(0)));
			}
			p.num_extra_outputs = static_cast<uint32_t>(p.durations.size());
		}

		if (p.vocabulary.empty() || p.vocabulary.size() != p.vocab_size) {
			set_err(err, "Parakeet vocabulary missing or length != vocab_size");
			return -EINVAL;
		}
		if (!p.valid()) {
			set_err(err, "incomplete or invalid Parakeet config.json");
			return -EINVAL;
		}
		out_cfg.vocab_size = p.vocab_size;
		out_cfg.d_model = p.d_model;
		out_cfg.n_layers = p.n_layers;
		out_cfg.n_heads = p.n_heads;
		out_cfg.n_kv_heads = p.n_heads;
		out_cfg.head_dim = p.head_dim();
		out_cfg.d_ff = p.d_ff();
		out_cfg.max_seq_len = p.pos_emb_max_len;
		out_cfg.tied_embeddings = false;
		return 0;
	}

	bool is_bidir_gemma3 = false;
	if (mtype == "gemma3_text" || mtype == "gemma3")
		get_bool_any(tc, rt, "use_bidirectional_attention", is_bidir_gemma3);
	if (encoder_hf_model_type_supported(mtype) &&
	    ((mtype != "gemma3_text" && mtype != "gemma3") || is_bidir_gemma3)) {
		const int erc = encoder_parse_hf_config(config_json, tc, out_cfg, err);
		if (erc != 0)
			return erc;
		constexpr uint32_t kMaxEncoderLayers = 4096u;
		if (out_cfg.n_layers == 0u || out_cfg.n_layers > kMaxEncoderLayers) {
			set_err(err,
			        "invalid or excessive num_hidden_layers in encoder config.json");
			return -EINVAL;
		}
		if (out_cfg.vocab_size == 0u || out_cfg.d_model == 0u || out_cfg.n_heads == 0u ||
		    out_cfg.head_dim == 0u || out_cfg.d_ff == 0u || out_cfg.max_seq_len == 0u) {
			set_err(err, "incomplete encoder dimensions in config.json");
			return -EINVAL;
		}
		out_cfg.layer_kinds.assign(out_cfg.n_layers, LayerKind::FullAttention);
		out_cfg.rotary_dim = out_cfg.encoder.use_rope ? out_cfg.head_dim : 0u;
		return 0;
	}

	out_cfg.arch_name = mtype;
	if (mtype == "qwen3_5_moe" || mtype == "qwen3_5_moe_text")
		out_cfg.arch = ArchKind::Qwen35Moe;
	else if (mtype == "qwen3_5" || mtype == "qwen3_5_text")
		out_cfg.arch = ArchKind::Qwen35;
	else if (mtype == "qwen4exp" || mtype == "qwen4_exp" ||
		 mtype == "qwen4_moe" || mtype == "qwen4_moe_text" ||
		 mtype == "qwen3_8_next" || mtype == "qwen3_8_flash")
		out_cfg.arch = ArchKind::Qwen4Exp;
	else if (mtype == "qwen3" || mtype == "qwen3_moe")
		out_cfg.arch = ArchKind::Qwen3;
	else if (mtype == "qwen2" || mtype == "qwen2_5_omni" || mtype == "qwen2_5_omni_thinker" ||
	         mtype == "qwen2_5_omni_text")
		out_cfg.arch = ArchKind::Qwen2;
	else if (mtype == "llama")
		out_cfg.arch = ArchKind::Llama;
	else if (mtype == "mistral" || mtype == "mistral3" || mtype == "ministral" ||
	         mtype == "ministral3" || mtype == "mixtral")
		out_cfg.arch = ArchKind::Mistral;
	else if (mtype == "gemma3n" || mtype == "gemma3n_text")
		out_cfg.arch = ArchKind::Gemma3n;
	else if (mtype == "gemma" || mtype == "gemma2" || mtype == "gemma3" ||
	         mtype == "gemma3_text")
		out_cfg.arch = ArchKind::Gemma;
	else if (mtype == "phi3" || mtype == "phi4")
		out_cfg.arch = ArchKind::Phi3;
	else if (mtype == "gpt_oss")
		out_cfg.arch = ArchKind::GptOss;
	else if (mtype == "llama4" || mtype == "llama4_text")
		out_cfg.arch = ArchKind::Llama4;
	else if (mtype == "gemma4" || mtype == "gemma4_text")
		out_cfg.arch = ArchKind::Gemma4;
	else if (mtype == "minimax_m2")
		out_cfg.arch = ArchKind::MiniMaxM2;
	else if (mtype == "cohere" || mtype == "cohere2")
		out_cfg.arch = ArchKind::Cohere;
	else if (mtype == "nemotron_h")
		out_cfg.arch = ArchKind::NemotronH;
	else if (mtype == "lfm2" || mtype == "lfm2_moe")
		out_cfg.arch = ArchKind::Lfm2;
	else if (mtype == "granitemoehybrid")
		out_cfg.arch = ArchKind::GraniteHybrid;
	else if (mtype == "bamba")
		out_cfg.arch = ArchKind::Bamba;
	else if (glm5_hf_model_type_supported(mtype))
		out_cfg.arch = ArchKind::Glm5Next;
	else if (mla_hf_model_type_supported(mtype, tc, rt))
		out_cfg.arch = ArchKind::DeepSeekMla;
	else {
		set_err(err, "unsupported model_type: '" + mtype + "'");
		return -ENOTSUP;
	}
	const bool is_gemma3_hf = (mtype == "gemma3" || mtype == "gemma3_text");
	if (is_gemma3_hf) {
		out_cfg.vocab_size = 262208u;
		out_cfg.n_layers = 26u;
		out_cfg.n_heads = 8u;
		out_cfg.n_kv_heads = 4u;
		out_cfg.head_dim = 256u;
		out_cfg.max_seq_len = 131072u;
		out_cfg.rope_theta = 1000000.0f;
		out_cfg.sliding_window = 4096u;
	}
	if (out_cfg.arch == ArchKind::MiniMaxM2) {
		out_cfg.rms_eps = 1e-6f;
		out_cfg.rope_theta = 5000000.0f;
	} else if (out_cfg.arch == ArchKind::Cohere) {
		out_cfg.rms_eps = 1e-5f;
		out_cfg.rope_theta = (mtype == "cohere2") ? 10000.0f : 500000.0f;
	} else if (out_cfg.arch == ArchKind::NemotronH) {
		out_cfg.rms_eps = 1e-5f;
		out_cfg.rope_theta = 10000.0f;
	} else if (out_cfg.arch == ArchKind::Lfm2) {
		out_cfg.rms_eps = 1e-5f;
		out_cfg.rope_theta = 1000000.0f;
		out_cfg.tied_embeddings = true;
	} else if (out_cfg.arch == ArchKind::GraniteHybrid) {
		out_cfg.rms_eps = 1e-6f;
		out_cfg.rope_theta = 10000.0f;
	} else if (out_cfg.arch == ArchKind::Bamba) {
		out_cfg.rms_eps = 1e-5f;
		out_cfg.rope_theta = 10000.0f;
	} else if (out_cfg.arch == ArchKind::Gemma3n) {
		out_cfg.vocab_size = 262400u;
		out_cfg.n_layers = 35u;
		out_cfg.d_model = 2048u;
		out_cfg.d_ff = 16384u;
		out_cfg.n_heads = 8u;
		out_cfg.n_kv_heads = 2u;
		out_cfg.max_seq_len = 32768u;
		out_cfg.rms_eps = 1e-6f;
		out_cfg.rope_theta = 1000000.0f;
		out_cfg.sliding_window = 512u;
		out_cfg.tied_embeddings = true;
	}

	get_u32_any(tc, rt, "vocab_size", out_cfg.vocab_size);
	get_u32_any(tc, rt, "num_hidden_layers", out_cfg.n_layers);
	if (out_cfg.arch == ArchKind::NemotronH) {
		if (const JsonValue *lbt = tc->find("layers_block_type");
		    lbt && lbt->is_array() && !lbt->as_array().empty()) {
			out_cfg.n_layers = static_cast<uint32_t>(lbt->as_array().size());
		} else {
			std::string pat;
			if (get_str_any(tc, rt, "hybrid_override_pattern", pat) && !pat.empty())
				out_cfg.n_layers = static_cast<uint32_t>(pat.size());
		}
	}
	constexpr uint32_t kMaxModelLayers = 4096u;
	if (out_cfg.n_layers > kMaxModelLayers) {
		set_err(err, "num_hidden_layers exceeds maximum supported layer count (4096)");
		return -EINVAL;
	}
	get_u32_any(tc, rt, "hidden_size", out_cfg.d_model);
	if (!get_u32_any(tc, rt, "intermediate_size", out_cfg.d_ff))
		get_u32_any(tc, rt, "block_ff_dim", out_cfg.d_ff);
	get_u32_any(tc, rt, "num_attention_heads", out_cfg.n_heads);
	const bool explicit_kv_heads =
		get_u32_any(tc, rt, "num_key_value_heads", out_cfg.n_kv_heads);
	if (out_cfg.n_kv_heads == 0u ||
	    (!explicit_kv_heads && out_cfg.n_heads > 0u && out_cfg.n_kv_heads > out_cfg.n_heads))
		out_cfg.n_kv_heads = out_cfg.n_heads;
	get_u32_any(tc, rt, "head_dim", out_cfg.head_dim);
	if (out_cfg.head_dim == 0u && out_cfg.n_heads > 0u)
		out_cfg.head_dim = out_cfg.d_model / out_cfg.n_heads;
	get_u32_any(tc, rt, "max_position_embeddings", out_cfg.max_seq_len);
	get_f32_any(tc, rt, "rms_norm_eps", out_cfg.rms_eps);
	if (out_cfg.arch == ArchKind::Cohere)
		get_f32_any(tc, rt, "layer_norm_eps", out_cfg.rms_eps);
	else if (out_cfg.arch == ArchKind::NemotronH)
		get_f32_any(tc, rt, "layer_norm_epsilon", out_cfg.rms_eps);
	else if (out_cfg.arch == ArchKind::Lfm2)
		get_f32_any(tc, rt, "norm_eps", out_cfg.rms_eps);
	if (!std::isfinite(out_cfg.rms_eps) || out_cfg.rms_eps <= 0.0f) {
		set_err(err, "invalid non-positive or non-finite norm epsilon in config.json");
		return -EINVAL;
	}
	bool has_explicit_rope_theta = get_f32_any(tc, rt, "rope_theta", out_cfg.rope_theta);
	if (out_cfg.arch == ArchKind::Gemma || out_cfg.arch == ArchKind::Gemma4 ||
	    out_cfg.arch == ArchKind::Gemma3n || out_cfg.arch == ArchKind::Cohere)
		out_cfg.tied_embeddings = true;
	if (!get_bool_any(tc, rt, "tie_word_embeddings", out_cfg.tied_embeddings))
		get_bool_any(tc, rt, "tie_embedding", out_cfg.tied_embeddings);
	get_bool_any(tc, rt, "attention_bias", out_cfg.has_qkv_bias);
	get_u32_any(tc, rt, "mtp_num_hidden_layers", out_cfg.n_mtp_layers);

	float partial_rotary = 1.0f;
	bool has_partial_rotary = get_f32_any(tc, rt, "partial_rotary_factor", partial_rotary);
	const JsonValue *rp_top = tc->find("rope_parameters");
	if ((!rp_top || !rp_top->is_object()) && rt != tc)
		rp_top = rt->find("rope_parameters");
	if (rp_top && rp_top->is_object()) {
		const JsonValue *rp_full = rp_top;
		if (const JsonValue *fa = rp_top->find("full_attention"); fa && fa->is_object())
			rp_full = fa;
		if (const JsonValue *th = rp_full->find("rope_theta"); th && th->is_number()) {
			out_cfg.rope_theta = static_cast<float>(th->as_double(out_cfg.rope_theta));
			has_explicit_rope_theta = true;
		}
		if (const JsonValue *prf = rp_full->find("partial_rotary_factor");
		    prf && prf->is_number()) {
			partial_rotary = static_cast<float>(prf->as_double(partial_rotary));
			has_partial_rotary = true;
		}
	}
	if (out_cfg.arch == ArchKind::Bamba && !has_partial_rotary) {
		partial_rotary = 0.5f;
		has_partial_rotary = true;
	}
	if (has_partial_rotary &&
	    (!std::isfinite(partial_rotary) || partial_rotary <= 0.0f || partial_rotary > 1.0f)) {
		set_err(err, "invalid partial_rotary_factor in config.json");
		return -EINVAL;
	}
	if (out_cfg.arch == ArchKind::Gemma4) {
		/* Gemma 4 global proportional RoPE spans global_head_dim (resolved below). */
		out_cfg.rotary_dim = out_cfg.head_dim;
	} else {
		out_cfg.rotary_dim =
			static_cast<uint32_t>(std::lround(out_cfg.head_dim * partial_rotary));
		if (has_partial_rotary &&
		    (out_cfg.rotary_dim < 2u || (out_cfg.rotary_dim & 1u) != 0u ||
		     out_cfg.rotary_dim > out_cfg.head_dim)) {
			set_err(err, "partial_rotary_factor yields invalid odd or out-of-range "
			             "rotary_dim");
			return -EINVAL;
		}
		if (out_cfg.arch == ArchKind::MiniMaxM2) {
			uint32_t explicit_rot_dim = 0u;
			if (get_u32_any(tc, rt, "rotary_dim", explicit_rot_dim)) {
				if (explicit_rot_dim < 2u || (explicit_rot_dim & 1u) != 0u ||
				    explicit_rot_dim > out_cfg.head_dim) {
					set_err(err,
					        "invalid rotary_dim in MiniMax-M2 config.json");
					return -EINVAL;
				}
				if (!has_partial_rotary)
					out_cfg.rotary_dim = explicit_rot_dim;
			}
		}
		if (out_cfg.rotary_dim == 0u || out_cfg.rotary_dim > out_cfg.head_dim)
			out_cfg.rotary_dim = out_cfg.head_dim;
	}

	out_cfg.rope_neox =
		(out_cfg.arch != ArchKind::Llama && out_cfg.arch != ArchKind::OrpheusTts &&
	         out_cfg.arch != ArchKind::Llama4 && out_cfg.arch != ArchKind::Cohere);

	if (!get_u32_any(tc, rt, "num_experts", out_cfg.n_experts) &&
	    !get_u32_any(tc, rt, "num_local_experts", out_cfg.n_experts))
		get_u32_any(tc, rt, "n_routed_experts", out_cfg.n_experts);
	if (!get_u32_any(tc, rt, "num_experts_per_tok", out_cfg.n_experts_used) &&
	    !get_u32_any(tc, rt, "experts_per_token", out_cfg.n_experts_used))
		get_u32_any(tc, rt, "top_k_experts", out_cfg.n_experts_used);
	if (out_cfg.arch == ArchKind::Gemma4) {
		bool enable_moe = (out_cfg.n_experts > 0u);
		if (get_bool_any(tc, rt, "enable_moe_block", enable_moe) && !enable_moe) {
			out_cfg.n_experts = 0u;
			out_cfg.n_experts_used = 0u;
		}
	}
	get_u32_any(tc, rt, "moe_intermediate_size", out_cfg.d_ff_expert);
	if (out_cfg.n_experts > 0u && out_cfg.d_ff_expert == 0u)
		out_cfg.d_ff_expert = out_cfg.d_ff;
	if (!get_u32_any(tc, rt, "shared_expert_intermediate_size", out_cfg.d_ff_shared) &&
	    !get_u32_any(tc, rt, "moe_shared_expert_intermediate_size", out_cfg.d_ff_shared))
		get_u32_any(tc, rt, "shared_intermediate_size", out_cfg.d_ff_shared);
	if (out_cfg.n_experts > 0u && out_cfg.arch == ArchKind::Qwen35)
		out_cfg.arch = ArchKind::Qwen35Moe;
	if (out_cfg.d_ff_shared > 0u)
		out_cfg.has_shared_expert = true;
	out_cfg.expert_weights_norm = true;
	get_bool_any(tc, rt, "norm_topk_prob", out_cfg.expert_weights_norm);
	if (out_cfg.arch == ArchKind::MiniMaxM2) {
		out_cfg.qk_norm_full_dim = true;
		out_cfg.has_qk_norm = true;
		out_cfg.moe_router_sigmoid = true;
		out_cfg.has_router_bias = true;
		out_cfg.norm_topk_prob = out_cfg.expert_weights_norm;
		out_cfg.n_group = 1u;
		out_cfg.topk_group = 1u;
		out_cfg.routed_scaling_factor = 1.0f;
	}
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
		out_cfg.ssm_qkv_dim   = static_cast<uint32_t>(qkv64);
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
			const bool has_ple_hdim = get_u32_any(tc, rt, "ple_head_dim", out_cfg.ple_head_dim);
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
			auto parse_first_tok_id = [&](const JsonValue *obj, const char *key, int32_t &out_id) -> bool {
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
							if (iv >= 0 && iv <= std::numeric_limits<int32_t>::max()) {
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
				parse_first_tok_id(rt, "image_token_id", out_cfg.ple_image_token_id);
		}
	}

	if (out_cfg.arch == ArchKind::DeepSeekMla) {
		const int mrc = mla_apply_hf_config(tc, rt, out_cfg, err);
		if (mrc != 0)
			return mrc;
	} else if (out_cfg.arch == ArchKind::Glm5Next) {
		const int grc = glm5_apply_hf_config(tc, rt, out_cfg, err);
		if (grc != 0)
			return grc;
	} else {
		/* Generalized per-layer SWA & RoPE scaling (non-MLA, non-Glm5) */
		auto find_val_any = [&](const char *k) -> const JsonValue * {
			if (const JsonValue *v = tc->find(k); v && !v->is_null())
				return v;
			if (rt != tc) {
				if (const JsonValue *v = rt->find(k); v && !v->is_null())
					return v;
			}
			return nullptr;
		};

		const bool has_sw_key = (tc->find("sliding_window") != nullptr) ||
		                        (rt != tc && rt->find("sliding_window") != nullptr);
		get_u32_any(tc, rt, "sliding_window", out_cfg.sliding_window);
		if (mtype == "cohere2" && out_cfg.sliding_window == 0u && !has_sw_key)
			out_cfg.sliding_window = 4096u;
		get_f32_any(tc, rt, "rope_local_base_freq", out_cfg.rope_theta_local);
		if (const JsonValue *rp = find_val_any("rope_parameters"); rp && rp->is_object()) {
			if (const JsonValue *sa = rp->find("sliding_attention");
			    sa && sa->is_object()) {
				float sa_theta = 0.0f;
				if (get_f32_any(sa, nullptr, "rope_theta", sa_theta))
					out_cfg.rope_theta_local = sa_theta;
			}
		}
		if (out_cfg.rope_theta_local < 0.0f || !std::isfinite(out_cfg.rope_theta_local)) {
			set_err(err, "invalid rope_local_base_freq in config.json");
			return -EINVAL;
		}
		bool use_swa_present = false;
		bool use_swa_val = true;
		if (const JsonValue *usw = find_val_any("use_sliding_window");
		    usw && usw->is_bool()) {
			use_swa_present = true;
			use_swa_val = usw->as_bool(true);
		}

		if (const JsonValue *lt = find_val_any("layer_types")) {
			if (!lt->is_array() || lt->as_array().size() != out_cfg.n_layers) {
				set_err(err,
				        "layer_types array length must match num_hidden_layers");
				return -EINVAL;
			}
			bool has_swa_entry = false;
			for (const JsonValue &el : lt->as_array()) {
				if (el.is_string() && el.as_string() == "sliding_attention") {
					has_swa_entry = true;
					break;
				}
			}
			if (has_swa_entry) {
				out_cfg.layer_sliding_windows.assign(out_cfg.n_layers, 0u);
				for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
					const JsonValue &el = lt->as_array()[l];
					if (el.is_string() && el.as_string() == "sliding_attention")
						out_cfg.layer_sliding_windows[l] =
							out_cfg.sliding_window;
				}
			} else {
				/* Explicit layer_types with no sliding_attention entries disables scalar sliding_window. */
				out_cfg.sliding_window = 0u;
			}
		} else if (use_swa_present && !use_swa_val) {
			/* Qwen2 / DeepSeek-R1-Distill checkpoints carry a non-zero sliding_window with use_sliding_window=false. */
			out_cfg.sliding_window = 0u;
		} else if (out_cfg.sliding_window > 0u) {
			if (const JsonValue *pat = find_val_any("sliding_window_pattern")) {
				if (pat->is_array()) {
					if (pat->as_array().size() != out_cfg.n_layers) {
						set_err(err, "sliding_window_pattern array length "
						             "must match num_hidden_layers");
						return -EINVAL;
					}
					out_cfg.layer_sliding_windows.assign(out_cfg.n_layers, 0u);
					for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
						const JsonValue &el = pat->as_array()[l];
						const bool swa = el.is_bool() ? el.as_bool(false)
						                              : (el.is_number() &&
						                                 el.as_int(0) != 0);
						out_cfg.layer_sliding_windows[l] =
							swa ? out_cfg.sliding_window : 0u;
					}
				} else if (pat->is_number()) {
					const int64_t period = pat->as_int(0);
					if (period <= 0) {
						set_err(err, "invalid non-positive "
						             "sliding_window_pattern in "
						             "config.json");
						return -EINVAL;
					}
					out_cfg.layer_sliding_windows.assign(out_cfg.n_layers, 0u);
					for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
						const bool is_full =
							(((l + 1u) %
						          static_cast<uint32_t>(period)) == 0u);
						out_cfg.layer_sliding_windows[l] =
							is_full ? 0u : out_cfg.sliding_window;
					}
				}
			} else if (use_swa_present && use_swa_val) {
				uint32_t max_win_layers = 0u;
				if (get_u32_any(tc, rt, "max_window_layers", max_win_layers)) {
					if (max_win_layers >= out_cfg.n_layers) {
						out_cfg.sliding_window = 0u;
					} else if (max_win_layers > 0u) {
						out_cfg.layer_sliding_windows.assign(
							out_cfg.n_layers, 0u);
						for (uint32_t l = max_win_layers;
						     l < out_cfg.n_layers; l++)
							out_cfg.layer_sliding_windows[l] =
								out_cfg.sliding_window;
					}
				}
			}
			if (mtype == "cohere2" && out_cfg.sliding_window > 0u &&
			    out_cfg.layer_sliding_windows.empty()) {
				out_cfg.layer_sliding_windows.assign(out_cfg.n_layers, 0u);
				for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
					const bool is_full = (((l + 1u) % 4u) == 0u);
					out_cfg.layer_sliding_windows[l] =
						is_full ? 0u : out_cfg.sliding_window;
				}
			}
		}
		if (out_cfg.arch == ArchKind::Cohere) {
			out_cfg.use_layer_norm = true;
			out_cfg.parallel_attn_ffn = true;
			out_cfg.logit_scale = 0.0625f;
			if (get_f32_any(tc, rt, "logit_scale", out_cfg.logit_scale)) {
				if (!std::isfinite(out_cfg.logit_scale) ||
				    out_cfg.logit_scale <= 0.0f) {
					set_err(err, "invalid non-positive or non-finite "
					             "logit_scale in config.json");
					return -EINVAL;
				}
			}
			bool use_qk_norm = false;
			get_bool_any(tc, rt, "use_qk_norm", use_qk_norm);
			if (use_qk_norm) {
				out_cfg.has_qk_norm = true;
				out_cfg.qk_norm_per_head_layernorm = true;
			}
			if (mtype == "cohere2") {
				out_cfg.layer_use_rope.assign(out_cfg.n_layers, 1u);
				for (uint32_t l = 0u; l < out_cfg.n_layers; l++)
					out_cfg.layer_use_rope[l] =
						out_cfg.is_swa_layer(l) ? 1u : 0u;
			}
		}
		if (out_cfg.arch == ArchKind::Phi3 && out_cfg.layer_sliding_windows.empty() &&
		    out_cfg.max_seq_len > 0u && out_cfg.sliding_window >= out_cfg.max_seq_len) {
			/* Phi-3.5 / Phi-4-mini ship sentinel sliding_window >= max_seq_len for full attention. */
			out_cfg.sliding_window = 0u;
		}
		if (out_cfg.arch == ArchKind::GptOss) {
			out_cfg.has_attn_sinks = true;
			out_cfg.moe_softmax_after_topk = true;
			out_cfg.moe_router_bias_pre_gate = true;
			out_cfg.moe_gate_up_interleaved = true;
			out_cfg.ffn_act = FfnActivation::GptOssSwiGlu;
			out_cfg.swiglu_limit = 7.0f;
			out_cfg.swiglu_alpha = 1.702f;
			out_cfg.swiglu_up_bias = 1.0f;
			if (get_f32_any(tc, rt, "swiglu_limit", out_cfg.swiglu_limit)) {
				if (!std::isfinite(out_cfg.swiglu_limit) ||
				    out_cfg.swiglu_limit < 0.0f) {
					set_err(err, "invalid negative or non-finite swiglu_limit "
					             "in config.json");
					return -EINVAL;
				}
			}
			if (out_cfg.sliding_window > 0u && out_cfg.layer_sliding_windows.empty()) {
				out_cfg.layer_sliding_windows.assign(out_cfg.n_layers, 0u);
				for (uint32_t l = 0u; l < out_cfg.n_layers; l++)
					out_cfg.layer_sliding_windows[l] =
						((l & 1u) == 0u) ? out_cfg.sliding_window : 0u;
			}
		}
		if (out_cfg.arch == ArchKind::Llama4) {
			out_cfg.swa_is_chunked = true;
			out_cfg.moe_router_sigmoid = true;
			out_cfg.moe_scale_input = true;
			out_cfg.has_shared_expert = (out_cfg.n_experts > 0u);
			bool norm_tp = false;
			get_bool_any(tc, rt, "norm_topk_prob", norm_tp);
			out_cfg.norm_topk_prob = norm_tp;
			out_cfg.expert_weights_norm = norm_tp;

			/* In Llama4TextConfig, intermediate_size is the expert/shared width and
			 * intermediate_size_mlp is the dense-layer FFN width. */
			const uint32_t inter_exp = out_cfg.d_ff;
			if (out_cfg.n_experts > 0u) {
				if (out_cfg.d_ff_expert == 0u)
					out_cfg.d_ff_expert = inter_exp;
				if (out_cfg.d_ff_shared == 0u)
					out_cfg.d_ff_shared = inter_exp;
			}
			uint32_t inter_mlp = 0u;
			if (get_u32_any(tc, rt, "intermediate_size_mlp", inter_mlp) &&
			    inter_mlp > 0u)
				out_cfg.d_ff = inter_mlp;

			/* iRoPE: no_rope_layers (1=RoPE, 0=NoPE) or no_rope_layer_interval (default 4). */
			const JsonValue *nrl = find_val_any("no_rope_layers");
			if (nrl && nrl->is_array() && !nrl->as_array().empty()) {
				if (nrl->as_array().size() != out_cfg.n_layers) {
					set_err(err, "no_rope_layers length does not match "
					             "num_hidden_layers in config.json");
					return -EINVAL;
				}
				out_cfg.layer_use_rope.resize(out_cfg.n_layers, 1u);
				for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
					const JsonValue &e = nrl->as_array()[l];
					if (e.is_bool())
						out_cfg.layer_use_rope[l] = e.as_bool() ? 1u : 0u;
					else if (e.is_number())
						out_cfg.layer_use_rope[l] =
							(e.as_int(1) != 0) ? 1u : 0u;
					else {
						set_err(err, "invalid entry in no_rope_layers");
						return -EINVAL;
					}
				}
			} else {
				uint32_t interval = 4u;
				get_u32_any(tc, rt, "no_rope_layer_interval", interval);
				if (interval > 0u) {
					out_cfg.layer_use_rope.resize(out_cfg.n_layers, 1u);
					for (uint32_t l = 0u; l < out_cfg.n_layers; l++)
						out_cfg.layer_use_rope[l] =
							(((l + 1u) % interval) == 0u) ? 0u : 1u;
				}
			}

			/* Chunked local attention applies to RoPE layers; NoPE layers stay full causal. */
			uint32_t chunk_sz = 8192u;
			const JsonValue *acs = tc->find("attention_chunk_size");
			if (!acs && rt != tc)
				acs = rt->find("attention_chunk_size");
			if (acs) {
				if (acs->is_null())
					chunk_sz = 0u;
				else
					get_u32_any(tc, rt, "attention_chunk_size", chunk_sz);
			}
			out_cfg.sliding_window = chunk_sz;
			out_cfg.layer_sliding_windows.assign(out_cfg.n_layers, 0u);
			for (uint32_t l = 0u; l < out_cfg.n_layers; l++)
				out_cfg.layer_sliding_windows[l] =
					out_cfg.layer_uses_rope(l) ? chunk_sz : 0u;

			bool use_qkn = true;
			get_bool_any(tc, rt, "use_qk_norm", use_qkn);
			out_cfg.qk_norm_weightless = use_qkn;

			bool use_temp = true;
			if (const JsonValue *tv = find_val_any("attn_temperature_tuning")) {
				if (tv->is_bool())
					use_temp = tv->as_bool();
				else if (tv->is_number())
					use_temp = (tv->as_int(1) != 0);
			}
			float fl_scale = 8192.0f;
			float a_scale = 0.1f;
			get_f32_any(tc, rt, "floor_scale", fl_scale);
			get_f32_any(tc, rt, "attn_scale", a_scale);
			if (!std::isfinite(fl_scale) || fl_scale <= 0.0f ||
			    !std::isfinite(a_scale) || a_scale < 0.0f) {
				set_err(err, "invalid floor_scale or attn_scale in Llama 4 "
				             "config.json");
				return -EINVAL;
			}
			if (use_temp && a_scale > 0.0f) {
				out_cfg.attn_temp_scale = a_scale;
				out_cfg.attn_temp_floor_scale = fl_scale;
				out_cfg.attn_temp_pos_offset = 1.0f;
				out_cfg.attn_temp_nope_only = true;
			}

			if (out_cfg.n_experts > 0u) {
				const JsonValue *ml = find_val_any("moe_layers");
				if (ml && ml->is_array()) {
					out_cfg.layer_is_moe.assign(out_cfg.n_layers, 0u);
					for (const JsonValue &v : ml->as_array()) {
						const int64_t idx = v.as_int(-1);
						if (!v.is_number() || idx < 0 ||
						    idx >= static_cast<int64_t>(out_cfg.n_layers)) {
							set_err(err, "invalid layer index in "
							             "moe_layers");
							return -EINVAL;
						}
						out_cfg.layer_is_moe[static_cast<size_t>(idx)] = 1u;
					}
				} else {
					uint32_t step = 1u;
					get_u32_any(tc, rt, "interleave_moe_layer_step", step);
					if (step == 0u) {
						set_err(err,
						        "interleave_moe_layer_step must be > 0");
						return -EINVAL;
					}
					out_cfg.layer_is_moe.assign(out_cfg.n_layers, 0u);
					for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
						if (((l + 1u) % step) == 0u)
							out_cfg.layer_is_moe[l] = 1u;
					}
				}
			}
		}
		if (out_cfg.arch == ArchKind::Gemma) {
			if (out_cfg.d_model > 0u)
				out_cfg.embed_scale =
					std::sqrt(static_cast<float>(out_cfg.d_model));
			out_cfg.ffn_act = FfnActivation::GeGluTanh;
			out_cfg.has_post_norms = (mtype != "gemma");

			float qpas = 0.0f;
			if (get_f32_any(tc, rt, "query_pre_attn_scalar", qpas)) {
				if (!std::isfinite(qpas) || qpas <= 0.0f) {
					set_err(err, "invalid non-positive or non-finite "
					             "query_pre_attn_scalar in config.json");
					return -EINVAL;
				}
				out_cfg.attn_scale_override = 1.0f / std::sqrt(qpas);
			}
			if (get_f32_any(tc, rt, "attn_logit_softcapping",
			                out_cfg.attn_logit_softcap)) {
				if (!std::isfinite(out_cfg.attn_logit_softcap) ||
				    out_cfg.attn_logit_softcap < 0.0f) {
					set_err(err, "invalid negative or non-finite "
					             "attn_logit_softcapping in config.json");
					return -EINVAL;
				}
			}
			if (get_f32_any(tc, rt, "final_logit_softcapping",
			                out_cfg.final_logit_softcap)) {
				if (!std::isfinite(out_cfg.final_logit_softcap) ||
				    out_cfg.final_logit_softcap < 0.0f) {
					set_err(err, "invalid negative or non-finite "
					             "final_logit_softcapping in config.json");
					return -EINVAL;
				}
			}

			if (out_cfg.sliding_window > 0u && out_cfg.layer_sliding_windows.empty()) {
				if (mtype == "gemma2") {
					out_cfg.layer_sliding_windows.assign(out_cfg.n_layers, 0u);
					for (uint32_t l = 0u; l < out_cfg.n_layers; l++)
						out_cfg.layer_sliding_windows[l] =
							((l & 1u) == 0u) ? out_cfg.sliding_window
									 : 0u;
				} else if (mtype == "gemma3" || mtype == "gemma3_text") {
					out_cfg.layer_sliding_windows.assign(out_cfg.n_layers, 0u);
					for (uint32_t l = 0u; l < out_cfg.n_layers; l++)
						out_cfg.layer_sliding_windows[l] =
							(((l + 1u) % 6u) == 0u)
								? 0u
								: out_cfg.sliding_window;
				}
			}
			if ((mtype == "gemma3" || mtype == "gemma3_text") &&
			    out_cfg.has_any_swa() && out_cfg.rope_theta_local == 0.0f)
				out_cfg.rope_theta_local = 10000.0f;
		}

		/* Parse optional audio_config (Gemma 4 E2B/E4B USM Conformer or Qwen2.5-Omni) */
		const JsonValue *thinker_cfg = rt->find("thinker_config");
		if (thinker_cfg && !thinker_cfg->is_object())
			thinker_cfg = nullptr;
		const JsonValue *ac = rt->find("audio_config");
		if ((!ac || !ac->is_object()) && thinker_cfg)
			ac = thinker_cfg->find("audio_config");
		if (ac && ac->is_object()) {
			std::string amtype;
			if (const JsonValue *mt = ac->find("model_type"); mt && mt->is_string())
				amtype = mt->as_string();
			if (out_cfg.arch == ArchKind::Gemma4 || amtype == "gemma4_audio") {
				AudioVlmConfig &av = out_cfg.audio_vlm;
				av = AudioVlmConfig{};
				av.arch = AudioVlmArch::Gemma4Conformer;
				av.out_hidden_size = out_cfg.d_model;
				get_u32_any(ac, ac, "hidden_size", av.hidden_size);
				get_u32_any(ac, ac, "num_hidden_layers", av.num_hidden_layers);
				get_u32_any(ac, ac, "num_attention_heads", av.num_attention_heads);
				if (av.num_attention_heads > 0u)
					av.head_dim = av.hidden_size / av.num_attention_heads;
				av.intermediate_size = 4u * av.hidden_size;
				get_u32_any(ac, ac, "intermediate_size", av.intermediate_size);
				get_u32_any(ac, ac, "conv_kernel_size", av.conv_kernel_size);
				get_u32_any(ac, ac, "output_proj_dims", av.output_proj_dims);
				get_u32_any(ac, ac, "attention_chunk_size",
				            av.attention_chunk_size);
				get_u32_any(ac, ac, "attention_context_left",
				            av.attention_context_left);
				get_u32_any(ac, ac, "attention_context_right",
				            av.attention_context_right);
				get_f32_any(ac, ac, "attention_logit_cap", av.attention_logit_cap);
				get_f32_any(ac, ac, "residual_weight", av.residual_weight);
				get_f32_any(ac, ac, "rms_norm_eps", av.rms_norm_eps);
				get_bool_any(ac, ac, "use_clipped_linears", av.use_clipped_linears);
				if (const JsonValue *sc = ac->find("subsampling_conv_channels");
				    sc && sc->is_array() && sc->as_array().size() == 2u) {
					const int64_t c0 = sc->as_array()[0].as_int(-1);
					const int64_t c1 = sc->as_array()[1].as_int(-1);
					if (c0 < 1 || c0 > 4096 || c1 < 1 || c1 > 4096) {
						set_err(err,
						        "invalid "
						        "audio_config.subsampling_conv_channels");
						return -EINVAL;
					}
					av.subsampling_conv_channels[0] = static_cast<uint32_t>(c0);
					av.subsampling_conv_channels[1] = static_cast<uint32_t>(c1);
				}
				get_u32_any(ac, ac, "num_mel_bins", av.n_mels);
				json_i32_any(rt, rt, "audio_token_id", av.audio_token_id);
				json_i32_any(rt, rt, "boa_token_id", av.boa_token_id);
				json_i32_any(rt, rt, "eoa_token_id", av.eoa_token_id);
				if (!av.valid()) {
					set_err(err, "invalid Gemma 4 audio_config in config.json");
					return -EINVAL;
				}
			} else if (amtype == "qwen2_5_omni_audio_encoder" ||
			           amtype == "qwen2_audio_encoder") {
				AudioVlmConfig &av = out_cfg.audio_vlm;
				av = AudioVlmConfig{};
				av.arch = AudioVlmArch::Qwen25Omni;
				av.n_fft = 400u;
				av.win_length = 400u;
				av.hop_length = 160u;
				av.f_min_hz = 0.0f;
				av.f_max_hz = 8000.0f;
				av.out_hidden_size = out_cfg.d_model;
				get_u32_any(ac, ac, "d_model", av.hidden_size);
				get_u32_any(ac, ac, "encoder_layers", av.num_hidden_layers);
				get_u32_any(ac, ac, "encoder_attention_heads",
				            av.num_attention_heads);
				get_u32_any(ac, ac, "encoder_ffn_dim", av.intermediate_size);
				get_u32_any(ac, ac, "num_mel_bins", av.n_mels);
				get_u32_any(ac, ac, "output_dim", av.out_hidden_size);
				if (av.num_attention_heads > 0u)
					av.head_dim = av.hidden_size / av.num_attention_heads;
				const JsonValue *tok_src = thinker_cfg ? thinker_cfg : rt;
				json_i32_any(tok_src, rt, "audio_token_index", av.audio_token_id);
				json_i32_any(tok_src, rt, "audio_token_id", av.audio_token_id);
				json_i32_any(tok_src, rt, "audio_start_token_id", av.boa_token_id);
				json_i32_any(tok_src, rt, "audio_end_token_id", av.eoa_token_id);
				if (!av.valid()) {
					set_err(err,
					        "invalid Qwen2.5-Omni audio_config in config.json");
					return -EINVAL;
				}
			}
		}

		if (out_cfg.arch == ArchKind::Gemma4) {
			out_cfg.embed_scale = std::sqrt(static_cast<float>(out_cfg.d_model));
			out_cfg.ffn_act = FfnActivation::GeGluTanh;
			out_cfg.has_post_norms = true;
			out_cfg.has_qk_norm = true;
			out_cfg.has_v_norm_weightless = true;
			out_cfg.has_layer_scalar = true;
			out_cfg.attn_scale_override = 1.0f;

			if (get_f32_any(tc, rt, "final_logit_softcapping",
			                out_cfg.final_logit_softcap)) {
				if (!std::isfinite(out_cfg.final_logit_softcap) ||
				    out_cfg.final_logit_softcap < 0.0f) {
					set_err(err, "invalid negative or non-finite "
					             "final_logit_softcapping in config.json");
					return -EINVAL;
				}
			}

			/* Default Gemma 4 5:1 SWA:full pattern with last layer forced full. */
			if (out_cfg.sliding_window > 0u && out_cfg.layer_sliding_windows.empty()) {
				out_cfg.layer_sliding_windows.assign(out_cfg.n_layers, 0u);
				for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
					const bool is_full = (((l + 1u) % 6u) == 0u) ||
					                     (l + 1u == out_cfg.n_layers);
					out_cfg.layer_sliding_windows[l] =
						is_full ? 0u : out_cfg.sliding_window;
				}
			} else if (!out_cfg.layer_sliding_windows.empty()) {
				/* Upstream Gemma4TextConfig.__post_init__ forces the final layer to full_attention. */
				out_cfg.layer_sliding_windows.back() = 0u;
			}
			if (out_cfg.has_any_swa() && out_cfg.rope_theta_local == 0.0f)
				out_cfg.rope_theta_local = 10000.0f;

			/* Cross-layer KV sharing (trailing num_kv_shared_layers). */
			uint32_t shared_kv_layers = 0u;
			get_u32_any(tc, rt, "num_kv_shared_layers", shared_kv_layers);
			if (shared_kv_layers >= out_cfg.n_layers) {
				set_err(err, "invalid num_kv_shared_layers >= num_hidden_layers");
				return -EINVAL;
			}
			if (shared_kv_layers > 0u) {
				const uint32_t first_shared = out_cfg.n_layers - shared_kv_layers;
				int32_t last_swa = -1;
				int32_t last_full = -1;
				for (uint32_t l = 0u; l < first_shared; l++) {
					if (out_cfg.is_swa_layer(l))
						last_swa = static_cast<int32_t>(l);
					else
						last_full = static_cast<int32_t>(l);
				}
				out_cfg.layer_kv_source.assign(out_cfg.n_layers, -1);
				for (uint32_t l = first_shared; l < out_cfg.n_layers; l++) {
					const int32_t src =
						out_cfg.is_swa_layer(l) ? last_swa : last_full;
					if (src < 0) {
						set_err(err, "Gemma 4 shared KV layer " +
						                     std::to_string(l) +
						                     " has no preceding unshared "
						                     "layer of matching type");
						return -EINVAL;
					}
					out_cfg.layer_kv_source[l] = src;
				}
			}

			/* Heterogeneous head_dim vs global_head_dim. */
			const uint32_t swa_hd = out_cfg.head_dim;
			uint32_t global_hd = swa_hd;
			get_u32_any(tc, rt, "global_head_dim", global_hd);
			if (swa_hd == 0u || (swa_hd & 1u) != 0u || global_hd == 0u ||
			    (global_hd & 1u) != 0u) {
				set_err(err, "invalid Gemma 4 head_dim / global_head_dim");
				return -EINVAL;
			}
			out_cfg.head_dim = global_hd;
			out_cfg.rotary_dim = global_hd;
			if (swa_hd != global_hd && out_cfg.has_any_swa()) {
				out_cfg.layer_head_dims.assign(out_cfg.n_layers, global_hd);
				for (uint32_t l = 0u; l < out_cfg.n_layers; l++)
					out_cfg.layer_head_dims[l] =
						out_cfg.is_swa_layer(l) ? swa_hd : global_hd;
			}

			/* attention_k_eq_v and optional num_global_key_value_heads. */
			get_bool_any(tc, rt, "attention_k_eq_v", out_cfg.attention_k_eq_v);
			uint32_t global_kvh = out_cfg.n_kv_heads;
			if (out_cfg.attention_k_eq_v &&
			    get_u32_any(tc, rt, "num_global_key_value_heads", global_kvh) &&
			    global_kvh > 0u) {
				if ((out_cfg.n_heads % global_kvh) != 0u) {
					set_err(err, "Gemma 4 num_attention_heads not divisible "
					             "by num_global_key_value_heads");
					return -EINVAL;
				}
				if (global_kvh != out_cfg.n_kv_heads) {
					out_cfg.layer_n_kv_heads.assign(out_cfg.n_layers,
					                                global_kvh);
					for (uint32_t l = 0u; l < out_cfg.n_layers; l++)
						out_cfg.layer_n_kv_heads[l] =
							out_cfg.is_swa_layer(l) ? out_cfg.n_kv_heads
										: global_kvh;
				}
			}

			/* Double-wide MLP on KV-shared layers. */
			bool double_wide = false;
			get_bool_any(tc, rt, "use_double_wide_mlp", double_wide);
			if (double_wide && shared_kv_layers > 0u) {
				uint32_t dff2 = 0u;
				if (__builtin_mul_overflow(out_cfg.d_ff, 2u, &dff2)) {
					set_err(err, "Gemma 4 double-wide intermediate_size "
					             "overflow");
					return -EINVAL;
				}
				out_cfg.layer_d_ff.assign(out_cfg.n_layers, out_cfg.d_ff);
				for (uint32_t l = 0u; l < out_cfg.n_layers; l++)
					if (!out_cfg.layer_owns_kv(l))
						out_cfg.layer_d_ff[l] = dff2;
			}

			/* Parallel Dense GeGLU + Routed GeGLU MoE (26B-A4B). */
			if (out_cfg.n_experts > 0u) {
				out_cfg.moe_parallel_dense = true;
				out_cfg.moe_router_rms_scale = true;
				out_cfg.moe_ffn_act = FfnActivation::GeGluTanh;
				out_cfg.norm_topk_prob = true;
				out_cfg.expert_weights_norm = true;
				out_cfg.routed_scaling_factor = 1.0f;
			} else {
				out_cfg.d_ff_expert = 0u;
			}

			/* Stateless token PLE (E2B / E4B). */
			get_u32_any(tc, rt, "hidden_size_per_layer_input", out_cfg.gemma4_ple_dim);
			if (out_cfg.gemma4_ple_dim > 0u) {
				get_u32_any(tc, rt, "vocab_size_per_layer_input",
				            out_cfg.gemma4_ple_vocab_size);
				if (out_cfg.gemma4_ple_vocab_size == 0u)
					out_cfg.gemma4_ple_vocab_size = out_cfg.vocab_size;
			}

			/* Upstream Gemma4TextConfig default full_attention proportional RoPE when omitted. */
			const bool has_explicit_rope_cfg =
				(find_val_any("rope_parameters") != nullptr ||
			         find_val_any("rope_scaling") != nullptr);
			if (!has_explicit_rope_theta)
				out_cfg.rope_theta = 1000000.0f;
			if (!has_explicit_rope_cfg && !has_partial_rotary) {
				partial_rotary = 0.25f;
				has_partial_rotary = true;
			}
			if (has_partial_rotary && partial_rotary < 1.0f) {
				out_cfg.rope_scaling.type = RopeScalingType::Proportional;
				out_cfg.rope_scaling.partial_rotary_factor = partial_rotary;
				std::vector<float> tmp_inv;
				float tmp_ms = 1.0f;
				if (compute_rope_inv_freq(out_cfg.rotary_dim, out_cfg.rope_theta,
				                          out_cfg.rope_scaling, tmp_inv,
				                          tmp_ms) != 0) {
					set_err(err, "invalid Gemma 4 proportional RoPE parameters "
					             "in config.json");
					return -EINVAL;
				}
			}
		}

		if (out_cfg.arch == ArchKind::Gemma3n) {
			out_cfg.embed_scale = std::sqrt(static_cast<float>(out_cfg.d_model));
			out_cfg.ffn_act = FfnActivation::GeGluTanh;
			out_cfg.has_post_norms = true;
			out_cfg.has_qk_norm = true;
			out_cfg.has_v_norm_weightless = true;
			out_cfg.has_layer_scalar = false;
			out_cfg.attn_scale_override = 1.0f;

			out_cfg.final_logit_softcap = 30.0f;
			const JsonValue *fls = tc->find("final_logit_softcapping");
			if (!fls && rt != tc)
				fls = rt->find("final_logit_softcapping");
			if (fls) {
				if (fls->is_null()) {
					out_cfg.final_logit_softcap = 0.0f;
				} else if (get_f32_any(tc, rt, "final_logit_softcapping",
				                       out_cfg.final_logit_softcap)) {
					if (!std::isfinite(out_cfg.final_logit_softcap) ||
					    out_cfg.final_logit_softcap < 0.0f) {
						set_err(err, "invalid negative or non-finite "
						             "final_logit_softcapping in "
						             "config.json");
						return -EINVAL;
					}
				}
			}

			/* MatFormer: intermediate_size may be a scalar or a per-layer array. */
			if (const JsonValue *is_v = find_val_any("intermediate_size");
			    is_v && is_v->is_array()) {
				const auto &arr = is_v->as_array();
				if (arr.size() != out_cfg.n_layers) {
					set_err(err, "Gemma 3n intermediate_size array length must "
					             "match num_hidden_layers");
					return -EINVAL;
				}
				out_cfg.layer_d_ff.resize(out_cfg.n_layers, 0u);
				uint32_t max_dff = 0u;
				for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
					const int64_t v = arr[l].as_int(-1);
					if (!arr[l].is_number() || v <= 0 ||
					    v > static_cast<int64_t>(
							std::numeric_limits<uint32_t>::max())) {
						set_err(err, "invalid entry in Gemma 3n "
						             "intermediate_size array");
						return -EINVAL;
					}
					const uint32_t u = static_cast<uint32_t>(v);
					out_cfg.layer_d_ff[l] = u;
					if (u > max_dff)
						max_dff = u;
				}
				out_cfg.d_ff = max_dff;
			}

			/* Default Gemma 3n 4:1 SWA:full pattern ((l + 1) % 5 == 0 -> full). */
			if (out_cfg.sliding_window > 0u && out_cfg.layer_sliding_windows.empty()) {
				out_cfg.layer_sliding_windows.assign(out_cfg.n_layers, 0u);
				for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
					const bool is_full = (((l + 1u) % 5u) == 0u);
					out_cfg.layer_sliding_windows[l] =
						is_full ? 0u : out_cfg.sliding_window;
				}
			}
			if (out_cfg.has_any_swa() && out_cfg.rope_theta_local == 0.0f)
				out_cfg.rope_theta_local = 10000.0f;
			if (!has_explicit_rope_theta)
				out_cfg.rope_theta = 1000000.0f;

			/* Cross-layer KV sharing (trailing num_kv_shared_layers). */
			uint32_t shared_kv_layers = (out_cfg.n_layers > 15u) ? 15u : 0u;
			get_u32_any(tc, rt, "num_kv_shared_layers", shared_kv_layers);
			if (shared_kv_layers >= out_cfg.n_layers) {
				set_err(err, "invalid num_kv_shared_layers >= num_hidden_layers");
				return -EINVAL;
			}
			if (shared_kv_layers > 0u) {
				const uint32_t first_shared = out_cfg.n_layers - shared_kv_layers;
				int32_t last_swa = -1;
				int32_t last_full = -1;
				for (uint32_t l = 0u; l < first_shared; l++) {
					if (out_cfg.is_swa_layer(l))
						last_swa = static_cast<int32_t>(l);
					else
						last_full = static_cast<int32_t>(l);
				}
				out_cfg.layer_kv_source.assign(out_cfg.n_layers, -1);
				for (uint32_t l = first_shared; l < out_cfg.n_layers; l++) {
					const int32_t src =
						out_cfg.is_swa_layer(l) ? last_swa : last_full;
					if (src < 0) {
						set_err(err, "Gemma 3n shared KV layer " +
						                     std::to_string(l) +
						                     " has no preceding unshared "
						                     "layer of matching type");
						return -EINVAL;
					}
					out_cfg.layer_kv_source[l] = src;
				}
			}

			/* AltUp & Laurel geometry. */
			out_cfg.altup_num_inputs = 4u;
			get_u32_any(tc, rt, "altup_num_inputs", out_cfg.altup_num_inputs);
			out_cfg.altup_active_idx = 0u;
			get_u32_any(tc, rt, "altup_active_idx", out_cfg.altup_active_idx);
			out_cfg.altup_correct_scale = true;
			get_bool_any(tc, rt, "altup_correct_scale", out_cfg.altup_correct_scale);
			if (out_cfg.altup_num_inputs < 2u ||
			    out_cfg.altup_num_inputs > ModelConfig::kMaxAltUpInputs ||
			    out_cfg.altup_active_idx >= out_cfg.altup_num_inputs) {
				set_err(err, "invalid Gemma 3n altup_num_inputs or "
				             "altup_active_idx in config.json");
				return -EINVAL;
			}
			uint32_t res_dim_check = 0u;
			if (__builtin_mul_overflow(out_cfg.d_model, out_cfg.altup_num_inputs,
			                           &res_dim_check)) {
				set_err(err, "Gemma 3n altup residual_dim overflow");
				return -EINVAL;
			}

			out_cfg.laurel_rank = 64u;
			get_u32_any(tc, rt, "laurel_rank", out_cfg.laurel_rank);
			if (out_cfg.laurel_rank == 0u) {
				set_err(err, "invalid zero Gemma 3n laurel_rank in config.json");
				return -EINVAL;
			}

			/* Gaussian Top-K activation sparsity pattern (default: first 10 layers 0.95 when L > 10). */
			const JsonValue *asp = find_val_any("activation_sparsity_pattern");
			out_cfg.layer_activation_sparsity_std_mul.assign(
				out_cfg.n_layers, -std::numeric_limits<float>::infinity());
			if (asp && !asp->is_null()) {
				if (asp->is_array()) {
					const auto &arr = asp->as_array();
					if (arr.size() != out_cfg.n_layers) {
						set_err(err, "Gemma 3n activation_sparsity_pattern "
						             "length must match num_hidden_layers");
						return -EINVAL;
					}
					for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
						if (!arr[l].is_number()) {
							set_err(err, "invalid non-numeric entry in "
							             "activation_sparsity_pattern");
							return -EINVAL;
						}
						const float s =
							static_cast<float>(arr[l].as_double(-1.0));
						if (!std::isfinite(s) || s < 0.0f || s >= 1.0f) {
							set_err(err, "activation_sparsity_pattern "
							             "values must be in [0, 1)");
							return -EINVAL;
						}
						if (s > 0.0f)
							out_cfg.layer_activation_sparsity_std_mul
								[l] = normal_icdf_f32(s);
					}
				} else if (asp->is_number()) {
					const float s = static_cast<float>(asp->as_double(-1.0));
					if (!std::isfinite(s) || s < 0.0f || s >= 1.0f) {
						set_err(err, "activation_sparsity_pattern scalar "
						             "must be in [0, 1)");
						return -EINVAL;
					}
					if (s > 0.0f) {
						const float m = normal_icdf_f32(s);
						out_cfg.layer_activation_sparsity_std_mul.assign(
							out_cfg.n_layers, m);
					}
				} else {
					set_err(err, "invalid activation_sparsity_pattern type in "
					             "config.json");
					return -EINVAL;
				}
			} else if (out_cfg.n_layers > 10u) {
				const float m95 = normal_icdf_f32(0.95f);
				for (uint32_t l = 0u; l < 10u; l++)
					out_cfg.layer_activation_sparsity_std_mul[l] = m95;
			}

			/* Stateless token PLE (defaults: dim 256, vocab min(262144, vocab_size)). */
			out_cfg.gemma4_ple_dim = 256u;
			get_u32_any(tc, rt, "hidden_size_per_layer_input", out_cfg.gemma4_ple_dim);
			if (out_cfg.gemma4_ple_dim > 0u) {
				out_cfg.gemma4_ple_vocab_size =
					std::min<uint32_t>(262144u, out_cfg.vocab_size);
				get_u32_any(tc, rt, "vocab_size_per_layer_input",
				            out_cfg.gemma4_ple_vocab_size);
				if (out_cfg.gemma4_ple_vocab_size == 0u)
					out_cfg.gemma4_ple_vocab_size = out_cfg.vocab_size;
			}
		}

		float llama4_beta = 0.0f;
		bool has_llama4_beta = get_f32_any(tc, rt, "llama_4_scaling_beta", llama4_beta);
		float llama4_floor = 8192.0f;
		bool has_llama4_floor = false;
		if (const JsonValue *l4s = find_val_any("llama_4_scaling");
		    l4s && l4s->is_object()) {
			if (get_f32_any(l4s, nullptr, "beta", llama4_beta))
				has_llama4_beta = true;
			if (get_f32_any(l4s, nullptr, "original_max_position_embeddings",
			                llama4_floor))
				has_llama4_floor = true;
		}
		const JsonValue *rs = find_val_any("rope_scaling");
		if (!rs || !rs->is_object()) {
			rs = find_val_any("rope_parameters");
			if (rs && rs->is_object()) {
				if (const JsonValue *fa = rs->find("full_attention");
				    fa && fa->is_object())
					rs = fa;
			}
		}
		if (rs && rs->is_object()) {
			float rs_beta = 0.0f;
			if (get_f32_any(rs, nullptr, "llama_4_scaling_beta", rs_beta)) {
				llama4_beta = rs_beta;
				has_llama4_beta = true;
			}
			if (!has_llama4_floor) {
				float rs_orig = 0.0f;
				if (get_f32_any(rs, nullptr, "original_max_position_embeddings",
				                rs_orig)) {
					llama4_floor = rs_orig;
					has_llama4_floor = true;
				}
			}
		}
		if (has_llama4_beta && out_cfg.arch != ArchKind::Llama4) {
			if (!std::isfinite(llama4_beta) || llama4_beta < 0.0f) {
				set_err(err, "invalid negative or non-finite llama_4_scaling_beta");
				return -EINVAL;
			}
			if (!has_llama4_floor) {
				float orig = 0.0f;
				if (get_f32_any(tc, rt, "original_max_position_embeddings", orig))
					llama4_floor = orig;
			}
			if (!std::isfinite(llama4_floor) || llama4_floor <= 0.0f) {
				set_err(err, "invalid original_max_position_embeddings for "
				             "llama_4_scaling_beta");
				return -EINVAL;
			}
			if (llama4_beta > 0.0f) {
				out_cfg.attn_temp_scale = llama4_beta;
				out_cfg.attn_temp_floor_scale = llama4_floor;
				out_cfg.attn_temp_pos_offset = 0.0f;
				out_cfg.attn_temp_nope_only = false;
			}
		}
		if (rs && rs->is_object()) {

			std::string rtype;
			if (const JsonValue *rtv = rs->find("rope_type"); rtv && rtv->is_string())
				rtype = rtv->as_string();
			else if (const JsonValue *tv = rs->find("type"); tv && tv->is_string())
				rtype = tv->as_string();

			if (!rtype.empty() && rtype != "default" && rtype != "none" && rtype != "mrope") {
				if (rtype == "linear") {
					out_cfg.rope_scaling.type = RopeScalingType::Linear;
				} else if (rtype == "llama3") {
					out_cfg.rope_scaling.type = RopeScalingType::Llama3;
				} else if (rtype == "yarn") {
					out_cfg.rope_scaling.type = RopeScalingType::Yarn;
				} else if (rtype == "proportional") {
					out_cfg.rope_scaling.type = RopeScalingType::Proportional;
					out_cfg.rope_scaling.partial_rotary_factor = partial_rotary;
					get_f32_any(rs, nullptr, "partial_rotary_factor",
					            out_cfg.rope_scaling.partial_rotary_factor);
				} else if (rtype == "longrope" || rtype == "su") {
					out_cfg.rope_scaling.type = RopeScalingType::LongRope;
					out_cfg.rope_scaling.longrope_max_pos = out_cfg.max_seq_len;
					auto parse_factor_arr =
						[&](const char *key,
					            std::vector<float> &dst) -> int {
						const JsonValue *arr = rs->find(key);
						if (!arr || arr->is_null())
							return 0;
						if (!arr->is_array()) {
							set_err(err, std::string("rope_scaling.") +
							                     key +
							                     " must be an array");
							return -EINVAL;
						}
						dst.clear();
						dst.reserve(arr->as_array().size());
						for (const JsonValue &elem : arr->as_array()) {
							if (!elem.is_number()) {
								set_err(err,
								        std::string(
										"non-numeric "
										"entry in "
										"rope_scaling.") +
								                key);
								return -EINVAL;
							}
							dst.push_back(static_cast<float>(
								elem.as_double(0.0)));
						}
						return 0;
					};
					if (int frc = parse_factor_arr(
						    "short_factor",
						    out_cfg.rope_scaling.short_factors);
					    frc != 0)
						return frc;
					if (int frc = parse_factor_arr(
						    "long_factor",
						    out_cfg.rope_scaling.long_factors);
					    frc != 0)
						return frc;
				} else {
					set_err(err,
					        "unsupported rope_scaling type '" + rtype + "'");
					return -ENOTSUP;
				}
				get_f32_any(rs, nullptr, "factor", out_cfg.rope_scaling.factor);
				if (!get_u32_any(rs, nullptr, "original_max_position_embeddings",
				                 out_cfg.rope_scaling.orig_ctx)) {
					get_u32_any(tc, rt, "original_max_position_embeddings",
					            out_cfg.rope_scaling.orig_ctx);
				}
				if (out_cfg.rope_scaling.type == RopeScalingType::LongRope &&
				    out_cfg.rope_scaling.orig_ctx == 0u) {
					out_cfg.rope_scaling.orig_ctx = out_cfg.max_seq_len;
				}
				get_f32_any(rs, nullptr, "low_freq_factor",
				            out_cfg.rope_scaling.low_freq_factor);
				get_f32_any(rs, nullptr, "high_freq_factor",
				            out_cfg.rope_scaling.high_freq_factor);
				get_f32_any(rs, nullptr, "beta_fast",
				            out_cfg.rope_scaling.beta_fast);
				get_f32_any(rs, nullptr, "beta_slow",
				            out_cfg.rope_scaling.beta_slow);
				out_cfg.rope_scaling.mscale = 0.0f;
				get_f32_any(rs, nullptr, "mscale", out_cfg.rope_scaling.mscale);
				get_f32_any(rs, nullptr, "mscale_all_dim",
				            out_cfg.rope_scaling.mscale_all_dim);
				get_f32_any(rs, nullptr, "attention_factor",
				            out_cfg.rope_scaling.attention_factor);
				if (out_cfg.rotary_dim >= 2u) {
					std::vector<float> tmp_inv;
					float tmp_ms = 1.0f;
					if (compute_rope_inv_freq(
						    out_cfg.rotary_dim, out_cfg.rope_theta,
						    out_cfg.rope_scaling, tmp_inv, tmp_ms) != 0) {
						set_err(err, "invalid rope_scaling parameters in "
						             "config.json");
						return -EINVAL;
					}
				}
			}
		}
	}

	{
		const JsonValue *cands[] = {tc->find("rope_parameters"), tc->find("rope_scaling"),
					    rt->find("rope_parameters"), rt->find("rope_scaling"), tc, rt};
		for (const JsonValue *c : cands) {
			if (!c || !c->is_object())
				continue;
			const JsonValue *ms = c->find("mrope_section");
			if (!ms || !ms->is_array() || ms->as_array().size() != 3u)
				continue;
			uint64_t sec[3] = {0u, 0u, 0u};
			bool     ok     = true;
			for (size_t i = 0u; i < 3u; i++) {
				const JsonValue &e = ms->as_array()[i];
				const int64_t    x = e.as_int(-1);
				if (!e.is_number() || x < 0 || x > std::numeric_limits<int32_t>::max()) {
					ok = false;
					break;
				}
				sec[i] = static_cast<uint64_t>(x);
			}
			const uint64_t total = sec[0] + sec[1] + sec[2];
			if (!ok || total == 0u || total > out_cfg.rotary_dim / 2u)
				continue;
			out_cfg.mrope.enabled = true;
			for (size_t i = 0u; i < 3u; i++)
				out_cfg.mrope.section[i] = static_cast<uint32_t>(sec[i]);
			bool il = false;
			get_bool_any(c, nullptr, "mrope_interleaved", il);
			out_cfg.mrope.interleaved = il;
			break;
		}
		if (!json_i32_any(rt, tc, "image_token_id", out_cfg.image_token_id))
			json_i32_any(rt, tc, "image_token_index", out_cfg.image_token_id);
		json_i32_any(rt, tc, "vision_start_token_id", out_cfg.vision_start_token_id);
		json_i32_any(rt, tc, "vision_end_token_id", out_cfg.vision_end_token_id);
	}

	if (out_cfg.vocab_size == 0u || out_cfg.n_layers == 0u || out_cfg.d_model == 0u ||
	    out_cfg.n_heads == 0u || out_cfg.head_dim == 0u) {
		set_err(err, "incomplete model dimensions in config.json");
		return -EINVAL;
	}
	if (out_cfg.n_experts > 0u &&
	    (out_cfg.n_experts_used == 0u || out_cfg.n_experts_used > out_cfg.n_experts ||
	     out_cfg.d_ff_expert == 0u)) {
		set_err(err, "invalid MoE dimensions in config.json");
		return -EINVAL;
	}
	if (out_cfg.arch == ArchKind::Qwen3) {
		const int qrc = encoder_parse_hf_config(config_json, tc, out_cfg, err);
		if (qrc != 0)
			return qrc;
	}
	return 0;
}

namespace {

struct VisionNameEntry {
	const char *hf;
	const char *canon;
};

bool vision_lookup(const VisionNameEntry *tbl, size_t n, const std::string &key, std::string &canon)
{
	for (size_t i = 0u; i < n; i++) {
		if (key == tbl[i].hf) {
			canon = tbl[i].canon;
			return true;
		}
	}
	return false;
}

/* Split "<prefix><digits>.<rest>" into digits and rest. */
bool vision_split_indexed(const std::string &s, const char *prefix, std::string &idx, std::string &rest)
{
	const size_t plen = std::strlen(prefix);
	if (s.compare(0u, plen, prefix) != 0)
		return false;
	size_t i = plen;
	while (i < s.size() && s[i] >= '0' && s[i] <= '9')
		i++;
	if (i == plen || i >= s.size() || s[i] != '.')
		return false;
	idx  = s.substr(plen, i - plen);
	rest = s.substr(i + 1u);
	return true;
}

#define CINDER_VNE(tbl) tbl, sizeof(tbl) / sizeof((tbl)[0])

const VisionNameEntry kQwenTop[] = {
	{"patch_embed.proj",    "vision.patch_embed"},
	{"pos_embed",           "vision.pos_embed"},
	{"merger.norm",         "vision.merger.norm"},
	{"merger.ln_q",         "vision.merger.norm"},
	{"merger.linear_fc1",   "vision.merger.fc1"},
	{"merger.mlp.0",        "vision.merger.fc1"},
	{"merger.linear_fc2",   "vision.merger.fc2"},
	{"merger.mlp.2",        "vision.merger.fc2"},
};
const VisionNameEntry kQwenBlk[] = {
	{"norm1",           "ln1"},
	{"norm2",           "ln2"},
	{"attn.qkv",        "attn_qkv"},
	{"attn.proj",       "attn_out"},
	{"mlp.linear_fc1",  "mlp_fc1"},
	{"mlp.linear_fc2",  "mlp_fc2"},
	{"mlp.gate_proj",   "mlp_gate"},
	{"mlp.up_proj",     "mlp_up"},
	{"mlp.down_proj",   "mlp_fc2"},
};
const VisionNameEntry kQwenDeepstack[] = {
	{"norm",        "norm"},
	{"linear_fc1",  "fc1"},
	{"linear_fc2",  "fc2"},
};
const VisionNameEntry kPixtralTop[] = {
	{"patch_conv", "vision.patch_embed"},
	{"ln_pre",     "vision.pre_ln"},
};
const VisionNameEntry kPixtralBlk[] = {
	{"attention_norm",            "ln1"},
	{"ffn_norm",                  "ln2"},
	{"attention.q_proj",          "attn_q"},
	{"attention.k_proj",          "attn_k"},
	{"attention.v_proj",          "attn_v"},
	{"attention.o_proj",          "attn_out"},
	{"feed_forward.gate_proj",    "mlp_gate"},
	{"feed_forward.up_proj",      "mlp_up"},
	{"feed_forward.down_proj",    "mlp_fc2"},
};
const VisionNameEntry kSiglipTop[] = {
	{"embeddings.patch_embedding",    "vision.patch_embed"},
	{"embeddings.position_embedding", "vision.pos_embed"},
	{"post_layernorm",                "vision.post_ln"},
};
const VisionNameEntry kSiglipBlk[] = {
	{"layer_norm1",       "ln1"},
	{"layer_norm2",       "ln2"},
	{"self_attn.q_proj",  "attn_q"},
	{"self_attn.k_proj",  "attn_k"},
	{"self_attn.v_proj",  "attn_v"},
	{"self_attn.out_proj","attn_out"},
	{"mlp.fc1",           "mlp_fc1"},
	{"mlp.fc2",           "mlp_fc2"},
};
const VisionNameEntry kProjTop[] = {
	{"norm",                        "vision.merger.norm"},
	{"patch_merger.merging_layer",  "vision.merger.patch_merger"},
	{"linear_1",                    "vision.merger.fc1"},
	{"linear_2",                    "vision.merger.fc2"},
	{"mm_soft_emb_norm",            "vision.merger.soft_emb_norm"},
	{"0",                           "vision.merger.fc1"},
	{"2",                           "vision.merger.fc2"},
};
const VisionNameEntry kGemma4Top[] = {
	{"patch_embedder.input_proj", "vision.patch_embed"},
};
const VisionNameEntry kGemma4Blk[] = {
	{"input_layernorm", "ln1"},           {"post_attention_layernorm", "post_attn_ln"},
	{"pre_feedforward_layernorm", "ln2"}, {"post_feedforward_layernorm", "post_ffn_ln"},
	{"self_attn.q_proj", "attn_q"},       {"self_attn.k_proj", "attn_k"},
	{"self_attn.v_proj", "attn_v"},       {"self_attn.o_proj", "attn_out"},
	{"self_attn.q_norm", "attn_q_norm"},  {"self_attn.k_norm", "attn_k_norm"},
	{"mlp.gate_proj", "mlp_gate"},        {"mlp.up_proj", "mlp_up"},
	{"mlp.down_proj", "mlp_fc2"},
};
const VisionNameEntry kLlama4Top[] = {
	{"patch_embedding.linear", "vision.patch_embed"},
	{"layernorm_pre", "vision.pre_ln"},
	{"layernorm_post", "vision.post_ln"},
	{"vision_adapter.mlp.fc1", "vision.adapter.fc1"},
	{"vision_adapter.mlp.fc2", "vision.adapter.fc2"},
};
const VisionNameEntry kLlama4Blk[] = {
	{"input_layernorm", "ln1"},     {"post_attention_layernorm", "ln2"},
	{"self_attn.q_proj", "attn_q"}, {"self_attn.k_proj", "attn_k"},
	{"self_attn.v_proj", "attn_v"}, {"self_attn.o_proj", "attn_out"},
	{"mlp.fc1", "mlp_fc1"},         {"mlp.fc2", "mlp_fc2"},
};

std::string ascii_lower(std::string s)
{
	for (char &c : s) {
		if (c >= 'A' && c <= 'Z')
			c = static_cast<char>(c - 'A' + 'a');
	}
	return s;
}

std::string json_str(const JsonValue *o, const char *key)
{
	if (o) {
		if (const JsonValue *v = o->find(key); v && v->is_string())
			return v->as_string();
	}
	return std::string();
}

bool json_f32x3(const JsonValue *o, const char *key, float out[3])
{
	const JsonValue *v = o ? o->find(key) : nullptr;
	if (!v || !v->is_array() || v->as_array().size() != 3u)
		return false;
	float tmp[3];
	for (size_t i = 0u; i < 3u; i++) {
		const JsonValue &e = v->as_array()[i];
		if (!e.is_number())
			return false;
		tmp[i] = static_cast<float>(e.as_double(0.0));
	}
	for (size_t i = 0u; i < 3u; i++)
		out[i] = tmp[i];
	return true;
}

bool json_i32_any(const JsonValue *a, const JsonValue *b, const char *key, int32_t &out)
{
	for (const JsonValue *o : {a, b}) {
		if (!o)
			continue;
		if (const JsonValue *v = o->find(key); v && v->is_number()) {
			const int64_t x = v->as_int(-1);
			if (x >= 0 && x <= std::numeric_limits<int32_t>::max()) {
				out = static_cast<int32_t>(x);
				return true;
			}
		}
	}
	return false;
}

} /* namespace */

bool hf_map_vision_tensor_name(const std::string &raw, std::string &out_canon)
{
	std::string s = raw;
	if (starts_with(s, "model."))
		s.erase(0u, std::strlen("model."));

	enum class Fam { Qwen, Pixtral, Siglip, Gemma4, Llama4, Proj };
	Fam         fam = Fam::Qwen;
	std::string rest;
	if (starts_with(s, "visual.")) {
		rest = s.substr(std::strlen("visual."));
	} else if (starts_with(s, "embed_vision.")) {
		rest = s.substr(std::strlen("embed_vision."));
		if (rest == "embedding_projection.weight") {
			out_canon = "vision.merger.input_proj.weight";
			return true;
		}
		return false;
	} else if (starts_with(s, "vision_tower.")) {
		rest = s.substr(std::strlen("vision_tower."));
		if (starts_with(rest, "vision_model.")) {
			fam = Fam::Siglip;
			rest.erase(0u, std::strlen("vision_model."));
		} else if (starts_with(rest, "patch_embedder.") ||
		           starts_with(rest, "encoder.layers.") || rest == "std_bias" ||
		           rest == "std_scale") {
			fam = Fam::Gemma4;
		} else if (starts_with(rest, "transformer.") || starts_with(rest, "patch_conv.") ||
		           starts_with(rest, "ln_pre.")) {
			fam = Fam::Pixtral;
		}
	} else if (starts_with(s, "vision_model.")) {
		rest = s.substr(std::strlen("vision_model."));
		if (starts_with(rest, "patch_embedding.") || rest == "class_embedding" ||
		    rest == "positional_embedding_vlm" || starts_with(rest, "layernorm_pre.") ||
		    starts_with(rest, "layernorm_post.") || starts_with(rest, "model.layers.") ||
		    starts_with(rest, "vision_adapter.")) {
			fam = Fam::Llama4;
		} else {
			fam = Fam::Siglip;
		}
	} else if (starts_with(s, "multi_modal_projector.")) {
		fam  = Fam::Proj;
		rest = s.substr(std::strlen("multi_modal_projector."));
	} else if (starts_with(s, "mm_projector.")) {
		fam  = Fam::Proj;
		rest = s.substr(std::strlen("mm_projector."));
	} else {
		return false;
	}

	if (fam == Fam::Proj && rest == "mm_input_projection_weight") {
		out_canon = "vision.merger.input_proj.weight";
		return true;
	}
	if (fam == Fam::Gemma4) {
		if (rest == "patch_embedder.position_embedding_table") {
			out_canon = "vision.pos_embed.weight";
			return true;
		}
		if (rest == "std_bias") {
			out_canon = "vision.std_bias";
			return true;
		}
		if (rest == "std_scale") {
			out_canon = "vision.std_scale";
			return true;
		}
	}
	if (fam == Fam::Llama4) {
		if (rest == "class_embedding") {
			out_canon = "vision.class_embed.weight";
			return true;
		}
		if (rest == "positional_embedding_vlm") {
			out_canon = "vision.pos_embed.weight";
			return true;
		}
	}

	std::string stem, suf;
	if (ends_with(rest, ".weight")) {
		stem = rest.substr(0u, rest.size() - 7u);
		suf  = "weight";
	} else if (ends_with(rest, ".bias")) {
		stem = rest.substr(0u, rest.size() - 5u);
		suf  = "bias";
	} else if (fam == Fam::Gemma4) {
		for (const char *clip_suf :
		     {"input_min", "input_max", "output_min", "output_max"}) {
			const std::string dot_suf = std::string(".") + clip_suf;
			if (ends_with(rest, dot_suf)) {
				stem = rest.substr(0u, rest.size() - dot_suf.size());
				suf = clip_suf;
				break;
			}
		}
		if (suf.empty())
			return false;
	} else {
		return false;
	}

	std::string canon, idx, tail, leaf;
	bool        ok = false;
	switch (fam) {
	case Fam::Qwen:
		if (vision_split_indexed(stem, "blocks.", idx, tail)) {
			ok = vision_lookup(CINDER_VNE(kQwenBlk), tail, leaf);
			if (ok)
				canon = "vision.blk." + idx + "." + leaf;
		} else if (vision_split_indexed(stem, "deepstack_merger_list.", idx, tail)) {
			ok = vision_lookup(CINDER_VNE(kQwenDeepstack), tail, leaf);
			if (ok)
				canon = "vision.deepstack." + idx + "." + leaf;
		} else {
			ok = vision_lookup(CINDER_VNE(kQwenTop), stem, canon);
		}
		break;
	case Fam::Pixtral:
		if (starts_with(stem, "transformer."))
			stem.erase(0u, std::strlen("transformer."));
		if (vision_split_indexed(stem, "layers.", idx, tail)) {
			ok = vision_lookup(CINDER_VNE(kPixtralBlk), tail, leaf);
			if (ok)
				canon = "vision.blk." + idx + "." + leaf;
		} else {
			ok = vision_lookup(CINDER_VNE(kPixtralTop), stem, canon);
		}
		break;
	case Fam::Siglip:
		if (vision_split_indexed(stem, "encoder.layers.", idx, tail)) {
			ok = vision_lookup(CINDER_VNE(kSiglipBlk), tail, leaf);
			if (ok)
				canon = "vision.blk." + idx + "." + leaf;
		} else {
			ok = vision_lookup(CINDER_VNE(kSiglipTop), stem, canon);
		}
		break;
	case Fam::Gemma4:
		if (vision_split_indexed(stem, "encoder.layers.", idx, tail)) {
			if (ends_with(tail, ".linear"))
				tail.erase(tail.size() - 7u);
			ok = vision_lookup(CINDER_VNE(kGemma4Blk), tail, leaf);
			if (ok)
				canon = "vision.blk." + idx + "." + leaf;
		} else {
			ok = vision_lookup(CINDER_VNE(kGemma4Top), stem, canon);
		}
		break;
	case Fam::Llama4:
		if (vision_split_indexed(stem, "model.layers.", idx, tail)) {
			ok = vision_lookup(CINDER_VNE(kLlama4Blk), tail, leaf);
			if (ok)
				canon = "vision.blk." + idx + "." + leaf;
		} else {
			ok = vision_lookup(CINDER_VNE(kLlama4Top), stem, canon);
		}
		break;
	case Fam::Proj:
		ok = vision_lookup(CINDER_VNE(kProjTop), stem, canon);
		break;
	}
	if (!ok)
		return false;
	out_canon = canon + "." + suf;
	return true;
}

#undef CINDER_VNE

int hf_parse_vision_config(const std::string &dir_path,
			   const JsonValue &config_json,
			   VisionConfig &out_cfg,
			   std::string *err)
{
	out_cfg = VisionConfig{};
	const JsonValue *vc = config_json.find("vision_config");
	if (!vc || !vc->is_object()) {
		set_err(err, "config.json has no vision_config");
		return -ENOTSUP;
	}
	const JsonValue *rt = &config_json;
	const JsonValue *tc = pick_text_config(config_json);

	const std::string vtype = ascii_lower(json_str(vc, "model_type"));
	const std::string rtype = ascii_lower(json_str(rt, "model_type"));
	std::string       archs;
	if (const JsonValue *a = rt->find("architectures"); a && a->is_array()) {
		for (const JsonValue &e : a->as_array()) {
			if (e.is_string())
				archs += ascii_lower(e.as_string()) + " ";
		}
	}
	const std::string rctx = rtype + " " + archs;
	auto has = [](const std::string &s, const char *n) { return s.find(n) != std::string::npos; };

	if (has(vtype, "gemma4"))
		out_cfg.arch = VisionArch::Gemma4;
	else if (has(vtype, "llama4"))
		out_cfg.arch = VisionArch::Llama4;
	else if (has(vtype, "pixtral"))
		out_cfg.arch = VisionArch::Pixtral;
	else if (has(vtype, "siglip"))
		out_cfg.arch = VisionArch::SigLip;
	else if (has(vtype, "qwen"))
		out_cfg.arch = VisionArch::Qwen3Vl;
	else if (has(rctx, "gemma4"))
		out_cfg.arch = VisionArch::Gemma4;
	else if (has(rctx, "llama4"))
		out_cfg.arch = VisionArch::Llama4;
	else if (has(rctx, "qwen"))
		out_cfg.arch = VisionArch::Qwen3Vl;
	else if (has(rctx, "pixtral") || has(rctx, "mistral3") || has(rctx, "ministral"))
		out_cfg.arch = VisionArch::Pixtral;
	else if (has(rctx, "gemma") || has(rctx, "siglip") || has(rctx, "llava") || has(rctx, "paligemma"))
		out_cfg.arch = VisionArch::SigLip;
	else {
		set_err(err, "unsupported vision_config (model_type '" + vtype + "', root '" + rtype + "')");
		return -ENOTSUP;
	}

	/* Per-architecture defaults. */
	switch (out_cfg.arch) {
	case VisionArch::Qwen3Vl:
		out_cfg.norm_kind               = VisionNormKind::LayerNorm;
		out_cfg.act_kind                = VisionActKind::GeluTanh;
		out_cfg.pos_embed_kind          = VisionPosEmbedKind::Learned2DBilinear;
		out_cfg.projector_kind          = VisionProjectorKind::QwenSpatialMerger;
		out_cfg.patch_size              = 16u;
		out_cfg.temporal_patch_size     = 2u;
		out_cfg.spatial_merge_size      = 2u;
		out_cfg.norm_eps                = 1e-6f;
		out_cfg.min_pixels              = 65536u;
		out_cfg.max_pixels              = 16777216u;
		break;
	case VisionArch::Pixtral:
		out_cfg.norm_kind      = VisionNormKind::RmsNorm;
		out_cfg.act_kind       = VisionActKind::SiluGated;
		out_cfg.pos_embed_kind = VisionPosEmbedKind::None;
		out_cfg.projector_kind = VisionProjectorKind::PixtralMergerMlp;
		out_cfg.has_pre_norm   = true;
		out_cfg.has_qkv_bias   = false;
		out_cfg.has_mlp_bias   = false;
		out_cfg.has_patch_bias = false;
		out_cfg.patch_size     = 16u;
		out_cfg.image_size     = 1024u;
		out_cfg.norm_eps       = 1e-5f;
		out_cfg.image_mean[0]  = 0.48145466f;
		out_cfg.image_mean[1]  = 0.4578275f;
		out_cfg.image_mean[2]  = 0.40821073f;
		out_cfg.image_std[0]   = 0.26862954f;
		out_cfg.image_std[1]   = 0.26130258f;
		out_cfg.image_std[2]   = 0.27577711f;
		break;
	case VisionArch::SigLip:
		out_cfg.norm_kind      = VisionNormKind::LayerNorm;
		out_cfg.act_kind       = VisionActKind::GeluTanh;
		out_cfg.pos_embed_kind = VisionPosEmbedKind::Learned2DBicubic;
		out_cfg.projector_kind = VisionProjectorKind::Mlp2LayerGelu;
		out_cfg.has_post_norm  = true;
		out_cfg.patch_size     = 14u;
		out_cfg.image_size     = 224u;
		out_cfg.norm_eps       = 1e-6f;
		break;
	case VisionArch::Gemma4:
		out_cfg.norm_kind = VisionNormKind::RmsNorm;
		out_cfg.act_kind = VisionActKind::GeluTanhGated;
		out_cfg.pos_embed_kind = VisionPosEmbedKind::Learned2DAxialSum;
		out_cfg.projector_kind = VisionProjectorKind::Gemma4PoolRmsProj;
		out_cfg.has_4_norms = true;
		out_cfg.has_qk_norm = true;
		out_cfg.has_v_norm_weightless = true;
		out_cfg.has_qkv_bias = false;
		out_cfg.has_mlp_bias = false;
		out_cfg.has_patch_bias = false;
		out_cfg.patch_embed_channels_last = true; /* HF input_proj takes HWC patches */
		out_cfg.use_bidir_image_attn_swa = true;
		out_cfg.patch_size = 16u;
		out_cfg.pooling_kernel_size = 3u;
		out_cfg.spatial_merge_size = 3u;
		out_cfg.default_output_length = 280u;
		out_cfg.num_position_embeddings = 10240u;
		out_cfg.rope_theta = 100.0f;
		out_cfg.norm_eps = 1e-6f;
		out_cfg.attn_scale_override = 1.0f;
		out_cfg.image_mean[0] = out_cfg.image_mean[1] = out_cfg.image_mean[2] = 0.0f;
		out_cfg.image_std[0] = out_cfg.image_std[1] = out_cfg.image_std[2] = 1.0f;
		break;
	case VisionArch::Llama4:
		out_cfg.norm_kind = VisionNormKind::LayerNorm;
		out_cfg.act_kind = VisionActKind::GeluExact;
		out_cfg.pos_embed_kind = VisionPosEmbedKind::LearnedFixed1D;
		out_cfg.projector_kind = VisionProjectorKind::Llama4PixelShuffleProj;
		out_cfg.has_pre_norm = true;
		out_cfg.has_post_norm = true;
		out_cfg.has_qkv_bias = true;
		out_cfg.has_mlp_bias = true;
		out_cfg.has_patch_bias = false;
		out_cfg.has_cls_token_end = true;
		out_cfg.use_bilinear_resize = true;
		out_cfg.patch_size = 14u;
		out_cfg.image_size = 336u;
		out_cfg.spatial_merge_size = 2u;
		out_cfg.max_tiles = 16u;
		out_cfg.rope_theta = 10000.0f;
		out_cfg.norm_eps = 1e-5f;
		break;
	case VisionArch::None:
		break;
	}

	bool resample_bilinear = false;
	/* Preprocessor sidecar overrides defaults; vision_config below is authoritative. */
	{
		JsonValue   pp_root;
		JsonValue vp_root;
		JsonValue proc_root;
		std::string raw;
		const JsonValue *pp = nullptr;
		const JsonValue *vp = nullptr;
		if (!dir_path.empty() &&
		    hf_read_file_string(hf_join_path(dir_path, "video_preprocessor_config.json"),
		                        raw) &&
		    json_parse(raw, vp_root, nullptr) == 0 && vp_root.is_object()) {
			vp = &vp_root;
		}
		raw.clear();
		if (!dir_path.empty() &&
		    hf_read_file_string(hf_join_path(dir_path, "processor_config.json"), raw) &&
		    json_parse(raw, proc_root, nullptr) == 0 && proc_root.is_object()) {
			if (!vp) {
				if (const JsonValue *vpo = proc_root.find("video_processor");
				    vpo && vpo->is_object())
					vp = vpo;
			}
		}
		raw.clear();
		if (!dir_path.empty() &&
		    hf_read_file_string(hf_join_path(dir_path, "preprocessor_config.json"), raw) &&
		    json_parse(raw, pp_root, nullptr) == 0 && pp_root.is_object()) {
			pp = &pp_root;
		} else if (proc_root.is_object()) {
			if (const JsonValue *ip = proc_root.find("image_processor");
			    ip && ip->is_object())
				pp = ip;
		}
		if (vp && out_cfg.arch == VisionArch::Qwen3Vl) {
			uint32_t u = 0u;
			if (get_u32_any(vp, nullptr, "temporal_patch_size", u) && u > 0u)
				out_cfg.temporal_patch_size = u;
			const JsonValue *vsz = vp->find("size");
			if (vsz && vsz->is_object()) {
				if (const JsonValue *v = vsz->find("shortest_edge");
				    v && v->is_number() && v->as_int(0) > 0)
					out_cfg.video_min_pixels =
						static_cast<uint64_t>(v->as_int(0));
				if (const JsonValue *v = vsz->find("longest_edge");
				    v && v->is_number() && v->as_int(0) > 0)
					out_cfg.video_max_pixels =
						static_cast<uint64_t>(v->as_int(0));
			}
			if (const JsonValue *v = vp->find("min_pixels");
			    v && v->is_number() && v->as_int(0) > 0)
				out_cfg.video_min_pixels = static_cast<uint64_t>(v->as_int(0));
			if (const JsonValue *v = vp->find("max_pixels");
			    v && v->is_number() && v->as_int(0) > 0)
				out_cfg.video_max_pixels = static_cast<uint64_t>(v->as_int(0));
		}
		if (pp) {
			json_f32x3(pp, "image_mean", out_cfg.image_mean);
			json_f32x3(pp, "image_std", out_cfg.image_std);
			if (const JsonValue *rs = pp->find("resample"); rs && rs->is_number() && rs->as_int(-1) == 2)
				resample_bilinear = true;
			uint32_t u = 0u;
			if (get_u32_any(pp, nullptr, "patch_size", u) && u > 0u)
				out_cfg.patch_size = u;
			if (get_u32_any(pp, nullptr, "temporal_patch_size", u) && u > 0u)
				out_cfg.temporal_patch_size = u;
			if (out_cfg.arch == VisionArch::Qwen3Vl) {
				if (get_u32_any(pp, nullptr, "merge_size", u) && u > 0u)
					out_cfg.spatial_merge_size = u;
			} else if (out_cfg.arch == VisionArch::Gemma4) {
				if (get_u32_any(pp, nullptr, "pooling_kernel_size", u) && u > 0u) {
					out_cfg.pooling_kernel_size = u;
					out_cfg.spatial_merge_size = u;
				}
				if (get_u32_any(pp, nullptr, "max_soft_tokens", u) && u > 0u)
					out_cfg.default_output_length = u;
			} else if (out_cfg.arch == VisionArch::Llama4) {
				if (get_u32_any(pp, nullptr, "max_patches", u) && u > 0u)
					out_cfg.max_tiles = u;
			}
			const JsonValue *sz = pp->find("size");
			if (sz && sz->is_object()) {
				if (out_cfg.arch == VisionArch::Qwen3Vl) {
					if (const JsonValue *v = sz->find("shortest_edge"); v && v->is_number() && v->as_int(0) > 0)
						out_cfg.min_pixels = static_cast<uint64_t>(v->as_int(0));
					if (const JsonValue *v = sz->find("longest_edge"); v && v->is_number() && v->as_int(0) > 0)
						out_cfg.max_pixels = static_cast<uint64_t>(v->as_int(0));
				} else if (out_cfg.arch == VisionArch::Pixtral) {
					if (get_u32_any(sz, nullptr, "longest_edge", u) && u > 0u)
						out_cfg.image_size = u;
				} else if (get_u32_any(sz, nullptr, "height", u) && u > 0u) {
					out_cfg.image_size = u;
				}
			}
			if (out_cfg.arch == VisionArch::Qwen3Vl) {
				if (const JsonValue *v = pp->find("min_pixels"); v && v->is_number() && v->as_int(0) > 0)
					out_cfg.min_pixels = static_cast<uint64_t>(v->as_int(0));
				if (const JsonValue *v = pp->find("max_pixels"); v && v->is_number() && v->as_int(0) > 0)
					out_cfg.max_pixels = static_cast<uint64_t>(v->as_int(0));
			}
		}
	}

	if (!get_u32_any(vc, nullptr, "depth", out_cfg.depth))
		get_u32_any(vc, nullptr, "num_hidden_layers", out_cfg.depth);
	get_u32_any(vc, nullptr, "hidden_size", out_cfg.hidden_size);
	get_u32_any(vc, nullptr, "intermediate_size", out_cfg.intermediate_size);
	if (!get_u32_any(vc, nullptr, "num_heads", out_cfg.num_heads))
		get_u32_any(vc, nullptr, "num_attention_heads", out_cfg.num_heads);
	if (!get_u32_any(vc, nullptr, "in_channels", out_cfg.in_channels) &&
	    !get_u32_any(vc, nullptr, "in_chans", out_cfg.in_channels))
		get_u32_any(vc, nullptr, "num_channels", out_cfg.in_channels);
	get_u32_any(vc, nullptr, "patch_size", out_cfg.patch_size);
	get_u32_any(vc, nullptr, "temporal_patch_size", out_cfg.temporal_patch_size);
	get_u32_any(vc, nullptr, "image_size", out_cfg.image_size);
	get_u32_any(vc, nullptr, "num_position_embeddings", out_cfg.num_position_embeddings);
	get_u32_any(vc, nullptr, "out_hidden_size", out_cfg.out_hidden_size);
	if (!get_f32_any(vc, nullptr, "layer_norm_eps", out_cfg.norm_eps))
		get_f32_any(vc, nullptr, "rms_norm_eps", out_cfg.norm_eps);
	get_f32_any(vc, nullptr, "rope_theta", out_cfg.rope_theta);
	if (const JsonValue *rp = vc->find("rope_parameters"); rp && rp->is_object())
		get_f32_any(rp, nullptr, "rope_theta", out_cfg.rope_theta);

	const std::string act = ascii_lower(json_str(vc, "hidden_act"));
	if (out_cfg.arch == VisionArch::Qwen3Vl || out_cfg.arch == VisionArch::SigLip) {
		if (act == "silu" || act == "swish")
			out_cfg.act_kind = VisionActKind::SiluGated;
		else if (act == "gelu")
			out_cfg.act_kind = VisionActKind::GeluExact;
		else if (act == "gelu_pytorch_tanh" || act == "gelu_new" || act == "gelu_fast")
			out_cfg.act_kind = VisionActKind::GeluTanh;
	}

	if (const JsonValue *ds = vc->find("deepstack_visual_indexes"); ds && ds->is_array()) {
		for (const JsonValue &e : ds->as_array()) {
			const int64_t x = e.as_int(-1);
			if (e.is_number() && x >= 0 && x <= std::numeric_limits<int32_t>::max())
				out_cfg.deepstack_visual_indexes.push_back(static_cast<uint32_t>(x));
		}
	}

	if (resample_bilinear)
		out_cfg.use_bilinear_resize = true;

	uint32_t text_hidden = 0u;
	get_u32_any(tc, nullptr, "hidden_size", text_hidden);

	switch (out_cfg.arch) {
	case VisionArch::Qwen3Vl:
		get_u32_any(vc, nullptr, "spatial_merge_size", out_cfg.spatial_merge_size);
		break;
	case VisionArch::Pixtral: {
		uint32_t sm = 0u;
		if (!get_u32_any(vc, nullptr, "spatial_merge_size", sm))
			get_u32_any(rt, nullptr, "spatial_merge_size", sm);
		if (sm > 1u) {
			out_cfg.spatial_merge_size      = sm;
			out_cfg.has_spatial_patch_merger = true;
		}
		break;
	}
	case VisionArch::SigLip: {
		get_u32_any(rt, nullptr, "mm_tokens_per_image", out_cfg.mm_tokens_per_image);
		if (out_cfg.mm_tokens_per_image != 0u) {
			out_cfg.projector_kind = VisionProjectorKind::SigLipAvgPoolRms;
			out_cfg.use_bilinear_resize = true;
			/* Pooling kernel = patches-per-side / sqrt(mm_tokens_per_image). */
			const uint32_t side = (out_cfg.patch_size > 0u) ? out_cfg.image_size / out_cfg.patch_size : 0u;
			uint32_t       tok_side = 0u;
			while ((tok_side + 1u) * (tok_side + 1u) <= out_cfg.mm_tokens_per_image)
				tok_side++;
			if (tok_side > 0u && tok_side * tok_side == out_cfg.mm_tokens_per_image &&
			    side % tok_side == 0u)
				out_cfg.spatial_merge_size = side / tok_side;
		}
		if (out_cfg.projector_kind == VisionProjectorKind::Mlp2LayerGelu)
			out_cfg.has_post_norm = false;
		break;
	}
	case VisionArch::Gemma4: {
		uint32_t u = 0u;
		if (get_u32_any(vc, nullptr, "pooling_kernel_size", u) && u > 0u) {
			out_cfg.pooling_kernel_size = u;
			out_cfg.spatial_merge_size = u;
		}
		if (get_u32_any(vc, nullptr, "default_output_length", u) && u > 0u)
			out_cfg.default_output_length = u;
		else if (get_u32_any(rt, nullptr, "vision_soft_tokens_per_image", u) && u > 0u)
			out_cfg.default_output_length = u;
		if (get_u32_any(vc, nullptr, "position_embedding_size", u) && u > 0u)
			out_cfg.num_position_embeddings = u;
		if (const JsonValue *v = vc->find("standardize"); v && v->is_bool())
			out_cfg.standardize = v->as_bool();
		if (const JsonValue *v = vc->find("use_clipped_linears"); v && v->is_bool())
			out_cfg.use_clipped_linears = v->as_bool();
		/* Gemma 4 HF vision encoder never uses external mean/std (scales 2*(x-0.5) internally). */
		out_cfg.image_mean[0] = out_cfg.image_mean[1] = out_cfg.image_mean[2] = 0.0f;
		out_cfg.image_std[0] = out_cfg.image_std[1] = out_cfg.image_std[2] = 1.0f;
		break;
	}
	case VisionArch::Llama4: {
		float psr = 0.5f;
		if (get_f32_any(vc, nullptr, "pixel_shuffle_ratio", psr) && psr > 0.0f &&
		    psr <= 1.0f) {
			const uint32_t inv =
				static_cast<uint32_t>(std::lround(1.0 / static_cast<double>(psr)));
			if (inv > 0u)
				out_cfg.spatial_merge_size = inv;
		}
		if (out_cfg.patch_size > 0u && out_cfg.image_size > 0u) {
			const uint32_t side = out_cfg.image_size / out_cfg.patch_size;
			out_cfg.num_position_embeddings = side * side + 1u;
		}
		break;
	}
	case VisionArch::None:
		break;
	}

	if (out_cfg.num_position_embeddings == 0u &&
	    out_cfg.pos_embed_kind != VisionPosEmbedKind::None && out_cfg.patch_size > 0u &&
	    out_cfg.image_size > 0u) {
		const uint32_t side = out_cfg.image_size / out_cfg.patch_size;
		out_cfg.num_position_embeddings =
			side * side + (out_cfg.has_cls_token_end ? 1u : 0u);
	}
	if (out_cfg.out_hidden_size == 0u)
		out_cfg.out_hidden_size = text_hidden;

	if (!json_i32_any(rt, tc, "image_token_id", out_cfg.image_token_id))
		json_i32_any(rt, tc, "image_token_index", out_cfg.image_token_id);
	if (!json_i32_any(rt, tc, "video_token_id", out_cfg.video_token_id))
		json_i32_any(rt, tc, "video_token_index", out_cfg.video_token_id);
	if (!json_i32_any(rt, tc, "vision_start_token_id", out_cfg.vision_start_token_id))
		json_i32_any(rt, tc, "boi_token_id", out_cfg.vision_start_token_id);
	if (!json_i32_any(rt, tc, "vision_end_token_id", out_cfg.vision_end_token_id))
		json_i32_any(rt, tc, "eoi_token_id", out_cfg.vision_end_token_id);
	json_i32_any(vc, rt, "image_break_token_id", out_cfg.image_break_token_id);
	json_i32_any(vc, rt, "image_end_token_id", out_cfg.image_end_token_id);
	for (const JsonValue *o : {vc, rt}) {
		if (const JsonValue *v = o->find("vision_feature_layer"); v && v->is_number()) {
			const int64_t x = v->as_int(-1);
			if (x >= std::numeric_limits<int32_t>::min() && x <= std::numeric_limits<int32_t>::max())
				out_cfg.vision_feature_layer = static_cast<int32_t>(x);
			break;
		}
	}

	if (!out_cfg.valid()) {
		set_err(err, "incomplete vision_config in config.json");
		return -EINVAL;
	}
	return 0;
}

int hf_load_tokenizer_from_dir(const std::string &dir_path,
			       Tokenizer &tok,
			       std::string *err)
{
	if (dir_path.empty()) {
		set_err(err, "missing model directory for tokenizer loading");
		return -EINVAL;
	}
	return tok.load_from_hf_json(dir_path, err);
}

void hf_reconcile_gptoss_moe_layout(
	const std::function<const TensorView *(const std::string &)> &find_tensor, ModelConfig &cfg)
{
	if (!find_tensor || cfg.arch != ArchKind::GptOss)
		return;
	for (uint32_t l = 0u; l < cfg.n_layers; l++) {
		const std::string pfx = "blk." + std::to_string(l) + ".";
		if (find_tensor(pfx + "ffn_gate_up_exps.weight") != nullptr) {
			cfg.moe_gate_up_interleaved = true;
			return;
		}
		if (find_tensor(pfx + "ffn_gate_exps.weight") != nullptr ||
		    find_tensor(pfx + "ffn_down_exps.weight") != nullptr) {
			cfg.moe_gate_up_interleaved = false;
			return;
		}
	}
	cfg.moe_gate_up_interleaved = false;
}

int hf_parse_whisper_sidecars(const std::string &dir_path, WhisperConfig &out_cfg, std::string *err)
{
	if (dir_path.empty())
		return 0;
	/* Optional preprocessor_config.json */
	{
		std::string raw;
		if (hf_read_file_string(hf_join_path(dir_path, "preprocessor_config.json"), raw)) {
			JsonValue pp;
			if (json_parse(raw, pp, err) != 0 || !pp.is_object()) {
				if (err && err->empty())
					*err = "invalid Whisper preprocessor_config.json";
				return -EINVAL;
			}
			uint32_t v = 0u;
			if (get_u32_any(&pp, &pp, "feature_size", v) && v > 0u)
				out_cfg.num_mel_bins = v;
			if (get_u32_any(&pp, &pp, "sampling_rate", v) && v > 0u)
				out_cfg.sample_rate = v;
			if (get_u32_any(&pp, &pp, "n_fft", v) && v > 0u)
				out_cfg.n_fft = v;
			if (get_u32_any(&pp, &pp, "hop_length", v) && v > 0u)
				out_cfg.hop_length = v;
			if (get_u32_any(&pp, &pp, "chunk_length", v) && v > 0u)
				out_cfg.chunk_length_sec = v;
		}
	}
	/* Optional generation_config.json */
	{
		std::string raw;
		if (hf_read_file_string(hf_join_path(dir_path, "generation_config.json"), raw)) {
			JsonValue gc;
			if (json_parse(raw, gc, err) != 0 || !gc.is_object()) {
				if (err && err->empty())
					*err = "invalid Whisper generation_config.json";
				return -EINVAL;
			}
			json_i32_any(&gc, &gc, "bos_token_id", out_cfg.bos_token_id);
			json_i32_any(&gc, &gc, "eos_token_id", out_cfg.eos_token_id);
			json_i32_any(&gc, &gc, "decoder_start_token_id",
			             out_cfg.decoder_start_token_id);
			json_i32_any(&gc, &gc, "pad_token_id", out_cfg.pad_token_id);
			json_i32_any(&gc, &gc, "no_timestamps_token_id",
			             out_cfg.no_timestamps_token_id);
			if (const JsonValue *ml = gc.find("is_multilingual"); ml && ml->is_bool())
				out_cfg.is_multilingual = ml->as_bool();
			auto parse_i32_vec = [](const JsonValue *arr, std::vector<int32_t> &dst) {
				if (!arr || !arr->is_array())
					return;
				dst.clear();
				for (const JsonValue &v : arr->as_array()) {
					if (v.is_number())
						dst.push_back(static_cast<int32_t>(v.as_int(0)));
				}
			};
			parse_i32_vec(gc.find("suppress_tokens"), out_cfg.suppress_tokens);
			parse_i32_vec(gc.find("begin_suppress_tokens"),
			              out_cfg.begin_suppress_tokens);
			if (const JsonValue *lm = gc.find("lang_to_id"); lm && lm->is_object()) {
				for (const auto &kv : lm->as_object()) {
					if (!kv.second.is_number())
						continue;
					std::string code = kv.first;
					if (code.size() >= 4u && code.substr(0u, 2u) == "<|" &&
					    code.substr(code.size() - 2u) == "|>") {
						code = code.substr(2u, code.size() - 4u);
					}
					if (!code.empty())
						out_cfg.lang_to_id[code] =
							static_cast<int32_t>(kv.second.as_int(-1));
				}
			}
			if (const JsonValue *tm = gc.find("task_to_id"); tm && tm->is_object()) {
				if (const JsonValue *tr = tm->find("transcribe");
				    tr && tr->is_number())
					out_cfg.transcribe_token_id =
						static_cast<int32_t>(tr->as_int(-1));
				if (const JsonValue *tl = tm->find("translate");
				    tl && tl->is_number())
					out_cfg.translate_token_id =
						static_cast<int32_t>(tl->as_int(-1));
			}
		}
	}
	if (!out_cfg.valid()) {
		set_err(err, "invalid Whisper sidecar configuration");
		return -EINVAL;
	}
	return 0;
}

int hf_parse_qwen3_tts_sidecars(const std::string &dir_path, Qwen3TtsConfig &out_cfg,
                                std::string *err)
{
	if (dir_path.empty())
		return 0;
	/* Optional generation_config.json */
	{
		std::string raw;
		if (hf_read_file_string(hf_join_path(dir_path, "generation_config.json"), raw)) {
			JsonValue gc;
			if (json_parse(raw, gc, err) != 0 || !gc.is_object()) {
				if (err && err->empty())
					*err = "invalid Qwen3-TTS generation_config.json";
				return -EINVAL;
			}
			get_f32_any(&gc, &gc, "temperature", out_cfg.default_temperature);
			get_f32_any(&gc, &gc, "top_p", out_cfg.default_top_p);
			json_i32_any(&gc, &gc, "top_k", out_cfg.default_top_k);
			get_f32_any(&gc, &gc, "repetition_penalty",
			            out_cfg.default_repetition_penalty);
			get_f32_any(&gc, &gc, "subtalker_temperature",
			            out_cfg.subtalker_temperature);
			get_f32_any(&gc, &gc, "subtalker_top_p", out_cfg.subtalker_top_p);
			json_i32_any(&gc, &gc, "subtalker_top_k", out_cfg.subtalker_top_k);
			get_u32_any(&gc, &gc, "max_new_tokens", out_cfg.default_max_new_tokens);
		}
	}
	/* Speech tokenizer config: <dir>/speech_tokenizer/config.json */
	const std::string st_dir = hf_join_path(dir_path, "speech_tokenizer");
	out_cfg.speech_tokenizer_dir = st_dir;
	{
		std::string raw;
		if (hf_read_file_string(hf_join_path(st_dir, "config.json"), raw)) {
			JsonValue sc;
			if (json_parse(raw, sc, err) != 0 || !sc.is_object()) {
				if (err && err->empty())
					*err = "invalid speech_tokenizer/config.json";
				return -EINVAL;
			}
			get_u32_any(&sc, &sc, "output_sample_rate", out_cfg.output_sample_rate);
			get_u32_any(&sc, &sc, "decode_upsample_rate", out_cfg.decode_upsample_rate);
			get_u32_any(&sc, &sc, "input_sample_rate", out_cfg.enc_input_sample_rate);
			get_u32_any(&sc, &sc, "encode_downsample_rate",
			            out_cfg.encode_downsample_rate);
			get_u32_any(&sc, &sc, "encoder_valid_num_quantizers",
			            out_cfg.enc_valid_num_quantizers);
			auto parse_u32_arr = [](const JsonValue *a, std::vector<uint32_t> &dst) {
				if (!a || !a->is_array())
					return;
				dst.clear();
				for (const JsonValue &v : a->as_array()) {
					if (v.is_number() && v.as_int(0) > 0)
						dst.push_back(static_cast<uint32_t>(v.as_int(0)));
				}
			};
			if (const JsonValue *ec = sc.find("encoder_config");
			    ec && ec->is_object()) {
				get_u32_any(ec, ec, "sampling_rate", out_cfg.enc_input_sample_rate);
				get_u32_any(ec, ec, "num_semantic_quantizers",
				            out_cfg.enc_num_semantic_quantizers);
				get_u32_any(ec, ec, "codebook_size", out_cfg.enc_codebook_size);
				get_u32_any(ec, ec, "codebook_dim", out_cfg.enc_codebook_dim);
				get_u32_any(ec, ec, "hidden_size", out_cfg.enc_hidden_size);
				get_u32_any(ec, ec, "intermediate_size",
				            out_cfg.enc_intermediate_size);
				get_u32_any(ec, ec, "num_hidden_layers",
				            out_cfg.enc_num_hidden_layers);
				get_u32_any(ec, ec, "num_attention_heads",
				            out_cfg.enc_num_attention_heads);
				get_u32_any(ec, ec, "num_key_value_heads",
				            out_cfg.enc_num_key_value_heads);
				get_u32_any(ec, ec, "head_dim", out_cfg.enc_head_dim);
				get_u32_any(ec, ec, "num_filters", out_cfg.enc_num_filters);
				get_u32_any(ec, ec, "compress", out_cfg.enc_compress);
				get_u32_any(ec, ec, "kernel_size", out_cfg.enc_kernel_size);
				get_u32_any(ec, ec, "last_kernel_size",
				            out_cfg.enc_last_kernel_size);
				get_u32_any(ec, ec, "residual_kernel_size",
				            out_cfg.enc_residual_kernel_size);
				get_u32_any(ec, ec, "sliding_window", out_cfg.enc_sliding_window);
				get_f32_any(ec, ec, "norm_eps", out_cfg.enc_norm_eps);
				get_f32_any(ec, ec, "rope_theta", out_cfg.enc_rope_theta);
				parse_u32_arr(ec->find("upsampling_ratios"),
				              out_cfg.enc_upsampling_ratios);
			}
			if (const JsonValue *dc = sc.find("decoder_config");
			    dc && dc->is_object()) {
				get_u32_any(dc, dc, "codebook_dim", out_cfg.dec_codebook_dim);
				get_u32_any(dc, dc, "codebook_size", out_cfg.dec_codebook_size);
				get_u32_any(dc, dc, "latent_dim", out_cfg.dec_latent_dim);
				get_u32_any(dc, dc, "decoder_dim", out_cfg.dec_decoder_dim);
				get_u32_any(dc, dc, "hidden_size", out_cfg.dec_hidden_size);
				get_u32_any(dc, dc, "intermediate_size",
				            out_cfg.dec_intermediate_size);
				get_u32_any(dc, dc, "num_hidden_layers",
				            out_cfg.dec_num_hidden_layers);
				get_u32_any(dc, dc, "num_attention_heads",
				            out_cfg.dec_num_attention_heads);
				get_u32_any(dc, dc, "num_key_value_heads",
				            out_cfg.dec_num_key_value_heads);
				get_u32_any(dc, dc, "head_dim", out_cfg.dec_head_dim);
				get_u32_any(dc, dc, "sliding_window", out_cfg.dec_sliding_window);
				get_f32_any(dc, dc, "rms_norm_eps", out_cfg.dec_rms_norm_eps);
				get_f32_any(dc, dc, "rope_theta", out_cfg.dec_rope_theta);
				parse_u32_arr(dc->find("upsampling_ratios"),
				              out_cfg.dec_upsampling_ratios);
				parse_u32_arr(dc->find("upsample_rates"),
				              out_cfg.dec_upsample_rates);
			}
		}
	}
	if (!out_cfg.valid()) {
		set_err(err, "invalid Qwen3-TTS sidecar configuration");
		return -EINVAL;
	}
	return 0;
}

int hf_parse_orpheus_sidecars(const std::string &dir_path, ModelConfig &out_cfg, std::string *err)
{
	(void)err;
	if (dir_path.empty() || out_cfg.arch != ArchKind::Llama || out_cfg.vocab_size < 156938u ||
	    out_cfg.vocab_size > 156960u)
		return 0;

	bool has_tok1 = false;
	bool has_tok10 = false;

	std::string tc_raw;
	if (hf_read_file_string(hf_join_path(dir_path, "tokenizer_config.json"), tc_raw) &&
	    tc_raw.find("<custom_token_1>") != std::string::npos &&
	    tc_raw.find("<custom_token_10>") != std::string::npos) {
		JsonValue tc_json;
		if (json_parse(tc_raw, tc_json, nullptr) == 0 && tc_json.is_object()) {
			if (const JsonValue *dec = tc_json.find("added_tokens_decoder");
			    dec && dec->is_object()) {
				const JsonValue *t1 = dec->find("128257");
				const JsonValue *t10 = dec->find("128266");
				if (t1 && t1->is_object()) {
					if (const JsonValue *c = t1->find("content");
					    c && c->is_string() &&
					    c->as_string() == "<custom_token_1>")
						has_tok1 = true;
				}
				if (t10 && t10->is_object()) {
					if (const JsonValue *c = t10->find("content");
					    c && c->is_string() &&
					    c->as_string() == "<custom_token_10>")
						has_tok10 = true;
				}
			}
		}
	}

	if (!has_tok1 || !has_tok10) {
		std::string tj_raw;
		if (hf_read_file_string(hf_join_path(dir_path, "tokenizer.json"), tj_raw) &&
		    tj_raw.find("<custom_token_1>") != std::string::npos &&
		    tj_raw.find("<custom_token_10>") != std::string::npos) {
			JsonValue tj_json;
			if (json_parse(tj_raw, tj_json, nullptr) == 0 && tj_json.is_object()) {
				if (const JsonValue *at = tj_json.find("added_tokens");
				    at && at->is_array()) {
					for (const JsonValue &entry : at->as_array()) {
						if (!entry.is_object())
							continue;
						const JsonValue *idv = entry.find("id");
						const JsonValue *cv = entry.find("content");
						if (!idv || !idv->is_number() || !cv ||
						    !cv->is_string())
							continue;
						const int64_t tid = idv->as_int(-1);
						if (tid == kOrpheusStartOfSpeechId &&
						    cv->as_string() == "<custom_token_1>")
							has_tok1 = true;
						else if (tid == kOrpheusFirstAudioMarkerId &&
						         cv->as_string() == "<custom_token_10>")
							has_tok10 = true;
					}
				}
			}
		}
	}

	if (!has_tok1 || !has_tok10)
		return 0;

	out_cfg.arch = ArchKind::OrpheusTts;
	out_cfg.arch_name = "orpheus_tts";
	out_cfg.encoder.task = ModelTask::TextToSpeech;
	out_cfg.orpheus = OrpheusTtsConfig{};
	out_cfg.orpheus.has_custom_token_markers = true;
	out_cfg.orpheus.model_dir = dir_path;

	std::string gc_raw;
	if (hf_read_file_string(hf_join_path(dir_path, "generation_config.json"), gc_raw)) {
		JsonValue gc;
		if (json_parse(gc_raw, gc, nullptr) == 0 && gc.is_object()) {
			get_f32_any(&gc, &gc, "temperature", out_cfg.orpheus.default_temperature);
			get_f32_any(&gc, &gc, "top_p", out_cfg.orpheus.default_top_p);
			get_f32_any(&gc, &gc, "repetition_penalty",
			            out_cfg.orpheus.default_repetition_penalty);
		}
	}
	return 0;
}

void hf_reconcile_model_config(
	const std::function<const TensorView *(const std::string &)> &find_tensor,
	ModelConfig &cfg)
{
	if (!find_tensor)
		return;
	if (cfg.arch == ArchKind::Whisper) {
		cfg.whisper.tied_embeddings = (find_tensor("whisper.proj_out.weight") == nullptr);
		cfg.tied_embeddings = cfg.whisper.tied_embeddings;
		return;
	}
	if (cfg.arch == ArchKind::Parakeet)
		return;
	if (cfg.arch == ArchKind::Qwen3Tts) {
		const auto *proj_t =
			find_tensor("talker.code_predictor.small_to_mtp_projection.weight");
		cfg.tts.has_small_to_mtp_projection = (proj_t != nullptr);
		return;
	}
	const bool has_output_weight = (find_tensor("output.weight") != nullptr);
	const TensorView *cls_out = find_tensor("cls.output.weight");
	const uint32_t cls_num_labels = (cls_out && cls_out->ndims >= 2u &&
	                                 cls_out->dims[1] <= std::numeric_limits<uint32_t>::max())
	                                        ? static_cast<uint32_t>(cls_out->dims[1])
	                                        : 0u;
	encoder_reconcile_post_load(cfg, has_output_weight,
	                            find_tensor("cls.pooler.weight") != nullptr,
	                            find_tensor("cls.norm.weight") != nullptr, cls_out != nullptr,
	                            cls_num_labels, find_tensor("position_embd.weight") != nullptr,
	                            find_tensor("token_type_embd.weight") != nullptr,
	                            find_tensor("token_embd_norm.weight") != nullptr);
	if (!has_output_weight && !cfg.is_encoder_only())
		cfg.tied_embeddings = true;
	for (uint32_t l = 0u; l < cfg.n_layers; l++) {
		if (cfg.layer_kind(l) == LayerKind::FullAttention) {
			if (find_tensor("blk." + std::to_string(l) + ".attn_q_norm.weight") !=
			    nullptr) {
				cfg.has_qk_norm = true;
				if (cfg.arch == ArchKind::Cohere)
					cfg.qk_norm_per_head_layernorm = true;
			}
			if (cfg.arch != ArchKind::Gemma4 && cfg.arch != ArchKind::Gemma3n) {
				if (const TensorView *qv = find_tensor("blk." + std::to_string(l) +
				                                       ".attn_q.weight")) {
					const uint64_t q_out = qv->dims[1];
					const uint64_t base_q = static_cast<uint64_t>(cfg.n_heads) *
					                        cfg.head_dim_for_layer(l);
					if (q_out == base_q * 2u)
						cfg.has_attn_output_gate = true;
					else if (q_out == base_q)
						cfg.has_attn_output_gate = false;
				}
			}
			break;
		}
	}
	if (cfg.n_mtp_layers > 0u) {
		const std::string mtp_pfx = "blk." + std::to_string(cfg.n_layers) + ".";
		if (find_tensor(mtp_pfx + "nextn.eh_proj.weight") == nullptr)
			cfg.n_mtp_layers = 0u;
	}
	hf_reconcile_gptoss_moe_layout(find_tensor, cfg);
	/* Reconcile LFM2 dense FFN width against actual checkpoint weight shape if pre-adjusted. */
	if (cfg.is_lfm2()) {
		for (uint32_t l = 0u; l < cfg.n_layers; l++) {
			if (!cfg.is_moe_layer(l)) {
				if (const TensorView *fg = find_tensor("blk." + std::to_string(l) +
				                                       ".ffn_gate.weight");
				    fg && fg->ndims >= 2u &&
				    fg->dims[1] <= std::numeric_limits<uint32_t>::max()) {
					cfg.d_ff = static_cast<uint32_t>(fg->dims[1]);
				}
				break;
			}
		}
	}

	std::vector<uint32_t> found_ple;

	for (uint32_t l = 0u; l < cfg.n_layers; l++) {
		if (find_tensor("blk." + std::to_string(l) + ".ple_key.weight") != nullptr)
			found_ple.push_back(l);
	}
	if (!found_ple.empty())
		cfg.ple_layers = std::move(found_ple);
	if (cfg.ple_head_dim == 0u && !cfg.has_gemma4_ple() && cfg.arch != ArchKind::Gemma4 &&
	    cfg.arch != ArchKind::Gemma3n) {
		const TensorView *pt = find_tensor("per_layer_token_embd.weight");
		if (!pt)
			pt = find_tensor("per_layer_token_embd.shard.0.weight");
		if (pt && pt->ndims >= 2u && pt->dims[0] <= std::numeric_limits<uint32_t>::max())
			cfg.ple_head_dim = static_cast<uint32_t>(pt->dims[0]);
	}
	/* encoder_reconcile_post_load already ran before tied_embeddings reconciliation above. */
}

} /* namespace cinder */
