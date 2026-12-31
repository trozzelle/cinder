/*
 * Cinder: formats/hf_config/audio_tts_tensor_map.cpp
 */

#include "formats/hf_config/internal/hf_config_internal.h"

namespace cinder
{
using namespace cinder::hf_detail;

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

} /* namespace cinder */
