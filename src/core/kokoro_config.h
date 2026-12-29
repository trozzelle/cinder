/*
 * Cinder: engine/kokoro_config.h
 *
 * Plain-data Kokoro-82M configuration (PLBERT + TextEncoder + ProsodyPredictor +
 * StyleTTS2/iSTFTNet), 54 built-in voices, OpenAI voice aliases, and voice
 * blend parsing.
 */
#ifndef CINDER_ENGINE_KOKORO_CONFIG_H
#define CINDER_ENGINE_KOKORO_CONFIG_H

#include "core/tts_config.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <dirent.h>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cinder
{

inline constexpr uint32_t kKokoroOutputSampleRate = 24000u;
inline constexpr uint32_t kKokoroMaxPhonemeTokens = 510u; /* 512 - 2 (BOS/EOS=0) */
inline constexpr uint32_t kKokoroStyleVecCols = 256u;

inline constexpr std::array<const char *, 54> kKokoroBuiltinVoices = {
	/* American English female (11) */
	"af_alloy",
	"af_aoede",
	"af_bella",
	"af_heart",
	"af_jessica",
	"af_kore",
	"af_nicole",
	"af_nova",
	"af_river",
	"af_sarah",
	"af_sky",
	/* American English male (9) */
	"am_adam",
	"am_echo",
	"am_eric",
	"am_fenrir",
	"am_liam",
	"am_michael",
	"am_onyx",
	"am_puck",
	"am_santa",
	/* British English female (4) */
	"bf_alice",
	"bf_emma",
	"bf_isabella",
	"bf_lily",
	/* British English male (4) */
	"bm_daniel",
	"bm_fable",
	"bm_george",
	"bm_lewis",
	/* Spanish (3) */
	"ef_dora",
	"em_alex",
	"em_santa",
	/* French (1) */
	"ff_siwis",
	/* Hindi (4) */
	"hf_alpha",
	"hf_beta",
	"hm_omega",
	"hm_psi",
	/* Italian (2) */
	"if_sara",
	"im_nicola",
	/* Japanese (5) */
	"jf_alpha",
	"jf_gongitsune",
	"jf_nezumi",
	"jf_tebukuro",
	"jm_kumo",
	/* Portuguese (3) */
	"pf_dora",
	"pm_alex",
	"pm_santa",
	/* Mandarin Chinese (8) */
	"zf_xiaobei",
	"zf_xiaoni",
	"zf_xiaoxiao",
	"zf_xiaoyi",
	"zm_yunjian",
	"zm_yunxi",
	"zm_yunxia",
	"zm_yunyang",
};

inline std::string_view kokoro_openai_voice_alias(std::string_view lower_voice)
{
	if (lower_voice == "alloy")
		return "af_heart";
	if (lower_voice == "echo")
		return "am_adam";
	if (lower_voice == "fable")
		return "bf_emma";
	if (lower_voice == "onyx")
		return "am_onyx";
	if (lower_voice == "nova")
		return "af_nova";
	if (lower_voice == "shimmer")
		return "af_bella";
	if (lower_voice == "ash")
		return "am_michael";
	if (lower_voice == "coral")
		return "af_sky";
	if (lower_voice == "sage")
		return "bm_george";
	if (lower_voice == "ballad")
		return "bf_isabella";
	if (lower_voice == "verse")
		return "am_fenrir";
	return {};
}

inline std::string kokoro_lang_for_voice(std::string_view lower_voice)
{
	if (lower_voice.empty())
		return "en-us";
	switch (lower_voice.front()) {
	case 'a':
		return "en-us";
	case 'b':
		return "en-gb";
	case 'e':
		return "es";
	case 'f':
		return "fr-fr";
	case 'h':
		return "hi";
	case 'i':
		return "it";
	case 'j':
		return "ja";
	case 'p':
		return "pt-br";
	case 'z':
		return "zh";
	default:
		return "en-us";
	}
}

/* Maximum distinct voices in a blend expression. */
constexpr size_t kMaxVoiceBlendTerms = 8u;

struct KokoroVoiceBlendTerm {
	std::string name;
	float weight = 1.0f;
};

struct KokoroIstftNetConfig {
	std::vector<uint32_t> upsample_rates = {10u, 6u};
	std::vector<uint32_t> upsample_kernel_sizes = {20u, 12u};
	uint32_t gen_istft_hop_size = 5u;
	uint32_t gen_istft_n_fft = 20u;
	std::vector<std::vector<uint32_t>> resblock_dilation_sizes = {
		{1u, 3u, 5u},
		{1u, 3u, 5u},
		{1u, 3u, 5u},
	};
	std::vector<uint32_t> resblock_kernel_sizes = {3u, 7u, 11u};
	uint32_t upsample_initial_channel = 512u;
};

struct KokoroPlbertConfig {
	uint32_t embedding_size = 128u;
	uint32_t hidden_size = 768u;
	uint32_t num_attention_heads = 12u;
	uint32_t intermediate_size = 2048u;
	uint32_t max_position_embeddings = 512u;
	uint32_t num_hidden_layers = 12u;
	uint32_t type_vocab_size = 2u;
};

struct KokoroConfig {
	KokoroIstftNetConfig istftnet;
	KokoroPlbertConfig plbert;

	uint32_t dim_in = 64u;
	uint32_t hidden_dim = 512u;
	uint32_t max_conv_dim = 512u;
	uint32_t max_dur = 50u;
	bool multispeaker = true;
	uint32_t n_layer = 3u;
	uint32_t n_mels = 80u;
	uint32_t n_token = 178u;
	uint32_t style_dim = 128u;
	uint32_t text_encoder_kernel_size = 5u;
	uint32_t output_sample_rate = kKokoroOutputSampleRate;
	float default_speed = 1.0f;

	std::unordered_map<std::string, int32_t> vocab;
	std::string model_dir;

	std::vector<std::string> supported_voices() const
	{
		std::vector<std::string> out;
		if (!model_dir.empty()) {
			const std::string vdir = model_dir + "/voices";
			DIR *d = ::opendir(vdir.c_str());
			if (d) {
				struct dirent *ent = nullptr;
				while ((ent = ::readdir(d)) != nullptr) {
					std::string fn(ent->d_name);
					if (fn.size() > 12u &&
					    fn.compare(fn.size() - 12u, 12u, ".safetensors") == 0) {
						out.push_back(fn.substr(0u, fn.size() - 12u));
					} else if (fn.size() > 3u &&
					           fn.compare(fn.size() - 3u, 3u, ".pt") == 0) {
						std::string stem = fn.substr(0u, fn.size() - 3u);
						if (std::find(out.begin(), out.end(), stem) ==
						    out.end())
							out.push_back(std::move(stem));
					}
				}
				::closedir(d);
				if (!out.empty()) {
					std::sort(out.begin(), out.end());
					return out;
				}
			}
		}
		out.reserve(kKokoroBuiltinVoices.size());
		for (const char *v : kKokoroBuiltinVoices)
			out.emplace_back(v);
		return out;
	}

	static bool is_safe_voice_name(std::string_view name)
	{
		if (name.empty())
			return false;
		for (char c : name) {
			if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' ||
			      c == '-'))
				return false;
		}
		return true;
	}

	static bool parse_voice_blend(std::string_view raw,
	                              std::vector<KokoroVoiceBlendTerm> &out_terms)
	{
		out_terms.clear();
		const std::string lc = tts_ascii_lower(tts_trim_sv(raw));
		if (lc.empty()) {
			out_terms.push_back({"af_heart", 1.0f});
			return true;
		}
		size_t pos = 0u;
		while (pos <= lc.size()) {
			size_t comma = lc.find(',', pos);
			std::string_view part =
				(comma == std::string::npos)
					? std::string_view(lc).substr(pos)
					: std::string_view(lc).substr(pos, comma - pos);
			part = tts_trim_sv(part);
			if (part.empty())
				return false;
			std::string_view name_sv = part;
			float weight = 1.0f;
			const size_t colon = part.find(':');
			if (colon != std::string_view::npos) {
				name_sv = tts_trim_sv(part.substr(0u, colon));
				std::string w_str(tts_trim_sv(part.substr(colon + 1u)));
				if (w_str.empty())
					return false;
				char *endp = nullptr;
				weight = std::strtof(w_str.c_str(), &endp);
				if (!endp || *endp != '\0' || !std::isfinite(weight) ||
				    weight <= 0.0f)
					return false;
			}
			const std::string_view alias = kokoro_openai_voice_alias(name_sv);
			const std::string resolved_name =
				alias.empty() ? std::string(name_sv) : std::string(alias);
			if (!is_safe_voice_name(resolved_name))
				return false;
			bool dup = false;
			for (auto &t : out_terms) {
				if (t.name == resolved_name) {
					t.weight += weight;
					dup = true;
					break;
				}
			}
			if (!dup) {
				if (out_terms.size() >= kMaxVoiceBlendTerms)
					return false;
				out_terms.push_back({resolved_name, weight});
			}
			if (comma == std::string::npos)
				break;
			pos = comma + 1u;
		}
		if (out_terms.empty())
			return false;
		float wsum = 0.0f;
		for (const auto &t : out_terms)
			wsum += t.weight;
		if (!(wsum > 0.0f))
			return false;
		for (auto &t : out_terms)
			t.weight /= wsum;
		return true;
	}

	/*
	 * Upstream istftnet.Decoder widths (single source of truth for every backend):
	 * `encode` is (hidden_dim + 2) -> decoder_mid_dim(); `decode[0..2]` are
	 * decoder_block_in_dim() -> decoder_mid_dim(); `decode[3]` is
	 * decoder_block_in_dim() -> decoder_final_dim() with 2x upsampling.
	 * The decoder width is 2 * hidden_dim (1024 on Kokoro-82M); `max_conv_dim` (512) is
	 * the text/predictor width and does not size the decoder.
	 */
	uint32_t decoder_mid_dim() const
	{
		return 2u * hidden_dim;
	}
	uint32_t decoder_encode_in_dim() const
	{
		return hidden_dim + 2u;
	}
	uint32_t decoder_block_in_dim() const
	{
		return decoder_mid_dim() + dim_in + 2u;
	}
	uint32_t decoder_final_dim() const
	{
		return istftnet.upsample_initial_channel;
	}
	uint32_t decoder_block_out_dim(uint32_t i) const
	{
		return i >= 3u ? decoder_final_dim() : decoder_mid_dim();
	}

	bool valid() const
	{
		if (hidden_dim == 0u || (hidden_dim % 2u) != 0u || hidden_dim > 8192u)
			return false;
		if (style_dim == 0u || style_dim > 4096u || max_conv_dim == 0u)
			return false;
		if (n_token < 2u || n_token > 8192u || n_layer == 0u || n_layer > 32u)
			return false;
		if (max_dur == 0u || max_dur > 512u || text_encoder_kernel_size == 0u ||
		    (text_encoder_kernel_size % 2u) == 0u)
			return false;
		if (output_sample_rate == 0u)
			return false;
		if (plbert.embedding_size == 0u || plbert.hidden_size == 0u ||
		    plbert.num_attention_heads == 0u ||
		    (plbert.hidden_size % plbert.num_attention_heads) != 0u ||
		    plbert.intermediate_size == 0u || plbert.max_position_embeddings < 4u ||
		    plbert.num_hidden_layers == 0u)
			return false;
		if (istftnet.upsample_rates.empty() ||
		    istftnet.upsample_rates.size() != istftnet.upsample_kernel_sizes.size())
			return false;
		for (uint32_t r : istftnet.upsample_rates) {
			if (r == 0u || r > 64u)
				return false;
		}
		for (uint32_t k : istftnet.upsample_kernel_sizes) {
			if (k == 0u || (k % 2u) != 0u)
				return false;
		}
		if (istftnet.gen_istft_n_fft < 4u || (istftnet.gen_istft_n_fft % 2u) != 0u ||
		    istftnet.gen_istft_hop_size == 0u)
			return false;
		if (istftnet.resblock_kernel_sizes.empty() ||
		    istftnet.resblock_kernel_sizes.size() !=
		            istftnet.resblock_dilation_sizes.size())
			return false;
		if (istftnet.upsample_initial_channel == 0u ||
		    (istftnet.upsample_initial_channel % (1u << istftnet.upsample_rates.size())) !=
		            0u)
			return false;
		if (vocab.empty())
			return false;
		for (const auto &kv : vocab) {
			if (kv.second <= 0 || static_cast<uint32_t>(kv.second) >= n_token)
				return false;
		}
		return true;
	}
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_KOKORO_CONFIG_H */
