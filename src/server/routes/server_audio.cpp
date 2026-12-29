/*
 * Cinder: engine/server_audio.cpp
 *
 * Pure wire-translation module for /v1/audio/transcriptions, /v1/audio/translations,
 * /v1/audio/speech, and /v1/audio/voices*.
 */
#include "server/routes/server_audio.h"
#include "core/audio_config.h"
#include "base/http_multipart.h"
#include "base/json.h"
#include "server/media_ingest.h"
#include "core/tts_config.h"
#include "modalities/stt/whisper/whisper_model.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>

namespace cinder
{

namespace
{

std::string lower_ascii(std::string_view s)
{
	std::string out(s);
	for (char &c : out)
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	return out;
}

std::string trim_ws(std::string_view s)
{
	size_t a = 0u;
	while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n'))
		a++;
	size_t b = s.size();
	while (b > a &&
	       (s[b - 1u] == ' ' || s[b - 1u] == '\t' || s[b - 1u] == '\r' || s[b - 1u] == '\n'))
		b--;
	return std::string(s.substr(a, b - a));
}

bool parse_bool_field(std::string_view raw, bool &out)
{
	const std::string lc = tts_ascii_lower(tts_trim_sv(raw));
	if (lc == "1" || lc == "true" || lc == "yes") {
		out = true;
		return true;
	}
	if (lc == "0" || lc == "false" || lc == "no" || lc.empty()) {
		out = false;
		return true;
	}
	return false;
}

} /* namespace */

int parse_audio_transcription_request(const std::string &body,
                                      const std::unordered_map<std::string, std::string> &headers,
                                      bool translate, uint64_t max_audio_bytes,
                                      bool is_whisper_arch, AudioTranscriptionRequest &out,
                                      std::string &err)
{
	out = AudioTranscriptionRequest{};
	auto ct_it = headers.find("content-type");
	if (ct_it == headers.end()) {
		err = "missing Content-Type: multipart/form-data header";
		return -EINVAL;
	}
	std::string boundary;
	std::string perr;
	if (parse_multipart_content_type(ct_it->second, boundary, &perr) != 0) {
		err = perr.empty() ? "invalid multipart Content-Type" : perr;
		return -EINVAL;
	}
	std::vector<MultipartPart> parts;
	if (parse_multipart_form_data(body, boundary, parts, &perr) != 0) {
		err = perr.empty() ? "invalid multipart/form-data body" : perr;
		return -EINVAL;
	}

	const MultipartPart *file_part = nullptr;
	std::string language;

	for (const MultipartPart &p : parts) {
		if (p.name == "file") {
			file_part = &p;
		} else if (p.name == "language") {
			language.assign(p.data.data(), p.data.size());
		} else if (p.name == "prompt") {
			out.prompt.assign(p.data.data(), p.data.size());
		} else if (p.name == "response_format") {
			out.response_format.assign(p.data.data(), p.data.size());
		} else if (p.name == "temperature") {
			const std::string ts(p.data.data(), p.data.size());
			char *endp = nullptr;
			errno = 0;
			const float v = std::strtof(ts.c_str(), &endp);
			if (ts.empty() || errno != 0 || !endp || *endp != '\0' ||
			    !std::isfinite(v) || v < 0.0f || v > 1.0f) {
				err = "temperature must be a finite number in [0.0, 1.0]";
				return -EINVAL;
			}
			out.temperature = v;
		} else if (p.name == "stream") {
			const std::string sv = lower_ascii(trim_ws(p.data));
			if (sv == "true" || sv == "1") {
				out.stream = true;
			} else if (sv == "false" || sv == "0" || sv.empty()) {
				out.stream = false;
			} else {
				err = "stream must be 'true' or 'false'";
				return -EINVAL;
			}
		} else if (p.name == "timestamp_granularities[]" ||
		           p.name == "timestamp_granularities") {
			const std::string g = lower_ascii(trim_ws(p.data));
			if (g == "word") {
				err = "timestamp_granularities[]=word is not supported (only "
				      "'segment' is supported)";
				return -EINVAL;
			}
			if (g != "segment") {
				err = "unsupported timestamp granularity '" + g +
				      "' (only 'segment' is supported)";
				return -EINVAL;
			}
		}
	}

	if (!file_part || file_part->data.empty()) {
		err = "missing non-empty 'file' part in multipart/form-data";
		return -EINVAL;
	}
	if (file_part->data.size() > max_audio_bytes) {
		err = "audio file exceeds max_audio_bytes (" + std::to_string(max_audio_bytes) +
		      " bytes)";
		return -EFBIG;
	}
	if (out.response_format != "json" && out.response_format != "text" &&
	    out.response_format != "srt" && out.response_format != "vtt" &&
	    out.response_format != "verbose_json") {
		err = "unsupported response_format '" + out.response_format +
		      "' (expected json, text, srt, vtt, or verbose_json)";
		return -EINVAL;
	}
	if (out.stream && (out.response_format == "srt" || out.response_format == "vtt" ||
	                   out.response_format == "verbose_json")) {
		err = "stream=true is not supported with response_format='" + out.response_format +
		      "' (streaming only supports 'json' or 'text')";
		return -EINVAL;
	}

	if (!translate && !language.empty()) {
		std::string norm_lang = whisper_normalize_language(language);
		if (norm_lang.empty()) {
			if (is_whisper_arch) {
				err = "unsupported Whisper language '" + language + "'";
				return -EINVAL;
			}
			norm_lang = language;
		}
		out.language = std::move(norm_lang);
	}

	out.raw_audio_bytes = file_part->data;
	out.filename = file_part->filename;
	return 0;
}

std::string format_audio_transcription_delta_sse(std::string_view delta)
{
	JsonValue ev = JsonValue::make_object();
	ev["type"] = "transcript.text.delta";
	ev["delta"] = std::string(delta);
	return "event: transcript.text.delta\ndata: " + json_stringify(ev) + "\n\n";
}

std::string format_audio_transcription_done_sse(std::string_view text)
{
	JsonValue done = JsonValue::make_object();
	done["type"] = "transcript.text.done";
	done["text"] = std::string(text);
	return "event: transcript.text.done\ndata: " + json_stringify(done) + "\n\n";
}

AudioTranscriptionFormatted format_audio_transcription_response(const SttResult &res,
                                                                std::string_view response_format)
{
	if (response_format == "json")
		return {"application/json", whisper_format_json(res)};
	if (response_format == "verbose_json")
		return {"application/json", whisper_format_verbose_json(res)};
	if (response_format == "srt")
		return {"text/plain; charset=utf-8", whisper_format_srt(res)};
	if (response_format == "vtt")
		return {"text/vtt; charset=utf-8", whisper_format_vtt(res)};
	return {"text/plain; charset=utf-8", whisper_format_text(res)};
}

int parse_audio_speech_request(const std::string &body,
                               const std::unordered_map<std::string, std::string> &headers,
                               uint32_t max_tts_chars, bool requires_explicit_voice,
                               AudioSpeechRequest &out, std::string &err)
{
	out = AudioSpeechRequest{};
	std::string fmt_str = "wav";

	auto ct_it = headers.find("content-type");
	std::string boundary;
	const bool is_multipart =
		(ct_it != headers.end() &&
	         parse_multipart_content_type(ct_it->second, boundary, nullptr) == 0);

	if (is_multipart) {
		std::vector<MultipartPart> parts;
		std::string merr;
		if (parse_multipart_form_data(body, boundary, parts, &merr) != 0) {
			err = merr.empty() ? "invalid multipart/form-data body" : merr;
			return -EINVAL;
		}
		for (const MultipartPart &p : parts) {
			if (p.name == "input") {
				out.input = p.data;
			} else if (p.name == "voice") {
				out.voice = p.data;
				out.voice_explicit = true;
			} else if (p.name == "instructions") {
				out.instructions = p.data;
			} else if (p.name == "language") {
				out.language = p.data;
			} else if (p.name == "response_format") {
				fmt_str = p.data;
			} else if (p.name == "speed") {
				const std::string sp_str(p.data);
				char *endp = nullptr;
				errno = 0;
				const double sd = std::strtod(sp_str.c_str(), &endp);
				if (errno != 0 || !endp || *endp != '\0' || !std::isfinite(sd) ||
				    sd < 0.25 || sd > 4.0) {
					err = "'speed' must be in [0.25, 4.0]";
					return -EINVAL;
				}
				out.speed = static_cast<float>(sd);
			} else if (p.name == "stream") {
				if (!parse_bool_field(p.data, out.stream)) {
					err = "'stream' must be a boolean";
					return -EINVAL;
				}
			} else if (p.name == "stream_format") {
				if (p.data == "audio") {
					out.stream = true;
				} else {
					err = "unsupported stream_format '" + std::string(p.data) +
					      "' (supported: 'audio')";
					return -EINVAL;
				}
			} else if (p.name == "seed") {
				const std::string sd_str(p.data);
				char *endp = nullptr;
				errno = 0;
				const unsigned long long sv =
					std::strtoull(sd_str.c_str(), &endp, 10);
				if (errno != 0 || !endp || *endp != '\0' || sd_str.empty() ||
				    sd_str[0] == '-') {
					err = "'seed' must be a non-negative integer";
					return -EINVAL;
				}
				out.seed = static_cast<uint64_t>(sv);
				out.has_seed = true;
			} else if (p.name == "ref_text") {
				out.ref_text = p.data;
			} else if (p.name == "x_vector_only") {
				if (!parse_bool_field(p.data, out.x_vector_only)) {
					err = "'x_vector_only' must be a boolean";
					return -EINVAL;
				}
			} else if (p.name == "ref_audio" || p.name == "file") {
				if (p.data.size() > kDefaultMaxRefAudioBytes) {
					err = "'ref_audio' exceeds 16 MiB limit";
					return -EFBIG;
				}
				out.ref_bytes.assign(
					reinterpret_cast<const uint8_t *>(p.data.data()),
					reinterpret_cast<const uint8_t *>(p.data.data()) +
						p.data.size());
				if (!p.filename.empty())
					out.ref_filename = p.filename;
			}
		}
	} else {
		JsonValue j;
		std::string perr;
		if (json_parse(body, j, &perr) != 0 || !j.is_object()) {
			err = perr.empty() ? "invalid JSON body" : perr;
			return -EINVAL;
		}
		const JsonValue *input_v = j.find("input");
		if (!input_v || !input_v->is_string() || input_v->as_string().empty()) {
			err = "'input' must be a non-empty string";
			return -EINVAL;
		}
		out.input = input_v->as_string();

		if (const JsonValue *vv = j.find("voice"); vv && !vv->is_null()) {
			if (!vv->is_string()) {
				err = "'voice' must be a string";
				return -EINVAL;
			}
			out.voice = vv->as_string();
			out.voice_explicit = true;
		}
		if (const JsonValue *iv = j.find("instructions"); iv && !iv->is_null()) {
			if (!iv->is_string()) {
				err = "'instructions' must be a string";
				return -EINVAL;
			}
			out.instructions = iv->as_string();
		}
		if (const JsonValue *lv = j.find("language"); lv && !lv->is_null()) {
			if (!lv->is_string()) {
				err = "'language' must be a string";
				return -EINVAL;
			}
			out.language = lv->as_string();
		}
		if (const JsonValue *fv = j.find("response_format"); fv && !fv->is_null()) {
			if (!fv->is_string()) {
				err = "'response_format' must be a string";
				return -EINVAL;
			}
			fmt_str = fv->as_string();
		}
		if (const JsonValue *sv = j.find("speed"); sv && !sv->is_null()) {
			if (!sv->is_number()) {
				err = "'speed' must be a number in [0.25, 4.0]";
				return -EINVAL;
			}
			const double sd = sv->as_double();
			if (!std::isfinite(sd) || sd < 0.25 || sd > 4.0) {
				err = "'speed' must be in [0.25, 4.0]";
				return -EINVAL;
			}
			out.speed = static_cast<float>(sd);
		}
		if (const JsonValue *stv = j.find("stream"); stv && !stv->is_null()) {
			if (!stv->is_bool()) {
				err = "'stream' must be a boolean";
				return -EINVAL;
			}
			out.stream = stv->as_bool();
		}
		if (const JsonValue *sfv = j.find("stream_format"); sfv && !sfv->is_null()) {
			if (!sfv->is_string()) {
				err = "'stream_format' must be 'audio'";
				return -EINVAL;
			}
			const std::string &sf = sfv->as_string();
			if (sf == "audio") {
				out.stream = true;
			} else {
				err = "unsupported stream_format '" + sf + "' (supported: 'audio')";
				return -EINVAL;
			}
		}
		if (const JsonValue *sdv = j.find("seed"); sdv && !sdv->is_null()) {
			if (!sdv->is_int() || sdv->as_int() < 0) {
				err = "'seed' must be a non-negative integer";
				return -EINVAL;
			}
			out.seed = static_cast<uint64_t>(sdv->as_int());
			out.has_seed = true;
		}
		if (const JsonValue *rtv = j.find("ref_text"); rtv && !rtv->is_null()) {
			if (!rtv->is_string()) {
				err = "'ref_text' must be a string";
				return -EINVAL;
			}
			out.ref_text = rtv->as_string();
		}
		if (const JsonValue *xv = j.find("x_vector_only"); xv && !xv->is_null()) {
			if (!xv->is_bool()) {
				err = "'x_vector_only' must be a boolean";
				return -EINVAL;
			}
			out.x_vector_only = xv->as_bool();
		}
		if (const JsonValue *rv = j.find("ref_audio"); rv && !rv->is_null()) {
			if (!rv->is_string()) {
				err = "'ref_audio' must be a base64 string or data URI";
				return -EINVAL;
			}
			if (const int brc = decode_ref_audio_b64_or_data_uri(
				    rv->as_string(), out.ref_bytes, out.ref_filename, &err);
			    brc != 0) {
				return brc == -EFBIG ? -EFBIG : -EINVAL;
			}
		}
	}

	if (out.input.empty()) {
		err = "'input' must be a non-empty string";
		return -EINVAL;
	}
	if (out.input.size() > max_tts_chars) {
		err = "'input' length (" + std::to_string(out.input.size()) +
		      ") exceeds max_tts_chars (" + std::to_string(max_tts_chars) + ")";
		return -EINVAL;
	}
	if (!parse_tts_audio_format(fmt_str, out.format)) {
		err = "unsupported response_format '" + fmt_str +
		      "' (supported: wav, pcm, flac, aac)";
		return -EINVAL;
	}
	if (out.stream && out.format != TtsAudioFormat::Pcm && out.format != TtsAudioFormat::Wav) {
		err = "streaming audio is only supported for response_format 'pcm' or 'wav' (got "
		      "'" +
		      fmt_str + "')";
		return -EINVAL;
	}
	if (!out.voice_explicit && !requires_explicit_voice)
		out.voice = "alloy";
	return 0;
}

int parse_audio_voice_create_request(const std::string &body,
                                     const std::unordered_map<std::string, std::string> &headers,
                                     AudioVoiceCreateRequest &out, std::string &err)
{
	out = AudioVoiceCreateRequest{};
	std::string raw_name;

	auto ct_it = headers.find("content-type");
	std::string boundary;
	const bool is_multipart =
		(ct_it != headers.end() &&
	         parse_multipart_content_type(ct_it->second, boundary, nullptr) == 0);
	if (is_multipart) {
		std::vector<MultipartPart> parts;
		std::string merr;
		if (parse_multipart_form_data(body, boundary, parts, &merr) != 0) {
			err = merr.empty() ? "invalid multipart/form-data body" : merr;
			return -EINVAL;
		}
		for (const MultipartPart &p : parts) {
			if (p.name == "name") {
				raw_name = p.data;
			} else if (p.name == "ref_text") {
				out.ref_text = p.data;
			} else if (p.name == "x_vector_only") {
				if (!parse_bool_field(p.data, out.x_vector_only)) {
					err = "'x_vector_only' must be a boolean";
					return -EINVAL;
				}
			} else if (p.name == "ref_audio" || p.name == "file") {
				if (p.data.size() > kDefaultMaxRefAudioBytes) {
					err = "'ref_audio' exceeds 16 MiB limit";
					return -EFBIG;
				}
				out.ref_bytes.assign(
					reinterpret_cast<const uint8_t *>(p.data.data()),
					reinterpret_cast<const uint8_t *>(p.data.data()) +
						p.data.size());
				if (!p.filename.empty())
					out.ref_filename = p.filename;
			}
		}
	} else {
		JsonValue j;
		std::string perr;
		if (json_parse(body, j, &perr) != 0 || !j.is_object()) {
			err = perr.empty() ? "invalid JSON body" : perr;
			return -EINVAL;
		}
		if (const JsonValue *nv = j.find("name"); nv && nv->is_string())
			raw_name = nv->as_string();
		if (const JsonValue *rtv = j.find("ref_text"); rtv && !rtv->is_null()) {
			if (!rtv->is_string()) {
				err = "'ref_text' must be a string";
				return -EINVAL;
			}
			out.ref_text = rtv->as_string();
		}
		if (const JsonValue *xv = j.find("x_vector_only"); xv && !xv->is_null()) {
			if (!xv->is_bool()) {
				err = "'x_vector_only' must be a boolean";
				return -EINVAL;
			}
			out.x_vector_only = xv->as_bool();
		}
		if (const JsonValue *rv = j.find("ref_audio"); rv && rv->is_string()) {
			if (const int brc = decode_ref_audio_b64_or_data_uri(
				    rv->as_string(), out.ref_bytes, out.ref_filename, &err);
			    brc != 0) {
				return brc == -EFBIG ? -EFBIG : -EINVAL;
			}
		}
	}

	out.name = tts_ascii_lower(tts_trim_sv(raw_name));
	if (!tts_valid_voice_profile_name(out.name)) {
		err = "'name' must be 1..64 ASCII characters in [a-zA-Z0-9_-]";
		return -EINVAL;
	}
	if (out.ref_bytes.empty()) {
		err = "'ref_audio' is required";
		return -EINVAL;
	}
	return 0;
}

std::string format_audio_voices_list_response(
	const std::string &model, const std::string &arch_name, const std::string &mode_name,
	const std::string &backend_name, bool voice_cloning,
	std::vector<std::string> builtin_voices,
	const std::vector<std::shared_ptr<const TtsVoiceProfile>> &cloned_voices)
{
	std::sort(builtin_voices.begin(), builtin_voices.end());
	JsonValue resp = JsonValue::make_object();
	resp["object"] = "list";
	resp["model"] = model;
	resp["architecture"] = arch_name;
	resp["mode"] = mode_name;
	resp["backend"] = backend_name;
	resp["voice_cloning"] = voice_cloning;
	JsonValue varr = JsonValue::make_array();
	JsonValue data = JsonValue::make_array();
	for (const std::string &v : builtin_voices) {
		varr.push_back(v);
		JsonValue item = JsonValue::make_object();
		item["id"] = v;
		item["name"] = v;
		item["object"] = "voice";
		item["type"] = "builtin";
		data.push_back(std::move(item));
	}
	for (const auto &prof : cloned_voices) {
		varr.push_back(prof->name);
		JsonValue item = JsonValue::make_object();
		item["id"] = prof->name;
		item["name"] = prof->name;
		item["object"] = "voice";
		item["type"] = "cloned";
		item["x_vector_only"] = prof->x_vector_only;
		item["ref_duration_sec"] = prof->ref_duration_sec;
		if (!prof->ref_text.empty())
			item["ref_text"] = prof->ref_text;
		data.push_back(std::move(item));
	}
	resp["voices"] = std::move(varr);
	resp["data"] = std::move(data);
	return json_stringify(resp);
}

std::string format_audio_voice_created_response(const std::string &name, bool x_vector_only,
                                                double ref_duration_sec,
                                                const std::string &ref_text)
{
	JsonValue resp = JsonValue::make_object();
	resp["name"] = name;
	resp["type"] = "cloned";
	resp["x_vector_only"] = x_vector_only || tts_trim_sv(ref_text).empty();
	resp["ref_duration_sec"] = ref_duration_sec;
	if (!ref_text.empty())
		resp["ref_text"] = ref_text;
	return json_stringify(resp);
}

std::string format_audio_voice_deleted_response(const std::string &name)
{
	JsonValue resp = JsonValue::make_object();
	resp["deleted"] = true;
	resp["name"] = name;
	return json_stringify(resp);
}

std::string format_supported_voices_suffix(std::vector<std::string> voices)
{
	if (voices.empty())
		return {};
	std::sort(voices.begin(), voices.end());
	std::string out = "; supported voices: ";
	for (size_t i = 0u; i < voices.size(); ++i) {
		if (i > 0u)
			out += ", ";
		out += voices[i];
	}
	return out;
}

} /* namespace cinder */
