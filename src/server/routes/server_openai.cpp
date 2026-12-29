/*
 * Cinder: engine/server_openai.cpp
 *
 * Pure wire-translation module for OpenAI-compatible HTTP endpoints and
 * centralized engine return-code to HTTP error mapping.
 */
#include "server/routes/server_openai.h"
#include "text/encoder_tokenizer.h"
#include "text/thinking_budget.h"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace cinder
{

namespace
{

std::string extract_message_text(const JsonValue &content_val)
{
	if (content_val.is_string())
		return content_val.as_string();
	if (content_val.is_array()) {
		std::string out;
		for (const JsonValue &part : content_val.as_array()) {
			if (!part.is_object())
				continue;
			const JsonValue *t = part.find("text");
			if (t && t->is_string()) {
				if (!out.empty())
					out.push_back('\n');
				out.append(t->as_string());
			}
		}
		return out;
	}
	return {};
}

int parse_response_format(const JsonValue *rf, OpenAiResponseFormat &out, std::string &err)
{
	out = OpenAiResponseFormat{};
	if (!rf || rf->is_null())
		return 0;
	const JsonValue *type = rf->is_object() ? rf->find("type") : nullptr;
	if (!type || !type->is_string()) {
		err = "'response_format' must be an object with a string 'type'";
		return -EINVAL;
	}
	const std::string &t = type->as_string();
	if (t == "text")
		return 0;
	if (t == "json_object") {
		out.kind = OpenAiResponseFormat::Kind::JsonObject;
		return 0;
	}
	if (t == "json_schema") {
		const JsonValue *js = rf->find("json_schema");
		if (!js || !js->is_object()) {
			err = "response_format.json_schema must be an object";
			return -EINVAL;
		}
		const JsonValue *schema = js->find("schema");
		if (!schema || !(schema->is_object() || schema->is_bool())) {
			err = "response_format.json_schema.schema must be a JSON schema object";
			return -EINVAL;
		}
		out.kind = OpenAiResponseFormat::Kind::JsonSchema;
		out.schema = *schema;
		return 0;
	}
	err = "unsupported response_format type '" + t +
	      "' (expected text, json_object or json_schema)";
	return -EINVAL;
}

void parse_common_sampling(const JsonValue &j, OpenAiSamplingControls &out,
                           uint32_t default_max_tokens)
{
	constexpr int64_t kMaxInt32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
	out.max_tokens = default_max_tokens;
	if (const JsonValue *mt = j.find("max_completion_tokens"); mt && mt->is_number()) {
		int64_t v = std::clamp<int64_t>(mt->as_int(default_max_tokens), 0, kMaxInt32);
		out.max_tokens = static_cast<uint32_t>(v);
	} else if (const JsonValue *mt2 = j.find("max_tokens"); mt2 && mt2->is_number()) {
		int64_t v = std::clamp<int64_t>(mt2->as_int(default_max_tokens), 0, kMaxInt32);
		out.max_tokens = static_cast<uint32_t>(v);
	}

	if (const JsonValue *t = j.find("temperature"); t && t->is_number()) {
		double tv = t->as_double(0.0);
		if (std::isfinite(tv))
			out.temperature = static_cast<float>(std::clamp(tv, 0.0, 100.0));
	}
	if (const JsonValue *tp = j.find("top_p"); tp && tp->is_number()) {
		double pv = tp->as_double(0.95);
		if (std::isfinite(pv))
			out.top_p = static_cast<float>(std::clamp(pv, 0.01, 1.0));
	}
	if (const JsonValue *tk = j.find("top_k"); tk && tk->is_number()) {
		int64_t kv = std::clamp<int64_t>(tk->as_int(40), 0, kMaxInt32);
		out.top_k = static_cast<int32_t>(kv);
	}
	if (const JsonValue *sd = j.find("seed"); sd && sd->is_number()) {
		out.seed = static_cast<uint64_t>(sd->as_int(42));
		out.has_seed = true;
	}
	if (const JsonValue *st = j.find("stop")) {
		if (st->is_string() && !st->as_string().empty()) {
			out.stop_strings.push_back(st->as_string());
		} else if (st->is_array()) {
			for (const JsonValue &el : st->as_array()) {
				if (el.is_string() && !el.as_string().empty()) {
					out.stop_strings.push_back(el.as_string());
					if (out.stop_strings.size() >= 8u)
						break;
				}
			}
		}
	}
}

int parse_sampling_controls(const JsonValue &j, uint32_t vocab_size, bool legacy_logprobs,
                            OpenAiSamplingControls &out, std::string &err)
{
	auto penalty = [&](const char *key, float &dst) -> int {
		const JsonValue *v = j.find(key);
		if (!v || v->is_null())
			return 0;
		if (!v->is_number()) {
			err = std::string("'") + key + "' must be a number between -2 and 2";
			return -EINVAL;
		}
		const double d = v->as_double();
		if (!std::isfinite(d) || std::fabs(d) > kOpenAiMaxSamplingPenalty) {
			err = std::string("'") + key + "' must be a number between -2 and 2";
			return -EINVAL;
		}
		dst = static_cast<float>(d);
		return 0;
	};
	if (penalty("frequency_penalty", out.frequency_penalty) != 0 ||
	    penalty("presence_penalty", out.presence_penalty) != 0)
		return -EINVAL;

	if (const JsonValue *lb = j.find("logit_bias"); lb && !lb->is_null()) {
		if (!lb->is_object()) {
			err = "'logit_bias' must be an object mapping token ids to bias values";
			return -EINVAL;
		}
		if (lb->as_object().size() > kOpenAiMaxLogitBiasEntries) {
			err = "'logit_bias' accepts at most " +
			      std::to_string(kOpenAiMaxLogitBiasEntries) + " entries (got " +
			      std::to_string(lb->as_object().size()) + ")";
			return -EINVAL;
		}
		for (const auto &[key, val] : lb->as_object()) {
			int64_t id = 0;
			bool ok = !key.empty() && key.size() <= 10u;
			for (char c : key) {
				if (c < '0' || c > '9') {
					ok = false;
					break;
				}
				id = id * 10 + (c - '0');
			}
			if (!ok || std::to_string(id) != key) {
				err = "'logit_bias' key '" + key.substr(0u, 32u) +
				      "' is not a token id (a plain non-negative integer)";
				return -EINVAL;
			}
			if (id > static_cast<int64_t>(INT32_MAX) ||
			    id >= static_cast<int64_t>(vocab_size)) {
				err = "'logit_bias' token id " + key +
				      " is outside the vocabulary [0, " +
				      std::to_string(vocab_size) + ")";
				return -EINVAL;
			}
			if (!val.is_number()) {
				err = "'logit_bias' value for token " + key +
				      " must be a number between -100 and 100";
				return -EINVAL;
			}
			const double bd = val.as_double();
			if (!std::isfinite(bd) || std::fabs(bd) > kOpenAiMaxLogitBias) {
				err = "'logit_bias' value for token " + std::to_string(id) +
				      " must be a number between -100 and 100";
				return -EINVAL;
			}
			out.logit_bias.emplace_back(static_cast<int32_t>(id),
			                            static_cast<float>(bd));
		}
	}

	bool include_logprobs = false;
	uint32_t top_logprobs = 0u;
	if (legacy_logprobs) {
		if (const JsonValue *lp = j.find("logprobs"); lp && !lp->is_null()) {
			int64_t n = 0;
			if (lp->is_bool() || !openai_json_integer(*lp, n) || n < 0 ||
			    n > static_cast<int64_t>(kOpenAiMaxTopLogprobs)) {
				err = "'logprobs' must be an integer between 0 and " +
				      std::to_string(kOpenAiMaxTopLogprobs);
				return -EINVAL;
			}
			include_logprobs = true;
			top_logprobs = static_cast<uint32_t>(n);
		}
	} else {
		if (const JsonValue *lp = j.find("logprobs"); lp && !lp->is_null()) {
			if (!lp->is_bool()) {
				err = "'logprobs' must be a boolean";
				return -EINVAL;
			}
			include_logprobs = lp->as_bool(false);
		}
		if (const JsonValue *tl = j.find("top_logprobs"); tl && !tl->is_null()) {
			int64_t n = 0;
			if (!openai_json_integer(*tl, n) || n < 0 ||
			    n > static_cast<int64_t>(kOpenAiMaxTopLogprobs)) {
				err = "'top_logprobs' must be an integer between 0 and " +
				      std::to_string(kOpenAiMaxTopLogprobs);
				return -EINVAL;
			}
			if (!include_logprobs) {
				err = "'top_logprobs' requires 'logprobs' to be true";
				return -EINVAL;
			}
			top_logprobs = static_cast<uint32_t>(n);
		}
	}
	if (top_logprobs > kOpenAiMaxTopLogprobs) {
		err = "'top_logprobs' must be an integer between 0 and " +
		      std::to_string(kOpenAiMaxTopLogprobs);
		return -EINVAL;
	}
	if (top_logprobs > 0u && !include_logprobs) {
		err = "'top_logprobs' requires 'logprobs' to be true";
		return -EINVAL;
	}

	out.include_logprobs = include_logprobs;
	out.top_logprobs = top_logprobs;
	return 0;
}

int parse_chat_thinking_controls(const JsonValue &j, OpenAiThinkingControls &out, std::string &err)
{
	if (const JsonValue *e = j.find("reasoning_effort"); e && !e->is_null()) {
		if (!e->is_string()) {
			err = "'reasoning_effort' must be a string";
			return -EINVAL;
		}
		out.effort = e->as_string();
		if (!resolve_reasoning_effort(out.effort).valid) {
			err = "'reasoning_effort' must be one of none, minimal, low, medium, high";
			return -EINVAL;
		}
	}
	if (const JsonValue *b = j.find("thinking_token_budget"); b && !b->is_null()) {
		int64_t v = 0;
		if (!openai_json_integer(*b, v) || v < -1) {
			err = "'thinking_token_budget' must be an integer >= -1 (-1 uses the "
			      "server default)";
			return -EINVAL;
		}
		out.budget_tokens = static_cast<int32_t>(
			std::min<int64_t>(v, std::numeric_limits<int32_t>::max()));
	}
	return 0;
}

int parse_return_progress(const JsonValue &j, bool &out, std::string &err)
{
	out = false;
	if (const JsonValue *v = j.find("return_progress"); v && !v->is_null()) {
		if (!v->is_bool()) {
			err = "'return_progress' must be a boolean";
			return -EINVAL;
		}
		out = v->as_bool(false);
	}
	return 0;
}

int parse_ws6a_request_extras(const JsonValue &j, uint32_t max_slots, bool allow_prediction,
                              OpenAiRequestExtras &out, std::string &err)
{
	out = OpenAiRequestExtras{};
	if (const JsonValue *nv = j.find("n"); nv && !nv->is_null()) {
		if (!nv->is_int()) {
			err = "'n' must be an integer between 1 and 16";
			return -EINVAL;
		}
		const int64_t nval = nv->as_int(0);
		if (nval < 1 || nval > 16) {
			err = "'n' must be between 1 and 16";
			return -EINVAL;
		}
		out.n = static_cast<uint32_t>(nval);
	}
	if (const JsonValue *pck = j.find("prompt_cache_key"); pck && !pck->is_null()) {
		if (!pck->is_string()) {
			err = "'prompt_cache_key' must be a string";
			return -EINVAL;
		}
		if (pck->as_string().size() > 256u) {
			err = "'prompt_cache_key' exceeds 256 byte limit";
			return -EINVAL;
		}
		out.prompt_cache_key = pck->as_string();
	}
	if (const JsonValue *sv = j.find("id_slot"); sv && !sv->is_null()) {
		if (!sv->is_int()) {
			err = "'id_slot' must be an integer (-1 or 0.." +
			      std::to_string(max_slots > 0u ? max_slots - 1u : 0u) + ")";
			return -EINVAL;
		}
		const int64_t sid = sv->as_int(-1);
		if (sid < -1 || (sid >= 0 && static_cast<uint64_t>(sid) >= max_slots)) {
			err = "'id_slot' out of range (expected -1 or 0.." +
			      std::to_string(max_slots > 0u ? max_slots - 1u : 0u) + ")";
			return -EINVAL;
		}
		out.id_slot = static_cast<int32_t>(sid);
	}
	if (const JsonValue *gv = j.find("grammar"); gv && !gv->is_null()) {
		if (!gv->is_string() || gv->as_string().empty()) {
			err = "'grammar' must be a non-empty GBNF string";
			return -EINVAL;
		}
		out.grammar = gv->as_string();
	}
	if (allow_prediction) {
		if (const JsonValue *pv = j.find("prediction"); pv && !pv->is_null()) {
			if (!pv->is_object()) {
				err = "'prediction' must be an object";
				return -EINVAL;
			}
			const JsonValue *tv = pv->find("type");
			if (!tv || !tv->is_string() || tv->as_string() != "content") {
				err = "'prediction.type' must be \"content\"";
				return -EINVAL;
			}
			const JsonValue *cv = pv->find("content");
			if (!cv) {
				err = "'prediction.content' is required";
				return -EINVAL;
			}
			out.has_prediction = true;
			if (cv->is_string()) {
				out.prediction_text = cv->as_string();
			} else if (cv->is_array()) {
				for (const JsonValue &part : cv->as_array()) {
					if (!part.is_object()) {
						err = "'prediction.content' items must be objects";
						return -EINVAL;
					}
					const JsonValue *pt = part.find("type");
					const JsonValue *tx = part.find("text");
					if (!pt || !pt->is_string() || pt->as_string() != "text" ||
					    !tx || !tx->is_string()) {
						err = "'prediction.content' items must have type "
						      "\"text\" and string \"text\"";
						return -EINVAL;
					}
					out.prediction_text += tx->as_string();
				}
			} else {
				err = "'prediction.content' must be a string or an array of text "
				      "parts";
				return -EINVAL;
			}
		}
	}
	return 0;
}

int parse_embedding_input(const JsonValue &in, const Tokenizer &tok, const ModelConfig &cfg,
                          uint32_t max_len, uint32_t vocab, std::vector<std::vector<int32_t>> &out,
                          std::vector<std::vector<int32_t>> &out_type_ids, std::string &err)
{
	out.clear();
	out_type_ids.clear();
	auto add_text = [&](const std::string &s) -> bool {
		if (s.empty()) {
			err = "'input' must not contain an empty string";
			return false;
		}
		std::vector<int32_t> ids;
		std::vector<int32_t> tids;
		if (encode_embedding_sequence(tok, cfg, s, max_len, ids, tids,
		                              /*truncate=*/false) != 0 ||
		    ids.empty()) {
			err = "'input' text tokenized to an empty sequence";
			return false;
		}
		out.push_back(std::move(ids));
		out_type_ids.push_back(std::move(tids));
		return true;
	};
	auto add_ids = [&](const JsonValue::Array &arr) -> bool {
		if (arr.empty()) {
			err = "'input' must not contain an empty token array";
			return false;
		}
		std::vector<int32_t> ids;
		ids.reserve(arr.size());
		for (const JsonValue &e : arr) {
			int64_t v = 0;
			if (!openai_json_integer(e, v)) {
				err = "'input' token arrays must contain only integers";
				return false;
			}
			if (v < 0 || v >= static_cast<int64_t>(vocab)) {
				err = "'input' token id " + std::to_string(v) +
				      " is outside the vocabulary [0, " + std::to_string(vocab) +
				      ")";
				return false;
			}
			ids.push_back(static_cast<int32_t>(v));
		}
		out.push_back(std::move(ids));
		out_type_ids.emplace_back();
		return true;
	};
	const char *kShape = "'input' must be a string, an array of strings, an array of token "
			     "ids or an array of token id arrays";

	if (in.is_string())
		return add_text(in.as_string()) ? 0 : -EINVAL;
	if (!in.is_array() || in.as_array().empty()) {
		err = in.is_array() ? "'input' must not be empty" : kShape;
		return -EINVAL;
	}
	const JsonValue::Array &arr = in.as_array();
	const bool all_numbers = std::all_of(arr.begin(), arr.end(),
	                                     [](const JsonValue &v) { return v.is_number(); });
	const bool all_strings = std::all_of(arr.begin(), arr.end(),
	                                     [](const JsonValue &v) { return v.is_string(); });
	const bool all_arrays = std::all_of(arr.begin(), arr.end(),
	                                    [](const JsonValue &v) { return v.is_array(); });
	if (all_numbers)
		return add_ids(arr) ? 0 : -EINVAL;
	if (!all_strings && !all_arrays) {
		err = kShape;
		return -EINVAL;
	}
	if (arr.size() > kMaxEmbeddingInputs) {
		err = "'input' accepts at most " + std::to_string(kMaxEmbeddingInputs) +
		      " inputs (got " + std::to_string(arr.size()) + ")";
		return -EINVAL;
	}
	for (const JsonValue &e : arr) {
		if (all_strings ? !add_text(e.as_string()) : !add_ids(e.as_array()))
			return -EINVAL;
	}
	return 0;
}

JsonValue token_bytes_json(std::string_view piece)
{
	JsonValue arr = JsonValue::make_array();
	for (unsigned char c : piece)
		arr.push_back(static_cast<int64_t>(c));
	return arr;
}

double json_logprob(float lp)
{
	return std::isfinite(lp) ? static_cast<double>(lp) : -9999.0;
}

JsonValue chat_logprob_entry(const Tokenizer &tok, const OpenAiLogprobItem &lp)
{
	auto token_obj = [&](int32_t id, float logprob) {
		const std::string piece = tok.decode_token(id);
		JsonValue t = JsonValue::make_object();
		t["token"] = openai_utf8_lossy(piece);
		t["logprob"] = json_logprob(logprob);
		t["bytes"] = token_bytes_json(piece);
		return t;
	};
	JsonValue e = token_obj(lp.token_id, lp.logprob);
	JsonValue top = JsonValue::make_array();
	for (const auto &[id, v] : lp.top)
		top.push_back(token_obj(id, v));
	e["top_logprobs"] = std::move(top);
	return e;
}

} /* namespace */

HttpErrorResult map_engine_rc_to_http(int rc, ErrorRouteKind kind, const std::string &detail)
{
	if (rc == 0)
		return HttpErrorResult{200, "", detail};

	auto pick = [&](int status, const char *type, const char *fallback) -> HttpErrorResult {
		return HttpErrorResult{status, type,
		                       detail.empty() ? std::string(fallback) : detail};
	};

	switch (kind) {
	case ErrorRouteKind::Generation:
		if (rc == -ENOENT)
			return pick(404, "not_found_error", "LoRA adapter not found");
		if (rc == -ECANCELED || rc == -ENODEV)
			return pick(503, "service_unavailable", "request cancelled");
		if (rc == -ENOSPC)
			return pick(400, "invalid_request_error",
			            "prompt exceeds KV pool capacity");
		if (rc == -EINVAL)
			return pick(400, "invalid_request_error", "invalid generation options");
		return pick(500, "server_error", "generation failed");

	case ErrorRouteKind::Embeddings:
		if (rc == -ECANCELED || rc == -ENODEV)
			return pick(503, "service_unavailable", "request cancelled");
		if (rc == -ENOTSUP)
			return HttpErrorResult{
				501, "server_error",
				"embeddings are not supported by this model or backend"};
		if (rc == -EINVAL || rc == -ENOSPC)
			return pick(400, "invalid_request_error", "invalid embedding input");
		return pick(500, "server_error", "embedding failed");

	case ErrorRouteKind::Rerank:
		if (rc == -ECANCELED || rc == -ENODEV)
			return pick(503, "service_unavailable", "request cancelled");
		if (rc == -ENOTSUP)
			return pick(400, "invalid_request_error",
			            "model does not support reranking");
		if (rc == -EINVAL || rc == -ENOSPC)
			return pick(400, "invalid_request_error", "invalid rerank request");
		return pick(500, "server_error", "rerank failed");

	case ErrorRouteKind::AudioStt:
		if (rc == -ECANCELED || rc == -ENODEV)
			return pick(503, "service_unavailable", "request cancelled");
		if (rc == -EINVAL)
			return pick(400, "invalid_request_error", "invalid transcription request");
		return pick(500, "server_error", "transcription failed");

	case ErrorRouteKind::AudioTts:
		if (rc == -EINVAL || rc == -ENOENT)
			return pick(400, "invalid_request_error",
			            "invalid speech synthesis request");
		if (rc == -ENOTSUP)
			return pick(400, "invalid_request_error",
			            "unsupported speech synthesis mode");
		if (rc == -ECANCELED || rc == -ENODEV)
			return pick(503, "service_unavailable", "server not ready");
		return pick(500, "server_error", "speech synthesis failed");

	case ErrorRouteKind::AudioVoices:
		if (rc == -EINVAL || rc == -ENOTSUP)
			return pick(400, "invalid_request_error",
			            "failed to register voice profile");
		if (rc == -ENOSPC)
			return pick(429, "invalid_request_error",
			            "failed to register voice profile");
		if (rc == -ECANCELED || rc == -ENODEV)
			return pick(503, "service_unavailable", "server not ready");
		return pick(500, "server_error", "failed to register voice profile");
	}
	return pick(500, "server_error", "internal server error");
}

std::string openai_utf8_lossy(std::string_view s)
{
	std::string out;
	out.reserve(s.size());
	size_t i = 0u;
	while (i < s.size()) {
		const auto c = static_cast<unsigned char>(s[i]);
		size_t len = 0u;
		if (c < 0x80u)
			len = 1u;
		else if (c >= 0xC2u && c <= 0xDFu)
			len = 2u;
		else if (c >= 0xE0u && c <= 0xEFu)
			len = 3u;
		else if (c >= 0xF0u && c <= 0xF4u)
			len = 4u;
		bool ok = len != 0u && i + len <= s.size();
		for (size_t k = 1u; ok && k < len; k++)
			ok = (static_cast<unsigned char>(s[i + k]) & 0xC0u) == 0x80u;
		if (ok && len >= 3u) {
			const auto c1 = static_cast<unsigned char>(s[i + 1u]);
			if ((c == 0xE0u && c1 < 0xA0u) || (c == 0xEDu && c1 >= 0xA0u) ||
			    (c == 0xF0u && c1 < 0x90u) || (c == 0xF4u && c1 >= 0x90u))
				ok = false;
		}
		if (ok) {
			out.append(s.substr(i, len));
			i += len;
		} else {
			out.append("\xEF\xBF\xBD");
			i += 1u;
		}
	}
	return out;
}

bool openai_json_integer(const JsonValue &v, int64_t &out)
{
	if (v.is_int()) {
		out = v.as_int();
		return true;
	}
	if (!v.is_number())
		return false;
	const double d = v.as_double();
	if (!std::isfinite(d) || d != std::floor(d) || std::fabs(d) >= 9.0e18)
		return false;
	out = static_cast<int64_t>(d);
	return true;
}

std::string openai_base64_encode(const uint8_t *data, size_t n)
{
	static const char *kTable =
		"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	std::string out;
	out.reserve(((n + 2u) / 3u) * 4u);
	for (size_t i = 0u; i < n; i += 3u) {
		const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
		                   (i + 1u < n ? static_cast<uint32_t>(data[i + 1u]) << 8 : 0u) |
		                   (i + 2u < n ? static_cast<uint32_t>(data[i + 2u]) : 0u);
		out.push_back(kTable[(v >> 18) & 63u]);
		out.push_back(kTable[(v >> 12) & 63u]);
		out.push_back(i + 1u < n ? kTable[(v >> 6) & 63u] : '=');
		out.push_back(i + 2u < n ? kTable[v & 63u] : '=');
	}
	return out;
}

int parse_openai_chat_messages(const JsonValue &msgs, std::vector<ChatMessage> &out,
                               std::string &err, const MediaLoadOptions *media, MediaIngest &ing,
                               const VideoLoadOptions *video_opt, bool native_video,
                               const AudioDecodeOptions *audio_opt)
{
	out.clear();
	out.reserve(msgs.as_array().size());
	for (const JsonValue &mv : msgs.as_array()) {
		if (!mv.is_object()) {
			err = "each message must be an object";
			return -EINVAL;
		}
		ChatMessage cm;
		if (const JsonValue *rv = mv.find("role"); rv && rv->is_string())
			cm.role = rv->as_string();
		if (cm.role == "developer")
			cm.role = "system";
		else if (cm.role == "function")
			cm.role = "tool";
		if (const JsonValue *cv = mv.find("content")) {
			cm.content = extract_message_text(*cv);
			if (cv->is_array()) {
				const std::string where =
					"messages[" + std::to_string(out.size()) + "].content";
				for (size_t pi = 0u; pi < cv->as_array().size(); pi++) {
					const JsonValue &part = cv->as_array()[pi];
					if (!part.is_object())
						continue;
					const std::string at =
						where + "[" + std::to_string(pi) + "]";
					const JsonValue *ty = part.find("type");
					const std::string kind = ty && ty->is_string()
					                                 ? ty->as_string()
					                                 : std::string();
					if (kind == "image_url") {
						if (!media) {
							err = at + ": " + kNoVisionMessage;
							return -EINVAL;
						}
						const JsonValue *iu = part.find("image_url");
						const JsonValue *url = iu;
						const JsonValue *det = nullptr;
						if (iu && iu->is_object()) {
							url = iu->find("url");
							det = iu->find("detail");
						}
						if (!url || !url->is_string()) {
							err = at + ".image_url.url: must be a "
							           "string";
							return -EINVAL;
						}
						if (ingest_media(url->as_string(), false,
						                 parse_detail_level(det), *media,
						                 ing, cm, at + ".image_url",
						                 err) != 0)
							return -EINVAL;
					} else if (kind == "video_url") {
						if (!video_opt) {
							err = at + ": " + kNoVisionMessage;
							return -EINVAL;
						}
						const JsonValue *vu = part.find("video_url");
						const JsonValue *url = vu;
						const JsonValue *det = part.find("detail");
						const JsonValue *fps = part.find("fps");
						const JsonValue *mf = part.find("max_frames");
						if (vu && vu->is_object()) {
							url = vu->find("url");
							if (!det)
								det = vu->find("detail");
							if (!fps)
								fps = vu->find("fps");
							if (!mf)
								mf = vu->find("max_frames");
						}
						if (!url || !url->is_string()) {
							err = at + ".video_url.url: must be a "
							           "string";
							return -EINVAL;
						}
						if (ingest_video(url->as_string(),
						                 parse_detail_level(det), fps, mf,
						                 *video_opt, native_video, ing, cm,
						                 at + ".video_url", err) != 0)
							return -EINVAL;
					} else if (kind == "input_audio") {
						if (!audio_opt) {
							err = at + ": " + kNoAudioVlmMessage;
							return -EINVAL;
						}
						if (cm.role != "user") {
							err = at + ": only user messages can "
							           "contain audio";
							return -EINVAL;
						}
						if (ing.audios.size() >=
						    kDefaultMaxVlmAudiosPerReq) {
							err = "too many audio clips in one request "
							      "(at most " +
							      std::to_string(
								      kDefaultMaxVlmAudiosPerReq) +
							      ")";
							return -EINVAL;
						}
						DecodedAudio decoded;
						if (decode_openai_input_audio_part(
							    part, at, *audio_opt, decoded, err) !=
						    0)
							return -EINVAL;
						ChatContentPart ap;
						ap.kind = ChatContentPart::Kind::Audio;
						ap.audio_index = ing.audios.size();
						cm.parts.push_back(std::move(ap));
						ing.audios.push_back(std::move(decoded));
					} else if (kind == "file") {
						if (!media) {
							err = at + ": " + kNoVisionMessage;
							return -EINVAL;
						}
						const JsonValue *fo = part.find("file");
						const JsonValue *data =
							fo && fo->is_object()
								? fo->find("file_data")
								: nullptr;
						if (!data || !data->is_string()) {
							err = at + ".file.file_data: must be a "
							           "data URI or base64 string "
							           "(file_id is not supported)";
							return -EINVAL;
						}
						if (ingest_media(data->as_string(), true,
						                 VisionDetailLevel::Auto, *media,
						                 ing, cm, at + ".file.file_data",
						                 err) != 0)
							return -EINVAL;
					} else if (const JsonValue *t = part.find("text");
					           t && t->is_string()) {
						ChatContentPart tp;
						tp.text = t->as_string();
						cm.parts.push_back(std::move(tp));
					}
				}
				const bool has_media = std::any_of(
					cm.parts.begin(), cm.parts.end(),
					[](const ChatContentPart &p) {
						return p.kind == ChatContentPart::Kind::Image ||
					               p.kind == ChatContentPart::Kind::Video ||
					               p.kind == ChatContentPart::Kind::Audio;
					});
				if (!has_media)
					cm.parts.clear();
			}
		}
		if (cm.role == "assistant") {
			if (const JsonValue *rc = mv.find("reasoning_content");
			    rc && rc->is_string())
				cm.reasoning_content = rc->as_string();
			if (const JsonValue *tc = mv.find("tool_calls")) {
				if (parse_message_tool_calls(*tc, cm.tool_calls, &err) != 0)
					return -EINVAL;
			}
		} else if (cm.role == "tool") {
			if (const JsonValue *id = mv.find("tool_call_id"); id && id->is_string())
				cm.tool_call_id = id->as_string();
		}
		if (cm.role == "assistant" || cm.role == "tool") {
			if (const JsonValue *nm = mv.find("name"); nm && nm->is_string())
				cm.name = nm->as_string();
		}
		out.push_back(std::move(cm));
	}
	return 0;
}

int parse_openai_chat_request(const JsonValue &body, uint32_t max_slots, uint32_t vocab_size,
                              uint32_t default_max_tokens, bool default_enable_thinking,
                              const MediaLoadOptions *media, const VideoLoadOptions *video_opt,
                              bool native_video, const AudioDecodeOptions *audio_opt,
                              OpenAiChatRequest &out, std::string &err)
{
	out = OpenAiChatRequest{};
	if (!body.is_object()) {
		err = "request body must be a JSON object";
		return -EINVAL;
	}
	const JsonValue *msgs_v = body.find("messages");
	if (!msgs_v || !msgs_v->is_array() || msgs_v->as_array().empty()) {
		err = "missing non-empty 'messages' array";
		return -EINVAL;
	}
	if (parse_openai_chat_messages(*msgs_v, out.messages, err, media, out.media, video_opt,
	                               native_video, audio_opt) != 0)
		return -EINVAL;

	if (const JsonValue *sv = body.find("stream"); sv && sv->is_bool())
		out.stream = sv->as_bool(false);
	if (const JsonValue *so = body.find("stream_options"); so && so->is_object()) {
		if (const JsonValue *iu = so->find("include_usage"); iu && iu->is_bool())
			out.include_usage = iu->as_bool(false);
	}
	if (parse_chat_thinking_controls(body, out.thinking, err) != 0 ||
	    parse_return_progress(body, out.return_progress, err) != 0 ||
	    parse_openai_sampler_fields(body, out.sampling.samplers, err) != 0)
		return -EINVAL;

	out.enable_thinking = default_enable_thinking;
	if (!out.thinking.effort.empty())
		out.enable_thinking = resolve_reasoning_effort(out.thinking.effort).enable_thinking;

	if (const JsonValue *ctk = body.find("chat_template_kwargs"); ctk && !ctk->is_null()) {
		if (!ctk->is_object()) {
			err = "'chat_template_kwargs' must be an object";
			return -EINVAL;
		}
		out.has_chat_template_kwargs = true;
		out.chat_template_kwargs = *ctk;
		if (const JsonValue *et = ctk->find("enable_thinking")) {
			if (et->is_bool()) {
				out.enable_thinking = et->as_bool(out.enable_thinking);
			} else if (et->is_null()) {
				out.chat_template_kwargs["enable_thinking"] = out.enable_thinking;
			} else {
				err = "'chat_template_kwargs.enable_thinking' must be a boolean";
				return -EINVAL;
			}
		}
	}

	const JsonValue *tools_v = body.find("tools");
	if (tools_v && !tools_v->is_null()) {
		if (parse_tools(*tools_v, out.tools, &err) != 0)
			return -EINVAL;
		out.chat_tools = *tools_v;
	}
	if (parse_tool_choice(body.find("tool_choice"), out.tools, out.tool_choice, &err) != 0)
		return -EINVAL;
	if (const JsonValue *pv = body.find("parallel_tool_calls"); pv && !pv->is_null()) {
		if (!pv->is_bool()) {
			err = "'parallel_tool_calls' must be a boolean";
			return -EINVAL;
		}
		out.parallel_tool_calls = pv->as_bool(true);
	}

	if (parse_ws6a_request_extras(body, max_slots, /*allow_prediction=*/true, out.extras,
	                              err) != 0 ||
	    parse_response_format(body.find("response_format"), out.response_format, err) != 0)
		return -EINVAL;

	const bool tools_active =
		!out.tools.empty() && out.tool_choice.mode != ToolChoiceMode::None;
	if (!out.extras.grammar.empty()) {
		if (out.response_format.kind != OpenAiResponseFormat::Kind::Text) {
			err = "'grammar' cannot be combined with non-text 'response_format'";
			return -EINVAL;
		}
		if (tools_active) {
			err = "'grammar' cannot be combined with active 'tools'";
			return -EINVAL;
		}
	}

	parse_common_sampling(body, out.sampling, default_max_tokens);
	if (parse_sampling_controls(body, vocab_size, /*legacy_logprobs=*/false, out.sampling,
	                            err) != 0)
		return -EINVAL;
	return 0;
}

int parse_openai_completion_request(const JsonValue &body, uint32_t max_slots, uint32_t vocab_size,
                                    uint32_t default_max_tokens, OpenAiCompletionRequest &out,
                                    std::string &err)
{
	out = OpenAiCompletionRequest{};
	if (!body.is_object()) {
		err = "request body must be a JSON object";
		return -EINVAL;
	}
	const JsonValue *pv = body.find("prompt");
	if (!pv || !pv->is_string() || pv->as_string().empty()) {
		err = "missing non-empty string 'prompt'";
		return -EINVAL;
	}
	out.prompt = pv->as_string();
	if (const JsonValue *sv = body.find("stream"); sv && sv->is_bool())
		out.stream = sv->as_bool(false);
	if (const JsonValue *ev = body.find("echo"); ev && ev->is_bool())
		out.echo = ev->as_bool(false);
	if (const JsonValue *so = body.find("stream_options"); so && so->is_object()) {
		if (const JsonValue *iu = so->find("include_usage"); iu && iu->is_bool())
			out.include_usage = iu->as_bool(false);
	}
	if (parse_ws6a_request_extras(body, max_slots, /*allow_prediction=*/false, out.extras,
	                              err) != 0)
		return -EINVAL;

	parse_common_sampling(body, out.sampling, default_max_tokens);
	if (parse_sampling_controls(body, vocab_size, /*legacy_logprobs=*/true, out.sampling,
	                            err) != 0 ||
	    parse_openai_sampler_fields(body, out.sampling.samplers, err) != 0 ||
	    parse_return_progress(body, out.return_progress, err) != 0)
		return -EINVAL;
	if (out.sampling.include_logprobs && out.echo) {
		err = "'logprobs' cannot be combined with 'echo' (prompt logprobs are not "
		      "available)";
		return -EINVAL;
	}
	return 0;
}

int parse_openai_embeddings_request(const JsonValue &body, const Tokenizer &tok,
                                    const ModelConfig &cfg, uint32_t context_len,
                                    uint32_t kv_seq_limit, uint32_t embed_dim, uint32_t vocab_size,
                                    OpenAiEmbeddingRequest &out, std::string &err)
{
	out = OpenAiEmbeddingRequest{};
	out.pool = EmbedPoolMode::Auto;
	if (!body.is_object()) {
		err = "request body must be a JSON object";
		return -EINVAL;
	}
	const JsonValue *in = body.find("input");
	if (!in || in->is_null()) {
		err = "missing 'input': a string, an array of strings, an array of token ids or "
		      "an array of token id arrays";
		return -EINVAL;
	}
	const uint32_t max_len = std::min(context_len, kv_seq_limit);
	if (parse_embedding_input(*in, tok, cfg, max_len, vocab_size, out.inputs,
	                          out.token_type_ids, err) != 0)
		return -EINVAL;

	uint64_t prompt_tokens = 0u;
	for (const std::vector<int32_t> &ids : out.inputs) {
		if (ids.size() > context_len) {
			err = "an input exceeds the model context (context_len=" +
			      std::to_string(context_len) + " tokens)";
			return -EINVAL;
		}
		if (ids.size() > kv_seq_limit) {
			err = cfg.is_bidirectional()
			              ? "an input exceeds the model max sequence length"
			              : "an input exceeds --kv-pool-tokens capacity";
			return -EINVAL;
		}
		prompt_tokens += ids.size();
	}
	out.prompt_tokens = prompt_tokens;

	if (const JsonValue *ef = body.find("encoding_format"); ef && !ef->is_null()) {
		if (!ef->is_string() ||
		    (ef->as_string() != "float" && ef->as_string() != "base64")) {
			err = "'encoding_format' must be \"float\" or \"base64\"";
			return -EINVAL;
		}
		out.base64 = (ef->as_string() == "base64");
	}
	out.dimensions = embed_dim;
	if (const JsonValue *dv = body.find("dimensions"); dv && !dv->is_null()) {
		int64_t v = 0;
		if (!openai_json_integer(*dv, v) || v < 1 || v > static_cast<int64_t>(embed_dim)) {
			err = "'dimensions' must be an integer between 1 and " +
			      std::to_string(embed_dim);
			return -EINVAL;
		}
		out.dimensions = static_cast<uint32_t>(v);
	}
	if (const JsonValue *pv = body.find("pooling"); pv && !pv->is_null()) {
		if (!pv->is_string() || (pv->as_string() != "auto" && pv->as_string() != "mean" &&
		                         pv->as_string() != "last" && pv->as_string() != "cls")) {
			err = "'pooling' must be \"auto\", \"mean\", \"last\" or \"cls\"";
			return -EINVAL;
		}
		const std::string &ps = pv->as_string();
		if (ps == "auto")
			out.pool = EmbedPoolMode::Auto;
		else if (ps == "last")
			out.pool = EmbedPoolMode::LastToken;
		else if (ps == "cls")
			out.pool = EmbedPoolMode::Cls;
		else
			out.pool = EmbedPoolMode::Mean;
	}
	return 0;
}

int parse_openai_rerank_request(const JsonValue &body, OpenAiRerankRequest &out, std::string &err)
{
	out = OpenAiRerankRequest{};
	if (!body.is_object()) {
		err = "request body must be a JSON object";
		return -EINVAL;
	}
	const JsonValue *qv = body.find("query");
	if (!qv || !qv->is_string() || qv->as_string().empty()) {
		err = "missing non-empty string 'query'";
		return -EINVAL;
	}
	const JsonValue *dv = body.find("documents");
	if (!dv || !dv->is_array()) {
		err = "missing array 'documents'";
		return -EINVAL;
	}
	const JsonValue::Array &docs_arr = dv->as_array();
	if (docs_arr.size() > kMaxRerankDocs) {
		err = "'documents' accepts at most " + std::to_string(kMaxRerankDocs) +
		      " entries (got " + std::to_string(docs_arr.size()) + ")";
		return -EINVAL;
	}
	out.query = qv->as_string();
	out.documents.reserve(docs_arr.size());
	for (const JsonValue &d : docs_arr) {
		if (d.is_string()) {
			out.documents.push_back(d.as_string());
		} else if (d.is_object()) {
			const JsonValue *tv = d.find("text");
			if (!tv || !tv->is_string()) {
				err = "each object in 'documents' must have a string 'text' field";
				return -EINVAL;
			}
			out.documents.push_back(tv->as_string());
		} else {
			err = "each entry in 'documents' must be a string or an object with 'text'";
			return -EINVAL;
		}
	}
	out.top_n = out.documents.size();
	if (const JsonValue *tn = body.find("top_n"); tn && !tn->is_null()) {
		int64_t v = 0;
		if (!openai_json_integer(*tn, v) || v < 1) {
			err = "'top_n' must be an integer >= 1";
			return -EINVAL;
		}
		out.top_n = std::min<size_t>(static_cast<size_t>(v), out.documents.size());
	}
	if (const JsonValue *rd = body.find("return_documents"); rd && !rd->is_null()) {
		if (!rd->is_bool()) {
			err = "'return_documents' must be a boolean";
			return -EINVAL;
		}
		out.return_documents = rd->as_bool(false);
	}
	if (const JsonValue *iv = body.find("instruction"); iv && !iv->is_null()) {
		if (!iv->is_string()) {
			err = "'instruction' must be a string";
			return -EINVAL;
		}
		out.instruction = iv->as_string();
	}
	if (const JsonValue *rs = body.find("raw_scores"); rs && !rs->is_null()) {
		if (!rs->is_bool()) {
			err = "'raw_scores' must be a boolean";
			return -EINVAL;
		}
		out.raw_scores = rs->as_bool(false);
	}
	return 0;
}

JsonValue format_openai_tool_call(const ParsedToolCall &c, const std::string &id, int64_t index)
{
	JsonValue fn = JsonValue::make_object();
	fn["name"] = c.name;
	fn["arguments"] = c.arguments;
	JsonValue tc = JsonValue::make_object();
	if (index >= 0)
		tc["index"] = index;
	tc["id"] = id;
	tc["type"] = "function";
	tc["function"] = std::move(fn);
	return tc;
}

JsonValue format_openai_usage(const OpenAiUsage &u)
{
	JsonValue usage = JsonValue::make_object();
	usage["prompt_tokens"] = static_cast<int64_t>(u.prompt_tokens);
	usage["completion_tokens"] = static_cast<int64_t>(u.completion_tokens);
	usage["total_tokens"] =
		static_cast<int64_t>(static_cast<uint64_t>(u.prompt_tokens) + u.completion_tokens);
	if (u.cached_prompt_tokens > 0u) {
		JsonValue ptd = JsonValue::make_object();
		ptd["cached_tokens"] = static_cast<int64_t>(u.cached_prompt_tokens);
		usage["prompt_tokens_details"] = std::move(ptd);
	}
	if (u.include_prediction_details) {
		JsonValue ctd = JsonValue::make_object();
		ctd["accepted_prediction_tokens"] =
			static_cast<int64_t>(u.accepted_prediction_tokens);
		ctd["rejected_prediction_tokens"] =
			static_cast<int64_t>(u.rejected_prediction_tokens);
		usage["completion_tokens_details"] = std::move(ctd);
	}
	return usage;
}

JsonValue format_openai_prompt_progress(uint32_t total, uint32_t cached, uint32_t processed,
                                        double time_ms)
{
	JsonValue o = JsonValue::make_object();
	o["total"] = static_cast<int64_t>(total);
	o["cache"] = static_cast<int64_t>(cached);
	o["processed"] = static_cast<int64_t>(processed);
	o["time_ms"] = time_ms;
	return o;
}

JsonValue format_openai_chat_logprobs(const Tokenizer &tok,
                                      const std::vector<OpenAiLogprobItem> &lps)
{
	JsonValue content = JsonValue::make_array();
	for (const OpenAiLogprobItem &lp : lps)
		content.push_back(chat_logprob_entry(tok, lp));
	JsonValue o = JsonValue::make_object();
	o["content"] = std::move(content);
	o["refusal"] = JsonValue(nullptr);
	return o;
}

JsonValue format_openai_completion_logprobs(const Tokenizer &tok,
                                            const std::vector<OpenAiLogprobItem> &lps,
                                            size_t &text_offset)
{
	JsonValue tokens = JsonValue::make_array(), token_lps = JsonValue::make_array(),
		  tops = JsonValue::make_array(), offsets = JsonValue::make_array();
	for (const OpenAiLogprobItem &lp : lps) {
		const std::string piece = tok.decode_token(lp.token_id);
		const std::string text = openai_utf8_lossy(piece);
		tokens.push_back(text);
		token_lps.push_back(json_logprob(lp.logprob));
		JsonValue top = JsonValue::make_object();
		for (const auto &[id, v] : lp.top)
			top[openai_utf8_lossy(tok.decode_token(id))] = json_logprob(v);
		top[text] = json_logprob(lp.logprob);
		tops.push_back(std::move(top));
		offsets.push_back(static_cast<int64_t>(text_offset));
		for (unsigned char c : piece) {
			if ((c & 0xC0u) != 0x80u)
				text_offset++;
		}
	}
	JsonValue o = JsonValue::make_object();
	o["tokens"] = std::move(tokens);
	o["token_logprobs"] = std::move(token_lps);
	o["top_logprobs"] = std::move(tops);
	o["text_offset"] = std::move(offsets);
	return o;
}

JsonValue make_openai_chat_chunk(const std::string &id, int64_t created, const std::string &model,
                                 uint32_t choice_index, bool send_role,
                                 const std::string &reasoning, const std::string &content,
                                 const char *finish_reason, const JsonValue *usage_obj,
                                 const JsonValue *tool_calls, const Tokenizer *tok,
                                 const std::vector<OpenAiLogprobItem> *logprobs)
{
	JsonValue chunk = JsonValue::make_object();
	chunk["id"] = id;
	chunk["object"] = "chat.completion.chunk";
	chunk["created"] = created;
	chunk["model"] = model;

	JsonValue choices = JsonValue::make_array();
	if (usage_obj == nullptr) {
		JsonValue delta = JsonValue::make_object();
		if (send_role)
			delta["role"] = "assistant";
		if (!reasoning.empty())
			delta["reasoning_content"] = reasoning;
		if (!content.empty())
			delta["content"] = content;
		if (tool_calls)
			delta["tool_calls"] = *tool_calls;

		JsonValue ch = JsonValue::make_object();
		ch["index"] = static_cast<int64_t>(choice_index);
		ch["delta"] = std::move(delta);
		ch["finish_reason"] = finish_reason ? JsonValue(finish_reason) : JsonValue(nullptr);
		if (tok && logprobs && !logprobs->empty())
			ch["logprobs"] = format_openai_chat_logprobs(*tok, *logprobs);
		choices.push_back(std::move(ch));
	}
	chunk["choices"] = std::move(choices);
	if (usage_obj != nullptr)
		chunk["usage"] = *usage_obj;
	return chunk;
}

std::string format_openai_chat_completion_response(const std::string &id, int64_t created,
                                                   const std::string &model,
                                                   const std::vector<OpenAiChatChoice> &choices_in,
                                                   const OpenAiUsage &usage, const Tokenizer &tok)
{
	JsonValue choices = JsonValue::make_array();
	for (const OpenAiChatChoice &c : choices_in) {
		JsonValue msg = JsonValue::make_object();
		msg["role"] = "assistant";
		msg["content"] = (c.content.empty() && !c.tool_calls.empty())
		                         ? JsonValue(nullptr)
		                         : JsonValue(c.content);
		if (!c.reasoning_content.empty())
			msg["reasoning_content"] = c.reasoning_content;
		if (!c.tool_calls.empty()) {
			JsonValue arr = JsonValue::make_array();
			for (size_t k = 0u; k < c.tool_calls.size(); k++) {
				const std::string call_id =
					k < c.tool_call_ids.size() ? c.tool_call_ids[k] : "";
				arr.push_back(
					format_openai_tool_call(c.tool_calls[k], call_id, -1));
			}
			msg["tool_calls"] = std::move(arr);
		}

		JsonValue ch = JsonValue::make_object();
		ch["index"] = static_cast<int64_t>(c.index);
		ch["message"] = std::move(msg);
		ch["finish_reason"] = c.finish_reason ? c.finish_reason : "stop";
		if (c.include_logprobs)
			ch["logprobs"] = format_openai_chat_logprobs(tok, c.logprobs);
		choices.push_back(std::move(ch));
	}

	JsonValue resp = JsonValue::make_object();
	resp["id"] = id;
	resp["object"] = "chat.completion";
	resp["created"] = created;
	resp["model"] = model;
	resp["choices"] = std::move(choices);
	resp["usage"] = format_openai_usage(usage);
	return json_stringify(resp);
}

JsonValue make_openai_completion_chunk(const std::string &id, int64_t created,
                                       const std::string &model, uint32_t choice_index,
                                       const std::string &text, const char *finish_reason,
                                       const JsonValue *usage_obj, const Tokenizer *tok,
                                       const std::vector<OpenAiLogprobItem> *logprobs,
                                       size_t *text_offset)
{
	JsonValue chunk = JsonValue::make_object();
	chunk["id"] = id;
	chunk["object"] = "text_completion";
	chunk["created"] = created;
	chunk["model"] = model;

	JsonValue choices = JsonValue::make_array();
	if (usage_obj == nullptr) {
		JsonValue ch = JsonValue::make_object();
		ch["index"] = static_cast<int64_t>(choice_index);
		ch["text"] = text;
		ch["finish_reason"] = finish_reason ? JsonValue(finish_reason) : JsonValue(nullptr);
		if (tok && logprobs && !logprobs->empty() && text_offset)
			ch["logprobs"] =
				format_openai_completion_logprobs(*tok, *logprobs, *text_offset);
		choices.push_back(std::move(ch));
	}
	chunk["choices"] = std::move(choices);
	if (usage_obj != nullptr)
		chunk["usage"] = *usage_obj;
	return chunk;
}

std::string format_openai_completion_response(const std::string &id, int64_t created,
                                              const std::string &model,
                                              const std::vector<OpenAiCompletionChoice> &choices_in,
                                              const OpenAiUsage &usage, const Tokenizer &tok)
{
	JsonValue choices = JsonValue::make_array();
	for (const OpenAiCompletionChoice &c : choices_in) {
		JsonValue ch = JsonValue::make_object();
		ch["index"] = static_cast<int64_t>(c.index);
		ch["text"] = c.text;
		ch["finish_reason"] = c.finish_reason ? c.finish_reason : "stop";
		if (c.include_logprobs) {
			size_t off = c.text_offset;
			ch["logprobs"] = format_openai_completion_logprobs(tok, c.logprobs, off);
		}
		choices.push_back(std::move(ch));
	}

	JsonValue resp = JsonValue::make_object();
	resp["id"] = id;
	resp["object"] = "text_completion";
	resp["created"] = created;
	resp["model"] = model;
	resp["choices"] = std::move(choices);
	resp["usage"] = format_openai_usage(usage);
	return json_stringify(resp);
}

int format_openai_embeddings_response(const std::string &model,
                                      std::vector<std::vector<float>> &vectors, uint32_t embed_dim,
                                      uint32_t dims, bool l2_normalize, bool base64,
                                      uint64_t prompt_tokens, std::string &out_json,
                                      std::string &err)
{
	std::string out = R"({"object":"list","data":[)";
	char num[32];
	for (size_t i = 0u; i < vectors.size(); i++) {
		std::vector<float> &v = vectors[i];
		if (v.size() != embed_dim) {
			err = "embedding has an unexpected size";
			return -EIO;
		}
		if (dims < embed_dim) {
			v.resize(dims);
			if (l2_normalize)
				encoder_l2_normalize(v);
		}
		for (float x : v) {
			if (!std::isfinite(x)) {
				err = "the model produced a non-finite embedding";
				return -EIO;
			}
		}
		if (i != 0u)
			out.push_back(',');
		out += R"({"object":"embedding","index":)" + std::to_string(i) + R"(,"embedding":)";
		if (base64) {
			std::vector<uint8_t> bytes(v.size() * 4u);
			for (size_t k = 0u; k < v.size(); k++) {
				uint32_t u = 0u;
				std::memcpy(&u, &v[k], sizeof(u));
				bytes[4u * k + 0u] = static_cast<uint8_t>(u & 0xFFu);
				bytes[4u * k + 1u] = static_cast<uint8_t>((u >> 8) & 0xFFu);
				bytes[4u * k + 2u] = static_cast<uint8_t>((u >> 16) & 0xFFu);
				bytes[4u * k + 3u] = static_cast<uint8_t>((u >> 24) & 0xFFu);
			}
			out.push_back('"');
			out += openai_base64_encode(bytes.data(), bytes.size());
			out.push_back('"');
		} else {
			out.push_back('[');
			for (size_t k = 0u; k < v.size(); k++) {
				if (k != 0u)
					out.push_back(',');
				const int n = std::snprintf(num, sizeof(num), "%.9g",
				                            static_cast<double>(v[k]));
				out.append(num, static_cast<size_t>(n > 0 ? n : 0));
			}
			out.push_back(']');
		}
		out.push_back('}');
	}
	out += R"(],"model":)";
	json_append_escaped(out, model);
	out += R"(,"usage":{"prompt_tokens":)" + std::to_string(prompt_tokens) +
	       R"(,"total_tokens":)" + std::to_string(prompt_tokens) + "}}";
	out_json = std::move(out);
	return 0;
}

int format_openai_rerank_response(const std::string &model,
                                  const std::vector<std::string> &documents,
                                  const std::vector<float> &scores, uint32_t prompt_tokens,
                                  size_t top_n, bool return_documents, std::string &out_json,
                                  std::string &err)
{
	if (scores.size() != documents.size()) {
		err = "rerank produced an unexpected score count";
		return -EIO;
	}
	std::vector<size_t> order(documents.size());
	for (size_t i = 0u; i < order.size(); i++) {
		if (!std::isfinite(scores[i])) {
			err = "the model produced a non-finite rerank score";
			return -EIO;
		}
		order[i] = i;
	}
	std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
		if (scores[a] != scores[b])
			return scores[a] > scores[b];
		return a < b;
	});
	if (top_n < order.size())
		order.resize(top_n);

	std::string out = R"({"model":)";
	json_append_escaped(out, model);
	out += R"(,"results":[)";
	char num[32];
	for (size_t k = 0u; k < order.size(); k++) {
		const size_t idx = order[k];
		if (k != 0u)
			out.push_back(',');
		out += R"({"index":)" + std::to_string(idx) + R"(,"relevance_score":)";
		const int n =
			std::snprintf(num, sizeof(num), "%.9g", static_cast<double>(scores[idx]));
		out.append(num, static_cast<size_t>(n > 0 ? n : 0));
		if (return_documents) {
			out += R"(,"document":{"text":)";
			json_append_escaped(out, documents[idx]);
			out.push_back('}');
		}
		out.push_back('}');
	}
	out += R"(],"usage":{"prompt_tokens":)" + std::to_string(prompt_tokens) +
	       R"(,"total_tokens":)" + std::to_string(prompt_tokens) + "}}";
	out_json = std::move(out);
	return 0;
}

} /* namespace cinder */
