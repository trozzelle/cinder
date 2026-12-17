/*
 * Cinder Workstream 1: engine/server_ollama.cpp
 *
 * Ollama-compatible API translation for cinder-serve (see server_ollama.h).
 */
#include "server_ollama.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string_view>

#ifndef CINDER_VERSION_STRING
#define CINDER_VERSION_STRING "dev"
#endif

namespace cinder
{

namespace
{

constexpr size_t kMaxStopSequences =
	8u; /* the engine's stop-string cap, as on the OpenAI endpoints */
constexpr size_t kMaxTools = 128u;
constexpr size_t kMaxDryBreakers = 64u;
constexpr size_t kMaxDryBreakerBytes = 64u;
constexpr int64_t kMaxDryAllowedLengthOllama = 256; /* matches sampling.h kMaxDryAllowedLength */
constexpr int64_t kMaxPenaltyWindow = 4096;
constexpr int64_t kNsPerSec = 1000000000;
constexpr double  kMaxKeepAliveSec = 31536000.0; /* 365 days */
constexpr size_t  kMaxCreateAdapters = 16u;

int reject(std::string &err, std::string msg)
{
	err = std::move(msg);
	return -EINVAL;
}

/* A JSON number that is an integer (7 or 7.0). */
bool as_integer(const JsonValue &v, int64_t &out)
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

std::string dump_compact(const JsonValue &v)
{
	JsonDumpsOptions o;
	o.compact = true;
	return json_dumps_python(v, o);
}

/* A present, non-null member. */
const JsonValue *member(const JsonValue &obj, const char *key)
{
	const JsonValue *v = obj.find(key);
	return (v && !v->is_null()) ? v : nullptr;
}

/* A numeric option within [lo, hi] (lo_open: lo itself is excluded); untouched when absent. */
int number_option(const JsonValue &opts, const char *key, double lo, double hi, bool lo_open,
                  float &dst, std::string &err)
{
	const JsonValue *v = member(opts, key);
	if (!v)
		return 0;
	if (!v->is_number())
		return reject(err, std::string("options.") + key + " must be a number");
	const double d = v->as_double();
	if (!std::isfinite(d) || d > hi || (lo_open ? d <= lo : d < lo)) {
		char range[96];
		std::snprintf(range, sizeof(range), "%s%g, %g]", lo_open ? "(" : "[", lo, hi);
		return reject(err, std::string("options.") + key + " must be within " + range);
	}
	dst = static_cast<float>(d);
	return 0;
}

int parse_options(const JsonValue *opts_v, OllamaOptions &o, std::string &err)
{
	if (!opts_v || opts_v->is_null())
		return 0;
	if (!opts_v->is_object())
		return reject(err, "'options' must be an object");
	const JsonValue &j = *opts_v;
	int64_t n = 0;

	if (number_option(j, "temperature", 0.0, 100.0, false, o.temperature, err) != 0 ||
	    number_option(j, "top_p", 0.0, 1.0, true, o.top_p, err) != 0 ||
	    number_option(j, "min_p", 0.0, 1.0, false, o.min_p, err) != 0 ||
	    number_option(j, "typical_p", 0.0, 1.0, true, o.typical_p, err) != 0 ||
	    number_option(j, "repeat_penalty", 0.0, 10.0, true, o.repeat_penalty, err) != 0 ||
	    number_option(j, "presence_penalty", -2.0, 2.0, false, o.presence_penalty, err) != 0 ||
	    number_option(j, "frequency_penalty", -2.0, 2.0, false, o.frequency_penalty, err) !=
	            0 ||
	    number_option(j, "xtc_probability", 0.0, 1.0, false, o.xtc_probability, err) != 0 ||
	    number_option(j, "xtc_threshold", 0.0, 0.5, false, o.xtc_threshold, err) != 0 ||
	    number_option(j, "dry_multiplier", 0.0, 10.0, false, o.dry_multiplier, err) != 0 ||
	    number_option(j, "dry_base", 1.0, 10.0, false, o.dry_base, err) != 0)
		return -EINVAL;

	/* top_k: llama.cpp style, any value <= 0 turns the filter off. */
	if (const JsonValue *v = member(j, "top_k")) {
		if (!as_integer(*v, n))
			return reject(err, "options.top_k must be an integer");
		o.top_k = static_cast<int32_t>(
			std::clamp<int64_t>(n, 0, std::numeric_limits<int32_t>::max()));
	}
	/* The penalty windows may exceed what the engine tracks: they are capped, not rejected. */
	if (const JsonValue *v = member(j, "repeat_last_n")) {
		if (!as_integer(*v, n) || n < -1)
			return reject(err, "options.repeat_last_n must be an integer >= -1");
		o.repeat_last_n = static_cast<int32_t>(std::min(n, kMaxPenaltyWindow));
	}
	if (const JsonValue *v = member(j, "dry_penalty_last_n")) {
		if (!as_integer(*v, n) || n < -1)
			return reject(err, "options.dry_penalty_last_n must be an integer >= -1");
		o.dry_penalty_last_n = static_cast<int32_t>(std::min(n, kMaxPenaltyWindow));
	}
	if (const JsonValue *v = member(j, "dry_allowed_length")) {
		if (!as_integer(*v, n) || n < 1 || n > kMaxDryAllowedLengthOllama)
			return reject(err, "options.dry_allowed_length must be an integer between "
			                   "1 and " +
			                           std::to_string(kMaxDryAllowedLengthOllama));
		o.dry_allowed_length = static_cast<uint32_t>(n);
	}
	if (const JsonValue *v = member(j, "num_predict")) {
		if (!as_integer(*v, n))
			return reject(err, "options.num_predict must be an integer");
		o.num_predict = std::clamp<int64_t>(n, -2, std::numeric_limits<int32_t>::max());
	}
	if (const JsonValue *v = member(j, "seed")) {
		if (!as_integer(*v, n))
			return reject(err, "options.seed must be an integer");
		o.seed = static_cast<uint64_t>(n);
		o.has_seed = true;
	}
	if (const JsonValue *v = member(j, "stop")) {
		if (v->is_string()) {
			if (!v->as_string().empty())
				o.stop.push_back(v->as_string());
		} else if (v->is_array()) {
			for (const JsonValue &el : v->as_array()) {
				if (!el.is_string())
					return reject(err, "options.stop must be a string or an "
					                   "array of strings");
				if (!el.as_string().empty())
					o.stop.push_back(el.as_string());
			}
		} else {
			return reject(err, "options.stop must be a string or an array of strings");
		}
		if (o.stop.size() > kMaxStopSequences)
			return reject(err, "options.stop accepts at most " +
			                           std::to_string(kMaxStopSequences) +
			                           " sequences");
	}
	if (const JsonValue *v = member(j, "dry_sequence_breakers")) {
		if (!v->is_array())
			return reject(err,
			              "options.dry_sequence_breakers must be an array of strings");
		if (v->as_array().size() > kMaxDryBreakers)
			return reject(err, "options.dry_sequence_breakers accepts at most " +
			                           std::to_string(kMaxDryBreakers) + " entries");
		for (const JsonValue &el : v->as_array()) {
			if (!el.is_string() || el.as_string().empty() ||
			    el.as_string().size() > kMaxDryBreakerBytes)
				return reject(err, "options.dry_sequence_breakers entries must be "
				                   "non-empty strings of at most " +
				                           std::to_string(kMaxDryBreakerBytes) +
				                           " bytes");
			o.dry_sequence_breakers.push_back(el.as_string());
		}
		o.has_dry_sequence_breakers = true;
	}
	return 0;
}

int parse_format(const JsonValue *v, OllamaFormat &out, std::string &err)
{
	out = OllamaFormat{};
	if (!v || v->is_null())
		return 0;
	if (v->is_string()) {
		if (v->as_string().empty())
			return 0;
		if (v->as_string() == "json") {
			out.kind = OllamaFormat::Kind::JsonObject;
			return 0;
		}
		return reject(err, "'format' must be \"json\" or a JSON schema object");
	}
	if (v->is_object()) {
		out.kind = OllamaFormat::Kind::JsonSchema;
		out.schema = *v;
		return 0;
	}
	return reject(err, "'format' must be \"json\" or a JSON schema object");
}

int parse_think(const JsonValue *v, OllamaThink &out, std::string &err)
{
	out = OllamaThink{};
	if (!v || v->is_null())
		return 0;
	out.present = true;
	if (v->is_bool()) {
		out.enabled = v->as_bool(true);
		return 0;
	}
	if (v->is_string()) {
		const std::string &s = v->as_string();
		if (s == "low" || s == "medium" || s == "high") {
			out.enabled = true;
			out.effort = s;
			return 0;
		}
	}
	return reject(err, "'think' must be a boolean or one of \"low\", \"medium\", \"high\"");
}

int parse_stream(const JsonValue &body, bool &stream, std::string &err)
{
	if (const JsonValue *v = member(body, "stream")) {
		if (!v->is_bool())
			return reject(err, "'stream' must be a boolean");
		stream = v->as_bool(true);
	}
	return 0;
}

int parse_model(const JsonValue &body, std::string &model, std::string &err)
{
	if (const JsonValue *v = member(body, "model")) {
		if (!v->is_string())
			return reject(err, "'model' must be a string");
		model = v->as_string();
	}
	return 0;
}

/* Arguments of a historical assistant tool call: an object (ollama) or JSON text (openai habit). */
int parse_history_tool_calls(const JsonValue &tcs, size_t msg_index, std::vector<ChatToolCall> &out,
                             std::string &err)
{
	const std::string where = "messages[" + std::to_string(msg_index) + "].tool_calls";
	if (!tcs.is_array())
		return reject(err, where + " must be an array");
	for (const JsonValue &tc : tcs.as_array()) {
		const JsonValue *fn = tc.is_object() ? tc.find("function") : nullptr;
		if (!fn || !fn->is_object())
			return reject(err,
			              where + " entries must be objects with a 'function' object");
		const JsonValue *name = fn->find("name");
		if (!name || !name->is_string() || name->as_string().empty())
			return reject(err, where + " entries need a function.name string");
		ChatToolCall c;
		c.name = name->as_string();
		if (const JsonValue *id = member(tc, "id"); id && id->is_string())
			c.id = id->as_string();
		if (c.id.empty())
			c.id = make_tool_call_id();
		const JsonValue *args = fn->find("arguments");
		if (!args || args->is_null())
			c.arguments = "{}";
		else if (args->is_string())
			c.arguments = args->as_string();
		else if (args->is_object())
			c.arguments = dump_compact(*args);
		else
			return reject(err, where + " function.arguments must be an object");
		out.push_back(std::move(c));
	}
	return 0;
}

/* Where decoded images go; opt == nullptr: images are unsupported. */
struct MediaSink {
	const MediaLoadOptions *opt = nullptr;
	size_t max_images = 0u;
	std::vector<DecodedImage> &images;
	std::vector<VisionDetailLevel> &details;
};

/* Decodes an `images` array (raw base64 strings or data URIs), appending to the sink. */
int decode_images(const JsonValue &arr, const std::string &where, MediaSink &media, std::string &err)
{
	for (size_t k = 0u; k < arr.as_array().size(); k++) {
		const JsonValue &iv = arr.as_array()[k];
		const std::string at = where + "[" + std::to_string(k) + "]";
		if (!iv.is_string())
			return reject(err, at + " must be a base64 string");
		std::vector<DecodedImage> decoded;
		std::string e;
		if (vision_load_media_uri(iv.as_string(), *media.opt, decoded, &e, true) != 0)
			return reject(err, at + ": " + (e.empty() ? std::string("cannot decode image") : e));
		if (media.images.size() + decoded.size() > media.max_images)
			return reject(err, "too many images/pages in one request (at most " +
			                           std::to_string(media.max_images) + ")");
		if (!vision_decoded_pixels_within_budget(media.images, decoded))
			return reject(err, "total decoded image pixels in request exceed 64 MP limit");
		for (DecodedImage &im : decoded) {
			media.images.push_back(std::move(im));
			media.details.push_back(VisionDetailLevel::Auto);
		}
	}
	return 0;
}

int parse_messages(const JsonValue *msgs, std::vector<ChatMessage> &out, MediaSink &media,
                   std::string &err)
{
	out.clear();
	if (!msgs || msgs->is_null())
		return 0;
	if (!msgs->is_array())
		return reject(err, "'messages' must be an array");
	for (size_t i = 0u; i < msgs->as_array().size(); i++) {
		const JsonValue &mv = msgs->as_array()[i];
		const std::string where = "messages[" + std::to_string(i) + "]";
		if (!mv.is_object())
			return reject(err, where + " must be an object");
		ChatMessage cm;
		const JsonValue *role = mv.find("role");
		if (!role || !role->is_string())
			return reject(err, where + ".role must be a string");
		cm.role = role->as_string();
		if (cm.role != "system" && cm.role != "user" && cm.role != "assistant" &&
		    cm.role != "tool")
			return reject(err, where + ".role must be system, user, assistant or tool");
		if (const JsonValue *c = member(mv, "content")) {
			if (!c->is_string())
				return reject(err, where + ".content must be a string");
			cm.content = c->as_string();
		}
		if (const JsonValue *im = member(mv, "images");
		    im && !(im->is_array() && im->as_array().empty())) {
			if (!media.opt)
				return reject(err, where + ".images is not supported (this server has no "
				                           "image input)");
			if (!im->is_array())
				return reject(err, where + ".images must be an array");
			const size_t first = media.images.size();
			if (decode_images(*im, where + ".images", media, err) != 0)
				return -EINVAL;
			/* Images precede the message text, as ollama's own templates place them. */
			for (size_t k = first; k < media.images.size(); k++) {
				ChatContentPart part;
				part.kind        = ChatContentPart::Kind::Image;
				part.image_index = k;
				cm.parts.push_back(std::move(part));
			}
			if (!cm.content.empty()) {
				ChatContentPart part;
				part.text = cm.content;
				cm.parts.push_back(std::move(part));
			}
		}
		if (cm.role == "assistant") {
			if (const JsonValue *th = member(mv, "thinking"); th && th->is_string())
				cm.reasoning_content = th->as_string();
			if (const JsonValue *tc = member(mv, "tool_calls");
			    tc && parse_history_tool_calls(*tc, i, cm.tool_calls, err) != 0)
				return -EINVAL;
		} else if (cm.role == "tool") {
			if (const JsonValue *tn = member(mv, "tool_name"); tn && tn->is_string())
				cm.name = tn->as_string();
			if (const JsonValue *id = member(mv, "tool_call_id"); id && id->is_string())
				cm.tool_call_id = id->as_string();
		}
		out.push_back(std::move(cm));
	}
	return 0;
}

int parse_request_tools(const JsonValue *tools, std::vector<ToolFunction> &out,
                        JsonValue &chat_tools, std::string &err)
{
	chat_tools = JsonValue::make_array();
	if (!tools || tools->is_null())
		return 0;
	if (!tools->is_array())
		return reject(err, "'tools' must be an array");
	if (tools->as_array().size() > kMaxTools)
		return reject(err,
		              "'tools' accepts at most " + std::to_string(kMaxTools) + " entries");
	/* Ollama clients always send "type":"function"; tolerate a missing one. */
	for (const JsonValue &t : tools->as_array()) {
		JsonValue copy = t;
		if (copy.is_object() && !copy.find("type"))
			copy["type"] = "function";
		chat_tools.push_back(std::move(copy));
	}
	std::string perr;
	if (parse_tools(chat_tools, out, &perr) != 0)
		return reject(err, perr.empty() ? "invalid 'tools'" : perr);
	return 0;
}

void append_float(std::string &out, float x)
{
	char num[32];
	const int n = std::snprintf(num, sizeof(num), "%.9g", static_cast<double>(x));
	out.append(num, static_cast<size_t>(n > 0 ? n : 0));
}

JsonValue details_json(const OllamaModelDetails &d)
{
	JsonValue o = JsonValue::make_object();
	o["parent_model"] = "";
	o["format"] = d.format;
	o["family"] = d.family;
	JsonValue fam = JsonValue::make_array();
	if (!d.family.empty())
		fam.push_back(d.family);
	o["families"] = std::move(fam);
	o["parameter_size"] = d.parameter_size;
	o["quantization_level"] = d.quantization_level;
	return o;
}

JsonValue model_entry_json(const OllamaModelEntry &m, bool ps)
{
	JsonValue o = JsonValue::make_object();
	o["name"] = m.name;
	o["model"] = m.name;
	if (!ps)
		o["modified_at"] = m.modified_at;
	o["size"] = m.size;
	o["digest"] = m.digest;
	if (ps) {
		o["size_vram"] = m.size_vram;
		if (m.context_length > 0)
			o["context_length"] = m.context_length;
		if (!m.expires_at.empty())
			o["expires_at"] = m.expires_at;
	}
	o["details"] = details_json(m.details);
	return o;
}

int parse_optional_keep_alive(const JsonValue &body, OllamaKeepAlive &out, std::string &err)
{
	out = OllamaKeepAlive{};
	const JsonValue *v = body.find("keep_alive");
	if (!v || v->is_null())
		return 0;
	return parse_ollama_keep_alive(*v, out, err);
}

std::string_view trim_ascii_sv(std::string_view s)
{
	while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())))
		s.remove_prefix(1u);
	while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))
		s.remove_suffix(1u);
	return s;
}

std::string upper_ascii(std::string_view s)
{
	std::string out;
	out.reserve(s.size());
	for (char c : s)
		out.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
	return out;
}

std::string lower_ascii_str(std::string_view s)
{
	std::string out;
	out.reserve(s.size());
	for (char c : s)
		out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
	return out;
}

int parse_required_model_or_name(const JsonValue &body, std::string &model, std::string &err)
{
	model.clear();
	for (const char *key : {"model", "name"}) {
		if (const JsonValue *v = member(body, key)) {
			if (!v->is_string())
				return reject(err, std::string("'") + key + "' must be a string");
			model = v->as_string();
			if (!model.empty())
				return 0;
		}
	}
	return reject(err, "'model' is required");
}

/* Strip a single matching pair of double/single quotes around a Modelfile scalar value. */
std::string unquote_modelfile_value(std::string_view sv)
{
	sv = trim_ascii_sv(sv);
	if (sv.size() >= 2u &&
	    ((sv.front() == '"' && sv.back() == '"') || (sv.front() == '\'' && sv.back() == '\''))) {
		sv.remove_prefix(1u);
		sv.remove_suffix(1u);
	}
	return std::string(sv);
}

int apply_modelfile_parameter(const std::string &key_raw,
                              const std::string &val_raw,
                              OllamaCreateRequest &out,
                              std::string &err)
{
	const std::string key = lower_ascii_str(key_raw);
	const std::string val = unquote_modelfile_value(val_raw);
	if (key.empty() || val.empty())
		return reject(err, "PARAMETER directive requires '<name> <value>'");

	if (key == "stop") {
		if (out.options.stop.size() >= kMaxStopSequences)
			return reject(err, "options.stop accepts at most " +
			                           std::to_string(kMaxStopSequences) + " sequences");
		out.options.stop.push_back(val);
		return 0;
	}
	if (key == "think") {
		const std::string lv = lower_ascii_str(val);
		if (lv == "true" || lv == "1") {
			out.enable_thinking = true;
			out.reasoning_effort.clear();
			return 0;
		}
		if (lv == "false" || lv == "0") {
			out.enable_thinking = false;
			out.reasoning_effort.clear();
			return 0;
		}
		if (lv == "low" || lv == "medium" || lv == "high") {
			out.enable_thinking = true;
			out.reasoning_effort = lv;
			return 0;
		}
		return reject(err, "PARAMETER think must be true, false, low, medium, or high");
	}

	/* Parse numeric value into a synthetic one-key object and reuse parse_options() validation. */
	char *endp = nullptr;
	errno = 0;
	const double dv = std::strtod(val.c_str(), &endp);
	if (errno != 0 || !endp || *endp != '\0' || !std::isfinite(dv))
		return reject(err, "PARAMETER " + key + " must be a finite number");

	JsonValue obj = JsonValue::make_object();
	if (dv == std::floor(dv) && std::fabs(dv) < 9.0e18 && val.find('.') == std::string::npos &&
	    val.find('e') == std::string::npos && val.find('E') == std::string::npos) {
		obj[key] = static_cast<int64_t>(dv);
	} else {
		obj[key] = dv;
	}
	return parse_options(&obj, out.options, err);
}

int parse_modelfile_text(std::string_view text, OllamaCreateRequest &out, std::string &err)
{
	size_t pos = 0u;
	while (pos < text.size()) {
		/* Skip blank lines and leading whitespace */
		while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t' ||
		                             text[pos] == '\r' || text[pos] == '\n'))
			++pos;
		if (pos >= text.size())
			break;

		/* Read directive line or comment */
		const size_t line_start = pos;
		size_t line_end = text.find('\n', pos);
		if (line_end == std::string_view::npos)
			line_end = text.size();
		std::string_view line = text.substr(line_start, line_end - line_start);
		if (!line.empty() && line.back() == '\r')
			line.remove_suffix(1u);
		pos = (line_end < text.size()) ? (line_end + 1u) : text.size();

		line = trim_ascii_sv(line);
		if (line.empty() || line.front() == '#')
			continue;

		size_t sp = 0u;
		while (sp < line.size() && !std::isspace(static_cast<unsigned char>(line[sp])))
			++sp;
		const std::string kw = upper_ascii(line.substr(0u, sp));
		std::string_view rest = trim_ascii_sv(line.substr(sp));

		auto read_maybe_triple_quoted = [&](std::string &dst) -> int {
			if (rest.rfind("\"\"\"", 0u) == 0u) {
				std::string_view after = rest.substr(3u);
				const size_t same_close = after.find("\"\"\"");
				if (same_close != std::string_view::npos) {
					dst = std::string(after.substr(0u, same_close));
					return 0;
				}
				std::string acc(after);
				bool closed = false;
				while (pos < text.size()) {
					size_t nl = text.find('\n', pos);
					if (nl == std::string_view::npos)
						nl = text.size();
					std::string_view seg = text.substr(pos, nl - pos);
					if (!seg.empty() && seg.back() == '\r')
						seg.remove_suffix(1u);
					pos = (nl < text.size()) ? (nl + 1u) : text.size();
					const size_t cpos = seg.find("\"\"\"");
					acc.push_back('\n');
					if (cpos != std::string_view::npos) {
						acc.append(seg.data(), cpos);
						closed = true;
						break;
					}
					acc.append(seg.data(), seg.size());
				}
				if (!closed)
					return reject(err, "unterminated triple-quoted string in modelfile");
				dst = std::move(acc);
				return 0;
			}
			dst = unquote_modelfile_value(rest);
			return 0;
		};

		if (kw == "FROM") {
			if (rest.empty())
				return reject(err, "FROM directive in modelfile requires a model name");
			out.from = unquote_modelfile_value(rest);
		} else if (kw == "SYSTEM") {
			if (read_maybe_triple_quoted(out.system) != 0)
				return -EINVAL;
		} else if (kw == "TEMPLATE") {
			if (read_maybe_triple_quoted(out.template_text) != 0)
				return -EINVAL;
		} else if (kw == "ADAPTER") {
			const std::string ad = unquote_modelfile_value(rest);
			if (ad.empty())
				return reject(err, "ADAPTER directive in modelfile requires a name");
			if (out.adapters.size() >= kMaxCreateAdapters)
				return reject(err, "too many ADAPTER directives in modelfile");
			out.adapters.push_back(ad);
		} else if (kw == "PARAMETER") {
			size_t k_end = 0u;
			while (k_end < rest.size() &&
			       !std::isspace(static_cast<unsigned char>(rest[k_end])))
				++k_end;
			const std::string pkey(rest.substr(0u, k_end));
			const std::string pval(trim_ascii_sv(rest.substr(k_end)));
			if (apply_modelfile_parameter(pkey, pval, out, err) != 0)
				return -EINVAL;
		} else if (kw == "LICENSE" || kw == "MESSAGE") {
			std::string ignored;
			if (read_maybe_triple_quoted(ignored) != 0)
				return -EINVAL;
		}
	}
	return 0;
}

void add_timings(JsonValue &o, const OllamaChunk &c)
{
	o["done_reason"] = c.done_reason;
	o["total_duration"] = c.timings.total_duration;
	o["load_duration"] = c.timings.load_duration;
	o["prompt_eval_count"] = c.timings.prompt_eval_count;
	o["prompt_eval_duration"] = c.timings.prompt_eval_duration;
	o["eval_count"] = c.timings.eval_count;
	o["eval_duration"] = c.timings.eval_duration;
}

} /* namespace */

int parse_ollama_keep_alive(const JsonValue &val, OllamaKeepAlive &out, std::string &err)
{
	out = OllamaKeepAlive{};
	if (val.is_null())
		return 0;
	if (val.is_number()) {
		const double d = val.as_double();
		if (!std::isfinite(d))
			return reject(err, "'keep_alive' must be a finite number or duration string");
		out.present = true;
		if (d < 0.0) {
			out.indefinite = true;
			return 0;
		}
		if (d == 0.0) {
			out.unload_now = true;
			return 0;
		}
		if (d > kMaxKeepAliveSec)
			return reject(err, "'keep_alive' exceeds maximum allowed duration (365d)");
		const double ceiled = std::ceil(d);
		out.duration_sec = static_cast<uint32_t>(std::max(1.0, ceiled));
		return 0;
	}
	if (!val.is_string())
		return reject(err, "'keep_alive' must be a number or duration string");

	std::string_view sv = trim_ascii_sv(val.as_string());
	if (sv.empty())
		return reject(err, "'keep_alive' duration string must not be empty");

	bool neg = false;
	if (sv.front() == '-') {
		neg = true;
		sv.remove_prefix(1u);
	} else if (sv.front() == '+') {
		sv.remove_prefix(1u);
	}
	if (sv.empty())
		return reject(err, "'keep_alive' duration string is malformed");

	double total_sec = 0.0;
	size_t idx = 0u;
	size_t parts = 0u;
	bool saw_unit = false;
	while (idx < sv.size()) {
		const size_t num_start = idx;
		bool saw_digit = false;
		bool saw_dot = false;
		while (idx < sv.size()) {
			const char c = sv[idx];
			if (c >= '0' && c <= '9') {
				saw_digit = true;
				++idx;
			} else if (c == '.' && !saw_dot) {
				saw_dot = true;
				++idx;
			} else {
				break;
			}
		}
		if (!saw_digit)
			return reject(err, "'keep_alive' duration string is malformed");

		const std::string num_str(sv.substr(num_start, idx - num_start));
		char *endp = nullptr;
		errno = 0;
		const double num = std::strtod(num_str.c_str(), &endp);
		if (errno != 0 || !endp || *endp != '\0' || !std::isfinite(num))
			return reject(err, "'keep_alive' duration number overflow");

		const size_t unit_start = idx;
		while (idx < sv.size() && std::isalpha(static_cast<unsigned char>(sv[idx])))
			++idx;
		const std::string_view unit = sv.substr(unit_start, idx - unit_start);

		double mult = 1.0;
		if (unit.empty()) {
			if (parts > 0u || idx < sv.size())
				return reject(err, "'keep_alive' duration string is malformed");
		} else {
			saw_unit = true;
			if (unit == "h")
				mult = 3600.0;
			else if (unit == "m")
				mult = 60.0;
			else if (unit == "s")
				mult = 1.0;
			else if (unit == "ms")
				mult = 1e-3;
			else if (unit == "us")
				mult = 1e-6;
			else if (unit == "ns")
				mult = 1e-9;
			else
				return reject(err, "unsupported unit in 'keep_alive' duration");
		}
		total_sec += num * mult;
		if (!std::isfinite(total_sec) || (!neg && total_sec > kMaxKeepAliveSec))
			return reject(err, "'keep_alive' exceeds maximum allowed duration (365d)");
		++parts;
		if (!saw_unit)
			break;
	}
	if (idx != sv.size() || parts == 0u)
		return reject(err, "'keep_alive' duration string is malformed");

	out.present = true;
	if (total_sec == 0.0) {
		out.unload_now = true;
		return 0;
	}
	if (neg) {
		out.indefinite = true;
		return 0;
	}
	const double ceiled = std::ceil(total_sec);
	if (ceiled > kMaxKeepAliveSec)
		return reject(err, "'keep_alive' exceeds maximum allowed duration (365d)");
	out.duration_sec = static_cast<uint32_t>(std::max(1.0, ceiled));
	return 0;
}

int parse_ollama_chat_request(const JsonValue &body, OllamaChatRequest &out, std::string &err,
                              const MediaLoadOptions *media_opt, size_t max_images)
{
	out = OllamaChatRequest{};
	if (!body.is_object())
		return reject(err, "request body must be a JSON object");
	MediaSink media{media_opt, max_images, out.images, out.image_details};
	if (parse_model(body, out.model, err) != 0 ||
	    parse_messages(body.find("messages"), out.messages, media, err) != 0 ||
	    parse_request_tools(body.find("tools"), out.tools, out.chat_tools, err) != 0 ||
	    parse_format(body.find("format"), out.format, err) != 0 ||
	    parse_think(body.find("think"), out.think, err) != 0 ||
	    parse_optional_keep_alive(body, out.keep_alive, err) != 0 ||
	    parse_stream(body, out.stream, err) != 0 ||
	    parse_options(body.find("options"), out.options, err) != 0)
		return -EINVAL;
	out.is_lifecycle_only = out.messages.empty();
	return 0;
}

int parse_ollama_generate_request(const JsonValue &body, OllamaGenerateRequest &out,
                                  std::string &err, const MediaLoadOptions *media_opt,
                                  size_t max_images)
{
	out = OllamaGenerateRequest{};
	if (!body.is_object())
		return reject(err, "request body must be a JSON object");
	if (parse_model(body, out.model, err) != 0)
		return -EINVAL;
	if (const JsonValue *p = member(body, "prompt")) {
		if (!p->is_string())
			return reject(err, "'prompt' must be a string");
		out.prompt = p->as_string();
	}
	if (const JsonValue *s = member(body, "system")) {
		if (!s->is_string())
			return reject(err, "'system' must be a string");
		out.system = s->as_string();
	}
	if (const JsonValue *r = member(body, "raw")) {
		if (!r->is_bool())
			return reject(err, "'raw' must be a boolean");
		out.raw = r->as_bool(false);
	}
	if (const JsonValue *im = member(body, "images");
	    im && !(im->is_array() && im->as_array().empty())) {
		if (!media_opt)
			return reject(err, "'images' is not supported (this server has no image input)");
		if (!im->is_array())
			return reject(err, "'images' must be an array");
		MediaSink media{media_opt, max_images, out.images, out.image_details};
		if (decode_images(*im, "images", media, err) != 0)
			return -EINVAL;
	}
	if (parse_format(body.find("format"), out.format, err) != 0 ||
	    parse_think(body.find("think"), out.think, err) != 0 ||
	    parse_optional_keep_alive(body, out.keep_alive, err) != 0 ||
	    parse_stream(body, out.stream, err) != 0 ||
	    parse_options(body.find("options"), out.options, err) != 0)
		return -EINVAL;
	out.is_lifecycle_only = out.prompt.empty() && out.images.empty();
	return 0;
}

int parse_ollama_embed_request(const JsonValue &body, bool legacy_single, OllamaEmbedRequest &out,
                               std::string &err)
{
	out = OllamaEmbedRequest{};
	if (!body.is_object())
		return reject(err, "request body must be a JSON object");
	if (parse_model(body, out.model, err) != 0)
		return -EINVAL;
	if (legacy_single) {
		const JsonValue *p = member(body, "prompt");
		if (p && !p->is_string())
			return reject(err, "'prompt' must be a string");
		if (p && !p->as_string().empty())
			out.inputs.push_back(p->as_string());
	} else if (const JsonValue *in = member(body, "input")) {
		if (in->is_string()) {
			if (!in->as_string().empty())
				out.inputs.push_back(in->as_string());
		} else if (in->is_array()) {
			for (const JsonValue &el : in->as_array()) {
				if (!el.is_string())
					return reject(
						err,
						"'input' must be a string or an array of strings");
				if (el.as_string().empty())
					return reject(err,
					              "'input' must not contain empty strings");
				out.inputs.push_back(el.as_string());
			}
		} else {
			return reject(err, "'input' must be a string or an array of strings");
		}
	}
	if (const JsonValue *t = member(body, "truncate")) {
		if (!t->is_bool())
			return reject(err, "'truncate' must be a boolean");
		out.truncate = t->as_bool(true);
	}
	if (const JsonValue *d = member(body, "dimensions")) {
		int64_t n = 0;
		if (!as_integer(*d, n) || n < 1)
			return reject(err, "'dimensions' must be a positive integer");
		out.dimensions = n;
	}
	if (parse_optional_keep_alive(body, out.keep_alive, err) != 0)
		return -EINVAL;
	return 0;
}

bool parse_ollama_show_request(const JsonValue &body, std::string &model, std::string &err)
{
	if (!body.is_object()) {
		model.clear();
		err = "request body must be a JSON object";
		return false;
	}
	return parse_required_model_or_name(body, model, err) == 0;
}

int parse_ollama_pull_request(const JsonValue &body, OllamaPullRequest &out, std::string &err)
{
	out = OllamaPullRequest{};
	if (!body.is_object())
		return reject(err, "request body must be a JSON object");
	if (parse_required_model_or_name(body, out.model, err) != 0)
		return -EINVAL;
	if (parse_stream(body, out.stream, err) != 0)
		return -EINVAL;
	if (const JsonValue *ins = member(body, "insecure")) {
		if (!ins->is_bool())
			return reject(err, "'insecure' must be a boolean");
	}
	return 0;
}

int parse_ollama_delete_request(const JsonValue &body, OllamaDeleteRequest &out, std::string &err)
{
	out = OllamaDeleteRequest{};
	if (!body.is_object())
		return reject(err, "request body must be a JSON object");
	return parse_required_model_or_name(body, out.model, err);
}

int parse_ollama_copy_request(const JsonValue &body, OllamaCopyRequest &out, std::string &err)
{
	out = OllamaCopyRequest{};
	if (!body.is_object())
		return reject(err, "request body must be a JSON object");
	const JsonValue *src = member(body, "source");
	if (!src || !src->is_string() || src->as_string().empty())
		return reject(err, "'source' must be a non-empty string");
	const JsonValue *dst = member(body, "destination");
	if (!dst || !dst->is_string() || dst->as_string().empty())
		return reject(err, "'destination' must be a non-empty string");
	out.source = src->as_string();
	out.destination = dst->as_string();
	return 0;
}

int parse_ollama_create_request(const JsonValue &body, OllamaCreateRequest &out, std::string &err)
{
	out = OllamaCreateRequest{};
	if (!body.is_object())
		return reject(err, "request body must be a JSON object");
	if (parse_required_model_or_name(body, out.model, err) != 0)
		return -EINVAL;
	if (parse_stream(body, out.stream, err) != 0)
		return -EINVAL;

	/* Parse legacy modelfile first so explicit structured JSON fields take precedence. */
	if (const JsonValue *mf = member(body, "modelfile")) {
		if (!mf->is_string())
			return reject(err, "'modelfile' must be a string");
		if (parse_modelfile_text(mf->as_string(), out, err) != 0)
			return -EINVAL;
	}
	if (const JsonValue *fr = member(body, "from")) {
		if (!fr->is_string() || fr->as_string().empty())
			return reject(err, "'from' must be a non-empty string");
		out.from = fr->as_string();
	}
	if (const JsonValue *sys = member(body, "system")) {
		if (!sys->is_string())
			return reject(err, "'system' must be a string");
		out.system = sys->as_string();
	}
	if (const JsonValue *tpl = member(body, "template")) {
		if (!tpl->is_string())
			return reject(err, "'template' must be a string");
		out.template_text = tpl->as_string();
	}
	if (const JsonValue *params = member(body, "parameters")) {
		if (!params->is_object())
			return reject(err, "'parameters' must be an object");
		if (parse_options(params, out.options, err) != 0)
			return -EINVAL;
		if (const JsonValue *th = member(*params, "think")) {
			OllamaThink ot;
			if (parse_think(th, ot, err) != 0)
				return -EINVAL;
			out.enable_thinking = ot.enabled;
			out.reasoning_effort = ot.effort;
		}
	}
	if (const JsonValue *ads = member(body, "adapters")) {
		out.adapters.clear();
		if (ads->is_string()) {
			if (ads->as_string().empty())
				return reject(err, "'adapters' entry must not be empty");
			out.adapters.push_back(ads->as_string());
		} else if (ads->is_array()) {
			if (ads->as_array().size() > kMaxCreateAdapters)
				return reject(err, "'adapters' accepts at most " +
				                           std::to_string(kMaxCreateAdapters) + " entries");
			for (const JsonValue &el : ads->as_array()) {
				if (!el.is_string() || el.as_string().empty())
					return reject(err, "'adapters' entries must be non-empty strings");
				out.adapters.push_back(el.as_string());
			}
		} else if (ads->is_object()) {
			if (ads->as_object().size() > kMaxCreateAdapters)
				return reject(err, "'adapters' accepts at most " +
				                           std::to_string(kMaxCreateAdapters) + " entries");
			for (const auto &kv : ads->as_object()) {
				if (kv.first.empty())
					return reject(err, "'adapters' keys must not be empty");
				out.adapters.push_back(kv.first);
			}
		} else {
			return reject(err, "'adapters' must be a string, array of strings, or object");
		}
	}
	if (out.from.empty())
		return reject(err, "'from' is required");
	return 0;
}

std::string format_ollama_status(const std::string &status)
{
	JsonValue o = JsonValue::make_object();
	o["status"] = status;
	return json_stringify(o);
}

std::string format_ollama_pull_status(const std::string &status,
                                      const std::string &digest,
                                      uint64_t total,
                                      uint64_t completed)
{
	JsonValue o = JsonValue::make_object();
	o["status"] = status;
	if (!digest.empty())
		o["digest"] = digest;
	if (total > 0u) {
		o["total"] = static_cast<int64_t>(total);
		o["completed"] = static_cast<int64_t>(completed);
	}
	return json_stringify(o);
}

std::string format_ollama_error(const std::string &msg)
{
	JsonValue o = JsonValue::make_object();
	o["error"] = msg;
	return json_stringify(o);
}

std::string format_ollama_version(const std::string &ver)
{
	JsonValue o = JsonValue::make_object();
	o["version"] = ver;
	return json_stringify(o);
}

std::string format_ollama_tags(const std::vector<OllamaModelEntry> &models)
{
	JsonValue arr = JsonValue::make_array();
	for (const OllamaModelEntry &m : models)
		arr.push_back(model_entry_json(m, /*ps=*/false));
	JsonValue o = JsonValue::make_object();
	o["models"] = std::move(arr);
	return json_stringify(o);
}

std::string format_ollama_ps(const std::vector<OllamaModelEntry> &models)
{
	JsonValue arr = JsonValue::make_array();
	for (const OllamaModelEntry &m : models)
		arr.push_back(model_entry_json(m, /*ps=*/true));
	JsonValue o = JsonValue::make_object();
	o["models"] = std::move(arr);
	return json_stringify(o);
}

std::string format_ollama_show(const OllamaShowInfo &info)
{
	JsonValue o = JsonValue::make_object();
	o["modelfile"] = info.modelfile;
	o["parameters"] = info.parameters;
	o["template"] = info.template_text;
	o["details"] = details_json(info.details);
	o["model_info"] = info.model_info;
	JsonValue caps = JsonValue::make_array();
	for (const std::string &c : info.capabilities)
		caps.push_back(c);
	o["capabilities"] = std::move(caps);
	if (!info.modified_at.empty())
		o["modified_at"] = info.modified_at;
	return json_stringify(o);
}

std::string format_ollama_timestamp(int64_t unix_ns)
{
	int64_t secs = unix_ns / kNsPerSec;
	int64_t frac = unix_ns % kNsPerSec;
	if (frac < 0) {
		frac += kNsPerSec;
		secs -= 1;
	}
	const std::time_t t = static_cast<std::time_t>(secs);
	std::tm tm{};
	gmtime_r(&t, &tm);
	char buf[64];
	std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02d.%09lldZ", tm.tm_year + 1900,
	              tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec,
	              static_cast<long long>(frac));
	return buf;
}

std::string format_ollama_chat_chunk(const OllamaChunk &c)
{
	JsonValue msg = JsonValue::make_object();
	msg["role"] = "assistant";
	msg["content"] = c.content;
	if (!c.thinking.empty())
		msg["thinking"] = c.thinking;
	if (!c.tool_calls.empty()) {
		JsonValue calls = JsonValue::make_array();
		for (const ParsedToolCall &tc : c.tool_calls) {
			JsonValue args = JsonValue::make_object();
			JsonParseOptions po;
			po.preserve_key_order = true;
			JsonValue parsed;
			if (json_parse(tc.arguments, parsed, nullptr, po) == 0 &&
			    parsed.is_object())
				args = std::move(parsed);
			JsonValue fn = JsonValue::make_object();
			fn["name"] = tc.name;
			fn["arguments"] = std::move(args);
			JsonValue call = JsonValue::make_object();
			call["function"] = std::move(fn);
			calls.push_back(std::move(call));
		}
		msg["tool_calls"] = std::move(calls);
	}
	JsonValue o = JsonValue::make_object();
	o["model"] = c.model;
	o["created_at"] = c.created_at;
	o["message"] = std::move(msg);
	o["done"] = c.done;
	if (c.done)
		add_timings(o, c);
	return json_stringify(o);
}

std::string format_ollama_generate_chunk(const OllamaChunk &c)
{
	JsonValue o = JsonValue::make_object();
	o["model"] = c.model;
	o["created_at"] = c.created_at;
	o["response"] = c.content;
	if (!c.thinking.empty())
		o["thinking"] = c.thinking;
	o["done"] = c.done;
	if (c.done)
		add_timings(o, c);
	return json_stringify(o);
}

std::string format_ollama_embed_response(const std::string &model,
                                         const std::vector<std::vector<float>> &embeddings,
                                         int64_t total_duration_ns, int64_t load_duration_ns,
                                         int64_t prompt_eval_count, bool legacy)
{
	auto append_vec = [](std::string &out, const std::vector<float> &v) {
		out.push_back('[');
		for (size_t k = 0u; k < v.size(); k++) {
			if (k != 0u)
				out.push_back(',');
			append_float(out, v[k]);
		}
		out.push_back(']');
	};
	std::string out;
	if (legacy) {
		out = R"({"embedding":)";
		append_vec(out, embeddings.empty() ? std::vector<float>() : embeddings.front());
		out.push_back('}');
		return out;
	}
	out = R"({"model":)";
	json_append_escaped(out, model);
	out += R"(,"embeddings":[)";
	for (size_t i = 0u; i < embeddings.size(); i++) {
		if (i != 0u)
			out.push_back(',');
		append_vec(out, embeddings[i]);
	}
	out += R"(],"total_duration":)" + std::to_string(total_duration_ns) +
	       R"(,"load_duration":)" + std::to_string(load_duration_ns) +
	       R"(,"prompt_eval_count":)" + std::to_string(prompt_eval_count) + "}";
	return out;
}

const char *ollama_default_version()
{
	return CINDER_VERSION_STRING;
}

} /* namespace cinder */
