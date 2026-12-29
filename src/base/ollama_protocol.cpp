/*
 * Cinder: engine/ollama_protocol.cpp
 *
 * Pure zero-dependency Ollama wire-protocol parsers and formatters shared by
 * `cinder-serve` and `cinder serve --router`.
 */
#include "base/ollama_protocol.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string_view>

namespace cinder
{

namespace
{

constexpr size_t  kMaxStopSequences          = 8u;
constexpr size_t  kMaxDryBreakers            = 64u;
constexpr size_t  kMaxDryBreakerBytes        = 64u;
constexpr int64_t kMaxDryAllowedLengthOllama = 256;
constexpr int64_t kMaxPenaltyWindow          = 4096;
constexpr int64_t kNsPerSec                  = 1000000000;
constexpr double  kMaxKeepAliveSec           = 31536000.0; /* 365 days */
constexpr size_t  kMaxCreateAdapters         = 16u;

int reject(std::string &err, std::string msg)
{
	err = std::move(msg);
	return -EINVAL;
}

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

const JsonValue *member(const JsonValue &obj, const char *key)
{
	const JsonValue *v = obj.find(key);
	return (v && !v->is_null()) ? v : nullptr;
}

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

int parse_stream_flag(const JsonValue &body, bool &stream, std::string &err)
{
	if (const JsonValue *v = member(body, "stream")) {
		if (!v->is_bool())
			return reject(err, "'stream' must be a boolean");
		stream = v->as_bool(true);
	}
	return 0;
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
	return parse_ollama_options(&obj, out.options, err);
}

int parse_modelfile_text(std::string_view text, OllamaCreateRequest &out, std::string &err)
{
	size_t pos = 0u;
	while (pos < text.size()) {
		while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t' ||
		                             text[pos] == '\r' || text[pos] == '\n'))
			++pos;
		if (pos >= text.size())
			break;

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
		} else if (kw == "LICENSE") {
			std::string ignored;
			if (read_maybe_triple_quoted(ignored) != 0)
				return -EINVAL;
		} else if (kw == "MESSAGE") {
			/* MESSAGE <role> <content> — strip the role token so triple-quoted bodies match. */
			size_t r_end = 0u;
			while (r_end < rest.size() &&
			       !std::isspace(static_cast<unsigned char>(rest[r_end])))
				++r_end;
			rest = trim_ascii_sv(rest.substr(r_end));
			std::string ignored;
			if (read_maybe_triple_quoted(ignored) != 0)
				return -EINVAL;
		}
	}
	return 0;
}

} /* namespace */

int parse_ollama_options(const JsonValue *opts_v, OllamaOptions &o, std::string &err)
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
	    number_option(j, "frequency_penalty", -2.0, 2.0, false, o.frequency_penalty, err) != 0 ||
	    number_option(j, "xtc_probability", 0.0, 1.0, false, o.xtc_probability, err) != 0 ||
	    number_option(j, "xtc_threshold", 0.0, 0.5, false, o.xtc_threshold, err) != 0 ||
	    number_option(j, "dry_multiplier", 0.0, 10.0, false, o.dry_multiplier, err) != 0 ||
	    number_option(j, "dry_base", 1.0, 10.0, false, o.dry_base, err) != 0)
		return -EINVAL;
	if (member(j, "presence_penalty") != nullptr)
		o.has_presence_penalty = true;
	if (member(j, "frequency_penalty") != nullptr)
		o.has_frequency_penalty = true;

	if (const JsonValue *v = member(j, "top_k")) {
		if (!as_integer(*v, n))
			return reject(err, "options.top_k must be an integer");
		o.top_k = static_cast<int32_t>(
			std::clamp<int64_t>(n, 0, std::numeric_limits<int32_t>::max()));
	}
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
			return reject(err, "options.dry_allowed_length must be an integer between 1 and " +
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
					return reject(err, "options.stop must be a string or an array of strings");
				if (!el.as_string().empty())
					o.stop.push_back(el.as_string());
			}
		} else {
			return reject(err, "options.stop must be a string or an array of strings");
		}
		if (o.stop.size() > kMaxStopSequences)
			return reject(err, "options.stop accepts at most " +
			                           std::to_string(kMaxStopSequences) + " sequences");
	}
	if (const JsonValue *v = member(j, "dry_sequence_breakers")) {
		if (!v->is_array())
			return reject(err, "options.dry_sequence_breakers must be an array of strings");
		if (v->as_array().size() > kMaxDryBreakers)
			return reject(err, "options.dry_sequence_breakers accepts at most " +
			                           std::to_string(kMaxDryBreakers) + " entries");
		for (const JsonValue &el : v->as_array()) {
			if (!el.is_string() || el.as_string().empty() ||
			    el.as_string().size() > kMaxDryBreakerBytes)
				return reject(err, "options.dry_sequence_breakers entries must be non-empty strings of at most " +
				                           std::to_string(kMaxDryBreakerBytes) + " bytes");
			o.dry_sequence_breakers.push_back(el.as_string());
		}
		o.has_dry_sequence_breakers = true;
	}
	return 0;
}

int parse_ollama_think(const JsonValue *v, OllamaThink &out, std::string &err)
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

		double mult = 1.0;
		const std::string_view tail = sv.substr(idx);
		if (tail.rfind("\xC2\xB5s", 0u) == 0u || tail.rfind("\xCE\xBCs", 0u) == 0u) {
			/* UTF-8 micro-sign (µs) or Greek small letter mu (μs), as formatted by Go durations. */
			saw_unit = true;
			mult = 1e-6;
			idx += 3u;
		} else {
			const size_t unit_start = idx;
			while (idx < sv.size() && std::isalpha(static_cast<unsigned char>(sv[idx])))
				++idx;
			const std::string_view unit = sv.substr(unit_start, idx - unit_start);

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

int parse_ollama_pull_request(const JsonValue &body, OllamaPullRequest &out, std::string &err)
{
	out = OllamaPullRequest{};
	if (!body.is_object())
		return reject(err, "request body must be a JSON object");
	if (parse_required_model_or_name(body, out.model, err) != 0)
		return -EINVAL;
	if (parse_stream_flag(body, out.stream, err) != 0)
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
	if (parse_stream_flag(body, out.stream, err) != 0)
		return -EINVAL;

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
		if (parse_ollama_options(params, out.options, err) != 0)
			return -EINVAL;
		if (const JsonValue *th = member(*params, "think")) {
			OllamaThink ot;
			if (parse_ollama_think(th, ot, err) != 0)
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

std::string format_ollama_error(const std::string &msg)
{
	JsonValue o = JsonValue::make_object();
	o["error"] = msg;
	return json_stringify(o);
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

} /* namespace cinder */
