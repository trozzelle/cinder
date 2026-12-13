/*
 * Cinder Track D3: engine/server_anthropic.cpp
 *
 * Anthropic Messages API translation for cinder-serve (see server_anthropic.h).
 */
#include "server_anthropic.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <limits>

namespace cinder {

namespace {

constexpr size_t kMaxStopSequences = 8u; /* the engine's stop-string cap, as on the OpenAI endpoints */
constexpr size_t kMaxTools         = 128u;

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

/* Text blocks of one message (or of `system`) are separate paragraphs. */
void append_block_text(std::string &dst, std::string_view text)
{
	if (text.empty())
		return;
	if (!dst.empty())
		dst.append("\n\n");
	dst.append(text);
}

bool valid_tool_name(const std::string &n)
{
	return !n.empty() && n.size() <= 64u && std::all_of(n.begin(), n.end(), [](char c) {
		       return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
	       });
}

/* Where decoded image / document blocks go; opt == nullptr: media blocks are unsupported. */
struct MediaSink {
	const MediaLoadOptions        *opt = nullptr;
	size_t                         max_images = 0u;
	std::vector<DecodedImage>     &images;
	std::vector<VisionDetailLevel> &details;
};

std::string index_of(const std::string &where, size_t i) { return where + "[" + std::to_string(i) + "]"; }

/* A content block: an object with a string `type`. */
int block_type(const JsonValue &b, const std::string &at, std::string &type, std::string &err)
{
	if (!b.is_object())
		return reject(err, at + ": must be an object");
	const JsonValue *t = b.find("type");
	if (!t || !t->is_string())
		return reject(err, at + ".type: Field required");
	type = t->as_string();
	return 0;
}

int unsupported_block(const std::string &at, const std::string &type, bool has_media, const std::string &role,
		      std::string &err)
{
	if (type == "image" || type == "document") {
		if (!has_media)
			return reject(err, at + ": " + type + " blocks require a vision-capable model (one loaded with an mmproj or embedded vision tensors)");
		return reject(err, at + ": " + type + " blocks are not supported in " + role + " messages");
	}
	return reject(err, at + ": unsupported content block type '" + type +
				   "' (only text, image, document, thinking, tool_use and tool_result blocks are supported)");
}

int text_of(const JsonValue &b, const std::string &at, std::string &out, std::string &err)
{
	const JsonValue *t = b.find("text");
	if (!t || !t->is_string())
		return reject(err, at + ".text: must be a string");
	append_block_text(out, t->as_string());
	return 0;
}

/* tool_result.content: absent, a string, or text blocks. */
int tool_result_text(const JsonValue &block, const std::string &at, std::string &out, std::string &err)
{
	out.clear();
	const JsonValue *c = block.find("content");
	if (!c || c->is_null())
		return 0;
	if (c->is_string()) {
		out = c->as_string();
		return 0;
	}
	if (!c->is_array())
		return reject(err, at + ".content: must be a string or an array of text blocks");
	for (size_t i = 0u; i < c->as_array().size(); i++) {
		const JsonValue &b = c->as_array()[i];
		const std::string cat = index_of(at + ".content", i);
		std::string type;
		if (block_type(b, cat, type, err) != 0)
			return -EINVAL;
		if (type != "text")
			return reject(err, cat + ": unsupported content block type '" + type + "' (only text blocks are supported)");
		if (text_of(b, cat, out, err) != 0)
			return -EINVAL;
	}
	return 0;
}

/* An optional cache_control object: {"type":"ephemeral"} with an optional ttl of "5m" or "1h". */
int check_cache_control(const JsonValue &holder, const std::string &at, bool &has, std::string &err)
{
	if (!holder.is_object())
		return 0;
	const JsonValue *cc = holder.find("cache_control");
	if (!cc || cc->is_null())
		return 0;
	if (!cc->is_object())
		return reject(err, at + ".cache_control: must be an object");
	const JsonValue *type = cc->find("type");
	if (!type || !type->is_string())
		return reject(err, at + ".cache_control.type: Field required");
	if (type->as_string() != "ephemeral")
		return reject(err, at + ".cache_control.type: unsupported type '" +
		                           type->as_string() + "' (only \"ephemeral\")");
	if (const JsonValue *ttl = cc->find("ttl"); ttl && !ttl->is_null()) {
		if (!ttl->is_string() || (ttl->as_string() != "5m" && ttl->as_string() != "1h"))
			return reject(err, at + ".cache_control.ttl: must be \"5m\" or \"1h\"");
	}
	has = true;
	return 0;
}

/* cache_control on every system block, message content block (tool_result content included) and tool. */
int check_cache_controls(const JsonValue &body, bool &has, std::string &err)
{
	auto scan_blocks = [&](const JsonValue &blocks, const std::string &where) -> int {
		if (!blocks.is_array())
			return 0;
		for (size_t i = 0u; i < blocks.as_array().size(); i++) {
			const JsonValue &b = blocks.as_array()[i];
			const std::string at = index_of(where, i);
			if (check_cache_control(b, at, has, err) != 0)
				return -EINVAL;
			if (const JsonValue *inner = b.is_object() ? b.find("content") : nullptr;
			    inner && inner->is_array()) {
				for (size_t k = 0u; k < inner->as_array().size(); k++) {
					if (check_cache_control(inner->as_array()[k],
					                        index_of(at + ".content", k), has,
					                        err) != 0)
						return -EINVAL;
				}
			}
		}
		return 0;
	};
	if (const JsonValue *sys = body.find("system"); sys && scan_blocks(*sys, "system") != 0)
		return -EINVAL;
	if (const JsonValue *msgs = body.find("messages"); msgs && msgs->is_array()) {
		for (size_t i = 0u; i < msgs->as_array().size(); i++) {
			const JsonValue &m = msgs->as_array()[i];
			if (const JsonValue *c = m.is_object() ? m.find("content") : nullptr;
			    c && scan_blocks(*c, index_of("messages", i) + ".content") != 0)
				return -EINVAL;
		}
	}
	if (const JsonValue *tools = body.find("tools"); tools && tools->is_array()) {
		for (size_t i = 0u; i < tools->as_array().size(); i++) {
			if (check_cache_control(tools->as_array()[i], index_of("tools", i), has,
			                        err) != 0)
				return -EINVAL;
		}
	}
	return 0;
}

/* An image or document block: source {type: base64, media_type, data} or {type: url, url}. */
int add_media_block(const JsonValue &b, const std::string &at, const std::string &type, MediaSink &media,
		    ChatMessage &user, std::string &err)
{
	const JsonValue *src = b.find("source");
	if (!src || !src->is_object())
		return reject(err, at + ".source: must be an object");
	const JsonValue *st = src->find("type");
	if (!st || !st->is_string())
		return reject(err, at + ".source.type: Field required");
	std::vector<DecodedImage> decoded;
	std::string               e;
	if (st->as_string() == "base64") {
		const JsonValue *mt = src->find("media_type"), *data = src->find("data");
		if (!mt || !mt->is_string())
			return reject(err, at + ".source.media_type: must be a string");
		if (!data || !data->is_string())
			return reject(err, at + ".source.data: must be a base64 string");
		std::vector<uint8_t> bytes;
		if (vision_decode_base64(data->as_string(), bytes, media.opt->max_raw_bytes, &e) != 0)
			return reject(err, at + ".source.data: " + (e.empty() ? std::string("invalid base64") : e));
		if (vision_decode_bytes(bytes.data(), bytes.size(), mt->as_string(), *media.opt, decoded, &e) != 0)
			return reject(err, at + ".source: " + (e.empty() ? std::string("cannot decode " + type) : e));
	} else if (st->as_string() == "url") {
		const JsonValue *url = src->find("url");
		if (!url || !url->is_string())
			return reject(err, at + ".source.url: must be a string");
		if (vision_load_media_uri(url->as_string(), *media.opt, decoded, &e, false) != 0)
			return reject(err, at + ".source.url: " + (e.empty() ? std::string("cannot load " + type) : e));
	} else {
		return reject(err, at + ".source.type: unsupported source type '" + st->as_string() +
					   "' (only base64 and url are supported)");
	}
	if (media.images.size() + decoded.size() > media.max_images)
		return reject(err, "too many images/pages in one request (at most " + std::to_string(media.max_images) + ")");
	if (!vision_decoded_pixels_within_budget(media.images, decoded))
		return reject(err, "total decoded image pixels in request exceed 64 MP limit");
	for (DecodedImage &im : decoded) {
		ChatContentPart part;
		part.kind        = ChatContentPart::Kind::Image;
		part.image_index = media.images.size();
		user.parts.push_back(std::move(part));
		media.images.push_back(std::move(im));
		media.details.push_back(VisionDetailLevel::Auto);
	}
	return 0;
}

int parse_user_blocks(const JsonValue &content, const std::string &where, std::vector<ChatMessage> &out,
		      MediaSink &media, std::string &err)
{
	std::vector<ChatMessage> tool_results;
	ChatMessage              user;
	user.role = "user";
	for (size_t i = 0u; i < content.as_array().size(); i++) {
		const JsonValue &b   = content.as_array()[i];
		const std::string at = index_of(where + ".content", i);
		std::string       type;
		if (block_type(b, at, type, err) != 0)
			return -EINVAL;
		if (type == "text") {
			if (text_of(b, at, user.content, err) != 0)
				return -EINVAL;
			ChatContentPart part;
			part.text = b.find("text")->as_string();
			user.parts.push_back(std::move(part));
		} else if ((type == "image" || type == "document") && media.opt) {
			if (add_media_block(b, at, type, media, user, err) != 0)
				return -EINVAL;
		} else if (type == "tool_result") {
			const JsonValue *id = b.find("tool_use_id");
			if (!id || !id->is_string())
				return reject(err, at + ".tool_use_id: must be a string");
			ChatMessage tm;
			tm.role         = "tool";
			tm.tool_call_id = id->as_string();
			if (tool_result_text(b, at, tm.content, err) != 0)
				return -EINVAL;
			tool_results.push_back(std::move(tm));
		} else if (type == "tool_use") {
			return reject(err, at + ": tool_use blocks are only allowed in assistant messages");
		} else {
			return unsupported_block(at, type, media.opt != nullptr, "user", err);
		}
	}
	/* The API puts tool_result blocks first; each is its own tool message, the remaining text the user's turn. */
	for (ChatMessage &tm : tool_results)
		out.push_back(std::move(tm));
	const bool has_image = std::any_of(user.parts.begin(), user.parts.end(), [](const ChatContentPart &p) {
		return p.kind == ChatContentPart::Kind::Image;
	});
	if (!has_image)
		user.parts.clear();
	if (tool_results.empty() || !user.content.empty() || has_image)
		out.push_back(std::move(user));
	return 0;
}

int parse_assistant_blocks(const JsonValue &content, const std::string &where, std::vector<ChatMessage> &out, bool has_media, std::string &err)
{
	ChatMessage am;
	am.role = "assistant";
	for (size_t i = 0u; i < content.as_array().size(); i++) {
		const JsonValue &b   = content.as_array()[i];
		const std::string at = index_of(where + ".content", i);
		std::string       type;
		if (block_type(b, at, type, err) != 0)
			return -EINVAL;
		if (type == "text") {
			if (text_of(b, at, am.content, err) != 0)
				return -EINVAL;
		} else if (type == "thinking") {
			const JsonValue *t = b.find("thinking");
			if (!t || !t->is_string())
				return reject(err, at + ".thinking: must be a string");
			append_block_text(am.reasoning_content, t->as_string());
		} else if (type == "redacted_thinking") {
			/* Opaque to every model but the one that produced it: nothing to render. */
		} else if (type == "tool_use") {
			const JsonValue *id = b.find("id"), *name = b.find("name"), *input = b.find("input");
			if (!id || !id->is_string() || id->as_string().empty())
				return reject(err, at + ".id: must be a non-empty string");
			if (!name || !name->is_string() || name->as_string().empty())
				return reject(err, at + ".name: must be a non-empty string");
			if (!input || !input->is_object())
				return reject(err, at + ".input: must be an object");
			ChatToolCall call;
			call.id        = id->as_string();
			call.name      = name->as_string();
			call.arguments = dump_compact(*input);
			am.tool_calls.push_back(std::move(call));
		} else if (type == "tool_result") {
			return reject(err, at + ": tool_result blocks are only allowed in user messages");
		} else {
			return unsupported_block(at, type, has_media, "assistant", err);
		}
	}
	out.push_back(std::move(am));
	return 0;
}

int parse_messages(const JsonValue &msgs, std::vector<ChatMessage> &out, MediaSink &media, std::string &err)
{
	for (size_t i = 0u; i < msgs.as_array().size(); i++) {
		const JsonValue &m     = msgs.as_array()[i];
		const std::string where = index_of("messages", i);
		if (!m.is_object())
			return reject(err, where + ": must be an object");
		const JsonValue *role = m.find("role");
		if (!role || !role->is_string() || (role->as_string() != "user" && role->as_string() != "assistant"))
			return reject(err, where + ".role: must be \"user\" or \"assistant\" (the system prompt goes in the top-level 'system' field)");
		const JsonValue *content = m.find("content");
		if (!content || content->is_null())
			return reject(err, where + ".content: Field required");
		const bool assistant = role->as_string() == "assistant";
		if (content->is_string()) {
			ChatMessage cm;
			cm.role    = role->as_string();
			cm.content = content->as_string();
			out.push_back(std::move(cm));
		} else if (content->is_array()) {
			if ((assistant ? parse_assistant_blocks(*content, where, out, media.opt != nullptr, err) : parse_user_blocks(*content, where, out, media, err)) != 0)
				return -EINVAL;
		} else {
			return reject(err, where + ".content: must be a string or an array of content blocks");
		}
	}
	return 0;
}

int parse_system(const JsonValue &sys, std::vector<ChatMessage> &out, std::string &err)
{
	std::string text;
	if (sys.is_string()) {
		text = sys.as_string();
	} else if (sys.is_array()) {
		for (size_t i = 0u; i < sys.as_array().size(); i++) {
			const JsonValue &b   = sys.as_array()[i];
			const std::string at = index_of("system", i);
			std::string       type;
			if (block_type(b, at, type, err) != 0)
				return -EINVAL;
			if (type != "text")
				return reject(err, at + ": unsupported content block type '" + type + "' (system accepts only text blocks)");
			if (text_of(b, at, text, err) != 0)
				return -EINVAL;
		}
	} else {
		return reject(err, "system: must be a string or an array of text blocks");
	}
	if (!text.empty()) {
		ChatMessage sm;
		sm.role    = "system";
		sm.content = std::move(text);
		out.push_back(std::move(sm));
	}
	return 0;
}

int parse_anthropic_tools(const JsonValue &tools, AnthropicParseResult &out, std::string &err)
{
	if (!tools.is_array())
		return reject(err, "tools: must be an array");
	if (tools.as_array().size() > kMaxTools)
		return reject(err, "tools: at most " + std::to_string(kMaxTools) + " tools are supported");
	out.chat_tools = JsonValue::make_array();
	for (size_t i = 0u; i < tools.as_array().size(); i++) {
		const JsonValue &t   = tools.as_array()[i];
		const std::string at = index_of("tools", i);
		if (!t.is_object())
			return reject(err, at + ": must be an object");
		if (const JsonValue *type = t.find("type"); type && !type->is_null()) {
			if (!type->is_string() || type->as_string() != "custom")
				return reject(err, at + ".type: unsupported tool type '" +
							   (type->is_string() ? type->as_string() : std::string("?")) +
							   "' (only custom tools with an input_schema are supported)");
		}
		const JsonValue *name = t.find("name");
		if (!name || !name->is_string() || !valid_tool_name(name->as_string()))
			return reject(err, at + ".name: must match ^[a-zA-Z0-9_-]{1,64}$");
		for (const ToolFunction &prev : out.tools) {
			if (prev.name == name->as_string())
				return reject(err, at + ".name: duplicate tool name '" + prev.name + "'");
		}
		const JsonValue *schema = t.find("input_schema");
		if (!schema || !schema->is_object())
			return reject(err, at + ".input_schema: must be a JSON schema object");
		ToolFunction tf;
		tf.name           = name->as_string();
		tf.parameters     = *schema;
		tf.has_parameters = true;
		JsonValue fn      = JsonValue::make_object();
		fn["name"]        = tf.name;
		if (const JsonValue *d = t.find("description"); d && !d->is_null()) {
			if (!d->is_string())
				return reject(err, at + ".description: must be a string");
			tf.description = d->as_string();
			fn["description"] = tf.description;
		}
		fn["parameters"]  = *schema;
		JsonValue entry   = JsonValue::make_object();
		entry["type"]     = "function";
		entry["function"] = std::move(fn);
		out.chat_tools.push_back(std::move(entry));
		out.tools.push_back(std::move(tf));
	}
	return 0;
}

int parse_anthropic_tool_choice(const JsonValue &choice, AnthropicParseResult &out, std::string &err)
{
	if (!choice.is_object())
		return reject(err, "tool_choice: must be an object");
	const JsonValue *type = choice.find("type");
	if (!type || !type->is_string())
		return reject(err, "tool_choice.type: Field required");
	const std::string &t = type->as_string();
	if (t == "auto") {
		out.tool_choice.mode = out.tools.empty() ? ToolChoiceMode::None : ToolChoiceMode::Auto;
	} else if (t == "none") {
		out.tool_choice.mode = ToolChoiceMode::None;
	} else if (t == "any" || t == "tool") {
		if (out.tools.empty())
			return reject(err, "tool_choice: type '" + t + "' needs a non-empty 'tools' array");
		if (t == "any") {
			out.tool_choice.mode = ToolChoiceMode::Required;
		} else {
			const JsonValue *name = choice.find("name");
			if (!name || !name->is_string())
				return reject(err, "tool_choice.name: must be a string when type is 'tool'");
			const bool known = std::any_of(out.tools.begin(), out.tools.end(),
						       [&](const ToolFunction &f) { return f.name == name->as_string(); });
			if (!known)
				return reject(err, "tool_choice: unknown tool '" + name->as_string() + "'");
			out.tool_choice.mode = ToolChoiceMode::Function;
			out.tool_choice.name = name->as_string();
		}
	} else {
		return reject(err, "tool_choice.type: must be auto, any, none or tool");
	}
	if (const JsonValue *dp = choice.find("disable_parallel_tool_use"); dp && !dp->is_null()) {
		if (!dp->is_bool())
			return reject(err, "tool_choice.disable_parallel_tool_use: must be a boolean");
		out.parallel_tool_calls = !dp->as_bool(false);
	}
	return 0;
}

int parse_thinking(const JsonValue &thinking, AnthropicParseResult &out, std::string &err)
{
	const JsonValue *type = thinking.is_object() ? thinking.find("type") : nullptr;
	if (!type || !type->is_string())
		return reject(err, "thinking: must be an object with a string 'type'");
	const std::string &t = type->as_string();
	if (t != "enabled" && t != "disabled" && t != "adaptive")
		return reject(err, "thinking.type: must be enabled, disabled or adaptive");
	if (const JsonValue *b = thinking.find("budget_tokens"); b && !b->is_null()) {
		int64_t v = 0;
		if (!as_integer(*b, v) || v < 0)
			return reject(err, "thinking.budget_tokens: must be a non-negative integer");
		if (t != "disabled")
			out.thinking_budget_tokens = static_cast<int32_t>(
				std::min<int64_t>(v, std::numeric_limits<int32_t>::max()));
	}
	out.enable_thinking = t != "disabled";
	return 0;
}

int parse_sampling(const JsonValue &body, AnthropicParseResult &out, std::string &err)
{
	if (const JsonValue *t = body.find("temperature"); t && !t->is_null()) {
		if (!t->is_number() || !(t->as_double() >= 0.0 && t->as_double() <= 2.0))
			return reject(err, "temperature: must be a number between 0 and 2");
		out.temperature = static_cast<float>(t->as_double());
	}
	if (const JsonValue *p = body.find("top_p"); p && !p->is_null()) {
		if (!p->is_number() || !(p->as_double() >= 0.0 && p->as_double() <= 1.0))
			return reject(err, "top_p: must be a number between 0 and 1");
		out.top_p = static_cast<float>(std::max(p->as_double(), 0.01)); /* the engine's smallest nucleus */
	}
	if (const JsonValue *k = body.find("top_k"); k && !k->is_null()) {
		int64_t v = 0;
		if (!as_integer(*k, v) || v < 0)
			return reject(err, "top_k: must be a non-negative integer");
		out.top_k = static_cast<int32_t>(std::min<int64_t>(v, std::numeric_limits<int32_t>::max()));
	}
	if (const JsonValue *m = body.find("min_p"); m && !m->is_null()) {
		if (!m->is_number() || !(m->as_double() >= 0.0 && m->as_double() <= 1.0))
			return reject(err, "min_p: must be a number between 0 and 1");
		out.min_p = static_cast<float>(m->as_double());
	}
	if (const JsonValue *r = body.find("repeat_penalty"); r && !r->is_null()) {
		if (!r->is_number() || !(r->as_double() > 0.0 && r->as_double() <= 10.0))
			return reject(
				err,
				"repeat_penalty: must be a number greater than 0 and at most 10");
		out.repeat_penalty = static_cast<float>(r->as_double());
	}
	if (const JsonValue *s = body.find("stop_sequences"); s && !s->is_null()) {
		if (!s->is_array())
			return reject(err, "stop_sequences: must be an array of strings");
		if (s->as_array().size() > kMaxStopSequences)
			return reject(err, "stop_sequences: at most " + std::to_string(kMaxStopSequences) + " entries are supported");
		for (size_t i = 0u; i < s->as_array().size(); i++) {
			const JsonValue &e = s->as_array()[i];
			if (!e.is_string() || e.as_string().empty())
				return reject(err, index_of("stop_sequences", i) + ": must be a non-empty string");
			out.stop_sequences.push_back(e.as_string());
		}
	}
	if (const JsonValue *s = body.find("stream"); s && !s->is_null()) {
		if (!s->is_bool())
			return reject(err, "stream: must be a boolean");
		out.stream = s->as_bool(false);
	}
	return 0;
}

std::string random_hex24() { return make_tool_call_id().substr(5u); }

/* ---- JSON and SSE building ---- */

JsonValue usage_json(const AnthropicUsage &u)
{
	JsonValue o                     = JsonValue::make_object();
	o["input_tokens"]                = static_cast<int64_t>(u.input_tokens);
	o["cache_creation_input_tokens"] = static_cast<int64_t>(u.cache_creation_input_tokens);
	o["cache_read_input_tokens"]     = static_cast<int64_t>(u.cache_read_input_tokens);
	o["output_tokens"]               = static_cast<int64_t>(u.output_tokens);
	return o;
}

/* A tool call's arguments as the `input` object (key order kept); anything but an object becomes {}. */
JsonValue tool_input_json(const std::string &text)
{
	JsonValue        v;
	JsonParseOptions po;
	po.preserve_key_order = true;
	if (json_parse(text, v, nullptr, po) != 0 || !v.is_object())
		return JsonValue::make_object();
	return v;
}

/* The same input as the compact JSON text a streamed block carries: the object, or {} when the arguments are not one. */
std::string tool_input_text(const std::string &text)
{
	return dump_compact(tool_input_json(text));
}

/* A finished content block. */
JsonValue block_json(const AnthropicBlock &b)
{
	JsonValue o = JsonValue::make_object();
	switch (b.kind) {
	case AnthropicBlock::Kind::Thinking:
		o["type"]      = "thinking";
		o["thinking"]  = b.text;
		o["signature"] = "";
		break;
	case AnthropicBlock::Kind::Text:
		o["type"] = "text";
		o["text"] = b.text;
		break;
	case AnthropicBlock::Kind::ToolUse:
		o["type"]  = "tool_use";
		o["id"]    = b.id;
		o["name"]  = b.name;
		o["input"] = tool_input_json(b.input);
		break;
	}
	return o;
}

/* The block as content_block_start announces it: empty, its content follows in deltas. */
JsonValue block_start_json(const AnthropicBlock &b)
{
	JsonValue o = JsonValue::make_object();
	switch (b.kind) {
	case AnthropicBlock::Kind::Thinking:
		o["type"]      = "thinking";
		o["thinking"]  = "";
		o["signature"] = "";
		break;
	case AnthropicBlock::Kind::Text:
		o["type"] = "text";
		o["text"] = "";
		break;
	case AnthropicBlock::Kind::ToolUse:
		o["type"]  = "tool_use";
		o["id"]    = b.id;
		o["name"]  = b.name;
		o["input"] = JsonValue::make_object();
		break;
	}
	return o;
}

JsonValue message_json(const std::string &id, const std::string &model, JsonValue content)
{
	JsonValue m = JsonValue::make_object();
	m["id"]      = id;
	m["type"]    = "message";
	m["role"]    = "assistant";
	m["content"] = std::move(content);
	m["model"]   = model;
	return m;
}

JsonValue stop_fields(JsonValue o, const char *stop_reason, const std::string &stop_sequence)
{
	o["stop_reason"]   = stop_reason ? JsonValue(stop_reason) : JsonValue(nullptr);
	o["stop_sequence"] = stop_sequence.empty() ? JsonValue(nullptr) : JsonValue(stop_sequence);
	return o;
}

/* "event: <type>\ndata: {"type":<type>, <fields>}\n\n" */
std::string sse_frame(const char *event, const JsonValue &fields)
{
	JsonValue data = JsonValue::make_object();
	data["type"]   = event;
	for (const std::string *k : fields.ordered_keys())
		data[*k] = *fields.find(*k);
	std::string out = "event: ";
	out += event;
	out += "\ndata: ";
	out += dump_compact(data);
	out += "\n\n";
	return out;
}

JsonValue delta_json(const AnthropicBlock &b, std::string_view piece)
{
	JsonValue d = JsonValue::make_object();
	switch (b.kind) {
	case AnthropicBlock::Kind::Thinking:
		d["type"]     = "thinking_delta";
		d["thinking"] = std::string(piece);
		break;
	case AnthropicBlock::Kind::Text:
		d["type"] = "text_delta";
		d["text"] = std::string(piece);
		break;
	case AnthropicBlock::Kind::ToolUse:
		d["type"]         = "input_json_delta";
		d["partial_json"] = std::string(piece);
		break;
	}
	return d;
}

std::string block_start_frame(size_t index, const AnthropicBlock &b)
{
	JsonValue o       = JsonValue::make_object();
	o["index"]         = static_cast<int64_t>(index);
	o["content_block"] = block_start_json(b);
	return sse_frame("content_block_start", o);
}

std::string block_delta_frame(size_t index, const AnthropicBlock &b, std::string_view piece)
{
	JsonValue o = JsonValue::make_object();
	o["index"]  = static_cast<int64_t>(index);
	o["delta"]  = delta_json(b, piece);
	return sse_frame("content_block_delta", o);
}

std::string block_stop_frame(size_t index)
{
	JsonValue o = JsonValue::make_object();
	o["index"]  = static_cast<int64_t>(index);
	return sse_frame("content_block_stop", o);
}

int parse_request(const JsonValue &body, AnthropicParseResult &out, std::string &err,
                  bool require_max_tokens, const MediaLoadOptions *media_opt, size_t max_images)
{
	out = AnthropicParseResult{};
	err.clear();
	if (!body.is_object())
		return reject(err, "request body must be a JSON object");

	const JsonValue *model = body.find("model");
	if (!model || !model->is_string() || model->as_string().empty())
		return reject(err, "model: must be a non-empty string");

	const JsonValue *mt = body.find("max_tokens");
	if (!mt || mt->is_null()) {
		if (require_max_tokens)
			return reject(err, "max_tokens: Field required");
	} else {
		int64_t max_tokens = 0;
		if (!as_integer(*mt, max_tokens) || max_tokens < 1)
			return reject(err, "max_tokens: must be a positive integer");
		out.max_tokens = static_cast<uint32_t>(
			std::min<int64_t>(max_tokens, std::numeric_limits<int32_t>::max()));
	}

	if (const JsonValue *sys = body.find("system"); sys && !sys->is_null()) {
		if (parse_system(*sys, out.messages, err) != 0)
			return -EINVAL;
	}
	const JsonValue *msgs = body.find("messages");
	if (!msgs || msgs->is_null())
		return reject(err, "messages: Field required");
	if (!msgs->is_array() || msgs->as_array().empty())
		return reject(err, "messages: must be a non-empty array");
	MediaSink media{media_opt, max_images, out.images, out.image_details};
	if (parse_messages(*msgs, out.messages, media, err) != 0)
		return -EINVAL;
	if (out.messages.back().role == "assistant")
		return reject(err, "messages: the last message must have role \"user\" (assistant response prefill is not supported)");

	if (const JsonValue *tools = body.find("tools"); tools && !tools->is_null()) {
		if (parse_anthropic_tools(*tools, out, err) != 0)
			return -EINVAL;
	}
	out.tool_choice.mode = out.tools.empty() ? ToolChoiceMode::None : ToolChoiceMode::Auto;
	if (const JsonValue *tc = body.find("tool_choice"); tc && !tc->is_null()) {
		if (parse_anthropic_tool_choice(*tc, out, err) != 0)
			return -EINVAL;
	}
	if (const JsonValue *th = body.find("thinking"); th && !th->is_null()) {
		if (parse_thinking(*th, out, err) != 0)
			return -EINVAL;
	}
	if (parse_sampling(body, out, err) != 0)
		return -EINVAL;
	return check_cache_controls(body, out.has_cache_control, err);
}

} /* namespace */

int parse_anthropic_messages_request(const JsonValue &body, AnthropicParseResult &out,
                                     std::string &err, const MediaLoadOptions *media, size_t max_images)
{
	return parse_request(body, out, err, /*require_max_tokens=*/true, media, max_images);
}

int parse_anthropic_count_tokens_request(const JsonValue &body, AnthropicParseResult &out,
                                         std::string &err, const MediaLoadOptions *media,
                                         size_t max_images)
{
	return parse_request(body, out, err, /*require_max_tokens=*/false, media, max_images);
}

std::string format_anthropic_error(const std::string &type, const std::string &msg)
{
	JsonValue inner = JsonValue::make_object();
	inner["type"]    = type;
	inner["message"] = msg;
	JsonValue root  = JsonValue::make_object();
	root["type"]    = "error";
	root["error"]   = std::move(inner);
	return dump_compact(root);
}

const char *anthropic_error_type_for_status(int http_status)
{
	switch (http_status) {
	case 400:
	case 405: return "invalid_request_error";
	case 401: return "authentication_error";
	case 403: return "permission_error";
	case 404: return "not_found_error";
	case 413: return "request_too_large";
	case 429: return "rate_limit_error";
	case 503:
	case 529: return "overloaded_error";
	default:  return "api_error";
	}
}

std::string make_anthropic_message_id() { return "msg_" + random_hex24(); }

std::string make_anthropic_tool_use_id() { return "toolu_" + random_hex24(); }

const char *anthropic_stop_reason(bool hit_length, bool stopped_by_sequence, bool has_tool_calls)
{
	if (hit_length)
		return "max_tokens";
	if (has_tool_calls)
		return "tool_use";
	return stopped_by_sequence ? "stop_sequence" : "end_turn";
}

AnthropicUsage anthropic_usage(uint32_t prompt_tokens, uint32_t cached_prompt_tokens,
                               uint32_t cache_created_tokens, uint32_t generated_tokens)
{
	AnthropicUsage u;
	u.cache_read_input_tokens = std::min(cached_prompt_tokens, prompt_tokens);
	u.cache_creation_input_tokens =
		std::min(cache_created_tokens, prompt_tokens - u.cache_read_input_tokens);
	u.input_tokens = prompt_tokens - u.cache_read_input_tokens - u.cache_creation_input_tokens;
	u.output_tokens           = generated_tokens;
	return u;
}

std::string format_anthropic_message_response(const std::string &id,
					      const std::string &model,
					      const std::vector<AnthropicBlock> &content,
					      const char *stop_reason,
					      const std::string &stop_sequence,
					      const AnthropicUsage &usage)
{
	JsonValue blocks = JsonValue::make_array();
	for (const AnthropicBlock &b : content)
		blocks.push_back(block_json(b));
	JsonValue m = stop_fields(message_json(id, model, std::move(blocks)), stop_reason, stop_sequence);
	m["usage"]  = usage_json(usage);
	return dump_compact(m);
}

AnthropicMessageBuilder::AnthropicMessageBuilder(std::string id, std::string model, bool stream, uint32_t prompt_tokens)
	: id_(std::move(id)), model_(std::move(model)), stream_(stream), prompt_tokens_(prompt_tokens)
{
}

std::string AnthropicMessageBuilder::start()
{
	if (!stream_ || started_)
		return {};
	started_ = true;
	/* Only the prompt size is known yet; message_delta reports the final split into input and cache reads. */
	AnthropicUsage u;
	u.input_tokens = prompt_tokens_;
	JsonValue msg  = stop_fields(message_json(id_, model_, JsonValue::make_array()), nullptr, std::string());
	msg["usage"]   = usage_json(u);
	JsonValue o    = JsonValue::make_object();
	o["message"]   = std::move(msg);
	return sse_frame("message_start", o);
}

std::string AnthropicMessageBuilder::close_open()
{
	if (!open_)
		return {};
	open_ = false;
	return stream_ ? block_stop_frame(blocks_.size() - 1u) : std::string();
}

std::string AnthropicMessageBuilder::add_run(AnthropicBlock::Kind kind, std::string_view text)
{
	if (text.empty())
		return {};
	std::string out = start();
	if (!open_ || blocks_.back().kind != kind) {
		out += close_open();
		AnthropicBlock b;
		b.kind = kind;
		blocks_.push_back(std::move(b));
		open_ = true;
		if (stream_)
			out += block_start_frame(blocks_.size() - 1u, blocks_.back());
	}
	blocks_.back().text.append(text);
	if (stream_)
		out += block_delta_frame(blocks_.size() - 1u, blocks_.back(), text);
	return out;
}

std::string AnthropicMessageBuilder::add_thinking(std::string_view text)
{
	return add_run(AnthropicBlock::Kind::Thinking, text);
}

std::string AnthropicMessageBuilder::add_text(std::string_view text)
{
	return add_run(AnthropicBlock::Kind::Text, text);
}

std::string AnthropicMessageBuilder::add_tool_use(std::string id, std::string name, std::string input)
{
	std::string out = start();
	out += close_open();
	AnthropicBlock b;
	b.kind  = AnthropicBlock::Kind::ToolUse;
	b.id    = std::move(id);
	b.name  = std::move(name);
	b.input = tool_input_text(input);
	blocks_.push_back(std::move(b));
	if (stream_) {
		const size_t index = blocks_.size() - 1u;
		out += block_start_frame(index, blocks_.back());
		out += block_delta_frame(index, blocks_.back(), blocks_.back().input);
		out += block_stop_frame(index);
	}
	return out;
}

std::string AnthropicMessageBuilder::finish(const char *stop_reason, const std::string &stop_sequence, const AnthropicUsage &usage)
{
	std::string out = start();
	out += close_open();
	if (!stream_)
		return out;
	JsonValue d = stop_fields(JsonValue::make_object(), stop_reason, stop_sequence);
	JsonValue o = JsonValue::make_object();
	o["delta"]  = std::move(d);
	o["usage"]  = usage_json(usage);
	out += sse_frame("message_delta", o);
	out += sse_frame("message_stop", JsonValue::make_object());
	return out;
}

std::string AnthropicMessageBuilder::error(const std::string &type, const std::string &message)
{
	if (!stream_)
		return {};
	JsonValue inner = JsonValue::make_object();
	inner["type"]    = type;
	inner["message"] = message;
	JsonValue o      = JsonValue::make_object();
	o["error"]       = std::move(inner);
	return sse_frame("error", o);
}

} /* namespace cinder */
