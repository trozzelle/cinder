/*
 * Cinder Track D3: engine/server_responses.cpp
 *
 * OpenAI Responses API translation for cinder-serve (see server_responses.h).
 */
#include "server_responses.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <limits>

namespace cinder {

namespace {

constexpr size_t kMaxTools = 128u;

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

/* Text parts of one message (or output) are separate paragraphs. */
void append_text(std::string &dst, std::string_view text)
{
	if (text.empty())
		return;
	if (!dst.empty())
		dst.append("\n\n");
	dst.append(text);
}

/* A function name or a text.format name: 1 to 64 letters, digits, '_' or '-'. */
bool valid_tool_name(const std::string &n)
{
	return !n.empty() && n.size() <= 64u && std::all_of(n.begin(), n.end(), [](char c) {
		       return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
	       });
}

std::string index_of(const std::string &where, size_t i) { return where + "[" + std::to_string(i) + "]"; }

bool present(const JsonValue &body, const char *key)
{
	const JsonValue *v = body.find(key);
	return v && !v->is_null();
}

/* Where decoded media goes; opt == nullptr: image/file parts are unsupported; audio_opt == nullptr: input_audio unsupported. */
struct MediaSink {
	const MediaLoadOptions *opt = nullptr;
	size_t max_images = 0u;
	std::vector<DecodedImage>      &images;
	std::vector<VisionDetailLevel> &details;
	const VideoLoadOptions *video_opt = nullptr;
	bool native_video = false;
	std::vector<DecodedVideo> &videos;
	std::vector<VisionDetailLevel> &video_details;
	const AudioDecodeOptions *audio_opt = nullptr;
	std::vector<DecodedAudio> &audios;
};

constexpr size_t kMaxResponsesVideos = 4u;

VisionDetailLevel parse_detail(const JsonValue *d)
{
	if (d && d->is_string()) {
		if (d->as_string() == "low")
			return VisionDetailLevel::Low;
		if (d->as_string() == "high")
			return VisionDetailLevel::High;
	}
	return VisionDetailLevel::Auto;
}

int add_media(std::string_view uri, bool allow_raw_base64, VisionDetailLevel detail, MediaSink &media,
	      ChatMessage &m, const std::string &at, std::string &err)
{
	std::vector<DecodedImage> decoded;
	std::string               e;
	if (vision_load_media_uri(uri, *media.opt, decoded, &e, allow_raw_base64) != 0)
		return reject(err, at + ": " + (e.empty() ? std::string("cannot load media") : e));
	if (media.images.size() + decoded.size() > media.max_images)
		return reject(err, "too many images/pages in one request (at most " + std::to_string(media.max_images) + ")");
	{
		DecodedVideo probe;
		probe.frames = decoded;
		if (!vision_decoded_video_pixels_within_budget(media.images, media.videos, probe))
			return reject(err, "total decoded pixels in request exceed 64 MP limit");
	}
	for (DecodedImage &im : decoded) {
		ChatContentPart part;
		part.kind        = ChatContentPart::Kind::Image;
		part.image_index = media.images.size();
		m.parts.push_back(std::move(part));
		media.images.push_back(std::move(im));
		media.details.push_back(detail);
	}
	return 0;
}

/* A user / system content array with text, input_image and input_file parts: fills m.content and m.parts. */
int parse_media_parts(const JsonValue &parts, const std::string &at, ChatMessage &m, MediaSink &media, std::string &err)
{
	for (size_t i = 0u; i < parts.as_array().size(); i++) {
		const JsonValue &p    = parts.as_array()[i];
		const std::string pat = index_of(at, i);
		if (!p.is_object())
			return reject(err, pat + ": must be an object");
		const JsonValue *type = p.find("type");
		if (!type || !type->is_string())
			return reject(err, pat + ".type: Field required");
		const std::string &t = type->as_string();
		if (t == "input_text" || t == "output_text" || t == "text" || t == "refusal") {
			const char      *key  = t == "refusal" ? "refusal" : "text";
			const JsonValue *text = p.find(key);
			if (!text || !text->is_string())
				return reject(err, pat + "." + key + ": must be a string");
			append_text(m.content, text->as_string());
			ChatContentPart part;
			part.text = text->as_string();
			m.parts.push_back(std::move(part));
		} else if (t == "input_image") {
			if (!media.opt)
				return reject(
					err,
					pat + ": input_image requires a vision-capable model (one "
					      "loaded with an mmproj or embedded vision tensors)");
			const JsonValue *url = p.find("image_url");
			const JsonValue *det = p.find("detail");
			if (url && url->is_object()) {
				if (!det)
					det = url->find("detail");
				url = url->find("url");
			}
			if (!url || !url->is_string())
				return reject(err, pat + ".image_url: must be a string (file_id is not supported)");
			if (add_media(url->as_string(), false, parse_detail(det), media, m, pat + ".image_url", err) != 0)
				return -EINVAL;
		} else if (t == "input_video") {
			if (!media.video_opt)
				return reject(
					err,
					pat + ": input_video requires a vision-capable model (one "
					      "loaded with an mmproj or embedded vision tensors)");
			if (m.role == "system")
				return reject(err, pat + ": system messages cannot contain videos");
			if (m.role != "user")
				return reject(err, pat + ": only user messages can contain videos");
			const JsonValue *vu = p.find("video_url");
			const JsonValue *url = vu;
			const JsonValue *det = p.find("detail");
			const JsonValue *fps = p.find("fps");
			const JsonValue *mf = p.find("max_frames");
			if (vu && vu->is_object()) {
				url = vu->find("url");
				if (!det)
					det = vu->find("detail");
				if (!fps)
					fps = vu->find("fps");
				if (!mf)
					mf = vu->find("max_frames");
			}
			if (!url || !url->is_string())
				return reject(err, pat + ".video_url: must be a string (file_id is "
				                         "not supported)");
			VideoLoadOptions vopt = *media.video_opt;
			if (fps && !fps->is_null()) {
				if (!fps->is_number())
					return reject(
						err, pat + ".fps: must be a number in [0.1, 30.0]");
				const double fv = fps->as_double(0.0);
				if (!std::isfinite(fv) || fv < 0.1 || fv > 30.0)
					return reject(err, pat + ".fps: must be in [0.1, 30.0]");
				vopt.fps = fv;
			}
			const bool explicit_max_frames = (mf && !mf->is_null());
			if (explicit_max_frames) {
				if (!mf->is_int())
					return reject(err, pat + ".max_frames: must be an integer");
				const int64_t mv = mf->as_int(0);
				if (mv < 1 || static_cast<uint64_t>(mv) > vopt.max_frames)
					return reject(err, pat + ".max_frames: must be in [1, " +
					                           std::to_string(vopt.max_frames) +
					                           "]");
				vopt.max_frames = static_cast<uint32_t>(mv);
			}
			if (media.native_video) {
				if (media.videos.size() >= kMaxResponsesVideos)
					return reject(err,
					              "too many videos in one request (at most " +
					                      std::to_string(kMaxResponsesVideos) +
					                      ")");
			} else {
				if (media.images.size() >= media.max_images)
					return reject(
						err,
						"too many images/frames in one request (at most " +
							std::to_string(media.max_images) + ")");
				const uint32_t remaining = static_cast<uint32_t>(
					media.max_images - media.images.size());
				if (explicit_max_frames && vopt.max_frames > remaining)
					return reject(
						err,
						"too many images/frames in one request (at most " +
							std::to_string(media.max_images) + ")");
				vopt.max_frames = std::min<uint32_t>(vopt.max_frames, remaining);
				vopt.min_frames =
					std::min<uint32_t>(vopt.min_frames, vopt.max_frames);
			}
			DecodedVideo vid;
			std::string ve;
			if (vision_load_video_uri(url->as_string(), vopt, vid, &ve) != 0)
				return reject(err,
				              pat + ".video_url: " +
				                      (ve.empty() ? std::string("cannot load video")
				                                  : ve));
			if (!vision_decoded_video_pixels_within_budget(media.images, media.videos,
			                                               vid))
				return reject(err,
				              "total decoded pixels in request exceed 64 MP limit");
			const VisionDetailLevel detail = parse_detail(det);
			if (media.native_video) {
				ChatContentPart part;
				part.kind = ChatContentPart::Kind::Video;
				part.video_index = media.videos.size();
				m.parts.push_back(std::move(part));
				media.videos.push_back(std::move(vid));
				media.video_details.push_back(detail);
			} else {
				if (media.images.size() + vid.frames.size() > media.max_images)
					return reject(
						err,
						"too many images/frames in one request (at most " +
							std::to_string(media.max_images) + ")");
				for (DecodedImage &im : vid.frames) {
					ChatContentPart part;
					part.kind = ChatContentPart::Kind::Image;
					part.image_index = media.images.size();
					m.parts.push_back(std::move(part));
					media.images.push_back(std::move(im));
					media.details.push_back(detail);
				}
			}
		} else if (t == "input_audio") {
			if (!media.audio_opt) {
				return reject(err,
				              pat + ": input_audio requires an audio-capable "
				                    "VLM (e.g. Gemma 4 E2B/E4B or Qwen2.5-Omni)");
			}
			if (m.role != "user")
				return reject(err, pat + ": only user messages can contain audio");
			if (media.audios.size() >= kDefaultMaxVlmAudiosPerReq) {
				return reject(err,
				              "too many audio clips in one request (at most " +
				                      std::to_string(kDefaultMaxVlmAudiosPerReq) +
				                      ")");
			}
			DecodedAudio decoded;
			if (decode_openai_input_audio_part(p, pat, *media.audio_opt, decoded,
			                                   err) != 0)
				return -EINVAL;
			ChatContentPart part;
			part.kind = ChatContentPart::Kind::Audio;
			part.audio_index = media.audios.size();
			m.parts.push_back(std::move(part));
			media.audios.push_back(std::move(decoded));
		} else if (t == "input_file") {
			if (!media.opt)
				return reject(
					err,
					pat + ": input_file requires a vision-capable model (one "
					      "loaded with an mmproj or embedded vision tensors)");
			const JsonValue *data = p.find("file_data");
			const JsonValue *url  = p.find("file_url");
			if (data && data->is_string()) {
				if (add_media(data->as_string(), true, VisionDetailLevel::Auto, media, m, pat + ".file_data", err) != 0)
					return -EINVAL;
			} else if (url && url->is_string()) {
				if (add_media(url->as_string(), false, VisionDetailLevel::Auto, media, m, pat + ".file_url", err) != 0)
					return -EINVAL;
			} else {
				return reject(err, pat + ": input_file needs a string file_data or file_url (file_id is not supported)");
			}
		} else {
			return reject(err,
			              pat + ": unsupported content part type '" + t +
			                      "' (only input_text, input_image, input_video, "
			                      "input_audio and input_file parts are supported)");
		}
	}
	const bool has_media =
		std::any_of(m.parts.begin(), m.parts.end(), [](const ChatContentPart &p) {
			return p.kind == ChatContentPart::Kind::Image ||
		               p.kind == ChatContentPart::Kind::Video ||
		               p.kind == ChatContentPart::Kind::Audio;
		});
	if (!has_media)
		m.parts.clear();
	return 0;
}

/* An array of text parts (input_text / output_text / text / refusal), joined into out. */
int parse_text_parts(const JsonValue &parts, const std::string &at, std::string &out,
                     std::string &err, bool vision_enabled = false, std::string_view role = {})
{
	out.clear();
	for (size_t i = 0u; i < parts.as_array().size(); i++) {
		const JsonValue &p   = parts.as_array()[i];
		const std::string pat = index_of(at, i);
		if (!p.is_object())
			return reject(err, pat + ": must be an object");
		const JsonValue *type = p.find("type");
		if (!type || !type->is_string())
			return reject(err, pat + ".type: Field required");
		const std::string &t = type->as_string();
		const char *key      = nullptr;
		if (t == "input_text" || t == "output_text" || t == "text")
			key = "text";
		else if (t == "refusal")
			key = "refusal";
		else if (t == "input_image" || t == "input_video" || t == "input_file") {
			if (vision_enabled)
				return reject(err,
				              pat + ": " +
				                      std::string(role.empty() ? "this" : role) +
				                      " messages cannot contain " + t);
			return reject(err, pat + ": " + t + " requires a vision-capable model (one loaded with an mmproj or embedded vision tensors)");
		} else if (t == "input_audio") {
			return reject(err, pat + ": input_audio requires an audio-capable VLM "
			                         "(e.g. Gemma 4 E2B/E4B or Qwen2.5-Omni)");
		} else
			return reject(err, pat + ": unsupported content part type '" + t + "' (only text parts are supported)");
		const JsonValue *text = p.find(key);
		if (!text || !text->is_string())
			return reject(err, pat + "." + key + ": must be a string");
		append_text(out, text->as_string());
	}
	return 0;
}

/*
 * Builds the chat messages of `input` item by item. Assistant-side items (reasoning, an assistant message, function
 * calls) fold into one assistant message, the shape the model produced them in and the chat templates expect.
 */
class InputTranslator {
public:
	InputTranslator(std::vector<ChatMessage> &out, MediaSink &media) : out_(out), media_(media) {}

	int add_item(const JsonValue &item, const std::string &at, std::string &err);
	void flush()
	{
		if (!open_)
			return;
		out_.push_back(std::move(cur_));
		cur_  = ChatMessage{};
		open_ = false;
	}
	void add_user_text(std::string text)
	{
		ChatMessage m;
		m.role    = "user";
		m.content = std::move(text);
		out_.push_back(std::move(m));
	}

private:
	std::vector<ChatMessage> &out_;
	MediaSink                &media_;
	ChatMessage               cur_;
	bool                      open_ = false;

	/* The assistant message being built; a message that already holds an answer or calls is finished first. */
	ChatMessage &assistant(bool starts_new_turn_when_answered)
	{
		if (open_ && starts_new_turn_when_answered && (!cur_.content.empty() || !cur_.tool_calls.empty()))
			flush();
		if (!open_) {
			cur_      = ChatMessage{};
			cur_.role = "assistant";
			open_     = true;
		}
		return cur_;
	}
};

int InputTranslator::add_item(const JsonValue &item, const std::string &at, std::string &err)
{
	if (!item.is_object())
		return reject(err, at + ": must be an object");
	std::string type = "message"; /* easy input messages omit the type */
	if (const JsonValue *t = item.find("type"); t && !t->is_null()) {
		if (!t->is_string())
			return reject(err, at + ".type: must be a string");
		type = t->as_string();
	}

	if (type == "message") {
		const JsonValue *role = item.find("role");
		if (!role || !role->is_string())
			return reject(err, at + ".role: Field required");
		std::string r = role->as_string();
		if (r == "developer")
			r = "system";
		if (r != "user" && r != "system" && r != "assistant")
			return reject(err, at + ".role: must be user, assistant, system or developer");
		const JsonValue *content = item.find("content");
		if (!content || content->is_null())
			return reject(err, at + ".content: Field required");
		std::string text;
		ChatMessage media_msg;
		const bool with_media =
			(media_.opt || media_.audio_opt) && r != "assistant" && content->is_array();
		if (with_media) {
			media_msg.role = r;
			if (parse_media_parts(*content, at + ".content", media_msg, media_, err) != 0)
				return -EINVAL;
		} else if (content->is_string()) {
			text = content->as_string();
		} else if (content->is_array()) {
			if (parse_text_parts(*content, at + ".content", text, err,
			                     media_.opt != nullptr, r) != 0)
				return -EINVAL;
		} else {
			return reject(err, at + ".content: must be a string or an array of content parts");
		}
		if (with_media) {
			flush();
			out_.push_back(std::move(media_msg));
		} else if (r == "assistant") {
			assistant(true).content = std::move(text);
		} else {
			flush();
			ChatMessage m;
			m.role    = r;
			m.content = std::move(text);
			out_.push_back(std::move(m));
		}
		return 0;
	}

	if (type == "function_call") {
		const JsonValue *call_id = item.find("call_id"), *name = item.find("name"), *args = item.find("arguments");
		if (!call_id || !call_id->is_string() || call_id->as_string().empty())
			return reject(err, at + ".call_id: must be a non-empty string");
		if (!name || !name->is_string() || name->as_string().empty())
			return reject(err, at + ".name: must be a non-empty string");
		ChatToolCall call;
		call.id        = call_id->as_string();
		call.name      = name->as_string();
		call.arguments = "{}";
		if (args && !args->is_null()) {
			if (args->is_string() && !args->as_string().empty())
				call.arguments = args->as_string();
			else if (args->is_object())
				call.arguments = dump_compact(*args);
			else if (!args->is_string())
				return reject(err, at + ".arguments: must be a JSON string or object");
		}
		assistant(false).tool_calls.push_back(std::move(call));
		return 0;
	}

	if (type == "function_call_output") {
		const JsonValue *call_id = item.find("call_id"), *output = item.find("output");
		if (!call_id || !call_id->is_string() || call_id->as_string().empty())
			return reject(err, at + ".call_id: must be a non-empty string");
		if (!output || output->is_null())
			return reject(err, at + ".output: Field required");
		ChatMessage m;
		m.role         = "tool";
		m.tool_call_id = call_id->as_string();
		if (output->is_string()) {
			m.content = output->as_string();
		} else if (output->is_array()) {
			if (parse_text_parts(*output, at + ".output", m.content, err,
			                     media_.opt != nullptr, "tool") != 0)
				return -EINVAL;
		} else {
			return reject(err, at + ".output: must be a string or an array of text parts");
		}
		flush();
		out_.push_back(std::move(m));
		return 0;
	}

	if (type == "reasoning") {
		/* Only the raw reasoning text is renderable: summaries and encrypted content mean nothing to this model. */
		std::string text;
		if (const JsonValue *c = item.find("content"); c && c->is_array()) {
			for (const JsonValue &part : c->as_array()) {
				const JsonValue *t  = part.is_object() ? part.find("text") : nullptr;
				const JsonValue *ty = part.is_object() ? part.find("type") : nullptr;
				if (ty && ty->is_string() && ty->as_string() == "reasoning_text" && t && t->is_string())
					append_text(text, t->as_string());
			}
		}
		if (!text.empty())
			append_text(assistant(true).reasoning_content, text);
		return 0;
	}

	return reject(err, at + ": unsupported input item type '" + type +
				   "' (only message, function_call, function_call_output and reasoning items are supported)");
}

int parse_input(const JsonValue &body, std::vector<ChatMessage> &out, MediaSink &media, std::string &err)
{
	const JsonValue *input = body.find("input");
	if (!input || input->is_null())
		return reject(err, "input: Field required");
	InputTranslator tr(out, media);
	if (input->is_string()) {
		if (input->as_string().empty())
			return reject(err, "input: must not be empty");
		tr.add_user_text(input->as_string());
		return 0;
	}
	if (!input->is_array())
		return reject(err, "input: must be a string or an array of input items");
	if (input->as_array().empty())
		return reject(err, "input: must not be empty");
	for (size_t i = 0u; i < input->as_array().size(); i++) {
		if (tr.add_item(input->as_array()[i], index_of("input", i), err) != 0)
			return -EINVAL;
	}
	tr.flush();
	return 0;
}

int parse_response_tools(const JsonValue &tools, ResponsesParseResult &out, std::string &err)
{
	if (!tools.is_array())
		return reject(err, "tools: must be an array");
	if (tools.as_array().size() > kMaxTools)
		return reject(err, "tools: at most " + std::to_string(kMaxTools) + " functions are supported");
	out.chat_tools = JsonValue::make_array();
	for (size_t i = 0u; i < tools.as_array().size(); i++) {
		const JsonValue &t   = tools.as_array()[i];
		const std::string at = index_of("tools", i);
		if (!t.is_object())
			return reject(err, at + ": must be an object");
		const JsonValue *type = t.find("type");
		if (!type || !type->is_string())
			return reject(err, at + ".type: Field required");
		if (type->as_string() != "function")
			return reject(err, at + ".type: unsupported tool type '" + type->as_string() +
						   "' (only function tools are supported; hosted tools such as web_search, file_search and code_interpreter are not available)");
		const JsonValue *name = t.find("name");
		if (!name || !name->is_string() || !valid_tool_name(name->as_string()))
			return reject(err, at + ".name: must match ^[a-zA-Z0-9_-]{1,64}$");
		for (const ToolFunction &prev : out.tools) {
			if (prev.name == name->as_string())
				return reject(err, at + ".name: duplicate function name '" + prev.name + "'");
		}
		ToolFunction tf;
		tf.name = name->as_string();
		JsonValue fn = JsonValue::make_object();
		fn["name"]   = tf.name;
		if (const JsonValue *d = t.find("description"); d && !d->is_null()) {
			if (!d->is_string())
				return reject(err, at + ".description: must be a string");
			tf.description    = d->as_string();
			fn["description"] = tf.description;
		}
		if (const JsonValue *p = t.find("parameters"); p && !p->is_null()) {
			if (!p->is_object())
				return reject(err, at + ".parameters: must be a JSON schema object");
			tf.parameters     = *p;
			tf.has_parameters = true;
			fn["parameters"]  = *p;
		} else {
			tf.parameters = JsonValue::make_object();
		}
		JsonValue entry   = JsonValue::make_object();
		entry["type"]     = "function";
		entry["function"] = std::move(fn);
		out.chat_tools.push_back(std::move(entry));
		out.tools.push_back(std::move(tf));
	}
	return 0;
}

int parse_response_tool_choice(const JsonValue &choice, ResponsesParseResult &out, std::string &err)
{
	if (choice.is_string()) {
		const std::string &s = choice.as_string();
		if (s == "auto") {
			out.tool_choice.mode = out.tools.empty() ? ToolChoiceMode::None : ToolChoiceMode::Auto;
		} else if (s == "none") {
			out.tool_choice.mode = ToolChoiceMode::None;
		} else if (s == "required") {
			if (out.tools.empty())
				return reject(err, "tool_choice: \"required\" needs a non-empty 'tools' array");
			out.tool_choice.mode = ToolChoiceMode::Required;
		} else {
			return reject(err, "tool_choice: must be \"auto\", \"none\", \"required\" or a function object");
		}
		return 0;
	}
	if (!choice.is_object())
		return reject(err, "tool_choice: must be a string or an object");
	const JsonValue *type = choice.find("type");
	if (!type || !type->is_string())
		return reject(err, "tool_choice.type: Field required");
	if (type->as_string() != "function")
		return reject(err, "tool_choice.type: unsupported tool choice '" + type->as_string() + "' (only function is supported)");
	const JsonValue *name = choice.find("name");
	if (!name || !name->is_string())
		return reject(err, "tool_choice.name: must be a string when type is 'function'");
	const bool known = std::any_of(out.tools.begin(), out.tools.end(),
				       [&](const ToolFunction &f) { return f.name == name->as_string(); });
	if (!known)
		return reject(err, "tool_choice: unknown function '" + name->as_string() + "'");
	out.tool_choice.mode = ToolChoiceMode::Function;
	out.tool_choice.name = name->as_string();
	return 0;
}

int parse_text_format(const JsonValue &text, ResponsesParseResult &out, std::string &err)
{
	if (!text.is_object())
		return reject(err, "text: must be an object");
	const JsonValue *fmt = text.find("format");
	if (!fmt || fmt->is_null())
		return 0;
	if (!fmt->is_object())
		return reject(err, "text.format: must be an object");
	const JsonValue *type = fmt->find("type");
	if (!type || !type->is_string())
		return reject(err, "text.format.type: Field required");
	const std::string &t = type->as_string();
	if (t == "text") {
		out.text_format.kind = ResponsesTextFormat::Kind::Text;
	} else if (t == "json_object") {
		out.text_format.kind = ResponsesTextFormat::Kind::JsonObject;
	} else if (t == "json_schema") {
		/* The Response repeats text.format and clients validate it: a json_schema format always carries its name. */
		const JsonValue *name = fmt->find("name");
		if (!name || name->is_null())
			return reject(err, "text.format.name: Field required");
		if (!name->is_string() || !valid_tool_name(name->as_string()))
			return reject(err, "text.format.name: must match ^[a-zA-Z0-9_-]{1,64}$");
		const JsonValue *schema = fmt->find("schema");
		if (!schema || !(schema->is_object() || schema->is_bool()))
			return reject(err, "text.format.schema: must be a JSON schema object");
		out.text_format.name   = name->as_string();
		out.text_format.kind   = ResponsesTextFormat::Kind::JsonSchema;
		out.text_format.schema = *schema;
	} else {
		return reject(err, "text.format.type: must be text, json_object or json_schema");
	}
	return 0;
}

int parse_sampling(const JsonValue &body, ResponsesParseResult &out, std::string &err)
{
	if (const JsonValue *m = body.find("max_output_tokens"); m && !m->is_null()) {
		int64_t v = 0;
		if (!as_integer(*m, v) || v < 1)
			return reject(err, "max_output_tokens: must be a positive integer");
		out.max_output_tokens = static_cast<uint32_t>(std::min<int64_t>(v, std::numeric_limits<int32_t>::max()));
	}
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
	if (const JsonValue *s = body.find("stream"); s && !s->is_null()) {
		if (!s->is_bool())
			return reject(err, "stream: must be a boolean");
		out.stream = s->as_bool(false);
	}
	return 0;
}

/* The request settings every Response object repeats, in the order the API lists them. */
JsonValue build_echo(const JsonValue &body, const JsonValue &instructions_text, const ResponsesParseResult &r)
{
	auto copy_or = [&](const char *key, JsonValue fallback) {
		const JsonValue *v = body.find(key);
		return (v && !v->is_null()) ? *v : fallback;
	};
	JsonValue e = JsonValue::make_object();
	e["instructions"]        = instructions_text;
	e["max_output_tokens"]   = copy_or("max_output_tokens", JsonValue(nullptr));
	e["parallel_tool_calls"] = r.parallel_tool_calls;
	e["previous_response_id"] = r.previous_response_id.empty()
	                                    ? JsonValue(nullptr)
	                                    : JsonValue(r.previous_response_id);
	JsonValue reasoning_default = JsonValue::make_object();
	reasoning_default["effort"]  = JsonValue(nullptr);
	reasoning_default["summary"] = JsonValue(nullptr);
	e["reasoning"]   = copy_or("reasoning", reasoning_default);
	e["store"]       = r.store;
	e["temperature"] = copy_or("temperature", JsonValue(nullptr));
	JsonValue text_default = JsonValue::make_object();
	JsonValue fmt_default  = JsonValue::make_object();
	fmt_default["type"]    = "text";
	text_default["format"] = std::move(fmt_default);
	e["text"]        = copy_or("text", text_default);
	e["tool_choice"] = copy_or("tool_choice", JsonValue("auto"));
	e["tools"]       = copy_or("tools", JsonValue::make_array());
	e["top_p"]       = copy_or("top_p", JsonValue(nullptr));
	e["truncation"]  = "disabled";
	e["metadata"]    = copy_or("metadata", JsonValue::make_object());
	e["user"]        = copy_or("user", JsonValue(nullptr));
	return e;
}

/* ---- JSON building ---- */

JsonValue usage_json(const ResponsesUsage &u)
{
	JsonValue in_details = JsonValue::make_object();
	in_details["cached_tokens"] = static_cast<int64_t>(u.cached_tokens);
	JsonValue out_details = JsonValue::make_object();
	out_details["reasoning_tokens"] = static_cast<int64_t>(u.reasoning_tokens);
	JsonValue o = JsonValue::make_object();
	o["input_tokens"]          = static_cast<int64_t>(u.input_tokens);
	o["input_tokens_details"]  = std::move(in_details);
	o["output_tokens"]         = static_cast<int64_t>(u.output_tokens);
	o["output_tokens_details"] = std::move(out_details);
	o["total_tokens"]          = static_cast<int64_t>(u.input_tokens) + static_cast<int64_t>(u.output_tokens);
	return o;
}

JsonValue output_text_part(const std::string &text)
{
	JsonValue p = JsonValue::make_object();
	p["type"]        = "output_text";
	p["text"]        = text;
	p["annotations"] = JsonValue::make_array();
	p["logprobs"]    = JsonValue::make_array();
	return p;
}

JsonValue reasoning_text_part(const std::string &text)
{
	JsonValue p = JsonValue::make_object();
	p["type"] = "reasoning_text";
	p["text"] = text;
	return p;
}

JsonValue content_part(const ResponsesItem &it, const std::string &text)
{
	return it.kind == ResponsesItem::Kind::Reasoning ? reasoning_text_part(text) : output_text_part(text);
}

/* An output item with the given status; `announce` renders it as output_item.added shows it: no content yet. */
JsonValue item_json(const ResponsesItem &it, const char *status, bool announce)
{
	JsonValue o = JsonValue::make_object();
	o["id"] = it.id;
	switch (it.kind) {
	case ResponsesItem::Kind::Reasoning: {
		o["type"]    = "reasoning";
		o["summary"] = JsonValue::make_array();
		JsonValue content = JsonValue::make_array();
		if (!announce)
			content.push_back(reasoning_text_part(it.text));
		o["content"] = std::move(content);
		o["status"]  = status;
		break;
	}
	case ResponsesItem::Kind::Message: {
		o["type"]   = "message";
		o["status"] = status;
		o["role"]   = "assistant";
		JsonValue content = JsonValue::make_array();
		if (!announce)
			content.push_back(output_text_part(it.text));
		o["content"] = std::move(content);
		break;
	}
	case ResponsesItem::Kind::FunctionCall:
		o["type"]      = "function_call";
		o["status"]    = status;
		o["arguments"] = announce ? std::string() : it.arguments;
		o["call_id"]   = it.call_id;
		o["name"]      = it.name;
		break;
	}
	return o;
}

} /* namespace */

int parse_openai_responses_request(const JsonValue &body, ResponsesParseResult &out,
                                   std::string &err, const MediaLoadOptions *media_opt,
                                   size_t max_images, const VideoLoadOptions *video_opt,
                                   bool native_video, const AudioDecodeOptions *audio_opt)
{
	out = ResponsesParseResult{};
	err.clear();
	if (!body.is_object())
		return reject(err, "request body must be a JSON object");

	const JsonValue *model = body.find("model");
	if (!model || !model->is_string() || model->as_string().empty())
		return reject(err, "model: must be a non-empty string");

	if (const JsonValue *prid = body.find("previous_response_id"); prid && !prid->is_null()) {
		if (!prid->is_string())
			return reject(err, "previous_response_id: must be a string");
		const std::string &s = prid->as_string();
		if (s.empty() || s.size() > 128u)
			return reject(err, "previous_response_id: must be 1..128 characters");
		for (unsigned char ch : s) {
			if (ch <= 0x20u || ch >= 0x7Fu)
				return reject(err, "previous_response_id: must contain printable non-whitespace ASCII");
		}
		out.previous_response_id = s;
	}
	if (const JsonValue *st = body.find("store"); st && !st->is_null()) {
		if (!st->is_bool())
			return reject(err, "store: must be a boolean");
		out.store = st->as_bool(true);
	}
	if (const JsonValue *pck = body.find("prompt_cache_key"); pck && !pck->is_null()) {
		if (!pck->is_string())
			return reject(err, "prompt_cache_key: must be a string");
		if (pck->as_string().size() > 256u)
			return reject(err, "prompt_cache_key: exceeds 256 byte limit");
		out.prompt_cache_key = pck->as_string();
	}
	if (const JsonValue *gv = body.find("grammar"); gv && !gv->is_null()) {
		if (!gv->is_string() || gv->as_string().empty())
			return reject(err, "grammar: must be a non-empty GBNF string");
		out.grammar = gv->as_string();
	}
	if (present(body, "conversation"))
		return reject(err, "conversation: not supported (use 'previous_response_id' or send the conversation in 'input')");
	if (present(body, "prompt"))
		return reject(err, "prompt: prompt templates are not supported");
	if (const JsonValue *bg = body.find("background"); bg && !bg->is_null()) {
		if (!bg->is_bool())
			return reject(err, "background: must be a boolean");
		if (bg->as_bool(false))
			return reject(err, "background: background responses are not supported");
	}

	JsonValue instructions = JsonValue(nullptr);
	if (const JsonValue *ins = body.find("instructions"); ins && !ins->is_null()) {
		if (!ins->is_string())
			return reject(err, "instructions: must be a string");
		instructions = *ins;
		out.instructions = ins->as_string();
		if (!out.instructions.empty()) {
			ChatMessage sm;
			sm.role    = "system";
			sm.content = out.instructions;
			out.messages.push_back(std::move(sm));
		}
	}
	MediaSink media{media_opt,    max_images, out.images,        out.image_details, video_opt,
	                native_video, out.videos, out.video_details, audio_opt,         out.audios};
	if (parse_input(body, out.turn_messages, media, err) != 0)
		return -EINVAL;
	out.messages.insert(out.messages.end(), out.turn_messages.begin(), out.turn_messages.end());

	/* Record normalized OpenAI input_items for GET /v1/responses/{id}/input_items. */
	if (const JsonValue *inp = body.find("input"); inp) {
		if (inp->is_string()) {
			JsonValue item = JsonValue::make_object();
			item["id"]     = make_responses_id("msg_");
			item["type"]   = "message";
			item["role"]   = "user";
			JsonValue content = JsonValue::make_array();
			JsonValue part    = JsonValue::make_object();
			part["type"]      = "input_text";
			part["text"]      = inp->as_string();
			content.push_back(std::move(part));
			item["content"] = std::move(content);
			out.input_items.push_back(std::move(item));
		} else if (inp->is_array()) {
			for (const JsonValue &raw_item : inp->as_array()) {
				if (!raw_item.is_object())
					continue;
				JsonValue item = raw_item;
				if (!item.find("id") || !item.find("id")->is_string() ||
				    item.find("id")->as_string().empty()) {
					const JsonValue *tv = item.find("type");
					const std::string t = (tv && tv->is_string()) ? tv->as_string() : "message";
					const char *pfx = "msg_";
					if (t == "function_call")
						pfx = "fc_";
					else if (t == "function_call_output")
						pfx = "fco_";
					else if (t == "reasoning")
						pfx = "rs_";
					item["id"] = make_responses_id(pfx);
				}
				if (!item.find("type"))
					item["type"] = "message";
				out.input_items.push_back(std::move(item));
			}
		}
	}

	if (const JsonValue *tools = body.find("tools"); tools && !tools->is_null()) {
		if (parse_response_tools(*tools, out, err) != 0)
			return -EINVAL;
	}
	out.tool_choice.mode = out.tools.empty() ? ToolChoiceMode::None : ToolChoiceMode::Auto;
	if (const JsonValue *tc = body.find("tool_choice"); tc && !tc->is_null()) {
		if (parse_response_tool_choice(*tc, out, err) != 0)
			return -EINVAL;
	}
	if (const JsonValue *pc = body.find("parallel_tool_calls"); pc && !pc->is_null()) {
		if (!pc->is_bool())
			return reject(err, "parallel_tool_calls: must be a boolean");
		out.parallel_tool_calls = pc->as_bool(true);
	}
	if (const JsonValue *text = body.find("text"); text && !text->is_null()) {
		if (parse_text_format(*text, out, err) != 0)
			return -EINVAL;
	}
	if (const JsonValue *reasoning = body.find("reasoning"); reasoning && !reasoning->is_null()) {
		if (!reasoning->is_object())
			return reject(err, "reasoning: must be an object");
		if (const JsonValue *effort = reasoning->find("effort"); effort && !effort->is_null()) {
			if (!effort->is_string())
				return reject(err, "reasoning.effort: must be a string");
			out.enable_thinking = effort->as_string() != "none";
			out.reasoning_effort = effort->as_string();
		}
	}
	if (!out.grammar.empty()) {
		if (out.text_format.kind != ResponsesTextFormat::Kind::Text)
			return reject(err, "grammar: cannot be combined with non-text text.format");
		if (!out.tools.empty() && out.tool_choice.mode != ToolChoiceMode::None)
			return reject(err, "grammar: cannot be combined with active tools");
	}
	if (parse_sampling(body, out, err) != 0 ||
	    parse_openai_sampler_fields(body, out.samplers, err) != 0)
		return -EINVAL;
	out.echo = build_echo(body, instructions, out);
	return 0;
}

ChatMessage responses_items_to_assistant_message(const std::vector<ResponsesItem> &items)
{
	ChatMessage msg;
	msg.role = "assistant";
	for (const ResponsesItem &it : items) {
		switch (it.kind) {
		case ResponsesItem::Kind::Reasoning:
			msg.reasoning_content += it.text;
			break;
		case ResponsesItem::Kind::Message:
			msg.content += it.text;
			break;
		case ResponsesItem::Kind::FunctionCall: {
			ChatToolCall tc;
			tc.id        = it.call_id;
			tc.name      = it.name;
			tc.arguments = it.arguments;
			msg.tool_calls.push_back(std::move(tc));
			break;
		}
		}
	}
	return msg;
}

int decode_openai_input_audio_part(const JsonValue &part, const std::string &path,
                                   const AudioDecodeOptions &audio_opt, DecodedAudio &out,
                                   std::string &err)
{
	const JsonValue *ia = part.find("input_audio");
	if (ia && !ia->is_null() && !ia->is_object())
		return reject(err, path + ".input_audio: must be an object");
	const JsonValue *src = (ia && ia->is_object()) ? ia : &part;
	const JsonValue *data = src->find("data");
	const JsonValue *fmt = src->find("format");
	if (!data || !data->is_string() || data->as_string().empty())
		return reject(err, path + ".input_audio.data: must be a non-empty base64 string");

	std::string hint = "input.wav";
	bool has_explicit_fmt = false;
	if (fmt && !fmt->is_null()) {
		if (!fmt->is_string())
			return reject(err, path + ".input_audio.format: must be a string");
		const std::string &fs = fmt->as_string();
		if (fs.empty() || fs.size() > 16u) {
			return reject(
				err,
				path + ".input_audio.format: must be 1-16 alphanumeric characters");
		}
		std::string lower_fmt;
		lower_fmt.reserve(fs.size());
		for (unsigned char c : fs) {
			const bool is_alnum = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
			                      (c >= '0' && c <= '9');
			if (!is_alnum) {
				return reject(
					err,
					path + ".input_audio.format: must contain only ASCII "
					       "alphanumeric characters (e.g. wav, mp3, flac)");
			}
			lower_fmt.push_back(
				static_cast<char>((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c));
		}
		hint = "input." + lower_fmt;
		has_explicit_fmt = true;
	}

	std::string_view payload(data->as_string());
	auto starts_with_ci = [](std::string_view s, std::string_view prefix) {
		if (s.size() < prefix.size())
			return false;
		for (size_t i = 0u; i < prefix.size(); ++i) {
			unsigned char a = static_cast<unsigned char>(s[i]);
			unsigned char b = static_cast<unsigned char>(prefix[i]);
			if (a >= 'A' && a <= 'Z')
				a = static_cast<unsigned char>(a - 'A' + 'a');
			if (b >= 'A' && b <= 'Z')
				b = static_cast<unsigned char>(b - 'A' + 'a');
			if (a != b)
				return false;
		}
		return true;
	};
	if (starts_with_ci(payload, "data:")) {
		const size_t comma = payload.find(',');
		if (comma == std::string_view::npos) {
			return reject(err,
			              path + ".input_audio.data: malformed data URI (missing ',')");
		}
		std::string hdr;
		hdr.reserve(comma - 5u);
		for (size_t i = 5u; i < comma; ++i) {
			unsigned char c = static_cast<unsigned char>(payload[i]);
			hdr.push_back(
				static_cast<char>((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c));
		}
		if (hdr.rfind("audio/", 0u) != 0u) {
			return reject(err, path + ".input_audio.data: data URI must have an "
			                          "audio/* MIME type");
		}
		if (hdr.size() < 7u || hdr.compare(hdr.size() - 7u, 7u, ";base64") != 0) {
			return reject(err, path + ".input_audio.data: data URI must be base64 "
			                          "encoded (;base64)");
		}
		if (!has_explicit_fmt) {
			const size_t semi = hdr.find(';');
			const std::string subtype = hdr.substr(
				6u, semi == std::string::npos ? std::string::npos : semi - 6u);
			if (subtype == "wav" || subtype == "x-wav" || subtype == "wave")
				hint = "input.wav";
			else if (subtype == "mpeg" || subtype == "mp3")
				hint = "input.mp3";
			else if (subtype == "flac" || subtype == "x-flac")
				hint = "input.flac";
			else if (subtype == "mp4" || subtype == "m4a" || subtype == "x-m4a")
				hint = "input.m4a";
			else if (subtype == "ogg")
				hint = "input.ogg";
		}
		payload = payload.substr(comma + 1u);
		if (payload.empty()) {
			return reject(
				err, path + ".input_audio.data: must be a non-empty base64 string");
		}
	}

	std::vector<uint8_t> raw;
	std::string ae;
	if (vision_decode_base64(payload, raw, audio_opt.max_raw_bytes, &ae) != 0) {
		return reject(err, path + ".input_audio.data: " +
		                           (ae.empty() ? std::string("invalid base64") : ae));
	}
	if (audio_decode_bytes(raw.data(), raw.size(), hint, audio_opt, out, &ae) != 0) {
		return reject(err, path + ".input_audio: " +
		                           (ae.empty() ? std::string("cannot decode audio") : ae));
	}
	return 0;
}

int parse_openai_sampler_fields(const JsonValue &body, OpenAiSamplerFields &out, std::string &err)
{
	out = OpenAiSamplerFields{};
	/* The lower bounds also keep an explicit value from colliding with the "unset" sentinels (-1, 0 for >0 fields). */
	auto number = [&](const char *key, float &dst, double lo, bool lo_inclusive) -> int {
		const JsonValue *v = body.find(key);
		if (!v || v->is_null())
			return 0;
		if (!v->is_number() || !std::isfinite(v->as_double()))
			return reject(err, std::string(key) + ": must be a finite number");
		const double d = v->as_double();
		if (lo_inclusive ? d < lo : d <= lo)
			return reject(err, std::string(key) + ": must be " +
			                           (lo_inclusive ? ">= " : "> ") +
			                           std::to_string(static_cast<int>(lo)));
		dst = static_cast<float>(std::min(d, 1.0e30));
		return 0;
	};
	auto integer = [&](const char *key, int64_t lo, int64_t hi, int64_t &dst,
	                   bool &set) -> int {
		const JsonValue *v = body.find(key);
		set = false;
		if (!v || v->is_null())
			return 0;
		int64_t n = 0;
		if (!as_integer(*v, n))
			return reject(err, std::string(key) + ": must be an integer");
		if (n < lo)
			return reject(err, std::string(key) +
			                           ": must be an integer >= " + std::to_string(lo));
		dst = std::min(n, hi);
		set = true;
		return 0;
	};
	if (number("min_p", out.min_p, 0.0, true) != 0 ||
	    number("typical_p", out.typical_p, 0.0, false) != 0 ||
	    number("repeat_penalty", out.repeat_penalty, 0.0, false) != 0 ||
	    number("xtc_probability", out.xtc_probability, 0.0, true) != 0 ||
	    number("xtc_threshold", out.xtc_threshold, 0.0, true) != 0 ||
	    number("dry_multiplier", out.dry_multiplier, 0.0, true) != 0 ||
	    number("dry_base", out.dry_base, 0.0, false) != 0)
		return -EINVAL;
	/* A value clamped to the int range stays out of range for the engine's own validation, which names the field. */
	int64_t n = 0;
	bool set = false;
	if (integer("repeat_last_n", -1, 1000000, n, set) != 0)
		return -EINVAL;
	if (set)
		out.repeat_last_n = static_cast<int32_t>(n);
	if (integer("dry_penalty_last_n", -1, 1000000, n, set) != 0)
		return -EINVAL;
	if (set)
		out.dry_penalty_last_n = static_cast<int32_t>(n);
	if (integer("dry_allowed_length", 0, 1000000, n, set) != 0)
		return -EINVAL;
	if (set)
		out.dry_allowed_length = static_cast<uint32_t>(n);
	if (const JsonValue *b = body.find("dry_sequence_breakers"); b && !b->is_null()) {
		if (!b->is_array())
			return reject(err, "dry_sequence_breakers: must be an array of strings");
		for (size_t i = 0u; i < b->as_array().size(); i++) {
			if (!b->as_array()[i].is_string())
				return reject(err, "dry_sequence_breakers[" + std::to_string(i) +
				                           "]: must be a string");
			out.dry_sequence_breakers.push_back(b->as_array()[i].as_string());
		}
		out.has_dry_sequence_breakers = true;
	}
	return 0;
}

std::string make_responses_id(const char *prefix) { return std::string(prefix) + make_tool_call_id().substr(5u); }

ResponsesUsage responses_usage(uint32_t prompt_tokens, uint32_t cached_prompt_tokens, uint32_t generated_tokens,
			       uint32_t reasoning_tokens)
{
	ResponsesUsage u;
	u.input_tokens     = prompt_tokens;
	u.cached_tokens    = std::min(cached_prompt_tokens, prompt_tokens);
	u.output_tokens    = generated_tokens;
	u.reasoning_tokens = std::min(reasoning_tokens, generated_tokens);
	return u;
}

ResponsesBuilder::ResponsesBuilder(std::string id, std::string model, int64_t created_at, JsonValue echo, bool stream)
	: id_(std::move(id)), model_(std::move(model)), created_at_(created_at), echo_(std::move(echo)), stream_(stream)
{
}

JsonValue ResponsesBuilder::response_object(bool with_output) const
{
	const char *status = "in_progress";
	switch (status_) {
	case Status::InProgress: break;
	case Status::Completed:  status = "completed"; break;
	case Status::Incomplete: status = "incomplete"; break;
	case Status::Failed:     status = "failed"; break;
	}
	JsonValue r = JsonValue::make_object();
	r["id"]         = id_;
	r["object"]     = "response";
	r["created_at"] = created_at_;
	r["status"]     = status;
	if (status_ == Status::Failed) {
		JsonValue e = JsonValue::make_object();
		e["code"]    = error_code_;
		e["message"] = error_message_;
		r["error"]   = std::move(e);
	} else {
		r["error"] = JsonValue(nullptr);
	}
	if (status_ == Status::Incomplete) {
		JsonValue d = JsonValue::make_object();
		d["reason"] = "max_output_tokens";
		r["incomplete_details"] = std::move(d);
	} else {
		r["incomplete_details"] = JsonValue(nullptr);
	}
	r["model"] = model_;
	JsonValue output = JsonValue::make_array();
	if (with_output) {
		for (size_t i = 0u; i < items_.size(); i++) {
			const bool last_open = open_ && i + 1u == items_.size();
			const char *item_status = !last_open ? "completed" : (status_ == Status::Failed ? "incomplete" : "in_progress");
			output.push_back(item_json(items_[i], item_status, false));
		}
	}
	r["output"] = std::move(output);
	for (const std::string *k : echo_.ordered_keys())
		r[*k] = *echo_.find(*k);
	const bool finished = status_ == Status::Completed || status_ == Status::Incomplete;
	r["usage"] = finished ? usage_json(usage_) : JsonValue(nullptr);
	return r;
}

std::string ResponsesBuilder::event(const char *type, JsonValue fields)
{
	JsonValue data = JsonValue::make_object();
	data["type"]            = type;
	data["sequence_number"] = seq_++;
	for (const std::string *k : fields.ordered_keys())
		data[*k] = *fields.find(*k);
	std::string out = "event: ";
	out += type;
	out += "\ndata: ";
	out += dump_compact(data);
	out += "\n\n";
	return out;
}

std::string ResponsesBuilder::start()
{
	if (!stream_ || started_)
		return {};
	started_ = true;
	JsonValue created = JsonValue::make_object();
	created["response"] = response_object(false);
	JsonValue progress  = created;
	std::string out     = event("response.created", std::move(created));
	out += event("response.in_progress", std::move(progress));
	return out;
}

std::string ResponsesBuilder::close_open()
{
	if (!open_)
		return {};
	open_ = false;
	if (!stream_)
		return {};
	const size_t idx          = items_.size() - 1u;
	const ResponsesItem &item = items_.back();
	const bool reasoning      = item.kind == ResponsesItem::Kind::Reasoning;

	JsonValue done = JsonValue::make_object();
	done["item_id"]       = item.id;
	done["output_index"]  = static_cast<int64_t>(idx);
	done["content_index"] = static_cast<int64_t>(0);
	done["text"]          = item.text;
	if (!reasoning)
		done["logprobs"] = JsonValue::make_array();
	std::string out = event(reasoning ? "response.reasoning_text.done" : "response.output_text.done", std::move(done));

	JsonValue part_done = JsonValue::make_object();
	part_done["item_id"]       = item.id;
	part_done["output_index"]  = static_cast<int64_t>(idx);
	part_done["content_index"] = static_cast<int64_t>(0);
	part_done["part"]          = content_part(item, item.text);
	out += event("response.content_part.done", std::move(part_done));

	JsonValue item_done = JsonValue::make_object();
	item_done["output_index"] = static_cast<int64_t>(idx);
	item_done["item"]         = item_json(item, "completed", false);
	out += event("response.output_item.done", std::move(item_done));
	return out;
}

std::string ResponsesBuilder::add_run(ResponsesItem::Kind kind, std::string_view text)
{
	if (text.empty())
		return {};
	std::string out = start();
	if (!open_ || items_.back().kind != kind) {
		out += close_open();
		ResponsesItem it;
		it.kind = kind;
		it.id   = make_responses_id(kind == ResponsesItem::Kind::Reasoning ? "rs_" : "msg_");
		items_.push_back(std::move(it));
		open_ = true;
		if (stream_) {
			const size_t idx          = items_.size() - 1u;
			const ResponsesItem &item = items_.back();
			JsonValue added = JsonValue::make_object();
			added["output_index"] = static_cast<int64_t>(idx);
			added["item"]         = item_json(item, "in_progress", true);
			out += event("response.output_item.added", std::move(added));
			JsonValue part = JsonValue::make_object();
			part["item_id"]       = item.id;
			part["output_index"]  = static_cast<int64_t>(idx);
			part["content_index"] = static_cast<int64_t>(0);
			part["part"]          = content_part(item, std::string());
			out += event("response.content_part.added", std::move(part));
		}
	}
	items_.back().text.append(text);
	if (stream_) {
		const bool reasoning = kind == ResponsesItem::Kind::Reasoning;
		JsonValue d = JsonValue::make_object();
		d["item_id"]       = items_.back().id;
		d["output_index"]  = static_cast<int64_t>(items_.size() - 1u);
		d["content_index"] = static_cast<int64_t>(0);
		d["delta"]         = std::string(text);
		if (!reasoning)
			d["logprobs"] = JsonValue::make_array();
		out += event(reasoning ? "response.reasoning_text.delta" : "response.output_text.delta", std::move(d));
	}
	return out;
}

std::string ResponsesBuilder::add_reasoning(std::string_view text)
{
	return add_run(ResponsesItem::Kind::Reasoning, text);
}

std::string ResponsesBuilder::add_text(std::string_view text)
{
	return add_run(ResponsesItem::Kind::Message, text);
}

std::string ResponsesBuilder::add_function_call(std::string call_id, std::string name, std::string arguments)
{
	std::string out = start();
	out += close_open();
	ResponsesItem it;
	it.kind      = ResponsesItem::Kind::FunctionCall;
	it.id        = make_responses_id("fc_");
	it.call_id   = std::move(call_id);
	it.name      = std::move(name);
	it.arguments = std::move(arguments);
	items_.push_back(std::move(it));
	if (!stream_)
		return out;
	const size_t idx          = items_.size() - 1u;
	const ResponsesItem &item = items_.back();
	JsonValue added = JsonValue::make_object();
	added["output_index"] = static_cast<int64_t>(idx);
	added["item"]         = item_json(item, "in_progress", true);
	out += event("response.output_item.added", std::move(added));

	JsonValue delta = JsonValue::make_object();
	delta["item_id"]      = item.id;
	delta["output_index"] = static_cast<int64_t>(idx);
	delta["delta"]        = item.arguments;
	out += event("response.function_call_arguments.delta", std::move(delta));

	JsonValue done = JsonValue::make_object();
	done["item_id"]      = item.id;
	done["output_index"] = static_cast<int64_t>(idx);
	done["name"]         = item.name;
	done["arguments"]    = item.arguments;
	out += event("response.function_call_arguments.done", std::move(done));

	JsonValue item_done = JsonValue::make_object();
	item_done["output_index"] = static_cast<int64_t>(idx);
	item_done["item"]         = item_json(item, "completed", false);
	out += event("response.output_item.done", std::move(item_done));
	return out;
}

std::string ResponsesBuilder::finish(bool incomplete, const ResponsesUsage &usage)
{
	std::string out = start();
	out += close_open();
	status_ = incomplete ? Status::Incomplete : Status::Completed;
	usage_  = usage;
	if (!stream_)
		return out;
	JsonValue fields = JsonValue::make_object();
	fields["response"] = response_object(true);
	out += event(incomplete ? "response.incomplete" : "response.completed", std::move(fields));
	return out;
}

std::string ResponsesBuilder::fail(const std::string &code, const std::string &message)
{
	std::string out = start();
	status_         = Status::Failed;
	error_code_     = code;
	error_message_  = message;
	if (!stream_)
		return out;
	JsonValue fields = JsonValue::make_object();
	fields["response"] = response_object(true);
	out += event("response.failed", std::move(fields));
	return out;
}

std::string ResponsesBuilder::response_json() const { return dump_compact(response_object(true)); }

} /* namespace cinder */
