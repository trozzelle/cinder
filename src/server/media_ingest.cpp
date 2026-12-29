/*
 * Cinder: engine/media_ingest.cpp
 *
 * Shared request media ingestion, pixel/count budget enforcement, multimodal
 * prompt placeholder expansion, and OpenAI / TTS reference audio decoding.
 */
#include "server/media_ingest.h"
#include "runtime/scheduler/scheduler.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <initializer_list>
#include <utility>

namespace cinder
{

namespace
{

int reject(std::string &err, std::string msg)
{
	err = std::move(msg);
	return -EINVAL;
}

std::string_view trim_ascii_sv(std::string_view s)
{
	size_t b = 0u;
	size_t e = s.size();
	while (b < e && std::isspace(static_cast<unsigned char>(s[b])))
		++b;
	while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1u])))
		--e;
	return s.substr(b, e - b);
}

bool starts_with_ci(std::string_view s, std::string_view prefix)
{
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
}

int ingest_video_core(std::string_view uri, VisionDetailLevel detail, const VideoLoadOptions &vopt,
                      bool native_video, MediaIngest &ing, ChatMessage *cm, const std::string &at,
                      size_t max_images, size_t max_videos, uint64_t max_decoded_pixels,
                      std::string &err)
{
	DecodedVideo vid;
	std::string ve;
	if (vision_load_video_uri(uri, vopt, vid, &ve) != 0) {
		err = at + ": " + (ve.empty() ? std::string("cannot load video") : ve);
		return -EINVAL;
	}
	if (!vision_decoded_video_pixels_within_budget(ing.images, ing.videos, vid,
	                                               max_decoded_pixels)) {
		err = "total decoded pixels in request exceed " +
		      (max_decoded_pixels >= 1024ull * 1024ull
		               ? (std::to_string(max_decoded_pixels / (1024ull * 1024ull)) +
		                  " MP limit")
		               : (std::to_string(max_decoded_pixels) + " pixel limit"));
		return -EINVAL;
	}
	if (native_video) {
		if (ing.videos.size() >= max_videos) {
			err = "too many videos in one request (at most " +
			      std::to_string(max_videos) + ")";
			return -EINVAL;
		}
		if (cm) {
			ChatContentPart part;
			part.kind = ChatContentPart::Kind::Video;
			part.video_index = ing.videos.size();
			cm->parts.push_back(std::move(part));
		}
		ing.videos.push_back(std::move(vid));
		ing.video_details.push_back(detail);
	} else {
		if (ing.images.size() + vid.frames.size() > max_images) {
			err = "too many images/frames in one request (at most " +
			      std::to_string(max_images) + ")";
			return -EINVAL;
		}
		for (DecodedImage &im : vid.frames) {
			if (cm) {
				ChatContentPart part;
				part.kind = ChatContentPart::Kind::Image;
				part.image_index = ing.images.size();
				cm->parts.push_back(std::move(part));
			}
			ing.images.push_back(std::move(im));
			ing.details.push_back(detail);
		}
	}
	return 0;
}

} /* namespace */

AudioDecodeOptions make_vlm_audio_options(const AudioVlmConfig &acfg)
{
	AudioDecodeOptions opt;
	opt.target_sample_rate = acfg.sample_rate > 0u ? acfg.sample_rate : 16000u;
	opt.max_raw_bytes = kDefaultMaxVlmAudioBytes;
	opt.max_duration_sec = kDefaultMaxVlmAudioSec;
	return opt;
}

MediaLoadOptions make_media_options(const EngineOptions &e)
{
	MediaLoadOptions m;
	m.allow_local_files = false;
	m.allow_remote_urls = e.allow_image_urls;
	m.max_pdf_pages = e.max_pdf_pages;
	m.pdf_dpi = e.pdf_dpi;
	return m;
}

VideoLoadOptions make_video_options(const EngineOptions &e)
{
	VideoLoadOptions v;
	v.allow_local_files = false;
	v.allow_remote_urls = e.allow_image_urls;
	v.fps = e.video_fps;
	v.min_frames = 2u;
	v.max_frames = e.max_video_frames;
	v.max_raw_bytes = e.max_video_bytes;
	return v;
}

VisionDetailLevel parse_detail_level(const JsonValue *d)
{
	if (d && d->is_string()) {
		if (d->as_string() == "low")
			return VisionDetailLevel::Low;
		if (d->as_string() == "high")
			return VisionDetailLevel::High;
	}
	return VisionDetailLevel::Auto;
}

int check_request_pixels(uint64_t already, const std::vector<DecodedImage> &more, std::string &err,
                         uint64_t max_pixels)
{
	uint64_t px = already;
	for (const DecodedImage &im : more) {
		const uint64_t im_px = static_cast<uint64_t>(im.width) * im.height;
		if (im_px > max_pixels || px > max_pixels - im_px) {
			if (max_pixels >= 1024ull * 1024ull) {
				err = "images in one request exceed the decoded pixel limit (at "
				      "most " +
				      std::to_string(max_pixels / (1024ull * 1024ull)) +
				      " megapixels in total)";
			} else {
				err = "images in one request exceed the decoded pixel limit (at "
				      "most " +
				      std::to_string(max_pixels) + " pixels in total)";
			}
			return -EINVAL;
		}
		px += im_px;
	}
	return 0;
}

uint64_t decoded_pixels(const std::vector<DecodedImage> &imgs,
                        const std::vector<DecodedVideo> &vids)
{
	uint64_t px = 0u;
	for (const DecodedImage &im : imgs)
		px += static_cast<uint64_t>(im.width) * im.height;
	for (const DecodedVideo &v : vids)
		for (const DecodedImage &im : v.frames)
			px += static_cast<uint64_t>(im.width) * im.height;
	return px;
}

int media_append_images(std::vector<DecodedImage> &decoded, VisionDetailLevel detail,
                        size_t max_images, uint64_t max_decoded_pixels,
                        std::vector<DecodedImage> &images, std::vector<VisionDetailLevel> &details,
                        const std::vector<DecodedVideo> &videos, ChatMessage *cm, std::string &err)
{
	if (images.size() + decoded.size() > max_images) {
		err = "too many images/pages in one request (at most " +
		      std::to_string(max_images) + ")";
		return -EINVAL;
	}
	if (check_request_pixels(decoded_pixels(images, videos), decoded, err,
	                         max_decoded_pixels) != 0)
		return -EINVAL;
	for (DecodedImage &im : decoded) {
		if (cm) {
			ChatContentPart part;
			part.kind = ChatContentPart::Kind::Image;
			part.image_index = images.size();
			cm->parts.push_back(std::move(part));
		}
		images.push_back(std::move(im));
		details.push_back(detail);
	}
	return 0;
}

int ingest_media(std::string_view uri, bool allow_raw_base64, VisionDetailLevel detail,
                 const MediaLoadOptions &opt, MediaIngest &ing, ChatMessage &cm,
                 const std::string &at, std::string &err, size_t max_images,
                 uint64_t max_decoded_pixels)
{
	std::vector<DecodedImage> decoded;
	std::string e;
	if (vision_load_media_uri(uri, opt, decoded, &e, allow_raw_base64) != 0) {
		err = at + ": " + (e.empty() ? std::string("cannot load media") : e);
		return -EINVAL;
	}
	return media_append_images(decoded, detail, max_images, max_decoded_pixels, ing.images,
	                           ing.details, ing.videos, &cm, err);
}

int ingest_video(std::string_view uri, VisionDetailLevel detail, const JsonValue *fps_v,
                 const JsonValue *max_frames_v, const VideoLoadOptions &base_opt, bool native_video,
                 MediaIngest &ing, ChatMessage &cm, const std::string &at, std::string &err,
                 size_t max_images, size_t max_videos, uint64_t max_decoded_pixels)
{
	if (cm.role == "system") {
		err = at + ": system messages cannot contain videos";
		return -EINVAL;
	}
	if (cm.role != "user") {
		err = at + ": only user messages can contain videos";
		return -EINVAL;
	}
	VideoLoadOptions vopt = base_opt;
	if (fps_v && !fps_v->is_null()) {
		if (!fps_v->is_number()) {
			err = at + ".fps: must be a number in [0.1, 30.0]";
			return -EINVAL;
		}
		const double fv = fps_v->as_double(0.0);
		if (!std::isfinite(fv) || fv < 0.1 || fv > 30.0) {
			err = at + ".fps: must be in [0.1, 30.0]";
			return -EINVAL;
		}
		vopt.fps = fv;
	}
	const bool explicit_max_frames = (max_frames_v && !max_frames_v->is_null());
	if (explicit_max_frames) {
		if (!max_frames_v->is_int()) {
			err = at + ".max_frames: must be an integer";
			return -EINVAL;
		}
		const int64_t mv = max_frames_v->as_int(0);
		if (mv < 1 || static_cast<uint64_t>(mv) > vopt.max_frames) {
			err = at + ".max_frames: must be in [1, " +
			      std::to_string(vopt.max_frames) + "]";
			return -EINVAL;
		}
		vopt.max_frames = static_cast<uint32_t>(mv);
	}
	if (native_video) {
		if (ing.videos.size() >= max_videos) {
			err = "too many videos in one request (at most " +
			      std::to_string(max_videos) + ")";
			return -EINVAL;
		}
	} else {
		if (ing.images.size() >= max_images) {
			err = "too many images/frames in one request (at most " +
			      std::to_string(max_images) + ")";
			return -EINVAL;
		}
		const uint32_t remaining = static_cast<uint32_t>(max_images - ing.images.size());
		if (explicit_max_frames && vopt.max_frames > remaining) {
			err = "too many images/frames in one request (at most " +
			      std::to_string(max_images) + ")";
			return -EINVAL;
		}
		vopt.max_frames = std::min<uint32_t>(vopt.max_frames, remaining);
		vopt.min_frames = std::min<uint32_t>(vopt.min_frames, vopt.max_frames);
	}

	return ingest_video_core(uri, detail, vopt, native_video, ing, &cm, at, max_images,
	                         max_videos, max_decoded_pixels, err);
}

int media_ingest_image(const std::string &uri, VisionDetailLevel detail, bool allow_raw_base64,
                       const MediaIngestLimits &limits, MediaIngest &ingest, std::string *err)
{
	MediaLoadOptions opt;
	opt.allow_local_files = false;
	opt.allow_remote_urls = limits.allow_remote_urls;
	opt.max_pdf_pages = limits.max_pdf_pages;
	opt.pdf_dpi = limits.pdf_dpi;
	if (limits.max_raw_bytes > 0u)
		opt.max_raw_bytes = limits.max_raw_bytes;

	std::vector<DecodedImage> decoded;
	std::string e;
	if (vision_load_media_uri(uri, opt, decoded, &e, allow_raw_base64) != 0) {
		if (err)
			*err = e.empty() ? std::string("cannot load media") : e;
		return -EINVAL;
	}
	std::string aerr;
	const int rc =
		media_append_images(decoded, detail, limits.max_images, limits.max_decoded_pixels,
	                            ingest.images, ingest.details, ingest.videos, nullptr, aerr);
	if (rc != 0 && err)
		*err = aerr;
	return rc;
}

int media_ingest_video(const std::string &uri, double fps, uint32_t max_frames,
                       VisionDetailLevel detail, bool is_user_role, bool native_video_supported,
                       const MediaIngestLimits &limits, MediaIngest &ingest, std::string *err)
{
	if (!is_user_role) {
		if (err)
			*err = "only user messages can contain videos";
		return -EINVAL;
	}
	if (!std::isfinite(fps) || fps < 0.1 || fps > 30.0) {
		if (err)
			*err = "fps: must be in [0.1, 30.0]";
		return -EINVAL;
	}
	VideoLoadOptions vopt;
	vopt.allow_local_files = false;
	vopt.allow_remote_urls = limits.allow_remote_urls;
	vopt.fps = fps;
	vopt.min_frames = 2u;
	vopt.max_frames = limits.default_max_frames;
	vopt.max_raw_bytes = limits.max_video_bytes;
	if (limits.max_raw_bytes > 0u)
		vopt.max_raw_bytes = limits.max_raw_bytes;

	if (max_frames < 1u || max_frames > vopt.max_frames) {
		if (err) {
			*err = "max_frames: must be in [1, " + std::to_string(vopt.max_frames) +
			       "]";
		}
		return -EINVAL;
	}
	vopt.max_frames = max_frames;

	if (native_video_supported) {
		if (ingest.videos.size() >= limits.max_videos) {
			if (err) {
				*err = "too many videos in one request (at most " +
				       std::to_string(limits.max_videos) + ")";
			}
			return -EINVAL;
		}
	} else {
		if (ingest.images.size() >= limits.max_images) {
			if (err) {
				*err = "too many images/frames in one request (at most " +
				       std::to_string(limits.max_images) + ")";
			}
			return -EINVAL;
		}
		const uint32_t remaining =
			static_cast<uint32_t>(limits.max_images - ingest.images.size());
		if (vopt.max_frames > remaining) {
			if (err) {
				*err = "too many images/frames in one request (at most " +
				       std::to_string(limits.max_images) + ")";
			}
			return -EINVAL;
		}
		vopt.min_frames = std::min<uint32_t>(vopt.min_frames, vopt.max_frames);
	}

	std::string verr;
	const int rc = ingest_video_core(uri, detail, vopt, native_video_supported, ingest, nullptr,
	                                 "video", limits.max_images, limits.max_videos,
	                                 limits.max_decoded_pixels, verr);
	if (rc != 0 && err)
		*err = verr;
	return rc;
}

int expand_media_prompt(const Tokenizer &tok, const VisionConfig &cfg,
                        const std::vector<DecodedImage> &images,
                        const std::vector<VisionDetailLevel> &image_details,
                        const std::vector<DecodedVideo> &videos,
                        const std::vector<VisionDetailLevel> &video_details,
                        std::vector<int32_t> &ids, std::vector<VisionImageSpan> &spans,
                        std::string &err)
{
	std::vector<VisionGridGeometry> geoms(images.size());
	for (size_t i = 0u; i < images.size(); i++) {
		err.clear();
		const VisionDetailLevel d =
			(i < image_details.size()) ? image_details[i] : VisionDetailLevel::Auto;
		if (vision_compute_grid(cfg, images[i].width, images[i].height, d, geoms[i],
		                        &err) != 0) {
			if (err.empty())
				err = "cannot compute the image grid";
			return -EINVAL;
		}
	}
	std::vector<VideoPromptSpec> vspecs(videos.size());
	for (size_t i = 0u; i < videos.size(); i++) {
		err.clear();
		if (videos[i].frames.empty()) {
			err = "empty video";
			return -EINVAL;
		}
		const VisionDetailLevel d =
			(i < video_details.size()) ? video_details[i] : VisionDetailLevel::Auto;
		if (vision_compute_video_grid(cfg, static_cast<uint32_t>(videos[i].frames.size()),
		                              videos[i].frames[0].width, videos[i].frames[0].height,
		                              d, vspecs[i].geom, &err) != 0) {
			if (err.empty())
				err = "cannot compute the video grid";
			return -EINVAL;
		}
		vspecs[i].slice_timestamps_sec = vision_video_slice_timestamps(
			videos[i].timestamps_sec, cfg.temporal_patch_size);
		if (vspecs[i].slice_timestamps_sec.size() != vspecs[i].geom.grid_t)
			vspecs[i].slice_timestamps_sec.assign(vspecs[i].geom.grid_t, 0.0);
	}
	std::vector<int32_t> expanded;
	err.clear();
	if (tok.expand_multimodal_prompt(cfg, geoms, vspecs, ids, expanded, spans, &err) != 0) {
		if (err.empty())
			err = "cannot expand multimodal placeholders";
		return -EINVAL;
	}
	ids = std::move(expanded);
	return 0;
}

int expand_image_prompt(const Tokenizer &tok, const VisionConfig &cfg,
                        const std::vector<DecodedImage> &images,
                        const std::vector<VisionDetailLevel> &details, std::vector<int32_t> &ids,
                        std::vector<VisionImageSpan> &spans, std::string &err)
{
	return expand_media_prompt(tok, cfg, images, details, {}, {}, ids, spans, err);
}

int attach_media(const Tokenizer &tok, const VisionConfig &cfg, std::vector<DecodedImage> &images,
                 std::vector<VisionDetailLevel> &image_details, std::vector<DecodedVideo> &videos,
                 std::vector<VisionDetailLevel> &video_details, GenerateRequest &req,
                 std::string &err)
{
	DecodedVideo empty_vid;
	if (!vision_decoded_video_pixels_within_budget(images, videos, empty_vid)) {
		err = "total decoded pixels in request exceed " +
		      std::to_string(kMaxRequestDecodedPixels / (1024ull * 1024ull)) + " MP limit";
		return -EINVAL;
	}
	if (expand_media_prompt(tok, cfg, images, image_details, videos, video_details,
	                        req.prompt_ids, req.image_spans, err) != 0)
		return -EINVAL;
	/* The system prefix checkpoint is only valid ahead of the first visual span. */
	if (!req.image_spans.empty() &&
	    req.prefix_checkpoint_pos > req.image_spans.front().token_offset)
		req.prefix_checkpoint_pos = 0u;
	req.images = std::move(images);
	req.image_details = std::move(image_details);
	req.videos = std::move(videos);
	req.video_details = std::move(video_details);
	return 0;
}

int attach_vlm_audio(const Tokenizer &tok, const AudioVlmConfig &acfg,
                     std::vector<DecodedAudio> &audios, GenerateRequest &req, std::string &err)
{
	std::vector<uint32_t> counts(audios.size(), 0u);
	for (size_t i = 0u; i < audios.size(); ++i) {
		counts[i] = acfg.compute_soft_token_count_for_samples(audios[i].pcm.size());
		if (counts[i] == 0u) {
			err = "decoded audio clip is too short to produce audio tokens";
			return -EINVAL;
		}
	}
	std::vector<int32_t> expanded;
	err.clear();
	if (tok.expand_audio_prompt(acfg, counts, req.prompt_ids, expanded, req.audio_spans,
	                            req.image_spans.empty() ? nullptr : &req.image_spans,
	                            &err) != 0) {
		if (err.empty())
			err = "cannot expand audio placeholders";
		return -EINVAL;
	}
	req.prompt_ids = std::move(expanded);
	if (!req.audio_spans.empty() &&
	    req.prefix_checkpoint_pos > req.audio_spans.front().prompt_offset) {
		req.prefix_checkpoint_pos = 0u;
	}
	req.audios = std::move(audios);
	return 0;
}

int32_t image_placeholder_id(const Tokenizer &tok, const VisionConfig &cfg)
{
	if (cfg.image_token_id >= 0)
		return cfg.image_token_id;
	std::initializer_list<const char *> names;
	switch (cfg.arch) {
	case VisionArch::Qwen3Vl:
		names = {"<|image_pad|>", "<|vision_pad|>"};
		break;
	case VisionArch::Pixtral:
		names = {"[IMG]"};
		break;
	case VisionArch::SigLip:
		names = {"<image_soft_token>", "<start_of_image>"};
		break;
	case VisionArch::Gemma4:
		names = {"<|image|>", "<image_soft_token>", "<start_of_image>"};
		break;
	case VisionArch::Llama4:
		names = {"<|image|>"};
		break;
	default:
		names = {};
		break;
	}
	for (const char *n : names)
		if (const int32_t id = tok.find_special_token_id(n); id >= 0)
			return id;
	return tok.find_special_token_id("<image>");
}

int media_decode_ref_audio_uri(const std::string &b64_or_uri, std::vector<uint8_t> &bytes_out,
                               std::string &ext_hint_out, std::string *err)
{
	bytes_out.clear();
	ext_hint_out = "wav";
	std::string_view b64 = trim_ascii_sv(b64_or_uri);
	if (b64.size() > 5u && starts_with_ci(b64, "data:")) {
		const size_t comma = b64.find(',');
		if (comma == std::string_view::npos) {
			if (err)
				*err = "'ref_audio' data URI is missing ',' separator";
			return -EINVAL;
		}
		std::string meta_lc;
		meta_lc.reserve(comma - 5u);
		for (size_t i = 5u; i < comma; ++i) {
			unsigned char c = static_cast<unsigned char>(b64[i]);
			meta_lc.push_back(
				static_cast<char>((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c));
		}
		if (meta_lc.find(";base64") == std::string::npos) {
			if (err)
				*err = "'ref_audio' data URI must be base64-encoded";
			return -EINVAL;
		}
		if (meta_lc.find("audio/mpeg") != std::string::npos ||
		    meta_lc.find("audio/mp3") != std::string::npos)
			ext_hint_out = "mp3";
		else if (meta_lc.find("audio/flac") != std::string::npos)
			ext_hint_out = "flac";
		else if (meta_lc.find("audio/mp4") != std::string::npos ||
		         meta_lc.find("audio/m4a") != std::string::npos ||
		         meta_lc.find("audio/aac") != std::string::npos)
			ext_hint_out = "m4a";
		else if (meta_lc.find("audio/ogg") != std::string::npos)
			ext_hint_out = "ogg";
		b64 = b64.substr(comma + 1u);
	}
	if (b64.empty()) {
		if (err)
			*err = "'ref_audio' must be non-empty base64 audio bytes";
		return -EINVAL;
	}
	return vision_decode_base64(b64, bytes_out, kDefaultMaxRefAudioBytes, err);
}

int decode_ref_audio_b64_or_data_uri(std::string_view raw, std::vector<uint8_t> &out_bytes,
                                     std::string &out_hint, std::string *err)
{
	std::string ext;
	const int rc = media_decode_ref_audio_uri(std::string(raw), out_bytes, ext, err);
	out_hint = "ref." + (ext.empty() ? std::string("wav") : ext);
	return rc;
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

int media_decode_openai_input_audio(const JsonValue &audio_obj, std::vector<float> &pcm_out,
                                    std::string *err)
{
	pcm_out.clear();
	AudioDecodeOptions opt;
	opt.target_sample_rate = 16000u;
	opt.max_raw_bytes = kDefaultMaxVlmAudioBytes;
	opt.max_duration_sec = kDefaultMaxVlmAudioSec;
	DecodedAudio decoded;
	std::string derr;
	const int rc = decode_openai_input_audio_part(audio_obj, "input_audio", opt, decoded, derr);
	if (rc != 0) {
		if (err)
			*err = derr;
		return rc;
	}
	pcm_out = std::move(decoded.pcm);
	return 0;
}

} /* namespace cinder */
