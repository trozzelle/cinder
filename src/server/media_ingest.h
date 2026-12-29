/*
 * Cinder: engine/media_ingest.h
 *
 * Shared request media ingestion, pixel/count budget enforcement, multimodal
 * prompt placeholder expansion, and OpenAI / TTS reference audio decoding
 * across HTTP server adapters.
 */
#ifndef CINDER_ENGINE_MEDIA_INGEST_H
#define CINDER_ENGINE_MEDIA_INGEST_H

#include "core/audio_config.h"
#include "modalities/audio/audio_decode.h"
#include "core/audio_vlm_config.h"
#include "core/engine_options.h"
#include "base/json.h"
#include "text/tokenizer.h"
#include "core/vision_config.h"
#include "modalities/vision/vision_image.h"
#include "modalities/vision/vision_preprocess.h"
#include "modalities/vision/vision_video.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cinder
{

struct EngineOptions;
struct GenerateRequest;

inline constexpr size_t kMaxRequestImages =
	32u; /* decoded images + PDF pages per request, all adapters */
inline constexpr size_t kMaxRequestVideos = 4u; /* native video clips per request */

inline constexpr const char *kNoVisionMessage =
	"image/video input requires a vision-capable model (one loaded with an mmproj or "
	"embedded vision tensors)";
inline constexpr const char *kNoAudioVlmMessage =
	"input_audio requires an audio-capable VLM (e.g. Gemma 4 E2B/E4B or Qwen2.5-Omni)";

struct MediaIngestLimits {
	size_t max_images = kMaxRequestImages;
	size_t max_videos = kMaxRequestVideos;
	uint64_t max_decoded_pixels = kMaxRequestDecodedPixels;
	bool allow_remote_urls = false;
	size_t max_raw_bytes = 0u;
	uint32_t max_pdf_pages = 16u;
	uint32_t pdf_dpi = 150u;
	double default_video_fps = 1.0;
	uint32_t default_max_frames = 32u;
	size_t max_video_bytes = 64u * 1024u * 1024u;
};

/* Decoded images, videos, and audio clips of one request, in prompt marker order. */
struct MediaIngest {
	std::vector<DecodedImage> images;
	std::vector<VisionDetailLevel> details;
	std::vector<DecodedVideo> videos;
	std::vector<VisionDetailLevel> video_details;
	std::vector<DecodedAudio> audios;
};

AudioDecodeOptions make_vlm_audio_options(const AudioVlmConfig &acfg);
MediaLoadOptions make_media_options(const EngineOptions &e);
VideoLoadOptions make_video_options(const EngineOptions &e);
VisionDetailLevel parse_detail_level(const JsonValue *d);

/* Rejects a request whose decoded images/pages exceed max_pixels in total. */
int check_request_pixels(uint64_t already, const std::vector<DecodedImage> &more, std::string &err,
                         uint64_t max_pixels = kMaxRequestDecodedPixels);

uint64_t decoded_pixels(const std::vector<DecodedImage> &imgs,
                        const std::vector<DecodedVideo> &vids = {});

/* Validates image count and pixel budget on `decoded`, then appends into `images`/`details` (and `cm->parts` when non-null). */
int media_append_images(std::vector<DecodedImage> &decoded, VisionDetailLevel detail,
                        size_t max_images, uint64_t max_decoded_pixels,
                        std::vector<DecodedImage> &images, std::vector<VisionDetailLevel> &details,
                        const std::vector<DecodedVideo> &videos, ChatMessage *cm, std::string &err);

/* Loads one media URI (data URI, URL or bare base64) and appends its images / PDF pages to `ing` and `cm`. */
int ingest_media(std::string_view uri, bool allow_raw_base64, VisionDetailLevel detail,
                 const MediaLoadOptions &opt, MediaIngest &ing, ChatMessage &cm,
                 const std::string &at, std::string &err, size_t max_images = kMaxRequestImages,
                 uint64_t max_decoded_pixels = kMaxRequestDecodedPixels);

/* Loads one video URI and appends either a native DecodedVideo (Qwen3-VL) or sequential frames (Pixtral/SigLIP). */
int ingest_video(std::string_view uri, VisionDetailLevel detail, const JsonValue *fps_v,
                 const JsonValue *max_frames_v, const VideoLoadOptions &base_opt, bool native_video,
                 MediaIngest &ing, ChatMessage &cm, const std::string &at, std::string &err,
                 size_t max_images = kMaxRequestImages, size_t max_videos = kMaxRequestVideos,
                 uint64_t max_decoded_pixels = kMaxRequestDecodedPixels);

/* Direct MediaIngest entrypoints with explicit MediaIngestLimits (HTTP adapters & unit tests). */
int media_ingest_image(const std::string &uri, VisionDetailLevel detail, bool allow_raw_base64,
                       const MediaIngestLimits &limits, MediaIngest &ingest,
                       std::string *err = nullptr);

int media_ingest_video(const std::string &uri, double fps, uint32_t max_frames,
                       VisionDetailLevel detail, bool is_user_role, bool native_video_supported,
                       const MediaIngestLimits &limits, MediaIngest &ingest,
                       std::string *err = nullptr);

/*
 * Expands the one-marker-per-image/video prompt `ids` into the visual placeholder runs the vision
 * towers fill, from pure grid geometry (no pixel work, no ViT), and returns the spans.
 */
int expand_media_prompt(const Tokenizer &tok, const VisionConfig &cfg,
                        const std::vector<DecodedImage> &images,
                        const std::vector<VisionDetailLevel> &image_details,
                        const std::vector<DecodedVideo> &videos,
                        const std::vector<VisionDetailLevel> &video_details,
                        std::vector<int32_t> &ids, std::vector<VisionImageSpan> &spans,
                        std::string &err);

int expand_image_prompt(const Tokenizer &tok, const VisionConfig &cfg,
                        const std::vector<DecodedImage> &images,
                        const std::vector<VisionDetailLevel> &details, std::vector<int32_t> &ids,
                        std::vector<VisionImageSpan> &spans, std::string &err);

/* Expands req.prompt_ids and hands decoded images and videos to the engine request. */
int attach_media(const Tokenizer &tok, const VisionConfig &cfg, std::vector<DecodedImage> &images,
                 std::vector<VisionDetailLevel> &image_details, std::vector<DecodedVideo> &videos,
                 std::vector<VisionDetailLevel> &video_details, GenerateRequest &req,
                 std::string &err);

/* Expands audio placeholders in req.prompt_ids (shifting any vision spans) and attaches audio clips. */
int attach_vlm_audio(const Tokenizer &tok, const AudioVlmConfig &acfg,
                     std::vector<DecodedAudio> &audios, GenerateRequest &req, std::string &err);

/* The family's single-image placeholder token (what a raw prompt holds one of per image), or -1. */
int32_t image_placeholder_id(const Tokenizer &tok, const VisionConfig &cfg);

/*
 * Decodes a TTS reference audio base64 string or `data:audio/...;base64,...` URI, returning raw
 * audio bytes and bare extension hint (`"wav"`, `"mp3"`, `"flac"`, `"m4a"`, `"ogg"`).
 */
int media_decode_ref_audio_uri(const std::string &b64_or_uri, std::vector<uint8_t> &bytes_out,
                               std::string &ext_hint_out, std::string *err = nullptr);

/* Legacy filename-hint wrapper returning `"ref.<ext>"` for `audio_decode_bytes`. */
int decode_ref_audio_b64_or_data_uri(std::string_view raw, std::vector<uint8_t> &out_bytes,
                                     std::string &out_hint, std::string *err = nullptr);

/*
 * Validates and decodes an OpenAI `input_audio` content part (`{"input_audio": {"data": ..., "format": ...}}`
 * or flattened `{"data": ..., "format": ...}`). Accepts raw base64 or an optional `data:audio/...;base64,`
 * URI prefix; validates `format` as 1..16 ASCII alphanumeric characters (`[A-Za-z0-9]`).
 */
int decode_openai_input_audio_part(const JsonValue &part, const std::string &path,
                                   const AudioDecodeOptions &audio_opt, DecodedAudio &out,
                                   std::string &err);

int media_decode_openai_input_audio(const JsonValue &audio_obj, std::vector<float> &pcm_out,
                                    std::string *err = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_MEDIA_INGEST_H */
