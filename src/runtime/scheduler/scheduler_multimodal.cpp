#include "runtime/scheduler/internal/scheduler_impl.h"
#include "modalities/vision/vision_preprocess.h"
#include "runtime/cache/prefix_disk_store.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace cinder
{
using namespace scheduler_internal;

namespace
{

inline bool is_zero_sha256(const std::array<uint8_t, 32> &h)
{
	for (uint8_t b : h) {
		if (b != 0u)
			return false;
	}
	return true;
}

inline void put_le32(uint8_t *dst, uint32_t v)
{
	dst[0] = static_cast<uint8_t>(v & 0xFFu);
	dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
	dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
	dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline std::array<uint8_t, 32> domain_tag_video_sha256(const std::array<uint8_t, 32> &vid_sha)
{
	static constexpr char kTag[] = "cinder:video";
	static_assert(sizeof(kTag) - 1u == 12u, "unexpected video domain tag length");
	uint8_t buf[12u + 32u];
	std::memcpy(buf, kTag, 12u);
	std::memcpy(buf + 12u, vid_sha.data(), 32u);
	return sha256_bytes(buf, sizeof(buf));
}

} /* namespace */

int DualGpuEngine::prepare_vision_request(BatchSubmitItem &item, std::string *err)
{
	GenerateRequest &req = item.req;
	if (!vision_backend_) {
		set_err(err, "request contains multimodal media but no vision model is loaded");
		return -ENOTSUP;
	}
	const uint32_t n_prompt = static_cast<uint32_t>(req.prompt_ids.size());
	if (req.image_spans.empty()) {
		set_err(err, "request contains multimodal media but no image spans");
		return -EINVAL;
	}

	auto pv = std::make_shared<PreparedVision>();
	pv->d_model = cfg_.d_model;
	pv->spans = req.image_spans;
	pv->outputs.reserve(req.image_spans.size());

	/* Per-request memos so one image or video referenced by several spans is encoded once even with cache off. */
	std::vector<std::shared_ptr<const VisionOutput>> img_memo(req.images.size());
	std::vector<uint32_t> img_w(req.images.size(), 0u), img_h(req.images.size(), 0u);
	std::vector<std::shared_ptr<const VisionOutput>> vid_memo(req.videos.size());
	std::vector<uint32_t> vid_w(req.videos.size(), 0u), vid_h(req.videos.size(), 0u),
		vid_gt(req.videos.size(), 0u);
	std::vector<uint32_t> span_w(req.image_spans.size(), 0u),
		span_h(req.image_spans.size(), 0u), span_gt(req.image_spans.size(), 1u);

	auto validate_vision_output = [&](const VisionOutput &vo,
	                                  const VisionGridGeometry &geom) -> int {
		if (vo.d_model != cfg_.d_model || vo.n_tokens != geom.n_visual_tokens ||
		    vo.grid_t != geom.grid_t || vo.grid_h != geom.merged_h ||
		    vo.grid_w != geom.merged_w ||
		    vo.embeddings.size() != static_cast<size_t>(vo.n_tokens) * vo.d_model) {
			set_err(err, "vision embedding shape does not match the text model");
			return -EINVAL;
		}
		for (const auto &ds : vo.deepstack) {
			if (ds.first >= cfg_.n_layers || ds.second.size() != vo.embeddings.size()) {
				set_err(err, "invalid DeepStack embedding output");
				return -EINVAL;
			}
		}
		return 0;
	};

	auto encode_or_cache = [&](const std::array<uint8_t, 32> &cache_sha256,
	                           const VisionGridGeometry &geom, const auto &preprocess_fn,
	                           std::shared_ptr<const VisionOutput> &out) -> int {
		VisionEmbedCacheKey ck;
		ck.model_fp = vision_model_fp_;
		ck.image_sha256 = cache_sha256;
		ck.resized_w = geom.resized_w;
		ck.resized_h = geom.resized_h;
		ck.grid_t = geom.grid_t;
		if (vision_embed_cache_ && vision_embed_cache_->enabled())
			out = vision_embed_cache_->get(ck);
		if (!out) {
			std::string verr;
			PreprocessedImage pre;
			auto fresh = std::make_shared<VisionOutput>();
			int rc;
			std::function<void()> on_heartbeat;
			if (item.on_prefill_progress) {
				const auto &cb = item.on_prefill_progress;
				on_heartbeat = [&cb]() { cb(0u, 0u, 0u); };
			}
			{
				std::lock_guard<std::mutex> lk(vision_encode_mu_);
				rc = preprocess_fn(pre, &verr);
				if (rc == 0)
					rc = vision_backend_->encode(pre, *fresh, &verr,
					                             on_heartbeat);
			}
			if (rc != 0) {
				set_err(err, "vision encode failed: " + verr);
				return rc;
			}
			rc = validate_vision_output(*fresh, geom);
			if (rc != 0)
				return rc;
			out = std::move(fresh);
			if (vision_embed_cache_ && vision_embed_cache_->enabled())
				vision_embed_cache_->put(ck, out);
		} else {
			const int rc = validate_vision_output(*out, geom);
			if (rc != 0)
				return rc;
		}
		return 0;
	};

	for (size_t si = 0u; si < req.image_spans.size(); si++) {
		const VisionImageSpan &sp = req.image_spans[si];
		if (sp.n_tokens == 0u) {
			set_err(err, "image span has no visual tokens");
			return -EINVAL;
		}
		if (!sp.explicit_token_offsets.empty()) {
			if (sp.explicit_token_offsets.size() != sp.n_tokens) {
				set_err(err, "image span explicit offsets do not match n_tokens");
				return -EINVAL;
			}
			for (uint32_t off : sp.explicit_token_offsets) {
				if (off >= n_prompt) {
					set_err(err, "image span offset outside prompt");
					return -EINVAL;
				}
			}
		} else if (sp.token_offset >= n_prompt ||
		           sp.n_tokens > n_prompt - sp.token_offset) {
			set_err(err, "image span outside prompt");
			return -EINVAL;
		}

		if (!sp.is_video) {
			if (sp.image_index >= req.images.size()) {
				set_err(err, "image span references a missing image");
				return -EINVAL;
			}
			if (sp.slice_offset != 0u) {
				set_err(err, "image span must have slice_offset == 0");
				return -EINVAL;
			}
			const uint32_t ii = sp.image_index;
			DecodedImage &img = req.images[ii];
			const VisionDetailLevel detail = (ii < req.image_details.size())
			                                         ? req.image_details[ii]
			                                         : VisionDetailLevel::Auto;
			if (!img_memo[ii]) {
				const uint64_t img_px = static_cast<uint64_t>(img.width) *
				                        static_cast<uint64_t>(img.height);
				if (img.width == 0u || img.height == 0u ||
				    img_px > static_cast<uint64_t>(
						     std::numeric_limits<size_t>::max() / 3u) ||
				    img.rgb.size() != static_cast<size_t>(img_px) * 3u) {
					set_err(err, "image has invalid dimensions or RGB8 buffer");
					return -EINVAL;
				}
				if (is_zero_sha256(img.sha256))
					vision_compute_image_sha256(img);
				std::string verr;
				VisionGridGeometry geom;
				if (vision_compute_grid(vision_cfg_, img.width, img.height, detail,
				                        geom, &verr) != 0) {
					set_err(err, "image geometry failed: " + verr);
					return -EINVAL;
				}
				std::shared_ptr<const VisionOutput> out;
				const int rc = encode_or_cache(
					img.sha256, geom,
					[&](PreprocessedImage &pre, std::string *e) {
						return vision_preprocess_image(vision_cfg_, img,
					                                       detail, pre, e);
					},
					out);
				if (rc != 0)
					return rc;
				img_memo[ii] = std::move(out);
				img_w[ii] = geom.resized_w;
				img_h[ii] = geom.resized_h;
			}
			if (img_memo[ii]->n_tokens != sp.n_tokens) {
				set_err(err, "image span token count (" +
				                     std::to_string(sp.n_tokens) +
				                     ") does not match encoded visual tokens (" +
				                     std::to_string(img_memo[ii]->n_tokens) + ")");
				return -EINVAL;
			}
			pv->outputs.push_back(img_memo[ii]);
			span_w[si] = img_w[ii];
			span_h[si] = img_h[ii];
			span_gt[si] = 1u;
		} else {
			if (sp.video_index >= req.videos.size()) {
				set_err(err, "video span references a missing video");
				return -EINVAL;
			}
			const uint32_t vi = sp.video_index;
			DecodedVideo &vid = req.videos[vi];
			const VisionDetailLevel detail = (vi < req.video_details.size())
			                                         ? req.video_details[vi]
			                                         : VisionDetailLevel::Auto;
			if (!vid_memo[vi]) {
				if (vid.frames.empty() ||
				    vid.frames.size() > std::numeric_limits<uint32_t>::max()) {
					set_err(err, "video has invalid frame count");
					return -EINVAL;
				}
				const uint32_t n_frames = static_cast<uint32_t>(vid.frames.size());
				const uint32_t w = vid.frames[0].width;
				const uint32_t h = vid.frames[0].height;
				if (w == 0u || h == 0u) {
					set_err(err, "video has empty frame");
					return -EINVAL;
				}
				const uint64_t frame_px =
					static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
				if (frame_px > static_cast<uint64_t>(
						       std::numeric_limits<size_t>::max() / 3u) ||
				    n_frames > std::numeric_limits<uint64_t>::max() / frame_px) {
					set_err(err, "video frame RGB buffer size overflow");
					return -EINVAL;
				}
				const size_t expected_rgb = static_cast<size_t>(frame_px) * 3u;
				for (const DecodedImage &f : vid.frames) {
					if (f.width != w || f.height != h ||
					    f.rgb.size() != expected_rgb) {
						set_err(err, "video frames must have uniform "
						             "dimensions and valid RGB8 buffers");
						return -EINVAL;
					}
				}
				if (is_zero_sha256(vid.sha256)) {
					for (DecodedImage &f : vid.frames) {
						if (is_zero_sha256(f.sha256))
							vision_compute_image_sha256(f);
					}
					vision_compute_video_sha256(vid);
				}
				std::string verr;
				VisionGridGeometry geom;
				if (vision_compute_video_grid(vision_cfg_, n_frames, w, h, detail,
				                              geom, &verr) != 0) {
					set_err(err, "video geometry failed: " + verr);
					return -EINVAL;
				}
				const std::array<uint8_t, 32> cache_sha =
					domain_tag_video_sha256(vid.sha256);
				std::shared_ptr<const VisionOutput> out;
				const int rc = encode_or_cache(
					cache_sha, geom,
					[&](PreprocessedImage &pre, std::string *e) {
						return vision_preprocess_video(vision_cfg_, vid,
					                                       detail, pre, e);
					},
					out);
				if (rc != 0)
					return rc;
				vid_memo[vi] = std::move(out);
				vid_w[vi] = geom.resized_w;
				vid_h[vi] = geom.resized_h;
				vid_gt[vi] = geom.grid_t;
			}
			const VisionOutput &vo = *vid_memo[vi];
			const uint64_t slice_tokens =
				static_cast<uint64_t>(vo.grid_h) * static_cast<uint64_t>(vo.grid_w);
			if (sp.grid_h != vo.grid_h || sp.grid_w != vo.grid_w ||
			    slice_tokens == 0u || sp.grid_t == 0u ||
			    static_cast<uint64_t>(sp.grid_t) * slice_tokens != sp.n_tokens ||
			    (sp.slice_offset % slice_tokens) != 0u ||
			    static_cast<uint64_t>(sp.slice_offset) + sp.n_tokens > vo.n_tokens) {
				set_err(err, "video span geometry or slice alignment is invalid");
				return -EINVAL;
			}
			for (const auto &ds : vo.deepstack) {
				if (ds.first >= cfg_.n_layers ||
				    ds.second.size() !=
				            static_cast<size_t>(vo.n_tokens) * vo.d_model ||
				    (static_cast<uint64_t>(sp.slice_offset) + sp.n_tokens) *
				                    vo.d_model >
				            ds.second.size()) {
					set_err(err,
					        "video span exceeds DeepStack embedding bounds");
					return -EINVAL;
				}
			}
			pv->outputs.push_back(vid_memo[vi]);
			span_w[si] = vid_w[vi];
			span_h[si] = vid_h[vi];
			span_gt[si] = vid_gt[vi];
		}
	}

	/* Collision-free cache keys: every visual row becomes a negative id derived from the media content. */
	req.prefix_key_ids = req.prompt_ids;
	for (size_t si = 0u; si < req.image_spans.size(); si++) {
		const VisionImageSpan &sp = req.image_spans[si];
		const std::array<uint8_t, 32> &digest = sp.is_video
		                                                ? req.videos[sp.video_index].sha256
		                                                : req.images[sp.image_index].sha256;
		/* Bound to the exact vision store + shape config + media kind + span geometry. */
		uint8_t buf[16u + 32u + 1u + 9u * sizeof(uint32_t)];
		std::memcpy(buf, vision_model_fp_.data(), 16u);
		std::memcpy(buf + 16u, digest.data(), 32u);
		buf[48u] = sp.is_video ? 1u : 0u;
		put_le32(buf + 49u, span_w[si]);
		put_le32(buf + 53u, span_h[si]);
		put_le32(buf + 57u, span_gt[si]);
		put_le32(buf + 61u, sp.grid_t);
		put_le32(buf + 65u, sp.grid_h);
		put_le32(buf + 69u, sp.grid_w);
		put_le32(buf + 73u, sp.slice_offset);
		put_le32(buf + 77u, sp.n_tokens);
		for (uint32_t k = 0u; k < sp.n_tokens; k++) {
			const uint32_t row_idx = sp.slice_offset + k;
			put_le32(buf + 81u, row_idx);
			const Digest32 h = sha256_bytes(buf, sizeof(buf));
			uint32_t hv = 0u;
			std::memcpy(&hv, h.data(), sizeof(hv));
			const uint32_t row = sp.explicit_token_offsets.empty()
			                             ? sp.token_offset + k
			                             : sp.explicit_token_offsets[k];
			req.prefix_key_ids[row] = -static_cast<int32_t>((hv & 0x7FFFFFFEu) | 1u);
		}
	}

	if (cfg_.has_mrope()) {
		std::string merr;
		const int rc = vision_build_mrope_positions(
			n_prompt, req.image_spans, pv->mrope_pos_3d, pv->mrope_delta, &merr);
		if (rc != 0) {
			set_err(err, "MRoPE position build failed: " + merr);
			return rc;
		}
	}

	if ((vision_cfg_.arch == VisionArch::Gemma4 || vision_cfg_.use_bidir_image_attn_swa) &&
	    !pv->spans.empty()) {
		pv->bidir_max_k.resize(n_prompt);
		for (uint32_t q = 0u; q < n_prompt; ++q)
			pv->bidir_max_k[q] = q;
		pv->bidir_spans.reserve(pv->spans.size());
		for (const VisionImageSpan &sp : pv->spans) {
			if (sp.n_tokens == 0u)
				continue;
			uint32_t s = sp.token_offset;
			uint32_t e = sp.token_offset + sp.n_tokens;
			if (!sp.explicit_token_offsets.empty()) {
				s = *std::min_element(sp.explicit_token_offsets.begin(),
				                      sp.explicit_token_offsets.end());
				e = *std::max_element(sp.explicit_token_offsets.begin(),
				                      sp.explicit_token_offsets.end()) +
				    1u;
			}
			if (s < e && e <= n_prompt) {
				pv->bidir_spans.emplace_back(s, e);
				for (uint32_t q = s; q < e; ++q)
					pv->bidir_max_k[q] = std::max(pv->bidir_max_k[q], e - 1u);
			}
		}
		std::sort(pv->bidir_spans.begin(), pv->bidir_spans.end());
	}

	item.vision = std::move(pv);
	/* Every embedding is in item.vision; free the raw media buffers now instead of holding them for the generation. */
	std::vector<DecodedImage>().swap(item.req.images);
	std::vector<DecodedVideo>().swap(item.req.videos);
	return 0;
}

int DualGpuEngine::prepare_audio_vlm_request(BatchSubmitItem &item, std::string *err)
{
	GenerateRequest &req = item.req;
	if (!audio_vlm_backend_) {
		set_err(err,
		        "request contains audio input but no audio-capable VLM tower is loaded");
		return -ENOTSUP;
	}
	const uint32_t n_prompt = static_cast<uint32_t>(req.prompt_ids.size());
	if (req.audio_spans.empty()) {
		set_err(err, "request contains audio input but no audio spans");
		return -EINVAL;
	}

	auto pv = item.vision ? std::make_shared<PreparedVision>(*item.vision)
	                      : std::make_shared<PreparedVision>();
	pv->d_model = cfg_.d_model;
	pv->audio_spans = req.audio_spans;
	pv->audio_outputs.reserve(req.audio_spans.size());

	std::vector<std::shared_ptr<const AudioVlmOutput>> clip_memo(req.audios.size());
	std::vector<uint64_t> clip_hashes(req.audios.size(), 0u);

	for (size_t si = 0u; si < req.audio_spans.size(); ++si) {
		AudioVlmSpan &sp = pv->audio_spans[si];
		if (sp.n_tokens == 0u) {
			set_err(err, "audio span has zero soft tokens");
			return -EINVAL;
		}
		if (sp.prompt_offset >= n_prompt || sp.n_tokens > n_prompt - sp.prompt_offset) {
			set_err(err, "audio span lies outside prompt_ids");
			return -EINVAL;
		}
		if (sp.audio_index >= req.audios.size()) {
			set_err(err, "audio span references a missing audio clip");
			return -EINVAL;
		}
		const uint32_t ai = sp.audio_index;
		if (!clip_memo[ai]) {
			const DecodedAudio &au = req.audios[ai];
			if (au.pcm.empty()) {
				set_err(err, "audio clip has empty PCM buffer");
				return -EINVAL;
			}
			const uint64_t h =
				audio_vlm_pcm_hash(au.pcm.data(), au.pcm.size(), au.sample_rate);
			clip_hashes[ai] = h;
			std::shared_ptr<const AudioVlmOutput> cached;
			if (audio_embed_cache_)
				cached = audio_embed_cache_->get(h);
			if (!cached) {
				std::string aerr;
				auto fresh = std::make_shared<AudioVlmOutput>();
				int rc = 0;
				std::function<void()> on_heartbeat;
				if (item.on_prefill_progress) {
					const auto &cb = item.on_prefill_progress;
					on_heartbeat = [&cb]() { cb(0u, 0u, 0u); };
				}
				{
					std::lock_guard<std::mutex> lk(audio_encode_mu_);
					rc = audio_vlm_backend_->encode(au.pcm.data(),
					                                au.pcm.size(), *fresh,
					                                &aerr, on_heartbeat);
				}
				if (rc != 0) {
					set_err(err, "audio_vlm encode failed: " + aerr);
					return rc;
				}
				if (fresh->d_model != cfg_.d_model ||
				    fresh->embeddings.size() !=
				            static_cast<size_t>(fresh->n_tokens) * fresh->d_model) {
					set_err(err, "audio_vlm embedding shape does not match "
					             "text d_model");
					return -EINVAL;
				}
				cached = std::move(fresh);
				if (audio_embed_cache_)
					audio_embed_cache_->put(h, cached);
			}
			clip_memo[ai] = std::move(cached);
		}
		const AudioVlmOutput &ao = *clip_memo[ai];
		if (ao.n_tokens != sp.n_tokens || ao.d_model != cfg_.d_model) {
			set_err(err, "audio_vlm encoded soft token count (" +
			                     std::to_string(ao.n_tokens) + ") != prompt span (" +
			                     std::to_string(sp.n_tokens) + ")");
			return -EINVAL;
		}
		sp.content_hash = clip_hashes[ai];
		pv->audio_outputs.push_back(clip_memo[ai]);
	}

	/* Collision-free prefix cache keys across audio clips (compatible with existing vision keys). */
	if (req.prefix_key_ids.size() != req.prompt_ids.size())
		req.prefix_key_ids = req.prompt_ids;
	for (size_t si = 0u; si < pv->audio_spans.size(); ++si) {
		const AudioVlmSpan &sp = pv->audio_spans[si];
		uint8_t buf[32u];
		std::memcpy(buf, "AVLMKEY1", 8u);
		put_le32(buf + 8u, static_cast<uint32_t>(cfg_.audio_vlm.arch));
		put_le32(buf + 12u, cfg_.audio_vlm.out_hidden_size);
		const uint64_t ch = sp.content_hash;
		std::memcpy(buf + 16u, &ch, sizeof(ch));
		put_le32(buf + 24u, sp.n_tokens);
		for (uint32_t k = 0u; k < sp.n_tokens; ++k) {
			put_le32(buf + 28u, k);
			const Digest32 hd = sha256_bytes(buf, sizeof(buf));
			uint32_t hv = 0u;
			std::memcpy(&hv, hd.data(), sizeof(hv));
			req.prefix_key_ids[sp.prompt_offset + k] =
				-static_cast<int32_t>((hv & 0x7FFFFFFEu) | 1u);
		}
	}

	item.vision = std::move(pv);
	std::vector<DecodedAudio>().swap(item.req.audios);
	return 0;
}

} /* namespace cinder */
