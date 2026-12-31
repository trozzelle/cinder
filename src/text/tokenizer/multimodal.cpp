/*
 * Cinder: text/tokenizer/multimodal.cpp
 */

#include "text/tokenizer/internal/tokenizer_internal.h"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>

namespace cinder
{
using namespace cinder::tok_detail;

bool Tokenizer::has_special_token(std::string_view tok) const
{
	const std::string key(tok);
	return special_tokens_.find(key) != special_tokens_.end() ||
	       token_to_id_.find(key) != token_to_id_.end();
}

int32_t Tokenizer::find_special_token_id(std::string_view piece) const
{
	const std::string key(piece);
	auto it = special_tokens_.find(key);
	if (it != special_tokens_.end())
		return it->second;
	auto jt = token_to_id_.find(key);
	return jt != token_to_id_.end() ? static_cast<int32_t>(jt->second) : -1;
}

int Tokenizer::expand_multimodal_prompt(const VisionConfig &vcfg,
                                        const std::vector<VisionGridGeometry> &geoms,
                                        const std::vector<int32_t> &raw_ids,
                                        std::vector<int32_t> &out_ids,
                                        std::vector<VisionImageSpan> &out_spans,
                                        std::string *err) const
{
	return expand_multimodal_prompt(vcfg, geoms, {}, raw_ids, out_ids, out_spans, err);
}

int Tokenizer::expand_multimodal_prompt(const VisionConfig &vcfg,
                                        const std::vector<VisionGridGeometry> &image_geoms,
                                        const std::vector<VideoPromptSpec> &video_specs,
                                        const std::vector<int32_t> &raw_ids,
                                        std::vector<int32_t> &out_ids,
                                        std::vector<VisionImageSpan> &out_spans,
                                        std::string *err) const
{
	auto fail = [&](const std::string &msg) {
		if (err)
			*err = msg;
		return -EINVAL;
	};
	auto first_of = [&](std::initializer_list<const char *> names) {
		for (const char *n : names) {
			const int32_t id = find_special_token_id(n);
			if (id >= 0)
				return id;
		}
		return static_cast<int32_t>(-1);
	};

	int32_t image_id = vcfg.image_token_id;
	if (image_id < 0) {
		switch (vcfg.arch) {
		case VisionArch::Qwen3Vl:
			image_id = first_of({"<|image_pad|>", "<|vision_pad|>"});
			break;
		case VisionArch::Pixtral:
			image_id = first_of({"[IMG]"});
			break;
		case VisionArch::SigLip:
			image_id = first_of({"<image_soft_token>", "<start_of_image>"});
			break;
		case VisionArch::Gemma4:
			image_id =
				first_of({"<|image|>", "<image_soft_token>", "<start_of_image>"});
			break;
		case VisionArch::Llama4:
			image_id = first_of({"<|image|>"});
			break;
		default:
			break;
		}
		if (image_id < 0)
			image_id = first_of({"<image>"});
	}
	if (!image_geoms.empty() && image_id < 0)
		return fail("vision: image placeholder token not found in vocabulary");

	int32_t video_id = vcfg.video_token_id;
	if (video_id < 0 && vcfg.arch == VisionArch::Qwen3Vl)
		video_id = first_of({"<|video_pad|>"});
	if (!video_specs.empty()) {
		if (vcfg.arch != VisionArch::Qwen3Vl)
			return fail("vision: native video expansion requires Qwen3-VL vision "
			            "architecture");
		if (video_id < 0)
			return fail("vision: video placeholder token not found in vocabulary");
		if (video_id == image_id)
			return fail("vision: video placeholder token collides with image "
			            "placeholder token");
	}

	int32_t break_id = -1;
	int32_t end_id = -1;
	if (vcfg.arch == VisionArch::Pixtral) {
		break_id = vcfg.image_break_token_id >= 0 ? vcfg.image_break_token_id
		                                          : first_of({"[IMG_BREAK]"});
		end_id = vcfg.image_end_token_id >= 0 ? vcfg.image_end_token_id
		                                      : first_of({"[IMG_END]"});
	}

	const int32_t vis_start_id = vcfg.vision_start_token_id >= 0
	                                     ? vcfg.vision_start_token_id
	                                     : find_special_token_id("<|vision_start|>");
	const int32_t vis_end_id = vcfg.vision_end_token_id >= 0
	                                   ? vcfg.vision_end_token_id
	                                   : find_special_token_id("<|vision_end|>");

	/*
	 * Gemma 3 chat templates emit a bare <start_of_image>, while Gemma 4 chat templates emit a bare <|image|>
	 * that expands to <|image> + N * <|image|> + <image|> (without duplicating delimiters already present).
	 */
	int32_t siglip_start_id = -1;
	if (vcfg.arch == VisionArch::SigLip) {
		siglip_start_id = vcfg.vision_start_token_id >= 0
		                          ? vcfg.vision_start_token_id
		                          : find_special_token_id("<start_of_image>");
		end_id = vcfg.vision_end_token_id >= 0 ? vcfg.vision_end_token_id
		                                       : find_special_token_id("<end_of_image>");
		if (siglip_start_id == image_id)
			siglip_start_id = -1;
	} else if (vcfg.arch == VisionArch::Gemma4) {
		siglip_start_id = vcfg.vision_start_token_id >= 0
		                          ? vcfg.vision_start_token_id
		                          : first_of({"<|image>", "<start_of_image>"});
		end_id = vcfg.vision_end_token_id >= 0 ? vcfg.vision_end_token_id
		                                       : first_of({"<image|>", "<end_of_image>"});
		if (siglip_start_id == image_id)
			siglip_start_id = -1;
		if (end_id == image_id)
			end_id = -1;
	}

	int32_t llama4_start_id = -1;
	int32_t llama4_end_id = -1;
	int32_t llama4_patch_id = -1;
	int32_t llama4_tile_x_id = -1;
	int32_t llama4_tile_y_id = -1;
	if (vcfg.arch == VisionArch::Llama4) {
		llama4_start_id = vcfg.vision_start_token_id >= 0 ? vcfg.vision_start_token_id
		                                                  : first_of({"<|image_start|>"});
		llama4_end_id = vcfg.vision_end_token_id >= 0 ? vcfg.vision_end_token_id
		                                              : first_of({"<|image_end|>"});
		llama4_patch_id =
			vcfg.patch_token_id >= 0 ? vcfg.patch_token_id : first_of({"<|patch|>"});
		if (llama4_patch_id < 0)
			llama4_patch_id = image_id;
		llama4_tile_x_id = vcfg.tile_x_sep_token_id >= 0
		                           ? vcfg.tile_x_sep_token_id
		                           : first_of({"<|tile_x_separator|>"});
		llama4_tile_y_id = vcfg.tile_y_sep_token_id >= 0
		                           ? vcfg.tile_y_sep_token_id
		                           : first_of({"<|tile_y_separator|>"});
	}

	auto is_bare_start = [&](size_t i) {
		return siglip_start_id >= 0 && raw_ids[i] == siglip_start_id &&
		       (i + 1u >= raw_ids.size() || raw_ids[i + 1u] != image_id);
	};

	size_t n_img_placeholders = 0u;
	size_t n_vid_placeholders = 0u;
	for (size_t i = 0u; i < raw_ids.size(); i++) {
		if (image_id >= 0 && (raw_ids[i] == image_id || is_bare_start(i)))
			n_img_placeholders++;
		else if (video_id >= 0 && raw_ids[i] == video_id)
			n_vid_placeholders++;
	}
	if (n_img_placeholders != image_geoms.size())
		return fail("vision: prompt has " + std::to_string(n_img_placeholders) +
		            " image placeholders but " + std::to_string(image_geoms.size()) +
		            " images supplied");
	if (n_vid_placeholders != video_specs.size())
		return fail("vision: prompt has " + std::to_string(n_vid_placeholders) +
		            " video placeholders but " + std::to_string(video_specs.size()) +
		            " videos supplied");
	for (const VideoPromptSpec &vs : video_specs) {
		if (vs.geom.grid_t == 0u || vs.geom.merged_h == 0u || vs.geom.merged_w == 0u)
			return fail("vision: video spec has empty grid");
		const uint64_t slice_toks =
			static_cast<uint64_t>(vs.geom.merged_h) * vs.geom.merged_w;
		if (slice_toks > 0xffffffffull ||
		    static_cast<uint64_t>(vs.geom.grid_t) * slice_toks > 0xffffffffull)
			return fail("vision: video grid token count overflow");
		if (vs.slice_timestamps_sec.size() != vs.geom.grid_t)
			return fail("vision: video slice timestamp count does not match grid_t");
	}

	out_ids.clear();
	out_spans.clear();
	out_spans.reserve(image_geoms.size() + video_specs.size());
	out_ids.reserve(raw_ids.size());
	size_t img_idx = 0u;
	size_t vid_idx = 0u;
	for (size_t i = 0u; i < raw_ids.size(); i++) {
		const int32_t t = raw_ids[i];
		const bool bare_start = is_bare_start(i);
		const bool is_img = (image_id >= 0) && (t == image_id || bare_start);
		const bool is_vid = (!is_img && video_id >= 0 && t == video_id);
		if (!is_img && !is_vid) {
			out_ids.push_back(t);
			continue;
		}
		if (is_img) {
			const VisionGridGeometry &g = image_geoms[img_idx];
			VisionImageSpan span;
			span.grid_t = g.grid_t;
			span.grid_h = g.merged_h;
			span.grid_w = g.merged_w;
			span.image_index = static_cast<uint32_t>(img_idx);
			if (vcfg.arch == VisionArch::Llama4) {
				/* Collapse any pre-existing <|image_start|><|image|><|image_end|> wrapper. */
				bool skip_trailing_end = false;
				if (llama4_start_id >= 0 && !out_ids.empty() &&
				    out_ids.back() == llama4_start_id) {
					out_ids.pop_back();
					if (llama4_end_id >= 0 && i + 1u < raw_ids.size() &&
					    raw_ids[i + 1u] == llama4_end_id)
						skip_trailing_end = true;
				}
				const uint32_t rh = g.tile_rows ? g.tile_rows : 1u;
				const uint32_t rw = g.tile_cols ? g.tile_cols : 1u;
				const uint64_t n_local_u64 = static_cast<uint64_t>(rh) * rw;
				const uint64_t expected_tiles =
					(n_local_u64 > 1u) ? (n_local_u64 + 1u) : 1u;
				const uint64_t tpt_u64 =
					static_cast<uint64_t>(g.merged_h) * g.merged_w;
				if (tpt_u64 == 0u || g.grid_t != expected_tiles ||
				    tpt_u64 > 0xffffffffull / expected_tiles ||
				    g.n_visual_tokens != expected_tiles * tpt_u64)
					return fail("vision: malformed Llama 4 tile geometry");
				const uint32_t tpt = static_cast<uint32_t>(tpt_u64);
				const uint64_t worst_add =
					static_cast<uint64_t>(g.n_visual_tokens) +
					n_local_u64 * 2u + 4u;
				if (out_ids.size() > 0xffffffffull - worst_add)
					return fail("vision: expanded prompt exceeds token offset "
					            "limit");

				if (llama4_start_id >= 0)
					out_ids.push_back(llama4_start_id);
				span.n_tokens = g.n_visual_tokens;
				span.explicit_token_offsets.reserve(span.n_tokens);
				if (n_local_u64 > 1u) {
					for (uint32_t r = 0u; r < rh; ++r) {
						for (uint32_t c = 0u; c < rw; ++c) {
							for (uint32_t k = 0u; k < tpt; ++k) {
								span.explicit_token_offsets
									.push_back(static_cast<
										   uint32_t>(
										out_ids.size()));
								out_ids.push_back(llama4_patch_id);
							}
							if (c + 1u < rw && llama4_tile_x_id >= 0)
								out_ids.push_back(llama4_tile_x_id);
						}
						if (llama4_tile_y_id >= 0)
							out_ids.push_back(llama4_tile_y_id);
					}
				}
				/* Global / single-tile section: <|image|> followed by tpt <|patch|> tokens. */
				out_ids.push_back(image_id);
				for (uint32_t k = 0u; k < tpt; ++k) {
					span.explicit_token_offsets.push_back(
						static_cast<uint32_t>(out_ids.size()));
					out_ids.push_back(llama4_patch_id);
				}
				if (llama4_end_id >= 0)
					out_ids.push_back(llama4_end_id);
				span.token_offset = span.explicit_token_offsets.front();
				if (skip_trailing_end)
					i++;
			} else {
				const bool need_gemma4_wrap =
					(vcfg.arch == VisionArch::Gemma4 && !bare_start);
				if (bare_start)
					out_ids.push_back(t);
				else if (need_gemma4_wrap && siglip_start_id >= 0 &&
				         (out_ids.empty() || out_ids.back() != siglip_start_id))
					out_ids.push_back(siglip_start_id);
				if (out_ids.size() >
				    0xffffffffull - std::max(g.n_visual_tokens, 1u) - 4u)
					return fail("vision: expanded prompt exceeds token offset "
					            "limit");
				span.token_offset = static_cast<uint32_t>(out_ids.size());
				if (vcfg.arch == VisionArch::Pixtral && break_id >= 0) {
					span.n_tokens = g.merged_h * g.merged_w;
					span.explicit_token_offsets.reserve(span.n_tokens);
					for (uint32_t r = 0u; r < g.merged_h; r++) {
						for (uint32_t col = 0u; col < g.merged_w; col++) {
							span.explicit_token_offsets.push_back(
								static_cast<uint32_t>(
									out_ids.size()));
							out_ids.push_back(image_id);
						}
						const bool last = (r + 1u == g.merged_h);
						out_ids.push_back(
							last ? (end_id >= 0 ? end_id : break_id)
							     : break_id);
					}
					if (!span.explicit_token_offsets.empty())
						span.token_offset =
							span.explicit_token_offsets.front();
				} else {
					span.n_tokens = g.n_visual_tokens;
					out_ids.insert(out_ids.end(), g.n_visual_tokens, image_id);
				}
				if ((bare_start || need_gemma4_wrap) && end_id >= 0 &&
				    (i + 1u >= raw_ids.size() || raw_ids[i + 1u] != end_id))
					out_ids.push_back(end_id);
			}
			out_spans.push_back(std::move(span));
			img_idx++;
		} else {
			const VideoPromptSpec &vs = video_specs[vid_idx];
			const VisionGridGeometry &g = vs.geom;
			const uint32_t frame_seqlen = g.merged_h * g.merged_w;
			/* Collapse chat template's outer `<|vision_start|><|video_pad|><|vision_end|>` wrapper. */
			bool skip_trailing_end = false;
			if (vis_start_id >= 0 && vis_end_id >= 0 && !out_ids.empty() &&
			    out_ids.back() == vis_start_id && i + 1u < raw_ids.size() &&
			    raw_ids[i + 1u] == vis_end_id) {
				out_ids.pop_back();
				skip_trailing_end = true;
			}
			for (uint32_t ti = 0u; ti < g.grid_t; ti++) {
				const double raw_ts = vs.slice_timestamps_sec[ti];
				const double ts = (std::isfinite(raw_ts) && raw_ts > 0.0)
				                          ? std::min(raw_ts, 1e9)
				                          : 0.0;
				char ts_buf[64];
				std::snprintf(ts_buf, sizeof(ts_buf), "<%.1f seconds>", ts);
				const std::vector<int32_t> ts_ids =
					encode(ts_buf, /*add_bos=*/false, /*parse_special=*/false);
				out_ids.insert(out_ids.end(), ts_ids.begin(), ts_ids.end());
				if (vis_start_id >= 0)
					out_ids.push_back(vis_start_id);
				if (out_ids.size() > 0xffffffffull - frame_seqlen)
					return fail("vision: expanded prompt exceeds token offset "
					            "limit");
				VisionImageSpan span;
				span.token_offset = static_cast<uint32_t>(out_ids.size());
				span.n_tokens = frame_seqlen;
				span.grid_t = 1u;
				span.grid_h = g.merged_h;
				span.grid_w = g.merged_w;
				span.is_video = true;
				span.video_index = static_cast<uint32_t>(vid_idx);
				span.slice_offset = ti * frame_seqlen;
				out_ids.insert(out_ids.end(), frame_seqlen, video_id);
				if (vis_end_id >= 0)
					out_ids.push_back(vis_end_id);
				out_spans.push_back(std::move(span));
			}
			if (skip_trailing_end)
				i++;
			vid_idx++;
		}
	}
	return 0;
}

int Tokenizer::expand_audio_prompt(const AudioVlmConfig &acfg,
                                   const std::vector<uint32_t> &soft_token_counts,
                                   const std::vector<int32_t> &raw_ids,
                                   std::vector<int32_t> &out_ids,
                                   std::vector<AudioVlmSpan> &out_spans,
                                   std::vector<VisionImageSpan> *existing_vision_spans,
                                   std::string *err) const
{
	auto fail = [&](const std::string &msg) {
		if (err)
			*err = msg;
		return -EINVAL;
	};
	if (soft_token_counts.empty()) {
		out_ids = raw_ids;
		out_spans.clear();
		return 0;
	}
	auto first_of = [&](std::initializer_list<const char *> names) -> int32_t {
		for (const char *n : names) {
			const int32_t id = find_special_token_id(n);
			if (id >= 0)
				return id;
		}
		return -1;
	};
	int32_t audio_id = acfg.audio_token_id;
	if (audio_id < 0)
		audio_id =
			first_of({"<|audio|>", "<|AUDIO|>", "<|audio_pad|>", "<audio_soft_token>"});
	if (audio_id < 0)
		return fail(
			"audio_vlm: audio placeholder token id is not configured or in vocabulary");

	int32_t boa_id = acfg.boa_token_id;
	if (boa_id < 0)
		boa_id = first_of({"<|audio_bos|>", "<|audio_start|>", "<start_of_audio>"});
	if (boa_id == audio_id)
		boa_id = -1;

	int32_t eoa_id = acfg.eoa_token_id;
	if (eoa_id < 0)
		eoa_id = first_of({"<|audio_eos|>", "<|audio_end|>", "<end_of_audio>"});
	if (eoa_id == audio_id)
		eoa_id = -1;

	auto is_bare_boa = [&](size_t i) -> bool {
		return boa_id >= 0 && raw_ids[i] == boa_id &&
		       (i + 1u >= raw_ids.size() || raw_ids[i + 1u] != audio_id);
	};

	size_t n_placeholders = 0u;
	for (size_t i = 0u; i < raw_ids.size(); ++i) {
		if (raw_ids[i] == audio_id || is_bare_boa(i))
			++n_placeholders;
	}
	if (n_placeholders != soft_token_counts.size()) {
		return fail("audio_vlm: prompt has " + std::to_string(n_placeholders) +
		            " audio placeholders but " + std::to_string(soft_token_counts.size()) +
		            " audio clips supplied");
	}
	for (uint32_t cnt : soft_token_counts) {
		if (cnt == 0u)
			return fail("audio_vlm: audio clip has zero soft tokens");
	}

	out_ids.clear();
	out_spans.clear();
	out_spans.reserve(soft_token_counts.size());
	out_ids.reserve(raw_ids.size());
	std::vector<uint32_t> pos_map(raw_ids.size(), 0u);

	size_t audio_idx = 0u;
	for (size_t i = 0u; i < raw_ids.size(); ++i) {
		pos_map[i] = static_cast<uint32_t>(out_ids.size());
		const int32_t t = raw_ids[i];
		const bool bare_boa = is_bare_boa(i);
		if (t != audio_id && !bare_boa) {
			out_ids.push_back(t);
			continue;
		}
		const uint32_t n_tok = soft_token_counts[audio_idx];
		if (bare_boa)
			out_ids.push_back(boa_id);
		AudioVlmSpan sp;
		sp.prompt_offset = static_cast<uint32_t>(out_ids.size());
		sp.n_tokens = n_tok;
		sp.audio_index = static_cast<uint32_t>(audio_idx);
		out_ids.insert(out_ids.end(), n_tok, audio_id);
		if (bare_boa && eoa_id >= 0)
			out_ids.push_back(eoa_id);
		out_spans.push_back(sp);
		++audio_idx;
	}

	if (existing_vision_spans) {
		for (VisionImageSpan &vsp : *existing_vision_spans) {
			if (!vsp.explicit_token_offsets.empty()) {
				for (uint32_t &off : vsp.explicit_token_offsets) {
					if (off < pos_map.size())
						off = pos_map[off];
				}
				vsp.token_offset = vsp.explicit_token_offsets.front();
			} else if (vsp.token_offset < pos_map.size()) {
				vsp.token_offset = pos_map[vsp.token_offset];
			}
		}
	}
	return 0;
}

} /* namespace cinder */
