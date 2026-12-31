/*
 * Cinder: formats/hf_config/vision_config_parse.cpp
 */

#include "formats/hf_config/internal/hf_config_internal.h"
#include <cerrno>
#include <cmath>

namespace cinder
{
using namespace cinder::hf_detail;

int hf_parse_vision_config(const std::string &dir_path, const JsonValue &config_json,
                           VisionConfig &out_cfg, std::string *err)
{
	out_cfg = VisionConfig{};
	const JsonValue *vc = config_json.find("vision_config");
	if (!vc || !vc->is_object()) {
		set_err(err, "config.json has no vision_config");
		return -ENOTSUP;
	}
	const JsonValue *rt = &config_json;
	const JsonValue *tc = pick_text_config(config_json);

	const std::string vtype = ascii_lower(json_str(vc, "model_type"));
	const std::string rtype = ascii_lower(json_str(rt, "model_type"));
	std::string archs;
	if (const JsonValue *a = rt->find("architectures"); a && a->is_array()) {
		for (const JsonValue &e : a->as_array()) {
			if (e.is_string())
				archs += ascii_lower(e.as_string()) + " ";
		}
	}
	const std::string rctx = rtype + " " + archs;
	auto has = [](const std::string &s, const char *n) {
		return s.find(n) != std::string::npos;
	};

	if (has(vtype, "gemma4"))
		out_cfg.arch = VisionArch::Gemma4;
	else if (has(vtype, "llama4"))
		out_cfg.arch = VisionArch::Llama4;
	else if (has(vtype, "pixtral"))
		out_cfg.arch = VisionArch::Pixtral;
	else if (has(vtype, "siglip"))
		out_cfg.arch = VisionArch::SigLip;
	else if (has(vtype, "qwen"))
		out_cfg.arch = VisionArch::Qwen3Vl;
	else if (has(rctx, "gemma4"))
		out_cfg.arch = VisionArch::Gemma4;
	else if (has(rctx, "llama4"))
		out_cfg.arch = VisionArch::Llama4;
	else if (has(rctx, "qwen"))
		out_cfg.arch = VisionArch::Qwen3Vl;
	else if (has(rctx, "pixtral") || has(rctx, "mistral3") || has(rctx, "ministral"))
		out_cfg.arch = VisionArch::Pixtral;
	else if (has(rctx, "gemma") || has(rctx, "siglip") || has(rctx, "llava") ||
	         has(rctx, "paligemma"))
		out_cfg.arch = VisionArch::SigLip;
	else {
		set_err(err, "unsupported vision_config (model_type '" + vtype + "', root '" +
		                     rtype + "')");
		return -ENOTSUP;
	}

	/* Per-architecture defaults. */
	switch (out_cfg.arch) {
	case VisionArch::Qwen3Vl:
		out_cfg.norm_kind = VisionNormKind::LayerNorm;
		out_cfg.act_kind = VisionActKind::GeluTanh;
		out_cfg.pos_embed_kind = VisionPosEmbedKind::Learned2DBilinear;
		out_cfg.projector_kind = VisionProjectorKind::QwenSpatialMerger;
		out_cfg.patch_size = 16u;
		out_cfg.temporal_patch_size = 2u;
		out_cfg.spatial_merge_size = 2u;
		out_cfg.norm_eps = 1e-6f;
		out_cfg.min_pixels = 65536u;
		out_cfg.max_pixels = 16777216u;
		break;
	case VisionArch::Pixtral:
		out_cfg.norm_kind = VisionNormKind::RmsNorm;
		out_cfg.act_kind = VisionActKind::SiluGated;
		out_cfg.pos_embed_kind = VisionPosEmbedKind::None;
		out_cfg.projector_kind = VisionProjectorKind::PixtralMergerMlp;
		out_cfg.has_pre_norm = true;
		out_cfg.has_qkv_bias = false;
		out_cfg.has_mlp_bias = false;
		out_cfg.has_patch_bias = false;
		out_cfg.patch_size = 16u;
		out_cfg.image_size = 1024u;
		out_cfg.norm_eps = 1e-5f;
		out_cfg.image_mean[0] = 0.48145466f;
		out_cfg.image_mean[1] = 0.4578275f;
		out_cfg.image_mean[2] = 0.40821073f;
		out_cfg.image_std[0] = 0.26862954f;
		out_cfg.image_std[1] = 0.26130258f;
		out_cfg.image_std[2] = 0.27577711f;
		break;
	case VisionArch::SigLip:
		out_cfg.norm_kind = VisionNormKind::LayerNorm;
		out_cfg.act_kind = VisionActKind::GeluTanh;
		out_cfg.pos_embed_kind = VisionPosEmbedKind::Learned2DBicubic;
		out_cfg.projector_kind = VisionProjectorKind::Mlp2LayerGelu;
		out_cfg.has_post_norm = true;
		out_cfg.patch_size = 14u;
		out_cfg.image_size = 224u;
		out_cfg.norm_eps = 1e-6f;
		break;
	case VisionArch::Gemma4:
		out_cfg.norm_kind = VisionNormKind::RmsNorm;
		out_cfg.act_kind = VisionActKind::GeluTanhGated;
		out_cfg.pos_embed_kind = VisionPosEmbedKind::Learned2DAxialSum;
		out_cfg.projector_kind = VisionProjectorKind::Gemma4PoolRmsProj;
		out_cfg.has_4_norms = true;
		out_cfg.has_qk_norm = true;
		out_cfg.has_v_norm_weightless = true;
		out_cfg.has_qkv_bias = false;
		out_cfg.has_mlp_bias = false;
		out_cfg.has_patch_bias = false;
		out_cfg.patch_embed_channels_last = true; /* HF input_proj takes HWC patches */
		out_cfg.use_bidir_image_attn_swa = true;
		out_cfg.patch_size = 16u;
		out_cfg.pooling_kernel_size = 3u;
		out_cfg.spatial_merge_size = 3u;
		out_cfg.default_output_length = 280u;
		out_cfg.num_position_embeddings = 10240u;
		out_cfg.rope_theta = 100.0f;
		out_cfg.norm_eps = 1e-6f;
		out_cfg.attn_scale_override = 1.0f;
		out_cfg.image_mean[0] = out_cfg.image_mean[1] = out_cfg.image_mean[2] = 0.0f;
		out_cfg.image_std[0] = out_cfg.image_std[1] = out_cfg.image_std[2] = 1.0f;
		break;
	case VisionArch::Llama4:
		out_cfg.norm_kind = VisionNormKind::LayerNorm;
		out_cfg.act_kind = VisionActKind::GeluExact;
		out_cfg.pos_embed_kind = VisionPosEmbedKind::LearnedFixed1D;
		out_cfg.projector_kind = VisionProjectorKind::Llama4PixelShuffleProj;
		out_cfg.has_pre_norm = true;
		out_cfg.has_post_norm = true;
		out_cfg.has_qkv_bias = true;
		out_cfg.has_mlp_bias = true;
		out_cfg.has_patch_bias = false;
		out_cfg.has_cls_token_end = true;
		out_cfg.use_bilinear_resize = true;
		out_cfg.patch_size = 14u;
		out_cfg.image_size = 336u;
		out_cfg.spatial_merge_size = 2u;
		out_cfg.max_tiles = 16u;
		out_cfg.rope_theta = 10000.0f;
		out_cfg.norm_eps = 1e-5f;
		break;
	case VisionArch::None:
		break;
	}

	bool resample_bilinear = false;
	/* Preprocessor sidecar overrides defaults; vision_config below is authoritative. */
	{
		JsonValue pp_root;
		JsonValue vp_root;
		JsonValue proc_root;
		std::string raw;
		const JsonValue *pp = nullptr;
		const JsonValue *vp = nullptr;
		if (!dir_path.empty() &&
		    hf_read_file_string(hf_join_path(dir_path, "video_preprocessor_config.json"),
		                        raw) &&
		    json_parse(raw, vp_root, nullptr) == 0 && vp_root.is_object()) {
			vp = &vp_root;
		}
		raw.clear();
		if (!dir_path.empty() &&
		    hf_read_file_string(hf_join_path(dir_path, "processor_config.json"), raw) &&
		    json_parse(raw, proc_root, nullptr) == 0 && proc_root.is_object()) {
			if (!vp) {
				if (const JsonValue *vpo = proc_root.find("video_processor");
				    vpo && vpo->is_object())
					vp = vpo;
			}
		}
		raw.clear();
		if (!dir_path.empty() &&
		    hf_read_file_string(hf_join_path(dir_path, "preprocessor_config.json"), raw) &&
		    json_parse(raw, pp_root, nullptr) == 0 && pp_root.is_object()) {
			pp = &pp_root;
		} else if (proc_root.is_object()) {
			if (const JsonValue *ip = proc_root.find("image_processor");
			    ip && ip->is_object())
				pp = ip;
		}
		if (vp && out_cfg.arch == VisionArch::Qwen3Vl) {
			uint32_t u = 0u;
			if (get_u32_any(vp, nullptr, "temporal_patch_size", u) && u > 0u)
				out_cfg.temporal_patch_size = u;
			const JsonValue *vsz = vp->find("size");
			if (vsz && vsz->is_object()) {
				if (const JsonValue *v = vsz->find("shortest_edge");
				    v && v->is_number() && v->as_int(0) > 0)
					out_cfg.video_min_pixels =
						static_cast<uint64_t>(v->as_int(0));
				if (const JsonValue *v = vsz->find("longest_edge");
				    v && v->is_number() && v->as_int(0) > 0)
					out_cfg.video_max_pixels =
						static_cast<uint64_t>(v->as_int(0));
			}
			if (const JsonValue *v = vp->find("min_pixels");
			    v && v->is_number() && v->as_int(0) > 0)
				out_cfg.video_min_pixels = static_cast<uint64_t>(v->as_int(0));
			if (const JsonValue *v = vp->find("max_pixels");
			    v && v->is_number() && v->as_int(0) > 0)
				out_cfg.video_max_pixels = static_cast<uint64_t>(v->as_int(0));
		}
		if (pp) {
			json_f32x3(pp, "image_mean", out_cfg.image_mean);
			json_f32x3(pp, "image_std", out_cfg.image_std);
			if (const JsonValue *rs = pp->find("resample");
			    rs && rs->is_number() && rs->as_int(-1) == 2)
				resample_bilinear = true;
			uint32_t u = 0u;
			if (get_u32_any(pp, nullptr, "patch_size", u) && u > 0u)
				out_cfg.patch_size = u;
			if (get_u32_any(pp, nullptr, "temporal_patch_size", u) && u > 0u)
				out_cfg.temporal_patch_size = u;
			if (out_cfg.arch == VisionArch::Qwen3Vl) {
				if (get_u32_any(pp, nullptr, "merge_size", u) && u > 0u)
					out_cfg.spatial_merge_size = u;
			} else if (out_cfg.arch == VisionArch::Gemma4) {
				if (get_u32_any(pp, nullptr, "pooling_kernel_size", u) && u > 0u) {
					out_cfg.pooling_kernel_size = u;
					out_cfg.spatial_merge_size = u;
				}
				if (get_u32_any(pp, nullptr, "max_soft_tokens", u) && u > 0u)
					out_cfg.default_output_length = u;
			} else if (out_cfg.arch == VisionArch::Llama4) {
				if (get_u32_any(pp, nullptr, "max_patches", u) && u > 0u)
					out_cfg.max_tiles = u;
			}
			const JsonValue *sz = pp->find("size");
			if (sz && sz->is_object()) {
				if (out_cfg.arch == VisionArch::Qwen3Vl) {
					if (const JsonValue *v = sz->find("shortest_edge");
					    v && v->is_number() && v->as_int(0) > 0)
						out_cfg.min_pixels =
							static_cast<uint64_t>(v->as_int(0));
					if (const JsonValue *v = sz->find("longest_edge");
					    v && v->is_number() && v->as_int(0) > 0)
						out_cfg.max_pixels =
							static_cast<uint64_t>(v->as_int(0));
				} else if (out_cfg.arch == VisionArch::Pixtral) {
					if (get_u32_any(sz, nullptr, "longest_edge", u) && u > 0u)
						out_cfg.image_size = u;
				} else if (get_u32_any(sz, nullptr, "height", u) && u > 0u) {
					out_cfg.image_size = u;
				}
			}
			if (out_cfg.arch == VisionArch::Qwen3Vl) {
				if (const JsonValue *v = pp->find("min_pixels");
				    v && v->is_number() && v->as_int(0) > 0)
					out_cfg.min_pixels = static_cast<uint64_t>(v->as_int(0));
				if (const JsonValue *v = pp->find("max_pixels");
				    v && v->is_number() && v->as_int(0) > 0)
					out_cfg.max_pixels = static_cast<uint64_t>(v->as_int(0));
			}
		}
	}

	if (!get_u32_any(vc, nullptr, "depth", out_cfg.depth))
		get_u32_any(vc, nullptr, "num_hidden_layers", out_cfg.depth);
	get_u32_any(vc, nullptr, "hidden_size", out_cfg.hidden_size);
	get_u32_any(vc, nullptr, "intermediate_size", out_cfg.intermediate_size);
	if (!get_u32_any(vc, nullptr, "num_heads", out_cfg.num_heads))
		get_u32_any(vc, nullptr, "num_attention_heads", out_cfg.num_heads);
	if (!get_u32_any(vc, nullptr, "in_channels", out_cfg.in_channels) &&
	    !get_u32_any(vc, nullptr, "in_chans", out_cfg.in_channels))
		get_u32_any(vc, nullptr, "num_channels", out_cfg.in_channels);
	get_u32_any(vc, nullptr, "patch_size", out_cfg.patch_size);
	get_u32_any(vc, nullptr, "temporal_patch_size", out_cfg.temporal_patch_size);
	get_u32_any(vc, nullptr, "image_size", out_cfg.image_size);
	get_u32_any(vc, nullptr, "num_position_embeddings", out_cfg.num_position_embeddings);
	get_u32_any(vc, nullptr, "out_hidden_size", out_cfg.out_hidden_size);
	if (!get_f32_any(vc, nullptr, "layer_norm_eps", out_cfg.norm_eps))
		get_f32_any(vc, nullptr, "rms_norm_eps", out_cfg.norm_eps);
	get_f32_any(vc, nullptr, "rope_theta", out_cfg.rope_theta);
	if (const JsonValue *rp = vc->find("rope_parameters"); rp && rp->is_object())
		get_f32_any(rp, nullptr, "rope_theta", out_cfg.rope_theta);

	const std::string act = ascii_lower(json_str(vc, "hidden_act"));
	if (out_cfg.arch == VisionArch::Qwen3Vl || out_cfg.arch == VisionArch::SigLip) {
		if (act == "silu" || act == "swish")
			out_cfg.act_kind = VisionActKind::SiluGated;
		else if (act == "gelu")
			out_cfg.act_kind = VisionActKind::GeluExact;
		else if (act == "gelu_pytorch_tanh" || act == "gelu_new" || act == "gelu_fast")
			out_cfg.act_kind = VisionActKind::GeluTanh;
	}

	if (const JsonValue *ds = vc->find("deepstack_visual_indexes"); ds && ds->is_array()) {
		for (const JsonValue &e : ds->as_array()) {
			const int64_t x = e.as_int(-1);
			if (e.is_number() && x >= 0 && x <= std::numeric_limits<int32_t>::max())
				out_cfg.deepstack_visual_indexes.push_back(
					static_cast<uint32_t>(x));
		}
	}

	if (resample_bilinear)
		out_cfg.use_bilinear_resize = true;

	uint32_t text_hidden = 0u;
	get_u32_any(tc, nullptr, "hidden_size", text_hidden);

	switch (out_cfg.arch) {
	case VisionArch::Qwen3Vl:
		get_u32_any(vc, nullptr, "spatial_merge_size", out_cfg.spatial_merge_size);
		break;
	case VisionArch::Pixtral: {
		uint32_t sm = 0u;
		if (!get_u32_any(vc, nullptr, "spatial_merge_size", sm))
			get_u32_any(rt, nullptr, "spatial_merge_size", sm);
		if (sm > 1u) {
			out_cfg.spatial_merge_size = sm;
			out_cfg.has_spatial_patch_merger = true;
		}
		break;
	}
	case VisionArch::SigLip: {
		get_u32_any(rt, nullptr, "mm_tokens_per_image", out_cfg.mm_tokens_per_image);
		if (out_cfg.mm_tokens_per_image != 0u) {
			out_cfg.projector_kind = VisionProjectorKind::SigLipAvgPoolRms;
			out_cfg.use_bilinear_resize = true;
			/* Pooling kernel = patches-per-side / sqrt(mm_tokens_per_image). */
			const uint32_t side = (out_cfg.patch_size > 0u)
			                              ? out_cfg.image_size / out_cfg.patch_size
			                              : 0u;
			uint32_t tok_side = 0u;
			while ((tok_side + 1u) * (tok_side + 1u) <= out_cfg.mm_tokens_per_image)
				tok_side++;
			if (tok_side > 0u && tok_side * tok_side == out_cfg.mm_tokens_per_image &&
			    side % tok_side == 0u)
				out_cfg.spatial_merge_size = side / tok_side;
		}
		if (out_cfg.projector_kind == VisionProjectorKind::Mlp2LayerGelu)
			out_cfg.has_post_norm = false;
		break;
	}
	case VisionArch::Gemma4: {
		uint32_t u = 0u;
		if (get_u32_any(vc, nullptr, "pooling_kernel_size", u) && u > 0u) {
			out_cfg.pooling_kernel_size = u;
			out_cfg.spatial_merge_size = u;
		}
		if (get_u32_any(vc, nullptr, "default_output_length", u) && u > 0u)
			out_cfg.default_output_length = u;
		else if (get_u32_any(rt, nullptr, "vision_soft_tokens_per_image", u) && u > 0u)
			out_cfg.default_output_length = u;
		if (get_u32_any(vc, nullptr, "position_embedding_size", u) && u > 0u)
			out_cfg.num_position_embeddings = u;
		if (const JsonValue *v = vc->find("standardize"); v && v->is_bool())
			out_cfg.standardize = v->as_bool();
		if (const JsonValue *v = vc->find("use_clipped_linears"); v && v->is_bool())
			out_cfg.use_clipped_linears = v->as_bool();
		/* Gemma 4 HF vision encoder never uses external mean/std (scales 2*(x-0.5) internally). */
		out_cfg.image_mean[0] = out_cfg.image_mean[1] = out_cfg.image_mean[2] = 0.0f;
		out_cfg.image_std[0] = out_cfg.image_std[1] = out_cfg.image_std[2] = 1.0f;
		break;
	}
	case VisionArch::Llama4: {
		float psr = 0.5f;
		if (get_f32_any(vc, nullptr, "pixel_shuffle_ratio", psr) && psr > 0.0f &&
		    psr <= 1.0f) {
			const uint32_t inv =
				static_cast<uint32_t>(std::lround(1.0 / static_cast<double>(psr)));
			if (inv > 0u)
				out_cfg.spatial_merge_size = inv;
		}
		if (out_cfg.patch_size > 0u && out_cfg.image_size > 0u) {
			const uint32_t side = out_cfg.image_size / out_cfg.patch_size;
			out_cfg.num_position_embeddings = side * side + 1u;
		}
		break;
	}
	case VisionArch::None:
		break;
	}

	if (out_cfg.num_position_embeddings == 0u &&
	    out_cfg.pos_embed_kind != VisionPosEmbedKind::None && out_cfg.patch_size > 0u &&
	    out_cfg.image_size > 0u) {
		const uint32_t side = out_cfg.image_size / out_cfg.patch_size;
		out_cfg.num_position_embeddings =
			side * side + (out_cfg.has_cls_token_end ? 1u : 0u);
	}
	if (out_cfg.out_hidden_size == 0u)
		out_cfg.out_hidden_size = text_hidden;

	if (!json_i32_any(rt, tc, "image_token_id", out_cfg.image_token_id))
		json_i32_any(rt, tc, "image_token_index", out_cfg.image_token_id);
	if (!json_i32_any(rt, tc, "video_token_id", out_cfg.video_token_id))
		json_i32_any(rt, tc, "video_token_index", out_cfg.video_token_id);
	if (!json_i32_any(rt, tc, "vision_start_token_id", out_cfg.vision_start_token_id))
		json_i32_any(rt, tc, "boi_token_id", out_cfg.vision_start_token_id);
	if (!json_i32_any(rt, tc, "vision_end_token_id", out_cfg.vision_end_token_id))
		json_i32_any(rt, tc, "eoi_token_id", out_cfg.vision_end_token_id);
	json_i32_any(vc, rt, "image_break_token_id", out_cfg.image_break_token_id);
	json_i32_any(vc, rt, "image_end_token_id", out_cfg.image_end_token_id);
	for (const JsonValue *o : {vc, rt}) {
		if (const JsonValue *v = o->find("vision_feature_layer"); v && v->is_number()) {
			const int64_t x = v->as_int(-1);
			if (x >= std::numeric_limits<int32_t>::min() &&
			    x <= std::numeric_limits<int32_t>::max())
				out_cfg.vision_feature_layer = static_cast<int32_t>(x);
			break;
		}
	}

	if (!out_cfg.valid()) {
		set_err(err, "incomplete vision_config in config.json");
		return -EINVAL;
	}
	return 0;
}

} /* namespace cinder */
