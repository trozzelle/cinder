/*
 * Cinder: formats/gguf/tensor_and_vision.cpp
 */

#include "formats/gguf/internal/gguf_internal.h"
#include "quant/ggml_dequant.h"
#include "quant/quant_format.h"
#include <cerrno>
#include <limits>

namespace cinder
{
using namespace cinder::gguf_detail;

int GgufFile::resolve_tokenizer_source(TokenizerSource &out, std::string *err) const
{
	if (!is_open()) {
		set_err(err, "GGUF file is not open");
		return -EINVAL;
	}
	out = TokenizerSource{TokenizerSource::Kind::Gguf, this, {}};
	return 0;
}

int GgufFile::materialize_tensor(const TensorView &tv, std::vector<uint8_t> & /*scratch*/,
                                 const uint8_t **out_ptr, size_t *out_nbytes,
                                 std::string *err) const
{
	if (tv.bundle.n_planes > 1u) {
		set_err(err,
		        "multi-plane GGUF tensor '" + tv.name + "' requires materialize_bundle()");
		return -ENOTSUP;
	}
	if (!tv.data || tv.nbytes == 0u || !out_ptr || !out_nbytes) {
		set_err(err, "invalid tensor view in GgufFile::materialize_tensor");
		return -EINVAL;
	}
	*out_ptr = tv.data;
	*out_nbytes = tv.nbytes;
	return 0;
}

int GgufFile::materialize_bundle(const TensorView &tv,
                                 std::vector<std::vector<uint8_t>> &plane_scratch,
                                 WeightBundle &out, std::string *err) const
{
	plane_scratch.clear();
	if (tv.bundle.n_planes == 0u) {
		if (!tv.data || tv.nbytes == 0u) {
			set_err(err, "invalid tensor view in GgufFile::materialize_bundle");
			return -EINVAL;
		}
		out = weight_bundle_from_tensor_view(tv);
		if (out.n_planes == 0u) {
			out.format = tv.format;
			out.ggml_type = tv.type;
			out.materialized = true;
			out.n_planes = 1u;
			out.planes[0].data = tv.data;
			out.planes[0].nbytes = tv.nbytes;
			out.planes[0].dtype = PlaneDtype::RawBlock;
		}
		return 0;
	}
	if (tv.bundle.materialized) {
		out = tv.bundle;
		return 0;
	}
	if (tv.bundle.n_planes == 2u && ggml_has_global_scale(tv.bundle.format_flags)) {
		auto it = scale_companion_index_.find(tv.name);
		if (it == scale_companion_index_.end() || it->second >= tensors_.size()) {
			set_err(err, "missing companion scale source for '" + tv.name + "'");
			return -ENOENT;
		}
		const TensorView &stv = tensors_[it->second];
		const uint64_t ne = stv.nelements();
		std::vector<uint8_t> buf(static_cast<size_t>(ne * 4u));
		dequantize_row(stv.type, stv.data, ne, reinterpret_cast<float *>(buf.data()));
		plane_scratch.push_back(std::move(buf));
		out = tv.bundle;
		out.planes[1].data = plane_scratch[0].data();
		out.planes[1].nbytes = plane_scratch[0].size();
		out.materialized = true;
		return 0;
	}
	set_err(err, "unsupported unmaterialized GGUF bundle '" + tv.name + "'");
	return -EINVAL;
}

void GgufFile::register_vision_aliases()
{
	has_vision_weights_ = false;
	std::string arch;
	get_string("general.architecture", arch);
	bool vision_like = (arch == "clip");
	if (!vision_like) {
		for (const TensorView &tv : tensors_) {
			if (tv.name.compare(0, 2, "v.") == 0 || tv.name.compare(0, 3, "mm.") == 0) {
				vision_like = true;
				break;
			}
		}
	}
	if (!vision_like)
		return;

	auto has = [&](const std::string &n) {
		return tensor_index_.find(n) != tensor_index_.end();
	};
	auto alias = [&](const std::string &from, const std::string &to) {
		auto it = tensor_index_.find(from);
		if (it == tensor_index_.end() || tensor_index_.find(to) != tensor_index_.end())
			return;
		tensor_index_.emplace(to, it->second);
	};
	auto alias_wb = [&](const std::string &from, const std::string &to) {
		alias(from + ".weight", to + ".weight");
		alias(from + ".bias", to + ".bias");
	};

	/* Conv3d/Conv2d patch kernels: GGUF dims [kw, kh, in_c, out_c] -> row-major [out_c, in_flat]. */
	for (const char *n : {"v.patch_embd.weight", "v.patch_embd.weight.1"}) {
		auto it = tensor_index_.find(n);
		if (it == tensor_index_.end())
			continue;
		TensorView &tv = tensors_[it->second];
		if (tv.ndims == 4u) {
			tv.dims[0] = tv.dims[0] * tv.dims[1] * tv.dims[2];
			tv.dims[1] = tv.dims[3];
			tv.dims[2] = 1u;
			tv.dims[3] = 1u;
			tv.ndims = 2u;
		}
	}

	alias("v.patch_embd.weight", "vision.patch_embed.weight");
	alias("v.patch_embd.weight.1", "vision.patch_embed.weight.1");
	alias("v.patch_embd.bias", "vision.patch_embed.bias");
	alias("v.position_embd.weight", "vision.pos_embed.weight");
	alias("v.class_embd", "vision.class_embed.weight");
	alias("v.std_bias", "vision.std_bias");
	alias("v.std_scale", "vision.std_scale");
	alias_wb("v.pre_ln", "vision.pre_ln");
	alias_wb("v.post_ln", "vision.post_ln");

	auto alias_clip = [&](const std::string &from, const std::string &to) {
		for (const char *cs : {".input_min", ".input_max", ".output_min", ".output_max"})
			alias(from + cs, to + cs);
	};

	for (uint32_t l = 0; l < 4096u; l++) {
		const std::string src = "v.blk." + std::to_string(l);
		if (!has(src + ".ln1.weight") && !has(src + ".attn_out.weight") &&
		    !has(src + ".ffn_up.weight"))
			break;
		const std::string dst = "vision.blk." + std::to_string(l);
		alias_wb(src + ".ln1", dst + ".ln1");
		alias_wb(src + ".ln2", dst + ".ln2");
		alias_wb(src + ".attn_post_norm", dst + ".post_attn_ln");
		alias_wb(src + ".ffn_post_norm", dst + ".post_ffn_ln");
		alias_wb(src + ".attn_q_norm", dst + ".attn_q_norm");
		alias_wb(src + ".attn_k_norm", dst + ".attn_k_norm");
		for (const char *a : {"attn_qkv", "attn_q", "attn_k", "attn_v", "attn_out"}) {
			alias_wb(src + "." + a, dst + "." + a);
			alias_clip(src + "." + a, dst + "." + a);
		}
		const bool gated = has(src + ".ffn_gate.weight");
		alias_wb(src + ".ffn_up", dst + (gated ? ".mlp_up" : ".mlp_fc1"));
		alias_clip(src + ".ffn_up", dst + (gated ? ".mlp_up" : ".mlp_fc1"));
		alias_wb(src + ".ffn_gate", dst + ".mlp_gate");
		alias_clip(src + ".ffn_gate", dst + ".mlp_gate");
		alias_wb(src + ".ffn_down", dst + ".mlp_fc2");
		alias_clip(src + ".ffn_down", dst + ".mlp_fc2");
	}

	/* Projector / merger. */
	if (has("mm.0.weight")) {
		alias_wb("mm.0", "vision.merger.fc1");
		if (has("mm.2.weight"))
			alias_wb("mm.2", "vision.merger.fc2");
		else
			alias_wb("mm.1", "vision.merger.fc2");
	} else if (has("mm.1.weight") && has("mm.2.weight")) {
		alias_wb("mm.1", "vision.merger.fc1");
		alias_wb("mm.2", "vision.merger.fc2");
	}
	alias_wb("mm.a", "vision.merger.fc1");
	alias_wb("mm.b", "vision.merger.fc2");
	alias("mm.patch_merger.weight", "vision.merger.patch_merger.weight");
	alias("mm.soft_emb_norm.weight", "vision.merger.soft_emb_norm.weight");
	alias("mm.input_projection.weight", "vision.merger.input_proj.weight");
	alias_wb("mm.norm", "vision.merger.norm");
	alias_wb("mm.input_norm", "vision.merger.norm");

	std::string proj;
	if (!get_string("clip.projector_type", proj) || proj.empty())
		get_string("clip.vision.projector_type", proj);
	if (proj == "gemma3" || proj == "gemma3n")
		alias("mm.0.weight", "vision.merger.input_proj.weight");
	if (proj == "llama4") {
		alias("mm.model.mlp.1.weight", "vision.adapter.fc1.weight");
		alias("mm.model.mlp.2.weight", "vision.adapter.fc2.weight");
		alias("mm.model.fc.weight", "vision.merger.fc1.weight");
	}
	if (proj.compare(0, 4, "qwen") == 0)
		alias_wb("v.post_ln", "vision.merger.norm");

	for (uint32_t i = 0; i < 64u; i++) {
		const std::string src = "v.deepstack." + std::to_string(i);
		const std::string dst = "vision.deepstack." + std::to_string(i);
		for (const char *a : {"norm", "fc1", "fc2"})
			alias_wb(src + "." + a, dst + "." + a);
	}

	has_vision_weights_ = has("vision.patch_embed.weight");
}

bool GgufFile::has_vision_weights() const
{
	return is_open() && has_vision_weights_;
}

int GgufFile::parse_vision_config(VisionConfig &out, std::string *err) const
{
	out = VisionConfig{};
	if (!is_open()) {
		set_err(err, "GgufFile is not open");
		return -EINVAL;
	}
	std::string arch;
	get_string("general.architecture", arch);
	if (arch != "clip" && !has_vision_weights_) {
		set_err(err, "GGUF has no vision encoder (general.architecture is not 'clip')");
		return -ENOTSUP;
	}
	bool has_enc = has_vision_weights_;
	get_bool("clip.has_vision_encoder", has_enc);
	if (!has_enc) {
		set_err(err, "clip.has_vision_encoder is false");
		return -ENOTSUP;
	}

	std::string proj;
	if (!get_string("clip.projector_type", proj) || proj.empty())
		get_string("clip.vision.projector_type", proj);
	if (proj.empty())
		proj = "mlp";
	if (proj == "qwen3vl" || proj == "qwen35vl" || proj == "qwen25vl" || proj == "qwen2vl" ||
	    proj == "qwen3vl_merger" || proj == "qwen2vl_merger") {
		out.arch = VisionArch::Qwen3Vl;
		out.norm_kind = VisionNormKind::LayerNorm;
		out.act_kind = VisionActKind::GeluTanh;
		out.pos_embed_kind = VisionPosEmbedKind::Learned2DBilinear;
		out.projector_kind = VisionProjectorKind::QwenSpatialMerger;
		out.temporal_patch_size = 2u;
		out.spatial_merge_size = 2u;
		out.min_pixels = 65536u;
		out.max_pixels = 16777216u;
		out.rope_theta = 10000.0f;
	} else if (proj == "pixtral") {
		out.arch = VisionArch::Pixtral;
		out.norm_kind = VisionNormKind::RmsNorm;
		out.act_kind = VisionActKind::SiluGated;
		out.pos_embed_kind = VisionPosEmbedKind::None;
		out.projector_kind = VisionProjectorKind::PixtralMergerMlp;
		out.vision_rope_interleaved = true;
		out.rope_theta = 10000.0f;
	} else if (proj == "gemma3" || proj == "gemma3n" || proj == "siglip" || proj == "mlp") {
		out.arch = VisionArch::SigLip;
		out.norm_kind = VisionNormKind::LayerNorm;
		out.act_kind = VisionActKind::GeluTanh;
		out.pos_embed_kind = VisionPosEmbedKind::Learned2DBicubic;
		out.projector_kind = (proj == "gemma3" || proj == "gemma3n")
		                             ? VisionProjectorKind::SigLipAvgPoolRms
		                             : VisionProjectorKind::Mlp2LayerGelu;
		if (out.projector_kind == VisionProjectorKind::SigLipAvgPoolRms) {
			out.mm_tokens_per_image = 256u;
			out.soft_emb_norm_offset_applied = true;
			out.use_bilinear_resize = true;
		}
	} else if (proj == "gemma4v") {
		out.arch = VisionArch::Gemma4;
		out.norm_kind = VisionNormKind::RmsNorm;
		out.act_kind = VisionActKind::GeluTanhGated;
		out.pos_embed_kind = VisionPosEmbedKind::Learned2DAxialSum;
		out.projector_kind = VisionProjectorKind::Gemma4PoolRmsProj;
		out.has_4_norms = true;
		out.has_qk_norm = true;
		out.has_v_norm_weightless = true;
		out.has_qkv_bias = false;
		out.has_mlp_bias = false;
		out.has_patch_bias = false;
		out.use_bidir_image_attn_swa = true;
		out.patch_size = 16u;
		out.pooling_kernel_size = 3u;
		out.spatial_merge_size = 3u;
		out.default_output_length = 280u;
		out.rope_theta = 100.0f;
		out.norm_eps = 1e-6f;
		out.attn_scale_override = 1.0f;
		out.image_mean[0] = out.image_mean[1] = out.image_mean[2] = 0.0f;
		out.image_std[0] = out.image_std[1] = out.image_std[2] = 1.0f;
	} else if (proj == "llama4") {
		out.arch = VisionArch::Llama4;
		out.norm_kind = VisionNormKind::LayerNorm;
		out.act_kind = VisionActKind::GeluExact;
		out.pos_embed_kind = VisionPosEmbedKind::LearnedFixed1D;
		out.projector_kind = VisionProjectorKind::Llama4PixelShuffleProj;
		out.has_pre_norm = true;
		out.has_post_norm = true;
		out.has_qkv_bias = true;
		out.has_mlp_bias = true;
		out.has_patch_bias = false;
		out.has_cls_token_end = true;
		out.use_bilinear_resize = true;
		out.patch_size = 14u;
		out.image_size = 336u;
		out.spatial_merge_size = 2u;
		out.max_tiles = 16u;
		out.rope_theta = 10000.0f;
		out.norm_eps = 1e-5f;
	} else {
		set_err(err, "unsupported clip.projector_type '" + proj + "'");
		return -ENOTSUP;
	}

	const std::string v = "clip.vision.";
	get_u32(v + "block_count", out.depth);
	get_u32(v + "embedding_length", out.hidden_size);
	get_u32(v + "feed_forward_length", out.intermediate_size);
	get_u32(v + "projection_dim", out.out_hidden_size);
	get_u32(v + "attention.head_count", out.num_heads);
	get_f32(v + "attention.layer_norm_epsilon", out.norm_eps);
	get_u32(v + "patch_size", out.patch_size);
	get_u32(v + "image_size", out.image_size);
	get_u32(v + "num_channels", out.in_channels);
	get_f32(v + "rope_theta", out.rope_theta);
	get_u32(v + "spatial_merge_size", out.spatial_merge_size);
	{
		uint32_t psf = 0u;
		if (get_u32("clip.vision.projector.scale_factor", psf) ||
		    get_u32("clip.vision.projection_scale_factor", psf) ||
		    get_u32("clip.vision.proj_scale_factor", psf)) {
			if (psf > 0u) {
				out.spatial_merge_size = psf;
				if (out.arch == VisionArch::Gemma4)
					out.pooling_kernel_size = psf;
			}
		}
	}
	get_u32("clip.vision.mm_tokens_per_image", out.mm_tokens_per_image);
	if (out.arch == VisionArch::Gemma4 && out.mm_tokens_per_image > 0u)
		out.default_output_length = out.mm_tokens_per_image;
	{
		uint32_t px = 0u;
		if ((get_u32(v + "image_min_pixels", px) || get_u32(v + "min_pixels", px)) &&
		    px > 0u)
			out.min_pixels = px;
		px = 0u;
		if ((get_u32(v + "image_max_pixels", px) || get_u32(v + "max_pixels", px)) &&
		    px > 0u)
			out.max_pixels = px;
		get_i32(v + "image_break_token_id", out.image_break_token_id);
		get_i32(v + "image_end_token_id", out.image_end_token_id);
	}
	std::vector<float> arr;
	if (get_f32_array(v + "image_mean", arr) && arr.size() >= 3u)
		for (int c = 0; c < 3; c++)
			out.image_mean[c] = arr[c];
	if (get_f32_array(v + "image_std", arr) && arr.size() >= 3u)
		for (int c = 0; c < 3; c++)
			out.image_std[c] = arr[c];

	std::vector<uint32_t> ds;
	if (get_u32_array(v + "is_deepstack_layers", ds)) {
		for (size_t i = 0; i < ds.size(); i++)
			if (ds[i] != 0u)
				out.deepstack_visual_indexes.push_back(static_cast<uint32_t>(i));
	}

	if (const TensorView *pe = find_tensor("vision.pos_embed.weight");
	    pe && pe->ndims >= 2u && pe->dims[1] <= std::numeric_limits<uint32_t>::max())
		out.num_position_embeddings = static_cast<uint32_t>(pe->dims[1]);

	if (out.arch == VisionArch::Pixtral && find_tensor("vision.merger.patch_merger.weight")) {
		out.has_spatial_patch_merger = true;
		if (out.spatial_merge_size < 2u)
			out.spatial_merge_size = 2u;
	}

	if (out.arch == VisionArch::Gemma4) {
		out.standardize = find_tensor("vision.std_bias") != nullptr &&
		                  find_tensor("vision.std_scale") != nullptr;
		out.use_clipped_linears =
			find_tensor("vision.blk.0.attn_q.input_min") != nullptr ||
			find_tensor("vision.blk.0.attn_q.output_min") != nullptr ||
			find_tensor("vision.blk.0.mlp_gate.input_min") != nullptr;
	}
	out.has_pre_norm = find_tensor("vision.pre_ln.weight") != nullptr;
	out.has_post_norm = (out.arch == VisionArch::SigLip || out.arch == VisionArch::Llama4) &&
	                    find_tensor("vision.post_ln.weight") != nullptr;
	out.has_patch_bias = find_tensor("vision.patch_embed.bias") != nullptr;
	out.has_qkv_bias = find_tensor("vision.blk.0.attn_qkv.bias") != nullptr ||
	                   find_tensor("vision.blk.0.attn_q.bias") != nullptr;
	out.has_mlp_bias = find_tensor("vision.blk.0.mlp_fc1.bias") != nullptr ||
	                   find_tensor("vision.blk.0.mlp_up.bias") != nullptr;

	if (!out.valid()) {
		set_err(err, "incomplete or invalid clip.vision.* metadata");
		out = VisionConfig{};
		return -EINVAL;
	}
	return 0;
}

} /* namespace cinder */
