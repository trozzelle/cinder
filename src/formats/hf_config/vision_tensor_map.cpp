/*
 * Cinder: formats/hf_config/vision_tensor_map.cpp
 */

#include "formats/hf_config/internal/hf_config_internal.h"

namespace cinder
{
using namespace cinder::hf_detail;

bool hf_is_vision_key(const std::string &raw)
{
	std::string s = raw;
	if (starts_with(s, "model."))
		s.erase(0, std::strlen("model."));
	if (starts_with(s, "thinker."))
		s.erase(0, std::strlen("thinker."));
	return starts_with(s, "vision_tower.") || starts_with(s, "visual.") ||
	       starts_with(s, "vision_model.") || starts_with(s, "mm_projector.") ||
	       starts_with(s, "multi_modal_projector.") || starts_with(s, "audio_tower.") ||
	       starts_with(s, "embed_vision.") || starts_with(s, "embed_audio.");
}

namespace
{
struct VisionNameEntry {
	const char *hf;
	const char *canon;
};

bool vision_lookup(const VisionNameEntry *tbl, size_t n, const std::string &key, std::string &canon)
{
	for (size_t i = 0u; i < n; i++) {
		if (key == tbl[i].hf) {
			canon = tbl[i].canon;
			return true;
		}
	}
	return false;
}

/* Split "<prefix><digits>.<rest>" into digits and rest. */
bool vision_split_indexed(const std::string &s, const char *prefix, std::string &idx,
                          std::string &rest)
{
	const size_t plen = std::strlen(prefix);
	if (s.compare(0u, plen, prefix) != 0)
		return false;
	size_t i = plen;
	while (i < s.size() && s[i] >= '0' && s[i] <= '9')
		i++;
	if (i == plen || i >= s.size() || s[i] != '.')
		return false;
	idx = s.substr(plen, i - plen);
	rest = s.substr(i + 1u);
	return true;
}

#define CINDER_VNE(tbl) tbl, sizeof(tbl) / sizeof((tbl)[0])

const VisionNameEntry kQwenTop[] = {
	{"patch_embed.proj", "vision.patch_embed"}, {"pos_embed", "vision.pos_embed"},
	{"merger.norm", "vision.merger.norm"},      {"merger.ln_q", "vision.merger.norm"},
	{"merger.linear_fc1", "vision.merger.fc1"}, {"merger.mlp.0", "vision.merger.fc1"},
	{"merger.linear_fc2", "vision.merger.fc2"}, {"merger.mlp.2", "vision.merger.fc2"},
};
const VisionNameEntry kQwenBlk[] = {
	{"norm1", "ln1"},
	{"norm2", "ln2"},
	{"attn.qkv", "attn_qkv"},
	{"attn.proj", "attn_out"},
	{"mlp.linear_fc1", "mlp_fc1"},
	{"mlp.linear_fc2", "mlp_fc2"},
	{"mlp.gate_proj", "mlp_gate"},
	{"mlp.up_proj", "mlp_up"},
	{"mlp.down_proj", "mlp_fc2"},
};
const VisionNameEntry kQwenDeepstack[] = {
	{"norm", "norm"},
	{"linear_fc1", "fc1"},
	{"linear_fc2", "fc2"},
};
const VisionNameEntry kPixtralTop[] = {
	{"patch_conv", "vision.patch_embed"},
	{"ln_pre", "vision.pre_ln"},
};
const VisionNameEntry kPixtralBlk[] = {
	{"attention_norm", "ln1"},
	{"ffn_norm", "ln2"},
	{"attention.q_proj", "attn_q"},
	{"attention.k_proj", "attn_k"},
	{"attention.v_proj", "attn_v"},
	{"attention.o_proj", "attn_out"},
	{"feed_forward.gate_proj", "mlp_gate"},
	{"feed_forward.up_proj", "mlp_up"},
	{"feed_forward.down_proj", "mlp_fc2"},
};
const VisionNameEntry kSiglipTop[] = {
	{"embeddings.patch_embedding", "vision.patch_embed"},
	{"embeddings.position_embedding", "vision.pos_embed"},
	{"post_layernorm", "vision.post_ln"},
};
const VisionNameEntry kSiglipBlk[] = {
	{"layer_norm1", "ln1"},         {"layer_norm2", "ln2"},
	{"self_attn.q_proj", "attn_q"}, {"self_attn.k_proj", "attn_k"},
	{"self_attn.v_proj", "attn_v"}, {"self_attn.out_proj", "attn_out"},
	{"mlp.fc1", "mlp_fc1"},         {"mlp.fc2", "mlp_fc2"},
};
const VisionNameEntry kProjTop[] = {
	{"norm", "vision.merger.norm"},
	{"patch_merger.merging_layer", "vision.merger.patch_merger"},
	{"linear_1", "vision.merger.fc1"},
	{"linear_2", "vision.merger.fc2"},
	{"mm_soft_emb_norm", "vision.merger.soft_emb_norm"},
	{"0", "vision.merger.fc1"},
	{"2", "vision.merger.fc2"},
};
const VisionNameEntry kGemma4Top[] = {
	{"patch_embedder.input_proj", "vision.patch_embed"},
};
const VisionNameEntry kGemma4Blk[] = {
	{"input_layernorm", "ln1"},           {"post_attention_layernorm", "post_attn_ln"},
	{"pre_feedforward_layernorm", "ln2"}, {"post_feedforward_layernorm", "post_ffn_ln"},
	{"self_attn.q_proj", "attn_q"},       {"self_attn.k_proj", "attn_k"},
	{"self_attn.v_proj", "attn_v"},       {"self_attn.o_proj", "attn_out"},
	{"self_attn.q_norm", "attn_q_norm"},  {"self_attn.k_norm", "attn_k_norm"},
	{"mlp.gate_proj", "mlp_gate"},        {"mlp.up_proj", "mlp_up"},
	{"mlp.down_proj", "mlp_fc2"},
};
const VisionNameEntry kLlama4Top[] = {
	{"patch_embedding.linear", "vision.patch_embed"},
	{"layernorm_pre", "vision.pre_ln"},
	{"layernorm_post", "vision.post_ln"},
	{"vision_adapter.mlp.fc1", "vision.adapter.fc1"},
	{"vision_adapter.mlp.fc2", "vision.adapter.fc2"},
};
const VisionNameEntry kLlama4Blk[] = {
	{"input_layernorm", "ln1"},     {"post_attention_layernorm", "ln2"},
	{"self_attn.q_proj", "attn_q"}, {"self_attn.k_proj", "attn_k"},
	{"self_attn.v_proj", "attn_v"}, {"self_attn.o_proj", "attn_out"},
	{"mlp.fc1", "mlp_fc1"},         {"mlp.fc2", "mlp_fc2"},
};

} /* namespace */

bool hf_map_vision_tensor_name(const std::string &raw, std::string &out_canon)
{
	std::string s = raw;
	if (starts_with(s, "model."))
		s.erase(0u, std::strlen("model."));

	enum class Fam { Qwen, Pixtral, Siglip, Gemma4, Llama4, Proj };
	Fam fam = Fam::Qwen;
	std::string rest;
	if (starts_with(s, "visual.")) {
		rest = s.substr(std::strlen("visual."));
	} else if (starts_with(s, "embed_vision.")) {
		rest = s.substr(std::strlen("embed_vision."));
		if (rest == "embedding_projection.weight") {
			out_canon = "vision.merger.input_proj.weight";
			return true;
		}
		return false;
	} else if (starts_with(s, "vision_tower.")) {
		rest = s.substr(std::strlen("vision_tower."));
		if (starts_with(rest, "vision_model.")) {
			fam = Fam::Siglip;
			rest.erase(0u, std::strlen("vision_model."));
		} else if (starts_with(rest, "patch_embedder.") ||
		           starts_with(rest, "encoder.layers.") || rest == "std_bias" ||
		           rest == "std_scale") {
			fam = Fam::Gemma4;
		} else if (starts_with(rest, "transformer.") || starts_with(rest, "patch_conv.") ||
		           starts_with(rest, "ln_pre.")) {
			fam = Fam::Pixtral;
		}
	} else if (starts_with(s, "vision_model.")) {
		rest = s.substr(std::strlen("vision_model."));
		if (starts_with(rest, "patch_embedding.") || rest == "class_embedding" ||
		    rest == "positional_embedding_vlm" || starts_with(rest, "layernorm_pre.") ||
		    starts_with(rest, "layernorm_post.") || starts_with(rest, "model.layers.") ||
		    starts_with(rest, "vision_adapter.")) {
			fam = Fam::Llama4;
		} else {
			fam = Fam::Siglip;
		}
	} else if (starts_with(s, "multi_modal_projector.")) {
		fam = Fam::Proj;
		rest = s.substr(std::strlen("multi_modal_projector."));
	} else if (starts_with(s, "mm_projector.")) {
		fam = Fam::Proj;
		rest = s.substr(std::strlen("mm_projector."));
	} else {
		return false;
	}

	if (fam == Fam::Proj && rest == "mm_input_projection_weight") {
		out_canon = "vision.merger.input_proj.weight";
		return true;
	}
	if (fam == Fam::Gemma4) {
		if (rest == "patch_embedder.position_embedding_table") {
			out_canon = "vision.pos_embed.weight";
			return true;
		}
		if (rest == "std_bias") {
			out_canon = "vision.std_bias";
			return true;
		}
		if (rest == "std_scale") {
			out_canon = "vision.std_scale";
			return true;
		}
	}
	if (fam == Fam::Llama4) {
		if (rest == "class_embedding") {
			out_canon = "vision.class_embed.weight";
			return true;
		}
		if (rest == "positional_embedding_vlm") {
			out_canon = "vision.pos_embed.weight";
			return true;
		}
	}

	std::string stem, suf;
	if (ends_with(rest, ".weight")) {
		stem = rest.substr(0u, rest.size() - 7u);
		suf = "weight";
	} else if (ends_with(rest, ".bias")) {
		stem = rest.substr(0u, rest.size() - 5u);
		suf = "bias";
	} else if (fam == Fam::Gemma4) {
		for (const char *clip_suf :
		     {"input_min", "input_max", "output_min", "output_max"}) {
			const std::string dot_suf = std::string(".") + clip_suf;
			if (ends_with(rest, dot_suf)) {
				stem = rest.substr(0u, rest.size() - dot_suf.size());
				suf = clip_suf;
				break;
			}
		}
		if (suf.empty())
			return false;
	} else {
		return false;
	}

	std::string canon, idx, tail, leaf;
	bool ok = false;
	switch (fam) {
	case Fam::Qwen:
		if (vision_split_indexed(stem, "blocks.", idx, tail)) {
			ok = vision_lookup(CINDER_VNE(kQwenBlk), tail, leaf);
			if (ok)
				canon = "vision.blk." + idx + "." + leaf;
		} else if (vision_split_indexed(stem, "deepstack_merger_list.", idx, tail)) {
			ok = vision_lookup(CINDER_VNE(kQwenDeepstack), tail, leaf);
			if (ok)
				canon = "vision.deepstack." + idx + "." + leaf;
		} else {
			ok = vision_lookup(CINDER_VNE(kQwenTop), stem, canon);
		}
		break;
	case Fam::Pixtral:
		if (starts_with(stem, "transformer."))
			stem.erase(0u, std::strlen("transformer."));
		if (vision_split_indexed(stem, "layers.", idx, tail)) {
			ok = vision_lookup(CINDER_VNE(kPixtralBlk), tail, leaf);
			if (ok)
				canon = "vision.blk." + idx + "." + leaf;
		} else {
			ok = vision_lookup(CINDER_VNE(kPixtralTop), stem, canon);
		}
		break;
	case Fam::Siglip:
		if (vision_split_indexed(stem, "encoder.layers.", idx, tail)) {
			ok = vision_lookup(CINDER_VNE(kSiglipBlk), tail, leaf);
			if (ok)
				canon = "vision.blk." + idx + "." + leaf;
		} else {
			ok = vision_lookup(CINDER_VNE(kSiglipTop), stem, canon);
		}
		break;
	case Fam::Gemma4:
		if (vision_split_indexed(stem, "encoder.layers.", idx, tail)) {
			if (ends_with(tail, ".linear"))
				tail.erase(tail.size() - 7u);
			ok = vision_lookup(CINDER_VNE(kGemma4Blk), tail, leaf);
			if (ok)
				canon = "vision.blk." + idx + "." + leaf;
		} else {
			ok = vision_lookup(CINDER_VNE(kGemma4Top), stem, canon);
		}
		break;
	case Fam::Llama4:
		if (vision_split_indexed(stem, "model.layers.", idx, tail)) {
			ok = vision_lookup(CINDER_VNE(kLlama4Blk), tail, leaf);
			if (ok)
				canon = "vision.blk." + idx + "." + leaf;
		} else {
			ok = vision_lookup(CINDER_VNE(kLlama4Top), stem, canon);
		}
		break;
	case Fam::Proj:
		ok = vision_lookup(CINDER_VNE(kProjTop), stem, canon);
		break;
	}
	if (!ok)
		return false;
	out_canon = canon + "." + suf;
	return true;
}

#undef CINDER_VNE

} /* namespace cinder */
