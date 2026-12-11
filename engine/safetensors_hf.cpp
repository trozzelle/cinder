/*
 * Cinder: engine/safetensors_hf.cpp
 *
 * Shared mmap-backed .safetensors shard reader, HuggingFace config.json
 * parser, tokenizer loader, and canonical tensor-name mapper.
 */

#include "safetensors_hf.h"
#include "glm5_model.h"
#include "mla_model.h"
#include "tokenizer.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cinder {
namespace {

constexpr uint64_t kMaxSafetensorsHeaderBytes = 64ull * 1024ull * 1024ull;

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool ends_with(const std::string &s, const std::string &suf)
{
	return s.size() >= suf.size() &&
	       s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

bool starts_with(const std::string &s, const std::string &pre)
{
	return s.size() >= pre.size() &&
	       s.compare(0, pre.size(), pre) == 0;
}

bool is_safe_relative_filename(const std::string &name)
{
	if (name.empty() || name[0] == '/')
		return false;
	if (name.find("..") != std::string::npos)
		return false;
	return true;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t &out)
{
	return !__builtin_mul_overflow(a, b, &out);
}

const JsonValue *pick_text_config(const JsonValue &root)
{
	if (const JsonValue *tc = root.find("text_config"); tc && tc->is_object())
		return tc;
	return &root;
}

bool get_u32_any(const JsonValue *a, const JsonValue *b, const char *key, uint32_t &out)
{
	if (a) {
		if (const JsonValue *v = a->find(key); v && v->is_number()) {
			int64_t x = v->as_int(-1);
			if (x >= 0 && x <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
				out = static_cast<uint32_t>(x);
				return true;
			}
		}
	}
	if (b && b != a) {
		if (const JsonValue *v = b->find(key); v && v->is_number()) {
			int64_t x = v->as_int(-1);
			if (x >= 0 && x <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
				out = static_cast<uint32_t>(x);
				return true;
			}
		}
	}
	return false;
}

bool get_f32_any(const JsonValue *a, const JsonValue *b, const char *key, float &out)
{
	if (a) {
		if (const JsonValue *v = a->find(key); v && v->is_number()) {
			out = static_cast<float>(v->as_double(0.0));
			return true;
		}
	}
	if (b && b != a) {
		if (const JsonValue *v = b->find(key); v && v->is_number()) {
			out = static_cast<float>(v->as_double(0.0));
			return true;
		}
	}
	return false;
}

bool get_bool_any(const JsonValue *a, const JsonValue *b, const char *key, bool &out)
{
	if (a) {
		if (const JsonValue *v = a->find(key); v && v->is_bool()) {
			out = v->as_bool(false);
			return true;
		}
	}
	if (b && b != a) {
		if (const JsonValue *v = b->find(key); v && v->is_bool()) {
			out = v->as_bool(false);
			return true;
		}
	}
	return false;
}

} /* namespace */

bool hf_read_file_string(const std::string &path, std::string &out)
{
	std::ifstream f(path, std::ios::binary);
	if (!f.is_open())
		return false;
	std::ostringstream ss;
	ss << f.rdbuf();
	out = ss.str();
	return true;
}

std::string hf_join_path(const std::string &dir, const std::string &name)
{
	if (dir.empty())
		return name;
	if (dir.back() == '/')
		return dir + name;
	return dir + "/" + name;
}

std::string hf_parent_dir(const std::string &path)
{
	size_t slash = path.find_last_of('/');
	if (slash == std::string::npos)
		return ".";
	if (slash == 0)
		return "/";
	return path.substr(0, slash);
}

std::string hf_strip_prefix(const std::string &raw)
{
	std::string s = raw;
	for (;;) {
		if (starts_with(s, "language_model.")) {
			s.erase(0, std::strlen("language_model."));
			continue;
		}
		if (starts_with(s, "model.")) {
			s.erase(0, std::strlen("model."));
			continue;
		}
		break;
	}
	return s;
}

bool hf_is_vision_key(const std::string &raw)
{
	std::string s = raw;
	if (starts_with(s, "model."))
		s.erase(0, std::strlen("model."));
	return starts_with(s, "vision_tower.") ||
	       starts_with(s, "visual.") ||
	       starts_with(s, "vision_model.") ||
	       starts_with(s, "mm_projector.") ||
	       starts_with(s, "multi_modal_projector.");
}

bool hf_split_quant_suffix(const std::string &name, std::string &stem, std::string &suffix)
{
	if (ends_with(name, ".weight")) {
		stem = name.substr(0, name.size() - 7u);
		suffix = "weight";
		return true;
	}
	if (ends_with(name, ".scales")) {
		stem = name.substr(0, name.size() - 7u);
		suffix = "scales";
		return true;
	}
	if (ends_with(name, ".biases")) {
		stem = name.substr(0, name.size() - 7u);
		suffix = "biases";
		return true;
	}
	if (ends_with(name, ".bias")) {
		stem = name.substr(0, name.size() - 5u);
		suffix = "bias";
		return true;
	}
	return false;
}

/* Layer index of a canonical `blk.<n>.` name; false for other names. */
bool canonical_layer(const std::string &canon, uint32_t &layer)
{
	if (!starts_with(canon, "blk."))
		return false;
	uint64_t v = 0u;
	size_t i = 4u;
	for (; i < canon.size() && canon[i] >= '0' && canon[i] <= '9'; i++) {
		v = v * 10u + static_cast<uint64_t>(canon[i] - '0');
		if (v > std::numeric_limits<uint32_t>::max())
			return false;
	}
	if (i == 4u || i >= canon.size() || canon[i] != '.')
		return false;
	layer = static_cast<uint32_t>(v);
	return true;
}

uint64_t hf_expected_in_dim_for_canonical(const std::string &canon, const ModelConfig &cfg)
{
	if (canon == "token_embd.weight" || canon == "output.weight")
		return cfg.d_model;
	if (ends_with(canon, ".attn_q.weight") || ends_with(canon, ".attn_k.weight") ||
	    ends_with(canon, ".attn_v.weight") || ends_with(canon, ".attn_qkv.weight") ||
	    ends_with(canon, ".attn_qkvz.weight") || ends_with(canon, ".attn_gate.weight") ||
	    ends_with(canon, ".ssm_alpha.weight") || ends_with(canon, ".ssm_beta.weight") ||
	    ends_with(canon, ".ssm_ba.weight") || ends_with(canon, ".ffn_gate.weight") ||
	    ends_with(canon, ".ffn_up.weight") || ends_with(canon, ".ffn_gate_inp.weight") ||
	    ends_with(canon, ".ffn_gate_exps.weight") || ends_with(canon, ".ffn_up_exps.weight") ||
	    ends_with(canon, ".ffn_gate_up_exps.weight") ||
	    ends_with(canon, ".ffn_gate_shexp.weight") || ends_with(canon, ".ffn_up_shexp.weight") ||
	    ends_with(canon, ".ffn_gate_up_shexp.weight") ||
	    ends_with(canon, ".ffn_gate_inp_shexp.weight")) {
		return cfg.d_model;
	}
	if (ends_with(canon, ".attn_q_a.weight") || ends_with(canon, ".attn_kv_a_mqa.weight"))
		return cfg.d_model;
	if (ends_with(canon, ".attn_q_b.weight"))
		return cfg.mla.q_lora_rank;
	if (ends_with(canon, ".attn_kv_b.weight"))
		return cfg.mla.kv_lora_rank;
	/* mlx-lm pre-split kv_b (MultiLinear): embed_q [H][kv_lora][nope], unembed_out [H][v][kv_lora]; quantized along the last axis. */
	if (ends_with(canon, ".attn_k_b.weight"))
		return cfg.mla.qk_nope_head_dim;
	if (ends_with(canon, ".attn_v_b.weight"))
		return cfg.mla.kv_lora_rank;
	if (ends_with(canon, ".attn_output.weight")) {
		uint32_t layer = 0u;
		if (cfg.is_glm5() && canonical_layer(canon, layer) && layer < cfg.n_layers &&
		    cfg.layer_kind(layer) == LayerKind::KdaLinearAttention) {
			return cfg.glm5.kda.width(); /* a KDA layer's o_proj reads the heads' concatenated values */
		}
		return static_cast<uint64_t>(cfg.n_heads) *
		       (cfg.uses_mla() ? cfg.mla.v_head_dim : cfg.head_dim);
	}
	if (ends_with(canon, ".kda_f_a.weight") || ends_with(canon, ".kda_g_a.weight") ||
	    ends_with(canon, ".kda_b.weight") || ends_with(canon, ".indexer.wk.weight") ||
	    ends_with(canon, ".indexer.weights_proj.weight") ||
	    ends_with(canon, ".indexer.index_kpool_compress_gate")) { /* canonical names carry no `.weight` here */
		return cfg.d_model;
	}
	if (ends_with(canon, ".kda_f_b.weight") || ends_with(canon, ".kda_g_b.weight"))
		return cfg.glm5.kda.head_dim;
	if (ends_with(canon, ".indexer.wq_b.weight"))
		return cfg.mla.q_lora_rank;
	if (ends_with(canon, ".ssm_out.weight"))
		return cfg.ssm_inner_dim;
	if (ends_with(canon, ".ffn_down.weight"))
		return cfg.d_ff;
	if (ends_with(canon, ".ffn_down_exps.weight"))
		return cfg.d_ff_expert;
	if (ends_with(canon, ".ffn_down_shexp.weight"))
		return cfg.d_ff_shared;
	if (ends_with(canon, ".nextn.eh_proj.weight"))
		return static_cast<uint64_t>(cfg.d_model) * 2u;
	return 0u;
}

bool hf_map_to_canonical(const std::string &stripped,
			 const ModelConfig &cfg,
			 std::string &out_canon,
			 int32_t *out_expert_idx,
			 std::string *out_expert_kind,
			 uint32_t *out_expert_layer)
{
	if (out_expert_idx)
		*out_expert_idx = -1;

	if (stripped == "embed_tokens.weight") { out_canon = "token_embd.weight"; return true; }
	if (stripped == "norm.weight")         { out_canon = "output_norm.weight"; return true; }
	if (stripped == "lm_head.weight")      { out_canon = "output.weight"; return true; }

	if (starts_with(stripped, "mtp.")) {
		std::string rest = stripped.substr(4u);
		const std::string pfx = "blk." + std::to_string(cfg.n_layers) + ".";
		if (cfg.is_glm5()) {
			/* mlx-lm names the embedded block `mtp.0.block.<layer tensor>` next to `mtp.0.{eh_proj,enorm,hnorm,norm}`. */
			if (starts_with(rest, "0."))
				rest.erase(0, 2u);
			if (starts_with(rest, "block."))
				rest.erase(0, 6u);
		}
		if (rest == "enorm.weight" || rest == "pre_fc_norm_embedding.weight") {
			out_canon = pfx + "nextn.enorm.weight"; return true;
		}
		if (rest == "hnorm.weight" || rest == "pre_fc_norm_hidden.weight") {
			out_canon = pfx + "nextn.hnorm.weight"; return true;
		}
		if (rest == "eh_proj.weight" || rest == "fc.weight") {
			out_canon = pfx + "nextn.eh_proj.weight"; return true;
		}
		if (rest == "shared_head.norm.weight" || rest == "norm.weight") {
			out_canon = pfx + "nextn.shared_head_norm.weight"; return true;
		}
		if (starts_with(rest, "layers.0."))
			rest.erase(0, 9u);
		else if (starts_with(rest, "layer."))
			rest.erase(0, 6u);
		std::string fake = "layers." + std::to_string(cfg.n_layers) + "." + rest;
		return hf_map_to_canonical(fake, cfg, out_canon, out_expert_idx,
					   out_expert_kind, out_expert_layer);
	}

	if (!starts_with(stripped, "layers."))
		return false;
	size_t dot = stripped.find('.', 7u);
	if (dot == std::string::npos || dot <= 7u)
		return false;
	uint64_t layer_u64 = 0u;
	for (size_t i = 7u; i < dot; i++) {
		char c = stripped[i];
		if (c < '0' || c > '9')
			return false;
		layer_u64 = layer_u64 * 10u + static_cast<uint64_t>(c - '0');
		if (layer_u64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
			return false;
	}
	uint32_t layer = static_cast<uint32_t>(layer_u64);
	std::string sub = stripped.substr(dot + 1u);
	std::string pfx = "blk." + std::to_string(layer) + ".";

	if (cfg.is_glm5()) {
		/* mlx-lm groups the KDA decay gate under `forget_gate` and names the mHC sets `attn_hc.*` / `ffn_hc.*`. */
		static const std::string kForget = "self_attn.forget_gate.";
		if (starts_with(sub, kForget))
			sub = "self_attn." + sub.substr(kForget.size());
		for (const char *site : {"attn", "ffn"}) {
			const std::string head = std::string(site) + "_hc.";
			if (starts_with(sub, head)) {
				out_canon = pfx + "hc_" + site + "_" + sub.substr(head.size());
				return true;
			}
		}
		/* Kimi Delta Attention (q / k / v / o reuse the generic attention names below). */
		static const struct { const char *hf; const char *canon; } kKda[] = {
			{"self_attn.q_conv1d.weight", "kda_q_conv1d.weight"},
			{"self_attn.k_conv1d.weight", "kda_k_conv1d.weight"},
			{"self_attn.v_conv1d.weight", "kda_v_conv1d.weight"},
			{"self_attn.conv1d.weight",   "kda_conv1d.weight"},
			{"self_attn.f_a_proj.weight", "kda_f_a.weight"},
			{"self_attn.f_b_proj.weight", "kda_f_b.weight"},
			{"self_attn.g_a_proj.weight", "kda_g_a.weight"},
			{"self_attn.g_b_proj.weight", "kda_g_b.weight"},
			{"self_attn.b_proj.weight",   "kda_b.weight"},
			{"self_attn.A_log",           "kda_a_log"},
			{"self_attn.dt_bias",         "kda_dt.bias"},
			{"self_attn.o_norm.weight",   "kda_o_norm.weight"},
			/* DeepSeek Sparse Attention indexer */
			{"self_attn.indexer.wq_b.weight",         "indexer.wq_b.weight"},
			{"self_attn.indexer.wk.weight",           "indexer.wk.weight"},
			{"self_attn.indexer.weights_proj.weight", "indexer.weights_proj.weight"},
			{"self_attn.indexer.k_norm.weight",       "indexer.k_norm.weight"},
			{"self_attn.indexer.k_norm.bias",         "indexer.k_norm.bias"},
			{"self_attn.indexer.index_kpool_compress_ape",         "indexer.index_kpool_compress_ape"},
			{"self_attn.indexer.index_kpool_compress_ape.weight",  "indexer.index_kpool_compress_ape"},
			{"self_attn.indexer.index_kpool_compress_gate",        "indexer.index_kpool_compress_gate"},
			{"self_attn.indexer.index_kpool_compress_gate.weight", "indexer.index_kpool_compress_gate"},
		};
		for (const auto &m : kKda) {
			if (sub == m.hf) {
				out_canon = pfx + m.canon;
				return true;
			}
		}
	}

	if (sub == "input_layernorm.weight")          { out_canon = pfx + "attn_norm.weight"; return true; }
	if (sub == "post_attention_layernorm.weight") { out_canon = pfx + "post_attention_norm.weight"; return true; }

	if (sub == "self_attn.q_proj.weight") { out_canon = pfx + "attn_q.weight"; return true; }
	if (sub == "self_attn.q_proj.bias")   { out_canon = pfx + "attn_q.bias"; return true; }
	if (sub == "self_attn.k_proj.weight") { out_canon = pfx + "attn_k.weight"; return true; }
	if (sub == "self_attn.k_proj.bias")   { out_canon = pfx + "attn_k.bias"; return true; }
	if (sub == "self_attn.v_proj.weight") { out_canon = pfx + "attn_v.weight"; return true; }
	if (sub == "self_attn.v_proj.bias")   { out_canon = pfx + "attn_v.bias"; return true; }
	if (sub == "self_attn.o_proj.weight") { out_canon = pfx + "attn_output.weight"; return true; }
	if (sub == "self_attn.o_proj.bias")   { out_canon = pfx + "attn_output.bias"; return true; }
	if (sub == "self_attn.q_norm.weight") { out_canon = pfx + "attn_q_norm.weight"; return true; }
	if (sub == "self_attn.k_norm.weight") { out_canon = pfx + "attn_k_norm.weight"; return true; }

	/* DeepSeek-family MLA attention (kv_a_proj_with_mqa emits [kv_lora_rank | rope] rows). */
	if (sub == "self_attn.q_a_proj.weight")           { out_canon = pfx + "attn_q_a.weight"; return true; }
	if (sub == "self_attn.q_a_proj.bias")             { out_canon = pfx + "attn_q_a.bias"; return true; }
	if (sub == "self_attn.q_a_layernorm.weight")      { out_canon = pfx + "attn_q_a_norm.weight"; return true; }
	if (sub == "self_attn.q_b_proj.weight")           { out_canon = pfx + "attn_q_b.weight"; return true; }
	if (sub == "self_attn.kv_a_proj_with_mqa.weight") { out_canon = pfx + "attn_kv_a_mqa.weight"; return true; }
	if (sub == "self_attn.kv_a_proj_with_mqa.bias")   { out_canon = pfx + "attn_kv_a_mqa.bias"; return true; }
	if (sub == "self_attn.kv_a_layernorm.weight")     { out_canon = pfx + "attn_kv_a_norm.weight"; return true; }
	if (sub == "self_attn.kv_b_proj.weight")          { out_canon = pfx + "attn_kv_b.weight"; return true; }
	if (sub == "self_attn.embed_q.weight")            { out_canon = pfx + "attn_k_b.weight"; return true; }
	if (sub == "self_attn.unembed_out.weight")        { out_canon = pfx + "attn_v_b.weight"; return true; }

	if (sub == "linear_attn.in_proj_qkv.weight")  { out_canon = pfx + "attn_qkv.weight"; return true; }
	if (sub == "linear_attn.in_proj_qkvz.weight") { out_canon = pfx + "attn_qkvz.weight"; return true; }
	if (sub == "linear_attn.in_proj_z.weight")    { out_canon = pfx + "attn_gate.weight"; return true; }
	if (sub == "linear_attn.in_proj_a.weight")    { out_canon = pfx + "ssm_alpha.weight"; return true; }
	if (sub == "linear_attn.in_proj_b.weight")    { out_canon = pfx + "ssm_beta.weight"; return true; }
	if (sub == "linear_attn.in_proj_ba.weight")   { out_canon = pfx + "ssm_ba.weight"; return true; }
	if (sub == "linear_attn.out_proj.weight")     { out_canon = pfx + "ssm_out.weight"; return true; }
	if (sub == "linear_attn.conv1d.weight")       { out_canon = pfx + "ssm_conv1d.weight"; return true; }
	if (sub == "linear_attn.A_log")               { out_canon = pfx + "ssm_a"; return true; }
	if (sub == "linear_attn.dt_bias")             { out_canon = pfx + "ssm_dt.bias"; return true; }
	if (sub == "linear_attn.norm.weight")         { out_canon = pfx + "ssm_norm.weight"; return true; }

	if (sub == "mlp.gate_proj.weight") { out_canon = pfx + "ffn_gate.weight"; return true; }
	if (sub == "mlp.up_proj.weight")   { out_canon = pfx + "ffn_up.weight"; return true; }
	if (sub == "mlp.down_proj.weight") { out_canon = pfx + "ffn_down.weight"; return true; }

	if (sub == "mlp.gate.weight")                   { out_canon = pfx + "ffn_gate_inp.weight"; return true; }
	if (sub == "mlp.switch_mlp.gate_proj.weight")   { out_canon = pfx + "ffn_gate_exps.weight"; return true; }
	if (sub == "mlp.switch_mlp.up_proj.weight")     { out_canon = pfx + "ffn_up_exps.weight"; return true; }
	if (sub == "mlp.switch_mlp.down_proj.weight")   { out_canon = pfx + "ffn_down_exps.weight"; return true; }
	if (sub == "mlp.shared_expert_gate.weight")     { out_canon = pfx + "ffn_gate_inp_shexp.weight"; return true; }
	if (sub == "mlp.shared_expert.gate_proj.weight"){ out_canon = pfx + "ffn_gate_shexp.weight"; return true; }
	if (sub == "mlp.shared_expert.up_proj.weight")  { out_canon = pfx + "ffn_up_shexp.weight"; return true; }
	if (sub == "mlp.shared_expert.down_proj.weight"){ out_canon = pfx + "ffn_down_shexp.weight"; return true; }

	/* DeepSeek-family routed-expert score correction and (ungated) shared experts. */
	if (sub == "mlp.gate.e_score_correction_bias")      { out_canon = pfx + "exp_probs_b.bias"; return true; }
	if (sub == "mlp.shared_experts.gate_proj.weight")   { out_canon = pfx + "ffn_gate_shexp.weight"; return true; }
	if (sub == "mlp.shared_experts.up_proj.weight")     { out_canon = pfx + "ffn_up_shexp.weight"; return true; }
	if (sub == "mlp.shared_experts.down_proj.weight")   { out_canon = pfx + "ffn_down_shexp.weight"; return true; }

	/*
	 * DeepSeek-family embedded multi-token-prediction block: layer index n_layers carries the
	 * usual transformer weights plus the nextn projections. Its embed_tokens / shared_head.head
	 * duplicate the trunk tensors and are left unmapped.
	 */
	if (cfg.uses_mla() && layer == cfg.n_layers) {
		if (sub == "enorm.weight")             { out_canon = pfx + "nextn.enorm.weight"; return true; }
		if (sub == "hnorm.weight")             { out_canon = pfx + "nextn.hnorm.weight"; return true; }
		if (sub == "eh_proj.weight")           { out_canon = pfx + "nextn.eh_proj.weight"; return true; }
		if (sub == "shared_head.norm.weight")  { out_canon = pfx + "nextn.shared_head_norm.weight"; return true; }
	}

	if (starts_with(sub, "mlp.experts.")) {
		size_t edot = sub.find('.', 12u);
		if (edot != std::string::npos) {
			uint64_t eidx_u64 = 0u;
			bool ok = (edot > 12u);
			for (size_t i = 12u; i < edot; i++) {
				char c = sub[i];
				if (c < '0' || c > '9') { ok = false; break; }
				eidx_u64 = eidx_u64 * 10u + static_cast<uint64_t>(c - '0');
				if (eidx_u64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
					ok = false;
					break;
				}
			}
			if (ok) {
				std::string proj = sub.substr(edot + 1u);
				std::string kind;
				if (proj == "gate_proj.weight") kind = "gate";
				else if (proj == "up_proj.weight") kind = "up";
				else if (proj == "down_proj.weight") kind = "down";
				if (!kind.empty()) {
					out_canon = pfx + "ffn_" + kind + "_exps.weight";
					if (out_expert_idx)   *out_expert_idx   = static_cast<int32_t>(eidx_u64);
					if (out_expert_kind)  *out_expert_kind  = kind;
					if (out_expert_layer) *out_expert_layer = layer;
					return true;
				}
			}
		}
	}

	if (starts_with(sub, "hc_") || starts_with(sub, "ple_") ||
	    starts_with(sub, "indexer_") || starts_with(sub, "indexer.")) {
		out_canon = pfx + sub;
		return true;
	}

	return false;
}

bool hf_is_zero_centered_norm(ArchKind arch, const std::string &canon)
{
	if (arch != ArchKind::Qwen35 && arch != ArchKind::Qwen35Moe && arch != ArchKind::Qwen4Exp)
		return false;
	return canon == "output_norm.weight" ||
	       ends_with(canon, ".attn_norm.weight") ||
	       ends_with(canon, ".post_attention_norm.weight") ||
	       ends_with(canon, ".attn_q_norm.weight") ||
	       ends_with(canon, ".attn_k_norm.weight") ||
	       ends_with(canon, ".nextn.enorm.weight") ||
	       ends_with(canon, ".nextn.hnorm.weight") ||
	       ends_with(canon, ".nextn.shared_head_norm.weight");
}

SafetensorsHfArchive::~SafetensorsHfArchive()
{
	close();
}

void SafetensorsHfArchive::close()
{
	for (ShardMapping &s : shards_) {
		if (s.mapped && s.mapped != MAP_FAILED && s.size > 0u)
			munmap(s.mapped, s.size);
		if (s.fd >= 0)
			::close(s.fd);
	}
	shards_.clear();
	total_file_size_ = 0u;
	dir_path_.clear();
	config_json_ = JsonValue();
	cfg_ = ModelConfig{};
	raw_tensors_.clear();
}

void SafetensorsHfArchive::for_each_fingerprint_source(
	const std::function<void(const std::string &, const uint8_t *, size_t)> &fn) const
{
	for (const auto &kv : raw_tensors_) {
		const SafetensorsRawTensor &rt = kv.second;
		if (rt.data && rt.nbytes > 0u)
			fn(rt.raw_name, rt.data, rt.nbytes);
	}
}

int SafetensorsHfArchive::open_shard(const std::string &file_path, std::string *err)
{
	int fd = ::open(file_path.c_str(), O_RDONLY);
	if (fd < 0) {
		set_err(err, "failed to open safetensors shard " + file_path);
		return -errno;
	}
	struct stat st{};
	if (fstat(fd, &st) != 0) {
		int e = errno ? errno : EINVAL;
		::close(fd);
		set_err(err, "failed to stat safetensors shard " + file_path);
		return -e;
	}
	if (!S_ISREG(st.st_mode) || st.st_size < 16) {
		::close(fd);
		set_err(err, "invalid or truncated safetensors shard " + file_path);
		return -EINVAL;
	}
	size_t fsize = static_cast<size_t>(st.st_size);
	void *p = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
	if (p == MAP_FAILED) {
		int e = errno ? errno : ENOMEM;
		::close(fd);
		set_err(err, "mmap failed for " + file_path);
		return -e;
	}
	uint8_t *base = static_cast<uint8_t *>(p);
	shards_.push_back(ShardMapping{fd, base, fsize});
	total_file_size_ += fsize;

	uint64_t header_len = 0;
	std::memcpy(&header_len, base, sizeof(header_len));
	if (header_len == 0u || header_len > kMaxSafetensorsHeaderBytes ||
	    8u + header_len > fsize) {
		set_err(err, "invalid safetensors header length in " + file_path);
		return -EINVAL;
	}

	JsonValue hdr;
	std::string_view hdr_sv(reinterpret_cast<const char *>(base + 8u),
				static_cast<size_t>(header_len));
	int rc = json_parse(hdr_sv, hdr, err);
	if (rc != 0 || !hdr.is_object()) {
		if (err && err->empty())
			set_err(err, "corrupt safetensors JSON header in " + file_path);
		return -EINVAL;
	}

	const uint64_t data_base = 8u + header_len;
	const uint64_t data_max  = fsize - data_base;

	for (const auto &kv : hdr.as_object()) {
		if (kv.first == "__metadata__")
			continue;
		if (!kv.second.is_object()) {
			set_err(err, "invalid tensor entry '" + kv.first + "' in " + file_path);
			return -EINVAL;
		}
		const JsonValue *dtv  = kv.second.find("dtype");
		const JsonValue *shv  = kv.second.find("shape");
		const JsonValue *offv = kv.second.find("data_offsets");
		if (!dtv || !dtv->is_string() || !shv || !shv->is_array() ||
		    !offv || !offv->is_array() || offv->as_array().size() != 2u) {
			set_err(err, "malformed tensor descriptor '" + kv.first + "'");
			return -EINVAL;
		}

		PlaneDtype dt = PlaneDtype::Unknown;
		const std::string &dts = dtv->as_string();
		if (dts == "F32")          dt = PlaneDtype::F32;
		else if (dts == "F16")     dt = PlaneDtype::F16;
		else if (dts == "BF16")    dt = PlaneDtype::BF16;
		else if (dts == "U32")     dt = PlaneDtype::U32;
		else if (dts == "I32")     dt = PlaneDtype::I32;
		else if (dts == "U8")      dt = PlaneDtype::U8;
		else if (dts == "F8_E4M3") dt = PlaneDtype::F8E4M3;
		else if (dts == "I16")     dt = PlaneDtype::I16;
		else if (dts == "F8_E5M2") {
			set_err(err, "unsupported safetensors dtype F8_E5M2 on '" + kv.first + "'");
			return -ENOTSUP;
		}

		const JsonValue &off0_v = offv->as_array()[0];
		const JsonValue &off1_v = offv->as_array()[1];
		if (!off0_v.is_int() || !off1_v.is_int()) {
			set_err(err, "non-integer data_offsets in tensor '" + kv.first + "'");
			return -EINVAL;
		}
		int64_t off0 = off0_v.as_int(-1);
		int64_t off1 = off1_v.as_int(-1);
		if (off0 < 0 || off1 < off0 || static_cast<uint64_t>(off1) > data_max) {
			set_err(err, "tensor '" + kv.first + "' offsets out of bounds");
			return -EINVAL;
		}

		SafetensorsRawTensor rt;
		rt.raw_name = kv.first;
		rt.dtype    = dt;
		uint64_t nelem = 1u;
		for (const JsonValue &d : shv->as_array()) {
			if (!d.is_int()) {
				set_err(err, "non-integer dimension in tensor '" + kv.first + "'");
				return -EINVAL;
			}
			int64_t dv = d.as_int(-1);
			if (dv < 0) {
				set_err(err, "negative dimension in tensor '" + kv.first + "'");
				return -EINVAL;
			}
			rt.shape.push_back(static_cast<uint64_t>(dv));
			if (!checked_mul_u64(nelem, static_cast<uint64_t>(dv), nelem)) {
				set_err(err, "element count overflow in tensor '" + kv.first + "'");
				return -EINVAL;
			}
		}
		rt.nbytes = static_cast<size_t>(off1 - off0);
		rt.data   = base + data_base + static_cast<size_t>(off0);

		size_t eb = plane_dtype_bytes(dt);
		if (eb > 0u) {
			uint64_t expected_bytes = 0u;
			if (!checked_mul_u64(nelem, static_cast<uint64_t>(eb), expected_bytes) ||
			    expected_bytes != static_cast<uint64_t>(rt.nbytes)) {
				set_err(err, "byte size mismatch for tensor '" + kv.first + "'");
				return -EINVAL;
			}
		}
		raw_tensors_[kv.first] = std::move(rt);
	}

	return 0;
}

int SafetensorsHfArchive::build_config_from_json(std::string *err)
{
	cfg_ = ModelConfig{};
	const JsonValue *tc = pick_text_config(config_json_);
	const JsonValue *rt = &config_json_;

	std::string mtype;
	if (const JsonValue *mt = tc->find("model_type"); mt && mt->is_string())
		mtype = mt->as_string();
	else if (const JsonValue *mt2 = rt->find("model_type"); mt2 && mt2->is_string())
		mtype = mt2->as_string();

	cfg_.arch_name = mtype;
	if (mtype == "qwen3_5_moe" || mtype == "qwen3_5_moe_text")
		cfg_.arch = ArchKind::Qwen35Moe;
	else if (mtype == "qwen3_5" || mtype == "qwen3_5_text")
		cfg_.arch = ArchKind::Qwen35;
	else if (mtype == "qwen4exp" || mtype == "qwen4_exp" ||
		 mtype == "qwen3_8_next" || mtype == "qwen3_8_flash")
		cfg_.arch = ArchKind::Qwen4Exp;
	else if (mtype == "qwen3" || mtype == "qwen3_moe")
		cfg_.arch = ArchKind::Qwen3;
	else if (mtype == "qwen2")
		cfg_.arch = ArchKind::Qwen2;
	else if (mtype == "llama")
		cfg_.arch = ArchKind::Llama;
	else if (glm5_hf_model_type_supported(mtype))
		cfg_.arch = ArchKind::Glm5Next;
	else if (mla_hf_model_type_supported(mtype, tc, rt))
		cfg_.arch = ArchKind::DeepSeekMla;
	else {
		set_err(err, "unsupported safetensors model_type: '" + mtype + "'");
		return -ENOTSUP;
	}

	get_u32_any(tc, rt, "vocab_size", cfg_.vocab_size);
	get_u32_any(tc, rt, "num_hidden_layers", cfg_.n_layers);
	get_u32_any(tc, rt, "hidden_size", cfg_.d_model);
	get_u32_any(tc, rt, "intermediate_size", cfg_.d_ff);
	get_u32_any(tc, rt, "num_attention_heads", cfg_.n_heads);
	get_u32_any(tc, rt, "num_key_value_heads", cfg_.n_kv_heads);
	if (cfg_.n_kv_heads == 0u)
		cfg_.n_kv_heads = cfg_.n_heads;
	get_u32_any(tc, rt, "head_dim", cfg_.head_dim);
	if (cfg_.head_dim == 0u && cfg_.n_heads > 0u)
		cfg_.head_dim = cfg_.d_model / cfg_.n_heads;
	get_u32_any(tc, rt, "max_position_embeddings", cfg_.max_seq_len);
	get_f32_any(tc, rt, "rms_norm_eps", cfg_.rms_eps);
	get_f32_any(tc, rt, "rope_theta", cfg_.rope_theta);
	get_bool_any(tc, rt, "tie_word_embeddings", cfg_.tied_embeddings);
	get_bool_any(tc, rt, "attention_bias", cfg_.has_qkv_bias);
	get_u32_any(tc, rt, "mtp_num_hidden_layers", cfg_.n_mtp_layers);

	float partial_rotary = 1.0f;
	get_f32_any(tc, rt, "partial_rotary_factor", partial_rotary);
	if (const JsonValue *rp = tc->find("rope_parameters"); rp && rp->is_object()) {
		if (const JsonValue *th = rp->find("rope_theta"); th && th->is_number())
			cfg_.rope_theta = static_cast<float>(th->as_double(cfg_.rope_theta));
		if (const JsonValue *prf = rp->find("partial_rotary_factor"); prf && prf->is_number())
			partial_rotary = static_cast<float>(prf->as_double(partial_rotary));
	}
	if (!std::isfinite(partial_rotary) || partial_rotary <= 0.0f || partial_rotary > 1.0f)
		partial_rotary = 1.0f;
	cfg_.rotary_dim = static_cast<uint32_t>(std::lround(cfg_.head_dim * partial_rotary));
	if (cfg_.rotary_dim == 0u || cfg_.rotary_dim > cfg_.head_dim)
		cfg_.rotary_dim = cfg_.head_dim;

	cfg_.rope_neox = (cfg_.arch != ArchKind::Llama);

	get_u32_any(tc, rt, "num_experts", cfg_.n_experts);
	get_u32_any(tc, rt, "num_experts_per_tok", cfg_.n_experts_used);
	get_u32_any(tc, rt, "moe_intermediate_size", cfg_.d_ff_expert);
	get_u32_any(tc, rt, "shared_expert_intermediate_size", cfg_.d_ff_shared);
	if (cfg_.n_experts > 0u && cfg_.arch == ArchKind::Qwen35)
		cfg_.arch = ArchKind::Qwen35Moe;
	if (cfg_.d_ff_shared > 0u)
		cfg_.has_shared_expert = true;
	get_bool_any(tc, rt, "norm_topk_prob", cfg_.expert_weights_norm);

	if (cfg_.arch == ArchKind::Qwen35 || cfg_.arch == ArchKind::Qwen35Moe ||
	    cfg_.arch == ArchKind::Qwen4Exp) {
		cfg_.has_attn_output_gate = true;
		get_bool_any(tc, rt, "attn_output_gate", cfg_.has_attn_output_gate);
		cfg_.full_attention_interval = 4u;
		get_u32_any(tc, rt, "full_attention_interval", cfg_.full_attention_interval);
		get_u32_any(tc, rt, "linear_conv_kernel_dim", cfg_.ssm_conv_kernel);
		get_u32_any(tc, rt, "linear_num_key_heads", cfg_.ssm_key_heads);
		get_u32_any(tc, rt, "linear_num_value_heads", cfg_.ssm_val_heads);
		get_u32_any(tc, rt, "linear_key_head_dim", cfg_.ssm_key_dim);
		get_u32_any(tc, rt, "linear_value_head_dim", cfg_.ssm_val_dim);
		cfg_.ssm_inner_dim = cfg_.ssm_val_heads * cfg_.ssm_val_dim;
		cfg_.ssm_qkv_dim   = 2u * cfg_.ssm_key_heads * cfg_.ssm_key_dim + cfg_.ssm_inner_dim;
		cfg_.ssm_gate_sigmoid = (cfg_.arch == ArchKind::Qwen4Exp);
		cfg_.ssm_v_head_interleaved = true;

		cfg_.layer_kinds.resize(cfg_.n_layers, LayerKind::FullAttention);
		if (const JsonValue *lt = tc->find("layer_types");
		    lt && lt->is_array() && lt->as_array().size() == cfg_.n_layers) {
			for (uint32_t l = 0; l < cfg_.n_layers; l++) {
				const auto &el = lt->as_array()[l];
				if (el.is_string() && el.as_string() == "linear_attention")
					cfg_.layer_kinds[l] = LayerKind::LinearAttention;
				else
					cfg_.layer_kinds[l] = LayerKind::FullAttention;
			}
		} else {
			for (uint32_t l = 0; l < cfg_.n_layers; l++) {
				bool full = (cfg_.full_attention_interval <= 1u) ||
					    (((l + 1u) % cfg_.full_attention_interval) == 0u);
				cfg_.layer_kinds[l] = full ? LayerKind::FullAttention
							   : LayerKind::LinearAttention;
			}
		}
	} else {
		cfg_.layer_kinds.assign(cfg_.n_layers, LayerKind::FullAttention);
	}

	get_u32_any(tc, rt, "hc_mult", cfg_.hc_mult);
	get_u32_any(tc, rt, "hc_low_rank", cfg_.hc_low_rank);
	get_u32_any(tc, rt, "indexer_n_heads", cfg_.indexer_n_heads);
	get_u32_any(tc, rt, "indexer_head_dim", cfg_.indexer_head_dim);
	get_u32_any(tc, rt, "indexer_top_k", cfg_.indexer_top_k);

	if (cfg_.arch == ArchKind::DeepSeekMla) {
		const int mrc = mla_apply_hf_config(tc, rt, cfg_, err);
		if (mrc != 0)
			return mrc;
	} else if (cfg_.arch == ArchKind::Glm5Next) {
		const int grc = glm5_apply_hf_config(tc, rt, cfg_, err);
		if (grc != 0)
			return grc;
	}

	if (cfg_.vocab_size == 0u || cfg_.n_layers == 0u || cfg_.d_model == 0u ||
	    cfg_.n_heads == 0u || cfg_.head_dim == 0u) {
		set_err(err, "incomplete model dimensions in config.json");
		return -EINVAL;
	}
	return 0;
}

int SafetensorsHfArchive::open(const std::string &path, std::string *err)
{
	close();

	struct stat st{};
	if (stat(path.c_str(), &st) != 0) {
		set_err(err, "cannot stat safetensors model path: " + path);
		return -errno;
	}

	std::vector<std::string> shard_paths;
	if (S_ISDIR(st.st_mode)) {
		dir_path_ = path;
		std::string idx_path = hf_join_path(dir_path_, "model.safetensors.index.json");
		std::string idx_raw;
		if (hf_read_file_string(idx_path, idx_raw)) {
			JsonValue idx;
			if (json_parse(idx_raw, idx, err) != 0 || !idx.is_object())
				return -EINVAL;
			const JsonValue *wm = idx.find("weight_map");
			if (!wm || !wm->is_object()) {
				set_err(err, "model.safetensors.index.json missing weight_map");
				return -EINVAL;
			}
			std::set<std::string> unique_files;
			for (const auto &kv : wm->as_object()) {
				if (!kv.second.is_string())
					continue;
				const std::string &fname = kv.second.as_string();
				if (!is_safe_relative_filename(fname)) {
					set_err(err, "unsafe shard filename in index: " + fname);
					return -EINVAL;
				}
				unique_files.insert(fname);
			}
			for (const std::string &fname : unique_files)
				shard_paths.push_back(hf_join_path(dir_path_, fname));
		} else {
			std::string single = hf_join_path(dir_path_, "model.safetensors");
			struct stat sst{};
			if (stat(single.c_str(), &sst) == 0 && S_ISREG(sst.st_mode)) {
				shard_paths.push_back(single);
			} else {
				DIR *d = opendir(dir_path_.c_str());
				if (!d) {
					set_err(err, "failed to list directory: " + dir_path_);
					return -errno;
				}
				struct dirent *ent = nullptr;
				while ((ent = readdir(d)) != nullptr) {
					std::string name(ent->d_name);
					if (ends_with(name, ".safetensors"))
						shard_paths.push_back(hf_join_path(dir_path_, name));
				}
				closedir(d);
				std::sort(shard_paths.begin(), shard_paths.end());
			}
		}
	} else {
		dir_path_ = hf_parent_dir(path);
		shard_paths.push_back(path);
	}

	if (shard_paths.empty()) {
		set_err(err, "no .safetensors files found in " + path);
		return -ENOENT;
	}

	std::string cfg_raw;
	std::string cfg_path = hf_join_path(dir_path_, "config.json");
	if (!hf_read_file_string(cfg_path, cfg_raw)) {
		set_err(err, "missing config.json in " + dir_path_);
		return -ENOENT;
	}
	int rc = json_parse(cfg_raw, config_json_, err);
	if (rc != 0 || !config_json_.is_object()) {
		if (err && err->empty())
			set_err(err, "invalid config.json");
		close();
		return -EINVAL;
	}

	rc = build_config_from_json(err);
	if (rc != 0) {
		close();
		return rc;
	}

	for (const std::string &sp : shard_paths) {
		rc = open_shard(sp, err);
		if (rc != 0) {
			close();
			return rc;
		}
	}

	return 0;
}

int SafetensorsHfArchive::load_tokenizer(Tokenizer &tok, std::string *err) const
{
	if (!is_open()) {
		set_err(err, "SafetensorsHfArchive is not open");
		return -EINVAL;
	}
	return tok.load_from_hf_json(dir_path_, err);
}

} /* namespace cinder */
