/*
 * Cinder: engine/hf_config.cpp
 *
 * Container-agnostic HuggingFace config.json parser, tokenizer loader,
 * filesystem helpers, and canonical HF -> GGML tensor-name mapper.
 */

#include "hf_config.h"
#include "encoder_model.h"
#include "glm5_model.h"
#include "mla_model.h"
#include "rope_math.h"
#include "tokenizer.h"

#include <cerrno>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cinder {
namespace {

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

} /* namespace */

bool hf_read_file_string(const std::string &path, std::string &out)
{
	constexpr uint64_t kMaxHfConfigFileBytes = 256ULL * 1024ULL * 1024ULL;
	const int fd = ::open(path.c_str(), O_RDONLY);
	if (fd < 0)
		return false;
	struct stat st{};
	if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
	    static_cast<uint64_t>(st.st_size) > kMaxHfConfigFileBytes) {
		::close(fd);
		return false;
	}
	const size_t total = static_cast<size_t>(st.st_size);
	out.assign(total, '\0');
	size_t off = 0u;
	while (off < total) {
		const ssize_t n = ::read(fd, out.data() + off, total - off);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			::close(fd);
			out.clear();
			return false;
		}
		if (n == 0)
			break;
		off += static_cast<size_t>(n);
	}
	::close(fd);
	out.resize(off);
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
		if (starts_with(s, "bert.")) {
			s.erase(0, std::strlen("bert."));
			continue;
		}
		if (starts_with(s, "roberta.")) {
			s.erase(0, std::strlen("roberta."));
			continue;
		}
		if (starts_with(s, "xlm_roberta.")) {
			s.erase(0, std::strlen("xlm_roberta."));
			continue;
		}
		if (starts_with(s, "modernbert.")) {
			s.erase(0, std::strlen("modernbert."));
			continue;
		}
		if (starts_with(s, "distilbert.")) {
			s.erase(0, std::strlen("distilbert."));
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

uint64_t hf_expected_in_dim_for_canonical(const std::string &canon, const ModelConfig &cfg)
{
	if (canon == "token_embd.weight" || canon == "output.weight" ||
	    canon == "position_embd.weight" || canon == "token_type_embd.weight" ||
	    canon == "cls.pooler.weight" || canon == "cls.output.weight")
		return cfg.d_model;
	if (ends_with(canon, ".attn_q.weight") || ends_with(canon, ".attn_k.weight") ||
	    ends_with(canon, ".attn_v.weight") || ends_with(canon, ".attn_qkv.weight") ||
	    ends_with(canon, ".attn_qkvz.weight") || ends_with(canon, ".attn_gate.weight") ||
	    ends_with(canon, ".ssm_alpha.weight") || ends_with(canon, ".ssm_beta.weight") ||
	    ends_with(canon, ".ssm_ba.weight") || ends_with(canon, ".ffn_gate.weight") ||
	    ends_with(canon, ".ffn_up.weight") || ends_with(canon, ".ffn_gate_up.weight") ||
	    ends_with(canon, ".ffn_gate_inp.weight") ||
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
	    ends_with(canon, ".indexer.qk_proj.weight") ||
	    ends_with(canon, ".indexer.index_kpool_compress_gate")) { /* canonical names carry no `.weight` here */
		return cfg.d_model;
	}
	if (canon == "output_hc_down.weight" ||
	    ends_with(canon, ".hc_attn_down.weight") || ends_with(canon, ".hc_ffn_down.weight") ||
	    ends_with(canon, ".hc_attn_inject.weight") || ends_with(canon, ".hc_ffn_inject.weight") ||
	    ends_with(canon, ".nextn.hc_head_down.weight")) {
		return static_cast<uint64_t>(cfg.d_model) * cfg.hc_mult;
	}
	if (canon == "output_hc_up.weight" ||
	    ends_with(canon, ".hc_attn_up.weight") || ends_with(canon, ".hc_ffn_up.weight") ||
	    ends_with(canon, ".nextn.hc_head_up.weight")) {
		return cfg.hc_low_rank;
	}
	if (ends_with(canon, ".ple_key.weight") || ends_with(canon, ".ple_value.weight"))
		return static_cast<uint64_t>(cfg.ple_n_heads) * cfg.ple_head_dim;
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
	if (stripped == "embeddings.word_embeddings.weight" ||
	    stripped == "embeddings.tok_embeddings.weight") {
		out_canon = "token_embd.weight"; return true;
	}
	if (stripped == "embeddings.position_embeddings.weight") {
		out_canon = "position_embd.weight"; return true;
	}
	if (stripped == "embeddings.token_type_embeddings.weight") {
		out_canon = "token_type_embd.weight"; return true;
	}
	if (stripped == "embeddings.LayerNorm.weight" || stripped == "embeddings.LayerNorm.gamma" ||
	    stripped == "embeddings.norm.weight") {
		out_canon = "token_embd_norm.weight"; return true;
	}
	if (stripped == "embeddings.LayerNorm.bias" || stripped == "embeddings.LayerNorm.beta" ||
	    stripped == "embeddings.norm.bias") {
		out_canon = "token_embd_norm.bias"; return true;
	}
	if (stripped == "final_norm.weight" || stripped == "encoder.final_norm.weight") {
		out_canon = "output_norm.weight"; return true;
	}
	if (stripped == "final_norm.bias" || stripped == "encoder.final_norm.bias") {
		out_canon = "output_norm.bias"; return true;
	}
	if (stripped == "pooler.dense.weight" || stripped == "classifier.dense.weight" ||
	    stripped == "head.dense.weight") {
		out_canon = "cls.pooler.weight"; return true;
	}
	if (stripped == "pooler.dense.bias" || stripped == "classifier.dense.bias" ||
	    stripped == "head.dense.bias") {
		out_canon = "cls.pooler.bias"; return true;
	}
	if (stripped == "head.norm.weight") {
		out_canon = "cls.norm.weight"; return true;
	}
	if (stripped == "head.norm.bias") {
		out_canon = "cls.norm.bias"; return true;
	}
	if (stripped == "classifier.weight" || stripped == "classifier.out_proj.weight") {
		out_canon = "cls.output.weight"; return true;
	}
	if (stripped == "classifier.bias" || stripped == "classifier.out_proj.bias") {
		out_canon = "cls.output.bias"; return true;
	}
	if (starts_with(stripped, "st_dense.")) {
		out_canon = stripped; return true;
	}
	if (stripped == "hyper_connection_mixer.hc_norm.weight") {
		out_canon = "output_hc_norm.weight"; return true;
	}
	if (stripped == "hyper_connection_mixer.input_mix_weight_down.weight") {
		out_canon = "output_hc_down.weight"; return true;
	}
	if (stripped == "hyper_connection_mixer.input_mix_weight_up.weight") {
		out_canon = "output_hc_up.weight"; return true;
	}
	if (stripped == "per_layer_token_embd.weight" || stripped == "per_layer_tok_embd.weight" ||
	    stripped == "per_layer_token_embd.scale"  || stripped == "per_layer_tok_embd.scale") {
		out_canon = stripped;
		return true;
	}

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
		if (rest == "hyper_connection_mixer.hc_norm.weight") {
			out_canon = pfx + "nextn.hc_head_norm.weight"; return true;
		}
		if (rest == "hyper_connection_mixer.input_mix_weight_down.weight") {
			out_canon = pfx + "nextn.hc_head_down.weight"; return true;
		}
		if (rest == "hyper_connection_mixer.input_mix_weight_up.weight") {
			out_canon = pfx + "nextn.hc_head_up.weight"; return true;
		}
		if (starts_with(rest, "layers.0."))
			rest.erase(0, 9u);
		else if (starts_with(rest, "layer."))
			rest.erase(0, 6u);
		std::string fake = "layers." + std::to_string(cfg.n_layers) + "." + rest;
		return hf_map_to_canonical(fake, cfg, out_canon, out_expert_idx,
					   out_expert_kind, out_expert_layer);
	}

	size_t layer_num_off = 0u;
	if (starts_with(stripped, "layers."))
		layer_num_off = 7u;
	else if (starts_with(stripped, "encoder.layer."))
		layer_num_off = 14u;
	else if (starts_with(stripped, "encoder.layers."))
		layer_num_off = 15u;
	else
		return false;
	size_t dot = stripped.find('.', layer_num_off);
	if (dot == std::string::npos || dot <= layer_num_off)
		return false;
	uint64_t layer_u64 = 0u;
	for (size_t i = layer_num_off; i < dot; i++) {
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
	if (cfg.is_gemma3()) {
		if (sub == "post_attention_layernorm.weight")   { out_canon = pfx + "attn_post_norm.weight"; return true; }
		if (sub == "pre_feedforward_layernorm.weight")  { out_canon = pfx + "ffn_norm.weight"; return true; }
		if (sub == "post_feedforward_layernorm.weight") { out_canon = pfx + "ffn_post_norm.weight"; return true; }
	}
	if (sub == "post_attention_layernorm.weight") { out_canon = pfx + "post_attention_norm.weight"; return true; }

	/* BERT / RoBERTa / XLM-RoBERTa layer weights */
	if (sub == "attention.self.query.weight")          { out_canon = pfx + "attn_q.weight"; return true; }
	if (sub == "attention.self.query.bias")            { out_canon = pfx + "attn_q.bias"; return true; }
	if (sub == "attention.self.key.weight")            { out_canon = pfx + "attn_k.weight"; return true; }
	if (sub == "attention.self.key.bias")              { out_canon = pfx + "attn_k.bias"; return true; }
	if (sub == "attention.self.value.weight")          { out_canon = pfx + "attn_v.weight"; return true; }
	if (sub == "attention.self.value.bias")            { out_canon = pfx + "attn_v.bias"; return true; }
	if (sub == "attention.output.dense.weight")        { out_canon = pfx + "attn_output.weight"; return true; }
	if (sub == "attention.output.dense.bias")          { out_canon = pfx + "attn_output.bias"; return true; }
	if (sub == "attention.output.LayerNorm.weight" ||
	    sub == "attention.output.LayerNorm.gamma")     { out_canon = pfx + "attn_post_norm.weight"; return true; }
	if (sub == "attention.output.LayerNorm.bias" ||
	    sub == "attention.output.LayerNorm.beta")      { out_canon = pfx + "attn_post_norm.bias"; return true; }
	if (sub == "intermediate.dense.weight")            { out_canon = pfx + "ffn_up.weight"; return true; }
	if (sub == "intermediate.dense.bias")              { out_canon = pfx + "ffn_up.bias"; return true; }
	if (sub == "output.dense.weight")                  { out_canon = pfx + "ffn_down.weight"; return true; }
	if (sub == "output.dense.bias")                    { out_canon = pfx + "ffn_down.bias"; return true; }
	if (sub == "output.LayerNorm.weight" ||
	    sub == "output.LayerNorm.gamma")               { out_canon = pfx + "ffn_post_norm.weight"; return true; }
	if (sub == "output.LayerNorm.bias" ||
	    sub == "output.LayerNorm.beta")                { out_canon = pfx + "ffn_post_norm.bias"; return true; }

	/* ModernBERT layer weights */
	if (sub == "attn_norm.weight")                     { out_canon = pfx + "attn_norm.weight"; return true; }
	if (sub == "attn_norm.bias")                       { out_canon = pfx + "attn_norm.bias"; return true; }
	if (sub == "attn.Wqkv.weight")                     { out_canon = pfx + "attn_qkv.weight"; return true; }
	if (sub == "attn.Wqkv.bias")                       { out_canon = pfx + "attn_qkv.bias"; return true; }
	if (sub == "attn.Wo.weight")                       { out_canon = pfx + "attn_output.weight"; return true; }
	if (sub == "attn.Wo.bias")                         { out_canon = pfx + "attn_output.bias"; return true; }
	if (sub == "mlp_norm.weight")                      { out_canon = pfx + "ffn_norm.weight"; return true; }
	if (sub == "mlp_norm.bias")                        { out_canon = pfx + "ffn_norm.bias"; return true; }
	if (sub == "mlp.Wi.weight")                        { out_canon = pfx + "ffn_gate_up.weight"; return true; }
	if (sub == "mlp.Wi.bias")                          { out_canon = pfx + "ffn_gate_up.bias"; return true; }
	if (sub == "mlp.Wo.weight")                        { out_canon = pfx + "ffn_down.weight"; return true; }
	if (sub == "mlp.Wo.bias")                          { out_canon = pfx + "ffn_down.bias"; return true; }

	/* Qwen4 mHC per-layer hyper-connection mixers */
	if (sub == "attn_hyper_connection.hc_norm.weight")               { out_canon = pfx + "hc_attn_norm.weight"; return true; }
	if (sub == "attn_hyper_connection.input_mix_weight_down.weight") { out_canon = pfx + "hc_attn_down.weight"; return true; }
	if (sub == "attn_hyper_connection.input_mix_weight_up.weight")   { out_canon = pfx + "hc_attn_up.weight"; return true; }
	if (sub == "attn_hyper_connection.block_inject_weight.weight")   { out_canon = pfx + "hc_attn_inject.weight"; return true; }
	if (sub == "mlp_hyper_connection.hc_norm.weight")                { out_canon = pfx + "hc_ffn_norm.weight"; return true; }
	if (sub == "mlp_hyper_connection.input_mix_weight_down.weight")  { out_canon = pfx + "hc_ffn_down.weight"; return true; }
	if (sub == "mlp_hyper_connection.input_mix_weight_up.weight")    { out_canon = pfx + "hc_ffn_up.weight"; return true; }
	if (sub == "mlp_hyper_connection.block_inject_weight.weight")    { out_canon = pfx + "hc_ffn_inject.weight"; return true; }

	/* Qwen4 QSA Sparse Indexer (fused Q+K projection & Q/K norms) */
	if (sub == "self_attn.indexer.index_qk_proj.weight") { out_canon = pfx + "indexer.qk_proj.weight"; return true; }
	if (sub == "self_attn.indexer.q_layernorm.weight")   { out_canon = pfx + "indexer.q_norm.weight"; return true; }
	if (sub == "self_attn.indexer.k_layernorm.weight")   { out_canon = pfx + "indexer.k_norm.weight"; return true; }

	/* Qwen4 PLE per-layer projections, norms, dilated conv1d, metadata & sharded n-gram tables */
	if (sub == "ple.key_proj.weight")   { out_canon = pfx + "ple_key.weight"; return true; }
	if (sub == "ple.value_proj.weight") { out_canon = pfx + "ple_value.weight"; return true; }
	if (sub == "ple.conv1d.weight")     { out_canon = pfx + "ple_conv1d.weight"; return true; }
	if (sub == "ple.norm_key.weight")   { out_canon = pfx + "ple_norm_key.weight"; return true; }
	if (sub == "ple.norm_query.weight") { out_canon = pfx + "ple_norm_query.weight"; return true; }
	if (sub == "ple.norm_conv.weight")  { out_canon = pfx + "ple_norm_conv.weight"; return true; }
	if (sub == "ple.ple_embedding.layer_multipliers")       { out_canon = pfx + "ple_layer_multipliers"; return true; }
	if (sub == "ple.ple_embedding.ngram_heads_offsets")     { out_canon = pfx + "ple_head_offsets"; return true; }
	if (sub == "ple.ple_embedding.ngram_heads_vocab_sizes") { out_canon = pfx + "ple_head_vocab_sizes"; return true; }
	{
		static constexpr const char kPleShardPfx[] = "ple.ple_embedding.ngram_embedding.shard_";
		static constexpr const char kPleShardSuf[] = ".weight";
		const size_t sp_len = sizeof(kPleShardPfx) - 1u;
		const size_t ss_len = sizeof(kPleShardSuf) - 1u;
		if (starts_with(sub, kPleShardPfx) && ends_with(sub, kPleShardSuf) &&
		    sub.size() > sp_len + ss_len) {
			const std::string digits = sub.substr(sp_len, sub.size() - sp_len - ss_len);
			uint64_t sid = 0u;
			bool ok = !digits.empty() && !(digits.size() > 1u && digits[0] == '0');
			for (char c : digits) {
				if (c < '0' || c > '9') { ok = false; break; }
				sid = sid * 10u + static_cast<uint64_t>(c - '0');
				if (sid > 65535u) { ok = false; break; }
			}
			if (ok) {
				out_canon = "per_layer_token_embd.shard." + std::to_string(sid) + ".weight";
				return true;
			}
		}
	}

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

	/* Mixtral MoE router and MLX switch_mlp tensors */
	if (sub == "block_sparse_moe.gate.weight") {
		out_canon = pfx + "ffn_gate_inp.weight";
		return true;
	}
	if (sub == "block_sparse_moe.switch_mlp.gate_proj.weight") {
		out_canon = pfx + "ffn_gate_exps.weight";
		return true;
	}
	if (sub == "block_sparse_moe.switch_mlp.up_proj.weight") {
		out_canon = pfx + "ffn_up_exps.weight";
		return true;
	}
	if (sub == "block_sparse_moe.switch_mlp.down_proj.weight") {
		out_canon = pfx + "ffn_down_exps.weight";
		return true;
	}
	if (starts_with(sub, "block_sparse_moe.experts.")) {
		constexpr size_t kPfxLen = 25u; /* strlen("block_sparse_moe.experts.") */
		size_t edot = sub.find('.', kPfxLen);
		if (edot != std::string::npos) {
			uint64_t eidx_u64 = 0u;
			bool ok = (edot > kPfxLen);
			for (size_t i = kPfxLen; i < edot; i++) {
				char c = sub[i];
				if (c < '0' || c > '9') {
					ok = false;
					break;
				}
				eidx_u64 = eidx_u64 * 10u + static_cast<uint64_t>(c - '0');
				if (eidx_u64 >
				    static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
					ok = false;
					break;
				}
			}
			if (ok) {
				std::string proj = sub.substr(edot + 1u);
				std::string kind;
				if (proj == "w1.weight" || proj == "gate_proj.weight")
					kind = "gate";
				else if (proj == "w3.weight" || proj == "up_proj.weight")
					kind = "up";
				else if (proj == "w2.weight" || proj == "down_proj.weight")
					kind = "down";
				if (!kind.empty()) {
					out_canon = pfx + "ffn_" + kind + "_exps.weight";
					if (out_expert_idx)
						*out_expert_idx = static_cast<int32_t>(eidx_u64);
					if (out_expert_kind)
						*out_expert_kind = kind;
					if (out_expert_layer)
						*out_expert_layer = layer;
					return true;
				}
			}
		}
	}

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
				else if (proj == "down_proj.weight" || proj == "down" || proj == "down.weight") kind = "down";
				else if (proj == "gate_up" || proj == "gate_up.weight") kind = "gate_up";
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
	if (arch == ArchKind::Gemma3) {
		return canon == "output_norm.weight" ||
		       ends_with(canon, ".attn_norm.weight") ||
		       ends_with(canon, ".attn_post_norm.weight") ||
		       ends_with(canon, ".ffn_norm.weight") ||
		       ends_with(canon, ".ffn_post_norm.weight") ||
		       ends_with(canon, ".attn_q_norm.weight") ||
		       ends_with(canon, ".attn_k_norm.weight");
	}
	if (arch != ArchKind::Qwen35 && arch != ArchKind::Qwen35Moe && arch != ArchKind::Qwen4Exp)
		return false;
	if (canon == "output_norm.weight" ||
	    ends_with(canon, ".attn_norm.weight") ||
	    ends_with(canon, ".post_attention_norm.weight") ||
	    ends_with(canon, ".attn_q_norm.weight") ||
	    ends_with(canon, ".attn_k_norm.weight") ||
	    ends_with(canon, ".nextn.enorm.weight") ||
	    ends_with(canon, ".nextn.hnorm.weight") ||
	    ends_with(canon, ".nextn.shared_head_norm.weight"))
		return true;
	if (arch == ArchKind::Qwen4Exp) {
		return canon == "output_hc_norm.weight" ||
		       ends_with(canon, ".hc_attn_norm.weight") ||
		       ends_with(canon, ".hc_ffn_norm.weight") ||
		       ends_with(canon, ".nextn.hc_head_norm.weight") ||
		       ends_with(canon, ".ple_norm_key.weight") ||
		       ends_with(canon, ".ple_norm_query.weight") ||
		       ends_with(canon, ".ple_norm_conv.weight") ||
		       ends_with(canon, ".indexer.q_norm.weight") ||
		       ends_with(canon, ".indexer.k_norm.weight");
	}
	return false;
}

int hf_parse_model_config_json(const JsonValue &config_json,
			       ModelConfig &out_cfg,
			       std::string *err)
{
	out_cfg = ModelConfig{};
	const JsonValue *tc = pick_text_config(config_json);
	const JsonValue *rt = &config_json;

	std::string mtype;
	if (const JsonValue *mt = tc->find("model_type"); mt && mt->is_string())
		mtype = mt->as_string();
	else if (const JsonValue *mt2 = rt->find("model_type"); mt2 && mt2->is_string())
		mtype = mt2->as_string();

	if (encoder_hf_model_type_supported(mtype)) {
		const int erc = encoder_parse_hf_config(config_json, tc, out_cfg, err);
		if (erc != 0)
			return erc;
		constexpr uint32_t kMaxEncoderLayers = 4096u;
		if (out_cfg.n_layers == 0u || out_cfg.n_layers > kMaxEncoderLayers) {
			set_err(err, "invalid or excessive num_hidden_layers in encoder config.json");
			return -EINVAL;
		}
		if (out_cfg.vocab_size == 0u || out_cfg.d_model == 0u ||
		    out_cfg.n_heads == 0u || out_cfg.head_dim == 0u || out_cfg.d_ff == 0u ||
		    out_cfg.max_seq_len == 0u) {
			set_err(err, "incomplete encoder dimensions in config.json");
			return -EINVAL;
		}
		out_cfg.layer_kinds.assign(out_cfg.n_layers, LayerKind::FullAttention);
		out_cfg.rotary_dim = out_cfg.encoder.use_rope ? out_cfg.head_dim : 0u;
		return 0;
	}

	out_cfg.arch_name = mtype;
	if (mtype == "qwen3_5_moe" || mtype == "qwen3_5_moe_text")
		out_cfg.arch = ArchKind::Qwen35Moe;
	else if (mtype == "qwen3_5" || mtype == "qwen3_5_text")
		out_cfg.arch = ArchKind::Qwen35;
	else if (mtype == "qwen4exp" || mtype == "qwen4_exp" ||
		 mtype == "qwen4_moe" || mtype == "qwen4_moe_text" ||
		 mtype == "qwen3_8_next" || mtype == "qwen3_8_flash")
		out_cfg.arch = ArchKind::Qwen4Exp;
	else if (mtype == "qwen3" || mtype == "qwen3_moe")
		out_cfg.arch = ArchKind::Qwen3;
	else if (mtype == "qwen2")
		out_cfg.arch = ArchKind::Qwen2;
	else if (mtype == "llama")
		out_cfg.arch = ArchKind::Llama;
	else if (mtype == "mistral" || mtype == "mistral3" || mtype == "ministral" ||
	         mtype == "ministral3" || mtype == "mixtral")
		out_cfg.arch = ArchKind::Mistral;
	else if (glm5_hf_model_type_supported(mtype))
		out_cfg.arch = ArchKind::Glm5Next;
	else if (mla_hf_model_type_supported(mtype, tc, rt))
		out_cfg.arch = ArchKind::DeepSeekMla;
	else {
		set_err(err, "unsupported model_type: '" + mtype + "'");
		return -ENOTSUP;
	}

	get_u32_any(tc, rt, "vocab_size", out_cfg.vocab_size);
	get_u32_any(tc, rt, "num_hidden_layers", out_cfg.n_layers);
	constexpr uint32_t kMaxModelLayers = 4096u;
	if (out_cfg.n_layers > kMaxModelLayers) {
		set_err(err, "num_hidden_layers exceeds maximum supported layer count (4096)");
		return -EINVAL;
	}
	get_u32_any(tc, rt, "hidden_size", out_cfg.d_model);
	get_u32_any(tc, rt, "intermediate_size", out_cfg.d_ff);
	get_u32_any(tc, rt, "num_attention_heads", out_cfg.n_heads);
	get_u32_any(tc, rt, "num_key_value_heads", out_cfg.n_kv_heads);
	if (out_cfg.n_kv_heads == 0u)
		out_cfg.n_kv_heads = out_cfg.n_heads;
	get_u32_any(tc, rt, "head_dim", out_cfg.head_dim);
	if (out_cfg.head_dim == 0u && out_cfg.n_heads > 0u)
		out_cfg.head_dim = out_cfg.d_model / out_cfg.n_heads;
	get_u32_any(tc, rt, "max_position_embeddings", out_cfg.max_seq_len);
	get_f32_any(tc, rt, "rms_norm_eps", out_cfg.rms_eps);
	get_f32_any(tc, rt, "rope_theta", out_cfg.rope_theta);
	get_bool_any(tc, rt, "tie_word_embeddings", out_cfg.tied_embeddings);
	get_bool_any(tc, rt, "attention_bias", out_cfg.has_qkv_bias);
	get_u32_any(tc, rt, "mtp_num_hidden_layers", out_cfg.n_mtp_layers);

	float partial_rotary = 1.0f;
	get_f32_any(tc, rt, "partial_rotary_factor", partial_rotary);
	if (const JsonValue *rp = tc->find("rope_parameters"); rp && rp->is_object()) {
		if (const JsonValue *th = rp->find("rope_theta"); th && th->is_number())
			out_cfg.rope_theta = static_cast<float>(th->as_double(out_cfg.rope_theta));
		if (const JsonValue *prf = rp->find("partial_rotary_factor"); prf && prf->is_number())
			partial_rotary = static_cast<float>(prf->as_double(partial_rotary));
	}
	if (!std::isfinite(partial_rotary) || partial_rotary <= 0.0f || partial_rotary > 1.0f)
		partial_rotary = 1.0f;
	out_cfg.rotary_dim = static_cast<uint32_t>(std::lround(out_cfg.head_dim * partial_rotary));
	if (out_cfg.rotary_dim == 0u || out_cfg.rotary_dim > out_cfg.head_dim)
		out_cfg.rotary_dim = out_cfg.head_dim;

	out_cfg.rope_neox = (out_cfg.arch != ArchKind::Llama);

	if (!get_u32_any(tc, rt, "num_experts", out_cfg.n_experts))
		get_u32_any(tc, rt, "num_local_experts", out_cfg.n_experts);
	get_u32_any(tc, rt, "num_experts_per_tok", out_cfg.n_experts_used);
	get_u32_any(tc, rt, "moe_intermediate_size", out_cfg.d_ff_expert);
	if (out_cfg.n_experts > 0u && out_cfg.d_ff_expert == 0u)
		out_cfg.d_ff_expert = out_cfg.d_ff;
	get_u32_any(tc, rt, "shared_expert_intermediate_size", out_cfg.d_ff_shared);
	if (out_cfg.n_experts > 0u && out_cfg.arch == ArchKind::Qwen35)
		out_cfg.arch = ArchKind::Qwen35Moe;
	if (out_cfg.d_ff_shared > 0u)
		out_cfg.has_shared_expert = true;
	out_cfg.expert_weights_norm = true;
	get_bool_any(tc, rt, "norm_topk_prob", out_cfg.expert_weights_norm);
	if (out_cfg.arch == ArchKind::Qwen35 || out_cfg.arch == ArchKind::Qwen35Moe ||
	    out_cfg.arch == ArchKind::Qwen4Exp) {
		out_cfg.has_attn_output_gate = true;
		get_bool_any(tc, rt, "attn_output_gate", out_cfg.has_attn_output_gate);
		out_cfg.full_attention_interval = 4u;
		get_u32_any(tc, rt, "full_attention_interval", out_cfg.full_attention_interval);
		get_u32_any(tc, rt, "linear_conv_kernel_dim", out_cfg.ssm_conv_kernel);
		get_u32_any(tc, rt, "linear_num_key_heads", out_cfg.ssm_key_heads);
		get_u32_any(tc, rt, "linear_num_value_heads", out_cfg.ssm_val_heads);
		get_u32_any(tc, rt, "linear_key_head_dim", out_cfg.ssm_key_dim);
		get_u32_any(tc, rt, "linear_value_head_dim", out_cfg.ssm_val_dim);
		const uint64_t inner64 = static_cast<uint64_t>(out_cfg.ssm_val_heads) *
					 static_cast<uint64_t>(out_cfg.ssm_val_dim);
		const uint64_t key_half = static_cast<uint64_t>(out_cfg.ssm_key_heads) *
					  static_cast<uint64_t>(out_cfg.ssm_key_dim);
		if (inner64 > std::numeric_limits<uint32_t>::max() ||
		    key_half > std::numeric_limits<uint32_t>::max() / 2u ||
		    2ULL * key_half > std::numeric_limits<uint32_t>::max() - inner64) {
			set_err(err, "linear attention ssm dimensions overflow uint32_t");
			return -EINVAL;
		}
		const uint64_t qkv64 = 2ULL * key_half + inner64;
		out_cfg.ssm_inner_dim = static_cast<uint32_t>(inner64);
		out_cfg.ssm_qkv_dim   = static_cast<uint32_t>(qkv64);
		out_cfg.ssm_gate_sigmoid = (out_cfg.arch == ArchKind::Qwen4Exp);
		out_cfg.ssm_v_head_interleaved = true;

		out_cfg.layer_kinds.resize(out_cfg.n_layers, LayerKind::FullAttention);
		if (const JsonValue *lt = tc->find("layer_types");
		    lt && lt->is_array() && lt->as_array().size() == out_cfg.n_layers) {
			for (uint32_t l = 0; l < out_cfg.n_layers; l++) {
				const auto &el = lt->as_array()[l];
				if (el.is_string() && el.as_string() == "linear_attention")
					out_cfg.layer_kinds[l] = LayerKind::LinearAttention;
				else
					out_cfg.layer_kinds[l] = LayerKind::FullAttention;
			}
		} else {
			for (uint32_t l = 0; l < out_cfg.n_layers; l++) {
				bool full = (out_cfg.full_attention_interval <= 1u) ||
					    (((l + 1u) % out_cfg.full_attention_interval) == 0u);
				out_cfg.layer_kinds[l] = full ? LayerKind::FullAttention
							      : LayerKind::LinearAttention;
			}
		}
	} else {
		out_cfg.layer_kinds.assign(out_cfg.n_layers, LayerKind::FullAttention);
	}

	if (!get_u32_any(tc, rt, "hc_mult", out_cfg.hc_mult))
		get_u32_any(tc, rt, "hc_count", out_cfg.hc_mult);
	if (!get_u32_any(tc, rt, "hc_low_rank", out_cfg.hc_low_rank))
		get_u32_any(tc, rt, "hc_lowrank", out_cfg.hc_low_rank);

	get_u32_any(tc, rt, "indexer_n_heads", out_cfg.indexer_n_heads);
	get_u32_any(tc, rt, "indexer_head_dim", out_cfg.indexer_head_dim);
	if (!get_u32_any(tc, rt, "indexer_top_k", out_cfg.indexer_top_k))
		get_u32_any(tc, rt, "indexer_budget", out_cfg.indexer_top_k);
	uint32_t idx_cr = 0u;
	if (get_u32_any(tc, rt, "indexer_compress_ratio", idx_cr) && idx_cr > 0u) {
		out_cfg.indexer_kpool = idx_cr;
		out_cfg.compress_ratios.assign(out_cfg.n_layers, 0u);
		for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
			if (out_cfg.layer_kind(l) == LayerKind::FullAttention)
				out_cfg.compress_ratios[l] = idx_cr;
		}
	}

	/* Per-Layer N-Gram Hash Embeddings (Qwen4 HF config: ple_layer_ids is 1-based) */
	if (out_cfg.arch == ArchKind::Qwen4Exp) {
		auto find_arr_any = [&](const char *k) -> const JsonValue * {
			if (const JsonValue *v = tc->find(k); v && v->is_array())
				return v;
			if (const JsonValue *v = rt->find(k); v && v->is_array())
				return v;
			return nullptr;
		};
		if (const JsonValue *pl = find_arr_any("ple_layer_ids")) {
			if (pl->as_array().size() > out_cfg.n_layers) {
				set_err(err, "ple_layer_ids exceeds num_hidden_layers");
				return -EINVAL;
			}
			std::vector<bool> seen(out_cfg.n_layers, false);
			for (const JsonValue &el : pl->as_array()) {
				if (!el.is_int()) {
					set_err(err, "invalid non-integer entry in ple_layer_ids");
					return -EINVAL;
				}
				const int64_t id = el.as_int(0);
				if (id < 1 || static_cast<uint64_t>(id - 1) >= out_cfg.n_layers) {
					set_err(err, "out-of-range 1-based entry in ple_layer_ids");
					return -EINVAL;
				}
				const uint32_t idx = static_cast<uint32_t>(id - 1);
				if (seen[idx]) {
					set_err(err, "duplicate layer index in ple_layer_ids");
					return -EINVAL;
				}
				seen[idx] = true;
				out_cfg.ple_layers.push_back(idx);
			}
		} else if (const JsonValue *pl0 = find_arr_any("ple_layers")) {
			if (pl0->as_array().size() > out_cfg.n_layers) {
				set_err(err, "ple_layers exceeds num_hidden_layers");
				return -EINVAL;
			}
			std::vector<bool> seen(out_cfg.n_layers, false);
			for (const JsonValue &el : pl0->as_array()) {
				if (!el.is_int()) {
					set_err(err, "invalid non-integer entry in ple_layers");
					return -EINVAL;
				}
				const int64_t id = el.as_int(-1);
				if (id < 0 || static_cast<uint64_t>(id) >= out_cfg.n_layers) {
					set_err(err, "out-of-range 0-based entry in ple_layers");
					return -EINVAL;
				}
				const uint32_t idx = static_cast<uint32_t>(id);
				if (seen[idx]) {
					set_err(err, "duplicate layer index in ple_layers");
					return -EINVAL;
				}
				seen[idx] = true;
				out_cfg.ple_layers.push_back(idx);
			}
		}
		if (!out_cfg.ple_layers.empty()) {
			constexpr uint32_t kMaxPleNgram = 64u;
			constexpr uint32_t kMaxPleHeadsPerNgram = 256u;
			constexpr uint32_t kMaxPleConvKernel = 64u;
			get_u32_any(tc, rt, "ngram_size", out_cfg.ple_ngram_size);
			get_u32_any(tc, rt, "heads_per_ngram", out_cfg.ple_heads_per_ngram);
			if (out_cfg.ple_ngram_size > kMaxPleNgram ||
			    out_cfg.ple_heads_per_ngram > kMaxPleHeadsPerNgram) {
				set_err(err, "excessive PLE ngram_size/heads_per_ngram");
				return -EINVAL;
			}
			if (out_cfg.ple_ngram_size > 1u && out_cfg.ple_heads_per_ngram > 0u) {
				uint32_t nh = 0u;
				if (__builtin_mul_overflow(out_cfg.ple_ngram_size - 1u,
							   out_cfg.ple_heads_per_ngram, &nh)) {
					set_err(err, "PLE head count overflow");
					return -EINVAL;
				}
				out_cfg.ple_n_heads = nh;
			}
			uint32_t ple_embed_dim = 0u;
			const bool has_ple_hdim = get_u32_any(tc, rt, "ple_head_dim", out_cfg.ple_head_dim);
			const bool has_ple_edim = (tc->find("ple_embed_dim") != nullptr ||
						   rt->find("ple_embed_dim") != nullptr);
			if (!has_ple_hdim && has_ple_edim) {
				if (!get_u32_any(tc, rt, "ple_embed_dim", ple_embed_dim) ||
				    ple_embed_dim == 0u || out_cfg.ple_n_heads == 0u ||
				    (ple_embed_dim % out_cfg.ple_n_heads) != 0u) {
					set_err(err, "invalid or non-divisible ple_embed_dim");
					return -EINVAL;
				}
				out_cfg.ple_head_dim = ple_embed_dim / out_cfg.ple_n_heads;
			}
			if (!get_u32_any(tc, rt, "ple_conv_kernel_size", out_cfg.ple_conv_kernel))
				get_u32_any(tc, rt, "ple_conv_kernel", out_cfg.ple_conv_kernel);
			if (out_cfg.ple_conv_kernel > kMaxPleConvKernel) {
				set_err(err, "excessive PLE conv_kernel");
				return -EINVAL;
			}
			auto parse_first_tok_id = [&](const JsonValue *obj, const char *key, int32_t &out_id) -> bool {
				const JsonValue *v = obj->find(key);
				if (!v)
					return false;
				if (v->is_int()) {
					const int64_t iv = v->as_int(-1);
					if (iv >= 0 && iv <= std::numeric_limits<int32_t>::max()) {
						out_id = static_cast<int32_t>(iv);
						return true;
					}
				} else if (v->is_array()) {
					for (const JsonValue &el : v->as_array()) {
						if (el.is_int()) {
							const int64_t iv = el.as_int(-1);
							if (iv >= 0 && iv <= std::numeric_limits<int32_t>::max()) {
								out_id = static_cast<int32_t>(iv);
								return true;
							}
						}
					}
				}
				return false;
			};
			if (!parse_first_tok_id(tc, "eos_token_id", out_cfg.ple_eos_token_id))
				parse_first_tok_id(rt, "eos_token_id", out_cfg.ple_eos_token_id);
			if (!parse_first_tok_id(tc, "image_token_id", out_cfg.ple_image_token_id))
				parse_first_tok_id(rt, "image_token_id", out_cfg.ple_image_token_id);
		}
	}

	if (out_cfg.arch == ArchKind::DeepSeekMla) {
		const int mrc = mla_apply_hf_config(tc, rt, out_cfg, err);
		if (mrc != 0)
			return mrc;
	} else if (out_cfg.arch == ArchKind::Glm5Next) {
		const int grc = glm5_apply_hf_config(tc, rt, out_cfg, err);
		if (grc != 0)
			return grc;
	} else {
		/* Generalized per-layer SWA & RoPE scaling (non-MLA, non-Glm5) */
		auto find_val_any = [&](const char *k) -> const JsonValue * {
			if (const JsonValue *v = tc->find(k); v && !v->is_null())
				return v;
			if (rt != tc) {
				if (const JsonValue *v = rt->find(k); v && !v->is_null())
					return v;
			}
			return nullptr;
		};

		get_u32_any(tc, rt, "sliding_window", out_cfg.sliding_window);
		get_f32_any(tc, rt, "rope_local_base_freq", out_cfg.rope_theta_local);
		if (out_cfg.rope_theta_local < 0.0f || !std::isfinite(out_cfg.rope_theta_local)) {
			set_err(err, "invalid rope_local_base_freq in config.json");
			return -EINVAL;
		}

		bool use_swa_present = false;
		bool use_swa_val = true;
		if (const JsonValue *usw = find_val_any("use_sliding_window");
		    usw && usw->is_bool()) {
			use_swa_present = true;
			use_swa_val = usw->as_bool(true);
		}

		if (const JsonValue *lt = find_val_any("layer_types")) {
			if (!lt->is_array() || lt->as_array().size() != out_cfg.n_layers) {
				set_err(err,
				        "layer_types array length must match num_hidden_layers");
				return -EINVAL;
			}
			bool has_swa_entry = false;
			for (const JsonValue &el : lt->as_array()) {
				if (el.is_string() && el.as_string() == "sliding_attention") {
					has_swa_entry = true;
					break;
				}
			}
			if (has_swa_entry) {
				out_cfg.layer_sliding_windows.assign(out_cfg.n_layers, 0u);
				for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
					const JsonValue &el = lt->as_array()[l];
					if (el.is_string() && el.as_string() == "sliding_attention")
						out_cfg.layer_sliding_windows[l] =
							out_cfg.sliding_window;
				}
			} else {
				/* Explicit layer_types with no sliding_attention entries disables scalar sliding_window. */
				out_cfg.sliding_window = 0u;
			}
		} else if (use_swa_present && !use_swa_val) {
			/* Qwen2 / DeepSeek-R1-Distill checkpoints carry a non-zero sliding_window with use_sliding_window=false. */
			out_cfg.sliding_window = 0u;
		} else if (out_cfg.sliding_window > 0u) {
			if (const JsonValue *pat = find_val_any("sliding_window_pattern")) {
				if (pat->is_array()) {
					if (pat->as_array().size() != out_cfg.n_layers) {
						set_err(err, "sliding_window_pattern array length "
						             "must match num_hidden_layers");
						return -EINVAL;
					}
					out_cfg.layer_sliding_windows.assign(out_cfg.n_layers, 0u);
					for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
						const JsonValue &el = pat->as_array()[l];
						const bool swa = el.is_bool() ? el.as_bool(false)
						                              : (el.is_number() &&
						                                 el.as_int(0) != 0);
						out_cfg.layer_sliding_windows[l] =
							swa ? out_cfg.sliding_window : 0u;
					}
				} else if (pat->is_number()) {
					const int64_t period = pat->as_int(0);
					if (period > 0) {
						out_cfg.layer_sliding_windows.assign(
							out_cfg.n_layers, 0u);
						for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
							const bool is_full =
								(((l + 1u) %
							          static_cast<uint32_t>(period)) ==
							         0u);
							out_cfg.layer_sliding_windows[l] =
								is_full ? 0u
									: out_cfg.sliding_window;
						}
					}
				}
			} else if (use_swa_present && use_swa_val) {
				uint32_t max_win_layers = 0u;
				if (get_u32_any(tc, rt, "max_window_layers", max_win_layers)) {
					if (max_win_layers >= out_cfg.n_layers) {
						out_cfg.sliding_window = 0u;
					} else if (max_win_layers > 0u) {
						out_cfg.layer_sliding_windows.assign(
							out_cfg.n_layers, 0u);
						for (uint32_t l = max_win_layers;
						     l < out_cfg.n_layers; l++)
							out_cfg.layer_sliding_windows[l] =
								out_cfg.sliding_window;
					}
				}
			}
		}

		float llama4_beta = 0.0f;
		get_f32_any(tc, rt, "llama_4_scaling_beta", llama4_beta);
		if (llama4_beta != 0.0f || !std::isfinite(llama4_beta)) {
			set_err(err, "position-dependent attention temperature scaling "
			             "(llama_4_scaling_beta) is not yet supported");
			return -ENOTSUP;
		}
		const JsonValue *rs = find_val_any("rope_scaling");
		if (!rs || !rs->is_object())
			rs = find_val_any("rope_parameters");
		if (rs && rs->is_object()) {
			float rs_beta = 0.0f;
			get_f32_any(rs, nullptr, "llama_4_scaling_beta", rs_beta);
			if (rs_beta != 0.0f || !std::isfinite(rs_beta)) {
				set_err(err, "position-dependent attention temperature scaling "
				             "(llama_4_scaling_beta) is not yet supported");
				return -ENOTSUP;
			}

			std::string rtype;
			if (const JsonValue *rtv = rs->find("rope_type"); rtv && rtv->is_string())
				rtype = rtv->as_string();
			else if (const JsonValue *tv = rs->find("type"); tv && tv->is_string())
				rtype = tv->as_string();

			if (!rtype.empty() && rtype != "default" && rtype != "none") {
				if (rtype == "linear") {
					out_cfg.rope_scaling.type = RopeScalingType::Linear;
				} else if (rtype == "llama3") {
					out_cfg.rope_scaling.type = RopeScalingType::Llama3;
				} else if (rtype == "yarn") {
					out_cfg.rope_scaling.type = RopeScalingType::Yarn;
				} else {
					set_err(err,
					        "unsupported rope_scaling type '" + rtype + "'");
					return -ENOTSUP;
				}
				get_f32_any(rs, nullptr, "factor", out_cfg.rope_scaling.factor);
				get_u32_any(rs, nullptr, "original_max_position_embeddings",
				            out_cfg.rope_scaling.orig_ctx);
				get_f32_any(rs, nullptr, "low_freq_factor",
				            out_cfg.rope_scaling.low_freq_factor);
				get_f32_any(rs, nullptr, "high_freq_factor",
				            out_cfg.rope_scaling.high_freq_factor);
				get_f32_any(rs, nullptr, "beta_fast",
				            out_cfg.rope_scaling.beta_fast);
				get_f32_any(rs, nullptr, "beta_slow",
				            out_cfg.rope_scaling.beta_slow);
				out_cfg.rope_scaling.mscale = 0.0f;
				get_f32_any(rs, nullptr, "mscale", out_cfg.rope_scaling.mscale);
				get_f32_any(rs, nullptr, "mscale_all_dim",
				            out_cfg.rope_scaling.mscale_all_dim);
				get_f32_any(rs, nullptr, "attention_factor",
				            out_cfg.rope_scaling.attention_factor);
				if (out_cfg.rotary_dim >= 2u) {
					std::vector<float> tmp_inv;
					float tmp_ms = 1.0f;
					if (compute_rope_inv_freq(
						    out_cfg.rotary_dim, out_cfg.rope_theta,
						    out_cfg.rope_scaling, tmp_inv, tmp_ms) != 0) {
						set_err(err, "invalid rope_scaling parameters in "
						             "config.json");
						return -EINVAL;
					}
				}
			}
		}
	}

	if (out_cfg.vocab_size == 0u || out_cfg.n_layers == 0u || out_cfg.d_model == 0u ||
	    out_cfg.n_heads == 0u || out_cfg.head_dim == 0u) {
		set_err(err, "incomplete model dimensions in config.json");
		return -EINVAL;
	}
	if (out_cfg.arch == ArchKind::Qwen3) {
		const int qrc = encoder_parse_hf_config(config_json, tc, out_cfg, err);
		if (qrc != 0)
			return qrc;
	}
	return 0;
}

int hf_load_tokenizer_from_dir(const std::string &dir_path,
			       Tokenizer &tok,
			       std::string *err)
{
	if (dir_path.empty()) {
		set_err(err, "missing model directory for tokenizer loading");
		return -EINVAL;
	}
	return tok.load_from_hf_json(dir_path, err);
}

void hf_reconcile_model_config(
	const std::function<const TensorView *(const std::string &)> &find_tensor,
	ModelConfig &cfg)
{
	if (!find_tensor)
		return;
	const bool has_output_weight = (find_tensor("output.weight") != nullptr);
	const TensorView *cls_out = find_tensor("cls.output.weight");
	const uint32_t cls_num_labels =
		(cls_out && cls_out->ndims >= 2u && cls_out->dims[1] <= std::numeric_limits<uint32_t>::max())
			? static_cast<uint32_t>(cls_out->dims[1])
			: 0u;
	encoder_reconcile_post_load(cfg,
				    has_output_weight,
				    find_tensor("cls.pooler.weight") != nullptr,
				    find_tensor("cls.norm.weight") != nullptr,
				    cls_out != nullptr,
				    cls_num_labels,
				    find_tensor("position_embd.weight") != nullptr,
				    find_tensor("token_type_embd.weight") != nullptr,
				    find_tensor("token_embd_norm.weight") != nullptr);
	if (!has_output_weight && !cfg.is_encoder_only())
		cfg.tied_embeddings = true;
	for (uint32_t l = 0u; l < cfg.n_layers; l++) {
		if (cfg.layer_kind(l) == LayerKind::FullAttention) {
			if (find_tensor("blk." + std::to_string(l) + ".attn_q_norm.weight") != nullptr)
				cfg.has_qk_norm = true;
			if (const TensorView *qv = find_tensor("blk." + std::to_string(l) + ".attn_q.weight")) {
				const uint64_t q_out  = qv->dims[1];
				const uint64_t base_q = static_cast<uint64_t>(cfg.n_heads) * cfg.head_dim;
				if (q_out == base_q * 2u)
					cfg.has_attn_output_gate = true;
				else if (q_out == base_q)
					cfg.has_attn_output_gate = false;
			}
			break;
		}
	}
	if (cfg.n_mtp_layers > 0u) {
		const std::string mtp_pfx = "blk." + std::to_string(cfg.n_layers) + ".";
		if (find_tensor(mtp_pfx + "nextn.eh_proj.weight") == nullptr)
			cfg.n_mtp_layers = 0u;
	}

	std::vector<uint32_t> found_ple;
	for (uint32_t l = 0u; l < cfg.n_layers; l++) {
		if (find_tensor("blk." + std::to_string(l) + ".ple_key.weight") != nullptr)
			found_ple.push_back(l);
	}
	if (!found_ple.empty())
		cfg.ple_layers = std::move(found_ple);
	if (cfg.ple_head_dim == 0u) {
		const TensorView *pt = find_tensor("per_layer_token_embd.weight");
		if (!pt)
			pt = find_tensor("per_layer_token_embd.shard.0.weight");
		if (pt && pt->ndims >= 2u && pt->dims[0] <= std::numeric_limits<uint32_t>::max())
			cfg.ple_head_dim = static_cast<uint32_t>(pt->dims[0]);
	}
	/* encoder_reconcile_post_load already ran before tied_embeddings reconciliation above. */
}

} /* namespace cinder */
