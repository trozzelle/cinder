/*
 * Cinder: engine/encoder_model.cpp
 *
 * Backend-agnostic contracts, HF/SentenceTransformers config helpers,
 * exact FP32 pooling/Dense/classifier head math, and tokenizer framing
 * for dedicated embedding models, bidirectional encoders, and rerankers.
 */

#include "encoder_model.h"

#include "hf_config.h"
#include "json.h"
#include "model_store.h"
#include "quant_format.h"
#include "tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <limits>
#include <sys/stat.h>

namespace cinder
{
namespace
{

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

std::string to_lower_ascii(std::string s)
{
	for (char &c : s) {
		if (c >= 'A' && c <= 'Z')
			c = static_cast<char>(c - 'A' + 'a');
	}
	return s;
}

bool contains_ci(const std::string &haystack, const char *needle)
{
	return to_lower_ascii(haystack).find(to_lower_ascii(needle)) != std::string::npos;
}

bool get_u32_any(const JsonValue *a, const JsonValue *b, const char *key, uint32_t &out)
{
	for (const JsonValue *obj : {a, b}) {
		if (!obj || !obj->is_object())
			continue;
		if (const JsonValue *v = obj->find(key); v && v->is_number()) {
			int64_t x = v->as_int(-1);
			if (x >= 0 &&
			    x <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
				out = static_cast<uint32_t>(x);
				return true;
			}
		}
	}
	return false;
}

bool get_f32_any(const JsonValue *a, const JsonValue *b, const char *key, float &out)
{
	for (const JsonValue *obj : {a, b}) {
		if (!obj || !obj->is_object())
			continue;
		if (const JsonValue *v = obj->find(key); v && v->is_number()) {
			out = static_cast<float>(v->as_double(0.0));
			return true;
		}
	}
	return false;
}

bool get_bool_any(const JsonValue *a, const JsonValue *b, const char *key, bool &out)
{
	for (const JsonValue *obj : {a, b}) {
		if (!obj || !obj->is_object())
			continue;
		if (const JsonValue *v = obj->find(key); v && v->is_bool()) {
			out = v->as_bool(false);
			return true;
		}
	}
	return false;
}

bool get_str_any(const JsonValue *a, const JsonValue *b, const char *key, std::string &out)
{
	for (const JsonValue *obj : {a, b}) {
		if (!obj || !obj->is_object())
			continue;
		if (const JsonValue *v = obj->find(key); v && v->is_string()) {
			out = v->as_string();
			return true;
		}
	}
	return false;
}

bool file_exists(const std::string &path)
{
	struct stat st = {};
	return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool has_architecture_suffix(const JsonValue &root, const char *suffix)
{
	const JsonValue *archs = root.find("architectures");
	if (!archs || !archs->is_array())
		return false;
	const std::string suf(suffix);
	for (const JsonValue &a : archs->as_array()) {
		if (!a.is_string())
			continue;
		const std::string &s = a.as_string();
		if (s.size() >= suf.size() &&
		    s.compare(s.size() - suf.size(), suf.size(), suf) == 0)
			return true;
	}
	return false;
}

bool has_architecture_exact(const JsonValue &root, const char *exact)
{
	const JsonValue *archs = root.find("architectures");
	if (!archs || !archs->is_array())
		return false;
	for (const JsonValue &a : archs->as_array()) {
		if (a.is_string() && a.as_string() == exact)
			return true;
	}
	return false;
}

int load_tensor_1d_f32(const ModelStore &store, const TensorView *tv, uint32_t expected_len,
                       std::vector<float> &out, std::string *err)
{
	out.clear();
	if (!tv)
		return 0;
	if (tv->dims[0] != expected_len) {
		set_err(err, "unexpected 1D tensor length on '" + tv->name + "'");
		return -EINVAL;
	}
	std::vector<std::vector<uint8_t>> scratch;
	WeightBundle wb;
	int rc = store.materialize_bundle(*tv, scratch, wb, err);
	if (rc != 0)
		return rc;
	out.resize(expected_len);
	dequant_weight_row(wb, 0u, expected_len, out.data());
	return 0;
}

int load_linear_f32(const ModelStore &store, const TensorView *w_tv, const TensorView *b_tv,
                    EncoderLinearF32 &out, std::string *err)
{
	out = EncoderLinearF32{};
	if (!w_tv)
		return 0;
	if (w_tv->ndims < 2u || w_tv->dims[0] == 0u || w_tv->dims[1] == 0u) {
		set_err(err, "invalid 2D weight shape on '" + w_tv->name + "'");
		return -EINVAL;
	}
	const uint64_t in_dim = w_tv->dims[0];
	const uint64_t out_dim = w_tv->dims[1];
	if (in_dim > 65536u || out_dim > 65536u) {
		set_err(err, "encoder head matrix too large on '" + w_tv->name + "'");
		return -EINVAL;
	}
	std::vector<std::vector<uint8_t>> scratch;
	WeightBundle wb;
	int rc = store.materialize_bundle(*w_tv, scratch, wb, err);
	if (rc != 0)
		return rc;
	out.in_dim = static_cast<uint32_t>(in_dim);
	out.out_dim = static_cast<uint32_t>(out_dim);
	out.weight.resize(static_cast<size_t>(in_dim) * static_cast<size_t>(out_dim));
	for (uint64_t r = 0u; r < out_dim; r++) {
		dequant_weight_row(wb, r, in_dim,
		                   out.weight.data() +
		                           static_cast<size_t>(r) * static_cast<size_t>(in_dim));
	}
	if (b_tv) {
		rc = load_tensor_1d_f32(store, b_tv, out.out_dim, out.bias, err);
		if (rc != 0)
			return rc;
	}
	return 0;
}

void matvec_f32(const EncoderLinearF32 &lin, const float *in, std::vector<float> &out)
{
	out.resize(lin.out_dim);
	for (uint32_t r = 0u; r < lin.out_dim; r++) {
		const float *row = lin.weight.data() + static_cast<size_t>(r) * lin.in_dim;
		double acc = lin.bias.empty() ? 0.0 : static_cast<double>(lin.bias[r]);
		for (uint32_t c = 0u; c < lin.in_dim; c++)
			acc += static_cast<double>(row[c]) * static_cast<double>(in[c]);
		out[r] = static_cast<float>(acc);
	}
}

void layernorm_1d_f32(const std::vector<float> &in, const std::vector<float> &w,
                      const std::vector<float> &b, float eps, std::vector<float> &out)
{
	const size_t n = in.size();
	out.resize(n);
	if (n == 0u)
		return;
	double mean = 0.0;
	for (float x : in)
		mean += static_cast<double>(x);
	mean /= static_cast<double>(n);
	double var = 0.0;
	for (float x : in) {
		const double d = static_cast<double>(x) - mean;
		var += d * d;
	}
	var /= static_cast<double>(n);
	const double inv = 1.0 / std::sqrt(var + static_cast<double>(eps));
	for (size_t i = 0u; i < n; i++) {
		double y = (static_cast<double>(in[i]) - mean) * inv;
		if (i < w.size())
			y *= static_cast<double>(w[i]);
		if (i < b.size())
			y += static_cast<double>(b[i]);
		out[i] = static_cast<float>(y);
	}
}

StDenseActivation parse_st_dense_act(const std::string &name)
{
	const std::string low = to_lower_ascii(name);
	if (low.find("tanh") != std::string::npos)
		return StDenseActivation::Tanh;
	if (low.find("gelu") != std::string::npos)
		return StDenseActivation::Gelu;
	if (low.find("relu") != std::string::npos)
		return StDenseActivation::Relu;
	return StDenseActivation::Identity;
}

} /* namespace */

const char *model_task_name(ModelTask t)
{
	switch (t) {
	case ModelTask::Generation:
		return "generation";
	case ModelTask::Embedding:
		return "embedding";
	case ModelTask::CrossEncoderRerank:
		return "rerank";
	case ModelTask::CausalRerank:
		return "rerank";
	case ModelTask::SpeechToText:
		return "audio_transcription";
	case ModelTask::TextToSpeech:
		return "audio_speech";
	}
	return "generation";
}

const char *embed_pool_mode_name(EmbedPoolMode m)
{
	switch (m) {
	case EmbedPoolMode::Mean:
		return "mean";
	case EmbedPoolMode::LastToken:
		return "last";
	case EmbedPoolMode::Cls:
		return "cls";
	case EmbedPoolMode::Auto:
		return "auto";
	}
	return "mean";
}

bool encoder_hf_model_type_supported(const std::string &mtype)
{
	return mtype == "bert" || mtype == "xlm-roberta" || mtype == "roberta" ||
	       mtype == "camembert" || mtype == "modernbert" || mtype == "gemma3_text" ||
	       mtype == "gemma3";
}

int encoder_parse_hf_config(const JsonValue &root, const JsonValue *tc, ModelConfig &cfg,
                            std::string *err)
{
	const JsonValue *rt = &root;
	std::string mtype;
	if (!get_str_any(tc, rt, "model_type", mtype)) {
		set_err(err, "missing model_type in config.json");
		return -EINVAL;
	}

	const bool is_seq_cls = has_architecture_suffix(root, "ForSequenceClassification");
	EncoderParams &enc = cfg.encoder;
	if (encoder_hf_model_type_supported(mtype)) {
		uint32_t u = 0u;
		if (cfg.vocab_size == 0u && get_u32_any(tc, rt, "vocab_size", u))
			cfg.vocab_size = u;
		if (cfg.d_model == 0u && get_u32_any(tc, rt, "hidden_size", u))
			cfg.d_model = u;
		if (cfg.n_layers == 0u && get_u32_any(tc, rt, "num_hidden_layers", u))
			cfg.n_layers = u;
		if (cfg.n_heads == 0u && get_u32_any(tc, rt, "num_attention_heads", u))
			cfg.n_heads = u;
		if (cfg.n_kv_heads == 0u) {
			if (get_u32_any(tc, rt, "num_key_value_heads", u) && u > 0u)
				cfg.n_kv_heads = u;
			else
				cfg.n_kv_heads = cfg.n_heads;
		}
		if (cfg.head_dim == 0u) {
			if (get_u32_any(tc, rt, "head_dim", u) && u > 0u)
				cfg.head_dim = u;
			else if (cfg.n_heads > 0u)
				cfg.head_dim = cfg.d_model / cfg.n_heads;
		}
		if (cfg.d_ff == 0u && get_u32_any(tc, rt, "intermediate_size", u))
			cfg.d_ff = u;
		if (get_u32_any(tc, rt, "max_position_embeddings", u) && u > 0u)
			cfg.max_seq_len = u;
	}

	if (mtype == "bert" || mtype == "xlm-roberta" || mtype == "roberta" ||
	    mtype == "camembert") {
		const bool is_roberta = (mtype != "bert");
		cfg.arch = ArchKind::Bert;
		cfg.arch_name = mtype;
		enc.bidirectional = true;
		enc.task = is_seq_cls ? ModelTask::CrossEncoderRerank : ModelTask::Embedding;
		enc.use_layer_norm = true;
		enc.norm_has_bias = true;
		enc.post_norm = true;
		enc.use_rope = false;
		enc.has_pos_embd = true;
		enc.has_embd_norm = true;
		enc.is_roberta_framing = is_roberta;
		enc.default_pool = EmbedPoolMode::Cls;
		enc.normalize_embeddings = true;
		cfg.has_qkv_bias = true;
		cfg.rope_neox = false;

		float ln_eps = 1e-12f;
		if (get_f32_any(tc, rt, "layer_norm_eps", ln_eps))
			cfg.rms_eps = ln_eps;
		else
			cfg.rms_eps = is_roberta ? 1e-5f : 1e-12f;

		std::string hidden_act;
		get_str_any(tc, rt, "hidden_act", hidden_act);
		enc.ffn_act = (hidden_act == "gelu_new" || hidden_act == "gelu_pytorch_tanh" ||
		               hidden_act == "gelu_fast")
		                      ? FfnActivation::GeluTanh
		                      : FfnActivation::GeluExact;

		uint32_t pad_id = is_roberta ? 1u : 0u;
		get_u32_any(tc, rt, "pad_token_id", pad_id);
		enc.pos_embd_offset = is_roberta ? (pad_id + 1u) : 0u;

		uint32_t max_pos = 512u;
		get_u32_any(tc, rt, "max_position_embeddings", max_pos);
		enc.max_pos_embeddings = max_pos;
		/* RoBERTa / XLM-RoBERTa reserve pos_embd_offset leading rows (e.g. 514 rows -> 512 tokens, 8194 -> 8192). */
		cfg.max_seq_len = (is_roberta && max_pos > enc.pos_embd_offset)
		                          ? (max_pos - enc.pos_embd_offset)
		                          : max_pos;

		uint32_t type_vocab = 0u;
		if (get_u32_any(tc, rt, "type_vocab_size", type_vocab)) {
			enc.type_vocab_size = type_vocab;
			enc.has_token_type_embd = (type_vocab > 0u);
		}

		uint32_t num_labels = 0u;
		if (get_u32_any(tc, rt, "num_labels", num_labels))
			enc.num_labels = num_labels;
		if (is_seq_cls) {
			if (enc.num_labels == 0u)
				enc.num_labels = 1u;
			enc.classifier_kind = is_roberta ? ClassifierHeadKind::Roberta
			                                 : ClassifierHeadKind::BertPooler;
		}
		return 0;
	}

	if (mtype == "modernbert") {
		cfg.arch = ArchKind::ModernBert;
		cfg.arch_name = mtype;
		enc.bidirectional = true;
		enc.task = is_seq_cls ? ModelTask::CrossEncoderRerank : ModelTask::Embedding;
		enc.use_layer_norm = true;
		enc.norm_has_bias = false;
		enc.post_norm = false;
		enc.skip_layer0_attn_norm = true;
		enc.ffn_act = FfnActivation::GeGluExact;
		std::string hact;
		if (get_str_any(tc, rt, "hidden_activation", hact) ||
		    get_str_any(tc, rt, "hidden_act", hact)) {
			if (hact == "silu" || hact == "swiglu")
				enc.ffn_act = FfnActivation::SwiGlu;
			else if (hact == "gelu_pytorch_tanh" || hact == "gelu_new" ||
			         hact == "gelu_fast")
				enc.ffn_act = FfnActivation::GeGluTanh;
			else if (hact != "gelu" && hact != "geglu" && !hact.empty()) {
				set_err(err,
				        "unsupported ModernBERT hidden_activation: '" + hact + "'");
				return -ENOTSUP;
			}
		}
		enc.use_rope = true;
		enc.has_pos_embd = false;
		enc.has_token_type_embd = false;
		enc.has_embd_norm = true;
		enc.swa_inclusive_half = true;
		enc.is_roberta_framing = false;
		enc.default_pool = EmbedPoolMode::Mean;
		enc.normalize_embeddings = true;
		cfg.rope_neox = true;

		float norm_eps = 1e-5f;
		if (get_f32_any(tc, rt, "norm_eps", norm_eps))
			cfg.rms_eps = norm_eps;
		else
			cfg.rms_eps = 1e-5f;
		bool norm_bias = false;
		if (get_bool_any(tc, rt, "norm_bias", norm_bias))
			enc.norm_has_bias = norm_bias;

		float global_theta = 160000.0f;
		float local_theta = 10000.0f;
		get_f32_any(tc, rt, "global_rope_theta", global_theta);
		get_f32_any(tc, rt, "local_rope_theta", local_theta);
		cfg.rope_theta = global_theta;
		cfg.rope_theta_local = local_theta;

		uint32_t local_attn = 128u;
		uint32_t global_every = 3u;
		get_u32_any(tc, rt, "local_attention", local_attn);
		get_u32_any(tc, rt, "global_attn_every_n_layers", global_every);
		if (global_every == 0u)
			global_every = 1u;
		cfg.sliding_window = local_attn;

		uint32_t n_layers = 0u;
		get_u32_any(tc, rt, "num_hidden_layers", n_layers);
		cfg.layer_sliding_windows.assign(n_layers, 0u);
		for (uint32_t l = 0u; l < n_layers; l++) {
			cfg.layer_sliding_windows[l] = ((l % global_every) == 0u) ? 0u : local_attn;
		}

		std::string cls_pool;
		if (get_str_any(tc, rt, "classifier_pooling", cls_pool)) {
			if (cls_pool == "cls")
				enc.default_pool = EmbedPoolMode::Cls;
			else if (cls_pool == "mean")
				enc.default_pool = EmbedPoolMode::Mean;
		}
		uint32_t num_labels = 0u;
		if (get_u32_any(tc, rt, "num_labels", num_labels))
			enc.num_labels = num_labels;
		if (is_seq_cls) {
			if (enc.num_labels == 0u)
				enc.num_labels = 1u;
			enc.classifier_kind = ClassifierHeadKind::ModernBert;
		}
		return 0;
	}

	if (mtype == "gemma3_text" || mtype == "gemma3") {
		bool use_bidir = false;
		get_bool_any(tc, rt, "use_bidirectional_attention", use_bidir);
		if (!use_bidir) {
			set_err(err, "causal Gemma 3 text generation is not supported in this "
			             "encoder path; "
			             "only bidirectional EmbeddingGemma checkpoints are enabled");
			return -ENOTSUP;
		}
		cfg.arch = ArchKind::Gemma3;
		cfg.arch_name = mtype;
		enc.bidirectional = true;
		enc.task = ModelTask::Embedding;
		enc.use_layer_norm = false;
		enc.norm_has_bias = false;
		enc.post_norm = false;
		enc.has_post_sublayer_norm = true;
		enc.ffn_act = FfnActivation::GeGluTanh;
		enc.use_rope = true;
		enc.has_pos_embd = false;
		enc.has_token_type_embd = false;
		enc.has_embd_norm = false;
		enc.swa_inclusive_half = true;
		enc.default_pool = EmbedPoolMode::Mean;
		enc.normalize_embeddings = true;
		cfg.rope_neox = true;
		cfg.has_qk_norm = true;

		uint32_t d_model = 0u;
		get_u32_any(tc, rt, "hidden_size", d_model);
		enc.embed_scale = (d_model > 0u) ? std::sqrt(static_cast<float>(d_model)) : 1.0f;

		float q_scalar = 0.0f;
		if (get_f32_any(tc, rt, "query_pre_attn_scalar", q_scalar) && q_scalar > 0.0f)
			enc.attn_scale_override = 1.0f / std::sqrt(q_scalar);

		float rope_local = 10000.0f;
		get_f32_any(tc, rt, "rope_local_base_freq", rope_local);
		cfg.rope_theta_local = rope_local;
		float rope_global = 1000000.0f;
		get_f32_any(tc, rt, "rope_theta", rope_global);
		cfg.rope_theta = rope_global;

		uint32_t sw = 512u;
		get_u32_any(tc, rt, "sliding_window", sw);
		cfg.sliding_window = sw;

		uint32_t n_layers = 0u;
		get_u32_any(tc, rt, "num_hidden_layers", n_layers);
		cfg.layer_sliding_windows.assign(n_layers, sw);
		const JsonValue *lt = tc ? tc->find("layer_types") : nullptr;
		if (!lt)
			lt = rt->find("layer_types");
		if (lt && lt->is_array() && lt->as_array().size() == n_layers) {
			for (uint32_t l = 0u; l < n_layers; l++) {
				const JsonValue &v = lt->as_array()[l];
				if (v.is_string() && v.as_string() == "full_attention")
					cfg.layer_sliding_windows[l] = 0u;
				else
					cfg.layer_sliding_windows[l] = sw;
			}
		} else {
			uint32_t pattern = 6u;
			get_u32_any(tc, rt, "sliding_window_pattern", pattern);
			if (pattern == 0u)
				pattern = 6u;
			for (uint32_t l = 0u; l < n_layers; l++) {
				cfg.layer_sliding_windows[l] =
					(((l + 1u) % pattern) == 0u) ? 0u : sw;
			}
		}
		return 0;
	}

	/* Qwen3 dedicated embedding / reranker enrichment (called after base Qwen3 parse). */
	if (cfg.arch == ArchKind::Qwen3) {
		const bool is_qwen3_bare = has_architecture_exact(root, "Qwen3Model") &&
		                           !has_architecture_exact(root, "Qwen3ForCausalLM");
		if (is_qwen3_bare) {
			enc.task = ModelTask::Embedding;
			enc.default_pool = EmbedPoolMode::LastToken;
			enc.append_eos_for_embed = true;
			enc.normalize_embeddings = true;
		}
		std::string name_or_path;
		if (get_str_any(rt, tc, "_name_or_path", name_or_path)) {
			if (contains_ci(name_or_path, "reranker"))
				enc.task = ModelTask::CausalRerank;
			else if (contains_ci(name_or_path, "embedding")) {
				enc.task = ModelTask::Embedding;
				enc.default_pool = EmbedPoolMode::LastToken;
				enc.append_eos_for_embed = true;
			}
		}
		return 0;
	}

	return 0;
}

void encoder_discover_st_modules(const std::string &dir_path, ModelConfig &cfg,
                                 std::vector<StDenseModuleFile> *out_dense_files)
{
	if (out_dense_files)
		out_dense_files->clear();
	if (dir_path.empty())
		return;

	/* Detect Qwen3-Reranker / Qwen3-Embedding from directory basename if config didn't tag it. */
	if (cfg.arch == ArchKind::Qwen3 && cfg.encoder.task == ModelTask::Generation) {
		std::string base = dir_path;
		while (base.size() > 1u && base.back() == '/')
			base.pop_back();
		const size_t slash = base.find_last_of('/');
		if (slash != std::string::npos)
			base = base.substr(slash + 1u);
		if (contains_ci(base, "reranker"))
			cfg.encoder.task = ModelTask::CausalRerank;
		else if (contains_ci(base, "embedding")) {
			cfg.encoder.task = ModelTask::Embedding;
			cfg.encoder.default_pool = EmbedPoolMode::LastToken;
			cfg.encoder.append_eos_for_embed = true;
		}
	}

	std::string raw;
	if (!hf_read_file_string(hf_join_path(dir_path, "modules.json"), raw))
		return;
	JsonValue mods;
	if (json_parse(raw, mods, nullptr) != 0 || !mods.is_array())
		return;

	/* Presence of SentenceTransformers modules.json marks a dedicated embedding checkpoint. */
	if (cfg.encoder.task == ModelTask::Generation) {
		cfg.encoder.task = ModelTask::Embedding;
		if (cfg.arch == ArchKind::Qwen3) {
			cfg.encoder.default_pool = EmbedPoolMode::LastToken;
			cfg.encoder.append_eos_for_embed = true;
		}
	}

	/* Explicit modules.json governs whether a trailing Normalize step is active. */
	cfg.encoder.normalize_embeddings = false;
	cfg.encoder.st_dense_layers.clear();
	uint32_t dense_idx = 0u;
	for (const JsonValue &entry : mods.as_array()) {
		if (!entry.is_object())
			continue;
		std::string mtype;
		std::string mpath;
		if (const JsonValue *t = entry.find("type"); t && t->is_string())
			mtype = t->as_string();
		if (const JsonValue *p = entry.find("path"); p && p->is_string())
			mpath = p->as_string();
		if (mtype.empty())
			continue;

		if (mtype.find("Pooling") != std::string::npos && !mpath.empty()) {
			std::string praw;
			if (hf_read_file_string(
				    hf_join_path(hf_join_path(dir_path, mpath), "config.json"),
				    praw)) {
				JsonValue pj;
				if (json_parse(praw, pj, nullptr) == 0 && pj.is_object()) {
					bool p_cls = false, p_mean = false, p_last = false;
					get_bool_any(&pj, nullptr, "pooling_mode_cls_token", p_cls);
					get_bool_any(&pj, nullptr, "pooling_mode_mean_tokens",
					             p_mean);
					get_bool_any(&pj, nullptr, "pooling_mode_lasttoken",
					             p_last);
					if (p_last)
						cfg.encoder.default_pool = EmbedPoolMode::LastToken;
					else if (p_cls && !p_mean)
						cfg.encoder.default_pool = EmbedPoolMode::Cls;
					else if (p_mean)
						cfg.encoder.default_pool = EmbedPoolMode::Mean;
				}
			}
		} else if (mtype.find("Normalize") != std::string::npos) {
			cfg.encoder.normalize_embeddings = true;
		} else if (mtype.find("Dense") != std::string::npos && !mpath.empty()) {
			const std::string sub_dir = hf_join_path(dir_path, mpath);
			std::string draw;
			if (!hf_read_file_string(hf_join_path(sub_dir, "config.json"), draw))
				continue;
			JsonValue dj;
			if (json_parse(draw, dj, nullptr) != 0 || !dj.is_object())
				continue;
			StDenseLayerSpec spec;
			get_u32_any(&dj, nullptr, "in_features", spec.in_features);
			get_u32_any(&dj, nullptr, "out_features", spec.out_features);
			spec.has_bias = true;
			get_bool_any(&dj, nullptr, "bias", spec.has_bias);
			std::string act_name;
			if (get_str_any(&dj, nullptr, "activation_function", act_name))
				spec.activation = parse_st_dense_act(act_name);
			if (spec.in_features == 0u || spec.out_features == 0u)
				continue;

			const std::string st_file = hf_join_path(sub_dir, "model.safetensors");
			if (!file_exists(st_file))
				continue;
			cfg.encoder.st_dense_layers.push_back(spec);
			if (out_dense_files) {
				StDenseModuleFile f;
				f.index = dense_idx;
				f.rel_path = hf_join_path(mpath, "model.safetensors");
				f.spec = spec;
				out_dense_files->push_back(std::move(f));
			}
			dense_idx++;
		}
	}
}

void encoder_reconcile_post_load(ModelConfig &cfg, bool has_output_weight, bool has_cls_pooler,
                                 bool has_cls_norm, bool has_cls_output, uint32_t cls_num_labels,
                                 bool has_pos_embd, bool has_token_type_embd, bool has_embd_norm)
{
	EncoderParams &enc = cfg.encoder;
	if (cfg.is_bidirectional()) {
		enc.has_pos_embd = has_pos_embd;
		enc.has_token_type_embd = has_token_type_embd;
		enc.has_embd_norm = has_embd_norm;
		if (has_cls_output) {
			enc.task = ModelTask::CrossEncoderRerank;
			if (cls_num_labels > 0u)
				enc.num_labels = cls_num_labels;
			if (enc.num_labels == 0u)
				enc.num_labels = 1u;
			if (enc.classifier_kind == ClassifierHeadKind::None) {
				if (cfg.is_modernbert() && has_cls_pooler && has_cls_norm)
					enc.classifier_kind = ClassifierHeadKind::ModernBert;
				else if (has_cls_pooler)
					enc.classifier_kind =
						enc.is_roberta_framing
							? ClassifierHeadKind::Roberta
							: ClassifierHeadKind::BertPooler;
				else
					enc.classifier_kind = ClassifierHeadKind::Linear;
			}
		} else if (enc.task == ModelTask::Generation) {
			enc.task = ModelTask::Embedding;
		}
	} else if (cfg.arch == ArchKind::Qwen3 && !has_output_weight && !cfg.tied_embeddings) {
		/* Headless Qwen3Model checkpoint (e.g. Qwen3-Embedding without lm_head.weight). */
		enc.task = ModelTask::Embedding;
		enc.default_pool = EmbedPoolMode::LastToken;
		enc.append_eos_for_embed = true;
		enc.normalize_embeddings = true;
	}
}

uint32_t encoder_swa_radius(const ModelConfig &cfg, uint32_t layer)
{
	if (!cfg.is_bidirectional() || layer >= cfg.n_layers)
		return 0u;
	const uint32_t w = cfg.layer_sliding_window(layer);
	if (w == 0u)
		return 0u;
	if (cfg.encoder.swa_inclusive_half)
		return w / 2u; /* ModernBERT & EmbeddingGemma: |q - k| <= sliding_window / 2 */
	return (w > 0u) ? (w - 1u) : 0u;
}

uint32_t encoder_output_dim(const ModelConfig &cfg)
{
	if (!cfg.encoder.st_dense_layers.empty() &&
	    cfg.encoder.st_dense_layers.back().out_features > 0u) {
		return cfg.encoder.st_dense_layers.back().out_features;
	}
	return cfg.d_model;
}

EmbedPoolMode encoder_resolve_pool_mode(const ModelConfig &cfg, EmbedPoolMode requested)
{
	if (requested != EmbedPoolMode::Auto)
		return requested;
	if (cfg.encoder.default_pool == EmbedPoolMode::Auto)
		return EmbedPoolMode::Mean;
	return cfg.encoder.default_pool;
}

float encoder_gelu_exact(float x)
{
	constexpr float kInvSqrt2 = 0.70710678118654752440f;
	return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
}

float encoder_gelu_tanh(float x)
{
	constexpr float kSqrt2OverPi = 0.7978845608028654f;
	const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
	return 0.5f * x * (1.0f + std::tanhf(inner));
}

float encoder_sigmoid(float x)
{
	if (x >= 0.0f) {
		const float e = std::expf(-x);
		return 1.0f / (1.0f + e);
	}
	const float e = std::expf(x);
	return e / (1.0f + e);
}

int encoder_pool_hidden(const float *hidden_rows, uint32_t n_tokens, uint32_t d_model,
                        EmbedPoolMode mode, std::vector<float> &out)
{
	out.clear();
	if (!hidden_rows || n_tokens == 0u || d_model == 0u)
		return -EINVAL;
	if (mode == EmbedPoolMode::Auto)
		mode = EmbedPoolMode::Mean;

	out.assign(d_model, 0.0f);
	if (mode == EmbedPoolMode::Cls) {
		std::copy(hidden_rows, hidden_rows + d_model, out.begin());
		return 0;
	}
	if (mode == EmbedPoolMode::LastToken) {
		const float *last = hidden_rows + static_cast<size_t>(n_tokens - 1u) * d_model;
		std::copy(last, last + d_model, out.begin());
		return 0;
	}
	if (mode == EmbedPoolMode::Mean) {
		std::vector<double> acc(d_model, 0.0);
		for (uint32_t t = 0u; t < n_tokens; t++) {
			const float *row = hidden_rows + static_cast<size_t>(t) * d_model;
			for (uint32_t j = 0u; j < d_model; j++)
				acc[j] += static_cast<double>(row[j]);
		}
		const double inv = 1.0 / static_cast<double>(n_tokens);
		for (uint32_t j = 0u; j < d_model; j++)
			out[j] = static_cast<float>(acc[j] * inv);
		return 0;
	}
	return -EINVAL;
}

void encoder_l2_normalize(std::vector<float> &v)
{
	double ss = 0.0;
	for (float x : v)
		ss += static_cast<double>(x) * static_cast<double>(x);
	if (ss > 0.0 && std::isfinite(ss)) {
		const double inv = 1.0 / std::sqrt(ss);
		for (float &x : v)
			x = static_cast<float>(static_cast<double>(x) * inv);
	}
}

int encoder_load_head_weights(const ModelStore &store, const ModelConfig &cfg,
                              EncoderHeadWeights &out, std::string *err)
{
	out = EncoderHeadWeights{};
	const EncoderParams &enc = cfg.encoder;

	/* 1. Optional SentenceTransformers Dense projection stack. */
	if (!enc.st_dense_layers.empty()) {
		out.st_dense.resize(enc.st_dense_layers.size());
		for (size_t i = 0u; i < enc.st_dense_layers.size(); i++) {
			const std::string pfx = "st_dense." + std::to_string(i) + ".";
			const std::string gpfx = "dense_" + std::to_string(i + 2u) + ".";
			const TensorView *wt = store.find_tensor(pfx + "weight");
			const TensorView *bt = store.find_tensor(pfx + "bias");
			if (!wt) {
				wt = store.find_tensor(gpfx + "weight");
				bt = store.find_tensor(gpfx + "bias");
			}
			if (!wt) {
				set_err(err, "missing SentenceTransformers dense weight '" + pfx +
				                     "weight'");
				return -EINVAL;
			}
			int rc = load_linear_f32(store, wt, bt, out.st_dense[i], err);
			if (rc != 0)
				return rc;
			if (out.st_dense[i].in_dim != enc.st_dense_layers[i].in_features ||
			    out.st_dense[i].out_dim != enc.st_dense_layers[i].out_features) {
				set_err(err, "SentenceTransformers dense shape mismatch on '" +
				                     wt->name + "'");
				return -EINVAL;
			}
		}
	}

	/* 2. Optional cross-encoder classification head. */
	if (enc.task == ModelTask::CrossEncoderRerank) {
		const TensorView *pool_w = store.find_tensor("cls.pooler.weight");
		const TensorView *pool_b = store.find_tensor("cls.pooler.bias");
		const TensorView *norm_w = store.find_tensor("cls.norm.weight");
		const TensorView *norm_b = store.find_tensor("cls.norm.bias");
		const TensorView *out_w = store.find_tensor("cls.output.weight");
		const TensorView *out_b = store.find_tensor("cls.output.bias");
		if (out_w && !pool_w) {
			/* llama.cpp GGUF cross-encoder convention: cls.{weight,bias} = pooler/dense, cls.output.* = out_proj. */
			pool_w = store.find_tensor("cls.weight");
			pool_b = store.find_tensor("cls.bias");
		} else if (!out_w) {
			out_w = store.find_tensor("cls.weight");
			out_b = store.find_tensor("cls.bias");
		}
		if (!out_w) {
			set_err(err, "cross-encoder reranker missing 'cls.output.weight'");
			return -EINVAL;
		}
		int rc = load_linear_f32(store, out_w, out_b, out.cls_output, err);
		if (rc != 0)
			return rc;
		if (pool_w) {
			rc = load_linear_f32(store, pool_w, pool_b, out.cls_pooler, err);
			if (rc != 0)
				return rc;
		}
		if (norm_w) {
			const uint32_t dim =
				out.cls_pooler.valid() ? out.cls_pooler.out_dim : cfg.d_model;
			rc = load_tensor_1d_f32(store, norm_w, dim, out.cls_norm_w, err);
			if (rc != 0)
				return rc;
			if (norm_b) {
				rc = load_tensor_1d_f32(store, norm_b, dim, out.cls_norm_b, err);
				if (rc != 0)
					return rc;
			}
		}
	}

	return 0;
}

int encoder_apply_st_dense(const EncoderHeadWeights &hw, const ModelConfig &cfg,
                           const std::vector<float> &in, std::vector<float> &out, std::string *err)
{
	if (hw.st_dense.empty()) {
		out = in;
		return 0;
	}
	if (hw.st_dense.size() != cfg.encoder.st_dense_layers.size()) {
		set_err(err, "SentenceTransformers dense layer count mismatch");
		return -EINVAL;
	}
	std::vector<float> cur = in;
	std::vector<float> next;
	for (size_t i = 0u; i < hw.st_dense.size(); i++) {
		const EncoderLinearF32 &lin = hw.st_dense[i];
		if (!lin.valid() || cur.size() != lin.in_dim) {
			set_err(err, "SentenceTransformers dense input dimension mismatch");
			return -EINVAL;
		}
		matvec_f32(lin, cur.data(), next);
		switch (cfg.encoder.st_dense_layers[i].activation) {
		case StDenseActivation::Identity:
			break;
		case StDenseActivation::Tanh:
			for (float &x : next)
				x = std::tanhf(x);
			break;
		case StDenseActivation::Gelu:
			for (float &x : next)
				x = encoder_gelu_exact(x);
			break;
		case StDenseActivation::Relu:
			for (float &x : next)
				x = (x > 0.0f) ? x : 0.0f;
			break;
		}
		cur.swap(next);
	}
	out = std::move(cur);
	return 0;
}

int encoder_apply_classifier_head(const EncoderHeadWeights &hw, const ModelConfig &cfg,
                                  const std::vector<float> &pooled, bool raw_score,
                                  float &out_score, std::string *err)
{
	out_score = 0.0f;
	if (!hw.cls_output.valid()) {
		set_err(err, "cross-encoder classifier head is not loaded");
		return -ENOTSUP;
	}
	std::vector<float> feat = pooled;
	std::vector<float> tmp;
	const ClassifierHeadKind kind = cfg.encoder.classifier_kind;

	if (kind == ClassifierHeadKind::BertPooler || kind == ClassifierHeadKind::Roberta) {
		if (hw.cls_pooler.valid()) {
			if (feat.size() != hw.cls_pooler.in_dim) {
				set_err(err, "classifier pooler input dimension mismatch");
				return -EINVAL;
			}
			matvec_f32(hw.cls_pooler, feat.data(), tmp);
			for (float &x : tmp)
				x = std::tanhf(x);
			feat.swap(tmp);
		}
	} else if (kind == ClassifierHeadKind::ModernBert) {
		if (hw.cls_pooler.valid()) {
			if (feat.size() != hw.cls_pooler.in_dim) {
				set_err(err, "ModernBERT classifier head input dimension mismatch");
				return -EINVAL;
			}
			matvec_f32(hw.cls_pooler, feat.data(), tmp);
			for (float &x : tmp)
				x = encoder_gelu_exact(x);
			if (!hw.cls_norm_w.empty()) {
				layernorm_1d_f32(tmp, hw.cls_norm_w, hw.cls_norm_b, cfg.rms_eps,
				                 feat);
			} else {
				feat.swap(tmp);
			}
		}
	}

	if (feat.size() != hw.cls_output.in_dim) {
		set_err(err, "classifier output input dimension mismatch");
		return -EINVAL;
	}
	std::vector<float> logits;
	matvec_f32(hw.cls_output, feat.data(), logits);
	if (logits.empty()) {
		set_err(err, "classifier head produced zero logits");
		return -EINVAL;
	}
	float raw = (logits.size() >= 2u) ? (logits[1] - logits[0]) : logits[0];
	if (!std::isfinite(raw)) {
		set_err(err, "classifier head produced non-finite logit");
		return -EINVAL;
	}
	out_score = raw_score ? raw : encoder_sigmoid(raw);
	return 0;
}

int encode_embedding_sequence(const Tokenizer &tok, const ModelConfig &cfg, const std::string &text,
                              uint32_t max_len, std::vector<int32_t> &out_ids,
                              std::vector<int32_t> &out_type_ids, bool truncate)
{
	out_ids.clear();
	out_type_ids.clear();

	std::vector<int32_t> body = tok.encode(text, /*add_bos=*/false, /*parse_special=*/false);
	const uint32_t cap = (max_len > 0u) ? max_len : cfg.max_seq_len;

	if (cfg.is_bert() || cfg.is_modernbert()) {
		const int32_t cls_tok = (tok.cls_id() >= 0) ? tok.cls_id() : tok.bos_id();
		const int32_t sep_tok = (tok.sep_id() >= 0) ? tok.sep_id() : tok.eos_id();
		const size_t overhead = (cls_tok >= 0 ? 1u : 0u) + (sep_tok >= 0 ? 1u : 0u);
		if (truncate && cap > overhead && body.size() > cap - overhead)
			body.resize(cap - overhead);
		if (cls_tok >= 0)
			out_ids.push_back(cls_tok);
		out_ids.insert(out_ids.end(), body.begin(), body.end());
		if (sep_tok >= 0)
			out_ids.push_back(sep_tok);
		out_type_ids.assign(out_ids.size(), 0);
		return 0;
	}

	if (cfg.is_gemma3() && cfg.is_bidirectional()) {
		const int32_t bos_tok = tok.bos_id();
		const int32_t eos_tok = tok.eos_id();
		const size_t overhead = (bos_tok >= 0 ? 1u : 0u) + (eos_tok >= 0 ? 1u : 0u);
		if (truncate && cap > overhead && body.size() > cap - overhead)
			body.resize(cap - overhead);
		if (bos_tok >= 0)
			out_ids.push_back(bos_tok);
		out_ids.insert(out_ids.end(), body.begin(), body.end());
		if (eos_tok >= 0)
			out_ids.push_back(eos_tok);
		return 0;
	}

	if (cfg.encoder.append_eos_for_embed) {
		int32_t eos_tok = -1;
		{
			std::vector<int32_t> eot = tok.encode("<|endoftext|>", /*add_bos=*/false,
			                                      /*parse_special=*/true);
			if (eot.size() == 1u && eot[0] >= 0)
				eos_tok = eot[0];
		}
		if (eos_tok < 0 && tok.pad_id() >= 0)
			eos_tok = tok.pad_id();
		if (eos_tok < 0)
			eos_tok = tok.eos_id();
		const bool need_eos = (eos_tok >= 0 && (body.empty() || body.back() != eos_tok));
		const size_t overhead = need_eos ? 1u : 0u;
		if (truncate && cap > overhead && body.size() > cap - overhead)
			body.resize(cap - overhead);
		out_ids = std::move(body);
		if (need_eos)
			out_ids.push_back(eos_tok);
		return 0;
	}

	if (truncate && cap > 0u && body.size() > cap)
		body.resize(cap);
	out_ids = std::move(body);
	return 0;
}

int encode_rerank_pair(const Tokenizer &tok, const ModelConfig &cfg, const std::string &query,
                       const std::string &doc, uint32_t max_len, std::vector<int32_t> &out_ids,
                       std::vector<int32_t> &out_type_ids)
{
	out_ids.clear();
	out_type_ids.clear();
	const uint32_t cap = (max_len > 0u) ? max_len : cfg.max_seq_len;
	const int32_t cls_tok = (tok.cls_id() >= 0) ? tok.cls_id() : tok.bos_id();
	const int32_t sep_tok = (tok.sep_id() >= 0) ? tok.sep_id() : tok.eos_id();
	const bool double_sep = cfg.encoder.is_roberta_framing;

	const size_t specials =
		(cls_tok >= 0 ? 1u : 0u) + (sep_tok >= 0 ? (double_sep ? 3u : 2u) : 0u);
	if (cap <= specials)
		return -EINVAL;

	std::vector<int32_t> q_ids = tok.encode(query, /*add_bos=*/false, /*parse_special=*/false);
	std::vector<int32_t> d_ids = tok.encode(doc, /*add_bos=*/false, /*parse_special=*/false);

	const size_t budget = cap - specials;
	if (q_ids.size() + d_ids.size() > budget) {
		/* Preserve query up to half-budget first; then trim longest-first. */
		const size_t q_keep_cap = std::max<size_t>(1u, budget / 2u);
		if (q_ids.size() <= q_keep_cap) {
			d_ids.resize(budget - q_ids.size());
		} else {
			while (q_ids.size() + d_ids.size() > budget) {
				if (d_ids.size() >= q_ids.size() && !d_ids.empty())
					d_ids.pop_back();
				else if (!q_ids.empty())
					q_ids.pop_back();
				else
					break;
			}
		}
	}

	const bool use_seg1 = (cfg.is_bert() && !double_sep && cfg.encoder.type_vocab_size >= 2u);
	if (cls_tok >= 0) {
		out_ids.push_back(cls_tok);
		out_type_ids.push_back(0);
	}
	for (int32_t id : q_ids) {
		out_ids.push_back(id);
		out_type_ids.push_back(0);
	}
	if (sep_tok >= 0) {
		out_ids.push_back(sep_tok);
		out_type_ids.push_back(0);
		if (double_sep) {
			out_ids.push_back(sep_tok);
			out_type_ids.push_back(0);
		}
	}
	for (int32_t id : d_ids) {
		out_ids.push_back(id);
		out_type_ids.push_back(use_seg1 ? 1 : 0);
	}
	if (sep_tok >= 0) {
		out_ids.push_back(sep_tok);
		out_type_ids.push_back(use_seg1 ? 1 : 0);
	}
	return 0;
}

int encode_causal_rerank_prompt(const Tokenizer &tok, const ModelConfig &cfg,
                                const std::string &instruction, const std::string &query,
                                const std::string &doc, uint32_t max_len,
                                std::vector<int32_t> &out_prefix_ids,
                                std::vector<int32_t> &out_suffix_ids)
{
	out_prefix_ids.clear();
	out_suffix_ids.clear();

	const std::string eff_inst =
		instruction.empty() ? std::string("Given a web search query, retrieve relevant "
	                                          "passages that answer the query")
				    : instruction;

	const uint32_t cap = (max_len > 0u) ? max_len : cfg.max_seq_len;

	/* Build query-invariant prefix and document-dependent suffix using trusted special tokens. */
	const std::string sys_hdr =
		"<|im_start|>system\n"
		"Judge whether the Document meets the requirements based on the Query and the "
		"Instruct provided. "
		"Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
		"<|im_start|>user\n";
	const std::string doc_prefix = "<Document>: ";
	const std::string tail_tpl = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

	std::vector<int32_t> hdr_ids =
		tok.encode(sys_hdr, /*add_bos=*/false, /*parse_special=*/true);
	std::vector<int32_t> iq_ids =
		tok.encode("<Instruct>: " + eff_inst + "\n<Query>: " + query + "\n",
	                   /*add_bos=*/false, /*parse_special=*/false);
	std::vector<int32_t> doc_p_ids =
		tok.encode(doc_prefix, /*add_bos=*/false, /*parse_special=*/false);
	std::vector<int32_t> doc_ids = tok.encode(doc, /*add_bos=*/false, /*parse_special=*/false);
	std::vector<int32_t> tail_ids =
		tok.encode(tail_tpl, /*add_bos=*/false, /*parse_special=*/true);

	const size_t fixed_min = hdr_ids.size() + doc_p_ids.size() + tail_ids.size();
	if (cap <= fixed_min)
		return -EINVAL;

	const size_t budget = cap - fixed_min;
	if (iq_ids.size() + doc_ids.size() > budget) {
		const size_t half = std::max<size_t>(1u, budget / 2u);
		const size_t doc_keep = std::min(doc_ids.size(), budget - half);
		const size_t iq_keep = std::max(half, budget - doc_keep);
		if (iq_ids.size() > iq_keep)
			iq_ids.resize(iq_keep);
		if (doc_ids.size() > budget - iq_ids.size())
			doc_ids.resize(budget - iq_ids.size());
	}

	out_prefix_ids.reserve(hdr_ids.size() + iq_ids.size());
	out_prefix_ids.insert(out_prefix_ids.end(), hdr_ids.begin(), hdr_ids.end());
	out_prefix_ids.insert(out_prefix_ids.end(), iq_ids.begin(), iq_ids.end());

	out_suffix_ids.reserve(doc_p_ids.size() + doc_ids.size() + tail_ids.size());
	out_suffix_ids.insert(out_suffix_ids.end(), doc_p_ids.begin(), doc_p_ids.end());
	out_suffix_ids.insert(out_suffix_ids.end(), doc_ids.begin(), doc_ids.end());
	out_suffix_ids.insert(out_suffix_ids.end(), tail_ids.begin(), tail_ids.end());
	return 0;
}

bool encoder_resolve_yes_no_tokens(const Tokenizer &tok, int32_t &yes_id, int32_t &no_id)
{
	yes_id = -1;
	no_id = -1;
	for (const char *y : {"yes", "Yes"}) {
		std::vector<int32_t> v = tok.encode(y, /*add_bos=*/false, /*parse_special=*/false);
		if (v.size() == 1u && v[0] >= 0) {
			yes_id = v[0];
			break;
		}
	}
	for (const char *n : {"no", "No"}) {
		std::vector<int32_t> v = tok.encode(n, /*add_bos=*/false, /*parse_special=*/false);
		if (v.size() == 1u && v[0] >= 0) {
			no_id = v[0];
			break;
		}
	}
	return yes_id >= 0 && no_id >= 0 && yes_id != no_id;
}

} /* namespace cinder */
