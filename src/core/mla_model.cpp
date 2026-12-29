/*
 * Cinder engine: engine/mla_model.cpp
 *
 * DeepSeek-family Multi-head Latent Attention contracts: config parsing,
 * compressed KV sizing, noaux_tc routing, and exact FP32 attention references.
 * Pure host FP32 math on plain arrays; never inspects weight formats.
 */

#include "core/mla_model.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <limits>

namespace cinder {
namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

} /* namespace */

/* ------------------------------------------------------------------------- */
/* Sizing and YaRN                                                           */
/* ------------------------------------------------------------------------- */

size_t mla_compressed_kv_row_elems(const MlaParams &p)
{
	return p.kv_row_elems();
}

float mla_yarn_get_mscale(float factor, float mscale)
{
	if (!(factor > 1.0f))
		return 1.0f;
	return static_cast<float>(0.1 * static_cast<double>(mscale) *
					  std::log(static_cast<double>(factor)) +
				  1.0);
}

float mla_attn_scale(uint32_t qk_head_dim, float yarn_factor, float mscale_all_dim)
{
	const double m = static_cast<double>(mla_yarn_get_mscale(yarn_factor, mscale_all_dim));
	return static_cast<float>(m * m / std::sqrt(static_cast<double>(qk_head_dim)));
}

void mla_rope_inv_freq(const MlaParams &p, float rope_theta, std::vector<float> &inv_freq)
{
	const uint32_t dim  = p.rope_dim();
	const uint32_t half = dim / 2u;
	inv_freq.assign(half, 0.0f);
	if (half == 0u)
		return;

	const double theta = static_cast<double>(rope_theta);
	std::vector<double> extra(half);
	for (uint32_t i = 0u; i < half; i++)
		extra[i] = std::pow(theta, -2.0 * static_cast<double>(i) / static_cast<double>(dim));

	if (!(p.rope_yarn_factor > 1.0f) || p.rope_yarn_orig_ctx == 0u) {
		for (uint32_t i = 0u; i < half; i++)
			inv_freq[i] = static_cast<float>(extra[i]);
		return;
	}

	/* YaRN: dimensions that rotate faster than beta_fast turns over the original context keep
	 * their frequency (extrapolation), those slower than beta_slow are divided by the factor
	 * (interpolation), with a linear ramp in between. */
	const double factor = static_cast<double>(p.rope_yarn_factor);
	auto correction_dim = [&](double rotations) {
		return static_cast<double>(dim) *
		       std::log(static_cast<double>(p.rope_yarn_orig_ctx) / (rotations * kTwoPi)) /
		       (2.0 * std::log(theta));
	};
	const double low  = std::max(std::floor(correction_dim(p.rope_yarn_beta_fast)), 0.0);
	const double high = std::min(std::ceil(correction_dim(p.rope_yarn_beta_slow)),
				     static_cast<double>(dim) - 1.0);
	const double span = (high > low) ? (high - low) : 0.001;
	for (uint32_t i = 0u; i < half; i++) {
		const double ramp = std::min(std::max((static_cast<double>(i) - low) / span, 0.0), 1.0);
		const double keep = 1.0 - ramp; /* weight of the extrapolated frequency */
		inv_freq[i] = static_cast<float>((extra[i] / factor) * (1.0 - keep) + extra[i] * keep);
	}
}

/* ------------------------------------------------------------------------- */
/* Config parsing                                                            */
/* ------------------------------------------------------------------------- */

namespace {

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

/* First non-null `key` of the text config, then of the root config. */
const JsonValue *cfg_find(const JsonValue *text_cfg, const JsonValue *root_cfg, const char *key)
{
	const JsonValue *sources[2] = {text_cfg, (root_cfg != text_cfg) ? root_cfg : nullptr};
	for (const JsonValue *src : sources) {
		if (!src)
			continue;
		if (const JsonValue *v = src->find(key); v && !v->is_null())
			return v;
	}
	return nullptr;
}

bool cfg_u32(const JsonValue *a, const JsonValue *b, const char *key, uint32_t &out)
{
	const JsonValue *v = cfg_find(a, b, key);
	if (!v || !v->is_number())
		return false;
	const int64_t x = v->as_int(-1);
	if (x < 0 || x > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()))
		return false;
	out = static_cast<uint32_t>(x);
	return true;
}

bool cfg_f32(const JsonValue *a, const JsonValue *b, const char *key, float &out)
{
	const JsonValue *v = cfg_find(a, b, key);
	if (!v || !v->is_number())
		return false;
	const double x = v->as_double(0.0);
	if (!std::isfinite(x))
		return false;
	out = static_cast<float>(x);
	return true;
}

bool cfg_bool(const JsonValue *a, const JsonValue *b, const char *key, bool &out)
{
	const JsonValue *v = cfg_find(a, b, key);
	if (!v || !v->is_bool())
		return false;
	out = v->as_bool(false);
	return true;
}

bool cfg_string(const JsonValue *a, const JsonValue *b, const char *key, std::string &out)
{
	const JsonValue *v = cfg_find(a, b, key);
	if (!v || !v->is_string())
		return false;
	out = v->as_string();
	return true;
}

/* Everything the HF and GGUF front ends agree on, before it is validated and written into ModelConfig. */
struct MlaSettings {
	uint32_t q_lora_rank    = 0u;
	uint32_t kv_lora_rank   = 0u;
	uint32_t qk_nope_dim    = 0u;
	uint32_t qk_rope_dim    = 0u;
	uint32_t v_head_dim     = 0u;
	bool     use_nope       = false;
	bool     interleave     = true;

	bool     yarn           = false;
	float    yarn_factor    = 1.0f;
	uint32_t yarn_orig_ctx  = 0u;
	float    yarn_beta_fast = 32.0f;
	float    yarn_beta_slow = 1.0f;
	float    yarn_mscale    = 1.0f;
	float    yarn_mscale_all_dim = 0.0f;

	uint32_t first_k_dense  = 0u;
	uint32_t n_group        = 1u;
	uint32_t topk_group     = 1u;
	uint32_t n_shared       = 0u;
	float    routed_scale   = 1.0f;
	bool     norm_topk      = false;
	bool     sigmoid        = true;
	bool     router_bias    = true;
	float    swiglu_limit   = 0.0f;
};

int apply_settings(const MlaSettings &s, ModelConfig &cfg, std::string *err)
{
	if (s.kv_lora_rank == 0u) {
		set_err(err, "MLA config requires a positive kv_lora_rank");
		return -EINVAL;
	}
	if (s.qk_nope_dim == 0u) {
		set_err(err, "MLA config requires a positive qk_nope_head_dim");
		return -EINVAL;
	}
	if (s.v_head_dim == 0u) {
		set_err(err, "MLA config requires a positive v_head_dim");
		return -EINVAL;
	}
	const uint32_t rope = s.use_nope ? 0u : s.qk_rope_dim;
	if ((rope % 2u) != 0u) {
		set_err(err, "MLA rotary width (qk_rope_head_dim = " + std::to_string(rope) + ") must be even");
		return -EINVAL;
	}
	if (cfg.is_moe()) {
		if (cfg.n_experts_used == 0u || cfg.n_experts_used > cfg.n_experts) {
			set_err(err, "MLA MoE config has an invalid experts-per-token count");
			return -EINVAL;
		}
		if (s.n_group > 1u && (cfg.n_experts % s.n_group) != 0u) {
			set_err(err, "n_routed_experts is not divisible by n_group");
			return -EINVAL;
		}
	}

	cfg.arch = ArchKind::DeepSeekMla;
	MlaParams &m = cfg.mla;
	m = MlaParams{};
	m.q_lora_rank      = s.q_lora_rank;
	m.kv_lora_rank     = s.kv_lora_rank;
	m.qk_nope_head_dim = s.qk_nope_dim;
	m.qk_rope_head_dim = rope;
	m.v_head_dim       = s.v_head_dim;
	m.mla_use_nope     = (rope == 0u);
	m.rope_interleave  = s.interleave;

	float scale_mscale_all_dim = 0.0f;
	if (s.yarn && s.yarn_factor > 1.0f) {
		m.rope_yarn_factor    = s.yarn_factor;
		m.rope_yarn_orig_ctx  = (s.yarn_orig_ctx != 0u) ? s.yarn_orig_ctx : cfg.max_seq_len;
		m.rope_yarn_beta_fast = s.yarn_beta_fast;
		m.rope_yarn_beta_slow = s.yarn_beta_slow;
		/* DeepSeek's YaRN rotary embedding scales cos / sin by mscale(mscale) / mscale(mscale_all_dim). */
		m.rope_yarn_mscale = mla_yarn_get_mscale(s.yarn_factor, s.yarn_mscale) /
				     mla_yarn_get_mscale(s.yarn_factor, s.yarn_mscale_all_dim);
		scale_mscale_all_dim = s.yarn_mscale_all_dim;
	}
	m.attn_scale = mla_attn_scale(m.qk_head_dim(), m.rope_yarn_factor, scale_mscale_all_dim);

	/* The paged cache holds one latent row per token: a single shared "KV head" of kv_row_elems(). */
	cfg.n_kv_heads = 1u;
	cfg.head_dim   = m.qk_head_dim();
	cfg.rotary_dim = m.rope_dim();
	cfg.rope_neox  = !m.rope_interleave;

	cfg.first_k_dense_replace = s.first_k_dense;
	cfg.n_group               = (s.n_group > 1u) ? s.n_group : 1u;
	cfg.topk_group            = (cfg.n_group > 1u) ? std::min(std::max(s.topk_group, 1u), cfg.n_group) : 1u;
	cfg.routed_scaling_factor = s.routed_scale;
	cfg.norm_topk_prob        = s.norm_topk;
	cfg.moe_router_sigmoid    = s.sigmoid;
	cfg.has_router_bias       = s.router_bias;
	cfg.swiglu_limit          = s.swiglu_limit;
	cfg.expert_weights_scale  = s.routed_scale;
	cfg.expert_weights_norm   = s.norm_topk;

	if (cfg.is_moe() && s.n_shared > 0u && cfg.d_ff_shared == 0u)
		cfg.d_ff_shared = cfg.d_ff_expert * s.n_shared;
	cfg.has_shared_expert = cfg.is_moe() && cfg.d_ff_shared > 0u;
	return 0;
}

} /* namespace */

bool mla_hf_model_type_supported(const std::string &model_type,
				 const JsonValue *text_cfg,
				 const JsonValue *root_cfg)
{
	if (model_type == "deepseek_v2" || model_type == "deepseek_v3" ||
	    model_type == "kimi_k2" || model_type == "glm4_moe_lite") {
		return true;
	}
	/* glm4_moe is GLM-4.5 (grouped-query attention) unless its config carries the MLA geometry. */
	if (model_type == "glm4_moe") {
		uint32_t kv_lora = 0u;
		return cfg_u32(text_cfg, root_cfg, "kv_lora_rank", kv_lora) && kv_lora > 0u;
	}
	return false;
}

int mla_apply_hf_config(const JsonValue *text_cfg,
			const JsonValue *root_cfg,
			ModelConfig &cfg,
			std::string *err)
{
	MlaSettings s;
	cfg_u32(text_cfg, root_cfg, "q_lora_rank", s.q_lora_rank); /* null / absent: direct Q */
	cfg_u32(text_cfg, root_cfg, "kv_lora_rank", s.kv_lora_rank);
	cfg_u32(text_cfg, root_cfg, "qk_nope_head_dim", s.qk_nope_dim);
	cfg_u32(text_cfg, root_cfg, "v_head_dim", s.v_head_dim);

	bool explicit_nope = false;
	cfg_bool(text_cfg, root_cfg, "mla_use_nope", explicit_nope);
	s.use_nope = explicit_nope;
	if (!cfg_u32(text_cfg, root_cfg, "qk_rope_head_dim", s.qk_rope_dim)) {
		if (!explicit_nope) {
			set_err(err, "MLA config requires qk_rope_head_dim");
			return -EINVAL;
		}
		s.qk_rope_dim = 0u;
	}
	cfg_bool(text_cfg, root_cfg, "rope_interleave", s.interleave);

	/* YaRN (the only RoPE scaling DeepSeek-family checkpoints use): `rope_scaling`, or transformers v5 `rope_parameters`. */
	const JsonValue *scaling = cfg_find(text_cfg, root_cfg, "rope_scaling");
	if (!scaling || !scaling->is_object())
		scaling = cfg_find(text_cfg, root_cfg, "rope_parameters");
	if (scaling && scaling->is_object()) {
		std::string type;
		if (const JsonValue *t = scaling->find("rope_type"); t && t->is_string())
			type = t->as_string();
		else if (const JsonValue *t2 = scaling->find("type"); t2 && t2->is_string())
			type = t2->as_string();
		if (type == "yarn") {
			s.yarn = true;
			cfg_f32(scaling, nullptr, "factor", s.yarn_factor);
			cfg_u32(scaling, nullptr, "original_max_position_embeddings", s.yarn_orig_ctx);
			cfg_f32(scaling, nullptr, "beta_fast", s.yarn_beta_fast);
			cfg_f32(scaling, nullptr, "beta_slow", s.yarn_beta_slow);
			cfg_f32(scaling, nullptr, "mscale", s.yarn_mscale);
			cfg_f32(scaling, nullptr, "mscale_all_dim", s.yarn_mscale_all_dim);
		} else if (!type.empty() && type != "default" && type != "none") {
			set_err(err, "unsupported MLA RoPE scaling type '" + type + "' (only yarn is implemented)");
			return -ENOTSUP;
		}
	}

	/* MoE routing. */
	uint32_t n_routed = 0u;
	if (cfg_u32(text_cfg, root_cfg, "n_routed_experts", n_routed))
		cfg.n_experts = n_routed;
	cfg_u32(text_cfg, root_cfg, "n_shared_experts", s.n_shared);
	cfg_u32(text_cfg, root_cfg, "first_k_dense_replace", s.first_k_dense);
	cfg_u32(text_cfg, root_cfg, "n_group", s.n_group);
	cfg_u32(text_cfg, root_cfg, "topk_group", s.topk_group);
	cfg_f32(text_cfg, root_cfg, "routed_scaling_factor", s.routed_scale);
	cfg_bool(text_cfg, root_cfg, "norm_topk_prob", s.norm_topk);
	cfg_f32(text_cfg, root_cfg, "swiglu_limit", s.swiglu_limit);

	/*
	 * Gating: `scoring_func` names the activation outright. Without it the routing method decides:
	 * noaux_tc is the sigmoid + correction-bias gate, the DeepSeek-V2 methods (greedy,
	 * group_limited_greedy) are softmax, and a config naming neither keeps the family default.
	 */
	std::string scoring, topk_method;
	const bool has_scoring = cfg_string(text_cfg, root_cfg, "scoring_func", scoring) && !scoring.empty();
	const bool has_method  = cfg_string(text_cfg, root_cfg, "topk_method", topk_method) && !topk_method.empty();
	if (has_method && topk_method != "noaux_tc" && topk_method != "greedy" &&
	    topk_method != "group_limited_greedy") {
		set_err(err, "unsupported topk_method '" + topk_method + "'");
		return -ENOTSUP;
	}
	const bool noaux = has_method && topk_method == "noaux_tc";
	if (has_scoring) {
		if (scoring == "sigmoid") {
			s.sigmoid = true;
		} else if (scoring == "softmax") {
			s.sigmoid = false;
		} else {
			set_err(err, "unsupported scoring_func '" + scoring + "' (expected sigmoid or softmax)");
			return -ENOTSUP;
		}
	} else if (has_method) {
		s.sigmoid = noaux;
	} else {
		s.sigmoid = (cfg.arch_name != "deepseek_v2"); /* V2 predates sigmoid gating */
	}
	if (noaux && !s.sigmoid) {
		set_err(err, "topk_method noaux_tc requires a sigmoid scoring_func");
		return -EINVAL;
	}
	s.router_bias = has_method ? noaux : s.sigmoid;

	uint32_t nextn = 0u;
	cfg_u32(text_cfg, root_cfg, "num_nextn_predict_layers", nextn);
	cfg.n_mtp_layers = std::min(nextn, 1u); /* a single embedded multi-token-prediction block is implemented */

	return apply_settings(s, cfg, err);
}

int mla_apply_gguf_meta(const MlaGgufMeta &meta, ModelConfig &cfg, std::string *err)
{
	/*
	 * expert_gating_func: 1 softmax, 2 sigmoid. Unset (0) is the sigmoid noaux_tc gate when the
	 * checkpoint ships a correction bias and DeepSeek-V2 softmax otherwise.
	 */
	if (meta.expert_gating_func > 2u) {
		set_err(err, "unsupported expert_gating_func " + std::to_string(meta.expert_gating_func));
		return -ENOTSUP;
	}
	if (meta.expert_gating_func == 1u && meta.has_router_bias) {
		set_err(err, "softmax expert_gating_func cannot carry an exp_probs_b correction bias");
		return -EINVAL;
	}

	MlaSettings s;
	s.q_lora_rank  = meta.q_lora_rank;
	s.kv_lora_rank = meta.kv_lora_rank;
	s.use_nope     = (meta.rope_dim == 0u);
	s.qk_rope_dim  = meta.rope_dim;
	s.interleave   = true; /* deepseek2 GGUFs rotate adjacent pairs */

	/*
	 * Current converters store the absorbed-MLA row geometry in key_length / value_length
	 * (kv_lora + rope, kv_lora) and the per-head sizes in key_length_mla / value_length_mla;
	 * older ones stored the per-head sizes in key_length / value_length directly.
	 */
	uint32_t qk_head = 0u;
	if (meta.key_length_mla != 0u) {
		qk_head       = meta.key_length_mla;
		s.v_head_dim  = meta.value_length_mla;
	} else {
		qk_head       = meta.key_length;
		s.v_head_dim  = meta.value_length;
	}
	if (qk_head <= meta.rope_dim) {
		set_err(err, "MLA key length (" + std::to_string(qk_head) +
			     ") does not exceed the rotary dimension count (" + std::to_string(meta.rope_dim) + ")");
		return -EINVAL;
	}
	s.qk_nope_dim = qk_head - meta.rope_dim;

	if (meta.rope_scaling_yarn && meta.rope_scaling_factor > 1.0f) {
		s.yarn                = true;
		s.yarn_factor         = meta.rope_scaling_factor;
		s.yarn_orig_ctx       = meta.rope_orig_ctx;
		s.yarn_beta_fast      = meta.yarn_beta_fast;
		s.yarn_beta_slow      = meta.yarn_beta_slow;
		/* The converter stores 0.1 * mscale_all_dim; the cos / sin magnitude ratio is 1 for DeepSeek. */
		s.yarn_mscale_all_dim = meta.yarn_log_mul / 0.1f;
		s.yarn_mscale         = s.yarn_mscale_all_dim;
	}

	s.first_k_dense = meta.leading_dense_blocks;
	s.n_group       = meta.expert_group_count;
	s.topk_group    = meta.expert_group_used;
	s.n_shared      = meta.expert_shared_count;
	s.routed_scale  = meta.expert_weights_scale;
	s.norm_topk     = meta.expert_weights_norm;
	s.sigmoid       = (meta.expert_gating_func == 2u) ||
			  (meta.expert_gating_func == 0u && meta.has_router_bias);
	s.router_bias   = meta.has_router_bias;
	return apply_settings(s, cfg, err);
}

/* ------------------------------------------------------------------------- */
/* RoPE, norms and latent rows                                               */
/* ------------------------------------------------------------------------- */

void mla_apply_rope(float *vec,
		    uint32_t rope_dim,
		    uint32_t pos,
		    const float *inv_freq,
		    float mscale,
		    bool interleave)
{
	const uint32_t half = rope_dim / 2u;
	const float fpos = static_cast<float>(pos);
	for (uint32_t i = 0u; i < half; i++) {
		const float ang = fpos * inv_freq[i];
		const float c   = std::cos(ang) * mscale;
		const float s   = std::sin(ang) * mscale;
		const uint32_t i0 = interleave ? 2u * i : i;
		const uint32_t i1 = interleave ? 2u * i + 1u : i + half;
		const float x0 = vec[i0];
		const float x1 = vec[i1];
		vec[i0] = x0 * c - x1 * s;
		vec[i1] = x0 * s + x1 * c;
	}
}

void mla_rmsnorm(const float *x, const float *w, float *out, uint32_t n, float eps)
{
	double ss = 0.0;
	for (uint32_t i = 0u; i < n; i++)
		ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
	const double inv = 1.0 / std::sqrt(ss / static_cast<double>(n) + static_cast<double>(eps));
	for (uint32_t i = 0u; i < n; i++)
		out[i] = static_cast<float>(static_cast<double>(x[i]) * inv * static_cast<double>(w[i]));
}

void mla_rope_q(const MlaParams &p,
		uint32_t n_heads,
		uint32_t pos,
		const float *inv_freq,
		float *q)
{
	const uint32_t rope = p.rope_dim();
	if (rope == 0u)
		return;
	const uint32_t nope = p.qk_nope_head_dim;
	const uint32_t dq   = nope + rope;
	for (uint32_t h = 0u; h < n_heads; h++) {
		mla_apply_rope(q + static_cast<size_t>(h) * dq + nope, rope, pos, inv_freq,
			       p.rope_yarn_mscale, p.rope_interleave);
	}
}

void mla_make_latent_row(const MlaParams &p,
			 const float *kv_a_raw,
			 const float *kv_a_norm_w,
			 float rms_eps,
			 uint32_t pos,
			 const float *inv_freq,
			 float *out_row)
{
	const uint32_t kvl  = p.kv_lora_rank;
	const uint32_t rope = p.rope_dim();
	mla_rmsnorm(kv_a_raw, kv_a_norm_w, out_row, kvl, rms_eps);
	if (rope == 0u)
		return;
	for (uint32_t i = 0u; i < rope; i++)
		out_row[kvl + i] = kv_a_raw[kvl + i];
	mla_apply_rope(out_row + kvl, rope, pos, inv_freq, p.rope_yarn_mscale, p.rope_interleave);
}

/* ------------------------------------------------------------------------- */
/* MoE routing and activation                                                */
/* ------------------------------------------------------------------------- */

namespace {

struct RouteCand {
	float    score;
	uint32_t idx;
};

/* Descending score, ties to the lower index. */
bool route_better(const RouteCand &a, const RouteCand &b)
{
	return a.score > b.score || (a.score == b.score && a.idx < b.idx);
}

/*
 * Shared selection core. `sel` ranks the experts, `weight_src` provides the output weights of
 * the winners. Groups are scored by the sum of their two best selection scores (noaux_tc) or
 * by their best score (V2 group-limited greedy).
 */
void route_select(const float *sel,
		  const float *weight_src,
		  uint32_t n_experts,
		  uint32_t top_k,
		  uint32_t n_group,
		  uint32_t topk_group,
		  bool group_top2_sum,
		  bool norm_topk,
		  float scale,
		  int32_t *out_ids,
		  float *out_wts)
{
	for (uint32_t k = 0u; k < top_k; k++) {
		out_ids[k] = -1;
		out_wts[k] = 0.0f;
	}
	if (n_experts == 0u || top_k == 0u)
		return;

	if (n_group == 0u || (n_experts % n_group) != 0u)
		n_group = 1u;
	topk_group = std::min(std::max(topk_group, 1u), n_group);

	std::vector<RouteCand> cand;
	cand.reserve(n_experts);
	if (n_group > 1u) {
		const uint32_t gs = n_experts / n_group;
		std::vector<RouteCand> groups(n_group);
		for (uint32_t g = 0u; g < n_group; g++) {
			float best = -std::numeric_limits<float>::infinity();
			float second = -std::numeric_limits<float>::infinity();
			for (uint32_t j = 0u; j < gs; j++) {
				const float v = sel[g * gs + j];
				if (v > best) {
					second = best;
					best = v;
				} else if (v > second) {
					second = v;
				}
			}
			float score = best;
			if (group_top2_sum && gs > 1u)
				score = best + second;
			groups[g] = {score, g};
		}
		std::sort(groups.begin(), groups.end(), route_better);
		for (uint32_t i = 0u; i < topk_group; i++) {
			for (uint32_t j = 0u; j < gs; j++) {
				const uint32_t e = groups[i].idx * gs + j;
				cand.push_back({sel[e], e});
			}
		}
	} else {
		for (uint32_t e = 0u; e < n_experts; e++)
			cand.push_back({sel[e], e});
	}

	const uint32_t n_pick = std::min<uint32_t>(top_k, static_cast<uint32_t>(cand.size()));
	std::partial_sort(cand.begin(), cand.begin() + static_cast<ptrdiff_t>(n_pick), cand.end(),
			  route_better);

	float sum = 0.0f;
	for (uint32_t k = 0u; k < n_pick; k++)
		sum += weight_src[cand[k].idx];
	const float inv = norm_topk ? (1.0f / (sum + 1e-20f)) : 1.0f;
	for (uint32_t k = 0u; k < n_pick; k++) {
		out_ids[k] = static_cast<int32_t>(cand[k].idx);
		out_wts[k] = weight_src[cand[k].idx] * inv * scale;
	}
}

} /* namespace */

void mla_route_noaux_tc_cpu(const float *logits,
			    const float *bias,
			    uint32_t n_experts,
			    uint32_t top_k,
			    uint32_t n_group,
			    uint32_t topk_group,
			    bool norm_topk,
			    float scale,
			    int32_t *out_ids,
			    float *out_wts)
{
	std::vector<float> s(n_experts), sel(n_experts);
	for (uint32_t e = 0u; e < n_experts; e++) {
		s[e]   = 1.0f / (1.0f + std::exp(-logits[e]));
		sel[e] = s[e] + (bias ? bias[e] : 0.0f);
	}
	route_select(sel.data(), s.data(), n_experts, top_k, n_group, topk_group,
		     /*group_top2_sum=*/true, norm_topk, scale, out_ids, out_wts);
}

void mla_route_softmax_cpu(const float *logits,
			   uint32_t n_experts,
			   uint32_t top_k,
			   uint32_t n_group,
			   uint32_t topk_group,
			   bool norm_topk,
			   float scale,
			   int32_t *out_ids,
			   float *out_wts)
{
	std::vector<float> p(n_experts);
	float mx = -std::numeric_limits<float>::infinity();
	for (uint32_t e = 0u; e < n_experts; e++)
		mx = std::max(mx, logits[e]);
	double z = 0.0;
	for (uint32_t e = 0u; e < n_experts; e++) {
		p[e] = std::exp(logits[e] - mx);
		z += static_cast<double>(p[e]);
	}
	const float inv_z = (z > 0.0) ? static_cast<float>(1.0 / z) : 0.0f;
	for (float &v : p)
		v *= inv_z;
	route_select(p.data(), p.data(), n_experts, top_k, n_group, topk_group,
		     /*group_top2_sum=*/false, norm_topk, scale, out_ids, out_wts);
}

float mla_swiglu(float gate, float up, float limit)
{
	if (limit > 0.0f) {
		gate = std::min(gate, limit);
		up   = std::min(std::max(up, -limit), limit);
	}
	return gate / (1.0f + std::exp(-gate)) * up;
}

/* ------------------------------------------------------------------------- */
/* Exact FP32 attention references                                           */
/* ------------------------------------------------------------------------- */

void mla_attention_decompressed_ref(const MlaParams &p,
				    uint32_t n_heads,
				    const float *q,
				    const float *latent,
				    const float *w_uk,
				    const float *w_uv,
				    uint32_t pos0,
				    uint32_t n_tokens,
				    float *out)
{
	const uint32_t nope  = p.qk_nope_head_dim;
	const uint32_t rope  = p.rope_dim();
	const uint32_t dq    = nope + rope;
	const uint32_t dv    = p.v_head_dim;
	const uint32_t kvl   = p.kv_lora_rank;
	const uint32_t row   = kvl + rope;
	const uint32_t total = pos0 + n_tokens;
	const double   scale = static_cast<double>(p.attn_scale);

	std::vector<double> k_nope(static_cast<size_t>(total) * nope);
	std::vector<double> value(static_cast<size_t>(total) * dv);
	std::vector<double> score(total);

	for (uint32_t h = 0u; h < n_heads; h++) {
		/* Decompress this head's keys and values from every compressed row. */
		const float *wk = w_uk + static_cast<size_t>(h) * nope * kvl;
		const float *wv = w_uv + static_cast<size_t>(h) * dv * kvl;
		for (uint32_t s = 0u; s < total; s++) {
			const float *c = latent + static_cast<size_t>(s) * row;
			for (uint32_t i = 0u; i < nope; i++) {
				double acc = 0.0;
				for (uint32_t j = 0u; j < kvl; j++)
					acc += static_cast<double>(wk[static_cast<size_t>(i) * kvl + j]) * c[j];
				k_nope[static_cast<size_t>(s) * nope + i] = acc;
			}
			for (uint32_t i = 0u; i < dv; i++) {
				double acc = 0.0;
				for (uint32_t j = 0u; j < kvl; j++)
					acc += static_cast<double>(wv[static_cast<size_t>(i) * kvl + j]) * c[j];
				value[static_cast<size_t>(s) * dv + i] = acc;
			}
		}

		for (uint32_t t = 0u; t < n_tokens; t++) {
			const uint32_t last = pos0 + t;
			const float *qh = q + (static_cast<size_t>(t) * n_heads + h) * dq;
			double mx = -std::numeric_limits<double>::infinity();
			for (uint32_t s = 0u; s <= last; s++) {
				const double *kn = k_nope.data() + static_cast<size_t>(s) * nope;
				const float *kp = latent + static_cast<size_t>(s) * row + kvl;
				double acc = 0.0;
				for (uint32_t i = 0u; i < nope; i++)
					acc += static_cast<double>(qh[i]) * kn[i];
				for (uint32_t i = 0u; i < rope; i++)
					acc += static_cast<double>(qh[nope + i]) * kp[i];
				score[s] = acc * scale;
				mx = std::max(mx, score[s]);
			}
			double z = 0.0;
			for (uint32_t s = 0u; s <= last; s++) {
				score[s] = std::exp(score[s] - mx);
				z += score[s];
			}
			float *o = out + (static_cast<size_t>(t) * n_heads + h) * dv;
			for (uint32_t i = 0u; i < dv; i++) {
				double acc = 0.0;
				for (uint32_t s = 0u; s <= last; s++)
					acc += score[s] * value[static_cast<size_t>(s) * dv + i];
				o[i] = static_cast<float>(acc / z);
			}
		}
	}
}

void mla_attention_absorbed_ref(const MlaParams &p,
				uint32_t n_heads,
				const float *q,
				const float *latent,
				const float *w_uk,
				const float *w_uv,
				uint32_t pos0,
				uint32_t n_tokens,
				float *out)
{
	const uint32_t nope  = p.qk_nope_head_dim;
	const uint32_t rope  = p.rope_dim();
	const uint32_t dq    = nope + rope;
	const uint32_t dv    = p.v_head_dim;
	const uint32_t kvl   = p.kv_lora_rank;
	const uint32_t row   = kvl + rope;
	const double   scale = static_cast<double>(p.attn_scale);

	std::vector<double> q_abs(kvl);
	std::vector<double> o_lat(kvl);
	std::vector<double> score(static_cast<size_t>(pos0) + n_tokens);

	for (uint32_t t = 0u; t < n_tokens; t++) {
		const uint32_t last = pos0 + t;
		for (uint32_t h = 0u; h < n_heads; h++) {
			const float *qh = q + (static_cast<size_t>(t) * n_heads + h) * dq;
			const float *wk = w_uk + static_cast<size_t>(h) * nope * kvl;
			const float *wv = w_uv + static_cast<size_t>(h) * dv * kvl;

			/* q_abs = W_UK^T q_nope: the query lives in the latent space. */
			std::fill(q_abs.begin(), q_abs.end(), 0.0);
			for (uint32_t i = 0u; i < nope; i++) {
				const double qi = qh[i];
				const float *wr = wk + static_cast<size_t>(i) * kvl;
				for (uint32_t j = 0u; j < kvl; j++)
					q_abs[j] += qi * static_cast<double>(wr[j]);
			}

			double mx = -std::numeric_limits<double>::infinity();
			for (uint32_t s = 0u; s <= last; s++) {
				const float *c = latent + static_cast<size_t>(s) * row;
				double acc = 0.0;
				for (uint32_t j = 0u; j < kvl; j++)
					acc += q_abs[j] * static_cast<double>(c[j]);
				for (uint32_t i = 0u; i < rope; i++)
					acc += static_cast<double>(qh[nope + i]) * c[kvl + i];
				score[s] = acc * scale;
				mx = std::max(mx, score[s]);
			}
			double z = 0.0;
			for (uint32_t s = 0u; s <= last; s++) {
				score[s] = std::exp(score[s] - mx);
				z += score[s];
			}

			/* o_lat = softmax-weighted sum of the compressed rows, then W_UV. */
			std::fill(o_lat.begin(), o_lat.end(), 0.0);
			for (uint32_t s = 0u; s <= last; s++) {
				const float *c = latent + static_cast<size_t>(s) * row;
				const double w = score[s] / z;
				for (uint32_t j = 0u; j < kvl; j++)
					o_lat[j] += w * static_cast<double>(c[j]);
			}
			float *o = out + (static_cast<size_t>(t) * n_heads + h) * dv;
			for (uint32_t i = 0u; i < dv; i++) {
				const float *wr = wv + static_cast<size_t>(i) * kvl;
				double acc = 0.0;
				for (uint32_t j = 0u; j < kvl; j++)
					acc += static_cast<double>(wr[j]) * o_lat[j];
				o[i] = static_cast<float>(acc);
			}
		}
	}
}

} /* namespace cinder */
