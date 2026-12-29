/*
 * Cinder engine: engine/glm5_model.cpp
 *
 * GLM-5.3-Flash contracts: config parsing, generalized mHC, Kimi Delta Attention
 * (step and chunked WY forms) and the DeepSeek Sparse Attention indexer, as exact
 * host FP32 math with double-precision accumulation. Never inspects weight formats.
 */

#include "core/glm5_model.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <limits>

namespace cinder {
namespace {

constexpr uint32_t kMaxHc = 16u;

double sigmoid_d(double x)
{
	return 1.0 / (1.0 + std::exp(-x));
}

/* ------------------------------------------------------------------------- */
/* Config helpers                                                            */
/* ------------------------------------------------------------------------- */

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

/* A set of layer indices read from a JSON array of integers in [0, n_layers). false: absent. */
enum class IndexSet { Absent, Ok, Bad };

IndexSet read_layer_indices(const JsonValue *obj, const char *key, uint32_t n_layers, std::vector<uint8_t> &set)
{
	const JsonValue *v = obj ? obj->find(key) : nullptr;
	if (!v || v->is_null())
		return IndexSet::Absent;
	if (!v->is_array())
		return IndexSet::Bad;
	set.assign(n_layers, 0u);
	for (const JsonValue &e : v->as_array()) {
		const int64_t x = e.is_number() ? e.as_int(-1) : -1;
		if (x < 0 || x >= static_cast<int64_t>(n_layers))
			return IndexSet::Bad;
		set[static_cast<size_t>(x)] = 1u;
	}
	return IndexSet::Ok;
}

} /* namespace */

/* ------------------------------------------------------------------------- */
/* Config parsing                                                            */
/* ------------------------------------------------------------------------- */

bool glm5_hf_model_type_supported(const std::string &model_type)
{
	return model_type == "glm5_next" || model_type == "glm5_next_text";
}

int glm5_apply_hf_config(const JsonValue *text_cfg,
			 const JsonValue *root_cfg,
			 ModelConfig &cfg,
			 std::string *err)
{
	const int mrc = mla_apply_hf_config(text_cfg, root_cfg, cfg, err);
	if (mrc != 0)
		return mrc;
	cfg.arch = ArchKind::Glm5Next;

	Glm5Params &g = cfg.glm5;
	g = Glm5Params{};

	if (cfg.mla.q_lora_rank == 0u) {
		set_err(err, "glm5_next requires a positive q_lora_rank (the indexer reads the normalized q_a latent)");
		return -EINVAL;
	}
	if (cfg.mla.rope_dim() > 0u && cfg.mla.rope_yarn_factor > 1.0f) {
		/* The indexer rotates its queries / keys with plain RoPE; a YaRN-extended positional head would need its own scaling. */
		set_err(err, "a YaRN rope_scaling on the positional head is not implemented for the DSA indexer");
		return -ENOTSUP;
	}
	if (cfg.n_layers == 0u) {
		set_err(err, "glm5_next requires a positive num_hidden_layers");
		return -EINVAL;
	}

	/* Generalized mHC. */
	uint32_t hc = 0u;
	if (!cfg_u32(text_cfg, root_cfg, "hc_mult", hc) || hc < 2u || hc > kMaxHc) {
		set_err(err, "glm5_next requires hc_mult in [2, " + std::to_string(kMaxHc) + "]");
		return -EINVAL;
	}
	cfg.hc_mult     = hc;
	cfg.hc_low_rank = 0u;
	cfg.mhc_variant = MhcVariant::Glm5Next;
	uint32_t iters  = 20u;
	cfg_u32(text_cfg, root_cfg, "hc_sinkhorn_iters", iters);
	if (iters == 0u) {
		set_err(err, "glm5_next requires hc_sinkhorn_iters >= 1");
		return -EINVAL;
	}
	g.sinkhorn_iters = iters;
	float hc_eps = g.hc_eps;
	cfg_f32(text_cfg, root_cfg, "hc_eps", hc_eps);
	if (!(hc_eps > 0.0f)) {
		set_err(err, "glm5_next requires a positive hc_eps");
		return -EINVAL;
	}
	g.hc_eps = hc_eps;

	/* Kimi Delta Attention. */
	const JsonValue *lac = cfg_find(text_cfg, root_cfg, "linear_attn_config");
	if (!lac || !lac->is_object()) {
		set_err(err, "glm5_next requires linear_attn_config (KDA heads, head_dim, short_conv_kernel_size, gate_lower_bound)");
		return -EINVAL;
	}
	KdaParams &k = g.kda;
	if (!cfg_u32(lac, nullptr, "num_heads", k.num_heads) || k.num_heads == 0u ||
	    !cfg_u32(lac, nullptr, "head_dim", k.head_dim) || k.head_dim == 0u) {
		set_err(err, "linear_attn_config requires positive num_heads and head_dim");
		return -EINVAL;
	}
	if (!cfg_u32(lac, nullptr, "short_conv_kernel_size", k.conv_kernel) || k.conv_kernel == 0u) {
		set_err(err, "linear_attn_config requires a positive short_conv_kernel_size");
		return -EINVAL;
	}
	if (!cfg_f32(lac, nullptr, "gate_lower_bound", k.gate_lower_bound) || !(k.gate_lower_bound < 0.0f)) {
		set_err(err, "linear_attn_config requires a negative gate_lower_bound");
		return -EINVAL;
	}

	/* DeepSeek Sparse Attention indexer. */
	DsaIndexerParams &d = g.dsa;
	if (!cfg_u32(text_cfg, root_cfg, "index_n_heads", d.n_heads) || d.n_heads == 0u ||
	    !cfg_u32(text_cfg, root_cfg, "index_head_dim", d.head_dim) || d.head_dim == 0u ||
	    !cfg_u32(text_cfg, root_cfg, "index_topk", d.topk) || d.topk == 0u ||
	    !cfg_u32(text_cfg, root_cfg, "index_kpool", d.kpool) || d.kpool == 0u) {
		set_err(err, "glm5_next requires positive index_n_heads, index_head_dim, index_topk and index_kpool");
		return -EINVAL;
	}
	if ((d.topk % d.kpool) != 0u) {
		set_err(err, "index_topk (" + std::to_string(d.topk) + ") must be a multiple of index_kpool (" +
			     std::to_string(d.kpool) + ")");
		return -EINVAL;
	}
	if (cfg.mla.rope_dim() > d.head_dim) {
		/* The indexer rotates the first qk_rope_head_dim elements of each query / key head: they must exist. */
		set_err(err, "qk_rope_head_dim (" + std::to_string(cfg.mla.rope_dim()) + ") exceeds index_head_dim (" +
			     std::to_string(d.head_dim) + ")");
		return -EINVAL;
	}
	cfg_bool(text_cfg, root_cfg, "index_kpool_compress", d.compress);
	cfg_bool(text_cfg, root_cfg, "index_kpool_always_select_tail", d.always_select_tail);
	cfg_bool(text_cfg, root_cfg, "index_share_for_mtp_iteration", d.share_for_mtp);
	cfg_bool(text_cfg, root_cfg, "indexer_rope_interleave", d.rope_interleave);
	if (d.kpool > 1u && !d.compress) {
		set_err(err, "an indexer without key compression (index_kpool_compress = false) is not implemented");
		return -ENOTSUP;
	}
	if (d.kpool > 1u && !d.always_select_tail) {
		set_err(err, "an indexer without tail retention (index_kpool_always_select_tail = false) is not implemented");
		return -ENOTSUP;
	}
	if (const JsonValue *it = cfg_find(text_cfg, root_cfg, "indexer_types"); it && it->is_array()) {
		for (const JsonValue &e : it->as_array()) {
			if (!e.is_string() || e.as_string() != "full") {
				set_err(err, "indexer_types other than 'full' (a layer reusing another layer's selection) is not implemented");
				return -ENOTSUP;
			}
		}
	}

	/* Layer kinds: layer_types, else full_attn_layers, else every fourth layer from index 3. */
	const uint32_t n = cfg.n_layers;
	std::vector<uint8_t> dsa_set(n, 0u);
	bool have_set = false;
	if (const JsonValue *lt = cfg_find(text_cfg, root_cfg, "layer_types"); lt) {
		if (!lt->is_array() || (lt->as_array().size() != n && lt->as_array().size() != static_cast<size_t>(n) + 1u)) {
			set_err(err, "layer_types must list num_hidden_layers entries (or one more for the MTP layer)");
			return -EINVAL;
		}
		const std::vector<JsonValue> &types = lt->as_array();
		for (size_t l = 0u; l < types.size(); l++) {
			const std::string s = types[l].is_string() ? types[l].as_string() : std::string();
			bool dsa = false;
			if (s == "deepseek_sparse_attention") {
				dsa = true;
			} else if (s != "linear_attention") {
				set_err(err, "unknown layer_types entry '" + s + "' (expected linear_attention or deepseek_sparse_attention)");
				return -EINVAL;
			}
			if (l < n) {
				dsa_set[l] = dsa ? 1u : 0u;
			} else if (!dsa) {
				set_err(err, "the MTP layer of glm5_next is a sparse-attention layer, layer_types says otherwise");
				return -EINVAL;
			}
		}
		have_set = true;
	}
	std::vector<uint8_t> from_full;
	switch (read_layer_indices(lac, "full_attn_layers", n, from_full)) {
	case IndexSet::Bad:
		set_err(err, "linear_attn_config.full_attn_layers must list layer indices below num_hidden_layers");
		return -EINVAL;
	case IndexSet::Ok:
		if (have_set && from_full != dsa_set) {
			set_err(err, "layer_types and linear_attn_config.full_attn_layers disagree about the sparse-attention layers");
			return -EINVAL;
		}
		dsa_set = from_full;
		have_set = true;
		break;
	case IndexSet::Absent:
		break;
	}
	if (!have_set) {
		for (uint32_t l = 3u; l < n; l += 4u)
			dsa_set[l] = 1u;
	}
	std::vector<uint8_t> from_kda;
	switch (read_layer_indices(lac, "kda_layers", n, from_kda)) {
	case IndexSet::Bad:
		set_err(err, "linear_attn_config.kda_layers must list layer indices below num_hidden_layers");
		return -EINVAL;
	case IndexSet::Ok:
		for (uint32_t l = 0u; l < n; l++) {
			if ((from_kda[l] != 0u) == (dsa_set[l] != 0u)) {
				set_err(err, "linear_attn_config.kda_layers and the sparse-attention layers are not complementary");
				return -EINVAL;
			}
		}
		break;
	case IndexSet::Absent:
		break;
	}
	cfg.layer_kinds.assign(n, LayerKind::KdaLinearAttention);
	for (uint32_t l = 0u; l < n; l++) {
		if (dsa_set[l] != 0u)
			cfg.layer_kinds[l] = LayerKind::DsaMla;
	}

	/* mlp_layer_types: informational, but it must agree with first_k_dense_replace. */
	if (const JsonValue *mt = cfg_find(text_cfg, root_cfg, "mlp_layer_types"); mt) {
		if (!mt->is_array() || (mt->as_array().size() != n && mt->as_array().size() != static_cast<size_t>(n) + 1u)) {
			set_err(err, "mlp_layer_types must list num_hidden_layers entries (or one more for the MTP layer)");
			return -EINVAL;
		}
		const std::vector<JsonValue> &types = mt->as_array();
		for (size_t l = 0u; l < types.size(); l++) {
			const std::string s = types[l].is_string() ? types[l].as_string() : std::string();
			if (s != "dense" && s != "sparse") {
				set_err(err, "unknown mlp_layer_types entry '" + s + "' (expected dense or sparse)");
				return -EINVAL;
			}
			if (l < n && (s == "dense") != (l < cfg.first_k_dense_replace)) {
				set_err(err, "mlp_layer_types disagrees with first_k_dense_replace");
				return -EINVAL;
			}
		}
	}
	return 0;
}

/* ------------------------------------------------------------------------- */
/* Generalized mHC                                                           */
/* ------------------------------------------------------------------------- */

void glm5_sinkhorn_cpu(const float *logits, uint32_t hc, uint32_t iters, float eps, float *comb)
{
	if (hc == 0u || hc > kMaxHc)
		return;
	double m[kMaxHc * kMaxHc];
	const double e = static_cast<double>(eps);

	for (uint32_t i = 0u; i < hc; i++) {
		double mx = -std::numeric_limits<double>::infinity();
		for (uint32_t j = 0u; j < hc; j++)
			mx = std::max(mx, static_cast<double>(logits[i * hc + j]));
		double z = 0.0;
		for (uint32_t j = 0u; j < hc; j++) {
			m[i * hc + j] = std::exp(static_cast<double>(logits[i * hc + j]) - mx);
			z += m[i * hc + j];
		}
		for (uint32_t j = 0u; j < hc; j++)
			m[i * hc + j] = m[i * hc + j] / z + e;
	}

	auto normalize_columns = [&]() {
		for (uint32_t j = 0u; j < hc; j++) {
			double cs = 0.0;
			for (uint32_t i = 0u; i < hc; i++)
				cs += m[i * hc + j];
			for (uint32_t i = 0u; i < hc; i++)
				m[i * hc + j] /= cs + e;
		}
	};
	auto normalize_rows = [&]() {
		for (uint32_t i = 0u; i < hc; i++) {
			double rs = 0.0;
			for (uint32_t j = 0u; j < hc; j++)
				rs += m[i * hc + j];
			for (uint32_t j = 0u; j < hc; j++)
				m[i * hc + j] /= rs + e;
		}
	};

	if (iters > 0u) {
		normalize_columns();
		for (uint32_t it = 1u; it < iters; it++) {
			normalize_rows();
			normalize_columns();
		}
	}
	for (uint32_t i = 0u; i < hc * hc; i++)
		comb[i] = static_cast<float>(m[i]);
}

void glm5_mhc_mix_cpu(const float *x,
		      const float *fn,
		      const float *base,
		      const float *scale,
		      const Glm5MhcParams &p,
		      float *pre,
		      float *post,
		      float *comb)
{
	const uint32_t hc   = p.hc;
	const size_t   flat = static_cast<size_t>(hc) * p.dim;
	const uint32_t rows = (2u + hc) * hc;

	double ss = 0.0;
	for (size_t f = 0u; f < flat; f++)
		ss += static_cast<double>(x[f]) * static_cast<double>(x[f]);
	const double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(flat) + static_cast<double>(p.rms_eps));

	double mix[(2u + kMaxHc) * kMaxHc];
	for (uint32_t m = 0u; m < rows; m++) {
		const float *w = fn + static_cast<size_t>(m) * flat;
		double acc = 0.0;
		for (size_t f = 0u; f < flat; f++)
			acc += static_cast<double>(w[f]) * static_cast<double>(x[f]);
		mix[m] = acc * inv_rms;
	}

	for (uint32_t s = 0u; s < hc; s++) {
		pre[s]  = static_cast<float>(sigmoid_d(mix[s] * static_cast<double>(scale[0]) + static_cast<double>(base[s])) +
					     static_cast<double>(p.eps));
		post[s] = static_cast<float>(2.0 * sigmoid_d(mix[hc + s] * static_cast<double>(scale[1]) +
							      static_cast<double>(base[hc + s])));
	}
	float logits[kMaxHc * kMaxHc];
	for (uint32_t i = 0u; i < hc * hc; i++) {
		logits[i] = static_cast<float>(mix[2u * hc + i] * static_cast<double>(scale[2]) +
					       static_cast<double>(base[2u * hc + i]));
	}
	glm5_sinkhorn_cpu(logits, hc, p.sinkhorn_iters, p.eps, comb);
}

void glm5_mhc_collapse_cpu(const float *x, const float *pre, uint32_t hc, uint32_t dim, float *out)
{
	for (uint32_t d = 0u; d < dim; d++) {
		double acc = 0.0;
		for (uint32_t s = 0u; s < hc; s++)
			acc += static_cast<double>(pre[s]) * static_cast<double>(x[static_cast<size_t>(s) * dim + d]);
		out[d] = static_cast<float>(acc);
	}
}

void glm5_mhc_expand_cpu(const float *x_old,
			 const float *branch,
			 const float *post,
			 const float *comb,
			 uint32_t hc,
			 uint32_t dim,
			 float *x_new)
{
	/* Column d of the new state depends only on column d of the old one: safe in place. */
	double col[kMaxHc];
	for (uint32_t d = 0u; d < dim; d++) {
		for (uint32_t j = 0u; j < hc; j++)
			col[j] = static_cast<double>(x_old[static_cast<size_t>(j) * dim + d]);
		for (uint32_t s = 0u; s < hc; s++) {
			double acc = static_cast<double>(post[s]) * static_cast<double>(branch[d]);
			for (uint32_t j = 0u; j < hc; j++)
				acc += static_cast<double>(comb[j * hc + s]) * col[j];
			x_new[static_cast<size_t>(s) * dim + d] = static_cast<float>(acc);
		}
	}
}

/* ------------------------------------------------------------------------- */
/* Kimi Delta Attention                                                      */
/* ------------------------------------------------------------------------- */

float kda_log_decay(float f_raw, float dt_bias, float a_log, float lower_bound)
{
	const double rate = std::exp(static_cast<double>(a_log));
	return static_cast<float>(static_cast<double>(lower_bound) *
				  sigmoid_d(rate * (static_cast<double>(f_raw) + static_cast<double>(dt_bias))));
}

void kda_conv_silu_cpu(const float *w,
		       uint32_t kernel,
		       uint32_t width,
		       uint32_t n_tokens,
		       const float *x,
		       float *state,
		       float *out)
{
	const uint32_t hist = kernel > 1u ? kernel - 1u : 0u;
	std::vector<float> next(hist);
	for (uint32_t c = 0u; c < width; c++) {
		float *st = state + static_cast<size_t>(c) * hist;
		const float *wc = w + static_cast<size_t>(c) * kernel;
		/* Raw input i of this call (i < 0: the carried history, oldest first). */
		auto input = [&](int64_t i) -> double {
			if (i >= 0)
				return static_cast<double>(x[static_cast<size_t>(i) * width + c]);
			return static_cast<double>(st[static_cast<int64_t>(hist) + i]);
		};
		for (uint32_t t = 0u; t < n_tokens; t++) {
			double acc = 0.0;
			for (uint32_t j = 0u; j < kernel; j++)
				acc += static_cast<double>(wc[j]) * input(static_cast<int64_t>(t) - static_cast<int64_t>(kernel - 1u - j));
			out[static_cast<size_t>(t) * width + c] = static_cast<float>(acc * sigmoid_d(acc));
		}
		for (uint32_t j = 0u; j < hist; j++)
			next[j] = static_cast<float>(input(static_cast<int64_t>(n_tokens) - static_cast<int64_t>(hist) + j));
		for (uint32_t j = 0u; j < hist; j++)
			st[j] = next[j];
	}
}

void kda_l2norm_heads_cpu(float *x, uint32_t n_heads, uint32_t head_dim, float eps, float scale)
{
	for (uint32_t h = 0u; h < n_heads; h++) {
		float *v = x + static_cast<size_t>(h) * head_dim;
		double ss = 0.0;
		for (uint32_t d = 0u; d < head_dim; d++)
			ss += static_cast<double>(v[d]) * static_cast<double>(v[d]);
		const double inv = 1.0 / std::sqrt(ss + static_cast<double>(eps)) * static_cast<double>(scale);
		for (uint32_t d = 0u; d < head_dim; d++)
			v[d] = static_cast<float>(static_cast<double>(v[d]) * inv);
	}
}

void kda_step_ref_cpu(const float *q,
		      const float *k,
		      const float *v,
		      const float *g_log,
		      const float *beta,
		      float *state,
		      float *y,
		      uint32_t n_heads,
		      uint32_t head_dim)
{
	const size_t D = head_dim;
	std::vector<double> decay(D), kv(D);
	for (uint32_t h = 0u; h < n_heads; h++) {
		float *S = state + static_cast<size_t>(h) * D * D; /* [value][key] */
		const float *qh = q + h * D;
		const float *kh = k + h * D;
		const float *vh = v + h * D;
		const float *gh = g_log + h * D;
		float *yh = y + h * D;
		for (size_t d = 0u; d < D; d++)
			decay[d] = std::exp(static_cast<double>(gh[d]));

		for (size_t r = 0u; r < D; r++) {
			float *row = S + r * D;
			double acc = 0.0;
			for (size_t d = 0u; d < D; d++) {
				row[d] = static_cast<float>(static_cast<double>(row[d]) * decay[d]);
				acc += static_cast<double>(row[d]) * static_cast<double>(kh[d]);
			}
			kv[r] = acc;
		}
		const double b = static_cast<double>(beta[h]);
		for (size_t r = 0u; r < D; r++) {
			float *row = S + r * D;
			const double delta = (static_cast<double>(vh[r]) - kv[r]) * b;
			double acc = 0.0;
			for (size_t d = 0u; d < D; d++) {
				row[d] = static_cast<float>(static_cast<double>(row[d]) + delta * static_cast<double>(kh[d]));
				acc += static_cast<double>(row[d]) * static_cast<double>(qh[d]);
			}
			yh[r] = static_cast<float>(acc);
		}
	}
}

void kda_chunk_wy_ref_cpu(uint32_t chunk,
			  const float *q,
			  const float *k,
			  const float *v,
			  const float *g_log,
			  const float *beta,
			  float *state,
			  float *y,
			  uint32_t n_tokens,
			  uint32_t n_heads,
			  uint32_t head_dim)
{
	if (chunk == 0u)
		chunk = kKdaChunkSize;
	const size_t D = head_dim;
	const size_t row = static_cast<size_t>(n_heads) * D; /* floats per token in q / k / v / g */

	std::vector<double> G(static_cast<size_t>(chunk) * D);        /* cumulative log-decay */
	std::vector<double> A(static_cast<size_t>(chunk) * chunk);    /* A[t][i] = sum_d k_t k_i exp(G_t - G_i), i < t */
	std::vector<double> Aq(static_cast<size_t>(chunk) * chunk);   /* Aq[t][i] = sum_d q_t k_i exp(G_t - G_i), i <= t */
	std::vector<double> Wm(static_cast<size_t>(chunk) * D);
	std::vector<double> Um(static_cast<size_t>(chunk) * D);
	std::vector<double> Dl(static_cast<size_t>(chunk) * D);       /* delta rows (value space) */
	std::vector<double> S0(D * D);

	for (uint32_t h = 0u; h < n_heads; h++) {
		float *S = state + static_cast<size_t>(h) * D * D;
		for (uint32_t t0 = 0u; t0 < n_tokens; t0 += chunk) {
			const uint32_t C = std::min(chunk, n_tokens - t0);
			auto tok = [&](const float *base, uint32_t t) { return base + (static_cast<size_t>(t0) + t) * row + h * D; };

			for (size_t i = 0u; i < D * D; i++)
				S0[i] = static_cast<double>(S[i]);

			for (uint32_t t = 0u; t < C; t++) {
				const float *g = tok(g_log, t);
				for (size_t d = 0u; d < D; d++)
					G[t * D + d] = (t ? G[(t - 1u) * D + d] : 0.0) + static_cast<double>(g[d]);
			}
			for (uint32_t t = 0u; t < C; t++) {
				const float *qt = tok(q, t);
				const float *kt = tok(k, t);
				for (uint32_t i = 0u; i <= t; i++) {
					const float *ki = tok(k, i);
					double a = 0.0, aq = 0.0;
					for (size_t d = 0u; d < D; d++) {
						const double e = std::exp(G[t * D + d] - G[i * D + d]);
						a  += static_cast<double>(kt[d]) * static_cast<double>(ki[d]) * e;
						aq += static_cast<double>(qt[d]) * static_cast<double>(ki[d]) * e;
					}
					A[t * chunk + i]  = a;
					Aq[t * chunk + i] = aq;
				}
			}

			/* Forward substitution: W_t = beta_t (k~_t - sum_{i<t} A[t][i] W_i), likewise U_t from v_t. */
			for (uint32_t t = 0u; t < C; t++) {
				const float *kt = tok(k, t);
				const float *vt = tok(v, t);
				const double b = static_cast<double>(beta[(static_cast<size_t>(t0) + t) * n_heads + h]);
				for (size_t d = 0u; d < D; d++) {
					double w = static_cast<double>(kt[d]) * std::exp(G[t * D + d]);
					double u = static_cast<double>(vt[d]);
					for (uint32_t i = 0u; i < t; i++) {
						w -= A[t * chunk + i] * Wm[i * D + d];
						u -= A[t * chunk + i] * Um[i * D + d];
					}
					Wm[t * D + d] = b * w;
					Um[t * D + d] = b * u;
				}
				/* Delta_t = U_t - S0 W_t. */
				for (size_t r = 0u; r < D; r++) {
					double sw = 0.0;
					for (size_t d = 0u; d < D; d++)
						sw += S0[r * D + d] * Wm[t * D + d];
					Dl[t * D + r] = Um[t * D + r] - sw;
				}
			}

			/* o_t = S0 (q_t e^{G_t}) + sum_{i<=t} Aq[t][i] Delta_i. */
			for (uint32_t t = 0u; t < C; t++) {
				const float *qt = tok(q, t);
				float *yt = y + (static_cast<size_t>(t0) + t) * row + h * D;
				for (size_t r = 0u; r < D; r++) {
					double o = 0.0;
					for (size_t d = 0u; d < D; d++)
						o += S0[r * D + d] * static_cast<double>(qt[d]) * std::exp(G[t * D + d]);
					for (uint32_t i = 0u; i <= t; i++)
						o += Aq[t * chunk + i] * Dl[i * D + r];
					yt[r] = static_cast<float>(o);
				}
			}

			/* S_out = S0 e^{G_C} + sum_i Delta_i (k_i e^{G_C - G_i})^T. */
			const size_t last = static_cast<size_t>(C - 1u) * D;
			for (size_t r = 0u; r < D; r++) {
				for (size_t d = 0u; d < D; d++) {
					double s = S0[r * D + d] * std::exp(G[last + d]);
					for (uint32_t i = 0u; i < C; i++)
						s += Dl[i * D + r] * static_cast<double>(tok(k, i)[d]) * std::exp(G[last + d] - G[i * D + d]);
					S[r * D + d] = static_cast<float>(s);
				}
			}
		}
	}
}

void kda_output_gate_cpu(const float *y,
			 const float *g_raw,
			 const float *norm_w,
			 float rms_eps,
			 uint32_t n_heads,
			 uint32_t head_dim,
			 float *out)
{
	const size_t D = head_dim;
	for (uint32_t h = 0u; h < n_heads; h++) {
		const float *yh = y + h * D;
		const float *gh = g_raw + h * D;
		float *oh = out + h * D;
		double ss = 0.0;
		for (size_t d = 0u; d < D; d++)
			ss += static_cast<double>(yh[d]) * static_cast<double>(yh[d]);
		const double inv = 1.0 / std::sqrt(ss / static_cast<double>(D) + static_cast<double>(rms_eps));
		for (size_t d = 0u; d < D; d++) {
			oh[d] = static_cast<float>(static_cast<double>(yh[d]) * inv * static_cast<double>(norm_w[d]) *
						   sigmoid_d(static_cast<double>(gh[d])));
		}
	}
}

/* ------------------------------------------------------------------------- */
/* DeepSeek Sparse Attention indexer                                         */
/* ------------------------------------------------------------------------- */

void dsa_layernorm_cpu(const float *x, const float *w, const float *b, float *out, uint32_t n, float eps)
{
	double mean = 0.0;
	for (uint32_t i = 0u; i < n; i++)
		mean += static_cast<double>(x[i]);
	mean /= static_cast<double>(n);
	double var = 0.0;
	for (uint32_t i = 0u; i < n; i++) {
		const double c = static_cast<double>(x[i]) - mean;
		var += c * c;
	}
	var /= static_cast<double>(n);
	const double inv = 1.0 / std::sqrt(var + static_cast<double>(eps));
	for (uint32_t i = 0u; i < n; i++) {
		out[i] = static_cast<float>((static_cast<double>(x[i]) - mean) * inv * static_cast<double>(w[i]) +
					    (b ? static_cast<double>(b[i]) : 0.0));
	}
}

void dsa_pool_block_cpu(const float *key,
			const float *gate,
			const float *ape,
			uint32_t kpool,
			uint32_t head_dim,
			float *out)
{
	for (uint32_t c = 0u; c < head_dim; c++) {
		double mx = -std::numeric_limits<double>::infinity();
		for (uint32_t j = 0u; j < kpool; j++) {
			const size_t o = static_cast<size_t>(j) * head_dim + c;
			mx = std::max(mx, static_cast<double>(gate[o]) + static_cast<double>(ape[o]));
		}
		double z = 0.0, acc = 0.0;
		for (uint32_t j = 0u; j < kpool; j++) {
			const size_t o = static_cast<size_t>(j) * head_dim + c;
			const double e = std::exp(static_cast<double>(gate[o]) + static_cast<double>(ape[o]) - mx);
			z += e;
			acc += e * static_cast<double>(key[o]);
		}
		out[c] = static_cast<float>(acc / z);
	}
}

void dsa_index_scores_cpu(const float *q_idx,
			  const float *w_idx,
			  const float *pool,
			  uint32_t n_blocks,
			  uint32_t n_heads,
			  uint32_t head_dim,
			  float *scores)
{
	for (uint32_t b = 0u; b < n_blocks; b++) {
		const float *pb = pool + static_cast<size_t>(b) * head_dim;
		double acc = 0.0;
		for (uint32_t h = 0u; h < n_heads; h++) {
			const float *qh = q_idx + static_cast<size_t>(h) * head_dim;
			double dot = 0.0;
			for (uint32_t d = 0u; d < head_dim; d++)
				dot += static_cast<double>(qh[d]) * static_cast<double>(pb[d]);
			acc += static_cast<double>(w_idx[h]) * std::max(dot, 0.0);
		}
		scores[b] = static_cast<float>(acc);
	}
}

void dsa_select_topk_cpu(const float *q_idx,
			 const float *w_idx,
			 const float *pool,
			 uint32_t seq_len,
			 const DsaIndexerParams &p,
			 int32_t *out_indices,
			 uint32_t *out_count)
{
	const uint32_t kpool       = p.kpool > 0u ? p.kpool : 1u;
	const uint32_t keep_blocks = p.topk / kpool;
	const uint32_t np          = seq_len / kpool; /* complete (pooled) blocks */

	uint32_t n = 0u;
	if (np <= keep_blocks) {
		for (uint32_t i = 0u; i < seq_len; i++)
			out_indices[n++] = static_cast<int32_t>(i);
		*out_count = n;
		return;
	}

	std::vector<float> scores(np);
	dsa_index_scores_cpu(q_idx, w_idx, pool, np, p.n_heads, p.head_dim, scores.data());
	std::vector<uint32_t> order(np);
	for (uint32_t b = 0u; b < np; b++)
		order[b] = b;
	/* Best score first, ties to the lower block. */
	std::partial_sort(order.begin(), order.begin() + keep_blocks, order.end(), [&](uint32_t a, uint32_t b) {
		return scores[a] > scores[b] || (scores[a] == scores[b] && a < b);
	});
	std::sort(order.begin(), order.begin() + keep_blocks);
	for (uint32_t i = 0u; i < keep_blocks; i++) {
		for (uint32_t j = 0u; j < kpool; j++)
			out_indices[n++] = static_cast<int32_t>(order[i] * kpool + j);
	}
	for (uint32_t i = np * kpool; i < seq_len; i++)
		out_indices[n++] = static_cast<int32_t>(i);
	*out_count = n;
}

void dsa_mla_attention_ref(const MlaParams &p,
			   uint32_t n_heads,
			   const float *q,
			   const float *latent,
			   const float *w_uk,
			   const float *w_uv,
			   const int32_t *ids,
			   uint32_t n_ids,
			   float *out)
{
	const uint32_t nope  = p.qk_nope_head_dim;
	const uint32_t rope  = p.rope_dim();
	const uint32_t dq    = nope + rope;
	const uint32_t dv    = p.v_head_dim;
	const uint32_t kvl   = p.kv_lora_rank;
	const uint32_t row   = kvl + rope;
	const double   scale = static_cast<double>(p.attn_scale);

	std::vector<double> q_abs(kvl), o_lat(kvl), score(n_ids);
	for (uint32_t h = 0u; h < n_heads; h++) {
		const float *qh = q + static_cast<size_t>(h) * dq;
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
		for (uint32_t s = 0u; s < n_ids; s++) {
			const float *c = latent + static_cast<size_t>(ids[s]) * row;
			double acc = 0.0;
			for (uint32_t j = 0u; j < kvl; j++)
				acc += q_abs[j] * static_cast<double>(c[j]);
			for (uint32_t i = 0u; i < rope; i++)
				acc += static_cast<double>(qh[nope + i]) * static_cast<double>(c[kvl + i]);
			score[s] = acc * scale;
			mx = std::max(mx, score[s]);
		}
		double z = 0.0;
		for (uint32_t s = 0u; s < n_ids; s++) {
			score[s] = std::exp(score[s] - mx);
			z += score[s];
		}

		std::fill(o_lat.begin(), o_lat.end(), 0.0);
		for (uint32_t s = 0u; s < n_ids; s++) {
			const float *c = latent + static_cast<size_t>(ids[s]) * row;
			const double wgt = score[s] / z;
			for (uint32_t j = 0u; j < kvl; j++)
				o_lat[j] += wgt * static_cast<double>(c[j]);
		}
		float *o = out + static_cast<size_t>(h) * dv;
		for (uint32_t i = 0u; i < dv; i++) {
			const float *wr = wv + static_cast<size_t>(i) * kvl;
			double acc = 0.0;
			for (uint32_t j = 0u; j < kvl; j++)
				acc += static_cast<double>(wr[j]) * o_lat[j];
			o[i] = static_cast<float>(acc);
		}
	}
}

} /* namespace cinder */
