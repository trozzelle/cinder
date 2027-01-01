/*
 * Cinder: formats/dflash2/dflash2_store.cpp
 *
 * DFlash2ModelStore safetensors loader, DFlashGroupedConv primitives, and
 * shared tensor/norm math helpers.
 */

#include "formats/dflash2/internal/dflash2_internal.h"
#include "formats/dflash2_model.h"
#include "formats/weight_materializer.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>

namespace cinder
{
using namespace cinder::dflash2_detail;

namespace dflash2_detail
{

void rmsnorm_vec(const float *x, const float *w, float *out, uint32_t n, float eps)
{
	double ss = 0.0;
	for (uint32_t i = 0u; i < n; i++) {
		const double v = static_cast<double>(x[i]);
		ss += v * v;
	}
	const float inv = 1.0f / std::sqrtf(static_cast<float>(ss / static_cast<double>(n)) + eps);
	for (uint32_t i = 0u; i < n; i++)
		out[i] = x[i] * inv * w[i];
}

void rmsnorm_rows(const float *x, const float *w, float *out, uint32_t n_rows, uint32_t d,
                  float eps)
{
	for (uint32_t r = 0u; r < n_rows; r++) {
		rmsnorm_vec(x + static_cast<size_t>(r) * d, w, out + static_cast<size_t>(r) * d, d,
		            eps);
	}
}

/* y[r][o] = bias[o] + sum_i x[r][i] * w[o][i] for raw row-major buffers; bias may be null. */
void linear_rows_raw(const float *x, const float *w, const float *bptr, uint32_t n_rows,
                     uint32_t out_dim, uint32_t in_dim, float *y)
{
	for (uint32_t r = 0u; r < n_rows; r++) {
		const float *xr = x + static_cast<size_t>(r) * in_dim;
		float *yr = y + static_cast<size_t>(r) * out_dim;
		for (uint32_t o = 0u; o < out_dim; o++) {
			const float *wo = w + static_cast<size_t>(o) * in_dim;
			double acc = bptr ? static_cast<double>(bptr[o]) : 0.0;
			for (uint32_t i = 0u; i < in_dim; i++)
				acc += static_cast<double>(xr[i]) * static_cast<double>(wo[i]);
			yr[o] = static_cast<float>(acc);
		}
	}
}

void linear_rows(const float *x, const std::vector<float> &w, const std::vector<float> *bias,
                 uint32_t n_rows, uint32_t out_dim, uint32_t in_dim, float *y)
{
	const float *bptr = (bias && bias->size() == out_dim) ? bias->data() : nullptr;
	linear_rows_raw(x, w.data(), bptr, n_rows, out_dim, in_dim, y);
}

void apply_rope_neox(float *vec, uint32_t head_dim, uint32_t pos, float theta)
{
	const uint32_t half = head_dim / 2u;
	const float fpos = static_cast<float>(pos);
	const float inv_dim = 1.0f / static_cast<float>(head_dim);
	for (uint32_t i = 0u; i < half; i++) {
		const float freq = 1.0f / std::powf(theta, 2.0f * static_cast<float>(i) * inv_dim);
		const float ang = fpos * freq;
		const float c = std::cosf(ang);
		const float s = std::sinf(ang);
		const float x0 = vec[i];
		const float x1 = vec[i + half];
		vec[i] = x0 * c - x1 * s;
		vec[i + half] = x0 * s + x1 * c;
	}
}

} /* namespace dflash2_detail */

namespace
{

int load_tensor_1d(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
                   const std::string &name, uint64_t expected_len, bool required,
                   std::vector<float> &out, std::string *err)
{
	const SafetensorsRawTensor *rt = find_safetensor_alias(raw, name);
	if (!rt) {
		if (!required) {
			out.clear();
			return 0;
		}
		set_err(err, "missing required DFlash2 tensor '" + name + "'");
		return -ENOENT;
	}
	if (rt->shape.size() != 1u || rt->shape[0] != expected_len) {
		set_err(err, "unexpected 1D shape on DFlash2 tensor '" + rt->raw_name + "'");
		return -EINVAL;
	}
	return decode_raw_safetensor_f32(*rt, out, err);
}

int load_tensor_2d(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
                   const std::string &name, uint64_t rows, uint64_t cols, bool required,
                   std::vector<float> &out, std::string *err)
{
	const SafetensorsRawTensor *rt = find_safetensor_alias(raw, name);
	if (!rt) {
		if (!required) {
			out.clear();
			return 0;
		}
		set_err(err, "missing required DFlash2 tensor '" + name + "'");
		return -ENOENT;
	}
	if (rt->shape.size() != 2u || rt->shape[0] != rows || rt->shape[1] != cols) {
		set_err(err, "unexpected 2D shape on DFlash2 tensor '" + rt->raw_name + "'");
		return -EINVAL;
	}
	return decode_raw_safetensor_f32(*rt, out, err);
}

std::string strip_alias_prefix(const std::string &raw_name)
{
	static constexpr const char *kPrefixes[] = {"model.", "draft_model."};
	for (const char *pfx : kPrefixes) {
		const size_t n = std::strlen(pfx);
		if (raw_name.compare(0u, n, pfx) == 0)
			return raw_name.substr(n);
	}
	return raw_name;
}

/*
 * Tensors of the DFlashGroupedConv wrappers and of the CandidateSelector under any spelling (canonical, legacy or
 * misnamed): the loader consumes the canonical ones, every other one is a weight it would silently drop.
 */
bool is_conv_or_selector_tensor(const std::string &raw_name)
{
	const std::string stem = strip_alias_prefix(raw_name);
	if (stem.rfind("candidate_selector.", 0u) == 0u || stem.rfind("selector.", 0u) == 0u)
		return true;
	static constexpr char kLayers[] = "layers.";
	if (stem.rfind(kLayers, 0u) != 0u)
		return false;
	const size_t after_index = stem.find('.', sizeof(kLayers) - 1u);
	return after_index != std::string::npos &&
	       stem.find("conv", after_index) != std::string::npos;
}

/*
 * One DFlashGroupedConv: base_kernel [2, taps, hidden] and kernel_projection.weight [2 * taps * groups, hidden] under
 * `module` ("layers.N.attention_conv."). Both tensors or neither; a lone one, or a wrong shape, is refused so that a
 * convolution is never silently dropped.
 */
int load_conv_pair(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
                   const std::string &module, uint64_t hidden, uint64_t taps, uint64_t groups,
                   std::vector<float> &base_out, std::vector<float> &proj_out,
                   std::set<std::string> &consumed, std::string *err)
{
	base_out.clear();
	proj_out.clear();
	const SafetensorsRawTensor *base_rt = find_safetensor_alias(raw, module + "base_kernel");
	const SafetensorsRawTensor *proj_rt =
		find_safetensor_alias(raw, module + "kernel_projection.weight");
	if (!base_rt && !proj_rt)
		return 0;
	if (!base_rt || !proj_rt) {
		set_err(err,
		        "incomplete DFlash2 conv '" + module +
		                "': base_kernel and kernel_projection.weight must both be present");
		return -EINVAL;
	}
	if (base_rt->shape.size() != 3u || base_rt->shape[0] != 2u || base_rt->shape[1] != taps ||
	    base_rt->shape[2] != hidden) {
		set_err(err, "unexpected shape on DFlash2 conv tensor '" + base_rt->raw_name +
		                     "' (expected [2, conv_kernel_size, hidden_size])");
		return -EINVAL;
	}
	if (proj_rt->shape.size() != 2u || proj_rt->shape[0] != 2u * taps * groups ||
	    proj_rt->shape[1] != hidden) {
		set_err(err, "unexpected shape on DFlash2 conv tensor '" + proj_rt->raw_name +
		                     "' (expected [2 * conv_kernel_size * hidden_size / "
		                     "conv_group_size, hidden_size])");
		return -EINVAL;
	}
	int rc = decode_raw_safetensor_f32(*base_rt, base_out, err);
	if (rc == 0)
		rc = decode_raw_safetensor_f32(*proj_rt, proj_out, err);
	if (rc != 0) {
		base_out.clear();
		proj_out.clear();
		return rc;
	}
	consumed.insert(base_rt->raw_name);
	consumed.insert(proj_rt->raw_name);
	return 0;
}

} /* namespace */

void dflash2_conv_coefficients(const float *x_in, uint32_t rows, uint32_t hidden, uint32_t taps,
                               uint32_t groups, const float *kernel_proj_w, float *coeffs)
{
	linear_rows_raw(x_in, kernel_proj_w, nullptr, rows, 2u * taps * groups, hidden, coeffs);
}

void dflash2_conv_apply(const float *x, uint32_t rows, uint32_t hidden, uint32_t group_size,
                        uint32_t taps, const float *base_kernel, const float *coeffs, uint32_t side,
                        float *out)
{
	const uint32_t groups = (hidden + group_size - 1u) / group_size;
	const size_t row_coeff = static_cast<size_t>(2u) * taps * groups;
	const float *base = base_kernel + static_cast<size_t>(side) * taps * hidden;
	for (uint32_t t = 0u; t < rows; t++) {
		const float *ct = coeffs + static_cast<size_t>(t) * row_coeff +
		                  static_cast<size_t>(side) * taps * groups;
		const uint32_t n_tap =
			std::min(taps, t + 1u); /* taps never cross the block start */
		for (uint32_t c = 0u; c < hidden; c++) {
			const uint32_t g = c / group_size;
			double acc = 0.0;
			for (uint32_t k = 0u; k < n_tap; k++) {
				const double kernel =
					static_cast<double>(
						base[static_cast<size_t>(k) * hidden + c]) +
					static_cast<double>(
						ct[static_cast<size_t>(k) * groups + g]);
				acc += kernel * static_cast<double>(
							x[static_cast<size_t>(t - k) * hidden + c]);
			}
			out[static_cast<size_t>(t) * hidden + c] = static_cast<float>(acc);
		}
	}
}

int DFlash2ModelStore::open(const std::string &path, std::string *err)
{
	close();
	int rc = archive_.open_raw(path, err);
	if (rc != 0)
		return rc;

	rc = parse_dflash2_config_json(archive_.config_json(), cfg_, err);
	if (rc != 0) {
		close();
		return rc;
	}

	const auto &raw = archive_.raw_tensors();
	const uint64_t H = cfg_.hidden_size;
	const uint64_t I = cfg_.intermediate_size;
	const uint64_t q_dim = static_cast<uint64_t>(cfg_.num_attn_heads) * cfg_.head_dim;
	const uint64_t kv_dim = static_cast<uint64_t>(cfg_.num_kv_heads) * cfg_.head_dim;
	const uint64_t n_taps = cfg_.target_layer_ids.size();

	const SafetensorsRawTensor *fc_rt = find_safetensor_alias(raw, "fc.weight");
	if (!fc_rt) {
		set_err(err, "missing required DFlash2 tensor 'fc.weight'");
		close();
		return -ENOENT;
	}
	if (fc_rt->shape.size() != 2u || fc_rt->shape[0] != H || fc_rt->shape[1] == 0u ||
	    (fc_rt->shape[1] % n_taps) != 0u) {
		set_err(err, "invalid shape on DFlash2 'fc.weight'");
		close();
		return -EINVAL;
	}
	const uint64_t thid = fc_rt->shape[1] / n_taps;
	if (cfg_.target_hidden_size != 0u && cfg_.target_hidden_size != thid) {
		set_err(err, "DFlash2 fc.weight in_features mismatches config target_hidden_size");
		close();
		return -EINVAL;
	}
	if (thid > std::numeric_limits<uint32_t>::max()) {
		set_err(err, "DFlash2 target_hidden_size overflow");
		close();
		return -EINVAL;
	}
	weights_.target_hidden_size = static_cast<uint32_t>(thid);
	cfg_.target_hidden_size = static_cast<uint32_t>(thid);

	if ((rc = decode_raw_safetensor_f32(*fc_rt, weights_.fc_w, err)) != 0 ||
	    (rc = load_tensor_1d(raw, "fc.bias", H, false, weights_.fc_b, err)) != 0 ||
	    (rc = load_tensor_1d(raw, "hidden_norm.weight", H, true, weights_.hidden_norm_w,
	                         err)) != 0 ||
	    (rc = load_tensor_1d(raw, "norm.weight", H, true, weights_.norm_w, err)) != 0) {
		close();
		return rc;
	}

	/* Optional embed_tokens / lm_head */
	if (const SafetensorsRawTensor *emb_rt =
	            find_safetensor_alias(raw, "embed_tokens.weight")) {
		if (emb_rt->shape.size() != 2u || emb_rt->shape[1] != H || emb_rt->shape[0] == 0u ||
		    emb_rt->shape[0] > kMaxDFlash2Vocab) {
			set_err(err, "invalid shape on DFlash2 'embed_tokens.weight'");
			close();
			return -EINVAL;
		}
		if (cfg_.vocab_size != 0u && cfg_.vocab_size != emb_rt->shape[0]) {
			set_err(err, "DFlash2 embed_tokens.weight rows mismatch vocab_size");
			close();
			return -EINVAL;
		}
		cfg_.vocab_size = static_cast<uint32_t>(emb_rt->shape[0]);
		if ((rc = decode_raw_safetensor_f32(*emb_rt, weights_.embed_tokens_w, err)) != 0) {
			close();
			return rc;
		}
	}
	if (const SafetensorsRawTensor *hd_rt = find_safetensor_alias(raw, "lm_head.weight")) {
		if (hd_rt->shape.size() != 2u || hd_rt->shape[1] != H || hd_rt->shape[0] == 0u ||
		    hd_rt->shape[0] > kMaxDFlash2Vocab) {
			set_err(err, "invalid shape on DFlash2 'lm_head.weight'");
			close();
			return -EINVAL;
		}
		if (cfg_.vocab_size != 0u && cfg_.vocab_size != hd_rt->shape[0]) {
			set_err(err, "DFlash2 lm_head.weight rows mismatch vocab_size");
			close();
			return -EINVAL;
		}
		cfg_.vocab_size = static_cast<uint32_t>(hd_rt->shape[0]);
		if ((rc = decode_raw_safetensor_f32(*hd_rt, weights_.lm_head_w, err)) != 0) {
			close();
			return rc;
		}
	}

	/* Layers */
	const uint64_t conv_taps = cfg_.conv_kernel_size;
	const uint64_t conv_groups = cfg_.conv_groups();
	std::set<std::string>
		consumed; /* conv / selector tensors the loader took; see the scan below */
	weights_.layers.resize(cfg_.num_hidden_layers);
	for (uint32_t l = 0u; l < cfg_.num_hidden_layers; l++) {
		const std::string pfx = "layers." + std::to_string(l) + ".";
		DFlash2LayerWeights &lw = weights_.layers[l];

		if ((rc = load_tensor_1d(raw, pfx + "input_layernorm.weight", H, true,
		                         lw.input_layernorm_w, err)) != 0 ||
		    (rc = load_tensor_1d(raw, pfx + "post_attention_layernorm.weight", H, true,
		                         lw.post_attention_layernorm_w, err)) != 0 ||
		    (rc = load_tensor_2d(raw, pfx + "self_attn.q_proj.weight", q_dim, H, true,
		                         lw.q_proj_w, err)) != 0 ||
		    (rc = load_tensor_2d(raw, pfx + "self_attn.k_proj.weight", kv_dim, H, true,
		                         lw.k_proj_w, err)) != 0 ||
		    (rc = load_tensor_2d(raw, pfx + "self_attn.v_proj.weight", kv_dim, H, true,
		                         lw.v_proj_w, err)) != 0 ||
		    (rc = load_tensor_2d(raw, pfx + "self_attn.o_proj.weight", H, q_dim, true,
		                         lw.o_proj_w, err)) != 0 ||
		    (rc = load_tensor_1d(raw, pfx + "self_attn.q_proj.bias", q_dim, false,
		                         lw.q_bias, err)) != 0 ||
		    (rc = load_tensor_1d(raw, pfx + "self_attn.k_proj.bias", kv_dim, false,
		                         lw.k_bias, err)) != 0 ||
		    (rc = load_tensor_1d(raw, pfx + "self_attn.v_proj.bias", kv_dim, false,
		                         lw.v_bias, err)) != 0 ||
		    (rc = load_tensor_1d(raw, pfx + "self_attn.o_proj.bias", H, false, lw.o_bias,
		                         err)) != 0 ||
		    (rc = load_tensor_1d(raw, pfx + "self_attn.q_norm.weight", cfg_.head_dim, false,
		                         lw.q_norm_w, err)) != 0 ||
		    (rc = load_tensor_1d(raw, pfx + "self_attn.k_norm.weight", cfg_.head_dim, false,
		                         lw.k_norm_w, err)) != 0 ||
		    (rc = load_tensor_2d(raw, pfx + "mlp.gate_proj.weight", I, H, true,
		                         lw.gate_proj_w, err)) != 0 ||
		    (rc = load_tensor_2d(raw, pfx + "mlp.up_proj.weight", I, H, true, lw.up_proj_w,
		                         err)) != 0 ||
		    (rc = load_tensor_2d(raw, pfx + "mlp.down_proj.weight", H, I, true,
		                         lw.down_proj_w, err)) != 0) {
			close();
			return rc;
		}

		/* Optional DFlashGroupedConv around attention and MLP: base_kernel + kernel_projection pairs */
		if ((rc = load_conv_pair(raw, pfx + "attention_conv.", H, conv_taps, conv_groups,
		                         lw.attn_conv_base_kernel, lw.attn_conv_kernel_proj_w,
		                         consumed, err)) != 0 ||
		    (rc = load_conv_pair(raw, pfx + "mlp_conv.", H, conv_taps, conv_groups,
		                         lw.mlp_conv_base_kernel, lw.mlp_conv_kernel_proj_w,
		                         consumed, err)) != 0) {
			close();
			return rc;
		}
	}

	/* Optional rank-R CandidateSelector: all three tensors or none */
	const SafetensorsRawTensor *sel_hp =
		find_safetensor_alias(raw, "candidate_selector.hidden_projection.weight");
	const SafetensorsRawTensor *sel_pr =
		find_safetensor_alias(raw, "candidate_selector.predecessor_codebook");
	const SafetensorsRawTensor *sel_su =
		find_safetensor_alias(raw, "candidate_selector.successor_codebook");

	if (sel_hp || sel_pr || sel_su) {
		if (!sel_hp || !sel_pr || !sel_su || cfg_.selector_rank == 0u) {
			set_err(err, "incomplete DFlash2 selector weights");
			close();
			return -EINVAL;
		}
		if (sel_hp->shape.size() != 2u || sel_hp->shape[0] != cfg_.selector_rank ||
		    sel_hp->shape[1] != H || sel_pr->shape.size() != 2u ||
		    sel_pr->shape[1] != cfg_.selector_rank || sel_pr->shape[0] == 0u ||
		    sel_pr->shape[0] > kMaxDFlash2Vocab || sel_su->shape.size() != 2u ||
		    sel_su->shape[1] != cfg_.selector_rank ||
		    sel_su->shape[0] != sel_pr->shape[0]) {
			set_err(err, "shape mismatch in DFlash2 selector weights");
			close();
			return -EINVAL;
		}
		if (cfg_.vocab_size != 0u && cfg_.vocab_size != sel_pr->shape[0]) {
			set_err(err, "DFlash2 selector codebook rows mismatch vocab_size");
			close();
			return -EINVAL;
		}
		cfg_.vocab_size = static_cast<uint32_t>(sel_pr->shape[0]);
		if ((rc = decode_raw_safetensor_f32(*sel_hp, weights_.selector.hidden_projection_w,
		                                    err)) != 0 ||
		    (rc = decode_raw_safetensor_f32(*sel_pr, weights_.selector.predecessor_codebook,
		                                    err)) != 0 ||
		    (rc = decode_raw_safetensor_f32(*sel_su, weights_.selector.successor_codebook,
		                                    err)) != 0) {
			close();
			return rc;
		}
		weights_.has_selector = true;
		consumed.insert(sel_hp->raw_name);
		consumed.insert(sel_pr->raw_name);
		consumed.insert(sel_su->raw_name);
	}

	/*
	 * Every conv / selector tensor of the archive must have been consumed above. One published under any other name,
	 * layer index or prefix would be dropped without a trace and the drafter would silently compute something else.
	 */
	for (const auto &kv : raw) {
		if (is_conv_or_selector_tensor(kv.first) && consumed.count(kv.first) == 0u) {
			set_err(err, "unexpected DFlash2 conv / selector tensor '" + kv.first +
			                     "' (expected "
			                     "layers.N.{attention_conv,mlp_conv}.{base_kernel,"
			                     "kernel_projection.weight} "
			                     "within num_hidden_layers, or "
			                     "candidate_selector.{hidden_projection.weight,"
			                     "predecessor_codebook,successor_codebook}, without "
			                     "duplicates)");
			close();
			return -EINVAL;
		}
	}

	if (cfg_.vocab_size != 0u && static_cast<uint64_t>(cfg_.mask_token_id) >= cfg_.vocab_size) {
		set_err(err, "DFlash2 mask_token_id must be < vocab_size");
		close();
		return -EINVAL;
	}

	loaded_ = true;
	return 0;
}

void DFlash2ModelStore::close()
{
	archive_.close();
	cfg_ = DFlash2Config{};
	weights_ = DFlash2Weights{};
	loaded_ = false;
}

} /* namespace cinder */
