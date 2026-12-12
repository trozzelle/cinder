/*
 * Cinder: engine/dflash2_model.cpp
 *
 * DFlash2DraftModel config parser, SafetensorsHfArchive-backed loader, and
 * single-pass CPU reference runner following modeling_dflash2.py (target tap
 * projection, a linear two-sided DFlashGroupedConv around every attention and
 * MLP sublayer, sliding-window GQA layers with KV rollback, and the
 * anchor-seeded greedy CandidateSelector walk).
 */

#include "dflash2_model.h"
#include "ggml_dequant.h"
#include "hf_config.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <set>
#include <sys/stat.h>

namespace cinder {
namespace {

constexpr uint32_t kMaxDFlash2Layers = 4096u;
constexpr uint64_t kMaxDFlash2Vocab  = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());

bool checked_mul(size_t a, size_t b, size_t &out)
{
	return !__builtin_mul_overflow(a, b, &out);
}

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool get_u32_multi(const JsonValue *primary,
		   const JsonValue *secondary,
		   const JsonValue *tertiary,
		   const char *key,
		   uint32_t &out,
		   bool &found)
{
	const JsonValue *cands[3] = {primary, secondary, tertiary};
	for (const JsonValue *c : cands) {
		if (!c || !c->is_object())
			continue;
		const JsonValue *v = c->find(key);
		if (!v || v->is_null())
			continue;
		found = true;
		if (!v->is_int())
			return false;
		const int64_t x = v->as_int(-1);
		if (x < 0 || x > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()))
			return false;
		out = static_cast<uint32_t>(x);
		return true;
	}
	found = false;
	return true;
}

bool get_f32_multi(const JsonValue *primary,
		   const JsonValue *secondary,
		   const char *key,
		   float &out,
		   bool &found)
{
	const JsonValue *cands[2] = {primary, secondary};
	for (const JsonValue *c : cands) {
		if (!c || !c->is_object())
			continue;
		const JsonValue *v = c->find(key);
		if (!v || v->is_null())
			continue;
		found = true;
		if (!v->is_number())
			return false;
		out = static_cast<float>(v->as_double(0.0));
		return std::isfinite(out);
	}
	found = false;
	return true;
}

const SafetensorsRawTensor *find_tensor_alias(
	const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
	const std::string &stem)
{
	static constexpr const char *kPrefixes[] = {"", "model.", "draft_model."};
	for (const char *pfx : kPrefixes) {
		auto it = raw.find(std::string(pfx) + stem);
		if (it != raw.end())
			return &it->second;
	}
	return nullptr;
}

int decode_raw_tensor_f32(const SafetensorsRawTensor &rt,
			  std::vector<float> &out,
			  std::string *err)
{
	uint64_t nelem64 = 1u;
	for (uint64_t d : rt.shape) {
		if (__builtin_mul_overflow(nelem64, d, &nelem64)) {
			set_err(err, "tensor element count overflow on '" + rt.raw_name + "'");
			return -EINVAL;
		}
	}
	if (nelem64 > std::numeric_limits<size_t>::max() / sizeof(float)) {
		set_err(err, "tensor size overflow on '" + rt.raw_name + "'");
		return -EINVAL;
	}
	const size_t n = static_cast<size_t>(nelem64);
	out.resize(n);

	if (rt.dtype == PlaneDtype::F32) {
		if (rt.nbytes != n * 4u) {
			set_err(err, "F32 byte mismatch on '" + rt.raw_name + "'");
			return -EINVAL;
		}
		if (n > 0u)
			std::memcpy(out.data(), rt.data, n * 4u);
		return 0;
	}
	if (rt.dtype == PlaneDtype::F16) {
		if (rt.nbytes != n * 2u) {
			set_err(err, "F16 byte mismatch on '" + rt.raw_name + "'");
			return -EINVAL;
		}
		for (size_t i = 0u; i < n; i++)
			out[i] = f16_to_f32(read_u16_le(rt.data + i * 2u));
		return 0;
	}
	if (rt.dtype == PlaneDtype::BF16) {
		if (rt.nbytes != n * 2u) {
			set_err(err, "BF16 byte mismatch on '" + rt.raw_name + "'");
			return -EINVAL;
		}
		for (size_t i = 0u; i < n; i++)
			out[i] = bf16_to_f32(read_u16_le(rt.data + i * 2u));
		return 0;
	}

	set_err(err, "unsupported tensor dtype on '" + rt.raw_name + "' (expected F32/F16/BF16)");
	return -ENOTSUP;
}

int load_tensor_1d(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
		   const std::string &name,
		   uint64_t expected_len,
		   bool required,
		   std::vector<float> &out,
		   std::string *err)
{
	const SafetensorsRawTensor *rt = find_tensor_alias(raw, name);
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
	return decode_raw_tensor_f32(*rt, out, err);
}

int load_tensor_2d(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
		   const std::string &name,
		   uint64_t rows,
		   uint64_t cols,
		   bool required,
		   std::vector<float> &out,
		   std::string *err)
{
	const SafetensorsRawTensor *rt = find_tensor_alias(raw, name);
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
	return decode_raw_tensor_f32(*rt, out, err);
}

inline float silu_f32(float x)
{
	return x / (1.0f + std::expf(-x));
}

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

void rmsnorm_rows(const float *x,
		  const float *w,
		  float *out,
		  uint32_t n_rows,
		  uint32_t d,
		  float eps)
{
	for (uint32_t r = 0u; r < n_rows; r++) {
		rmsnorm_vec(x + static_cast<size_t>(r) * d, w,
			    out + static_cast<size_t>(r) * d, d, eps);
	}
}

/* y[r][o] = bias[o] + sum_i x[r][i] * w[o][i] for raw row-major buffers; bias may be null. */
void linear_rows_raw(const float *x,
		     const float *w,
		     const float *bptr,
		     uint32_t n_rows,
		     uint32_t out_dim,
		     uint32_t in_dim,
		     float *y)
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

void linear_rows(const float *x,
		 const std::vector<float> &w,
		 const std::vector<float> *bias,
		 uint32_t n_rows,
		 uint32_t out_dim,
		 uint32_t in_dim,
		 float *y)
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
		const float ang  = fpos * freq;
		const float c    = std::cosf(ang);
		const float s    = std::sinf(ang);
		const float x0   = vec[i];
		const float x1   = vec[i + half];
		vec[i]        = x0 * c - x1 * s;
		vec[i + half] = x0 * s + x1 * c;
	}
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
	return after_index != std::string::npos && stem.find("conv", after_index) != std::string::npos;
}

/*
 * One DFlashGroupedConv: base_kernel [2, taps, hidden] and kernel_projection.weight [2 * taps * groups, hidden] under
 * `module` ("layers.N.attention_conv."). Both tensors or neither; a lone one, or a wrong shape, is refused so that a
 * convolution is never silently dropped.
 */
int load_conv_pair(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
		   const std::string &module,
		   uint64_t hidden,
		   uint64_t taps,
		   uint64_t groups,
		   std::vector<float> &base_out,
		   std::vector<float> &proj_out,
		   std::set<std::string> &consumed,
		   std::string *err)
{
	base_out.clear();
	proj_out.clear();
	const SafetensorsRawTensor *base_rt = find_tensor_alias(raw, module + "base_kernel");
	const SafetensorsRawTensor *proj_rt = find_tensor_alias(raw, module + "kernel_projection.weight");
	if (!base_rt && !proj_rt)
		return 0;
	if (!base_rt || !proj_rt) {
		set_err(err, "incomplete DFlash2 conv '" + module +
				     "': base_kernel and kernel_projection.weight must both be present");
		return -EINVAL;
	}
	if (base_rt->shape.size() != 3u || base_rt->shape[0] != 2u || base_rt->shape[1] != taps ||
	    base_rt->shape[2] != hidden) {
		set_err(err, "unexpected shape on DFlash2 conv tensor '" + base_rt->raw_name +
				     "' (expected [2, conv_kernel_size, hidden_size])");
		return -EINVAL;
	}
	if (proj_rt->shape.size() != 2u || proj_rt->shape[0] != 2u * taps * groups || proj_rt->shape[1] != hidden) {
		set_err(err, "unexpected shape on DFlash2 conv tensor '" + proj_rt->raw_name +
				     "' (expected [2 * conv_kernel_size * hidden_size / conv_group_size, hidden_size])");
		return -EINVAL;
	}
	int rc = decode_raw_tensor_f32(*base_rt, base_out, err);
	if (rc == 0)
		rc = decode_raw_tensor_f32(*proj_rt, proj_out, err);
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

void dflash2_conv_coefficients(const float *x_in,
			       uint32_t rows,
			       uint32_t hidden,
			       uint32_t taps,
			       uint32_t groups,
			       const float *kernel_proj_w,
			       float *coeffs)
{
	linear_rows_raw(x_in, kernel_proj_w, nullptr, rows, 2u * taps * groups, hidden, coeffs);
}

void dflash2_conv_apply(const float *x,
			uint32_t rows,
			uint32_t hidden,
			uint32_t group_size,
			uint32_t taps,
			const float *base_kernel,
			const float *coeffs,
			uint32_t side,
			float *out)
{
	const uint32_t groups    = (hidden + group_size - 1u) / group_size;
	const size_t   row_coeff = static_cast<size_t>(2u) * taps * groups;
	const float   *base      = base_kernel + static_cast<size_t>(side) * taps * hidden;
	for (uint32_t t = 0u; t < rows; t++) {
		const float   *ct    = coeffs + static_cast<size_t>(t) * row_coeff + static_cast<size_t>(side) * taps * groups;
		const uint32_t n_tap = std::min(taps, t + 1u); /* taps never cross the block start */
		for (uint32_t c = 0u; c < hidden; c++) {
			const uint32_t g   = c / group_size;
			double         acc = 0.0;
			for (uint32_t k = 0u; k < n_tap; k++) {
				const double kernel = static_cast<double>(base[static_cast<size_t>(k) * hidden + c]) +
						      static_cast<double>(ct[static_cast<size_t>(k) * groups + g]);
				acc += kernel * static_cast<double>(x[static_cast<size_t>(t - k) * hidden + c]);
			}
			out[static_cast<size_t>(t) * hidden + c] = static_cast<float>(acc);
		}
	}
}

int parse_dflash2_config_json(const JsonValue &root,
			      DFlash2Config &out,
			      std::string *err)
{
	out = DFlash2Config{};
	if (!root.is_object()) {
		set_err(err, "DFlash2 config.json root must be a JSON object");
		return -EINVAL;
	}

	if (const JsonValue *arch = root.find("architectures"); arch && !arch->is_null()) {
		if (!arch->is_array() || arch->as_array().empty()) {
			set_err(err, "DFlash2 config.json architectures must be a non-empty array");
			return -EINVAL;
		}
		bool ok_arch = false;
		for (const JsonValue &el : arch->as_array()) {
			if (!el.is_string()) {
				set_err(err, "DFlash2 architectures entries must be strings");
				return -EINVAL;
			}
			if (el.as_string() == "DFlash2DraftModel")
				ok_arch = true;
		}
		if (!ok_arch) {
			set_err(err, "unsupported architectures for DFlash2 loader (expected DFlash2DraftModel)");
			return -ENOTSUP;
		}
	}

	const JsonValue *tc = root.find("text_config");
	if (tc && !tc->is_object()) {
		set_err(err, "DFlash2 text_config must be an object");
		return -EINVAL;
	}
	const JsonValue *dc = root.find("dflash_config");
	if (dc && !dc->is_object()) {
		set_err(err, "DFlash2 dflash_config must be an object");
		return -EINVAL;
	}
	if (!dc && tc) {
		if (const JsonValue *tdc = tc->find("dflash_config"); tdc && tdc->is_object())
			dc = tdc;
	}

	bool found = false;
	if (!get_u32_multi(tc, &root, nullptr, "hidden_size", out.hidden_size, found) ||
	    !found || out.hidden_size == 0u) {
		set_err(err, "DFlash2 config missing or invalid hidden_size");
		return -EINVAL;
	}
	if (!get_u32_multi(tc, &root, nullptr, "intermediate_size", out.intermediate_size, found) ||
	    !found || out.intermediate_size == 0u) {
		set_err(err, "DFlash2 config missing or invalid intermediate_size");
		return -EINVAL;
	}
	if (!get_u32_multi(tc, &root, nullptr, "num_hidden_layers", out.num_hidden_layers, found) ||
	    !found || out.num_hidden_layers == 0u || out.num_hidden_layers > kMaxDFlash2Layers) {
		set_err(err, "DFlash2 config missing or invalid num_hidden_layers");
		return -EINVAL;
	}
	if (!get_u32_multi(tc, &root, nullptr, "num_attention_heads", out.num_attn_heads, found) ||
	    !found || out.num_attn_heads == 0u) {
		set_err(err, "DFlash2 config missing or invalid num_attention_heads");
		return -EINVAL;
	}

	if (!get_u32_multi(tc, &root, nullptr, "num_key_value_heads", out.num_kv_heads, found)) {
		set_err(err, "DFlash2 config invalid num_key_value_heads");
		return -EINVAL;
	}
	if (!found)
		out.num_kv_heads = out.num_attn_heads;
	if (out.num_kv_heads == 0u || (out.num_attn_heads % out.num_kv_heads) != 0u) {
		set_err(err, "DFlash2 num_key_value_heads must divide num_attention_heads");
		return -EINVAL;
	}

	if (!get_u32_multi(tc, &root, nullptr, "head_dim", out.head_dim, found)) {
		set_err(err, "DFlash2 config invalid head_dim");
		return -EINVAL;
	}
	if (!found) {
		if ((out.hidden_size % out.num_attn_heads) != 0u) {
			set_err(err, "DFlash2 hidden_size must be divisible by num_attention_heads");
			return -EINVAL;
		}
		out.head_dim = out.hidden_size / out.num_attn_heads;
	}
	if (out.head_dim == 0u || (out.head_dim % 2u) != 0u) {
		set_err(err, "DFlash2 head_dim must be positive and even");
		return -EINVAL;
	}

	if (!get_u32_multi(tc, &root, dc, "sliding_window", out.sliding_window, found) ||
	    out.sliding_window == 0u) {
		set_err(err, "DFlash2 config invalid sliding_window");
		return -EINVAL;
	}

	if (!get_u32_multi(dc, tc, &root, "block_size", out.block_size, found) ||
	    out.block_size < 2u) {
		set_err(err, "DFlash2 config invalid block_size (must be >= 2)");
		return -EINVAL;
	}

	/* dflash_config fields (with top-level / text_config fallback) */
	{
		const JsonValue *mt_val = dc ? dc->find("mask_token_id") : nullptr;
		if (!mt_val && tc)
			mt_val = tc->find("mask_token_id");
		if (!mt_val)
			mt_val = root.find("mask_token_id");
		if (!mt_val || !mt_val->is_int()) {
			set_err(err, "DFlash2 config missing or non-integer mask_token_id");
			return -EINVAL;
		}
		const int64_t mt = mt_val->as_int(-1);
		if (mt < 0 || mt > std::numeric_limits<int32_t>::max()) {
			set_err(err, "DFlash2 config invalid mask_token_id");
			return -EINVAL;
		}
		out.mask_token_id = static_cast<int32_t>(mt);
	}

	{
		const JsonValue *tl = dc ? dc->find("target_layer_ids") : nullptr;
		if (!tl && tc)
			tl = tc->find("target_layer_ids");
		if (!tl)
			tl = root.find("target_layer_ids");
		if (!tl || !tl->is_array() || tl->as_array().empty()) {
			set_err(err, "DFlash2 config missing or empty target_layer_ids");
			return -EINVAL;
		}
		std::set<uint32_t> seen_layers;
		for (const JsonValue &el : tl->as_array()) {
			if (!el.is_int()) {
				set_err(err, "DFlash2 target_layer_ids entries must be integers");
				return -EINVAL;
			}
			const int64_t lv = el.as_int(-1);
			if (lv < 0 || lv > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
				set_err(err, "DFlash2 target_layer_ids entry out of range");
				return -EINVAL;
			}
			const uint32_t lid = static_cast<uint32_t>(lv);
			if (!seen_layers.insert(lid).second) {
				set_err(err, "DFlash2 target_layer_ids contains duplicate layer ID");
				return -EINVAL;
			}
			out.target_layer_ids.push_back(lid);
		}
	}

	if (!get_u32_multi(dc, tc, &root, "conv_kernel_size", out.conv_kernel_size, found) ||
	    out.conv_kernel_size == 0u) {
		set_err(err, "DFlash2 config invalid conv_kernel_size");
		return -EINVAL;
	}

	bool conv_group_explicit = false;
	if (!get_u32_multi(dc, tc, &root, "conv_group_size", out.conv_group_size, conv_group_explicit) ||
	    out.conv_group_size == 0u) {
		set_err(err, "DFlash2 config invalid conv_group_size");
		return -EINVAL;
	}
	if (conv_group_explicit) {
		if ((out.hidden_size % out.conv_group_size) != 0u) {
			set_err(err, "DFlash2 conv_group_size must divide hidden_size");
			return -EINVAL;
		}
	} else if ((out.hidden_size % out.conv_group_size) != 0u) {
		out.conv_group_size = std::gcd(out.hidden_size, out.conv_group_size);
		if (out.conv_group_size == 0u)
			out.conv_group_size = out.hidden_size;
	}
	if (out.conv_kernel_size > out.block_size) {
		set_err(err, "DFlash2 conv_kernel_size must not exceed block_size");
		return -EINVAL;
	}

	if (!get_u32_multi(dc, tc, &root, "selector_rank", out.selector_rank, found)) {
		set_err(err, "DFlash2 config invalid selector_rank");
		return -EINVAL;
	}
	if (!get_u32_multi(dc, tc, &root, "selector_top_k", out.selector_top_k, found) ||
	    out.selector_top_k == 0u) {
		set_err(err, "DFlash2 config invalid selector_top_k");
		return -EINVAL;
	}

	/* Block attention mask: dflash_config.causal wins over the HF-style is_causal of text_config / the top level. */
	bool is_causal_explicit = false;
	{
		const JsonValue *cv = dc ? dc->find("causal") : nullptr;
		if (!cv || cv->is_null())
			cv = tc ? tc->find("is_causal") : nullptr;
		if (!cv || cv->is_null())
			cv = root.find("is_causal");
		if (cv && !cv->is_null()) {
			if (!cv->is_bool()) {
				set_err(err, "DFlash2 config causal / is_causal must be a boolean");
				return -EINVAL;
			}
			out.is_causal      = cv->as_bool();
			is_causal_explicit = true;
		}
	}

	/*
	 * Upstream DFlash2 config knobs this runtime does not implement. Each one is accepted only at its neutral value
	 * (absent, null, or the identity of the transform) in dflash_config, text_config and the top level, so a
	 * checkpoint that relies on one is refused rather than silently drafted wrongly.
	 */
	bool has_sliding_layer_types = false;
	{
		const JsonValue *scopes[3] = {dc, tc, &root};
		auto unsupported = [&](const char *key, const char *neutral) {
			set_err(err, std::string("DFlash2 config ") + key + " is not supported by this runtime (only " + neutral +
					     " is)");
			return -ENOTSUP;
		};
		auto is_num = [](const JsonValue *sc, const char *key, double neutral) {
			const JsonValue *v = sc->find(key);
			return !v || v->is_null() || (v->is_number() && std::fabs(v->as_double(0.0) - neutral) <= 1e-6);
		};
		auto is_bool_val = [](const JsonValue *sc, const char *key, bool neutral) {
			const JsonValue *v = sc->find(key);
			return !v || v->is_null() || (v->is_bool() && v->as_bool() == neutral);
		};
		auto is_str_val = [](const JsonValue *sc, const char *key, const char *neutral) {
			const JsonValue *v = sc->find(key);
			return !v || v->is_null() || (v->is_string() && v->as_string() == neutral);
		};
		for (const JsonValue *sc : scopes) {
			if (!sc || !sc->is_object())
				continue;
			if (!is_num(sc, "output_multiplier", 1.0))
				return unsupported("output_multiplier", "1.0");
			if (!is_num(sc, "final_logit_softcapping", 0.0))
				return unsupported("final_logit_softcapping", "null or 0");
			if (!is_bool_val(sc, "attention_sink_bias", false))
				return unsupported("attention_sink_bias", "false");
			if (!is_num(sc, "attention_value_scale", 1.0))
				return unsupported("attention_value_scale", "null or 1.0");
			if (!is_bool_val(sc, "use_gemma_norm", false))
				return unsupported("use_gemma_norm", "false");
			if (!is_bool_val(sc, "rope_is_neox_style", true))
				return unsupported("rope_is_neox_style", "true");
			if (!is_bool_val(sc, "is_neox_style", true))
				return unsupported("is_neox_style", "true");
			if (!is_num(sc, "partial_rotary_factor", 1.0))
				return unsupported("partial_rotary_factor", "1.0");
			if (!is_str_val(sc, "projector_type", "linear"))
				return unsupported("projector_type", "null or \"linear\"");
			for (const char *rk : {"rope_scaling", "rope_parameters"}) {
				const JsonValue *ro = sc->find(rk);
				if (!ro || ro->is_null())
					continue;
				if (!ro->is_object()) {
					set_err(err, std::string("DFlash2 config ") + rk + " must be an object");
					return -EINVAL;
				}
				if (!is_num(ro, "partial_rotary_factor", 1.0))
					return unsupported("partial_rotary_factor", "1.0");
				if (!is_str_val(ro, "rope_type", "default"))
					return unsupported("rope_type", "null or \"default\"");
				if (!is_str_val(ro, "type", "default"))
					return unsupported("rope_scaling.type", "null or \"default\"");
				if (!is_bool_val(ro, "use_fope", false))
					return unsupported("use_fope", "false");
				if (!is_num(ro, "rope_dim", static_cast<double>(out.head_dim)))
					return unsupported("rope_dim", "null or head_dim");
			}
			/* sliding_window == 0 (full attention) is refused above, so only sliding layers are valid. */
			if (const JsonValue *lt = sc->find("layer_types"); lt && !lt->is_null()) {
				if (!lt->is_array()) {
					set_err(err, "DFlash2 config layer_types must be an array");
					return -EINVAL;
				}
				if (lt->as_array().size() != out.num_hidden_layers)
					return unsupported("layer_types", "one sliding_attention entry per layer");
				for (const JsonValue &el : lt->as_array()) {
					if (!el.is_string() || el.as_string() != "sliding_attention")
						return unsupported("layer_types", "sliding_attention for every layer");
				}
				has_sliding_layer_types = true;
			}
		}
	}
	/* Upstream sliding_attention layers default to causal when causal / is_causal is omitted. */
	if (!is_causal_explicit && has_sliding_layer_types)
		out.is_causal = true;

	if (!get_f32_multi(tc, &root, "rms_norm_eps", out.rms_eps, found) ||
	    out.rms_eps <= 0.0f) {
		set_err(err, "DFlash2 config invalid rms_norm_eps");
		return -EINVAL;
	}

	if (!get_f32_multi(tc, &root, "rope_theta", out.rope_theta, found)) {
		set_err(err, "DFlash2 config invalid rope_theta");
		return -EINVAL;
	}
	const JsonValue *rp = tc ? tc->find("rope_parameters") : nullptr;
	if (!rp || rp->is_null())
		rp = root.find("rope_parameters");
	if (rp && !rp->is_null()) {
		if (!rp->is_object()) {
			set_err(err, "DFlash2 config rope_parameters must be an object");
			return -EINVAL;
		}
		bool rp_found = false;
		if (!get_f32_multi(rp, nullptr, "rope_theta", out.rope_theta, rp_found)) {
			set_err(err, "DFlash2 config invalid rope_parameters.rope_theta");
			return -EINVAL;
		}
	}
	if (out.rope_theta <= 0.0f || !std::isfinite(out.rope_theta)) {
		set_err(err, "DFlash2 config rope_theta must be positive and finite");
		return -EINVAL;
	}

	if (!get_u32_multi(tc, &root, nullptr, "vocab_size", out.vocab_size, found) ||
	    (found && (out.vocab_size == 0u ||
		       out.vocab_size > kMaxDFlash2Vocab))) {
		set_err(err, "DFlash2 config invalid vocab_size");
		return -EINVAL;
	}
	if (!get_u32_multi(dc, tc, &root, "target_hidden_size", out.target_hidden_size, found) ||
	    (found && out.target_hidden_size == 0u)) {
		set_err(err, "DFlash2 config invalid target_hidden_size");
		return -EINVAL;
	}
	if (out.vocab_size != 0u &&
	    static_cast<uint64_t>(out.mask_token_id) >= out.vocab_size) {
		set_err(err, "DFlash2 config mask_token_id must be < vocab_size");
		return -EINVAL;
	}

	return 0;
}

int parse_dflash2_config(const std::string &dir,
			 DFlash2Config &out,
			 std::string *err)
{
	struct stat st{};
	if (stat(dir.c_str(), &st) != 0) {
		set_err(err, "cannot stat DFlash2 config path: " + dir);
		return -errno;
	}
	const std::string cfg_path = S_ISDIR(st.st_mode)
					     ? hf_join_path(dir, "config.json")
					     : dir;
	std::string raw;
	if (!hf_read_file_string(cfg_path, raw)) {
		set_err(err, "failed to read DFlash2 config file: " + cfg_path);
		return -ENOENT;
	}
	JsonValue json;
	int rc = json_parse(raw, json, err);
	if (rc != 0)
		return rc;
	return parse_dflash2_config_json(json, out, err);
}

void dflash2_probe_own_tables(const std::string &dir, bool &has_embed, bool &has_head)
{
	has_embed = false;
	has_head  = false;
	SafetensorsHfArchive ar;
	if (ar.open_raw(dir) != 0)
		return;
	const auto &raw = ar.raw_tensors();
	has_embed = (find_tensor_alias(raw, "embed_tokens.weight") != nullptr);
	has_head  = (find_tensor_alias(raw, "lm_head.weight") != nullptr);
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
	const uint64_t H      = cfg_.hidden_size;
	const uint64_t I      = cfg_.intermediate_size;
	const uint64_t q_dim  = static_cast<uint64_t>(cfg_.num_attn_heads) * cfg_.head_dim;
	const uint64_t kv_dim = static_cast<uint64_t>(cfg_.num_kv_heads) * cfg_.head_dim;
	const uint64_t n_taps = cfg_.target_layer_ids.size();

	const SafetensorsRawTensor *fc_rt = find_tensor_alias(raw, "fc.weight");
	if (!fc_rt) {
		set_err(err, "missing required DFlash2 tensor 'fc.weight'");
		close();
		return -ENOENT;
	}
	if (fc_rt->shape.size() != 2u || fc_rt->shape[0] != H ||
	    fc_rt->shape[1] == 0u || (fc_rt->shape[1] % n_taps) != 0u) {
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
	cfg_.target_hidden_size     = static_cast<uint32_t>(thid);

	if ((rc = decode_raw_tensor_f32(*fc_rt, weights_.fc_w, err)) != 0 ||
	    (rc = load_tensor_1d(raw, "fc.bias", H, false, weights_.fc_b, err)) != 0 ||
	    (rc = load_tensor_1d(raw, "hidden_norm.weight", H, true, weights_.hidden_norm_w, err)) != 0 ||
	    (rc = load_tensor_1d(raw, "norm.weight", H, true, weights_.norm_w, err)) != 0) {
		close();
		return rc;
	}

	/* Optional embed_tokens / lm_head */
	if (const SafetensorsRawTensor *emb_rt = find_tensor_alias(raw, "embed_tokens.weight")) {
		if (emb_rt->shape.size() != 2u || emb_rt->shape[1] != H ||
		    emb_rt->shape[0] == 0u || emb_rt->shape[0] > kMaxDFlash2Vocab) {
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
		if ((rc = decode_raw_tensor_f32(*emb_rt, weights_.embed_tokens_w, err)) != 0) {
			close();
			return rc;
		}
	}
	if (const SafetensorsRawTensor *hd_rt = find_tensor_alias(raw, "lm_head.weight")) {
		if (hd_rt->shape.size() != 2u || hd_rt->shape[1] != H ||
		    hd_rt->shape[0] == 0u || hd_rt->shape[0] > kMaxDFlash2Vocab) {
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
		if ((rc = decode_raw_tensor_f32(*hd_rt, weights_.lm_head_w, err)) != 0) {
			close();
			return rc;
		}
	}

	/* Layers */
	const uint64_t conv_taps   = cfg_.conv_kernel_size;
	const uint64_t conv_groups = cfg_.conv_groups();
	std::set<std::string> consumed; /* conv / selector tensors the loader took; see the scan below */
	weights_.layers.resize(cfg_.num_hidden_layers);
	for (uint32_t l = 0u; l < cfg_.num_hidden_layers; l++) {
		const std::string pfx = "layers." + std::to_string(l) + ".";
		DFlash2LayerWeights &lw = weights_.layers[l];

		if ((rc = load_tensor_1d(raw, pfx + "input_layernorm.weight", H, true, lw.input_layernorm_w, err)) != 0 ||
		    (rc = load_tensor_1d(raw, pfx + "post_attention_layernorm.weight", H, true, lw.post_attention_layernorm_w, err)) != 0 ||
		    (rc = load_tensor_2d(raw, pfx + "self_attn.q_proj.weight", q_dim, H, true, lw.q_proj_w, err)) != 0 ||
		    (rc = load_tensor_2d(raw, pfx + "self_attn.k_proj.weight", kv_dim, H, true, lw.k_proj_w, err)) != 0 ||
		    (rc = load_tensor_2d(raw, pfx + "self_attn.v_proj.weight", kv_dim, H, true, lw.v_proj_w, err)) != 0 ||
		    (rc = load_tensor_2d(raw, pfx + "self_attn.o_proj.weight", H, q_dim, true, lw.o_proj_w, err)) != 0 ||
		    (rc = load_tensor_1d(raw, pfx + "self_attn.q_proj.bias", q_dim, false, lw.q_bias, err)) != 0 ||
		    (rc = load_tensor_1d(raw, pfx + "self_attn.k_proj.bias", kv_dim, false, lw.k_bias, err)) != 0 ||
		    (rc = load_tensor_1d(raw, pfx + "self_attn.v_proj.bias", kv_dim, false, lw.v_bias, err)) != 0 ||
		    (rc = load_tensor_1d(raw, pfx + "self_attn.o_proj.bias", H, false, lw.o_bias, err)) != 0 ||
		    (rc = load_tensor_1d(raw, pfx + "self_attn.q_norm.weight", cfg_.head_dim, false, lw.q_norm_w, err)) != 0 ||
		    (rc = load_tensor_1d(raw, pfx + "self_attn.k_norm.weight", cfg_.head_dim, false, lw.k_norm_w, err)) != 0 ||
		    (rc = load_tensor_2d(raw, pfx + "mlp.gate_proj.weight", I, H, true, lw.gate_proj_w, err)) != 0 ||
		    (rc = load_tensor_2d(raw, pfx + "mlp.up_proj.weight", I, H, true, lw.up_proj_w, err)) != 0 ||
		    (rc = load_tensor_2d(raw, pfx + "mlp.down_proj.weight", H, I, true, lw.down_proj_w, err)) != 0) {
			close();
			return rc;
		}

		/* Optional DFlashGroupedConv around attention and MLP: base_kernel + kernel_projection pairs */
		if ((rc = load_conv_pair(raw, pfx + "attention_conv.", H, conv_taps, conv_groups,
					 lw.attn_conv_base_kernel, lw.attn_conv_kernel_proj_w, consumed, err)) != 0 ||
		    (rc = load_conv_pair(raw, pfx + "mlp_conv.", H, conv_taps, conv_groups,
					 lw.mlp_conv_base_kernel, lw.mlp_conv_kernel_proj_w, consumed, err)) != 0) {
			close();
			return rc;
		}
	}

	/* Optional rank-R CandidateSelector: all three tensors or none */
	const SafetensorsRawTensor *sel_hp = find_tensor_alias(raw, "candidate_selector.hidden_projection.weight");
	const SafetensorsRawTensor *sel_pr = find_tensor_alias(raw, "candidate_selector.predecessor_codebook");
	const SafetensorsRawTensor *sel_su = find_tensor_alias(raw, "candidate_selector.successor_codebook");

	if (sel_hp || sel_pr || sel_su) {
		if (!sel_hp || !sel_pr || !sel_su || cfg_.selector_rank == 0u) {
			set_err(err, "incomplete DFlash2 selector weights");
			close();
			return -EINVAL;
		}
		if (sel_hp->shape.size() != 2u || sel_hp->shape[0] != cfg_.selector_rank || sel_hp->shape[1] != H ||
		    sel_pr->shape.size() != 2u || sel_pr->shape[1] != cfg_.selector_rank ||
		    sel_pr->shape[0] == 0u || sel_pr->shape[0] > kMaxDFlash2Vocab ||
		    sel_su->shape.size() != 2u || sel_su->shape[1] != cfg_.selector_rank || sel_su->shape[0] != sel_pr->shape[0]) {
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
		if ((rc = decode_raw_tensor_f32(*sel_hp, weights_.selector.hidden_projection_w, err)) != 0 ||
		    (rc = decode_raw_tensor_f32(*sel_pr, weights_.selector.predecessor_codebook, err)) != 0 ||
		    (rc = decode_raw_tensor_f32(*sel_su, weights_.selector.successor_codebook, err)) != 0) {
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
					     "' (expected layers.N.{attention_conv,mlp_conv}.{base_kernel,kernel_projection.weight} "
					     "within num_hidden_layers, or candidate_selector.{hidden_projection.weight,"
					     "predecessor_codebook,successor_codebook}, without duplicates)");
			close();
			return -EINVAL;
		}
	}

	if (cfg_.vocab_size != 0u &&
	    static_cast<uint64_t>(cfg_.mask_token_id) >= cfg_.vocab_size) {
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
	cfg_     = DFlash2Config{};
	weights_ = DFlash2Weights{};
	loaded_  = false;
}

int DFlash2CpuRunner::init(const DFlash2ModelStore &store,
			   std::string *err,
			   uint32_t target_vocab_size)
{
	if (!store.is_open()) {
		set_err(err, "DFlash2ModelStore is not open");
		return -EINVAL;
	}
	return init(store.config(), store.weights(), err, target_vocab_size);
}

int DFlash2CpuRunner::init(const DFlash2Config &cfg,
			   const DFlash2Weights &weights,
			   std::string *err,
			   uint32_t target_vocab_size)
{
	initialized_      = false;
	kv_cache_.clear();
	kv_len_           = 0u;
	kv_cap_           = 0u;
	min_valid_kv_pos_ = 0u;

	if (cfg.hidden_size == 0u || cfg.intermediate_size == 0u ||
	    cfg.num_hidden_layers == 0u || cfg.num_attn_heads == 0u ||
	    cfg.num_kv_heads == 0u || (cfg.num_attn_heads % cfg.num_kv_heads) != 0u ||
	    cfg.head_dim == 0u || (cfg.head_dim % 2u) != 0u ||
	    cfg.sliding_window == 0u || cfg.block_size < 2u ||
	    cfg.conv_kernel_size == 0u || cfg.conv_group_size == 0u || cfg.conv_kernel_size > cfg.block_size ||
	    cfg.target_layer_ids.empty() || weights.target_hidden_size == 0u) {
		set_err(err, "invalid DFlash2Config or target_hidden_size for DFlash2CpuRunner");
		return -EINVAL;
	}
	if (!std::isfinite(cfg.rms_eps) || cfg.rms_eps <= 0.0f ||
	    !std::isfinite(cfg.rope_theta) || cfg.rope_theta <= 0.0f) {
		set_err(err, "DFlash2Config rms_eps and rope_theta must be positive and finite");
		return -EINVAL;
	}
	if (cfg.mask_token_id < 0) {
		set_err(err, "DFlash2Config mask_token_id must be non-negative");
		return -EINVAL;
	}

	/* All per-row dimensions are consumed as uint32_t by the compute kernels. */
	constexpr size_t kMaxDim   = std::numeric_limits<uint32_t>::max();
	const size_t     H         = cfg.hidden_size;
	const size_t     I         = cfg.intermediate_size;
	const size_t     n_taps    = cfg.target_layer_ids.size();
	const size_t     n_groups  = cfg.conv_groups();
	const size_t     conv_taps = cfg.conv_kernel_size;
	size_t q_dim = 0u, kv_dim = 0u, fc_in = 0u, conv_rows = 0u, conv_base_elems = 0u;
	size_t fc_elems = 0u, q_elems = 0u, kv_elems = 0u, mlp_elems = 0u, conv_proj_elems = 0u;
	const bool dims_ok =
		checked_mul(cfg.num_attn_heads, cfg.head_dim, q_dim) &&
		checked_mul(cfg.num_kv_heads, cfg.head_dim, kv_dim) &&
		checked_mul(n_taps, weights.target_hidden_size, fc_in) &&
		checked_mul(2u * conv_taps, n_groups, conv_rows) &&
		checked_mul(2u * conv_taps, H, conv_base_elems) &&
		q_dim <= kMaxDim && kv_dim <= kMaxDim && fc_in <= kMaxDim && conv_rows <= kMaxDim &&
		checked_mul(H, fc_in, fc_elems) &&
		checked_mul(q_dim, H, q_elems) &&
		checked_mul(kv_dim, H, kv_elems) &&
		checked_mul(I, H, mlp_elems) &&
		checked_mul(conv_rows, H, conv_proj_elems);
	if (!dims_ok) {
		set_err(err, "DFlash2Config dimensions overflow 32-bit kernel indexing");
		return -EINVAL;
	}

	auto bad_opt = [](const std::vector<float> &v, size_t n) {
		return !v.empty() && v.size() != n;
	};
	/* A DFlashGroupedConv is a pair: both tensors, exactly sized, or neither. */
	auto bad_conv = [&](const std::vector<float> &base, const std::vector<float> &proj) {
		if (base.empty() && proj.empty())
			return false;
		return base.size() != conv_base_elems || proj.size() != conv_proj_elems;
	};

	if (weights.fc_w.size() != fc_elems ||
	    bad_opt(weights.fc_b, H) ||
	    weights.hidden_norm_w.size() != H ||
	    weights.norm_w.size() != H ||
	    weights.layers.size() != cfg.num_hidden_layers) {
		set_err(err, "DFlash2Weights dimension mismatch");
		return -EINVAL;
	}

	for (uint32_t l = 0u; l < cfg.num_hidden_layers; l++) {
		const DFlash2LayerWeights &lw = weights.layers[l];
		if (lw.input_layernorm_w.size() != H ||
		    lw.post_attention_layernorm_w.size() != H ||
		    lw.q_proj_w.size() != q_elems ||
		    lw.k_proj_w.size() != kv_elems ||
		    lw.v_proj_w.size() != kv_elems ||
		    lw.o_proj_w.size() != q_elems ||
		    lw.gate_proj_w.size() != mlp_elems ||
		    lw.up_proj_w.size() != mlp_elems ||
		    lw.down_proj_w.size() != mlp_elems) {
			set_err(err, "DFlash2LayerWeights dimension mismatch at layer " + std::to_string(l));
			return -EINVAL;
		}
		if (bad_opt(lw.q_norm_w, cfg.head_dim) ||
		    bad_opt(lw.k_norm_w, cfg.head_dim) ||
		    bad_opt(lw.q_bias, q_dim) ||
		    bad_opt(lw.k_bias, kv_dim) ||
		    bad_opt(lw.v_bias, kv_dim) ||
		    bad_opt(lw.o_bias, H) ||
		    bad_conv(lw.attn_conv_base_kernel, lw.attn_conv_kernel_proj_w) ||
		    bad_conv(lw.mlp_conv_base_kernel, lw.mlp_conv_kernel_proj_w)) {
			set_err(err, "DFlash2LayerWeights optional tensor size mismatch at layer " +
					     std::to_string(l));
			return -EINVAL;
		}
	}

	if (weights.has_selector) {
		if (cfg.selector_rank == 0u || cfg.selector_top_k == 0u ||
		    weights.selector.hidden_projection_w.size() != static_cast<size_t>(cfg.selector_rank) * H ||
		    weights.selector.predecessor_codebook.empty() ||
		    weights.selector.predecessor_codebook.size() != weights.selector.successor_codebook.size() ||
		    (weights.selector.predecessor_codebook.size() % cfg.selector_rank) != 0u) {
			set_err(err, "invalid DFlash2SelectorWeights dimensions");
			return -EINVAL;
		}
	}

	/* Vocabulary: config, then embed_tokens, lm_head, selector, then the caller fallback. */
	uint64_t vocab = cfg.vocab_size;
	if (vocab == 0u && !weights.embed_tokens_w.empty())
		vocab = weights.embed_tokens_w.size() / H;
	if (vocab == 0u && !weights.lm_head_w.empty())
		vocab = weights.lm_head_w.size() / H;
	if (vocab == 0u && weights.has_selector)
		vocab = weights.selector.predecessor_codebook.size() / cfg.selector_rank;
	if (vocab == 0u)
		vocab = target_vocab_size;
	if (vocab == 0u) {
		set_err(err, "DFlash2 vocab_size is unknown: config, weights and target_vocab_size all lack it");
		return -EINVAL;
	}
	if (vocab > kMaxDFlash2Vocab) {
		set_err(err, "DFlash2 vocab_size exceeds INT32_MAX");
		return -EINVAL;
	}
	if (static_cast<uint64_t>(cfg.mask_token_id) >= vocab) {
		set_err(err, "DFlash2Config mask_token_id must be < vocab_size");
		return -EINVAL;
	}
	if ((!weights.embed_tokens_w.empty() && weights.embed_tokens_w.size() != vocab * H) ||
	    (!weights.lm_head_w.empty() && weights.lm_head_w.size() != vocab * H)) {
		set_err(err, "DFlash2 embed_tokens/lm_head size mismatches vocab_size * hidden_size");
		return -EINVAL;
	}

	/* Keep rollback margin beyond sliding_window so rollback_kv() never reads overwritten slots. */
	const size_t rollback_margin = std::max<size_t>(cfg.block_size, 32u);
	const size_t kv_cap          = static_cast<size_t>(cfg.sliding_window) + rollback_margin;
	size_t       cache_elems     = 0u;
	if (!checked_mul(kv_cap, kv_dim, cache_elems)) {
		set_err(err, "DFlash2 KV cache size overflow");
		return -EINVAL;
	}

	cfg_     = cfg;
	weights_ = weights;
	if (cfg_.target_hidden_size == 0u)
		cfg_.target_hidden_size = weights_.target_hidden_size;
	cfg_.vocab_size = static_cast<uint32_t>(vocab);

	kv_cap_ = kv_cap;
	kv_cache_.resize(cfg_.num_hidden_layers);
	for (LayerKvCache &lc : kv_cache_) {
		lc.k.assign(cache_elems, 0.0f);
		lc.v.assign(cache_elems, 0.0f);
	}

	initialized_ = true;
	return 0;
}

void DFlash2CpuRunner::reset()
{
	kv_len_           = 0u;
	min_valid_kv_pos_ = 0u;
	for (LayerKvCache &lc : kv_cache_) {
		std::fill(lc.k.begin(), lc.k.end(), 0.0f);
		std::fill(lc.v.begin(), lc.v.end(), 0.0f);
	}
}

int DFlash2CpuRunner::rollback_kv(size_t new_kv_len, std::string *err)
{
	if (!initialized_) {
		set_err(err, "DFlash2CpuRunner is not initialized");
		return -EINVAL;
	}
	if (new_kv_len == 0u) {
		/* An empty cache needs no retained context: the ring is logically fresh. */
		kv_len_           = 0u;
		min_valid_kv_pos_ = 0u;
		return 0;
	}
	if (new_kv_len > kv_len_) {
		set_err(err, "cannot rollback KV cache forward past current length");
		return -ERANGE;
	}
	const size_t oldest_needed = (new_kv_len > cfg_.sliding_window)
					     ? (new_kv_len - cfg_.sliding_window)
					     : 0u;
	if (oldest_needed < min_valid_kv_pos_) {
		set_err(err, "rollback_kv exceeded ring-buffer rollback margin");
		return -ERANGE;
	}
	kv_len_ = new_kv_len;
	return 0;
}

int DFlash2CpuRunner::draft_block(int32_t anchor_token,
				  const float *target_taps,
				  size_t n_tap_tokens,
				  uint32_t pos,
				  const EmbedFn &embed_fn,
				  const HeadFn &head_fn,
				  std::vector<int32_t> &out_tokens,
				  std::vector<float> *out_logits,
				  std::string *err)
{
	if (!initialized_) {
		set_err(err, "DFlash2CpuRunner is not initialized");
		return -EINVAL;
	}
	if (n_tap_tokens > 0u && !target_taps) {
		set_err(err, "target_taps is null with n_tap_tokens > 0");
		return -EINVAL;
	}

	const uint32_t B      = cfg_.block_size;
	const uint32_t H      = cfg_.hidden_size;
	const uint32_t I      = cfg_.intermediate_size;
	const uint32_t n_head = cfg_.num_attn_heads;
	const uint32_t n_kv   = cfg_.num_kv_heads;
	const uint32_t hd     = cfg_.head_dim;
	const uint32_t q_dim  = n_head * hd;
	const uint32_t kv_dim = n_kv * hd;
	const uint32_t gqa_g  = n_head / n_kv;
	const uint32_t V      = cfg_.vocab_size;

	/*
	 * Validate every call-dependent precondition up front. No state (kv_cache_,
	 * kv_len_, min_valid_kv_pos_) is mutated until all layers, the head and the
	 * finite-logit check have succeeded, so a failed call leaves the runner intact.
	 */
	constexpr uint64_t kMaxU32 = std::numeric_limits<uint32_t>::max();
	if (anchor_token < 0 || static_cast<uint64_t>(anchor_token) >= V) {
		set_err(err, "anchor_token out of range for DFlash2 vocab_size");
		return -EINVAL;
	}
	if (!embed_fn && weights_.embed_tokens_w.empty()) {
		set_err(err, "no embed_fn or internal embed_tokens_w available");
		return -EINVAL;
	}
	if (!head_fn && weights_.lm_head_w.empty()) {
		set_err(err, "no head_fn or internal lm_head_w available");
		return -EINVAL;
	}
	if (weights_.has_selector &&
	    V > weights_.selector.predecessor_codebook.size() / cfg_.selector_rank) {
		set_err(err, "DFlash2 selector codebook smaller than vocab_size");
		return -EINVAL;
	}
	if (static_cast<uint64_t>(n_tap_tokens) > kMaxU32 ||
	    static_cast<uint64_t>(pos) + B > kMaxU32 ||
	    static_cast<uint64_t>(kv_len_) + n_tap_tokens > kMaxU32) {
		set_err(err, "DFlash2 draft_block position or tap count exceeds 32-bit range");
		return -EINVAL;
	}

	/* 1. Embed [anchor_token, mask_token_id, ..., mask_token_id] */
	std::vector<int32_t> blk_tokens(B, cfg_.mask_token_id);
	blk_tokens[0] = anchor_token;
	std::vector<float> x(static_cast<size_t>(B) * H, 0.0f);
	if (embed_fn) {
		embed_fn(blk_tokens.data(), B, x.data());
	} else {
		for (uint32_t b = 0u; b < B; b++) {
			std::memcpy(x.data() + static_cast<size_t>(b) * H,
				    weights_.embed_tokens_w.data() +
					    static_cast<size_t>(blk_tokens[b]) * H,
				    static_cast<size_t>(H) * sizeof(float));
		}
	}

	const size_t base_kv_len = kv_len_;
	const size_t new_kv_len  = base_kv_len + n_tap_tokens;
	/* Only the newest kv_cap_ taps can survive in the ring; older ones are never read. */
	const size_t skip_taps   = (n_tap_tokens > kv_cap_) ? (n_tap_tokens - kv_cap_) : 0u;
	const size_t n_stage     = n_tap_tokens - skip_taps;
	const size_t stage_first = base_kv_len + skip_taps; /* absolute position of staged row 0 */

	/* 2. Project and normalize target taps -> ctx_proj [n_stage, H] */
	std::vector<float> ctx_proj;
	if (n_stage > 0u) {
		const size_t fc_in = cfg_.target_layer_ids.size() * weights_.target_hidden_size;
		std::vector<float> ctx_raw(n_stage * H, 0.0f);
		linear_rows(target_taps + skip_taps * fc_in, weights_.fc_w,
			    weights_.fc_b.empty() ? nullptr : &weights_.fc_b,
			    static_cast<uint32_t>(n_stage), H, static_cast<uint32_t>(fc_in),
			    ctx_raw.data());
		ctx_proj.resize(n_stage * H, 0.0f);
		rmsnorm_rows(ctx_raw.data(), weights_.hidden_norm_w.data(), ctx_proj.data(),
			     static_cast<uint32_t>(n_stage), H, cfg_.rms_eps);
	}

	const size_t win_start   = (new_kv_len > cfg_.sliding_window)
					   ? (new_kv_len - cfg_.sliding_window)
					   : 0u;
	const size_t win_len     = new_kv_len - win_start;
	const size_t total_kv    = win_len + B;
	const float  attn_scale  = 1.0f / std::sqrtf(static_cast<float>(hd));

	std::vector<float> x_norm(static_cast<size_t>(B) * H, 0.0f);
	std::vector<float> q_blk(static_cast<size_t>(B) * q_dim, 0.0f);
	std::vector<float> k_blk(static_cast<size_t>(B) * kv_dim, 0.0f);
	std::vector<float> v_blk(static_cast<size_t>(B) * kv_dim, 0.0f);
	/* Staged tap K/V rows per layer: committed to kv_cache_ only after full success. */
	const size_t       stage_layer_elems = n_stage * kv_dim;
	std::vector<float> stage_k(static_cast<size_t>(cfg_.num_hidden_layers) * stage_layer_elems, 0.0f);
	std::vector<float> stage_v(stage_k.size(), 0.0f);
	std::vector<float> attn_out(static_cast<size_t>(B) * q_dim, 0.0f);
	std::vector<float> attn_proj(static_cast<size_t>(B) * H, 0.0f);
	std::vector<float> h_norm(static_cast<size_t>(B) * H, 0.0f);
	std::vector<float> gate_buf(static_cast<size_t>(B) * I, 0.0f);
	std::vector<float> up_buf(static_cast<size_t>(B) * I, 0.0f);
	std::vector<float> mlp_out(static_cast<size_t>(B) * H, 0.0f);
	std::vector<float> scores(total_kv, 0.0f);

	/* DFlashGroupedConv scratch: the per-position kernel deltas of both sides and the two filtered blocks. */
	const uint32_t     conv_taps   = cfg_.conv_kernel_size;
	const uint32_t     conv_groups = cfg_.conv_groups();
	std::vector<float> conv_coeffs(static_cast<size_t>(B) * 2u * conv_taps * conv_groups, 0.0f);
	std::vector<float> x_conv(static_cast<size_t>(B) * H, 0.0f);
	std::vector<float> conv_out(static_cast<size_t>(B) * H, 0.0f);

	/* 3. N sliding-window GQA transformer layers */
	for (uint32_t l = 0u; l < cfg_.num_hidden_layers; l++) {
		const DFlash2LayerWeights &lw = weights_.layers[l];
		const LayerKvCache &lc = kv_cache_[l];
		float *sk = stage_k.data() + static_cast<size_t>(l) * stage_layer_elems;
		float *sv = stage_v.data() + static_cast<size_t>(l) * stage_layer_elems;

		/* Project target tap context KV into this layer's staging rows (RoPE'd K). */
		if (n_stage > 0u) {
			linear_rows(ctx_proj.data(), lw.k_proj_w,
				    lw.k_bias.empty() ? nullptr : &lw.k_bias,
				    static_cast<uint32_t>(n_stage), kv_dim, H, sk);
			linear_rows(ctx_proj.data(), lw.v_proj_w,
				    lw.v_bias.empty() ? nullptr : &lw.v_bias,
				    static_cast<uint32_t>(n_stage), kv_dim, H, sv);
			for (size_t s = 0u; s < n_stage; s++) {
				const uint32_t kv_pos = static_cast<uint32_t>(stage_first + s);
				float *kt = sk + s * kv_dim;
				for (uint32_t kh = 0u; kh < n_kv; kh++) {
					float *kh_p = kt + static_cast<size_t>(kh) * hd;
					if (!lw.k_norm_w.empty())
						rmsnorm_vec(kh_p, lw.k_norm_w.data(), kh_p, hd, cfg_.rms_eps);
					apply_rope_neox(kh_p, hd, kv_pos, cfg_.rope_theta);
				}
			}
		}

		/* Context K/V row for absolute position p: staged if new this call, else ring slot. */
		auto ctx_k_row = [&](size_t p) -> const float * {
			return (p >= stage_first) ? sk + (p - stage_first) * kv_dim
						   : lc.k.data() + (p % kv_cap_) * kv_dim;
		};
		auto ctx_v_row = [&](size_t p) -> const float * {
			return (p >= stage_first) ? sv + (p - stage_first) * kv_dim
						   : lc.v.data() + (p % kv_cap_) * kv_dim;
		};

		const bool attn_conv = !lw.attn_conv_kernel_proj_w.empty();
		const bool mlp_conv  = !lw.mlp_conv_kernel_proj_w.empty();

		/* Block Q, K, V of the input filtered by the attention conv (DFlashGroupedConv.prepare, side 0) */
		rmsnorm_rows(x.data(), lw.input_layernorm_w.data(), x_norm.data(), B, H, cfg_.rms_eps);
		const float *attn_in = x_norm.data();
		if (attn_conv) {
			dflash2_conv_coefficients(x_norm.data(), B, H, conv_taps, conv_groups,
						  lw.attn_conv_kernel_proj_w.data(), conv_coeffs.data());
			dflash2_conv_apply(x_norm.data(), B, H, cfg_.conv_group_size, conv_taps,
					   lw.attn_conv_base_kernel.data(), conv_coeffs.data(), 0u, x_conv.data());
			attn_in = x_conv.data();
		}
		linear_rows(attn_in, lw.q_proj_w,
			    lw.q_bias.empty() ? nullptr : &lw.q_bias, B, q_dim, H, q_blk.data());
		linear_rows(attn_in, lw.k_proj_w,
			    lw.k_bias.empty() ? nullptr : &lw.k_bias, B, kv_dim, H, k_blk.data());
		linear_rows(attn_in, lw.v_proj_w,
			    lw.v_bias.empty() ? nullptr : &lw.v_bias, B, kv_dim, H, v_blk.data());

		for (uint32_t b = 0u; b < B; b++) {
			const uint32_t b_pos = pos + b;
			float *qb = q_blk.data() + static_cast<size_t>(b) * q_dim;
			for (uint32_t qh = 0u; qh < n_head; qh++) {
				float *qh_p = qb + static_cast<size_t>(qh) * hd;
				if (!lw.q_norm_w.empty())
					rmsnorm_vec(qh_p, lw.q_norm_w.data(), qh_p, hd, cfg_.rms_eps);
				apply_rope_neox(qh_p, hd, b_pos, cfg_.rope_theta);
			}
			float *kb = k_blk.data() + static_cast<size_t>(b) * kv_dim;
			for (uint32_t kh = 0u; kh < n_kv; kh++) {
				float *kh_p = kb + static_cast<size_t>(kh) * hd;
				if (!lw.k_norm_w.empty())
					rmsnorm_vec(kh_p, lw.k_norm_w.data(), kh_p, hd, cfg_.rms_eps);
				apply_rope_neox(kh_p, hd, b_pos, cfg_.rope_theta);
			}
		}

		/*
		 * Sliding-window GQA over the cached context KV plus the block KV: the whole block (bidirectional) or,
		 * with is_causal, only the block rows [0, b].
		 */
		for (uint32_t b = 0u; b < B; b++) {
			const size_t ctx_end  = win_len + static_cast<size_t>(b) + 1u;
			const size_t ctx_skip = (cfg_.sliding_window > 0u && ctx_end > cfg_.sliding_window)
							? std::min(win_len, ctx_end - cfg_.sliding_window)
							: 0u;
			const size_t row_win_start = win_start + ctx_skip;
			const size_t row_win_len   = win_len - ctx_skip;
			const size_t total_b = row_win_len + (cfg_.is_causal ? static_cast<size_t>(b) + 1u : static_cast<size_t>(B));
			const float *qb = q_blk.data() + static_cast<size_t>(b) * q_dim;
			float *ob = attn_out.data() + static_cast<size_t>(b) * q_dim;
			for (uint32_t qh = 0u; qh < n_head; qh++) {
				const uint32_t kh = qh / gqa_g;
				const float *qh_p = qb + static_cast<size_t>(qh) * hd;

				float max_s = -std::numeric_limits<float>::infinity();
				for (size_t idx = 0u; idx < total_b; idx++) {
					const float *k_ptr = (idx < row_win_len)
								     ? ctx_k_row(row_win_start + idx)
								     : k_blk.data() + (idx - row_win_len) * kv_dim;
					k_ptr += static_cast<size_t>(kh) * hd;
					double dot = 0.0;
					for (uint32_t d = 0u; d < hd; d++)
						dot += static_cast<double>(qh_p[d]) *
						       static_cast<double>(k_ptr[d]);
					const float s = static_cast<float>(dot) * attn_scale;
					scores[idx] = s;
					if (s > max_s)
						max_s = s;
				}

				double sum_exp = 0.0;
				for (size_t idx = 0u; idx < total_b; idx++) {
					const float e = std::expf(scores[idx] - max_s);
					scores[idx] = e;
					sum_exp += static_cast<double>(e);
				}
				const float inv_sum = (sum_exp > 0.0)
						      ? static_cast<float>(1.0 / sum_exp)
						      : 0.0f;

				float *oh_p = ob + static_cast<size_t>(qh) * hd;
				std::fill(oh_p, oh_p + hd, 0.0f);
				for (size_t idx = 0u; idx < total_b; idx++) {
					const float p = scores[idx] * inv_sum;
					const float *v_ptr = (idx < row_win_len)
								     ? ctx_v_row(row_win_start + idx)
								     : v_blk.data() + (idx - row_win_len) * kv_dim;
					v_ptr += static_cast<size_t>(kh) * hd;
					for (uint32_t d = 0u; d < hd; d++)
						oh_p[d] += p * v_ptr[d];
				}
			}
		}

		linear_rows(attn_out.data(), lw.o_proj_w,
			    lw.o_bias.empty() ? nullptr : &lw.o_bias,
			    B, H, q_dim, attn_proj.data());
		/* The same conv filters the sublayer output with the side-1 deltas of its projection (finish) */
		const float *attn_delta = attn_proj.data();
		if (attn_conv) {
			dflash2_conv_apply(attn_proj.data(), B, H, cfg_.conv_group_size, conv_taps,
					   lw.attn_conv_base_kernel.data(), conv_coeffs.data(), 1u, conv_out.data());
			attn_delta = conv_out.data();
		}
		for (size_t i = 0u; i < x.size(); i++)
			x[i] += attn_delta[i];

		/* SwiGLU MLP between the two sides of its own conv, then the residual */
		rmsnorm_rows(x.data(), lw.post_attention_layernorm_w.data(), h_norm.data(),
			     B, H, cfg_.rms_eps);
		const float *mlp_in = h_norm.data();
		if (mlp_conv) {
			dflash2_conv_coefficients(h_norm.data(), B, H, conv_taps, conv_groups,
						  lw.mlp_conv_kernel_proj_w.data(), conv_coeffs.data());
			dflash2_conv_apply(h_norm.data(), B, H, cfg_.conv_group_size, conv_taps,
					   lw.mlp_conv_base_kernel.data(), conv_coeffs.data(), 0u, x_conv.data());
			mlp_in = x_conv.data();
		}
		linear_rows(mlp_in, lw.gate_proj_w, nullptr, B, I, H, gate_buf.data());
		linear_rows(mlp_in, lw.up_proj_w, nullptr, B, I, H, up_buf.data());
		for (size_t i = 0u; i < gate_buf.size(); i++)
			gate_buf[i] = silu_f32(gate_buf[i]) * up_buf[i];
		linear_rows(gate_buf.data(), lw.down_proj_w, nullptr, B, H, I, mlp_out.data());
		const float *mlp_delta = mlp_out.data();
		if (mlp_conv) {
			dflash2_conv_apply(mlp_out.data(), B, H, cfg_.conv_group_size, conv_taps,
					   lw.mlp_conv_base_kernel.data(), conv_coeffs.data(), 1u, conv_out.data());
			mlp_delta = conv_out.data();
		}
		for (size_t i = 0u; i < x.size(); i++)
			x[i] += mlp_delta[i];
	}

	/* 4. Final RMSNorm */
	std::vector<float> out_hidden(static_cast<size_t>(B) * H, 0.0f);
	rmsnorm_rows(x.data(), weights_.norm_w.data(), out_hidden.data(), B, H, cfg_.rms_eps);

	/* 5. Project logits for positions 1 .. B - 1 */
	const uint32_t n_draft = B - 1u;
	std::vector<float> logits(static_cast<size_t>(n_draft) * V, 0.0f);
	const float *draft_hidden = out_hidden.data() + H; /* skip anchor row 0 */
	if (head_fn)
		head_fn(draft_hidden, n_draft, logits.data());
	else
		linear_rows(draft_hidden, weights_.lm_head_w, nullptr, n_draft, V, H, logits.data());

	for (float v : logits) {
		if (!std::isfinite(v)) {
			set_err(err, "non-finite logit produced by DFlash2CpuRunner");
			return -ERANGE;
		}
	}

	/* Every fallible step succeeded: commit staged tap K/V rows, kv_len_ and the watermark. */
	for (uint32_t l = 0u; l < cfg_.num_hidden_layers; l++) {
		LayerKvCache &lc = kv_cache_[l];
		const size_t layer_off = static_cast<size_t>(l) * stage_layer_elems;
		for (size_t s = 0u; s < n_stage; s++) {
			const size_t slot = (stage_first + s) % kv_cap_;
			std::memcpy(lc.k.data() + slot * kv_dim,
				    stage_k.data() + layer_off + s * kv_dim, kv_dim * sizeof(float));
			std::memcpy(lc.v.data() + slot * kv_dim,
				    stage_v.data() + layer_off + s * kv_dim, kv_dim * sizeof(float));
		}
	}
	kv_len_ = new_kv_len;
	if (new_kv_len > kv_cap_)
		min_valid_kv_pos_ = std::max(min_valid_kv_pos_, new_kv_len - kv_cap_);

	if (out_logits)
		*out_logits = logits;

	/*
	 * 6. CandidateSelector.greedy_path: walk the draft positions in order, seeded by the anchor token. Each position
	 * keeps its K highest raw backbone logits (descending, lower token id first on ties) and picks the candidate c
	 * maximising logit[c] + sum_r predecessor_codebook[pred][r] * hidden_projection(h_p)[r] * successor_codebook[c][r]
	 * (the lowest-ranked one on ties); the pick is the predecessor of the next position.
	 */
	out_tokens.resize(n_draft);
	if (!weights_.has_selector || cfg_.selector_rank == 0u) {
		for (uint32_t p = 0u; p < n_draft; p++) {
			const float *row = logits.data() + static_cast<size_t>(p) * V;
			uint32_t best = 0u;
			for (uint32_t v = 1u; v < V; v++) {
				if (row[v] > row[best])
					best = v;
			}
			out_tokens[p] = static_cast<int32_t>(best);
		}
		return 0;
	}

	const uint32_t R = cfg_.selector_rank;
	const uint32_t K = std::min(cfg_.selector_top_k, V);

	std::vector<float> proj_h(static_cast<size_t>(n_draft) * R, 0.0f);
	linear_rows(draft_hidden, weights_.selector.hidden_projection_w, nullptr,
		    n_draft, R, H, proj_h.data());

	std::vector<uint32_t> order(V);
	/* anchor_token < V <= sel_vocab was validated up front; never clamped. */
	uint32_t pred = static_cast<uint32_t>(anchor_token);
	for (uint32_t p = 0u; p < n_draft; p++) {
		const float *row = logits.data() + static_cast<size_t>(p) * V;
		const float *hp  = proj_h.data() + static_cast<size_t>(p) * R;
		std::iota(order.begin(), order.end(), 0u);
		std::partial_sort(order.begin(), order.begin() + K, order.end(),
				  [row](uint32_t a, uint32_t b) {
					  if (row[a] != row[b])
						  return row[a] > row[b];
					  return a < b;
				  });

		const float *pr = weights_.selector.predecessor_codebook.data() + static_cast<size_t>(pred) * R;
		uint32_t best_tok   = order[0];
		float    best_score = -std::numeric_limits<float>::infinity();
		for (uint32_t j = 0u; j < K; j++) {
			const uint32_t tok = order[j];
			const float *su = weights_.selector.successor_codebook.data() + static_cast<size_t>(tok) * R;
			double transition = 0.0;
			for (uint32_t r = 0u; r < R; r++)
				transition += static_cast<double>(pr[r]) * static_cast<double>(hp[r]) *
					      static_cast<double>(su[r]);
			const float score = row[tok] + static_cast<float>(transition);
			if (score > best_score) {
				best_score = score;
				best_tok   = tok;
			}
		}
		out_tokens[p] = static_cast<int32_t>(best_tok);
		pred          = best_tok;
	}

	return 0;
}

} /* namespace cinder */
