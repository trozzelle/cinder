/*
 * Cinder: engine/eagle3_model.cpp
 *
 * EAGLE-3 config parser, SafetensorsHfArchive-backed checkpoint loader,
 * and CPU reference runner (feature-fusion `fc`, 2H-input decoder layer,
 * compressed `d2t`/`t2d` draft vocabulary, and KV-rollback chain drafting).
 */

#include "eagle3_model.h"
#include "ggml_dequant.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <sys/stat.h>

namespace cinder {
namespace {

constexpr uint32_t kMaxEagle3Layers = 64u;
constexpr uint64_t kMaxEagle3Vocab  = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool checked_mul(size_t a, size_t b, size_t &out)
{
	return !__builtin_mul_overflow(a, b, &out);
}

bool get_u32_multi(const JsonValue *a, const JsonValue *b, const char *key, uint32_t &out, bool &found)
{
	const JsonValue *cands[2] = {a, b};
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

bool get_f32_multi(const JsonValue *a, const JsonValue *b, const char *key, float &out, bool &found)
{
	const JsonValue *cands[2] = {a, b};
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
	const std::vector<std::string> &candidates)
{
	static constexpr const char *kPrefixes[] = {"", "model.", "draft_model."};
	for (const std::string &stem : candidates) {
		for (const char *pfx : kPrefixes) {
			auto it = raw.find(std::string(pfx) + stem);
			if (it != raw.end())
				return &it->second;
		}
	}
	return nullptr;
}

int decode_raw_f32(const SafetensorsRawTensor &rt, std::vector<float> &out, std::string *err)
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
		for (size_t i = 0u; i < n; i++) {
			uint16_t bits = 0u;
			std::memcpy(&bits, rt.data + i * 2u, 2u);
			out[i] = f16_to_f32(bits);
		}
		return 0;
	}
	if (rt.dtype == PlaneDtype::BF16) {
		if (rt.nbytes != n * 2u) {
			set_err(err, "BF16 byte mismatch on '" + rt.raw_name + "'");
			return -EINVAL;
		}
		for (size_t i = 0u; i < n; i++) {
			uint16_t bits = 0u;
			std::memcpy(&bits, rt.data + i * 2u, 2u);
			out[i] = bf16_to_f32(bits);
		}
		return 0;
	}
	set_err(err, "unsupported float dtype on EAGLE-3 tensor '" + rt.raw_name + "'");
	return -ENOTSUP;
}

int load_mat2d(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
	       const std::vector<std::string> &names,
	       uint32_t rows,
	       uint32_t cols,
	       bool required,
	       std::vector<float> &out,
	       std::string *err)
{
	const SafetensorsRawTensor *rt = find_tensor_alias(raw, names);
	if (!rt) {
		if (!required) {
			out.clear();
			return 0;
		}
		set_err(err, "missing required EAGLE-3 tensor '" + names[0] + "'");
		return -ENOENT;
	}
	if (rt->shape.size() != 2u || rt->shape[0] != rows || rt->shape[1] != cols) {
		set_err(err, "shape mismatch on EAGLE-3 tensor '" + rt->raw_name + "' (expected [" +
				     std::to_string(rows) + ", " + std::to_string(cols) + "])");
		return -EINVAL;
	}
	return decode_raw_f32(*rt, out, err);
}

int load_vec1d(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
	       const std::vector<std::string> &names,
	       uint32_t len,
	       bool required,
	       std::vector<float> &out,
	       std::string *err)
{
	const SafetensorsRawTensor *rt = find_tensor_alias(raw, names);
	if (!rt) {
		if (!required) {
			out.clear();
			return 0;
		}
		set_err(err, "missing required EAGLE-3 tensor '" + names[0] + "'");
		return -ENOENT;
	}
	if (rt->shape.size() != 1u || rt->shape[0] != len) {
		set_err(err, "shape mismatch on EAGLE-3 tensor '" + rt->raw_name + "' (expected [" +
				     std::to_string(len) + "])");
		return -EINVAL;
	}
	return decode_raw_f32(*rt, out, err);
}

void rmsnorm_rows(const float *x, const float *w, uint32_t rows, uint32_t dim, float eps, float *out)
{
	for (uint32_t r = 0u; r < rows; r++) {
		const float *xr = x + static_cast<size_t>(r) * dim;
		float       *yr = out + static_cast<size_t>(r) * dim;
		double ss = 0.0;
		for (uint32_t c = 0u; c < dim; c++)
			ss += static_cast<double>(xr[c]) * static_cast<double>(xr[c]);
		const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(dim)) + eps);
		if (w) {
			for (uint32_t c = 0u; c < dim; c++)
				yr[c] = xr[c] * inv * w[c];
		} else {
			for (uint32_t c = 0u; c < dim; c++)
				yr[c] = xr[c] * inv;
		}
	}
}

void matmul_f32(const float *x,
		const float *w,
		const float *bias,
		uint32_t rows,
		uint32_t in_dim,
		uint32_t out_dim,
		float *y)
{
	for (uint32_t r = 0u; r < rows; r++) {
		const float *xr = x + static_cast<size_t>(r) * in_dim;
		float       *yr = y + static_cast<size_t>(r) * out_dim;
		for (uint32_t o = 0u; o < out_dim; o++) {
			const float *wo  = w + static_cast<size_t>(o) * in_dim;
			double       acc = bias ? static_cast<double>(bias[o]) : 0.0;
			for (uint32_t c = 0u; c < in_dim; c++)
				acc += static_cast<double>(xr[c]) * static_cast<double>(wo[c]);
			yr[o] = static_cast<float>(acc);
		}
	}
}

void apply_rope_heads(float *x,
		      uint32_t rows,
		      uint32_t n_heads,
		      uint32_t head_dim,
		      uint32_t pos_base,
		      float rope_theta,
		      bool neox,
		      const float *norm_w,
		      float rms_eps)
{
	const uint32_t half = head_dim / 2u;
	for (uint32_t r = 0u; r < rows; r++) {
		const double pos = static_cast<double>(pos_base + r);
		for (uint32_t h = 0u; h < n_heads; h++) {
			float *v = x + (static_cast<size_t>(r) * n_heads + h) * head_dim;
			if (norm_w) {
				double ss = 0.0;
				for (uint32_t d = 0u; d < head_dim; d++)
					ss += static_cast<double>(v[d]) * static_cast<double>(v[d]);
				const float inv =
					1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(head_dim)) + rms_eps);
				for (uint32_t d = 0u; d < head_dim; d++)
					v[d] = v[d] * inv * norm_w[d];
			}
			for (uint32_t p = 0u; p < half; p++) {
				const double freq =
					std::pow(static_cast<double>(rope_theta),
						 -2.0 * static_cast<double>(p) / static_cast<double>(head_dim));
				const double ang = pos * freq;
				const float  cs  = static_cast<float>(std::cos(ang));
				const float  sn  = static_cast<float>(std::sin(ang));
				const uint32_t i0 = neox ? p : (2u * p);
				const uint32_t i1 = neox ? (p + half) : (2u * p + 1u);
				const float    x0 = v[i0];
				const float    x1 = v[i1];
				v[i0] = x0 * cs - x1 * sn;
				v[i1] = x0 * sn + x1 * cs;
			}
		}
	}
}

inline float silu_f32(float x)
{
	return x / (1.0f + std::exp(-x));
}

} /* namespace */

/*
 * Upstream SafeAILab/EAGLE (modeling_llama_kv.py), vLLM, and SGLang capture target hidden
 * states at the entry of 0-based layers {2, L/2, L-3}, which is the residual output after
 * 0-based layers {1, L/2 - 1, L - 4}. Cinder's tap_stage_capture(l) records the residual
 * after 0-based layer `l`, so L >= 7 maps to {1, L/2 - 1, L - 4} (smaller L < 7 trunks use
 * distinct clamped early/mid/late indices so entries never underflow or collide).
 */
std::vector<uint32_t> resolve_eagle3_tap_layers(const Eagle3Config &cfg, uint32_t target_n_layers)
{
	if (!cfg.target_layer_ids.empty())
		return cfg.target_layer_ids;
	if (target_n_layers == 0u)
		return {};
	if (target_n_layers == 1u)
		return {0u};
	if (target_n_layers == 2u)
		return {0u, 1u};
	std::vector<uint32_t> layers;
	if (target_n_layers < 7u)
		layers = {0u, target_n_layers / 2u, target_n_layers - 1u};
	else
		layers = {1u, target_n_layers / 2u - 1u, target_n_layers - 4u};
	std::sort(layers.begin(), layers.end());
	layers.erase(std::unique(layers.begin(), layers.end()), layers.end());
	return layers;
}

int parse_eagle3_config_json(const JsonValue &root, Eagle3Config &out, std::string *err)
{
	out = Eagle3Config{};
	if (!root.is_object()) {
		set_err(err, "EAGLE-3 config.json root must be an object");
		return -EINVAL;
	}
	const JsonValue *ec = root.find("eagle_config");
	if (ec && !ec->is_object()) {
		set_err(err, "EAGLE-3 eagle_config must be an object");
		return -EINVAL;
	}

	bool found = false;
	if (!get_u32_multi(ec, &root, "hidden_size", out.hidden_size, found) || !found || out.hidden_size == 0u) {
		set_err(err, "EAGLE-3 config missing valid hidden_size");
		return -EINVAL;
	}
	if (!get_u32_multi(ec, &root, "intermediate_size", out.intermediate_size, found) || !found ||
	    out.intermediate_size == 0u) {
		set_err(err, "EAGLE-3 config missing valid intermediate_size");
		return -EINVAL;
	}
	if (!get_u32_multi(ec, &root, "num_hidden_layers", out.num_hidden_layers, found)) {
		set_err(err, "EAGLE-3 config invalid num_hidden_layers");
		return -EINVAL;
	}
	if (!found)
		out.num_hidden_layers = 1u;
	if (out.num_hidden_layers == 0u || out.num_hidden_layers > kMaxEagle3Layers) {
		set_err(err, "EAGLE-3 num_hidden_layers out of range (1..64)");
		return -EINVAL;
	}
	if (!get_u32_multi(ec, &root, "num_attention_heads", out.num_attn_heads, found) || !found ||
	    out.num_attn_heads == 0u) {
		set_err(err, "EAGLE-3 config missing valid num_attention_heads");
		return -EINVAL;
	}
	if (!get_u32_multi(ec, &root, "num_key_value_heads", out.num_kv_heads, found)) {
		set_err(err, "EAGLE-3 config invalid num_key_value_heads");
		return -EINVAL;
	}
	if (!found)
		out.num_kv_heads = out.num_attn_heads;
	if (out.num_kv_heads == 0u || (out.num_attn_heads % out.num_kv_heads) != 0u) {
		set_err(err, "EAGLE-3 num_attention_heads must be divisible by num_key_value_heads");
		return -EINVAL;
	}
	if (!get_u32_multi(ec, &root, "head_dim", out.head_dim, found)) {
		set_err(err, "EAGLE-3 config invalid head_dim");
		return -EINVAL;
	}
	if (!found || out.head_dim == 0u) {
		if ((out.hidden_size % out.num_attn_heads) != 0u) {
			set_err(err, "EAGLE-3 hidden_size must be divisible by num_attention_heads");
			return -EINVAL;
		}
		out.head_dim = out.hidden_size / out.num_attn_heads;
	}
	if (out.head_dim == 0u || (out.head_dim & 1u) != 0u) {
		set_err(err, "EAGLE-3 head_dim must be a positive even integer");
		return -EINVAL;
	}

	if (!get_u32_multi(ec, &root, "vocab_size", out.vocab_size, found)) {
		set_err(err, "EAGLE-3 config invalid vocab_size");
		return -EINVAL;
	}
	if (static_cast<uint64_t>(out.vocab_size) > kMaxEagle3Vocab) {
		set_err(err, "EAGLE-3 vocab_size exceeds int32 range");
		return -EINVAL;
	}
	if (!get_u32_multi(ec, &root, "draft_vocab_size", out.draft_vocab_size, found)) {
		set_err(err, "EAGLE-3 config invalid draft_vocab_size");
		return -EINVAL;
	}
	out.draft_vocab_size_explicit = found && out.draft_vocab_size > 0u;
	if (out.vocab_size > 0u && out.draft_vocab_size > out.vocab_size) {
		set_err(err, "EAGLE-3 draft_vocab_size exceeds vocab_size");
		return -EINVAL;
	}
	if (!get_u32_multi(ec, &root, "target_hidden_size", out.target_hidden_size, found)) {
		set_err(err, "EAGLE-3 config invalid target_hidden_size");
		return -EINVAL;
	}
	if (!found || out.target_hidden_size == 0u)
		out.target_hidden_size = out.hidden_size;

	if (!get_u32_multi(ec, &root, "max_position_embeddings", out.max_position_embeddings, found)) {
		set_err(err, "EAGLE-3 config invalid max_position_embeddings");
		return -EINVAL;
	}
	if (!found || out.max_position_embeddings == 0u)
		out.max_position_embeddings = 32768u;

	if (!get_f32_multi(ec, &root, "rms_norm_eps", out.rms_eps, found) || (found && out.rms_eps <= 0.0f)) {
		set_err(err, "EAGLE-3 config invalid rms_norm_eps");
		return -EINVAL;
	}
	if (!get_f32_multi(ec, &root, "rope_theta", out.rope_theta, found) || (found && out.rope_theta <= 0.0f)) {
		set_err(err, "EAGLE-3 config invalid rope_theta");
		return -EINVAL;
	}

	if (const JsonValue *d2td = ec ? ec->find("d2t_is_delta") : nullptr; d2td && d2td->is_bool())
		out.d2t_is_delta = d2td->as_bool();
	else if (const JsonValue *rd2t = root.find("d2t_is_delta"); rd2t && rd2t->is_bool())
		out.d2t_is_delta = rd2t->as_bool();

	/* Optional explicit eagle_aux_hidden_state_layer_ids / aux_hidden_state_layer_ids / layer_ids */
	auto find_non_null = [](const JsonValue *obj, const char *key) -> const JsonValue * {
		if (!obj || !obj->is_object())
			return nullptr;
		const JsonValue *v = obj->find(key);
		return (v && !v->is_null()) ? v : nullptr;
	};
	const JsonValue *tids = nullptr;
	if (ec) {
		for (const char *k : {"eagle_aux_hidden_state_layer_ids", "aux_hidden_state_layer_ids",
				      "layer_ids", "target_layer_ids"}) {
			if ((tids = find_non_null(ec, k)) != nullptr)
				break;
		}
	}
	if (!tids) {
		for (const char *k : {"eagle_aux_hidden_state_layer_ids", "aux_hidden_state_layer_ids",
				      "target_layer_ids"}) {
			if ((tids = find_non_null(&root, k)) != nullptr)
				break;
		}
	}
	if (tids && !tids->is_null()) {
		if (!tids->is_array() || tids->as_array().empty()) {
			set_err(err, "EAGLE-3 aux_hidden_state_layer_ids must be a non-empty array");
			return -EINVAL;
		}
		std::set<uint32_t> seen;
		for (const JsonValue &v : tids->as_array()) {
			if (!v.is_int()) {
				set_err(err, "EAGLE-3 aux_hidden_state_layer_ids must contain integers");
				return -EINVAL;
			}
			const int64_t id = v.as_int(-1);
			if (id < 0 || id > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
				set_err(err, "EAGLE-3 aux_hidden_state_layer_ids out of range");
				return -EINVAL;
			}
			const uint32_t uid = static_cast<uint32_t>(id);
			if (!seen.insert(uid).second) {
				set_err(err, "EAGLE-3 aux_hidden_state_layer_ids contains duplicate layer id");
				return -EINVAL;
			}
			out.target_layer_ids.push_back(uid);
		}
	}
	return 0;
}

int parse_eagle3_config(const std::string &dir, Eagle3Config &out, std::string *err)
{
	std::string path = dir;
	struct stat st{};
	if (stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode))
		path = dir + "/config.json";
	std::ifstream ifs(path, std::ios::in | std::ios::binary);
	if (!ifs) {
		set_err(err, "cannot open '" + path + "'");
		return -ENOENT;
	}
	std::ostringstream ss;
	ss << ifs.rdbuf();
	const std::string text = ss.str();
	JsonValue root;
	std::string jerr;
	if (json_parse(text, root, &jerr) != 0) {
		set_err(err, "failed to parse '" + path + "': " + jerr);
		return -EINVAL;
	}
	return parse_eagle3_config_json(root, out, err);
}

void eagle3_probe_own_tables(const std::string &dir, bool &has_embed, bool &has_head)
{
	has_embed = false;
	has_head  = false;
	SafetensorsHfArchive ar;
	if (ar.open_raw(dir, nullptr) != 0)
		return;
	const auto &raw = ar.raw_tensors();
	has_embed       = find_tensor_alias(raw, {"embed_tokens.weight"}) != nullptr;
	has_head        = find_tensor_alias(raw, {"lm_head.weight"}) != nullptr;
}

void Eagle3ModelStore::close()
{
	archive_.close();
	cfg_     = Eagle3Config{};
	weights_ = Eagle3Weights{};
	loaded_  = false;
}

int Eagle3ModelStore::open(const std::string &path, uint32_t target_n_layers, std::string *err)
{
	close();
	int rc = archive_.open_raw(path, err);
	if (rc != 0)
		return rc;
	rc = parse_eagle3_config_json(archive_.config_json(), cfg_, err);
	if (rc != 0) {
		close();
		return rc;
	}
	if (cfg_.target_layer_ids.empty() && target_n_layers > 0u)
		cfg_.target_layer_ids = resolve_eagle3_tap_layers(cfg_, target_n_layers);

	const auto    &raw = archive_.raw_tensors();
	const uint32_t H   = cfg_.hidden_size;
	const uint32_t I   = cfg_.intermediate_size;
	const uint32_t NH  = cfg_.num_attn_heads;
	const uint32_t NKV = cfg_.num_kv_heads;
	const uint32_t HD  = cfg_.head_dim;

	/* Feature-fusion projection `fc.weight`: [H, n_taps * target_H] */
	const SafetensorsRawTensor *fc_rt = find_tensor_alias(raw, {"fc.weight"});
	if (!fc_rt || fc_rt->shape.size() != 2u || fc_rt->shape[0] != H || fc_rt->shape[1] == 0u) {
		set_err(err, "missing or invalid EAGLE-3 'fc.weight'");
		close();
		return -EINVAL;
	}
	const uint64_t fc_in = fc_rt->shape[1];
	uint32_t       n_taps = static_cast<uint32_t>(cfg_.target_layer_ids.size());
	if (n_taps == 0u) {
		if ((fc_in % cfg_.target_hidden_size) != 0u) {
			set_err(err, "EAGLE-3 fc.weight input width is not a multiple of target_hidden_size");
			close();
			return -EINVAL;
		}
		n_taps = static_cast<uint32_t>(fc_in / cfg_.target_hidden_size);
	} else {
		if ((fc_in % n_taps) != 0u) {
			set_err(err, "EAGLE-3 fc.weight input width is not divisible by target_layer_ids.size()");
			close();
			return -EINVAL;
		}
		cfg_.target_hidden_size = static_cast<uint32_t>(fc_in / n_taps);
	}
	if (n_taps == 0u || cfg_.target_hidden_size == 0u) {
		set_err(err, "invalid EAGLE-3 tap dimensions");
		close();
		return -EINVAL;
	}
	weights_.target_hidden_size = cfg_.target_hidden_size;
	weights_.n_taps             = n_taps;
	rc = decode_raw_f32(*fc_rt, weights_.fc_w, err);
	if (rc != 0) {
		close();
		return rc;
	}
	rc = load_vec1d(raw, {"fc.bias"}, H, false, weights_.fc_b, err);
	if (rc != 0) {
		close();
		return rc;
	}

	rc = load_vec1d(raw, {"norm.weight"}, H, true, weights_.norm_w, err);
	if (rc != 0) {
		close();
		return rc;
	}

	/* Optional own embed_tokens and lm_head */
	if (const SafetensorsRawTensor *ert = find_tensor_alias(raw, {"embed_tokens.weight"})) {
		if (ert->shape.size() != 2u || ert->shape[1] != H || ert->shape[0] == 0u) {
			set_err(err, "invalid EAGLE-3 embed_tokens.weight shape");
			close();
			return -EINVAL;
		}
		if (cfg_.vocab_size == 0u)
			cfg_.vocab_size = static_cast<uint32_t>(ert->shape[0]);
		else if (ert->shape[0] != cfg_.vocab_size) {
			set_err(err, "EAGLE-3 embed_tokens.weight rows != vocab_size");
			close();
			return -EINVAL;
		}
		rc = decode_raw_f32(*ert, weights_.embed_tokens_w, err);
		if (rc != 0) {
			close();
			return rc;
		}
	}

	if (const SafetensorsRawTensor *hrt = find_tensor_alias(raw, {"lm_head.weight"})) {
		if (hrt->shape.size() != 2u || hrt->shape[1] != H || hrt->shape[0] == 0u) {
			set_err(err, "invalid EAGLE-3 lm_head.weight shape");
			close();
			return -EINVAL;
		}
		if (!cfg_.draft_vocab_size_explicit && cfg_.draft_vocab_size == 0u) {
			if (cfg_.vocab_size > 0u && hrt->shape[0] > cfg_.vocab_size) {
				set_err(err, "EAGLE-3 lm_head.weight rows exceed vocab_size");
				close();
				return -EINVAL;
			}
			cfg_.draft_vocab_size = static_cast<uint32_t>(hrt->shape[0]);
		} else if (hrt->shape[0] != cfg_.draft_vocab_size) {
			set_err(err, "EAGLE-3 lm_head.weight rows != draft_vocab_size");
			close();
			return -EINVAL;
		}
		rc = decode_raw_f32(*hrt, weights_.lm_head_w, err);
		if (rc != 0) {
			close();
			return rc;
		}
	}

	/* Optional compressed draft-to-target vocab table `d2t` */
	if (const SafetensorsRawTensor *d2t_rt = find_tensor_alias(raw, {"d2t"})) {
		if (d2t_rt->shape.size() != 1u || d2t_rt->shape[0] == 0u) {
			set_err(err, "invalid EAGLE-3 d2t shape");
			close();
			return -EINVAL;
		}
		const size_t dv = static_cast<size_t>(d2t_rt->shape[0]);
		if (!cfg_.draft_vocab_size_explicit && cfg_.draft_vocab_size == 0u) {
			if (cfg_.vocab_size > 0u && dv > cfg_.vocab_size) {
				set_err(err, "EAGLE-3 d2t length exceeds vocab_size");
				close();
				return -EINVAL;
			}
			cfg_.draft_vocab_size = static_cast<uint32_t>(dv);
		} else if (dv != cfg_.draft_vocab_size) {
			set_err(err, "EAGLE-3 d2t length != draft_vocab_size");
			close();
			return -EINVAL;
		}
		weights_.d2t_target_ids.resize(dv);
		if (d2t_rt->dtype == PlaneDtype::I64) {
			if (d2t_rt->nbytes != dv * 8u) {
				set_err(err, "EAGLE-3 d2t I64 byte mismatch");
				close();
				return -EINVAL;
			}
			for (size_t i = 0u; i < dv; i++) {
				int64_t val = 0;
				std::memcpy(&val, d2t_rt->data + i * 8u, 8u);
				int64_t tid = val;
				if (cfg_.d2t_is_delta) {
					if (__builtin_add_overflow(static_cast<int64_t>(i), val, &tid)) {
						set_err(err, "EAGLE-3 d2t I64 delta overflow");
						close();
						return -EINVAL;
					}
				}
				if (tid < 0 || tid > static_cast<int64_t>(kMaxEagle3Vocab)) {
					set_err(err, "EAGLE-3 d2t entry maps out of int32 vocab range");
					close();
					return -EINVAL;
				}
				weights_.d2t_target_ids[i] = static_cast<int32_t>(tid);
			}
		} else if (d2t_rt->dtype == PlaneDtype::I32) {
			if (d2t_rt->nbytes != dv * 4u) {
				set_err(err, "EAGLE-3 d2t I32 byte mismatch");
				close();
				return -EINVAL;
			}
			for (size_t i = 0u; i < dv; i++) {
				int32_t val = 0;
				std::memcpy(&val, d2t_rt->data + i * 4u, 4u);
				const int64_t tid = cfg_.d2t_is_delta ? (static_cast<int64_t>(i) + val) : val;
				if (tid < 0 || tid > static_cast<int64_t>(kMaxEagle3Vocab)) {
					set_err(err, "EAGLE-3 d2t entry maps out of int32 vocab range");
					close();
					return -EINVAL;
				}
				weights_.d2t_target_ids[i] = static_cast<int32_t>(tid);
			}
		} else {
			set_err(err, "EAGLE-3 d2t must have dtype I64 or I32");
			close();
			return -ENOTSUP;
		}
	}

	if (const SafetensorsRawTensor *t2d_rt = find_tensor_alias(raw, {"t2d"})) {
		if (t2d_rt->shape.size() != 1u ||
		    (t2d_rt->dtype != PlaneDtype::Bool && t2d_rt->dtype != PlaneDtype::U8)) {
			set_err(err, "invalid EAGLE-3 t2d tensor");
			close();
			return -EINVAL;
		}
		const size_t tv = static_cast<size_t>(t2d_rt->shape[0]);
		if (t2d_rt->nbytes != tv) {
			set_err(err, "EAGLE-3 t2d byte mismatch");
			close();
			return -EINVAL;
		}
		if (cfg_.vocab_size > 0u && tv != cfg_.vocab_size) {
			set_err(err, "EAGLE-3 t2d length != vocab_size");
			close();
			return -EINVAL;
		}
		weights_.t2d_mask.assign(t2d_rt->data, t2d_rt->data + tv);
	}
	if (cfg_.draft_vocab_size == 0u && cfg_.vocab_size > 0u)
		cfg_.draft_vocab_size = cfg_.vocab_size;

	/* Decoder layers: upstream single-layer uses `midlayer.*`, multi-layer uses `layers.<i>.*` */
	weights_.layers.resize(cfg_.num_hidden_layers);
	for (uint32_t l = 0u; l < cfg_.num_hidden_layers; l++) {
		Eagle3LayerWeights &lw = weights_.layers[l];
		std::vector<std::string> pfxs;
		if (cfg_.num_hidden_layers == 1u) {
			pfxs.push_back("midlayer.");
			pfxs.push_back("layers.0.");
		} else {
			pfxs.push_back("layers." + std::to_string(l) + ".");
			if (l == 0u)
				pfxs.push_back("midlayer.");
		}
		auto names = [&](const std::string &sub) {
			std::vector<std::string> out_n;
			for (const std::string &p : pfxs)
				out_n.push_back(p + sub);
			return out_n;
		};

		/* Detect layer-0 attention input width (standard EAGLE-3 = 2*H for [embed; hidden]). */
		const SafetensorsRawTensor *qrt = find_tensor_alias(raw, names("self_attn.q_proj.weight"));
		if (!qrt || qrt->shape.size() != 2u || qrt->shape[0] != static_cast<uint64_t>(NH) * HD) {
			set_err(err, "missing or invalid EAGLE-3 self_attn.q_proj.weight on layer " +
					     std::to_string(l));
			close();
			return -EINVAL;
		}
		const uint64_t expected_in = (l == 0u) ? (2ull * H) : static_cast<uint64_t>(H);
		if (qrt->shape[1] != expected_in && !(l == 0u && qrt->shape[1] == H)) {
			set_err(err, "EAGLE-3 self_attn.q_proj.weight in_dim mismatch on layer " +
					     std::to_string(l));
			close();
			return -EINVAL;
		}
		lw.attn_in_dim = static_cast<uint32_t>(qrt->shape[1]);

		if ((rc = load_vec1d(raw, names("input_layernorm.weight"), H, true, lw.input_layernorm_w, err)) != 0 ||
		    (rc = load_vec1d(raw, names("hidden_norm.weight"), H, false, lw.hidden_norm_w, err)) != 0 ||
		    (rc = load_vec1d(raw, names("post_attention_layernorm.weight"), H, true,
				     lw.post_attention_layernorm_w, err)) != 0 ||
		    (rc = load_mat2d(raw, names("self_attn.q_proj.weight"), NH * HD, lw.attn_in_dim, true, lw.q_proj_w,
				     err)) != 0 ||
		    (rc = load_mat2d(raw, names("self_attn.k_proj.weight"), NKV * HD, lw.attn_in_dim, true, lw.k_proj_w,
				     err)) != 0 ||
		    (rc = load_mat2d(raw, names("self_attn.v_proj.weight"), NKV * HD, lw.attn_in_dim, true, lw.v_proj_w,
				     err)) != 0 ||
		    (rc = load_mat2d(raw, names("self_attn.o_proj.weight"), H, NH * HD, true, lw.o_proj_w, err)) != 0 ||
		    (rc = load_vec1d(raw, names("self_attn.q_proj.bias"), NH * HD, false, lw.q_bias, err)) != 0 ||
		    (rc = load_vec1d(raw, names("self_attn.k_proj.bias"), NKV * HD, false, lw.k_bias, err)) != 0 ||
		    (rc = load_vec1d(raw, names("self_attn.v_proj.bias"), NKV * HD, false, lw.v_bias, err)) != 0 ||
		    (rc = load_vec1d(raw, names("self_attn.o_proj.bias"), H, false, lw.o_bias, err)) != 0 ||
		    (rc = load_vec1d(raw, names("self_attn.q_norm.weight"), HD, false, lw.q_norm_w, err)) != 0 ||
		    (rc = load_vec1d(raw, names("self_attn.k_norm.weight"), HD, false, lw.k_norm_w, err)) != 0 ||
		    (rc = load_mat2d(raw, names("mlp.gate_proj.weight"), I, H, true, lw.gate_proj_w, err)) != 0 ||
		    (rc = load_mat2d(raw, names("mlp.up_proj.weight"), I, H, true, lw.up_proj_w, err)) != 0 ||
		    (rc = load_mat2d(raw, names("mlp.down_proj.weight"), H, I, true, lw.down_proj_w, err)) != 0) {
			close();
			return rc;
		}
	}

	loaded_ = true;
	return 0;
}

int Eagle3CpuRunner::init(const Eagle3ModelStore &store, std::string *err, uint32_t target_vocab_size)
{
	if (!store.is_open()) {
		set_err(err, "Eagle3ModelStore is not open");
		return -EINVAL;
	}
	return init(store.config(), store.weights(), err, target_vocab_size);
}

int Eagle3CpuRunner::init(const Eagle3Config &cfg,
			  const Eagle3Weights &weights,
			  std::string *err,
			  uint32_t target_vocab_size)
{
	initialized_ = false;
	cfg_         = cfg;
	weights_     = weights;

	if (cfg_.vocab_size == 0u)
		cfg_.vocab_size = target_vocab_size;
	if (cfg_.draft_vocab_size == 0u)
		cfg_.draft_vocab_size = cfg_.vocab_size;
	if (cfg_.vocab_size == 0u || cfg_.draft_vocab_size == 0u ||
	    cfg_.draft_vocab_size > cfg_.vocab_size) {
		set_err(err, "invalid EAGLE-3 vocab_size / draft_vocab_size");
		return -EINVAL;
	}
	if (weights_.layers.size() != cfg_.num_hidden_layers || weights_.layers.empty() ||
	    weights_.fc_w.empty() || weights_.norm_w.empty()) {
		set_err(err, "incomplete EAGLE-3 weights");
		return -EINVAL;
	}
	if (cfg_.draft_vocab_size < cfg_.vocab_size &&
	    weights_.d2t_target_ids.size() != cfg_.draft_vocab_size) {
		set_err(err, "compressed EAGLE-3 draft_vocab_size requires d2t mapping table");
		return -EINVAL;
	}
	if (!weights_.d2t_target_ids.empty() &&
	    weights_.d2t_target_ids.size() != cfg_.draft_vocab_size) {
		set_err(err, "EAGLE-3 d2t mapping length != draft_vocab_size");
		return -EINVAL;
	}
	for (int32_t tid : weights_.d2t_target_ids) {
		if (tid < 0 || static_cast<uint32_t>(tid) >= cfg_.vocab_size) {
			set_err(err, "EAGLE-3 d2t target token ID out of vocab bounds");
			return -EINVAL;
		}
	}
	if (!weights_.t2d_mask.empty() && weights_.t2d_mask.size() != cfg_.vocab_size) {
		set_err(err, "EAGLE-3 t2d_mask length != vocab_size");
		return -EINVAL;
	}

	kv_cache_.clear();
	kv_cache_.resize(cfg_.num_hidden_layers);
	kv_cap_          = 0u;
	kv_len_          = 0u;
	has_seed_hidden_ = false;
	seed_hidden_.assign(cfg_.hidden_size, 0.0f);
	initialized_     = true;
	return 0;
}

void Eagle3CpuRunner::reset()
{
	kv_len_          = 0u;
	has_seed_hidden_ = false;
	std::fill(seed_hidden_.begin(), seed_hidden_.end(), 0.0f);
}

void Eagle3CpuRunner::ensure_kv_capacity(size_t need_len)
{
	if (need_len <= kv_cap_)
		return;
	size_t new_cap = std::max<size_t>(256u, kv_cap_);
	while (new_cap < need_len)
		new_cap *= 2u;
	const size_t row_elems = static_cast<size_t>(cfg_.num_kv_heads) * cfg_.head_dim;
	for (LayerKv &lkv : kv_cache_) {
		lkv.k.resize(new_cap * row_elems, 0.0f);
		lkv.v.resize(new_cap * row_elems, 0.0f);
	}
	kv_cap_ = new_cap;
}

int Eagle3CpuRunner::forward_steps(const float *emb_rows,
				   const float *hid_rows,
				   uint32_t n_rows,
				   uint32_t pos_base,
				   size_t kv_start,
				   float *out_hidden)
{
	const uint32_t H    = cfg_.hidden_size;
	const uint32_t I    = cfg_.intermediate_size;
	const uint32_t NH   = cfg_.num_attn_heads;
	const uint32_t NKV  = cfg_.num_kv_heads;
	const uint32_t HD   = cfg_.head_dim;
	const uint32_t G    = cfg_.kv_group_size();
	const float    sc   = 1.0f / std::sqrt(static_cast<float>(HD));
	const size_t   kv_w = static_cast<size_t>(NKV) * HD;

	ensure_kv_capacity(kv_start + n_rows);

	std::vector<float> cur(hid_rows, hid_rows + static_cast<size_t>(n_rows) * H);
	std::vector<float> e_norm(static_cast<size_t>(n_rows) * H);
	std::vector<float> h_norm(static_cast<size_t>(n_rows) * H);
	std::vector<float> cat_in(static_cast<size_t>(n_rows) * 2u * H);
	std::vector<float> q(static_cast<size_t>(n_rows) * NH * HD);
	std::vector<float> k(static_cast<size_t>(n_rows) * NKV * HD);
	std::vector<float> v(static_cast<size_t>(n_rows) * NKV * HD);
	std::vector<float> attn_out(static_cast<size_t>(n_rows) * NH * HD);
	std::vector<float> proj(static_cast<size_t>(n_rows) * H);
	std::vector<float> gate(static_cast<size_t>(n_rows) * I);
	std::vector<float> up(static_cast<size_t>(n_rows) * I);

	for (uint32_t l = 0u; l < cfg_.num_hidden_layers; l++) {
		const Eagle3LayerWeights &lw = weights_.layers[l];
		const float *attn_x = nullptr;
		if (l == 0u && lw.attn_in_dim == 2u * H) {
			rmsnorm_rows(emb_rows, lw.input_layernorm_w.data(), n_rows, H, cfg_.rms_eps, e_norm.data());
			rmsnorm_rows(cur.data(), lw.hidden_norm_w.empty() ? nullptr : lw.hidden_norm_w.data(),
				     n_rows, H, cfg_.rms_eps, h_norm.data());
			for (uint32_t r = 0u; r < n_rows; r++) {
				float *dst = cat_in.data() + static_cast<size_t>(r) * 2u * H;
				std::memcpy(dst, e_norm.data() + static_cast<size_t>(r) * H, H * sizeof(float));
				std::memcpy(dst + H, h_norm.data() + static_cast<size_t>(r) * H, H * sizeof(float));
			}
			attn_x = cat_in.data();
		} else {
			rmsnorm_rows(cur.data(), lw.input_layernorm_w.data(), n_rows, H, cfg_.rms_eps, h_norm.data());
			attn_x = h_norm.data();
		}

		matmul_f32(attn_x, lw.q_proj_w.data(), lw.q_bias.empty() ? nullptr : lw.q_bias.data(),
			   n_rows, lw.attn_in_dim, NH * HD, q.data());
		matmul_f32(attn_x, lw.k_proj_w.data(), lw.k_bias.empty() ? nullptr : lw.k_bias.data(),
			   n_rows, lw.attn_in_dim, NKV * HD, k.data());
		matmul_f32(attn_x, lw.v_proj_w.data(), lw.v_bias.empty() ? nullptr : lw.v_bias.data(),
			   n_rows, lw.attn_in_dim, NKV * HD, v.data());

		apply_rope_heads(q.data(), n_rows, NH, HD, pos_base, cfg_.rope_theta, cfg_.rope_neox,
				 lw.q_norm_w.empty() ? nullptr : lw.q_norm_w.data(), cfg_.rms_eps);
		apply_rope_heads(k.data(), n_rows, NKV, HD, pos_base, cfg_.rope_theta, cfg_.rope_neox,
				 lw.k_norm_w.empty() ? nullptr : lw.k_norm_w.data(), cfg_.rms_eps);

		LayerKv &lkv = kv_cache_[l];
		for (uint32_t r = 0u; r < n_rows; r++) {
			std::memcpy(lkv.k.data() + (kv_start + r) * kv_w, k.data() + static_cast<size_t>(r) * kv_w,
				    kv_w * sizeof(float));
			std::memcpy(lkv.v.data() + (kv_start + r) * kv_w, v.data() + static_cast<size_t>(r) * kv_w,
				    kv_w * sizeof(float));
		}

		/* Causal GQA over [0, kv_start + r] */
		for (uint32_t r = 0u; r < n_rows; r++) {
			const size_t k_len = kv_start + r + 1u;
			std::vector<float> scores(k_len);
			for (uint32_t h = 0u; h < NH; h++) {
				const uint32_t kvh = h / G;
				const float   *qh  = q.data() + (static_cast<size_t>(r) * NH + h) * HD;
				float          mx  = -INFINITY;
				for (size_t t = 0u; t < k_len; t++) {
					const float *kh = lkv.k.data() + t * kv_w + static_cast<size_t>(kvh) * HD;
					double       dot = 0.0;
					for (uint32_t d = 0u; d < HD; d++)
						dot += static_cast<double>(qh[d]) * static_cast<double>(kh[d]);
					const float s = static_cast<float>(dot) * sc;
					scores[t]     = s;
					if (s > mx)
						mx = s;
				}
				double denom = 0.0;
				for (size_t t = 0u; t < k_len; t++) {
					scores[t] = std::exp(scores[t] - mx);
					denom += static_cast<double>(scores[t]);
				}
				const float inv = (denom > 0.0) ? static_cast<float>(1.0 / denom) : 0.0f;
				float      *oh  = attn_out.data() + (static_cast<size_t>(r) * NH + h) * HD;
				std::fill(oh, oh + HD, 0.0f);
				for (size_t t = 0u; t < k_len; t++) {
					const float  wt = scores[t] * inv;
					const float *vh = lkv.v.data() + t * kv_w + static_cast<size_t>(kvh) * HD;
					for (uint32_t d = 0u; d < HD; d++)
						oh[d] += wt * vh[d];
				}
			}
		}

		matmul_f32(attn_out.data(), lw.o_proj_w.data(), lw.o_bias.empty() ? nullptr : lw.o_bias.data(),
			   n_rows, NH * HD, H, proj.data());
		for (size_t i = 0u; i < cur.size(); i++)
			cur[i] += proj[i];

		rmsnorm_rows(cur.data(), lw.post_attention_layernorm_w.data(), n_rows, H, cfg_.rms_eps, h_norm.data());
		matmul_f32(h_norm.data(), lw.gate_proj_w.data(), nullptr, n_rows, H, I, gate.data());
		matmul_f32(h_norm.data(), lw.up_proj_w.data(), nullptr, n_rows, H, I, up.data());
		for (size_t i = 0u; i < gate.size(); i++)
			gate[i] = silu_f32(gate[i]) * up[i];
		matmul_f32(gate.data(), lw.down_proj_w.data(), nullptr, n_rows, I, H, proj.data());
		for (size_t i = 0u; i < cur.size(); i++)
			cur[i] += proj[i];
	}

	std::memcpy(out_hidden, cur.data(), cur.size() * sizeof(float));
	return 0;
}

int Eagle3CpuRunner::commit_target_taps(const int32_t *tokens,
					const float *taps,
					uint32_t n_tokens,
					uint32_t pos_base,
					const EmbedFn &embed_fn,
					std::string *err)
{
	if (!initialized_) {
		set_err(err, "Eagle3CpuRunner is not initialized");
		return -ENOTSUP;
	}
	if (n_tokens == 0u)
		return 0;
	if (!tokens || !taps) {
		set_err(err, "null tokens or taps in commit_target_taps");
		return -EINVAL;
	}
	for (uint32_t i = 0u; i < n_tokens; i++) {
		if (tokens[i] < 0 || static_cast<uint32_t>(tokens[i]) >= cfg_.vocab_size) {
			set_err(err, "token out of range in EAGLE-3 commit_target_taps");
			return -EINVAL;
		}
	}
	const uint32_t H     = cfg_.hidden_size;
	const uint32_t fc_in = weights_.n_taps * weights_.target_hidden_size;
	size_t         bytes = 0u;
	if (!checked_mul(n_tokens, fc_in, bytes))
		return -EINVAL;

	const bool     use_prev = has_seed_hidden_ && pos_base > 0u;
	const uint32_t n_adv    = (use_prev ? 1u : 0u) + (n_tokens - 1u);
	if (n_adv > 0u && !embed_fn && weights_.embed_tokens_w.empty()) {
		set_err(err, "EAGLE-3 has no embed_tokens table and no embed_fn callback");
		return -EINVAL;
	}

	/* Project all n_tokens tap rows through fc -> fused [n_tokens, H]. */
	std::vector<float> fused(static_cast<size_t>(n_tokens) * H);
	matmul_f32(taps, weights_.fc_w.data(), weights_.fc_b.empty() ? nullptr : weights_.fc_b.data(),
		   n_tokens, fc_in, H, fused.data());

	/*
	 * EAGLE-3 step alignment: at sequence position p, the drafter consumes
	 * [embed(tok_{p+1}) ; fused_hidden(pos=p)]. When committing a batch of tokens
	 * [tok_0 .. tok_{n-1}] at positions [pos_base .. pos_base + n - 1]:
	 *   - If we already have a previous seed_hidden_ from pos_base - 1, pair it with tok_0.
	 *   - Pair fused[0 .. n - 2] with tok_1 .. tok_{n - 1}.
	 *   - Save fused[n - 1] as the new seed_hidden_ for the upcoming anchor token!
	 */
	if (n_adv > 0u) {
		std::vector<int32_t> adv_toks;
		adv_toks.reserve(n_adv);
		std::vector<float> adv_hid(static_cast<size_t>(n_adv) * H);
		uint32_t           dst_row = 0u;
		if (use_prev) {
			adv_toks.push_back(tokens[0]);
			std::memcpy(adv_hid.data(), seed_hidden_.data(), H * sizeof(float));
			dst_row = 1u;
		}
		for (uint32_t i = 0u; i + 1u < n_tokens; i++) {
			adv_toks.push_back(tokens[i + 1u]);
			std::memcpy(adv_hid.data() + static_cast<size_t>(dst_row + i) * H,
				    fused.data() + static_cast<size_t>(i) * H, H * sizeof(float));
		}

		std::vector<float> adv_emb(static_cast<size_t>(n_adv) * H);
		if (embed_fn) {
			embed_fn(adv_toks.data(), n_adv, adv_emb.data());
		} else if (!weights_.embed_tokens_w.empty()) {
			for (uint32_t r = 0u; r < n_adv; r++) {
				const int32_t t = adv_toks[r];
				if (t < 0 || static_cast<uint32_t>(t) >= cfg_.vocab_size) {
					set_err(err, "token out of range in EAGLE-3 commit_target_taps");
					return -EINVAL;
				}
				std::memcpy(adv_emb.data() + static_cast<size_t>(r) * H,
					    weights_.embed_tokens_w.data() + static_cast<size_t>(t) * H,
					    H * sizeof(float));
			}
		} else {
			set_err(err, "EAGLE-3 has no embed_tokens table and no embed_fn callback");
			return -EINVAL;
		}

		std::vector<float> dummy_out(static_cast<size_t>(n_adv) * H);
		const uint32_t     adv_pos = use_prev ? (pos_base - 1u) : pos_base;
		int rc = forward_steps(adv_emb.data(), adv_hid.data(), n_adv, adv_pos, kv_len_, dummy_out.data());
		if (rc != 0)
			return rc;
		kv_len_ += n_adv;
	}

	std::memcpy(seed_hidden_.data(), fused.data() + static_cast<size_t>(n_tokens - 1u) * H, H * sizeof(float));
	has_seed_hidden_ = true;
	return 0;
}

int Eagle3CpuRunner::rollback_kv(size_t new_kv_len, std::string *err)
{
	if (!initialized_)
		return 0;
	if (new_kv_len > kv_len_) {
		set_err(err, "cannot roll EAGLE-3 KV cache forward past kv_len");
		return -ERANGE;
	}
	if (new_kv_len < kv_len_)
		has_seed_hidden_ = false;
	kv_len_ = new_kv_len;
	if (new_kv_len == 0u)
		has_seed_hidden_ = false;
	return 0;
}

int Eagle3CpuRunner::draft_chain(int32_t anchor_token,
				 uint32_t pos,
				 uint32_t n_steps,
				 const EmbedFn &embed_fn,
				 const HeadFn &head_fn,
				 std::vector<int32_t> &out_tokens,
				 std::vector<float> *out_logits,
				 std::string *err)
{
	out_tokens.clear();
	if (out_logits)
		out_logits->clear();
	if (!initialized_) {
		set_err(err, "Eagle3CpuRunner is not initialized");
		return -ENOTSUP;
	}
	if (anchor_token < 0 || static_cast<uint32_t>(anchor_token) >= cfg_.vocab_size) {
		set_err(err, "anchor_token out of range for EAGLE-3 vocab_size");
		return -EINVAL;
	}
	if (n_steps == 0u)
		return 0;
	if (pos == 0u) {
		set_err(err, "EAGLE-3 draft_chain requires pos >= 1");
		return -EINVAL;
	}
	if (!has_seed_hidden_) {
		set_err(err, "EAGLE-3 has no committed target hidden state to seed draft_chain");
		return -EINVAL;
	}

	const uint32_t H        = cfg_.hidden_size;
	const uint32_t V        = cfg_.vocab_size;
	const uint32_t DV       = cfg_.effective_draft_vocab();
	const bool     use_d2t  = !weights_.d2t_target_ids.empty();
	const size_t   saved_kv = kv_len_;

	std::vector<int32_t> drafted;
	drafted.reserve(n_steps);
	std::vector<float> full_logits;
	if (out_logits)
		full_logits.assign(static_cast<size_t>(n_steps) * V, -INFINITY);

	std::vector<float> cur_hid = seed_hidden_;
	std::vector<float> next_hid(H);
	std::vector<float> emb_row(H);
	std::vector<float> norm_out(H);
	std::vector<float> step_logits(DV);

	int32_t cur_tok = anchor_token;
	for (uint32_t s = 0u; s < n_steps; s++) {
		if (embed_fn) {
			embed_fn(&cur_tok, 1u, emb_row.data());
		} else if (!weights_.embed_tokens_w.empty()) {
			std::memcpy(emb_row.data(),
				    weights_.embed_tokens_w.data() + static_cast<size_t>(cur_tok) * H,
				    H * sizeof(float));
		} else {
			set_err(err, "EAGLE-3 has no embed_tokens table and no embed_fn callback");
			return -EINVAL;
		}

		int rc = forward_steps(emb_row.data(), cur_hid.data(), 1u, (pos - 1u) + s, saved_kv + s, next_hid.data());
		if (rc != 0)
			return rc;

		rmsnorm_rows(next_hid.data(), weights_.norm_w.data(), 1u, H, cfg_.rms_eps, norm_out.data());
		if (!weights_.lm_head_w.empty()) {
			matmul_f32(norm_out.data(), weights_.lm_head_w.data(), nullptr, 1u, H, DV, step_logits.data());
		} else if (head_fn && DV == V) {
			head_fn(norm_out.data(), 1u, step_logits.data());
		} else {
			set_err(err, "EAGLE-3 has no lm_head table and no compatible head_fn callback");
			return -EINVAL;
		}

		uint32_t best_d = 0u;
		float    best_v = -INFINITY;
		for (uint32_t i = 0u; i < DV; i++) {
			const float val = step_logits[i];
			if (!std::isfinite(val)) {
				set_err(err, "EAGLE-3 produced non-finite draft logit");
				return -ERANGE;
			}
			if (val > best_v) {
				best_v = val;
				best_d = i;
			}
		}
		const int32_t next_tok = use_d2t ? weights_.d2t_target_ids[best_d] : static_cast<int32_t>(best_d);
		if (next_tok < 0 || static_cast<uint32_t>(next_tok) >= V) {
			set_err(err, "EAGLE-3 mapped draft token out of target vocab range");
			return -ERANGE;
		}
		if (out_logits) {
			float *dst = full_logits.data() + static_cast<size_t>(s) * V;
			if (use_d2t) {
				for (uint32_t i = 0u; i < DV; i++)
					dst[weights_.d2t_target_ids[i]] = step_logits[i];
			} else {
				std::memcpy(dst, step_logits.data(), static_cast<size_t>(V) * sizeof(float));
			}
		}

		drafted.push_back(next_tok);
		cur_tok = next_tok;
		cur_hid.swap(next_hid);
	}

	/* Temporary draft KV rows live at [saved_kv .. saved_kv + n_steps); kv_len_ remains saved_kv. */
	out_tokens = std::move(drafted);
	if (out_logits)
		*out_logits = std::move(full_logits);
	return 0;
}

} /* namespace cinder */
