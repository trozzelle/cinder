/*
 * Cinder: engine/lora.cpp
 *
 * Zero-dependency multi-format LoRA adapter loader (HF PEFT safetensors,
 * MLX-LM adapters.safetensors, GGUF LoRA), CLI spec parser, fused-projection
 * target binding resolver, SHA-256 content fingerprinting, and CPU FP32 residual.
 */

#include "lora.h"
#include "ggml_dequant.h"
#include "gguf.h"
#include "hf_config.h"
#include "json.h"
#include "safetensors_hf.h"

#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sys/stat.h>

namespace cinder
{
namespace
{

constexpr float kFp16MaxFinite = 65504.0f;
constexpr uint32_t kMaxLoraRank = 2048u;

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool starts_with(std::string_view s, std::string_view pfx)
{
	return s.size() >= pfx.size() && s.substr(0u, pfx.size()) == pfx;
}

bool ends_with(std::string_view s, std::string_view suf)
{
	return s.size() >= suf.size() && s.substr(s.size() - suf.size()) == suf;
}

bool is_valid_adapter_name(std::string_view name)
{
	if (name.empty() || name.size() > 128u || name[0] == '-')
		return false;
	for (unsigned char c : name) {
		if (!(std::isalnum(c) || c == '_' || c == '-' || c == '.'))
			return false;
	}
	return true;
}

std::string strip_peft_prefixes(std::string s)
{
	static constexpr const char *kPrefixes[] = {
		"base_model.model.",
		"base_model.",
	};
	bool changed = true;
	while (changed) {
		changed = false;
		for (const char *p : kPrefixes) {
			const size_t n = std::strlen(p);
			if (s.size() > n && s.compare(0u, n, p) == 0) {
				s.erase(0u, n);
				changed = true;
			}
		}
	}
	return s;
}

/*
 * Map a module stem (e.g. "model.layers.0.self_attn.q_proj", "layers.0.mlp.gate_proj",
 * "lm_head", or GGML canonical "blk.0.attn_q.weight") into canonical Cinder name + LoraSlotKey.
 */
bool canonicalize_lora_module(const std::string &raw_stem, const ModelConfig *cfg,
                              std::string &out_canon, LoraSlotKey &out_key)
{
	/* 1. Already canonical GGML name (e.g. "blk.0.attn_q.weight" or "blk.0.attn_q" or "output.weight"). */
	std::string candidate = raw_stem;
	if (starts_with(candidate, "blk.") || candidate == "output" ||
	    candidate == "output.weight") {
		if (!ends_with(candidate, ".weight"))
			candidate += ".weight";
		const LoraSlotKey k = lora_slot_key_from_canonical(candidate);
		if (k.valid()) {
			out_canon = std::move(candidate);
			out_key = k;
			return true;
		}
	}

	/* 2. HF / PEFT / MLX-LM module path: strip base_model/model prefixes, append .weight, map via hf_map_to_canonical. */
	std::string stripped = hf_strip_prefix(strip_peft_prefixes(raw_stem));
	if (!ends_with(stripped, ".weight"))
		stripped += ".weight";

	ModelConfig fallback_cfg{};
	const ModelConfig &use_cfg = cfg ? *cfg : fallback_cfg;
	std::string canon;
	if (hf_map_to_canonical(stripped, use_cfg, canon)) {
		const LoraSlotKey k = lora_slot_key_from_canonical(canon);
		if (k.valid()) {
			out_canon = std::move(canon);
			out_key = k;
			return true;
		}
	}
	return false;
}

/* Decode a raw safetensors 2D matrix [rows, cols] into FP32 (optional transpose to [cols, rows]). */
int decode_st_matrix_f32(const SafetensorsRawTensor &rt, bool transpose, std::vector<float> &out,
                         uint32_t &out_rows, uint32_t &out_cols, std::string *err)
{
	if (rt.shape.size() != 2u || rt.shape[0] == 0u || rt.shape[1] == 0u ||
	    rt.shape[0] > 0xFFFFFFFFull || rt.shape[1] > 0xFFFFFFFFull) {
		set_err(err, "LoRA tensor '" + rt.raw_name + "' must be a non-empty 2D matrix");
		return -EINVAL;
	}
	const uint32_t R = static_cast<uint32_t>(rt.shape[0]);
	const uint32_t C = static_cast<uint32_t>(rt.shape[1]);
	const size_t nelem = static_cast<size_t>(R) * static_cast<size_t>(C);
	size_t elem_bytes = 0u;
	if (rt.dtype == PlaneDtype::F32)
		elem_bytes = 4u;
	else if (rt.dtype == PlaneDtype::F16 || rt.dtype == PlaneDtype::BF16)
		elem_bytes = 2u;
	else {
		set_err(err, "unsupported LoRA tensor dtype for '" + rt.raw_name +
		                     "' (expected F32, F16, or BF16)");
		return -ENOTSUP;
	}
	if (!rt.data || rt.nbytes != nelem * elem_bytes) {
		set_err(err, "LoRA tensor byte size mismatch for '" + rt.raw_name + "'");
		return -EINVAL;
	}

	out.resize(nelem);
	auto read_elem = [&](size_t idx) -> float {
		if (rt.dtype == PlaneDtype::F32) {
			float v = 0.0f;
			std::memcpy(&v, rt.data + idx * 4u, 4u);
			return v;
		}
		const uint16_t bits = read_u16_le(rt.data + idx * 2u);
		return (rt.dtype == PlaneDtype::F16) ? f16_to_f32(bits) : bf16_to_f32(bits);
	};

	if (!transpose) {
		for (size_t i = 0u; i < nelem; i++) {
			const float v = read_elem(i);
			if (!std::isfinite(v)) {
				set_err(err, "LoRA tensor '" + rt.raw_name + "' contains NaN/Inf");
				return -EINVAL;
			}
			out[i] = v;
		}
		out_rows = R;
		out_cols = C;
	} else {
		for (uint32_t r = 0u; r < R; r++) {
			for (uint32_t c = 0u; c < C; c++) {
				const float v = read_elem(static_cast<size_t>(r) * C +
				                          static_cast<size_t>(c));
				if (!std::isfinite(v)) {
					set_err(err, "LoRA tensor '" + rt.raw_name +
					                     "' contains NaN/Inf");
					return -EINVAL;
				}
				out[static_cast<size_t>(c) * R + static_cast<size_t>(r)] = v;
			}
		}
		out_rows = C;
		out_cols = R;
	}
	return 0;
}

void pack_f32_to_f16_clamped(const std::vector<float> &src, std::vector<uint16_t> &dst)
{
	dst.resize(src.size());
	for (size_t i = 0u; i < src.size(); i++) {
		const float v = std::clamp(src[i], -kFp16MaxFinite, kFp16MaxFinite);
		dst[i] = f32_to_f16(v);
	}
}

void compute_adapter_fingerprint(LoraAdapter &adapter)
{
	CC_SHA256_CTX ctx;
	CC_SHA256_Init(&ctx);
	auto update_bytes = [&](const void *p, size_t n) {
		const auto *b = static_cast<const uint8_t *>(p);
		size_t off = 0u;
		while (off < n) {
			const size_t chunk = std::min<size_t>(n - off, 1u << 30);
			CC_SHA256_Update(&ctx, b + off, static_cast<CC_LONG>(chunk));
			off += chunk;
		}
	};
	auto update_u32 = [&](uint32_t v) { update_bytes(&v, sizeof(v)); };

	static constexpr char kTag[] = "cinder:lora-fp:v1";
	update_bytes(kTag, sizeof(kTag) - 1u);
	update_u32(static_cast<uint32_t>(adapter.format));
	update_u32(static_cast<uint32_t>(adapter.tensors.size()));
	for (const LoraTensor &t : adapter.tensors) {
		update_u32(static_cast<uint32_t>(t.key.layer_idx));
		update_u32(static_cast<uint32_t>(t.key.target));
		update_u32(t.in_dim);
		update_u32(t.out_dim);
		update_u32(t.rank);
		uint32_t scale_bits = 0u;
		std::memcpy(&scale_bits, &t.base_scale, sizeof(scale_bits));
		update_u32(scale_bits);
		update_bytes(t.a_f16.data(), t.a_f16.size() * sizeof(uint16_t));
		update_bytes(t.b_f16.data(), t.b_f16.size() * sizeof(uint16_t));
	}
	unsigned char digest[CC_SHA256_DIGEST_LENGTH]{};
	CC_SHA256_Final(digest, &ctx);
	std::memcpy(adapter.content_fingerprint.data(), digest, adapter.content_fingerprint.size());
}

/* Match pattern map entries (PEFT rank_pattern / alpha_pattern) on exact key or '.' boundary. */
bool lookup_peft_pattern(const JsonValue *pat_obj, const std::string &stem, double &out_val)
{
	if (!pat_obj || !pat_obj->is_object())
		return false;
	/* Match exact key or longest dotted module suffix matching PEFT's `(.*\.)?<key>$` rule. */
	size_t best_len = 0u;
	bool found = false;
	for (const auto &kv : pat_obj->as_object()) {
		if (!kv.second.is_number() || kv.first.empty())
			continue;
		const std::string &pat = kv.first;
		const bool match = (stem == pat) || (stem.size() > pat.size() &&
		                                     stem[stem.size() - pat.size() - 1u] == '.' &&
		                                     ends_with(stem, pat));
		if (match) {
			if (!found || pat.size() > best_len) {
				best_len = pat.size();
				out_val = kv.second.as_double();
				found = true;
			}
		}
	}
	return found;
}

int load_gguf_lora_adapter(const std::string &path, const ModelConfig *cfg, LoraAdapter &out,
                           std::string *err)
{
	GgufFile gf;
	int rc = gf.open(path, err);
	if (rc != 0)
		return rc;

	std::string gen_type;
	std::string adapter_type;
	(void)gf.get_string("general.type", gen_type);
	(void)gf.get_string("adapter.type", adapter_type);
	if (!gen_type.empty() && gen_type != "adapter") {
		set_err(err, "GGUF file is not a LoRA adapter (general.type='" + gen_type + "')");
		return -EINVAL;
	}
	if (!adapter_type.empty() && adapter_type != "lora") {
		set_err(err,
		        "unsupported GGUF adapter.type '" + adapter_type + "' (expected lora)");
		return -ENOTSUP;
	}

	float lora_alpha = 0.0f;
	const bool has_alpha = gf.get_f32("adapter.lora.alpha", lora_alpha);
	if (has_alpha && (!std::isfinite(lora_alpha) || lora_alpha <= 0.0f)) {
		set_err(err, "GGUF LoRA adapter.lora.alpha must be positive finite");
		return -EINVAL;
	}

	struct GgufPair {
		const TensorView *a = nullptr;
		const TensorView *b = nullptr;
	};
	std::map<std::string, GgufPair> pairs;
	std::string unknown_gguf_tensor;
	gf.for_each_tensor([&](const std::string &name, const TensorView &tv) {
		if (ends_with(name, ".lora_a")) {
			pairs[name.substr(0u, name.size() - 7u)].a = &tv;
		} else if (ends_with(name, ".lora_b")) {
			pairs[name.substr(0u, name.size() - 7u)].b = &tv;
		} else if (unknown_gguf_tensor.empty()) {
			unknown_gguf_tensor = name;
		}
	});
	if (!unknown_gguf_tensor.empty()) {
		set_err(err, "unsupported GGUF LoRA tensor entry '" + unknown_gguf_tensor + "'");
		return -ENOTSUP;
	}
	if (pairs.empty()) {
		set_err(err, "GGUF LoRA adapter contains no *.lora_a / *.lora_b tensors");
		return -EINVAL;
	}

	out = LoraAdapter{};
	out.path = path;
	out.format = LoraFormat::GgufLora;

	for (const auto &[stem, pair] : pairs) {
		if (!pair.a || !pair.b) {
			set_err(err, "incomplete GGUF LoRA pair for '" + stem + "'");
			return -EINVAL;
		}
		std::string canon;
		LoraSlotKey key{};
		if (!canonicalize_lora_module(stem, cfg, canon, key)) {
			set_err(err, "unsupported GGUF LoRA target tensor '" + stem + "'");
			return -ENOTSUP;
		}
		if (cfg && key.layer_idx >= 0 &&
		    static_cast<uint32_t>(key.layer_idx) >= cfg->n_layers) {
			set_err(err, "LoRA layer index " + std::to_string(key.layer_idx) +
			                     " out of range for model n_layers=" +
			                     std::to_string(cfg->n_layers));
			return -EINVAL;
		}

		const TensorView &ta = *pair.a;
		const TensorView &tb = *pair.b;
		if (ta.ndims != 2u || tb.ndims != 2u) {
			set_err(err, "GGUF LoRA tensor pair '" + stem + "' must be 2D");
			return -EINVAL;
		}
		/*
		 * GGUF dims are [ne0 (inner), ne1 (outer)]:
		 *   lora_a: ne0 = in_dim, ne1 = rank -> row-major [rank, in_dim]
		 *   lora_b: ne0 = rank,   ne1 = out_dim -> row-major [out_dim, rank]
		 */
		const uint64_t in_dim = ta.dims[0];
		const uint64_t rank_a = ta.dims[1];
		const uint64_t rank_b = tb.dims[0];
		const uint64_t out_dim = tb.dims[1];
		if (in_dim == 0u || out_dim == 0u || rank_a == 0u || rank_a != rank_b ||
		    rank_a > kMaxLoraRank || in_dim > 0xFFFFFFFFull || out_dim > 0xFFFFFFFFull) {
			set_err(err, "invalid GGUF LoRA dimensions for '" + stem + "'");
			return -EINVAL;
		}

		std::vector<float> af32, bf32;
		if (load_tensor_f32(&ta, af32) != 0 || load_tensor_f32(&tb, bf32) != 0) {
			set_err(err, "failed to decode GGUF LoRA tensors for '" + stem + "'");
			return -EINVAL;
		}
		for (float v : af32) {
			if (!std::isfinite(v)) {
				set_err(err, "GGUF LoRA tensor '" + ta.name + "' contains NaN/Inf");
				return -EINVAL;
			}
		}
		for (float v : bf32) {
			if (!std::isfinite(v)) {
				set_err(err, "GGUF LoRA tensor '" + tb.name + "' contains NaN/Inf");
				return -EINVAL;
			}
		}

		LoraTensor lt;
		lt.key = key;
		lt.canonical_name = std::move(canon);
		lt.in_dim = static_cast<uint32_t>(in_dim);
		lt.out_dim = static_cast<uint32_t>(out_dim);
		lt.rank = static_cast<uint32_t>(rank_a);
		/* llama.cpp convention: scale = alpha / rank (or 1.0 if alpha omitted). */
		lt.base_scale = has_alpha ? (lora_alpha / static_cast<float>(lt.rank)) : 1.0f;
		pack_f32_to_f16_clamped(af32, lt.a_f16);
		pack_f32_to_f16_clamped(bf32, lt.b_f16);
		out.max_rank = std::max(out.max_rank, lt.rank);
		out.tensors.push_back(std::move(lt));
	}

	std::sort(out.tensors.begin(), out.tensors.end(),
	          [](const LoraTensor &x, const LoraTensor &y) { return x.key < y.key; });
	for (size_t i = 1u; i < out.tensors.size(); i++) {
		if (out.tensors[i].key == out.tensors[i - 1u].key) {
			set_err(err,
			        "duplicate LoRA target '" + out.tensors[i].canonical_name + "'");
			return -EINVAL;
		}
	}
	compute_adapter_fingerprint(out);
	return 0;
}

int load_safetensors_lora_adapter(const std::string &path, const ModelConfig *cfg, LoraAdapter &out,
                                  std::string *err)
{
	struct stat st = {};
	if (::stat(path.c_str(), &st) != 0) {
		set_err(err, "cannot stat LoRA adapter path: " + path);
		return -errno;
	}
	const bool is_dir = S_ISDIR(st.st_mode);
	const std::string dir = is_dir ? path : hf_parent_dir(path);

	/* Read optional adapter_config.json (required for PEFT alpha/rslora; standard for MLX-LM). */
	JsonValue acfg;
	bool has_acfg = false;
	{
		std::string raw_cfg;
		const std::string cfg_path = hf_join_path(dir, "adapter_config.json");
		if (hf_read_file_string(cfg_path, raw_cfg)) {
			if (json_parse(raw_cfg, acfg, err) != 0 || !acfg.is_object()) {
				set_err(err, "invalid adapter_config.json in " + dir);
				return -EINVAL;
			}
			has_acfg = true;
		}
	}

	/* Choose target safetensors file when `path` is a directory. */
	std::string st_target = path;
	if (is_dir) {
		const std::string peft_file = hf_join_path(dir, "adapter_model.safetensors");
		const std::string mlx_file = hf_join_path(dir, "adapters.safetensors");
		struct stat fst = {};
		if (::stat(peft_file.c_str(), &fst) == 0 && S_ISREG(fst.st_mode))
			st_target = peft_file;
		else if (::stat(mlx_file.c_str(), &fst) == 0 && S_ISREG(fst.st_mode))
			st_target = mlx_file;
	}

	SafetensorsHfArchive archive;
	int rc = archive.open_weights_only(st_target, err);
	if (rc != 0)
		return rc;

	/* Scan tensor entries first so MLX-LM vs HF PEFT format detection is exact before config parsing. */
	struct StPair {
		const SafetensorsRawTensor *a = nullptr;
		const SafetensorsRawTensor *b = nullptr;
	};
	std::map<std::string, StPair> pairs;
	bool saw_peft_suffix = false;
	bool saw_mlx_suffix = false;

	for (const auto &[raw_name, rt] : archive.raw_tensors()) {
		if (ends_with(raw_name, ".lora_A.weight")) {
			pairs[raw_name.substr(0u, raw_name.size() - 14u)].a = &rt;
			saw_peft_suffix = true;
		} else if (ends_with(raw_name, ".lora_B.weight")) {
			pairs[raw_name.substr(0u, raw_name.size() - 14u)].b = &rt;
			saw_peft_suffix = true;
		} else if (ends_with(raw_name, ".lora_A.default.weight")) {
			pairs[raw_name.substr(0u, raw_name.size() - 22u)].a = &rt;
			saw_peft_suffix = true;
		} else if (ends_with(raw_name, ".lora_B.default.weight")) {
			pairs[raw_name.substr(0u, raw_name.size() - 22u)].b = &rt;
			saw_peft_suffix = true;
		} else if (ends_with(raw_name, ".lora_a")) {
			pairs[raw_name.substr(0u, raw_name.size() - 7u)].a = &rt;
			saw_mlx_suffix = true;
		} else if (ends_with(raw_name, ".lora_b")) {
			pairs[raw_name.substr(0u, raw_name.size() - 7u)].b = &rt;
			saw_mlx_suffix = true;
		} else if (ends_with(raw_name, ".lora_a.weight")) {
			pairs[raw_name.substr(0u, raw_name.size() - 14u)].a = &rt;
			saw_mlx_suffix = true;
		} else if (ends_with(raw_name, ".lora_b.weight")) {
			pairs[raw_name.substr(0u, raw_name.size() - 14u)].b = &rt;
			saw_mlx_suffix = true;
		} else {
			set_err(err, "unsupported LoRA safetensors entry '" + raw_name + "'");
			return -ENOTSUP;
		}
	}

	if (pairs.empty()) {
		set_err(err, "LoRA safetensors archive contains no LoRA A/B pairs");
		return -EINVAL;
	}
	if (saw_peft_suffix && saw_mlx_suffix) {
		set_err(err, "LoRA safetensors archive mixes HF PEFT (.lora_A/.lora_B) and MLX-LM "
		             "(.lora_a/.lora_b) tensor conventions");
		return -EINVAL;
	}

	/* Detect MLX-LM vs HF PEFT after inspecting tensor conventions. */
	bool is_mlx_lm = saw_mlx_suffix;
	if (!saw_peft_suffix && has_acfg && acfg.find("lora_parameters") &&
	    acfg.find("lora_parameters")->is_object()) {
		is_mlx_lm = true;
	} else if (!saw_peft_suffix && ends_with(st_target, "adapters.safetensors")) {
		is_mlx_lm = true;
	}

	double peft_r = 0.0;
	double peft_alpha = 0.0;
	bool peft_rslora = false;
	const JsonValue *rank_pattern = nullptr;
	const JsonValue *alpha_pattern = nullptr;
	double mlx_scale = 1.0;

	if (is_mlx_lm) {
		if (has_acfg) {
			if (const JsonValue *lp = acfg.find("lora_parameters");
			    lp && lp->is_object()) {
				if (const JsonValue *sv = lp->find("scale"); sv && sv->is_number())
					mlx_scale = sv->as_double();
			} else if (const JsonValue *sv = acfg.find("scale");
			           sv && sv->is_number()) {
				mlx_scale = sv->as_double();
			}
		}
		if (!std::isfinite(mlx_scale) || mlx_scale <= 0.0) {
			set_err(err, "MLX-LM LoRA scale must be positive finite");
			return -EINVAL;
		}
	} else if (has_acfg) {
		if (const JsonValue *pt = acfg.find("peft_type");
		    pt && pt->is_string() && pt->as_string() != "LORA") {
			set_err(err, "unsupported PEFT adapter type '" + pt->as_string() +
			                     "' (expected LORA)");
			return -ENOTSUP;
		}
		if (const JsonValue *rv = acfg.find("r"); rv && rv->is_number())
			peft_r = rv->as_double();
		if (const JsonValue *av = acfg.find("lora_alpha"); av && av->is_number())
			peft_alpha = av->as_double();
		if (const JsonValue *rs = acfg.find("use_rslora"); rs && rs->is_bool())
			peft_rslora = rs->as_bool();
		rank_pattern = acfg.find("rank_pattern");
		alpha_pattern = acfg.find("alpha_pattern");
		if (peft_r < 0.0 || !std::isfinite(peft_r) || peft_alpha < 0.0 ||
		    !std::isfinite(peft_alpha)) {
			set_err(err, "invalid r / lora_alpha in adapter_config.json");
			return -EINVAL;
		}
	}

	out = LoraAdapter{};
	out.path = path;
	out.format = is_mlx_lm ? LoraFormat::MlxLm : LoraFormat::HfPeft;

	for (const auto &[stem, pair] : pairs) {
		if (!pair.a || !pair.b) {
			set_err(err, "incomplete LoRA A/B pair for '" + stem + "'");
			return -EINVAL;
		}
		std::string canon;
		LoraSlotKey key{};
		if (!canonicalize_lora_module(stem, cfg, canon, key)) {
			set_err(err, "unsupported LoRA target module '" + stem + "'");
			return -ENOTSUP;
		}
		if (cfg && key.layer_idx >= 0 &&
		    static_cast<uint32_t>(key.layer_idx) >= cfg->n_layers) {
			set_err(err, "LoRA layer index " + std::to_string(key.layer_idx) +
			                     " out of range for model n_layers=" +
			                     std::to_string(cfg->n_layers));
			return -EINVAL;
		}

		/*
		 * Canonical memory layout is:
		 *   A: [rank, in_dim]
		 *   B: [out_dim, rank]
		 * MLX-LM stores lora_a [in_dim, rank] and lora_b [rank, out_dim], so transpose both.
		 * HF PEFT nn.Linear layers always store lora_A as [rank, in_dim] and lora_B as
		 * [out_dim, rank], with forward delta (x @ A^T) @ B^T * scaling regardless of
		 * fan_in_fan_out (which only transposes B @ A when folding into transposed Conv1D
		 * base weights; all Cinder base projections use standard [out_dim, in_dim] layout).
		 */
		std::vector<float> af32, bf32;
		uint32_t a_rows = 0u, a_cols = 0u, b_rows = 0u, b_cols = 0u;
		if (is_mlx_lm) {
			rc = decode_st_matrix_f32(*pair.a, /*transpose=*/true, af32, a_rows, a_cols,
			                          err);
			if (rc != 0)
				return rc;
			rc = decode_st_matrix_f32(*pair.b, /*transpose=*/true, bf32, b_rows, b_cols,
			                          err);
			if (rc != 0)
				return rc;
		} else {
			rc = decode_st_matrix_f32(*pair.a, /*transpose=*/false, af32, a_rows,
			                          a_cols, err);
			if (rc != 0)
				return rc;
			rc = decode_st_matrix_f32(*pair.b, /*transpose=*/false, bf32, b_rows,
			                          b_cols, err);
			if (rc != 0)
				return rc;
		}

		/* Verify rank match: A is [rank, in_dim], B is [out_dim, rank]. */
		if (a_rows == 0u || a_rows != b_cols || a_rows > kMaxLoraRank) {
			set_err(err, "LoRA rank mismatch for '" + stem + "' (A=[" +
			                     std::to_string(a_rows) + "," + std::to_string(a_cols) +
			                     "], B=[" + std::to_string(b_rows) + "," +
			                     std::to_string(b_cols) + "])");
			return -EINVAL;
		}

		float eff_base_scale = 1.0f;
		if (is_mlx_lm) {
			eff_base_scale = static_cast<float>(mlx_scale);
		} else {
			const std::string pat_key = strip_peft_prefixes(stem);
			double r_eff = (peft_r > 0.0) ? peft_r : static_cast<double>(a_rows);
			double alpha_eff = (peft_alpha > 0.0) ? peft_alpha : r_eff;
			(void)lookup_peft_pattern(rank_pattern, pat_key, r_eff);
			(void)lookup_peft_pattern(alpha_pattern, pat_key, alpha_eff);
			if (!std::isfinite(r_eff) || r_eff <= 0.0 || !std::isfinite(alpha_eff) ||
			    alpha_eff <= 0.0) {
				set_err(err, "invalid per-module rank/alpha for '" + stem + "'");
				return -EINVAL;
			}
			if (static_cast<uint32_t>(std::llround(r_eff)) != a_rows) {
				set_err(err, "LoRA rank in adapter_config.json (" +
				                     std::to_string(r_eff) +
				                     ") disagrees with tensor rank (" +
				                     std::to_string(a_rows) + ") for '" + stem +
				                     "'");
				return -EINVAL;
			}
			const double denom = peft_rslora ? std::sqrt(r_eff) : r_eff;
			eff_base_scale = static_cast<float>(alpha_eff / denom);
		}
		if (!std::isfinite(eff_base_scale) || eff_base_scale <= 0.0f) {
			set_err(err, "computed non-finite LoRA scale for '" + stem + "'");
			return -EINVAL;
		}

		LoraTensor lt;
		lt.key = key;
		lt.canonical_name = std::move(canon);
		lt.rank = a_rows;
		lt.in_dim = a_cols;
		lt.out_dim = b_rows;
		lt.base_scale = eff_base_scale;
		pack_f32_to_f16_clamped(af32, lt.a_f16);
		pack_f32_to_f16_clamped(bf32, lt.b_f16);
		out.max_rank = std::max(out.max_rank, lt.rank);
		out.tensors.push_back(std::move(lt));
	}

	std::sort(out.tensors.begin(), out.tensors.end(),
	          [](const LoraTensor &x, const LoraTensor &y) { return x.key < y.key; });
	for (size_t i = 1u; i < out.tensors.size(); i++) {
		if (out.tensors[i].key == out.tensors[i - 1u].key) {
			set_err(err,
			        "duplicate LoRA target '" + out.tensors[i].canonical_name + "'");
			return -EINVAL;
		}
	}
	compute_adapter_fingerprint(out);
	return 0;
}

} /* namespace */

const char *lora_format_name(LoraFormat fmt)
{
	switch (fmt) {
	case LoraFormat::HfPeft:
		return "hf_peft";
	case LoraFormat::MlxLm:
		return "mlx_lm";
	case LoraFormat::GgufLora:
		return "gguf_lora";
	case LoraFormat::Unknown:
		break;
	}
	return "unknown";
}

const char *lora_target_name(LoraTarget target)
{
	switch (target) {
	case LoraTarget::AttnQ:
		return "attn_q";
	case LoraTarget::AttnK:
		return "attn_k";
	case LoraTarget::AttnV:
		return "attn_v";
	case LoraTarget::AttnO:
		return "attn_output";
	case LoraTarget::AttnQkv:
		return "attn_qkv";
	case LoraTarget::AttnGate:
		return "attn_gate";
	case LoraTarget::AttnQA:
		return "attn_q_a";
	case LoraTarget::AttnQB:
		return "attn_q_b";
	case LoraTarget::AttnKvAMqa:
		return "attn_kv_a_mqa";
	case LoraTarget::AttnKvB:
		return "attn_kv_b";
	case LoraTarget::FfnGate:
		return "ffn_gate";
	case LoraTarget::FfnUp:
		return "ffn_up";
	case LoraTarget::FfnDown:
		return "ffn_down";
	case LoraTarget::FfnGateUp:
		return "ffn_gate_up";
	case LoraTarget::SsmOut:
		return "ssm_out";
	case LoraTarget::LmHead:
		return "lm_head";
	case LoraTarget::Unknown:
		break;
	}
	return "unknown";
}

LoraSlotKey lora_slot_key_from_canonical(std::string_view canon_name)
{
	if (canon_name == "output.weight")
		return LoraSlotKey{-1, LoraTarget::LmHead};
	if (!starts_with(canon_name, "blk."))
		return LoraSlotKey{};
	const size_t dot = canon_name.find('.', 4u);
	if (dot == std::string_view::npos || dot <= 4u)
		return LoraSlotKey{};
	uint64_t layer = 0u;
	for (size_t i = 4u; i < dot; i++) {
		if (canon_name[i] < '0' || canon_name[i] > '9')
			return LoraSlotKey{};
		layer = layer * 10u + static_cast<uint64_t>(canon_name[i] - '0');
		if (layer > 65535u)
			return LoraSlotKey{};
	}
	const std::string_view sub = canon_name.substr(dot + 1u);
	LoraTarget t = LoraTarget::Unknown;
	if (sub == "attn_q.weight")
		t = LoraTarget::AttnQ;
	else if (sub == "attn_k.weight")
		t = LoraTarget::AttnK;
	else if (sub == "attn_v.weight")
		t = LoraTarget::AttnV;
	else if (sub == "attn_output.weight")
		t = LoraTarget::AttnO;
	else if (sub == "attn_qkv.weight")
		t = LoraTarget::AttnQkv;
	else if (sub == "attn_gate.weight")
		t = LoraTarget::AttnGate;
	else if (sub == "attn_q_a.weight")
		t = LoraTarget::AttnQA;
	else if (sub == "attn_q_b.weight")
		t = LoraTarget::AttnQB;
	else if (sub == "attn_kv_a_mqa.weight")
		t = LoraTarget::AttnKvAMqa;
	else if (sub == "attn_kv_b.weight")
		t = LoraTarget::AttnKvB;
	else if (sub == "ffn_gate.weight")
		t = LoraTarget::FfnGate;
	else if (sub == "ffn_up.weight")
		t = LoraTarget::FfnUp;
	else if (sub == "ffn_down.weight")
		t = LoraTarget::FfnDown;
	else if (sub == "ffn_gate_up.weight")
		t = LoraTarget::FfnGateUp;
	else if (sub == "ssm_out.weight")
		t = LoraTarget::SsmOut;
	if (t == LoraTarget::Unknown)
		return LoraSlotKey{};
	return LoraSlotKey{static_cast<int32_t>(layer), t};
}

const LoraTensor *LoraAdapter::find_tensor(LoraSlotKey key) const
{
	auto it = std::lower_bound(
		tensors.begin(), tensors.end(), key,
		[](const LoraTensor &t, const LoraSlotKey &k) { return t.key < k; });
	if (it != tensors.end() && it->key == key)
		return &(*it);
	return nullptr;
}

bool parse_lora_spec(std::string_view s, LoraSpec &out, std::string *err)
{
	out = LoraSpec{};
	if (s.empty()) {
		set_err(err, "empty LoRA specification");
		return false;
	}

	/* Optional leading "<name>=" (only when prefix before '=' is a valid adapter name and has no '/'). */
	std::string_view rest = s;
	if (const size_t eq = s.find('='); eq != std::string_view::npos) {
		const std::string_view candidate = s.substr(0u, eq);
		if (candidate.find('/') == std::string_view::npos) {
			if (!is_valid_adapter_name(candidate)) {
				set_err(err, "invalid LoRA adapter name '" +
				                     std::string(candidate) +
				                     "' (allowed: [A-Za-z0-9_.-], cannot start "
				                     "with '-')");
				return false;
			}
			out.name = std::string(candidate);
			out.default_active = false;
			rest = s.substr(eq + 1u);
		}
	}

	if (rest.empty()) {
		set_err(err, "missing LoRA adapter path");
		return false;
	}

	/*
	 * Optional trailing ":<scale>". When the suffix after the last ':' parses as a
	 * numeric / floating-point literal, require it to be finite and within float range
	 * (rejecting ":nan", ":inf", ":1e99" rather than treating them as part of the path).
	 */
	out.scale = 1.0f;
	if (const size_t colon = rest.rfind(':');
	    colon != std::string_view::npos && colon > 0u && colon + 1u < rest.size()) {
		const std::string_view tail = rest.substr(colon + 1u);
		if (tail.find('/') == std::string_view::npos &&
		    !std::isspace(static_cast<unsigned char>(tail[0]))) {
			const std::string tail_str(tail);
			char *end = nullptr;
			errno = 0;
			const double dv = std::strtod(tail_str.c_str(), &end);
			const bool parsed_entire_token =
				(end != tail_str.c_str() &&
			         end == tail_str.c_str() + tail_str.size());
			if (parsed_entire_token) {
				if ((errno == ERANGE && std::fabs(dv) > 1.0) ||
				    !std::isfinite(dv) ||
				    std::fabs(dv) > static_cast<double>(
							    std::numeric_limits<float>::max())) {
					set_err(err, "LoRA scale must be a finite float: '" +
					                     tail_str + "'");
					return false;
				}
				out.scale = static_cast<float>(dv);
				rest = rest.substr(0u, colon);
			}
		}
	}

	if (rest.empty()) {
		set_err(err, "missing LoRA adapter path");
		return false;
	}
	out.path = std::string(rest);
	return true;
}

bool resolve_lora_target_for_model(const LoraTensor &t, const ModelConfig &cfg,
                                   bool layer_has_fused_qkv, bool layer_has_fused_gate_up,
                                   ResolvedLoraTarget &out, std::string *err)
{
	out = ResolvedLoraTarget{};
	if (!t.key.valid()) {
		set_err(err, "invalid LoRA tensor key");
		return false;
	}
	if (t.key.layer_idx >= 0 && static_cast<uint32_t>(t.key.layer_idx) >= cfg.n_layers) {
		set_err(err, "LoRA layer index out of bounds");
		return false;
	}

	if (layer_has_fused_qkv &&
	    (t.key.target == LoraTarget::AttnQ || t.key.target == LoraTarget::AttnK ||
	     t.key.target == LoraTarget::AttnV)) {
		const uint32_t q_dim = cfg.n_heads * cfg.head_dim;
		const uint32_t kv_dim = cfg.n_kv_heads * cfg.head_dim;
		out.base_key = LoraSlotKey{t.key.layer_idx, LoraTarget::AttnQkv};
		if (t.key.target == LoraTarget::AttnQ) {
			if (t.out_dim != q_dim) {
				set_err(err, "LoRA attn_q out_dim mismatch against fused attn_qkv");
				return false;
			}
			out.out_offset = 0u;
		} else if (t.key.target == LoraTarget::AttnK) {
			if (t.out_dim != kv_dim) {
				set_err(err, "LoRA attn_k out_dim mismatch against fused attn_qkv");
				return false;
			}
			out.out_offset = q_dim;
		} else {
			if (t.out_dim != kv_dim) {
				set_err(err, "LoRA attn_v out_dim mismatch against fused attn_qkv");
				return false;
			}
			out.out_offset = q_dim + kv_dim;
		}
		out.out_dim = t.out_dim;
		return true;
	}

	if (layer_has_fused_gate_up &&
	    (t.key.target == LoraTarget::FfnGate || t.key.target == LoraTarget::FfnUp)) {
		const uint32_t d_ff = cfg.d_ff;
		if (t.out_dim != d_ff) {
			set_err(err,
			        "LoRA ffn_gate/ffn_up out_dim mismatch against fused ffn_gate_up");
			return false;
		}
		out.base_key = LoraSlotKey{t.key.layer_idx, LoraTarget::FfnGateUp};
		out.out_offset = (t.key.target == LoraTarget::FfnGate) ? 0u : d_ff;
		out.out_dim = d_ff;
		return true;
	}

	out.base_key = t.key;
	out.out_offset = 0u;
	out.out_dim = t.out_dim;
	return true;
}

int load_lora_adapter(const std::string &path, const ModelConfig *cfg, LoraAdapter &out,
                      std::string *err)
{
	if (path.empty()) {
		set_err(err, "empty LoRA adapter path");
		return -EINVAL;
	}
	struct stat st = {};
	if (::stat(path.c_str(), &st) != 0) {
		set_err(err,
		        "cannot access LoRA adapter path '" + path + "': " + std::strerror(errno));
		return -errno;
	}
	if (S_ISREG(st.st_mode) && ends_with(path, ".gguf"))
		return load_gguf_lora_adapter(path, cfg, out, err);
	return load_safetensors_lora_adapter(path, cfg, out, err);
}

void lora_add_residual_cpu(const float *x, uint32_t n_tokens, uint32_t in_dim, const float *a_f32,
                           const float *b_f32, uint32_t rank, uint32_t out_dim, uint32_t out_stride,
                           uint32_t out_offset, float eff_scale, float *y)
{
	if (!x || !a_f32 || !b_f32 || !y || n_tokens == 0u || rank == 0u || in_dim == 0u ||
	    out_dim == 0u || eff_scale == 0.0f)
		return;
	std::vector<float> tmp(static_cast<size_t>(n_tokens) * rank, 0.0f);
	for (uint32_t t = 0u; t < n_tokens; t++) {
		const float *xt = x + static_cast<size_t>(t) * in_dim;
		float *tt = tmp.data() + static_cast<size_t>(t) * rank;
		for (uint32_t r = 0u; r < rank; r++) {
			const float *ar = a_f32 + static_cast<size_t>(r) * in_dim;
			double acc = 0.0;
			for (uint32_t k = 0u; k < in_dim; k++)
				acc += static_cast<double>(xt[k]) * static_cast<double>(ar[k]);
			tt[r] = static_cast<float>(acc);
		}
	}
	for (uint32_t t = 0u; t < n_tokens; t++) {
		const float *tt = tmp.data() + static_cast<size_t>(t) * rank;
		float *yt = y + static_cast<size_t>(t) * out_stride + out_offset;
		for (uint32_t o = 0u; o < out_dim; o++) {
			const float *bo = b_f32 + static_cast<size_t>(o) * rank;
			double acc = 0.0;
			for (uint32_t r = 0u; r < rank; r++)
				acc += static_cast<double>(tt[r]) * static_cast<double>(bo[r]);
			yt[o] += eff_scale * static_cast<float>(acc);
		}
	}
}

} /* namespace cinder */
