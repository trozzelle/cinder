/*
 * Cinder Stage 2b.3a: engine/mlx_safetensors.cpp
 *
 * Mmap-backed single- and multi-shard MLX Affine safetensors loader +
 * open_model_store() auto-detector.
 */
#include "mlx_safetensors.h"
#include "ggml_dequant.h"
#include "gguf.h"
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

bool read_file_string(const std::string &path, std::string &out)
{
	std::ifstream f(path, std::ios::binary);
	if (!f.is_open())
		return false;
	std::ostringstream ss;
	ss << f.rdbuf();
	out = ss.str();
	return true;
}

std::string join_path(const std::string &dir, const std::string &name)
{
	if (dir.empty())
		return name;
	if (dir.back() == '/')
		return dir + name;
	return dir + "/" + name;
}

std::string parent_dir(const std::string &path)
{
	size_t slash = path.find_last_of('/');
	if (slash == std::string::npos)
		return ".";
	if (slash == 0)
		return "/";
	return path.substr(0, slash);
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

bool checked_mul_size(size_t a, size_t b, size_t &out)
{
	return !__builtin_mul_overflow(a, b, &out);
}

bool is_float_raw_dtype_u8(uint8_t dt)
{
	return dt == 1u || dt == 2u || dt == 3u; /* F32 / F16 / BF16 */
}

size_t raw_dtype_bytes(uint8_t dt)
{
	switch (dt) {
	case 1: return 4u; /* F32 */
	case 2: return 2u; /* F16 */
	case 3: return 2u; /* BF16 */
	case 4: return 4u; /* U32 */
	case 5: return 4u; /* I32 */
	case 6: return 1u; /* U8 */
	default: return 0u;
	}
}

float read_scalar_f32(const uint8_t *p, uint8_t dt, size_t idx)
{
	if (dt == 1) { /* F32 */
		float v = 0.0f;
		std::memcpy(&v, p + idx * 4u, 4u);
		return v;
	}
	if (dt == 2) { /* F16 */
		uint16_t h = 0;
		std::memcpy(&h, p + idx * 2u, 2u);
		return f16_to_f32(h);
	}
	if (dt == 3) { /* BF16 */
		uint16_t b = 0;
		std::memcpy(&b, p + idx * 2u, 2u);
		return bf16_to_f32(b);
	}
	return 0.0f;
}

GgmlType mlx_quant_type(uint32_t bits, uint32_t group_size)
{
	if (bits == 4u) {
		if (group_size == 32u)  return GgmlType::MLX_Q4_G32;
		if (group_size == 64u)  return GgmlType::MLX_Q4_G64;
		if (group_size == 128u) return GgmlType::MLX_Q4_G128;
	} else if (bits == 8u) {
		if (group_size == 32u)  return GgmlType::MLX_Q8_G32;
		if (group_size == 64u)  return GgmlType::MLX_Q8_G64;
		if (group_size == 128u) return GgmlType::MLX_Q8_G128;
	}
	return GgmlType::Unknown;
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
			if (x >= 0) {
				out = static_cast<uint32_t>(x);
				return true;
			}
		}
	}
	if (b && b != a) {
		if (const JsonValue *v = b->find(key); v && v->is_number()) {
			int64_t x = v->as_int(-1);
			if (x >= 0) {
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

std::string strip_hf_prefix(const std::string &raw)
{
	std::string s = raw;
	if (starts_with(s, "language_model."))
		s.erase(0, std::strlen("language_model."));
	if (starts_with(s, "model."))
		s.erase(0, std::strlen("model."));
	return s;
}

bool is_vision_key(const std::string &raw)
{
	return starts_with(raw, "vision_tower.") ||
	       starts_with(raw, "visual.") ||
	       starts_with(raw, "vision_model.") ||
	       starts_with(raw, "mm_projector.") ||
	       starts_with(raw, "multi_modal_projector.");
}

/* Strip .weight / .scales / .biases suffix to find logical parameter stem. */
bool split_quant_suffix(const std::string &name, std::string &stem, std::string &suffix)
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

/* Expected input dimension (row width) for known canonical weight stems to
 * unambiguously disambiguate mixed-bit (4-bit vs 8-bit) and group_size. */
uint64_t expected_in_dim_for_canonical(const std::string &canon, const ModelConfig &cfg)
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
	if (ends_with(canon, ".attn_output.weight"))
		return static_cast<uint64_t>(cfg.n_heads) * cfg.head_dim;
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

/* Map HF stripped key (without language_model./model.) to canonical Cinder tensor name. */
bool map_hf_to_canonical(const std::string &stripped,
			 const ModelConfig &cfg,
			 std::string &out_canon,
			 int32_t *out_expert_idx = nullptr,
			 std::string *out_expert_kind = nullptr,
			 uint32_t *out_expert_layer = nullptr)
{
	if (out_expert_idx)
		*out_expert_idx = -1;

	if (stripped == "embed_tokens.weight") { out_canon = "token_embd.weight"; return true; }
	if (stripped == "norm.weight")         { out_canon = "output_norm.weight"; return true; }
	if (stripped == "lm_head.weight")      { out_canon = "output.weight"; return true; }

	/* MTP block: mtp.layers.0.* or mtp.* -> blk.<n_layers>.* / blk.<n_layers>.nextn.* */
	if (starts_with(stripped, "mtp.")) {
		std::string rest = stripped.substr(4u);
		const std::string pfx = "blk." + std::to_string(cfg.n_layers) + ".";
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
		/* Fall through into standard layer mapping targeting layer cfg.n_layers */
		std::string fake = "layers." + std::to_string(cfg.n_layers) + "." + rest;
		return map_hf_to_canonical(fake, cfg, out_canon, out_expert_idx,
					   out_expert_kind, out_expert_layer);
	}

	if (!starts_with(stripped, "layers."))
		return false;
	size_t dot = stripped.find('.', 7u);
	if (dot == std::string::npos)
		return false;
	uint32_t layer = 0;
	for (size_t i = 7u; i < dot; i++) {
		char c = stripped[i];
		if (c < '0' || c > '9')
			return false;
		layer = layer * 10u + static_cast<uint32_t>(c - '0');
	}
	std::string sub = stripped.substr(dot + 1u);
	std::string pfx = "blk." + std::to_string(layer) + ".";

	/* Norms */
	if (sub == "input_layernorm.weight")          { out_canon = pfx + "attn_norm.weight"; return true; }
	if (sub == "post_attention_layernorm.weight") { out_canon = pfx + "post_attention_norm.weight"; return true; }

	/* Full self-attention */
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

	/* Qwen3.5+ Linear Attention (Gated DeltaNet) */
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

	/* Dense MLP */
	if (sub == "mlp.gate_proj.weight") { out_canon = pfx + "ffn_gate.weight"; return true; }
	if (sub == "mlp.up_proj.weight")   { out_canon = pfx + "ffn_up.weight"; return true; }
	if (sub == "mlp.down_proj.weight") { out_canon = pfx + "ffn_down.weight"; return true; }

	/* MoE Router & Shared Expert & Switch-MLP */
	if (sub == "mlp.gate.weight")                   { out_canon = pfx + "ffn_gate_inp.weight"; return true; }
	if (sub == "mlp.switch_mlp.gate_proj.weight")   { out_canon = pfx + "ffn_gate_exps.weight"; return true; }
	if (sub == "mlp.switch_mlp.up_proj.weight")     { out_canon = pfx + "ffn_up_exps.weight"; return true; }
	if (sub == "mlp.switch_mlp.down_proj.weight")   { out_canon = pfx + "ffn_down_exps.weight"; return true; }
	if (sub == "mlp.shared_expert_gate.weight")     { out_canon = pfx + "ffn_gate_inp_shexp.weight"; return true; }
	if (sub == "mlp.shared_expert.gate_proj.weight"){ out_canon = pfx + "ffn_gate_shexp.weight"; return true; }
	if (sub == "mlp.shared_expert.up_proj.weight")  { out_canon = pfx + "ffn_up_shexp.weight"; return true; }
	if (sub == "mlp.shared_expert.down_proj.weight"){ out_canon = pfx + "ffn_down_shexp.weight"; return true; }

	/* Per-expert MoE: mlp.experts.<e>.{gate,up,down}_proj.weight */
	if (starts_with(sub, "mlp.experts.")) {
		size_t edot = sub.find('.', 12u);
		if (edot != std::string::npos) {
			uint32_t eidx = 0;
			bool ok = (edot > 12u);
			for (size_t i = 12u; i < edot; i++) {
				char c = sub[i];
				if (c < '0' || c > '9') { ok = false; break; }
				eidx = eidx * 10u + static_cast<uint32_t>(c - '0');
			}
			if (ok) {
				std::string proj = sub.substr(edot + 1u);
				std::string kind;
				if (proj == "gate_proj.weight") kind = "gate";
				else if (proj == "up_proj.weight") kind = "up";
				else if (proj == "down_proj.weight") kind = "down";
				if (!kind.empty()) {
					out_canon = pfx + "ffn_" + kind + "_exps.weight";
					if (out_expert_idx)   *out_expert_idx   = static_cast<int32_t>(eidx);
					if (out_expert_kind)  *out_expert_kind  = kind;
					if (out_expert_layer) *out_expert_layer = layer;
					return true;
				}
			}
		}
	}

	/* qwen4exp mHC / QSA / PLE pass-through canonical names if present in safetensors */
	if (starts_with(sub, "hc_") || starts_with(sub, "ple_") ||
	    starts_with(sub, "indexer_") || starts_with(sub, "indexer.")) {
		out_canon = pfx + sub;
		return true;
	}

	return false;
}

bool is_zero_centered_norm(ArchKind arch, const std::string &canon)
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

} /* namespace */

MlxSafetensorsStore::~MlxSafetensorsStore()
{
	close();
}

void MlxSafetensorsStore::close()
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
	recipes_.clear();
	recipe_index_.clear();
}

int MlxSafetensorsStore::open_shard(const std::string &file_path, std::string *err)
{
	int fd = ::open(file_path.c_str(), O_RDONLY);
	if (fd < 0) {
		set_err(err, "failed to open safetensors shard " + file_path);
		return -errno;
	}
	struct stat st{};
	if (fstat(fd, &st) != 0 || st.st_size < 16) {
		int e = errno ? errno : EINVAL;
		::close(fd);
		set_err(err, "invalid or truncated safetensors shard " + file_path);
		return -e;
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

		RawDtype dt = RawDtype::Unknown;
		const std::string &dts = dtv->as_string();
		if (dts == "F32")       dt = RawDtype::F32;
		else if (dts == "F16")  dt = RawDtype::F16;
		else if (dts == "BF16") dt = RawDtype::BF16;
		else if (dts == "U32")  dt = RawDtype::U32;
		else if (dts == "I32")  dt = RawDtype::I32;
		else if (dts == "U8")   dt = RawDtype::U8;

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

		RawTensor rt;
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

		size_t eb = raw_dtype_bytes(static_cast<uint8_t>(dt));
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

int MlxSafetensorsStore::build_config_from_json(std::string *err)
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
	else {
		set_err(err, "unsupported MLX model_type: '" + mtype + "'");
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
	cfg_.rotary_dim = static_cast<uint32_t>(std::lround(cfg_.head_dim * partial_rotary));
	if (cfg_.rotary_dim == 0u || cfg_.rotary_dim > cfg_.head_dim)
		cfg_.rotary_dim = cfg_.head_dim;

	cfg_.rope_neox = (cfg_.arch != ArchKind::Llama);

	/* MoE fields */
	get_u32_any(tc, rt, "num_experts", cfg_.n_experts);
	get_u32_any(tc, rt, "num_experts_per_tok", cfg_.n_experts_used);
	get_u32_any(tc, rt, "moe_intermediate_size", cfg_.d_ff_expert);
	get_u32_any(tc, rt, "shared_expert_intermediate_size", cfg_.d_ff_shared);
	if (cfg_.n_experts > 0u && cfg_.arch == ArchKind::Qwen35)
		cfg_.arch = ArchKind::Qwen35Moe;
	if (cfg_.d_ff_shared > 0u)
		cfg_.has_shared_expert = true;
	get_bool_any(tc, rt, "norm_topk_prob", cfg_.expert_weights_norm);

	/* Hybrid Gated DeltaNet fields */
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

	/* qwen4exp hyper-connections / QSA fields if present */
	get_u32_any(tc, rt, "hc_mult", cfg_.hc_mult);
	get_u32_any(tc, rt, "hc_low_rank", cfg_.hc_low_rank);
	get_u32_any(tc, rt, "indexer_n_heads", cfg_.indexer_n_heads);
	get_u32_any(tc, rt, "indexer_head_dim", cfg_.indexer_head_dim);
	get_u32_any(tc, rt, "indexer_top_k", cfg_.indexer_top_k);

	if (cfg_.vocab_size == 0u || cfg_.n_layers == 0u || cfg_.d_model == 0u ||
	    cfg_.n_heads == 0u || cfg_.head_dim == 0u) {
		set_err(err, "incomplete model dimensions in config.json");
		return -EINVAL;
	}
	return 0;
}

int MlxSafetensorsStore::build_canonical_recipes(std::string *err)
{
	/* Read top-level default MLX quantization parameters */
	uint32_t def_bits = 4u;
	uint32_t def_group = 64u;
	const JsonValue *qcfg = config_json_.find("quantization");
	if (!qcfg || !qcfg->is_object())
		qcfg = config_json_.find("quantization_config");

	bool qcfg_is_mlx_affine = false;
	if (qcfg && qcfg->is_object()) {
		const JsonValue *bv = qcfg->find("bits");
		const JsonValue *gv = qcfg->find("group_size");
		const JsonValue *qm = qcfg->find("quant_method");
		const bool non_mlx_method = (qm && qm->is_string() &&
					     qm->as_string() != "affine" &&
					     qm->as_string() != "mlx");
		if (!non_mlx_method && bv && bv->is_number() && gv && gv->is_number()) {
			qcfg_is_mlx_affine = true;
			def_bits = static_cast<uint32_t>(bv->as_int(4));
			def_group = static_cast<uint32_t>(gv->as_int(64));
		}
	}
	bool has_mlx_affine_tensors = false;
	for (const auto &kv : raw_tensors_) {
		if (ends_with(kv.first, ".biases")) {
			std::string stem = kv.first.substr(0u, kv.first.size() - 7u);
			auto it_w = raw_tensors_.find(stem + ".weight");
			auto it_s = raw_tensors_.find(stem + ".scales");
			if (it_w != raw_tensors_.end() && it_w->second.dtype == RawDtype::U32 &&
			    it_s != raw_tensors_.end()) {
				has_mlx_affine_tensors = true;
				break;
			}
		}
	}
	const bool has_mlx_quant = qcfg_is_mlx_affine || has_mlx_affine_tensors;

	auto infer_quant = [&](const std::string &raw_stem,
			       const std::string &canon,
			       const RawTensor &w,
			       const RawTensor &sc,
			       uint32_t &out_bits,
			       uint32_t &out_group) -> bool {
		if (w.shape.size() < 2u || sc.shape.size() != w.shape.size())
			return false;
		for (size_t i = 0; i + 1u < w.shape.size(); i++) {
			if (sc.shape[i] != w.shape[i])
				return false;
		}
		uint64_t w_cols = w.shape.back();
		uint64_t s_cols = sc.shape.back();
		if (w_cols == 0u || s_cols == 0u)
			return false;

		auto dims_match = [&](uint32_t b, uint32_t g) -> bool {
			uint64_t in_w = 0u, in_s = 0u;
			return checked_mul_u64(w_cols, static_cast<uint64_t>(32u / b), in_w) &&
			       checked_mul_u64(s_cols, static_cast<uint64_t>(g), in_s) &&
			       in_w == in_s;
		};

		/* 1. Per-tensor explicit override in config.json quantization map */
		if (qcfg && qcfg->is_object()) {
			const JsonValue *ov = qcfg->find(raw_stem);
			if (!ov) {
				std::string stripped_stem = strip_hf_prefix(raw_stem);
				ov = qcfg->find(stripped_stem);
				if (!ov)
					ov = qcfg->find("model." + stripped_stem);
			}
			if (ov && ov->is_object()) {
				uint32_t ob = def_bits, og = def_group;
				if (const JsonValue *b = ov->find("bits"); b && b->is_number())
					ob = static_cast<uint32_t>(b->as_int(def_bits));
				if (const JsonValue *g = ov->find("group_size"); g && g->is_number())
					og = static_cast<uint32_t>(g->as_int(def_group));
				if ((ob == 4u || ob == 8u) && (og == 32u || og == 64u || og == 128u) &&
				    dims_match(ob, og)) {
					out_bits = ob;
					out_group = og;
					return true;
				}
			}
		}

		/* 2. Exact inference from known canonical input dimension (handles mixed-bit cleanly!) */
		uint64_t exp_in = expected_in_dim_for_canonical(canon, cfg_);
		if (exp_in > 0u && (exp_in % w_cols) == 0u && (exp_in % s_cols) == 0u) {
			uint64_t pack = exp_in / w_cols;
			uint64_t gs   = exp_in / s_cols;
			if ((pack == 8u || pack == 4u) && (gs == 32u || gs == 64u || gs == 128u)) {
				out_bits  = static_cast<uint32_t>(32u / pack);
				out_group = static_cast<uint32_t>(gs);
				return true;
			}
		}

		/* 3. Default bits/group_size from config.json */
		if ((def_bits == 4u || def_bits == 8u) &&
		    (def_group == 32u || def_group == 64u || def_group == 128u) &&
		    dims_match(def_bits, def_group)) {
			out_bits = def_bits;
			out_group = def_group;
			return true;
		}

		/* 4. Fallback scan over supported (bits, group_size) pairs */
		const uint32_t kBits[] = {4u, 8u};
		const uint32_t kGroups[] = {64u, 32u, 128u};
		for (uint32_t b : kBits) {
			for (uint32_t g : kGroups) {
				if (dims_match(b, g)) {
					out_bits = b;
					out_group = g;
					return true;
				}
			}
		}
		return false;
	};

	/* Collect per-expert recipes to stack into 3D [in, out, E] */
	struct ExpertKey {
		uint32_t    layer;
		std::string kind; /* gate / up / down */
		bool operator<(const ExpertKey &o) const
		{
			return layer != o.layer ? layer < o.layer : kind < o.kind;
		}
	};
	std::map<ExpertKey, std::map<uint32_t, TensorRecipe>> per_expert_map;

	auto build_single_recipe = [&](const std::string &raw_name,
				       const std::string &canon,
				       const RawTensor &rt,
				       TensorRecipe &rec) -> int {
		rec = TensorRecipe{};
		rec.view.name = canon;
		rec.primary   = rt;

		std::string raw_stem, raw_suf;
		bool has_suf = split_quant_suffix(raw_name, raw_stem, raw_suf);

		/* Case 1: MLX Affine quantized weight (U32 + sibling .scales + .biases) */
		if (has_suf && raw_suf == "weight" && rt.dtype == RawDtype::U32) {
			auto it_s = raw_tensors_.find(raw_stem + ".scales");
			auto it_b = raw_tensors_.find(raw_stem + ".biases");
			if (it_s == raw_tensors_.end() || it_b == raw_tensors_.end()) {
				set_err(err, "quantized weight '" + raw_name + "' missing .scales or .biases");
				return -EINVAL;
			}
			if (!is_float_raw_dtype_u8(static_cast<uint8_t>(it_s->second.dtype)) ||
			    !is_float_raw_dtype_u8(static_cast<uint8_t>(it_b->second.dtype))) {
				set_err(err, "unsupported .scales/.biases dtype on '" + raw_name + "'");
				return -EINVAL;
			}
			if (it_b->second.shape != it_s->second.shape) {
				set_err(err, "mismatched .scales and .biases shape on '" + raw_name + "'");
				return -EINVAL;
			}
			uint32_t bits = 0, gs = 0;
			if (!infer_quant(raw_stem, canon, rt, it_s->second, bits, gs)) {
				set_err(err, "unsupported MLX affine quant shape on '" + raw_name + "'");
				return -EINVAL;
			}
			GgmlType gt = mlx_quant_type(bits, gs);
			if (gt == GgmlType::Unknown) {
				set_err(err, "unsupported MLX (bits, group_size) on '" + raw_name + "'");
				return -ENOTSUP;
			}
			rec.transform  = TransformKind::MlxAffine;
			rec.scales     = it_s->second;
			rec.biases     = it_b->second;
			rec.bits       = bits;
			rec.group_size = gs;

			uint64_t in_dim = 0u;
			if (!checked_mul_u64(rt.shape.back(), static_cast<uint64_t>(32u / bits), in_dim)) {
				set_err(err, "quantized input dim overflow on '" + raw_name + "'");
				return -EINVAL;
			}
			rec.view.type   = gt;
			rec.view.ndims  = static_cast<uint32_t>(rt.shape.size());
			const size_t row_b = ggml_row_nbytes(gt, in_dim);
			if (rt.shape.size() == 2u) {
				uint64_t total_b = 0u;
				if (!checked_mul_u64(row_b, rt.shape[0], total_b) ||
				    total_b > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
					set_err(err, "quantized tensor byte size overflow on '" + raw_name + "'");
					return -EINVAL;
				}
				rec.view.dims[0] = in_dim;
				rec.view.dims[1] = rt.shape[0];
				rec.view.dims[2] = 1u;
				rec.view.dims[3] = 1u;
				rec.view.nbytes  = static_cast<size_t>(total_b);
			} else if (rt.shape.size() == 3u) {
				/* [E, out, in_packed] -> GGML {in, out, E} */
				uint64_t rows_e = 0u, total_b = 0u;
				if (!checked_mul_u64(rt.shape[0], rt.shape[1], rows_e) ||
				    !checked_mul_u64(row_b, rows_e, total_b) ||
				    total_b > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
					set_err(err, "quantized 3D tensor byte size overflow on '" + raw_name + "'");
					return -EINVAL;
				}
				rec.view.dims[0] = in_dim;
				rec.view.dims[1] = rt.shape[1];
				rec.view.dims[2] = rt.shape[0];
				rec.view.dims[3] = 1u;
				rec.view.nbytes  = static_cast<size_t>(total_b);
			} else {
				set_err(err, "unexpected quantized tensor rank on '" + raw_name + "'");
				return -EINVAL;
			}
			rec.view.data = rt.data; /* sentinel non-null; materialized on upload */
			return 0;
		}

		/* Case 2: Special numerical transforms for Qwen3.5+ */
		if (ends_with(canon, ".ssm_a") || ends_with(canon, ".ssm_conv1d.weight") ||
		    is_zero_centered_norm(cfg_.arch, canon) ||
		    ends_with(canon, ".ssm_dt.bias") || ends_with(canon, ".ssm_norm.weight")) {
			if (!is_float_raw_dtype_u8(static_cast<uint8_t>(rt.dtype))) {
				set_err(err, "unsupported non-float dtype on transformed tensor '" + raw_name + "'");
				return -EINVAL;
			}
		}

		if (ends_with(canon, ".ssm_a")) {
			if (rt.shape.size() != 1u) {
				set_err(err, "unexpected ssm_a rank on '" + raw_name + "'");
				return -EINVAL;
			}
			uint64_t nb = 0u;
			if (!checked_mul_u64(rt.shape[0], 4u, nb) ||
			    nb > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
				set_err(err, "ssm_a byte size overflow on '" + raw_name + "'");
				return -EINVAL;
			}
			rec.transform    = TransformKind::NegExpF32;
			rec.view.type    = GgmlType::F32;
			rec.view.ndims   = 1u;
			rec.view.dims[0] = rt.shape[0];
			rec.view.nbytes  = static_cast<size_t>(nb);
			rec.view.data    = rt.data;
			return 0;
		}
		if (ends_with(canon, ".ssm_conv1d.weight")) {
			if (rt.shape.size() < 2u || rt.shape.size() > 3u) {
				set_err(err, "unexpected conv1d shape on '" + raw_name + "'");
				return -EINVAL;
			}
			uint64_t C = rt.shape[0];
			uint64_t K = 0u;
			if (rt.shape.size() == 3u) {
				if (rt.shape[1] == 1u)
					K = rt.shape[2];
				else if (rt.shape[2] == 1u)
					K = rt.shape[1];
				else {
					set_err(err, "3D conv1d weight must have a singleton dim on '" + raw_name + "'");
					return -EINVAL;
				}
			} else {
				K = rt.shape[1];
			}
			uint64_t kc = 0u, nb = 0u;
			if (!checked_mul_u64(K, C, kc) || !checked_mul_u64(kc, 4u, nb) ||
			    nb > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
				set_err(err, "conv1d byte size overflow on '" + raw_name + "'");
				return -EINVAL;
			}
			rec.transform    = TransformKind::CastF32;
			rec.view.type    = GgmlType::F32;
			rec.view.ndims   = 2u;
			rec.view.dims[0] = K;
			rec.view.dims[1] = C;
			rec.view.nbytes  = static_cast<size_t>(nb);
			rec.view.data    = rt.data;
			return 0;
		}
		if (is_zero_centered_norm(cfg_.arch, canon)) {
			if (rt.shape.size() != 1u) {
				set_err(err, "unexpected RMSNorm rank on '" + raw_name + "'");
				return -EINVAL;
			}
			uint64_t nb = 0u;
			if (!checked_mul_u64(rt.shape[0], 4u, nb) ||
			    nb > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
				set_err(err, "RMSNorm byte size overflow on '" + raw_name + "'");
				return -EINVAL;
			}
			/*
			 * mlx-lm / mlx-vlm pre-bakes +1.0 into Qwen3.5+ RMSNorm weights during
			 * MLX conversion (verified against Qwen3.5-0.8B GGUF). Unquantized raw
			 * HF PyTorch safetensors checkpoints store zero-centered weights.
			 */
			rec.transform    = has_mlx_quant ? TransformKind::CastF32
							 : TransformKind::NormAddOneF32;
			rec.view.type    = GgmlType::F32;
			rec.view.ndims   = 1u;
			rec.view.dims[0] = rt.shape[0];
			rec.view.nbytes  = static_cast<size_t>(nb);
			rec.view.data    = rt.data;
			return 0;
		}
		if (ends_with(canon, ".ssm_dt.bias") || ends_with(canon, ".ssm_norm.weight")) {
			if (rt.shape.size() != 1u) {
				set_err(err, "unexpected 1D SSM tensor rank on '" + raw_name + "'");
				return -EINVAL;
			}
			uint64_t nb = 0u;
			if (!checked_mul_u64(rt.shape[0], 4u, nb) ||
			    nb > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
				set_err(err, "1D SSM tensor byte size overflow on '" + raw_name + "'");
				return -EINVAL;
			}
			rec.transform    = TransformKind::CastF32;
			rec.view.type    = GgmlType::F32;
			rec.view.ndims   = 1u;
			rec.view.dims[0] = rt.shape[0];
			rec.view.nbytes  = static_cast<size_t>(nb);
			rec.view.data    = rt.data;
			return 0;
		}

		/* Case 3: Direct unquantized tensor (F32 / F16 / BF16) */
		GgmlType gt = GgmlType::Unknown;
		if (rt.dtype == RawDtype::F32)       gt = GgmlType::F32;
		else if (rt.dtype == RawDtype::F16)  gt = GgmlType::F16;
		else if (rt.dtype == RawDtype::BF16) gt = GgmlType::BF16;
		else {
			set_err(err, "unsupported unquantized dtype on '" + raw_name + "'");
			return -ENOTSUP;
		}

		rec.transform   = TransformKind::Direct;
		rec.view.type   = gt;
		rec.view.ndims  = static_cast<uint32_t>(std::min<size_t>(rt.shape.size(), 4u));
		/* Reverse row-major [d0, d1, ...] to GGML innermost-first {..., d1, d0} */
		for (uint32_t i = 0; i < rec.view.ndims; i++)
			rec.view.dims[i] = rt.shape[rec.view.ndims - 1u - i];
		rec.view.data   = rt.data;
		rec.view.nbytes = rt.nbytes;
		return 0;
	};

	for (const auto &kv : raw_tensors_) {
		const std::string &raw_name = kv.first;
		if (is_vision_key(raw_name))
			continue;
		if (ends_with(raw_name, ".scales") || ends_with(raw_name, ".biases"))
			continue;

		std::string stripped = strip_hf_prefix(raw_name);
		std::string canon;
		int32_t exp_idx = -1;
		std::string exp_kind;
		uint32_t exp_layer = 0;
		if (!map_hf_to_canonical(stripped, cfg_, canon, &exp_idx, &exp_kind, &exp_layer))
			continue;

		TensorRecipe rec;
		int rc = build_single_recipe(raw_name, canon, kv.second, rec);
		if (rc != 0)
			return rc;

		if (exp_idx >= 0) {
			per_expert_map[ExpertKey{exp_layer, exp_kind}][static_cast<uint32_t>(exp_idx)] =
				std::move(rec);
		} else {
			recipe_index_[canon] = recipes_.size();
			recipes_.push_back(std::move(rec));
		}
	}

	/* Assemble stacked 3D MoE tensors for checkpoints storing experts.{e}.* separately */
	for (auto &ekv : per_expert_map) {
		const ExpertKey &ek = ekv.first;
		const auto &emap    = ekv.second;
		if (emap.empty())
			continue;
		uint32_t E = static_cast<uint32_t>(emap.size());
		const TensorRecipe &first = emap.begin()->second;
		std::string canon = "blk." + std::to_string(ek.layer) + ".ffn_" + ek.kind + "_exps.weight";

		if (first.view.ndims != 2u || first.view.dims[0] == 0u || first.view.dims[1] == 0u) {
			set_err(err, "invalid 2D expert shape for " + canon);
			return -EINVAL;
		}

		size_t stacked_bytes = 0u;
		if (!checked_mul_size(first.view.nbytes, static_cast<size_t>(E), stacked_bytes)) {
			set_err(err, "stacked expert byte size overflow for " + canon);
			return -EINVAL;
		}
		TensorRecipe stacked;
		stacked.transform    = TransformKind::StackedExperts;
		stacked.view.name    = canon;
		stacked.view.type    = first.view.type;
		stacked.view.ndims   = 3u;
		stacked.view.dims[0] = first.view.dims[0];
		stacked.view.dims[1] = first.view.dims[1];
		stacked.view.dims[2] = E;
		stacked.view.dims[3] = 1u;
		stacked.view.nbytes  = stacked_bytes;
		stacked.view.data    = first.view.data;
		stacked.expert_recipes.reserve(E);
		for (uint32_t e = 0; e < E; e++) {
			auto it = emap.find(e);
			if (it == emap.end()) {
				set_err(err, "missing expert " + std::to_string(e) + " for " + canon);
				return -EINVAL;
			}
			const TensorView &ev = it->second.view;
			if (ev.ndims != 2u ||
			    ev.dims[0] != first.view.dims[0] ||
			    ev.dims[1] != first.view.dims[1] ||
			    ev.type != first.view.type ||
			    ev.nbytes != first.view.nbytes) {
				set_err(err, "heterogeneous expert quant/shape inside " + canon);
				return -EINVAL;
			}
			stacked.expert_recipes.push_back(it->second);
		}
		recipe_index_[canon] = recipes_.size();
		recipes_.push_back(std::move(stacked));
	}

	/* Refine ModelConfig flags from actual tensors present */
	if (find_tensor("output.weight") == nullptr)
		cfg_.tied_embeddings = true;
	for (uint32_t l = 0; l < cfg_.n_layers; l++) {
		if (cfg_.layer_kind(l) == LayerKind::FullAttention) {
			if (find_tensor("blk." + std::to_string(l) + ".attn_q_norm.weight") != nullptr)
				cfg_.has_qk_norm = true;
			if (const TensorView *qv = find_tensor("blk." + std::to_string(l) + ".attn_q.weight")) {
				uint64_t q_out = qv->dims[1];
				uint64_t base_q = static_cast<uint64_t>(cfg_.n_heads) * cfg_.head_dim;
				if (q_out == base_q * 2u)
					cfg_.has_attn_output_gate = true;
				else if (q_out == base_q)
					cfg_.has_attn_output_gate = false;
			}
			break;
		}
	}
	/* Check whether MTP block tensors actually exist in the checkpoint */
	if (cfg_.n_mtp_layers > 0u) {
		std::string mtp_pfx = "blk." + std::to_string(cfg_.n_layers) + ".";
		if (find_tensor(mtp_pfx + "nextn.eh_proj.weight") == nullptr)
			cfg_.n_mtp_layers = 0u;
	}

	return 0;
}

int MlxSafetensorsStore::open(const std::string &path, std::string *err)
{
	close();

	struct stat st{};
	if (stat(path.c_str(), &st) != 0) {
		set_err(err, "cannot stat MLX model path: " + path);
		return -errno;
	}

	std::vector<std::string> shard_paths;
	if (S_ISDIR(st.st_mode)) {
		dir_path_ = path;
		std::string idx_path = join_path(dir_path_, "model.safetensors.index.json");
		std::string idx_raw;
		if (read_file_string(idx_path, idx_raw)) {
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
				shard_paths.push_back(join_path(dir_path_, fname));
		} else {
			/* Discover model.safetensors or sorted *.safetensors */
			std::string single = join_path(dir_path_, "model.safetensors");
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
						shard_paths.push_back(join_path(dir_path_, name));
				}
				closedir(d);
				std::sort(shard_paths.begin(), shard_paths.end());
			}
		}
	} else {
		dir_path_ = parent_dir(path);
		shard_paths.push_back(path);
	}

	if (shard_paths.empty()) {
		set_err(err, "no .safetensors files found in " + path);
		return -ENOENT;
	}

	/* Load config.json */
	std::string cfg_raw;
	std::string cfg_path = join_path(dir_path_, "config.json");
	if (!read_file_string(cfg_path, cfg_raw)) {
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

	rc = build_canonical_recipes(err);
	if (rc != 0) {
		close();
		return rc;
	}

	return 0;
}

const TensorView *MlxSafetensorsStore::find_tensor(const std::string &name) const
{
	auto it = recipe_index_.find(name);
	if (it == recipe_index_.end())
		return nullptr;
	return &recipes_[it->second].view;
}

void MlxSafetensorsStore::for_each_tensor(
	const std::function<void(const std::string &, const TensorView &)> &fn) const
{
	if (!fn)
		return;
	for (const TensorRecipe &rec : recipes_)
		fn(rec.view.name, rec.view);
}

int MlxSafetensorsStore::parse_model_config(ModelConfig &out, std::string *err) const
{
	if (!is_open()) {
		set_err(err, "MlxSafetensorsStore is not open");
		return -EINVAL;
	}
	out = cfg_;
	return 0;
}

int MlxSafetensorsStore::load_tokenizer(Tokenizer &tok, std::string *err) const
{
	if (!is_open()) {
		set_err(err, "MlxSafetensorsStore is not open");
		return -EINVAL;
	}
	return tok.load_from_hf_json(dir_path_, err);
}

int MlxSafetensorsStore::materialize_recipe(const TensorRecipe &rec,
					    std::vector<uint8_t> &scratch,
					    const uint8_t **out_ptr,
					    size_t *out_nbytes,
					    std::string *err) const
{
	switch (rec.transform) {
	case TransformKind::Direct:
		*out_ptr    = rec.primary.data;
		*out_nbytes = rec.primary.nbytes;
		return 0;

	case TransformKind::MlxAffine: {
		const uint32_t bits = rec.bits;
		const uint32_t gs   = rec.group_size;
		const uint32_t words_per_blk = (bits == 4u) ? (gs / 8u) : (gs / 4u);
		const size_t   blk_bytes     = 8u + static_cast<size_t>(words_per_blk) * 4u;

		uint64_t total_rows = 1u;
		for (size_t i = 0; i + 1u < rec.primary.shape.size(); i++) {
			if (!checked_mul_u64(total_rows, rec.primary.shape[i], total_rows)) {
				set_err(err, "MLX affine row count overflow on " + rec.view.name);
				return -EINVAL;
			}
		}
		const uint64_t n_groups = rec.scales.shape.back();
		const uint64_t w_cols   = rec.primary.shape.back();
		uint64_t expected_w_cols = 0u;
		if (!checked_mul_u64(n_groups, static_cast<uint64_t>(words_per_blk), expected_w_cols) ||
		    w_cols != expected_w_cols) {
			set_err(err, "MLX affine block count mismatch on " + rec.view.name);
			return -EINVAL;
		}

		uint64_t total_blks = 0u, out_bytes_u64 = 0u, total_w_u32 = 0u, total_w_bytes = 0u;
		const uint8_t s_dt = static_cast<uint8_t>(rec.scales.dtype);
		const uint8_t b_dt = static_cast<uint8_t>(rec.biases.dtype);
		const size_t  s_eb = raw_dtype_bytes(s_dt);
		const size_t  b_eb = raw_dtype_bytes(b_dt);
		uint64_t s_need = 0u, b_need = 0u;
		if (!is_float_raw_dtype_u8(s_dt) || !is_float_raw_dtype_u8(b_dt) ||
		    !checked_mul_u64(total_rows, n_groups, total_blks) ||
		    !checked_mul_u64(total_blks, static_cast<uint64_t>(blk_bytes), out_bytes_u64) ||
		    out_bytes_u64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
		    !checked_mul_u64(total_blks, static_cast<uint64_t>(s_eb), s_need) ||
		    !checked_mul_u64(total_blks, static_cast<uint64_t>(b_eb), b_need) ||
		    !checked_mul_u64(total_rows, w_cols, total_w_u32) ||
		    !checked_mul_u64(total_w_u32, 4u, total_w_bytes) ||
		    s_need > rec.scales.nbytes || b_need > rec.biases.nbytes ||
		    total_w_bytes > rec.primary.nbytes) {
			set_err(err, "MLX affine tensor bounds check failed on " + rec.view.name);
			return -EINVAL;
		}

		const size_t out_bytes = static_cast<size_t>(out_bytes_u64);
		scratch.resize(out_bytes);
		uint8_t *dst = scratch.data();
		const uint8_t *w_ptr = rec.primary.data;
		const uint8_t *s_ptr = rec.scales.data;
		const uint8_t *b_ptr = rec.biases.data;

		for (uint64_t r = 0; r < total_rows; r++) {
			for (uint64_t g = 0; g < n_groups; g++) {
				size_t sb_idx = static_cast<size_t>(r * n_groups + g);
				float sc = read_scalar_f32(s_ptr, s_dt, sb_idx);
				float bi = read_scalar_f32(b_ptr, b_dt, sb_idx);
				std::memcpy(dst, &sc, 4u);
				std::memcpy(dst + 4u, &bi, 4u);
				const uint8_t *w_src = w_ptr +
					static_cast<size_t>(r * w_cols + g * words_per_blk) * 4u;
				std::memcpy(dst + 8u, w_src,
					    static_cast<size_t>(words_per_blk) * 4u);
				dst += blk_bytes;
			}
		}
		*out_ptr    = scratch.data();
		*out_nbytes = out_bytes;
		return 0;
	}

	case TransformKind::NormAddOneF32:
	case TransformKind::NegExpF32:
	case TransformKind::CastF32: {
		uint64_t n_u64 = 1u;
		for (uint32_t d = 0u; d < rec.view.ndims; d++) {
			if (!checked_mul_u64(n_u64, rec.view.dims[d], n_u64)) {
				set_err(err, "element count overflow on " + rec.view.name);
				return -EINVAL;
			}
		}
		uint8_t dt = static_cast<uint8_t>(rec.primary.dtype);
		size_t eb = raw_dtype_bytes(dt);
		uint64_t in_need = 0u, out_need = 0u;
		if (!is_float_raw_dtype_u8(dt) ||
		    !checked_mul_u64(n_u64, static_cast<uint64_t>(eb), in_need) ||
		    !checked_mul_u64(n_u64, 4u, out_need) ||
		    in_need > rec.primary.nbytes ||
		    out_need > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
			set_err(err, "F32 cast bounds check failed on " + rec.view.name);
			return -EINVAL;
		}
		const size_t n = static_cast<size_t>(n_u64);
		scratch.resize(static_cast<size_t>(out_need));
		float *dst = reinterpret_cast<float *>(scratch.data());
		for (size_t i = 0; i < n; i++) {
			float v = read_scalar_f32(rec.primary.data, dt, i);
			if (rec.transform == TransformKind::NormAddOneF32)
				v += 1.0f;
			else if (rec.transform == TransformKind::NegExpF32)
				v = -std::exp(v);
			dst[i] = v;
		}
		*out_ptr    = scratch.data();
		*out_nbytes = static_cast<size_t>(out_need);
		return 0;
	}

	case TransformKind::StackedExperts: {
		size_t total = rec.view.nbytes;
		scratch.resize(total);
		uint8_t *dst = scratch.data();
		size_t written = 0u;
		std::vector<uint8_t> tmp;
		for (const TensorRecipe &er : rec.expert_recipes) {
			const uint8_t *ep = nullptr;
			size_t en = 0u;
			int rc = materialize_recipe(er, tmp, &ep, &en, err);
			if (rc != 0)
				return rc;
			if (!ep || en != er.view.nbytes || en > total - written) {
				set_err(err, "stacked expert materialized size mismatch on " + rec.view.name);
				return -EINVAL;
			}
			std::memcpy(dst + written, ep, en);
			written += en;
		}
		if (written != total) {
			set_err(err, "stacked expert total size mismatch on " + rec.view.name);
			return -EINVAL;
		}
		*out_ptr    = scratch.data();
		*out_nbytes = total;
		return 0;
	}
	}

	set_err(err, "unknown transform in MlxSafetensorsStore");
	return -EINVAL;
}

int MlxSafetensorsStore::materialize_tensor(const TensorView &tv,
					    std::vector<uint8_t> &scratch,
					    const uint8_t **out_ptr,
					    size_t *out_nbytes,
					    std::string *err) const
{
	if (!out_ptr || !out_nbytes)
		return -EINVAL;
	auto it = recipe_index_.find(tv.name);
	if (it == recipe_index_.end()) {
		set_err(err, "tensor not found in MlxSafetensorsStore: " + tv.name);
		return -ENOENT;
	}
	return materialize_recipe(recipes_[it->second], scratch, out_ptr, out_nbytes, err);
}

int open_model_store(const std::string &path,
		     std::unique_ptr<ModelStore> &out,
		     std::string *err)
{
	out.reset();
	struct stat st{};
	if (stat(path.c_str(), &st) != 0) {
		set_err(err, "model path does not exist: " + path);
		return -errno;
	}

	bool use_mlx = S_ISDIR(st.st_mode) || ends_with(path, ".safetensors");
	if (use_mlx) {
		auto store = std::make_unique<MlxSafetensorsStore>();
		int rc = store->open(path, err);
		if (rc != 0)
			return rc;
		out = std::move(store);
		return 0;
	}

	auto gguf = std::make_unique<GgufFile>();
	int rc = gguf->open(path, err);
	if (rc != 0)
		return rc;
	out = std::move(gguf);
	return 0;
}

} /* namespace cinder */
