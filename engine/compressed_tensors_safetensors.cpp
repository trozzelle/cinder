/*
 * Cinder: engine/compressed_tensors_safetensors.cpp
 *
 * `compressed-tensors` (vLLM / llm-compressor) safetensors
 * ModelStore built atop SafetensorsHfArchive. Emits zero-copy native
 * WeightFormat::Fp8Block2D (float-quantized FP8) and WeightFormat::Fp4
 * (nvfp4-pack-quantized) WeightBundles via materialize_bundle(); see the
 * header for the supported schemes and scale conventions.
 */

#include "compressed_tensors_safetensors.h"
#include "ggml_dequant.h"
#include "json.h"
#include "quant_format.h"
#include "quant_fp4.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <regex>

namespace cinder {
namespace {

constexpr uint64_t kU32Max      = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
constexpr int64_t  kMaxBlockDim = 65535;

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

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t &out)
{
	return !__builtin_mul_overflow(a, b, &out);
}

bool checked_mul_size(size_t a, size_t b, size_t &out)
{
	return !__builtin_mul_overflow(a, b, &out);
}

uint64_t ceil_div_u64(uint64_t n, uint64_t d)
{
	return (n / d) + ((n % d) != 0u ? 1u : 0u);
}

float read_scalar_f32(const uint8_t *p, PlaneDtype dt, size_t idx)
{
	if (dt == PlaneDtype::F32) {
		float v = 0.0f;
		std::memcpy(&v, p + idx * 4u, 4u);
		return v;
	}
	if (dt == PlaneDtype::F16)
		return f16_to_f32(read_u16_le(p + idx * 2u));
	if (dt == PlaneDtype::BF16)
		return bf16_to_f32(read_u16_le(p + idx * 2u));
	return 0.0f;
}

/* -------------------------------------------------------------------------- */
/* Tensor name / shape helpers                                                 */
/* -------------------------------------------------------------------------- */

bool ct_split_suffix(const std::string &name, std::string &stem, std::string &suffix)
{
	/* Longest suffixes first so ".weight_scale" never degrades to ".weight". */
	static constexpr const char *kSuffixes[] = {
		".weight_global_scale",
		".input_global_scale",
		".weight_zero_point",
		".input_zero_point",
		".weight_scale",
		".input_scale",
		".weight_packed",
		".weight_shape",
		".weight_g_idx",
		".weight",
		".bias",
	};
	for (const char *suf : kSuffixes) {
		const size_t slen = std::strlen(suf);
		if (name.size() >= slen &&
		    name.compare(name.size() - slen, slen, suf) == 0) {
			stem   = name.substr(0u, name.size() - slen);
			suffix = suf + 1u;
			return true;
		}
	}
	return false;
}

/* Companion tensors consumed through (or ignored next to) their primary weight. */
bool is_ct_aux_suffix(const std::string &suffix)
{
	return suffix == "weight_global_scale" ||
	       suffix == "input_global_scale" ||
	       suffix == "weight_zero_point" ||
	       suffix == "input_zero_point" ||
	       suffix == "weight_scale" ||
	       suffix == "input_scale" ||
	       suffix == "weight_shape" ||
	       suffix == "weight_g_idx";
}

bool is_scalar_shape_2d(const std::vector<uint64_t> &sh)
{
	return sh.empty() ||
	       (sh.size() == 1u && sh[0] == 1u) ||
	       (sh.size() == 2u && sh[0] == 1u && sh[1] == 1u);
}

bool is_scalar_shape_3d(const std::vector<uint64_t> &sh)
{
	return is_scalar_shape_2d(sh) ||
	       (sh.size() == 3u && sh[0] == 1u && sh[1] == 1u && sh[2] == 1u);
}

bool is_per_expert_scalar_shape(const std::vector<uint64_t> &sh, uint64_t E)
{
	return (sh.size() == 1u && sh[0] == E) ||
	       (sh.size() == 2u && sh[0] == E && sh[1] == 1u) ||
	       (sh.size() == 3u && sh[0] == E && sh[1] == 1u && sh[2] == 1u);
}

bool is_output_vec_shape_2d(const std::vector<uint64_t> &sh, uint64_t R)
{
	return (sh.size() == 1u && sh[0] == R) ||
	       (sh.size() == 2u && sh[0] == R && sh[1] == 1u);
}

bool is_output_vec_shape_3d(const std::vector<uint64_t> &sh, uint64_t E, uint64_t R)
{
	return (sh.size() == 2u && sh[0] == E && sh[1] == R) ||
	       (sh.size() == 3u && sh[0] == E && sh[1] == R && sh[2] == 1u);
}

/* -------------------------------------------------------------------------- */
/* quantization_config parsing                                                 */
/* -------------------------------------------------------------------------- */

/* A `targets` / `ignore` entry: exact module name, or `re:<ECMAScript regex>`. */
struct NamePattern {
	std::string text;
	bool        is_regex = false;
	std::regex  re;
};

bool compile_name_pattern(const std::string &entry, NamePattern &out, std::string &why)
{
	out = NamePattern{};
	if (entry.compare(0u, 3u, "re:") == 0) {
		out.is_regex = true;
		out.text     = entry.substr(3u);
		try {
			out.re = std::regex(out.text, std::regex::ECMAScript);
		} catch (const std::regex_error &e) {
			why = e.what();
			return false;
		}
		return true;
	}
	out.text = entry;
	return true;
}

/* `re:` patterns follow Python re.match: anchored at the start of the module name, free at the end. */
bool regex_matches_module(const NamePattern &p, const std::string &module)
{
	return std::regex_search(module, p.re, std::regex_constants::match_continuous);
}

enum class SchemeKind : uint8_t {
	Fp8,
	Nvfp4,
};

enum class Fp8Strategy : uint8_t {
	Tensor,
	Channel,
	Block,
};

const char *fp8_strategy_name(Fp8Strategy s)
{
	switch (s) {
	case Fp8Strategy::Tensor:  return "tensor";
	case Fp8Strategy::Channel: return "channel";
	case Fp8Strategy::Block:   return "block";
	}
	return "?";
}

/* One supported `config_groups` entry whose `weights` map onto a native weight format. */
struct WeightScheme {
	std::string              group;                          /* config_groups key (diagnostics) */
	SchemeKind               kind     = SchemeKind::Fp8;
	Fp8Strategy              strategy = Fp8Strategy::Tensor; /* FP8 only */
	uint16_t                 block_r  = 0u;                  /* FP8 block only */
	uint16_t                 block_k  = 0u;
	std::vector<NamePattern> targets;
};

bool same_scheme(const WeightScheme &a, const WeightScheme &b)
{
	return a.kind == b.kind && a.strategy == b.strategy &&
	       a.block_r == b.block_r && a.block_k == b.block_k;
}

} /* namespace */

struct CompressedTensorsQuantConfig {
	std::vector<WeightScheme> groups;
	std::vector<NamePattern>  ignore;
};

namespace {

/* Compressed-tensors format names each scheme may be paired with ("" = unspecified). */
bool format_compatible(SchemeKind kind, const std::string &fmt)
{
	if (fmt.empty() || fmt == "mixed-precision")
		return true;
	if (kind == SchemeKind::Fp8)
		return fmt == "float-quantized" || fmt == "naive-quantized" || fmt == "dense";
	return fmt == "nvfp4-pack-quantized";
}

/* `block_structure`: [br, bc] or the legacy "BRxBC" string, each in [1, 65535]. */
int parse_block_structure(const JsonValue *bs, uint16_t &br, uint16_t &bc)
{
	int64_t a = 0, b = 0;
	if (bs && bs->is_array()) {
		const JsonValue::Array &arr = bs->as_array();
		if (arr.size() != 2u || !arr[0].is_int() || !arr[1].is_int())
			return -EINVAL;
		a = arr[0].as_int(-1);
		b = arr[1].as_int(-1);
	} else if (bs && bs->is_string()) {
		const std::string &s = bs->as_string();
		const size_t x = s.find('x');
		if (x == std::string::npos || x == 0u || x + 1u >= s.size())
			return -EINVAL;
		auto parse_dim = [](const std::string &digits, int64_t &v) {
			v = 0;
			for (char c : digits) {
				if (c < '0' || c > '9')
					return false;
				v = v * 10 + (c - '0');
				if (v > kMaxBlockDim)
					return false;
			}
			return true;
		};
		if (!parse_dim(s.substr(0u, x), a) || !parse_dim(s.substr(x + 1u), b))
			return -EINVAL;
	} else {
		return -EINVAL;
	}
	if (a < 1 || a > kMaxBlockDim || b < 1 || b > kMaxBlockDim)
		return -EINVAL;
	br = static_cast<uint16_t>(a);
	bc = static_cast<uint16_t>(b);
	return 0;
}

/*
 * Parses one `config_groups` entry. `has_weights` stays false for groups that
 * quantize only activations (nothing to map onto a weight bundle).
 */
int parse_config_group(const std::string &gname,
		       const JsonValue &group,
		       const std::string &top_format,
		       WeightScheme &out,
		       bool &has_weights,
		       std::string *err)
{
	has_weights = false;
	const std::string who = "compressed-tensors config group '" + gname + "'";
	if (!group.is_object()) {
		set_err(err, who + " must be an object");
		return -EINVAL;
	}
	const JsonValue *wv = group.find("weights");
	if (!wv || wv->is_null())
		return 0;
	if (!wv->is_object()) {
		set_err(err, who + " 'weights' must be an object or null");
		return -EINVAL;
	}

	out       = WeightScheme{};
	out.group = gname;

	const JsonValue *tv = group.find("targets");
	if (!tv || !tv->is_array() || tv->as_array().empty()) {
		set_err(err, who + " must declare a non-empty 'targets' array");
		return -EINVAL;
	}
	for (const JsonValue &t : tv->as_array()) {
		if (!t.is_string() || t.as_string().empty()) {
			set_err(err, who + " 'targets' entries must be non-empty strings");
			return -EINVAL;
		}
		NamePattern p;
		std::string why;
		if (!compile_name_pattern(t.as_string(), p, why)) {
			set_err(err, who + " has an invalid regex in 'targets' ('" + t.as_string() + "': " + why + ")");
			return -EINVAL;
		}
		out.targets.push_back(std::move(p));
	}

	std::string format = top_format;
	if (const JsonValue *gf = group.find("format"); gf && !gf->is_null()) {
		if (!gf->is_string()) {
			set_err(err, who + " 'format' must be a string");
			return -EINVAL;
		}
		format = gf->as_string();
	}

	/* Defaults mirror compressed_tensors.QuantizationArgs (type=int, num_bits=8, symmetric). */
	std::string type = "int";
	if (const JsonValue *v = wv->find("type"); v && !v->is_null()) {
		if (!v->is_string()) {
			set_err(err, who + " weights 'type' must be a string");
			return -EINVAL;
		}
		type = v->as_string();
	}
	int64_t num_bits = 8;
	if (const JsonValue *v = wv->find("num_bits"); v && !v->is_null()) {
		if (!v->is_int()) {
			set_err(err, who + " weights 'num_bits' must be an integer");
			return -EINVAL;
		}
		num_bits = v->as_int(-1);
	}
	bool symmetric = true;
	if (const JsonValue *v = wv->find("symmetric"); v && !v->is_null()) {
		if (!v->is_bool()) {
			set_err(err, who + " weights 'symmetric' must be a boolean");
			return -EINVAL;
		}
		symmetric = v->as_bool(true);
	}
	bool dynamic = false;
	if (const JsonValue *v = wv->find("dynamic"); v && !v->is_null()) {
		if (v->is_bool()) {
			dynamic = v->as_bool(false);
		} else if (v->is_string()) {
			dynamic = true;
		} else {
			set_err(err, who + " weights 'dynamic' must be a boolean or string");
			return -EINVAL;
		}
	}
	std::string strategy;
	if (const JsonValue *v = wv->find("strategy"); v && !v->is_null()) {
		if (!v->is_string()) {
			set_err(err, who + " weights 'strategy' must be a string");
			return -EINVAL;
		}
		strategy = v->as_string();
	}
	bool    has_group_size = false;
	int64_t group_size     = 0;
	if (const JsonValue *v = wv->find("group_size"); v && !v->is_null()) {
		if (!v->is_int()) {
			set_err(err, who + " weights 'group_size' must be an integer");
			return -EINVAL;
		}
		has_group_size = true;
		group_size     = v->as_int(-1);
	}
	const JsonValue *bs = wv->find("block_structure");
	const bool has_block_structure = bs && !bs->is_null();

	const std::string scheme = "type=" + type + " num_bits=" + std::to_string(num_bits) +
				   " strategy=" + (strategy.empty() ? std::string("<unset>") : strategy);
	if (type != "float") {
		set_err(err, who + " uses unsupported weight scheme (" + scheme +
			     "); only float FP8 (tensor|channel|block) and NVFP4 (tensor_group, group_size=16) "
			     "weights are supported, not integer / pack-quantized (INT4, W4A16, INT8) schemes");
		return -ENOTSUP;
	}
	if (!symmetric) {
		set_err(err, who + " declares asymmetric (zero-point) weight quantization (" + scheme +
			     "), which is not supported");
		return -ENOTSUP;
	}
	if (dynamic) {
		set_err(err, who + " declares dynamic weight quantization (" + scheme +
			     "), but checkpoints must store static weight scales");
		return -ENOTSUP;
	}
	if (num_bits != 8 && num_bits != 4) {
		set_err(err, who + " declares unsupported weight num_bits=" + std::to_string(num_bits) + " (" +
			     scheme + "); supported: num_bits=8 (FP8) and num_bits=4 (NVFP4)");
		return -ENOTSUP;
	}

	if (num_bits == 8) {
		out.kind = SchemeKind::Fp8;
		if (strategy.empty())
			strategy = has_block_structure ? "block" : (has_group_size ? "group" : "tensor");
		if (strategy == "tensor") {
			out.strategy = Fp8Strategy::Tensor;
		} else if (strategy == "channel") {
			out.strategy = Fp8Strategy::Channel;
		} else if (strategy == "block") {
			out.strategy = Fp8Strategy::Block;
			if (parse_block_structure(bs, out.block_r, out.block_k) != 0) {
				set_err(err, who + " strategy=block requires block_structure [br, bc] "
					     "(two integers in [1, 65535])");
				return -EINVAL;
			}
		} else {
			set_err(err, who + " uses unsupported FP8 weight strategy '" + strategy + "' (" + scheme +
				     "); supported: tensor, channel, block");
			return -ENOTSUP;
		}
	} else {
		out.kind = SchemeKind::Nvfp4;
		if (strategy.empty())
			strategy = has_group_size ? "group" : "tensor";
		if (strategy != "tensor_group") {
			set_err(err, who + " uses unsupported NVFP4 weight strategy '" + strategy + "' (" + scheme +
				     "); only tensor_group is supported");
			return -ENOTSUP;
		}
		if (!has_group_size) {
			set_err(err, who + " strategy=tensor_group requires group_size");
			return -EINVAL;
		}
		if (group_size != static_cast<int64_t>(kFp4Nvfp4GroupSize)) {
			set_err(err, who + " declares unsupported NVFP4 group_size=" + std::to_string(group_size) +
				     " (" + scheme + "); only group_size=16 is supported");
			return -ENOTSUP;
		}
	}

	if (!format_compatible(out.kind, format)) {
		set_err(err, who + " pairs its " + (out.kind == SchemeKind::Fp8 ? "FP8" : "NVFP4") +
			     " weight scheme (" + scheme + ") with unsupported compressed-tensors format '" +
			     format + "'");
		return -ENOTSUP;
	}
	has_weights = true;
	return 0;
}

int parse_quant_config(const JsonValue &qcfg, CompressedTensorsQuantConfig &out, std::string *err)
{
	out = CompressedTensorsQuantConfig{};

	std::string top_format;
	if (const JsonValue *fv = qcfg.find("format"); fv && !fv->is_null()) {
		if (!fv->is_string()) {
			set_err(err, "compressed-tensors quantization_config 'format' must be a string");
			return -EINVAL;
		}
		top_format = fv->as_string();
	}

	if (const JsonValue *sp = qcfg.find("sparsity_config");
	    sp && sp->is_object() && !sp->as_object().empty()) {
		const JsonValue *sf = sp->find("format");
		const std::string sfmt = (sf && sf->is_string()) ? sf->as_string() : std::string();
		if (sfmt != "dense") {
			set_err(err, "unsupported compressed-tensors sparsity_config (format '" + sfmt +
				     "'): sparse-compressed checkpoints are not supported");
			return -ENOTSUP;
		}
	}

	const JsonValue *groups = qcfg.find("config_groups");
	if (groups && !groups->is_null() && !groups->is_object()) {
		set_err(err, "compressed-tensors quantization_config 'config_groups' must be an object");
		return -EINVAL;
	}
	if (groups && groups->is_object()) {
		for (const auto &kv : groups->as_object()) {
			WeightScheme scheme;
			bool has_weights = false;
			int rc = parse_config_group(kv.first, kv.second, top_format, scheme, has_weights, err);
			if (rc != 0)
				return rc;
			if (has_weights)
				out.groups.push_back(std::move(scheme));
		}
	}
	if (out.groups.empty()) {
		set_err(err, "compressed-tensors quantization_config declares no weight-quantized config_groups "
			     "(kv_cache_scheme-only, activation-only and empty configs are not supported)");
		return -ENOTSUP;
	}

	if (const JsonValue *iv = qcfg.find("ignore"); iv && !iv->is_null()) {
		if (!iv->is_array()) {
			set_err(err, "compressed-tensors quantization_config 'ignore' must be an array of strings");
			return -EINVAL;
		}
		for (const JsonValue &e : iv->as_array()) {
			if (!e.is_string() || e.as_string().empty()) {
				set_err(err, "compressed-tensors quantization_config 'ignore' entries must be "
					     "non-empty strings");
				return -EINVAL;
			}
			NamePattern p;
			std::string why;
			if (!compile_name_pattern(e.as_string(), p, why)) {
				set_err(err, "invalid regex in compressed-tensors 'ignore' ('" + e.as_string() +
					     "': " + why + ")");
				return -EINVAL;
			}
			out.ignore.push_back(std::move(p));
		}
	}
	return 0;
}

const JsonValue *find_qcfg_with_method(const JsonValue *obj)
{
	if (!obj || !obj->is_object())
		return nullptr;
	for (const char *key : {"quantization", "quantization_config"}) {
		if (const JsonValue *q = obj->find(key); q && q->is_object()) {
			if (const JsonValue *qm = q->find("quant_method");
			    qm && qm->is_string() && !qm->as_string().empty())
				return q;
		}
	}
	return nullptr;
}

/* Mirrors open_model_store(): root config.json, then text_config, then a standalone quantization_config.json. */
const JsonValue *find_quantization_config(const SafetensorsHfArchive &archive, JsonValue &standalone)
{
	const JsonValue &root = archive.config_json();
	const JsonValue *tc   = root.find("text_config");
	if (tc && !tc->is_object())
		tc = nullptr;

	const JsonValue *q = find_qcfg_with_method(&root);
	if (!q)
		q = find_qcfg_with_method(tc);
	if (!q) {
		std::string raw;
		if (hf_read_file_string(hf_join_path(archive.dir_path(), "quantization_config.json"), raw) &&
		    json_parse(raw, standalone, nullptr) == 0 && standalone.is_object()) {
			if (const JsonValue *qm = standalone.find("quant_method");
			    qm && qm->is_string() && !qm->as_string().empty())
				q = &standalone;
			else
				q = find_qcfg_with_method(&standalone);
		}
	}
	return q;
}

bool module_is_ignored(const CompressedTensorsQuantConfig &qc, const std::string &module)
{
	for (const NamePattern &p : qc.ignore) {
		if (p.is_regex ? regex_matches_module(p, module) : (p.text == module))
			return true;
	}
	return false;
}

/*
 * Finds the config group of `kind` whose targets cover `module` ("Linear" is the
 * class-name wildcard). Overlapping groups must agree on the scheme; otherwise
 * `conflict` is set and nullptr returned.
 */
const WeightScheme *resolve_scheme(const CompressedTensorsQuantConfig &qc,
				   SchemeKind kind,
				   const std::string &module,
				   bool &conflict)
{
	conflict = false;
	const WeightScheme *found = nullptr;
	for (const WeightScheme &g : qc.groups) {
		if (g.kind != kind)
			continue;
		bool hit = false;
		for (const NamePattern &t : g.targets) {
			if (t.is_regex ? regex_matches_module(t, module) : (t.text == "Linear" || t.text == module)) {
				hit = true;
				break;
			}
		}
		if (!hit)
			continue;
		if (!found) {
			found = &g;
		} else if (!same_scheme(*found, g)) {
			conflict = true;
			return nullptr;
		}
	}
	return found;
}

/* -------------------------------------------------------------------------- */
/* FP8 / NVFP4 plane geometry                                                  */
/* -------------------------------------------------------------------------- */

struct Fp8ScaleGeom {
	PlaneLayout layout     = PlaneLayout::InputVec;
	uint16_t    tile_r     = 1u;
	uint16_t    tile_k     = 1u;
	uint64_t    row_bytes  = 0u;
	uint64_t    exp_stride = 0u;
	uint64_t    expected   = 0u; /* total scale bytes for the whole (possibly 3D) tensor */
};

/*
 * Maps the configured FP8 strategy onto a scale-plane layout and validates the
 * checkpoint scale tensor against it:
 *   tensor  -> InputVec  ([1] or per-expert [E], broadcast over R and K)
 *   channel -> OutputVec ([R] / [R, 1], 3D [E, R] / [E, R, 1])
 *   block   -> Tiled2D   ([ceil(R/br), ceil(K/bc)], 3D [E, Sr, Sk])
 */
int resolve_fp8_scale_geom(const WeightScheme &sch,
			   const SafetensorsRawTensor &sc,
			   bool is_3d,
			   uint64_t E,
			   uint64_t R,
			   uint64_t K,
			   uint64_t elem,
			   Fp8ScaleGeom &g,
			   std::string *err)
{
	auto mismatch = [&](const char *what) {
		set_err(err, std::string("FP8 scale '") + sc.raw_name + "' does not match config group '" +
			     sch.group + "' strategy=" + fp8_strategy_name(sch.strategy) + " (" + what + ")");
		return -EINVAL;
	};
	auto overflow = [&]() {
		set_err(err, "FP8 scale byte size overflow on '" + sc.raw_name + "'");
		return -EINVAL;
	};

	g = Fp8ScaleGeom{};
	switch (sch.strategy) {
	case Fp8Strategy::Tensor:
		g.layout    = PlaneLayout::InputVec;
		g.row_bytes = elem;
		if (is_3d ? is_scalar_shape_3d(sc.shape) : is_scalar_shape_2d(sc.shape)) {
			g.exp_stride = 0u;
			g.expected   = elem;
		} else if (is_3d && is_per_expert_scalar_shape(sc.shape, E)) {
			g.exp_stride = elem;
			if (!checked_mul_u64(E, elem, g.expected))
				return overflow();
		} else {
			return mismatch("expected a single scalar scale or one scalar per expert");
		}
		return 0;

	case Fp8Strategy::Channel:
		g.layout    = PlaneLayout::OutputVec;
		g.row_bytes = elem;
		if (!is_3d ? !is_output_vec_shape_2d(sc.shape, R) : !is_output_vec_shape_3d(sc.shape, E, R))
			return mismatch("expected one scale per output row");
		if (!checked_mul_u64(R, elem, g.exp_stride) ||
		    !checked_mul_u64(is_3d ? E : 1u, g.exp_stride, g.expected))
			return overflow();
		return 0;

	case Fp8Strategy::Block: {
		const uint64_t Sr = ceil_div_u64(R, sch.block_r);
		const uint64_t Sk = ceil_div_u64(K, sch.block_k);
		const bool shape_ok = !is_3d ? (sc.shape.size() == 2u && sc.shape[0] == Sr && sc.shape[1] == Sk)
					     : (sc.shape.size() == 3u && sc.shape[0] == E &&
						sc.shape[1] == Sr && sc.shape[2] == Sk);
		if (!shape_ok)
			return mismatch("expected a [ceil(R/br), ceil(K/bc)] block grid");
		g.layout = PlaneLayout::Tiled2D;
		g.tile_r = sch.block_r;
		g.tile_k = sch.block_k;
		if (!checked_mul_u64(Sk, elem, g.row_bytes) || g.row_bytes > kU32Max ||
		    !checked_mul_u64(Sr, g.row_bytes, g.exp_stride) ||
		    !checked_mul_u64(is_3d ? E : 1u, g.exp_stride, g.expected))
			return overflow();
		return 0;
	}
	}
	return -EINVAL;
}

struct ScalarScaleGeom {
	uint64_t n_floats   = 1u;
	uint64_t exp_stride = 0u;
};

/* Validates an F32 scalar scale tensor (one shared value, or one per expert): finite and strictly positive. */
int check_f32_scalar_scale(const SafetensorsRawTensor &t,
			   bool is_3d,
			   uint64_t E,
			   const char *role,
			   ScalarScaleGeom &g,
			   std::string *err)
{
	if (t.dtype != PlaneDtype::F32) {
		set_err(err, std::string("NVFP4 ") + role + " must be F32 on '" + t.raw_name + "'");
		return -EINVAL;
	}
	g = ScalarScaleGeom{};
	if (!is_3d) {
		if (!is_scalar_shape_2d(t.shape)) {
			set_err(err, std::string("incompatible 2D NVFP4 ") + role + " shape on '" + t.raw_name + "'");
			return -EINVAL;
		}
	} else if (is_scalar_shape_3d(t.shape)) {
		/* one scalar shared by every expert */
	} else if (is_per_expert_scalar_shape(t.shape, E)) {
		g.n_floats   = E;
		g.exp_stride = sizeof(float);
	} else {
		set_err(err, std::string("incompatible 3D NVFP4 ") + role + " shape on '" + t.raw_name + "'");
		return -EINVAL;
	}
	uint64_t expected_bytes = 0u;
	if (!checked_mul_u64(g.n_floats, sizeof(float), expected_bytes) ||
	    expected_bytes != static_cast<uint64_t>(t.nbytes) || !t.data) {
		set_err(err, std::string("NVFP4 ") + role + " byte count mismatch on '" + t.raw_name + "'");
		return -EINVAL;
	}
	for (uint64_t i = 0u; i < g.n_floats; i++) {
		const float v = read_scalar_f32(t.data, PlaneDtype::F32, static_cast<size_t>(i));
		if (!std::isfinite(v) || v <= 0.0f) {
			set_err(err, std::string("non-positive or non-finite NVFP4 ") + role + " value on '" +
				     t.raw_name + "'");
			return -EINVAL;
		}
	}
	return 0;
}

} /* namespace */

CompressedTensorsSafetensorsStore::~CompressedTensorsSafetensorsStore()
{
	close();
}

void CompressedTensorsSafetensorsStore::close()
{
	archive_.close();
	recipes_.clear();
	has_vision_ = false;
	recipe_index_.clear();
	owned_scales_.clear();
}

float *CompressedTensorsSafetensorsStore::alloc_owned_scales(size_t n_floats)
{
	static_assert(sizeof(ScaleQuad) == 16u && alignof(ScaleQuad) == 16u,
		      "owned scale blocks must be built from 16-byte aligned units");
	owned_scales_.emplace_back(std::max<size_t>(1u, (n_floats + 3u) / 4u));
	return reinterpret_cast<float *>(owned_scales_.back().data());
}

int CompressedTensorsSafetensorsStore::build_fp8_recipe(const CompressedTensorsQuantConfig &qc,
							const std::string &raw_name,
							const std::string &stem,
							const std::string &canon,
							const SafetensorsRawTensor &rt,
							TensorRecipe &rec,
							std::string *err)
{
	const auto &raw_tensors = archive_.raw_tensors();
	rec = TensorRecipe{};
	rec.view.name = canon;
	rec.primary   = rt;

	if (module_is_ignored(qc, stem)) {
		set_err(err, "module '" + stem + "' is excluded by quantization_config.ignore but '" + raw_name +
			     "' carries FP8 quantized weights");
		return -EINVAL;
	}
	bool conflict = false;
	const WeightScheme *sch = resolve_scheme(qc, SchemeKind::Fp8, stem, conflict);
	if (conflict) {
		set_err(err, "module '" + stem + "' is targeted by several config_groups with different FP8 schemes");
		return -EINVAL;
	}
	if (!sch) {
		set_err(err, "FP8 tensor '" + raw_name + "': no config_groups entry with FP8 weights targets module '" +
			     stem + "'");
		return -EINVAL;
	}
	if (raw_tensors.count(stem + ".weight_zero_point") != 0u) {
		set_err(err, "FP8 tensor '" + raw_name + "' has a .weight_zero_point companion; asymmetric "
			     "(zero-point) quantization is not supported");
		return -ENOTSUP;
	}

	auto it_sc = raw_tensors.find(stem + ".weight_scale");
	if (it_sc == raw_tensors.end()) {
		set_err(err, "missing FP8 .weight_scale tensor for '" + raw_name + "'");
		return -EINVAL;
	}
	const SafetensorsRawTensor &sc = it_sc->second;
	if (!plane_dtype_is_float(sc.dtype)) {
		set_err(err, "unsupported non-float FP8 scale dtype on '" + sc.raw_name + "'");
		return -EINVAL;
	}
	const uint64_t elem = static_cast<uint64_t>(plane_dtype_bytes(sc.dtype));

	if (rt.shape.size() != 2u && rt.shape.size() != 3u) {
		set_err(err, "unexpected FP8 weight rank on '" + raw_name + "'");
		return -EINVAL;
	}
	const bool     is_3d = (rt.shape.size() == 3u);
	const uint64_t E     = is_3d ? rt.shape[0] : 1u;
	const uint64_t R     = is_3d ? rt.shape[1] : rt.shape[0];
	const uint64_t K     = is_3d ? rt.shape[2] : rt.shape[1];
	if (E == 0u || R == 0u || K == 0u || E > kU32Max || R > kU32Max || K > kU32Max) {
		set_err(err, "invalid FP8 weight dimensions on '" + raw_name + "'");
		return -EINVAL;
	}
	uint64_t w_exp_stride = 0u;
	if (!checked_mul_u64(R, K, w_exp_stride)) {
		set_err(err, "FP8 weight stride overflow on '" + raw_name + "'");
		return -EINVAL;
	}

	Fp8ScaleGeom g;
	int rc = resolve_fp8_scale_geom(*sch, sc, is_3d, E, R, K, elem, g, err);
	if (rc != 0)
		return rc;
	if (g.expected != static_cast<uint64_t>(sc.nbytes) || !sc.data) {
		set_err(err, "FP8 scale byte count mismatch on '" + sc.raw_name + "'");
		return -EINVAL;
	}

	rec.transform = TransformKind::Fp8Block2D;

	rec.view.format  = WeightFormat::Fp8Block2D;
	rec.view.type    = GgmlType::Unknown;
	rec.view.ndims   = is_3d ? 3u : 2u;
	rec.view.dims[0] = K;
	rec.view.dims[1] = R;
	rec.view.dims[2] = is_3d ? E : 1u;
	rec.view.dims[3] = 1u;
	rec.view.data    = rt.data;
	rec.view.nbytes  = rt.nbytes;

	WeightBundle &wb = rec.view.bundle;
	wb.format       = WeightFormat::Fp8Block2D;
	wb.ggml_type    = GgmlType::Unknown;
	wb.n_planes     = 2u;
	wb.bits         = 8u;
	wb.group_size   = (g.layout == PlaneLayout::Tiled2D) ? static_cast<uint32_t>(g.tile_k) : 0u;
	wb.materialized = true;

	wb.planes[0] = WeightPlane{
		rt.data,
		rt.nbytes,
		static_cast<uint32_t>(K),
		w_exp_stride,
		PlaneDtype::F8E4M3,
		PlaneLayout::RowMajor,
		1u,
		1u,
		0u,
	};
	wb.planes[1] = WeightPlane{
		sc.data,
		sc.nbytes,
		static_cast<uint32_t>(g.row_bytes),
		g.exp_stride,
		sc.dtype,
		g.layout,
		g.tile_r,
		g.tile_k,
		0u,
	};

	const int vrc = is_3d ? validate_weight_expert(&rec.view, K, R, E)
			      : validate_weight_matrix(&rec.view, K, R);
	if (vrc != 0) {
		set_err(err, "FP8 bundle validation failed on '" + raw_name + "'");
		return -EINVAL;
	}
	return 0;
}

int CompressedTensorsSafetensorsStore::build_nvfp4_recipe(const CompressedTensorsQuantConfig &qc,
							  const std::string &raw_name,
							  const std::string &stem,
							  const std::string &canon,
							  const SafetensorsRawTensor &rt,
							  TensorRecipe &rec,
							  std::string *err)
{
	const auto &raw_tensors = archive_.raw_tensors();
	rec = TensorRecipe{};
	rec.view.name = canon;
	rec.primary   = rt;

	if (rt.dtype != PlaneDtype::U8) {
		set_err(err, "NVFP4 .weight_packed tensor '" + raw_name + "' must have U8 dtype");
		return -EINVAL;
	}
	if (raw_tensors.count(stem + ".weight") != 0u) {
		set_err(err, "ambiguous NVFP4 weight tensors (both .weight_packed and .weight present) on '" +
			     stem + "'");
		return -EINVAL;
	}
	if (module_is_ignored(qc, stem)) {
		set_err(err, "module '" + stem + "' is excluded by quantization_config.ignore but '" + raw_name +
			     "' carries NVFP4 quantized weights");
		return -EINVAL;
	}
	bool conflict = false;
	const WeightScheme *sch = resolve_scheme(qc, SchemeKind::Nvfp4, stem, conflict);
	if (conflict) {
		set_err(err, "module '" + stem + "' is targeted by several config_groups with different NVFP4 schemes");
		return -EINVAL;
	}
	if (!sch) {
		set_err(err, "NVFP4 tensor '" + raw_name + "': no config_groups entry with NVFP4 weights targets "
			     "module '" + stem + "'");
		return -EINVAL;
	}
	if (raw_tensors.count(stem + ".weight_zero_point") != 0u) {
		set_err(err, "NVFP4 tensor '" + raw_name + "' has a .weight_zero_point companion; asymmetric "
			     "(zero-point) quantization is not supported");
		return -ENOTSUP;
	}

	auto it_sc = raw_tensors.find(stem + ".weight_scale");
	if (it_sc == raw_tensors.end()) {
		set_err(err, "missing NVFP4 .weight_scale tensor for '" + raw_name + "'");
		return -EINVAL;
	}
	const SafetensorsRawTensor &sc = it_sc->second;
	if (sc.dtype != PlaneDtype::F8E4M3) {
		set_err(err, "NVFP4 .weight_scale must be F8_E4M3 on '" + sc.raw_name + "'");
		return -EINVAL;
	}
	auto it_gs = raw_tensors.find(stem + ".weight_global_scale");
	if (it_gs == raw_tensors.end()) {
		set_err(err, "missing NVFP4 .weight_global_scale tensor for '" + raw_name + "'");
		return -EINVAL;
	}

	if (rt.shape.size() != 2u && rt.shape.size() != 3u) {
		set_err(err, "unexpected NVFP4 weight rank on '" + raw_name + "'");
		return -EINVAL;
	}
	const bool     is_3d  = (rt.shape.size() == 3u);
	const uint64_t E      = is_3d ? rt.shape[0] : 1u;
	const uint64_t R      = is_3d ? rt.shape[1] : rt.shape[0];
	const uint64_t K_half = is_3d ? rt.shape[2] : rt.shape[1];
	uint64_t K = 0u;
	if (!checked_mul_u64(K_half, 2u, K) ||
	    E == 0u || R == 0u || K == 0u ||
	    (K % kFp4Nvfp4GroupSize) != 0u ||
	    E > kU32Max || R > kU32Max || K > kU32Max) {
		set_err(err, "invalid or unaligned NVFP4 weight shape on '" + raw_name +
			     "' (K must be a positive multiple of 16)");
		return -EINVAL;
	}
	const uint64_t Sk = K / kFp4Nvfp4GroupSize;
	const bool sc_shape_ok =
		(!is_3d && sc.shape.size() == 2u && sc.shape[0] == R && sc.shape[1] == Sk) ||
		(is_3d && sc.shape.size() == 3u && sc.shape[0] == E && sc.shape[1] == R && sc.shape[2] == Sk);
	if (!sc_shape_ok) {
		set_err(err, "mismatched NVFP4 .weight_scale shape on '" + sc.raw_name + "'");
		return -EINVAL;
	}
	uint64_t w_exp_stride = 0u, s_exp_stride = 0u;
	uint64_t w_total = 0u, s_total = 0u;
	if (!checked_mul_u64(R, K_half, w_exp_stride) ||
	    !checked_mul_u64(R, Sk, s_exp_stride) ||
	    !checked_mul_u64(E, w_exp_stride, w_total) ||
	    !checked_mul_u64(E, s_exp_stride, s_total) ||
	    w_total != static_cast<uint64_t>(rt.nbytes) ||
	    s_total != static_cast<uint64_t>(sc.nbytes)) {
		set_err(err, "NVFP4 byte size mismatch on '" + raw_name + "'");
		return -EINVAL;
	}
	if (sc.data && sc.nbytes > 0u &&
	    (std::memchr(sc.data, 0x7F, sc.nbytes) != nullptr ||
	     std::memchr(sc.data, 0xFF, sc.nbytes) != nullptr)) {
		set_err(err, "invalid FP8 E4M3FN NaN (0x7F/0xFF) scale on '" + sc.raw_name + "'");
		return -EINVAL;
	}

	/* weight_global_scale (quantization scale) -> owned reciprocal weight_scale_2 plane. */
	const SafetensorsRawTensor &gs = it_gs->second;
	ScalarScaleGeom gg;
	int rc = check_f32_scalar_scale(gs, is_3d, E, "weight_global_scale", gg, err);
	if (rc != 0)
		return rc;
	float *inv = alloc_owned_scales(static_cast<size_t>(gg.n_floats));
	for (uint64_t i = 0u; i < gg.n_floats; i++) {
		const float v = read_scalar_f32(gs.data, PlaneDtype::F32, static_cast<size_t>(i));
		inv[i] = 1.0f / v;
		if (!std::isfinite(inv[i]) || inv[i] <= 0.0f) {
			set_err(err, "NVFP4 weight_global_scale reciprocal is not finite and positive on '" +
				     gs.raw_name + "'");
			return -EINVAL;
		}
	}
	WeightPlane p_global{
		reinterpret_cast<const uint8_t *>(inv),
		static_cast<size_t>(gg.n_floats * sizeof(float)),
		static_cast<uint32_t>(sizeof(float)),
		gg.exp_stride,
		PlaneDtype::F32,
		PlaneLayout::InputVec,
		1u,
		1u,
		0u,
	};

	/* input_global_scale: calibration scalar, validated and carried verbatim (zero-copy). */
	uint32_t flags = kFp4FlagHasGlobalScale;
	WeightPlane p_input{};
	auto it_in = raw_tensors.find(stem + ".input_global_scale");
	if (it_in != raw_tensors.end()) {
		ScalarScaleGeom ig;
		rc = check_f32_scalar_scale(it_in->second, is_3d, E, "input_global_scale", ig, err);
		if (rc != 0)
			return rc;
		flags |= kFp4FlagHasInputScale;
		p_input = WeightPlane{
			it_in->second.data,
			it_in->second.nbytes,
			static_cast<uint32_t>(sizeof(float)),
			ig.exp_stride,
			PlaneDtype::F32,
			PlaneLayout::InputVec,
			1u,
			1u,
			0u,
		};
	}

	rec.transform = TransformKind::Fp4;

	rec.view.format  = WeightFormat::Fp4;
	rec.view.type    = GgmlType::Unknown;
	rec.view.ndims   = is_3d ? 3u : 2u;
	rec.view.dims[0] = K;
	rec.view.dims[1] = R;
	rec.view.dims[2] = is_3d ? E : 1u;
	rec.view.dims[3] = 1u;
	rec.view.data    = rt.data;
	rec.view.nbytes  = rt.nbytes;

	WeightBundle &wb = rec.view.bundle;
	wb.format       = WeightFormat::Fp4;
	wb.ggml_type    = GgmlType::Unknown;
	wb.n_planes     = fp4_expected_n_planes(flags);
	wb.bits         = 4u;
	wb.group_size   = kFp4Nvfp4GroupSize;
	wb.format_flags = flags;
	wb.materialized = true;

	wb.planes[0] = WeightPlane{
		rt.data,
		rt.nbytes,
		static_cast<uint32_t>(K_half),
		w_exp_stride,
		PlaneDtype::U8,
		PlaneLayout::RowMajor,
		1u,
		1u,
		0u,
	};
	wb.planes[1] = WeightPlane{
		sc.data,
		sc.nbytes,
		static_cast<uint32_t>(Sk),
		s_exp_stride,
		PlaneDtype::F8E4M3,
		PlaneLayout::Tiled2D,
		1u,
		static_cast<uint16_t>(kFp4Nvfp4GroupSize),
		0u,
	};
	wb.planes[fp4_global_scale_plane(flags)] = p_global;
	if (fp4_has_input_scale(flags))
		wb.planes[fp4_input_scale_plane(flags)] = p_input;

	if (fp4_validate_bundle(wb, static_cast<uint32_t>(K), static_cast<uint32_t>(R),
				is_3d, static_cast<uint32_t>(E)) != 0) {
		set_err(err, "NVFP4 bundle validation failed on '" + raw_name + "'");
		return -EINVAL;
	}
	return 0;
}

int CompressedTensorsSafetensorsStore::build_plain_recipe(const std::string &raw_name,
							  const std::string &canon,
							  const SafetensorsRawTensor &rt,
							  TensorRecipe &rec,
							  std::string *err) const
{
	const ModelConfig &cfg = archive_.config();
	rec = TensorRecipe{};
	rec.view.name = canon;
	rec.primary   = rt;

	/* Special numerical transforms for Qwen3.5+ */
	if (ends_with(canon, ".ssm_a") || ends_with(canon, ".ssm_conv1d.weight") ||
	    hf_is_zero_centered_norm(cfg.arch, canon) ||
	    ends_with(canon, ".ssm_dt.bias") || ends_with(canon, ".ssm_norm.weight")) {
		if (!plane_dtype_is_float(rt.dtype)) {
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
		rec.view.format  = WeightFormat::GgmlBlock;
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
		const uint64_t C = rt.shape[0];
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
		rec.view.format  = WeightFormat::GgmlBlock;
		rec.view.type    = GgmlType::F32;
		rec.view.ndims   = 2u;
		rec.view.dims[0] = K;
		rec.view.dims[1] = C;
		rec.view.nbytes  = static_cast<size_t>(nb);
		rec.view.data    = rt.data;
		return 0;
	}
	if (hf_is_zero_centered_norm(cfg.arch, canon)) {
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
		rec.transform    = TransformKind::NormAddOneF32;
		rec.view.format  = WeightFormat::GgmlBlock;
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
		rec.view.format  = WeightFormat::GgmlBlock;
		rec.view.type    = GgmlType::F32;
		rec.view.ndims   = 1u;
		rec.view.dims[0] = rt.shape[0];
		rec.view.nbytes  = static_cast<size_t>(nb);
		rec.view.data    = rt.data;
		return 0;
	}

	/* Direct unquantized tensor (F32 / F16 / BF16) */
	GgmlType gt = GgmlType::Unknown;
	if (rt.dtype == PlaneDtype::F32)       gt = GgmlType::F32;
	else if (rt.dtype == PlaneDtype::F16)  gt = GgmlType::F16;
	else if (rt.dtype == PlaneDtype::BF16) gt = GgmlType::BF16;
	else {
		set_err(err, "unsupported unquantized dtype on '" + raw_name + "'");
		return -ENOTSUP;
	}

	rec.transform   = TransformKind::Direct;
	rec.view.format = WeightFormat::GgmlBlock;
	rec.view.type   = gt;
	if (canon == "vision.patch_embed.weight" && rt.shape.size() > 2u) {
		/* Conv patch kernel [out, in, (t,) kh, kw] -> 2D [in_flat, out]. */
		uint64_t in_flat = 1u;
		for (size_t i = 1u; i < rt.shape.size(); i++)
			in_flat *= rt.shape[i];
		rec.view.ndims   = 2u;
		rec.view.dims[0] = in_flat;
		rec.view.dims[1] = rt.shape[0];
	} else if (canon == "vision.pos_embed.weight" && rt.shape.size() == 3u) {
		rec.view.ndims = 2u;
		rec.view.dims[0] = rt.shape[2];
		rec.view.dims[1] = rt.shape[0] * rt.shape[1];
	} else if (rt.shape.empty() && rt.nbytes > 0u) {
		rec.view.ndims = 1u;
		rec.view.dims[0] = 1u;
	} else {
		rec.view.ndims = static_cast<uint32_t>(std::min<size_t>(rt.shape.size(), 4u));
		for (uint32_t i = 0u; i < rec.view.ndims; i++)
			rec.view.dims[i] = rt.shape[rec.view.ndims - 1u - i];
	}
	rec.view.data   = rt.data;
	rec.view.nbytes = rt.nbytes;
	rec.view.bundle = weight_bundle_from_tensor_view(rec.view);
	return 0;
}

int CompressedTensorsSafetensorsStore::build_canonical_recipes(std::string *err)
{
	ModelConfig &cfg        = archive_.mutable_config();
	const auto &raw_tensors = archive_.raw_tensors();

	JsonValue standalone_qcfg;
	const JsonValue *qcfg = find_quantization_config(archive_, standalone_qcfg);
	const JsonValue *qm   = qcfg ? qcfg->find("quant_method") : nullptr;
	if (!qm || !qm->is_string() || qm->as_string() != "compressed-tensors") {
		set_err(err, "not a compressed-tensors checkpoint (quantization_config.quant_method != "
			     "\"compressed-tensors\") in " + archive_.dir_path());
		return -ENOTSUP;
	}
	CompressedTensorsQuantConfig qc;
	int rc = parse_quant_config(*qcfg, qc, err);
	if (rc != 0)
		return rc;

	struct ExpertKey {
		uint32_t    layer;
		std::string kind;
		bool operator<(const ExpertKey &o) const
		{
			return layer != o.layer ? layer < o.layer : kind < o.kind;
		}
	};
	std::map<ExpertKey, std::map<uint32_t, TensorRecipe>> per_expert_map;

	std::vector<std::string> sorted_names;
	sorted_names.reserve(raw_tensors.size());
	for (const auto &kv : raw_tensors)
		sorted_names.push_back(kv.first);
	std::sort(sorted_names.begin(), sorted_names.end());

	for (const std::string &raw_name : sorted_names) {
		std::string stem, suf;
		const bool has_suf = ct_split_suffix(raw_name, stem, suf);
		if (has_suf && is_ct_aux_suffix(suf))
			continue;

		const bool is_packed = has_suf && suf == "weight_packed";
		std::string canon;
		int32_t     exp_idx   = -1;
		std::string exp_kind;
		uint32_t    exp_layer = 0u;
		if (hf_is_vision_key(raw_name)) {
			if (!hf_map_vision_tensor_name(raw_name, canon))
				continue;
			if (canon == "vision.patch_embed.weight")
				has_vision_ = true;

		} else if (!hf_map_to_canonical(hf_strip_prefix(is_packed ? stem + ".weight" : raw_name), cfg,
						 canon, &exp_idx, &exp_kind, &exp_layer)) {
			continue;
		}

		const SafetensorsRawTensor &rt = raw_tensors.at(raw_name);
		TensorRecipe rec;
		if (is_packed) {
			rc = build_nvfp4_recipe(qc, raw_name, stem, canon, rt, rec, err);
		} else if (rt.dtype == PlaneDtype::F8E4M3) {
			if (!has_suf || suf != "weight") {
				set_err(err, "FP8 E4M3 tensor '" + raw_name + "' must have .weight suffix");
				return -EINVAL;
			}
			rc = build_fp8_recipe(qc, raw_name, stem, canon, rt, rec, err);
		} else {
			rc = build_plain_recipe(raw_name, canon, rt, rec, err);
		}
		if (rc != 0)
			return rc;

		if (exp_idx >= 0) {
			auto &emap = per_expert_map[ExpertKey{exp_layer, exp_kind}];
			const uint32_t eidx = static_cast<uint32_t>(exp_idx);
			if (emap.count(eidx) != 0u) {
				set_err(err, "duplicate expert index " + std::to_string(eidx) +
					     " for layer " + std::to_string(exp_layer) + " " +
					     exp_kind + " (raw '" + raw_name + "')");
				return -EINVAL;
			}
			emap.emplace(eidx, std::move(rec));
		} else {
			if (recipe_index_.count(canon) != 0u) {
				set_err(err, "duplicate canonical tensor '" + canon +
					     "' (raw '" + raw_name + "')");
				return -EINVAL;
			}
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
		const uint32_t E = static_cast<uint32_t>(emap.size());
		const TensorRecipe &first = emap.begin()->second;
		const std::string canon =
			"blk." + std::to_string(ek.layer) + ".ffn_" + ek.kind + "_exps.weight";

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
		stacked.transform                = TransformKind::StackedExperts;
		stacked.view.name                = canon;
		stacked.view.format              = first.view.format;
		stacked.view.type                = first.view.type;
		stacked.view.ndims               = 3u;
		stacked.view.dims[0]             = first.view.dims[0];
		stacked.view.dims[1]             = first.view.dims[1];
		stacked.view.dims[2]             = E;
		stacked.view.dims[3]             = 1u;
		stacked.view.nbytes              = stacked_bytes;
		stacked.view.data                = nullptr; /* unmaterialized until materialize_bundle() */
		stacked.view.bundle              = first.view.bundle;
		stacked.view.bundle.materialized = false;
		for (uint32_t p = 0u; p < stacked.view.bundle.n_planes; p++) {
			size_t plane_total = 0u;
			if (!checked_mul_size(first.view.bundle.planes[p].nbytes,
					      static_cast<size_t>(E), plane_total)) {
				set_err(err, "stacked expert plane byte overflow for " + canon);
				return -EINVAL;
			}
			stacked.view.bundle.planes[p].data   = nullptr;
			stacked.view.bundle.planes[p].nbytes = plane_total;
			stacked.view.bundle.planes[p].expert_stride =
				static_cast<uint64_t>(first.view.bundle.planes[p].nbytes);
		}

		stacked.expert_recipes.reserve(E);
		for (uint32_t e = 0u; e < E; e++) {
			auto it = emap.find(e);
			if (it == emap.end()) {
				set_err(err, "missing expert " + std::to_string(e) + " for " + canon);
				return -EINVAL;
			}
			const TensorView &ev = it->second.view;
			if (ev.ndims != 2u ||
			    ev.dims[0] != first.view.dims[0] ||
			    ev.dims[1] != first.view.dims[1] ||
			    ev.format != first.view.format ||
			    ev.type != first.view.type ||
			    ev.nbytes != first.view.nbytes ||
			    ev.bundle.n_planes != first.view.bundle.n_planes ||
			    ev.bundle.bits != first.view.bundle.bits ||
			    ev.bundle.group_size != first.view.bundle.group_size ||
			    ev.bundle.format_flags != first.view.bundle.format_flags) {
				set_err(err, "heterogeneous expert quant/shape inside " + canon);
				return -EINVAL;
			}
			for (uint32_t p = 0u; p < ev.bundle.n_planes; p++) {
				if (ev.bundle.planes[p].dtype != first.view.bundle.planes[p].dtype ||
				    ev.bundle.planes[p].layout != first.view.bundle.planes[p].layout ||
				    ev.bundle.planes[p].tile_r != first.view.bundle.planes[p].tile_r ||
				    ev.bundle.planes[p].tile_k != first.view.bundle.planes[p].tile_k ||
				    ev.bundle.planes[p].tile_row_phase != first.view.bundle.planes[p].tile_row_phase ||
				    ev.bundle.planes[p].row_bytes != first.view.bundle.planes[p].row_bytes ||
				    ev.bundle.planes[p].nbytes != first.view.bundle.planes[p].nbytes) {
					set_err(err, "heterogeneous expert plane layout/dtype/size inside " + canon);
					return -EINVAL;
				}
			}
			stacked.expert_recipes.push_back(it->second);
		}
		if (recipe_index_.count(canon) != 0u) {
			set_err(err, "duplicate canonical tensor '" + canon +
				     "' (conflicting native 3D and per-expert 2D experts)");
			return -EINVAL;
		}
		recipe_index_[canon] = recipes_.size();
		recipes_.push_back(std::move(stacked));
	}

	if (find_tensor("output.weight") == nullptr)
		cfg.tied_embeddings = true;
	for (uint32_t l = 0u; l < cfg.n_layers; l++) {
		if (cfg.layer_kind(l) == LayerKind::FullAttention) {
			if (find_tensor("blk." + std::to_string(l) + ".attn_q_norm.weight") !=
			    nullptr) {
				cfg.has_qk_norm = true;
				if (cfg.arch == ArchKind::Cohere)
					cfg.qk_norm_per_head_layernorm = true;
			}
			if (const TensorView *qv = find_tensor("blk." + std::to_string(l) + ".attn_q.weight")) {
				const uint64_t q_out  = qv->dims[1];
				const uint64_t base_q = static_cast<uint64_t>(cfg.n_heads) *
				                        cfg.head_dim_for_layer(l);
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
	hf_reconcile_gptoss_moe_layout(
		[this](const std::string &name) { return find_tensor(name); }, cfg);

	return 0;
}

int CompressedTensorsSafetensorsStore::open(const std::string &path, std::string *err)

{
	close();
	int rc = archive_.open(path, err);
	if (rc != 0)
		return rc;
	rc = build_canonical_recipes(err);
	if (rc != 0) {
		close();
		return rc;
	}
	return 0;
}

const TensorView *CompressedTensorsSafetensorsStore::find_tensor(const std::string &name) const
{
	auto it = recipe_index_.find(name);
	if (it == recipe_index_.end())
		return nullptr;
	return &recipes_[it->second].view;
}

void CompressedTensorsSafetensorsStore::for_each_tensor(
	const std::function<void(const std::string &, const TensorView &)> &fn) const
{
	if (!fn)
		return;
	for (const TensorRecipe &rec : recipes_)
		fn(rec.view.name, rec.view);
}

int CompressedTensorsSafetensorsStore::parse_model_config(ModelConfig &out, std::string *err) const
{
	if (!is_open()) {
		set_err(err, "CompressedTensorsSafetensorsStore is not open");
		return -EINVAL;
	}
	out = archive_.config();
	return 0;
}

int CompressedTensorsSafetensorsStore::parse_vision_config(VisionConfig &out, std::string *err) const
{
	if (!is_open()) {
		set_err(err, "CompressedTensorsSafetensorsStore is not open");
		return -EINVAL;
	}
	if (!has_vision_) {
		set_err(err, "model store does not contain a vision encoder");
		return -ENOTSUP;
	}
	return hf_parse_vision_config(archive_.dir_path(), archive_.config_json(), out, err);
}

int CompressedTensorsSafetensorsStore::load_tokenizer(Tokenizer &tok, std::string *err) const
{
	return archive_.load_tokenizer(tok, err);
}

int CompressedTensorsSafetensorsStore::materialize_recipe(const TensorRecipe &rec,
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

	case TransformKind::Fp8Block2D:
	case TransformKind::Fp4:
		set_err(err, "compressed-tensors quantized tensor '" + rec.view.name +
			     "' requires materialize_bundle() (no 1D repacking)");
		return -ENOTSUP;

	case TransformKind::NormAddOneF32:
	case TransformKind::NegExpF32:
	case TransformKind::CastF32: {
		if (!plane_dtype_is_float(rec.primary.dtype)) {
			set_err(err, "unsupported non-float dtype for transform on " + rec.view.name);
			return -EINVAL;
		}
		const size_t eb = plane_dtype_bytes(rec.primary.dtype);
		if (eb == 0u || (rec.primary.nbytes % eb) != 0u)
			return -EINVAL;
		const size_t n = rec.primary.nbytes / eb;
		size_t out_bytes = 0u;
		if (!checked_mul_size(n, sizeof(float), out_bytes))
			return -EINVAL;
		scratch.resize(out_bytes);
		auto *dst = reinterpret_cast<float *>(scratch.data());
		for (size_t i = 0u; i < n; i++) {
			float v = read_scalar_f32(rec.primary.data, rec.primary.dtype, i);
			if (rec.transform == TransformKind::NormAddOneF32)
				v += 1.0f;
			else if (rec.transform == TransformKind::NegExpF32)
				v = -std::exp(v);
			dst[i] = v;
		}
		*out_ptr    = scratch.data();
		*out_nbytes = out_bytes;
		return 0;
	}

	case TransformKind::StackedExperts: {
		if (rec.view.format == WeightFormat::Fp8Block2D || rec.view.format == WeightFormat::Fp4 ||
		    rec.view.bundle.n_planes > 1u) {
			set_err(err, "compressed-tensors quantized tensor '" + rec.view.name +
				     "' requires materialize_bundle() (no 1D repacking)");
			return -ENOTSUP;
		}
		scratch.clear();
		scratch.reserve(rec.view.nbytes);
		std::vector<uint8_t> one_scratch;
		for (const TensorRecipe &er : rec.expert_recipes) {
			const uint8_t *ep = nullptr;
			size_t en = 0u;
			int rc = materialize_recipe(er, one_scratch, &ep, &en, err);
			if (rc != 0)
				return rc;
			scratch.insert(scratch.end(), ep, ep + en);
		}
		*out_ptr    = scratch.data();
		*out_nbytes = scratch.size();
		return 0;
	}
	}
	return -EINVAL;
}

int CompressedTensorsSafetensorsStore::materialize_recipe_bundle(const TensorRecipe &rec,
								 std::vector<std::vector<uint8_t>> &plane_scratch,
								 WeightBundle &out,
								 std::string *err) const
{
	plane_scratch.clear();
	switch (rec.transform) {
	case TransformKind::Direct:
		out = rec.view.bundle;
		if (out.n_planes == 0u)
			out = weight_bundle_from_tensor_view(rec.view);
		return 0;

	case TransformKind::Fp8Block2D:
		/* Zero-copy: both planes point directly into mmap'd safetensors shards. */
		out = rec.view.bundle;
		return (out.n_planes == 2u) ? 0 : -EINVAL;

	case TransformKind::Fp4:
		/* Planes 0/1 (+ optional input scale) are mmap views; the reciprocal global scale is store-owned. */
		out = rec.view.bundle;
		return (out.n_planes >= 3u && out.n_planes <= kMaxWeightPlanes) ? 0 : -EINVAL;

	case TransformKind::NormAddOneF32:
	case TransformKind::NegExpF32:
	case TransformKind::CastF32: {
		std::vector<uint8_t> sc;
		const uint8_t *ptr = nullptr;
		size_t nbytes = 0u;
		int rc = materialize_recipe(rec, sc, &ptr, &nbytes, err);
		if (rc != 0)
			return rc;
		plane_scratch.push_back(std::move(sc));
		TensorView mv = rec.view;
		mv.data   = plane_scratch[0].data();
		mv.nbytes = nbytes;
		mv.bundle = WeightBundle{};
		out = weight_bundle_from_tensor_view(mv);
		if (out.n_planes == 0u) {
			out.format           = WeightFormat::GgmlBlock;
			out.ggml_type        = mv.type;
			out.materialized     = (mv.data != nullptr);
			out.n_planes         = 1u;
			out.planes[0].data   = mv.data;
			out.planes[0].nbytes = mv.nbytes;
			out.planes[0].dtype  = PlaneDtype::RawBlock;
		}
		return 0;
	}

	case TransformKind::StackedExperts: {
		if (rec.expert_recipes.empty())
			return -EINVAL;
		const uint32_t np = rec.view.bundle.n_planes;
		if (np == 0u || np > kMaxWeightPlanes)
			return -EINVAL;
		plane_scratch.resize(np);
		for (uint32_t p = 0u; p < np; p++)
			plane_scratch[p].reserve(rec.view.bundle.planes[p].nbytes);

		std::vector<std::vector<uint8_t>> one_scratch;
		for (const TensorRecipe &er : rec.expert_recipes) {
			WeightBundle eb{};
			int rc = materialize_recipe_bundle(er, one_scratch, eb, err);
			if (rc != 0)
				return rc;
			if (eb.n_planes != np)
				return -EINVAL;
			for (uint32_t p = 0u; p < np; p++) {
				if (!eb.planes[p].data && eb.planes[p].nbytes > 0u)
					return -EINVAL;
				if (eb.planes[p].nbytes > 0u) {
					plane_scratch[p].insert(plane_scratch[p].end(),
								eb.planes[p].data,
								eb.planes[p].data + eb.planes[p].nbytes);
				}
			}
		}

		out = rec.view.bundle;
		out.materialized = true;
		for (uint32_t p = 0u; p < np; p++) {
			out.planes[p].data   = plane_scratch[p].data();
			out.planes[p].nbytes = plane_scratch[p].size();
		}
		return 0;
	}
	}
	return -EINVAL;
}

int CompressedTensorsSafetensorsStore::materialize_tensor(const TensorView &tv,
							  std::vector<uint8_t> &scratch,
							  const uint8_t **out_ptr,
							  size_t *out_nbytes,
							  std::string *err) const
{
	/* Fail fast before touching/reserving scratch for any multi-plane or quantized tensor. */
	if (tv.format == WeightFormat::Fp8Block2D || tv.format == WeightFormat::Fp4 ||
	    tv.bundle.n_planes > 1u) {
		set_err(err, "compressed-tensors quantized tensor '" + tv.name +
			     "' requires materialize_bundle() (no 1D repacking)");
		return -ENOTSUP;
	}
	if (!out_ptr || !out_nbytes)
		return -EINVAL;
	auto it = recipe_index_.find(tv.name);
	if (it == recipe_index_.end()) {
		set_err(err, "tensor not found in CompressedTensorsSafetensorsStore: " + tv.name);
		return -ENOENT;
	}
	const TensorRecipe &rec = recipes_[it->second];
	if (rec.view.format == WeightFormat::Fp8Block2D || rec.view.format == WeightFormat::Fp4 ||
	    rec.view.bundle.n_planes > 1u) {
		set_err(err, "compressed-tensors quantized tensor '" + rec.view.name +
			     "' requires materialize_bundle() (no 1D repacking)");
		return -ENOTSUP;
	}
	return materialize_recipe(rec, scratch, out_ptr, out_nbytes, err);
}

int CompressedTensorsSafetensorsStore::materialize_bundle(const TensorView &tv,
							  std::vector<std::vector<uint8_t>> &plane_scratch,
							  WeightBundle &out,
							  std::string *err) const
{
	auto it = recipe_index_.find(tv.name);
	if (it == recipe_index_.end()) {
		set_err(err, "tensor not found in CompressedTensorsSafetensorsStore: " + tv.name);
		return -ENOENT;
	}
	const TensorRecipe &rec = recipes_[it->second];
	if (rec.transform == TransformKind::Fp8Block2D ||
	    rec.transform == TransformKind::Fp4 ||
	    rec.transform == TransformKind::StackedExperts) {
		return materialize_recipe_bundle(rec, plane_scratch, out, err);
	}
	return ModelStore::materialize_bundle(rec.view, plane_scratch, out, err);
}

int CompressedTensorsSafetensorsStore::materialize_expert_slice(
	const TensorView &tv, uint32_t expert_id, std::vector<std::vector<uint8_t>> &plane_scratch,
	WeightBundle &out, std::string *err) const
{
	plane_scratch.clear();
	out = WeightBundle{};
	auto it = recipe_index_.find(tv.name);
	if (it == recipe_index_.end()) {
		set_err(err, "tensor not found in CompressedTensorsSafetensorsStore: " + tv.name);
		return -ENOENT;
	}
	const TensorRecipe &rec = recipes_[it->second];
	if (rec.transform == TransformKind::StackedExperts) {
		if (expert_id >= rec.expert_recipes.size()) {
			set_err(err,
			        "expert_id out of range in CompressedTensorsSafetensorsStore: " +
			                tv.name);
			return -EINVAL;
		}
		int rc = materialize_recipe_bundle(rec.expert_recipes[expert_id], plane_scratch,
		                                   out, err);
		if (rc != 0)
			return rc;
		const uint32_t np = rec.view.bundle.n_planes;
		if (out.n_planes != np)
			return -EINVAL;
		for (uint32_t p = 0u; p < np; p++)
			out.planes[p].expert_stride = rec.view.bundle.planes[p].expert_stride;
		out.materialized = true;
		return 0;
	}
	return ModelStore::materialize_expert_slice(rec.view, expert_id, plane_scratch, out, err);
}

} /* namespace cinder */
