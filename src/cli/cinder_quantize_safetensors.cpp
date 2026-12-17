/*
 * Cinder CLI: src/cli/cinder_quantize_safetensors.cpp
 *
 * Zero-Python streaming offline safetensors quantizer (`cinder quantize`):
 *   - MLX Affine (2, 3, 4, 5, 6, 8-bit; group_size 32, 64, 128; per-module overrides)
 *   - MLX / OCP MXFP4 (mode: "mxfp4", bits=4, group_size=32)
 *   - HF FP8 E4M3FN (2D [B, B] block or per-row OutputVec scales)
 */

#include "cli/cinder_quantize_safetensors.h"
#include "hf_config.h"
#include "json.h"
#include "model_store.h"
#include "quant_encode.h"
#include "quant_format.h"
#include "safetensors_hf.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace cinder::cli
{
namespace
{

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool str_starts_with(const std::string &s, const char *pref)
{
	const size_t n = std::strlen(pref);
	return s.size() >= n && s.compare(0u, n, pref) == 0;
}

bool str_ends_with(const std::string &s, const char *suf)
{
	const size_t n = std::strlen(suf);
	return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

bool is_float_plane_dtype(PlaneDtype dt)
{
	return dt == PlaneDtype::F32 || dt == PlaneDtype::F16 || dt == PlaneDtype::BF16;
}

const char *plane_dtype_st_name(PlaneDtype dt)
{
	switch (dt) {
	case PlaneDtype::F32:
		return "F32";
	case PlaneDtype::F16:
		return "F16";
	case PlaneDtype::BF16:
		return "BF16";
	case PlaneDtype::F8E4M3:
		return "F8_E4M3";
	case PlaneDtype::U8:
	case PlaneDtype::RawBlock:
	case PlaneDtype::E8M0:
		return "U8";
	case PlaneDtype::I16:
		return "I16";
	case PlaneDtype::U32:
		return "U32";
	case PlaneDtype::I32:
		return "I32";
	case PlaneDtype::I64:
		return "I64";
	case PlaneDtype::Bool:
		return "BOOL";
	case PlaneDtype::Unknown:
		break;
	}
	return "U8";
}

size_t plane_dtype_elem_bytes(PlaneDtype dt)
{
	switch (dt) {
	case PlaneDtype::I64:
		return 8u;
	case PlaneDtype::F32:
	case PlaneDtype::U32:
	case PlaneDtype::I32:
		return 4u;
	case PlaneDtype::F16:
	case PlaneDtype::BF16:
	case PlaneDtype::I16:
		return 2u;
	case PlaneDtype::F8E4M3:
	case PlaneDtype::U8:
	case PlaneDtype::RawBlock:
	case PlaneDtype::E8M0:
	case PlaneDtype::Bool:
		return 1u;
	case PlaneDtype::Unknown:
		break;
	}
	return 0u;
}

PlaneDtype ggml_to_float_plane_dtype(GgmlType gt)
{
	switch (gt) {
	case GgmlType::F32:
		return PlaneDtype::F32;
	case GgmlType::F16:
		return PlaneDtype::F16;
	case GgmlType::BF16:
		return PlaneDtype::BF16;
	default:
		return PlaneDtype::Unknown;
	}
}

static constexpr const char *kCopyAssets[] = {
	"tokenizer.json",
	"tokenizer_config.json",
	"special_tokens_map.json",
	"generation_config.json",
	"vocab.json",
	"merges.txt",
	"tokenizer.model",
	"tokenizer.tiktoken",
	"tiktoken.model",
	"chat_template.jinja",
	"added_tokens.json",
	"preprocessor_config.json",
	"processor_config.json",
	"image_processor_config.json",
	"video_preprocessor_config.json",
	"feature_extractor_config.json",
	"audio_processor_config.json",
	"modules.json",
	"config_sentence_transformers.json",
};

bool is_copy_asset_filename(const std::string &fname)
{
	for (const char *asset : kCopyAssets) {
		if (fname == asset)
			return true;
	}
	return false;
}

bool is_safe_relative_subdir(const std::string &raw)
{
	if (raw.empty() || raw[0] == '/' || raw[0] == '\\')
		return false;
	if (raw.find('\0') != std::string::npos || raw.find('\\') != std::string::npos)
		return false;
	std::string p = raw;
	if (p.size() > 1u && p.back() == '/')
		p.pop_back();
	size_t start = 0u;
	size_t count = 0u;
	while (start < p.size()) {
		const size_t slash = p.find('/', start);
		const std::string seg = (slash == std::string::npos)
		                                ? p.substr(start)
		                                : p.substr(start, slash - start);
		if (seg.empty() || seg == "." || seg == "..")
			return false;
		count++;
		if (slash == std::string::npos)
			break;
		start = slash + 1u;
	}
	return count > 0u;
}

int collect_sentence_transformer_subdirs(const fs::path &dir, std::vector<std::string> &out_subdirs,
                                         bool validate_paths, std::string *err)
{
	out_subdirs.clear();
	std::error_code ec;
	const fs::path mods_path = dir / "modules.json";
	if (!fs::exists(mods_path, ec) || ec || !fs::is_regular_file(mods_path, ec) || ec)
		return 0;

	std::ifstream ifs(mods_path, std::ios::binary);
	if (!ifs.is_open()) {
		if (validate_paths) {
			set_err(err, "failed to read modules.json: " + mods_path.string());
			return -EIO;
		}
		return 0;
	}
	const std::string raw((std::istreambuf_iterator<char>(ifs)),
	                      std::istreambuf_iterator<char>());
	JsonValue mods;
	if (json_parse(raw, mods, nullptr) != 0 || !mods.is_array()) {
		if (validate_paths) {
			set_err(err, "invalid modules.json in " + dir.string());
			return -EINVAL;
		}
		return 0;
	}

	std::set<std::string> seen;
	for (const JsonValue &entry : mods.as_array()) {
		if (!entry.is_object())
			continue;
		const JsonValue *tv = entry.find("type");
		const JsonValue *pv = entry.find("path");
		if (!tv || !tv->is_string() || !pv || !pv->is_string())
			continue;
		const std::string &mtype = tv->as_string();
		const std::string &mpath = pv->as_string();
		if (mpath.empty())
			continue;
		if (mtype.find("Pooling") == std::string::npos &&
		    mtype.find("Dense") == std::string::npos)
			continue;
		if (!is_safe_relative_subdir(mpath)) {
			if (validate_paths) {
				set_err(err,
				        "unsafe relative module path in modules.json: " + mpath);
				return -EINVAL;
			}
			continue;
		}
		if (seen.insert(mpath).second)
			out_subdirs.push_back(mpath);
	}
	return 0;
}

int read_source_shard_dtypes(const fs::path &in_path, const fs::path &dir_path,
                             std::unordered_map<std::string, std::string> &out_dtypes,
                             std::string *err)
{
	out_dtypes.clear();
	std::vector<fs::path> shard_paths;
	std::error_code ec;
	if (!fs::is_directory(in_path, ec)) {
		if (ec) {
			set_err(err, "failed to stat input path '" + in_path.string() +
			                     "': " + ec.message());
			return -EIO;
		}
		shard_paths.push_back(in_path);
	} else {
		const fs::path idx_path = dir_path / "model.safetensors.index.json";
		if (fs::exists(idx_path, ec) && !ec && fs::is_regular_file(idx_path, ec) && !ec) {
			std::ifstream ifs(idx_path, std::ios::binary);
			if (!ifs.is_open()) {
				set_err(err, "failed to open index: " + idx_path.string());
				return -EIO;
			}
			const std::string idx_raw((std::istreambuf_iterator<char>(ifs)),
			                          std::istreambuf_iterator<char>());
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
				if (kv.second.is_string() && !kv.second.as_string().empty())
					unique_files.insert(kv.second.as_string());
			}
			for (const std::string &fname : unique_files)
				shard_paths.push_back(dir_path / fname);
		} else {
			const fs::path single = dir_path / "model.safetensors";
			if (fs::exists(single, ec) && !ec && fs::is_regular_file(single, ec) &&
			    !ec) {
				shard_paths.push_back(single);
			} else {
				for (const auto &ent : fs::directory_iterator(dir_path, ec)) {
					if (ec) {
						set_err(err, "failed to list shards in '" +
						                     dir_path.string() +
						                     "': " + ec.message());
						return -EIO;
					}
					if (!ent.is_regular_file(ec) || ec)
						continue;
					if (str_ends_with(ent.path().filename().string(),
					                  ".safetensors"))
						shard_paths.push_back(ent.path());
				}
				std::sort(shard_paths.begin(), shard_paths.end());
			}
		}
	}

	constexpr uint64_t kMaxHeaderBytes = 64ull * 1024ull * 1024ull;
	for (const fs::path &sp : shard_paths) {
		std::ifstream ifs(sp, std::ios::binary);
		if (!ifs.is_open()) {
			set_err(err, "failed to open source shard header: " + sp.string());
			return -EIO;
		}
		uint8_t len_bytes[8] = {};
		ifs.read(reinterpret_cast<char *>(len_bytes), 8);
		if (!ifs.good()) {
			set_err(err, "failed to read safetensors header length: " + sp.string());
			return -EINVAL;
		}
		uint64_t hdr_len = 0u;
		for (int b = 0; b < 8; b++)
			hdr_len |= static_cast<uint64_t>(len_bytes[b]) << (b * 8);
		if (hdr_len == 0u || hdr_len > kMaxHeaderBytes) {
			set_err(err, "invalid safetensors header length in " + sp.string());
			return -EINVAL;
		}
		std::string hdr_str(static_cast<size_t>(hdr_len), '\0');
		ifs.read(hdr_str.data(), static_cast<std::streamsize>(hdr_len));
		if (!ifs.good()) {
			set_err(err, "failed to read safetensors JSON header: " + sp.string());
			return -EINVAL;
		}
		JsonValue hdr;
		if (json_parse(hdr_str, hdr, err) != 0 || !hdr.is_object())
			return -EINVAL;
		for (const auto &kv : hdr.as_object()) {
			if (kv.first == "__metadata__" || !kv.second.is_object())
				continue;
			if (const JsonValue *dtv = kv.second.find("dtype");
			    dtv && dtv->is_string()) {
				out_dtypes[kv.first] = dtv->as_string();
			}
		}
	}
	return 0;
}

bool split_quant_companion_suffix(
	const std::string &raw_name,
	const std::unordered_map<std::string, SafetensorsRawTensor> &raw_tensors,
	std::string &stem_out)
{
	static constexpr const char *kDotCompanions[] = {
		".weight_global_scale",
		".input_global_scale",
		".weight_zero_point",
		".input_zero_point",
		".activation_scale",
		".weight_scale_inv",
		".weight_scale_2",
		".weight_scale",
		".weight_g_idx",
		".weight_shape",
		".input_scale",
		".scales",
		".biases",
		".qzeros",
		".g_idx",
		".suh",
		".svh",
		".su",
		".sv",
		".mcg",
		".mul1",
	};
	for (const char *suf : kDotCompanions) {
		const size_t n = std::strlen(suf);
		if (raw_name.size() > n && raw_name.compare(raw_name.size() - n, n, suf) == 0) {
			stem_out = raw_name.substr(0u, raw_name.size() - n);
			return true;
		}
	}
	if (raw_name.size() > 7u && raw_name.compare(raw_name.size() - 7u, 7u, "_scales") == 0) {
		const std::string candidate = raw_name.substr(0u, raw_name.size() - 7u);
		if (raw_tensors.count(candidate + "_blocks") != 0u) {
			stem_out = candidate;
			return true;
		}
	}
	return false;
}

bool split_quant_primary_suffix(const std::string &raw_name, std::string &stem_out,
                                bool &is_explicit_quant_primary)
{
	static constexpr const char *kExplicitPrimaries[] = {
		".weight_packed", ".qweight", ".trellis", ".blocks", "_blocks",
	};
	for (const char *suf : kExplicitPrimaries) {
		const size_t n = std::strlen(suf);
		if (raw_name.size() > n && raw_name.compare(raw_name.size() - n, n, suf) == 0) {
			stem_out = raw_name.substr(0u, raw_name.size() - n);
			is_explicit_quant_primary = true;
			return true;
		}
	}
	if (raw_name.size() > 7u && raw_name.compare(raw_name.size() - 7u, 7u, ".weight") == 0) {
		stem_out = raw_name.substr(0u, raw_name.size() - 7u);
		is_explicit_quant_primary = false;
		return true;
	}
	return false;
}

bool has_nonempty_quant_config(const JsonValue &cfg_obj)
{
	if (!cfg_obj.is_object())
		return false;
	for (const char *key : {"quantization", "quantization_config"}) {
		if (const JsonValue *q = cfg_obj.find(key);
		    q && q->is_object() && !q->as_object().empty())
			return true;
	}
	if (const JsonValue *tc = cfg_obj.find("text_config"); tc && tc->is_object()) {
		for (const char *key : {"quantization", "quantization_config"}) {
			if (const JsonValue *q = tc->find(key);
			    q && q->is_object() && !q->as_object().empty())
				return true;
		}
	}
	return false;
}

void strip_quant_config_keys(JsonValue &cfg_obj)
{
	if (!cfg_obj.is_object())
		return;
	auto &obj = cfg_obj.as_object();
	obj.erase("quantization");
	obj.erase("quantization_config");
	if (auto it = obj.find("text_config"); it != obj.end() && it->second.is_object()) {
		auto &tc = it->second.as_object();
		tc.erase("quantization");
		tc.erase("quantization_config");
	}
}

bool is_vision_or_audio_raw_key(const std::string &raw_name, ArchKind arch)
{
	if (arch == ArchKind::Whisper || hf_is_vision_key(raw_name))
		return true;
	return str_starts_with(raw_name, "vision.") || str_starts_with(raw_name, "visual.") ||
	       str_starts_with(raw_name, "vision_tower.") ||
	       str_starts_with(raw_name, "model.visual.") ||
	       str_starts_with(raw_name, "model.vision_tower.") ||
	       str_starts_with(raw_name, "audio.") || str_starts_with(raw_name, "audio_tower.") ||
	       str_starts_with(raw_name, "mm.");
}

bool is_same_or_ancestor_path(const fs::path &ancestor, const fs::path &child)
{
	auto ita = ancestor.begin();
	auto itb = child.begin();
	for (; ita != ancestor.end() && itb != child.end(); ++ita, ++itb) {
		if (*ita != *itb)
			return false;
	}
	return ita == ancestor.end();
}

bool paths_overlap(const fs::path &a, const fs::path &b)
{
	std::error_code eq_ec;
	if (fs::exists(a, eq_ec) && fs::exists(b, eq_ec) && fs::equivalent(a, b, eq_ec) && !eq_ec)
		return true;
	std::error_code eca, ecb;
	const fs::path ca = fs::weakly_canonical(a, eca);
	const fs::path cb = fs::weakly_canonical(b, ecb);
	if (eca || ecb)
		return a.lexically_normal() == b.lexically_normal();
	return is_same_or_ancestor_path(ca, cb) || is_same_or_ancestor_path(cb, ca);
}

std::string format_shard_name(size_t idx_1based, size_t total_shards)
{
	if (total_shards <= 1u)
		return "model.safetensors";
	char buf[64];
	std::snprintf(buf, sizeof(buf), "model-%05zu-of-%05zu.safetensors", idx_1based,
	              total_shards);
	return std::string(buf);
}

uint64_t ceil_div_u64(uint64_t n, uint64_t d)
{
	return (n / d) + ((n % d) != 0u ? 1u : 0u);
}

struct OutputEntry {
	std::string name;
	PlaneDtype dtype = PlaneDtype::Unknown;
	std::string dtype_str;
	std::vector<uint64_t> shape;
	uint64_t nbytes = 0u;
};

enum class GroupMode : uint8_t {
	PassthroughRaw = 0,
	DequantToFloat = 1,
	QuantMlxAffine = 2,
	QuantMlxMxfp4 = 3,
	QuantFp8Block2D = 4,
	QuantFp8Row = 5,
	TransformZeroCenteredNorm = 6,
};

struct TensorGroup {
	GroupMode mode = GroupMode::PassthroughRaw;
	const SafetensorsRawTensor *raw = nullptr;
	const TensorView *deq_tv = nullptr;
	int32_t deq_expert_idx = -1;
	uint32_t E = 1u;
	uint32_t R = 0u;
	uint32_t K = 0u;
	uint32_t bits = 0u;
	uint32_t group_size = 0u;
	uint32_t fp8_block_size = 0u;
	PlaneDtype float_out_dtype = PlaneDtype::BF16;
	std::vector<OutputEntry> entries;
	uint64_t group_bytes = 0u;
};

int validate_options(const SafetensorsQuantOptions &opts, std::string *err)
{
	if (opts.input_path.empty()) {
		set_err(err, "input model path is required");
		return -EINVAL;
	}
	if (opts.output_dir.empty()) {
		set_err(err, "output directory (-o / --output) is required");
		return -EINVAL;
	}
	if (!std::isfinite(opts.max_shard_gb) || opts.max_shard_gb < 0.0001 ||
	    opts.max_shard_gb > 1024.0) {
		set_err(err, "--max-shard-gb must be finite in [0.0001, 1024]");
		return -EINVAL;
	}

	switch (opts.format) {
	case SafetensorsQuantFormat::MlxAffine:
		if (!mlx_affine_bits_supported(opts.bits)) {
			set_err(err, "unsupported MLX bits (expected 2, 3, 4, 5, 6, or 8)");
			return -EINVAL;
		}
		if (!mlx_affine_group_size_supported(opts.group_size)) {
			set_err(err, "unsupported MLX group_size (expected 32, 64, or 128)");
			return -EINVAL;
		}
		if (opts.embed_bits != 0u && !mlx_affine_bits_supported(opts.embed_bits)) {
			set_err(err, "unsupported --embed-bits (expected 2, 3, 4, 5, 6, or 8)");
			return -EINVAL;
		}
		if (opts.output_bits != 0u && !mlx_affine_bits_supported(opts.output_bits)) {
			set_err(err, "unsupported --output-bits (expected 2, 3, 4, 5, 6, or 8)");
			return -EINVAL;
		}
		return 0;

	case SafetensorsQuantFormat::MlxMxfp4:
		if (opts.embed_bits != 0u || opts.output_bits != 0u) {
			set_err(err,
			        "--embed-bits and --output-bits are only valid with mlx2..mlx8");
			return -EINVAL;
		}
		return 0;

	case SafetensorsQuantFormat::Fp8:
		if (opts.quantize_embed) {
			set_err(err, "--quantize-embed is not supported for fp8 checkpoints");
			return -EINVAL;
		}
		if (opts.embed_bits != 0u || opts.output_bits != 0u) {
			set_err(err,
			        "--embed-bits and --output-bits are only valid with mlx2..mlx8");
			return -EINVAL;
		}
		if (opts.fp8_mode == Fp8ScaleMode::Block2D) {
			if (opts.fp8_block_size < 16u || opts.fp8_block_size > 65535u ||
			    (opts.fp8_block_size % 16u) != 0u) {
				set_err(err,
				        "fp8 --block-size must be a multiple of 16 in [16, 65535]");
				return -EINVAL;
			}
		}
		return 0;
	}
	set_err(err, "unsupported safetensors quantization format");
	return -EINVAL;
}

PlaneDtype resolve_fallback_float_dtype(const JsonValue &cfg_json)
{
	if (cfg_json.is_object()) {
		if (const JsonValue *td = cfg_json.find("torch_dtype"); td && td->is_string()) {
			if (td->as_string() == "float16")
				return PlaneDtype::F16;
			if (td->as_string() == "float32")
				return PlaneDtype::F32;
		}
	}
	return PlaneDtype::BF16;
}

int slice_3d_experts(const TensorView &deq_tv, const WeightBundle &wb, const QuantCpuOps *qops,
                     uint32_t e_begin, uint32_t e_end, const std::string &tensor_name,
                     std::vector<WeightBundle> &expert_wbs_out, std::string *err)
{
	if (!qops->slice_expert) {
		set_err(err, "no CPU 3D expert slicer for tensor: " + tensor_name);
		return -ENOTSUP;
	}
	TensorView tv_mat = deq_tv;
	tv_mat.bundle = wb;
	tv_mat.data = wb.planes[0].data;
	tv_mat.nbytes = wb.planes[0].nbytes;
	const uint32_t n_rows = static_cast<uint32_t>(deq_tv.dims[1]);
	expert_wbs_out.clear();
	expert_wbs_out.reserve(e_end - e_begin);
	for (uint32_t e = e_begin; e < e_end; e++) {
		TensorView exp_tv{};
		const int rc = qops->slice_expert(tv_mat, e, 0u, n_rows, exp_tv);
		if (rc != 0) {
			set_err(err, "failed to slice quantized 3D expert tensor: " + tensor_name);
			return rc;
		}
		expert_wbs_out.push_back(weight_bundle_from_tensor_view(exp_tv));
	}
	return 0;
}

int extract_dequantized_expert_slices(const ModelStore &base_store, const TensorGroup &g,
                                      std::vector<std::vector<uint8_t>> &local_psc,
                                      WeightBundle &wb_out, const QuantCpuOps *&qops_out,
                                      std::vector<WeightBundle> &expert_wbs_out, std::string *err)
{
	const int rc = base_store.materialize_bundle(*g.deq_tv, local_psc, wb_out, err);
	if (rc != 0)
		return rc;
	qops_out = find_quant_cpu_ops(wb_out.format);
	if (!qops_out || !qops_out->dequant_row) {
		set_err(err, "no CPU dequantizer for tensor: " + g.entries[0].name);
		return -ENOTSUP;
	}
	expert_wbs_out.clear();
	if (g.deq_tv->ndims == 3u) {
		const uint32_t e_begin =
			(g.deq_expert_idx >= 0) ? static_cast<uint32_t>(g.deq_expert_idx) : 0u;
		const uint32_t e_end = (g.deq_expert_idx >= 0) ? (e_begin + 1u) : g.E;
		return slice_3d_experts(*g.deq_tv, wb_out, qops_out, e_begin, e_end,
		                        g.entries[0].name, expert_wbs_out, err);
	}
	return 0;
}

struct StackedExpertCacheEntry {
	const TensorView *tv = nullptr;
	std::vector<std::vector<uint8_t>> psc;
	WeightBundle wb{};
	const QuantCpuOps *qops = nullptr;
	std::vector<WeightBundle> expert_wbs;
};

class StackedExpertCache
{
public:
	static constexpr size_t kMaxEntries = 4u;

	int get_or_load(const ModelStore &base_store, const TensorView &deq_tv,
	                const std::string &tensor_name, const StackedExpertCacheEntry *&out_entry,
	                std::string *err)
	{
		for (size_t i = 0u; i < entries_.size(); i++) {
			if (entries_[i]->tv == &deq_tv) {
				if (i > 0u) {
					auto hit = std::move(entries_[i]);
					entries_.erase(entries_.begin() +
					               static_cast<std::ptrdiff_t>(i));
					entries_.insert(entries_.begin(), std::move(hit));
				}
				out_entry = entries_.front().get();
				return 0;
			}
		}

		auto fresh = std::make_unique<StackedExpertCacheEntry>();
		fresh->tv = &deq_tv;
		int rc = base_store.materialize_bundle(deq_tv, fresh->psc, fresh->wb, err);
		if (rc != 0)
			return rc;
		fresh->qops = find_quant_cpu_ops(fresh->wb.format);
		if (!fresh->qops || !fresh->qops->dequant_row) {
			set_err(err, "no CPU dequantizer for tensor: " + tensor_name);
			return -ENOTSUP;
		}
		const uint32_t n_experts = static_cast<uint32_t>(deq_tv.dims[2]);
		rc = slice_3d_experts(deq_tv, fresh->wb, fresh->qops, 0u, n_experts, tensor_name,
		                      fresh->expert_wbs, err);
		if (rc != 0)
			return rc;

		if (entries_.size() >= kMaxEntries)
			entries_.pop_back();
		entries_.insert(entries_.begin(), std::move(fresh));
		out_entry = entries_.front().get();
		return 0;
	}

private:
	std::vector<std::unique_ptr<StackedExpertCacheEntry>> entries_;
};

bool write_all(std::ofstream &ofs, const void *data, size_t nbytes)
{
	if (nbytes == 0u)
		return true;
	ofs.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(nbytes));
	return ofs.good();
}

} /* namespace */

int quantize_safetensors(const SafetensorsQuantOptions &opts, SafetensorsQuantStats *stats,
                         std::string *err)
{
	const auto t_start = std::chrono::steady_clock::now();

	int rc = validate_options(opts, err);
	if (rc != 0)
		return rc;

	const fs::path in_path_fs(opts.input_path);
	const fs::path out_dir(opts.output_dir);

	/* Pre-open check: refuse obvious input/output overlap and non-empty output without --overwrite. */
	std::error_code ec;
	if (fs::exists(in_path_fs, ec)) {
		const fs::path in_dir_guess =
			fs::is_directory(in_path_fs, ec) ? in_path_fs : in_path_fs.parent_path();
		if (!in_dir_guess.empty() && paths_overlap(in_dir_guess, out_dir)) {
			set_err(err, "output directory must not overlap input checkpoint: " +
			                     opts.output_dir);
			return -EINVAL;
		}
	}
	if (fs::exists(out_dir, ec)) {
		if (!fs::is_directory(out_dir, ec)) {
			set_err(err,
			        "output path exists and is not a directory: " + opts.output_dir);
			return -ENOTDIR;
		}
		if (!opts.overwrite && !fs::is_empty(out_dir, ec)) {
			set_err(err, "output directory is not empty (pass --overwrite to allow): " +
			                     opts.output_dir);
			return -EEXIST;
		}
	}

	/* 1. Open source safetensors archive. */
	SafetensorsHfArchive archive;
	rc = archive.open(opts.input_path, err);
	if (rc != 0)
		return rc;

	if (paths_overlap(fs::path(archive.dir_path()), out_dir)) {
		set_err(err,
		        "output directory must not overlap input checkpoint: " + opts.output_dir);
		return -EINVAL;
	}

	/* 2. Inspect source tensors & config.json to detect existing quantization. */
	std::vector<const SafetensorsRawTensor *> sorted_raw;
	sorted_raw.reserve(archive.raw_tensors().size());
	uint64_t input_weight_bytes = 0u;
	bool has_unknown_dtype = false;
	for (const auto &kv : archive.raw_tensors()) {
		if (str_starts_with(kv.first, "st_dense."))
			continue;
		sorted_raw.push_back(&kv.second);
		input_weight_bytes += static_cast<uint64_t>(kv.second.nbytes);
		if (kv.second.dtype == PlaneDtype::Unknown)
			has_unknown_dtype = true;
	}
	std::sort(sorted_raw.begin(), sorted_raw.end(),
	          [](const SafetensorsRawTensor *a, const SafetensorsRawTensor *b) {
			  return a->raw_name < b->raw_name;
		  });

	std::unordered_map<std::string, std::string> raw_dtype_strings;
	if (has_unknown_dtype) {
		rc = read_source_shard_dtypes(in_path_fs, fs::path(archive.dir_path()),
		                              raw_dtype_strings, err);
		if (rc != 0)
			return rc;
	}

	std::vector<std::string> st_subdirs;
	rc = collect_sentence_transformer_subdirs(fs::path(archive.dir_path()), st_subdirs, true,
	                                          err);
	if (rc != 0)
		return rc;

	std::set<std::string> quantized_stems;
	std::set<std::string> skip_companions;
	bool has_explicit_quant = false;
	for (const SafetensorsRawTensor *rt : sorted_raw) {
		std::string stem;
		if (split_quant_companion_suffix(rt->raw_name, archive.raw_tensors(), stem)) {
			quantized_stems.insert(stem);
			skip_companions.insert(rt->raw_name);
			continue;
		}
		bool explicit_qp = false;
		if (split_quant_primary_suffix(rt->raw_name, stem, explicit_qp) &&
		    (explicit_qp || !is_float_plane_dtype(rt->dtype))) {
			has_explicit_quant = true;
		}
	}

	bool has_standalone_qcfg = false;
	for (const char *qfname : {"quantization_config.json", "quantize_config.json"}) {
		if (fs::exists(fs::path(archive.dir_path()) / qfname, ec)) {
			has_standalone_qcfg = true;
			break;
		}
	}

	const bool source_is_quantized = has_nonempty_quant_config(archive.config_json()) ||
	                                 !quantized_stems.empty() || has_explicit_quant ||
	                                 has_standalone_qcfg;
	if (source_is_quantized && !opts.requantize) {
		set_err(err, "input checkpoint is already quantized; pass --requantize to "
		             "dequantize and re-quantize");
		return -ENOTSUP;
	}

	std::unique_ptr<ModelStore> base_store;
	if (opts.requantize) {
		rc = open_model_store(opts.input_path, base_store, err);
		if (rc != 0 || !base_store)
			return rc != 0 ? rc : -EIO;
	}

	/* 3. Build deterministic TensorGroup plan. */
	const ModelConfig &cfg = archive.config();
	const PlaneDtype fallback_float_dt = resolve_fallback_float_dtype(archive.config_json());
	const bool eff_quant_embed = (opts.format != SafetensorsQuantFormat::Fp8) &&
	                             (opts.quantize_embed || opts.embed_bits != 0u);
	const bool eff_quant_output = opts.quantize_output || (opts.output_bits != 0u);
	const uint32_t required_block =
		(opts.format == SafetensorsQuantFormat::MlxAffine)
			? opts.group_size
			: ((opts.format == SafetensorsQuantFormat::MlxMxfp4) ? 32u : 1u);

	std::vector<TensorGroup> groups;
	groups.reserve(sorted_raw.size());
	std::set<std::string> unquantized_stems;
	std::map<std::string, uint32_t> mlx_override_stems;

	SafetensorsQuantStats st{};
	st.input_weight_bytes = input_weight_bytes;

	for (const SafetensorsRawTensor *rt : sorted_raw) {
		if (opts.requantize && skip_companions.count(rt->raw_name) != 0u)
			continue;

		std::string stem;
		bool explicit_qp = false;
		const bool has_split = split_quant_primary_suffix(rt->raw_name, stem, explicit_qp);
		const bool is_quant_parent =
			has_split && (explicit_qp || quantized_stems.count(stem) != 0u ||
		                      !is_float_plane_dtype(rt->dtype));

		const bool vis_or_audio = is_vision_or_audio_raw_key(rt->raw_name, cfg.arch);
		std::string canon;
		int32_t expert_idx = -1;
		if (vis_or_audio) {
			if (is_quant_parent) {
				const std::string map_name =
					has_split ? (stem + ".weight") : rt->raw_name;
				if (cfg.arch == ArchKind::Whisper)
					(void)hf_map_whisper_tensor_name(map_name, canon);
				else
					(void)hf_map_vision_tensor_name(map_name, canon);
			}
		} else {
			const std::string map_name =
				(has_split && is_quant_parent) ? (stem + ".weight") : rt->raw_name;
			const std::string stripped = hf_strip_prefix(map_name);
			(void)hf_map_to_canonical(stripped, cfg, canon, &expert_idx);
		}

		const TensorView *deq_tv = nullptr;
		std::vector<uint64_t> logical_shape;
		if (is_quant_parent) {
			if (!opts.requantize || !base_store) {
				set_err(err, "input tensor '" + rt->raw_name +
				                     "' is quantized; pass --requantize");
				return -ENOTSUP;
			}
			deq_tv = canon.empty() ? nullptr : base_store->find_tensor(canon);
			if (expert_idx >= 0) {
				if (!deq_tv || deq_tv->ndims != 3u ||
				    static_cast<uint64_t>(expert_idx) >= deq_tv->dims[2]) {
					set_err(err, "--requantize cannot dequantize per-expert "
					             "quantized tensor '" +
					                     rt->raw_name + "'");
					return -ENOTSUP;
				}
				logical_shape = {deq_tv->dims[1], deq_tv->dims[0]};
			} else {
				if (!deq_tv || (deq_tv->ndims != 2u && deq_tv->ndims != 3u)) {
					set_err(err, "--requantize cannot dequantize unmapped or "
					             "unsupported quantized tensor '" +
					                     rt->raw_name + "'");
					return -ENOTSUP;
				}
				if (deq_tv->ndims == 2u) {
					logical_shape = {deq_tv->dims[1], deq_tv->dims[0]};
				} else {
					logical_shape = {deq_tv->dims[2], deq_tv->dims[1],
					                 deq_tv->dims[0]};
				}
			}
		} else {
			logical_shape = rt->shape;
		}

		if (!is_quant_parent && cfg.arch == ArchKind::Llama4 && cfg.n_experts > 0u &&
		    logical_shape.size() == 3u && logical_shape[0] == cfg.n_experts) {
			const uint64_t r1 = logical_shape[1];
			const uint64_t r2 = logical_shape[2];
			if ((str_ends_with(canon, ".ffn_gate_up_exps.weight") &&
			     cfg.d_model != 2u * static_cast<uint64_t>(cfg.d_ff_expert) &&
			     r1 == cfg.d_model &&
			     r2 == 2u * static_cast<uint64_t>(cfg.d_ff_expert)) ||
			    (str_ends_with(canon, ".ffn_down_exps.weight") &&
			     cfg.d_ff_expert != cfg.d_model && r1 == cfg.d_ff_expert &&
			     r2 == cfg.d_model)) {
				set_err(err, "Llama 4 transposed [E, in, out] HF BF16 expert "
				             "layout on '" +
				                     rt->raw_name +
				                     "' is not supported; use GGUF or "
				                     "MLX/standard [E, out, in] checkpoints");
				return -ENOTSUP;
			}
		}

		const uint32_t ndims = static_cast<uint32_t>(logical_shape.size());
		const uint64_t E = (ndims == 3u) ? logical_shape[0] : 1u;
		const uint64_t R =
			(ndims == 2u) ? logical_shape[0] : ((ndims == 3u) ? logical_shape[1] : 0u);
		const uint64_t K = (ndims >= 1u) ? logical_shape.back() : 0u;

		const bool is_candidate =
			!vis_or_audio && !canon.empty() &&
			(((ndims == 2u || ndims == 3u) &&
		          is_quantizable_canonical_projection(canon)) ||
		         (ndims == 2u && canon == "token_embd.weight" && eff_quant_embed) ||
		         (ndims == 2u && canon == "output.weight" && eff_quant_output));

		TensorGroup g;
		g.raw = rt;
		g.deq_tv = deq_tv;
		g.deq_expert_idx = expert_idx;
		g.float_out_dtype = fallback_float_dt;

		bool do_quantize = false;
		if (is_candidate) {
			const uint64_t exp_in = hf_expected_in_dim_for_canonical(canon, cfg);
			if (exp_in > 0u && K != exp_in) {
				set_err(err, "input dimension mismatch on '" + rt->raw_name +
				                     "' (expected K=" + std::to_string(exp_in) +
				                     ", got K=" + std::to_string(K) + ")");
				return -ENOTSUP;
			}
			const bool dims_fit_u32 =
				E > 0u && R > 0u && K > 0u &&
				E <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) &&
				R <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) &&
				K <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
			const bool k_aligned =
				dims_fit_u32 &&
				is_quantizable_canonical_tensor(canon, ndims, K, required_block,
			                                        eff_quant_embed, eff_quant_output);
			const bool src_ok = is_quant_parent || is_float_plane_dtype(rt->dtype);
			if (k_aligned && src_ok) {
				do_quantize = true;
			} else {
				st.skipped_unaligned_tensors++;
			}
		}

		if (do_quantize) {
			st.quantized_tensors++;
			g.E = static_cast<uint32_t>(E);
			g.R = static_cast<uint32_t>(R);
			g.K = static_cast<uint32_t>(K);
			const std::string out_stem = has_split ? stem : rt->raw_name;

			if (opts.format == SafetensorsQuantFormat::MlxAffine) {
				uint32_t eff_bits = opts.bits;
				if (canon == "token_embd.weight" && opts.embed_bits != 0u) {
					eff_bits = opts.embed_bits;
					mlx_override_stems[out_stem] = eff_bits;
				} else if (canon == "output.weight" && opts.output_bits != 0u) {
					eff_bits = opts.output_bits;
					mlx_override_stems[out_stem] = eff_bits;
				}
				const uint64_t w_cols = (K >> 5) * eff_bits;
				const uint64_t s_cols = K / opts.group_size;
				std::vector<uint64_t> w_sh, s_sh;
				if (ndims == 2u) {
					w_sh = {R, w_cols};
					s_sh = {R, s_cols};
				} else {
					w_sh = {E, R, w_cols};
					s_sh = {E, R, s_cols};
				}
				const uint64_t w_nb = E * R * w_cols * 4u;
				const uint64_t s_nb = E * R * s_cols * 2u;

				g.mode = GroupMode::QuantMlxAffine;
				g.bits = eff_bits;
				g.group_size = opts.group_size;
				g.entries = {
					{out_stem + ".weight", PlaneDtype::U32, {}, w_sh, w_nb},
					{out_stem + ".scales", PlaneDtype::F16, {}, s_sh, s_nb},
					{out_stem + ".biases", PlaneDtype::F16, {}, s_sh, s_nb},
				};
				g.group_bytes = w_nb + 2u * s_nb;
			} else if (opts.format == SafetensorsQuantFormat::MlxMxfp4) {
				const uint64_t w_cols = K / 8u;
				const uint64_t s_cols = K / 32u;
				std::vector<uint64_t> w_sh, s_sh;
				if (ndims == 2u) {
					w_sh = {R, w_cols};
					s_sh = {R, s_cols};
				} else {
					w_sh = {E, R, w_cols};
					s_sh = {E, R, s_cols};
				}
				const uint64_t w_nb = E * R * w_cols * 4u;
				const uint64_t s_nb = E * R * s_cols;

				g.mode = GroupMode::QuantMlxMxfp4;
				g.bits = 4u;
				g.group_size = 32u;
				g.entries = {
					{out_stem + ".weight", PlaneDtype::U32, {}, w_sh, w_nb},
					{out_stem + ".scales", PlaneDtype::U8, {}, s_sh, s_nb},
				};
				g.group_bytes = w_nb + s_nb;
			} else if (opts.fp8_mode == Fp8ScaleMode::Block2D) {
				const uint32_t bs = opts.fp8_block_size;
				const uint64_t sr = ceil_div_u64(R, bs);
				const uint64_t sk = ceil_div_u64(K, bs);
				std::vector<uint64_t> w_sh, s_sh;
				if (ndims == 2u) {
					w_sh = {R, K};
					s_sh = {sr, sk};
				} else {
					w_sh = {E, R, K};
					s_sh = {E, sr, sk};
				}
				const uint64_t w_nb = E * R * K;
				const uint64_t s_nb = E * sr * sk * 4u;

				g.mode = GroupMode::QuantFp8Block2D;
				g.fp8_block_size = bs;
				g.entries = {
					{out_stem + ".weight", PlaneDtype::F8E4M3, {}, w_sh, w_nb},
					{out_stem + ".weight_scale_inv",
				         PlaneDtype::F32,
				         {},
				         s_sh,
				         s_nb},
				};
				g.group_bytes = w_nb + s_nb;
			} else {
				std::vector<uint64_t> w_sh, s_sh;
				if (ndims == 2u) {
					w_sh = {R, K};
					s_sh = {R, 1u};
				} else {
					w_sh = {E, R, K};
					s_sh = {E, R, 1u};
				}
				const uint64_t w_nb = E * R * K;
				const uint64_t s_nb = E * R * 4u;

				g.mode = GroupMode::QuantFp8Row;
				g.entries = {
					{out_stem + ".weight", PlaneDtype::F8E4M3, {}, w_sh, w_nb},
					{out_stem + ".weight_scale_inv",
				         PlaneDtype::F32,
				         {},
				         s_sh,
				         s_nb},
				};
				g.group_bytes = w_nb + s_nb;
			}
		} else {
			st.passthrough_tensors++;
			if (has_split && ndims >= 2u)
				unquantized_stems.insert(stem);

			const bool is_zero_norm_recenter =
				!vis_or_audio && !is_quant_parent && ndims == 1u &&
				is_float_plane_dtype(rt->dtype) && !canon.empty() &&
				hf_is_zero_centered_norm(cfg.arch, canon) &&
				cfg.arch != ArchKind::Gemma && cfg.arch != ArchKind::Gemma3 &&
				(opts.requantize || opts.format != SafetensorsQuantFormat::Fp8);

			if (is_quant_parent) {
				const uint64_t elem_b = static_cast<uint64_t>(
					plane_dtype_elem_bytes(fallback_float_dt));
				const uint64_t out_nb = E * R * K * elem_b;
				g.mode = GroupMode::DequantToFloat;
				g.E = static_cast<uint32_t>(E);
				g.R = static_cast<uint32_t>(R);
				g.K = static_cast<uint32_t>(K);
				g.entries = {
					{stem + ".weight",
				         fallback_float_dt,
				         {},
				         logical_shape,
				         out_nb},
				};
				g.group_bytes = out_nb;
			} else if (is_zero_norm_recenter) {
				if (K == 0u || K > static_cast<uint64_t>(
							   std::numeric_limits<uint32_t>::max())) {
					set_err(err, "invalid zero-centered norm shape on '" +
					                     rt->raw_name + "'");
					return -EINVAL;
				}
				if (opts.requantize) {
					const TensorView *norm_tv =
						base_store ? base_store->find_tensor(canon)
							   : nullptr;
					if (!norm_tv) {
						set_err(err, "--requantize missing zero-centered "
						             "norm tensor '" +
						                     canon + "'");
						return -ENOENT;
					}
					g.deq_tv = norm_tv;
				}
				g.mode = GroupMode::TransformZeroCenteredNorm;
				g.E = 1u;
				g.R = 1u;
				g.K = static_cast<uint32_t>(K);
				g.float_out_dtype = rt->dtype;
				g.entries = {
					{rt->raw_name, rt->dtype, {}, rt->shape, rt->nbytes},
				};
				g.group_bytes = rt->nbytes;
			} else {
				std::string dt_str;
				if (rt->dtype == PlaneDtype::Unknown) {
					auto it = raw_dtype_strings.find(rt->raw_name);
					if (it == raw_dtype_strings.end() || it->second.empty()) {
						set_err(err, "failed to resolve verbatim "
						             "safetensors dtype for '" +
						                     rt->raw_name + "'");
						return -EINVAL;
					}
					dt_str = it->second;
				}
				g.mode = GroupMode::PassthroughRaw;
				g.entries = {
					{rt->raw_name, rt->dtype, std::move(dt_str), rt->shape,
				         rt->nbytes},
				};
				g.group_bytes = rt->nbytes;
			}
		}

		groups.push_back(std::move(g));
	}

	st.total_tensors = groups.size();

	/* 4. Partition TensorGroups into shards <= max_shard_bytes (companion planes stay together). */
	const uint64_t max_shard_bytes =
		std::max<uint64_t>(1u, static_cast<uint64_t>(opts.max_shard_gb * 1e9));
	std::vector<std::vector<size_t>> shards;
	uint64_t cur_shard_bytes = 0u;
	for (size_t i = 0u; i < groups.size(); i++) {
		if (shards.empty() || (cur_shard_bytes > 0u &&
		                       cur_shard_bytes + groups[i].group_bytes > max_shard_bytes)) {
			shards.emplace_back();
			cur_shard_bytes = 0u;
		}
		shards.back().push_back(i);
		cur_shard_bytes += groups[i].group_bytes;
	}
	if (shards.empty()) {
		set_err(err, "input checkpoint contains no tensors");
		return -EINVAL;
	}
	st.shards_written = shards.size();

	/* 5. Create output directory and clean stale shard/quant artifacts on --overwrite. */
	fs::create_directories(out_dir, ec);
	if (ec) {
		set_err(err, "failed to create output directory '" + opts.output_dir +
		                     "': " + ec.message());
		return -EIO;
	}
	if (opts.overwrite) {
		std::vector<std::string> stale_st_subdirs;
		(void)collect_sentence_transformer_subdirs(out_dir, stale_st_subdirs, false,
		                                           nullptr);
		for (const std::string &sd : st_subdirs) {
			if (std::find(stale_st_subdirs.begin(), stale_st_subdirs.end(), sd) ==
			    stale_st_subdirs.end())
				stale_st_subdirs.push_back(sd);
		}
		for (const std::string &sd : stale_st_subdirs) {
			std::error_code del_ec;
			fs::remove_all(out_dir / sd, del_ec);
			if (del_ec) {
				set_err(err, "failed to remove stale module directory '" +
				                     (out_dir / sd).string() +
				                     "': " + del_ec.message());
				return -EIO;
			}
		}

		std::error_code rm_ec;
		for (const auto &entry : fs::directory_iterator(out_dir, rm_ec)) {
			if (rm_ec)
				break;
			if (!entry.is_regular_file(rm_ec))
				continue;
			const std::string fname = entry.path().filename().string();
			const bool stale = fname == "model.safetensors" ||
			                   fname == "model.safetensors.index.json" ||
			                   fname == "quantization_config.json" ||
			                   fname == "quantize_config.json" ||
			                   fname == "config.json" ||
			                   (str_starts_with(fname, "model-") &&
			                    str_ends_with(fname, ".safetensors")) ||
			                   is_copy_asset_filename(fname);
			if (stale) {
				std::error_code del_ec;
				fs::remove(entry.path(), del_ec);
				if (del_ec) {
					set_err(err, "failed to remove stale file '" +
					                     entry.path().string() +
					                     "': " + del_ec.message());
					return -EIO;
				}
			}
		}
	}

	/* 6. Stream shards one TensorGroup at a time. */
	JsonValue weight_map = JsonValue::make_object();
	uint64_t total_tensor_bytes = 0u;
	StackedExpertCache stacked_expert_cache;

	for (size_t si = 0u; si < shards.size(); si++) {
		const std::string shard_name = format_shard_name(si + 1u, shards.size());
		const fs::path shard_path = out_dir / shard_name;

		JsonValue hdr = JsonValue::make_object();
		uint64_t off = 0u;
		for (size_t gi : shards[si]) {
			for (const OutputEntry &e : groups[gi].entries) {
				JsonValue entry = JsonValue::make_object();
				entry["dtype"] =
					!e.dtype_str.empty()
						? e.dtype_str
						: std::string(plane_dtype_st_name(e.dtype));
				JsonValue sh = JsonValue::make_array();
				for (uint64_t d : e.shape)
					sh.push_back(JsonValue(static_cast<int64_t>(d)));
				entry["shape"] = std::move(sh);
				JsonValue offs = JsonValue::make_array();
				offs.push_back(JsonValue(static_cast<int64_t>(off)));
				offs.push_back(JsonValue(static_cast<int64_t>(off + e.nbytes)));
				entry["data_offsets"] = std::move(offs);
				hdr[e.name] = std::move(entry);
				weight_map[e.name] = shard_name;
				off += e.nbytes;
				total_tensor_bytes += e.nbytes;
			}
		}
		std::string hdr_str = json_stringify(hdr);
		while ((hdr_str.size() % 8u) != 0u)
			hdr_str.push_back(' ');
		const uint64_t hdr_len = hdr_str.size();

		std::ofstream ofs(shard_path, std::ios::binary | std::ios::trunc);
		if (!ofs.is_open()) {
			set_err(err,
			        "failed to open output shard for writing: " + shard_path.string());
			return -EIO;
		}
		if (!write_all(ofs, &hdr_len, 8u) ||
		    !write_all(ofs, hdr_str.data(), hdr_str.size())) {
			set_err(err, "I/O error writing shard header: " + shard_path.string());
			return -EIO;
		}
		st.output_bytes += 8u + hdr_len;

		for (size_t gi : shards[si]) {
			const TensorGroup &g = groups[gi];

			if (g.mode == GroupMode::PassthroughRaw) {
				if (!write_all(ofs, g.raw->data, g.raw->nbytes)) {
					set_err(err, "I/O error writing passthrough tensor: " +
					                     g.entries[0].name);
					return -EIO;
				}
				st.output_bytes += g.raw->nbytes;
				continue;
			}

			if (g.mode == GroupMode::TransformZeroCenteredNorm) {
				std::vector<float> row_f32(g.K);
				if (g.deq_tv != nullptr) {
					std::vector<uint8_t> norm_scratch;
					const uint8_t *mat_ptr = nullptr;
					size_t mat_nbytes = 0u;
					rc = base_store->materialize_tensor(*g.deq_tv, norm_scratch,
					                                    &mat_ptr, &mat_nbytes,
					                                    err);
					if (rc != 0)
						return rc;
					const PlaneDtype mat_dt =
						ggml_to_float_plane_dtype(g.deq_tv->type);
					const size_t elem_b = plane_dtype_elem_bytes(mat_dt);
					if (mat_dt == PlaneDtype::Unknown || elem_b == 0u ||
					    mat_nbytes != static_cast<size_t>(g.K) * elem_b) {
						set_err(err,
						        "unexpected materialized zero-centered "
						        "norm tensor layout: " +
						                g.entries[0].name);
						return -EINVAL;
					}
					quant_decode_float_row(mat_ptr, mat_dt, g.K,
					                       row_f32.data());
					if (opts.format == SafetensorsQuantFormat::Fp8) {
						for (uint32_t i = 0u; i < g.K; i++)
							row_f32[i] -= 1.0f;
					}
				} else {
					quant_decode_float_row(g.raw->data, g.raw->dtype, g.K,
					                       row_f32.data());
					for (uint32_t i = 0u; i < g.K; i++)
						row_f32[i] += 1.0f;
				}
				std::vector<uint8_t> out_buf(
					static_cast<size_t>(g.entries[0].nbytes));
				quant_encode_float_row(row_f32.data(), g.K, g.float_out_dtype,
				                       out_buf.data());
				if (!write_all(ofs, out_buf.data(), out_buf.size())) {
					set_err(err, "I/O error writing transformed norm tensor: " +
					                     g.entries[0].name);
					return -EIO;
				}
				st.output_bytes += out_buf.size();
				continue;
			}

			/* Optional dequantize source setup when --requantize is active. */
			std::vector<std::vector<uint8_t>> local_psc;
			WeightBundle local_wb{};
			const QuantCpuOps *src_qops = nullptr;
			std::vector<WeightBundle> local_expert_wbs;
			const WeightBundle *mat_wb = nullptr;
			const std::vector<WeightBundle> *mat_exps = nullptr;
			if (g.deq_tv != nullptr) {
				if (g.deq_tv->ndims == 3u && g.deq_expert_idx >= 0) {
					const StackedExpertCacheEntry *ce = nullptr;
					rc = stacked_expert_cache.get_or_load(
						*base_store, *g.deq_tv, g.entries[0].name, ce, err);
					if (rc != 0)
						return rc;
					src_qops = ce->qops;
					mat_exps = &ce->expert_wbs;
				} else {
					rc = extract_dequantized_expert_slices(
						*base_store, g, local_psc, local_wb, src_qops,
						local_expert_wbs, err);
					if (rc != 0)
						return rc;
					mat_wb = &local_wb;
					mat_exps = &local_expert_wbs;
				}
			}

			const uint64_t total_rows = static_cast<uint64_t>(g.E) * g.R;
			const size_t src_row_bytes =
				(g.deq_tv == nullptr) ? static_cast<size_t>(g.K) *
								plane_dtype_elem_bytes(g.raw->dtype)
						      : 0u;

			auto decode_row = [&](uint64_t er_idx, float *dst_f32) {
				const uint32_t e = static_cast<uint32_t>(er_idx / g.R);
				const uint32_t r = static_cast<uint32_t>(er_idx % g.R);
				if (g.deq_tv != nullptr) {
					const WeightBundle &wb_use =
						(g.deq_tv->ndims == 3u)
							? (*mat_exps)
								  [(g.deq_expert_idx >= 0)
					                                   ? static_cast<uint32_t>(
										     g.deq_expert_idx)
					                                   : e]
							: *mat_wb;
					src_qops->dequant_row(wb_use, r, g.K, dst_f32);
				} else {
					quant_decode_float_row(g.raw->data + er_idx * src_row_bytes,
					                       g.raw->dtype, g.K, dst_f32);
				}
			};

			if (g.mode == GroupMode::DequantToFloat) {
				const size_t dst_rb = static_cast<size_t>(g.K) *
				                      plane_dtype_elem_bytes(g.float_out_dtype);
				std::vector<uint8_t> out_buf(
					static_cast<size_t>(g.entries[0].nbytes));
				quant_parallel_for(total_rows, opts.threads,
				                   [&](uint64_t begin, uint64_t end) {
							   std::vector<float> row_f32(g.K);
							   for (uint64_t i = begin; i < end; i++) {
								   decode_row(i, row_f32.data());
								   quant_encode_float_row(
									   row_f32.data(), g.K,
									   g.float_out_dtype,
									   out_buf.data() +
										   i * dst_rb);
							   }
						   });
				if (!write_all(ofs, out_buf.data(), out_buf.size())) {
					set_err(err, "I/O error writing dequantized tensor: " +
					                     g.entries[0].name);
					return -EIO;
				}
				st.output_bytes += out_buf.size();
			} else if (g.mode == GroupMode::QuantMlxAffine) {
				const size_t w_rb = static_cast<size_t>(g.K >> 5) * g.bits * 4u;
				const size_t s_rb = static_cast<size_t>(g.K / g.group_size) * 2u;
				std::vector<uint8_t> w_buf(
					static_cast<size_t>(g.entries[0].nbytes));
				std::vector<uint8_t> s_buf(
					static_cast<size_t>(g.entries[1].nbytes));
				std::vector<uint8_t> b_buf(
					static_cast<size_t>(g.entries[2].nbytes));

				quant_parallel_for(total_rows, opts.threads,
				                   [&](uint64_t begin, uint64_t end) {
							   std::vector<float> row_f32(g.K);
							   for (uint64_t i = begin; i < end; i++) {
								   decode_row(i, row_f32.data());
								   quant_encode_row_mlx_affine(
									   row_f32.data(), g.K,
									   g.bits, g.group_size,
									   w_buf.data() + i * w_rb,
									   s_buf.data() + i * s_rb,
									   b_buf.data() + i * s_rb);
							   }
						   });
				if (!write_all(ofs, w_buf.data(), w_buf.size()) ||
				    !write_all(ofs, s_buf.data(), s_buf.size()) ||
				    !write_all(ofs, b_buf.data(), b_buf.size())) {
					set_err(err, "I/O error writing MLX affine tensor: " +
					                     g.entries[0].name);
					return -EIO;
				}
				st.output_bytes += g.group_bytes;
			} else if (g.mode == GroupMode::QuantMlxMxfp4) {
				const size_t w_rb = static_cast<size_t>(g.K / 2u);
				const size_t s_rb = static_cast<size_t>(g.K / 32u);
				std::vector<uint8_t> w_buf(
					static_cast<size_t>(g.entries[0].nbytes));
				std::vector<uint8_t> s_buf(
					static_cast<size_t>(g.entries[1].nbytes));

				quant_parallel_for(total_rows, opts.threads,
				                   [&](uint64_t begin, uint64_t end) {
							   std::vector<float> row_f32(g.K);
							   for (uint64_t i = begin; i < end; i++) {
								   decode_row(i, row_f32.data());
								   quant_encode_row_mxfp4_packed(
									   row_f32.data(), g.K,
									   w_buf.data() + i * w_rb,
									   s_buf.data() + i * s_rb);
							   }
						   });
				if (!write_all(ofs, w_buf.data(), w_buf.size()) ||
				    !write_all(ofs, s_buf.data(), s_buf.size())) {
					set_err(err, "I/O error writing MXFP4 tensor: " +
					                     g.entries[0].name);
					return -EIO;
				}
				st.output_bytes += g.group_bytes;
			} else if (g.mode == GroupMode::QuantFp8Block2D) {
				const uint32_t bs = g.fp8_block_size;
				const uint64_t sr = ceil_div_u64(g.R, bs);
				const uint64_t sk = ceil_div_u64(g.K, bs);
				const size_t w_exp = static_cast<size_t>(g.R) * g.K;
				const size_t s_exp = static_cast<size_t>(sr * sk);
				std::vector<uint8_t> w_buf(
					static_cast<size_t>(g.entries[0].nbytes));
				std::vector<float> s_buf(static_cast<size_t>(g.E) * s_exp);
				std::vector<float> slice_f32(w_exp);

				for (uint32_t e = 0u; e < g.E; e++) {
					const uint64_t e_row_base = static_cast<uint64_t>(e) * g.R;
					quant_parallel_for(
						g.R, opts.threads,
						[&](uint64_t begin, uint64_t end) {
							for (uint64_t r = begin; r < end; r++) {
								decode_row(e_row_base + r,
							                   slice_f32.data() +
							                           r * g.K);
							}
						});
					quant_encode_matrix_fp8_block2d(
						slice_f32.data(), g.R, g.K, bs, bs, opts.threads,
						w_buf.data() + static_cast<size_t>(e) * w_exp,
						s_buf.data() + static_cast<size_t>(e) * s_exp);
				}
				if (!write_all(ofs, w_buf.data(), w_buf.size()) ||
				    !write_all(ofs, s_buf.data(), s_buf.size() * sizeof(float))) {
					set_err(err, "I/O error writing FP8 block2d tensor: " +
					                     g.entries[0].name);
					return -EIO;
				}
				st.output_bytes += g.group_bytes;
			} else {
				/* GroupMode::QuantFp8Row */
				std::vector<uint8_t> w_buf(
					static_cast<size_t>(g.entries[0].nbytes));
				std::vector<float> s_buf(static_cast<size_t>(total_rows));

				quant_parallel_for(total_rows, opts.threads,
				                   [&](uint64_t begin, uint64_t end) {
							   std::vector<float> row_f32(g.K);
							   for (uint64_t i = begin; i < end; i++) {
								   decode_row(i, row_f32.data());
								   quant_encode_row_fp8(
									   row_f32.data(), g.K,
									   w_buf.data() + i * g.K,
									   &s_buf[i]);
							   }
						   });
				if (!write_all(ofs, w_buf.data(), w_buf.size()) ||
				    !write_all(ofs, s_buf.data(), s_buf.size() * sizeof(float))) {
					set_err(err, "I/O error writing FP8 row tensor: " +
					                     g.entries[0].name);
					return -EIO;
				}
				st.output_bytes += g.group_bytes;
			}
		}

		ofs.flush();
		if (!ofs.good()) {
			set_err(err, "I/O error flushing output shard: " + shard_path.string());
			return -EIO;
		}
	}

	/* 7. Write model.safetensors.index.json when multi-shard. */
	if (shards.size() > 1u) {
		JsonValue idx = JsonValue::make_object();
		JsonValue meta = JsonValue::make_object();
		meta["total_size"] = static_cast<int64_t>(total_tensor_bytes);
		idx["metadata"] = std::move(meta);
		idx["weight_map"] = std::move(weight_map);
		const std::string idx_str = json_stringify(idx) + "\n";
		std::ofstream iofs(out_dir / "model.safetensors.index.json",
		                   std::ios::binary | std::ios::trunc);
		if (!iofs.is_open() || !write_all(iofs, idx_str.data(), idx_str.size())) {
			set_err(err, "failed to write model.safetensors.index.json");
			return -EIO;
		}
	}

	/* 8. Emit updated config.json. */
	{
		JsonValue out_cfg = archive.config_json();
		if (out_cfg.is_object()) {
			strip_quant_config_keys(out_cfg);
			JsonValue q_obj = JsonValue::make_object();
			const char *q_key = nullptr;

			if (opts.format == SafetensorsQuantFormat::MlxAffine) {
				q_key = "quantization";
				q_obj["group_size"] = static_cast<int64_t>(opts.group_size);
				q_obj["bits"] = static_cast<int64_t>(opts.bits);
				for (const std::string &stem : unquantized_stems)
					q_obj[stem] = false;
				for (const auto &kv : mlx_override_stems) {
					JsonValue ov = JsonValue::make_object();
					ov["group_size"] = static_cast<int64_t>(opts.group_size);
					ov["bits"] = static_cast<int64_t>(kv.second);
					q_obj[kv.first] = std::move(ov);
				}
			} else if (opts.format == SafetensorsQuantFormat::MlxMxfp4) {
				q_key = "quantization";
				q_obj["mode"] = "mxfp4";
				q_obj["group_size"] = 32;
				q_obj["bits"] = 4;
				for (const std::string &stem : unquantized_stems)
					q_obj[stem] = false;
			} else {
				q_key = "quantization_config";
				q_obj["quant_method"] = "fp8";
				q_obj["fmt"] = "e4m3";
				q_obj["activation_scheme"] = "dynamic";
				if (opts.fp8_mode == Fp8ScaleMode::Block2D) {
					JsonValue wbs = JsonValue::make_array();
					wbs.push_back(JsonValue(
						static_cast<int64_t>(opts.fp8_block_size)));
					wbs.push_back(JsonValue(
						static_cast<int64_t>(opts.fp8_block_size)));
					q_obj["weight_block_size"] = std::move(wbs);
				}
				JsonValue ntc = JsonValue::make_array();
				for (const std::string &stem : unquantized_stems)
					ntc.push_back(stem);
				q_obj["modules_to_not_convert"] = std::move(ntc);
			}

			out_cfg[q_key] = q_obj;
			auto &cfg_obj = out_cfg.as_object();
			if (auto tc_it = cfg_obj.find("text_config");
			    tc_it != cfg_obj.end() && tc_it->second.is_object())
				tc_it->second[q_key] = std::move(q_obj);
		}
		const std::string cfg_str = json_stringify_allow_nonfinite(out_cfg) + "\n";
		std::ofstream cofs(out_dir / "config.json", std::ios::binary | std::ios::trunc);
		if (!cofs.is_open() || !write_all(cofs, cfg_str.data(), cfg_str.size())) {
			set_err(err, "failed to write config.json");
			return -EIO;
		}
	}

	/* 9. Copy tokenizer, generation, chat template, preprocessor, and SentenceTransformers assets. */
	const fs::path src_dir(archive.dir_path());
	for (const char *asset : kCopyAssets) {
		const fs::path sp = src_dir / asset;
		ec.clear();
		const bool exists = fs::exists(sp, ec);
		if (ec) {
			set_err(err, "failed to inspect source asset '" + sp.string() +
			                     "': " + ec.message());
			return -EIO;
		}
		if (!exists)
			continue;
		ec.clear();
		const bool is_reg = fs::is_regular_file(sp, ec);
		if (ec) {
			set_err(err, "failed to stat source asset '" + sp.string() +
			                     "': " + ec.message());
			return -EIO;
		}
		if (!is_reg)
			continue;

		const fs::path dp = out_dir / asset;
		if (opts.overwrite) {
			std::error_code rm_ec;
			if (fs::exists(dp, rm_ec) && !rm_ec) {
				fs::remove(dp, rm_ec);
				if (rm_ec) {
					set_err(err, "failed to unlink existing asset '" +
					                     dp.string() + "': " + rm_ec.message());
					return -EIO;
				}
			}
		}
		ec.clear();
		fs::copy_file(sp, dp, fs::copy_options::overwrite_existing, ec);
		if (ec) {
			set_err(err, "failed to copy asset '" + sp.string() + "' to '" +
			                     dp.string() + "': " + ec.message());
			return -EIO;
		}
	}

	for (const std::string &sub : st_subdirs) {
		const fs::path sp = src_dir / sub;
		ec.clear();
		const bool exists = fs::exists(sp, ec);
		if (ec) {
			set_err(err, "failed to inspect SentenceTransformers module '" +
			                     sp.string() + "': " + ec.message());
			return -EIO;
		}
		if (!exists)
			continue;
		ec.clear();
		const bool is_dir = fs::is_directory(sp, ec);
		if (ec) {
			set_err(err, "failed to stat SentenceTransformers module '" + sp.string() +
			                     "': " + ec.message());
			return -EIO;
		}
		if (!is_dir)
			continue;

		const fs::path dp = out_dir / sub;
		if (opts.overwrite) {
			std::error_code rm_ec;
			fs::remove_all(dp, rm_ec);
			if (rm_ec) {
				set_err(err, "failed to clean SentenceTransformers module '" +
				                     dp.string() + "': " + rm_ec.message());
				return -EIO;
			}
		}
		if (!dp.parent_path().empty()) {
			ec.clear();
			fs::create_directories(dp.parent_path(), ec);
			if (ec) {
				set_err(err, "failed to create parent directory for '" +
				                     dp.string() + "': " + ec.message());
				return -EIO;
			}
		}
		ec.clear();
		fs::copy(sp, dp, fs::copy_options::recursive | fs::copy_options::overwrite_existing,
		         ec);
		if (ec) {
			set_err(err, "failed to copy SentenceTransformers module '" + sp.string() +
			                     "' to '" + dp.string() + "': " + ec.message());
			return -EIO;
		}
	}

	const auto t_end = std::chrono::steady_clock::now();
	st.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
	if (stats)
		*stats = st;
	return 0;
}

} /* namespace cinder::cli */
