/*
 * Cinder CLI: src/cli/cinder_merge.cpp
 *
 * Zero-Python streaming offline LoRA merge (`cinder merge`):
 *   cinder merge <BASE_MODEL> --lora <ADAPTER>[:<SCALE>] ... -o <OUT_DIR>
 *                [--dtype auto|bf16|f16|f32] [--max-shard-gb 4.5] [--dequantize] [--overwrite]
 */

#include "cli/cinder_merge.h"
#include "cli/cinder_models.h"
#include "quant/ggml_dequant.h"
#include "formats/hf_config.h"
#include "base/json.h"
#include "formats/model_store.h"
#include "quant/quant_format.h"
#include "formats/safetensors_hf.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace cinder::cli
{
namespace
{

constexpr float kFp16MaxFinite = 65504.0f;

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

uint16_t f32_to_bf16_rne(float v)
{
	uint32_t u = 0u;
	std::memcpy(&u, &v, sizeof(u));
	if ((u & 0x7F800000u) == 0x7F800000u)
		return static_cast<uint16_t>((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
	const uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
	return static_cast<uint16_t>((u + round_bias) >> 16);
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

bool is_float_plane_dtype(PlaneDtype dt)
{
	return dt == PlaneDtype::F32 || dt == PlaneDtype::F16 || dt == PlaneDtype::BF16;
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

/*
 * Identify safetensors quantization companion tensors across all supported formats
 * (MLX, FP8, AWQ, GPTQ, Compressed-Tensors, FP4, EXL3) while explicitly keeping
 * regular `.bias` parameters untouched.
 */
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

void strip_quant_config_keys(JsonValue &cfg_obj)
{
	if (!cfg_obj.is_object())
		return;
	auto &obj = cfg_obj.as_object();
	obj.erase("quantization");
	obj.erase("quantization_config");
	if (auto it = obj.find("text_config"); it != obj.end() && it->second.is_object())
		strip_quant_config_keys(it->second);
	if (auto it = obj.find("vision_config"); it != obj.end() && it->second.is_object())
		strip_quant_config_keys(it->second);
}

PlaneDtype resolve_out_dtype(MergeDtype req, PlaneDtype src_dt)
{
	if (req == MergeDtype::Bf16)
		return PlaneDtype::BF16;
	if (req == MergeDtype::F16)
		return PlaneDtype::F16;
	if (req == MergeDtype::F32)
		return PlaneDtype::F32;
	return is_float_plane_dtype(src_dt) ? src_dt : PlaneDtype::BF16;
}

void decode_float_row(const uint8_t *src, PlaneDtype dt, uint32_t K, float *dst)
{
	if (dt == PlaneDtype::F32) {
		std::memcpy(dst, src, static_cast<size_t>(K) * 4u);
	} else if (dt == PlaneDtype::F16) {
		for (uint32_t k = 0u; k < K; k++)
			dst[k] = f16_to_f32(read_u16_le(src + static_cast<size_t>(k) * 2u));
	} else {
		for (uint32_t k = 0u; k < K; k++)
			dst[k] = bf16_to_f32(read_u16_le(src + static_cast<size_t>(k) * 2u));
	}
}

void encode_float_row(const float *src, uint32_t K, PlaneDtype dt, uint8_t *dst)
{
	if (dt == PlaneDtype::F32) {
		std::memcpy(dst, src, static_cast<size_t>(K) * 4u);
	} else if (dt == PlaneDtype::F16) {
		for (uint32_t k = 0u; k < K; k++) {
			const float v = std::isfinite(src[k]) ? std::clamp(src[k], -kFp16MaxFinite,
			                                                   kFp16MaxFinite)
			                                      : 0.0f;
			write_u16_le(dst + static_cast<size_t>(k) * 2u, f32_to_f16(v));
		}
	} else {
		for (uint32_t k = 0u; k < K; k++) {
			const float v = std::isfinite(src[k]) ? src[k] : 0.0f;
			write_u16_le(dst + static_cast<size_t>(k) * 2u, f32_to_bf16_rne(v));
		}
	}
}

struct MergeDeltaRef {
	const LoraTensor *tensor = nullptr;
	uint32_t out_offset = 0u;
	uint32_t out_dim = 0u;
	float eff_scale = 1.0f;
};

struct OutputTensorPlan {
	std::string out_name;
	std::string canon_name;
	std::vector<uint64_t> shape;
	PlaneDtype src_dtype = PlaneDtype::Unknown;
	PlaneDtype out_dtype = PlaneDtype::Unknown;
	uint64_t out_nbytes = 0u;
	const SafetensorsRawTensor *raw = nullptr; /* non-null for raw safetensors source */
	const TensorView *deq_tv = nullptr;        /* non-null when dequantized from ModelStore */
	int32_t deq_expert_idx = -1;               /* >= 0 when per-expert 2D slice of 3D deq_tv */
	const TensorView *zero_center_norm_tv =
		nullptr; /* non-null to re-center 1D zero-centered RMSNorm weights on --dequantize */
	std::vector<MergeDeltaRef> deltas;
};

void compute_merged_matrix_bytes(const float *base_f32, uint32_t R, uint32_t K,
                                 const std::vector<MergeDeltaRef> &deltas, PlaneDtype out_dtype,
                                 std::vector<uint8_t> &out_bytes)
{
	const size_t row_bytes = static_cast<size_t>(K) * plane_dtype_elem_bytes(out_dtype);
	out_bytes.resize(static_cast<size_t>(R) * row_bytes);

	/* Pre-convert adapter A/B matrices to FP32 once per tensor for tight inner loops. */
	struct PreparedDelta {
		uint32_t out_offset = 0u;
		uint32_t out_dim = 0u;
		uint32_t rank = 0u;
		float eff_scale = 1.0f;
		std::vector<float> a_f32;
		std::vector<float> b_f32;
	};
	std::vector<PreparedDelta> pds;
	pds.reserve(deltas.size());
	for (const MergeDeltaRef &d : deltas) {
		PreparedDelta pd;
		pd.out_offset = d.out_offset;
		pd.out_dim = d.out_dim;
		pd.rank = d.tensor->rank;
		pd.eff_scale = d.eff_scale;
		pd.a_f32.resize(d.tensor->a_f16.size());
		for (size_t i = 0u; i < d.tensor->a_f16.size(); i++)
			pd.a_f32[i] = f16_to_f32(d.tensor->a_f16[i]);
		pd.b_f32.resize(d.tensor->b_f16.size());
		for (size_t i = 0u; i < d.tensor->b_f16.size(); i++)
			pd.b_f32[i] = f16_to_f32(d.tensor->b_f16[i]);
		pds.push_back(std::move(pd));
	}

	auto run_rows = [&](uint32_t r0, uint32_t r1) {
		std::vector<float> row(K);
		for (uint32_t r = r0; r < r1; r++) {
			std::memcpy(row.data(), base_f32 + static_cast<size_t>(r) * K,
			            static_cast<size_t>(K) * sizeof(float));
			for (const PreparedDelta &pd : pds) {
				if (r < pd.out_offset || r >= pd.out_offset + pd.out_dim)
					continue;
				const uint32_t lr = r - pd.out_offset;
				const float *brow =
					pd.b_f32.data() + static_cast<size_t>(lr) * pd.rank;
				for (uint32_t q = 0u; q < pd.rank; q++) {
					const float coeff = pd.eff_scale * brow[q];
					if (coeff == 0.0f)
						continue;
					const float *arow =
						pd.a_f32.data() + static_cast<size_t>(q) * K;
					for (uint32_t k = 0u; k < K; k++)
						row[k] += coeff * arow[k];
				}
			}
			encode_float_row(row.data(), K, out_dtype,
			                 out_bytes.data() + static_cast<size_t>(r) * row_bytes);
		}
	};

	const uint64_t work = static_cast<uint64_t>(R) * static_cast<uint64_t>(K);
	unsigned n_threads = 1u;
	if (work >= 262144ull && R >= 8u) {
		const unsigned hw = std::thread::hardware_concurrency();
		n_threads = std::min<unsigned>(std::max<unsigned>(1u, hw), 8u);
		n_threads = std::min<unsigned>(n_threads, R);
	}
	if (n_threads <= 1u) {
		run_rows(0u, R);
	} else {
		std::vector<std::thread> workers;
		workers.reserve(n_threads - 1u);
		const uint32_t chunk = (R + n_threads - 1u) / n_threads;
		for (unsigned t = 1u; t < n_threads; t++) {
			const uint32_t r0 = t * chunk;
			const uint32_t r1 = std::min<uint32_t>(R, r0 + chunk);
			if (r0 < r1)
				workers.emplace_back(run_rows, r0, r1);
		}
		run_rows(0u, std::min<uint32_t>(R, chunk));
		for (std::thread &th : workers)
			th.join();
	}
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

void print_merge_usage()
{
	std::printf("Usage: cinder merge <BASE_MODEL> --lora <ADAPTER>[:<SCALE>] ... -o <OUT_DIR> "
	            "[options]\n"
	            "\n"
	            "Merge one or more LoRA adapters (HF PEFT, MLX-LM, or GGUF LoRA) into a\n"
	            "Hugging Face safetensors checkpoint without Python.\n"
	            "\n"
	            "Options:\n"
	            "  --lora <spec>          Repeatable adapter path with optional :scale (e.g. "
	            "./lora:0.8)\n"
	            "  -o, --output <dir>     Output directory for merged safetensors checkpoint "
	            "(required)\n"
	            "  --dtype <type>         Output float dtype: auto | bf16 | f16 | f32 "
	            "(default: auto)\n"
	            "  --max-shard-gb <GB>    Max safetensors shard size in GB (default: 4.5)\n"
	            "  --dequantize           Dequantize quantized safetensors base weights before "
	            "merging\n"
	            "  --overwrite            Allow writing into an existing non-empty output "
	            "directory\n"
	            "  --dir <path>           Override local model cache directory\n"
	            "  -h, --help             Show this help\n");
}

} /* namespace */

int merge_lora_to_safetensors(const MergeOptions &opts, MergeStats *stats, std::string *err)
{
	if (opts.base_model_path.empty()) {
		set_err(err, "base model path is required");
		return -EINVAL;
	}
	if (opts.output_dir.empty()) {
		set_err(err, "output directory (-o / --output) is required");
		return -EINVAL;
	}
	if (opts.loras.empty()) {
		set_err(err, "at least one --lora adapter is required");
		return -EINVAL;
	}
	if (!std::isfinite(opts.max_shard_gb) || opts.max_shard_gb < 0.0001 ||
	    opts.max_shard_gb > 1024.0) {
		set_err(err, "--max-shard-gb must be finite in [0.0001, 1024]");
		return -EINVAL;
	}

	/* 1. Validate / prepare output directory (refuse overwriting non-empty dir unless --overwrite). */
	const fs::path out_dir(opts.output_dir);
	std::error_code ec;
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

	/* 2. Open base safetensors archive (for raw names, config.json, and unquantized bytes). */
	SafetensorsHfArchive archive;
	int rc = archive.open(opts.base_model_path, err);
	if (rc != 0)
		return rc;
	const ModelConfig &cfg = archive.config();

	/* Refuse in-place overwrite of the active mmap'd base checkpoint directory (prevents SIGBUS / data loss). */
	if (fs::exists(out_dir, ec)) {
		std::error_code eq_ec;
		if (fs::equivalent(fs::path(archive.dir_path()), out_dir, eq_ec) && !eq_ec) {
			set_err(err, "output directory must differ from base model directory: " +
			                     opts.output_dir);
			return -EINVAL;
		}
	}

	/* Optional format-agnostic ModelStore when --dequantize is requested. */
	std::unique_ptr<ModelStore> base_store;
	if (opts.dequantize) {
		rc = open_model_store(opts.base_model_path, base_store, err);
		if (rc != 0 || !base_store)
			return rc != 0 ? rc : -EIO;
	}

	/* 3. Load and validate all LoRA adapters upfront. */
	std::vector<LoraAdapter> adapters;
	adapters.reserve(opts.loras.size());
	for (const LoraSpec &spec : opts.loras) {
		if (!std::isfinite(spec.scale)) {
			set_err(err, "LoRA scale must be finite");
			return -EINVAL;
		}
		LoraAdapter ad;
		rc = load_lora_adapter(spec.path, &cfg, ad, err);
		if (rc != 0)
			return rc;
		adapters.push_back(std::move(ad));
	}

	/*
	 * 4. Inspect base checkpoint tensors and map canonical LoraSlotKey -> base tensor plan.
	 *    Determine per-layer fused QKV / fused gate_up presence from the base tensors.
	 */
	std::vector<bool> layer_fused_qkv(cfg.n_layers, false);
	std::vector<bool> layer_fused_gu(cfg.n_layers, false);

	/* Collect raw safetensors sorted by name for deterministic output. */
	std::vector<const SafetensorsRawTensor *> sorted_raw;
	sorted_raw.reserve(archive.raw_tensors().size());
	for (const auto &kv : archive.raw_tensors())
		sorted_raw.push_back(&kv.second);
	std::sort(sorted_raw.begin(), sorted_raw.end(),
	          [](const SafetensorsRawTensor *a, const SafetensorsRawTensor *b) {
			  return a->raw_name < b->raw_name;
		  });

	/* Track auxiliary quantization companion tensors so --dequantize drops them when dequantizing their parent. */
	std::set<std::string> skip_raw_companions;
	std::unordered_map<std::string, std::string> raw_to_canon;
	std::unordered_map<LoraSlotKey, size_t, LoraSlotKeyHash> key_to_plan_idx;
	std::vector<OutputTensorPlan> plans;

	/* First pass: identify stems with quantization companions (never treating `.bias` as a companion). */
	std::set<std::string> quantized_stems;
	for (const SafetensorsRawTensor *rt : sorted_raw) {
		std::string stem;
		if (split_quant_companion_suffix(rt->raw_name, archive.raw_tensors(), stem)) {
			quantized_stems.insert(stem);
			if (opts.dequantize)
				skip_raw_companions.insert(rt->raw_name);
		}
	}

	/* Build OutputTensorPlan list. */
	for (const SafetensorsRawTensor *rt : sorted_raw) {
		if (skip_raw_companions.count(rt->raw_name) != 0u)
			continue;

		std::string stem;
		bool explicit_quant_primary = false;
		const bool has_split =
			split_quant_primary_suffix(rt->raw_name, stem, explicit_quant_primary);
		const bool is_quant_parent =
			has_split && (explicit_quant_primary || quantized_stems.count(stem) != 0u ||
		                      !is_float_plane_dtype(rt->dtype));

		/* Map raw tensor name to canonical Cinder name when possible. */
		std::string canon;
		int32_t expert_idx = -1;
		if (has_split) {
			const std::string stripped = hf_strip_prefix(stem + ".weight");
			(void)hf_map_to_canonical(stripped, cfg, canon, &expert_idx);
		} else {
			const std::string stripped = hf_strip_prefix(rt->raw_name);
			(void)hf_map_to_canonical(stripped, cfg, canon, &expert_idx);
		}

		OutputTensorPlan p;
		p.out_name = has_split && is_quant_parent && opts.dequantize ? (stem + ".weight")
		                                                             : rt->raw_name;
		p.canon_name = canon;
		p.raw = rt;
		p.src_dtype = rt->dtype;

		if (is_quant_parent && opts.dequantize) {
			const TensorView *tv =
				canon.empty() ? nullptr : base_store->find_tensor(canon);
			if (expert_idx >= 0) {
				if (!tv || tv->ndims != 3u ||
				    static_cast<uint64_t>(expert_idx) >= tv->dims[2]) {
					set_err(err, "--dequantize cannot dequantize per-expert "
					             "quantized tensor '" +
					                     rt->raw_name + "'");
					return -ENOTSUP;
				}
				p.deq_tv = tv;
				p.deq_expert_idx = expert_idx;
				p.out_dtype = resolve_out_dtype(opts.dtype, PlaneDtype::BF16);
				p.shape = {tv->dims[1], tv->dims[0]};
				p.out_nbytes = tv->dims[1] * tv->dims[0] *
				               plane_dtype_elem_bytes(p.out_dtype);
			} else {
				if (!tv || (tv->ndims != 2u && tv->ndims != 3u)) {
					set_err(err, "--dequantize cannot dequantize unmapped or "
					             "unsupported quantized tensor '" +
					                     rt->raw_name + "'");
					return -ENOTSUP;
				}
				p.deq_tv = tv;
				p.out_dtype = resolve_out_dtype(opts.dtype, PlaneDtype::BF16);
				if (tv->ndims == 2u) {
					p.shape = {tv->dims[1], tv->dims[0]};
					p.out_nbytes = tv->dims[1] * tv->dims[0] *
					               plane_dtype_elem_bytes(p.out_dtype);
				} else {
					p.shape = {tv->dims[2], tv->dims[1], tv->dims[0]};
					p.out_nbytes = tv->dims[2] * tv->dims[1] * tv->dims[0] *
					               plane_dtype_elem_bytes(p.out_dtype);
				}
			}
		} else {
			p.shape = rt->shape;
			if (opts.dequantize && !canon.empty() &&
			    hf_is_zero_centered_norm(cfg.arch, canon) &&
			    is_float_plane_dtype(rt->dtype)) {
				const TensorView *tv = base_store->find_tensor(canon);
				if (tv && tv->ndims == 1u && rt->shape.size() == 1u &&
				    tv->dims[0] == rt->shape[0]) {
					p.zero_center_norm_tv = tv;
				}
			}
			if (is_float_plane_dtype(rt->dtype) && opts.dtype != MergeDtype::Auto) {
				p.out_dtype = resolve_out_dtype(opts.dtype, rt->dtype);
				uint64_t nelem = 1u;
				for (uint64_t d : rt->shape)
					nelem *= d;
				p.out_nbytes = nelem * plane_dtype_elem_bytes(p.out_dtype);
			} else {
				p.out_dtype = rt->dtype;
				p.out_nbytes = rt->nbytes;
			}
		}

		const LoraSlotKey sk = lora_slot_key_from_canonical(canon);
		if (sk.valid()) {
			if (sk.target == LoraTarget::AttnQkv && sk.layer_idx >= 0 &&
			    static_cast<uint32_t>(sk.layer_idx) < cfg.n_layers) {
				layer_fused_qkv[static_cast<size_t>(sk.layer_idx)] = true;
			}
			if (sk.target == LoraTarget::FfnGateUp && sk.layer_idx >= 0 &&
			    static_cast<uint32_t>(sk.layer_idx) < cfg.n_layers) {
				layer_fused_gu[static_cast<size_t>(sk.layer_idx)] = true;
			}
			key_to_plan_idx[sk] = plans.size();
		}
		plans.push_back(std::move(p));
	}

	/* 5. Attach and strictly validate all LoRA deltas before touching output_dir. */
	for (size_t ai = 0u; ai < adapters.size(); ai++) {
		const LoraAdapter &ad = adapters[ai];
		const float user_scale = opts.loras[ai].scale;
		for (const LoraTensor &lt : ad.tensors) {
			const bool fqkv =
				(lt.key.layer_idx >= 0 &&
			         static_cast<uint32_t>(lt.key.layer_idx) < cfg.n_layers)
					? layer_fused_qkv[static_cast<size_t>(lt.key.layer_idx)]
					: false;
			const bool fgu =
				(lt.key.layer_idx >= 0 &&
			         static_cast<uint32_t>(lt.key.layer_idx) < cfg.n_layers)
					? layer_fused_gu[static_cast<size_t>(lt.key.layer_idx)]
					: false;
			ResolvedLoraTarget resolved{};
			if (!resolve_lora_target_for_model(lt, cfg, fqkv, fgu, resolved, err))
				return -EINVAL;

			auto it = key_to_plan_idx.find(resolved.base_key);
			if (it == key_to_plan_idx.end()) {
				set_err(err, "LoRA target '" + lt.canonical_name +
				                     "' not found in base checkpoint");
				return -ENOENT;
			}
			OutputTensorPlan &plan = plans[it->second];
			if (!plan.deq_tv && !is_float_plane_dtype(plan.src_dtype)) {
				set_err(err, "base tensor '" + plan.out_name +
				                     "' is quantized; pass --dequantize to "
				                     "dequantize before merging");
				return -ENOTSUP;
			}
			if (plan.shape.size() != 2u || plan.shape[1] != lt.in_dim ||
			    static_cast<uint64_t>(resolved.out_offset) + resolved.out_dim >
			            plan.shape[0]) {
				set_err(err, "LoRA shape mismatch for '" + lt.canonical_name +
				                     "' against base tensor '" + plan.out_name +
				                     "'");
				return -EINVAL;
			}
			plan.deltas.push_back(MergeDeltaRef{&lt, resolved.out_offset,
			                                    resolved.out_dim,
			                                    lt.base_scale * user_scale});
		}
	}

	/* 6. Partition output tensors into shards <= max_shard_bytes. */
	const uint64_t max_shard_bytes =
		std::max<uint64_t>(1u, static_cast<uint64_t>(opts.max_shard_gb * 1e9));
	std::vector<std::vector<size_t>> shards;
	uint64_t cur_shard_bytes = 0u;
	for (size_t i = 0u; i < plans.size(); i++) {
		if (shards.empty() || (cur_shard_bytes > 0u &&
		                       cur_shard_bytes + plans[i].out_nbytes > max_shard_bytes)) {
			shards.emplace_back();
			cur_shard_bytes = 0u;
		}
		shards.back().push_back(i);
		cur_shard_bytes += plans[i].out_nbytes;
	}
	if (shards.empty()) {
		set_err(err, "base checkpoint contains no output tensors");
		return -EINVAL;
	}

	/* 7. Create output directory, clean stale shard artifacts on --overwrite, and stream shards. */
	fs::create_directories(out_dir, ec);
	if (ec) {
		set_err(err, "failed to create output directory '" + opts.output_dir +
		                     "': " + ec.message());
		return -EIO;
	}
	if (opts.overwrite) {
		std::error_code rm_ec;
		for (const auto &entry : fs::directory_iterator(out_dir, rm_ec)) {
			if (rm_ec)
				break;
			if (!entry.is_regular_file(rm_ec))
				continue;
			const std::string fname = entry.path().filename().string();
			const bool stale_shard = fname == "model.safetensors" ||
			                         fname == "model.safetensors.index.json" ||
			                         (str_starts_with(fname, "model-") &&
			                          str_ends_with(fname, ".safetensors"));
			const bool stale_qcfg =
				opts.dequantize && (fname == "quantization_config.json" ||
			                            fname == "quantize_config.json");
			if (stale_shard || stale_qcfg) {
				std::error_code del_ec;
				fs::remove(entry.path(), del_ec);
			}
		}
	}

	MergeStats st{};
	st.total_tensors = plans.size();
	st.shards_written = shards.size();

	JsonValue weight_map = JsonValue::make_object();
	uint64_t total_tensor_bytes = 0u;

	for (size_t si = 0u; si < shards.size(); si++) {
		const std::string shard_name = format_shard_name(si + 1u, shards.size());
		const fs::path shard_path = out_dir / shard_name;

		/* Build exact safetensors header upfront from known output byte sizes. */
		JsonValue hdr = JsonValue::make_object();
		uint64_t off = 0u;
		for (size_t pi : shards[si]) {
			const OutputTensorPlan &p = plans[pi];
			JsonValue entry = JsonValue::make_object();
			entry["dtype"] = plane_dtype_st_name(p.out_dtype);
			JsonValue sh = JsonValue::make_array();
			for (uint64_t d : p.shape)
				sh.push_back(JsonValue(static_cast<int64_t>(d)));
			entry["shape"] = std::move(sh);
			JsonValue offs = JsonValue::make_array();
			offs.push_back(JsonValue(static_cast<int64_t>(off)));
			offs.push_back(JsonValue(static_cast<int64_t>(off + p.out_nbytes)));
			entry["data_offsets"] = std::move(offs);
			hdr[p.out_name] = std::move(entry);
			weight_map[p.out_name] = shard_name;
			off += p.out_nbytes;
			total_tensor_bytes += p.out_nbytes;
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
		ofs.write(reinterpret_cast<const char *>(&hdr_len), 8);
		ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
		st.total_bytes_written += 8u + hdr_len;

		/* Cache the last materialized 3D bundle so consecutive per-expert 2D slices reuse it. */
		const TensorView *cached_3d_tv = nullptr;
		std::vector<std::vector<uint8_t>> cached_3d_psc;
		WeightBundle cached_3d_wb{};

		/* Stream one tensor at a time into the shard file. */
		for (size_t pi : shards[si]) {
			const OutputTensorPlan &p = plans[pi];
			if (p.deq_tv != nullptr) {
				/* Dequantize quantized base tensor via format-agnostic ModelStore + QuantCpuOps. */
				std::vector<std::vector<uint8_t>> local_psc;
				WeightBundle local_wb{};
				const WeightBundle *wb_ptr = nullptr;
				if (p.deq_expert_idx >= 0 && cached_3d_tv == p.deq_tv) {
					wb_ptr = &cached_3d_wb;
				} else if (p.deq_expert_idx >= 0) {
					cached_3d_tv = nullptr;
					cached_3d_psc.clear();
					cached_3d_wb = WeightBundle{};
					rc = base_store->materialize_bundle(
						*p.deq_tv, cached_3d_psc, cached_3d_wb, err);
					if (rc != 0)
						return rc;
					cached_3d_tv = p.deq_tv;
					wb_ptr = &cached_3d_wb;
				} else {
					rc = base_store->materialize_bundle(*p.deq_tv, local_psc,
					                                    local_wb, err);
					if (rc != 0)
						return rc;
					wb_ptr = &local_wb;
				}
				const WeightBundle &wb = *wb_ptr;
				const QuantCpuOps *qops = find_quant_cpu_ops(wb.format);
				if (!qops || !qops->dequant_row) {
					set_err(err, "no CPU dequantizer for base tensor: " +
					                     p.out_name);
					return -ENOTSUP;
				}
				st.dequantized_tensors++;
				if (p.deq_tv->ndims == 3u) {
					if (!qops->slice_expert) {
						set_err(err, "no CPU 3D expert slicer for base "
						             "tensor: " +
						                     p.out_name);
						return -ENOTSUP;
					}
					TensorView tv_mat = *p.deq_tv;
					tv_mat.bundle = wb;
					tv_mat.data = wb.planes[0].data;
					tv_mat.nbytes = wb.planes[0].nbytes;
					const uint32_t e_begin =
						(p.deq_expert_idx >= 0)
							? static_cast<uint32_t>(p.deq_expert_idx)
							: 0u;
					const uint32_t e_end =
						(p.deq_expert_idx >= 0)
							? (e_begin + 1u)
							: static_cast<uint32_t>(p.shape[0]);
					const uint32_t R = static_cast<uint32_t>(
						(p.deq_expert_idx >= 0) ? p.shape[0] : p.shape[1]);
					const uint32_t K = static_cast<uint32_t>(
						(p.deq_expert_idx >= 0) ? p.shape[1] : p.shape[2]);
					const size_t rb = static_cast<size_t>(K) *
					                  plane_dtype_elem_bytes(p.out_dtype);
					std::vector<float> row_f32(K);
					std::vector<uint8_t> row_out(rb);
					for (uint32_t e = e_begin; e < e_end; e++) {
						TensorView exp_tv{};
						rc = qops->slice_expert(tv_mat, e, 0u, R, exp_tv);
						if (rc != 0) {
							set_err(err, "failed to slice quantized 3D "
							             "expert tensor: " +
							                     p.out_name);
							return rc;
						}
						const WeightBundle exp_wb =
							weight_bundle_from_tensor_view(exp_tv);
						for (uint32_t r = 0u; r < R; r++) {
							qops->dequant_row(exp_wb, r, K,
							                  row_f32.data());
							encode_float_row(row_f32.data(), K,
							                 p.out_dtype,
							                 row_out.data());
							ofs.write(reinterpret_cast<const char *>(
									  row_out.data()),
							          static_cast<std::streamsize>(
									  row_out.size()));
							if (!ofs.good())
								break;
						}
						if (!ofs.good())
							break;
					}
				} else if (!p.deltas.empty()) {
					const uint32_t R = static_cast<uint32_t>(p.shape[0]);
					const uint32_t K = static_cast<uint32_t>(p.shape[1]);
					std::vector<float> base_f32(static_cast<size_t>(R) * K);
					for (uint32_t r = 0u; r < R; r++)
						qops->dequant_row(wb, r, K,
						                  base_f32.data() +
						                          static_cast<size_t>(r) *
						                                  K);
					std::vector<uint8_t> out_buf;
					compute_merged_matrix_bytes(base_f32.data(), R, K, p.deltas,
					                            p.out_dtype, out_buf);
					st.merged_tensors++;
					ofs.write(reinterpret_cast<const char *>(out_buf.data()),
					          static_cast<std::streamsize>(out_buf.size()));
				} else {
					const uint32_t R = static_cast<uint32_t>(p.shape[0]);
					const uint32_t K = static_cast<uint32_t>(p.shape[1]);
					const size_t rb = static_cast<size_t>(K) *
					                  plane_dtype_elem_bytes(p.out_dtype);
					std::vector<float> row_f32(K);
					std::vector<uint8_t> row_out(rb);
					for (uint32_t r = 0u; r < R; r++) {
						qops->dequant_row(wb, r, K, row_f32.data());
						encode_float_row(row_f32.data(), K, p.out_dtype,
						                 row_out.data());
						ofs.write(reinterpret_cast<const char *>(
								  row_out.data()),
						          static_cast<std::streamsize>(
								  row_out.size()));
						if (!ofs.good())
							break;
					}
				}
			} else if (!p.deltas.empty()) {
				const uint32_t R = static_cast<uint32_t>(p.shape[0]);
				const uint32_t K = static_cast<uint32_t>(p.shape[1]);
				std::vector<float> base_f32(static_cast<size_t>(R) * K);
				const size_t src_rb = static_cast<size_t>(K) *
				                      plane_dtype_elem_bytes(p.src_dtype);
				for (uint32_t r = 0u; r < R; r++) {
					decode_float_row(
						p.raw->data + static_cast<size_t>(r) * src_rb,
						p.src_dtype, K,
						base_f32.data() + static_cast<size_t>(r) * K);
				}
				std::vector<uint8_t> out_buf;
				compute_merged_matrix_bytes(base_f32.data(), R, K, p.deltas,
				                            p.out_dtype, out_buf);
				st.merged_tensors++;
				ofs.write(reinterpret_cast<const char *>(out_buf.data()),
				          static_cast<std::streamsize>(out_buf.size()));
			} else if (p.zero_center_norm_tv != nullptr) {
				/*
				 * Convert effective RMSNorm scale (1 + w) back to zero-centered
				 * HF safetensors convention (w = eff - 1) so reloading the
				 * dequantized checkpoint does not apply +1.0 twice.
				 */
				std::vector<uint8_t> nsc;
				const uint8_t *nptr = nullptr;
				size_t nbytes = 0u;
				rc = base_store->materialize_tensor(*p.zero_center_norm_tv, nsc,
				                                    &nptr, &nbytes, err);
				if (rc != 0)
					return rc;
				const uint32_t N = static_cast<uint32_t>(p.shape[0]);
				if (nbytes < static_cast<size_t>(N) * sizeof(float)) {
					set_err(err,
					        "unexpected norm byte size for: " + p.out_name);
					return -EIO;
				}
				std::vector<float> zero_centered(N);
				const auto *eff = reinterpret_cast<const float *>(nptr);
				for (uint32_t i = 0u; i < N; i++)
					zero_centered[i] = eff[i] - 1.0f;
				std::vector<uint8_t> out_buf(static_cast<size_t>(p.out_nbytes));
				encode_float_row(zero_centered.data(), N, p.out_dtype,
				                 out_buf.data());
				ofs.write(reinterpret_cast<const char *>(out_buf.data()),
				          static_cast<std::streamsize>(out_buf.size()));
			} else if (p.out_dtype != p.src_dtype &&
			           is_float_plane_dtype(p.src_dtype)) {
				uint64_t nelem = 1u;
				for (uint64_t d : p.shape)
					nelem *= d;
				constexpr uint64_t kChunkElems = 1u << 20;
				const size_t src_eb = plane_dtype_elem_bytes(p.src_dtype);
				const size_t dst_eb = plane_dtype_elem_bytes(p.out_dtype);
				std::vector<float> tmp;
				std::vector<uint8_t> out_buf;
				uint64_t done = 0u;
				while (done < nelem) {
					const uint32_t chunk = static_cast<uint32_t>(
						std::min<uint64_t>(kChunkElems, nelem - done));
					tmp.resize(chunk);
					out_buf.resize(static_cast<size_t>(chunk) * dst_eb);
					decode_float_row(p.raw->data + done * src_eb, p.src_dtype,
					                 chunk, tmp.data());
					encode_float_row(tmp.data(), chunk, p.out_dtype,
					                 out_buf.data());
					ofs.write(reinterpret_cast<const char *>(out_buf.data()),
					          static_cast<std::streamsize>(out_buf.size()));
					if (!ofs.good())
						break;
					done += chunk;
				}
			} else {
				ofs.write(reinterpret_cast<const char *>(p.raw->data),
				          static_cast<std::streamsize>(p.raw->nbytes));
			}

			if (!ofs.good()) {
				set_err(err,
				        "I/O error writing output shard: " + shard_path.string());
				return -EIO;
			}
			st.total_bytes_written += p.out_nbytes;
		}
		ofs.flush();
		if (!ofs.good()) {
			set_err(err, "I/O error flushing output shard: " + shard_path.string());
			return -EIO;
		}
	}

	/* 8. Write model.safetensors.index.json when multi-shard. */
	if (shards.size() > 1u) {
		JsonValue idx = JsonValue::make_object();
		JsonValue meta = JsonValue::make_object();
		meta["total_size"] = static_cast<int64_t>(total_tensor_bytes);
		idx["metadata"] = std::move(meta);
		idx["weight_map"] = std::move(weight_map);
		const std::string idx_str = json_stringify(idx) + "\n";
		std::ofstream iofs(out_dir / "model.safetensors.index.json",
		                   std::ios::binary | std::ios::trunc);
		if (!iofs.is_open() ||
		    !iofs.write(idx_str.data(), static_cast<std::streamsize>(idx_str.size()))) {
			set_err(err, "failed to write model.safetensors.index.json");
			return -EIO;
		}
	}

	/* 9. Write updated config.json and copy tokenizer/chat-template files. */
	{
		JsonValue out_cfg = archive.config_json();
		if (out_cfg.is_object()) {
			if (opts.dequantize)
				strip_quant_config_keys(out_cfg);
			if (opts.dtype == MergeDtype::Bf16)
				out_cfg["torch_dtype"] = "bfloat16";
			else if (opts.dtype == MergeDtype::F16)
				out_cfg["torch_dtype"] = "float16";
			else if (opts.dtype == MergeDtype::F32)
				out_cfg["torch_dtype"] = "float32";
		}
		const std::string cfg_str = json_stringify_allow_nonfinite(out_cfg) + "\n";
		std::ofstream cofs(out_dir / "config.json", std::ios::binary | std::ios::trunc);
		if (!cofs.is_open() ||
		    !cofs.write(cfg_str.data(), static_cast<std::streamsize>(cfg_str.size()))) {
			set_err(err, "failed to write config.json");
			return -EIO;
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
		"chat_template.jinja",
		"added_tokens.json",
	};
	const fs::path src_dir(archive.dir_path());
	for (const char *asset : kCopyAssets) {
		const fs::path sp = src_dir / asset;
		if (fs::exists(sp, ec) && fs::is_regular_file(sp, ec)) {
			fs::copy_file(sp, out_dir / asset, fs::copy_options::overwrite_existing,
			              ec);
		}
	}

	if (stats)
		*stats = st;
	return 0;
}

int cmd_merge(const InstallPaths &paths, const std::vector<std::string> &args)
{
	(void)paths;
	MergeOptions opts;
	std::string models_dir = default_models_dir();
	std::string base_arg;

	for (size_t i = 0u; i < args.size(); i++) {
		const std::string &a = args[i];
		if (a == "-h" || a == "--help") {
			print_merge_usage();
			return 0;
		} else if (a == "--lora" && i + 1u < args.size()) {
			LoraSpec spec{};
			std::string perr;
			if (!parse_lora_spec(args[++i], spec, &perr)) {
				std::fprintf(stderr, "cinder merge: invalid --lora: %s\n",
				             perr.c_str());
				return 2;
			}
			opts.loras.push_back(std::move(spec));
		} else if ((a == "-o" || a == "--output") && i + 1u < args.size()) {
			opts.output_dir = args[++i];
		} else if (a == "--dtype" && i + 1u < args.size()) {
			const std::string &v = args[++i];
			if (v == "auto")
				opts.dtype = MergeDtype::Auto;
			else if (v == "bf16" || v == "bfloat16")
				opts.dtype = MergeDtype::Bf16;
			else if (v == "f16" || v == "float16")
				opts.dtype = MergeDtype::F16;
			else if (v == "f32" || v == "float32")
				opts.dtype = MergeDtype::F32;
			else {
				std::fprintf(stderr,
				             "cinder merge: invalid --dtype '%s' (expected "
				             "auto|bf16|f16|f32)\n",
				             v.c_str());
				return 2;
			}
		} else if (a == "--max-shard-gb" && i + 1u < args.size()) {
			const std::string &v = args[++i];
			char *end = nullptr;
			errno = 0;
			const double gb = std::strtod(v.c_str(), &end);
			if (errno != 0 || !end || *end != '\0' || !std::isfinite(gb) ||
			    gb < 0.0001 || gb > 1024.0) {
				std::fprintf(stderr, "cinder merge: invalid --max-shard-gb '%s'\n",
				             v.c_str());
				return 2;
			}
			opts.max_shard_gb = gb;
		} else if (a == "--dequantize") {
			opts.dequantize = true;
		} else if (a == "--overwrite") {
			opts.overwrite = true;
		} else if (a == "--dir" && i + 1u < args.size()) {
			models_dir = args[++i];
		} else if (!a.empty() && a[0] == '-') {
			std::fprintf(stderr, "cinder merge: unknown or incomplete option '%s'\n",
			             a.c_str());
			return 2;
		} else if (base_arg.empty()) {
			base_arg = a;
		} else {
			std::fprintf(stderr, "cinder merge: unexpected argument '%s'\n", a.c_str());
			return 2;
		}
	}

	if (base_arg.empty() || opts.loras.empty() || opts.output_dir.empty()) {
		std::fprintf(stderr,
		             "cinder merge: <BASE_MODEL>, at least one --lora, and -o <OUT_DIR> "
		             "are required\n");
		print_merge_usage();
		return 2;
	}

	opts.base_model_path = resolve_model_arg(base_arg, models_dir);
	if (opts.base_model_path.empty())
		opts.base_model_path = base_arg;

	MergeStats st{};
	std::string err;
	const int rc = merge_lora_to_safetensors(opts, &st, &err);
	if (rc != 0) {
		std::fprintf(stderr, "cinder merge: %s\n",
		             err.empty() ? std::strerror(-rc) : err.c_str());
		return 1;
	}

	std::printf("Merged %zu LoRA adapter(s) into %s (%zu/%zu tensors merged, %zu dequantized, "
	            "%zu shard(s), %.2f MiB)\n",
	            opts.loras.size(), opts.output_dir.c_str(), st.merged_tensors, st.total_tensors,
	            st.dequantized_tensors, st.shards_written,
	            static_cast<double>(st.total_bytes_written) / (1024.0 * 1024.0));
	return 0;
}

} /* namespace cinder::cli */
