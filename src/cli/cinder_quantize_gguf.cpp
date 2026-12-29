/*
 * Cinder CLI: src/cli/cinder_quantize_gguf.cpp
 *
 * Streaming offline GGUF -> GGUF v3 quantizer. Reads single- and multi-shard
 * GGUFs via GgufFile::open(), preserves metadata KVs (stripping split.*),
 * applies Q8_0 / Q4_0 / MXFP4 / Q4_K / Q6_K / Q4_K_M quantization policies,
 * and writes an atomically renamed GGUF v3 file via GgufWriter.
 */
#include "cli/cinder_quantize_gguf.h"

#include "formats/gguf.h"
#include "formats/gguf_writer.h"
#include "quant/quant_encode.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_set>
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

bool ends_with(std::string_view s, std::string_view suffix)
{
	return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

bool is_float_ggml_type(GgmlType t)
{
	return t == GgmlType::F32 || t == GgmlType::F16 || t == GgmlType::BF16;
}

bool is_valid_override_type(GgmlType t)
{
	switch (t) {
	case GgmlType::Unknown:
	case GgmlType::F32:
	case GgmlType::F16:
	case GgmlType::BF16:
	case GgmlType::Q8_0:
	case GgmlType::Q4_0:
	case GgmlType::MXFP4:
	case GgmlType::Q4_K:
	case GgmlType::Q6_K:
		return true;
	default:
		return false;
	}
}

GgmlType preset_base_type(GgufQuantPreset p)
{
	switch (p) {
	case GgufQuantPreset::Q8_0:
		return GgmlType::Q8_0;
	case GgufQuantPreset::Q4_0:
		return GgmlType::Q4_0;
	case GgufQuantPreset::Mxfp4:
		return GgmlType::MXFP4;
	case GgufQuantPreset::Q4_K:
		return GgmlType::Q4_K;
	case GgufQuantPreset::Q6_K:
		return GgmlType::Q6_K;
	case GgufQuantPreset::Q4_K_M:
		return GgmlType::Q4_K;
	}
	return GgmlType::Q4_K;
}

uint32_t preset_file_type(GgufQuantPreset p)
{
	switch (p) {
	case GgufQuantPreset::Q4_0:
		return 2u; /* MOSTLY_Q4_0 */
	case GgufQuantPreset::Q8_0:
		return 7u; /* MOSTLY_Q8_0 */
	case GgufQuantPreset::Q4_K:
		return 14u; /* MOSTLY_Q4_K_S */
	case GgufQuantPreset::Q4_K_M:
		return 15u; /* MOSTLY_Q4_K_M */
	case GgufQuantPreset::Q6_K:
		return 18u; /* MOSTLY_Q6_K */
	case GgufQuantPreset::Mxfp4:
		return 38u; /* MOSTLY_MXFP4_MOE */
	}
	return 15u;
}

bool is_q4_k_m_high_precision_proj(std::string_view name)
{
	if (name.compare(0u, 4u, "blk.") != 0)
		return false;
	const size_t dot = name.find('.', 4u);
	if (dot == std::string_view::npos || dot <= 4u)
		return false;
	std::string_view sub = name.substr(dot + 1u);
	if (sub.compare(0u, 6u, "nextn.") == 0)
		sub = sub.substr(6u);
	return sub == "attn_v.weight" || sub == "ffn_down.weight" ||
	       sub == "ffn_down_exps.weight" || sub == "ffn_down_shexp.weight";
}

struct ShardPathParts {
	std::string prefix;
	std::string suffix;
	uint32_t shard_total = 0u;
	size_t idx_width = 5u;
};

bool parse_shard_parts(const std::string &path, ShardPathParts &out)
{
	const std::string ext = ".gguf";
	const std::string sep = "-of-";
	if (path.size() <= ext.size() + sep.size() + 3u)
		return false;
	if (path.compare(path.size() - ext.size(), ext.size(), ext) != 0)
		return false;

	const size_t total_end = path.size() - ext.size();
	size_t total_start = total_end;
	while (total_start > 0u && path[total_start - 1u] >= '0' && path[total_start - 1u] <= '9')
		total_start--;
	if (total_start == total_end || total_start < sep.size() + 2u)
		return false;

	const size_t sep_pos = total_start - sep.size();
	if (path.compare(sep_pos, sep.size(), sep) != 0)
		return false;

	const size_t idx_end = sep_pos;
	size_t idx_start = idx_end;
	while (idx_start > 0u && path[idx_start - 1u] >= '0' && path[idx_start - 1u] <= '9')
		idx_start--;
	if (idx_start == idx_end || idx_start == 0u || path[idx_start - 1u] != '-')
		return false;

	uint64_t total = 0u;
	for (size_t i = total_start; i < total_end; i++) {
		total = total * 10u + static_cast<uint64_t>(path[i] - '0');
		if (total > std::numeric_limits<uint32_t>::max())
			return false;
	}
	uint64_t shard_idx = 0u;
	for (size_t i = idx_start; i < idx_end; i++) {
		shard_idx = shard_idx * 10u + static_cast<uint64_t>(path[i] - '0');
		if (shard_idx > std::numeric_limits<uint32_t>::max())
			return false;
	}
	if (total == 0u || shard_idx == 0u || shard_idx > total)
		return false;

	out.prefix = path.substr(0u, idx_start - 1u);
	out.suffix = path.substr(sep_pos);
	out.shard_total = static_cast<uint32_t>(total);
	out.idx_width = idx_end - idx_start;
	return true;
}

std::string format_shard_path(const ShardPathParts &parts, uint32_t idx_1based)
{
	char buf[32];
	const int w = static_cast<int>(std::min<size_t>(parts.idx_width, 16u));
	std::snprintf(buf, sizeof(buf), "%0*u", w, idx_1based);
	return parts.prefix + "-" + buf + parts.suffix;
}

fs::path normalize_path(const fs::path &p)
{
	std::error_code ec;
	fs::path c = fs::weakly_canonical(p, ec);
	if (!ec)
		return c;
	return p.lexically_normal();
}

struct TensorPlan {
	const TensorView *tv = nullptr;
	size_t src_idx = 0u;
	GgmlType target_type = GgmlType::Unknown;
	bool quantize = false;
	uint64_t out_nbytes = 0u;
};

int encode_row(GgmlType target_type, const float *src_f32, uint32_t K, uint8_t *dst)
{
	switch (target_type) {
	case GgmlType::F32:
		quant_encode_float_row(src_f32, K, PlaneDtype::F32, dst);
		return 0;
	case GgmlType::F16:
		quant_encode_float_row(src_f32, K, PlaneDtype::F16, dst);
		return 0;
	case GgmlType::BF16:
		quant_encode_float_row(src_f32, K, PlaneDtype::BF16, dst);
		return 0;
	default:
		return quant_encode_row_ggml(target_type, src_f32, K, dst);
	}
}

} /* namespace */

int quantize_gguf(const GgufQuantOptions &opts, GgufQuantStats *stats, std::string *err)
{
	const auto t_start = std::chrono::steady_clock::now();
	if (stats)
		*stats = GgufQuantStats{};

	if (opts.input_path.empty() || opts.output_path.empty()) {
		set_err(err, "quantize_gguf requires non-empty input_path and output_path");
		return -EINVAL;
	}
	if (!is_valid_override_type(opts.embed_type)) {
		set_err(err, "unsupported embed_type for GGUF quantization");
		return -EINVAL;
	}
	if (!is_valid_override_type(opts.output_type)) {
		set_err(err, "unsupported output_type for GGUF quantization");
		return -EINVAL;
	}

	std::error_code ec;
	const fs::path in_path(opts.input_path);
	const fs::path out_path(opts.output_path);
	if (fs::is_directory(out_path, ec)) {
		set_err(err, "GGUF output path is a directory: " + opts.output_path);
		return -EISDIR;
	}

	const fs::path in_norm = normalize_path(in_path);
	const fs::path out_norm = normalize_path(out_path);
	if (in_norm == out_norm) {
		set_err(err, "output path must not match input path");
		return -EINVAL;
	}

	GgufFile src;
	int rc = src.open(opts.input_path, err);
	if (rc != 0)
		return rc;

	/* Check all shard paths if multi-shard GGUF so output cannot overwrite any shard. */
	ShardPathParts shard_parts;
	if (src.is_multi_shard() && parse_shard_parts(opts.input_path, shard_parts)) {
		for (size_t s = 1u; s <= src.shard_count(); s++) {
			if (normalize_path(format_shard_path(
				    shard_parts, static_cast<uint32_t>(s))) == out_norm) {
				set_err(err,
				        "output path overlaps input shard: " + opts.output_path);
				return -EINVAL;
			}
		}
	}

	if (fs::exists(out_path, ec) && !opts.overwrite) {
		set_err(err, "output GGUF already exists (pass --overwrite to replace): " +
		                     opts.output_path);
		return -EEXIST;
	}

	std::vector<TensorPlan> raw_plans;
	raw_plans.reserve(src.tensor_count());

	std::unordered_set<std::string> quantized_stems;
	std::unordered_set<std::string> folded_scale_stems;
	size_t skipped_unaligned = 0u;
	uint64_t input_weight_bytes = 0u;

	const auto &src_tensors = src.tensors();
	for (size_t src_idx = 0u; src_idx < src_tensors.size(); src_idx++) {
		const TensorView &tv = src_tensors[src_idx];
		input_weight_bytes += static_cast<uint64_t>(tv.nbytes);

		const bool is_float = is_float_ggml_type(tv.type);
		const bool already_quantized = (!is_float || tv.bundle.n_planes > 1u);
		const bool is_proj = (tv.ndims == 2u || tv.ndims == 3u) &&
		                     is_quantizable_canonical_projection(tv.name);

		GgmlType desired_type = GgmlType::Unknown;
		if (tv.name == "token_embd.weight" && tv.ndims == 2u) {
			if (opts.embed_type != GgmlType::Unknown) {
				desired_type = opts.embed_type;
			} else if (opts.quantize_embed) {
				desired_type = (opts.preset == GgufQuantPreset::Q4_K_M)
				                       ? GgmlType::Q6_K
				                       : preset_base_type(opts.preset);
			}
		} else if (tv.name == "output.weight" && tv.ndims == 2u) {
			if (opts.output_type != GgmlType::Unknown) {
				desired_type = opts.output_type;
			} else if (opts.quantize_output || opts.preset == GgufQuantPreset::Q4_K_M ||
			           opts.preset == GgufQuantPreset::Q8_0 ||
			           opts.preset == GgufQuantPreset::Q6_K) {
				desired_type = (opts.preset == GgufQuantPreset::Q4_K_M)
				                       ? GgmlType::Q6_K
				                       : preset_base_type(opts.preset);
			}
		} else if (is_proj) {
			desired_type =
				(opts.preset == GgufQuantPreset::Q4_K_M)
					? (is_q4_k_m_high_precision_proj(tv.name) ? GgmlType::Q6_K
			                                                          : GgmlType::Q4_K)
					: preset_base_type(opts.preset);
		}

		if ((is_proj || desired_type != GgmlType::Unknown) &&
		    !ggml_type_supported(tv.type)) {
			set_err(err, "unsupported source GGML type for tensor '" + tv.name + "'");
			return -ENOTSUP;
		}

		if ((is_proj || desired_type != GgmlType::Unknown) && already_quantized &&
		    !opts.requantize) {
			set_err(err,
			        "input GGUF tensor '" + tv.name +
			                "' is already quantized; pass --requantize to re-quantize");
			return -ENOTSUP;
		}

		const uint64_t K = tv.dims[0];
		if (desired_type == GgmlType::Q4_K || desired_type == GgmlType::Q6_K) {
			if (K % 256u != 0u) {
				if (K % 32u == 0u) {
					desired_type = GgmlType::Q8_0;
				} else {
					desired_type = GgmlType::Unknown;
					skipped_unaligned++;
				}
			}
		} else if (desired_type == GgmlType::Q8_0 || desired_type == GgmlType::Q4_0 ||
		           desired_type == GgmlType::MXFP4) {
			if (K % 32u != 0u) {
				desired_type = GgmlType::Unknown;
				skipped_unaligned++;
			}
		}

		TensorPlan tp{};
		tp.tv = &tv;
		tp.src_idx = src_idx;
		if (desired_type != GgmlType::Unknown &&
		    !(tv.type == desired_type && tv.bundle.n_planes <= 1u &&
		      !ggml_has_global_scale(tv.bundle.format_flags))) {
			if (K > std::numeric_limits<uint32_t>::max()) {
				set_err(err, "tensor '" + tv.name + "' row width exceeds uint32_t");
				return -EINVAL;
			}
			const size_t dst_row_bytes = ggml_row_nbytes(desired_type, K);
			if (dst_row_bytes == 0u) {
				set_err(err,
				        "invalid target row size for tensor '" + tv.name + "'");
				return -EINVAL;
			}
			uint64_t total_rows = 1u;
			for (uint32_t d = 1u; d < tv.ndims; d++) {
				if (__builtin_mul_overflow(total_rows, tv.dims[d], &total_rows)) {
					set_err(err,
					        "tensor row count overflow for '" + tv.name + "'");
					return -EOVERFLOW;
				}
			}
			uint64_t out_bytes = 0u;
			if (__builtin_mul_overflow(static_cast<uint64_t>(dst_row_bytes), total_rows,
			                           &out_bytes)) {
				set_err(err, "tensor byte size overflow for '" + tv.name + "'");
				return -EOVERFLOW;
			}
			tp.quantize = true;
			tp.target_type = desired_type;
			tp.out_nbytes = out_bytes;

			if (ends_with(tv.name, ".weight")) {
				const std::string stem = tv.name.substr(0u, tv.name.size() - 7u);
				quantized_stems.insert(stem);
				if (tv.bundle.n_planes == 2u)
					folded_scale_stems.insert(stem);
			}
		} else {
			tp.quantize = false;
			tp.target_type = tv.type;
			tp.out_nbytes = static_cast<uint64_t>(tv.nbytes);
		}
		raw_plans.push_back(tp);
	}

	/* Filter orphaned companion scale tensors whose parent .weight was requantized. */
	std::vector<TensorPlan> plans;
	plans.reserve(raw_plans.size());
	size_t quantized_count = 0u;
	size_t passthrough_count = 0u;

	for (const TensorPlan &tp : raw_plans) {
		const std::string &name = tp.tv->name;
		if (!tp.quantize) {
			if (ends_with(name, ".weight_scale_2")) {
				const std::string stem = name.substr(0u, name.size() - 15u);
				if (quantized_stems.count(stem) > 0u)
					continue;
			} else if (ends_with(name, ".input_scale")) {
				const std::string stem = name.substr(0u, name.size() - 12u);
				if (quantized_stems.count(stem) > 0u)
					continue;
			} else if (ends_with(name, ".scale")) {
				const std::string stem = name.substr(0u, name.size() - 6u);
				if (folded_scale_stems.count(stem) > 0u)
					continue;
			}
			passthrough_count++;
		} else {
			quantized_count++;
		}
		plans.push_back(tp);
	}

	GgufWriter writer;
	src.for_each_meta([&](const std::string &key, const GgufMetaEntry &entry) {
		if (key == "split.no" || key == "split.count" || key == "split.tensors.count") {
			return;
		}
		writer.set_meta(key, entry);
	});
	writer.set_u32("general.quantization_version", 2u);
	writer.set_u32("general.file_type", preset_file_type(opts.preset));

	for (const TensorPlan &tp : plans) {
		if (!tp.quantize) {
			const GgufRawTensorDesc *raw_desc = src.raw_tensor_desc(tp.src_idx);
			if (raw_desc) {
				if (raw_desc->raw_ndims == 0u || raw_desc->raw_ndims > 4u) {
					set_err(err, "invalid raw ndims for passthrough tensor '" +
					                     tp.tv->name + "'");
					return -EINVAL;
				}
				std::vector<uint64_t> dims;
				dims.reserve(raw_desc->raw_ndims);
				for (uint32_t d = 0u; d < raw_desc->raw_ndims; d++)
					dims.push_back(raw_desc->raw_dims[d]);
				rc = writer.add_tensor_raw(tp.tv->name, dims, raw_desc->raw_type,
				                           tp.out_nbytes, err);
			} else {
				std::vector<uint64_t> dims;
				dims.reserve(tp.tv->ndims);
				for (uint32_t d = 0u; d < tp.tv->ndims; d++)
					dims.push_back(tp.tv->dims[d]);
				rc = writer.add_tensor(tp.tv->name, dims, tp.target_type,
				                       tp.out_nbytes, err);
			}
		} else {
			std::vector<uint64_t> dims;
			dims.reserve(tp.tv->ndims);
			for (uint32_t d = 0u; d < tp.tv->ndims; d++)
				dims.push_back(tp.tv->dims[d]);
			rc = writer.add_tensor(tp.tv->name, dims, tp.target_type, tp.out_nbytes,
			                       err);
		}
		if (rc != 0)
			return rc;
	}

	rc = writer.begin_file(opts.output_path, src.alignment(), err);
	if (rc != 0)
		return rc;

	std::vector<std::vector<uint8_t>> plane_scratch;
	std::vector<uint8_t> out_batch;

	for (const TensorPlan &tp : plans) {
		const TensorView &tv = *tp.tv;
		if (!tp.quantize) {
			if (!tv.data && tv.nbytes > 0u) {
				set_err(err,
				        "missing tensor data for passthrough '" + tv.name + "'");
				return -EINVAL;
			}
			rc = writer.write_tensor_bytes(tv.data, tv.nbytes, err);
			if (rc != 0)
				return rc;
			rc = writer.finish_tensor(err);
			if (rc != 0)
				return rc;
			continue;
		}

		WeightBundle wb{};
		rc = src.materialize_bundle(tv, plane_scratch, wb, err);
		if (rc != 0)
			return rc;

		if (!wb.materialized || wb.n_planes == 0u || !wb.planes[0].data ||
		    wb.planes[0].row_bytes == 0u) {
			set_err(err,
			        "invalid materialized weight bundle for tensor '" + tv.name + "'");
			return -EINVAL;
		}

		TensorView val_tv = tv;
		val_tv.bundle = wb;
		if (tv.ndims == 2u) {
			rc = validate_weight_matrix(&val_tv, tv.dims[0], tv.dims[1]);
		} else if (tv.ndims == 3u) {
			rc = validate_weight_expert(&val_tv, tv.dims[0], tv.dims[1], tv.dims[2]);
		} else {
			rc = -ENOTSUP;
		}
		if (rc != 0) {
			set_err(err, "invalid weight bundle geometry for tensor '" + tv.name + "'");
			return rc;
		}

		const QuantCpuOps *qops = find_quant_cpu_ops(wb.format);
		if (!qops || !qops->dequant_row) {
			set_err(err, "no CPU dequantizer registered for tensor '" + tv.name + "'");
			return -ENOTSUP;
		}

		const uint64_t K = tv.dims[0];
		const uint64_t R = (tv.ndims >= 2u) ? tv.dims[1] : 1u;
		const uint64_t E = (tv.ndims >= 3u) ? tv.dims[2] : 1u;
		const size_t dst_row_bytes = ggml_row_nbytes(tp.target_type, K);

		std::vector<TensorView> expert_views;
		if (tv.ndims >= 3u) {
			TensorView mat_tv = tv;
			mat_tv.bundle = wb;
			expert_views.resize(static_cast<size_t>(E));
			for (uint64_t e = 0u; e < E; e++) {
				rc = slice_weight_expert_2d(mat_tv, static_cast<uint32_t>(e), 0u, R,
				                            expert_views[static_cast<size_t>(e)]);
				if (rc != 0) {
					set_err(err, "failed to slice expert " + std::to_string(e) +
					                     " for '" + tv.name + "'");
					return rc;
				}
			}
		}

		const uint64_t total_rows = E * R;
		constexpr uint64_t kBatchRows = 4096u;
		for (uint64_t row_base = 0u; row_base < total_rows; row_base += kBatchRows) {
			const uint64_t batch_rows =
				std::min<uint64_t>(kBatchRows, total_rows - row_base);
			out_batch.resize(static_cast<size_t>(batch_rows) * dst_row_bytes);

			std::atomic<int> encode_err{0};
			quant_parallel_for(batch_rows, opts.threads, [&](uint64_t b0, uint64_t b1) {
				std::vector<float> f32_row(static_cast<size_t>(K));
				for (uint64_t bi = b0; bi < b1; bi++) {
					const uint64_t global_row = row_base + bi;
					const WeightBundle *row_wb = &wb;
					uint64_t local_row = global_row;
					if (!expert_views.empty()) {
						const uint64_t e = global_row / R;
						local_row = global_row % R;
						row_wb = &expert_views[static_cast<size_t>(e)]
						                  .bundle;
					}
					qops->dequant_row(*row_wb, local_row, K, f32_row.data());
					uint8_t *dst_ptr = out_batch.data() +
					                   static_cast<size_t>(bi) * dst_row_bytes;
					const int erc =
						encode_row(tp.target_type, f32_row.data(),
					                   static_cast<uint32_t>(K), dst_ptr);
					if (erc != 0) {
						int expected = 0;
						encode_err.compare_exchange_strong(
							expected, erc, std::memory_order_relaxed);
					}
				}
			});
			const int erc_final = encode_err.load(std::memory_order_relaxed);
			if (erc_final != 0) {
				set_err(err,
				        "failed to encode quantized rows for '" + tv.name + "'");
				return erc_final;
			}

			rc = writer.write_tensor_bytes(out_batch.data(), out_batch.size(), err);
			if (rc != 0)
				return rc;
		}

		rc = writer.finish_tensor(err);
		if (rc != 0)
			return rc;
	}

	rc = writer.finish(err);
	if (rc != 0)
		return rc;

	if (stats) {
		const auto t_end = std::chrono::steady_clock::now();
		stats->total_tensors = plans.size();
		stats->quantized_tensors = quantized_count;
		stats->passthrough_tensors = passthrough_count;
		stats->skipped_unaligned_tensors = skipped_unaligned;
		stats->input_weight_bytes = input_weight_bytes;
		const uintmax_t fsz = fs::file_size(out_path, ec);
		stats->output_bytes = ec ? 0u : static_cast<uint64_t>(fsz);
		stats->elapsed_ms =
			std::chrono::duration<double, std::milli>(t_end - t_start).count();
	}

	return 0;
}

} /* namespace cinder::cli */
