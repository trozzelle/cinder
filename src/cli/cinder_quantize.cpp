/*
 * Cinder CLI: src/cli/cinder_quantize.cpp
 *
 * Unified CLI argument parsing, container auto-detection, cross-container
 * validation, and human/JSON reporting for `cinder quantize`.
 */

#include "cli/cinder_quantize.h"
#include "cli/cinder_models.h"
#include "base/json.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace cinder::cli
{
namespace
{

std::string to_lower_ascii(std::string_view s)
{
	std::string out(s);
	for (char &c : out)
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	return out;
}

bool ends_with_ci(std::string_view s, std::string_view suf)
{
	if (s.size() < suf.size())
		return false;
	for (size_t i = 0u; i < suf.size(); i++) {
		const char a = static_cast<char>(
			std::tolower(static_cast<unsigned char>(s[s.size() - suf.size() + i])));
		const char b = static_cast<char>(std::tolower(static_cast<unsigned char>(suf[i])));
		if (a != b)
			return false;
	}
	return true;
}

bool file_has_gguf_magic(const std::string &path)
{
	const int fd = ::open(path.c_str(), O_RDONLY);
	if (fd < 0)
		return false;
	char magic[4] = {};
	const ssize_t n = ::read(fd, magic, sizeof(magic));
	::close(fd);
	return n == 4 && std::memcmp(magic, "GGUF", 4) == 0;
}

bool is_mlx_affine_format(QuantizeTargetFormat fmt)
{
	switch (fmt) {
	case QuantizeTargetFormat::Mlx2:
	case QuantizeTargetFormat::Mlx3:
	case QuantizeTargetFormat::Mlx4:
	case QuantizeTargetFormat::Mlx5:
	case QuantizeTargetFormat::Mlx6:
	case QuantizeTargetFormat::Mlx8:
		return true;
	default:
		return false;
	}
}

uint32_t mlx_affine_bits_for_format(QuantizeTargetFormat fmt)
{
	switch (fmt) {
	case QuantizeTargetFormat::Mlx2:
		return 2u;
	case QuantizeTargetFormat::Mlx3:
		return 3u;
	case QuantizeTargetFormat::Mlx4:
		return 4u;
	case QuantizeTargetFormat::Mlx5:
		return 5u;
	case QuantizeTargetFormat::Mlx6:
		return 6u;
	case QuantizeTargetFormat::Mlx8:
		return 8u;
	default:
		return 0u;
	}
}

bool is_safetensors_only_format(QuantizeTargetFormat fmt)
{
	return is_mlx_affine_format(fmt) || fmt == QuantizeTargetFormat::Fp8;
}

bool is_gguf_only_format(QuantizeTargetFormat fmt)
{
	switch (fmt) {
	case QuantizeTargetFormat::Q8_0:
	case QuantizeTargetFormat::Q4_0:
	case QuantizeTargetFormat::Q4_K:
	case QuantizeTargetFormat::Q6_K:
	case QuantizeTargetFormat::Q4_K_M:
		return true;
	default:
		return false;
	}
}

bool parse_target_format(std::string_view raw, QuantizeTargetFormat &out)
{
	const std::string s = to_lower_ascii(raw);
	if (s == "mlx2" || s == "mlx_2bit" || s == "mlx-2bit") {
		out = QuantizeTargetFormat::Mlx2;
		return true;
	}
	if (s == "mlx3" || s == "mlx_3bit" || s == "mlx-3bit") {
		out = QuantizeTargetFormat::Mlx3;
		return true;
	}
	if (s == "mlx4" || s == "mlx_4bit" || s == "mlx-4bit") {
		out = QuantizeTargetFormat::Mlx4;
		return true;
	}
	if (s == "mlx5" || s == "mlx_5bit" || s == "mlx-5bit") {
		out = QuantizeTargetFormat::Mlx5;
		return true;
	}
	if (s == "mlx6" || s == "mlx_6bit" || s == "mlx-6bit") {
		out = QuantizeTargetFormat::Mlx6;
		return true;
	}
	if (s == "mlx8" || s == "mlx_8bit" || s == "mlx-8bit") {
		out = QuantizeTargetFormat::Mlx8;
		return true;
	}
	if (s == "fp8" || s == "f8_e4m3") {
		out = QuantizeTargetFormat::Fp8;
		return true;
	}
	if (s == "mxfp4") {
		out = QuantizeTargetFormat::Mxfp4;
		return true;
	}
	if (s == "q8_0" || s == "q8") {
		out = QuantizeTargetFormat::Q8_0;
		return true;
	}
	if (s == "q4_0") {
		out = QuantizeTargetFormat::Q4_0;
		return true;
	}
	if (s == "q4_k") {
		out = QuantizeTargetFormat::Q4_K;
		return true;
	}
	if (s == "q6_k") {
		out = QuantizeTargetFormat::Q6_K;
		return true;
	}
	if (s == "q4_k_m") {
		out = QuantizeTargetFormat::Q4_K_M;
		return true;
	}
	return false;
}

bool parse_gguf_override_type(std::string_view raw, GgmlType &out)
{
	const std::string s = to_lower_ascii(raw);
	if (s == "q8_0" || s == "q8") {
		out = GgmlType::Q8_0;
		return true;
	}
	if (s == "q4_0") {
		out = GgmlType::Q4_0;
		return true;
	}
	if (s == "mxfp4") {
		out = GgmlType::MXFP4;
		return true;
	}
	if (s == "q4_k") {
		out = GgmlType::Q4_K;
		return true;
	}
	if (s == "q6_k") {
		out = GgmlType::Q6_K;
		return true;
	}
	if (s == "f16" || s == "fp16" || s == "float16") {
		out = GgmlType::F16;
		return true;
	}
	if (s == "bf16" || s == "bfloat16") {
		out = GgmlType::BF16;
		return true;
	}
	return false;
}

bool parse_u32_strict(const std::string &s, uint32_t &out)
{
	if (s.empty() || !std::isdigit(static_cast<unsigned char>(s[0])))
		return false;
	char *end = nullptr;
	errno = 0;
	const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
	if (errno != 0 || !end || *end != '\0' || v > 0xFFFFFFFFull)
		return false;
	out = static_cast<uint32_t>(v);
	return true;
}

bool parse_positive_decimal_strict(const std::string &s, double &out)
{
	if (s.empty())
		return false;
	const unsigned char first = static_cast<unsigned char>(s[0]);
	if (!std::isdigit(first) && first != '.')
		return false;
	for (char c : s) {
		if (c == 'x' || c == 'X')
			return false;
	}
	char *end = nullptr;
	errno = 0;
	const double v = std::strtod(s.c_str(), &end);
	if (errno != 0 || !end || *end != '\0' || !std::isfinite(v))
		return false;
	out = v;
	return true;
}

bool is_valid_mlx_bits(uint32_t b)
{
	return b == 2u || b == 3u || b == 4u || b == 5u || b == 6u || b == 8u;
}

bool is_valid_mlx_group_size(uint32_t gs)
{
	return gs == 32u || gs == 64u || gs == 128u;
}

GgufQuantPreset target_to_gguf_preset(QuantizeTargetFormat fmt)
{
	switch (fmt) {
	case QuantizeTargetFormat::Q8_0:
		return GgufQuantPreset::Q8_0;
	case QuantizeTargetFormat::Q4_0:
		return GgufQuantPreset::Q4_0;
	case QuantizeTargetFormat::Mxfp4:
		return GgufQuantPreset::Mxfp4;
	case QuantizeTargetFormat::Q4_K:
		return GgufQuantPreset::Q4_K;
	case QuantizeTargetFormat::Q6_K:
		return GgufQuantPreset::Q6_K;
	case QuantizeTargetFormat::Q4_K_M:
		return GgufQuantPreset::Q4_K_M;
	default:
		return GgufQuantPreset::Q4_K_M;
	}
}

void print_quantize_usage()
{
	std::printf(
		"Usage: cinder quantize <MODEL> --format <FMT> -o <OUT> [options]\n"
		"\n"
		"Offline zero-Python streaming model quantization.\n"
		"\n"
		"Target formats (--format / -f):\n"
		"  Safetensors -> Safetensors dir:\n"
		"    mlx2, mlx3, mlx4, mlx5, mlx6, mlx8   MLX Affine (default --group-size 64)\n"
		"    mxfp4                                MLX / OCP MXFP4 (block-32 E8M0)\n"
		"    fp8                                  HF FP8 E4M3FN (default --fp8-mode block "
		"--block-size 128)\n"
		"  GGUF -> GGUF v3 file:\n"
		"    q8_0, q4_0, mxfp4, q4_k, q6_k        Uniform GGML block quantization\n"
		"    q4_k_m                               Mixed Q6_K (attn_v, ffn_down*, output) + "
		"Q4_K\n"
		"\n"
		"Options:\n"
		"  -f, --format <FMT>      Target quantization format (required)\n"
		"  -o, --output <PATH>     Output directory (safetensors) or .gguf file "
		"(required)\n"
		"  --group-size <32|64|128> MLX Affine group size (default: 64)\n"
		"  --fp8-mode <block|row>  HF FP8 scale layout (default: block)\n"
		"  --block-size <N>        HF FP8 2D tile size [N, N], multiple of 16 (default: "
		"128)\n"
		"  --quantize-embed        Quantize token embeddings (not supported for fp8)\n"
		"  --quantize-output       Quantize lm_head / output.weight\n"
		"  --embed-bits <B>        MLX Affine bit-width override for embed_tokens "
		"(2,3,4,5,6,8)\n"
		"  --output-bits <B>       MLX Affine bit-width override for lm_head "
		"(2,3,4,5,6,8)\n"
		"  --embed-type <T>        GGUF type override for token_embd.weight "
		"(q8_0|q4_0|mxfp4|q4_k|q6_k|f16|bf16)\n"
		"  --output-type <T>       GGUF type override for output.weight "
		"(q8_0|q4_0|mxfp4|q4_k|q6_k|f16|bf16)\n"
		"  --requantize            Allow dequantizing an already-quantized source "
		"checkpoint\n"
		"  --max-shard-gb <N>      Max safetensors shard size in decimal GB (default: "
		"4.5)\n"
		"  --threads <N>           CPU worker threads [1..64] (default: auto)\n"
		"  --overwrite             Overwrite existing output directory or .gguf file\n"
		"  --dir <MODELS_DIR>      Override local models cache directory\n"
		"  --json                  Emit structured JSON summary (cinder.quantize/v1)\n"
		"  -h, --help              Show this help\n");
}

std::string format_quantize_json(const char *container, const char *fmt_name,
                                 const std::string &input_path, const std::string &output_path,
                                 bool requantized, size_t total_tensors, size_t quantized_tensors,
                                 size_t passthrough_tensors, size_t skipped_unaligned_tensors,
                                 size_t shards_written, uint64_t input_weight_bytes,
                                 uint64_t output_bytes, double elapsed_ms)
{
	JsonValue root = JsonValue::make_object();
	root["schema"] = "cinder.quantize/v1";
	root["container"] = container;
	root["format"] = fmt_name;
	root["input_path"] = input_path;
	root["output_path"] = output_path;
	root["requantized"] = requantized;
	root["total_tensors"] = static_cast<int64_t>(total_tensors);
	root["quantized_tensors"] = static_cast<int64_t>(quantized_tensors);
	root["passthrough_tensors"] = static_cast<int64_t>(passthrough_tensors);
	root["skipped_unaligned_tensors"] = static_cast<int64_t>(skipped_unaligned_tensors);
	root["shards_written"] = static_cast<int64_t>(shards_written);
	root["input_weight_bytes"] = static_cast<int64_t>(input_weight_bytes);
	root["output_bytes"] = static_cast<int64_t>(output_bytes);
	root["elapsed_ms"] = elapsed_ms;
	return json_stringify(root) + "\n";
}

void print_human_summary(const char *fmt_name, const std::string &output_path,
                         size_t quantized_tensors, size_t total_tensors,
                         size_t skipped_unaligned_tensors, size_t shards_written,
                         uint64_t input_weight_bytes, uint64_t output_bytes, double elapsed_ms)
{
	const double in_mib = static_cast<double>(input_weight_bytes) / (1024.0 * 1024.0);
	const double out_mib = static_cast<double>(output_bytes) / (1024.0 * 1024.0);
	const double ratio = (input_weight_bytes > 0u)
	                             ? (100.0 * static_cast<double>(output_bytes) /
	                                static_cast<double>(input_weight_bytes))
	                             : 100.0;
	const double sec = elapsed_ms / 1000.0;
	std::printf("Quantized to %s at %s (%zu/%zu tensors quantized", fmt_name,
	            output_path.c_str(), quantized_tensors, total_tensors);
	if (skipped_unaligned_tensors > 0u)
		std::printf(", %zu unaligned skipped", skipped_unaligned_tensors);
	if (shards_written > 0u)
		std::printf(", %zu shard(s)", shards_written);
	std::printf(", %.2f MiB -> %.2f MiB [%.1f%%], %.2fs)\n", in_mib, out_mib, ratio, sec);
}

} /* namespace */

const char *quantize_format_name(QuantizeTargetFormat fmt)
{
	switch (fmt) {
	case QuantizeTargetFormat::None:
		return "none";
	case QuantizeTargetFormat::Mlx2:
		return "mlx2";
	case QuantizeTargetFormat::Mlx3:
		return "mlx3";
	case QuantizeTargetFormat::Mlx4:
		return "mlx4";
	case QuantizeTargetFormat::Mlx5:
		return "mlx5";
	case QuantizeTargetFormat::Mlx6:
		return "mlx6";
	case QuantizeTargetFormat::Mlx8:
		return "mlx8";
	case QuantizeTargetFormat::Fp8:
		return "fp8";
	case QuantizeTargetFormat::Mxfp4:
		return "mxfp4";
	case QuantizeTargetFormat::Q8_0:
		return "q8_0";
	case QuantizeTargetFormat::Q4_0:
		return "q4_0";
	case QuantizeTargetFormat::Q4_K:
		return "q4_k";
	case QuantizeTargetFormat::Q6_K:
		return "q6_k";
	case QuantizeTargetFormat::Q4_K_M:
		return "q4_k_m";
	}
	return "none";
}

QuantizeContainer detect_quantize_container(const std::string &path)
{
	if (path.empty())
		return QuantizeContainer::Unknown;
	struct stat st = {};
	if (::stat(path.c_str(), &st) != 0)
		return QuantizeContainer::Unknown;

	if (S_ISREG(st.st_mode)) {
		if (file_has_gguf_magic(path) || ends_with_ci(path, ".gguf"))
			return QuantizeContainer::Gguf;
		if (ends_with_ci(path, ".safetensors"))
			return QuantizeContainer::Safetensors;
		return QuantizeContainer::Unknown;
	}

	if (S_ISDIR(st.st_mode)) {
		std::error_code ec;
		if (fs::is_regular_file(fs::path(path) / "model.safetensors.index.json", ec))
			return QuantizeContainer::Safetensors;
		for (const auto &entry : fs::directory_iterator(path, ec)) {
			if (ec)
				break;
			if (!entry.is_regular_file(ec))
				continue;
			if (ends_with_ci(entry.path().filename().string(), ".safetensors"))
				return QuantizeContainer::Safetensors;
		}
	}
	return QuantizeContainer::Unknown;
}

int parse_quantize_args(const std::vector<std::string> &args, QuantizeCliOptions &out,
                        std::string &err)
{
	out = QuantizeCliOptions{};
	err.clear();

	auto take_value = [&](size_t &i, const std::string &flag, std::string &val) -> bool {
		const size_t eq = args[i].find('=');
		if (eq != std::string::npos) {
			val = args[i].substr(eq + 1u);
			return true;
		}
		if (i + 1u >= args.size()) {
			err = "missing value for option '" + flag + "'";
			return false;
		}
		val = args[++i];
		return true;
	};

	for (size_t i = 0u; i < args.size(); i++) {
		const std::string &a = args[i];
		if (a == "-h" || a == "--help") {
			out.help = true;
			return 0;
		}

		const size_t eq = a.find('=');
		const std::string key = (eq != std::string::npos) ? a.substr(0u, eq) : a;

		if (key == "-f" || key == "--format") {
			std::string v;
			if (!take_value(i, key, v))
				return -EINVAL;
			if (!parse_target_format(v, out.format)) {
				err = "invalid --format '" + v +
				      "' (expected mlx2|mlx3|mlx4|mlx5|mlx6|mlx8|mxfp4|fp8|"
				      "q8_0|q4_0|q4_k|q6_k|q4_k_m)";
				return -EINVAL;
			}
		} else if (key == "-o" || key == "--output") {
			std::string v;
			if (!take_value(i, key, v))
				return -EINVAL;
			if (v.empty()) {
				err = "--output path must not be empty";
				return -EINVAL;
			}
			out.output_path = std::move(v);
		} else if (key == "--group-size") {
			std::string v;
			if (!take_value(i, key, v))
				return -EINVAL;
			uint32_t gs = 0u;
			if (!parse_u32_strict(v, gs) || !is_valid_mlx_group_size(gs)) {
				err = "invalid --group-size '" + v + "' (expected 32, 64, or 128)";
				return -EINVAL;
			}
			out.group_size = gs;
			out.group_size_set = true;
		} else if (key == "--fp8-mode") {
			std::string v;
			if (!take_value(i, key, v))
				return -EINVAL;
			const std::string lc = to_lower_ascii(v);
			if (lc == "block") {
				out.fp8_mode = Fp8ScaleMode::Block2D;
			} else if (lc == "row") {
				out.fp8_mode = Fp8ScaleMode::Row;
			} else {
				err = "invalid --fp8-mode '" + v + "' (expected block or row)";
				return -EINVAL;
			}
			out.fp8_mode_set = true;
		} else if (key == "--block-size") {
			std::string v;
			if (!take_value(i, key, v))
				return -EINVAL;
			uint32_t bs = 0u;
			if (!parse_u32_strict(v, bs) || bs < 16u || bs > 65535u ||
			    (bs % 16u) != 0u) {
				err = "invalid --block-size '" + v +
				      "' (expected multiple of 16 in [16, 65535])";
				return -EINVAL;
			}
			out.fp8_block_size = bs;
			out.block_size_set = true;
		} else if (key == "--embed-bits") {
			std::string v;
			if (!take_value(i, key, v))
				return -EINVAL;
			uint32_t b = 0u;
			if (!parse_u32_strict(v, b) || !is_valid_mlx_bits(b)) {
				err = "invalid --embed-bits '" + v +
				      "' (expected 2, 3, 4, 5, 6, or 8)";
				return -EINVAL;
			}
			out.embed_bits = b;
			out.quantize_embed = true;
		} else if (key == "--output-bits") {
			std::string v;
			if (!take_value(i, key, v))
				return -EINVAL;
			uint32_t b = 0u;
			if (!parse_u32_strict(v, b) || !is_valid_mlx_bits(b)) {
				err = "invalid --output-bits '" + v +
				      "' (expected 2, 3, 4, 5, 6, or 8)";
				return -EINVAL;
			}
			out.output_bits = b;
			out.quantize_output = true;
		} else if (key == "--embed-type") {
			std::string v;
			if (!take_value(i, key, v))
				return -EINVAL;
			if (!parse_gguf_override_type(v, out.embed_type)) {
				err = "invalid --embed-type '" + v +
				      "' (expected q8_0|q4_0|mxfp4|q4_k|q6_k|f16|bf16)";
				return -EINVAL;
			}
		} else if (key == "--output-type") {
			std::string v;
			if (!take_value(i, key, v))
				return -EINVAL;
			if (!parse_gguf_override_type(v, out.output_type)) {
				err = "invalid --output-type '" + v +
				      "' (expected q8_0|q4_0|mxfp4|q4_k|q6_k|f16|bf16)";
				return -EINVAL;
			}
		} else if (key == "--max-shard-gb") {
			std::string v;
			if (!take_value(i, key, v))
				return -EINVAL;
			double gb = 0.0;
			if (!parse_positive_decimal_strict(v, gb) || gb < 0.0001 || gb > 1024.0) {
				err = "invalid --max-shard-gb '" + v +
				      "' (expected [0.0001, 1024])";
				return -EINVAL;
			}
			out.max_shard_gb = gb;
			out.max_shard_gb_set = true;
		} else if (key == "--threads") {
			std::string v;
			if (!take_value(i, key, v))
				return -EINVAL;
			uint32_t th = 0u;
			if (!parse_u32_strict(v, th) || th < 1u || th > 64u) {
				err = "invalid --threads '" + v + "' (expected integer in [1, 64])";
				return -EINVAL;
			}
			out.threads = th;
		} else if (key == "--dir") {
			std::string v;
			if (!take_value(i, key, v))
				return -EINVAL;
			if (v.empty()) {
				err = "--dir path must not be empty";
				return -EINVAL;
			}
			out.models_dir = std::move(v);
		} else if (a == "--quantize-embed") {
			out.quantize_embed = true;
		} else if (a == "--quantize-output") {
			out.quantize_output = true;
		} else if (a == "--requantize") {
			out.requantize = true;
		} else if (a == "--overwrite") {
			out.overwrite = true;
		} else if (a == "--json") {
			out.json_out = true;
		} else if (!a.empty() && a[0] == '-') {
			err = "unknown option '" + a + "'";
			return -EINVAL;
		} else if (out.model_arg.empty()) {
			out.model_arg = a;
		} else {
			err = "unexpected positional argument '" + a + "'";
			return -EINVAL;
		}
	}

	if (out.model_arg.empty() || out.format == QuantizeTargetFormat::None ||
	    out.output_path.empty()) {
		err = "<MODEL>, --format <FMT>, and -o <OUT> are required";
		return -EINVAL;
	}

	/* Format-scoped flag validation (container-independent checks). */
	if (out.group_size_set && !is_mlx_affine_format(out.format)) {
		err = "--group-size is only valid for MLX Affine formats (mlx2..mlx8)";
		return -EINVAL;
	}
	if ((out.embed_bits != 0u || out.output_bits != 0u) && !is_mlx_affine_format(out.format)) {
		err = "--embed-bits and --output-bits are only valid for MLX Affine formats "
		      "(mlx2..mlx8)";
		return -EINVAL;
	}
	if (out.fp8_mode_set && out.format != QuantizeTargetFormat::Fp8) {
		err = "--fp8-mode is only valid for --format fp8";
		return -EINVAL;
	}
	if (out.block_size_set) {
		if (out.format != QuantizeTargetFormat::Fp8) {
			err = "--block-size is only valid for --format fp8";
			return -EINVAL;
		}
		if (out.fp8_mode != Fp8ScaleMode::Block2D) {
			err = "--block-size is only valid with --fp8-mode block";
			return -EINVAL;
		}
	}
	if (out.format == QuantizeTargetFormat::Fp8 && out.quantize_embed) {
		err = "--quantize-embed is not supported for --format fp8";
		return -EINVAL;
	}
	if ((out.embed_type != GgmlType::Unknown || out.output_type != GgmlType::Unknown) &&
	    is_safetensors_only_format(out.format)) {
		err = "--embed-type and --output-type are only valid for GGUF formats";
		return -EINVAL;
	}
	if (out.max_shard_gb_set && is_gguf_only_format(out.format)) {
		err = "--max-shard-gb is only valid for safetensors formats";
		return -EINVAL;
	}

	return 0;
}

int cmd_quantize(const InstallPaths &paths, const std::vector<std::string> &args)
{
	(void)paths;
	QuantizeCliOptions opts;
	std::string perr;
	if (parse_quantize_args(args, opts, perr) != 0) {
		std::fprintf(stderr, "cinder quantize: %s\n", perr.c_str());
		print_quantize_usage();
		return 2;
	}
	if (opts.help) {
		print_quantize_usage();
		return 0;
	}

	const std::string models_dir =
		opts.models_dir.empty() ? default_models_dir() : opts.models_dir;
	std::string resolved_input = resolve_model_arg(opts.model_arg, models_dir);
	if (resolved_input.empty())
		resolved_input = opts.model_arg;

	struct stat in_st = {};
	if (::stat(resolved_input.c_str(), &in_st) != 0) {
		std::fprintf(stderr, "cinder quantize: input model not found: '%s'\n",
		             resolved_input.c_str());
		return 1;
	}

	const QuantizeContainer container = detect_quantize_container(resolved_input);
	if (container == QuantizeContainer::Unknown) {
		std::fprintf(stderr,
		             "cinder quantize: could not detect a supported safetensors directory "
		             "or GGUF file at '%s'\n",
		             resolved_input.c_str());
		return 1;
	}

	const char *fmt_name = quantize_format_name(opts.format);

	if (container == QuantizeContainer::Safetensors) {
		if (is_gguf_only_format(opts.format)) {
			std::fprintf(
				stderr,
				"cinder quantize: format '%s' requires a GGUF input; "
				"safetensors inputs support mlx2, mlx3, mlx4, mlx5, mlx6, "
				"mlx8, mxfp4, fp8 (cross-container conversion is not supported)\n",
				fmt_name);
			return 2;
		}
		if (opts.embed_type != GgmlType::Unknown || opts.output_type != GgmlType::Unknown) {
			std::fprintf(stderr,
			             "cinder quantize: --embed-type and --output-type are only "
			             "valid for GGUF inputs\n");
			return 2;
		}

		SafetensorsQuantOptions sopts{};
		sopts.input_path = resolved_input;
		sopts.output_dir = opts.output_path;
		if (is_mlx_affine_format(opts.format)) {
			sopts.format = SafetensorsQuantFormat::MlxAffine;
			sopts.bits = mlx_affine_bits_for_format(opts.format);
			sopts.group_size = opts.group_size;
		} else if (opts.format == QuantizeTargetFormat::Mxfp4) {
			sopts.format = SafetensorsQuantFormat::MlxMxfp4;
			sopts.bits = 4u;
			sopts.group_size = 32u;
		} else {
			sopts.format = SafetensorsQuantFormat::Fp8;
			sopts.fp8_mode = opts.fp8_mode;
			sopts.fp8_block_size = opts.fp8_block_size;
		}
		sopts.quantize_embed = opts.quantize_embed;
		sopts.quantize_output = opts.quantize_output;
		sopts.embed_bits = opts.embed_bits;
		sopts.output_bits = opts.output_bits;
		sopts.requantize = opts.requantize;
		sopts.max_shard_gb = opts.max_shard_gb;
		sopts.threads = opts.threads;
		sopts.overwrite = opts.overwrite;

		SafetensorsQuantStats st{};
		std::string err;
		const int rc = quantize_safetensors(sopts, &st, &err);
		if (rc != 0) {
			std::fprintf(stderr, "cinder quantize: %s\n",
			             err.empty() ? std::strerror(-rc) : err.c_str());
			return 1;
		}
		if (opts.json_out) {
			const std::string j = format_quantize_json(
				"safetensors", fmt_name, resolved_input, opts.output_path,
				opts.requantize, st.total_tensors, st.quantized_tensors,
				st.passthrough_tensors, st.skipped_unaligned_tensors,
				st.shards_written, st.input_weight_bytes, st.output_bytes,
				st.elapsed_ms);
			std::fwrite(j.data(), 1u, j.size(), stdout);
		} else {
			print_human_summary(fmt_name, opts.output_path, st.quantized_tensors,
			                    st.total_tensors, st.skipped_unaligned_tensors,
			                    st.shards_written, st.input_weight_bytes,
			                    st.output_bytes, st.elapsed_ms);
		}
		return 0;
	}

	/* GGUF container */
	if (is_safetensors_only_format(opts.format)) {
		std::fprintf(stderr,
		             "cinder quantize: format '%s' requires a safetensors input; "
		             "GGUF inputs support q8_0, q4_0, mxfp4, q4_k, q6_k, q4_k_m "
		             "(cross-container conversion is not supported)\n",
		             fmt_name);
		return 2;
	}
	if (opts.max_shard_gb_set) {
		std::fprintf(
			stderr,
			"cinder quantize: --max-shard-gb is only valid for safetensors inputs\n");
		return 2;
	}

	GgufQuantOptions gopts{};
	gopts.input_path = resolved_input;
	gopts.output_path = opts.output_path;
	gopts.preset = target_to_gguf_preset(opts.format);
	gopts.quantize_embed = opts.quantize_embed;
	gopts.quantize_output = opts.quantize_output;
	gopts.embed_type = opts.embed_type;
	gopts.output_type = opts.output_type;
	gopts.requantize = opts.requantize;
	gopts.threads = opts.threads;
	gopts.overwrite = opts.overwrite;

	GgufQuantStats st{};
	std::string err;
	const int rc = quantize_gguf(gopts, &st, &err);
	if (rc != 0) {
		std::fprintf(stderr, "cinder quantize: %s\n",
		             err.empty() ? std::strerror(-rc) : err.c_str());
		return 1;
	}
	if (opts.json_out) {
		const std::string j = format_quantize_json(
			"gguf", fmt_name, resolved_input, opts.output_path, opts.requantize,
			st.total_tensors, st.quantized_tensors, st.passthrough_tensors,
			st.skipped_unaligned_tensors, /*shards_written=*/1u, st.input_weight_bytes,
			st.output_bytes, st.elapsed_ms);
		std::fwrite(j.data(), 1u, j.size(), stdout);
	} else {
		print_human_summary(fmt_name, opts.output_path, st.quantized_tensors,
		                    st.total_tensors, st.skipped_unaligned_tensors,
		                    /*shards_written=*/0u, st.input_weight_bytes, st.output_bytes,
		                    st.elapsed_ms);
	}
	return 0;
}

} /* namespace cinder::cli */
