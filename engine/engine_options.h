/*
 * Cinder: engine/engine_options.h
 *
 * Pure zero-GPU canonical engine option enums, string tables, and parsers
 * shared across the engine core, fit planner, CLI subcommands, router, and MCP.
 */
#ifndef CINDER_ENGINE_OPTIONS_H
#define CINDER_ENGINE_OPTIONS_H

#include "kv_block_pool.h"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cinder
{

struct EngineOptions;
enum class MoeColdTier : uint32_t;

enum class BackendKind : uint32_t {
	Cpu = 0,
	Metal = 1,
	Hip = 2,
	Cuda = 3,
};

enum class ExecMode : uint32_t {
	SingleCpu = 0,
	SingleMetal = 1,
	SingleHip = 2,
	LayerSplit = 3,
	Speculative = 4,
	PrefillDecode = 5,
	ExpertSplit = 6, /* Stage 2b.2 heterogeneous MoE expert-split */
	SingleCuda = 7,
	PrefillAccel = 8, /* Partial-layer disaggregated prefill accelerator */
};

enum class DraftMode : uint32_t {
	External = 0, /* Separate draft GGUF (e.g. Qwen3.5-0.8B -> 9B/27B) */
	Mtp = 1,      /* Native nextn MTP block (embedded or separate mtp GGUF) */
	DFlash2 =
		2, /* Native parallel block-diffusion DFlash2 sidecar drafter (single-GPU, --dflash2-model) */
	Ngram = 3, /* Zero-weight standalone prompt-copy n-gram drafter (single-GPU, all backends) */
	Eagle3 =
		4, /* Native EAGLE-3 autoregressive hidden-state drafter (single-GPU, --eagle3-model) */
};

enum class AutoPolicy : uint8_t {
	HipFirst = 0,     /* single-hip -> expert/layer-split -> single-metal */
	MetalFirst = 1,   /* single-metal -> single-hip -> expert/layer-split */
	UnifiedFirst = 2, /* expert/layer-split (>= 8 GiB weights) -> hip-first */
	MetalOnly = 3,    /* single-metal only; never probes or uses HIP/CUDA */
	PrefillFirst = 4, /* prefill-decode -> prefill-accel -> hip-first fallback */
	CudaFirst = 5,    /* single-cuda -> single-metal fallback (no Metal+CUDA split) */
};

inline constexpr std::string_view kCanonicalExecModeNames[] = {
	"single-cpu",  "single-metal",   "single-hip",  "layer-split",   "expert-split",
	"speculative", "prefill-decode", "single-cuda", "prefill-accel",
};

inline constexpr std::string_view kCanonicalExecModeNamesWithAuto[] = {
	"auto",         "single-cpu",  "single-metal",   "single-hip",  "layer-split",
	"expert-split", "speculative", "prefill-decode", "single-cuda", "prefill-accel",
};

inline constexpr std::string_view kCanonicalKvTypeNames[] = {
	"f16", "bf16", "f8_e4m3", "q8_0", "q4_0", "tq4", "tq3",
};

inline constexpr std::string_view kCanonicalAutoPolicyNames[] = {
	"hip-first", "metal-first", "unified-first", "metal-only", "prefill-first", "cuda-first",
};

inline std::span<const std::string_view> canonical_exec_mode_names()
{
	return kCanonicalExecModeNames;
}

inline std::span<const std::string_view> canonical_exec_mode_names_with_auto()
{
	return kCanonicalExecModeNamesWithAuto;
}

inline std::span<const std::string_view> canonical_kv_type_names()
{
	return kCanonicalKvTypeNames;
}

inline std::span<const std::string_view> canonical_auto_policy_names()
{
	return kCanonicalAutoPolicyNames;
}

inline const char *exec_mode_name(ExecMode m)
{
	switch (m) {
	case ExecMode::SingleCpu:
		return "single-cpu";
	case ExecMode::SingleMetal:
		return "single-metal";
	case ExecMode::SingleHip:
		return "single-hip";
	case ExecMode::LayerSplit:
		return "layer-split";
	case ExecMode::ExpertSplit:
		return "expert-split";
	case ExecMode::Speculative:
		return "speculative";
	case ExecMode::PrefillDecode:
		return "prefill-decode";
	case ExecMode::SingleCuda:
		return "single-cuda";
	case ExecMode::PrefillAccel:
		return "prefill-accel";
	}
	return "unknown";
}

inline bool parse_exec_mode(std::string_view s, ExecMode &out)
{
	if (s == "single-cpu" || s == "cpu") {
		out = ExecMode::SingleCpu;
		return true;
	}
	if (s == "single-metal" || s == "metal") {
		out = ExecMode::SingleMetal;
		return true;
	}
	if (s == "single-hip" || s == "hip") {
		out = ExecMode::SingleHip;
		return true;
	}
	if (s == "single-cuda" || s == "cuda") {
		out = ExecMode::SingleCuda;
		return true;
	}
	if (s == "layer-split") {
		out = ExecMode::LayerSplit;
		return true;
	}
	if (s == "expert-split") {
		out = ExecMode::ExpertSplit;
		return true;
	}
	if (s == "speculative") {
		out = ExecMode::Speculative;
		return true;
	}
	if (s == "prefill-decode") {
		out = ExecMode::PrefillDecode;
		return true;
	}
	if (s == "prefill-accel") {
		out = ExecMode::PrefillAccel;
		return true;
	}
	return false;
}

inline bool parse_kv_cache_type(std::string_view s, KvCacheType &out)
{
	if (s == "f16") {
		out = KvCacheType::F16;
		return true;
	}
	if (s == "bf16") {
		out = KvCacheType::BF16;
		return true;
	}
	if (s == "f8_e4m3" || s == "fp8") {
		out = KvCacheType::F8_E4M3;
		return true;
	}
	if (s == "q8_0") {
		out = KvCacheType::Q8_0;
		return true;
	}
	if (s == "q4_0") {
		out = KvCacheType::Q4_0;
		return true;
	}
	if (s == "tq4") {
		out = KvCacheType::TQ4;
		return true;
	}
	if (s == "tq3") {
		out = KvCacheType::TQ3;
		return true;
	}
	return false;
}

inline bool parse_auto_policy_name(std::string_view s, AutoPolicy &out)
{
	if (s == "hip-first" || s == "egpu-first") {
		out = AutoPolicy::HipFirst;
		return true;
	}
	if (s == "metal-first") {
		out = AutoPolicy::MetalFirst;
		return true;
	}
	if (s == "unified-first") {
		out = AutoPolicy::UnifiedFirst;
		return true;
	}
	if (s == "metal-only") {
		out = AutoPolicy::MetalOnly;
		return true;
	}
	if (s == "prefill-first") {
		out = AutoPolicy::PrefillFirst;
		return true;
	}
	if (s == "cuda-first") {
		out = AutoPolicy::CudaFirst;
		return true;
	}
	return false;
}

inline const char *auto_policy_name_str(AutoPolicy p)
{
	switch (p) {
	case AutoPolicy::HipFirst:
		return "hip-first";
	case AutoPolicy::MetalFirst:
		return "metal-first";
	case AutoPolicy::UnifiedFirst:
		return "unified-first";
	case AutoPolicy::MetalOnly:
		return "metal-only";
	case AutoPolicy::PrefillFirst:
		return "prefill-first";
	case AutoPolicy::CudaFirst:
		return "cuda-first";
	}
	return "hip-first";
}

inline bool parse_draft_mode_name(std::string_view s, DraftMode &out)
{
	if (s == "external") {
		out = DraftMode::External;
		return true;
	}
	if (s == "mtp") {
		out = DraftMode::Mtp;
		return true;
	}
	if (s == "dflash2") {
		out = DraftMode::DFlash2;
		return true;
	}
	if (s == "ngram") {
		out = DraftMode::Ngram;
		return true;
	}
	if (s == "eagle3") {
		out = DraftMode::Eagle3;
		return true;
	}
	return false;
}

inline const char *backend_kind_name(BackendKind k)
{
	switch (k) {
	case BackendKind::Cpu:
		return "cpu";
	case BackendKind::Metal:
		return "metal";
	case BackendKind::Hip:
		return "hip";
	case BackendKind::Cuda:
		return "cuda";
	}
	return "metal";
}

inline const char *draft_mode_name(DraftMode d)
{
	switch (d) {
	case DraftMode::External:
		return "external";
	case DraftMode::Mtp:
		return "mtp";
	case DraftMode::DFlash2:
		return "dflash2";
	case DraftMode::Ngram:
		return "ngram";
	case DraftMode::Eagle3:
		return "eagle3";
	}
	return "external";
}

inline bool parse_backend_kind(std::string_view s, BackendKind &out)
{
	if (s == "cpu") {
		out = BackendKind::Cpu;
		return true;
	}
	if (s == "metal") {
		out = BackendKind::Metal;
		return true;
	}
	if (s == "hip" || s == "r9700") {
		out = BackendKind::Hip;
		return true;
	}
	if (s == "cuda" || s == "nvidia") {
		out = BackendKind::Cuda;
		return true;
	}
	return false;
}

inline bool parse_live_state_format(std::string_view s, RecurrentStateFormat &out)
{
	if (s == "fp32") {
		out = RecurrentStateFormat::Fp32;
		return true;
	}
	if (s == "bf16") {
		out = RecurrentStateFormat::Bf16;
		return true;
	}
	return false;
}

inline bool parse_cached_state_format(std::string_view s, RecurrentStateFormat &out, bool &is_auto)
{
	is_auto = false;
	if (s == "auto") {
		is_auto = true;
		return true;
	}
	if (s == "fp32") {
		out = RecurrentStateFormat::Fp32;
		return true;
	}
	if (s == "bf16") {
		out = RecurrentStateFormat::Bf16;
		return true;
	}
	if (s == "q8_0") {
		out = RecurrentStateFormat::Q8_0;
		return true;
	}
	return false;
}

inline constexpr uint32_t kMaxBatchSlots = 16u;
static_assert(kMaxBatchSlots <= 32u, "slot bitmask fits in uint32_t");

/*
 * Hardware GEMM path selection for token-batched matmuls.
 *   Auto   - backend picks the fastest supported path per shape.
 *   Scalar - existing vectorized GEMV / scalar kernels only.
 *   Wmma   - tiled matrix-core path (simdgroup_matrix / v_wmma).
 *   Mpp    - Metal 4 MetalPerformancePrimitives matmul2d (Neural Accelerators).
 */
enum class MatmulPath : uint32_t {
	Auto = 0,
	Scalar = 1,
	Wmma = 2,
	Mpp = 3,
};

/*
 * HeadScreen (exact 2-stage LM-head pruning) policy:
 *   Auto - build the index only for large vocabularies (>= 64k rows).
 *   On   - build it for any vocabulary the structural checks admit.
 *   Off  - never build it.
 */
enum class HeadScreenMode : uint32_t {
	Auto = 0,
	On = 1,
	Off = 2,
};

inline const char *matmul_path_name(MatmulPath p)
{
	switch (p) {
	case MatmulPath::Auto:
		return "auto";
	case MatmulPath::Scalar:
		return "scalar";
	case MatmulPath::Wmma:
		return "wmma";
	case MatmulPath::Mpp:
		return "mpp";
	}
	return "unknown";
}

inline bool parse_matmul_path_name(std::string_view s, MatmulPath &out)
{
	if (s == "auto") {
		out = MatmulPath::Auto;
		return true;
	}
	if (s == "scalar") {
		out = MatmulPath::Scalar;
		return true;
	}
	if (s == "wmma") {
		out = MatmulPath::Wmma;
		return true;
	}
	if (s == "mpp") {
		out = MatmulPath::Mpp;
		return true;
	}
	return false;
}

inline const char *head_screen_mode_name(HeadScreenMode m)
{
	switch (m) {
	case HeadScreenMode::Auto:
		return "auto";
	case HeadScreenMode::On:
		return "on";
	case HeadScreenMode::Off:
		return "off";
	}
	return "auto";
}

inline bool parse_head_screen_mode_name(std::string_view s, HeadScreenMode &out)
{
	if (s == "auto") {
		out = HeadScreenMode::Auto;
		return true;
	}
	if (s == "on") {
		out = HeadScreenMode::On;
		return true;
	}
	if (s == "off") {
		out = HeadScreenMode::Off;
		return true;
	}
	return false;
}

bool parse_moe_cold_tier_name(std::string_view s, MoeColdTier &out);

enum class OptionValueKind : uint8_t {
	Flag = 0,
	String = 1,
	Int = 2,
	Float = 3,
	Enum = 4,
};

enum class OptionHelpGroup : uint8_t {
	ModelPlacement = 0,
	Speculative = 1,
	SamplingAndCache = 2,
	KvCacheAndSwap = 3,
	FabricAndDiagnostics = 4,
	Vision = 5,
	AudioStt = 6,
	AudioTts = 7,
	ServerOnly = 8,
};

struct OptionIntBounds {
	bool has_bounds = false;
	int64_t min_val = 0;
	int64_t max_val = 0;
};

struct OptionFloatBounds {
	bool has_bounds = false;
	double min_val = 0.0;
	bool min_inclusive = true;
	double max_val = 0.0;
	bool max_inclusive = true;
	bool has_max = true;
};

enum class EngineUsageTarget : uint8_t {
	Infer = 0,
	Serve = 1,
};

struct EngineCliState {
	bool first_gpu_set = false;
	bool second_gpu_set = false;
	bool target_gpu_set = false;
	bool draft_gpu_set = false;
	bool kv_type_k_set = false;
	bool kv_type_v_set = false;
	bool prefix_cache_dir_set = false;
	bool hybrid_agree_set = false;
	bool pd_min_prompt_tokens_set = false;
	bool matmul_path_set = false;
	bool force_staged_set = false;
	bool split_layer_set = false;
	bool expert_ratio_set = false;
};

struct EngineOptionSpec;

using OptionCliParseFn = int (*)(const EngineOptionSpec &spec, const char *flag_used,
                                 const char *val, EngineOptions &opts, EngineCliState *state,
                                 std::string &err);
using OptionArgvEmitFn = void (*)(const EngineOptionSpec &spec, const EngineOptions &opts,
                                  const EngineOptions &defaults, std::vector<std::string> &out);
using OptionFilterFn = bool (*)(const EngineOptionSpec &spec);

struct EngineOptionSpec {
	std::string_view flag;
	OptionValueKind value_kind = OptionValueKind::Flag;
	bool router_reserved = false;
	std::string_view router_toml_key;
	bool two_arg_extra = false;

	bool cli_exposed = false;
	std::string_view cli_alias;
	OptionHelpGroup help_group = OptionHelpGroup::ModelPlacement;
	std::string_view help_metavar;
	std::string_view help_summary;
	OptionIntBounds int_bounds{};
	OptionFloatBounds float_bounds{};
	OptionCliParseFn parse_cli = nullptr;
	OptionArgvEmitFn emit_argv = nullptr;
	std::string_view serve_help_summary{};
};

std::span<const EngineOptionSpec> canonical_engine_option_specs();
const EngineOptionSpec *find_engine_option_spec(std::string_view flag);
const EngineOptionSpec *find_engine_option_by_toml_key(std::string_view toml_key);
std::string join_canonical_names(std::span<const std::string_view> names,
                                 std::string_view sep = "|");

size_t engine_serve_flag_value_arity(std::string_view arg);
size_t next_engine_serve_arg_index(std::span<const std::string> args, size_t index);
int parse_bound_engine_args_with_arity(const std::vector<std::string> &args, EngineOptions &opts,
                                       EngineCliState *state, std::string &err,
                                       bool stop_on_error = true);
std::string format_option_f64(double v);

int parse_bound_engine_flag(const char *arg, int &i, int argc, char **argv, EngineOptions &opts,
                            bool &handled, std::string &err, EngineCliState *state = nullptr);
void append_bound_engine_argv(const EngineOptions &opts, const EngineOptions &defaults,
                              std::vector<std::string> &out);
void append_bound_engine_argv_filtered(const EngineOptions &opts, const EngineOptions &defaults,
                                       OptionFilterFn filter, std::vector<std::string> &out);
bool append_bound_engine_flag(std::string_view flag, const EngineOptions &opts,
                              const EngineOptions &defaults, std::vector<std::string> &out);
std::string format_engine_options_usage(EngineUsageTarget target = EngineUsageTarget::Infer);

inline bool is_canonical_exec_mode(std::string_view s, bool allow_auto = true)
{
	if (allow_auto && s == "auto")
		return true;
	ExecMode unused{};
	return parse_exec_mode(s, unused);
}

inline bool is_canonical_kv_type(std::string_view s)
{
	KvCacheType unused{};
	return parse_kv_cache_type(s, unused);
}

inline bool parse_option_u32(std::string_view s, uint32_t &out)
{
	if (s.empty())
		return false;
	uint64_t v = 0u;
	for (unsigned char c : s) {
		if (c < '0' || c > '9')
			return false;
		v = v * 10u + static_cast<uint64_t>(c - '0');
		if (v > 0xFFFFFFFFull)
			return false;
	}
	out = static_cast<uint32_t>(v);
	return true;
}

inline bool parse_option_u64(std::string_view s, uint64_t &out)
{
	if (s.empty() || !std::isdigit(static_cast<unsigned char>(s.front())))
		return false;
	const std::string buf(s);
	char *end = nullptr;
	errno = 0;
	const unsigned long long v = std::strtoull(buf.c_str(), &end, 10);
	if (errno != 0 || end != buf.c_str() + buf.size())
		return false;
	out = static_cast<uint64_t>(v);
	return true;
}

inline bool parse_option_i32(std::string_view s, int32_t &out)
{
	if (s.empty())
		return false;
	if (s.front() != '-' && !std::isdigit(static_cast<unsigned char>(s.front())))
		return false;
	const std::string buf(s);
	char *end = nullptr;
	errno = 0;
	const long v = std::strtol(buf.c_str(), &end, 10);
	if (errno != 0 || end != buf.c_str() + buf.size() || v < INT32_MIN || v > INT32_MAX)
		return false;
	out = static_cast<int32_t>(v);
	return true;
}

inline bool parse_option_f32(std::string_view s, float &out)
{
	if (s.empty())
		return false;
	const std::string buf(s);
	char *end = nullptr;
	errno = 0;
	const float v = std::strtof(buf.c_str(), &end);
	if (errno != 0 || end == buf.c_str() || end != buf.c_str() + buf.size() ||
	    !std::isfinite(v))
		return false;
	out = v;
	return true;
}

inline bool parse_option_f64(std::string_view s, double &out)
{
	if (s.empty())
		return false;
	const std::string buf(s);
	char *end = nullptr;
	errno = 0;
	const double v = std::strtod(buf.c_str(), &end);
	if (errno != 0 || end == buf.c_str() || end != buf.c_str() + buf.size() ||
	    !std::isfinite(v))
		return false;
	out = v;
	return true;
}

inline bool check_option_int_bounds(const EngineOptionSpec &spec, int64_t val)
{
	if (!spec.int_bounds.has_bounds)
		return true;
	return val >= spec.int_bounds.min_val && val <= spec.int_bounds.max_val;
}

inline bool check_option_float_bounds(const EngineOptionSpec &spec, double val)
{
	if (!std::isfinite(val))
		return false;
	if (!spec.float_bounds.has_bounds)
		return true;
	const bool lo_ok = spec.float_bounds.min_inclusive ? (val >= spec.float_bounds.min_val)
	                                                   : (val > spec.float_bounds.min_val);
	const bool hi_ok = !spec.float_bounds.has_max ||
	                   (spec.float_bounds.max_inclusive ? (val <= spec.float_bounds.max_val)
	                                                    : (val < spec.float_bounds.max_val));
	return lo_ok && hi_ok;
}

std::string format_option_int_bounds_error(std::string_view key, const EngineOptionSpec &spec);
std::string format_option_float_bounds_error(std::string_view key, const EngineOptionSpec &spec);

/*
 * Canonical --prefill-chunk argument grammar:
 *   "0"        -> auto (out_chunk = 0, out_explicit = false, out_auto_cap = 0)
 *   "<N>"      -> explicit N >= 1 (out_chunk = N, out_explicit = true, out_auto_cap = 0)
 *   "auto:<N>" -> auto capped at N >= 1 (out_chunk = 0, out_explicit = false, out_auto_cap = N)
 */
inline bool parse_prefill_chunk_arg(std::string_view raw, uint32_t &out_chunk, bool &out_explicit,
                                    uint32_t &out_auto_cap)
{
	if (raw.size() > 5u && raw.substr(0u, 5u) == "auto:") {
		uint32_t cap = 0u;
		if (!parse_option_u32(raw.substr(5u), cap) || cap == 0u)
			return false;
		out_chunk = 0u;
		out_explicit = false;
		out_auto_cap = cap;
		return true;
	}
	uint32_t val = 0u;
	if (!parse_option_u32(raw, val))
		return false;
	out_chunk = val;
	out_explicit = (val > 0u);
	out_auto_cap = 0u;
	return true;
}

} /* namespace cinder */

#endif /* CINDER_ENGINE_OPTIONS_H */
