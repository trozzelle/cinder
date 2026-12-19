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
#include <cstdint>
#include <cstdlib>
#include <span>
#include <string>
#include <string_view>

namespace cinder
{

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
	MetalOnly = 3,    /* single-metal only; never probes or uses HIP */
	PrefillFirst = 4, /* prefill-decode -> prefill-accel -> hip-first fallback */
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
	"hip-first", "metal-first", "unified-first", "metal-only", "prefill-first",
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
	if (s == "cuda") {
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

enum class OptionValueKind : uint8_t {
	Flag = 0,
	String = 1,
	Int = 2,
	Float = 3,
	Enum = 4,
};

struct EngineOptionSpec {
	std::string_view flag;
	OptionValueKind value_kind = OptionValueKind::Flag;
	bool router_reserved = false;
	std::string_view router_toml_key;
	bool two_arg_extra = false;
};

std::span<const EngineOptionSpec> canonical_engine_option_specs();
const EngineOptionSpec *find_engine_option_spec(std::string_view flag);
std::string join_canonical_names(std::span<const std::string_view> names,
                                 std::string_view sep = "|");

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
