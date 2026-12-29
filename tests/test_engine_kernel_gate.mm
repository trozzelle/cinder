/*
 * Cinder: tests/test_engine_kernel_gate.mm
 *
 * Layer 2 executable kernel gate: a standalone CPU-oracle exactness harness and
 * GPU microbenchmark for the quantized GEMM / MoE kernels, with `--matmul-path`
 * A/B controls (make exact-gate / make perf-gate).
 *
 * Exactness (--mode exact):
 *   1. Lane-mapping probe (16x16 and 32x64, K=32): one-hot / ramp integer
 *      matrices in F16, BF16 and Fp8Block2D (Tiled2D [16,16] and [128,128],
 *      per-tile power-of-two scales). Every output element (m, r) is compared
 *      against QuantCpuOps::dot_row, so a row/col transpose or fragment-lane
 *      swizzle fails with exact coordinates. Integer data makes every path
 *      bit-exact.
 *   2. Dense GEMM sweep: all 11 GGML types, all 18 MLX affine (bits, group_size)
 *      combinations (F16 and BF16 scale/bias planes) and Fp8Block2D (Tiled2D
 *      [128,128], Tiled2D [64,64] with unaligned tile_row_phase = 13, OutputVec,
 *      InputVec) over
 *      M in {1,4,7,8,16,17,32,64,128}, (K,R) in {(256,192),(384|512,300)} (+ an
 *      odd-K tail shape for the dtype-agnostic formats) and has_bias in {0,1}.
 *      The CPU oracle is dot_row (+ bias[r]); every output buffer carries a
 *      sentinel guard region that must stay untouched (zero OOB writes).
 *   3. End-to-end MoE prefill parity (MetalBackend / HipBackend vs CpuRefBackend)
 *      on synthetic 1-layer qwen35moe checkpoints (GGUF Q4_K / Q8_0 with
 *      separate and fused gate_up, MLX Q4_G64 and mixed 2-8-bit, FP8 Tiled2D) with balanced and
 *      skewed routing, full and expert-split [exp_start, exp_end) slices and
 *      n_tokens in {1, 8, 16, 32} (+ {33, 65} on the skewed full-range scenario
 *      to force multi-tile experts).
 *   4. End-to-end FullAttention prefill/decode parity on synthetic 1-layer qwen3 (ungated)
 *      and qwen35 (q_proj output gate) checkpoints: head_dim in {64, 128, 256}, all nine
 *      (kv_type_k, kv_type_v) in {F16, Q8_0, Q4_0}^2 pairs at head_dim = 128, GQA 4/2 and
 *      8/1, single-shot n_tokens in {16, 64, 128}, multi-chunk 17 -> 33 -> 1 and
 *      non-contiguous physical KV blocks (slot 0 / slot 1 interleave + reset).
 *   5. End-to-end Gated DeltaNet parity on a synthetic 1-layer qwen35 LinearAttention
 *      checkpoint (k_heads 2, v_heads 4, k_dim in {64, 128}, v_dim 128): multi-chunk +
 *      decode carry-over (33 -> 65 -> 1), long chunks (256, 512) and fast / slow decay,
 *      comparing logits and the recurrent conv1d + S state against CpuRefBackend.
 *   6. EXL3 (--format exl3, WeightFormat::Exl3): dense GEMM sweep over the 3inst / mcg / mul1
 *      codebooks (3inst 4 bpw; mcg 3 / 4 / 6 bpw; mul1 2 / 2.5 / 4 bpw; F16 / BF16 / F32 suh and
 *      svh planes) x (K,R) in {(256,256), (512,384), (256,200) padded to N_pad = 256} x
 *      M in {1,4,8,17,32,64,128} x has_bias in {0,1} on Scalar / Wmma / Mpp (Metal) and
 *      Scalar / Wmma (HIP), then end-to-end parity of a synthetic 1-layer qwen35moe EXL3
 *      safetensors checkpoint (separate and fused gate_up experts, balanced / skewed routing, full
 *      and expert-split slices, MetalBackend / HipBackend vs CpuRefBackend). The dense oracle is
 *      the production CPU block dequantizer (cross-checked against exl3_cpu_ops().dot_row on a
 *      deterministic sample). EXL3 mixes each 128-wide block through a Hadamard transform and the
 *      matrix-core kernels round the rotated activations to FP16, so the EXL3 ceilings are
 *      calibrated on the CPU against that exact numerics model.
 *
 * Error model: dot-product errors are measured componentwise against
 * cond = sum_k |w_k * x_k| (+ |bias|), so ceilings are data-scale independent
 * and deterministic for correct kernels (scalar: FP32 accumulation only; half /
 * bfloat MMA: one operand rounding per element; native FP8 MMA: FP8 activation
 * rounding). A built-in calibration pass simulates those numerics on the CPU
 * and injects transposes / swizzles / NaNs / dropped tiles to prove the ceilings
 * accept correct kernels and reject broken ones before any GPU runs.
 *
 * Performance (--mode perf): representative LLM shapes x M in {1,8,16,32,64,128,
 * 512}; 5 warmup + 20 timed iterations (median), latency / TFLOP/s / GB/s and
 * speedup vs the Scalar path. A synthetic MoE layer (d_model=2048, d_ff_exp=1024,
 * 64 experts, top_k=8) is timed through the backend.
 * 1-layer FullAttention (head_dim 128 / 256, 16 heads / 4 KV heads, cold pos = 0 and warm
 * pos = 1024) and Gated DeltaNet (16 key / 32 value heads, 128 x 128) layers are timed the
 * same way for n_tokens in {64, 128, 512}.
 * EXL3 weights (4.00bpw mcg, 3.00bpw mcg, 2.50bpw mul1; K = 4096, R in {4096, 12288}; M in
 * {1, 8, 32, 64, 128, 512}) are timed through the same dense table.
 *
 * Backends: Metal (MetalQuantRegistry + MetalBackend) and HIP (dlopen'd
 * libamdhip64 + r9700_ops.hsaco through HipQuantRegistry + HipBackend; no
 * compile-time ROCm dependency). Built with -fno-objc-arc (manual retain/release).
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "backend/common/backend_state_coordinator.h"
#include "quant/ggml_dequant.h"
#include "formats/gguf.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "base/json.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "shared/metal_params.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "core/moe_grouping.h"
#include "quant/quant_exl3.h"
#include "base/artifact_paths.h"
#include "quant/quant_format.h"
#include "metal_ops_embedded.inc"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <mach-o/dyld.h>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;

namespace {

/* -------------------------------------------------------------------------- */
/* Gate geometry                                                              */
/* -------------------------------------------------------------------------- */

constexpr uint32_t kDenseMs[]   = {1u, 4u, 7u, 8u, 16u, 17u, 32u, 64u, 128u};
constexpr uint32_t kMaxDenseM   = 128u;
constexpr uint32_t kPerfMs[]    = {1u, 8u, 16u, 32u, 64u, 128u, 512u};
constexpr uint32_t kExl3DenseMs[] = {1u, 4u, 8u, 17u, 32u, 64u, 128u};
constexpr uint32_t kExl3PerfMs[]  = {1u, 8u, 32u, 64u, 128u, 512u};
constexpr uint32_t kPerfWarmup  = 5u;
constexpr uint32_t kPerfIters   = 20u;
constexpr float    kYSentinel   = -7777.0f; /* marks output elements a kernel never wrote */
constexpr float    kGuardValue  = 31337.0f; /* marks the out-of-bounds guard region */
constexpr size_t   kGuardFloats = 1024u;
constexpr uint32_t kFp8NativeBlock = 128u;

/* -------------------------------------------------------------------------- */
/* Small utilities                                                            */
/* -------------------------------------------------------------------------- */

class SplitMix64 {
public:
	explicit SplitMix64(uint64_t seed) : s_(seed) {}

	uint64_t next_u64()
	{
		uint64_t z = (s_ += 0x9E3779B97F4A7C15ull);
		z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
		z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
		return z ^ (z >> 31);
	}
	uint32_t below(uint32_t n)
	{
		return (n == 0u) ? 0u : static_cast<uint32_t>((next_u64() >> 16) % n);
	}
	/* Uniform in [lo, hi). */
	float uniform(float lo, float hi)
	{
		const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
		return static_cast<float>(static_cast<double>(lo) +
					  (static_cast<double>(hi) - static_cast<double>(lo)) * u);
	}
	void fill_bytes(uint8_t *p, size_t n)
	{
		size_t i = 0u;
		for (; i + 8u <= n; i += 8u) {
			const uint64_t v = next_u64();
			std::memcpy(p + i, &v, 8u);
		}
		if (i < n) {
			const uint64_t v = next_u64();
			std::memcpy(p + i, &v, n - i);
		}
	}

private:
	uint64_t s_;
};

double now_ms()
{
	using clk = std::chrono::steady_clock;
	return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

double median_of(std::vector<double> v)
{
	if (v.empty())
		return 0.0;
	std::sort(v.begin(), v.end());
	const size_t n = v.size();
	return (n % 2u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

/* Static work split over hardware threads (each index touches disjoint memory). */
void parallel_for(uint32_t n, const std::function<void(uint32_t)> &fn)
{
	if (n == 0u)
		return;
	uint32_t nt = std::max(1u, std::min<uint32_t>(std::thread::hardware_concurrency(), 16u));
	nt = std::min(nt, n);
	if (nt <= 1u) {
		for (uint32_t i = 0u; i < n; i++)
			fn(i);
		return;
	}
	std::vector<std::thread> pool;
	pool.reserve(nt);
	for (uint32_t t = 0u; t < nt; t++) {
		pool.emplace_back([&, t]() {
			for (uint32_t i = t; i < n; i += nt)
				fn(i);
		});
	}
	for (auto &th : pool)
		th.join();
}

std::string str_printf(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
std::string str_printf(const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	char buf[512];
	std::vsnprintf(buf, sizeof(buf), fmt, ap);
	va_end(ap);
	return std::string(buf);
}

std::string executable_dir()
{
	uint32_t sz = 0u;
	(void)_NSGetExecutablePath(nullptr, &sz);
	if (sz == 0u)
		return {};
	std::string buf(sz, '\0');
	if (_NSGetExecutablePath(buf.data(), &sz) != 0)
		return {};
	buf.resize(std::strlen(buf.c_str()));
	char resolved[PATH_MAX];
	if (::realpath(buf.c_str(), resolved) != nullptr)
		buf = resolved;
	const size_t slash = buf.find_last_of('/');
	return (slash != std::string::npos) ? buf.substr(0, slash) : std::string{};
}

bool readable(const std::string &p)
{
	return !p.empty() && ::access(p.c_str(), R_OK) == 0;
}

std::string first_readable(const std::vector<std::string> &cands)
{
	for (const auto &c : cands) {
		if (readable(c))
			return c;
	}
	return {};
}

struct TempDir {
	fs::path path;
	explicit TempDir(const std::string &tag)
	{
		path = fs::temp_directory_path() /
		       ("cinder_kernel_gate_" + tag + "_" + std::to_string(::getpid()));
		std::error_code ec;
		fs::remove_all(path, ec);
		fs::create_directories(path, ec);
	}
	~TempDir()
	{
		std::error_code ec;
		fs::remove_all(path, ec);
	}
	TempDir(const TempDir &) = delete;
	TempDir &operator=(const TempDir &) = delete;
};

/* -------------------------------------------------------------------------- */
/* CLI options                                                                */
/* -------------------------------------------------------------------------- */

enum class Mode { Exact, Perf, Both };
enum class FormatSel { All, Ggml, Mlx, Fp8, Exl3, Moe, Attn, DeltaNet };

struct Options {
	bool        run_metal = true;
	bool        run_hip   = false;
	bool        hip_must  = false; /* --backend hip: unavailable HIP is a failure, not a skip */
	Mode        mode      = Mode::Exact;
	bool        path_given = false;
	bool        path_all   = false;
	MatmulPath  path       = MatmulPath::Auto;
	FormatSel   format     = FormatSel::All;
	std::string hip_lib;
	std::string hsaco;
	bool        json = false;
	bool        help = false;

	bool run_exact() const { return mode == Mode::Exact || mode == Mode::Both; }
	bool run_perf() const { return mode == Mode::Perf || mode == Mode::Both; }
	bool want_ggml() const { return format == FormatSel::All || format == FormatSel::Ggml; }
	bool want_mlx() const { return format == FormatSel::All || format == FormatSel::Mlx; }
	bool want_fp8() const { return format == FormatSel::All || format == FormatSel::Fp8; }
	bool want_moe() const { return format == FormatSel::All || format == FormatSel::Moe; }
	bool want_attn() const { return format == FormatSel::All || format == FormatSel::Attn; }
	bool want_deltanet() const { return format == FormatSel::All || format == FormatSel::DeltaNet; }
	bool want_exl3() const { return format == FormatSel::All || format == FormatSel::Exl3; }
};

void print_help(const char *prog)
{
	std::printf(
		"Usage: %s [options]\n"
		"\n"
		"Layer 2 kernel gate: CPU-oracle exactness checks and GPU microbenchmarks for the\n"
		"quantized GEMM / MoE kernels (Metal and HIP).\n"
		"\n"
		"  --backend <metal|hip|all>        Backend(s) to exercise (default: metal; 'all' skips an\n"
		"                                   unavailable HIP stack, 'hip' fails if it is unavailable)\n"
		"  --mode <exact|perf|both>         Exactness gate, microbenchmarks, or both (default: exact)\n"
		"  --matmul-path <auto|scalar|wmma|mpp|all>\n"
		"                                   Matmul path(s) (default: all for exact, auto for perf).\n"
		"                                   'all' runs scalar plus every available matrix-core path and\n"
		"                                   prints [SKIP] for unavailable ones; an explicitly requested\n"
		"                                   unavailable path fails.\n"
		"  --format <all|ggml|mlx|fp8|exl3|moe|attn|deltanet>\n"
		"                                   Weight formats / suites to run (default: all). ggml, mlx, fp8\n"
		"                                   and exl3 select the dense sweeps, lane probes and\n"
		"                                   microbenchmarks of that format (exl3 also runs its end-to-end\n"
		"                                   synthetic MoE parity suite); moe selects the GGUF / MLX / FP8\n"
		"                                   MoE suites; attn and deltanet select the end-to-end\n"
		"                                   FullAttention / Gated DeltaNet parity and microbenchmark\n"
		"                                   suites.\n"
		"  --hip-lib <path>                 libamdhip64.dylib (or CINDER_HIP_LIB / MACRDNA_HIP_LIB;\n"
		"                                   auto-discovered from external macrdna SDK)\n"
		"  --hsaco <path>                   r9700_ops.hsaco (or CINDER_HSACO; default\n"
		"                                   build/engine/r9700_ops.hsaco)\n"
		"  --json                           Machine-readable summary on stdout (progress goes to stderr)\n"
		"  --help, -h                       Show this help\n"
		"\n"
		"Exit status is non-zero when any check fails.\n",
		prog ? prog : "test_engine_kernel_gate");
}

/* Returns false on a usage error (message already printed). */
bool parse_args(int argc, char **argv, Options &o)
{
	auto bad = [&](const char *msg, const std::string &v) {
		std::fprintf(stderr, "test_engine_kernel_gate: %s '%s'\n", msg, v.c_str());
		return false;
	};
	for (int i = 1; i < argc; i++) {
		std::string a = argv[i];
		std::string inline_val;
		bool has_inline = false;
		const size_t eq = a.find('=');
		if (a.rfind("--", 0) == 0 && eq != std::string::npos) {
			inline_val = a.substr(eq + 1u);
			a          = a.substr(0, eq);
			has_inline = true;
		}
		auto value = [&](std::string &out) -> bool {
			if (has_inline) {
				out = inline_val;
				return true;
			}
			if (i + 1 >= argc) {
				std::fprintf(stderr, "test_engine_kernel_gate: %s requires a value\n", a.c_str());
				return false;
			}
			out = argv[++i];
			return true;
		};
		std::string v;
		if (a == "--help" || a == "-h") {
			o.help = true;
		} else if (a == "--json") {
			o.json = true;
		} else if (a == "--backend") {
			if (!value(v))
				return false;
			if (v == "metal") {
				o.run_metal = true;
				o.run_hip   = false;
				o.hip_must  = false;
			} else if (v == "hip") {
				o.run_metal = false;
				o.run_hip   = true;
				o.hip_must  = true;
			} else if (v == "all") {
				o.run_metal = true;
				o.run_hip   = true;
				o.hip_must  = false;
			} else {
				return bad("invalid --backend", v);
			}
		} else if (a == "--mode") {
			if (!value(v))
				return false;
			if (v == "exact")
				o.mode = Mode::Exact;
			else if (v == "perf")
				o.mode = Mode::Perf;
			else if (v == "both")
				o.mode = Mode::Both;
			else
				return bad("invalid --mode", v);
		} else if (a == "--matmul-path") {
			if (!value(v))
				return false;
			o.path_given = true;
			if (v == "all") {
				o.path_all = true;
			} else if (v == "auto") {
				o.path_all = false;
				o.path     = MatmulPath::Auto;
			} else if (v == "scalar") {
				o.path_all = false;
				o.path     = MatmulPath::Scalar;
			} else if (v == "wmma") {
				o.path_all = false;
				o.path     = MatmulPath::Wmma;
			} else if (v == "mpp") {
				o.path_all = false;
				o.path     = MatmulPath::Mpp;
			} else {
				return bad("invalid --matmul-path", v);
			}
		} else if (a == "--format") {
			if (!value(v))
				return false;
			if (v == "all")
				o.format = FormatSel::All;
			else if (v == "ggml")
				o.format = FormatSel::Ggml;
			else if (v == "mlx")
				o.format = FormatSel::Mlx;
			else if (v == "fp8")
				o.format = FormatSel::Fp8;
			else if (v == "moe")
				o.format = FormatSel::Moe;
			else if (v == "attn")
				o.format = FormatSel::Attn;
			else if (v == "deltanet")
				o.format = FormatSel::DeltaNet;
			else if (v == "exl3")
				o.format = FormatSel::Exl3;
			else
				return bad("invalid --format", v);
		} else if (a == "--hip-lib") {
			if (!value(o.hip_lib))
				return false;
		} else if (a == "--hsaco") {
			if (!value(o.hsaco))
				return false;
		} else {
			return bad("unknown argument", argv[i]);
		}
	}
	return true;
}

/* -------------------------------------------------------------------------- */
/* Reporting                                                                  */
/* -------------------------------------------------------------------------- */

struct Reporter {
	bool      json   = false;
	int       passes = 0;
	int       fails  = 0;
	int       skips  = 0;
	JsonValue exact  = JsonValue::make_array();
	JsonValue perf   = JsonValue::make_array();
	JsonValue skipped = JsonValue::make_array();
	JsonValue failed  = JsonValue::make_array();
	JsonValue notes   = JsonValue::make_array();
};

Reporter g_rep;

FILE *log_out()
{
	return g_rep.json ? stderr : stdout;
}

void emit_line(const char *tag, const char *fmt, va_list ap)
{
	FILE *f = log_out();
	std::fprintf(f, "[%s] ", tag);
	std::vfprintf(f, fmt, ap);
	std::fputc('\n', f);
	std::fflush(f);
}

void rep_info(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void rep_info(const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	emit_line("INFO", fmt, ap);
	va_end(ap);
}

void rep_pass(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void rep_pass(const char *fmt, ...)
{
	g_rep.passes++;
	va_list ap;
	va_start(ap, fmt);
	emit_line("PASS", fmt, ap);
	va_end(ap);
}

void rep_fail(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void rep_fail(const char *fmt, ...)
{
	g_rep.fails++;
	va_list ap;
	va_start(ap, fmt);
	char buf[1024];
	va_list ap2;
	va_copy(ap2, ap);
	std::vsnprintf(buf, sizeof(buf), fmt, ap2);
	va_end(ap2);
	emit_line("FAIL", fmt, ap);
	va_end(ap);
	g_rep.failed.push_back(JsonValue(std::string(buf)));
}

void rep_skip(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void rep_skip(const char *fmt, ...)
{
	static std::set<std::string> seen;
	va_list ap;
	va_start(ap, fmt);
	char buf[512];
	va_list ap2;
	va_copy(ap2, ap);
	std::vsnprintf(buf, sizeof(buf), fmt, ap2);
	va_end(ap2);
	if (seen.insert(buf).second) {
		g_rep.skips++;
		emit_line("SKIP", fmt, ap);
		g_rep.skipped.push_back(JsonValue(std::string(buf)));
	}
	va_end(ap);
}

/* Per-case failure detail: printed like a failure but folded into the owning summary [FAIL]. */
void rep_detail(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void rep_detail(const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	emit_line("FAIL", fmt, ap);
	va_end(ap);
}

JsonValue jnum(double v)
{
	return std::isfinite(v) ? JsonValue(v) : JsonValue(nullptr);
}

JsonValue jint(int64_t v)
{
	return JsonValue(v);
}

/* -------------------------------------------------------------------------- */
/* Numeric format helpers                                                     */
/* -------------------------------------------------------------------------- */

inline float round_f16(float v)
{
	return f16_to_f32(f32_to_f16(v));
}

inline float round_bf16(float v)
{
	return bf16_to_f32(f32_to_bf16(v));
}

const std::array<float, 256> &fp8_lut()
{
	static const std::array<float, 256> lut = []() {
		std::array<float, 256> t{};
		for (uint32_t i = 0u; i < 256u; i++)
			t[i] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(i));
		return t;
	}();
	return lut;
}

/* Round-to-nearest-even OCP E4M3FN encoder (saturating at +-448; never emits NaN). */
uint8_t fp8_encode(float v)
{
	const auto &lut     = fp8_lut();
	const uint8_t sign  = std::signbit(v) ? 0x80u : 0x00u;
	const float   a     = std::fabs(v);
	if (!(a == a) || a >= 448.0f)
		return static_cast<uint8_t>(sign | 0x7Eu);
	uint32_t lo = 0u, hi = 126u;
	while (lo < hi) {
		const uint32_t mid = (lo + hi) / 2u;
		if (lut[mid] >= a)
			hi = mid;
		else
			lo = mid + 1u;
	}
	uint32_t code = lo;
	if (lo > 0u) {
		const float d_up = lut[lo] - a;
		const float d_dn = a - lut[lo - 1u];
		if (d_dn < d_up || (d_dn == d_up && ((lo - 1u) & 1u) == 0u))
			code = lo - 1u;
	}
	return static_cast<uint8_t>(sign | code);
}

inline float fp8_round(float v)
{
	return fp8_lut()[fp8_encode(v)];
}

} /* namespace */

namespace {

/* -------------------------------------------------------------------------- */
/* Host weights: synthetic GGML / MLX affine / FP8 matrices                   */
/* -------------------------------------------------------------------------- */

/*
 * A host-resident quantized matrix. `full` is the oracle view (R_full rows);
 * `view` is what is uploaded to the GPU: identical to `full` unless the GPU
 * weight is a row slice starting at row_off (FP8 tile_row_phase coverage).
 * Plane pointers reference `bytes`, so a HostWeight is never copied or moved.
 */
struct HostWeight {
	std::string  name;
	WeightFormat format = WeightFormat::Unknown;
	GgmlType     type   = GgmlType::Unknown;
	uint32_t     K = 0u, R = 0u;       /* GPU view logical dims */
	uint32_t     R_full = 0u;          /* oracle rows */
	uint32_t     row_off = 0u;         /* view row offset inside `full` */
	std::vector<uint8_t> bytes[kMaxWeightPlanes];
	WeightBundle full{};
	WeightBundle view{};
	/* FP8 scale-plane geometry (tolerance classification / reporting) */
	PlaneLayout  scale_layout = PlaneLayout::RowMajor;
	uint16_t     tile_r = 1u, tile_k = 1u, phase = 0u;
	/* EXL3 only: production block dequantization ([R, K] row-major; empty for perf weights) and the
	 * decoded suh [K] / svh [N_pad] plane values (oracle weights / CPU numerics simulation). */
	std::vector<float> dense, suh_f, svh_f;
	HostWeight() = default;
	HostWeight(const HostWeight &) = delete;
	HostWeight &operator=(const HostWeight &) = delete;

	size_t plane_bytes_total() const
	{
		size_t n = 0u;
		for (uint32_t p = 0u; p < view.n_planes; p++)
			n += view.planes[p].nbytes;
		return n;
	}
};

void wire_plane(HostWeight &w, uint32_t p, uint32_t row_bytes, uint64_t expert_stride,
		PlaneDtype dt, PlaneLayout layout, uint16_t tr, uint16_t tk)
{
	WeightPlane &pl   = w.full.planes[p];
	pl.data           = w.bytes[p].data();
	pl.nbytes         = w.bytes[p].size();
	pl.row_bytes      = row_bytes;
	pl.expert_stride  = expert_stride;
	pl.dtype          = dt;
	pl.layout         = layout;
	pl.tile_r         = tr;
	pl.tile_k         = tk;
	pl.tile_row_phase = 0u;
}

/* Build `view` from `full` (identity unless row_off > 0). Returns 0 or negative errno. */
int finalize_view(HostWeight &w)
{
	w.view = w.full;
	if (w.row_off == 0u && w.R == w.R_full)
		return 0;
	for (uint32_t p = 0u; p < w.full.n_planes; p++) {
		size_t   off = 0u, len = 0u;
		uint16_t ph = 0u;
		const int rc = weight_plane_row_slice_span(w.full.planes[p], w.R_full, w.row_off,
							   w.R, off, len, &ph);
		if (rc != 0)
			return rc;
		w.view.planes[p].data           = w.full.planes[p].data + off;
		w.view.planes[p].nbytes         = len;
		w.view.planes[p].tile_row_phase = ph;
	}
	return 0;
}

/* ---- GGML block generators ------------------------------------------------ */

const char *ggml_name(GgmlType t)
{
	switch (t) {
	case GgmlType::F32:     return "F32";
	case GgmlType::F16:     return "F16";
	case GgmlType::BF16:    return "BF16";
	case GgmlType::Q4_0:    return "Q4_0";
	case GgmlType::Q4_1:    return "Q4_1";
	case GgmlType::Q5_0:    return "Q5_0";
	case GgmlType::Q5_1:    return "Q5_1";
	case GgmlType::Q8_0:    return "Q8_0";
	case GgmlType::Q2_K:    return "Q2_K";
	case GgmlType::Q3_K:    return "Q3_K";
	case GgmlType::Q4_K:    return "Q4_K";
	case GgmlType::Q5_K:    return "Q5_K";
	case GgmlType::Q6_K:    return "Q6_K";
	case GgmlType::IQ1_S:   return "IQ1_S";
	case GgmlType::IQ1_M:   return "IQ1_M";
	case GgmlType::IQ2_XXS: return "IQ2_XXS";
	case GgmlType::IQ2_XS:  return "IQ2_XS";
	case GgmlType::IQ2_S:   return "IQ2_S";
	case GgmlType::IQ3_XXS: return "IQ3_XXS";
	case GgmlType::IQ3_S:   return "IQ3_S";
	case GgmlType::IQ4_NL:  return "IQ4_NL";
	case GgmlType::IQ4_XS:  return "IQ4_XS";
	case GgmlType::TQ1_0:   return "TQ1_0";
	case GgmlType::TQ2_0:   return "TQ2_0";
	case GgmlType::MXFP4:   return "MXFP4";
	case GgmlType::NVFP4:   return "NVFP4";
	default:                return "?";
	}
}

/*
 * Fill `rows` rows of GGML type `t` (K elements each) with random block payloads
 * and bounded scales so that |dequantized value| <= ~mag. Quant payload bits
 * are fully random (or valid ternary codes for TQ1_0/TQ2_0), which exercises
 * every nibble / high-bit / sub-block scale / codebook path of the decoders.
 */
void fill_ggml_rows(GgmlType t, uint32_t K, uint32_t rows, SplitMix64 &rng, float mag, uint8_t *dst)
{
	const size_t rb = ggml_row_nbytes(t, K);
	const uint32_t bs = ggml_block_size(t);
	const size_t   ts = ggml_type_size(t);
	for (uint32_t r = 0u; r < rows; r++) {
		uint8_t *row = dst + static_cast<size_t>(r) * rb;
		if (bs == 1u) {
			for (uint32_t k = 0u; k < K; k++) {
				const float v = rng.uniform(-mag, mag);
				if (t == GgmlType::F32) {
					std::memcpy(row + static_cast<size_t>(k) * 4u, &v, 4u);
				} else {
					const uint16_t h = (t == GgmlType::F16) ? f32_to_f16(v) : f32_to_bf16(v);
					write_u16_le(row + static_cast<size_t>(k) * 2u, h);
				}
			}
			continue;
		}
		const uint32_t nb = K / bs;
		for (uint32_t b = 0u; b < nb; b++) {
			uint8_t *blk = row + static_cast<size_t>(b) * ts;
			rng.fill_bytes(blk, ts);
			switch (t) {
			case GgmlType::Q4_0:
			case GgmlType::IQ4_NL:
				write_u16_le(blk, f32_to_f16(rng.uniform(0.4f, 1.0f) * mag /
							     (t == GgmlType::Q4_0 ? 8.0f : 127.0f)));
				break;
			case GgmlType::Q4_1:
				write_u16_le(blk + 0, f32_to_f16(rng.uniform(0.4f, 1.0f) * mag / 16.0f));
				write_u16_le(blk + 2, f32_to_f16(-rng.uniform(0.3f, 0.8f) * mag));
				break;
			case GgmlType::Q5_0:
				write_u16_le(blk, f32_to_f16(rng.uniform(0.4f, 1.0f) * mag / 16.0f));
				break;
			case GgmlType::Q5_1:
				write_u16_le(blk + 0, f32_to_f16(rng.uniform(0.4f, 1.0f) * mag / 32.0f));
				write_u16_le(blk + 2, f32_to_f16(-rng.uniform(0.3f, 0.8f) * mag));
				break;
			case GgmlType::Q8_0:
				write_u16_le(blk, f32_to_f16(rng.uniform(0.4f, 1.0f) * mag / 127.0f));
				break;
			case GgmlType::MXFP4: {
				const int base_exp = 128 + static_cast<int>(std::floor(
					std::log2(std::max(mag / 12.0f, 1e-6f))));
				const int e = std::clamp(base_exp - static_cast<int>(rng.below(4u)), 96, 134);
				blk[0] = static_cast<uint8_t>(e);
				break;
			}
			case GgmlType::NVFP4: {
				/* Valid finite UE4M3 sub-block scales (avoid 0x00 and NaN 0x7F). */
				const uint32_t lo = (mag <= 0.15f) ? 0x04u : 0x08u;
				const uint32_t hi = (mag <= 0.15f) ? 0x1Cu : 0x28u;
				for (uint32_t s = 0u; s < 4u; s++)
					blk[s] = static_cast<uint8_t>(lo + rng.below(hi - lo + 1u));
				break;
			}
			case GgmlType::Q2_K:
				write_u16_le(blk + 80, f32_to_f16(rng.uniform(0.3f, 1.0f) * mag / (15.0f * 3.0f)));
				write_u16_le(blk + 82, f32_to_f16(rng.uniform(0.05f, 0.4f) * mag / 15.0f));
				break;
			case GgmlType::Q3_K:
				write_u16_le(blk + 108, f32_to_f16(rng.uniform(0.3f, 1.0f) * mag / 128.0f));
				break;
			case GgmlType::Q4_K:
				write_u16_le(blk + 0, f32_to_f16(rng.uniform(0.3f, 1.0f) * mag / (63.0f * 15.0f)));
				write_u16_le(blk + 2, f32_to_f16(rng.uniform(0.05f, 0.4f) * mag / 63.0f));
				break;
			case GgmlType::Q5_K:
				write_u16_le(blk + 0, f32_to_f16(rng.uniform(0.3f, 1.0f) * mag / (63.0f * 31.0f)));
				write_u16_le(blk + 2, f32_to_f16(rng.uniform(0.05f, 0.4f) * mag / 63.0f));
				break;
			case GgmlType::Q6_K:
				/* int8 sub-block scales at [192,208): keep within [-32, 31]. */
				for (uint32_t s = 0u; s < 16u; s++)
					blk[192u + s] = static_cast<uint8_t>(static_cast<int8_t>(
						static_cast<int32_t>(rng.below(64u)) - 32));
				write_u16_le(blk + 208, f32_to_f16(rng.uniform(0.3f, 1.0f) * mag / 1024.0f));
				break;
			case GgmlType::IQ2_XXS:
			case GgmlType::IQ2_XS:
			case GgmlType::IQ2_S:
				write_u16_le(blk + 0, f32_to_f16(rng.uniform(0.3f, 1.0f) * mag / 300.0f));
				break;
			case GgmlType::IQ3_XXS:
				write_u16_le(blk + 0, f32_to_f16(rng.uniform(0.3f, 1.0f) * mag / 128.0f));
				break;
			case GgmlType::IQ3_S:
				write_u16_le(blk + 0, f32_to_f16(rng.uniform(0.3f, 1.0f) * mag / 512.0f));
				break;
			case GgmlType::IQ4_XS:
				write_u16_le(blk + 0, f32_to_f16(rng.uniform(0.3f, 1.0f) * mag / 4096.0f));
				break;
			case GgmlType::IQ1_S:
				write_u16_le(blk + 0, f32_to_f16(rng.uniform(0.3f, 1.0f) * mag / 18.0f));
				break;
			case GgmlType::IQ1_M: {
				const uint16_t d_u16 = f32_to_f16(rng.uniform(0.3f, 1.0f) * mag / 18.0f);
				for (uint32_t k = 0u; k < 4u; k++) {
					uint16_t sc = static_cast<uint16_t>(read_u16_le(blk + 48u + 2u * k) & 0x0FFFu);
					sc = static_cast<uint16_t>(sc | (((d_u16 >> (4u * k)) & 0x000Fu) << 12));
					write_u16_le(blk + 48u + 2u * k, sc);
				}
				break;
			}
			case GgmlType::TQ1_0:
				for (uint32_t i = 0u; i < 52u; i++)
					blk[i] = static_cast<uint8_t>(rng.below(243u));
				write_u16_le(blk + 52, f32_to_f16(rng.uniform(0.3f, 1.0f) * mag));
				break;
			case GgmlType::TQ2_0:
				for (uint32_t i = 0u; i < 64u; i++) {
					const uint32_t t0 = rng.below(3u);
					const uint32_t t1 = rng.below(3u);
					const uint32_t t2 = rng.below(3u);
					const uint32_t t3 = rng.below(3u);
					blk[i] = static_cast<uint8_t>(t0 | (t1 << 2) | (t2 << 4) | (t3 << 6));
				}
				write_u16_le(blk + 64, f32_to_f16(rng.uniform(0.3f, 1.0f) * mag));
				break;
			default:
				break;
			}
		}
	}
}

std::unique_ptr<HostWeight> make_ggml_weight(GgmlType t, uint32_t K, uint32_t R, uint64_t seed,
					     float mag, uint32_t gen_rows = 0u)
{
	auto w = std::make_unique<HostWeight>();
	w->name   = ggml_name(t);
	w->format = WeightFormat::GgmlBlock;
	w->type   = t;
	w->K = K;
	w->R = w->R_full = R;
	const size_t rb = ggml_row_nbytes(t, K);
	if (rb == 0u)
		return nullptr;
	w->bytes[0].resize(rb * R);
	SplitMix64 rng(seed);
	const uint32_t gr = (gen_rows == 0u || gen_rows >= R) ? R : gen_rows;
	fill_ggml_rows(t, K, gr, rng, mag, w->bytes[0].data());
	for (uint32_t r = gr; r < R; r++) /* perf: replicate generated rows */
		std::memcpy(w->bytes[0].data() + static_cast<size_t>(r) * rb,
			    w->bytes[0].data() + static_cast<size_t>(r % gr) * rb, rb);
	w->full.format       = WeightFormat::GgmlBlock;
	w->full.ggml_type    = t;
	w->full.n_planes     = 1u;
	w->full.materialized = true;
	wire_plane(*w, 0u, static_cast<uint32_t>(rb), w->bytes[0].size(), PlaneDtype::RawBlock,
		   PlaneLayout::RowMajor, 1u, 1u);
	return (finalize_view(*w) == 0) ? std::move(w) : nullptr;
}

std::unique_ptr<HostWeight> make_ggml_scaled_weight(GgmlType t, uint32_t K, uint32_t R, uint64_t seed,
						    float mag, float global_scale, const char *suffix = "_SCALED")
{
	auto w = make_ggml_weight(t, K, R, seed, mag);
	if (!w)
		return nullptr;
	w->name += suffix;
	w->bytes[1].resize(sizeof(float));
	std::memcpy(w->bytes[1].data(), &global_scale, sizeof(float));
	w->full.n_planes     = 2u;
	w->full.format_flags = kGgmlFlagHasGlobalScale;
	wire_plane(*w, 1u, 0u, 0u, PlaneDtype::F32, PlaneLayout::InputVec, 1u, 1u);
	return (finalize_view(*w) == 0) ? std::move(w) : nullptr;
}
/* GGML F32/F16/BF16 matrix from explicit float values (R x K row-major). */
std::unique_ptr<HostWeight> make_ggml_float_weight(GgmlType t, uint32_t K, uint32_t R,
						   const std::vector<float> &vals)
{
	auto w = std::make_unique<HostWeight>();
	w->name   = ggml_name(t);
	w->format = WeightFormat::GgmlBlock;
	w->type   = t;
	w->K = K;
	w->R = w->R_full = R;
	const size_t rb = ggml_row_nbytes(t, K);
	if (rb == 0u || vals.size() != static_cast<size_t>(K) * R)
		return nullptr;
	w->bytes[0].resize(rb * R);
	for (size_t i = 0u; i < vals.size(); i++) {
		uint8_t *p = w->bytes[0].data() + i * (rb / K);
		if (t == GgmlType::F32)
			std::memcpy(p, &vals[i], 4u);
		else
			write_u16_le(p, (t == GgmlType::F16) ? f32_to_f16(vals[i]) : f32_to_bf16(vals[i]));
	}
	w->full.format       = WeightFormat::GgmlBlock;
	w->full.ggml_type    = t;
	w->full.n_planes     = 1u;
	w->full.materialized = true;
	wire_plane(*w, 0u, static_cast<uint32_t>(rb), w->bytes[0].size(), PlaneDtype::RawBlock,
		   PlaneLayout::RowMajor, 1u, 1u);
	return (finalize_view(*w) == 0) ? std::move(w) : nullptr;
}

/* ---- MLX affine generators ------------------------------------------------ */

void write_plane_float(std::vector<uint8_t> &buf, size_t idx, PlaneDtype dt, float v)
{
	uint8_t *p = buf.data() + idx * plane_dtype_bytes(dt);
	if (dt == PlaneDtype::F32) {
		std::memcpy(p, &v, 4u);
	} else {
		write_u16_le(p, (dt == PlaneDtype::F16) ? f32_to_f16(v) : f32_to_bf16(v));
	}
}

struct MlxPlanes {
	std::vector<uint8_t> w, s, b;
	uint32_t w_rb = 0u, s_rb = 0u;
};

void gen_mlx_planes(uint32_t bits, uint32_t gs, PlaneDtype sdt, uint32_t K, uint32_t rows,
		    SplitMix64 &rng, float mag, uint32_t gen_rows, MlxPlanes &out)
{
	const uint32_t n_groups = K / gs;
	const size_t   eb       = plane_dtype_bytes(sdt);
	out.w_rb = (K >> 5) * bits * 4u;
	out.s_rb = static_cast<uint32_t>(n_groups * eb);
	out.w.resize(static_cast<size_t>(out.w_rb) * rows);
	out.s.resize(static_cast<size_t>(out.s_rb) * rows);
	out.b.resize(static_cast<size_t>(out.s_rb) * rows);
	const uint32_t gr = (gen_rows == 0u || gen_rows >= rows) ? rows : gen_rows;
	const float qmax = static_cast<float>((1u << bits) - 1u);
	rng.fill_bytes(out.w.data(), static_cast<size_t>(out.w_rb) * gr);
	for (uint32_t r = 0u; r < gr; r++) {
		for (uint32_t g = 0u; g < n_groups; g++) {
			const size_t idx = static_cast<size_t>(r) * n_groups + g;
			write_plane_float(out.s, idx, sdt, rng.uniform(0.4f, 1.0f) * mag / qmax);
			write_plane_float(out.b, idx, sdt, -rng.uniform(0.2f, 0.8f) * mag);
		}
	}
	for (uint32_t r = gr; r < rows; r++) {
		std::memcpy(out.w.data() + static_cast<size_t>(r) * out.w_rb,
			    out.w.data() + static_cast<size_t>(r % gr) * out.w_rb, out.w_rb);
		std::memcpy(out.s.data() + static_cast<size_t>(r) * out.s_rb,
			    out.s.data() + static_cast<size_t>(r % gr) * out.s_rb, out.s_rb);
		std::memcpy(out.b.data() + static_cast<size_t>(r) * out.s_rb,
			    out.b.data() + static_cast<size_t>(r % gr) * out.s_rb, out.s_rb);
	}
}

const char *plane_dtype_str(PlaneDtype dt)
{
	switch (dt) {
	case PlaneDtype::F32:  return "F32";
	case PlaneDtype::F16:  return "F16";
	case PlaneDtype::BF16: return "BF16";
	default:               return "?";
	}
}

std::unique_ptr<HostWeight> make_mlx_weight(uint32_t bits, uint32_t gs, PlaneDtype sdt, uint32_t K,
					    uint32_t R, uint64_t seed, float mag, uint32_t gen_rows = 0u)
{
	auto w = std::make_unique<HostWeight>();
	w->name   = str_printf("MLX_Q%u_G%u_%s", bits, gs, plane_dtype_str(sdt));
	w->format = WeightFormat::MlxAffine;
	w->K = K;
	w->R = w->R_full = R;
	SplitMix64 rng(seed);
	MlxPlanes mp;
	gen_mlx_planes(bits, gs, sdt, K, R, rng, mag, gen_rows, mp);
	w->bytes[0] = std::move(mp.w);
	w->bytes[1] = std::move(mp.s);
	w->bytes[2] = std::move(mp.b);
	w->full.format       = WeightFormat::MlxAffine;
	w->full.ggml_type    = GgmlType::Unknown;
	w->full.n_planes     = 3u;
	w->full.bits         = bits;
	w->full.group_size   = gs;
	w->full.materialized = true;
	wire_plane(*w, 0u, mp.w_rb, w->bytes[0].size(), PlaneDtype::U32, PlaneLayout::RowMajor, 1u, 1u);
	wire_plane(*w, 1u, mp.s_rb, w->bytes[1].size(), sdt, PlaneLayout::RowMajor, 1u, 1u);
	wire_plane(*w, 2u, mp.s_rb, w->bytes[2].size(), sdt, PlaneLayout::RowMajor, 1u, 1u);
	return (finalize_view(*w) == 0) ? std::move(w) : nullptr;
}

/* ---- FP8 (E4M3FN + float scales) generators ------------------------------ */

uint8_t random_fp8_code(SplitMix64 &rng)
{
	/* exponent field 0..8 -> |value| <= 3.75; never the NaN encodings. */
	const uint32_t s = rng.below(2u), e = rng.below(9u), m = rng.below(8u);
	return static_cast<uint8_t>((s << 7) | (e << 3) | m);
}

struct Fp8Planes {
	std::vector<uint8_t> w, s;
	uint32_t s_rb = 0u;
	uint64_t s_stride = 0u;
};

/* Number of float scales for `rows` x K under `layout`. */
size_t fp8_scale_count(PlaneLayout layout, uint32_t rows, uint32_t K, uint16_t tr, uint16_t tk)
{
	switch (layout) {
	case PlaneLayout::InputVec:  return 1u;
	case PlaneLayout::OutputVec: return rows;
	default: {
		const size_t sr = (static_cast<size_t>(rows) + tr - 1u) / tr;
		const size_t sk = (static_cast<size_t>(K) + tk - 1u) / tk;
		return sr * sk;
	}
	}
}

void gen_fp8_planes(PlaneLayout layout, PlaneDtype sdt, uint16_t tr, uint16_t tk, uint32_t K,
		    uint32_t rows, SplitMix64 &rng, float mag, uint32_t gen_rows, Fp8Planes &out)
{
	const size_t eb = plane_dtype_bytes(sdt);
	out.w.resize(static_cast<size_t>(rows) * K);
	const uint32_t gr = (gen_rows == 0u || gen_rows >= rows) ? rows : gen_rows;
	for (size_t i = 0u; i < static_cast<size_t>(gr) * K; i++)
		out.w[i] = random_fp8_code(rng);
	for (uint32_t r = gr; r < rows; r++)
		std::memcpy(out.w.data() + static_cast<size_t>(r) * K,
			    out.w.data() + static_cast<size_t>(r % gr) * K, K);
	const size_t n_sc = fp8_scale_count(layout, rows, K, tr, tk);
	out.s.resize(n_sc * eb);
	for (size_t i = 0u; i < n_sc; i++)
		write_plane_float(out.s, i, sdt, rng.uniform(0.3f, 1.0f) * mag / 3.75f);
	if (layout == PlaneLayout::Tiled2D) {
		const uint32_t sk = (K + tk - 1u) / tk;
		out.s_rb     = static_cast<uint32_t>(sk * eb);
		out.s_stride = out.s.size();
	} else {
		out.s_rb     = static_cast<uint32_t>(eb);
		out.s_stride = (layout == PlaneLayout::InputVec) ? 0u : out.s.size();
	}
}

const char *layout_str(PlaneLayout l)
{
	switch (l) {
	case PlaneLayout::Tiled2D:   return "T2D";
	case PlaneLayout::OutputVec: return "OutVec";
	case PlaneLayout::InputVec:  return "InVec";
	default:                     return "?";
	}
}

void wire_fp8(HostWeight &w, Fp8Planes &fp, PlaneLayout layout, PlaneDtype sdt, uint16_t tr, uint16_t tk)
{
	w.bytes[0] = std::move(fp.w);
	w.bytes[1] = std::move(fp.s);
	w.full.format       = WeightFormat::Fp8Block2D;
	w.full.ggml_type    = GgmlType::Unknown;
	w.full.n_planes     = 2u;
	w.full.bits         = 8u;
	w.full.group_size   = (layout == PlaneLayout::Tiled2D) ? tk : 0u;
	w.full.materialized = true;
	wire_plane(w, 0u, w.K, w.bytes[0].size(), PlaneDtype::F8E4M3, PlaneLayout::RowMajor, 1u, 1u);
	wire_plane(w, 1u, fp.s_rb, fp.s_stride, sdt, layout,
		   (layout == PlaneLayout::Tiled2D) ? tr : static_cast<uint16_t>(1u),
		   (layout == PlaneLayout::Tiled2D) ? tk : static_cast<uint16_t>(1u));
	w.scale_layout = layout;
	w.tile_r       = (layout == PlaneLayout::Tiled2D) ? tr : static_cast<uint16_t>(1u);
	w.tile_k       = (layout == PlaneLayout::Tiled2D) ? tk : static_cast<uint16_t>(1u);
}

/*
 * FP8 matrix of R GPU rows. With phase > 0 the oracle holds R + phase rows and the
 * GPU view is the slice [phase, phase + R): the scale plane then starts mid-tile
 * (tile_row_phase == phase).
 */
std::unique_ptr<HostWeight> make_fp8_weight(PlaneLayout layout, PlaneDtype sdt, uint16_t tr, uint16_t tk,
					    uint32_t phase, uint32_t K, uint32_t R, uint64_t seed,
					    float mag, uint32_t gen_rows = 0u)
{
	auto w = std::make_unique<HostWeight>();
	w->format  = WeightFormat::Fp8Block2D;
	w->K       = K;
	w->R       = R;
	w->row_off = phase;
	w->R_full  = R + phase;
	w->phase   = static_cast<uint16_t>(phase);
	SplitMix64 rng(seed);
	Fp8Planes fp;
	gen_fp8_planes(layout, sdt, tr, tk, K, w->R_full, rng, mag, gen_rows, fp);
	wire_fp8(*w, fp, layout, sdt, tr, tk);
	if (layout == PlaneLayout::Tiled2D)
		w->name = str_printf("FP8_%s[%u,%u]_%s%s", layout_str(layout), tr, tk, plane_dtype_str(sdt),
				     phase ? str_printf("_phase%u", phase).c_str() : "");
	else
		w->name = str_printf("FP8_%s_%s", layout_str(layout), plane_dtype_str(sdt));
	return (finalize_view(*w) == 0) ? std::move(w) : nullptr;
}

/* FP8 Tiled2D matrix from explicit E4M3 codes (R x K) and F32 tile scales ([sr x sk]). */
std::unique_ptr<HostWeight> make_fp8_code_weight(uint16_t tr, uint16_t tk, uint32_t K, uint32_t R,
						 const std::vector<uint8_t> &codes,
						 const std::vector<float> &tile_scales)
{
	auto w = std::make_unique<HostWeight>();
	w->format = WeightFormat::Fp8Block2D;
	w->K = K;
	w->R = w->R_full = R;
	if (codes.size() != static_cast<size_t>(K) * R ||
	    tile_scales.size() != fp8_scale_count(PlaneLayout::Tiled2D, R, K, tr, tk))
		return nullptr;
	Fp8Planes fp;
	fp.w = codes;
	fp.s.resize(tile_scales.size() * 4u);
	std::memcpy(fp.s.data(), tile_scales.data(), fp.s.size());
	fp.s_rb     = ((K + tk - 1u) / tk) * 4u;
	fp.s_stride = fp.s.size();
	wire_fp8(*w, fp, PlaneLayout::Tiled2D, PlaneDtype::F32, tr, tk);
	w->name = str_printf("FP8_T2D[%u,%u]", tr, tk);
	return (finalize_view(*w) == 0) ? std::move(w) : nullptr;
}

/* ---- EXL3 (circular trellis + suh / svh Hadamard vectors) generators ------ */

uint32_t ceil_128(uint32_t r)
{
	return (r + (kExl3HadamardDim - 1u)) & ~(kExl3HadamardDim - 1u);
}

const char *exl3_codebook_name(Exl3Codebook cb)
{
	switch (cb) {
	case Exl3Codebook::Inst3: return "3inst";
	case Exl3Codebook::Mcg:   return "mcg";
	case Exl3Codebook::Mul1:  return "mul1";
	}
	return "?";
}

/* Bits per weight from the halves count: "4" or "2.5". */
std::string exl3_bpw_str(uint32_t halves)
{
	return (halves & 1u) ? str_printf("%u.5", halves / 2u) : str_printf("%u", halves / 2u);
}

float plane_float_at(const std::vector<uint8_t> &buf, size_t idx, PlaneDtype dt)
{
	const uint8_t *p = buf.data() + idx * plane_dtype_bytes(dt);
	if (dt == PlaneDtype::F32) {
		float v = 0.0f;
		std::memcpy(&v, p, 4u);
		return v;
	}
	return (dt == PlaneDtype::F16) ? f16_to_f32(read_u16_le(p)) : bf16_to_f32(read_u16_le(p));
}

/* Row-major [R, K] dequantization through the production CPU block dequantizer. */
std::vector<float> exl3_dense_rows(const WeightBundle &wb, uint32_t K, uint32_t R)
{
	std::vector<float> W(static_cast<size_t>(R) * K);
	const uint32_t n_blk = static_cast<uint32_t>(wb.format_meta[1]) / kExl3HadamardDim;
	parallel_for(n_blk, [&](uint32_t b) {
		std::vector<float> blk(static_cast<size_t>(kExl3HadamardDim) * K);
		exl3_dequant_block_128(wb, b, K, blk.data());
		for (uint32_t c = 0u; c < kExl3HadamardDim; c++) {
			const uint32_t r = b * kExl3HadamardDim + c;
			if (r >= R)
				break;
			std::memcpy(W.data() + static_cast<size_t>(r) * K, blk.data() + static_cast<size_t>(c) * K,
				    static_cast<size_t>(K) * sizeof(float));
		}
	});
	return W;
}

/*
 * Random trellis words (every state is reachable) and +-[0.5, 1] * mag suh / svh vectors.
 * N_pad = ceil_128(R); R < N_pad makes svh a Tiled2D(128, 1) plane (OutputVec otherwise). `dense`
 * is only built on request: perf weights skip the (slow) CPU dequantization.
 */
std::unique_ptr<HostWeight> make_exl3_weight(uint32_t K, uint32_t R, uint32_t halves, Exl3Codebook cb,
					     PlaneDtype suh_dt, PlaneDtype svh_dt, uint64_t seed, float mag,
					     bool build_dense)
{
	if (K == 0u || (K % kExl3HadamardDim) != 0u || R == 0u || !exl3_halves_valid(halves, cb) ||
	    !plane_dtype_is_float(suh_dt) || !plane_dtype_is_float(svh_dt))
		return nullptr;
	const uint32_t n_pad  = ceil_128(R);
	const bool     padded = (n_pad != R);
	const uint64_t tb     = exl3_trellis_nbytes(K, n_pad, halves);
	if (tb == 0u)
		return nullptr;
	auto w = std::make_unique<HostWeight>();
	w->name = (suh_dt == svh_dt)
			  ? str_printf("EXL3_%s_%sbpw_%s", exl3_codebook_name(cb), exl3_bpw_str(halves).c_str(),
				       plane_dtype_str(suh_dt))
			  : str_printf("EXL3_%s_%sbpw_%s/%s", exl3_codebook_name(cb), exl3_bpw_str(halves).c_str(),
				       plane_dtype_str(suh_dt), plane_dtype_str(svh_dt));
	w->format = WeightFormat::Exl3;
	w->K = K;
	w->R = w->R_full = R;
	SplitMix64 rng(seed);
	w->bytes[0].resize(static_cast<size_t>(tb));
	rng.fill_bytes(w->bytes[0].data(), w->bytes[0].size());
	w->bytes[1].resize(static_cast<size_t>(K) * plane_dtype_bytes(suh_dt));
	w->bytes[2].resize(static_cast<size_t>(n_pad) * plane_dtype_bytes(svh_dt));
	w->suh_f.resize(K);
	w->svh_f.resize(n_pad);
	for (uint32_t i = 0u; i < K; i++) {
		const float sgn = rng.below(2u) ? -1.0f : 1.0f;
		write_plane_float(w->bytes[1], i, suh_dt, sgn * rng.uniform(0.5f * mag, mag));
		w->suh_f[i] = plane_float_at(w->bytes[1], i, suh_dt);
	}
	for (uint32_t i = 0u; i < n_pad; i++) {
		const float sgn = rng.below(2u) ? -1.0f : 1.0f;
		write_plane_float(w->bytes[2], i, svh_dt, sgn * rng.uniform(0.5f * mag, mag));
		w->svh_f[i] = plane_float_at(w->bytes[2], i, svh_dt);
	}
	WeightBundle &b  = w->full;
	b.format         = WeightFormat::Exl3;
	b.ggml_type      = GgmlType::Unknown;
	b.n_planes       = 3u;
	b.bits           = halves / 2u;
	b.group_size     = kExl3HadamardDim;
	b.format_flags   = static_cast<uint32_t>(cb) | ((halves & 1u) ? kExl3FlagHalfBit : 0u);
	b.format_meta[0] = halves;
	b.format_meta[1] = n_pad;
	b.materialized   = true;
	const uint32_t svh_eb = static_cast<uint32_t>(plane_dtype_bytes(svh_dt));
	wire_plane(*w, 0u, 0u, tb, PlaneDtype::I16, PlaneLayout::OpaqueBlob, static_cast<uint16_t>(kExl3TileDim),
		   static_cast<uint16_t>(kExl3TileDim));
	wire_plane(*w, 1u, 0u, w->bytes[1].size(), suh_dt, PlaneLayout::InputVec, 1u, 1u);
	wire_plane(*w, 2u, padded ? svh_eb * kExl3HadamardDim : svh_eb, w->bytes[2].size(), svh_dt,
		   padded ? PlaneLayout::Tiled2D : PlaneLayout::OutputVec,
		   padded ? static_cast<uint16_t>(kExl3HadamardDim) : static_cast<uint16_t>(1u), 1u);
	if (finalize_view(*w) != 0)
		return nullptr;
	if (build_dense)
		w->dense = exl3_dense_rows(w->full, K, R);
	return w;
}

/* True when the HIP native-FP8 WMMA kernel (fp8_fp8 with dynamic activation quantization)
 * is eligible: any non-Tiled2D scale layout, or Tiled2D with tile_k % 16 == 0 (matches
 * fp8_wmma_native_ok() in engine/hip_quant_ops.cpp; row scales are indexed per output row). */
bool hip_fp8_native_eligible(const HostWeight &w)
{
	if (w.format != WeightFormat::Fp8Block2D)
		return false;
	if (w.scale_layout != PlaneLayout::Tiled2D)
		return true;
	return (w.tile_k % 16u) == 0u;
}

/* -------------------------------------------------------------------------- */
/* CPU oracle (QuantCpuOps)                                                   */
/* -------------------------------------------------------------------------- */

struct Oracle {
	uint32_t rows = 0u, K = 0u, R = 0u;
	std::vector<float>  x;     /* rows x K activations */
	std::vector<float>  ref;   /* rows x R dot_row (no bias) */
	std::vector<double> cond;  /* rows x R sum_k |w_k x_k| (no bias) */
	std::vector<float>  xnorm; /* rows */
	std::vector<float>  wnorm; /* R */
	double self_check_worst = 0.0; /* max |dot_row - dequant.x| / cond */
	bool   self_check_ok    = true;
};

/*
 * EXL3 oracle. The production dot_row / dequant_row re-decode a whole 128-column block per call
 * (K * 128 trellis decodes), far too slow for a (rows x R) sweep. The reference is therefore the
 * production block dequantizer (HostWeight::dense) dotted in double precision, and a deterministic
 * (m, r) sample is cross-checked against exl3_cpu_ops().dot_row (including the last, padded rows).
 */
void compute_oracle_exl3(const HostWeight &w, const std::vector<float> &x, uint32_t rows, Oracle &o)
{
	const QuantCpuOps &ops = exl3_cpu_ops();
	o.rows = rows;
	o.K    = w.K;
	o.R    = w.R;
	o.x    = x;
	o.ref.assign(static_cast<size_t>(rows) * w.R, 0.0f);
	o.cond.assign(static_cast<size_t>(rows) * w.R, 0.0);
	o.xnorm.assign(rows, 0.0f);
	o.wnorm.assign(w.R, 0.0f);
	o.self_check_worst = 0.0;
	o.self_check_ok    = (w.dense.size() == static_cast<size_t>(w.R) * w.K && ops.dot_row != nullptr);
	if (!o.self_check_ok)
		return;
	for (uint32_t m = 0u; m < rows; m++) {
		double s = 0.0;
		for (uint32_t k = 0u; k < w.K; k++)
			s += static_cast<double>(x[static_cast<size_t>(m) * w.K + k]) *
			     static_cast<double>(x[static_cast<size_t>(m) * w.K + k]);
		o.xnorm[m] = static_cast<float>(std::sqrt(s));
	}
	parallel_for(w.R, [&](uint32_t r) {
		const float *wr = w.dense.data() + static_cast<size_t>(r) * w.K;
		double wn = 0.0;
		for (uint32_t k = 0u; k < w.K; k++)
			wn += static_cast<double>(wr[k]) * static_cast<double>(wr[k]);
		o.wnorm[r] = static_cast<float>(std::sqrt(wn));
		for (uint32_t m = 0u; m < rows; m++) {
			const float *xm = x.data() + static_cast<size_t>(m) * w.K;
			double dq = 0.0, cd = 0.0;
			for (uint32_t k = 0u; k < w.K; k++) {
				const double p = static_cast<double>(wr[k]) * static_cast<double>(xm[k]);
				dq += p;
				cd += std::fabs(p);
			}
			o.ref[static_cast<size_t>(m) * w.R + r]  = static_cast<float>(dq);
			o.cond[static_cast<size_t>(m) * w.R + r] = cd;
		}
	});
	std::vector<uint32_t> rs = {0u, w.R / 2u, w.R - 1u};
	if (w.R > kExl3HadamardDim)
		rs.push_back(kExl3HadamardDim);
	for (uint32_t m : {0u, rows / 2u, rows - 1u}) {
		for (uint32_t r : rs) {
			const size_t i  = static_cast<size_t>(m) * w.R + r;
			const float dot = ops.dot_row(w.full, r, x.data() + static_cast<size_t>(m) * w.K, w.K);
			const double dev = std::fabs(static_cast<double>(dot) - static_cast<double>(o.ref[i])) / (o.cond[i] + 1e-12);
			o.self_check_worst = std::max(o.self_check_worst, dev);
		}
	}
	o.self_check_ok = (o.self_check_worst <= 1e-4);
}

/*
 * ref[m][r] = QuantCpuOps::dot_row (the production CPU matvec). Independently, the row is
 * dequantized and dotted in double precision to produce the componentwise condition
 * scale cond[m][r] = sum_k |w_k x_k| and to cross-check dot_row itself.
 */
void compute_oracle(const HostWeight &w, const std::vector<float> &x, uint32_t rows, Oracle &o)
{
	if (w.format == WeightFormat::Exl3) {
		compute_oracle_exl3(w, x, rows, o);
		return;
	}
	const QuantCpuOps *ops = find_quant_cpu_ops(w.format);
	o.rows = rows;
	o.K    = w.K;
	o.R    = w.R;
	o.x    = x;
	o.ref.assign(static_cast<size_t>(rows) * w.R, 0.0f);
	o.cond.assign(static_cast<size_t>(rows) * w.R, 0.0);
	o.xnorm.assign(rows, 0.0f);
	o.wnorm.assign(w.R, 0.0f);
	o.self_check_worst = 0.0;
	o.self_check_ok    = (ops != nullptr && ops->dot_row != nullptr && ops->dequant_row != nullptr);
	if (!o.self_check_ok)
		return;
	for (uint32_t m = 0u; m < rows; m++) {
		double s = 0.0;
		for (uint32_t k = 0u; k < w.K; k++)
			s += static_cast<double>(x[static_cast<size_t>(m) * w.K + k]) *
			     static_cast<double>(x[static_cast<size_t>(m) * w.K + k]);
		o.xnorm[m] = static_cast<float>(std::sqrt(s));
	}
	std::vector<double> worst(w.R, 0.0);
	parallel_for(w.R, [&](uint32_t r) {
		std::vector<float> wr(w.K);
		const uint64_t row = static_cast<uint64_t>(w.row_off) + r;
		ops->dequant_row(w.full, row, w.K, wr.data());
		double wn = 0.0;
		for (uint32_t k = 0u; k < w.K; k++)
			wn += static_cast<double>(wr[k]) * static_cast<double>(wr[k]);
		o.wnorm[r] = static_cast<float>(std::sqrt(wn));
		for (uint32_t m = 0u; m < rows; m++) {
			const float *xm = x.data() + static_cast<size_t>(m) * w.K;
			const float dot = ops->dot_row(w.full, row, xm, w.K);
			double dq = 0.0, cd = 0.0;
			for (uint32_t k = 0u; k < w.K; k++) {
				const double p = static_cast<double>(wr[k]) * static_cast<double>(xm[k]);
				dq += p;
				cd += std::fabs(p);
			}
			o.ref[static_cast<size_t>(m) * w.R + r]  = dot;
			o.cond[static_cast<size_t>(m) * w.R + r] = cd;
			const double dev = std::fabs(static_cast<double>(dot) - dq) / (cd + 1e-12);
			worst[r] = std::max(worst[r], dev);
		}
	});
	for (double v : worst)
		o.self_check_worst = std::max(o.self_check_worst, v);
	o.self_check_ok = (o.self_check_worst <= 1e-4);
}

/* -------------------------------------------------------------------------- */
/* Error metrics and ceilings                                                 */
/* -------------------------------------------------------------------------- */

struct Tol {
	const char *name;
	bool   exact;         /* bit-for-bit equality */
	double max_rel_cond;  /* max |d| / (sum|w x| + |bias|) */
	double max_rel_rms;   /* max |d| / rms(ref); <= 0 disables */
	double max_abs_norm;  /* max |d| / (||x|| ||w|| + |bias|) */
	double min_cos;
};

Tol tol_scalar() { return Tol{"scalar", false, 1e-4, 1e-4, 1e-4, 0.999999}; }
Tol tol_mma() { return Tol{"mma(f16/bf16)", false, 5e-3, 0.0, 1e-2, 0.9999}; }
Tol tol_fp8_native() { return Tol{"mma(fp8_fp8)", false, 2.5e-2, 0.0, 1e-1, 0.9995}; }
Tol tol_exact() { return Tol{"exact", true, 0.0, 0.0, 0.0, 1.0}; }

/*
 * EXL3 ceilings. GEMV / Scalar: FP32 rotations + FP32 accumulation only (Metal measures
 * max_rel_cond ~1.5e-7). Matrix-core paths: the rotated activations H(x * suh) are rounded to FP16 once
 * (weights are exact FP16 codebook values; Metal measures max_rel_cond ~1.0e-4, simulated 5e-5 .. 9e-5);
 * the ceilings sit 4 - 10x above that and 2 - 3 orders of magnitude below the generic half-MMA bound, yet
 * run_exl3_calibration() proves they still reject every transpose / swizzle / dropped-tile / wrong-codebook /
 * missing-rotation fault.
 */
Tol tol_exl3_scalar() { return Tol{"exl3 gemv(fp32)", false, 1e-6, 1e-5, 5e-7, 0.99999999}; }
Tol tol_exl3_mma() { return Tol{"exl3 mma(f16 act)", false, 4e-4, 5e-3, 3e-4, 0.9999995}; }

struct ErrStats {
	uint32_t nonfinite = 0u;
	double   max_abs = 0.0, max_rel_cond = 0.0, max_rel_rms = 0.0, max_abs_norm = 0.0;
	double   rel_l2 = 0.0, cosine = 1.0;
	uint32_t worst_m = 0u, worst_r = 0u;
	float    worst_got = 0.0f, worst_ref = 0.0f;
	bool     pass = false;
	std::string why;
};

/*
 * Compare got[M x R] with ref[M x R] (+ bias[r]); cond/xnorm are per-row views of the
 * oracle (already offset), wnorm is per-output-row. NaN/Inf anywhere is a failure.
 */
ErrStats compare_dense(const float *got, const float *ref, const double *cond, const float *xnorm,
		       const float *wnorm, const float *bias, uint32_t M, uint32_t R, const Tol &tol)
{
	ErrStats st;
	double sum_ref2 = 0.0, sum_got2 = 0.0, sum_gr = 0.0, sum_d2 = 0.0;
	bool   located_nonfinite = false;
	double best_rc = -1.0;
	for (uint32_t m = 0u; m < M; m++) {
		for (uint32_t r = 0u; r < R; r++) {
			const size_t i = static_cast<size_t>(m) * R + r;
			const double b = bias ? static_cast<double>(bias[r]) : 0.0;
			const double e = static_cast<double>(ref[i]) + b;
			const double g = static_cast<double>(got[i]);
			if (!std::isfinite(got[i])) {
				st.nonfinite++;
				if (!located_nonfinite) {
					st.worst_m = m;
					st.worst_r = r;
					st.worst_got = got[i];
					st.worst_ref = static_cast<float>(e);
					located_nonfinite = true;
				}
				continue;
			}
			const double d  = std::fabs(g - e);
			const double cd = cond[i] + std::fabs(b);
			const double rc = d / (cd + 1e-30);
			const double an = d / (static_cast<double>(xnorm[m]) * wnorm[r] + std::fabs(b) + 1e-30);
			st.max_abs      = std::max(st.max_abs, d);
			st.max_abs_norm = std::max(st.max_abs_norm, an);
			st.max_rel_cond = std::max(st.max_rel_cond, rc);
			if (!located_nonfinite && rc > best_rc) {
				best_rc      = rc;
				st.worst_m   = m;
				st.worst_r   = r;
				st.worst_got = got[i];
				st.worst_ref = static_cast<float>(e);
			}
			sum_ref2 += e * e;
			sum_got2 += g * g;
			sum_gr   += g * e;
			sum_d2   += d * d;
		}
	}
	const double n = static_cast<double>(M) * R;
	const double rms_ref = std::sqrt(sum_ref2 / std::max(n, 1.0));
	st.max_rel_rms = st.max_abs / std::max(rms_ref, 1e-30);
	st.rel_l2      = std::sqrt(sum_d2) / std::max(std::sqrt(sum_ref2), 1e-30);
	if (sum_ref2 == 0.0 && sum_got2 == 0.0)
		st.cosine = 1.0;
	else
		st.cosine = sum_gr / std::max(std::sqrt(sum_ref2) * std::sqrt(sum_got2), 1e-30);

	std::string why;
	if (st.nonfinite != 0u)
		why += str_printf(" nonfinite=%u", st.nonfinite);
	if (tol.exact) {
		if (st.max_abs != 0.0)
			why += str_printf(" not-exact(max_abs=%.3g)", st.max_abs);
	} else {
		if (st.max_rel_cond > tol.max_rel_cond)
			why += str_printf(" max_rel=%.3e>%.1e", st.max_rel_cond, tol.max_rel_cond);
		if (tol.max_rel_rms > 0.0 && st.max_rel_rms > tol.max_rel_rms)
			why += str_printf(" max_rel_rms=%.3e>%.1e", st.max_rel_rms, tol.max_rel_rms);
		if (st.max_abs_norm > tol.max_abs_norm)
			why += str_printf(" max_abs_norm=%.3e>%.1e", st.max_abs_norm, tol.max_abs_norm);
		if (!(st.cosine >= tol.min_cos))
			why += str_printf(" cosine=%.7f<%.7f", st.cosine, tol.min_cos);
	}
	st.pass = why.empty();
	st.why  = why;
	return st;
}

} /* namespace */

namespace {

/* -------------------------------------------------------------------------- */
/* Gate calibration: simulated MMA numerics + injected faults (CPU only)      */
/* -------------------------------------------------------------------------- */

/* Dequantize the GPU view's logical rows of `w` into R x K floats (oracle rows). */
std::vector<float> dequant_all(const HostWeight &w)
{
	std::vector<float> out(static_cast<size_t>(w.R) * w.K);
	const QuantCpuOps *ops = find_quant_cpu_ops(w.format);
	for (uint32_t r = 0u; r < w.R; r++)
		ops->dequant_row(w.full, static_cast<uint64_t>(w.row_off) + r, w.K,
				 out.data() + static_cast<size_t>(r) * w.K);
	return out;
}

/*
 * out[m][r] = sum_{k < k_limit} wr(W[r][k]) * xr(x[m][k]) accumulated in double,
 * i.e. FP32-exact products with a single operand rounding per element, which is
 * how half / bfloat matrix-core GEMMs with FP32 accumulation behave.
 */
std::vector<float> simulate_mma(const std::vector<float> &W, uint32_t R, uint32_t K,
				const std::vector<float> &x, uint32_t M,
				float (*wr)(float), float (*xr)(float), uint32_t k_limit)
{
	std::vector<float> xs(x.size());
	for (size_t i = 0u; i < x.size(); i++)
		xs[i] = xr(x[i]);
	std::vector<float> out(static_cast<size_t>(M) * R);
	parallel_for(R, [&](uint32_t r) {
		std::vector<float> wrow(K);
		for (uint32_t k = 0u; k < K; k++)
			wrow[k] = wr(W[static_cast<size_t>(r) * K + k]);
		for (uint32_t m = 0u; m < M; m++) {
			double acc = 0.0;
			for (uint32_t k = 0u; k < k_limit; k++)
				acc += static_cast<double>(wrow[k]) * static_cast<double>(xs[static_cast<size_t>(m) * K + k]);
			out[static_cast<size_t>(m) * R + r] = static_cast<float>(acc);
		}
	});
	return out;
}

float round_identity(float v) { return v; }

/*
 * Native FP8 WMMA numerics: per (row, 128-wide K block) dynamic activation scale
 * s_x = amax / 448, x_hat = fp8(x / s_x) * s_x; weights are FP8 * scale (exact).
 */
std::vector<float> simulate_fp8_native(const std::vector<float> &W, uint32_t R, uint32_t K,
				       const std::vector<float> &x, uint32_t M)
{
	std::vector<float> xh(x.size());
	for (uint32_t m = 0u; m < M; m++) {
		for (uint32_t k0 = 0u; k0 < K; k0 += kFp8NativeBlock) {
			const uint32_t k1 = std::min(K, k0 + kFp8NativeBlock);
			float amax = 0.0f;
			for (uint32_t k = k0; k < k1; k++)
				amax = std::max(amax, std::fabs(x[static_cast<size_t>(m) * K + k]));
			const float sx  = amax / 448.0f;
			const float inv = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
			for (uint32_t k = k0; k < k1; k++)
				xh[static_cast<size_t>(m) * K + k] =
					fp8_round(x[static_cast<size_t>(m) * K + k] * inv) * sx;
		}
	}
	return simulate_mma(W, R, K, xh, M, round_identity, round_identity, K);
}

struct CalibCase {
	std::unique_ptr<HostWeight> w;
	const char *cls; /* "f16" | "bf16" | "fp8" */
};

/*
 * Verifies, on the CPU and before any GPU runs, that the per-path ceilings
 *   - accept correct numerics: scalar (FP32 only), half / bfloat MMA (operand
 *     rounding), native FP8 MMA (FP8 activation rounding), and
 *   - reject broken kernels: scalar ceiling vs FP16 numerics, plus injected
 *     transposes, lane / row swizzles, NaN, dropped K tile, missing bias,
 *     dropped output tile and unwritten (stale) tail rows.
 */
bool run_calibration()
{
	const uint32_t M = kMaxDenseM, R = 192u;
	std::vector<CalibCase> cases;
	cases.push_back({make_ggml_weight(GgmlType::Q4_K, 512u, R, 0xCA11B001ull, 0.3f), "f16"});
	cases.push_back({make_mlx_weight(4u, 64u, PlaneDtype::BF16, 384u, R, 0xCA11B002ull, 0.3f), "f16"});
	cases.push_back({make_ggml_weight(GgmlType::BF16, 384u, R, 0xCA11B003ull, 0.3f), "bf16"});
	cases.push_back({make_fp8_weight(PlaneLayout::Tiled2D, PlaneDtype::F32, 128u, 128u, 0u, 384u, R,
					 0xCA11B004ull, 0.3f), "fp8"});
	for (auto &c : cases) {
		if (!c.w) {
			rep_fail("calibration: failed to build synthetic weights");
			return false;
		}
	}

	bool   ok = true;
	double worst_ratio_accept = 0.0;
	std::string detail;
	uint32_t n_faults = 0u;
	for (auto &c : cases) {
		const HostWeight &w = *c.w;
		SplitMix64 rng(0xCA11B100ull + w.K);
		std::vector<float> x(static_cast<size_t>(M) * w.K), bias(R);
		for (float &v : x)
			v = rng.uniform(-1.0f, 1.0f);
		for (float &v : bias)
			v = rng.uniform(-1.0f, 1.0f);
		Oracle o;
		compute_oracle(w, x, M, o);
		if (!o.self_check_ok) {
			rep_fail("calibration: CPU oracle dot_row disagrees with dequant_row for %s (worst %.3e)",
				 w.name.c_str(), o.self_check_worst);
			return false;
		}
		const std::vector<float> W = dequant_all(w);

		/* (1) Correct numerics must pass their class ceiling. */
		std::vector<float> good;
		Tol tol = tol_mma();
		if (std::strcmp(c.cls, "f16") == 0) {
			good = simulate_mma(W, R, w.K, x, M, round_f16, round_f16, w.K);
		} else if (std::strcmp(c.cls, "bf16") == 0) {
			good = simulate_mma(W, R, w.K, x, M, round_bf16, round_bf16, w.K);
		} else {
			good = simulate_fp8_native(W, R, w.K, x, M);
			tol  = tol_fp8_native();
		}
		ErrStats st = compare_dense(good.data(), o.ref.data(), o.cond.data(), o.xnorm.data(),
					    o.wnorm.data(), nullptr, M, R, tol);
		const double ratio = st.max_rel_cond / tol.max_rel_cond;
		worst_ratio_accept = std::max(worst_ratio_accept, ratio);
		detail += str_printf(" %s:%s=%.1e/%.0e", w.name.c_str(), c.cls, st.max_rel_cond, tol.max_rel_cond);
		if (!st.pass) {
			rep_fail("calibration: correct %s numerics rejected on %s:%s (ceiling %s)",
				 c.cls, w.name.c_str(), st.why.c_str(), tol.name);
			ok = false;
		}

		/* (2) The scalar ceiling must reject FP16-class numerics (catches an accidental
		 *     half-precision scalar path) while accepting FP32 numerics. */
		if (std::strcmp(c.cls, "f16") == 0) {
			ErrStats s2 = compare_dense(good.data(), o.ref.data(), o.cond.data(), o.xnorm.data(),
						    o.wnorm.data(), nullptr, M, R, tol_scalar());
			n_faults++;
			if (s2.pass) {
				rep_fail("calibration: scalar ceiling failed to reject FP16 numerics on %s", w.name.c_str());
				ok = false;
			}
			ErrStats s3 = compare_dense(o.ref.data(), o.ref.data(), o.cond.data(), o.xnorm.data(),
						    o.wnorm.data(), nullptr, M, R, tol_scalar());
			if (!s3.pass) {
				rep_fail("calibration: scalar ceiling rejected exact FP32 numerics on %s", w.name.c_str());
				ok = false;
			}
		}

		/* (3) Injected faults on the correct output (with bias) must all be rejected. */
		if (std::strcmp(c.cls, "fp8") != 0) {
			std::vector<float> with_bias(good);
			for (uint32_t m = 0u; m < M; m++)
				for (uint32_t r = 0u; r < R; r++)
					with_bias[static_cast<size_t>(m) * R + r] += bias[r];
			auto expect_reject = [&](const char *what, const std::vector<float> &bad, const float *b) {
				n_faults++;
				ErrStats f = compare_dense(bad.data(), o.ref.data(), o.cond.data(), o.xnorm.data(),
							   o.wnorm.data(), b, M, R, tol_mma());
				if (f.pass) {
					rep_fail("calibration: injected fault '%s' was NOT rejected on %s", what, w.name.c_str());
					ok = false;
				}
			};
			ErrStats base = compare_dense(with_bias.data(), o.ref.data(), o.cond.data(), o.xnorm.data(),
						      o.wnorm.data(), bias.data(), M, R, tol_mma());
			if (!base.pass) {
				rep_fail("calibration: correct biased numerics rejected on %s:%s", w.name.c_str(), base.why.c_str());
				ok = false;
			}
			std::vector<float> bad(with_bias);
			for (uint32_t m = 0u; m < M; m++)
				for (uint32_t r = 0u; r < R; r++)
					bad[static_cast<size_t>(m) * R + r] =
						with_bias[static_cast<size_t>(r % M) * R + (m % R)];
			expect_reject("transposed output", bad, bias.data());
			for (uint32_t m = 0u; m < M; m++)
				for (uint32_t r = 0u; r < R; r++)
					bad[static_cast<size_t>(m) * R + r] =
						with_bias[static_cast<size_t>(m) * R + ((r ^ 1u) < R ? (r ^ 1u) : r)];
			expect_reject("adjacent-column lane swizzle", bad, bias.data());
			for (uint32_t m = 0u; m < M; m++)
				for (uint32_t r = 0u; r < R; r++)
					bad[static_cast<size_t>(m) * R + r] =
						with_bias[static_cast<size_t>((m ^ 1u) < M ? (m ^ 1u) : m) * R + r];
			expect_reject("adjacent-row lane swizzle", bad, bias.data());
			bad = with_bias;
			bad[17u * R + 5u] = std::numeric_limits<float>::quiet_NaN();
			expect_reject("NaN element", bad, bias.data());
			expect_reject("missing bias", good, bias.data());
			bad = with_bias;
			for (uint32_t m = 0u; m < M; m++)
				for (uint32_t r = R - 44u; r < R; r++)
					bad[static_cast<size_t>(m) * R + r] = 0.0f;
			expect_reject("dropped output tile", bad, bias.data());
			bad = with_bias;
			for (uint32_t m = M - 7u; m < M; m++)
				for (uint32_t r = 0u; r < R; r++)
					bad[static_cast<size_t>(m) * R + r] = kYSentinel;
			expect_reject("unwritten tail rows", bad, bias.data());
			std::vector<float> short_k = simulate_mma(W, R, w.K, x, M,
								  std::strcmp(c.cls, "bf16") == 0 ? round_bf16 : round_f16,
								  std::strcmp(c.cls, "bf16") == 0 ? round_bf16 : round_f16,
								  w.K - 32u);
			for (uint32_t m = 0u; m < M; m++)
				for (uint32_t r = 0u; r < R; r++)
					short_k[static_cast<size_t>(m) * R + r] += bias[r];
			expect_reject("dropped trailing K tile", short_k, bias.data());
		}
	}
	if (ok) {
		rep_pass("gate calibration: simulated f16/bf16/fp8_fp8 MMA numerics within ceilings "
			 "(worst %.0f%% of ceiling:%s); scalar ceiling rejects FP16 numerics; "
			 "%u injected faults rejected",
			 worst_ratio_accept * 100.0, detail.c_str(), n_faults);
	}
	return ok;
}

/*
 * EXL3 numerics model. The kernels compute y = sv * (H_N-mixed sum_k xr_k Wq[k, :]) with
 * xr = H_K(x * suh) per 128-wide chunk; because H_N and the sum commute, that equals
 * sv * sum_k xr_k Vr[k, r] with Vr = H_K(W[r, :] / (sv_r suh)) per chunk, recovered here from the
 * dequantized oracle weights. The knobs inject the numerics of correct kernels (FP16 rounding of xr)
 * and of broken ones (missing suh / H_K / sv, dropped K chunk).
 */
struct Exl3Sim {
	bool     round_act_f16 = true; /* matrix-core path: xr rounded to FP16 */
	bool     use_suh       = true;
	bool     use_hk        = true;
	bool     use_sv        = true;
	uint32_t k_chunks      = 0u; /* 0: every 128-wide K chunk */
};

std::vector<float> simulate_exl3(const HostWeight &w, const std::vector<float> &x, uint32_t M, const Exl3Sim &s)
{
	const uint32_t K = w.K, R = w.R, nk = K / kExl3HadamardDim;
	const uint32_t k_end = ((s.k_chunks == 0u) ? nk : s.k_chunks) * kExl3HadamardDim;
	std::vector<float> vr(static_cast<size_t>(R) * K);
	parallel_for(R, [&](uint32_t r) {
		float t[kExl3HadamardDim];
		for (uint32_t kc = 0u; kc < nk; kc++) {
			const size_t base = static_cast<size_t>(r) * K + static_cast<size_t>(kc) * kExl3HadamardDim;
			for (uint32_t i = 0u; i < kExl3HadamardDim; i++)
				t[i] = w.dense[base + i] / (w.svh_f[r] * w.suh_f[kc * kExl3HadamardDim + i]);
			exl3_fwht_128(t);
			std::memcpy(vr.data() + base, t, sizeof(t));
		}
	});
	std::vector<float> xr(static_cast<size_t>(M) * K);
	for (uint32_t m = 0u; m < M; m++) {
		for (uint32_t kc = 0u; kc < nk; kc++) {
			float t[kExl3HadamardDim];
			const size_t base = static_cast<size_t>(m) * K + static_cast<size_t>(kc) * kExl3HadamardDim;
			for (uint32_t i = 0u; i < kExl3HadamardDim; i++)
				t[i] = x[base + i] * (s.use_suh ? w.suh_f[kc * kExl3HadamardDim + i] : 1.0f);
			if (s.use_hk)
				exl3_fwht_128(t);
			for (uint32_t i = 0u; i < kExl3HadamardDim; i++)
				xr[base + i] = s.round_act_f16 ? round_f16(t[i]) : t[i];
		}
	}
	std::vector<float> out(static_cast<size_t>(M) * R);
	parallel_for(R, [&](uint32_t r) {
		const float *vrr = vr.data() + static_cast<size_t>(r) * K;
		for (uint32_t m = 0u; m < M; m++) {
			const float *xm = xr.data() + static_cast<size_t>(m) * K;
			double acc = 0.0;
			for (uint32_t k = 0u; k < k_end; k++)
				acc += static_cast<double>(xm[k]) * static_cast<double>(vrr[k]);
			out[static_cast<size_t>(m) * R + r] = static_cast<float>(acc * (s.use_sv ? w.svh_f[r] : 1.0f));
		}
	});
	return out;
}

/*
 * CPU-only EXL3 gate calibration: the ceilings must accept the simulated numerics of correct kernels
 * (FP32 GEMV, FP16-rotated-activation matrix cores), the scalar ceiling must reject the FP16 numerics,
 * and the matrix-core ceiling must reject transposes / swizzles / NaN / dropped tiles / missing bias and
 * the EXL3-specific faults (wrong codebook, missing suh / svh / K Hadamard, dropped K chunk).
 */
bool run_exl3_calibration()
{
	struct Cal {
		uint32_t     K, R, halves;
		Exl3Codebook cb;
		PlaneDtype   dt;
	};
	static const Cal cals[] = {
		{512u, 384u, 8u, Exl3Codebook::Mcg,   PlaneDtype::F16},
		{256u, 200u, 5u, Exl3Codebook::Mul1,  PlaneDtype::BF16},
		{384u, 256u, 6u, Exl3Codebook::Inst3, PlaneDtype::F32},
	};
	const uint32_t M = kMaxDenseM;
	bool ok = true;
	uint32_t n_faults = 0u;
	double worst_mma = 0.0, worst_scalar = 0.0;
	std::string detail;
	for (const Cal &c : cals) {
		const uint64_t seed = 0xCA11E300ull + c.K + c.R;
		auto w = make_exl3_weight(c.K, c.R, c.halves, c.cb, c.dt, c.dt, seed, 0.45f, true);
		if (!w) {
			rep_fail("calibration: failed to build synthetic EXL3 weights");
			return false;
		}
		const uint32_t R = c.R;
		SplitMix64 rng(seed ^ 0x5851F42D4C957F2Dull);
		std::vector<float> x(static_cast<size_t>(M) * c.K), bias(R);
		for (float &v : x)
			v = rng.uniform(-1.0f, 1.0f);
		for (float &v : bias)
			v = rng.uniform(-1.0f, 1.0f);
		Oracle o;
		compute_oracle(*w, x, M, o);
		if (!o.self_check_ok) {
			rep_fail("calibration: EXL3 CPU oracle dot_row disagrees with the block dequantizer for %s (worst %.3e)",
				 w->name.c_str(), o.self_check_worst);
			return false;
		}
		const Tol mma = tol_exl3_mma(), scal = tol_exl3_scalar();
		auto cmp = [&](const std::vector<float> &got, const float *b, const Tol &t) {
			return compare_dense(got.data(), o.ref.data(), o.cond.data(), o.xnorm.data(), o.wnorm.data(), b,
					     M, R, t);
		};
		auto biased = [&](std::vector<float> v) {
			for (uint32_t m = 0u; m < M; m++)
				for (uint32_t r = 0u; r < R; r++)
					v[static_cast<size_t>(m) * R + r] += bias[r];
			return v;
		};

		/* (1) correct numerics pass their path ceiling. */
		Exl3Sim fp32;
		fp32.round_act_f16 = false;
		const std::vector<float> g32 = simulate_exl3(*w, x, M, fp32);
		const std::vector<float> g16 = simulate_exl3(*w, x, M, Exl3Sim{});
		const ErrStats s32 = cmp(g32, nullptr, scal);
		const ErrStats s16 = cmp(g16, nullptr, mma);
		worst_scalar = std::max(worst_scalar, s32.max_rel_cond / scal.max_rel_cond);
		worst_mma    = std::max(worst_mma, s16.max_rel_cond / mma.max_rel_cond);
		detail += str_printf(" %s:fp32=%.1e/%.0e,f16=%.1e/%.0e", w->name.c_str(), s32.max_rel_cond,
				     scal.max_rel_cond, s16.max_rel_cond, mma.max_rel_cond);
		if (!s32.pass) {
			rep_fail("calibration: correct FP32 EXL3 numerics rejected on %s:%s (ceiling %s)", w->name.c_str(),
				 s32.why.c_str(), scal.name);
			ok = false;
		}
		if (!s16.pass) {
			rep_fail("calibration: correct FP16-activation EXL3 numerics rejected on %s:%s (ceiling %s)",
				 w->name.c_str(), s16.why.c_str(), mma.name);
			ok = false;
		}

		/* (2) the scalar ceiling rejects FP16 activation rounding (an accidental half GEMV). */
		n_faults++;
		if (cmp(g16, nullptr, scal).pass) {
			rep_fail("calibration: EXL3 scalar ceiling failed to reject FP16-activation numerics on %s",
				 w->name.c_str());
			ok = false;
		}

		/* (3) injected faults on the correct (biased) output must be rejected by the matrix-core ceiling. */
		const std::vector<float> with_bias = biased(g16);
		if (!cmp(with_bias, bias.data(), mma).pass) {
			rep_fail("calibration: correct biased EXL3 numerics rejected on %s", w->name.c_str());
			ok = false;
		}
		auto expect_reject = [&](const char *what, const std::vector<float> &bad, const float *b) {
			n_faults++;
			if (cmp(bad, b, mma).pass) {
				rep_fail("calibration: injected EXL3 fault '%s' was NOT rejected on %s", what, w->name.c_str());
				ok = false;
			}
		};
		std::vector<float> bad(with_bias);
		for (uint32_t m = 0u; m < M; m++)
			for (uint32_t r = 0u; r < R; r++)
				bad[static_cast<size_t>(m) * R + r] = with_bias[static_cast<size_t>(r % M) * R + (m % R)];
		expect_reject("transposed output", bad, bias.data());
		for (uint32_t m = 0u; m < M; m++)
			for (uint32_t r = 0u; r < R; r++)
				bad[static_cast<size_t>(m) * R + r] =
					with_bias[static_cast<size_t>(m) * R + ((r ^ 1u) < R ? (r ^ 1u) : r)];
		expect_reject("adjacent-column lane swizzle", bad, bias.data());
		for (uint32_t m = 0u; m < M; m++)
			for (uint32_t r = 0u; r < R; r++)
				bad[static_cast<size_t>(m) * R + r] =
					with_bias[static_cast<size_t>((m ^ 1u) < M ? (m ^ 1u) : m) * R + r];
		expect_reject("adjacent-row lane swizzle", bad, bias.data());
		bad = with_bias;
		bad[17u * R + 5u] = std::numeric_limits<float>::quiet_NaN();
		expect_reject("NaN element", bad, bias.data());
		expect_reject("missing bias", g16, bias.data());
		bad = with_bias;
		for (uint32_t m = 0u; m < M; m++)
			for (uint32_t r = R - 44u; r < R; r++)
				bad[static_cast<size_t>(m) * R + r] = 0.0f;
		expect_reject("dropped output tile", bad, bias.data());
		bad = with_bias;
		for (uint32_t m = M - 7u; m < M; m++)
			for (uint32_t r = 0u; r < R; r++)
				bad[static_cast<size_t>(m) * R + r] = kYSentinel;
		expect_reject("unwritten tail rows", bad, bias.data());
		Exl3Sim f;
		f = Exl3Sim{};
		f.k_chunks = c.K / kExl3HadamardDim - 1u;
		expect_reject("dropped trailing K chunk", biased(simulate_exl3(*w, x, M, f)), bias.data());
		f = Exl3Sim{};
		f.use_suh = false;
		expect_reject("missing suh sign vector", biased(simulate_exl3(*w, x, M, f)), bias.data());
		f = Exl3Sim{};
		f.use_hk = false;
		expect_reject("missing K Hadamard rotation", biased(simulate_exl3(*w, x, M, f)), bias.data());
		f = Exl3Sim{};
		f.use_sv = false;
		expect_reject("missing svh output scale", biased(simulate_exl3(*w, x, M, f)), bias.data());
		if ((c.halves & 1u) == 0u) {
			/* identical trellis words and vectors (same seed), different procedural codebook */
			const Exl3Codebook alt = (c.cb == Exl3Codebook::Inst3) ? Exl3Codebook::Mcg : Exl3Codebook::Inst3;
			auto w2 = make_exl3_weight(c.K, c.R, c.halves, alt, c.dt, c.dt, seed, 0.45f, true);
			if (!w2) {
				rep_fail("calibration: failed to build the wrong-codebook EXL3 weight");
				return false;
			}
			expect_reject("wrong codebook", biased(simulate_exl3(*w2, x, M, Exl3Sim{})), bias.data());
		}
	}
	if (ok) {
		rep_pass("gate calibration (EXL3): simulated FP32 / FP16-activation Hadamard numerics within ceilings "
			 "(worst %.0f%% / %.0f%% of ceiling:%s); scalar ceiling rejects FP16-activation numerics; "
			 "%u injected faults rejected",
			 worst_scalar * 100.0, worst_mma * 100.0, detail.c_str(), n_faults);
	}
	return ok;
}

} /* namespace */

namespace {

/* -------------------------------------------------------------------------- */
/* Backend abstraction for direct kernel dispatch                             */
/* -------------------------------------------------------------------------- */

struct DevWeight {
	virtual ~DevWeight() = default;
};

struct DevBuf {
	virtual ~DevBuf() = default;
	size_t n = 0u; /* float count */
};

class GpuBackendOps {
public:
	virtual ~GpuBackendOps() = default;

	virtual const char *name() const = 0;
	virtual bool        is_hip() const { return false; }
	virtual std::string device_name() const = 0;
	virtual std::string describe() const = 0;

	/* Statically known unavailability of a matrix-core path (no kernel probe needed). */
	virtual bool path_statically_unavailable(MatmulPath p, std::string &reason) const = 0;

	virtual std::unique_ptr<DevWeight> upload_weight(const HostWeight &w) = 0;
	virtual std::unique_ptr<DevBuf>    upload_f32(const float *v, size_t n) = 0;
	virtual int                        download_f32(const DevBuf &b, float *out, size_t n) = 0;

	/*
	 * y[M x R] = x[x_off .. x_off + M*K) . W^T (+ bias). Returns 0, -ENOTSUP when the
	 * path is unavailable, or another negative errno. gpu_ms (optional) receives the
	 * device execution time of the dispatch.
	 */
	virtual int matmul(const DevWeight &w, const DevBuf &x, size_t x_off_floats, uint32_t M,
			   const DevBuf *bias, DevBuf &y, MatmulPath path, double *gpu_ms) = 0;

	virtual std::unique_ptr<ComputeBackend> make_backend() = 0;

	/* Direct Inkling 2 SiTU fused gate+up MoE dispatch (scalar or grouped matrix-core). */
	virtual int moe_gate_up_situ_dispatch(GgmlType t, uint32_t d_model, uint32_t d_ff_exp,
					      uint32_t n_experts, uint32_t exp_start, uint32_t exp_end,
					      const uint8_t *weight_bytes, size_t weight_nbytes,
					      const std::vector<float> &x,
					      const std::vector<float> &gscale,
					      const std::vector<int32_t> &expert_ids,
					      uint32_t n_tokens, uint32_t top_k,
					      float beta, float linear_beta,
					      MatmulPath path,
					      std::vector<float> &out_act) = 0;

	/* Direct registry dispatch of a tiny matmul on `p`: 0, -ENOTSUP, or another negative errno. */
	int probe_registry(MatmulPath p)
	{
		auto w = make_ggml_weight(GgmlType::F32, 64u, 32u, 0x9B0BEull, 0.3f);
		if (!w)
			return -EINVAL;
		auto dw = upload_weight(*w);
		if (!dw)
			return -EINVAL;
		std::vector<float> x(8u * 64u, 0.25f);
		std::vector<float> y(8u * 32u + 16u, 0.0f);
		auto xb = upload_f32(x.data(), x.size());
		auto yb = upload_f32(y.data(), y.size());
		if (!xb || !yb)
			return -ENOMEM;
		return matmul(*dw, *xb, 0u, 8u, nullptr, *yb, p, nullptr);
	}

	struct PathStatus {
		enum class State { Available, Unavailable, Error };
		State       state = State::Unavailable;
		std::string reason;
	};

	/*
	 * A matrix-core path counts as available only when both layers accept it: the quant
	 * registry dispatches it (direct kernel layer) and the ComputeBackend takes it through
	 * set_matmul_path (end-to-end layer). A registry that silently falls back to the scalar
	 * kernels for a path it does not implement is therefore never reported as wmma/mpp.
	 */
	PathStatus path_status(MatmulPath p)
	{
		PathStatus ps;
		if (p == MatmulPath::Scalar || p == MatmulPath::Auto) {
			ps.state = PathStatus::State::Available;
			return ps;
		}
		if (path_statically_unavailable(p, ps.reason))
			return ps;
		const int rc = probe_registry(p);
		if (rc == -ENOTSUP) {
			ps.reason = "quant registry returns -ENOTSUP (no matrix-core kernels in the loaded library)";
			return ps;
		}
		if (rc != 0) {
			ps.state  = PathStatus::State::Error;
			ps.reason = str_printf("registry probe dispatch failed: rc=%d", rc);
			return ps;
		}
		auto bk = make_backend();
		if (!bk) {
			ps.state  = PathStatus::State::Error;
			ps.reason = "compute backend creation failed";
			return ps;
		}
		const int src = bk->set_matmul_path(p);
		if (src == -ENOTSUP) {
			ps.reason = "ComputeBackend::set_matmul_path returns -ENOTSUP (not yet implemented)";
			return ps;
		}
		if (src != 0) {
			ps.state  = PathStatus::State::Error;
			ps.reason = str_printf("ComputeBackend::set_matmul_path failed: rc=%d", src);
			return ps;
		}
		ps.state = PathStatus::State::Available;
		return ps;
	}
};

/* -------------------------------------------------------------------------- */
/* Metal                                                                      */
/* -------------------------------------------------------------------------- */

struct MetalDevWeight final : DevWeight {
	MetalWeight mw;
	~MetalDevWeight() override { mw.release(); }
};

struct MetalDevBuf final : DevBuf {
	id<MTLBuffer> buf = nil;
	~MetalDevBuf() override
	{
		if (buf != nil)
			[buf release];
	}
};

class MetalOps final : public GpuBackendOps {
public:
	MetalOps() = default;
	~MetalOps() override { shutdown(); }

	bool init(std::string &err)
	{
		dev_ = MTLCreateSystemDefaultDevice();
		if (dev_ == nil) {
			err = "no Metal device available";
			return false;
		}
		queue_ = [dev_ newCommandQueue];
		if (queue_ == nil) {
			err = "newCommandQueue failed";
			return false;
		}
		const char *nm = [[dev_ name] UTF8String];
		dev_name_ = nm ? nm : "Apple GPU";

		if (!load_base_library(err))
			return false;
		load_metal4_library();

		int rc = reg_.init_pipelines(dev_, lib_, lib4_);
		if (rc != 0 && lib4_ != nil) {
			std::fprintf(stderr, "kernel_gate: Metal 4 companion library rejected (rc=%d); "
					     "falling back to Metal 3.1 only\n", rc);
			[lib4_ release];
			lib4_      = nil;
			lib4_desc_ = "rejected";
			rc         = reg_.init_pipelines(dev_, lib_, nil);
		}
		if (rc != 0) {
			err = str_printf("MetalQuantRegistry::init_pipelines failed (%d)", rc);
			return false;
		}
		has_mpp_ = reg_.has_metal4_mpp();
		dummy_   = [dev_ newBufferWithLength:64u options:MTLResourceStorageModeShared];
		return dummy_ != nil;
	}

	const char *name() const override { return "metal"; }
	std::string device_name() const override { return dev_name_; }
	std::string describe() const override
	{
		return "base=" + lib_desc_ + " metal4=" + (lib4_desc_.empty() ? "none" : lib4_desc_);
	}
	bool has_mpp() const { return has_mpp_; }

	bool path_statically_unavailable(MatmulPath p, std::string &reason) const override
	{
		if (p == MatmulPath::Mpp && !has_mpp_) {
			reason = "metal4_ops.metallib / Apple10 unavailable";
			return true;
		}
		return false;
	}

	std::unique_ptr<DevWeight> upload_weight(const HostWeight &w) override
	{
		auto d = std::make_unique<MetalDevWeight>();
		MetalWeight &mw = d->mw;
		mw.format       = w.view.format;
		mw.type         = (w.view.format == WeightFormat::GgmlBlock) ? w.view.ggml_type : GgmlType::Unknown;
		mw.n_planes     = w.view.n_planes;
		mw.bits         = w.view.bits;
		mw.group_size   = w.view.group_size;
		mw.format_flags = w.view.format_flags;
		mw.format_meta[0] = w.view.format_meta[0];
		mw.format_meta[1] = w.view.format_meta[1];
		mw.K            = w.K;
		mw.R            = w.R;
		for (uint32_t p = 0u; p < w.view.n_planes; p++) {
			const WeightPlane &pl = w.view.planes[p];
			uint64_t total = 0u;
			if (weight_plane_byte_span(pl, w.R, false, total) != 0 || total == 0u)
				return nullptr;
			mw.bufs[p] = [dev_ newBufferWithBytes:pl.data
						       length:static_cast<NSUInteger>(total)
						      options:MTLResourceStorageModeShared];
			if (mw.bufs[p] == nil)
				return nullptr;
			mw.plane_dtypes[p]   = pl.dtype;
			mw.plane_layouts[p]  = pl.layout;
			mw.row_bytes[p]      = pl.row_bytes;
			mw.plane_bytes[p]    = static_cast<size_t>(total);
			mw.tile_r[p]         = pl.tile_r;
			mw.tile_k[p]         = pl.tile_k;
			mw.tile_row_phase[p] = pl.tile_row_phase;
		}
		if (!reg_.supports_weight(mw)) {
			std::fprintf(stderr, "kernel_gate: MetalQuantRegistry rejected weight %s\n", w.name.c_str());
			return nullptr;
		}
		return d;
	}

	std::unique_ptr<DevBuf> upload_f32(const float *v, size_t n) override
	{
		auto b = std::make_unique<MetalDevBuf>();
		b->n   = n;
		b->buf = [dev_ newBufferWithBytes:v
					   length:static_cast<NSUInteger>(std::max<size_t>(n, 1u) * sizeof(float))
					  options:MTLResourceStorageModeShared];
		if (b->buf == nil)
			return nullptr;
		return b;
	}

	int download_f32(const DevBuf &b, float *out, size_t n) override
	{
		const auto &mb = static_cast<const MetalDevBuf &>(b);
		if (n > mb.n)
			return -EINVAL;
		std::memcpy(out, [mb.buf contents], n * sizeof(float));
		return 0;
	}

	int matmul(const DevWeight &w, const DevBuf &x, size_t x_off_floats, uint32_t M,
		   const DevBuf *bias, DevBuf &y, MatmulPath path, double *gpu_ms) override
	{
		const MetalWeight &mw = static_cast<const MetalDevWeight &>(w).mw;
		id<MTLBuffer> xb = static_cast<const MetalDevBuf &>(x).buf;
		id<MTLBuffer> yb = static_cast<MetalDevBuf &>(y).buf;
		id<MTLBuffer> bb = bias ? static_cast<const MetalDevBuf *>(bias)->buf : nil;
		int rc = 0;
		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			rc = reg_.encode_matmul(enc, xb, x_off_floats * sizeof(float), M, mw, bb, dummy_, yb, path);
			[enc endEncoding];
			[cb commit];
			[cb waitUntilCompleted];
			if ([cb status] != MTLCommandBufferStatusCompleted) {
				NSError *err = [cb error];
				std::fprintf(stderr, "kernel_gate: Metal command buffer failed: %s\n",
					     err ? [[err localizedDescription] UTF8String] : "unknown error");
				return -EIO;
			}
			if (gpu_ms)
				*gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
		}
		return rc;
	}

	std::unique_ptr<ComputeBackend> make_backend() override { return create_metal_backend(nullptr); }

	int moe_gate_up_situ_dispatch(GgmlType t, uint32_t d_model, uint32_t d_ff_exp,
				      uint32_t n_experts, uint32_t exp_start, uint32_t exp_end,
				      const uint8_t *weight_bytes, size_t weight_nbytes,
				      const std::vector<float> &x,
				      const std::vector<float> &gscale,
				      const std::vector<int32_t> &expert_ids,
				      uint32_t n_tokens, uint32_t top_k,
				      float beta, float linear_beta,
				      MatmulPath path,
				      std::vector<float> &out_act) override
	{
		if (exp_end <= exp_start || exp_end > n_experts || gscale.size() < exp_end ||
		    x.size() < static_cast<size_t>(n_tokens) * d_model ||
		    expert_ids.size() < static_cast<size_t>(n_tokens) * top_k ||
		    out_act.size() < static_cast<size_t>(n_tokens) * top_k * d_ff_exp)
			return -EINVAL;
		const size_t rb   = ggml_row_nbytes(t, d_model);
		const size_t estr = rb * (2u * d_ff_exp);
		if (rb == 0u || static_cast<size_t>(n_experts) * estr > weight_nbytes)
			return -EINVAL;
		const uint32_t n_local = exp_end - exp_start;
		MetalExpertWeight wgu{};
		wgu.format           = WeightFormat::GgmlBlock;
		wgu.type             = t;
		wgu.n_planes         = 1u;
		wgu.K                = d_model;
		wgu.R                = 2u * d_ff_exp;
		wgu.n_experts        = n_local;
		wgu.plane_dtypes[0]  = PlaneDtype::RawBlock;
		wgu.plane_layouts[0] = PlaneLayout::RowMajor;
		wgu.row_bytes[0]     = static_cast<uint32_t>(rb);
		wgu.expert_stride[0] = estr;
		wgu.plane_bytes[0]   = static_cast<size_t>(n_local) * estr;
		wgu.tile_r[0]        = 1u;
		wgu.tile_k[0]        = 1u;
		wgu.bufs[0]          = [dev_ newBufferWithBytes:(weight_bytes + static_cast<size_t>(exp_start) * estr)
							 length:static_cast<NSUInteger>(wgu.plane_bytes[0])
							options:MTLResourceStorageModeShared];
		if (wgu.bufs[0] == nil)
			return -ENOMEM;
		id<MTLBuffer> sb = [dev_ newBufferWithBytes:gscale.data()
						     length:static_cast<NSUInteger>(gscale.size() * sizeof(float))
						    options:MTLResourceStorageModeShared];
		if (sb == nil) {
			wgu.release();
			return -ENOMEM;
		}

		int rc = 0;
		if (path == MatmulPath::Scalar) {
			id<MTLBuffer> xb = [dev_ newBufferWithBytes:x.data()
							     length:static_cast<NSUInteger>(x.size() * sizeof(float))
							    options:MTLResourceStorageModeShared];
			id<MTLBuffer> ib = [dev_ newBufferWithBytes:expert_ids.data()
							     length:static_cast<NSUInteger>(expert_ids.size() * sizeof(int32_t))
							    options:MTLResourceStorageModeShared];
			id<MTLBuffer> ab = [dev_ newBufferWithBytes:out_act.data()
							     length:static_cast<NSUInteger>(out_act.size() * sizeof(float))
							    options:MTLResourceStorageModeShared];
			if (xb == nil || ib == nil || ab == nil) {
				rc = -ENOMEM;
			} else {
				@autoreleasepool {
					id<MTLCommandBuffer> cb = [queue_ commandBuffer];
					id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
					rc = reg_.encode_moe_gate_up_situ(enc, xb, wgu, sb, ib, ab,
									  n_tokens, top_k, d_model, d_ff_exp,
									  exp_start, exp_end, beta, linear_beta);
					[enc endEncoding];
					[cb commit];
					[cb waitUntilCompleted];
					if (rc == 0 && [cb status] != MTLCommandBufferStatusCompleted)
						rc = -EIO;
				}
				if (rc == 0)
					std::memcpy(out_act.data(), [ab contents], out_act.size() * sizeof(float));
			}
			if (xb != nil) [xb release];
			if (ib != nil) [ib release];
			if (ab != nil) [ab release];
		} else {
			const uint32_t tile_m = (path == MatmulPath::Mpp) ? METAL_MATMUL_BM_MPP : METAL_MATMUL_BM_MMA;
			MoeGroupCpuResult grp;
			rc = moe_group_tokens_cpu(expert_ids.data(), n_tokens, top_k, exp_start, exp_end, tile_m, grp);
			if (rc == 0 && grp.total_routed > 0u) {
				std::vector<float> sx(static_cast<size_t>(grp.total_routed) * d_model);
				for (uint32_t r = 0u; r < grp.total_routed; r++) {
					const uint32_t tok = grp.sorted_tok_idx[r];
					std::memcpy(sx.data() + static_cast<size_t>(r) * d_model,
						    x.data() + static_cast<size_t>(tok) * d_model,
						    static_cast<size_t>(d_model) * sizeof(float));
				}
				MetalMoeIndirectArgs ind{};
				ind.gate_up[0] = (d_ff_exp + METAL_MATMUL_BN - 1u) / METAL_MATMUL_BN;
				ind.gate_up[1] = static_cast<uint32_t>(grp.tile_map.size());
				ind.gate_up[2] = 1u;
				id<MTLBuffer> sxb  = [dev_ newBufferWithBytes:sx.data()
								      length:static_cast<NSUInteger>(sx.size() * sizeof(float))
								     options:MTLResourceStorageModeShared];
				id<MTLBuffer> tmb  = [dev_ newBufferWithBytes:grp.tile_map.data()
								      length:static_cast<NSUInteger>(grp.tile_map.size() * sizeof(MoeGroupTileDesc))
								     options:MTLResourceStorageModeShared];
				id<MTLBuffer> indb = [dev_ newBufferWithBytes:&ind
								      length:sizeof(ind)
								     options:MTLResourceStorageModeShared];
				id<MTLBuffer> sab  = [dev_ newBufferWithLength:static_cast<NSUInteger>(
										       static_cast<size_t>(grp.total_routed) * d_ff_exp * sizeof(float))
								       options:MTLResourceStorageModeShared];
				if (sxb == nil || tmb == nil || indb == nil || sab == nil) {
					rc = -ENOMEM;
				} else {
					@autoreleasepool {
						id<MTLCommandBuffer> cb = [queue_ commandBuffer];
						id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
						rc = reg_.encode_moe_grouped_gate_up_situ(enc, sxb, wgu, sb, tmb, indb, sab,
											  d_model, d_ff_exp, exp_start,
											  beta, linear_beta, path);
						[enc endEncoding];
						[cb commit];
						[cb waitUntilCompleted];
						if (rc == 0 && [cb status] != MTLCommandBufferStatusCompleted)
							rc = -EIO;
					}
					if (rc == 0) {
						const float *sa = static_cast<const float *>([sab contents]);
						for (uint32_t s = 0u; s < n_tokens * top_k; s++) {
							const uint32_t sr = grp.tok_slot_to_sorted[s];
							if (sr == kMoeInvalidSortedIdx)
								continue;
							std::memcpy(out_act.data() + static_cast<size_t>(s) * d_ff_exp,
								    sa + static_cast<size_t>(sr) * d_ff_exp,
								    static_cast<size_t>(d_ff_exp) * sizeof(float));
						}
					}
				}
				if (sxb != nil)  [sxb release];
				if (tmb != nil)  [tmb release];
				if (indb != nil) [indb release];
				if (sab != nil)  [sab release];
			}
		}
		[sb release];
		wgu.release();
		return rc;
	}

private:
	void shutdown()
	{
		reg_.release_pipelines();
		if (dummy_ != nil) { [dummy_ release]; dummy_ = nil; }
		if (lib4_ != nil)  { [lib4_ release];  lib4_  = nil; }
		if (lib_ != nil)   { [lib_ release];   lib_   = nil; }
		if (queue_ != nil) { [queue_ release]; queue_ = nil; }
		if (dev_ != nil)   { [dev_ release];   dev_   = nil; }
	}

	id<MTLLibrary> load_metallib(const std::string &path)
	{
		NSString *ns = [NSString stringWithUTF8String:path.c_str()];
		NSURL *url   = ns ? [NSURL fileURLWithPath:ns] : nil;
		if (url == nil)
			return nil;
		NSError *err = nil;
		id<MTLLibrary> lib = [dev_ newLibraryWithURL:url error:&err];
		if (lib == nil)
			std::fprintf(stderr, "kernel_gate: loading %s failed: %s\n", path.c_str(),
				     err ? [[err localizedDescription] UTF8String] : "unknown error");
		return lib;
	}

	bool load_base_library(std::string &err)
	{
		std::vector<std::string> cands;
		if (const char *env = std::getenv("CINDER_METAL_KERNELS_PATH"); env && env[0] != '\0') {
			const std::string p(env);
			if (p.size() <= 9u || p.compare(p.size() - 9u, 9u, ".metallib") != 0) {
				err = "CINDER_METAL_KERNELS_PATH=" + p +
				      ": source mode unsupported by kernel gate; build build/engine/metal_ops.metallib";
				return false;
			}
			lib_ = load_metallib(p);
			if (lib_ == nil) {
				err = "CINDER_METAL_KERNELS_PATH=" + p + ": failed to load metallib";
				return false;
			}
			lib_desc_ = p;
			return true;
		}
		const std::string exe_dir = executable_dir();
		if (!exe_dir.empty()) {
			cands.push_back(exe_dir + "/engine/metal_ops.metallib");
			cands.push_back(exe_dir + "/metal_ops.metallib");
		}
		cands.push_back("build/engine/metal_ops.metallib");
		for (const auto &c : cands) {
			if (!readable(c))
				continue;
			lib_ = load_metallib(c);
			if (lib_ != nil) {
				lib_desc_ = c;
				return true;
			}
		}
		NSError *nserr = nil;
		NSString *src  = [[NSString alloc] initWithBytes:kEmbeddedMetalOpsSource
							  length:sizeof(kEmbeddedMetalOpsSource) - 1u
							encoding:NSUTF8StringEncoding];
		lib_ = [dev_ newLibraryWithSource:src options:nil error:&nserr];
		[src release];
		if (lib_ == nil) {
			err = std::string("Metal library compile failed: ") +
			      (nserr ? [[nserr localizedDescription] UTF8String] : "unknown error");
			return false;
		}
		lib_desc_ = "embedded MSL source";
		return true;
	}

	void load_metal4_library()
	{
#if defined(__MAC_26_0)
		if (@available(macOS 26.0, *)) {
			if (![dev_ supportsFamily:MTLGPUFamilyApple10])
				return;
		} else {
			return;
		}
#else
		return;
#endif
		std::vector<std::string> cands;
		if (const char *env = std::getenv("CINDER_METAL4_METALLIB"); env && env[0] != '\0')
			cands.emplace_back(env);
		const std::string exe_dir = executable_dir();
		if (!exe_dir.empty()) {
			cands.push_back(exe_dir + "/../../share/cinder/metal4_ops.metallib");
			cands.push_back(exe_dir + "/engine/metal4_ops.metallib");
		}
		cands.push_back("build/engine/metal4_ops.metallib");
		for (const auto &c : cands) {
			if (!readable(c))
				continue;
			lib4_ = load_metallib(c);
			if (lib4_ != nil) {
				lib4_desc_ = c;
				return;
			}
		}
	}

	id<MTLDevice>       dev_   = nil;
	id<MTLCommandQueue> queue_ = nil;
	id<MTLLibrary>      lib_   = nil;
	id<MTLLibrary>      lib4_  = nil;
	id<MTLBuffer>       dummy_ = nil;
	MetalQuantRegistry  reg_;
	std::string         dev_name_, lib_desc_, lib4_desc_;
	bool                has_mpp_ = false;
};

/* -------------------------------------------------------------------------- */
/* HIP (dlopen; zero compile-time ROCm dependency)                            */
/* -------------------------------------------------------------------------- */

constexpr int kHipSuccess        = 0;
constexpr int kHipMemcpyH2D      = 1;
constexpr int kHipMemcpyD2H      = 2;

struct HipDyn {
	void *dl = nullptr;
	hipError_t (*hipInit)(unsigned int) = nullptr;
	hipError_t (*hipSetDevice)(int) = nullptr;
	hipError_t (*hipDeviceGet)(int *, int) = nullptr;
	hipError_t (*hipModuleLoad)(hipModule_t *, const char *) = nullptr;
	hipError_t (*hipModuleLoadData)(hipModule_t *, const void *) = nullptr;
	hipError_t (*hipModuleUnload)(hipModule_t) = nullptr;
	hipError_t (*hipModuleGetFunction)(hipFunction_t *, hipModule_t, const char *) = nullptr;
	hipError_t (*hipModuleLaunchKernel)(hipFunction_t, unsigned int, unsigned int, unsigned int,
					    unsigned int, unsigned int, unsigned int, unsigned int,
					    hipStream_t, void **, void **) = nullptr;
	hipError_t (*hipMalloc)(void **, size_t) = nullptr;
	hipError_t (*hipFree)(void *) = nullptr;
	hipError_t (*hipMemcpy)(void *, const void *, size_t, int) = nullptr;
	hipError_t (*hipStreamCreateWithFlags)(hipStream_t *, unsigned int) = nullptr;
	hipError_t (*hipStreamSynchronize)(hipStream_t) = nullptr;
	hipError_t (*hipStreamDestroy)(hipStream_t) = nullptr;
	/* optional */
	hipError_t (*hipDeviceGetName)(char *, int, int) = nullptr;
	const char *(*hipGetErrorName)(hipError_t) = nullptr;
	hipError_t (*hipEventCreate)(hipEvent_t *) = nullptr;
	hipError_t (*hipEventDestroy)(hipEvent_t) = nullptr;
	hipError_t (*hipEventRecord)(hipEvent_t, hipStream_t) = nullptr;
	hipError_t (*hipEventSynchronize)(hipEvent_t) = nullptr;
	hipError_t (*hipEventElapsedTime)(float *, hipEvent_t, hipEvent_t) = nullptr;
};

template <typename FnPtr>
bool hip_sym(void *dl, const char *name, FnPtr &out, bool required)
{
	void *sym = dlsym(dl, name);
	if (!sym) {
		if (required)
			std::fprintf(stderr, "kernel_gate: missing HIP symbol '%s'\n", name);
		out = nullptr;
		return !required;
	}
	std::memcpy(&out, &sym, sizeof(out));
	return true;
}

struct HipDevWeight final : DevWeight {
	HipWeight hw;
	const HipDyn *api = nullptr;
	~HipDevWeight() override
	{
		for (uint32_t p = 0u; p < kMaxWeightPlanes; p++)
			if (hw.bufs[p] && api && api->hipFree)
				(void)api->hipFree(hw.bufs[p]);
	}
};

struct HipDevBuf final : DevBuf {
	void *ptr = nullptr;
	const HipDyn *api = nullptr;
	~HipDevBuf() override
	{
		if (ptr && api && api->hipFree)
			(void)api->hipFree(ptr);
	}
};

class HipOps final : public GpuBackendOps {
public:
	HipOps(std::string lib_arg, std::string hsaco_arg)
		: lib_arg_(std::move(lib_arg)), hsaco_arg_(std::move(hsaco_arg)) {}
	~HipOps() override { shutdown(); }

	bool init(std::string &err)
	{
		lib_path_ = resolve_lib();
		if (lib_path_.empty()) {
			err = "libamdhip64.dylib not found (pass --hip-lib or set CINDER_HIP_LIB)";
			return false;
		}
		hsaco_path_ = resolve_hsaco();
		if (hsaco_path_.empty()) {
			err = "r9700_ops.hsaco not found (pass --hsaco or set CINDER_HSACO)";
			return false;
		}
		api_.dl = dlopen(lib_path_.c_str(), RTLD_NOW | RTLD_LOCAL);
		if (!api_.dl) {
			err = str_printf("dlopen(%s) failed: %s", lib_path_.c_str(), dlerror());
			return false;
		}
		bool ok = true;
		ok &= hip_sym(api_.dl, "hipInit", api_.hipInit, true);
		ok &= hip_sym(api_.dl, "hipSetDevice", api_.hipSetDevice, true);
		ok &= hip_sym(api_.dl, "hipDeviceGet", api_.hipDeviceGet, true);
		ok &= hip_sym(api_.dl, "hipModuleUnload", api_.hipModuleUnload, true);
		ok &= hip_sym(api_.dl, "hipModuleGetFunction", api_.hipModuleGetFunction, true);
		ok &= hip_sym(api_.dl, "hipModuleLaunchKernel", api_.hipModuleLaunchKernel, true);
		ok &= hip_sym(api_.dl, "hipMalloc", api_.hipMalloc, true);
		ok &= hip_sym(api_.dl, "hipFree", api_.hipFree, true);
		ok &= hip_sym(api_.dl, "hipMemcpy", api_.hipMemcpy, true);
		ok &= hip_sym(api_.dl, "hipStreamCreateWithFlags", api_.hipStreamCreateWithFlags, true);
		ok &= hip_sym(api_.dl, "hipStreamSynchronize", api_.hipStreamSynchronize, true);
		ok &= hip_sym(api_.dl, "hipStreamDestroy", api_.hipStreamDestroy, true);
		(void)hip_sym(api_.dl, "hipModuleLoad", api_.hipModuleLoad, false);
		(void)hip_sym(api_.dl, "hipModuleLoadData", api_.hipModuleLoadData, false);
		(void)hip_sym(api_.dl, "hipDeviceGetName", api_.hipDeviceGetName, false);
		(void)hip_sym(api_.dl, "hipGetErrorName", api_.hipGetErrorName, false);
		(void)hip_sym(api_.dl, "hipEventCreate", api_.hipEventCreate, false);
		(void)hip_sym(api_.dl, "hipEventDestroy", api_.hipEventDestroy, false);
		(void)hip_sym(api_.dl, "hipEventRecord", api_.hipEventRecord, false);
		(void)hip_sym(api_.dl, "hipEventSynchronize", api_.hipEventSynchronize, false);
		(void)hip_sym(api_.dl, "hipEventElapsedTime", api_.hipEventElapsedTime, false);
		if (!ok || (!api_.hipModuleLoad && !api_.hipModuleLoadData)) {
			err = "HIP library is missing required symbols";
			return false;
		}

		hipError_t rc = api_.hipInit(0u);
		if (rc != kHipSuccess) {
			err = str_printf("hipInit(0) failed: %d (%s)", rc, hip_err(rc));
			return false;
		}
		int dev = 0;
		rc = api_.hipDeviceGet(&dev, 0);
		if (rc != kHipSuccess) {
			err = str_printf("hipDeviceGet(0) failed: %d (%s)", rc, hip_err(rc));
			return false;
		}
		rc = api_.hipSetDevice(dev);
		if (rc != kHipSuccess) {
			err = str_printf("hipSetDevice failed: %d (%s)", rc, hip_err(rc));
			return false;
		}
		char nm[128] = {0};
		if (api_.hipDeviceGetName && api_.hipDeviceGetName(nm, static_cast<int>(sizeof(nm)), dev) == kHipSuccess &&
		    nm[0] != '\0')
			dev_name_ = nm;
		else
			dev_name_ = "AMD Radeon AI PRO R9700 (gfx1201)";

		rc = api_.hipStreamCreateWithFlags(&stream_, 1u /* non-blocking */);
		if (rc != kHipSuccess) {
			err = str_printf("hipStreamCreateWithFlags failed: %d (%s)", rc, hip_err(rc));
			return false;
		}
		if (!load_module(err))
			return false;

		HipQuantDeviceOps dev_ops{};
		dev_ops.ctx          = this;
		dev_ops.alloc_upload = &HipOps::alloc_upload_thunk;
		dev_ops.free_dev     = &HipOps::free_dev_thunk;
		if (reg_.load_functions(this, &HipOps::get_fn_thunk, &dev_ops) != 0) {
			err = "HipQuantRegistry::load_functions failed (kernel missing from hsaco?)";
			return false;
		}
		dummy_ = dev_alloc(64u);
		if (!dummy_) {
			err = "hipMalloc failed";
			return false;
		}
		if (api_.hipEventCreate && api_.hipEventRecord && api_.hipEventSynchronize &&
		    api_.hipEventElapsedTime && api_.hipEventDestroy) {
			if (api_.hipEventCreate(&ev0_) == kHipSuccess && api_.hipEventCreate(&ev1_) == kHipSuccess)
				events_ok_ = true;
		}
		return true;
	}

	const char *name() const override { return "hip"; }
	bool is_hip() const override { return true; }
	std::string device_name() const override { return dev_name_; }
	std::string describe() const override
	{
		return "lib=" + lib_path_ + " hsaco=" + hsaco_path_ + (events_ok_ ? " timing=hipEvent" : " timing=wallclock");
	}
	const std::string &lib_path() const { return lib_path_; }
	const std::string &hsaco_path() const { return hsaco_path_; }

	bool path_statically_unavailable(MatmulPath p, std::string &reason) const override
	{
		if (p == MatmulPath::Mpp) {
			reason = "Metal 4 only; unsupported on HIP";
			return true;
		}
		return false;
	}

	std::unique_ptr<DevWeight> upload_weight(const HostWeight &w) override
	{
		auto d = std::make_unique<HipDevWeight>();
		d->api = &api_;
		HipWeight &hw  = d->hw;
		hw.format      = w.view.format;
		hw.type        = (w.view.format == WeightFormat::GgmlBlock) ? w.view.ggml_type : GgmlType::Unknown;
		hw.n_planes    = w.view.n_planes;
		hw.bits        = w.view.bits;
		hw.group_size  = w.view.group_size;
		hw.format_flags = w.view.format_flags;
		hw.format_meta[0] = w.view.format_meta[0];
		hw.format_meta[1] = w.view.format_meta[1];
		hw.K           = w.K;
		hw.R           = w.R;
		for (uint32_t p = 0u; p < w.view.n_planes; p++) {
			const WeightPlane &pl = w.view.planes[p];
			uint64_t total = 0u;
			if (weight_plane_byte_span(pl, w.R, false, total) != 0 || total == 0u)
				return nullptr;
			void *buf = dev_alloc(static_cast<size_t>(total));
			if (!buf)
				return nullptr;
			hw.bufs[p] = buf;
			if (api_.hipMemcpy(buf, pl.data, static_cast<size_t>(total), kHipMemcpyH2D) != kHipSuccess)
				return nullptr;
			hw.plane_dtypes[p]    = pl.dtype;
			hw.plane_layouts[p]   = pl.layout;
			hw.row_bytes[p]       = pl.row_bytes;
			hw.plane_bytes[p]     = static_cast<size_t>(total);
			hw.tile_r[p]          = pl.tile_r;
			hw.tile_k[p]          = pl.tile_k;
			hw.tile_row_phase[p]  = pl.tile_row_phase;
		}
		return d;
	}

	std::unique_ptr<DevBuf> upload_f32(const float *v, size_t n) override
	{
		auto b  = std::make_unique<HipDevBuf>();
		b->api  = &api_;
		b->n    = n;
		b->ptr  = dev_alloc(std::max<size_t>(n, 1u) * sizeof(float));
		if (!b->ptr)
			return nullptr;
		if (n > 0u && api_.hipMemcpy(b->ptr, v, n * sizeof(float), kHipMemcpyH2D) != kHipSuccess)
			return nullptr;
		return b;
	}

	int download_f32(const DevBuf &b, float *out, size_t n) override
	{
		const auto &hb = static_cast<const HipDevBuf &>(b);
		if (n > hb.n)
			return -EINVAL;
		return (api_.hipMemcpy(out, hb.ptr, n * sizeof(float), kHipMemcpyD2H) == kHipSuccess) ? 0 : -EIO;
	}

	int matmul(const DevWeight &w, const DevBuf &x, size_t x_off_floats, uint32_t M,
		   const DevBuf *bias, DevBuf &y, MatmulPath path, double *gpu_ms) override
	{
		const HipWeight &hw = static_cast<const HipDevWeight &>(w).hw;
		void *xp = static_cast<uint8_t *>(static_cast<const HipDevBuf &>(x).ptr) + x_off_floats * sizeof(float);
		void *bp = bias ? static_cast<const HipDevBuf *>(bias)->ptr : nullptr;
		void *yp = static_cast<HipDevBuf &>(y).ptr;
		HipQuantLaunchCtx lc{};
		lc.ctx           = this;
		lc.dummy_buf     = dummy_;
		lc.matmul_path   = path;
		lc.launch_kernel = &HipOps::launch_thunk;

		const bool timed = (gpu_ms != nullptr);
		const double t0 = timed ? now_ms() : 0.0;
		if (timed && events_ok_)
			(void)api_.hipEventRecord(ev0_, stream_);
		const int rc = reg_.launch_matmul(lc, xp, M, hw, bp, yp);
		if (timed && events_ok_)
			(void)api_.hipEventRecord(ev1_, stream_);
		const hipError_t src = api_.hipStreamSynchronize(stream_);
		if (src != kHipSuccess) {
			std::fprintf(stderr, "kernel_gate: hipStreamSynchronize failed: %d (%s)\n", src, hip_err(src));
			return -EIO;
		}
		if (timed) {
			float ms = 0.0f;
			if (events_ok_ && api_.hipEventSynchronize(ev1_) == kHipSuccess &&
			    api_.hipEventElapsedTime(&ms, ev0_, ev1_) == kHipSuccess)
				*gpu_ms = static_cast<double>(ms);
			else
				*gpu_ms = now_ms() - t0;
		}
		return rc;
	}

	std::unique_ptr<ComputeBackend> make_backend() override
	{
		return create_hip_backend(lib_path_, hsaco_path_);
	}

	int moe_gate_up_situ_dispatch(GgmlType t, uint32_t d_model, uint32_t d_ff_exp,
				      uint32_t n_experts, uint32_t exp_start, uint32_t exp_end,
				      const uint8_t *weight_bytes, size_t weight_nbytes,
				      const std::vector<float> &x,
				      const std::vector<float> &gscale,
				      const std::vector<int32_t> &expert_ids,
				      uint32_t n_tokens, uint32_t top_k,
				      float beta, float linear_beta,
				      MatmulPath path,
				      std::vector<float> &out_act) override
	{
		if (exp_end <= exp_start || exp_end > n_experts || gscale.size() < exp_end ||
		    x.size() < static_cast<size_t>(n_tokens) * d_model ||
		    expert_ids.size() < static_cast<size_t>(n_tokens) * top_k ||
		    out_act.size() < static_cast<size_t>(n_tokens) * top_k * d_ff_exp)
			return -EINVAL;
		const size_t rb   = ggml_row_nbytes(t, d_model);
		const size_t estr = rb * (2u * d_ff_exp);
		if (rb == 0u || static_cast<size_t>(n_experts) * estr > weight_nbytes)
			return -EINVAL;
		struct AutoDev {
			const HipDyn *api = nullptr;
			void         *ptr = nullptr;
			~AutoDev() { if (api && ptr) api->hipFree(ptr); }
		};
		auto upload_raw = [&](const void *src, size_t bytes, AutoDev &dst) -> bool {
			dst.api = &api_;
			dst.ptr = dev_alloc(bytes);
			if (!dst.ptr)
				return false;
			return bytes == 0u || api_.hipMemcpy(dst.ptr, src, bytes, kHipMemcpyH2D) == kHipSuccess;
		};

		const uint32_t n_local = exp_end - exp_start;
		AutoDev dw_buf, ds_buf;
		if (!upload_raw(weight_bytes + static_cast<size_t>(exp_start) * estr,
				static_cast<size_t>(n_local) * estr, dw_buf) ||
		    !upload_raw(gscale.data(), gscale.size() * sizeof(float), ds_buf))
			return -ENOMEM;

		HipExpertWeight wgu{};
		wgu.format           = WeightFormat::GgmlBlock;
		wgu.type             = t;
		wgu.n_planes         = 1u;
		wgu.K                = d_model;
		wgu.R                = 2u * d_ff_exp;
		wgu.n_local          = n_local;
		wgu.bufs[0]          = dw_buf.ptr;
		wgu.plane_dtypes[0]  = PlaneDtype::RawBlock;
		wgu.plane_layouts[0] = PlaneLayout::RowMajor;
		wgu.row_bytes[0]     = static_cast<uint32_t>(rb);
		wgu.expert_stride[0] = estr;
		wgu.plane_bytes[0]   = static_cast<size_t>(n_local) * estr;
		wgu.tile_r[0]        = 1u;
		wgu.tile_k[0]        = 1u;

		HipQuantLaunchCtx lc{};
		lc.ctx           = this;
		lc.dummy_buf     = dummy_;
		lc.matmul_path   = path;
		lc.launch_kernel = &HipOps::launch_thunk;

		if (path == MatmulPath::Scalar) {
			AutoDev dx_buf, di_buf, da_buf;
			if (!upload_raw(x.data(), x.size() * sizeof(float), dx_buf) ||
			    !upload_raw(expert_ids.data(), expert_ids.size() * sizeof(int32_t), di_buf) ||
			    !upload_raw(out_act.data(), out_act.size() * sizeof(float), da_buf))
				return -ENOMEM;
			const int rc = reg_.launch_moe_gate_up_situ(lc, dx_buf.ptr, wgu, di_buf.ptr, ds_buf.ptr,
								    da_buf.ptr, n_tokens, d_model, d_ff_exp, top_k,
								    exp_start, exp_end, beta, linear_beta);
			if (rc != 0)
				return rc;
			if (api_.hipStreamSynchronize(stream_) != kHipSuccess)
				return -EIO;
			if (api_.hipMemcpy(out_act.data(), da_buf.ptr, out_act.size() * sizeof(float),
					   kHipMemcpyD2H) != kHipSuccess)
				return -EIO;
			return 0;
		}

		MoeGroupCpuResult grp;
		int rc = moe_group_tokens_cpu(expert_ids.data(), n_tokens, top_k, exp_start, exp_end, 64u, grp);
		if (rc != 0 || grp.total_routed == 0u)
			return rc;
		std::vector<float> sx(static_cast<size_t>(grp.total_routed) * d_model);
		for (uint32_t r = 0u; r < grp.total_routed; r++) {
			const uint32_t tok = grp.sorted_tok_idx[r];
			std::memcpy(sx.data() + static_cast<size_t>(r) * d_model,
				    x.data() + static_cast<size_t>(tok) * d_model,
				    static_cast<size_t>(d_model) * sizeof(float));
		}
		const uint32_t n_tiles = static_cast<uint32_t>(grp.tile_map.size());
		AutoDev dsx_buf, dtm_buf, dtc_buf, dsa_buf;
		if (!upload_raw(sx.data(), sx.size() * sizeof(float), dsx_buf) ||
		    !upload_raw(grp.tile_map.data(), grp.tile_map.size() * sizeof(MoeGroupTileDesc), dtm_buf) ||
		    !upload_raw(&n_tiles, sizeof(n_tiles), dtc_buf))
			return -ENOMEM;
		dsa_buf.api = &api_;
		dsa_buf.ptr = dev_alloc(static_cast<size_t>(grp.total_routed) * d_ff_exp * sizeof(float));
		if (!dsa_buf.ptr)
			return -ENOMEM;
		rc = reg_.launch_moe_grouped_gate_up_situ(lc, dsx_buf.ptr, wgu, ds_buf.ptr, dtm_buf.ptr, dtc_buf.ptr,
							  dsa_buf.ptr, n_tiles, d_model, d_ff_exp, exp_start,
							  beta, linear_beta);
		if (rc != 0)
			return rc;
		if (api_.hipStreamSynchronize(stream_) != kHipSuccess)
			return -EIO;
		std::vector<float> sa(static_cast<size_t>(grp.total_routed) * d_ff_exp);
		if (api_.hipMemcpy(sa.data(), dsa_buf.ptr, sa.size() * sizeof(float), kHipMemcpyD2H) != kHipSuccess)
			return -EIO;
		for (uint32_t s = 0u; s < n_tokens * top_k; s++) {
			const uint32_t sr = grp.tok_slot_to_sorted[s];
			if (sr == kMoeInvalidSortedIdx)
				continue;
			std::memcpy(out_act.data() + static_cast<size_t>(s) * d_ff_exp,
				    sa.data() + static_cast<size_t>(sr) * d_ff_exp,
				    static_cast<size_t>(d_ff_exp) * sizeof(float));
		}
		return 0;
	}

private:
	const char *hip_err(hipError_t e) const
	{
		if (api_.hipGetErrorName) {
			const char *s = api_.hipGetErrorName(e);
			if (s)
				return s;
		}
		return "hipError";
	}

	void *dev_alloc(size_t bytes)
	{
		void *p = nullptr;
		if (api_.hipMalloc(&p, std::max<size_t>(bytes, 16u)) != kHipSuccess)
			return nullptr;
		return p;
	}

	std::string resolve_lib() const
	{
		if (!lib_arg_.empty())
			return lib_arg_;
		if (std::string env = engine::resolve_env_hip_lib(); !env.empty())
			return env;
		std::vector<std::string> c = engine::hip_lib_candidates(engine::executable_dir());
		const char *mh   = std::getenv("MACRDNA_HOME");
		const char *home = std::getenv("HOME");
		auto macrdna_cands = engine::macrdna_hip_lib_candidates(mh ? mh : "", home ? home : "");
		c.insert(c.end(), macrdna_cands.begin(), macrdna_cands.end());
		return first_readable(c);
	}

	std::string resolve_hsaco() const
	{
		if (!hsaco_arg_.empty())
			return hsaco_arg_;
		if (const char *env = std::getenv("CINDER_HSACO"); env && env[0] != '\0')
			return env;
		std::vector<std::string> c;
		const std::string exe = executable_dir();
		if (!exe.empty()) {
			c.push_back(exe + "/engine/r9700_ops.hsaco");
			c.push_back(exe + "/../../share/cinder/r9700_ops.hsaco");
			c.push_back(exe + "/r9700_ops.hsaco");
		}
		c.push_back("build/engine/r9700_ops.hsaco");
		return first_readable(c);
	}

	bool load_module(std::string &err)
	{
		hipError_t rc = -1;
		if (api_.hipModuleLoadData) {
			std::ifstream ifs(hsaco_path_, std::ios::in | std::ios::binary | std::ios::ate);
			const std::streamoff sz = ifs.is_open() ? static_cast<std::streamoff>(ifs.tellg()) : -1;
			if (sz > 0 && sz <= 64 * 1024 * 1024) {
				std::vector<uint8_t> img(static_cast<size_t>(sz));
				ifs.seekg(0, std::ios::beg);
				if (ifs.read(reinterpret_cast<char *>(img.data()), sz))
					rc = api_.hipModuleLoadData(&module_, img.data());
			}
		}
		if (rc != kHipSuccess && api_.hipModuleLoad)
			rc = api_.hipModuleLoad(&module_, hsaco_path_.c_str());
		if (rc != kHipSuccess || !module_) {
			err = str_printf("loading %s failed: %d (%s)", hsaco_path_.c_str(), rc, hip_err(rc));
			return false;
		}
		return true;
	}

	void shutdown()
	{
		if (api_.dl == nullptr)
			return;
		if (stream_ && api_.hipStreamSynchronize)
			(void)api_.hipStreamSynchronize(stream_);
		if (events_ok_) {
			(void)api_.hipEventDestroy(ev0_);
			(void)api_.hipEventDestroy(ev1_);
			events_ok_ = false;
		}
		if (dummy_ && api_.hipFree)
			(void)api_.hipFree(dummy_);
		dummy_ = nullptr;
		reg_.reset();
		if (module_ && api_.hipModuleUnload)
			(void)api_.hipModuleUnload(module_);
		module_ = nullptr;
		if (stream_ && api_.hipStreamDestroy)
			(void)api_.hipStreamDestroy(stream_);
		stream_ = nullptr;
		/* No dlclose after hipInit: libhrx teardown races (matches HipBackend). */
	}

	static int get_fn_thunk(void *ctx, const char *name, hipFunction_t &out)
	{
		auto *self = static_cast<HipOps *>(ctx);
		const hipError_t rc = self->api_.hipModuleGetFunction(&out, self->module_, name);
		if (rc != kHipSuccess || !out) {
			std::fprintf(stderr, "kernel_gate: hipModuleGetFunction('%s') failed: %d (%s)\n", name, rc,
				     self->hip_err(rc));
			out = nullptr;
			return -EINVAL;
		}
		return 0;
	}

	static int alloc_upload_thunk(void *ctx, const void *src, size_t nbytes, void *&out_dev)
	{
		auto *self = static_cast<HipOps *>(ctx);
		out_dev = self->dev_alloc(nbytes);
		if (!out_dev)
			return -ENOMEM;
		if (self->api_.hipMemcpy(out_dev, src, nbytes, kHipMemcpyH2D) != kHipSuccess) {
			(void)self->api_.hipFree(out_dev);
			out_dev = nullptr;
			return -EIO;
		}
		return 0;
	}

	static void free_dev_thunk(void *ctx, void *dev_ptr)
	{
		auto *self = static_cast<HipOps *>(ctx);
		if (dev_ptr)
			(void)self->api_.hipFree(dev_ptr);
	}

	static int launch_thunk(void *ctx, hipFunction_t fn, unsigned int gx, unsigned int gy,
				unsigned int gz, unsigned int bx, unsigned int by, unsigned int bz,
				unsigned int shared_bytes, void **params)
	{
		auto *self = static_cast<HipOps *>(ctx);
		const hipError_t rc = self->api_.hipModuleLaunchKernel(fn, gx, gy, gz, bx, by, bz, shared_bytes,
								       self->stream_, params, nullptr);
		if (rc != kHipSuccess) {
			std::fprintf(stderr, "kernel_gate: hipModuleLaunchKernel failed: %d (%s)\n", rc,
				     self->hip_err(rc));
			return -EIO;
		}
		return 0;
	}

	std::string       lib_arg_, hsaco_arg_, lib_path_, hsaco_path_, dev_name_;
	HipDyn            api_{};
	hipStream_t       stream_ = nullptr;
	hipModule_t       module_ = nullptr;
	hipEvent_t        ev0_ = nullptr, ev1_ = nullptr;
	bool              events_ok_ = false;
	void             *dummy_ = nullptr;
	HipQuantRegistry  reg_;
};

/* -------------------------------------------------------------------------- */
/* Matmul path planning                                                       */
/* -------------------------------------------------------------------------- */

struct PathPlan {
	MatmulPath  path = MatmulPath::Auto;
	bool        run  = false;
	std::string skip_reason;
};

/*
 * `all`: Scalar always; Wmma / Mpp only when both the quant registry and the compute
 * backend accept them. Unavailable paths print [SKIP]. An explicitly requested path
 * that is unavailable is a failure (rep_fail) and sets `error`.
 */
std::vector<PathPlan> plan_paths(GpuBackendOps &be, const Options &o, bool for_perf, bool &error)
{
	std::vector<PathPlan> plans;
	const bool all = o.path_given ? o.path_all : !for_perf;
	auto consider = [&](MatmulPath p, bool explicit_req) {
		PathPlan pl;
		pl.path = p;
		const GpuBackendOps::PathStatus ps = be.path_status(p);
		pl.skip_reason = ps.reason;
		if (ps.state == GpuBackendOps::PathStatus::State::Available) {
			pl.run = true;
		} else if (ps.state == GpuBackendOps::PathStatus::State::Error) {
			rep_fail("%s %s: %s", be.name(), matmul_path_name(p), ps.reason.c_str());
			error = true;
		} else if (explicit_req) {
			rep_fail("%s %s requested via --matmul-path but unavailable (%s)", be.name(), matmul_path_name(p),
				 ps.reason.c_str());
			error = true;
		} else {
			rep_skip("%s %s (%s)", be.name(), matmul_path_name(p), ps.reason.c_str());
		}
		plans.push_back(pl);
	};
	if (all) {
		consider(MatmulPath::Scalar, false);
		consider(MatmulPath::Wmma, false);
		consider(MatmulPath::Mpp, false);
	} else {
		consider(o.path, true);
	}
	return plans;
}

} /* namespace */

namespace {

/* -------------------------------------------------------------------------- */
/* Shared case runner                                                         */
/* -------------------------------------------------------------------------- */

Tol pick_tol(const GpuBackendOps &be, MatmulPath path, const HostWeight &w, uint32_t M)
{
	if (w.format == WeightFormat::Exl3) {
		/* Both backends route n_tokens < kWmmaMinTokens to the GEMV kernel on every path. */
		return (path == MatmulPath::Scalar || M < kWmmaMinTokens) ? tol_exl3_scalar() : tol_exl3_mma();
	}
	if (path == MatmulPath::Scalar)
		return tol_scalar();
	/* HIP native fp8_fp8 WMMA quantizes activations to FP8 (dynamic per-block scale). */
	if (be.is_hip() && hip_fp8_native_eligible(w) && M >= kWmmaMinTokens)
		return tol_fp8_native();
	return tol_mma();
}

struct CaseResult {
	ErrStats st;
	bool     dispatched = false;
	int      rc         = 0;
	bool     guard_ok   = true;
	std::vector<float> got; /* M x R */
};

/*
 * One dense dispatch: y initialized to a sentinel with a guard tail, run, read back,
 * verify the guard is untouched and compare against the oracle rows
 * [x_off_rows, x_off_rows + M) (+ bias).
 */
CaseResult run_dense_case(GpuBackendOps &be, const HostWeight &w, const DevWeight &dw, const DevBuf &x_dev,
			  const DevBuf *bias_dev, const float *bias_host, const Oracle &o, uint32_t M,
			  uint32_t x_off_rows, MatmulPath path, const Tol &tol)
{
	CaseResult cr;
	const size_t n_out = static_cast<size_t>(M) * w.R;
	std::vector<float> yinit(n_out + kGuardFloats, kYSentinel);
	std::fill(yinit.begin() + static_cast<std::ptrdiff_t>(n_out), yinit.end(), kGuardValue);
	auto y = be.upload_f32(yinit.data(), yinit.size());
	if (!y) {
		cr.rc = -ENOMEM;
		return cr;
	}
	cr.rc = be.matmul(dw, x_dev, static_cast<size_t>(x_off_rows) * w.K, M, bias_dev, *y, path, nullptr);
	if (cr.rc != 0)
		return cr;
	cr.dispatched = true;
	std::vector<float> back(n_out + kGuardFloats);
	if (be.download_f32(*y, back.data(), back.size()) != 0) {
		cr.rc = -EIO;
		return cr;
	}
	cr.guard_ok = (std::memcmp(back.data() + n_out, yinit.data() + n_out, kGuardFloats * sizeof(float)) == 0);
	cr.got.assign(back.begin(), back.begin() + static_cast<std::ptrdiff_t>(n_out));
	cr.st = compare_dense(cr.got.data(), o.ref.data() + static_cast<size_t>(x_off_rows) * w.R,
			      o.cond.data() + static_cast<size_t>(x_off_rows) * w.R,
			      o.xnorm.data() + x_off_rows, o.wnorm.data(), bias_host, M, w.R, tol);
	if (!cr.guard_ok) {
		cr.st.pass = false;
		cr.st.why += " OOB-write-into-guard";
	}
	return cr;
}

struct Agg {
	uint32_t cases = 0u, fails = 0u;
	double   max_rel = 0.0, max_abs = 0.0, max_abs_norm = 0.0, max_rel_rms = 0.0, max_l2 = 0.0;
	double   min_cos = 1.0;
	std::string tol_name;
	std::string first_fail;

	void add(const ErrStats &st, const Tol &tol)
	{
		cases++;
		max_rel      = std::max(max_rel, st.max_rel_cond);
		max_abs      = std::max(max_abs, st.max_abs);
		max_abs_norm = std::max(max_abs_norm, st.max_abs_norm);
		max_rel_rms  = std::max(max_rel_rms, st.max_rel_rms);
		max_l2       = std::max(max_l2, st.rel_l2);
		min_cos      = std::min(min_cos, st.cosine);
		if (tol_name.empty())
			tol_name = tol.name;
		else if (tol_name != tol.name && tol_name.find(tol.name) == std::string::npos)
			tol_name += std::string("+") + tol.name;
	}
};

void json_agg(const char *backend, const char *suite, const std::string &kind, const char *family,
	      MatmulPath path, const Agg &a)
{
	JsonValue rec = JsonValue::make_object();
	rec["backend"]    = backend;
	rec["suite"]      = suite;
	rec["kind"]       = kind;
	rec["family"]     = family;
	rec["path"]       = matmul_path_name(path);
	rec["tolerance"]  = a.tol_name;
	rec["cases"]      = jint(a.cases);
	rec["failures"]   = jint(a.fails);
	rec["max_rel"]    = jnum(a.max_rel);
	rec["max_abs"]    = jnum(a.max_abs);
	rec["max_abs_norm"] = jnum(a.max_abs_norm);
	rec["max_rel_l2"] = jnum(a.max_l2);
	rec["min_cosine"] = jnum(a.min_cos);
	g_rep.exact.push_back(std::move(rec));
}

/* Classify a mismatch pattern to give a transposed / swizzled kernel a direct hint. */
std::string diagnose_pattern(const std::vector<float> &got, const Oracle &o, uint32_t M, uint32_t R)
{
	uint64_t bad = 0u, t = 0u, cs = 0u, rs = 0u;
	for (uint32_t m = 0u; m < M; m++) {
		for (uint32_t r = 0u; r < R; r++) {
			const float g = got[static_cast<size_t>(m) * R + r];
			const float e = o.ref[static_cast<size_t>(m) * R + r];
			if (g == e)
				continue;
			bad++;
			if (m < R && r < M && g == o.ref[static_cast<size_t>(r) * R + m])
				t++;
			if ((r ^ 1u) < R && g == o.ref[static_cast<size_t>(m) * R + (r ^ 1u)])
				cs++;
			if ((m ^ 1u) < M && g == o.ref[static_cast<size_t>(m ^ 1u) * R + r])
				rs++;
		}
	}
	if (bad == 0u)
		return {};
	const uint64_t best = std::max(t, std::max(cs, rs));
	if (best * 2u < bad)
		return "pattern: no simple transpose/swizzle explains the mismatches";
	if (best == t)
		return "pattern: output looks TRANSPOSED (got[m][r] == expected[r][m])";
	if (best == cs)
		return "pattern: adjacent-column lane swap (got[m][r] == expected[m][r^1])";
	return "pattern: adjacent-row lane swap (got[m][r] == expected[m^1][r])";
}

/* -------------------------------------------------------------------------- */
/* 1. Lane-mapping probes (16x16 and 32x64, K = 32)                           */
/* -------------------------------------------------------------------------- */

float probe_ramp_x(uint32_t m, uint32_t k) { return static_cast<float>(static_cast<int>((m * 7u + k * 3u + 2u) % 31u) - 15); }
float probe_ramp_w(uint32_t r, uint32_t k) { return static_cast<float>(static_cast<int>((r * 5u + k * 11u + 1u) % 15u) - 7); }

struct ProbeSpec {
	const char *name;
	const char *family;   /* "ggml" | "fp8" */
	GgmlType    ggml;     /* F16 / BF16 when family == "ggml" */
	uint16_t    tile;     /* FP8 Tiled2D tile edge (square) */
};

void run_lane_probes(GpuBackendOps &be, const Options &opt, const std::vector<PathPlan> &plans)
{
	static const ProbeSpec specs[] = {
		{"F16",              "ggml", GgmlType::F16,     0u},
		{"BF16",             "ggml", GgmlType::BF16,    0u},
		{"FP8_T2D[16,16]",   "fp8",  GgmlType::Unknown, 16u},
		{"FP8_T2D[128,128]", "fp8",  GgmlType::Unknown, 128u},
	};
	struct Shape { uint32_t M, R; };
	static const Shape shapes[] = {{16u, 16u}, {32u, 64u}};
	const uint32_t K = 32u;

	for (const ProbeSpec &ps : specs) {
		if ((std::strcmp(ps.family, "ggml") == 0 && !opt.want_ggml()) ||
		    (std::strcmp(ps.family, "fp8") == 0 && !opt.want_fp8()))
			continue;
		std::vector<Agg> aggs(plans.size());
		for (const Shape &sh : shapes) {
			for (int sub = 0; sub < 3; sub++) {
				const char *sub_name = (sub == 0) ? "x=identity" : (sub == 1) ? "w=one-hot" : "ramp x ramp";
				std::vector<float> xv(static_cast<size_t>(sh.M) * K);
				std::vector<float> wv(static_cast<size_t>(sh.R) * K);
				for (uint32_t m = 0u; m < sh.M; m++)
					for (uint32_t k = 0u; k < K; k++)
						xv[static_cast<size_t>(m) * K + k] =
							(sub == 0) ? ((k == m % K) ? 1.0f : 0.0f) : probe_ramp_x(m, k);
				for (uint32_t r = 0u; r < sh.R; r++)
					for (uint32_t k = 0u; k < K; k++)
						wv[static_cast<size_t>(r) * K + k] =
							(sub == 1) ? ((k == r % K) ? 1.0f : 0.0f) : probe_ramp_w(r, k);

				std::unique_ptr<HostWeight> w;
				if (std::strcmp(ps.family, "ggml") == 0) {
					w = make_ggml_float_weight(ps.ggml, K, sh.R, wv);
				} else {
					std::vector<uint8_t> codes(wv.size());
					for (size_t i = 0u; i < wv.size(); i++)
						codes[i] = fp8_encode(wv[i]);
					const size_t sr = (sh.R + ps.tile - 1u) / ps.tile;
					const size_t sk = (K + ps.tile - 1u) / ps.tile;
					std::vector<float> scales(sr * sk);
					for (size_t i = 0u; i < sr; i++)
						for (size_t j = 0u; j < sk; j++)
							scales[i * sk + j] = std::exp2(static_cast<float>(static_cast<int>((i + 2u * j) % 3u) - 1));
					w = make_fp8_code_weight(ps.tile, ps.tile, K, sh.R, codes, scales);
				}
				if (!w) {
					rep_fail("%s probe %s %ux%u %s: failed to build weights", be.name(), ps.name, sh.M, sh.R, sub_name);
					continue;
				}
				Oracle o;
				compute_oracle(*w, xv, sh.M, o);
				if (!o.self_check_ok) {
					rep_fail("%s probe %s: CPU oracle dot_row disagrees with dequant_row", be.name(), ps.name);
					continue;
				}
				/* The probe data must be non-symmetric or a transpose bug could hide. */
				if (sh.M == sh.R && sub == 2) {
					uint32_t diff = 0u;
					for (uint32_t m = 0u; m < sh.M; m++)
						for (uint32_t r = 0u; r < sh.R; r++)
							if (o.ref[static_cast<size_t>(m) * sh.R + r] != o.ref[static_cast<size_t>(r) * sh.R + m])
								diff++;
					if (diff * 2u < sh.M * sh.R) {
						rep_fail("%s probe %s: probe pattern is (near-)symmetric and cannot detect transposes",
							 be.name(), ps.name);
						continue;
					}
				}
				auto dw = be.upload_weight(*w);
				auto xd = be.upload_f32(xv.data(), xv.size());
				if (!dw || !xd) {
					rep_fail("%s probe %s: upload failed", be.name(), ps.name);
					continue;
				}
				for (size_t pi = 0u; pi < plans.size(); pi++) {
					if (!plans[pi].run)
						continue;
					const MatmulPath path = plans[pi].path;
					/* Single-term w=one-hot exposes unaveraged 3-bit FP8 E4M3FN rounding (half-ULP
					 * up to 1/16 = 6.25%, e.g. 268.8 -> 256 = 4.76%); lane/transpose bugs fail by >50%. */
					const bool fp8_nat = (path != MatmulPath::Scalar && be.is_hip() &&
							      hip_fp8_native_eligible(*w));
					Tol tol = fp8_nat ? tol_fp8_native() : tol_exact();
					if (fp8_nat && sub == 1)
						tol.max_rel_cond = 6.5e-2;
					/* oracle rows are [0, M): x_off_rows = 0 */
					CaseResult cr = run_dense_case(be, *w, *dw, *xd, nullptr, nullptr, o, sh.M, 0u, path, tol);
					Agg &ag = aggs[pi];
					if (!cr.dispatched) {
						ag.cases++;
						ag.fails++;
						rep_detail("%s probe %s %s %ux%u path=%s: dispatch failed rc=%d", be.name(), ps.name,
							   sub_name, sh.M, sh.R, matmul_path_name(path), cr.rc);
						continue;
					}
					ag.add(cr.st, tol);
					if (!cr.st.pass) {
						ag.fails++;
						rep_detail("%s probe %s %s %ux%u K=%u path=%s: first mismatch at (m=%u, r=%u) got=%.9g expected=%.9g;%s",
							   be.name(), ps.name, sub_name, sh.M, sh.R, K, matmul_path_name(path),
							   cr.st.worst_m, cr.st.worst_r, static_cast<double>(cr.st.worst_got),
							   static_cast<double>(cr.st.worst_ref), cr.st.why.c_str());
						const std::string dg = diagnose_pattern(cr.got, o, sh.M, sh.R);
						if (!dg.empty())
							rep_detail("%s probe %s %s: %s", be.name(), ps.name, sub_name, dg.c_str());
					}
				}
			}
		}
		for (size_t pi = 0u; pi < plans.size(); pi++) {
			if (!plans[pi].run)
				continue;
			const Agg &ag = aggs[pi];
			const char *pn = matmul_path_name(plans[pi].path);
			if (ag.fails == 0u && ag.cases > 0u) {
				rep_pass("%s lane probe %-18s path=%-6s %u/%u exact (16x16 + 32x64, x/w one-hot + ramp)",
					 be.name(), ps.name, pn, ag.cases, ag.cases);
			} else {
				rep_fail("%s lane probe %-18s path=%-6s %u/%u cases FAILED", be.name(), ps.name, pn,
					 ag.fails, ag.cases);
			}
			json_agg(be.name(), "lane_probe", ps.name, ps.family, plans[pi].path, ag);
		}
	}
}

/* -------------------------------------------------------------------------- */
/* 2. Dense GEMM sweep                                                        */
/* -------------------------------------------------------------------------- */

struct DenseKind {
	std::string name;
	const char *family;
	std::vector<std::pair<uint32_t, uint32_t>> shapes; /* (K, R) */
	std::vector<uint32_t> ms{std::begin(kDenseMs), std::end(kDenseMs)};
	std::function<std::unique_ptr<HostWeight>(uint32_t K, uint32_t R, uint64_t seed)> make;
};

std::vector<DenseKind> build_dense_kinds(const Options &o)
{
	std::vector<DenseKind> v;
	if (o.want_ggml()) {
		static const GgmlType types[] = {
			GgmlType::F32,     GgmlType::F16,     GgmlType::BF16,
			GgmlType::Q4_0,    GgmlType::Q4_1,    GgmlType::Q5_0,    GgmlType::Q5_1,    GgmlType::Q8_0,
			GgmlType::Q2_K,    GgmlType::Q3_K,    GgmlType::Q4_K,    GgmlType::Q5_K,    GgmlType::Q6_K,
			GgmlType::IQ1_S,   GgmlType::IQ1_M,   GgmlType::IQ2_XXS, GgmlType::IQ2_XS,  GgmlType::IQ2_S,
			GgmlType::IQ3_XXS, GgmlType::IQ3_S,   GgmlType::IQ4_NL,  GgmlType::IQ4_XS,
			GgmlType::TQ1_0,   GgmlType::TQ2_0,
			GgmlType::MXFP4,   GgmlType::NVFP4,
		};
		for (GgmlType t : types) {
			DenseKind k;
			k.name   = ggml_name(t);
			k.family = "ggml";
			const uint32_t bs = ggml_block_size(t);
			const bool plain  = (bs == 1u);
			const bool super  = (bs == 256u);
			k.shapes = {{256u, 192u}, {super ? 512u : 384u, 300u}};
			if (plain)
				k.shapes.push_back({195u, 131u}); /* odd K: K-tail / unaligned-vector coverage */
			k.make = [t](uint32_t K, uint32_t R, uint64_t seed) { return make_ggml_weight(t, K, R, seed, 0.3f); };
			v.push_back(std::move(k));
		}
		/* 2-plane GGML companion .scale dense coverage (subnormal-sensitive, negative, and K-quant scales). */
		struct ScaledSpec {
			GgmlType    type;
			float       scale;
			const char *name;
		};
		static const ScaledSpec scaled[] = {
			{GgmlType::NVFP4,  1e-4f,   "NVFP4_SCALED"},
			{GgmlType::TQ1_0, -0.375f,  "TQ1_0_SCALED"},
			{GgmlType::Q4_K,   0.015f,  "Q4_K_SCALED"},
		};
		for (const ScaledSpec &sc : scaled) {
			DenseKind k;
			k.name   = sc.name;
			k.family = "ggml";
			const bool super = (ggml_block_size(sc.type) == 256u);
			k.shapes = {{256u, 192u}, {super ? 512u : 384u, 300u}};
			k.make   = [sc](uint32_t K, uint32_t R, uint64_t seed) {
				return make_ggml_scaled_weight(sc.type, K, R, seed, 0.3f, sc.scale);
			};
			v.push_back(std::move(k));
		}
	}
	if (o.want_mlx()) {
		static const uint32_t bits_v[] = {2u, 3u, 4u, 5u, 6u, 8u};
		static const uint32_t gs_v[]   = {32u, 64u, 128u};
		static const PlaneDtype dts[]  = {PlaneDtype::F16, PlaneDtype::BF16};
		for (uint32_t bits : bits_v) {
			for (uint32_t gs : gs_v) {
				for (PlaneDtype dt : dts) {
					DenseKind k;
					k.name   = str_printf("MLX_Q%u_G%u_%s", bits, gs, plane_dtype_str(dt));
					k.family = "mlx";
					k.shapes = {{256u, 192u}, {384u, 300u}}; /* K % 128 == 0 for every group size */
					k.make   = [bits, gs, dt](uint32_t K, uint32_t R, uint64_t seed) {
						return make_mlx_weight(bits, gs, dt, K, R, seed, 0.3f);
					};
					v.push_back(std::move(k));
				}
			}
		}
	}
	if (o.want_fp8()) {
		struct F8 { PlaneLayout layout; PlaneDtype dt; uint16_t tr, tk; uint32_t phase; };
		static const F8 variants[] = {
			{PlaneLayout::Tiled2D,   PlaneDtype::F32,  128u, 128u, 0u},
			{PlaneLayout::Tiled2D,   PlaneDtype::BF16, 64u,  64u,  13u},
			{PlaneLayout::OutputVec, PlaneDtype::F16,  1u,   1u,   0u},
			{PlaneLayout::InputVec,  PlaneDtype::F32,  1u,   1u,   0u},
		};
		for (const F8 &f : variants) {
			DenseKind k;
			k.family = "fp8";
			k.shapes = {{256u, 192u}, {384u, 300u}, {195u, 131u}};
			k.make   = [f](uint32_t K, uint32_t R, uint64_t seed) {
				return make_fp8_weight(f.layout, f.dt, f.tr, f.tk, f.phase, K, R, seed, 0.3f);
			};
			auto probe = make_fp8_weight(f.layout, f.dt, f.tr, f.tk, f.phase, 64u, 64u, 1u, 0.3f);
			k.name = probe ? probe->name : std::string("FP8");
			v.push_back(std::move(k));
		}
	}
	if (o.want_exl3()) {
		struct E3 { Exl3Codebook cb; uint32_t halves; PlaneDtype dt; };
		static const E3 variants[] = {
			{Exl3Codebook::Inst3, 8u,  PlaneDtype::F16},
			{Exl3Codebook::Mcg,   6u,  PlaneDtype::BF16},
			{Exl3Codebook::Mcg,   8u,  PlaneDtype::F16},
			{Exl3Codebook::Mcg,   12u, PlaneDtype::F32},
			{Exl3Codebook::Mul1,  4u,  PlaneDtype::F16},
			{Exl3Codebook::Mul1,  5u,  PlaneDtype::F16},
			{Exl3Codebook::Mul1,  8u,  PlaneDtype::BF16},
		};
		for (const E3 &e : variants) {
			DenseKind k;
			k.family = "exl3";
			k.shapes = {{256u, 256u}, {512u, 384u}, {256u, 200u}}; /* (256, 200): N_pad = 256, svh Tiled2D(128, 1) */
			k.ms.assign(std::begin(kExl3DenseMs), std::end(kExl3DenseMs));
			k.make = [e](uint32_t K, uint32_t R, uint64_t seed) {
				return make_exl3_weight(K, R, e.halves, e.cb, e.dt, e.dt, seed, 0.45f, true);
			};
			auto probe = make_exl3_weight(128u, 128u, e.halves, e.cb, e.dt, e.dt, 1u, 0.45f, false);
			k.name = probe ? probe->name : std::string("EXL3");
			v.push_back(std::move(k));
		}
	}
	return v;
}

void run_dense_exact(GpuBackendOps &be, const Options &opt, const std::vector<PathPlan> &plans)
{
	const std::vector<DenseKind> kinds = build_dense_kinds(opt);
	const uint32_t rows = kMaxDenseM + 1u; /* +1 row so offset (x_byte_offset != 0) cases stay in bounds */
	for (size_t ki = 0u; ki < kinds.size(); ki++) {
		const DenseKind &kind = kinds[ki];
		std::vector<Agg> aggs(plans.size());
		bool build_failed = false;
		for (const auto &sh : kind.shapes) {
			const uint32_t K = sh.first, R = sh.second;
			const uint64_t seed = 0xD3A5E000ull + ki * 1315423911ull + K * 31ull + R;
			auto w = kind.make(K, R, seed);
			if (!w) {
				rep_fail("%s dense %s K=%u R=%u: failed to build weights", be.name(), kind.name.c_str(), K, R);
				build_failed = true;
				continue;
			}
			SplitMix64 rng(seed ^ 0x5851F42D4C957F2Dull);
			std::vector<float> xh(static_cast<size_t>(rows) * K), bh(R);
			for (float &f : xh)
				f = rng.uniform(-1.0f, 1.0f);
			for (float &f : bh)
				f = rng.uniform(-1.0f, 1.0f);
			Oracle o;
			compute_oracle(*w, xh, rows, o);
			if (!o.self_check_ok) {
				rep_fail("%s dense %s K=%u R=%u: CPU oracle dot_row disagrees with dequant_row (%.3e)",
					 be.name(), kind.name.c_str(), K, R, o.self_check_worst);
				build_failed = true;
				continue;
			}
			auto dw = be.upload_weight(*w);
			auto xd = be.upload_f32(xh.data(), xh.size());
			auto bd = be.upload_f32(bh.data(), bh.size());
			if (!dw || !xd || !bd) {
				rep_fail("%s dense %s K=%u R=%u: GPU upload rejected", be.name(), kind.name.c_str(), K, R);
				build_failed = true;
				continue;
			}
			for (size_t pi = 0u; pi < plans.size(); pi++) {
				if (!plans[pi].run)
					continue;
				const MatmulPath path = plans[pi].path;
				for (uint32_t M : kind.ms) {
					for (uint32_t has_bias = 0u; has_bias < 2u; has_bias++) {
						const uint32_t x_off = has_bias ? 1u : 0u;
						const Tol tol = pick_tol(be, path, *w, M);
						CaseResult cr = run_dense_case(be, *w, *dw, *xd, has_bias ? bd.get() : nullptr,
									       has_bias ? bh.data() : nullptr, o, M, x_off, path, tol);
						Agg &ag = aggs[pi];
						if (!cr.dispatched) {
							ag.cases++;
							ag.fails++;
							if (ag.fails <= 3u)
								rep_detail("%s dense %s path=%s M=%u K=%u R=%u bias=%u: dispatch failed rc=%d",
									   be.name(), kind.name.c_str(), matmul_path_name(path), M, K, R,
									   has_bias, cr.rc);
							continue;
						}
						ag.add(cr.st, tol);
						if (!cr.st.pass) {
							ag.fails++;
							if (ag.fails <= 3u)
								rep_detail("%s dense %s path=%s M=%u K=%u R=%u bias=%u [%s]:%s worst (m=%u, r=%u) got=%.7g ref=%.7g cos=%.7f",
									   be.name(), kind.name.c_str(), matmul_path_name(path), M, K, R,
									   has_bias, tol.name, cr.st.why.c_str(), cr.st.worst_m, cr.st.worst_r,
									   static_cast<double>(cr.st.worst_got), static_cast<double>(cr.st.worst_ref),
									   cr.st.cosine);
						}
					}
				}
			}
		}
		for (size_t pi = 0u; pi < plans.size(); pi++) {
			if (!plans[pi].run)
				continue;
			const Agg &ag = aggs[pi];
			const char *pn = matmul_path_name(plans[pi].path);
			if (ag.fails == 0u && ag.cases > 0u && !build_failed) {
				rep_pass("%s dense %-24s path=%-6s %3u cases  max_rel=%.2e  max_abs_norm=%.2e  rel_l2=%.2e  min_cos=%.7f  [%s]",
					 be.name(), kind.name.c_str(), pn, ag.cases, ag.max_rel, ag.max_abs_norm, ag.max_l2,
					 ag.min_cos, ag.tol_name.c_str());
			} else {
				rep_fail("%s dense %-24s path=%-6s %u/%u cases FAILED%s", be.name(), kind.name.c_str(), pn,
					 ag.fails, ag.cases, build_failed ? " (setup failure)" : "");
			}
			json_agg(be.name(), "dense", kind.name, kind.family, plans[pi].path, ag);
		}
	}
}

} /* namespace */

namespace {

/* -------------------------------------------------------------------------- */
/* Synthetic 1-layer qwen35moe checkpoints                                    */
/* -------------------------------------------------------------------------- */

struct MoeDims {
	uint32_t V = 64u, D = 256u, NE = 8u, TOPK = 2u, DFF_E = 256u, DFF_S = 256u;
	uint32_t SKH = 2u, SVH = 4u, SKD = 64u, SVD = 64u; /* Gated DeltaNet (linear attention) layer */
	uint32_t NH = 4u, NKV = 2u, HD = 64u, CONV_K = 4u;
	bool     shared_expert = true;
	uint32_t sinn() const { return SVH * SVD; }
	uint32_t sqkv() const { return 2u * SKH * SKD + sinn(); }
};

/* Magnitudes (max |w|): attention-side weights stay small so the router input is
 * dominated by the structured embedding; expert weights keep MoE output O(1). */
constexpr float kMagAttn = 0.03f;
constexpr float kMagExp  = 0.12f;
constexpr float kEmbedAmp = 0.8f;

/*
 * Embedding / router with a large routing margin. Unit vectors u[e] (one per expert);
 * token v embeds A * (u[v % NE] + u[(v + 1) % NE]) and router row e is u[e], so every
 * token's top-2 experts are exactly {v % NE, (v + 1) % NE} with a logit gap of ~10
 * vs <= ~1.5 for the rest. Kernel rounding therefore cannot flip routing, and the
 * routing pattern (balanced vs skewed) is fully controlled by the token ids.
 */
struct Structured {
	std::vector<float> embed;  /* V x D */
	std::vector<float> router; /* NE x D */
};

Structured make_structured(const MoeDims &d, float amp, uint64_t seed)
{
	SplitMix64 rng(seed);
	std::vector<float> u(static_cast<size_t>(d.NE) * d.D);
	for (uint32_t e = 0u; e < d.NE; e++) {
		double n2 = 0.0;
		for (uint32_t i = 0u; i < d.D; i++) {
			const float v = rng.uniform(-1.0f, 1.0f) + rng.uniform(-1.0f, 1.0f) +
					rng.uniform(-1.0f, 1.0f) + rng.uniform(-1.0f, 1.0f);
			u[static_cast<size_t>(e) * d.D + i] = v;
			n2 += static_cast<double>(v) * v;
		}
		const float inv = static_cast<float>(1.0 / std::sqrt(n2));
		for (uint32_t i = 0u; i < d.D; i++)
			u[static_cast<size_t>(e) * d.D + i] *= inv;
	}
	Structured s;
	s.router = u;
	s.embed.resize(static_cast<size_t>(d.V) * d.D);
	for (uint32_t v = 0u; v < d.V; v++) {
		const uint32_t c1 = v % d.NE, c2 = (v + 1u) % d.NE;
		for (uint32_t i = 0u; i < d.D; i++)
			s.embed[static_cast<size_t>(v) * d.D + i] =
				amp * (u[static_cast<size_t>(c1) * d.D + i] + u[static_cast<size_t>(c2) * d.D + i]) +
				0.01f * amp * rng.uniform(-1.0f, 1.0f);
	}
	return s;
}

/* Random (unstructured) embedding / router for the performance model. */
Structured make_random_tables(const MoeDims &d, uint64_t seed)
{
	SplitMix64 rng(seed);
	Structured s;
	s.embed.resize(static_cast<size_t>(d.V) * d.D);
	s.router.resize(static_cast<size_t>(d.NE) * d.D);
	for (float &v : s.embed)
		v = rng.uniform(-0.1f, 0.1f);
	for (float &v : s.router)
		v = rng.uniform(-0.3f, 0.3f);
	return s;
}

/* ---- GGUF writer (streams tensor payloads; header kept in memory) -------- */

class GgufBuilder {
public:
	void kv_string(const std::string &k, const std::string &v)
	{
		Kv kv;
		kv.key = k; kv.type = GgufValType::String; kv.str = v;
		kvs_.push_back(std::move(kv));
	}
	void kv_u32(const std::string &k, uint32_t v)
	{
		Kv kv;
		kv.key = k; kv.type = GgufValType::Uint32; kv.u32 = v;
		kvs_.push_back(std::move(kv));
	}
	void kv_f32(const std::string &k, float v)
	{
		Kv kv;
		kv.key = k; kv.type = GgufValType::Float32; kv.f32 = v;
		kvs_.push_back(std::move(kv));
	}
	void kv_str_array(const std::string &k, const std::vector<std::string> &v)
	{
		Kv kv;
		kv.key = k; kv.type = GgufValType::Array; kv.arr = v;
		kvs_.push_back(std::move(kv));
	}
	void tensor(const std::string &name, GgmlType t, std::vector<uint64_t> dims, std::vector<uint8_t> bytes)
	{
		T tn;
		tn.name = name; tn.type = t; tn.dims = std::move(dims); tn.bytes = std::move(bytes);
		tensors_.push_back(std::move(tn));
	}
	void tensor_f32(const std::string &name, std::vector<uint64_t> dims, const std::vector<float> &vals)
	{
		std::vector<uint8_t> b(vals.size() * 4u);
		std::memcpy(b.data(), vals.data(), b.size());
		tensor(name, GgmlType::F32, std::move(dims), std::move(b));
	}
	void tensor_f16(const std::string &name, std::vector<uint64_t> dims, const std::vector<float> &vals)
	{
		std::vector<uint8_t> b(vals.size() * 2u);
		for (size_t i = 0u; i < vals.size(); i++)
			write_u16_le(b.data() + i * 2u, f32_to_f16(vals[i]));
		tensor(name, GgmlType::F16, std::move(dims), std::move(b));
	}

	bool write(const fs::path &path) const
	{
		std::vector<uint8_t> hdr;
		auto put_u32 = [&](uint32_t v) { uint8_t b[4]; std::memcpy(b, &v, 4); hdr.insert(hdr.end(), b, b + 4); };
		auto put_u64 = [&](uint64_t v) { uint8_t b[8]; std::memcpy(b, &v, 8); hdr.insert(hdr.end(), b, b + 8); };
		auto put_str = [&](const std::string &s) { put_u64(s.size()); hdr.insert(hdr.end(), s.begin(), s.end()); };
		put_u32(0x46554747u); /* "GGUF" */
		put_u32(3u);
		put_u64(tensors_.size());
		put_u64(kvs_.size());
		for (const Kv &kv : kvs_) {
			put_str(kv.key);
			put_u32(static_cast<uint32_t>(kv.type));
			switch (kv.type) {
			case GgufValType::String:  put_str(kv.str); break;
			case GgufValType::Uint32:  put_u32(kv.u32); break;
			case GgufValType::Float32: { uint32_t b; std::memcpy(&b, &kv.f32, 4); put_u32(b); break; }
			case GgufValType::Array:
				put_u32(static_cast<uint32_t>(GgufValType::String));
				put_u64(kv.arr.size());
				for (const auto &s : kv.arr)
					put_str(s);
				break;
			default:
				return false;
			}
		}
		constexpr size_t kAlign = 32u;
		auto align_up = [](size_t x) { return (x + kAlign - 1u) & ~(kAlign - 1u); };
		size_t rel = 0u;
		std::vector<size_t> offs;
		for (const T &t : tensors_) {
			rel = align_up(rel);
			offs.push_back(rel);
			put_str(t.name);
			put_u32(static_cast<uint32_t>(t.dims.size()));
			for (uint64_t dd : t.dims)
				put_u64(dd);
			put_u32(static_cast<uint32_t>(t.type));
			put_u64(rel);
			rel += t.bytes.size();
		}
		const size_t data_base = align_up(hdr.size());
		std::ofstream f(path, std::ios::binary);
		if (!f)
			return false;
		f.write(reinterpret_cast<const char *>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
		static const char zeros[kAlign] = {0};
		size_t pos = hdr.size();
		auto pad_to = [&](size_t target) {
			while (pos < target) {
				const size_t n = std::min(target - pos, sizeof(zeros));
				f.write(zeros, static_cast<std::streamsize>(n));
				pos += n;
			}
		};
		for (size_t i = 0u; i < tensors_.size(); i++) {
			pad_to(data_base + offs[i]);
			f.write(reinterpret_cast<const char *>(tensors_[i].bytes.data()),
				static_cast<std::streamsize>(tensors_[i].bytes.size()));
			pos += tensors_[i].bytes.size();
		}
		return f.good();
	}

private:
	struct Kv {
		std::string key;
		GgufValType type = GgufValType::String;
		std::string str;
		uint32_t    u32 = 0u;
		float       f32 = 0.0f;
		std::vector<std::string> arr;
	};
	struct T {
		std::string           name;
		GgmlType              type = GgmlType::F32;
		std::vector<uint64_t> dims;
		std::vector<uint8_t>  bytes;
	};
	std::vector<Kv> kvs_;
	std::vector<T>  tensors_;
};

std::vector<uint8_t> ggml_rows(GgmlType t, uint32_t K, uint32_t rows, SplitMix64 &rng, float mag)
{
	std::vector<uint8_t> b(ggml_row_nbytes(t, K) * rows);
	fill_ggml_rows(t, K, rows, rng, mag, b.data());
	return b;
}

std::vector<float> filled(size_t n, float v)
{
	return std::vector<float>(n, v);
}

enum class MoeScaleMode : uint8_t {
	None,
	PerExpertF32, /* F32 [NE] companion .scale on expert tensors + F32 [1] .input_scale */
	SharedF16,    /* F16 [1] companion .scale on expert tensors + dense attn_qkv.scale */
};

/* Qwen3.5-MoE GGUF: 1 linear-attention layer + routed experts (+ optional shared expert & .scale). */
bool emit_gguf_model(const MoeDims &d, GgmlType ex_type, bool fused, const Structured &st, uint64_t seed,
		     const fs::path &path, MoeScaleMode scale_mode = MoeScaleMode::None)
{
	SplitMix64 rng(seed);
	GgufBuilder g;
	g.kv_string("general.architecture", "qwen35moe");
	g.kv_u32("qwen35moe.block_count", 1u);
	g.kv_u32("qwen35moe.embedding_length", d.D);
	g.kv_u32("qwen35moe.expert_count", d.NE);
	g.kv_u32("qwen35moe.expert_used_count", d.TOPK);
	g.kv_u32("qwen35moe.expert_feed_forward_length", d.DFF_E);
	if (d.shared_expert)
		g.kv_u32("qwen35moe.expert_shared_feed_forward_length", d.DFF_S);
	g.kv_u32("qwen35moe.attention.head_count", d.NH);
	g.kv_u32("qwen35moe.attention.head_count_kv", d.NKV);
	g.kv_u32("qwen35moe.attention.key_length", d.HD);
	g.kv_u32("qwen35moe.rope.dimension_count", d.HD / 2u);
	g.kv_u32("qwen35moe.full_attention_interval", 4u);
	g.kv_u32("qwen35moe.ssm.conv_kernel", d.CONV_K);
	g.kv_u32("qwen35moe.ssm.state_size", d.SKD);
	g.kv_u32("qwen35moe.ssm.group_count", d.SKH);
	g.kv_u32("qwen35moe.ssm.time_step_rank", d.SVH);
	g.kv_u32("qwen35moe.ssm.inner_size", d.sinn());
	g.kv_u32("qwen35moe.context_length", 512u);
	g.kv_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
	g.kv_f32("qwen35moe.rope.freq_base", 1.0e7f);
	g.kv_string("tokenizer.ggml.model", "gpt2");
	std::vector<std::string> toks(d.V);
	for (uint32_t i = 0u; i < d.V; i++)
		toks[i] = "t" + std::to_string(i);
	g.kv_str_array("tokenizer.ggml.tokens", toks);
	g.kv_u32("tokenizer.ggml.eos_token_id", 1u);

	const uint64_t D = d.D, V = d.V, NE = d.NE, F = d.DFF_E, FS = d.DFF_S, SQ = d.sqkv(), SI = d.sinn();
	g.tensor_f32("token_embd.weight", {D, V}, st.embed);
	g.tensor_f32("output_norm.weight", {D}, filled(D, 1.0f));
	const std::string p = "blk.0.";
	g.tensor_f32(p + "attn_norm.weight", {D}, filled(D, 1.0f));
	g.tensor_f32(p + "post_attention_norm.weight", {D}, filled(D, 1.0f));
	g.tensor(p + "attn_qkv.weight", GgmlType::Q8_0, {D, SQ}, ggml_rows(GgmlType::Q8_0, d.D, d.sqkv(), rng, kMagAttn));
	g.tensor(p + "attn_gate.weight", GgmlType::Q8_0, {D, SI}, ggml_rows(GgmlType::Q8_0, d.D, d.sinn(), rng, kMagAttn));
	std::vector<float> ab(static_cast<size_t>(D) * d.SVH);
	for (float &v : ab)
		v = rng.uniform(-0.02f, 0.02f);
	g.tensor_f32(p + "ssm_alpha.weight", {D, d.SVH}, ab);
	for (float &v : ab)
		v = rng.uniform(-0.02f, 0.02f);
	g.tensor_f32(p + "ssm_beta.weight", {D, d.SVH}, ab);
	std::vector<float> dtb(d.SVH), ssa(d.SVH);
	for (uint32_t h = 0u; h < d.SVH; h++) {
		dtb[h] = 0.05f * static_cast<float>(h + 1u);
		ssa[h] = -0.4f - 0.1f * static_cast<float>(h);
	}
	g.tensor_f32(p + "ssm_dt.bias", {d.SVH}, dtb);
	g.tensor_f32(p + "ssm_a", {d.SVH}, ssa);
	std::vector<float> conv(static_cast<size_t>(d.CONV_K) * SQ);
	for (float &v : conv)
		v = rng.uniform(-0.2f, 0.2f);
	g.tensor_f32(p + "ssm_conv1d.weight", {d.CONV_K, SQ}, conv);
	g.tensor_f32(p + "ssm_norm.weight", {d.SVD}, filled(d.SVD, 1.0f));
	g.tensor(p + "ssm_out.weight", GgmlType::Q8_0, {SI, D}, ggml_rows(GgmlType::Q8_0, d.sinn(), d.D, rng, kMagAttn));

	g.tensor_f32(p + "ffn_gate_inp.weight", {D, NE}, st.router);
	if (fused) {
		g.tensor(p + "ffn_gate_up_exps.weight", ex_type, {D, 2u * F, NE},
			 ggml_rows(ex_type, d.D, 2u * d.DFF_E * d.NE, rng, kMagExp));
	} else {
		g.tensor(p + "ffn_gate_exps.weight", ex_type, {D, F, NE}, ggml_rows(ex_type, d.D, d.DFF_E * d.NE, rng, kMagExp));
		g.tensor(p + "ffn_up_exps.weight", ex_type, {D, F, NE}, ggml_rows(ex_type, d.D, d.DFF_E * d.NE, rng, kMagExp));
	}
	g.tensor(p + "ffn_down_exps.weight", ex_type, {F, D, NE}, ggml_rows(ex_type, d.DFF_E, d.D * d.NE, rng, kMagExp));
	if (scale_mode == MoeScaleMode::PerExpertF32) {
		std::vector<float> exp_s(d.NE), down_s(d.NE);
		for (uint32_t e = 0u; e < d.NE; e++) {
			const float sign = (e & 1u) ? -1.0f : 1.0f;
			exp_s[e]  = sign * (0.25f + 0.12f * static_cast<float>(e));
			down_s[e] = -sign * (0.30f + 0.09f * static_cast<float>(e));
		}
		if (fused) {
			g.tensor_f32(p + "ffn_gate_up_exps.scale", {NE}, exp_s);
			g.tensor_f32(p + "ffn_gate_up_exps.input_scale", {1u}, {0.5f});
		} else {
			g.tensor_f32(p + "ffn_gate_exps.scale", {NE}, exp_s);
			g.tensor_f32(p + "ffn_up_exps.scale", {NE}, exp_s);
		}
		g.tensor_f32(p + "ffn_down_exps.scale", {NE}, down_s);
	} else if (scale_mode == MoeScaleMode::SharedF16) {
		g.tensor_f16(p + "attn_qkv.scale", {1u}, {-0.625f});
		if (fused) {
			g.tensor_f16(p + "ffn_gate_up_exps.scale", {1u}, {0.375f});
		} else {
			g.tensor_f16(p + "ffn_gate_exps.scale", {1u}, {0.375f});
			g.tensor_f16(p + "ffn_up_exps.scale", {1u}, {-0.5f});
		}
		g.tensor_f16(p + "ffn_down_exps.scale", {1u}, {0.75f});
	}
	if (d.shared_expert) {
		std::vector<float> sg(D);
		for (float &v : sg)
			v = rng.uniform(-0.05f, 0.05f);
		g.tensor_f32(p + "ffn_gate_inp_shexp.weight", {D}, sg);
		g.tensor(p + "ffn_gate_shexp.weight", GgmlType::Q8_0, {D, FS}, ggml_rows(GgmlType::Q8_0, d.D, d.DFF_S, rng, kMagExp));
		g.tensor(p + "ffn_up_shexp.weight", GgmlType::Q8_0, {D, FS}, ggml_rows(GgmlType::Q8_0, d.D, d.DFF_S, rng, kMagExp));
		g.tensor(p + "ffn_down_shexp.weight", GgmlType::Q8_0, {FS, D}, ggml_rows(GgmlType::Q8_0, d.DFF_S, d.D, rng, kMagExp));
	}
	return g.write(path);
}

/* ---- safetensors writer + HF-layout (MLX / FP8) emitters ------------------ */

struct SfTensor {
	std::string           name, dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t>  bytes;
};

bool write_safetensors(const fs::path &path, const std::vector<SfTensor> &tensors)
{
	JsonValue hdr = JsonValue::make_object();
	size_t off = 0u;
	for (const auto &t : tensors) {
		JsonValue e = JsonValue::make_object();
		e["dtype"] = t.dtype;
		JsonValue sh = JsonValue::make_array();
		for (uint64_t x : t.shape)
			sh.push_back(static_cast<int64_t>(x));
		e["shape"] = std::move(sh);
		JsonValue offs = JsonValue::make_array();
		offs.push_back(static_cast<int64_t>(off));
		offs.push_back(static_cast<int64_t>(off + t.bytes.size()));
		e["data_offsets"] = std::move(offs);
		hdr[t.name] = std::move(e);
		off += t.bytes.size();
	}
	std::string hstr = json_stringify(hdr);
	while ((hstr.size() % 8u) != 0u)
		hstr.push_back(' ');
	std::ofstream f(path, std::ios::binary);
	if (!f)
		return false;
	const uint64_t hlen = hstr.size();
	f.write(reinterpret_cast<const char *>(&hlen), 8);
	f.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
	for (const auto &t : tensors)
		f.write(reinterpret_cast<const char *>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
	return f.good();
}

bool write_text_file(const fs::path &path, const std::string &s)
{
	std::ofstream f(path, std::ios::binary);
	if (!f)
		return false;
	f.write(s.data(), static_cast<std::streamsize>(s.size()));
	return f.good();
}

void sf_float(std::vector<SfTensor> &ts, const std::string &name, std::vector<uint64_t> shape,
	      const std::vector<float> &vals, PlaneDtype dt)
{
	SfTensor t;
	t.name  = name;
	t.dtype = (dt == PlaneDtype::F32) ? "F32" : (dt == PlaneDtype::F16) ? "F16" : "BF16";
	t.shape = std::move(shape);
	t.bytes.resize(vals.size() * plane_dtype_bytes(dt));
	for (size_t i = 0u; i < vals.size(); i++)
		write_plane_float(t.bytes, i, dt, vals[i]);
	ts.push_back(std::move(t));
}

JsonValue hf_text_config(const MoeDims &d)
{
	JsonValue tc = JsonValue::make_object();
	tc["model_type"]                      = "qwen3_5_moe_text";
	tc["vocab_size"]                      = static_cast<int64_t>(d.V);
	tc["num_hidden_layers"]               = 1;
	tc["hidden_size"]                     = static_cast<int64_t>(d.D);
	tc["num_attention_heads"]             = static_cast<int64_t>(d.NH);
	tc["num_key_value_heads"]             = static_cast<int64_t>(d.NKV);
	tc["head_dim"]                        = static_cast<int64_t>(d.HD);
	tc["rms_norm_eps"]                    = 1e-6;
	tc["tie_word_embeddings"]             = true;
	tc["full_attention_interval"]         = 4;
	tc["linear_conv_kernel_dim"]          = static_cast<int64_t>(d.CONV_K);
	tc["linear_num_key_heads"]            = static_cast<int64_t>(d.SKH);
	tc["linear_num_value_heads"]          = static_cast<int64_t>(d.SVH);
	tc["linear_key_head_dim"]             = static_cast<int64_t>(d.SKD);
	tc["linear_value_head_dim"]           = static_cast<int64_t>(d.SVD);
	tc["num_experts"]                     = static_cast<int64_t>(d.NE);
	tc["num_experts_per_tok"]             = static_cast<int64_t>(d.TOPK);
	tc["moe_intermediate_size"]           = static_cast<int64_t>(d.DFF_E);
	tc["shared_expert_intermediate_size"] = static_cast<int64_t>(d.DFF_S);
	JsonValue lt = JsonValue::make_array();
	lt.push_back("linear_attention");
	tc["layer_types"] = std::move(lt);
	return tc;
}

/* Tensors shared by the MLX and FP8 HF layouts (everything not format-quantized). */
void hf_common_tensors(std::vector<SfTensor> &ts, const MoeDims &d, const Structured &st, SplitMix64 &rng,
		       float norm_value)
{
	const std::string pre = "language_model.model.";
	const std::string p0  = pre + "layers.0.";
	sf_float(ts, pre + "embed_tokens.weight", {d.V, d.D}, st.embed, PlaneDtype::BF16);
	sf_float(ts, pre + "norm.weight", {d.D}, filled(d.D, norm_value), PlaneDtype::BF16);
	sf_float(ts, p0 + "input_layernorm.weight", {d.D}, filled(d.D, norm_value), PlaneDtype::BF16);
	sf_float(ts, p0 + "post_attention_layernorm.weight", {d.D}, filled(d.D, norm_value), PlaneDtype::BF16);
	std::vector<float> conv(static_cast<size_t>(d.sqkv()) * d.CONV_K);
	for (float &v : conv)
		v = rng.uniform(-0.2f, 0.2f);
	sf_float(ts, p0 + "linear_attn.conv1d.weight", {d.sqkv(), d.CONV_K, 1u}, conv, PlaneDtype::BF16);
	std::vector<float> alog(d.SVH), dtb(d.SVH);
	for (uint32_t h = 0u; h < d.SVH; h++) {
		alog[h] = -1.0f - 0.2f * static_cast<float>(h);
		dtb[h]  = 0.05f * static_cast<float>(h + 1u);
	}
	sf_float(ts, p0 + "linear_attn.A_log", {d.SVH}, alog, PlaneDtype::F32);
	sf_float(ts, p0 + "linear_attn.dt_bias", {d.SVH}, dtb, PlaneDtype::BF16);
	sf_float(ts, p0 + "linear_attn.norm.weight", {d.SVD}, filled(d.SVD, 1.0f), PlaneDtype::BF16);
	sf_float(ts, p0 + "mlp.gate.weight", {d.NE, d.D}, st.router, PlaneDtype::BF16);
	if (d.shared_expert) {
		std::vector<float> sg(d.D);
		for (float &v : sg)
			v = rng.uniform(-0.05f, 0.05f);
		sf_float(ts, p0 + "mlp.shared_expert_gate.weight", {1u, d.D}, sg, PlaneDtype::BF16);
	}
}

bool emit_mlx_model(const MoeDims &d, const Structured &st, uint64_t seed, const fs::path &dir,
		    bool mixed_precision = false)
{
	SplitMix64 rng(seed);
	const uint32_t def_bits = mixed_precision ? 3u : 4u;
	const uint32_t def_gs   = 64u;
	std::vector<SfTensor> ts;
	hf_common_tensors(ts, d, st, rng, 1.0f /* MLX-converted Qwen3.5 checkpoints pre-bake the +1 */);
	const std::string p0 = "language_model.model.layers.0.";
	JsonValue qcfg = JsonValue::make_object();
	qcfg["bits"]       = static_cast<int64_t>(def_bits);
	qcfg["group_size"] = static_cast<int64_t>(def_gs);
	qcfg["mode"]       = "affine";
	auto add_q = [&](const std::string &stem, std::vector<uint64_t> lead, uint32_t rows, uint32_t K, float mag,
			 uint32_t bits, uint32_t gs) {
		uint64_t total_rows = rows;
		for (uint64_t l : lead)
			total_rows *= l;
		MlxPlanes mp;
		gen_mlx_planes(bits, gs, PlaneDtype::BF16, K, static_cast<uint32_t>(total_rows), rng, mag, 0u, mp);
		std::vector<uint64_t> wshape = lead, sshape = lead;
		wshape.push_back(rows);
		sshape.push_back(rows);
		wshape.push_back((K >> 5) * bits);
		sshape.push_back(K / gs);
		SfTensor w;
		w.name = stem + ".weight"; w.dtype = "U32"; w.shape = wshape; w.bytes = std::move(mp.w);
		SfTensor s;
		s.name = stem + ".scales"; s.dtype = "BF16"; s.shape = sshape; s.bytes = std::move(mp.s);
		SfTensor b;
		b.name = stem + ".biases"; b.dtype = "BF16"; b.shape = sshape; b.bytes = std::move(mp.b);
		ts.push_back(std::move(w));
		ts.push_back(std::move(s));
		ts.push_back(std::move(b));
		if (mixed_precision && (bits != def_bits || gs != def_gs)) {
			JsonValue ov = JsonValue::make_object();
			ov["bits"]       = static_cast<int64_t>(bits);
			ov["group_size"] = static_cast<int64_t>(gs);
			qcfg[stem] = std::move(ov);
		}
	};
	add_q(p0 + "linear_attn.in_proj_qkv", {}, d.sqkv(), d.D, kMagAttn,
	      mixed_precision ? 6u : def_bits, mixed_precision ? 64u : def_gs);
	add_q(p0 + "linear_attn.in_proj_z", {}, d.sinn(), d.D, kMagAttn,
	      mixed_precision ? 5u : def_bits, mixed_precision ? 32u : def_gs);
	add_q(p0 + "linear_attn.in_proj_a", {}, d.SVH, d.D, kMagAttn,
	      mixed_precision ? 8u : def_bits, mixed_precision ? 64u : def_gs);
	add_q(p0 + "linear_attn.in_proj_b", {}, d.SVH, d.D, kMagAttn,
	      mixed_precision ? 4u : def_bits, mixed_precision ? 32u : def_gs);
	add_q(p0 + "linear_attn.out_proj", {}, d.D, d.sinn(), kMagAttn,
	      mixed_precision ? 2u : def_bits, mixed_precision ? 64u : def_gs);
	add_q(p0 + "mlp.switch_mlp.gate_proj", {d.NE}, d.DFF_E, d.D, kMagExp,
	      mixed_precision ? 3u : def_bits, mixed_precision ? 128u : def_gs);
	add_q(p0 + "mlp.switch_mlp.up_proj", {d.NE}, d.DFF_E, d.D, kMagExp,
	      mixed_precision ? 3u : def_bits, mixed_precision ? 64u : def_gs);
	add_q(p0 + "mlp.switch_mlp.down_proj", {d.NE}, d.D, d.DFF_E, kMagExp,
	      mixed_precision ? 5u : def_bits, mixed_precision ? 64u : def_gs);
	if (d.shared_expert) {
		add_q(p0 + "mlp.shared_expert.gate_proj", {}, d.DFF_S, d.D, kMagExp,
		      mixed_precision ? 6u : def_bits, mixed_precision ? 32u : def_gs);
		add_q(p0 + "mlp.shared_expert.up_proj", {}, d.DFF_S, d.D, kMagExp,
		      mixed_precision ? 5u : def_bits, mixed_precision ? 64u : def_gs);
		add_q(p0 + "mlp.shared_expert.down_proj", {}, d.D, d.DFF_S, kMagExp,
		      mixed_precision ? 4u : def_bits, mixed_precision ? 64u : def_gs);
	}

	JsonValue root = JsonValue::make_object();
	root["model_type"]   = "qwen3_5_moe";
	root["quantization"] = std::move(qcfg);
	root["text_config"]  = hf_text_config(d);
	return write_text_file(dir / "config.json", json_stringify(root)) &&
	       write_safetensors(dir / "model.safetensors", ts);
}

bool emit_fp8_model(const MoeDims &d, const Structured &st, uint64_t seed, const fs::path &dir)
{
	SplitMix64 rng(seed);
	const uint16_t tile = 128u;
	std::vector<SfTensor> ts;
	hf_common_tensors(ts, d, st, rng, 0.0f /* HF zero-centered norms: effective weight 1 + w */);
	const std::string p0 = "language_model.model.layers.0.";
	auto add_f8 = [&](const std::string &stem, uint32_t rows, uint32_t K, float mag) {
		Fp8Planes fp;
		gen_fp8_planes(PlaneLayout::Tiled2D, PlaneDtype::F32, tile, tile, K, rows, rng, mag, 0u, fp);
		SfTensor w;
		w.name = stem + ".weight"; w.dtype = "F8_E4M3"; w.shape = {rows, K}; w.bytes = std::move(fp.w);
		SfTensor s;
		s.name = stem + ".weight_scale_inv"; s.dtype = "F32";
		s.shape = {(rows + tile - 1u) / tile, (K + tile - 1u) / tile};
		s.bytes = std::move(fp.s);
		ts.push_back(std::move(w));
		ts.push_back(std::move(s));
	};
	add_f8(p0 + "linear_attn.in_proj_qkv", d.sqkv(), d.D, kMagAttn);
	add_f8(p0 + "linear_attn.in_proj_z", d.sinn(), d.D, kMagAttn);
	add_f8(p0 + "linear_attn.in_proj_a", d.SVH, d.D, kMagAttn);
	add_f8(p0 + "linear_attn.in_proj_b", d.SVH, d.D, kMagAttn);
	add_f8(p0 + "linear_attn.out_proj", d.D, d.sinn(), kMagAttn);
	for (uint32_t e = 0u; e < d.NE; e++) {
		const std::string ep = p0 + "mlp.experts." + std::to_string(e) + ".";
		add_f8(ep + "gate_proj", d.DFF_E, d.D, kMagExp);
		add_f8(ep + "up_proj", d.DFF_E, d.D, kMagExp);
		add_f8(ep + "down_proj", d.D, d.DFF_E, kMagExp);
	}
	if (d.shared_expert) {
		add_f8(p0 + "mlp.shared_expert.gate_proj", d.DFF_S, d.D, kMagExp);
		add_f8(p0 + "mlp.shared_expert.up_proj", d.DFF_S, d.D, kMagExp);
		add_f8(p0 + "mlp.shared_expert.down_proj", d.D, d.DFF_S, kMagExp);
	}

	JsonValue wbs = JsonValue::make_array();
	wbs.push_back(static_cast<int64_t>(tile));
	wbs.push_back(static_cast<int64_t>(tile));
	JsonValue qcfg = JsonValue::make_object();
	qcfg["quant_method"]      = "fp8";
	qcfg["fmt"]               = "e4m3";
	qcfg["activation_scheme"] = "dynamic";
	qcfg["weight_block_size"] = std::move(wbs);
	JsonValue root = JsonValue::make_object();
	root["model_type"]          = "qwen3_5_moe";
	root["text_config"]         = hf_text_config(d);
	root["quantization_config"] = std::move(qcfg);
	return write_text_file(dir / "config.json", json_stringify(root)) &&
	       write_safetensors(dir / "model.safetensors", ts);
}

/* ---- EXL3 safetensors emitter + fused gate_up adapter --------------------- */

struct Exl3Cfg {
	uint32_t     halves;
	Exl3Codebook cb;
	PlaneDtype   suh_dt, svh_dt;
};

/*
 * Appends <stem>.{trellis,suh,svh[,mcg|mul1]}: random trellis words and +-[0.5, 1] * mag vectors.
 * A non-null su_in reuses that suh vector (fused gate / up share one input rotation); su_out receives
 * the suh vector used.
 */
void sf_exl3_projection(std::vector<SfTensor> &ts, const std::string &stem, uint32_t R, uint32_t K,
			const Exl3Cfg &c, SplitMix64 &rng, float mag, const std::vector<float> *su_in = nullptr,
			std::vector<float> *su_out = nullptr)
{
	const uint32_t n_pad = ceil_128(R);
	SfTensor tr;
	tr.name  = stem + ".trellis";
	tr.dtype = "I16";
	tr.shape = {K / 16u, n_pad / 16u, 8u * c.halves};
	tr.bytes.resize(static_cast<size_t>(exl3_trellis_nbytes(K, n_pad, c.halves)));
	rng.fill_bytes(tr.bytes.data(), tr.bytes.size());
	ts.push_back(std::move(tr));
	std::vector<float> su(K), sv(n_pad);
	if (su_in) {
		su = *su_in;
	} else {
		for (float &v : su) {
			const float sgn = rng.below(2u) ? -1.0f : 1.0f;
			v = sgn * rng.uniform(0.5f * mag, mag);
		}
	}
	for (float &v : sv) {
		const float sgn = rng.below(2u) ? -1.0f : 1.0f;
		v = sgn * rng.uniform(0.5f * mag, mag);
	}
	sf_float(ts, stem + ".suh", {K}, su, c.suh_dt);
	sf_float(ts, stem + ".svh", {n_pad}, sv, c.svh_dt);
	if (su_out)
		*su_out = su;
	if (c.cb != Exl3Codebook::Inst3) {
		SfTensor mk;
		mk.name  = stem + (c.cb == Exl3Codebook::Mcg ? ".mcg" : ".mul1");
		mk.dtype = "F16";
		mk.shape = {0u};
		ts.push_back(std::move(mk));
	}
}

/*
 * Qwen3.5-MoE EXL3 safetensors directory: 1 linear-attention layer + routed experts + gated shared
 * expert with mixed codebooks / widths / scale dtypes. The loader recovers a logical row count
 * below N_pad only for the LM head, so every projection is a multiple of 128 rows except the tiny
 * in_proj_a / in_proj_b (R = 4; left BF16 like real checkpoints) and the untied EXL3 lm_head
 * (V = 64 -> N_pad = 128, svh Tiled2D). Every expert's gate / up projection shares one configuration
 * AND one suh vector, so the fused [gate | up] layout served by Exl3FusedGateUpStore is bit-equivalent
 * to the separate tensors and one CpuRefBackend reference serves both layouts.
 */
bool emit_exl3_model(const MoeDims &d, const Structured &st, uint64_t seed, const fs::path &dir)
{
	SplitMix64 rng(seed);
	std::vector<SfTensor> ts;
	hf_common_tensors(ts, d, st, rng, 0.0f /* HF zero-centered norms */);
	const std::string p0 = "language_model.model.layers.0.";
	constexpr float kMagA = 0.15f, kMagE = 0.3f;
	auto proj = [&](const std::string &stem, uint32_t rows, uint32_t K, const Exl3Cfg &c, float mag) {
		sf_exl3_projection(ts, stem, rows, K, c, rng, mag);
	};
	proj(p0 + "linear_attn.in_proj_qkv", d.sqkv(), d.D, {8u, Exl3Codebook::Mcg,   PlaneDtype::F16,  PlaneDtype::F16}, kMagA);
	proj(p0 + "linear_attn.in_proj_z",   d.sinn(), d.D, {6u, Exl3Codebook::Inst3, PlaneDtype::F16,  PlaneDtype::BF16}, kMagA);
	for (const char *ab : {"linear_attn.in_proj_a", "linear_attn.in_proj_b"}) {
		std::vector<float> w(static_cast<size_t>(d.SVH) * d.D);
		for (float &v : w)
			v = rng.uniform(-0.02f, 0.02f);
		sf_float(ts, p0 + ab + ".weight", {d.SVH, d.D}, w, PlaneDtype::BF16);
	}
	proj(p0 + "linear_attn.out_proj",    d.D, d.sinn(), {5u, Exl3Codebook::Mul1,  PlaneDtype::F32,  PlaneDtype::F16}, kMagA);
	const Exl3Cfg gu = {8u, Exl3Codebook::Mcg,  PlaneDtype::F16, PlaneDtype::F16};
	const Exl3Cfg dn = {7u, Exl3Codebook::Mul1, PlaneDtype::F32, PlaneDtype::F16};
	for (uint32_t e = 0u; e < d.NE; e++) {
		const std::string ep = p0 + "mlp.experts." + std::to_string(e) + ".";
		std::vector<float> su;
		sf_exl3_projection(ts, ep + "gate_proj", d.DFF_E, d.D, gu, rng, kMagE, nullptr, &su);
		sf_exl3_projection(ts, ep + "up_proj", d.DFF_E, d.D, gu, rng, kMagE, &su);
		sf_exl3_projection(ts, ep + "down_proj", d.D, d.DFF_E, dn, rng, kMagE);
	}
	if (d.shared_expert) {
		proj(p0 + "mlp.shared_expert.gate_proj", d.DFF_S, d.D, {8u, Exl3Codebook::Inst3, PlaneDtype::F16, PlaneDtype::F16}, kMagE);
		proj(p0 + "mlp.shared_expert.up_proj",   d.DFF_S, d.D, {8u, Exl3Codebook::Inst3, PlaneDtype::F16, PlaneDtype::F16}, kMagE);
		proj(p0 + "mlp.shared_expert.down_proj", d.D, d.DFF_S, {6u, Exl3Codebook::Mcg,   PlaneDtype::F16, PlaneDtype::F16}, kMagE);
	}
	/* untied, padded head: V = 64 logical rows in an N_pad = 128 trellis */
	sf_exl3_projection(ts, "language_model.lm_head", d.V, d.D, {7u, Exl3Codebook::Mul1, PlaneDtype::F16, PlaneDtype::F16},
			   rng, 0.25f);
	JsonValue qcfg = JsonValue::make_object();
	qcfg["quant_method"] = "exl3";
	qcfg["version"]      = 1;
	JsonValue root = JsonValue::make_object();
	root["model_type"]          = "qwen3_5_moe";
	JsonValue tcfg = hf_text_config(d);
	tcfg["tie_word_embeddings"] = false;
	root["text_config"]         = std::move(tcfg);
	root["quantization_config"] = std::move(qcfg);
	return write_text_file(dir / "config.json", json_stringify(root)) &&
	       write_safetensors(dir / "model.safetensors", ts);
}

/*
 * EXL3 checkpoints carry per-expert gate_proj / up_proj stems, so the loader never produces the fused
 * `ffn_gate_up_exps.weight` layout the backends accept. This adapter serves exactly that layout from the
 * same bytes: per expert the fused trellis interleaves the gate / up tile rows
 * ([K/16, 2 * F/16, 8 * halves]), suh is the (shared) gate / up input vector and svh is
 * [svh_gate | svh_up]. The CpuRefBackend oracle loads the undecorated store: the CPU expert slice op
 * cannot address a sub-block of a fused EXL3 projection.
 */
class Exl3FusedGateUpStore final : public ModelStore {
public:
	explicit Exl3FusedGateUpStore(const ModelStore &inner) : inner_(inner) {}

	/* Fuses blk.<layer>.ffn_{gate,up}_exps.weight; 0 or a negative errno (message in err). */
	int fuse_layer(uint32_t layer, std::string &err)
	{
		const std::string pfx = "blk." + std::to_string(layer) + ".";
		Fused fz;
		fz.gate_name = pfx + "ffn_gate_exps.weight";
		fz.up_name   = pfx + "ffn_up_exps.weight";
		const TensorView *g = inner_.find_tensor(fz.gate_name);
		const TensorView *u = inner_.find_tensor(fz.up_name);
		if (!g || !u || g->format != WeightFormat::Exl3 || u->format != WeightFormat::Exl3 || g->ndims != 3u ||
		    u->ndims != 3u || g->dims[0] != u->dims[0] || g->dims[1] != u->dims[1] || g->dims[2] != u->dims[2]) {
			err = "fused gate_up needs matching EXL3 gate / up expert stacks";
			return -EINVAL;
		}
		const WeightBundle &gb = g->bundle, &ub = u->bundle;
		if (gb.format_flags != ub.format_flags || gb.format_meta[0] != ub.format_meta[0] ||
		    gb.format_meta[1] != ub.format_meta[1] || gb.planes[1].dtype != ub.planes[1].dtype ||
		    gb.planes[2].dtype != ub.planes[2].dtype || g->dims[1] != gb.format_meta[1] ||
		    (g->dims[1] % kExl3HadamardDim) != 0u) {
			err = "fused gate_up needs identical gate / up configuration and d_ff_exp % 128 == 0";
			return -EINVAL;
		}
		fz.view         = *g;
		fz.view.name    = pfx + "ffn_gate_up_exps.weight";
		fz.view.dims[1] = 2u * g->dims[1];
		fz.view.data    = nullptr;
		WeightBundle &fb = fz.view.bundle;
		fb.format_meta[1] = 2u * gb.format_meta[1];
		fb.materialized   = false;
		for (uint32_t p = 0u; p < fb.n_planes; p++)
			fb.planes[p].data = nullptr;
		fb.planes[0].nbytes        = 2u * gb.planes[0].nbytes;
		fb.planes[0].expert_stride = 2u * gb.planes[0].expert_stride;
		fb.planes[2].nbytes        = 2u * gb.planes[2].nbytes;
		fb.planes[2].expert_stride = 2u * gb.planes[2].expert_stride;
		fz.view.nbytes             = fb.planes[0].nbytes;
		hidden_.insert(fz.gate_name);
		hidden_.insert(fz.up_name);
		fused_[fz.view.name] = std::move(fz);
		return 0;
	}

	bool   is_open() const override { return inner_.is_open(); }
	size_t file_size() const override { return inner_.file_size(); }
	size_t shard_count() const override { return inner_.shard_count(); }

	const TensorView *find_tensor(const std::string &name) const override
	{
		auto it = fused_.find(name);
		if (it != fused_.end())
			return &it->second.view;
		return hidden_.count(name) != 0u ? nullptr : inner_.find_tensor(name);
	}

	void for_each_tensor(const std::function<void(const std::string &, const TensorView &)> &fn) const override
	{
		inner_.for_each_tensor([&](const std::string &n, const TensorView &tv) {
			if (hidden_.count(n) == 0u)
				fn(n, tv);
		});
		for (const auto &kv : fused_)
			fn(kv.first, kv.second.view);
	}

	int parse_model_config(ModelConfig &out, std::string *err = nullptr) const override
	{
		return inner_.parse_model_config(out, err);
	}

	int resolve_tokenizer_source(TokenizerSource &tok,
	                             std::string *err = nullptr) const override
	{
		return inner_.resolve_tokenizer_source(tok, err);
	}

	int materialize_tensor(const TensorView &tv, std::vector<uint8_t> &scratch, const uint8_t **out_ptr,
			       size_t *out_nbytes, std::string *err = nullptr) const override
	{
		if (fused_.count(tv.name) != 0u)
			return -ENOTSUP;
		return inner_.materialize_tensor(tv, scratch, out_ptr, out_nbytes, err);
	}

	int materialize_bundle(const TensorView &tv, std::vector<std::vector<uint8_t>> &plane_scratch,
			       WeightBundle &out, std::string *err = nullptr) const override
	{
		auto it = fused_.find(tv.name);
		if (it == fused_.end())
			return inner_.materialize_bundle(tv, plane_scratch, out, err);
		const Fused &fz = it->second;
		std::vector<std::vector<uint8_t>> gs, us;
		WeightBundle gb{}, ub{};
		int rc = inner_.materialize_bundle(*inner_.find_tensor(fz.gate_name), gs, gb, err);
		if (rc == 0)
			rc = inner_.materialize_bundle(*inner_.find_tensor(fz.up_name), us, ub, err);
		if (rc != 0)
			return rc;
		const WeightBundle &fb = fz.view.bundle;
		const uint64_t E       = fz.view.dims[2];
		const uint64_t tb      = gb.planes[0].expert_stride; /* per-expert gate trellis bytes */
		const uint64_t svh_per = gb.planes[2].expert_stride;
		const uint64_t suh_n   = gb.planes[1].nbytes;
		const uint64_t tile_b  = 2u * exl3_tile_words_u16(static_cast<uint32_t>(gb.format_meta[0]));
		const uint64_t k_tiles = fz.view.dims[0] / kExl3TileDim;
		const uint64_t row_b   = (gb.format_meta[1] / kExl3TileDim) * tile_b; /* gate tiles per K-tile row */
		if (k_tiles * row_b != tb || suh_n != ub.planes[1].nbytes ||
		    std::memcmp(gb.planes[1].data, ub.planes[1].data, static_cast<size_t>(suh_n)) != 0) {
			if (err)
				*err = "fused gate_up needs identical suh vectors and consistent trellis geometry";
			return -EINVAL;
		}
		plane_scratch.assign(3u, std::vector<uint8_t>());
		plane_scratch[0].resize(static_cast<size_t>(E * 2u * tb));
		uint8_t *dst = plane_scratch[0].data();
		for (uint64_t e = 0u; e < E; e++) {
			for (uint64_t kt = 0u; kt < k_tiles; kt++) {
				std::memcpy(dst, gb.planes[0].data + e * tb + kt * row_b, static_cast<size_t>(row_b));
				dst += row_b;
				std::memcpy(dst, ub.planes[0].data + e * tb + kt * row_b, static_cast<size_t>(row_b));
				dst += row_b;
			}
		}
		plane_scratch[1].assign(gb.planes[1].data, gb.planes[1].data + suh_n);
		plane_scratch[2].resize(static_cast<size_t>(E * 2u * svh_per));
		dst = plane_scratch[2].data();
		for (uint64_t e = 0u; e < E; e++) {
			std::memcpy(dst, gb.planes[2].data + e * svh_per, static_cast<size_t>(svh_per));
			dst += svh_per;
			std::memcpy(dst, ub.planes[2].data + e * svh_per, static_cast<size_t>(svh_per));
			dst += svh_per;
		}
		out = fb;
		for (uint32_t p = 0u; p < 3u; p++)
			out.planes[p].data = plane_scratch[p].data();
		out.materialized = true;
		return 0;
	}

private:
	struct Fused {
		std::string gate_name, up_name;
		TensorView  view;
	};
	const ModelStore            &inner_;
	std::map<std::string, Fused> fused_;
	std::set<std::string>        hidden_;
};

/*
 * CPU reference store for the EXL3 MoE parity runs: the same checkpoint with every EXL3 projection replaced
 * by its dense F32 matrix from the production block dequantizer (exl3_dequant_block_128). The CPU EXL3 oracle
 * (dot_row) re-decodes a whole 128-column block per output row (~1 ms at K = 256), which would turn the
 * per-token reference of every scenario into minutes; the oracle itself is cross-checked against this dense
 * reference once per backend run (check_exl3_cpu_oracle).
 */
class Exl3DequantRefStore final : public ModelStore {
public:
	explicit Exl3DequantRefStore(const ModelStore &inner) : inner_(inner) {}

	/* Dequantizes every EXL3 tensor of the inner store; 0 or a negative errno (message in err). */
	int build(std::string &err)
	{
		int rc = 0;
		inner_.for_each_tensor([&](const std::string &name, const TensorView &tv) {
			if (rc == 0 && tv.format == WeightFormat::Exl3)
				rc = dequantize(name, tv, err);
		});
		return rc;
	}

	bool   is_open() const override { return inner_.is_open(); }
	size_t file_size() const override { return inner_.file_size(); }
	size_t shard_count() const override { return inner_.shard_count(); }

	const TensorView *find_tensor(const std::string &name) const override
	{
		auto it = dense_.find(name);
		return it != dense_.end() ? &it->second.view : inner_.find_tensor(name);
	}

	void for_each_tensor(const std::function<void(const std::string &, const TensorView &)> &fn) const override
	{
		inner_.for_each_tensor([&](const std::string &n, const TensorView &tv) {
			auto it = dense_.find(n);
			fn(n, it != dense_.end() ? it->second.view : tv);
		});
	}

	int parse_model_config(ModelConfig &out, std::string *err = nullptr) const override
	{
		return inner_.parse_model_config(out, err);
	}

	int resolve_tokenizer_source(TokenizerSource &tok,
	                             std::string *err = nullptr) const override
	{
		return inner_.resolve_tokenizer_source(tok, err);
	}

	int materialize_tensor(const TensorView &tv, std::vector<uint8_t> &scratch, const uint8_t **out_ptr,
			       size_t *out_nbytes, std::string *err = nullptr) const override
	{
		auto it = dense_.find(tv.name);
		if (it == dense_.end())
			return inner_.materialize_tensor(tv, scratch, out_ptr, out_nbytes, err);
		*out_ptr    = it->second.view.data;
		*out_nbytes = it->second.view.nbytes;
		return 0;
	}

	int materialize_bundle(const TensorView &tv, std::vector<std::vector<uint8_t>> &plane_scratch,
			       WeightBundle &out, std::string *err = nullptr) const override
	{
		if (dense_.count(tv.name) != 0u)
			return ModelStore::materialize_bundle(tv, plane_scratch, out, err);
		return inner_.materialize_bundle(tv, plane_scratch, out, err);
	}

private:
	struct Dense {
		TensorView         view;
		std::vector<float> data;
	};

	int dequantize(const std::string &name, const TensorView &tv, std::string &err)
	{
		std::vector<std::vector<uint8_t>> scratch;
		WeightBundle wb{};
		const int rc = inner_.materialize_bundle(tv, scratch, wb, &err);
		if (rc != 0)
			return rc;
		const uint32_t K = static_cast<uint32_t>(tv.dims[0]);
		const uint32_t R = static_cast<uint32_t>(tv.dims[1]);
		const uint32_t E = (tv.ndims == 3u) ? static_cast<uint32_t>(tv.dims[2]) : 1u;
		std::vector<float> all;
		all.reserve(static_cast<size_t>(E) * R * K);
		for (uint32_t e = 0u; e < E; e++) {
			WeightBundle sub = wb;
			if (tv.ndims == 3u) {
				for (uint32_t p = 0u; p < sub.n_planes; p++)
					sub.planes[p].data += static_cast<size_t>(e) * wb.planes[p].expert_stride;
			}
			const std::vector<float> W = exl3_dense_rows(sub, K, R);
			all.insert(all.end(), W.begin(), W.end());
		}
		Dense &slot = dense_[name];
		slot.data   = std::move(all);
		slot.view   = tv;
		slot.view.format = WeightFormat::GgmlBlock;
		slot.view.type   = GgmlType::F32;
		slot.view.data   = reinterpret_cast<const uint8_t *>(slot.data.data());
		slot.view.nbytes = slot.data.size() * sizeof(float);
		slot.view.bundle = WeightBundle{}; /* rebuilt as the 1-plane F32 bundle below */
		slot.view.bundle = weight_bundle_from_tensor_view(slot.view);
		return 0;
	}

	const ModelStore            &inner_;
	std::map<std::string, Dense> dense_;
};

/* -------------------------------------------------------------------------- */
/* End-to-end MoE prefill parity: GPU backend vs CpuRefBackend                */
/* -------------------------------------------------------------------------- */

struct MoeModelSpec {
	const char  *name;
	const char  *family; /* gguf | mlx | fp8 | exl3 */
	GgmlType     ex_type;
	bool         fused;
	bool         mixed_precision;
	MoeScaleMode scale_mode;
};

struct MoeScenario {
	const char *name;
	bool        skewed;
	uint32_t    exp_start, exp_end; /* exp_end == 0: full range */
};

struct LogitCmp {
	bool     finite = true;
	double   max_abs = 0.0, cos_min = 1.0, cos_all = 1.0, max_logit = 0.0;
	uint32_t worst_tok = 0u;
};

LogitCmp compare_logits(const std::vector<float> &ref, const std::vector<float> &got, uint32_t n, uint32_t V)
{
	LogitCmp c;
	double all_rr = 0.0, all_gg = 0.0, all_rg = 0.0;
	for (uint32_t t = 0u; t < n; t++) {
		double rr = 0.0, gg = 0.0, rg = 0.0;
		for (uint32_t v = 0u; v < V; v++) {
			const size_t i = static_cast<size_t>(t) * V + v;
			if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) {
				c.finite = false;
				continue;
			}
			const double d = std::fabs(static_cast<double>(ref[i]) - got[i]);
			if (d > c.max_abs) {
				c.max_abs   = d;
				c.worst_tok = t;
			}
			c.max_logit = std::max(c.max_logit, static_cast<double>(std::fabs(ref[i])));
			rr += static_cast<double>(ref[i]) * ref[i];
			gg += static_cast<double>(got[i]) * got[i];
			rg += static_cast<double>(ref[i]) * got[i];
		}
		const double cs = (rr == 0.0 && gg == 0.0) ? 1.0 : rg / std::max(std::sqrt(rr) * std::sqrt(gg), 1e-30);
		c.cos_min = std::min(c.cos_min, cs);
		all_rr += rr;
		all_gg += gg;
		all_rg += rg;
	}
	c.cos_all = (all_rr == 0.0 && all_gg == 0.0) ? 1.0 : all_rg / std::max(std::sqrt(all_rr) * std::sqrt(all_gg), 1e-30);
	return c;
}

int run_forward(ComputeBackend &be, const std::vector<int32_t> &toks, uint32_t n_layers, uint32_t V,
		std::vector<float> &logits)
{
	const uint32_t n = static_cast<uint32_t>(toks.size());
	be.reset_state();
	int rc = be.embed_tokens(toks.data(), n);
	if (rc != 0)
		return rc;
	rc = be.run_layer_range(0u, n_layers, 0u, n);
	if (rc != 0)
		return rc;
	logits.assign(static_cast<size_t>(n) * V, 0.0f);
	rc = be.final_norm_and_lm_head(n, false, logits.data());
	if (rc != 0)
		return rc;
	return be.sync();
}

struct RoutingStats {
	uint32_t max_rows = 0u, empty = 0u, tiles = 0u, tiles_bound = 0u, routed = 0u, total = 0u;
};

/* Expected top-k expert ids for the synthetic token ids (see make_structured). */
RoutingStats expected_routing(const MoeDims &d, const std::vector<int32_t> &toks, uint32_t es, uint32_t ee,
			      uint32_t tile_m, bool &ok)
{
	const uint32_t n = static_cast<uint32_t>(toks.size());
	std::vector<int32_t> ids(static_cast<size_t>(n) * d.TOPK);
	for (uint32_t t = 0u; t < n; t++)
		for (uint32_t k = 0u; k < d.TOPK; k++)
			ids[static_cast<size_t>(t) * d.TOPK + k] = static_cast<int32_t>((static_cast<uint32_t>(toks[t]) + k) % d.NE);
	MoeGroupCpuResult g;
	RoutingStats rs;
	ok = (moe_group_tokens_cpu(ids.data(), n, d.TOPK, es, ee, tile_m, g) == 0);
	if (!ok)
		return rs;
	for (uint32_t c : g.expert_counts) {
		rs.max_rows = std::max(rs.max_rows, c);
		if (c == 0u)
			rs.empty++;
	}
	rs.tiles       = static_cast<uint32_t>(g.tile_map.size());
	rs.tiles_bound = moe_max_group_tiles(n, d.TOPK, ee - es, tile_m);
	rs.routed      = g.total_routed;
	rs.total       = n * d.TOPK;
	return rs;
}

/*
 * Cross-check of the CPU EXL3 oracle itself: a short 4-token CpuRefBackend forward on the EXL3 store
 * (dot_row per output row) must reproduce the dense dequantized-F32 reference the scenarios compare against.
 */
void check_exl3_cpu_oracle(GpuBackendOps &be, const ModelStore &exl3_store, const ModelStore &dense_store,
			   const ModelConfig &cfg, const MoeDims &d)
{
	std::vector<int32_t> toks(4u);
	for (uint32_t i = 0u; i < 4u; i++)
		toks[i] = static_cast<int32_t>(i % d.V);
	auto forward = [&](const ModelStore &s, std::vector<float> &out) {
		auto cpu = create_cpu_backend();
		return cpu && cpu->load_model(s, cfg, 0u, cfg.n_layers, true, true) == 0 && cpu->alloc_state(128u) == 0 &&
		       run_forward(*cpu, toks, cfg.n_layers, cfg.vocab_size, out) == 0;
	};
	std::vector<float> ref, got;
	if (!forward(dense_store, ref) || !forward(exl3_store, got)) {
		rep_fail("%s moe EXL3 CPU oracle check: CPU forward failed", be.name());
		return;
	}
	const LogitCmp lc = compare_logits(ref, got, static_cast<uint32_t>(toks.size()), cfg.vocab_size);
	if (lc.finite && lc.max_abs <= 1e-4 && lc.cos_min >= 0.999999) {
		rep_pass("%s moe EXL3 CPU oracle (dot_row) vs dequantized F32 reference: n_tokens=%zu max_abs=%.2e min_cos=%.7f |logit|<=%.2f",
			 be.name(), toks.size(), lc.max_abs, lc.cos_min, lc.max_logit);
	} else {
		rep_fail("%s moe EXL3 CPU oracle (dot_row) disagrees with the dequantized F32 reference: max_abs=%.3e "
			 "min_cos=%.7f finite=%d",
			 be.name(), lc.max_abs, lc.cos_min, lc.finite ? 1 : 0);
	}
}

void run_moe_e2e(GpuBackendOps &be, const Options &opt, const std::vector<PathPlan> &plans, bool exl3_suite)
{
	/* GPU weights/KV are rebuilt per (scenario, path): set_matmul_path is applied before load_model. */
	static const MoeModelSpec models[] = {
		{"GGUF_Q4_K",             "gguf", GgmlType::Q4_K,    false, false, MoeScaleMode::None},
		{"GGUF_Q4_K_fused",       "gguf", GgmlType::Q4_K,    true,  false, MoeScaleMode::None},
		{"GGUF_Q8_0",             "gguf", GgmlType::Q8_0,    false, false, MoeScaleMode::None},
		{"GGUF_Q8_0_fused",       "gguf", GgmlType::Q8_0,    true,  false, MoeScaleMode::None},
		{"GGUF_Q4_1",             "gguf", GgmlType::Q4_1,    false, false, MoeScaleMode::None},
		{"GGUF_MXFP4_fused",      "gguf", GgmlType::MXFP4,   true,  false, MoeScaleMode::None},
		{"GGUF_IQ2_XXS",          "gguf", GgmlType::IQ2_XXS, false, false, MoeScaleMode::None},
		{"GGUF_IQ1_S_fused",      "gguf", GgmlType::IQ1_S,   true,  false, MoeScaleMode::None},
		{"GGUF_IQ1_M",            "gguf", GgmlType::IQ1_M,   false, false, MoeScaleMode::None},
		{"GGUF_TQ1_0_fused",      "gguf", GgmlType::TQ1_0,   true,  false, MoeScaleMode::None},
		{"GGUF_TQ2_0",            "gguf", GgmlType::TQ2_0,   false, false, MoeScaleMode::None},
		{"GGUF_NVFP4_fused",      "gguf", GgmlType::NVFP4,   true,  false, MoeScaleMode::None},
		{"GGUF_NVFP4_SCALED_EXP", "gguf", GgmlType::NVFP4,   true,  false, MoeScaleMode::PerExpertF32},
		{"GGUF_TQ1_0_SCALED_SH",  "gguf", GgmlType::TQ1_0,   false, false, MoeScaleMode::SharedF16},
		{"MLX_Q4_G64",            "mlx",  GgmlType::Unknown, false, false, MoeScaleMode::None},
		{"FP8_T2D[128,128]",      "fp8",  GgmlType::Unknown, false, false, MoeScaleMode::None},
		{"EXL3",                  "exl3", GgmlType::Unknown, false, false, MoeScaleMode::None},
		{"MLX_MIXED_Q2_Q8",       "mlx",  GgmlType::Unknown, false, true,  MoeScaleMode::None},
	};
	static const MoeScenario scenarios[] = {
		{"balanced/full",   false, 0u, 0u},
		{"skewed/full",     true,  0u, 0u},
		{"balanced/[4,8)",  false, 4u, 8u},
		{"skewed/[4,8)",    true,  4u, 8u},
	};
	constexpr uint32_t kTileM = 32u; /* Metal 3.1 simdgroup tile (BM); the HIP tile is 64 */

	const MoeDims d{};
	const Structured st = make_structured(d, kEmbedAmp, 0x57A7EC0DEull);
	std::set<std::string> explicit_failed; /* one --matmul-path failure per path, not per model x scenario */

	for (size_t mi = 0u; mi < std::size(models); mi++) {
		const MoeModelSpec &ms = models[mi];
		if ((std::strcmp(ms.family, "exl3") == 0) != exl3_suite)
			continue;
		TempDir td(std::string("moe_") + std::to_string(mi));
		fs::path model_path;
		bool emitted = false;
		const uint64_t seed = 0xE2E00000ull + mi * 7919ull;
		if (std::strcmp(ms.family, "gguf") == 0) {
			model_path = td.path / "model.gguf";
			emitted = emit_gguf_model(d, ms.ex_type, ms.fused, st, seed, model_path, ms.scale_mode);
		} else if (std::strcmp(ms.family, "mlx") == 0) {
			model_path = td.path;
			emitted = emit_mlx_model(d, st, seed, td.path, ms.mixed_precision);
		} else if (std::strcmp(ms.family, "exl3") == 0) {
			model_path = td.path;
			emitted = emit_exl3_model(d, st, seed, td.path);
		} else {
			model_path = td.path;
			emitted = emit_fp8_model(d, st, seed, td.path);
		}
		if (!emitted) {
			rep_fail("%s moe %s: failed to write synthetic checkpoint", be.name(), ms.name);
			continue;
		}
		std::unique_ptr<ModelStore> store;
		std::string err;
		if (open_model_store(model_path.string(), store, &err) != 0 || !store) {
			rep_fail("%s moe %s: open_model_store failed: %s", be.name(), ms.name, err.c_str());
			continue;
		}
		ModelConfig cfg{};
		if (store->parse_model_config(cfg, &err) != 0 || cfg.n_experts != d.NE || cfg.n_experts_used != d.TOPK) {
			rep_fail("%s moe %s: parse_model_config failed or mismatched: %s", be.name(), ms.name, err.c_str());
			continue;
		}
		/* EXL3 checkpoints carry per-expert gate / up stems: the fused layout is served by an adapter. */
		std::unique_ptr<Exl3FusedGateUpStore> fused_store;
		if (std::strcmp(ms.family, "exl3") == 0) {
			fused_store = std::make_unique<Exl3FusedGateUpStore>(*store);
			if (fused_store->fuse_layer(0u, err) != 0) {
				rep_fail("%s moe %s: fusing gate_up failed: %s", be.name(), ms.name, err.c_str());
				continue;
			}
		}
		struct GpuLayout {
			const char       *tag;
			const ModelStore *store;
		};
		std::vector<GpuLayout> layouts = {{"", store.get()}};
		if (fused_store)
			layouts.push_back({"_fused", fused_store.get()});
		/* CPU reference: dense dequantized F32 projections (the dot_row oracle is cross-checked once below). */
		std::unique_ptr<Exl3DequantRefStore> ref_store;
		if (std::strcmp(ms.family, "exl3") == 0) {
			ref_store = std::make_unique<Exl3DequantRefStore>(*store);
			if (ref_store->build(err) != 0) {
				rep_fail("%s moe %s: dequantizing the CPU reference failed: %s", be.name(), ms.name, err.c_str());
				continue;
			}
			check_exl3_cpu_oracle(be, *store, *ref_store, cfg, d);
		}
		const ModelStore &cpu_store = ref_store ? static_cast<const ModelStore &>(*ref_store) : *store;

		for (const MoeScenario &sc : scenarios) {
			const uint32_t es = sc.exp_start;
			const uint32_t ee = (sc.exp_end == 0u) ? d.NE : sc.exp_end;
			ExpertSlice slice{};
			if (sc.exp_end != 0u) {
				slice.exp_start = es;
				slice.exp_end   = ee;
			}
			std::vector<uint32_t> ns = {1u, 8u, 16u, 32u};
			if (sc.skewed && sc.exp_end == 0u) {
				ns.push_back(33u);
				ns.push_back(65u);
			}
			auto make_tokens = [&](uint32_t n) {
				std::vector<int32_t> t(n);
				for (uint32_t i = 0u; i < n; i++)
					t[i] = sc.skewed ? static_cast<int32_t>(d.NE * (i % (d.V / d.NE))) : static_cast<int32_t>(i % d.V);
				return t;
			};

			/* Routing coverage guard: the scenario must exercise the shapes it advertises. */
			RoutingStats rs_last{};
			bool guard_ok = true;
			for (uint32_t n : ns) {
				bool ok = true;
				const RoutingStats rs = expected_routing(d, make_tokens(n), es, ee, kTileM, ok);
				if (!ok || rs.tiles > rs.tiles_bound)
					guard_ok = false;
				if (sc.skewed && sc.exp_end == 0u && n >= 33u && !(rs.max_rows > kTileM && rs.empty >= 1u))
					guard_ok = false;
				if (sc.skewed && sc.exp_end != 0u && rs.routed != 0u)
					guard_ok = false;
				if (!sc.skewed && sc.exp_end != 0u && n >= 8u && !(rs.routed > 0u && rs.routed < rs.total))
					guard_ok = false;
				rs_last = rs;
			}
			if (!guard_ok) {
				rep_fail("%s moe %s %s: routing coverage guard failed (scenario no longer exercises its "
					 "intended expert distribution)", be.name(), ms.name, sc.name);
				continue;
			}

			auto cpu = create_cpu_backend();
			const int cpu_lrc = cpu ? cpu->load_model(cpu_store, cfg, 0u, cfg.n_layers, true, true, slice) : -ENOMEM;
			const int cpu_src = (cpu && cpu_lrc == 0) ? cpu->alloc_state(128u) : cpu_lrc;
			if (cpu_src != 0) {
				rep_fail("%s moe %s %s: CPU reference load failed (rc=%d)", be.name(), ms.name, sc.name, cpu_src);
				continue;
			}
			std::map<uint32_t, std::vector<float>> cpu_logits;
			bool cpu_ok = true;
			for (uint32_t n : ns) {
				if (run_forward(*cpu, make_tokens(n), cfg.n_layers, cfg.vocab_size, cpu_logits[n]) != 0) {
					cpu_ok = false;
					break;
				}
			}
			if (!cpu_ok) {
				rep_fail("%s moe %s %s: CPU reference forward failed", be.name(), ms.name, sc.name);
				continue;
			}

			struct GpuRun {
				const GpuLayout *lay;
				const PathPlan  *pl;
			};
			std::vector<GpuRun> gpu_runs;
			for (const GpuLayout &lay : layouts)
				for (const PathPlan &p : plans)
					gpu_runs.push_back({&lay, &p});
			for (const GpuRun &run : gpu_runs) {
				const PathPlan &pl = *run.pl;
				const std::string label = std::string(ms.name) + run.lay->tag;
				if (!pl.run)
					continue;
				auto gpu = be.make_backend();
				if (!gpu) {
					rep_fail("%s moe %s %s: backend creation failed", be.name(), label.c_str(), sc.name);
					break;
				}
				const int prc = gpu->set_matmul_path(pl.path);
				if (prc != 0) {
					if (opt.path_given && !opt.path_all) {
						if (explicit_failed.insert(matmul_path_name(pl.path)).second)
							rep_fail("%s %s requested via --matmul-path but %s::set_matmul_path returned %d",
								 be.name(), matmul_path_name(pl.path), be.name(), prc);
					} else {
						rep_skip("%s %s moe e2e (backend set_matmul_path -> %d: not yet implemented)",
							 be.name(), matmul_path_name(pl.path), prc);
					}
					continue;
				}
				if (gpu->load_model(*run.lay->store, cfg, 0u, cfg.n_layers, true, true, slice) != 0 ||
				    gpu->alloc_state(128u) != 0) {
					rep_fail("%s moe %s %s path=%s: GPU load failed", be.name(), label.c_str(), sc.name,
						 matmul_path_name(pl.path));
					continue;
				}
				const bool scalar = (pl.path == MatmulPath::Scalar);
				const bool exl3_moe = (std::strcmp(ms.family, "exl3") == 0);
				const bool fp8_native_moe = !scalar && be.is_hip() &&
							    (std::strcmp(ms.family, "fp8") == 0);
				/* EXL3 (Metal: GEMV FP32 chain max_abs <= 7e-6, min_cos = 1.0000000; matrix-core paths round
				 * every rotated activation to FP16: max_abs <= 4e-3, min_cos >= 0.999997 at |logit| ~ 2
				 * through 7 chained EXL3 matmuls): ceilings sit 4 - 15x above the measurements. */
				const double tol_abs = exl3_moe ? (scalar ? 1e-4 : 1.5e-2)
								: (scalar ? 5e-3 : (fp8_native_moe ? 1.5e-1 : 2e-2));
				const double tol_cos = exl3_moe ? (scalar ? 0.999999 : 0.99999) : (scalar ? 0.99999 : 0.9995);
				double worst_abs = 0.0, worst_cos = 1.0, max_logit = 0.0;
				uint32_t n_fail = 0u;
				for (uint32_t n : ns) {
					std::vector<float> got;
					const int frc = run_forward(*gpu, make_tokens(n), cfg.n_layers, cfg.vocab_size, got);
					if (frc != 0) {
						n_fail++;
						rep_detail("%s moe %s %s path=%s n_tokens=%u: forward failed rc=%d", be.name(), label.c_str(),
							   sc.name, matmul_path_name(pl.path), n, frc);
						continue;
					}
					const LogitCmp lc = compare_logits(cpu_logits[n], got, n, cfg.vocab_size);
					worst_abs = std::max(worst_abs, lc.max_abs);
					worst_cos = std::min(worst_cos, lc.cos_min);
					max_logit = std::max(max_logit, lc.max_logit);
					const bool ok = lc.finite && lc.max_abs <= tol_abs && lc.cos_min >= tol_cos;
					if (!ok) {
						n_fail++;
						rep_detail("%s moe %s %s path=%s n_tokens=%u: %s max_abs=%.3e (ceil %.1e) at token %u, "
							   "min per-token cosine=%.7f (floor %.5f), logits |max|=%.3g",
							   be.name(), label.c_str(), sc.name, matmul_path_name(pl.path), n,
							   lc.finite ? "logit mismatch:" : "NaN/Inf in logits:", lc.max_abs, tol_abs,
							   lc.worst_tok, lc.cos_min, tol_cos, lc.max_logit);
					}
				}
				if (n_fail == 0u) {
					rep_pass("%s moe %-16s %-15s path=%-6s n_tokens={%zu cfgs} max_abs=%.2e min_cos=%.7f "
						 "|logit|<=%.2f routing@%u{max_rows=%u empty=%u tiles=%u/%u routed=%u/%u}",
						 be.name(), label.c_str(), sc.name, matmul_path_name(pl.path), ns.size(), worst_abs,
						 worst_cos, max_logit, ns.back(), rs_last.max_rows, rs_last.empty, rs_last.tiles,
						 rs_last.tiles_bound, rs_last.routed, rs_last.total);
				} else {
					rep_fail("%s moe %-16s %-15s path=%-6s %u/%zu n_tokens configs FAILED", be.name(), label.c_str(),
						 sc.name, matmul_path_name(pl.path), n_fail, ns.size());
				}
				JsonValue rec = JsonValue::make_object();
				rec["backend"]  = be.name();
				rec["suite"]    = "moe_e2e";
				rec["kind"]     = label + " " + sc.name;
				rec["family"]   = ms.family;
				rec["path"]     = matmul_path_name(pl.path);
				rec["cases"]    = jint(static_cast<int64_t>(ns.size()));
				rec["failures"] = jint(n_fail);
				rec["max_abs"]  = jnum(worst_abs);
				rec["min_cosine"] = jnum(worst_cos);
				g_rep.exact.push_back(std::move(rec));
			}
		}
	}

	if (!exl3_suite) {
		/* Inkling 2 SiTU fused gate+up MoE parity (scalar + grouped matrix-core) with per-expert scales. */
		auto situ_fn = [](float g, float u, float beta, float lbeta) -> float {
			const float a = beta * std::tanh(g / beta) * (1.0f / (1.0f + std::exp(-g)));
			const float b = lbeta * std::tanh(u / lbeta);
			return a * b;
		};
		static const GgmlType situ_types[] = {
			GgmlType::NVFP4, GgmlType::MXFP4, GgmlType::IQ2_XXS, GgmlType::TQ1_0
		};
		constexpr uint32_t kE = 6u, kTopK = 2u, kD = 256u, kFf = 128u;
		constexpr float kBeta = 4.0f, kLBeta = 25.0f, kSentinel = 12345.0f;
		struct SituCfg { const char *tag; uint32_t n_tok; uint32_t es; uint32_t ee; };
		static const SituCfg cfgs[] = {
			{"full",   16u, 0u, kE},
			{"[1,4)",  16u, 1u, 4u},
		};
		for (size_t ti = 0u; ti < std::size(situ_types); ti++) {
			const GgmlType t = situ_types[ti];
			SplitMix64 rng(0x51700000ull + ti * 1337ull);
			const size_t rb   = ggml_row_nbytes(t, kD);
			const size_t estr = rb * (2u * kFf);
			std::vector<uint8_t> wbytes(kE * estr);
			fill_ggml_rows(t, kD, 2u * kFf * kE, rng, 0.2f, wbytes.data());
			std::vector<float> gscale(kE);
			for (uint32_t e = 0u; e < kE; e++)
				gscale[e] = ((e & 1u) ? -1.0f : 1.0f) * (0.4f + 0.15f * static_cast<float>(e));
			for (const SituCfg &sc : cfgs) {
				std::vector<float> x(static_cast<size_t>(sc.n_tok) * kD);
				for (float &v : x)
					v = rng.uniform(-1.0f, 1.0f);
				std::vector<int32_t> eids(static_cast<size_t>(sc.n_tok) * kTopK);
				for (uint32_t tok = 0u; tok < sc.n_tok; tok++) {
					eids[tok * kTopK + 0u] = static_cast<int32_t>(tok % kE);
					eids[tok * kTopK + 1u] = (tok == sc.n_tok - 1u) ? -1 : static_cast<int32_t>((tok + 2u) % kE);
				}
				std::vector<float> ref(static_cast<size_t>(sc.n_tok) * kTopK * kFf, kSentinel);
				std::vector<float> row_f(kD);
				for (uint32_t tok = 0u; tok < sc.n_tok; tok++) {
					const float *xt = x.data() + static_cast<size_t>(tok) * kD;
					for (uint32_t k = 0u; k < kTopK; k++) {
						const int32_t e = eids[tok * kTopK + k];
						if (e < 0 || static_cast<uint32_t>(e) < sc.es || static_cast<uint32_t>(e) >= sc.ee)
							continue;
						const uint8_t *ebase = wbytes.data() + static_cast<size_t>(e) * estr;
						float *dst = ref.data() + (static_cast<size_t>(tok) * kTopK + k) * kFf;
						for (uint32_t j = 0u; j < kFf; j++) {
							dequantize_row(t, ebase + static_cast<size_t>(j) * rb, kD, row_f.data());
							double dg = 0.0;
							for (uint32_t c = 0u; c < kD; c++)
								dg += static_cast<double>(row_f[c]) * xt[c];
							dequantize_row(t, ebase + static_cast<size_t>(kFf + j) * rb, kD, row_f.data());
							double du = 0.0;
							for (uint32_t c = 0u; c < kD; c++)
								du += static_cast<double>(row_f[c]) * xt[c];
							dst[j] = situ_fn(static_cast<float>(dg) * gscale[e],
									 static_cast<float>(du) * gscale[e], kBeta, kLBeta);
						}
					}
				}
				for (const PathPlan &pl : plans) {
					if (!pl.run)
						continue;
					std::vector<float> got(ref.size(), kSentinel);
					const int rc = be.moe_gate_up_situ_dispatch(t, kD, kFf, kE, sc.es, sc.ee,
										    wbytes.data(), wbytes.size(), x, gscale,
										    eids, sc.n_tok, kTopK, kBeta, kLBeta,
										    pl.path, got);
					double max_abs = 0.0, ref_max = 0.0, rel = 0.0;
					uint32_t n_fail = 0u;
					if (rc != 0) {
						n_fail = 1u;
						rep_fail("%s moe SiTU_%s %-6s path=%-6s: dispatch failed rc=%d",
							 be.name(), ggml_name(t), sc.tag, matmul_path_name(pl.path), rc);
					} else {
						bool finite = true, sentinel_ok = true;
						for (size_t i = 0u; i < ref.size(); i++) {
							if (ref[i] == kSentinel) {
								if (got[i] != kSentinel)
									sentinel_ok = false;
								continue;
							}
							if (!std::isfinite(got[i])) {
								finite = false;
								continue;
							}
							max_abs = std::max(max_abs, std::fabs(static_cast<double>(got[i]) - ref[i]));
							ref_max = std::max(ref_max, std::fabs(static_cast<double>(ref[i])));
						}
						rel = max_abs / std::max(ref_max, 1e-6);
						const double ceil_rel = (pl.path == MatmulPath::Scalar) ? 5e-4 : 2e-2;
						if (finite && sentinel_ok && rel <= ceil_rel) {
							rep_pass("%s moe SiTU_%-7s %-6s path=%-6s max_abs=%.2e rel=%.2e (ref_max=%.2f)",
								 be.name(), ggml_name(t), sc.tag, matmul_path_name(pl.path),
								 max_abs, rel, ref_max);
						} else {
							n_fail = 1u;
							rep_fail("%s moe SiTU_%-7s %-6s path=%-6s FAILED: finite=%d sentinel=%d max_abs=%.3e rel=%.3e (ceil %.1e)",
								 be.name(), ggml_name(t), sc.tag, matmul_path_name(pl.path),
								 finite ? 1 : 0, sentinel_ok ? 1 : 0, max_abs, rel, ceil_rel);
						}
					}
					JsonValue rec = JsonValue::make_object();
					rec["backend"]  = be.name();
					rec["suite"]    = "moe_situ";
					rec["kind"]     = std::string("SiTU_") + ggml_name(t) + " " + sc.tag;
					rec["family"]   = "gguf";
					rec["path"]     = matmul_path_name(pl.path);
					rec["cases"]    = jint(1);
					rec["failures"] = jint(n_fail);
					rec["max_abs"]  = jnum(max_abs);
					rec["max_rel"]  = jnum(rel);
					g_rep.exact.push_back(std::move(rec));
				}
			}
		}
	}
}

/* -------------------------------------------------------------------------- */
/* End-to-end FullAttention / Gated DeltaNet parity: GPU backend vs CpuRefBackend */
/* -------------------------------------------------------------------------- */

/*
 * One synthetic 1-layer checkpoint. Projection weights are Q8_0 so the matrix-core paths
 * are exercised (F32 weights stay on the scalar path); norms, the tied embedding / LM head
 * and the SSM scalars stay F32. Magnitudes keep the logits O(1).
 */
struct LayerSpec {
	bool        linear = false; /* qwen35 LinearAttention layer (full_attention_interval = 2) */
	bool        gated  = false; /* qwen35 FullAttention layer with the q_proj output gate */
	uint32_t    D = 256u, FF = 256u, V = 64u, ctx = 256u;
	uint32_t    NH = 4u, NKV = 2u, HD = 64u;
	uint32_t    SKH = 2u, SVH = 4u, SKD = 64u, SVD = 128u, CONV_K = 4u;
	float       ssm_a0 = -0.4f, ssm_a_step = -0.1f; /* ssm_a[h] = a0 + h * step (decay = exp(softplus(.) * a)) */
	float       embed_amp = 0.05f;
	float       head_amp  = 0.02f;  /* LM head: keeps |logit| ~ 1 so the absolute ceilings are meaningful */
	float       res_scale = 0.1f;   /* attn_output / ssm_out gain: bounds how far KV-quantizer flips reach the logits */
	uint32_t sliding_window = 0u;
	bool swa_is_chunked = false;
	float attn_logit_softcap = 0.0f;
	bool has_sinks = false;
	uint32_t    sinn() const { return SVH * SVD; }
	uint32_t    sqkv() const { return 2u * SKH * SKD + sinn(); }
	const char *arch() const { return (linear || gated) ? "qwen35" : "qwen3"; }
};

bool emit_layer_gguf(const LayerSpec &s, uint64_t seed, const fs::path &path)
{
	SplitMix64 rng(seed);
	GgufBuilder g;
	const std::string a = s.arch();
	const bool q35 = (a == "qwen35");
	g.kv_string("general.architecture", a);
	g.kv_u32(a + ".block_count", 1u);
	g.kv_u32(a + ".embedding_length", s.D);
	g.kv_u32(a + ".feed_forward_length", s.FF);
	g.kv_u32(a + ".attention.head_count", s.NH);
	g.kv_u32(a + ".attention.head_count_kv", s.NKV);
	g.kv_u32(a + ".attention.key_length", s.HD);
	g.kv_u32(a + ".rope.dimension_count", q35 ? s.HD / 2u : s.HD);
	g.kv_u32(a + ".context_length", s.ctx);
	g.kv_f32(a + ".attention.layer_norm_rms_epsilon", 1e-6f);
	g.kv_f32(a + ".rope.freq_base", 10000.0f);
	if (s.sliding_window > 0u)
		g.kv_u32(a + ".attention.sliding_window", s.sliding_window);
	if (q35) {
		g.kv_u32(a + ".full_attention_interval", s.linear ? 2u : 1u);
		g.kv_u32(a + ".ssm.conv_kernel", s.CONV_K);
		g.kv_u32(a + ".ssm.state_size", s.SKD);
		g.kv_u32(a + ".ssm.group_count", s.SKH);
		g.kv_u32(a + ".ssm.time_step_rank", s.SVH);
		g.kv_u32(a + ".ssm.inner_size", s.sinn());
	}
	g.kv_string("tokenizer.ggml.model", "gpt2");
	std::vector<std::string> toks(s.V);
	for (uint32_t i = 0u; i < s.V; i++)
		toks[i] = "t" + std::to_string(i);
	g.kv_str_array("tokenizer.ggml.tokens", toks);
	g.kv_u32("tokenizer.ggml.eos_token_id", 1u);

	auto rvec = [&](size_t n, float amp) {
		std::vector<float> v(n);
		for (float &x : v)
			x = rng.uniform(-amp, amp);
		return v;
	};
	auto nvec = [&](size_t n) {
		std::vector<float> v(n);
		for (float &x : v)
			x = rng.uniform(0.85f, 1.15f);
		return v;
	};
	auto proj = [&](const std::string &name, uint32_t K, uint32_t rows, float gain = 1.0f) {
		g.tensor(name, GgmlType::Q8_0, {K, rows},
			 ggml_rows(GgmlType::Q8_0, K, rows, rng, gain / std::sqrt(static_cast<float>(K))));
	};

	const uint64_t D = s.D, V = s.V;
	g.tensor_f32("token_embd.weight", {D, V}, rvec(static_cast<size_t>(D) * V, s.embed_amp));
	g.tensor_f32("output_norm.weight", {D}, nvec(D));
	g.tensor_f32("output.weight", {D, V}, rvec(static_cast<size_t>(D) * V, s.head_amp));
	const std::string p = "blk.0.";
	g.tensor_f32(p + "attn_norm.weight", {D}, nvec(D));
	g.tensor_f32(p + (q35 ? "post_attention_norm.weight" : "ffn_norm.weight"), {D}, nvec(D));
	if (s.linear) {
		const uint64_t SQ = s.sqkv();
		proj(p + "attn_qkv.weight", s.D, s.sqkv());
		proj(p + "attn_gate.weight", s.D, s.sinn());
		g.tensor_f32(p + "ssm_alpha.weight", {D, s.SVH}, rvec(static_cast<size_t>(D) * s.SVH, 0.08f));
		g.tensor_f32(p + "ssm_beta.weight", {D, s.SVH}, rvec(static_cast<size_t>(D) * s.SVH, 0.08f));
		std::vector<float> dtb(s.SVH), ssa(s.SVH);
		for (uint32_t h = 0u; h < s.SVH; h++) {
			dtb[h] = 0.05f * static_cast<float>(h + 1u);
			ssa[h] = s.ssm_a0 + s.ssm_a_step * static_cast<float>(h);
		}
		g.tensor_f32(p + "ssm_dt.bias", {s.SVH}, dtb);
		g.tensor_f32(p + "ssm_a", {s.SVH}, ssa);
		g.tensor_f32(p + "ssm_conv1d.weight", {s.CONV_K, SQ}, rvec(static_cast<size_t>(s.CONV_K) * SQ, 0.2f));
		g.tensor_f32(p + "ssm_norm.weight", {s.SVD}, nvec(s.SVD));
		proj(p + "ssm_out.weight", s.sinn(), s.D, s.res_scale);
	} else {
		g.tensor_f32(p + "attn_q_norm.weight", {s.HD}, nvec(s.HD));
		g.tensor_f32(p + "attn_k_norm.weight", {s.HD}, nvec(s.HD));
		proj(p + "attn_q.weight", s.D, (s.gated ? 2u : 1u) * s.NH * s.HD);
		proj(p + "attn_k.weight", s.D, s.NKV * s.HD);
		proj(p + "attn_v.weight", s.D, s.NKV * s.HD);
		proj(p + "attn_output.weight", s.NH * s.HD, s.D, s.res_scale);
		if (s.has_sinks)
			g.tensor_f32(p + "attn_sinks", {s.NH}, rvec(s.NH, 1.5f));
	}
	proj(p + "ffn_gate.weight", s.D, s.FF);
	proj(p + "ffn_up.weight", s.D, s.FF);
	proj(p + "ffn_down.weight", s.FF, s.D);
	return g.write(path);
}

/* The parsed config must describe the layer the case claims to test. */
bool layer_cfg_matches(const LayerSpec &s, const ModelConfig &cfg)
{
	if (cfg.n_layers != 1u || cfg.vocab_size != s.V || cfg.d_model != s.D ||
	    cfg.arch != ((std::strcmp(s.arch(), "qwen35") == 0) ? ArchKind::Qwen35 : ArchKind::Qwen3))
		return false;
	if (s.linear) {
		return cfg.layer_kind(0u) == LayerKind::LinearAttention && cfg.ssm_key_heads == s.SKH &&
		       cfg.ssm_val_heads == s.SVH && cfg.ssm_key_dim == s.SKD && cfg.ssm_val_dim == s.SVD;
	}
	return cfg.layer_kind(0u) == LayerKind::FullAttention && cfg.n_heads == s.NH && cfg.n_kv_heads == s.NKV &&
	       cfg.head_dim == s.HD && cfg.has_attn_output_gate == s.gated;
}

/* One forward chunk: `slot` advances from `pos` by `n` tokens (n == 0: reset only). */
struct SynthStep {
	int      reset_slot = -1; /* >= 0: reset that slot before the chunk */
	uint32_t slot = 0u, pos = 0u, n = 0u;
};

struct SynthSeq {
	std::string            name;
	std::vector<SynthStep> steps;
};

struct StepOut {
	bool               valid = false;
	std::vector<float> logits; /* [n, V] */
	std::vector<float> state;  /* slot recurrent conv1d + S (FP32), LinearAttention only */
};

std::vector<int32_t> synth_tokens(uint32_t slot, uint32_t pos, uint32_t n, uint32_t V)
{
	std::vector<int32_t> t(n);
	for (uint32_t i = 0u; i < n; i++) {
		uint64_t h = (static_cast<uint64_t>(pos + i) + 1u) * 0x9E3779B97F4A7C15ull +
			     (static_cast<uint64_t>(slot) + 1u) * 0xBF58476D1CE4E5B9ull;
		h ^= h >> 29;
		h *= 0x94D049BB133111EBull;
		h ^= h >> 32;
		t[i] = static_cast<int32_t>(h % V);
	}
	return t;
}

int synth_run(ComputeBackend &be, const ModelConfig &cfg, const SynthSeq &seq, uint32_t max_slots, bool want_state,
	      std::vector<StepOut> &outs)
{
	for (uint32_t s = 0u; s < max_slots; s++)
		be.reset_slot(s);
	outs.assign(seq.steps.size(), StepOut{});
	for (size_t i = 0u; i < seq.steps.size(); i++) {
		const SynthStep &st = seq.steps[i];
		if (st.reset_slot >= 0)
			be.reset_slot(static_cast<uint32_t>(st.reset_slot));
		if (st.n == 0u)
			continue;
		const std::vector<int32_t> toks = synth_tokens(st.slot, st.pos, st.n, cfg.vocab_size);
		int rc = be.embed_tokens(toks.data(), st.n);
		if (rc != 0)
			return rc;
		rc = be.run_layer_range_slot(0u, cfg.n_layers, st.slot, st.pos, st.n);
		if (rc != 0)
			return rc;
		StepOut &o = outs[i];
		o.logits.assign(static_cast<size_t>(st.n) * cfg.vocab_size, 0.0f);
		rc = be.final_norm_and_lm_head(st.n, false, o.logits.data());
		if (rc != 0)
			return rc;
		rc = be.sync();
		if (rc != 0)
			return rc;
		if (want_state) {
			StateSnapshot snap;
			rc = be.capture_state_snapshot_slot(st.slot, st.pos + st.n, 0u, snap);
			if (rc != 0)
				return rc;
			if (snap.payload.size() < sizeof(StateSnapshotHeader))
				return -EINVAL;
			StateSnapshotHeader shdr{};
			std::memcpy(&shdr, snap.payload.data(), sizeof(shdr));
			if (shdr.version == 2u) {
				const size_t hdr = sizeof(StateSnapshotHeader);
				if (snap.payload.size() <= hdr || ((snap.payload.size() - hdr) % sizeof(float)) != 0u)
					return -EINVAL;
				o.state.resize((snap.payload.size() - hdr) / sizeof(float));
				std::memcpy(o.state.data(), snap.payload.data() + hdr, o.state.size() * sizeof(float));
			} else if (shdr.version == 3u) {
				const size_t hdr = sizeof(StateSnapshotHeader) + sizeof(StateSnapshotHeaderV3Ext);
				if (snap.payload.size() <= hdr)
					return -EINVAL;
				StateSnapshotHeaderV3Ext ext{};
				std::memcpy(&ext, snap.payload.data() + sizeof(StateSnapshotHeader), sizeof(ext));
				const auto fmt = static_cast<RecurrentStateFormat>(ext.state_format);
				if (!recurrent_state_format_is_valid_cached(fmt))
					return -EINVAL;
				const size_t conv_hist  = (cfg.ssm_conv_kernel > 1u) ? (cfg.ssm_conv_kernel - 1u) : 0u;
				const size_t conv_elems = static_cast<size_t>(cfg.ssm_qkv_dim) * conv_hist;
				const size_t conv_bytes = conv_elems * sizeof(float);
				const size_t s_elems    = static_cast<size_t>(cfg.ssm_val_heads) * cfg.ssm_key_dim * cfg.ssm_val_dim;
				const size_t s_bytes    = recurrent_state_bytes(fmt, s_elems);
				if (snap.payload.size() != hdr + conv_bytes + s_bytes)
					return -EINVAL;
				o.state.resize(conv_elems + s_elems);
				if (conv_bytes > 0u)
					std::memcpy(o.state.data(), snap.payload.data() + hdr, conv_bytes);
				convert_recurrent_state(fmt, snap.payload.data() + hdr + conv_bytes,
							RecurrentStateFormat::Fp32,
							reinterpret_cast<uint8_t *>(o.state.data() + conv_elems), s_elems);
			} else {
				return -EINVAL;
			}
		}
		o.valid = true;
	}
	return 0;
}

struct SynthAgg {
	double   abs = 0.0, cos = 1.0, state_abs = 0.0, state_cos = 1.0, max_logit = 0.0, max_state = 0.0;
	uint32_t compares = 0u, failures = 0u;
};

/* Compares every populated step against the CPU reference; returns the failed comparisons. */
uint32_t synth_compare(const char *bn, const char *label, MatmulPath path, const SynthSeq &seq,
		       const std::vector<StepOut> &ref, const std::vector<StepOut> &got, uint32_t V, SynthAgg &agg,
		       bool compressed_kv_or_state = false)
{
	const bool   scalar       = (path == MatmulPath::Scalar);
	const double tol_abs      = compressed_kv_or_state ? (scalar ? 2e-2 : 5e-2) : (scalar ? 5e-3 : 2e-2);
	const double tol_cos      = compressed_kv_or_state ? (scalar ? 0.9998 : 0.999) : (scalar ? 0.99999 : 0.9999);
	const double state_abs_ok = compressed_kv_or_state ? 5e-2 : tol_abs;
	const double state_cos_ok = compressed_kv_or_state ? 0.999 : tol_cos;
	uint32_t     nfail        = 0u;
	auto check = [&](const char *what, size_t step, const std::vector<float> &r, const std::vector<float> &x,
			 uint32_t ntok, uint32_t width, double &w_abs, double &w_cos, double max_abs_ceil, double min_cos_floor) {
		agg.compares++;
		if (r.size() != x.size() || r.size() != static_cast<size_t>(ntok) * width) {
			nfail++;
			rep_detail("%s %s %s path=%s seq '%s' step %zu: %s size mismatch (ref %zu, got %zu)", bn, label, what,
				   matmul_path_name(path), seq.name.c_str(), step, what, r.size(), x.size());
			return;
		}
		const LogitCmp lc = compare_logits(r, x, ntok, width);
		w_abs = std::max(w_abs, lc.max_abs);
		w_cos = std::min(w_cos, lc.cos_min);
		if (!(lc.finite && lc.max_abs <= max_abs_ceil && lc.cos_min >= min_cos_floor)) {
			nfail++;
			rep_detail("%s %s path=%s seq '%s' step %zu: %s %s max_abs=%.3e (ceil %.1e) at token %u, "
				   "min cosine=%.7f (floor %.5f), |ref|max=%.3g",
				   bn, label, matmul_path_name(path), seq.name.c_str(), step, what,
				   lc.finite ? "mismatch:" : "NaN/Inf:", lc.max_abs, max_abs_ceil, lc.worst_tok, lc.cos_min, min_cos_floor,
				   lc.max_logit);
		}
	};
	for (size_t i = 0u; i < seq.steps.size(); i++) {
		if (!ref[i].valid)
			continue;
		const uint32_t n = seq.steps[i].n;
		if (!got[i].valid) {
			nfail++;
			agg.compares++;
			rep_detail("%s %s path=%s seq '%s' step %zu: GPU produced no output", bn, label, matmul_path_name(path),
				   seq.name.c_str(), i);
			continue;
		}
		check("logits", i, ref[i].logits, got[i].logits, n, V, agg.abs, agg.cos, tol_abs, tol_cos);
		for (float f : ref[i].logits)
			agg.max_logit = std::max(agg.max_logit, static_cast<double>(std::fabs(f)));
		if (!ref[i].state.empty()) {
			double smax = 0.0;
			for (float f : ref[i].state)
				smax = std::max(smax, static_cast<double>(std::fabs(f)));
			agg.max_state = std::max(agg.max_state, smax);
			if (smax == 0.0) { /* a zero snapshot would make the state comparison vacuous */
				nfail++;
				rep_detail("%s %s path=%s seq '%s' step %zu: reference recurrent state is all zeros", bn, label,
					   matmul_path_name(path), seq.name.c_str(), i);
			}
			check("state", i, ref[i].state, got[i].state, 1u, static_cast<uint32_t>(ref[i].state.size()),
			      agg.state_abs, agg.state_cos, state_abs_ok, state_cos_ok);
		}
	}
	agg.failures += nfail;
	return nfail;
}

/* Backend for one matmul path, or nullptr after reporting why it cannot run. */
std::unique_ptr<ComputeBackend> make_path_backend(GpuBackendOps &be, const Options &opt, const PathPlan &pl,
						  const char *what, std::set<std::string> &explicit_failed)
{
	auto gpu = be.make_backend();
	if (!gpu) {
		rep_fail("%s %s: backend creation failed", be.name(), what);
		return nullptr;
	}
	const int prc = gpu->set_matmul_path(pl.path);
	if (prc != 0) {
		if (opt.path_given && !opt.path_all) {
			if (explicit_failed.insert(matmul_path_name(pl.path)).second)
				rep_fail("%s %s requested via --matmul-path but %s::set_matmul_path returned %d", be.name(),
					 matmul_path_name(pl.path), be.name(), prc);
		} else {
			rep_skip("%s %s %s (backend set_matmul_path -> %d: not yet implemented)", be.name(),
				 matmul_path_name(pl.path), what, prc);
		}
		return nullptr;
	}
	return gpu;
}

struct SynthCase {
	std::string           label;
	LayerSpec             spec;
	KvPoolConfig          pool;
	std::vector<SynthSeq> seqs;
	bool                  want_state = false;
};

void run_synth_case(GpuBackendOps &be, const Options &opt, const std::vector<PathPlan> &plans, const char *suite,
		    const SynthCase &sc, uint64_t seed, std::set<std::string> &explicit_failed)
{
	TempDir td(std::string("synth_") + suite);
	const fs::path path = td.path / "model.gguf";
	if (!emit_layer_gguf(sc.spec, seed, path)) {
		rep_fail("%s %s %s: failed to write synthetic checkpoint", be.name(), suite, sc.label.c_str());
		return;
	}
	std::unique_ptr<ModelStore> store;
	std::string err;
	ModelConfig cfg{};
	if (open_model_store(path.string(), store, &err) != 0 || !store || store->parse_model_config(cfg, &err) != 0) {
		rep_fail("%s %s %s: cannot open synthetic checkpoint: %s", be.name(), suite, sc.label.c_str(), err.c_str());
		return;
	}
	if (sc.spec.swa_is_chunked)
		cfg.swa_is_chunked = true;
	if (sc.spec.attn_logit_softcap > 0.0f)
		cfg.attn_logit_softcap = sc.spec.attn_logit_softcap;
	if (sc.spec.has_sinks)
		cfg.has_attn_sinks = true;
	if (!layer_cfg_matches(sc.spec, cfg)) {
		rep_fail("%s %s %s: parsed config does not describe the intended layer (arch=%s kind=%u gate=%d)", be.name(),
			 suite, sc.label.c_str(), cfg.arch_name.c_str(), static_cast<unsigned>(cfg.layer_kind(0u)),
			 cfg.has_attn_output_gate ? 1 : 0);
		return;
	}

	auto cpu = create_cpu_backend();
	if (!cpu || cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) != 0 ||
	    cpu->alloc_state_paged(sc.pool) != 0) {
		rep_fail("%s %s %s: CPU reference load failed", be.name(), suite, sc.label.c_str());
		return;
	}
	std::vector<std::vector<StepOut>> ref(sc.seqs.size());
	for (size_t i = 0u; i < sc.seqs.size(); i++) {
		const int rc = synth_run(*cpu, cfg, sc.seqs[i], sc.pool.max_slots, sc.want_state, ref[i]);
		if (rc != 0) {
			rep_fail("%s %s %s seq '%s': CPU reference forward failed rc=%d", be.name(), suite, sc.label.c_str(),
				 sc.seqs[i].name.c_str(), rc);
			return;
		}
	}

	for (const PathPlan &pl : plans) {
		if (!pl.run)
			continue;
		auto gpu = make_path_backend(be, opt, pl, suite, explicit_failed);
		if (!gpu)
			continue;
		if (gpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) != 0 || gpu->alloc_state_paged(sc.pool) != 0) {
			rep_fail("%s %s %s path=%s: GPU load failed", be.name(), suite, sc.label.c_str(), matmul_path_name(pl.path));
			continue;
		}
		SynthAgg agg;
		uint32_t n_fail = 0u;
		for (size_t i = 0u; i < sc.seqs.size(); i++) {
			std::vector<StepOut> got;
			const int rc = synth_run(*gpu, cfg, sc.seqs[i], sc.pool.max_slots, sc.want_state, got);
			if (rc != 0) {
				n_fail++;
				rep_detail("%s %s %s path=%s seq '%s': forward failed rc=%d", be.name(), suite, sc.label.c_str(),
					   matmul_path_name(pl.path), sc.seqs[i].name.c_str(), rc);
				continue;
			}
			const bool compressed = kv_type_is_rotated(sc.pool.kv_type_k) || kv_type_is_rotated(sc.pool.kv_type_v) ||
						sc.pool.kv_type_k == KvCacheType::F8_E4M3 || sc.pool.kv_type_v == KvCacheType::F8_E4M3 ||
						sc.pool.live_state_format != RecurrentStateFormat::Fp32 ||
						sc.pool.cached_state_format != RecurrentStateFormat::Fp32;
			n_fail += synth_compare(be.name(), sc.label.c_str(), pl.path, sc.seqs[i], ref[i], got, cfg.vocab_size, agg, compressed);
		}
		if (n_fail == 0u) {
			rep_pass("%s %-9s %-52s path=%-6s %zu seqs max_abs=%.2e min_cos=%.7f |logit|<=%.2f%s", be.name(), suite,
				 sc.label.c_str(), matmul_path_name(pl.path), sc.seqs.size(), agg.abs, agg.cos, agg.max_logit,
				 sc.want_state ? str_printf(" state{|s|<=%.2f max_abs=%.2e min_cos=%.7f}", agg.max_state, agg.state_abs, agg.state_cos).c_str() : "");
		} else {
			rep_fail("%s %-9s %-52s path=%-6s %u/%u comparisons FAILED", be.name(), suite, sc.label.c_str(),
				 matmul_path_name(pl.path), n_fail, agg.compares);
		}
		JsonValue rec = JsonValue::make_object();
		rec["backend"]    = be.name();
		rec["suite"]      = std::string(suite) + "_e2e";
		rec["kind"]       = sc.label;
		rec["path"]       = matmul_path_name(pl.path);
		rec["cases"]      = jint(static_cast<int64_t>(sc.seqs.size()));
		rec["failures"]   = jint(n_fail);
		rec["max_abs"]    = jnum(agg.abs);
		rec["min_cosine"] = jnum(agg.cos);
		if (sc.want_state) {
			rec["state_max_abs"]    = jnum(agg.state_abs);
			rec["state_min_cosine"] = jnum(agg.state_cos);
		}
		g_rep.exact.push_back(std::move(rec));
	}
}

SynthSeq single_shot_seq(uint32_t n)
{
	SynthSeq q;
	q.name = str_printf("single n=%u", n);
	SynthStep st;
	st.n = n;
	q.steps.push_back(st);
	return q;
}

SynthSeq chunk_seq(const char *name, std::initializer_list<uint32_t> ns)
{
	SynthSeq q;
	q.name = name;
	uint32_t pos = 0u;
	for (uint32_t n : ns) {
		SynthStep st;
		st.pos = pos;
		st.n   = n;
		q.steps.push_back(st);
		pos += n;
	}
	return q;
}

/* Slot 0 takes blocks [0, 2), slot 1 [2, 4); resetting slot 0 frees [0, 2), so slot 1's
 * continuation (blocks 3 -> 4) lands on a recycled low block: a non-contiguous block table. */
SynthSeq noncontiguous_seq()
{
	SynthSeq q;
	q.name = "non-contiguous blocks 32|17,reset0,+33";
	SynthStep a;
	a.slot = 0u; a.pos = 0u; a.n = 32u;
	SynthStep b;
	b.slot = 1u; b.pos = 0u; b.n = 17u;
	SynthStep r;
	r.reset_slot = 0;
	SynthStep c;
	c.slot = 1u; c.pos = 17u; c.n = 33u;
	q.steps = {a, b, r, c};
	return q;
}

void run_attn_e2e(GpuBackendOps &be, const Options &opt, const std::vector<PathPlan> &plans)
{
	struct KvPair { KvCacheType k, v; };
	static const KvPair kv_all[] = {
		{KvCacheType::F16,     KvCacheType::F16},     {KvCacheType::F16,     KvCacheType::Q8_0},    {KvCacheType::F16,     KvCacheType::Q4_0},
		{KvCacheType::Q8_0,    KvCacheType::F16},     {KvCacheType::Q8_0,    KvCacheType::Q8_0},    {KvCacheType::Q8_0,    KvCacheType::Q4_0},
		{KvCacheType::Q4_0,    KvCacheType::F16},     {KvCacheType::Q4_0,    KvCacheType::Q8_0},    {KvCacheType::Q4_0,    KvCacheType::Q4_0},
		{KvCacheType::BF16,    KvCacheType::BF16},    {KvCacheType::F8_E4M3, KvCacheType::F8_E4M3},
		{KvCacheType::TQ4,     KvCacheType::TQ4},     {KvCacheType::TQ3,     KvCacheType::TQ3},
		{KvCacheType::Q8_0,    KvCacheType::TQ4},     {KvCacheType::F8_E4M3, KvCacheType::TQ3},
	};
	static const KvPair kv_two[] = {
		{KvCacheType::F16,  KvCacheType::F16},
		{KvCacheType::Q8_0, KvCacheType::Q4_0},
	};
	struct Geometry {
		uint32_t HD, NH, NKV;
		bool     all_pairs;  /* all nine (K, V) pairs, else {(F16, F16), (Q8_0, Q4_0)} */
		bool     noncontig;  /* also run the non-contiguous physical block scenario */
	};
	static const Geometry geoms[] = {
		{64u,  4u, 2u, false, false},
		{128u, 4u, 2u, true,  true},
		{256u, 4u, 2u, false, false},
		{128u, 8u, 1u, false, false}, /* GQA ratio 8 */
	};
	static const ArchKind archs[] = {ArchKind::Qwen3, ArchKind::Qwen35};

	rep_info("%s attn e2e: 1-layer qwen3 (ungated) + qwen35 (output gate) vs CpuRefBackend", be.name());
	std::set<std::string> explicit_failed;
	uint64_t seed = 0xA77E0000ull;
	for (const Geometry &gm : geoms) {
		for (ArchKind arch : archs) {
			const bool gated = (arch == ArchKind::Qwen35);
			const KvPair *pairs = gm.all_pairs ? kv_all : kv_two;
			const size_t  np    = gm.all_pairs ? std::size(kv_all) : std::size(kv_two);
			for (size_t pi = 0u; pi < np; pi++) {
				SynthCase sc;
				sc.spec.gated = gated;
				sc.spec.HD = gm.HD;
				sc.spec.NH = gm.NH;
				sc.spec.NKV = gm.NKV;
				sc.spec.ctx = 256u;
				sc.pool.max_seq_len = 256u;
				sc.pool.max_slots   = 2u;
				sc.pool.kv_type_k   = pairs[pi].k;
				sc.pool.kv_type_v   = pairs[pi].v;
				sc.label = str_printf("%s hd=%u nh/nkv=%u/%u k=%s v=%s", gated ? "qwen35" : "qwen3 ", gm.HD, gm.NH,
						      gm.NKV, kv_cache_type_name(pairs[pi].k), kv_cache_type_name(pairs[pi].v));
				for (uint32_t n : {16u, 64u, 128u})
					sc.seqs.push_back(single_shot_seq(n));
				sc.seqs.push_back(chunk_seq("multi-chunk 17->33->1", {17u, 33u, 1u}));
				if (gm.noncontig)
					sc.seqs.push_back(noncontiguous_seq());
				run_synth_case(be, opt, plans, "attn", sc, seed++, explicit_failed);
			}
		}
	}

	/* Split-K FlashAttention exactness: long prefix (1024 tokens) + narrow query chunks (16/33/64)
	 * with 4 heads so base_wg (4..8) << kMetalTargetWg (160), exercising n_splits >= 4 across
	 * D in {64, 128, 256}, standard/quantized/rotated KV, and gated/ungated outputs. */
	static const KvPair splitk_kv[] = {
		{KvCacheType::F16, KvCacheType::F16},
		{KvCacheType::Q8_0, KvCacheType::Q4_0},
		{KvCacheType::TQ4, KvCacheType::TQ4},
		{KvCacheType::F8_E4M3, KvCacheType::TQ3},
	};
	for (uint32_t hd : {64u, 128u, 256u}) {
		for (bool gated : {false, true}) {
			const size_t n_pairs = (hd == 128u) ? std::size(splitk_kv) : 2u;
			for (size_t pi = 0u; pi < n_pairs; pi++) {
				SynthCase sc;
				sc.spec.gated = gated;
				sc.spec.HD = hd;
				sc.spec.NH = 4u;
				sc.spec.NKV = 2u;
				sc.spec.ctx = 1280u;
				if (hd == 64u && splitk_kv[pi].v == KvCacheType::Q4_0)
					sc.spec.res_scale = 0.08f;
				sc.pool.max_seq_len = 1280u;
				sc.pool.max_slots = 1u;
				sc.pool.kv_type_k = splitk_kv[pi].k;
				sc.pool.kv_type_v = splitk_kv[pi].v;
				sc.label = str_printf("%s splitk hd=%u k=%s v=%s",
				                      gated ? "qwen35" : "qwen3 ", hd,
				                      kv_cache_type_name(splitk_kv[pi].k),
				                      kv_cache_type_name(splitk_kv[pi].v));
				sc.seqs.push_back(chunk_seq("splitk 512+512+16+33+64",
				                            {512u, 512u, 16u, 33u, 64u}));
				run_synth_case(be, opt, plans, "attn", sc, seed++, explicit_failed);
			}
		}
	}

	/* Feature parity: SWA, chunked SWA, logit softcap, and learned attention sinks (both single-pass
	 * and Split-K lengths). */
	struct FeatureCase {
		const char *tag;
		uint32_t swa;
		bool chunked;
		float softcap;
		bool sinks;
	};
	static const FeatureCase fcases[] = {
		{"swa256", 256u, false, 0.0f, false},
		{"chunked-swa256", 256u, true, 0.0f, false},
		{"softcap50", 0u, false, 50.0f, false},
		{"sinks", 0u, false, 0.0f, true},
		{"swa256+cap+sink", 256u, false, 50.0f, true},
	};
	for (const FeatureCase &fc : fcases) {
		SynthCase sc;
		sc.spec.HD = 128u;
		sc.spec.NH = 4u;
		sc.spec.NKV = 2u;
		sc.spec.ctx = 1024u;
		sc.spec.sliding_window = fc.swa;
		sc.spec.swa_is_chunked = fc.chunked;
		sc.spec.attn_logit_softcap = fc.softcap;
		sc.spec.has_sinks = fc.sinks;
		sc.pool.max_seq_len = 1024u;
		sc.pool.max_slots = 1u;
		sc.pool.kv_type_k = KvCacheType::F16;
		sc.pool.kv_type_v = KvCacheType::F16;
		sc.label = str_printf("qwen3  hd=128 %s", fc.tag);
		sc.seqs.push_back(single_shot_seq(64u));
		sc.seqs.push_back(
			chunk_seq("long 6x128+48", {128u, 128u, 128u, 128u, 128u, 128u, 48u}));
		run_synth_case(be, opt, plans, "attn", sc, seed++, explicit_failed);
	}

	/* Single-pass Br = 64 promotion exactness (nh = 16, n = 257 -> 16 * 5 = 80 TGs >= 64,
	 * non-multiple-of-64 tail rows, both F16 and rotated TQ4 KV, ungated + gated). */
	for (uint32_t hd : {64u, 128u}) {
		for (bool rotated : {false, true}) {
			SynthCase sc;
			sc.spec.gated = rotated;
			sc.spec.D = 256u;
			sc.spec.HD = hd;
			sc.spec.NH = 16u;
			sc.spec.NKV = 4u;
			sc.spec.ctx = 512u;
			sc.pool.max_seq_len = 512u;
			sc.pool.max_slots = 1u;
			sc.pool.kv_type_k = rotated ? KvCacheType::TQ4 : KvCacheType::F16;
			sc.pool.kv_type_v = rotated ? KvCacheType::TQ4 : KvCacheType::F16;
			sc.label = str_printf("%s br64 hd=%u nh=16 k=%s v=%s",
			                      rotated ? "qwen35" : "qwen3 ", hd,
			                      kv_cache_type_name(sc.pool.kv_type_k),
			                      kv_cache_type_name(sc.pool.kv_type_v));
			sc.seqs.push_back(single_shot_seq(257u));
			run_synth_case(be, opt, plans, "attn", sc, seed++, explicit_failed);
		}
	}
}

void run_deltanet_e2e(GpuBackendOps &be, const Options &opt, const std::vector<PathPlan> &plans)
{
	struct Decay { const char *name; float a0, step; };
	static const Decay decays[] = {{"fast", -3.0f, -0.25f}, {"slow", -0.02f, -0.01f}};
	static const uint32_t k_dims[] = {64u, 128u};

	rep_info("%s deltanet e2e: 1-layer qwen35 LinearAttention (logits + recurrent state) vs CpuRefBackend", be.name());
	std::set<std::string> explicit_failed;
	uint64_t seed = 0xDE17A000ull;
	for (uint32_t kd : k_dims) {
		for (const Decay &dc : decays) {
			SynthCase sc;
			sc.spec.linear = true;
			sc.spec.SKH = 2u;
			sc.spec.SVH = 4u;
			sc.spec.SKD = kd;
			sc.spec.SVD = 128u;
			sc.spec.ssm_a0 = dc.a0;
			sc.spec.ssm_a_step = dc.step;
			sc.spec.ctx = 1024u;
			sc.pool.max_seq_len = 1024u;
			sc.pool.max_slots   = 1u;
			sc.want_state = true;
			sc.label = str_printf("qwen35 kh/vh=2/4 kd=%u vd=128 decay=%s", kd, dc.name);
			sc.seqs.push_back(chunk_seq("multi-chunk+decode 33->65->1", {33u, 65u, 1u}));
			sc.seqs.push_back(single_shot_seq(256u));
			sc.seqs.push_back(single_shot_seq(512u));
			run_synth_case(be, opt, plans, "deltanet", sc, seed++, explicit_failed);
		}
	}
	/* Exercise v_dim > 128 (second 128-column V tile in wy_prep and > 4 V-tiles in state_out). */
	{
		SynthCase sc;
		sc.spec.linear = true;
		sc.spec.SKH = 2u;
		sc.spec.SVH = 4u;
		sc.spec.SKD = 128u;
		sc.spec.SVD = 256u;
		sc.spec.ssm_a0 = -0.02f;
		sc.spec.ssm_a_step = -0.01f;
		sc.spec.ctx = 512u;
		sc.pool.max_seq_len = 512u;
		sc.pool.max_slots   = 1u;
		sc.want_state = true;
		sc.label = "qwen35 kh/vh=2/4 kd=128 vd=256 decay=slow";
		sc.seqs.push_back(chunk_seq("multi-chunk+decode 33->65->1", {33u, 65u, 1u}));
		sc.seqs.push_back(single_shot_seq(128u));
		run_synth_case(be, opt, plans, "deltanet", sc, seed++, explicit_failed);
	}
	/* Exercise live BF16 recurrent state with BF16 and Q8_0 cached v3 snapshots. */
	for (RecurrentStateFormat cached_fmt : {RecurrentStateFormat::Bf16, RecurrentStateFormat::Q8_0}) {
		for (uint32_t kd : k_dims) {
			SynthCase sc;
			sc.spec.linear = true;
			sc.spec.SKH = 2u;
			sc.spec.SVH = 4u;
			sc.spec.SKD = kd;
			sc.spec.SVD = 128u;
			sc.spec.ssm_a0 = -0.02f;
			sc.spec.ssm_a_step = -0.01f;
			sc.spec.ctx = 512u;
			sc.pool.max_seq_len         = 512u;
			sc.pool.max_slots           = 1u;
			sc.pool.live_state_format   = RecurrentStateFormat::Bf16;
			sc.pool.cached_state_format = cached_fmt;
			sc.want_state = true;
			sc.label = str_printf("qwen35 kh/vh=2/4 kd=%u vd=128 live=bf16 cached=%s",
					      kd, recurrent_state_format_name(cached_fmt));
			sc.seqs.push_back(chunk_seq("multi-chunk+decode 33->65->1", {33u, 65u, 1u}));
			sc.seqs.push_back(single_shot_seq(256u));
			run_synth_case(be, opt, plans, "deltanet", sc, seed++, explicit_failed);
		}
	}
}

} /* namespace */

namespace {

/* -------------------------------------------------------------------------- */
/* Performance microbenchmarks                                                */
/* -------------------------------------------------------------------------- */

void rep_perf(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void rep_perf(const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	emit_line("PERF", fmt, ap);
	va_end(ap);
}

struct PerfFormat {
	std::string name;
	const char *family;
	std::function<std::unique_ptr<HostWeight>(uint32_t K, uint32_t R)> make;
};

struct PerfShape {
	uint32_t K, R;
};

/* Perf weights replicate 64 generated rows: content does not affect GPU timing. */
std::vector<PerfFormat> build_perf_formats(const Options &o)
{
	std::vector<PerfFormat> v;
	constexpr uint32_t kGenRows = 64u;
	if (o.want_ggml()) {
		static const GgmlType types[] = {GgmlType::F16, GgmlType::BF16, GgmlType::Q4_K, GgmlType::Q8_0};
		for (GgmlType t : types) {
			PerfFormat f;
			f.name   = ggml_name(t);
			f.family = "ggml";
			f.make   = [t](uint32_t K, uint32_t R) { return make_ggml_weight(t, K, R, 0xBE17F00Dull + K, 0.3f, kGenRows); };
			v.push_back(std::move(f));
		}
	}
	if (o.want_mlx()) {
		for (uint32_t bits : {4u, 3u, 6u}) {
			PerfFormat f;
			f.name   = str_printf("MLX_Q%u_G64", bits);
			f.family = "mlx";
			f.make   = [bits](uint32_t K, uint32_t R) {
				return make_mlx_weight(bits, 64u, PlaneDtype::BF16, K, R,
						       0xBE17F00Eull + K + bits * 17u, 0.3f, kGenRows);
			};
			v.push_back(std::move(f));
		}
	}
	if (o.want_fp8()) {
		PerfFormat f;
		f.name   = "FP8_TILED2D";
		f.family = "fp8";
		f.make   = [](uint32_t K, uint32_t R) {
			return make_fp8_weight(PlaneLayout::Tiled2D, PlaneDtype::F32, 128u, 128u, 0u, K, R,
					       0xBE17F00Full + K, 0.3f, kGenRows);
		};
		v.push_back(std::move(f));
	}
	return v;
}

/* 4.00bpw mcg, 3.00bpw mcg, 2.50bpw mul1 (F16 suh / svh); content does not affect GPU timing. */
std::vector<PerfFormat> build_perf_formats_exl3()
{
	struct E3 { Exl3Codebook cb; uint32_t halves; };
	static const E3 variants[] = {
		{Exl3Codebook::Mcg, 8u},
		{Exl3Codebook::Mcg, 6u},
		{Exl3Codebook::Mul1, 5u},
	};
	std::vector<PerfFormat> v;
	for (const E3 &e : variants) {
		PerfFormat f;
		f.name   = str_printf("EXL3_%s_%.2fbpw", exl3_codebook_name(e.cb), static_cast<double>(e.halves) / 2.0);
		f.family = "exl3";
		f.make   = [e](uint32_t K, uint32_t R) {
			return make_exl3_weight(K, R, e.halves, e.cb, PlaneDtype::F16, PlaneDtype::F16,
						0xBE17F010ull + K + R, 0.45f, false);
		};
		v.push_back(std::move(f));
	}
	return v;
}

/* Scalar baseline first (for speedup), then the remaining runnable paths in plan order. */
std::vector<MatmulPath> perf_path_order(const std::vector<PathPlan> &plans)
{
	std::vector<MatmulPath> order;
	order.push_back(MatmulPath::Scalar);
	for (const PathPlan &p : plans) {
		if (p.run && p.path != MatmulPath::Scalar)
			order.push_back(p.path);
	}
	return order;
}

struct TimeStat {
	bool     ok = false;
	double   median_ms = 0.0, min_ms = 0.0;
	uint32_t iters = 0u;
};

/* Iteration policy: 5 warmup + 20 timed; configs slower than 200 ms/iter sample 1 + 5. */
template <typename Run>
TimeStat time_runs(Run &&run_once)
{
	TimeStat ts;
	uint32_t warm = kPerfWarmup, iters = kPerfIters;
	double first = 0.0;
	if (!run_once(first))
		return ts;
	if (first > 200.0) {
		warm  = 1u;
		iters = 5u;
	}
	for (uint32_t i = 1u; i < warm; i++) {
		double ms = 0.0;
		if (!run_once(ms))
			return ts;
	}
	std::vector<double> samples;
	samples.reserve(iters);
	for (uint32_t i = 0u; i < iters; i++) {
		double ms = 0.0;
		if (!run_once(ms))
			return ts;
		samples.push_back(ms);
	}
	ts.ok        = true;
	ts.median_ms = median_of(samples);
	ts.min_ms    = *std::min_element(samples.begin(), samples.end());
	ts.iters     = iters;
	return ts;
}

void run_dense_perf_suite(GpuBackendOps &be, const std::vector<PathPlan> &plans,
			  const std::vector<PerfFormat> &formats, const std::vector<PerfShape> &shapes,
			  const std::vector<uint32_t> &ms_list)
{
	const std::vector<MatmulPath> order   = perf_path_order(plans);
	constexpr uint32_t kMaxM = 512u;

	rep_info("%s dense perf: %u warmup + %u timed iterations (median); latency is device time%s",
		 be.name(), kPerfWarmup, kPerfIters, be.is_hip() ? " (hipEvent when available)" : " (MTLCommandBuffer GPU timestamps)");
	std::map<uint32_t, std::vector<float>> x_cache;
	for (const PerfFormat &pf : formats) {
		for (const PerfShape &sh : shapes) {
			auto w = pf.make(sh.K, sh.R);
			if (!w) {
				rep_fail("%s perf %s K=%u R=%u: failed to build weights", be.name(), pf.name.c_str(), sh.K, sh.R);
				continue;
			}
			auto &xh = x_cache[sh.K];
			if (xh.empty()) {
				xh.resize(static_cast<size_t>(kMaxM) * sh.K);
				SplitMix64 rng(0x9E3779B9ull + sh.K);
				for (float &f : xh)
					f = rng.uniform(-1.0f, 1.0f);
			}
			auto dw = be.upload_weight(*w);
			auto xd = be.upload_f32(xh.data(), xh.size());
			std::vector<float> yinit(static_cast<size_t>(kMaxM) * sh.R, 0.0f);
			auto yd = be.upload_f32(yinit.data(), yinit.size());
			if (!dw || !xd || !yd) {
				rep_fail("%s perf %s K=%u R=%u: GPU upload rejected", be.name(), pf.name.c_str(), sh.K, sh.R);
				continue;
			}
			const double wbytes = static_cast<double>(w->plane_bytes_total());
			for (uint32_t M : ms_list) {
				double base_ms = 0.0;
				for (MatmulPath path : order) {
					const TimeStat ts = time_runs([&](double &ms) {
						return be.matmul(*dw, *xd, 0u, M, nullptr, *yd, path, &ms) == 0;
					});
					if (!ts.ok) {
						rep_fail("%s perf %s K=%u R=%u M=%u path=%s: dispatch failed", be.name(), pf.name.c_str(),
							 sh.K, sh.R, M, matmul_path_name(path));
						continue;
					}
					if (path == MatmulPath::Scalar)
						base_ms = ts.median_ms;
					const double sec    = ts.median_ms * 1e-3;
					const double flops  = 2.0 * M * static_cast<double>(sh.R) * sh.K;
					const double tflops = flops / sec / 1e12;
					const double bytes  = wbytes + 4.0 * M * sh.K + 4.0 * M * sh.R;
					const double gbps   = bytes / sec / 1e9;
					const double speed  = (base_ms > 0.0) ? base_ms / ts.median_ms : 0.0;
					rep_perf("%s %-12s K=%-5u R=%-5u M=%-3u path=%-6s %9.4f ms %8.3f TFLOP/s %8.1f GB/s  speedup %5.2fx  (min %.4f ms, n=%u)",
						 be.name(), pf.name.c_str(), sh.K, sh.R, M, matmul_path_name(path), ts.median_ms, tflops,
						 gbps, speed, ts.min_ms, ts.iters);
					JsonValue rec = JsonValue::make_object();
					rec["backend"]  = be.name();
					rec["suite"]    = "dense";
					rec["format"]   = pf.name;
					rec["family"]   = pf.family;
					rec["K"]        = jint(sh.K);
					rec["R"]        = jint(sh.R);
					rec["M"]        = jint(M);
					rec["path"]     = matmul_path_name(path);
					rec["ms_median"] = jnum(ts.median_ms);
					rec["ms_min"]   = jnum(ts.min_ms);
					rec["iters"]    = jint(ts.iters);
					rec["tflops"]   = jnum(tflops);
					rec["gbps"]     = jnum(gbps);
					rec["speedup_vs_scalar"] = jnum(speed);
					g_rep.perf.push_back(std::move(rec));
				}
			}
		}
	}
}

void run_dense_perf(GpuBackendOps &be, const Options &opt, const std::vector<PathPlan> &plans)
{
	static const std::vector<PerfShape> shapes = {{4096u, 4096u}, {4096u, 14336u}, {14336u, 4096u}};
	run_dense_perf_suite(be, plans, build_perf_formats(opt), shapes,
			     std::vector<uint32_t>(std::begin(kPerfMs), std::end(kPerfMs)));
}

void run_exl3_perf(GpuBackendOps &be, const std::vector<PathPlan> &plans)
{
	static const std::vector<PerfShape> shapes = {{4096u, 4096u}, {4096u, 12288u}};
	run_dense_perf_suite(be, plans, build_perf_formats_exl3(), shapes,
			     std::vector<uint32_t>(std::begin(kExl3PerfMs), std::end(kExl3PerfMs)));
}

/*
 * Synthetic MoE layer (d_model=2048, d_ff_exp=1024, 64 experts, top_k=8, Q4_K experts,
 * tiny linear-attention block so routed-expert GEMMs dominate) timed through the backend
 * (run_layer_range + sync, wall clock). FLOPs count the three routed projections only.
 */
void run_moe_perf(GpuBackendOps &be, const Options &opt, const std::vector<PathPlan> &plans)
{
	MoeDims d{};
	d.V = 256u; d.D = 2048u; d.NE = 64u; d.TOPK = 8u; d.DFF_E = 1024u; d.DFF_S = 0u;
	d.SKH = 1u; d.SVH = 1u; d.SKD = 64u; d.SVD = 64u; d.NH = 4u; d.NKV = 2u; d.HD = 64u;
	d.shared_expert = false;

	TempDir td("moe_perf");
	const Structured tables = make_random_tables(d, 0xF00DFACEull);
	const fs::path path = td.path / "moe_perf.gguf";
	rep_info("%s moe perf: building synthetic GGUF (d_model=%u d_ff_exp=%u experts=%u top_k=%u Q4_K)...", be.name(),
		 d.D, d.DFF_E, d.NE, d.TOPK);
	if (!emit_gguf_model(d, GgmlType::Q4_K, false, tables, 0xC0FFEEull, path)) {
		rep_fail("%s moe perf: failed to write synthetic checkpoint", be.name());
		return;
	}
	std::unique_ptr<ModelStore> store;
	std::string err;
	ModelConfig cfg{};
	if (open_model_store(path.string(), store, &err) != 0 || !store || store->parse_model_config(cfg, &err) != 0) {
		rep_fail("%s moe perf: cannot open synthetic checkpoint: %s", be.name(), err.c_str());
		return;
	}
	const double bytes_per_weight = static_cast<double>(ggml_type_size(GgmlType::Q4_K)) / ggml_block_size(GgmlType::Q4_K);
	const double w_per_expert     = 3.0 * d.D * d.DFF_E;
	const std::vector<MatmulPath> order = perf_path_order(plans);
	std::map<uint32_t, double> base_ms;
	std::vector<uint32_t> ms_list(std::begin(kPerfMs), std::end(kPerfMs));

	for (MatmulPath mp : order) {
		auto gpu = be.make_backend();
		if (!gpu) {
			rep_fail("%s moe perf: backend creation failed", be.name());
			return;
		}
		const int prc = gpu->set_matmul_path(mp);
		if (prc != 0) {
			if (opt.path_given && !opt.path_all)
				rep_fail("%s %s requested via --matmul-path but set_matmul_path returned %d", be.name(),
					 matmul_path_name(mp), prc);
			else
				rep_skip("%s %s moe perf (backend set_matmul_path -> %d: not yet implemented)", be.name(),
					 matmul_path_name(mp), prc);
			continue;
		}
		if (gpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) != 0 || gpu->alloc_state(1024u) != 0) {
			rep_fail("%s moe perf path=%s: backend load failed", be.name(), matmul_path_name(mp));
			continue;
		}
		for (uint32_t M : ms_list) {
			std::vector<int32_t> toks(M);
			for (uint32_t i = 0u; i < M; i++)
				toks[i] = static_cast<int32_t>((i * 5u + 3u) % d.V);
			const TimeStat ts = time_runs([&](double &ms) {
				gpu->reset_state();
				if (gpu->embed_tokens(toks.data(), M) != 0 || gpu->sync() != 0)
					return false;
				const double t0 = now_ms();
				if (gpu->run_layer_range(0u, cfg.n_layers, 0u, M) != 0 || gpu->sync() != 0)
					return false;
				ms = now_ms() - t0;
				return true;
			});
			if (!ts.ok) {
				rep_fail("%s moe perf M=%u path=%s: forward failed", be.name(), M, matmul_path_name(mp));
				continue;
			}
			if (mp == MatmulPath::Scalar)
				base_ms[M] = ts.median_ms;
			const double sec    = ts.median_ms * 1e-3;
			const double flops  = 2.0 * M * d.TOPK * w_per_expert;
			const double slots  = static_cast<double>(M) * d.TOPK;
			const double uniq   = d.NE * (1.0 - std::pow(1.0 - 1.0 / d.NE, slots));
			const double bytes  = uniq * w_per_expert * bytes_per_weight + 8.0 * M * d.D;
			const double speed  = base_ms.count(M) ? base_ms[M] / ts.median_ms : 0.0;
			rep_perf("%s %-12s d_model=%u d_ff_exp=%u E=%u top_k=%u M=%-3u path=%-6s %9.4f ms %8.3f TFLOP/s %8.1f GB/s  speedup %5.2fx  (n=%u)",
				 be.name(), "MOE_Q4_K", d.D, d.DFF_E, d.NE, d.TOPK, M, matmul_path_name(mp), ts.median_ms,
				 flops / sec / 1e12, bytes / sec / 1e9, speed, ts.iters);
			JsonValue rec = JsonValue::make_object();
			rec["backend"]  = be.name();
			rec["suite"]    = "moe";
			rec["format"]   = "MOE_Q4_K";
			rec["family"]   = "moe";
			rec["d_model"]  = jint(d.D);
			rec["d_ff_exp"] = jint(d.DFF_E);
			rec["n_experts"] = jint(d.NE);
			rec["top_k"]    = jint(d.TOPK);
			rec["M"]        = jint(M);
			rec["path"]     = matmul_path_name(mp);
			rec["ms_median"] = jnum(ts.median_ms);
			rec["iters"]    = jint(ts.iters);
			rec["tflops"]   = jnum(flops / sec / 1e12);
			rec["gbps"]     = jnum(bytes / sec / 1e9);
			rec["speedup_vs_scalar"] = jnum(speed);
			g_rep.perf.push_back(std::move(rec));
		}
	}
}

/*
 * 1-layer qwen3 FullAttention (16 heads / 4 KV heads, F16 KV) timed through the backend
 * (embed + run_layer_range_slot + sync, wall clock). Cold = prefill at pos 0; warm = the same
 * n tokens appended after 1024 resident tokens (cache pre-filled once, untimed).
 */
void run_attn_perf(GpuBackendOps &be, const Options &opt, const std::vector<PathPlan> &plans)
{
	static const uint32_t hds[] = {64u, 128u, 256u};
	static const uint32_t ns[] = {64u, 128u, 256u, 512u};
	static const uint32_t poss[] = {0u, 1024u, 4096u, 16384u};
	constexpr uint32_t kCtx = 20480u, kWarmChunk = 512u;
	const std::vector<MatmulPath> order = perf_path_order(plans);
	std::set<std::string> explicit_failed;

	for (uint32_t hd : hds) {
		LayerSpec s;
		s.D = 2048u; s.FF = 256u; s.V = 64u; s.ctx = kCtx;
		s.NH = 16u; s.NKV = 4u; s.HD = hd;
		TempDir td("attn_perf");
		const fs::path path = td.path / "attn_perf.gguf";
		rep_info("%s attn perf: building synthetic qwen3 GGUF (d_model=%u heads=%u/%u head_dim=%u Q8_0)...", be.name(),
			 s.D, s.NH, s.NKV, hd);
		std::unique_ptr<ModelStore> store;
		std::string err;
		ModelConfig cfg{};
		if (!emit_layer_gguf(s, 0xA77E9E4Full + hd, path) || open_model_store(path.string(), store, &err) != 0 ||
		    !store || store->parse_model_config(cfg, &err) != 0 || !layer_cfg_matches(s, cfg)) {
			rep_fail("%s attn perf hd=%u: cannot build synthetic checkpoint: %s", be.name(), hd, err.c_str());
			continue;
		}
		KvPoolConfig pool{};
		pool.max_seq_len = kCtx;
		pool.max_slots   = 1u;
		std::map<std::tuple<uint32_t, uint32_t>, double> base_ms; /* (pos, n) -> scalar median */

		for (MatmulPath mp : order) {
			PathPlan pl;
			pl.path = mp;
			pl.run  = true;
			auto gpu = make_path_backend(be, opt, pl, "attn perf", explicit_failed);
			if (!gpu)
				continue;
			if (gpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) != 0 || gpu->alloc_state_paged(pool) != 0) {
				rep_fail("%s attn perf hd=%u path=%s: backend load failed", be.name(), hd, matmul_path_name(mp));
				continue;
			}
			for (uint32_t pos : poss) {
				gpu->reset_slot(0u);
				bool prefilled = true;
				for (uint32_t off = 0u; off < pos && prefilled; off += kWarmChunk) {
					const std::vector<int32_t> t = synth_tokens(0u, off, kWarmChunk, s.V);
					prefilled = gpu->embed_tokens(t.data(), kWarmChunk) == 0 &&
						    gpu->run_layer_range_slot(0u, cfg.n_layers, 0u, off, kWarmChunk) == 0 &&
						    gpu->sync() == 0;
				}
				if (!prefilled) {
					rep_fail("%s attn perf hd=%u path=%s: warm-cache prefill failed", be.name(), hd,
						 matmul_path_name(mp));
					continue;
				}
				for (uint32_t n : ns) {
					const std::vector<int32_t> toks = synth_tokens(0u, pos, n, s.V);
					const TimeStat ts = time_runs([&](double &ms) {
						if (gpu->embed_tokens(toks.data(), n) != 0 || gpu->sync() != 0)
							return false;
						const double t0 = now_ms();
						if (gpu->run_layer_range_slot(0u, cfg.n_layers, 0u, pos, n) != 0 || gpu->sync() != 0)
							return false;
						ms = now_ms() - t0;
						return true;
					});
					if (!ts.ok) {
						rep_fail("%s attn perf hd=%u pos=%u n=%u path=%s: forward failed", be.name(), hd, pos, n,
							 matmul_path_name(mp));
						continue;
					}
					const auto key = std::make_tuple(pos, n);
					if (mp == MatmulPath::Scalar)
						base_ms[key] = ts.median_ms;
					const double speed = base_ms.count(key) ? base_ms[key] / ts.median_ms : 0.0;
					const double tps   = n / (ts.median_ms * 1e-3);
					rep_perf("%s %-8s head_dim=%-3u heads=%u/%u %-4s pos=%-4u n=%-3u path=%-6s %9.4f ms %10.1f tok/s  speedup %5.2fx  (n=%u)",
						 be.name(), "ATTN", hd, s.NH, s.NKV, pos == 0u ? "cold" : "warm", pos, n,
						 matmul_path_name(mp), ts.median_ms, tps, speed, ts.iters);
					JsonValue rec = JsonValue::make_object();
					rec["backend"]   = be.name();
					rec["suite"]     = "attn";
					rec["head_dim"]  = jint(hd);
					rec["n_heads"]   = jint(s.NH);
					rec["n_kv_heads"] = jint(s.NKV);
					rec["pos"]       = jint(pos);
					rec["n_tokens"]  = jint(n);
					rec["path"]      = matmul_path_name(mp);
					rec["ms_median"] = jnum(ts.median_ms);
					rec["ms_min"]    = jnum(ts.min_ms);
					rec["iters"]     = jint(ts.iters);
					rec["tok_per_s"] = jnum(tps);
					rec["speedup_vs_scalar"] = jnum(speed);
					g_rep.perf.push_back(std::move(rec));
				}
			}
		}
	}
}

/* 1-layer qwen35 Gated DeltaNet (16 key / 32 value heads, 128 x 128) prefill at pos 0 from a reset state. */
void run_deltanet_perf(GpuBackendOps &be, const Options &opt, const std::vector<PathPlan> &plans)
{
	static const uint32_t ns[] = {64u, 128u, 512u};
	constexpr uint32_t kCtx = 1024u;
	const std::vector<MatmulPath> order = perf_path_order(plans);
	std::set<std::string> explicit_failed;

	LayerSpec s;
	s.linear = true;
	s.D = 2048u; s.FF = 256u; s.V = 64u; s.ctx = kCtx;
	s.SKH = 16u; s.SVH = 32u; s.SKD = 128u; s.SVD = 128u;
	s.ssm_a0 = -0.4f; s.ssm_a_step = -0.02f;
	TempDir td("deltanet_perf");
	const fs::path path = td.path / "deltanet_perf.gguf";
	rep_info("%s deltanet perf: building synthetic qwen35 GGUF (d_model=%u k_heads=%u v_heads=%u k_dim=%u v_dim=%u Q8_0)...",
		 be.name(), s.D, s.SKH, s.SVH, s.SKD, s.SVD);
	std::unique_ptr<ModelStore> store;
	std::string err;
	ModelConfig cfg{};
	if (!emit_layer_gguf(s, 0xDE17A9E4ull, path) || open_model_store(path.string(), store, &err) != 0 || !store ||
	    store->parse_model_config(cfg, &err) != 0 || !layer_cfg_matches(s, cfg)) {
		rep_fail("%s deltanet perf: cannot build synthetic checkpoint: %s", be.name(), err.c_str());
		return;
	}
	KvPoolConfig pool{};
	pool.max_seq_len = kCtx;
	pool.max_slots   = 1u;
	std::map<uint32_t, double> base_ms;

	for (MatmulPath mp : order) {
		PathPlan pl;
		pl.path = mp;
		pl.run  = true;
		auto gpu = make_path_backend(be, opt, pl, "deltanet perf", explicit_failed);
		if (!gpu)
			continue;
		if (gpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) != 0 || gpu->alloc_state_paged(pool) != 0) {
			rep_fail("%s deltanet perf path=%s: backend load failed", be.name(), matmul_path_name(mp));
			continue;
		}
		for (uint32_t n : ns) {
			const std::vector<int32_t> toks = synth_tokens(0u, 0u, n, s.V);
			const TimeStat ts = time_runs([&](double &ms) {
				gpu->reset_state();
				if (gpu->embed_tokens(toks.data(), n) != 0 || gpu->sync() != 0)
					return false;
				const double t0 = now_ms();
				if (gpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, n) != 0 || gpu->sync() != 0)
					return false;
				ms = now_ms() - t0;
				return true;
			});
			if (!ts.ok) {
				rep_fail("%s deltanet perf n=%u path=%s: forward failed", be.name(), n, matmul_path_name(mp));
				continue;
			}
			if (mp == MatmulPath::Scalar)
				base_ms[n] = ts.median_ms;
			const double speed = base_ms.count(n) ? base_ms[n] / ts.median_ms : 0.0;
			const double tps   = n / (ts.median_ms * 1e-3);
			rep_perf("%s %-8s k_heads=%u v_heads=%u k_dim=%u v_dim=%u n=%-3u path=%-6s %9.4f ms %10.1f tok/s  speedup %5.2fx  (n=%u)",
				 be.name(), "DELTANET", s.SKH, s.SVH, s.SKD, s.SVD, n, matmul_path_name(mp), ts.median_ms, tps,
				 speed, ts.iters);
			JsonValue rec = JsonValue::make_object();
			rec["backend"]   = be.name();
			rec["suite"]     = "deltanet";
			rec["k_heads"]   = jint(s.SKH);
			rec["v_heads"]   = jint(s.SVH);
			rec["k_dim"]     = jint(s.SKD);
			rec["v_dim"]     = jint(s.SVD);
			rec["n_tokens"]  = jint(n);
			rec["path"]      = matmul_path_name(mp);
			rec["ms_median"] = jnum(ts.median_ms);
			rec["ms_min"]    = jnum(ts.min_ms);
			rec["iters"]     = jint(ts.iters);
			rec["tok_per_s"] = jnum(tps);
			rec["speedup_vs_scalar"] = jnum(speed);
			g_rep.perf.push_back(std::move(rec));
		}
	}
}

} /* namespace */

namespace {

/* -------------------------------------------------------------------------- */
/* Orchestration                                                              */
/* -------------------------------------------------------------------------- */

JsonValue g_backends = JsonValue::make_array();

const char *mode_name(Mode m)
{
	return m == Mode::Exact ? "exact" : (m == Mode::Perf ? "perf" : "both");
}

const char *format_name(FormatSel f)
{
	switch (f) {
	case FormatSel::All:  return "all";
	case FormatSel::Ggml: return "ggml";
	case FormatSel::Mlx:  return "mlx";
	case FormatSel::Fp8:  return "fp8";
	case FormatSel::Moe:  return "moe";
	case FormatSel::Attn:     return "attn";
	case FormatSel::DeltaNet: return "deltanet";
	case FormatSel::Exl3: return "exl3";
	}
	return "?";
}

std::string path_arg_name(const Options &o, bool for_perf)
{
	if (o.path_given)
		return o.path_all ? "all" : matmul_path_name(o.path);
	return for_perf ? "auto" : "all";
}

bool any_path_runs(const std::vector<PathPlan> &plans)
{
	for (const PathPlan &p : plans)
		if (p.run)
			return true;
	return false;
}

void run_backend_suites(GpuBackendOps &be, const Options &opt)
{
	rep_info("%s backend: device=\"%s\" %s", be.name(), be.device_name().c_str(), be.describe().c_str());
	JsonValue b = JsonValue::make_object();
	b["name"]    = be.name();
	b["device"]  = be.device_name();
	b["details"] = be.describe();
	g_backends.push_back(std::move(b));

	if (opt.run_exact()) {
		bool perr = false;
		const std::vector<PathPlan> plans = plan_paths(be, opt, false, perr);
		if (any_path_runs(plans)) {
			if (opt.want_ggml() || opt.want_fp8())
				run_lane_probes(be, opt, plans);
			if (opt.want_ggml() || opt.want_mlx() || opt.want_fp8() || opt.want_exl3())
				run_dense_exact(be, opt, plans);
			if (opt.want_moe())
				run_moe_e2e(be, opt, plans, false);
			if (opt.want_exl3())
				run_moe_e2e(be, opt, plans, true);
			if (opt.want_attn())
				run_attn_e2e(be, opt, plans);
			if (opt.want_deltanet())
				run_deltanet_e2e(be, opt, plans);
		}
	}
	if (opt.run_perf()) {
		bool perr = false;
		const std::vector<PathPlan> plans = plan_paths(be, opt, true, perr);
		if (any_path_runs(plans)) {
			if (opt.want_ggml() || opt.want_mlx() || opt.want_fp8())
				run_dense_perf(be, opt, plans);
			if (opt.want_moe())
				run_moe_perf(be, opt, plans);
			if (opt.want_attn())
				run_attn_perf(be, opt, plans);
			if (opt.want_deltanet())
				run_deltanet_perf(be, opt, plans);
			if (opt.want_exl3())
				run_exl3_perf(be, plans);
		}
	}
}

int run_gate(const Options &opt)
{
	rep_info("Cinder Layer 2 kernel gate: backend=%s%s mode=%s format=%s matmul-path=%s",
		 opt.run_metal ? "metal" : "", opt.run_hip ? (opt.run_metal ? "+hip" : "hip") : "",
		 mode_name(opt.mode), format_name(opt.format),
		 path_arg_name(opt, opt.mode == Mode::Perf).c_str());

	if (opt.run_exact())
		(void)run_calibration();
	if (opt.run_exact() && opt.want_exl3())
		(void)run_exl3_calibration();

	if (opt.run_metal) {
		MetalOps mo;
		std::string err;
		if (!mo.init(err))
			rep_fail("metal backend unavailable: %s", err.c_str());
		else
			run_backend_suites(mo, opt);
	}

	if (opt.run_hip) {
		std::string err;
		bool        skip_hip = false;
		if (!opt.hip_must) {
			const char *sock = std::getenv("MACRDNA_SOCKET");
			if (!sock || sock[0] == '\0')
				sock = std::getenv("CINDER_SOCKET");
			const std::string sock_path = (sock && sock[0] != '\0') ? sock : "/tmp/macrdnad.sock";
			if (::access(sock_path.c_str(), F_OK) != 0) {
				rep_skip("hip backend (macrdnad socket %s not found; start macrdnad or use --backend hip)",
					 sock_path.c_str());
				skip_hip = true;
			}
		}
		if (!skip_hip) {
			HipOps ho(opt.hip_lib, opt.hsaco);
			if (!ho.init(err)) {
				if (opt.hip_must)
					rep_fail("hip backend unavailable: %s", err.c_str());
				else
					rep_skip("hip backend (%s)", err.c_str());
			} else {
				run_backend_suites(ho, opt);
			}
		}
	}

	std::fprintf(log_out(), "\n== kernel gate summary: %d passed, %d failed, %d skipped ==\n", g_rep.passes,
		     g_rep.fails, g_rep.skips);
	if (opt.json) {
		JsonValue root = JsonValue::make_object();
		root["tool"]        = "test_engine_kernel_gate";
		root["mode"]        = mode_name(opt.mode);
		root["format"]      = format_name(opt.format);
		root["matmul_path_exact"] = path_arg_name(opt, false);
		root["matmul_path_perf"]  = path_arg_name(opt, true);
		root["backends"]    = g_backends;
		JsonValue sum = JsonValue::make_object();
		sum["passed"]  = jint(g_rep.passes);
		sum["failed"]  = jint(g_rep.fails);
		sum["skipped"] = jint(g_rep.skips);
		root["summary"]  = std::move(sum);
		root["exact"]    = g_rep.exact;
		root["perf"]     = g_rep.perf;
		root["skipped"]  = g_rep.skipped;
		root["failures"] = g_rep.failed;
		std::printf("%s\n", json_stringify(root).c_str());
		std::fflush(stdout);
	}
	return g_rep.fails == 0 ? 0 : 1;
}

} /* namespace */

int main(int argc, char **argv)
{
	Options opt;
	if (!parse_args(argc, argv, opt)) {
		std::fprintf(stderr, "Try '%s --help'.\n", argc > 0 ? argv[0] : "test_engine_kernel_gate");
		return 2;
	}
	if (opt.help) {
		print_help(argc > 0 ? argv[0] : nullptr);
		return 0;
	}
	g_rep.json = opt.json;
	int rc = 1;
	@autoreleasepool {
		rc = run_gate(opt);
	}
	return rc;
}
