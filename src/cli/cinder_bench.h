/*
 * Cinder CLI: src/cli/cinder_bench.h
 *
 * Standardized prefill/decode benchmark runner (`cinder bench`) supporting
 * managed ephemeral `cinder-serve` sweeps, `--url` attach mode, and opt-in
 * `--driver infer` (`cinder-infer`) dual-GPU micro-metrics with Markdown,
 * JSON (`cinder.bench/v1`), and CSV reporting plus `--baseline` diffing.
 */
#ifndef CINDER_CLI_BENCH_H
#define CINDER_CLI_BENCH_H

#include "cli/cinder_daemon_check.h"
#include "cli/cinder_paths.h"

#include <csignal>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace cinder {
class Tokenizer;
}

namespace cinder::cli {

enum class BenchDriverKind : uint8_t {
	Serve = 0,
	Infer = 1,
};

enum class BenchOutputFormat : uint8_t {
	Markdown = 0,
	Json     = 1,
	Csv      = 2,
};

struct BenchOptions {
	std::string              model;
	std::string              url;
	std::string              api_key;
	BenchDriverKind          driver              = BenchDriverKind::Serve;
	std::vector<std::string> modes               = {"auto"};
	std::vector<std::string> kv_types            = {"f16"};
	std::vector<uint32_t>    prompt_tokens       = {512u};
	std::vector<uint32_t>    gen_tokens          = {128u};
	std::vector<uint32_t>    concurrencies       = {1u};
	uint32_t                 warmup              = 1u;
	uint32_t                 repeats             = 3u;
	uint32_t                 context_len         = 0u; /* 0 = auto */
	uint64_t                 seed                = 42u;
	bool                     warm_prefix         = false;
	uint32_t                 startup_timeout_sec = 120u;
	uint32_t                 request_timeout_sec = 300u;
	bool                     keep_awake          = true;
	bool                     no_pull             = false;
	BenchOutputFormat        format              = BenchOutputFormat::Markdown;
	std::string              output_path;
	std::string              baseline_path;
	bool                     quiet               = false;
	bool                     help                = false;
	bool                     mode_explicit       = false;
	bool                     kv_type_explicit    = false;
	std::vector<std::string> extra_args;
};

struct BenchCellSpec {
	std::string mode;
	std::string kv_type;
	uint32_t    prompt_tokens = 512u;
	uint32_t    gen_tokens    = 128u;
	uint32_t    concurrency   = 1u;
};

struct BenchRequest {
	std::string              mode;
	std::string              kv_type;
	std::string              model_id;
	std::vector<std::string> prompts; /* size == concurrency */
	uint32_t                 target_prompt_tokens = 0u;
	uint32_t                 target_gen_tokens    = 0u;
	uint32_t                 concurrency          = 1u;
	uint64_t                 seed                 = 42u;
	bool                     warm_prefix          = false;
	uint32_t                 iteration_index      = 0u;
};

struct BenchSingleSample {
	uint32_t    prompt_tokens           = 0u;
	uint32_t    gen_tokens              = 0u;
	bool        prompt_tokens_from_usage = false;
	double      ttft_ms                 = 0.0;
	double      total_ms                = 0.0;
	double      prefill_tok_s           = 0.0;
	double      decode_tok_s            = 0.0;
	bool        has_infer_metrics       = false;
	std::string infer_mode;
	double      handoff_us              = 0.0;
	double      state_transfer_ms       = 0.0;
	double      spec_accept_rate        = 0.0;
	bool        zero_copy               = false;
};

struct BenchIterationResult {
	std::vector<BenchSingleSample> requests; /* size == concurrency */
	double                         wall_ms          = 0.0;
	double                         agg_decode_tok_s = 0.0;
};

struct BenchCellContext {
	std::string     resolved_mode;
	std::string     fit_reason;
	std::string     active_model_id;
	bool            has_zero_copy     = false;
	bool            zero_copy         = false;
	bool            has_gpu_telemetry = false;
	DaemonTelemetry gpu_telemetry;
};

class BenchDriver {
public:
	virtual ~BenchDriver() = default;

	virtual int prepare_cell(const std::string &mode,
				 const std::string &kv_type,
				 uint32_t max_concurrency,
				 uint32_t context_len,
				 BenchCellContext &ctx,
				 std::string *err) = 0;

	virtual int run_iteration(const BenchRequest &req,
				  BenchIterationResult &out,
				  std::string *err) = 0;

	virtual void finish_cell() = 0;
};

struct ScalarStats {
	double mean   = 0.0;
	double stddev = 0.0;
	double p50    = 0.0;
	double p95    = 0.0;
	double min    = 0.0;
	double max    = 0.0;
};

struct BaselineKey {
	std::string mode;
	std::string kv_type;
	uint32_t    target_prompt_tokens = 0u;
	uint32_t    target_gen_tokens    = 0u;
	uint32_t    concurrency          = 1u;
	bool        warm_prefix          = false;

	bool operator==(const BaselineKey &o) const = default;
};

struct BaselineEntry {
	BaselineKey key;
	double      prefill_tok_s_mean = 0.0;
	double      decode_tok_s_mean  = 0.0;
	double      ttft_ms_mean       = 0.0;
};

struct BaselineDelta {
	bool   matched     = false;
	bool   has_prefill = false;
	bool   has_decode  = false;
	bool   has_ttft    = false;
	double prefill_pct = 0.0;
	double decode_pct  = 0.0;
	double ttft_pct    = 0.0;
};

struct BenchCellResult {
	std::string   mode;
	std::string   resolved_mode;
	std::string   fit_reason;
	std::string   kv_type;
	uint32_t      target_prompt_tokens      = 0u;
	uint32_t      target_gen_tokens         = 0u;
	uint32_t      concurrency               = 1u;
	bool          warm_prefix               = false;
	double        actual_prompt_tokens_mean = 0.0;
	double        actual_gen_tokens_mean    = 0.0;
	ScalarStats   ttft_ms;
	ScalarStats   prefill_tok_s;
	ScalarStats   decode_tok_s;
	ScalarStats   agg_decode_tok_s;
	bool          has_infer_metrics = false;
	ScalarStats   handoff_us;
	ScalarStats   state_transfer_ms;
	ScalarStats   spec_accept_rate;
	bool          has_zero_copy = false;
	bool          zero_copy     = false;
	BaselineDelta baseline;
	std::string   status = "ok";
	std::string   error;
};

struct BenchHostInfo {
	std::string cpu;
	uint64_t    ram_bytes = 0u;
};

struct BenchModelInfo {
	std::string id;
	std::string path;
	std::string arch;
	uint64_t    file_size_bytes = 0u;
};

struct BenchReport {
	std::string                  schema = "cinder.bench/v1";
	std::string                  timestamp_utc;
	std::string                  cinder_version;
	BenchDriverKind              driver      = BenchDriverKind::Serve;
	bool                         warm_prefix = false;
	uint32_t                     warmup      = 1u;
	uint32_t                     repeats     = 3u;
	BenchHostInfo                host;
	BenchModelInfo               model;
	bool                         has_gpu = false;
	DaemonTelemetry              gpu;
	bool                         has_baseline = false;
	std::vector<BenchCellResult> results;
};

struct ParsedInferStats {
	std::string mode;
	std::string arch;
	uint32_t    prompt_tokens     = 0u;
	uint32_t    generated_tokens  = 0u;
	double      prefill_tok_s     = 0.0;
	double      decode_tok_s      = 0.0;
	double      handoff_us        = 0.0;
	double      state_transfer_ms = 0.0;
	double      spec_accept_rate  = 0.0;
	bool        zero_copy         = false;
};

/* Parse CLI flags for `cinder bench`. Returns 0 on success or -EINVAL on error. */
int parse_bench_args(const std::vector<std::string> &args, BenchOptions &out, std::string &err);

/* Resolve effective context_len (explicit or max(2048, max(p) + max(n) + 256)). */
uint32_t resolve_bench_context_len(const BenchOptions &opts);

/* Expand sweep options into ordered cells grouped by outer (mode, kv_type). */
std::vector<BenchCellSpec> expand_bench_cells(const BenchOptions &opts);

/* Deterministic synthetic prompt builders. */
std::string build_synthetic_prompt_estimated(uint32_t target_tokens,
					     double chars_per_token,
					     uint64_t seed,
					     bool warm_prefix,
					     uint64_t nonce_seq,
					     uint32_t worker_idx);

std::string build_synthetic_prompt_exact(const cinder::Tokenizer &tok,
					 uint32_t target_tokens,
					 uint64_t seed,
					 bool warm_prefix,
					 uint64_t nonce_seq,
					 uint32_t worker_idx);

/* Parse structured `[cinder-infer] ...` line from cinder-infer stderr output. */
int parse_cinder_infer_stats_line(std::string_view stderr_text, ParsedInferStats &out);

/* Compute mean, sample stddev, p50, p95, min, max over non-empty values. */
ScalarStats compute_scalar_stats(const std::vector<double> &values);

/* Execute the configured benchmark sweep through `driver`. Returns 0 if all cells
 * succeeded, 1 if any cell failed, or 130 if cancelled via cancel_flag. */
int run_benchmark_suite(const BenchOptions &opts,
			BenchDriver &driver,
			const cinder::Tokenizer *local_tok,
			const volatile sig_atomic_t *cancel_flag,
			const std::function<void(std::string_view)> &progress_cb,
			BenchReport &report);

/* Baseline loading and matching against `cinder.bench/v1` JSON. */
int  load_bench_baseline_json(std::string_view json_text,
			      std::vector<BaselineEntry> &out,
			      std::string *err = nullptr);
void apply_bench_baseline(BenchReport &report, const std::vector<BaselineEntry> &baseline);

/* Report formatters. */
std::string format_bench_markdown(const BenchReport &report);
std::string format_bench_json(const BenchReport &report);
std::string format_bench_csv(const BenchReport &report);

/* Concrete driver factories (also used in integration tests). */
std::unique_ptr<BenchDriver> create_serve_bench_driver(const InstallPaths &paths,
						       const BenchOptions &opts,
						       const std::string &resolved_model_path,
						       const volatile sig_atomic_t *cancel_flag,
						       const std::string &server_bin_override = {});

std::unique_ptr<BenchDriver> create_infer_bench_driver(const InstallPaths &paths,
						       const BenchOptions &opts,
						       const std::string &resolved_model_path,
						       const volatile sig_atomic_t *cancel_flag,
						       const std::string &infer_bin_override = {});

/* CLI handler: `cinder bench ...` */
int cmd_bench(const InstallPaths &paths, const std::vector<std::string> &args);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_BENCH_H */
