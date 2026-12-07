/*
 * Cinder: engine/perf_profiler.h
 *
 * Format-agnostic, zero-overhead-when-off unified performance profiler across
 * CPU scheduler, Metal 4 GPU, R9700 HIP GPU, and dual-GPU ring fabric.
 *
 * Exports:
 *   - Terminal stage breakdown summary (--profile / --profile-ops)
 *   - Machine-readable schema_version 1 JSON report (--profile-json)
 *   - Chrome/Perfetto Trace Event JSON timeline (--trace)
 */
#ifndef CINDER_ENGINE_PERF_PROFILER_H
#define CINDER_ENGINE_PERF_PROFILER_H

#include <atomic>
#include "json.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace cinder {

inline constexpr size_t kDefaultPerfMaxEvents = 262144u;

enum class PerfLane : uint8_t {
	CpuScheduler = 1u,
	CpuWorker    = 2u,
	GpuMetal     = 3u,
	GpuHip       = 4u,
	FabricRing   = 5u,
};

enum class PerfEventKind : uint8_t {
	Span    = 0u,
	Counter = 1u,
};

enum class PerfPhase : uint8_t {
	Prefill = 0u,
	Decode  = 1u,
};

enum class PerfStage : uint8_t {
	Embed     = 0u,
	Layers    = 1u,
	LmHead    = 2u,
	D2hLogits = 3u,
	Sample    = 4u,
	Grammar   = 5u,
	KvSync    = 6u,
	Handoff   = 7u,
	Count     = 8u,
	None      = 255u,
};

enum class PerfOpBucket : uint8_t {
	AttnQkvProj    = 0u,
	AttnCore       = 1u,
	AttnOutProj    = 2u,
	FfnRouter      = 3u,
	FfnMlpOrExperts = 4u,
	LayerGlue      = 5u,
	Count          = 6u,
};

/* aux1 bit flags for PerfEvent */
inline constexpr uint32_t kPerfFlagGraphReplay = 1u << 0u;
inline constexpr uint32_t kPerfFlagPrefill     = 1u << 1u;

struct PerfEvent {
	const char   *name       = nullptr; /* static literal */
	const char   *cat        = nullptr; /* static literal: "sched", "metal", "hip", "fabric", "op" */
	uint64_t      ts_ns      = 0u;      /* nanoseconds relative to profiler epoch */
	uint64_t      dur_ns     = 0u;
	uint64_t      bytes      = 0u;
	uint32_t      n_tokens   = 0u;
	uint32_t      batch_size = 0u;
	uint32_t      aux0       = 0u;      /* layer_start or step_idx */
	uint32_t      aux1       = 0u;      /* layer_end or kPerfFlag* */
	PerfLane      lane       = PerfLane::CpuScheduler;
	PerfEventKind kind       = PerfEventKind::Span;
	uint8_t       pad[6]{};
};
static_assert(sizeof(PerfEvent) == 64u, "PerfEvent must remain 64 bytes");

struct PerfRunMetadata {
	std::string mode;
	std::string model;
	std::string format;
	std::string matmul_path;
	std::string kv_type_k;
	std::string kv_type_v;
	uint32_t    prefill_chunk                       = 0u;
	uint32_t    batch_size                          = 1u;
	bool        profile_ops                         = false;
	bool        hip_graph_enabled                   = true;
	bool        hip_graph_disabled_for_op_profiling = false;
};

struct PerfMetalCounters {
	bool     active               = false;
	bool     gpu_timing_available = false;
	bool     op_timing_available  = false;
	uint64_t cb_commits           = 0u;
	uint64_t encoders             = 0u;
	uint64_t sync_calls           = 0u;
	uint64_t gpu_active_ns        = 0u;
	uint64_t sync_wait_ns         = 0u;
	uint64_t logits_memcpy_bytes  = 0u;
};

struct PerfHipCounters {
	bool     active               = false;
	bool     gpu_timing_available = false;
	uint64_t graph_replays        = 0u;
	uint64_t graph_captures       = 0u;
	uint64_t eager_steps          = 0u;
	uint64_t kernel_launches      = 0u;
	uint64_t sync_calls           = 0u;
	uint64_t gpu_active_ns        = 0u;
	uint64_t sync_wait_ns         = 0u;
	uint64_t h2d_bytes            = 0u;
	uint64_t d2h_bytes            = 0u;
	uint64_t d2d_bytes            = 0u;
};

struct PerfDualGpuCounters {
	bool     active                    = false;
	uint64_t handoff_count             = 0u;
	uint64_t handoff_total_ns          = 0u;
	uint64_t handoff_bytes             = 0u;
	uint64_t expert_split_active_layers = 0u;
	uint64_t expert_split_skip_layers   = 0u;
	uint64_t expert_split_min_ns       = 0u;
	uint64_t expert_split_max_ns       = 0u;
};

class PerfProfiler {
public:
	explicit PerfProfiler(bool profile_ops = false,
			      size_t max_events = kDefaultPerfMaxEvents);

	bool   profile_ops() const { return profile_ops_; }
	size_t max_events() const { return max_events_; }

	/* Reset recorded spans, stages, and counters while preserving run metadata and epoch. */
	void reset();

	/* Nanoseconds elapsed since profiler start. */
	uint64_t now_ns() const;

	/* Anchor Apple CACurrentMediaTime() / [MTLCommandBuffer GPUStartTime] once onto now_ns(). */
	void     set_cf_epoch(double cf_media_time_sec);
	uint64_t cf_time_to_ns(double cf_sec) const;

	void record_span(PerfLane lane,
			 const char *cat,
			 const char *name,
			 uint64_t ts_ns,
			 uint64_t dur_ns,
			 uint32_t n_tokens = 0u,
			 uint32_t batch_size = 0u,
			 uint32_t aux0 = 0u,
			 uint32_t aux1 = 0u,
			 uint64_t bytes = 0u);

	void record_counter(PerfLane lane,
			    const char *name,
			    uint64_t ts_ns,
			    uint64_t value);

	void add_stage_ns(PerfPhase phase, PerfStage stage, uint64_t dur_ns);
	void add_op_bucket_ns(PerfPhase phase, PerfOpBucket bucket, uint64_t dur_ns);
	void record_step_duration(PerfPhase phase, uint64_t dur_ns);
	void record_handoff(uint64_t dur_ns, uint64_t bytes);
	void record_expert_split_layer(uint64_t local_ns, uint64_t remote_ns, bool active);

	/* Metal backend telemetry updates */
	void set_metal_capabilities(bool active, bool gpu_timing, bool op_timing);
	void add_metal_cb(uint64_t gpu_dur_ns, uint32_t encoders);
	void add_metal_sync(uint64_t wait_ns);
	void add_metal_logits_memcpy(uint64_t bytes);

	/* R9700 HIP backend telemetry updates */
	void set_hip_capabilities(bool active, bool gpu_timing, bool graph_disabled_for_ops);
	void add_hip_gpu_active_ns(uint64_t gpu_dur_ns);
	void add_hip_sync(uint64_t wait_ns);
	void add_hip_step(bool graph_replay, bool graph_capture);
	void add_hip_kernel_launches(uint64_t count);
	void add_hip_transfer_bytes(uint64_t h2d, uint64_t d2h, uint64_t d2d);

	void set_dual_gpu_active(bool active);
	void set_run_metadata(const PerfRunMetadata &meta);
	void set_throughput(double prefill_ms,
			    double decode_ms,
			    double ttft_ms,
			    uint32_t prompt_tokens,
			    uint32_t generated_tokens,
			    int32_t decode_tokens_override = -1);

	JsonValue   to_json() const;
	std::string format_terminal_summary() const;
	int         write_profile_json(const std::string &path, std::string *err = nullptr) const;
	int         write_trace_json(const std::string &path, std::string *err = nullptr) const;

	static const char *op_bucket_name(PerfOpBucket b);
private:
	bool                     profile_ops_ = false;
	size_t                   max_events_  = kDefaultPerfMaxEvents;
	std::atomic<int64_t>     t0_ns_{0};

	mutable std::mutex       mu_;
	bool                     cf_epoch_set_   = false;
	double                   cf_epoch_sec_   = 0.0;
	uint64_t                 cf_epoch_ns_    = 0u;

	PerfRunMetadata          meta_{};
	double                   prefill_ms_             = 0.0;
	double                   decode_ms_              = 0.0;
	double                   ttft_ms_                = 0.0;
	uint32_t                 prompt_tokens_          = 0u;
	uint32_t                 generated_tokens_       = 0u;
	int32_t                  decode_tokens_override_ = -1;
	std::array<std::array<uint64_t, static_cast<size_t>(PerfStage::Count)>, 2u>    stage_ns_{};
	std::array<std::array<uint64_t, static_cast<size_t>(PerfOpBucket::Count)>, 2u> op_bucket_ns_{};

	std::vector<uint64_t>    prefill_step_ns_;
	std::vector<uint64_t>    decode_step_ns_;
	std::vector<uint64_t>    handoff_ns_;

	PerfMetalCounters        metal_{};
	PerfHipCounters          hip_{};
	PerfDualGpuCounters      dual_gpu_{};

	std::vector<PerfEvent>   events_;
	uint64_t                 dropped_events_ = 0u;
};

/*
 * Zero-overhead-when-off RAII span recorder.
 * When `profiler` is nullptr, constructor and destructor perform a single
 * predicted-not-taken null check and touch no clocks or memory.
 */
class PerfScope {
public:
	PerfScope(PerfProfiler *profiler,
		  PerfLane lane,
		  const char *cat,
		  const char *name,
		  PerfPhase phase = PerfPhase::Decode,
		  PerfStage stage = PerfStage::None,
		  uint32_t n_tokens = 0u,
		  uint32_t batch_size = 0u,
		  uint32_t aux0 = 0u,
		  uint32_t aux1 = 0u,
		  uint64_t bytes = 0u) noexcept
		: prof_(profiler),
		  lane_(lane),
		  cat_(cat),
		  name_(name),
		  phase_(phase),
		  stage_(stage),
		  n_tokens_(n_tokens),
		  batch_size_(batch_size),
		  aux0_(aux0),
		  aux1_(aux1),
		  bytes_(bytes)
	{
		if (__builtin_expect(prof_ != nullptr, 0))
			start_ns_ = prof_->now_ns();
	}

	~PerfScope()
	{
		if (__builtin_expect(prof_ != nullptr, 0)) {
			const uint64_t end_ns = prof_->now_ns();
			const uint64_t dur_ns = (end_ns >= start_ns_) ? (end_ns - start_ns_) : 0u;
			prof_->record_span(lane_, cat_, name_, start_ns_, dur_ns,
					   n_tokens_, batch_size_, aux0_, aux1_, bytes_);
			if (stage_ != PerfStage::None)
				prof_->add_stage_ns(phase_, stage_, dur_ns);
		}
	}

	PerfScope(const PerfScope &) = delete;
	PerfScope &operator=(const PerfScope &) = delete;

	void set_bytes(uint64_t bytes) noexcept { bytes_ = bytes; }
	void set_aux(uint32_t aux0, uint32_t aux1) noexcept
	{
		aux0_ = aux0;
		aux1_ = aux1;
	}

private:
	PerfProfiler *prof_       = nullptr;
	PerfLane      lane_       = PerfLane::CpuScheduler;
	const char   *cat_        = nullptr;
	const char   *name_       = nullptr;
	PerfPhase     phase_      = PerfPhase::Decode;
	PerfStage     stage_      = PerfStage::None;
	uint32_t      n_tokens_   = 0u;
	uint32_t      batch_size_ = 0u;
	uint32_t      aux0_       = 0u;
	uint32_t      aux1_       = 0u;
	uint64_t      bytes_      = 0u;
	uint64_t      start_ns_   = 0u;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_PERF_PROFILER_H */
