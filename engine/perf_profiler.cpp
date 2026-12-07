/*
 * Cinder: engine/perf_profiler.cpp
 *
 * Thread-safe PerfProfiler implementation, percentile aggregation, terminal
 * breakdown formatter, schema_version 1 JSON report writer, and streaming
 * Chrome/Perfetto Trace Event JSON exporter.
 */
#include "perf_profiler.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#ifdef __APPLE__
#include <time.h>
#endif
#include <cstring>

namespace cinder {

namespace {

double ns_to_ms(uint64_t ns)
{
	return static_cast<double>(ns) * 1e-6;
}
int64_t steady_now_ns()
{
	return std::chrono::duration_cast<std::chrono::nanoseconds>(
		       std::chrono::steady_clock::now().time_since_epoch())
		.count();
}

double uptime_now_sec()
{
#ifdef __APPLE__
	return static_cast<double>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) * 1e-9;
#else
	return static_cast<double>(steady_now_ns()) * 1e-9;
#endif
}


double ns_to_us(uint64_t ns)
{
	return static_cast<double>(ns) * 1e-3;
}

double percentile_ns(const std::vector<uint64_t> &samples, double pct)
{
	if (samples.empty())
		return 0.0;
	std::vector<uint64_t> sorted = samples;
	std::sort(sorted.begin(), sorted.end());
	const double rank = pct * static_cast<double>(sorted.size());
	size_t idx = (rank <= 1.0) ? 0u : static_cast<size_t>(std::ceil(rank)) - 1u;
	if (idx >= sorted.size())
		idx = sorted.size() - 1u;
	return static_cast<double>(sorted[idx]);
}

int write_text_file(const std::string &path, const std::string &data, std::string *err)
{
	if (path.empty()) {
		if (err)
			*err = "empty output path";
		return -EINVAL;
	}
	std::FILE *fp = std::fopen(path.c_str(), "wb");
	if (!fp) {
		const int e = errno ? errno : EIO;
		if (err)
			*err = "failed to open '" + path + "': " + std::strerror(e);
		return -e;
	}
	if (!data.empty() && std::fwrite(data.data(), 1u, data.size(), fp) != data.size()) {
		const int e = errno ? errno : EIO;
		std::fclose(fp);
		if (err)
			*err = "failed to write '" + path + "': " + std::strerror(e);
		return -e;
	}
	if (std::fclose(fp) != 0) {
		const int e = errno ? errno : EIO;
		if (err)
			*err = "failed to close '" + path + "': " + std::strerror(e);
		return -e;
	}
	return 0;
}

const char *stage_json_key(PerfStage s)
{
	switch (s) {
	case PerfStage::Embed:     return "embed_ms";
	case PerfStage::Layers:    return "layers_ms";
	case PerfStage::LmHead:    return "lm_head_ms";
	case PerfStage::D2hLogits: return "d2h_logits_ms";
	case PerfStage::Sample:    return "sample_ms";
	case PerfStage::Grammar:   return "grammar_ms";
	case PerfStage::KvSync:    return "kv_sync_ms";
	case PerfStage::Handoff:   return "handoff_ms";
	case PerfStage::Count:
	case PerfStage::None:
		break;
	}
	return "unknown_ms";
}

const char *op_bucket_json_key(PerfOpBucket b)
{
	switch (b) {
	case PerfOpBucket::AttnQkvProj:     return "attn_qkv_proj_ms";
	case PerfOpBucket::AttnCore:        return "attn_core_ms";
	case PerfOpBucket::AttnOutProj:     return "attn_out_proj_ms";
	case PerfOpBucket::FfnRouter:       return "ffn_router_ms";
	case PerfOpBucket::FfnMlpOrExperts: return "ffn_mlp_or_experts_ms";
	case PerfOpBucket::LayerGlue:       return "layer_glue_ms";
	case PerfOpBucket::Count:
		break;
	}
	return "unknown_ms";
}

} /* anonymous namespace */

const char *PerfProfiler::op_bucket_name(PerfOpBucket b)
{
	switch (b) {
	case PerfOpBucket::AttnQkvProj:     return "attn_qkv_proj";
	case PerfOpBucket::AttnCore:        return "attn_core";
	case PerfOpBucket::AttnOutProj:     return "attn_out_proj";
	case PerfOpBucket::FfnRouter:       return "ffn_router";
	case PerfOpBucket::FfnMlpOrExperts: return "ffn_mlp_or_experts";
	case PerfOpBucket::LayerGlue:       return "layer_glue";
	case PerfOpBucket::Count:
		break;
	}
	return "unknown";
}

PerfProfiler::PerfProfiler(bool profile_ops, size_t max_events)
	: profile_ops_(profile_ops),
	  max_events_(max_events),
	  t0_ns_(steady_now_ns()),
	  cf_epoch_set_(true),
	  cf_epoch_sec_(uptime_now_sec()),
	  cf_epoch_ns_(0u)
{
	if (max_events_ > 0u)
		events_.reserve(std::min<size_t>(max_events_, 4096u));
}

void PerfProfiler::reset()
{
	std::lock_guard<std::mutex> lk(mu_);
	t0_ns_.store(steady_now_ns(), std::memory_order_release);
	cf_epoch_set_ = true;
	cf_epoch_sec_ = uptime_now_sec();
	cf_epoch_ns_  = 0u;

	prefill_ms_             = 0.0;
	decode_ms_              = 0.0;
	ttft_ms_                = 0.0;
	prompt_tokens_          = 0u;
	generated_tokens_       = 0u;
	decode_tokens_override_ = -1;
	for (auto &row : stage_ns_)
		row.fill(0u);
	for (auto &row : op_bucket_ns_)
		row.fill(0u);

	prefill_step_ns_.clear();
	decode_step_ns_.clear();
	handoff_ns_.clear();

	const bool metal_active = metal_.active;
	const bool metal_gpu_t  = metal_.gpu_timing_available;
	const bool metal_op_t   = metal_.op_timing_available;
	metal_ = PerfMetalCounters{};
	metal_.active               = metal_active;
	metal_.gpu_timing_available = metal_gpu_t;
	metal_.op_timing_available  = metal_op_t;

	const bool hip_active = hip_.active;
	const bool hip_gpu_t  = hip_.gpu_timing_available;
	hip_ = PerfHipCounters{};
	hip_.active               = hip_active;
	hip_.gpu_timing_available = hip_gpu_t;

	const bool dg_active = dual_gpu_.active;
	dual_gpu_ = PerfDualGpuCounters{};
	dual_gpu_.active = dg_active;

	events_.clear();
	dropped_events_ = 0u;
}

uint64_t PerfProfiler::now_ns() const
{
	const int64_t now = steady_now_ns();
	const int64_t t0  = t0_ns_.load(std::memory_order_acquire);
	return (now > t0) ? static_cast<uint64_t>(now - t0) : 0u;
}

void PerfProfiler::set_cf_epoch(double cf_media_time_sec)
{
	std::lock_guard<std::mutex> lk(mu_);
	cf_epoch_set_ = true;
	cf_epoch_sec_ = cf_media_time_sec;
	cf_epoch_ns_  = now_ns();
}

uint64_t PerfProfiler::cf_time_to_ns(double cf_sec) const
{
	std::lock_guard<std::mutex> lk(mu_);
	if (!cf_epoch_set_ || !std::isfinite(cf_sec))
		return now_ns();
	const double delta_ns = (cf_sec - cf_epoch_sec_) * 1e9;
	const double mapped   = static_cast<double>(cf_epoch_ns_) + delta_ns;
	if (!std::isfinite(mapped) || mapped <= 0.0)
		return 0u;
	return static_cast<uint64_t>(mapped);
}

void PerfProfiler::record_span(PerfLane lane,
			       const char *cat,
			       const char *name,
			       uint64_t ts_ns,
			       uint64_t dur_ns,
			       uint32_t n_tokens,
			       uint32_t batch_size,
			       uint32_t aux0,
			       uint32_t aux1,
			       uint64_t bytes)
{
	std::lock_guard<std::mutex> lk(mu_);
	if (events_.size() >= max_events_) {
		dropped_events_++;
		return;
	}
	PerfEvent ev{};
	ev.name       = name ? name : "unnamed";
	ev.cat        = cat ? cat : "sched";
	ev.ts_ns      = ts_ns;
	ev.dur_ns     = dur_ns;
	ev.bytes      = bytes;
	ev.n_tokens   = n_tokens;
	ev.batch_size = batch_size;
	ev.aux0       = aux0;
	ev.aux1       = aux1;
	ev.lane       = lane;
	ev.kind       = PerfEventKind::Span;
	events_.push_back(ev);
}

void PerfProfiler::record_counter(PerfLane lane,
				  const char *name,
				  uint64_t ts_ns,
				  uint64_t value)
{
	std::lock_guard<std::mutex> lk(mu_);
	if (events_.size() >= max_events_) {
		dropped_events_++;
		return;
	}
	PerfEvent ev{};
	ev.name  = name ? name : "counter";
	ev.cat   = "counter";
	ev.ts_ns = ts_ns;
	ev.bytes = value;
	ev.lane  = lane;
	ev.kind  = PerfEventKind::Counter;
	events_.push_back(ev);
}

void PerfProfiler::add_stage_ns(PerfPhase phase, PerfStage stage, uint64_t dur_ns)
{
	const size_t pi = static_cast<size_t>(phase);
	const size_t si = static_cast<size_t>(stage);
	if (pi >= 2u || si >= static_cast<size_t>(PerfStage::Count))
		return;
	std::lock_guard<std::mutex> lk(mu_);
	stage_ns_[pi][si] += dur_ns;
}

void PerfProfiler::add_op_bucket_ns(PerfPhase phase, PerfOpBucket bucket, uint64_t dur_ns)
{
	const size_t pi = static_cast<size_t>(phase);
	const size_t bi = static_cast<size_t>(bucket);
	if (pi >= 2u || bi >= static_cast<size_t>(PerfOpBucket::Count))
		return;
	std::lock_guard<std::mutex> lk(mu_);
	op_bucket_ns_[pi][bi] += dur_ns;
}

void PerfProfiler::record_step_duration(PerfPhase phase, uint64_t dur_ns)
{
	std::lock_guard<std::mutex> lk(mu_);
	if (phase == PerfPhase::Prefill)
		prefill_step_ns_.push_back(dur_ns);
	else
		decode_step_ns_.push_back(dur_ns);
}

void PerfProfiler::record_handoff(uint64_t dur_ns, uint64_t bytes)
{
	std::lock_guard<std::mutex> lk(mu_);
	dual_gpu_.active = true;
	dual_gpu_.handoff_count++;
	dual_gpu_.handoff_total_ns += dur_ns;
	dual_gpu_.handoff_bytes    += bytes;
	handoff_ns_.push_back(dur_ns);
}

void PerfProfiler::record_expert_split_layer(uint64_t local_ns, uint64_t remote_ns, bool active)
{
	std::lock_guard<std::mutex> lk(mu_);
	dual_gpu_.active = true;
	if (active) {
		dual_gpu_.expert_split_active_layers++;
		dual_gpu_.expert_split_min_ns += std::min(local_ns, remote_ns);
		dual_gpu_.expert_split_max_ns += std::max(local_ns, remote_ns);
	} else {
		dual_gpu_.expert_split_skip_layers++;
	}
}

void PerfProfiler::set_metal_capabilities(bool active, bool gpu_timing, bool op_timing)
{
	std::lock_guard<std::mutex> lk(mu_);
	metal_.active               = active;
	metal_.gpu_timing_available = gpu_timing;
	metal_.op_timing_available  = op_timing;
}

void PerfProfiler::add_metal_cb(uint64_t gpu_dur_ns, uint32_t encoders)
{
	std::lock_guard<std::mutex> lk(mu_);
	metal_.active = true;
	metal_.cb_commits++;
	metal_.encoders      += encoders;
	metal_.gpu_active_ns += gpu_dur_ns;
}

void PerfProfiler::add_metal_sync(uint64_t wait_ns)
{
	std::lock_guard<std::mutex> lk(mu_);
	metal_.active = true;
	metal_.sync_calls++;
	metal_.sync_wait_ns += wait_ns;
}

void PerfProfiler::add_metal_logits_memcpy(uint64_t bytes)
{
	std::lock_guard<std::mutex> lk(mu_);
	metal_.active = true;
	metal_.logits_memcpy_bytes += bytes;
}

void PerfProfiler::set_hip_capabilities(bool active, bool gpu_timing, bool graph_disabled_for_ops)
{
	std::lock_guard<std::mutex> lk(mu_);
	hip_.active                               = active;
	hip_.gpu_timing_available                 = gpu_timing;
	meta_.hip_graph_disabled_for_op_profiling = graph_disabled_for_ops;
}

void PerfProfiler::add_hip_gpu_active_ns(uint64_t gpu_dur_ns)
{
	std::lock_guard<std::mutex> lk(mu_);
	hip_.active         = true;
	hip_.gpu_active_ns += gpu_dur_ns;
}

void PerfProfiler::add_hip_sync(uint64_t wait_ns)
{
	std::lock_guard<std::mutex> lk(mu_);
	hip_.active = true;
	hip_.sync_calls++;
	hip_.sync_wait_ns += wait_ns;
}

void PerfProfiler::add_hip_step(bool graph_replay, bool graph_capture)
{
	std::lock_guard<std::mutex> lk(mu_);
	hip_.active = true;
	if (graph_capture)
		hip_.graph_captures++;
	else if (graph_replay)
		hip_.graph_replays++;
	else
		hip_.eager_steps++;
}

void PerfProfiler::add_hip_kernel_launches(uint64_t count)
{
	std::lock_guard<std::mutex> lk(mu_);
	hip_.active           = true;
	hip_.kernel_launches += count;
}

void PerfProfiler::add_hip_transfer_bytes(uint64_t h2d, uint64_t d2h, uint64_t d2d)
{
	std::lock_guard<std::mutex> lk(mu_);
	hip_.active     = true;
	hip_.h2d_bytes += h2d;
	hip_.d2h_bytes += d2h;
	hip_.d2d_bytes += d2d;
}

void PerfProfiler::set_dual_gpu_active(bool active)
{
	std::lock_guard<std::mutex> lk(mu_);
	dual_gpu_.active = active;
}

void PerfProfiler::set_run_metadata(const PerfRunMetadata &meta)
{
	std::lock_guard<std::mutex> lk(mu_);
	const bool prev_graph_disabled = meta_.hip_graph_disabled_for_op_profiling;
	meta_ = meta;
	meta_.profile_ops = profile_ops_;
	if (prev_graph_disabled)
		meta_.hip_graph_disabled_for_op_profiling = true;
}

void PerfProfiler::set_throughput(double prefill_ms,
				  double decode_ms,
				  double ttft_ms,
				  uint32_t prompt_tokens,
				  uint32_t generated_tokens,
				  int32_t decode_tokens_override)
{
	std::lock_guard<std::mutex> lk(mu_);
	prefill_ms_             = prefill_ms;
	decode_ms_              = decode_ms;
	ttft_ms_                = ttft_ms;
	prompt_tokens_          = prompt_tokens;
	generated_tokens_       = generated_tokens;
	decode_tokens_override_ = decode_tokens_override;
}

JsonValue PerfProfiler::to_json() const
{
	std::lock_guard<std::mutex> lk(mu_);

	JsonValue root = JsonValue::make_object();
	root["schema_version"] = static_cast<int64_t>(1);

	JsonValue run = JsonValue::make_object();
	run["mode"]                                = meta_.mode;
	run["model"]                               = meta_.model;
	run["format"]                              = meta_.format;
	run["matmul_path"]                         = meta_.matmul_path;
	run["kv_type_k"]                           = meta_.kv_type_k;
	run["kv_type_v"]                           = meta_.kv_type_v;
	run["prefill_chunk"]                       = static_cast<int64_t>(meta_.prefill_chunk);
	run["batch_size"]                          = static_cast<int64_t>(meta_.batch_size);
	run["prompt_tokens"]                       = static_cast<int64_t>(prompt_tokens_);
	run["generated_tokens"]                    = static_cast<int64_t>(generated_tokens_);
	run["profile_ops"]                         = profile_ops_;
	run["hip_graph_enabled"]                   = meta_.hip_graph_enabled;
	run["hip_graph_disabled_for_op_profiling"] = meta_.hip_graph_disabled_for_op_profiling;
	root["run"] = std::move(run);

	const double prefill_tok_s =
		(prefill_ms_ > 0.0) ? (static_cast<double>(prompt_tokens_) * 1e3 / prefill_ms_) : 0.0;
	const uint32_t eff_dec_toks =
		(decode_tokens_override_ >= 0)
			? static_cast<uint32_t>(decode_tokens_override_)
			: ((generated_tokens_ > 1u) ? (generated_tokens_ - 1u) : 0u);
	const double decode_tok_s =
		(decode_ms_ > 0.0 && eff_dec_toks > 0u)
			? (static_cast<double>(eff_dec_toks) * 1e3 / decode_ms_)
			: 0.0;
	JsonValue tp = JsonValue::make_object();
	tp["prefill_ms"]         = prefill_ms_;
	tp["decode_ms"]          = decode_ms_;
	tp["ttft_ms"]            = ttft_ms_;
	tp["prefill_tok_s"]      = prefill_tok_s;
	tp["decode_tok_s"]       = decode_tok_s;
	tp["decode_step_p50_ms"] = percentile_ns(decode_step_ns_, 0.50) * 1e-6;
	tp["decode_step_p95_ms"] = percentile_ns(decode_step_ns_, 0.95) * 1e-6;
	tp["decode_step_p99_ms"] = percentile_ns(decode_step_ns_, 0.99) * 1e-6;
	root["throughput"] = std::move(tp);

	auto make_stages = [&](PerfPhase phase) {
		JsonValue obj = JsonValue::make_object();
		const size_t pi = static_cast<size_t>(phase);
		for (size_t i = 0; i < static_cast<size_t>(PerfStage::Count); i++) {
			obj[stage_json_key(static_cast<PerfStage>(i))] = ns_to_ms(stage_ns_[pi][i]);
		}
		return obj;
	};
	root["stages_prefill"] = make_stages(PerfPhase::Prefill);
	root["stages_decode"]  = make_stages(PerfPhase::Decode);

	auto make_ops = [&](PerfPhase phase) {
		JsonValue obj = JsonValue::make_object();
		const size_t pi = static_cast<size_t>(phase);
		for (size_t i = 0; i < static_cast<size_t>(PerfOpBucket::Count); i++) {
			obj[op_bucket_json_key(static_cast<PerfOpBucket>(i))] = ns_to_ms(op_bucket_ns_[pi][i]);
		}
		return obj;
	};
	root["op_buckets_prefill"] = make_ops(PerfPhase::Prefill);
	root["op_buckets_decode"]  = make_ops(PerfPhase::Decode);

	JsonValue m = JsonValue::make_object();
	m["active"]               = metal_.active;
	m["gpu_timing_available"] = metal_.gpu_timing_available;
	m["op_timing_available"]  = metal_.op_timing_available;
	m["cb_commits"]           = static_cast<int64_t>(metal_.cb_commits);
	m["encoders"]             = static_cast<int64_t>(metal_.encoders);
	m["sync_calls"]           = static_cast<int64_t>(metal_.sync_calls);
	m["gpu_active_ms"]        = ns_to_ms(metal_.gpu_active_ns);
	m["sync_wait_ms"]         = ns_to_ms(metal_.sync_wait_ns);
	m["logits_memcpy_bytes"]  = static_cast<int64_t>(metal_.logits_memcpy_bytes);
	root["metal"] = std::move(m);

	JsonValue h = JsonValue::make_object();
	h["active"]               = hip_.active;
	h["gpu_timing_available"] = hip_.gpu_timing_available;
	h["graph_replays"]        = static_cast<int64_t>(hip_.graph_replays);
	h["graph_captures"]       = static_cast<int64_t>(hip_.graph_captures);
	h["eager_steps"]          = static_cast<int64_t>(hip_.eager_steps);
	h["kernel_launches"]      = static_cast<int64_t>(hip_.kernel_launches);
	h["sync_calls"]           = static_cast<int64_t>(hip_.sync_calls);
	h["gpu_active_ms"]        = ns_to_ms(hip_.gpu_active_ns);
	h["sync_wait_ms"]         = ns_to_ms(hip_.sync_wait_ns);
	h["h2d_bytes"]            = static_cast<int64_t>(hip_.h2d_bytes);
	h["d2h_bytes"]            = static_cast<int64_t>(hip_.d2h_bytes);
	h["d2d_bytes"]            = static_cast<int64_t>(hip_.d2d_bytes);
	root["hip"] = std::move(h);

	const double overlap = (dual_gpu_.expert_split_max_ns > 0u)
				       ? (static_cast<double>(dual_gpu_.expert_split_min_ns) /
					  static_cast<double>(dual_gpu_.expert_split_max_ns))
				       : 0.0;
	JsonValue dg = JsonValue::make_object();
	dg["active"]                     = dual_gpu_.active;
	dg["handoff_count"]              = static_cast<int64_t>(dual_gpu_.handoff_count);
	dg["handoff_total_us"]           = ns_to_us(dual_gpu_.handoff_total_ns);
	dg["handoff_p95_us"]             = percentile_ns(handoff_ns_, 0.95) * 1e-3;
	dg["handoff_bytes"]              = static_cast<int64_t>(dual_gpu_.handoff_bytes);
	dg["expert_split_active_layers"] = static_cast<int64_t>(dual_gpu_.expert_split_active_layers);
	dg["expert_split_skip_layers"]   = static_cast<int64_t>(dual_gpu_.expert_split_skip_layers);
	dg["expert_split_overlap_ratio"] = overlap;
	root["dual_gpu"] = std::move(dg);

	JsonValue tr = JsonValue::make_object();
	tr["events_recorded"] = static_cast<int64_t>(events_.size());
	tr["events_dropped"]  = static_cast<int64_t>(dropped_events_);
	tr["truncated"]       = (dropped_events_ > 0u);
	root["trace"] = std::move(tr);

	return root;
}

std::string PerfProfiler::format_terminal_summary() const
{
	std::lock_guard<std::mutex> lk(mu_);
	std::string out;
	char buf[512];

	const double prefill_tok_s =
		(prefill_ms_ > 0.0) ? (static_cast<double>(prompt_tokens_) * 1e3 / prefill_ms_) : 0.0;
	const uint32_t eff_dec_toks =
		(decode_tokens_override_ >= 0)
			? static_cast<uint32_t>(decode_tokens_override_)
			: ((generated_tokens_ > 1u) ? (generated_tokens_ - 1u) : 0u);
	const double decode_tok_s =
		(decode_ms_ > 0.0 && eff_dec_toks > 0u)
			? (static_cast<double>(eff_dec_toks) * 1e3 / decode_ms_)
			: 0.0;
	const double p50 = percentile_ns(decode_step_ns_, 0.50) * 1e-6;
	const double p95 = percentile_ns(decode_step_ns_, 0.95) * 1e-6;
	const double p99 = percentile_ns(decode_step_ns_, 0.99) * 1e-6;

	out += "\n[cinder-profile] mode=";
	out += meta_.mode.empty() ? "unknown" : meta_.mode;
	out += " model=";
	out += meta_.model.empty() ? "unknown" : meta_.model;
	out += " format=";
	out += meta_.format.empty() ? "unknown" : meta_.format;
	std::snprintf(buf, sizeof(buf),
		      " batch=%u prompt=%u gen=%u\n"
		      "  throughput: prefill=%.2f tok/s (%.2f ms)  decode=%.2f tok/s (%.2f ms)  "
		      "ttft=%.2f ms  step_ms(p50=%.2f p95=%.2f p99=%.2f)\n",
		      meta_.batch_size,
		      prompt_tokens_,
		      generated_tokens_,
		      prefill_tok_s, prefill_ms_,
		      decode_tok_s, decode_ms_,
		      ttft_ms_, p50, p95, p99);
	out += buf;
	auto append_stage_block = [&](const char *title, PerfPhase phase, double denom_ms, size_t n_steps) {
		const size_t pi = static_cast<size_t>(phase);
		uint64_t sum_ns = 0u;
		for (uint64_t v : stage_ns_[pi])
			sum_ns += v;
		if (sum_ns == 0u)
			return;
		const double base_ms = (denom_ms > 0.0) ? denom_ms : ns_to_ms(sum_ns);
		const double steps = (n_steps > 0u) ? static_cast<double>(n_steps) : 1.0;
		std::snprintf(buf, sizeof(buf), "  stages (%s, %zu steps):\n", title, n_steps);
		out += buf;
		static const char *kNames[] = {
			"embed", "layers", "lm_head", "d2h_logits",
			"sample", "grammar", "kv_sync", "handoff"
		};
		for (size_t i = 0; i < static_cast<size_t>(PerfStage::Count); i++) {
			if (stage_ns_[pi][i] == 0u)
				continue;
			const double ms = ns_to_ms(stage_ns_[pi][i]);
			const double pct = (base_ms > 0.0) ? (100.0 * ms / base_ms) : 0.0;
			std::snprintf(buf, sizeof(buf),
				      "    %-12s %8.2f ms  (%7.3f ms/step, %5.1f%%)\n",
				      kNames[i], ms, ms / steps, pct);
			out += buf;
		}
		if (profile_ops_) {
			uint64_t op_sum = 0u;
			for (uint64_t v : op_bucket_ns_[pi])
				op_sum += v;
			if (op_sum > 0u) {
				const double op_ms = ns_to_ms(op_sum);
				std::snprintf(buf, sizeof(buf), "  op buckets (%s):\n", title);
				out += buf;
				for (size_t i = 0; i < static_cast<size_t>(PerfOpBucket::Count); i++) {
					if (op_bucket_ns_[pi][i] == 0u)
						continue;
					const double ms = ns_to_ms(op_bucket_ns_[pi][i]);
					std::snprintf(buf, sizeof(buf),
						      "    %-20s %8.2f ms  (%5.1f%% of ops)\n",
						      op_bucket_name(static_cast<PerfOpBucket>(i)),
						      ms, (op_ms > 0.0) ? (100.0 * ms / op_ms) : 0.0);
					out += buf;
				}
			}
		}
	};

	append_stage_block("prefill", PerfPhase::Prefill, prefill_ms_,
			   prefill_step_ns_.empty() ? 1u : prefill_step_ns_.size());
	append_stage_block("decode", PerfPhase::Decode, decode_ms_, decode_step_ns_.size());

	const double total_wall_ms = prefill_ms_ + decode_ms_;
	const double dec_steps = std::max<double>(1.0, static_cast<double>(decode_step_ns_.size()));

	if (metal_.active) {
		const double gpu_ms  = ns_to_ms(metal_.gpu_active_ns);
		const double wait_ms = ns_to_ms(metal_.sync_wait_ns);
		const double busy_pct = (total_wall_ms > 0.0) ? (100.0 * gpu_ms / total_wall_ms) : 0.0;
		std::snprintf(buf, sizeof(buf),
			      "  metal: cb_commits=%llu encoders=%llu syncs=%llu "
			      "gpu_active=%.2f ms (%.1f%% wall) sync_wait=%.2f ms "
			      "logits_memcpy=%.1f KB/step gpu_timing=%s op_timing=%s\n",
			      static_cast<unsigned long long>(metal_.cb_commits),
			      static_cast<unsigned long long>(metal_.encoders),
			      static_cast<unsigned long long>(metal_.sync_calls),
			      gpu_ms, busy_pct, wait_ms,
			      (static_cast<double>(metal_.logits_memcpy_bytes) / 1024.0) / dec_steps,
			      metal_.gpu_timing_available ? "yes" : "no",
			      metal_.op_timing_available ? "yes" : "no");
		out += buf;
	}

	if (hip_.active) {
		const uint64_t total_steps = hip_.graph_replays + hip_.graph_captures + hip_.eager_steps;
		const double replay_pct = (total_steps > 0u)
						  ? (100.0 * static_cast<double>(hip_.graph_replays) /
						     static_cast<double>(total_steps))
						  : 0.0;
		const double gpu_ms  = ns_to_ms(hip_.gpu_active_ns);
		const double wait_ms = ns_to_ms(hip_.sync_wait_ns);
		const double busy_pct = (total_wall_ms > 0.0) ? (100.0 * gpu_ms / total_wall_ms) : 0.0;
		std::snprintf(buf, sizeof(buf),
			      "  hip: graph_replays=%llu (%.1f%%) captures=%llu eager=%llu "
			      "launches=%llu syncs=%llu gpu_active=%.2f ms (%.1f%% wall) "
			      "sync_wait=%.2f ms h2d=%.2f MB d2h=%.2f MB gpu_timing=%s%s\n",
			      static_cast<unsigned long long>(hip_.graph_replays), replay_pct,
			      static_cast<unsigned long long>(hip_.graph_captures),
			      static_cast<unsigned long long>(hip_.eager_steps),
			      static_cast<unsigned long long>(hip_.kernel_launches),
			      static_cast<unsigned long long>(hip_.sync_calls),
			      gpu_ms, busy_pct, wait_ms,
			      static_cast<double>(hip_.h2d_bytes) / (1024.0 * 1024.0),
			      static_cast<double>(hip_.d2h_bytes) / (1024.0 * 1024.0),
			      hip_.gpu_timing_available ? "yes" : "no",
			      meta_.hip_graph_disabled_for_op_profiling ? " [graphs_disabled_for_op_profiling]" : "");
		out += buf;
	}

	if (dual_gpu_.active) {
		const double mean_us = (dual_gpu_.handoff_count > 0u)
					       ? (ns_to_us(dual_gpu_.handoff_total_ns) /
						  static_cast<double>(dual_gpu_.handoff_count))
					       : 0.0;
		const double p95_us  = percentile_ns(handoff_ns_, 0.95) * 1e-3;
		const double overlap = (dual_gpu_.expert_split_max_ns > 0u)
					       ? (static_cast<double>(dual_gpu_.expert_split_min_ns) /
						  static_cast<double>(dual_gpu_.expert_split_max_ns))
					       : 0.0;
		std::snprintf(buf, sizeof(buf),
			      "  dual_gpu: handoffs=%llu mean=%.1f us p95=%.1f us bytes=%.2f MB "
			      "expert_split(active=%llu skip=%llu overlap=%.2f)\n",
			      static_cast<unsigned long long>(dual_gpu_.handoff_count),
			      mean_us, p95_us,
			      static_cast<double>(dual_gpu_.handoff_bytes) / (1024.0 * 1024.0),
			      static_cast<unsigned long long>(dual_gpu_.expert_split_active_layers),
			      static_cast<unsigned long long>(dual_gpu_.expert_split_skip_layers),
			      overlap);
		out += buf;
	}

	if (dropped_events_ > 0u) {
		std::snprintf(buf, sizeof(buf),
			      "  trace: truncated (recorded=%zu dropped=%llu)\n",
			      events_.size(), static_cast<unsigned long long>(dropped_events_));
		out += buf;
	}

	return out;
}

int PerfProfiler::write_profile_json(const std::string &path, std::string *err) const
{
	JsonValue root = to_json();
	JsonDumpsOptions opts{};
	opts.indent = 2;
	std::string text = json_dumps_python(root, opts);
	text.push_back('\n');
	return write_text_file(path, text, err);
}

int PerfProfiler::write_trace_json(const std::string &path, std::string *err) const
{
	if (path.empty()) {
		if (err)
			*err = "empty trace output path";
		return -EINVAL;
	}

	std::vector<PerfEvent> snapshot;
	{
		std::lock_guard<std::mutex> lk(mu_);
		snapshot = events_;
	}

	std::FILE *fp = std::fopen(path.c_str(), "wb");
	if (!fp) {
		const int e = errno ? errno : EIO;
		if (err)
			*err = "failed to open trace '" + path + "': " + std::strerror(e);
		return -e;
	}

	auto write_str = [&](const char *s) -> bool {
		return std::fputs(s, fp) != EOF;
	};

	bool ok = write_str("{\"displayTimeUnit\":\"ms\",\"traceEvents\":[\n");
	ok = ok && write_str(
		"{\"ph\":\"M\",\"pid\":1,\"tid\":1,\"name\":\"process_name\",\"args\":{\"name\":\"cinder\"}},\n"
		"{\"ph\":\"M\",\"pid\":1,\"tid\":1,\"name\":\"thread_name\",\"args\":{\"name\":\"cpu:scheduler\"}},\n"
		"{\"ph\":\"M\",\"pid\":1,\"tid\":1,\"name\":\"thread_sort_index\",\"args\":{\"sort_index\":1}},\n"
		"{\"ph\":\"M\",\"pid\":1,\"tid\":2,\"name\":\"thread_name\",\"args\":{\"name\":\"cpu:worker\"}},\n"
		"{\"ph\":\"M\",\"pid\":1,\"tid\":2,\"name\":\"thread_sort_index\",\"args\":{\"sort_index\":2}},\n"
		"{\"ph\":\"M\",\"pid\":1,\"tid\":3,\"name\":\"thread_name\",\"args\":{\"name\":\"gpu:metal\"}},\n"
		"{\"ph\":\"M\",\"pid\":1,\"tid\":3,\"name\":\"thread_sort_index\",\"args\":{\"sort_index\":3}},\n"
		"{\"ph\":\"M\",\"pid\":1,\"tid\":4,\"name\":\"thread_name\",\"args\":{\"name\":\"gpu:r9700 (event-timed)\"}},\n"
		"{\"ph\":\"M\",\"pid\":1,\"tid\":4,\"name\":\"thread_sort_index\",\"args\":{\"sort_index\":4}},\n"
		"{\"ph\":\"M\",\"pid\":1,\"tid\":5,\"name\":\"thread_name\",\"args\":{\"name\":\"fabric:ring\"}},\n"
		"{\"ph\":\"M\",\"pid\":1,\"tid\":5,\"name\":\"thread_sort_index\",\"args\":{\"sort_index\":5}}");

	std::string esc_name;
	std::string esc_cat;

	for (const PerfEvent &ev : snapshot) {
		if (!ok)
			break;
		esc_name.clear();
		esc_cat.clear();
		json_append_escaped(esc_name, ev.name ? ev.name : "unnamed");
		json_append_escaped(esc_cat, ev.cat ? ev.cat : "sched");

		const unsigned tid = static_cast<unsigned>(ev.lane);
		const double ts_us = ns_to_us(ev.ts_ns);

		if (ev.kind == PerfEventKind::Counter) {
			ok = (std::fprintf(fp,
					   ",\n{\"ph\":\"C\",\"pid\":1,\"tid\":%u,\"ts\":%.3f,"
					   "\"name\":%s,\"args\":{\"value\":%llu}}",
					   tid, ts_us, esc_name.c_str(),
					   static_cast<unsigned long long>(ev.bytes)) > 0);
		} else {
			const double dur_us = ns_to_us(ev.dur_ns);
			ok = (std::fprintf(fp,
					   ",\n{\"ph\":\"X\",\"pid\":1,\"tid\":%u,\"ts\":%.3f,\"dur\":%.3f,"
					   "\"cat\":%s,\"name\":%s,\"args\":{\"tokens\":%u,\"batch\":%u,"
					   "\"aux0\":%u,\"aux1\":%u,\"bytes\":%llu}}",
					   tid, ts_us, dur_us, esc_cat.c_str(), esc_name.c_str(),
					   ev.n_tokens, ev.batch_size, ev.aux0, ev.aux1,
					   static_cast<unsigned long long>(ev.bytes)) > 0);
		}
	}
	ok = ok && write_str("\n]}\n");
	const int close_rc = std::fclose(fp);
	if (!ok || close_rc != 0) {
		const int e = errno ? errno : EIO;
		if (err)
			*err = "failed writing trace '" + path + "': " + std::strerror(e);
		return -e;
	}
	return 0;
}

} /* namespace cinder */
