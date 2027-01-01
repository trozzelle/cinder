/*
 * Cinder server: /health, /v1/models, /v1/status, and /metrics formatters.
 */
#include "server/internal/server_impl.h"
#include "base/log.h"
#include "fit/model_fit.h"
#include "runtime/cache/prefix_cache.h"
#include <ctime>
#include <sstream>

namespace cinder
{
using namespace server_internal;

bool CinderServer::reasoning_enabled_for_model() const
{
	if (opts_.reasoning_format == ReasoningFormat::None)
		return false;
	if (opts_.reasoning_format == ReasoningFormat::DeepSeek)
		return true;
	ArchKind a = engine_.config().arch;
	return a == ArchKind::Qwen3 || a == ArchKind::Qwen35 || a == ArchKind::Qwen35Moe ||
	       a == ArchKind::Qwen4Exp;
}

std::string CinderServer::format_health_json(int &http_code) const
{
	Phase p = phase_.load(std::memory_order_acquire);
	JsonValue root = JsonValue::make_object();
	root["model"] = model_alias_;
	root["mode"] = exec_mode_name(resolved_mode_.load(std::memory_order_acquire));
	if (p == Phase::Ready) {
		http_code = 200;
		root["status"] = "ok";
		root["zero_copy"] = zero_copy_.load(std::memory_order_acquire);
	} else if (p == Phase::Dormant) {
		/* Memory released, but the next request reloads the model: the server is still serving. */
		http_code = 200;
		root["status"] = "dormant";
	} else if (p == Phase::Loading) {
		http_code = 503;
		root["status"] = "loading";
	} else if (p == Phase::Unloading) {
		http_code = 503;
		root["status"] = "unloading";
	} else if (p == Phase::Degraded) {
		http_code = 503;
		root["status"] = phase_name(p);
		std::lock_guard<std::mutex> lk(phase_mu_);
		root["error"] = degraded_error_;
	} else if (p == Phase::Failed) {
		http_code = 500;
		root["status"] = "error";
		std::lock_guard<std::mutex> lk(phase_mu_);
		root["error"] = init_error_;
	} else {
		http_code = 503;
		root["status"] = "stopping";
	}
	return json_stringify(root);
}

/* True while a request for the model can be served: resident, or released and reloading on demand. */
bool CinderServer::model_listed() const
{
	const Phase p = phase_.load(std::memory_order_acquire);
	return p == Phase::Ready || p == Phase::Dormant || p == Phase::Unloading ||
	       (p == Phase::Loading && reloading_.load(std::memory_order_acquire));
}

namespace server_internal
{
/* vision / vision_arch / vision_device / vision_memory_mb; engine == nullptr (not resident): no vision. */
void add_vision_fields(JsonValue &obj, const DualGpuEngine *engine)
{
	const bool vision = engine && engine->has_vision();
	const bool audio_vlm = engine && engine->has_audio_vlm();
	obj["vision"] = vision;
	obj["video"] = vision;
	obj["audio_vlm"] = audio_vlm;
	if (audio_vlm)
		obj["audio"] = true;
	obj["vision_arch"] =
		std::string(vision ? vision_arch_name(engine->vision_config().arch) : "none");
	obj["vision_device"] = vision ? engine->vision_device_name() : std::string();
	obj["vision_memory_mb"] =
		vision ? static_cast<double>(engine->vision_memory_bytes()) / (1024.0 * 1024.0)
		       : 0.0;
	obj["audio_vlm_arch"] = std::string(
		audio_vlm ? audio_vlm_arch_name(engine->audio_vlm_config().arch) : "none");
	obj["audio_vlm_device"] = audio_vlm ? engine->audio_vlm_device_name() : std::string();
	obj["audio_vlm_memory_mb"] =
		audio_vlm
			? static_cast<double>(engine->audio_vlm_memory_bytes()) / (1024.0 * 1024.0)
			: 0.0;
}
} /* namespace server_internal */

std::string CinderServer::format_models_json() const
{
	JsonValue root = JsonValue::make_object();
	root["object"] = "list";
	JsonValue data = JsonValue::make_array();
	if (model_listed()) {
		JsonValue m = JsonValue::make_object();
		m["id"] = model_alias_;
		m["object"] = "model";
		m["created"] = static_cast<int64_t>(std::time(nullptr));
		m["owned_by"] = "cinder";
		{
			std::lock_guard<std::mutex> lk(meta_mu_);
			if (model_meta_.valid) {
				m["context_length"] =
					static_cast<int64_t>(model_meta_.context_length);
				m["max_model_len"] =
					static_cast<int64_t>(model_meta_.max_model_len);
				m["architecture"] = model_meta_.architecture;
				m["reasoning"] = model_meta_.reasoning;
				m["task"] = model_meta_.task;
				if (!model_meta_.voices.empty()) {
					JsonValue varr = JsonValue::make_array();
					for (const std::string &v : model_meta_.voices)
						varr.push_back(v);
					m["voices"] = std::move(varr);
				}
			}
		}
		data.push_back(std::move(m));
	}
	root["data"] = std::move(data);
	return json_stringify(root);
}

std::pair<GpuChoice, GpuChoice> resolve_status_placement_gpus(const EngineOptions &eo)
{
	switch (eo.mode) {
	case ExecMode::SingleCpu:
		return {GpuChoice::Cpu, GpuChoice::Cpu};
	case ExecMode::SingleMetal:
		return {GpuChoice::Metal, GpuChoice::Metal};
	case ExecMode::SingleHip:
		return {GpuChoice::Hip, GpuChoice::Hip};
	case ExecMode::SingleCuda:
		return {GpuChoice::Cuda, GpuChoice::Cuda};
	case ExecMode::LayerSplit:
	case ExecMode::ExpertSplit:
		return {eo.first_gpu, eo.second_gpu};
	case ExecMode::PrefillDecode:
	case ExecMode::PrefillAccel:
		return {eo.prefill_gpu, eo.decode_gpu};
	case ExecMode::Speculative:
		return {eo.target_gpu, eo.draft_gpu};
	}
	return {eo.first_gpu, eo.second_gpu};
}

std::string CinderServer::format_status_json(bool engine_resident) const
{
	const Phase p = phase_.load(std::memory_order_acquire);
	/* A dormant model stays registered: its next request reloads it. */
	const char *reg = (p == Phase::Ready || p == Phase::Dormant || p == Phase::Unloading)
	                          ? "ready"
	                  : (p == Phase::Loading)  ? "loading"
	                  : (p == Phase::Stopping) ? "stopping"
	                                           : "failed";
	uint64_t active = active_requests_.load(std::memory_order_acquire);
	size_t queued = 0u;
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		queued = queue_.size_locked() + embed_queue_.size_locked() +
		         rerank_queue_.size_locked() + audio_queue_.size_locked() +
		         tts_queue_.size_locked() + exclusive_queue_.size_locked() +
		         (exclusive_lease_task_ ? 1u : 0u);
	}

	const bool is_audio = audio_capable_.load(std::memory_order_acquire);
	const bool is_tts = tts_capable_.load(std::memory_order_acquire);
	const bool is_dedicated = is_audio || is_tts;
	PrefixCacheStats pcs{};
	BatchRuntimeStatus bs{};
	KvPoolRuntimeStats kvs{};
	KvSwapStats sws{};
	MoeCacheStats mcs{};
	LayerSplitPipeStats lsp{};
	mcs.cold_tier = opts_.engine.moe_cold_tier;
	bs.max_slots = is_dedicated ? 1u : opts_.engine.max_batch_size;
	kvs.pool.kv_type_k = opts_.engine.kv_type_k;
	kvs.pool.kv_type_v = opts_.engine.kv_type_v;
	if (engine_resident && !is_dedicated) {
		pcs = engine_.prefix_cache_stats();
		bs = engine_.batch_status();
		kvs = engine_.kv_pool_stats();
		sws = engine_.kv_swap_stats();
		mcs = engine_.moe_cache_stats();
		lsp = engine_.layer_split_pipe_stats();
		if (bs.max_slots <= 1u) {
			/* The in-flight count is fresher than the engine gauge. spec_mode_active stays the engine's own flag:
			 * an embedding, or a request with penalties / logprobs, never decodes speculatively. */
			bs.active_slots = static_cast<uint32_t>(active);
		} else {
			queued += bs.pending_slots;
		}
	}
	const char *ph = (p != Phase::Ready)                      ? phase_name(p)
	                 : (active > 0u || bs.pending_slots > 0u) ? "active"
	                                                          : "idle";

	const GpuWatchdogStatus wd = gpu_watchdog_.status();
	JsonValue st = JsonValue::make_object();
	st["phase"] = ph;
	st["active_requests"] = static_cast<int64_t>(active);
	st["queued_requests"] = static_cast<int64_t>(queued);
	st["keep_awake_active"] = keep_awake_ && keep_awake_->is_active();
	st["watchdog_enabled"] = wd.enabled;
	st["watchdog_timeout_sec"] = static_cast<int64_t>(wd.timeout_sec);
	st["watchdog_tripped"] = wd.tripped;
	st["watchdog_trips_total"] = static_cast<int64_t>(wd.trips_total);
	st["watchdog_stall_ms"] = static_cast<int64_t>(wd.stall_ms);
	st["watchdog_op"] = wd.last_op;

	JsonValue pc = JsonValue::make_object();
	pc["entries"] = static_cast<int64_t>(pcs.entries);
	pc["bytes"] = static_cast<int64_t>(pcs.bytes);
	pc["hits"] = static_cast<int64_t>(pcs.hits);
	pc["misses"] = static_cast<int64_t>(pcs.misses);
	pc["saved_tokens"] = static_cast<int64_t>(pcs.saved_tokens);
	pc["disk_enabled"] = pcs.disk_enabled;
	pc["disk_entries"] = static_cast<int64_t>(pcs.disk_entries);
	pc["disk_bytes"] = static_cast<int64_t>(pcs.disk_bytes);
	pc["disk_hits"] = static_cast<int64_t>(pcs.disk_hits);
	pc["disk_writes"] = static_cast<int64_t>(pcs.disk_writes);
	pc["disk_bytes_written"] = static_cast<int64_t>(pcs.disk_bytes_written);
	pc["disk_evictions"] = static_cast<int64_t>(pcs.disk_evictions);
	pc["disk_write_budget_skips"] = static_cast<int64_t>(pcs.disk_write_budget_skips);
	pc["disk_corrupt_purges"] = static_cast<int64_t>(pcs.disk_corrupt_purges);
	JsonValue bo = JsonValue::make_object();
	bo["batch_size"] = static_cast<int64_t>(bs.active_slots);
	bo["max_batch_size"] = static_cast<int64_t>(bs.max_slots);
	bo["decoding_slots"] = static_cast<int64_t>(bs.decoding_slots);
	bo["prefilling_slots"] = static_cast<int64_t>(bs.prefilling_slots);
	bo["spec_mode_active"] = bs.spec_mode_active;

	JsonValue kv = JsonValue::make_object();
	kv["block_size"] = static_cast<int64_t>(kvs.pool.block_size);
	kv["total_blocks"] = static_cast<int64_t>(kvs.pool.total_blocks);
	kv["initial_blocks"] = static_cast<int64_t>(kvs.pool.initial_blocks);
	kv["max_blocks"] = static_cast<int64_t>(kvs.pool.max_blocks);
	kv["grow_count"] = static_cast<int64_t>(kvs.pool.grow_count);
	kv["used_blocks"] = static_cast<int64_t>(kvs.pool.used_blocks);
	kv["warm_blocks"] = static_cast<int64_t>(kvs.pool.warm_blocks);
	kv["free_blocks"] = static_cast<int64_t>(kvs.pool.free_blocks);
	kv["shared_block_hits"] = static_cast<int64_t>(kvs.pool.shared_block_hits);
	kv["block_evictions"] = static_cast<int64_t>(kvs.pool.block_evictions);
	kv["preemptions"] = static_cast<int64_t>(kvs.preemptions);
	kv["kv_type_k"] = kv_cache_type_name(kvs.pool.kv_type_k);
	kv["kv_type_v"] = kv_cache_type_name(kvs.pool.kv_type_v);
	kv["state_format"] = recurrent_state_format_name(opts_.engine.state_format);
	kv["cached_state_format"] =
		recurrent_state_format_name(opts_.engine.resolved_cached_state_format());

	JsonValue sw = JsonValue::make_object();
	sw["disk_enabled"] = sws.disk_enabled;
	sw["ram_entries"] = static_cast<int64_t>(sws.ram_entries);
	sw["ram_bytes"] = static_cast<int64_t>(sws.ram_bytes);
	sw["disk_entries"] = static_cast<int64_t>(sws.disk_entries);
	sw["disk_bytes"] = static_cast<int64_t>(sws.disk_bytes);
	sw["disk_spills"] = static_cast<int64_t>(sws.disk_spills);
	sw["disk_restores"] = static_cast<int64_t>(sws.disk_restores);
	sw["disk_bytes_written"] = static_cast<int64_t>(sws.disk_bytes_written);
	sw["disk_bytes_read"] = static_cast<int64_t>(sws.disk_bytes_read);
	sw["prefetch_hits"] = static_cast<int64_t>(sws.prefetch_hits);
	sw["wear_budget_skips"] = static_cast<int64_t>(sws.wear_budget_skips);
	sw["disk_full_skips"] = static_cast<int64_t>(sws.disk_full_skips);
	sw["errors"] = static_cast<int64_t>(sws.errors);

	JsonValue cobj = JsonValue::make_object();
	cobj["registration"] = reg;
	cobj["mode"] = exec_mode_name(resolved_mode_.load(std::memory_order_acquire));
	{
		std::lock_guard<std::mutex> lk(phase_mu_);
		if (!resolved_fit_reason_.empty())
			cobj["fit_reason"] = resolved_fit_reason_;
		if (!resolved_chat_template_source_.empty())
			cobj["chat_template_source"] = resolved_chat_template_source_;
		if (!resolved_tool_call_parser_.empty())
			cobj["tool_call_parser"] = resolved_tool_call_parser_;
	}
	cobj["zero_copy"] = engine_resident && zero_copy_.load(std::memory_order_acquire);
	cobj["audio"] = is_audio;
	cobj["tts"] = is_tts;
	add_vision_fields(cobj, (engine_resident && !is_dedicated) ? &engine_ : nullptr);
	cobj["status"] = std::move(st);
	cobj["prefix_cache"] = std::move(pc);
	cobj["batch"] = std::move(bo);
	cobj["kv_pool"] = std::move(kv);
	cobj["kv_swap"] = std::move(sw);

	JsonValue mc = JsonValue::make_object();
	mc["enabled"] = mcs.enabled;
	mc["cold_tier"] = moe_cold_tier_name(mcs.cold_tier);
	mc["slots_per_layer"] = static_cast<int64_t>(mcs.slots_per_layer);
	mc["total_experts"] = static_cast<int64_t>(mcs.total_local_experts);
	mc["n_cached_layers"] = static_cast<int64_t>(mcs.n_cached_layers);
	mc["cache_vram_bytes"] = static_cast<int64_t>(mcs.cache_vram_bytes);
	mc["hits"] = static_cast<int64_t>(mcs.hits);
	mc["misses"] = static_cast<int64_t>(mcs.misses);
	const uint64_t mc_lookups = mcs.hits + mcs.misses;
	mc["hit_rate"] = mc_lookups > 0u
	                         ? static_cast<double>(mcs.hits) / static_cast<double>(mc_lookups)
	                         : 0.0;
	mc["evictions"] = static_cast<int64_t>(mcs.evictions);
	mc["cpu_cold_evals"] = static_cast<int64_t>(mcs.cpu_cold_evals);
	mc["stream_bytes"] = static_cast<int64_t>(mcs.stream_bytes);
	mc["waves_total"] = static_cast<int64_t>(mcs.waves_total);
	cobj["moe_cache"] = std::move(mc);

	if (resolved_mode_.load(std::memory_order_acquire) == ExecMode::LayerSplit) {
		JsonValue lp = JsonValue::make_object();
		lp["enabled"] = lsp.enabled;
		lp["microbatch_steps"] = static_cast<int64_t>(lsp.microbatch_steps);
		lp["solo_attempts"] = static_cast<int64_t>(lsp.solo_attempts);
		lp["solo_hits"] = static_cast<int64_t>(lsp.solo_hits);
		lp["solo_misses"] = static_cast<int64_t>(lsp.solo_misses);
		lp["solo_rollbacks"] = static_cast<int64_t>(lsp.solo_rollbacks);
		cobj["layer_split_pipeline"] = std::move(lp);
	}

	if (engine_resident && !is_dedicated) {
		const auto [first_gpu, second_gpu] =
			resolve_status_placement_gpus(engine_.options());
		JsonValue pl = JsonValue::make_object();
		pl["split_layer"] = static_cast<int64_t>(engine_.resolved_split_layer());
		pl["n_layers"] = static_cast<int64_t>(engine_.config().n_layers);
		pl["first_gpu"] = fit_gpu_choice_name(first_gpu);
		pl["second_gpu"] = fit_gpu_choice_name(second_gpu);
		cobj["placement"] = std::move(pl);
	}

	JsonValue item = JsonValue::make_object();
	item["id"] = model_alias_;
	item["cinder"] = std::move(cobj);

	JsonValue data = JsonValue::make_array();
	data.push_back(std::move(item));

	JsonValue root = JsonValue::make_object();
	root["object"] = "list";
	root["data"] = std::move(data);
	root["logging"] = make_logging_config_json(log::runtime_state());

	HostUmaStats uma;
	if (probe_host_uma_stats(uma)) {
		JsonValue hw = JsonValue::make_object();
		hw["uma_total_bytes"] = static_cast<int64_t>(uma.total_bytes);
		hw["uma_used_bytes"] = static_cast<int64_t>(uma.used_bytes);
		hw["uma_wired_bytes"] = static_cast<int64_t>(uma.wired_bytes);
		hw["uma_active_bytes"] = static_cast<int64_t>(uma.active_bytes);
		hw["uma_free_bytes"] = static_cast<int64_t>(uma.free_bytes);
		hw["metal_wired_limit_bytes"] = static_cast<int64_t>(uma.metal_wired_limit_bytes);
		root["hardware"] = std::move(hw);
	}

	return json_stringify(root);
}

std::string CinderServer::format_metrics(bool engine_resident) const
{
	uint64_t active = active_requests_.load(std::memory_order_acquire);
	size_t queued = 0u;
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		queued = queue_.size_locked() + embed_queue_.size_locked() +
		         rerank_queue_.size_locked() + audio_queue_.size_locked() +
		         tts_queue_.size_locked() + exclusive_queue_.size_locked() +
		         (exclusive_lease_task_ ? 1u : 0u);
	}
	const bool is_audio = audio_capable_.load(std::memory_order_acquire);
	const bool is_tts = tts_capable_.load(std::memory_order_acquire);
	const bool is_dedicated = is_audio || is_tts;
	PrefixCacheStats pcs{};
	BatchRuntimeStatus bs{};
	KvPoolRuntimeStats kvs{};
	KvSwapStats sws{};
	MoeCacheStats mcs{};
	LayerSplitPipeStats lsp{};
	bs.max_slots = is_dedicated ? 1u : opts_.engine.max_batch_size;
	if (engine_resident && !is_dedicated) {
		pcs = engine_.prefix_cache_stats();
		bs = engine_.batch_status();
		kvs = engine_.kv_pool_stats();
		sws = engine_.kv_swap_stats();
		mcs = engine_.moe_cache_stats();
		lsp = engine_.layer_split_pipe_stats();
		if (bs.max_slots <= 1u) {
			/* The in-flight count is fresher than the engine gauge. spec_mode_active stays the engine's own flag:
			 * an embedding, or a request with penalties / logprobs, never decodes speculatively. */
			bs.active_slots = static_cast<uint32_t>(active);
		} else {
			queued += bs.pending_slots;
		}
	}

	double dur_s =
		static_cast<double>(request_duration_us_total_.load(std::memory_order_relaxed)) *
		1e-6;
	std::ostringstream ss;
	ss << "# TYPE cinder_serve_requests_total counter\n"
	   << "cinder_serve_requests_total " << requests_total_.load(std::memory_order_relaxed)
	   << "\n"
	   << "# TYPE cinder_serve_active_requests gauge\n"
	   << "cinder_serve_active_requests " << active << "\n"
	   << "# TYPE cinder_serve_queued_requests gauge\n"
	   << "cinder_serve_queued_requests " << queued << "\n"
	   << "# TYPE cinder_serve_keep_awake_active gauge\n"
	   << "cinder_serve_keep_awake_active "
	   << ((keep_awake_ && keep_awake_->is_active()) ? 1 : 0) << "\n"
	   << "# TYPE cinder_serve_batch_size gauge\n"
	   << "cinder_serve_batch_size " << bs.active_slots << "\n"
	   << "# TYPE cinder_serve_max_batch_size gauge\n"
	   << "cinder_serve_max_batch_size " << bs.max_slots << "\n"
	   << "# TYPE cinder_serve_spec_mode_active gauge\n"
	   << "cinder_serve_spec_mode_active " << (bs.spec_mode_active ? 1 : 0) << "\n"
	   << "# TYPE cinder_serve_prompt_tokens_total counter\n"
	   << "cinder_serve_prompt_tokens_total "
	   << prompt_tokens_total_.load(std::memory_order_relaxed) << "\n"
	   << "# TYPE cinder_serve_output_tokens_total counter\n"
	   << "cinder_serve_output_tokens_total "
	   << output_tokens_total_.load(std::memory_order_relaxed) << "\n"
	   << "# TYPE cinder_serve_request_duration_seconds_sum counter\n"
	   << "cinder_serve_request_duration_seconds_sum " << dur_s << "\n"
	   << "# TYPE cinder_serve_prefix_cache_hits_total counter\n"
	   << "cinder_serve_prefix_cache_hits_total " << pcs.hits << "\n"
	   << "# TYPE cinder_serve_prefix_cache_tokens_total counter\n"
	   << "cinder_serve_prefix_cache_tokens_total " << pcs.saved_tokens << "\n"
	   << "# TYPE cinder_serve_prefix_cache_disk_hits_total counter\n"
	   << "cinder_serve_prefix_cache_disk_hits_total " << pcs.disk_hits << "\n"
	   << "# TYPE cinder_serve_prefix_cache_disk_bytes gauge\n"
	   << "cinder_serve_prefix_cache_disk_bytes " << pcs.disk_bytes << "\n"
	   << "# TYPE cinder_serve_prefix_cache_disk_writes_total counter\n"
	   << "cinder_serve_prefix_cache_disk_writes_total " << pcs.disk_writes << "\n"
	   << "# TYPE cinder_serve_prefix_cache_disk_bytes_written_total counter\n"
	   << "cinder_serve_prefix_cache_disk_bytes_written_total " << pcs.disk_bytes_written
	   << "\n"
	   << "# TYPE cinder_serve_spec_drafted_total counter\n"
	   << "cinder_serve_spec_drafted_total "
	   << spec_drafted_total_.load(std::memory_order_relaxed) << "\n"
	   << "# TYPE cinder_serve_spec_accepted_total counter\n"
	   << "cinder_serve_spec_accepted_total "
	   << spec_accepted_total_.load(std::memory_order_relaxed) << "\n"
	   << "# TYPE cinder_serve_kv_blocks_total gauge\n"
	   << "cinder_serve_kv_blocks_total " << kvs.pool.total_blocks << "\n"
	   << "# TYPE cinder_serve_kv_blocks_used gauge\n"
	   << "cinder_serve_kv_blocks_used " << kvs.pool.used_blocks << "\n"
	   << "# TYPE cinder_serve_kv_blocks_warm gauge\n"
	   << "cinder_serve_kv_blocks_warm " << kvs.pool.warm_blocks << "\n"
	   << "# TYPE cinder_serve_kv_shared_hits_total counter\n"
	   << "cinder_serve_kv_shared_hits_total " << kvs.pool.shared_block_hits << "\n"
	   << "# TYPE cinder_serve_kv_blocks_initial gauge\n"
	   << "cinder_serve_kv_blocks_initial " << kvs.pool.initial_blocks << "\n"
	   << "# TYPE cinder_serve_kv_blocks_max gauge\n"
	   << "cinder_serve_kv_blocks_max " << kvs.pool.max_blocks << "\n"
	   << "# TYPE cinder_serve_kv_pool_grows_total counter\n"
	   << "cinder_serve_kv_pool_grows_total " << kvs.pool.grow_count << "\n"
	   << "# TYPE cinder_serve_kv_preemptions_total counter\n"
	   << "cinder_serve_kv_preemptions_total " << kvs.preemptions << "\n"
	   << "# TYPE cinder_serve_kv_swap_ram_bytes gauge\n"
	   << "cinder_serve_kv_swap_ram_bytes " << sws.ram_bytes << "\n"
	   << "# TYPE cinder_serve_kv_swap_disk_bytes gauge\n"
	   << "cinder_serve_kv_swap_disk_bytes " << sws.disk_bytes << "\n"
	   << "# TYPE cinder_serve_kv_swap_spills_total counter\n"
	   << "cinder_serve_kv_swap_spills_total " << sws.disk_spills << "\n"
	   << "# TYPE cinder_serve_kv_swap_restores_total counter\n"
	   << "cinder_serve_kv_swap_restores_total " << sws.disk_restores << "\n"
	   << "# TYPE cinder_serve_kv_swap_prefetch_hits_total counter\n"
	   << "cinder_serve_kv_swap_prefetch_hits_total " << sws.prefetch_hits << "\n"
	   << "# TYPE cinder_serve_kv_swap_errors_total counter\n"
	   << "cinder_serve_kv_swap_errors_total " << sws.errors << "\n"
	   << "# TYPE cinder_serve_moe_cache_slots gauge\n"
	   << "cinder_serve_moe_cache_slots " << mcs.slots_per_layer << "\n"
	   << "# TYPE cinder_serve_moe_cache_vram_bytes gauge\n"
	   << "cinder_serve_moe_cache_vram_bytes " << mcs.cache_vram_bytes << "\n"
	   << "# TYPE cinder_serve_moe_cache_hits_total counter\n"
	   << "cinder_serve_moe_cache_hits_total " << mcs.hits << "\n"
	   << "# TYPE cinder_serve_moe_cache_misses_total counter\n"
	   << "cinder_serve_moe_cache_misses_total " << mcs.misses << "\n"
	   << "# TYPE cinder_serve_moe_cache_evictions_total counter\n"
	   << "cinder_serve_moe_cache_evictions_total " << mcs.evictions << "\n"
	   << "# TYPE cinder_serve_moe_cache_cpu_cold_evals_total counter\n"
	   << "cinder_serve_moe_cache_cpu_cold_evals_total " << mcs.cpu_cold_evals << "\n"
	   << "# TYPE cinder_serve_moe_cache_stream_bytes_total counter\n"
	   << "cinder_serve_moe_cache_stream_bytes_total " << mcs.stream_bytes << "\n"
	   << "# TYPE cinder_serve_moe_cache_waves_total counter\n"
	   << "cinder_serve_moe_cache_waves_total " << mcs.waves_total << "\n"
	   << "# TYPE cinder_serve_layer_split_pipe_microbatch_steps_total counter\n"
	   << "cinder_serve_layer_split_pipe_microbatch_steps_total " << lsp.microbatch_steps
	   << "\n"
	   << "# TYPE cinder_serve_layer_split_pipe_solo_attempts_total counter\n"
	   << "cinder_serve_layer_split_pipe_solo_attempts_total " << lsp.solo_attempts << "\n"
	   << "# TYPE cinder_serve_layer_split_pipe_solo_hits_total counter\n"
	   << "cinder_serve_layer_split_pipe_solo_hits_total " << lsp.solo_hits << "\n"
	   << "# TYPE cinder_serve_layer_split_pipe_solo_misses_total counter\n"
	   << "cinder_serve_layer_split_pipe_solo_misses_total " << lsp.solo_misses << "\n"
	   << "# TYPE cinder_serve_layer_split_pipe_solo_rollbacks_total counter\n"
	   << "cinder_serve_layer_split_pipe_solo_rollbacks_total " << lsp.solo_rollbacks << "\n"
	   << "# TYPE cinder_serve_constrained_requests_total counter\n"
	   << "cinder_serve_constrained_requests_total "
	   << constrained_requests_total_.load(std::memory_order_relaxed) << "\n"
	   << "# TYPE cinder_serve_tool_calls_total counter\n"
	   << "cinder_serve_tool_calls_total " << tool_calls_total_.load(std::memory_order_relaxed)
	   << "\n"
	   << "# TYPE cinder_serve_embedding_requests_total counter\n"
	   << "cinder_serve_embedding_requests_total "
	   << embedding_requests_total_.load(std::memory_order_relaxed) << "\n"
	   << "# TYPE cinder_serve_rerank_requests_total counter\n"
	   << "cinder_serve_rerank_requests_total "
	   << rerank_requests_total_.load(std::memory_order_relaxed) << "\n"
	   << "# TYPE cinder_serve_audio_requests_total counter\n"
	   << "cinder_serve_audio_requests_total "
	   << audio_requests_total_.load(std::memory_order_relaxed) << "\n"
	   << "# TYPE cinder_serve_tts_requests_total counter\n"
	   << "cinder_serve_tts_requests_total "
	   << tts_requests_total_.load(std::memory_order_relaxed) << "\n";
	const GpuWatchdogStatus wd = gpu_watchdog_.status();
	ss << "# TYPE cinder_serve_watchdog_trips_total counter\n"
	   << "cinder_serve_watchdog_trips_total " << wd.trips_total << "\n"
	   << "# TYPE cinder_serve_watchdog_tripped gauge\n"
	   << "cinder_serve_watchdog_tripped " << (wd.tripped ? 1 : 0) << "\n";
	return ss.str();
}

} /* namespace cinder */
