/*
 * Cinder server: engine lease, idle-release/dormancy, and model/scope initialization.
 */
#include "server/internal/server_impl.h"
#include "base/keep_awake.h"
#include "base/log.h"
#include "fit/model_fit.h"
#include "runtime/session/model_session_bootstrap.h"
#include "server/routes/server_ollama.h"
#include "server/routes/server_openai.h"
#include "text/tool_call.h"
#include <algorithm>
#include <cerrno>

namespace cinder
{
using namespace server_internal;

/*
 * Takes a lease on a resident engine: until it drops, the idle release leaves the engine loaded. With wake set (an
 * inference request) an engine that is dormant, unloading or reloading is waited for, and a dormant one is woken, so
 * the caller returns once the engine is Ready; the request also counts as activity for the idle clock. Without wake
 * (a status poll) the lease fails unless the engine is resident, and does not count as activity. Fails as well when
 * the engine will not become ready: the first load, a failed load, or a stopping server.
 */
bool CinderServer::acquire_engine_lease(EngineLease &lease, bool wake)
{
	/* Hold keep-awake across dormant model reloads and request-thread preprocessing (media decode,
	 * tokenization) before jobs enter the worker queue, while never acquiring on non-waking status
	 * probes or already-failed/stopping servers. */
	ActiveKeepAwake::Lease ka;
	bool ka_taken = false;
	if (wake && !stop_requested_.load(std::memory_order_acquire)) {
		const Phase p0 = phase_.load(std::memory_order_acquire);
		if (p0 == Phase::Ready || p0 == Phase::Dormant || p0 == Phase::Unloading ||
		    (p0 == Phase::Loading && reloading_.load(std::memory_order_acquire))) {
			ka = keep_awake_lease();
			ka_taken = true;
		}
	}

	bool acquired = false;
	{
		std::unique_lock<std::mutex> lk(queue_mu_);
		struct WaiterGuard {
			uint32_t &waiters;
			uint32_t &leases;
			std::condition_variable &qcv;
			bool counted = false;
			~WaiterGuard()
			{
				if (counted && --waiters == 0u && leases == 0u)
					qcv.notify_one();
			}
		} wg{lease_waiters_, engine_leases_, queue_cv_};
		for (;;) {
			if (stop_requested_.load(std::memory_order_acquire))
				break;
			const Phase p = phase_.load(std::memory_order_acquire);
			if (p == Phase::Degraded)
				break; /* sticky: the engine is not coming back */
			if (p == Phase::Ready) {
				++engine_leases_;
				lease.srv_ = this;
				lease.is_request_ = wake;
				if (wake)
					touch_activity();
				acquired = true;
				break;
			}
			const bool coming_back =
				p == Phase::Dormant || p == Phase::Unloading ||
				(p == Phase::Loading && reloading_.load(std::memory_order_acquire));
			if (!wake || !coming_back)
				break;
			if (!wg.counted) {
				++lease_waiters_;
				wg.counted = true;
			}
			if (p == Phase::Dormant && !wake_requested_) {
				wake_requested_ = true;
				queue_cv_.notify_one();
			}
			const uint64_t seen = phase_epoch_;
			life_cv_.wait(lk, [&]() { return phase_epoch_ != seen; });
		}
	}
	if (!acquired)
		return false;
	if (wake) {
		lease.keep_awake_ = ka_taken ? std::move(ka) : keep_awake_lease();
	}
	return true;
}

void CinderServer::drop_engine_lease(bool is_request)
{
	if (is_request)
		touch_activity();
	std::lock_guard<std::mutex> lk(queue_mu_);
	if (--engine_leases_ == 0u) {
		life_cv_.notify_all(); /* a pending release waits for the last lease to drop */
		if (idle_override_mode_ == IdleOverrideMode::UnloadWhenIdle)
			queue_cv_.notify_one();
	}
}

/*
 * POST /v1/memory/release. Returns 0 once the engine is released (or already was), 409 while requests are active or
 * the model is loading, and 503 when the server cannot release (failed or stopping), with the reason in msg.
 */
int CinderServer::request_memory_release(std::string &msg)
{
	constexpr auto kDrainGrace = std::chrono::seconds(2);
	std::unique_lock<std::mutex> lk(queue_mu_);
	const auto drain_deadline = std::chrono::steady_clock::now() + kDrainGrace;
	for (;;) {
		if (stop_requested_.load(std::memory_order_acquire)) {
			msg = "server shutting down";
			return 503;
		}
		const Phase p = phase_.load(std::memory_order_acquire);
		if (p == Phase::Dormant)
			return 0;
		if (p == Phase::Failed) {
			msg = "server not ready";
			return 503;
		}
		if (p == Phase::Degraded) {
			std::lock_guard<std::mutex> plk(phase_mu_);
			msg = "server degraded: " + degraded_error_;
			return 503;
		}
		if (p == Phase::Loading) {
			msg = "cannot release memory while the model is loading";
			return 409;
		}
		if (p ==
		    Phase::Unloading) { /* a release is already under way: wait for it to land */
			const uint64_t seen = phase_epoch_;
			life_cv_.wait(lk, [&]() { return phase_epoch_ != seen; });
			continue;
		}
		/* Ready. A request that holds a lease but has queued nothing and generates nothing is finishing its
		 * response (or was just admitted): it drops the lease in moments, so give it a grace period. A multi-step
		 * Scope job holds no lease between its engine steps, yet releasing would cancel it: it counts as work. */
		const bool working = !queue_.empty_locked() || !embed_queue_.empty_locked() ||
		                     !rerank_queue_.empty_locked() ||
		                     !audio_queue_.empty_locked() || !tts_queue_.empty_locked() ||
		                     !exclusive_queue_.empty_locked() ||
		                     exclusive_lease_task_ != nullptr || exclusive_lease_active_ ||
		                     (engine_leases_ > 0u &&
		                      active_requests_.load(std::memory_order_relaxed) > 0u) ||
		                     (scope_server_ && scope_server_->has_active_job());
		if (working) {
			msg = "cannot release memory while requests are active";
			return 409;
		}
		if (engine_leases_ == 0u)
			break;
		if (life_cv_.wait_until(lk, drain_deadline) == std::cv_status::timeout) {
			msg = "cannot release memory while requests are active";
			return 409;
		}
	}
	const uint64_t declined = release_declined_;
	const uint64_t unloads = unloads_completed_;
	release_requested_ = true;
	queue_cv_.notify_one();
	/* The worker unloads at once, or declines because work arrived in the meantime. */
	life_cv_.wait(lk, [&]() {
		return stop_requested_.load(std::memory_order_acquire) ||
		       unloads_completed_ != unloads || release_declined_ != declined;
	});
	if (stop_requested_.load(std::memory_order_acquire)) {
		msg = "server shutting down";
		return 503;
	}
	if (unloads_completed_ != unloads)
		return 0;
	msg = "cannot release memory while requests are active";
	return 409;
}

/*
 * queue_mu_ held, worker thread. Decides whether to release the engine now: when POST /v1/memory/release asked, or
 * once the engine has been idle for idle_release_sec. Only a quiet server qualifies: nothing in flight or queued, no
 * exclusive scope lease, no running Scope job and no request thread holding an engine lease. On yes the phase is
 * already Unloading, so no request can be admitted or enqueued from here on.
 */
bool CinderServer::begin_engine_release_locked(bool engine_idle)
{
	if (phase_.load(std::memory_order_acquire) == Phase::Degraded) {
		/* Never unload an engine whose GPU context may be wedged. Also drop any pending
		 * keep_alive: 0 unload request so worker_loop does not busy-spin on unload_due(). */
		if (idle_override_mode_ == IdleOverrideMode::UnloadWhenIdle)
			idle_override_mode_ = IdleOverrideMode::Default;
		if (release_requested_) {
			release_requested_ = false;
			++release_declined_;
			life_cv_.notify_all();
		}
		return false;
	}
	const bool quiet = engine_idle && queue_.empty_locked() && embed_queue_.empty_locked() &&
	                   rerank_queue_.empty_locked() && audio_queue_.empty_locked() &&
	                   tts_queue_.empty_locked() && exclusive_queue_.empty_locked() &&
	                   !exclusive_lease_task_ && !exclusive_lease_active_ &&
	                   engine_leases_ == 0u && lease_waiters_ == 0u &&
	                   !(scope_server_ && scope_server_->has_active_job());
	bool release = false;
	if (release_requested_) {
		release_requested_ = false;
		if (quiet) {
			release = true;
		} else {
			++release_declined_;
			life_cv_.notify_all();
		}
	} else if (quiet) {
		const int64_t idle_ns =
			steady_now_ns() - last_activity_ns_.load(std::memory_order_relaxed);
		switch (idle_override_mode_) {
		case IdleOverrideMode::UnloadWhenIdle:
			release = true;
			idle_override_mode_ = IdleOverrideMode::Default;
			break;
		case IdleOverrideMode::Indefinite:
			break;
		case IdleOverrideMode::DurationSec:
			release =
				idle_ns >= static_cast<int64_t>(idle_override_sec_) * 1000000000ll;
			break;
		case IdleOverrideMode::Default:
			if (opts_.idle_release_sec > 0u)
				release = idle_ns >= static_cast<int64_t>(opts_.idle_release_sec) *
				                             1000000000ll;
			break;
		}
	}
	if (release)
		set_phase_locked(Phase::Unloading);
	return release;
}

/* Ollama keep_alive: overrides the idle-release policy until the next request that carries one. */
void CinderServer::apply_keep_alive(const OllamaKeepAlive &ka)
{
	if (!ka.present)
		return;
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		if (ka.unload_now) {
			idle_override_mode_ = IdleOverrideMode::UnloadWhenIdle;
		} else if (ka.indefinite) {
			idle_override_mode_ = IdleOverrideMode::Indefinite;
		} else {
			idle_override_mode_ = IdleOverrideMode::DurationSec;
			idle_override_sec_ = ka.duration_sec;
		}
	}
	queue_cv_.notify_all();
}

/* Loads the engine and binds Cinder Scope to it. Worker thread only: the first load and every reload after a release. */
int CinderServer::init_engine_and_scope(std::string *err)
{
	/* Probe modality and validate --tts-arch before dispatching STT, TTS, or LLM init. */
	{
		ProbedModelSession probed;
		const int prc = probe_model_session(opts_.engine, probed, err);
		if (prc != 0)
			return prc;

		auto ensure_speech_rt_owner = [&]() -> SessionRuntimeOwner & {
			if (!speech_rt_owner_)
				speech_rt_owner_ = std::make_unique<SessionRuntimeOwner>();
			return *speech_rt_owner_;
		};

		if (probed.modality == SessionModality::Whisper ||
		    probed.modality == SessionModality::Parakeet) {
			BootstrappedSpeechSession session;
			const int src = bootstrap_speech_session(
				opts_.engine, probed, ensure_speech_rt_owner(), session, err);
			if (src != 0)
				return src;

			const ModelConfig &scfg = session.cfg;
			auto ollama_show = std::make_shared<OllamaShowInfo>();
			ollama_show->modelfile =
				"# Modelfile served by cinder\nFROM " + model_alias_ + "\n";
			ollama_show->capabilities.push_back("audio_transcription");
			ModelMetadata meta;
			meta.valid = true;
			meta.task = model_task_name(ModelTask::SpeechToText);
			meta.reasoning = false;

			if (session.modality == SessionModality::Parakeet) {
				ollama_show->details =
					ollama_details(opts_.engine.model_path, "parakeet");
				ollama_show->model_info["general.architecture"] = "parakeet";
				ollama_show->model_info["parakeet.context_length"] =
					static_cast<int64_t>(scfg.parakeet.pos_emb_max_len);
				ollama_show->model_info["parakeet.embedding_length"] =
					static_cast<int64_t>(scfg.parakeet.d_model);
				ollama_show->model_info["parakeet.block_count"] =
					static_cast<int64_t>(scfg.parakeet.n_layers);
				ollama_show->model_info["parakeet.attention.head_count"] =
					static_cast<int64_t>(scfg.parakeet.n_heads);
				meta.context_length = scfg.parakeet.pos_emb_max_len;
				meta.max_model_len = scfg.parakeet.pos_emb_max_len;
				meta.architecture = "parakeet";
			} else {
				ollama_show->details =
					ollama_details(opts_.engine.model_path, "whisper");
				ollama_show->model_info["general.architecture"] = "whisper";
				ollama_show->model_info["whisper.context_length"] =
					static_cast<int64_t>(scfg.whisper.max_target_positions);
				ollama_show->model_info["whisper.embedding_length"] =
					static_cast<int64_t>(scfg.whisper.d_model);
				const uint32_t total_layers =
					scfg.whisper.encoder_layers + scfg.whisper.decoder_layers;
				ollama_show->model_info["whisper.block_count"] =
					static_cast<int64_t>(total_layers);
				ollama_show->model_info["whisper.attention.head_count"] =
					static_cast<int64_t>(scfg.whisper.decoder_attention_heads);
				meta.context_length = scfg.whisper.max_target_positions;
				meta.max_model_len = scfg.whisper.max_target_positions;
				meta.architecture = "whisper";
			}

			stt_engine_ = std::move(session.stt);
			resolved_mode_.store(session.resolved_mode, std::memory_order_release);
			{
				std::lock_guard<std::mutex> lk(phase_mu_);
				resolved_fit_reason_ = std::move(session.fit_reason);
				resolved_chat_template_source_.clear();
				resolved_tool_call_parser_.clear();
				cached_ollama_show_ = std::move(ollama_show);
			}
			{
				std::lock_guard<std::mutex> mlk(meta_mu_);
				model_meta_ = std::move(meta);
			}
			zero_copy_.store(false, std::memory_order_release);
			vision_capable_.store(false, std::memory_order_release);
			audio_vlm_capable_.store(false, std::memory_order_release);
			audio_capable_.store(true, std::memory_order_release);
			tts_capable_.store(false, std::memory_order_release);
			return 0;
		}

		if (probed.modality == SessionModality::OrpheusTts ||
		    probed.modality == SessionModality::KokoroTts ||
		    probed.modality == SessionModality::Qwen3Tts) {
			auto publish_tts_meta = [&](const std::string &arch_str, uint32_t ctx_len,
			                            uint32_t embed_len, uint32_t block_count,
			                            uint32_t head_count, uint32_t kv_head_count,
			                            std::vector<std::string> voices,
			                            std::string fit_reason, bool zero_copy) {
				std::sort(voices.begin(), voices.end());
				auto ollama_show = std::make_shared<OllamaShowInfo>();
				ollama_show->modelfile =
					"# Modelfile served by cinder\nFROM " + model_alias_ + "\n";
				ollama_show->details =
					ollama_details(opts_.engine.model_path, arch_str);
				ollama_show->model_info["general.architecture"] = arch_str;
				ollama_show->model_info[arch_str + ".context_length"] =
					static_cast<int64_t>(ctx_len);
				ollama_show->model_info[arch_str + ".embedding_length"] =
					static_cast<int64_t>(embed_len);
				ollama_show->model_info[arch_str + ".block_count"] =
					static_cast<int64_t>(block_count);
				ollama_show->model_info[arch_str + ".attention.head_count"] =
					static_cast<int64_t>(head_count);
				if (kv_head_count > 0u) {
					ollama_show->model_info[arch_str +
					                        ".attention.head_count_kv"] =
						static_cast<int64_t>(kv_head_count);
				}
				ollama_show->capabilities.push_back("audio_speech");
				ollama_show->capabilities.push_back("tts");
				ollama_show->capabilities.push_back("voices");
				JsonValue varr = JsonValue::make_array();
				for (const std::string &v : voices)
					varr.push_back(v);
				ollama_show->model_info[arch_str + ".voices"] = varr;
				ollama_show->model_info["tts.voices"] = std::move(varr);
				{
					std::lock_guard<std::mutex> lk(phase_mu_);
					resolved_fit_reason_ = std::move(fit_reason);
					resolved_chat_template_source_.clear();
					resolved_tool_call_parser_.clear();
					cached_ollama_show_ = std::move(ollama_show);
				}
				{
					ModelMetadata meta;
					meta.valid = true;
					meta.context_length = ctx_len;
					meta.max_model_len = ctx_len;
					meta.architecture = arch_str;
					meta.task = model_task_name(ModelTask::TextToSpeech);
					meta.reasoning = false;
					meta.voices = std::move(voices);
					std::lock_guard<std::mutex> mlk(meta_mu_);
					model_meta_ = std::move(meta);
				}
				zero_copy_.store(zero_copy, std::memory_order_release);
				vision_capable_.store(false, std::memory_order_release);
				audio_vlm_capable_.store(false, std::memory_order_release);
				audio_capable_.store(false, std::memory_order_release);
				tts_capable_.store(true, std::memory_order_release);
			};

			BootstrappedSpeechSession session;
			if (probed.modality == SessionModality::OrpheusTts) {
				std::string snac_path;
				int src = resolve_orpheus_snac_path(opts_.engine, probed, snac_path,
				                                    err);
				if (src != 0)
					return src;
				int rc = engine_.init(opts_.engine, err);
				if (rc != 0)
					return rc;
				SessionRuntimeHandles snac_rt{};
				src = prepare_orpheus_snac_runtime(opts_.engine, engine_, snac_rt,
				                                   err);
				if (src == 0) {
					src = bootstrap_orpheus_tts_session(opts_.engine, probed,
					                                    snac_path, engine_,
					                                    snac_rt, session, err);
				}
				if (src != 0) {
					engine_.shutdown();
					return src;
				}
				tts_engine_ = std::move(session.tts);
				resolved_mode_.store(session.resolved_mode,
				                     std::memory_order_release);
				publish_tts_meta(
					"orpheus_tts", engine_.options().context_len,
					engine_.config().d_model, engine_.config().n_layers,
					engine_.config().n_heads, engine_.config().n_kv_heads,
					tts_engine_->supported_voices(),
					std::move(session.fit_reason), engine_.is_zero_copy());
				return 0;
			}

			const int trc = bootstrap_speech_session(
				opts_.engine, probed, ensure_speech_rt_owner(), session, err);
			if (trc != 0)
				return trc;

			tts_engine_ = std::move(session.tts);
			resolved_mode_.store(session.resolved_mode, std::memory_order_release);
			if (session.modality == SessionModality::KokoroTts) {
				publish_tts_meta("kokoro",
				                 session.cfg.kokoro.plbert.max_position_embeddings,
				                 session.cfg.kokoro.hidden_dim,
				                 session.cfg.kokoro.plbert.num_hidden_layers,
				                 session.cfg.kokoro.plbert.num_attention_heads, 0u,
				                 tts_engine_->supported_voices(),
				                 std::move(session.fit_reason), false);
			} else {
				const uint32_t total_layers = session.cfg.tts.num_hidden_layers +
				                              session.cfg.tts.cp_num_hidden_layers;
				publish_tts_meta("qwen3_tts",
				                 session.cfg.tts.max_position_embeddings,
				                 session.cfg.tts.hidden_size, total_layers,
				                 session.cfg.tts.num_attention_heads, 0u,
				                 tts_engine_->supported_voices(),
				                 std::move(session.fit_reason), false);
			}
			return 0;
		}
	}

	int rc = engine_.init(opts_.engine, err);
	if (rc == 0 && !stop_requested_.load(std::memory_order_acquire) && scope_server_) {
		std::string scope_err;
		auto runner = [this](std::function<int(DualGpuEngine &, std::string *)> fn,
		                     std::atomic<bool> *cf, std::string *rerr) -> int {
			/* Scope counterfactual lookup runs multi-pass scoring over full traces;
			 * leave it unarmed so long traces do not trigger false watchdog trips. */
			return run_exclusive_engine_task(std::move(fn), cf, rerr,
			                                 /*arm_watchdog=*/false);
		};
		auto lease_runner = [this](const std::string &pause_reason,
		                           std::function<int(DualGpuEngine &, std::string *)> fn,
		                           std::atomic<bool> *cf, std::string *rerr) -> int {
			return run_exclusive_lease_task(pause_reason, std::move(fn), cf, rerr);
		};
		auto gen_runner = [this](const GenerateRequest &req, std::string &text_out,
		                         std::string *rerr) -> int {
			return run_internal_generate(req, text_out, rerr);
		};
		int src = scope_server_->bind_engine(
			&engine_, model_alias_, opts_.scope_dir, &scope_err, std::move(runner),
			std::move(lease_runner), std::move(gen_runner));
		if (src != 0 &&
		    !(src == -ECANCELED && stop_requested_.load(std::memory_order_acquire))) {
			CINDER_LOG_WARN("scope", "scope bind warning (%d): %s", src,
			                scope_err.c_str());
		}
	}
	if (rc == 0) {
		resolved_mode_.store(engine_.options().mode, std::memory_order_release);
		const ResolvedToolFormat rtf = resolve_tool_call_format(
			opts_.tool_call_parser, engine_.tokenizer().chat_template(),
			engine_.tokenizer(), engine_.config().arch);
		auto ollama_show = build_ollama_show_info(rtf.format != ToolCallFormat::None);
		std::lock_guard<std::mutex> lk(phase_mu_);
		resolved_fit_reason_ = engine_.fit_reason();
		resolved_chat_template_source_ =
			chat_template_source_name(engine_.tokenizer().chat_template_source());
		resolved_tool_call_parser_ = tool_call_format_name(rtf.format);
		cached_ollama_show_ = std::move(ollama_show);
	}
	if (rc == 0) {
		/* Kept across Phase::Dormant: /v1/models still describes the model while its memory is released. */
		ModelMetadata meta;
		meta.valid = true;
		meta.context_length = engine_.options().context_len;
		meta.max_model_len = engine_.config().max_seq_len;
		meta.architecture = engine_.config().arch_name.empty()
		                            ? fit_arch_name(engine_.config().arch)
		                            : engine_.config().arch_name;
		meta.task = model_task_name(engine_.model_task());
		meta.reasoning = reasoning_enabled_for_model();
		live_lora_names_.clear();
		live_lora_names_.reserve(opts_.engine.loras.size());
		size_t unnamed_idx = 0u;
		for (const LoraSpec &sp : opts_.engine.loras) {
			live_lora_names_.push_back(
				sp.name.empty() ? ("__default_" + std::to_string(unnamed_idx++))
						: sp.name);
		}
		std::vector<LoadedLoraInfo> loras_snap = engine_.list_loras();
		std::lock_guard<std::mutex> mlk(meta_mu_);
		model_meta_ = std::move(meta);
		cached_loras_ = std::move(loras_snap);
	}
	zero_copy_.store(rc == 0 && engine_.is_zero_copy(), std::memory_order_release);
	if (rc == 0) {
		vision_capable_.store(engine_.has_vision(), std::memory_order_release);
		audio_vlm_capable_.store(engine_.has_audio_vlm(), std::memory_order_release);
	}
	return rc;
}

/* Publishes the outcome of a load: Ready, or Failed (Stopping when a stop was requested meanwhile). */
void CinderServer::finish_engine_load(int rc, const std::string &err)
{
	std::lock_guard<std::mutex> lk(queue_mu_);
	reloading_.store(false, std::memory_order_release);
	if (rc == 0 && !stop_requested_.load(std::memory_order_acquire)) {
		set_phase_locked(Phase::Ready);
		return;
	}
	{
		std::lock_guard<std::mutex> plk(phase_mu_);
		init_error_ = err.empty() ? "engine init failed" : err;
	}
	set_phase_locked(Phase::Failed);
}

/* Worker thread: Unloading -> Dormant. Frees every Metal / HIP / DART allocation the engine holds. */
void CinderServer::unload_engine_to_dormant()
{
	if (scope_server_)
		scope_server_->unbind_and_flush();
	stt_engine_.reset();
	tts_engine_.reset();
	if (speech_rt_owner_)
		speech_rt_owner_->flush_residency();
	engine_.shutdown();

	zero_copy_.store(false, std::memory_order_release);
	{
		/* The trie and thinking IDs belong to this model's tokenizer; the reload rebuilds them on first use. */
		std::lock_guard<std::mutex> lk(trie_mu_);
		token_trie_.reset();
		thinking_ids_.reset();
	}
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		++unloads_completed_;
		set_phase_locked(Phase::Dormant);
	}
	CINDER_LOG_INFO("server", "entered dormant state (memory released)");
}

/*
 * Worker thread, Dormant: sleeps until a request asks for the engine, then reloads it. Returns true once the engine is
 * Ready again, false when the server is stopping or the reload failed (the phase is then Failed).
 */
bool CinderServer::wake_engine()
{
	{
		std::unique_lock<std::mutex> lk(queue_mu_);
		queue_cv_.wait(lk, [&]() {
			return stop_requested_.load(std::memory_order_acquire) || wake_requested_;
		});
		if (stop_requested_.load(std::memory_order_acquire))
			return false;
		wake_requested_ = false;
		if (idle_override_mode_ == IdleOverrideMode::UnloadWhenIdle)
			idle_override_mode_ = IdleOverrideMode::Default;
		reloading_.store(true, std::memory_order_release);
		set_phase_locked(Phase::Loading);
	}
	CINDER_LOG_INFO("server", "waking from dormant state (reloading model)");
	std::string err;
	const int rc = init_engine_and_scope(&err);
	if (rc == 0)
		touch_activity(); /* the idle clock restarts once the model is back, not when the wake began */
	finish_engine_load(rc, err);
	if (rc != 0) {
		CINDER_LOG_ERROR("server", "model reload failed: %s", err.c_str());
		return false;
	}
	return !stop_requested_.load(std::memory_order_acquire);
}

} /* namespace cinder */
