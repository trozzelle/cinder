/*
 * Cinder server: audio STT/TTS worker queues and /v1/audio route handlers.
 */
#include "server/internal/server_impl.h"
#include "base/keep_awake.h"
#include "base/log.h"
#include "modalities/audio/audio_decode.h"
#include "modalities/audio/audio_encode.h"
#include "server/media_ingest.h"
#include "server/routes/server_audio.h"
#include <cerrno>
#include <cstring>
#include <poll.h>

namespace cinder
{
using namespace server_internal;

int CinderServer::enqueue_audio_and_wait(int fd, const std::shared_ptr<AudioJob> &job,
                                         const std::function<bool(const std::string &)> &on_delta,
                                         const std::function<bool()> &on_keepalive,
                                         std::string &reject_msg)
{
	QueueAdmitStatus admit_status;
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		admit_status = audio_queue_.admit_or_reject_locked(job, make_queue_policy_locked(),
		                                                   reject_msg);
	}
	if (admit_status != QueueAdmitStatus::Admitted)
		return 503;
	const ActiveKeepAwake::Lease keep_awake_lease_ = keep_awake_lease();
	queue_cv_.notify_one();

	auto last_wire = std::chrono::steady_clock::now();
	std::deque<std::string> deltas;
	audio_queue_.wait_for_stream_with_disconnect(
		job,
		[&](AudioJob &j) {
			deltas.clear();
			deltas.swap(j.delta_queue);
			return !deltas.empty();
		},
		[&]() -> bool {
			if (!on_delta)
				return true;
			for (const std::string &d : deltas) {
				if (!on_delta(d))
					return false;
				last_wire = std::chrono::steady_clock::now();
			}
			return true;
		},
		[&]() -> bool {
			if (!on_delta || opts_.sse_keepalive_ms == 0u || !on_keepalive)
				return true;
			const auto now = std::chrono::steady_clock::now();
			const auto elapsed_ms =
				std::chrono::duration_cast<std::chrono::milliseconds>(now -
		                                                                      last_wire)
					.count();
			if (elapsed_ms >= static_cast<int64_t>(opts_.sse_keepalive_ms)) {
				if (!on_keepalive())
					return false;
				last_wire = now;
			}
			return true;
		},
		[fd]() { return http::peer_disconnected(fd); });
	return 0;
}

void CinderServer::run_audio_job(const std::shared_ptr<AudioJob> &job)
{
	requests_total_.fetch_add(1u, std::memory_order_relaxed);
	audio_requests_total_.fetch_add(1u, std::memory_order_relaxed);
	active_requests_.store(1u, std::memory_order_relaxed);
	const auto t0 = std::chrono::steady_clock::now();

	int rc = 0;
	std::string err;
	if (stop_requested_.load(std::memory_order_acquire)) {
		rc = -ECANCELED;
		err = "server shutting down";
	} else if (job->cancel_flag.load(std::memory_order_relaxed)) {
		rc = -ECANCELED;
		err = "request cancelled";
	} else if (!stt_engine_) {
		rc = -ENODEV;
		err = "speech-to-text engine not ready";
	} else {
		SttRequest sreq = job->req;
		sreq.on_text_delta = [this, job](std::string_view delta) -> bool {
			gpu_watchdog_.heartbeat();
			if (stop_requested_.load(std::memory_order_acquire) ||
			    job->cancel_flag.load(std::memory_order_relaxed))
				return false;
			if (!delta.empty()) {
				std::lock_guard<std::mutex> jlk(job->mu);
				job->delta_queue.emplace_back(delta.data(), delta.size());
			}
			job->cv.notify_all();
			return true;
		};
		rc = stt_engine_->transcribe(job->audio.pcm.data(), job->audio.pcm.size(), sreq,
		                             job->result, &err);
	}

	const auto t1 = std::chrono::steady_clock::now();
	const uint64_t dur_us = static_cast<uint64_t>(
		std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
	request_duration_us_total_.fetch_add(dur_us, std::memory_order_relaxed);
	if (rc == 0)
		output_tokens_total_.fetch_add(job->result.decode_tokens,
		                               std::memory_order_relaxed);
	active_requests_.store(0u, std::memory_order_relaxed);
	{
		std::lock_guard<std::mutex> lk(job->mu);
		job->rc = rc;
		job->err = std::move(err);
		job->done = true;
	}
	job->cv.notify_all();
}

int CinderServer::enqueue_tts_and_wait(
	int fd, const std::shared_ptr<TtsJob> &job,
	const std::function<bool(const std::vector<float> &)> &on_pcm_chunk,
	std::string &reject_msg)
{
	QueueAdmitStatus admit_status;
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		admit_status = tts_queue_.admit_or_reject_locked(job, make_queue_policy_locked(),
		                                                 reject_msg);
	}
	if (admit_status != QueueAdmitStatus::Admitted)
		return 503;
	const ActiveKeepAwake::Lease keep_awake_lease_ = keep_awake_lease();
	queue_cv_.notify_one();

	std::deque<std::vector<float>> chunks;
	tts_queue_.wait_for_stream_with_disconnect(
		job,
		[&](TtsJob &j) {
			chunks.clear();
			chunks.swap(j.pcm_queue);
			return !chunks.empty();
		},
		[&]() -> bool {
			if (!on_pcm_chunk)
				return true;
			for (const std::vector<float> &c : chunks) {
				if (!on_pcm_chunk(c))
					return false;
			}
			return true;
		},
		[]() { return true; }, [fd]() { return http::peer_disconnected(fd); });
	return 0;
}

void CinderServer::run_tts_job(const std::shared_ptr<TtsJob> &job)
{
	requests_total_.fetch_add(1u, std::memory_order_relaxed);
	tts_requests_total_.fetch_add(1u, std::memory_order_relaxed);
	active_requests_.store(1u, std::memory_order_relaxed);
	const auto t0 = std::chrono::steady_clock::now();

	int rc = 0;
	std::string err;
	if (stop_requested_.load(std::memory_order_acquire)) {
		rc = -ECANCELED;
		err = "server shutting down";
	} else if (job->cancel_flag.load(std::memory_order_relaxed)) {
		rc = -ECANCELED;
		err = "request cancelled";
	} else if (!tts_engine_ || !tts_engine_->is_ready()) {
		rc = -ENODEV;
		err = "TTS engine not ready";
	} else if (job->register_voice) {
		rc = tts_engine_->register_voice_profile(
			job->register_voice_name, job->req.ref_audio_pcm_24k.data(),
			job->req.ref_audio_pcm_24k.size(), job->req.ref_text,
			job->req.x_vector_only, &err);
	} else {
		TtsRequest treq = job->req;
		treq.should_cancel = [this, job]() -> bool {
			gpu_watchdog_.heartbeat();
			return stop_requested_.load(std::memory_order_acquire) ||
			       job->cancel_flag.load(std::memory_order_relaxed);
		};
		if (job->streaming) {
			treq.on_pcm_chunk = [this, job](const float *pcm, size_t n) -> bool {
				gpu_watchdog_.heartbeat();
				if (stop_requested_.load(std::memory_order_acquire) ||
				    job->cancel_flag.load(std::memory_order_relaxed))
					return false;
				if (pcm && n > 0u) {
					std::vector<float> copy(pcm, pcm + n);
					std::lock_guard<std::mutex> jlk(job->mu);
					job->pcm_queue.push_back(std::move(copy));
				}
				job->cv.notify_all();
				return true;
			};
		}
		rc = tts_engine_->synthesize(treq, job->result, &err);
	}

	const auto t1 = std::chrono::steady_clock::now();
	const uint64_t dur_us = static_cast<uint64_t>(
		std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
	request_duration_us_total_.fetch_add(dur_us, std::memory_order_relaxed);
	if (rc == 0)
		output_tokens_total_.fetch_add(job->result.n_codec_frames,
		                               std::memory_order_relaxed);
	active_requests_.store(0u, std::memory_order_relaxed);
	{
		std::lock_guard<std::mutex> lk(job->mu);
		job->rc = rc;
		job->err = std::move(err);
		job->done = true;
	}
	job->cv.notify_all();
}

void CinderServer::handle_audio_transcription(
	int fd, const std::string &body,
	const std::unordered_map<std::string, std::string> &headers, bool translate,
	const http::HttpReplyContext &reply_ctx)
{
	EngineLease lease;
	if (!acquire_engine_lease(lease, /*wake=*/true)) {
		send_json_error(fd, 503, lease_failure_reason(), reply_ctx, "service_unavailable");
		return;
	}
	if (!audio_capable_.load(std::memory_order_acquire)) {
		send_json_error(
			fd, 400,
			"loaded model is not a speech-to-text model (load a Whisper or Parakeet "
			"checkpoint to use /v1/audio/transcriptions or /v1/audio/translations)",
			reply_ctx);
		return;
	}
	if (!stt_engine_) {
		send_json_error(fd, 503, "speech-to-text engine not ready", reply_ctx,
		                "service_unavailable");
		return;
	}
	if (translate && !stt_engine_->supports_translation()) {
		send_json_error(fd, 400,
		                "loaded model does not support speech translation (Parakeet TDT "
		                "checkpoints "
		                "only support /v1/audio/transcriptions)",
		                reply_ctx);
		return;
	}

	AudioTranscriptionRequest parsed;
	std::string perr;
	const bool is_whisper_arch = (std::strcmp(stt_engine_->arch_name(), "whisper") == 0);
	if (const int prc = parse_audio_transcription_request(body, headers, translate,
	                                                      opts_.engine.max_audio_bytes,
	                                                      is_whisper_arch, parsed, perr);
	    prc != 0) {
		if (prc == -EFBIG)
			send_json_error(fd, 413, perr, reply_ctx, "payload_too_large");
		else
			send_json_error(fd, 400, perr, reply_ctx);
		return;
	}

	auto job = std::make_shared<AudioJob>();
	AudioDecodeOptions dopt{};
	dopt.target_sample_rate = stt_engine_->sample_rate();
	dopt.max_raw_bytes = opts_.engine.max_audio_bytes;
	dopt.max_duration_sec = opts_.engine.max_audio_seconds;
	std::string derr;
	const int drc = audio_decode_bytes(
		reinterpret_cast<const uint8_t *>(parsed.raw_audio_bytes.data()),
		parsed.raw_audio_bytes.size(), parsed.filename, dopt, job->audio, &derr);
	if (drc != 0) {
		if (drc == -EFBIG) {
			send_json_error(fd, 413,
			                derr.empty() ? "audio exceeds configured size/duration cap"
			                             : derr,
			                reply_ctx, "payload_too_large");
		} else {
			send_json_error(fd, 400,
			                derr.empty() ? "failed to decode audio payload" : derr,
			                reply_ctx);
		}
		return;
	}

	job->req.language = std::move(parsed.language);
	job->req.prompt = std::move(parsed.prompt);
	job->req.translate = translate;
	job->req.temperature = parsed.temperature;

	SseStream sse{fd, job->cancel_flag, reply_ctx};
	std::function<bool(const std::string &)> on_delta;
	std::function<bool()> on_keepalive;
	if (parsed.stream) {
		on_delta = [&](const std::string &d) -> bool {
			return sse.send_raw(format_audio_transcription_delta_sse(d));
		};
		on_keepalive = [&]() -> bool { return sse.send_keepalive_comment(); };
	}

	std::string reject_msg;
	if (int rej = enqueue_audio_and_wait(fd, job, on_delta, on_keepalive, reject_msg);
	    rej != 0) {
		send_json_error(fd, rej, !reject_msg.empty() ? reject_msg : "service unavailable",
		                reply_ctx, "service_unavailable");
		return;
	}

	if (job->rc != 0) {
		if (job->cancel_flag.load(std::memory_order_relaxed) ||
		    (parsed.stream && !sse.ok)) {
			if (parsed.stream)
				sse.finish_eof();
			return;
		}
		const HttpErrorResult er =
			map_engine_rc_to_http(job->rc, ErrorRouteKind::AudioStt, job->err);
		if (parsed.stream && sse.started)
			sse.send_error_and_finish(er.message, er.type);
		else
			send_json_error(fd, er.status, er.message, reply_ctx, er.type);
		return;
	}

	if (RequestLogContext *rl = find_req_log(fd)) {
		rl->model = model_alias_;
		rl->has_stream = true;
		rl->stream = parsed.stream;
		if (log::full_logging_enabled() && !job->result.text.empty())
			rl->output_payload = log::redact_secrets(job->result.text);
	}
	if (parsed.stream) {
		if (!job->cancel_flag.load(std::memory_order_relaxed) && sse.ok)
			(void)sse.send_raw(format_audio_transcription_done_sse(job->result.text));
		sse.finish_eof();
		return;
	}

	const AudioTranscriptionFormatted out =
		format_audio_transcription_response(job->result, parsed.response_format);
	send_http_response(fd, 200, out.content_type, out.body, reply_ctx);
}

void CinderServer::handle_audio_voices_list(int fd, const http::HttpReplyContext &reply_ctx)
{
	EngineLease lease;
	if (!acquire_engine_lease(lease, /*wake=*/true)) {
		send_json_error(fd, 503, lease_failure_reason(), reply_ctx, "service_unavailable");
		return;
	}
	if (!tts_capable_.load(std::memory_order_acquire) || !tts_engine_ ||
	    !tts_engine_->is_ready()) {
		send_json_error(fd, 400,
		                "loaded model is not a text-to-speech model (load a Qwen3-TTS, "
		                "Orpheus-3B, or Kokoro-82M checkpoint to use /v1/audio/voices)",
		                reply_ctx);
		return;
	}
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		if (exclusive_lease_active_) {
			send_json_error(fd, 503,
			                exclusive_pause_reason_.empty()
			                        ? "server is paused for an exclusive scope job"
			                        : exclusive_pause_reason_,
			                reply_ctx, "service_unavailable");
			return;
		}
	}
	send_http_response(
		fd, 200, "application/json",
		format_audio_voices_list_response(
			model_alias_, tts_engine_->arch_name(), tts_engine_->mode_name(),
			tts_engine_->backend_name(), tts_engine_->supports_voice_cloning(),
			tts_engine_->supported_voices(), tts_engine_->list_voice_profiles()),
		reply_ctx);
}

void CinderServer::handle_audio_voices_create(
	int fd, const std::string &body,
	const std::unordered_map<std::string, std::string> &headers,
	const http::HttpReplyContext &reply_ctx)
{
	EngineLease lease;
	if (!acquire_engine_lease(lease, /*wake=*/true)) {
		send_json_error(fd, 503, lease_failure_reason(), reply_ctx, "service_unavailable");
		return;
	}
	if (!tts_capable_.load(std::memory_order_acquire) || !tts_engine_) {
		send_json_error(fd, 400, "loaded model is not a text-to-speech model", reply_ctx);
		return;
	}
	if (!tts_engine_->supports_voice_cloning()) {
		send_json_error(fd, 400,
		                "loaded TTS model does not support voice cloning (load a "
		                "Qwen3-TTS Base checkpoint)",
		                reply_ctx);
		return;
	}

	AudioVoiceCreateRequest parsed;
	std::string perr;
	if (const int prc = parse_audio_voice_create_request(body, headers, parsed, perr);
	    prc != 0) {
		send_json_error(fd, prc == -EFBIG ? 413 : 400, perr, reply_ctx);
		return;
	}

	AudioDecodeOptions dec_opt;
	dec_opt.target_sample_rate =
		tts_engine_->ref_sample_rate() > 0u ? tts_engine_->ref_sample_rate() : 24000u;
	dec_opt.max_raw_bytes = kDefaultMaxRefAudioBytes;
	dec_opt.max_duration_sec = kDefaultMaxRefAudioSec;
	DecodedAudio dec_audio;
	std::string aerr;
	if (const int arc = audio_decode_bytes(parsed.ref_bytes.data(), parsed.ref_bytes.size(),
	                                       parsed.ref_filename, dec_opt, dec_audio, &aerr);
	    arc != 0) {
		send_json_error(fd, arc == -EFBIG ? 413 : 400,
		                aerr.empty() ? "failed to decode ref_audio" : aerr, reply_ctx);
		return;
	}

	auto job = std::make_shared<TtsJob>();
	job->register_voice = true;
	job->register_voice_name = parsed.name;
	job->req.ref_audio_pcm_24k = std::move(dec_audio.pcm);
	job->req.ref_text = std::move(parsed.ref_text);
	job->req.x_vector_only = parsed.x_vector_only;

	std::string reject_msg;
	if (int rej = enqueue_tts_and_wait(fd, job, nullptr, reject_msg); rej != 0) {
		send_json_error(fd, rej, !reject_msg.empty() ? reject_msg : "service unavailable",
		                reply_ctx, "service_unavailable");
		return;
	}
	if (job->rc != 0) {
		const HttpErrorResult er =
			map_engine_rc_to_http(job->rc, ErrorRouteKind::AudioVoices, job->err);
		send_json_error(fd, er.status, er.message, reply_ctx, er.type);
		return;
	}

	send_http_response(fd, 201, "application/json",
	                   format_audio_voice_created_response(parsed.name, parsed.x_vector_only,
	                                                       dec_audio.duration_sec,
	                                                       job->req.ref_text),
	                   reply_ctx);
}

void CinderServer::handle_audio_voices_delete(int fd, const std::string &voice_name,
                                              const http::HttpReplyContext &reply_ctx)
{
	EngineLease lease;
	if (!acquire_engine_lease(lease, /*wake=*/true)) {
		send_json_error(fd, 503, lease_failure_reason(), reply_ctx, "service_unavailable");
		return;
	}
	if (!tts_capable_.load(std::memory_order_acquire) || !tts_engine_) {
		send_json_error(fd, 400, "loaded model is not a text-to-speech model", reply_ctx);
		return;
	}
	const std::string norm = tts_ascii_lower(tts_trim_sv(voice_name));
	if (!tts_valid_voice_profile_name(norm)) {
		send_json_error(fd, 400, "invalid voice profile name", reply_ctx);
		return;
	}
	if (!tts_engine_->remove_voice_profile(norm)) {
		send_json_error(fd, 404, "voice profile '" + norm + "' not found", reply_ctx);
		return;
	}
	send_http_response(fd, 200, "application/json", format_audio_voice_deleted_response(norm),
	                   reply_ctx);
}

void CinderServer::handle_audio_speech(int fd, const std::string &body,
                                       const std::unordered_map<std::string, std::string> &headers,
                                       const http::HttpReplyContext &reply_ctx)
{
	EngineLease lease;
	if (!acquire_engine_lease(lease, /*wake=*/true)) {
		send_json_error(fd, 503, lease_failure_reason(), reply_ctx, "service_unavailable");
		return;
	}
	if (!tts_capable_.load(std::memory_order_acquire)) {
		send_json_error(fd, 400,
		                "loaded model is not a text-to-speech model (load a Qwen3-TTS, "
		                "Orpheus-3B, or Kokoro-82M checkpoint to use /v1/audio/speech)",
		                reply_ctx);
		return;
	}
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		if (exclusive_lease_active_) {
			send_json_error(fd, 503,
			                exclusive_pause_reason_.empty()
			                        ? "server is paused for an exclusive scope job"
			                        : exclusive_pause_reason_,
			                reply_ctx, "service_unavailable");
			return;
		}
	}

	AudioSpeechRequest parsed;
	std::string perr;
	if (const int prc = parse_audio_speech_request(
		    body, headers, opts_.engine.max_tts_chars,
		    tts_engine_ && tts_engine_->requires_explicit_voice(), parsed, perr);
	    prc != 0) {
		send_json_error(fd, prc == -EFBIG ? 413 : 400, perr, reply_ctx);
		return;
	}

	std::vector<float> ref_pcm_24k;
	if (!parsed.ref_bytes.empty()) {
		AudioDecodeOptions dec_opt;
		const uint32_t ref_sr = tts_engine_ ? tts_engine_->ref_sample_rate() : 0u;
		dec_opt.target_sample_rate = ref_sr > 0u ? ref_sr : 24000u;
		dec_opt.max_raw_bytes = kDefaultMaxRefAudioBytes;
		dec_opt.max_duration_sec = kDefaultMaxRefAudioSec;
		DecodedAudio dec_audio;
		std::string aerr;
		if (const int arc =
		            audio_decode_bytes(parsed.ref_bytes.data(), parsed.ref_bytes.size(),
		                               parsed.ref_filename, dec_opt, dec_audio, &aerr);
		    arc != 0) {
			send_json_error(fd, arc == -EFBIG ? 413 : 400,
			                aerr.empty() ? "failed to decode ref_audio" : aerr,
			                reply_ctx);
			return;
		}
		ref_pcm_24k = std::move(dec_audio.pcm);
	}

	auto job = std::make_shared<TtsJob>();
	job->streaming = parsed.stream;
	job->req.input = std::move(parsed.input);
	job->req.voice = std::move(parsed.voice);
	job->req.instructions = std::move(parsed.instructions);
	job->req.language = std::move(parsed.language);
	job->req.speed = parsed.speed;
	job->req.max_audio_seconds = opts_.engine.max_tts_seconds;
	job->req.seed = parsed.seed;
	job->req.has_seed = parsed.has_seed;
	job->req.ref_audio_pcm_24k = std::move(ref_pcm_24k);
	job->req.ref_text = std::move(parsed.ref_text);
	job->req.x_vector_only = parsed.x_vector_only;

	const TtsAudioFormat fmt = parsed.format;
	const bool stream = parsed.stream;
	const uint32_t out_sample_rate = (tts_engine_ && tts_engine_->output_sample_rate() > 0u)
	                                         ? tts_engine_->output_sample_rate()
	                                         : 24000u;

	bool stream_started = false;
	bool stream_ok = true;
	std::vector<uint8_t> pcm_wire;
	std::function<bool(const std::vector<float> &)> on_chunk;
	if (stream) {
		on_chunk = [&](const std::vector<float> &pcm) -> bool {
			if (!stream_ok)
				return false;
			if (pcm.empty())
				return true;
			if (!stream_started) {
				stream_started = true;
				if (!start_sse_response(fd, reply_ctx, tts_audio_mime_type(fmt))) {
					stream_ok = false;
					return false;
				}
				if (fmt == TtsAudioFormat::Wav) {
					std::vector<uint8_t> wav_hdr;
					audio_write_wav_header(out_sample_rate, 1u, 0u,
					                       /*streaming=*/true, wav_hdr);
					if (!http::send_chunked_frame(
						    fd,
						    std::string_view(reinterpret_cast<const char *>(
									     wav_hdr.data()),
					                             wav_hdr.size()))) {
						stream_ok = false;
						return false;
					}
				}
			}
			pcm_wire.clear();
			audio_pcm_f32_to_s16le(pcm.data(), pcm.size(), pcm_wire);
			if (!http::send_chunked_frame(
				    fd, std::string_view(
						reinterpret_cast<const char *>(pcm_wire.data()),
						pcm_wire.size()))) {
				stream_ok = false;
				return false;
			}
			return true;
		};
	}

	std::string reject_msg;
	if (int rej = enqueue_tts_and_wait(fd, job, on_chunk, reject_msg); rej != 0) {
		send_json_error(fd, rej, !reject_msg.empty() ? reject_msg : "service unavailable",
		                reply_ctx, "service_unavailable");
		return;
	}

	if (job->rc != 0) {
		if (job->cancel_flag.load(std::memory_order_relaxed) || (stream && !stream_ok))
			return;
		if (stream && stream_started)
			return;
		HttpErrorResult er =
			map_engine_rc_to_http(job->rc, ErrorRouteKind::AudioTts, job->err);
		if ((job->rc == -EINVAL || job->rc == -ENOENT) && tts_engine_ &&
		    er.message.find("voice") != std::string::npos) {
			er.message +=
				format_supported_voices_suffix(tts_engine_->supported_voices());
		}
		send_json_error(fd, er.status, er.message, reply_ctx, er.type);
		return;
	}

	if (stream) {
		if (!stream_started) {
			if (!start_sse_response(fd, reply_ctx, tts_audio_mime_type(fmt)))
				return;
			if (fmt == TtsAudioFormat::Wav) {
				std::vector<uint8_t> wav_hdr;
				audio_write_wav_header(out_sample_rate, 1u, 0u, /*streaming=*/true,
				                       wav_hdr);
				if (!http::send_chunked_frame(
					    fd, std::string_view(reinterpret_cast<const char *>(
									 wav_hdr.data()),
				                                 wav_hdr.size())))
					return;
			}
		}
		if (stream_ok)
			(void)http::send_chunked_eof(fd);
		return;
	}

	std::vector<uint8_t> encoded;
	std::string eerr;
	if (audio_encode_bytes(job->result.pcm_24k.data(), job->result.pcm_24k.size(),
	                       job->result.sample_rate, fmt, encoded, &eerr) != 0) {
		send_json_error(fd, 500, eerr.empty() ? "failed to encode TTS audio" : eerr,
		                reply_ctx, "server_error");
		return;
	}
	record_req_log_model(fd, model_alias_, stream);
	std::string resp_body(reinterpret_cast<const char *>(encoded.data()), encoded.size());
	send_http_response(fd, 200, tts_audio_mime_type(fmt), resp_body, reply_ctx);
}

} /* namespace cinder */
