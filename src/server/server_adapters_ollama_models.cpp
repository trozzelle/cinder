/*
 * Cinder server: Ollama /api/tags, /api/ps, /api/show, and /api/embed handlers.
 */
#include "server/internal/server_impl.h"
#include "fit/model_fit.h"
#include "text/encoder_tokenizer.h"
#include "server/routes/server_ollama.h"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <sys/stat.h>

namespace cinder
{
using namespace server_internal;

namespace server_internal
{

OllamaModelDetails ollama_details(const std::string &model_path, const std::string &arch_name)
{
	OllamaModelDetails d;
	const bool gguf = model_path.size() >= 5u &&
	                  model_path.compare(model_path.size() - 5u, 5u, ".gguf") == 0;
	d.format = gguf ? "gguf" : "safetensors";
	d.family = arch_name;
	return d;
}
} /* namespace server_internal */

namespace
{

/* Total size of the model files on disk (a file, or every regular file under a checkpoint directory). */
int64_t model_disk_bytes(const std::string &path)
{
	namespace fs = std::filesystem;
	std::error_code ec;
	if (fs::is_regular_file(path, ec))
		return static_cast<int64_t>(fs::file_size(path, ec));
	int64_t total = 0;
	for (fs::recursive_directory_iterator
	             it(path, fs::directory_options::skip_permission_denied, ec),
	     end;
	     !ec && it != end; it.increment(ec)) {
		std::error_code fec;
		if (it->is_regular_file(fec))
			total += static_cast<int64_t>(it->file_size(fec));
	}
	return total;
}

} /* namespace */

void CinderServer::list_ollama_models(std::vector<OllamaModelEntry> &out, bool resident_only)
{
	if (!model_listed())
		return;
	EngineLease lease;
	const bool resident = acquire_engine_lease(lease, /*wake=*/false);
	if (resident_only && !resident)
		return;
	OllamaModelEntry m;
	m.name = model_alias_;
	m.size = model_disk_bytes(opts_.engine.model_path);
	struct stat st = {};
	int64_t mtime_s = static_cast<int64_t>(std::time(nullptr));
	if (::stat(opts_.engine.model_path.c_str(), &st) == 0)
		mtime_s = static_cast<int64_t>(st.st_mtime);
	m.modified_at = format_ollama_timestamp(mtime_s * 1000000000);
	const bool is_audio = audio_capable_.load(std::memory_order_acquire);
	const bool is_tts = tts_capable_.load(std::memory_order_acquire);
	const bool is_dedicated = is_audio || is_tts;
	std::string family;
	int64_t audio_ctx_len = 0;
	if (is_dedicated) {
		std::lock_guard<std::mutex> mlk(meta_mu_);
		if (model_meta_.valid) {
			family = model_meta_.architecture;
			audio_ctx_len = static_cast<int64_t>(model_meta_.context_length);
		}
	} else if (resident) {
		family = engine_.config().arch_name;
	} else {
		std::lock_guard<std::mutex> lk(phase_mu_);
		if (cached_ollama_show_)
			family = cached_ollama_show_->details.family;
	}
	m.details = ollama_details(opts_.engine.model_path, family);
	if (resident) {
		IdleOverrideMode omode;
		uint32_t osec;
		{
			std::lock_guard<std::mutex> qlk(queue_mu_);
			omode = idle_override_mode_;
			osec = idle_override_sec_;
		}
		const uint32_t eff_sec = omode == IdleOverrideMode::DurationSec ? osec
		                         : omode == IdleOverrideMode::Default
		                                 ? opts_.idle_release_sec
		                                 : 0u;
		if (eff_sec > 0u) {
			const int64_t rem_ns = std::max<int64_t>(
				0, last_activity_ns_.load(std::memory_order_relaxed) +
					   static_cast<int64_t>(eff_sec) * 1000000000ll -
					   steady_now_ns());
			m.expires_at = format_ollama_timestamp(wall_clock_ns() + rem_ns);
		}
		if (resolved_mode_.load(std::memory_order_acquire) == ExecMode::SingleCpu)
			m.size_vram = 0;
		else
			m.size_vram = m.size;
		m.context_length = is_dedicated
		                           ? audio_ctx_len
		                           : static_cast<int64_t>(engine_.options().context_len);
	}
	std::vector<LoadedLoraInfo> loras;
	if (!is_dedicated && !resident_only) {
		if (resident) {
			loras = engine_.list_loras();
		} else {
			std::lock_guard<std::mutex> mlk(meta_mu_);
			loras = cached_loras_;
		}
	}
	out.push_back(m);
	if (!resident_only) {
		for (const LoadedLoraInfo &li : loras) {
			if (li.draining || li.name.rfind("__default_", 0u) == 0u)
				continue;
			OllamaModelEntry lm = m;
			lm.name = model_alias_ + ":" + li.name;
			out.push_back(std::move(lm));
		}
	}
}

void CinderServer::handle_ollama_tags(int fd, const http::HttpReplyContext &reply_ctx)
{
	std::vector<OllamaModelEntry> models;
	list_ollama_models(models, /*resident_only=*/false);
	send_http_response(fd, 200, "application/json", format_ollama_tags(models), reply_ctx);
}

void CinderServer::handle_ollama_ps(int fd, const http::HttpReplyContext &reply_ctx)
{
	std::vector<OllamaModelEntry> models;
	list_ollama_models(models, /*resident_only=*/true);
	send_http_response(fd, 200, "application/json", format_ollama_ps(models), reply_ctx);
}

std::shared_ptr<const OllamaShowInfo> CinderServer::build_ollama_show_info(bool has_tools) const
{
	const ModelConfig &cfg = engine_.config();
	auto info = std::make_shared<OllamaShowInfo>();
	info->modelfile = "# Modelfile served by cinder\nFROM " + model_alias_ + "\n";
	info->template_text = engine_.tokenizer().chat_template();
	info->details = ollama_details(opts_.engine.model_path, cfg.arch_name);
	info->model_info["general.architecture"] = cfg.arch_name;
	info->model_info[cfg.arch_name + ".context_length"] = static_cast<int64_t>(cfg.max_seq_len);
	info->model_info[cfg.arch_name + ".embedding_length"] = static_cast<int64_t>(cfg.d_model);
	info->model_info[cfg.arch_name + ".block_count"] = static_cast<int64_t>(cfg.n_layers);
	info->model_info[cfg.arch_name + ".attention.head_count"] =
		static_cast<int64_t>(cfg.n_heads);
	info->model_info[cfg.arch_name + ".attention.head_count_kv"] =
		static_cast<int64_t>(cfg.n_kv_heads);
	info->capabilities.push_back("completion");
	if (has_tools)
		info->capabilities.push_back("tools");
	if (reasoning_enabled_for_model())
		info->capabilities.push_back("thinking");
	if (engine_.has_vision())
		info->capabilities.push_back("vision");
	if (engine_.has_audio_vlm())
		info->capabilities.push_back("audio");
	return info;
}

void CinderServer::handle_ollama_show(int fd, const std::string &body,
                                      const http::HttpReplyContext &reply_ctx)
{
	JsonValue j;
	std::string perr;
	if (json_parse(body, j, &perr) != 0 || !j.is_object()) {
		send_ollama_error(fd, 400, perr.empty() ? "invalid JSON body" : perr, reply_ctx);
		return;
	}
	std::string model, err;
	if (!parse_ollama_show_request(j, model, err)) {
		send_ollama_error(fd, 400, err, reply_ctx);
		return;
	}
	std::shared_ptr<const OllamaShowInfo> info;
	if (model_listed()) {
		std::lock_guard<std::mutex> lk(phase_mu_);
		info = cached_ollama_show_;
	}
	if (!info) {
		std::string why = "server not ready";
		if (phase_.load(std::memory_order_acquire) == Phase::Failed) {
			std::lock_guard<std::mutex> lk(phase_mu_);
			if (!init_error_.empty())
				why += ": " + init_error_;
		}
		send_ollama_error(fd, 503, why, reply_ctx);
		return;
	}
	send_http_response(fd, 200, "application/json", format_ollama_show(*info), reply_ctx);
}

void CinderServer::handle_ollama_embed(int fd, const std::string &body, bool legacy,
                                       const http::HttpReplyContext &reply_ctx)
{
	const auto t0 = std::chrono::steady_clock::now();
	JsonValue j;
	std::string perr;
	{
		JsonParseOptions po;
		po.preserve_key_order = true;
		if (json_parse(body, j, &perr, po) != 0 || !j.is_object()) {
			send_ollama_error(fd, 400, perr.empty() ? "invalid JSON body" : perr,
			                  reply_ctx);
			return;
		}
	}
	OllamaEmbedRequest p;
	if (parse_ollama_embed_request(j, legacy, p, perr) != 0) {
		send_ollama_error(fd, 400, perr, reply_ctx);
		return;
	}
	const std::string model = p.model.empty() ? model_alias_ : p.model;
	if (p.inputs.empty() && p.keep_alive.present && p.keep_alive.unload_now) {
		const Phase ph = phase_.load(std::memory_order_acquire);
		if (ph == Phase::Failed || ph == Phase::Degraded) {
			send_ollama_error(fd, 503, lease_failure_reason(), reply_ctx);
			return;
		}
		if (ph == Phase::Ready || ph == Phase::Loading)
			apply_keep_alive(p.keep_alive);
		send_http_response(
			fd, 200, "application/json",
			format_ollama_embed_response(model, {}, ns_since(t0), 0, 0, legacy),
			reply_ctx);
		return;
	}
	EngineLease lease;
	if (!acquire_ready_inference_lease(fd, lease, reply_ctx, ApiErrorStyle::Ollama))
		return;
	if (reject_explicit_lora_selection(fd, j, ApiErrorStyle::Ollama,
	                                   legacy ? "/api/embeddings" : "/api/embed", reply_ctx))
		return;
	const int64_t load_ns = ns_since(t0);
	if (p.inputs.empty()) {
		apply_keep_alive(p.keep_alive);
		send_http_response(
			fd, 200, "application/json",
			format_ollama_embed_response(model, {}, ns_since(t0), load_ns, 0, legacy),
			reply_ctx);
		return;
	}

	const uint32_t embed_dim = engine_.embedding_dim();
	const size_t max_len =
		std::min<size_t>(engine_.options().context_len, engine_.effective_kv_seq_limit());
	if (p.dimensions > static_cast<int64_t>(embed_dim)) {
		send_ollama_error(fd, 400,
		                  "'dimensions' must be between 1 and " + std::to_string(embed_dim),
		                  reply_ctx);
		return;
	}
	const uint32_t dims = p.dimensions > 0 ? static_cast<uint32_t>(p.dimensions) : embed_dim;

	auto job = std::make_shared<EmbedJob>();
	job->pool = EmbedPoolMode::Auto;
	job->l2_normalize = engine_.config().encoder.normalize_embeddings;
	uint64_t prompt_tokens = 0u;
	for (const std::string &text : p.inputs) {
		std::vector<int32_t> ids;
		std::vector<int32_t> tids;
		if (encode_embedding_sequence(engine_.tokenizer(), engine_.config(), text,
		                              static_cast<uint32_t>(max_len), ids, tids,
		                              /*truncate=*/p.truncate) != 0 ||
		    ids.empty()) {
			send_ollama_error(fd, 400, "an input produced no tokens", reply_ctx);
			return;
		}
		if (ids.size() > max_len) {
			send_ollama_error(fd, 400,
			                  "an input exceeds the model context (" +
			                          std::to_string(max_len) +
			                          " tokens); set truncate to true to cut it",
			                  reply_ctx);
			return;
		}
		prompt_tokens += ids.size();
		job->inputs.push_back(std::move(ids));
		job->token_type_ids.push_back(std::move(tids));
	}
	std::string reject_msg;
	if (int rej = enqueue_embed_and_wait(fd, job, reject_msg); rej != 0) {
		send_ollama_error(fd, rej, !reject_msg.empty() ? reject_msg : "service unavailable",
		                  reply_ctx);
		return;
	}
	if (job->rc != 0) {
		if (job->rc == -ECANCELED && job->cancel_flag.load(std::memory_order_relaxed))
			return;
		const HttpErrorResult er =
			map_engine_rc_to_http(job->rc, ErrorRouteKind::Embeddings, job->err);
		send_ollama_error(fd, er.status, er.message, reply_ctx);
		return;
	}
	for (std::vector<float> &v : job->out) {
		if (v.size() != embed_dim) {
			send_ollama_error(fd, 500, "embedding has an unexpected size", reply_ctx);
			return;
		}
		if (dims < embed_dim) {
			/* Matryoshka: keep the leading `dims` values and re-normalize when normalization is enabled. */
			v.resize(dims);
			if (job->l2_normalize)
				encoder_l2_normalize(v);
		}
		for (float x : v) {
			if (!std::isfinite(x)) {
				send_ollama_error(fd, 500,
				                  "the model produced a non-finite embedding",
				                  reply_ctx);
				return;
			}
		}
	}
	apply_keep_alive(p.keep_alive);
	send_http_response(fd, 200, "application/json",
	                   format_ollama_embed_response(model, job->out, ns_since(t0), load_ns,
	                                                static_cast<int64_t>(prompt_tokens),
	                                                legacy),
	                   reply_ctx);
}

} /* namespace cinder */
