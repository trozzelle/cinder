/*
 * Cinder server: /v1/embeddings and /v1/rerank handlers.
 */
#include "server/internal/server_impl.h"
#include "base/log.h"
#include "fit/model_fit.h"
#include "server/routes/server_openai.h"
#include <cerrno>

namespace cinder
{
using namespace server_internal;

void CinderServer::handle_embeddings(int fd, const std::string &body,
                                     const http::HttpReplyContext &reply_ctx)
{
	JsonValue j;
	EngineLease lease;
	if (!parse_ready_json_request(fd, body, j, lease, reply_ctx))
		return;
	if (reject_explicit_lora_selection(fd, j, ApiErrorStyle::OpenAi, "/v1/embeddings",
	                                   reply_ctx))
		return;

	const uint32_t embed_dim = engine_.embedding_dim();
	OpenAiEmbeddingRequest parsed;
	std::string perr;
	if (parse_openai_embeddings_request(j, engine_.tokenizer(), engine_.config(),
	                                    engine_.options().context_len,
	                                    engine_.effective_kv_seq_limit(), embed_dim,
	                                    engine_.config().vocab_size, parsed, perr) != 0) {
		send_json_error(fd, 400, perr, reply_ctx);
		return;
	}

	auto job = std::make_shared<EmbedJob>();
	job->inputs = std::move(parsed.inputs);
	job->token_type_ids = std::move(parsed.token_type_ids);
	job->pool = parsed.pool;
	job->l2_normalize = engine_.config().encoder.normalize_embeddings;

	std::string reject_msg;
	if (int rej = enqueue_embed_and_wait(fd, job, reject_msg); rej != 0) {
		send_json_error(fd, rej, !reject_msg.empty() ? reject_msg : "service unavailable",
		                reply_ctx, "service_unavailable");
		return;
	}
	if (job->rc != 0) {
		if (job->rc == -ECANCELED && job->cancel_flag.load(std::memory_order_relaxed))
			return;
		const HttpErrorResult er =
			map_engine_rc_to_http(job->rc, ErrorRouteKind::Embeddings, job->err);
		send_json_error(fd, er.status, er.message, reply_ctx, er.type);
		return;
	}

	std::string out_json;
	if (format_openai_embeddings_response(model_alias_, job->out, embed_dim, parsed.dimensions,
	                                      job->l2_normalize, parsed.base64,
	                                      parsed.prompt_tokens, out_json, perr) != 0) {
		send_json_error(fd, 500, perr, reply_ctx, "server_error");
		return;
	}
	if (RequestLogContext *rl = find_req_log(fd)) {
		rl->model = model_alias_;
		rl->has_inference_stats = true;
		rl->prompt_tokens = parsed.prompt_tokens;
	}
	send_http_response(fd, 200, "application/json", out_json, reply_ctx);
}

void CinderServer::handle_rerank(int fd, const std::string &body,
                                 const http::HttpReplyContext &reply_ctx)
{
	JsonValue j;
	EngineLease lease;
	if (!parse_ready_json_request(fd, body, j, lease, reply_ctx))
		return;
	if (reject_explicit_lora_selection(fd, j, ApiErrorStyle::OpenAi, "/v1/rerank", reply_ctx))
		return;

	if (engine_.model_task() == ModelTask::Embedding) {
		send_json_error(fd, 400, "model does not support reranking", reply_ctx);
		return;
	}

	OpenAiRerankRequest parsed;
	std::string perr;
	if (parse_openai_rerank_request(j, parsed, perr) != 0) {
		send_json_error(fd, 400, perr, reply_ctx);
		return;
	}

	if (parsed.documents.empty()) {
		rerank_requests_total_.fetch_add(1u, std::memory_order_relaxed);
		std::string out_json;
		(void)format_openai_rerank_response(model_alias_, {}, {}, 0u, 0u, false, out_json,
		                                    perr);
		send_http_response(fd, 200, "application/json", out_json, reply_ctx);
		return;
	}

	auto job = std::make_shared<RerankJob>();
	job->query = std::move(parsed.query);
	job->documents = std::move(parsed.documents);
	job->opts.instruction = std::move(parsed.instruction);
	job->opts.raw_scores = parsed.raw_scores;

	std::string reject_msg;
	if (int rej = enqueue_rerank_and_wait(fd, job, reject_msg); rej != 0) {
		send_json_error(fd, rej, !reject_msg.empty() ? reject_msg : "service unavailable",
		                reply_ctx, "service_unavailable");
		return;
	}
	if (job->rc != 0) {
		if (job->rc == -ECANCELED && job->cancel_flag.load(std::memory_order_relaxed))
			return;
		const HttpErrorResult er =
			map_engine_rc_to_http(job->rc, ErrorRouteKind::Rerank, job->err);
		send_json_error(fd, er.status, er.message, reply_ctx, er.type);
		return;
	}

	std::string out_json;
	if (format_openai_rerank_response(model_alias_, job->documents, job->out.scores,
	                                  job->out.prompt_tokens, parsed.top_n,
	                                  parsed.return_documents, out_json, perr) != 0) {
		send_json_error(fd, 500, perr, reply_ctx, "server_error");
		return;
	}
	if (RequestLogContext *rl = find_req_log(fd)) {
		rl->model = model_alias_;
		rl->has_inference_stats = true;
		rl->prompt_tokens = job->out.prompt_tokens;
	}
	send_http_response(fd, 200, "application/json", out_json, reply_ctx);
}

} /* namespace cinder */
