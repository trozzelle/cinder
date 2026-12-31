#include "runtime/scheduler/internal/scheduler_impl.h"
#include "text/encoder_tokenizer.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cinder
{
using namespace scheduler_internal;

int DualGpuEngine::ExecState::run_embed_chunk(const int32_t *ids, uint32_t p, uint32_t n,
                                              float *hidden_out, std::string *err,
                                              const int32_t *token_type_ids)
{
	bool include_primary = true;
	bool include_secondary = false;
	if (topology_)
		topology_->lora_targets(/*is_eval_utility=*/true, /*use_decode_backend=*/false,
		                        include_primary, include_secondary);
	if (int lrc = apply_loras_for_step(eng_.default_active_loras(), include_primary,
	                                   include_secondary, err);
	    lrc != 0)
		return lrc;
	EmbedStepContext ectx{};
	ectx.ids = ids;
	ectx.token_type_ids = token_type_ids;
	ectx.pos = p;
	ectx.n_tokens = n;
	ectx.hidden_out = hidden_out;
	ectx.err = err;
	return topology_->run_embed_chunk(ectx);
}

int DualGpuEngine::ExecState::embed_sequence(const std::vector<int32_t> &ids, EmbedPoolMode pool,
                                             bool l2_normalize, std::vector<float> &out,
                                             std::string *err,
                                             const std::vector<int32_t> *token_type_ids)
{
	out.clear();
	if (has_work()) {
		set_err(err, "engine has active batch work");
		return -EBUSY;
	}
	if (topology_) {
		if (const int rb_rc = topology_->discard_lookahead(err); rb_rc != 0)
			return rb_rc;
	}
	if (ids.empty()) {
		set_err(err, "embedding input is empty");
		return -EINVAL;
	}
	if (pool != EmbedPoolMode::Auto && pool != EmbedPoolMode::Mean &&
	    pool != EmbedPoolMode::LastToken && pool != EmbedPoolMode::Cls) {
		set_err(err, "unknown embedding pooling mode");
		return -EINVAL;
	}
	if (token_type_ids && !token_type_ids->empty() && token_type_ids->size() != ids.size()) {
		set_err(err, "token_type_ids length does not match input token count");
		return -EINVAL;
	}
	if (ids.size() > eng_.opts_.context_len) {
		set_err(err, "embedding input exceeds context_len");
		return -EINVAL;
	}
	if (ids.size() > eng_.effective_kv_seq_limit()) {
		set_err(err, eng_.cfg_.is_bidirectional()
		                     ? "embedding input exceeds model max sequence length"
		                     : "embedding input exceeds --kv-pool-tokens capacity");
		return -ENOSPC;
	}
	const uint32_t vocab = eng_.cfg_.vocab_size;
	for (int32_t id : ids) {
		if (id < 0 || static_cast<uint32_t>(id) >= vocab) {
			set_err(err, "embedding input token id " + std::to_string(id) +
			                     " is outside the vocabulary");
			return -EINVAL;
		}
	}

	const EmbedPoolMode resolved_pool = encoder_resolve_pool_mode(eng_.cfg_, pool);
	const uint32_t d = eng_.cfg_.d_model;
	const uint32_t n_total = static_cast<uint32_t>(ids.size());
	const int32_t *type_ptr =
		(token_type_ids && !token_type_ids->empty()) ? token_type_ids->data() : nullptr;
	std::vector<float> pooled;
	int rc = 0;

	if (eng_.cfg_.is_bidirectional()) {
		std::vector<float> rows(static_cast<size_t>(n_total) * d);
		std::string chunk_err;
		rc = run_embed_chunk(ids.data(), 0u, n_total, rows.data(), &chunk_err, type_ptr);
		if (rc != 0) {
			set_err(err, chunk_err.empty() ? "embedding forward failed (" +
			                                         std::to_string(rc) + ")"
			                               : chunk_err);
			return rc;
		}
		rc = encoder_pool_hidden(rows.data(), n_total, d, resolved_pool, pooled);
		if (rc != 0) {
			set_err(err, "embedding pooling failed (" + std::to_string(rc) + ")");
			return rc;
		}
	} else {
		const uint32_t chunk_cap = std::max<uint32_t>(1u, eng_.opts_.prefill_chunk);
		const Slot0EvalTarget eval =
			resolve_slot0_eval_target(/*use_decode_backend=*/false);

		/* The engine is idle, so slot 0 is free: run there and give its KV blocks back afterwards. */
		eval.reset_slot0();

		std::vector<double> acc(d, 0.0);
		std::vector<float> rows;
		for (uint32_t p = 0u; p < n_total && rc == 0;) {
			const uint32_t n = std::min(chunk_cap, n_total - p);
			const bool last = (p + n == n_total);
			const bool want_rows = (resolved_pool == EmbedPoolMode::Mean) ||
			                       (resolved_pool == EmbedPoolMode::Cls && p == 0u) ||
			                       (resolved_pool == EmbedPoolMode::LastToken && last);
			if (want_rows)
				rows.resize(static_cast<size_t>(n) * d);

			rc = reserve_slot0_or_grow(eval, p + n - 1u);
			if (rc != 0) {
				set_err(err, rc == -ENOSPC
				                     ? "embedding input exceeds KV pool capacity"
				                     : "reserve_batch_kv_blocks failed (" +
				                               std::to_string(rc) + ")");
				break;
			}

			std::string chunk_err;
			rc = run_embed_chunk(ids.data() + p, p, n,
			                     want_rows ? rows.data() : nullptr, &chunk_err,
			                     type_ptr ? (type_ptr + p) : nullptr);
			if (rc != 0) {
				set_err(err, chunk_err.empty() ? "embedding forward failed (" +
				                                         std::to_string(rc) + ")"
				                               : chunk_err);
				break;
			}

			if (resolved_pool == EmbedPoolMode::Mean) {
				for (uint32_t t = 0u; t < n; t++) {
					const float *row = rows.data() + static_cast<size_t>(t) * d;
					for (uint32_t j = 0u; j < d; j++)
						acc[j] += static_cast<double>(row[j]);
				}
			} else if (resolved_pool == EmbedPoolMode::Cls && p == 0u) {
				for (uint32_t j = 0u; j < d; j++)
					acc[j] = static_cast<double>(rows[j]);
				break;
			} else if (resolved_pool == EmbedPoolMode::LastToken && last) {
				const float *row = rows.data() + static_cast<size_t>(n - 1u) * d;
				for (uint32_t j = 0u; j < d; j++)
					acc[j] = static_cast<double>(row[j]);
			}
			p += n;
		}
		eval.reset_slot0();
		eng_.refresh_kv_pool_stats();
		if (rc != 0)
			return rc;

		const double scale = (resolved_pool == EmbedPoolMode::Mean)
		                             ? 1.0 / static_cast<double>(n_total)
		                             : 1.0;
		pooled.resize(d);
		for (uint32_t j = 0u; j < d; j++)
			pooled[j] = static_cast<float>(acc[j] * scale);
	}

	std::vector<float> projected;
	rc = encoder_apply_st_dense(eng_.encoder_heads_, eng_.cfg_, pooled, projected, err);
	if (rc != 0)
		return rc;
	if (l2_normalize)
		encoder_l2_normalize(projected);
	out = std::move(projected);
	return 0;
}

int DualGpuEngine::ExecState::rerank_documents(const std::string &query,
                                               const std::vector<std::string> &documents,
                                               const RerankOptions &opts, RerankResult &out,
                                               std::string *err)
{
	out = RerankResult{};
	if (has_work()) {
		set_err(err, "engine has active batch work");
		return -EBUSY;
	}
	if (topology_) {
		if (const int rb_rc = topology_->discard_lookahead(err); rb_rc != 0)
			return rb_rc;
	}
	if (eng_.cfg_.encoder.task == ModelTask::Embedding) {
		set_err(err, "model does not support reranking");
		return -ENOTSUP;
	}
	if (query.empty()) {
		set_err(err, "rerank query is empty");
		return -EINVAL;
	}
	if (documents.empty())
		return 0;

	uint32_t max_len = std::min(eng_.opts_.context_len, eng_.effective_kv_seq_limit());
	if (eng_.cfg_.max_seq_len > 0u && max_len > eng_.cfg_.max_seq_len)
		max_len = eng_.cfg_.max_seq_len;
	if (max_len == 0u) {
		set_err(err, "effective rerank max sequence length is 0");
		return -EINVAL;
	}

	const uint32_t vocab = eng_.cfg_.vocab_size;
	auto validate_ids = [&](const std::vector<int32_t> &toks) -> int {
		for (int32_t id : toks) {
			if (id < 0 || static_cast<uint32_t>(id) >= vocab) {
				set_err(err, "rerank token id " + std::to_string(id) +
				                     " is outside the vocabulary");
				return -EINVAL;
			}
		}
		return 0;
	};

	out.scores.assign(documents.size(), 0.0f);
	auto is_cancelled = [&]() -> bool {
		return (opts.cancel_flag && opts.cancel_flag->load(std::memory_order_relaxed)) ||
		       cancel_all_flag_.load(std::memory_order_acquire);
	};

	/* Cross-encoder bidirectional reranker (BERT / XLM-RoBERTa / ModernBERT). */
	if (eng_.cfg_.encoder.task == ModelTask::CrossEncoderRerank) {
		const uint32_t d = eng_.cfg_.d_model;
		const EmbedPoolMode pool =
			encoder_resolve_pool_mode(eng_.cfg_, EmbedPoolMode::Auto);
		std::vector<int32_t> ids;
		std::vector<int32_t> type_ids;
		std::vector<float> rows;
		std::vector<float> pooled;
		for (size_t i = 0u; i < documents.size(); i++) {
			if (is_cancelled()) {
				set_err(err, "rerank cancelled");
				return -ECANCELED;
			}
			int rc = encode_rerank_pair(eng_.tok_, eng_.cfg_, query, documents[i],
			                            max_len, ids, type_ids);
			if (rc != 0 || ids.empty()) {
				set_err(err, "failed to encode rerank document pair");
				return rc != 0 ? rc : -EINVAL;
			}
			rc = validate_ids(ids);
			if (rc != 0)
				return rc;
			const uint32_t n = static_cast<uint32_t>(ids.size());
			out.prompt_tokens += n;
			rows.resize(static_cast<size_t>(n) * d);
			std::string chunk_err;
			const int32_t *tptr = type_ids.empty() ? nullptr : type_ids.data();
			rc = run_embed_chunk(ids.data(), 0u, n, rows.data(), &chunk_err, tptr);
			if (rc != 0) {
				set_err(err, chunk_err.empty() ? "rerank forward failed (" +
				                                         std::to_string(rc) + ")"
				                               : chunk_err);
				return rc;
			}
			rc = encoder_pool_hidden(rows.data(), n, d, pool, pooled);
			if (rc != 0) {
				set_err(err, "rerank pooling failed (" + std::to_string(rc) + ")");
				return rc;
			}
			float score = 0.0f;
			rc = encoder_apply_classifier_head(eng_.encoder_heads_, eng_.cfg_, pooled,
			                                   opts.raw_scores, score, err);
			if (rc != 0)
				return -EIO;
			if (!std::isfinite(score)) {
				set_err(err, "non-finite rerank score");
				return -EIO;
			}
			out.scores[i] = score;
		}
		return 0;
	}

	/* Causal yes/no reranker (Qwen3-Reranker or general causal LLM). */
	int32_t yes_id = -1;
	int32_t no_id = -1;
	if (!encoder_resolve_yes_no_tokens(eng_.tok_, yes_id, no_id) || yes_id < 0 ||
	    static_cast<uint32_t>(yes_id) >= vocab || no_id < 0 ||
	    static_cast<uint32_t>(no_id) >= vocab) {
		set_err(err, "tokenizer cannot resolve yes/no tokens for causal reranking");
		return -EINVAL;
	}

	bool has_recurrent = false;
	for (uint32_t l = 0u; l < eng_.cfg_.n_layers; l++) {
		if (!layer_kind_has_kv(eng_.cfg_.layer_kind(l))) {
			has_recurrent = true;
			break;
		}
	}
	const bool pure_full_attn = !eng_.cfg_.has_any_swa() && !has_recurrent &&
	                            !eng_.cfg_.has_ple() && !eng_.cfg_.is_inkling2() &&
	                            !eng_.cfg_.uses_mla();

	const uint32_t chunk_cap = std::max<uint32_t>(1u, eng_.opts_.prefill_chunk);
	const Slot0EvalTarget eval = resolve_slot0_eval_target(/*use_decode_backend=*/false);
	auto reserve_to = [&](uint32_t last_pos) -> int {
		int rc = reserve_slot0_or_grow(eval, last_pos);
		if (rc != 0) {
			set_err(err, rc == -ENOSPC ? "rerank input exceeds KV pool capacity"
			                           : "reserve_batch_kv_blocks failed (" +
			                                     std::to_string(rc) + ")");
		}
		return rc;
	};
	auto run_causal_seq = [&](const int32_t *seq_ids, uint32_t start_pos, uint32_t len,
	                          float *last_logits_out) -> int {
		for (uint32_t off = 0u; off < len;) {
			if (is_cancelled()) {
				set_err(err, "rerank cancelled");
				return -ECANCELED;
			}
			const uint32_t n = std::min(chunk_cap, len - off);
			const bool last = (off + n == len);
			const uint32_t p = start_pos + off;
			int rc = reserve_to(p + n - 1u);
			if (rc != 0)
				return rc;
			std::string chunk_err;
			rc = run_score_chunk(seq_ids + off, p, n, nullptr,
			                     (last ? last_logits_out : nullptr), &chunk_err,
			                     nullptr,
			                     /*last_token_only=*/true);
			if (rc != 0) {
				set_err(err, chunk_err.empty() ? "causal rerank forward failed (" +
				                                         std::to_string(rc) + ")"
				                               : chunk_err);
				return rc;
			}
			off += n;
		}
		return 0;
	};

	/* Encode all documents up front so we know whether every document shares the exact same prefix. */
	std::vector<std::vector<int32_t>> prefixes(documents.size());
	std::vector<std::vector<int32_t>> suffixes(documents.size());
	bool shared_prefix_ok = pure_full_attn;
	for (size_t i = 0u; i < documents.size(); i++) {
		int rc = encode_causal_rerank_prompt(eng_.tok_, eng_.cfg_, opts.instruction, query,
		                                     documents[i], max_len, prefixes[i],
		                                     suffixes[i]);
		if (rc != 0 || suffixes[i].empty()) {
			set_err(err, "failed to encode causal rerank prompt");
			return rc != 0 ? rc : -EINVAL;
		}
		rc = validate_ids(prefixes[i]);
		if (rc != 0)
			return rc;
		rc = validate_ids(suffixes[i]);
		if (rc != 0)
			return rc;
		if (prefixes[i].empty() || (i > 0u && prefixes[i] != prefixes[0]))
			shared_prefix_ok = false;
	}

	eval.reset_slot0();
	std::vector<float> last_logits(vocab, 0.0f);
	int rc = 0;

	if (shared_prefix_ok) {
		const uint32_t prefix_len = static_cast<uint32_t>(prefixes[0].size());
		const uint32_t keep_blks = (prefix_len + kKvBlockSize - 1u) >> kKvBlockShift;
		rc = run_causal_seq(prefixes[0].data(), 0u, prefix_len, nullptr);
		for (size_t i = 0u; i < documents.size() && rc == 0; i++) {
			if (i > 0u)
				eval.truncate_slot0(keep_blks);
			const uint32_t slen = static_cast<uint32_t>(suffixes[i].size());
			out.prompt_tokens += static_cast<uint64_t>(prefix_len) + slen;
			rc = run_causal_seq(suffixes[i].data(), prefix_len, slen,
			                    last_logits.data());
			if (rc != 0)
				break;
			const float diff = last_logits[static_cast<size_t>(yes_id)] -
			                   last_logits[static_cast<size_t>(no_id)];
			const float score = opts.raw_scores ? diff : encoder_sigmoid(diff);
			if (!std::isfinite(score)) {
				set_err(err, "non-finite causal rerank score");
				rc = -EIO;
				break;
			}
			out.scores[i] = score;
		}
	} else {
		std::vector<int32_t> full_ids;
		for (size_t i = 0u; i < documents.size() && rc == 0; i++) {
			eval.reset_slot0();
			full_ids.clear();
			full_ids.reserve(prefixes[i].size() + suffixes[i].size());
			full_ids.insert(full_ids.end(), prefixes[i].begin(), prefixes[i].end());
			full_ids.insert(full_ids.end(), suffixes[i].begin(), suffixes[i].end());
			const uint32_t flen = static_cast<uint32_t>(full_ids.size());
			out.prompt_tokens += flen;
			rc = run_causal_seq(full_ids.data(), 0u, flen, last_logits.data());
			if (rc != 0)
				break;
			const float diff = last_logits[static_cast<size_t>(yes_id)] -
			                   last_logits[static_cast<size_t>(no_id)];
			const float score = opts.raw_scores ? diff : encoder_sigmoid(diff);
			if (!std::isfinite(score)) {
				set_err(err, "non-finite causal rerank score");
				rc = -EIO;
				break;
			}
			out.scores[i] = score;
		}
	}

	eval.reset_slot0();
	eng_.refresh_kv_pool_stats();
	return rc;
}

int DualGpuEngine::embed_sequence(const std::vector<int32_t> &ids, EmbedPoolMode pool,
                                  bool l2_normalize, std::vector<float> &out, std::string *err,
                                  const std::vector<int32_t> *token_type_ids)
{
	out.clear();
	if (!primary_ || !exec_) {
		set_err(err, "engine not initialized");
		return -EINVAL;
	}
	return exec_->embed_sequence(ids, pool, l2_normalize, out, err, token_type_ids);
}

int DualGpuEngine::rerank_documents(const std::string &query,
                                    const std::vector<std::string> &documents,
                                    const RerankOptions &opts, RerankResult &out, std::string *err)
{
	out = RerankResult{};
	if (!primary_ || !exec_) {
		set_err(err, "engine not initialized");
		return -EINVAL;
	}
	return exec_->rerank_documents(query, documents, opts, out, err);
}

} /* namespace cinder */
