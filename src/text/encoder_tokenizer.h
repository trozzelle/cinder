/*
 * Cinder: engine/encoder_tokenizer.h
 *
 * Tokenizer framing helpers for dedicated embedding models, cross-encoder
 * rerankers, and causal yes/no rerankers (Qwen3-Reranker).
 */
#ifndef CINDER_ENGINE_ENCODER_TOKENIZER_H
#define CINDER_ENGINE_ENCODER_TOKENIZER_H

#include "core/model_config.h"
#include "text/tokenizer.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cinder
{

/* Frame a single text input for embedding according to model conventions. */
int encode_embedding_sequence(const Tokenizer &tok, const ModelConfig &cfg, const std::string &text,
                              uint32_t max_len, std::vector<int32_t> &out_ids,
                              std::vector<int32_t> &out_type_ids, bool truncate = false);

/* Frame a (query, document) pair for cross-encoder reranking with query-preserving truncation. */
int encode_rerank_pair(const Tokenizer &tok, const ModelConfig &cfg, const std::string &query,
                       const std::string &doc, uint32_t max_len, std::vector<int32_t> &out_ids,
                       std::vector<int32_t> &out_type_ids);

/*
 * Frame a (instruction, query, document) tuple for causal yes/no rerankers (Qwen3-Reranker),
 * split into a query-invariant prefix (reusable in KV cache across documents) and document suffix.
 */
int encode_causal_rerank_prompt(const Tokenizer &tok, const ModelConfig &cfg,
                                const std::string &instruction, const std::string &query,
                                const std::string &doc, uint32_t max_len,
                                std::vector<int32_t> &out_prefix_ids,
                                std::vector<int32_t> &out_suffix_ids);

/* Resolve positive ("yes") and negative ("no") token IDs for causal reranking. */
bool encoder_resolve_yes_no_tokens(const Tokenizer &tok, int32_t &yes_id, int32_t &no_id);

} /* namespace cinder */

#endif /* CINDER_ENGINE_ENCODER_TOKENIZER_H */
