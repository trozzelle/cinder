/*
 * Cinder: engine/encoder_model.h
 *
 * Backend-agnostic contracts for dedicated embedding models, bidirectional
 * transformer encoders (BERT, XLM-RoBERTa / BGE-M3, ModernBERT,
 * EmbeddingGemma), cross-encoder rerankers, and causal yes/no rerankers
 * (Qwen3-Reranker).
 *
 * Pure zero-GPU module shared by ModelStore, ModelWeightManifest, ModelFit,
 * DualGpuEngine, and CinderServer.
 */
#ifndef CINDER_ENGINE_ENCODER_MODEL_H
#define CINDER_ENGINE_ENCODER_MODEL_H

#include "model_config.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cinder
{

class JsonValue;
class ModelStore;
class Tokenizer;

const char *model_task_name(ModelTask t);
const char *embed_pool_mode_name(EmbedPoolMode m);

/* True for HF model_type strings handled as bidirectional encoders. */
bool encoder_hf_model_type_supported(const std::string &mtype);

/*
 * Parse BERT, XLM-RoBERTa / RoBERTa, ModernBERT, or bidirectional Gemma 3
 * (EmbeddingGemma) config.json into ModelConfig, and enrich Qwen3 checkpoints
 * with embedding/reranker defaults when detected.
 */
int encoder_parse_hf_config(const JsonValue &root, const JsonValue *tc, ModelConfig &cfg,
                            std::string *err = nullptr);

/*
 * Parse optional SentenceTransformers modules.json / 1_Pooling/config.json /
 * Dense module configs from an HF checkpoint directory and populate
 * cfg.encoder.{default_pool, normalize_embeddings, st_dense_layers}.
 * Also returns relative safetensors paths for any Dense modules found.
 */
struct StDenseModuleFile {
	uint32_t index = 0u;
	std::string rel_path; /* e.g. "2_Dense/model.safetensors" */
	StDenseLayerSpec spec;
};

void encoder_discover_st_modules(const std::string &dir_path, ModelConfig &cfg,
                                 std::vector<StDenseModuleFile> *out_dense_files = nullptr);

/*
 * Post-load reconciliation after all canonical tensors are indexed by a
 * ModelStore (both HF safetensors and GGUF). Resolves headless embedding vs
 * cross-encoder vs causal rerank task, classifier head kind, and optional
 * embedding tables.
 */
void encoder_reconcile_post_load(ModelConfig &cfg, bool has_output_weight, bool has_cls_pooler,
                                 bool has_cls_norm, bool has_cls_output, uint32_t cls_num_labels,
                                 bool has_pos_embd, bool has_token_type_embd, bool has_embd_norm);

/*
 * Symmetric bidirectional sliding-window radius for `layer`:
 *   - 0: full bidirectional attention [0, N)
 *   - > 0: query q attends to keys k with |q - k| <= radius
 *          (ModernBERT & EmbeddingGemma: sliding_window / 2).
 */
uint32_t encoder_swa_radius(const ModelConfig &cfg, uint32_t layer);

/* Effective embedding output dimension after any SentenceTransformers Dense stack. */
uint32_t encoder_output_dim(const ModelConfig &cfg);

/* Resolve EmbedPoolMode::Auto to a concrete pooling mode. */
EmbedPoolMode encoder_resolve_pool_mode(const ModelConfig &cfg, EmbedPoolMode requested);

/* Exact FP32 scalar math helpers shared by CPU reference and host heads. */
float encoder_gelu_exact(float x);
float encoder_gelu_tanh(float x);
float encoder_sigmoid(float x);

/* Pool [n_tokens, d_model] hidden rows into a single [d_model] vector. */
int encoder_pool_hidden(const float *hidden_rows, uint32_t n_tokens, uint32_t d_model,
                        EmbedPoolMode mode, std::vector<float> &out);

/* L2-normalize a vector in place (no-op if norm == 0 or non-finite). */
void encoder_l2_normalize(std::vector<float> &v);

struct EncoderLinearF32 {
	uint32_t in_dim = 0u;
	uint32_t out_dim = 0u;
	std::vector<float> weight; /* [out_dim, in_dim] row-major */
	std::vector<float> bias;   /* [out_dim] or empty */
	bool valid() const
	{
		return in_dim > 0u && out_dim > 0u &&
		       weight.size() == static_cast<size_t>(in_dim) * out_dim;
	}
};

struct EncoderHeadWeights {
	std::vector<EncoderLinearF32> st_dense;
	EncoderLinearF32 cls_pooler;
	std::vector<float> cls_norm_w;
	std::vector<float> cls_norm_b;
	EncoderLinearF32 cls_output;
};

/* Load optional SentenceTransformers Dense and cross-encoder classification heads into FP32 host matrices. */
int encoder_load_head_weights(const ModelStore &store, const ModelConfig &cfg,
                              EncoderHeadWeights &out, std::string *err = nullptr);

/* Apply optional SentenceTransformers Dense projection stack (no-op copy if empty). */
int encoder_apply_st_dense(const EncoderHeadWeights &hw, const ModelConfig &cfg,
                           const std::vector<float> &in, std::vector<float> &out,
                           std::string *err = nullptr);

/* Apply cross-encoder classification head to a pooled [d_model] vector. */
int encoder_apply_classifier_head(const EncoderHeadWeights &hw, const ModelConfig &cfg,
                                  const std::vector<float> &pooled, bool raw_score,
                                  float &out_score, std::string *err = nullptr);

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

#endif /* CINDER_ENGINE_ENCODER_MODEL_H */
