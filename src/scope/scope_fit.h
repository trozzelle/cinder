/*
 * Cinder Scope: engine/scope_fit.h
 *
 * Native C++ / Accelerate offline fitting and calibration algorithms:
 *   - Bundled default prose/code/dialogue corpus & file/directory window loader
 *   - Constant-memory FP64 Gram accumulator & Cholesky ridge J-lens solver
 *     with resumable binary checkpoints (resume.gram.bin)
 *   - Held-out J-lens hit@10 evaluation & optimal edit-band selection
 *   - Concept mean-diff harvesting, reader-layer log-odds sweep, generation
 *     edge ladder, and GrammarConstraint-graded multi-turn calibration
 */
#ifndef CINDER_ENGINE_SCOPE_FIT_H
#define CINDER_ENGINE_SCOPE_FIT_H

#include "runtime/scheduler/scheduler.h"
#include "scope/store/scope_lens.h"
#include "core/scope_types.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace cinder {
class Tokenizer;
}

namespace cinder::scope {

/* Exact calibration.json schema version expected by omp-metalscope. */
static constexpr int kCalibrationVersion = 4;

/* -------------------------------------------------------------------------- */
/* Corpus & Text Window Loading                                               */
/* -------------------------------------------------------------------------- */

const std::vector<std::string> &default_jlens_corpus();

/*
 * Tokenize `path_or_empty` (empty => default bundled corpus, else `.txt` file
 * or directory of `.txt`/`.md` files) into non-overlapping token windows of up
 * to `window_tokens` tokens (capped by `max_windows`, 0 = unlimited).
 * Sets `kind_out` to "default", "txt", or "dir", and `corpus_hash_out` to a
 * deterministic 64-bit fingerprint for checkpoint resume compatibility.
 */
int load_corpus_windows(const std::string &path_or_empty,
			const Tokenizer &tok,
			uint32_t window_tokens,
			uint32_t max_windows,
			std::vector<std::vector<int32_t>> &windows_out,
			std::string &kind_out,
			uint64_t &corpus_hash_out,
			std::string *err = nullptr);

/*
 * Tokenize `path_or_empty` and split into strictly disjoint `train_windows_out`
 * and `heldout_windows_out` (reserving a held-out tail slice even when total
 * tokens fit within a single `window_tokens` window so held-out eval never
 * leaks training tokens).
 */
int load_corpus_train_heldout_windows(const std::string &path_or_empty,
				      const Tokenizer &tok,
				      uint32_t window_tokens,
				      std::vector<std::vector<int32_t>> &train_windows_out,
				      std::vector<std::vector<int32_t>> &heldout_windows_out,
				      std::string &kind_out,
				      uint64_t &corpus_hash_out,
				      std::string *err = nullptr);

/* -------------------------------------------------------------------------- */
/* FP64 Gram Accumulator & Cholesky Ridge J-Lens Solver                       */
/* -------------------------------------------------------------------------- */

class JlensGramAccumulator {
public:
	int init(uint32_t n_layers, uint32_t d_model, uint64_t corpus_hash);

	bool     initialized() const { return n_layers_ > 0u && d_model_ > 0u; }
	uint32_t n_layers() const { return n_layers_; }
	uint32_t d_model() const { return d_model_; }
	uint64_t corpus_hash() const { return corpus_hash_; }
	uint64_t total_tokens() const { return total_tokens_; }

	/*
	 * Accumulate a batch of `n_tokens` token hidden states:
	 *   - `layer_hidden_t_l_d`: `[n_tokens, n_layers, d_model]` FP32
	 *   - `target_y_t_d`: `[n_tokens, d_model]` FP32 (typically final layer hidden)
	 * Updates G_l += X_l^T X_l (upper triangle) and C_l += X_l^T Y in FP64.
	 */
	int add_batch(const float *layer_hidden_t_l_d,
		      const float *target_y_t_d,
		      uint32_t n_tokens,
		      std::string *err = nullptr);

	/*
	 * Solve (G_l + lambda * I) J_l^T = C_l for each layer l in [0, n_layers)
	 * via LAPACK Cholesky (dpotrf_/dpotrs_), automatically escalating lambda on
	 * near-singular Gram matrices. Stores row-major [d_model, d_model] FP32
	 * tensors under `"J_" + std::to_string(l)`.
	 */
	int solve_ridge(double base_lambda,
			std::map<std::string, ScopeTensor> &out_tensors,
			std::string *err = nullptr) const;

	/* Atomic binary checkpoint save/load (`resume.gram.bin`). */
	int save_checkpoint(const std::string &path,
			    uint32_t windows_done,
			    std::string *err = nullptr) const;
	int load_checkpoint(const std::string &path,
			    uint32_t expected_n_layers,
			    uint32_t expected_d_model,
			    uint64_t expected_corpus_hash,
			    uint32_t &windows_done_out,
			    std::string *err = nullptr);

	/* Peek windows_done from an existing checkpoint without loading Gram arrays. */
	static bool peek_checkpoint_windows(const std::string &path,
					    uint32_t expected_n_layers,
					    uint32_t expected_d_model,
					    uint64_t expected_corpus_hash,
					    uint32_t &windows_done_out);

private:
	uint32_t            n_layers_     = 0u;
	uint32_t            d_model_      = 0u;
	uint64_t            corpus_hash_  = 0u;
	uint64_t            total_tokens_ = 0u;
	std::vector<double> gram_;  /* [n_layers * d_model * d_model] symmetric (upper populated) */
	std::vector<double> cross_; /* [n_layers * d_model * d_model] row-major X_l^T Y */
};

struct JlensEvalMetrics {
	float              hit10        = 0.0f;
	float              logit_hit10  = 0.0f;
	bool               has_compared = false;
	std::string        compared_lens;
	float              compared_hit10 = 0.0f;
	uint32_t           edit_band_lo = 0u;
	uint32_t           edit_band_hi = 0u;
	std::vector<float> layer_hit10;
	std::vector<float> layer_logit_hit10;
};

/*
 * Evaluate held-out top-10 agreement with the final-layer top-1 prediction
 * across `heldout_windows` for fitted `jlens_tensors`, raw logit lens, and
 * optional `prev_lens`, and pick the contiguous `edit_band` `[lo, hi]`.
 */
int evaluate_jlens_hit10(DualGpuEngine &eng,
			 const std::map<std::string, ScopeTensor> &jlens_tensors,
			 const std::vector<std::vector<int32_t>> &heldout_windows,
			 const LoadedJlens *prev_lens,
			 uint32_t stride,
			 JlensEvalMetrics &out,
			 std::atomic<bool> *cancel_flag = nullptr,
			 std::string *err = nullptr);

/* -------------------------------------------------------------------------- */
/* Concept Learning & Calibration Primitives                                  */
/* -------------------------------------------------------------------------- */

struct ContrastivePair {
	std::string prompt;
	std::string positive;
	std::string neutral;
};

struct ConceptCorpus {
	std::string                  description;
	std::string                  author_note;
	std::vector<ContrastivePair> pairs;
};

/*
 * Load contrastive pairs from a JSON file (`{ "pairs": [{ "prompt", "positive", "neutral" }] }`)
 * or a directory containing `corpus.json` / `.json` / `.txt` files.
 */
int load_concept_corpus(const std::string &path,
			ConceptCorpus &out,
			std::string *err = nullptr);

std::string serialize_concept_corpus_json(const ConceptCorpus &corpus);

/*
 * Harvest positive vs. neutral answer-token residuals across `pairs`, returning:
 *   - normalized difference-of-means direction `"layer_<l>"` [d_model]
 *   - `"layer_norms"` [n_depth] mean residual L2 norms
 */
int harvest_concept_vectors(DualGpuEngine &eng,
			    const std::vector<ContrastivePair> &pairs,
			    std::map<std::string, ScopeTensor> &out_tensors,
			    std::atomic<bool> *cancel_flag = nullptr,
			    const std::function<void(uint32_t done, uint32_t total)> &on_progress = nullptr,
			    std::string *err = nullptr);

struct ConceptReaderSweepResult {
	bool     steerable = false;
	uint32_t layer     = 0u;
	float    strength  = 0.5f;
	float    concept_score = 0.0f;
	float    control_score = 0.0f;
	std::string reason;
};

/*
 * Sweep candidate layers with teacher-forced `score_sequence` on held-out
 * pairs (positive vs. neutral) to select the best steering layer and check
 * whether the concept produces a measurable log-odds margin.
 */
int sweep_concept_reader_layer(DualGpuEngine &eng,
			       const std::map<std::string, ScopeTensor> &vectors,
			       const std::vector<ContrastivePair> &pairs,
			       ConceptReaderSweepResult &out,
			       std::atomic<bool> *cancel_flag = nullptr,
			       const std::function<void(uint32_t done, uint32_t total)> &on_progress = nullptr,
			       std::string *err = nullptr);

using InternalGenerateFn = std::function<int(const GenerateRequest &req,
					     std::string &text_out,
					     std::string *err)>;

/*
 * Run short steered rollouts at ascending doses to find the highest coherent
 * dose (`edge_out`) before repetition/collapse.
 */
int probe_concept_generation_edge(const DualGpuEngine &eng,
				  const std::map<std::string, ScopeTensor> &vectors,
				  uint32_t layer,
				  const InternalGenerateFn &gen_fn,
				  float &edge_out,
				  std::atomic<bool> *cancel_flag = nullptr,
				  const std::function<void(uint32_t done, uint32_t total)> &on_progress = nullptr,
				  std::string *err = nullptr);

struct CalibrationDoseSummary {
	float    dose         = 0.0f;
	uint32_t good         = 0u;
	uint32_t turns        = 0u;
	float    style        = 0.0f;
	float    coherence    = 0.0f;
	bool     has_grade    = false;
	uint32_t runaway      = 0u;
	float    runaway_mult = 0.0f;
};

struct ConceptCalibrationResult {
	uint32_t                            layer           = 0u;
	float                               default_dose    = 0.0f;
	uint32_t                            good            = 0u;
	uint32_t                            turns           = 0u;
	uint32_t                            plain           = 0u;
	float                               plain_style     = 0.0f;
	float                               plain_coherence = 0.0f;
	std::vector<CalibrationDoseSummary> strengths;
	std::string                         calibration_json;
	std::string                         chats_json;
};

/*
 * Run standardized multi-turn conversations across a dose grid below `edge`,
 * flag runaway replies, blind-grade each non-runaway reply using Cinder's
 * GrammarConstraint JSON schema `{ "style": 0..3, "coherence": 0..3, "useful": bool }`,
 * and produce `calibration.json` (version 4) + `chats.json`.
 */
int run_concept_calibration(const DualGpuEngine &eng,
			    const std::string &concept_name,
			    const std::string &description,
			    const std::map<std::string, ScopeTensor> &vectors,
			    uint32_t layer,
			    float edge,
			    const InternalGenerateFn &gen_fn,
			    ConceptCalibrationResult &out,
			    std::atomic<bool> *cancel_flag = nullptr,
			    const std::function<void(uint32_t done, uint32_t total)> &on_progress = nullptr,
			    std::string *err = nullptr);

/*
 * Synthesize contrastive pairs using `gen_fn` constrained by a JSON array
 * schema when no stored/supplied corpus exists.
 */
int synthesize_concept_corpus(const DualGpuEngine &eng,
			      const std::string &concept_name,
			      const std::string &description,
			      uint32_t n_pairs,
			      const InternalGenerateFn &gen_fn,
			      ConceptCorpus &out,
			      std::atomic<bool> *cancel_flag = nullptr,
			      std::string *err = nullptr);

} /* namespace cinder::scope */

#endif /* CINDER_ENGINE_SCOPE_FIT_H */
