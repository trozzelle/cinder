/*
 * Cinder Scope: engine/scope_lens.h
 *
 * Logit lens, Jacobian lens (J-lens) loader & transform, lens layer schedules,
 * and lightweight single-file safetensors F32/F16/BF16 I/O for scope artifacts.
 */
#ifndef CINDER_ENGINE_SCOPE_LENS_H
#define CINDER_ENGINE_SCOPE_LENS_H

#include "core/scope_types.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace cinder {
class ComputeBackend;
class JsonValue;
class Tokenizer;
}

namespace cinder::scope {

/*
 * Lightweight single-file safetensors tensor descriptor/buffer (FP32 decoded).
 * Used for scope artifacts (jlens.safetensors, vectors.safetensors) and
 * read-only ~/.metalscope/ imports without coupling to model weight loaders.
 */
struct ScopeTensor {
	std::vector<uint64_t> shape;
	std::vector<float>    data; /* row-major FP32 */
};

int read_scope_safetensors(const std::string &path,
			   std::map<std::string, ScopeTensor> &out_tensors,
			   std::string *err = nullptr);

int write_scope_safetensors(const std::string &path,
			    const std::map<std::string, ScopeTensor> &tensors,
			    std::string *err = nullptr);

/*
 * Lens layer stride schedule (small / medium / large) matching omp-metalscope's
 * /scope/api/lens/layers contract.
 */
struct LensStepSpec {
	std::string           name;
	uint32_t              n = 0u;
	std::vector<uint32_t> layers;
};

std::vector<LensStepSpec> build_lens_steps(uint32_t n_layers);

/*
 * Loaded Jacobian lens: per-layer affine map h'_l = J_l h_l + b_l in d_model space.
 * Sits cleanly between ScopeCapability::collapse_hc_hidden() and
 * ScopeCapability::project_hidden_to_logits().
 */
struct LoadedJlens {
	std::string name;
	std::string path;
	std::string source;
	std::string hf_model;
	uint32_t    n_layers  = 0u;
	uint32_t    d_model   = 0u;
	uint32_t    n_prompts = 0u;
	float       hit10     = -1.0f;

	bool     has_edit_band = false;
	uint32_t edit_band_lo  = 0u;
	uint32_t edit_band_hi  = 0u;

	/* Per-layer weights [n_layers]: each populated entry is [d_model * d_model] row-major. */
	std::vector<std::vector<float>> weights;
	/* Optional per-layer biases [n_layers]: empty or [d_model]. */
	std::vector<std::vector<float>> biases;
	/* 1 if layer l has a fitted Jacobian, 0 otherwise. */
	std::vector<uint8_t>            has_layer;

	bool loaded() const { return n_layers > 0u && d_model > 0u && fitted_layer_count() > 0u; }
	uint32_t fitted_layer_count() const;

	int load_from_dir(const std::string &dir,
			  uint32_t expected_n_layers,
			  uint32_t expected_d_model,
			  std::string *err = nullptr);
};

/*
 * Quantize probability p in (0, 1] to omp-metalscope's log-prob byte:
 * clamp(round(-ln(p) * 20), 0, 254); returns 255 for absent/non-positive p.
 */
uint8_t quantize_prob_byte(float p);

/*
 * Compute numerically stable softmax over finite logits and extract top-10
 * (token_id, prob_byte) pairs into TokenLensRow.
 */
void extract_top10_lens_row(uint32_t layer,
			    const float *logits,
			    uint32_t vocab_size,
			    TokenLensRow &out);

/*
 * Apply layer l's Jacobian map out_d = J_l * in_d + b_l via Accelerate cblas_sgemv
 * (or identity copy if layer l has no fitted Jacobian).
 */
void apply_jlens_row(const LoadedJlens &jlens,
		     uint32_t layer,
		     const float *in_d,
		     float *out_d);

/*
 * Collapse captured lens_hidden rows via ScopeCapability::collapse_hc_hidden(),
 * optionally transform via jlens, project to logits via
 * ScopeCapability::project_hidden_to_logits() in a single batched call, and populate
 * lens_active (and lens_logit when jlens is active).
 */
int compute_step_lens_rows(ComputeBackend &head_backend,
			   uint32_t d_model,
			   uint32_t residual_dim,
			   uint32_t vocab_size,
			   const ScopePlan &plan,
			   const ScopeStepCapture &capture,
			   const LoadedJlens *jlens,
			   std::vector<TokenLensRow> &lens_active,
			   std::vector<TokenLensRow> &lens_logit,
			   bool &lens_is_jlens);

/*
 * Pack TokenLensRow[] into omp-metalscope's deduplicated lens10 wire object:
 *   { "l": [...], "k": k, "i": [...], "w": [...], "c": [...], "p": [...] }
 * Returns true when at least one non-empty lens row was packed.
 */
bool pack_lens10(const std::vector<TokenLensRow> &rows,
		 const Tokenizer &tok,
		 JsonValue &out);

/*
 * Pack TokenLensRow[] top-1 entries into [[layer, token_id, text], ...].
 * Returns true when at least one row has top_k > 0.
 */
bool pack_lens_top1(const std::vector<TokenLensRow> &rows,
		    const Tokenizer &tok,
		    JsonValue &out);

} /* namespace cinder::scope */

#endif /* CINDER_ENGINE_SCOPE_LENS_H */
