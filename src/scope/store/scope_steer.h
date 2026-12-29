/*
 * Cinder Scope: engine/scope_steer.h
 *
 * Activation steering & single-token word-edit header parsing, orthonormal
 * removal projection, matched random controls, J-lens word-vector synthesis,
 * and ScopePlan steering compiler.
 */
#ifndef CINDER_ENGINE_SCOPE_STEER_H
#define CINDER_ENGINE_SCOPE_STEER_H

#include "scope/store/scope_lens.h"
#include "core/scope_types.h"

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cinder::scope {

class ScopeStore;

inline constexpr size_t kMaxSteerClauses = 8u;

struct SteerClause {
	enum class Kind : uint8_t {
		Add    = 0, /* <name>@<dose>/<layer> (or <name>@<dose> L<layer>) */
		Random = 1, /* random~<name>@<dose>/<layer> */
		Remove = 2, /* remove~<name>/<band_lo>-<band_hi> */
	};

	Kind        kind    = Kind::Add;
	std::string name;
	float       dose    = 0.0f;
	uint32_t    layer   = 0u;
	uint32_t    band_lo = 0u;
	uint32_t    band_hi = 0u;
};

struct ParsedSteerSpec {
	std::vector<SteerClause> clauses;
	std::string              canonical_label;
};

struct ParsedEditHeader {
	std::string     rid;
	uint32_t        at = 0u;
	ParsedSteerSpec steer;
};

/*
 * Parse X-Scope-Steer wire syntax (`+`-joined clauses, max 8):
 *   - `<name>@<dose>/<layer>` or `<name>@<dose> L<layer>`
 *   - `random~<name>@<dose>/<layer>`
 *   - `remove~<name>/<lo>-<hi>` (or `remove~<name>/<layer>`)
 * Empty/whitespace-only string parses to 0 clauses (explicit no-steer).
 */
int parse_steer_header(std::string_view spec,
		       ParsedSteerSpec &out,
		       std::string *err = nullptr);

/*
 * Parse X-Scope-Edit wire syntax: `<rid>@<at> <steer>`.
 * Requires non-empty `<rid>`, non-negative integer `<at>`, and at least 1 valid steer clause.
 */
int parse_edit_header(std::string_view spec,
		      ParsedEditHeader &out,
		      std::string *err = nullptr);

/*
 * Modified Gram-Schmidt orthonormalization (FP64 internal precision) of `basis`.
 * Removes malformed, non-finite, or collinear (< 1e-6 residual norm) vectors.
 */
void orthonormalize_remove_basis(std::vector<std::vector<float>> &basis,
				 uint32_t d_model);

/*
 * Deterministic 64-bit FNV-1a signature for KV/prefix cache isolation.
 * Returns 0 iff `ops.empty() && !disable_lookup`; guaranteed non-zero otherwise.
 */
uint64_t compute_steer_signature(const std::vector<SteerOp> &ops,
				 bool disable_lookup);

/*
 * Deterministic unit-norm Gaussian random direction seeded from (name, layer, d_model)
 * for `random~<name>@<dose>/<layer>` matched controls.
 */
void make_random_control_vec(const std::string &name,
			     uint32_t layer,
			     uint32_t d_model,
			     std::vector<float> &unit_out);

/*
 * Synthesize unit-norm residual-space word vectors across the active J-lens edit band:
 *   g = (output_norm_w ? output_norm_w * lm_head_row : lm_head_row)
 *   v_l = normalize(J_l^T * g)   for l in [edit_band_lo, edit_band_hi]
 * Populates `out_tensors["layer_<l>"]` with shape [d_model].
 */
int synthesize_word_vectors(const LoadedJlens &jlens,
			    const float *lm_head_row,
			    const float *output_norm_w,
			    uint32_t d_model,
			    std::map<std::string, ScopeTensor> &out_tensors,
			    std::pair<uint32_t, uint32_t> &out_band,
			    std::string *err = nullptr);

/*
 * Resolve parsed steer clauses against `ScopeStore` into sorted, merged,
 * orthonormalized `SteerOp`s ready for `ScopePlan::steer_ops`.
 * Returns -ENOENT if a referenced concept/word vector is missing, -EINVAL on bad layer/shape.
 */
int compile_steer_spec(const ScopeStore &store,
		       const std::string &model_or_ckpt,
		       uint32_t n_layers,
		       uint32_t d_model,
		       const ParsedSteerSpec &spec,
		       int64_t only_at_pos,
		       std::vector<SteerOp> &out_ops,
		       std::string *err = nullptr);

} /* namespace cinder::scope */

#endif /* CINDER_ENGINE_SCOPE_STEER_H */
