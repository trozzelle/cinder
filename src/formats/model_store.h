/*
 * Cinder Stage 2b.3a: engine/model_store.h
 *
 * Read-only weight and metadata seam shared across GgufFile (GGUF v2/v3)
 * and MlxSafetensorsStore (MLX Affine safetensors directories/shards).
 */
#ifndef CINDER_ENGINE_MODEL_STORE_H
#define CINDER_ENGINE_MODEL_STORE_H

#include "core/model_config.h"
#include "core/vision_config.h"

#include <cerrno>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace cinder {

class GgufFile;

struct TokenizerSource {
	enum class Kind : uint8_t {
		None = 0,  /* no-op / synthetic test store with no tokenizer */
		Gguf = 1,  /* embedded GGUF vocabulary (gguf != nullptr) */
		HfDir = 2, /* HuggingFace directory with tokenizer.json / tokenizer_config.json */
	};
	Kind kind = Kind::None;
	const GgufFile *gguf = nullptr; /* non-owning, valid while ModelStore remains open */
	std::string dir_path;
};

enum class ModelStoreOpenMode : uint8_t {
	Full     = 0, /* verify payload integrity; weights accessible */
	/*
	 * Config/tensor-shape probe (footprint, fit planning). Stores may skip payload hashing;
	 * materialize_tensor()/materialize_bundle() return -EPERM and fingerprint sources are empty.
	 */
	Metadata = 1,
};

class ModelStore {
public:
	virtual ~ModelStore() = default;

	virtual bool   is_open() const = 0;
	virtual size_t file_size() const = 0;
	virtual size_t shard_count() const = 0;

	virtual const TensorView *find_tensor(const std::string &name) const = 0;
	virtual void for_each_tensor(
		const std::function<void(const std::string &, const TensorView &)> &fn) const = 0;
	virtual int parse_model_config(ModelConfig &out, std::string *err = nullptr) const = 0;
	virtual int resolve_tokenizer_source(TokenizerSource &out, std::string *err = nullptr) const
	{
		(void)out;
		if (err)
			*err = "model store does not provide a tokenizer";
		return -ENOTSUP;
	}
	virtual bool has_vision_weights() const { return false; }
	virtual int  parse_vision_config(VisionConfig &out, std::string *err = nullptr) const
	{
		(void)out;
		if (err)
			*err = "model store does not contain a vision encoder";
		return -ENOTSUP;
	}

	/*
	 * Obtain contiguous raw bytes matching tv.type and tv.dims for 1-plane
	 * tensors (GGUF tensors, unquantized safetensors, and F32 scalar/norm
	 * transforms). Prefer materialize_bundle() for quantized weights so
	 * multi-plane formats (e.g. native 3-plane MLX Affine) remain zero-copy.
	 */
	virtual int materialize_tensor(const TensorView &tv,
				       std::vector<uint8_t> &scratch,
				       const uint8_t **out_ptr,
				       size_t *out_nbytes,
				       std::string *err = nullptr) const = 0;

	/*
	 * Obtain a format-tagged WeightBundle (1..kMaxWeightPlanes) for GPU upload
	 * or CPU execution. Zero-copy formats leave plane_scratch empty and point
	 * directly into mmap-backed storage. Default implementation wraps
	 * materialize_tensor() as a 1-plane WeightFormat::GgmlBlock bundle.
	 */
	virtual int materialize_bundle(const TensorView &tv,
				       std::vector<std::vector<uint8_t>> &plane_scratch,
				       WeightBundle &out,
				       std::string *err = nullptr) const;

	/*
	 * Materialize a single expert [expert_id, expert_id + 1) of a 3D MoE tensor
	 * into a 1-expert WeightBundle. Zero-copy formats (GGUF, packed 3D safetensors)
	 * slice directly into mmap; per-expert safetensors stores override this to read
	 * only expert_id without copying all E experts into plane_scratch.
	 */
	virtual int materialize_expert_slice(const TensorView &tv, uint32_t expert_id,
	                                     std::vector<std::vector<uint8_t>> &plane_scratch,
	                                     WeightBundle &out, std::string *err = nullptr) const;

	/*
	 * Visit underlying mmap-backed storage tensors/planes for content
	 * fingerprinting without materializing stacked or transformed weights
	 * into host scratch. Default implementation iterates canonical tensors
	 * via for_each_tensor() and reads plane 0 via materialize_bundle().
	 */
	virtual void for_each_fingerprint_source(
		const std::function<void(const std::string &, const uint8_t *, size_t)> &fn) const;
};

/*
 * Returns false if `req` carries explicit dimensions or a pre-sliced bundle
 * that disagree with the canonical `stored` view owned by a recipe store.
 * Guards recipe-backed stores against callers passing a sliced TensorView
 * (still carrying the parent's `name`) back into materialize_bundle().
 */
inline bool tensor_view_shape_matches(const TensorView &req, const TensorView &stored)
{
	if (req.ndims == 0u)
		return true;
	if (req.ndims != stored.ndims)
		return false;
	for (uint32_t d = 0u; d < req.ndims && d < 4u; d++) {
		if (req.dims[d] != stored.dims[d])
			return false;
	}
	if (req.bundle.n_planes > 0u && stored.bundle.n_planes > 0u) {
		uint32_t np = req.bundle.n_planes;
		if (stored.bundle.n_planes < np)
			np = stored.bundle.n_planes;
		if (np > kMaxWeightPlanes)
			np = kMaxWeightPlanes;
		for (uint32_t p = 0u; p < np; p++) {
			if (req.bundle.planes[p].tile_row_phase !=
			    stored.bundle.planes[p].tile_row_phase)
				return false;
		}
	}
	return true;
}

/*
 * Auto-detects checkpoint container and quantization format (GGUF magic vs.
 * safetensors config.json / quantization_config.json) and opens the matching
 * ModelStore adapter (GGUF, MLX Affine, FP8, or EXL3). Returns -ENOTSUP for
 * recognized but unsupported safetensors quantization methods (e.g., exl2, awq, gptq).
 */
int open_model_store(const std::string &path,
		     std::unique_ptr<ModelStore> &out,
		     std::string *err = nullptr,
		     ModelStoreOpenMode mode = ModelStoreOpenMode::Full);

} /* namespace cinder */

#endif /* CINDER_ENGINE_MODEL_STORE_H */
