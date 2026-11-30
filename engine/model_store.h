/*
 * Cinder Stage 2b.3a: engine/model_store.h
 *
 * Read-only weight and metadata seam shared across GgufFile (GGUF v2/v3)
 * and MlxSafetensorsStore (MLX Affine safetensors directories/shards).
 */
#ifndef CINDER_ENGINE_MODEL_STORE_H
#define CINDER_ENGINE_MODEL_STORE_H

#include "model_config.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace cinder {

class Tokenizer;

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
	virtual int load_tokenizer(Tokenizer &tok, std::string *err = nullptr) const = 0;

	/*
	 * Obtain contiguous raw bytes matching tv.type and tv.dims for GPU upload or
	 * CPU read. For zero-copy mmap tensors (all GGUF tensors and contiguous
	 * unquantized MLX tensors), sets *out_ptr = tv.data and *out_nbytes = tv.nbytes
	 * without modifying scratch. For transformed/repacked MLX tensors (interleaved
	 * MLX affine blocks, +1.0 zero-centered RMSNorm, -exp(A_log), conv1d transpose,
	 * or per-expert MoE slices), writes into scratch and points *out_ptr to it.
	 */
	virtual int materialize_tensor(const TensorView &tv,
				       std::vector<uint8_t> &scratch,
				       const uint8_t **out_ptr,
				       size_t *out_nbytes,
				       std::string *err = nullptr) const = 0;
};

/*
 * Auto-detects GGUF file vs MLX safetensors directory/file and opens the
 * matching ModelStore adapter.
 */
int open_model_store(const std::string &path,
		     std::unique_ptr<ModelStore> &out,
		     std::string *err = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_MODEL_STORE_H */
