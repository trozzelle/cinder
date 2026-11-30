/*
 * Cinder Stage 2b.3a: engine/mlx_safetensors.h
 *
 * Zero-dependency mmap-backed single- and multi-shard MLX Affine safetensors
 * reader implementing ModelStore for Llama, Qwen2, Qwen3, Qwen3.5/3.6 (dense
 * + MoE), and Qwen3.8-Flash-Next (qwen4exp) checkpoints.
 */
#ifndef CINDER_ENGINE_MLX_SAFETENSORS_H
#define CINDER_ENGINE_MLX_SAFETENSORS_H

#include "json.h"
#include "model_store.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace cinder {

class MlxSafetensorsStore : public ModelStore {
public:
	MlxSafetensorsStore() = default;
	~MlxSafetensorsStore() override;

	MlxSafetensorsStore(const MlxSafetensorsStore &) = delete;
	MlxSafetensorsStore &operator=(const MlxSafetensorsStore &) = delete;

	/*
	 * Open an MLX checkpoint directory (containing config.json + *.safetensors
	 * or model.safetensors.index.json) or a single .safetensors file inside it.
	 */
	int  open(const std::string &path, std::string *err = nullptr);
	void close();

	bool   is_open() const override { return !shards_.empty(); }
	size_t file_size() const override { return total_file_size_; }
	size_t shard_count() const override { return shards_.size(); }

	const TensorView *find_tensor(const std::string &name) const override;
	void for_each_tensor(
		const std::function<void(const std::string &, const TensorView &)> &fn) const override;
	int parse_model_config(ModelConfig &out, std::string *err = nullptr) const override;
	int load_tokenizer(Tokenizer &tok, std::string *err = nullptr) const override;

	int materialize_tensor(const TensorView &tv,
			       std::vector<uint8_t> &scratch,
			       const uint8_t **out_ptr,
			       size_t *out_nbytes,
			       std::string *err = nullptr) const override;

private:
	enum class RawDtype : uint8_t {
		Unknown = 0,
		F32     = 1,
		F16     = 2,
		BF16    = 3,
		U32     = 4,
		I32     = 5,
		U8      = 6,
	};

	enum class TransformKind : uint8_t {
		Direct         = 0, /* zero-copy mmap view */
		MlxAffine      = 1, /* interleave (weight, scales, biases) -> MLX_Q{4,8}_G{32,64,128} */
		NormAddOneF32  = 2, /* F32(x) + 1.0f for zero-centered Qwen3.5+ RMSNorm */
		NegExpF32      = 3, /* -expf(F32(x)) for linear_attn.A_log -> ssm_a */
		CastF32        = 4, /* F16/BF16 -> F32 (e.g. dt_bias, ssm_norm, conv1d) */
		StackedExperts = 5, /* per-expert experts.{e}.* stacked into 3D [in, out, E] */
	};

	struct ShardMapping {
		int      fd     = -1;
		uint8_t *mapped = nullptr;
		size_t   size   = 0;
	};

	struct RawTensor {
		std::string           raw_name;
		RawDtype              dtype   = RawDtype::Unknown;
		std::vector<uint64_t> shape;
		const uint8_t        *data    = nullptr;
		size_t                nbytes  = 0;
	};

	struct TensorRecipe {
		TensorView             view;
		TransformKind          transform = TransformKind::Direct;
		RawTensor              primary;
		RawTensor              scales;
		RawTensor              biases;
		uint32_t               bits       = 0;
		uint32_t               group_size = 0;
		std::vector<TensorRecipe> expert_recipes; /* when transform == StackedExperts */
	};

	std::string                                    dir_path_;
	std::vector<ShardMapping>                      shards_;
	size_t                                         total_file_size_ = 0;
	JsonValue                                      config_json_;
	ModelConfig                                    cfg_;
	std::unordered_map<std::string, RawTensor>     raw_tensors_;
	std::vector<TensorRecipe>                      recipes_;
	std::unordered_map<std::string, size_t>        recipe_index_;

	int open_shard(const std::string &file_path, std::string *err);
	int build_config_from_json(std::string *err);
	int build_canonical_recipes(std::string *err);
	int materialize_recipe(const TensorRecipe &rec,
			       std::vector<uint8_t> &scratch,
			       const uint8_t **out_ptr,
			       size_t *out_nbytes,
			       std::string *err) const;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_MLX_SAFETENSORS_H */
