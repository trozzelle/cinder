/*
 * Cinder: engine/awq_gptq_safetensors.h
 *
 * Mmap-backed AutoAWQ (gemm / gemv) and AutoGPTQ / GPTQModel (4-bit & 8-bit,
 * symmetric & asymmetric, gptq & gptq_v2, desc_act false & true) safetensors
 * ModelStore composed on top of SafetensorsHfArchive. Exposes quantized linear
 * and MoE weights as zero-copy 2-4 plane WeightFormat::AwqGptq WeightBundles
 * via materialize_bundle().
 */
#ifndef CINDER_ENGINE_AWQ_GPTQ_SAFETENSORS_H
#define CINDER_ENGINE_AWQ_GPTQ_SAFETENSORS_H

#include "model_store.h"
#include "safetensors_hf.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace cinder
{

class AwqGptqSafetensorsStore final : public ModelStore
{
public:
	AwqGptqSafetensorsStore() = default;
	~AwqGptqSafetensorsStore() override;

	AwqGptqSafetensorsStore(const AwqGptqSafetensorsStore &) = delete;
	AwqGptqSafetensorsStore &operator=(const AwqGptqSafetensorsStore &) = delete;

	int open(const std::string &path, std::string *err = nullptr);
	void close();

	bool is_open() const override
	{
		return archive_.is_open();
	}
	size_t file_size() const override
	{
		return archive_.file_size();
	}
	size_t shard_count() const override
	{
		return archive_.shard_count();
	}

	const TensorView *find_tensor(const std::string &name) const override;
	void for_each_tensor(const std::function<void(const std::string &, const TensorView &)> &fn)
		const override;
	void for_each_fingerprint_source(
		const std::function<void(const std::string &, const uint8_t *, size_t)> &fn)
		const override;
	int parse_model_config(ModelConfig &out, std::string *err = nullptr) const override;
	bool has_vision_weights() const override
	{
		return has_vision_;
	}
	int parse_vision_config(VisionConfig &out, std::string *err = nullptr) const override;
	int load_tokenizer(Tokenizer &tok, std::string *err = nullptr) const override;
	int materialize_tensor(const TensorView &tv, std::vector<uint8_t> &scratch,
	                       const uint8_t **out_ptr, size_t *out_nbytes,
	                       std::string *err = nullptr) const override;
	int materialize_bundle(const TensorView &tv,
	                       std::vector<std::vector<uint8_t>> &plane_scratch, WeightBundle &out,
	                       std::string *err = nullptr) const override;

	int materialize_expert_slice(const TensorView &tv, uint32_t expert_id,
	                             std::vector<std::vector<uint8_t>> &plane_scratch,
	                             WeightBundle &out, std::string *err = nullptr) const override;

private:
	enum class TransformKind : uint8_t {
		Direct = 0,         /* raw F32 / F16 / BF16 passthrough */
		AwqGptq = 1,        /* native zero-copy 2-4 plane WeightFormat::AwqGptq */
		NormAddOneF32 = 2,  /* Qwen3.5+ RMSNorm: (1.0f + w) -> F32 */
		NegExpF32 = 3,      /* Qwen3.5+ A_log: -exp(w) -> F32 */
		CastF32 = 4,        /* cast F16/BF16/F32 -> F32 (conv1d / 1D SSM / bias) */
		StackedExperts = 5, /* per-expert experts.{e}.* stacked into 3D [E, ...] */
	};

	struct TensorRecipe {
		TensorView view;
		TransformKind transform = TransformKind::Direct;
		SafetensorsRawTensor primary;
		SafetensorsRawTensor scales;
		SafetensorsRawTensor qzeros;
		SafetensorsRawTensor g_idx;
		std::vector<TensorRecipe> expert_recipes;
	};

	SafetensorsHfArchive archive_;
	std::vector<TensorRecipe> recipes_;
	std::unordered_map<std::string, size_t> recipe_index_;
	bool has_vision_ = false;

	int build_canonical_recipes(std::string *err);
	int materialize_recipe(const TensorRecipe &rec, std::vector<uint8_t> &scratch,
	                       const uint8_t **out_ptr, size_t *out_nbytes, std::string *err) const;
	int materialize_recipe_bundle(const TensorRecipe &rec,
	                              std::vector<std::vector<uint8_t>> &plane_scratch,
	                              WeightBundle &out, std::string *err) const;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_AWQ_GPTQ_SAFETENSORS_H */
