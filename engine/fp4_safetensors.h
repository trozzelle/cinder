/*
 * Cinder: engine/fp4_safetensors.h
 *
 * Mmap-backed ModelOpt/Hugging Face NVFP4 (block-16 F8E4M3 + F32 scales) and
 * OCP MXFP4 (block-32 U8 E8M0) safetensors ModelStore composed on top of
 * SafetensorsHfArchive. Exposes FP4 quantized weights as native zero-copy
 * 2-4 plane WeightFormat::Fp4 WeightBundles via materialize_bundle().
 */
#ifndef CINDER_ENGINE_FP4_SAFETENSORS_H
#define CINDER_ENGINE_FP4_SAFETENSORS_H

#include "model_store.h"
#include "safetensors_hf.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace cinder {

class Fp4SafetensorsStore final : public ModelStore {
public:
	Fp4SafetensorsStore() = default;
	~Fp4SafetensorsStore() override;

	Fp4SafetensorsStore(const Fp4SafetensorsStore &) = delete;
	Fp4SafetensorsStore &operator=(const Fp4SafetensorsStore &) = delete;

	int  open(const std::string &path, std::string *err = nullptr);
	void close();

	bool   is_open() const override { return archive_.is_open(); }
	size_t file_size() const override { return archive_.file_size(); }
	size_t shard_count() const override { return archive_.shard_count(); }

	const TensorView *find_tensor(const std::string &name) const override;
	void for_each_tensor(
		const std::function<void(const std::string &, const TensorView &)> &fn) const override;
	int parse_model_config(ModelConfig &out, std::string *err = nullptr) const override;
	int load_tokenizer(Tokenizer &tok, std::string *err = nullptr) const override;
	bool has_vision_weights() const override { return has_vision_; }
	int  parse_vision_config(VisionConfig &out, std::string *err = nullptr) const override;

	int materialize_tensor(const TensorView &tv,
			       std::vector<uint8_t> &scratch,
			       const uint8_t **out_ptr,
			       size_t *out_nbytes,
			       std::string *err = nullptr) const override;

	int materialize_bundle(const TensorView &tv,
			       std::vector<std::vector<uint8_t>> &plane_scratch,
			       WeightBundle &out,
			       std::string *err = nullptr) const override;

	int materialize_expert_slice(const TensorView &tv, uint32_t expert_id,
	                             std::vector<std::vector<uint8_t>> &plane_scratch,
	                             WeightBundle &out, std::string *err = nullptr) const override;
	void for_each_fingerprint_source(
		const std::function<void(const std::string &, const uint8_t *, size_t)> &fn) const override
	{
		archive_.for_each_fingerprint_source(fn);
	}

private:
	enum class TransformKind : uint8_t {
		Direct         = 0, /* zero-copy mmap view (1-plane GGML/float) */
		Fp4            = 1, /* native 2-4 plane FP4 (NVFP4 / MXFP4) */
		NormAddOneF32  = 2, /* F32(x) + 1.0f for zero-centered Qwen3.5+ RMSNorm */
		NegExpF32      = 3, /* -expf(F32(x)) for linear_attn.A_log -> ssm_a */
		CastF32        = 4, /* F16/BF16 -> F32 (e.g. dt_bias, ssm_norm, conv1d) */
		StackedExperts = 5, /* per-expert experts.{e}.* stacked into 3D [in, out, E] */
	};

	struct TensorRecipe {
		TensorView                view;
		TransformKind             transform = TransformKind::Direct;
		SafetensorsRawTensor      primary;
		SafetensorsRawTensor      block_scales;
		SafetensorsRawTensor      global_scale;
		SafetensorsRawTensor      input_scale;
		std::vector<TensorRecipe> expert_recipes; /* when transform == StackedExperts */
	};

	SafetensorsHfArchive                    archive_;
	std::vector<TensorRecipe>               recipes_;
	std::unordered_map<std::string, size_t> recipe_index_;
	bool                                    has_vision_ = false;

	int build_canonical_recipes(std::string *err);
	int materialize_recipe(const TensorRecipe &rec,
			       std::vector<uint8_t> &scratch,
			       const uint8_t **out_ptr,
			       size_t *out_nbytes,
			       std::string *err) const;
	int materialize_recipe_bundle(const TensorRecipe &rec,
				      std::vector<std::vector<uint8_t>> &plane_scratch,
				      WeightBundle &out,
				      std::string *err) const;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_FP4_SAFETENSORS_H */
