/*
 * Cinder: engine/exl3_safetensors.h
 *
 * Mmap-backed native ExLlamaV3 (EXL3) safetensors ModelStore composed on top
 * of SafetensorsHfArchive. Exposes trellis-quantized weights as native
 * 3-plane WeightFormat::Exl3 WeightBundles (I16 trellis OpaqueBlob + suh
 * InputVec + svh OutputVec/Tiled2D float Hadamard sign/scale vectors) via
 * materialize_bundle(). Modern checkpoints are zero-copy; legacy bit-packed
 * su/sv sign vectors and per-expert 2D groups are repacked into plane scratch.
 */
#ifndef CINDER_ENGINE_EXL3_SAFETENSORS_H
#define CINDER_ENGINE_EXL3_SAFETENSORS_H

#include "model_store.h"
#include "quant_exl3.h"
#include "safetensors_hf.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace cinder {

class Exl3SafetensorsStore final : public ModelStore {
public:
	Exl3SafetensorsStore() = default;
	~Exl3SafetensorsStore() override;

	Exl3SafetensorsStore(const Exl3SafetensorsStore &) = delete;
	Exl3SafetensorsStore &operator=(const Exl3SafetensorsStore &) = delete;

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
		Exl3Matrix     = 1, /* native 3-plane EXL3 (dense 2D or pre-stacked 3D) */
		Exl3Experts    = 2, /* per-expert 2D EXL3 stems stacked into 3D [K, R, E] */
		NormAddOneF32  = 3, /* F32(x) + 1.0f for zero-centered Qwen3.5+ RMSNorm */
		NegExpF32      = 4, /* -expf(F32(x)) for linear_attn.A_log -> ssm_a */
		CastF32        = 5, /* F16/BF16 -> F32 (e.g. dt_bias, ssm_norm, conv1d) */
	};

	/* Validated geometry of one EXL3 stem (one trellis tensor + its vectors). */
	struct Exl3Info {
		uint32_t     K            = 0u;
		uint32_t     R            = 0u; /* logical output rows (<= N_pad) */
		uint32_t     N_pad        = 0u;
		uint32_t     halves       = 0u;
		uint32_t     E            = 1u; /* 4D pre-stacked experts; 1 otherwise */
		bool         stacked      = false;
		bool         suh_legacy   = false; /* bit-packed I16 su -> F16 +-1 */
		bool         svh_legacy   = false; /* bit-packed I16 sv -> F16 +-1 */
		bool         suh_shared   = false; /* [K] vector shared across E experts */
		Exl3Codebook codebook     = Exl3Codebook::Inst3;
		PlaneDtype   suh_dtype    = PlaneDtype::Unknown; /* bundle plane dtype */
		PlaneDtype   svh_dtype    = PlaneDtype::Unknown;
	};

	struct Exl3Source {
		Exl3Info             info;
		SafetensorsRawTensor trellis;
		SafetensorsRawTensor suh; /* suh or legacy su */
		SafetensorsRawTensor svh; /* svh or legacy sv */
	};

	struct TensorRecipe {
		TensorView              view;
		TransformKind           transform = TransformKind::Direct;
		SafetensorsRawTensor    primary;
		Exl3Source              exl3;       /* Exl3Matrix */
		std::vector<Exl3Source> experts;    /* Exl3Experts */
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
	int materialize_exl3_bundle(const TensorRecipe &rec,
				    std::vector<std::vector<uint8_t>> &plane_scratch,
				    WeightBundle &out,
				    std::string *err) const;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_EXL3_SAFETENSORS_H */
