/*
 * Cinder: tests/harness/synthetic_quant_store.h
 *
 * Deterministic in-memory ModelStore synthesizing valid native quantized
 * WeightBundles across all 7 built-in WeightFormats and key sub-variants,
 * paired with:
 *   - DecodedF32OracleStore (make_decoded_f32_oracle()) derived row-by-row
 *     from dequant_weight_row() + unwrap_expert_compute_bundle()
 *   - Lazy recipe-backed scratch-poisoning mode (lazy_poison_mode = true)
 *     that hides raw pointers on TensorViews, rejects pre-sliced views via
 *     tensor_view_shape_matches(), and poisons reused plane_scratch buffers
 *     with 0xCD before materializing.
 */

#pragma once

#include "core/model_config.h"
#include "formats/model_store.h"
#include "quant/quant_format.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace cinder::test_matrix
{

static_assert(kKnownWeightFormatCount == 7u,
              "Update synthetic_quant_store.{h,cpp} whenever a new WeightFormat is added");

enum class SynthQuantVariant : uint8_t {
	GgmlF32 = 0,
	GgmlQ8_0,
	GgmlF32Scaled,
	MlxAffine4,
	Fp8Tiled128,
	Fp8OutputVec,
	Exl3Mcg,
	Fp4Mxfp4,
	Fp4Nvfp4,
	AwqGemm,
	AwqGemv,
	GptqGidx,
	FitqInt8Row,
	FitqPacked,
	FitqPackedRotOut64,
	FitqMixedExperts,
};

const char *synth_variant_name(SynthQuantVariant v);
WeightFormat synth_variant_format(SynthQuantVariant v);

/* Returns deterministic pseudo-random weights in [-scale, +scale]. */
std::vector<float> det_f32_vec(size_t n, uint32_t seed, float scale = 0.08f);
std::vector<float> det_pos_f32_vec(size_t n, uint32_t seed, float lo = 0.75f, float hi = 1.25f);

struct SynthTensorRecord {
	TensorView view{};
	std::vector<std::vector<uint8_t>> planes;
};

class SyntheticQuantStore final : public ModelStore
{
public:
	explicit SyntheticQuantStore(ModelConfig cfg, bool lazy_poison_mode = false);

	const ModelConfig &config() const
	{
		return cfg_;
	}
	ModelConfig &mutable_config()
	{
		return cfg_;
	}

	bool is_open() const override
	{
		return true;
	}
	size_t file_size() const override
	{
		return 0u;
	}
	size_t shard_count() const override
	{
		return 1u;
	}
	int parse_model_config(ModelConfig &out, std::string *err = nullptr) const override
	{
		(void)err;
		out = cfg_;
		return 0;
	}

	void add_f32(const std::string &name, std::vector<uint64_t> dims,
	             const std::vector<float> &vals);
	void add_quant_2d(const std::string &name, uint32_t K, uint32_t R,
	                  SynthQuantVariant variant, uint32_t seed, float scale = 0.08f);
	void add_quant_3d(const std::string &name, uint32_t K, uint32_t R, uint32_t E,
	                  SynthQuantVariant variant, uint32_t seed, float scale = 0.08f);

	/*
	 * Add a 2D FITQ Packed tensor with explicit rot_out_log2 without asserting
	 * that R % (1 << rot_out_log2) == 0, for testing invalid-parent -EINVAL admission.
	 */
	void add_raw_fitq_packed_2d(const std::string &name, uint32_t K, uint32_t R,
	                            uint32_t ro_log2, uint32_t seed);

	/* Produce an exact F32 GgmlBlock reference store decoded via dequant_weight_row(). */
	std::unique_ptr<SyntheticQuantStore> make_decoded_f32_oracle() const;

	const TensorView *find_tensor(const std::string &name) const override;
	void for_each_tensor(const std::function<void(const std::string &, const TensorView &)> &fn)
		const override;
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
	void store_record(SynthTensorRecord rec);
	static void build_bundle_into(SynthTensorRecord &rec, uint32_t K, uint32_t R, uint32_t E,
	                              bool is_3d, SynthQuantVariant variant, uint32_t seed,
	                              float scale);

	ModelConfig cfg_;
	bool lazy_poison_mode_ = false;
	std::vector<std::string> order_;
	std::unordered_map<std::string, std::unique_ptr<SynthTensorRecord>> records_;
};

} /* namespace cinder::test_matrix */
