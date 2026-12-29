/*
 * Cinder: engine/safetensors_hf.h
 *
 * Shared zero-dependency mmap-backed single- and multi-shard .safetensors
 * archive loader, HuggingFace config.json parser, tokenizer loader, and
 * canonical tensor-name mapper shared across safetensors-based ModelStore
 * implementations (MLX Affine, dense HF, EXL3, FP8, etc.).
 */
#ifndef CINDER_ENGINE_SAFETENSORS_HF_H
#define CINDER_ENGINE_SAFETENSORS_HF_H

#include "formats/hf_config.h"
#include "base/json.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace cinder {

class Tokenizer;

struct SafetensorsRawTensor {
	std::string           raw_name;
	PlaneDtype            dtype   = PlaneDtype::Unknown;
	std::vector<uint64_t> shape;
	const uint8_t        *data    = nullptr;
	size_t                nbytes  = 0u;
	std::string raw_dtype;
};

using SafetensorsTensorEntry = SafetensorsRawTensor;

enum class SfCommonTransform : uint8_t {
	Direct = 0,
	NormAddOneF32 = 1,
	NegExpF32 = 2,
	CastF32 = 3,
	StackedExperts = 4,
};

struct SfExpertKey {
	uint32_t layer = 0u;
	std::string base_name;

	bool operator<(const SfExpertKey &o) const
	{
		return (layer != o.layer) ? (layer < o.layer) : (base_name < o.base_name);
	}
};

class SafetensorsHfArchive {
public:
	SafetensorsHfArchive() = default;
	~SafetensorsHfArchive();

	SafetensorsHfArchive(const SafetensorsHfArchive &) = delete;
	SafetensorsHfArchive &operator=(const SafetensorsHfArchive &) = delete;

	int  open(const std::string &path, std::string *err = nullptr);
	/* Open config.json + mmap shards without running hf_parse_model_config_json (for sidecar models like DFlash2). */
	int  open_raw(const std::string &path, std::string *err = nullptr);
	/* Mmap safetensors shard(s) without requiring config.json (for LoRA adapter safetensors). */
	int open_weights_only(const std::string &path, std::string *err = nullptr);
	void close();

	bool               is_open() const { return !shards_.empty(); }
	size_t             file_size() const { return total_file_size_; }
	size_t             shard_count() const { return shards_.size(); }
	const std::string &dir_path() const { return dir_path_; }
	const JsonValue   &config_json() const { return config_json_; }
	const ModelConfig &config() const { return cfg_; }
	ModelConfig       &mutable_config() { return cfg_; }
	const std::unordered_map<std::string, SafetensorsRawTensor> &raw_tensors() const
	{
		return raw_tensors_;
	}
	void for_each_fingerprint_source(
		const std::function<void(const std::string &, const uint8_t *, size_t)> &fn) const;

	int resolve_tokenizer_source(TokenizerSource &out, std::string *err = nullptr) const;

private:
	struct ShardMapping {
		int      fd     = -1;
		uint8_t *mapped = nullptr;
		size_t   size   = 0u;
	};

	std::string                                           dir_path_;
	std::vector<ShardMapping>                             shards_;
	size_t                                                total_file_size_ = 0u;
	JsonValue                                             config_json_;
	ModelConfig                                           cfg_;
	std::unordered_map<std::string, SafetensorsRawTensor> raw_tensors_;

	int open_impl(const std::string &path, bool parse_model_config, bool require_config_json,
	              std::string *err);
	int open_shard(const std::string &file_path, std::string *err,
	               const std::string &name_prefix = "");
	int build_config_from_json(std::string *err);
};

int sf_apply_f32_transform(const SafetensorsHfArchive &archive, const SafetensorsTensorEntry &entry,
                           SfCommonTransform kind, std::vector<uint8_t> &out,
                           std::string *err = nullptr);

int sf_materialize_direct(const SafetensorsHfArchive &archive, const SafetensorsTensorEntry &entry,
                          const TensorView &tv, std::vector<uint8_t> &out,
                          std::string *err = nullptr);

bool sf_is_ple_metadata_canonical(const std::string &canon);

int sf_extract_ple_metadata(const SafetensorsHfArchive &archive, ModelConfig &cfg,
                            std::string *err = nullptr);

int sf_classify_common_unquantized_tensor(const ModelConfig &cfg, const std::string &canon,
                                          const SafetensorsTensorEntry &entry,
                                          SfCommonTransform &out_kind, TensorView &out_tv,
                                          std::string *err = nullptr);

int sf_concat_stacked_experts_bytes(const std::vector<std::vector<uint8_t>> &slices,
                                    std::vector<uint8_t> &out, std::string *err = nullptr);

using SfExpertPlaneWriter = std::function<int(uint32_t expert_idx, uint32_t plane_idx, uint8_t *dst,
                                              size_t expected_bytes, std::string *err)>;

using SfExpertPlaneAllocator = std::function<void(std::vector<uint8_t> &plane, size_t nbytes)>;

/* Allocates each plane's final contiguous storage ONCE (`n_experts * expert_plane_bytes[p]`),
 * checks overflow and size bounds, invokes `writer` directly into `&out_planes[p][e * stride]`,
 * eliminating the intermediate `plane_slices` copy. */
int sf_materialize_stacked_experts_direct(uint32_t n_experts, uint32_t n_planes,
                                          const size_t *expert_plane_bytes,
                                          const SfExpertPlaneWriter &writer,
                                          std::vector<std::vector<uint8_t>> &out_planes,
                                          std::string *err = nullptr,
                                          const SfExpertPlaneAllocator &plane_allocator = {});

using SfExpertBundleMaterializer =
	std::function<int(uint32_t expert_idx, std::vector<std::vector<uint8_t>> &scratch,
                          WeightBundle &out, std::string *err)>;

/* Materializes a stacked-expert WeightBundle directly into final contiguous per-plane
 * buffers via sf_materialize_stacked_experts_direct(), caching each expert's bundle
 * across all planes of that expert. */
int sf_materialize_stacked_expert_bundle(const WeightBundle &stacked_bundle, size_t n_experts,
                                         const SfExpertBundleMaterializer &materialize_expert,
                                         std::vector<std::vector<uint8_t>> &plane_scratch,
                                         WeightBundle &out, std::string *err = nullptr);

/*
 * Format-agnostic ModelStore base class shared by safetensors checkpoint stores
 * (MLX, FP4, FP8, EXL3, compressed-tensors, AWQ/GPTQ). Owns archive lifecycle,
 * canonical tensor lookup/iteration, common F32/direct/stacked-expert transforms,
 * vision/tokenizer/metadata delegation, and early -ENOTSUP rejection on 1D
 * materialize_tensor() for multi-plane or custom-format bundles.
 */
class SafetensorsRecipeStore : public ModelStore
{
public:
	SafetensorsRecipeStore() = default;
	~SafetensorsRecipeStore() override;

	SafetensorsRecipeStore(const SafetensorsRecipeStore &) = delete;
	SafetensorsRecipeStore &operator=(const SafetensorsRecipeStore &) = delete;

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
	int parse_model_config(ModelConfig &out, std::string *err = nullptr) const override;
	int resolve_tokenizer_source(TokenizerSource &out,
	                             std::string *err = nullptr) const override;
	bool has_vision_weights() const override
	{
		return has_vision_;
	}
	int parse_vision_config(VisionConfig &out, std::string *err = nullptr) const override;

	int materialize_tensor(const TensorView &tv, std::vector<uint8_t> &scratch,
	                       const uint8_t **out_ptr, size_t *out_nbytes,
	                       std::string *err = nullptr) const override;

	int materialize_bundle(const TensorView &tv,
	                       std::vector<std::vector<uint8_t>> &plane_scratch, WeightBundle &out,
	                       std::string *err = nullptr) const override;

	int materialize_expert_slice(const TensorView &tv, uint32_t expert_id,
	                             std::vector<std::vector<uint8_t>> &plane_scratch,
	                             WeightBundle &out, std::string *err = nullptr) const override;

	void for_each_fingerprint_source(
		const std::function<void(const std::string &, const uint8_t *, size_t)> &fn)
		const override
	{
		archive_.for_each_fingerprint_source(fn);
	}

protected:
	struct Recipe {
		TensorView view;
		bool is_custom = false;
		SfCommonTransform common = SfCommonTransform::Direct;
		SafetensorsTensorEntry primary;
		uint32_t custom_index = 0u;
		std::vector<Recipe> expert_recipes;
	};

	virtual int build_canonical_recipes(std::string *err) = 0;

	virtual void on_close() {}

	virtual void on_vision_config_parsed(VisionConfig &out) const
	{
		(void)out;
	}

	virtual int materialize_custom_bundle(const Recipe &rec,
	                                      std::vector<std::vector<uint8_t>> &plane_scratch,
	                                      WeightBundle &out, std::string *err) const;

	virtual int
	materialize_custom_expert_slice(const Recipe &rec, uint32_t expert_id,
	                                std::vector<std::vector<uint8_t>> &plane_scratch,
	                                WeightBundle &out, std::string *err) const;

	virtual int on_stacked_expert_bundle(const Recipe &stacked_rec, uint32_t expert_idx,
	                                     std::vector<std::vector<uint8_t>> &scratch,
	                                     WeightBundle &expert_bundle, std::string *err) const
	{
		(void)stacked_rec;
		(void)expert_idx;
		(void)scratch;
		(void)expert_bundle;
		(void)err;
		return 0;
	}

	virtual const char *store_name() const
	{
		return "SafetensorsRecipeStore";
	}

	int add_recipe(Recipe rec, std::string *err = nullptr);

	int assemble_common_stacked_experts(
		const std::map<SfExpertKey, std::map<uint32_t, Recipe>> &per_expert_map,
		std::string *err = nullptr);

	int materialize_recipe(const Recipe &rec, std::vector<uint8_t> &scratch,
	                       const uint8_t **out_ptr, size_t *out_nbytes, std::string *err) const;

	int materialize_recipe_bundle(const Recipe &rec,
	                              std::vector<std::vector<uint8_t>> &plane_scratch,
	                              WeightBundle &out, std::string *err) const;

	SafetensorsHfArchive archive_;
	std::vector<Recipe> recipes_;
	std::unordered_map<std::string, size_t> recipe_index_;
	bool has_vision_ = false;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_SAFETENSORS_HF_H */
