/*
 * Cinder: engine/quant_isq.h
 *
 * Load-time in-situ quantization (ISQ) contract, multi-threaded row quantizers
 * (Q8_0, FP8 E4M3FN, Q4_0, MLX Affine 8/4-bit, OCP MXFP4), streaming
 * IsqModelStore decorator, and zero-GPU auto-fit scheme resolver.
 */
#ifndef CINDER_ENGINE_QUANT_ISQ_H
#define CINDER_ENGINE_QUANT_ISQ_H

#include "kv_block_pool.h"
#include "model_config.h"
#include "model_store.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cinder
{

struct FitPlan;
struct FitRequest;
struct HardwareProfile;
struct ModelFootprint;

enum class IsqScheme : uint8_t {
	None = 0,  /* Pass-through (no load-time quantization) */
	Q8_0 = 1,  /* WeightFormat::GgmlBlock, GgmlType::Q8_0 (block 32, 34 B/block) */
	Fp8 = 2,   /* WeightFormat::Fp8Block2D, RowMajor F8E4M3 + OutputVec F32 per-row scale */
	Q4_0 = 3,  /* WeightFormat::GgmlBlock, GgmlType::Q4_0 (block 32, 18 B/block) */
	Mlx8 = 4,  /* WeightFormat::MlxAffine, 8-bit group-64, F16 scales/biases */
	Mlx4 = 5,  /* WeightFormat::MlxAffine, 4-bit group-64, F16 scales/biases */
	Mxfp4 = 6, /* WeightFormat::Fp4, kFp4FlagMxfp4, block 32 U8 E8M0 scales */
};

struct IsqOptions {
	bool is_auto = false;               /* --weights auto */
	IsqScheme scheme = IsqScheme::None; /* explicit scheme when !is_auto */
	bool quantize_embed = false;        /* opt-in: quantize token_embd.weight */
	bool quantize_output = false;       /* opt-in: quantize output.weight */

	bool active() const
	{
		return is_auto || scheme != IsqScheme::None;
	}
};

/* Parse "--weights <val>" / router "weights" string (case-insensitive). */
bool parse_isq_option(std::string_view s, IsqOptions &out);

const char *isq_scheme_name(IsqScheme scheme);
std::string isq_options_label(const IsqOptions &opts);
uint32_t isq_scheme_block_size(IsqScheme scheme);

/* Returns true iff `tv` (named `canon_name`) is an unquantized eligible matrix for `opts`. */
bool isq_tensor_eligible(const std::string &canon_name, const TensorView &tv,
                         const IsqOptions &opts);

/* Build post-ISQ TensorView metadata without touching weight bytes. */
int isq_transform_tensor_view(const std::string &canon_name, const TensorView &src,
                              const IsqOptions &opts, TensorView &out, bool &out_quantized);

/* Row-level CPU quantizers (K must be a positive multiple of the format's block/group size). */
void isq_quantize_row_q8_0(const float *src, uint32_t K, uint8_t *dst_blk);
void isq_quantize_row_q4_0(const float *src, uint32_t K, uint8_t *dst_blk);
void isq_quantize_row_fp8(const float *src, uint32_t K, uint8_t *dst_fp8, float *dst_scale);
void isq_quantize_row_mlx8(const float *src, uint32_t K, uint8_t *dst_words,
                           uint8_t *dst_scales_f16, uint8_t *dst_biases_f16);
void isq_quantize_row_mlx4(const float *src, uint32_t K, uint8_t *dst_words,
                           uint8_t *dst_scales_f16, uint8_t *dst_biases_f16);
void isq_quantize_row_mxfp4(const float *src, uint32_t K, uint8_t *dst_nibbles, uint8_t *dst_e8m0);

/*
 * Streaming ModelStore decorator that exposes quantized TensorView metadata at
 * construction time (zero weight I/O) and quantizes eligible unquantized
 * F32/F16/BF16 matrices on-the-fly in materialize_tensor() / materialize_bundle().
 */
class IsqModelStore final : public ModelStore
{
public:
	IsqModelStore(std::unique_ptr<ModelStore> inner, const IsqOptions &opts);
	~IsqModelStore() override = default;

	IsqModelStore(const IsqModelStore &) = delete;
	IsqModelStore &operator=(const IsqModelStore &) = delete;

	IsqScheme scheme() const
	{
		return opts_.scheme;
	}
	IsqOptions options() const
	{
		return opts_;
	}
	size_t quantized_tensor_count() const
	{
		return quantized_count_;
	}
	uint64_t original_weight_bytes() const
	{
		return orig_weight_bytes_;
	}
	uint64_t quantized_weight_bytes() const
	{
		return quant_weight_bytes_;
	}
	uint64_t saved_bytes() const
	{
		return orig_weight_bytes_ > quant_weight_bytes_
		               ? (orig_weight_bytes_ - quant_weight_bytes_)
		               : 0u;
	}

	bool is_open() const override
	{
		return inner_ && inner_->is_open();
	}
	size_t file_size() const override
	{
		return inner_ ? inner_->file_size() : 0u;
	}
	size_t shard_count() const override
	{
		return inner_ ? inner_->shard_count() : 0u;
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
		return inner_ && inner_->has_vision_weights();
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
	struct Entry {
		TensorView src_view;
		TensorView view;
		bool quantized = false;
	};

	std::unique_ptr<ModelStore> inner_;
	IsqOptions opts_;
	std::vector<Entry> entries_;
	std::unordered_map<std::string, size_t> index_;
	size_t quantized_count_ = 0u;
	uint64_t orig_weight_bytes_ = 0u;
	uint64_t quant_weight_bytes_ = 0u;
	uint8_t fp_tag_[4] = {}; /* Persistent pointer-stable fingerprint source payload */

	int quantize_entry(const Entry &e, std::vector<std::vector<uint8_t>> &plane_scratch,
	                   WeightBundle &out, std::string *err,
	                   uint32_t single_expert = UINT32_MAX) const;
};

/*
 * Wrap `inner` in IsqModelStore when `opts.scheme != IsqScheme::None` (returning
 * `inner` untouched when `opts.scheme == IsqScheme::None`). Note: callers must
 * resolve `opts.is_auto` first via resolve_auto_isq_scheme().
 */
std::unique_ptr<ModelStore> wrap_model_store_isq(std::unique_ptr<ModelStore> inner,
                                                 const IsqOptions &opts);

struct AutoIsqExtraFootprint {
	uint64_t external_mmproj_bytes = 0u;        /* replaces embedded vision when > 0 */
	const ModelFootprint *lora_delta = nullptr; /* optional per-layer + trunk LoRA bytes */
	std::function<FitRequest(const ModelFootprint &)>
		build_request; /* optional caller FitRequest builder */
};

/*
 * Zero-GPU auto-ISQ resolver: evaluates candidate schemes [None, Q8_0, Mlx4, Q4_0]
 * against `hw` and `base_req` (or `extras->build_request`) via inspect_model_footprint_store()
 * + plan_model_fit() and selects the highest-precision scheme that fits. Short-circuits to
 * None when the checkpoint has zero eligible unquantized tensors or already fits unquantized.
 * Optional `out_fp` receives the pre-extras base ModelFootprint for the selected scheme.
 */
int resolve_auto_isq_scheme(const ModelStore &raw_store, const ModelConfig &cfg,
                            const HardwareProfile &hw, const FitRequest &base_req,
                            const IsqOptions &base_opts, IsqScheme &out_scheme,
                            FitPlan *out_plan = nullptr,
                            RecurrentStateFormat live_state_format = RecurrentStateFormat::Fp32,
                            uint64_t extra_vision_bytes = 0u,
                            const AutoIsqExtraFootprint *extras = nullptr,
                            ModelFootprint *out_fp = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_QUANT_ISQ_H */
