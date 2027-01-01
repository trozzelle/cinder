/*
 * Cinder: engine/fitq_store.h
 *
 * Isolated mmap-backed FITQ v1.0 (.fitq) binary container ModelStore.
 * Verifies container framing, canonical JSON header rules, SHA-256 integrity
 * (signature, weights_sha256, tensor_sha256, source_files), sign/pad-bit
 * invariants, and exposes quantized tensors natively as 2-4 plane
 * WeightFormat::Fitq bundles via materialize_bundle().
 */
#ifndef CINDER_ENGINE_FITQ_STORE_H
#define CINDER_ENGINE_FITQ_STORE_H

#include "base/json.h"
#include "formats/model_store.h"
#include "quant/quant_fitq.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace cinder
{

class FitqStore final : public ModelStore
{
public:
	FitqStore() = default;
	~FitqStore() override;

	FitqStore(const FitqStore &) = delete;
	FitqStore &operator=(const FitqStore &) = delete;

	/*
	 * Metadata mode verifies framing, part bounds, and the header signature/weights_sha256 but skips
	 * per-tensor payload hashing and payload content checks; materialize_* then return -EPERM and
	 * views carry no data pointers.
	 */
	int open(const std::string &path, std::string *err = nullptr,
	         ModelStoreOpenMode mode = ModelStoreOpenMode::Full);

	/* Non-dotfile regular *.fitq entries of dir_path that start with the FITQ magic. */
	static std::vector<std::string> folder_candidates(const std::string &dir_path);

	void close();

	bool is_open() const override
	{
		return mapped_ != nullptr;
	}
	size_t file_size() const override
	{
		return file_size_;
	}
	size_t shard_count() const override
	{
		return mapped_ ? 1u : 0u;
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

	/*
	 * Zero-copy fingerprint sources: every raw mmap region a tensor is built from (exact tensors before their
	 * F32 transform, and each plane of every dense or per-expert FITQ record), so prefix-cache fingerprinting
	 * never stacks routed experts into scratch and covers all planes, not just the codes.
	 */
	void for_each_fingerprint_source(
		const std::function<void(const std::string &, const uint8_t *, size_t)> &fn)
		const override;

private:
	enum class TransformKind : uint8_t {
		Direct = 0,    /* zero-copy 1-plane GGML/float exact tensor */
		FitqDense = 1, /* zero-copy 2-4 plane FITQ packed/plain8/int8row/packedrow */
		FitqExperts =
			2, /* per-expert 2D FITQ records stacked into 3D [K, R, E] (uniform or mixed) */
		NormAddOneF32 = 3, /* F32(x) + 1.0f for zero-centered Qwen3.5+ RMSNorm */
		NegExpF32 = 4,     /* -expf(F32(x)) for linear_attn.A_log -> ssm_a */
		CastF32 = 5,       /* F16/BF16 -> F32 (dt_bias, ssm_norm, conv1d) */
	};

	struct ExactRaw {
		const uint8_t *data = nullptr;
		size_t nbytes = 0u;
		PlaneDtype dtype = PlaneDtype::Unknown;
		std::vector<uint64_t> shape;
	};

	struct FitqMatrixSrc {
		FitqKind kind = FitqKind::Packed;
		FitqCode code = FitqCode::None;
		uint32_t K = 0u;
		uint32_t R = 0u;
		uint32_t rot_in_log2 = 0u;
		uint32_t rot_out_log2 = 0u;
		uint32_t unit_f32_bits = 0x3F800000u;
		uint32_t words_param = 0u; /* W for Packed, S for PackedRow, 0 otherwise */
		const uint8_t *w_data = nullptr;
		size_t w_nbytes = 0u;
		const uint8_t *s_row_data = nullptr;
		size_t s_row_nbytes = 0u;
		const uint8_t *sign_in_data = nullptr;
		size_t sign_in_nbytes = 0u;
		const uint8_t *out_signs_data = nullptr;
		size_t out_signs_nbytes = 0u;
	};

	struct TensorRecipe {
		TensorView view;
		TransformKind transform = TransformKind::Direct;
		ExactRaw exact_src;
		FitqMatrixSrc fitq_dense;
		std::vector<FitqMatrixSrc> fitq_experts;
		bool mixed_experts = false;
		bool shared_sign_in = false;
	};

	struct SourceFileEntry {
		uint64_t bytes = 0u;
		std::string sha256;
	};
	struct ParsedRecord;
	struct OpenCtx;

	int fd_ = -1;
	uint8_t *mapped_ = nullptr;
	size_t file_size_ = 0u;
	const uint8_t *header_sig_data_ = nullptr;
	size_t header_sig_nbytes_ = 0u;
	std::string dir_path_;
	ModelConfig cfg_;
	JsonValue config_json_;
	bool has_vision_ = false;
	bool has_source_files_ = false;
	bool payload_verified_ = false;
	std::unordered_map<std::string, SourceFileEntry> source_files_;
	std::vector<TensorRecipe> recipes_;
	std::unordered_map<std::string, size_t> recipe_index_;

	int open_and_map(const std::string &path, OpenCtx &ctx, std::string *err);
	int parse_and_verify_header(OpenCtx &ctx, std::string *err);
	int verify_payload_parts(OpenCtx &ctx, std::string *err);
	int load_model_config(OpenCtx &ctx, std::string *err);
	int index_signs_records(OpenCtx &ctx, std::string *err);
	int register_fitq_matrix(OpenCtx &ctx, const std::string &rname, const std::string &canon,
	                         int32_t exp_idx, const std::string &exp_kind, uint32_t exp_layer,
	                         const FitqMatrixSrc &src, std::string *err);
	int parse_quant_tensor_record(OpenCtx &ctx, const std::string &rname,
	                              const std::string &canon, int32_t exp_idx,
	                              const std::string &exp_kind, uint32_t exp_layer,
	                              const ParsedRecord &pr, std::string *err);
	int parse_exact_tensor_record(OpenCtx &ctx, const std::string &rname,
	                              const std::string &canon, const ParsedRecord &pr,
	                              std::string *err);
	int parse_tensor_records(OpenCtx &ctx, std::string *err);
	int stack_expert_recipes(OpenCtx &ctx, std::string *err);
	int reconcile_config_and_ple(OpenCtx &ctx, std::string *err);

	int verify_source_file_if_listed(const std::string &filename, const std::string &bytes,
	                                 std::string *err) const;
	int materialize_exact_recipe(const TensorRecipe &rec, std::vector<uint8_t> &scratch,
	                             const uint8_t **out_ptr, size_t *out_nbytes,
	                             std::string *err) const;
	int materialize_fitq_experts(const TensorRecipe &rec,
	                             std::vector<std::vector<uint8_t>> &plane_scratch,
	                             WeightBundle &out, std::string *err) const;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_FITQ_STORE_H */
