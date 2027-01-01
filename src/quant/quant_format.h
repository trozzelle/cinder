/*
 * Cinder: engine/quant_format.h
 *
 * Format-extensible weight descriptor helpers, format-owned validators,
 * zero-copy multi-plane row/expert slicing, and the CPU quantization
 * operator registry (QuantCpuOps).
 */
#ifndef CINDER_ENGINE_QUANT_FORMAT_H
#define CINDER_ENGINE_QUANT_FORMAT_H

#include "core/model_config.h"
#include "quant/quant_slice_plan.h"

#include <cstdint>
#include <cstring>

namespace cinder {

/* Optional WeightBundle::format_flags bitmask for WeightFormat::GgmlBlock. */
inline constexpr uint32_t kGgmlFlagHasGlobalScale = 1u << 0;
inline constexpr uint32_t kGgmlKnownFlagsMask     = kGgmlFlagHasGlobalScale;

inline bool ggml_has_global_scale(uint32_t format_flags)
{
	return (format_flags & kGgmlFlagHasGlobalScale) != 0u;
}

struct QuantCpuOps {
	WeightFormat format = WeightFormat::Unknown;
	const char  *name   = nullptr;

	int (*validate_matrix)(const TensorView &tv,
			       uint64_t expected_in,
			       uint64_t expected_out) = nullptr;

	int (*validate_expert)(const TensorView &tv,
			       uint64_t expected_in,
			       uint64_t expected_out,
			       uint64_t expected_experts) = nullptr;

	int (*slice_rows)(const TensorView &mat,
			  uint64_t row_off,
			  uint64_t n_rows,
			  TensorView &out) = nullptr;

	int (*slice_expert)(const TensorView &t3d,
			    uint32_t expert_idx,
			    uint64_t row_off,
			    uint64_t n_rows,
			    TensorView &out) = nullptr;

	void (*dequant_row)(const WeightBundle &b,
			    uint64_t row_idx,
			    uint64_t ne0,
			    float *out) = nullptr;

	float (*dot_row)(const WeightBundle &b,
			 uint64_t row_idx,
			 const float *x,
			 uint64_t ne0) = nullptr;

	int (*unwrap_expert)(const WeightBundle &storage_1exp, uint64_t K, uint64_t R,
	                     WeightBundle &out_2d) = nullptr;

	void (*plan_rows)(const WeightBundle &src, uint64_t K, uint64_t R, uint64_t row_off,
	                  uint64_t n_rows, WeightSlicePlan &out) = nullptr;
};

/* Lookup a registered CPU format handler (built-ins: GgmlBlock, MlxAffine, Fp8Block2D, Exl3, Fp4, Fitq, AwqGptq). */
const QuantCpuOps *find_quant_cpu_ops(WeightFormat fmt);

/* Enumerate the built-in QuantCpuOps handlers [0, builtin_quant_cpu_ops_count()). */
size_t builtin_quant_cpu_ops_count();
const QuantCpuOps *builtin_quant_cpu_ops(size_t index);

/*
 * Register an additional format handler (stored by value inside the registry;
 * returns -EINVAL on incomplete ops, -EEXIST if already registered, -ENOSPC if full).
 */
int register_quant_cpu_ops(const QuantCpuOps *ops);

/* Bit-exact IEEE/OCP FP8 E4M3FN -> FP32 scalar decoder (bias 7, max ±448, 0x7F/0xFF NaN). */
float fp8_e4m3fn_to_f32(uint8_t b);
/* Bit-exact IEEE/OCP FP32 -> FP8 E4M3FN encoder (RNE, saturating +/-448, NaN -> 0x7F/0xFF). */
uint8_t f32_to_fp8_e4m3fn(float v);

/*
 * Exact OCP MX E8M0 biased-127 exponent decoder:
 *   e == 0        -> 2^-127 (IEEE-754 FP32 subnormal 0x00400000)
 *   1 <= e <= 254 -> 2^(e - 127) (IEEE-754 FP32 normal e << 23)
 *   e == 0xFF     -> 0.0f NaN guard (rejected explicitly by validators/loaders)
 */
inline float e8m0_to_f32(uint8_t e)
{
	if (e == 0xFFu)
		return 0.0f;
	const uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
	float out = 0.0f;
	std::memcpy(&out, &bits, sizeof(out));
	return out;
}

/* Shared MLX Affine (WeightFormat::MlxAffine) geometry helpers (bits in {2,3,4,5,6,8}, gs in {32,64,128}). */
inline constexpr uint32_t kMlxAffineBitVariants = 6u;

inline bool mlx_affine_bits_supported(uint32_t bits)
{
	return bits == 2u || bits == 3u || bits == 4u || bits == 5u || bits == 6u || bits == 8u;
}

inline bool mlx_affine_group_size_supported(uint32_t gs)
{
	return gs == 32u || gs == 64u || gs == 128u;
}

inline int mlx_affine_bits_variant(uint32_t bits)
{
	switch (bits) {
	case 2u: return 0;
	case 3u: return 1;
	case 4u: return 2;
	case 5u: return 3;
	case 6u: return 4;
	case 8u: return 5;
	default: return -1;
	}
}

inline uint32_t mlx_affine_group_shift(uint32_t gs)
{
	switch (gs) {
	case 32u:  return 5u;
	case 64u:  return 6u;
	case 128u: return 7u;
	default:   return 0u;
	}
}

inline bool mlx_affine_row_words(uint64_t K, uint32_t bits, uint64_t &out_words)
{
	if (!mlx_affine_bits_supported(bits) || K == 0u || (K & 31u) != 0u)
		return false;
	return !__builtin_mul_overflow(K >> 5, static_cast<uint64_t>(bits), &out_words);
}

inline bool mlx_affine_in_dim(uint64_t w_cols, uint32_t bits, uint64_t &out_in_dim)
{
	if (!mlx_affine_bits_supported(bits) || w_cols == 0u)
		return false;
	uint64_t total_bits = 0u;
	if (__builtin_mul_overflow(w_cols, 32ull, &total_bits))
		return false;
	if ((total_bits % bits) != 0u)
		return false;
	out_in_dim = total_bits / bits;
	return (out_in_dim & 31u) == 0u;
}

inline bool mlx_affine_dims_match(uint64_t w_cols, uint64_t s_cols, uint32_t bits, uint32_t gs)
{
	if (!mlx_affine_bits_supported(bits) || !mlx_affine_group_size_supported(gs) ||
	    w_cols == 0u || s_cols == 0u)
		return false;
	uint64_t in_s = 0u, lhs = 0u, rhs = 0u;
	if (__builtin_mul_overflow(s_cols, static_cast<uint64_t>(gs), &in_s) ||
	    __builtin_mul_overflow(w_cols, 32ull, &lhs) ||
	    __builtin_mul_overflow(in_s, static_cast<uint64_t>(bits), &rhs))
		return false;
	return lhs == rhs;
}

/*
 * True for formats whose weights can be materialized as a contiguous 1D byte
 * buffer via ModelStore::materialize_tensor(); multi-plane / 2D-tiled native
 * formats must use ModelStore::materialize_bundle().
 */
inline bool weight_format_supports_1d_materialize(WeightFormat fmt)
{
	return fmt == WeightFormat::GgmlBlock;
}

/*
 * Return a populated WeightBundle for `tv`. If `tv.bundle.n_planes > 0`,
 * returns `tv.bundle` directly; otherwise promotes a legacy 1-plane GGML
 * TensorView into a 1-plane WeightFormat::GgmlBlock WeightBundle.
 */
WeightBundle weight_bundle_from_tensor_view(const TensorView &tv);

/* Format-aware dequantization of an entire materialized TensorView into FP32. */
int load_weight_f32(const TensorView *tv, std::vector<float> &out);

/*
 * Layout-aware plane byte-span and slicing helpers shared by CPU, Metal, and
 * HIP weight loaders across RowMajor, Tiled2D, InputVec, OutputVec, and
 * OpaqueBlob planes.
 */
int weight_plane_byte_span(const WeightPlane &pl,
			   uint64_t rows,
			   bool is_expert,
			   uint64_t &out_bytes);

int weight_plane_row_slice_span(const WeightPlane &pl,
				uint64_t total_rows,
				uint64_t row_off,
				uint64_t n_rows,
				size_t &out_byte_off,
				size_t &out_byte_len,
				uint16_t *out_row_phase = nullptr);

int weight_plane_expert_slice_span(const WeightPlane &pl,
				   uint64_t rows,
				   uint32_t exp_start,
				   uint32_t n_local,
				   uint64_t &out_exp_stride,
				   size_t &out_byte_off,
				   size_t &out_byte_len);

/* Format-dispatched matrix & 3D expert validation. */
int validate_weight_matrix(const TensorView *tv,
			   uint64_t expected_in,
			   uint64_t expected_out);

int validate_weight_expert(const TensorView *tv,
			   uint64_t expected_in,
			   uint64_t expected_out,
			   uint64_t expected_experts);

/* Format-dispatched zero-copy row slicing and 3D expert 2D slicing. */
[[nodiscard]] int slice_weight_rows(const TensorView &mat, uint64_t row_off, uint64_t n_rows,
                                    TensorView &out);

[[nodiscard]] int slice_weight_expert_2d(const TensorView &t3d, uint32_t expert_idx,
                                         uint64_t row_off, uint64_t n_rows, TensorView &out);

/*
 * Unwrap a materialized 1-expert storage WeightBundle produced by
 * ModelStore::materialize_expert_slice() into a canonical 2D compute
 * WeightBundle [R, K] suitable for dot_weight_row() / dequant_weight_row().
 */
[[nodiscard]] int unwrap_expert_compute_bundle(const WeightBundle &storage_1exp, uint64_t K,
                                               uint64_t R, WeightBundle &out_2d);

inline constexpr size_t kGgmlTypeCount = 26u;

/* Canonical dense index [0, kGgmlTypeCount) for pure GgmlType variants, or -1 otherwise. */
inline int ggml_type_index(GgmlType t)
{
	switch (t) {
	case GgmlType::F32:
		return 0;
	case GgmlType::F16:
		return 1;
	case GgmlType::BF16:
		return 2;
	case GgmlType::Q4_0:
		return 3;
	case GgmlType::Q4_1:
		return 4;
	case GgmlType::Q5_0:
		return 5;
	case GgmlType::Q5_1:
		return 6;
	case GgmlType::Q8_0:
		return 7;
	case GgmlType::Q4_K:
		return 8;
	case GgmlType::Q5_K:
		return 9;
	case GgmlType::Q6_K:
		return 10;
	case GgmlType::IQ4_NL:
		return 11;
	case GgmlType::MXFP4:
		return 12;
	case GgmlType::NVFP4:
		return 13;
	case GgmlType::Q2_K:
		return 14;
	case GgmlType::Q3_K:
		return 15;
	case GgmlType::IQ2_XXS:
		return 16;
	case GgmlType::IQ2_XS:
		return 17;
	case GgmlType::IQ3_XXS:
		return 18;
	case GgmlType::IQ1_S:
		return 19;
	case GgmlType::IQ3_S:
		return 20;
	case GgmlType::IQ2_S:
		return 21;
	case GgmlType::IQ4_XS:
		return 22;
	case GgmlType::IQ1_M:
		return 23;
	case GgmlType::TQ1_0:
		return 24;
	case GgmlType::TQ2_0:
		return 25;
	default:
		return -1;
	}
}

/* Format-dispatched CPU row dequantization and dot product. */
void dequant_weight_row(const WeightBundle &b,
			uint64_t row_idx,
			uint64_t ne0,
			float *out);

float dot_weight_row(const WeightBundle &b,
		     uint64_t row_idx,
		     const float *x,
		     uint64_t ne0);

/* Format-dispatched validation of a materialized 2D WeightBundle (planes non-null & in-bounds). */
int validate_materialized_weight_bundle(const WeightBundle &wb,
					uint64_t expected_in,
					uint64_t expected_out);

/*
 * Pre-validated host-side view of a single or multi-shard PLE n-gram embedding table.
 * Built once at load_model() time so per-token gathers perform O(log n_shards) lookup
 * with zero redundant bundle validation or heap allocations on the hot path.
 */
class PleShardedTable {
public:
	void     clear();
	bool     valid() const { return !shards_.empty() && total_rows_ > 0u; }
	uint64_t head_dim() const { return head_dim_; }
	uint64_t total_rows() const { return total_rows_; }
	size_t   num_shards() const { return shards_.size(); }
	int      init(std::vector<WeightBundle> &&in_shards,
		      const uint64_t *shard_rows,
		      uint64_t expected_head_dim);

private:
	friend int gather_ple_ngram_embeddings_table(const ModelConfig &cfg,
						     const std::vector<int32_t> &tok_hist,
						     uint32_t pos,
						     uint32_t n_tokens,
						     size_t ple_layer_idx,
						     const PleShardedTable &table,
						     float table_scale,
						     float *dst_out);

	std::vector<WeightBundle>        shards_;
	std::vector<uint64_t>            shard_ends_;
	std::vector<const QuantCpuOps *> shard_ops_;
	uint64_t                         head_dim_   = 0u;
	uint64_t                         total_rows_ = 0u;
};

/*
 * Format-agnostic PLE n-gram embedding gather: hashes token history per PLE
 * layer and head, then dequantizes each selected row via QuantCpuOps::dequant_row
 * so GGUF, MLX, FP8, FP4, EXL3, and FITQ (int8row / packedrow) tables share one path.
 */
int gather_ple_ngram_embeddings_table(const ModelConfig &cfg,
				      const std::vector<int32_t> &tok_hist,
				      uint32_t pos,
				      uint32_t n_tokens,
				      size_t ple_layer_idx,
				      const PleShardedTable &table,
				      float table_scale,
				      float *dst_out);

int gather_ple_ngram_embeddings_sharded(const ModelConfig &cfg,
					const std::vector<int32_t> &tok_hist,
					uint32_t pos,
					uint32_t n_tokens,
					size_t ple_layer_idx,
					const WeightBundle *shard_bundles,
					const uint64_t *shard_rows,
					size_t n_shards,
					float table_scale,
					float *dst_out);

int gather_ple_ngram_embeddings_bundle(const ModelConfig &cfg,
				       const std::vector<int32_t> &tok_hist,
				       uint32_t pos,
				       uint32_t n_tokens,
				       size_t ple_layer_idx,
				       const WeightBundle &table_bundle,
				       uint64_t table_rows,
				       float table_scale,
				       float *dst_out);

} /* namespace cinder */

#endif /* CINDER_ENGINE_QUANT_FORMAT_H */
