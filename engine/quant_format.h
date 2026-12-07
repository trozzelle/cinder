/*
 * Cinder: engine/quant_format.h
 *
 * Format-extensible weight descriptor helpers, format-owned validators,
 * zero-copy multi-plane row/expert slicing, and the CPU quantization
 * operator registry (QuantCpuOps).
 */
#ifndef CINDER_ENGINE_QUANT_FORMAT_H
#define CINDER_ENGINE_QUANT_FORMAT_H

#include "model_config.h"

#include <cstdint>
#include <string>

namespace cinder {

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
};

/* Lookup a registered CPU format handler (built-ins: GgmlBlock, MlxAffine, Fp8Block2D, Exl3, Fp4). */
const QuantCpuOps *find_quant_cpu_ops(WeightFormat fmt);

/*
 * Register an additional format handler (stored by value inside the registry;
 * returns -EINVAL on incomplete ops, -EEXIST if already registered, -ENOSPC if full).
 */
int register_quant_cpu_ops(const QuantCpuOps *ops);

/* Bit-exact IEEE/OCP FP8 E4M3FN -> FP32 scalar decoder (bias 7, max ±448, 0x7F/0xFF NaN). */
float fp8_e4m3fn_to_f32(uint8_t b);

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
int slice_weight_rows(const TensorView &mat,
		      uint64_t row_off,
		      uint64_t n_rows,
		      TensorView &out);

int slice_weight_expert_2d(const TensorView &t3d,
			   uint32_t expert_idx,
			   uint64_t row_off,
			   uint64_t n_rows,
			   TensorView &out);

/* Format-dispatched CPU row dequantization and dot product. */
void dequant_weight_row(const WeightBundle &b,
			uint64_t row_idx,
			uint64_t ne0,
			float *out);

float dot_weight_row(const WeightBundle &b,
		     uint64_t row_idx,
		     const float *x,
		     uint64_t ne0);

/* Format-aware human-readable quant label (e.g. "gguf:q4_k", "mlx:q4_g64", "fp8:block2d", "fp4:nvfp4", "exl3:4b"). */
std::string describe_tensor_format(const TensorView &tv);

} /* namespace cinder */

#endif /* CINDER_ENGINE_QUANT_FORMAT_H */
