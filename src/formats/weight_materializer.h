/*
 * Cinder: engine/weight_materializer.h
 *
 * ADR 0002 format-agnostic host weight materialization helpers
 * (dequantizing via ModelStore::materialize_bundle + validate_materialized_weight_bundle
 * + dequant_weight_row with overflow and finiteness checks).
 */
#ifndef CINDER_ENGINE_WEIGHT_MATERIALIZER_H
#define CINDER_ENGINE_WEIGHT_MATERIALIZER_H

#include "formats/model_store.h"
#include "formats/safetensors_hf.h"

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace cinder
{

int materialize_f32_rows(const ModelStore &store, const TensorView &tv, size_t rows, size_t cols,
                         std::vector<float> &out, std::string *err = nullptr);

int materialize_f32_rows(const ModelStore &store, const std::string &name, size_t rows, size_t cols,
                         std::vector<float> &out, std::string *err = nullptr);

int load_f32_1d(const ModelStore &store, const std::string &name, size_t expected_len,
                std::vector<float> &out, bool optional = false, std::string *err = nullptr);

int load_f32_2d(const ModelStore &store, const std::string &name, size_t expected_rows,
                size_t expected_cols, std::vector<float> &out, std::string *err = nullptr);

/*
 * Materialize one expert's 1D F32/F16/BF16 bias or scale vector [n_elems] as FP32
 * via ModelStore::materialize_bundle() (ADR 0002 compliant; never calls materialize_tensor()).
 */
int load_expert_vec_f32(const ModelStore &store, const TensorView &tv, uint32_t expert_id,
                        uint32_t n_elems, std::vector<std::vector<uint8_t>> &plane_scratch,
                        std::vector<float> &out, std::string *err = nullptr);

int load_expert_vec_f32(const ModelStore &store, const TensorView &tv, uint32_t expert_id,
                        uint32_t n_elems, std::vector<float> &out, std::string *err = nullptr);

const SafetensorsRawTensor *
find_safetensor_alias(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
                      const std::string &stem);

const SafetensorsRawTensor *
find_safetensor_alias(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
                      const std::vector<std::string> &candidates);

int decode_raw_safetensor_f32(const SafetensorsRawTensor &rt, std::vector<float> &out,
                              std::string *err = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_WEIGHT_MATERIALIZER_H */
