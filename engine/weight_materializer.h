/*
 * Cinder: engine/weight_materializer.h
 *
 * ADR 0002 format-agnostic host weight materialization helpers
 * (dequantizing via ModelStore::materialize_bundle + validate_materialized_weight_bundle
 * + dequant_weight_row with overflow and finiteness checks).
 */
#ifndef CINDER_ENGINE_WEIGHT_MATERIALIZER_H
#define CINDER_ENGINE_WEIGHT_MATERIALIZER_H

#include "model_store.h"

#include <cstddef>
#include <string>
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

} /* namespace cinder */

#endif /* CINDER_ENGINE_WEIGHT_MATERIALIZER_H */
