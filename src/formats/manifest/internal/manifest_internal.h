/*
 * Cinder: formats/manifest/internal/manifest_internal.h
 *
 * Private weight-manifest validation and block/layer resolution helpers
 * shared across src/formats/manifest/. Never include outside src/formats/manifest/.
 */
#ifndef CINDER_FORMATS_MANIFEST_INTERNAL_H
#define CINDER_FORMATS_MANIFEST_INTERNAL_H

#include "core/model_config.h"
#include "formats/model_store.h"
#include "formats/model_weight_manifest.h"

#include <cstdint>
#include <initializer_list>
#include <string>

namespace cinder::manifest_detail
{

const TensorView *find_tensor_any(const ModelStore &store, const std::string &prefix,
                                  std::initializer_list<const char *> suffixes);

int validate_f32_vector_tensor(const TensorView *tv, uint64_t expected_elems);
int validate_expert_bias_tensor(const TensorView *tv, uint64_t d_out, uint32_t n_experts);
int validate_conv1d_tensor_shape(const TensorView *conv, uint32_t conv_k, uint32_t channels);

int resolve_mhc_block(const ModelStore &store, const ModelConfig &cfg, const std::string &blk_pfx,
                      const std::string &hc_pfx, bool require_inject, MhcWeightManifest &out);

int resolve_mla_attention(const ModelStore &store, const ModelConfig &cfg, const std::string &pfx,
                          MlaAttnWeightManifest &out);

int resolve_glm5_hc_block(const ModelStore &store, const ModelConfig &cfg,
                          const std::string &blk_pfx, const char *site, Glm5HcWeightManifest &out);

int resolve_kda_attention(const ModelStore &store, const ModelConfig &cfg, const std::string &pfx,
                          KdaAttnWeightManifest &out);

int resolve_dsa_indexer(const ModelStore &store, const ModelConfig &cfg, const std::string &pfx,
                        DsaIndexerWeightManifest &out);

int resolve_moe_weights(const ModelStore &store, const ModelConfig &cfg, const std::string &pfx,
                        bool experts_only, uint32_t exp_start, uint32_t exp_end,
                        MoeWeightManifest &out, ModelWeightManifest &manifest);

int resolve_layer_norms_and_ple(const ModelStore &store, const ModelConfig &cfg,
                                uint32_t layer_index, const std::string &pfx, bool is_mtp_layer,
                                LayerWeightManifest &lw, ModelWeightManifest &manifest);

int resolve_layer_attention_mixer(const ModelStore &store, const ModelConfig &cfg,
                                  uint32_t layer_index, const std::string &pfx, bool is_mtp_layer,
                                  LayerWeightManifest &lw, ModelWeightManifest &manifest);

int resolve_layer_weights(const ModelStore &store, const ModelConfig &cfg, uint32_t layer_index,
                          const std::string &pfx, bool is_mtp_layer, bool experts_only,
                          uint32_t exp_start, uint32_t exp_end, LayerWeightManifest &lw,
                          ModelWeightManifest &manifest);

int resolve_mtp_block(const ModelStore &store, const ModelConfig &cfg, MtpWeightManifest &mtp,
                      ModelWeightManifest &manifest);

} /* namespace cinder::manifest_detail */

#endif /* CINDER_FORMATS_MANIFEST_INTERNAL_H */
