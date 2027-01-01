/*
 * Cinder: quant/internal/ggml_dequant_internal.h
 *
 * Private IQ codebook tables and super-block decoder declarations shared
 * across src/quant/ggml_dequant*.cpp. Never include outside src/quant/.
 */
#ifndef CINDER_QUANT_GGML_DEQUANT_INTERNAL_H
#define CINDER_QUANT_GGML_DEQUANT_INTERNAL_H

#include "core/model_config.h"

#include <cstdint>

namespace cinder::ggml_dequant_detail
{

inline constexpr uint64_t kSuperBlockElems = 256u;

using SuperBlockFn = void (*)(const uint8_t *blk, float *out);

extern const uint8_t ksigns_iq2xs[128];
extern const uint32_t iq3xxs_grid[256];
extern const uint32_t iq3s_grid[512];
extern const uint64_t iq2xxs_grid[256];
extern const uint64_t iq2xs_grid[512];
extern const uint64_t iq2s_grid[1024];
extern const uint16_t iq1s_grid_packed[2048];

void dequant_block_q2_k(const uint8_t *blk, float *y);
void dequant_block_q3_k(const uint8_t *blk, float *y);
void dequant_block_iq3_xxs(const uint8_t *blk, float *y);
void dequant_block_iq3_s(const uint8_t *blk, float *y);
void dequant_block_iq4_xs(const uint8_t *blk, float *y);
void dequant_block_iq2_xxs(const uint8_t *blk, float *y);
void dequant_block_iq2_xs(const uint8_t *blk, float *y);
void dequant_block_iq2_s(const uint8_t *blk, float *y);
void dequant_block_iq1_s(const uint8_t *blk, float *y);
void dequant_block_iq1_m(const uint8_t *blk, float *y);
void dequant_block_tq1_0(const uint8_t *blk, float *y);
void dequant_block_tq2_0(const uint8_t *blk, float *y);

void dequant_super_blocks(GgmlType type, SuperBlockFn fn, const uint8_t *row_ptr, uint64_t ne0,
                          float *out);

} /* namespace cinder::ggml_dequant_detail */

#endif /* CINDER_QUANT_GGML_DEQUANT_INTERNAL_H */
