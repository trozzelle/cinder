#pragma once

#include "backend/hip_mock/hip_mock_harness.h"

#include <cstdint>

namespace cinder::hip_mock_test
{

void write_minimal_qwen3_gguf(const TempFile &tf, uint32_t hd = 16u,
                              GgmlType dense_type = GgmlType::F32, uint32_t d = 32u,
                              uint32_t d_ff = 64u, GgmlType embd_type = GgmlType::F32,
                              uint32_t vocab = 16u, uint32_t nh = 2u, uint32_t nkv = 2u,
                              uint32_t gemma_norms = 0u);

void write_minimal_qwen35_gguf(const TempFile &tf, uint32_t hd = 16u, uint32_t kd = 8u,
                               uint32_t vd = 8u);

void write_minimal_qwen35moe_gguf(const TempFile &tf, uint32_t n_exp = 4u,
                                  GgmlType up_exps_type = GgmlType::F32);

void write_minimal_qwen4exp_mtp_gguf(const TempFile &tf, bool bad_hc_head_norm, uint32_t hd = 16u);

void write_minimal_qwen4exp_ple_qsa_gguf(const TempFile &tf, uint32_t hd = 16u,
                                         uint32_t ple_hd = 16u);

void write_minimal_qwen4exp_mhc_trunk_gguf(const TempFile &tf, uint32_t hc, uint32_t n_layers);

struct MlaGgufSpec {
	bool mtp = false;
	uint32_t D = 64u, H = 4u, nope = 16u, rope = 16u, v = 16u, kvl = 48u, qlora = 32u;
	uint32_t vocab = 16u, dense_ff = 64u, n_exp = 4u, top_k = 2u, d_ff_exp = 32u;
};

void write_minimal_deepseek2_gguf(const TempFile &tf, const MlaGgufSpec &s);

} /* namespace cinder::hip_mock_test */
