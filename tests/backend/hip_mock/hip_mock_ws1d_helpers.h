#pragma once

#include "backend/hip_mock/hip_mock_harness.h"

#include <cstdint>
#include <string>

namespace cinder::hip_mock_test::ws1d_mock
{

bool register_signatures(void *mock);
void write_minimax_gguf(const std::string &path, uint32_t d = 64u, uint32_t nh = 4u,
                        uint32_t nkv = 2u, uint32_t hd = 16u, uint32_t rdim = 8u,
                        uint32_t n_exp = 8u, uint32_t top_k = 2u, uint32_t d_ff_exp = 32u,
                        uint32_t vocab = 32u, uint32_t n_layers = 2u);
void write_command_r_gguf(const std::string &path, uint32_t d = 128u, uint32_t nh = 4u,
                          uint32_t nkv = 2u, uint32_t hd = 32u, uint32_t d_ff = 192u,
                          uint32_t vocab = 4096u, uint32_t n_layers = 2u,
                          float logit_scale = 0.0625f);
void write_command_a_gguf(const std::string &path, uint32_t d = 64u, uint32_t nh = 4u,
                          uint32_t nkv = 2u, uint32_t hd = 16u, uint32_t d_ff = 96u,
                          uint32_t vocab = 32u, uint32_t n_layers = 4u,
                          uint32_t sliding_window = 4u, uint32_t swa_pattern = 4u,
                          float logit_scale = 0.125f);
int count_log(const mock_hip_launch_record *log, int n, const char *name);
int first_log_index(const mock_hip_launch_record *log, int n, const char *name);

} /* namespace cinder::hip_mock_test::ws1d_mock */
