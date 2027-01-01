#pragma once

#include "backend/hip_mock/hip_mock_harness.h"

#include <string>

namespace cinder::hip_mock_test
{

/* Quant shard */
void test_hip_quant_registry();
void test_hip_mlx_end_to_end(const std::string &mock_lib_path, const std::string &hsaco_path,
                             mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_fp8_quant_registry();
void test_hip_fp8_end_to_end(const std::string &mock_lib_path, const std::string &hsaco_path,
                             mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_wmma_registry();
void test_hip_ggml_superblock_registry();
void test_hip_exl3_registry();
void test_hip_fp4_registry();
void test_hip_awq_gptq_registry();
void test_hip_fitq_registry();
void test_hip_fitq_ple_end_to_end(const std::string &mock_lib_path, const std::string &hsaco_path,
                                  mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_fitq_moe_chunk_cap(const std::string &mock_lib_path, const std::string &hsaco_path,
                                 mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_slice_plan_regressions(const std::string &mock_lib_path,
                                     const std::string &hsaco_path, mock_hip_state *(*get_state)(),
                                     void (*reset_state)());
void test_hip_lora_4quadrant_regressions(const std::string &mock_lib_path,
                                         const std::string &hsaco_path,
                                         mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_fp4_end_to_end(const std::string &mock_lib_path, const std::string &hsaco_path,
                             mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_wmma_backend(const std::string &mock_lib_path, const std::string &hsaco_path,
                           mock_hip_state *(*get_state)(), void (*reset_state)());

/* Graphs shard */
void test_hip_stage1b_prefill_dispatch(const std::string &mock_lib_path,
                                       const std::string &hsaco_path,
                                       mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_graph_api_and_env(const std::string &mock_lib_path);
void test_hip_graph_cache(const std::string &mock_lib_path, mock_hip_state *(*get_state)(),
                          void (*reset_state)());
void test_hip_graph_decode(const std::string &mock_lib_path, const std::string &hsaco_path,
                           mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_graph_split_k_shapes(const std::string &mock_lib_path, const std::string &hsaco_path,
                                   mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_gqa_splitk_grouped(const std::string &mock_lib_path, const std::string &hsaco_path,
                                 mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_graph_invalidation(const std::string &mock_lib_path, const std::string &hsaco_path,
                                 mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_graph_eager_fallback(const std::string &mock_lib_path, const std::string &hsaco_path,
                                   mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_graph_disabled_and_ineligible(const std::string &mock_lib_path,
                                            const std::string &hsaco_path,
                                            mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_graph_per_backend_option(const std::string &mock_lib_path,
                                       const std::string &hsaco_path,
                                       mock_hip_state *(*get_state)(), void (*reset_state)());

/* Models shard */
void test_hip_mla(const std::string &mock_lib_path, const std::string &hsaco_path,
                  mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_glm5(const std::string &mock_lib_path, const std::string &hsaco_path,
                   mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_dflash2(const std::string &mock_lib_path, const std::string &hsaco_path,
                      mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_dflash2_mhc_target(const std::string &mock_lib_path, const std::string &hsaco_path,
                                 mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_dflash2_edge_cases_and_engine(const std::string &mock_lib_path,
                                            const std::string &hsaco_path,
                                            mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_same_gpu_mtp_engine(const std::string &mock_lib_path, const std::string &hsaco_path,
                                  mock_hip_state *(*get_state)(), void (*reset_state)());
void test_artifact_path_layouts();
void test_hip_chunked_h2d_upload(const std::string &mock_lib_path, const std::string &hsaco_path,
                                 mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_kv_recurrent_compression(const std::string &mock_lib_path,
                                       const std::string &hsaco_path,
                                       mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_head_screen(const std::string &mock_lib_path, const std::string &hsaco_path,
                          mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_swa_ring_and_rope(const std::string &lib, const std::string &hsaco,
                                mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_mock_gemma_1_2_3(const std::string &lib, const std::string &hsaco,
                               mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_mock_phi3(const std::string &lib, const std::string &hsaco,
                        mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_mock_gptoss(const std::string &lib, const std::string &hsaco,
                          mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_mock_llama4(const std::string &lib, const std::string &hsaco,
                          mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_mock_gemma4(const std::string &lib, const std::string &hsaco,
                          mock_hip_state *(*get_state)(), void (*reset_state)());
void test_hip_mock_ws1d(const std::string &lib, const std::string &hsaco,
                        mock_hip_state *(*get_state)(), void (*reset_state)());

/* Core shard */
void run_core_lifecycle_tests(const HipMockContext &ctx);
void run_core_multislot_tests(const HipMockContext &ctx);
void run_core_paged_kv_tests_a(const HipMockContext &ctx);
void run_core_paged_kv_tests_b(const HipMockContext &ctx);
void run_core_vram_and_errors_tests(const HipMockContext &ctx);

namespace gptoss_mock
{
bool register_signatures(void *mock);
}

namespace swa_mock
{
inline constexpr int kKvWriteRing = 19, kAttnSliding = 23, kAttnRing = 24, kFlashSliding = 19,
		     kFlashRing = 20;
inline constexpr int kKvWriteIndRing = 15, kAttnIndSliding = 19, kAttnIndRing = 20;
inline constexpr int kRopeInvFreq = 6, kRopeMscale = 7, kRopeIndInvFreq = 6, kRopeIndMscale = 7;

bool register_swa_signatures(void *mock);
float arg_f32(unsigned long long bits);
std::vector<const mock_hip_launch_record *> launches_of(const mock_hip_state *s, const char *name);
} // namespace swa_mock

} /* namespace cinder::hip_mock_test */
