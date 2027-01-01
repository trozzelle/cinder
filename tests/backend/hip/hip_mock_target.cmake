cinder_add_test(
  NAME test_engine_hip_mock
  SRCS
    backend/hip_mock/hip_mock_awq_gptq_registry_a.cpp
    backend/hip_mock/hip_mock_awq_gptq_registry_b.cpp
    backend/hip_mock/hip_mock_core_lifecycle.cpp
    backend/hip_mock/hip_mock_core_multislot.cpp
    backend/hip_mock/hip_mock_core_paged_kv_a.cpp
    backend/hip_mock/hip_mock_core_paged_kv_b.cpp
    backend/hip_mock/hip_mock_core_vram_and_errors.cpp
    backend/hip_mock/hip_mock_dflash2_a.cpp
    backend/hip_mock/hip_mock_dflash2_b.cpp
    backend/hip_mock/hip_mock_dflash2_helpers.cpp
    backend/hip_mock/hip_mock_exl3_registry_a.cpp
    backend/hip_mock/hip_mock_exl3_registry_b.cpp
    backend/hip_mock/hip_mock_exl3_registry_c.cpp
    backend/hip_mock/hip_mock_fitq_e2e.cpp
    backend/hip_mock/hip_mock_fitq_helpers.cpp
    backend/hip_mock/hip_mock_fitq_moe_and_fp4_e2e.cpp
    backend/hip_mock/hip_mock_fitq_registry_a.cpp
    backend/hip_mock/hip_mock_fitq_registry_b.cpp
    backend/hip_mock/hip_mock_fitq_registry_c.cpp
    backend/hip_mock/hip_mock_fp4_registry.cpp
    backend/hip_mock/hip_mock_fp8_e2e.cpp
    backend/hip_mock/hip_mock_fp8_registry.cpp
    backend/hip_mock/hip_mock_gemma4.cpp
    backend/hip_mock/hip_mock_gemma_1_2_3.cpp
    backend/hip_mock/hip_mock_ggml_superblock.cpp
    backend/hip_mock/hip_mock_glm5.cpp
    backend/hip_mock/hip_mock_glm5_helpers.cpp
    backend/hip_mock/hip_mock_gptoss.cpp
    backend/hip_mock/hip_mock_graph_cache.cpp
    backend/hip_mock/hip_mock_graph_decode.cpp
    backend/hip_mock/hip_mock_graph_helpers.cpp
    backend/hip_mock/hip_mock_graph_lifecycle.cpp
    backend/hip_mock/hip_mock_harness.cpp
    backend/hip_mock/hip_mock_head_screen.cpp
    backend/hip_mock/hip_mock_kv_compression_and_paths.cpp
    backend/hip_mock/hip_mock_llama4.cpp
    backend/hip_mock/hip_mock_main.cpp
    backend/hip_mock/hip_mock_mla.cpp
    backend/hip_mock/hip_mock_mlx_e2e.cpp
    backend/hip_mock/hip_mock_phi3.cpp
    backend/hip_mock/hip_mock_quant_dispatch.cpp
    backend/hip_mock/hip_mock_quant_ggml_mlx.cpp
    backend/hip_mock/hip_mock_slice_plan.cpp
    backend/hip_mock/hip_mock_slice_plan_lora.cpp
    backend/hip_mock/hip_mock_stage1b_prefill.cpp
    backend/hip_mock/hip_mock_swa_ring_and_rope.cpp
    backend/hip_mock/hip_mock_synth_gguf.cpp
    backend/hip_mock/hip_mock_wmma_backend.cpp
    backend/hip_mock/hip_mock_wmma_helpers.cpp
    backend/hip_mock/hip_mock_wmma_registry_a.cpp
    backend/hip_mock/hip_mock_wmma_registry_b.cpp
    backend/hip_mock/hip_mock_ws1d_a.cpp
    backend/hip_mock/hip_mock_ws1d_b.cpp
  LIBS cinder_runtime
  LABELS cpu
  SHARDS
    "quant:$<TARGET_FILE:test_mock_hip> --suite=quant"
    "graphs:$<TARGET_FILE:test_mock_hip> --suite=graphs"
    "models:$<TARGET_FILE:test_mock_hip> --suite=models"
    "core:$<TARGET_FILE:test_mock_hip> --suite=core"
  DEPENDS_TARGETS test_mock_hip
)
