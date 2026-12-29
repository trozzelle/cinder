cmake_minimum_required(VERSION 3.25)
project(Cinder LANGUAGES C CXX)
if(APPLE)
  enable_language(OBJCXX)
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
include(CinderOptions)
find_package(Threads REQUIRED)
enable_testing()

if(CINDER_ENABLE_FUZZ)
  include(CinderTesting)
  add_subdirectory(tests)
  return()
endif()

find_package(Macrdna REQUIRED)
find_package(Macnv QUIET)
include(CinderKernels)
include(CinderTui)
include(CinderTesting)

function(_cinder_stage_exe target)
  if(CINDER_STAGE_RELEASE_ARTIFACTS)
    add_custom_command(TARGET "${target}" POST_BUILD
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_SOURCE_DIR}/build"
      COMMAND "${CMAKE_COMMAND}" -E rm -f "${CMAKE_SOURCE_DIR}/build/${target}"
      COMMAND "${CMAKE_COMMAND}" -E copy "$<TARGET_FILE:${target}>" "${CMAKE_SOURCE_DIR}/build/${target}"
    )
  endif()
endfunction()

# ---------------------------------------------------------------------------
# L0–L3 Zero-GPU Layered Static Libraries (ADR 0006: -Isrc ONLY, zero GPU/engine)
# ---------------------------------------------------------------------------

# L0: src/base
add_library(cinder_base STATIC
  src/base/audio_encode_pcm.cpp src/base/gpu_watchdog.cpp src/base/http_multipart.cpp
  src/base/http_transport.cpp src/base/json.cpp src/base/keep_awake.cpp
  src/base/log.cpp src/base/net_socket.cpp src/base/ollama_protocol.cpp
)
target_include_directories(cinder_base PUBLIC "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(cinder_base PUBLIC cinder_common_cxx Threads::Threads)
if(APPLE)
  target_link_libraries(cinder_base PUBLIC "-framework IOKit" "-framework CoreFoundation")
endif()

# L1: src/core
add_library(cinder_core STATIC
  src/core/engine_options.cpp src/core/glm5_model.cpp src/core/mla_model.cpp
  src/core/rope_math.cpp src/core/snapshot_disk_codec.cpp
)
target_link_libraries(cinder_core PUBLIC cinder_base)

# L2Q: src/quant
add_library(cinder_quant STATIC
  src/quant/ggml_dequant.cpp src/quant/quant_awq_gptq.cpp src/quant/quant_encode.cpp
  src/quant/quant_exl3.cpp src/quant/quant_fitq.cpp src/quant/quant_format.cpp
  src/quant/quant_fp4.cpp
)
target_link_libraries(cinder_quant PUBLIC cinder_core)

# L2F: src/formats
add_library(cinder_formats STATIC
  src/formats/awq_gptq_safetensors.cpp src/formats/compressed_tensors_safetensors.cpp
  src/formats/dflash2_model.cpp src/formats/eagle3_model.cpp src/formats/encoder_model.cpp
  src/formats/exl3_safetensors.cpp src/formats/fitq_store.cpp src/formats/fp4_safetensors.cpp
  src/formats/fp8_safetensors.cpp src/formats/gguf.cpp src/formats/gguf_writer.cpp
  src/formats/hf_config.cpp src/formats/lora.cpp src/formats/mlx_safetensors.cpp
  src/formats/model_store.cpp src/formats/model_weight_manifest.cpp
  src/formats/safetensors_hf.cpp src/formats/weight_materializer.cpp
)
target_link_libraries(cinder_formats PUBLIC cinder_quant)

# L2T: src/text
add_library(cinder_text STATIC
  src/text/encoder_tokenizer.cpp src/text/grammar.cpp src/text/grammar_gbnf.cpp
  src/text/jinja.cpp src/text/prediction_cursor.cpp src/text/sampling.cpp
  src/text/thinking_budget.cpp src/text/tokenizer.cpp src/text/tool_call.cpp
  src/text/tool_call_grammar.cpp
)
target_link_libraries(cinder_text PUBLIC cinder_formats)

# L3: src/fit
add_library(cinder_fit STATIC
  src/fit/calibration.cpp src/fit/head_screen.cpp src/fit/model_fit.cpp
  src/fit/model_memory_geometry.cpp src/fit/quant_isq.cpp
)
target_link_libraries(cinder_fit PUBLIC cinder_text)

# ---------------------------------------------------------------------------
# L4: Compute Backend Static Libraries (ADR 0006: -Isrc [+ -Ikernels], zero -Iengine)
# ---------------------------------------------------------------------------

add_library(cinder_backend_common STATIC
  src/backend/common/backend_state_coordinator.cpp
  src/backend/common/kv_block_pool.cpp
  src/backend/common/moe_cold_cpu.cpp
  src/backend/common/moe_expert_cache.cpp
  src/backend/common/scope_capture.cpp
)
target_link_libraries(cinder_backend_common PUBLIC cinder_fit macrdna::metal)

add_library(cinder_backend_cpu STATIC
  src/backend/cpu/backend_cpu.cpp
)
target_link_libraries(cinder_backend_cpu PUBLIC cinder_backend_common)
if(APPLE)
  target_link_libraries(cinder_backend_cpu PUBLIC "-framework Accelerate")
endif()

add_library(cinder_backend_metal STATIC
  src/backend/metal/backend_metal.mm
  src/backend/metal/metal_runtime.mm
  src/backend/metal/metal_residency.mm
  src/backend/metal/sidecar_metal.mm
  src/backend/metal/quant/metal_quant_ops.mm
  src/backend/metal/quant/metal_quant_awq_gptq.mm
  src/backend/metal/quant/metal_quant_exl3.mm
  src/backend/metal/quant/metal_quant_fitq.mm
  src/backend/metal/quant/metal_quant_fp4.mm
)
cinder_configure_objcxx(cinder_backend_metal)
add_dependencies(cinder_backend_metal cinder_metal_embed)
target_include_directories(cinder_backend_metal PUBLIC "${CINDER_GENERATED_INC_DIR}" "${CMAKE_SOURCE_DIR}/kernels")
target_link_libraries(cinder_backend_metal PUBLIC cinder_backend_common "-framework Metal" "-framework Foundation")

add_library(cinder_backend_hip STATIC
  src/backend/hip/backend_hip.cpp
  src/backend/hip/hip_runtime.cpp
  src/backend/hip/hip_graph_cache.cpp
  src/backend/hip/sidecar_hip.cpp
  src/backend/hip/quant/hip_quant_ops.cpp
  src/backend/hip/quant/hip_quant_awq_gptq.cpp
  src/backend/hip/quant/hip_quant_exl3.cpp
  src/backend/hip/quant/hip_quant_fitq.cpp
  src/backend/hip/quant/hip_quant_fp4.cpp
)
target_link_libraries(cinder_backend_hip PUBLIC cinder_backend_common ${CMAKE_DL_LIBS})

# Transitional umbrella bridging L3 fit + remaining Phase 2c engine/{vision_preprocess,audio_mel}
add_library(cinder_store STATIC
  engine/vision_preprocess.cpp engine/audio_mel.cpp
)
target_include_directories(cinder_store PUBLIC "${CMAKE_SOURCE_DIR}/engine")
target_link_libraries(cinder_store PUBLIC cinder_fit)

# Shared Scope storage/lens/steering slice (SQLite-backed; shared by CLI, infer, serve)
add_library(cinder_scope_base STATIC
  engine/scope_lens.cpp engine/scope_store.cpp engine/scope_steer.cpp
)
# engine/scope_lens.cpp includes backend/common/backend.h -> <macrdna/metal.h> (header-only here; CLI does not link libmacrdna_metal)
target_include_directories(cinder_scope_base PRIVATE "${MACRDNA_INC_DIR}")
target_link_libraries(cinder_scope_base PUBLIC cinder_store sqlite3)
if(APPLE)
  target_link_libraries(cinder_scope_base PUBLIC "-framework Accelerate")
endif()

# Transitional CPU execution umbrella (bridges cinder_backend_cpu + remaining Phase 2c/3 CPU modules)
add_library(cinder_cpu STATIC
  engine/inkling2_model.cpp engine/inkling2_cpu.cpp
  engine/draft_hybrid.cpp engine/spec_adaptive.cpp
)
target_link_libraries(cinder_cpu PUBLIC cinder_backend_cpu cinder_store)

# Transitional Metal umbrella (bridges cinder_backend_metal + remaining Phase 2c/3 Metal modules)
add_library(cinder_metal STATIC
  engine/inkling2_metal.mm engine/calibrate_probe_metal.mm engine/vision_metal.mm
  engine/whisper_metal.mm engine/tts_metal.mm engine/snac_decoder_metal.mm
  engine/kokoro_metal.mm engine/audio_vlm_metal.mm engine/parakeet_metal.mm
)
cinder_configure_objcxx(cinder_metal)
target_link_libraries(cinder_metal PUBLIC cinder_backend_metal cinder_cpu)

# Non-Metal modality codecs & CPU/HIP modality backends
add_library(cinder_modalities STATIC
  engine/vision_image.mm engine/vision_video.mm engine/vision_cpu.cpp engine/vision_hip.cpp
  engine/vision_embed_cache.cpp engine/audio_decode.mm engine/audio_encode.mm
  engine/audio_embed_cache.cpp engine/audio_vlm_cpu.cpp engine/audio_vlm_hip.cpp
  engine/whisper_cpu.cpp engine/whisper_model.cpp engine/whisper_hip.cpp
  engine/parakeet_cpu.cpp engine/parakeet_model.cpp engine/parakeet_hip.cpp
  engine/audio_wsola.cpp engine/tts_voice_cache.cpp
  engine/tts_clone_cpu.cpp engine/tts_cpu.cpp engine/qwen3_tts_model.cpp
  engine/snac_decoder_cpu.cpp engine/orpheus_tts_model.cpp engine/kokoro_g2p.cpp
  engine/kokoro_cpu.cpp engine/kokoro_tts_model.cpp engine/tts_hip.cpp
  engine/snac_decoder_hip.cpp engine/kokoro_hip.cpp
)
cinder_configure_objcxx(cinder_modalities)
target_link_libraries(cinder_modalities PUBLIC cinder_cpu cinder_backend_hip z)
if(APPLE)
  target_link_libraries(cinder_modalities PUBLIC
    "-framework ImageIO" "-framework CoreGraphics" "-framework AVFoundation"
    "-framework CoreMedia" "-framework CoreVideo" "-framework AudioToolbox"
    "-framework Foundation"
  )
endif()

# Full runtime + scheduler (bridges cinder_backend_hip + remaining Phase 3 runtime modules)
add_library(cinder_full STATIC
  engine/prefix_disk_store.cpp engine/prefix_cache.cpp engine/kv_swap_store.cpp
  engine/inkling2_hip.cpp engine/spec_drafter.cpp engine/scheduler.cpp
  engine/scheduler_topology.cpp engine/scheduler_exec.cpp
  engine/model_session_bootstrap.cpp engine/calibrate_probe.cpp
  engine/calibrate_probe_hip.cpp
)
target_link_libraries(cinder_full PUBLIC cinder_cpu cinder_scope_base cinder_modalities cinder_metal cinder_backend_hip)

# Serving stack + Scope server (mirrors ENGINE_SERVER_NAMES)
add_library(cinder_server STATIC
  engine/media_ingest.cpp engine/server.cpp engine/server_output_router.cpp
  engine/scope_live.cpp engine/scope_fit.cpp
  engine/scope_jobs.cpp engine/scope_router.cpp engine/scope_server.cpp
  engine/server_openai.cpp engine/server_audio.cpp engine/server_anthropic.cpp
  engine/server_ollama.cpp engine/responses_store.cpp engine/server_responses.cpp
)
set_source_files_properties(engine/server_ollama.cpp PROPERTIES
  COMPILE_DEFINITIONS "CINDER_VERSION_STRING=\"${CINDER_VERSION}\";CINDER_BUILD_ID=\"${CINDER_BUILD_ID}\""
)
target_link_libraries(cinder_server PUBLIC cinder_full cinder_scope_base)

# Zero-GPU CLI library (mirrors CLI_ALL_OBJS)
add_library(cinder_cli STATIC
  src/cli/cinder_paths.cpp src/cli/cinder_daemon_check.cpp src/cli/cinder_doctor.cpp
  src/cli/cinder_models.cpp src/cli/cinder_toml.cpp src/cli/cinder_router_config.cpp
  src/cli/cinder_device_pool.cpp src/cli/cinder_router.cpp src/cli/cinder_ollama_store.cpp
  src/cli/cinder_chat.cpp src/cli/cinder_transcribe.cpp src/cli/cinder_speak.cpp
  src/cli/cinder_service.cpp src/cli/cinder_scope.cpp src/cli/cinder_power.cpp
  src/cli/cinder_http_client.cpp src/cli/cinder_bench.cpp src/cli/cinder_launch.cpp
  src/cli/cinder_merge.cpp src/cli/cinder_quantize_safetensors.cpp
  src/cli/cinder_quantize_gguf.cpp src/cli/cinder_quantize.cpp
  src/cli/cinder_calibrate.cpp src/cli/cinder_mcp_protocol.cpp src/cli/cinder_mcp.cpp
)
set_source_files_properties(src/cli/cinder_paths.cpp PROPERTIES
  COMPILE_DEFINITIONS "CINDER_VERSION_STRING=\"${CINDER_VERSION}\";CINDER_BUILD_ID=\"${CINDER_BUILD_ID}\""
)
target_link_libraries(cinder_cli PUBLIC cinder_store cinder_scope_base)
if(APPLE)
  target_link_libraries(cinder_cli PUBLIC "-framework Accelerate")
endif()

# Executables
add_executable(cinder apps/cinder/cinder_main.cpp)
target_link_libraries(cinder PRIVATE cinder_cli)
if(APPLE)
  target_link_options(cinder PRIVATE "-Wl,-headerpad_max_install_names")
endif()
_cinder_stage_exe(cinder)

add_executable(cinder-infer engine/main.cpp)
target_link_libraries(cinder-infer PRIVATE cinder_full cinder_scope_base)
if(APPLE)
  add_dependencies(cinder-infer cinder_metallib cinder_metal4_metallib)
  target_link_options(cinder-infer PRIVATE "-Wl,-rpath,@executable_path/../../lib" "-Wl,-headerpad_max_install_names")
endif()
_cinder_stage_exe(cinder-infer)

add_executable(cinder-serve engine/serve_main.cpp)
target_link_libraries(cinder-serve PRIVATE cinder_server)
if(APPLE)
  add_dependencies(cinder-serve cinder_metallib cinder_metal4_metallib)
  target_link_options(cinder-serve PRIVATE "-Wl,-rpath,@executable_path/../../lib" "-Wl,-headerpad_max_install_names")
endif()
_cinder_stage_exe(cinder-serve)

add_subdirectory(tests)
