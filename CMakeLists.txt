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

# L0–L3 zero-GPU store/fit library (mirrors ENGINE_STORE_NAMES + shared zero-GPU utilities)
add_library(cinder_store STATIC
  engine/json.cpp engine/log.cpp engine/net_socket.cpp engine/http_transport.cpp
  engine/engine_options.cpp engine/gguf.cpp engine/gguf_writer.cpp engine/ggml_dequant.cpp
  engine/quant_format.cpp engine/quant_exl3.cpp engine/quant_fp4.cpp engine/quant_fitq.cpp
  engine/quant_awq_gptq.cpp engine/quant_encode.cpp engine/quant_isq.cpp engine/lora.cpp
  engine/hf_config.cpp engine/fitq_store.cpp engine/safetensors_hf.cpp engine/mlx_safetensors.cpp
  engine/fp8_safetensors.cpp engine/fp4_safetensors.cpp engine/exl3_safetensors.cpp
  engine/compressed_tensors_safetensors.cpp engine/awq_gptq_safetensors.cpp engine/model_store.cpp
  engine/weight_materializer.cpp engine/mla_model.cpp engine/rope_math.cpp engine/glm5_model.cpp
  engine/dflash2_model.cpp engine/eagle3_model.cpp engine/encoder_model.cpp engine/encoder_tokenizer.cpp engine/jinja.cpp
  engine/tokenizer.cpp engine/head_screen.cpp engine/calibration.cpp engine/model_memory_geometry.cpp
  engine/model_fit.cpp engine/vision_preprocess.cpp engine/audio_mel.cpp
  engine/http_multipart.cpp engine/ollama_protocol.cpp
  engine/keep_awake.cpp engine/audio_encode_pcm.cpp
)
target_include_directories(cinder_store PUBLIC "${CMAKE_SOURCE_DIR}/src" "${CMAKE_SOURCE_DIR}/engine")
target_link_libraries(cinder_store PUBLIC cinder_common_cxx Threads::Threads)
if(APPLE)
  target_link_libraries(cinder_store PUBLIC "-framework IOKit" "-framework CoreFoundation")
endif()

# Shared Scope storage/lens/steering slice (SQLite-backed; shared by CLI, infer, serve)
add_library(cinder_scope_base STATIC
  engine/scope_lens.cpp engine/scope_store.cpp engine/scope_steer.cpp
)
# engine/scope_lens.cpp includes backend.h -> <macrdna/metal.h> (header-only here; CLI does not link libmacrdna_metal)
target_include_directories(cinder_scope_base PRIVATE "${MACRDNA_INC_DIR}")
target_link_libraries(cinder_scope_base PUBLIC cinder_store sqlite3)
if(APPLE)
  target_link_libraries(cinder_scope_base PUBLIC "-framework Accelerate")
endif()

# CPU execution layer (mirrors ENGINE_CPU_EXTRA_NAMES)
add_library(cinder_cpu STATIC
  engine/kv_block_pool.cpp engine/moe_expert_cache.cpp engine/moe_cold_cpu.cpp
  engine/backend_state_coordinator.cpp engine/model_weight_manifest.cpp engine/scope_capture.cpp
  engine/snapshot_disk_codec.cpp engine/backend_cpu.cpp engine/inkling2_model.cpp
  engine/inkling2_cpu.cpp engine/draft_hybrid.cpp engine/spec_adaptive.cpp
)
target_link_libraries(cinder_cpu PUBLIC cinder_store macrdna::metal)
if(APPLE)
  target_link_libraries(cinder_cpu PUBLIC "-framework Accelerate")
endif()

# Metal backend & modality kernels (mirrors ENGINE_METAL_CORE_NAMES + ENGINE_METAL_MODALITY_NAMES)
add_library(cinder_metal STATIC
  engine/metal_quant_ops.mm engine/metal_quant_exl3.mm engine/metal_quant_fp4.mm
  engine/metal_quant_fitq.mm engine/metal_quant_awq_gptq.mm engine/metal_runtime.mm
  engine/metal_residency.mm engine/sidecar_metal.mm engine/backend_metal.mm
  engine/inkling2_metal.mm engine/calibrate_probe_metal.mm engine/vision_metal.mm
  engine/whisper_metal.mm engine/tts_metal.mm engine/snac_decoder_metal.mm
  engine/kokoro_metal.mm engine/audio_vlm_metal.mm engine/parakeet_metal.mm
)
cinder_configure_objcxx(cinder_metal)
add_dependencies(cinder_metal cinder_metal_embed)
target_include_directories(cinder_metal PUBLIC "${CINDER_GENERATED_INC_DIR}")
target_link_libraries(cinder_metal PUBLIC cinder_cpu macrdna::metal "-framework Metal" "-framework Foundation")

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
target_link_libraries(cinder_modalities PUBLIC cinder_cpu macrdna::metal z)
if(APPLE)
  target_link_libraries(cinder_modalities PUBLIC
    "-framework ImageIO" "-framework CoreGraphics" "-framework AVFoundation"
    "-framework CoreMedia" "-framework CoreVideo" "-framework AudioToolbox"
    "-framework Foundation"
  )
endif()

# Full runtime + HIP backend + scheduler (mirrors ENGINE_FULL_EXTRA_NAMES)
add_library(cinder_full STATIC
  engine/prefix_disk_store.cpp engine/prefix_cache.cpp engine/kv_swap_store.cpp
  engine/grammar.cpp engine/grammar_gbnf.cpp engine/prediction_cursor.cpp
  engine/tool_call.cpp engine/tool_call_grammar.cpp engine/hip_runtime.cpp
  engine/hip_quant_ops.cpp engine/hip_quant_exl3.cpp engine/hip_quant_fp4.cpp
  engine/hip_quant_fitq.cpp engine/hip_quant_awq_gptq.cpp engine/hip_graph_cache.cpp
  engine/sidecar_hip.cpp engine/backend_hip.cpp engine/inkling2_hip.cpp
  engine/sampling.cpp engine/thinking_budget.cpp
  engine/spec_drafter.cpp engine/scheduler.cpp engine/scheduler_topology.cpp
  engine/scheduler_exec.cpp engine/model_session_bootstrap.cpp
  engine/calibrate_probe.cpp engine/calibrate_probe_hip.cpp
)
target_link_libraries(cinder_full PUBLIC cinder_cpu cinder_scope_base cinder_modalities cinder_metal macrdna::metal ${CMAKE_DL_LIBS})

# Serving stack + Scope server (mirrors ENGINE_SERVER_NAMES)
add_library(cinder_server STATIC
  engine/media_ingest.cpp engine/server.cpp engine/server_output_router.cpp
  engine/scope_live.cpp engine/scope_fit.cpp
  engine/scope_jobs.cpp engine/scope_router.cpp engine/scope_server.cpp
  engine/server_openai.cpp engine/server_audio.cpp engine/server_anthropic.cpp
  engine/server_ollama.cpp engine/responses_store.cpp engine/server_responses.cpp
  engine/gpu_watchdog.cpp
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
add_executable(cinder src/cli/cinder_main.cpp)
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
