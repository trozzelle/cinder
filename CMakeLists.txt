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

# ---------------------------------------------------------------------------
# L5: Modality Static Libraries (ADR 0006: -Isrc [+ -Ikernels], zero -Iengine)
# ---------------------------------------------------------------------------

add_library(cinder_modality_vision STATIC
  src/modalities/vision/vision_preprocess.cpp
  src/modalities/vision/vision_embed_cache.cpp
  src/modalities/vision/vision_cpu.cpp
  src/modalities/vision/vision_hip.cpp
  src/modalities/vision/vision_image.mm
  src/modalities/vision/vision_video.mm
  src/modalities/vision/vision_metal.mm
)
cinder_configure_objcxx(cinder_modality_vision)
target_link_libraries(cinder_modality_vision PUBLIC cinder_backend_metal cinder_backend_hip)
if(APPLE)
  target_link_libraries(cinder_modality_vision PUBLIC
    "-framework ImageIO" "-framework CoreGraphics" "-framework AVFoundation"
    "-framework CoreMedia" "-framework CoreVideo" "-framework Foundation"
  )
endif()

add_library(cinder_modality_audio STATIC
  src/modalities/audio/audio_mel.cpp
  src/modalities/audio/audio_wsola.cpp
  src/modalities/audio/audio_embed_cache.cpp
  src/modalities/audio/audio_decode.mm
  src/modalities/audio/audio_encode.mm
  src/modalities/audio/audio_vlm/audio_vlm_cpu.cpp
  src/modalities/audio/audio_vlm/audio_vlm_hip.cpp
  src/modalities/audio/audio_vlm/audio_vlm_metal.mm
)
cinder_configure_objcxx(cinder_modality_audio)
target_link_libraries(cinder_modality_audio PUBLIC cinder_backend_metal cinder_backend_hip)
if(APPLE)
  target_link_libraries(cinder_modality_audio PUBLIC
    "-framework AVFoundation" "-framework CoreMedia" "-framework CoreVideo"
    "-framework AudioToolbox" "-framework Foundation"
  )
endif()

add_library(cinder_modality_stt STATIC
  src/modalities/stt/whisper/whisper_model.cpp
  src/modalities/stt/whisper/whisper_cpu.cpp
  src/modalities/stt/whisper/whisper_hip.cpp
  src/modalities/stt/whisper/whisper_metal.mm
  src/modalities/stt/parakeet/parakeet_model.cpp
  src/modalities/stt/parakeet/parakeet_cpu.cpp
  src/modalities/stt/parakeet/parakeet_hip.cpp
  src/modalities/stt/parakeet/parakeet_metal.mm
)
cinder_configure_objcxx(cinder_modality_stt)
target_link_libraries(cinder_modality_stt PUBLIC cinder_modality_audio)

add_library(cinder_modality_tts STATIC
  src/modalities/tts/core/tts_voice_cache.cpp
  src/modalities/tts/core/tts_clone_cpu.cpp
  src/modalities/tts/core/tts_cpu.cpp
  src/modalities/tts/core/tts_hip.cpp
  src/modalities/tts/core/tts_metal.mm
  src/modalities/tts/kokoro/kokoro_g2p.cpp
  src/modalities/tts/kokoro/kokoro_tts_model.cpp
  src/modalities/tts/kokoro/kokoro_cpu.cpp
  src/modalities/tts/kokoro/kokoro_hip.cpp
  src/modalities/tts/kokoro/kokoro_metal.mm
  src/modalities/tts/orpheus/orpheus_tts_model.cpp
  src/modalities/tts/qwen3/qwen3_tts_model.cpp
  src/modalities/tts/snac/snac_decoder_cpu.cpp
  src/modalities/tts/snac/snac_decoder_hip.cpp
  src/modalities/tts/snac/snac_decoder_metal.mm
)
cinder_configure_objcxx(cinder_modality_tts)
target_link_libraries(cinder_modality_tts PUBLIC cinder_modality_audio z)

add_library(cinder_modality_inkling2 STATIC
  src/modalities/inkling2/inkling2_model.cpp
  src/modalities/inkling2/inkling2_cpu.cpp
  src/modalities/inkling2/inkling2_hip.cpp
  src/modalities/inkling2/inkling2_metal.mm
)
cinder_configure_objcxx(cinder_modality_inkling2)
target_link_libraries(cinder_modality_inkling2 PUBLIC cinder_backend_metal cinder_backend_hip)

add_library(cinder_modalities INTERFACE)
target_link_libraries(cinder_modalities INTERFACE
  cinder_backend_cpu
  cinder_modality_vision
  cinder_modality_audio
  cinder_modality_stt
  cinder_modality_tts
  cinder_modality_inkling2
)

# Shared Scope storage/lens/steering slice (SQLite-backed; shared by CLI, infer, serve)
add_library(cinder_scope_base STATIC
  engine/scope_lens.cpp engine/scope_store.cpp engine/scope_steer.cpp
)
# engine/scope_lens.cpp includes backend/common/backend.h -> <macrdna/metal.h> (header-only here; CLI does not link libmacrdna_metal)
target_include_directories(cinder_scope_base PUBLIC "${CMAKE_SOURCE_DIR}/engine")
target_include_directories(cinder_scope_base PRIVATE "${MACRDNA_INC_DIR}")
target_link_libraries(cinder_scope_base PUBLIC cinder_fit sqlite3)
if(APPLE)
  target_link_libraries(cinder_scope_base PUBLIC "-framework Accelerate")
endif()

# Transitional CPU execution umbrella (bridges cinder_backend_cpu + remaining Phase 3 runtime modules)
add_library(cinder_cpu STATIC
  engine/draft_hybrid.cpp engine/spec_adaptive.cpp
)
target_include_directories(cinder_cpu PUBLIC "${CMAKE_SOURCE_DIR}/engine")
target_link_libraries(cinder_cpu PUBLIC cinder_backend_cpu cinder_modality_inkling2)

# Transitional Metal umbrella (bridges cinder_backend_metal + modalities + remaining Phase 3 probe)
add_library(cinder_metal STATIC
  engine/calibrate_probe_metal.mm
)
cinder_configure_objcxx(cinder_metal)
target_include_directories(cinder_metal PUBLIC "${CMAKE_SOURCE_DIR}/engine")
target_link_libraries(cinder_metal PUBLIC cinder_backend_metal cinder_cpu cinder_modalities)

# Full runtime + scheduler (remaining Phase 3 runtime modules)
add_library(cinder_full STATIC
  engine/prefix_disk_store.cpp engine/prefix_cache.cpp engine/kv_swap_store.cpp
  engine/spec_drafter.cpp engine/scheduler.cpp
  engine/scheduler_topology.cpp engine/scheduler_exec.cpp
  engine/model_session_bootstrap.cpp engine/calibrate_probe.cpp
  engine/calibrate_probe_hip.cpp
)
target_include_directories(cinder_full PUBLIC "${CMAKE_SOURCE_DIR}/engine")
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
target_link_libraries(cinder_cli PUBLIC cinder_fit cinder_scope_base)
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
