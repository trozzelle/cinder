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

# Narrow public header seam (include/cinder/)
add_library(cinder_public_headers INTERFACE)
target_include_directories(cinder_public_headers INTERFACE "${CMAKE_SOURCE_DIR}/include")

# L0: src/base
include(src/base/http_transport/sources.cmake)
include(src/base/log/sources.cmake)
include(src/base/net_socket/sources.cmake)
add_library(cinder_base STATIC
  src/base/audio_encode_pcm.cpp src/base/gpu_watchdog.cpp src/base/http_multipart.cpp
  ${CINDER_HTTP_TRANSPORT_SRCS} src/base/json.cpp src/base/keep_awake.cpp
  ${CINDER_LOG_SRCS} ${CINDER_NET_SOCKET_SRCS} src/base/ollama_protocol.cpp
  src/base/webui_static.cpp
)
target_include_directories(cinder_base PUBLIC "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(cinder_base PUBLIC cinder_common_cxx cinder_public_headers Threads::Threads)
if(APPLE)
  target_link_libraries(cinder_base PUBLIC "-framework IOKit" "-framework CoreFoundation")
endif()

# L1: src/core
include(src/core/engine_options/sources.cmake)
add_library(cinder_core STATIC
  ${CINDER_ENGINE_OPTIONS_SRCS}
  src/core/glm5_model.cpp src/core/mla_model.cpp
  src/core/rope_math.cpp src/core/snapshot_disk_codec.cpp
)
target_link_libraries(cinder_core PUBLIC cinder_base)

# L2Q: src/quant
add_library(cinder_quant STATIC
  src/quant/ggml_dequant.cpp src/quant/ggml_dequant_iq_tables_s.cpp
  src/quant/ggml_dequant_iq_tables_x.cpp src/quant/ggml_dequant_superblocks.cpp
  src/quant/quant_awq_gptq.cpp src/quant/quant_encode.cpp
  src/quant/quant_exl3.cpp src/quant/quant_fitq.cpp src/quant/quant_fitq_slice.cpp
  src/quant/quant_format.cpp src/quant/quant_slice_plan.cpp
  src/quant/quant_fp4.cpp src/quant/quant_fp8.cpp src/quant/quant_ggml.cpp
  src/quant/quant_mlx.cpp src/quant/quant_ple.cpp
)
target_link_libraries(cinder_quant PUBLIC cinder_core)

# L2F: src/formats
include(src/formats/dflash2/sources.cmake)
include(src/formats/fitq/sources.cmake)
include(src/formats/gguf/sources.cmake)
include(src/formats/hf_config/sources.cmake)
include(src/formats/manifest/sources.cmake)
add_library(cinder_formats STATIC
  src/formats/awq_gptq_safetensors.cpp src/formats/compressed_tensors_safetensors.cpp
  src/formats/eagle3_model.cpp src/formats/encoder_model.cpp
  src/formats/exl3_safetensors.cpp src/formats/fp4_safetensors.cpp
  src/formats/fp8_safetensors.cpp src/formats/gguf_writer.cpp
  src/formats/lora.cpp src/formats/lora_bind.cpp src/formats/mlx_safetensors.cpp
  src/formats/model_store.cpp
  src/formats/safetensors_hf.cpp src/formats/weight_materializer.cpp
  ${CINDER_DFLASH2_SRCS}
  ${CINDER_FITQ_SRCS}
  ${CINDER_GGUF_SRCS}
  ${CINDER_HF_CONFIG_SRCS}
  ${CINDER_MANIFEST_SRCS}
)
target_link_libraries(cinder_formats PUBLIC cinder_quant)

# L2T: src/text
include(src/text/grammar/sources.cmake)
include(src/text/jinja/sources.cmake)
include(src/text/tokenizer/sources.cmake)
include(src/text/tool_call/sources.cmake)
add_library(cinder_text STATIC
  src/text/encoder_tokenizer.cpp
  ${CINDER_GRAMMAR_SRCS}
  src/text/grammar_gbnf.cpp
  ${CINDER_JINJA_SRCS}
  src/text/prediction_cursor.cpp src/text/sampling.cpp
  src/text/thinking_budget.cpp
  ${CINDER_TOKENIZER_SRCS}
  ${CINDER_TOOL_CALL_SRCS}
  src/text/tool_call_grammar.cpp
)
target_link_libraries(cinder_text PUBLIC cinder_formats)

# L3: src/fit
include(src/fit/model_fit/sources.cmake)

add_library(cinder_fit STATIC
  src/fit/calibration.cpp src/fit/head_screen.cpp
  ${CINDER_MODEL_FIT_SRCS}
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

include(src/backend/cpu/sources.cmake)
add_library(cinder_backend_cpu STATIC
  ${CINDER_BACKEND_CPU_SRCS}
)
target_link_libraries(cinder_backend_cpu PUBLIC cinder_backend_common)
if(APPLE)
  target_link_libraries(cinder_backend_cpu PUBLIC "-framework Accelerate")
endif()

include(src/backend/metal/sources.cmake)
add_library(cinder_backend_metal STATIC
  ${CINDER_BACKEND_METAL_SRCS}
)
cinder_configure_objcxx(cinder_backend_metal)
add_dependencies(cinder_backend_metal cinder_metal_embed)
target_include_directories(cinder_backend_metal PUBLIC "${CINDER_GENERATED_INC_DIR}" "${CMAKE_SOURCE_DIR}/kernels")
target_link_libraries(cinder_backend_metal PUBLIC cinder_backend_common "-framework Metal" "-framework Foundation")

include(src/backend/hip/sources.cmake)
add_library(cinder_backend_hip STATIC
  ${CINDER_BACKEND_HIP_SRCS}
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

include(src/modalities/tts/core/hip/sources.cmake)
include(src/modalities/tts/core/metal/sources.cmake)
add_library(cinder_modality_tts STATIC
  src/modalities/tts/core/tts_voice_cache.cpp
  src/modalities/tts/core/tts_clone_cpu.cpp
  src/modalities/tts/core/tts_cpu.cpp
  ${CINDER_TTS_HIP_SRCS}
  ${CINDER_TTS_METAL_SRCS}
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

include(src/modalities/inkling2/hip/sources.cmake)
include(src/modalities/inkling2/metal/sources.cmake)
add_library(cinder_modality_inkling2 STATIC
  src/modalities/inkling2/inkling2_model.cpp
  src/modalities/inkling2/inkling2_cpu.cpp
  ${CINDER_INKLING2_HIP_SRCS}
  ${CINDER_INKLING2_METAL_SRCS}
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

# ---------------------------------------------------------------------------
# L3S: Zero-GPU Scope Storage & Artifacts (ADR 0006: -Isrc ONLY, zero GPU)
# ---------------------------------------------------------------------------
include(src/scope/store/sources.cmake)

add_library(cinder_scope_store STATIC
  ${CINDER_SCOPE_STORE_SRCS}
)
target_link_libraries(cinder_scope_store PUBLIC cinder_text sqlite3)
if(APPLE)
  target_link_libraries(cinder_scope_store PUBLIC "-framework Accelerate")
endif()

# ---------------------------------------------------------------------------
# L6: Runtime (Scheduler, Prefix/KV Caches, Speculation, Calibration, Session)
# ---------------------------------------------------------------------------
include(src/runtime/scheduler/sources.cmake)

add_library(cinder_runtime STATIC
  ${CINDER_SCHEDULER_SPLIT_SRCS}
  src/runtime/cache/prefix_disk_store.cpp
  src/runtime/cache/prefix_cache.cpp
  src/runtime/cache/kv_swap_store.cpp
  src/runtime/spec/draft_hybrid.cpp
  src/runtime/spec/spec_adaptive.cpp
  src/runtime/spec/spec_drafter.cpp
  src/runtime/calibrate/calibrate_probe.cpp
  src/runtime/calibrate/calibrate_probe_metal.mm
  src/runtime/calibrate/calibrate_probe_hip.cpp
  src/runtime/session/model_session_bootstrap.cpp
  src/runtime/session/scope_lens_exec.cpp
)
cinder_configure_objcxx(cinder_runtime)
target_link_libraries(cinder_runtime PUBLIC
  cinder_backend_cpu
  cinder_backend_metal
  cinder_backend_hip
  cinder_modalities
  cinder_scope_store
)

# ---------------------------------------------------------------------------
# L7: Scope Engine/Server, HTTP Serving Stack, Zero-GPU CLI
# ---------------------------------------------------------------------------
include(src/scope/fit/sources.cmake)
include(src/scope/jobs/sources.cmake)
include(src/scope/router/sources.cmake)
add_library(cinder_scope STATIC
  ${CINDER_SCOPE_FIT_SRCS}
  ${CINDER_SCOPE_JOBS_SRCS}
  src/scope/scope_live.cpp
  ${CINDER_SCOPE_ROUTER_SRCS}
  src/scope/scope_server.cpp
  src/scope/scope_server_hooks.cpp
)
target_link_libraries(cinder_scope PUBLIC cinder_runtime cinder_scope_store)

include(src/server/sources.cmake)

add_library(cinder_server STATIC
  src/server/media_ingest.cpp
  src/server/responses_store.cpp
  ${CINDER_SERVER_SPLIT_SRCS}
  src/server/server_output_router.cpp
  src/server/routes/server_openai.cpp
  src/server/routes/server_audio.cpp
  src/server/routes/server_anthropic.cpp
  src/server/routes/server_ollama.cpp
  src/server/routes/server_responses.cpp
)
set_source_files_properties(src/server/routes/server_ollama.cpp PROPERTIES
  COMPILE_DEFINITIONS "CINDER_VERSION_STRING=\"${CINDER_VERSION}\";CINDER_BUILD_ID=\"${CINDER_BUILD_ID}\""
)
target_link_libraries(cinder_server PUBLIC cinder_runtime cinder_scope)

include(src/cli/bench/sources.cmake)
include(src/cli/device_pool/sources.cmake)
include(src/cli/models/sources.cmake)
include(src/cli/router/sources.cmake)
include(src/cli/router_config/sources.cmake)
include(src/cli/scope/sources.cmake)

add_library(cinder_cli STATIC
  src/cli/cinder_paths.cpp src/cli/cinder_daemon_check.cpp src/cli/cinder_doctor.cpp
  ${CINDER_CLI_MODELS_SRCS} src/cli/cinder_toml.cpp ${CINDER_CLI_ROUTER_CONFIG_SRCS}
  ${CINDER_CLI_DEVICE_POOL_SRCS} ${CINDER_CLI_ROUTER_SRCS} src/cli/cinder_ollama_store.cpp
  src/cli/cinder_chat.cpp src/cli/cinder_transcribe.cpp src/cli/cinder_speak.cpp
  src/cli/cinder_service.cpp ${CINDER_CLI_SCOPE_SRCS} src/cli/cinder_power.cpp
  src/cli/cinder_http_client.cpp ${CINDER_CLI_BENCH_SRCS} src/cli/cinder_launch.cpp
  src/cli/cinder_merge.cpp src/cli/cinder_quantize_safetensors.cpp
  src/cli/cinder_quantize_gguf.cpp src/cli/cinder_quantize.cpp
  src/cli/cinder_calibrate.cpp src/cli/cinder_mcp_protocol.cpp src/cli/cinder_mcp.cpp
)
set_source_files_properties(src/cli/cinder_paths.cpp PROPERTIES
  COMPILE_DEFINITIONS "CINDER_VERSION_STRING=\"${CINDER_VERSION}\";CINDER_BUILD_ID=\"${CINDER_BUILD_ID}\""
)
target_link_libraries(cinder_cli PUBLIC cinder_fit cinder_scope_store)
if(APPLE)
  target_link_libraries(cinder_cli PUBLIC "-framework Accelerate")
endif()

# ---------------------------------------------------------------------------
# L8: Executables (apps/)
# ---------------------------------------------------------------------------
add_executable(cinder apps/cinder/cinder_main.cpp)
target_link_libraries(cinder PRIVATE cinder_cli)
if(APPLE)
  target_link_options(cinder PRIVATE "-Wl,-headerpad_max_install_names")
endif()
_cinder_stage_exe(cinder)

add_executable(cinder-infer apps/cinder-infer/main.cpp)
target_link_libraries(cinder-infer PRIVATE cinder_runtime cinder_scope_store)
if(APPLE)
  add_dependencies(cinder-infer cinder_metallib cinder_metal4_metallib)
  target_link_options(cinder-infer PRIVATE "-Wl,-rpath,@executable_path/../../lib" "-Wl,-headerpad_max_install_names")
endif()
_cinder_stage_exe(cinder-infer)

add_executable(cinder-serve apps/cinder-serve/serve_main.cpp)
target_link_libraries(cinder-serve PRIVATE cinder_server)
if(APPLE)
  add_dependencies(cinder-serve cinder_metallib cinder_metal4_metallib)
  target_link_options(cinder-serve PRIVATE "-Wl,-rpath,@executable_path/../../lib" "-Wl,-headerpad_max_install_names")
endif()
_cinder_stage_exe(cinder-serve)

add_subdirectory(tests)
