find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(CINDER_KERNELS_DIR "${CMAKE_SOURCE_DIR}/kernels")
set(CINDER_GENERATED_INC_DIR "${CMAKE_BINARY_DIR}/generated")
set(CINDER_METAL_EMBED_FILE "${CINDER_GENERATED_INC_DIR}/metal_ops_embedded.inc")
set(CINDER_KERNEL_OUT_DIR "${CMAKE_BINARY_DIR}/engine")

set(CINDER_METAL_KERNEL_SRCS
  "${CINDER_KERNELS_DIR}/shared/metal_params.h"
  "${CINDER_KERNELS_DIR}/metal/core/metal_common.metal"
  "${CINDER_KERNELS_DIR}/metal/core/metal_mma.metal"
  "${CINDER_KERNELS_DIR}/metal/core/metal_norm_rope.metal"
  "${CINDER_KERNELS_DIR}/metal/core/metal_elementwise.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/ggml_decode_blocks.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/ggml_decode_iq_tables_a.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/ggml_decode_iq_tables_b.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/ggml_decode_super.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/quant_ggml.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/quant_ggml_dot.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/quant_ggml_dot_super.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/quant_ggml_embed.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/quant_ggml_gemv.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/quant_ggml_gemv_k.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/quant_ggml_moe.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/quant_ggml_mma.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/quant_mlx.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/quant_fp8.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/quant_exl3.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/quant_fp4.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/fitq_decode_swar.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/fitq_decode_fwht.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/quant_fitq.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/quant_fitq_rot.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/quant_fitq_dot.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/quant_fitq_gemv.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/quant_fitq_moe.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/quant_fitq_moe_grouped.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/quant_awq_gptq.metal"
  "${CINDER_KERNELS_DIR}/metal/modalities/inkling2_ops.metal"
  "${CINDER_KERNELS_DIR}/metal/attn/metal_gqa_attn.metal"
  "${CINDER_KERNELS_DIR}/metal/attn/metal_flash_attn.metal"
  "${CINDER_KERNELS_DIR}/metal/attn/metal_deltanet.metal"
  "${CINDER_KERNELS_DIR}/metal/attn/metal_deltanet_chunk.metal"
  "${CINDER_KERNELS_DIR}/metal/models/mla_ops.metal"
  "${CINDER_KERNELS_DIR}/metal/models/glm5_ops.metal"
  "${CINDER_KERNELS_DIR}/metal/models/encoder_ops.metal"
  "${CINDER_KERNELS_DIR}/metal/modalities/vision_ops.metal"
  "${CINDER_KERNELS_DIR}/metal/modalities/whisper_ops.metal"
  "${CINDER_KERNELS_DIR}/metal/modalities/tts_ops.metal"
  "${CINDER_KERNELS_DIR}/metal/modalities/tts_extra_ops.metal"
  "${CINDER_KERNELS_DIR}/metal/modalities/audio_vlm_ops.metal"
  "${CINDER_KERNELS_DIR}/metal/modalities/parakeet_ops.metal"
  "${CINDER_KERNELS_DIR}/metal/models/lora_ops.metal"
  "${CINDER_KERNELS_DIR}/metal/models/head_screen_ops.metal"
  "${CINDER_KERNELS_DIR}/metal/models/dflash2_ops.metal"
  "${CINDER_KERNELS_DIR}/metal/models/gemma3n_ops.metal"
  "${CINDER_KERNELS_DIR}/metal/models/eagle3_ops.metal"
  "${CINDER_KERNELS_DIR}/metal/models/mamba2_ops.metal"
  "${CINDER_KERNELS_DIR}/metal/models/moe_ops.metal"
  "${CINDER_KERNELS_DIR}/metal/models/qwen4_mhc_ops.metal"
  "${CINDER_KERNELS_DIR}/metal/models/qwen4_qsa_ops.metal"
  "${CINDER_KERNELS_DIR}/metal/models/qwen4_ple_ops.metal"
  "${CINDER_KERNELS_DIR}/metal/models/scope_ops.metal"
  "${CINDER_KERNELS_DIR}/metal/metal_ops.metal"
)

set(CINDER_METAL4_KERNEL_SRCS
  "${CINDER_KERNELS_DIR}/shared/metal_params.h"
  "${CINDER_KERNELS_DIR}/metal/core/metal_common.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/ggml_decode_blocks.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/ggml_decode_iq_tables_a.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/ggml_decode_iq_tables_b.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/ggml_decode_super.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/quant_ggml.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/quant_mlx.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/quant_fp8.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/quant_exl3.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/quant_fp4.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/fitq_decode_swar.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/fitq_decode_fwht.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/quant_fitq.metal"
  "${CINDER_KERNELS_DIR}/metal/quant/quant_awq_gptq.metal"
  "${CINDER_KERNELS_DIR}/metal4/core/metal4_mpp.metal"
  "${CINDER_KERNELS_DIR}/metal4/quant/metal4_quant_ggml.metal"
  "${CINDER_KERNELS_DIR}/metal4/quant/metal4_quant_mlx.metal"
  "${CINDER_KERNELS_DIR}/metal4/quant/metal4_quant_fp8.metal"
  "${CINDER_KERNELS_DIR}/metal4/quant/metal4_quant_exl3.metal"
  "${CINDER_KERNELS_DIR}/metal4/quant/metal4_quant_fp4.metal"
  "${CINDER_KERNELS_DIR}/metal4/quant/metal4_quant_fitq.metal"
  "${CINDER_KERNELS_DIR}/metal4/quant/metal4_quant_awq_gptq.metal"
  "${CINDER_KERNELS_DIR}/metal4/attn/metal4_flash_attn.metal"
  "${CINDER_KERNELS_DIR}/metal4/metal4_ops.metal"
)

set(CINDER_HIP_KERNEL_SRCS
  "${CINDER_KERNELS_DIR}/hip/core/hip_common.hip"
  "${CINDER_KERNELS_DIR}/hip/core/hip_wmma.hip"
  "${CINDER_KERNELS_DIR}/hip/core/hip_norm_rope.hip"
  "${CINDER_KERNELS_DIR}/hip/core/hip_elementwise.hip"
  "${CINDER_KERNELS_DIR}/hip/attn/hip_gqa_attn.hip"
  "${CINDER_KERNELS_DIR}/hip/attn/hip_gqa_paged.hip"
  "${CINDER_KERNELS_DIR}/hip/attn/hip_gqa_paged_attn.hip"
  "${CINDER_KERNELS_DIR}/hip/attn/hip_gqa_splitk.hip"
  "${CINDER_KERNELS_DIR}/hip/attn/hip_flash_attn.hip"
  "${CINDER_KERNELS_DIR}/hip/models/mla_ops.hip"
  "${CINDER_KERNELS_DIR}/hip/models/glm5_ops.hip"
  "${CINDER_KERNELS_DIR}/hip/attn/hip_deltanet.hip"
  "${CINDER_KERNELS_DIR}/hip/attn/hip_deltanet_chunk.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/ggml_decode_iq_tables_a.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/ggml_decode_iq_tables_b.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/ggml_decode_super.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/quant_ggml.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/quant_ggml_dot.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/quant_ggml_dot_super.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/quant_ggml_embed.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/quant_ggml_gemv.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/quant_ggml_gemv_q.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/quant_ggml_gemv_super.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/quant_ggml_moe.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/quant_ggml_wmma_tile.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/quant_ggml_wmma.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/quant_mlx.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/quant_fp8.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/quant_fp4.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/quant_exl3.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/fitq_decode_swar.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/fitq_decode_fwht.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/fitq_decode_wmma.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/quant_fitq.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/quant_fitq_rot.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/quant_fitq_dot.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/quant_fitq_gemv.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/quant_fitq_moe.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/quant_fitq_moe_grouped.hip"
  "${CINDER_KERNELS_DIR}/hip/quant/quant_awq_gptq.hip"
  "${CINDER_KERNELS_DIR}/hip/modalities/vision_ops.hip"
  "${CINDER_KERNELS_DIR}/hip/modalities/whisper_ops.hip"
  "${CINDER_KERNELS_DIR}/hip/modalities/tts_ops.hip"
  "${CINDER_KERNELS_DIR}/hip/modalities/tts_extra_ops.hip"
  "${CINDER_KERNELS_DIR}/hip/modalities/audio_vlm_ops.hip"
  "${CINDER_KERNELS_DIR}/hip/modalities/parakeet_ops.hip"
  "${CINDER_KERNELS_DIR}/hip/modalities/inkling2_ops.hip"
  "${CINDER_KERNELS_DIR}/hip/models/encoder_ops.hip"
  "${CINDER_KERNELS_DIR}/hip/models/lora_ops.hip"
  "${CINDER_KERNELS_DIR}/hip/models/eagle3_ops.hip"
  "${CINDER_KERNELS_DIR}/hip/models/mamba2_ops.hip"
  "${CINDER_KERNELS_DIR}/hip/models/gemma3n_ops.hip"
  "${CINDER_KERNELS_DIR}/hip/models/moe_ops.hip"
  "${CINDER_KERNELS_DIR}/hip/models/moe_group_ops.hip"
  "${CINDER_KERNELS_DIR}/hip/models/qwen4_mhc_ops.hip"
  "${CINDER_KERNELS_DIR}/hip/models/qwen4_qsa_index_ops.hip"
  "${CINDER_KERNELS_DIR}/hip/models/qwen4_qsa_attn_ops.hip"
  "${CINDER_KERNELS_DIR}/hip/models/qwen4_ple_ops.hip"
  "${CINDER_KERNELS_DIR}/hip/models/scope_ops.hip"
  "${CINDER_KERNELS_DIR}/hip/models/head_screen_ops.hip"
  "${CINDER_KERNELS_DIR}/hip/models/head_screen_gather_ops.hip"
  "${CINDER_KERNELS_DIR}/hip/models/dflash2_ops.hip"
  "${CINDER_KERNELS_DIR}/hip/r9700_ops.hip"
)

add_custom_command(
  OUTPUT "${CINDER_METAL_EMBED_FILE}"
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tools/embed_metal_ops.py"
          --root "${CINDER_KERNELS_DIR}"
          --entry "${CINDER_KERNELS_DIR}/metal/metal_ops.metal"
          --output "${CINDER_METAL_EMBED_FILE}"
  DEPENDS "${CMAKE_SOURCE_DIR}/tools/embed_metal_ops.py" ${CINDER_METAL_KERNEL_SRCS}
  COMMENT "Generating metal_ops_embedded.inc"
)
add_custom_target(cinder_metal_embed DEPENDS "${CINDER_METAL_EMBED_FILE}")

if(APPLE)
  set(_metal3_out "${CINDER_KERNEL_OUT_DIR}/metal_ops.metallib")
  set(_metal3_stamp "${_metal3_out}.stamp")
  set(_metal3_cmd
    bash "${CMAKE_SOURCE_DIR}/scripts/compile-metallib.sh"
    metal3.1 "${CINDER_MACOS_MIN_VERSION}" "${CINDER_KERNELS_DIR}"
    "${CINDER_KERNELS_DIR}/metal/metal_ops.metal" "${_metal3_out}" "${_metal3_stamp}"
  )
  if(CINDER_STAGE_KERNELS OR CINDER_STAGE_RELEASE_ARTIFACTS)
    list(APPEND _metal3_cmd "${CMAKE_SOURCE_DIR}/build/engine/metal_ops.metallib")
  endif()
  add_custom_command(
    OUTPUT "${_metal3_stamp}"
    COMMAND ${_metal3_cmd}
    DEPENDS "${CMAKE_SOURCE_DIR}/scripts/compile-metallib.sh" ${CINDER_METAL_KERNEL_SRCS}
    COMMENT "Building Metal 3.1 metallib"
  )
  add_custom_target(cinder_metallib ALL DEPENDS "${_metal3_stamp}")

  set(_metal4_out "${CINDER_KERNEL_OUT_DIR}/metal4_ops.metallib")
  set(_metal4_stamp "${_metal4_out}.stamp")
  set(_metal4_cmd
    bash "${CMAKE_SOURCE_DIR}/scripts/compile-metallib.sh"
    metal4.0 "${CINDER_MACOS_MIN_VERSION}" "${CINDER_KERNELS_DIR}"
    "${CINDER_KERNELS_DIR}/metal4/metal4_ops.metal" "${_metal4_out}" "${_metal4_stamp}"
  )
  if(CINDER_STAGE_KERNELS OR CINDER_STAGE_RELEASE_ARTIFACTS)
    list(APPEND _metal4_cmd "${CMAKE_SOURCE_DIR}/build/engine/metal4_ops.metallib")
  endif()
  add_custom_command(
    OUTPUT "${_metal4_stamp}"
    COMMAND ${_metal4_cmd}
    DEPENDS "${CMAKE_SOURCE_DIR}/scripts/compile-metallib.sh" ${CINDER_METAL4_KERNEL_SRCS}
    COMMENT "Building Metal 4.0 metallib"
  )
  add_custom_target(cinder_metal4_metallib ALL DEPENDS "${_metal4_stamp}")
endif()

if(MACRDNA_FOUND AND EXISTS "${MACRDNA_HIPCC}")
  set(_hsaco_out "${CINDER_KERNEL_OUT_DIR}/r9700_ops.hsaco")
  set(_hsaco_cmd
    bash "${CMAKE_SOURCE_DIR}/scripts/compile-hsaco.sh"
    "${MACRDNA_HIPCC}" "${CINDER_KERNELS_DIR}" "${CINDER_KERNELS_DIR}/hip/r9700_ops.hip"
    "${_hsaco_out}"
  )
  if(CINDER_STAGE_KERNELS OR CINDER_STAGE_RELEASE_ARTIFACTS)
    list(APPEND _hsaco_cmd "${CMAKE_SOURCE_DIR}/build/engine/r9700_ops.hsaco")
  endif()
  add_custom_command(
    OUTPUT "${_hsaco_out}"
    COMMAND ${_hsaco_cmd}
    DEPENDS "${CMAKE_SOURCE_DIR}/scripts/compile-hsaco.sh"
            "${CMAKE_SOURCE_DIR}/scripts/check-hsaco-scratch.sh"
            ${CINDER_HIP_KERNEL_SRCS}
    COMMENT "Building R9700 gfx1201 HIP HSACO"
  )
  add_custom_target(cinder_hsaco DEPENDS "${_hsaco_out}")
endif()

if(MACNV_FOUND AND EXISTS "${MACNV_NVCC}")
  if(CINDER_CUDA_ARCH STREQUAL "auto")
    execute_process(
      COMMAND "${MACNV_STAT}" --sm-arch
      OUTPUT_VARIABLE _cuda_archs
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
    )
    if(NOT _cuda_archs)
      set(_cuda_archs "sm_86")
    endif()
  else()
    set(_cuda_archs "${CINDER_CUDA_ARCH}")
  endif()
  string(STRIP "${_cuda_archs}" _cuda_archs)
  string(REGEX REPLACE "[ \t\r\n;]+" ";" _cuda_arch_list "${_cuda_archs}")

  set(_cubin_outs "")
  foreach(_arch ${_cuda_arch_list})
    if(NOT _arch)
      continue()
    endif()
    string(REPLACE "_" "" _arch_compact "${_arch}")
    set(_cubin_out "${CINDER_KERNEL_OUT_DIR}/cuda_${_arch_compact}_ops.cubin")
    set(_cubin_stage_cmds "")
    if(CINDER_STAGE_KERNELS OR CINDER_STAGE_RELEASE_ARTIFACTS)
      set(_cubin_stage_cmds
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_SOURCE_DIR}/build/engine"
        COMMAND "${CMAKE_COMMAND}" -E copy "${_cubin_out}" "${CMAKE_SOURCE_DIR}/build/engine/cuda_${_arch_compact}_ops.cubin"
      )
    endif()
    add_custom_command(
      OUTPUT "${_cubin_out}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${CINDER_KERNEL_OUT_DIR}"
      COMMAND "${MACNV_NVCC}" -x cu -cubin -std=c++17 "-arch=${_arch}" -O3 --fmad=true
              -Xcompiler -Wall "-I${CINDER_KERNELS_DIR}" "${CINDER_KERNELS_DIR}/hip/r9700_ops.hip" -o "${_cubin_out}"
      ${_cubin_stage_cmds}
      DEPENDS ${CINDER_HIP_KERNEL_SRCS} "${CINDER_KERNELS_DIR}/hip/core/cuda_wmma.cuh"
      COMMENT "Building NVIDIA ${_arch} CUDA cubin"
    )
    list(APPEND _cubin_outs "${_cubin_out}")
  endforeach()
  add_custom_target(cinder_cubin DEPENDS ${_cubin_outs})
endif()
