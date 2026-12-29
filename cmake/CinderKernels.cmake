find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(CINDER_KERNELS_DIR "${CMAKE_SOURCE_DIR}/engine/kernels")
set(CINDER_GENERATED_INC_DIR "${CMAKE_BINARY_DIR}/generated")
set(CINDER_METAL_EMBED_FILE "${CINDER_GENERATED_INC_DIR}/metal_ops_embedded.inc")
set(CINDER_KERNEL_OUT_DIR "${CMAKE_BINARY_DIR}/engine")

set(CINDER_METAL_KERNEL_SRCS
  "${CINDER_KERNELS_DIR}/metal_params.h"
  "${CINDER_KERNELS_DIR}/metal_common.metal"
  "${CINDER_KERNELS_DIR}/metal_mma.metal"
  "${CINDER_KERNELS_DIR}/quant_ggml.metal"
  "${CINDER_KERNELS_DIR}/quant_mlx.metal"
  "${CINDER_KERNELS_DIR}/quant_fp8.metal"
  "${CINDER_KERNELS_DIR}/quant_exl3.metal"
  "${CINDER_KERNELS_DIR}/quant_fp4.metal"
  "${CINDER_KERNELS_DIR}/quant_fitq.metal"
  "${CINDER_KERNELS_DIR}/quant_awq_gptq.metal"
  "${CINDER_KERNELS_DIR}/inkling2_ops.metal"
  "${CINDER_KERNELS_DIR}/metal_flash_attn.metal"
  "${CINDER_KERNELS_DIR}/metal_deltanet_chunk.metal"
  "${CINDER_KERNELS_DIR}/mla_ops.metal"
  "${CINDER_KERNELS_DIR}/glm5_ops.metal"
  "${CINDER_KERNELS_DIR}/encoder_ops.metal"
  "${CINDER_KERNELS_DIR}/vision_ops.metal"
  "${CINDER_KERNELS_DIR}/whisper_ops.metal"
  "${CINDER_KERNELS_DIR}/tts_ops.metal"
  "${CINDER_KERNELS_DIR}/tts_extra_ops.metal"
  "${CINDER_KERNELS_DIR}/audio_vlm_ops.metal"
  "${CINDER_KERNELS_DIR}/parakeet_ops.metal"
  "${CINDER_KERNELS_DIR}/lora_ops.metal"
  "${CINDER_KERNELS_DIR}/head_screen_ops.metal"
  "${CINDER_KERNELS_DIR}/dflash2_ops.metal"
  "${CINDER_KERNELS_DIR}/gemma3n_ops.metal"
  "${CINDER_KERNELS_DIR}/eagle3_ops.metal"
  "${CINDER_KERNELS_DIR}/mamba2_ops.metal"
  "${CINDER_KERNELS_DIR}/metal_ops.metal"
)

set(CINDER_METAL4_KERNEL_SRCS
  "${CINDER_KERNELS_DIR}/metal_params.h"
  "${CINDER_KERNELS_DIR}/metal_common.metal"
  "${CINDER_KERNELS_DIR}/quant_ggml.metal"
  "${CINDER_KERNELS_DIR}/quant_mlx.metal"
  "${CINDER_KERNELS_DIR}/quant_fp8.metal"
  "${CINDER_KERNELS_DIR}/quant_exl3.metal"
  "${CINDER_KERNELS_DIR}/quant_fp4.metal"
  "${CINDER_KERNELS_DIR}/quant_fitq.metal"
  "${CINDER_KERNELS_DIR}/quant_awq_gptq.metal"
  "${CINDER_KERNELS_DIR}/metal4_mpp.metal"
  "${CINDER_KERNELS_DIR}/metal4_quant_ggml.metal"
  "${CINDER_KERNELS_DIR}/metal4_quant_mlx.metal"
  "${CINDER_KERNELS_DIR}/metal4_quant_fp8.metal"
  "${CINDER_KERNELS_DIR}/metal4_quant_exl3.metal"
  "${CINDER_KERNELS_DIR}/metal4_quant_fp4.metal"
  "${CINDER_KERNELS_DIR}/metal4_quant_fitq.metal"
  "${CINDER_KERNELS_DIR}/metal4_quant_awq_gptq.metal"
  "${CINDER_KERNELS_DIR}/metal4_flash_attn.metal"
  "${CINDER_KERNELS_DIR}/metal4_ops.metal"
)

set(CINDER_HIP_KERNEL_SRCS
  "${CINDER_KERNELS_DIR}/hip_common.hip"
  "${CINDER_KERNELS_DIR}/hip_wmma.hip"
  "${CINDER_KERNELS_DIR}/hip_flash_attn.hip"
  "${CINDER_KERNELS_DIR}/mla_ops.hip"
  "${CINDER_KERNELS_DIR}/glm5_ops.hip"
  "${CINDER_KERNELS_DIR}/hip_deltanet_chunk.hip"
  "${CINDER_KERNELS_DIR}/quant_ggml.hip"
  "${CINDER_KERNELS_DIR}/quant_mlx.hip"
  "${CINDER_KERNELS_DIR}/quant_fp8.hip"
  "${CINDER_KERNELS_DIR}/quant_fp4.hip"
  "${CINDER_KERNELS_DIR}/quant_exl3.hip"
  "${CINDER_KERNELS_DIR}/quant_fitq.hip"
  "${CINDER_KERNELS_DIR}/quant_awq_gptq.hip"
  "${CINDER_KERNELS_DIR}/vision_ops.hip"
  "${CINDER_KERNELS_DIR}/whisper_ops.hip"
  "${CINDER_KERNELS_DIR}/tts_ops.hip"
  "${CINDER_KERNELS_DIR}/tts_extra_ops.hip"
  "${CINDER_KERNELS_DIR}/audio_vlm_ops.hip"
  "${CINDER_KERNELS_DIR}/parakeet_ops.hip"
  "${CINDER_KERNELS_DIR}/inkling2_ops.hip"
  "${CINDER_KERNELS_DIR}/encoder_ops.hip"
  "${CINDER_KERNELS_DIR}/lora_ops.hip"
  "${CINDER_KERNELS_DIR}/eagle3_ops.hip"
  "${CINDER_KERNELS_DIR}/mamba2_ops.hip"
  "${CINDER_KERNELS_DIR}/gemma3n_ops.hip"
  "${CINDER_KERNELS_DIR}/r9700_ops.hip"
)

add_custom_command(
  OUTPUT "${CINDER_METAL_EMBED_FILE}"
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tools/embed_metal_ops.py"
          --root "${CINDER_KERNELS_DIR}"
          --entry "${CINDER_KERNELS_DIR}/metal_ops.metal"
          --output "${CINDER_METAL_EMBED_FILE}"
  DEPENDS "${CMAKE_SOURCE_DIR}/tools/embed_metal_ops.py" ${CINDER_METAL_KERNEL_SRCS}
  COMMENT "Generating metal_ops_embedded.inc"
)
add_custom_target(cinder_metal_embed DEPENDS "${CINDER_METAL_EMBED_FILE}")

if(APPLE)
  set(_metal3_stage "")
  set(_metal4_stage "")
  if(CINDER_STAGE_RELEASE_ARTIFACTS)
    set(_metal3_stage "${CMAKE_SOURCE_DIR}/build/engine/metal_ops.metallib")
    set(_metal4_stage "${CMAKE_SOURCE_DIR}/build/engine/metal4_ops.metallib")
  endif()

  set(_metal3_out "${CINDER_KERNEL_OUT_DIR}/metal_ops.metallib")
  add_custom_command(
    OUTPUT "${_metal3_out}"
    COMMAND bash "${CMAKE_SOURCE_DIR}/scripts/compile-metallib.sh"
            metal3.1 "${CINDER_MACOS_MIN_VERSION}" "${CINDER_KERNELS_DIR}"
            "${CINDER_KERNELS_DIR}/metal_ops.metal" "${_metal3_out}" ${_metal3_stage}
    DEPENDS "${CMAKE_SOURCE_DIR}/scripts/compile-metallib.sh" ${CINDER_METAL_KERNEL_SRCS}
    COMMENT "Building Metal 3.1 metallib"
  )
  add_custom_target(cinder_metallib ALL DEPENDS "${_metal3_out}")

  set(_metal4_out "${CINDER_KERNEL_OUT_DIR}/metal4_ops.metallib")
  add_custom_command(
    OUTPUT "${_metal4_out}"
    COMMAND bash "${CMAKE_SOURCE_DIR}/scripts/compile-metallib.sh"
            metal4.0 "${CINDER_MACOS_MIN_VERSION}" "${CINDER_KERNELS_DIR}"
            "${CINDER_KERNELS_DIR}/metal4_ops.metal" "${_metal4_out}" ${_metal4_stage}
    DEPENDS "${CMAKE_SOURCE_DIR}/scripts/compile-metallib.sh" ${CINDER_METAL4_KERNEL_SRCS}
    COMMENT "Building Metal 4.0 metallib"
  )
  add_custom_target(cinder_metal4_metallib ALL DEPENDS "${_metal4_out}")
endif()

if(MACRDNA_FOUND AND EXISTS "${MACRDNA_HIPCC}")
  set(_hsaco_stage "")
  if(CINDER_STAGE_RELEASE_ARTIFACTS)
    set(_hsaco_stage "${CMAKE_SOURCE_DIR}/build/engine/r9700_ops.hsaco")
  endif()
  set(_hsaco_out "${CINDER_KERNEL_OUT_DIR}/r9700_ops.hsaco")
  add_custom_command(
    OUTPUT "${_hsaco_out}"
    COMMAND bash "${CMAKE_SOURCE_DIR}/scripts/compile-hsaco.sh"
            "${MACRDNA_HIPCC}" "${CINDER_KERNELS_DIR}" "${CINDER_KERNELS_DIR}/r9700_ops.hip"
            "${_hsaco_out}" ${_hsaco_stage}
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
    string(REPLACE " " ";" _cuda_arch_list "${_cuda_archs}")
  else()
    set(_cuda_arch_list ${CINDER_CUDA_ARCH})
  endif()

  set(_cubin_outs "")
  foreach(_arch ${_cuda_arch_list})
    string(REPLACE "_" "" _arch_compact "${_arch}")
    set(_cubin_out "${CINDER_KERNEL_OUT_DIR}/cuda_${_arch_compact}_ops.cubin")
    add_custom_command(
      OUTPUT "${_cubin_out}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${CINDER_KERNEL_OUT_DIR}"
      COMMAND "${MACNV_NVCC}" -x cu -cubin -std=c++17 "-arch=${_arch}" -O3 --fmad=true
              -Xcompiler -Wall "-I${CINDER_KERNELS_DIR}" "${CINDER_KERNELS_DIR}/r9700_ops.hip" -o "${_cubin_out}"
      DEPENDS ${CINDER_HIP_KERNEL_SRCS} "${CINDER_KERNELS_DIR}/cuda_wmma.cuh"
      COMMENT "Building NVIDIA ${_arch} CUDA cubin"
    )
    list(APPEND _cubin_outs "${_cubin_out}")
  endforeach()
  add_custom_target(cinder_cubin DEPENDS ${_cubin_outs})
endif()
