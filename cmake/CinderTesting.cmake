include(CMakeParseArguments)

function(cinder_add_test)
  cmake_parse_arguments(ARG "" "NAME" "SRCS;LIBS;LABELS;ARGS;SHARDS;DEPENDS_TARGETS;DEFINES" ${ARGN})
  if(NOT ARG_NAME OR NOT ARG_SRCS)
    message(FATAL_ERROR "cinder_add_test requires NAME and SRCS")
  endif()

  add_executable("${ARG_NAME}" ${ARG_SRCS})
  cinder_configure_objcxx("${ARG_NAME}")
  target_include_directories("${ARG_NAME}" PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_SOURCE_DIR}/src"
    "${CMAKE_SOURCE_DIR}/kernels"
  )
  target_link_libraries("${ARG_NAME}" PRIVATE cinder_common_cxx ${ARG_LIBS} Threads::Threads)
  if(ARG_DEFINES)
    target_compile_definitions("${ARG_NAME}" PRIVATE ${ARG_DEFINES})
  endif()
  if(ARG_DEPENDS_TARGETS)
    add_dependencies("${ARG_NAME}" ${ARG_DEPENDS_TARGETS})
  endif()
  if(APPLE AND "metal" IN_LIST ARG_LABELS)
    add_dependencies("${ARG_NAME}" cinder_metallib cinder_metal4_metallib)
  endif()
  if("cpu" IN_LIST ARG_LABELS AND TARGET cinder_asan_cpu_tests)
    add_dependencies(cinder_asan_cpu_tests "${ARG_NAME}")
  endif()
  if("metal" IN_LIST ARG_LABELS AND TARGET cinder_asan_metal_tests)
    add_dependencies(cinder_asan_metal_tests "${ARG_NAME}")
  endif()

  if(ARG_SHARDS)
    foreach(_spec ${ARG_SHARDS})
      string(FIND "${_spec}" ":" _colon)
      string(SUBSTRING "${_spec}" 0 ${_colon} _suffix)
      math(EXPR _after "${_colon} + 1")
      string(SUBSTRING "${_spec}" ${_after} -1 _arg_str)
      separate_arguments(_shard_args UNIX_COMMAND "${_arg_str}")
      set(_tname "${ARG_NAME}-${_suffix}")
      add_test(NAME "${_tname}" COMMAND "${ARG_NAME}" ${_shard_args} WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
      if(ARG_LABELS)
        set_tests_properties("${_tname}" PROPERTIES LABELS "${ARG_LABELS}")
      endif()
    endforeach()
  else()
    add_test(NAME "${ARG_NAME}" COMMAND "${ARG_NAME}" ${ARG_ARGS} WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    if(ARG_LABELS)
      set_tests_properties("${ARG_NAME}" PROPERTIES LABELS "${ARG_LABELS}")
    endif()
  endif()
endfunction()

function(cinder_probe_libfuzzer out_var)
  if(DEFINED CINDER_HAS_LIBFUZZER)
    set(${out_var} "${CINDER_HAS_LIBFUZZER}" PARENT_SCOPE)
    return()
  endif()
  set(_probe_src "${CMAKE_BINARY_DIR}/_libfuzzer_probe.cpp")
  file(WRITE "${_probe_src}"
    "#include <cstddef>\n#include <cstdint>\nextern \"C\" int LLVMFuzzerTestOneInput(const uint8_t*, size_t){return 0;}\n")
  try_compile(_has_fuzzer
    "${CMAKE_BINARY_DIR}/_libfuzzer_probe_build"
    SOURCES "${_probe_src}"
    COMPILE_DEFINITIONS "-fsanitize=fuzzer-no-link,address,undefined"
    LINK_OPTIONS "-fsanitize=fuzzer,address,undefined"
  )
  set(CINDER_HAS_LIBFUZZER "${_has_fuzzer}" CACHE BOOL "Compiler supports libFuzzer")
  set(${out_var} "${_has_fuzzer}" PARENT_SCOPE)
endfunction()

function(cinder_add_fuzz_target)
  cmake_parse_arguments(ARG "" "NAME" "SRCS" ${ARGN})
  cinder_probe_libfuzzer(_has_libfuzzer)
  add_executable("${ARG_NAME}" ${ARG_SRCS})
  target_include_directories("${ARG_NAME}" PRIVATE
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src"
    "${CMAKE_SOURCE_DIR}/tests"
  )
  target_link_libraries("${ARG_NAME}" PRIVATE cinder_common_cxx Threads::Threads)
  if(NOT APPLE)
    target_compile_definitions("${ARG_NAME}" PRIVATE _GNU_SOURCE)
  endif()
  if(_has_fuzzer)
    target_compile_options("${ARG_NAME}" PRIVATE -O1 -gline-tables-only -fsanitize=fuzzer-no-link,address,undefined -fno-omit-frame-pointer)
    target_link_options("${ARG_NAME}" PRIVATE -fsanitize=fuzzer,address,undefined)
    add_test(
      NAME "${ARG_NAME}"
      COMMAND "${ARG_NAME}" "-max_total_time=${CINDER_FUZZ_SECONDS}"
              "-artifact_prefix=${CMAKE_CURRENT_BINARY_DIR}/${ARG_NAME}-"
              -print_final_stats=1
    )
  else()
    target_compile_definitions("${ARG_NAME}" PRIVATE CINDER_FUZZ_STANDALONE=1)
    target_compile_options("${ARG_NAME}" PRIVATE -O1 -gline-tables-only -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options("${ARG_NAME}" PRIVATE -fsanitize=address,undefined)
    add_test(NAME "${ARG_NAME}" COMMAND "${ARG_NAME}")
  endif()
  set_tests_properties("${ARG_NAME}" PROPERTIES LABELS "fuzz")
endfunction()
