if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "RelWithDebInfo" CACHE STRING "Build type (Debug, RelWithDebInfo, Release)" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(APPLE)
  set(CMAKE_OBJCXX_STANDARD 20)
  set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
  set(CMAKE_OBJCXX_EXTENSIONS OFF)
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Never define -DNDEBUG in RelWithDebInfo/Release builds: Cinder's Makefile never sets -DNDEBUG
# and tests/ relies on assert(...) remaining active under -Werror.
foreach(_flag_var
  CMAKE_C_FLAGS_RELWITHDEBINFO
  CMAKE_CXX_FLAGS_RELWITHDEBINFO
  CMAKE_OBJCXX_FLAGS_RELWITHDEBINFO
  CMAKE_C_FLAGS_RELEASE
  CMAKE_CXX_FLAGS_RELEASE
  CMAKE_OBJCXX_FLAGS_RELEASE
)
  if(DEFINED ${_flag_var})
    string(REGEX REPLACE "(^|[ \t]+)-DNDEBUG([ \t]+|$)" " " "${_flag_var}" "${${_flag_var}}")
    string(STRIP "${${_flag_var}}" "${_flag_var}")
  endif()
endforeach()

option(CINDER_ENABLE_ASAN "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(CINDER_ENABLE_FUZZ "Build zero-GPU fuzz targets only (Linux/macOS)" OFF)
option(CINDER_ENABLE_COVERAGE "Enable LLVM source-based coverage" OFF)
option(CINDER_STAGE_RELEASE_ARTIFACTS "Copy release binaries to repo build/ for install-prefix.sh compatibility" OFF)
option(CINDER_STAGE_KERNELS "Copy compiled GPU kernels to repo build/engine/ for in-tree runtime/test discovery" ON)
option(CINDER_LINK_COMPILE_COMMANDS "Create repo-root compile_commands.json symlink to active build preset" ON)

if(CMAKE_EXPORT_COMPILE_COMMANDS AND CINDER_LINK_COMPILE_COMMANDS AND NOT CINDER_ENABLE_FUZZ)
  if(NOT "${CMAKE_BINARY_DIR}" STREQUAL "${CMAKE_SOURCE_DIR}")
    set(_cinder_cc_link "${CMAKE_SOURCE_DIR}/compile_commands.json")
    if(IS_SYMLINK "${_cinder_cc_link}")
      file(REMOVE "${_cinder_cc_link}")
    endif()
    if(NOT EXISTS "${_cinder_cc_link}")
      file(CREATE_LINK
        "${CMAKE_BINARY_DIR}/compile_commands.json"
        "${_cinder_cc_link}"
        SYMBOLIC
        RESULT _cinder_cc_link_rc
      )
    endif()
  endif()
endif()
set(CINDER_MACOS_MIN_VERSION "15.0" CACHE STRING "Minimum macOS deployment target")
set(CINDER_CUDA_ARCH "auto" CACHE STRING "CUDA SM arch list for macnv-nvcc (auto or sm_86;...)")
set(CINDER_FUZZ_SECONDS "10" CACHE STRING "Max seconds per libFuzzer target in CTest")

# Resolve and validate CINDER_VERSION / CINDER_BUILD_ID (matches Makefile allowlist)
execute_process(
  COMMAND git describe --tags --always
  WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
  OUTPUT_VARIABLE _git_ver
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET
)
string(REGEX REPLACE "^v([0-9])" "\\1" _git_ver "${_git_ver}")
if(NOT _git_ver)
  set(_git_ver "0.1.0-dev")
endif()

execute_process(
  COMMAND git describe --always --dirty
  WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
  OUTPUT_VARIABLE _git_build_id
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET
)
if(NOT _git_build_id)
  set(_git_build_id "nogit")
endif()

set(CINDER_VERSION "${_git_ver}" CACHE STRING "Cinder version string")
set(CINDER_BUILD_ID "${_git_build_id}" CACHE STRING "Cinder build ID")

foreach(_tok_var CINDER_VERSION CINDER_BUILD_ID)
  if(NOT "${${_tok_var}}" MATCHES "^[0-9A-Za-z._+-]+$")
    message(FATAL_ERROR "Invalid ${_tok_var} '${${_tok_var}}': allowed characters are [0-9A-Za-z._+-]")
  endif()
endforeach()

add_library(cinder_common_cxx INTERFACE)
target_compile_options(cinder_common_cxx INTERFACE -Wall -Wextra -Werror -UNDEBUG)
if(APPLE)
  target_compile_options(cinder_common_cxx INTERFACE "-mmacosx-version-min=${CINDER_MACOS_MIN_VERSION}")
  target_link_options(cinder_common_cxx INTERFACE "-mmacosx-version-min=${CINDER_MACOS_MIN_VERSION}")
endif()

if(CINDER_ENABLE_ASAN)
  target_compile_options(cinder_common_cxx INTERFACE -O1 -gline-tables-only -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(cinder_common_cxx INTERFACE -fsanitize=address,undefined)
elseif(CINDER_ENABLE_COVERAGE)
  target_compile_options(cinder_common_cxx INTERFACE -O0 -g -fprofile-instr-generate -fcoverage-mapping)
  target_link_options(cinder_common_cxx INTERFACE -fprofile-instr-generate -fcoverage-mapping)
endif()

function(cinder_configure_objcxx target)
  get_target_property(_srcs "${target}" SOURCES)
  foreach(_src ${_srcs})
    if(_src MATCHES "\\.mm$")
      set_source_files_properties("${_src}" PROPERTIES
        COMPILE_OPTIONS "-fno-objc-arc"
      )
    endif()
  endforeach()
endfunction()
