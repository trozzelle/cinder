# Optional external macnv SDK discovery (for NVIDIA CUDA .cubin builds).

function(_cinder_is_valid_macnv_prefix prefix out_var)
  if(prefix AND EXISTS "${prefix}/lib/libcuda.dylib")
    set(${out_var} TRUE PARENT_SCOPE)
  else()
    set(${out_var} FALSE PARENT_SCOPE)
  endif()
endfunction()

set(_macnv_prefix "")
if(DEFINED ENV{MACNV_HOME} AND NOT "$ENV{MACNV_HOME}" STREQUAL "")
  string(REGEX REPLACE "/+$" "" _cand "$ENV{MACNV_HOME}")
  _cinder_is_valid_macnv_prefix("${_cand}" _ok)
  if(_ok)
    set(_macnv_prefix "${_cand}")
  endif()
endif()

if(NOT _macnv_prefix)
  find_program(_pkg_config_exe pkg-config)
  if(_pkg_config_exe)
    execute_process(
      COMMAND "${_pkg_config_exe}" --variable=prefix macnv-cuda
      OUTPUT_VARIABLE _cand
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
      RESULT_VARIABLE _rc
    )
    if(_rc EQUAL 0)
      string(REGEX REPLACE "/+$" "" _cand "${_cand}")
      _cinder_is_valid_macnv_prefix("${_cand}" _ok)
      if(_ok)
        set(_macnv_prefix "${_cand}")
      endif()
    endif()
  endif()
endif()

if(NOT _macnv_prefix)
  find_program(_macnv_cli macnv)
  if(_macnv_cli)
    execute_process(
      COMMAND "${_macnv_cli}" sdk prefix
      OUTPUT_VARIABLE _cand
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
      RESULT_VARIABLE _rc
    )
    if(_rc EQUAL 0)
      string(REGEX REPLACE "/+$" "" _cand "${_cand}")
      _cinder_is_valid_macnv_prefix("${_cand}" _ok)
      if(_ok)
        set(_macnv_prefix "${_cand}")
      endif()
    endif()
  endif()
endif()

if(NOT _macnv_prefix)
  foreach(_cand
    "$ENV{HOME}/.local/macnv"
    "/opt/macnv"
    "/opt/homebrew/opt/macnv/libexec"
    "/usr/local/opt/macnv/libexec"
  )
    _cinder_is_valid_macnv_prefix("${_cand}" _ok)
    if(_ok)
      set(_macnv_prefix "${_cand}")
      break()
    endif()
  endforeach()
endif()

if(_macnv_prefix)
  set(MACNV_PREFIX "${_macnv_prefix}" CACHE PATH "macnv SDK prefix")
  set(MACNV_NVCC "${MACNV_PREFIX}/bin/macnv-nvcc")
  set(MACNV_STAT "${MACNV_PREFIX}/bin/macnv-stat")
  set(MACNV_FOUND TRUE)
else()
  set(MACNV_FOUND FALSE)
endif()
