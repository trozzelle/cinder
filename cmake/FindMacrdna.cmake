# Discover external macrdna SDK following AGENTS.md precedence:
# explicit -DMACRDNA_PREFIX -> MACRDNA_HOME -> pkg-config -> macrdna sdk prefix -> standard prefixes.

function(_cinder_is_valid_macrdna_prefix prefix out_var)
  if(prefix AND EXISTS "${prefix}/include/macrdna/metal.h" AND EXISTS "${prefix}/lib/libmacrdna_metal.dylib")
    set(${out_var} TRUE PARENT_SCOPE)
  else()
    set(${out_var} FALSE PARENT_SCOPE)
  endif()
endfunction()

set(_macrdna_prefix "")

if(DEFINED MACRDNA_PREFIX AND NOT "${MACRDNA_PREFIX}" STREQUAL "")
  string(REGEX REPLACE "/+$" "" _cand "${MACRDNA_PREFIX}")
  _cinder_is_valid_macrdna_prefix("${_cand}" _ok)
  if(_ok)
    set(_macrdna_prefix "${_cand}")
  elseif(Macrdna_FIND_REQUIRED)
    message(FATAL_ERROR
      "Explicit MACRDNA_PREFIX='${MACRDNA_PREFIX}' is invalid "
      "(expected include/macrdna/metal.h and lib/libmacrdna_metal.dylib).")
  endif()
endif()

if(NOT _macrdna_prefix AND DEFINED ENV{MACRDNA_HOME} AND NOT "$ENV{MACRDNA_HOME}" STREQUAL "")
  string(REGEX REPLACE "/+$" "" _cand "$ENV{MACRDNA_HOME}")
  _cinder_is_valid_macrdna_prefix("${_cand}" _ok)
  if(_ok)
    set(_macrdna_prefix "${_cand}")
  endif()
endif()

if(NOT _macrdna_prefix)
  find_program(_pkg_config_exe pkg-config)
  if(_pkg_config_exe)
    execute_process(
      COMMAND "${_pkg_config_exe}" --variable=prefix macrdna-metal
      OUTPUT_VARIABLE _cand
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
      RESULT_VARIABLE _rc
    )
    if(_rc EQUAL 0)
      string(REGEX REPLACE "/+$" "" _cand "${_cand}")
      _cinder_is_valid_macrdna_prefix("${_cand}" _ok)
      if(_ok)
        set(_macrdna_prefix "${_cand}")
      endif()
    endif()
  endif()
endif()

if(NOT _macrdna_prefix)
  find_program(_macrdna_cli macrdna)
  if(_macrdna_cli)
    execute_process(
      COMMAND "${_macrdna_cli}" sdk prefix
      OUTPUT_VARIABLE _cand
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
      RESULT_VARIABLE _rc
    )
    if(_rc EQUAL 0)
      string(REGEX REPLACE "/+$" "" _cand "${_cand}")
      _cinder_is_valid_macrdna_prefix("${_cand}" _ok)
      if(_ok)
        set(_macrdna_prefix "${_cand}")
      endif()
    endif()
  endif()
endif()

if(NOT _macrdna_prefix)
  foreach(_cand
    "$ENV{HOME}/.local/macrdna"
    "/opt/macrdna"
    "/opt/homebrew/opt/macrdna/libexec"
    "/usr/local/opt/macrdna/libexec"
  )
    _cinder_is_valid_macrdna_prefix("${_cand}" _ok)
    if(_ok)
      set(_macrdna_prefix "${_cand}")
      break()
    endif()
  endforeach()
endif()

if(_macrdna_prefix)
  set(MACRDNA_PREFIX "${_macrdna_prefix}" CACHE PATH "macrdna SDK prefix" FORCE)
  set(MACRDNA_INC_DIR "${MACRDNA_PREFIX}/include")
  set(MACRDNA_LIB_DIR "${MACRDNA_PREFIX}/lib")
  set(MACRDNA_METAL_LIB "${MACRDNA_LIB_DIR}/libmacrdna_metal.dylib")
  set(MACRDNA_HIPCC "${MACRDNA_PREFIX}/bin/macrdna-hipcc")
  set(MACRDNA_FOUND TRUE)

  if(NOT TARGET macrdna::metal)
    add_library(macrdna::metal SHARED IMPORTED GLOBAL)
    set_target_properties(macrdna::metal PROPERTIES
      IMPORTED_LOCATION "${MACRDNA_METAL_LIB}"
      INTERFACE_INCLUDE_DIRECTORIES "${MACRDNA_INC_DIR}"
    )
  endif()
else()
  set(MACRDNA_FOUND FALSE)
  if(Macrdna_FIND_REQUIRED)
    message(FATAL_ERROR
      "macrdna SDK not found (checked MACRDNA_PREFIX, MACRDNA_HOME, pkg-config, macrdna sdk prefix, "
      "~/.local/macrdna, /opt/macrdna, Homebrew). Install via 'brew install trozzelle/tap/macrdna' "
      "or set MACRDNA_HOME=/path/to/macrdna.")
  endif()
endif()
