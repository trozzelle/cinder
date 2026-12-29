find_program(CARGO_EXECUTABLE cargo)

if(CARGO_EXECUTABLE)
  file(GLOB_RECURSE CINDER_TUI_SRCS CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/tui/src/*.rs")
  set(CINDER_TUI_BIN "${CMAKE_BINARY_DIR}/cinder-tui")

  add_custom_command(
    OUTPUT "${CINDER_TUI_BIN}"
    COMMAND "${CMAKE_COMMAND}" -E env "MACOSX_DEPLOYMENT_TARGET=${CINDER_MACOS_MIN_VERSION}"
            "${CARGO_EXECUTABLE}" build --release --locked --manifest-path "${CMAKE_SOURCE_DIR}/tui/Cargo.toml"
    COMMAND "${CMAKE_COMMAND}" -E rm -f "${CINDER_TUI_BIN}"
    COMMAND "${CMAKE_COMMAND}" -E copy "${CMAKE_SOURCE_DIR}/tui/target/release/cinder-tui" "${CINDER_TUI_BIN}"
    DEPENDS ${CINDER_TUI_SRCS} "${CMAKE_SOURCE_DIR}/tui/Cargo.toml" "${CMAKE_SOURCE_DIR}/tui/Cargo.lock"
    COMMENT "Building Rust cinder-tui"
  )
  add_custom_target(cinder_tui DEPENDS "${CINDER_TUI_BIN}")

  if(CINDER_STAGE_RELEASE_ARTIFACTS)
    add_custom_command(TARGET cinder_tui POST_BUILD
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_SOURCE_DIR}/build"
      COMMAND "${CMAKE_COMMAND}" -E rm -f "${CMAKE_SOURCE_DIR}/build/cinder-tui"
      COMMAND "${CMAKE_COMMAND}" -E copy "${CINDER_TUI_BIN}" "${CMAKE_SOURCE_DIR}/build/cinder-tui"
    )
  endif()

  add_test(
    NAME test_tui
    COMMAND "${CMAKE_COMMAND}" -E env "MACOSX_DEPLOYMENT_TARGET=${CINDER_MACOS_MIN_VERSION}"
            "${CARGO_EXECUTABLE}" test --locked --manifest-path "${CMAKE_SOURCE_DIR}/tui/Cargo.toml"
  )
  set_tests_properties(test_tui PROPERTIES LABELS "tui")
endif()
