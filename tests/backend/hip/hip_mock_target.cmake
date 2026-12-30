cinder_add_test(
  NAME test_engine_hip_mock
  SRCS backend/hip/test_engine_hip_mock.cpp
  LIBS cinder_runtime
  LABELS cpu
  ARGS $<TARGET_FILE:test_mock_hip>
  DEPENDS_TARGETS test_mock_hip
)
