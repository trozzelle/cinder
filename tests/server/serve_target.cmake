cinder_add_test(
  NAME test_engine_serve
  SRCS server/test_engine_serve.cpp
  LIBS cinder_server
  LABELS cpu
  SHARDS
    "inkling-embed:--cpu-only --suite=inkling-embed"
    "adapters:--cpu-only --suite=adapters"
    "core:--cpu-only --suite=core"
)
