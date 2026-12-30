cinder_add_test(
  NAME test_engine_serve
  SRCS
    server/serve/serve_adapter_helpers.cpp
    server/serve/serve_adapters_features.cpp
    server/serve/serve_adapters_protocol.cpp
    server/serve/serve_anthropic_http.cpp
    server/serve/serve_anthropic_translation.cpp
    server/serve/serve_core_unit.cpp
    server/serve/serve_cors_auth_and_main.cpp
    server/serve/serve_embedding_telemetry.cpp
    server/serve/serve_embeddings_http.cpp
    server/serve/serve_http_helpers.cpp
    server/serve/serve_inkling2_and_embed_engine.cpp
    server/serve/serve_kv_pool_and_cpx.cpp
    server/serve/serve_prefix_and_loopback.cpp
    server/serve/serve_responses_http.cpp
    server/serve/serve_responses_translation.cpp
    server/serve/serve_sampling_http.cpp
    server/serve/serve_sampling_unit.cpp
    server/serve/serve_streaming_and_batch.cpp
    server/serve/serve_structured_and_spec.cpp
    server/serve/serve_test_harness.cpp
    server/serve/serve_tool_calls.cpp
  LIBS cinder_server
  LABELS cpu
  SHARDS
    "inkling-embed:--cpu-only --suite=inkling-embed"
    "adapters:--cpu-only --suite=adapters"
    "core:--cpu-only --suite=core"
)
