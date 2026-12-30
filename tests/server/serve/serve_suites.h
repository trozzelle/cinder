#pragma once

#include <filesystem>

namespace cinder::serve_test
{

/* core shard */
void test_default_model_alias(const std::filesystem::path &tmp_root);
void test_json();
void test_reasoning_and_stop_filters();
void test_stop_filter_with_eos(const std::filesystem::path &tmp_root);
void test_hybrid_prefix_cache_parity(const std::filesystem::path &model_dir, bool cpu_only);
void test_prefix_cache_extended(const std::filesystem::path &tmp_root,
                                const std::filesystem::path &q35_dir, bool cpu_only);
void test_loopback_http_server(const std::filesystem::path &model_dir);
void test_utf8_streaming_no_stop(const std::filesystem::path &tmp_root);
void test_loopback_concurrent_batch_sse(const std::filesystem::path &model_dir, bool cpu_only);
void test_batched_backpressure_and_queued_cancel(const std::filesystem::path &model_dir);
void test_batched_stop_under_active_load(const std::filesystem::path &model_dir);
void test_serve_kv_pool_quant_and_enospc(const std::filesystem::path &model_dir, bool cpu_only);
void test_cpx_recurrent_namespace_isolation_and_validation(const std::filesystem::path &tmp_dir,
                                                           const std::filesystem::path &q3_dir,
                                                           const std::filesystem::path &q35_dir);
void test_serve_single_slot_kv_pool_cap_and_cleanup(const std::filesystem::path &model_dir,
                                                    bool cpu_only);
void test_serve_structured_outputs(const std::filesystem::path &dir);
void test_constrained_requests_use_speculation(const std::filesystem::path &tmp_root);
void test_serve_tool_calls(const std::filesystem::path &q3_dir,
                           const std::filesystem::path &q35_dir);
void test_sampling_penalties_unit();
void test_sampling_validation_unit();
void test_sampling_logprob_unit();
void test_sampling_engine_parity(const std::filesystem::path &q35_dir, bool cpu_only);
void test_sampling_logprobs_with_stop_sequences(const std::filesystem::path &json_dir);
void test_sampling_exact_in_every_mode(const std::filesystem::path &tmp_root,
                                       const std::filesystem::path &q35_dir);
void test_sampling_engine_admission(const std::filesystem::path &q35_dir);
void test_sampling_survives_preemption(const std::filesystem::path &q35_dir);
void test_serve_sampling_http(const std::filesystem::path &dir);
void test_serve_layer_split_pipeline_telemetry(const std::filesystem::path &q35_dir);

/* inkling-embed shard */
void test_serve_inkling2_tool_calls(const std::filesystem::path &tmp_root);
void test_embed_sequence_engine(const std::filesystem::path &q35_dir,
                                const std::filesystem::path &tmp_root, bool cpu_only);
void test_embed_sequence_inkling2(const std::filesystem::path &tmp_root, bool cpu_only);
void test_serve_embeddings(const std::filesystem::path &dir, bool cpu_only);
void test_embedding_telemetry_single_slot(const std::filesystem::path &tmp_root);

/* adapters shard */
void test_anthropic_request_translation();
void test_anthropic_message_builder();
void test_serve_anthropic_scripted(const std::filesystem::path &tmp_root);
void test_serve_anthropic_scripted_tools(const std::filesystem::path &tmp_root);
void test_serve_anthropic_grammar(const std::filesystem::path &q3_dir,
                                  const std::filesystem::path &q35_dir);
void test_responses_request_translation();
void test_responses_builder();
void test_serve_responses_scripted(const std::filesystem::path &tmp_root);
void test_serve_responses_scripted_tools(const std::filesystem::path &tmp_root);
void test_serve_responses_grammar(const std::filesystem::path &q3_dir,
                                  const std::filesystem::path &q35_dir);
void test_serve_adapters_utf8(const std::filesystem::path &tmp_root);
void test_serve_adapters_limits(const std::filesystem::path &q35_dir);
void test_serve_adapters_http_framing(const std::filesystem::path &q35_dir);
void test_serve_adapters_backpressure_and_disconnect(const std::filesystem::path &q3_dir);
void test_serve_chat_template_and_tool_parser(const std::filesystem::path &tmp_dir,
                                              const std::filesystem::path &q3_json_dir);
void test_anthropic_2a_translation();
void test_responses_2a_translation();
void test_serve_thinking_budget_and_samplers(const std::filesystem::path &tmp_root);
void test_serve_cache_control_and_count_tokens(const std::filesystem::path &tmp_root);
void test_serve_keepalive_and_progress(const std::filesystem::path &q3_dir);
void test_serve_tokenize_and_models(const std::filesystem::path &tmp_root);
void test_serve_cors_origin_and_scope_isolation(const std::filesystem::path &q35_dir);
void test_serve_api_key_auth(const std::filesystem::path &q35_dir);

} /* namespace cinder::serve_test */
