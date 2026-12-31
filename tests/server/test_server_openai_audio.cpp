/*
 * Cinder Unit Tests: tests/test_server_openai_audio.cpp
 *
 * Offline ASan/UBSan unit tests for pure wire-translation modules:
 *   - map_engine_rc_to_http() across all ErrorRouteKinds and status codes
 *   - engine/server_openai.{h,cpp} request parsers and JSON/SSE formatters
 *   - engine/server_audio.{h,cpp} multipart/JSON parsers and response formatters
 */
#include "server/routes/server_audio.h"
#include "server/routes/server_openai.h"

#include "base/json.h"
#include "text/tokenizer.h"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

using namespace cinder;

namespace
{

int g_fails = 0;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			g_fails++;                                                                 \
		}                                                                                  \
	} while (0)

#define CHECK_MSG(cond, msg)                                                                       \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s -- %s\n", __FILE__, __LINE__, #cond,  \
			             std::string(msg).c_str());                                    \
			g_fails++;                                                                 \
		}                                                                                  \
	} while (0)

JsonValue must_parse_json(const std::string &text)
{
	JsonValue v;
	std::string err;
	if (json_parse(text, v, &err) != 0) {
		std::fprintf(stderr, "JSON parse failed: %s\n  body: %s\n", err.c_str(),
		             text.c_str());
		g_fails++;
	}
	return v;
}

bool make_tiny_tokenizer(Tokenizer &tok, std::string &tmp_dir)
{
	std::string tmpl = "/tmp/cinder_test_server_openai_XXXXXX";
	std::vector<char> buf(tmpl.begin(), tmpl.end());
	buf.push_back('\0');
	char *res = ::mkdtemp(buf.data());
	if (!res)
		return false;
	tmp_dir = res;

	{
		std::ofstream f(tmp_dir + "/tokenizer.json");
		f << R"({
  "version": "1.0",
  "model": {
    "type": "BPE",
    "vocab": {
      "<unk>": 0,
      "<s>": 1,
      "</s>": 2,
      "hello": 3,
      " ": 4,
      "world": 5,
      "é": 6,
      "!": 7
    },
    "merges": []
  }
})";
	}
	{
		std::ofstream f(tmp_dir + "/tokenizer_config.json");
		f << R"({
  "bos_token": "<s>",
  "eos_token": "</s>",
  "unk_token": "<unk>"
})";
	}
	std::string err;
	const int rc = tok.load_from_hf_json(tmp_dir, &err);
	return rc == 0;
}

void test_map_engine_rc_to_http()
{
	struct Case {
		ErrorRouteKind kind;
		int rc;
		const char *detail;
		int expected_status;
		const char *expected_type;
		const char *expected_substr;
	};
	const Case cases[] = {
		{ErrorRouteKind::Generation, -ENOENT, "", 404, "not_found_error", "not found"},
		{ErrorRouteKind::Generation, -ECANCELED, "", 503, "service_unavailable",
	         "request cancelled"},
		{ErrorRouteKind::Generation, -ENODEV, "", 503, "service_unavailable",
	         "request cancelled"},
		{ErrorRouteKind::Generation, -ENOSPC, "", 400, "invalid_request_error",
	         "KV pool capacity"},
		{ErrorRouteKind::Generation, -EINVAL, "bad input", 400, "invalid_request_error",
	         "bad input"},
		{ErrorRouteKind::Generation, -EIO, "", 500, "server_error", "generation failed"},

		{ErrorRouteKind::Embeddings, -ENOTSUP, "", 501, "server_error", "embeddings"},
		{ErrorRouteKind::Embeddings, -EINVAL, "too long", 400, "invalid_request_error",
	         "too long"},
		{ErrorRouteKind::Embeddings, -ENOSPC, "", 400, "invalid_request_error",
	         "invalid embedding input"},
		{ErrorRouteKind::Embeddings, -ECANCELED, "", 503, "service_unavailable",
	         "request cancelled"},
		{ErrorRouteKind::Embeddings, -ENODEV, "", 503, "service_unavailable",
	         "request cancelled"},
		{ErrorRouteKind::Embeddings, -EIO, "", 500, "server_error", "embedding failed"},

		{ErrorRouteKind::Rerank, -ENOTSUP, "", 400, "invalid_request_error", "reranking"},
		{ErrorRouteKind::Rerank, -EINVAL, "", 400, "invalid_request_error",
	         "invalid rerank request"},
		{ErrorRouteKind::Rerank, -ECANCELED, "", 503, "service_unavailable",
	         "request cancelled"},
		{ErrorRouteKind::Rerank, -ENODEV, "", 503, "service_unavailable",
	         "request cancelled"},
		{ErrorRouteKind::Rerank, -EIO, "", 500, "server_error", "rerank failed"},

		{ErrorRouteKind::AudioStt, -ECANCELED, "", 503, "service_unavailable",
	         "request cancelled"},
		{ErrorRouteKind::AudioStt, -ENODEV, "", 503, "service_unavailable",
	         "request cancelled"},
		{ErrorRouteKind::AudioStt, -EINVAL, "", 400, "invalid_request_error",
	         "invalid transcription request"},
		{ErrorRouteKind::AudioStt, -EIO, "bad audio", 500, "server_error", "bad audio"},

		{ErrorRouteKind::AudioTts, -ENOTSUP, "", 400, "invalid_request_error",
	         "speech synthesis"},
		{ErrorRouteKind::AudioTts, -ENOENT, "", 400, "invalid_request_error",
	         "speech synthesis"},
		{ErrorRouteKind::AudioTts, -EINVAL, "", 400, "invalid_request_error",
	         "speech synthesis"},
		{ErrorRouteKind::AudioTts, -ECANCELED, "", 503, "service_unavailable",
	         "server not ready"},
		{ErrorRouteKind::AudioTts, -ENODEV, "", 503, "service_unavailable",
	         "server not ready"},
		{ErrorRouteKind::AudioTts, -EIO, "", 500, "server_error",
	         "speech synthesis failed"},

		{ErrorRouteKind::AudioVoices, -ENOTSUP, "", 400, "invalid_request_error",
	         "voice profile"},
		{ErrorRouteKind::AudioVoices, -ENOSPC, "", 429, "invalid_request_error",
	         "voice profile"},
		{ErrorRouteKind::AudioVoices, -EINVAL, "", 400, "invalid_request_error",
	         "voice profile"},
		{ErrorRouteKind::AudioVoices, -ECANCELED, "", 503, "service_unavailable",
	         "server not ready"},
		{ErrorRouteKind::AudioVoices, -ENODEV, "", 503, "service_unavailable",
	         "server not ready"},
		{ErrorRouteKind::AudioVoices, -EIO, "", 500, "server_error", "voice profile"},
	};
	for (const Case &c : cases) {
		const HttpErrorResult res = map_engine_rc_to_http(c.rc, c.kind, c.detail);
		CHECK_MSG(res.status == c.expected_status, "rc=" + std::to_string(c.rc) +
		                                                   " got status " +
		                                                   std::to_string(res.status));
		CHECK_MSG(std::string(res.type) == c.expected_type,
		          "rc=" + std::to_string(c.rc) + " got type " + std::string(res.type));
		CHECK_MSG(res.message.find(c.expected_substr) != std::string::npos,
		          "message='" + res.message + "' missing '" + c.expected_substr + "'");
	}
}

void test_openai_chat_and_completions(const Tokenizer &tok)
{
	/* Chat request parsing: valid n-choice + tool_choice + reasoning + logit_bias */
	{
		const JsonValue body = must_parse_json(R"({
  "model": "qwen3",
  "messages": [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": [{"type": "text", "text": "Hi"}]}
  ],
  "n": 2,
  "max_completion_tokens": 64,
  "temperature": 0.6,
  "top_p": 0.9,
  "frequency_penalty": 0.5,
  "presence_penalty": -0.5,
  "logit_bias": {"3": 1.5},
  "logprobs": true,
  "top_logprobs": 2,
  "reasoning_effort": "high",
  "thinking_token_budget": 128,
  "stream": true,
  "stream_options": {"include_usage": true},
  "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
  "tool_choice": {"type": "function", "function": {"name": "lookup"}}
})");
		OpenAiChatRequest req;
		std::string err;
		const int rc =
			parse_openai_chat_request(body, 4u, tok.vocab_size(), 256u, true, nullptr,
		                                  nullptr, false, nullptr, req, err);
		CHECK_MSG(rc == 0, err);
		CHECK(req.messages.size() == 2u);
		CHECK(req.extras.n == 2u);
		CHECK(req.sampling.max_tokens == 64u);
		CHECK(std::fabs(req.sampling.temperature - 0.6f) < 1e-5f);
		CHECK(req.sampling.logit_bias.size() == 1u &&
		      req.sampling.logit_bias[0].first == 3);
		CHECK(req.sampling.include_logprobs && req.sampling.top_logprobs == 2u);
		CHECK(req.thinking.effort == "high" && req.thinking.budget_tokens == 128);
		CHECK(req.stream && req.include_usage);
		CHECK(req.tools.size() == 1u && req.tools[0].name == "lookup");
		CHECK(req.tool_choice.mode == ToolChoiceMode::Function &&
		      req.tool_choice.name == "lookup");
	}

	/* Out-of-range frequency_penalty rejected */
	{
		const JsonValue body = must_parse_json(R"({
  "messages": [{"role": "user", "content": "hi"}],
  "frequency_penalty": 2.5
})");
		OpenAiChatRequest req;
		std::string err;
		CHECK(parse_openai_chat_request(body, 4u, 32u, 256u, true, nullptr, nullptr, false,
		                                nullptr, req, err) == -EINVAL);
		CHECK(err.find("frequency_penalty") != std::string::npos);
	}

	/* logit_bias bounds: reject > INT32_MAX (10-digit key) and vocab_size == 0 */
	{
		const JsonValue big_key_body = must_parse_json(R"({
  "messages": [{"role": "user", "content": "hi"}],
  "logit_bias": {"3000000000": 1.0}
})");
		OpenAiChatRequest req;
		std::string err;
		CHECK(parse_openai_chat_request(big_key_body, 4u, UINT32_MAX, 256u, true, nullptr,
		                                nullptr, false, nullptr, req, err) == -EINVAL);
		CHECK(err.find("outside the vocabulary") != std::string::npos);

		const JsonValue zero_vocab_body = must_parse_json(R"({
  "messages": [{"role": "user", "content": "hi"}],
  "logit_bias": {"0": 1.0}
})");
		err.clear();
		CHECK(parse_openai_chat_request(zero_vocab_body, 4u, 0u, 256u, true, nullptr,
		                                nullptr, false, nullptr, req, err) == -EINVAL);
		CHECK(err.find("outside the vocabulary") != std::string::npos);
	}

	/* Completion logprobs text_offset tracks UTF-8 codepoint counts across chunks */
	{
		std::vector<OpenAiLogprobItem> lp_batch = {
			{3, -0.1f, {{3, -0.1f}}},
			{6, -0.2f, {{6, -0.2f}}},
		};
		size_t text_offset = 0u;
		const JsonValue chunk =
			make_openai_completion_chunk("cmpl-1", 100, "qwen3", 0u, "helloé", nullptr,
		                                     nullptr, &tok, &lp_batch, &text_offset);
		CHECK(text_offset == 6u); /* "hello" (5) + "é" (1 codepoint, 2 UTF-8 bytes) */
		const JsonValue *ch0 = &chunk.find("choices")->as_array()[0];
		const JsonValue *lps = ch0->find("logprobs");
		CHECK(lps && lps->find("text_offset")->as_array().size() == 2u);
		CHECK(lps->find("text_offset")->as_array()[0].as_int() == 0);
		CHECK(lps->find("text_offset")->as_array()[1].as_int() == 5);
	}

	/* Chat completion response formatting with tool call + usage */
	{
		OpenAiChatChoice c0;
		c0.index = 0u;
		c0.reasoning_content = "step";
		c0.content = "done";
		c0.finish_reason = "tool_calls";
		c0.tool_calls.push_back({"lookup", R"({"q":"hi"})"});
		c0.tool_call_ids.push_back("call_1");
		OpenAiUsage usage;
		usage.prompt_tokens = 10u;
		usage.cached_prompt_tokens = 4u;
		usage.completion_tokens = 5u;
		const std::string out_json = format_openai_chat_completion_response(
			"chatcmpl-1", 123, "qwen3", {c0}, usage, tok);
		const JsonValue parsed = must_parse_json(out_json);
		CHECK(parsed.find("id")->as_string() == "chatcmpl-1");
		CHECK(parsed.find("usage")->find("total_tokens")->as_int() == 15);
		CHECK(parsed.find("choices")
		              ->as_array()[0]
		              .find("message")
		              ->find("tool_calls")
		              ->as_array()
		              .size() == 1u);
	}
}

void test_openai_embeddings_and_rerank(const Tokenizer &tok)
{
	ModelConfig cfg{};
	cfg.arch = ArchKind::Bert;
	cfg.encoder.task = ModelTask::Embedding;
	const JsonValue emb_body = must_parse_json(R"({
  "input": ["hello", "world"],
  "encoding_format": "base64",
  "dimensions": 2
})");
	OpenAiEmbeddingRequest emb_req;
	std::string err;
	CHECK_MSG(parse_openai_embeddings_request(emb_body, tok, cfg, 512u, 512u, 4u,
	                                          tok.vocab_size(), emb_req, err) == 0,
	          err);
	CHECK(emb_req.inputs.size() == 2u);
	CHECK(emb_req.base64 && emb_req.dimensions == 2u);

	std::vector<std::vector<float>> vecs = {
		{3.0f, 4.0f, 0.0f, 0.0f},
		{0.0f, 5.0f, 0.0f, 0.0f},
	};
	std::string emb_json;
	CHECK_MSG(format_openai_embeddings_response("bge", vecs, 4u, 2u, true, true, 4u, emb_json,
	                                            err) == 0,
	          err);
	const JsonValue emb_parsed = must_parse_json(emb_json);
	CHECK(emb_parsed.find("data")->as_array().size() == 2u);
	CHECK(emb_parsed.find("data")->as_array()[0].find("embedding")->is_string());

	/* Rerank parsing & response sorting + NaN rejection */
	const JsonValue rr_body = must_parse_json(R"({
  "query": "hello",
  "documents": ["doc0", "doc1", "doc2"],
  "top_n": 2,
  "return_documents": true
})");
	OpenAiRerankRequest rr_req;
	CHECK_MSG(parse_openai_rerank_request(rr_body, rr_req, err) == 0, err);
	CHECK(rr_req.top_n == 2u && rr_req.return_documents);

	std::string rr_json;
	CHECK_MSG(format_openai_rerank_response("reranker", rr_req.documents, {0.1f, 0.9f, 0.5f},
	                                        12u, rr_req.top_n, rr_req.return_documents, rr_json,
	                                        err) == 0,
	          err);
	const JsonValue rr_parsed = must_parse_json(rr_json);
	const auto &rr_res = rr_parsed.find("results")->as_array();
	CHECK(rr_res.size() == 2u);
	CHECK(rr_res[0].find("index")->as_int() == 1);
	CHECK(rr_res[1].find("index")->as_int() == 2);
	CHECK(rr_res[0].find("document")->find("text")->as_string() == "doc1");

	std::string nan_json;
	CHECK(format_openai_rerank_response("reranker", {"a"},
	                                    {std::numeric_limits<float>::quiet_NaN()}, 1u, 0u,
	                                    false, nan_json, err) == -EIO);
}

void test_server_audio()
{
	const std::string boundary = "BOUND123";
	const std::string mp_stt =
		"--" + boundary +
		"\r\n"
		"Content-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\n"
		"Content-Type: audio/wav\r\n\r\n"
		"RIFFDATA\r\n"
		"--" +
		boundary +
		"\r\n"
		"Content-Disposition: form-data; name=\"language\"\r\n\r\n"
		"en\r\n"
		"--" +
		boundary +
		"\r\n"
		"Content-Disposition: form-data; name=\"response_format\"\r\n\r\n"
		"verbose_json\r\n"
		"--" +
		boundary + "--\r\n";
	std::unordered_map<std::string, std::string> hdrs;
	hdrs["content-type"] = "multipart/form-data; boundary=" + boundary;
	AudioTranscriptionRequest stt_req;
	std::string err;
	CHECK_MSG(parse_audio_transcription_request(mp_stt, hdrs, false, 1024u, true, stt_req,
	                                            err) == 0,
	          err);
	CHECK(stt_req.raw_audio_bytes == "RIFFDATA");
	CHECK(stt_req.filename == "clip.wav");
	CHECK(stt_req.language == "en");
	CHECK(stt_req.response_format == "verbose_json");

	SttResult stt_res;
	stt_res.task = "transcribe";
	stt_res.language = "en";
	stt_res.duration_sec = 1.5;
	stt_res.text = "Hello world.";
	stt_res.segments.push_back(
		{0u, 0u, 0.0, 1.5, "Hello world.", {3, 5}, 0.0f, -0.1f, 1.0f, 0.01f});
	const AudioTranscriptionFormatted srt = format_audio_transcription_response(stt_res, "srt");
	CHECK(std::string(srt.content_type).find("text/plain") == 0u);
	CHECK(srt.body.find("00:00:00,000 --> 00:00:01,500") != std::string::npos);
	const AudioTranscriptionFormatted vjson =
		format_audio_transcription_response(stt_res, "verbose_json");
	const JsonValue vj = must_parse_json(vjson.body);
	CHECK(vj.find("text")->as_string() == "Hello world.");
	CHECK(vj.find("segments")->as_array().size() == 1u);

	/* Speech JSON request + out-of-range speed rejection + explicit voice check */
	AudioSpeechRequest tts_req;
	std::unordered_map<std::string, std::string> json_hdrs;
	json_hdrs["content-type"] = "application/json";
	CHECK_MSG(
		parse_audio_speech_request(
			R"({"input":"Say hi","voice":"Chelsie","response_format":"pcm","speed":1.5,"seed":7})",
			json_hdrs, 256u, true, tts_req, err) == 0,
		err);
	CHECK(tts_req.voice == "Chelsie" && tts_req.voice_explicit);
	CHECK(tts_req.format == TtsAudioFormat::Pcm);
	CHECK(std::fabs(tts_req.speed - 1.5f) < 1e-5f);
	CHECK(tts_req.has_seed && tts_req.seed == 7u);

	CHECK(parse_audio_speech_request(R"({"input":"Say hi","voice":"Chelsie","speed":9.0})",
	                                 json_hdrs, 256u, true, tts_req, err) == -EINVAL);
	CHECK(parse_audio_speech_request(R"({"input":"Say hi"})", json_hdrs, 256u, true, tts_req,
	                                 err) == 0);
	CHECK(!tts_req.voice_explicit && tts_req.voice.empty());
	CHECK(parse_audio_speech_request(R"({"input":"Say hi"})", json_hdrs, 256u, false, tts_req,
	                                 err) == 0);
	CHECK(!tts_req.voice_explicit && tts_req.voice == "alloy");

	/* Voice list/create/delete formatting */
	auto cloned = std::make_shared<TtsVoiceProfile>();
	cloned->name = "custom_v";
	cloned->ref_text = "hi";
	cloned->x_vector_only = false;
	cloned->ref_duration_sec = 2.5;
	const JsonValue vlist = must_parse_json(format_audio_voices_list_response(
		"tts-model", "qwen3_tts", "CustomVoice", "cpu", true, {"Chelsie"}, {cloned}));
	CHECK(vlist.find("voices") && vlist.find("voices")->as_array().size() == 2u);
	CHECK(vlist.find("data") && vlist.find("data")->as_array().size() == 2u);
	CHECK(vlist.find("data")->as_array()[1].find("type")->as_string() == "cloned");
	CHECK(format_supported_voices_suffix({"Chelsie", "Ethan"}) ==
	      "; supported voices: Chelsie, Ethan");
}

} /* namespace */

int main()
{
	Tokenizer tok;
	std::string tmp_dir;
	CHECK(make_tiny_tokenizer(tok, tmp_dir));

	test_map_engine_rc_to_http();
	test_openai_chat_and_completions(tok);
	test_openai_embeddings_and_rerank(tok);
	test_server_audio();

	std::error_code ec;
	std::filesystem::remove_all(tmp_dir, ec);

	if (g_fails == 0) {
		std::printf("PASS: test_server_openai_audio\n");
		return 0;
	}
	std::fprintf(stderr, "FAIL: %d check(s) failed\n", g_fails);
	return 1;
}
