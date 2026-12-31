#include "server/serve/serve_http_helpers.h"
#include "server/serve/serve_suites.h"
#include "server/serve/serve_test_harness.h"
#include "backend/common/backend.h"
#include "formats/model_store.h"
#include "harness/inkling2_synth.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace cinder::serve_test
{

namespace fs = std::filesystem;

namespace
{

const char *const kInk2ChatTokens[] = {
	"<|message_user|>",   "<|message_model|>",
	"<|message_system|>", "<|message_tool|>",
	"<|content_text|>",   "<|content_thinking|>",
	"<|content_xml|>",    "<|content_invoke_tool_json|>",
	"<|end_message|>",    "<|content_model_end_sampling|>",
};

/*
 * Synthetic inkling2_loop checkpoint (random weights, the ink2_synth recipe) whose tokenizer spells JSON and carries the Inkling 2
 * chat tokens, so the server can constrain, parse and stream native tool calls. Returns the path ("" on failure).
 */
std::string write_ink2_tool_model(const std::string &path, uint32_t seed)
{
	using namespace ink2_synth;
	std::vector<std::string> vocab;
	std::vector<uint32_t> types;
	auto add = [&](const std::string &tok, uint32_t type) {
		vocab.push_back(tok);
		types.push_back(type);
	};
	for (int c = 0x20; c < 0x7F; c++)
		add(gpt2_spell(std::string(1, static_cast<char>(c))), 1u);
	add(gpt2_spell("\n"), 1u);
	for (const char *piece :
	     {"get_weather", "get_time", "Paris", "Rome", "city", "unit", "UTC"})
		add(piece, 1u);
	for (const char *marker : kInk2ChatTokens)
		add(marker, 3u);
	const uint32_t V = static_cast<uint32_t>(vocab.size());
	const uint32_t Vpad = (V + 31u) & ~31u;
	const uint32_t eos = V - 1u;

	Synth s(seed);
	GgufWriter w;
	const std::string a = "inkling2_loop.";
	w.str("general.architecture", "inkling2_loop");
	w.u32(a + "block_count", kLayers);
	w.u32(a + "context_length", 4096u);
	w.u32(a + "embedding_length", kD);
	w.u32(a + "feed_forward_length", kFf);
	w.u32_arr(a + "attention.head_count", std::vector<uint32_t>(kLayers, kH));
	w.u32_arr(a + "attention.head_count_kv", std::vector<uint32_t>(kLayers, kHkv));
	w.f32(a + "attention.layer_norm_rms_epsilon", 1e-6f);
	w.u32(a + "expert_count", kExperts);
	w.u32(a + "expert_used_count", kTopK);
	w.u32(a + "attention.key_length", kHd);
	w.u32(a + "attention.value_length", kHd);
	w.u32(a + "attention.key_length_swa", kHd);
	w.u32(a + "attention.value_length_swa", kHd);
	w.u32(a + "loop.count", kPasses);
	w.u32(a + "loop.start", kLoopStart);
	w.u32(a + "loop.end", kLoopEnd);
	w.u32(a + "loop.gate_rank", kRank);
	w.boolean(a + "loop.varying", false);
	w.u32(a + "vocab_size", Vpad);
	w.u32(a + "vocab_size_unpadded", V);
	w.u32(a + "expert_feed_forward_length", kFf);
	w.u32(a + "rope.dimension_count", 0u);
	w.u32(a + "attention.sliding_window", kWindow);
	std::vector<bool> pattern;
	for (uint32_t l = 0u; l < kLayers; l++)
		pattern.push_back(is_swa_layer(l));
	w.bool_arr(a + "attention.sliding_window_pattern", pattern);
	w.u32(a + "shortconv.l_cache", kConv);
	w.f32(a + "expert_weights_scale", 8.0f);
	w.f32(a + "activation.situ_beta", 4.0f);
	w.f32(a + "activation.situ_linear_beta", 25.0f);
	w.u32(a + "attn_res.block_size", kBlock);
	w.f32(a + "final_logit_softcapping", kSoftcap);
	w.u32(a + "attention.relative_length", kRel);
	w.u32(a + "attention.relative_extent", kExtent);
	w.f32(a + "attention.qk_clip", kQkClip);
	w.f32(a + "attention.relative_clip", kRelClip);
	w.u32(a + "attention.log_scale_floor", kLogFloor);
	w.f32(a + "attention.log_scale_alpha", kAlpha);
	w.str("tokenizer.ggml.model", "gpt2");
	w.str("tokenizer.ggml.pre", "inkling2");
	w.str_arr("tokenizer.ggml.tokens", vocab);
	w.u32_arr("tokenizer.ggml.token_type", types);
	w.u32("tokenizer.ggml.eos_token_id", eos);

	const uint32_t qd = kH * kHd, kvd = kHkv * kHd;
	w.tensor("token_embd.weight", {kD, Vpad}, kTypeQ8_0, s.q8_0(kD * Vpad, 0.01f));
	w.tensor("token_embd_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
	w.tensor("output.weight", {kD, Vpad}, kTypeQ8_0, s.q8_0(kD * Vpad, 0.004f));
	w.tensor("output_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
	w.tensor("output_res_query.weight", {kD}, kTypeF32, s.f32(kD, 0.5f));
	for (uint32_t l = 0u; l < kLayers; l++) {
		const std::string b = "blk." + std::to_string(l) + ".";
		const bool swa = is_swa_layer(l);
		const uint32_t ext = swa ? kWindow : kExtent;
		w.tensor(b + "attn_q.weight", {kD, qd}, kTypeQ8_0, s.q8_0(kD * qd, 0.003f));
		w.tensor(b + "attn_k.weight", {kD, kvd}, kTypeQ8_0, s.q8_0(kD * kvd, 0.003f));
		w.tensor(b + "attn_v.weight", {kD, kvd}, kTypeQ8_0, s.q8_0(kD * kvd, 0.003f));
		w.tensor(b + "attn_output.weight", {qd, kD}, kTypeQ8_0, s.q8_0(qd * kD, 0.003f));
		w.tensor(b + "attn_gate.weight", {kD, qd}, kTypeQ8_0, s.q8_0(kD * qd, 0.003f));
		w.tensor(b + "attn_rel.weight", {kD, kH * kRel}, kTypeQ8_0,
		         s.q8_0(kD * kH * kRel, 0.003f));
		w.tensor(b + "attn_sink_proj.weight", {kD, kH}, kTypeBf16, s.bf16(kD * kH, 0.2f));
		w.tensor(b + "attn_q_clip.weight", {kHd, kH}, kTypeF32,
		         s.f32(kHd * kH, 0.3f, 1.0f));
		w.tensor(b + "attn_rel_clip.weight", {kRel, kH}, kTypeF32,
		         s.f32(kRel * kH, 0.3f, 1.0f));
		w.tensor(b + "attn_rel_bias.weight", {kRel, ext}, kTypeF32,
		         s.f32(kRel * ext, 0.8f));
		w.tensor(b + "attn_k_conv.weight", {kConv, kvd}, kTypeF32,
		         s.f32(kConv * kvd, 0.5f));
		w.tensor(b + "attn_v_conv.weight", {kConv, kvd}, kTypeF32,
		         s.f32(kConv * kvd, 0.5f));
		w.tensor(b + "attn_post_conv.weight", {kConv, kD}, kTypeF32,
		         s.f32(kConv * kD, 0.5f));
		w.tensor(b + "ffn_post_conv.weight", {kConv, kD}, kTypeF32,
		         s.f32(kConv * kD, 0.5f));
		if (swa) {
			w.tensor(b + "attn_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
		} else {
			w.tensor(b + "attn_q_inp_norm.weight", {kD}, kTypeF32,
			         s.f32(kD, 0.1f, 1.0f));
			w.tensor(b + "attn_k_inp_norm.weight", {kD}, kTypeF32,
			         s.f32(kD, 0.1f, 1.0f));
			w.tensor(b + "attn_v_inp_norm.weight", {kD}, kTypeF32,
			         s.f32(kD, 0.1f, 1.0f));
			w.tensor(b + "attn_k_conv_proj.weight", {kD, kConv * kHkv}, kTypeBf16,
			         s.bf16(kD * kConv * kHkv, 0.1f));
			w.tensor(b + "attn_v_conv_proj.weight", {kD, kConv * kHkv}, kTypeBf16,
			         s.bf16(kD * kConv * kHkv, 0.1f));
		}
		if (l > 0u) {
			const uint32_t nq = swa ? 1u : 3u;
			w.tensor(b + "attn_res_query.weight", {kD, nq}, kTypeF32,
			         s.f32(kD * nq, 0.5f));
		}
		w.tensor(b + "ffn_res_query.weight", {kD}, kTypeF32, s.f32(kD, 0.5f));
		w.tensor(b + "ffn_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
		w.tensor(b + "ffn_gate_inp.weight", {kD, kExperts}, kTypeF32,
		         s.f32(kD * kExperts, 0.3f));
		w.tensor(b + "exp_probs_b.bias", {kExperts}, kTypeF32, s.f32(kExperts, 0.2f));
		if (l < 4u) {
			w.tensor(b + "ffn_gate_up_exps.weight", {kD, 2u * kFf, kExperts},
			         kTypeNvfp4,
			         s.nvfp4(static_cast<size_t>(kD) * 2u * kFf * kExperts));
			w.tensor(b + "ffn_down_exps.weight", {kFf, kD, kExperts}, kTypeNvfp4,
			         s.nvfp4(static_cast<size_t>(kFf) * kD * kExperts));
			w.tensor(b + "ffn_gate_up_exps.scale", {kExperts}, kTypeF32,
			         s.f32(kExperts, 0.3f, 1.0f));
			w.tensor(b + "ffn_down_exps.scale", {kExperts}, kTypeF32,
			         s.f32(kExperts, 0.3f, 1.0f));
		} else {
			w.tensor(b + "ffn_gate_up_exps.weight", {kD, 2u * kFf, kExperts}, kTypeQ8_0,
			         s.q8_0(static_cast<size_t>(kD) * 2u * kFf * kExperts, 0.002f));
			w.tensor(b + "ffn_down_exps.weight", {kFf, kD, kExperts}, kTypeQ8_0,
			         s.q8_0(static_cast<size_t>(kFf) * kD * kExperts, 0.002f));
		}
		if (l >= kLoopStart && l < kLoopEnd) {
			w.tensor(b + "loop_msg_query.weight", {kD, 4u}, kTypeF32,
			         s.f32(kD * 4u, 0.5f));
			for (const char *c : {"q", "k", "v", "ffn"}) {
				const std::string cb = b + "loop_" + c + "_ctrl_";
				w.tensor(cb + "down.weight", {2u * kD, kRank}, kTypeF32,
				         s.f32(2u * kD * kRank, 0.2f));
				w.tensor(cb + "gain.weight", {kRank, kD}, kTypeF32,
				         s.f32(kRank * kD, 0.3f));
				w.tensor(cb + "forget.weight", {kRank, kD}, kTypeF32,
				         s.f32(kRank * kD, 0.3f));
			}
		}
	}
	return w.write(path) ? path : std::string();
}

/* choices[0].message.tool_calls of a chat completion (nullptr when absent). */

} /* namespace */

void test_serve_inkling2_tool_calls(const fs::path &tmp_root)
{
	const fs::path model = tmp_root / "ink2_tools.gguf";
	CHECK(!write_ink2_tool_model(model.string(), 11u).empty(),
	      "write the synthetic inkling2 checkpoint");
	GgufFile gf;
	Tokenizer tok;
	std::string err;
	CHECK(gf.open(model.string(), &err) == 0 && tok.load_from_gguf(gf, &err) == 0, err);

	ServerOptions so = constrained_server_opts(model, "ink2-tools");
	so.engine.prefix_cache_slots = 0u;
	CinderServer srv;
	CHECK(srv.start(so, &err) == 0, err.c_str());
	CHECK(srv.wait_ready(30000u, &err) == 0, err.c_str());
	const uint16_t port = srv.bound_port();
	const std::string no_think = R"("chat_template_kwargs":{"enable_thinking":false})";
	JsonValue tools_json;
	CHECK(json_parse(kTestTools, tools_json) == 0, "tools JSON");

	auto req = [&](const std::string &messages, const std::string &choice,
	               const std::string &extra) {
		return std::string(R"({"model":"ink2-tools","messages":)") + messages + "," +
		       no_think + R"(,"temperature":0,"max_tokens":400,"tools":)" + kTestTools +
		       R"(,"tool_choice":)" + choice + extra + "}";
	};
	auto prompt_len = [&](const std::vector<ChatMessage> &msgs, bool with_tools) {
		std::vector<int32_t> ids;
		tok.format_messages(ArchKind::Inkling2Loop, msgs, true, /*enable_thinking=*/false,
		                    ids, nullptr, with_tools ? &tools_json : nullptr);
		return static_cast<int64_t>(ids.size());
	};
	auto user = [](const char *content) {
		ChatMessage m;
		m.role = "user";
		m.content = content;
		return m;
	};
	const std::string weather_q = R"([{"role":"user","content":"Weather in Paris?"}])";

	/* 1. Required, one call, non-streaming: schema-valid call, null content, and the prompt is the template's render. */
	{
		const std::string r = post_chat(
			port, req(weather_q, R"("required")", R"(,"parallel_tool_calls":false)"));
		CHECK(r.find("200 OK") != std::string::npos,
		      "required tool call request: " + http_body(r));
		const JsonValue j = parse_resp_json(r);
		const JsonValue *chp = first_choice(j);
		const JsonValue *tcs = message_tool_calls(j);
		CHECK(chp && chp->find("finish_reason")->as_string() == "tool_calls" &&
		              chp->find("message")->find("content")->is_null() && tcs &&
		              tcs->as_array().size() == 1u && tool_call_ok(tcs->as_array()[0]),
		      "one schema-valid call with null content: " + http_body(r));
		CHECK(usage_prompt_tokens(j) == prompt_len({user("Weather in Paris?")}, true),
		      "the prompt carries the tool declaration: " +
		              std::to_string(usage_prompt_tokens(j)) + " vs " +
		              std::to_string(prompt_len({user("Weather in Paris?")}, true)));
	}
	/* 2. Named function, streaming: one complete tool_calls delta, no content leaks (markers and JSON are held back). */
	{
		const SseSummary s = summarize_sse(
			post_chat(port, req(weather_q,
		                            R"({"type":"function","function":{"name":"get_time"}})",
		                            R"(,"stream":true,"parallel_tool_calls":false)")));
		CHECK(s.done && s.finish == "tool_calls" && s.tool_calls.size() == 1u &&
		              s.tool_calls[0].find("index")->as_int(-1) == 0 &&
		              tool_call_ok(s.tool_calls[0], "get_time") && s.content.empty(),
		      "streamed named tool call, content='" + s.content + "'");
	}
	/* 3. Required with parallel calls allowed: every completed call is valid. */
	{
		const JsonValue j =
			parse_resp_json(post_chat(port, req(weather_q, R"("required")", "")));
		const JsonValue *chp = first_choice(j);
		const JsonValue *tcs = message_tool_calls(j);
		CHECK(chp && chp->find("finish_reason") && tcs && !tcs->as_array().empty(),
		      "parallel tool calls response");
		const std::string fr = chp->find("finish_reason")->as_string();
		CHECK(fr == "tool_calls" || fr == "length", "parallel tool calls finish: " + fr);
		for (const JsonValue &tc : tcs->as_array())
			CHECK(tool_call_ok(tc), "parallel tool call valid: " + json_stringify(tc));
	}
	/* 3b. Streaming parallel calls: indexed in order, each complete and valid. */
	{
		const SseSummary s = summarize_sse(
			post_chat(port, req(weather_q, R"("required")", R"(,"stream":true)")));
		CHECK(s.done && !s.tool_calls.empty() &&
		              (s.finish == "tool_calls" || s.finish == "length"),
		      "streamed parallel calls: finish=" + s.finish);
		for (size_t i = 0; i < s.tool_calls.size(); i++)
			CHECK(s.tool_calls[i].find("index")->as_int(-1) ==
			                      static_cast<int64_t>(i) &&
			              tool_call_ok(s.tool_calls[i]),
			      "streamed parallel call " + std::to_string(i) + ": " +
			              json_stringify(s.tool_calls[i]));
	}
	/* 4. Multi-turn: assistant tool_calls, a tool result and a named tool result in the history render as the template does. */
	{
		const std::string msgs =
			R"([{"role":"system","content":"Be brief."},{"role":"user","content":"Weather in Rome?"},)"
			R"({"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather",)"
			R"("arguments":"{\"city\":\"Rome\"}"}}]},{"role":"tool","tool_call_id":"call_1","content":"{\"temp\":21}"}])";
		ChatMessage sys = user("Be brief.");
		sys.role = "system";
		ChatMessage asst;
		asst.role = "assistant";
		asst.tool_calls = {ChatToolCall{"call_1", "get_weather", "{\"city\":\"Rome\"}"}};
		ChatMessage res;
		res.role = "tool";
		res.content = "{\"temp\":21}";
		res.tool_call_id = "call_1";
		const std::string r = post_chat(
			port, req(msgs, R"("required")", R"(,"parallel_tool_calls":false)"));
		const JsonValue j = parse_resp_json(r);
		const JsonValue *tcs = message_tool_calls(j);
		CHECK(r.find("200 OK") != std::string::npos && tcs &&
		              tcs->as_array().size() == 1u && tool_call_ok(tcs->as_array()[0]),
		      "multi-turn tool conversation: " + http_body(r));
		CHECK(usage_prompt_tokens(j) ==
		              prompt_len({sys, user("Weather in Rome?"), asst, res}, true),
		      "history renders as the template does: " +
		              std::to_string(usage_prompt_tokens(j)));
		/* The prompt ids are the encoding of the rendered template text: no BPE restart at any joint of the markup. */
		const std::vector<ChatMessage> convo = {sys, user("Weather in Rome?"), asst, res};
		std::string rendered;
		for (const ChatSegment &seg :
		     tok.render_messages(ArchKind::Inkling2Loop, convo, true,
		                         /*enable_thinking=*/false, &tools_json))
			rendered += seg.text;
		std::vector<int32_t> convo_ids;
		tok.format_messages(ArchKind::Inkling2Loop, convo, true, /*enable_thinking=*/false,
		                    convo_ids, nullptr, &tools_json);
		CHECK(convo_ids == tok.encode(rendered, false, true),
		      "prompt ids equal encode() of the rendered text");

		/* An explicit name on the tool message wins over the call it answers; the legacy "function" role is a tool result. */
		const std::string named =
			R"([{"role":"user","content":"Weather in Rome?"},{"role":"assistant","content":null,"tool_calls":[{"id":"call_1",)"
			R"("type":"function","function":{"name":"get_weather","arguments":"{}"}}]},)"
			R"({"role":"tool","tool_call_id":"call_1","name":"legacy_fn","content":"x"},{"role":"function","name":"only_name","content":"y"}])";
		ChatMessage asst2;
		asst2.role = "assistant";
		asst2.tool_calls = {ChatToolCall{"call_1", "get_weather", "{}"}};
		ChatMessage t1;
		t1.role = "tool";
		t1.content = "x";
		t1.tool_call_id = "call_1";
		t1.name = "legacy_fn";
		ChatMessage t2;
		t2.role = "tool";
		t2.content = "y";
		t2.name = "only_name";
		const JsonValue jn = parse_resp_json(post_chat(
			port, req(named, R"("required")", R"(,"parallel_tool_calls":false)")));
		CHECK(usage_prompt_tokens(jn) ==
		              prompt_len({user("Weather in Rome?"), asst2, t1, t2}, true),
		      "tool message names reach the prompt: " +
		              std::to_string(usage_prompt_tokens(jn)));
	}
	/* 5. tool_choice "none": the declaration is left out and nothing is parsed. */
	{
		const JsonValue j =
			parse_resp_json(post_chat(port, req(weather_q, R"("none")", "")));
		const JsonValue *chp = first_choice(j);
		CHECK(chp && chp->find("finish_reason") && !message_tool_calls(j) &&
		              chp->find("finish_reason")->as_string() != "tool_calls",
		      "tool_choice none yields no tool calls");
		CHECK(usage_prompt_tokens(j) == prompt_len({user("Weather in Paris?")}, false),
		      "tool_choice none leaves the declaration out");
	}
	/* 6. tool_choice "auto": the unconstrained reply of a random model is still parsed into a well-formed response. */
	for (int seed = 1; seed <= 6; seed++) {
		const std::string r =
			post_chat(port, req(weather_q, R"("auto")",
		                            R"(,"temperature":1.0,"max_tokens":120,"seed":)" +
		                                    std::to_string(seed)));
		const JsonValue j = parse_resp_json(r);
		const JsonValue *chp = first_choice(j);
		CHECK(r.find("200 OK") != std::string::npos && chp && chp->find("finish_reason"),
		      "auto reply shape: " + http_body(r));
		const std::string fr = chp->find("finish_reason")->as_string();
		CHECK(fr == "stop" || fr == "length" || fr == "tool_calls",
		      "auto finish reason: " + fr);
		if (const JsonValue *tcs = message_tool_calls(j)) {
			CHECK(fr == "tool_calls" || fr == "length", "auto reply with calls: " + fr);
			for (const JsonValue &tc : tcs->as_array())
				CHECK(tc.find("id") && tc.find("function") &&
				              tc.find("function")->find("name") &&
				              tc.find("function")->find("arguments"),
				      "auto call shape: " + json_stringify(tc));
		}
	}
	/* 7. An unsupported parameter schema is rejected for this format too. */
	{
		const std::string bad =
			std::string(
				R"({"model":"ink2-tools","messages":[{"role":"user","content":"x"}],"tool_choice":"required",)") +
			R"("tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"a":{"type":"array","uniqueItems":true}}}}}]})";
		const std::string r = post_chat(port, bad);
		CHECK(r.find("400 Bad Request") != std::string::npos &&
		              http_body(r).find("uniqueItems") != std::string::npos,
		      "unsupported tool schema: " + http_body(r));
	}
	CHECK(metric_u64(port, "cinder_serve_tool_calls_total") >= 4u, "tool call counter");
	srv.stop();
	std::printf("[PASS] serve_inkling2_tool_calls (required/named/parallel, SSE, prompt "
	            "template, none, auto, 400)\n");
}

/* Thrown from a constraint callback to model an abrupt exit in the middle of a draft window. */

namespace
{

bool reference_embedding(const fs::path &dir, const std::vector<int32_t> &ids, EmbedPoolMode pool,
                         std::vector<float> &out, std::string &err)
{
	std::unique_ptr<ModelStore> store;
	if (open_model_store(dir.string(), store, &err) != 0)
		return false;
	ModelConfig cfg;
	if (store->parse_model_config(cfg, &err) != 0)
		return false;
	auto cpu = create_cpu_backend();
	if (cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) != 0 ||
	    cpu->alloc_state(64u) != 0) {
		err = "reference backend load";
		return false;
	}
	const uint32_t n = static_cast<uint32_t>(ids.size());
	const uint32_t D = cfg.d_model;
	if (cpu->embed_tokens(ids.data(), n) != 0 ||
	    cpu->run_layer_range(0u, cfg.n_layers, 0u, n) != 0) {
		err = "reference forward";
		return false;
	}
	std::vector<float> logits_before(cfg.vocab_size), logits_after(cfg.vocab_size);
	if (cpu->final_norm_and_lm_head(n, true, logits_before.data()) != 0) {
		err = "reference logits";
		return false;
	}
	std::vector<float> rows(static_cast<size_t>(n) * D);
	const int rc = cpu->extract_last_hidden(n, rows.data());
	if (rc != 0) {
		err = "extract_last_hidden rc=" + std::to_string(rc);
		return false;
	}
	if (cpu->final_norm_and_lm_head(n, true, logits_after.data()) != 0 ||
	    logits_before != logits_after) {
		err = "extract_last_hidden must not disturb the logits path";
		return false;
	}

	/* logit[v] must equal dot(last row, embed[v]) for the tied lm_head (the store's canonical tensor name). */
	const TensorView *tv = store->find_tensor("token_embd.weight");
	std::vector<uint8_t> scratch;
	const uint8_t *ptr = nullptr;
	size_t nbytes = 0u;
	if (!tv || store->materialize_tensor(*tv, scratch, &ptr, &nbytes, &err) != 0) {
		err = "tied embedding materialize: " + err;
		return false;
	}
	const size_t vd = static_cast<size_t>(cfg.vocab_size) * D;
	if (!(tv->type == GgmlType::BF16 && nbytes == vd * 2u) &&
	    !(tv->type == GgmlType::F32 && nbytes == vd * 4u)) {
		err = "unexpected token_embd layout (" + std::to_string(nbytes) + " bytes)";
		return false;
	}
	const float *last = rows.data() + static_cast<size_t>(n - 1u) * D;
	for (uint32_t v = 0u; v < cfg.vocab_size; v++) {
		double dot = 0.0;
		for (uint32_t d = 0u; d < D; d++) {
			float w = 0.0f;
			if (tv->type == GgmlType::BF16) {
				uint16_t b = 0u;
				std::memcpy(&b, ptr + (static_cast<size_t>(v) * D + d) * 2u, 2u);
				w = bf16_to_f32(b);
			} else {
				std::memcpy(&w, ptr + (static_cast<size_t>(v) * D + d) * 4u, 4u);
			}
			dot += static_cast<double>(last[d]) * static_cast<double>(w);
		}
		if (std::fabs(dot - static_cast<double>(logits_before[v])) > 1e-3) {
			err = "extract_last_hidden row is not lm_head's input at vocab id " +
			      std::to_string(v);
			return false;
		}
	}

	out.assign(D, 0.0f);
	if (pool == EmbedPoolMode::LastToken) {
		std::copy(last, last + D, out.begin());
	} else {
		std::vector<double> acc(D, 0.0);
		for (uint32_t t = 0u; t < n; t++) {
			for (uint32_t d = 0u; d < D; d++)
				acc[d] += static_cast<double>(rows[static_cast<size_t>(t) * D + d]);
		}
		for (uint32_t d = 0u; d < D; d++)
			out[d] = static_cast<float>(acc[d] / static_cast<double>(n));
	}
	return true;
}

} /* namespace */

void test_embed_sequence_engine(const fs::path &q35_dir, const fs::path &tmp_root, bool cpu_only)
{
	std::string err;
	const std::vector<int32_t> ids = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};

	std::vector<float> ref_mean, ref_last;
	CHECK(reference_embedding(q35_dir, ids, EmbedPoolMode::Mean, ref_mean, err), err);
	CHECK(reference_embedding(q35_dir, ids, EmbedPoolMode::LastToken, ref_last, err), err);
	CHECK(max_abs_diff(ref_mean, ref_last) > 1e-4f,
	      "mean and last-token pooling differ on this model");

	EngineOptions opts = sampling_engine_opts(q35_dir, ExecMode::SingleCpu);
	opts.prefill_chunk = 4u; /* 10 tokens -> chunks of 4, 4, 2 */
	DualGpuEngine eng;
	CHECK(eng.init(opts, &err) == 0, err.c_str());
	const uint32_t D = eng.config().d_model;

	/* 1. Pooling math across chunk boundaries equals the single-pass reference. */
	std::vector<float> mean_raw, mean_unit, last_raw, last_unit;
	CHECK(eng.embed_sequence(ids, EmbedPoolMode::Mean, false, mean_raw, &err) == 0,
	      err.c_str());
	CHECK(eng.embed_sequence(ids, EmbedPoolMode::Mean, true, mean_unit, &err) == 0,
	      err.c_str());
	CHECK(eng.embed_sequence(ids, EmbedPoolMode::LastToken, false, last_raw, &err) == 0,
	      err.c_str());
	CHECK(eng.embed_sequence(ids, EmbedPoolMode::LastToken, true, last_unit, &err) == 0,
	      err.c_str());
	CHECK(mean_raw.size() == D && mean_unit.size() == D && last_raw.size() == D &&
	              last_unit.size() == D,
	      "embeddings have d_model entries");
	CHECK(max_abs_diff(mean_raw, ref_mean) < 1e-4f,
	      "mean pooling equals the reference: " +
	              std::to_string(max_abs_diff(mean_raw, ref_mean)));
	CHECK(max_abs_diff(last_raw, ref_last) < 1e-4f,
	      "last-token pooling equals the reference: " +
	              std::to_string(max_abs_diff(last_raw, ref_last)));
	CHECK(std::fabs(vec_l2(mean_unit) - 1.0) < 1e-5 &&
	              std::fabs(vec_l2(last_unit) - 1.0) < 1e-5,
	      "l2_normalize yields unit vectors");
	{
		std::vector<float> scaled = mean_raw;
		const double n = vec_l2(mean_raw);
		for (float &x : scaled)
			x = static_cast<float>(static_cast<double>(x) / n);
		CHECK(max_abs_diff(scaled, mean_unit) < 1e-5f,
		      "normalized embedding is the raw one divided by its norm");
	}

	/* 2. Repeatable: the slot is reset after every call. */
	{
		std::vector<float> again;
		CHECK(eng.embed_sequence(ids, EmbedPoolMode::Mean, false, again, &err) == 0 &&
		              again == mean_raw,
		      "a second identical call returns bit-identical values");
		std::vector<float> shorter, shorter_ref;
		const std::vector<int32_t> prefix(ids.begin(), ids.begin() + 3);
		CHECK(eng.embed_sequence(prefix, EmbedPoolMode::Mean, false, shorter, &err) == 0,
		      err.c_str());
		CHECK(reference_embedding(q35_dir, prefix, EmbedPoolMode::Mean, shorter_ref, err),
		      err);
		CHECK(max_abs_diff(shorter, shorter_ref) < 1e-4f,
		      "a shorter input after a longer one carries no leftover state");
	}

	/* 3. Invalid input. */
	{
		std::vector<float> o;
		CHECK(eng.embed_sequence({}, EmbedPoolMode::Mean, true, o, &err) == -EINVAL &&
		              o.empty(),
		      "empty input");
		const int32_t v = static_cast<int32_t>(eng.config().vocab_size);
		CHECK(eng.embed_sequence({1, v}, EmbedPoolMode::Mean, true, o, &err) == -EINVAL,
		      "id == vocab_size");
		CHECK(eng.embed_sequence({1, -1}, EmbedPoolMode::Mean, true, o, &err) == -EINVAL,
		      "negative id");
		CHECK(eng.embed_sequence(std::vector<int32_t>(129u, 1), EmbedPoolMode::Mean, true,
		                         o, &err) == -EINVAL,
		      "longer than context_len");
		CHECK(eng.embed_sequence(ids, static_cast<EmbedPoolMode>(7u), true, o, &err) ==
		              -EINVAL,
		      "unknown pooling mode");
	}

	/* 4. Never runs while a request is in flight. */
	{
		BatchSubmitItem item{};
		item.req.prompt_ids = {1, 2, 3};
		item.req.max_tokens = 2u;
		bool finished = false;
		item.on_done = [&](int, const RunStats &, const std::string &) { finished = true; };
		CHECK(eng.submit_batch_request(std::move(item)) == 0, "submit");
		std::vector<float> o;
		CHECK(eng.embed_sequence(ids, EmbedPoolMode::Mean, true, o, &err) == -EBUSY &&
		              o.empty(),
		      "embedding with a queued request must be refused with -EBUSY");
		std::string serr;
		for (int guard = 0; (eng.step_batch(&serr) || !finished) && guard < 1000; guard++) {
		}
		CHECK(finished && !eng.step_batch(&serr), "queued request drained");
		CHECK(eng.embed_sequence(ids, EmbedPoolMode::Mean, false, o, &err) == 0 &&
		              o == mean_raw,
		      "embedding works again once the engine is idle");
	}
	eng.shutdown();

	/* 5. Embeddings never touch the prefix cache or leak into generation. */
	{
		EngineOptions copts = sampling_engine_opts(q35_dir, ExecMode::SingleCpu);
		copts.prefix_cache_slots = 4u;
		copts.prefix_cache_mb = 64u;
		GenerateRequest r;
		r.prompt_ids = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
		r.max_tokens = 5u;
		RunCapture fresh;
		{
			DualGpuEngine e;
			CHECK(e.init(copts, &err) == 0, err.c_str());
			CHECK(run_captured(e, r, fresh), "fresh generation: " + fresh.err);
			e.shutdown();
		}
		DualGpuEngine e;
		CHECK(e.init(copts, &err) == 0, err.c_str());
		std::vector<float> o;
		CHECK(e.embed_sequence(ids, EmbedPoolMode::Mean, true, o, &err) == 0, err.c_str());
		RunCapture g1;
		CHECK(run_captured(e, r, g1) && g1.stats.generated_ids == fresh.stats.generated_ids,
		      "generation after an embedding equals a fresh engine's");
		const PrefixCacheStats before = e.prefix_cache_stats();
		CHECK(e.embed_sequence(r.prompt_ids, EmbedPoolMode::LastToken, true, o, &err) == 0,
		      err.c_str());
		const PrefixCacheStats after = e.prefix_cache_stats();
		CHECK(after.entries == before.entries && after.hits == before.hits &&
		              after.misses == before.misses,
		      "embed_sequence neither reads nor writes the prefix cache");
		RunCapture g2;
		CHECK(run_captured(e, r, g2) && g2.stats.generated_ids == fresh.stats.generated_ids,
		      "generation after more embeddings (prefix-cache hit path) still equals a "
		      "fresh engine's");
		e.shutdown();
	}

	/* 6. Layer-split across two CPU backends: the head lives on the second backend. */
	{
		EngineOptions o = opts;
		o.mode = ExecMode::LayerSplit;
		o.split_layer = 1u;
		o.first_gpu = GpuChoice::Cpu;
		o.second_gpu = GpuChoice::Cpu;
		o.wire_f32 = true;
		DualGpuEngine e;
		CHECK(e.init(o, &err) == 0, err.c_str());
		std::vector<float> m, l;
		CHECK(e.embed_sequence(ids, EmbedPoolMode::Mean, false, m, &err) == 0, err.c_str());
		CHECK(e.embed_sequence(ids, EmbedPoolMode::LastToken, false, l, &err) == 0,
		      err.c_str());
		CHECK(max_abs_diff(m, ref_mean) < 1e-4f && max_abs_diff(l, ref_last) < 1e-4f,
		      "layer-split embeddings equal the single-backend reference");
		RunCapture g;
		GenerateRequest r;
		r.prompt_ids = {1, 2, 3, 4};
		r.max_tokens = 3u;
		CHECK(run_captured(e, r, g), "layer-split generation after embeddings: " + g.err);
		e.shutdown();
	}

	/* 7. Native-MTP speculative engine: the target embeds, speculation keeps working afterwards. */
	{
		fs::path mtp_dir = tmp_root / "q35_mtp_embed";
		create_tiny_qwen35_mtp_dir(mtp_dir);
		DualGpuEngine e;
		CHECK(e.init(constrained_mtp_options(mtp_dir), &err) == 0, err.c_str());
		GenerateRequest r;
		r.prompt_ids = {1, 2, 3, 4, 5, 6};
		r.max_tokens = 10u;
		RunCapture before, after;
		CHECK(run_captured(e, r, before) && before.stats.spec_drafted > 0u,
		      "speculative baseline");
		std::vector<float> o;
		CHECK(e.embed_sequence({1, 2, 3, 4, 5}, EmbedPoolMode::Mean, true, o, &err) == 0 &&
		              o.size() == e.config().d_model && std::fabs(vec_l2(o) - 1.0) < 1e-5,
		      "speculative engine embeds on its target");
		CHECK(run_captured(e, r, after) &&
		              after.stats.generated_ids == before.stats.generated_ids &&
		              after.stats.spec_drafted > 0u,
		      "speculative generation after an embedding is unchanged");
		e.shutdown();
	}

	/* 8. Metal 4: the same pooled vectors as the CPU reference. */
	char metal_note[128] = "";
	if (!cpu_only) {
		EngineOptions mo = opts;
		mo.mode = ExecMode::SingleMetal;
		DualGpuEngine e;
		CHECK(e.init(mo, &err) == 0, err.c_str());
		std::vector<float> m, l, mu;
		CHECK(e.embed_sequence(ids, EmbedPoolMode::Mean, false, m, &err) == 0, err.c_str());
		CHECK(e.embed_sequence(ids, EmbedPoolMode::LastToken, false, l, &err) == 0,
		      err.c_str());
		CHECK(e.embed_sequence(ids, EmbedPoolMode::Mean, true, mu, &err) == 0, err.c_str());
		const float dm = max_abs_diff(m, mean_raw), dl = max_abs_diff(l, last_raw),
			    du = max_abs_diff(mu, mean_unit);
		CHECK(dm < 1e-3f && dl < 1e-3f && du < 1e-3f,
		      "Metal vs CPU embedding parity: mean " + std::to_string(dm) + " last " +
		              std::to_string(dl) + " unit " + std::to_string(du));
		std::snprintf(metal_note, sizeof(metal_note),
		              ", Metal parity max_abs mean %.2e last %.2e unit %.2e", dm, dl, du);
		GenerateRequest r;
		r.prompt_ids = {1, 2, 3, 4};
		r.max_tokens = 3u;
		RunCapture g;
		CHECK(run_captured(e, r, g), "metal generation after embeddings: " + g.err);
		e.shutdown();
	}
	std::printf("[PASS] embed_sequence_engine (%s): pooling, normalization, idempotence, "
	            "-EBUSY, prefix-cache isolation, "
	            "layer-split, MTP engine%s\n",
	            cpu_only ? "cpu" : "cpu+metal", metal_note);
}

/*
 * Inkling 2's output head is a depth mix of every block state, so "the hidden state before lm_head" is a
 * model-specific computation on each backend. The rows must be lm_head's exact input, and the engine must pool the
 * same rows in every topology: single device, both layer-split owners, expert split, and CPU vs Metal.
 */

} /* namespace cinder::serve_test */
