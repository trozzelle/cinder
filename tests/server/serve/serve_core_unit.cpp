#include "server/serve/serve_suites.h"
#include "server/serve/serve_test_harness.h"
#include "base/model_alias.h"
#include "formats/model_store.h"
#include "runtime/cache/prefix_cache.h"
#include "text/reasoning_parser.h"
#include <cmath>
#include <fstream>

namespace cinder::serve_test
{

namespace fs = std::filesystem;

void test_default_model_alias(const fs::path &tmp_root)
{
	using cinder::engine::derive_default_model_alias;

	/* Regular GGUF files and local model directories keep their leaf name. */
	CHECK(derive_default_model_alias("/path/to/qwen3-8b.gguf") == "qwen3-8b.gguf",
	      "alias: gguf file");
	CHECK(derive_default_model_alias("qwen3-8b.gguf") == "qwen3-8b.gguf",
	      "alias: bare gguf name");
	CHECK(derive_default_model_alias("/path/to/MyModel") == "MyModel", "alias: directory");
	CHECK(derive_default_model_alias("/path/to/MyModel/") == "MyModel",
	      "alias: directory trailing slash");
	CHECK(derive_default_model_alias("/path/to/MyModel///") == "MyModel",
	      "alias: directory trailing slashes");
	CHECK(derive_default_model_alias("") == "cinder-model", "alias: empty path");
	CHECK(derive_default_model_alias("/") == "cinder-model", "alias: root");

	/* Hugging Face Hub cache snapshots resolve to org/repo, or repo alone. */
	const std::string hub = "/home/u/.cache/huggingface/hub/";
	CHECK(derive_default_model_alias(hub + "models--mlx-community--Qwen3-8B-4bit/snapshots/"
	                                       "8f3a1b9c0d2e4f5a6b7c8d9e0f1a2b3c4d5e6f70") ==
	              "mlx-community/Qwen3-8B-4bit",
	      "alias: HF snapshot org/repo");
	CHECK(derive_default_model_alias(
		      hub + "models--mlx-community--Qwen3-8B-4bit/snapshots/8f3a1b9c/") ==
	              "mlx-community/Qwen3-8B-4bit",
	      "alias: HF snapshot trailing slash");
	CHECK(derive_default_model_alias(hub + "models--gpt2/snapshots/abc123") == "gpt2",
	      "alias: HF snapshot single segment");
	CHECK(derive_default_model_alias("~/.cache/huggingface/hub/models--a--b/snapshots/rev") ==
	              "a/b",
	      "alias: HF snapshot tilde path");

	/* Layouts that merely resemble the Hub cache keep the leaf name. */
	CHECK(derive_default_model_alias("/path/custom/snapshots/v1") == "v1",
	      "alias: non-HF snapshots dir");
	CHECK(derive_default_model_alias("/path/notmodels--a--b/snapshots/v1") == "v1",
	      "alias: prefix must start the dir name");
	CHECK(derive_default_model_alias("/path/models--/snapshots/v1") == "v1",
	      "alias: empty HF repo");
	CHECK(derive_default_model_alias("/path/models----b/snapshots/v1") == "v1",
	      "alias: empty HF org");
	CHECK(derive_default_model_alias("/path/models--a--/snapshots/v1") == "v1",
	      "alias: empty HF repo after org");
	CHECK(derive_default_model_alias("/path/models--a--b/other/v1") == "v1",
	      "alias: HF repo without snapshots dir");
	CHECK(derive_default_model_alias("/path/models--a--b/snapshots/rev/model.gguf") ==
	              "model.gguf",
	      "alias: file inside HF snapshot keeps filename");

	/* Relative "." / ".." resolve to the real directory name. */
	const fs::path base = tmp_root / "alias_cwd" / "outer" / "inner";
	fs::create_directories(base);
	const fs::path hf_snap =
		tmp_root / "alias_cwd" / "models--org--repo" / "snapshots" / "rev1";
	fs::create_directories(hf_snap);
	std::error_code ec;
	const fs::path saved_cwd = fs::current_path(ec);
	CHECK(!ec, "alias: read cwd");
	fs::current_path(base, ec);
	CHECK(!ec, "alias: chdir inner");
	const std::string dot = derive_default_model_alias(".");
	const std::string dot_slash = derive_default_model_alias("./");
	const std::string dotdot = derive_default_model_alias("..");
	const std::string trailing = derive_default_model_alias("../inner/.");
	fs::current_path(hf_snap, ec);
	CHECK(!ec, "alias: chdir HF snapshot");
	const std::string hf_dot = derive_default_model_alias(".");
	fs::current_path(saved_cwd, ec);
	CHECK(!ec, "alias: restore cwd");
	CHECK(dot == "inner", "alias: '.' resolves to directory name");
	CHECK(dot_slash == "inner", "alias: './' resolves to directory name");
	CHECK(dotdot == "outer", "alias: '..' resolves to parent directory name");
	CHECK(trailing == "inner", "alias: trailing '.' component resolves");
	CHECK(hf_dot == "org/repo", "alias: '.' inside HF snapshot resolves to org/repo");

	/* A symlinked .gguf leaf keeps its own (lexical) name rather than its target's. */
	const fs::path link_dir = tmp_root / "alias_link";
	fs::create_directories(link_dir);
	{
		std::ofstream(link_dir / "real-weights.gguf") << "x";
	}
	fs::create_symlink(link_dir / "real-weights.gguf", link_dir / "friendly.gguf", ec);
	CHECK(!ec, "alias: create symlink");
	CHECK(derive_default_model_alias((link_dir / "friendly.gguf").string()) == "friendly.gguf",
	      "alias: symlinked gguf leaf is not dereferenced");
}

void test_json()
{
	JsonValue v;
	std::string err;
	CHECK(json_parse(
		      R"({"a":1,"b":-2.5,"c":"hi\n\"\\","d":[true,false,null],"u":"\u0041\uD83D\uDE00"})",
		      v, &err) == 0,
	      err.c_str());
	CHECK(v.is_object(), "root object");
	CHECK(v.find("a")->as_int() == 1, "int");
	CHECK(std::fabs(v.find("b")->as_double() + 2.5) < 1e-9, "double");
	CHECK(v.find("c")->as_string() == "hi\n\"\\", "escapes");
	CHECK(v.find("u")->as_string() == "A\xF0\x9F\x98\x80", "surrogate pair utf8");

	std::string s = json_stringify(v);
	JsonValue v2;
	CHECK(json_parse(s, v2, &err) == 0 && v2.find("c")->as_string() == "hi\n\"\\", "roundtrip");

	CHECK(json_parse("{bad", v2, &err) != 0, "malformed must fail");
	CHECK(json_parse("[1,2] trailing", v2, &err) != 0, "trailing must fail");

	/* Out-of-range floats, exact +-2^63 boundaries, and unpaired surrogates */
	CHECK(json_parse(
		      R"({"big":1e30,"neg":-1e30,"sub":1e-320,"p63":9223372036854775808.0,"n63":-9223372036854775808.0})",
		      v2, &err) == 0,
	      "huge, boundary, and subnormal floats must parse");
	CHECK(v2.find("big")->as_int(77) == 77,
	      "out-of-range positive float as_int must return default");
	CHECK(v2.find("neg")->as_int(88) == 88,
	      "out-of-range negative float as_int must return default");
	CHECK(v2.find("p63")->as_int(99) == 99, "exact +2^63 float as_int must return default");
	CHECK(v2.find("n63")->as_int(99) == std::numeric_limits<int64_t>::min(),
	      "exact -2^63 float as_int must return INT64_MIN");
	CHECK(std::isfinite(v2.find("sub")->as_double(1.0)), "subnormal float must remain finite");
	CHECK(json_parse(R"("\uD800")", v2, &err) != 0, "unpaired high surrogate must fail");
	CHECK(json_parse(R"("\uDC00")", v2, &err) != 0, "unpaired low surrogate must fail");
	CHECK(json_parse(R"("\uD800a")", v2, &err) != 0,
	      "high surrogate without low surrogate must fail");
	std::printf("[PASS] json_parser_and_serializer\n");
}

void test_reasoning_and_stop_filters()
{
	/* 1-byte streaming split of <think>...</think> */
	std::string sample = "  <think>step 1\nstep 2</think>\nFinal answer!";
	ReasoningStreamParser rp(true, false);
	std::string r_all, c_all;
	for (char ch : sample) {
		ReasoningDelta d = rp.feed(std::string_view(&ch, 1));
		r_all.append(d.reasoning);
		c_all.append(d.content);
	}
	ReasoningDelta fin = rp.finish();
	r_all.append(fin.reasoning);
	c_all.append(fin.content);
	CHECK(r_all == "step 1\nstep 2", "1-byte reasoning split mismatch");
	CHECK(c_all == "Final answer!", "1-byte content split mismatch");

	/* No <think> tag at all */
	ReasoningStreamParser rp2(true, false);
	ReasoningDelta d2 = rp2.feed("Hello world");
	ReasoningDelta f2 = rp2.finish();
	CHECK(d2.reasoning.empty() && f2.reasoning.empty(), "no reasoning expected");
	CHECK(d2.content + f2.content == "Hello world", "plain content mismatch");

	/* StopSequenceFilter holdback */
	StopSequenceFilter sf({"STOP", "END"});
	std::string out;
	for (const char *tok : {"Hel", "lo ", "ST", "OP", "ignored"})
		out.append(sf.feed(tok));
	CHECK(sf.stopped() && sf.matched_stop() == "STOP", "stop sequence not triggered");
	CHECK(out == "Hello ", "stop sequence leaked bytes");

	/* Multibyte UTF-8 safety: 1-byte feeding must never split UTF-8 codepoints across chunks */
	StopSequenceFilter sf_u8({"STOP_LONG_SEQ"});
	std::string u8_in = "Hi \xF0\x9F\x98\x80 ok \xE4\xB8\xAD STOP_LONG_SEQ tail";
	std::string u8_out;
	for (char ch : u8_in) {
		std::string piece = sf_u8.feed(std::string_view(&ch, 1));
		CHECK(is_valid_utf8(piece), "StopSequenceFilter emitted split UTF-8 chunk");
		u8_out.append(piece);
	}
	CHECK(sf_u8.stopped() && u8_out == "Hi \xF0\x9F\x98\x80 ok \xE4\xB8\xAD ",
	      "UTF-8 StopSequenceFilter output mismatch");

	/* Utf8StreamBuffer without stop sequences: 1-byte and 2-byte split CJK/emoji */
	Utf8StreamBuffer u8_buf;
	std::string u8_stream_in = "A\xE4\xBA\xBA\xF0\x9F\x98\x80Z";
	std::string u8_stream_out;
	for (size_t i = 0; i < u8_stream_in.size(); i++) {
		std::string piece = u8_buf.feed(std::string_view(&u8_stream_in[i], 1));
		CHECK(is_valid_utf8(piece), "Utf8StreamBuffer emitted split UTF-8 chunk");
		u8_stream_out.append(piece);
	}
	u8_stream_out.append(u8_buf.finish());
	CHECK(u8_stream_out == u8_stream_in, "Utf8StreamBuffer reassembled text mismatch");
	std::printf("[PASS] reasoning_parser_and_stop_filter\n");
}

void test_hybrid_prefix_cache_parity(const fs::path &model_dir, bool cpu_only)
{
	EngineOptions opts;
	opts.model_path = model_dir.string();
	opts.mode = cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;
	opts.context_len = 64u;
	opts.prefill_chunk = 4u;
	opts.temperature = 0.0f;
	opts.dump_logits = true;
	opts.prefix_cache_slots = 4u;
	opts.prefix_cache_mb = 64u;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, err.c_str());

	std::vector<int32_t> turn1 = {1, 2, 3, 4, 5, 6};
	GenerateRequest req1;
	req1.prompt_ids = turn1;
	req1.max_tokens = 6u;
	req1.prefix_checkpoint_pos = 3u; /* system-prompt boundary at token 3 */

	RunStats st1;
	CHECK(eng.generate(req1, st1, nullptr, &err) == 0, err.c_str());
	CHECK(!st1.prefix_cache_hit, "first request must be cache miss");
	CHECK(eng.prefix_cache_stats().entries == 2u, "expected system + turn-end checkpoints");

	/* Request 2 shares system prefix [1, 2, 3] */
	std::vector<int32_t> req2_prompt = {1, 2, 3, 9, 10, 11};
	GenerateRequest req2;
	req2.prompt_ids = req2_prompt;
	req2.max_tokens = 4u;
	RunStats st2_cached;
	CHECK(eng.generate(req2, st2_cached, nullptr, &err) == 0, err.c_str());
	CHECK(st2_cached.prefix_cache_hit && st2_cached.cached_prompt_tokens == 3u,
	      "expected system-prompt prefix cache hit of length 3");

	/* Compare against fresh uncached run on same prompt */
	eng.clear_prefix_cache();
	RunStats st2_uncached;
	CHECK(eng.generate(req2, st2_uncached, nullptr, &err) == 0, err.c_str());
	CHECK(!st2_uncached.prefix_cache_hit, "cleared cache must miss");
	CHECK(st2_cached.generated_ids == st2_uncached.generated_ids,
	      "system prefix cache hit generated_ids mismatch");
	float max_err = 0.0f;
	for (size_t i = 0; i < st2_cached.last_logits.size(); i++)
		max_err = std::max(max_err, std::fabs(st2_cached.last_logits[i] -
		                                      st2_uncached.last_logits[i]));
	CHECK(max_err < 1e-4f, "system prefix cache hit logit error >= 1e-4");

	/* Multi-turn hit extending turn2's processed tokens (prompt + generated[0..G-2]) */
	std::vector<int32_t> turn3 = req2_prompt;
	for (size_t i = 0; i + 1u < st2_uncached.generated_ids.size(); i++)
		turn3.push_back(st2_uncached.generated_ids[i]);
	turn3.push_back(14);
	turn3.push_back(15);

	GenerateRequest req3;
	req3.prompt_ids = turn3;
	req3.max_tokens = 4u;
	RunStats st3_cached, st3_uncached;
	CHECK(eng.generate(req3, st3_cached, nullptr, &err) == 0, err.c_str());
	CHECK(st3_cached.prefix_cache_hit && st3_cached.cached_prompt_tokens == turn3.size() - 2u,
	      "expected multi-turn prefix cache hit");

	eng.clear_prefix_cache();
	CHECK(eng.generate(req3, st3_uncached, nullptr, &err) == 0, err.c_str());
	CHECK(st3_cached.generated_ids == st3_uncached.generated_ids,
	      "multi-turn prefix cache hit generated_ids mismatch");

	float mt_err = 0.0f;
	for (size_t i = 0; i < st3_cached.last_logits.size(); i++)
		mt_err = std::max(
			mt_err, std::fabs(st3_cached.last_logits[i] - st3_uncached.last_logits[i]));
	CHECK(mt_err < 1e-4f, "multi-turn prefix cache hit logit error >= 1e-4");

	std::printf("[PASS] hybrid_prefix_cache_parity (qwen35 %s): sys_err=%.3e turn_err=%.3e\n",
	            cpu_only ? "CPU" : "Metal", max_err, mt_err);
}

/* Create a tiny pure-attention Qwen3 dir (for partial-prefix & EOS+stop tests) */

void test_stop_filter_with_eos(const fs::path &tmp_root)
{
	fs::path dir = tmp_root / "q3_eos";
	create_tiny_qwen3_dir(dir, true);

	EngineOptions opts;
	opts.model_path = dir.string();
	opts.mode = ExecMode::SingleCpu;
	opts.context_len = 32u;
	opts.temperature = 0.0f;
	opts.prefix_cache_slots = 0u;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, err.c_str());

	/* Model emits token 1 ("b") then EOS token 45 ("<|im_end|>").
	 * Use stop_strings = {"bx"} so "b" is held back when EOS arrives!
	 * Without the fix, "b" was dropped and EOS tail ("<|im_end|>") leaked. */
	GenerateRequest req;
	req.prompt_ids = {0};
	req.max_tokens = 8u;
	req.stop_strings = {"bx"};

	std::string emitted;
	RunStats st;
	int rc = eng.generate(
		req, st,
		[&](int32_t tok_id, const std::string &piece) {
			if (tok_id >= 0 && eng.tokenizer().is_eos(tok_id))
				return;
			emitted.append(piece);
		},
		&err);
	CHECK(rc == 0, err.c_str());
	CHECK(!st.stopped_by_sequence, "should stop on EOS, not stop sequence");
	CHECK(emitted == "b", "held-back valid token must flush without dropping or leaking EOS");
	std::printf("[PASS] stop_filter_with_eos (emitted='%s')\n", emitted.c_str());
}

} /* namespace cinder::serve_test */
