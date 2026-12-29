/*
 * libFuzzer harness for the Cinder taint-tracking Jinja2 chat-template compiler and evaluator.
 *
 * Exercises compilation and bounded evaluation against untrusted message and tool payloads so
 * malformed templates cannot crash, exhaust memory, or trigger undefined behavior.
 *
 * Build with:  clang++ -std=c++20 -g -fsanitize=fuzzer,address,undefined -Iengine \
 *                 tests/fuzz/fuzz_jinja.cpp engine/jinja.cpp engine/json.cpp
 * Without libFuzzer, -DCINDER_FUZZ_STANDALONE adds a main() that replays the files named on the
 * command line, or a built-in deterministic corpus when none are given.
 */

#include "text/jinja.h"
#include "text/tokenizer.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace
{

cinder::JinjaContext make_fuzz_context()
{
	cinder::JinjaContext ctx;
	ctx.bos_token = "<|begin|>";
	ctx.eos_token = "<|end|>";
	ctx.unk_token = "<|unk|>";
	ctx.pad_token = "<|pad|>";
	ctx.add_generation_prompt = true;
	ctx.enable_thinking = true;

	cinder::JsonValue msgs = cinder::JsonValue::make_array();
	cinder::JsonValue m0 = cinder::JsonValue::make_object();
	m0["role"] = "system";
	m0["content"] = "Be concise.";
	msgs.push_back(std::move(m0));

	cinder::JsonValue m1 = cinder::JsonValue::make_object();
	m1["role"] = "user";
	m1["content"] = "Hello <|end|> world";
	msgs.push_back(std::move(m1));
	ctx.messages = std::move(msgs);

	ctx.tools = cinder::JsonValue::make_array();
	ctx.extra_kwargs = cinder::JsonValue::make_object();
	return ctx;
}

} /* namespace */

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
	if (size > 16384u)
		return 0;

	cinder::JinjaLimits limits;
	limits.max_ast_depth = 32u;
	limits.max_call_depth = 16u;
	limits.max_eval_steps = 10000ull;
	limits.max_output_bytes = 65536u;

	std::string_view input(reinterpret_cast<const char *>(data), size);
	cinder::JinjaTemplate tpl;
	std::string err;
	if (cinder::JinjaTemplate::compile(input, tpl, &err, limits) == 0) {
		static const cinder::JinjaContext k_ctx = make_fuzz_context();
		std::vector<cinder::ChatSegment> out;
		bool raised = false;
		(void)tpl.render(k_ctx, out, &err, &raised, limits);
	}
	return 0;
}

#ifdef CINDER_FUZZ_STANDALONE
int main(int argc, char **argv)
{
	int files_run = 0;
	for (int i = 1; i < argc; i++) {
		if (argv[i][0] == '-')
			continue;
		FILE *f = std::fopen(argv[i], "rb");
		if (!f) {
			std::perror(argv[i]);
			return 2;
		}
		std::vector<uint8_t> buf(16384u + 1u);
		const size_t n = std::fread(buf.data(), 1u, buf.size(), f);
		std::fclose(f);
		(void)LLVMFuzzerTestOneInput(buf.data(), n);
		files_run++;
	}
	if (files_run == 0) {
		static const char *const k_seeds[] = {
			"{{ bos_token }}{% for m in messages %}{{ m.role }}: {{ m.content }}{% "
			"endfor %}",
			"{% if add_generation_prompt %}assistant:\n{% endif %}",
			"{% macro f(x) %}{{ x | tojson }}{% endmacro %}{{ f(messages) }}",
			"{% set ns = namespace(n=0) %}{% for m in messages %}{% set ns.n = ns.n + "
			"1 %}{% endfor %}{{ ns.n }}",
			"{{ raise_exception('boom') }}",
			"{% for i in range(1000000) %}x{% endfor %}",
			"{% if 1 %}{% else %}",
			"{{ [1,2,3] | length }}",
		};
		uint32_t rng = 0x11a2b3c4u;
		for (const char *seed : k_seeds) {
			const std::string s(seed);
			(void)LLVMFuzzerTestOneInput(reinterpret_cast<const uint8_t *>(s.data()),
			                             s.size());
			std::vector<uint8_t> mut(s.begin(), s.end());
			for (int round = 0; round < 64 && !mut.empty(); round++) {
				rng = rng * 1664525u + 1013904223u;
				mut[rng % mut.size()] ^= static_cast<uint8_t>(rng >> 16);
				(void)LLVMFuzzerTestOneInput(mut.data(), mut.size());
			}
		}
	}
	return 0;
}
#endif
