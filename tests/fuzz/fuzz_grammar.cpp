/*
 * libFuzzer harness for the Cinder JSON Schema -> CFG grammar compiler (engine/grammar.cpp).
 *
 * Parses fuzzer bytes as JSON, compiles the resulting value as a JSON Schema, and flattens the
 * grammar via GrammarBuilder::finish() when compilation succeeds.
 *
 * Build with:  clang++ -std=c++20 -g -fsanitize=fuzzer,address,undefined -Iengine \
 *                 tests/fuzz/fuzz_grammar.cpp engine/grammar.cpp engine/json.cpp
 * Without libFuzzer, -DCINDER_FUZZ_STANDALONE adds a main() that replays the files named on the
 * command line, or a built-in deterministic corpus when none are given.
 */
#include "text/grammar.h"
#include "base/json.h"
#include "text/tokenizer.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

/*
 * grammar.cpp references Tokenizer only inside TokenTrie::build(const Tokenizer &), which this
 * JSON Schema compiler harness never calls. Provide minimal link stubs so the harness builds
 * standalone on Linux and macOS without pulling in the full model/GGUF store.
 */
namespace cinder
{
std::string Tokenizer::decode_token(int32_t) const
{
	std::abort();
}
bool Tokenizer::is_control_token(int32_t) const
{
	std::abort();
}
std::vector<int32_t> Tokenizer::eos_token_ids() const
{
	std::abort();
}
} /* namespace cinder */

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
	if (size > 16384u)
		return 0;

	std::string_view input(reinterpret_cast<const char *>(data), size);
	cinder::JsonValue schema;
	if (cinder::json_parse(input, schema) != 0)
		return 0;

	cinder::GrammarBuilder builder;
	cinder::JsonSchemaCompiler compiler(builder, schema);
	uint32_t root = 0u;
	if (compiler.compile(schema, root) == 0) {
		cinder::Grammar g;
		std::string err;
		(void)builder.finish(root, g, &err);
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
			"{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"},\"n\":"
			"{\"type\":\"integer\",\"minimum\":0,\"maximum\":10}},\"required\":["
			"\"name\"]}",
			"{\"anyOf\":[{\"type\":\"string\",\"pattern\":\"^[a-z]{1,4}$\"},{\"type\":"
			"\"null\"}]}",
			"{\"type\":\"array\",\"items\":{\"enum\":[\"a\",\"b\",1,true]},"
			"\"minItems\":1,\"maxItems\":3}",
			"{\"$defs\":{\"node\":{\"type\":\"object\",\"properties\":{\"next\":{\"$"
			"ref\":\"#/$defs/node\"}}}},\"$ref\":\"#/$defs/node\"}",
			"{\"type\":\"number\",\"minimum\":-5.5,\"maximum\":5.5,\"multipleOf\":0."
			"25}",
			"{\"allOf\":[{\"type\":\"string\"},{\"type\":\"integer\"}]}",
			"{\"type\":\"object\",\"patternProperties\":{\"^[a-z]+$\":{\"type\":"
			"\"boolean\"}},\"minProperties\":1,\"maxProperties\":2}",
			"{\"if\":{\"properties\":{\"kind\":{\"const\":\"a\"}}},\"then\":{"
			"\"required\":[\"x\"]},\"else\":{\"required\":[\"y\"]}}",
		};
		uint32_t rng = 0x9e3779b9u;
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
