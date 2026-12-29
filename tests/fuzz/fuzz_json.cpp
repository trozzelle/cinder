/*
 * libFuzzer harness for the Cinder RFC 8259 JSON parser and serializers.
 *
 * Every successful parse must survive a compact stringify/reparse round trip whose output is
 * byte-identical on a second stringify; the Python-compatible writer and the key-order /
 * duplicate-key parser options are exercised on the same input.
 *
 * Build with:  clang++ -std=c++20 -g -fsanitize=fuzzer,address,undefined -Iengine \
 *                 tests/fuzz/fuzz_json.cpp engine/json.cpp
 * Without libFuzzer, -DCINDER_FUZZ_STANDALONE adds a main() that replays the files named on the
 * command line, or a built-in deterministic corpus when none are given.
 */

#include "base/json.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
	if (size > 65536u)
		return 0;

	std::string_view input(reinterpret_cast<const char *>(data), size);
	cinder::JsonValue val;
	std::string err;
	if (cinder::json_parse(input, val, &err) == 0) {
		const std::string compact = cinder::json_stringify(val);
		if (compact.find('\0') != std::string::npos)
			std::abort();
		cinder::JsonValue reparsed;
		if (cinder::json_parse(compact, reparsed, &err) != 0)
			std::abort();
		if (cinder::json_stringify(reparsed) != compact)
			std::abort();

		(void)cinder::json_dumps_python(val);
		cinder::JsonDumpsOptions opts;
		opts.indent = 2;
		opts.compact = true;
		opts.max_bytes = 262144u;
		std::string py_out;
		(void)cinder::json_dumps_python(val, opts, py_out);
	}

	cinder::JsonValue ordered;
	cinder::JsonParseOptions parse_opts;
	parse_opts.preserve_key_order = true;
	parse_opts.reject_duplicate_keys = true;
	if (cinder::json_parse(input, ordered, nullptr, parse_opts) == 0) {
		cinder::JsonDumpsOptions py_opts;
		py_opts.max_bytes = 262144u;
		std::string py_out;
		(void)cinder::json_dumps_python(ordered, py_opts, py_out);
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
		std::vector<uint8_t> buf(65536u + 1u);
		const size_t n = std::fread(buf.data(), 1u, buf.size(), f);
		std::fclose(f);
		(void)LLVMFuzzerTestOneInput(buf.data(), n);
		files_run++;
	}
	if (files_run == 0) {
		static const char *const k_seeds[] = {
			"{}",
			"[]",
			"null",
			"{\"a\":[1,2.5,-3e10,true,false,null],\"b\":{\"c\":\"\\u00e9\\n\"}}",
			"[\"\\ud83d\\ude00\",1e308,-0,9223372036854775807,-9223372036854775808]",
			"-0e8",
			"-0.0",
			"{\"a\":1,\"a\":2}",
			"[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[1]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]",
			"{\"k\":\"\\ud800\"}",
			"[1,]",
			"{\"a\" 1}",
		};
		uint32_t rng = 0x51a7f00du;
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
