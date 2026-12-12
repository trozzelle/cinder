/*
 * libFuzzer harness for the Cinder router/model TOML parser (src/cli/cinder_toml.cpp).
 *
 * Build with:  clang++ -std=c++20 -g -fsanitize=fuzzer,address,undefined -Isrc \
 *                 tests/fuzz/fuzz_toml.cpp src/cli/cinder_toml.cpp
 * Without libFuzzer, -DCINDER_FUZZ_STANDALONE adds a main() that replays the files named on the
 * command line, or a built-in deterministic corpus when none are given.
 */

#include "cli/cinder_toml.h"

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
	cinder::cli::TomlTable tbl;
	std::string err;
	const int rc = cinder::cli::parse_toml_string(input, "fuzz.toml", tbl, &err);
	if (rc != 0) {
		if (!tbl.entries.empty() || err.empty())
			std::abort();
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
			"",
			"[server]\nport = 18080\nhost = \"127.0.0.1\"\n",
			"[[models]]\nname = 'qwen'\nargs = [\"--mode\", \"auto\"]\n",
			"a.b.c = 0x1_ff\nd = -3.14e+2\nflag = true\n",
			"[a.b.c.d.e.f.g.h.i.j.k.l.m.n.o.p.q]\nx = 1\n",
			"bad = \"unterminated\\u0000\n",
			"[dup]\nx = 1\n[dup]\ny = 2\n",
			"arr = [1, \"mixed\"]\n",
		};
		uint32_t rng = 0x70a1c0deu;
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
