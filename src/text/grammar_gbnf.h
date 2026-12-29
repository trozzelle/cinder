/*
 * Cinder Track C: engine/grammar_gbnf.h
 *
 * Zero-dependency llama.cpp-compatible GBNF parser and compiler targeting
 * GrammarBuilder / Grammar.
 */
#ifndef CINDER_ENGINE_GRAMMAR_GBNF_H
#define CINDER_ENGINE_GRAMMAR_GBNF_H

#include "text/grammar.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace cinder {

struct GbnfCompileOptions {
	size_t             max_input_bytes = 256u * 1024u;
	uint32_t           max_repeat      = 256u;
	GrammarRootOptions root;
};

/*
 * Parse a llama.cpp-compatible GBNF grammar into `out`.
 * Requires a `root` rule. Rejects empty input, duplicate rule definitions,
 * undefined rule references, invalid UTF-8 escapes/ranges, oversized inputs
 * or repetition bounds, and left recursion through nullable prefixes.
 * Returns 0 on success, -EINVAL on syntax/semantic error, -E2BIG on size cap.
 */
int build_gbnf_grammar(std::string_view gbnf, Grammar &out, std::string *err = nullptr,
		       const GbnfCompileOptions &opts = {});

} /* namespace cinder */

#endif /* CINDER_ENGINE_GRAMMAR_GBNF_H */
