/*
 * Cinder: text/grammar/internal/regex_internal.h
 *
 * Internal bounded ECMA-262 regex AST, DFA, and emission declarations.
 */
#ifndef CINDER_TEXT_GRAMMAR_INTERNAL_REGEX_H
#define CINDER_TEXT_GRAMMAR_INTERNAL_REGEX_H

#include "text/grammar.h"
#include "text/grammar_utf8.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cinder
{

struct RegexDfa {
	std::vector<grammar_utf8::CpSet>
		alphabet; /* equivalence class -> disjoint sorted codepoint ranges */
	std::vector<std::vector<int>> trans; /* trans[state][sym] -> next state or -1 */
	std::vector<uint8_t> accept;         /* 1 if accepting */
};

namespace grammar_internal
{

inline constexpr uint32_t kRegexMaxDepth = 64u;
inline constexpr uint32_t kRegexRepeatInf = 0xFFFFFFFFu;
inline constexpr size_t kMaxRegexPatternBytes = 4096u;
inline constexpr size_t kMaxRegexAstNodes = 2048u;

enum class RxKind : uint8_t {
	Empty,
	CharSet,
	AnchorStart,
	AnchorEnd,
	Concat,
	Alt,
	Repeat,
};

struct RxNode {
	RxKind kind = RxKind::Empty;
	grammar_utf8::CpSet cs;
	std::vector<uint32_t> kids;
	uint32_t child = 0u;
	uint32_t rmin = 0u;
	uint32_t rmax = 0u;
};

class RegexParser
{
public:
	RegexParser(std::string_view pat, uint32_t max_repeat) : pat_(pat), max_repeat_(max_repeat)
	{
	}

	int parse(uint32_t &root);

	const std::vector<RxNode> &nodes() const
	{
		return nodes_;
	}
	const std::string &error() const
	{
		return err_;
	}

private:
	std::string_view pat_;
	size_t pos_ = 0u;
	uint32_t max_repeat_ = 256u;
	std::vector<RxNode> nodes_;
	bool ast_overflow_ = false;
	std::string err_;

	int fail(int rc, const std::string &msg);
	uint32_t add(RxNode n);
	int parse_hex_digits(size_t count, uint32_t &out);
	int parse_escape(bool in_class, bool &is_set, grammar_utf8::CpSet &set_out,
	                 uint32_t &cp_out);
	int parse_char_class(uint32_t &out);
	int try_parse_brace_quant(uint32_t &rmin, uint32_t &rmax);
	int parse_alt(uint32_t &out, uint32_t depth);
	int parse_seq(uint32_t &out, uint32_t depth);
};

enum class DfaBinOp : uint8_t {
	And = 0,
	Diff = 1,
	Or = 2,
};

int prune_dead_dfa_states(std::vector<grammar_utf8::CpSet> alphabet,
                          const std::vector<std::vector<int>> &raw_trans,
                          const std::vector<uint8_t> &raw_accept, RegexDfa &out,
                          const char *unsat_msg, std::string *err);
void decode_utf8_codepoints(std::string_view s, std::vector<uint32_t> &cps);
int compile_regex_to_dfa(std::string_view pattern, const RegexCompileOptions &opts, RegexDfa &out,
                         std::string *err);
int intersect_dfa_length(const RegexDfa &src, int64_t min_len, int64_t max_len, uint32_t max_states,
                         RegexDfa &out, std::string *err);
bool dfa_accepts(const RegexDfa &dfa, std::string_view s);
RegexDfa dfa_any_string();
int dfa_for_length(int64_t min_len, int64_t max_len, uint32_t max_states, RegexDfa &out,
                   std::string *err);
int dfa_from_literals(const std::vector<std::string> &lits, uint32_t max_states, RegexDfa &out,
                      std::string *err);
int dfa_binary_op(const RegexDfa &a, const RegexDfa &b, DfaBinOp op, uint32_t max_states,
                  RegexDfa &dst, bool *is_empty, const char *unsat_msg, std::string *err);
int dfa_is_empty_intersection(const RegexDfa &a, const RegexDfa &b, uint32_t max_states,
                              bool &empty_out, std::string *err);
int dfa_forbid_substring(const RegexDfa &src, std::string_view sub, uint32_t max_states,
                         RegexDfa &dst, std::string *err);
int emit_regex_dfa(GrammarBuilder &b, const RegexDfa &dfa, bool json_string, uint32_t &out_rule,
                   std::string *err);

} /* namespace grammar_internal */
} /* namespace cinder */

#endif /* CINDER_TEXT_GRAMMAR_INTERNAL_REGEX_H */
