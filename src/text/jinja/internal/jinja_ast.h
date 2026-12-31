/*
 * Cinder: text/jinja/internal/jinja_ast.h
 *
 * Internal AST, taint-tracking string, lexer, and parser declarations for
 * the zero-dependency Jinja2 chat-template engine.
 */
#ifndef CINDER_TEXT_JINJA_INTERNAL_AST_H
#define CINDER_TEXT_JINJA_INTERNAL_AST_H

#include "text/jinja.h"
#include "text/tokenizer.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cinder::jinja_internal
{

void set_err(std::string *err, const std::string &msg);
inline bool is_ws_char(char c)
{
	return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

struct JinjaStr {
	std::vector<ChatSegment> segs;

	JinjaStr() = default;
	JinjaStr(std::string s, bool trusted);

	bool empty() const
	{
		return segs.empty();
	}
	size_t byte_size() const;
	bool any_untrusted() const;
	std::string flat() const;
	void append(std::string_view text, bool trusted);
	void append(const JinjaStr &other);
	JinjaStr slice_bytes(size_t start, size_t len) const;
	JinjaStr strip_chars(std::string_view chars, bool left, bool right) const;
	JinjaStr map_ascii_case(int mode) const; /* 0=lower, 1=upper, 2=title, 3=capitalize */
	JinjaStr replace_sub(std::string_view old_s, const JinjaStr &new_s, int64_t max_count,
	                     size_t max_bytes, bool &overflow) const;
};

std::vector<size_t> utf8_codepoint_offsets(std::string_view s);
bool safe_advance_step(int64_t &i, int64_t step, int64_t bound);

struct Expr;
struct Stmt;
using ExprPtr = std::shared_ptr<Expr>;
using StmtPtr = std::shared_ptr<Stmt>;

struct KwArg {
	std::string name;
	ExprPtr value;
};

struct CallArgs {
	std::vector<ExprPtr> pos;
	std::vector<KwArg> kw;
};

struct Expr {
	enum class Kind {
		None,
		Bool,
		Int,
		Float,
		String,
		Var,
		List,
		Tuple,
		Dict,
		Unary,
		Binary,
		Ternary,
		Attr,
		Subscript,
		Slice,
		Call,
		Filter,
		Test,
		ListComp,
	};
	Kind kind = Kind::None;

	bool bval = false;
	int64_t ival = 0;
	double fval = 0.0;
	std::string sval;     /* String, Var, Unary/Binary op, Attr/Filter/Test name */
	bool negated = false; /* is not / not in */

	ExprPtr lhs;
	ExprPtr rhs;
	ExprPtr third; /* ternary false branch, or slice step */
	bool has_slice_start = false;
	bool has_slice_stop = false;
	bool has_slice_step = false;

	std::vector<ExprPtr> items;
	std::vector<std::pair<ExprPtr, ExprPtr>> pairs; /* Dict */
	CallArgs args;                                  /* Call, Filter, Test */

	/* ListComp: [lhs for comp_vars in rhs (if third)] */
	std::vector<std::string> comp_vars;
};

struct MacroParam {
	std::string name;
	ExprPtr default_val;
};

struct IfBranch {
	ExprPtr cond; /* nullptr for else */
	std::vector<StmtPtr> body;
};

struct Stmt {
	enum class Kind {
		Text,
		Output,
		If,
		For,
		Set,
		SetAttr,
		SetBlock,
		Macro,
		CallBlock,
		Break,
		Continue,
	};
	Kind kind = Kind::Text;

	std::string text;
	ExprPtr expr;
	std::vector<IfBranch> branches;
	std::vector<std::string> targets; /* For / Set tuple targets */
	std::string attr;                 /* SetAttr: target.attr = expr */
	ExprPtr filter;                   /* For ... if filter */
	std::vector<StmtPtr> body;
	std::vector<StmtPtr> else_body;
	std::vector<MacroParam> params;
	CallArgs call_args;
};

/* ======================================================================== */
/* 3. Template Lexer & Expression Lexer                                     */
/* ======================================================================== */

struct TplChunk {
	enum class Kind { Text, Expr, Stmt };
	Kind kind = Kind::Text;
	std::string body;
};

/* Find closing delimiter while respecting quoted strings inside {{ }} / {% %}. */

int lex_template(std::string_view src, std::vector<TplChunk> &chunks, std::string *err);

struct Tok {
	enum class Kind {
		Eof,
		Ident,
		Int,
		Float,
		String,
		LParen,
		RParen,
		LBracket,
		RBracket,
		LBrace,
		RBrace,
		Dot,
		Comma,
		Colon,
		Pipe,
		Tilde,
		Plus,
		Minus,
		Star,
		StarStar,
		Slash,
		SlashSlash,
		Percent,
		Assign,
		Eq,
		Ne,
		Lt,
		Le,
		Gt,
		Ge,
	};
	Kind kind = Kind::Eof;
	std::string text;
	int64_t ival = 0;
	double fval = 0.0;
};

int lex_expr(std::string_view s, std::vector<Tok> &out, std::string *err);

class ExprParser
{
public:
	ExprParser(const std::vector<Tok> &toks, uint32_t max_depth, uint32_t base_depth,
	           std::string *err)
	    : toks_(toks), max_depth_(max_depth), depth_(base_depth), err_(err)
	{
	}

	const Tok &peek(size_t off = 0u) const
	{
		return (pos_ + off < toks_.size()) ? toks_[pos_ + off] : toks_.back();
	}
	bool at_eof() const
	{
		return peek().kind == Tok::Kind::Eof;
	}
	bool is_kw(std::string_view kw, size_t off = 0u) const
	{
		return peek(off).kind == Tok::Kind::Ident && peek(off).text == kw;
	}
	const Tok &advance()
	{
		const Tok &t = peek();
		if (pos_ + 1u < toks_.size())
			pos_++;
		return t;
	}
	bool match(Tok::Kind k)
	{
		if (peek().kind == k) {
			advance();
			return true;
		}
		return false;
	}
	bool match_kw(std::string_view kw)
	{
		if (is_kw(kw)) {
			advance();
			return true;
		}
		return false;
	}

	ExprPtr parse_expr(bool allow_ternary = true);
	bool parse_call_args(CallArgs &out);

private:
	const std::vector<Tok> &toks_;
	size_t pos_ = 0u;
	uint32_t max_depth_;
	uint32_t depth_;
	std::string *err_;

	ExprPtr parse_or();
	ExprPtr parse_and();
	ExprPtr parse_not();
	ExprPtr parse_compare();
	ExprPtr parse_concat();
	ExprPtr parse_add();
	ExprPtr parse_mul();
	ExprPtr parse_unary();
	ExprPtr parse_power();
	ExprPtr parse_postfix();
	ExprPtr parse_primary();
};

class TemplateParser
{
public:
	TemplateParser(const std::vector<TplChunk> &chunks, uint32_t max_depth, std::string *err)
	    : chunks_(chunks), max_depth_(max_depth), err_(err)
	{
	}

	int parse_block(std::vector<StmtPtr> &out, const std::vector<std::string_view> &stop_kws,
	                std::string &matched_kw, std::vector<Tok> &matched_toks, uint32_t depth);

private:
	const std::vector<TplChunk> &chunks_;
	size_t pos_ = 0u;
	uint32_t max_depth_;
	std::string *err_;

	int parse_if(const std::vector<Tok> &first_toks, std::vector<StmtPtr> &out, uint32_t depth);
	int parse_for(const std::vector<Tok> &toks, std::vector<StmtPtr> &out, uint32_t depth);
	int parse_set(const std::vector<Tok> &toks, std::vector<StmtPtr> &out, uint32_t depth);
	int parse_macro(const std::vector<Tok> &toks, std::vector<StmtPtr> &out, uint32_t depth);
	int parse_call(const std::vector<Tok> &toks, std::vector<StmtPtr> &out, uint32_t depth);
};

} /* namespace cinder::jinja_internal */

#endif /* CINDER_TEXT_JINJA_INTERNAL_AST_H */
