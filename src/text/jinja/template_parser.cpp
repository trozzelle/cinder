/*
 * Cinder: text/jinja/template_parser.cpp
 */
#include "text/jinja/internal/jinja_ast.h"

#include <cerrno>

namespace cinder::jinja_internal
{

int TemplateParser::parse_block(std::vector<StmtPtr> &out,
                                const std::vector<std::string_view> &stop_kws,
                                std::string &matched_kw, std::vector<Tok> &matched_toks,
                                uint32_t depth)
{
	if (depth > max_depth_) {
		set_err(err_, "Jinja2 block nesting exceeds max_ast_depth");
		return -EINVAL;
	}
	while (pos_ < chunks_.size()) {
		const TplChunk &ch = chunks_[pos_++];
		if (ch.kind == TplChunk::Kind::Text) {
			auto st = std::make_shared<Stmt>();
			st->kind = Stmt::Kind::Text;
			st->text = ch.body;
			out.push_back(std::move(st));
			continue;
		}
		if (ch.kind == TplChunk::Kind::Expr) {
			std::vector<Tok> toks;
			if (lex_expr(ch.body, toks, err_) != 0)
				return -EINVAL;
			ExprParser ep(toks, max_depth_, depth, err_);
			ExprPtr e = ep.parse_expr();
			if (!e || !ep.at_eof()) {
				if (e)
					set_err(err_, "unexpected trailing token '" +
					                      ep.peek().text + "' in {{ }}");
				return -EINVAL;
			}
			auto st = std::make_shared<Stmt>();
			st->kind = Stmt::Kind::Output;
			st->expr = std::move(e);
			out.push_back(std::move(st));
			continue;
		}
		/* Statement chunk {% ... %} */
		std::vector<Tok> toks;
		if (lex_expr(ch.body, toks, err_) != 0)
			return -EINVAL;
		if (toks.empty() || toks[0].kind != Tok::Kind::Ident) {
			set_err(err_, "expected statement keyword in {% ... %}");
			return -EINVAL;
		}
		const std::string &kw = toks[0].text;
		for (std::string_view stop : stop_kws) {
			if (kw == stop) {
				matched_kw = kw;
				matched_toks = std::move(toks);
				return 0;
			}
		}
		if (kw == "if") {
			int rc = parse_if(toks, out, depth + 1u);
			if (rc != 0)
				return rc;
		} else if (kw == "for") {
			int rc = parse_for(toks, out, depth + 1u);
			if (rc != 0)
				return rc;
		} else if (kw == "set") {
			int rc = parse_set(toks, out, depth + 1u);
			if (rc != 0)
				return rc;
		} else if (kw == "macro") {
			int rc = parse_macro(toks, out, depth + 1u);
			if (rc != 0)
				return rc;
		} else if (kw == "call") {
			int rc = parse_call(toks, out, depth + 1u);
			if (rc != 0)
				return rc;
		} else if (kw == "break") {
			auto st = std::make_shared<Stmt>();
			st->kind = Stmt::Kind::Break;
			out.push_back(std::move(st));
		} else if (kw == "continue") {
			auto st = std::make_shared<Stmt>();
			st->kind = Stmt::Kind::Continue;
			out.push_back(std::move(st));
		} else if (kw == "do") {
			/* jinja2.ext.do: evaluate expression for side effects (e.g., list.append). */
			ExprParser ep(toks, max_depth_, depth, err_);
			ep.advance();
			ExprPtr e = ep.parse_expr();
			if (!e || !ep.at_eof()) {
				set_err(err_, "invalid {% do %} expression");
				return -EINVAL;
			}
			auto st = std::make_shared<Stmt>();
			st->kind = Stmt::Kind::Set;
			st->targets.push_back("_");
			st->expr = std::move(e);
			out.push_back(std::move(st));
		} else if (kw == "filter") {
			set_err(err_, "unsupported Jinja2 statement '{% filter %}'");
			return -EINVAL;
		} else {
			set_err(err_, "unexpected Jinja2 statement '{% " + kw + " %}'");
			return -EINVAL;
		}
	}
	if (!stop_kws.empty()) {
		set_err(err_, "unterminated Jinja2 block (expected '" +
		                      std::string(stop_kws.back()) + "')");
		return -EINVAL;
	}
	return 0;
}

int TemplateParser::parse_if(const std::vector<Tok> &first_toks, std::vector<StmtPtr> &out,
                             uint32_t depth)
{
	auto st = std::make_shared<Stmt>();
	st->kind = Stmt::Kind::If;

	auto parse_cond = [&](const std::vector<Tok> &t) -> ExprPtr {
		ExprParser ep(t, max_depth_, depth, err_);
		ep.advance(); /* if / elif */
		ExprPtr c = ep.parse_expr();
		if (!c || !ep.at_eof()) {
			if (c)
				set_err(err_, "trailing tokens in if/elif condition");
			return nullptr;
		}
		return c;
	};

	ExprPtr cond = parse_cond(first_toks);
	if (!cond)
		return -EINVAL;

	std::vector<Tok> cur_toks;
	std::string kw;
	bool in_else = false;

	for (;;) {
		IfBranch br;
		br.cond = in_else ? nullptr : cond;
		const std::vector<std::string_view> stops =
			in_else ? std::vector<std::string_view>{"endif"}
				: std::vector<std::string_view>{"elif", "else", "endif"};
		int rc = parse_block(br.body, stops, kw, cur_toks, depth);
		if (rc != 0)
			return rc;
		st->branches.push_back(std::move(br));
		if (kw == "endif")
			break;
		if (kw == "elif") {
			cond = parse_cond(cur_toks);
			if (!cond)
				return -EINVAL;
		} else if (kw == "else") {
			in_else = true;
		}
	}
	out.push_back(std::move(st));
	return 0;
}

int TemplateParser::parse_for(const std::vector<Tok> &toks, std::vector<StmtPtr> &out,
                              uint32_t depth)
{
	auto st = std::make_shared<Stmt>();
	st->kind = Stmt::Kind::For;

	ExprParser ep(toks, max_depth_, depth, err_);
	ep.advance(); /* 'for' */
	for (;;) {
		if (ep.peek().kind != Tok::Kind::Ident) {
			set_err(err_, "expected loop target identifier in {% for %}");
			return -EINVAL;
		}
		st->targets.push_back(ep.advance().text);
		if (!ep.match(Tok::Kind::Comma))
			break;
	}
	if (!ep.match_kw("in")) {
		set_err(err_, "expected 'in' in {% for %}");
		return -EINVAL;
	}
	st->expr = ep.parse_expr(false);
	if (!st->expr)
		return -EINVAL;
	if (ep.match_kw("if")) {
		st->filter = ep.parse_expr();
		if (!st->filter)
			return -EINVAL;
	}
	if (!ep.at_eof()) {
		set_err(err_, "unexpected trailing token in {% for %}");
		return -EINVAL;
	}

	std::string kw;
	std::vector<Tok> stop_toks;
	int rc = parse_block(st->body, {"else", "endfor"}, kw, stop_toks, depth);
	if (rc != 0)
		return rc;
	if (kw == "else") {
		rc = parse_block(st->else_body, {"endfor"}, kw, stop_toks, depth);
		if (rc != 0)
			return rc;
	}
	out.push_back(std::move(st));
	return 0;
}

int TemplateParser::parse_set(const std::vector<Tok> &toks, std::vector<StmtPtr> &out,
                              uint32_t depth)
{
	ExprParser ep(toks, max_depth_, depth, err_);
	ep.advance(); /* 'set' */
	if (ep.peek().kind != Tok::Kind::Ident) {
		set_err(err_, "expected identifier after 'set'");
		return -EINVAL;
	}
	std::string first = ep.advance().text;

	/* {% set ns.attr = expr %} */
	if (ep.match(Tok::Kind::Dot)) {
		if (ep.peek().kind != Tok::Kind::Ident) {
			set_err(err_, "expected attribute name in {% set ns.attr = ... %}");
			return -EINVAL;
		}
		std::string attr = ep.advance().text;
		if (!ep.match(Tok::Kind::Assign)) {
			set_err(err_, "expected '=' in {% set ns.attr = ... %}");
			return -EINVAL;
		}
		ExprPtr val = ep.parse_expr();
		if (!val || !ep.at_eof()) {
			set_err(err_, "invalid value expression in {% set ns.attr = ... %}");
			return -EINVAL;
		}
		auto st = std::make_shared<Stmt>();
		st->kind = Stmt::Kind::SetAttr;
		st->targets.push_back(std::move(first));
		st->attr = std::move(attr);
		st->expr = std::move(val);
		out.push_back(std::move(st));
		return 0;
	}

	/* Block set: {% set name %}...{% endset %} */
	if (ep.at_eof()) {
		auto st = std::make_shared<Stmt>();
		st->kind = Stmt::Kind::SetBlock;
		st->targets.push_back(std::move(first));
		std::string kw;
		std::vector<Tok> stop_toks;
		int rc = parse_block(st->body, {"endset"}, kw, stop_toks, depth);
		if (rc != 0)
			return rc;
		out.push_back(std::move(st));
		return 0;
	}

	auto st = std::make_shared<Stmt>();
	st->kind = Stmt::Kind::Set;
	st->targets.push_back(std::move(first));
	while (ep.match(Tok::Kind::Comma)) {
		if (ep.peek().kind != Tok::Kind::Ident) {
			set_err(err_, "expected identifier in tuple {% set %}");
			return -EINVAL;
		}
		st->targets.push_back(ep.advance().text);
	}
	if (!ep.match(Tok::Kind::Assign)) {
		set_err(err_, "expected '=' in {% set %}");
		return -EINVAL;
	}
	st->expr = ep.parse_expr();
	if (!st->expr || !ep.at_eof()) {
		if (st->expr)
			set_err(err_, "unexpected trailing tokens in {% set %}");
		return -EINVAL;
	}
	out.push_back(std::move(st));
	return 0;
}

int TemplateParser::parse_macro(const std::vector<Tok> &toks, std::vector<StmtPtr> &out,
                                uint32_t depth)
{
	ExprParser ep(toks, max_depth_, depth, err_);
	ep.advance(); /* 'macro' */
	if (ep.peek().kind != Tok::Kind::Ident) {
		set_err(err_, "expected macro name");
		return -EINVAL;
	}
	auto st = std::make_shared<Stmt>();
	st->kind = Stmt::Kind::Macro;
	st->text = ep.advance().text;
	if (!ep.match(Tok::Kind::LParen)) {
		set_err(err_, "expected '(' after macro name");
		return -EINVAL;
	}
	if (!ep.match(Tok::Kind::RParen)) {
		for (;;) {
			if (ep.peek().kind != Tok::Kind::Ident) {
				set_err(err_, "expected parameter name in macro");
				return -EINVAL;
			}
			MacroParam mp;
			mp.name = ep.advance().text;
			if (ep.match(Tok::Kind::Assign)) {
				mp.default_val = ep.parse_expr();
				if (!mp.default_val)
					return -EINVAL;
			}
			st->params.push_back(std::move(mp));
			if (ep.match(Tok::Kind::Comma)) {
				if (ep.match(Tok::Kind::RParen))
					break;
				continue;
			}
			if (!ep.match(Tok::Kind::RParen)) {
				set_err(err_, "expected ')' after macro parameters");
				return -EINVAL;
			}
			break;
		}
	}
	if (!ep.at_eof()) {
		set_err(err_, "unexpected trailing tokens in {% macro %}");
		return -EINVAL;
	}
	std::string kw;
	std::vector<Tok> stop_toks;
	int rc = parse_block(st->body, {"endmacro"}, kw, stop_toks, depth);
	if (rc != 0)
		return rc;
	out.push_back(std::move(st));
	return 0;
}

int TemplateParser::parse_call(const std::vector<Tok> &toks, std::vector<StmtPtr> &out,
                               uint32_t depth)
{
	ExprParser ep(toks, max_depth_, depth, err_);
	ep.advance(); /* 'call' */
	auto st = std::make_shared<Stmt>();
	st->kind = Stmt::Kind::CallBlock;
	/* Optional caller arguments: {% call(a, b) target(...) %} */
	if (ep.match(Tok::Kind::LParen)) {
		if (!ep.match(Tok::Kind::RParen)) {
			for (;;) {
				if (ep.peek().kind != Tok::Kind::Ident) {
					set_err(err_, "expected param name in {% call(...) %}");
					return -EINVAL;
				}
				MacroParam mp;
				mp.name = ep.advance().text;
				st->params.push_back(std::move(mp));
				if (ep.match(Tok::Kind::Comma))
					continue;
				if (!ep.match(Tok::Kind::RParen)) {
					set_err(err_, "expected ')' in {% call(...) %}");
					return -EINVAL;
				}
				break;
			}
		}
	}
	st->expr = ep.parse_expr();
	if (!st->expr || !ep.at_eof()) {
		set_err(err_, "invalid target expression in {% call %}");
		return -EINVAL;
	}
	std::string kw;
	std::vector<Tok> stop_toks;
	int rc = parse_block(st->body, {"endcall"}, kw, stop_toks, depth);
	if (rc != 0)
		return rc;
	out.push_back(std::move(st));
	return 0;
}

} /* namespace cinder::jinja_internal */
