/*
 * Cinder: text/jinja/expr_parser.cpp
 */
#include "text/jinja/internal/jinja_ast.h"

#include <cerrno>

namespace cinder::jinja_internal
{

ExprPtr ExprParser::parse_expr(bool allow_ternary)
{
	if (depth_ >= max_depth_) {
		set_err(err_, "Jinja2 expression nesting exceeds max_ast_depth");
		return nullptr;
	}
	depth_++;
	ExprPtr e = parse_or();
	if (e && allow_ternary && match_kw("if")) {
		ExprPtr cond = parse_or();
		if (!cond) {
			depth_--;
			return nullptr;
		}
		ExprPtr fbranch;
		if (match_kw("else")) {
			fbranch = parse_expr(true);
			if (!fbranch) {
				depth_--;
				return nullptr;
			}
		} else {
			fbranch = std::make_shared<Expr>();
			fbranch->kind = Expr::Kind::String;
		}
		auto t = std::make_shared<Expr>();
		t->kind = Expr::Kind::Ternary;
		t->lhs = cond;
		t->rhs = e;
		t->third = fbranch;
		e = std::move(t);
	}
	depth_--;
	return e;
}

bool ExprParser::parse_call_args(CallArgs &out)
{
	if (!match(Tok::Kind::LParen)) {
		set_err(err_, "expected '('");
		return false;
	}
	if (match(Tok::Kind::RParen))
		return true;
	for (;;) {
		if (peek().kind == Tok::Kind::Ident && peek(1u).kind == Tok::Kind::Assign) {
			std::string k = advance().text;
			advance(); /* '=' */
			ExprPtr v = parse_expr();
			if (!v)
				return false;
			out.kw.push_back(KwArg{std::move(k), std::move(v)});
		} else {
			ExprPtr v = parse_expr();
			if (!v)
				return false;
			out.pos.push_back(std::move(v));
		}
		if (match(Tok::Kind::Comma)) {
			if (peek().kind == Tok::Kind::RParen) {
				advance();
				return true;
			}
			continue;
		}
		if (!match(Tok::Kind::RParen)) {
			set_err(err_, "expected ',' or ')' in call arguments");
			return false;
		}
		return true;
	}
}

ExprPtr ExprParser::parse_or()
{
	ExprPtr e = parse_and();
	while (e && match_kw("or")) {
		ExprPtr r = parse_and();
		if (!r)
			return nullptr;
		auto b = std::make_shared<Expr>();
		b->kind = Expr::Kind::Binary;
		b->sval = "or";
		b->lhs = std::move(e);
		b->rhs = std::move(r);
		e = std::move(b);
	}
	return e;
}

ExprPtr ExprParser::parse_and()
{
	ExprPtr e = parse_not();
	while (e && match_kw("and")) {
		ExprPtr r = parse_not();
		if (!r)
			return nullptr;
		auto b = std::make_shared<Expr>();
		b->kind = Expr::Kind::Binary;
		b->sval = "and";
		b->lhs = std::move(e);
		b->rhs = std::move(r);
		e = std::move(b);
	}
	return e;
}

ExprPtr ExprParser::parse_not()
{
	if (match_kw("not")) {
		ExprPtr inner = parse_not();
		if (!inner)
			return nullptr;
		auto u = std::make_shared<Expr>();
		u->kind = Expr::Kind::Unary;
		u->sval = "not";
		u->lhs = std::move(inner);
		return u;
	}
	return parse_compare();
}

ExprPtr ExprParser::parse_compare()
{
	ExprPtr e = parse_concat();
	if (!e)
		return nullptr;
	for (;;) {
		if (match_kw("is")) {
			bool neg = match_kw("not");
			if (peek().kind != Tok::Kind::Ident) {
				set_err(err_, "expected test name after 'is'");
				return nullptr;
			}
			std::string tname = advance().text;
			auto t = std::make_shared<Expr>();
			t->kind = Expr::Kind::Test;
			t->lhs = std::move(e);
			t->sval = std::move(tname);
			t->negated = neg;
			if (peek().kind == Tok::Kind::LParen) {
				if (!parse_call_args(t->args))
					return nullptr;
			} else if (peek().kind == Tok::Kind::String ||
			           peek().kind == Tok::Kind::Int ||
			           peek().kind == Tok::Kind::Float ||
			           (peek().kind == Tok::Kind::Ident && !is_kw("and") &&
			            !is_kw("or") && !is_kw("if") && !is_kw("else") &&
			            !is_kw("not") && !is_kw("in") && !is_kw("is"))) {
				/* Support single-arg unparenthesized tests like `x is equalto "foo"` or `x is divisibleby 2`. */
				ExprPtr arg = parse_concat();
				if (!arg)
					return nullptr;
				t->args.pos.push_back(std::move(arg));
			}
			e = std::move(t);
			continue;
		}
		std::string op;
		bool neg = false;
		if (match(Tok::Kind::Eq))
			op = "==";
		else if (match(Tok::Kind::Ne))
			op = "!=";
		else if (match(Tok::Kind::Lt))
			op = "<";
		else if (match(Tok::Kind::Le))
			op = "<=";
		else if (match(Tok::Kind::Gt))
			op = ">";
		else if (match(Tok::Kind::Ge))
			op = ">=";
		else if (match_kw("in"))
			op = "in";
		else if (is_kw("not") && is_kw("in", 1u)) {
			advance();
			advance();
			op = "in";
			neg = true;
		} else {
			break;
		}
		ExprPtr r = parse_concat();
		if (!r)
			return nullptr;
		auto b = std::make_shared<Expr>();
		b->kind = Expr::Kind::Binary;
		b->sval = std::move(op);
		b->negated = neg;
		b->lhs = std::move(e);
		b->rhs = std::move(r);
		e = std::move(b);
	}
	return e;
}

ExprPtr ExprParser::parse_concat()
{
	ExprPtr e = parse_add();
	while (e && match(Tok::Kind::Tilde)) {
		ExprPtr r = parse_add();
		if (!r)
			return nullptr;
		auto b = std::make_shared<Expr>();
		b->kind = Expr::Kind::Binary;
		b->sval = "~";
		b->lhs = std::move(e);
		b->rhs = std::move(r);
		e = std::move(b);
	}
	return e;
}

ExprPtr ExprParser::parse_add()
{
	ExprPtr e = parse_mul();
	while (e && (peek().kind == Tok::Kind::Plus || peek().kind == Tok::Kind::Minus)) {
		std::string op = advance().text;
		ExprPtr r = parse_mul();
		if (!r)
			return nullptr;
		auto b = std::make_shared<Expr>();
		b->kind = Expr::Kind::Binary;
		b->sval = std::move(op);
		b->lhs = std::move(e);
		b->rhs = std::move(r);
		e = std::move(b);
	}
	return e;
}

ExprPtr ExprParser::parse_mul()
{
	ExprPtr e = parse_unary();
	while (e && (peek().kind == Tok::Kind::Star || peek().kind == Tok::Kind::Slash ||
	             peek().kind == Tok::Kind::SlashSlash || peek().kind == Tok::Kind::Percent)) {
		std::string op = advance().text;
		ExprPtr r = parse_unary();
		if (!r)
			return nullptr;
		auto b = std::make_shared<Expr>();
		b->kind = Expr::Kind::Binary;
		b->sval = std::move(op);
		b->lhs = std::move(e);
		b->rhs = std::move(r);
		e = std::move(b);
	}
	return e;
}

ExprPtr ExprParser::parse_unary()
{
	if (peek().kind == Tok::Kind::Plus || peek().kind == Tok::Kind::Minus) {
		std::string op = advance().text;
		ExprPtr inner = parse_unary();
		if (!inner)
			return nullptr;
		auto u = std::make_shared<Expr>();
		u->kind = Expr::Kind::Unary;
		u->sval = std::move(op);
		u->lhs = std::move(inner);
		return u;
	}
	return parse_power();
}

ExprPtr ExprParser::parse_power()
{
	ExprPtr e = parse_postfix();
	if (e && match(Tok::Kind::StarStar)) {
		ExprPtr r = parse_unary();
		if (!r)
			return nullptr;
		auto b = std::make_shared<Expr>();
		b->kind = Expr::Kind::Binary;
		b->sval = "**";
		b->lhs = std::move(e);
		b->rhs = std::move(r);
		e = std::move(b);
	}
	return e;
}

ExprPtr ExprParser::parse_postfix()
{
	ExprPtr e = parse_primary();
	if (!e)
		return nullptr;
	for (;;) {
		if (match(Tok::Kind::Dot)) {
			if (peek().kind != Tok::Kind::Ident && peek().kind != Tok::Kind::Int) {
				set_err(err_, "expected attribute name after '.'");
				return nullptr;
			}
			std::string attr = advance().text;
			auto a = std::make_shared<Expr>();
			a->kind = Expr::Kind::Attr;
			a->lhs = std::move(e);
			a->sval = std::move(attr);
			e = std::move(a);
		} else if (match(Tok::Kind::LBracket)) {
			/* Subscript or Slice [a:b:c] */
			ExprPtr start;
			bool is_slice = false;
			if (peek().kind == Tok::Kind::Colon) {
				is_slice = true;
			} else {
				start = parse_expr();
				if (!start)
					return nullptr;
				if (peek().kind == Tok::Kind::Colon)
					is_slice = true;
			}
			if (!is_slice) {
				if (!match(Tok::Kind::RBracket)) {
					set_err(err_, "expected ']' after subscript");
					return nullptr;
				}
				auto sub = std::make_shared<Expr>();
				sub->kind = Expr::Kind::Subscript;
				sub->lhs = std::move(e);
				sub->rhs = std::move(start);
				e = std::move(sub);
			} else {
				advance(); /* first ':' */
				auto sl = std::make_shared<Expr>();
				sl->kind = Expr::Kind::Slice;
				sl->items.push_back(std::move(e));
				if (start) {
					sl->lhs = std::move(start);
					sl->has_slice_start = true;
				}
				if (peek().kind != Tok::Kind::Colon &&
				    peek().kind != Tok::Kind::RBracket) {
					sl->rhs = parse_expr();
					if (!sl->rhs)
						return nullptr;
					sl->has_slice_stop = true;
				}
				if (match(Tok::Kind::Colon)) {
					if (peek().kind != Tok::Kind::RBracket) {
						sl->third = parse_expr();
						if (!sl->third)
							return nullptr;
						sl->has_slice_step = true;
					}
				}
				if (!match(Tok::Kind::RBracket)) {
					set_err(err_, "expected ']' after slice");
					return nullptr;
				}
				e = std::move(sl);
			}
		} else if (peek().kind == Tok::Kind::LParen) {
			auto c = std::make_shared<Expr>();
			c->kind = Expr::Kind::Call;
			c->lhs = std::move(e);
			if (!parse_call_args(c->args))
				return nullptr;
			e = std::move(c);
		} else if (match(Tok::Kind::Pipe)) {
			if (peek().kind != Tok::Kind::Ident) {
				set_err(err_, "expected filter name after '|'");
				return nullptr;
			}
			auto f = std::make_shared<Expr>();
			f->kind = Expr::Kind::Filter;
			f->lhs = std::move(e);
			f->sval = advance().text;
			if (peek().kind == Tok::Kind::LParen) {
				if (!parse_call_args(f->args))
					return nullptr;
			}
			e = std::move(f);
		} else {
			break;
		}
	}
	return e;
}

ExprPtr ExprParser::parse_primary()
{
	const Tok &t = peek();
	if (t.kind == Tok::Kind::Int) {
		auto e = std::make_shared<Expr>();
		e->kind = Expr::Kind::Int;
		e->ival = advance().ival;
		return e;
	}
	if (t.kind == Tok::Kind::Float) {
		auto e = std::make_shared<Expr>();
		e->kind = Expr::Kind::Float;
		e->fval = advance().fval;
		return e;
	}
	if (t.kind == Tok::Kind::String) {
		auto e = std::make_shared<Expr>();
		e->kind = Expr::Kind::String;
		e->sval = advance().text;
		return e;
	}
	if (t.kind == Tok::Kind::Ident) {
		std::string id = advance().text;
		auto e = std::make_shared<Expr>();
		if (id == "true" || id == "True") {
			e->kind = Expr::Kind::Bool;
			e->bval = true;
		} else if (id == "false" || id == "False") {
			e->kind = Expr::Kind::Bool;
			e->bval = false;
		} else if (id == "none" || id == "None") {
			e->kind = Expr::Kind::None;
		} else {
			e->kind = Expr::Kind::Var;
			e->sval = std::move(id);
		}
		return e;
	}
	if (match(Tok::Kind::LParen)) {
		if (match(Tok::Kind::RParen)) {
			auto e = std::make_shared<Expr>();
			e->kind = Expr::Kind::Tuple;
			return e;
		}
		ExprPtr first = parse_expr();
		if (!first)
			return nullptr;
		if (match(Tok::Kind::Comma)) {
			auto tup = std::make_shared<Expr>();
			tup->kind = Expr::Kind::Tuple;
			tup->items.push_back(std::move(first));
			if (!match(Tok::Kind::RParen)) {
				for (;;) {
					ExprPtr elem = parse_expr();
					if (!elem)
						return nullptr;
					tup->items.push_back(std::move(elem));
					if (match(Tok::Kind::Comma)) {
						if (match(Tok::Kind::RParen))
							break;
						continue;
					}
					if (!match(Tok::Kind::RParen)) {
						set_err(err_, "expected ')' in tuple literal");
						return nullptr;
					}
					break;
				}
			}
			return tup;
		}
		if (!match(Tok::Kind::RParen)) {
			set_err(err_, "expected ')'");
			return nullptr;
		}
		return first;
	}
	if (match(Tok::Kind::LBracket)) {
		auto lst = std::make_shared<Expr>();
		lst->kind = Expr::Kind::List;
		if (match(Tok::Kind::RBracket))
			return lst;
		ExprPtr first = parse_expr();
		if (!first)
			return nullptr;
		if (match_kw("for")) {
			/* List comprehension: [expr for x(, y) in seq (if cond)] */
			auto comp = std::make_shared<Expr>();
			comp->kind = Expr::Kind::ListComp;
			comp->lhs = std::move(first);
			for (;;) {
				if (peek().kind != Tok::Kind::Ident) {
					set_err(err_,
					        "expected loop variable in list comprehension");
					return nullptr;
				}
				comp->comp_vars.push_back(advance().text);
				if (!match(Tok::Kind::Comma))
					break;
			}
			if (!match_kw("in")) {
				set_err(err_, "expected 'in' in list comprehension");
				return nullptr;
			}
			comp->rhs = parse_expr(false);
			if (!comp->rhs)
				return nullptr;
			if (match_kw("if")) {
				comp->third = parse_expr();
				if (!comp->third)
					return nullptr;
			}
			if (!match(Tok::Kind::RBracket)) {
				set_err(err_, "expected ']' closing list comprehension");
				return nullptr;
			}
			return comp;
		}
		lst->items.push_back(std::move(first));
		while (match(Tok::Kind::Comma)) {
			if (peek().kind == Tok::Kind::RBracket)
				break;
			ExprPtr elem = parse_expr();
			if (!elem)
				return nullptr;
			lst->items.push_back(std::move(elem));
		}
		if (!match(Tok::Kind::RBracket)) {
			set_err(err_, "expected ']' in list literal");
			return nullptr;
		}
		return lst;
	}
	if (match(Tok::Kind::LBrace)) {
		auto d = std::make_shared<Expr>();
		d->kind = Expr::Kind::Dict;
		if (match(Tok::Kind::RBrace))
			return d;
		for (;;) {
			ExprPtr k = parse_expr();
			if (!k)
				return nullptr;
			if (!match(Tok::Kind::Colon)) {
				set_err(err_, "expected ':' in dict literal");
				return nullptr;
			}
			ExprPtr v = parse_expr();
			if (!v)
				return nullptr;
			d->pairs.emplace_back(std::move(k), std::move(v));
			if (match(Tok::Kind::Comma)) {
				if (peek().kind == Tok::Kind::RBrace) {
					advance();
					return d;
				}
				continue;
			}
			if (!match(Tok::Kind::RBrace)) {
				set_err(err_, "expected '}' in dict literal");
				return nullptr;
			}
			return d;
		}
	}
	set_err(err_, "unexpected token '" + t.text + "' in Jinja expression");
	return nullptr;
}

} /* namespace cinder::jinja_internal */
