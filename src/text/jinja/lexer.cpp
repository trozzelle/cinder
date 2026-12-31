/*
 * Cinder: text/jinja/lexer.cpp
 */
#include "text/jinja/internal/jinja_ast.h"

#include <cctype>
#include <cerrno>
#include <cstdlib>

namespace cinder::jinja_internal
{

namespace
{

/* Find closing delimiter while respecting quoted strings inside {{ }} / {% %}. */
size_t find_tag_end(std::string_view src, size_t start, std::string_view close_tok)
{
	char quote = '\0';
	for (size_t i = start; i + close_tok.size() <= src.size(); i++) {
		const char c = src[i];
		if (quote != '\0') {
			if (c == '\\' && i + 1u < src.size()) {
				i++;
				continue;
			}
			if (c == quote)
				quote = '\0';
			continue;
		}
		if (c == '\'' || c == '"') {
			quote = c;
			continue;
		}
		if (src.substr(i, close_tok.size()) == close_tok)
			return i;
	}
	return std::string_view::npos;
}

void rstrip_all_ws(std::string &s)
{
	while (!s.empty() && is_ws_char(s.back()))
		s.pop_back();
}

void lstrip_line_spaces_at_end(std::string &s)
{
	size_t i = s.size();
	while (i > 0u && (s[i - 1u] == ' ' || s[i - 1u] == '\t'))
		i--;
	if (i == 0u || s[i - 1u] == '\n')
		s.erase(i);
}

} /* namespace */

int lex_template(std::string_view src, std::vector<TplChunk> &chunks, std::string *err)
{
	chunks.clear();
	size_t pos = 0u;
	bool strip_next = false;
	bool trim_nl = false;

	auto push_text = [&](std::string text) {
		if (strip_next) {
			size_t a = 0u;
			while (a < text.size() && is_ws_char(text[a]))
				a++;
			text.erase(0u, a);
			strip_next = false;
			trim_nl = false;
		} else if (trim_nl) {
			if (!text.empty() && text[0] == '\r' && text.size() >= 2u &&
			    text[1] == '\n')
				text.erase(0u, 2u);
			else if (!text.empty() && text[0] == '\n')
				text.erase(0u, 1u);
			trim_nl = false;
		}
		if (text.empty())
			return;
		if (!chunks.empty() && chunks.back().kind == TplChunk::Kind::Text)
			chunks.back().body += text;
		else
			chunks.push_back(TplChunk{TplChunk::Kind::Text, std::move(text)});
	};

	while (pos < src.size()) {
		const size_t open = src.find('{', pos);
		if (open == std::string_view::npos || open + 1u >= src.size()) {
			push_text(std::string(src.substr(pos)));
			break;
		}
		const char next_c = src[open + 1u];
		if (next_c != '{' && next_c != '%' && next_c != '#') {
			push_text(std::string(src.substr(pos, open - pos + 1u)));
			pos = open + 1u;
			continue;
		}

		/* Flush preceding text before handling delimiter trim. */
		push_text(std::string(src.substr(pos, open - pos)));

		const char close_ch = (next_c == '{') ? '}' : next_c;
		std::string close_tok;
		close_tok.push_back(close_ch);
		close_tok.push_back('}');

		size_t body_start = open + 2u;
		bool lstrip_exp = false;
		if (body_start < src.size() && (src[body_start] == '-' || src[body_start] == '+')) {
			lstrip_exp = (src[body_start] == '-');
			body_start++;
		}

		size_t close_pos = std::string_view::npos;
		if (next_c == '#') {
			close_pos = src.find("#}", body_start);
		} else {
			close_pos = find_tag_end(src, body_start, close_tok);
		}
		if (close_pos == std::string_view::npos) {
			set_err(err,
			        "unterminated Jinja2 tag starting at byte " + std::to_string(open));
			return -EINVAL;
		}

		size_t body_end = close_pos;
		bool rstrip_exp = false;
		bool plus_right = false;
		if (body_end > body_start &&
		    (src[body_end - 1u] == '-' || src[body_end - 1u] == '+')) {
			rstrip_exp = (src[body_end - 1u] == '-');
			plus_right = (src[body_end - 1u] == '+');
			body_end--;
		}

		if (lstrip_exp) {
			if (!chunks.empty() && chunks.back().kind == TplChunk::Kind::Text) {
				rstrip_all_ws(chunks.back().body);
				if (chunks.back().body.empty())
					chunks.pop_back();
			}
		} else if (next_c == '%' || next_c == '#') {
			/* HF default lstrip_blocks=True on {% ... %} and {# ... #} (unless '+' used),
			 * strictly when the tag is preceded only by spaces/tabs since line start in src. */
			bool line_leading_only = true;
			size_t scan = open;
			while (scan > 0u && (src[scan - 1u] == ' ' || src[scan - 1u] == '\t'))
				scan--;
			if (scan > 0u && src[scan - 1u] != '\n')
				line_leading_only = false;
			if (line_leading_only &&
			    !(open + 2u < src.size() && src[open + 2u] == '+') && !chunks.empty() &&
			    chunks.back().kind == TplChunk::Kind::Text) {
				lstrip_line_spaces_at_end(chunks.back().body);
				if (chunks.back().body.empty())
					chunks.pop_back();
			}
		}

		std::string_view inner = src.substr(body_start, body_end - body_start);
		auto trim_sv = [](std::string_view v) {
			size_t a = 0u, b = v.size();
			while (a < b && is_ws_char(v[a]))
				a++;
			while (b > a && is_ws_char(v[b - 1u]))
				b--;
			return v.substr(a, b - a);
		};

		pos = close_pos + 2u;

		if (next_c == '%' && trim_sv(inner) == "raw") {
			/* Consume until matching {% endraw %}. */
			strip_next = rstrip_exp;
			trim_nl = (!rstrip_exp && !plus_right);
			std::string raw_buf;
			bool found_end = false;
			while (pos < src.size()) {
				const size_t p2 = src.find("{%", pos);
				if (p2 == std::string_view::npos)
					break;
				size_t bs = p2 + 2u;
				bool le = false;
				if (bs < src.size() && (src[bs] == '-' || src[bs] == '+')) {
					le = (src[bs] == '-');
					bs++;
				}
				const size_t ce = src.find("%}", bs);
				if (ce == std::string_view::npos)
					break;
				size_t be = ce;
				bool re = false;
				if (be > bs && (src[be - 1u] == '-' || src[be - 1u] == '+')) {
					re = (src[be - 1u] == '-');
					be--;
				}
				if (trim_sv(src.substr(bs, be - bs)) == "endraw") {
					raw_buf.append(src.substr(pos, p2 - pos));
					if (le)
						rstrip_all_ws(raw_buf);
					push_text(std::move(raw_buf));
					strip_next = re;
					trim_nl = !re;
					pos = ce + 2u;
					found_end = true;
					break;
				}
				raw_buf.append(src.substr(pos, ce + 2u - pos));
				pos = ce + 2u;
			}
			if (!found_end) {
				set_err(err, "unterminated {% raw %} block");
				return -EINVAL;
			}
			continue;
		}

		if (next_c == '{') {
			chunks.push_back(TplChunk{TplChunk::Kind::Expr, std::string(inner)});
			strip_next = rstrip_exp;
			trim_nl = false;
		} else if (next_c == '%') {
			chunks.push_back(TplChunk{TplChunk::Kind::Stmt, std::string(inner)});
			strip_next = rstrip_exp;
			trim_nl = (!rstrip_exp && !plus_right);
		} else {
			/* Comment {# ... #}: discard, apply right trim. */
			strip_next = rstrip_exp;
			trim_nl = (!rstrip_exp && !plus_right);
		}
	}
	return 0;
}

namespace
{

void append_utf8_cp(std::string &out, uint32_t cp)
{
	if (cp <= 0x7Fu) {
		out.push_back(static_cast<char>(cp));
	} else if (cp <= 0x7FFu) {
		out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
		out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
	} else if (cp <= 0xFFFFu) {
		out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
		out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
		out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
	} else if (cp <= 0x10FFFFu) {
		out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
		out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
		out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
		out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
	}
}

int parse_hex_digits(std::string_view s, size_t pos, size_t n, uint32_t &out)
{
	if (pos + n > s.size())
		return -EINVAL;
	uint32_t v = 0u;
	for (size_t i = 0u; i < n; i++) {
		const char c = s[pos + i];
		uint32_t d = 0u;
		if (c >= '0' && c <= '9')
			d = static_cast<uint32_t>(c - '0');
		else if (c >= 'a' && c <= 'f')
			d = 10u + static_cast<uint32_t>(c - 'a');
		else if (c >= 'A' && c <= 'F')
			d = 10u + static_cast<uint32_t>(c - 'A');
		else
			return -EINVAL;
		v = (v << 4) | d;
	}
	out = v;
	return 0;
}

} /* namespace */

int lex_expr(std::string_view s, std::vector<Tok> &out, std::string *err)
{
	out.clear();
	size_t i = 0u;
	while (i < s.size()) {
		if (is_ws_char(s[i])) {
			i++;
			continue;
		}
		const char c = s[i];
		if (c == '\'' || c == '"') {
			const char q = c;
			i++;
			std::string val;
			bool closed = false;
			while (i < s.size()) {
				if (s[i] == q) {
					i++;
					closed = true;
					break;
				}
				if (s[i] == '\\') {
					i++;
					if (i >= s.size())
						break;
					const char e = s[i++];
					switch (e) {
					case 'n':
						val.push_back('\n');
						break;
					case 'r':
						val.push_back('\r');
						break;
					case 't':
						val.push_back('\t');
						break;
					case 'b':
						val.push_back('\b');
						break;
					case 'f':
						val.push_back('\f');
						break;
					case '\\':
						val.push_back('\\');
						break;
					case '\'':
						val.push_back('\'');
						break;
					case '"':
						val.push_back('"');
						break;
					case '0':
						val.push_back('\0');
						break;
					case 'x': {
						uint32_t cp = 0u;
						if (parse_hex_digits(s, i, 2u, cp) != 0) {
							set_err(err, "invalid \\x escape in Jinja "
							             "string");
							return -EINVAL;
						}
						val.push_back(static_cast<char>(cp));
						i += 2u;
						break;
					}
					case 'u': {
						uint32_t cp = 0u;
						if (parse_hex_digits(s, i, 4u, cp) != 0) {
							set_err(err, "invalid \\u escape in Jinja "
							             "string");
							return -EINVAL;
						}
						i += 4u;
						if (cp >= 0xD800u && cp <= 0xDBFFu &&
						    i + 6u <= s.size() && s[i] == '\\' &&
						    s[i + 1u] == 'u') {
							uint32_t lo = 0u;
							if (parse_hex_digits(s, i + 2u, 4u, lo) ==
							            0 &&
							    lo >= 0xDC00u && lo <= 0xDFFFu) {
								cp = 0x10000u +
								     (((cp - 0xD800u) << 10) |
								      (lo - 0xDC00u));
								i += 6u;
							}
						}
						append_utf8_cp(val, cp);
						break;
					}
					case 'U': {
						uint32_t cp = 0u;
						if (parse_hex_digits(s, i, 8u, cp) != 0) {
							set_err(err, "invalid \\U escape in Jinja "
							             "string");
							return -EINVAL;
						}
						i += 8u;
						append_utf8_cp(val, cp);
						break;
					}
					default:
						val.push_back('\\');
						val.push_back(e);
						break;
					}
				} else {
					val.push_back(s[i++]);
				}
			}
			if (!closed) {
				set_err(err, "unterminated string literal in Jinja expression");
				return -EINVAL;
			}
			/* Adjacent string literals concatenate in Jinja2/Python. */
			if (!out.empty() && out.back().kind == Tok::Kind::String)
				out.back().text += val;
			else
				out.push_back(Tok{Tok::Kind::String, std::move(val), 0, 0.0});
			continue;
		}
		if (std::isdigit(static_cast<unsigned char>(c))) {
			const size_t start = i;
			bool is_float = false;
			while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i])))
				i++;
			if (i + 1u < s.size() && s[i] == '.' &&
			    std::isdigit(static_cast<unsigned char>(s[i + 1u]))) {
				is_float = true;
				i++;
				while (i < s.size() &&
				       std::isdigit(static_cast<unsigned char>(s[i])))
					i++;
			}
			if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
				is_float = true;
				i++;
				if (i < s.size() && (s[i] == '+' || s[i] == '-'))
					i++;
				while (i < s.size() &&
				       std::isdigit(static_cast<unsigned char>(s[i])))
					i++;
			}
			std::string num(s.substr(start, i - start));
			if (is_float) {
				out.push_back(Tok{Tok::Kind::Float, num, 0,
				                  std::strtod(num.c_str(), nullptr)});
			} else {
				errno = 0;
				char *ep = nullptr;
				long long v = std::strtoll(num.c_str(), &ep, 10);
				if (errno == ERANGE)
					out.push_back(Tok{Tok::Kind::Float, num, 0,
					                  std::strtod(num.c_str(), nullptr)});
				else
					out.push_back(Tok{Tok::Kind::Int, num,
					                  static_cast<int64_t>(v), 0.0});
			}
			continue;
		}
		if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
			const size_t start = i;
			while (i < s.size() &&
			       (std::isalnum(static_cast<unsigned char>(s[i])) || s[i] == '_'))
				i++;
			out.push_back(Tok{Tok::Kind::Ident, std::string(s.substr(start, i - start)),
			                  0, 0.0});
			continue;
		}
		auto two = [&](char b) { return i + 1u < s.size() && s[i + 1u] == b; };
		switch (c) {
		case '(':
			out.push_back(Tok{Tok::Kind::LParen, "(", 0, 0.0});
			i++;
			break;
		case ')':
			out.push_back(Tok{Tok::Kind::RParen, ")", 0, 0.0});
			i++;
			break;
		case '[':
			out.push_back(Tok{Tok::Kind::LBracket, "[", 0, 0.0});
			i++;
			break;
		case ']':
			out.push_back(Tok{Tok::Kind::RBracket, "]", 0, 0.0});
			i++;
			break;
		case '{':
			out.push_back(Tok{Tok::Kind::LBrace, "{", 0, 0.0});
			i++;
			break;
		case '}':
			out.push_back(Tok{Tok::Kind::RBrace, "}", 0, 0.0});
			i++;
			break;
		case '.':
			out.push_back(Tok{Tok::Kind::Dot, ".", 0, 0.0});
			i++;
			break;
		case ',':
			out.push_back(Tok{Tok::Kind::Comma, ",", 0, 0.0});
			i++;
			break;
		case ':':
			out.push_back(Tok{Tok::Kind::Colon, ":", 0, 0.0});
			i++;
			break;
		case '|':
			out.push_back(Tok{Tok::Kind::Pipe, "|", 0, 0.0});
			i++;
			break;
		case '~':
			out.push_back(Tok{Tok::Kind::Tilde, "~", 0, 0.0});
			i++;
			break;
		case '+':
			out.push_back(Tok{Tok::Kind::Plus, "+", 0, 0.0});
			i++;
			break;
		case '-':
			out.push_back(Tok{Tok::Kind::Minus, "-", 0, 0.0});
			i++;
			break;
		case '%':
			out.push_back(Tok{Tok::Kind::Percent, "%", 0, 0.0});
			i++;
			break;
		case '*':
			if (two('*')) {
				out.push_back(Tok{Tok::Kind::StarStar, "**", 0, 0.0});
				i += 2u;
			} else {
				out.push_back(Tok{Tok::Kind::Star, "*", 0, 0.0});
				i++;
			}
			break;
		case '/':
			if (two('/')) {
				out.push_back(Tok{Tok::Kind::SlashSlash, "//", 0, 0.0});
				i += 2u;
			} else {
				out.push_back(Tok{Tok::Kind::Slash, "/", 0, 0.0});
				i++;
			}
			break;
		case '=':
			if (two('=')) {
				out.push_back(Tok{Tok::Kind::Eq, "==", 0, 0.0});
				i += 2u;
			} else {
				out.push_back(Tok{Tok::Kind::Assign, "=", 0, 0.0});
				i++;
			}
			break;
		case '!':
			if (two('=')) {
				out.push_back(Tok{Tok::Kind::Ne, "!=", 0, 0.0});
				i += 2u;
			} else {
				set_err(err,
				        "unexpected '!' in Jinja expression (use 'not' or '!=')");
				return -EINVAL;
			}
			break;
		case '<':
			if (two('=')) {
				out.push_back(Tok{Tok::Kind::Le, "<=", 0, 0.0});
				i += 2u;
			} else {
				out.push_back(Tok{Tok::Kind::Lt, "<", 0, 0.0});
				i++;
			}
			break;
		case '>':
			if (two('=')) {
				out.push_back(Tok{Tok::Kind::Ge, ">=", 0, 0.0});
				i += 2u;
			} else {
				out.push_back(Tok{Tok::Kind::Gt, ">", 0, 0.0});
				i++;
			}
			break;
		default:
			set_err(err, std::string("unexpected character '") + c +
			                     "' in Jinja expression");
			return -EINVAL;
		}
	}
	out.push_back(Tok{Tok::Kind::Eof, "", 0, 0.0});
	return 0;
}

} /* namespace cinder::jinja_internal */
