/*
 * Cinder: engine/http_multipart.cpp
 *
 * Binary-safe, zero-copy RFC 7578 `multipart/form-data` parser.
 */
#include "http_multipart.h"

#include <cctype>
#include <cerrno>

namespace cinder
{
namespace
{

constexpr size_t kMaxMultipartParts = 64u;
constexpr size_t kMaxMultipartHeaderBytes = 16u * 1024u;
constexpr size_t kMaxBoundaryLen = 70u;

int fail(std::string *err, const char *msg, int code = -EINVAL)
{
	if (err)
		*err = msg;
	return code;
}

std::string_view trim_sv(std::string_view s)
{
	while (!s.empty() && (s.front() == ' ' || s.front() == '\t'))
		s.remove_prefix(1u);
	while (!s.empty() && (s.back() == ' ' || s.back() == '\t'))
		s.remove_suffix(1u);
	return s;
}

std::string lower_sv(std::string_view s)
{
	std::string out(s.size(), '\0');
	for (size_t i = 0u; i < s.size(); ++i)
		out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
	return out;
}

bool is_valid_boundary(std::string_view b)
{
	if (b.empty() || b.size() > kMaxBoundaryLen)
		return false;
	if (b.back() == ' ')
		return false;
	for (char ch : b) {
		const unsigned char c = static_cast<unsigned char>(ch);
		if (c < 0x20u || c >= 0x7Fu || c == '"' || c == '\\')
			return false;
	}
	return true;
}

std::string strip_filename_dirs(std::string_view raw)
{
	const size_t slash = raw.find_last_of("/\\");
	if (slash != std::string_view::npos)
		raw.remove_prefix(slash + 1u);
	std::string out;
	out.reserve(raw.size());
	for (char ch : raw) {
		const unsigned char c = static_cast<unsigned char>(ch);
		if (c >= 0x20u && c != 0x7Fu)
			out.push_back(ch);
	}
	return out;
}

bool parse_content_disposition(std::string_view val, std::string &out_name,
                               std::string &out_filename)
{
	out_name.clear();
	out_filename.clear();

	size_t pos = 0u;
	size_t semi = val.find(';');
	const std::string disp =
		lower_sv(trim_sv(semi == std::string_view::npos ? val : val.substr(0u, semi)));
	if (disp != "form-data")
		return false;
	if (semi == std::string_view::npos)
		return false;
	pos = semi + 1u;

	while (pos < val.size()) {
		while (pos < val.size() && (val[pos] == ' ' || val[pos] == '\t' || val[pos] == ';'))
			++pos;
		if (pos >= val.size())
			break;
		const size_t eq = val.find('=', pos);
		if (eq == std::string_view::npos)
			break;
		const std::string key = lower_sv(trim_sv(val.substr(pos, eq - pos)));
		pos = eq + 1u;
		while (pos < val.size() && (val[pos] == ' ' || val[pos] == '\t'))
			++pos;
		std::string parsed_val;
		if (pos < val.size() && val[pos] == '"') {
			++pos;
			while (pos < val.size()) {
				if (val[pos] == '\\' && pos + 1u < val.size()) {
					parsed_val.push_back(val[pos + 1u]);
					pos += 2u;
				} else if (val[pos] == '"') {
					++pos;
					break;
				} else {
					parsed_val.push_back(val[pos++]);
				}
			}
			const size_t next_semi = val.find(';', pos);
			pos = (next_semi == std::string_view::npos) ? val.size() : (next_semi + 1u);
		} else {
			const size_t next_semi = val.find(';', pos);
			const std::string_view raw_v =
				trim_sv(next_semi == std::string_view::npos
			                        ? val.substr(pos)
			                        : val.substr(pos, next_semi - pos));
			parsed_val.assign(raw_v.data(), raw_v.size());
			pos = (next_semi == std::string_view::npos) ? val.size() : (next_semi + 1u);
		}

		if (key == "name")
			out_name = std::move(parsed_val);
		else if (key == "filename")
			out_filename = strip_filename_dirs(parsed_val);
	}
	return !out_name.empty();
}

} /* namespace */

int parse_multipart_content_type(std::string_view content_type, std::string &out_boundary,
                                 std::string *err)
{
	out_boundary.clear();
	const size_t semi = content_type.find(';');
	const std::string media = lower_sv(trim_sv(
		semi == std::string_view::npos ? content_type : content_type.substr(0u, semi)));
	if (media != "multipart/form-data")
		return fail(err, "Content-Type must be multipart/form-data");
	if (semi == std::string_view::npos)
		return fail(err, "multipart/form-data Content-Type missing boundary parameter");

	size_t pos = semi + 1u;
	while (pos < content_type.size()) {
		while (pos < content_type.size() &&
		       (content_type[pos] == ' ' || content_type[pos] == '\t' ||
		        content_type[pos] == ';'))
			++pos;
		if (pos >= content_type.size())
			break;
		const size_t eq = content_type.find('=', pos);
		if (eq == std::string_view::npos)
			break;
		const std::string key = lower_sv(trim_sv(content_type.substr(pos, eq - pos)));
		pos = eq + 1u;
		while (pos < content_type.size() &&
		       (content_type[pos] == ' ' || content_type[pos] == '\t'))
			++pos;
		std::string val;
		if (pos < content_type.size() && content_type[pos] == '"') {
			++pos;
			bool closed = false;
			while (pos < content_type.size()) {
				if (content_type[pos] == '"') {
					++pos;
					closed = true;
					break;
				}
				val.push_back(content_type[pos++]);
			}
			if (!closed)
				return fail(err, "unterminated quoted boundary in Content-Type");
			const size_t ns = content_type.find(';', pos);
			pos = (ns == std::string_view::npos) ? content_type.size() : (ns + 1u);
		} else {
			const size_t ns = content_type.find(';', pos);
			const std::string_view rv = trim_sv(
				ns == std::string_view::npos ? content_type.substr(pos)
				                             : content_type.substr(pos, ns - pos));
			val.assign(rv.data(), rv.size());
			pos = (ns == std::string_view::npos) ? content_type.size() : (ns + 1u);
		}
		if (key == "boundary") {
			if (!is_valid_boundary(val))
				return fail(err, "invalid multipart boundary parameter");
			out_boundary = std::move(val);
			return 0;
		}
	}
	return fail(err, "multipart/form-data Content-Type missing boundary parameter");
}

int parse_multipart_form_data(std::string_view body, std::string_view boundary,
                              std::vector<MultipartPart> &out_parts, std::string *err)
{
	out_parts.clear();
	if (!is_valid_boundary(boundary))
		return fail(err, "invalid multipart boundary");

	const std::string dash_boundary = "--" + std::string(boundary);
	const std::string crlf_boundary = "\r\n" + dash_boundary;

	/* Locate opening delimiter (allow optional preamble before first --boundary). */
	size_t pos = 0u;
	if (body.size() >= dash_boundary.size() &&
	    body.substr(0u, dash_boundary.size()) == dash_boundary) {
		pos = dash_boundary.size();
	} else {
		const size_t found = body.find(crlf_boundary);
		if (found == std::string_view::npos)
			return fail(err,
			            "malformed multipart/form-data body: missing opening boundary");
		pos = found + crlf_boundary.size();
	}

	bool saw_closing = false;
	for (;;) {
		if (pos + 2u <= body.size() && body[pos] == '-' && body[pos + 1u] == '-') {
			saw_closing = true;
			break;
		}
		/* Consume optional transport padding (SP/HTAB) + CRLF after boundary. */
		while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t'))
			++pos;
		if (pos + 2u > body.size() || body[pos] != '\r' || body[pos + 1u] != '\n')
			return fail(err, "malformed multipart/form-data boundary line ending");
		pos += 2u;

		if (out_parts.size() >= kMaxMultipartParts)
			return fail(err, "too many parts in multipart/form-data body (max 64)");

		const size_t hdr_end = body.find("\r\n\r\n", pos);
		if (hdr_end == std::string_view::npos)
			return fail(err, "malformed multipart/form-data part headers");
		if (hdr_end - pos > kMaxMultipartHeaderBytes)
			return fail(err, "multipart/form-data part headers exceed 16 KiB limit");

		const std::string_view hdr_block = body.substr(pos, hdr_end - pos);
		const size_t data_start = hdr_end + 4u;

		/* Find next boundary preceded by CRLF. */
		const size_t next_delim = body.find(crlf_boundary, data_start);
		if (next_delim == std::string_view::npos)
			return fail(err,
			            "malformed multipart/form-data body: missing closing boundary");

		MultipartPart part;
		bool has_cd = false;
		size_t hpos = 0u;
		while (hpos <= hdr_block.size()) {
			const size_t line_end = hdr_block.find("\r\n", hpos);
			const std::string_view line =
				(line_end == std::string_view::npos)
			                ? hdr_block.substr(hpos)
			                : hdr_block.substr(hpos, line_end - hpos);
			const size_t colon = line.find(':');
			if (colon != std::string_view::npos) {
				const std::string hk = lower_sv(trim_sv(line.substr(0u, colon)));
				const std::string_view hv = trim_sv(line.substr(colon + 1u));
				if (hk == "content-disposition") {
					if (!parse_content_disposition(hv, part.name,
					                               part.filename))
						return fail(err, "invalid Content-Disposition "
						                 "header in multipart part");
					has_cd = true;
				} else if (hk == "content-type") {
					part.content_type.assign(hv.data(), hv.size());
				}
			}
			if (line_end == std::string_view::npos)
				break;
			hpos = line_end + 2u;
		}
		if (!has_cd)
			return fail(err,
			            "multipart/form-data part missing Content-Disposition header");

		part.data = body.substr(data_start, next_delim - data_start);
		out_parts.push_back(std::move(part));
		pos = next_delim + crlf_boundary.size();
	}

	if (!saw_closing)
		return fail(err, "malformed multipart/form-data body: missing closing boundary");
	return 0;
}

} /* namespace cinder */
