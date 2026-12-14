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

/* Parse the next `;`-delimited header parameter from `s` starting at `pos`.
 * Returns 1 if a key=value parameter was parsed, 0 if end-of-string (or bare flag
 * skipped to EOL), or -1 on malformed quoted parameter syntax. */
int parse_next_header_param(std::string_view s, size_t &pos, std::string &out_key,
                            std::string &out_val)
{
	while (pos < s.size()) {
		while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == ';'))
			++pos;
		if (pos >= s.size())
			return 0;

		const size_t seg_semi = s.find(';', pos);
		const size_t seg_end = (seg_semi == std::string_view::npos) ? s.size() : seg_semi;
		const size_t eq = s.find('=', pos);
		if (eq == std::string_view::npos || eq >= seg_end) {
			/* Bare flag parameter without `=`; advance past this `;` segment. */
			pos = (seg_semi == std::string_view::npos) ? s.size() : (seg_semi + 1u);
			continue;
		}

		out_key = lower_sv(trim_sv(s.substr(pos, eq - pos)));
		pos = eq + 1u;
		while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t'))
			++pos;

		out_val.clear();
		if (pos < s.size() && s[pos] == '"') {
			++pos;
			bool closed = false;
			while (pos < s.size()) {
				if (s[pos] == '\\' && pos + 1u < s.size()) {
					out_val.push_back(s[pos + 1u]);
					pos += 2u;
				} else if (s[pos] == '"') {
					++pos;
					closed = true;
					break;
				} else {
					out_val.push_back(s[pos++]);
				}
			}
			if (!closed)
				return -1;
			while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t'))
				++pos;
			if (pos < s.size() && s[pos] != ';')
				return -1;
			if (pos < s.size() && s[pos] == ';')
				++pos;
		} else {
			const size_t next_semi = s.find(';', pos);
			const std::string_view raw_v =
				trim_sv(next_semi == std::string_view::npos
			                        ? s.substr(pos)
			                        : s.substr(pos, next_semi - pos));
			out_val.assign(raw_v.data(), raw_v.size());
			pos = (next_semi == std::string_view::npos) ? s.size() : (next_semi + 1u);
		}
		return 1;
	}
	return 0;
}

bool parse_content_disposition(std::string_view val, std::string &out_name,
                               std::string &out_filename)
{
	out_name.clear();
	out_filename.clear();

	const size_t semi = val.find(';');
	const std::string disp =
		lower_sv(trim_sv(semi == std::string_view::npos ? val : val.substr(0u, semi)));
	if (disp != "form-data")
		return false;
	if (semi == std::string_view::npos)
		return false;

	size_t pos = semi + 1u;
	std::string key;
	std::string parsed_val;
	for (;;) {
		const int prc = parse_next_header_param(val, pos, key, parsed_val);
		if (prc < 0)
			return false;
		if (prc == 0)
			break;
		if (key == "name")
			out_name = std::move(parsed_val);
		else if (key == "filename")
			out_filename = strip_filename_dirs(parsed_val);
	}
	return !out_name.empty();
}

enum class BoundaryKind {
	None,
	Part,
	Close,
};

BoundaryKind match_boundary_suffix(std::string_view body, size_t after_dash_boundary,
                                   size_t &out_next_pos)
{
	size_t p = after_dash_boundary;
	if (p + 2u <= body.size() && body[p] == '-' && body[p + 1u] == '-') {
		p += 2u;
		while (p < body.size() && (body[p] == ' ' || body[p] == '\t'))
			++p;
		if (p == body.size()) {
			out_next_pos = p;
			return BoundaryKind::Close;
		}
		if (p + 2u <= body.size() && body[p] == '\r' && body[p + 1u] == '\n') {
			out_next_pos = p + 2u;
			return BoundaryKind::Close;
		}
		return BoundaryKind::None;
	}
	while (p < body.size() && (body[p] == ' ' || body[p] == '\t'))
		++p;
	if (p + 2u <= body.size() && body[p] == '\r' && body[p + 1u] == '\n') {
		out_next_pos = p + 2u;
		return BoundaryKind::Part;
	}
	return BoundaryKind::None;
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
	std::string key;
	std::string val;
	for (;;) {
		const int prc = parse_next_header_param(content_type, pos, key, val);
		if (prc < 0)
			return fail(err, "malformed quoted parameter in Content-Type");
		if (prc == 0)
			break;
		if (key == "boundary") {
			if (!is_valid_boundary(val))
				return fail(err, "invalid multipart boundary parameter");
			out_boundary = std::move(val);
		}
	}
	if (out_boundary.empty())
		return fail(err, "multipart/form-data Content-Type missing boundary parameter");
	return 0;
}

int parse_multipart_form_data(std::string_view body, std::string_view boundary,
                              std::vector<MultipartPart> &out_parts, std::string *err)
{
	out_parts.clear();
	if (!is_valid_boundary(boundary))
		return fail(err, "invalid multipart boundary");

	const std::string dash_boundary = "--" + std::string(boundary);
	const std::string crlf_boundary = "\r\n" + dash_boundary;

	/* Locate opening delimiter (at offset 0 or preceded by CRLF), skipping false prefix matches. */
	BoundaryKind kind = BoundaryKind::None;
	size_t pos = 0u;
	if (body.size() >= dash_boundary.size() &&
	    body.substr(0u, dash_boundary.size()) == dash_boundary) {
		kind = match_boundary_suffix(body, dash_boundary.size(), pos);
	}
	if (kind == BoundaryKind::None) {
		size_t search = 0u;
		while (search < body.size()) {
			const size_t found = body.find(crlf_boundary, search);
			if (found == std::string_view::npos)
				break;
			const size_t after = found + crlf_boundary.size();
			kind = match_boundary_suffix(body, after, pos);
			if (kind != BoundaryKind::None)
				break;
			search = after;
		}
	}
	if (kind == BoundaryKind::None)
		return fail(err, "malformed multipart/form-data body: missing opening boundary");

	while (kind == BoundaryKind::Part) {
		if (out_parts.size() >= kMaxMultipartParts)
			return fail(err, "too many parts in multipart/form-data body (max 64)");

		/* Reject empty header blocks immediately instead of scanning into the next part. */
		if (pos + 2u <= body.size() && body[pos] == '\r' && body[pos + 1u] == '\n')
			return fail(err, "multipart/form-data part missing headers");

		const size_t hdr_end = body.find("\r\n\r\n", pos);
		if (hdr_end == std::string_view::npos)
			return fail(err, "malformed multipart/form-data part headers");
		if (hdr_end - pos > kMaxMultipartHeaderBytes)
			return fail(err, "multipart/form-data part headers exceed 16 KiB limit");

		/* Reject if headers cross a valid boundary before the blank-line terminator. */
		{
			size_t bsearch = pos;
			while (bsearch < hdr_end) {
				const size_t bfound = body.find(crlf_boundary, bsearch);
				if (bfound == std::string_view::npos || bfound >= hdr_end)
					break;
				size_t dummy = 0u;
				if (match_boundary_suffix(body, bfound + crlf_boundary.size(),
				                          dummy) != BoundaryKind::None)
					return fail(err,
					            "malformed multipart/form-data part headers");
				bsearch = bfound + crlf_boundary.size();
			}
		}

		const std::string_view hdr_block = body.substr(pos, hdr_end - pos);
		const size_t data_start = hdr_end + 4u;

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
			if (colon == std::string_view::npos ||
			    trim_sv(line.substr(0u, colon)).empty())
				return fail(err,
				            "malformed header line in multipart/form-data part");
			const std::string hk = lower_sv(trim_sv(line.substr(0u, colon)));
			const std::string_view hv = trim_sv(line.substr(colon + 1u));
			if (hk == "content-disposition") {
				if (!parse_content_disposition(hv, part.name, part.filename))
					return fail(err, "invalid Content-Disposition header in "
					                 "multipart part");
				has_cd = true;
			} else if (hk == "content-type") {
				part.content_type.assign(hv.data(), hv.size());
			}
			if (line_end == std::string_view::npos)
				break;
			hpos = line_end + 2u;
		}
		if (!has_cd)
			return fail(err,
			            "multipart/form-data part missing Content-Disposition header");

		/* Find next valid CRLF-prefixed boundary, advancing past false prefix matches. */
		BoundaryKind next_kind = BoundaryKind::None;
		size_t next_pos = 0u;
		size_t delim_offset = std::string_view::npos;
		size_t search = data_start;
		while (search <= body.size()) {
			const size_t found = body.find(crlf_boundary, search);
			if (found == std::string_view::npos)
				break;
			const size_t after = found + crlf_boundary.size();
			next_kind = match_boundary_suffix(body, after, next_pos);
			if (next_kind != BoundaryKind::None) {
				delim_offset = found;
				break;
			}
			search = after;
		}
		if (next_kind == BoundaryKind::None)
			return fail(err,
			            "malformed multipart/form-data body: missing closing boundary");

		part.data = body.substr(data_start, delim_offset - data_start);
		out_parts.push_back(std::move(part));
		kind = next_kind;
		pos = next_pos;
	}

	if (kind != BoundaryKind::Close)
		return fail(err, "malformed multipart/form-data body: missing closing boundary");
	return 0;
}

} /* namespace cinder */
