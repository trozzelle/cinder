/*
 * Cinder: engine/http_multipart.h
 *
 * Binary-safe, zero-copy RFC 7578 `multipart/form-data` parser shared by
 * CinderServer (/v1/audio/transcriptions, /v1/audio/translations) and
 * CinderRouterServer (read-only `model` field extraction).
 */
#ifndef CINDER_ENGINE_HTTP_MULTIPART_H
#define CINDER_ENGINE_HTTP_MULTIPART_H

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace cinder
{

struct MultipartPart {
	std::string name;
	std::string filename;
	std::string content_type;
	std::string_view data; /* zero-copy slice into the caller's request body */
};

/*
 * Parse a `Content-Type` header value such as:
 *   `multipart/form-data; boundary=----WebKitFormBoundary1234`
 *   `multipart/form-data; charset=utf-8; boundary="abc-123"`
 * Returns 0 on success or -EINVAL on malformed / non-multipart Content-Type.
 */
int parse_multipart_content_type(std::string_view content_type, std::string &out_boundary,
                                 std::string *err = nullptr);

/*
 * Parse a binary-safe `multipart/form-data` body using `boundary`.
 * Enforces max 64 parts, max 16 KiB per-part header block, and requires the
 * closing `--boundary--` delimiter. Slices in `out_parts[i].data` borrow `body`.
 */
int parse_multipart_form_data(std::string_view body, std::string_view boundary,
                              std::vector<MultipartPart> &out_parts, std::string *err = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_HTTP_MULTIPART_H */
