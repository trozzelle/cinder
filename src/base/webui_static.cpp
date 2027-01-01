/*
 * Cinder: base/webui_static.cpp
 *
 * Zero-GPU static asset server for the embedded Web UI (share/cinder/ui/).
 */
#include "base/webui_static.h"

#include "base/artifact_paths.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace cinder::webui
{
namespace
{

std::string ascii_lower(std::string_view s)
{
	std::string out(s);
	for (char &ch : out)
		ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
	return out;
}

std::string_view trim_ascii(std::string_view s)
{
	while (!s.empty() && (s.front() == ' ' || s.front() == '\t'))
		s.remove_prefix(1u);
	while (!s.empty() && (s.back() == ' ' || s.back() == '\t'))
		s.remove_suffix(1u);
	return s;
}

bool env_flag_truthy(const char *name)
{
	const char *v = std::getenv(name);
	if (!v || v[0] == '\0')
		return false;
	const std::string lower = ascii_lower(trim_ascii(v));
	return lower == "1" || lower == "true" || lower == "yes";
}

std::string_view find_header_ci(const std::unordered_map<std::string, std::string> &headers,
                                std::string_view lower_name)
{
	if (auto it = headers.find(std::string(lower_name)); it != headers.end())
		return it->second;
	for (const auto &kv : headers) {
		if (kv.first.size() == lower_name.size() && ascii_lower(kv.first) == lower_name)
			return kv.second;
	}
	return {};
}

bool is_q_zero(std::string_view qval)
{
	qval = trim_ascii(qval);
	if (qval.empty())
		return false;
	bool saw_digit = false;
	for (char ch : qval) {
		if (ch == '.')
			continue;
		if (ch >= '1' && ch <= '9')
			return false;
		if (ch == '0') {
			saw_digit = true;
			continue;
		}
		return false;
	}
	return saw_digit;
}

bool accepts_gzip(const std::unordered_map<std::string, std::string> &headers)
{
	const std::string_view raw = find_header_ci(headers, "accept-encoding");
	if (raw.empty())
		return false;

	bool has_gzip = false;
	bool gzip_q_zero = false;
	bool has_star = false;
	bool star_q_zero = false;

	size_t pos = 0u;
	while (pos <= raw.size()) {
		const size_t comma = raw.find(',', pos);
		const std::string_view item = (comma == std::string_view::npos)
		                                      ? raw.substr(pos)
		                                      : raw.substr(pos, comma - pos);

		const size_t semi = item.find(';');
		const std::string coding = ascii_lower(
			trim_ascii(semi == std::string_view::npos ? item : item.substr(0u, semi)));

		bool q_zero = false;
		if (semi != std::string_view::npos) {
			size_t ppos = semi + 1u;
			while (ppos <= item.size()) {
				const size_t next_semi = item.find(';', ppos);
				const std::string_view param =
					trim_ascii(next_semi == std::string_view::npos
				                           ? item.substr(ppos)
				                           : item.substr(ppos, next_semi - ppos));
				const std::string lower_param = ascii_lower(param);
				if (lower_param.rfind("q=", 0u) == 0u) {
					q_zero =
						is_q_zero(std::string_view(lower_param).substr(2u));
					break;
				}
				if (next_semi == std::string_view::npos)
					break;
				ppos = next_semi + 1u;
			}
		}

		if (coding == "gzip" || coding == "x-gzip") {
			has_gzip = true;
			if (q_zero)
				gzip_q_zero = true;
		} else if (coding == "*") {
			has_star = true;
			if (q_zero)
				star_q_zero = true;
		}

		if (comma == std::string_view::npos)
			break;
		pos = comma + 1u;
	}

	if (has_gzip)
		return !gzip_q_zero;
	if (has_star)
		return !star_q_zero;
	return false;
}

std::string_view strip_weak_etag_prefix(std::string_view tag)
{
	/* RFC 9110 §8.8.3: weak indicator `W/` is case-sensitive. */
	if (tag.size() >= 2u && tag[0] == 'W' && tag[1] == '/')
		tag.remove_prefix(2u);
	return tag;
}

bool if_none_match_matches(const std::unordered_map<std::string, std::string> &headers,
                           std::string_view etag)
{
	const std::string_view inm = trim_ascii(find_header_ci(headers, "if-none-match"));
	if (inm.empty() || etag.empty())
		return false;
	if (inm == "*")
		return true;

	const std::string_view target = strip_weak_etag_prefix(etag);
	if (target.empty())
		return false;

	size_t pos = 0u;
	while (pos <= inm.size()) {
		const size_t comma = inm.find(',', pos);
		std::string_view tok = trim_ascii((comma == std::string_view::npos)
		                                          ? inm.substr(pos)
		                                          : inm.substr(pos, comma - pos));
		if (tok == "*" || strip_weak_etag_prefix(tok) == target)
			return true;
		if (comma == std::string_view::npos)
			break;
		pos = comma + 1u;
	}
	return false;
}

bool contains_encoded_traversal(std::string_view s)
{
	for (size_t i = 0u; i + 2u < s.size(); ++i) {
		if (s[i] != '%')
			continue;
		const char a =
			static_cast<char>(std::tolower(static_cast<unsigned char>(s[i + 1u])));
		const char b =
			static_cast<char>(std::tolower(static_cast<unsigned char>(s[i + 2u])));
		if ((a == '2' && (b == 'e' || b == 'f')) || (a == '5' && b == 'c'))
			return true;
	}
	return false;
}

bool sanitize_rel_path(std::string_view clean_path, std::string &rel_out)
{
	rel_out.clear();
	if (clean_path.empty() || clean_path.front() != '/')
		return false;
	for (unsigned char c : clean_path) {
		if (c == '\0' || c == '\\' || c < 0x20u || c == 0x7Fu)
			return false;
	}
	if (contains_encoded_traversal(clean_path))
		return false;

	if (clean_path == "/") {
		rel_out = "index.html";
		return true;
	}

	std::string_view rest = clean_path.substr(1u);
	if (rest.size() > 1u && rest.back() == '/')
		rest.remove_suffix(1u);

	std::vector<std::string_view> segs;
	size_t pos = 0u;
	while (pos <= rest.size()) {
		const size_t slash = rest.find('/', pos);
		const std::string_view seg = (slash == std::string_view::npos)
		                                     ? rest.substr(pos)
		                                     : rest.substr(pos, slash - pos);
		if (seg.empty() || seg == "." || seg == "..")
			return false;
		segs.push_back(seg);
		if (slash == std::string_view::npos)
			break;
		pos = slash + 1u;
	}
	if (segs.empty())
		return false;

	for (size_t i = 0u; i < segs.size(); ++i) {
		if (i > 0u)
			rel_out.push_back('/');
		rel_out.append(segs[i]);
	}
	return true;
}

int open_regular_confined(const std::string &root_real, const std::string &rel_path, int &fd_out,
                          struct stat &st_out)
{
	fd_out = -1;
	st_out = {};

	const std::string candidate = root_real + "/" + rel_path;
	const size_t slash = candidate.find_last_of('/');
	if (slash == std::string::npos)
		return -EINVAL;
	const std::string parent_dir = candidate.substr(0u, slash);

	char parent_real_buf[PATH_MAX];
	if (::realpath(parent_dir.c_str(), parent_real_buf) == nullptr)
		return -errno;
	const std::string_view parent_real(parent_real_buf);
	const bool confined = (parent_real == root_real) ||
	                      (parent_real.size() > root_real.size() &&
	                       parent_real.compare(0u, root_real.size(), root_real) == 0 &&
	                       parent_real[root_real.size()] == '/');
	if (!confined)
		return -EACCES;

	const int fd = ::open(candidate.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
	if (fd < 0)
		return -errno;

	struct stat st{};
	if (::fstat(fd, &st) != 0) {
		const int err = -errno;
		::close(fd);
		return err;
	}
	if (!S_ISREG(st.st_mode)) {
		const bool is_dir = S_ISDIR(st.st_mode);
		::close(fd);
		return is_dir ? -EISDIR : -EACCES;
	}
	if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) > kMaxStaticFileBytes) {
		::close(fd);
		return -EFBIG;
	}

	fd_out = fd;
	st_out = st;
	return 0;
}

bool read_all_fd(int fd, size_t expected_size, std::string &out)
{
	out.clear();
	if (expected_size > kMaxStaticFileBytes)
		return false;
	out.resize(expected_size);
	size_t off = 0u;
	while (off < expected_size) {
		const ssize_t n = ::read(fd, out.data() + off, expected_size - off);
		if (n > 0) {
			off += static_cast<size_t>(n);
			continue;
		}
		if (n < 0 && errno == EINTR)
			continue;
		return false;
	}
	return true;
}

std::string mime_type_for_path(std::string_view rel_path)
{
	const size_t slash = rel_path.find_last_of('/');
	const std::string_view base =
		(slash == std::string_view::npos) ? rel_path : rel_path.substr(slash + 1u);
	const size_t dot = base.find_last_of('.');
	if (dot == std::string_view::npos)
		return "application/octet-stream";
	const std::string ext = ascii_lower(base.substr(dot));
	if (ext == ".html")
		return "text/html; charset=utf-8";
	if (ext == ".js" || ext == ".mjs")
		return "application/javascript; charset=utf-8";
	if (ext == ".css")
		return "text/css; charset=utf-8";
	if (ext == ".svg")
		return "image/svg+xml";
	if (ext == ".json")
		return "application/json; charset=utf-8";
	if (ext == ".png")
		return "image/png";
	if (ext == ".webp")
		return "image/webp";
	if (ext == ".ico")
		return "image/x-icon";
	if (ext == ".woff2")
		return "font/woff2";
	if (ext == ".txt")
		return "text/plain; charset=utf-8";
	return "application/octet-stream";
}

std::string validate_ui_root_dir(const std::string &candidate)
{
	if (candidate.empty())
		return {};
	char real_buf[PATH_MAX];
	if (::realpath(candidate.c_str(), real_buf) == nullptr)
		return {};
	struct stat dst{};
	if (::stat(real_buf, &dst) != 0 || !S_ISDIR(dst.st_mode))
		return {};
	const std::string root_real(real_buf);
	int fd = -1;
	struct stat st{};
	if (open_regular_confined(root_real, "index.html", fd, st) != 0)
		return {};
	::close(fd);
	return root_real;
}

StaticServeResult make_json_error(int status, bool is_head, std::string_view message,
                                  std::string_view err_type)
{
	StaticServeResult r;
	r.handled = true;
	r.status = status;
	r.content_type = "application/json; charset=utf-8";
	r.cache_control = "no-store";
	r.is_head = is_head;
	const std::string payload = std::string("{\"error\":{\"message\":\"") +
	                            std::string(message) + "\",\"type\":\"" +
	                            std::string(err_type) + "\"}}\n";
	r.content_length = payload.size();
	if (!is_head)
		r.body = payload;
	return r;
}

bool has_file_extension(std::string_view rel_path)
{
	const size_t slash = rel_path.find_last_of('/');
	const std::string_view base =
		(slash == std::string_view::npos) ? rel_path : rel_path.substr(slash + 1u);
	return base.find('.') != std::string_view::npos;
}

} /* namespace */

StaticServeConfig resolve_webui_config(const std::string &cli_ui_dir,
                                       std::optional<bool> explicit_no_ui,
                                       const std::string &exe_dir)
{
	StaticServeConfig cfg;
	if (explicit_no_ui.has_value()) {
		cfg.enabled = !(*explicit_no_ui);
	} else if (!cli_ui_dir.empty()) {
		cfg.enabled = true;
	} else {
		cfg.enabled = !env_flag_truthy("CINDER_NO_UI");
	}
	if (!cfg.enabled)
		return cfg;

	if (!cli_ui_dir.empty()) {
		cfg.root_dir = validate_ui_root_dir(cli_ui_dir);
		return cfg;
	}

	if (const char *env_dir = std::getenv("CINDER_UI_DIR"); env_dir && env_dir[0] != '\0') {
		cfg.root_dir = validate_ui_root_dir(env_dir);
		return cfg;
	}

	const std::string resolved_exe_dir =
		exe_dir.empty() ? cinder::engine::executable_dir() : exe_dir;
	for (const std::string &cand : cinder::engine::webui_dir_candidates(resolved_exe_dir)) {
		std::string valid = validate_ui_root_dir(cand);
		if (!valid.empty()) {
			cfg.root_dir = std::move(valid);
			return cfg;
		}
	}
	return cfg;
}

bool is_api_path(std::string_view path)
{
	const size_t q = path.find_first_of("?#");
	if (q != std::string_view::npos)
		path = path.substr(0u, q);

	static constexpr std::string_view kApiPrefixes[] = {
		"/v1",     "/api",      "/scope",      "/slots",  "/metrics",
		"/health", "/tokenize", "/detokenize", "/rerank",
	};
	for (const std::string_view pfx : kApiPrefixes) {
		if (path == pfx)
			return true;
		if (path.size() > pfx.size() && path.compare(0u, pfx.size(), pfx) == 0 &&
		    path[pfx.size()] == '/') {
			return true;
		}
	}
	return false;
}

StaticServeResult try_serve_static(const StaticServeConfig &cfg, std::string_view method,
                                   std::string_view path,
                                   const std::unordered_map<std::string, std::string> &headers)
{
	if (!cfg.enabled)
		return {};
	if (method != "GET" && method != "HEAD")
		return {};
	const bool is_head = (method == "HEAD");

	if (path.find('\0') != std::string_view::npos)
		return make_json_error(400, is_head, "invalid static asset path",
		                       "invalid_request_error");

	std::string_view clean_path = path;
	if (const size_t q = clean_path.find_first_of("?#"); q != std::string_view::npos)
		clean_path = clean_path.substr(0u, q);

	if (is_api_path(clean_path))
		return {};

	if (cfg.root_dir.empty()) {
		return make_json_error(
			404, is_head,
			"Web UI assets are not available; run `make webui` or pass --ui-dir <path>",
			"not_found");
	}

	std::string rel_path;
	if (!sanitize_rel_path(clean_path, rel_path))
		return make_json_error(400, is_head, "invalid static asset path",
		                       "invalid_request_error");

	const bool is_assets_prefix =
		(clean_path == "/assets" || clean_path.rfind("/assets/", 0u) == 0u);
	const bool has_ext = has_file_extension(rel_path);

	std::string served_rel = rel_path;
	bool is_spa_fallback = false;
	int fd = -1;
	struct stat st{};
	int rc = open_regular_confined(cfg.root_dir, served_rel, fd, st);
	if (rc != 0) {
		if ((rc == -ENOENT || rc == -EISDIR) && !is_assets_prefix && !has_ext &&
		    served_rel != "index.html") {
			served_rel = "index.html";
			is_spa_fallback = true;
			rc = open_regular_confined(cfg.root_dir, served_rel, fd, st);
		}
		if (rc != 0) {
			const int err_status = (rc == -ELOOP || rc == -EACCES) ? 403 : 404;
			return make_json_error(err_status, is_head, "static asset not found",
			                       err_status == 403 ? "permission_error"
			                                         : "not_found");
		}
	}

	bool is_gz = false;
	const bool gz_ext = served_rel.size() >= 3u &&
	                    served_rel.compare(served_rel.size() - 3u, 3u, ".gz") == 0;
	if (!gz_ext && accepts_gzip(headers)) {
		int gz_fd = -1;
		struct stat gz_st{};
		if (open_regular_confined(cfg.root_dir, served_rel + ".gz", gz_fd, gz_st) == 0) {
			::close(fd);
			fd = gz_fd;
			st = gz_st;
			is_gz = true;
		}
	}

	uint64_t mtime_ns = 0u;
#if defined(__APPLE__)
	mtime_ns = static_cast<uint64_t>(st.st_mtimespec.tv_sec) * 1000000000ull +
	           static_cast<uint64_t>(st.st_mtimespec.tv_nsec);
#else
	mtime_ns = static_cast<uint64_t>(st.st_mtim.tv_sec) * 1000000000ull +
	           static_cast<uint64_t>(st.st_mtim.tv_nsec);
#endif

	StaticServeResult res;
	res.handled = true;
	res.status = 200;
	res.content_type = mime_type_for_path(served_rel);
	res.content_encoding = is_gz ? "gzip" : "";
	res.vary_accept_encoding = true;
	res.cache_control = (!is_spa_fallback && served_rel.rfind("assets/", 0u) == 0u)
	                            ? "public, max-age=31536000, immutable"
	                            : "no-cache";
	res.etag = "\"" + std::to_string(static_cast<uint64_t>(st.st_size)) + "-" +
	           std::to_string(mtime_ns) + (is_gz ? "-gz\"" : "-raw\"");
	if (res.content_type.rfind("text/html", 0u) == 0u)
		res.csp = std::string(kWebUiCsp);
	res.is_head = is_head;
	res.content_length = static_cast<size_t>(st.st_size);

	if (if_none_match_matches(headers, res.etag)) {
		::close(fd);
		res.status = 304;
		res.content_length = 0u;
		res.body.clear();
		return res;
	}

	if (is_head) {
		::close(fd);
		res.body.clear();
		return res;
	}

	const bool read_ok = read_all_fd(fd, res.content_length, res.body);
	::close(fd);
	if (!read_ok)
		return make_json_error(500, false, "failed to read static asset", "internal_error");
	return res;
}

bool send_static_response(int fd, const StaticServeResult &res,
                          const cinder::http::HttpReplyContext &reply_ctx)
{
	if (!res.handled)
		return false;

	std::string extra;
	if (!res.cache_control.empty())
		extra += "Cache-Control: " + res.cache_control + "\r\n";
	if (!res.etag.empty())
		extra += "ETag: " + res.etag + "\r\n";
	if (!res.content_encoding.empty())
		extra += "Content-Encoding: " + res.content_encoding + "\r\n";
	if (res.vary_accept_encoding)
		extra += "Vary: Accept-Encoding\r\n";
	if (!res.csp.empty())
		extra += "Content-Security-Policy: " + res.csp + "\r\n";
	extra += "X-Content-Type-Options: nosniff\r\n";

	if (!res.is_head && res.status != 304) {
		return cinder::http::send_http_response(fd, res.status, res.content_type, res.body,
		                                        reply_ctx, extra);
	}

	const char *status_text =
		(res.status == 304) ? "Not Modified" : cinder::http::http_status_text(res.status);
	std::string hdr = "HTTP/1.1 " + std::to_string(res.status) + " " + status_text + "\r\n";
	if (res.status != 304 && !res.content_type.empty())
		hdr += "Content-Type: " + res.content_type + "\r\n";
	if (res.status != 304)
		hdr += "Content-Length: " + std::to_string(res.content_length) + "\r\n";
	if (!reply_ctx.allow_origin.empty() &&
	    !cinder::http::has_bare_cr_or_lf(reply_ctx.allow_origin)) {
		hdr += "Access-Control-Allow-Origin: " + reply_ctx.allow_origin + "\r\n";
		if (reply_ctx.vary)
			hdr += "Vary: Origin\r\n";
	}
	if (!reply_ctx.request_id.empty() && !cinder::http::has_bare_cr_or_lf(reply_ctx.request_id))
		hdr += "X-Request-Id: " + reply_ctx.request_id + "\r\n";
	hdr += extra;
	hdr += "Connection: close\r\n\r\n";
	return cinder::http::send_all_fd(fd, hdr.data(), hdr.size());
}

} /* namespace cinder::webui */
