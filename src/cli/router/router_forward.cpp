/*
 * Cinder CLI: src/cli/router/router_forward.cpp
 *
 * Bidirectional poll()-driven HTTP/SSE/NDJSON/binary-audio forwarding to `cinder-serve` children.
 */
#include "cli/cinder_router.h"
#include "cli/router/internal/router_internal.h"
#include "base/http_transport.h"
#include "base/json.h"
#include "cli/cinder_device_pool.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <poll.h>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cinder::cli
{

using namespace router_internal;

int CinderRouterServer::forward_http_to_child(
	int client_fd, const http::HttpReplyContext &cors, const std::string &canonical_id,
	AcquireResult &acq, std::string_view req_path, std::string_view method,
	std::string_view target, const std::unordered_map<std::string, std::string> &req_headers,
	std::string_view outbound_content_type, std::string_view outbound_body,
	bool need_model_rewrite, const std::string &requested_model, bool record_responses_route,
	const std::string &prune_resp_id)
{
	const ErrorEnvelope err_env = error_envelope_for_path(req_path);
	const uint16_t child_port = acq.lease.port();
	const pid_t child_pid = acq.lease.pid();

	int upstream_fd = connect_loopback_with_timeout(child_port, 5000);
	auto fail_child_pre_headers = [&](const std::string &why, bool mark_crashed) {
		if (upstream_fd >= 0) {
			unregister_upstream_fd(upstream_fd);
			::close(upstream_fd);
			upstream_fd = -1;
		}
		if (mark_crashed) {
			pool_->mark_child_crashed(canonical_id, child_pid);
			if (!prune_resp_id.empty())
				prune_response_route(prune_resp_id, child_pid);
		}
		std::string detail = why;
		if (mark_crashed && !runtime_dir_.empty()) {
			const std::string tail =
				read_child_log_tail(runtime_dir_, canonical_id, 1024u);
			if (!tail.empty())
				detail += "\nchild stderr:\n" + tail;
		}
		send_error_envelope(client_fd, 502, err_env, "server_error", "model_server_failed",
		                    "api_error", detail, cors);
	};

	if (upstream_fd < 0) {
		const int cerr = -upstream_fd;
		const bool child_dead = (cerr == ECONNREFUSED || cerr == ECONNRESET);
		fail_child_pre_headers("failed to connect to model child for '" + canonical_id +
		                               "': " + std::strerror(cerr),
		                       child_dead);
		return 0;
	}
	register_upstream_fd(upstream_fd);

	std::ostringstream up_req;
	up_req << method << " " << target << " HTTP/1.1\r\n"
	       << "Host: 127.0.0.1:" << child_port << "\r\n";
	if (!outbound_content_type.empty() && (method == "POST" || !outbound_body.empty()))
		up_req << "Content-Type: " << outbound_content_type << "\r\n";
	if (method == "POST" || !outbound_body.empty())
		up_req << "Content-Length: " << outbound_body.size() << "\r\n";
	up_req << "Authorization: Bearer " << acq.lease.child_token() << "\r\n";
	if (!cors.request_id.empty() && !http::has_bare_cr_or_lf(cors.request_id))
		up_req << "X-Request-Id: " << cors.request_id << "\r\n";
	up_req << "Connection: close\r\n";
	for (const char *fwd_hdr : {"anthropic-version", "anthropic-beta", "accept"}) {
		if (auto it = req_headers.find(fwd_hdr); it != req_headers.end())
			up_req << fwd_hdr << ": " << it->second << "\r\n";
	}
	up_req << "\r\n";
	const std::string up_hdr_str = up_req.str();
	const bool write_ok =
		http::send_all_fd(upstream_fd, up_hdr_str.data(), up_hdr_str.size()) &&
		(outbound_body.empty() ||
	         http::send_all_fd(upstream_fd, outbound_body.data(), outbound_body.size()));
	/*
	 * If writing the body failed (e.g., child rejected early with 413/400 and closed its read half),
	 * still attempt to read an HTTP response from the child before assuming a crash.
	 */
	(void)write_ok;

	std::string up_raw;
	size_t hdr_end = std::string::npos;
	char buf[8192];
	while (hdr_end == std::string::npos) {
		pollfd pfds[2]{};
		pfds[0].fd = upstream_fd;
		pfds[0].events = POLLIN;
		pfds[1].fd = client_fd;
		pfds[1].events = POLLIN | POLLHUP | POLLERR;
		int pr = ::poll(pfds, 2, 1000);
		if (pr < 0) {
			if (errno == EINTR)
				continue;
			fail_child_pre_headers("poll error waiting for model child", false);
			return 0;
		}
		if (pr == 0)
			continue;
		if (client_disconnected(client_fd, pfds[1].revents)) {
			unregister_upstream_fd(upstream_fd);
			::close(upstream_fd);
			return 0;
		}
		if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) {
			ssize_t n = ::recv(upstream_fd, buf, sizeof(buf), 0);
			if (n < 0 && errno == EINTR)
				continue;
			if (n <= 0) {
				fail_child_pre_headers(
					"model child closed connection before response headers",
					true);
				return 0;
			}
			up_raw.append(buf, static_cast<size_t>(n));
			hdr_end = up_raw.find("\r\n\r\n");
			if (hdr_end == std::string::npos &&
			    up_raw.size() > http::kMaxHttpHeaderBytes) {
				fail_child_pre_headers("model child sent oversized headers", false);
				return 0;
			}
		}
	}

	if (hdr_end > http::kMaxHttpHeaderBytes) {
		fail_child_pre_headers("model child sent oversized headers", false);
		return 0;
	}
	const std::string initial_body = up_raw.substr(hdr_end + 4u);

	http::HttpResponseHead up_head;
	std::string head_err;
	if (http::parse_http_response_head(std::string_view(up_raw.data(), hdr_end), up_head,
	                                   &head_err) != 0) {
		fail_child_pre_headers("model child sent malformed response headers: " + head_err,
		                       false);
		return 0;
	}

	const int up_status = up_head.status_code;
	std::string content_type;
	if (auto it = up_head.headers.find("content-type"); it != up_head.headers.end())
		content_type = it->second;
	const bool up_chunked = up_head.chunked;
	const std::optional<size_t> up_content_len =
		up_head.has_content_length ? std::optional<size_t>(up_head.content_length)
					   : std::nullopt;

	std::vector<std::pair<std::string, std::string>> up_headers;
	up_headers.reserve(up_head.headers.size());
	for (const auto &[low_k, val] : up_head.headers) {
		if (low_k == "connection" || low_k == "transfer-encoding" ||
		    low_k == "keep-alive" || low_k == "access-control-allow-origin" ||
		    low_k == "vary" || low_k == "x-request-id") {
			continue;
		}
		up_headers.emplace_back(low_k, val);
	}
	std::sort(up_headers.begin(), up_headers.end(),
	          [](const auto &a, const auto &b) { return a.first < b.first; });

	const std::string ct_low = lower_ascii(content_type);
	const bool is_sse = http::is_sse_content_type(content_type);
	const bool is_ndjson = ct_low.find("application/x-ndjson") != std::string::npos;
	const bool is_json = ct_low.find("application/json") != std::string::npos;
	const bool is_audio = ct_low.rfind("audio/", 0u) == 0u;
	record_router_req_status(client_fd, up_status, canonical_id,
	                         is_sse || is_ndjson ||
	                                 (is_audio && (up_chunked || !up_content_len.has_value())));

	/* Path A: Streaming SSE / NDJSON / chunked audio relay */
	if (is_sse || is_ndjson || (is_audio && (up_chunked || !up_content_len.has_value()))) {
		if (!prune_resp_id.empty() && up_status == 404 && method != "POST")
			prune_response_route(prune_resp_id, child_pid);

		std::ostringstream resp_hdr;
		resp_hdr << "HTTP/1.1 " << up_status << " " << http::http_status_text(up_status)
			 << "\r\n";
		for (const auto &kv : up_headers) {
			if (lower_ascii(kv.first) == "content-length")
				continue;
			resp_hdr << kv.first << ": " << kv.second << "\r\n";
		}
		resp_hdr << "Transfer-Encoding: chunked\r\n";
		append_cors_headers(resp_hdr, cors);
		resp_hdr << "Connection: close\r\n\r\n";
		const std::string hdr_str = resp_hdr.str();
		if (!http::send_all_fd(client_fd, hdr_str.data(), hdr_str.size())) {
			unregister_upstream_fd(upstream_fd);
			::close(upstream_fd);
			return 0;
		}

		const bool rewrite_sse = need_model_rewrite && is_sse;
		const bool rewrite_ndjson = need_model_rewrite && is_ndjson && !is_sse;
		const bool inspect_sse_resp = record_responses_route && is_sse && up_status == 200;
		std::string pending_resp_id;
		constexpr size_t kMaxRouterSsePendingBytes = 16u * 1024u * 1024u;

		http::IncrementalChunkDecoder decoder;
		http::SseFrameParser sse_parser;
		http::NdjsonFrameParser ndjson_parser;
		auto handle_sse_event = [&](const http::SseEvent &ev,
		                            std::string *out_chunk) -> bool {
			if (inspect_sse_resp && pending_resp_id.empty()) {
				std::string resp_id;
				if (try_extract_sse_response_id_payload(ev.data, resp_id))
					pending_resp_id = std::move(resp_id);
			}
			if (out_chunk != nullptr)
				*out_chunk += rewrite_sse_event_model(ev, requested_model);
			return true;
		};
		auto handle_sse_comment = [&](std::string_view comment,
		                              std::string *out_chunk) -> bool {
			if (out_chunk != nullptr)
				*out_chunk += http::format_sse_comment(comment);
			return true;
		};
		auto emit_payload = [&](std::string_view decoded) -> bool {
			if (decoded.empty())
				return true;
			if (rewrite_sse) {
				std::string out_chunk;
				sse_parser.feed(
					decoded,
					[&](const http::SseEvent &ev) {
						return handle_sse_event(ev, &out_chunk);
					},
					[&](std::string_view comment) {
						return handle_sse_comment(comment, &out_chunk);
					},
					[&](const http::SseEvent &ctrl) {
						return handle_sse_event(ctrl, &out_chunk);
					});
				if (sse_parser.pending_bytes() > kMaxRouterSsePendingBytes)
					return false;
				return out_chunk.empty()
				               ? true
				               : http::send_chunked_frame(client_fd, out_chunk);
			}
			if (inspect_sse_resp && pending_resp_id.empty()) {
				sse_parser.feed(decoded, [&](const http::SseEvent &ev) {
					return handle_sse_event(ev, nullptr);
				});
				if (sse_parser.pending_bytes() > kMaxRouterSsePendingBytes)
					return false;
				/* Transparent raw byte relay while only inspecting for response ID. */
				return http::send_chunked_frame(client_fd, decoded);
			}
			if (!rewrite_ndjson)
				return http::send_chunked_frame(client_fd, decoded);
			std::string out_chunk;
			ndjson_parser.feed(decoded, [&](std::string_view one_line) {
				out_chunk += rewrite_ndjson_line_model(one_line, requested_model);
				return true;
			});
			return out_chunk.empty() ? true
			                         : http::send_chunked_frame(client_fd, out_chunk);
		};
		size_t raw_body_seen = 0u;
		auto process_bytes = [&](std::string_view raw_bytes) -> bool {
			if (!up_chunked) {
				std::string_view slice = raw_bytes;
				if (up_content_len.has_value()) {
					const size_t rem =
						(*up_content_len > raw_body_seen)
							? (*up_content_len - raw_body_seen)
							: 0u;
					if (slice.size() > rem)
						slice = slice.substr(0u, rem);
					raw_body_seen += slice.size();
				}
				return emit_payload(slice);
			}
			std::string decoded;
			if (decoder.feed(raw_bytes, decoded) ==
			    http::IncrementalChunkDecoder::Status::Error) {
				return false;
			}
			return emit_payload(decoded);
		};

		auto upstream_body_done = [&]() -> bool {
			if (up_chunked)
				return decoder.finished();
			if (up_content_len.has_value())
				return raw_body_seen >= *up_content_len;
			return false;
		};

		bool ok = true;
		if (!initial_body.empty())
			ok = process_bytes(initial_body);
		while (ok && !upstream_body_done()) {
			struct pollfd pfds[2];
			std::memset(pfds, 0, sizeof(pfds));
			pfds[0].fd = upstream_fd;
			pfds[0].events = POLLIN;
			pfds[1].fd = client_fd;
			pfds[1].events = POLLIN | POLLHUP | POLLERR;

			int pr = ::poll(pfds, 2, 250);
			if (pr < 0) {
				if (errno == EINTR)
					continue;
				ok = false;
				break;
			}
			if (pr == 0)
				continue;
			if (client_disconnected(client_fd, pfds[1].revents)) {
				ok = false;
				break;
			}
			if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) {
				ssize_t n = ::recv(upstream_fd, buf, sizeof(buf), 0);
				if (n < 0) {
					if (errno == EINTR || errno == EAGAIN ||
					    errno == EWOULDBLOCK) {
						continue;
					}
					ok = false;
					break;
				}
				if (n == 0) {
					if (up_chunked && !decoder.finished())
						ok = false;
					else if (up_content_len.has_value() &&
					         raw_body_seen < *up_content_len)
						ok = false;
					break;
				}
				ok = process_bytes(std::string_view(buf, static_cast<size_t>(n)));
			}
		}

		const bool upstream_complete =
			ok && (!up_chunked || decoder.finished()) &&
			(!up_content_len.has_value() || raw_body_seen >= *up_content_len);
		if (upstream_complete && rewrite_sse) {
			std::string out_chunk;
			sse_parser.flush(
				[&](const http::SseEvent &ev) {
					return handle_sse_event(ev, &out_chunk);
				},
				[&](std::string_view comment) {
					return handle_sse_comment(comment, &out_chunk);
				},
				[&](const http::SseEvent &ctrl) {
					return handle_sse_event(ctrl, &out_chunk);
				});
			if (!out_chunk.empty())
				ok = http::send_chunked_frame(client_fd, out_chunk);
		} else if (upstream_complete && inspect_sse_resp && pending_resp_id.empty()) {
			sse_parser.flush([&](const http::SseEvent &ev) {
				return handle_sse_event(ev, nullptr);
			});
		} else if (upstream_complete && rewrite_ndjson &&
		           ndjson_parser.pending_bytes() > 0u) {
			std::string tail;
			ndjson_parser.flush([&](std::string_view one_line) {
				tail += rewrite_ndjson_line_model(one_line, requested_model);
				return true;
			});
			if (!tail.empty())
				ok = http::send_chunked_frame(client_fd, tail);
		}
		const bool final_ok = ok && upstream_complete;
		if (final_ok && inspect_sse_resp && !pending_resp_id.empty())
			record_response_route(pending_resp_id, canonical_id, child_pid);
		if (final_ok)
			(void)http::send_chunked_eof(client_fd);

		unregister_upstream_fd(upstream_fd);
		::close(upstream_fd);
		return final_ok ? up_status : 0;
	}

	/* Path A2: Fixed-Content-Length binary audio relay (stream without buffering) */
	if (is_audio && !up_chunked && up_content_len.has_value()) {
		const size_t total_len = *up_content_len;
		std::ostringstream resp_hdr;
		resp_hdr << "HTTP/1.1 " << up_status << " " << http::http_status_text(up_status)
			 << "\r\n";
		for (const auto &kv : up_headers) {
			if (lower_ascii(kv.first) == "content-length")
				continue;
			resp_hdr << kv.first << ": " << kv.second << "\r\n";
		}
		resp_hdr << "Content-Length: " << total_len << "\r\n";
		append_cors_headers(resp_hdr, cors);
		resp_hdr << "Connection: close\r\n\r\n";
		const std::string hdr_str = resp_hdr.str();
		bool ok = http::send_all_fd(client_fd, hdr_str.data(), hdr_str.size());
		size_t sent_bytes = 0u;
		if (ok && !initial_body.empty()) {
			const size_t take = std::min(initial_body.size(), total_len);
			if (take > 0u)
				ok = http::send_all_fd(client_fd, initial_body.data(), take);
			sent_bytes += take;
		}
		while (ok && sent_bytes < total_len) {
			struct pollfd pfds[2];
			std::memset(pfds, 0, sizeof(pfds));
			pfds[0].fd = upstream_fd;
			pfds[0].events = POLLIN;
			pfds[1].fd = client_fd;
			pfds[1].events = POLLIN | POLLHUP | POLLERR;

			int pr = ::poll(pfds, 2, 250);
			if (pr < 0) {
				if (errno == EINTR)
					continue;
				break;
			}
			if (pr == 0)
				continue;
			if (client_disconnected(client_fd, pfds[1].revents)) {
				ok = false;
				break;
			}
			if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) {
				ssize_t n = ::recv(upstream_fd, buf, sizeof(buf), 0);
				if (n < 0 && errno == EINTR)
					continue;
				if (n <= 0)
					break;
				const size_t take =
					std::min(static_cast<size_t>(n), total_len - sent_bytes);
				if (take > 0u)
					ok = http::send_all_fd(client_fd, buf, take);
				sent_bytes += take;
			}
		}
		unregister_upstream_fd(upstream_fd);
		::close(upstream_fd);
		return (ok && sent_bytes >= total_len) ? up_status : 0;
	}

	/* Path B: Non-streaming response */
	std::string decoded_body;
	http::IncrementalChunkDecoder decoder;
	bool chunk_err = false;
	size_t raw_body_seen = initial_body.size();
	if (up_chunked) {
		chunk_err = (decoder.feed(initial_body, decoded_body) ==
		             http::IncrementalChunkDecoder::Status::Error);
	} else {
		decoded_body = initial_body;
	}

	auto body_complete = [&]() -> bool {
		if (up_chunked)
			return decoder.finished() || chunk_err;
		if (up_content_len.has_value())
			return raw_body_seen >= *up_content_len;
		return false;
	};

	while (!body_complete()) {
		pollfd pfds[2]{};
		pfds[0].fd = upstream_fd;
		pfds[0].events = POLLIN;
		pfds[1].fd = client_fd;
		pfds[1].events = POLLIN | POLLHUP | POLLERR;

		int pr = ::poll(pfds, 2, 500);
		if (pr < 0) {
			if (errno == EINTR)
				continue;
			break;
		}
		if (pr == 0)
			continue;
		if (client_disconnected(client_fd, pfds[1].revents)) {
			unregister_upstream_fd(upstream_fd);
			::close(upstream_fd);
			return 0;
		}
		if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) {
			ssize_t n = ::recv(upstream_fd, buf, sizeof(buf), 0);
			if (n < 0 && errno == EINTR)
				continue;
			if (n <= 0)
				break;
			raw_body_seen += static_cast<size_t>(n);
			if (up_chunked) {
				chunk_err =
					(decoder.feed(std::string_view(buf, static_cast<size_t>(n)),
				                      decoded_body) ==
				         http::IncrementalChunkDecoder::Status::Error);
			} else {
				decoded_body.append(buf, static_cast<size_t>(n));
			}
		}
	}
	unregister_upstream_fd(upstream_fd);
	::close(upstream_fd);

	const bool check_post_404_prune =
		(!prune_resp_id.empty() && method == "POST" && up_status == 404);
	if (!prune_resp_id.empty() &&
	    ((method == "DELETE" && (up_status == 200 || up_status == 204 || up_status == 404)) ||
	     (method == "GET" && up_status == 404))) {
		prune_response_route(prune_resp_id, child_pid);
	}

	const bool want_record_json = record_responses_route && up_status == 200;
	if ((need_model_rewrite || want_record_json || check_post_404_prune) && is_json &&
	    !decoded_body.empty()) {
		JsonValue resp_json;
		if (json_parse(decoded_body, resp_json) == 0 && resp_json.is_object()) {
			if (check_post_404_prune) {
				const JsonValue *ev = resp_json.find("error");
				const JsonValue *cv =
					(ev && ev->is_object()) ? ev->find("code") : nullptr;
				if (cv && cv->is_string() &&
				    cv->as_string() == "response_not_found")
					prune_response_route(prune_resp_id, child_pid);
			}
			if (want_record_json) {
				if (const JsonValue *idv = resp_json.find("id");
				    idv && idv->is_string() && !idv->as_string().empty()) {
					record_response_route(idv->as_string(), canonical_id,
					                      child_pid);
				}
			}
			if (need_model_rewrite) {
				if (const JsonValue *rm = resp_json.find("model");
				    rm && rm->is_string()) {
					resp_json["model"] = requested_model;
					decoded_body = json_stringify(resp_json);
				}
			}
		}
	}

	std::ostringstream resp_hdr;
	resp_hdr << "HTTP/1.1 " << up_status << " " << http::http_status_text(up_status) << "\r\n";
	for (const auto &kv : up_headers) {
		if (lower_ascii(kv.first) == "content-length")
			continue;
		resp_hdr << kv.first << ": " << kv.second << "\r\n";
	}
	resp_hdr << "Content-Length: " << decoded_body.size() << "\r\n";
	append_cors_headers(resp_hdr, cors);
	resp_hdr << "Connection: close\r\n\r\n";
	const std::string hdr_str = resp_hdr.str();
	bool client_ok = http::send_all_fd(client_fd, hdr_str.data(), hdr_str.size());
	if (client_ok && !decoded_body.empty())
		client_ok = http::send_all_fd(client_fd, decoded_body.data(), decoded_body.size());
	const bool body_ok = !chunk_err && (!up_chunked || decoder.finished()) &&
	                     (!up_content_len.has_value() || raw_body_seen >= *up_content_len);
	return (client_ok && body_ok) ? up_status : 0;
}

} /* namespace cinder::cli */
