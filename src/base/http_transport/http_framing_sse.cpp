/*
 * Cinder: base/http_transport/http_framing_sse.cpp
 *
 * Incremental RFC 9112 chunked transfer decoder, SSE parser/formatter,
 * and NDJSON frame parser.
 */

#include "base/http_transport.h"

#include "base/http_transport/internal/http_transport_internal.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <sys/types.h>
#include <utility>

namespace cinder::http
{

IncrementalChunkDecoder::Status IncrementalChunkDecoder::feed(std::string_view data,
                                                              std::string &out_decoded,
                                                              size_t max_decoded_bytes,
                                                              std::string *err)
{
	if (state_ == State::Done)
		return Status::Done;
	if (state_ == State::Error)
		return Status::Error;

	if (!data.empty())
		buf_.append(data.data(), data.size());

	for (;;) {
		if (state_ == State::SizeLine) {
			const size_t nl = buf_.find('\n');
			if (nl == std::string::npos) {
				if (buf_.size() > kMaxChunkLineBytes ||
				    detail::has_bare_line_ending_in_prefix(buf_, buf_.size())) {
					state_ = State::Error;
					detail::set_err(err,
					                "malformed or oversized chunk size line");
					return Status::Error;
				}
				return Status::NeedMore;
			}
			if (nl == 0u || buf_[nl - 1u] != '\r') {
				state_ = State::Error;
				detail::set_err(err, "bare LF in chunk size line");
				return Status::Error;
			}
			const std::string_view line(buf_.data(), nl - 1u);
			if (line.size() > kMaxChunkLineBytes || has_bare_cr_or_lf(line)) {
				state_ = State::Error;
				detail::set_err(err, "malformed or oversized chunk size line");
				return Status::Error;
			}
			const size_t semi = line.find(';');
			const std::string_view raw_size =
				semi == std::string_view::npos ? line : line.substr(0u, semi);
			const std::string_view hex_sv = detail::trim_trailing_ows(raw_size);
			size_t chunk_len = 0u;
			bool overflow = false;
			if (!detail::parse_strict_size_t_hex(hex_sv, chunk_len, overflow)) {
				state_ = State::Error;
				overflowed_ = overflow;
				detail::set_err(err, overflow ? "chunk size overflow"
				                              : "invalid chunk size");
				return Status::Error;
			}
			buf_.erase(0u, nl + 1u);
			if (chunk_len == 0u) {
				trailer_bytes_ = 0u;
				state_ = State::Trailers;
				continue;
			}
			if (max_decoded_bytes < decoded_bytes_ ||
			    chunk_len > max_decoded_bytes - decoded_bytes_) {
				state_ = State::Error;
				overflowed_ = true;
				detail::set_err(err, "chunked body exceeds max_decoded_bytes");
				return Status::Error;
			}
			remaining_ = chunk_len;
			state_ = State::Data;
		} else if (state_ == State::Data) {
			if (buf_.empty())
				return Status::NeedMore;
			const size_t take = std::min(remaining_, buf_.size());
			out_decoded.append(buf_.data(), take);
			decoded_bytes_ += take;
			buf_.erase(0u, take);
			remaining_ -= take;
			if (remaining_ == 0u)
				state_ = State::DataCrlf;
		} else if (state_ == State::DataCrlf) {
			if (buf_.empty())
				return Status::NeedMore;
			if (buf_[0] != '\r') {
				state_ = State::Error;
				detail::set_err(err, "missing CRLF after chunk payload");
				return Status::Error;
			}
			if (buf_.size() < 2u)
				return Status::NeedMore;
			if (buf_[1] != '\n') {
				state_ = State::Error;
				detail::set_err(err, "malformed CRLF after chunk payload");
				return Status::Error;
			}
			buf_.erase(0u, 2u);
			state_ = State::SizeLine;
		} else if (state_ == State::Trailers) {
			const size_t nl = buf_.find('\n');
			if (nl == std::string::npos) {
				if (trailer_bytes_ + buf_.size() > kMaxHttpHeaderBytes ||
				    detail::has_bare_line_ending_in_prefix(buf_, buf_.size())) {
					state_ = State::Error;
					detail::set_err(err,
					                "malformed or oversized chunk trailers");
					return Status::Error;
				}
				return Status::NeedMore;
			}
			if (nl == 0u || buf_[nl - 1u] != '\r') {
				state_ = State::Error;
				detail::set_err(err, "bare LF in chunk trailer");
				return Status::Error;
			}
			const std::string_view tline(buf_.data(), nl - 1u);
			if (has_bare_cr_or_lf(tline)) {
				state_ = State::Error;
				detail::set_err(err, "bare CR in chunk trailer");
				return Status::Error;
			}
			if (tline.empty()) {
				buf_.erase(0u, nl + 1u);
				state_ = State::Done;
				return Status::Done;
			}
			const size_t colon = tline.find(':');
			if (colon == std::string_view::npos ||
			    !is_valid_http_header_name(tline.substr(0u, colon))) {
				state_ = State::Error;
				detail::set_err(err, "malformed chunk trailer header");
				return Status::Error;
			}
			trailer_bytes_ += nl + 1u;
			if (trailer_bytes_ > kMaxHttpHeaderBytes) {
				state_ = State::Error;
				overflowed_ = true;
				detail::set_err(err, "chunked trailers exceed kMaxHttpHeaderBytes");
				return Status::Error;
			}
			buf_.erase(0u, nl + 1u);
		} else {
			return (state_ == State::Done) ? Status::Done : Status::Error;
		}
	}
}

bool IncrementalChunkDecoder::finished() const
{
	return state_ == State::Done;
}

size_t IncrementalChunkDecoder::decoded_bytes() const
{
	return decoded_bytes_;
}

bool IncrementalChunkDecoder::overflowed() const
{
	return overflowed_;
}

int read_chunked_body(int fd, std::string &io_buf, size_t &cursor, std::string &out_body,
                      size_t max_body_bytes, int timeout_ms)
{
	out_body.clear();
	IncrementalChunkDecoder dec;

	if (cursor < io_buf.size()) {
		const std::string_view rem(io_buf.data() + cursor, io_buf.size() - cursor);
		cursor = io_buf.size();
		const IncrementalChunkDecoder::Status s = dec.feed(rem, out_body, max_body_bytes);
		if (s == IncrementalChunkDecoder::Status::Done)
			return 0;
		if (s == IncrementalChunkDecoder::Status::Error)
			return dec.overflowed() ? 413 : 400;
	}

	const bool has_deadline = (timeout_ms >= 0);
	char tmp[8192];
	for (;;) {
		const detail::Clock::time_point deadline =
			has_deadline
				? (detail::Clock::now() + std::chrono::milliseconds(timeout_ms))
				: detail::Clock::time_point{};
		int io_err = 0;
		const ssize_t n = detail::recv_with_timeout(fd, tmp, sizeof(tmp), has_deadline,
		                                            deadline, nullptr, &io_err, nullptr);
		if (n <= 0)
			return -1;
		const IncrementalChunkDecoder::Status s = dec.feed(
			std::string_view(tmp, static_cast<size_t>(n)), out_body, max_body_bytes);
		if (s == IncrementalChunkDecoder::Status::Done)
			return 0;
		if (s == IncrementalChunkDecoder::Status::Error)
			return dec.overflowed() ? 413 : 400;
	}
}

bool is_sse_content_type(std::string_view content_type)
{
	const size_t semi = content_type.find(';');
	std::string_view media =
		(semi == std::string_view::npos) ? content_type : content_type.substr(0u, semi);
	while (!media.empty() && (media.front() == ' ' || media.front() == '\t' ||
	                          media.front() == '\r' || media.front() == '\n')) {
		media.remove_prefix(1u);
	}
	while (!media.empty() && (media.back() == ' ' || media.back() == '\t' ||
	                          media.back() == '\r' || media.back() == '\n')) {
		media.remove_suffix(1u);
	}
	if (media.size() != 17u)
		return false;
	static constexpr std::string_view kSse = "text/event-stream";
	for (size_t i = 0u; i < kSse.size(); ++i) {
		unsigned char c = static_cast<unsigned char>(media[i]);
		if (c >= 'A' && c <= 'Z')
			c = static_cast<unsigned char>(c - 'A' + 'a');
		if (static_cast<char>(c) != kSse[i])
			return false;
	}
	return true;
}

void SseFrameParser::process_line(std::string_view line, const EventCallback &on_event,
                                  const CommentCallback &on_comment,
                                  const ControlCallback &on_control)
{
	if (stopped_)
		return;
	if (line.empty()) {
		if (has_data_)
			dispatch_event(on_event);
		else if (cur_.has_id || cur_.has_retry)
			dispatch_control(on_control);
		else
			cur_ = SseEvent{};
		return;
	}
	if (line.front() == ':') {
		if (on_comment && !on_comment(line.substr(1u)))
			stopped_ = true;
		return;
	}

	const size_t colon = line.find(':');
	const std::string_view field =
		(colon == std::string_view::npos) ? line : line.substr(0u, colon);
	std::string_view val =
		(colon == std::string_view::npos) ? std::string_view{} : line.substr(colon + 1u);
	if (!val.empty() && val.front() == ' ')
		val.remove_prefix(1u);

	if (field == "data") {
		if (has_data_)
			cur_.data.push_back('\n');
		cur_.data.append(val.data(), val.size());
		has_data_ = true;
		cur_.has_data = true;
	} else if (field == "event") {
		cur_.event.assign(val.data(), val.size());
	} else if (field == "id") {
		if (val.find('\0') == std::string_view::npos) {
			cur_.id.assign(val.data(), val.size());
			cur_.has_id = true;
		}
	} else if (field == "retry") {
		uint64_t retry_val = 0u;
		bool valid = !val.empty();
		for (unsigned char c : val) {
			if (c < '0' || c > '9') {
				valid = false;
				break;
			}
			const uint64_t d = static_cast<uint64_t>(c - '0');
			if (retry_val > (std::numeric_limits<uint64_t>::max() - d) / 10u) {
				valid = false;
				break;
			}
			retry_val = retry_val * 10u + d;
		}
		if (valid) {
			cur_.has_retry = true;
			cur_.retry_ms = retry_val;
		}
	}
}

void SseFrameParser::dispatch_event(const EventCallback &on_event)
{
	SseEvent ev = std::move(cur_);
	cur_ = SseEvent{};
	has_data_ = false;
	if (on_event && !on_event(ev))
		stopped_ = true;
}

void SseFrameParser::dispatch_control(const ControlCallback &on_control)
{
	SseEvent ev = std::move(cur_);
	cur_ = SseEvent{};
	ev.event.clear();
	if (on_control && !on_control(ev))
		stopped_ = true;
}

void SseFrameParser::feed(std::string_view chunk, const EventCallback &on_event,
                          const CommentCallback &on_comment, const ControlCallback &on_control)
{
	if (stopped_ || chunk.empty())
		return;

	size_t i = 0u;
	if (pending_cr_) {
		pending_cr_ = false;
		if (chunk[0] == '\n')
			i = 1u;
	}

	while (i < chunk.size() && !stopped_) {
		const size_t sep = chunk.find_first_of("\r\n", i);
		if (sep == std::string_view::npos) {
			line_buf_.append(chunk.data() + i, chunk.size() - i);
			break;
		}
		if (line_buf_.empty()) {
			process_line(chunk.substr(i, sep - i), on_event, on_comment, on_control);
		} else {
			line_buf_.append(chunk.data() + i, sep - i);
			process_line(line_buf_, on_event, on_comment, on_control);
			line_buf_.clear();
		}
		if (chunk[sep] == '\r') {
			if (sep + 1u < chunk.size()) {
				i = (chunk[sep + 1u] == '\n') ? (sep + 2u) : (sep + 1u);
			} else {
				pending_cr_ = true;
				break;
			}
		} else {
			i = sep + 1u;
		}
	}
}

void SseFrameParser::flush(const EventCallback &on_event, const CommentCallback &on_comment,
                           const ControlCallback &on_control)
{
	pending_cr_ = false;
	if (stopped_)
		return;
	if (!line_buf_.empty()) {
		const std::string line = std::move(line_buf_);
		line_buf_.clear();
		process_line(line, on_event, on_comment, on_control);
	}
	if (!stopped_) {
		if (has_data_)
			dispatch_event(on_event);
		else if (cur_.has_id || cur_.has_retry)
			dispatch_control(on_control);
	}
}

size_t SseFrameParser::pending_bytes() const
{
	return line_buf_.size() + cur_.event.size() + cur_.data.size() + cur_.id.size();
}

std::string format_sse_event(const SseEvent &ev)
{
	std::string out;
	out.reserve(ev.event.size() + ev.id.size() + ev.data.size() + 48u);
	if (!ev.event.empty()) {
		out += "event: ";
		out += ev.event;
		out += '\n';
	}
	if (ev.has_id || !ev.id.empty()) {
		if (ev.id.empty()) {
			out += "id:\n";
		} else {
			out += "id: ";
			out += ev.id;
			out += '\n';
		}
	}
	if (ev.has_retry) {
		out += "retry: ";
		out += std::to_string(ev.retry_ms);
		out += '\n';
	}
	if (ev.has_data || !ev.data.empty()) {
		const std::string_view data_sv(ev.data);
		size_t pos = 0u;
		while (true) {
			const size_t nl = data_sv.find('\n', pos);
			const std::string_view line = (nl == std::string_view::npos)
			                                      ? data_sv.substr(pos)
			                                      : data_sv.substr(pos, nl - pos);
			out += "data: ";
			out.append(line.data(), line.size());
			out += '\n';
			if (nl == std::string_view::npos)
				break;
			pos = nl + 1u;
		}
	}
	out += '\n';
	return out;
}

std::string format_sse_comment(std::string_view comment)
{
	std::string out;
	out.reserve(comment.size() + 3u);
	out.push_back(':');
	out.append(comment.data(), comment.size());
	out.append("\n\n");
	return out;
}

void NdjsonFrameParser::feed(std::string_view chunk, const LineCallback &on_line)
{
	if (stopped_ || chunk.empty())
		return;
	pending_.append(chunk.data(), chunk.size());
	size_t pos = 0u;
	while (!stopped_) {
		const size_t nl = pending_.find('\n', pos);
		if (nl == std::string::npos)
			break;
		const std::string_view one_line(pending_.data() + pos, nl - pos + 1u);
		pos = nl + 1u;
		if (on_line && !on_line(one_line)) {
			stopped_ = true;
			break;
		}
	}
	if (pos > 0u)
		pending_.erase(0u, pos);
}

void NdjsonFrameParser::flush(const LineCallback &on_line)
{
	if (stopped_ || pending_.empty())
		return;
	const std::string tail = std::move(pending_);
	pending_.clear();
	if (on_line && !on_line(tail))
		stopped_ = true;
}

} /* namespace cinder::http */
