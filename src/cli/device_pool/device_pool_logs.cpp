/*
 * Cinder CLI: src/cli/device_pool/device_pool_logs.cpp
 *
 * Per-child runtime file stem and bounded JSONL / plain-stderr log reading & SSE polling.
 */
#include "cli/cinder_device_pool.h"
#include "cli/device_pool/internal/device_pool_internal.h"
#include "base/log.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <fcntl.h>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace cinder::cli
{

using namespace device_pool_internal;

std::string child_runtime_stem(const std::string &model_id)
{
	constexpr size_t kMaxPrefix = 60u;
	std::string safe;
	safe.reserve(std::min(model_id.size(), kMaxPrefix));
	for (unsigned char c : model_id) {
		if (safe.size() == kMaxPrefix)
			break;
		const bool ok = std::isalnum(c) != 0 || c == '.' || c == '_' || c == '-';
		safe.push_back(ok ? static_cast<char>(c) : '_');
	}
	if (safe.empty())
		safe = "model";
	if (safe.front() == '.')
		safe.front() = '_';
	/* Always suffixed by a hash of the exact id: ids that sanitize, truncate or case-fold (APFS)
	 * to the same prefix still get their own files. */
	const uint64_t h = fnv1a64(model_id);
	unsigned char bytes[8];
	for (int i = 0; i < 8; ++i)
		bytes[i] = static_cast<unsigned char>(h >> (56 - 8 * i));
	return safe + "-" + hex_encode(bytes, sizeof(bytes));
}

std::string read_child_log_tail(const std::string &runtime_dir, const std::string &model_id,
                                size_t max_bytes)
{
	const std::string path = runtime_dir + "/" + child_runtime_stem(model_id) + ".log";
	const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
	if (fd < 0)
		return {};
	struct stat st{};
	std::string out;
	if (::fstat(fd, &st) == 0 && st.st_size > 0) {
		const uint64_t size = static_cast<uint64_t>(st.st_size);
		const size_t want = static_cast<size_t>(std::min<uint64_t>(size, max_bytes));
		const off_t start = static_cast<off_t>(size - want);
		out.resize(want);
		const ssize_t got = ::pread(fd, out.data(), want, start);
		out.resize(got > 0 ? static_cast<size_t>(got) : 0u);
		if (start > 0) { /* the cut may have torn the first line: drop it */
			if (const size_t nl = out.find('\n'); nl != std::string::npos)
				out.erase(0u, nl + 1u);
		}
	}
	::close(fd);
	while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' '))
		out.pop_back();
	return out;
}

namespace
{

bool child_ascii_icontains(std::string_view haystack, std::string_view needle)
{
	if (needle.empty())
		return true;
	if (haystack.size() < needle.size())
		return false;
	for (size_t i = 0u; i + needle.size() <= haystack.size(); ++i) {
		bool ok = true;
		for (size_t j = 0u; j < needle.size(); ++j) {
			if (std::tolower(static_cast<unsigned char>(haystack[i + j])) !=
			    std::tolower(static_cast<unsigned char>(needle[j]))) {
				ok = false;
				break;
			}
		}
		if (ok)
			return true;
	}
	return false;
}

bool match_child_log_filter(const log::LogRecord &rec, const log::LogFilter &filter)
{
	if (rec.seq <= filter.after_seq)
		return false;
	if (static_cast<uint8_t>(rec.level) > static_cast<uint8_t>(filter.min_level))
		return false;
	if (!filter.component.empty() && rec.component != filter.component)
		return false;
	if (!filter.model.empty() && rec.model != filter.model)
		return false;
	if (!filter.query.empty()) {
		const bool hit = child_ascii_icontains(rec.message, filter.query) ||
		                 child_ascii_icontains(rec.component, filter.query) ||
		                 child_ascii_icontains(rec.request_id, filter.query) ||
		                 child_ascii_icontains(rec.model, filter.query);
		if (!hit)
			return false;
	}
	return true;
}

void parse_child_log_lines(std::string_view data, std::string_view model_id, int64_t fallback_ts_ms,
                           uint64_t &synthetic_seq, const log::LogFilter &filter, bool tail_mode,
                           uint64_t &max_seen_seq, std::vector<log::LogRecord> &out,
                           size_t *consumed_bytes_out = nullptr)
{
	size_t line_no = 0u;
	size_t pos = 0u;
	while (pos < data.size()) {
		const size_t nl = data.find('\n', pos);
		std::string_view line = (nl == std::string_view::npos) ? data.substr(pos)
		                                                       : data.substr(pos, nl - pos);
		pos = (nl == std::string_view::npos) ? data.size() : (nl + 1u);
		if (!line.empty() && line.back() == '\r')
			line.remove_suffix(1u);
		if (line.empty())
			continue;

		++line_no;
		log::LogRecord rec;
		if (!log::parse_record_json(line, rec)) {
			rec = log::LogRecord{};
			rec.ts_ms = fallback_ts_ms;
			rec.level = log::LogLevel::Info;
			rec.component = "child";
			rec.message = std::string(line);
		}
		if (rec.model.empty())
			rec.model.assign(model_id);
		if (rec.seq == 0u) {
			rec.seq = std::max<uint64_t>(static_cast<uint64_t>(line_no),
			                             synthetic_seq + 1u);
		}
		if (rec.seq > synthetic_seq)
			synthetic_seq = rec.seq;
		if (rec.seq > max_seen_seq)
			max_seen_seq = rec.seq;

		if (match_child_log_filter(rec, filter)) {
			out.push_back(std::move(rec));
			if (!tail_mode && filter.limit > 0u && out.size() >= filter.limit)
				break;
		}
	}
	if (tail_mode && filter.limit > 0u && out.size() > filter.limit)
		out.erase(out.begin(), out.end() - static_cast<std::ptrdiff_t>(filter.limit));
	if (consumed_bytes_out)
		*consumed_bytes_out = pos;
}

bool read_fd_range(int fd, off_t start, size_t want, std::string &out)
{
	out.resize(want);
	size_t got = 0u;
	while (got < want) {
		const ssize_t n =
			::pread(fd, out.data() + got, want - got, start + static_cast<off_t>(got));
		if (n < 0) {
			if (errno == EINTR)
				continue;
			out.clear();
			return false;
		}
		if (n == 0)
			break;
		got += static_cast<size_t>(n);
	}
	out.resize(got);
	return true;
}

} /* namespace */

std::vector<log::LogRecord> read_child_log_records(const std::string &runtime_dir,
                                                   const std::string &model_id,
                                                   const log::LogFilter &filter,
                                                   uint64_t *next_seq_out,
                                                   ChildLogCursor *cursor_out, bool has_cursor)
{
	constexpr uint64_t kMaxScanBytes = 4u * 1024u * 1024u;
	std::vector<log::LogRecord> out;
	uint64_t max_seen_seq = filter.after_seq;
	if (next_seq_out)
		*next_seq_out = filter.after_seq;
	if (cursor_out)
		*cursor_out = ChildLogCursor{};

	const std::string path = runtime_dir + "/" + child_runtime_stem(model_id) + ".log";
	const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
	if (fd < 0)
		return out;

	struct stat st{};
	if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
		::close(fd);
		return out;
	}

	const uint64_t size = st.st_size > 0 ? static_cast<uint64_t>(st.st_size) : 0u;
	const uint64_t start = (size > kMaxScanBytes) ? (size - kMaxScanBytes) : 0u;
	const size_t want = static_cast<size_t>(size - start);

	std::string buf;
	if (want > 0u)
		(void)read_fd_range(fd, static_cast<off_t>(start), want, buf);
	::close(fd);

	size_t view_off = 0u;
	if (start > 0u) {
		const size_t nl = buf.find('\n');
		if (nl == std::string::npos)
			buf.clear();
		else
			view_off = nl + 1u;
	}

	const std::string_view slice(buf.data() + view_off, buf.size() - view_off);
	const bool tail_mode = !has_cursor && (filter.after_seq == 0u);
	uint64_t synthetic_seq = 0u;
	const int64_t fallback_ts_ms = static_cast<int64_t>(st.st_mtime) * 1000LL;
	size_t consumed = 0u;
	parse_child_log_lines(slice, model_id, fallback_ts_ms, synthetic_seq, filter, tail_mode,
	                      max_seen_seq, out, &consumed);

	if (cursor_out) {
		cursor_out->dev = static_cast<uint64_t>(st.st_dev);
		cursor_out->ino = static_cast<uint64_t>(st.st_ino);
		const size_t last_nl = slice.rfind('\n');
		const size_t complete_end =
			(last_nl == std::string_view::npos) ? 0u : (last_nl + 1u);
		const size_t adv = tail_mode ? complete_end : std::min(consumed, complete_end);
		cursor_out->offset = start + view_off + adv;
		cursor_out->synthetic_seq = synthetic_seq;
	}
	if (next_seq_out)
		*next_seq_out = out.empty() ? max_seen_seq : out.back().seq;
	return out;
}

std::vector<log::LogRecord> poll_child_log_records(const std::string &runtime_dir,
                                                   const std::string &model_id,
                                                   const log::LogFilter &filter,
                                                   ChildLogCursor &cursor, bool *reset_out)
{
	constexpr uint64_t kMaxScanBytes = 4u * 1024u * 1024u;
	if (reset_out)
		*reset_out = false;
	std::vector<log::LogRecord> out;

	const std::string path = runtime_dir + "/" + child_runtime_stem(model_id) + ".log";
	const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
	if (fd < 0)
		return out;

	struct stat st{};
	if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
		::close(fd);
		return out;
	}

	const uint64_t cur_dev = static_cast<uint64_t>(st.st_dev);
	const uint64_t cur_ino = static_cast<uint64_t>(st.st_ino);
	const uint64_t size = st.st_size > 0 ? static_cast<uint64_t>(st.st_size) : 0u;

	const bool reset = (cur_dev != cursor.dev || cur_ino != cursor.ino || size < cursor.offset);
	if (reset) {
		cursor.dev = cur_dev;
		cursor.ino = cur_ino;
		cursor.synthetic_seq = 0u;
		if (size > kMaxScanBytes) {
			uint64_t start = size - kMaxScanBytes;
			std::string probe;
			if (read_fd_range(fd, static_cast<off_t>(start),
			                  static_cast<size_t>(size - start), probe)) {
				const size_t nl = probe.find('\n');
				start = (nl != std::string::npos)
				                ? (start + static_cast<uint64_t>(nl) + 1u)
				                : size;
			}
			cursor.offset = start;
		} else {
			cursor.offset = 0u;
		}
		if (reset_out)
			*reset_out = true;
	}
	if (size == cursor.offset) {
		::close(fd);
		return out;
	}

	const uint64_t avail = std::min<uint64_t>(size - cursor.offset, kMaxScanBytes);
	std::string buf;
	if (!read_fd_range(fd, static_cast<off_t>(cursor.offset), static_cast<size_t>(avail),
	                   buf)) {
		::close(fd);
		return out;
	}
	::close(fd);

	const size_t last_nl = buf.rfind('\n');
	if (last_nl == std::string::npos)
		return out; /* wait for complete line */

	const std::string_view complete(buf.data(), last_nl + 1u);
	log::LogFilter effective_filter = filter;
	if (reset)
		effective_filter.after_seq = 0u;
	uint64_t max_seen = cursor.synthetic_seq;
	const int64_t fallback_ts_ms = static_cast<int64_t>(st.st_mtime) * 1000LL;
	size_t consumed = 0u;
	parse_child_log_lines(complete, model_id, fallback_ts_ms, cursor.synthetic_seq,
	                      effective_filter, /*tail_mode=*/false, max_seen, out, &consumed);
	cursor.offset += static_cast<uint64_t>(std::min(consumed, last_nl + 1u));
	return out;
}

} /* namespace cinder::cli */
