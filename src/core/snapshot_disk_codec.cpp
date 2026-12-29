/*
 * Cinder: engine/snapshot_disk_codec.cpp
 *
 * Shared zero-GPU binary persistence primitives: ARMv8 hardware CRC32C with
 * software table fallback, POSIX 0700/0600/O_NOFOLLOW directory & temp-file
 * safety, chunked cancelable fd I/O, and the 6-buffer StateSnapshot body codec.
 */
#include "core/snapshot_disk_codec.h"

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cinder
{

namespace
{

std::atomic<uint64_t> g_tmp_seq{0u};

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

#if !(defined(__aarch64__) && defined(__ARM_FEATURE_CRC32))
std::array<uint32_t, 256> build_crc32c_table()
{
	std::array<uint32_t, 256> tbl{};
	for (uint32_t i = 0u; i < 256u; ++i) {
		uint32_t c = i;
		for (int k = 0; k < 8; ++k)
			c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
		tbl[i] = c;
	}
	return tbl;
}

const std::array<uint32_t, 256> &crc32c_table()
{
	static const std::array<uint32_t, 256> kTable = build_crc32c_table();
	return kTable;
}
#endif

size_t effective_chunk_bytes(size_t chunk_bytes)
{
	if (chunk_bytes == 0u)
		return kMaxDiskIoChunkBytes;
	return std::min(chunk_bytes, kMaxDiskIoChunkBytes);
}

uint32_t crc_snapshot_view(uint32_t crc, const SnapshotPayloadView &view)
{
	if (view.payload && !view.payload->empty())
		crc = crc32c_update(crc, view.payload->data(), view.payload->size());
	if (view.ple_tail_tokens && !view.ple_tail_tokens->empty()) {
		crc = crc32c_update(crc, view.ple_tail_tokens->data(),
		                    view.ple_tail_tokens->size() * sizeof(int32_t));
	}
	if (view.mtp_boundary_h && !view.mtp_boundary_h->empty())
		crc = crc32c_update(crc, view.mtp_boundary_h->data(), view.mtp_boundary_h->size());
	return crc;
}

int write_snapshot_view(int fd, const SnapshotPayloadView &view, size_t chunk_bytes,
                        const std::atomic<bool> *cancel, uint32_t *io_crc, uint64_t *bytes_written)
{
	if (view.payload && !view.payload->empty()) {
		const int rc = write_all_fd(fd, view.payload->data(), view.payload->size(), cancel,
		                            chunk_bytes, io_crc, bytes_written);
		if (rc != 0)
			return rc;
	}
	if (view.ple_tail_tokens && !view.ple_tail_tokens->empty()) {
		const int rc = write_all_fd(fd, view.ple_tail_tokens->data(),
		                            view.ple_tail_tokens->size() * sizeof(int32_t), cancel,
		                            chunk_bytes, io_crc, bytes_written);
		if (rc != 0)
			return rc;
	}
	if (view.mtp_boundary_h && !view.mtp_boundary_h->empty()) {
		const int rc =
			write_all_fd(fd, view.mtp_boundary_h->data(), view.mtp_boundary_h->size(),
		                     cancel, chunk_bytes, io_crc, bytes_written);
		if (rc != 0)
			return rc;
	}
	return 0;
}

int read_snapshot_view(int fd, SnapshotPayloadMutView &view, size_t chunk_bytes,
                       const std::atomic<bool> *cancel, uint32_t *io_crc)
{
	if (view.payload && !view.payload->empty()) {
		const int rc = read_all_fd(fd, view.payload->data(), view.payload->size(), cancel,
		                           chunk_bytes, io_crc);
		if (rc != 0)
			return rc;
	}
	if (view.ple_tail_tokens && !view.ple_tail_tokens->empty()) {
		const int rc = read_all_fd(fd, view.ple_tail_tokens->data(),
		                           view.ple_tail_tokens->size() * sizeof(int32_t), cancel,
		                           chunk_bytes, io_crc);
		if (rc != 0)
			return rc;
	}
	if (view.mtp_boundary_h && !view.mtp_boundary_h->empty()) {
		const int rc =
			read_all_fd(fd, view.mtp_boundary_h->data(), view.mtp_boundary_h->size(),
		                    cancel, chunk_bytes, io_crc);
		if (rc != 0)
			return rc;
	}
	return 0;
}

} /* namespace */

uint32_t crc32c_update(uint32_t crc, const void *data, size_t nbytes)
{
	if (!data || nbytes == 0u)
		return crc;
	const auto *p = static_cast<const uint8_t *>(data);
	uint32_t c = ~crc;

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
	while (nbytes >= sizeof(uint64_t)) {
		uint64_t v = 0u;
		std::memcpy(&v, p, sizeof(v));
		c = __crc32cd(c, v);
		p += sizeof(uint64_t);
		nbytes -= sizeof(uint64_t);
	}
	while (nbytes > 0u) {
		c = __crc32cb(c, *p++);
		--nbytes;
	}
#else
	const auto &tbl = crc32c_table();
	for (size_t i = 0u; i < nbytes; ++i)
		c = tbl[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
#endif
	return ~c;
}

std::string strip_trailing_slashes(std::string path)
{
	while (path.size() > 1u && path.back() == '/')
		path.pop_back();
	return path;
}

int mkdir_parents(const std::string &path, mode_t mode, std::string *err)
{
	if (path.empty()) {
		set_err(err, "directory path is empty");
		return -EINVAL;
	}
	const std::string clean = strip_trailing_slashes(path);
	size_t pos = (clean[0] == '/') ? 1u : 0u;
	while ((pos = clean.find('/', pos)) != std::string::npos) {
		const std::string sub = clean.substr(0u, pos);
		if (!sub.empty()) {
			if (::mkdir(sub.c_str(), mode) != 0 && errno != EEXIST) {
				const int e = errno;
				set_err(err, "failed to create parent directory for '" + clean +
				                     "': " + std::strerror(e));
				return -e;
			}
		}
		++pos;
	}
	return 0;
}

int ensure_private_dir(const std::string &path, std::string *err, const char *label)
{
	const std::string dir_label = (label && label[0] != '\0') ? label : "directory";
	if (path.empty()) {
		set_err(err, dir_label + " path is empty");
		return -EINVAL;
	}
	const std::string clean = strip_trailing_slashes(path);
	if (int rc = mkdir_parents(clean, 0700, err); rc != 0)
		return rc;
	if (::mkdir(clean.c_str(), 0700) != 0 && errno != EEXIST) {
		const int e = errno;
		set_err(err,
		        "failed to create " + dir_label + " '" + clean + "': " + std::strerror(e));
		return -e;
	}
	struct stat st{};
	if (::lstat(clean.c_str(), &st) != 0) {
		const int e = errno;
		set_err(err, "lstat failed on '" + clean + "': " + std::strerror(e));
		return -e;
	}
	if (S_ISLNK(st.st_mode)) {
		set_err(err, dir_label + " '" + clean + "' must not be a symlink");
		return -ELOOP;
	}
	if (!S_ISDIR(st.st_mode)) {
		set_err(err, dir_label + " path '" + clean + "' is not a directory");
		return -ENOTDIR;
	}
	if (st.st_uid != ::geteuid()) {
		set_err(err, dir_label + " '" + clean + "' is not owned by the current user");
		return -EACCES;
	}
	if ((st.st_mode & 0777) != 0700) {
		if (::chmod(clean.c_str(), 0700) != 0) {
			const int e = errno;
			set_err(err, "chmod 0700 failed on '" + clean + "': " + std::strerror(e));
			return -e;
		}
	}
	return 0;
}

int open_unique_temp(const std::string &dir, const char *prefix, std::string &out_path,
                     std::string *err)
{
	const pid_t pid = ::getpid();
	const char *pfx = prefix ? prefix : ".tmp.";
	for (int attempt = 0; attempt < 16; ++attempt) {
		const uint64_t seq = g_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
		const std::string cand =
			dir + "/" + pfx + std::to_string(pid) + "." + std::to_string(seq);
		const int fd = ::open(cand.c_str(),
		                      O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
		if (fd >= 0) {
			out_path = cand;
			return fd;
		}
		if (errno == EEXIST)
			continue;
		const int e = errno;
		set_err(err, "failed to create temp file in '" + dir + "': " + std::strerror(e));
		return -e;
	}
	set_err(err, "failed to allocate unique temp file in '" + dir + "'");
	return -EEXIST;
}

int write_all_fd(int fd, const void *buf, size_t nbytes, const std::atomic<bool> *cancel,
                 size_t chunk_bytes, uint32_t *io_crc, uint64_t *bytes_written)
{
	const auto *src = static_cast<const uint8_t *>(buf);
	const size_t max_chunk = effective_chunk_bytes(chunk_bytes);
	size_t done = 0u;
	while (done < nbytes) {
		if (cancel && cancel->load(std::memory_order_acquire))
			return -ECANCELED;
		const size_t want = std::min(nbytes - done, max_chunk);
		const ssize_t w = ::write(fd, src + done, want);
		if (w < 0) {
			if (errno == EINTR)
				continue;
			return -errno;
		}
		if (w == 0)
			return -EIO;
		if (io_crc)
			*io_crc = crc32c_update(*io_crc, src + done, static_cast<size_t>(w));
		done += static_cast<size_t>(w);
		if (bytes_written)
			*bytes_written += static_cast<uint64_t>(w);
	}
	return 0;
}

int pwrite_all_fd(int fd, const void *buf, size_t nbytes, off_t offset, uint64_t *bytes_written)
{
	const auto *src = static_cast<const uint8_t *>(buf);
	size_t done = 0u;
	while (done < nbytes) {
		const size_t want = std::min(nbytes - done, kMaxDiskIoChunkBytes);
		const ssize_t w = ::pwrite(fd, src + done, want, offset + static_cast<off_t>(done));
		if (w < 0) {
			if (errno == EINTR)
				continue;
			return -errno;
		}
		if (w == 0)
			return -EIO;
		done += static_cast<size_t>(w);
		if (bytes_written)
			*bytes_written += static_cast<uint64_t>(w);
	}
	return 0;
}

int read_all_fd(int fd, void *buf, size_t nbytes, const std::atomic<bool> *cancel,
                size_t chunk_bytes, uint32_t *io_crc)
{
	auto *dst = static_cast<uint8_t *>(buf);
	const size_t max_chunk = effective_chunk_bytes(chunk_bytes);
	size_t done = 0u;
	while (done < nbytes) {
		if (cancel && cancel->load(std::memory_order_acquire))
			return -ECANCELED;
		const size_t want = std::min(nbytes - done, max_chunk);
		const ssize_t r = ::read(fd, dst + done, want);
		if (r < 0) {
			if (errno == EINTR)
				continue;
			return -errno;
		}
		if (r == 0)
			return -EIO;
		if (io_crc)
			*io_crc = crc32c_update(*io_crc, dst + done, static_cast<size_t>(r));
		done += static_cast<size_t>(r);
	}
	return 0;
}

uint32_t compute_snapshot_pair_body_crc(uint32_t init_crc, const SnapshotPayloadView &primary,
                                        const SnapshotPayloadView *secondary)
{
	uint32_t crc = crc_snapshot_view(init_crc, primary);
	if (secondary)
		crc = crc_snapshot_view(crc, *secondary);
	return crc;
}

int write_snapshot_pair_body(int fd, const SnapshotPayloadView &primary,
                             const SnapshotPayloadView *secondary, size_t chunk_bytes,
                             const std::atomic<bool> *cancel, uint32_t *io_crc,
                             uint64_t *bytes_written)
{
	const int rc = write_snapshot_view(fd, primary, chunk_bytes, cancel, io_crc, bytes_written);
	if (rc != 0)
		return rc;
	if (secondary)
		return write_snapshot_view(fd, *secondary, chunk_bytes, cancel, io_crc,
		                           bytes_written);
	return 0;
}

int read_snapshot_pair_body(int fd, SnapshotPayloadMutView &primary,
                            SnapshotPayloadMutView *secondary, size_t chunk_bytes,
                            const std::atomic<bool> *cancel, uint32_t *io_crc)
{
	const int rc = read_snapshot_view(fd, primary, chunk_bytes, cancel, io_crc);
	if (rc != 0)
		return rc;
	if (secondary)
		return read_snapshot_view(fd, *secondary, chunk_bytes, cancel, io_crc);
	return 0;
}

} /* namespace cinder */
