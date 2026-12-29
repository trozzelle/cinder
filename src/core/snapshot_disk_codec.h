/*
 * Cinder: engine/snapshot_disk_codec.h
 *
 * Zero-GPU shared disk persistence primitives for StateSnapshot binary stores
 * (.cpx prefix cache and .cswp KV swap files): Castagnoli CRC32C, POSIX
 * 0700/0600/O_NOFOLLOW directory/temp-file helpers, chunked cancelable fd I/O,
 * and the canonical 6-buffer primary/secondary snapshot body codec.
 */
#ifndef CINDER_ENGINE_SNAPSHOT_DISK_CODEC_H
#define CINDER_ENGINE_SNAPSHOT_DISK_CODEC_H

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <sys/types.h>
#include <vector>

namespace cinder
{

inline constexpr size_t kDefaultDiskIoChunkBytes = 4u * 1024u * 1024u;
/* macOS read()/write() fail with EINVAL when length > INT_MAX (2 GiB - 1). */
inline constexpr size_t kMaxDiskIoChunkBytes = size_t{1} << 30;

struct SnapshotPayloadView {
	const std::vector<uint8_t> *payload = nullptr;
	const std::vector<int32_t> *ple_tail_tokens = nullptr;
	const std::vector<uint8_t> *mtp_boundary_h = nullptr;
};

struct SnapshotPayloadMutView {
	std::vector<uint8_t> *payload = nullptr;
	std::vector<int32_t> *ple_tail_tokens = nullptr;
	std::vector<uint8_t> *mtp_boundary_h = nullptr;
};

/* Incremental Castagnoli CRC32C (pass crc=0 for initial call). */
uint32_t crc32c_update(uint32_t crc, const void *data, size_t nbytes);

/* Path and private 0700/0600 POSIX directory/temp-file helpers. */
std::string strip_trailing_slashes(std::string path);
int mkdir_parents(const std::string &path, mode_t mode = 0700, std::string *err = nullptr);
int ensure_private_dir(const std::string &path, std::string *err = nullptr,
                       const char *label = "directory");
int open_unique_temp(const std::string &dir, const char *prefix, std::string &out_path,
                     std::string *err = nullptr);

/* Chunked POSIX fd I/O helpers with optional cancellation and incremental CRC32C. */
int write_all_fd(int fd, const void *buf, size_t nbytes, const std::atomic<bool> *cancel = nullptr,
                 size_t chunk_bytes = kDefaultDiskIoChunkBytes, uint32_t *io_crc = nullptr,
                 uint64_t *bytes_written = nullptr);
int pwrite_all_fd(int fd, const void *buf, size_t nbytes, off_t offset,
                  uint64_t *bytes_written = nullptr);
int read_all_fd(int fd, void *buf, size_t nbytes, const std::atomic<bool> *cancel = nullptr,
                size_t chunk_bytes = kDefaultDiskIoChunkBytes, uint32_t *io_crc = nullptr);

/* Canonical 6-buffer body CRC and chunked I/O shared by CPX1 and CSW1 files. */
uint32_t compute_snapshot_pair_body_crc(uint32_t init_crc, const SnapshotPayloadView &primary,
                                        const SnapshotPayloadView *secondary = nullptr);
int write_snapshot_pair_body(int fd, const SnapshotPayloadView &primary,
                             const SnapshotPayloadView *secondary = nullptr,
                             size_t chunk_bytes = kDefaultDiskIoChunkBytes,
                             const std::atomic<bool> *cancel = nullptr, uint32_t *io_crc = nullptr,
                             uint64_t *bytes_written = nullptr);
int read_snapshot_pair_body(int fd, SnapshotPayloadMutView &primary,
                            SnapshotPayloadMutView *secondary = nullptr,
                            size_t chunk_bytes = kDefaultDiskIoChunkBytes,
                            const std::atomic<bool> *cancel = nullptr, uint32_t *io_crc = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_SNAPSHOT_DISK_CODEC_H */
