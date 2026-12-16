/*
 * Cinder: engine/prefix_disk_store.h
 *
 * Multi-process-safe persistent SSD store for StateSnapshot v2 prefix cache
 * entries (.cpx files), guarded by CRC32C checksums, 0700/0600 permissions,
 * O_NOFOLLOW symlink checks, flock-coordinated global LRU disk cap GC, and a
 * rolling 24-hour SSD write-wear budget ledger.
 */
#ifndef CINDER_ENGINE_PREFIX_DISK_STORE_H
#define CINDER_ENGINE_PREFIX_DISK_STORE_H

#include "backend.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cinder {

using Digest16 = std::array<uint8_t, 16>;
using Digest32 = std::array<uint8_t, 32>;

inline constexpr uint32_t kCpxMagic               = 0x31585043u; /* "CPX1" */
inline constexpr uint16_t kCpxVersion             = 1u;
inline constexpr uint16_t kCpxVersionV2           = 2u;
inline constexpr uint16_t kCpxCompressionNone     = 0u;
inline constexpr uint32_t kCpxFlagHasSecondary    = 1u << 0;
inline constexpr uint32_t kCpxFlagPortablePureKv  = 1u << 1;

struct alignas(8) CpxFileHeader {
	uint32_t magic              = kCpxMagic;
	uint16_t version            = kCpxVersion;
	uint16_t compression        = kCpxCompressionNone;
	uint32_t flags              = 0u;
	uint32_t token_count        = 0u;
	uint8_t  namespace_hash[16] = {};
	uint8_t  key_hash[16]       = {};
	uint32_t pri_seq_len        = 0u;
	uint32_t pri_mtp_seq_len    = 0u;
	uint32_t sec_seq_len        = 0u;
	uint32_t sec_mtp_seq_len    = 0u;
	uint64_t pri_payload_bytes  = 0u;
	uint32_t pri_ple_tokens     = 0u;
	uint32_t pri_mtp_h_bytes    = 0u;
	uint64_t sec_payload_bytes  = 0u;
	uint32_t sec_ple_tokens     = 0u;
	uint32_t sec_mtp_h_bytes    = 0u;
	uint32_t header_crc32c      = 0u;
	uint32_t body_crc32c        = 0u;
};
static_assert(sizeof(CpxFileHeader) == 104u, "CpxFileHeader v1 must be 104 bytes");

/* v2 extension: follows CpxFileHeader immediately; carries VLM MRoPE decode deltas. */
struct alignas(8) CpxFileHeaderV2Ext {
	int32_t  pri_mrope_delta = 0;
	int32_t  sec_mrope_delta = 0;
	uint32_t reserved[2]     = {};
};
static_assert(sizeof(CpxFileHeaderV2Ext) == 16u, "CpxFileHeaderV2Ext must be 16 bytes");

/* Incremental Castagnoli CRC32C (pass crc=0 for initial call). */
uint32_t crc32c_update(uint32_t crc, const void *data, size_t nbytes);

/* SHA-256 helpers backed by macOS CommonCrypto (zero external dependencies). */
Digest32    sha256_bytes(const void *data, size_t nbytes);
Digest16    sha256_prefix16(const void *data, size_t nbytes);
std::string hex_encode(const uint8_t *data, size_t nbytes);

/* Default persistent prefix cache directory ($CINDER_PREFIX_CACHE_DIR or ~/.cache/cinder/prefix-cache). */
std::string default_prefix_cache_dir();

struct PrefixDiskConfig {
	std::string dir;
	Digest16    namespace_hash{};
	bool        portable_pure_kv      = false;
	uint64_t    max_disk_bytes        = 0u; /* 0 = disabled */
	uint64_t    max_daily_write_bytes = 20ull * 1024ull * 1024ull * 1024ull; /* 0 = unlimited */
};

struct ColdIndexEntry {
	Digest16             key_hash{};
	std::string          filename; /* "<32-hex>.cpx" within the active namespace dir */
	std::vector<int32_t> tokens;
	bool                 has_secondary   = false;
	bool                 has_mtp_primary = false; /* primary snapshot carries MTP boundary state */
	uint64_t             file_bytes    = 0u;
	int64_t              mtime_ns      = 0;
};

struct PrefixDiskStats {
	bool     enabled            = false;
	size_t   entries            = 0u;
	uint64_t bytes              = 0u;
	uint64_t writes             = 0u;
	uint64_t bytes_written      = 0u;
	uint64_t evictions          = 0u;
	uint64_t write_budget_skips = 0u;
	uint64_t corrupt_purges     = 0u;
	uint64_t write_errors       = 0u;
};

/*
 * Thread-compatible persistent disk store; callers (PrefixCache) synchronize
 * metadata mutations while allowing unlocked disk I/O via internal atomics/flock.
 */
class PrefixDiskStore {
public:
	PrefixDiskStore() = default;
	~PrefixDiskStore() = default;

	PrefixDiskStore(const PrefixDiskStore &) = delete;
	PrefixDiskStore &operator=(const PrefixDiskStore &) = delete;

	/*
	 * Validate/create 0700 cache root + namespace directory and scan existing
	 * .cpx headers + token keys into `out_index` (never reading KV payloads).
	 * Corrupt files are unlinked automatically. Returns 0 on success or negated errno.
	 */
	int open(const PrefixDiskConfig &cfg,
		 std::vector<ColdIndexEntry> &out_index,
		 std::string *err = nullptr);

	bool is_open() const { return open_; }
	const PrefixDiskConfig &config() const { return cfg_; }

	/*
	 * Persist a snapshot entry atomically (temp file + rename) subject to the
	 * 24h wear cap and global LRU disk cap.
	 * On budget skip or oversized entry, returns 0 with `out_skipped_budget = true`
	 * (or `out_meta.file_bytes == 0` when oversized).
	 * Any files evicted from the active namespace during global GC are appended
	 * to `out_evicted_local_filenames`.
	 * `lock_timeout_ms` bounds waits on `.gc.lock` (default 2000 ms).
	 */
	int put(const std::vector<int32_t> &tokens,
		const StateSnapshot &primary,
		const StateSnapshot &secondary,
		ColdIndexEntry &out_meta,
		bool &out_skipped_budget,
		std::vector<std::string> *out_evicted_local_filenames = nullptr,
		uint32_t lock_timeout_ms = 2000u);

	/*
	 * Load and verify a .cpx file from the active namespace.
	 * Returns 0 on success (and refreshes mtime via utimensat),
	 * -ENOENT if absent (out_corrupt = false), or negative errno with
	 * out_corrupt = true after unlinking a corrupt/truncated file.
	 */
	int get(const std::string &filename,
		const std::vector<int32_t> &expected_tokens,
		StateSnapshot &out_primary,
		StateSnapshot &out_secondary,
		bool &out_corrupt);

	/* Best-effort mtime refresh for a backing .cpx file in the active namespace. */
	void touch(const std::string &filename) const;

	/* Best-effort unlink of a specific .cpx file in the active namespace. */
	void remove_file(const std::string &filename) const;

	/* Remove all .cpx files in the active namespace directory. */
	int clear_namespace(uint32_t lock_timeout_ms = 2000u);

	PrefixDiskStats stats() const;

private:
	PrefixDiskConfig cfg_{};
	std::string      root_dir_;
	std::string      ns_hex_;
	std::string      ns_dir_;
	bool             open_ = false;

	mutable std::atomic<size_t>   entries_{0u};
	mutable std::atomic<uint64_t> bytes_{0u};
	mutable std::atomic<uint64_t> writes_{0u};
	mutable std::atomic<uint64_t> bytes_written_{0u};
	mutable std::atomic<uint64_t> evictions_{0u};
	mutable std::atomic<uint64_t> write_budget_skips_{0u};
	mutable std::atomic<uint64_t> corrupt_purges_{0u};
	mutable std::atomic<uint64_t> write_errors_{0u};

	int run_global_gc_locked(const std::string &protected_path,
				 std::vector<std::string> *out_evicted_local);
};

/* Validate strict safe basename for /slots save/restore filenames:
 * 1..128 chars matching ^[A-Za-z0-9][A-Za-z0-9._-]*$ with no ".." substring. */
bool is_valid_slot_filename(std::string_view name);

/* Write `tokens` + `primary` + `secondary` snapshots atomically (0600 temp file + rename, O_NOFOLLOW,
 * rejecting symlink targets) into `full_path` with `namespace_hash` and CRC32C checksums.
 * Returns 0 on success or negated errno. */
int write_cpx_file(const std::string &full_path,
		   const Digest16 &namespace_hash,
		   bool portable_pure_kv,
		   const std::vector<int32_t> &tokens,
		   const StateSnapshot &primary,
		   const StateSnapshot &secondary,
		   uint64_t *out_bytes_written = nullptr,
		   std::string *err = nullptr);

/* Read and verify a .cpx v1/v2 file (`O_NOFOLLOW`), checking `expected_namespace_hash`, key_hash,
 * and header/body CRC32C. Populates `out_tokens`, `out_primary`, `out_secondary`.
 * Returns 0, -ENOENT (missing), -EINVAL (namespace/format mismatch), -ELOOP (symlink), or -EIO (CRC/truncation). */
int read_cpx_file(const std::string &full_path,
		  const Digest16 &expected_namespace_hash,
		  std::vector<int32_t> &out_tokens,
		  StateSnapshot &out_primary,
		  StateSnapshot &out_secondary,
		  uint64_t *out_bytes_read = nullptr,
		  std::string *err = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_PREFIX_DISK_STORE_H */
