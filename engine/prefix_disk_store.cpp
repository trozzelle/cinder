/*
 * Cinder: engine/prefix_disk_store.cpp
 *
 * Self-describing CPX1 binary persistence, hardware CRC32C, CommonCrypto SHA-256,
 * POSIX 0700/0600/O_NOFOLLOW safety, flock-coordinated global LRU GC, and a
 * rolling 24-hour SSD wear budget ledger.
 */
#include "prefix_disk_store.h"

#include <CommonCrypto/CommonDigest.h>

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <fcntl.h>
#include <limits>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cinder {

namespace {

constexpr uint32_t kWearMagic            = 0x31575043u; /* "CPW1" */
constexpr uint32_t kWearVersion          = 1u;
/* 25 hourly buckets cover [now_hour - 24 .. now_hour] inclusive so the rolling
 * window never shrinks below a full 24 hours across hour boundaries. */
constexpr size_t   kWearBuckets          = 25u;
constexpr uint32_t kMaxCpxTokenCount     = 16u * 1024u * 1024u;
constexpr uint64_t kMaxCpxFileBytes      = 64ull * 1024ull * 1024ull * 1024ull;
constexpr int64_t  kStaleTmpAgeSec       = 300;
/* macOS read()/write() fail with EINVAL when length > INT_MAX (2 GiB - 1). */
constexpr size_t   kMaxIoChunkBytes      = size_t{1} << 30; /* 1 GiB */

std::atomic<uint64_t> g_tmp_seq{0u};

struct CpxWearBucket {
	uint64_t hour_epoch = 0u;
	uint64_t bytes      = 0u;
};

struct CpxWearLedger {
	uint32_t      magic    = kWearMagic;
	uint32_t      version  = kWearVersion;
	CpxWearBucket buckets[kWearBuckets]{};
	uint32_t      crc32c   = 0u;
	uint32_t      reserved = 0u;
};
static_assert(sizeof(CpxWearLedger) == 416u, "CpxWearLedger v1 must be 416 bytes");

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

uint32_t compute_header_crc(const CpxFileHeader &hdr, const CpxFileHeaderV2Ext *ext = nullptr)
{
	uint32_t crc = crc32c_update(0u, &hdr, offsetof(CpxFileHeader, header_crc32c));
	if (ext)
		crc = crc32c_update(crc, ext, sizeof(*ext));
	return crc;
}

bool is_zero_digest16(const Digest16 &d)
{
	for (uint8_t b : d) {
		if (b != 0u)
			return false;
	}
	return true;
}

bool compute_expected_body_bytes(const CpxFileHeader &hdr, uint64_t &out_body_bytes)
{
	out_body_bytes = 0u;
	if (hdr.token_count == 0u || hdr.token_count > kMaxCpxTokenCount)
		return false;
	if (hdr.pri_payload_bytes == 0u)
		return false;

	const uint64_t tok_bytes     = static_cast<uint64_t>(hdr.token_count) * sizeof(int32_t);
	const uint64_t pri_ple_bytes = static_cast<uint64_t>(hdr.pri_ple_tokens) * sizeof(int32_t);
	const uint64_t sec_ple_bytes = static_cast<uint64_t>(hdr.sec_ple_tokens) * sizeof(int32_t);

	uint64_t total = 0u;
	const uint64_t parts[] = {
		tok_bytes,
		hdr.pri_payload_bytes,
		pri_ple_bytes,
		static_cast<uint64_t>(hdr.pri_mtp_h_bytes),
		hdr.sec_payload_bytes,
		sec_ple_bytes,
		static_cast<uint64_t>(hdr.sec_mtp_h_bytes),
	};
	for (uint64_t p : parts) {
		if (__builtin_add_overflow(total, p, &total))
			return false;
	}
	uint64_t with_hdr = 0u;
	if (__builtin_add_overflow(total, static_cast<uint64_t>(sizeof(CpxFileHeader)), &with_hdr))
		return false;
	if (with_hdr > kMaxCpxFileBytes)
		return false;

	out_body_bytes = total;
	return true;
}

bool is_hex_name_32(const char *name)
{
	if (!name)
		return false;
	for (size_t i = 0u; i < 32u; ++i) {
		const char c = name[i];
		const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
		if (!hex)
			return false;
	}
	return name[32] == '\0';
}

bool is_cpx_filename(const char *name)
{
	if (!name)
		return false;
	const size_t n = std::strlen(name);
	if (n != 36u || std::strcmp(name + 32u, ".cpx") != 0)
		return false;
	for (size_t i = 0u; i < 32u; ++i) {
		const char c = name[i];
		const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
		if (!hex)
			return false;
	}
	return true;
}

int64_t stat_mtime_ns(const struct stat &st)
{
	return static_cast<int64_t>(st.st_mtimespec.tv_sec) * 1000000000ll +
	       static_cast<int64_t>(st.st_mtimespec.tv_nsec);
}

std::string strip_trailing_slashes(std::string p)
{
	while (p.size() > 1u && p.back() == '/')
		p.pop_back();
	return p;
}

int read_all_fd(int fd, void *buf, size_t nbytes)
{
	auto *dst = static_cast<uint8_t *>(buf);
	size_t done = 0u;
	while (done < nbytes) {
		const size_t chunk = std::min(nbytes - done, kMaxIoChunkBytes);
		const ssize_t r = ::read(fd, dst + done, chunk);
		if (r < 0) {
			if (errno == EINTR)
				continue;
			return -errno;
		}
		if (r == 0)
			return -EIO;
		done += static_cast<size_t>(r);
	}
	return 0;
}

/* Reads the v1 header and, for version 2, the extension. out_hdr_bytes = on-disk header size. */
int read_cpx_header(int fd, CpxFileHeader &hdr, CpxFileHeaderV2Ext &ext, uint64_t &out_hdr_bytes)
{
	ext = CpxFileHeaderV2Ext{};
	out_hdr_bytes = sizeof(CpxFileHeader);
	if (int rc = read_all_fd(fd, &hdr, sizeof(hdr)); rc != 0)
		return rc;
	if (hdr.version == kCpxVersionV2) {
		if (int rc = read_all_fd(fd, &ext, sizeof(ext)); rc != 0)
			return rc;
		out_hdr_bytes += sizeof(ext);
	}
	return 0;
}

uint32_t compute_wear_crc(const CpxWearLedger &w)
{
	return crc32c_update(0u, &w, offsetof(CpxWearLedger, crc32c));
}

int write_all_fd(int fd, const void *buf, size_t nbytes)
{
	const auto *src = static_cast<const uint8_t *>(buf);
	size_t done = 0u;
	while (done < nbytes) {
		const size_t chunk = std::min(nbytes - done, kMaxIoChunkBytes);
		const ssize_t w = ::write(fd, src + done, chunk);
		if (w < 0) {
			if (errno == EINTR)
				continue;
			return -errno;
		}
		if (w == 0)
			return -EIO;
		done += static_cast<size_t>(w);
	}
	return 0;
}

/* Create missing intermediate ancestors (without altering permissions of existing parents). */
int mkdir_parents(const std::string &path)
{
	if (path.empty())
		return -EINVAL;
	size_t pos = (path[0] == '/') ? 1u : 0u;
	while ((pos = path.find('/', pos)) != std::string::npos) {
		const std::string sub = path.substr(0u, pos);
		if (!sub.empty()) {
			if (::mkdir(sub.c_str(), 0700) != 0 && errno != EEXIST)
				return -errno;
		}
		++pos;
	}
	return 0;
}

/* Ensure final directory exists, is not a symlink, is owned by euid, and has mode 0700. */
int ensure_private_dir(const std::string &path, std::string *err)
{
	if (int rc = mkdir_parents(path); rc != 0) {
		set_err(err, "failed to create parent directory for '" + path + "': " + std::strerror(-rc));
		return rc;
	}
	if (::mkdir(path.c_str(), 0700) != 0 && errno != EEXIST) {
		const int e = errno;
		set_err(err, "failed to create cache directory '" + path + "': " + std::strerror(e));
		return -e;
	}
	struct stat st{};
	if (::lstat(path.c_str(), &st) != 0) {
		const int e = errno;
		set_err(err, "lstat failed on '" + path + "': " + std::strerror(e));
		return -e;
	}
	if (S_ISLNK(st.st_mode)) {
		set_err(err, "cache directory '" + path + "' must not be a symlink");
		return -ELOOP;
	}
	if (!S_ISDIR(st.st_mode)) {
		set_err(err, "cache path '" + path + "' is not a directory");
		return -ENOTDIR;
	}
	if (st.st_uid != ::geteuid()) {
		set_err(err, "cache directory '" + path + "' is not owned by the current user");
		return -EACCES;
	}
	if ((st.st_mode & 0777) != 0700) {
		if (::chmod(path.c_str(), 0700) != 0) {
			const int e = errno;
			set_err(err, "chmod 0700 failed on '" + path + "': " + std::strerror(e));
			return -e;
		}
	}
	return 0;
}

/* Open a unique temporary file in `dir` with O_EXCL|O_NOFOLLOW (0600), retrying EEXIST. */
int open_unique_temp(const std::string &dir,
		     const char *prefix,
		     std::string &out_path)
{
	const pid_t pid = ::getpid();
	for (int attempt = 0; attempt < 16; ++attempt) {
		const uint64_t seq = g_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
		const std::string cand = dir + "/" + prefix + std::to_string(pid) + "." + std::to_string(seq);
		const int fd = ::open(cand.c_str(),
				      O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
				      0600);
		if (fd >= 0) {
			out_path = cand;
			return fd;
		}
		if (errno == EEXIST)
			continue;
		return -errno;
	}
	return -EEXIST;
}

class ScopedGcLock {
public:
	~ScopedGcLock() { unlock(); }

	int lock(const std::string &root_dir, uint32_t timeout_ms = 2000u)
	{
		const std::string lock_path = root_dir + "/.gc.lock";
		int fd = ::open(lock_path.c_str(),
				O_CREAT | O_RDWR | O_NOFOLLOW | O_CLOEXEC,
				0600);
		if (fd < 0 && errno == ENOENT) {
			if (ensure_private_dir(root_dir, nullptr) == 0) {
				fd = ::open(lock_path.c_str(),
					    O_CREAT | O_RDWR | O_NOFOLLOW | O_CLOEXEC,
					    0600);
			}
		}
		if (fd < 0)
			return -errno;
		struct stat st{};
		if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != ::geteuid()) {
			::close(fd);
			return -EACCES;
		}

		const auto deadline =
			std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
		useconds_t backoff_us = 1000u; /* 1 ms .. 20 ms */
		for (;;) {
			if (::flock(fd, LOCK_EX | LOCK_NB) == 0) {
				fd_ = fd;
				return 0;
			}
			const int e = errno;
			if (e == EINTR)
				continue;
			if (e != EWOULDBLOCK && e != EAGAIN) {
				::close(fd);
				return -e;
			}
			if (timeout_ms == 0u || std::chrono::steady_clock::now() >= deadline) {
				::close(fd);
				return -ETIMEDOUT;
			}
			::usleep(backoff_us);
			backoff_us = std::min<useconds_t>(backoff_us * 2u, 20000u);
		}
	}

	void unlock()
	{
		if (fd_ >= 0) {
			(void)::flock(fd_, LOCK_UN);
			::close(fd_);
			fd_ = -1;
		}
	}

private:
	int fd_ = -1;
};

uint64_t current_epoch_hour()
{
	const time_t now = std::time(nullptr);
	return (now > 0) ? (static_cast<uint64_t>(now) / 3600ull) : 0ull;
}

void load_wear_ledger_locked(const std::string &root_dir, CpxWearLedger &out)
{
	out = CpxWearLedger{};
	const std::string path = root_dir + "/.wear.bin";
	const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
	if (fd < 0)
		return;
	struct stat st{};
	if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != ::geteuid() ||
	    static_cast<uint64_t>(st.st_size) != sizeof(CpxWearLedger)) {
		::close(fd);
		return;
	}
	CpxWearLedger tmp{};
	const int rc = read_all_fd(fd, &tmp, sizeof(tmp));
	::close(fd);
	if (rc != 0 || tmp.magic != kWearMagic || tmp.version != kWearVersion ||
	    tmp.crc32c != compute_wear_crc(tmp))
		return;
	out = tmp;
}

uint64_t wear_sum_24h(const CpxWearLedger &w, uint64_t now_hour)
{
	uint64_t sum = 0u;
	for (const auto &b : w.buckets) {
		if (b.bytes == 0u)
			continue;
		if (b.hour_epoch <= now_hour && (now_hour - b.hour_epoch) < kWearBuckets) {
			if (__builtin_add_overflow(sum, b.bytes, &sum))
				return std::numeric_limits<uint64_t>::max();
		}
	}
	return sum;
}

void write_wear_ledger_atomic_locked(const std::string &root_dir, CpxWearLedger &w)
{
	w.magic    = kWearMagic;
	w.version  = kWearVersion;
	w.reserved = 0u;
	w.crc32c   = compute_wear_crc(w);

	std::string tmp_path;
	const int fd = open_unique_temp(root_dir, ".wear.tmp.", tmp_path);
	if (fd < 0)
		return;
	const int rc = write_all_fd(fd, &w, sizeof(w));
	::close(fd);
	const std::string dst_path = root_dir + "/.wear.bin";
	if (rc != 0 || ::rename(tmp_path.c_str(), dst_path.c_str()) != 0)
		(void)::unlink(tmp_path.c_str());
}

void add_wear_bytes_locked(const std::string &root_dir,
			   CpxWearLedger &w,
			   uint64_t now_hour,
			   uint64_t add_bytes)
{
	size_t target = kWearBuckets;
	size_t oldest = 0u;
	for (size_t i = 0u; i < kWearBuckets; ++i) {
		if (w.buckets[i].hour_epoch == now_hour) {
			target = i;
			break;
		}
		if (w.buckets[i].hour_epoch < w.buckets[oldest].hour_epoch)
			oldest = i;
	}
	if (target < kWearBuckets) {
		if (__builtin_add_overflow(w.buckets[target].bytes, add_bytes, &w.buckets[target].bytes))
			w.buckets[target].bytes = std::numeric_limits<uint64_t>::max();
	} else {
		w.buckets[oldest].hour_epoch = now_hour;
		w.buckets[oldest].bytes      = add_bytes;
	}
	write_wear_ledger_atomic_locked(root_dir, w);
}

void refund_wear_bytes_locked(const std::string &root_dir,
			      uint64_t reserved_hour,
			      uint64_t refund_bytes)
{
	CpxWearLedger w{};
	load_wear_ledger_locked(root_dir, w);
	for (auto &b : w.buckets) {
		if (b.hour_epoch == reserved_hour) {
			b.bytes = (b.bytes > refund_bytes) ? (b.bytes - refund_bytes) : 0u;
			write_wear_ledger_atomic_locked(root_dir, w);
			return;
		}
	}
}

bool validate_cpx_header(const CpxFileHeader &hdr,
			 const CpxFileHeaderV2Ext &ext,
			 uint64_t hdr_bytes,
			 const PrefixDiskConfig &cfg,
			 const std::string &filename,
			 uint64_t actual_file_size,
			 uint64_t &out_body_bytes)
{
	const bool portable_flag = (hdr.flags & kCpxFlagPortablePureKv) != 0u;
	if (hdr.magic != kCpxMagic ||
	    (hdr.version != kCpxVersion && hdr.version != kCpxVersionV2) ||
	    hdr.compression != kCpxCompressionNone ||
	    hdr.header_crc32c != compute_header_crc(hdr, hdr.version == kCpxVersionV2 ? &ext : nullptr) ||
	    portable_flag != cfg.portable_pure_kv ||
	    std::memcmp(hdr.namespace_hash, cfg.namespace_hash.data(), 16u) != 0 ||
	    !compute_expected_body_bytes(hdr, out_body_bytes) ||
	    actual_file_size != hdr_bytes + out_body_bytes) {
		return false;
	}
	const std::string expected_name = hex_encode(hdr.key_hash, 16u) + ".cpx";
	return filename == expected_name;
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

Digest32 sha256_bytes(const void *data, size_t nbytes)
{
	CC_SHA256_CTX ctx{};
	CC_SHA256_Init(&ctx);
	const auto *p = static_cast<const uint8_t *>(data);
	constexpr size_t kChunk = 1u << 30;
	while (nbytes > 0u) {
		const size_t n = std::min(nbytes, kChunk);
		CC_SHA256_Update(&ctx, p, static_cast<CC_LONG>(n));
		p += n;
		nbytes -= n;
	}
	Digest32 out{};
	CC_SHA256_Final(out.data(), &ctx);
	return out;
}

Digest16 sha256_prefix16(const void *data, size_t nbytes)
{
	const Digest32 full = sha256_bytes(data, nbytes);
	Digest16 out{};
	std::memcpy(out.data(), full.data(), out.size());
	return out;
}

std::string hex_encode(const uint8_t *data, size_t nbytes)
{
	static constexpr char kHex[] = "0123456789abcdef";
	std::string out;
	out.resize(nbytes * 2u);
	for (size_t i = 0u; i < nbytes; ++i) {
		out[2u * i]      = kHex[(data[i] >> 4) & 0xFu];
		out[2u * i + 1u] = kHex[data[i] & 0xFu];
	}
	return out;
}

std::string default_prefix_cache_dir()
{
	if (const char *env = std::getenv("CINDER_PREFIX_CACHE_DIR"); env && env[0] != '\0')
		return std::string(env);
	if (const char *home = std::getenv("HOME"); home && home[0] != '\0')
		return std::string(home) + "/.cache/cinder/prefix-cache";
	return "/tmp/cinder-prefix-cache";
}

int PrefixDiskStore::open(const PrefixDiskConfig &cfg,
			  std::vector<ColdIndexEntry> &out_index,
			  std::string *err)
{
	out_index.clear();
	open_ = false;
	entries_.store(0u, std::memory_order_relaxed);
	bytes_.store(0u, std::memory_order_relaxed);

	if (cfg.dir.empty() || cfg.max_disk_bytes == 0u || is_zero_digest16(cfg.namespace_hash)) {
		set_err(err, "prefix disk store disabled, empty directory, or zero namespace hash");
		return -EINVAL;
	}

	cfg_      = cfg;
	root_dir_ = strip_trailing_slashes(cfg.dir);
	ns_hex_   = hex_encode(cfg.namespace_hash.data(), cfg.namespace_hash.size());
	ns_dir_   = root_dir_ + "/" + ns_hex_;

	if (int rc = ensure_private_dir(root_dir_, err); rc != 0)
		return rc;
	if (int rc = ensure_private_dir(ns_dir_, err); rc != 0)
		return rc;

	DIR *dp = ::opendir(ns_dir_.c_str());
	if (!dp) {
		const int e = errno;
		set_err(err, "opendir failed on '" + ns_dir_ + "': " + std::strerror(e));
		return -e;
	}

	const uid_t my_uid = ::geteuid();
	uint64_t total_ns_bytes = 0u;
	struct dirent *ent = nullptr;
	while ((ent = ::readdir(dp)) != nullptr) {
		if (!is_cpx_filename(ent->d_name))
			continue;
		const std::string fname(ent->d_name);
		const std::string full = ns_dir_ + "/" + fname;
		const int fd = ::open(full.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
		if (fd < 0)
			continue;
		struct stat st{};
		if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != my_uid) {
			::close(fd);
			continue;
		}
		CpxFileHeader hdr{};
		CpxFileHeaderV2Ext ext{};
		uint64_t hdr_bytes = 0u;
		uint64_t body_bytes = 0u;
		bool valid = (read_cpx_header(fd, hdr, ext, hdr_bytes) == 0) &&
			     validate_cpx_header(hdr, ext, hdr_bytes, cfg_, fname,
						 static_cast<uint64_t>(st.st_size), body_bytes);

		std::vector<int32_t> tokens;
		if (valid) {
			tokens.resize(hdr.token_count);
			valid = (read_all_fd(fd, tokens.data(), tokens.size() * sizeof(int32_t)) == 0);
		}
		::close(fd);

		if (valid) {
			const Digest16 kh = sha256_prefix16(tokens.data(), tokens.size() * sizeof(int32_t));
			if (std::memcmp(kh.data(), hdr.key_hash, 16u) != 0)
				valid = false;
		}
		if (!valid) {
			(void)::unlink(full.c_str());
			corrupt_purges_.fetch_add(1u, std::memory_order_relaxed);
			continue;
		}

		ColdIndexEntry item;
		std::memcpy(item.key_hash.data(), hdr.key_hash, 16u);
		item.filename        = fname;
		item.tokens          = std::move(tokens);
		item.has_secondary   = (hdr.flags & kCpxFlagHasSecondary) != 0u;
		item.has_mtp_primary = hdr.pri_mtp_h_bytes != 0u;
		item.file_bytes      = static_cast<uint64_t>(st.st_size);
		item.mtime_ns        = stat_mtime_ns(st);
		total_ns_bytes += item.file_bytes;
		out_index.push_back(std::move(item));
	}
	::closedir(dp);

	entries_.store(out_index.size(), std::memory_order_relaxed);
	bytes_.store(total_ns_bytes, std::memory_order_relaxed);
	open_ = true;
	return 0;
}

int PrefixDiskStore::put(const std::vector<int32_t> &tokens,
			 const StateSnapshot &primary,
			 const StateSnapshot &secondary,
			 ColdIndexEntry &out_meta,
			 bool &out_skipped_budget,
			 std::vector<std::string> *out_evicted_local_filenames,
			 uint32_t lock_timeout_ms)
{
	out_meta = ColdIndexEntry{};
	out_skipped_budget = false;
	if (!open_ || tokens.empty() || primary.empty())
		return -EINVAL;
	if (tokens.size() > kMaxCpxTokenCount)
		return -EFBIG;
	if (primary.ple_tail_tokens.size() > UINT32_MAX ||
	    primary.mtp_boundary_h.size() > UINT32_MAX ||
	    secondary.ple_tail_tokens.size() > UINT32_MAX ||
	    secondary.mtp_boundary_h.size() > UINT32_MAX)
		return -EFBIG;

	CpxFileHeader hdr{};
	hdr.magic       = kCpxMagic;
	hdr.version     = kCpxVersion;
	hdr.compression = kCpxCompressionNone;
	hdr.flags       = (!secondary.empty() ? kCpxFlagHasSecondary : 0u) |
			  (cfg_.portable_pure_kv ? kCpxFlagPortablePureKv : 0u);
	hdr.token_count = static_cast<uint32_t>(tokens.size());
	std::memcpy(hdr.namespace_hash, cfg_.namespace_hash.data(), 16u);
	const Digest16 key_hash = sha256_prefix16(tokens.data(), tokens.size() * sizeof(int32_t));
	std::memcpy(hdr.key_hash, key_hash.data(), 16u);
	hdr.pri_seq_len       = primary.seq_len;
	hdr.pri_mtp_seq_len   = primary.mtp_seq_len;
	hdr.sec_seq_len       = secondary.seq_len;
	hdr.sec_mtp_seq_len   = secondary.mtp_seq_len;
	hdr.pri_payload_bytes = primary.payload.size();
	hdr.pri_ple_tokens    = static_cast<uint32_t>(primary.ple_tail_tokens.size());
	hdr.pri_mtp_h_bytes   = static_cast<uint32_t>(primary.mtp_boundary_h.size());
	hdr.sec_payload_bytes = secondary.payload.size();
	hdr.sec_ple_tokens    = static_cast<uint32_t>(secondary.ple_tail_tokens.size());
	hdr.sec_mtp_h_bytes   = static_cast<uint32_t>(secondary.mtp_boundary_h.size());

	const bool use_v2 = primary.mrope_delta != 0 || secondary.mrope_delta != 0;
	CpxFileHeaderV2Ext ext{};
	if (use_v2) {
		hdr.version         = kCpxVersionV2;
		ext.pri_mrope_delta = primary.mrope_delta;
		ext.sec_mrope_delta = secondary.mrope_delta;
	}
	const uint64_t hdr_bytes = sizeof(CpxFileHeader) + (use_v2 ? sizeof(CpxFileHeaderV2Ext) : 0u);

	uint64_t body_bytes = 0u;
	if (!compute_expected_body_bytes(hdr, body_bytes))
		return -EFBIG;
	const uint64_t file_bytes = hdr_bytes + body_bytes;

	/* Oversized single entry: skip without evicting valid cached entries. */
	if (file_bytes > cfg_.max_disk_bytes)
		return 0;

	/* Atomically reserve rolling 24h wear budget under .gc.lock before writing. */
	uint64_t reserved_hour = 0u;
	bool     wear_reserved = false;
	{
		ScopedGcLock lk;
		if (int lrc = lk.lock(root_dir_, lock_timeout_ms); lrc != 0) {
			write_errors_.fetch_add(1u, std::memory_order_relaxed);
			return lrc;
		}
		CpxWearLedger w{};
		load_wear_ledger_locked(root_dir_, w);
		reserved_hour = current_epoch_hour();
		if (cfg_.max_daily_write_bytes > 0u) {
			const uint64_t used_24h = wear_sum_24h(w, reserved_hour);
			uint64_t after = 0u;
			if (__builtin_add_overflow(used_24h, file_bytes, &after) ||
			    after > cfg_.max_daily_write_bytes) {
				out_skipped_budget = true;
				write_budget_skips_.fetch_add(1u, std::memory_order_relaxed);
				return 0;
			}
		}
		add_wear_bytes_locked(root_dir_, w, reserved_hour, file_bytes);
		wear_reserved = true;
	}

	auto refund_on_fail = [&]() {
		write_errors_.fetch_add(1u, std::memory_order_relaxed);
		if (!wear_reserved)
			return;
		ScopedGcLock lk;
		if (lk.lock(root_dir_, lock_timeout_ms) == 0)
			refund_wear_bytes_locked(root_dir_, reserved_hour, file_bytes);
	};

	uint32_t body_crc = 0u;
	body_crc = crc32c_update(body_crc, tokens.data(), tokens.size() * sizeof(int32_t));
	body_crc = crc32c_update(body_crc, primary.payload.data(), primary.payload.size());
	body_crc = crc32c_update(body_crc, primary.ple_tail_tokens.data(),
				 primary.ple_tail_tokens.size() * sizeof(int32_t));
	body_crc = crc32c_update(body_crc, primary.mtp_boundary_h.data(), primary.mtp_boundary_h.size());
	body_crc = crc32c_update(body_crc, secondary.payload.data(), secondary.payload.size());
	body_crc = crc32c_update(body_crc, secondary.ple_tail_tokens.data(),
				 secondary.ple_tail_tokens.size() * sizeof(int32_t));
	body_crc = crc32c_update(body_crc, secondary.mtp_boundary_h.data(), secondary.mtp_boundary_h.size());
	hdr.body_crc32c   = body_crc;
	hdr.header_crc32c = compute_header_crc(hdr, use_v2 ? &ext : nullptr);

	const std::string filename = hex_encode(key_hash.data(), key_hash.size()) + ".cpx";
	const std::string dst_path = ns_dir_ + "/" + filename;
	std::string tmp_path;
	int fd = open_unique_temp(ns_dir_, ".tmp.", tmp_path);
	if (fd == -ENOENT) {
		if (ensure_private_dir(ns_dir_, nullptr) == 0)
			fd = open_unique_temp(ns_dir_, ".tmp.", tmp_path);
	}
	if (fd < 0) {
		refund_on_fail();
		return fd;
	}

	int wrc = write_all_fd(fd, &hdr, sizeof(hdr));
	if (wrc == 0 && use_v2)
		wrc = write_all_fd(fd, &ext, sizeof(ext));
	if (wrc == 0)
		wrc = write_all_fd(fd, tokens.data(), tokens.size() * sizeof(int32_t));
	if (wrc == 0 && !primary.payload.empty())
		wrc = write_all_fd(fd, primary.payload.data(), primary.payload.size());
	if (wrc == 0 && !primary.ple_tail_tokens.empty())
		wrc = write_all_fd(fd, primary.ple_tail_tokens.data(),
				   primary.ple_tail_tokens.size() * sizeof(int32_t));
	if (wrc == 0 && !primary.mtp_boundary_h.empty())
		wrc = write_all_fd(fd, primary.mtp_boundary_h.data(), primary.mtp_boundary_h.size());
	if (wrc == 0 && !secondary.payload.empty())
		wrc = write_all_fd(fd, secondary.payload.data(), secondary.payload.size());
	if (wrc == 0 && !secondary.ple_tail_tokens.empty())
		wrc = write_all_fd(fd, secondary.ple_tail_tokens.data(),
				   secondary.ple_tail_tokens.size() * sizeof(int32_t));
	if (wrc == 0 && !secondary.mtp_boundary_h.empty())
		wrc = write_all_fd(fd, secondary.mtp_boundary_h.data(), secondary.mtp_boundary_h.size());
	if (::close(fd) != 0 && wrc == 0)
		wrc = -errno;

	if (wrc != 0) {
		(void)::unlink(tmp_path.c_str());
		refund_on_fail();
		return wrc;
	}
	if (::rename(tmp_path.c_str(), dst_path.c_str()) != 0) {
		const int e = errno;
		(void)::unlink(tmp_path.c_str());
		refund_on_fail();
		return -e;
	}

	writes_.fetch_add(1u, std::memory_order_relaxed);
	bytes_written_.fetch_add(file_bytes, std::memory_order_relaxed);

	struct stat st{};
	int64_t mtime_ns = 0;
	if (::lstat(dst_path.c_str(), &st) == 0)
		mtime_ns = stat_mtime_ns(st);

	{
		ScopedGcLock lk;
		if (lk.lock(root_dir_, lock_timeout_ms) == 0)
			(void)run_global_gc_locked(dst_path, out_evicted_local_filenames);
	}

	out_meta.key_hash        = key_hash;
	out_meta.filename        = filename;
	out_meta.tokens          = tokens;
	out_meta.has_secondary   = !secondary.empty();
	out_meta.has_mtp_primary = !primary.mtp_boundary_h.empty();
	out_meta.file_bytes      = file_bytes;
	out_meta.mtime_ns        = mtime_ns;
	return 0;
}

int PrefixDiskStore::run_global_gc_locked(const std::string &protected_path,
					  std::vector<std::string> *out_evicted_local)
{
	struct DiskEntry {
		std::string full_path;
		std::string ns_name;
		std::string filename;
		uint64_t    size     = 0u;
		int64_t     mtime_ns = 0;
	};

	std::vector<DiskEntry> all_files;
	std::vector<std::string> empty_other_ns_dirs;
	uint64_t total_bytes = 0u;
	const uid_t my_uid = ::geteuid();
	const time_t now_sec = std::time(nullptr);

	DIR *root_dp = ::opendir(root_dir_.c_str());
	if (!root_dp)
		return -errno;
	struct dirent *ns_ent = nullptr;
	while ((ns_ent = ::readdir(root_dp)) != nullptr) {
		if (std::strncmp(ns_ent->d_name, ".wear.tmp.", 10u) == 0) {
			const std::string tpath = root_dir_ + "/" + ns_ent->d_name;
			struct stat tst{};
			if (::lstat(tpath.c_str(), &tst) == 0 && S_ISREG(tst.st_mode) &&
			    tst.st_uid == my_uid && now_sec > tst.st_mtimespec.tv_sec &&
			    (now_sec - tst.st_mtimespec.tv_sec) > kStaleTmpAgeSec) {
				(void)::unlink(tpath.c_str());
			}
			continue;
		}
		if (!is_hex_name_32(ns_ent->d_name))
			continue;
		const std::string ns_name(ns_ent->d_name);
		const std::string sub_path = root_dir_ + "/" + ns_name;
		struct stat dst{};
		if (::lstat(sub_path.c_str(), &dst) != 0 || !S_ISDIR(dst.st_mode) || dst.st_uid != my_uid)
			continue;

		DIR *sub_dp = ::opendir(sub_path.c_str());
		if (!sub_dp)
			continue;
		size_t sub_count = 0u;
		struct dirent *fent = nullptr;
		while ((fent = ::readdir(sub_dp)) != nullptr) {
			if (std::strcmp(fent->d_name, ".") == 0 || std::strcmp(fent->d_name, "..") == 0)
				continue;
			const std::string fpath = sub_path + "/" + fent->d_name;
			struct stat fst{};
			if (::lstat(fpath.c_str(), &fst) != 0 || !S_ISREG(fst.st_mode) || fst.st_uid != my_uid)
				continue;
			if (std::strncmp(fent->d_name, ".tmp.", 5u) == 0) {
				if (now_sec > fst.st_mtimespec.tv_sec &&
				    (now_sec - fst.st_mtimespec.tv_sec) > kStaleTmpAgeSec) {
					(void)::unlink(fpath.c_str());
				}
				continue;
			}
			if (!is_cpx_filename(fent->d_name))
				continue;
			DiskEntry de;
			de.full_path = fpath;
			de.ns_name   = ns_name;
			de.filename  = fent->d_name;
			de.size      = static_cast<uint64_t>(fst.st_size);
			de.mtime_ns  = stat_mtime_ns(fst);
			total_bytes += de.size;
			all_files.push_back(std::move(de));
			++sub_count;
		}
		::closedir(sub_dp);
		if (sub_count == 0u && ns_name != ns_hex_ &&
		    now_sec > dst.st_mtimespec.tv_sec &&
		    (now_sec - dst.st_mtimespec.tv_sec) > kStaleTmpAgeSec)
			empty_other_ns_dirs.push_back(sub_path);
	}
	::closedir(root_dp);

	std::sort(all_files.begin(), all_files.end(), [](const DiskEntry &a, const DiskEntry &b) {
		if (a.mtime_ns != b.mtime_ns)
			return a.mtime_ns < b.mtime_ns;
		return a.full_path < b.full_path;
	});

	size_t local_entries = 0u;
	uint64_t local_bytes = 0u;
	for (const auto &de : all_files) {
		if (total_bytes > cfg_.max_disk_bytes && de.full_path != protected_path) {
			if (::unlink(de.full_path.c_str()) == 0) {
				total_bytes -= de.size;
				evictions_.fetch_add(1u, std::memory_order_relaxed);
				if (out_evicted_local && de.ns_name == ns_hex_)
					out_evicted_local->push_back(de.filename);
				continue;
			}
		}
		if (de.ns_name == ns_hex_) {
			++local_entries;
			local_bytes += de.size;
		}
	}

	for (const auto &dir : empty_other_ns_dirs)
		(void)::rmdir(dir.c_str());

	entries_.store(local_entries, std::memory_order_relaxed);
	bytes_.store(local_bytes, std::memory_order_relaxed);
	return 0;
}

int PrefixDiskStore::get(const std::string &filename,
			 const std::vector<int32_t> &expected_tokens,
			 StateSnapshot &out_primary,
			 StateSnapshot &out_secondary,
			 bool &out_corrupt)
{
	out_primary   = StateSnapshot{};
	out_secondary = StateSnapshot{};
	out_corrupt   = false;

	if (!open_ || !is_cpx_filename(filename.c_str()))
		return -EINVAL;

	const std::string full = ns_dir_ + "/" + filename;
	const int fd = ::open(full.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
	if (fd < 0)
		return -errno;

	auto fail_corrupt = [&](int rc) -> int {
		::close(fd);
		(void)::unlink(full.c_str());
		out_corrupt = true;
		corrupt_purges_.fetch_add(1u, std::memory_order_relaxed);
		return rc;
	};

	struct stat st{};
	if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != ::geteuid())
		return fail_corrupt(-EACCES);

	CpxFileHeader hdr{};
	CpxFileHeaderV2Ext ext{};
	uint64_t hdr_bytes = 0u;
	uint64_t body_bytes = 0u;
	if (read_cpx_header(fd, hdr, ext, hdr_bytes) != 0 ||
	    !validate_cpx_header(hdr, ext, hdr_bytes, cfg_, filename,
				 static_cast<uint64_t>(st.st_size), body_bytes)) {
		return fail_corrupt(-EBADMSG);
	}
	if (!expected_tokens.empty() && hdr.token_count != expected_tokens.size())
		return fail_corrupt(-EBADMSG);

	std::vector<int32_t> tokens(hdr.token_count);
	StateSnapshot pri;
	pri.seq_len     = hdr.pri_seq_len;
	pri.mtp_seq_len = hdr.pri_mtp_seq_len;
	pri.mrope_delta = ext.pri_mrope_delta;
	pri.payload.resize(static_cast<size_t>(hdr.pri_payload_bytes));
	pri.ple_tail_tokens.resize(hdr.pri_ple_tokens);
	pri.mtp_boundary_h.resize(hdr.pri_mtp_h_bytes);

	StateSnapshot sec;
	sec.seq_len     = hdr.sec_seq_len;
	sec.mtp_seq_len = hdr.sec_mtp_seq_len;
	sec.mrope_delta = ext.sec_mrope_delta;
	sec.payload.resize(static_cast<size_t>(hdr.sec_payload_bytes));
	sec.ple_tail_tokens.resize(hdr.sec_ple_tokens);
	sec.mtp_boundary_h.resize(hdr.sec_mtp_h_bytes);

	int rc = read_all_fd(fd, tokens.data(), tokens.size() * sizeof(int32_t));
	if (rc == 0 && !pri.payload.empty())
		rc = read_all_fd(fd, pri.payload.data(), pri.payload.size());
	if (rc == 0 && !pri.ple_tail_tokens.empty())
		rc = read_all_fd(fd, pri.ple_tail_tokens.data(), pri.ple_tail_tokens.size() * sizeof(int32_t));
	if (rc == 0 && !pri.mtp_boundary_h.empty())
		rc = read_all_fd(fd, pri.mtp_boundary_h.data(), pri.mtp_boundary_h.size());
	if (rc == 0 && !sec.payload.empty())
		rc = read_all_fd(fd, sec.payload.data(), sec.payload.size());
	if (rc == 0 && !sec.ple_tail_tokens.empty())
		rc = read_all_fd(fd, sec.ple_tail_tokens.data(), sec.ple_tail_tokens.size() * sizeof(int32_t));
	if (rc == 0 && !sec.mtp_boundary_h.empty())
		rc = read_all_fd(fd, sec.mtp_boundary_h.data(), sec.mtp_boundary_h.size());
	if (rc != 0)
		return fail_corrupt(-EBADMSG);

	uint32_t body_crc = 0u;
	body_crc = crc32c_update(body_crc, tokens.data(), tokens.size() * sizeof(int32_t));
	body_crc = crc32c_update(body_crc, pri.payload.data(), pri.payload.size());
	body_crc = crc32c_update(body_crc, pri.ple_tail_tokens.data(),
				 pri.ple_tail_tokens.size() * sizeof(int32_t));
	body_crc = crc32c_update(body_crc, pri.mtp_boundary_h.data(), pri.mtp_boundary_h.size());
	body_crc = crc32c_update(body_crc, sec.payload.data(), sec.payload.size());
	body_crc = crc32c_update(body_crc, sec.ple_tail_tokens.data(),
				 sec.ple_tail_tokens.size() * sizeof(int32_t));
	body_crc = crc32c_update(body_crc, sec.mtp_boundary_h.data(), sec.mtp_boundary_h.size());

	const Digest16 kh = sha256_prefix16(tokens.data(), tokens.size() * sizeof(int32_t));
	if (body_crc != hdr.body_crc32c ||
	    std::memcmp(kh.data(), hdr.key_hash, 16u) != 0 ||
	    (!expected_tokens.empty() && tokens != expected_tokens)) {
		return fail_corrupt(-EBADMSG);
	}

	::close(fd);
	/* Touch mtime for cross-process LRU ordering (best-effort). */
	(void)::utimensat(AT_FDCWD, full.c_str(), nullptr, AT_SYMLINK_NOFOLLOW);

	out_primary   = std::move(pri);
	out_secondary = std::move(sec);
	return 0;
}

void PrefixDiskStore::touch(const std::string &filename) const
{
	if (!open_ || !is_cpx_filename(filename.c_str()))
		return;
	const std::string full = ns_dir_ + "/" + filename;
	(void)::utimensat(AT_FDCWD, full.c_str(), nullptr, AT_SYMLINK_NOFOLLOW);
}

void PrefixDiskStore::remove_file(const std::string &filename) const
{
	if (!open_ || !is_cpx_filename(filename.c_str()))
		return;
	const std::string full = ns_dir_ + "/" + filename;
	(void)::unlink(full.c_str());
}

int PrefixDiskStore::clear_namespace(uint32_t lock_timeout_ms)
{
	if (!open_)
		return 0;
	ScopedGcLock lk;
	int lrc = lk.lock(root_dir_, lock_timeout_ms);
	if (lrc != 0)
		return lrc;

	DIR *dp = ::opendir(ns_dir_.c_str());
	if (!dp)
		return -errno;
	struct dirent *ent = nullptr;
	while ((ent = ::readdir(dp)) != nullptr) {
		if (!is_cpx_filename(ent->d_name) && std::strncmp(ent->d_name, ".tmp.", 5u) != 0)
			continue;
		const std::string full = ns_dir_ + "/" + ent->d_name;
		(void)::unlink(full.c_str());
	}
	::closedir(dp);
	entries_.store(0u, std::memory_order_relaxed);
	bytes_.store(0u, std::memory_order_relaxed);
	return 0;
}

PrefixDiskStats PrefixDiskStore::stats() const
{
	PrefixDiskStats s{};
	s.enabled            = open_;
	s.entries            = entries_.load(std::memory_order_relaxed);
	s.bytes              = bytes_.load(std::memory_order_relaxed);
	s.writes             = writes_.load(std::memory_order_relaxed);
	s.bytes_written      = bytes_written_.load(std::memory_order_relaxed);
	s.evictions          = evictions_.load(std::memory_order_relaxed);
	s.write_budget_skips = write_budget_skips_.load(std::memory_order_relaxed);
	s.corrupt_purges     = corrupt_purges_.load(std::memory_order_relaxed);
	s.write_errors       = write_errors_.load(std::memory_order_relaxed);
	return s;
}

} /* namespace cinder */
