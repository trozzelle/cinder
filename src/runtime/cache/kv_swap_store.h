/*
 * Cinder: engine/kv_swap_store.h
 *
 * Bounded host-RAM + opt-in ephemeral NVMe swap tier (.cswp files) for
 * mid-generation preempted slots (StateSnapshot primary + optional secondary).
 *
 * Features:
 *   - RAM-only fast path when max_disk_bytes == 0 (zero threads, zero disk I/O)
 *   - Coldest-first background spill from bounded host RAM to per-process 0700
 *     ephemeral swap directories with 0600 O_NOFOLLOW .cswp files
 *   - Castagnoli CRC32C header + body verification (corrupt files unlinked cleanly)
 *   - Rolling 24-hour SSD write-wear cap and disk space cap
 *   - Priority background async prefetch ahead of spills for next-to-resume slots
 *   - Dead-PID orphan directory sweep under advisory flock on open()
 */
#ifndef CINDER_ENGINE_KV_SWAP_STORE_H
#define CINDER_ENGINE_KV_SWAP_STORE_H

#include "backend/common/backend.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

namespace cinder
{

inline constexpr uint32_t kCswpMagic = 0x31575343u; /* "CSW1" */
inline constexpr uint16_t kCswpVersion = 1u;
inline constexpr uint32_t kCswpFlagHasSecondary = 1u << 0;

struct alignas(8) CswpFileHeader {
	uint32_t magic = kCswpMagic;
	uint16_t version = kCswpVersion;
	uint16_t reserved0 = 0u;
	uint32_t flags = 0u;
	uint32_t pri_seq_len = 0u;
	uint32_t pri_mtp_seq_len = 0u;
	int32_t pri_mrope_delta = 0;
	uint64_t pri_payload_bytes = 0u;
	uint32_t pri_ple_tokens = 0u;
	uint32_t pri_mtp_h_bytes = 0u;
	uint32_t sec_seq_len = 0u;
	uint32_t sec_mtp_seq_len = 0u;
	int32_t sec_mrope_delta = 0;
	uint32_t reserved1 = 0u;
	uint64_t sec_payload_bytes = 0u;
	uint32_t sec_ple_tokens = 0u;
	uint32_t sec_mtp_h_bytes = 0u;
	uint32_t header_crc32c = 0u;
	uint32_t body_crc32c = 0u;
};
static_assert(sizeof(CswpFileHeader) == 80u, "CswpFileHeader must be 80 bytes");

/* Default ephemeral KV swap directory ($CINDER_KV_SWAP_DIR or ~/.cache/cinder/kv-swap). */
std::string default_kv_swap_dir();

struct KvSwapConfig {
	uint64_t max_ram_bytes =
		2048ull * 1024ull * 1024ull; /* 2 GiB when disk enabled; 0 = spill immediately */
	uint64_t max_disk_bytes = 0u;        /* 0 = NVMe spill disabled (RAM-only) */
	uint64_t max_daily_write_bytes =
		40ull * 1024ull * 1024ull * 1024ull; /* 40 GiB / 24h; 0 = unlimited */
	std::string dir;                             /* empty = default_kv_swap_dir() */
};

struct KvSwapStats {
	bool disk_enabled = false;
	uint64_t ram_entries = 0u;
	uint64_t ram_bytes = 0u;
	uint64_t disk_entries = 0u;
	uint64_t disk_bytes = 0u;
	uint64_t disk_spills = 0u;
	uint64_t disk_restores = 0u;
	uint64_t disk_bytes_written = 0u;
	uint64_t disk_bytes_read = 0u;
	uint64_t prefetch_hits = 0u;
	uint64_t wear_budget_skips = 0u;
	uint64_t disk_full_skips = 0u;
	uint64_t errors = 0u;
};

class KvSwapStore
{
public:
	KvSwapStore() = default;
	~KvSwapStore();

	KvSwapStore(const KvSwapStore &) = delete;
	KvSwapStore &operator=(const KvSwapStore &) = delete;

	/*
	 * Initialize the swap store. When cfg.max_disk_bytes == 0, operates purely in
	 * host RAM without creating directories or spawning I/O threads.
	 */
	int open(const KvSwapConfig &cfg, std::string *err = nullptr);
	void close();

	bool is_open() const;
	bool disk_enabled() const;

	/*
	 * Store a preempted slot's snapshots in RAM and trigger background coldest-first
	 * NVMe spill if RAM exceeds cfg.max_ram_bytes. Returns a non-zero handle.
	 * Higher priority_rank = closer to resuming (spilled last).
	 */
	uint64_t put(StateSnapshot primary, StateSnapshot secondary, uint64_t priority_rank);

	/*
	 * Request high-priority background prefetch from NVMe back to RAM if the entry
	 * is currently OnDisk. Safe no-op for unknown/InRam/Prefetching handles.
	 */
	void prefetch(uint64_t handle);

	/*
	 * Non-destructive read of a swapped entry; keeps the RAM/disk entry and .cswp
	 * file alive until commit_take(handle) is called.
	 */
	int peek(uint64_t handle, StateSnapshot &out_primary, StateSnapshot &out_secondary);

	/* Remove a previously peeked entry and unlink its .cswp file after restore succeeds. */
	void commit_take(uint64_t handle);

	/* Explicit rollback hook when a peeked restore fails, leaving the entry intact. */
	void abort_take(uint64_t handle);

	/*
	 * Retrieve and remove the snapshots for `handle`.
	 * Returns 0 on success, -ENOENT if handle is unknown, or -EIO on corrupt/failed
	 * NVMe read (unlinking the corrupt file and erasing the handle).
	 */
	int take(uint64_t handle, StateSnapshot &out_primary, StateSnapshot &out_secondary);

	/* Cancel and free an entry in any state (safely tombstones in-flight I/O). */
	void remove(uint64_t handle);

	KvSwapStats stats() const;

	/* Exposed for unit testing session cleanup and corruption injection. */
	std::string session_dir() const;
	std::string entry_file_path_for_test(uint64_t handle) const;

private:
	enum class EntryState : uint8_t {
		InRam = 0,
		Spilling = 1,
		OnDisk = 2,
		Prefetching = 3,
		ReadingSync = 4,
	};

	struct Entry {
		uint64_t handle = 0u;
		uint64_t priority_rank = 0u;
		EntryState state = EntryState::InRam;
		bool tombstone = false;
		bool cancel_spill = false;
		std::atomic<bool> cancel_flag{false};
		bool prefetched = false;
		bool spill_perm_fail = false;
		int prefetch_err = 0;
		size_t byte_size = 0u;
		uint64_t file_bytes = 0u;
		std::string file_path;
		StateSnapshot primary;
		StateSnapshot secondary;
	};

	using SteadyClock = std::chrono::steady_clock;

	void schedule_spills_locked();
	void worker_loop();
	void run_spill_job(uint64_t handle);
	void run_prefetch_job(uint64_t handle);
	void prune_wear_log_locked(SteadyClock::time_point now);
	bool wear_budget_allows_locked(uint64_t add_bytes, SteadyClock::time_point now);
	int take_or_peek_impl(uint64_t handle, StateSnapshot &out_primary,
	                      StateSnapshot &out_secondary, bool destructive);
	int write_entry_file(const std::string &path, const StateSnapshot &primary,
	                     const StateSnapshot &secondary, const std::atomic<bool> &cancel_flag,
	                     uint64_t &out_file_bytes, uint64_t &out_bytes_written,
	                     bool &out_cancelled);
	int read_entry_file(const std::string &path, StateSnapshot &out_primary,
	                    StateSnapshot &out_secondary, uint64_t &out_file_bytes);

	mutable std::mutex mu_;
	std::condition_variable cv_;
	std::condition_variable worker_cv_;
	KvSwapConfig cfg_{};
	std::string root_dir_;
	std::string session_dir_;
	bool open_ = false;
	bool disk_enabled_ = false;
	bool stop_ = false;
	uint64_t next_handle_ = 1u;

	std::unordered_map<uint64_t, std::unique_ptr<Entry>> entries_;
	std::deque<uint64_t> prefetch_q_;
	std::deque<uint64_t> spill_q_;
	uint32_t active_spills_ = 0u;

	uint64_t ram_entries_ = 0u;
	uint64_t ram_bytes_ = 0u;
	uint64_t prefetch_bytes_ = 0u;
	uint64_t disk_entries_ = 0u;
	uint64_t disk_bytes_ = 0u;
	uint64_t disk_spills_ = 0u;
	uint64_t disk_restores_ = 0u;
	uint64_t disk_bytes_written_ = 0u;
	uint64_t disk_bytes_read_ = 0u;
	uint64_t prefetch_hits_ = 0u;
	uint64_t wear_budget_skips_ = 0u;
	uint64_t disk_full_skips_ = 0u;
	uint64_t errors_ = 0u;

	std::deque<std::pair<SteadyClock::time_point, uint64_t>> wear_log_;
	uint64_t wear_24h_bytes_ = 0u;

	std::thread io_thread_;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_KV_SWAP_STORE_H */
