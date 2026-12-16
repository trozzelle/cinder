/*
 * Cinder: engine/kv_swap_store.cpp
 *
 * Bounded host-RAM + opt-in ephemeral NVMe swap tier (.cswp files) for
 * mid-generation preempted slots.
 */
#include "kv_swap_store.h"
#include "prefix_disk_store.h"

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <limits>
#include <random>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace cinder
{

namespace
{

inline constexpr size_t kSwapIoChunkBytes = 4u * 1024u * 1024u; /* 4 MiB chunked I/O */

std::string strip_trailing_slashes(std::string s)
{
	while (s.size() > 1u && s.back() == '/')
		s.pop_back();
	return s;
}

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

int ensure_private_dir(const std::string &path, std::string *err)
{
	if (path.empty()) {
		if (err)
			*err = "kv swap directory path is empty";
		return -EINVAL;
	}
	if (int rc = mkdir_parents(path); rc != 0) {
		if (err)
			*err = "failed to create parent directory for '" + path +
			       "': " + std::strerror(-rc);
		return rc;
	}
	if (::mkdir(path.c_str(), 0700) != 0 && errno != EEXIST) {
		const int e = errno;
		if (err)
			*err = "mkdir(" + path + ") failed: " + std::strerror(e);
		return -e;
	}
	struct stat st = {};
	if (::lstat(path.c_str(), &st) != 0) {
		const int e = errno;
		if (err)
			*err = "lstat(" + path + ") failed: " + std::strerror(e);
		return -e;
	}
	if (S_ISLNK(st.st_mode)) {
		if (err)
			*err = "kv swap directory '" + path + "' must not be a symlink";
		return -ELOOP;
	}
	if (!S_ISDIR(st.st_mode)) {
		if (err)
			*err = "kv swap path '" + path + "' is not a directory";
		return -ENOTDIR;
	}
	if (st.st_uid != ::geteuid()) {
		if (err)
			*err = "kv swap directory '" + path + "' is not owned by the current user";
		return -EACCES;
	}
	if ((st.st_mode & 0777) != 0700) {
		if (::chmod(path.c_str(), 0700) != 0) {
			const int e = errno;
			if (err)
				*err = "chmod 0700 failed on '" + path + "': " + std::strerror(e);
			return -e;
		}
	}
	return 0;
}

bool parse_session_dir_pid(const char *name, pid_t &out_pid)
{
	if (!name || std::strncmp(name, "cswp-", 5u) != 0)
		return false;
	const char *p = name + 5u;
	if (*p < '0' || *p > '9')
		return false;
	char *end = nullptr;
	errno = 0;
	unsigned long val = std::strtoul(p, &end, 10);
	if (errno != 0 || !end || *end != '-' || val == 0ul ||
	    val > static_cast<unsigned long>(std::numeric_limits<pid_t>::max()))
		return false;
	out_pid = static_cast<pid_t>(val);
	return true;
}

void remove_dir_contents_and_rmdir(const std::string &dir_path)
{
	if (dir_path.empty())
		return;
	struct stat st = {};
	if (::lstat(dir_path.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) || S_ISLNK(st.st_mode))
		return;
	DIR *d = ::opendir(dir_path.c_str());
	if (!d)
		return;
	while (struct dirent *ent = ::readdir(d)) {
		if (std::strcmp(ent->d_name, ".") == 0 || std::strcmp(ent->d_name, "..") == 0)
			continue;
		const std::string child = dir_path + "/" + ent->d_name;
		(void)::unlink(child.c_str());
	}
	::closedir(d);
	(void)::rmdir(dir_path.c_str());
}

void sweep_dead_session_dirs(const std::string &root_dir)
{
	const std::string lock_path = root_dir + "/.sweep.lock";
	const int lock_fd =
		::open(lock_path.c_str(), O_CREAT | O_RDWR | O_NOFOLLOW | O_CLOEXEC, 0600);
	if (lock_fd < 0)
		return;
	if (::flock(lock_fd, LOCK_EX | LOCK_NB) != 0) {
		::close(lock_fd);
		return;
	}

	const pid_t self_pid = ::getpid();
	DIR *d = ::opendir(root_dir.c_str());
	if (d) {
		while (struct dirent *ent = ::readdir(d)) {
			pid_t pid = 0;
			if (!parse_session_dir_pid(ent->d_name, pid))
				continue;
			if (pid <= 1 || pid == self_pid)
				continue;
			if (::kill(pid, 0) == -1 && errno == ESRCH) {
				remove_dir_contents_and_rmdir(root_dir + "/" + ent->d_name);
			}
		}
		::closedir(d);
	}

	(void)::flock(lock_fd, LOCK_UN);
	::close(lock_fd);
}

int write_all_fd(int fd, const uint8_t *buf, size_t nbytes, uint32_t &crc, uint64_t &bytes_written)
{
	size_t done = 0u;
	while (done < nbytes) {
		const size_t want = std::min(nbytes - done, kSwapIoChunkBytes);
		const ssize_t w = ::write(fd, buf + done, want);
		if (w < 0) {
			if (errno == EINTR)
				continue;
			return -errno;
		}
		if (w == 0)
			return -EIO;
		crc = crc32c_update(crc, buf + done, static_cast<size_t>(w));
		done += static_cast<size_t>(w);
		bytes_written += static_cast<uint64_t>(w);
	}
	return 0;
}

int read_all_fd(int fd, uint8_t *buf, size_t nbytes, uint32_t &crc)
{
	size_t done = 0u;
	while (done < nbytes) {
		const size_t want = std::min(nbytes - done, kSwapIoChunkBytes);
		const ssize_t r = ::read(fd, buf + done, want);
		if (r < 0) {
			if (errno == EINTR)
				continue;
			return -errno;
		}
		if (r == 0)
			return -EIO;
		crc = crc32c_update(crc, buf + done, static_cast<size_t>(r));
		done += static_cast<size_t>(r);
	}
	return 0;
}

int pwrite_all_fd(int fd, const uint8_t *buf, size_t nbytes, off_t off, uint64_t &bytes_written)
{
	size_t done = 0u;
	while (done < nbytes) {
		const ssize_t w =
			::pwrite(fd, buf + done, nbytes - done, off + static_cast<off_t>(done));
		if (w < 0) {
			if (errno == EINTR)
				continue;
			return -errno;
		}
		if (w == 0)
			return -EIO;
		done += static_cast<size_t>(w);
		bytes_written += static_cast<uint64_t>(w);
	}
	return 0;
}

bool snapshot_has_secondary(const StateSnapshot &secondary)
{
	return secondary.byte_size() > 0u || secondary.seq_len != 0u ||
	       secondary.mtp_seq_len != 0u || secondary.mrope_delta != 0;
}

size_t snapshot_pair_bytes(const StateSnapshot &primary, const StateSnapshot &secondary)
{
	return primary.byte_size() + secondary.byte_size();
}

} /* anonymous namespace */

std::string default_kv_swap_dir()
{
	if (const char *env = std::getenv("CINDER_KV_SWAP_DIR"); env && env[0] != '\0')
		return strip_trailing_slashes(env);
	if (const char *home = std::getenv("HOME"); home && home[0] != '\0')
		return strip_trailing_slashes(home) + "/.cache/cinder/kv-swap";
	return "/tmp/cinder-kv-swap";
}

KvSwapStore::~KvSwapStore()
{
	close();
}

int KvSwapStore::open(const KvSwapConfig &cfg, std::string *err)
{
	close();

	std::lock_guard<std::mutex> lk(mu_);
	cfg_ = cfg;

	if (cfg_.max_disk_bytes == 0u) {
		open_ = true;
		disk_enabled_ = false;
		stop_ = false;
		return 0;
	}

	root_dir_ = strip_trailing_slashes(cfg_.dir.empty() ? default_kv_swap_dir() : cfg_.dir);
	int rc = ensure_private_dir(root_dir_, err);
	if (rc != 0)
		return rc;

	sweep_dead_session_dirs(root_dir_);

	std::random_device rd;
	const uint64_t nonce = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
	char sbuf[96];
	std::snprintf(sbuf, sizeof(sbuf), "cswp-%lld-%016llx", static_cast<long long>(::getpid()),
	              static_cast<unsigned long long>(nonce));
	session_dir_ = root_dir_ + "/" + sbuf;
	if (::mkdir(session_dir_.c_str(), 0700) != 0) {
		const int e = errno;
		if (err)
			*err = "mkdir(" + session_dir_ + ") failed: " + std::strerror(e);
		session_dir_.clear();
		return -e;
	}
	struct stat st = {};
	if (::lstat(session_dir_.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) ||
	    S_ISLNK(st.st_mode)) {
		if (err)
			*err = "kv swap session directory validation failed";
		session_dir_.clear();
		return -ELOOP;
	}

	open_ = true;
	disk_enabled_ = true;
	stop_ = false;
	io_thread_ = std::thread([this]() { worker_loop(); });
	return 0;
}

void KvSwapStore::close()
{
	std::thread worker_to_join;
	std::string dir_to_clean;
	{
		std::lock_guard<std::mutex> lk(mu_);
		if (!open_)
			return;
		stop_ = true;
		for (auto &kv : entries_) {
			kv.second->tombstone = true;
			kv.second->cancel_spill = true;
		}
		prefetch_q_.clear();
		spill_q_.clear();
		worker_to_join = std::move(io_thread_);
		dir_to_clean = std::move(session_dir_);
	}
	worker_cv_.notify_all();
	cv_.notify_all();

	if (worker_to_join.joinable())
		worker_to_join.join();

	if (!dir_to_clean.empty())
		remove_dir_contents_and_rmdir(dir_to_clean);

	std::lock_guard<std::mutex> lk(mu_);
	entries_.clear();
	ram_entries_ = 0u;
	ram_bytes_ = 0u;
	prefetch_bytes_ = 0u;
	disk_entries_ = 0u;
	disk_bytes_ = 0u;
	active_spills_ = 0u;
	open_ = false;
	disk_enabled_ = false;
	stop_ = false;
	root_dir_.clear();
	wear_log_.clear();
	wear_24h_bytes_ = 0u;
}

bool KvSwapStore::is_open() const
{
	std::lock_guard<std::mutex> lk(mu_);
	return open_;
}

bool KvSwapStore::disk_enabled() const
{
	std::lock_guard<std::mutex> lk(mu_);
	return open_ && disk_enabled_;
}

std::string KvSwapStore::session_dir() const
{
	std::lock_guard<std::mutex> lk(mu_);
	return session_dir_;
}

std::string KvSwapStore::entry_file_path_for_test(uint64_t handle) const
{
	std::lock_guard<std::mutex> lk(mu_);
	auto it = entries_.find(handle);
	if (it == entries_.end())
		return {};
	return it->second->file_path;
}

void KvSwapStore::prune_wear_log_locked(SteadyClock::time_point now)
{
	const auto window = std::chrono::hours(24);
	while (!wear_log_.empty() && (now - wear_log_.front().first) >= window) {
		const uint64_t b = wear_log_.front().second;
		wear_24h_bytes_ = (wear_24h_bytes_ > b) ? (wear_24h_bytes_ - b) : 0u;
		wear_log_.pop_front();
	}
}

bool KvSwapStore::wear_budget_allows_locked(uint64_t add_bytes, SteadyClock::time_point now)
{
	if (cfg_.max_daily_write_bytes == 0u)
		return true;
	prune_wear_log_locked(now);
	return wear_24h_bytes_ <= cfg_.max_daily_write_bytes &&
	       add_bytes <= (cfg_.max_daily_write_bytes - wear_24h_bytes_);
}

void KvSwapStore::schedule_spills_locked()
{
	if (!disk_enabled_ || stop_)
		return;

	uint64_t projected_ram = ram_bytes_ + prefetch_bytes_;
	for (const auto &kv : entries_) {
		if (kv.second->state == EntryState::Spilling && !kv.second->tombstone &&
		    !kv.second->cancel_spill)
			projected_ram = (projected_ram > kv.second->byte_size)
			                        ? (projected_ram - kv.second->byte_size)
			                        : 0u;
	}
	if (projected_ram <= cfg_.max_ram_bytes)
		return;

	std::vector<Entry *> candidates;
	candidates.reserve(entries_.size());
	for (auto &kv : entries_) {
		Entry *e = kv.second.get();
		if (e->state == EntryState::InRam && !e->tombstone && !e->spill_perm_fail &&
		    !e->prefetched && e->byte_size > 0u)
			candidates.push_back(e);
	}
	/* Lowest priority_rank is coldest (furthest from resuming) -> spill first. */
	std::sort(candidates.begin(), candidates.end(), [](const Entry *a, const Entry *b) {
		if (a->priority_rank != b->priority_rank)
			return a->priority_rank < b->priority_rank;
		return a->handle < b->handle;
	});

	uint64_t projected_disk = disk_bytes_;
	uint64_t projected_wear = 0u;
	for (const auto &kv : entries_) {
		if (kv.second->state == EntryState::Spilling && !kv.second->tombstone &&
		    !kv.second->cancel_spill) {
			const uint64_t est = sizeof(CswpFileHeader) +
			                     static_cast<uint64_t>(kv.second->byte_size);
			projected_disk += est;
			projected_wear += est;
		}
	}

	const auto now = SteadyClock::now();
	bool enqueued = false;
	for (Entry *e : candidates) {
		if (projected_ram <= cfg_.max_ram_bytes)
			break;
		const uint64_t est_file_bytes =
			sizeof(CswpFileHeader) + static_cast<uint64_t>(e->byte_size);
		if (projected_disk + est_file_bytes > cfg_.max_disk_bytes) {
			disk_full_skips_++;
			continue;
		}
		if (!wear_budget_allows_locked(projected_wear + est_file_bytes, now)) {
			wear_budget_skips_++;
			continue;
		}
		e->state = EntryState::Spilling;
		e->cancel_spill = false;
		active_spills_++;
		spill_q_.push_back(e->handle);
		projected_ram =
			(projected_ram > e->byte_size) ? (projected_ram - e->byte_size) : 0u;
		projected_disk += est_file_bytes;
		projected_wear += est_file_bytes;
		enqueued = true;
	}
	if (enqueued)
		worker_cv_.notify_one();
}

uint64_t KvSwapStore::put(StateSnapshot primary, StateSnapshot secondary, uint64_t priority_rank)
{
	std::unique_lock<std::mutex> lk(mu_);
	if (!open_) {
		open_ = true;
		disk_enabled_ = false;
	}

	auto e = std::make_unique<Entry>();
	e->handle = next_handle_++;
	e->priority_rank = priority_rank;
	e->state = EntryState::InRam;
	e->byte_size = snapshot_pair_bytes(primary, secondary);
	e->primary = std::move(primary);
	e->secondary = std::move(secondary);

	const uint64_t handle = e->handle;
	ram_entries_++;
	ram_bytes_ += e->byte_size;
	entries_.emplace(handle, std::move(e));

	schedule_spills_locked();

	/* Soft backpressure when RAM exceeds 2x cap while spills are actively draining to disk. */
	if (disk_enabled_ && cfg_.max_ram_bytes > 0u) {
		const uint64_t hi_water =
			(cfg_.max_ram_bytes <= std::numeric_limits<uint64_t>::max() / 2u)
				? (cfg_.max_ram_bytes * 2u)
				: std::numeric_limits<uint64_t>::max();
		while (!stop_ && ram_bytes_ > hi_water && active_spills_ > 0u) {
			cv_.wait(lk);
		}
	}
	return handle;
}

void KvSwapStore::prefetch(uint64_t handle)
{
	if (handle == 0u)
		return;
	std::lock_guard<std::mutex> lk(mu_);
	if (!open_ || !disk_enabled_ || stop_)
		return;
	auto it = entries_.find(handle);
	if (it == entries_.end())
		return;
	Entry &e = *it->second;
	if (e.tombstone || e.state != EntryState::OnDisk)
		return;
	/* Account for both resident RAM and already-queued in-flight prefetches. */
	const uint64_t committed_ram = ram_bytes_ + prefetch_bytes_;
	if (cfg_.max_ram_bytes > 0u && committed_ram > 0u &&
	    (committed_ram + e.byte_size) > cfg_.max_ram_bytes)
		return;
	e.state = EntryState::Prefetching;
	e.prefetch_err = 0;
	prefetch_bytes_ += e.byte_size;
	prefetch_q_.push_back(handle);
	worker_cv_.notify_one();
}

int KvSwapStore::take(uint64_t handle, StateSnapshot &out_primary, StateSnapshot &out_secondary)
{
	out_primary = StateSnapshot{};
	out_secondary = StateSnapshot{};
	if (handle == 0u)
		return -ENOENT;

	std::string sync_path;
	uint64_t sync_file_bytes = 0u;

	{
		std::unique_lock<std::mutex> lk(mu_);
		auto it = entries_.find(handle);
		if (it == entries_.end() || it->second->tombstone)
			return -ENOENT;

		for (;;) {
			it = entries_.find(handle);
			if (it == entries_.end() || it->second->tombstone)
				return -ENOENT;
			Entry &e = *it->second;

			if (e.state == EntryState::Spilling) {
				e.cancel_spill = true;
				cv_.wait(lk);
				continue;
			}
			if (e.state == EntryState::Prefetching ||
			    e.state == EntryState::ReadingSync) {
				cv_.wait(lk);
				continue;
			}
			if (e.state == EntryState::InRam) {
				const int err = e.prefetch_err;
				const bool was_prefetched = e.prefetched;
				const size_t sz = e.byte_size;
				if (ram_entries_ > 0u)
					ram_entries_--;
				ram_bytes_ = (ram_bytes_ > sz) ? (ram_bytes_ - sz) : 0u;
				if (err != 0) {
					entries_.erase(it);
					cv_.notify_all();
					return err;
				}
				if (was_prefetched)
					prefetch_hits_++;
				out_primary = std::move(e.primary);
				out_secondary = std::move(e.secondary);
				entries_.erase(it);
				cv_.notify_all();
				return 0;
			}
			/* EntryState::OnDisk -> mark ReadingSync so -ENOMEM preserves OnDisk cleanly. */
			e.state = EntryState::ReadingSync;
			sync_path = e.file_path;
			sync_file_bytes = e.file_bytes;
			break;
		}
	}

	uint64_t read_bytes = 0u;
	const int rc = read_entry_file(sync_path, out_primary, out_secondary, read_bytes);

	std::string unlink_path;
	int final_rc = rc;
	{
		std::lock_guard<std::mutex> lk(mu_);
		auto it = entries_.find(handle);
		if (it == entries_.end()) {
			unlink_path = sync_path;
			out_primary = StateSnapshot{};
			out_secondary = StateSnapshot{};
			final_rc = -ENOENT;
		} else {
			Entry &e = *it->second;
			if (e.tombstone) {
				if (disk_entries_ > 0u)
					disk_entries_--;
				disk_bytes_ = (disk_bytes_ > sync_file_bytes)
				                      ? (disk_bytes_ - sync_file_bytes)
				                      : 0u;
				unlink_path = sync_path;
				entries_.erase(it);
				out_primary = StateSnapshot{};
				out_secondary = StateSnapshot{};
				schedule_spills_locked();
				final_rc = -ENOENT;
			} else if (rc == -ENOMEM) {
				/* Transient host OOM: keep valid .cswp OnDisk for retry. */
				e.state = EntryState::OnDisk;
				errors_++;
				out_primary = StateSnapshot{};
				out_secondary = StateSnapshot{};
				final_rc = -ENOMEM;
			} else {
				if (disk_entries_ > 0u)
					disk_entries_--;
				disk_bytes_ = (disk_bytes_ > sync_file_bytes)
				                      ? (disk_bytes_ - sync_file_bytes)
				                      : 0u;
				unlink_path = sync_path;
				entries_.erase(it);
				if (rc == 0) {
					disk_restores_++;
					disk_bytes_read_ += read_bytes;
				} else {
					errors_++;
					out_primary = StateSnapshot{};
					out_secondary = StateSnapshot{};
				}
				schedule_spills_locked();
			}
		}
		cv_.notify_all();
	}

	if (!unlink_path.empty())
		(void)::unlink(unlink_path.c_str());
	return final_rc;
}

void KvSwapStore::remove(uint64_t handle)
{
	if (handle == 0u)
		return;
	std::string unlink_path;
	{
		std::lock_guard<std::mutex> lk(mu_);
		auto it = entries_.find(handle);
		if (it == entries_.end())
			return;
		Entry &e = *it->second;
		if (e.state == EntryState::Spilling || e.state == EntryState::Prefetching ||
		    e.state == EntryState::ReadingSync) {
			e.tombstone = true;
			e.cancel_spill = true;
			return;
		}
		if (e.state == EntryState::InRam) {
			if (ram_entries_ > 0u)
				ram_entries_--;
			ram_bytes_ = (ram_bytes_ > e.byte_size) ? (ram_bytes_ - e.byte_size) : 0u;
			entries_.erase(it);
			cv_.notify_all();
		} else if (e.state == EntryState::OnDisk) {
			if (disk_entries_ > 0u)
				disk_entries_--;
			disk_bytes_ =
				(disk_bytes_ > e.file_bytes) ? (disk_bytes_ - e.file_bytes) : 0u;
			unlink_path = std::move(e.file_path);
			entries_.erase(it);
			schedule_spills_locked();
			cv_.notify_all();
		}
	}
	if (!unlink_path.empty())
		(void)::unlink(unlink_path.c_str());
}

KvSwapStats KvSwapStore::stats() const
{
	std::lock_guard<std::mutex> lk(mu_);
	KvSwapStats s{};
	s.disk_enabled = open_ && disk_enabled_;
	s.ram_entries = ram_entries_;
	s.ram_bytes = ram_bytes_;
	s.disk_entries = disk_entries_;
	s.disk_bytes = disk_bytes_;
	s.disk_spills = disk_spills_;
	s.disk_restores = disk_restores_;
	s.disk_bytes_written = disk_bytes_written_;
	s.disk_bytes_read = disk_bytes_read_;
	s.prefetch_hits = prefetch_hits_;
	s.wear_budget_skips = wear_budget_skips_;
	s.disk_full_skips = disk_full_skips_;
	s.errors = errors_;
	return s;
}

void KvSwapStore::worker_loop()
{
	for (;;) {
		uint64_t handle = 0u;
		bool is_prefetch = false;
		{
			std::unique_lock<std::mutex> lk(mu_);
			worker_cv_.wait(lk, [&]() {
				return stop_ || !prefetch_q_.empty() || !spill_q_.empty();
			});
			if (stop_)
				return;
			if (!prefetch_q_.empty()) {
				handle = prefetch_q_.front();
				prefetch_q_.pop_front();
				is_prefetch = true;
			} else if (!spill_q_.empty()) {
				handle = spill_q_.front();
				spill_q_.pop_front();
				is_prefetch = false;
			} else {
				continue;
			}
		}

		if (is_prefetch)
			run_prefetch_job(handle);
		else
			run_spill_job(handle);
	}
}

int KvSwapStore::write_entry_file(const std::string &path, const StateSnapshot &primary,
                                  const StateSnapshot &secondary, uint64_t handle,
                                  uint64_t &out_file_bytes, uint64_t &out_bytes_written,
                                  bool &out_cancelled)
{
	out_file_bytes = 0u;
	out_bytes_written = 0u;
	out_cancelled = false;

	const bool has_sec = snapshot_has_secondary(secondary);
	if (primary.ple_tail_tokens.size() > std::numeric_limits<uint32_t>::max() ||
	    primary.mtp_boundary_h.size() > std::numeric_limits<uint32_t>::max() ||
	    (has_sec && (secondary.ple_tail_tokens.size() > std::numeric_limits<uint32_t>::max() ||
	                 secondary.mtp_boundary_h.size() > std::numeric_limits<uint32_t>::max()))) {
		return -EFBIG;
	}

	const int fd =
		::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
	if (fd < 0)
		return -errno;

	auto is_cancelled = [&]() -> bool {
		std::lock_guard<std::mutex> lk(mu_);
		if (stop_)
			return true;
		auto it = entries_.find(handle);
		return it == entries_.end() || it->second->tombstone || it->second->cancel_spill;
	};

	CswpFileHeader hdr{};
	hdr.magic = kCswpMagic;
	hdr.version = kCswpVersion;
	hdr.flags = has_sec ? kCswpFlagHasSecondary : 0u;
	hdr.pri_seq_len = primary.seq_len;
	hdr.pri_mtp_seq_len = primary.mtp_seq_len;
	hdr.pri_mrope_delta = primary.mrope_delta;
	hdr.pri_payload_bytes = static_cast<uint64_t>(primary.payload.size());
	hdr.pri_ple_tokens = static_cast<uint32_t>(primary.ple_tail_tokens.size());
	hdr.pri_mtp_h_bytes = static_cast<uint32_t>(primary.mtp_boundary_h.size());
	if (has_sec) {
		hdr.sec_seq_len = secondary.seq_len;
		hdr.sec_mtp_seq_len = secondary.mtp_seq_len;
		hdr.sec_mrope_delta = secondary.mrope_delta;
		hdr.sec_payload_bytes = static_cast<uint64_t>(secondary.payload.size());
		hdr.sec_ple_tokens = static_cast<uint32_t>(secondary.ple_tail_tokens.size());
		hdr.sec_mtp_h_bytes = static_cast<uint32_t>(secondary.mtp_boundary_h.size());
	}

	/* Reserve space for the 80-byte header first (overwritten via pwrite once body_crc32c is known). */
	uint32_t dummy_crc = 0u;
	int rc = write_all_fd(fd, reinterpret_cast<const uint8_t *>(&hdr), sizeof(hdr), dummy_crc,
	                      out_bytes_written);

	uint32_t body_crc = 0u;
	auto write_blob_chunked = [&](const uint8_t *data, size_t nbytes) -> int {
		size_t off = 0u;
		while (off < nbytes) {
			if (is_cancelled()) {
				out_cancelled = true;
				return -ECANCELED;
			}
			const size_t chunk = std::min(nbytes - off, kSwapIoChunkBytes);
			int wrc = write_all_fd(fd, data + off, chunk, body_crc, out_bytes_written);
			if (wrc != 0)
				return wrc;
			off += chunk;
		}
		return 0;
	};

	if (rc == 0 && !primary.payload.empty())
		rc = write_blob_chunked(primary.payload.data(), primary.payload.size());
	if (rc == 0 && !primary.ple_tail_tokens.empty())
		rc = write_blob_chunked(
			reinterpret_cast<const uint8_t *>(primary.ple_tail_tokens.data()),
			primary.ple_tail_tokens.size() * sizeof(int32_t));
	if (rc == 0 && !primary.mtp_boundary_h.empty())
		rc = write_blob_chunked(primary.mtp_boundary_h.data(),
		                        primary.mtp_boundary_h.size());

	if (rc == 0 && has_sec) {
		if (!secondary.payload.empty())
			rc = write_blob_chunked(secondary.payload.data(), secondary.payload.size());
		if (rc == 0 && !secondary.ple_tail_tokens.empty())
			rc = write_blob_chunked(
				reinterpret_cast<const uint8_t *>(secondary.ple_tail_tokens.data()),
				secondary.ple_tail_tokens.size() * sizeof(int32_t));
		if (rc == 0 && !secondary.mtp_boundary_h.empty())
			rc = write_blob_chunked(secondary.mtp_boundary_h.data(),
			                        secondary.mtp_boundary_h.size());
	}

	if (rc == 0) {
		hdr.body_crc32c = body_crc;
		hdr.header_crc32c =
			crc32c_update(0u, &hdr, offsetof(CswpFileHeader, header_crc32c));
		rc = pwrite_all_fd(fd, reinterpret_cast<const uint8_t *>(&hdr), sizeof(hdr), 0,
		                   out_bytes_written);
	}

	::close(fd);
	if (rc != 0) {
		(void)::unlink(path.c_str());
		return rc;
	}

	out_file_bytes = sizeof(CswpFileHeader) +
	                 static_cast<uint64_t>(snapshot_pair_bytes(primary, secondary));
	return 0;
}

int KvSwapStore::read_entry_file(const std::string &path, StateSnapshot &out_primary,
                                 StateSnapshot &out_secondary, uint64_t &out_file_bytes)
{
	out_primary = StateSnapshot{};
	out_secondary = StateSnapshot{};
	out_file_bytes = 0u;

	const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
	if (fd < 0)
		return -EIO;

	struct stat st = {};
	if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
	    static_cast<uint64_t>(st.st_size) < sizeof(CswpFileHeader)) {
		::close(fd);
		return -EIO;
	}

	CswpFileHeader hdr{};
	uint32_t hdr_read_crc = 0u;
	if (read_all_fd(fd, reinterpret_cast<uint8_t *>(&hdr), sizeof(hdr), hdr_read_crc) != 0) {
		::close(fd);
		return -EIO;
	}
	if (hdr.magic != kCswpMagic || hdr.version != kCswpVersion) {
		::close(fd);
		return -EIO;
	}
	const uint32_t expect_hcrc =
		crc32c_update(0u, &hdr, offsetof(CswpFileHeader, header_crc32c));
	if (expect_hcrc != hdr.header_crc32c) {
		::close(fd);
		return -EIO;
	}

	const bool has_sec = (hdr.flags & kCswpFlagHasSecondary) != 0u;
	uint64_t expected_size = sizeof(CswpFileHeader);
	auto add_u64 = [&](uint64_t v) -> bool {
		if (v > std::numeric_limits<uint64_t>::max() - expected_size)
			return false;
		expected_size += v;
		return true;
	};
	if (!add_u64(hdr.pri_payload_bytes) ||
	    !add_u64(static_cast<uint64_t>(hdr.pri_ple_tokens) * sizeof(int32_t)) ||
	    !add_u64(hdr.pri_mtp_h_bytes)) {
		::close(fd);
		return -EIO;
	}
	if (has_sec) {
		if (!add_u64(hdr.sec_payload_bytes) ||
		    !add_u64(static_cast<uint64_t>(hdr.sec_ple_tokens) * sizeof(int32_t)) ||
		    !add_u64(hdr.sec_mtp_h_bytes)) {
			::close(fd);
			return -EIO;
		}
	}
	if (expected_size != static_cast<uint64_t>(st.st_size)) {
		::close(fd);
		return -EIO;
	}

	uint32_t body_crc = 0u;
	try {
		out_primary.seq_len = hdr.pri_seq_len;
		out_primary.mtp_seq_len = hdr.pri_mtp_seq_len;
		out_primary.mrope_delta = hdr.pri_mrope_delta;
		out_primary.payload.resize(static_cast<size_t>(hdr.pri_payload_bytes));
		out_primary.ple_tail_tokens.resize(hdr.pri_ple_tokens);
		out_primary.mtp_boundary_h.resize(hdr.pri_mtp_h_bytes);

		if (!out_primary.payload.empty() &&
		    read_all_fd(fd, out_primary.payload.data(), out_primary.payload.size(),
		                body_crc) != 0) {
			::close(fd);
			return -EIO;
		}
		if (!out_primary.ple_tail_tokens.empty() &&
		    read_all_fd(fd, reinterpret_cast<uint8_t *>(out_primary.ple_tail_tokens.data()),
		                out_primary.ple_tail_tokens.size() * sizeof(int32_t),
		                body_crc) != 0) {
			::close(fd);
			return -EIO;
		}
		if (!out_primary.mtp_boundary_h.empty() &&
		    read_all_fd(fd, out_primary.mtp_boundary_h.data(),
		                out_primary.mtp_boundary_h.size(), body_crc) != 0) {
			::close(fd);
			return -EIO;
		}

		if (has_sec) {
			out_secondary.seq_len = hdr.sec_seq_len;
			out_secondary.mtp_seq_len = hdr.sec_mtp_seq_len;
			out_secondary.mrope_delta = hdr.sec_mrope_delta;
			out_secondary.payload.resize(static_cast<size_t>(hdr.sec_payload_bytes));
			out_secondary.ple_tail_tokens.resize(hdr.sec_ple_tokens);
			out_secondary.mtp_boundary_h.resize(hdr.sec_mtp_h_bytes);

			if (!out_secondary.payload.empty() &&
			    read_all_fd(fd, out_secondary.payload.data(),
			                out_secondary.payload.size(), body_crc) != 0) {
				::close(fd);
				return -EIO;
			}
			if (!out_secondary.ple_tail_tokens.empty() &&
			    read_all_fd(fd,
			                reinterpret_cast<uint8_t *>(
						out_secondary.ple_tail_tokens.data()),
			                out_secondary.ple_tail_tokens.size() * sizeof(int32_t),
			                body_crc) != 0) {
				::close(fd);
				return -EIO;
			}
			if (!out_secondary.mtp_boundary_h.empty() &&
			    read_all_fd(fd, out_secondary.mtp_boundary_h.data(),
			                out_secondary.mtp_boundary_h.size(), body_crc) != 0) {
				::close(fd);
				return -EIO;
			}
		}
	} catch (const std::bad_alloc &) {
		::close(fd);
		return -ENOMEM;
	}

	::close(fd);
	if (body_crc != hdr.body_crc32c)
		return -EIO;

	out_file_bytes = expected_size;
	return 0;
}

void KvSwapStore::run_spill_job(uint64_t handle)
{
	std::string path;
	const StateSnapshot *pri_ptr = nullptr;
	const StateSnapshot *sec_ptr = nullptr;
	size_t entry_bytes = 0u;

	{
		std::lock_guard<std::mutex> lk(mu_);
		auto it = entries_.find(handle);
		if (it == entries_.end()) {
			if (active_spills_ > 0u)
				active_spills_--;
			cv_.notify_all();
			return;
		}
		Entry &e = *it->second;
		if (e.tombstone) {
			if (ram_entries_ > 0u)
				ram_entries_--;
			ram_bytes_ = (ram_bytes_ > e.byte_size) ? (ram_bytes_ - e.byte_size) : 0u;
			entries_.erase(it);
			if (active_spills_ > 0u)
				active_spills_--;
			cv_.notify_all();
			return;
		}
		if (e.cancel_spill || stop_) {
			e.state = EntryState::InRam;
			e.cancel_spill = false;
			if (active_spills_ > 0u)
				active_spills_--;
			cv_.notify_all();
			return;
		}
		/* Safe to read e.primary / e.secondary unlocked while state == Spilling:
		 * take()/remove() never mutate or erase a Spilling entry until worker finishes. */
		path = session_dir_ + "/" + std::to_string(handle) + ".cswp";
		pri_ptr = &e.primary;
		sec_ptr = &e.secondary;
		entry_bytes = e.byte_size;
	}

	uint64_t file_bytes = 0u;
	uint64_t bytes_written = 0u;
	bool cancelled = false;
	const int rc = write_entry_file(path, *pri_ptr, *sec_ptr, handle, file_bytes, bytes_written,
	                                cancelled);

	std::string unlink_after;
	{
		std::lock_guard<std::mutex> lk(mu_);
		if (active_spills_ > 0u)
			active_spills_--;
		/* Always charge physical SSD bytes written (even on cancellation or late failure). */
		if (bytes_written > 0u) {
			disk_bytes_written_ += bytes_written;
			const auto now = SteadyClock::now();
			prune_wear_log_locked(now);
			wear_log_.emplace_back(now, bytes_written);
			wear_24h_bytes_ += bytes_written;
		}

		auto it = entries_.find(handle);
		if (it == entries_.end()) {
			if (rc == 0)
				unlink_after = path;
			cv_.notify_all();
		} else {
			Entry &e = *it->second;
			if (e.tombstone) {
				if (ram_entries_ > 0u)
					ram_entries_--;
				ram_bytes_ = (ram_bytes_ > entry_bytes) ? (ram_bytes_ - entry_bytes)
				                                        : 0u;
				if (rc == 0)
					unlink_after = path;
				entries_.erase(it);
			} else if (rc == 0 && !e.cancel_spill && !stop_) {
				/* Release RAM vectors now that .cswp is safely on disk. */
				e.primary = StateSnapshot{};
				e.secondary = StateSnapshot{};
				e.file_path = path;
				e.file_bytes = file_bytes;
				e.state = EntryState::OnDisk;
				if (ram_entries_ > 0u)
					ram_entries_--;
				ram_bytes_ = (ram_bytes_ > entry_bytes) ? (ram_bytes_ - entry_bytes)
				                                        : 0u;
				disk_entries_++;
				disk_bytes_ += file_bytes;
				disk_spills_++;
			} else {
				/* Cancelled or write error -> keep entry safely InRam. */
				if (rc == 0)
					unlink_after = path;
				else if (!cancelled && rc != -ECANCELED) {
					if (rc == -ENOSPC)
						disk_full_skips_++;
					else {
						errors_++;
						if (rc == -EFBIG)
							e.spill_perm_fail = true;
					}
				}
				e.state = EntryState::InRam;
				e.cancel_spill = false;
			}
			cv_.notify_all();
		}
	}

	if (!unlink_after.empty())
		(void)::unlink(unlink_after.c_str());
}

void KvSwapStore::run_prefetch_job(uint64_t handle)
{
	std::string path;
	uint64_t old_file_bytes = 0u;
	size_t entry_bytes = 0u;

	{
		std::lock_guard<std::mutex> lk(mu_);
		auto it = entries_.find(handle);
		if (it == entries_.end())
			return;
		Entry &e = *it->second;
		entry_bytes = e.byte_size;
		if (e.tombstone) {
			if (disk_entries_ > 0u)
				disk_entries_--;
			disk_bytes_ =
				(disk_bytes_ > e.file_bytes) ? (disk_bytes_ - e.file_bytes) : 0u;
			prefetch_bytes_ = (prefetch_bytes_ > entry_bytes)
			                          ? (prefetch_bytes_ - entry_bytes)
			                          : 0u;
			path = std::move(e.file_path);
			entries_.erase(it);
			schedule_spills_locked();
			cv_.notify_all();
		} else {
			path = e.file_path;
			old_file_bytes = e.file_bytes;
		}
	}
	if (old_file_bytes == 0u && !path.empty()) {
		(void)::unlink(path.c_str());
		return;
	}
	if (path.empty())
		return;

	StateSnapshot pri;
	StateSnapshot sec;
	uint64_t read_bytes = 0u;
	const int rc = read_entry_file(path, pri, sec, read_bytes);

	std::string unlink_after;
	{
		std::lock_guard<std::mutex> lk(mu_);
		prefetch_bytes_ =
			(prefetch_bytes_ > entry_bytes) ? (prefetch_bytes_ - entry_bytes) : 0u;
		auto it = entries_.find(handle);
		if (it == entries_.end()) {
			unlink_after = path;
			cv_.notify_all();
		} else {
			Entry &e = *it->second;
			if (e.tombstone) {
				if (disk_entries_ > 0u)
					disk_entries_--;
				disk_bytes_ = (disk_bytes_ > old_file_bytes)
				                      ? (disk_bytes_ - old_file_bytes)
				                      : 0u;
				unlink_after = path;
				entries_.erase(it);
				schedule_spills_locked();
			} else if (rc == -ENOMEM) {
				/* Transient host OOM during background prefetch: keep .cswp OnDisk intact! */
				e.state = EntryState::OnDisk;
				errors_++;
			} else {
				if (disk_entries_ > 0u)
					disk_entries_--;
				disk_bytes_ = (disk_bytes_ > old_file_bytes)
				                      ? (disk_bytes_ - old_file_bytes)
				                      : 0u;
				e.file_path.clear();
				e.file_bytes = 0u;
				unlink_after = path;

				e.state = EntryState::InRam;
				e.spill_perm_fail = false;
				if (rc == 0) {
					e.primary = std::move(pri);
					e.secondary = std::move(sec);
					e.prefetched = true;
					e.prefetch_err = 0;
					ram_entries_++;
					ram_bytes_ += entry_bytes;
					disk_restores_++;
					disk_bytes_read_ += read_bytes;
				} else {
					e.prefetch_err = rc;
					e.byte_size = 0u;
					errors_++;
					ram_entries_++;
				}
				schedule_spills_locked();
			}
			cv_.notify_all();
		}
	}

	if (!unlink_after.empty())
		(void)::unlink(unlink_after.c_str());
}

} /* namespace cinder */
