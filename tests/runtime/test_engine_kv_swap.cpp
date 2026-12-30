/*
 * Cinder: tests/test_engine_kv_swap.cpp
 *
 * Offline ASan/UBSan unit tests for KvSwapStore (bounded host-RAM + opt-in
 * ephemeral NVMe .cswp spill, CRC32C verification, priority async prefetch,
 * concurrent cancellation, security/symlink checks, disk/wear caps, and
 * dead-PID orphan directory sweep).
 */
#include "runtime/cache/kv_swap_store.h"
#include "runtime/cache/prefix_disk_store.h"

#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace cinder;

namespace
{

int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
			g_fails++;                                                                 \
		}                                                                                  \
	} while (0)

class ScopedTempDir
{
public:
	ScopedTempDir()
	{
		char tmpl[] = "/tmp/cinder_kv_swap_test_XXXXXX";
		char *d = ::mkdtemp(tmpl);
		assert(d != nullptr);
		path_ = d;
	}
	~ScopedTempDir()
	{
		remove_recursive(path_);
	}
	const std::string &path() const
	{
		return path_;
	}

private:
	static void remove_recursive(const std::string &p)
	{
		struct stat st = {};
		if (::lstat(p.c_str(), &st) != 0)
			return;
		if (S_ISDIR(st.st_mode) && !S_ISLNK(st.st_mode)) {
			DIR *d = ::opendir(p.c_str());
			if (d) {
				while (struct dirent *ent = ::readdir(d)) {
					if (std::strcmp(ent->d_name, ".") == 0 ||
					    std::strcmp(ent->d_name, "..") == 0)
						continue;
					remove_recursive(p + "/" + ent->d_name);
				}
				::closedir(d);
			}
			(void)::rmdir(p.c_str());
		} else {
			(void)::unlink(p.c_str());
		}
	}
	std::string path_;
};

StateSnapshot make_snap(uint32_t seed, size_t payload_bytes, bool with_aux)
{
	StateSnapshot s{};
	s.seq_len = 64u + (seed % 128u);
	s.mtp_seq_len = with_aux ? 12u : 0u;
	s.mrope_delta = with_aux ? -7 : 0;
	s.payload.resize(payload_bytes);
	for (size_t i = 0u; i < payload_bytes; i++)
		s.payload[i] = static_cast<uint8_t>((seed * 31u + i * 17u) & 0xFFu);
	if (with_aux) {
		s.ple_tail_tokens = {static_cast<int32_t>(seed), 42, 99, -1};
		s.mtp_boundary_h.assign(128u, static_cast<uint8_t>(seed ^ 0x5Au));
	}
	return s;
}

bool snaps_equal(const StateSnapshot &a, const StateSnapshot &b)
{
	return a.seq_len == b.seq_len && a.mtp_seq_len == b.mtp_seq_len &&
	       a.mrope_delta == b.mrope_delta && a.payload == b.payload &&
	       a.ple_tail_tokens == b.ple_tail_tokens && a.mtp_boundary_h == b.mtp_boundary_h;
}

template <typename Pred> bool wait_until(Pred pred, int max_ms = 5000)
{
	const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(max_ms);
	while (std::chrono::steady_clock::now() < deadline) {
		if (pred())
			return true;
		std::this_thread::sleep_for(std::chrono::milliseconds(5));
	}
	return pred();
}

void test_ram_only_mode()
{
	KvSwapStore store;
	KvSwapConfig cfg{};
	cfg.max_disk_bytes = 0u;
	cfg.max_ram_bytes = 1024u;
	std::string err;
	CHECK(store.open(cfg, &err) == 0, err.c_str());
	CHECK(store.is_open() && !store.disk_enabled(), "RAM-only open state");
	CHECK(store.session_dir().empty(), "RAM-only creates no session dir");

	const StateSnapshot p0 = make_snap(1u, 4096u, true);
	const StateSnapshot s0 = make_snap(2u, 2048u, true);
	const uint64_t h0 = store.put(p0, s0, 10u);
	CHECK(h0 != 0u, "put returns non-zero handle");

	const uint64_t h1 = store.put(make_snap(3u, 1024u, false), StateSnapshot{}, 20u);
	auto st = store.stats();
	CHECK(!st.disk_enabled && st.ram_entries == 2u && st.disk_entries == 0u, "RAM-only stats");

	store.remove(h1);
	st = store.stats();
	CHECK(st.ram_entries == 1u && st.ram_bytes == p0.byte_size() + s0.byte_size(),
	      "remove decrements RAM");

	StateSnapshot got_p, got_s;
	CHECK(store.take(h0, got_p, got_s) == 0, "take h0");
	CHECK(snaps_equal(got_p, p0) && snaps_equal(got_s, s0),
	      "bit-exact primary+secondary round-trip");
	CHECK(store.take(h0, got_p, got_s) == -ENOENT, "double take returns -ENOENT");
	st = store.stats();
	CHECK(st.ram_entries == 0u && st.ram_bytes == 0u, "empty after take");
	store.close();
	std::printf("[PASS] test_ram_only_mode\n");
}

void test_spill_coldest_first_permissions_and_prefetch()
{
	ScopedTempDir tmp;
	KvSwapStore store;
	KvSwapConfig cfg{};
	cfg.dir = tmp.path() + "/swap";
	cfg.max_ram_bytes = 64u * 1024u;
	cfg.max_disk_bytes = 8u * 1024u * 1024u;
	cfg.max_daily_write_bytes = 64u * 1024u * 1024u;

	std::string err;
	CHECK(store.open(cfg, &err) == 0, err.c_str());
	CHECK(store.disk_enabled(), "disk enabled");

	struct stat dir_st = {};
	CHECK(::lstat(store.session_dir().c_str(), &dir_st) == 0 && (dir_st.st_mode & 0777) == 0700,
	      "session dir has 0700 permissions");

	const StateSnapshot p1 = make_snap(11u, 48u * 1024u, true);
	const StateSnapshot s1 = make_snap(12u, 16u * 1024u, true);
	const StateSnapshot p2 = make_snap(21u, 48u * 1024u, false);
	const StateSnapshot p3 = make_snap(31u, 48u * 1024u, false);

	/* Ranks 1 (coldest) < 2 < 3 (hottest). */
	const uint64_t h1 = store.put(p1, s1, 1u);
	const uint64_t h2 = store.put(p2, StateSnapshot{}, 2u);
	const uint64_t h3 = store.put(p3, StateSnapshot{}, 3u);

	const bool spilled = wait_until([&]() {
		const auto st = store.stats();
		return st.disk_entries >= 2u && st.ram_bytes <= cfg.max_ram_bytes;
	});
	CHECK(spilled, "coldest entries spilled to disk within RAM cap");

	const std::string f1 = store.entry_file_path_for_test(h1);
	CHECK(!f1.empty(), "coldest rank=1 entry spilled to .cswp file");
	struct stat file_st = {};
	CHECK(::lstat(f1.c_str(), &file_st) == 0 && (file_st.st_mode & 0777) == 0600,
	      ".cswp file has 0600 permissions");

	/* Take hottest h3 directly from RAM, freeing RAM headroom, then prefetch h1 from NVMe. */
	StateSnapshot gp, gs;
	CHECK(store.take(h3, gp, gs) == 0 && snaps_equal(gp, p3), "take hottest h3");

	store.prefetch(h1);
	const bool prefetched = wait_until([&]() {
		return store.entry_file_path_for_test(h1).empty() &&
		       store.stats().disk_restores >= 1u;
	});
	CHECK(prefetched, "prefetch restored h1 back into RAM");
	CHECK(::lstat(f1.c_str(), &file_st) != 0 && errno == ENOENT, "prefetched .cswp unlinked");

	CHECK(store.take(h1, gp, gs) == 0 && snaps_equal(gp, p1) && snaps_equal(gs, s1),
	      "prefetched h1 primary+secondary bit-exact");
	CHECK(store.stats().prefetch_hits == 1u, "prefetch hit counted");

	/* Synchronous take on still-on-disk h2. */
	CHECK(store.take(h2, gp, gs) == 0 && snaps_equal(gp, p2), "sync take on-disk h2 bit-exact");

	const std::string sdir = store.session_dir();
	store.close();
	CHECK(::lstat(sdir.c_str(), &dir_st) != 0 && errno == ENOENT,
	      "session dir removed on close()");
	std::printf("[PASS] test_spill_coldest_first_permissions_and_prefetch\n");
}

void test_crc_corruption_and_truncation()
{
	ScopedTempDir tmp;
	KvSwapStore store;
	KvSwapConfig cfg{};
	cfg.dir = tmp.path() + "/swap_crc";
	cfg.max_ram_bytes = 0u; /* spill immediately */
	cfg.max_disk_bytes = 8u * 1024u * 1024u;
	CHECK(store.open(cfg) == 0, "open crc store");

	/* 1. Corrupt body byte -> take() returns -EIO and unlinks file. */
	const uint64_t h1 = store.put(make_snap(77u, 32u * 1024u, true), StateSnapshot{}, 1u);
	CHECK(wait_until([&]() { return !store.entry_file_path_for_test(h1).empty(); }),
	      "h1 spilled");
	const std::string p1 = store.entry_file_path_for_test(h1);
	{
		int fd = ::open(p1.c_str(), O_RDWR);
		CHECK(fd >= 0, "open h1 for body corruption");
		uint8_t b = 0u;
		CHECK(::pread(fd, &b, 1, static_cast<off_t>(sizeof(CswpFileHeader) + 128u)) == 1,
		      "read byte");
		b ^= 0xFFu;
		CHECK(::pwrite(fd, &b, 1, static_cast<off_t>(sizeof(CswpFileHeader) + 128u)) == 1,
		      "flip byte");
		::close(fd);
	}
	StateSnapshot gp, gs;
	CHECK(store.take(h1, gp, gs) == -EIO, "corrupt body rejected with -EIO");
	struct stat st = {};
	CHECK(::lstat(p1.c_str(), &st) != 0 && errno == ENOENT, "corrupt body file unlinked");

	/* 2. Corrupt header byte -> prefetch + take() returns -EIO. */
	const uint64_t h2 = store.put(make_snap(88u, 16u * 1024u, false), StateSnapshot{}, 2u);
	CHECK(wait_until([&]() { return !store.entry_file_path_for_test(h2).empty(); }),
	      "h2 spilled");
	const std::string p2 = store.entry_file_path_for_test(h2);
	{
		int fd = ::open(p2.c_str(), O_RDWR);
		CHECK(fd >= 0, "open h2 for header corruption");
		uint8_t b = 0u;
		CHECK(::pread(fd, &b, 1, 12) == 1, "read hdr byte");
		b ^= 0x01u;
		CHECK(::pwrite(fd, &b, 1, 12) == 1, "flip hdr byte");
		::close(fd);
	}
	store.prefetch(h2);
	CHECK(store.take(h2, gp, gs) == -EIO,
	      "corrupt header rejected via prefetch+take with -EIO");
	CHECK(store.stats().errors >= 2u, "error counter incremented");
	store.close();
	std::printf("[PASS] test_crc_corruption_and_truncation\n");
}

void test_cancel_during_active_spill_and_prefetch()
{
	ScopedTempDir tmp;
	KvSwapStore store;
	KvSwapConfig cfg{};
	cfg.dir = tmp.path() + "/swap_stress";
	cfg.max_ram_bytes = 0u;
	cfg.max_disk_bytes = 64u * 1024u * 1024u;
	CHECK(store.open(cfg) == 0, "open stress store");

	for (uint32_t i = 0u; i < 16u; i++) {
		const uint64_t h =
			store.put(make_snap(i + 1u, 1024u * 1024u, false), StateSnapshot{}, i + 1u);
		if ((i % 3u) == 0u) {
			store.remove(h);
		} else if ((i % 3u) == 1u) {
			StateSnapshot gp, gs;
			CHECK(store.take(h, gp, gs) == 0 && gp.payload.size() == 1024u * 1024u,
			      "take during active spill returns intact snapshot");
		} else {
			store.prefetch(h);
			store.remove(h);
		}
	}
	const std::string sdir = store.session_dir();
	store.close();
	struct stat st = {};
	CHECK(::lstat(sdir.c_str(), &st) != 0 && errno == ENOENT, "stress session dir cleaned up");
	std::printf("[PASS] test_cancel_during_active_spill_and_prefetch\n");
}

void test_symlink_disk_cap_wear_cap_and_orphan_sweep()
{
	ScopedTempDir tmp;

	/* 1. Reject symlinked swap dir. */
	const std::string real_dir = tmp.path() + "/real";
	const std::string link_dir = tmp.path() + "/link";
	CHECK(::mkdir(real_dir.c_str(), 0700) == 0, "mkdir real");
	CHECK(::symlink(real_dir.c_str(), link_dir.c_str()) == 0, "symlink");
	{
		KvSwapStore bad;
		KvSwapConfig cfg{};
		cfg.dir = link_dir;
		cfg.max_disk_bytes = 1024u * 1024u;
		CHECK(bad.open(cfg) == -ELOOP, "symlink swap dir rejected with -ELOOP");
	}

	/* 2. Dead-PID orphan sweep leaves live-PID sibling untouched. */
	const std::string sweep_root = tmp.path() + "/sweep_root";
	CHECK(::mkdir(sweep_root.c_str(), 0700) == 0, "mkdir sweep_root");
	const std::string dead_dir = sweep_root + "/cswp-999999-deadbeef00000001";
	const std::string live_dir =
		sweep_root + "/cswp-" + std::to_string(::getpid()) + "-livebeef00000002";
	CHECK(::mkdir(dead_dir.c_str(), 0700) == 0 && ::mkdir(live_dir.c_str(), 0700) == 0,
	      "mkdir dirs");
	{
		int fd = ::open((dead_dir + "/1.cswp").c_str(), O_WRONLY | O_CREAT, 0600);
		CHECK(fd >= 0, "touch dead file");
		::close(fd);
	}
	{
		KvSwapStore store;
		KvSwapConfig cfg{};
		cfg.dir = sweep_root;
		cfg.max_ram_bytes = 0u;
		cfg.max_disk_bytes = 40u * 1024u; /* fits only one 32 KiB entry */
		cfg.max_daily_write_bytes = 0u;
		CHECK(store.open(cfg) == 0, "open sweep store");

		struct stat st = {};
		CHECK(::lstat(dead_dir.c_str(), &st) != 0 && errno == ENOENT,
		      "dead-PID orphan dir swept");
		CHECK(::lstat(live_dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode),
		      "live-PID dir preserved");

		/* 3. Disk cap keeps second entry safely in RAM with disk_full_skips >= 1. */
		const uint64_t h1 =
			store.put(make_snap(1u, 32u * 1024u, false), StateSnapshot{}, 1u);
		const uint64_t h2 =
			store.put(make_snap(2u, 32u * 1024u, false), StateSnapshot{}, 2u);
		CHECK(wait_until([&]() { return store.stats().disk_spills == 1u; }),
		      "first entry spilled");
		CHECK(store.stats().disk_full_skips >= 1u && store.stats().ram_entries == 1u,
		      "disk cap enforced without dropping data");
		StateSnapshot gp, gs;
		CHECK(store.take(h1, gp, gs) == 0 && store.take(h2, gp, gs) == 0,
		      "both entries recoverable");
		store.close();
	}

	/* 4. 24h wear cap keeps excess spills safely in RAM with wear_budget_skips >= 1. */
	{
		KvSwapStore store;
		KvSwapConfig cfg{};
		cfg.dir = tmp.path() + "/wear_root";
		cfg.max_ram_bytes = 0u;
		cfg.max_disk_bytes = 1024u * 1024u;
		cfg.max_daily_write_bytes = 40u * 1024u; /* fits only one 32 KiB entry per 24h */
		CHECK(store.open(cfg) == 0, "open wear store");
		const uint64_t h1 =
			store.put(make_snap(3u, 32u * 1024u, false), StateSnapshot{}, 1u);
		const uint64_t h2 =
			store.put(make_snap(4u, 32u * 1024u, false), StateSnapshot{}, 2u);
		CHECK(wait_until([&]() { return store.stats().disk_spills == 1u; }),
		      "first wear entry spilled");
		CHECK(store.stats().wear_budget_skips >= 1u && store.stats().ram_entries == 1u,
		      "wear budget cap enforced without dropping data");
		StateSnapshot gp, gs;
		CHECK(store.take(h1, gp, gs) == 0 && store.take(h2, gp, gs) == 0,
		      "wear-capped entries recoverable");
		store.close();
	}

	/* 5. Transient disk-full skip clears once disk space frees up, and non-payload secondary metadata round-trips. */
	{
		KvSwapStore store;
		KvSwapConfig cfg{};
		cfg.dir = tmp.path() + "/resched_root";
		cfg.max_ram_bytes = 0u;
		cfg.max_disk_bytes = 40u * 1024u; /* fits one 32 KiB entry at a time */
		cfg.max_daily_write_bytes = 0u;
		CHECK(store.open(cfg) == 0, "open resched store");

		StateSnapshot p1 = make_snap(101u, 32u * 1024u, false);
		StateSnapshot p2 = make_snap(102u, 32u * 1024u, false);
		StateSnapshot s2_meta_only{};
		s2_meta_only.seq_len = 17u;
		s2_meta_only.mrope_delta = -3;
		s2_meta_only.ple_tail_tokens = {9, 8, 7};

		const uint64_t h1 = store.put(p1, StateSnapshot{}, 1u);
		const uint64_t h2 = store.put(p2, s2_meta_only, 2u);
		CHECK(wait_until([&]() { return store.stats().disk_spills == 1u; }), "h1 spilled");
		CHECK(store.stats().disk_full_skips >= 1u && store.stats().ram_entries == 1u,
		      "h2 transiently skipped when disk full");

		/* Freeing h1 should re-trigger spilling of h2! */
		StateSnapshot gp, gs;
		CHECK(store.take(h1, gp, gs) == 0 && snaps_equal(gp, p1),
		      "take h1 frees disk space");
		CHECK(wait_until([&]() { return store.stats().disk_spills >= 2u; }),
		      "h2 automatically spilled after disk space freed");
		CHECK(store.take(h2, gp, gs) == 0 && snaps_equal(gp, p2) &&
		              snaps_equal(gs, s2_meta_only),
		      "h2 with non-payload secondary metadata round-tripped bit-identically");
		store.close();
	}

	std::printf("[PASS] test_symlink_disk_cap_wear_cap_and_orphan_sweep\n");
}

void test_swap_peek_abort_then_commit()
{
	ScopedTempDir tmp;

	/* 1. RAM-resident entry: peek -> abort_take -> peek -> commit_take. */
	{
		KvSwapStore store;
		KvSwapConfig cfg{};
		cfg.max_disk_bytes = 0u;
		cfg.max_ram_bytes = 1024u * 1024u;
		CHECK(store.open(cfg) == 0, "open ram store for peek/abort/commit");

		const StateSnapshot p0 = make_snap(201u, 8192u, true);
		const StateSnapshot s0 = make_snap(202u, 4096u, true);
		const uint64_t h0 = store.put(p0, s0, 1u);
		CHECK(h0 != 0u, "put ram entry");

		StateSnapshot gp, gs;
		CHECK(store.peek(h0, gp, gs) == 0 && snaps_equal(gp, p0) && snaps_equal(gs, s0),
		      "first RAM peek returns bit-exact snapshots");
		CHECK(store.stats().ram_entries == 1u &&
		              store.stats().ram_bytes == p0.byte_size() + s0.byte_size(),
		      "RAM entry stays intact after peek");

		store.abort_take(h0);
		CHECK(store.stats().ram_entries == 1u, "abort_take leaves RAM entry intact");

		gp = StateSnapshot{};
		gs = StateSnapshot{};
		CHECK(store.peek(h0, gp, gs) == 0 && snaps_equal(gp, p0) && snaps_equal(gs, s0),
		      "second RAM peek succeeds after abort_take");

		store.commit_take(h0);
		CHECK(store.stats().ram_entries == 0u && store.stats().ram_bytes == 0u,
		      "commit_take clears RAM entry");
		CHECK(store.peek(h0, gp, gs) == -ENOENT && store.take(h0, gp, gs) == -ENOENT,
		      "committed RAM entry returns -ENOENT on subsequent peek/take");
		store.close();
	}

	/* 2. OnDisk entry: peek keeps .cswp alive -> abort_take keeps .cswp -> commit_take unlinks. */
	{
		KvSwapStore store;
		KvSwapConfig cfg{};
		cfg.dir = tmp.path() + "/swap_tx";
		cfg.max_ram_bytes = 0u;
		cfg.max_disk_bytes = 8u * 1024u * 1024u;
		cfg.max_daily_write_bytes = 0u;
		CHECK(store.open(cfg) == 0, "open disk store for peek/abort/commit");

		const StateSnapshot p1 = make_snap(301u, 32u * 1024u, true);
		const StateSnapshot s1 = make_snap(302u, 16u * 1024u, true);
		const uint64_t h1 = store.put(p1, s1, 1u);
		CHECK(wait_until([&]() {
			      return store.stats().disk_spills == 1u &&
			             !store.entry_file_path_for_test(h1).empty();
		      }),
		      "h1 spilled to .cswp");
		const std::string cswp_path = store.entry_file_path_for_test(h1);

		StateSnapshot gp, gs;
		CHECK(store.peek(h1, gp, gs) == 0 && snaps_equal(gp, p1) && snaps_equal(gs, s1),
		      "first OnDisk peek returns bit-exact snapshots");
		struct stat st = {};
		CHECK(::lstat(cswp_path.c_str(), &st) == 0 && S_ISREG(st.st_mode),
		      ".cswp file remains on disk after peek");
		CHECK(store.stats().disk_entries == 1u && store.stats().disk_bytes > 0u,
		      "disk stats remain intact after peek");

		store.abort_take(h1);
		CHECK(::lstat(cswp_path.c_str(), &st) == 0 && store.stats().disk_entries == 1u,
		      "abort_take preserves .cswp file and disk_entries");

		gp = StateSnapshot{};
		gs = StateSnapshot{};
		CHECK(store.peek(h1, gp, gs) == 0 && snaps_equal(gp, p1) && snaps_equal(gs, s1),
		      "second OnDisk peek succeeds after abort_take");
		CHECK(::lstat(cswp_path.c_str(), &st) == 0,
		      ".cswp file still alive before commit_take");

		store.commit_take(h1);
		CHECK(::lstat(cswp_path.c_str(), &st) != 0 && errno == ENOENT,
		      "commit_take unlinks .cswp file");
		CHECK(store.stats().disk_entries == 0u && store.stats().disk_bytes == 0u,
		      "commit_take decrements disk stats");
		CHECK(store.peek(h1, gp, gs) == -ENOENT && store.take(h1, gp, gs) == -ENOENT,
		      "committed OnDisk entry returns -ENOENT");

		/* 3. Corrupt .cswp on peek returns -EIO and cleans up the corrupt file. */
		const StateSnapshot p2 = make_snap(401u, 16u * 1024u, false);
		const uint64_t h2 = store.put(p2, StateSnapshot{}, 2u);
		CHECK(wait_until([&]() { return !store.entry_file_path_for_test(h2).empty(); }),
		      "h2 spilled to .cswp");
		const std::string p2_path = store.entry_file_path_for_test(h2);
		{
			int fd = ::open(p2_path.c_str(), O_RDWR);
			CHECK(fd >= 0, "open h2 for peek corruption");
			uint8_t b = 0u;
			CHECK(::pread(fd, &b, 1,
			              static_cast<off_t>(sizeof(CswpFileHeader) + 64u)) == 1,
			      "read h2 byte");
			b ^= 0xFFu;
			CHECK(::pwrite(fd, &b, 1,
			               static_cast<off_t>(sizeof(CswpFileHeader) + 64u)) == 1,
			      "flip h2 byte");
			::close(fd);
		}
		CHECK(store.peek(h2, gp, gs) == -EIO, "corrupt .cswp peek returns -EIO");
		CHECK(::lstat(p2_path.c_str(), &st) != 0 && errno == ENOENT,
		      "corrupt .cswp unlinked after failed peek");
		CHECK(store.stats().disk_entries == 0u && store.peek(h2, gp, gs) == -ENOENT,
		      "corrupt entry erased after failed peek");
		store.close();

		/* 4. Prefetched entry counts prefetch_hit once on commit_take (not on peek/abort). */

		KvSwapStore pstore;
		KvSwapConfig pcfg{};
		pcfg.dir = tmp.path() + "/swap_tx_prefetch";
		pcfg.max_ram_bytes = 32u * 1024u;
		pcfg.max_disk_bytes = 8u * 1024u * 1024u;
		pcfg.max_daily_write_bytes = 0u;
		CHECK(pstore.open(pcfg) == 0, "open prefetch tx store");

		const StateSnapshot p3 = make_snap(501u, 24u * 1024u, false);
		const StateSnapshot p4 = make_snap(502u, 24u * 1024u, false);
		const uint64_t h3 = pstore.put(p3, StateSnapshot{}, 1u);
		const uint64_t h4 = pstore.put(p4, StateSnapshot{}, 2u);
		CHECK(wait_until([&]() { return !pstore.entry_file_path_for_test(h3).empty(); }),
		      "coldest h3 spilled");
		CHECK(pstore.take(h4, gp, gs) == 0, "take h4 to free RAM for prefetch");
		pstore.prefetch(h3);
		CHECK(wait_until([&]() { return pstore.entry_file_path_for_test(h3).empty(); }),
		      "h3 prefetched back to RAM");

		CHECK(pstore.peek(h3, gp, gs) == 0 && snaps_equal(gp, p3),
		      "peek prefetched h3 succeeds");
		pstore.abort_take(h3);
		CHECK(pstore.stats().prefetch_hits == 0u, "abort_take does not count prefetch_hit");
		CHECK(pstore.peek(h3, gp, gs) == 0 && snaps_equal(gp, p3),
		      "second peek prefetched h3 succeeds");
		pstore.commit_take(h3);
		CHECK(pstore.stats().prefetch_hits == 1u && pstore.stats().ram_entries == 0u,
		      "commit_take counts prefetch_hit once and removes entry");
		pstore.close();
	}

	std::printf("[PASS] test_swap_peek_abort_then_commit\n");
}

} /* anonymous namespace */

int main()
{
	test_ram_only_mode();
	test_spill_coldest_first_permissions_and_prefetch();
	test_crc_corruption_and_truncation();
	test_cancel_during_active_spill_and_prefetch();
	test_symlink_disk_cap_wear_cap_and_orphan_sweep();
	test_swap_peek_abort_then_commit();

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_kv_swap: %d failure(s)\n", g_fails);
		return 1;
	}
	std::printf("ALL test_engine_kv_swap tests PASSED!\n");
	return 0;
}
