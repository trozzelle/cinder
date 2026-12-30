/*
 * Cinder Tier 1B: tests/test_prefix_disk_store.cpp
 *
 * Offline CPU/POSIX ASan/UBSan tests for:
 *   1. Pure-KV portability contract (validate_state_snapshot_header + BackendStateCoordinator)
 *   2. PrefixDiskStore (CRC32C, SHA-256, CPX1 round-trip, 0700/0600/O_NOFOLLOW,
 *      corrupt auto-purge on open() & get(), identity checks, ENOENT handling,
 *      root-deletion self-healing, cross-namespace flock global LRU GC,
 *      atomic rolling 24h wear-budget enforcement, oversized-entry skip)
 *   3. Two-tier PrefixCache (spill-on-evict, cold SSD promotion, re-dirty on GC eviction,
 *      min cold match threshold, hybrid vs pure-attention history spacing,
 *      secondary-snap preservation on SSD, record_hit() disk-hit accounting,
 *      flush_to_disk + reopen, clear semantics, and multi-thread stress)
 */
#include "backend/common/backend.h"
#include "backend/common/backend_state_coordinator.h"
#include "core/model_config.h"
#include "runtime/cache/prefix_cache.h"
#include "runtime/cache/prefix_disk_store.h"

#include <atomic>
#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;

namespace {

struct ScopedTempDir {
	fs::path path;
	ScopedTempDir()
	{
		std::string tmpl = "/tmp/cinder_cpx_test_XXXXXX";
		char *d = ::mkdtemp(tmpl.data());
		assert(d != nullptr);
		path = d;
	}
	~ScopedTempDir()
	{
		std::error_code ec;
		fs::remove_all(path, ec);
	}
	ScopedTempDir(const ScopedTempDir &) = delete;
	ScopedTempDir &operator=(const ScopedTempDir &) = delete;
};

StateSnapshot make_header_only_snap(uint32_t magic, uint32_t layer_start,
				    uint32_t layer_end, uint32_t seq_len,
				    bool has_mtp = false, bool experts_only = false)
{
	StateSnapshot s;
	s.seq_len = seq_len;
	StateSnapshotHeader hdr{magic, 2u, layer_start, layer_end, seq_len, 0u,
				has_mtp ? 1u : 0u, experts_only ? 1u : 0u,
				static_cast<uint32_t>(KvCacheType::F16),
				static_cast<uint32_t>(KvCacheType::F16)};
	s.payload.resize(sizeof(hdr));
	std::memcpy(s.payload.data(), &hdr, sizeof(hdr));
	return s;
}

StateSnapshot make_synth_snap(uint32_t seq_len, size_t payload_bytes, uint8_t seed,
			      bool with_ple_and_mtp = false)
{
	StateSnapshot s;
	s.seq_len = seq_len;
	s.mtp_seq_len = with_ple_and_mtp ? (seq_len > 0u ? seq_len - 1u : 0u) : 0u;
	s.payload.resize(payload_bytes);
	for (size_t i = 0u; i < payload_bytes; ++i)
		s.payload[i] = static_cast<uint8_t>((i * 31u + seed) & 0xFFu);
	if (with_ple_and_mtp) {
		s.ple_tail_tokens = {static_cast<int32_t>(seed), static_cast<int32_t>(seed + 1),
				     static_cast<int32_t>(seed + 2)};
		s.mtp_boundary_h.resize(64u, static_cast<uint8_t>(seed ^ 0x5Au));
	}
	return s;
}

std::vector<int32_t> make_seq(size_t n, int32_t base = 100)
{
	std::vector<int32_t> v(n);
	for (size_t i = 0u; i < n; ++i)
		v[i] = base + static_cast<int32_t>(i);
	return v;
}

void test_portable_pure_kv_validation()
{
	StateSnapshotHeader hdr{};
	uint32_t copy_seq = 0u, mtp_copy = 0u;
	auto cpu_snap = make_header_only_snap(kSnapMagicCpu, 0u, 2u, 32u);

	/* Strict mode rejects cross-backend magic */
	assert(validate_state_snapshot_header(
		       cpu_snap, kSnapMagicMetal, 0u, 2u, false, false, false,
		       128u, 32u, hdr, copy_seq, mtp_copy, true,
		       KvCacheType::F16, KvCacheType::F16, /*allow_portable_kv=*/false) == -EINVAL);

	/* Portable pure-KV mode accepts CSNP on Metal/HIP and allows partial prefix */
	assert(validate_state_snapshot_header(
		       cpu_snap, kSnapMagicMetal, 0u, 2u, false, false, false,
		       128u, 16u, hdr, copy_seq, mtp_copy, true,
		       KvCacheType::F16, KvCacheType::F16, /*allow_portable_kv=*/true) == 0);
	assert(copy_seq == 16u);

	assert(validate_state_snapshot_header(
		       cpu_snap, kSnapMagicHip, 0u, 2u, false, false, false,
		       128u, 32u, hdr, copy_seq, mtp_copy, true,
		       KvCacheType::F16, KvCacheType::F16, /*allow_portable_kv=*/true) == 0);
	assert(copy_seq == 32u);

	/* Portable flag NEVER bypasses magic check when recurrent/MTP/experts_only is true */
	assert(validate_state_snapshot_header(
		       cpu_snap, kSnapMagicMetal, 0u, 2u, false, false, /*has_owned_recurrent=*/true,
		       128u, 32u, hdr, copy_seq, mtp_copy, true,
		       KvCacheType::F16, KvCacheType::F16, /*allow_portable_kv=*/true) == -EINVAL);

	auto mtp_snap = make_header_only_snap(kSnapMagicCpu, 0u, 2u, 32u, /*has_mtp=*/true);
	assert(validate_state_snapshot_header(
		       mtp_snap, kSnapMagicMetal, 0u, 2u, true, false, false,
		       128u, 32u, hdr, copy_seq, mtp_copy, true,
		       KvCacheType::F16, KvCacheType::F16, /*allow_portable_kv=*/true) == -EINVAL);

	auto exp_snap = make_header_only_snap(kSnapMagicCpu, 0u, 2u, 0u, false, /*experts_only=*/true);
	assert(validate_state_snapshot_header(
		       exp_snap, kSnapMagicMetal, 0u, 2u, false, true, false,
		       128u, 0u, hdr, copy_seq, mtp_copy, true,
		       KvCacheType::F16, KvCacheType::F16, /*allow_portable_kv=*/true) == -EINVAL);

	/* Coordinator is_portable_pure_kv() checks all AuxSlice/recurrent/QSA/DSA/PLE/empty flags */
	BackendStateCoordinator coord;
	assert(!coord.is_portable_pure_kv()); /* empty geometry */

	BackendStateGeometry g{};
	g.magic = kSnapMagicCpu;
	g.layer_start = 0u;
	g.layer_end = 2u;
	g.layers = {StateLayerDesc{LayerKind::FullAttention}, StateLayerDesc{LayerKind::FullAttention}};
	coord.configure(g);
	assert(coord.is_portable_pure_kv());

	g.experts_only = true;
	coord.configure(g);
	assert(!coord.is_portable_pure_kv());
	g.experts_only = false;

	g.has_ple = true;
	coord.configure(g);
	assert(!coord.is_portable_pure_kv());
	g.has_ple = false;

	g.layers[1].has_qsa = true;
	coord.configure(g);
	assert(!coord.is_portable_pure_kv());

	g.layers[1].has_qsa = false;
	g.layers[1].dsa_idx_dim = 64u;
	coord.configure(g);
	assert(!coord.is_portable_pure_kv());

	g.layers[1].dsa_idx_dim = 0u;
	g.layers[1].ple_conv_bytes = 256u;
	coord.configure(g);
	assert(!coord.is_portable_pure_kv());

	g.layers[1].ple_conv_bytes = 0u;
	g.layers[1].kind = LayerKind::LinearAttention;
	coord.configure(g);
	assert(!coord.is_portable_pure_kv());

	g.layers[1].kind = LayerKind::FullAttention;
	g.has_mtp = true;
	coord.configure(g);
	assert(!coord.is_portable_pure_kv());
}

void test_crc32c_and_sha256()
{
	/* Standard CRC32C check value for ASCII "123456789" is 0xE3069283 */
	const char *check = "123456789";
	assert(crc32c_update(0u, check, 9u) == 0xE3069283u);
	uint32_t c = crc32c_update(0u, check, 4u);
	c = crc32c_update(c, check + 4u, 5u);
	assert(c == 0xE3069283u);

	/* Standard SHA-256("abc") */
	const Digest32 d = sha256_bytes("abc", 3u);
	assert(hex_encode(d.data(), d.size()) ==
	       "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

void test_cpx_round_trip_and_permissions()
{
	ScopedTempDir td;
	PrefixDiskConfig cfg;
	cfg.dir              = (td.path / "cache").string();
	cfg.namespace_hash   = sha256_prefix16("ns-test-1", 9u);
	cfg.portable_pure_kv = true;
	cfg.max_disk_bytes   = 16ull * 1024ull * 1024ull;

	/* All-zero namespace hash is rejected */
	{
		PrefixDiskConfig zcfg = cfg;
		zcfg.namespace_hash = Digest16{};
		PrefixDiskStore zs;
		std::vector<ColdIndexEntry> zidx;
		assert(zs.open(zcfg, zidx) == -EINVAL);
	}

	PrefixDiskStore store1;
	std::vector<ColdIndexEntry> idx1;
	std::string err;
	assert(store1.open(cfg, idx1, &err) == 0);
	assert(idx1.empty());

	/* Verify 0700 directory permissions */
	struct stat st{};
	assert(::lstat(cfg.dir.c_str(), &st) == 0);
	assert(S_ISDIR(st.st_mode) && (st.st_mode & 0777) == 0700);

	const auto tokens = make_seq(32u, 10);
	const auto pri    = make_synth_snap(32u, 4096u, 7u, true);
	const auto sec    = make_synth_snap(32u, 1024u, 99u, true);

	ColdIndexEntry meta{};
	bool skipped = false;
	assert(store1.put(tokens, pri, sec, meta, skipped) == 0);
	assert(!skipped);
	assert(meta.has_secondary);
	assert(meta.file_bytes > sizeof(CpxFileHeader) + 4096u + 1024u);

	/* Verify 0600 file permissions */
	const std::string ns_hex = hex_encode(cfg.namespace_hash.data(), cfg.namespace_hash.size());
	const fs::path cpx_path = fs::path(cfg.dir) / ns_hex / meta.filename;
	assert(::lstat(cpx_path.c_str(), &st) == 0);
	assert(S_ISREG(st.st_mode) && (st.st_mode & 0777) == 0600);

	/* Reopen fresh store and verify startup index scan + full get() round-trip */
	PrefixDiskStore store2;
	std::vector<ColdIndexEntry> idx2;
	assert(store2.open(cfg, idx2, &err) == 0);
	assert(idx2.size() == 1u);
	assert(idx2[0].tokens == tokens);
	assert(idx2[0].has_secondary);
	assert(idx2[0].filename == meta.filename);

	StateSnapshot got_pri, got_sec;
	bool corrupt = false;
	assert(store2.get(idx2[0].filename, tokens, got_pri, got_sec, corrupt) == 0);
	assert(!corrupt);
	assert(got_pri.seq_len == pri.seq_len);
	assert(got_pri.mtp_seq_len == pri.mtp_seq_len);
	assert(got_pri.payload == pri.payload);
	assert(got_pri.ple_tail_tokens == pri.ple_tail_tokens);
	assert(got_pri.mtp_boundary_h == pri.mtp_boundary_h);
	assert(got_sec.payload == sec.payload);
	assert(got_sec.ple_tail_tokens == sec.ple_tail_tokens);
	assert(got_sec.mtp_boundary_h == sec.mtp_boundary_h);

	/* Mismatched portable_pure_kv flag on same namespace rejects & purges */
	PrefixDiskConfig bad_flag_cfg = cfg;
	bad_flag_cfg.portable_pure_kv = false;
	PrefixDiskStore store_bad;
	std::vector<ColdIndexEntry> idx_bad;
	assert(store_bad.open(bad_flag_cfg, idx_bad) == 0);
	assert(idx_bad.empty());
	assert(store_bad.stats().corrupt_purges == 1u);
}

void test_corrupt_purge_enoent_root_recovery_and_symlink()
{
	ScopedTempDir td;

	/* Symlink root rejected cleanly */
	const fs::path real_dir = td.path / "real";
	fs::create_directories(real_dir);
	const fs::path link_dir = td.path / "link";
	fs::create_directory_symlink(real_dir, link_dir);
	{
		PrefixDiskConfig cfg;
		cfg.dir            = link_dir.string();
		cfg.namespace_hash = sha256_prefix16("ns-link", 7u);
		cfg.max_disk_bytes = 1024ull * 1024ull;
		PrefixDiskStore s;
		std::vector<ColdIndexEntry> idx;
		std::string err;
		assert(s.open(cfg, idx, &err) == -ELOOP);
		assert(!s.is_open());
	}

	PrefixDiskConfig cfg;
	cfg.dir            = (td.path / "cache").string();
	cfg.namespace_hash = sha256_prefix16("ns-corrupt", 10u);
	cfg.max_disk_bytes = 16ull * 1024ull * 1024ull;

	PrefixDiskStore store;
	std::vector<ColdIndexEntry> idx;
	assert(store.open(cfg, idx) == 0);

	const auto tokens = make_seq(16u, 5);
	const auto pri    = make_synth_snap(16u, 2048u, 11u);
	ColdIndexEntry meta{};
	bool skipped = false;
	assert(store.put(tokens, pri, StateSnapshot{}, meta, skipped) == 0);

	const std::string ns_hex = hex_encode(cfg.namespace_hash.data(), cfg.namespace_hash.size());
	const fs::path ns_dir    = fs::path(cfg.dir) / ns_hex;
	const fs::path cpx_path  = ns_dir / meta.filename;

	/* Flip one byte in the payload -> get() rejects, unlinks, increments corrupt_purges */
	{
		int fd = ::open(cpx_path.c_str(), O_RDWR);
		assert(fd >= 0);
		uint8_t b = 0u;
		assert(::pread(fd, &b, 1u, sizeof(CpxFileHeader) + 200u) == 1);
		b ^= 0xFFu;
		assert(::pwrite(fd, &b, 1u, sizeof(CpxFileHeader) + 200u) == 1);
		::close(fd);
	}
	StateSnapshot gp, gs;
	bool corrupt = false;
	assert(store.get(meta.filename, tokens, gp, gs, corrupt) != 0);
	assert(corrupt);
	assert(!fs::exists(cpx_path));
	assert(store.stats().corrupt_purges == 1u);

	/* ENOENT does NOT increment corrupt_purges */
	corrupt = true;
	assert(store.get(meta.filename, tokens, gp, gs, corrupt) == -ENOENT);
	assert(!corrupt);
	assert(store.stats().corrupt_purges == 1u);

	/* open() purges bad magic, truncated files, and wrong filename->key_hash pairs */
	assert(store.put(tokens, pri, StateSnapshot{}, meta, skipped) == 0);
	const fs::path renamed_cpx = ns_dir / "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.cpx";
	fs::rename(cpx_path, renamed_cpx);
	{
		const fs::path trunc_cpx = ns_dir / "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.cpx";
		int fd = ::open(trunc_cpx.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
		assert(fd >= 0);
		const char junk[32] = "CPX1_TRUNCATED";
		assert(::write(fd, junk, sizeof(junk)) == static_cast<ssize_t>(sizeof(junk)));
		::close(fd);
	}
	{
		PrefixDiskStore reopen;
		std::vector<ColdIndexEntry> ridx;
		assert(reopen.open(cfg, ridx) == 0);
		assert(ridx.empty());
		assert(reopen.stats().corrupt_purges == 2u);
		assert(!fs::exists(renamed_cpx));
	}

	/* Deleting cache root while wear budget is enabled self-heals on next put() */
	fs::remove_all(cfg.dir);
	ColdIndexEntry healed{};
	assert(store.put(tokens, pri, StateSnapshot{}, healed, skipped) == 0);
	assert(!skipped && healed.file_bytes > 0u);
}

void test_global_lru_gc_and_wear_budget()
{
	ScopedTempDir td;
	const std::string root = (td.path / "cache").string();

	/* Each 8192-byte snapshot file is ~8400 bytes -> cap at 20000 bytes (~2 entries) */
	PrefixDiskConfig cfg1;
	cfg1.dir                   = root;
	cfg1.namespace_hash        = sha256_prefix16("ns-A", 4u);
	cfg1.max_disk_bytes        = 20000u;
	cfg1.max_daily_write_bytes = 0u;

	PrefixDiskConfig cfg2 = cfg1;
	cfg2.namespace_hash   = sha256_prefix16("ns-B", 4u);

	PrefixDiskStore s1, s2;
	std::vector<ColdIndexEntry> idx;
	assert(s1.open(cfg1, idx) == 0);
	assert(s2.open(cfg2, idx) == 0);

	ColdIndexEntry m1{}, m2{}, m3{}, m4{};
	bool skipped = false;
	const auto k1 = make_seq(16u, 1);
	const auto k2 = make_seq(16u, 200);
	const auto k3 = make_seq(16u, 400);
	const auto k4 = make_seq(16u, 600);

	assert(s1.put(k1, make_synth_snap(16u, 8192u, 1u), StateSnapshot{}, m1, skipped) == 0);
	::usleep(20000);
	assert(s2.put(k2, make_synth_snap(16u, 8192u, 2u), StateSnapshot{}, m2, skipped) == 0);
	::usleep(20000);

	/* Touch k1 so it becomes newer than k2 */
	StateSnapshot gp, gs;
	bool corrupt = false;
	assert(s1.get(m1.filename, k1, gp, gs, corrupt) == 0);
	::usleep(20000);

	/* Insert k3 -> global cap forces eviction of oldest untouched (k2 in ns-B) */
	assert(s1.put(k3, make_synth_snap(16u, 8192u, 3u), StateSnapshot{}, m3, skipped) == 0);
	assert(s1.stats().evictions >= 1u);

	/* k1 and k3 survive, k2 evicted */
	assert(s1.get(m1.filename, k1, gp, gs, corrupt) == 0);
	assert(s1.get(m3.filename, k3, gp, gs, corrupt) == 0);
	assert(s2.get(m2.filename, k2, gp, gs, corrupt) == -ENOENT);

	/* Oversized entry (> max_disk_bytes) is skipped without evicting existing entries */
	ColdIndexEntry m_big{};
	assert(s1.put(k4, make_synth_snap(16u, 25000u, 4u), StateSnapshot{}, m_big, skipped) == 0);
	assert(m_big.file_bytes == 0u);
	assert(s1.get(m1.filename, k1, gp, gs, corrupt) == 0);

	/* Rolling 24h wear budget enforcement (atomic reservation) */
	ScopedTempDir td_wear;
	PrefixDiskConfig cfgw;
	cfgw.dir                   = (td_wear.path / "wear").string();
	cfgw.namespace_hash        = sha256_prefix16("ns-wear", 7u);
	cfgw.max_disk_bytes        = 10ull * 1024ull * 1024ull;
	cfgw.max_daily_write_bytes = 12000u;

	PrefixDiskStore sw;
	assert(sw.open(cfgw, idx) == 0);
	ColdIndexEntry mw1{}, mw2{};
	assert(sw.put(k1, make_synth_snap(16u, 8192u, 1u), StateSnapshot{}, mw1, skipped) == 0);
	assert(!skipped && mw1.file_bytes > 0u);
	assert(sw.put(k2, make_synth_snap(16u, 8192u, 2u), StateSnapshot{}, mw2, skipped) == 0);
	assert(skipped);
	assert(sw.stats().write_budget_skips == 1u);
}

void test_prefix_cache_two_tier_behaviors()
{
	ScopedTempDir td;
	PrefixCacheConfig cfg;
	cfg.max_slots             = 2u;
	cfg.max_bytes             = 64ull * 1024ull * 1024ull;
	cfg.history_spacing       = 0u;
	cfg.min_cold_match_tokens = 16u;
	cfg.disk.dir              = (td.path / "cache").string();
	cfg.disk.namespace_hash   = sha256_prefix16("ns-pc", 5u);
	cfg.disk.max_disk_bytes   = 64ull * 1024ull * 1024ull;
	cfg.disk.max_daily_write_bytes = 0u;

	/* 1. Spill-on-evict, cold SSD promotion, and record_hit() disk-hit accounting */
	{
		PrefixCache pc(cfg);
		assert(pc.enabled() && pc.disk_enabled());

		const auto kA = make_seq(16u, 1000);
		const auto kB = make_seq(16u, 2000);
		const auto kC = make_seq(16u, 3000);
		pc.insert(kA, make_synth_snap(16u, 2048u, 1u), StateSnapshot{});
		pc.insert(kB, make_synth_snap(16u, 2048u, 2u), StateSnapshot{});
		assert(pc.stats().disk_writes == 0u);

		pc.insert(kC, make_synth_snap(16u, 2048u, 3u), StateSnapshot{});
		assert(pc.stats().entries == 2u);
		assert(pc.stats().disk_writes == 1u);

		auto qA = kA;
		qA.push_back(9999);
		assert(pc.peek_best_match_len(qA, /*is_hybrid=*/true) == 16u);

		uint32_t mlen = 0u;
		auto hit = pc.find_best_match(qA, /*is_hybrid=*/true, mlen);
		assert(hit != nullptr && mlen == 16u);
		assert(hit->primary_snap.payload == make_synth_snap(16u, 2048u, 1u).payload);
		assert(pc.stats().disk_hits == 0u); /* deferred until record_hit() */
		pc.record_hit(hit, mlen);
		assert(pc.stats().disk_hits == 1u);
		assert(pc.stats().disk_writes == 2u); /* kB spilled when kA promoted */

		/* Second lookup hits hot RAM (disk_hits unchanged) */
		auto hit2 = pc.find_best_match(qA, /*is_hybrid=*/true, mlen);
		assert(hit2 != nullptr && mlen == 16u);
		pc.record_hit(hit2, mlen);
		assert(pc.stats().disk_hits == 1u);
	}

	/* 2. Re-dirty hot RAM entry when GC evicts its backing .cpx file (Finding #2) */
	{
		ScopedTempDir td_rd;
		PrefixCacheConfig rcfg = cfg;
		rcfg.max_slots           = 1u;
		rcfg.disk.dir            = (td_rd.path / "rd").string();
		rcfg.disk.max_disk_bytes = 3500u; /* fits 1 entry (~2.2 KiB), evicts on 2nd */

		const auto kA = make_seq(16u, 10);
		const auto kB = make_seq(16u, 500);
		{
			PrefixCache pc(rcfg);
			pc.insert(kA, make_synth_snap(16u, 2048u, 1u), StateSnapshot{});
			::usleep(15000);
			pc.insert(kB, make_synth_snap(16u, 2048u, 2u), StateSnapshot{}); /* spills kA */
			::usleep(15000);

			/* Promote kA -> spills kB -> global GC evicts kA.cpx -> kA MUST become dirty again! */
			auto qA = kA;
			qA.push_back(77);
			uint32_t mlen = 0u;
			auto hit = pc.find_best_match(qA, /*is_hybrid=*/true, mlen);
			assert(hit != nullptr && mlen == 16u);
			pc.record_hit(hit, mlen);

			/* flush_to_disk() must persist kA (now dirty again) */
			assert(pc.flush_to_disk(5000u) == 1u);
		}
		PrefixCache pc2(rcfg);
		auto qA = kA;
		qA.push_back(77);
		uint32_t mlen = 0u;
		auto hit = pc2.find_best_match(qA, /*is_hybrid=*/true, mlen);
		assert(hit != nullptr && mlen == 16u);
	}

	/* 3. Min cold match threshold prevents loading multi-token entry for tiny partial overlap (Finding #3) */
	{
		ScopedTempDir td_mc;
		PrefixCacheConfig mcfg = cfg;
		mcfg.max_slots             = 1u;
		mcfg.min_cold_match_tokens = 16u;
		mcfg.disk.dir              = (td_mc.path / "mc").string();

		PrefixCache pc(mcfg);
		const auto kLong = make_seq(64u, 100);
		pc.insert(kLong, make_synth_snap(64u, 2048u, 7u), StateSnapshot{});
		assert(pc.flush_to_disk(5000u) == 1u);
		pc.clear(/*include_disk=*/false);

		/* Only 3 shared tokens -> below min_cold_match_tokens (16) -> must NOT read SSD */
		std::vector<int32_t> tiny_q = {100, 101, 102, 9999, 9998};
		assert(pc.peek_best_match_len(tiny_q, /*is_hybrid=*/false) == 0u);
		uint32_t mlen = 0u;
		assert(pc.find_best_match(tiny_q, /*is_hybrid=*/false, mlen) == nullptr);

		/* 20 shared tokens -> >= 16 -> loads from SSD */
		std::vector<int32_t> good_q(kLong.begin(), kLong.begin() + 20u);
		good_q.push_back(9999);
		assert(pc.peek_best_match_len(good_q, /*is_hybrid=*/false) == 20u);
		auto hit = pc.find_best_match(good_q, /*is_hybrid=*/false, mlen);
		assert(hit != nullptr && mlen == 20u);
		pc.record_hit(hit, mlen);
		assert(pc.stats().disk_hits == 1u);
	}

	/* 4. History spacing superseding (pure-attention vs hybrid + secondary protection) */
	{
		ScopedTempDir td_sp;
		PrefixCacheConfig scfg = cfg;
		scfg.max_slots        = 1u;
		scfg.history_spacing  = 512u;
		scfg.is_hybrid        = false;
		scfg.disk.dir         = (td_sp.path / "sp").string();

		PrefixCache pc(scfg);
		pc.insert(make_seq(100u, 1), make_synth_snap(100u, 1024u, 1u), StateSnapshot{});
		pc.insert(make_seq(250u, 1), make_synth_snap(250u, 1024u, 2u), StateSnapshot{});
		assert(pc.stats().disk_writes == 0u);

		pc.insert(make_seq(800u, 1), make_synth_snap(800u, 1024u, 3u), StateSnapshot{});
		assert(pc.stats().disk_writes == 1u);

		/* Entry WITH secondary_snap is NOT suppressed by a target-only longer extension */
		pc.clear(/*include_disk=*/true);
		const auto kSec = make_seq(100u, 5000);
		pc.insert(kSec, make_synth_snap(100u, 1024u, 4u), make_synth_snap(100u, 512u, 5u));
		pc.insert(make_seq(200u, 5000), make_synth_snap(200u, 1024u, 6u), StateSnapshot{});
		assert(pc.stats().disk_writes == 2u);

		/* Re-inserting kSec target-only must NOT overwrite the secondary-bearing .cpx on SSD (Finding #5) */
		pc.insert(kSec, make_synth_snap(100u, 1024u, 4u), StateSnapshot{});
		const uint64_t writes_before_sec_evict = pc.stats().disk_writes;
		pc.insert(make_seq(100u, 9000), make_synth_snap(100u, 1024u, 9u), StateSnapshot{});
		assert(pc.stats().disk_writes == writes_before_sec_evict); /* kSec spill skipped to preserve SSD secondary */
		auto qSec = kSec;
		qSec.push_back(77);
		uint32_t mlen = 0u;
		auto hit_sec = pc.find_best_match(qSec, /*is_hybrid=*/true, mlen, PrefixEntryNeeds::Secondary);
		assert(hit_sec != nullptr && !hit_sec->secondary_snap.empty());

		/* Hybrid model (is_hybrid = true) NEVER drops shorter system-prompt anchor checkpoint (Finding #4) */
		ScopedTempDir td_hyb;
		PrefixCacheConfig hcfg = scfg;
		hcfg.is_hybrid = true;
		hcfg.disk.dir  = (td_hyb.path / "hyb").string();
		PrefixCache hpc(hcfg);
		hpc.insert(make_seq(100u, 1), make_synth_snap(100u, 1024u, 1u), StateSnapshot{});
		hpc.insert(make_seq(250u, 1), make_synth_snap(250u, 1024u, 2u), StateSnapshot{});
		assert(hpc.stats().disk_writes == 1u); /* len-100 anchor preserved on SSD */
	}

	/* 5. Flush on shutdown + reopen + clear() semantics */
	{
		ScopedTempDir td_fl;
		PrefixCacheConfig fcfg = cfg;
		fcfg.max_slots        = 4u;
		fcfg.history_spacing  = 0u;
		fcfg.disk.dir         = (td_fl.path / "fl").string();

		const auto k1 = make_seq(24u, 10);
		const auto k2 = make_seq(40u, 500);
		{
			PrefixCache pc1(fcfg);
			pc1.insert(k1, make_synth_snap(24u, 2048u, 10u), StateSnapshot{});
			pc1.insert(k2, make_synth_snap(40u, 2048u, 20u), StateSnapshot{});
			assert(pc1.stats().disk_writes == 0u);
			assert(pc1.flush_to_disk(5000u) == 2u);
			assert(pc1.flush_to_disk(5000u) == 0u);
		}

		PrefixCache pc2(fcfg);
		assert(pc2.stats().entries == 0u);
		assert(pc2.stats().disk_entries == 2u);

		std::vector<int32_t> partial_q(k2.begin(), k2.begin() + 20u);
		partial_q.push_back(77777);
		assert(pc2.peek_best_match_len(partial_q, /*is_hybrid=*/false) == 20u);
		uint32_t mlen = 0u;
		auto hit = pc2.find_best_match(partial_q, /*is_hybrid=*/false, mlen);
		assert(hit != nullptr && mlen == 20u);
		pc2.record_hit(hit, mlen);
		assert(pc2.stats().disk_hits == 1u);

		pc2.clear();
		assert(pc2.stats().entries == 0u);
		assert(pc2.stats().disk_entries == 2u);
		pc2.clear(/*include_disk=*/true);
		assert(pc2.stats().disk_entries == 0u);
	}
}

/*
 * Same-GPU speculative MTP keeps the MTP rows and the boundary hidden state in the primary snapshot
 * (PrefixEntryNeeds::MtpPrimary). Such entries must be preferred over longer target-only ones in RAM and on SSD,
 * survive a target-only re-insert, never be superseded by a target-only extension, and keep their flag in the
 * cold index after a restart.
 */
void test_prefix_cache_mtp_primary_needs()
{
	const auto kM = make_seq(32u, 7000);
	auto       kT = kM;
	for (int32_t i = 0; i < 16; ++i)
		kT.push_back(9000 + i);
	auto q = kT;
	q.push_back(42);

	/* RAM tier */
	{
		PrefixCache pc(4u, 64ull * 1024ull * 1024ull);
		pc.insert(kM, make_synth_snap(32u, 1024u, 1u, /*with_ple_and_mtp=*/true), StateSnapshot{});
		pc.insert(kT, make_synth_snap(48u, 1024u, 2u), StateSnapshot{});
		uint32_t mlen = 0u;
		auto any = pc.find_best_match(q, /*is_hybrid=*/true, mlen);
		assert(any != nullptr && mlen == 48u);
		auto mtp = pc.find_best_match(q, /*is_hybrid=*/true, mlen, PrefixEntryNeeds::MtpPrimary);
		assert(mtp != nullptr && mlen == 32u && !mtp->primary_snap.mtp_boundary_h.empty());
		assert(pc.find_best_match(q, /*is_hybrid=*/true, mlen, PrefixEntryNeeds::Secondary) == nullptr);

		/* A batched target-only turn re-inserting kM keeps the MTP state. */
		pc.insert(kM, make_synth_snap(32u, 1024u, 3u), StateSnapshot{});
		mtp = pc.find_best_match(q, /*is_hybrid=*/true, mlen, PrefixEntryNeeds::MtpPrimary);
		assert(mtp != nullptr && mlen == 32u && !mtp->primary_snap.mtp_boundary_h.empty());
	}

	/* SSD tier */
	ScopedTempDir td;
	PrefixCacheConfig cfg;
	cfg.max_slots                  = 1u;
	cfg.max_bytes                  = 64ull * 1024ull * 1024ull;
	cfg.history_spacing            = 512u;
	cfg.is_hybrid                  = false;
	cfg.disk.dir                   = (td.path / "mtp").string();
	cfg.disk.namespace_hash        = sha256_prefix16("ns-mtp", 6u);
	cfg.disk.max_disk_bytes        = 64ull * 1024ull * 1024ull;
	cfg.disk.max_daily_write_bytes = 0u;
	{
		PrefixCache pc(cfg);
		assert(pc.disk_enabled());
		pc.insert(kM, make_synth_snap(32u, 1024u, 4u, /*with_ple_and_mtp=*/true), StateSnapshot{});
		pc.insert(kT, make_synth_snap(48u, 1024u, 5u), StateSnapshot{});
		/* kM is evicted and NOT superseded by the target-only extension kT. */
		assert(pc.stats().disk_writes == 1u);
		pc.insert(make_seq(32u, 50000), make_synth_snap(32u, 1024u, 6u), StateSnapshot{});
		assert(pc.stats().disk_writes == 2u);
	}
	{
		PrefixCache pc2(cfg);
		uint32_t mlen = 0u;
		auto mtp = pc2.find_best_match(q, /*is_hybrid=*/false, mlen, PrefixEntryNeeds::MtpPrimary);
		assert(mtp != nullptr && mlen == 32u && mtp->promoted_from_disk);
		assert(!mtp->primary_snap.mtp_boundary_h.empty());
		assert(pc2.peek_best_match_len(q, /*is_hybrid=*/false, PrefixEntryNeeds::MtpPrimary) == 32u);
		assert(pc2.peek_best_match_len(q, /*is_hybrid=*/false) == 48u);
	}
}

void test_concurrent_stress()
{
	ScopedTempDir td;
	PrefixCacheConfig cfg;
	cfg.max_slots                  = 2u;
	cfg.max_bytes                  = 1024ull * 1024ull;
	cfg.history_spacing            = 0u;
	cfg.disk.dir                   = (td.path / "stress").string();
	cfg.disk.namespace_hash        = sha256_prefix16("ns-stress", 9u);
	cfg.disk.max_disk_bytes        = 32ull * 1024ull;
	cfg.disk.max_daily_write_bytes = 0u;

	PrefixCache pc(cfg);
	std::atomic<bool> stop{false};

	std::thread writer([&]() {
		for (int i = 0; i < 40; ++i) {
			pc.insert(make_seq(24u, 1000 + i * 32),
				  make_synth_snap(24u, 4096u, static_cast<uint8_t>(i)),
				  StateSnapshot{});
		}
		stop.store(true, std::memory_order_release);
	});
	std::thread reader([&]() {
		int iter = 0;
		while (!stop.load(std::memory_order_acquire)) {
			auto q = make_seq(24u, 1000 + (iter % 10) * 32);
			q.push_back(99999);
			uint32_t mlen = 0u;
			auto h = pc.find_best_match(q, /*is_hybrid=*/true, mlen);
			if (h)
				pc.record_hit(h, mlen);
			(void)pc.stats();
			++iter;
		}
	});
	std::thread flusher([&]() {
		while (!stop.load(std::memory_order_acquire)) {
			(void)pc.flush_to_disk(200u);
			::usleep(2000);
		}
	});

	writer.join();
	reader.join();
	flusher.join();
	pc.clear(/*include_disk=*/true);
	assert(pc.stats().entries == 0u);
	assert(pc.stats().disk_entries == 0u);
}

void test_v3_recurrent_state_cpx_round_trip()
{
	ScopedTempDir td;
	const std::vector<int32_t> toks = make_seq(32u, 42);

	/* Build two v3 snapshots (Bf16 and Q8_0 cached state) in distinct namespaces and verify round-trip + isolation. */
	const char *ns_labels[2] = {"ns-rec-state:bf16", "ns-rec-state:q8_0"};
	const RecurrentStateFormat fmts[2] = {RecurrentStateFormat::Bf16, RecurrentStateFormat::Q8_0};
	std::vector<uint8_t> saved_payloads[2];

	for (int k = 0; k < 2; k++) {
		PrefixDiskConfig cfg;
		cfg.dir              = (td.path / "v3cache").string();
		cfg.namespace_hash   = sha256_prefix16(ns_labels[k], std::strlen(ns_labels[k]));
		cfg.portable_pure_kv = false;
		cfg.max_disk_bytes   = 16ull * 1024ull * 1024ull;

		PrefixDiskStore store;
		std::vector<ColdIndexEntry> idx;
		assert(store.open(cfg, idx) == 0);
		assert(idx.empty()); /* distinct namespace must not see prior format's entries */

		StateSnapshot snap;
		snap.seq_len = 32u;
		StateSnapshotHeader hdr{};
		hdr.magic     = kSnapMagicCpu;
		hdr.version   = 3u;
		hdr.seq_len   = 32u;
		hdr.kv_type_k = static_cast<uint32_t>(KvCacheType::TQ4);
		hdr.kv_type_v = static_cast<uint32_t>(KvCacheType::TQ3);
		StateSnapshotHeaderV3Ext ext{};
		ext.state_format = static_cast<uint32_t>(fmts[k]);
		ext.reserved     = 0u;
		snap.payload.resize(sizeof(hdr) + sizeof(ext) + 256u);
		std::memcpy(snap.payload.data(), &hdr, sizeof(hdr));
		std::memcpy(snap.payload.data() + sizeof(hdr), &ext, sizeof(ext));
		for (size_t i = 0u; i < 256u; i++)
			snap.payload[sizeof(hdr) + sizeof(ext) + i] = static_cast<uint8_t>((i * 7u + k * 53u) & 0xFFu);
		saved_payloads[k] = snap.payload;

		ColdIndexEntry entry{};
		bool           skipped = false;
		assert(store.put(toks, snap, StateSnapshot{}, entry, skipped) == 0 && !skipped);

		StateSnapshot got_p, got_s;
		bool          corrupt = false;
		assert(store.get(entry.filename, toks, got_p, got_s, corrupt) == 0 && !corrupt);
		assert(got_p.payload == saved_payloads[k]);
		StateSnapshotHeader      gh{};
		StateSnapshotHeaderV3Ext ge{};
		std::memcpy(&gh, got_p.payload.data(), sizeof(gh));
		std::memcpy(&ge, got_p.payload.data() + sizeof(gh), sizeof(ge));
		assert(gh.version == 3u && ge.state_format == static_cast<uint32_t>(fmts[k]));
	}
}

void test_slot_filename_validation()
{
	/* Positive cases */
	assert(is_valid_slot_filename("a"));
	assert(is_valid_slot_filename("Z9"));
	assert(is_valid_slot_filename("slot_01-v2.cpx"));
	assert(is_valid_slot_filename("My.Slot-Name_42"));
	assert(is_valid_slot_filename(std::string(128u, 'a')));

	/* Negative cases */
	assert(!is_valid_slot_filename(""));
	assert(!is_valid_slot_filename(std::string(129u, 'a')));
	assert(!is_valid_slot_filename("."));
	assert(!is_valid_slot_filename(".."));
	assert(!is_valid_slot_filename(".hidden"));
	assert(!is_valid_slot_filename("-leading-dash"));
	assert(!is_valid_slot_filename("_leading_under"));
	assert(!is_valid_slot_filename("a..b"));
	assert(!is_valid_slot_filename("slot..cpx"));
	assert(!is_valid_slot_filename("sub/slot.cpx"));
	assert(!is_valid_slot_filename("sub\\slot.cpx"));
	assert(!is_valid_slot_filename("slot name.cpx"));
	assert(!is_valid_slot_filename("slot!name"));
	assert(!is_valid_slot_filename(std::string_view("slot\0name", 9u)));
}

void test_standalone_cpx_file_helpers()
{
	ScopedTempDir td;
	const Digest16 ns1 = sha256_prefix16("slot-ns-1", 9u);
	const Digest16 ns2 = sha256_prefix16("slot-ns-2", 9u);

	const auto tokens = make_seq(24u, 300);
	auto pri = make_synth_snap(24u, 2048u, 17u, /*with_ple_and_mtp=*/true);
	pri.mrope_delta = -3;
	auto sec = make_synth_snap(24u, 512u, 83u, /*with_ple_and_mtp=*/true);
	sec.mrope_delta = 5;

	const fs::path slot_path = td.path / "session_slot.cpx";
	std::string err;
	uint64_t written = 0u;

	/* Reject empty tokens or empty primary snapshot */
	assert(write_cpx_file(slot_path.string(), ns1, false, {}, pri, sec, &written, &err) == -EINVAL);
	assert(written == 0u);
	assert(write_cpx_file(slot_path.string(), ns1, false, tokens, StateSnapshot{}, sec, &written, &err) == -EINVAL);

	/* Write v2 CPX with secondary, MRoPE deltas, PLE tokens, and MTP boundary state */
	assert(write_cpx_file(slot_path.string(), ns1, /*portable_pure_kv=*/true,
			      tokens, pri, sec, &written, &err) == 0);
	assert(written > sizeof(CpxFileHeader) + sizeof(CpxFileHeaderV2Ext) + 2048u + 512u);

	struct stat st{};
	assert(::lstat(slot_path.c_str(), &st) == 0);
	assert(S_ISREG(st.st_mode) && (st.st_mode & 0777) == 0600);

	/* Round-trip read verification */
	std::vector<int32_t> got_tokens;
	StateSnapshot got_pri, got_sec;
	uint64_t bytes_read = 0u;
	assert(read_cpx_file(slot_path.string(), ns1, got_tokens, got_pri, got_sec,
			     &bytes_read, &err) == 0);
	assert(bytes_read == written);
	assert(got_tokens == tokens);
	assert(got_pri.seq_len == pri.seq_len);
	assert(got_pri.mtp_seq_len == pri.mtp_seq_len);
	assert(got_pri.mrope_delta == -3);
	assert(got_pri.payload == pri.payload);
	assert(got_pri.ple_tail_tokens == pri.ple_tail_tokens);
	assert(got_pri.mtp_boundary_h == pri.mtp_boundary_h);
	assert(got_sec.seq_len == sec.seq_len);
	assert(got_sec.mtp_seq_len == sec.mtp_seq_len);
	assert(got_sec.mrope_delta == 5);
	assert(got_sec.payload == sec.payload);
	assert(got_sec.ple_tail_tokens == sec.ple_tail_tokens);
	assert(got_sec.mtp_boundary_h == sec.mtp_boundary_h);

	/* Missing file -> -ENOENT */
	assert(read_cpx_file((td.path / "missing.cpx").string(), ns1,
			     got_tokens, got_pri, got_sec, &bytes_read, &err) == -ENOENT);
	assert(got_tokens.empty() && got_pri.empty() && got_sec.empty());

	/* Namespace hash mismatch -> -EINVAL */
	assert(read_cpx_file(slot_path.string(), ns2,
			     got_tokens, got_pri, got_sec, &bytes_read, &err) == -EINVAL);
	assert(!err.empty());
	assert(got_tokens.empty() && got_pri.empty() && got_sec.empty());

	/* Symlink rejection (-ELOOP) on both read and write (existing and dangling) */
	const fs::path link_to_file = td.path / "link_slot.cpx";
	fs::create_symlink(slot_path, link_to_file);
	assert(read_cpx_file(link_to_file.string(), ns1,
			     got_tokens, got_pri, got_sec, &bytes_read, &err) == -ELOOP);
	assert(write_cpx_file(link_to_file.string(), ns1, false,
			      tokens, pri, sec, &written, &err) == -ELOOP);

	const fs::path dangling_link = td.path / "dangling_slot.cpx";
	fs::create_symlink(td.path / "does_not_exist.cpx", dangling_link);
	assert(write_cpx_file(dangling_link.string(), ns1, false,
			      tokens, pri, sec, &written, &err) == -ELOOP);

	/* Directory target rejected (-EISDIR on write, -EINVAL on read) */
	const fs::path subdir = td.path / "adir";
	fs::create_directories(subdir);
	assert(write_cpx_file(subdir.string(), ns1, false,
			      tokens, pri, sec, &written, &err) == -EISDIR);
	assert(read_cpx_file(subdir.string(), ns1,
			     got_tokens, got_pri, got_sec, &bytes_read, &err) == -EINVAL);

	/* Atomic overwrite of existing regular file (also tests v1 without secondary/MRoPE) */
	const auto v1_tokens = make_seq(12u, 77);
	const auto v1_pri    = make_synth_snap(12u, 1024u, 5u, /*with_ple_and_mtp=*/false);
	assert(write_cpx_file(slot_path.string(), ns1, false,
			      v1_tokens, v1_pri, StateSnapshot{}, &written, &err) == 0);
	assert(read_cpx_file(slot_path.string(), ns1,
			     got_tokens, got_pri, got_sec, &bytes_read, &err) == 0);
	assert(got_tokens == v1_tokens);
	assert(got_pri.mrope_delta == 0 && got_pri.payload == v1_pri.payload);
	assert(got_sec.empty());

	/* Corrupted payload byte -> -EIO */
	const fs::path corrupt_path = td.path / "corrupt.cpx";
	fs::copy_file(slot_path, corrupt_path);
	{
		int fd = ::open(corrupt_path.c_str(), O_RDWR);
		assert(fd >= 0);
		uint8_t b = 0u;
		const off_t off = static_cast<off_t>(sizeof(CpxFileHeader) + 64u);
		assert(::pread(fd, &b, 1u, off) == 1);
		b ^= 0xFFu;
		assert(::pwrite(fd, &b, 1u, off) == 1);
		::close(fd);
	}
	assert(read_cpx_file(corrupt_path.string(), ns1,
			     got_tokens, got_pri, got_sec, &bytes_read, &err) == -EIO);

	/* Truncated file -> -EIO */
	const fs::path trunc_path = td.path / "trunc.cpx";
	fs::copy_file(slot_path, trunc_path);
	fs::resize_file(trunc_path, written - 1u);
	assert(read_cpx_file(trunc_path.string(), ns1,
			     got_tokens, got_pri, got_sec, &bytes_read, &err) == -EIO);

	/* Corrupted magic -> -EINVAL */
	const fs::path bad_magic_path = td.path / "bad_magic.cpx";
	fs::copy_file(slot_path, bad_magic_path);
	{
		int fd = ::open(bad_magic_path.c_str(), O_RDWR);
		assert(fd >= 0);
		const uint32_t bad_magic = 0xDEADBEEFu;
		assert(::pwrite(fd, &bad_magic, sizeof(bad_magic), 0) == sizeof(bad_magic));
		::close(fd);
	}
	assert(read_cpx_file(bad_magic_path.string(), ns1,
			     got_tokens, got_pri, got_sec, &bytes_read, &err) == -EINVAL);
}

void test_model_config_forward_identity()
{
	auto hash_cfg = [](const cinder::ModelConfig &c) {
		std::vector<uint8_t> buf;
		c.append_forward_identity(buf);
		return cinder::sha256_bytes(buf.data(), buf.size());
	};

	cinder::ModelConfig base{};
	base.arch = cinder::ArchKind::Qwen35;
	base.vocab_size = 151936u;
	base.n_layers = 4u;
	base.d_model = 256u;
	const auto h0 = hash_cfg(base);

	/* Determinism check */
	assert(hash_cfg(base) == h0);

	/* M-RoPE & vision token ID fields MUST perturb the digest */
	{
		auto c = base;
		c.mrope.enabled = true;
		const auto h1 = hash_cfg(c);
		assert(h1 != h0);

		auto ci = c;
		ci.mrope.interleaved = true;
		assert(hash_cfg(ci) != h1);

		auto cs0 = c;
		cs0.mrope.section[0] = 16u;
		assert(hash_cfg(cs0) != h1);

		auto cs1 = c;
		cs1.mrope.section[1] = 24u;
		assert(hash_cfg(cs1) != h1);

		auto cs2 = c;
		cs2.mrope.section[2] = 24u;
		assert(hash_cfg(cs2) != h1);
	}
	{
		auto c = base;
		c.image_token_id = 151655;
		assert(hash_cfg(c) != h0);
	}
	{
		auto c = base;
		c.vision_start_token_id = 151652;
		assert(hash_cfg(c) != h0);
	}
	{
		auto c = base;
		c.vision_end_token_id = 151653;
		assert(hash_cfg(c) != h0);
	}
	{
		auto c = base;
		c.ffn_act = cinder::FfnActivation::GeluTanh;
		assert(hash_cfg(c) != h0);
	}
	/* Audio-VLM config & framing token IDs MUST perturb the digest */
	{
		auto c = base;
		c.audio_vlm.arch = cinder::AudioVlmArch::Gemma4Conformer;
		const auto ha = hash_cfg(c);
		assert(ha != h0);

		auto cf = c;
		cf.audio_vlm.f_max_hz = 8000.0f;
		assert(hash_cfg(cf) != ha);

		auto cc = c;
		cc.audio_vlm.use_clipped_linears = false;
		assert(hash_cfg(cc) != ha);

		auto ca = c;
		ca.audio_vlm.audio_token_id = 258881;
		assert(hash_cfg(ca) != ha);

		auto cb = c;
		cb.audio_vlm.boa_token_id = 256000;
		assert(hash_cfg(cb) != ha);

		auto ce = c;
		ce.audio_vlm.eoa_token_id = 256001;
		assert(hash_cfg(ce) != ha);
	}
}

void corrupt_all_cpx_payloads(const fs::path &ns_dir)
{
	for (const auto &ent : fs::directory_iterator(ns_dir)) {
		if (!ent.is_regular_file() || ent.path().extension() != ".cpx")
			continue;
		int fd = ::open(ent.path().c_str(), O_RDWR);
		assert(fd >= 0);
		struct stat st{};
		assert(::fstat(fd, &st) == 0 && st.st_size > 1);
		uint8_t b = 0u;
		const off_t off = st.st_size - 1;
		assert(::pread(fd, &b, 1u, off) == 1);
		b ^= 0xFFu;
		assert(::pwrite(fd, &b, 1u, off) == 1);
		::close(fd);
	}
}

void test_prefix_cache_select_best_candidate()
{
	const auto make_entry = [](const std::vector<int32_t> &toks, uint8_t seed) {
		auto e = std::make_shared<PrefixCacheEntry>();
		e->tokens = toks;
		e->primary_snap = make_synth_snap(static_cast<uint32_t>(toks.size()), 2048u, seed);
		return e;
	};

	const auto base_cfg = [](const fs::path &dir, const char *ns_label) {
		PrefixCacheConfig cfg;
		cfg.max_slots = 1u;
		cfg.max_bytes = 64ull * 1024ull * 1024ull;
		cfg.history_spacing = 0u;
		cfg.min_cold_match_tokens = 16u;
		cfg.disk.dir = dir.string();
		cfg.disk.namespace_hash = sha256_prefix16(ns_label, std::strlen(ns_label));
		cfg.disk.max_disk_bytes = 64ull * 1024ull * 1024ull;
		cfg.disk.max_daily_write_bytes = 0u;
		return cfg;
	};

	/* 1. Equal or longer retained_entry suppresses SSD read, RAM promotion, and RAM eviction. */
	{
		ScopedTempDir td;
		PrefixCacheConfig cfg = base_cfg(td.path / "ret_eq", "ns-ret-eq");
		const std::string ns_hex =
			hex_encode(cfg.disk.namespace_hash.data(), cfg.disk.namespace_hash.size());
		const fs::path ns_dir = fs::path(cfg.disk.dir) / ns_hex;

		const auto kCold = make_seq(32u, 100);
		const auto kHot = make_seq(16u, 5000);
		{
			PrefixCache pc(cfg);
			pc.insert(kCold, make_synth_snap(32u, 2048u, 1u), StateSnapshot{});
			assert(pc.flush_to_disk(5000u) == 1u);
		}
		/* Corrupt the cold .cpx file on disk: any disk_->get() call would purge it. */
		corrupt_all_cpx_payloads(ns_dir);

		PrefixCache pc(cfg);
		assert(pc.stats().disk_entries == 1u);
		pc.insert(kHot, make_synth_snap(16u, 2048u, 2u), StateSnapshot{});

		auto prompt = kCold;
		prompt.push_back(9999);
		const auto retained_eq = make_entry(kCold, 3u);
		PrefixSelectionInputs in_eq{};
		in_eq.retained_entry = retained_eq;
		in_eq.retained_match_len = 32u;

		const auto res_eq = pc.select_best_candidate(prompt, /*is_hybrid=*/false,
		                                             PrefixEntryNeeds::Primary, in_eq);
		assert(res_eq.source == PrefixCandidateSource::Retained);
		assert(res_eq.entry.get() == retained_eq.get());
		assert(res_eq.match_len == 32u);
		assert(pc.stats().disk_hits == 0u);
		assert(pc.stats().disk_corrupt_purges == 0u);
		assert(pc.stats().disk_entries == 1u);

		/* Longer retained entry also suppresses SSD read and leaves hot RAM intact. */
		auto kLonger = kCold;
		kLonger.push_back(132);
		kLonger.push_back(133);
		auto prompt_longer = kLonger;
		prompt_longer.push_back(9999);
		const auto retained_long = make_entry(kLonger, 4u);
		PrefixSelectionInputs in_long{};
		in_long.retained_entry = retained_long;
		in_long.retained_match_len = 34u;

		const auto res_long = pc.select_best_candidate(prompt_longer, /*is_hybrid=*/true,
		                                               PrefixEntryNeeds::Primary, in_long);
		assert(res_long.source == PrefixCandidateSource::Retained);
		assert(res_long.entry.get() == retained_long.get());
		assert(res_long.match_len == 34u);
		assert(pc.stats().disk_hits == 0u);
		assert(pc.stats().disk_corrupt_purges == 0u);

		auto qHot = kHot;
		qHot.push_back(8888);
		const auto hot_res = pc.select_best_candidate(qHot, /*is_hybrid=*/true,
		                                              PrefixEntryNeeds::Primary,
		                                              PrefixSelectionInputs{});
		assert(hot_res.source == PrefixCandidateSource::Ram);
		assert(hot_res.match_len == 16u);
		assert(hot_res.entry->tokens == kHot);
	}

	/* 2. Equal or longer vram_matched_len suppresses SSD read and returns VramCow,
	 *    and tie-breaking between VramCow, Retained, and Ram is exact. */
	{
		ScopedTempDir td;
		PrefixCacheConfig cfg = base_cfg(td.path / "vram", "ns-vram");
		const std::string ns_hex =
			hex_encode(cfg.disk.namespace_hash.data(), cfg.disk.namespace_hash.size());
		const fs::path ns_dir = fs::path(cfg.disk.dir) / ns_hex;

		const auto kCold = make_seq(32u, 200);
		{
			PrefixCache pc(cfg);
			pc.insert(kCold, make_synth_snap(32u, 2048u, 1u), StateSnapshot{});
			assert(pc.flush_to_disk(5000u) == 1u);
		}
		corrupt_all_cpx_payloads(ns_dir);

		PrefixCache pc(cfg);
		auto prompt = kCold;
		prompt.push_back(9999);

		PrefixSelectionInputs in_vram{};
		in_vram.vram_matched_len = 32u;
		const auto res_vram = pc.select_best_candidate(prompt, /*is_hybrid=*/false,
		                                               PrefixEntryNeeds::Primary, in_vram);
		assert(res_vram.source == PrefixCandidateSource::VramCow);
		assert(res_vram.entry == nullptr);
		assert(res_vram.match_len == 32u);
		assert(pc.stats().disk_corrupt_purges == 0u);
		assert(pc.stats().disk_entries == 1u);

		/* VRAM CoW beats equal Retained; RAM beats equal Retained; Retained beats shorter RAM. */
		const auto kRam24 = make_seq(24u, 200);
		pc.insert(kRam24, make_synth_snap(24u, 2048u, 5u), StateSnapshot{});

		PrefixSelectionInputs in_tie_vram{};
		in_tie_vram.vram_matched_len = 24u;
		in_tie_vram.retained_entry = make_entry(kRam24, 6u);
		in_tie_vram.retained_match_len = 24u;
		const auto r_tie_vram = pc.select_best_candidate(
			prompt, /*is_hybrid=*/false, PrefixEntryNeeds::Primary, in_tie_vram);
		assert(r_tie_vram.source == PrefixCandidateSource::VramCow);
		assert(r_tie_vram.match_len == 24u);

		PrefixSelectionInputs in_tie_ram{};
		in_tie_ram.retained_entry = make_entry(kRam24, 6u);
		in_tie_ram.retained_match_len = 24u;
		const auto r_tie_ram = pc.select_best_candidate(
			prompt, /*is_hybrid=*/false, PrefixEntryNeeds::Primary, in_tie_ram);
		assert(r_tie_ram.source == PrefixCandidateSource::Ram);
		assert(r_tie_ram.match_len == 24u);

		const auto kRet28 = make_seq(28u, 200);
		const auto ret28 = make_entry(kRet28, 7u);
		PrefixSelectionInputs in_ret_wins{};
		in_ret_wins.retained_entry = ret28;
		in_ret_wins.retained_match_len = 28u;
		const auto r_ret_wins = pc.select_best_candidate(
			prompt, /*is_hybrid=*/false, PrefixEntryNeeds::Primary, in_ret_wins);
		assert(r_ret_wins.source == PrefixCandidateSource::Retained);
		assert(r_ret_wins.entry.get() == ret28.get());
		assert(r_ret_wins.match_len == 28u);
		assert(pc.stats().disk_corrupt_purges == 0u);
	}

	/* 3. Strictly longer cold SSD entry beating retained_match_len + min_cold_match_tokens loads from SSD. */
	{
		ScopedTempDir td;
		PrefixCacheConfig cfg = base_cfg(td.path / "promote", "ns-promote");
		const auto kCold64 = make_seq(64u, 300);
		const auto kRet32 = make_seq(32u, 300);
		const auto ret32 = make_entry(kRet32, 8u);

		PrefixCache pc(cfg);
		pc.insert(kCold64, make_synth_snap(64u, 2048u, 9u), StateSnapshot{});
		assert(pc.flush_to_disk(5000u) == 1u);
		pc.clear(/*include_disk=*/false);

		/* Gain of only 8 tokens (40 - 32 < 16) suppresses SSD load and returns Retained. */
		auto prompt40 = make_seq(40u, 300);
		prompt40.push_back(9999);
		PrefixSelectionInputs in{};
		in.retained_entry = ret32;
		in.retained_match_len = 32u;
		const auto r_small_gain = pc.select_best_candidate(prompt40, /*is_hybrid=*/false,
		                                                   PrefixEntryNeeds::Primary, in);
		assert(r_small_gain.source == PrefixCandidateSource::Retained);
		assert(r_small_gain.entry.get() == ret32.get());
		assert(r_small_gain.match_len == 32u);
		assert(pc.stats().entries == 0u);

		/* Gain of 32 tokens (64 - 32 >= 16) promotes cold SSD entry and returns Disk. */
		auto prompt64 = kCold64;
		prompt64.push_back(9999);
		const auto r_disk = pc.select_best_candidate(prompt64, /*is_hybrid=*/false,
		                                             PrefixEntryNeeds::Primary, in);
		assert(r_disk.source == PrefixCandidateSource::Disk);
		assert(r_disk.entry != nullptr && r_disk.entry->promoted_from_disk);
		assert(r_disk.match_len == 64u);
		pc.record_hit(r_disk.entry, r_disk.match_len);
		assert(pc.stats().disk_hits == 1u);
	}

	/* 4. Corrupt longer cold SSD entry falls back cleanly to Retained (not None). */
	{
		ScopedTempDir td;
		PrefixCacheConfig cfg = base_cfg(td.path / "corrupt_fb", "ns-corrupt-fb");
		const std::string ns_hex =
			hex_encode(cfg.disk.namespace_hash.data(), cfg.disk.namespace_hash.size());
		const fs::path ns_dir = fs::path(cfg.disk.dir) / ns_hex;

		const auto kCold64 = make_seq(64u, 400);
		const auto kRet32 = make_seq(32u, 400);
		const auto ret32 = make_entry(kRet32, 10u);
		{
			PrefixCache pc(cfg);
			pc.insert(kCold64, make_synth_snap(64u, 2048u, 11u), StateSnapshot{});
			assert(pc.flush_to_disk(5000u) == 1u);
		}
		corrupt_all_cpx_payloads(ns_dir);

		PrefixCache pc(cfg);
		assert(pc.stats().disk_entries == 1u);
		auto prompt64 = kCold64;
		prompt64.push_back(9999);

		PrefixSelectionInputs in{};
		in.retained_entry = ret32;
		in.retained_match_len = 32u;
		const auto r_fb = pc.select_best_candidate(prompt64, /*is_hybrid=*/false,
		                                           PrefixEntryNeeds::Primary, in);
		assert(r_fb.source == PrefixCandidateSource::Retained);
		assert(r_fb.entry.get() == ret32.get());
		assert(r_fb.match_len == 32u);
		assert(pc.stats().disk_corrupt_purges == 1u);
		assert(pc.stats().disk_entries == 0u);
	}

	/* 5. snap_match_len reducing a cold SSD candidate below retained_match_len
	 *    (and hybrid snapping reducing a candidate to 0) suppresses SSD read. */
	{
		ScopedTempDir td;
		PrefixCacheConfig cfg = base_cfg(td.path / "snap", "ns-snap");
		const std::string ns_hex =
			hex_encode(cfg.disk.namespace_hash.data(), cfg.disk.namespace_hash.size());
		const fs::path ns_dir = fs::path(cfg.disk.dir) / ns_hex;

		const auto kCold48 = make_seq(48u, 500);
		const auto kRet24 = make_seq(24u, 500);
		const auto ret24 = make_entry(kRet24, 12u);
		{
			PrefixCache pc(cfg);
			pc.insert(kCold48, make_synth_snap(48u, 2048u, 13u), StateSnapshot{});
			assert(pc.flush_to_disk(5000u) == 1u);
		}
		corrupt_all_cpx_payloads(ns_dir);

		struct SnapSpan {
			uint32_t start;
			uint32_t end;
		};
		const SnapSpan span{24u, 52u};
		const auto snap_cb = [](const void *ctx, uint32_t raw_len,
		                        bool /*is_hybrid*/) -> uint32_t {
			const auto *sp = static_cast<const SnapSpan *>(ctx);
			if (sp->start < raw_len && raw_len < sp->end)
				return sp->start;
			return raw_len;
		};

		PrefixCache pc(cfg);
		auto prompt48 = kCold48;
		prompt48.push_back(9999);

		/* Non-hybrid: cold_48 snaps to 24 == retained_24 -> suppresses SSD read. */
		PrefixSelectionInputs in_non_hyb{};
		in_non_hyb.retained_entry = ret24;
		in_non_hyb.retained_match_len = 24u;
		in_non_hyb.snap_match_len = snap_cb;
		in_non_hyb.snap_ctx = &span;
		const auto r_nh = pc.select_best_candidate(prompt48, /*is_hybrid=*/false,
		                                           PrefixEntryNeeds::Primary, in_non_hyb);
		assert(r_nh.source == PrefixCandidateSource::Retained);
		assert(r_nh.entry.get() == ret24.get());
		assert(r_nh.match_len == 24u);
		assert(pc.stats().disk_corrupt_purges == 0u);

		/* Hybrid: cold_48 snaps to 24 < 48 -> effective len becomes 0 -> suppresses SSD read! */
		PrefixSelectionInputs in_hyb{};
		in_hyb.snap_match_len = snap_cb;
		in_hyb.snap_ctx = &span;
		const auto r_hyb = pc.select_best_candidate(prompt48, /*is_hybrid=*/true,
		                                            PrefixEntryNeeds::Primary, in_hyb);
		assert(r_hyb.source == PrefixCandidateSource::None);
		assert(r_hyb.entry == nullptr);
		assert(r_hyb.match_len == 0u);
		assert(pc.stats().disk_corrupt_purges == 0u);

		/* Hybrid: retained candidate inside span also snaps to 0. */
		const auto ret30 = make_entry(make_seq(30u, 500), 14u);
		PrefixSelectionInputs in_hyb_ret{};
		in_hyb_ret.retained_entry = ret30;
		in_hyb_ret.retained_match_len = 30u;
		in_hyb_ret.snap_match_len = snap_cb;
		in_hyb_ret.snap_ctx = &span;
		const auto r_hyb_ret = pc.select_best_candidate(
			prompt48, /*is_hybrid=*/true, PrefixEntryNeeds::Primary, in_hyb_ret);
		assert(r_hyb_ret.source == PrefixCandidateSource::None);
		assert(r_hyb_ret.entry == nullptr);
		assert(r_hyb_ret.match_len == 0u);
		assert(pc.stats().disk_corrupt_purges == 0u);
	}
}

} /* namespace */

int main()
{
	test_portable_pure_kv_validation();
	test_crc32c_and_sha256();
	test_cpx_round_trip_and_permissions();
	test_corrupt_purge_enoent_root_recovery_and_symlink();
	test_global_lru_gc_and_wear_budget();
	test_prefix_cache_two_tier_behaviors();
	test_prefix_cache_mtp_primary_needs();
	test_concurrent_stress();
	test_v3_recurrent_state_cpx_round_trip();
	test_slot_filename_validation();
	test_standalone_cpx_file_helpers();
	test_model_config_forward_identity();
	test_prefix_cache_select_best_candidate();
	std::printf("PASS: test_prefix_disk_store\n");
	return 0;
}
