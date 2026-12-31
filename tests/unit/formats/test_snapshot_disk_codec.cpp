/*
 * Cinder: tests/test_snapshot_disk_codec.cpp
 *
 * Offline CPU/POSIX ASan/UBSan tests for:
 *   1. crc32c_update IEEE/iSCSI vector (0xe3069283u) and multi-chunk parity
 *   2. snapshot_disk_codec directory/temp helpers, 6-buffer round-trip, and
 *      upfront / mid-write cancellation (-ECANCELED)
 *   3. BackendStateCoordinator::restore_state_snapshot_slot rollback on failing
 *      transfer_batch (-EIO) with zero leaked physical blocks and non-KV reset
 */
#include "backend/common/backend_state_coordinator.h"
#include "core/snapshot_disk_codec.h"

#include <atomic>
#include <cassert>
#include <cerrno>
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
		char tmpl[] = "/tmp/cinder_codec_test_XXXXXX";
		char *d = ::mkdtemp(tmpl);
		assert(d != nullptr);
		path_ = d;
	}
	~ScopedTempDir()
	{
		remove_recursive(path_);
	}
	ScopedTempDir(const ScopedTempDir &) = delete;
	ScopedTempDir &operator=(const ScopedTempDir &) = delete;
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

struct OwnedSnapBuffers {
	std::vector<uint8_t> payload;
	std::vector<int32_t> ple_tail_tokens;
	std::vector<uint8_t> mtp_boundary_h;

	SnapshotPayloadView view() const
	{
		return SnapshotPayloadView{&payload, &ple_tail_tokens, &mtp_boundary_h};
	}

	SnapshotPayloadMutView mut_view()
	{
		return SnapshotPayloadMutView{&payload, &ple_tail_tokens, &mtp_boundary_h};
	}

	size_t total_bytes() const
	{
		return payload.size() + ple_tail_tokens.size() * sizeof(int32_t) +
		       mtp_boundary_h.size();
	}
};

OwnedSnapBuffers make_buffers(uint32_t seed, size_t payload_bytes, size_t ple_n, size_t mtp_bytes)
{
	OwnedSnapBuffers b;
	b.payload.resize(payload_bytes);
	for (size_t i = 0u; i < payload_bytes; ++i)
		b.payload[i] = static_cast<uint8_t>((seed * 37u + i * 13u) & 0xFFu);
	b.ple_tail_tokens.resize(ple_n);
	for (size_t i = 0u; i < ple_n; ++i)
		b.ple_tail_tokens[i] = static_cast<int32_t>(seed * 100u + i) - 17;
	b.mtp_boundary_h.resize(mtp_bytes);
	for (size_t i = 0u; i < mtp_bytes; ++i)
		b.mtp_boundary_h[i] = static_cast<uint8_t>((seed ^ (i * 29u)) & 0xFFu);
	return b;
}

void test_crc32c_vectors_and_chunk_parity()
{
	const char *vec = "123456789";
	CHECK(crc32c_update(0u, vec, 9u) == 0xe3069283u, "IEEE/iSCSI CRC32C check vector");
	CHECK(crc32c_update(0x12345678u, nullptr, 10u) == 0x12345678u, "null data preserves crc");
	CHECK(crc32c_update(0x12345678u, vec, 0u) == 0x12345678u, "zero bytes preserves crc");

	std::vector<uint8_t> data(65549u);
	for (size_t i = 0u; i < data.size(); ++i)
		data[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);

	const uint32_t single_shot = crc32c_update(0u, data.data(), data.size());
	const size_t steps[] = {1u, 3u, 7u, 8u, 13u, 64u, 511u, 4097u};
	for (size_t step : steps) {
		uint32_t c = 0u;
		for (size_t off = 0u; off < data.size(); off += step) {
			const size_t n = std::min(step, data.size() - off);
			c = crc32c_update(c, data.data() + off, n);
		}
		CHECK(c == single_shot, "multi-chunk CRC32C parity");
	}
	std::printf("[PASS] test_crc32c_vectors_and_chunk_parity\n");
}

void test_codec_helpers_and_6buf_roundtrip_and_cancel()
{
	ScopedTempDir tmp;
	CHECK(strip_trailing_slashes("/a/b///") == "/a/b", "strip_trailing_slashes");
	CHECK(strip_trailing_slashes("/") == "/", "strip_trailing_slashes root");

	const std::string priv_dir = tmp.path() + "/nested/priv";
	std::string err;
	CHECK(ensure_private_dir(priv_dir, &err, "test dir") == 0, err.c_str());

	struct stat dst = {};
	CHECK(::lstat(priv_dir.c_str(), &dst) == 0 && (dst.st_mode & 0777) == 0700,
	      "ensure_private_dir sets 0700");

	const std::string sym_dir = tmp.path() + "/priv_symlink";
	CHECK(::symlink(priv_dir.c_str(), sym_dir.c_str()) == 0, "create symlink");
	CHECK(ensure_private_dir(sym_dir, &err, "test dir") == -ELOOP,
	      "ensure_private_dir rejects symlink");

	/* Trailing-slash symlink must also return -ELOOP without chmodding target dir. */
	const std::string wide_target = tmp.path() + "/wide_target";
	CHECK(::mkdir(wide_target.c_str(), 0755) == 0, "mkdir wide_target");
	CHECK(::chmod(wide_target.c_str(), 0755) == 0, "chmod 0755 wide_target");
	const std::string wide_sym = tmp.path() + "/wide_symlink";
	CHECK(::symlink(wide_target.c_str(), wide_sym.c_str()) == 0, "create wide_symlink");
	CHECK(ensure_private_dir(wide_sym + "/", &err, "test dir") == -ELOOP,
	      "ensure_private_dir rejects trailing-slash symlink");
	struct stat wst = {};
	CHECK(::lstat(wide_target.c_str(), &wst) == 0 && (wst.st_mode & 0777) == 0755,
	      "trailing-slash symlink target dir mode untouched");

	const OwnedSnapBuffers pri = make_buffers(11u, 19u * 1024u + 13u, 257u, 777u);
	const OwnedSnapBuffers sec = make_buffers(29u, 13u * 1024u + 7u, 91u, 333u);
	const SnapshotPayloadView pri_view = pri.view();
	const SnapshotPayloadView sec_view = sec.view();

	const uint32_t expected_crc = compute_snapshot_pair_body_crc(0u, pri_view, &sec_view);
	CHECK(expected_crc != 0u, "non-zero body crc");

	/* Write header placeholder + 6-buffer body, then pwrite header CRC. */
	std::string tmp_file;
	const int wfd = open_unique_temp(priv_dir, ".codec.", tmp_file, &err);
	CHECK(wfd >= 0, err.c_str());
	struct stat fst = {};
	CHECK(::fstat(wfd, &fst) == 0 && (fst.st_mode & 0777) == 0600,
	      "open_unique_temp sets 0600");

	uint32_t header_placeholder = 0u;
	uint64_t written = 0u;
	std::atomic<bool> cancel_false{false};
	CHECK(write_all_fd(wfd, &header_placeholder, sizeof(header_placeholder), &cancel_false,
	                   4096u, nullptr, &written) == 0,
	      "write header placeholder");

	uint32_t write_crc = 0u;
	CHECK(write_snapshot_pair_body(wfd, pri_view, &sec_view, 4096u, &cancel_false, &write_crc,
	                               &written) == 0,
	      "write 6-buffer body");
	CHECK(write_crc == expected_crc,
	      "streaming write CRC matches compute_snapshot_pair_body_crc");
	CHECK(written == sizeof(header_placeholder) + pri.total_bytes() + sec.total_bytes(),
	      "bytes_written matches exact 6-buffer total");
	CHECK(pwrite_all_fd(wfd, &write_crc, sizeof(write_crc), 0, &written) == 0,
	      "pwrite CRC header");
	::close(wfd);

	/* Read back and verify all 6 buffers + CRC32C match bit-for-bit. */
	const int rfd = ::open(tmp_file.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
	CHECK(rfd >= 0, "open round-trip file");
	uint32_t read_hdr_crc = 0u;
	CHECK(read_all_fd(rfd, &read_hdr_crc, sizeof(read_hdr_crc), &cancel_false, 4096u) == 0,
	      "read header CRC");
	CHECK(read_hdr_crc == expected_crc, "pwrite header CRC persisted");

	OwnedSnapBuffers got_pri;
	got_pri.payload.resize(pri.payload.size());
	got_pri.ple_tail_tokens.resize(pri.ple_tail_tokens.size());
	got_pri.mtp_boundary_h.resize(pri.mtp_boundary_h.size());
	OwnedSnapBuffers got_sec;
	got_sec.payload.resize(sec.payload.size());
	got_sec.ple_tail_tokens.resize(sec.ple_tail_tokens.size());
	got_sec.mtp_boundary_h.resize(sec.mtp_boundary_h.size());

	SnapshotPayloadMutView got_pri_mv = got_pri.mut_view();
	SnapshotPayloadMutView got_sec_mv = got_sec.mut_view();
	uint32_t read_crc = 0u;
	CHECK(read_snapshot_pair_body(rfd, got_pri_mv, &got_sec_mv, 4096u, &cancel_false,
	                              &read_crc) == 0,
	      "read 6-buffer body");
	::close(rfd);

	CHECK(read_crc == expected_crc, "read body CRC matches");
	CHECK(got_pri.payload == pri.payload && got_pri.ple_tail_tokens == pri.ple_tail_tokens &&
	              got_pri.mtp_boundary_h == pri.mtp_boundary_h,
	      "primary 3 buffers bit-exact");
	CHECK(got_sec.payload == sec.payload && got_sec.ple_tail_tokens == sec.ple_tail_tokens &&
	              got_sec.mtp_boundary_h == sec.mtp_boundary_h,
	      "secondary 3 buffers bit-exact");

	/* Up-front cancel before first chunk -> -ECANCELED, 0 bytes written. */
	{
		std::string cfile;
		const int cfd = open_unique_temp(priv_dir, ".cancel0.", cfile, &err);
		std::atomic<bool> cancel_now{true};
		uint64_t cwritten = 0u;
		uint32_t ccrc = 0u;
		CHECK(cfd >= 0, "open cancel0 file");
		const int crc = write_snapshot_pair_body(cfd, pri_view, &sec_view, 4096u,
		                                         &cancel_now, &ccrc, &cwritten);
		::close(cfd);
		CHECK(crc == -ECANCELED && cwritten == 0u,
		      "up-front cancel returns -ECANCELED with 0 bytes written");
	}

	/* Deterministic mid-write cancel over pipe: writer blocks once pipe fills, reader
	 * consumes 1 chunk, sets cancel=true, and drains until EOF so writer returns -ECANCELED. */
	{
		int pfd[2] = {-1, -1};
		CHECK(::pipe(pfd) == 0, "create pipe for mid-write cancel test");
		const OwnedSnapBuffers big_pri = make_buffers(55u, 512u * 1024u, 32u, 64u);
		const OwnedSnapBuffers big_sec = make_buffers(77u, 256u * 1024u, 16u, 32u);
		const SnapshotPayloadView big_pri_view = big_pri.view();
		const SnapshotPayloadView big_sec_view = big_sec.view();

		std::atomic<bool> cancel_mid{false};
		std::thread reader([&]() {
			std::vector<uint8_t> sink(4096u);
			ssize_t r = ::read(pfd[0], sink.data(), sink.size());
			if (r > 0)
				cancel_mid.store(true, std::memory_order_release);
			while (::read(pfd[0], sink.data(), sink.size()) > 0) {}
			::close(pfd[0]);
		});

		uint64_t mid_written = 0u;
		uint32_t mid_crc = 0u;
		const int mrc = write_snapshot_pair_body(pfd[1], big_pri_view, &big_sec_view, 4096u,
		                                         &cancel_mid, &mid_crc, &mid_written);
		::close(pfd[1]);
		reader.join();

		const size_t full_bytes = big_pri.total_bytes() + big_sec.total_bytes();
		CHECK(mrc == -ECANCELED, "mid-write cancel returns -ECANCELED");
		CHECK(mid_written > 0u && mid_written < full_bytes,
		      "mid-write cancel stops after partial write");
	}

	std::printf("[PASS] test_codec_helpers_and_6buf_roundtrip_and_cancel\n");
}

void test_coordinator_restore_rollback_on_transfer_failure()
{
	class FakeDeviceStateAdapter final : public DeviceStateAdapter
	{
	public:
		int fail_transfer_rc = 0;
		uint32_t transfer_calls = 0u;
		uint32_t reset_slot_calls = 0u;
		bool last_reset_do_sync = false;

		std::vector<uint8_t> k_pool;
		std::vector<uint8_t> v_pool;
		std::vector<std::vector<uint8_t>> qsa_idx;
		std::vector<std::vector<uint8_t>> conv_st;
		std::vector<std::vector<uint8_t>> delta_s;
		std::vector<std::vector<uint8_t>> ple_l0;
		std::vector<std::vector<uint8_t>> ple_l1;
		std::vector<uint8_t> mtp_k;
		std::vector<uint8_t> mtp_v;
		std::vector<std::vector<int32_t>> ple_hist;

		int alloc_device_state(const DeviceStateAllocPlan &plan,
		                       const KvBlockPool & /*initial_pool*/) override
		{
			k_pool.assign(plan.k_pool_bytes, 0u);
			v_pool.assign(plan.v_pool_bytes, 0u);
			qsa_idx.assign(
				plan.max_slots,
				std::vector<uint8_t>(plan.max_seq_len * 8u * sizeof(float), 0u));
			conv_st.assign(plan.max_slots, std::vector<uint8_t>(64u, 0u));
			delta_s.assign(
				plan.max_slots,
				std::vector<uint8_t>(
					recurrent_state_bytes(plan.live_state_format, 32u), 0u));
			ple_l0.assign(plan.max_slots, std::vector<uint8_t>(32u, 0u));
			ple_l1.assign(plan.max_slots, std::vector<uint8_t>(32u, 0u));
			mtp_k.assign(plan.max_seq_len * 2u * 32u * sizeof(uint16_t), 0u);
			mtp_v.assign(plan.max_seq_len * 2u * 32u * sizeof(uint16_t), 0u);
			ple_hist.assign(plan.max_slots, std::vector<int32_t>(plan.max_seq_len, -1));
			return 0;
		}

		void reset_slot_non_kv(uint32_t slot_id, bool do_sync) override
		{
			reset_slot_calls++;
			last_reset_do_sync = do_sync;
			if (slot_id < qsa_idx.size()) {
				std::fill(qsa_idx[slot_id].begin(), qsa_idx[slot_id].end(), 0u);
				std::fill(conv_st[slot_id].begin(), conv_st[slot_id].end(), 0u);
				std::fill(delta_s[slot_id].begin(), delta_s[slot_id].end(), 0u);
				std::fill(ple_l0[slot_id].begin(), ple_l0[slot_id].end(), 0u);
				std::fill(ple_l1[slot_id].begin(), ple_l1[slot_id].end(), 0u);
				std::fill(ple_hist[slot_id].begin(), ple_hist[slot_id].end(), -1);
			}
			if (slot_id == 0u) {
				std::fill(mtp_k.begin(), mtp_k.end(), 0u);
				std::fill(mtp_v.begin(), mtp_v.end(), 0u);
			}
		}

		void reset_all_non_kv() override
		{
			for (uint32_t s = 0u; s < qsa_idx.size(); s++)
				reset_slot_non_kv(s, false);
		}

		int transfer_batch(const StateTransferBatch &batch) override
		{
			transfer_calls++;
			if (fail_transfer_rc != 0)
				return fail_transfer_rc;
			for (const auto &op : batch.ops) {
				if (op.kind == StateTransferKind::KvRange) {
					transfer_kv_range_direct(batch, op, k_pool.data(),
					                         v_pool.data());
				} else if (op.kind == StateTransferKind::AuxSlice) {
					std::vector<uint8_t> *vec = nullptr;
					switch (op.aux_kind) {
					case StateAuxKind::QsaIdxK:
						vec = &qsa_idx[op.slot_id];
						break;
					case StateAuxKind::ConvState:
						vec = &conv_st[op.slot_id];
						break;
					case StateAuxKind::DeltaS:
						vec = &delta_s[op.slot_id];
						break;
					case StateAuxKind::PleConv:
						vec = (op.layer_idx == 0u) ? &ple_l0[op.slot_id]
						                           : &ple_l1[op.slot_id];
						break;
					case StateAuxKind::MtpK:
						vec = &mtp_k;
						break;
					case StateAuxKind::MtpV:
						vec = &mtp_v;
						break;
					case StateAuxKind::DsaIdx:
					case StateAuxKind::MtpDsaIdx:
						break;
					}
					if (!vec || !op.host_ptr ||
					    op.dev_byte_offset + op.bytes > vec->size())
						return -EINVAL;
					if (batch.is_read) {
						std::memcpy(op.host_ptr,
						            vec->data() + op.dev_byte_offset,
						            op.bytes);
					} else {
						std::memcpy(vec->data() + op.dev_byte_offset,
						            op.host_ptr, op.bytes);
					}
				}
			}
			return 0;
		}

		void capture_ple_history(uint32_t slot_id, uint32_t seq_len,
		                         std::vector<int32_t> &out) const override
		{
			if (slot_id < ple_hist.size() && seq_len <= ple_hist[slot_id].size())
				out.assign(ple_hist[slot_id].begin(),
				           ple_hist[slot_id].begin() + seq_len);
		}

		void restore_ple_history(uint32_t slot_id, uint32_t copy_seq,
		                         const std::vector<int32_t> &tokens) override
		{
			if (slot_id >= ple_hist.size())
				return;
			const size_t n = std::min<size_t>(copy_seq, tokens.size());
			std::memcpy(ple_hist[slot_id].data(), tokens.data(), n * sizeof(int32_t));
		}
	};

	BackendStateCoordinator coord;
	FakeDeviceStateAdapter fake;

	BackendStateGeometry geom{};
	geom.magic = kSnapMagicCpu;
	geom.layer_start = 0u;
	geom.layer_end = 2u;
	geom.n_kv_heads = 2u;
	geom.head_dim = 32u;
	geom.indexer_head_dim = 8u;
	geom.has_mtp = true;
	geom.has_ple = true;
	geom.require_4b_align = true;
	geom.layers = {
		StateLayerDesc{LayerKind::FullAttention, true, 4u, 0u, 0u, 32u},
		StateLayerDesc{LayerKind::LinearAttention, false, 0u, 64u, 32u, 32u},
	};
	coord.configure(geom);
	CHECK(coord.alloc_state_paged({64u, 2u, 64u, KvCacheType::F16, KvCacheType::F16}, fake) ==
	              0,
	      "alloc_state_paged");

	std::vector<int32_t> toks(32u);
	for (uint32_t t = 0u; t < 32u; ++t)
		toks[t] = 500 + static_cast<int32_t>(t);
	CHECK(coord.ensure_writable_slot_blocks(0u, 0u, 32u) == 0, "reserve 2 blocks on slot 0");
	std::memset(fake.conv_st[0].data(), 0x42, 64u);
	std::memset(fake.delta_s[0].data(), 0x53, 128u);
	for (uint32_t t = 0u; t < 32u; ++t)
		fake.ple_hist[0][t] = toks[t];

	StateSnapshot snap;
	CHECK(coord.capture_state_snapshot_slot(0u, 32u, 8u, snap, fake) == 0, "capture snapshot");

	/* Free slot 0 so pool starts with 0 used blocks before testing restore rollback. */
	coord.truncate_slot_kv_blocks(0u, 0u);
	CHECK(coord.kv_pool_stats().used_blocks == 0u, "pool has 0 used blocks before restore");

	/* 1. Full restore failure (-EIO) rolls back all newly allocated blocks + resets non-KV with sync=true. */
	std::memset(fake.conv_st[1].data(), 0xAA, 64u);
	std::memset(fake.delta_s[1].data(), 0xBB, 128u);
	fake.fail_transfer_rc = -EIO;
	const uint32_t pre_resets = fake.reset_slot_calls;
	CHECK(coord.restore_state_snapshot_slot(1u, snap, 32u, 0u, fake) == -EIO,
	      "restore returns -EIO on transfer_batch failure");
	CHECK(coord.kv_pool_stats().used_blocks == 0u && coord.kv_pool().slot_num_blocks(1u) == 0u,
	      "zero leaked physical blocks in kv_pool_ after transfer_batch failure");
	CHECK(fake.reset_slot_calls == pre_resets + 2u && fake.last_reset_do_sync,
	      "non-KV state reset with do_sync=true on rollback");
	CHECK(fake.conv_st[1][0] == 0u && fake.delta_s[1][0] == 0u,
	      "non-KV buffers zeroed on rollback");

	/* 2. Prefix-pinned restore failure (skip_kv_blocks=1) rolls back only newly allocated blocks. */
	fake.fail_transfer_rc = 0;
	CHECK(coord.ensure_writable_slot_blocks(0u, 0u, 16u) == 0,
	      "reserve 1 prefix block on slot 0");
	CHECK(coord.commit_full_kv_blocks(0u, toks.data(), 0u, 16u) == 0,
	      "commit 1 CoW prefix block");
	uint32_t matched = 0u;
	CHECK(coord.match_and_pin_prefix_blocks(1u, toks.data(), 16u, matched) == 0 &&
	              matched == 16u,
	      "pin 16 prefix tokens on slot 1");
	coord.truncate_slot_kv_blocks(0u, 0u);
	CHECK(coord.kv_pool_stats().used_blocks == 1u,
	      "only 1 pinned block used before partial restore");

	fake.fail_transfer_rc = -EIO;
	fake.last_reset_do_sync = false;
	CHECK(coord.restore_state_snapshot_slot(1u, snap, 32u, /*skip_kv_blocks=*/1u, fake) == -EIO,
	      "partial restore returns -EIO on transfer_batch failure");
	CHECK(coord.kv_pool().slot_num_blocks(1u) == 1u && coord.kv_pool_stats().used_blocks == 1u,
	      "newly allocated block 1 rolled back cleanly without leaking");
	CHECK(fake.last_reset_do_sync,
	      "partial restore rollback calls reset_slot_non_kv(do_sync=true)");

	/* 3. Subsequent healthy restore on the same slot succeeds cleanly. */
	fake.fail_transfer_rc = 0;
	CHECK(coord.restore_state_snapshot_slot(1u, snap, 32u, /*skip_kv_blocks=*/1u, fake) == 0,
	      "healthy restore succeeds after rollback");
	CHECK(coord.kv_pool().slot_num_blocks(1u) == 2u && coord.kv_pool_stats().used_blocks == 2u,
	      "healthy restore holds 2 blocks");
	CHECK(fake.conv_st[1][0] == 0x42 && fake.delta_s[1][0] == 0x53 &&
	              fake.ple_hist[1][31] == toks[31],
	      "healthy restore populates aux state and PLE history");

	std::printf("[PASS] test_coordinator_restore_rollback_on_transfer_failure\n");
}

} /* namespace */

int main()
{
	test_crc32c_vectors_and_chunk_parity();
	test_codec_helpers_and_6buf_roundtrip_and_cancel();
	test_coordinator_restore_rollback_on_transfer_failure();

	if (g_fails != 0) {
		std::fprintf(stderr, "test_snapshot_disk_codec: %d failure(s)\n", g_fails);
		return 1;
	}
	std::printf("ALL test_snapshot_disk_codec tests PASSED!\n");
	return 0;
}
