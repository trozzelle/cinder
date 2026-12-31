/*
 * Cinder: modalities/inkling2/hip/inkling2_hip_state_scratch.cpp
 */

#include "modalities/inkling2/hip/internal/inkling2_hip_impl.h"
#include "core/moe_grouping.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace cinder
{
namespace inkling2_hip_detail
{

int Inkling2HipBackend::alloc_state_paged(const KvPoolConfig &kv)
{
	if (!model_loaded_)
		return -EINVAL;
	if (kv.max_seq_len == 0u || kv.max_slots == 0u || kv.max_slots > kMaxBatchSlots ||
	    !recurrent_state_format_is_valid_live(kv.live_state_format) ||
	    !recurrent_state_format_is_valid_cached(kv.cached_state_format))
		return -EINVAL;

	/* Configure aside: a rejected request (a KV type the head dimension cannot hold) keeps the current state and graphs. */
	Inkling2KvState fresh;
	if (!experts_only_) {
		const int crc = fresh.configure(cfg_, schedule_, layer_start_, layer_end_, kv);
		if (crc != 0)
			return crc;
		/* All 7 KvCacheType formats are validated above by Inkling2KvState::configure(). */
	}
	int rc = bind_thread();
	if (rc != 0)
		return rc;

	clear_state();
	if (experts_only_) {
		max_seq_len_ = kv.max_seq_len;
		return 0;
	}

	/* Every owned visit keeps its convolution history in the slot arena and one K / V array of 16-token blocks. */
	const uint32_t n_visits = static_cast<uint32_t>(schedule_.size());
	vstate_.assign(n_visits, {});
	uint64_t off = 0u;
	for (uint32_t v = 0u; v < n_visits; v++) {
		if (!fresh.visit(v).owned)
			continue;
		vstate_[v].conv_off = static_cast<size_t>(off);
		off += align_up(fresh.conv_bytes(), kScratchAlign);
	}
	conv_bytes_ = static_cast<size_t>(off);

	kv_k_.assign(n_visits, nullptr);
	kv_v_.assign(n_visits, nullptr);
	for (uint32_t v = 0u; v < n_visits; v++) {
		if (!fresh.visit(v).owned)
			continue;
		/* K / V rows are only read after they were written: only the convolution histories start zeroed. */
		kv_k_[v] = alloc_in(state_pool_, static_cast<size_t>(fresh.visit_k_bytes(v)));
		kv_v_[v] = alloc_in(state_pool_, static_cast<size_t>(fresh.visit_v_bytes(v)));
		if (!kv_k_[v] || !kv_v_[v]) {
			clear_state();
			return -ENOMEM;
		}
	}
	slots_.assign(kv.max_slots, nullptr);
	if (conv_bytes_ > 0u) {
		for (uint32_t s = 0u; s < kv.max_slots; s++) {
			slots_[s] = alloc_zero(state_pool_, conv_bytes_);
			if (!slots_[s]) {
				clear_state();
				return -ENOMEM;
			}
		}
	}
	if (fresh.has_pool()) {
		/* The device table starts unmapped, like the host table of a fresh pool (kInvalidKvBlock is all ones). */
		const size_t table_bytes = fresh.pool().block_table_count() * sizeof(uint32_t);
		block_table_buf_ = alloc_in(state_pool_, table_bytes);
		rc = block_table_buf_ ? memset_async(block_table_buf_, 0xFF, table_bytes) : -ENOMEM;
		if (rc != 0) {
			clear_state();
			return rc;
		}
	}
	kv_ = std::move(fresh);
	max_seq_len_ = kv.max_seq_len;
	return 0;
}

uint32_t Inkling2HipBackend::max_slots() const
{
	return static_cast<uint32_t>(std::max<size_t>(1u, slots_.size()));
}

/* ---- paged KV pool surface (full-attention visits) ---- */

bool Inkling2HipBackend::can_reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) const
{
	return kv_.can_reserve(items, n_items);
}

int Inkling2HipBackend::reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items)
{
	return kv_.reserve(items, n_items);
}

uint32_t Inkling2HipBackend::count_matching_prefix_blocks(const int32_t *token_ids,
                                                          uint32_t n_tokens) const
{
	return kv_.count_matching_prefix_blocks(token_ids, n_tokens);
}

int Inkling2HipBackend::match_and_pin_prefix_blocks(uint32_t slot_id, const int32_t *token_ids,
                                                    uint32_t n_tokens, uint32_t &matched_tokens_out)
{
	return kv_.match_and_pin_prefix_blocks(slot_id, token_ids, n_tokens, matched_tokens_out);
}

int Inkling2HipBackend::commit_full_kv_blocks(uint32_t slot_id, const int32_t *all_token_ids,
                                              uint32_t pos_start, uint32_t n_tokens)
{
	return kv_.commit_full_blocks(slot_id, all_token_ids, pos_start, n_tokens);
}

void Inkling2HipBackend::truncate_slot_kv_blocks(uint32_t slot_id, uint32_t keep_blocks)
{
	kv_.truncate_slot(slot_id, keep_blocks);
}

KvPoolStats Inkling2HipBackend::kv_pool_stats() const
{
	return kv_.stats();
}

/* ---- prefix snapshots: per-visit K / V rows (the window tail on sliding visits) + short-convolution taps ---- */

int Inkling2HipBackend::capture_state_snapshot_slot(uint32_t slot_id, uint32_t seq_len,
                                                    uint32_t /*mtp_seq_len*/, StateSnapshot &out)
{
	out = StateSnapshot{};
	if (!model_loaded_ || experts_only_ || slot_id >= slots_.size())
		return -EINVAL;
	Inkling2SnapshotPlan plan;
	int rc = kv_.plan_capture(slot_id, seq_len, spec_.snap_magic, plan);
	if (rc != 0)
		return rc;
	rc = bind_thread();
	if (rc != 0)
		return rc;

	/* The copies queue behind every forward already submitted, so they see the rows those wrote. */
	StateSnapshot snap;
	snap.seq_len = seq_len;
	snap.payload.resize(plan.layout.total_bytes);
	std::memcpy(snap.payload.data(), &plan.hdr, sizeof(plan.hdr));
	std::vector<uint8_t> stage_k, stage_v;
	for (const Inkling2SnapshotVisit &sv : plan.layout.visits) {
		rc = read_visit_snapshot(slot_id, sv, plan.layout.conv_bytes, snap.payload.data(),
		                         stage_k, stage_v);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
	}
	rc = sync();
	if (rc != 0)
		return rc;
	out = std::move(snap);
	return 0;
}

int Inkling2HipBackend::restore_state_snapshot_slot(uint32_t slot_id, const StateSnapshot &snap,
                                                    uint32_t restore_seq_len,
                                                    uint32_t skip_kv_blocks)
{
	if (!model_loaded_ || experts_only_ || slot_id >= slots_.size())
		return -EINVAL;
	/* The pool bookkeeping is host-side and the device copies queue behind the forwards already submitted. */
	Inkling2SnapshotPlan plan;
	int rc = kv_.begin_restore(slot_id, snap, spec_.snap_magic, restore_seq_len, skip_kv_blocks,
	                           plan);
	if (rc != 0)
		return rc;
	rc = bind_thread();
	if (rc != 0)
		return rc;

	std::vector<uint8_t> stage_k, stage_v;
	for (const Inkling2SnapshotVisit &sv : plan.layout.visits) {
		uint32_t pos0 = 0u, rows = 0u;
		inkling2_restore_span(sv, plan.skip_kv_blocks, pos0, rows);
		rc = write_visit_snapshot(slot_id, sv, pos0, rows, plan.layout.conv_bytes,
		                          snap.payload.data(), stage_k, stage_v);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
	}
	return sync();
}

void Inkling2HipBackend::reset_slot(uint32_t slot_id)
{
	invalidate_graphs();
	if (experts_only_ || slot_id >= slots_.size())
		return;
	kv_.release_slot(slot_id);
	zero_conv_history(slot_id);
}

void Inkling2HipBackend::reset_state()
{
	invalidate_graphs();
	if (experts_only_)
		return;
	kv_.release_all();
	for (uint32_t s = 0u; s < slots_.size(); s++)
		zero_conv_history(s);
}

int Inkling2HipBackend::snapshot_recurrent_state()
{
	return -ENOTSUP;
}

int Inkling2HipBackend::rollback_recurrent_state()
{
	return -ENOTSUP;
}

/* ------------------------------------------------------------------ */
/* Per-slot state and scratch                                         */
/* ------------------------------------------------------------------ */

void Inkling2HipBackend::clear_state()
{
	invalidate_graphs();
	clear_split_state(); /* a pending expert-split visit reads the arenas about to be freed */
	free_pool(state_pool_);
	slots_.clear();
	vstate_.clear();
	kv_k_.clear();
	kv_v_.clear();
	block_table_buf_ = nullptr;
	host_block_table_.clear();
	block_table_pending_ = false;
	kv_.clear();
	conv_bytes_ = 0u;
	max_seq_len_ = 0u;
}

/* Zeroes the short-convolution history of one slot; K / V rows need no reset: they are written before they are read. */
void Inkling2HipBackend::zero_conv_history(uint32_t slot_id)
{
	if (slot_id >= slots_.size() || !slots_[slot_id] || conv_bytes_ == 0u)
		return;
	(void)bind_thread();
	(void)memset_async(slots_[slot_id], 0, conv_bytes_);
}

/*
 * Mirrors the host block table of the full-attention visits into block_table_buf_: one async copy per dirty
 * slot range, never part of a graph recording. The graphs read the table when they replay, so a table that
 * grows needs no new recording. The host staging copy is only rewritten once the previous upload has landed.
 */
int Inkling2HipBackend::sync_block_tables()
{
	if (!kv_.has_pool())
		return 0;
	KvBlockPool &pool = kv_.pool();
	if (!pool.any_dirty())
		return 0;
	if (!block_table_buf_)
		return -EINVAL;
	if (block_table_pending_) {
		const int rc = sync();
		if (rc != 0)
			return rc;
	}
	const uint32_t *src = pool.block_table_data();
	const size_t total_entries = pool.block_table_count();
	if (host_block_table_.size() != total_entries)
		host_block_table_.resize(total_entries, kInvalidKvBlock);
	const uint32_t stride = pool.max_blocks_per_slot();
	for (uint32_t s = 0u; s < pool.max_slots(); s++) {
		uint32_t lo = 0u, hi = 0u;
		if (!pool.slot_dirty_range(s, lo, hi))
			continue;
		const size_t off = static_cast<size_t>(s) * stride + lo;
		const size_t bytes = static_cast<size_t>(hi - lo) * sizeof(uint32_t);
		std::memcpy(host_block_table_.data() + off, src + off, bytes);
		const int rc = memcpy_async(
			static_cast<uint8_t *>(block_table_buf_) + off * sizeof(uint32_t),
			host_block_table_.data() + off, bytes, kHipMemcpyHostToDevice);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		block_table_pending_ = true;
	}
	pool.clear_dirty();
	return 0;
}

/*
 * Before a pass over the visits [v_start, v_end): their full-attention visits write positions
 * [pos, pos + n_tokens) of `slot`, so the slot's table must cover them through blocks only it owns (-EINVAL for a
 * sealed or shared block, -ENOSPC when the pool is exhausted; nothing changes on failure) and the device table
 * must hold them. Both happen here, outside any graph recording.
 */
int Inkling2HipBackend::prepare_kv_blocks(uint32_t v_start, uint32_t v_end, uint32_t slot,
                                          uint32_t pos, uint32_t n_tokens)
{
	if (!kv_.range_has_pool_visit(v_start, v_end))
		return 0;
	const int rc = kv_.ensure_writable(slot, pos, n_tokens);
	return rc != 0 ? rc : sync_block_tables();
}

int Inkling2HipBackend::prepare_kv_blocks_batched(uint32_t v_start, uint32_t v_end,
                                                  const BatchItem *items, uint32_t n_items)
{
	if (!kv_.range_has_pool_visit(v_start, v_end))
		return 0;
	const int rc = kv_.ensure_writable_batch(items, n_items);
	return rc != 0 ? rc : sync_block_tables();
}

/*
 * One visit of a capture: rows [pos_start, pos_start + n_rows) of the slot gathered token-major into the payload
 * (K at sv.k_offset, V at sv.v_offset) and the slot's convolution history copied behind them. The device arrays
 * are paged, so whole blocks are staged on the host first and the rows picked out of those images; the history
 * copy is only queued, the caller drains the stream.
 */
int Inkling2HipBackend::read_visit_snapshot(uint32_t slot_id, const Inkling2SnapshotVisit &sv,
                                            size_t conv_bytes, uint8_t *payload,
                                            std::vector<uint8_t> &stage_k,
                                            std::vector<uint8_t> &stage_v)
{
	const uint32_t nkvh = kv_.n_kv_heads();
	const size_t k_rb = kv_.k_row_bytes();
	const size_t v_rb = kv_.v_row_bytes();
	const size_t k_blk =
		static_cast<size_t>(nkvh) * kKvBlockSize * k_rb; /* bytes of one block image */
	const size_t v_blk = static_cast<size_t>(nkvh) * kKvBlockSize * v_rb;
	const auto *k_dev = static_cast<const uint8_t *>(kv_k_[sv.visit]);
	const auto *v_dev = static_cast<const uint8_t *>(kv_v_[sv.visit]);
	const uint32_t end = sv.pos_start + sv.n_rows;

	for (uint32_t pos = sv.pos_start; pos < end;) {
		const uint32_t lb0 = pos >> kKvBlockShift;
		const uint32_t lb1 = std::min<uint32_t>(lb0 + kSnapStageBlocks,
		                                        ((end - 1u) >> kKvBlockShift) + 1u);
		stage_k.resize(static_cast<size_t>(lb1 - lb0) * k_blk);
		stage_v.resize(static_cast<size_t>(lb1 - lb0) * v_blk);
		for (uint32_t lb = lb0; lb < lb1; lb++) {
			const uint32_t phys =
				kv_.phys_block(sv.visit, slot_id, lb << kKvBlockShift);
			if (phys == kInvalidKvBlock)
				return -EINVAL;
			int rc =
				memcpy_async(stage_k.data() + static_cast<size_t>(lb - lb0) * k_blk,
			                     k_dev + kv_pool_row_offset(phys, 0u, 0u, nkvh, k_rb),
			                     k_blk, kHipMemcpyDeviceToHost);
			if (rc == 0)
				rc = memcpy_async(
					stage_v.data() + static_cast<size_t>(lb - lb0) * v_blk,
					v_dev + kv_pool_row_offset(phys, 0u, 0u, nkvh, v_rb), v_blk,
					kHipMemcpyDeviceToHost);
			if (rc != 0)
				return rc;
		}
		const int rc = sync();
		if (rc != 0)
			return rc;
		const uint32_t chunk_end = std::min(end, lb1 << kKvBlockShift);
		for (; pos < chunk_end; pos++) {
			const uint32_t bi = (pos >> kKvBlockShift) - lb0;
			const uint32_t off = pos & (kKvBlockSize - 1u);
			for (uint32_t g = 0u; g < nkvh; g++) {
				const size_t row =
					static_cast<size_t>(pos - sv.pos_start) * nkvh + g;
				std::memcpy(payload + sv.k_offset + row * k_rb,
				            stage_k.data() +
				                    kv_pool_row_offset(bi, g, off, nkvh, k_rb),
				            k_rb);
				std::memcpy(payload + sv.v_offset + row * v_rb,
				            stage_v.data() +
				                    kv_pool_row_offset(bi, g, off, nkvh, v_rb),
				            v_rb);
			}
		}
	}
	return memcpy_async(payload + sv.conv_offset,
	                    static_cast<const uint8_t *>(slots_[slot_id]) +
	                            vstate_[sv.visit].conv_off,
	                    conv_bytes, kHipMemcpyDeviceToHost);
}

/*
 * One visit of a restore: rows [pos0, pos0 + rows) of the payload scattered into the slot's blocks and its
 * convolution history uploaded. Whole block images are built on the host (rows the snapshot does not carry stay
 * zero: a later token writes them before it reads them) and uploaded block by block; blocks below pos0, shared
 * copy-on-write with other slots, are never touched. The stream is drained after every staged round trip, so
 * the staging buffers can be rewritten, and by the caller at the end.
 */
int Inkling2HipBackend::write_visit_snapshot(uint32_t slot_id, const Inkling2SnapshotVisit &sv,
                                             uint32_t pos0, uint32_t rows, size_t conv_bytes,
                                             const uint8_t *payload, std::vector<uint8_t> &stage_k,
                                             std::vector<uint8_t> &stage_v)
{
	const uint32_t nkvh = kv_.n_kv_heads();
	const size_t k_rb = kv_.k_row_bytes();
	const size_t v_rb = kv_.v_row_bytes();
	const size_t k_blk = static_cast<size_t>(nkvh) * kKvBlockSize * k_rb;
	const size_t v_blk = static_cast<size_t>(nkvh) * kKvBlockSize * v_rb;
	auto *k_dev = static_cast<uint8_t *>(kv_k_[sv.visit]);
	auto *v_dev = static_cast<uint8_t *>(kv_v_[sv.visit]);
	const uint32_t end = pos0 + rows;

	for (uint32_t pos = pos0; pos < end;) {
		const uint32_t lb0 = pos >> kKvBlockShift;
		const uint32_t lb1 = std::min<uint32_t>(lb0 + kSnapStageBlocks,
		                                        ((end - 1u) >> kKvBlockShift) + 1u);
		stage_k.assign(static_cast<size_t>(lb1 - lb0) * k_blk, 0u);
		stage_v.assign(static_cast<size_t>(lb1 - lb0) * v_blk, 0u);
		const uint32_t chunk_end = std::min(end, lb1 << kKvBlockShift);
		for (; pos < chunk_end; pos++) {
			const uint32_t bi = (pos >> kKvBlockShift) - lb0;
			const uint32_t off = pos & (kKvBlockSize - 1u);
			for (uint32_t g = 0u; g < nkvh; g++) {
				const size_t row =
					static_cast<size_t>(pos - sv.pos_start) * nkvh + g;
				std::memcpy(stage_k.data() +
				                    kv_pool_row_offset(bi, g, off, nkvh, k_rb),
				            payload + sv.k_offset + row * k_rb, k_rb);
				std::memcpy(stage_v.data() +
				                    kv_pool_row_offset(bi, g, off, nkvh, v_rb),
				            payload + sv.v_offset + row * v_rb, v_rb);
			}
		}
		for (uint32_t lb = lb0; lb < lb1; lb++) {
			const uint32_t phys =
				kv_.phys_block(sv.visit, slot_id, lb << kKvBlockShift);
			if (phys == kInvalidKvBlock)
				return -EINVAL;
			int rc =
				memcpy_async(k_dev + kv_pool_row_offset(phys, 0u, 0u, nkvh, k_rb),
			                     stage_k.data() + static_cast<size_t>(lb - lb0) * k_blk,
			                     k_blk, kHipMemcpyHostToDevice);
			if (rc == 0)
				rc = memcpy_async(
					v_dev + kv_pool_row_offset(phys, 0u, 0u, nkvh, v_rb),
					stage_v.data() + static_cast<size_t>(lb - lb0) * v_blk,
					v_blk, kHipMemcpyHostToDevice);
			if (rc != 0)
				return rc;
		}
		const int rc = sync();
		if (rc != 0)
			return rc;
	}
	return memcpy_async(static_cast<uint8_t *>(slots_[slot_id]) + vstate_[sv.visit].conv_off,
	                    payload + sv.conv_offset, conv_bytes, kHipMemcpyHostToDevice);
}

void Inkling2HipBackend::clear_scratch()
{
	invalidate_graphs();
	free_pool(scratch_pool_);
	free_pool(wire_pool_);
	free_pool(steer_pool_);
	s_ = HipScratch{};
	wire_f16_buf_ = nullptr;
	wire_f16_bytes_ = 0u;
	steer_buf_ = nullptr;
	steer_bytes_ = 0u;
	host_steer_buf_.clear();
	steer_pending_ = false;
	n_hidden_ = 0u;
	final_blocks_ = 0u;
	depth_visit_idx_ = 0u;
	depth_n_tokens_ = 0u;
	depth_cur_ = HipDepthCursor{};
	clear_split_state();
}

int Inkling2HipBackend::ensure_wire_f16_buf(size_t bytes)
{
	if (wire_f16_buf_ && bytes <= wire_f16_bytes_)
		return 0;
	int rc = sync();
	if (rc != 0)
		return rc;
	free_pool(wire_pool_);
	wire_f16_buf_ = nullptr;
	wire_f16_bytes_ = 0u;
	void *p = alloc_in(wire_pool_, bytes);
	if (!p)
		return -ENOMEM;
	wire_f16_buf_ = p;
	wire_f16_bytes_ = bytes;
	return 0;
}

int Inkling2HipBackend::ensure_steer_buf(size_t bytes)
{
	if (steer_buf_ && bytes <= steer_bytes_)
		return 0;
	int rc = sync();
	if (rc != 0)
		return rc;
	free_pool(steer_pool_);
	steer_buf_ = nullptr;
	steer_bytes_ = 0u;
	void *p = alloc_in(steer_pool_, bytes);
	if (!p)
		return -ENOMEM;
	steer_buf_ = p;
	steer_bytes_ = bytes;
	return 0;
}

int Inkling2HipBackend::ensure_scratch(uint32_t n_tokens)
{
	if (n_tokens <= s_.cap && s_.base)
		return 0;
	/* The old block is freed below: drain the queue first and surface a failed operation. */
	int rc = sync();
	if (rc != 0)
		return rc;
	const uint32_t want = static_cast<uint32_t>(
		align_up(std::max<uint64_t>(n_tokens, max_slots()), kScratchGrain));
	clear_scratch();

	const uint64_t cap = want;
	const uint64_t d = cfg_.d_model;
	const uint64_t H = cfg_.n_heads;
	const uint64_t Hkv = cfg_.n_kv_heads;
	const uint64_t qd = H * cfg_.head_dim;
	const uint64_t kvd = Hkv * cfg_.head_dim;
	const uint64_t K = cfg_.inkling2.shortconv_kernel;
	const uint64_t topk = cfg_.n_experts_used;
	const uint64_t bank = std::max<uint32_t>(1u, n_bank_);
	const uint32_t n_local = std::max<uint32_t>(1u, exp_end_ - exp_start_);
	const uint32_t max_tiles = std::max<uint32_t>(
		1u, moe_max_group_tiles(want, cfg_.n_experts_used, n_local, kMoeGroupTileM));

	uint64_t total = 0u;
	auto place = [&](uint64_t bytes) {
		const uint64_t off = total;
		total += align_up(bytes, kScratchAlign);
		return off;
	};

	uint64_t o_x = 0u, o_prelude = 0u, o_blocks = 0u, o_bank = 0u, o_bank_out = 0u;
	uint64_t o_msgs = 0u, o_mix = 0u, o_in = 0u, o_ctrl_g = 0u, o_ctrl_low = 0u;
	uint64_t o_cgain = 0u, o_cforget = 0u, o_q = 0u, o_k = 0u, o_v = 0u;
	uint64_t o_kc = 0u, o_vc = 0u, o_rel = 0u, o_sink = 0u, o_gate = 0u;
	uint64_t o_dyn_k = 0u, o_dyn_v = 0u, o_kstage = 0u, o_vstage = 0u, o_att = 0u;
	uint64_t o_o = 0u, o_o2 = 0u, o_logits = 0u, o_moe_out2 = 0u, o_emb = 0u, o_tok = 0u;

	if (!experts_only_) {
		o_x = place(cap * d * 4u);
		o_prelude = place(cap * d * 4u);
		o_blocks = place(static_cast<uint64_t>(max_blocks_) * cap * d * 4u);
		o_bank = place(bank * cap * d * 4u);
		o_bank_out = place(cap * d * 4u);
		o_msgs = place(4u * cap * d * 4u);
		o_mix = place(3u * cap * d * 4u);
		o_in = place(3u * cap * d * 4u);
		o_ctrl_g = place(cap * 2u * d * 4u);
		o_ctrl_low = place(cap * cfg_.inkling2.loop_gate_rank * 4u);
		o_cgain = place(cap * d * 4u);
		o_cforget = place(cap * d * 4u);
		o_q = place(cap * qd * 4u);
		o_k = place(cap * kvd * 4u);
		o_v = place(cap * kvd * 4u);
		o_kc = place(cap * kvd * 4u);
		o_vc = place(cap * kvd * 4u);
		o_rel = place(cap * H * cfg_.inkling2.rel_dim * 4u);
		o_sink = place(cap * H * 4u);
		o_gate = place(cap * qd * 4u);
		o_dyn_k = place(cap * K * Hkv * 4u);
		o_dyn_v = place(cap * K * Hkv * 4u);
		/* Staged chunk rows in the cache row format: an F16 row is the widest, so every K / V type fits. */
		o_kstage = place(cap * kvd * 2u);
		o_vstage = place(cap * kvd * 2u);
		o_att = place(cap * qd * 4u);
		o_o = place(cap * d * 4u);
		o_o2 = place(cap * d * 4u);
		o_logits = place(cap * cfg_.n_experts * 4u);
		o_moe_out2 = place(cap * d * 4u);
		o_emb = place(cap * d * 4u);
		o_tok = place(cap * 4u);
	}
	const uint64_t o_f = place(cap * d * 4u);
	const uint64_t o_ids = place(cap * topk * 4u);
	const uint64_t o_wts = place(cap * topk * 4u);
	const uint64_t o_act = place(cap * topk * cfg_.d_ff_expert * 4u);
	const uint64_t o_moe_out = place(cap * d * 4u);
	const uint64_t o_grp_off = place((static_cast<uint64_t>(n_local) + 1u) * sizeof(uint32_t));
	const uint64_t o_grp_tok = place(cap * topk * sizeof(uint32_t));
	const uint64_t o_grp_slot = place(cap * topk * sizeof(uint32_t));
	const uint64_t o_grp_tiles =
		place(static_cast<uint64_t>(max_tiles) * sizeof(MoeGroupTileDesc));
	const uint64_t o_grp_cnt = place(sizeof(uint32_t));
	const uint64_t o_grp_x = place(cap * topk * d * sizeof(float));

	if (total > std::numeric_limits<size_t>::max())
		return -ENOMEM;
	void *base = alloc_zero(scratch_pool_, static_cast<size_t>(total));
	if (!base) {
		clear_scratch();
		return -ENOMEM;
	}
	auto at = [&](uint64_t off) { return static_cast<uint8_t *>(base) + off; };
	HipScratch s;
	s.cap = want;
	s.base = base;
	if (!experts_only_) {
		s.x = reinterpret_cast<float *>(at(o_x));
		s.prelude_x = reinterpret_cast<float *>(at(o_prelude));
		s.blocks = reinterpret_cast<float *>(at(o_blocks));
		s.bank = reinterpret_cast<float *>(at(o_bank));
		s.bank_out = reinterpret_cast<float *>(at(o_bank_out));
		s.msgs = reinterpret_cast<float *>(at(o_msgs));
		s.mix = reinterpret_cast<float *>(at(o_mix));
		s.in = reinterpret_cast<float *>(at(o_in));
		s.ctrl_g = reinterpret_cast<float *>(at(o_ctrl_g));
		s.ctrl_low = reinterpret_cast<float *>(at(o_ctrl_low));
		s.ctrl_gain = reinterpret_cast<float *>(at(o_cgain));
		s.ctrl_forget = reinterpret_cast<float *>(at(o_cforget));
		s.q = reinterpret_cast<float *>(at(o_q));
		s.k = reinterpret_cast<float *>(at(o_k));
		s.v = reinterpret_cast<float *>(at(o_v));
		s.kc = reinterpret_cast<float *>(at(o_kc));
		s.vc = reinterpret_cast<float *>(at(o_vc));
		s.rel = reinterpret_cast<float *>(at(o_rel));
		s.sink = reinterpret_cast<float *>(at(o_sink));
		s.gate = reinterpret_cast<float *>(at(o_gate));
		s.dyn_k = reinterpret_cast<float *>(at(o_dyn_k));
		s.dyn_v = reinterpret_cast<float *>(at(o_dyn_v));
		s.kstage = at(o_kstage);
		s.vstage = at(o_vstage);
		s.att = reinterpret_cast<float *>(at(o_att));
		s.o = reinterpret_cast<float *>(at(o_o));
		s.o2 = reinterpret_cast<float *>(at(o_o2));
		s.router_logits = reinterpret_cast<float *>(at(o_logits));
		s.moe_out2 = reinterpret_cast<float *>(at(o_moe_out2));
		s.emb = reinterpret_cast<float *>(at(o_emb));
		s.token_ids = reinterpret_cast<int32_t *>(at(o_tok));
	}
	s.f = reinterpret_cast<float *>(at(o_f));
	s.ids = reinterpret_cast<int32_t *>(at(o_ids));
	s.wts = reinterpret_cast<float *>(at(o_wts));
	s.moe_act = reinterpret_cast<float *>(at(o_act));
	s.moe_out = reinterpret_cast<float *>(at(o_moe_out));
	s.moe_expert_offsets = reinterpret_cast<uint32_t *>(at(o_grp_off));
	s.moe_sorted_tok_idx = reinterpret_cast<uint32_t *>(at(o_grp_tok));
	s.moe_tok_slot_map = reinterpret_cast<uint32_t *>(at(o_grp_slot));
	s.moe_tile_map = reinterpret_cast<MoeGroupTileDesc *>(at(o_grp_tiles));
	s.moe_tile_count = reinterpret_cast<uint32_t *>(at(o_grp_cnt));
	s.moe_sorted_x = reinterpret_cast<float *>(at(o_grp_x));
	s.moe_group_n_local = n_local;
	s_ = s;
	return 0;
}

int Inkling2HipBackend::ensure_logits(size_t bytes)
{
	if (logits_buf_ && bytes <= logits_bytes_)
		return 0;
	int rc = sync();
	if (rc != 0)
		return rc;
	free_pool(logits_pool_);
	logits_buf_ = nullptr;
	logits_bytes_ = 0u;
	void *p = alloc_in(logits_pool_, bytes);
	if (!p)
		return -ENOMEM;
	logits_buf_ = static_cast<float *>(p);
	logits_bytes_ = bytes;
	return 0;
}

} /* namespace inkling2_hip_detail */

} /* namespace cinder */
