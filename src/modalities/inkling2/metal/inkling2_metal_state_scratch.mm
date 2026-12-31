/*
 * Cinder: modalities/inkling2/metal/inkling2_metal_state_scratch.mm
 */

#include "modalities/inkling2/metal/internal/inkling2_metal_impl.h"
#include "core/moe_grouping.h"
#include "shared/metal_params.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace cinder
{
namespace inkling2_metal_detail
{

int Inkling2MetalBackend::alloc_state_paged(const KvPoolConfig &kv)
{
	if (schedule_.empty())
		return -EINVAL;
	if (kv.max_seq_len == 0u || kv.max_slots == 0u || kv.max_slots > kMaxBatchSlots ||
	    !recurrent_state_format_is_valid_live(kv.live_state_format) ||
	    !recurrent_state_format_is_valid_cached(kv.cached_state_format))
		return -EINVAL;

	(void)sync();
	if (experts_only_) {
		@autoreleasepool {
			clear_state();
		}
		max_slots_ = kv.max_slots;
		max_seq_len_ = kv.max_seq_len;
		return 0;
	}

	/* Configure aside so a rejected request keeps the current allocation. */
	Inkling2KvState fresh;
	int rc = fresh.configure(cfg_, schedule_, layer_start_, layer_end_, kv);
	if (rc != 0)
		return rc;
	const size_t conv_bytes = fresh.conv_bytes();
	@autoreleasepool {
		clear_state();
		slots_.assign(kv.max_slots, std::vector<VisitGpu>(schedule_.size()));
		kv_k_.assign(schedule_.size(), nil);
		kv_v_.assign(schedule_.size(), nil);
		for (uint32_t v = 0u; v < static_cast<uint32_t>(schedule_.size()) && rc == 0; v++) {
			if (!fresh.visit(v).owned)
				continue;
			/* K / V rows are only read after being written; only the history is zeroed. */
			kv_k_[v] = alloc_buf(static_cast<size_t>(fresh.visit_k_bytes(v)));
			kv_v_[v] = alloc_buf(static_cast<size_t>(fresh.visit_v_bytes(v)));
			if (kv_k_[v] == nil || kv_v_[v] == nil)
				rc = -ENOMEM;
			for (auto &slot : slots_) {
				slot[v].conv = alloc_zero_buf(conv_bytes);
				if (slot[v].conv == nil)
					rc = -ENOMEM;
			}
		}
		if (rc == 0 && fresh.has_pool()) {
			const size_t table_bytes =
				fresh.pool().block_table_count() * sizeof(uint32_t);
			block_table_buf_ = alloc_buf(table_bytes);
			if (block_table_buf_ == nil) {
				rc = -ENOMEM;
			} else {
				std::memcpy([block_table_buf_ contents],
				            fresh.pool().block_table_data(), table_bytes);
				fresh.pool().clear_dirty();
			}
		}
		if (rc != 0)
			clear_state();
	}
	if (rc != 0)
		return rc;
	kv_ = std::move(fresh);
	max_slots_ = kv.max_slots;
	max_seq_len_ = kv.max_seq_len;
	/* The staged chunk rows follow the cache row format: rebuild the scratch on the next forward. */
	scratch_.release(rt_);
	n_hidden_ = 0u;
	depth_.clear();
	clear_split_state();
	return 0;
}

uint32_t Inkling2MetalBackend::max_slots() const
{
	return std::max(1u, max_slots_);
}

/* ---- paged KV pool surface (full-attention visits) ---- */

bool Inkling2MetalBackend::can_reserve_batch_kv_blocks(const BatchItem *items,
                                                       uint32_t n_items) const
{
	return kv_.can_reserve(items, n_items);
}

int Inkling2MetalBackend::reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items)
{
	return kv_.reserve(items, n_items);
}

uint32_t Inkling2MetalBackend::count_matching_prefix_blocks(const int32_t *token_ids,
                                                            uint32_t n_tokens) const
{
	return kv_.count_matching_prefix_blocks(token_ids, n_tokens);
}

int Inkling2MetalBackend::match_and_pin_prefix_blocks(uint32_t slot_id, const int32_t *token_ids,
                                                      uint32_t n_tokens,
                                                      uint32_t &matched_tokens_out)
{
	return kv_.match_and_pin_prefix_blocks(slot_id, token_ids, n_tokens, matched_tokens_out);
}

int Inkling2MetalBackend::commit_full_kv_blocks(uint32_t slot_id, const int32_t *all_token_ids,
                                                uint32_t pos_start, uint32_t n_tokens)
{
	return kv_.commit_full_blocks(slot_id, all_token_ids, pos_start, n_tokens);
}

void Inkling2MetalBackend::truncate_slot_kv_blocks(uint32_t slot_id, uint32_t keep_blocks)
{
	kv_.truncate_slot(slot_id, keep_blocks);
}

KvPoolStats Inkling2MetalBackend::kv_pool_stats() const
{
	return kv_.stats();
}

/* ---- prefix snapshots: per-visit K / V (window tail on sliding visits) + short-convolution taps ---- */

int Inkling2MetalBackend::capture_state_snapshot_slot(uint32_t slot_id, uint32_t seq_len,
                                                      uint32_t /*mtp_seq_len*/, StateSnapshot &out)
{
	out = StateSnapshot{};
	if (experts_only_ || slot_id >= slots_.size())
		return -EINVAL;
	Inkling2SnapshotPlan plan;
	int rc = kv_.plan_capture(slot_id, seq_len, kSnapMagicMetal, plan);
	if (rc != 0)
		return rc;
	rc = sync(); /* the rows are read on the host: let every queued forward land first */
	if (rc != 0)
		return rc;

	StateSnapshot snap;
	snap.seq_len = seq_len;
	snap.payload.resize(plan.layout.total_bytes);
	std::memcpy(snap.payload.data(), &plan.hdr, sizeof(plan.hdr));
	for (const Inkling2SnapshotVisit &sv : plan.layout.visits) {
		rc = inkling2_read_visit_rows(
			kv_, sv.visit, slot_id, sv.pos_start, sv.n_rows,
			static_cast<const uint8_t *>([kv_k_[sv.visit] contents]),
			static_cast<const uint8_t *>([kv_v_[sv.visit] contents]),
			snap.payload.data() + sv.k_offset, snap.payload.data() + sv.v_offset);
		if (rc != 0)
			return rc;
		std::memcpy(snap.payload.data() + sv.conv_offset,
		            [slots_[slot_id][sv.visit].conv contents], plan.layout.conv_bytes);
	}
	out = std::move(snap);
	return 0;
}

int Inkling2MetalBackend::restore_state_snapshot_slot(uint32_t slot_id, const StateSnapshot &snap,
                                                      uint32_t restore_seq_len,
                                                      uint32_t skip_kv_blocks)
{
	if (experts_only_ || slot_id >= slots_.size())
		return -EINVAL;
	int rc = sync(); /* queued forwards may still read the blocks about to be rewritten */
	if (rc != 0)
		return rc;
	Inkling2SnapshotPlan plan;
	rc = kv_.begin_restore(slot_id, snap, kSnapMagicMetal, restore_seq_len, skip_kv_blocks,
	                       plan);
	if (rc != 0)
		return rc;

	const uint8_t *payload = snap.payload.data();
	for (const Inkling2SnapshotVisit &sv : plan.layout.visits) {
		uint32_t pos0 = 0u, rows = 0u;
		inkling2_restore_span(sv, plan.skip_kv_blocks, pos0, rows);
		const size_t skip_rows = static_cast<size_t>(pos0 - sv.pos_start);
		rc = inkling2_write_visit_rows(
			kv_, sv.visit, slot_id, pos0, rows,
			static_cast<uint8_t *>([kv_k_[sv.visit] contents]),
			static_cast<uint8_t *>([kv_v_[sv.visit] contents]),
			payload + sv.k_offset + skip_rows * kv_.n_kv_heads() * kv_.k_row_bytes(),
			payload + sv.v_offset + skip_rows * kv_.n_kv_heads() * kv_.v_row_bytes());
		if (rc != 0)
			return rc;
		std::memcpy([slots_[slot_id][sv.visit].conv contents], payload + sv.conv_offset,
		            plan.layout.conv_bytes);
	}
	return 0;
}

void Inkling2MetalBackend::reset_slot(uint32_t slot_id)
{
	if (slot_id >= slots_.size())
		return;
	(void)sync();
	kv_.release_slot(slot_id);
	for (VisitGpu &st : slots_[slot_id]) {
		if (st.conv != nil)
			std::memset([st.conv contents], 0, kv_.conv_bytes());
	}
}

void Inkling2MetalBackend::reset_state()
{
	(void)sync();
	kv_.release_all();
	for (auto &slot : slots_) {
		for (VisitGpu &st : slot) {
			if (st.conv != nil)
				std::memset([st.conv contents], 0, kv_.conv_bytes());
		}
	}
}

int Inkling2MetalBackend::snapshot_recurrent_state()
{
	return -ENOTSUP;
}

int Inkling2MetalBackend::rollback_recurrent_state()
{
	return -ENOTSUP;
}

void Inkling2MetalBackend::clear_state()
{
	for (auto &slot : slots_) {
		for (VisitGpu &st : slot)
			release_buf(st.conv);
	}
	slots_.clear();
	for (id<MTLBuffer> &b : kv_k_)
		release_buf(b);
	for (id<MTLBuffer> &b : kv_v_)
		release_buf(b);
	kv_k_.clear();
	kv_v_.clear();
	release_buf(block_table_buf_);
	kv_.clear();
	max_slots_ = 0u;
	max_seq_len_ = 0u;
}

/*
 * Mirrors the host block tables of the full-attention visits into block_table_buf_. The device reads
 * them while a queued forward runs, so the tables are only rewritten once the queue has drained.
 */
int Inkling2MetalBackend::sync_block_tables()
{
	if (!kv_.has_pool())
		return 0;
	KvBlockPool &pool = kv_.pool();
	if (!pool.any_dirty())
		return 0;
	if (block_table_buf_ == nil)
		return -EINVAL;
	const int rc = sync();
	if (rc != 0)
		return rc;
	auto *dst = static_cast<uint32_t *>([block_table_buf_ contents]);
	const uint32_t *src = pool.block_table_data();
	const uint32_t stride = pool.max_blocks_per_slot();
	for (uint32_t s = 0u; s < pool.max_slots(); s++) {
		uint32_t lo = 0u, hi = 0u;
		if (pool.slot_dirty_range(s, lo, hi)) {
			const size_t off = static_cast<size_t>(s) * stride + lo;
			std::memcpy(dst + off, src + off,
			            static_cast<size_t>(hi - lo) * sizeof(uint32_t));
		}
	}
	pool.clear_dirty();
	return 0;
}

/* ------------------------------------------------------------------ */
/* Scratch                                                            */
/* ------------------------------------------------------------------ */

int Inkling2MetalBackend::ensure_scratch(uint32_t n_tokens)
{
	if (n_tokens <= scratch_.cap)
		return 0;
	/* In-flight forward work may still read the old buffers: surface its failure instead of dropping it. */
	const int src = sync();
	if (src != 0)
		return src;
	scratch_.release(rt_);

	const uint32_t cap = std::max({n_tokens, 128u, max_slots_});
	const Inkling2Params &ik = cfg_.inkling2;
	const size_t d = cfg_.d_model;
	const size_t qd = static_cast<size_t>(cfg_.n_heads) * cfg_.head_dim;
	const size_t kvd = static_cast<size_t>(cfg_.n_kv_heads) * cfg_.head_dim;
	const size_t n_blocks = ceil_div(cfg_.n_layers, ik.attn_res_block);
	const size_t K = ik.shortconv_kernel;
	const size_t nd = static_cast<size_t>(cap) * d;
	const size_t rank = ik.loop_gate_rank;
	const uint32_t n_local = exp_end_ - exp_start_;

	Scratch &s = scratch_;
	s.cap = cap;
	bool ok = true;
	auto f32 = [&](id<MTLBuffer> &dst, size_t elems) {
		dst = alloc_buf(f32_bytes(elems));
		ok = ok && dst != nil;
	};

	/* MoE + split-MoE buffers (needed in both full and experts_only modes). */
	f32(s.split_ffn_in, nd);
	f32(s.split_local_out, nd);
	s.expert_ids = alloc_buf(static_cast<size_t>(cap) * cfg_.n_experts_used * sizeof(int32_t));
	f32(s.expert_weights, static_cast<size_t>(cap) * cfg_.n_experts_used);
	f32(s.moe_act, static_cast<size_t>(cap) * cfg_.n_experts_used * cfg_.d_ff_expert);
	ok = ok && s.expert_ids != nil;

	if (n_local > 0u && n_local <= METAL_MOE_GROUP_MAX_LOCAL_EXPERTS) {
		const size_t max_rows = static_cast<size_t>(cap) * cfg_.n_experts_used;
		const uint32_t max_tiles =
			moe_max_group_tiles(cap, cfg_.n_experts_used, n_local, METAL_MATMUL_BM_MMA);
		s.moe_expert_offsets =
			alloc_buf((static_cast<size_t>(n_local) + 1u) * sizeof(uint32_t));
		s.moe_tile_offsets =
			alloc_buf((static_cast<size_t>(n_local) + 1u) * sizeof(uint32_t));
		s.moe_sorted_idx = alloc_buf(max_rows * sizeof(uint32_t));
		s.moe_tok_slot = alloc_buf(max_rows * sizeof(uint32_t));
		s.moe_tile_map = alloc_buf(static_cast<size_t>(std::max(1u, max_tiles)) *
		                           sizeof(MetalMoeTileDesc));
		s.moe_indirect = alloc_buf(sizeof(MetalMoeIndirectArgs));
		f32(s.moe_sorted_x, max_rows * d);
		s.moe_group_experts_cap = n_local;
		ok = ok && s.moe_expert_offsets != nil && s.moe_tile_offsets != nil &&
		     s.moe_sorted_idx != nil && s.moe_tok_slot != nil && s.moe_tile_map != nil &&
		     s.moe_indirect != nil;
	}

	if (!experts_only_) {
		f32(s.hidden, nd);
		for (uint32_t i = 0u; i < 3u; i++)
			f32(s.x[i], nd);
		f32(s.blk, n_blocks * nd);
		f32(s.bank, n_blocks * nd);
		f32(s.bank_out, nd);
		f32(s.prelude_x, nd);
		f32(s.in_buf, 3u * nd);
		f32(s.mixed, 3u * nd);
		f32(s.msgs, 4u * nd);
		f32(s.ctrl_g, 6u * nd);
		for (uint32_t i = 0u; i < 3u; i++) {
			f32(s.ctrl_low[i], static_cast<size_t>(cap) * rank);
			f32(s.ctrl_gain[i], nd);
			f32(s.ctrl_forget[i], nd);
		}
		f32(s.q, static_cast<size_t>(cap) * qd);
		f32(s.k, static_cast<size_t>(cap) * kvd);
		f32(s.v, static_cast<size_t>(cap) * kvd);
		f32(s.rel, static_cast<size_t>(cap) * cfg_.n_heads * ik.rel_dim);
		f32(s.sink, static_cast<size_t>(cap) * cfg_.n_heads);
		f32(s.gate, static_cast<size_t>(cap) * qd);
		f32(s.dyn_k, static_cast<size_t>(cap) * K * cfg_.n_kv_heads);
		f32(s.dyn_v, static_cast<size_t>(cap) * K * cfg_.n_kv_heads);
		f32(s.att, static_cast<size_t>(cap) * qd);
		/* Staged K / V rows of a chunk use the cache row format, so they follow the KV types. */
		const size_t k_rb = kv_.configured()
		                            ? kv_.k_row_bytes()
		                            : kv_row_bytes(KvCacheType::F16, cfg_.head_dim);
		const size_t v_rb = kv_.configured()
		                            ? kv_.v_row_bytes()
		                            : kv_row_bytes(KvCacheType::F16, cfg_.head_dim);
		s.kc = alloc_buf(static_cast<size_t>(cap) * cfg_.n_kv_heads * k_rb);
		s.vc = alloc_buf(static_cast<size_t>(cap) * cfg_.n_kv_heads * v_rb);
		f32(s.router_logits, static_cast<size_t>(cap) * cfg_.n_experts);
		f32(s.head_h, nd);
		ok = ok && s.kc != nil && s.vc != nil;
	}
	if (!ok) {
		s.release(rt_);
		return -ENOMEM;
	}
	n_hidden_ = 0u;
	depth_.clear();
	clear_split_state();
	return 0;
}

int Inkling2MetalBackend::ensure_logits(size_t bytes)
{
	if (logits_buf_ != nil && [logits_buf_ length] >= bytes)
		return 0;
	/* In-flight forward work may still read the old buffer: surface its failure instead of dropping it. */
	const int src = sync();
	if (src != 0)
		return src;
	release_buf(logits_buf_);
	logits_buf_ = alloc_buf(bytes);
	return logits_buf_ != nil ? 0 : -ENOMEM;
}

} /* namespace inkling2_metal_detail */

} /* namespace cinder */
