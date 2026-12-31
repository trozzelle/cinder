/*
 * Cinder: modalities/inkling2/hip/inkling2_hip_step.cpp
 */

#include "modalities/inkling2/hip/internal/inkling2_hip_impl.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>

namespace cinder
{
namespace inkling2_hip_detail
{

int Inkling2HipBackend::run_layer_range_slot(uint32_t layer_start, uint32_t layer_end,
                                             uint32_t slot_id, uint32_t pos, uint32_t n_tokens)
{
	if (layer_start == layer_end)
		return 0;
	uint32_t v_start = 0u, v_end = 0u;
	int rc = resolve_visit_range(layer_start, layer_end, v_start, v_end);
	if (rc != 0)
		return rc;
	if (slots_.empty() || slot_id >= slots_.size() || n_tokens == 0u || n_tokens > n_hidden_)
		return -EINVAL;
	if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
		return -EINVAL;
	if (v_start > 0u && (depth_visit_idx_ != v_start || depth_n_tokens_ != n_tokens))
		return -EINVAL;

	rc = prepare_kv_blocks(v_start, v_end, slot_id, pos, n_tokens);
	if (rc != 0)
		return rc;

	/* The pass overwrites the scratch a pending expert-split visit still reads. */
	clear_split_state();
	HipDepthCursor cur = (v_start == 0u) ? HipDepthCursor{} : depth_cur_;
	const bool want_scope = scope_plan_active(scope_plan_, scope_capture_);
	if (scope_capture_active(scope_plan_, scope_capture_))
		scope_prepare_capture(*scope_plan_, *scope_capture_);
	rc = (!want_scope && graph_decode_eligible(n_tokens))
	             ? run_visit_range_graphed(slot_id, pos, v_start, v_end, cur)
	             : run_visit_range(slot_id, pos, n_tokens, 0u, v_start, v_end, cur, false,
	                               want_scope ? scope_plan_ : nullptr, scope_capture_);
	if (rc != 0)
		return rc;
	n_hidden_ = n_tokens;
	depth_visit_idx_ = v_end;
	depth_n_tokens_ = n_tokens;
	depth_cur_ = cur;
	final_blocks_ = (v_end == static_cast<uint32_t>(schedule_.size())) ? depth_cur_.nb : 0u;
	return 0;
}

int Inkling2HipBackend::run_layer_range_batched(uint32_t layer_start, uint32_t layer_end,
                                                const BatchItem *items, uint32_t n_items)
{
	if (n_items == 0u || layer_start == layer_end)
		return 0;
	uint32_t v_start = 0u, v_end = 0u;
	int rc = resolve_visit_range(layer_start, layer_end, v_start, v_end);
	if (rc != 0)
		return rc;
	rc = validate_batch_items(items, n_items, max_slots(), max_seq_len_, true);
	if (rc != 0)
		return rc;
	if (slots_.empty() || n_items > n_hidden_)
		return -EINVAL;
	if (v_start > 0u && (depth_visit_idx_ != v_start || depth_n_tokens_ != n_items))
		return -EINVAL;

	rc = prepare_kv_blocks_batched(v_start, v_end, items, n_items);
	if (rc != 0)
		return rc;

	/* The pass overwrites the scratch a pending expert-split visit still reads. */
	clear_split_state();
	bool any_scope = false;
	for (uint32_t i = 0u; i < n_items; i++) {
		const scope::ScopePlan *bplan =
			(i < scope_batch_plans_.size()) ? scope_batch_plans_[i] : nullptr;
		scope::ScopeStepCapture *bcap =
			(i < scope_batch_captures_.size()) ? scope_batch_captures_[i] : nullptr;
		if (scope_capture_active(bplan, bcap))
			scope_prepare_capture(*bplan, *bcap);
		if (scope_plan_active(bplan, bcap))
			any_scope = true;
	}
	HipDepthCursor end_cur{};
	/* One single-token pass per item over its own scratch row; a single item replays as a graph. */
	for (uint32_t i = 0u; i < n_items; i++) {
		const scope::ScopePlan *bplan =
			(i < scope_batch_plans_.size()) ? scope_batch_plans_[i] : nullptr;
		scope::ScopeStepCapture *bcap =
			(i < scope_batch_captures_.size()) ? scope_batch_captures_[i] : nullptr;
		const bool item_scope = scope_plan_active(bplan, bcap);
		HipDepthCursor row_cur = (v_start == 0u) ? HipDepthCursor{} : depth_cur_;
		rc = (!any_scope && n_items == 1u && graph_decode_eligible(1u))
		             ? run_visit_range_graphed(items[i].slot_id, items[i].pos, v_start,
		                                       v_end, row_cur)
		             : run_visit_range(items[i].slot_id, items[i].pos, 1u, i, v_start,
		                               v_end, row_cur, false, item_scope ? bplan : nullptr,
		                               item_scope ? bcap : nullptr);
		if (rc != 0)
			return rc;
		end_cur = row_cur;
	}
	n_hidden_ = n_items;
	depth_visit_idx_ = v_end;
	depth_n_tokens_ = n_items;
	depth_cur_ = end_cur;
	final_blocks_ = (v_end == static_cast<uint32_t>(schedule_.size())) ? depth_cur_.nb : 0u;
	return 0;
}

/* ------------------------------------------------------------------ */
/* HIP Graph decode capture                                           */
/* ------------------------------------------------------------------ */

/*
 * A single-token decode step replays as one graph: every kernel in it is a static launch, and the
 * two position-dependent ones (fused Q / K / R / V commit, attention) read DecodeStepArgs.
 */
bool Inkling2HipBackend::graph_decode_eligible(uint32_t n_tokens) const
{
	return graph_ready_ && graph_requested_ && n_tokens == 1u;
}

/*
 * A depth cursor as one word (block counts stay far below 256): the start shape of a graph key and
 * the end state a replay restores.
 */
uint32_t Inkling2HipBackend::pack_depth_cursor(const HipDepthCursor &c)
{
	return (c.nb & 0xFFu) | ((c.n_bank & 0xFFu) << 8) | (c.has_prelude_x ? (1u << 16) : 0u) |
	       (c.has_bank ? (1u << 17) : 0u);
}

HipDepthCursor Inkling2HipBackend::unpack_depth_cursor(uint64_t word)
{
	HipDepthCursor c{};
	c.nb = static_cast<uint32_t>(word & 0xFFu);
	c.n_bank = static_cast<uint32_t>((word >> 8) & 0xFFu);
	c.has_prelude_x = ((word >> 16) & 1u) != 0u;
	c.has_bank = ((word >> 17) & 1u) != 0u;
	return c;
}

/* Uploads the step's DecodeStepArgs: an ordinary async copy, never part of a recording. */
int Inkling2HipBackend::upload_step_args(uint32_t pos, uint32_t slot_id)
{
	if (step_args_pending_) {
		int rc = sync();
		if (rc != 0)
			return rc;
	}
	h_step_args_ = DecodeStepArgs{pos, pos + 1u, slot_id, 0u, pos};
	int rc = memcpy_async(d_step_args_, &h_step_args_, sizeof(h_step_args_),
	                      kHipMemcpyHostToDevice);
	if (rc != 0)
		return rc;
	step_args_pending_ = true;
	return 0;
}

/*
 * One single-token decode step of a visit range through the graph cache: DecodeStepArgs go to the
 * device first, then the whole forward replays as one graph, recorded by the first step with this
 * key. Without a usable graph the cache runs the same indirect kernels eagerly. `cur` is the depth
 * cursor before the range on entry and after it on return; a replay restores the end state the
 * recording left.
 */
int Inkling2HipBackend::run_visit_range_graphed(uint32_t slot, uint32_t pos, uint32_t v_start,
                                                uint32_t v_end, HipDepthCursor &cur)
{
	int rc = upload_step_args(pos, slot);
	if (rc != 0)
		return rc;

	HipGraphKey key{};
	key.v_start = v_start;
	key.v_end = v_end;
	key.slot_id = slot;
	key.matmul_path = static_cast<uint32_t>(active_matmul_path());
	key.kv_gen = graph_gen_;
	key.shape = pack_depth_cursor(cur);

	/* A recording starts from an idle stream. */
	if (stream_dirty_ && graph_cache_.needs_capture(key)) {
		rc = sync();
		if (rc != 0)
			return rc;
	}

	uint64_t end_state = 0u;
	struct Step {
		Inkling2HipBackend *self;
		uint32_t slot;
		uint32_t pos;
		uint32_t v_start;
		uint32_t v_end;
		const HipDepthCursor *start;
		uint64_t *end_state;
	} step{this, slot, pos, v_start, v_end, &cur, &end_state};
	rc = graph_cache_.run_or_capture(
		key, rt_.stream(),
		[&step]() {
			HipDepthCursor c = *step.start; /* a retry restarts from the same cursor */
			const int r = step.self->run_visit_range(step.slot, step.pos, 1u, 0u,
		                                                 step.v_start, step.v_end, c, true);
			if (r == 0)
				*step.end_state = pack_depth_cursor(c);
			return r;
		},
		nullptr, &end_state);
	stream_dirty_ = true; /* a replay leaves work on the stream */
	if (rc != 0)
		return rc;
	cur = unpack_depth_cursor(end_state);
	return 0;
}

/*
 * Destroys every cached graph. A graph freezes buffer and weight pointers, kernel choices and the
 * slot / visit range it ran, so it cannot outlive a change to any of them.
 */
void Inkling2HipBackend::invalidate_graphs()
{
	graph_gen_++;
	if (graph_cache_.size() != 0u)
		(void)sync(); /* a replay in flight may still read what is about to change */
	graph_cache_.invalidate_all();
}

/*
 * Resolve [arg_start, arg_end) to visit indices [v_start, v_end).
 *
 * Compatibility sentinel: when this backend owns the full physical stack
 * (`owns_full_stack() == true`), callers using the single-GPU convention
 * `(0, cfg_.n_layers)` map to the full visit schedule `[0, n_visits)`.
 * Partial-stack backends (`!owns_full_stack()`) always interpret
 * `[arg_start, arg_end)` strictly as visit indices and reject any visit
 * whose physical layer falls outside `[layer_start_, layer_end_)`.
 */
int Inkling2HipBackend::resolve_visit_range(uint32_t arg_start, uint32_t arg_end, uint32_t &v_start,
                                            uint32_t &v_end) const
{
	if (!model_loaded_ || experts_only_ || schedule_.empty())
		return -EINVAL;
	if (arg_start == arg_end) {
		v_start = arg_start;
		v_end = arg_end;
		return 0;
	}
	const uint32_t n_visits = static_cast<uint32_t>(schedule_.size());
	if (owns_full_stack() && arg_start == 0u && arg_end == cfg_.n_layers) {
		v_start = 0u;
		v_end = n_visits;
		return 0;
	}
	if (arg_start > arg_end || arg_end > n_visits)
		return -EINVAL;
	for (uint32_t v = arg_start; v < arg_end; v++) {
		const uint32_t l = schedule_[v].layer;
		if (l < layer_start_ || l >= layer_end_)
			return -EINVAL;
	}
	v_start = arg_start;
	v_end = arg_end;
	return 0;
}

void Inkling2HipBackend::prune_dead_loop_state(HipDepthCursor &cur, uint32_t next_v) const
{
	const Inkling2Params &ik = cfg_.inkling2;
	const uint32_t n_prelude = ik.loop_start;
	const uint32_t core_len = ik.loop_end - ik.loop_start;
	const uint32_t core_end_v = n_prelude + ik.loop_passes * core_len;
	if (next_v >= core_end_v) {
		cur.has_prelude_x = false;
		cur.n_bank = 0u;
		cur.has_bank = false;
	} else if (next_v > n_prelude && core_len > 0u && schedule_[next_v].core &&
	           schedule_[next_v].layer == ik.loop_start) {
		cur.n_bank = 0u;
		cur.has_bank = false;
	}
}

int Inkling2HipBackend::prepare_visit_boundary(HipDepthCursor &cur, uint32_t v, uint32_t n,
                                               uint32_t t0, bool &has_msgs)
{
	has_msgs = false;
	const Inkling2Params &ik = cfg_.inkling2;
	const uint32_t n_prelude = ik.loop_start;
	const uint32_t core_len = ik.loop_end - ik.loop_start;
	const uint32_t core_end_v = n_prelude + ik.loop_passes * core_len;
	const uint32_t n_prelude_blks = inkling2_prelude_blocks(cfg_);
	const size_t row = static_cast<size_t>(t0) * cfg_.d_model;
	const size_t span = static_cast<size_t>(n) * cfg_.d_model * sizeof(float);

	if (v == n_prelude && core_len > 0u) {
		if (ik.loop_passes > 1u) {
			int rc = memcpy_async(s_.prelude_x + row, s_.x + row, span,
			                      kHipMemcpyDeviceToDevice);
			if (rc != 0)
				return rc;
			cur.has_prelude_x = true;
		} else {
			cur.has_prelude_x = false;
		}
		cur.n_bank = 0u;
		cur.has_bank = false;
	} else if (schedule_[v].core && schedule_[v].pass > 0u &&
	           schedule_[v].layer == ik.loop_start) {
		if (!cur.has_prelude_x || cur.nb < n_prelude_blks)
			return -EINVAL;
		const uint32_t nbank =
			(cur.nb > n_prelude_blks + 1u) ? (cur.nb - n_prelude_blks - 1u) : 0u;
		if (nbank > n_bank_)
			return -EINVAL;
		int rc = 0;
		if (nbank > 0u) {
			const float *src_blocks =
				s_.blocks +
				static_cast<size_t>(n_prelude_blks + 1u) * blk_stride() + row;
			rc = k_copy_bank(src_blocks, s_.bank + row, blk_stride(), n * cfg_.d_model,
			                 nbank);
		}
		if (rc == 0)
			rc = memcpy_async(s_.bank_out + row, s_.x + row, span,
			                  kHipMemcpyDeviceToDevice);
		if (rc == 0)
			rc = memcpy_async(s_.x + row, s_.prelude_x + row, span,
			                  kHipMemcpyDeviceToDevice);
		if (rc != 0)
			return rc;
		cur.n_bank = nbank;
		cur.has_bank = true;
		cur.nb = n_prelude_blks;
		if (schedule_[v].pass + 1u >= ik.loop_passes)
			cur.has_prelude_x = false;
	} else if (v == core_end_v) {
		cur.has_prelude_x = false;
		cur.n_bank = 0u;
		cur.has_bank = false;
	}

	if (schedule_[v].core && schedule_[v].pass > 0u) {
		if (!cur.has_bank)
			return -EINVAL;
		const uint32_t l = schedule_[v].layer;
		int rc = k_mix(s_.bank + row, blk_stride(), cur.n_bank, s_.bank_out + row,
		               layers_[l].msg_query, nullptr, s_.msgs + row, blk_stride(), n,
		               kInkling2CtrlCount, cfg_.d_model, kMixNormEps, 0.0f);
		if (rc != 0)
			return rc;
		has_msgs = true;
	}
	return 0;
}

} /* namespace inkling2_hip_detail */

} /* namespace cinder */
