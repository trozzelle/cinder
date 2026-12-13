/*
 * Cinder engine: engine/inkling2_cpu.cpp
 *
 * Exact FP32 reference ComputeBackend for Inkling 2 (inkling2_loop):
 *   - 48-visit looped schedule (prelude, 3 x shared-weight core, coda) with
 *     per-visit KV cache (F16, ring buffer on sliding layers) and per-visit
 *     causal short-convolution state,
 *   - depth attention residuals (AttnRes) over normalized block states,
 *   - relative-bias + per-token sink attention without RoPE, with L2-clipped
 *     Q / K / relative states, RMS-normalized V and log-scaled positions on
 *     full-attention layers,
 *   - cross-pass message controllers on looped passes,
 *   - sigmoid-routed MoE with per-expert output scales and the softcapped
 *     SiTU activation, and softcapped output logits,
 *   - full support for dual-GPU expert-split (4-stage split-MoE + experts_only)
 *     and visit-aware layer-split (Inkling2BoundaryState over shared slabs).
 *
 * Serves as the numerical oracle for the Metal and HIP Inkling 2 backends.
 * Matrices are read through the format-dispatched quant_format API, so any
 * weight format with a QuantCpuOps handler works unchanged.
 */

#include "backend.h"
#include "cpu_parallel.h"
#include "ggml_dequant.h"
#include "scope_types.h"
#include "inkling2_model.h"
#include "quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace cinder {

std::unique_ptr<ComputeBackend> create_inkling2_cpu_backend();

namespace {

constexpr float kMixNormEps    = 1e-6f;  /* depth-mix and controller RMS norms */
constexpr float kRouterNormEps = 1e-20f; /* router weight normalization */

inline float sigmoid_f32(float x)
{
	return 1.0f / (1.0f + std::exp(-x));
}

void write_floats_wire(uint8_t *dst, const float *src, size_t n, bool wire_f32)
{
	if (wire_f32) {
		std::memcpy(dst, src, n * sizeof(float));
		return;
	}
	for (size_t i = 0u; i < n; i++) {
		const uint16_t h = f32_to_f16(src[i]);
		std::memcpy(dst + i * sizeof(uint16_t), &h, sizeof(uint16_t));
	}
}

void read_floats_wire(const uint8_t *src, float *dst, size_t n, bool wire_f32)
{
	if (wire_f32) {
		std::memcpy(dst, src, n * sizeof(float));
		return;
	}
	for (size_t i = 0u; i < n; i++) {
		uint16_t h = 0u;
		std::memcpy(&h, src + i * sizeof(uint16_t), sizeof(uint16_t));
		dst[i] = f16_to_f32(h);
	}
}

/* y = x / rms(x) (unweighted) or x / rms(x) * w */
void rmsnorm_row(const float *x, const float *w, float *y, uint32_t n, float eps)
{
	float ss = 0.0f;
	for (uint32_t i = 0u; i < n; i++)
		ss += x[i] * x[i];
	const float s = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
	for (uint32_t i = 0u; i < n; i++)
		y[i] = x[i] * s * (w ? w[i] : 1.0f);
}

/* x <- (x * scale) * t / max(|x * scale|, t), per contiguous vector of n */
void l2_clip_row(float *x, const float *scale, uint32_t n, float t)
{
	float ss = 0.0f;
	for (uint32_t i = 0u; i < n; i++) {
		if (scale)
			x[i] *= scale[i];
		ss += x[i] * x[i];
	}
	const float f = t / std::max(std::sqrt(ss), t);
	for (uint32_t i = 0u; i < n; i++)
		x[i] *= f;
}

float dot_f32(const float *a, const float *b, uint64_t n)
{
	float s = 0.0f;
	for (uint64_t i = 0u; i < n; i++)
		s += a[i] * b[i];
	return s;
}

/* Per-slot, per-visit short-convolution history. */
struct VisitState {
	std::vector<float> conv; /* [conv_channels][kernel - 1], oldest tap first */
};

/* K / V arrays of one visit: the paged pool (full visit) or the per-slot rings (sliding visit). */
struct VisitKv {
	std::vector<uint8_t> k; /* [phys_blocks][kv_head][16 rows][k_row_bytes] */
	std::vector<uint8_t> v;
};

/* Cross-visit depth-residual and loop-pass state for a contiguous token batch. */
struct DepthState {
	uint32_t                        visit_idx     = 0u;
	uint32_t                        n_tokens      = 0u;
	std::vector<std::vector<float>> blocks;        /* [nb][n_tokens * d_model] */
	std::vector<float>              prelude_x;     /* [n_tokens * d_model] if has_prelude_x */
	bool                            has_prelude_x = false;
	std::vector<std::vector<float>> bank;          /* [n_bank][n_tokens * d_model] if has_bank */
	std::vector<float>              bank_out;      /* [n_tokens * d_model] if has_bank */
	bool                            has_bank      = false;

	void clear()
	{
		visit_idx     = 0u;
		n_tokens      = 0u;
		blocks.clear();
		prelude_x.clear();
		has_prelude_x = false;
		bank.clear();
		bank_out.clear();
		has_bank      = false;
	}
};

class Inkling2CpuBackend final : public ComputeBackend {
public:
	Inkling2CpuBackend()
	{
		uint32_t hw = std::thread::hardware_concurrency();
		hw = std::max(1u, std::min(hw, 8u));
		pool_ = std::make_unique<SimplePool>(hw);
	}

	BackendKind kind() const override { return BackendKind::Cpu; }
	std::string device_name() const override { return "CPU FP32 Reference (Inkling 2)"; }

	int load_model(const ModelStore &store,
		       const ModelConfig &cfg,
		       uint32_t layer_start,
		       uint32_t layer_end,
		       bool load_embed,
		       bool load_head,
		       const ExpertSlice &slice) override
	{
		if (!cfg.is_inkling2())
			return -EINVAL;
		if (slice.load_mtp)
			return -ENOTSUP;
		if (layer_start > layer_end || layer_end > cfg.n_layers)
			return -EINVAL;
		if (slice.experts_only && (load_embed || load_head || !cfg.is_moe()))
			return -EINVAL;

		const uint32_t e0 = slice.exp_start;
		const uint32_t e1 = (slice.exp_end == 0xFFFFFFFFu) ? cfg.n_experts : slice.exp_end;
		if (e0 > e1 || e1 > cfg.n_experts)
			return -EINVAL;

		Inkling2LoadPlan plan{};
		plan.layer_start  = layer_start;
		plan.layer_end    = layer_end;
		plan.load_embed   = load_embed;
		plan.load_head    = load_head;
		plan.experts_only = slice.experts_only;

		Inkling2Weights w;
		int rc = resolve_inkling2_weights_slice(store, cfg, plan, w, &load_err_);
		if (rc != 0)
			return rc;

		cfg_          = cfg;
		w_            = std::move(w);
		schedule_     = inkling2_visit_schedule(cfg_);
		layer_start_  = layer_start;
		layer_end_    = layer_end;
		has_embed_    = (!slice.experts_only && load_embed);
		has_head_     = (!slice.experts_only && load_head);
		experts_only_ = slice.experts_only;
		exp_start_    = e0;
		exp_end_      = e1;
		slots_.clear();
		kv_.clear();
		vkv_.clear();
		max_seq_len_ = 0u;
		hidden_.clear();
		n_hidden_ = 0u;
		depth_.clear();
		final_blocks_.clear();
		clear_split_state();
		return 0;
	}

	int alloc_state_paged(const KvPoolConfig &kv) override
	{
		if (schedule_.empty())
			return -EINVAL;
		if (kv.max_seq_len == 0u || kv.max_slots == 0u || kv.max_slots > kMaxBatchSlots ||
		    !recurrent_state_format_is_valid_live(kv.live_state_format) ||
		    !recurrent_state_format_is_valid_cached(kv.cached_state_format))
			return -EINVAL;

		if (experts_only_) {
			slots_.clear();
			kv_.clear();
			vkv_.clear();
			max_seq_len_ = kv.max_seq_len;
			return 0;
		}

		/* Configure aside so a rejected request keeps the current allocation. */
		Inkling2KvState fresh;
		const int rc = fresh.configure(cfg_, schedule_, layer_start_, layer_end_, kv);
		if (rc != 0)
			return rc;

		std::vector<VisitKv> arrays(schedule_.size());
		const size_t conv_n = fresh.conv_bytes() / sizeof(float);
		slots_.assign(kv.max_slots, {});
		for (auto &slot : slots_)
			slot.resize(schedule_.size());
		for (uint32_t v = 0u; v < static_cast<uint32_t>(schedule_.size()); v++) {
			if (!fresh.visit(v).owned)
				continue;
			arrays[v].k.assign(static_cast<size_t>(fresh.visit_k_bytes(v)), 0u);
			arrays[v].v.assign(static_cast<size_t>(fresh.visit_v_bytes(v)), 0u);
			for (auto &slot : slots_)
				slot[v].conv.assign(conv_n, 0.0f);
		}
		kv_          = std::move(fresh);
		vkv_         = std::move(arrays);
		max_seq_len_ = kv.max_seq_len;
		return 0;
	}

	uint32_t max_slots() const override
	{
		return static_cast<uint32_t>(std::max<size_t>(1u, slots_.size()));
	}

	/* ---- paged KV pool surface (full visits) ---- */

	bool can_reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) const override
	{
		return kv_.can_reserve(items, n_items);
	}

	int reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) override
	{
		return kv_.reserve(items, n_items);
	}

	uint32_t count_matching_prefix_blocks(const int32_t *token_ids, uint32_t n_tokens) const override
	{
		return kv_.count_matching_prefix_blocks(token_ids, n_tokens);
	}

	int match_and_pin_prefix_blocks(uint32_t slot_id,
					const int32_t *token_ids,
					uint32_t n_tokens,
					uint32_t &matched_tokens_out) override
	{
		return kv_.match_and_pin_prefix_blocks(slot_id, token_ids, n_tokens, matched_tokens_out);
	}

	int commit_full_kv_blocks(uint32_t slot_id,
				  const int32_t *all_token_ids,
				  uint32_t pos_start,
				  uint32_t n_tokens) override
	{
		return kv_.commit_full_blocks(slot_id, all_token_ids, pos_start, n_tokens);
	}

	void truncate_slot_kv_blocks(uint32_t slot_id, uint32_t keep_blocks) override
	{
		kv_.truncate_slot(slot_id, keep_blocks);
	}

	KvPoolStats kv_pool_stats() const override { return kv_.stats(); }

	/* ---- prefix snapshots: per-visit K / V (window tail on sliding visits) + short-convolution taps ---- */

	int capture_state_snapshot_slot(uint32_t slot_id,
					uint32_t seq_len,
					uint32_t /*mtp_seq_len*/,
					StateSnapshot &out) override
	{
		out = StateSnapshot{};
		if (experts_only_ || slot_id >= slots_.size())
			return -EINVAL;
		Inkling2SnapshotPlan plan;
		int rc = kv_.plan_capture(slot_id, seq_len, kSnapMagicCpu, plan);
		if (rc != 0)
			return rc;

		StateSnapshot snap;
		snap.seq_len = seq_len;
		snap.payload.resize(plan.layout.total_bytes);
		std::memcpy(snap.payload.data(), &plan.hdr, sizeof(plan.hdr));
		for (const Inkling2SnapshotVisit &sv : plan.layout.visits) {
			VisitKv &vk = vkv_[sv.visit];
			rc = inkling2_read_visit_rows(kv_, sv.visit, slot_id, sv.pos_start, sv.n_rows,
						      vk.k.data(), vk.v.data(),
						      snap.payload.data() + sv.k_offset,
						      snap.payload.data() + sv.v_offset);
			if (rc != 0)
				return rc;
			std::memcpy(snap.payload.data() + sv.conv_offset, slots_[slot_id][sv.visit].conv.data(),
				    plan.layout.conv_bytes);
		}
		out = std::move(snap);
		return 0;
	}

	int restore_state_snapshot_slot(uint32_t slot_id,
					const StateSnapshot &snap,
					uint32_t restore_seq_len,
					uint32_t skip_kv_blocks) override
	{
		if (experts_only_ || slot_id >= slots_.size())
			return -EINVAL;
		Inkling2SnapshotPlan plan;
		int rc = kv_.begin_restore(slot_id, snap, kSnapMagicCpu, restore_seq_len, skip_kv_blocks, plan);
		if (rc != 0)
			return rc;

		const uint8_t *payload = snap.payload.data();
		for (const Inkling2SnapshotVisit &sv : plan.layout.visits) {
			uint32_t pos0 = 0u, rows = 0u;
			inkling2_restore_span(sv, plan.skip_kv_blocks, pos0, rows);
			const size_t skip_rows = static_cast<size_t>(pos0 - sv.pos_start);
			VisitKv &vk = vkv_[sv.visit];
			rc = inkling2_write_visit_rows(
				kv_, sv.visit, slot_id, pos0, rows, vk.k.data(), vk.v.data(),
				payload + sv.k_offset + skip_rows * kv_.n_kv_heads() * kv_.k_row_bytes(),
				payload + sv.v_offset + skip_rows * kv_.n_kv_heads() * kv_.v_row_bytes());
			if (rc != 0)
				return rc;
			std::memcpy(slots_[slot_id][sv.visit].conv.data(), payload + sv.conv_offset,
				    plan.layout.conv_bytes);
		}
		return 0;
	}

	void reset_slot(uint32_t slot_id) override
	{
		if (slot_id >= slots_.size())
			return;
		kv_.release_slot(slot_id);
		for (VisitState &st : slots_[slot_id])
			std::fill(st.conv.begin(), st.conv.end(), 0.0f);
	}

	void reset_state() override
	{
		kv_.release_all();
		for (auto &slot : slots_) {
			for (VisitState &st : slot)
				std::fill(st.conv.begin(), st.conv.end(), 0.0f);
		}
	}

	int snapshot_recurrent_state() override { return -ENOTSUP; }
	int rollback_recurrent_state() override { return -ENOTSUP; }

	int embed_tokens(const int32_t *token_ids, uint32_t n_tokens) override
	{
		if (schedule_.empty() || !has_embed_ || experts_only_ || !token_ids || n_tokens == 0u)
			return -EINVAL;
		const uint32_t d = cfg_.d_model;
		const WeightBundle eb = weight_bundle_from_tensor_view(w_.token_embd);
		std::vector<float> row(d);
		hidden_.assign(static_cast<size_t>(n_tokens) * d, 0.0f);
		for (uint32_t t = 0u; t < n_tokens; t++) {
			const int32_t id = token_ids[t];
			if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size)
				return -EINVAL;
			dequant_weight_row(eb, static_cast<uint64_t>(id), d, row.data());
			rmsnorm_row(row.data(), w_.token_embd_norm.data(),
				    hidden_.data() + static_cast<size_t>(t) * d, d, cfg_.rms_eps);
		}
		n_hidden_ = n_tokens;
		depth_.clear();
		depth_.visit_idx = 0u;
		depth_.n_tokens  = n_tokens;
		final_blocks_.clear();
		clear_split_state();
		return 0;
	}

	int run_layer_range_slot(uint32_t layer_start,
				 uint32_t layer_end,
				 uint32_t slot_id,
				 uint32_t pos,
				 uint32_t n_tokens) override
	{
		if (layer_start == layer_end)
			return 0;
		uint32_t v_start = 0u, v_end = 0u;
		int rc = resolve_visit_range(layer_start, layer_end, v_start, v_end);
		if (rc != 0)
			return rc;
		if (slot_id >= slots_.size() || n_tokens == 0u || n_tokens > n_hidden_)
			return -EINVAL;
		if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;
		if (v_start > 0u && (depth_.visit_idx != v_start || depth_.n_tokens != n_tokens))
			return -EINVAL;
		if (kv_.range_has_pool_visit(v_start, v_end)) {
			rc = kv_.ensure_writable(slot_id, pos, n_tokens);
			if (rc != 0)
				return rc;
		}

		const size_t nd = static_cast<size_t>(n_tokens) * cfg_.d_model;
		Chunk c;
		c.slot = slot_id;
		c.pos  = pos;
		c.n    = n_tokens;
		c.x.assign(hidden_.begin(), hidden_.begin() + static_cast<ptrdiff_t>(nd));
		if (v_start > 0u) {
			/* Copy rather than move so depth_ stays intact if run_visit_range fails. */
			c.blocks        = depth_.blocks;
			c.prelude_x     = depth_.prelude_x;
			c.has_prelude_x = depth_.has_prelude_x;
			c.bank          = depth_.bank;
			c.bank_out      = depth_.bank_out;
			c.has_bank      = depth_.has_bank;
		}

		if (scope_plan_ && scope_capture_)
			scope_prepare_capture(*scope_plan_, *scope_capture_);
		rc = run_visit_range(c, v_start, v_end, scope_plan_, scope_capture_);
		if (rc != 0)
			return rc;
		std::copy(c.x.begin(), c.x.end(), hidden_.begin());
		n_hidden_            = n_tokens;
		depth_.visit_idx     = v_end;
		depth_.n_tokens      = n_tokens;
		depth_.blocks        = std::move(c.blocks);
		depth_.prelude_x     = std::move(c.prelude_x);
		depth_.has_prelude_x = c.has_prelude_x;
		depth_.bank          = std::move(c.bank);
		depth_.bank_out      = std::move(c.bank_out);
		depth_.has_bank      = c.has_bank;
		if (v_end == static_cast<uint32_t>(schedule_.size()))
			final_blocks_ = depth_.blocks;
		return 0;
	}

	int run_layer_range_batched(uint32_t layer_start,
				    uint32_t layer_end,
				    const BatchItem *items,
				    uint32_t n_items) override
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
		if (n_items > n_hidden_ || slots_.empty())
			return -EINVAL;
		if (v_start > 0u && (depth_.visit_idx != v_start || depth_.n_tokens != n_items))
			return -EINVAL;
		if (kv_.range_has_pool_visit(v_start, v_end)) {
			rc = kv_.ensure_writable_batch(items, n_items);
			if (rc != 0)
				return rc;
		}

		const size_t d = cfg_.d_model;
		std::vector<float> next_hidden(static_cast<size_t>(n_items) * d, 0.0f);
		DepthState merged{};
		merged.visit_idx = v_end;
		merged.n_tokens  = n_items;

		for (uint32_t i = 0u; i < n_items; i++) {
			Chunk c;
			c.slot = items[i].slot_id;
			c.pos  = items[i].pos;
			c.n    = 1u;
			c.x.assign(hidden_.begin() + static_cast<ptrdiff_t>(i * d),
				   hidden_.begin() + static_cast<ptrdiff_t>((i + 1u) * d));
			if (v_start > 0u)
				extract_depth_row(depth_, i, d, c);

			const scope::ScopePlan *bplan =
				(i < scope_batch_plans_.size()) ? scope_batch_plans_[i] : nullptr;
			scope::ScopeStepCapture *bcap =
				(i < scope_batch_captures_.size()) ? scope_batch_captures_[i] : nullptr;
			if (bplan && bcap)
				scope_prepare_capture(*bplan, *bcap);
			rc = run_visit_range(c, v_start, v_end, bplan, bcap);
			if (rc != 0)
				return rc;
			std::copy(c.x.begin(), c.x.end(), next_hidden.begin() + static_cast<ptrdiff_t>(i * d));
			if (i == 0u) {
				merged.blocks.assign(c.blocks.size(), std::vector<float>(n_items * d, 0.0f));
				merged.has_prelude_x = c.has_prelude_x;
				if (c.has_prelude_x)
					merged.prelude_x.assign(n_items * d, 0.0f);
				merged.has_bank = c.has_bank;
				if (c.has_bank) {
					merged.bank.assign(c.bank.size(), std::vector<float>(n_items * d, 0.0f));
					merged.bank_out.assign(n_items * d, 0.0f);
				}
			}
			scatter_depth_row(c, i, d, merged);
		}
		std::copy(next_hidden.begin(), next_hidden.end(), hidden_.begin());
		n_hidden_ = n_items;
		depth_    = std::move(merged);
		if (v_end == static_cast<uint32_t>(schedule_.size()))
			final_blocks_ = depth_.blocks;
		return 0;
	}

	int final_norm_and_lm_head(uint32_t n_tokens,
				   bool last_token_only,
				   float *logits_out) override
	{
		if (!has_head_ || experts_only_)
			return -ENOTSUP;
		if (!logits_out || check_finished_stack(n_tokens) != 0)
			return -EINVAL;
		const uint32_t d     = cfg_.d_model;
		const uint32_t first = last_token_only ? n_tokens - 1u : 0u;
		const uint32_t n_out = last_token_only ? 1u : n_tokens;

		std::vector<float> h(static_cast<size_t>(n_out) * d);
		depth_head_rows(first, n_out, h.data());

		const uint32_t vocab = cfg_.vocab_size; /* unpadded rows only */
		matmul(w_.lm_head, h.data(), n_out, d, vocab, logits_out);
		const float cap = cfg_.inkling2.final_logit_softcap;
		if (cap > 0.0f) {
			const size_t n = static_cast<size_t>(n_out) * vocab;
			for (size_t i = 0u; i < n; i++)
				logits_out[i] = std::tanh(logits_out[i] / cap) * cap;
		}
		return 0;
	}

	/* Embedding rows: depth head and output norm of every token, before lm_head and the logit softcap. */
	int extract_last_hidden(uint32_t n_tokens, float *out_hidden) override
	{
		if (!has_head_ || experts_only_)
			return -ENOTSUP;
		if (!out_hidden || check_finished_stack(n_tokens) != 0)
			return -EINVAL;
		depth_head_rows(0u, n_tokens, out_hidden);
		return 0;
	}

	void set_scope_context(const scope::ScopePlan *plan,
			       scope::ScopeStepCapture *capture) override
	{
		scope_plan_    = plan;
		scope_capture_ = capture;
		scope_batch_plans_.clear();
		scope_batch_captures_.clear();
	}

	void set_scope_context_batched(const scope::ScopePlan *const *plans,
				       scope::ScopeStepCapture *const *captures,
				       uint32_t n_items) override
	{
		scope_plan_    = nullptr;
		scope_capture_ = nullptr;
		scope_batch_plans_.clear();
		scope_batch_captures_.clear();
		if (plans && n_items > 0u) {
			scope_batch_plans_.assign(plans, plans + n_items);
			if (captures)
				scope_batch_captures_.assign(captures, captures + n_items);
			else
				scope_batch_captures_.assign(n_items, nullptr);
		}
	}

	int collapse_hc_hidden(const float *res_rows,
			       uint32_t n_rows,
			       float *d_model_out) override
	{
		if (!has_head_ || experts_only_)
			return -ENOTSUP;
		if (!res_rows || !d_model_out || n_rows == 0u)
			return -EINVAL;
		std::memcpy(d_model_out, res_rows,
			    static_cast<size_t>(n_rows) * cfg_.d_model * sizeof(float));
		return 0;
	}

	int project_hidden_to_logits(const float *d_model_rows,
				     uint32_t n_rows,
				     float *logits_out) override
	{
		if (!has_head_ || experts_only_)
			return -ENOTSUP;
		if (!d_model_rows || !logits_out || n_rows == 0u)
			return -EINVAL;
		const uint32_t d     = cfg_.d_model;
		const uint32_t vocab = cfg_.vocab_size;
		std::vector<float> normed(static_cast<size_t>(n_rows) * d);
		for (uint32_t t = 0u; t < n_rows; t++) {
			const size_t off = static_cast<size_t>(t) * d;
			rmsnorm_row(d_model_rows + off, w_.output_norm.data(),
				    normed.data() + off, d, cfg_.rms_eps);
		}
		matmul(w_.lm_head, normed.data(), n_rows, d, vocab, logits_out);
		const float cap = cfg_.inkling2.final_logit_softcap;
		if (cap > 0.0f) {
			const size_t n = static_cast<size_t>(n_rows) * vocab;
			for (size_t i = 0u; i < n; i++)
				logits_out[i] = std::tanh(logits_out[i] / cap) * cap;
		}
		return 0;
	}

	/*
	 * Zero-copy Inkling2BoundaryState transport for visit-aware layer-split:
	 * serializes Inkling2BoundaryHeader + x + blk[0..nb) + optional prelude_x
	 * + optional (bank[0..n_bank) + bank_out).
	 */
	int write_hidden_to_shared(macrdna_metal_buf_t *shared,
				   size_t byte_offset,
				   uint32_t n_tokens,
				   bool wire_f32) override
	{
		if (!shared || n_tokens == 0u || experts_only_ || schedule_.empty())
			return -EINVAL;
		if ((byte_offset & 3u) != 0u)
			return -EINVAL;
		if (n_tokens > n_hidden_ || depth_.n_tokens != n_tokens)
			return -EINVAL;

		const size_t nd = static_cast<size_t>(n_tokens) * cfg_.d_model;
		if (hidden_.size() < nd)
			return -EINVAL;
		for (const auto &b : depth_.blocks) {
			if (b.size() < nd)
				return -EINVAL;
		}
		if (depth_.has_prelude_x && depth_.prelude_x.size() < nd)
			return -EINVAL;
		if (depth_.has_bank) {
			if (depth_.bank_out.size() < nd)
				return -EINVAL;
			for (const auto &b : depth_.bank) {
				if (b.size() < nd)
					return -EINVAL;
			}
		}

		struct macrdna_metal_buf_info info{};
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;

		Inkling2BoundaryHeader hdr{};
		hdr.magic         = kInkling2BoundaryMagic;
		hdr.version       = kInkling2BoundaryVersion;
		hdr.n_tokens      = n_tokens;
		hdr.d_model       = cfg_.d_model;
		hdr.nb            = static_cast<uint32_t>(depth_.blocks.size());
		hdr.n_bank        = depth_.has_bank ? static_cast<uint32_t>(depth_.bank.size()) : 0u;
		hdr.has_prelude_x = depth_.has_prelude_x ? 1u : 0u;
		hdr.has_bank      = depth_.has_bank ? 1u : 0u;
		hdr.wire_f32      = wire_f32 ? 1u : 0u;
		hdr.visit_idx     = depth_.visit_idx;

		const size_t total_bytes = inkling2_boundary_state_bytes(
			hdr.n_tokens, hdr.d_model, hdr.nb, hdr.n_bank,
			depth_.has_prelude_x, depth_.has_bank, wire_f32);
		if (total_bytes == 0u || byte_offset > info.size || total_bytes > info.size - byte_offset)
			return -EINVAL;

		const size_t elem_bytes   = wire_f32 ? sizeof(float) : sizeof(uint16_t);
		const size_t tensor_bytes = nd * elem_bytes;
		uint8_t *p = static_cast<uint8_t *>(info.cpu_ptr) + byte_offset;

		std::memcpy(p, &hdr, sizeof(hdr));
		p += sizeof(hdr);

		write_floats_wire(p, hidden_.data(), nd, wire_f32);
		p += tensor_bytes;
		for (uint32_t b = 0u; b < hdr.nb; b++) {
			write_floats_wire(p, depth_.blocks[b].data(), nd, wire_f32);
			p += tensor_bytes;
		}
		if (depth_.has_prelude_x) {
			write_floats_wire(p, depth_.prelude_x.data(), nd, wire_f32);
			p += tensor_bytes;
		}
		if (depth_.has_bank) {
			for (uint32_t b = 0u; b < hdr.n_bank; b++) {
				write_floats_wire(p, depth_.bank[b].data(), nd, wire_f32);
				p += tensor_bytes;
			}
			write_floats_wire(p, depth_.bank_out.data(), nd, wire_f32);
			p += tensor_bytes;
		}
		return 0;
	}

	int read_hidden_from_shared(macrdna_metal_buf_t *shared,
				    size_t byte_offset,
				    uint32_t n_tokens,
				    bool wire_f32) override
	{
		if (!shared || n_tokens == 0u || experts_only_ || schedule_.empty())
			return -EINVAL;
		if ((byte_offset & 3u) != 0u)
			return -EINVAL;

		struct macrdna_metal_buf_info info{};
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;
		if (byte_offset > info.size || sizeof(Inkling2BoundaryHeader) > info.size - byte_offset)
			return -EINVAL;

		const uint8_t *p = static_cast<const uint8_t *>(info.cpu_ptr) + byte_offset;
		Inkling2BoundaryHeader hdr{};
		std::memcpy(&hdr, p, sizeof(hdr));
		p += sizeof(hdr);

		if (hdr.magic != kInkling2BoundaryMagic ||
		    hdr.version != kInkling2BoundaryVersion ||
		    hdr.n_tokens != n_tokens ||
		    hdr.d_model != cfg_.d_model ||
		    hdr.wire_f32 != (wire_f32 ? 1u : 0u) ||
		    hdr.has_prelude_x > 1u ||
		    hdr.has_bank > 1u ||
		    hdr.visit_idx > static_cast<uint32_t>(schedule_.size()))
			return -EINVAL;

		const bool has_prelude_x = (hdr.has_prelude_x != 0u);
		const bool has_bank      = (hdr.has_bank != 0u);

		uint32_t exp_nb = 0u, exp_n_bank = 0u;
		bool exp_has_prelude_x = false, exp_has_bank = false;
		if (inkling2_expected_boundary_shape(cfg_, hdr.visit_idx, exp_nb, exp_n_bank,
						     exp_has_prelude_x, exp_has_bank) != 0)
			return -EINVAL;
		if (hdr.nb != exp_nb || hdr.n_bank != exp_n_bank ||
		    has_prelude_x != exp_has_prelude_x || has_bank != exp_has_bank)
			return -EINVAL;
		const size_t total_bytes = inkling2_boundary_state_bytes(
			hdr.n_tokens, hdr.d_model, hdr.nb, hdr.n_bank,
			has_prelude_x, has_bank, wire_f32);
		if (total_bytes == 0u || total_bytes > info.size - byte_offset)
			return -EINVAL;

		const size_t nd           = static_cast<size_t>(n_tokens) * cfg_.d_model;
		const size_t elem_bytes   = wire_f32 ? sizeof(float) : sizeof(uint16_t);
		const size_t tensor_bytes = nd * elem_bytes;

		hidden_.resize(nd);
		read_floats_wire(p, hidden_.data(), nd, wire_f32);
		p += tensor_bytes;
		n_hidden_ = n_tokens;

		depth_.clear();
		depth_.visit_idx     = hdr.visit_idx;
		depth_.n_tokens      = n_tokens;
		depth_.blocks.assign(hdr.nb, std::vector<float>(nd));
		for (uint32_t b = 0u; b < hdr.nb; b++) {
			read_floats_wire(p, depth_.blocks[b].data(), nd, wire_f32);
			p += tensor_bytes;
		}
		depth_.has_prelude_x = has_prelude_x;
		if (has_prelude_x) {
			depth_.prelude_x.resize(nd);
			read_floats_wire(p, depth_.prelude_x.data(), nd, wire_f32);
			p += tensor_bytes;
		}
		depth_.has_bank = has_bank;
		if (has_bank) {
			depth_.bank.assign(hdr.n_bank, std::vector<float>(nd));
			for (uint32_t b = 0u; b < hdr.n_bank; b++) {
				read_floats_wire(p, depth_.bank[b].data(), nd, wire_f32);
				p += tensor_bytes;
			}
			depth_.bank_out.resize(nd);
			read_floats_wire(p, depth_.bank_out.data(), nd, wire_f32);
			p += tensor_bytes;
		}
		if (depth_.visit_idx == static_cast<uint32_t>(schedule_.size()))
			final_blocks_ = depth_.blocks;
		else
			final_blocks_.clear();
		clear_split_state();
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Dual-GPU MoE expert-split primitives (visit-indexed)               */
	/* ------------------------------------------------------------------ */

	int run_layer_split_moe_begin_slot(uint32_t visit,
					   uint32_t slot_id,
					   uint32_t pos,
					   uint32_t n_tokens,
					   uint32_t remote_exp_start,
					   uint32_t remote_exp_end,
					   macrdna_metal_buf_t *shared,
					   size_t in_offset,
					   size_t route_offset,
					   bool wire_f32,
					   uint32_t *out_remote_active) override
	{
		if (out_remote_active)
			*out_remote_active = 0u;
		clear_split_state();
		if (experts_only_ || schedule_.empty() || !shared || !out_remote_active ||
		    n_tokens == 0u || n_tokens > n_hidden_ || slot_id >= slots_.size())
			return -EINVAL;
		if (visit >= static_cast<uint32_t>(schedule_.size()))
			return -EINVAL;
		const uint32_t phys = schedule_[visit].layer;
		if (phys < layer_start_ || phys >= layer_end_)
			return -EINVAL;
		if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;
		if (depth_.visit_idx != visit || depth_.n_tokens != n_tokens)
			return -EINVAL;
		if (kv_.range_has_pool_visit(visit, visit + 1u)) {
			const int grc = kv_.ensure_writable(slot_id, pos, n_tokens);
			if (grc != 0)
				return grc;
		}

		struct macrdna_metal_buf_info info{};
		int vrc = validate_split_moe_shared(shared, n_tokens, in_offset, route_offset, wire_f32, info);
		if (vrc != 0)
			return vrc;

		const size_t nd = static_cast<size_t>(n_tokens) * cfg_.d_model;
		Chunk c;
		c.slot          = slot_id;
		c.pos           = pos;
		c.n             = n_tokens;
		c.x.assign(hidden_.begin(), hidden_.begin() + static_cast<ptrdiff_t>(nd));
		/* Copy rather than move so depth_ stays intact if prepare_visit_boundary fails. */
		c.blocks        = depth_.blocks;
		c.prelude_x     = depth_.prelude_x;
		c.has_prelude_x = depth_.has_prelude_x;
		c.bank          = depth_.bank;
		c.bank_out      = depth_.bank_out;
		c.has_bank      = depth_.has_bank;

		std::vector<std::vector<float>> msgs;
		bool has_msgs = false;
		int rc = prepare_visit_boundary(c, visit, msgs, has_msgs);
		if (rc != 0)
			return rc;

		if (scope_plan_ && scope_capture_) {
			scope_prepare_capture(*scope_plan_, *scope_capture_);
			if ((scope_plan_->flags & scope::kScopeCaptureWrites) != 0u)
				split_pre_hidden_ = c.x;
		}
		std::vector<float> ffn_in;
		run_visit_pre_moe(c, visit, has_msgs ? &msgs : nullptr, ffn_in, scope_plan_, scope_capture_);
		std::copy(c.x.begin(), c.x.end(), hidden_.begin());
		n_hidden_            = n_tokens;
		depth_.blocks        = std::move(c.blocks);
		depth_.prelude_x     = std::move(c.prelude_x);
		depth_.has_prelude_x = c.has_prelude_x;
		depth_.bank          = std::move(c.bank);
		depth_.bank_out      = std::move(c.bank_out);
		depth_.has_bank      = c.has_bank;

		split_batched_ = false;
		split_slot_id_ = slot_id;
		split_pos_ = pos;
		split_batch_items_.clear();
		return finish_split_moe_route(visit, phys, std::move(ffn_in), n_tokens,
					      remote_exp_start, remote_exp_end, info,
					      in_offset, route_offset, wire_f32, out_remote_active);
	}

	int run_layer_split_moe_begin_batched(uint32_t visit,
					      const BatchItem *items,
					      uint32_t n_items,
					      uint32_t remote_exp_start,
					      uint32_t remote_exp_end,
					      macrdna_metal_buf_t *shared,
					      size_t in_offset,
					      size_t route_offset,
					      bool wire_f32,
					      uint32_t *out_remote_active) override
	{
		if (out_remote_active)
			*out_remote_active = 0u;
		if (n_items == 0u)
			return 0;
		clear_split_state();
		if (experts_only_ || schedule_.empty() || !shared || !out_remote_active || slots_.empty())
			return -EINVAL;
		if (visit >= static_cast<uint32_t>(schedule_.size()))
			return -EINVAL;
		const uint32_t phys = schedule_[visit].layer;
		if (phys < layer_start_ || phys >= layer_end_)
			return -EINVAL;
		int vrc = validate_batch_items(items, n_items, max_slots(), max_seq_len_, true);
		if (vrc != 0)
			return vrc;
		if (n_items > n_hidden_ || depth_.visit_idx != visit || depth_.n_tokens != n_items)
			return -EINVAL;
		if (kv_.range_has_pool_visit(visit, visit + 1u)) {
			const int grc = kv_.ensure_writable_batch(items, n_items);
			if (grc != 0)
				return grc;
		}

		struct macrdna_metal_buf_info info{};
		vrc = validate_split_moe_shared(shared, n_items, in_offset, route_offset, wire_f32, info);
		if (vrc != 0)
			return vrc;

		const size_t d = cfg_.d_model;
		std::vector<float> next_hidden(static_cast<size_t>(n_items) * d, 0.0f);
		std::vector<float> ffn_in_all(static_cast<size_t>(n_items) * d, 0.0f);
		DepthState merged{};
		merged.visit_idx = visit;
		merged.n_tokens  = n_items;

		for (uint32_t i = 0u; i < n_items; i++) {
			Chunk c;
			c.slot = items[i].slot_id;
			c.pos  = items[i].pos;
			c.n    = 1u;
			c.x.assign(hidden_.begin() + static_cast<ptrdiff_t>(i * d),
				   hidden_.begin() + static_cast<ptrdiff_t>((i + 1u) * d));
			extract_depth_row(depth_, i, d, c);

			std::vector<std::vector<float>> msgs;
			bool has_msgs = false;
			int rc = prepare_visit_boundary(c, visit, msgs, has_msgs);
			if (rc != 0)
				return rc;

			const scope::ScopePlan *bplan =
				(i < scope_batch_plans_.size()) ? scope_batch_plans_[i] : nullptr;
			scope::ScopeStepCapture *bcap =
				(i < scope_batch_captures_.size()) ? scope_batch_captures_[i] : nullptr;
			if (bplan && bcap) {
				scope_prepare_capture(*bplan, *bcap);
				if ((bplan->flags & scope::kScopeCaptureWrites) != 0u) {
					if (split_pre_hidden_.size() < static_cast<size_t>(n_items) * d)
						split_pre_hidden_.assign(static_cast<size_t>(n_items) * d, 0.0f);
					std::copy(c.x.begin(), c.x.end(),
						  split_pre_hidden_.begin() + static_cast<ptrdiff_t>(i * d));
				}
			}
			std::vector<float> row_ffn;
			run_visit_pre_moe(c, visit, has_msgs ? &msgs : nullptr, row_ffn, bplan, bcap);
			std::copy(c.x.begin(), c.x.end(), next_hidden.begin() + static_cast<ptrdiff_t>(i * d));
			std::copy(row_ffn.begin(), row_ffn.end(),
				  ffn_in_all.begin() + static_cast<ptrdiff_t>(i * d));

			if (i == 0u) {
				merged.blocks.assign(c.blocks.size(), std::vector<float>(n_items * d, 0.0f));
				merged.has_prelude_x = c.has_prelude_x;
				if (c.has_prelude_x)
					merged.prelude_x.assign(n_items * d, 0.0f);
				merged.has_bank = c.has_bank;
				if (c.has_bank) {
					merged.bank.assign(c.bank.size(), std::vector<float>(n_items * d, 0.0f));
					merged.bank_out.assign(n_items * d, 0.0f);
				}
			}
			scatter_depth_row(c, i, d, merged);
		}
		std::copy(next_hidden.begin(), next_hidden.end(), hidden_.begin());
		n_hidden_ = n_items;
		depth_    = std::move(merged);

		split_batched_ = true;
		split_slot_id_ = 0u;
		split_batch_items_.assign(items, items + n_items);
		return finish_split_moe_route(visit, phys, std::move(ffn_in_all), n_items,
					      remote_exp_start, remote_exp_end, info,
					      in_offset, route_offset, wire_f32, out_remote_active);
	}

	int run_layer_split_moe_local(uint32_t visit, uint32_t n_tokens) override
	{
		if (experts_only_ || visit != split_visit_ || n_tokens != split_n_tokens_)
			return -EINVAL;
		if (visit >= static_cast<uint32_t>(schedule_.size()))
			return -EINVAL;
		const uint32_t phys = schedule_[visit].layer;
		if (phys < layer_start_ || phys >= layer_end_)
			return -EINVAL;

		const Inkling2LayerWeights &lw = w_.layers[phys];
		const size_t nd = static_cast<size_t>(n_tokens) * cfg_.d_model;
		split_local_out_.assign(nd, 0.0f);
		run_moe_routed_subset(lw, split_ffn_in_, n_tokens,
				      split_exp_ids_, split_exp_weights_,
				      exp_start_, exp_end_, split_local_out_);
		return 0;
	}

	int run_layer_split_moe_finish(uint32_t visit,
				       uint32_t n_tokens,
				       macrdna_metal_buf_t *shared,
				       size_t out_offset,
				       bool has_remote,
				       bool wire_f32) override
	{
		if (experts_only_ || visit != split_visit_ || n_tokens != split_n_tokens_)
			return -EINVAL;
		if (visit >= static_cast<uint32_t>(schedule_.size()))
			return -EINVAL;
		const uint32_t phys = schedule_[visit].layer;
		if (phys < layer_start_ || phys >= layer_end_)
			return -EINVAL;

		const uint32_t d = cfg_.d_model;
		const size_t nd = static_cast<size_t>(n_tokens) * d;
		if (split_local_out_.size() != nd || hidden_.size() < nd)
			return -EINVAL;

		if (has_remote) {
			if (!shared)
				return -EINVAL;
			struct macrdna_metal_buf_info info{};
			int rc = macrdna_metal_buf_get_info(shared, &info);
			if (rc != 0 || !info.cpu_ptr)
				return rc != 0 ? rc : -EIO;
			const size_t out_bytes = nd * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
			if (out_offset > info.size || out_bytes > info.size - out_offset)
				return -EINVAL;
			if (wire_f32 && (out_offset & 3u) != 0u)
				return -EINVAL;
			if (!wire_f32 && (out_offset & 1u) != 0u)
				return -EINVAL;

			std::vector<float> remote_out(nd);
			read_floats_wire(static_cast<const uint8_t *>(info.cpu_ptr) + out_offset,
					 remote_out.data(), nd, wire_f32);
			for (size_t i = 0u; i < nd; i++)
				split_local_out_[i] += remote_out[i];
		}

		const Inkling2LayerWeights &lw = w_.layers[phys];
		const uint32_t kvd = cfg_.n_kv_heads * cfg_.head_dim;
		const uint32_t P   = cfg_.inkling2.shortconv_kernel - 1u;
		const size_t ffn_hist_off = (2u * static_cast<size_t>(kvd) + d) * P;

		if (!split_batched_) {
			float *hist = slots_[split_slot_id_][visit].conv.data() + ffn_hist_off;
			convolve(split_local_out_, d, lw.ffn_post_conv, nullptr, 0u, hist, n_tokens);
			for (size_t i = 0u; i < nd; i++)
				hidden_[i] += split_local_out_[i];
		} else {
			std::vector<float> row(d);
			for (uint32_t i = 0u; i < n_tokens; i++) {
				const size_t off = static_cast<size_t>(i) * d;
				std::copy_n(split_local_out_.data() + off, d, row.data());
				float *hist = slots_[split_batch_items_[i].slot_id][visit].conv.data() +
					      ffn_hist_off;
				convolve(row, d, lw.ffn_post_conv, nullptr, 0u, hist, 1u);
				for (uint32_t j = 0u; j < d; j++)
					hidden_[off + j] += row[j];
			}
		}
		if (!split_batched_) {
			if (scope_plan_ && !scope_plan_->steer_ops.empty()) {
				for (uint32_t t = 0u; t < n_tokens; t++) {
					scope::apply_steer_ops_cpu(
						scope_plan_->steer_ops, visit,
						static_cast<int64_t>(split_pos_) + static_cast<int64_t>(t),
						d, 1u, hidden_.data() + static_cast<size_t>(t) * d);
				}
			}
		} else {
			const size_t lim = std::min<size_t>(
				n_tokens, std::min(scope_batch_plans_.size(), split_batch_items_.size()));
			for (size_t i = 0u; i < lim; i++) {
				const scope::ScopePlan *bp = scope_batch_plans_[i];
				if (!bp || bp->steer_ops.empty())
					continue;
				scope::apply_steer_ops_cpu(bp->steer_ops, visit,
							   static_cast<int64_t>(split_batch_items_[i].pos),
							   d, 1u, hidden_.data() + i * d);
			}
		}
		if (!split_batched_) {
			if (scope_plan_ && scope_capture_ && n_tokens > 0u) {
				const size_t t_off = static_cast<size_t>(n_tokens - 1u) * d;
				const float *h_before =
					(split_pre_hidden_.size() >= t_off + d) ? (split_pre_hidden_.data() + t_off) : nullptr;
				scope_record_writes_and_lens(visit, h_before, hidden_.data() + t_off,
							     *scope_plan_, *scope_capture_);
			}
		} else {
			const size_t lim = std::min<size_t>(
				n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
			for (size_t i = 0u; i < lim; i++) {
				if (!scope_batch_plans_[i] || !scope_batch_captures_[i])
					continue;
				const size_t t_off = i * d;
				const float *h_before =
					(split_pre_hidden_.size() >= t_off + d) ? (split_pre_hidden_.data() + t_off) : nullptr;
				scope_record_writes_and_lens(visit, h_before, hidden_.data() + t_off,
							     *scope_batch_plans_[i], *scope_batch_captures_[i]);
			}
		}

		const uint32_t next_v = visit + 1u;
		depth_.visit_idx = next_v;
		prune_dead_loop_state(depth_, next_v);
		if (next_v == static_cast<uint32_t>(schedule_.size()))
			final_blocks_ = depth_.blocks;
		clear_split_state();
		split_pre_hidden_.clear();
		return 0;
	}

	int run_moe_experts_from_shared(uint32_t visit,
					uint32_t n_tokens,
					macrdna_metal_buf_t *shared,
					size_t in_offset,
					size_t route_offset,
					size_t out_offset,
					bool wire_f32) override
	{
		if (!shared || n_tokens == 0u || schedule_.empty() ||
		    visit >= static_cast<uint32_t>(schedule_.size()))
			return -EINVAL;
		const uint32_t phys = schedule_[visit].layer;
		if (phys < layer_start_ || phys >= layer_end_)
			return -EINVAL;

		struct macrdna_metal_buf_info info{};
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;

		const uint32_t d     = cfg_.d_model;
		const uint32_t top_k = cfg_.n_experts_used;
		const size_t nd      = static_cast<size_t>(n_tokens) * d;
		const size_t io_bytes = nd * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		const size_t route_entries = static_cast<size_t>(n_tokens) * top_k;
		const size_t route_bytes = sizeof(MoeRouteHeader) +
					   route_entries * (sizeof(int32_t) + sizeof(float));

		if (in_offset > info.size || io_bytes > info.size - in_offset ||
		    out_offset > info.size || io_bytes > info.size - out_offset ||
		    route_offset > info.size || route_bytes > info.size - route_offset)
			return -EINVAL;
		if ((route_offset & 3u) != 0u)
			return -EINVAL;
		if (wire_f32 && ((in_offset & 3u) != 0u || (out_offset & 3u) != 0u))
			return -EINVAL;
		if (!wire_f32 && ((in_offset & 1u) != 0u || (out_offset & 1u) != 0u))
			return -EINVAL;

		auto *base = static_cast<uint8_t *>(info.cpu_ptr);
		MoeRouteHeader hdr{};
		std::memcpy(&hdr, base + route_offset, sizeof(hdr));
		if (hdr.n_tokens != n_tokens || hdr.top_k != top_k)
			return -EINVAL;

		std::vector<int32_t> exp_ids(route_entries);
		std::vector<float> exp_weights(route_entries);
		const uint8_t *rp = base + route_offset + sizeof(hdr);
		std::memcpy(exp_ids.data(), rp, route_entries * sizeof(int32_t));
		rp += route_entries * sizeof(int32_t);
		std::memcpy(exp_weights.data(), rp, route_entries * sizeof(float));

		std::vector<float> x_in(nd);
		read_floats_wire(base + in_offset, x_in.data(), nd, wire_f32);

		std::vector<float> partial_out(nd, 0.0f);
		run_moe_routed_subset(w_.layers[phys], x_in, n_tokens,
				      exp_ids, exp_weights,
				      exp_start_, exp_end_, partial_out);

		write_floats_wire(base + out_offset, partial_out.data(), nd, wire_f32);
		return 0;
	}

	/* Prefill-decode layer-state export/import remains unsupported for inkling2_loop. */
	size_t layer_state_bytes(uint32_t, uint32_t) const override { return 0u; }
	int export_layer_state_slot(uint32_t, uint32_t, uint32_t, uint32_t, macrdna_metal_buf_t *,
	                            size_t) override
	{
		return -ENOTSUP;
	}
	int import_layer_state_slot(uint32_t, uint32_t, uint32_t, uint32_t, macrdna_metal_buf_t *,
	                            size_t) override
	{
		return -ENOTSUP;
	}

	int sync() override { return 0; }

private:
	/* One token chunk of one slot flowing through a visit range. */
	struct Chunk {
		uint32_t                        slot = 0u;
		uint32_t                        pos  = 0u;
		uint32_t                        n    = 0u;
		std::vector<float>              x;             /* [n][d] residual stream */
		std::vector<std::vector<float>> blocks;        /* normalized block states, each [n][d] */
		std::vector<float>              prelude_x;     /* [n][d] if has_prelude_x */
		bool                            has_prelude_x = false;
		std::vector<std::vector<float>> bank;          /* [n_bank][n][d] if has_bank */
		std::vector<float>              bank_out;      /* [n][d] if has_bank */
		bool                            has_bank      = false;
	};

	bool owns_full_stack() const
	{
		return !experts_only_ && layer_start_ == 0u && layer_end_ == cfg_.n_layers;
	}

	void clear_split_state()
	{
		split_visit_    = 0xFFFFFFFFu;
		split_n_tokens_ = 0u;
		split_batched_  = false;
		split_slot_id_  = 0u;
		split_batch_items_.clear();
		split_ffn_in_.clear();
		split_exp_ids_.clear();
		split_exp_weights_.clear();
		split_local_out_.clear();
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
	int resolve_visit_range(uint32_t arg_start, uint32_t arg_end,
				uint32_t &v_start, uint32_t &v_end) const
	{
		if (experts_only_ || schedule_.empty())
			return -EINVAL;
		if (arg_start == arg_end) {
			v_start = arg_start;
			v_end   = arg_end;
			return 0;
		}
		const uint32_t n_visits = static_cast<uint32_t>(schedule_.size());
		if (owns_full_stack() && arg_start == 0u && arg_end == cfg_.n_layers) {
			v_start = 0u;
			v_end   = n_visits;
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
		v_end   = arg_end;
		return 0;
	}

	static void extract_depth_row(const DepthState &src, uint32_t row_idx, size_t d, Chunk &dst)
	{
		const ptrdiff_t off0 = static_cast<ptrdiff_t>(static_cast<size_t>(row_idx) * d);
		const ptrdiff_t off1 = off0 + static_cast<ptrdiff_t>(d);
		dst.blocks.resize(src.blocks.size());
		for (size_t b = 0u; b < src.blocks.size(); b++)
			dst.blocks[b].assign(src.blocks[b].begin() + off0, src.blocks[b].begin() + off1);
		dst.has_prelude_x = src.has_prelude_x;
		if (src.has_prelude_x)
			dst.prelude_x.assign(src.prelude_x.begin() + off0, src.prelude_x.begin() + off1);
		else
			dst.prelude_x.clear();
		dst.has_bank = src.has_bank;
		if (src.has_bank) {
			dst.bank.resize(src.bank.size());
			for (size_t b = 0u; b < src.bank.size(); b++)
				dst.bank[b].assign(src.bank[b].begin() + off0, src.bank[b].begin() + off1);
			dst.bank_out.assign(src.bank_out.begin() + off0, src.bank_out.begin() + off1);
		} else {
			dst.bank.clear();
			dst.bank_out.clear();
		}
	}

	static void scatter_depth_row(const Chunk &src, uint32_t row_idx, size_t d, DepthState &dst)
	{
		const ptrdiff_t off = static_cast<ptrdiff_t>(static_cast<size_t>(row_idx) * d);
		for (size_t b = 0u; b < src.blocks.size(); b++)
			std::copy(src.blocks[b].begin(), src.blocks[b].end(), dst.blocks[b].begin() + off);
		if (src.has_prelude_x)
			std::copy(src.prelude_x.begin(), src.prelude_x.end(), dst.prelude_x.begin() + off);
		if (src.has_bank) {
			for (size_t b = 0u; b < src.bank.size(); b++)
				std::copy(src.bank[b].begin(), src.bank[b].end(), dst.bank[b].begin() + off);
			std::copy(src.bank_out.begin(), src.bank_out.end(), dst.bank_out.begin() + off);
		}
	}

	template <typename StateT>
	void prune_dead_loop_state(StateT &s, uint32_t next_v) const
	{
		const Inkling2Params &ik  = cfg_.inkling2;
		const uint32_t n_prelude  = ik.loop_start;
		const uint32_t core_len   = ik.loop_end - ik.loop_start;
		const uint32_t core_end_v = n_prelude + ik.loop_passes * core_len;
		if (next_v >= core_end_v) {
			s.prelude_x.clear();
			s.has_prelude_x = false;
			s.bank.clear();
			s.bank_out.clear();
			s.has_bank = false;
		} else if (next_v > n_prelude && core_len > 0u &&
			   schedule_[next_v].core && schedule_[next_v].layer == ik.loop_start) {
			s.bank.clear();
			s.bank_out.clear();
			s.has_bank = false;
		}
	}

	int prepare_visit_boundary(Chunk &c, uint32_t v,
				   std::vector<std::vector<float>> &msgs_out,
				   bool &has_msgs) const
	{
		has_msgs = false;
		const Inkling2Params &ik    = cfg_.inkling2;
		const uint32_t n_prelude    = ik.loop_start;
		const uint32_t core_len     = ik.loop_end - ik.loop_start;
		const uint32_t core_end_v   = n_prelude + ik.loop_passes * core_len;
		const size_t n_prelude_blks = inkling2_prelude_blocks(cfg_);

		if (v == n_prelude && core_len > 0u) {
			if (ik.loop_passes > 1u) {
				c.prelude_x     = c.x;
				c.has_prelude_x = true;
			} else {
				c.prelude_x.clear();
				c.has_prelude_x = false;
			}
			c.bank.clear();
			c.bank_out.clear();
			c.has_bank = false;
		} else if (schedule_[v].core && schedule_[v].pass > 0u &&
			   schedule_[v].layer == ik.loop_start) {
			if (!c.has_prelude_x || c.prelude_x.size() != c.x.size() ||
			    c.blocks.size() < n_prelude_blks)
				return -EINVAL;
			c.bank.clear();
			if (c.blocks.size() > n_prelude_blks + 1u) {
				c.bank.assign(c.blocks.begin() +
						      static_cast<ptrdiff_t>(n_prelude_blks + 1u),
					      c.blocks.end());
			}
			c.bank_out = c.x;
			c.has_bank = true;
			c.x        = c.prelude_x;
			c.blocks.resize(n_prelude_blks);
			if (schedule_[v].pass + 1u >= ik.loop_passes) {
				c.prelude_x.clear();
				c.has_prelude_x = false;
			}
		} else if (v == core_end_v) {
			c.prelude_x.clear();
			c.has_prelude_x = false;
			c.bank.clear();
			c.bank_out.clear();
			c.has_bank = false;
		}

		if (schedule_[v].core && schedule_[v].pass > 0u) {
			if (!c.has_bank || c.bank_out.size() != c.x.size())
				return -EINVAL;
			const Inkling2LayerWeights &lw = w_.layers[schedule_[v].layer];
			msgs_out = mix(c.bank, c.bank_out, lw.msg_query.data(), kInkling2CtrlCount, c.n);
			has_msgs = true;
		}
		return 0;
	}

	int validate_split_moe_shared(macrdna_metal_buf_t *shared,
				      uint32_t n_tokens,
				      size_t in_offset,
				      size_t route_offset,
				      bool wire_f32,
				      struct macrdna_metal_buf_info &info) const
	{
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;
		const size_t in_elems = static_cast<size_t>(n_tokens) * cfg_.d_model;
		const size_t in_bytes = in_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		const size_t route_entries = static_cast<size_t>(n_tokens) * cfg_.n_experts_used;
		const size_t route_bytes = sizeof(MoeRouteHeader) +
					   route_entries * (sizeof(int32_t) + sizeof(float));
		if (in_offset > info.size || in_bytes > info.size - in_offset ||
		    route_offset > info.size || route_bytes > info.size - route_offset)
			return -EINVAL;
		if ((route_offset & 3u) != 0u)
			return -EINVAL;
		if (wire_f32 && (in_offset & 3u) != 0u)
			return -EINVAL;
		if (!wire_f32 && (in_offset & 1u) != 0u)
			return -EINVAL;
		return 0;
	}

	int finish_split_moe_route(uint32_t visit,
				   uint32_t phys_layer,
				   std::vector<float> ffn_in,
				   uint32_t n_tokens,
				   uint32_t remote_exp_start,
				   uint32_t remote_exp_end,
				   const struct macrdna_metal_buf_info &info,
				   size_t in_offset,
				   size_t route_offset,
				   bool wire_f32,
				   uint32_t *out_remote_active)
	{
		const Inkling2LayerWeights &lw = w_.layers[phys_layer];
		const uint32_t top_k = cfg_.n_experts_used;
		split_ffn_in_ = std::move(ffn_in);
		run_moe_router(lw, split_ffn_in_, n_tokens, split_exp_ids_, split_exp_weights_);
		if (!split_batched_) {
			if (scope_plan_ && scope_capture_ && n_tokens > 0u)
				scope_record_routing(visit, split_exp_ids_, split_exp_weights_, n_tokens - 1u,
						     *scope_plan_, *scope_capture_);
		} else {
			const size_t lim = std::min<size_t>(
				n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
			for (size_t i = 0u; i < lim; i++) {
				if (scope_batch_plans_[i] && scope_batch_captures_[i])
					scope_record_routing(visit, split_exp_ids_, split_exp_weights_,
							     static_cast<uint32_t>(i),
							     *scope_batch_plans_[i], *scope_batch_captures_[i]);
			}
		}
		uint32_t remote_active = 0u;
		for (int32_t eid : split_exp_ids_) {
			if (eid >= 0 &&
			    static_cast<uint32_t>(eid) >= remote_exp_start &&
			    static_cast<uint32_t>(eid) < remote_exp_end)
				remote_active++;
		}

		if (remote_active > 0u) {
			const size_t in_elems = static_cast<size_t>(n_tokens) * cfg_.d_model;
			const size_t route_entries = static_cast<size_t>(n_tokens) * top_k;
			auto *base = static_cast<uint8_t *>(info.cpu_ptr);
			write_floats_wire(base + in_offset, split_ffn_in_.data(), in_elems, wire_f32);

			MoeRouteHeader hdr{};
			hdr.n_tokens        = n_tokens;
			hdr.top_k           = top_k;
			hdr.n_active_remote = remote_active;
			hdr.reserved        = 0u;

			uint8_t *rp = base + route_offset;
			std::memcpy(rp, &hdr, sizeof(hdr));
			rp += sizeof(hdr);
			std::memcpy(rp, split_exp_ids_.data(), route_entries * sizeof(int32_t));
			rp += route_entries * sizeof(int32_t);
			std::memcpy(rp, split_exp_weights_.data(), route_entries * sizeof(float));
		}

		*out_remote_active = remote_active;
		split_visit_       = visit;
		split_n_tokens_    = n_tokens;
		return 0;
	}

	/* Y[t][r] = W[r] . X[t] for rows [0, out_rows) of a [in, *] matrix. */
	void matmul(const TensorView &w, const float *X, uint32_t n, uint64_t in,
		    uint64_t out_rows, float *Y)
	{
		const WeightBundle b = weight_bundle_from_tensor_view(w);
		pool_->parallel_rows(static_cast<uint32_t>(out_rows), [&](uint32_t r0, uint32_t r1) {
			std::vector<float> row(in);
			for (uint32_t r = r0; r < r1; r++) {
				dequant_weight_row(b, r, in, row.data());
				for (uint32_t t = 0u; t < n; t++)
					Y[static_cast<size_t>(t) * out_rows + r] =
						dot_f32(row.data(), X + static_cast<size_t>(t) * in, in);
			}
		});
	}

	/* A finished stack still holds n_tokens rows of the final residual stream and of every block state. */
	int check_finished_stack(uint32_t n_tokens) const
	{
		if (n_tokens == 0u || n_tokens > n_hidden_ || final_blocks_.empty())
			return -EINVAL;
		const size_t req = static_cast<size_t>(n_tokens) * cfg_.d_model;
		if (hidden_.size() < req)
			return -EINVAL;
		for (const auto &b : final_blocks_) {
			if (b.size() < req)
				return -EINVAL;
		}
		return 0;
	}

	/*
	 * Depth mix of the final residual stream with all block states, then the output RMSNorm, for rows
	 * [first, first + n_out) of the finished stack; dst receives [n_out, d_model].
	 */
	void depth_head_rows(uint32_t first, uint32_t n_out, float *dst) const
	{
		const uint32_t d = cfg_.d_model;
		std::vector<float> normed_cur(d);
		for (uint32_t t = 0u; t < n_out; t++) {
			const size_t row = static_cast<size_t>(first + t) * d;
			rmsnorm_row(hidden_.data() + row, nullptr, normed_cur.data(), d, kMixNormEps);
			std::vector<const float *> states;
			for (const auto &b : final_blocks_)
				states.push_back(b.data() + row);
			states.push_back(normed_cur.data());
			float *out = dst + static_cast<size_t>(t) * d;
			mix_states(states, w_.output_res_query.data(), out);
			rmsnorm_row(out, w_.output_norm.data(), out, d, cfg_.rms_eps);
		}
	}

	/* out = sum_j softmax_j(q . s_j / sqrt(d)) s_j over already-normalized states. */
	void mix_states(const std::vector<const float *> &states,
			const float *q,
			float *out,
			std::vector<float> *weights_out = nullptr) const
	{
		const uint32_t d = cfg_.d_model;
		const float scale = 1.0f / std::sqrt(static_cast<float>(d));
		std::vector<float> sc(states.size());
		float m = -INFINITY;
		for (size_t j = 0u; j < states.size(); j++) {
			sc[j] = dot_f32(q, states[j], d) * scale;
			m = std::max(m, sc[j]);
		}
		float den = 0.0f;
		for (float &s : sc) {
			s = std::exp(s - m);
			den += s;
		}
		if (weights_out)
			weights_out->resize(states.size());
		std::fill(out, out + d, 0.0f);
		for (size_t j = 0u; j < states.size(); j++) {
			const float p = sc[j] / den;
			if (weights_out)
				(*weights_out)[j] = p;
			for (uint32_t i = 0u; i < d; i++)
				out[i] += p * states[j][i];
		}
	}

	/*
	 * Depth mix for every token of a chunk with nq learned queries:
	 * out[qi][t] = mix(blocks[*][t] U {norm(cur[t])}, query[qi]).
	 * If last_tok_weights_out is non-null, writes the mean attention weights
	 * across queries for the last token (t = n - 1) over the `blocks.size() + 1` sources.
	 */
	std::vector<std::vector<float>> mix(const std::vector<std::vector<float>> &blocks,
					    const std::vector<float> &cur,
					    const float *queries,
					    uint32_t nq,
					    uint32_t n,
					    std::vector<float> *last_tok_weights_out = nullptr) const
	{
		const uint32_t d = cfg_.d_model;
		std::vector<std::vector<float>> out(nq, std::vector<float>(static_cast<size_t>(n) * d));
		std::vector<float> nc(d);
		std::vector<const float *> states(blocks.size() + 1u);
		std::vector<float> q_weights;
		if (last_tok_weights_out)
			last_tok_weights_out->assign(states.size(), 0.0f);
		for (uint32_t t = 0u; t < n; t++) {
			const size_t row = static_cast<size_t>(t) * d;
			rmsnorm_row(cur.data() + row, nullptr, nc.data(), d, kMixNormEps);
			for (size_t b = 0u; b < blocks.size(); b++)
				states[b] = blocks[b].data() + row;
			states.back() = nc.data();
			const bool record_w = (last_tok_weights_out != nullptr && t + 1u == n);
			for (uint32_t qi = 0u; qi < nq; qi++) {
				mix_states(states, queries + static_cast<size_t>(qi) * d, out[qi].data() + row,
					   record_w ? &q_weights : nullptr);
				if (record_w) {
					for (size_t j = 0u; j < q_weights.size(); j++)
						(*last_tok_weights_out)[j] += q_weights[j] / static_cast<float>(nq);
				}
			}
		}
		return out;
	}

	/* (1 - forget) * cur + gain * message, gates read [norm(cur); norm(message)]. */
	void control(std::vector<float> &cur, const std::vector<float> &msg,
		     const Inkling2LayerWeights &lw, uint32_t ctrl, uint32_t n)
	{
		const uint32_t d = cfg_.d_model;
		const uint32_t rank = cfg_.inkling2.loop_gate_rank;
		std::vector<float> g(static_cast<size_t>(n) * 2u * d);
		for (uint32_t t = 0u; t < n; t++) {
			const size_t row = static_cast<size_t>(t) * d;
			rmsnorm_row(cur.data() + row, nullptr, g.data() + 2u * row, d, kMixNormEps);
			rmsnorm_row(msg.data() + row, nullptr, g.data() + 2u * row + d, d, kMixNormEps);
		}
		std::vector<float> low(static_cast<size_t>(n) * rank);
		matmul(lw.ctrl_down[ctrl], g.data(), n, 2u * d, rank, low.data());
		std::vector<float> gain(static_cast<size_t>(n) * d);
		std::vector<float> forget(static_cast<size_t>(n) * d);
		matmul(lw.ctrl_gain[ctrl], low.data(), n, rank, d, gain.data());
		matmul(lw.ctrl_forget[ctrl], low.data(), n, rank, d, forget.data());
		for (size_t i = 0u; i < cur.size(); i++) {
			const float f = std::tanh(forget[i]);
			const float a = std::tanh(gain[i]);
			cur[i] = cur[i] - f * cur[i] + a * msg[i];
		}
	}

	/*
	 * Causal depthwise short convolution with residual over a token chunk,
	 * carrying the last kernel-1 inputs of each channel in `hist`
	 * ([channels][kernel - 1], oldest first). Dynamic taps (full-attention K/V)
	 * add per-token, per-head weights `dyn` ([n][heads][kernel], lag-major).
	 */
	void convolve(std::vector<float> &x, uint32_t channels, const std::vector<float> &w,
		      const float *dyn, uint32_t dyn_heads, float *hist, uint32_t n)
	{
		const uint32_t K = cfg_.inkling2.shortconv_kernel;
		const uint32_t P = K - 1u;
		const float norm = 1.0f / std::sqrt(static_cast<float>((dyn ? 2u : 1u) * K + 1u));
		const uint32_t group = dyn ? channels / dyn_heads : 1u;
		std::vector<float> win(P + n);
		for (uint32_t c = 0u; c < channels; c++) {
			float *hc = hist + static_cast<size_t>(c) * P;
			for (uint32_t i = 0u; i < P; i++)
				win[i] = hc[i];
			for (uint32_t t = 0u; t < n; t++)
				win[P + t] = x[static_cast<size_t>(t) * channels + c];
			const float *wc = w.data() + static_cast<size_t>(c) * K;
			for (uint32_t t = 0u; t < n; t++) {
				float acc = 0.0f;
				for (uint32_t k = 0u; k < K; k++)
					acc += wc[k] * win[t + k];
				if (dyn) {
					const float *taps = dyn + (static_cast<size_t>(t) * dyn_heads + c / group) * K;
					for (uint32_t lag = 0u; lag < K; lag++)
						acc += taps[lag] * win[P + t - lag];
				}
				float &out = x[static_cast<size_t>(t) * channels + c];
				out = (win[P + t] + acc) * norm;
			}
			for (uint32_t i = 0u; i < P; i++)
				hc[i] = win[n + i];
		}
	}

	int run_visit_range(Chunk &c,
			    uint32_t v_start,
			    uint32_t v_end,
			    const scope::ScopePlan *plan = nullptr,
			    scope::ScopeStepCapture *cap = nullptr)
	{
		for (uint32_t v = v_start; v < v_end; v++) {
			std::vector<std::vector<float>> msgs;
			bool has_msgs = false;
			int rc = prepare_visit_boundary(c, v, msgs, has_msgs);
			if (rc != 0)
				return rc;
			run_visit(c, v, has_msgs ? &msgs : nullptr, plan, cap);
		}
		prune_dead_loop_state(c, v_end);
		return 0;
	}

	void run_visit_pre_moe(Chunk &c, size_t v, const std::vector<std::vector<float>> *msgs,
			       std::vector<float> &ffn_in_out,
			       const scope::ScopePlan *plan = nullptr,
			       scope::ScopeStepCapture *cap = nullptr)
	{
		const Inkling2Params &ik = cfg_.inkling2;
		const uint32_t layer = schedule_[v].layer;
		const Inkling2LayerWeights &lw = w_.layers[layer];
		VisitState &st = slots_[c.slot][v];
		const uint32_t n = c.n;
		const uint32_t d = cfg_.d_model;
		const uint32_t H = cfg_.n_heads;
		const uint32_t Hkv = cfg_.n_kv_heads;
		const uint32_t hd = cfg_.head_dim;
		const uint32_t qd = H * hd;
		const uint32_t kvd = Hkv * hd;
		const uint32_t R = ik.rel_dim;
		const uint32_t K = ik.shortconv_kernel;
		const uint32_t P = K - 1u;
		const size_t nd = static_cast<size_t>(n) * d;

		const std::vector<float> inp = c.x;

		/* Attention inputs: one depth mix (sliding) or one each for Q, K, V (full). */
		const bool want_reads = (plan != nullptr && cap != nullptr &&
					 (plan->flags & scope::kScopeCaptureWrites) != 0u);
		std::vector<float> read_w;
		std::vector<std::vector<float>> in(3u, c.x);
		if (lw.attn_res_nq > 0u) {
			auto mixed = mix(c.blocks, c.x, lw.attn_res_query.data(), lw.attn_res_nq, n,
					 want_reads ? &read_w : nullptr);
			for (uint32_t j = 0u; j < 3u; j++)
				in[j] = mixed[lw.swa ? 0u : j];
		}
		if (msgs) {
			for (uint32_t j = 0u; j < 3u; j++)
				control(in[j], (*msgs)[j], lw, j, n);
		}
		auto norm_rows = [&](std::vector<float> &x, const std::vector<float> &wn) {
			for (uint32_t t = 0u; t < n; t++)
				rmsnorm_row(x.data() + static_cast<size_t>(t) * d, wn.data(),
					    x.data() + static_cast<size_t>(t) * d, d, cfg_.rms_eps);
		};
		if (lw.swa && msgs) {
			for (uint32_t j = 0u; j < 3u; j++)
				norm_rows(in[j], lw.attn_norm);
		} else if (lw.swa) {
			norm_rows(in[0], lw.attn_norm);
			in[1] = in[0];
			in[2] = in[0];
		} else {
			norm_rows(in[0], lw.q_inp_norm);
			norm_rows(in[1], lw.k_inp_norm);
			norm_rows(in[2], lw.v_inp_norm);
		}

		std::vector<float> q(static_cast<size_t>(n) * qd), k(static_cast<size_t>(n) * kvd),
			val(static_cast<size_t>(n) * kvd), rel(static_cast<size_t>(n) * H * R),
			sink(static_cast<size_t>(n) * H), gate(static_cast<size_t>(n) * qd);
		matmul(lw.wq, in[0].data(), n, d, qd, q.data());
		matmul(lw.wk, in[1].data(), n, d, kvd, k.data());
		matmul(lw.wv, in[2].data(), n, d, kvd, val.data());
		matmul(lw.wrel, in[0].data(), n, d, static_cast<uint64_t>(H) * R, rel.data());
		matmul(lw.wsink, in[0].data(), n, d, H, sink.data());
		matmul(lw.wgate, in[0].data(), n, d, qd, gate.data());

		std::vector<float> dyn_k, dyn_v;
		if (!lw.swa) {
			dyn_k.resize(static_cast<size_t>(n) * K * Hkv);
			dyn_v.resize(static_cast<size_t>(n) * K * Hkv);
			matmul(lw.k_conv_proj, in[1].data(), n, d, static_cast<uint64_t>(K) * Hkv, dyn_k.data());
			matmul(lw.v_conv_proj, in[2].data(), n, d, static_cast<uint64_t>(K) * Hkv, dyn_v.data());
		}
		float *hist = st.conv.data();
		convolve(k, kvd, lw.k_conv, lw.swa ? nullptr : dyn_k.data(), Hkv, hist, n);
		convolve(val, kvd, lw.v_conv, lw.swa ? nullptr : dyn_v.data(), Hkv,
			 hist + static_cast<size_t>(kvd) * P, n);

		for (uint32_t t = 0u; t < n; t++) {
			const float tau = lw.swa ? 1.0f
						 : 1.0f + ik.log_scale_alpha *
							  std::log(std::max(1.0f,
									    static_cast<float>(c.pos + t + 1u) /
										    static_cast<float>(ik.log_scale_floor)));
			for (uint32_t h = 0u; h < H; h++) {
				float *qh = q.data() + static_cast<size_t>(t) * qd + static_cast<size_t>(h) * hd;
				l2_clip_row(qh, lw.q_clip.data() + static_cast<size_t>(h) * hd, hd, ik.qk_clip);
				float *rh = rel.data() + (static_cast<size_t>(t) * H + h) * R;
				l2_clip_row(rh, lw.rel_clip.data() + static_cast<size_t>(h) * R, R, ik.rel_clip);
				if (!lw.swa) {
					for (uint32_t i = 0u; i < hd; i++)
						qh[i] *= tau;
					for (uint32_t i = 0u; i < R; i++)
						rh[i] *= tau;
				}
			}
			for (uint32_t h = 0u; h < Hkv; h++) {
				float *kh = k.data() + static_cast<size_t>(t) * kvd + static_cast<size_t>(h) * hd;
				l2_clip_row(kh, nullptr, hd, ik.qk_clip);
				float *vh = val.data() + static_cast<size_t>(t) * kvd + static_cast<size_t>(h) * hd;
				rmsnorm_row(vh, nullptr, vh, hd, cfg_.rms_eps);
			}
		}

		/*
		 * Attention: write each token's K/V into the visit's paged cache (quantized for Q8_0 / Q4_0), then
		 * attend to every key of its window through that cache, so the token itself is read back exactly
		 * like every later token will read it and chunking never changes a result. Writing token t only
		 * ever overwrites the position 16 * ring_blocks behind it, which a ring visit's window cannot reach.
		 */
		VisitKv &vk = vkv_[v];
		const KvCacheType kt = kv_.type_k();
		const KvCacheType vt = kv_.type_v();
		const size_t k_rb = kv_.k_row_bytes();
		const size_t v_rb = kv_.v_row_bytes();
		const uint32_t visit = static_cast<uint32_t>(v);
		std::vector<float> att(static_cast<size_t>(n) * qd, 0.0f);
		const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
		const uint32_t window = lw.swa ? ik.sliding_window : 0u;
		std::vector<float> sc;
		for (uint32_t t = 0u; t < n; t++) {
			const uint32_t p = c.pos + t;
			{
				const uint32_t phys = kv_.phys_block(visit, c.slot, p);
				const uint32_t off  = p & (kKvBlockSize - 1u);
				for (uint32_t g = 0u; g < Hkv; g++) {
					const size_t src = (static_cast<size_t>(t) * Hkv + g) * hd;
					quantize_kv_row(kt, k.data() + src,
							vk.k.data() + kv_pool_row_offset(phys, g, off, Hkv, k_rb), hd);
					quantize_kv_row(vt, val.data() + src,
							vk.v.data() + kv_pool_row_offset(phys, g, off, Hkv, v_rb), hd);
				}
			}
			const uint32_t j0 = (window > 0u && p + 1u > window) ? p + 1u - window : 0u;
			const uint32_t nk = p + 1u - j0;
			sc.resize(nk);
			const bool k_rot = kv_type_is_rotated(kt);
			const bool v_rot = kv_type_is_rotated(vt);
			std::vector<float> q_rot_buf;
			if (k_rot)
				q_rot_buf.resize(hd);
			for (uint32_t h = 0u; h < H; h++) {
				const uint32_t g = h / (H / Hkv);
				const float *qh = q.data() + static_cast<size_t>(t) * qd + static_cast<size_t>(h) * hd;
				const float *qh_use = qh;
				if (k_rot) {
					std::memcpy(q_rot_buf.data(), qh, static_cast<size_t>(hd) * sizeof(float));
					kv_rht32_forward(q_rot_buf.data(), hd);
					qh_use = q_rot_buf.data();
				}
				const float *rh = rel.data() + (static_cast<size_t>(t) * H + h) * R;
				const float s_logit = sink[static_cast<size_t>(t) * H + h];
				float m = s_logit;
				for (uint32_t j = j0; j <= p; j++) {
					const uint32_t blk = kv_.phys_block(visit, c.slot, j);
					const uint8_t *krow = vk.k.data() + kv_pool_row_offset(blk, g, j & (kKvBlockSize - 1u),
											Hkv, k_rb);
					float s = dot_kv_row_rotated(kt, krow, qh_use, hd) * scale;
					const uint32_t dist = p - j;
					if (dist < lw.rel_extent)
						s += dot_f32(lw.rel_bias.data() + static_cast<size_t>(dist) * R, rh, R);
					sc[j - j0] = s;
					m = std::max(m, s);
				}
				float den = std::exp(s_logit - m);
				for (float &s : sc) {
					s = std::exp(s - m);
					den += s;
				}
				float *oh = att.data() + static_cast<size_t>(t) * qd + static_cast<size_t>(h) * hd;
				for (uint32_t j = j0; j <= p; j++) {
					const float pj = sc[j - j0] / den;
					const uint32_t blk = kv_.phys_block(visit, c.slot, j);
					const uint8_t *vrow = vk.v.data() + kv_pool_row_offset(blk, g, j & (kKvBlockSize - 1u),
											Hkv, v_rb);
					axpy_kv_row_rotated(vt, vrow, pj, oh, hd);
				}
				if (v_rot)
					kv_rht32_inverse(oh, hd);
			}
		}
		for (size_t i = 0u; i < att.size(); i++)
			att[i] *= sigmoid_f32(gate[i]);

		std::vector<float> o(nd);
		matmul(lw.wo, att.data(), n, qd, d, o.data());
		convolve(o, d, lw.attn_post_conv, nullptr, 0u, hist + 2u * static_cast<size_t>(kvd) * P, n);

		/* The first layer of each block opens a new residual stream. */
		if (layer % ik.attn_res_block == 0u) {
			std::vector<float> nb(nd);
			for (uint32_t t = 0u; t < n; t++)
				rmsnorm_row(inp.data() + static_cast<size_t>(t) * d, nullptr,
					    nb.data() + static_cast<size_t>(t) * d, d, kMixNormEps);
			c.blocks.push_back(std::move(nb));
			c.x = std::move(o);
		} else {
			for (size_t i = 0u; i < nd; i++)
				c.x[i] = inp[i] + o[i];
		}

		/* Pre-MoE depth mix, optional cross-pass controller, and RMSNorm. */
		const bool fallback_reads = want_reads && read_w.empty();
		ffn_in_out = std::move(mix(c.blocks, c.x, lw.ffn_res_query.data(), 1u, n,
					   fallback_reads ? &read_w : nullptr)[0]);
		if (want_reads && !read_w.empty())
			scope_record_reads(static_cast<uint32_t>(v), read_w, *plan, *cap);
		if (msgs)
			control(ffn_in_out, (*msgs)[kInkling2CtrlFfn], lw, kInkling2CtrlFfn, n);
		norm_rows(ffn_in_out, lw.ffn_norm);
	}

	void run_visit(Chunk &c,
		       size_t v,
		       const std::vector<std::vector<float>> *msgs,
		       const scope::ScopePlan *plan = nullptr,
		       scope::ScopeStepCapture *cap = nullptr)
	{
		const uint32_t layer = schedule_[v].layer;
		const Inkling2LayerWeights &lw = w_.layers[layer];
		VisitState &st = slots_[c.slot][v];
		const uint32_t d   = cfg_.d_model;
		const uint32_t kvd = cfg_.n_kv_heads * cfg_.head_dim;
		const uint32_t P   = cfg_.inkling2.shortconv_kernel - 1u;
		const size_t nd    = static_cast<size_t>(c.n) * d;

		std::vector<float> h_before;
		if (plan && cap && (plan->flags & scope::kScopeCaptureWrites) != 0u && c.n > 0u) {
			const size_t t_off = static_cast<size_t>(c.n - 1u) * d;
			h_before.assign(c.x.begin() + static_cast<ptrdiff_t>(t_off),
					c.x.begin() + static_cast<ptrdiff_t>(t_off + d));
		}

		std::vector<float> ffn_in;
		run_visit_pre_moe(c, v, msgs, ffn_in, plan, cap);

		std::vector<int32_t> exp_ids;
		std::vector<float> exp_weights;
		run_moe_router(lw, ffn_in, c.n, exp_ids, exp_weights);
		if (plan && cap && (plan->flags & scope::kScopeCaptureRouting) != 0u && c.n > 0u)
			scope_record_routing(static_cast<uint32_t>(v), exp_ids, exp_weights, c.n - 1u, *plan, *cap);

		std::vector<float> moe_out(nd, 0.0f);
		run_moe_routed_subset(lw, ffn_in, c.n, exp_ids, exp_weights,
				      exp_start_, exp_end_, moe_out);

		float *hist = st.conv.data() + (2u * static_cast<size_t>(kvd) + d) * P;
		convolve(moe_out, d, lw.ffn_post_conv, nullptr, 0u, hist, c.n);
		for (size_t i = 0u; i < nd; i++)
			c.x[i] += moe_out[i];
		if (plan && !plan->steer_ops.empty()) {
			for (uint32_t t = 0u; t < c.n; t++) {
				scope::apply_steer_ops_cpu(
					plan->steer_ops, static_cast<uint32_t>(v),
					static_cast<int64_t>(c.pos) + static_cast<int64_t>(t),
					d, 1u, c.x.data() + static_cast<size_t>(t) * d);
			}
		}

		if (plan && cap && c.n > 0u) {
			const size_t t_off = static_cast<size_t>(c.n - 1u) * d;
			scope_record_writes_and_lens(static_cast<uint32_t>(v),
						     h_before.empty() ? nullptr : h_before.data(),
						     c.x.data() + t_off,
						     *plan, *cap);
		}
	}

	void run_moe_router(const Inkling2LayerWeights &lw,
			    const std::vector<float> &x,
			    uint32_t n,
			    std::vector<int32_t> &exp_ids_out,
			    std::vector<float> &exp_weights_out)
	{
		const uint32_t d    = cfg_.d_model;
		const uint32_t E    = cfg_.n_experts;
		const uint32_t topk = cfg_.n_experts_used;

		std::vector<float> logits(static_cast<size_t>(n) * E);
		matmul(lw.router, x.data(), n, d, E, logits.data());

		exp_ids_out.resize(static_cast<size_t>(n) * topk);
		exp_weights_out.resize(static_cast<size_t>(n) * topk);

		std::vector<uint32_t> idx(E);
		std::vector<float> probs(E);
		for (uint32_t t = 0u; t < n; t++) {
			for (uint32_t e = 0u; e < E; e++)
				probs[e] = sigmoid_f32(logits[static_cast<size_t>(t) * E + e]);
			std::iota(idx.begin(), idx.end(), 0u);
			std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
				return probs[a] + lw.router_bias[a] > probs[b] + lw.router_bias[b];
			});
			float sum = 0.0f;
			for (uint32_t i = 0u; i < topk; i++)
				sum += probs[idx[i]];
			const float denom = cfg_.expert_weights_norm ? sum + kRouterNormEps : 1.0f;
			for (uint32_t i = 0u; i < topk; i++) {
				const size_t slot = static_cast<size_t>(t) * topk + i;
				exp_ids_out[slot]     = static_cast<int32_t>(idx[i]);
				exp_weights_out[slot] = probs[idx[i]] / denom * cfg_.expert_weights_scale;
			}
		}
	}

	void run_moe_routed_subset(const Inkling2LayerWeights &lw,
				   const std::vector<float> &x,
				   uint32_t n,
				   const std::vector<int32_t> &exp_ids,
				   const std::vector<float> &exp_weights,
				   uint32_t exp_start,
				   uint32_t exp_end,
				   std::vector<float> &out)
	{
		if (exp_start >= exp_end)
			return;
		const uint32_t d    = cfg_.d_model;
		const uint32_t E    = cfg_.n_experts;
		const uint32_t topk = cfg_.n_experts_used;
		const uint32_t ff   = cfg_.d_ff_expert;
		const Inkling2Params &ik = cfg_.inkling2;
		const uint32_t e_hi = std::min(exp_end, E);
		if (exp_start >= e_hi)
			return;

		const uint32_t n_local = e_hi - exp_start;
		std::vector<std::vector<std::pair<uint32_t, float>>> routed(n_local);
		for (uint32_t t = 0u; t < n; t++) {
			for (uint32_t i = 0u; i < topk; i++) {
				const size_t slot = static_cast<size_t>(t) * topk + i;
				const int32_t eid = exp_ids[slot];
				if (eid < 0)
					continue;
				const uint32_t ue = static_cast<uint32_t>(eid);
				if (ue >= exp_start && ue < e_hi)
					routed[ue - exp_start].push_back({t, exp_weights[slot]});
			}
		}

		std::vector<float> xs, gu, act, dn;
		for (uint32_t le = 0u; le < n_local; le++) {
			const auto &toks = routed[le];
			if (toks.empty())
				continue;
			const uint32_t e = exp_start + le;
			const uint32_t m = static_cast<uint32_t>(toks.size());
			xs.resize(static_cast<size_t>(m) * d);
			for (uint32_t i = 0u; i < m; i++)
				std::copy_n(x.data() + static_cast<size_t>(toks[i].first) * d, d,
					    xs.data() + static_cast<size_t>(i) * d);
			TensorView wgu{}, wdn{};
			if (slice_weight_expert_2d(lw.gate_up_exps, e, 0u, 2u * ff, wgu) != 0 ||
			    slice_weight_expert_2d(lw.down_exps, e, 0u, d, wdn) != 0)
				continue;
			gu.resize(static_cast<size_t>(m) * 2u * ff);
			matmul(wgu, xs.data(), m, d, 2u * ff, gu.data());
			act.resize(static_cast<size_t>(m) * ff);
			const float gs = lw.gate_up_scale[e];
			for (uint32_t i = 0u; i < m; i++) {
				const float *row = gu.data() + static_cast<size_t>(i) * 2u * ff;
				for (uint32_t j = 0u; j < ff; j++) {
					const float g = row[j] * gs;
					const float u = row[ff + j] * gs;
					const float a = ik.situ_beta * std::tanh(g / ik.situ_beta) * sigmoid_f32(g);
					const float b = ik.situ_linear_beta * std::tanh(u / ik.situ_linear_beta);
					act[static_cast<size_t>(i) * ff + j] = a * b;
				}
			}
			dn.resize(static_cast<size_t>(m) * d);
			matmul(wdn, act.data(), m, ff, d, dn.data());
			const float ds = lw.down_scale[e];
			for (uint32_t i = 0u; i < m; i++) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
				float *dst = out.data() + static_cast<size_t>(toks[i].first) * d;
				const float wt = toks[i].second * ds;
				for (uint32_t j = 0u; j < d; j++)
					dst[j] += wt * dn[static_cast<size_t>(i) * d + j];
			}
		}
	}

	uint32_t scope_read_k() const
	{
		const uint32_t blk = std::max<uint32_t>(1u, cfg_.inkling2.attn_res_block);
		return 1u + (cfg_.n_layers + blk - 1u) / blk;
	}

	void scope_prepare_capture(const scope::ScopePlan &plan, scope::ScopeStepCapture &cap) const
	{
		const uint32_t V = static_cast<uint32_t>(schedule_.size());
		if (V == 0u)
			return;
		if ((plan.flags & scope::kScopeCaptureWrites) != 0u) {
			cap.write_k = 1u;
			if (cap.writes.size() != V)
				cap.writes.assign(V, 0.0f);
			if (cap.shares.size() != V)
				cap.shares.assign(V, 0.0f);
			const uint32_t rk = scope_read_k();
			cap.read_k = rk;
			if (cap.reads.size() != static_cast<size_t>(V) * rk)
				cap.reads.assign(static_cast<size_t>(V) * rk, 0.0f);
		}
		if ((plan.flags & scope::kScopeCaptureRouting) != 0u && cfg_.is_moe() && cfg_.n_experts_used > 0u) {
			const uint32_t k = cfg_.n_experts_used;
			cap.n_moe_layers = V;
			cap.expert_k     = k;
			const size_t tot = static_cast<size_t>(V) * k;
			if (cap.expert_ids.size() != tot)
				cap.expert_ids.assign(tot, 0u);
			if (cap.expert_shares.size() != tot)
				cap.expert_shares.assign(tot, 0u);
		}
		if ((plan.flags & scope::kScopeCaptureLens) != 0u && !plan.lens_layers.empty()) {
			const size_t n_lens = plan.lens_layers.size();
			const size_t d      = cfg_.d_model;
			if (cap.lens_hidden.size() != n_lens * d)
				cap.lens_hidden.assign(n_lens * d, 0.0f);
			if (cap.lens_captured.size() != n_lens)
				cap.lens_captured.assign(n_lens, 0u);
		}
	}

	void scope_record_reads(uint32_t visit,
				const std::vector<float> &weights,
				const scope::ScopePlan &plan,
				scope::ScopeStepCapture &cap) const
	{
		if ((plan.flags & scope::kScopeCaptureWrites) == 0u || cap.read_k == 0u ||
		    visit >= schedule_.size())
			return;
		const size_t dst_off = static_cast<size_t>(visit) * cap.read_k;
		if (dst_off + cap.read_k > cap.reads.size())
			return;
		std::fill_n(cap.reads.data() + dst_off, cap.read_k, 0.0f);
		const size_t n_copy = std::min<size_t>(weights.size(), cap.read_k);
		for (size_t j = 0u; j < n_copy; j++)
			cap.reads[dst_off + j] = weights[j];
	}

	void scope_record_routing(uint32_t visit,
				  const std::vector<int32_t> &exp_ids,
				  const std::vector<float> &exp_weights,
				  uint32_t tok_idx,
				  const scope::ScopePlan &plan,
				  scope::ScopeStepCapture &cap) const
	{
		if ((plan.flags & scope::kScopeCaptureRouting) == 0u || !cfg_.is_moe() ||
		    cfg_.n_experts_used == 0u || visit >= cap.n_moe_layers)
			return;
		const uint32_t top_k = cfg_.n_experts_used;
		const size_t src_off = static_cast<size_t>(tok_idx) * top_k;
		const size_t dst_off = static_cast<size_t>(visit) * top_k;
		if (src_off + top_k > exp_ids.size() || src_off + top_k > exp_weights.size() ||
		    dst_off + top_k > cap.expert_ids.size() || dst_off + top_k > cap.expert_shares.size())
			return;
		double sum_w = 0.0;
		for (uint32_t k = 0u; k < top_k; k++) {
			const float w = exp_weights[src_off + k];
			if (std::isfinite(w) && w > 0.0f)
				sum_w += static_cast<double>(w);
		}
		for (uint32_t k = 0u; k < top_k; k++) {
			const int32_t eid = exp_ids[src_off + k];
			cap.expert_ids[dst_off + k] = (eid >= 0 && eid <= 0xFFFF) ? static_cast<uint16_t>(eid) : 0u;
			const float w = exp_weights[src_off + k];
			if (sum_w > 0.0 && std::isfinite(w) && w > 0.0f) {
				const long q = std::lround((static_cast<double>(w) / sum_w) * 255.0);
				cap.expert_shares[dst_off + k] = static_cast<uint8_t>(std::clamp<long>(q, 0L, 255L));
			} else {
				cap.expert_shares[dst_off + k] = 0u;
			}
		}
	}

	void scope_record_writes_and_lens(uint32_t visit,
					  const float *h_before,
					  const float *h_after,
					  const scope::ScopePlan &plan,
					  scope::ScopeStepCapture &cap) const
	{
		if (!h_after || visit >= schedule_.size())
			return;
		const uint32_t d = cfg_.d_model;
		if ((plan.flags & scope::kScopeCaptureWrites) != 0u && h_before &&
		    visit < cap.writes.size() && visit < cap.shares.size()) {
			const uint32_t phys = schedule_[visit].layer;
			const bool new_block = (phys % cfg_.inkling2.attn_res_block == 0u);
			double delta_sq = 0.0;
			double base_sq  = 0.0;
			for (uint32_t i = 0u; i < d; i++) {
				const double b    = static_cast<double>(h_before[i]);
				const double a    = static_cast<double>(h_after[i]);
				const double diff = new_block ? a : (a - b);
				delta_sq += diff * diff;
				base_sq  += b * b;
			}
			cap.writes[visit] = static_cast<float>(std::sqrt(delta_sq));
			if (visit == 0u) {
				cap.shares[visit] = 0.0f;
			} else {
				const double denom = std::max(std::sqrt(base_sq), 1e-12);
				cap.shares[visit]  = static_cast<float>(std::sqrt(delta_sq) / denom);
			}
		}
		if ((plan.flags & scope::kScopeCaptureLens) != 0u && !plan.lens_layers.empty()) {
			auto it = std::lower_bound(plan.lens_layers.begin(), plan.lens_layers.end(), visit);
			if (it != plan.lens_layers.end() && *it == visit) {
				const size_t slot_idx = static_cast<size_t>(it - plan.lens_layers.begin());
				if (slot_idx < cap.lens_captured.size() &&
				    (slot_idx + 1u) * d <= cap.lens_hidden.size()) {
					std::memcpy(cap.lens_hidden.data() + slot_idx * d,
						    h_after, static_cast<size_t>(d) * sizeof(float));
					cap.lens_captured[slot_idx] = 1u;
				}
			}
		}
	}

	ModelConfig                          cfg_;
	Inkling2Weights                      w_;
	std::vector<Inkling2Visit>           schedule_;
	uint32_t                             layer_start_  = 0u;
	uint32_t                             layer_end_    = 0u;
	bool                                 has_embed_    = false;
	bool                                 has_head_     = false;
	bool                                 experts_only_ = false;
	uint32_t                             exp_start_    = 0u;
	uint32_t                             exp_end_      = 0u;
	std::vector<std::vector<VisitState>> slots_;
	Inkling2KvState                      kv_;
	std::vector<VisitKv>                 vkv_;
	uint32_t                             max_seq_len_  = 0u;
	std::vector<float>                   hidden_;
	uint32_t                             n_hidden_     = 0u;
	DepthState                           depth_;
	std::vector<std::vector<float>>      final_blocks_;

	/* Transient state across run_layer_split_moe_{begin,local,finish}. */
	uint32_t               split_visit_    = 0xFFFFFFFFu;
	uint32_t               split_n_tokens_ = 0u;
	bool                   split_batched_  = false;
	uint32_t               split_slot_id_  = 0u;
	uint32_t               split_pos_     = 0u;
	std::vector<BatchItem> split_batch_items_;
	std::vector<float>     split_ffn_in_;
	std::vector<int32_t>   split_exp_ids_;
	std::vector<float>     split_exp_weights_;
	std::vector<float>     split_local_out_;
	std::vector<float>     split_pre_hidden_;

	/* Cinder Scope capture context (non-owning; cleared by RAII guard after each step) */
	const scope::ScopePlan                *scope_plan_    = nullptr;
	scope::ScopeStepCapture               *scope_capture_ = nullptr;
	std::vector<const scope::ScopePlan *>  scope_batch_plans_;
	std::vector<scope::ScopeStepCapture *> scope_batch_captures_;

	std::unique_ptr<SimplePool> pool_;
	std::string                 load_err_;
};

} /* anonymous namespace */

std::unique_ptr<ComputeBackend> create_inkling2_cpu_backend()
{
	return std::make_unique<Inkling2CpuBackend>();
}

} /* namespace cinder */
