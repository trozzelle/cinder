/*
 * Cinder: engine/scheduler_topology.cpp
 *
 * TopologyRunner implementations (SingleTopologyRunner, LayerSplitTopologyRunner,
 * ExpertSplitTopologyRunner, DisaggTopologyRunner) and authoritative KV-holder
 * resolution for DualGpuEngine.
 */

#include "runtime/scheduler/scheduler_topology.h"
#include "base/log.h"
#include "runtime/scheduler/scheduler.h"
#include "scope/store/scope_lens.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>

namespace cinder
{
namespace
{

using SteadyClock = std::chrono::steady_clock;
using TimeInterval = std::pair<SteadyClock::time_point, SteadyClock::time_point>;

inline double elapsed_us(SteadyClock::time_point t0, SteadyClock::time_point t1)
{
	return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

inline void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

uint32_t scope_depth_count(const ModelConfig &cfg)
{
	return cfg.is_inkling2() ? cfg.inkling2.n_visits(cfg.n_layers) : cfg.n_layers;
}

double merged_intervals_us(std::vector<TimeInterval> intervals)
{
	if (intervals.empty())
		return 0.0;
	std::sort(intervals.begin(), intervals.end(),
	          [](const TimeInterval &a, const TimeInterval &b) {
			  if (a.first != b.first)
				  return a.first < b.first;
			  return a.second < b.second;
		  });
	double total_us = 0.0;
	auto cur_start = intervals[0].first;
	auto cur_end = std::max(intervals[0].first, intervals[0].second);
	for (size_t i = 1u; i < intervals.size(); i++) {
		const auto s = intervals[i].first;
		const auto e = std::max(s, intervals[i].second);
		if (s <= cur_end) {
			if (e > cur_end)
				cur_end = e;
		} else {
			total_us += elapsed_us(cur_start, cur_end);
			cur_start = s;
			cur_end = e;
		}
	}
	total_us += elapsed_us(cur_start, cur_end);
	return total_us;
}

int ring_acquire_write_cancelable(macrdna_metal_ring_t *ring, std::atomic<bool> &failed,
                                  struct macrdna_metal_ring_slot *out_slot)
{
	constexpr uint64_t kPollNs = 10'000'000ULL; /* 10 ms */
	for (;;) {
		if (failed.load(std::memory_order_acquire))
			return -ECANCELED;
		int rc = macrdna_metal_ring_acquire_write(ring, kPollNs, out_slot);
		if (rc == 0)
			return 0;
		if (rc == -ETIMEDOUT || rc == -EAGAIN)
			continue;
		return rc;
	}
}

int ring_acquire_read_cancelable(macrdna_metal_ring_t *ring, std::atomic<bool> &failed,
                                 struct macrdna_metal_ring_slot *out_slot)
{
	constexpr uint64_t kPollNs = 10'000'000ULL; /* 10 ms */
	for (;;) {
		if (failed.load(std::memory_order_acquire))
			return -ECANCELED;
		int rc = macrdna_metal_ring_acquire_read(ring, kPollNs, out_slot);
		if (rc == 0)
			return 0;
		if (rc == -ETIMEDOUT || rc == -EAGAIN)
			continue;
		return rc;
	}
}

int prefill_chunks_slot0(ComputeBackend *backend, const ModelConfig &cfg, uint32_t chunk_cap,
                         const int32_t *prompt_ids, uint32_t start_pos, uint32_t end_pos,
                         uint32_t layer_start, uint32_t layer_end, uint32_t &last_n_out,
                         const std::atomic<bool> *cancel_flag,
                         const std::atomic<bool> &global_cancel,
                         const scope::ScopePlan *scope_plan = nullptr,
                         scope::ScopeStepCapture *scope_cap = nullptr)
{
	const uint32_t chunk = std::max<uint32_t>(1u, chunk_cap);
	uint32_t pos = start_pos;
	uint32_t last_n = 0u;
	while (pos < end_pos) {
		if ((cancel_flag && cancel_flag->load(std::memory_order_relaxed)) ||
		    global_cancel.load(std::memory_order_acquire))
			return -ECANCELED;
		const uint32_t n = std::min(chunk, end_pos - pos);
		const bool is_last = (pos + n == end_pos);
		const bool bind_scope =
			(scope_plan != nullptr) && (is_last || scope_plan->has_intervention());
		topology_detail::ScopedBackendScope scope_guard(
			bind_scope ? backend : nullptr, scope_plan, is_last ? scope_cap : nullptr);
		const bool skip_ple = (scope_plan != nullptr && scope_plan->disable_lookup);
		int rc = (cfg.needs_ple_tokens() && !skip_ple)
		                 ? backend->set_ple_tokens_slot(0u, prompt_ids + pos, pos, n)
		                 : 0;
		if (rc == 0)
			rc = backend->embed_tokens(prompt_ids + pos, n);
		if (rc == 0)
			rc = backend->run_layer_range_slot(layer_start, layer_end, 0u, pos, n);
		if (rc != 0)
			return rc;
		pos += n;
		last_n = n;
	}
	last_n_out = last_n;
	return 0;
}

int set_batched_ple(const ModelConfig &cfg, ComputeBackend *be, const DecodeStepContext &ctx)
{
	if (!cfg.needs_ple_tokens() || !be)
		return 0;
	BatchItem ple_items[kMaxBatchSlots]{};
	int32_t ple_toks[kMaxBatchSlots]{};
	uint32_t n_ple = 0u;
	for (uint32_t i = 0u; i < ctx.n_items; i++) {
		if (ctx.scope_plans && ctx.scope_plans[i] && ctx.scope_plans[i]->disable_lookup)
			continue;
		ple_items[n_ple] = ctx.items[i];
		ple_toks[n_ple] = ctx.tokens[i];
		n_ple++;
	}
	if (n_ple == 0u)
		return 0;
	if (cfg.has_gemma4_ple())
		return be->set_ple_tokens_batched(ctx.items, ctx.tokens, ctx.n_items);
	return be->set_ple_tokens_batched(ple_items, ple_toks, n_ple);
}

bool layer_kind_is_recurrent_topo(LayerKind k)
{
	return layer_kind_is_recurrent(k);
}

} /* anonymous namespace */

KvHolderSet KvHolderSet::batch_kv_holders() const
{
	KvHolderSet out{};
	out.decode_owner = decode_owner;
	out.dual_layer_split = dual_layer_split;
	ComputeBackend *lead = decode_owner ? decode_owner : holders[0];
	if (lead)
		out.holders[out.count++] = lead;
	if (dual_layer_split) {
		for (uint32_t i = 0u; i < count; ++i) {
			if (holders[i] && holders[i] != lead)
				out.holders[out.count++] = holders[i];
		}
	}
	return out;
}

KvHolderSet resolve_kv_holders(ExecMode mode, DraftMode draft_mode, ComputeBackend *primary,
                               ComputeBackend *secondary)
{
	KvHolderSet out{};
	switch (mode) {
	case ExecMode::SingleCpu:
	case ExecMode::SingleMetal:
	case ExecMode::SingleHip:
	case ExecMode::SingleCuda:
	case ExecMode::ExpertSplit:
		out.decode_owner = primary;
		if (primary)
			out.holders[out.count++] = primary;
		break;

	case ExecMode::LayerSplit:
		out.decode_owner = primary;
		out.dual_layer_split = (secondary != nullptr);
		if (primary)
			out.holders[out.count++] = primary;
		if (secondary && secondary != primary)
			out.holders[out.count++] = secondary;
		break;

	case ExecMode::PrefillDecode:
	case ExecMode::PrefillAccel:
		out.decode_owner = secondary;
		if (secondary)
			out.holders[out.count++] = secondary;
		else if (primary)
			out.holders[out.count++] = primary;
		break;

	case ExecMode::Speculative:
		out.decode_owner = primary;
		if (primary)
			out.holders[out.count++] = primary;
		if (draft_mode == DraftMode::External && secondary && secondary != primary)
			out.holders[out.count++] = secondary;
		break;
	}
	return out;
}

void Slot0EvalTarget::reset_slot0() const
{
	if (util_be && util_be->bind_thread() == 0)
		util_be->reset_slot(0u);
	if (dual_kv && secondary_kv && secondary_kv != util_be && secondary_kv->bind_thread() == 0)
		secondary_kv->reset_slot(0u);
}

void Slot0EvalTarget::truncate_slot0(uint32_t keep_blocks) const
{
	if (util_be && util_be->bind_thread() == 0)
		util_be->truncate_slot_kv_blocks(0u, keep_blocks);
	if (dual_kv && secondary_kv && secondary_kv != util_be && secondary_kv->bind_thread() == 0)
		secondary_kv->truncate_slot_kv_blocks(0u, keep_blocks);
}

namespace topology_detail
{

int sync_shared_direction(macrdna_metal_buf_t *shared, BackendKind src, BackendKind dst,
                          size_t offset, size_t bytes)
{
	if (!shared || bytes == 0u)
		return 0;
	if (src == BackendKind::Metal && dst != BackendKind::Metal)
		return macrdna_metal_buf_sync_to_r9700(shared, offset, bytes);
	if (src != BackendKind::Metal && dst == BackendKind::Metal)
		return macrdna_metal_buf_sync_to_metal(shared, offset, bytes);
	macrdna_metal_barrier_publish();
	return 0;
}

int call_lm_head(ComputeBackend *be, uint32_t n_tokens, bool last_token_only, uint32_t compact_topk,
                 std::vector<float> &full_logits_vec, size_t need_full_floats,
                 std::vector<CompactLogitRow> &compact_out, bool &out_used_compact)
{
	out_used_compact = false;
	if (!be)
		return -EINVAL;
	if (compact_topk > 0u && compact_topk <= kCompactLogitMaxK) {
		const uint32_t out_tokens = last_token_only ? 1u : n_tokens;
		compact_out.resize(out_tokens);
		const int rc = be->final_norm_and_lm_head_topk(n_tokens, last_token_only,
		                                               compact_topk, compact_out.data());
		if (rc == 0) {
			out_used_compact = true;
			return 0;
		}
		if (rc != -ENOTSUP)
			return rc;
	}
	if (full_logits_vec.size() < need_full_floats)
		full_logits_vec.resize(need_full_floats);
	return be->final_norm_and_lm_head(n_tokens, last_token_only, full_logits_vec.data());
}

uint32_t align_chunk_for_bidir_spans(const PreparedVision *pv, uint32_t p, uint32_t n,
                                     uint32_t target_end, uint32_t max_scratch_chunk)
{
	if (!pv || pv->bidir_spans.empty() || n == 0u)
		return n;
	const uint32_t chunk_end = p + n;
	for (const auto &sp : pv->bidir_spans) {
		if (sp.first < chunk_end && chunk_end < sp.second) {
			if (sp.first > p)
				return sp.first - p;
			if (sp.second - p <= max_scratch_chunk)
				return std::min(sp.second - p, target_end - p);
			break;
		}
	}
	return n;
}

size_t inkling2_boundary_payload_bytes(const ModelConfig &cfg, uint32_t visit_idx,
                                       uint32_t n_tokens, bool wire_f32)
{
	uint32_t nb = 0u, n_bank = 0u;
	bool has_pre = false, has_bank = false;
	size_t bytes = 0u;
	if (inkling2_expected_boundary_shape(cfg, visit_idx, nb, n_bank, has_pre, has_bank) == 0) {
		bytes = inkling2_boundary_state_bytes(n_tokens, cfg.d_model, nb, n_bank, has_pre,
		                                      has_bank, wire_f32);
	}
	if (bytes == 0u)
		bytes = inkling2_boundary_state_bytes(cfg, n_tokens, wire_f32);
	return bytes;
}

ScopedBackendScope::ScopedBackendScope(ComputeBackend *backend, const scope::ScopePlan *plan,
                                       scope::ScopeStepCapture *cap)
    : scope_(backend ? backend->scope_capability() : nullptr)
{
	if (scope_ && plan)
		scope_->set_scope_context(plan, cap);
	else
		scope_ = nullptr;
}

ScopedBackendScope::ScopedBackendScope(ComputeBackend *backend,
                                       const scope::ScopePlan *const *plans,
                                       scope::ScopeStepCapture *const *caps, uint32_t n_items)
    : scope_(backend ? backend->scope_capability() : nullptr)
{
	if (scope_ && plans && n_items > 0u)
		scope_->set_scope_context_batched(plans, caps, n_items);
	else
		scope_ = nullptr;
}

ScopedBackendScope::~ScopedBackendScope()
{
	if (scope_)
		scope_->set_scope_context(nullptr, nullptr);
}

void merge_split_step_captures(const scope::ScopeStepCapture &primary_cap,
                               const scope::ScopeStepCapture &secondary_cap, uint32_t v0_start,
                               uint32_t v0_end, uint32_t v1_start, uint32_t v1_end,
                               const ModelConfig &cfg, scope::ScopeStepCapture &out)
{
	out = primary_cap;
	const uint32_t total_l = scope_depth_count(cfg);
	const uint32_t wk = std::max(primary_cap.write_k, secondary_cap.write_k);
	if (!secondary_cap.writes.empty() && wk > 0u) {
		out.write_k = wk;
		if (out.writes.size() < static_cast<size_t>(total_l) * wk)
			out.writes.resize(static_cast<size_t>(total_l) * wk, 0.0f);
		for (uint32_t l = v1_start; l < v1_end && l < total_l; l++) {
			const size_t off = static_cast<size_t>(l) * wk;
			if (off + wk <= secondary_cap.writes.size())
				std::copy_n(secondary_cap.writes.data() + off, wk,
				            out.writes.data() + off);
		}
	}
	if (!secondary_cap.shares.empty()) {
		if (out.shares.size() < total_l)
			out.shares.resize(total_l, 0.0f);
		for (uint32_t l = v1_start; l < v1_end && l < total_l; l++) {
			if (l < secondary_cap.shares.size())
				out.shares[l] = secondary_cap.shares[l];
		}
	}
	const uint32_t rk = std::max(primary_cap.read_k, secondary_cap.read_k);
	if (!secondary_cap.reads.empty() && rk > 0u) {
		out.read_k = rk;
		if (out.reads.size() < static_cast<size_t>(total_l) * rk)
			out.reads.resize(static_cast<size_t>(total_l) * rk, 0.0f);
		for (uint32_t l = v1_start; l < v1_end && l < total_l; l++) {
			const size_t off = static_cast<size_t>(l) * rk;
			if (off + rk <= secondary_cap.reads.size())
				std::copy_n(secondary_cap.reads.data() + off, rk,
				            out.reads.data() + off);
		}
	}
	if (secondary_cap.n_moe_layers > 0u && secondary_cap.expert_k > 0u) {
		const uint32_t ek = secondary_cap.expert_k;
		out.n_moe_layers = std::max(out.n_moe_layers, secondary_cap.n_moe_layers);
		out.expert_k = ek;
		const size_t tot = static_cast<size_t>(out.n_moe_layers) * ek;
		if (out.expert_ids.size() < tot)
			out.expert_ids.resize(tot, 0u);
		if (out.expert_shares.size() < tot)
			out.expert_shares.resize(tot, 0u);
		for (uint32_t l = v1_start; l < v1_end; l++) {
			const uint32_t m = cfg.is_inkling2() ? l : cfg.moe_layer_index(l);
			if (m == 0xFFFFFFFFu)
				continue;
			const size_t off = static_cast<size_t>(m) * ek;
			if (off + ek <= secondary_cap.expert_ids.size() &&
			    off + ek <= secondary_cap.expert_shares.size() &&
			    off + ek <= out.expert_ids.size()) {
				std::copy_n(secondary_cap.expert_ids.data() + off, ek,
				            out.expert_ids.data() + off);
				std::copy_n(secondary_cap.expert_shares.data() + off, ek,
				            out.expert_shares.data() + off);
			}
		}
	}
	if (!secondary_cap.lens_captured.empty()) {
		const size_t n_lens = secondary_cap.lens_captured.size();
		const size_t rdim = cfg.residual_dim();
		if (out.lens_captured.size() < n_lens)
			out.lens_captured.resize(n_lens, 0u);
		if (out.lens_hidden.size() < n_lens * rdim)
			out.lens_hidden.resize(n_lens * rdim, 0.0f);
		for (size_t i = 0u; i < n_lens; i++) {
			if (secondary_cap.lens_captured[i] &&
			    (i + 1u) * rdim <= secondary_cap.lens_hidden.size()) {
				std::copy_n(secondary_cap.lens_hidden.data() + i * rdim, rdim,
				            out.lens_hidden.data() + i * rdim);
				out.lens_captured[i] = 1u;
			}
		}
	}
	(void)v0_start;
	(void)v0_end;
}

int vision_stage_chunk(ComputeBackend *be, const PreparedVision &pv, uint32_t p, uint32_t n,
                       bool inject, uint32_t layer_begin, uint32_t layer_end)
{
	if (!be || n == 0u)
		return -EINVAL;
	const size_t d = pv.d_model;
	std::vector<uint32_t> rows;
	std::vector<float> emb;
	std::vector<std::pair<uint32_t, uint32_t>> srcs;
	for (uint32_t si = 0u; si < pv.spans.size(); si++) {
		const VisionImageSpan &sp = pv.spans[si];
		if (si >= pv.outputs.size() || !pv.outputs[si])
			return -EINVAL;
		const VisionOutput &o = *pv.outputs[si];
		if (o.d_model != d || o.embeddings.size() != static_cast<size_t>(o.n_tokens) * d)
			return -EINVAL;
		for (const auto &ds : o.deepstack) {
			if (ds.second.size() != o.embeddings.size())
				return -EINVAL;
		}
		if (sp.slice_offset > o.n_tokens || sp.n_tokens > o.n_tokens - sp.slice_offset)
			return -EINVAL;
		if (!sp.explicit_token_offsets.empty() &&
		    sp.explicit_token_offsets.size() != sp.n_tokens)
			return -EINVAL;
		for (uint32_t k = 0u; k < sp.n_tokens; k++) {
			const uint32_t row = sp.explicit_token_offsets.empty()
			                             ? sp.token_offset + k
			                             : sp.explicit_token_offsets[k];
			if (row < p || (row - p) >= n)
				continue;
			rows.push_back(row - p);
			srcs.emplace_back(si, sp.slice_offset + k);
		}
	}
	std::vector<uint32_t> audio_rows;
	std::vector<std::pair<uint32_t, uint32_t>> audio_srcs;
	for (uint32_t si = 0u; si < pv.audio_spans.size(); si++) {
		const AudioVlmSpan &sp = pv.audio_spans[si];
		if (si >= pv.audio_outputs.size() || !pv.audio_outputs[si])
			return -EINVAL;
		const AudioVlmOutput &o = *pv.audio_outputs[si];
		if (o.d_model != d || o.n_tokens < sp.n_tokens ||
		    o.embeddings.size() != static_cast<size_t>(o.n_tokens) * d)
			return -EINVAL;
		for (uint32_t k = 0u; k < sp.n_tokens; k++) {
			const uint32_t row = sp.prompt_offset + k;
			if (row < p || (row - p) >= n)
				continue;
			audio_rows.push_back(row - p);
			audio_srcs.emplace_back(si, k);
		}
	}
	if (inject && (!rows.empty() || !audio_rows.empty())) {
		const uint32_t v_nrows = static_cast<uint32_t>(rows.size());
		const uint32_t a_nrows = static_cast<uint32_t>(audio_rows.size());
		const uint32_t total_nrows = v_nrows + a_nrows;
		std::vector<uint32_t> all_rows;
		all_rows.reserve(total_nrows);
		all_rows.insert(all_rows.end(), rows.begin(), rows.end());
		all_rows.insert(all_rows.end(), audio_rows.begin(), audio_rows.end());
		emb.resize(static_cast<size_t>(total_nrows) * d);
		for (uint32_t i = 0u; i < v_nrows; i++) {
			const VisionOutput &o = *pv.outputs[srcs[i].first];
			std::memcpy(emb.data() + static_cast<size_t>(i) * d,
			            o.embeddings.data() + static_cast<size_t>(srcs[i].second) * d,
			            d * sizeof(float));
		}
		for (uint32_t i = 0u; i < a_nrows; i++) {
			const AudioVlmOutput &o = *pv.audio_outputs[audio_srcs[i].first];
			std::memcpy(emb.data() + static_cast<size_t>(v_nrows + i) * d,
			            o.embeddings.data() +
			                    static_cast<size_t>(audio_srcs[i].second) * d,
			            d * sizeof(float));
		}
		int rc = be->inject_token_embeddings(n, all_rows.data(), emb.data(), total_nrows);
		if (rc != 0)
			return rc;
	}
	if (!rows.empty()) {
		const uint32_t nrows = static_cast<uint32_t>(rows.size());
		std::vector<uint32_t> layers;
		for (const auto &o : pv.outputs) {
			for (const auto &ds : o->deepstack) {
				if (ds.first >= layer_begin && ds.first < layer_end &&
				    std::find(layers.begin(), layers.end(), ds.first) ==
				            layers.end())
					layers.push_back(ds.first);
			}
		}
		for (uint32_t layer : layers) {
			emb.assign(static_cast<size_t>(nrows) * d, 0.0f);
			for (uint32_t i = 0u; i < nrows; i++) {
				const VisionOutput &o = *pv.outputs[srcs[i].first];
				for (const auto &ds : o.deepstack) {
					if (ds.first != layer)
						continue;
					std::memcpy(emb.data() + static_cast<size_t>(i) * d,
					            ds.second.data() +
					                    static_cast<size_t>(srcs[i].second) * d,
					            d * sizeof(float));
					break;
				}
			}
			int rc = be->set_deepstack_embeddings(layer, n, rows.data(), emb.data(),
			                                      nrows);
			if (rc != 0)
				return rc;
		}
	}
	if (!pv.mrope_pos_3d.empty()) {
		int rc = be->set_mrope_positions(
			pv.mrope_pos_3d.data() + static_cast<size_t>(p) * 3u, n);
		if (rc != 0)
			return rc;
	}
	if (!pv.bidir_max_k.empty()) {
		if (p > pv.bidir_max_k.size() || n > pv.bidir_max_k.size() - p)
			return -EINVAL;
		bool any_bidir = false;
		for (uint32_t i = 0u; i < n; ++i) {
			if (pv.bidir_max_k[p + i] > p + i) {
				any_bidir = true;
				break;
			}
		}
		if (any_bidir) {
			int rc = be->set_bidir_attention_spans(pv.bidir_max_k.data() + p, n);
			if (rc != 0)
				return rc;
		}
	}
	return 0;
}

} /* namespace topology_detail */

/* ---------------- SingleTopologyRunner (Single* + Speculative) ---------------- */

SingleTopologyRunner::SingleTopologyRunner(ExecMode mode, TopologyHost &host)
    : TopologyRunner(host), mode_(mode)
{
}

KvHolderSet SingleTopologyRunner::kv_holders() const
{
	return resolve_kv_holders(mode_, host_.options().draft_mode, host_.primary(),
	                          host_.secondary());
}

ComputeBackend *SingleTopologyRunner::head_backend_for_step(bool /*is_prefill*/) const
{
	return host_.primary();
}

Slot0EvalTarget SingleTopologyRunner::resolve_slot0_eval_target(bool /*use_decode_backend*/) const
{
	return Slot0EvalTarget{host_.primary(), nullptr, false};
}

bool SingleTopologyRunner::supports_prediction_verify() const
{
	return model_supports_verify_batched(host_.config()) && !host_.options().dump_logits &&
	       !host_.verify_batched_unsupported();
}

void SingleTopologyRunner::lora_targets(bool /*is_eval_utility*/, bool /*use_decode_backend*/,
                                        bool &include_primary, bool &include_secondary) const
{
	include_primary = true;
	include_secondary = false;
}

int SingleTopologyRunner::run_mtp_prefill_chunk(const PrefillStepContext &ctx)
{
	const ModelConfig &cfg = host_.config();
	const EngineOptions &opts = host_.options();
	ComputeBackend *pri = host_.primary();
	ComputeBackend *draft = host_.draft_backend();
	macrdna_metal_buf_t *shared = host_.shared_buf();

	struct macrdna_metal_buf_info pf_info{};
	int rc = macrdna_metal_buf_get_info(shared, &pf_info);
	if (rc == 0 && !pf_info.cpu_ptr)
		rc = -EIO;
	const size_t elem_bytes = opts.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t h_row_bytes = static_cast<size_t>(cfg.mtp_hidden_dim()) * elem_bytes;
	const bool prev_h = ctx.mtp_has_prev_h ? *ctx.mtp_has_prev_h : false;
	const size_t dst_off = prev_h ? h_row_bytes : 0u;
	if (rc == 0)
		rc = pri->export_mtp_hidden(shared, dst_off, ctx.n_tokens, opts.wire_f32);
	if (rc == 0)
		rc = pri->sync();
	if (rc == 0)
		rc = topology_detail::sync_shared_direction(
			shared, pri->kind(), draft->kind(), dst_off,
			static_cast<size_t>(ctx.n_tokens) * h_row_bytes);
	if (rc == 0) {
		const uint32_t mtp_n =
			prev_h ? ctx.n_tokens : (ctx.n_tokens > 1u ? (ctx.n_tokens - 1u) : 0u);
		if (mtp_n > 0u) {
			const uint32_t mtp_pos = prev_h ? (ctx.pos - 1u) : ctx.pos;
			const int32_t *mtp_toks = prev_h ? (ctx.prompt_ids + ctx.pos)
			                                 : (ctx.prompt_ids + ctx.pos + 1u);
			rc = draft->bind_thread();
			if (rc == 0)
				rc = draft->run_mtp_step(mtp_toks, mtp_pos, mtp_n, shared, 0u,
				                         opts.wire_f32, nullptr);
			if (rc == 0)
				rc = draft->sync();
		}
	}
	if (rc != 0)
		return rc;

	const size_t last_row_off = dst_off + static_cast<size_t>(ctx.n_tokens - 1u) * h_row_bytes;
	if (last_row_off > 0u) {
		if (pri->kind() == BackendKind::Metal && draft->kind() == BackendKind::Metal &&
		    !pf_info.is_zero_copy) {
			rc = macrdna_metal_buf_sync_to_r9700(shared, last_row_off, h_row_bytes);
		}
		if (rc == 0) {
			std::memmove(pf_info.cpu_ptr,
			             static_cast<const uint8_t *>(pf_info.cpu_ptr) + last_row_off,
			             h_row_bytes);
			rc = topology_detail::sync_shared_direction(shared, BackendKind::Cpu,
			                                            draft->kind(), 0u, h_row_bytes);
		}
	}
	if (rc == 0) {
		if (ctx.mtp_has_prev_h)
			*ctx.mtp_has_prev_h = true;
		if (ctx.cur_mtp_h_offset)
			*ctx.cur_mtp_h_offset = 0u;
	}
	return rc;
}

int SingleTopologyRunner::run_spec_ext_solo_prefill(const PrefillStepContext &ctx)
{
	if (ctx.cancelled_out)
		*ctx.cancelled_out = false;
	const ModelConfig &cfg = host_.config();
	const ModelConfig &draft_cfg = host_.draft_config();
	const EngineOptions &opts = host_.options();
	ComputeBackend *pri = host_.primary();
	ComputeBackend *sec = host_.secondary();
	const uint32_t chunk = std::max<uint32_t>(1u, opts.prefill_chunk);
	if (ctx.logits_out && ctx.logits_out->size() < cfg.vocab_size)
		ctx.logits_out->resize(cfg.vocab_size);

	int target_rc = 0;
	int draft_rc = 0;
	const auto &g_cancel = host_.global_cancel_flag();

	std::thread t_target([&]() {
		int rc = pri->bind_thread();
		if (rc != 0) {
			target_rc = rc;
			return;
		}
		uint32_t last_n = 0u;
		rc = prefill_chunks_slot0(pri, cfg, chunk, ctx.prompt_ids, ctx.pos, ctx.target_end,
		                          0u, cfg.n_layers, last_n, ctx.req_cancel, g_cancel);
		if (rc != 0) {
			target_rc = rc;
			return;
		}
		if (ctx.is_last_chunk && ctx.logits_out)
			rc = pri->final_norm_and_lm_head(last_n, true, ctx.logits_out->data());
		if (rc == 0)
			rc = pri->sync();
		target_rc = rc;
	});

	std::thread t_draft([&]() {
		int rc = sec->bind_thread();
		if (rc != 0) {
			draft_rc = rc;
			return;
		}
		uint32_t last_n = 0u;
		rc = prefill_chunks_slot0(sec, draft_cfg, chunk, ctx.prompt_ids, ctx.pos,
		                          ctx.target_end, 0u, draft_cfg.n_layers, last_n,
		                          ctx.req_cancel, g_cancel);
		if (rc != 0) {
			draft_rc = rc;
			return;
		}
		draft_rc = sec->sync();
	});

	t_target.join();
	t_draft.join();

	const bool req_canc = (ctx.req_cancel && ctx.req_cancel->load(std::memory_order_relaxed)) ||
	                      g_cancel.load(std::memory_order_acquire);
	if (req_canc || target_rc == -ECANCELED || draft_rc == -ECANCELED) {
		if (ctx.cancelled_out)
			*ctx.cancelled_out = true;
		return 0;
	}
	if (target_rc != 0 || draft_rc != 0) {
		int rc = (target_rc != 0) ? target_rc : draft_rc;
		set_err(ctx.err,
		        "speculative parallel prefill failed (" + std::to_string(rc) + ")");
		return rc;
	}
	return 0;
}

int SingleTopologyRunner::run_prefill_chunk(const PrefillStepContext &ctx)
{
	if (ctx.use_spec_ext_solo)
		return run_spec_ext_solo_prefill(ctx);

	const ModelConfig &cfg = host_.config();
	const ModelConfig &draft_cfg = host_.draft_config();
	ComputeBackend *pri = host_.primary();
	ComputeBackend *sec = host_.secondary();

	int rc = pri->bind_thread();
	if (rc != 0) {
		set_err(ctx.err, "prefill primary bind_thread failed");
		return rc;
	}

	topology_detail::ScopedBackendScope p_scope(pri, ctx.scope_plan, ctx.scope_cap);
	if (cfg.needs_ple_tokens() && !ctx.skip_ple)
		rc = pri->set_ple_tokens_slot(ctx.slot_id, ctx.prompt_ids + ctx.pos, ctx.pos,
		                              ctx.n_tokens);
	if (rc == 0)
		rc = pri->embed_tokens(ctx.prompt_ids + ctx.pos, ctx.n_tokens);
	if (rc == 0 && ctx.vision)
		rc = topology_detail::vision_stage_chunk(pri, *ctx.vision, ctx.pos, ctx.n_tokens,
		                                         /*inject=*/true);
	if (rc == 0)
		rc = pri->run_layer_range_slot(0u, cfg.n_layers, ctx.slot_id, ctx.pos,
		                               ctx.n_tokens);
	if (rc == 0 && ctx.is_last_chunk && ctx.logits_out && ctx.compact_rows_out &&
	    ctx.used_compact_out) {
		rc = topology_detail::call_lm_head(pri, ctx.n_tokens, true, ctx.compact_topk,
		                                   *ctx.logits_out, cfg.vocab_size,
		                                   *ctx.compact_rows_out, *ctx.used_compact_out);
	}

	if (mode_ == ExecMode::Speculative) {
		if (rc == 0 && ctx.speculative_eligible && ctx.slot_id == 0u && ctx.is_mtp) {
			rc = run_mtp_prefill_chunk(ctx);
		} else if (rc == 0 && ctx.speculative_eligible && ctx.slot_id == 0u &&
		           ctx.is_external && sec) {
			rc = pri->sync();
			if (rc == 0)
				rc = sec->bind_thread();
			if (rc == 0 && draft_cfg.needs_ple_tokens())
				rc = sec->set_ple_tokens_slot(0u, ctx.prompt_ids + ctx.pos, ctx.pos,
				                              ctx.n_tokens);
			if (rc == 0)
				rc = sec->embed_tokens(ctx.prompt_ids + ctx.pos, ctx.n_tokens);
			if (rc == 0)
				rc = sec->run_layer_range_slot(0u, draft_cfg.n_layers, 0u, ctx.pos,
				                               ctx.n_tokens);
			if (rc == 0)
				rc = sec->sync();
		} else if (rc == 0) {
			rc = pri->sync();
			if (rc == 0 && ctx.sidecar_taps && host_.spec_drafter()) {
				const int trc = host_.spec_drafter()->commit_prefill_taps(
					*pri, ctx.prompt_ids + ctx.pos, ctx.n_tokens);
				if (trc != 0) {
					CINDER_LOG_WARN("scheduler",
					                "sidecar tap commit failed "
					                "during prefill (%d); "
					                "decoding this request without "
					                "speculation",
					                trc);
					if (ctx.sidecar_taps_failed_out)
						*ctx.sidecar_taps_failed_out = true;
				}
			}
		}
	} else {
		if (rc == 0)
			rc = pri->sync();
	}
	return rc;
}

int SingleTopologyRunner::run_decode_batch(const DecodeStepContext &ctx)
{
	const ModelConfig &cfg = host_.config();
	ComputeBackend *pri = host_.primary();
	int rc = pri->bind_thread();
	if (rc != 0) {
		set_err(ctx.err, "decode backend bind_thread failed");
		return rc;
	}
	topology_detail::ScopedBackendScope p_scope(ctx.any_scope ? pri : nullptr, ctx.scope_plans,
	                                            ctx.scope_caps, ctx.n_items);
	rc = set_batched_ple(cfg, pri, ctx);
	if (rc == 0)
		rc = pri->embed_tokens(ctx.tokens, ctx.n_items);
	if (rc == 0)
		rc = pri->run_layer_range_batched(0u, cfg.n_layers, ctx.items, ctx.n_items);
	if (rc == 0 && ctx.logits_out && ctx.compact_rows_out && ctx.used_compact_out) {
		rc = topology_detail::call_lm_head(
			pri, ctx.n_items, false, ctx.compact_topk, *ctx.logits_out,
			static_cast<size_t>(ctx.n_items) * cfg.vocab_size, *ctx.compact_rows_out,
			*ctx.used_compact_out);
	}
	if (rc == 0)
		rc = pri->sync();
	return rc;
}

int SingleTopologyRunner::run_embed_chunk(const EmbedStepContext &ctx)
{
	constexpr uint32_t kSlot = 0u;
	const ModelConfig &cfg = host_.config();
	ComputeBackend *pri = host_.primary();
	int rc = pri->bind_thread();
	if (rc != 0) {
		set_err(ctx.err, "embedding backend bind_thread failed");
		return rc;
	}
	if (cfg.needs_ple_tokens())
		rc = pri->set_ple_tokens_slot(kSlot, ctx.ids, ctx.pos, ctx.n_tokens);
	if (rc == 0) {
		if (ctx.token_type_ids != nullptr || cfg.is_bidirectional())
			rc = pri->embed_tokens_with_types(ctx.ids, ctx.token_type_ids,
			                                  ctx.n_tokens);
		else
			rc = pri->embed_tokens(ctx.ids, ctx.n_tokens);
	}
	if (rc == 0)
		rc = pri->run_layer_range_slot(0u, cfg.n_layers, kSlot, ctx.pos, ctx.n_tokens);
	if (rc == 0 && ctx.hidden_out) {
		rc = pri->bind_thread();
		if (rc == 0)
			rc = pri->extract_last_hidden(ctx.n_tokens, ctx.hidden_out);
	}
	if (rc == 0)
		rc = pri->sync();
	return rc;
}

int SingleTopologyRunner::run_teacher_forced_step(const TeacherForcedStepContext &ctx)
{
	constexpr uint32_t kSlot = 0u;
	const ModelConfig &cfg = host_.config();
	ComputeBackend *pri = host_.primary();
	const bool skip_ple = (ctx.scope_plan != nullptr && ctx.scope_plan->disable_lookup);
	int rc = pri->bind_thread();
	if (rc != 0) {
		set_err(ctx.err, "score_sequence backend bind_thread failed");
		return rc;
	}
	scope::ScopeStepCapture primary_cap;
	const bool want_cap = (ctx.scope_plan != nullptr && ctx.capture_out != nullptr);
	topology_detail::ScopedBackendScope p_scope(ctx.scope_plan ? pri : nullptr, ctx.scope_plan,
	                                            want_cap ? &primary_cap : nullptr);
	if (cfg.needs_ple_tokens() && !skip_ple)
		rc = pri->set_ple_tokens_slot(kSlot, ctx.ids, ctx.pos, ctx.n_tokens);
	if (rc == 0)
		rc = pri->embed_tokens(ctx.ids, ctx.n_tokens);
	if (rc == 0)
		rc = pri->run_layer_range_slot(0u, cfg.n_layers, kSlot, ctx.pos, ctx.n_tokens);
	if (rc == 0 && ctx.logits_out) {
		rc = pri->bind_thread();
		if (rc == 0)
			rc = pri->final_norm_and_lm_head(ctx.n_tokens, ctx.last_token_only,
			                                 ctx.logits_out);
	}
	if (rc == 0)
		rc = pri->sync();
	if (rc == 0 && want_cap)
		*ctx.capture_out = std::move(primary_cap);
	return rc;
}

/* ---------------- LayerSplitTopologyRunner ---------------- */

LayerSplitTopologyRunner::LayerSplitTopologyRunner(TopologyHost &host) : TopologyRunner(host)
{
	const EngineOptions &opts = host_.options();
	ls_pipe_stats_.enabled = (opts.mode == ExecMode::LayerSplit && opts.layer_split_pipeline &&
	                          !host_.config().is_inkling2() && host_.ring() != nullptr &&
	                          host_.shared_buf() != nullptr);
	publish_ls_pipe_stats();
}

LayerSplitTopologyRunner::~LayerSplitTopologyRunner()
{
	stop_ls_worker();
}

KvHolderSet LayerSplitTopologyRunner::kv_holders() const
{
	return resolve_kv_holders(ExecMode::LayerSplit, host_.options().draft_mode, host_.primary(),
	                          host_.secondary());
}

ComputeBackend *LayerSplitTopologyRunner::head_backend_for_step(bool /*is_prefill*/) const
{
	const ModelConfig &cfg = host_.config();
	const auto &segs = host_.inkling2_segments();
	if (cfg.is_inkling2() && !segs.empty())
		return (segs.back().owner_gpu == 0u) ? host_.primary() : host_.secondary();
	return host_.secondary();
}

Slot0EvalTarget
LayerSplitTopologyRunner::resolve_slot0_eval_target(bool /*use_decode_backend*/) const
{
	ComputeBackend *const sec = host_.secondary();
	const bool dual_kv = (sec != nullptr && sec != host_.primary());
	return Slot0EvalTarget{host_.primary(), dual_kv ? sec : nullptr, dual_kv};
}

void LayerSplitTopologyRunner::lora_targets(bool /*is_eval_utility*/, bool /*use_decode_backend*/,
                                            bool &include_primary, bool &include_secondary) const
{
	include_primary = true;
	include_secondary = true;
}

void LayerSplitTopologyRunner::publish_ls_pipe_stats()
{
	host_.publish_ls_pipe_stats(ls_pipe_stats_);
}

void LayerSplitTopologyRunner::ensure_ls_worker()
{
	if (ls_started_ || !host_.primary())
		return;
	ls_stop_ = false;
	ls_req_gen_ = 0u;
	ls_done_gen_ = 0u;
	ls_thread_ = std::thread([this]() {
		uint64_t seen = 0u;
		for (;;) {
			{
				std::unique_lock<std::mutex> lk(ls_mu_);
				ls_cv_req_.wait(lk,
				                [&]() { return ls_stop_ || ls_req_gen_ != seen; });
				if (ls_stop_)
					return;
				seen = ls_req_gen_;
			}
			ls_worker_run_job();
			{
				std::lock_guard<std::mutex> lk(ls_mu_);
				ls_done_gen_ = seen;
			}
			ls_cv_done_.notify_all();
		}
	});
	ls_started_ = true;
}

void LayerSplitTopologyRunner::stop_ls_worker()
{
	if (!ls_started_)
		return;
	ls_job_.cancel.store(true, std::memory_order_release);
	{
		std::lock_guard<std::mutex> lk(ls_mu_);
		ls_stop_ = true;
	}
	ls_cv_req_.notify_all();
	if (ls_thread_.joinable())
		ls_thread_.join();
	ls_started_ = false;
}

void LayerSplitTopologyRunner::ls_worker_run_job()
{
	ComputeBackend *pri = host_.primary();
	const ModelConfig &cfg = host_.config();
	const EngineOptions &opts = host_.options();
	const uint32_t n = static_cast<uint32_t>(ls_job_.items.size());
	const size_t elem_bytes = opts.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t payload = static_cast<size_t>(n) * cfg.residual_dim() * elem_bytes;
	const uint32_t dir = (pri->kind() == BackendKind::Metal) ? MACRDNA_METAL_DIR_METAL_TO_R9700
	                                                         : MACRDNA_METAL_DIR_R9700_TO_METAL;

	ls_job_.rc = 0;
	ls_job_.snapshot_taken = false;
	ls_job_.handoff_us = 0.0;
	ls_job_.handoff_count = 0u;

	int rc = pri->bind_thread();
	if (rc == 0 && ls_job_.snapshot_recurrent_first) {
		rc = pri->snapshot_recurrent_state();
		if (rc == 0)
			ls_job_.snapshot_taken = true;
	}
	if (rc == 0 && cfg.needs_ple_tokens())
		rc = pri->set_ple_tokens_batched(ls_job_.items.data(), ls_job_.toks.data(), n);
	if (rc == 0)
		rc = pri->embed_tokens(ls_job_.toks.data(), n);
	if (rc == 0)
		rc = pri->run_layer_range_batched(0u, host_.resolved_split_layer(),
		                                  ls_job_.items.data(), n);
	if (rc == 0)
		rc = pri->sync();
	if (rc != 0) {
		ls_job_.rc = rc;
		return;
	}

	const auto th0 = SteadyClock::now();
	macrdna_metal_ring_slot wslot{};
	rc = ring_acquire_write_cancelable(host_.ring(), ls_job_.cancel, &wslot);
	if (rc == 0 && payload > wslot.capacity)
		rc = -EINVAL;
	if (rc == 0)
		rc = pri->write_hidden_to_shared(host_.shared_buf(), wslot.byte_offset, n,
		                                 opts.wire_f32);
	if (rc == 0)
		rc = pri->sync();
	if (rc == 0)
		rc = macrdna_metal_ring_publish(host_.ring(), wslot.slot_index, payload, dir,
		                                ls_job_.seq_tag);
	const auto th1 = SteadyClock::now();

	ls_job_.rc = rc;
	if (rc == 0) {
		ls_job_.handoff_us = elapsed_us(th0, th1);
		ls_job_.handoff_count = 1u;
	}
}

void LayerSplitTopologyRunner::dispatch_ls_primary(const BatchItem *items, const int32_t *toks,
                                                   uint32_t n_tokens, uint32_t seq_tag,
                                                   bool snapshot_recurrent_first)
{
	ensure_ls_worker();
	ls_job_.items.assign(items, items + n_tokens);
	ls_job_.toks.assign(toks, toks + n_tokens);
	ls_job_.seq_tag = seq_tag;
	ls_job_.snapshot_recurrent_first = snapshot_recurrent_first;
	ls_job_.snapshot_taken = false;
	ls_job_.cancel.store(false, std::memory_order_relaxed);
	ls_job_.rc = 0;
	ls_job_.handoff_us = 0.0;
	ls_job_.handoff_count = 0u;
	{
		std::lock_guard<std::mutex> lk(ls_mu_);
		ls_req_gen_++;
	}
	ls_cv_req_.notify_one();
}

int LayerSplitTopologyRunner::wait_ls_worker()
{
	if (!ls_started_)
		return 0;
	std::unique_lock<std::mutex> lk(ls_mu_);
	ls_cv_done_.wait(lk, [&]() { return ls_done_gen_ == ls_req_gen_; });
	return ls_job_.rc;
}

bool LayerSplitTopologyRunner::can_layer_split_microbatch(uint32_t b, bool any_dec_scope) const
{
	const EngineOptions &opts = host_.options();
	return opts.layer_split_pipeline && b >= 2u && !host_.config().is_inkling2() &&
	       !any_dec_scope && !opts.dump_logits && host_.ring() != nullptr &&
	       host_.shared_buf() != nullptr;
}

bool LayerSplitTopologyRunner::layer_split_solo_spec_arch_ok(uint32_t slot_id,
                                                             bool &primary_has_rec_or_ple) const
{
	primary_has_rec_or_ple = false;
	const EngineOptions &opts = host_.options();
	const ModelConfig &cfg = host_.config();
	if (!opts.layer_split_pipeline || cfg.is_inkling2() || cfg.has_kv_sharing() ||
	    !host_.ring() || !host_.shared_buf())
		return false;

	const uint32_t split = std::min(host_.resolved_split_layer(), cfg.n_layers);
	for (uint32_t l = 0u; l < split; ++l) {
		if (cfg.is_swa_layer(l))
			return false;
		const LayerKind k = cfg.layer_kind(l);
		if (k == LayerKind::DsaMla)
			return false;
		if (layer_kind_is_recurrent_topo(k))
			primary_has_rec_or_ple = true;
	}
	if (cfg.has_ple())
		primary_has_rec_or_ple = true;
	if (primary_has_rec_or_ple && slot_id != 0u)
		return false;
	return true;
}

int LayerSplitTopologyRunner::settle_solo_spec_rollback(uint32_t slot_id, uint32_t keep_blocks,
                                                        bool has_rec_snap, bool drain_ring,
                                                        bool reset_ring, std::string *err)
{
	macrdna_metal_ring_t *ring = host_.ring();
	if (ring) {
		if (drain_ring) {
			macrdna_metal_ring_slot rslot{};
			if (macrdna_metal_ring_acquire_read(ring, 0ULL, &rslot) == 0)
				(void)macrdna_metal_ring_release_read(ring, rslot.slot_index);
			else
				(void)macrdna_metal_ring_reset(ring);
		} else if (reset_ring) {
			(void)macrdna_metal_ring_reset(ring);
		}
	}
	int rb_rc = 0;
	if (ComputeBackend *pri = host_.primary()) {
		const int brc = pri->bind_thread();
		if (brc != 0) {
			rb_rc = brc;
		} else {
			if (reset_ring)
				(void)pri->sync();
			pri->truncate_slot_kv_blocks(slot_id, keep_blocks);
			if (has_rec_snap)
				rb_rc = pri->rollback_recurrent_state();
		}
	}
	ls_pipe_stats_.solo_rollbacks++;
	if (rb_rc != 0) {
		set_err(err, "layer-split solo lookahead recurrent rollback failed (" +
		                     std::to_string(rb_rc) + ")");
	}
	return rb_rc;
}

int LayerSplitTopologyRunner::discard_lookahead(std::string *err)
{
	if (!solo_spec_.buffered)
		return 0;
	(void)wait_ls_worker();
	const uint32_t sid = solo_spec_.slot_id;
	const uint32_t keep_blks = solo_spec_.prev_kv_blocks;
	const bool has_snap = solo_spec_.has_rec_snap;
	solo_spec_.buffered = false;
	solo_spec_.has_rec_snap = false;
	solo_spec_.draft_tok = -1;
	const int rb_rc = settle_solo_spec_rollback(sid, keep_blks, has_snap,
	                                            /*drain_ring=*/true, /*reset_ring=*/false, err);
	publish_ls_pipe_stats();
	return rb_rc;
}

int LayerSplitTopologyRunner::discard_lookahead_or_abort_owner(const uint32_t *caller_slots,
                                                               size_t n_caller_slots,
                                                               std::string *err)
{
	if (!solo_spec_.buffered)
		return 0;
	const uint32_t spec_sid = solo_spec_.slot_id;
	const int rb_rc = discard_lookahead(err);
	if (rb_rc != 0) {
		bool caller_owns = false;
		for (size_t i = 0u; i < n_caller_slots; ++i) {
			if (caller_slots[i] == spec_sid) {
				caller_owns = true;
				break;
			}
		}
		if (!caller_owns) {
			host_.abort_slot_from_topology(
				spec_sid, rb_rc,
				(err && !err->empty())
					? *err
					: "layer-split solo lookahead recurrent rollback failed");
		}
	}
	return rb_rc;
}

void LayerSplitTopologyRunner::on_slot_reset(uint32_t slot_id)
{
	if (solo_spec_.slot_id == slot_id) {
		solo_spec_.miss_streak = 0u;
		solo_spec_.cooldown_steps = 0u;
	}
}

int LayerSplitTopologyRunner::discard_lookahead_for_finish(uint32_t slot_id, std::string *err)
{
	int rb_rc = 0;
	if (solo_spec_.buffered && solo_spec_.slot_id == slot_id) {
		rb_rc = discard_lookahead(err);
		if (rb_rc != 0) {
			host_.sync_backends();
			if (host_.ring())
				(void)macrdna_metal_ring_reset(host_.ring());
		}
	}
	on_slot_reset(slot_id);
	return rb_rc;
}

bool LayerSplitTopologyRunner::discard_lookahead_for_checkpoint(uint32_t slot_id)
{
	const uint32_t spec_sid = solo_spec_.slot_id;
	if (discard_lookahead() == 0)
		return true;
	host_.sync_backends();
	if (host_.ring())
		(void)macrdna_metal_ring_reset(host_.ring());
	if (ComputeBackend *pri = host_.primary(); pri && pri->bind_thread() == 0) {
		pri->reset_slot(spec_sid);
		if (slot_id != spec_sid)
			pri->reset_slot(slot_id);
	}
	if (ComputeBackend *sec = host_.secondary(); sec && sec->bind_thread() == 0) {
		sec->reset_slot(spec_sid);
		if (slot_id != spec_sid)
			sec->reset_slot(slot_id);
	}
	return false;
}

int LayerSplitTopologyRunner::prepare_decode_step(const std::vector<uint32_t> &dec_slots,
                                                  const BatchItem *items, const int32_t *tokens,
                                                  std::string *err)
{
	if (!solo_spec_.buffered)
		return 0;
	uint64_t task_id = 0u;
	uint64_t lora_sig = 0u;
	uint32_t rem = 0u;
	bool exact_hit = false;
	if (dec_slots.size() == 1u && dec_slots[0] == solo_spec_.slot_id &&
	    host_.query_slot_lookahead_info(dec_slots[0], task_id, lora_sig, rem)) {
		exact_hit = (items[0].pos == solo_spec_.draft_pos &&
		             tokens[0] == solo_spec_.draft_tok && lora_sig == solo_spec_.lora_sig);
	}
	if (!exact_hit)
		return discard_lookahead_or_abort_owner(dec_slots.data(), dec_slots.size(), err);
	return 0;
}

int LayerSplitTopologyRunner::settle_lookahead_after_decode(uint32_t slot_id, int32_t next_tok,
                                                            bool will_stop, std::string *err)
{
	if (!solo_spec_.buffered || solo_spec_.slot_id != slot_id)
		return 0;
	if (!will_stop && next_tok == solo_spec_.draft_tok) {
		solo_spec_.miss_streak = 0u;
		ls_pipe_stats_.solo_hits++;
		publish_ls_pipe_stats();
		return 0;
	}
	const int rb_rc = discard_lookahead(err);
	if (rb_rc != 0)
		return rb_rc;
	if (!will_stop) {
		ls_pipe_stats_.solo_misses++;
		solo_spec_.miss_streak++;
		if (solo_spec_.miss_streak >= 2u) {
			const uint32_t shift = std::min<uint32_t>(3u, solo_spec_.miss_streak - 1u);
			solo_spec_.cooldown_steps = std::min<uint32_t>(8u, 1u << shift);
		}
		publish_ls_pipe_stats();
	}
	return 0;
}

void LayerSplitTopologyRunner::shutdown_workers_and_rings()
{
	if (discard_lookahead() != 0) {
		host_.sync_backends();
		if (host_.ring())
			(void)macrdna_metal_ring_reset(host_.ring());
		if (ComputeBackend *pri = host_.primary(); pri && pri->bind_thread() == 0)
			pri->reset_state();
		if (ComputeBackend *sec = host_.secondary(); sec && sec->bind_thread() == 0)
			sec->reset_state();
	}
	ls_job_.cancel.store(true, std::memory_order_release);
	stop_ls_worker();
}

int LayerSplitTopologyRunner::run_layer_split_handoff_between(
	ComputeBackend *src, ComputeBackend *dst, uint32_t n_tokens, size_t payload_bytes,
	uint32_t seq_tag, double &handoff_us, uint64_t &handoff_count, std::string *err)
{
	const uint32_t dir = (src->kind() == BackendKind::Metal) ? MACRDNA_METAL_DIR_METAL_TO_R9700
	                                                         : MACRDNA_METAL_DIR_R9700_TO_METAL;

	const auto th0 = SteadyClock::now();
	struct macrdna_metal_ring_slot wslot{};
	int rc = macrdna_metal_ring_acquire_write(host_.ring(), UINT64_MAX, &wslot);
	if (rc == 0 && payload_bytes > wslot.capacity)
		rc = -EINVAL;
	if (rc == 0)
		rc = src->write_hidden_to_shared(host_.shared_buf(), wslot.byte_offset, n_tokens,
		                                 host_.options().wire_f32);
	if (rc == 0)
		rc = src->sync();
	if (rc == 0) {
		const size_t sync_bytes = host_.config().is_inkling2() ? 0u : payload_bytes;
		rc = macrdna_metal_ring_publish(host_.ring(), wslot.slot_index, sync_bytes, dir,
		                                seq_tag);
	}
	struct macrdna_metal_ring_slot rslot{};
	if (rc == 0)
		rc = macrdna_metal_ring_acquire_read(host_.ring(), UINT64_MAX, &rslot);
	if (rc == 0)
		rc = dst->bind_thread();
	if (rc == 0)
		rc = dst->read_hidden_from_shared(host_.shared_buf(), rslot.byte_offset, n_tokens,
		                                  host_.options().wire_f32);
	if (rc == 0)
		rc = macrdna_metal_ring_release_read(host_.ring(), rslot.slot_index);
	const auto th1 = SteadyClock::now();

	if (rc != 0) {
		host_.sync_backends();
		(void)macrdna_metal_ring_reset(host_.ring());
		set_err(err,
		        "batched layer-split ring handoff failed (" + std::to_string(rc) + ")");
		return rc;
	}
	handoff_us += elapsed_us(th0, th1);
	handoff_count++;
	return 0;
}

int LayerSplitTopologyRunner::run_layer_split_handoff(uint32_t n_tokens, uint32_t seq_tag,
                                                      double &handoff_us, uint64_t &handoff_count,
                                                      std::string *err)
{
	const EngineOptions &opts = host_.options();
	const ModelConfig &cfg = host_.config();
	const size_t elem_bytes = opts.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t n_bytes = static_cast<size_t>(n_tokens) * cfg.residual_dim() * elem_bytes;
	return run_layer_split_handoff_between(host_.primary(), host_.secondary(), n_tokens,
	                                       n_bytes, seq_tag, handoff_us, handoff_count, err);
}

int LayerSplitTopologyRunner::run_inkling2_layer_split_step(
	const BatchItem *items, uint32_t slot_id, uint32_t pos, uint32_t n_tokens,
	const int32_t *token_ids, bool compute_logits, bool last_token_only, uint32_t seq_tag,
	const std::vector<uint32_t> &stat_slots, std::string *err, float *hidden_out,
	uint32_t compact_topk, bool *out_used_compact, std::vector<float> *logits_dst,
	std::vector<CompactLogitRow> *compact_dst)
{
	const auto &segs = host_.inkling2_segments();
	if (segs.empty()) {
		set_err(err, "inkling2 layer-split segments are empty");
		return -EINVAL;
	}
	ComputeBackend *pri = host_.primary();
	ComputeBackend *sec = host_.secondary();
	const ModelConfig &cfg = host_.config();
	const bool wire_f32 = host_.options().wire_f32;

	int rc = pri->embed_tokens(token_ids, n_tokens);
	if (rc != 0)
		return rc;

	double h_us = 0.0;
	uint64_t h_cnt = 0u;

	for (size_t s = 0u; s < segs.size(); s++) {
		const Inkling2VisitSegment &seg = segs[s];
		ComputeBackend *owner = (seg.owner_gpu == 0u) ? pri : sec;
		rc = owner->bind_thread();
		if (rc == 0) {
			rc = items ? owner->run_layer_range_batched(seg.visit_start, seg.visit_end,
			                                            items, n_tokens)
			           : owner->run_layer_range_slot(seg.visit_start, seg.visit_end,
			                                         slot_id, pos, n_tokens);
		}
		if (rc != 0)
			return rc;

		if (s + 1u < segs.size()) {
			ComputeBackend *next_owner = (segs[s + 1u].owner_gpu == 0u) ? pri : sec;
			const size_t payload_bytes =
				topology_detail::inkling2_boundary_payload_bytes(
					cfg, seg.visit_end, n_tokens, wire_f32);
			rc = run_layer_split_handoff_between(
				owner, next_owner, n_tokens, payload_bytes,
				seq_tag + static_cast<uint32_t>(s), h_us, h_cnt, err);
			if (rc != 0)
				return rc;
		}
	}

	for (uint32_t sid : stat_slots)
		host_.add_slot_handoff_stats(sid, h_us, h_cnt);

	ComputeBackend *final_owner = (segs.back().owner_gpu == 0u) ? pri : sec;
	rc = final_owner->bind_thread();
	if (rc == 0 && hidden_out) {
		rc = final_owner->extract_last_hidden(n_tokens, hidden_out);
	} else if (rc == 0 && compute_logits && logits_dst && compact_dst) {
		bool local_compact = false;
		const uint32_t out_tokens = last_token_only ? 1u : n_tokens;
		const size_t need_floats = static_cast<size_t>(out_tokens) * cfg.vocab_size;
		rc = topology_detail::call_lm_head(final_owner, n_tokens, last_token_only,
		                                   out_used_compact ? compact_topk : 0u,
		                                   *logits_dst, need_floats, *compact_dst,
		                                   local_compact);
		if (out_used_compact)
			*out_used_compact = local_compact;
	}
	if (rc == 0)
		rc = final_owner->sync();
	return rc;
}

int LayerSplitTopologyRunner::run_layer_split_solo_prefill(const PrefillStepContext &ctx)
{
	if (ctx.cancelled_out)
		*ctx.cancelled_out = false;
	if (const int rb_rc = discard_lookahead_or_abort_owner(&ctx.slot_id, 1u, ctx.err);
	    rb_rc != 0)
		return rb_rc;

	const ModelConfig &cfg = host_.config();
	const EngineOptions &opts = host_.options();
	ComputeBackend *pri = host_.primary();
	ComputeBackend *sec = host_.secondary();
	if (ctx.logits_out && ctx.logits_out->size() < cfg.vocab_size)
		ctx.logits_out->resize(cfg.vocab_size);

	scope::ScopeStepCapture cap_primary;
	scope::ScopeStepCapture cap_secondary;
	const bool do_scope_cap =
		(ctx.scope_plan != nullptr && ctx.scope_cap != nullptr && ctx.is_last_chunk);
	const bool is_ink2 = cfg.is_inkling2();
	const auto &segs = host_.inkling2_segments();
	const uint32_t v0_start = is_ink2 ? segs[0].visit_start : 0u;
	const uint32_t v0_end = is_ink2 ? segs[0].visit_end : host_.resolved_split_layer();
	const uint32_t v1_start = is_ink2 ? segs[1].visit_start : host_.resolved_split_layer();
	const uint32_t v1_end = is_ink2 ? segs[1].visit_end : cfg.n_layers;
	const uint32_t chunk = std::max<uint32_t>(1u, opts.prefill_chunk);
	const uint32_t seg_start = ctx.pos;
	const uint32_t seg_end = ctx.target_end;
	const uint32_t seg_len = seg_end - seg_start;
	const uint32_t n_chunks = (seg_len + chunk - 1u) / chunk;
	const size_t elem_bytes = opts.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t res_dim = cfg.residual_dim();
	const uint32_t dir = (pri->kind() == BackendKind::Metal) ? MACRDNA_METAL_DIR_METAL_TO_R9700
	                                                         : MACRDNA_METAL_DIR_R9700_TO_METAL;

	std::atomic<bool> failed{false};
	int prod_rc = 0;
	int cons_rc = 0;
	uint64_t prod_handoffs = 0u;
	std::vector<TimeInterval> prod_intervals;
	std::vector<TimeInterval> cons_intervals;
	prod_intervals.reserve(n_chunks);
	cons_intervals.reserve(n_chunks);

	auto cancelled_now = [&]() -> bool {
		return (ctx.req_cancel && ctx.req_cancel->load(std::memory_order_relaxed)) ||
		       host_.global_cancel_flag().load(std::memory_order_acquire);
	};

	std::thread producer([&]() {
		int rc = pri->bind_thread();
		if (rc != 0) {
			prod_rc = rc;
			failed.store(true, std::memory_order_release);
			return;
		}
		for (uint32_t c = 0u; c < n_chunks; c++) {
			if (failed.load(std::memory_order_acquire) || cancelled_now()) {
				if (cancelled_now()) {
					prod_rc = -ECANCELED;
					failed.store(true, std::memory_order_release);
				}
				return;
			}
			const uint32_t p = seg_start + c * chunk;
			const uint32_t n = std::min(chunk, seg_end - p);
			rc = 0;
			const bool cap_this = do_scope_cap && (c + 1u == n_chunks);
			const bool bind_this =
				cap_this || (ctx.scope_plan && ctx.scope_plan->has_intervention());
			topology_detail::ScopedBackendScope p_scope_guard(
				bind_this ? pri : nullptr, ctx.scope_plan,
				cap_this ? &cap_primary : nullptr);
			if (cfg.needs_ple_tokens() &&
			    !(ctx.scope_plan && ctx.scope_plan->disable_lookup))
				rc = pri->set_ple_tokens_slot(ctx.slot_id, ctx.prompt_ids + p, p,
				                              n);
			if (rc == 0)
				rc = pri->embed_tokens(ctx.prompt_ids + p, n);
			if (rc == 0)
				rc = pri->run_layer_range_slot(v0_start, v0_end, ctx.slot_id, p, n);
			if (rc == 0)
				rc = pri->sync();
			if (rc != 0) {
				prod_rc = rc;
				failed.store(true, std::memory_order_release);
				return;
			}

			struct macrdna_metal_ring_slot rslot{};
			rc = ring_acquire_write_cancelable(host_.ring(), failed, &rslot);
			if (rc != 0) {
				if (prod_rc == 0 && rc != -ECANCELED)
					prod_rc = rc;
				failed.store(true, std::memory_order_release);
				return;
			}

			const auto th0 = SteadyClock::now();
			const size_t payload =
				is_ink2 ? topology_detail::inkling2_boundary_payload_bytes(
						  cfg, v0_end, n, opts.wire_f32)
					: (static_cast<size_t>(n) * res_dim * elem_bytes);
			if (payload > rslot.capacity)
				rc = -EINVAL;
			if (rc == 0)
				rc = pri->write_hidden_to_shared(
					host_.shared_buf(), rslot.byte_offset, n, opts.wire_f32);
			if (rc == 0)
				rc = pri->sync();
			if (rc == 0) {
				const uint64_t tag =
					(static_cast<uint64_t>(p) << 32) | static_cast<uint64_t>(n);
				const size_t sync_bytes = is_ink2 ? 0u : payload;
				rc = macrdna_metal_ring_publish(host_.ring(), rslot.slot_index,
				                                sync_bytes, dir, tag);
			}
			const auto th1 = SteadyClock::now();
			prod_intervals.emplace_back(th0, th1);
			prod_handoffs++;

			if (rc != 0) {
				prod_rc = rc;
				failed.store(true, std::memory_order_release);
				return;
			}
		}
	});

	std::thread consumer([&]() {
		int rc = sec->bind_thread();
		if (rc != 0) {
			cons_rc = rc;
			failed.store(true, std::memory_order_release);
			return;
		}
		for (uint32_t c = 0u; c < n_chunks; c++) {
			struct macrdna_metal_ring_slot rslot{};
			rc = ring_acquire_read_cancelable(host_.ring(), failed, &rslot);
			if (rc != 0) {
				if (cons_rc == 0 && rc != -ECANCELED)
					cons_rc = rc;
				failed.store(true, std::memory_order_release);
				return;
			}

			const uint32_t p = static_cast<uint32_t>(rslot.tag >> 32);
			const uint32_t n = static_cast<uint32_t>(rslot.tag & 0xFFFFFFFFULL);

			const auto th0 = SteadyClock::now();
			rc = sec->read_hidden_from_shared(host_.shared_buf(), rslot.byte_offset, n,
			                                  opts.wire_f32);
			if (rc == 0)
				rc = sec->sync();
			const auto th1 = SteadyClock::now();
			cons_intervals.emplace_back(th0, th1);

			int rel_rc =
				macrdna_metal_ring_release_read(host_.ring(), rslot.slot_index);
			if (rc == 0 && rel_rc != 0)
				rc = rel_rc;

			const bool cap_this = do_scope_cap && (c + 1u == n_chunks);
			const bool bind_this =
				cap_this || (ctx.scope_plan && ctx.scope_plan->has_intervention());
			topology_detail::ScopedBackendScope s_scope_guard(
				bind_this ? sec : nullptr, ctx.scope_plan,
				cap_this ? &cap_secondary : nullptr);
			if (rc == 0 && cfg.needs_ple_tokens() &&
			    !(ctx.scope_plan && ctx.scope_plan->disable_lookup))
				rc = sec->set_ple_tokens_slot(ctx.slot_id, ctx.prompt_ids + p, p,
				                              n);
			if (rc == 0)
				rc = sec->run_layer_range_slot(v1_start, v1_end, ctx.slot_id, p, n);
			if (rc == 0 && ctx.is_last_chunk && c + 1u == n_chunks && ctx.logits_out)
				rc = sec->final_norm_and_lm_head(n, true, ctx.logits_out->data());
			if (rc == 0)
				rc = sec->sync();
			if (rc != 0) {
				cons_rc = rc;
				failed.store(true, std::memory_order_release);
				return;
			}
		}
	});

	producer.join();
	consumer.join();
	if (do_scope_cap && !failed.load(std::memory_order_acquire) && prod_rc == 0 &&
	    cons_rc == 0) {
		topology_detail::merge_split_step_captures(cap_primary, cap_secondary, v0_start,
		                                           v0_end, v1_start, v1_end, cfg,
		                                           *ctx.scope_cap);
	}

	if (cancelled_now()) {
		host_.sync_backends();
		(void)macrdna_metal_ring_reset(host_.ring());
		if (ctx.cancelled_out)
			*ctx.cancelled_out = true;
		return 0;
	}
	if (failed.load(std::memory_order_acquire) || prod_rc != 0 || cons_rc != 0) {
		host_.sync_backends();
		(void)macrdna_metal_ring_reset(host_.ring());
		int rc = prod_rc != 0 ? prod_rc : (cons_rc != 0 ? cons_rc : -EIO);
		set_err(ctx.err,
		        "layer-split pipelined prefill failed (" + std::to_string(rc) + ")");
		return rc;
	}

	prod_intervals.insert(prod_intervals.end(), cons_intervals.begin(), cons_intervals.end());
	host_.add_slot_handoff_stats(ctx.slot_id, merged_intervals_us(std::move(prod_intervals)),
	                             prod_handoffs);
	return 0;
}

int LayerSplitTopologyRunner::run_layer_split_decode_solo(uint32_t sid, const BatchItem &item,
                                                          int32_t tok, const DecodeStepContext &ctx,
                                                          bool &launched_lookahead)
{
	launched_lookahead = false;
	uint64_t task_id = 0u;
	uint64_t lora_sig = 0u;
	uint32_t remaining = 0u;
	if (!host_.query_slot_lookahead_info(sid, task_id, lora_sig, remaining))
		return -EINVAL;
	if (solo_spec_.last_task_id != task_id) {
		solo_spec_.miss_streak = 0u;
		solo_spec_.cooldown_steps = 0u;
		solo_spec_.last_task_id = task_id;
	}

	const ModelConfig &cfg = host_.config();
	const EngineOptions &opts = host_.options();
	ComputeBackend *pri = host_.primary();
	ComputeBackend *sec = host_.secondary();
	const uint32_t V = cfg.vocab_size;
	double h_us_pri = 0.0;
	uint64_t h_cnt_pri = 0u;

	const bool hit_buffered = solo_spec_.buffered && solo_spec_.slot_id == sid &&
	                          solo_spec_.draft_pos == item.pos && solo_spec_.draft_tok == tok &&
	                          solo_spec_.lora_sig == lora_sig;
	if (hit_buffered) {
		solo_spec_.buffered = false;
		solo_spec_.has_rec_snap = false;
		h_us_pri = solo_spec_.pri_handoff_us;
		h_cnt_pri = 1u;
	} else {
		if (solo_spec_.buffered) {
			const int rb_rc = discard_lookahead_or_abort_owner(&sid, 1u, ctx.err);
			if (rb_rc != 0)
				return rb_rc;
		}
		dispatch_ls_primary(&item, &tok, 1u, item.pos, /*snapshot_recurrent_first=*/false);
		const int prc = wait_ls_worker();
		if (prc != 0) {
			host_.sync_backends();
			(void)macrdna_metal_ring_reset(host_.ring());
			set_err(ctx.err,
			        "layer-split solo primary failed (" + std::to_string(prc) + ")");
			return prc;
		}
		h_us_pri = ls_job_.handoff_us;
		h_cnt_pri = ls_job_.handoff_count;
	}

	bool launched = false;
	bool primary_has_rec_ple = false;
	int32_t draft_tok = -1;
	const uint32_t next_pos = item.pos + 1u;
	const uint32_t eff_ctx = host_.effective_kv_seq_limit();
	const bool can_spec = layer_split_solo_spec_arch_ok(sid, primary_has_rec_ple) &&
	                      remaining > 1u && next_pos < eff_ctx;
	if (can_spec) {
		if (solo_spec_.cooldown_steps > 0u) {
			solo_spec_.cooldown_steps--;
		} else {
			if (host_.propose_solo_lookahead_token(sid, V, draft_tok) &&
			    draft_tok >= 0 && static_cast<uint32_t>(draft_tok) < V) {
				const BatchItem next_item{sid, next_pos};
				if (pri->bind_thread() == 0 &&
				    pri->reserve_batch_kv_blocks(&next_item, 1u) == 0) {
					dispatch_ls_primary(&next_item, &draft_tok, 1u, next_pos,
					                    primary_has_rec_ple);
					launched = true;
					ls_pipe_stats_.solo_attempts++;
				}
			}
		}
	}

	const auto tr0 = SteadyClock::now();
	macrdna_metal_ring_slot rslot{};
	int rc = ring_acquire_read_cancelable(host_.ring(), ls_job_.cancel, &rslot);
	if (rc == 0)
		rc = sec->bind_thread();
	if (rc == 0)
		rc = sec->read_hidden_from_shared(host_.shared_buf(), rslot.byte_offset, 1u,
		                                  opts.wire_f32);
	if (rc == 0)
		rc = sec->sync();
	if (rc == 0)
		rc = macrdna_metal_ring_release_read(host_.ring(), rslot.slot_index);
	const auto tr1 = SteadyClock::now();

	if (rc == 0 && cfg.needs_ple_tokens())
		rc = sec->set_ple_tokens_batched(&item, &tok, 1u);
	if (rc == 0)
		rc = sec->run_layer_range_batched(host_.resolved_split_layer(), cfg.n_layers, &item,
		                                  1u);
	if (rc == 0 && ctx.logits_out && ctx.compact_rows_out && ctx.used_compact_out)
		rc = topology_detail::call_lm_head(sec, 1u, false, ctx.compact_topk,
		                                   *ctx.logits_out, static_cast<size_t>(V),
		                                   *ctx.compact_rows_out, *ctx.used_compact_out);
	if (rc == 0)
		rc = sec->sync();
	if (rc != 0 && launched)
		ls_job_.cancel.store(true, std::memory_order_release);

	int rb_rc = 0;
	if (launched) {
		const int spec_rc = wait_ls_worker();
		const uint32_t keep_blocks = KvBlockPool::blocks_for_tokens(next_pos);
		if (rc == 0 && spec_rc == 0) {
			solo_spec_.buffered = true;
			solo_spec_.slot_id = sid;
			solo_spec_.draft_pos = next_pos;
			solo_spec_.draft_tok = draft_tok;
			solo_spec_.prev_kv_blocks = keep_blocks;
			solo_spec_.has_rec_snap = ls_job_.snapshot_taken;
			solo_spec_.pri_handoff_us = ls_job_.handoff_us;
			solo_spec_.lora_sig = lora_sig;
			launched_lookahead = true;
		} else {
			rb_rc = settle_solo_spec_rollback(sid, keep_blocks, ls_job_.snapshot_taken,
			                                  /*drain_ring=*/(spec_rc == 0),
			                                  /*reset_ring=*/(spec_rc != 0), ctx.err);
		}
		publish_ls_pipe_stats();
	}

	if (rc != 0) {
		host_.sync_backends();
		(void)macrdna_metal_ring_reset(host_.ring());
		set_err(ctx.err, "layer-split solo secondary failed (" + std::to_string(rc) + ")");
		return rc;
	}
	if (rb_rc != 0) {
		host_.sync_backends();
		(void)macrdna_metal_ring_reset(host_.ring());
		return rb_rc;
	}
	host_.add_slot_handoff_stats(sid, h_us_pri + elapsed_us(tr0, tr1), h_cnt_pri);
	return 0;
}

int LayerSplitTopologyRunner::run_layer_split_decode_microbatch(const DecodeStepContext &ctx)
{
	if (const int rb_rc = discard_lookahead_or_abort_owner(ctx.slot_ids, ctx.n_items, ctx.err);
	    rb_rc != 0)
		return rb_rc;
	const ModelConfig &cfg = host_.config();
	const EngineOptions &opts = host_.options();
	ComputeBackend *sec = host_.secondary();
	const uint32_t V = cfg.vocab_size;
	const uint32_t B = ctx.n_items;
	const uint32_t B_a = (B + 1u) / 2u;
	const uint32_t B_b = B - B_a;

	dispatch_ls_primary(ctx.items, ctx.tokens, B_a, ctx.items[0].pos,
	                    /*snapshot_recurrent_first=*/false);
	int rc = wait_ls_worker();
	if (rc != 0) {
		host_.sync_backends();
		(void)macrdna_metal_ring_reset(host_.ring());
		set_err(ctx.err,
		        "layer-split microbatch primary(A) failed (" + std::to_string(rc) + ")");
		return rc;
	}
	const double h_us_a = ls_job_.handoff_us;
	const uint64_t h_cnt_a = ls_job_.handoff_count;

	dispatch_ls_primary(ctx.items + B_a, ctx.tokens + B_a, B_b, ctx.items[B_a].pos,
	                    /*snapshot_recurrent_first=*/false);

	auto run_secondary_micro = [&](const BatchItem *sub_items, const int32_t *sub_toks,
	                               uint32_t sub_n, uint32_t topk,
	                               std::vector<float> &logits_dst,
	                               std::vector<CompactLogitRow> &compact_dst,
	                               bool &used_compact, double &read_us) -> int {
		const auto tr0 = SteadyClock::now();
		macrdna_metal_ring_slot rslot{};
		int s_rc = ring_acquire_read_cancelable(host_.ring(), ls_job_.cancel, &rslot);
		if (s_rc == 0)
			s_rc = sec->bind_thread();
		if (s_rc == 0)
			s_rc = sec->read_hidden_from_shared(host_.shared_buf(), rslot.byte_offset,
			                                    sub_n, opts.wire_f32);
		if (s_rc == 0)
			s_rc = sec->sync();
		if (s_rc == 0)
			s_rc = macrdna_metal_ring_release_read(host_.ring(), rslot.slot_index);
		const auto tr1 = SteadyClock::now();
		read_us = elapsed_us(tr0, tr1);

		if (s_rc == 0 && cfg.needs_ple_tokens())
			s_rc = sec->set_ple_tokens_batched(sub_items, sub_toks, sub_n);
		if (s_rc == 0)
			s_rc = sec->run_layer_range_batched(host_.resolved_split_layer(),
			                                    cfg.n_layers, sub_items, sub_n);
		if (s_rc == 0)
			s_rc = topology_detail::call_lm_head(sec, sub_n, false, topk, logits_dst,
			                                     static_cast<size_t>(sub_n) * V,
			                                     compact_dst, used_compact);
		if (s_rc == 0)
			s_rc = sec->sync();
		return s_rc;
	};

	bool used_a = false;
	double read_ua = 0.0;
	const int rc_a = run_secondary_micro(ctx.items, ctx.tokens, B_a, ctx.compact_topk,
	                                     ls_mb_logits_a_, ls_mb_compact_a_, used_a, read_ua);
	if (rc_a != 0)
		ls_job_.cancel.store(true, std::memory_order_release);

	const int rc_b_pri = wait_ls_worker();
	if (rc_a != 0 || rc_b_pri != 0) {
		host_.sync_backends();
		(void)macrdna_metal_ring_reset(host_.ring());
		const int fail_rc = (rc_a != 0) ? rc_a : rc_b_pri;
		set_err(ctx.err,
		        "layer-split microbatch overlap failed (" + std::to_string(fail_rc) + ")");
		return fail_rc;
	}
	const double h_us_b = ls_job_.handoff_us;
	const uint64_t h_cnt_b = ls_job_.handoff_count;

	bool used_b = false;
	double read_ub = 0.0;
	const int rc_b = run_secondary_micro(ctx.items + B_a, ctx.tokens + B_a, B_b,
	                                     used_a ? ctx.compact_topk : 0u, ls_mb_logits_b_,
	                                     ls_mb_compact_b_, used_b, read_ub);
	if (rc_b != 0) {
		host_.sync_backends();
		(void)macrdna_metal_ring_reset(host_.ring());
		set_err(ctx.err, "layer-split microbatch secondary(B) failed (" +
		                         std::to_string(rc_b) + ")");
		return rc_b;
	}

	if (used_a && used_b) {
		*ctx.used_compact_out = true;
		ctx.compact_rows_out->resize(B);
		for (uint32_t i = 0u; i < B_a; ++i)
			(*ctx.compact_rows_out)[i] = ls_mb_compact_a_[i];
		for (uint32_t i = 0u; i < B_b; ++i)
			(*ctx.compact_rows_out)[B_a + i] = ls_mb_compact_b_[i];
	} else if (used_a != used_b) {
		set_err(ctx.err, "layer-split microbatch compact logit mode mismatch");
		return -EIO;
	} else {
		*ctx.used_compact_out = false;
		const size_t need = static_cast<size_t>(B) * V;
		if (ctx.logits_out->size() < need)
			ctx.logits_out->resize(need);
		std::memcpy(ctx.logits_out->data(), ls_mb_logits_a_.data(),
		            static_cast<size_t>(B_a) * V * sizeof(float));
		std::memcpy(ctx.logits_out->data() + static_cast<size_t>(B_a) * V,
		            ls_mb_logits_b_.data(), static_cast<size_t>(B_b) * V * sizeof(float));
	}

	for (uint32_t i = 0u; i < B_a; ++i)
		host_.add_slot_handoff_stats(ctx.slot_ids[i], h_us_a + read_ua, h_cnt_a);
	for (uint32_t i = 0u; i < B_b; ++i)
		host_.add_slot_handoff_stats(ctx.slot_ids[B_a + i], h_us_b + read_ub, h_cnt_b);
	ls_pipe_stats_.microbatch_steps++;
	publish_ls_pipe_stats();
	return 0;
}

int LayerSplitTopologyRunner::run_prefill_chunk(const PrefillStepContext &ctx)
{
	if (ctx.use_ls_solo_pipe)
		return run_layer_split_solo_prefill(ctx);

	const ModelConfig &cfg = host_.config();
	ComputeBackend *pri = host_.primary();
	ComputeBackend *sec = host_.secondary();
	int rc = pri->bind_thread();
	if (rc != 0) {
		set_err(ctx.err, "prefill primary bind_thread failed");
		return rc;
	}

	topology_detail::ScopedBackendScope p_scope(pri, ctx.scope_plan, ctx.scope_cap);
	topology_detail::ScopedBackendScope s_scope(sec, ctx.scope_plan, ctx.scope_cap);
	if (cfg.is_inkling2()) {
		return run_inkling2_layer_split_step(nullptr, ctx.slot_id, ctx.pos, ctx.n_tokens,
		                                     ctx.prompt_ids + ctx.pos, ctx.is_last_chunk,
		                                     true, ctx.pos, {ctx.slot_id}, ctx.err, nullptr,
		                                     ctx.compact_topk, ctx.used_compact_out,
		                                     ctx.logits_out, ctx.compact_rows_out);
	}
	if (cfg.needs_ple_tokens() && !ctx.skip_ple)
		rc = pri->set_ple_tokens_slot(ctx.slot_id, ctx.prompt_ids + ctx.pos, ctx.pos,
		                              ctx.n_tokens);
	if (rc == 0)
		rc = pri->embed_tokens(ctx.prompt_ids + ctx.pos, ctx.n_tokens);
	if (rc == 0 && ctx.vision)
		rc = topology_detail::vision_stage_chunk(pri, *ctx.vision, ctx.pos, ctx.n_tokens,
		                                         /*inject=*/true, 0u,
		                                         host_.resolved_split_layer());
	if (rc == 0)
		rc = pri->run_layer_range_slot(0u, host_.resolved_split_layer(), ctx.slot_id,
		                               ctx.pos, ctx.n_tokens);
	if (rc == 0) {
		double h_us = 0.0;
		uint64_t h_cnt = 0u;
		rc = run_layer_split_handoff(ctx.n_tokens, ctx.pos, h_us, h_cnt, ctx.err);
		if (rc == 0)
			host_.add_slot_handoff_stats(ctx.slot_id, h_us, h_cnt);
	}
	if (rc == 0 && cfg.needs_ple_tokens() && !ctx.skip_ple)
		rc = sec->set_ple_tokens_slot(ctx.slot_id, ctx.prompt_ids + ctx.pos, ctx.pos,
		                              ctx.n_tokens);
	if (rc == 0 && ctx.vision)
		rc = topology_detail::vision_stage_chunk(
			sec, *ctx.vision, ctx.pos, ctx.n_tokens,
			/*inject=*/false, host_.resolved_split_layer(), cfg.n_layers);
	if (rc == 0)
		rc = sec->run_layer_range_slot(host_.resolved_split_layer(), cfg.n_layers,
		                               ctx.slot_id, ctx.pos, ctx.n_tokens);
	if (rc == 0 && ctx.is_last_chunk && ctx.logits_out && ctx.compact_rows_out &&
	    ctx.used_compact_out)
		rc = topology_detail::call_lm_head(sec, ctx.n_tokens, true, ctx.compact_topk,
		                                   *ctx.logits_out, cfg.vocab_size,
		                                   *ctx.compact_rows_out, *ctx.used_compact_out);
	if (rc == 0)
		rc = sec->sync();
	return rc;
}

int LayerSplitTopologyRunner::run_decode_batch(const DecodeStepContext &ctx)
{
	const ModelConfig &cfg = host_.config();
	const EngineOptions &opts = host_.options();
	ComputeBackend *pri = host_.primary();
	ComputeBackend *sec = host_.secondary();

	if (solo_spec_.buffered && (ctx.n_items != 1u || ctx.any_scope || opts.dump_logits)) {
		const int rb_rc =
			discard_lookahead_or_abort_owner(ctx.slot_ids, ctx.n_items, ctx.err);
		if (rb_rc != 0)
			return rb_rc;
	}

	int rc = pri->bind_thread();
	if (rc != 0) {
		set_err(ctx.err, "decode backend bind_thread failed");
		return rc;
	}

	topology_detail::ScopedBackendScope p_scope(ctx.any_scope ? pri : nullptr, ctx.scope_plans,
	                                            ctx.scope_caps, ctx.n_items);
	topology_detail::ScopedBackendScope s_scope(ctx.any_scope ? sec : nullptr, ctx.scope_plans,
	                                            ctx.scope_caps, ctx.n_items);
	if (cfg.is_inkling2()) {
		std::vector<uint32_t> stat_slots(ctx.slot_ids, ctx.slot_ids + ctx.n_items);
		return run_inkling2_layer_split_step(
			ctx.items, 0u, 0u, ctx.n_items, ctx.tokens, true, false, ctx.items[0].pos,
			stat_slots, ctx.err, nullptr, ctx.compact_topk, ctx.used_compact_out,
			ctx.logits_out, ctx.compact_rows_out);
	}
	if (can_layer_split_microbatch(ctx.n_items, ctx.any_scope))
		return run_layer_split_decode_microbatch(ctx);
	if (ctx.n_items == 1u && opts.layer_split_pipeline && !ctx.any_scope && !opts.dump_logits &&
	    host_.ring() != nullptr && host_.shared_buf() != nullptr) {
		bool launched = false;
		rc = run_layer_split_decode_solo(ctx.slot_ids[0], ctx.items[0], ctx.tokens[0], ctx,
		                                 launched);
		if (ctx.solo_spec_launched_out)
			*ctx.solo_spec_launched_out = launched;
		return rc;
	}
	if (solo_spec_.buffered) {
		const int rb_rc =
			discard_lookahead_or_abort_owner(ctx.slot_ids, ctx.n_items, ctx.err);
		if (rb_rc != 0)
			return rb_rc;
	}

	rc = set_batched_ple(cfg, pri, ctx);
	if (rc == 0)
		rc = pri->embed_tokens(ctx.tokens, ctx.n_items);
	if (rc == 0)
		rc = pri->run_layer_range_batched(0u, host_.resolved_split_layer(), ctx.items,
		                                  ctx.n_items);
	if (rc == 0) {
		double h_us = 0.0;
		uint64_t h_cnt = 0u;
		rc = run_layer_split_handoff(ctx.n_items, ctx.items[0].pos, h_us, h_cnt, ctx.err);
		if (rc == 0) {
			for (uint32_t i = 0u; i < ctx.n_items; ++i)
				host_.add_slot_handoff_stats(ctx.slot_ids[i], h_us, h_cnt);
		}
	}
	if (rc == 0)
		rc = set_batched_ple(cfg, sec, ctx);
	if (rc == 0)
		rc = sec->run_layer_range_batched(host_.resolved_split_layer(), cfg.n_layers,
		                                  ctx.items, ctx.n_items);
	if (rc == 0 && ctx.logits_out && ctx.compact_rows_out && ctx.used_compact_out)
		rc = topology_detail::call_lm_head(
			sec, ctx.n_items, false, ctx.compact_topk, *ctx.logits_out,
			static_cast<size_t>(ctx.n_items) * cfg.vocab_size, *ctx.compact_rows_out,
			*ctx.used_compact_out);
	if (rc == 0)
		rc = sec->sync();
	return rc;
}

int LayerSplitTopologyRunner::run_embed_chunk(const EmbedStepContext &ctx)
{
	constexpr uint32_t kSlot = 0u;
	const ModelConfig &cfg = host_.config();
	ComputeBackend *pri = host_.primary();
	ComputeBackend *sec = host_.secondary();

	int rc = pri->bind_thread();
	if (rc != 0) {
		set_err(ctx.err, "embedding backend bind_thread failed");
		return rc;
	}
	if (cfg.is_inkling2()) {
		return run_inkling2_layer_split_step(nullptr, kSlot, ctx.pos, ctx.n_tokens, ctx.ids,
		                                     false, true, ctx.pos, {kSlot}, ctx.err,
		                                     ctx.hidden_out);
	}
	auto embed_on = [&](ComputeBackend *be) -> int {
		if (ctx.token_type_ids != nullptr || cfg.is_bidirectional())
			return be->embed_tokens_with_types(ctx.ids, ctx.token_type_ids,
			                                   ctx.n_tokens);
		return be->embed_tokens(ctx.ids, ctx.n_tokens);
	};

	double h_us = 0.0;
	uint64_t h_cnt = 0u;
	if (cfg.needs_ple_tokens())
		rc = pri->set_ple_tokens_slot(kSlot, ctx.ids, ctx.pos, ctx.n_tokens);
	if (rc == 0)
		rc = embed_on(pri);
	if (rc == 0)
		rc = pri->run_layer_range_slot(0u, host_.resolved_split_layer(), kSlot, ctx.pos,
		                               ctx.n_tokens);
	if (rc == 0)
		rc = run_layer_split_handoff(ctx.n_tokens, ctx.pos, h_us, h_cnt, ctx.err);
	if (rc == 0 && cfg.needs_ple_tokens())
		rc = sec->set_ple_tokens_slot(kSlot, ctx.ids, ctx.pos, ctx.n_tokens);
	if (rc == 0)
		rc = sec->run_layer_range_slot(host_.resolved_split_layer(), cfg.n_layers, kSlot,
		                               ctx.pos, ctx.n_tokens);
	if (rc == 0 && ctx.hidden_out) {
		rc = sec->bind_thread();
		if (rc == 0)
			rc = sec->extract_last_hidden(ctx.n_tokens, ctx.hidden_out);
	}
	if (rc == 0)
		rc = sec->sync();
	return rc;
}

int LayerSplitTopologyRunner::run_teacher_forced_step(const TeacherForcedStepContext &ctx)
{
	constexpr uint32_t kSlot = 0u;
	const ModelConfig &cfg = host_.config();
	ComputeBackend *pri = host_.primary();
	ComputeBackend *sec = host_.secondary();
	const bool skip_ple = (ctx.scope_plan != nullptr && ctx.scope_plan->disable_lookup);

	int rc = pri->bind_thread();
	if (rc != 0) {
		set_err(ctx.err, "score_sequence backend bind_thread failed");
		return rc;
	}
	scope::ScopeStepCapture primary_cap;
	scope::ScopeStepCapture secondary_cap;
	const bool want_cap = (ctx.scope_plan != nullptr && ctx.capture_out != nullptr);
	topology_detail::ScopedBackendScope p_scope(ctx.scope_plan ? pri : nullptr, ctx.scope_plan,
	                                            want_cap ? &primary_cap : nullptr);
	topology_detail::ScopedBackendScope s_scope(ctx.scope_plan ? sec : nullptr, ctx.scope_plan,
	                                            want_cap ? &secondary_cap : nullptr);

	if (cfg.is_inkling2()) {
		const uint32_t out_rows = ctx.last_token_only ? 1u : ctx.n_tokens;
		std::vector<float> tmp_logits;
		std::vector<CompactLogitRow> tmp_compact;
		if (ctx.logits_out)
			tmp_logits.resize(static_cast<size_t>(out_rows) * cfg.vocab_size);
		rc = run_inkling2_layer_split_step(nullptr, kSlot, ctx.pos, ctx.n_tokens, ctx.ids,
		                                   ctx.logits_out != nullptr, ctx.last_token_only,
		                                   ctx.pos, {kSlot}, ctx.err, nullptr, 0u, nullptr,
		                                   &tmp_logits, &tmp_compact);
		if (rc == 0 && ctx.logits_out) {
			std::memcpy(ctx.logits_out, tmp_logits.data(),
			            static_cast<size_t>(out_rows) * cfg.vocab_size * sizeof(float));
		}
		if (rc == 0 && want_cap) {
			const auto &segs = host_.inkling2_segments();
			if (segs.empty()) {
				topology_detail::merge_split_step_captures(
					primary_cap, secondary_cap, 0u,
					host_.resolved_split_layer(), host_.resolved_split_layer(),
					scope_depth_count(cfg), cfg, *ctx.capture_out);
			} else {
				*ctx.capture_out = primary_cap;
				for (const auto &seg : segs) {
					if (seg.owner_gpu != 1u)
						continue;
					scope::ScopeStepCapture next;
					topology_detail::merge_split_step_captures(
						*ctx.capture_out, secondary_cap, 0u, 0u,
						seg.visit_start, seg.visit_end, cfg, next);
					*ctx.capture_out = std::move(next);
				}
			}
		}
		return rc;
	}

	double h_us = 0.0;
	uint64_t h_cnt = 0u;
	if (cfg.needs_ple_tokens() && !skip_ple)
		rc = pri->set_ple_tokens_slot(kSlot, ctx.ids, ctx.pos, ctx.n_tokens);
	if (rc == 0)
		rc = pri->embed_tokens(ctx.ids, ctx.n_tokens);
	if (rc == 0)
		rc = pri->run_layer_range_slot(0u, host_.resolved_split_layer(), kSlot, ctx.pos,
		                               ctx.n_tokens);
	if (rc == 0)
		rc = run_layer_split_handoff(ctx.n_tokens, ctx.pos, h_us, h_cnt, ctx.err);
	if (rc == 0 && cfg.needs_ple_tokens() && !skip_ple)
		rc = sec->set_ple_tokens_slot(kSlot, ctx.ids, ctx.pos, ctx.n_tokens);
	if (rc == 0)
		rc = sec->run_layer_range_slot(host_.resolved_split_layer(), cfg.n_layers, kSlot,
		                               ctx.pos, ctx.n_tokens);
	if (rc == 0 && ctx.logits_out) {
		rc = sec->bind_thread();
		if (rc == 0)
			rc = sec->final_norm_and_lm_head(ctx.n_tokens, ctx.last_token_only,
			                                 ctx.logits_out);
	}
	if (rc == 0)
		rc = sec->sync();
	if (rc == 0 && want_cap) {
		if (sec) {
			topology_detail::merge_split_step_captures(
				primary_cap, secondary_cap, 0u, host_.resolved_split_layer(),
				host_.resolved_split_layer(), cfg.n_layers, cfg, *ctx.capture_out);
		} else {
			*ctx.capture_out = std::move(primary_cap);
		}
	}
	return rc;
}

/* ---------------- ExpertSplitTopologyRunner ---------------- */

ExpertSplitTopologyRunner::ExpertSplitTopologyRunner(TopologyHost &host) : TopologyRunner(host) {}

ExpertSplitTopologyRunner::~ExpertSplitTopologyRunner()
{
	stop_expert_worker();
}

KvHolderSet ExpertSplitTopologyRunner::kv_holders() const
{
	return resolve_kv_holders(ExecMode::ExpertSplit, host_.options().draft_mode,
	                          host_.primary(), host_.secondary());
}

ComputeBackend *ExpertSplitTopologyRunner::head_backend_for_step(bool /*is_prefill*/) const
{
	return host_.primary();
}

Slot0EvalTarget
ExpertSplitTopologyRunner::resolve_slot0_eval_target(bool /*use_decode_backend*/) const
{
	return Slot0EvalTarget{host_.primary(), nullptr, false};
}

void ExpertSplitTopologyRunner::lora_targets(bool /*is_eval_utility*/, bool /*use_decode_backend*/,
                                             bool &include_primary, bool &include_secondary) const
{
	include_primary = true;
	include_secondary = true;
}

void ExpertSplitTopologyRunner::ensure_expert_worker()
{
	if (ew_started_ || !host_.secondary())
		return;
	ew_stop_ = false;
	ew_req_gen_ = 0u;
	ew_done_gen_ = 0u;
	ew_thread_ = std::thread([this]() {
		ComputeBackend *bound_sec = nullptr;
		int brc = 0;
		uint64_t seen = 0u;
		for (;;) {
			uint32_t l = 0u;
			uint32_t n = 0u;
			{
				std::unique_lock<std::mutex> lk(ew_mu_);
				ew_cv_req_.wait(lk,
				                [&]() { return ew_stop_ || ew_req_gen_ != seen; });
				if (ew_stop_)
					return;
				seen = ew_req_gen_;
				l = ew_layer_;
				n = ew_n_tokens_;
			}
			ComputeBackend *sec = host_.secondary();
			int jrc = 0;
			if (!sec) {
				jrc = -EINVAL;
			} else {
				if (sec != bound_sec) {
					brc = sec->bind_thread();
					bound_sec = (brc == 0) ? sec : nullptr;
				}
				jrc = brc;
			}
			if (jrc == 0) {
				jrc = sec->run_moe_experts_from_shared(
					l, n, host_.shared_buf(), host_.expert_in_offset(),
					host_.expert_route_offset(), host_.expert_out_offset(),
					host_.options().wire_f32);
			}
			if (jrc == 0)
				jrc = sec->sync();
			{
				std::lock_guard<std::mutex> lk(ew_mu_);
				ew_rc_ = jrc;
				ew_done_gen_ = seen;
			}
			ew_cv_done_.notify_one();
		}
	});
	ew_started_ = true;
}

void ExpertSplitTopologyRunner::stop_expert_worker()
{
	if (!ew_started_)
		return;
	{
		std::lock_guard<std::mutex> lk(ew_mu_);
		ew_stop_ = true;
	}
	ew_cv_req_.notify_all();
	if (ew_thread_.joinable())
		ew_thread_.join();
	ew_started_ = false;
}

void ExpertSplitTopologyRunner::shutdown_workers_and_rings()
{
	stop_expert_worker();
}

int ExpertSplitTopologyRunner::run_expert_split_layers(const BatchItem *items, uint32_t slot_id,
                                                       uint32_t pos, uint32_t n_tokens,
                                                       const std::vector<uint32_t> &stat_slots,
                                                       std::string *err)
{
	ensure_expert_worker();
	const ModelConfig &cfg = host_.config();
	const EngineOptions &opts = host_.options();
	ComputeBackend *pri = host_.primary();
	ComputeBackend *sec = host_.secondary();
	macrdna_metal_buf_t *shared = host_.shared_buf();
	const size_t elem_bytes = opts.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t io_bytes = static_cast<size_t>(n_tokens) * cfg.d_model * elem_bytes;
	const BackendKind pk = pri->kind();
	const BackendKind sk = sec->kind();

	const uint32_t n_iters =
		cfg.is_inkling2() ? cfg.inkling2.n_visits(cfg.n_layers) : cfg.n_layers;
	for (uint32_t l = 0u; l < n_iters; l++) {
		uint32_t remote_active = 0u;
		int lrc =
			items ? pri->run_layer_split_moe_begin_batched(
					l, items, n_tokens, 0u, host_.resolved_hip_experts(),
					shared, host_.expert_in_offset(),
					host_.expert_route_offset(), opts.wire_f32, &remote_active)
			      : pri->run_layer_split_moe_begin_slot(
					l, slot_id, pos, n_tokens, 0u, host_.resolved_hip_experts(),
					shared, host_.expert_in_offset(),
					host_.expert_route_offset(), opts.wire_f32, &remote_active);
		if (lrc != 0) {
			set_err(err, items ? "batched expert-split decode begin failed"
			                   : "batched expert-split prefill begin failed");
			return lrc;
		}
		if (remote_active > 0u) {
			lrc = pri->sync();
			if (lrc == 0)
				lrc = topology_detail::sync_shared_direction(
					shared, pk, sk, host_.expert_in_offset(), io_bytes);
			if (lrc != 0)
				return lrc;
			macrdna_metal_barrier_publish();

			const auto th0 = SteadyClock::now();
			uint64_t my_gen = 0u;
			{
				std::lock_guard<std::mutex> lk(ew_mu_);
				ew_layer_ = l;
				ew_n_tokens_ = n_tokens;
				ew_rc_ = 0;
				my_gen = ++ew_req_gen_;
			}
			ew_cv_req_.notify_one();

			int local_rc = pri->run_layer_split_moe_local(l, n_tokens);
			int remote_rc = 0;
			{
				std::unique_lock<std::mutex> lk(ew_mu_);
				ew_cv_done_.wait(lk, [&]() { return ew_done_gen_ == my_gen; });
				remote_rc = ew_rc_;
			}
			const auto th1 = SteadyClock::now();
			const double h_us = elapsed_us(th0, th1);
			for (uint32_t sid : stat_slots) {
				host_.add_slot_handoff_stats(sid, h_us, 1u);
				host_.add_slot_expert_split_stats(sid, /*active=*/true);
			}

			if (local_rc != 0)
				return local_rc;
			if (remote_rc != 0)
				return remote_rc;
			lrc = topology_detail::sync_shared_direction(
				shared, sk, pk, host_.expert_out_offset(), io_bytes);
			if (lrc != 0)
				return lrc;
		} else {
			lrc = pri->run_layer_split_moe_local(l, n_tokens);
			for (uint32_t sid : stat_slots)
				host_.add_slot_expert_split_stats(sid, /*active=*/false);
			if (lrc != 0)
				return lrc;
		}
		lrc = pri->run_layer_split_moe_finish(l, n_tokens, shared,
		                                      host_.expert_out_offset(), remote_active > 0u,
		                                      opts.wire_f32);
		if (lrc != 0)
			return lrc;
	}
	return 0;
}

int ExpertSplitTopologyRunner::run_prefill_chunk(const PrefillStepContext &ctx)
{
	const ModelConfig &cfg = host_.config();
	ComputeBackend *pri = host_.primary();
	int rc = pri->bind_thread();
	if (rc != 0) {
		set_err(ctx.err, "prefill primary bind_thread failed");
		return rc;
	}
	topology_detail::ScopedBackendScope p_scope(pri, ctx.scope_plan, ctx.scope_cap);
	if (cfg.needs_ple_tokens() && !ctx.skip_ple)
		rc = pri->set_ple_tokens_slot(ctx.slot_id, ctx.prompt_ids + ctx.pos, ctx.pos,
		                              ctx.n_tokens);
	if (rc == 0)
		rc = pri->embed_tokens(ctx.prompt_ids + ctx.pos, ctx.n_tokens);
	if (rc == 0 && ctx.vision)
		rc = topology_detail::vision_stage_chunk(pri, *ctx.vision, ctx.pos, ctx.n_tokens,
		                                         /*inject=*/true);
	if (rc == 0)
		rc = run_expert_split_layers(nullptr, ctx.slot_id, ctx.pos, ctx.n_tokens,
		                             {ctx.slot_id}, ctx.err);
	if (rc == 0 && ctx.is_last_chunk && ctx.logits_out && ctx.compact_rows_out &&
	    ctx.used_compact_out)
		rc = topology_detail::call_lm_head(pri, ctx.n_tokens, true, ctx.compact_topk,
		                                   *ctx.logits_out, cfg.vocab_size,
		                                   *ctx.compact_rows_out, *ctx.used_compact_out);
	if (rc == 0)
		rc = pri->sync();
	return rc;
}

int ExpertSplitTopologyRunner::run_decode_batch(const DecodeStepContext &ctx)
{
	const ModelConfig &cfg = host_.config();
	ComputeBackend *pri = host_.primary();
	int rc = pri->bind_thread();
	if (rc != 0) {
		set_err(ctx.err, "decode backend bind_thread failed");
		return rc;
	}
	topology_detail::ScopedBackendScope p_scope(ctx.any_scope ? pri : nullptr, ctx.scope_plans,
	                                            ctx.scope_caps, ctx.n_items);
	rc = set_batched_ple(cfg, pri, ctx);
	if (rc == 0)
		rc = pri->embed_tokens(ctx.tokens, ctx.n_items);
	if (rc == 0) {
		std::vector<uint32_t> stat_slots(ctx.slot_ids, ctx.slot_ids + ctx.n_items);
		rc = run_expert_split_layers(ctx.items, 0u, 0u, ctx.n_items, stat_slots, ctx.err);
	}
	if (rc == 0 && ctx.logits_out && ctx.compact_rows_out && ctx.used_compact_out)
		rc = topology_detail::call_lm_head(
			pri, ctx.n_items, false, ctx.compact_topk, *ctx.logits_out,
			static_cast<size_t>(ctx.n_items) * cfg.vocab_size, *ctx.compact_rows_out,
			*ctx.used_compact_out);
	if (rc == 0)
		rc = pri->sync();
	return rc;
}

int ExpertSplitTopologyRunner::run_embed_chunk(const EmbedStepContext &ctx)
{
	constexpr uint32_t kSlot = 0u;
	const ModelConfig &cfg = host_.config();
	ComputeBackend *pri = host_.primary();
	int rc = pri->bind_thread();
	if (rc != 0) {
		set_err(ctx.err, "embedding backend bind_thread failed");
		return rc;
	}
	if (cfg.needs_ple_tokens())
		rc = pri->set_ple_tokens_slot(kSlot, ctx.ids, ctx.pos, ctx.n_tokens);
	if (rc == 0) {
		if (ctx.token_type_ids != nullptr || cfg.is_bidirectional())
			rc = pri->embed_tokens_with_types(ctx.ids, ctx.token_type_ids,
			                                  ctx.n_tokens);
		else
			rc = pri->embed_tokens(ctx.ids, ctx.n_tokens);
	}
	if (rc == 0)
		rc = run_expert_split_layers(nullptr, kSlot, ctx.pos, ctx.n_tokens, {kSlot},
		                             ctx.err);
	if (rc == 0 && ctx.hidden_out) {
		rc = pri->bind_thread();
		if (rc == 0)
			rc = pri->extract_last_hidden(ctx.n_tokens, ctx.hidden_out);
	}
	if (rc == 0)
		rc = pri->sync();
	return rc;
}

int ExpertSplitTopologyRunner::run_teacher_forced_step(const TeacherForcedStepContext &ctx)
{
	constexpr uint32_t kSlot = 0u;
	const ModelConfig &cfg = host_.config();
	ComputeBackend *pri = host_.primary();
	const bool skip_ple = (ctx.scope_plan != nullptr && ctx.scope_plan->disable_lookup);
	int rc = pri->bind_thread();
	if (rc != 0) {
		set_err(ctx.err, "score_sequence backend bind_thread failed");
		return rc;
	}
	scope::ScopeStepCapture primary_cap;
	const bool want_cap = (ctx.scope_plan != nullptr && ctx.capture_out != nullptr);
	topology_detail::ScopedBackendScope p_scope(ctx.scope_plan ? pri : nullptr, ctx.scope_plan,
	                                            want_cap ? &primary_cap : nullptr);
	if (cfg.needs_ple_tokens() && !skip_ple)
		rc = pri->set_ple_tokens_slot(kSlot, ctx.ids, ctx.pos, ctx.n_tokens);
	if (rc == 0)
		rc = pri->embed_tokens(ctx.ids, ctx.n_tokens);
	if (rc == 0)
		rc = run_expert_split_layers(nullptr, kSlot, ctx.pos, ctx.n_tokens, {kSlot},
		                             ctx.err);
	if (rc == 0 && ctx.logits_out) {
		rc = pri->bind_thread();
		if (rc == 0)
			rc = pri->final_norm_and_lm_head(ctx.n_tokens, ctx.last_token_only,
			                                 ctx.logits_out);
	}
	if (rc == 0)
		rc = pri->sync();
	if (rc == 0 && want_cap)
		*ctx.capture_out = std::move(primary_cap);
	return rc;
}

/* ---------------- DisaggTopologyRunner (PrefillDecode / PrefillAccel) ---------------- */

namespace
{

enum class PdPacketKind : uint8_t {
	LayerState = 0,
	BoundaryHidden = 1,
};

struct PdTransferPacket {
	PdPacketKind kind = PdPacketKind::LayerState;
	uint32_t layer = 0u;
	uint32_t pos_start = 0u;
	uint32_t n_tokens = 0u;
	size_t bytes = 0u;
	bool is_last_chunk = false;
};

struct PdChunkPlan {
	uint32_t pos_start = 0u;
	uint32_t n_tokens = 0u;
	size_t pkt_begin = 0u;
	size_t pkt_end = 0u;
	bool is_last = false;
};

} /* namespace */

struct DisaggTopologyRunner::PdInflightJob {
	bool active = false;
	uint32_t slot_id = 0u;
	uint32_t k_layers = 0u;
	uint32_t start_pos = 0u;
	uint32_t target_end = 0u;
	uint32_t chunk = 0u;
	bool is_last_segment = false;
	bool is_accel = false;
	bool single_chunk_pipe = false;
	bool isolate_prefix = false;
	bool skip_ple = false;
	uint32_t compact_topk = 0u;
	uint32_t ring_dir = 0u;
	std::vector<int32_t> prompt_ids;
	std::vector<int32_t> key_ids;
	std::shared_ptr<const PreparedVision> vision;
	std::vector<ActiveLoraBinding> resolved_loras;
	std::vector<PdTransferPacket> packets;
	std::vector<std::pair<size_t, size_t>> layer_pkt_range;
	std::vector<PdChunkPlan> chunk_plans;
	size_t drained_packets = 0u;
	size_t total_state_bytes = 0u;
	uint64_t xfer_hops = 0u;
	std::vector<TimeInterval> prod_intervals;
	std::vector<TimeInterval> cons_intervals;
	std::vector<float> logits;
	std::vector<CompactLogitRow> compact_rows;
	bool used_compact = false;
	const scope::ScopePlan *scope_plan = nullptr;
	bool want_scope_cap = false;
	scope::ScopeStepCapture primary_scope_cap;
	scope::ScopeStepCapture secondary_scope_cap;
	std::atomic<bool> cancel{false};
	std::atomic<bool> worker_done{false};
	int worker_rc = 0;

	void reset_for_launch()
	{
		active = false;
		slot_id = 0u;
		k_layers = 0u;
		start_pos = 0u;
		target_end = 0u;
		chunk = 0u;
		is_last_segment = false;
		is_accel = false;
		single_chunk_pipe = false;
		isolate_prefix = false;
		skip_ple = false;
		compact_topk = 0u;
		ring_dir = 0u;
		prompt_ids.clear();
		key_ids.clear();
		vision.reset();
		resolved_loras.clear();
		packets.clear();
		layer_pkt_range.clear();
		chunk_plans.clear();
		drained_packets = 0u;
		total_state_bytes = 0u;
		xfer_hops = 0u;
		prod_intervals.clear();
		cons_intervals.clear();
		logits.clear();
		compact_rows.clear();
		used_compact = false;
		scope_plan = nullptr;
		want_scope_cap = false;
		primary_scope_cap = scope::ScopeStepCapture{};
		secondary_scope_cap = scope::ScopeStepCapture{};
		cancel.store(false, std::memory_order_relaxed);
		worker_done.store(false, std::memory_order_relaxed);
		worker_rc = 0;
	}
};

DisaggTopologyRunner::DisaggTopologyRunner(ExecMode mode, TopologyHost &host)
    : TopologyRunner(host), mode_(mode), pd_job_(std::make_unique<PdInflightJob>())
{
}

DisaggTopologyRunner::~DisaggTopologyRunner()
{
	stop_pd_worker();
}

KvHolderSet DisaggTopologyRunner::kv_holders() const
{
	return resolve_kv_holders(mode_, host_.options().draft_mode, host_.primary(),
	                          host_.secondary());
}

ComputeBackend *DisaggTopologyRunner::head_backend_for_step(bool is_prefill) const
{
	if (mode_ == ExecMode::PrefillDecode)
		return is_prefill ? host_.primary() : host_.secondary();
	return host_.secondary();
}

Slot0EvalTarget DisaggTopologyRunner::resolve_slot0_eval_target(bool use_decode_backend) const
{
	const bool on_secondary = ((mode_ == ExecMode::PrefillAccel) ||
	                           (use_decode_backend && mode_ == ExecMode::PrefillDecode)) &&
	                          host_.secondary() != nullptr;
	return Slot0EvalTarget{on_secondary ? host_.secondary() : host_.primary(), nullptr, false};
}

void DisaggTopologyRunner::lora_targets(bool is_eval_utility, bool use_decode_backend,
                                        bool &include_primary, bool &include_secondary) const
{
	if (is_eval_utility) {
		const bool on_secondary =
			((mode_ == ExecMode::PrefillAccel) ||
		         (use_decode_backend && mode_ == ExecMode::PrefillDecode)) &&
			host_.secondary() != nullptr;
		include_primary = !on_secondary;
		include_secondary = on_secondary;
		return;
	}
	include_primary = false;
	include_secondary = true;
}

bool DisaggTopologyRunner::pd_job_active() const
{
	return pd_job_ && pd_job_->active;
}

uint32_t DisaggTopologyRunner::pd_job_slot_id() const
{
	return (pd_job_ && pd_job_->active) ? pd_job_->slot_id : UINT32_MAX;
}

void DisaggTopologyRunner::cancel_pd_job()
{
	if (pd_job_)
		pd_job_->cancel.store(true, std::memory_order_release);
}

void DisaggTopologyRunner::ensure_pd_worker()
{
	if (pd_started_ || !host_.primary())
		return;
	pd_stop_ = false;
	pd_req_gen_ = 0u;
	pd_done_gen_ = 0u;
	pd_thread_ = std::thread([this]() {
		uint64_t seen = 0u;
		for (;;) {
			{
				std::unique_lock<std::mutex> lk(pd_mu_);
				pd_cv_req_.wait(lk,
				                [&]() { return pd_stop_ || pd_req_gen_ != seen; });
				if (pd_stop_)
					return;
				seen = pd_req_gen_;
			}
			pd_worker_run_job();
			{
				std::lock_guard<std::mutex> lk(pd_mu_);
				pd_done_gen_ = seen;
			}
			pd_job_->worker_done.store(true, std::memory_order_release);
			pd_cv_done_.notify_all();
		}
	});
	pd_started_ = true;
}

void DisaggTopologyRunner::stop_pd_worker()
{
	if (!pd_started_)
		return;
	if (pd_job_)
		pd_job_->cancel.store(true, std::memory_order_release);
	{
		std::lock_guard<std::mutex> lk(pd_mu_);
		pd_stop_ = true;
	}
	pd_cv_req_.notify_all();
	if (pd_thread_.joinable())
		pd_thread_.join();
	pd_started_ = false;
}

void DisaggTopologyRunner::shutdown_workers_and_rings()
{
	const bool was_active = (pd_job_ && pd_job_->active);
	if (pd_job_)
		pd_job_->cancel.store(true, std::memory_order_release);
	stop_pd_worker();
	if (was_active) {
		host_.sync_backends();
		if (host_.ring())
			(void)macrdna_metal_ring_reset(host_.ring());
	}
	if (pd_job_)
		pd_job_->active = false;
}

void DisaggTopologyRunner::pd_worker_run_job()
{
	auto &job = *pd_job_;
	const ModelConfig &cfg = host_.config();
	const EngineOptions &opts = host_.options();
	ComputeBackend *pri = host_.primary();
	macrdna_metal_buf_t *shared = host_.shared_buf();
	macrdna_metal_ring_t *ring = host_.ring();
	const uint32_t V = cfg.vocab_size;

	LoraCapability *pri_lora = pri->lora_capability();
	int rc = 0;
	if (!pri_lora) {
		rc = job.resolved_loras.empty() ? 0 : -ENOTSUP;
	} else {
		rc = pri->bind_thread();
		if (rc == 0) {
			rc = pri_lora->set_active_loras(
				job.resolved_loras.empty() ? nullptr : job.resolved_loras.data(),
				job.resolved_loras.size());
		}
	}
	if (rc != 0) {
		job.worker_rc = rc;
		return;
	}

	auto cancelled_now = [&]() -> bool {
		return job.cancel.load(std::memory_order_acquire) ||
		       host_.global_cancel_flag().load(std::memory_order_acquire);
	};

	auto publish_packet = [&](size_t pkt_idx) -> int {
		if (cancelled_now())
			return -ECANCELED;
		struct macrdna_metal_ring_slot rslot{};
		int arc = ring_acquire_write_cancelable(ring, job.cancel, &rslot);
		if (arc != 0)
			return arc;
		const auto &pkt = job.packets[pkt_idx];
		const auto tx0 = SteadyClock::now();
		int erc = 0;
		if (pkt.kind == PdPacketKind::LayerState) {
			erc = pri->export_layer_state_slot(0u, pkt.layer, pkt.pos_start,
			                                   pkt.n_tokens, shared, rslot.byte_offset);
		} else {
			erc = pri->write_hidden_to_shared(shared, rslot.byte_offset, pkt.n_tokens,
			                                  opts.wire_f32);
		}
		if (erc == 0)
			erc = pri->sync();
		if (erc == 0)
			erc = macrdna_metal_ring_publish(ring, rslot.slot_index, pkt.bytes,
			                                 job.ring_dir, pkt_idx);
		const auto tx1 = SteadyClock::now();
		job.prod_intervals.emplace_back(tx0, tx1);
		job.xfer_hops++;
		return erc;
	};

	const uint32_t suffix_len = job.target_end - job.start_pos;

	if (job.single_chunk_pipe) {
		scope::ScopeStepCapture *cap_ptr = (job.want_scope_cap && job.is_last_segment)
		                                           ? &job.primary_scope_cap
		                                           : nullptr;
		topology_detail::ScopedBackendScope pd_scope(pri, job.scope_plan, cap_ptr);
		if (rc == 0 && cfg.needs_ple_tokens() && !job.skip_ple)
			rc = pri->set_ple_tokens_slot(0u, job.prompt_ids.data() + job.start_pos,
			                              job.start_pos, suffix_len);
		if (rc == 0)
			rc = pri->embed_tokens(job.prompt_ids.data() + job.start_pos, suffix_len);
		if (rc == 0 && job.vision)
			rc = topology_detail::vision_stage_chunk(pri, *job.vision, job.start_pos,
			                                         suffix_len, /*inject=*/true, 0u,
			                                         1u);

		for (uint32_t l = 0u; rc == 0 && l < job.k_layers; l++) {
			if (cancelled_now()) {
				rc = -ECANCELED;
				break;
			}
			if (job.vision && l > 0u)
				rc = topology_detail::vision_stage_chunk(
					pri, *job.vision, job.start_pos, suffix_len,
					/*inject=*/false, l, l + 1u);
			if (rc == 0)
				rc = pri->run_layer_range_slot(l, l + 1u, 0u, job.start_pos,
				                               suffix_len);
			if (rc == 0)
				rc = pri->sync();
			if (rc != 0)
				break;
			const auto [jb, je] = job.layer_pkt_range[l];
			for (size_t j = jb; rc == 0 && j < je; j++)
				rc = publish_packet(j);
		}
		if (rc == 0 && job.is_last_segment) {
			rc = topology_detail::call_lm_head(pri, suffix_len, true, job.compact_topk,
			                                   job.logits, V, job.compact_rows,
			                                   job.used_compact);
			if (rc == 0)
				rc = pri->sync();
		}
	} else {
		uint32_t last_n = 0u;
		for (const auto &cp : job.chunk_plans) {
			if (cancelled_now()) {
				rc = -ECANCELED;
				break;
			}
			scope::ScopeStepCapture *cap_ptr =
				(job.want_scope_cap && job.is_last_segment && cp.is_last)
					? &job.primary_scope_cap
					: nullptr;
			topology_detail::ScopedBackendScope pd_scope(pri, job.scope_plan, cap_ptr);
			if (cfg.needs_ple_tokens() && !job.skip_ple)
				rc = pri->set_ple_tokens_slot(0u,
				                              job.prompt_ids.data() + cp.pos_start,
				                              cp.pos_start, cp.n_tokens);
			if (rc == 0)
				rc = pri->embed_tokens(job.prompt_ids.data() + cp.pos_start,
				                       cp.n_tokens);
			if (rc == 0 && job.vision)
				rc = topology_detail::vision_stage_chunk(
					pri, *job.vision, cp.pos_start, cp.n_tokens,
					/*inject=*/true, 0u, job.k_layers);
			if (rc == 0)
				rc = pri->run_layer_range_slot(0u, job.k_layers, 0u, cp.pos_start,
				                               cp.n_tokens);
			if (rc == 0)
				rc = pri->sync();
			if (rc != 0)
				break;
			last_n = cp.n_tokens;
			for (size_t j = cp.pkt_begin; rc == 0 && j < cp.pkt_end; j++)
				rc = publish_packet(j);
			if (rc != 0)
				break;
		}
		if (rc == 0 && !job.is_accel && job.is_last_segment && last_n > 0u) {
			scope::ScopeStepCapture *cap_ptr =
				job.want_scope_cap ? &job.primary_scope_cap : nullptr;
			topology_detail::ScopedBackendScope pd_scope(pri, job.scope_plan, cap_ptr);
			rc = topology_detail::call_lm_head(pri, last_n, true, job.compact_topk,
			                                   job.logits, V, job.compact_rows,
			                                   job.used_compact);
			if (rc == 0)
				rc = pri->sync();
		}
	}

	if (rc == 0 && !cancelled_now()) {
		if (!job.isolate_prefix && pri->kv_pool_stats().total_blocks > 0u) {
			(void)pri->commit_full_kv_blocks(
				0u,
				!job.key_ids.empty() ? job.key_ids.data() : job.prompt_ids.data(),
				job.start_pos, suffix_len);
		}
	} else {
		(void)pri->sync();
	}
	pri->reset_slot(0u);
	job.worker_rc = (rc == 0 && cancelled_now()) ? -ECANCELED : rc;
}

int DisaggTopologyRunner::launch_disagg_prefill(const DisaggJobLaunchSpec &spec, std::string *err)
{
	const ModelConfig &cfg = host_.config();
	const EngineOptions &opts = host_.options();
	ComputeBackend *pri = host_.primary();

	auto &job = *pd_job_;
	job.reset_for_launch();
	job.slot_id = spec.slot_id;
	job.k_layers = spec.k_layers;
	job.start_pos = spec.start_pos;
	job.target_end = spec.target_end;
	job.chunk = spec.chunk;
	job.is_last_segment = spec.is_last_segment;
	job.is_accel = spec.is_accel;
	const uint32_t suffix_len = spec.target_end - spec.start_pos;
	job.single_chunk_pipe = (!spec.is_accel && suffix_len <= spec.chunk);
	job.isolate_prefix = spec.isolate_prefix;
	job.scope_plan = spec.scope_plan;
	job.want_scope_cap = spec.want_scope_cap;
	job.skip_ple = spec.skip_ple;
	job.compact_topk = spec.compact_topk;
	job.ring_dir = (pri->kind() == BackendKind::Metal) ? MACRDNA_METAL_DIR_METAL_TO_R9700
	                                                   : MACRDNA_METAL_DIR_R9700_TO_METAL;
	job.prompt_ids = spec.prompt_ids;
	job.key_ids = spec.key_ids;
	job.vision = spec.vision;
	job.resolved_loras = spec.resolved_loras;

	auto append_kv_layer_packets = [&](uint32_t l, uint32_t pos0, uint32_t ntoks) -> int {
		const size_t per_tok = pri->layer_state_bytes(l, 1u);
		const uint32_t toks_per_slot =
			(per_tok > 0u) ? std::max<uint32_t>(1u, static_cast<uint32_t>(
									spec.slot_stride / per_tok))
				       : ntoks;
		uint32_t cur = pos0;
		const uint32_t end = pos0 + ntoks;
		while (cur < end) {
			const uint32_t sn = std::min(toks_per_slot, end - cur);
			const size_t b = pri->layer_state_bytes(l, sn);
			if (b > spec.slot_stride) {
				set_err(err, "disagg layer state exceeds ring slot_stride");
				return -EINVAL;
			}
			job.packets.push_back(
				PdTransferPacket{PdPacketKind::LayerState, l, cur, sn, b, false});
			job.total_state_bytes += b;
			cur += sn;
		}
		return 0;
	};

	if (job.single_chunk_pipe) {
		job.layer_pkt_range.resize(spec.k_layers);
		for (uint32_t l = 0u; l < spec.k_layers; l++) {
			const size_t begin = job.packets.size();
			if (layer_kind_is_recurrent_topo(cfg.layer_kind(l))) {
				const size_t b = pri->layer_state_bytes(l, spec.target_end);
				if (b > spec.slot_stride) {
					set_err(err, "linear layer state exceeds ring slot_stride");
					return -EINVAL;
				}
				job.packets.push_back(PdTransferPacket{PdPacketKind::LayerState, l,
				                                       0u, spec.target_end, b,
				                                       false});
				job.total_state_bytes += b;
			} else {
				int arc = append_kv_layer_packets(l, spec.start_pos, suffix_len);
				if (arc != 0)
					return arc;
			}
			job.layer_pkt_range[l] = {begin, job.packets.size()};
		}
	} else {
		const size_t h_elem_bytes = opts.wire_f32 ? sizeof(float) : sizeof(uint16_t);
		const size_t h_tok_bytes = static_cast<size_t>(cfg.residual_dim()) * h_elem_bytes;
		uint32_t cp = spec.start_pos;
		while (cp < spec.target_end) {
			const uint32_t cn = topology_detail::align_chunk_for_bidir_spans(
				spec.vision_raw, cp, std::min(spec.chunk, spec.target_end - cp),
				spec.target_end, spec.chunk);
			const bool is_last_c = (cp + cn == spec.target_end);
			const size_t pkt_begin = job.packets.size();
			for (uint32_t l = 0u; l < spec.k_layers; l++) {
				if (layer_kind_is_recurrent_topo(cfg.layer_kind(l))) {
					if (!is_last_c)
						continue;
					const size_t b = pri->layer_state_bytes(l, spec.target_end);
					if (b > spec.slot_stride) {
						set_err(err, "linear layer state exceeds ring "
						             "slot_stride");
						return -EINVAL;
					}
					job.packets.push_back(
						PdTransferPacket{PdPacketKind::LayerState, l, 0u,
					                         spec.target_end, b, false});
					job.total_state_bytes += b;
				} else {
					int arc = append_kv_layer_packets(l, cp, cn);
					if (arc != 0)
						return arc;
				}
			}
			if (spec.is_accel) {
				const size_t hb = static_cast<size_t>(cn) * h_tok_bytes;
				if (hb > spec.slot_stride) {
					set_err(err, "prefill-accel boundary hidden chunk exceeds "
					             "ring slot_stride");
					return -EINVAL;
				}
				job.packets.push_back(PdTransferPacket{PdPacketKind::BoundaryHidden,
				                                       spec.k_layers, cp, cn, hb,
				                                       is_last_c});
				job.total_state_bytes += hb;
			}
			job.chunk_plans.push_back(
				PdChunkPlan{cp, cn, pkt_begin, job.packets.size(), is_last_c});
			cp += cn;
		}
	}

	job.prod_intervals.reserve(job.packets.size());
	job.cons_intervals.reserve(job.packets.size());
	if (host_.ring())
		(void)macrdna_metal_ring_reset(host_.ring());

	ensure_pd_worker();
	host_.invalidate_primary_lora_cache();
	job.active = true;
	{
		std::lock_guard<std::mutex> lk(pd_mu_);
		pd_req_gen_++;
	}
	pd_cv_req_.notify_one();
	return 0;
}

DisaggDrainResult DisaggTopologyRunner::drain_disagg_prefill(bool has_decoding_slots)
{
	DisaggDrainResult res{};
	auto &job = *pd_job_;
	if (!job.active)
		return res;

	const ModelConfig &cfg = host_.config();
	const EngineOptions &opts = host_.options();
	ComputeBackend *sec = host_.secondary();
	macrdna_metal_buf_t *shared = host_.shared_buf();
	macrdna_metal_ring_t *ring = host_.ring();
	const auto &g_cancel = host_.global_cancel_flag();

	auto cancelled_now = [&]() -> bool {
		return job.cancel.load(std::memory_order_acquire) ||
		       host_.slot_req_cancelled(job.slot_id) ||
		       g_cancel.load(std::memory_order_acquire);
	};

	auto abort_and_cleanup = [&](int fail_rc, const std::string &fail_msg,
	                             bool cancelled) -> DisaggDrainResult {
		job.cancel.store(true, std::memory_order_release);
		while (!job.worker_done.load(std::memory_order_acquire)) {
			struct macrdna_metal_ring_slot rslot = {};
			if (macrdna_metal_ring_acquire_read(ring, 0ULL, &rslot) == 0) {
				(void)macrdna_metal_ring_release_read(ring, rslot.slot_index);
				continue;
			}
			std::unique_lock<std::mutex> lk(pd_mu_);
			pd_cv_done_.wait_for(lk, std::chrono::milliseconds(2), [&]() {
				return job.worker_done.load(std::memory_order_acquire);
			});
		}
		if (sec->bind_thread() == 0)
			(void)sec->sync();
		if (ring)
			(void)macrdna_metal_ring_reset(ring);
		res.slot_id = job.slot_id;
		job.active = false;
		if (cancelled) {
			res.status = DisaggDrainResult::Status::AbortedCancelled;
		} else {
			res.status = DisaggDrainResult::Status::AbortedError;
			res.error_rc = fail_rc;
			res.error_msg = fail_msg;
		}
		return res;
	};

	if (job.worker_done.load(std::memory_order_acquire) && job.worker_rc != 0 &&
	    job.worker_rc != -ECANCELED) {
		return abort_and_cleanup(job.worker_rc,
		                         "disagg primary prefill failed (" +
		                                 std::to_string(job.worker_rc) + ")",
		                         false);
	}
	if (cancelled_now())
		return abort_and_cleanup(0, "", /*cancelled=*/true);
	int brc = sec->bind_thread();
	if (brc != 0)
		return abort_and_cleanup(brc, "disagg secondary bind_thread failed", false);

	const uint32_t V = cfg.vocab_size;
	uint64_t wait_ns = has_decoding_slots ? 0ULL : 5'000'000ULL;
	uint32_t hidden_chunks_this_tick = 0u;

	while (job.drained_packets < job.packets.size()) {
		if (job.worker_done.load(std::memory_order_acquire) && job.worker_rc != 0 &&
		    job.worker_rc != -ECANCELED) {
			return abort_and_cleanup(job.worker_rc,
			                         "disagg primary prefill failed (" +
			                                 std::to_string(job.worker_rc) + ")",
			                         false);
		}
		if (cancelled_now())
			return abort_and_cleanup(0, "", /*cancelled=*/true);
		struct macrdna_metal_ring_slot rslot{};
		int arc = macrdna_metal_ring_acquire_read(ring, wait_ns, &rslot);
		if (arc == -ETIMEDOUT || arc == -EAGAIN)
			break;
		if (arc != 0)
			return abort_and_cleanup(arc,
			                         "disagg ring_acquire_read failed (" +
			                                 std::to_string(arc) + ")",
			                         false);

		wait_ns = 0ULL;
		const size_t j = static_cast<size_t>(rslot.tag);
		if (j >= job.packets.size()) {
			(void)macrdna_metal_ring_release_read(ring, rslot.slot_index);
			return abort_and_cleanup(-EIO, "disagg invalid ring packet tag", false);
		}
		const auto &pkt = job.packets[j];
		const auto tx0 = SteadyClock::now();
		int irc = 0;
		if (pkt.kind == PdPacketKind::LayerState) {
			irc = sec->import_layer_state_slot(job.slot_id, pkt.layer, pkt.pos_start,
			                                   pkt.n_tokens, shared, rslot.byte_offset);
			if (irc == 0)
				irc = sec->sync();
			const auto tx1 = SteadyClock::now();
			job.cons_intervals.emplace_back(tx0, tx1);
			int rel_rc = macrdna_metal_ring_release_read(ring, rslot.slot_index);
			if (irc == 0 && rel_rc != 0)
				irc = rel_rc;
		} else {
			irc = sec->read_hidden_from_shared(shared, rslot.byte_offset, pkt.n_tokens,
			                                   opts.wire_f32);
			if (irc == 0)
				irc = sec->sync();
			const auto tx1 = SteadyClock::now();
			job.cons_intervals.emplace_back(tx0, tx1);
			int rel_rc = macrdna_metal_ring_release_read(ring, rslot.slot_index);
			if (irc == 0 && rel_rc != 0)
				irc = rel_rc;
			if (irc == 0) {
				scope::ScopeStepCapture *sec_cap =
					(job.want_scope_cap && job.is_last_segment &&
				         pkt.is_last_chunk)
						? &job.secondary_scope_cap
						: nullptr;
				topology_detail::ScopedBackendScope s_scope(sec, job.scope_plan,
				                                            sec_cap);
				if (cfg.needs_ple_tokens() && !job.skip_ple)
					irc = sec->set_ple_tokens_slot(
						job.slot_id, job.prompt_ids.data() + pkt.pos_start,
						pkt.pos_start, pkt.n_tokens);
				if (irc == 0 && job.vision)
					irc = topology_detail::vision_stage_chunk(
						sec, *job.vision, pkt.pos_start, pkt.n_tokens,
						/*inject=*/false, job.k_layers, cfg.n_layers);
				if (irc == 0)
					irc = host_.apply_backend_loras(sec, job.resolved_loras);
				if (irc == 0)
					irc = sec->run_layer_range_slot(job.k_layers, cfg.n_layers,
					                                job.slot_id, pkt.pos_start,
					                                pkt.n_tokens);
				if (irc == 0 && pkt.is_last_chunk && job.is_last_segment) {
					irc = topology_detail::call_lm_head(
						sec, pkt.n_tokens, true, job.compact_topk,
						job.logits, V, job.compact_rows, job.used_compact);
				}
				if (irc == 0)
					irc = sec->sync();
			}
			hidden_chunks_this_tick++;
		}
		if (irc != 0)
			return abort_and_cleanup(irc,
			                         "disagg consumer import/tail failed (" +
			                                 std::to_string(irc) + ")",
			                         false);
		job.drained_packets++;
		if (has_decoding_slots && hidden_chunks_this_tick >= 1u)
			break;
	}

	if (!job.worker_done.load(std::memory_order_acquire))
		return res;

	if (job.worker_rc != 0 && job.worker_rc != -ECANCELED)
		return abort_and_cleanup(job.worker_rc,
		                         "disagg primary prefill failed (" +
		                                 std::to_string(job.worker_rc) + ")",
		                         false);
	if (job.worker_rc == -ECANCELED || cancelled_now())
		return abort_and_cleanup(0, "", /*cancelled=*/true);
	if (job.drained_packets < job.packets.size())
		return res;

	std::vector<TimeInterval> all_intervals = std::move(job.prod_intervals);
	all_intervals.insert(all_intervals.end(), job.cons_intervals.begin(),
	                     job.cons_intervals.end());

	res.status = DisaggDrainResult::Status::Completed;
	res.slot_id = job.slot_id;
	res.start_pos = job.start_pos;
	res.target_end = job.target_end;
	res.k_layers = job.k_layers;
	res.is_last_segment = job.is_last_segment;
	res.is_accel = job.is_accel;
	res.used_compact = job.used_compact;
	res.skip_ple = job.skip_ple;
	res.want_scope_cap = job.want_scope_cap;
	res.wall_xfer_us = merged_intervals_us(std::move(all_intervals));
	res.total_state_bytes = job.total_state_bytes;
	res.xfer_hops = job.xfer_hops;
	res.scope_plan = job.scope_plan;
	res.primary_scope_cap = std::move(job.primary_scope_cap);
	res.secondary_scope_cap = std::move(job.secondary_scope_cap);
	res.logits = std::move(job.logits);
	res.compact_rows = std::move(job.compact_rows);
	job.active = false;
	return res;
}

int DisaggTopologyRunner::run_prefill_chunk(const PrefillStepContext &ctx)
{
	const ModelConfig &cfg = host_.config();
	ComputeBackend *sec = host_.secondary();
	int rc = sec->bind_thread();
	if (rc != 0) {
		set_err(ctx.err, "disagg prefill secondary bind_thread failed");
		return rc;
	}
	topology_detail::ScopedBackendScope s_scope(sec, ctx.scope_plan, ctx.scope_cap);
	if (cfg.needs_ple_tokens() && !ctx.skip_ple)
		rc = sec->set_ple_tokens_slot(ctx.slot_id, ctx.prompt_ids + ctx.pos, ctx.pos,
		                              ctx.n_tokens);
	if (rc == 0)
		rc = sec->embed_tokens(ctx.prompt_ids + ctx.pos, ctx.n_tokens);
	if (rc == 0 && ctx.vision)
		rc = topology_detail::vision_stage_chunk(sec, *ctx.vision, ctx.pos, ctx.n_tokens,
		                                         /*inject=*/true);
	if (rc == 0)
		rc = sec->run_layer_range_slot(0u, cfg.n_layers, ctx.slot_id, ctx.pos,
		                               ctx.n_tokens);
	if (rc == 0 && ctx.is_last_chunk && ctx.logits_out && ctx.compact_rows_out &&
	    ctx.used_compact_out)
		rc = topology_detail::call_lm_head(sec, ctx.n_tokens, true, ctx.compact_topk,
		                                   *ctx.logits_out, cfg.vocab_size,
		                                   *ctx.compact_rows_out, *ctx.used_compact_out);
	if (rc == 0)
		rc = sec->sync();
	return rc;
}

int DisaggTopologyRunner::run_decode_batch(const DecodeStepContext &ctx)
{
	const ModelConfig &cfg = host_.config();
	ComputeBackend *sec = host_.secondary();
	int rc = sec->bind_thread();
	if (rc != 0) {
		set_err(ctx.err, "decode backend bind_thread failed");
		return rc;
	}
	topology_detail::ScopedBackendScope s_scope(ctx.any_scope ? sec : nullptr, ctx.scope_plans,
	                                            ctx.scope_caps, ctx.n_items);
	rc = set_batched_ple(cfg, sec, ctx);
	if (rc == 0)
		rc = sec->embed_tokens(ctx.tokens, ctx.n_items);
	if (rc == 0)
		rc = sec->run_layer_range_batched(0u, cfg.n_layers, ctx.items, ctx.n_items);
	if (rc == 0 && ctx.logits_out && ctx.compact_rows_out && ctx.used_compact_out)
		rc = topology_detail::call_lm_head(
			sec, ctx.n_items, false, ctx.compact_topk, *ctx.logits_out,
			static_cast<size_t>(ctx.n_items) * cfg.vocab_size, *ctx.compact_rows_out,
			*ctx.used_compact_out);
	if (rc == 0)
		rc = sec->sync();
	return rc;
}

int DisaggTopologyRunner::run_embed_chunk(const EmbedStepContext &ctx)
{
	constexpr uint32_t kSlot = 0u;
	const ModelConfig &cfg = host_.config();
	ComputeBackend *util_be =
		(mode_ == ExecMode::PrefillAccel) ? host_.secondary() : host_.primary();
	int rc = util_be->bind_thread();
	if (rc != 0) {
		set_err(ctx.err, "embedding backend bind_thread failed");
		return rc;
	}
	if (cfg.needs_ple_tokens())
		rc = util_be->set_ple_tokens_slot(kSlot, ctx.ids, ctx.pos, ctx.n_tokens);
	if (rc == 0) {
		if (ctx.token_type_ids != nullptr || cfg.is_bidirectional())
			rc = util_be->embed_tokens_with_types(ctx.ids, ctx.token_type_ids,
			                                      ctx.n_tokens);
		else
			rc = util_be->embed_tokens(ctx.ids, ctx.n_tokens);
	}
	if (rc == 0)
		rc = util_be->run_layer_range_slot(0u, cfg.n_layers, kSlot, ctx.pos, ctx.n_tokens);
	if (rc == 0 && ctx.hidden_out) {
		rc = util_be->bind_thread();
		if (rc == 0)
			rc = util_be->extract_last_hidden(ctx.n_tokens, ctx.hidden_out);
	}
	if (rc == 0)
		rc = util_be->sync();
	return rc;
}

int DisaggTopologyRunner::run_teacher_forced_step(const TeacherForcedStepContext &ctx)
{
	constexpr uint32_t kSlot = 0u;
	const ModelConfig &cfg = host_.config();
	ComputeBackend *util_be = resolve_slot0_eval_target(ctx.use_decode_backend).util_be;
	const bool skip_ple = (ctx.scope_plan != nullptr && ctx.scope_plan->disable_lookup);
	int rc = util_be->bind_thread();
	if (rc != 0) {
		set_err(ctx.err, "score_sequence backend bind_thread failed");
		return rc;
	}
	scope::ScopeStepCapture primary_cap;
	const bool want_cap = (ctx.scope_plan != nullptr && ctx.capture_out != nullptr);
	topology_detail::ScopedBackendScope p_scope(ctx.scope_plan ? util_be : nullptr,
	                                            ctx.scope_plan,
	                                            want_cap ? &primary_cap : nullptr);
	if (cfg.needs_ple_tokens() && !skip_ple)
		rc = util_be->set_ple_tokens_slot(kSlot, ctx.ids, ctx.pos, ctx.n_tokens);
	if (rc == 0)
		rc = util_be->embed_tokens(ctx.ids, ctx.n_tokens);
	if (rc == 0)
		rc = util_be->run_layer_range_slot(0u, cfg.n_layers, kSlot, ctx.pos, ctx.n_tokens);
	if (rc == 0 && ctx.logits_out) {
		rc = util_be->bind_thread();
		if (rc == 0)
			rc = util_be->final_norm_and_lm_head(ctx.n_tokens, ctx.last_token_only,
			                                     ctx.logits_out);
	}
	if (rc == 0)
		rc = util_be->sync();
	if (rc == 0 && want_cap)
		*ctx.capture_out = std::move(primary_cap);
	return rc;
}

std::unique_ptr<TopologyRunner> create_topology_runner(ExecMode mode, TopologyHost &host)
{
	switch (mode) {
	case ExecMode::LayerSplit:
		return std::make_unique<LayerSplitTopologyRunner>(host);
	case ExecMode::ExpertSplit:
		return std::make_unique<ExpertSplitTopologyRunner>(host);
	case ExecMode::PrefillDecode:
	case ExecMode::PrefillAccel:
		return std::make_unique<DisaggTopologyRunner>(mode, host);
	case ExecMode::SingleCpu:
	case ExecMode::SingleMetal:
	case ExecMode::SingleHip:
	case ExecMode::SingleCuda:
	case ExecMode::Speculative:
		return std::make_unique<SingleTopologyRunner>(mode, host);
	}
	return std::make_unique<SingleTopologyRunner>(mode, host);
}

} /* namespace cinder */
