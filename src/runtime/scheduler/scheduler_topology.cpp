/*
 * Cinder: runtime/scheduler/scheduler_topology.cpp
 *
 * Shared topology helpers, authoritative KV-holder resolution, and TopologyRunner factory.
 */

#include "runtime/scheduler/scheduler_topology.h"
#include "runtime/scheduler/internal/topology_internal.h"

#include "backend/common/backend.h"
#include "backend/common/backend_capabilities.h"
#include "core/engine_options.h"
#include "core/model_config.h"
#include "core/scope_types.h"
#include "modalities/inkling2/inkling2_model.h"
#include "runtime/scheduler/scheduler.h"

#include <macrdna/metal.h>
#include <macrdna/metal_ring.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>
#include "core/audio_vlm_config.h"
#include "core/vision_config.h"
#include "modalities/audio/audio_embed_cache.h"
#include "modalities/vision/vision_backend.h"

namespace cinder
{
namespace topology_internal
{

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
                         const std::atomic<bool> &global_cancel, const scope::ScopePlan *scope_plan,
                         scope::ScopeStepCapture *scope_cap)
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

} /* namespace topology_internal */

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
	const uint32_t total_l = topology_internal::scope_depth_count(cfg);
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
