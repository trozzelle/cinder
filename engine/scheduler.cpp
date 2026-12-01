/*
 * Cinder Stage 2b.1 / 2b.2: engine/scheduler.cpp
 *
 * DualGpuEngine orchestrating all 6 execution modes (single-metal, single-hip,
 * layer-split, expert-split, speculative [external & native MTP], prefill-decode)
 * plus single-cpu reference over ComputeBackend + Stage 2a libcinder_metal /
 * cinder_metal_ring.
 */

#include "scheduler.h"
#include "batch_scheduler.h"
#include "prefix_cache.h"
#include "reasoning_parser.h"
#include "sampling.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <random>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <utility>
#include <vector>

namespace cinder {
namespace {

using SteadyClock = std::chrono::steady_clock;

inline double elapsed_ms(SteadyClock::time_point t0, SteadyClock::time_point t1)
{
	return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

inline double elapsed_us(SteadyClock::time_point t0, SteadyClock::time_point t1)
{
	return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

using TimeInterval = std::pair<SteadyClock::time_point, SteadyClock::time_point>;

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
	auto cur_end   = std::max(intervals[0].first, intervals[0].second);
	for (size_t i = 1; i < intervals.size(); i++) {
		const auto s = intervals[i].first;
		const auto e = std::max(s, intervals[i].second);
		if (s <= cur_end) {
			if (e > cur_end)
				cur_end = e;
		} else {
			total_us += elapsed_us(cur_start, cur_end);
			cur_start = s;
			cur_end   = e;
		}
	}
	total_us += elapsed_us(cur_start, cur_end);
	return total_us;
}

inline size_t align_up(size_t val, size_t align)
{
	return (val + align - 1u) & ~(align - 1u);
}

inline void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

void munmap_backing_free(void *backing_ctx, void *cpu_ptr, size_t size)
{
	(void)backing_ctx;
	if (cpu_ptr && size > 0u)
		(void)munmap(cpu_ptr, size);
}

bool has_linear_layers(const ModelConfig &cfg)
{
	for (uint32_t l = 0; l < cfg.n_layers; l++) {
		if (cfg.layer_kind(l) == LayerKind::LinearAttention)
			return true;
	}
	return false;
}

bool has_full_attention_layers(const ModelConfig &cfg)
{
	for (uint32_t l = 0; l < cfg.n_layers; l++) {
		if (cfg.layer_kind(l) == LayerKind::FullAttention)
			return true;
	}
	return false;
}

bool has_recurrent_state(const ModelConfig &cfg)
{
	return has_linear_layers(cfg) || cfg.has_ple();
}

std::vector<uint64_t> estimate_layer_bytes(const ModelStore &store, uint32_t n_layers)
{
	std::vector<uint64_t> per_layer(n_layers, 0u);
	store.for_each_tensor([&](const std::string &name, const TensorView &tv) {
		if (name.size() <= 4u || name.compare(0u, 4u, "blk.") != 0)
			return;
		size_t dot = name.find('.', 4u);
		if (dot == std::string::npos || dot == 4u)
			return;
		uint64_t l = 0u;
		for (size_t i = 4u; i < dot; i++) {
			char c = name[i];
			if (c < '0' || c > '9')
				return;
			l = l * 10u + static_cast<uint64_t>(c - '0');
			if (l >= n_layers)
				return;
		}
		per_layer[static_cast<size_t>(l)] += tv.nbytes;
	});
	return per_layer;
}

uint64_t estimate_total_expert_bytes(const ModelStore &store, uint32_t n_layers)
{
	static const char *const kExpSuffixes[] = {
		"ffn_gate_exps.weight",
		"ffn_up_exps.weight",
		"ffn_gate_up_exps.weight",
		"ffn_down_exps.weight",
	};
	uint64_t total = 0u;
	for (uint32_t l = 0; l < n_layers; l++) {
		const std::string pfx = "blk." + std::to_string(l) + ".";
		for (const char *suf : kExpSuffixes) {
			if (const TensorView *tv = store.find_tensor(pfx + suf))
				total += tv->nbytes;
		}
	}
	return total;
}

uint32_t effective_context_len(const ModelConfig &cfg, const EngineOptions &opts)
{
	if (opts.context_len == 0u)
		return cfg.max_seq_len > 0u ? cfg.max_seq_len : 2048u;
	if (cfg.max_seq_len > 0u && opts.context_len > cfg.max_seq_len)
		return cfg.max_seq_len;
	return opts.context_len;
}

uint64_t estimate_head_weight_bytes(const ModelStore &store, const ModelConfig &cfg, bool has_embed)
{
	uint64_t bytes = 0u;
	uint64_t emb_bytes = 0u;
	bool has_output = false;
	const bool want_mhc = cfg.has_mhc();

	store.for_each_tensor([&](const std::string &name, const TensorView &tv) {
		if (name == "output.weight") {
			bytes += tv.nbytes;
			has_output = true;
		} else if (name == "token_embd.weight") {
			emb_bytes = tv.nbytes;
		} else if (name == "output_norm.weight") {
			bytes += tv.nbytes;
		} else if (want_mhc &&
			   (name.compare(0u, 10u, "output_hc_") == 0 ||
			    name.compare(0u, 8u, "hc_head_") == 0)) {
			bytes += tv.nbytes;
		}
	});
	if (!has_output && cfg.tied_embeddings && !has_embed)
		bytes += emb_bytes;
	return bytes;
}

uint32_t effective_batch_slots(const EngineOptions &opts)
{
	return (opts.mode == ExecMode::PrefillDecode)
		       ? 1u
		       : std::clamp(opts.max_batch_size, 1u, kMaxBatchSlots);
}

uint64_t estimate_layer_state_vram_bytes(const ModelConfig &cfg,
					 uint32_t layer,
					 uint32_t ctx_len,
					 uint32_t hist_slots,
					 uint32_t n_slots,
					 const EngineOptions &opts,
					 bool include_paged_kv = true)
{
	uint64_t bytes = 0u;
	const uint64_t seq   = static_cast<uint64_t>(ctx_len);
	const uint64_t slots = std::max<uint64_t>(1ull, static_cast<uint64_t>(n_slots));

	if (cfg.layer_kind(layer) == LayerKind::FullAttention) {
		if (include_paged_kv) {
			/* Paged + quantized K + V block pool */
			uint64_t num_blocks = KvBlockPool::default_pool_blocks(
				static_cast<uint32_t>(slots), ctx_len, opts.kv_pool_tokens);
			if (num_blocks == 0u) {
				const uint64_t per_slot_blks = KvBlockPool::blocks_for_tokens(ctx_len);
				num_blocks = std::max<uint64_t>(1ull, slots * per_slot_blks);
			}
			const uint64_t k_rb = kv_row_bytes(opts.kv_type_k, cfg.head_dim);
			const uint64_t v_rb = kv_row_bytes(opts.kv_type_v, cfg.head_dim);
			bytes += num_blocks * static_cast<uint64_t>(cfg.n_kv_heads) *
				 static_cast<uint64_t>(kKvBlockSize) * (k_rb + v_rb);
		}
		const uint32_t kpool = cfg.qsa_compress_ratio(layer);
		if (kpool > 0u && cfg.indexer_head_dim > 0u) {
			/* Per-slot QSA raw + pooled indexer keys (FP32) */
			uint64_t qsa_bytes = seq * cfg.indexer_head_dim * sizeof(float);
			const uint64_t max_blk = (seq / kpool) + 1ull;
			qsa_bytes += max_blk * cfg.indexer_head_dim * sizeof(float);
			bytes += slots * qsa_bytes;
		}
	} else {
		/* DeltaNet conv + S state: live (n_slots x) + slot-0 snapshot (1x) + slot-0 history ring */
		const uint64_t conv_hist = (cfg.ssm_conv_kernel > 1u)
					   ? static_cast<uint64_t>(cfg.ssm_conv_kernel - 1u)
					   : 0ull;
		const uint64_t conv_bytes = static_cast<uint64_t>(cfg.ssm_qkv_dim) *
					    conv_hist * sizeof(float);
		const uint64_t s_bytes = static_cast<uint64_t>(cfg.ssm_val_heads) *
					 cfg.ssm_key_dim * cfg.ssm_val_dim * sizeof(float);
		bytes += (slots + 1ull + static_cast<uint64_t>(hist_slots)) * (conv_bytes + s_bytes);
	}

	if (cfg.is_ple_layer(layer) && cfg.ple_conv_kernel > 1u) {
		/* PLE dilated conv state: live (n_slots x) + slot-0 snapshot (1x) + slot-0 history ring */
		const uint64_t dil = std::max<uint32_t>(1u, cfg.ple_ngram_size);
		const uint64_t hist_len = static_cast<uint64_t>(cfg.ple_conv_kernel - 1u) * dil;
		const uint64_t ple_bytes = static_cast<uint64_t>(cfg.residual_dim()) *
					   hist_len * sizeof(float);
		bytes += (slots + 1ull + static_cast<uint64_t>(hist_slots)) * ple_bytes;
	}

	return bytes;
}

uint64_t estimate_scratch_vram_bytes(const ModelConfig &cfg,
				     const EngineOptions &opts,
				     bool experts_only,
				     bool has_head,
				     uint32_t ctx_len)
{
	const uint64_t cap = std::max<uint64_t>(128ull, std::max<uint32_t>(1u, opts.prefill_chunk));
	const uint64_t d = cfg.d_model;
	const uint64_t res_d = cfg.residual_dim();
	uint64_t bytes = 2ull * cap * d * sizeof(float); /* x_norm + proj */

	if (cfg.is_moe()) {
		const uint64_t top_k = std::max<uint32_t>(1u, cfg.n_experts_used);
		bytes += cap * top_k * (sizeof(int32_t) + sizeof(float) +
					static_cast<uint64_t>(cfg.d_ff_expert) * sizeof(float));
		if (!experts_only) {
			bytes += cap * cfg.n_experts * sizeof(float);
			const uint64_t d_sh = (cfg.d_ff_shared > 0u) ? cfg.d_ff_shared : cfg.d_ff_expert;
			bytes += cap * (2ull * d_sh + d) * sizeof(float);
		}
	}

	if (!experts_only) {
		/* token_ids, hidden, optional h_nextn */
		bytes += cap * (sizeof(int32_t) + 2ull * res_d * sizeof(float));

		const uint64_t q_dim = static_cast<uint64_t>(cfg.n_heads) * cfg.head_dim;
		const uint64_t kv_dim = static_cast<uint64_t>(cfg.n_kv_heads) * cfg.head_dim;
		bytes += cap * (4ull * q_dim + 2ull * kv_dim) * sizeof(float);

		if (has_full_attention_layers(cfg)) {
			/* Split-K FlashDecoding scratch (splitk_o_buf_ + splitk_ml_buf_) */
			const uint64_t n_slots = static_cast<uint64_t>(effective_batch_slots(opts));
			constexpr uint64_t kMaxSplitK = 32ull;
			bytes += n_slots * static_cast<uint64_t>(cfg.n_heads) * kMaxSplitK *
				 (static_cast<uint64_t>(cfg.head_dim) + 2ull) * sizeof(float);
		}

		if (has_linear_layers(cfg)) {
			bytes += cap * (2ull * cfg.ssm_qkv_dim + 2ull * cfg.ssm_inner_dim +
					2ull * cfg.ssm_val_heads) * sizeof(float);
		}
		if (!cfg.is_moe() && cfg.d_ff > 0u)
			bytes += 2ull * cap * cfg.d_ff * sizeof(float);
		if (cfg.has_mhc()) {
			const uint64_t lr = std::max<uint32_t>(1u, cfg.hc_low_rank);
			bytes += cap * (res_d + 2ull * lr + 3ull * cfg.hc_mult) * sizeof(float);
		}
		if (cfg.indexer_n_heads > 0u && cfg.indexer_head_dim > 0u && cfg.indexer_kpool > 0u) {
			const uint64_t max_blk = static_cast<uint64_t>(ctx_len) / cfg.indexer_kpool + 2ull;
			const uint64_t sel_blk = std::max<uint64_t>(1ull, cfg.indexer_top_k / cfg.indexer_kpool);
			bytes += cap * (static_cast<uint64_t>(cfg.indexer_n_heads) * cfg.indexer_head_dim +
					cfg.indexer_head_dim + max_blk) * sizeof(float);
			bytes += cap * (sel_blk + 1ull) * sizeof(uint32_t);
		}
		if (cfg.has_ple()) {
			const uint64_t emb_dim = static_cast<uint64_t>(cfg.ple_n_heads) * cfg.ple_head_dim;
			const uint64_t n_ple = std::max<size_t>(1u, cfg.ple_layers.size());
			bytes += n_ple * cap * emb_dim * sizeof(float);
			bytes += cap * 4ull * res_d * sizeof(float);
		}
		if (has_head) {
			const uint64_t logit_rows = std::max<uint64_t>(
				{1ull,
				 static_cast<uint64_t>(opts.draft_tokens) + 1ull,
				 static_cast<uint64_t>(effective_batch_slots(opts))});
			bytes += logit_rows * cfg.vocab_size * sizeof(float);
		}
	}

	return bytes;
}

double resolve_hip_budget_bytes(const EngineOptions &opts)
{
	const float budget_gb =
		(std::isfinite(opts.hip_vram_budget_gb) && opts.hip_vram_budget_gb > 0.0f)
			? opts.hip_vram_budget_gb
			: 28.0f;
	return static_cast<double>(std::max(1.0f, budget_gb)) * 1e9 * 0.90;
}

uint32_t resolve_auto_kv_pool_tokens(const ModelStore &store,
				     const ModelConfig &cfg,
				     const EngineOptions &opts,
				     uint32_t ctx_len,
				     uint32_t effective_slots,
				     bool hip_owns_layers,
				     uint32_t hip_layer_start,
				     uint32_t hip_layer_end,
				     bool hip_has_embed,
				     bool hip_has_head,
				     uint32_t hip_offloaded_experts = 0u)
{
	if (opts.kv_pool_tokens > 0u)
		return opts.kv_pool_tokens;

	const uint64_t slots = std::max<uint64_t>(1ull, static_cast<uint64_t>(effective_slots));
	uint64_t desired = slots * static_cast<uint64_t>(ctx_len);

	if (hip_owns_layers && hip_layer_end > hip_layer_start && effective_slots > 1u) {
		uint64_t n_hip_full = 0u;
		for (uint32_t l = hip_layer_start; l < hip_layer_end && l < cfg.n_layers; l++) {
			if (cfg.layer_kind(l) == LayerKind::FullAttention)
				n_hip_full++;
		}
		if (n_hip_full > 0u) {
			const uint32_t hist_slots = (opts.mode == ExecMode::Speculative)
						    ? (opts.draft_tokens + 1u) : 0u;
			const std::vector<uint64_t> per_layer_w = estimate_layer_bytes(store, cfg.n_layers);
			uint64_t fixed_bytes = estimate_scratch_vram_bytes(
				cfg, opts, /*experts_only=*/false, hip_has_head, ctx_len);
			if (hip_has_embed) {
				if (const TensorView *emb = store.find_tensor("token_embd.weight"))
					fixed_bytes += emb->nbytes;
			}
			if (hip_has_head)
				fixed_bytes += estimate_head_weight_bytes(store, cfg, hip_has_embed);

			uint64_t owned_layer_w = 0u;
			for (uint32_t l = hip_layer_start; l < hip_layer_end && l < cfg.n_layers; l++) {
				owned_layer_w += per_layer_w[l];
				fixed_bytes += estimate_layer_state_vram_bytes(
					cfg, l, ctx_len, hist_slots, effective_slots, opts,
					/*include_paged_kv=*/false);
			}
			if (hip_offloaded_experts > 0u && cfg.n_experts > 0u) {
				const uint64_t total_exp_b = estimate_total_expert_bytes(store, cfg.n_layers);
				const uint64_t off_b = (total_exp_b * hip_offloaded_experts) / cfg.n_experts;
				if (owned_layer_w > off_b)
					owned_layer_w -= off_b;
				else
					owned_layer_w = 0u;
			}
			fixed_bytes += owned_layer_w;

			const uint64_t k_rb = kv_row_bytes(opts.kv_type_k, cfg.head_dim);
			const uint64_t v_rb = kv_row_bytes(opts.kv_type_v, cfg.head_dim);
			const uint64_t per_block_bytes = n_hip_full * static_cast<uint64_t>(cfg.n_kv_heads) *
							 static_cast<uint64_t>(kKvBlockSize) * (k_rb + v_rb);
			const double budget_bytes = resolve_hip_budget_bytes(opts);
			const uint64_t floor_tokens = std::max<uint64_t>(
				static_cast<uint64_t>(ctx_len), slots * 256ull);
			if (per_block_bytes > 0u) {
				uint64_t max_toks = 0u;
				if (budget_bytes > static_cast<double>(fixed_bytes)) {
					const uint64_t max_blks = static_cast<uint64_t>(
						(budget_bytes - static_cast<double>(fixed_bytes)) /
						static_cast<double>(per_block_bytes));
					max_toks = max_blks * static_cast<uint64_t>(kKvBlockSize);
				}
				desired = std::min<uint64_t>(desired, std::max<uint64_t>(floor_tokens, max_toks));
			}
		}
	}

	return static_cast<uint32_t>(std::min<uint64_t>(desired, 0xFFFFFFFFULL));
}

int sync_shared_direction(cinder_metal_buf_t *shared,
			  BackendKind src,
			  BackendKind dst,
			  size_t offset,
			  size_t bytes)
{
	if (!shared || bytes == 0u)
		return 0;
	if (src == BackendKind::Metal && dst != BackendKind::Metal)
		return cinder_metal_buf_sync_to_r9700(shared, offset, bytes);
	if (src != BackendKind::Metal && dst == BackendKind::Metal)
		return cinder_metal_buf_sync_to_metal(shared, offset, bytes);
	cinder_metal_barrier_publish();
	return 0;
}

bool store_has_mtp_block(const ModelStore &store, const ModelConfig &cfg)
{
	if (cfg.has_mtp())
		return true;
	if (store.find_tensor("blk." + std::to_string(cfg.mtp_layer_idx()) + ".nextn.eh_proj.weight") != nullptr)
		return true;
	if (store.find_tensor("blk.0.nextn.eh_proj.weight") != nullptr)
		return true;
	return false;
}

inline bool is_req_cancelled(const GenerateRequest &req)
{
	return req.cancel_flag != nullptr && req.cancel_flag->load(std::memory_order_relaxed);
}

inline bool is_req_stopped(const GenerateRequest &req, const RunStats &stats)
{
	return stats.stopped_by_sequence || is_req_cancelled(req);
}

inline EngineOptions effective_opts_for(const EngineOptions &base, const GenerateRequest &req)
{
	EngineOptions eff = base;
	if (req.temperature >= 0.0f)
		eff.temperature = req.temperature;
	if (req.top_p > 0.0f)
		eff.top_p = req.top_p;
	if (req.top_k >= 0)
		eff.top_k = static_cast<uint32_t>(req.top_k);
	if (req.has_seed)
		eff.seed = req.seed;
	return eff;
}

size_t compute_prefill_decode_slot_stride(const ModelConfig &cfg,
					  const ComputeBackend *backend,
					  uint32_t context_len)
{
	constexpr size_t kMaxFullSlot = 4u * 1024u * 1024u;
	size_t stride = CINDER_METAL_PAGE_SIZE;

	for (uint32_t l = 0; l < cfg.n_layers; l++) {
		if (cfg.layer_kind(l) == LayerKind::LinearAttention) {
			stride = std::max(stride, backend->layer_state_bytes(l, 1u));
		} else {
			size_t full_bytes = backend->layer_state_bytes(l, context_len);
			size_t capped = std::min(full_bytes, kMaxFullSlot);
			size_t one_tok = backend->layer_state_bytes(l, 1u);
			stride = std::max(stride, std::max(capped, one_tok));
		}
	}
	return align_up(stride, CINDER_METAL_PAGE_SIZE);
}

int ring_acquire_write_cancelable(cinder_metal_ring_t *ring,
				  std::atomic<bool> &failed,
				  struct cinder_metal_ring_slot *out_slot)
{
	constexpr uint64_t kPollNs = 10'000'000ULL; /* 10 ms */
	for (;;) {
		if (failed.load(std::memory_order_acquire))
			return -ECANCELED;
		int rc = cinder_metal_ring_acquire_write(ring, kPollNs, out_slot);
		if (rc == 0)
			return 0;
		if (rc == -ETIMEDOUT || rc == -EAGAIN)
			continue;
		return rc;
	}
}

int ring_acquire_read_cancelable(cinder_metal_ring_t *ring,
				 std::atomic<bool> &failed,
				 struct cinder_metal_ring_slot *out_slot)
{
	constexpr uint64_t kPollNs = 10'000'000ULL; /* 10 ms */
	for (;;) {
		if (failed.load(std::memory_order_acquire))
			return -ECANCELED;
		int rc = cinder_metal_ring_acquire_read(ring, kPollNs, out_slot);
		if (rc == 0)
			return 0;
		if (rc == -ETIMEDOUT || rc == -EAGAIN)
			continue;
		return rc;
	}
}

} /* anonymous namespace */

uint32_t resolve_split_layer(const ModelStore &store,
			     const ModelConfig &cfg,
			     const EngineOptions &opts)
{
	if (cfg.n_layers < 2u)
		return cfg.n_layers;
	if (opts.split_layer > 0u && opts.split_layer < cfg.n_layers)
		return opts.split_layer;

	const bool first_is_hip  = (opts.first_gpu == GpuChoice::Hip);
	const bool second_is_hip = (opts.second_gpu == GpuChoice::Hip);
	if (first_is_hip == second_is_hip)
		return std::max<uint32_t>(1u, cfg.n_layers / 2u);

	const double budget_bytes = resolve_hip_budget_bytes(opts);
	const uint32_t ctx_len    = effective_context_len(cfg, opts);
	const uint32_t n_slots    = effective_batch_slots(opts);
	const uint32_t hist_slots = (opts.mode == ExecMode::Speculative)
				    ? (opts.draft_tokens + 1u) : 0u;
	const uint32_t max_split  = cfg.n_layers - 1u;

	const std::vector<uint64_t> per_layer_w = estimate_layer_bytes(store, cfg.n_layers);
	std::vector<uint64_t> per_layer_total(cfg.n_layers, 0u);
	uint64_t all_layers_bytes = 0u;
	for (uint32_t l = 0; l < cfg.n_layers; l++) {
		const uint64_t st_b = estimate_layer_state_vram_bytes(
			cfg, l, ctx_len, hist_slots, n_slots, opts);
		per_layer_total[l] = per_layer_w[l] + st_b;
		all_layers_bytes += per_layer_total[l];
	}

	const uint64_t scratch_bytes = estimate_scratch_vram_bytes(
		cfg, opts, /*experts_only=*/false, /*has_head=*/second_is_hip, ctx_len);

	if (first_is_hip) {
		uint64_t fixed_bytes = scratch_bytes;
		if (const TensorView *emb = store.find_tensor("token_embd.weight"))
			fixed_bytes += emb->nbytes;

		if (static_cast<double>(fixed_bytes + all_layers_bytes) <= budget_bytes) {
			const uint32_t bw_cap = static_cast<uint32_t>(
				std::lround(0.35 * static_cast<double>(cfg.n_layers)));
			return std::clamp<uint32_t>(bw_cap, 1u, max_split);
		}

		uint64_t accum = fixed_bytes;
		uint32_t split = 0u;
		for (uint32_t l = 0; l < max_split; l++) {
			if (static_cast<double>(accum + per_layer_total[l]) > budget_bytes)
				break;
			accum += per_layer_total[l];
			split = l + 1u;
		}
		return std::clamp<uint32_t>(split, 1u, max_split);
	}

	/* second_is_hip && !first_is_hip: HIP hosts tail layers [split, n_layers) + head */
	const uint64_t fixed_bytes = scratch_bytes +
				     estimate_head_weight_bytes(store, cfg, /*has_embed=*/false);
	if (static_cast<double>(fixed_bytes + all_layers_bytes) <= budget_bytes) {
		const uint32_t hip_layers = std::clamp<uint32_t>(
			static_cast<uint32_t>(std::lround(0.35 * static_cast<double>(cfg.n_layers))),
			1u, max_split);
		return std::clamp<uint32_t>(cfg.n_layers - hip_layers, 1u, max_split);
	}

	uint64_t accum = fixed_bytes;
	uint32_t hip_layers = 0u;
	for (uint32_t l = cfg.n_layers; l-- > 1u; ) {
		if (static_cast<double>(accum + per_layer_total[l]) > budget_bytes)
			break;
		accum += per_layer_total[l];
		hip_layers++;
	}
	hip_layers = std::clamp<uint32_t>(hip_layers, 1u, max_split);
	return std::clamp<uint32_t>(cfg.n_layers - hip_layers, 1u, max_split);
}

uint32_t resolve_hip_experts(const ModelStore &store,
			     const ModelConfig &cfg,
			     const EngineOptions &opts)
{
	const uint32_t max_exp = (cfg.n_experts > 1u) ? (cfg.n_experts - 1u) : 1u;
	double ratio = 0.35;

	if (std::isfinite(opts.expert_ratio) && opts.expert_ratio > 0.0f) {
		ratio = std::clamp(static_cast<double>(opts.expert_ratio), 0.0, 1.0);
	} else {
		const bool first_is_hip  = (opts.first_gpu == GpuChoice::Hip);
		const bool second_is_hip = (opts.second_gpu == GpuChoice::Hip);
		const uint64_t total_exp_bytes = estimate_total_expert_bytes(store, cfg.n_layers);

		if (total_exp_bytes > 0u && first_is_hip != second_is_hip) {
			const double budget_bytes = resolve_hip_budget_bytes(opts);
			const uint32_t ctx_len    = effective_context_len(cfg, opts);

			if (second_is_hip) {
				/* HIP is expert worker: fits worker experts + expert-only scratch */
				const uint64_t scratch_b = estimate_scratch_vram_bytes(
					cfg, opts, /*experts_only=*/true, /*has_head=*/false, ctx_len);
				const double avail = std::max(0.0, budget_bytes - static_cast<double>(scratch_b));
				ratio = std::min(0.35, avail / static_cast<double>(total_exp_bytes));
			} else {
				/* HIP is trunk: hosts embed, head, non-expert layer weights, states, scratch + local experts */
				uint64_t trunk_fixed = estimate_scratch_vram_bytes(
					cfg, opts, /*experts_only=*/false, /*has_head=*/true, ctx_len);
				if (const TensorView *emb = store.find_tensor("token_embd.weight"))
					trunk_fixed += emb->nbytes;
				trunk_fixed += estimate_head_weight_bytes(store, cfg, /*has_embed=*/true);

				const std::vector<uint64_t> per_layer_w = estimate_layer_bytes(store, cfg.n_layers);
				const uint32_t n_slots = effective_batch_slots(opts);
				uint64_t all_layer_w = 0u;
				for (uint32_t l = 0; l < cfg.n_layers; l++) {
					all_layer_w += per_layer_w[l];
					trunk_fixed += estimate_layer_state_vram_bytes(
						cfg, l, ctx_len, 0u, n_slots, opts);
				}
				if (all_layer_w > total_exp_bytes)
					trunk_fixed += (all_layer_w - total_exp_bytes);

				const double avail_for_hip_exp = std::max(
					0.0, budget_bytes - static_cast<double>(trunk_fixed));
				const double max_hip_frac = std::clamp(
					avail_for_hip_exp / static_cast<double>(total_exp_bytes), 0.0, 1.0);
				/* Worker ratio must absorb whatever experts do not fit in HIP trunk VRAM */
				const double min_worker_ratio = 1.0 - max_hip_frac;
				ratio = std::max(0.35, min_worker_ratio);
			}
		}
	}

	const long n = std::lround(ratio * static_cast<double>(cfg.n_experts));
	const uint32_t clamped = (n <= 1) ? 1u : std::min<uint32_t>(static_cast<uint32_t>(n), max_exp);
	return clamped;
}

DualGpuEngine::DualGpuEngine() = default;

DualGpuEngine::~DualGpuEngine()
{
	shutdown();
}

void DualGpuEngine::sync_backends()
{
	if (primary_) {
		(void)primary_->bind_thread();
		(void)primary_->sync();
	}
	if (secondary_) {
		(void)secondary_->bind_thread();
		(void)secondary_->sync();
	}
}

void DualGpuEngine::shutdown()
{
	/* Stop batcher worker before draining GPU queues and tearing down shared arena / backends */
	batcher_.reset();
	/*
	 * Drain all GPU queues BEFORE resetting the ring or releasing the shared
	 * zero-copy arena (cinder_metal_ring_reset / cinder_metal_buf_destroy
	 * require idle GPUs so no in-flight DMA/compute touches r9700_gpuva or MTLBuffer).
	 */
	sync_backends();
	/* Strict reverse teardown: ring -> shared buf -> backends -> metal ctx -> ggufs */
	if (ring_) {
		(void)cinder_metal_ring_reset(ring_);
		(void)cinder_metal_ring_destroy(ring_);
		ring_ = nullptr;
	}
	if (shared_) {
		(void)cinder_metal_buf_destroy(shared_);
		shared_ = nullptr;
	}
	secondary_.reset();
	primary_.reset();
	if (mctx_) {
		cinder_metal_ctx_destroy(mctx_);
		mctx_ = nullptr;
	}
	draft_store_.reset();
	store_.reset();
	prefix_cache_.reset();
	shared_zero_copy_     = false;
	effective_slots_      = 1u;
	resolved_split_layer_ = 0u;
	resolved_hip_experts_ = 0u;
	expert_in_offset_       = 0u;
	expert_route_offset_    = 0u;
	expert_out_offset_      = 0u;
	effective_kv_seq_limit_ = 0u;
	{
		std::lock_guard<std::mutex> lk(kv_stats_mu_);
		cached_kv_stats_ = KvPoolStats{};
	}
}

PrefixCacheStats DualGpuEngine::prefix_cache_stats() const
{
	return prefix_cache_ ? prefix_cache_->stats() : PrefixCacheStats{};
}

void DualGpuEngine::clear_prefix_cache()
{
	if (prefix_cache_)
		prefix_cache_->clear();
}

int DualGpuEngine::prefill_chunks(ComputeBackend *backend,
				  const ModelConfig &cfg,
				  const std::vector<int32_t> &prompt_ids,
				  uint32_t start_pos,
				  uint32_t end_pos,
				  uint32_t layer_start,
				  uint32_t layer_end,
				  uint32_t &last_n_out,
				  const std::atomic<bool> *cancel_flag)
{
	const uint32_t chunk = std::max<uint32_t>(1u, opts_.prefill_chunk);
	uint32_t pos = start_pos;
	uint32_t last_n = 0u;
	while (pos < end_pos) {
		if (cancel_flag && cancel_flag->load(std::memory_order_relaxed))
			return -ECANCELED;
		const uint32_t n = std::min(chunk, end_pos - pos);
		int rc = cfg.has_ple() ? backend->set_ple_tokens(prompt_ids.data() + pos, pos, n) : 0;
		if (rc == 0)
			rc = backend->embed_tokens(prompt_ids.data() + pos, n);
		if (rc == 0)
			rc = backend->run_layer_range(layer_start, layer_end, pos, n);
		if (rc != 0)
			return rc;
		pos += n;
		last_n = n;
	}
	last_n_out = last_n;
	return 0;
}

bool DualGpuEngine::emit_token(int32_t tok_id,
			       const GenerateRequest &req,
			       RunStats &stats,
			       const TokenCallback &on_token) const
{
	stats.generated_ids.push_back(tok_id);
	stats.generated_tokens++;
	if (on_token)
		on_token(tok_id, tok_.decode_token(tok_id));
	if (tok_.is_eos(tok_id) || stats.generated_tokens >= req.max_tokens || is_req_stopped(req, stats)) {
		if (is_req_cancelled(req))
			stats.cancelled = true;
		return true;
	}
	return false;
}

void DualGpuEngine::save_prefix_snapshot(const std::vector<int32_t> &toks,
					 uint32_t seq_n,
					 bool include_secondary,
					 bool is_mtp,
					 const uint8_t *mtp_boundary_h,
					 size_t mtp_boundary_bytes)
{
	if (!prefix_cache_ || !prefix_cache_->enabled() ||
	    seq_n == 0u || seq_n >= opts_.context_len || toks.size() < seq_n)
		return;
	StateSnapshot ps, ss;
	if (primary_->bind_thread() != 0 ||
	    primary_->capture_state_snapshot(seq_n, 0u, ps) != 0 || ps.empty())
		return;
	if (include_secondary && secondary_) {
		const uint32_t mtp_n = (is_mtp && seq_n > 0u) ? (seq_n - 1u) : 0u;
		if (secondary_->bind_thread() != 0 ||
		    secondary_->capture_state_snapshot(is_mtp ? 0u : seq_n, mtp_n, ss) != 0 ||
		    ss.empty())
			return;
		if (is_mtp && mtp_boundary_h && mtp_boundary_bytes > 0u)
			ss.mtp_boundary_h.assign(mtp_boundary_h, mtp_boundary_h + mtp_boundary_bytes);
	}
	std::vector<int32_t> key(toks.begin(), toks.begin() + seq_n);
	prefix_cache_->insert(std::move(key), std::move(ps), std::move(ss));
}

int DualGpuEngine::decode_single_backend(ComputeBackend *backend,
					 int32_t cur_tok,
					 uint32_t &pos,
					 std::vector<int32_t> *processed,
					 const GenerateRequest &req,
					 const EngineOptions &eff,
					 std::vector<float> &logits,
					 std::mt19937_64 &rng,
					 RunStats &stats,
					 const TokenCallback &on_token,
					 const char *err_prefix,
					 std::string *err)
{
	const uint32_t eff_ctx_len = effective_kv_seq_limit();
	const auto t_dec0 = SteadyClock::now();
	while (stats.generated_tokens < req.max_tokens && pos < eff_ctx_len) {
		if (is_req_stopped(req, stats)) {
			if (is_req_cancelled(req))
				stats.cancelled = true;
			break;
		}
		int rc = 0;
		if (cfg_.has_ple())
			rc = backend->set_ple_tokens(&cur_tok, pos, 1u);
		if (rc == 0)
			rc = backend->embed_tokens(&cur_tok, 1u);
		if (rc == 0)
			rc = backend->run_layer_range(0u, cfg_.n_layers, pos, 1u);
		if (rc == 0)
			rc = backend->final_norm_and_lm_head(1u, true, logits.data());
		if (rc == 0)
			rc = backend->sync();
		if (rc != 0) {
			set_err(err, std::string(err_prefix) + " (" + std::to_string(rc) + ")");
			return rc;
		}
		if (processed)
			processed->push_back(cur_tok);
		pos++;
		if ((pos & (kKvBlockSize - 1u)) == 1u)
			refresh_kv_pool_stats();

		if (opts_.dump_logits)
			stats.last_logits = logits;

		cur_tok = sample_token(logits.data(), cfg_.vocab_size, eff, rng);
		if (emit_token(cur_tok, req, stats, on_token))
			break;
	}
	const auto t_dec1 = SteadyClock::now();
	stats.decode_ms = elapsed_ms(t_dec0, t_dec1);
	return 0;
}

int DualGpuEngine::submit_batch_request(BatchSubmitItem item)
{
	if (!batcher_)
		return -ENOTSUP;
	return batcher_->submit(std::move(item));
}

bool DualGpuEngine::step_batch(std::string *err, bool has_external_waiters)
{
	if (!batcher_)
		return false;
	return batcher_->step_once(err, has_external_waiters);
}

void DualGpuEngine::cancel_all_batch_requests()
{
	if (batcher_)
		batcher_->cancel_all();
}

BatchRuntimeStatus DualGpuEngine::batch_status() const
{
	if (!batcher_) {
		BatchRuntimeStatus st{};
		st.max_slots = effective_slots_;
		return st;
	}
	return batcher_->status();
}

uint32_t DualGpuEngine::compute_effective_kv_seq_limit() const
{
	uint32_t min_total = 0u;
	if (primary_) {
		const KvPoolStats ps = primary_->kv_pool_stats();
		if (ps.total_blocks > 0u)
			min_total = ps.total_blocks;
	}
	if ((opts_.mode == ExecMode::LayerSplit ||
	     opts_.mode == ExecMode::PrefillDecode ||
	     (opts_.mode == ExecMode::Speculative && opts_.draft_mode == DraftMode::External)) &&
	    secondary_) {
		const KvPoolStats ss = secondary_->kv_pool_stats();
		if (ss.total_blocks > 0u)
			min_total = (min_total > 0u) ? std::min(min_total, ss.total_blocks) : ss.total_blocks;
	}
	if (min_total == 0u)
		return opts_.context_len;
	const uint64_t pool_toks = static_cast<uint64_t>(min_total) * kKvBlockSize;
	return static_cast<uint32_t>(std::min<uint64_t>(opts_.context_len, pool_toks));
}

void DualGpuEngine::refresh_kv_pool_stats()
{
	KvPoolStats st{};
	if (primary_) {
		st = primary_->kv_pool_stats();
		if (st.total_blocks == 0u && opts_.mode == ExecMode::LayerSplit && secondary_) {
			KvPoolStats sec = secondary_->kv_pool_stats();
			if (sec.total_blocks > 0u)
				st = sec;
		}
	}
	std::lock_guard<std::mutex> lk(kv_stats_mu_);
	cached_kv_stats_ = st;
}

KvPoolRuntimeStats DualGpuEngine::kv_pool_stats() const
{
	KvPoolRuntimeStats out{};
	{
		std::lock_guard<std::mutex> lk(kv_stats_mu_);
		out.pool = cached_kv_stats_;
	}
	if (batcher_)
		out.preemptions = batcher_->preemptions_total();
	return out;
}

std::unique_ptr<ComputeBackend> DualGpuEngine::make_backend(GpuChoice choice, std::string *err)
{
	switch (choice) {
	case GpuChoice::Cpu:
		return create_cpu_backend();

	case GpuChoice::Metal: {
		if (!mctx_) {
			int rc = cinder_metal_ctx_create(&mctx_);
			if (rc != 0 || !mctx_) {
				set_err(err, "cinder_metal_ctx_create failed (" + std::to_string(rc) + ")");
				return nullptr;
			}
		}
		auto b = create_metal_backend(mctx_);
		if (!b)
			set_err(err, "create_metal_backend returned null");
		return b;
	}

	case GpuChoice::Hip: {
		auto b = create_hip_backend(opts_.hip_lib_path, opts_.hsaco_path);
		if (!b)
			set_err(err, "create_hip_backend returned null");
		return b;
	}
	}

	set_err(err, "unknown GpuChoice");
	return nullptr;
}

int DualGpuEngine::alloc_shared_arena(size_t arena_bytes,
				      uint32_t slot_count,
				      size_t slot_stride,
				      std::string *err)
{
	if (slot_count == 0u || slot_count > CINDER_METAL_RING_MAX_SLOTS) {
		set_err(err, "invalid ring slot_count");
		return -EINVAL;
	}

	slot_stride = align_up(std::max<size_t>(slot_stride, CINDER_METAL_PAGE_SIZE),
			       CINDER_METAL_PAGE_SIZE);
	const size_t min_arena = slot_stride * static_cast<size_t>(slot_count);
	arena_bytes = align_up(std::max(arena_bytes, min_arena), CINDER_METAL_PAGE_SIZE);

	if (!mctx_) {
		int rc = cinder_metal_ctx_create(&mctx_);
		if (rc != 0 || !mctx_) {
			set_err(err, "cinder_metal_ctx_create failed for shared arena (" +
					     std::to_string(rc) + ")");
			return rc != 0 ? rc : -ENODEV;
		}
	}

	const struct cinder_metal_hip_fns *hip_fns = nullptr;
	if (primary_ && primary_->hip_alloc_fns())
		hip_fns = primary_->hip_alloc_fns();
	else if (secondary_ && secondary_->hip_alloc_fns())
		hip_fns = secondary_->hip_alloc_fns();

	const uint32_t flags = opts_.force_staged
				       ? CINDER_METAL_FLAG_FORCE_STAGED
				       : CINDER_METAL_FLAG_ALLOW_STAGED;

	int rc = 0;
	if (hip_fns) {
		rc = cinder_metal_hip_alloc(mctx_, hip_fns, arena_bytes, flags, &shared_);
		if (rc != 0) {
			set_err(err, "cinder_metal_hip_alloc failed (" + std::to_string(rc) + ")");
			return rc;
		}
	} else {
		void *ptr = mmap(nullptr, arena_bytes, PROT_READ | PROT_WRITE,
				 MAP_PRIVATE | MAP_ANON, -1, 0);
		if (ptr == MAP_FAILED) {
			set_err(err, "mmap failed for host shared arena");
			return -ENOMEM;
		}
		std::memset(ptr, 0, arena_bytes);
		rc = cinder_metal_buf_wrap(mctx_, ptr, 0u, arena_bytes, flags,
					   munmap_backing_free, nullptr, &shared_);
		if (rc != 0) {
			(void)munmap(ptr, arena_bytes);
			set_err(err, "cinder_metal_buf_wrap failed (" + std::to_string(rc) + ")");
			return rc;
		}
	}

	rc = cinder_metal_ring_create_for_buf(shared_, slot_count, slot_stride, &ring_);
	if (rc != 0) {
		(void)cinder_metal_buf_destroy(shared_);
		shared_ = nullptr;
		set_err(err, "cinder_metal_ring_create_for_buf failed (" + std::to_string(rc) + ")");
		return rc;
	}

	if (shared_) {
		struct cinder_metal_buf_info info;
		if (cinder_metal_buf_get_info(shared_, &info) == 0)
			shared_zero_copy_ = info.is_zero_copy;
	}
	return 0;
}

int DualGpuEngine::init(const EngineOptions &opts, std::string *err)
{
	shutdown();
	opts_ = opts;

	if (opts_.model_path.empty()) {
		set_err(err, "model_path is empty");
		return -EINVAL;
	}
	if (!std::isfinite(opts_.hip_vram_budget_gb) || opts_.hip_vram_budget_gb <= 0.0f) {
		set_err(err, "hip_vram_budget_gb must be finite and > 0");
		return -EINVAL;
	}
	if (!std::isfinite(opts_.expert_ratio) || opts_.expert_ratio < 0.0f ||
	    opts_.expert_ratio > 1.0f) {
		set_err(err, "expert_ratio must be finite and in [0, 1]");
		return -EINVAL;
	}
	if (opts_.prefill_chunk == 0u)
		opts_.prefill_chunk = 128u;
	if (opts_.draft_tokens == 0u)
		opts_.draft_tokens = 4u;

	int rc = open_model_store(opts_.model_path, store_, err);
	if (rc != 0 || !store_) {
		shutdown();
		return rc != 0 ? rc : -EIO;
	}

	rc = store_->parse_model_config(cfg_, err);
	if (rc != 0) {
		shutdown();
		return rc;
	}

	rc = store_->load_tokenizer(tok_, err);
	if (rc != 0) {
		shutdown();
		return rc;
	}

	if (opts_.prefix_cache_slots > 0u && opts_.prefix_cache_mb > 0u) {
		prefix_cache_ = std::make_unique<PrefixCache>(
			opts_.prefix_cache_slots,
			opts_.prefix_cache_mb * 1024ull * 1024ull);
	}

	if (opts_.context_len == 0u)
		opts_.context_len = cfg_.max_seq_len > 0u ? cfg_.max_seq_len : 2048u;
	else if (cfg_.max_seq_len > 0u && opts_.context_len > cfg_.max_seq_len)
		opts_.context_len = cfg_.max_seq_len;

	effective_slots_     = effective_batch_slots(opts_);
	opts_.max_batch_size = effective_slots_;

	if (!kv_type_valid_for_head_dim(opts_.kv_type_k, cfg_.head_dim) ||
	    !kv_type_valid_for_head_dim(opts_.kv_type_v, cfg_.head_dim)) {
		set_err(err, "quantized KV cache (q8_0/q4_0) requires head_dim % 32 == 0");
		shutdown();
		return -EINVAL;
	}

	switch (opts_.mode) {
	case ExecMode::SingleCpu:
	case ExecMode::SingleMetal:
	case ExecMode::SingleHip: {
		GpuChoice choice = GpuChoice::Cpu;
		if (opts_.mode == ExecMode::SingleMetal)
			choice = GpuChoice::Metal;
		else if (opts_.mode == ExecMode::SingleHip)
			choice = GpuChoice::Hip;

		primary_ = make_backend(choice, err);
		if (!primary_) {
			shutdown();
			return -EIO;
		}
		rc = primary_->load_model(*store_, cfg_, 0u, cfg_.n_layers, true, true);
		if (rc != 0) {
			set_err(err, "primary load_model failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}
		const uint32_t pool_tokens = resolve_auto_kv_pool_tokens(
			*store_, cfg_, opts_, opts_.context_len, effective_slots_,
			choice == GpuChoice::Hip, 0u, cfg_.n_layers, true, true);
		const KvPoolConfig kv_cfg{opts_.context_len, effective_slots_, pool_tokens,
					  opts_.kv_type_k, opts_.kv_type_v};
		rc = primary_->alloc_state_paged(kv_cfg);
		if (rc != 0) {
			set_err(err, "primary alloc_state_paged failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}
		break;
	}

	case ExecMode::LayerSplit: {
		if (cfg_.n_layers < 2u) {
			set_err(err, "layer-split requires at least 2 layers");
			shutdown();
			return -EINVAL;
		}
		if (opts_.split_layer >= cfg_.n_layers) {
			set_err(err, "split_layer must be < n_layers");
			shutdown();
			return -EINVAL;
		}
		resolved_split_layer_ = resolve_split_layer(*store_, cfg_, opts_);

		primary_   = make_backend(opts_.first_gpu, err);
		secondary_ = make_backend(opts_.second_gpu, err);
		if (!primary_ || !secondary_) {
			shutdown();
			return -EIO;
		}

		rc = primary_->load_model(*store_, cfg_, 0u, resolved_split_layer_, true, false);
		if (rc != 0) {
			set_err(err, "layer-split primary load_model failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}
		rc = secondary_->load_model(*store_, cfg_, resolved_split_layer_, cfg_.n_layers, false, true);
		if (rc != 0) {
			set_err(err, "layer-split secondary load_model failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}

		const bool hip_first  = (opts_.first_gpu == GpuChoice::Hip);
		const bool hip_second = (opts_.second_gpu == GpuChoice::Hip);
		const bool hip_owns   = hip_first || hip_second;
		const uint32_t hip_l0 = hip_first ? 0u : resolved_split_layer_;
		const uint32_t hip_l1 = hip_second ? cfg_.n_layers : resolved_split_layer_;
		const uint32_t pool_tokens = resolve_auto_kv_pool_tokens(
			*store_, cfg_, opts_, opts_.context_len, effective_slots_,
			hip_owns, hip_l0, hip_l1, hip_first, hip_second);
		const KvPoolConfig kv_cfg{opts_.context_len, effective_slots_, pool_tokens,
					  opts_.kv_type_k, opts_.kv_type_v};
		rc = primary_->alloc_state_paged(kv_cfg);
		if (rc == 0)
			rc = secondary_->alloc_state_paged(kv_cfg);
		if (rc != 0) {
			set_err(err, "layer-split alloc_state_paged failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}

		/* Keep LayerSplit 4-slot arena inside a single 64 MiB Cinder DART slab. */
		constexpr size_t kMaxLayerSplitSlot = 16u * 1024u * 1024u;
		const size_t elem_bytes = opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
		const size_t per_tok_bytes = static_cast<size_t>(cfg_.residual_dim()) * elem_bytes;
		if (per_tok_bytes > 0u) {
			const uint32_t max_chunk = std::max<uint32_t>(
				1u, static_cast<uint32_t>(kMaxLayerSplitSlot / per_tok_bytes));
			if (opts_.prefill_chunk > max_chunk)
				opts_.prefill_chunk = max_chunk;
		}
		const size_t max_toks = std::max<size_t>(opts_.prefill_chunk, effective_slots_);
		const size_t raw_slot = max_toks * per_tok_bytes;
		const size_t slot_stride = align_up(std::max<size_t>(raw_slot, CINDER_METAL_PAGE_SIZE),
						    CINDER_METAL_PAGE_SIZE);
		const uint32_t slot_count = 4u;
		rc = alloc_shared_arena(slot_stride * slot_count, slot_count, slot_stride, err);
		if (rc != 0) {
			shutdown();
			return rc;
		}
		break;
	}

	case ExecMode::ExpertSplit: {
		if (!cfg_.is_moe() || cfg_.n_experts < 2u) {
			set_err(err, "expert-split requires a MoE model with at least 2 experts");
			shutdown();
			return -EINVAL;
		}
		resolved_hip_experts_ = resolve_hip_experts(*store_, cfg_, opts_);

		primary_   = make_backend(opts_.first_gpu, err);
		secondary_ = make_backend(opts_.second_gpu, err);
		if (!primary_ || !secondary_) {
			shutdown();
			return -EIO;
		}

		ExpertSlice primary_slice{};
		primary_slice.exp_start    = resolved_hip_experts_;
		primary_slice.exp_end      = cfg_.n_experts;
		primary_slice.experts_only = false;
		primary_slice.load_mtp     = false;

		ExpertSlice worker_slice{};
		worker_slice.exp_start    = 0u;
		worker_slice.exp_end      = resolved_hip_experts_;
		worker_slice.experts_only = true;
		worker_slice.load_mtp     = false;

		rc = primary_->load_model(*store_, cfg_, 0u, cfg_.n_layers, true, true, primary_slice);
		if (rc != 0) {
			set_err(err, "expert-split primary load_model failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}
		rc = secondary_->load_model(*store_, cfg_, 0u, cfg_.n_layers, false, false, worker_slice);
		if (rc != 0) {
			set_err(err, "expert-split worker load_model failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}

		const uint32_t pool_tokens = resolve_auto_kv_pool_tokens(
			*store_, cfg_, opts_, opts_.context_len, effective_slots_,
			opts_.first_gpu == GpuChoice::Hip, 0u, cfg_.n_layers, true, true,
			resolved_hip_experts_);
		const KvPoolConfig kv_cfg{opts_.context_len, effective_slots_, pool_tokens,
					  opts_.kv_type_k, opts_.kv_type_v};
		rc = primary_->alloc_state_paged(kv_cfg);
		if (rc == 0)
			rc = secondary_->alloc_state(opts_.context_len);
		if (rc != 0) {
			set_err(err, "expert-split alloc_state_paged failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}

		/* Keep ExpertSplit shared slab inside a single 64 MiB Cinder DART slab. */
		constexpr size_t kMaxDartSlab = 64u * 1024u * 1024u;
		const size_t elem_bytes = opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
		const size_t per_tok_bytes =
			2u * static_cast<size_t>(cfg_.d_model) * elem_bytes +
			static_cast<size_t>(cfg_.n_experts_used) * (sizeof(int32_t) + sizeof(float));
		const size_t slab_overhead = sizeof(MoeRouteHeader) + 2u * 64u + CINDER_METAL_PAGE_SIZE;
		if (per_tok_bytes > 0u && kMaxDartSlab > slab_overhead) {
			const uint32_t max_chunk = std::max<uint32_t>(
				1u, static_cast<uint32_t>((kMaxDartSlab - slab_overhead) / per_tok_bytes));
			if (opts_.prefill_chunk > max_chunk)
				opts_.prefill_chunk = max_chunk;
		}
		const size_t max_n = std::max<size_t>({1u, opts_.prefill_chunk, effective_slots_});
		const size_t in_bytes = max_n * cfg_.d_model * elem_bytes;
		const size_t route_bytes = sizeof(MoeRouteHeader) +
					   max_n * cfg_.n_experts_used * (sizeof(int32_t) + sizeof(float));
		const size_t out_bytes = in_bytes;

		expert_in_offset_    = 0u;
		expert_route_offset_ = align_up(in_bytes, 64u);
		expert_out_offset_   = align_up(expert_route_offset_ + route_bytes, 64u);
		const size_t slab_bytes = align_up(expert_out_offset_ + out_bytes, CINDER_METAL_PAGE_SIZE);

		rc = alloc_shared_arena(slab_bytes, 1u, slab_bytes, err);
		if (rc != 0) {
			shutdown();
			return rc;
		}
		break;
	}

	case ExecMode::Speculative: {
		if (opts_.draft_mode == DraftMode::Mtp) {
			const ModelStore *mtp_store = store_.get();
			if (!opts_.mtp_model_path.empty()) {
				rc = open_model_store(opts_.mtp_model_path, draft_store_, err);
				if (rc != 0 || !draft_store_) {
					shutdown();
					return rc != 0 ? rc : -EIO;
				}
				rc = draft_store_->parse_model_config(draft_cfg_, err);
				if (rc != 0) {
					shutdown();
					return rc;
				}
				if (draft_cfg_.vocab_size != 0u && draft_cfg_.vocab_size != cfg_.vocab_size) {
					set_err(err, "MTP and target models must share the same vocab_size");
					shutdown();
					return -EINVAL;
				}
				if (draft_cfg_.d_model != cfg_.d_model ||
				    draft_cfg_.residual_dim() != cfg_.residual_dim()) {
					set_err(err, "MTP and target models must share the same d_model and residual_dim");
					shutdown();
					return -EINVAL;
				}
				mtp_store = draft_store_.get();
			} else {
				draft_cfg_ = cfg_;
			}

			if (!store_has_mtp_block(*mtp_store, draft_cfg_)) {
				set_err(err, "speculative --draft-mode mtp requires a checkpoint with nextn MTP tensors");
				shutdown();
				return -EINVAL;
			}

			primary_   = make_backend(opts_.target_gpu, err);
			secondary_ = make_backend(opts_.draft_gpu, err);
			if (!primary_ || !secondary_) {
				shutdown();
				return -EIO;
			}

			rc = primary_->load_model(*store_, cfg_, 0u, cfg_.n_layers, true, true);
			if (rc != 0) {
				set_err(err, "speculative MTP target load_model failed (" + std::to_string(rc) + ")");
				shutdown();
				return rc;
			}

			ExpertSlice mtp_slice{};
			mtp_slice.load_mtp = true;
			rc = secondary_->load_model(*mtp_store, draft_cfg_, 0u, 0u, true, true, mtp_slice);
			if (rc != 0) {
				set_err(err, "speculative MTP draft load_model failed (" + std::to_string(rc) + ")");
				shutdown();
				return rc;
			}

			const uint32_t pool_tokens = resolve_auto_kv_pool_tokens(
				*store_, cfg_, opts_, opts_.context_len, effective_slots_,
				opts_.target_gpu == GpuChoice::Hip, 0u, cfg_.n_layers, true, true);
			const KvPoolConfig kv_cfg{opts_.context_len, effective_slots_, pool_tokens,
						  opts_.kv_type_k, opts_.kv_type_v};
			rc = primary_->alloc_state_paged(kv_cfg);
			if (rc == 0)
				rc = secondary_->alloc_state(opts_.context_len);
			if (rc != 0) {
				set_err(err, "speculative MTP alloc_state_paged failed (" + std::to_string(rc) + ")");
				shutdown();
				return rc;
			}

			/* Keep MTP shared hidden-state slab inside a single 64 MiB Cinder DART slab. */
			constexpr size_t kMaxDartSlab = 64u * 1024u * 1024u;
			const size_t elem_bytes = opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
			const size_t per_row_bytes = static_cast<size_t>(cfg_.residual_dim()) * elem_bytes;
			if (per_row_bytes > 0u && kMaxDartSlab > CINDER_METAL_PAGE_SIZE) {
				const size_t max_rows =
					(kMaxDartSlab - CINDER_METAL_PAGE_SIZE) / per_row_bytes;
				const uint32_t max_chunk =
					(max_rows > 1u) ? static_cast<uint32_t>(max_rows - 1u) : 1u;
				if (opts_.prefill_chunk > max_chunk)
					opts_.prefill_chunk = max_chunk;
			}
			const size_t max_h_rows = std::max<size_t>(
				static_cast<size_t>(opts_.draft_tokens) + 1u,
				static_cast<size_t>(std::max<uint32_t>(1u, opts_.prefill_chunk)) + 1u);
			const size_t h_bytes = max_h_rows * per_row_bytes;
			const size_t slot_stride = align_up(std::max<size_t>(h_bytes, CINDER_METAL_PAGE_SIZE),
							    CINDER_METAL_PAGE_SIZE);
			rc = alloc_shared_arena(slot_stride, 1u, slot_stride, err);
			if (rc != 0) {
				shutdown();
				return rc;
			}
			break;
		}

		/* DraftMode::External */
		if (opts_.draft_model_path.empty()) {
			set_err(err, "speculative mode requires draft_model_path (or --draft-mode mtp)");
			shutdown();
			return -EINVAL;
		}
		rc = open_model_store(opts_.draft_model_path, draft_store_, err);
		if (rc != 0 || !draft_store_) {
			shutdown();
			return rc != 0 ? rc : -EIO;
		}
		rc = draft_store_->parse_model_config(draft_cfg_, err);
		if (rc != 0) {
			shutdown();
			return rc;
		}
		if (draft_cfg_.vocab_size != cfg_.vocab_size) {
			set_err(err, "draft and target models must share the same vocab_size");
			shutdown();
			return -EINVAL;
		}
		if (draft_cfg_.max_seq_len > 0u && opts_.context_len > draft_cfg_.max_seq_len)
			opts_.context_len = draft_cfg_.max_seq_len;

		primary_   = make_backend(opts_.target_gpu, err);
		secondary_ = make_backend(opts_.draft_gpu, err);
		if (!primary_ || !secondary_) {
			shutdown();
			return -EIO;
		}

		rc = primary_->load_model(*store_, cfg_, 0u, cfg_.n_layers, true, true);
		if (rc != 0) {
			set_err(err, "speculative target load_model failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}
		rc = secondary_->load_model(*draft_store_, draft_cfg_, 0u, draft_cfg_.n_layers, true, true);
		if (rc != 0) {
			set_err(err, "speculative draft load_model failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}

		const uint32_t pool_tokens = resolve_auto_kv_pool_tokens(
			*store_, cfg_, opts_, opts_.context_len, effective_slots_,
			opts_.target_gpu == GpuChoice::Hip, 0u, cfg_.n_layers, true, true);
		const KvPoolConfig target_kv_cfg{opts_.context_len, effective_slots_, pool_tokens,
						 opts_.kv_type_k, opts_.kv_type_v};
		const bool draft_quant_ok = (draft_cfg_.head_dim > 0u && (draft_cfg_.head_dim % 32u) == 0u);
		const KvPoolConfig draft_kv_cfg{opts_.context_len, 1u, opts_.context_len,
						draft_quant_ok ? opts_.kv_type_k : KvCacheType::F16,
						draft_quant_ok ? opts_.kv_type_v : KvCacheType::F16};
		rc = primary_->alloc_state_paged(target_kv_cfg);
		if (rc == 0)
			rc = secondary_->alloc_state_paged(draft_kv_cfg);
		if (rc != 0) {
			set_err(err, "speculative alloc_state_paged failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}

		rc = alloc_shared_arena(CINDER_METAL_PAGE_SIZE, 1u, CINDER_METAL_PAGE_SIZE, err);
		if (rc != 0) {
			shutdown();
			return rc;
		}
		break;
	}

	case ExecMode::PrefillDecode: {
		primary_   = make_backend(opts_.prefill_gpu, err);
		secondary_ = make_backend(opts_.decode_gpu, err);
		if (!primary_ || !secondary_) {
			shutdown();
			return -EIO;
		}

		rc = primary_->load_model(*store_, cfg_, 0u, cfg_.n_layers, true, true);
		if (rc != 0) {
			set_err(err, "prefill-decode primary load_model failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}
		rc = secondary_->load_model(*store_, cfg_, 0u, cfg_.n_layers, true, true);
		if (rc != 0) {
			set_err(err, "prefill-decode secondary load_model failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}

		const uint32_t pd_pool_tokens = (opts_.kv_pool_tokens > 0u)
							? opts_.kv_pool_tokens
							: opts_.context_len;
		const KvPoolConfig pd_kv_cfg{opts_.context_len, 1u, pd_pool_tokens,
					     opts_.kv_type_k, opts_.kv_type_v};
		rc = primary_->alloc_state_paged(pd_kv_cfg);
		if (rc == 0)
			rc = secondary_->alloc_state_paged(pd_kv_cfg);
		if (rc != 0) {
			set_err(err, "prefill-decode alloc_state_paged failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}

		const size_t slot_stride = compute_prefill_decode_slot_stride(
			cfg_, primary_.get(), opts_.context_len);
		const uint32_t slot_count = 4u;
		rc = alloc_shared_arena(slot_stride * slot_count, slot_count, slot_stride, err);
		if (rc != 0) {
			shutdown();
			return rc;
		}
		effective_kv_seq_limit_ = compute_effective_kv_seq_limit();
		refresh_kv_pool_stats();
		return 0;
	}

	default:
		set_err(err, "unsupported ExecMode");
		shutdown();
		return -EINVAL;
	}

	batcher_ = std::make_unique<ContinuousBatcher>(*this, effective_slots_);
	effective_kv_seq_limit_ = compute_effective_kv_seq_limit();
	refresh_kv_pool_stats();
	return 0;
}

int DualGpuEngine::generate(const std::vector<int32_t> &prompt_ids,
			    uint32_t max_tokens,
			    RunStats &stats,
			    const TokenCallback &on_token,
			    std::string *err)
{
	GenerateRequest req;
	req.prompt_ids = prompt_ids;
	req.max_tokens = max_tokens;
	return generate(req, stats, on_token, err);
}

int DualGpuEngine::generate(const GenerateRequest &req,
			    RunStats &stats,
			    const TokenCallback &on_token,
			    std::string *err)
{
	stats = RunStats{};
	if (!primary_) {
		set_err(err, "engine not initialized");
		return -EINVAL;
	}
	if (req.prompt_ids.empty()) {
		set_err(err, "prompt_ids is empty");
		return -EINVAL;
	}
	if (req.prompt_ids.size() > opts_.context_len) {
		set_err(err, "prompt length exceeds context_len");
		return -EINVAL;
	}
	if (req.prompt_ids.size() > effective_kv_seq_limit()) {
		set_err(err, "prompt exceeds --kv-pool-tokens capacity");
		return -ENOSPC;
	}

	struct GenerateCleanupGuard {
		DualGpuEngine *self;
		~GenerateCleanupGuard()
		{
			if (self->primary_ && self->primary_->bind_thread() == 0)
				self->primary_->reset_slot(0u);
			if (self->secondary_ &&
			    self->opts_.mode != ExecMode::ExpertSplit &&
			    self->secondary_->bind_thread() == 0) {
				self->secondary_->reset_slot(0u);
			}
			self->refresh_kv_pool_stats();
		}
	} cleanup_guard{this};

	stats.prompt_tokens = static_cast<uint32_t>(req.prompt_ids.size());
	if (shared_) {
		struct cinder_metal_buf_info info;
		if (cinder_metal_buf_get_info(shared_, &info) == 0)
			stats.shared_zero_copy = info.is_zero_copy;
	}

	sync_backends();

	/* Attempt hybrid/full-attn prefix cache restore (all modes except PrefillDecode) */
	cached_mtp_boundary_h_.clear();
	uint32_t cached_len = 0u;
	if (prefix_cache_ && prefix_cache_->enabled() && opts_.mode != ExecMode::PrefillDecode) {
		const bool is_mtp_spec = (opts_.mode == ExecMode::Speculative &&
					  opts_.draft_mode == DraftMode::Mtp);
		const bool is_hybrid = has_recurrent_state(cfg_) ||
				       is_mtp_spec ||
				       (opts_.mode == ExecMode::Speculative &&
				        opts_.draft_mode == DraftMode::External &&
				        has_recurrent_state(draft_cfg_));
		const bool require_secondary = (opts_.mode == ExecMode::LayerSplit ||
						opts_.mode == ExecMode::Speculative);
		std::shared_ptr<const PrefixCacheEntry> hit =
			prefix_cache_->find_best_match(req.prompt_ids, is_hybrid, cached_len, require_secondary);
		if (hit && cached_len > 0u) {
			const size_t expected_h_row_bytes =
				static_cast<size_t>(cfg_.residual_dim()) *
				(opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t));
			const bool mtp_ok = !is_mtp_spec ||
					    hit->secondary_snap.mtp_boundary_h.size() == expected_h_row_bytes;
			int rrc = mtp_ok ? primary_->restore_state_snapshot(hit->primary_snap, cached_len) : -EINVAL;
			if (rrc == 0 && secondary_ && !hit->secondary_snap.empty())
				rrc = secondary_->restore_state_snapshot(hit->secondary_snap, cached_len);
			if (rrc == 0) {
				if (is_mtp_spec)
					cached_mtp_boundary_h_ = hit->secondary_snap.mtp_boundary_h;
				prefix_cache_->record_hit(hit, cached_len);
				stats.prefix_cache_hit     = true;
				stats.cached_prompt_tokens = cached_len;
			} else {
				prefix_cache_->record_miss();
				cached_len = 0u;
			}
		} else {
			prefix_cache_->record_miss();
		}
	}

	if (cached_len == 0u) {
		primary_->reset_state();
		if (secondary_)
			secondary_->reset_state();
	}
	stats.prefill_tokens_computed = stats.prompt_tokens - cached_len;
	if (ring_)
		(void)cinder_metal_ring_reset(ring_);

	/* Wrap on_token with StopSequenceFilter when stop_strings are provided */
	StopSequenceFilter stop_filter(req.stop_strings);
	TokenCallback eff_cb = on_token;
	if (stop_filter.active()) {
		eff_cb = [&](int32_t tok_id, const std::string &piece) {
			if (tok_id >= 0 && tok_.is_eos(tok_id))
				return;
			std::string safe = stop_filter.feed(piece);
			if (!safe.empty() && on_token)
				on_token(tok_id, safe);
			if (stop_filter.stopped()) {
				stats.stopped_by_sequence = true;
				stats.matched_stop = stop_filter.matched_stop();
			}
		};
	}

	int rc = 0;
	switch (opts_.mode) {
	case ExecMode::SingleCpu:
	case ExecMode::SingleMetal:
	case ExecMode::SingleHip:
		rc = run_single(req, stats, eff_cb, err);
		break;
	case ExecMode::LayerSplit:
		rc = run_layer_split(req, stats, eff_cb, err);
		break;
	case ExecMode::ExpertSplit:
		rc = run_expert_split(req, stats, eff_cb, err);
		break;
	case ExecMode::Speculative:
		rc = run_speculative(req, stats, eff_cb, err);
		break;
	case ExecMode::PrefillDecode:
		rc = run_prefill_decode(req, stats, eff_cb, err);
		break;
	default:
		set_err(err, "unsupported ExecMode");
		return -EINVAL;
	}

	if (rc == 0 && stop_filter.active() && !stop_filter.stopped() && !stats.cancelled) {
		std::string tail = stop_filter.finish();
		if (!tail.empty() && on_token)
			on_token(-1, tail);
	}
	if (stats.stopped_by_sequence)
		stats.cancelled = false;

	return rc;
}

int DualGpuEngine::run_single(const GenerateRequest &req,
			      RunStats &stats,
			      const TokenCallback &on_token,
			      std::string *err)
{
	const auto &prompt_ids = req.prompt_ids;
	const uint32_t max_tokens = req.max_tokens;
	const EngineOptions eff = effective_opts_for(opts_, req);

	int rc = primary_->bind_thread();
	if (rc != 0) {
		set_err(err, "primary bind_thread failed");
		return rc;
	}

	const uint32_t prompt_len = static_cast<uint32_t>(prompt_ids.size());
	const uint32_t ckpt = (prefix_cache_ && prefix_cache_->enabled() &&
			       req.prefix_checkpoint_pos > stats.cached_prompt_tokens &&
			       req.prefix_checkpoint_pos < prompt_len)
			      ? req.prefix_checkpoint_pos : 0u;
	std::vector<float> logits(cfg_.vocab_size);
	std::mt19937_64 rng(eff.seed);

	const auto t_pf0 = SteadyClock::now();
	uint32_t pos = stats.cached_prompt_tokens;
	uint32_t last_n = 0u;
	if (ckpt > 0u) {
		rc = prefill_chunks(primary_.get(), cfg_, prompt_ids, pos, ckpt,
				    0u, cfg_.n_layers, last_n, req.cancel_flag);
		if (rc == -ECANCELED || is_req_cancelled(req)) {
			stats.cancelled = true;
			return 0;
		}
		if (rc != 0) {
			set_err(err, "single prefill failed (" + std::to_string(rc) + ")");
			return rc;
		}
		pos = ckpt;
		save_prefix_snapshot(prompt_ids, ckpt, false);
	}
	rc = prefill_chunks(primary_.get(), cfg_, prompt_ids, pos, prompt_len,
			    0u, cfg_.n_layers, last_n, req.cancel_flag);
	if (rc == -ECANCELED || is_req_cancelled(req)) {
		stats.cancelled = true;
		return 0;
	}
	if (rc != 0) {
		set_err(err, "single prefill failed (" + std::to_string(rc) + ")");
		return rc;
	}
	pos = prompt_len;

	rc = primary_->final_norm_and_lm_head(last_n, true, logits.data());
	if (rc == 0)
		rc = primary_->sync();
	if (rc != 0) {
		set_err(err, "single prefill lm_head failed (" + std::to_string(rc) + ")");
		return rc;
	}
	const auto t_pf1 = SteadyClock::now();
	stats.prefill_ms = elapsed_ms(t_pf0, t_pf1);
	refresh_kv_pool_stats();

	if (opts_.dump_logits)
		stats.last_logits = logits;
	if (max_tokens == 0u) {
		save_prefix_snapshot(prompt_ids, pos, false);
		return 0;
	}

	int32_t cur_tok = sample_token(logits.data(), cfg_.vocab_size, eff, rng);
	if (emit_token(cur_tok, req, stats, on_token)) {
		if (!stats.cancelled && !stats.stopped_by_sequence)
			save_prefix_snapshot(prompt_ids, pos, false);
		return 0;
	}

	std::vector<int32_t> processed = prompt_ids;
	rc = decode_single_backend(primary_.get(), cur_tok, pos, &processed,
				   req, eff, logits, rng, stats, on_token,
				   "single decode failed", err);
	if (rc != 0)
		return rc;

	if (!stats.cancelled && !stats.stopped_by_sequence)
		save_prefix_snapshot(processed, pos, false);

	return 0;
}

int DualGpuEngine::run_layer_split(const GenerateRequest &req,
				   RunStats &stats,
				   const TokenCallback &on_token,
				   std::string *err)
{
	const auto &prompt_ids = req.prompt_ids;
	const uint32_t max_tokens = req.max_tokens;
	const EngineOptions eff = effective_opts_for(opts_, req);

	const uint32_t split = resolved_split_layer_;
	const uint32_t prompt_len = static_cast<uint32_t>(prompt_ids.size());
	const uint32_t start_pos = stats.cached_prompt_tokens;
	const uint32_t chunk = std::max<uint32_t>(1u, opts_.prefill_chunk);
	const uint32_t ckpt = (prefix_cache_ && prefix_cache_->enabled() &&
			       req.prefix_checkpoint_pos > start_pos &&
			       req.prefix_checkpoint_pos < prompt_len)
			      ? req.prefix_checkpoint_pos : 0u;
	const size_t elem_bytes = opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t res_dim = cfg_.residual_dim();
	const uint32_t dir = (primary_->kind() == BackendKind::Metal)
				     ? CINDER_METAL_DIR_METAL_TO_R9700
				     : CINDER_METAL_DIR_R9700_TO_METAL;

	std::vector<float> logits(cfg_.vocab_size);
	std::mt19937_64 rng(eff.seed);

	const auto t_pf0 = SteadyClock::now();

	auto run_prefill_segment = [&](uint32_t seg_start, uint32_t seg_end, bool compute_logits) -> int {
		const uint32_t seg_len = seg_end - seg_start;
		if (seg_len == 0u)
			return 0;
		if (is_req_cancelled(req)) {
			stats.cancelled = true;
			return 0;
		}
		if (seg_len > chunk) {
			const uint32_t n_chunks = (seg_len + chunk - 1u) / chunk;
			std::atomic<bool> failed{false};
			int prod_rc = 0;
			int cons_rc = 0;
			uint64_t prod_handoffs = 0u;
			std::vector<TimeInterval> prod_intervals;
			std::vector<TimeInterval> cons_intervals;
			prod_intervals.reserve(n_chunks);
			cons_intervals.reserve(n_chunks);

			std::thread producer([&]() {
				int rc = primary_->bind_thread();
				if (rc != 0) {
					prod_rc = rc;
					failed.store(true, std::memory_order_release);
					return;
				}
				for (uint32_t c = 0; c < n_chunks; c++) {
					if (failed.load(std::memory_order_acquire) || is_req_cancelled(req)) {
						if (is_req_cancelled(req)) {
							prod_rc = -ECANCELED;
							failed.store(true, std::memory_order_release);
						}
						return;
					}
					const uint32_t p = seg_start + c * chunk;
					const uint32_t n = std::min(chunk, seg_end - p);
					rc = 0;
					if (cfg_.has_ple())
						rc = primary_->set_ple_tokens(prompt_ids.data() + p, p, n);
					if (rc == 0)
						rc = primary_->embed_tokens(prompt_ids.data() + p, n);
					if (rc == 0)
						rc = primary_->run_layer_range(0u, split, p, n);
					if (rc == 0)
						rc = primary_->sync();
					if (rc != 0) {
						prod_rc = rc;
						failed.store(true, std::memory_order_release);
						return;
					}

					struct cinder_metal_ring_slot slot;
					rc = ring_acquire_write_cancelable(ring_, failed, &slot);
					if (rc != 0) {
						if (prod_rc == 0 && rc != -ECANCELED)
							prod_rc = rc;
						failed.store(true, std::memory_order_release);
						return;
					}

					const auto th0 = SteadyClock::now();
					const size_t payload = static_cast<size_t>(n) * res_dim * elem_bytes;
					rc = primary_->write_hidden_to_shared(shared_, slot.byte_offset, n, opts_.wire_f32);
					if (rc == 0)
						rc = primary_->sync();
					if (rc == 0) {
						const uint64_t tag = (static_cast<uint64_t>(p) << 32) |
								     static_cast<uint64_t>(n);
						rc = cinder_metal_ring_publish(ring_, slot.slot_index, payload, dir, tag);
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
				int rc = secondary_->bind_thread();
				if (rc != 0) {
					cons_rc = rc;
					failed.store(true, std::memory_order_release);
					return;
				}
				for (uint32_t c = 0; c < n_chunks; c++) {
					struct cinder_metal_ring_slot slot;
					rc = ring_acquire_read_cancelable(ring_, failed, &slot);
					if (rc != 0) {
						if (cons_rc == 0 && rc != -ECANCELED)
							cons_rc = rc;
						failed.store(true, std::memory_order_release);
						return;
					}

					const uint32_t p = static_cast<uint32_t>(slot.tag >> 32);
					const uint32_t n = static_cast<uint32_t>(slot.tag & 0xFFFFFFFFu);

					const auto th0 = SteadyClock::now();
					rc = secondary_->read_hidden_from_shared(shared_, slot.byte_offset, n, opts_.wire_f32);
					if (rc == 0)
						rc = secondary_->sync();
					const auto th1 = SteadyClock::now();
					cons_intervals.emplace_back(th0, th1);

					int rel_rc = cinder_metal_ring_release_read(ring_, slot.slot_index);
					if (rc == 0 && rel_rc != 0)
						rc = rel_rc;

					if (rc == 0 && cfg_.has_ple())
						rc = secondary_->set_ple_tokens(prompt_ids.data() + p, p, n);
					if (rc == 0)
						rc = secondary_->run_layer_range(split, cfg_.n_layers, p, n);
					if (rc == 0 && compute_logits && c + 1u == n_chunks)
						rc = secondary_->final_norm_and_lm_head(n, true, logits.data());
					if (rc == 0)
						rc = secondary_->sync();
					if (rc != 0) {
						cons_rc = rc;
						failed.store(true, std::memory_order_release);
						return;
					}
				}
			});

			producer.join();
			consumer.join();

			if (is_req_cancelled(req)) {
				sync_backends();
				(void)cinder_metal_ring_reset(ring_);
				stats.cancelled = true;
				return 0;
			}
			if (failed.load(std::memory_order_acquire) || prod_rc != 0 || cons_rc != 0) {
				sync_backends();
				(void)cinder_metal_ring_reset(ring_);
				int rc = prod_rc != 0 ? prod_rc : (cons_rc != 0 ? cons_rc : -EIO);
				set_err(err, "layer-split pipelined prefill failed (" + std::to_string(rc) + ")");
				return rc;
			}

			prod_intervals.insert(prod_intervals.end(), cons_intervals.begin(), cons_intervals.end());
			stats.handoff_total_us += merged_intervals_us(std::move(prod_intervals));
			stats.handoff_count    += prod_handoffs;
			return 0;
		}

		/* Single-chunk segment prefill */
		int rc = primary_->bind_thread();
		if (rc == 0 && cfg_.has_ple())
			rc = primary_->set_ple_tokens(prompt_ids.data() + seg_start, seg_start, seg_len);
		if (rc == 0)
			rc = primary_->embed_tokens(prompt_ids.data() + seg_start, seg_len);
		if (rc == 0)
			rc = primary_->run_layer_range(0u, split, seg_start, seg_len);
		if (rc == 0)
			rc = primary_->sync();
		if (rc != 0) {
			set_err(err, "layer-split primary prefill failed (" + std::to_string(rc) + ")");
			return rc;
		}

		struct cinder_metal_ring_slot wslot;
		rc = cinder_metal_ring_acquire_write(ring_, UINT64_MAX, &wslot);
		if (rc != 0) {
			set_err(err, "layer-split ring acquire_write failed");
			return rc;
		}

		const auto th0 = SteadyClock::now();
		const size_t payload = static_cast<size_t>(seg_len) * res_dim * elem_bytes;
		rc = primary_->write_hidden_to_shared(shared_, wslot.byte_offset, seg_len, opts_.wire_f32);
		if (rc == 0)
			rc = primary_->sync();
		if (rc == 0)
			rc = cinder_metal_ring_publish(ring_, wslot.slot_index, payload, dir, seg_len);

		struct cinder_metal_ring_slot rslot;
		if (rc == 0)
			rc = secondary_->bind_thread();
		if (rc == 0)
			rc = cinder_metal_ring_acquire_read(ring_, UINT64_MAX, &rslot);
		if (rc == 0)
			rc = secondary_->read_hidden_from_shared(shared_, rslot.byte_offset, seg_len, opts_.wire_f32);
		if (rc == 0)
			rc = secondary_->sync();
		const auto th1 = SteadyClock::now();
		if (rc == 0)
			rc = cinder_metal_ring_release_read(ring_, rslot.slot_index);

		stats.handoff_total_us += elapsed_us(th0, th1);
		stats.handoff_count++;

		if (rc == 0 && cfg_.has_ple())
			rc = secondary_->set_ple_tokens(prompt_ids.data() + seg_start, seg_start, seg_len);
		if (rc == 0)
			rc = secondary_->run_layer_range(split, cfg_.n_layers, seg_start, seg_len);
		if (rc == 0 && compute_logits)
			rc = secondary_->final_norm_and_lm_head(seg_len, true, logits.data());
		if (rc == 0)
			rc = secondary_->sync();
		if (rc != 0) {
			sync_backends();
			(void)cinder_metal_ring_reset(ring_);
			set_err(err, "layer-split secondary prefill failed (" + std::to_string(rc) + ")");
			return rc;
		}
		return 0;
	};

	if (ckpt > 0u) {
		int rc = run_prefill_segment(start_pos, ckpt, false);
		if (rc != 0 || stats.cancelled)
			return rc;
		save_prefix_snapshot(prompt_ids, ckpt, true);
		rc = run_prefill_segment(ckpt, prompt_len, true);
		if (rc != 0 || stats.cancelled)
			return rc;
	} else {
		int rc = run_prefill_segment(start_pos, prompt_len, true);
		if (rc != 0 || stats.cancelled)
			return rc;
	}

	const auto t_pf1 = SteadyClock::now();
	stats.prefill_ms = elapsed_ms(t_pf0, t_pf1);
	refresh_kv_pool_stats();

	if (opts_.dump_logits)
		stats.last_logits = logits;
	if (max_tokens == 0u) {
		save_prefix_snapshot(prompt_ids, prompt_len, true);
		return 0;
	}

	int32_t cur_tok = sample_token(logits.data(), cfg_.vocab_size, eff, rng);
	if (emit_token(cur_tok, req, stats, on_token)) {
		if (!stats.cancelled && !stats.stopped_by_sequence)
			save_prefix_snapshot(prompt_ids, prompt_len, true);
		return 0;
	}

	uint32_t pos = prompt_len;
	std::vector<int32_t> processed = prompt_ids;
	const size_t tok_payload = res_dim * elem_bytes;
	const uint32_t eff_ctx_len = effective_kv_seq_limit();

	const auto t_dec0 = SteadyClock::now();
	while (stats.generated_tokens < max_tokens && pos < eff_ctx_len) {
		if (is_req_stopped(req, stats)) {
			if (is_req_cancelled(req))
				stats.cancelled = true;
			break;
		}
		int rc = primary_->bind_thread();
		if (rc == 0 && cfg_.has_ple())
			rc = primary_->set_ple_tokens(&cur_tok, pos, 1u);
		if (rc == 0)
			rc = primary_->embed_tokens(&cur_tok, 1u);
		if (rc == 0)
			rc = primary_->run_layer_range(0u, split, pos, 1u);
		if (rc == 0)
			rc = primary_->sync();
		if (rc != 0) {
			set_err(err, "layer-split primary decode failed (" + std::to_string(rc) + ")");
			return rc;
		}

		struct cinder_metal_ring_slot wslot;
		rc = cinder_metal_ring_acquire_write(ring_, UINT64_MAX, &wslot);
		if (rc != 0) {
			set_err(err, "layer-split decode ring acquire_write failed");
			return rc;
		}

		const auto th0 = SteadyClock::now();
		rc = primary_->write_hidden_to_shared(shared_, wslot.byte_offset, 1u, opts_.wire_f32);
		if (rc == 0)
			rc = primary_->sync();
		if (rc == 0)
			rc = cinder_metal_ring_publish(ring_, wslot.slot_index, tok_payload, dir, pos);

		struct cinder_metal_ring_slot rslot;
		if (rc == 0)
			rc = secondary_->bind_thread();
		if (rc == 0)
			rc = cinder_metal_ring_acquire_read(ring_, UINT64_MAX, &rslot);
		if (rc == 0)
			rc = secondary_->read_hidden_from_shared(shared_, rslot.byte_offset, 1u, opts_.wire_f32);
		if (rc == 0)
			rc = secondary_->sync();
		const auto th1 = SteadyClock::now();
		if (rc == 0)
			rc = cinder_metal_ring_release_read(ring_, rslot.slot_index);

		stats.handoff_total_us += elapsed_us(th0, th1);
		stats.handoff_count++;

		if (rc == 0 && cfg_.has_ple())
			rc = secondary_->set_ple_tokens(&cur_tok, pos, 1u);
		if (rc == 0)
			rc = secondary_->run_layer_range(split, cfg_.n_layers, pos, 1u);
		if (rc == 0)
			rc = secondary_->final_norm_and_lm_head(1u, true, logits.data());
		if (rc == 0)
			rc = secondary_->sync();
		if (rc != 0) {
			sync_backends();
			(void)cinder_metal_ring_reset(ring_);
			set_err(err, "layer-split secondary decode failed (" + std::to_string(rc) + ")");
			return rc;
		}
		processed.push_back(cur_tok);
		pos++;
		if ((pos & (kKvBlockSize - 1u)) == 1u)
			refresh_kv_pool_stats();

		if (opts_.dump_logits)
			stats.last_logits = logits;

		cur_tok = sample_token(logits.data(), cfg_.vocab_size, eff, rng);
		if (emit_token(cur_tok, req, stats, on_token))
			break;
	}
	const auto t_dec1 = SteadyClock::now();
	stats.decode_ms = elapsed_ms(t_dec0, t_dec1);

	if (!stats.cancelled && !stats.stopped_by_sequence)
		save_prefix_snapshot(processed, pos, true);

	return 0;
}

int DualGpuEngine::run_expert_split(const GenerateRequest &req,
				    RunStats &stats,
				    const TokenCallback &on_token,
				    std::string *err)
{
	const auto &prompt_ids = req.prompt_ids;
	const uint32_t max_tokens = req.max_tokens;
	const EngineOptions eff = effective_opts_for(opts_, req);

	int rc = primary_->bind_thread();
	if (rc != 0) {
		set_err(err, "expert-split primary bind_thread failed");
		return rc;
	}

	stats.expert_split_count = resolved_hip_experts_;

	const uint32_t prompt_len = static_cast<uint32_t>(prompt_ids.size());
	const uint32_t chunk = std::max<uint32_t>(1u, opts_.prefill_chunk);
	const uint32_t ckpt = (prefix_cache_ && prefix_cache_->enabled() &&
			       req.prefix_checkpoint_pos > stats.cached_prompt_tokens &&
			       req.prefix_checkpoint_pos < prompt_len)
			      ? req.prefix_checkpoint_pos : 0u;
	const size_t elem_bytes = opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const BackendKind prim_kind = primary_->kind();
	const BackendKind sec_kind  = secondary_->kind();

	/* Persistent worker thread on secondary_ owning experts [0, resolved_hip_experts_) */
	std::mutex w_mu;
	std::condition_variable w_cv_req;
	std::condition_variable w_cv_done;
	bool w_stop = false;
	uint64_t w_req_gen = 0u;
	uint64_t w_done_gen = 0u;
	uint32_t w_layer = 0u;
	uint32_t w_n_tokens = 0u;
	int w_rc = 0;

	std::thread worker([&]() {
		int brc = secondary_->bind_thread();
		uint64_t seen = 0u;
		for (;;) {
			uint32_t l = 0u;
			uint32_t n = 0u;
			{
				std::unique_lock<std::mutex> lk(w_mu);
				w_cv_req.wait(lk, [&]() { return w_stop || w_req_gen != seen; });
				if (w_stop)
					return;
				seen = w_req_gen;
				l    = w_layer;
				n    = w_n_tokens;
			}

			int jrc = brc;
			if (jrc == 0) {
				jrc = secondary_->run_moe_experts_from_shared(
					l, n, shared_,
					expert_in_offset_, expert_route_offset_, expert_out_offset_,
					opts_.wire_f32);
			}
			if (jrc == 0)
				jrc = secondary_->sync();

			{
				std::lock_guard<std::mutex> lk(w_mu);
				w_rc       = jrc;
				w_done_gen = seen;
			}
			w_cv_done.notify_one();
		}
	});

	struct WorkerJoinGuard {
		std::mutex &mu;
		std::condition_variable &cv;
		bool &stop;
		std::thread &th;
		~WorkerJoinGuard()
		{
			{
				std::lock_guard<std::mutex> lk(mu);
				stop = true;
			}
			cv.notify_all();
			if (th.joinable())
				th.join();
		}
	} join_guard{w_mu, w_cv_req, w_stop, worker};

	auto run_all_layers = [&](uint32_t pos, uint32_t n) -> int {
		const size_t io_bytes = static_cast<size_t>(n) * cfg_.d_model * elem_bytes;

		for (uint32_t l = 0; l < cfg_.n_layers; l++) {
			uint32_t remote_active = 0u;
			int lrc = primary_->run_layer_split_moe_begin(
				l, pos, n, 0u, resolved_hip_experts_,
				shared_, expert_in_offset_, expert_route_offset_,
				opts_.wire_f32, &remote_active);
			if (lrc != 0)
				return lrc;

			if (remote_active > 0u) {
				lrc = primary_->sync();
				if (lrc == 0) {
					lrc = sync_shared_direction(shared_, prim_kind, sec_kind,
								    expert_in_offset_, io_bytes);
				}
				if (lrc != 0)
					return lrc;
				/* Route metadata (MoeRouteHeader + IDs + weights) is always CPU-written
				 * and CPU-read; publish CPU stores rather than syncing mtl_buffer over
				 * cpu_ptr (which would corrupt routes under --force-staged). */
				cinder_metal_barrier_publish();

				const auto th0 = SteadyClock::now();
				uint64_t my_gen = 0u;
				{
					std::lock_guard<std::mutex> lk(w_mu);
					w_layer    = l;
					w_n_tokens = n;
					w_rc       = 0;
					my_gen     = ++w_req_gen;
				}
				w_cv_req.notify_one();

				/* Overlap local routed experts + shared expert on primary_ */
				int local_rc = primary_->run_layer_split_moe_local(l, n);

				int remote_rc = 0;
				{
					std::unique_lock<std::mutex> lk(w_mu);
					w_cv_done.wait(lk, [&]() { return w_done_gen == my_gen; });
					remote_rc = w_rc;
				}
				const auto th1 = SteadyClock::now();
				stats.handoff_total_us += elapsed_us(th0, th1);
				stats.handoff_count++;
				stats.expert_split_active_layers++;

				if (local_rc != 0)
					return local_rc;
				if (remote_rc != 0)
					return remote_rc;

				lrc = sync_shared_direction(shared_, sec_kind, prim_kind,
							    expert_out_offset_, io_bytes);
				if (lrc != 0)
					return lrc;
			} else {
				lrc = primary_->run_layer_split_moe_local(l, n);
				stats.expert_split_skip_layers++;
				if (lrc != 0)
					return lrc;
			}

			lrc = primary_->run_layer_split_moe_finish(
				l, n, shared_, expert_out_offset_, remote_active > 0u, opts_.wire_f32);
			if (lrc != 0)
				return lrc;
		}
		return 0;
	};

	std::vector<float> logits(cfg_.vocab_size);
	std::mt19937_64 rng(eff.seed);

	const auto t_pf0 = SteadyClock::now();
	uint32_t pos = stats.cached_prompt_tokens;
	uint32_t last_n = 0u;
	while (pos < prompt_len) {
		if (is_req_cancelled(req)) {
			stats.cancelled = true;
			return 0;
		}
		const uint32_t target_end = (ckpt > pos) ? ckpt : prompt_len;
		const uint32_t n = std::min(chunk, target_end - pos);
		rc = 0;
		if (cfg_.has_ple())
			rc = primary_->set_ple_tokens(prompt_ids.data() + pos, pos, n);
		if (rc == 0)
			rc = primary_->embed_tokens(prompt_ids.data() + pos, n);
		if (rc == 0)
			rc = run_all_layers(pos, n);
		if (rc != 0) {
			set_err(err, "expert-split prefill failed (" + std::to_string(rc) + ")");
			return rc;
		}
		pos += n;
		last_n = n;
		if (ckpt > 0u && pos == ckpt)
			save_prefix_snapshot(prompt_ids, ckpt, false);
	}

	rc = primary_->final_norm_and_lm_head(last_n, true, logits.data());
	if (rc == 0)
		rc = primary_->sync();
	if (rc != 0) {
		set_err(err, "expert-split prefill lm_head failed (" + std::to_string(rc) + ")");
		return rc;
	}
	const auto t_pf1 = SteadyClock::now();
	stats.prefill_ms = elapsed_ms(t_pf0, t_pf1);
	refresh_kv_pool_stats();

	if (opts_.dump_logits)
		stats.last_logits = logits;
	if (max_tokens == 0u) {
		save_prefix_snapshot(prompt_ids, pos, false);
		return 0;
	}

	int32_t cur_tok = sample_token(logits.data(), cfg_.vocab_size, eff, rng);
	if (emit_token(cur_tok, req, stats, on_token)) {
		if (!stats.cancelled && !stats.stopped_by_sequence)
			save_prefix_snapshot(prompt_ids, pos, false);
		return 0;
	}

	std::vector<int32_t> processed = prompt_ids;
	const uint32_t eff_ctx_len = effective_kv_seq_limit();
	const auto t_dec0 = SteadyClock::now();
	while (stats.generated_tokens < max_tokens && pos < eff_ctx_len) {
		if (is_req_stopped(req, stats)) {
			if (is_req_cancelled(req))
				stats.cancelled = true;
			break;
		}
		rc = 0;
		if (cfg_.has_ple())
			rc = primary_->set_ple_tokens(&cur_tok, pos, 1u);
		if (rc == 0)
			rc = primary_->embed_tokens(&cur_tok, 1u);
		if (rc == 0)
			rc = run_all_layers(pos, 1u);
		if (rc == 0)
			rc = primary_->final_norm_and_lm_head(1u, true, logits.data());
		if (rc == 0)
			rc = primary_->sync();
		if (rc != 0) {
			set_err(err, "expert-split decode failed (" + std::to_string(rc) + ")");
			return rc;
		}
		processed.push_back(cur_tok);
		pos++;
		if ((pos & (kKvBlockSize - 1u)) == 1u)
			refresh_kv_pool_stats();

		if (opts_.dump_logits)
			stats.last_logits = logits;

		cur_tok = sample_token(logits.data(), cfg_.vocab_size, eff, rng);
		if (emit_token(cur_tok, req, stats, on_token))
			break;
	}
	const auto t_dec1 = SteadyClock::now();
	stats.decode_ms = elapsed_ms(t_dec0, t_dec1);

	if (!stats.cancelled && !stats.stopped_by_sequence)
		save_prefix_snapshot(processed, pos, false);

	return 0;
}

int DualGpuEngine::run_speculative(const GenerateRequest &req,
				   RunStats &stats,
				   const TokenCallback &on_token,
				   std::string *err)
{
	const auto &prompt_ids = req.prompt_ids;
	const uint32_t max_tokens = req.max_tokens;
	const EngineOptions eff = effective_opts_for(opts_, req);

	const bool is_mtp = (opts_.draft_mode == DraftMode::Mtp);
	const uint32_t prompt_len = static_cast<uint32_t>(prompt_ids.size());
	const uint32_t start_pos = stats.cached_prompt_tokens;
	const uint32_t chunk = std::max<uint32_t>(1u, opts_.prefill_chunk);
	const uint32_t ckpt = (prefix_cache_ && prefix_cache_->enabled() &&
			       req.prefix_checkpoint_pos > start_pos &&
			       req.prefix_checkpoint_pos < prompt_len)
			      ? req.prefix_checkpoint_pos : 0u;
	const uint32_t V = cfg_.vocab_size;
	const bool target_has_rec = has_recurrent_state(cfg_);
	const bool draft_has_rec  = !is_mtp && has_recurrent_state(draft_cfg_);

	std::vector<float> target_logits(V);
	std::mt19937_64 rng(eff.seed);

	const size_t elem_bytes  = opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t h_row_bytes = static_cast<size_t>(cfg_.residual_dim()) * elem_bytes;

	auto save_spec_ckpt = [&](const std::vector<int32_t> &toks,
				  uint32_t seq_n,
				  size_t boundary_h_off) {
		if (!prefix_cache_ || !prefix_cache_->enabled() || seq_n == 0u || toks.size() < seq_n)
			return;
		const uint8_t *bh_ptr = nullptr;
		size_t bh_bytes = 0u;
		if (is_mtp) {
			struct cinder_metal_buf_info info{};
			if (cinder_metal_buf_get_info(shared_, &info) != 0 || !info.cpu_ptr)
				return;
			if (primary_->kind() == BackendKind::Metal &&
			    secondary_->kind() == BackendKind::Metal &&
			    !info.is_zero_copy) {
				if (cinder_metal_buf_sync_to_r9700(shared_, boundary_h_off, h_row_bytes) != 0)
					return;
			}
			bh_ptr   = static_cast<const uint8_t *>(info.cpu_ptr) + boundary_h_off;
			bh_bytes = h_row_bytes;
		}
		save_prefix_snapshot(toks, seq_n, true, is_mtp, bh_ptr, bh_bytes);
	};

	/* 1. Prompt prefill (target + parallel external draft when !is_mtp) */
	const auto t_pf0 = SteadyClock::now();
	int target_rc = 0;
	int draft_rc  = 0;

	if (is_mtp) {
		struct cinder_metal_buf_info pf_info{};
		int rc = cinder_metal_buf_get_info(shared_, &pf_info);
		if (rc == 0 && !pf_info.cpu_ptr)
			rc = -EIO;
		if (rc == 0)
			rc = primary_->bind_thread();
		if (rc == 0) {
			uint32_t p = start_pos;
			bool has_prev_h = false;

			/* Restore cached boundary h_trunk[start_pos - 1] so MTP KV slot start_pos - 1 is populated. */
			if (start_pos > 0u && cached_mtp_boundary_h_.size() == h_row_bytes) {
				std::memcpy(pf_info.cpu_ptr, cached_mtp_boundary_h_.data(), h_row_bytes);
				rc = sync_shared_direction(shared_, BackendKind::Cpu,
							   secondary_->kind(), 0u, h_row_bytes);
				if (rc == 0)
					has_prev_h = true;
			}

			while (rc == 0 && p < prompt_len) {
				if (is_req_cancelled(req)) {
					stats.cancelled = true;
					return 0;
				}
				const uint32_t target_end = (ckpt > p) ? ckpt : prompt_len;
				const uint32_t n = std::min(chunk, target_end - p);
				rc = primary_->bind_thread();
				if (rc == 0 && cfg_.has_ple())
					rc = primary_->set_ple_tokens(prompt_ids.data() + p, p, n);
				if (rc == 0)
					rc = primary_->embed_tokens(prompt_ids.data() + p, n);
				if (rc == 0)
					rc = primary_->run_layer_range(0u, cfg_.n_layers, p, n);
				if (rc != 0)
					break;

				const bool is_last_chunk = (p + n == prompt_len);
				if (is_last_chunk) {
					rc = primary_->final_norm_and_lm_head(n, true, target_logits.data());
					if (rc != 0)
						break;
				}

				/* Export chunk h_nextn so MTP prefills its KV cache for 0..prompt_len-2 */
				const size_t dst_off = has_prev_h ? h_row_bytes : 0u;
				rc = primary_->export_mtp_hidden(shared_, dst_off, n, opts_.wire_f32);
				if (rc == 0)
					rc = primary_->sync();
				if (rc == 0) {
					rc = sync_shared_direction(shared_, primary_->kind(),
								   secondary_->kind(),
								   dst_off, static_cast<size_t>(n) * h_row_bytes);
				}
				if (rc != 0)
					break;

				const uint32_t mtp_n = has_prev_h ? n : (n > 1u ? (n - 1u) : 0u);
				if (mtp_n > 0u) {
					const uint32_t mtp_pos = has_prev_h ? (p - 1u) : p;
					const int32_t *mtp_toks = has_prev_h
								  ? (prompt_ids.data() + p)
								  : (prompt_ids.data() + p + 1u);
					rc = secondary_->bind_thread();
					if (rc == 0) {
						rc = secondary_->run_mtp_step(
							mtp_toks, mtp_pos, mtp_n,
							shared_, 0u, opts_.wire_f32,
							nullptr);
					}
					if (rc == 0)
						rc = secondary_->sync();
					if (rc != 0)
						break;
				}

				/* Keep last row h[p + n - 1] in slot 0 for next chunk or decode round 0 */
				const size_t last_row_off = dst_off + static_cast<size_t>(n - 1u) * h_row_bytes;
				if (last_row_off > 0u) {
					if (primary_->kind() == BackendKind::Metal &&
					    secondary_->kind() == BackendKind::Metal &&
					    !pf_info.is_zero_copy) {
						rc = cinder_metal_buf_sync_to_r9700(
							shared_, last_row_off, h_row_bytes);
						if (rc != 0)
							break;
					}
					std::memmove(pf_info.cpu_ptr,
						     static_cast<const uint8_t *>(pf_info.cpu_ptr) + last_row_off,
						     h_row_bytes);
					rc = sync_shared_direction(shared_, BackendKind::Cpu,
								   secondary_->kind(),
								   0u, h_row_bytes);
					if (rc != 0)
						break;
				}
				has_prev_h = true;
				p += n;
				if (ckpt > 0u && p == ckpt)
					save_spec_ckpt(prompt_ids, ckpt, 0u);
			}
		}
		target_rc = rc;
	} else {
		auto run_ext_segment = [&](uint32_t seg_start, uint32_t seg_end, bool compute_logits) -> int {
			int t_rc = 0, d_rc = 0;
			std::thread t_target([&]() {
				int rc = primary_->bind_thread();
				if (rc != 0) { t_rc = rc; return; }
				uint32_t last_n = 0u;
				rc = prefill_chunks(primary_.get(), cfg_, prompt_ids, seg_start, seg_end,
						    0u, cfg_.n_layers, last_n, req.cancel_flag);
				if (rc != 0) { t_rc = rc; return; }
				if (compute_logits)
					rc = primary_->final_norm_and_lm_head(last_n, true, target_logits.data());
				if (rc == 0)
					rc = primary_->sync();
				t_rc = rc;
			});

			std::thread t_draft([&]() {
				int rc = secondary_->bind_thread();
				if (rc != 0) { d_rc = rc; return; }
				uint32_t last_n = 0u;
				rc = prefill_chunks(secondary_.get(), draft_cfg_, prompt_ids, seg_start, seg_end,
						    0u, draft_cfg_.n_layers, last_n, req.cancel_flag);
				if (rc != 0) { d_rc = rc; return; }
				d_rc = secondary_->sync();
			});

			t_target.join();
			t_draft.join();
			if (is_req_cancelled(req)) {
				stats.cancelled = true;
				return 0;
			}
			target_rc = t_rc;
			draft_rc  = d_rc;
			return (t_rc != 0) ? t_rc : d_rc;
		};

		if (ckpt > 0u) {
			int seg_rc = run_ext_segment(start_pos, ckpt, false);
			if (seg_rc != 0 || stats.cancelled)
				return seg_rc;
			save_spec_ckpt(prompt_ids, ckpt, 0u);
			seg_rc = run_ext_segment(ckpt, prompt_len, true);
			if (seg_rc != 0 || stats.cancelled)
				return seg_rc;
		} else {
			int seg_rc = run_ext_segment(start_pos, prompt_len, true);
			if (seg_rc != 0 || stats.cancelled)
				return seg_rc;
		}
	}

	if (target_rc != 0 || draft_rc != 0) {
		int rc = target_rc != 0 ? target_rc : draft_rc;
		set_err(err, "speculative prefill failed (" + std::to_string(rc) + ")");
		return rc;
	}
	const auto t_pf1 = SteadyClock::now();
	stats.prefill_ms = elapsed_ms(t_pf0, t_pf1);
	refresh_kv_pool_stats();

	if (opts_.dump_logits)
		stats.last_logits = target_logits;
	if (max_tokens == 0u) {
		save_spec_ckpt(prompt_ids, prompt_len, 0u);
		return 0;
	}

	int32_t cur_tok = sample_token(target_logits.data(), V, eff, rng);
	if (emit_token(cur_tok, req, stats, on_token)) {
		if (!stats.cancelled && !stats.stopped_by_sequence)
			save_spec_ckpt(prompt_ids, prompt_len, 0u);
		return 0;
	}

	std::vector<int32_t> processed = prompt_ids;

	struct cinder_metal_buf_info shared_info;
	if (cinder_metal_buf_get_info(shared_, &shared_info) != 0 || !shared_info.cpu_ptr) {
		set_err(err, "speculative shared buffer info failed");
		return -EIO;
	}

	/* 2. Enable zero-replay per-token recurrent state ring (K + 1 slots) */
	const uint32_t hist_slots = opts_.draft_tokens + 1u;
	bool target_zero_replay = false;
	bool draft_zero_replay  = false;

	if (primary_->bind_thread() == 0 &&
	    primary_->set_recurrent_history_mode(true, hist_slots) == 0) {
		target_zero_replay = true;
	}
	if (!is_mtp) {
		if (secondary_->bind_thread() == 0 &&
		    secondary_->set_recurrent_history_mode(true, hist_slots) == 0) {
			draft_zero_replay = true;
		}
		stats.spec_zero_replay = target_zero_replay && draft_zero_replay;
	} else {
		stats.spec_zero_replay = target_zero_replay;
	}

	struct HistoryModeGuard {
		ComputeBackend *p;
		ComputeBackend *s;
		bool p_on;
		bool s_on;
		~HistoryModeGuard()
		{
			if (p_on && p && p->bind_thread() == 0)
				(void)p->set_recurrent_history_mode(false, 0u);
			if (s_on && s && s->bind_thread() == 0)
				(void)s->set_recurrent_history_mode(false, 0u);
		}
	} hist_guard{primary_.get(), secondary_.get(), target_zero_replay, draft_zero_replay};

	/* Initial h_nextn for decode round 0 is already placed at shared_@0 during MTP prefill */
	size_t cur_mtp_h_offset = 0u;

	uint32_t pos = prompt_len;
	std::vector<float> draft_logits(V);
	std::vector<float> verify_logits;
	std::vector<int32_t> draft_ids;
	std::vector<std::vector<float>> draft_probs;
	std::vector<float> target_p;
	std::vector<float> residual_p;

	const uint32_t eff_ctx_len = effective_kv_seq_limit();
	const auto t_dec0 = SteadyClock::now();

	while (stats.generated_tokens < max_tokens && pos < eff_ctx_len) {
		if (is_req_stopped(req, stats)) {
			if (is_req_cancelled(req))
				stats.cancelled = true;
			break;
		}
		const uint32_t remaining = max_tokens - stats.generated_tokens;
		const uint32_t ctx_left  = eff_ctx_len - pos;
		const uint32_t max_pkt_k = is_mtp
						   ? opts_.draft_tokens
						   : static_cast<uint32_t>(
							     (CINDER_METAL_PAGE_SIZE - sizeof(uint32_t)) /
							     sizeof(int32_t));
		const uint32_t K = std::min<uint32_t>(
			{opts_.draft_tokens, remaining, ctx_left > 1u ? (ctx_left - 1u) : 0u, max_pkt_k});

		if (K == 0u) {
			/* Only 1 context slot left: single target decode step */
			int rc = primary_->bind_thread();
			if (rc == 0 && cfg_.has_ple())
				rc = primary_->set_ple_tokens(&cur_tok, pos, 1u);
			if (rc == 0)
				rc = primary_->embed_tokens(&cur_tok, 1u);
			if (rc == 0)
				rc = primary_->run_layer_range(0u, cfg_.n_layers, pos, 1u);
			if (rc == 0)
				rc = primary_->final_norm_and_lm_head(1u, true, target_logits.data());
			if (rc == 0)
				rc = primary_->sync();
			if (rc != 0) {
				set_err(err, "speculative final target step failed");
				return rc;
			}
			processed.push_back(cur_tok);
			pos++;
			if (opts_.dump_logits)
				stats.last_logits = target_logits;
			cur_tok = sample_token(target_logits.data(), V, eff, rng);
			(void)emit_token(cur_tok, req, stats, on_token);
			break;
		}

		/* Legacy snapshot fallback ONLY when zero-replay history ring is unsupported */
		int rc = 0;
		if (!target_zero_replay && target_has_rec) {
			rc = primary_->bind_thread();
			if (rc == 0)
				rc = primary_->snapshot_recurrent_state();
			if (rc != 0) {
				set_err(err, "speculative target snapshot_recurrent_state failed");
				return rc;
			}
		}
		if (!is_mtp && !draft_zero_replay && draft_has_rec) {
			rc = secondary_->bind_thread();
			if (rc == 0)
				rc = secondary_->snapshot_recurrent_state();
			if (rc != 0) {
				set_err(err, "speculative draft snapshot_recurrent_state failed");
				return rc;
			}
		}

		/* Draft K tokens on secondary_ */
		const bool stochastic = is_stochastic_temperature(eff.temperature);
		draft_ids.resize(K);
		if (stochastic)
			draft_probs.resize(K);
		else
			draft_probs.clear();

		rc = secondary_->bind_thread();
		if (rc != 0) {
			set_err(err, "speculative draft bind_thread failed");
			return rc;
		}

		int32_t d_in = cur_tok;
		for (uint32_t i = 0; i < K; i++) {
			if (is_mtp) {
				const uint32_t mtp_pos = (pos > 0u) ? (pos - 1u + i) : i;
				rc = secondary_->run_mtp_step(
					&d_in, mtp_pos, 1u,
					(i == 0u) ? shared_ : nullptr,
					(i == 0u) ? cur_mtp_h_offset : 0u,
					opts_.wire_f32,
					draft_logits.data());
				if (rc == 0)
					rc = secondary_->sync();
			} else {
				rc = 0;
				if (draft_cfg_.has_ple())
					rc = secondary_->set_ple_tokens(&d_in, pos + i, 1u);
				if (rc == 0)
					rc = secondary_->embed_tokens(&d_in, 1u);
				if (rc == 0)
					rc = secondary_->run_layer_range(0u, draft_cfg_.n_layers, pos + i, 1u);
				if (rc == 0)
					rc = secondary_->final_norm_and_lm_head(1u, true, draft_logits.data());
				if (rc == 0)
					rc = secondary_->sync();
			}
			if (rc != 0) {
				set_err(err, "speculative draft step failed (" + std::to_string(rc) + ")");
				return rc;
			}

			int32_t next_d = sample_token(draft_logits.data(), V, eff, rng,
						      stochastic ? &draft_probs[i] : nullptr);
			draft_ids[i] = next_d;
			d_in = next_d;
		}

		std::vector<int32_t> verify_tokens(K + 1u);
		verify_tokens[0] = cur_tok;

		if (is_mtp) {
			std::memcpy(verify_tokens.data() + 1u, draft_ids.data(), K * sizeof(int32_t));
		} else {
			/* Handoff draft packet over Stage 2a ring */
			const auto th0 = SteadyClock::now();
			struct cinder_metal_ring_slot wslot;
			rc = cinder_metal_ring_acquire_write(ring_, UINT64_MAX, &wslot);
			if (rc != 0) {
				set_err(err, "speculative ring acquire_write failed");
				return rc;
			}
			auto *pkt = static_cast<uint8_t *>(shared_info.cpu_ptr) + wslot.byte_offset;
			std::memcpy(pkt, &K, sizeof(K));
			std::memcpy(pkt + sizeof(K), draft_ids.data(), K * sizeof(int32_t));
			const size_t pkt_bytes = sizeof(K) + K * sizeof(int32_t);

			rc = cinder_metal_ring_publish(ring_, wslot.slot_index, pkt_bytes,
						       CINDER_METAL_DIR_R9700_TO_METAL, pos);
			struct cinder_metal_ring_slot rslot;
			if (rc == 0)
				rc = cinder_metal_ring_acquire_read(ring_, UINT64_MAX, &rslot);

			if (rc == 0) {
				const auto *rpkt = static_cast<const uint8_t *>(shared_info.cpu_ptr) +
						   rslot.byte_offset;
				uint32_t rx_k = 0u;
				std::memcpy(&rx_k, rpkt, sizeof(rx_k));
				if (rx_k != K) {
					rc = -EIO;
				} else {
					std::memcpy(verify_tokens.data() + 1u, rpkt + sizeof(rx_k),
						    K * sizeof(int32_t));
				}
				int rel_rc = cinder_metal_ring_release_read(ring_, rslot.slot_index);
				if (rc == 0 && rel_rc != 0)
					rc = rel_rc;
			}
			const auto th1 = SteadyClock::now();
			stats.handoff_total_us += elapsed_us(th0, th1);
			stats.handoff_count++;

			if (rc != 0) {
				sync_backends();
				(void)cinder_metal_ring_reset(ring_);
				set_err(err, "speculative draft ring handoff failed");
				return rc;
			}
		}

		/* Batched verify of [cur_tok, d_0, ..., d_{K-1}] on primary_ (records slots 0..K) */
		verify_logits.resize(static_cast<size_t>(K + 1u) * V);
		rc = primary_->bind_thread();
		if (rc == 0 && cfg_.has_ple())
			rc = primary_->set_ple_tokens(verify_tokens.data(), pos, K + 1u);
		if (rc == 0)
			rc = primary_->embed_tokens(verify_tokens.data(), K + 1u);
		if (rc == 0)
			rc = primary_->run_layer_range(0u, cfg_.n_layers, pos, K + 1u);
		if (rc == 0)
			rc = primary_->final_norm_and_lm_head(K + 1u, false, verify_logits.data());
		if (rc == 0)
			rc = primary_->sync();
		if (rc != 0) {
			set_err(err, "speculative target verify failed (" + std::to_string(rc) + ")");
			return rc;
		}

		/* Exact greedy or Leviathan rejection sampling */
		uint32_t n_accepted = 0u;
		int32_t bonus_tok = 0;
		verify_speculative_drafts(verify_logits.data(), V, verify_tokens.data(), K,
					  eff, stochastic, draft_probs, rng,
					  target_p, residual_p, n_accepted, bonus_tok);

		stats.spec_rounds++;
		stats.spec_drafted  += K;
		stats.spec_accepted += n_accepted;

		/* Emit accepted tokens + bonus token */
		bool done = false;
		uint32_t last_logit_idx = n_accepted;

		for (uint32_t i = 0; i < n_accepted; i++) {
			const int32_t tok = verify_tokens[i + 1u];
			last_logit_idx = i;
			if (emit_token(tok, req, stats, on_token)) {
				done = true;
				break;
			}
		}

		if (!done && stats.generated_tokens < max_tokens) {
			last_logit_idx = n_accepted;
			if (emit_token(bonus_tok, req, stats, on_token))
				done = true;
		}

		if (opts_.dump_logits) {
			const float *src = verify_logits.data() +
					   static_cast<size_t>(last_logit_idx) * V;
			stats.last_logits.assign(src, src + V);
		}

		if (done && (stats.cancelled || stats.stopped_by_sequence ||
			     !prefix_cache_ || !prefix_cache_->enabled()))
			break;

		/*
		 * Commit index for state synchronization: [cur_tok, d_0, ..., d_{commit_idx-1}].
		 * For native MTP, export trunk h_nextn BEFORE any rollback/commit, including on
		 * the final turn when prefix caching will snapshot the completed turn boundary.
		 */
		const uint32_t commit_idx = done ? last_logit_idx : n_accepted;
		const uint32_t accepted_prefix_len = commit_idx + 1u;

		if (is_mtp) {
			const auto th0 = SteadyClock::now();
			rc = primary_->bind_thread();
			if (rc == 0)
				rc = primary_->export_mtp_hidden(shared_, 0u, K + 1u, opts_.wire_f32);
			if (rc == 0)
				rc = primary_->sync();
			if (rc == 0) {
				rc = sync_shared_direction(shared_, primary_->kind(), secondary_->kind(),
							   0u, static_cast<size_t>(K + 1u) * h_row_bytes);
			}
			const auto th1 = SteadyClock::now();
			stats.handoff_total_us += elapsed_us(th0, th1);
			stats.handoff_count++;
			if (rc != 0) {
				set_err(err, "speculative MTP export_mtp_hidden failed (" +
						     std::to_string(rc) + ")");
				return rc;
			}
			cur_mtp_h_offset = static_cast<size_t>(commit_idx) * h_row_bytes;

			/*
			 * Refresh MTP KV slots [pos .. pos + commit_idx - 1] using the
			 * verified trunk hidden states h_trunk[pos .. pos + commit_idx - 1]
			 * (shared_[0 .. commit_idx - 1]) paired with accepted draft tokens
			 * verify_tokens[1 .. commit_idx]. This closes the unpopulated KV
			 * hole at pos + K - 1 when n_accepted == K and replaces chained
			 * draft h_mtp KV entries with exact trunk hidden states.
			 */
			if (commit_idx > 0u) {
				rc = secondary_->bind_thread();
				if (rc == 0) {
					rc = secondary_->run_mtp_step(
						verify_tokens.data() + 1u, pos, commit_idx,
						shared_, 0u, opts_.wire_f32, nullptr);
				}
				if (rc == 0)
					rc = secondary_->sync();
				if (rc != 0) {
					set_err(err, "speculative MTP KV refresh failed (" +
							     std::to_string(rc) + ")");
					return rc;
				}
			}
		}

		rc = primary_->bind_thread();
		if (rc == 0) {
			if (target_zero_replay) {
				rc = primary_->commit_recurrent_slot(commit_idx);
			} else if (commit_idx < K && target_has_rec) {
				rc = primary_->rollback_recurrent_state();
				if (rc == 0 && cfg_.has_ple())
					rc = primary_->set_ple_tokens(verify_tokens.data(), pos, accepted_prefix_len);
				if (rc == 0)
					rc = primary_->embed_tokens(verify_tokens.data(), accepted_prefix_len);
				if (rc == 0)
					rc = primary_->run_layer_range(0u, cfg_.n_layers, pos, accepted_prefix_len);
				if (rc == 0)
					rc = primary_->sync();
			}
		}
		if (rc != 0) {
			set_err(err, "speculative target state sync failed (" + std::to_string(rc) + ")");
			return rc;
		}

		/* Synchronize external drafter state to exact prefix length (pos + commit_idx + 1) */
		if (!is_mtp) {
			rc = secondary_->bind_thread();
			if (rc != 0) {
				set_err(err, "speculative draft bind_thread failed");
				return rc;
			}
			if (commit_idx == K) {
				/* Drafter ran [cur_tok, d_0..d_{K-2}] (slots 0..K-1); advance by d_{K-1} */
				if (draft_zero_replay)
					rc = secondary_->commit_recurrent_slot(K - 1u);
				const int32_t last_d = verify_tokens[K];
				if (rc == 0 && draft_cfg_.has_ple())
					rc = secondary_->set_ple_tokens(&last_d, pos + K, 1u);
				if (rc == 0)
					rc = secondary_->embed_tokens(&last_d, 1u);
				if (rc == 0)
					rc = secondary_->run_layer_range(0u, draft_cfg_.n_layers, pos + K, 1u);
				if (rc == 0 && draft_zero_replay)
					rc = secondary_->commit_recurrent_slot(0u);
				if (rc == 0)
					rc = secondary_->sync();
			} else if (draft_zero_replay) {
				/* Slot commit_idx already holds exact state after [cur_tok, d_0..d_{commit_idx-1}] */
				rc = secondary_->commit_recurrent_slot(commit_idx);
			} else if (accepted_prefix_len < K && draft_has_rec) {
				rc = secondary_->rollback_recurrent_state();
				if (rc == 0 && draft_cfg_.has_ple())
					rc = secondary_->set_ple_tokens(verify_tokens.data(), pos, accepted_prefix_len);
				if (rc == 0)
					rc = secondary_->embed_tokens(verify_tokens.data(), accepted_prefix_len);
				if (rc == 0)
					rc = secondary_->run_layer_range(0u, draft_cfg_.n_layers, pos, accepted_prefix_len);
				if (rc == 0)
					rc = secondary_->sync();
			}
			if (rc != 0) {
				set_err(err, "speculative draft state sync failed (" + std::to_string(rc) + ")");
				return rc;
			}
		}

		for (uint32_t j = 0; j < accepted_prefix_len; j++)
			processed.push_back(verify_tokens[j]);
		pos += accepted_prefix_len;
		refresh_kv_pool_stats();
		cur_tok = bonus_tok;
		if (done)
			break;
	}

	const auto t_dec1 = SteadyClock::now();
	stats.decode_ms = elapsed_ms(t_dec0, t_dec1);

	if (!stats.cancelled && !stats.stopped_by_sequence && pos < opts_.context_len)
		save_spec_ckpt(processed, pos, cur_mtp_h_offset);

	return 0;
}

int DualGpuEngine::run_prefill_decode(const GenerateRequest &req,
				      RunStats &stats,
				      const TokenCallback &on_token,
				      std::string *err)
{
	const auto &prompt_ids = req.prompt_ids;
	const uint32_t max_tokens = req.max_tokens;
	const EngineOptions eff = effective_opts_for(opts_, req);
	const uint32_t prompt_len = static_cast<uint32_t>(prompt_ids.size());
	const uint32_t chunk = std::max<uint32_t>(1u, opts_.prefill_chunk);
	const uint32_t dir = (primary_->kind() == BackendKind::Metal)
				     ? CINDER_METAL_DIR_METAL_TO_R9700
				     : CINDER_METAL_DIR_R9700_TO_METAL;

	const size_t slot_stride = compute_prefill_decode_slot_stride(
		cfg_, primary_.get(), opts_.context_len);

	struct StateJob {
		uint32_t layer;
		uint32_t pos_start;
		uint32_t n_tokens;
		size_t   bytes;
	};

	std::vector<StateJob> jobs;
	std::vector<std::pair<size_t, size_t>> layer_job_range(cfg_.n_layers);
	size_t total_state_bytes = 0u;

	for (uint32_t l = 0; l < cfg_.n_layers; l++) {
		const size_t begin = jobs.size();
		if (cfg_.layer_kind(l) == LayerKind::LinearAttention) {
			const size_t b = primary_->layer_state_bytes(l, prompt_len);
			if (b > slot_stride) {
				set_err(err, "linear layer state exceeds ring slot_stride");
				return -EINVAL;
			}
			jobs.push_back(StateJob{l, 0u, prompt_len, b});
			total_state_bytes += b;
		} else {
			const size_t per_tok = primary_->layer_state_bytes(l, 1u);
			const uint32_t toks_per_slot =
				(per_tok > 0u) ? std::max<uint32_t>(1u, static_cast<uint32_t>(slot_stride / per_tok))
					       : prompt_len;
			uint32_t p = 0u;
			while (p < prompt_len) {
				const uint32_t n = std::min(toks_per_slot, prompt_len - p);
				const size_t b = primary_->layer_state_bytes(l, n);
				jobs.push_back(StateJob{l, p, n, b});
				total_state_bytes += b;
				p += n;
			}
		}
		layer_job_range[l] = {begin, jobs.size()};
	}

	std::vector<float> logits(cfg_.vocab_size);
	std::mt19937_64 rng(eff.seed);

	const auto t_pf0 = SteadyClock::now();

	if (prompt_len <= chunk) {
		/* True layer-overlapped prefill + 4-slot TB5 state streaming */
		std::atomic<bool> failed{false};
		int prod_rc = 0;
		int cons_rc = 0;
		uint64_t xfer_hops = 0u;
		std::vector<TimeInterval> prod_intervals;
		std::vector<TimeInterval> cons_intervals;
		prod_intervals.reserve(jobs.size());
		cons_intervals.reserve(jobs.size());

		std::thread producer([&]() {
			int rc = primary_->bind_thread();
			if (rc == 0 && cfg_.has_ple())
				rc = primary_->set_ple_tokens(prompt_ids.data(), 0u, prompt_len);
			if (rc == 0)
				rc = primary_->embed_tokens(prompt_ids.data(), prompt_len);
			if (rc != 0) {
				prod_rc = rc;
				failed.store(true, std::memory_order_release);
				return;
			}

			for (uint32_t l = 0; l < cfg_.n_layers; l++) {
				if (failed.load(std::memory_order_acquire) || is_req_cancelled(req)) {
					if (is_req_cancelled(req)) {
						prod_rc = -ECANCELED;
						failed.store(true, std::memory_order_release);
					}
					return;
				}
				rc = primary_->run_layer_range(l, l + 1u, 0u, prompt_len);
				if (rc == 0)
					rc = primary_->sync();
				if (rc != 0) {
					prod_rc = rc;
					failed.store(true, std::memory_order_release);
					return;
				}

				const auto [jb, je] = layer_job_range[l];
				for (size_t j = jb; j < je; j++) {
					struct cinder_metal_ring_slot slot;
					rc = ring_acquire_write_cancelable(ring_, failed, &slot);
					if (rc != 0) {
						if (prod_rc == 0 && rc != -ECANCELED)
							prod_rc = rc;
						failed.store(true, std::memory_order_release);
						return;
					}

					const auto tx0 = SteadyClock::now();
					rc = primary_->export_layer_state(jobs[j].layer, jobs[j].pos_start,
									  jobs[j].n_tokens, shared_,
									  slot.byte_offset);
					if (rc == 0)
						rc = primary_->sync();
					if (rc == 0)
						rc = cinder_metal_ring_publish(ring_, slot.slot_index,
									       jobs[j].bytes, dir, j);
					const auto tx1 = SteadyClock::now();
					prod_intervals.emplace_back(tx0, tx1);
					xfer_hops++;

					if (rc != 0) {
						prod_rc = rc;
						failed.store(true, std::memory_order_release);
						return;
					}
				}
			}

			rc = primary_->final_norm_and_lm_head(prompt_len, true, logits.data());
			if (rc == 0)
				rc = primary_->sync();
			if (rc != 0) {
				prod_rc = rc;
				failed.store(true, std::memory_order_release);
			}
		});

		std::thread consumer([&]() {
			int rc = secondary_->bind_thread();
			if (rc != 0) {
				cons_rc = rc;
				failed.store(true, std::memory_order_release);
				return;
			}
			for (size_t k = 0; k < jobs.size(); k++) {
				struct cinder_metal_ring_slot slot;
				rc = ring_acquire_read_cancelable(ring_, failed, &slot);
				if (rc != 0) {
					if (cons_rc == 0 && rc != -ECANCELED)
						cons_rc = rc;
					failed.store(true, std::memory_order_release);
					return;
				}

				const size_t j = static_cast<size_t>(slot.tag);
				if (j >= jobs.size()) {
					(void)cinder_metal_ring_release_read(ring_, slot.slot_index);
					cons_rc = -EIO;
					failed.store(true, std::memory_order_release);
					return;
				}

				const auto tx0 = SteadyClock::now();
				rc = secondary_->import_layer_state(jobs[j].layer, jobs[j].pos_start,
								    jobs[j].n_tokens, shared_,
								    slot.byte_offset);
				if (rc == 0)
					rc = secondary_->sync();
				const auto tx1 = SteadyClock::now();
				cons_intervals.emplace_back(tx0, tx1);

				int rel_rc = cinder_metal_ring_release_read(ring_, slot.slot_index);
				if (rc == 0 && rel_rc != 0)
					rc = rel_rc;
				if (rc != 0) {
					cons_rc = rc;
					failed.store(true, std::memory_order_release);
					return;
				}
			}
		});

		producer.join();
		consumer.join();

		if (is_req_cancelled(req)) {
			sync_backends();
			(void)cinder_metal_ring_reset(ring_);
			stats.cancelled = true;
			return 0;
		}
		if (failed.load(std::memory_order_acquire) || prod_rc != 0 || cons_rc != 0) {
			sync_backends();
			(void)cinder_metal_ring_reset(ring_);
			int rc = prod_rc != 0 ? prod_rc : (cons_rc != 0 ? cons_rc : -EIO);
			set_err(err, "prefill-decode overlapped prefill failed (" + std::to_string(rc) + ")");
			return rc;
		}

		prod_intervals.insert(prod_intervals.end(), cons_intervals.begin(), cons_intervals.end());
		const double wall_xfer_us = merged_intervals_us(std::move(prod_intervals));
		stats.state_transfer_ms    = wall_xfer_us * 1e-3;
		stats.state_transfer_bytes = total_state_bytes;
		stats.handoff_total_us     = wall_xfer_us;
		stats.handoff_count        = xfer_hops;
	} else {
		/* Chunked prefill on primary_, followed by 4-slot pipelined state streaming */
		int rc = primary_->bind_thread();
		if (rc != 0) {
			set_err(err, "prefill-decode primary bind_thread failed");
			return rc;
		}
		uint32_t last_n = 0u;
		rc = prefill_chunks(primary_.get(), cfg_, prompt_ids, 0u, prompt_len,
				    0u, cfg_.n_layers, last_n, req.cancel_flag);
		if (rc == -ECANCELED || is_req_cancelled(req)) {
			stats.cancelled = true;
			return 0;
		}
		if (rc != 0) {
			set_err(err, "prefill-decode chunked prefill failed (" + std::to_string(rc) + ")");
			return rc;
		}
		rc = primary_->final_norm_and_lm_head(last_n, true, logits.data());
		if (rc == 0)
			rc = primary_->sync();
		if (rc != 0) {
			set_err(err, "prefill-decode lm_head failed (" + std::to_string(rc) + ")");
			return rc;
		}

		std::atomic<bool> failed{false};
		int prod_rc = 0;
		int cons_rc = 0;
		const auto t_tx0 = SteadyClock::now();

		std::thread producer([&]() {
			int trc = primary_->bind_thread();
			if (trc != 0) {
				prod_rc = trc;
				failed.store(true, std::memory_order_release);
				return;
			}
			for (size_t j = 0; j < jobs.size(); j++) {
				struct cinder_metal_ring_slot slot;
				trc = ring_acquire_write_cancelable(ring_, failed, &slot);
				if (trc != 0) {
					if (prod_rc == 0 && trc != -ECANCELED)
						prod_rc = trc;
					failed.store(true, std::memory_order_release);
					return;
				}
				trc = primary_->export_layer_state(jobs[j].layer, jobs[j].pos_start,
								   jobs[j].n_tokens, shared_,
								   slot.byte_offset);
				if (trc == 0)
					trc = primary_->sync();
				if (trc == 0)
					trc = cinder_metal_ring_publish(ring_, slot.slot_index,
									jobs[j].bytes, dir, j);
				if (trc != 0) {
					prod_rc = trc;
					failed.store(true, std::memory_order_release);
					return;
				}
			}
		});

		std::thread consumer([&]() {
			int trc = secondary_->bind_thread();
			if (trc != 0) {
				cons_rc = trc;
				failed.store(true, std::memory_order_release);
				return;
			}
			for (size_t k = 0; k < jobs.size(); k++) {
				struct cinder_metal_ring_slot slot;
				trc = ring_acquire_read_cancelable(ring_, failed, &slot);
				if (trc != 0) {
					if (cons_rc == 0 && trc != -ECANCELED)
						cons_rc = trc;
					failed.store(true, std::memory_order_release);
					return;
				}
				const size_t j = static_cast<size_t>(slot.tag);
				if (j >= jobs.size()) {
					(void)cinder_metal_ring_release_read(ring_, slot.slot_index);
					cons_rc = -EIO;
					failed.store(true, std::memory_order_release);
					return;
				}
				trc = secondary_->import_layer_state(jobs[j].layer, jobs[j].pos_start,
								     jobs[j].n_tokens, shared_,
								     slot.byte_offset);
				if (trc == 0)
					trc = secondary_->sync();
				int rel_rc = cinder_metal_ring_release_read(ring_, slot.slot_index);
				if (trc == 0 && rel_rc != 0)
					trc = rel_rc;
				if (trc != 0) {
					cons_rc = trc;
					failed.store(true, std::memory_order_release);
					return;
				}
			}
		});

		producer.join();
		consumer.join();
		const auto t_tx1 = SteadyClock::now();

		if (failed.load(std::memory_order_acquire) || prod_rc != 0 || cons_rc != 0) {
			sync_backends();
			(void)cinder_metal_ring_reset(ring_);
			int trc = prod_rc != 0 ? prod_rc : (cons_rc != 0 ? cons_rc : -EIO);
			set_err(err, "prefill-decode state transfer failed (" + std::to_string(trc) + ")");
			return trc;
		}

		stats.state_transfer_ms    = elapsed_ms(t_tx0, t_tx1);
		stats.state_transfer_bytes = total_state_bytes;
		stats.handoff_total_us     = elapsed_us(t_tx0, t_tx1);
		stats.handoff_count        = jobs.size();
	}

	const auto t_pf1 = SteadyClock::now();
	stats.prefill_ms = elapsed_ms(t_pf0, t_pf1);
	refresh_kv_pool_stats();

	if (opts_.dump_logits)
		stats.last_logits = logits;
	if (max_tokens == 0u)
		return 0;

	int32_t cur_tok = sample_token(logits.data(), cfg_.vocab_size, eff, rng);
	if (emit_token(cur_tok, req, stats, on_token))
		return 0;

	int rc = secondary_->bind_thread();
	if (rc == 0 && cfg_.has_ple())
		rc = secondary_->set_ple_tokens(prompt_ids.data(), 0u, prompt_len);
	if (rc != 0) {
		set_err(err, "prefill-decode secondary setup failed");
		return rc;
	}

	uint32_t pos = prompt_len;
	return decode_single_backend(secondary_.get(), cur_tok, pos, nullptr,
				     req, eff, logits, rng, stats, on_token,
				     "prefill-decode decode step failed", err);
}

} /* namespace cinder */
