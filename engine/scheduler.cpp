/*
 * Cinder Stage 2b.1: engine/scheduler.cpp
 *
 * DualGpuEngine orchestrating all 5 execution modes (single-metal, single-hip,
 * layer-split, speculative, prefill-decode) plus single-cpu reference over
 * ComputeBackend + Stage 2a libcinder_metal / cinder_metal_ring.
 */

#include "scheduler.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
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

uint32_t resolve_split_layer(const ModelConfig &cfg, uint32_t requested)
{
	if (requested > 0u && requested < cfg.n_layers)
		return requested;
	return cfg.n_layers / 2u;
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

int32_t argmax_token(const float *logits, uint32_t vocab_size)
{
	if (!logits || vocab_size == 0u)
		return 0;
	int32_t best_id = 0;
	float best_val = -std::numeric_limits<float>::infinity();
	bool found = false;
	for (uint32_t i = 0; i < vocab_size; i++) {
		const float v = logits[i];
		if (std::isnan(v))
			continue;
		if (!found || v > best_val) {
			best_val = v;
			best_id  = static_cast<int32_t>(i);
			found    = true;
		}
	}
	return best_id;
}

void build_filtered_probs(const float *logits,
			  uint32_t vocab_size,
			  float temperature,
			  uint32_t top_k,
			  float top_p,
			  std::vector<float> &probs)
{
	probs.assign(vocab_size, 0.0f);
	if (vocab_size == 0u)
		return;

	if (!std::isfinite(temperature) || temperature <= 0.0f) {
		probs[static_cast<size_t>(argmax_token(logits, vocab_size))] = 1.0f;
		return;
	}

	float max_raw = -std::numeric_limits<float>::infinity();
	bool has_finite = false;
	for (uint32_t i = 0; i < vocab_size; i++) {
		if (!std::isfinite(logits[i]))
			continue;
		if (!has_finite || logits[i] > max_raw) {
			max_raw = logits[i];
			has_finite = true;
		}
	}
	if (!has_finite) {
		probs[static_cast<size_t>(argmax_token(logits, vocab_size))] = 1.0f;
		return;
	}

	const double temp_d = static_cast<double>(temperature);
	const double max_d  = static_cast<double>(max_raw);

	std::vector<std::pair<float, uint32_t>> cand;
	cand.reserve(vocab_size);
	double sum = 0.0;
	for (uint32_t i = 0; i < vocab_size; i++) {
		float p = 0.0f;
		if (std::isfinite(logits[i])) {
			/* Subtract max_raw before dividing by temperature so tiny temperatures
			 * (e.g. 1e-38) never overflow the largest logit to +inf and invert argmax. */
			const double scaled = (static_cast<double>(logits[i]) - max_d) / temp_d;
			const double e = std::exp(scaled);
			if (std::isfinite(e) && e > 0.0)
				p = static_cast<float>(e);
		}
		cand.emplace_back(p, i);
		sum += static_cast<double>(p);
	}
	if (!(sum > 0.0) || !std::isfinite(sum)) {
		probs[static_cast<size_t>(argmax_token(logits, vocab_size))] = 1.0f;
		return;
	}
	const float inv_sum = static_cast<float>(1.0 / sum);
	for (auto &c : cand)
		c.first *= inv_sum;

	size_t keep = cand.size();
	if (top_k > 0u && top_k < cand.size()) {
		std::nth_element(cand.begin(), cand.begin() + top_k, cand.end(),
				 [](const auto &a, const auto &b) {
					 if (a.first != b.first)
						 return a.first > b.first;
					 return a.second < b.second;
				 });
		keep = top_k;
	}

	if (top_p > 0.0f && top_p < 1.0f && keep > 1u) {
		std::sort(cand.begin(), cand.begin() + static_cast<ptrdiff_t>(keep),
			  [](const auto &a, const auto &b) {
				  if (a.first != b.first)
					  return a.first > b.first;
				  return a.second < b.second;
			  });
		float cum = 0.0f;
		size_t new_keep = 0u;
		for (size_t i = 0; i < keep; i++) {
			cum += cand[i].first;
			new_keep = i + 1u;
			if (cum >= top_p)
				break;
		}
		keep = std::max<size_t>(1u, new_keep);
	}

	double norm_sum = 0.0;
	for (size_t i = 0; i < keep; i++)
		norm_sum += static_cast<double>(cand[i].first);

	if (norm_sum <= 0.0) {
		probs[cand[0].second] = 1.0f;
		return;
	}

	const float inv_norm = static_cast<float>(1.0 / norm_sum);
	for (size_t i = 0; i < keep; i++)
		probs[cand[i].second] = cand[i].first * inv_norm;
}

int32_t sample_from_probs(const std::vector<float> &probs, std::mt19937_64 &rng)
{
	std::uniform_real_distribution<float> dist(0.0f, 1.0f);
	float u = dist(rng);
	float cum = 0.0f;
	int32_t last_nonzero = 0;
	for (size_t i = 0; i < probs.size(); i++) {
		if (probs[i] > 0.0f) {
			last_nonzero = static_cast<int32_t>(i);
			cum += probs[i];
			if (u < cum)
				return static_cast<int32_t>(i);
		}
	}
	return last_nonzero;
}

int32_t sample_token(const float *logits,
		     uint32_t vocab_size,
		     const EngineOptions &opts,
		     std::mt19937_64 &rng,
		     std::vector<float> *out_probs = nullptr)
{
	if (!std::isfinite(opts.temperature) || opts.temperature <= 0.0f) {
		int32_t tok = argmax_token(logits, vocab_size);
		if (out_probs) {
			out_probs->assign(vocab_size, 0.0f);
			if (tok >= 0 && static_cast<uint32_t>(tok) < vocab_size)
				(*out_probs)[static_cast<size_t>(tok)] = 1.0f;
		}
		return tok;
	}

	std::vector<float> local_probs;
	std::vector<float> &p = out_probs ? *out_probs : local_probs;
	build_filtered_probs(logits, vocab_size, opts.temperature, opts.top_k, opts.top_p, p);
	return sample_from_probs(p, rng);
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
	draft_gguf_.close();
	gguf_.close();
}

int DualGpuEngine::prefill_chunks(ComputeBackend *backend,
				  const std::vector<int32_t> &prompt_ids,
				  uint32_t layer_start,
				  uint32_t layer_end,
				  uint32_t &last_n_out)
{
	const uint32_t prompt_len = static_cast<uint32_t>(prompt_ids.size());
	const uint32_t chunk = std::max<uint32_t>(1u, opts_.prefill_chunk);
	uint32_t pos = 0u;
	uint32_t last_n = 0u;
	while (pos < prompt_len) {
		const uint32_t n = std::min(chunk, prompt_len - pos);
		int rc = backend->embed_tokens(prompt_ids.data() + pos, n);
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

bool DualGpuEngine::emit_token(int32_t tok,
			       uint32_t max_tokens,
			       RunStats &stats,
			       const TokenCallback &on_token)
{
	stats.generated_ids.push_back(tok);
	stats.generated_tokens++;
	if (on_token)
		on_token(tok, tok_.decode_token(tok));
	return tok_.is_eos(tok) || stats.generated_tokens >= max_tokens;
}

int DualGpuEngine::decode_single_backend(ComputeBackend *backend,
					 const ModelConfig &cfg,
					 int32_t cur_tok,
					 uint32_t pos,
					 uint32_t max_tokens,
					 std::vector<float> &logits,
					 std::mt19937_64 &rng,
					 RunStats &stats,
					 const TokenCallback &on_token,
					 std::string *err,
					 const char *err_prefix)
{
	const auto t_dec0 = SteadyClock::now();
	while (stats.generated_tokens < max_tokens && pos < opts_.context_len) {
		int rc = backend->embed_tokens(&cur_tok, 1u);
		if (rc == 0)
			rc = backend->run_layer_range(0u, cfg.n_layers, pos, 1u);
		if (rc == 0)
			rc = backend->final_norm_and_lm_head(1u, true, logits.data());
		if (rc == 0)
			rc = backend->sync();
		if (rc != 0) {
			set_err(err, std::string(err_prefix) + " (" + std::to_string(rc) + ")");
			return rc;
		}
		pos++;

		if (opts_.dump_logits)
			stats.last_logits = logits;

		cur_tok = sample_token(logits.data(), cfg.vocab_size, opts_, rng);
		if (emit_token(cur_tok, max_tokens, stats, on_token))
			break;
	}
	const auto t_dec1 = SteadyClock::now();
	stats.decode_ms = elapsed_ms(t_dec0, t_dec1);
	return 0;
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
	if (opts_.prefill_chunk == 0u)
		opts_.prefill_chunk = 128u;
	if (opts_.draft_tokens == 0u)
		opts_.draft_tokens = 4u;

	int rc = gguf_.open(opts_.model_path, err);
	if (rc != 0) {
		shutdown();
		return rc;
	}

	rc = gguf_.parse_model_config(cfg_, err);
	if (rc != 0) {
		shutdown();
		return rc;
	}

	rc = tok_.load_from_gguf(gguf_, err);
	if (rc != 0) {
		shutdown();
		return rc;
	}

	if (opts_.context_len == 0u)
		opts_.context_len = cfg_.max_seq_len > 0u ? cfg_.max_seq_len : 2048u;
	else if (cfg_.max_seq_len > 0u && opts_.context_len > cfg_.max_seq_len)
		opts_.context_len = cfg_.max_seq_len;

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
		rc = primary_->load_model(gguf_, cfg_, 0u, cfg_.n_layers, true, true);
		if (rc != 0) {
			set_err(err, "primary load_model failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}
		rc = primary_->alloc_state(opts_.context_len);
		if (rc != 0) {
			set_err(err, "primary alloc_state failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}
		return 0;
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
		const uint32_t split = resolve_split_layer(cfg_, opts_.split_layer);

		primary_   = make_backend(opts_.first_gpu, err);
		secondary_ = make_backend(opts_.second_gpu, err);
		if (!primary_ || !secondary_) {
			shutdown();
			return -EIO;
		}

		rc = primary_->load_model(gguf_, cfg_, 0u, split, true, false);
		if (rc != 0) {
			set_err(err, "layer-split primary load_model failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}
		rc = secondary_->load_model(gguf_, cfg_, split, cfg_.n_layers, false, true);
		if (rc != 0) {
			set_err(err, "layer-split secondary load_model failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}

		rc = primary_->alloc_state(opts_.context_len);
		if (rc == 0)
			rc = secondary_->alloc_state(opts_.context_len);
		if (rc != 0) {
			set_err(err, "layer-split alloc_state failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}

		/* Keep LayerSplit 4-slot arena inside a single 64 MiB Cinder DART slab. */
		constexpr size_t kMaxLayerSplitSlot = 16u * 1024u * 1024u;
		const size_t elem_bytes = opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
		const size_t per_tok_bytes = static_cast<size_t>(cfg_.d_model) * elem_bytes;
		if (per_tok_bytes > 0u) {
			const uint32_t max_chunk = std::max<uint32_t>(
				1u, static_cast<uint32_t>(kMaxLayerSplitSlot / per_tok_bytes));
			if (opts_.prefill_chunk > max_chunk)
				opts_.prefill_chunk = max_chunk;
		}
		const size_t raw_slot = static_cast<size_t>(opts_.prefill_chunk) * per_tok_bytes;
		const size_t slot_stride = align_up(std::max<size_t>(raw_slot, CINDER_METAL_PAGE_SIZE),
						    CINDER_METAL_PAGE_SIZE);
		const uint32_t slot_count = 4u;
		rc = alloc_shared_arena(slot_stride * slot_count, slot_count, slot_stride, err);
		if (rc != 0) {
			shutdown();
			return rc;
		}
		return 0;
	}

	case ExecMode::Speculative: {
		if (opts_.draft_model_path.empty()) {
			set_err(err, "speculative mode requires draft_model_path");
			shutdown();
			return -EINVAL;
		}
		rc = draft_gguf_.open(opts_.draft_model_path, err);
		if (rc != 0) {
			shutdown();
			return rc;
		}
		rc = draft_gguf_.parse_model_config(draft_cfg_, err);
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

		rc = primary_->load_model(gguf_, cfg_, 0u, cfg_.n_layers, true, true);
		if (rc != 0) {
			set_err(err, "speculative target load_model failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}
		rc = secondary_->load_model(draft_gguf_, draft_cfg_, 0u, draft_cfg_.n_layers, true, true);
		if (rc != 0) {
			set_err(err, "speculative draft load_model failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}

		rc = primary_->alloc_state(opts_.context_len);
		if (rc == 0)
			rc = secondary_->alloc_state(opts_.context_len);
		if (rc != 0) {
			set_err(err, "speculative alloc_state failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}

		rc = alloc_shared_arena(CINDER_METAL_PAGE_SIZE, 1u, CINDER_METAL_PAGE_SIZE, err);
		if (rc != 0) {
			shutdown();
			return rc;
		}
		return 0;
	}

	case ExecMode::PrefillDecode: {
		primary_   = make_backend(opts_.prefill_gpu, err);
		secondary_ = make_backend(opts_.decode_gpu, err);
		if (!primary_ || !secondary_) {
			shutdown();
			return -EIO;
		}

		rc = primary_->load_model(gguf_, cfg_, 0u, cfg_.n_layers, true, true);
		if (rc != 0) {
			set_err(err, "prefill-decode primary load_model failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}
		rc = secondary_->load_model(gguf_, cfg_, 0u, cfg_.n_layers, true, true);
		if (rc != 0) {
			set_err(err, "prefill-decode secondary load_model failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}

		rc = primary_->alloc_state(opts_.context_len);
		if (rc == 0)
			rc = secondary_->alloc_state(opts_.context_len);
		if (rc != 0) {
			set_err(err, "prefill-decode alloc_state failed (" + std::to_string(rc) + ")");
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
		return 0;
	}
	}

	set_err(err, "unsupported ExecMode");
	shutdown();
	return -EINVAL;
}

int DualGpuEngine::generate(const std::vector<int32_t> &prompt_ids,
			    uint32_t max_tokens,
			    RunStats &stats,
			    const TokenCallback &on_token,
			    std::string *err)
{
	stats = RunStats{};
	if (!primary_) {
		set_err(err, "engine not initialized");
		return -EINVAL;
	}
	if (prompt_ids.empty()) {
		set_err(err, "prompt_ids is empty");
		return -EINVAL;
	}
	if (prompt_ids.size() > opts_.context_len) {
		set_err(err, "prompt length exceeds context_len");
		return -EINVAL;
	}

	stats.prompt_tokens = static_cast<uint32_t>(prompt_ids.size());
	if (shared_) {
		struct cinder_metal_buf_info info;
		if (cinder_metal_buf_get_info(shared_, &info) == 0)
			stats.shared_zero_copy = info.is_zero_copy;
	}

	sync_backends();
	primary_->reset_state();
	if (secondary_)
		secondary_->reset_state();
	if (ring_)
		(void)cinder_metal_ring_reset(ring_);

	switch (opts_.mode) {
	case ExecMode::SingleCpu:
	case ExecMode::SingleMetal:
	case ExecMode::SingleHip:
		return run_single(prompt_ids, max_tokens, stats, on_token, err);
	case ExecMode::LayerSplit:
		return run_layer_split(prompt_ids, max_tokens, stats, on_token, err);
	case ExecMode::Speculative:
		return run_speculative(prompt_ids, max_tokens, stats, on_token, err);
	case ExecMode::PrefillDecode:
		return run_prefill_decode(prompt_ids, max_tokens, stats, on_token, err);
	}

	set_err(err, "unsupported ExecMode");
	return -EINVAL;
}

int DualGpuEngine::run_single(const std::vector<int32_t> &prompt_ids,
			      uint32_t max_tokens,
			      RunStats &stats,
			      const TokenCallback &on_token,
			      std::string *err)
{
	int rc = primary_->bind_thread();
	if (rc != 0) {
		set_err(err, "primary bind_thread failed");
		return rc;
	}

	const uint32_t prompt_len = static_cast<uint32_t>(prompt_ids.size());
	std::vector<float> logits(cfg_.vocab_size);
	std::mt19937_64 rng(opts_.seed);

	const auto t_pf0 = SteadyClock::now();
	uint32_t last_n = 0u;
	rc = prefill_chunks(primary_.get(), prompt_ids, 0u, cfg_.n_layers, last_n);
	if (rc != 0) {
		set_err(err, "single prefill failed (" + std::to_string(rc) + ")");
		return rc;
	}

	rc = primary_->final_norm_and_lm_head(last_n, true, logits.data());
	if (rc == 0)
		rc = primary_->sync();
	if (rc != 0) {
		set_err(err, "single prefill lm_head failed (" + std::to_string(rc) + ")");
		return rc;
	}
	const auto t_pf1 = SteadyClock::now();
	stats.prefill_ms = elapsed_ms(t_pf0, t_pf1);

	if (opts_.dump_logits)
		stats.last_logits = logits;
	if (max_tokens == 0u)
		return 0;

	int32_t cur_tok = sample_token(logits.data(), cfg_.vocab_size, opts_, rng);
	if (emit_token(cur_tok, max_tokens, stats, on_token))
		return 0;

	return decode_single_backend(primary_.get(), cfg_, cur_tok, prompt_len,
				     max_tokens, logits, rng, stats, on_token,
				     err, "single decode failed");
}

int DualGpuEngine::run_layer_split(const std::vector<int32_t> &prompt_ids,
				   uint32_t max_tokens,
				   RunStats &stats,
				   const TokenCallback &on_token,
				   std::string *err)
{
	const uint32_t split = resolve_split_layer(cfg_, opts_.split_layer);
	const uint32_t prompt_len = static_cast<uint32_t>(prompt_ids.size());
	const uint32_t chunk = std::max<uint32_t>(1u, opts_.prefill_chunk);
	const size_t elem_bytes = opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const uint32_t dir = (primary_->kind() == BackendKind::Metal)
				     ? CINDER_METAL_DIR_METAL_TO_R9700
				     : CINDER_METAL_DIR_R9700_TO_METAL;

	std::vector<float> logits(cfg_.vocab_size);
	std::mt19937_64 rng(opts_.seed);

	const auto t_pf0 = SteadyClock::now();

	if (prompt_len > chunk) {
		/* Pipelined multi-chunk prefill over 4-slot cinder_metal_ring */
		const uint32_t n_chunks = (prompt_len + chunk - 1u) / chunk;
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
				if (failed.load(std::memory_order_acquire))
					return;
				const uint32_t p = c * chunk;
				const uint32_t n = std::min(chunk, prompt_len - p);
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
				const size_t payload = static_cast<size_t>(n) * cfg_.d_model * elem_bytes;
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

				if (rc == 0)
					rc = secondary_->run_layer_range(split, cfg_.n_layers, p, n);
				if (rc == 0 && c + 1u == n_chunks)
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
	} else {
		/* Single-chunk prefill */
		int rc = primary_->bind_thread();
		if (rc == 0)
			rc = primary_->embed_tokens(prompt_ids.data(), prompt_len);
		if (rc == 0)
			rc = primary_->run_layer_range(0u, split, 0u, prompt_len);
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
		const size_t payload = static_cast<size_t>(prompt_len) * cfg_.d_model * elem_bytes;
		rc = primary_->write_hidden_to_shared(shared_, wslot.byte_offset, prompt_len, opts_.wire_f32);
		if (rc == 0)
			rc = primary_->sync();
		if (rc == 0)
			rc = cinder_metal_ring_publish(ring_, wslot.slot_index, payload, dir, prompt_len);

		struct cinder_metal_ring_slot rslot;
		if (rc == 0)
			rc = secondary_->bind_thread();
		if (rc == 0)
			rc = cinder_metal_ring_acquire_read(ring_, UINT64_MAX, &rslot);
		if (rc == 0)
			rc = secondary_->read_hidden_from_shared(shared_, rslot.byte_offset, prompt_len, opts_.wire_f32);
		if (rc == 0)
			rc = secondary_->sync();
		const auto th1 = SteadyClock::now();
		if (rc == 0)
			rc = cinder_metal_ring_release_read(ring_, rslot.slot_index);

		stats.handoff_total_us += elapsed_us(th0, th1);
		stats.handoff_count++;

		if (rc == 0)
			rc = secondary_->run_layer_range(split, cfg_.n_layers, 0u, prompt_len);
		if (rc == 0)
			rc = secondary_->final_norm_and_lm_head(prompt_len, true, logits.data());
		if (rc == 0)
			rc = secondary_->sync();
		if (rc != 0) {
			sync_backends();
			(void)cinder_metal_ring_reset(ring_);
			set_err(err, "layer-split secondary prefill failed (" + std::to_string(rc) + ")");
			return rc;
		}
	}

	const auto t_pf1 = SteadyClock::now();
	stats.prefill_ms = elapsed_ms(t_pf0, t_pf1);

	if (opts_.dump_logits)
		stats.last_logits = logits;
	if (max_tokens == 0u)
		return 0;

	int32_t cur_tok = sample_token(logits.data(), cfg_.vocab_size, opts_, rng);
	if (emit_token(cur_tok, max_tokens, stats, on_token))
		return 0;

	uint32_t pos = prompt_len;
	const size_t tok_payload = static_cast<size_t>(cfg_.d_model) * elem_bytes;

	const auto t_dec0 = SteadyClock::now();
	while (stats.generated_tokens < max_tokens && pos < opts_.context_len) {
		int rc = primary_->bind_thread();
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
		pos++;

		if (opts_.dump_logits)
			stats.last_logits = logits;

		cur_tok = sample_token(logits.data(), cfg_.vocab_size, opts_, rng);
		if (emit_token(cur_tok, max_tokens, stats, on_token))
			break;
	}
	const auto t_dec1 = SteadyClock::now();
	stats.decode_ms = elapsed_ms(t_dec0, t_dec1);

	return 0;
}

int DualGpuEngine::run_speculative(const std::vector<int32_t> &prompt_ids,
				   uint32_t max_tokens,
				   RunStats &stats,
				   const TokenCallback &on_token,
				   std::string *err)
{
	const uint32_t prompt_len = static_cast<uint32_t>(prompt_ids.size());
	const uint32_t V = cfg_.vocab_size;
	const bool target_has_linear = has_linear_layers(cfg_);
	const bool draft_has_linear  = has_linear_layers(draft_cfg_);

	std::vector<float> target_logits(V);
	std::mt19937_64 rng(opts_.seed);

	/* Parallel prompt prefill on target (primary_) and draft (secondary_) */
	const auto t_pf0 = SteadyClock::now();
	int target_rc = 0;
	int draft_rc  = 0;

	std::thread t_target([&]() {
		int rc = primary_->bind_thread();
		uint32_t last_n = 0u;
		if (rc == 0)
			rc = prefill_chunks(primary_.get(), prompt_ids, 0u, cfg_.n_layers, last_n);
		if (rc == 0)
			rc = primary_->final_norm_and_lm_head(last_n, true, target_logits.data());
		if (rc == 0)
			rc = primary_->sync();
		target_rc = rc;
	});

	std::thread t_draft([&]() {
		int rc = secondary_->bind_thread();
		uint32_t last_n = 0u;
		if (rc == 0)
			rc = prefill_chunks(secondary_.get(), prompt_ids, 0u, draft_cfg_.n_layers, last_n);
		if (rc == 0)
			rc = secondary_->sync();
		draft_rc = rc;
	});

	t_target.join();
	t_draft.join();

	if (target_rc != 0 || draft_rc != 0) {
		int rc = target_rc != 0 ? target_rc : draft_rc;
		set_err(err, "speculative prefill failed (" + std::to_string(rc) + ")");
		return rc;
	}
	const auto t_pf1 = SteadyClock::now();
	stats.prefill_ms = elapsed_ms(t_pf0, t_pf1);

	if (opts_.dump_logits)
		stats.last_logits = target_logits;
	if (max_tokens == 0u)
		return 0;

	int32_t cur_tok = sample_token(target_logits.data(), V, opts_, rng);
	if (emit_token(cur_tok, max_tokens, stats, on_token))
		return 0;

	struct cinder_metal_buf_info shared_info;
	if (cinder_metal_buf_get_info(shared_, &shared_info) != 0 || !shared_info.cpu_ptr) {
		set_err(err, "speculative shared buffer info failed");
		return -EIO;
	}

	uint32_t pos = prompt_len;
	std::vector<float> draft_logits(V);
	std::vector<float> verify_logits;
	std::vector<int32_t> draft_ids;
	std::vector<std::vector<float>> draft_probs;
	std::vector<float> target_p;
	std::vector<float> residual_p;

	const auto t_dec0 = SteadyClock::now();

	while (stats.generated_tokens < max_tokens && pos < opts_.context_len) {
		const uint32_t remaining = max_tokens - stats.generated_tokens;
		const uint32_t ctx_left  = opts_.context_len - pos;
		const uint32_t max_pkt_k = static_cast<uint32_t>(
			(CINDER_METAL_PAGE_SIZE - sizeof(uint32_t)) / sizeof(int32_t));
		const uint32_t K = std::min<uint32_t>(
			{opts_.draft_tokens, remaining, ctx_left > 1u ? (ctx_left - 1u) : 0u, max_pkt_k});

		if (K == 0u) {
			/* Only 1 context slot left: fall back to single target decode step */
			int rc = primary_->bind_thread();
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
			pos++;
			if (opts_.dump_logits)
				stats.last_logits = target_logits;
			cur_tok = sample_token(target_logits.data(), V, opts_, rng);
			stats.generated_ids.push_back(cur_tok);
			stats.generated_tokens++;
			if (on_token)
				on_token(cur_tok, tok_.decode_token(cur_tok));
			break;
		}

		/* 1. Snapshot recurrent states (both models reflect exact prefix [0..pos)) */
		int rc = primary_->bind_thread();
		if (rc == 0)
			rc = primary_->snapshot_recurrent_state();
		if (rc == 0)
			rc = secondary_->bind_thread();
		if (rc == 0)
			rc = secondary_->snapshot_recurrent_state();
		if (rc != 0) {
			set_err(err, "speculative snapshot_recurrent_state failed");
			return rc;
		}

		/* 2. Draft K tokens autoregressively on secondary_ */
		const bool stochastic = std::isfinite(opts_.temperature) && opts_.temperature > 0.0f;
		draft_ids.resize(K);
		if (stochastic)
			draft_probs.resize(K);
		else
			draft_probs.clear();

		int32_t d_in = cur_tok;
		for (uint32_t i = 0; i < K; i++) {
			rc = secondary_->embed_tokens(&d_in, 1u);
			if (rc == 0)
				rc = secondary_->run_layer_range(0u, draft_cfg_.n_layers, pos + i, 1u);
			if (rc == 0)
				rc = secondary_->final_norm_and_lm_head(1u, true, draft_logits.data());
			if (rc == 0)
				rc = secondary_->sync();
			if (rc != 0) {
				set_err(err, "speculative draft step failed (" + std::to_string(rc) + ")");
				return rc;
			}

			int32_t next_d = sample_token(draft_logits.data(), V, opts_, rng,
						      stochastic ? &draft_probs[i] : nullptr);
			draft_ids[i] = next_d;
			d_in = next_d;
		}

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

		/* CPU wrote pkt into cpu_ptr: use R9700_TO_METAL so staged sync preserves cpu_ptr */
		rc = cinder_metal_ring_publish(ring_, wslot.slot_index, pkt_bytes,
					       CINDER_METAL_DIR_R9700_TO_METAL, pos);
		struct cinder_metal_ring_slot rslot;
		if (rc == 0)
			rc = cinder_metal_ring_acquire_read(ring_, UINT64_MAX, &rslot);

		std::vector<int32_t> verify_tokens(K + 1u);
		verify_tokens[0] = cur_tok;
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

		/* 3. Batched verify of [cur_tok, d_0, ..., d_{K-1}] on primary_ */
		verify_logits.resize(static_cast<size_t>(K + 1u) * V);
		rc = primary_->bind_thread();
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

		/* 4. Exact greedy or Leviathan rejection sampling */
		uint32_t n_accepted = 0u;
		int32_t bonus_tok = 0;
		bool all_accepted = true;

		for (uint32_t i = 0; i < K; i++) {
			const float *t_logits = verify_logits.data() + static_cast<size_t>(i) * V;
			const int32_t d_tok = verify_tokens[i + 1u];

			if (!stochastic) {
				const int32_t t_tok = argmax_token(t_logits, V);
				if (t_tok == d_tok) {
					n_accepted++;
				} else {
					bonus_tok = t_tok;
					all_accepted = false;
					break;
				}
			} else {
				build_filtered_probs(t_logits, V, opts_.temperature,
						     opts_.top_k, opts_.top_p, target_p);
				const float px = target_p[static_cast<size_t>(d_tok)];
				const float qx = draft_probs[i][static_cast<size_t>(d_tok)];
				const float accept_prob =
					(qx > 0.0f) ? std::min(1.0f, px / qx)
						    : (px > 0.0f ? 1.0f : 0.0f);
				std::uniform_real_distribution<float> dist(0.0f, 1.0f);
				if (dist(rng) < accept_prob) {
					n_accepted++;
				} else {
					residual_p.resize(V);
					double rsum = 0.0;
					for (uint32_t v = 0; v < V; v++) {
						float diff = target_p[v] - draft_probs[i][v];
						float pos_d = diff > 0.0f ? diff : 0.0f;
						residual_p[v] = pos_d;
						rsum += static_cast<double>(pos_d);
					}
					if (rsum > 0.0) {
						const float inv = static_cast<float>(1.0 / rsum);
						for (uint32_t v = 0; v < V; v++)
							residual_p[v] *= inv;
						bonus_tok = sample_from_probs(residual_p, rng);
					} else {
						bonus_tok = sample_from_probs(target_p, rng);
					}
					all_accepted = false;
					break;
				}
			}
		}

		if (all_accepted) {
			const float *last_t_logits = verify_logits.data() + static_cast<size_t>(K) * V;
			bonus_tok = sample_token(last_t_logits, V, opts_, rng);
		}

		stats.spec_rounds++;
		stats.spec_drafted  += K;
		stats.spec_accepted += n_accepted;

		/* 5. Emit accepted tokens + bonus token */
		bool done = false;
		uint32_t last_logit_idx = n_accepted;

		for (uint32_t i = 0; i < n_accepted; i++) {
			const int32_t tok = verify_tokens[i + 1u];
			stats.generated_ids.push_back(tok);
			stats.generated_tokens++;
			last_logit_idx = i;
			if (on_token)
				on_token(tok, tok_.decode_token(tok));
			if (tok_.is_eos(tok) || stats.generated_tokens >= max_tokens) {
				done = true;
				break;
			}
		}

		if (!done && stats.generated_tokens < max_tokens) {
			stats.generated_ids.push_back(bonus_tok);
			stats.generated_tokens++;
			last_logit_idx = n_accepted;
			if (on_token)
				on_token(bonus_tok, tok_.decode_token(bonus_tok));
			if (tok_.is_eos(bonus_tok) || stats.generated_tokens >= max_tokens)
				done = true;
		}

		if (opts_.dump_logits) {
			const float *src = verify_logits.data() +
					   static_cast<size_t>(last_logit_idx) * V;
			stats.last_logits.assign(src, src + V);
		}

		if (done)
			break;

		/*
		 * 6. Synchronize both KV caches and DeltaNet recurrent states to exact
		 *    prefix length (pos + n_accepted + 1) representing:
		 *    verify_tokens[0 .. n_accepted] = [cur_tok, d_0, ..., d_{n_accepted-1}].
		 */
		const uint32_t accepted_prefix_len = n_accepted + 1u;

		if (n_accepted < K && target_has_linear) {
			rc = primary_->bind_thread();
			if (rc == 0)
				rc = primary_->rollback_recurrent_state();
			if (rc == 0)
				rc = primary_->embed_tokens(verify_tokens.data(), accepted_prefix_len);
			if (rc == 0)
				rc = primary_->run_layer_range(0u, cfg_.n_layers, pos, accepted_prefix_len);
			if (rc == 0)
				rc = primary_->sync();
			if (rc != 0) {
				set_err(err, "speculative target rollback replay failed");
				return rc;
			}
		}

		rc = secondary_->bind_thread();
		if (rc != 0) {
			set_err(err, "speculative draft bind_thread failed");
			return rc;
		}
		if (n_accepted == K) {
			/* Drafter processed [cur_tok, d_0..d_{K-2}] (K tokens); advance by d_{K-1} */
			const int32_t last_d = verify_tokens[K];
			rc = secondary_->embed_tokens(&last_d, 1u);
			if (rc == 0)
				rc = secondary_->run_layer_range(0u, draft_cfg_.n_layers, pos + K, 1u);
			if (rc == 0)
				rc = secondary_->sync();
		} else if (accepted_prefix_len < K && draft_has_linear) {
			/* Drafter processed K tokens, need only accepted_prefix_len (< K) */
			rc = secondary_->rollback_recurrent_state();
			if (rc == 0)
				rc = secondary_->embed_tokens(verify_tokens.data(), accepted_prefix_len);
			if (rc == 0)
				rc = secondary_->run_layer_range(0u, draft_cfg_.n_layers, pos, accepted_prefix_len);
			if (rc == 0)
				rc = secondary_->sync();
		}
		if (rc != 0) {
			set_err(err, "speculative draft state sync failed");
			return rc;
		}

		pos += accepted_prefix_len;
		cur_tok = bonus_tok;
	}

	const auto t_dec1 = SteadyClock::now();
	stats.decode_ms = elapsed_ms(t_dec0, t_dec1);
	return 0;
}

int DualGpuEngine::run_prefill_decode(const std::vector<int32_t> &prompt_ids,
				      uint32_t max_tokens,
				      RunStats &stats,
				      const TokenCallback &on_token,
				      std::string *err)
{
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
	std::mt19937_64 rng(opts_.seed);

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
			if (rc == 0)
				rc = primary_->embed_tokens(prompt_ids.data(), prompt_len);
			if (rc != 0) {
				prod_rc = rc;
				failed.store(true, std::memory_order_release);
				return;
			}

			for (uint32_t l = 0; l < cfg_.n_layers; l++) {
				if (failed.load(std::memory_order_acquire))
					return;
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
		rc = prefill_chunks(primary_.get(), prompt_ids, 0u, cfg_.n_layers, last_n);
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

	if (opts_.dump_logits)
		stats.last_logits = logits;
	if (max_tokens == 0u)
		return 0;

	int32_t cur_tok = sample_token(logits.data(), cfg_.vocab_size, opts_, rng);
	if (emit_token(cur_tok, max_tokens, stats, on_token))
		return 0;

	int rc = secondary_->bind_thread();
	if (rc != 0) {
		set_err(err, "prefill-decode secondary bind_thread failed");
		return rc;
	}

	return decode_single_backend(secondary_.get(), cfg_, cur_tok, prompt_len,
				     max_tokens, logits, rng, stats, on_token,
				     err, "prefill-decode decode step failed");
}

} /* namespace cinder */
