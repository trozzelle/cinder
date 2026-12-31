#include "runtime/scheduler/internal/scheduler_impl.h"
#include "backend/hip/hip_runtime.h"
#include "backend/metal/metal_runtime.h"
#include "runtime/cache/kv_swap_store.h"
#include "runtime/cache/prefix_cache.h"

#include <macrdna/metal.h>
#include <macrdna/metal_ring.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <utility>
#include <vector>

namespace cinder {
using namespace scheduler_internal;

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

void DualGpuEngine::rebuild_spec_drafter()
{
	spec_drafter_.reset();
	if (opts_.mode != ExecMode::Speculative)
		return;
	switch (opts_.draft_mode) {
	case DraftMode::Ngram:
		spec_drafter_ = make_ngram_spec_drafter(nullptr, opts_.ngram_min_match);
		break;
	case DraftMode::DFlash2:
		if (primary_ && primary_->sidecar_drafter_host()) {
			spec_drafter_ = make_sidecar_spec_drafter(*primary_->sidecar_drafter_host(),
			                                          SidecarDrafterKind::DFlash2,
			                                          primary_.get());
		}
		break;
	case DraftMode::Eagle3:
		if (primary_ && primary_->sidecar_drafter_host()) {
			spec_drafter_ = make_sidecar_spec_drafter(*primary_->sidecar_drafter_host(),
			                                          SidecarDrafterKind::Eagle3,
			                                          primary_.get());
		}
		break;
	case DraftMode::Mtp:
		spec_drafter_ = make_mtp_spec_drafter(primary_.get(), draft_backend(), shared_,
		                                      cfg_.mtp_hidden_dim(), cfg_.vocab_size,
		                                      opts_.wire_f32);
		break;
	case DraftMode::External:
		spec_drafter_ = make_external_spec_drafter(secondary_.get(), &draft_cfg_);
		break;
	}
}

void DualGpuEngine::shutdown()
{
	/* Stop execution worker before draining GPU queues and tearing down shared arena / backends */
	destroy_exec_state();
	/*
	 * Drain all GPU queues BEFORE resetting the ring or releasing the shared
	 * zero-copy arena (macrdna_metal_ring_reset / macrdna_metal_buf_destroy
	 * require idle GPUs so no in-flight DMA/compute touches r9700_gpuva or MTLBuffer).
	 */
	sync_backends();
	/* Strict reverse teardown: ring -> shared buf -> backends -> metal ctx -> ggufs */
	if (ring_) {
		(void)macrdna_metal_ring_reset(ring_);
		(void)macrdna_metal_ring_destroy(ring_);
		ring_ = nullptr;
	}
	if (shared_) {
		(void)macrdna_metal_buf_destroy(shared_);
		shared_ = nullptr;
	}
	spec_drafter_.reset();
	secondary_.reset();
	primary_.reset();
	if (vision_backend_) {
		vision_backend_->unload();
		vision_backend_.reset();
	}
	vision_embed_cache_.reset();
	vision_cfg_ = VisionConfig{};
	vision_model_fp_.fill(0u);
	vision_metal_rt_.reset();
	vision_hip_rt_.reset();
	if (audio_vlm_backend_) {
		audio_vlm_backend_->unload();
		audio_vlm_backend_.reset();
	}
	audio_embed_cache_.reset();
	audio_vlm_metal_rt_.reset();
	audio_vlm_hip_rt_.reset();
	snac_metal_rt_.reset();
	snac_hip_rt_.reset();
	if (mctx_) {
		if (mctx_owned_)
			macrdna_metal_ctx_destroy(mctx_);
		mctx_ = nullptr;
		mctx_owned_ = false;
	}
	draft_store_.reset();
	store_.reset();
	encoder_heads_ = EncoderHeadWeights{};
	if (kv_swap_store_) {
		kv_swap_store_->close();
		kv_swap_store_.reset();
	}
	if (prefix_cache_) {
		/* GPU / DART allocations are already released above; stop starting new SSD
		 * snapshot writes after 5 s (an in-flight write runs to completion). */
		(void)prefix_cache_->flush_to_disk(5000u);
		prefix_cache_.reset();
	}
	prefix_ns_hash_.fill(0u);
	prefix_portable_pure_kv_ = false;
	shared_zero_copy_ = false;
	effective_slots_ = 1u;
	resolved_split_layer_ = 0u;
	inkling2_segments_.clear();
	resolved_hip_experts_ = 0u;
	expert_in_offset_ = 0u;
	expert_route_offset_ = 0u;
	expert_out_offset_ = 0u;
	prefill_decode_slot_stride_ = 0u;
	same_gpu_spec_ = false;
	sidecar_tap_layers_.clear();
	spec_hold_cost_curve_.reset();
	effective_kv_seq_limit_ = 0u;
	{
		std::lock_guard<std::mutex> lk(kv_stats_mu_);
		cached_kv_stats_ = KvPoolStats{};
		cached_moe_cache_stats_ = MoeCacheStats{};
		cached_ls_pipe_stats_ = LayerSplitPipeStats{};
	}
	{
		std::lock_guard<std::mutex> lk(jlens_mu_);
		active_jlens_.reset();
	}
	{
		std::lock_guard<std::mutex> lk(lora_mu_);
		lora_registry_.clear();
		next_lora_id_ = 1u;
		lora_generation_.fetch_add(1u, std::memory_order_acq_rel);
	}
}

std::unique_ptr<ComputeBackend> DualGpuEngine::make_backend(GpuChoice choice, std::string *err)
{
	std::unique_ptr<ComputeBackend> b;

	switch (choice) {
	case GpuChoice::Cpu:
		b = cfg_.is_inkling2() ? create_inkling2_cpu_backend() : create_cpu_backend();
		if (!b)
			set_err(err, "create_cpu_backend returned null");
		break;

	case GpuChoice::Metal:
		if (ensure_metal_ctx(err) != 0)
			return nullptr;
		b = cfg_.is_inkling2() ? create_inkling2_metal_backend(mctx_)
		                       : create_metal_backend(mctx_);
		if (!b)
			set_err(err, "create_metal_backend returned null");
		break;

	case GpuChoice::Hip:
		b = cfg_.is_inkling2()
		            ? create_inkling2_hip_backend(opts_.hip_lib_path, opts_.hsaco_path)
		            : create_hip_backend(opts_.hip_lib_path, opts_.hsaco_path);
		if (!b)
			set_err(err, "create_hip_backend returned null");
		break;
	case GpuChoice::Cuda:
		b = cfg_.is_inkling2()
		            ? create_inkling2_cuda_backend(opts_.cuda_lib_path, opts_.cubin_path)
		            : create_cuda_backend(opts_.cuda_lib_path, opts_.cubin_path);
		if (!b)
			set_err(err, "create_cuda_backend returned null");
		break;

	default:
		set_err(err, "unknown GpuChoice");
		return nullptr;
	}

	if (!b)
		return nullptr;

	MatmulPath backend_matmul = opts_.matmul_path;
	bool cal_matmul_applied = false;
	if (choice == GpuChoice::Metal && !opts_.explicit_flags.matmul_path_set &&
	    opts_.matmul_path == MatmulPath::Auto && opts_.calibrated.metal_active &&
	    opts_.calibrated.has_matmul_path) {
		if (opts_.calibrated.matmul_path == "mpp") {
			backend_matmul = MatmulPath::Mpp;
			cal_matmul_applied = true;
		} else if (opts_.calibrated.matmul_path == "wmma") {
			backend_matmul = MatmulPath::Wmma;
			cal_matmul_applied = true;
		}
	}
	int rc = b->set_matmul_path(backend_matmul);
	if (rc == -ENOTSUP && cal_matmul_applied) {
		/* Calibrated Metal path unavailable (e.g., Metal 4 library absent): fall back to Auto. */
		rc = b->set_matmul_path(MatmulPath::Auto);
	}
	if (rc != 0) {
		set_err(err, std::string("--matmul-path ") + matmul_path_name(backend_matmul) +
		                     " unsupported on " + b->device_name() + " (" +
		                     std::to_string(rc) + ")");
		return nullptr;
	}
	b->set_hip_graph_enabled(choice == GpuChoice::Cuda ? opts_.enable_cuda_graph
	                                                   : opts_.enable_hip_graph);
	b->set_head_screen_mode(opts_.head_screen);
	/* The INT8 kernels must stay above every verify pass and batched decode, so only prompt chunks take them. */
	b->set_fast_prefill(opts_.fast_prefill ? std::max({kFastPrefillMinTokens,
	                                                   spec_max_verify_rows(opts_) + 1u,
	                                                   kMaxBatchSlots + 1u})
	                                       : 0u);
	return b;
}

int DualGpuEngine::ensure_metal_ctx(std::string *err)
{
	if (mctx_)
		return 0;
	int rc = create_or_borrow_metal_ctx(nullptr, &mctx_, &mctx_owned_, err);
	if (rc != 0 || !mctx_) {
		if (err && err->empty())
			set_err(err,
			        "create_or_borrow_metal_ctx failed (" + std::to_string(rc) + ")");
		return rc != 0 ? rc : -ENODEV;
	}
	return 0;
}

MetalRuntime *DualGpuEngine::ensure_metal_rt_for(std::unique_ptr<MetalRuntime> &slot,
                                                 const char *residency_label, std::string *err)
{
	if (slot && slot->ready())
		return slot.get();
	if (ensure_metal_ctx(err) != 0)
		return nullptr;
	auto rt = std::make_unique<MetalRuntime>();
	MetalRuntimeConfig rcfg;
	rcfg.borrowed_mctx = mctx_;
	rcfg.residency_label = residency_label;
	if (rt->init(rcfg, err) != 0)
		return nullptr;
	slot = std::move(rt);
	return slot.get();
}

HipRuntime *DualGpuEngine::ensure_hip_rt_for(std::unique_ptr<HipRuntime> &slot, std::string *err)
{
	if (slot && slot->ready())
		return slot.get();
	auto rt = std::make_unique<HipRuntime>();
	HipRuntimeConfig rcfg;
	rcfg.lib_path = opts_.hip_lib_path;
	rcfg.module_path = opts_.hsaco_path;
	rcfg.require_memset = false;
	if (rt->init(rcfg, err) != 0)
		return nullptr;
	slot = std::move(rt);
	return slot.get();
}

int DualGpuEngine::alloc_shared_arena(size_t arena_bytes, uint32_t slot_count, size_t slot_stride,
                                      std::string *err)
{
	if (slot_count == 0u || slot_count > MACRDNA_METAL_RING_MAX_SLOTS) {
		set_err(err, "invalid ring slot_count");
		return -EINVAL;
	}

	slot_stride = align_up(std::max<size_t>(slot_stride, MACRDNA_METAL_PAGE_SIZE),
	                       MACRDNA_METAL_PAGE_SIZE);
	const size_t min_arena = slot_stride * static_cast<size_t>(slot_count);
	arena_bytes = align_up(std::max(arena_bytes, min_arena), MACRDNA_METAL_PAGE_SIZE);

	if (int rc = ensure_metal_ctx(err); rc != 0)
		return rc;

	const struct macrdna_metal_hip_fns *hip_fns = nullptr;
	if (primary_ && primary_->hip_alloc_fns())
		hip_fns = primary_->hip_alloc_fns();
	else if (secondary_ && secondary_->hip_alloc_fns())
		hip_fns = secondary_->hip_alloc_fns();

	const uint32_t flags = opts_.force_staged ? MACRDNA_METAL_FLAG_FORCE_STAGED
	                                          : MACRDNA_METAL_FLAG_ALLOW_STAGED;

	int rc = 0;
	if (hip_fns) {
		rc = macrdna_metal_hip_alloc(mctx_, hip_fns, arena_bytes, flags, &shared_);
		if (rc != 0) {
			set_err(err, "macrdna_metal_hip_alloc failed (" + std::to_string(rc) + ")");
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
		rc = macrdna_metal_buf_wrap(mctx_, ptr, 0u, arena_bytes, flags, munmap_backing_free,
		                            nullptr, &shared_);
		if (rc != 0) {
			(void)munmap(ptr, arena_bytes);
			set_err(err, "macrdna_metal_buf_wrap failed (" + std::to_string(rc) + ")");
			return rc;
		}
	}

	rc = macrdna_metal_ring_create_for_buf(shared_, slot_count, slot_stride, &ring_);
	if (rc != 0) {
		(void)macrdna_metal_buf_destroy(shared_);
		shared_ = nullptr;
		set_err(err,
		        "macrdna_metal_ring_create_for_buf failed (" + std::to_string(rc) + ")");
		return rc;
	}

	if (shared_) {
		struct macrdna_metal_buf_info info;
		if (macrdna_metal_buf_get_info(shared_, &info) == 0)
			shared_zero_copy_ = info.is_zero_copy;
	}
	return 0;
}

int DualGpuEngine::init(const EngineOptions &opts, std::string *err)
{
	shutdown();
	opts_ = opts;

	int rc = ExecState::init_validate_and_load(*this, err);
	if (rc != 0)
		return rc;
	rc = ExecState::init_vision_and_audio(*this, err);
	if (rc != 0)
		return rc;
	rc = ExecState::init_isq_and_fit(*this, err);
	if (rc != 0)
		return rc;

	const bool auto_chunk = !opts_.prefill_chunk_explicit &&
	                        opts_.prefill_chunk == kDefaultPrefillChunk &&
	                        auto_prefill_chunk_device(opts_) != AutoChunkDevice::None;

	switch (opts_.mode) {
	case ExecMode::SingleCpu:
	case ExecMode::SingleMetal:
	case ExecMode::SingleHip:
	case ExecMode::SingleCuda:
		rc = ExecState::init_mode_single(*this, auto_chunk, err);
		break;
	case ExecMode::LayerSplit:
		rc = ExecState::init_mode_layer_split(*this, auto_chunk, err);
		break;
	case ExecMode::ExpertSplit:
		rc = ExecState::init_mode_expert_split(*this, auto_chunk, err);
		break;
	case ExecMode::Speculative:
		rc = ExecState::init_mode_speculative(*this, auto_chunk, err);
		break;
	case ExecMode::PrefillDecode:
		rc = ExecState::init_mode_prefill_decode(*this, auto_chunk, err);
		break;
	case ExecMode::PrefillAccel:
		rc = ExecState::init_mode_prefill_accel(*this, auto_chunk, err);
		break;
	default:
		set_err(err, "unsupported ExecMode");
		shutdown();
		return -EINVAL;
	}
	if (rc != 0)
		return rc;

	rc = ExecState::init_post_load(*this, err);
	if (rc != 0)
		return rc;

	init_exec_state();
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
	if (!primary_ || !exec_) {
		set_err(err, "engine not initialized");
		return -EINVAL;
	}
	if (cfg_.is_encoder_only()) {
		set_err(err, "model does not support text generation");
		return -ENOTSUP;
	}
	if (exec_has_work()) {
		set_err(err, "engine already has active batch work");
		return -EBUSY;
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

	bool done = false;
	int  done_rc = 0;
	std::string done_err;

	BatchSubmitItem item{};
	item.req      = req;
	item.on_token = on_token;
	item.on_done  = [&](int rc, const RunStats &st, const std::string &e) {
		done_rc  = rc;
		stats    = st;
		done_err = e;
		done     = true;
	};

	int src_rc = submit_batch_request(std::move(item));
	if (src_rc != 0) {
		set_err(err, "failed to submit request (" + std::to_string(src_rc) + ")");
		return src_rc;
	}

	std::string step_err;
	while (!done) {
		bool more = step_batch(&step_err, /*has_external_waiters=*/false);
		if (!more && !done)
			break;
	}

	if (!done) {
		set_err(err, !step_err.empty() ? step_err : "request did not complete");
		return -EIO;
	}
	if (done_rc != 0 && err)
		*err = !done_err.empty() ? done_err : step_err;
	return done_rc;
}

} /* namespace cinder */
