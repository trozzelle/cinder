/*
 * Cinder: engine/sidecar_hip.cpp
 *
 * Standalone AMD HIP 7 / NVIDIA CUDA sidecar speculative drafter host
 * implementing DFlash2 block-diffusion and EAGLE-3 autoregressive chain
 * drafting via HipRuntime, HipQuantRegistry, and HipSidecarTargetBridge.
 */

#include "backend/hip/sidecar_hip.h"

#include "quant/ggml_dequant.h"
#include "fit/head_screen.h"
#include "base/log.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>

namespace cinder
{
namespace
{

constexpr hipError_t kHipSuccess = 0;
constexpr int kHipMemcpyHostToDevice = 1;
constexpr int kHipMemcpyDeviceToHost = 2;
constexpr int kHipMemcpyDeviceToDevice = 3;

/*
 * DFlash2 drafter limits (kDflash2MaxTopK matches r9700_ops.hip; kDflash2MaxKeys caps dynamic
 * attention LDS). load() refuses a checkpoint beyond them before it touches device state.
 */
constexpr uint32_t kDflash2MaxKeys = 8208u;
constexpr uint32_t kDflash2MaxBlock = 16u;
constexpr uint32_t kDflash2MaxTopK = 32u;
constexpr uint32_t kDflash2MaxHeadDim = 256u;
constexpr uint32_t kDflash2IngestChunk = 128u;

constexpr uint32_t kEagle3MaxHeadDim = 256u;
constexpr uint32_t kEagle3IngestChunk = 128u;
constexpr uint32_t kEagle3DefaultDraftSteps = 16u;

constexpr uint32_t kHeadScreenMinVocab = 65536u;

inline void *ptr_add_bytes(void *base, size_t offset)
{
	return static_cast<uint8_t *>(base) + offset;
}

inline int set_err(std::string *err, int rc, const std::string &msg)
{
	if (err)
		*err = msg;
	return rc;
}

} /* namespace */

SidecarHipHost::SidecarHipHost(HipRuntime &rt, HipQuantRegistry &qreg,
                               HipSidecarTargetBridge bridge)
    : rt_(rt), qreg_(qreg), bridge_(bridge)
{
}

SidecarHipHost::~SidecarHipHost()
{
	unload();
	free_dev(dummy_buf_);
}

SidecarHipHost::TargetView SidecarHipHost::snapshot_target() const
{
	TargetView tv{};
	if (bridge_.snapshot_bridge) {
		bridge_.snapshot_bridge(bridge_.ctx, tv.bridge, tv.kernels, tv.dummy_buf,
		                        tv.matmul_path, tv.fast_prefill_min_tokens,
		                        tv.head_screen_mode, tv.tap_capture_ready);
	}
	if (!tv.kernels.rmsnorm)
		tv.kernels.rmsnorm = fn_core_rmsnorm_;
	if (!tv.kernels.swiglu)
		tv.kernels.swiglu = fn_core_swiglu_;
	if (!tv.kernels.add_residual)
		tv.kernels.add_residual = fn_core_add_res_;
	if (!tv.kernels.head_screen_draft_2b)
		tv.kernels.head_screen_draft_2b = fn_core_head_screen_2b_;
	if (!tv.dummy_buf)
		tv.dummy_buf = dummy_buf_;
	return tv;
}

void SidecarHipHost::mark_stream_dirty() const
{
	if (bridge_.mark_stream_dirty)
		bridge_.mark_stream_dirty(bridge_.ctx);
}

int SidecarHipHost::sync() const
{
	if (bridge_.sync_stream)
		return bridge_.sync_stream(bridge_.ctx);
	return rt_.sync_stream();
}

void SidecarHipHost::clear_tap_stage_rows() const
{
	if (bridge_.clear_tap_stage_rows)
		bridge_.clear_tap_stage_rows(bridge_.ctx);
}

void *SidecarHipHost::alloc_dev(size_t bytes) const
{
	if (bytes == 0u)
		bytes = 16u;
	void *ptr = nullptr;
	std::string err;
	if (rt_.malloc_device(&ptr, bytes, &err) != 0 || !ptr) {
		if (!err.empty()) {
			const char *comp =
				rt_.api().flavor == GpuRuntimeFlavor::Cuda ? "cuda" : "hip";
			CINDER_LOG_ERROR(comp, "sidecar: %s", err.c_str());
		}
		return nullptr;
	}
	return ptr;
}

void SidecarHipHost::free_dev(void *&ptr) const
{
	rt_.free_device(ptr);
}

int SidecarHipHost::memcpy_async(void *dst, const void *src, size_t bytes, int kind) const
{
	if (bytes == 0u)
		return 0;
	if (!rt_.ready())
		return -ENODEV;
	if (kind == kHipMemcpyDeviceToDevice) {
		std::string err;
		const int rc = rt_.copy_d2d(dst, src, bytes, nullptr, &err);
		if (rc != 0) {
			if (!err.empty()) {
				const char *comp =
					rt_.api().flavor == GpuRuntimeFlavor::Cuda ? "cuda" : "hip";
				CINDER_LOG_ERROR(comp, "sidecar: %s", err.c_str());
			}
			return rc;
		}
		mark_stream_dirty();
		return 0;
	}

	const HipRuntimeApi &api = rt_.api();
	void *const s = rt_.stream();
	hipError_t hrc = kHipSuccess;
	if (api.flavor == GpuRuntimeFlavor::Cuda) {
		if (kind == kHipMemcpyHostToDevice) {
			hrc = api.cuMemcpyHtoDAsync(
				static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst)), src, bytes,
				s);
		} else if (kind == kHipMemcpyDeviceToHost) {
			hrc = api.cuMemcpyDtoHAsync(
				dst, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src)), bytes,
				s);
		} else {
			return -EINVAL;
		}
	} else if (api.hipMemcpyAsync) {
		hrc = api.hipMemcpyAsync(dst, src, bytes, kind, s);
	} else if (kind == kHipMemcpyHostToDevice && api.hipMemcpyHtoDAsync) {
		hrc = api.hipMemcpyHtoDAsync(dst, src, bytes, s);
	} else if (kind == kHipMemcpyDeviceToHost && api.hipMemcpyDtoHAsync) {
		hrc = api.hipMemcpyDtoHAsync(dst, src, bytes, s);
	} else {
		return -ENOSYS;
	}
	if (hrc != kHipSuccess) {
		const char *comp = api.flavor == GpuRuntimeFlavor::Cuda ? "cuda" : "hip";
		CINDER_LOG_ERROR(comp, "sidecar: memcpyAsync(bytes=%zu, kind=%d) failed: %s", bytes,
		                 kind, rt_.format_error(hrc).c_str());
		return -EIO;
	}
	mark_stream_dirty();
	return 0;
}

int SidecarHipHost::upload_raw_dev_rc(const void *data, size_t bytes, void *&out_ptr) const
{
	out_ptr = nullptr;
	if (!data || bytes == 0u)
		return -EINVAL;
	void *ptr = alloc_dev(bytes);
	if (!ptr)
		return -ENOMEM;
	std::string err;
	const int rc = rt_.copy_h2d_chunked(ptr, data, bytes, nullptr, &err);
	if (rc != 0) {
		if (!err.empty()) {
			const char *comp =
				rt_.api().flavor == GpuRuntimeFlavor::Cuda ? "cuda" : "hip";
			CINDER_LOG_ERROR(comp, "sidecar: %s", err.c_str());
		}
		mark_stream_dirty();
		if (sync() != 0)
			(void)rt_.sync_stream();
		free_dev(ptr);
		return rc;
	}
	out_ptr = ptr;
	return 0;
}

int SidecarHipHost::launch_kernel_thunk(void *ctx, hipFunction_t fn, unsigned int gx,
                                        unsigned int gy, unsigned int gz, unsigned int bx,
                                        unsigned int by, unsigned int bz, unsigned int shared_bytes,
                                        void **params)
{
	return static_cast<const SidecarHipHost *>(ctx)->launch_kernel(fn, gx, gy, gz, bx, by, bz,
	                                                               shared_bytes, params);
}

int SidecarHipHost::launch_kernel(hipFunction_t fn, unsigned int gx, unsigned int gy,
                                  unsigned int gz, unsigned int bx, unsigned int by,
                                  unsigned int bz, unsigned int shared_bytes, void **params) const
{
	std::string err;
	const int rc =
		rt_.launch_kernel(fn, gx, gy, gz, bx, by, bz, shared_bytes, params, nullptr, &err);
	if (rc != 0) {
		if (!err.empty()) {
			const char *comp =
				rt_.api().flavor == GpuRuntimeFlavor::Cuda ? "cuda" : "hip";
			CINDER_LOG_ERROR(comp, "sidecar: %s", err.c_str());
		}
		return rc;
	}
	mark_stream_dirty();
	return 0;
}

HipQuantLaunchCtx SidecarHipHost::make_quant_launch_ctx(const TargetView &tv,
                                                        MatmulPath path_override) const
{
	HipQuantLaunchCtx lc{};
	lc.ctx = const_cast<SidecarHipHost *>(this);
	lc.dummy_buf = tv.dummy_buf;
	lc.matmul_path = path_override;
	lc.fast_prefill_min_tokens = tv.fast_prefill_min_tokens;
	lc.launch_kernel = &SidecarHipHost::launch_kernel_thunk;
	return lc;
}

int SidecarHipHost::launch_rmsnorm(const TargetView &tv, void *x, uint32_t x_elem_offset, void *w,
                                   void *out, uint32_t n_rows, uint32_t dim, float eps) const
{
	if (n_rows == 0u || dim == 0u)
		return 0;
	const unsigned int block = (dim <= 128u) ? 128u : 256u;
	return launch(tv.kernels.rmsnorm, n_rows, 1u, block, 0u, x, w, out, n_rows, dim, eps,
	              x_elem_offset);
}

int SidecarHipHost::launch_matmul(const TargetView &tv, void *x, uint32_t n_tokens,
                                  const HipWeight &w, void *bias, void *y) const
{
	return qreg_.launch_matmul(make_quant_launch_ctx(tv, tv.matmul_path), x, n_tokens, w, bias,
	                           y);
}

int SidecarHipHost::launch_matmul_fp32(const TargetView &tv, void *x, uint32_t n_tokens,
                                       const HipWeight &w, void *bias, void *y) const
{
	return qreg_.launch_matmul(make_quant_launch_ctx(tv, MatmulPath::Scalar), x, n_tokens, w,
	                           bias, y);
}

int SidecarHipHost::launch_head_matmul(const TargetView &tv, bool own_head, void *x,
                                       uint32_t n_tokens, const HipWeight &w, void *y) const
{
	int rc = launch_matmul(tv, x, n_tokens, w, nullptr, y);
	if (rc == 0 && !own_head && bridge_.apply_target_lm_head_lora)
		rc = bridge_.apply_target_lm_head_lora(bridge_.ctx, x, n_tokens, y);
	return rc;
}

int SidecarHipHost::launch_add_residual(const TargetView &tv, void *h, void *delta,
                                        uint32_t count) const
{
	if (count == 0u)
		return 0;
	return launch(tv.kernels.add_residual, (count + 255u) / 256u, 1u, 256u, 0u, h, delta,
	              count);
}

void *SidecarHipHost::drafter_alloc(std::vector<void *> &allocs, size_t bytes) const
{
	void *p = alloc_dev(bytes);
	if (p)
		allocs.push_back(p);
	return p;
}

int SidecarHipHost::drafter_upload_f32(std::vector<void *> &allocs, const std::vector<float> &v,
                                       size_t expected, void *&out) const
{
	out = nullptr;
	if (v.empty())
		return 0;
	if (v.size() != expected)
		return -EINVAL;
	void *p = nullptr;
	const int rc = upload_raw_dev_rc(v.data(), v.size() * sizeof(float), p);
	if (rc != 0)
		return rc;
	allocs.push_back(p);
	out = p;
	return 0;
}

int SidecarHipHost::drafter_upload_f16_buf(std::vector<void *> &allocs, const float *src,
                                           size_t rows, size_t cols, void *&out_buf) const
{
	out_buf = nullptr;
	if (!src || rows == 0u || cols == 0u)
		return -EINVAL;
	const size_t row_bytes = cols * sizeof(uint16_t);
	void *buf = drafter_alloc(allocs, row_bytes * rows);
	if (!buf)
		return -ENOMEM;
	constexpr size_t kChunkBytes = 64u << 20;
	const size_t rows_per_pass = std::max<size_t>(1u, kChunkBytes / row_bytes);
	std::vector<uint16_t> tmp(std::min(rows_per_pass, rows) * cols);
	for (size_t r0 = 0u; r0 < rows; r0 += rows_per_pass) {
		const size_t nr = std::min(rows_per_pass, rows - r0);
		const float *s = src + r0 * cols;
		for (size_t i = 0u; i < nr * cols; i++)
			tmp[i] = f32_to_f16(s[i]);
		std::string err;
		const int rc = rt_.copy_h2d_chunked(ptr_add_bytes(buf, r0 * row_bytes), tmp.data(),
		                                    nr * row_bytes, nullptr, &err);
		if (rc != 0) {
			if (!err.empty()) {
				const char *comp =
					rt_.api().flavor == GpuRuntimeFlavor::Cuda ? "cuda" : "hip";
				CINDER_LOG_ERROR(comp, "sidecar: %s", err.c_str());
			}
			mark_stream_dirty();
			if (sync() != 0)
				(void)rt_.sync_stream();
			return rc;
		}
	}
	out_buf = buf;
	return 0;
}

int SidecarHipHost::drafter_upload_f16_matrix(std::vector<void *> &allocs,
                                              const std::vector<float> &w, uint32_t K, uint32_t R,
                                              HipWeight &out) const
{
	if (K == 0u || R == 0u || w.size() != static_cast<size_t>(K) * R)
		return -EINVAL;
	void *buf = nullptr;
	const int rc = drafter_upload_f16_buf(allocs, w.data(), R, K, buf);
	if (rc != 0)
		return rc;
	HipWeight hw{};
	hw.type = GgmlType::F16;
	hw.n_planes = 1u;
	hw.K = K;
	hw.R = R;
	hw.plane_dtypes[0] = PlaneDtype::RawBlock;
	hw.plane_layouts[0] = PlaneLayout::RowMajor;
	hw.row_bytes[0] = static_cast<uint32_t>(static_cast<size_t>(K) * sizeof(uint16_t));
	hw.plane_bytes[0] = static_cast<size_t>(R) * hw.row_bytes[0];
	hw.bufs[0] = buf;
	out = hw;
	return 0;
}

int SidecarHipHost::drafter_build_head(const TargetView &tv, std::vector<void *> &allocs,
                                       const std::vector<float> &lm_head, uint32_t V, uint32_t H,
                                       HipWeight &out_head, void *&out_codes2, void *&out_scales2,
                                       bool &out_head_2b) const
{
	const bool want_2b =
		tv.head_screen_mode != HeadScreenMode::Off &&
		tv.kernels.head_screen_draft_2b != nullptr && (H % kHeadScreenGroupSize) == 0u &&
		(tv.head_screen_mode == HeadScreenMode::On || V >= kHeadScreenMinVocab);
	if (want_2b) {
		HeadScreenData hs;
		if (build_head_screen_draft2b_f32(lm_head.data(), lm_head.size(), V, H, hs) == 0 &&
		    hs.valid_draft2b()) {
			int rc = upload_raw_dev_rc(hs.codes2.data(),
			                           hs.codes2.size() * sizeof(uint32_t), out_codes2);
			if (rc != 0)
				return rc;
			allocs.push_back(out_codes2);
			rc = upload_raw_dev_rc(hs.scales2.data(),
			                       hs.scales2.size() * sizeof(uint16_t), out_scales2);
			if (rc != 0)
				return rc;
			allocs.push_back(out_scales2);
			out_head_2b = true;
			return 0;
		}
	}
	return drafter_upload_f16_matrix(allocs, lm_head, H, V, out_head);
}

int SidecarHipHost::drafter_head_norm_rope(void *x, void *norm_w, uint32_t n_rows, uint32_t n_heads,
                                           uint32_t head_dim, float rms_eps, uint32_t pos0,
                                           float rope_theta) const
{
	return launch(fn_d2_head_norm_rope_, n_heads, n_rows, 128u, 0u, x, norm_w, n_heads,
	              head_dim, rms_eps, pos0, rope_theta);
}

int SidecarHipHost::resolve_core_kernels(const HipSidecarCoreKernels &bridge_kernels,
                                         std::string *err)
{
	if ((bridge_kernels.rmsnorm && bridge_kernels.swiglu && bridge_kernels.add_residual) ||
	    core_kernels_ready_) {
		return 0;
	}
	if (!rt_.ready() || !rt_.module())
		return set_err(err, -ENOTSUP, "SidecarHipHost: HIP module is not loaded");
	struct Spec {
		const char *name;
		hipFunction_t bridge_fn;
		hipFunction_t *slot;
	};
	const Spec specs[] = {
		{"rmsnorm", bridge_kernels.rmsnorm, &fn_core_rmsnorm_},
		{"swiglu_mul", bridge_kernels.swiglu, &fn_core_swiglu_},
		{"add_residual", bridge_kernels.add_residual, &fn_core_add_res_},
	};
	for (const Spec &s : specs) {
		if (s.bridge_fn)
			continue;
		if (rt_.get_function(s.name, s.slot) != 0 || !*s.slot) {
			for (const Spec &cleared : specs)
				*cleared.slot = nullptr;
			core_kernels_ready_ = false;
			return set_err(err, -ENOTSUP,
			               std::string("SidecarHipHost: code object lacks '") + s.name +
			                       "' (rebuild r9700_ops.hsaco)");
		}
	}
	if (!bridge_kernels.head_screen_draft_2b && !core_head_screen_checked_) {
		core_head_screen_checked_ = true;
		void *hs_fn = nullptr;
		if (rt_.get_function("head_screen_draft_2b", &hs_fn) == 0 && hs_fn)
			fn_core_head_screen_2b_ = hs_fn;
	}
	core_kernels_ready_ = true;
	return 0;
}

int SidecarHipHost::resolve_tap_capture_kernel(bool tap_capture_ready, std::string *err)
{
	if (tap_capture_ready) {
		tap_capture_resolved_ = true;
		return 0;
	}
	if (tap_capture_resolved_ && fn_tap_capture_) {
		if (bridge_.on_tap_capture_resolved)
			bridge_.on_tap_capture_resolved(bridge_.ctx, fn_tap_capture_);
		return 0;
	}
	if (!rt_.ready() || !rt_.module())
		return set_err(err, -ENOTSUP, "SidecarHipHost: HIP module is not loaded");
	void *tap_fn = nullptr;
	if (rt_.get_function("dflash2_capture_tap", &tap_fn) != 0 || !tap_fn) {
		return set_err(err, -ENOTSUP,
		               "SidecarHipHost: code object lacks 'dflash2_capture_tap' "
		               "(rebuild r9700_ops.hsaco)");
	}
	fn_tap_capture_ = tap_fn;
	tap_capture_resolved_ = true;
	if (bridge_.on_tap_capture_resolved)
		bridge_.on_tap_capture_resolved(bridge_.ctx, tap_fn);
	return 0;
}

int SidecarHipHost::resolve_head_norm_rope_kernel(std::string *err)
{
	if (fn_d2_head_norm_rope_)
		return 0;
	if (!rt_.ready() || !rt_.module())
		return set_err(err, -ENOTSUP, "SidecarHipHost: HIP module is not loaded");
	hipFunction_t rope_fn = nullptr;
	if (rt_.get_function("dflash2_head_norm_rope", &rope_fn) != 0 || !rope_fn) {
		return set_err(err, -ENOTSUP,
		               "SidecarHipHost: code object lacks 'dflash2_head_norm_rope' "
		               "(rebuild r9700_ops.hsaco)");
	}
	fn_d2_head_norm_rope_ = rope_fn;
	return 0;
}

int SidecarHipHost::ensure_dummy_buf(void *bridge_dummy_buf, std::string *err)
{
	if (bridge_dummy_buf || dummy_buf_)
		return 0;
	void *p = alloc_dev(16u);
	if (!p)
		return set_err(err, -ENOMEM, "SidecarHipHost: out of device memory for dummy_buf");
	std::string zerr;
	if (rt_.has_memset()) {
		if (rt_.memset_async(p, 0, 16u, nullptr, &zerr) != 0) {
			free_dev(p);
			return set_err(err, -EIO,
			               zerr.empty() ? "SidecarHipHost: dummy_buf init failed"
			                            : zerr);
		}
		mark_stream_dirty();
		const int src = bridge_.sync_stream ? sync() : rt_.sync_stream(nullptr, &zerr);
		if (src != 0) {
			(void)rt_.sync_stream();
			free_dev(p);
			return set_err(err, src < 0 ? src : -EIO,
			               zerr.empty() ? "SidecarHipHost: dummy_buf init failed"
			                            : zerr);
		}
	}
	dummy_buf_ = p;
	return 0;
}

bool SidecarHipHost::resolve_dflash2_kernels(std::string *err)
{
	d2_kernels_probed_ = true;
	d2_kernels_err_.clear();
	if (!rt_.ready() || !rt_.module()) {
		d2_kernels_ready_ = false;
		d2_kernels_err_ = "SidecarHipHost: HIP module is not loaded";
		set_err(err, -ENOTSUP, d2_kernels_err_);
		return false;
	}
	if (resolve_tap_capture_kernel(false, &d2_kernels_err_) != 0 ||
	    resolve_head_norm_rope_kernel(&d2_kernels_err_) != 0) {
		d2_kernels_ready_ = false;
		set_err(err, -ENOTSUP, d2_kernels_err_);
		return false;
	}
	struct Spec {
		const char *name;
		hipFunction_t *slot;
	};
	const Spec specs[] = {
		{"dflash2_ring_store", &fn_d2_ring_store_},
		{"dflash2_causal_conv", &fn_d2_causal_conv_},
		{"dflash2_sw_gqa_attn", &fn_d2_attn_},
		{"dflash2_selector_topk", &fn_d2_topk_},
		{"dflash2_selector_greedy", &fn_d2_greedy_},
	};
	d2_kernels_ready_ = true;
	for (const Spec &s : specs) {
		if (rt_.get_function(s.name, s.slot) != 0 || !*s.slot) {
			for (const Spec &cleared : specs)
				*cleared.slot = nullptr;
			d2_kernels_ready_ = false;
			d2_kernels_err_ = std::string("SidecarHipHost: code object lacks '") +
			                  s.name + "' (rebuild r9700_ops.hsaco)";
			set_err(err, -ENOTSUP, d2_kernels_err_);
			return false;
		}
	}
	return true;
}

int SidecarHipHost::validate_tap_layers_for_loaded(const std::vector<uint32_t> &layer_ids) const
{
	if (d2_.loaded && e3_.loaded)
		return -EBUSY;
	if (d2_.loaded && layer_ids != d2_.cfg.target_layer_ids)
		return -EINVAL;
	if (e3_.loaded && layer_ids != e3_.cfg.target_layer_ids)
		return -EINVAL;
	return 0;
}

void SidecarHipHost::unload()
{
	release_dflash2(d2_);
	release_eagle3(e3_);
	if (dummy_buf_ && rt_.ready())
		free_dev(dummy_buf_);
	d2_restart(0u);
	clear_tap_stage_rows();
}

int SidecarHipHost::load(SidecarDrafterKind kind, const std::string &dir, std::string *err)
{
	clear_tap_stage_rows();
	return (kind == SidecarDrafterKind::DFlash2) ? load_dflash2_drafter(dir, err)
	                                             : load_eagle3_drafter(dir, err);
}

bool SidecarHipHost::has_loaded(SidecarDrafterKind kind) const
{
	return (kind == SidecarDrafterKind::DFlash2) ? d2_.loaded : e3_.loaded;
}

uint32_t SidecarHipHost::max_draft_tokens() const
{
	return (d2_.loaded && d2_.B > 1u) ? (d2_.B - 1u) : 0u;
}

uint32_t SidecarHipHost::block_size() const
{
	return d2_.loaded ? d2_.B : 0u;
}

int SidecarHipHost::propose(int32_t anchor_token, uint32_t pos, uint32_t max_drafts,
                            SidecarDraftResult &out, bool want_logits, std::string *err)
{
	out.tokens.clear();
	out.logits.clear();
	const TargetView tv = snapshot_target();
	if (d2_.loaded) {
		return run_dflash2_draft_block(tv, anchor_token, pos, max_drafts, out.tokens,
		                               want_logits ? &out.logits : nullptr, err);
	}
	if (e3_.loaded) {
		return run_eagle3_draft_chain(tv, anchor_token, pos, max_drafts, out.tokens,
		                              want_logits ? &out.logits : nullptr, err);
	}
	return set_err(err, -ENOTSUP, "no sidecar drafter is loaded");
}

int SidecarHipHost::commit_taps(const int32_t *accepted_tokens, uint32_t n_accepted)
{
	const TargetView tv = snapshot_target();
	if (n_accepted > tv.bridge.tap_stage_rows)
		return -EINVAL;
	clear_tap_stage_rows();
	if (n_accepted == 0u)
		return 0;
	if (d2_.loaded)
		return commit_dflash2_taps(tv, n_accepted);
	if (e3_.loaded)
		return commit_eagle3_taps(tv, accepted_tokens, n_accepted);
	return -ENOTSUP;
}

int SidecarHipHost::rollback_kv(size_t new_kv_len, std::string *err)
{
	clear_tap_stage_rows();
	if (d2_.loaded)
		return rollback_dflash2_kv(new_kv_len, err);
	if (e3_.loaded)
		return rollback_eagle3_kv(new_kv_len, err);
	return 0;
}

int SidecarHipHost::reset_state()
{
	clear_tap_stage_rows();
	if (d2_.loaded)
		return reset_dflash2_state();
	if (e3_.loaded)
		return reset_eagle3_state();
	return 0;
}

/* -------------------------------------------------------------------------- */
/* DFlash2 block-diffusion drafter                                            */
/* -------------------------------------------------------------------------- */

void SidecarHipHost::d2_restart(uint64_t at)
{
	d2_ring_lo_ = at;
	d2_next_pos_ = at;
}

void SidecarHipHost::release_dflash2(HipDflash2 &m)
{
	if (!m.allocs.empty() && rt_.ready()) {
		if (sync() != 0)
			(void)rt_.sync_stream();
	}
	for (void *&p : m.allocs)
		free_dev(p);
	m = HipDflash2{};
}

int SidecarHipHost::build_dflash2(const TargetView &tv, const DFlash2ModelStore &store,
                                  HipDflash2 &m, std::string *err) const
{
	if (!tv.bridge.target_cfg)
		return set_err(err, -EINVAL, "DFlash2: target config is unavailable");
	const ModelConfig &tcfg = *tv.bridge.target_cfg;
	const DFlash2Config &c = store.config();
	const DFlash2Weights &w = store.weights();

	const uint32_t V = tcfg.vocab_size;
	const uint32_t H = c.hidden_size;
	const uint32_t n_taps = static_cast<uint32_t>(c.target_layer_ids.size());
	if (V == 0u || H == 0u || c.intermediate_size == 0u || c.num_hidden_layers == 0u ||
	    c.num_attn_heads == 0u || c.num_kv_heads == 0u ||
	    (c.num_attn_heads % c.num_kv_heads) != 0u || c.head_dim == 0u ||
	    (c.head_dim & 1u) != 0u || c.head_dim > kDflash2MaxHeadDim || c.sliding_window == 0u ||
	    c.block_size < 2u || c.block_size > kDflash2MaxBlock || n_taps == 0u ||
	    c.mask_token_id < 0 || static_cast<uint32_t>(c.mask_token_id) >= V ||
	    !std::isfinite(c.rms_eps) || c.rms_eps <= 0.0f || !std::isfinite(c.rope_theta) ||
	    c.rope_theta <= 0.0f) {
		return set_err(err, -EINVAL,
		               "DFlash2 config is invalid or outside the HIP drafter limits");
	}
	if (static_cast<uint64_t>(c.sliding_window) + c.block_size > kDflash2MaxKeys) {
		return set_err(
			err, -ENOTSUP,
			"DFlash2 sliding_window + block_size exceeds the HIP attention limit (" +
				std::to_string(kDflash2MaxKeys) + ")");
	}
	if (w.target_hidden_size != tcfg.d_model) {
		return set_err(err, -EINVAL,
		               "DFlash2 target_hidden_size " +
		                       std::to_string(w.target_hidden_size) +
		                       " != target d_model " + std::to_string(tcfg.d_model));
	}
	for (uint32_t id : c.target_layer_ids) {
		if (id < tv.bridge.layer_start || id >= tv.bridge.layer_end) {
			return set_err(err, -EINVAL,
			               "DFlash2 target layer " + std::to_string(id) +
			                       " is not an owned trunk layer [" +
			                       std::to_string(tv.bridge.layer_start) + ", " +
			                       std::to_string(tv.bridge.layer_end) + ")");
		}
	}
	if (bridge_.validate_tap_layers) {
		std::string why;
		if (bridge_.validate_tap_layers(bridge_.ctx, c.target_layer_ids, &why) != 0)
			return set_err(err, -ENOTSUP, "DFlash2 target_layer_ids: " + why);
	}
	if (c.vocab_size != 0u && c.vocab_size != V) {
		return set_err(err, -EINVAL,
		               "DFlash2 vocab_size " + std::to_string(c.vocab_size) +
		                       " != target vocab_size " + std::to_string(V));
	}
	const uint64_t q_dim64 = static_cast<uint64_t>(c.num_attn_heads) * c.head_dim;
	const uint64_t kv_dim64 = static_cast<uint64_t>(c.num_kv_heads) * c.head_dim;
	const uint64_t fc_in64 = static_cast<uint64_t>(n_taps) * w.target_hidden_size;
	const uint64_t lim = std::numeric_limits<uint32_t>::max();
	if (q_dim64 > lim || kv_dim64 > lim || fc_in64 > lim ||
	    static_cast<uint64_t>(V) * H > lim * 8ull) {
		return set_err(err, -EINVAL, "DFlash2 dimensions overflow 32-bit kernel indexing");
	}
	if (w.layers.size() != c.num_hidden_layers)
		return set_err(err, -EINVAL, "DFlash2 layer count does not match its weights");

	bool any_conv = false;
	for (const DFlash2LayerWeights &lw : w.layers) {
		if (lw.attn_conv_kernel_proj_w.empty() != lw.attn_conv_base_kernel.empty() ||
		    lw.mlp_conv_kernel_proj_w.empty() != lw.mlp_conv_base_kernel.empty()) {
			return set_err(err, -EINVAL,
			               "DFlash2 conv base_kernel and kernel_projection must come "
			               "as a pair");
		}
		any_conv = any_conv || !lw.attn_conv_kernel_proj_w.empty() ||
		           !lw.mlp_conv_kernel_proj_w.empty();
	}
	uint32_t conv_rows = 0u;
	if (any_conv) {
		const uint64_t rows64 = 2ull * c.conv_kernel_size * c.conv_groups();
		if (c.conv_kernel_size == 0u || c.conv_kernel_size > c.block_size ||
		    c.conv_group_size == 0u || rows64 > lim) {
			return set_err(
				err, -EINVAL,
				"DFlash2 conv_kernel_size / conv_group_size is invalid or outside "
				"the HIP drafter limits");
		}
		conv_rows = static_cast<uint32_t>(rows64);
	}

	uint32_t sel_vocab = 0u;
	if (w.has_selector) {
		const size_t cb = w.selector.predecessor_codebook.size();
		if (c.selector_rank == 0u || c.selector_top_k == 0u ||
		    c.selector_top_k > kDflash2MaxTopK || cb == 0u ||
		    cb != w.selector.successor_codebook.size() || (cb % c.selector_rank) != 0u ||
		    w.selector.hidden_projection_w.size() !=
		            static_cast<size_t>(c.selector_rank) * H) {
			return set_err(
				err, -EINVAL,
				"DFlash2 selector is invalid or outside the HIP drafter limits");
		}
		sel_vocab = static_cast<uint32_t>(cb / c.selector_rank);
		if (sel_vocab < V)
			return set_err(err, -EINVAL,
			               "DFlash2 selector codebook is smaller than the vocabulary");
	}

	const HipWeight *target_embed =
		static_cast<const HipWeight *>(tv.bridge.embed_tokens_weight);
	const HipWeight *target_head = static_cast<const HipWeight *>(tv.bridge.lm_head_weight);
	const bool same_width = (H == tcfg.d_model);
	const bool own_embed = !w.embed_tokens_w.empty();
	const bool own_head = !w.lm_head_w.empty();
	if (!own_embed &&
	    !(same_width && target_embed && target_embed->valid() && target_embed->K == H)) {
		return set_err(err, -EINVAL,
		               "DFlash2 checkpoint has no embed_tokens and no target embedding of "
		               "its width");
	}
	if (!own_head && !(same_width && target_head && target_head->valid() &&
	                   target_head->K == H && target_head->R == V)) {
		return set_err(
			err, -EINVAL,
			"DFlash2 checkpoint has no lm_head and no target lm_head of its width");
	}
	if ((own_embed && w.embed_tokens_w.size() != static_cast<size_t>(V) * H) ||
	    (own_head && w.lm_head_w.size() != static_cast<size_t>(V) * H)) {
		return set_err(err, -EINVAL, "DFlash2 embed_tokens / lm_head size mismatch");
	}

	m.cfg = c;
	m.cfg.target_hidden_size = w.target_hidden_size;
	m.cfg.vocab_size = V;
	m.H = H;
	m.I = c.intermediate_size;
	m.n_head = c.num_attn_heads;
	m.n_kv = c.num_kv_heads;
	m.head_dim = c.head_dim;
	m.q_dim = static_cast<uint32_t>(q_dim64);
	m.kv_dim = static_cast<uint32_t>(kv_dim64);
	m.B = c.block_size;
	m.V = V;
	m.kv_cap = c.sliding_window + std::max(c.block_size, 32u);
	m.n_taps = n_taps;
	m.R = w.has_selector ? c.selector_rank : 0u;
	m.topk = w.has_selector ? c.selector_top_k : 1u;
	m.ks = any_conv ? c.conv_kernel_size : 0u;
	m.group_size = c.conv_group_size;
	m.has_selector = w.has_selector;
	m.own_embed = own_embed;
	m.own_head = own_head;

	int rc = drafter_upload_f16_matrix(m.allocs, w.fc_w, static_cast<uint32_t>(fc_in64), H,
	                                   m.fc);
	if (rc == 0)
		rc = drafter_upload_f32(m.allocs, w.fc_b, H, m.fc_b);
	if (rc == 0)
		rc = drafter_upload_f32(m.allocs, w.hidden_norm_w, H, m.hidden_norm_w);
	if (rc == 0)
		rc = drafter_upload_f32(m.allocs, w.norm_w, H, m.norm_w);
	if (rc != 0)
		return set_err(err, rc, "DFlash2: uploading fc / norm weights failed");

	const size_t ring_bytes = static_cast<size_t>(m.kv_cap) * m.kv_dim * sizeof(float);
	m.layers.resize(c.num_hidden_layers);
	for (uint32_t l = 0u; l < c.num_hidden_layers && rc == 0; l++) {
		const DFlash2LayerWeights &lw = w.layers[l];
		HipDflash2Layer &dl = m.layers[l];
		rc = drafter_upload_f32(m.allocs, lw.input_layernorm_w, H, dl.input_ln_w);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.post_attention_layernorm_w, H,
			                        dl.post_ln_w);
		if (rc == 0)
			rc = drafter_upload_f16_matrix(m.allocs, lw.q_proj_w, H, m.q_dim,
			                               dl.q_proj);
		if (rc == 0)
			rc = drafter_upload_f16_matrix(m.allocs, lw.k_proj_w, H, m.kv_dim,
			                               dl.k_proj);
		if (rc == 0)
			rc = drafter_upload_f16_matrix(m.allocs, lw.v_proj_w, H, m.kv_dim,
			                               dl.v_proj);
		if (rc == 0)
			rc = drafter_upload_f16_matrix(m.allocs, lw.o_proj_w, m.q_dim, H,
			                               dl.o_proj);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.q_bias, m.q_dim, dl.q_bias);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.k_bias, m.kv_dim, dl.k_bias);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.v_bias, m.kv_dim, dl.v_bias);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.o_bias, H, dl.o_bias);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.q_norm_w, m.head_dim, dl.q_norm_w);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.k_norm_w, m.head_dim, dl.k_norm_w);
		if (rc == 0 && !lw.attn_conv_kernel_proj_w.empty()) {
			rc = drafter_upload_f16_matrix(m.allocs, lw.attn_conv_kernel_proj_w, H,
			                               conv_rows, dl.attn_conv_proj);
			if (rc == 0) {
				rc = drafter_upload_f32(m.allocs, lw.attn_conv_base_kernel,
				                        static_cast<size_t>(2u) *
				                                c.conv_kernel_size * H,
				                        dl.attn_conv_base);
			}
		}
		if (rc == 0 && !lw.mlp_conv_kernel_proj_w.empty()) {
			rc = drafter_upload_f16_matrix(m.allocs, lw.mlp_conv_kernel_proj_w, H,
			                               conv_rows, dl.mlp_conv_proj);
			if (rc == 0) {
				rc = drafter_upload_f32(m.allocs, lw.mlp_conv_base_kernel,
				                        static_cast<size_t>(2u) *
				                                c.conv_kernel_size * H,
				                        dl.mlp_conv_base);
			}
		}
		if (rc == 0)
			rc = drafter_upload_f16_matrix(m.allocs, lw.gate_proj_w, H, m.I,
			                               dl.gate_proj);
		if (rc == 0)
			rc = drafter_upload_f16_matrix(m.allocs, lw.up_proj_w, H, m.I, dl.up_proj);
		if (rc == 0)
			rc = drafter_upload_f16_matrix(m.allocs, lw.down_proj_w, m.I, H,
			                               dl.down_proj);
		if (rc == 0) {
			dl.ring_k = drafter_alloc(m.allocs, ring_bytes);
			dl.ring_v = drafter_alloc(m.allocs, ring_bytes);
			if (!dl.ring_k || !dl.ring_v)
				rc = -ENOMEM;
		}
	}
	if (rc != 0) {
		return set_err(err, rc,
		               "DFlash2: uploading the layer weights failed (device memory?)");
	}

	if (w.has_selector) {
		rc = drafter_upload_f16_matrix(m.allocs, w.selector.hidden_projection_w, H, m.R,
		                               m.sel_proj);
		if (rc == 0) {
			rc = drafter_upload_f16_buf(m.allocs,
			                            w.selector.predecessor_codebook.data(),
			                            sel_vocab, m.R, m.pred_cb);
		}
		if (rc == 0) {
			rc = drafter_upload_f16_buf(m.allocs, w.selector.successor_codebook.data(),
			                            sel_vocab, m.R, m.succ_cb);
		}
		if (rc != 0)
			return set_err(err, rc, "DFlash2: uploading the selector failed");
	}
	if (own_embed) {
		rc = drafter_upload_f16_matrix(m.allocs, w.embed_tokens_w, H, V, m.embed);
		if (rc != 0)
			return set_err(err, rc, "DFlash2: uploading embed_tokens failed");
	}
	if (own_head) {
		rc = drafter_build_head(tv, m.allocs, w.lm_head_w, V, H, m.head, m.head_codes2,
		                        m.head_scales2, m.head_2b);
		if (rc != 0)
			return set_err(err, rc, "DFlash2: uploading lm_head failed");
	}

	const size_t B = m.B;
	const size_t nd = static_cast<size_t>(m.B) - 1u;
	struct Scratch {
		void **slot;
		size_t bytes;
	};
	const size_t fsz = sizeof(float);
	const Scratch scratch[] = {
		{&m.x, B * H * fsz},
		{&m.xn, B * H * fsz},
		{&m.xc, B * H * fsz},
		{&m.proj, B * H * fsz},
		{&m.conv, B * H * fsz},
		{&m.out_h, B * H * fsz},
		{&m.q, B * m.q_dim * fsz},
		{&m.attn, B * m.q_dim * fsz},
		{&m.k, B * m.kv_dim * fsz},
		{&m.v, B * m.kv_dim * fsz},
		{&m.craw, B * std::max<size_t>(conv_rows, 1u) * fsz},
		{&m.gate, B * m.I * fsz},
		{&m.up, B * m.I * fsz},
		{&m.logits, nd * V * fsz},
		{&m.proj_h, nd * std::max<size_t>(m.R, 1u) * fsz},
		{&m.topk_ids, nd * m.topk * sizeof(int32_t)},
		{&m.topk_unary, nd * m.topk * fsz},
		{&m.out_tok, B * sizeof(int32_t)},
		{&m.tok_ids, B * sizeof(int32_t)},
		{&m.ctx_raw, static_cast<size_t>(kDflash2IngestChunk) * H * fsz},
		{&m.ctx_proj, static_cast<size_t>(kDflash2IngestChunk) * H * fsz},
		{&m.ctx_k, static_cast<size_t>(kDflash2IngestChunk) * m.kv_dim * fsz},
		{&m.ctx_v, static_cast<size_t>(kDflash2IngestChunk) * m.kv_dim * fsz},
	};
	for (const Scratch &s : scratch) {
		*s.slot = drafter_alloc(m.allocs, s.bytes);
		if (!*s.slot)
			return set_err(err, -ENOMEM,
			               "DFlash2: out of device memory for the drafter scratch");
	}
	m.loaded = true;
	return 0;
}

int SidecarHipHost::load_dflash2_drafter(const std::string &dir, std::string *err)
{
	if (!rt_.ready())
		return set_err(err, -ENODEV, "SidecarHipHost: runtime is not initialized");
	if (int brc = rt_.bind_current_thread(err); brc != 0)
		return brc;

	if (e3_.loaded)
		return set_err(err, -EBUSY,
		               "cannot load DFlash2 while an EAGLE-3 drafter is loaded");

	TargetView tv = snapshot_target();
	if (int krc = resolve_core_kernels(tv.kernels, err); krc != 0)
		return krc;
	if (!d2_kernels_ready_) {
		if (d2_kernels_probed_) {
			return set_err(err, -ENOTSUP,
			               d2_kernels_err_.empty()
			                       ? "the loaded HSACO has no DFlash2 kernels "
			                         "(rebuild r9700_ops.hsaco)"
			                       : d2_kernels_err_);
		}
		if (!resolve_dflash2_kernels(err))
			return -ENOTSUP;
		tv = snapshot_target();
	}
	if (!tv.bridge.has_trunk_layers || !tv.bridge.target_cfg) {
		return set_err(err, -EINVAL,
		               "DFlash2 needs a backend that owns the target trunk layers");
	}
	if (int drc = ensure_dummy_buf(tv.dummy_buf, err); drc != 0)
		return drc;
	tv = snapshot_target();

	DFlash2ModelStore store;
	std::string sub_err;
	int rc = store.open(dir, &sub_err);
	if (rc != 0)
		return set_err(err, rc, "DFlash2 checkpoint '" + dir + "': " + sub_err);

	HipDflash2 fresh;
	rc = build_dflash2(tv, store, fresh, &sub_err);
	if (rc != 0) {
		release_dflash2(fresh);
		return set_err(err, rc, sub_err);
	}
	release_dflash2(d2_);
	d2_ = std::move(fresh);
	if (bridge_.on_drafter_loaded)
		bridge_.on_drafter_loaded(bridge_.ctx, d2_.cfg.target_layer_ids);
	clear_tap_stage_rows();
	d2_restart(0u);
	return 0;
}

int SidecarHipHost::d2_head_norm_rope(void *x, void *norm_w, uint32_t n_rows, uint32_t n_heads,
                                      uint32_t pos0) const
{
	return drafter_head_norm_rope(x, norm_w, n_rows, n_heads, d2_.head_dim, d2_.cfg.rms_eps,
	                              pos0, d2_.cfg.rope_theta);
}

int SidecarHipHost::d2_ingest(const TargetView &tv, uint32_t row0, uint32_t count,
                              uint64_t abs_first) const
{
	if (!tv.bridge.target_cfg || !tv.bridge.tap_stage_view)
		return -EINVAL;
	const HipDflash2 &m = d2_;
	const size_t row_floats = static_cast<size_t>(m.n_taps) * tv.bridge.target_cfg->d_model;
	void *const stage_base = const_cast<void *>(tv.bridge.tap_stage_view);
	for (uint32_t off = 0u; off < count; off += kDflash2IngestChunk) {
		const uint32_t cnt = std::min(kDflash2IngestChunk, count - off);
		const uint32_t first = static_cast<uint32_t>(abs_first + off);
		void *taps = ptr_add_bytes(stage_base, (static_cast<size_t>(row0) + off) *
		                                               row_floats * sizeof(float));
		/* Raw target residuals can exceed the FP16 range: fc uses FP32 scalar kernels. */
		int rc = launch_matmul_fp32(tv, taps, cnt, m.fc, m.fc_b, m.ctx_raw);
		if (rc == 0) {
			rc = launch_rmsnorm(tv, m.ctx_raw, 0u, m.hidden_norm_w, m.ctx_proj, cnt,
			                    m.H, m.cfg.rms_eps);
		}
		for (size_t l = 0u; rc == 0 && l < m.layers.size(); l++) {
			const HipDflash2Layer &dl = m.layers[l];
			rc = launch_matmul(tv, m.ctx_proj, cnt, dl.k_proj, dl.k_bias, m.ctx_k);
			if (rc == 0)
				rc = launch_matmul(tv, m.ctx_proj, cnt, dl.v_proj, dl.v_bias,
				                   m.ctx_v);
			if (rc == 0)
				rc = d2_head_norm_rope(m.ctx_k, dl.k_norm_w, cnt, m.n_kv, first);
			if (rc == 0) {
				const uint32_t total = cnt * m.kv_dim;
				rc = launch(fn_d2_ring_store_, (total + 255u) / 256u, 1u, 256u, 0u,
				            m.ctx_k, m.ctx_v, dl.ring_k, dl.ring_v, cnt, m.kv_dim,
				            first, m.kv_cap);
			}
		}
		if (rc != 0)
			return rc;
	}
	return 0;
}

int SidecarHipHost::commit_dflash2_taps(const TargetView &tv, uint32_t n_accepted_tokens)
{
	if (!d2_.loaded)
		return -ENOTSUP;

	const uint32_t n = n_accepted_tokens;
	const uint64_t first_pos = tv.bridge.tap_stage_pos;
	if (first_pos != d2_next_pos_)
		d2_restart(first_pos);
	const uint32_t skip = (n > d2_.kv_cap) ? (n - d2_.kv_cap) : 0u;
	const int rc = d2_ingest(tv, skip, n - skip, first_pos + skip);
	if (rc != 0) {
		(void)sync();
		d2_restart(first_pos);
		return rc;
	}
	d2_next_pos_ = first_pos + n;
	d2_ring_lo_ = std::max<uint64_t>(
		d2_ring_lo_, (d2_next_pos_ > d2_.kv_cap) ? (d2_next_pos_ - d2_.kv_cap) : 0u);
	clear_tap_stage_rows();
	return 0;
}

int SidecarHipHost::d2_conv_side(void *rows, void *base, uint32_t side, void *out) const
{
	const HipDflash2 &m = d2_;
	return launch(fn_d2_causal_conv_, (m.H + 255u) / 256u, m.B, 256u, 0u, rows, m.craw, base,
	              out, m.H, m.group_size, m.ks, side);
}

int SidecarHipHost::d2_enqueue_draft(const TargetView &tv, int32_t anchor_token, uint32_t pos,
                                     std::vector<float> *logits_out)
{
	HipDflash2 &m = d2_;
	const uint32_t B = m.B;
	const uint32_t H = m.H;
	const uint32_t nd = B - 1u;
	const uint32_t V = m.V;
	const uint32_t sw = m.cfg.sliding_window;
	const float eps = m.cfg.rms_eps;
	const uint64_t win_lo = std::max<uint64_t>(d2_ring_lo_, (pos > sw) ? (pos - sw) : 0u);
	const uint32_t win_start = static_cast<uint32_t>(win_lo);
	const uint32_t win_len = pos - win_start;

	const HipWeight *emb_w =
		m.own_embed ? &m.embed
			    : static_cast<const HipWeight *>(tv.bridge.embed_tokens_weight);
	const HipWeight *head_w =
		m.own_head ? &m.head : static_cast<const HipWeight *>(tv.bridge.lm_head_weight);
	if (!emb_w || !emb_w->valid())
		return -EINVAL;
	if (!m.head_2b && (!head_w || !head_w->valid()))
		return -EINVAL;

	m.host_tok_ids.assign(B, m.cfg.mask_token_id);
	m.host_tok_ids[0] = anchor_token;
	int rc = memcpy_async(m.tok_ids, m.host_tok_ids.data(),
	                      static_cast<size_t>(B) * sizeof(int32_t), kHipMemcpyHostToDevice);
	if (rc != 0)
		return rc;
	rc = qreg_.launch_embed(make_quant_launch_ctx(tv, tv.matmul_path), *emb_w, m.tok_ids, m.x,
	                        B, H, -1);
	const uint32_t is_causal = m.cfg.is_causal ? 1u : 0u;
	for (size_t l = 0u; rc == 0 && l < m.layers.size(); l++) {
		const HipDflash2Layer &dl = m.layers[l];
		rc = launch_rmsnorm(tv, m.x, 0u, dl.input_ln_w, m.xn, B, H, eps);
		void *attn_in = m.xn;
		if (rc == 0 && dl.attn_conv_proj.valid()) {
			rc = launch_matmul(tv, m.xn, B, dl.attn_conv_proj, nullptr, m.craw);
			if (rc == 0)
				rc = d2_conv_side(m.xn, dl.attn_conv_base, 0u, m.xc);
			attn_in = m.xc;
		}
		if (rc == 0)
			rc = launch_matmul(tv, attn_in, B, dl.q_proj, dl.q_bias, m.q);
		if (rc == 0)
			rc = launch_matmul(tv, attn_in, B, dl.k_proj, dl.k_bias, m.k);
		if (rc == 0)
			rc = launch_matmul(tv, attn_in, B, dl.v_proj, dl.v_bias, m.v);
		if (rc == 0)
			rc = d2_head_norm_rope(m.q, dl.q_norm_w, B, m.n_head, pos);
		if (rc == 0)
			rc = d2_head_norm_rope(m.k, dl.k_norm_w, B, m.n_kv, pos);
		if (rc == 0) {
			const uint32_t attn_lds_bytes =
				(win_len + B) * static_cast<uint32_t>(sizeof(float));
			rc = launch(fn_d2_attn_, m.n_head, B, 256u, attn_lds_bytes, m.q, m.k, m.v,
			            dl.ring_k, dl.ring_v, m.attn, B, m.n_head, m.n_kv, m.head_dim,
			            win_start, win_len, m.kv_cap, sw, is_causal);
		}
		if (rc == 0)
			rc = launch_matmul(tv, m.attn, B, dl.o_proj, dl.o_bias, m.proj);
		void *delta = m.proj;
		if (rc == 0 && dl.attn_conv_proj.valid()) {
			rc = d2_conv_side(m.proj, dl.attn_conv_base, 1u, m.conv);
			delta = m.conv;
		}
		if (rc == 0)
			rc = launch_add_residual(tv, m.x, delta, B * H);
		if (rc == 0)
			rc = launch_rmsnorm(tv, m.x, 0u, dl.post_ln_w, m.xn, B, H, eps);

		void *mlp_in = m.xn;
		if (rc == 0 && dl.mlp_conv_proj.valid()) {
			rc = launch_matmul(tv, m.xn, B, dl.mlp_conv_proj, nullptr, m.craw);
			if (rc == 0)
				rc = d2_conv_side(m.xn, dl.mlp_conv_base, 0u, m.xc);
			mlp_in = m.xc;
		}
		if (rc == 0)
			rc = launch_matmul(tv, mlp_in, B, dl.gate_proj, nullptr, m.gate);
		if (rc == 0)
			rc = launch_matmul(tv, mlp_in, B, dl.up_proj, nullptr, m.up);
		if (rc == 0) {
			rc = launch(tv.kernels.swiglu, (B * m.I + 255u) / 256u, 1u, 256u, 0u,
			            m.gate, m.up, m.gate, B * m.I);
		}
		if (rc == 0)
			rc = launch_matmul(tv, m.gate, B, dl.down_proj, nullptr, m.proj);
		delta = m.proj;
		if (rc == 0 && dl.mlp_conv_proj.valid()) {
			rc = d2_conv_side(m.proj, dl.mlp_conv_base, 1u, m.conv);
			delta = m.conv;
		}
		if (rc == 0)
			rc = launch_add_residual(tv, m.x, delta, B * H);
	}
	if (rc == 0)
		rc = launch_rmsnorm(tv, m.x, 0u, m.norm_w, m.out_h, B, H, eps);

	void *draft_rows = ptr_add_bytes(m.out_h, static_cast<size_t>(H) * sizeof(float));
	if (rc == 0 && m.head_2b) {
		rc = launch(tv.kernels.head_screen_draft_2b,
		            (V + kHeadScreenBlockRows - 1u) / kHeadScreenBlockRows, nd, 128u, 0u,
		            draft_rows, m.head_codes2, m.head_scales2, m.logits, V, H);
	} else if (rc == 0) {
		rc = launch_head_matmul(tv, m.own_head, draft_rows, nd, *head_w, m.logits);
	}
	if (rc == 0 && m.has_selector)
		rc = launch_matmul(tv, draft_rows, nd, m.sel_proj, nullptr, m.proj_h);
	if (rc == 0) {
		rc = launch(fn_d2_topk_, nd, 1u, 256u, 0u, m.logits, m.topk_ids, m.topk_unary,
		            m.out_tok, V, m.topk);
	}
	if (rc == 0 && m.has_selector) {
		rc = launch(fn_d2_greedy_, 1u, 1u, 256u, 0u, m.topk_ids, m.topk_unary, m.proj_h,
		            m.pred_cb, m.succ_cb, m.out_tok, anchor_token, nd, m.topk, m.R);
	}

	if (rc == 0) {
		m.host_out_tok.assign(nd, 0);
		rc = memcpy_async(m.host_out_tok.data(), m.out_tok,
		                  static_cast<size_t>(nd) * sizeof(int32_t),
		                  kHipMemcpyDeviceToHost);
	}
	if (rc == 0 && logits_out) {
		logits_out->assign(static_cast<size_t>(nd) * V, 0.0f);
		rc = memcpy_async(logits_out->data(), m.logits, logits_out->size() * sizeof(float),
		                  kHipMemcpyDeviceToHost);
	}
	return rc;
}

int SidecarHipHost::d2_draft_pass(const TargetView &tv, int32_t anchor_token, uint32_t pos,
                                  std::vector<float> *logits_out)
{
	const int rc = d2_enqueue_draft(tv, anchor_token, pos, logits_out);
	const int src = sync();
	return (rc != 0) ? rc : src;
}

int SidecarHipHost::run_dflash2_draft_block(const TargetView &tv, int32_t anchor_token,
                                            uint32_t pos, uint32_t max_drafts,
                                            std::vector<int32_t> &out_tokens,
                                            std::vector<float> *out_logits, std::string *err)
{
	out_tokens.clear();
	if (out_logits)
		out_logits->clear();
	if (!d2_.loaded)
		return set_err(err, -ENOTSUP, "no DFlash2 drafter is loaded");
	if (anchor_token < 0 || static_cast<uint32_t>(anchor_token) >= d2_.V)
		return set_err(err, -EINVAL, "anchor_token out of range for DFlash2 vocab_size");
	if (static_cast<uint64_t>(pos) + d2_.B > std::numeric_limits<uint32_t>::max())
		return set_err(err, -EINVAL, "DFlash2 draft position exceeds 32-bit range");
	if (max_drafts == 0u)
		return 0;
	if (!rt_.ready())
		return set_err(err, -ENODEV, "SidecarHipHost: runtime is not initialized");
	if (int brc = rt_.bind_current_thread(err); brc != 0)
		return brc;
	if (pos != d2_next_pos_)
		d2_restart(pos);

	const uint32_t n_draft = d2_.B - 1u;
	const uint32_t n_out = std::min(max_drafts, n_draft);
	const int rc = d2_draft_pass(tv, anchor_token, pos, out_logits);
	if (rc != 0)
		return set_err(err, rc, "DFlash2 draft pass failed on the device");
	for (uint32_t i = 0u; i < n_out; i++) {
		if (d2_.host_out_tok[i] < 0 ||
		    static_cast<uint32_t>(d2_.host_out_tok[i]) >= d2_.V) {
			if (out_logits)
				out_logits->clear();
			return set_err(err, -ERANGE, "DFlash2 drafter produced non-finite logits");
		}
	}
	out_tokens.assign(d2_.host_out_tok.begin(), d2_.host_out_tok.begin() + n_out);
	if (out_logits)
		out_logits->resize(static_cast<size_t>(n_out) * d2_.V);
	return 0;
}

int SidecarHipHost::rollback_dflash2_kv(size_t new_kv_len, std::string *err)
{
	if (!d2_.loaded)
		return 0;
	if (new_kv_len > d2_next_pos_)
		return set_err(err, -ERANGE, "cannot roll DFlash2 KV cache forward past kv_len");
	if (new_kv_len <= d2_ring_lo_)
		d2_restart(new_kv_len);
	else
		d2_next_pos_ = new_kv_len;
	return 0;
}

int SidecarHipHost::reset_dflash2_state()
{
	d2_restart(0u);
	return 0;
}

/* -------------------------------------------------------------------------- */
/* EAGLE-3 multi-layer feature-fusion drafter                                 */
/* -------------------------------------------------------------------------- */

int SidecarHipHost::resolve_eagle3_kernels(bool tap_capture_ready, std::string *err)
{
	if (fn_e3_concat_norm_ && fn_e3_kv_append_ && fn_e3_causal_gqa_ && fn_e3_argmax_d2t_ &&
	    (tap_capture_ready || tap_capture_resolved_) && fn_d2_head_norm_rope_) {
		return 0;
	}
	if (!rt_.ready() || !rt_.module())
		return set_err(err, -ENOTSUP, "SidecarHipHost: HIP module is not loaded");
	if (int trc = resolve_tap_capture_kernel(tap_capture_ready, err); trc != 0)
		return trc;
	if (int rrc = resolve_head_norm_rope_kernel(err); rrc != 0)
		return rrc;
	hipFunction_t fn_cat = nullptr, fn_kv = nullptr, fn_gqa = nullptr, fn_arg = nullptr;
	const struct {
		const char *name;
		hipFunction_t *out;
	} kE3Specs[] = {
		{"eagle3_concat_norm", &fn_cat},
		{"eagle3_kv_append", &fn_kv},
		{"eagle3_causal_gqa", &fn_gqa},
		{"eagle3_argmax_d2t", &fn_arg},
	};
	for (const auto &s : kE3Specs) {
		if (rt_.get_function(s.name, s.out) != 0 || !*s.out) {
			return set_err(err, -ENOTSUP,
			               std::string("SidecarHipHost: code object lacks '") + s.name +
			                       "' (rebuild r9700_ops.hsaco)");
		}
	}
	fn_e3_concat_norm_ = fn_cat;
	fn_e3_kv_append_ = fn_kv;
	fn_e3_causal_gqa_ = fn_gqa;
	fn_e3_argmax_d2t_ = fn_arg;
	return 0;
}

void SidecarHipHost::release_eagle3(HipEagle3 &m)
{
	if (!m.allocs.empty() && rt_.ready()) {
		if (sync() != 0)
			(void)rt_.sync_stream();
	}
	for (void *&p : m.allocs)
		free_dev(p);
	m = HipEagle3{};
}

void SidecarHipHost::e3_replace_alloc(HipEagle3 &m, void *old_ptr, void *new_ptr) const
{
	for (void *&p : m.allocs) {
		if (p == old_ptr) {
			p = new_ptr;
			free_dev(old_ptr);
			return;
		}
	}
	m.allocs.push_back(new_ptr);
	free_dev(old_ptr);
}

int SidecarHipHost::ensure_eagle3_kv_cap(uint32_t need_len)
{
	if (need_len <= e3_.kv_cap)
		return 0;
	if (need_len > e3_.cfg.max_position_embeddings)
		return -ERANGE;
	uint32_t new_cap = std::max<uint32_t>(256u, e3_.kv_cap);
	while (new_cap < need_len) {
		if (new_cap > e3_.cfg.max_position_embeddings / 2u) {
			new_cap = e3_.cfg.max_position_embeddings;
			break;
		}
		new_cap *= 2u;
	}
	new_cap = std::min(new_cap, e3_.cfg.max_position_embeddings);

	const size_t new_bytes = static_cast<size_t>(new_cap) * e3_.kv_dim * sizeof(float);
	const size_t L = e3_.layers.size();
	std::vector<void *> new_k(L, nullptr);
	std::vector<void *> new_v(L, nullptr);
	auto free_tmp = [&]() {
		for (void *&p : new_k)
			free_dev(p);
		for (void *&p : new_v)
			free_dev(p);
	};
	for (size_t l = 0u; l < L; l++) {
		new_k[l] = alloc_dev(new_bytes);
		new_v[l] = alloc_dev(new_bytes);
		if (!new_k[l] || !new_v[l]) {
			free_tmp();
			return -ENOMEM;
		}
	}
	int rc = 0;
	if (e3_.kv_len > 0u) {
		const size_t copy_bytes =
			static_cast<size_t>(e3_.kv_len) * e3_.kv_dim * sizeof(float);
		for (size_t l = 0u; l < L && rc == 0; l++) {
			rc = memcpy_async(new_k[l], e3_.layers[l].k_cache, copy_bytes,
			                  kHipMemcpyDeviceToDevice);
			if (rc == 0) {
				rc = memcpy_async(new_v[l], e3_.layers[l].v_cache, copy_bytes,
				                  kHipMemcpyDeviceToDevice);
			}
		}
	}
	if (rc == 0)
		rc = sync();
	if (rc != 0) {
		(void)sync();
		free_tmp();
		return rc;
	}
	for (size_t l = 0u; l < L; l++) {
		e3_replace_alloc(e3_, e3_.layers[l].k_cache, new_k[l]);
		e3_replace_alloc(e3_, e3_.layers[l].v_cache, new_v[l]);
		e3_.layers[l].k_cache = new_k[l];
		e3_.layers[l].v_cache = new_v[l];
	}
	e3_.kv_cap = new_cap;
	return 0;
}

int SidecarHipHost::ensure_eagle3_draft_cap(uint32_t need_steps)
{
	if (need_steps <= e3_.draft_cap)
		return 0;
	uint32_t new_cap = std::max<uint32_t>(kEagle3DefaultDraftSteps, e3_.draft_cap);
	while (new_cap < need_steps) {
		if (new_cap > std::numeric_limits<uint32_t>::max() / 2u) {
			new_cap = need_steps;
			break;
		}
		new_cap *= 2u;
	}
	void *new_out_tok = alloc_dev(static_cast<size_t>(new_cap) * sizeof(int32_t));
	void *new_logits = alloc_dev(static_cast<size_t>(new_cap) * e3_.DV * sizeof(float));
	if (!new_out_tok || !new_logits) {
		free_dev(new_out_tok);
		free_dev(new_logits);
		return -ENOMEM;
	}
	const int rc = sync();
	if (rc != 0) {
		free_dev(new_out_tok);
		free_dev(new_logits);
		return rc;
	}
	e3_replace_alloc(e3_, e3_.out_tok, new_out_tok);
	e3_replace_alloc(e3_, e3_.logits_steps, new_logits);
	e3_.out_tok = new_out_tok;
	e3_.logits_steps = new_logits;
	e3_.draft_cap = new_cap;
	return 0;
}

int SidecarHipHost::build_eagle3(const TargetView &tv, const Eagle3ModelStore &store, HipEagle3 &m,
                                 std::string *err) const
{
	if (!tv.bridge.target_cfg)
		return set_err(err, -EINVAL, "EAGLE-3: target config is unavailable");
	const ModelConfig &tcfg = *tv.bridge.target_cfg;
	const Eagle3Config &c = store.config();
	const Eagle3Weights &w = store.weights();

	const uint32_t V = tcfg.vocab_size;
	const uint32_t H = c.hidden_size;
	const uint32_t DV = (c.draft_vocab_size > 0u) ? c.draft_vocab_size : V;
	const uint32_t n_taps = static_cast<uint32_t>(c.target_layer_ids.size());
	if (V == 0u || H == 0u || c.intermediate_size == 0u || c.num_hidden_layers == 0u ||
	    c.num_attn_heads == 0u || c.num_kv_heads == 0u ||
	    (c.num_attn_heads % c.num_kv_heads) != 0u || c.head_dim == 0u ||
	    (c.head_dim & 1u) != 0u || c.head_dim > kEagle3MaxHeadDim || n_taps == 0u ||
	    c.max_position_embeddings == 0u || !std::isfinite(c.rms_eps) || c.rms_eps <= 0.0f ||
	    !std::isfinite(c.rope_theta) || c.rope_theta <= 0.0f) {
		return set_err(err, -EINVAL,
		               "EAGLE-3 config is invalid or outside the HIP drafter limits");
	}
	if (!c.rope_neox)
		return set_err(err, -ENOTSUP, "EAGLE-3 HIP drafter requires NeoX RoPE");
	if (c.vocab_size != 0u && c.vocab_size != V) {
		return set_err(err, -EINVAL,
		               "EAGLE-3 vocab_size " + std::to_string(c.vocab_size) +
		                       " != target vocab_size " + std::to_string(V));
	}
	if (DV == 0u || DV > V)
		return set_err(err, -EINVAL, "EAGLE-3 draft_vocab_size out of range");
	if (w.target_hidden_size != tcfg.d_model) {
		return set_err(err, -EINVAL,
		               "EAGLE-3 target_hidden_size " +
		                       std::to_string(w.target_hidden_size) +
		                       " != target d_model " + std::to_string(tcfg.d_model));
	}
	if (c.target_layer_ids.size() != w.n_taps) {
		return set_err(err, -EINVAL,
		               "EAGLE-3 target_layer_ids count does not match fc.weight tap count");
	}
	for (uint32_t id : c.target_layer_ids) {
		if (id < tv.bridge.layer_start || id >= tv.bridge.layer_end) {
			return set_err(err, -EINVAL,
			               "EAGLE-3 target layer " + std::to_string(id) +
			                       " is not an owned trunk layer [" +
			                       std::to_string(tv.bridge.layer_start) + ", " +
			                       std::to_string(tv.bridge.layer_end) + ")");
		}
	}
	if (bridge_.validate_tap_layers) {
		std::string why;
		if (bridge_.validate_tap_layers(bridge_.ctx, c.target_layer_ids, &why) != 0)
			return set_err(err, -ENOTSUP, "EAGLE-3 target_layer_ids: " + why);
	}

	const uint64_t q_dim64 = static_cast<uint64_t>(c.num_attn_heads) * c.head_dim;
	const uint64_t kv_dim64 = static_cast<uint64_t>(c.num_kv_heads) * c.head_dim;
	const uint64_t fc_in64 = static_cast<uint64_t>(n_taps) * w.target_hidden_size;
	const uint64_t lim = std::numeric_limits<uint32_t>::max();
	if (q_dim64 > lim || kv_dim64 > lim || fc_in64 > lim ||
	    static_cast<uint64_t>(V) * H > lim * 8ull ||
	    static_cast<uint64_t>(DV) * H > lim * 8ull) {
		return set_err(err, -EINVAL, "EAGLE-3 dimensions overflow 32-bit kernel indexing");
	}
	if (w.layers.size() != c.num_hidden_layers || w.fc_w.empty() || w.norm_w.empty())
		return set_err(err, -EINVAL, "incomplete EAGLE-3 weights");

	if (DV < V && w.d2t_target_ids.size() != DV) {
		return set_err(err, -EINVAL,
		               "compressed EAGLE-3 draft_vocab_size requires d2t mapping table");
	}
	if (!w.d2t_target_ids.empty()) {
		if (w.d2t_target_ids.size() != DV) {
			return set_err(err, -EINVAL,
			               "EAGLE-3 d2t table length != draft_vocab_size");
		}
		for (int32_t tid : w.d2t_target_ids) {
			if (tid < 0 || static_cast<uint32_t>(tid) >= V) {
				return set_err(err, -EINVAL,
				               "EAGLE-3 d2t target token ID out of vocab bounds");
			}
		}
	}

	const HipWeight *target_embed =
		static_cast<const HipWeight *>(tv.bridge.embed_tokens_weight);
	const HipWeight *target_head = static_cast<const HipWeight *>(tv.bridge.lm_head_weight);
	const bool same_width = (H == tcfg.d_model);
	const bool own_embed = !w.embed_tokens_w.empty();
	const bool own_head = !w.lm_head_w.empty();
	if (!own_embed &&
	    !(same_width && target_embed && target_embed->valid() && target_embed->K == H)) {
		return set_err(err, -EINVAL,
		               "EAGLE-3 checkpoint has no embed_tokens and no target embedding of "
		               "its width");
	}
	if (!own_head) {
		if (DV != V) {
			return set_err(err, -EINVAL,
			               "EAGLE-3 compressed draft_vocab_size requires its own "
			               "lm_head.weight");
		}
		if (!(same_width && target_head && target_head->valid() && target_head->K == H &&
		      target_head->R == V)) {
			return set_err(err, -EINVAL,
			               "EAGLE-3 checkpoint has no lm_head and no target lm_head of "
			               "its width");
		}
	}
	if ((own_embed && w.embed_tokens_w.size() != static_cast<size_t>(V) * H) ||
	    (own_head && w.lm_head_w.size() != static_cast<size_t>(DV) * H)) {
		return set_err(err, -EINVAL, "EAGLE-3 embed_tokens / lm_head size mismatch");
	}

	for (uint32_t l = 0u; l < c.num_hidden_layers; l++) {
		const Eagle3LayerWeights &lw = w.layers[l];
		const bool valid_in = (l == 0u) ? (lw.attn_in_dim == 2u * H || lw.attn_in_dim == H)
		                                : (lw.attn_in_dim == H);
		if (!valid_in) {
			return set_err(err, -EINVAL,
			               "EAGLE-3 invalid self_attn input width on layer " +
			                       std::to_string(l));
		}
	}

	m.cfg = c;
	m.cfg.target_hidden_size = w.target_hidden_size;
	m.cfg.vocab_size = V;
	m.cfg.draft_vocab_size = DV;
	m.H = H;
	m.I = c.intermediate_size;
	m.n_head = c.num_attn_heads;
	m.n_kv = c.num_kv_heads;
	m.head_dim = c.head_dim;
	m.q_dim = static_cast<uint32_t>(q_dim64);
	m.kv_dim = static_cast<uint32_t>(kv_dim64);
	m.V = V;
	m.DV = DV;
	m.n_taps = n_taps;
	m.kv_cap = std::min<uint32_t>(c.max_position_embeddings,
	                              std::max<uint32_t>(tv.bridge.max_seq_len, 256u));
	m.kv_len = 0u;
	m.draft_cap = kEagle3DefaultDraftSteps;
	m.has_seed_hidden = false;
	m.own_embed = own_embed;
	m.own_head = own_head;
	m.host_d2t = w.d2t_target_ids;

	int rc = drafter_upload_f16_matrix(m.allocs, w.fc_w, static_cast<uint32_t>(fc_in64), H,
	                                   m.fc);
	if (rc == 0)
		rc = drafter_upload_f32(m.allocs, w.fc_b, H, m.fc_b);
	if (rc == 0)
		rc = drafter_upload_f32(m.allocs, w.norm_w, H, m.norm_w);
	if (rc == 0 && !w.d2t_target_ids.empty()) {
		rc = upload_raw_dev_rc(w.d2t_target_ids.data(),
		                       w.d2t_target_ids.size() * sizeof(int32_t), m.d2t_dev);
		if (rc == 0)
			m.allocs.push_back(m.d2t_dev);
	}
	if (rc != 0)
		return set_err(err, rc, "EAGLE-3: uploading fc / norm / d2t weights failed");

	const size_t kv_bytes = static_cast<size_t>(m.kv_cap) * m.kv_dim * sizeof(float);
	m.layers.resize(c.num_hidden_layers);
	for (uint32_t l = 0u; l < c.num_hidden_layers && rc == 0; l++) {
		const Eagle3LayerWeights &lw = w.layers[l];
		HipEagle3Layer &el = m.layers[l];
		el.attn_in_dim = lw.attn_in_dim;
		rc = drafter_upload_f32(m.allocs, lw.input_layernorm_w, H, el.input_ln_w);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.hidden_norm_w, H, el.hidden_norm_w);
		if (rc == 0) {
			rc = drafter_upload_f32(m.allocs, lw.post_attention_layernorm_w, H,
			                        el.post_ln_w);
		}
		if (rc == 0) {
			rc = drafter_upload_f16_matrix(m.allocs, lw.q_proj_w, lw.attn_in_dim,
			                               m.q_dim, el.q_proj);
		}
		if (rc == 0) {
			rc = drafter_upload_f16_matrix(m.allocs, lw.k_proj_w, lw.attn_in_dim,
			                               m.kv_dim, el.k_proj);
		}
		if (rc == 0) {
			rc = drafter_upload_f16_matrix(m.allocs, lw.v_proj_w, lw.attn_in_dim,
			                               m.kv_dim, el.v_proj);
		}
		if (rc == 0)
			rc = drafter_upload_f16_matrix(m.allocs, lw.o_proj_w, m.q_dim, H,
			                               el.o_proj);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.q_bias, m.q_dim, el.q_bias);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.k_bias, m.kv_dim, el.k_bias);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.v_bias, m.kv_dim, el.v_bias);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.o_bias, H, el.o_bias);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.q_norm_w, m.head_dim, el.q_norm_w);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.k_norm_w, m.head_dim, el.k_norm_w);
		if (rc == 0) {
			rc = drafter_upload_f16_matrix(m.allocs, lw.gate_proj_w, H, m.I,
			                               el.gate_proj);
		}
		if (rc == 0)
			rc = drafter_upload_f16_matrix(m.allocs, lw.up_proj_w, H, m.I, el.up_proj);
		if (rc == 0) {
			rc = drafter_upload_f16_matrix(m.allocs, lw.down_proj_w, m.I, H,
			                               el.down_proj);
		}
		if (rc == 0) {
			el.k_cache = drafter_alloc(m.allocs, kv_bytes);
			el.v_cache = drafter_alloc(m.allocs, kv_bytes);
			if (!el.k_cache || !el.v_cache)
				rc = -ENOMEM;
		}
	}
	if (rc != 0)
		return set_err(err, rc, "EAGLE-3: uploading layer weights failed (device memory?)");

	if (own_embed) {
		rc = drafter_upload_f16_matrix(m.allocs, w.embed_tokens_w, H, V, m.embed);
		if (rc != 0)
			return set_err(err, rc, "EAGLE-3: uploading embed_tokens failed");
	}
	if (own_head) {
		rc = drafter_build_head(tv, m.allocs, w.lm_head_w, DV, H, m.head, m.head_codes2,
		                        m.head_scales2, m.head_2b);
		if (rc != 0)
			return set_err(err, rc, "EAGLE-3: uploading lm_head failed");
	}

	const size_t C = kEagle3IngestChunk;
	const size_t fsz = sizeof(float);
	struct Scratch {
		void **slot;
		size_t bytes;
	};
	const Scratch scratch[] = {
		{&m.x, C * H * fsz},
		{&m.xn, C * H * fsz},
		{&m.cat_in, C * 2u * H * fsz},
		{&m.q, C * m.q_dim * fsz},
		{&m.k, C * m.kv_dim * fsz},
		{&m.v, C * m.kv_dim * fsz},
		{&m.attn, C * m.q_dim * fsz},
		{&m.proj, C * H * fsz},
		{&m.gate, C * m.I * fsz},
		{&m.up, C * m.I * fsz},
		{&m.ctx_fused, C * H * fsz},
		{&m.ctx_emb, C * H * fsz},
		{&m.ctx_hid, C * H * fsz},
		{&m.seed_hidden, H * fsz},
		{&m.seed_bak, H * fsz},
		{&m.cur_tok, sizeof(int32_t)},
		{&m.tok_ids, C * sizeof(int32_t)},
		{&m.out_tok, static_cast<size_t>(m.draft_cap) * sizeof(int32_t)},
		{&m.logits_steps, static_cast<size_t>(m.draft_cap) * DV * fsz},
	};
	for (const Scratch &s : scratch) {
		*s.slot = drafter_alloc(m.allocs, s.bytes);
		if (!*s.slot)
			return set_err(err, -ENOMEM,
			               "EAGLE-3: out of device memory for drafter scratch");
	}
	m.loaded = true;
	return 0;
}

int SidecarHipHost::load_eagle3_drafter(const std::string &dir, std::string *err)
{
	if (!rt_.ready())
		return set_err(err, -ENODEV, "SidecarHipHost: runtime is not initialized");
	if (int brc = rt_.bind_current_thread(err); brc != 0)
		return brc;

	TargetView tv = snapshot_target();
	if (!tv.bridge.has_trunk_layers || !tv.bridge.target_cfg) {
		return set_err(err, -EINVAL,
		               "EAGLE-3 needs a backend that owns the target trunk layers");
	}
	if (d2_.loaded)
		return set_err(err, -EBUSY,
		               "cannot load EAGLE-3 while a DFlash2 drafter is loaded");

	if (int krc = resolve_core_kernels(tv.kernels, err); krc != 0)
		return krc;
	int rc = resolve_eagle3_kernels(tv.tap_capture_ready, err);
	if (rc != 0)
		return rc;
	if (int drc = ensure_dummy_buf(tv.dummy_buf, err); drc != 0)
		return drc;
	tv = snapshot_target();

	Eagle3ModelStore store;
	std::string sub_err;
	rc = store.open(dir, tv.bridge.target_cfg->n_layers, &sub_err);
	if (rc != 0)
		return set_err(err, rc, "EAGLE-3 checkpoint '" + dir + "': " + sub_err);

	HipEagle3 fresh;
	rc = build_eagle3(tv, store, fresh, &sub_err);
	if (rc != 0) {
		release_eagle3(fresh);
		return set_err(err, rc, sub_err);
	}
	release_eagle3(e3_);
	e3_ = std::move(fresh);
	if (bridge_.on_drafter_loaded)
		bridge_.on_drafter_loaded(bridge_.ctx, e3_.cfg.target_layer_ids);
	clear_tap_stage_rows();
	return 0;
}

int SidecarHipHost::e3_forward_steps(const TargetView &tv, void *emb_buf, void *hid_buf,
                                     uint32_t n_rows, uint32_t pos_base, uint32_t kv_start,
                                     void *out_buf, bool *kv_written) const
{
	if (kv_written)
		*kv_written = false;
	const HipEagle3 &m = e3_;
	const uint32_t H = m.H;
	const uint32_t I = m.I;
	const float eps = m.cfg.rms_eps;
	int rc = 0;
	if (hid_buf != m.x) {
		rc = memcpy_async(m.x, hid_buf, static_cast<size_t>(n_rows) * H * sizeof(float),
		                  kHipMemcpyDeviceToDevice);
		if (rc != 0)
			return rc;
	}
	for (size_t l = 0u; rc == 0 && l < m.layers.size(); l++) {
		const HipEagle3Layer &el = m.layers[l];
		void *attn_in = nullptr;
		if (l == 0u && el.attn_in_dim == 2u * H) {
			rc = launch(fn_e3_concat_norm_, n_rows, 2u, 256u, 0u, emb_buf, m.x,
			            el.input_ln_w, el.hidden_norm_w, m.cat_in, n_rows, H, eps);
			attn_in = m.cat_in;
		} else {
			rc = launch_rmsnorm(tv, m.x, 0u, el.input_ln_w, m.xn, n_rows, H, eps);
			attn_in = m.xn;
		}
		if (rc == 0)
			rc = launch_matmul(tv, attn_in, n_rows, el.q_proj, el.q_bias, m.q);
		if (rc == 0)
			rc = launch_matmul(tv, attn_in, n_rows, el.k_proj, el.k_bias, m.k);
		if (rc == 0)
			rc = launch_matmul(tv, attn_in, n_rows, el.v_proj, el.v_bias, m.v);
		if (rc == 0) {
			rc = drafter_head_norm_rope(m.q, el.q_norm_w, n_rows, m.n_head, m.head_dim,
			                            eps, pos_base, m.cfg.rope_theta);
		}
		if (rc == 0) {
			rc = drafter_head_norm_rope(m.k, el.k_norm_w, n_rows, m.n_kv, m.head_dim,
			                            eps, pos_base, m.cfg.rope_theta);
		}
		if (rc == 0) {
			const uint32_t kv_total = n_rows * m.kv_dim;
			rc = launch(fn_e3_kv_append_, (kv_total + 255u) / 256u, 1u, 256u, 0u, m.k,
			            m.v, el.k_cache, el.v_cache, n_rows, m.kv_dim, kv_start);
			if (rc == 0 && kv_written)
				*kv_written = true;
		}
		if (rc == 0) {
			rc = launch(fn_e3_causal_gqa_, m.n_head, n_rows, 256u, 0u, m.q, el.k_cache,
			            el.v_cache, m.attn, n_rows, m.n_head, m.n_kv, m.head_dim,
			            kv_start);
		}
		if (rc == 0)
			rc = launch_matmul(tv, m.attn, n_rows, el.o_proj, el.o_bias, m.proj);
		if (rc == 0)
			rc = launch_add_residual(tv, m.x, m.proj, n_rows * H);
		if (rc == 0)
			rc = launch_rmsnorm(tv, m.x, 0u, el.post_ln_w, m.xn, n_rows, H, eps);
		if (rc == 0)
			rc = launch_matmul(tv, m.xn, n_rows, el.gate_proj, nullptr, m.gate);
		if (rc == 0)
			rc = launch_matmul(tv, m.xn, n_rows, el.up_proj, nullptr, m.up);
		if (rc == 0) {
			rc = launch(tv.kernels.swiglu, (n_rows * I + 255u) / 256u, 1u, 256u, 0u,
			            m.gate, m.up, m.gate, n_rows * I);
		}
		if (rc == 0)
			rc = launch_matmul(tv, m.gate, n_rows, el.down_proj, nullptr, m.proj);
		if (rc == 0)
			rc = launch_add_residual(tv, m.x, m.proj, n_rows * H);
	}
	if (rc == 0 && out_buf != nullptr && out_buf != m.x) {
		rc = memcpy_async(out_buf, m.x, static_cast<size_t>(n_rows) * H * sizeof(float),
		                  kHipMemcpyDeviceToDevice);
	}
	return rc;
}

int SidecarHipHost::commit_eagle3_taps(const TargetView &tv, const int32_t *accepted_tokens,
                                       uint32_t n_accepted_tokens)
{
	if (!e3_.loaded)
		return -ENOTSUP;
	if (!accepted_tokens || !tv.bridge.target_cfg || !tv.bridge.tap_stage_view)
		return -EINVAL;
	if (!rt_.ready())
		return -ENODEV;
	if (int brc = rt_.bind_current_thread(); brc != 0)
		return brc;

	for (uint32_t i = 0u; i < n_accepted_tokens; i++) {
		if (accepted_tokens[i] < 0 || static_cast<uint32_t>(accepted_tokens[i]) >= e3_.V)
			return -EINVAL;
	}

	const HipWeight *emb_w =
		e3_.own_embed ? &e3_.embed
			      : static_cast<const HipWeight *>(tv.bridge.embed_tokens_weight);
	if (!emb_w || !emb_w->valid())
		return -EINVAL;

	const uint32_t pos_base = tv.bridge.tap_stage_pos;
	if (static_cast<uint64_t>(pos_base) + n_accepted_tokens >
	    std::numeric_limits<uint32_t>::max()) {
		return -EINVAL;
	}

	const bool restart = (static_cast<uint64_t>(pos_base) != e3_.next_pos);
	const uint32_t base_kv = restart ? 0u : e3_.kv_len;
	const bool had_seed = e3_.has_seed_hidden;
	const bool use_prev = !restart && had_seed && pos_base > 0u;
	const uint64_t next_origin = restart ? static_cast<uint64_t>(pos_base) : e3_.origin;
	const uint32_t n_adv = (use_prev ? 1u : 0u) + (n_accepted_tokens - 1u);
	if (static_cast<uint64_t>(base_kv) + n_adv > e3_.cfg.max_position_embeddings)
		return -ERANGE;

	if (n_adv > 0u) {
		const int cap_rc = ensure_eagle3_kv_cap(base_kv + n_adv);
		if (cap_rc != 0)
			return cap_rc;
	}

	const uint32_t H = e3_.H;
	const size_t row_floats = static_cast<size_t>(e3_.n_taps) * tv.bridge.target_cfg->d_model;
	void *const stage_base = const_cast<void *>(tv.bridge.tap_stage_view);
	bool backed_up_seed = false;
	bool kv_clobbered = false;
	int rc = 0;
	if (had_seed) {
		rc = memcpy_async(e3_.seed_bak, e3_.seed_hidden,
		                  static_cast<size_t>(H) * sizeof(float), kHipMemcpyDeviceToDevice);
		if (rc == 0)
			backed_up_seed = true;
	}

	uint32_t cur_kv = base_kv;
	for (uint32_t off = 0u; rc == 0 && off < n_accepted_tokens; off += kEagle3IngestChunk) {
		const uint32_t cnt = std::min(kEagle3IngestChunk, n_accepted_tokens - off);
		const uint32_t chunk_pos = pos_base + off;
		const bool chunk_use_prev = (off == 0u) ? use_prev : true;
		const uint32_t chunk_adv = (chunk_use_prev ? 1u : 0u) + (cnt - 1u);

		void *taps = ptr_add_bytes(stage_base,
		                           static_cast<size_t>(off) * row_floats * sizeof(float));
		rc = launch_matmul_fp32(tv, taps, cnt, e3_.fc, e3_.fc_b, e3_.ctx_fused);

		if (rc == 0 && chunk_adv > 0u) {
			e3_.host_tok_ids.clear();
			e3_.host_tok_ids.reserve(chunk_adv);
			if (chunk_use_prev)
				e3_.host_tok_ids.push_back(accepted_tokens[off]);
			for (uint32_t i = 0u; i + 1u < cnt; i++)
				e3_.host_tok_ids.push_back(accepted_tokens[off + i + 1u]);

			rc = memcpy_async(e3_.tok_ids, e3_.host_tok_ids.data(),
			                  static_cast<size_t>(chunk_adv) * sizeof(int32_t),
			                  kHipMemcpyHostToDevice);
			if (rc == 0) {
				rc = qreg_.launch_embed(make_quant_launch_ctx(tv, tv.matmul_path),
				                        *emb_w, e3_.tok_ids, e3_.ctx_emb, chunk_adv,
				                        H, -1);
			}
			if (rc == 0 && chunk_use_prev) {
				rc = memcpy_async(e3_.ctx_hid, e3_.seed_hidden,
				                  static_cast<size_t>(H) * sizeof(float),
				                  kHipMemcpyDeviceToDevice);
				if (rc == 0 && cnt > 1u) {
					rc = memcpy_async(
						ptr_add_bytes(e3_.ctx_hid, static_cast<size_t>(H) *
					                                           sizeof(float)),
						e3_.ctx_fused,
						static_cast<size_t>(cnt - 1u) * H * sizeof(float),
						kHipMemcpyDeviceToDevice);
				}
			}
			if (rc == 0) {
				void *hid_src = chunk_use_prev ? e3_.ctx_hid : e3_.ctx_fused;
				const uint32_t adv_pos =
					chunk_use_prev ? (chunk_pos - 1u) : chunk_pos;
				bool kv_written = false;
				rc = e3_forward_steps(tv, e3_.ctx_emb, hid_src, chunk_adv, adv_pos,
				                      cur_kv, nullptr, &kv_written);
				if (restart && e3_.kv_len > 0u && kv_written)
					kv_clobbered = true;
			}
			if (rc == 0)
				cur_kv += chunk_adv;
		}
		if (rc == 0) {
			void *last_fused = ptr_add_bytes(
				e3_.ctx_fused, static_cast<size_t>(cnt - 1u) * H * sizeof(float));
			rc = memcpy_async(e3_.seed_hidden, last_fused,
			                  static_cast<size_t>(H) * sizeof(float),
			                  kHipMemcpyDeviceToDevice);
		}
	}

	const int src = sync();
	if (rc != 0 || src != 0) {
		if (kv_clobbered) {
			e3_.kv_len = 0u;
			e3_.has_seed_hidden = false;
			e3_.origin = 0u;
			e3_.next_pos = 0u;
		} else if (backed_up_seed) {
			(void)memcpy_async(e3_.seed_hidden, e3_.seed_bak,
			                   static_cast<size_t>(H) * sizeof(float),
			                   kHipMemcpyDeviceToDevice);
			(void)sync();
		}
		return (rc != 0) ? rc : src;
	}
	e3_.kv_len = cur_kv;
	e3_.has_seed_hidden = true;
	e3_.origin = next_origin;
	e3_.next_pos = static_cast<uint64_t>(pos_base) + n_accepted_tokens;
	clear_tap_stage_rows();
	return 0;
}

int SidecarHipHost::e3_enqueue_draft_chain(const TargetView &tv, int32_t anchor_token, uint32_t pos,
                                           uint32_t n_steps, std::vector<float> *logits_out)
{
	HipEagle3 &m = e3_;
	const uint32_t H = m.H;
	const uint32_t DV = m.DV;
	const float eps = m.cfg.rms_eps;
	const uint32_t saved_kv = m.kv_len;

	const HipWeight *emb_w =
		m.own_embed ? &m.embed
			    : static_cast<const HipWeight *>(tv.bridge.embed_tokens_weight);
	const HipWeight *head_w =
		m.own_head ? &m.head : static_cast<const HipWeight *>(tv.bridge.lm_head_weight);
	if (!emb_w || !emb_w->valid())
		return -EINVAL;
	if (!m.head_2b && (!head_w || !head_w->valid()))
		return -EINVAL;

	int rc = memcpy_async(m.cur_tok, &anchor_token, sizeof(int32_t), kHipMemcpyHostToDevice);
	if (rc == 0) {
		rc = memcpy_async(m.x, m.seed_hidden, static_cast<size_t>(H) * sizeof(float),
		                  kHipMemcpyDeviceToDevice);
	}
	for (uint32_t s = 0u; rc == 0 && s < n_steps; s++) {
		rc = qreg_.launch_embed(make_quant_launch_ctx(tv, tv.matmul_path), *emb_w,
		                        m.cur_tok, m.ctx_emb, 1u, H, -1);
		if (rc == 0) {
			rc = e3_forward_steps(tv, m.ctx_emb, m.x, 1u, (pos - 1u) + s, saved_kv + s,
			                      nullptr);
		}
		if (rc == 0)
			rc = launch_rmsnorm(tv, m.x, 0u, m.norm_w, m.xn, 1u, H, eps);

		void *step_logits =
			ptr_add_bytes(m.logits_steps, static_cast<size_t>(s) * DV * sizeof(float));
		if (rc == 0 && m.head_2b) {
			rc = launch(tv.kernels.head_screen_draft_2b,
			            (DV + kHeadScreenBlockRows - 1u) / kHeadScreenBlockRows, 1u,
			            128u, 0u, m.xn, m.head_codes2, m.head_scales2, step_logits, DV,
			            H);
		} else if (rc == 0) {
			rc = launch_head_matmul(tv, m.own_head, m.xn, 1u, *head_w, step_logits);
		}
		if (rc == 0) {
			void *out_tok_s =
				ptr_add_bytes(m.out_tok, static_cast<size_t>(s) * sizeof(int32_t));
			rc = launch(fn_e3_argmax_d2t_, 1u, 1u, 256u, 0u, step_logits, m.d2t_dev,
			            out_tok_s, m.cur_tok, DV, m.V);
		}
	}
	if (rc == 0) {
		m.host_out_tok.assign(n_steps, 0);
		rc = memcpy_async(m.host_out_tok.data(), m.out_tok,
		                  static_cast<size_t>(n_steps) * sizeof(int32_t),
		                  kHipMemcpyDeviceToHost);
	}
	if (rc == 0 && logits_out) {
		m.host_logits_dv.assign(static_cast<size_t>(n_steps) * DV, 0.0f);
		rc = memcpy_async(m.host_logits_dv.data(), m.logits_steps,
		                  m.host_logits_dv.size() * sizeof(float), kHipMemcpyDeviceToHost);
	}
	return rc;
}

int SidecarHipHost::run_eagle3_draft_chain(const TargetView &tv, int32_t anchor_token, uint32_t pos,
                                           uint32_t n_steps, std::vector<int32_t> &out_tokens,
                                           std::vector<float> *out_logits, std::string *err)
{
	out_tokens.clear();
	if (out_logits)
		out_logits->clear();
	if (!e3_.loaded)
		return set_err(err, -ENOTSUP, "no EAGLE-3 drafter is loaded");
	if (anchor_token < 0 || static_cast<uint32_t>(anchor_token) >= e3_.V)
		return set_err(err, -EINVAL, "anchor_token out of range for EAGLE-3 vocab_size");
	if (n_steps == 0u)
		return 0;
	if (pos == 0u)
		return set_err(err, -EINVAL, "EAGLE-3 draft_chain requires pos >= 1");
	if (!e3_.has_seed_hidden) {
		return set_err(err, -EINVAL,
		               "EAGLE-3 has no committed target hidden state to seed draft_chain");
	}
	if (static_cast<uint64_t>(pos) != e3_.next_pos) {
		e3_.kv_len = 0u;
		e3_.has_seed_hidden = false;
		e3_.origin = pos;
		e3_.next_pos = pos;
		return set_err(err, -EINVAL,
		               "EAGLE-3 draft position does not match committed tap context");
	}
	if (static_cast<uint64_t>(pos) + n_steps > std::numeric_limits<uint32_t>::max())
		return set_err(err, -EINVAL, "EAGLE-3 draft position exceeds 32-bit range");
	if (static_cast<uint64_t>(e3_.kv_len) + n_steps > e3_.cfg.max_position_embeddings) {
		return set_err(err, -ERANGE, "EAGLE-3 draft chain exceeds max_position_embeddings");
	}
	if (!rt_.ready())
		return set_err(err, -ENODEV, "SidecarHipHost: runtime is not initialized");
	if (int brc = rt_.bind_current_thread(err); brc != 0)
		return brc;

	int rc = ensure_eagle3_kv_cap(e3_.kv_len + n_steps);
	if (rc != 0)
		return set_err(err, rc, "EAGLE-3: failed to grow KV cache for draft chain");
	rc = ensure_eagle3_draft_cap(n_steps);
	if (rc != 0)
		return set_err(err, rc, "EAGLE-3: failed to grow draft step scratch");

	rc = e3_enqueue_draft_chain(tv, anchor_token, pos, n_steps, out_logits);
	const int src = sync();
	if (rc != 0 || src != 0)
		return set_err(err, (rc != 0) ? rc : src,
		               "EAGLE-3 draft chain failed on the device");

	for (uint32_t i = 0u; i < n_steps; i++) {
		if (e3_.host_out_tok[i] < 0 ||
		    static_cast<uint32_t>(e3_.host_out_tok[i]) >= e3_.V) {
			if (out_logits)
				out_logits->clear();
			return set_err(
				err, -ERANGE,
				"EAGLE-3 drafter produced non-finite or out-of-range logits");
		}
	}

	out_tokens = e3_.host_out_tok;
	if (out_logits) {
		if (e3_.host_d2t.empty()) {
			*out_logits = e3_.host_logits_dv;
		} else {
			const uint32_t DV = e3_.DV;
			const uint32_t V = e3_.V;
			out_logits->assign(static_cast<size_t>(n_steps) * V,
			                   -std::numeric_limits<float>::infinity());
			for (uint32_t s = 0u; s < n_steps; s++) {
				const float *src_row =
					e3_.host_logits_dv.data() + static_cast<size_t>(s) * DV;
				float *dst_row = out_logits->data() + static_cast<size_t>(s) * V;
				for (uint32_t i = 0u; i < DV; i++)
					dst_row[e3_.host_d2t[i]] = src_row[i];
			}
		}
	}
	return 0;
}

int SidecarHipHost::rollback_eagle3_kv(size_t new_kv_len, std::string *err)
{
	if (!e3_.loaded)
		return 0;
	if (new_kv_len > e3_.kv_len)
		return set_err(err, -ERANGE, "cannot roll EAGLE-3 KV cache forward past kv_len");
	if (new_kv_len == 0u) {
		e3_.kv_len = 0u;
		e3_.has_seed_hidden = false;
		e3_.origin = 0u;
		e3_.next_pos = 0u;
	} else if (new_kv_len < e3_.kv_len) {
		e3_.kv_len = static_cast<uint32_t>(new_kv_len);
		e3_.has_seed_hidden = false;
		e3_.next_pos = e3_.origin + new_kv_len;
	}
	return 0;
}

int SidecarHipHost::reset_eagle3_state()
{
	if (e3_.loaded) {
		e3_.kv_len = 0u;
		e3_.has_seed_hidden = false;
		e3_.origin = 0u;
		e3_.next_pos = 0u;
	}
	return 0;
}

std::unique_ptr<SidecarDrafterHost>
make_hip_sidecar_drafter_host(HipRuntime &rt, HipQuantRegistry &qreg,
                              const HipSidecarTargetBridge &bridge)
{
	return std::make_unique<SidecarHipHost>(rt, qreg, bridge);
}

} /* namespace cinder */
