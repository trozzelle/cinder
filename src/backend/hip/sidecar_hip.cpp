/*
 * Cinder: backend/hip/sidecar_hip.cpp
 *
 * Standalone AMD HIP 7 / NVIDIA CUDA sidecar speculative drafter host:
 * runtime/bridge coordination, memory & launch helpers, shared kernel
 * resolution, and public SidecarDrafterHost dispatch. DFlash2 and EAGLE-3
 * implementations live in sidecar_hip_dflash2.cpp,
 * sidecar_hip_eagle3_load.cpp, and sidecar_hip_eagle3_run.cpp.
 */

#include "backend/hip/sidecar_hip.h"

#include "backend/common/backend.h"
#include "backend/common/sidecar_host.h"
#include "backend/hip/hip_runtime.h"
#include "backend/hip/internal/sidecar_hip_internal.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "base/log.h"
#include "core/engine_options.h"
#include "core/model_config.h"
#include "fit/head_screen.h"
#include "quant/ggml_dequant.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cinder
{

using namespace hip_internal;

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

std::unique_ptr<SidecarDrafterHost>
make_hip_sidecar_drafter_host(HipRuntime &rt, HipQuantRegistry &qreg,
                              const HipSidecarTargetBridge &bridge)
{
	return std::make_unique<SidecarHipHost>(rt, qreg, bridge);
}

} /* namespace cinder */
