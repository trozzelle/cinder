/*
 * Cinder: backend/hip/sidecar_hip_kernels.cpp
 *
 * Shared HIP / CUDA kernel handle resolution and dummy-buffer setup for
 * SidecarHipHost (core norms/activations, tap capture, RoPE, and DFlash2
 * kernels).
 */

#include "backend/hip/sidecar_hip.h"

#include "backend/hip/hip_runtime.h"
#include "backend/hip/internal/sidecar_hip_internal.h"
#include "backend/hip/quant/hip_quant_ops.h"

#include <cerrno>
#include <string>

namespace cinder
{

using namespace sidecar_hip_detail;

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

} /* namespace cinder */
