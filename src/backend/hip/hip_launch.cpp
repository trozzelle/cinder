/*
 * Cinder: backend/hip/hip_launch.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "backend/hip/hip_runtime.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "base/log.h"
#include "core/engine_options.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace cinder::hip_internal
{

/* ------------------------------------------------------------------ */
/* Async HIP stream / memory helpers                                  */
/* ------------------------------------------------------------------ */

void *HipBackend::alloc_dev(size_t bytes)
{
	if (bytes == 0u)
		bytes = 16u;
	void *ptr = nullptr;
	std::string err;
	if (rt_.malloc_device(&ptr, bytes, &err) != 0 || !ptr) {
		if (!err.empty())
			CINDER_LOG_ERROR(log_component(), "%s", err.c_str());
		return nullptr;
	}
	return ptr;
}
void HipBackend::free_dev(void *&ptr)
{
	rt_.free_device(ptr);
}
int HipBackend::memcpy_async(void *dst, const void *src, size_t bytes, int kind) const
{
	if (bytes == 0u)
		return 0;
	if (!rt_.ready() || !hip_)
		return -ENODEV;
	if (kind == kHipMemcpyDeviceToDevice) {
		std::string err;
		const int rc = rt_.copy_d2d(dst, src, bytes, nullptr, &err);
		if (rc != 0) {
			if (!err.empty())
				CINDER_LOG_ERROR(log_component(), "%s", err.c_str());
			return rc;
		}
		stream_dirty_ = true;
		return 0;
	}
	hipError_t hrc = kHipSuccess;
	void *const s = rt_.stream();
	if (hip_->flavor == GpuRuntimeFlavor::Cuda) {
		if (kind == kHipMemcpyHostToDevice) {
			hrc = hip_->cuMemcpyHtoDAsync(
				static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst)), src, bytes,
				s);
		} else if (kind == kHipMemcpyDeviceToHost) {
			hrc = hip_->cuMemcpyDtoHAsync(
				dst, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src)), bytes,
				s);
		} else {
			return -EINVAL;
		}
	} else if (hip_->hipMemcpyAsync) {
		hrc = hip_->hipMemcpyAsync(dst, src, bytes, kind, s);
	} else if (kind == kHipMemcpyHostToDevice && hip_->hipMemcpyHtoDAsync) {
		hrc = hip_->hipMemcpyHtoDAsync(dst, src, bytes, s);
	} else if (kind == kHipMemcpyDeviceToHost && hip_->hipMemcpyDtoHAsync) {
		hrc = hip_->hipMemcpyDtoHAsync(dst, src, bytes, s);
	} else {
		return -ENOSYS;
	}
	if (hrc != kHipSuccess) {
		CINDER_LOG_ERROR(log_component(), "memcpyAsync(bytes=%zu, kind=%d) failed: %s",
		                 bytes, kind, rt_.format_error(hrc).c_str());
		return -EIO;
	}
	stream_dirty_ = true;
	return 0;
}
int HipBackend::memset_async(void *dst, int value, size_t bytes) const
{
	if (bytes == 0u)
		return 0;
	std::string err;
	const int rc = rt_.memset_async(dst, value, bytes, nullptr, &err);
	if (rc != 0) {
		if (!err.empty())
			CINDER_LOG_ERROR(log_component(), "%s", err.c_str());
		return rc;
	}
	stream_dirty_ = true;
	return 0;
}
void *HipBackend::alloc_zero_dev(size_t bytes)
{
	void *ptr = alloc_dev(bytes);
	if (!ptr)
		return nullptr;
	if (bytes > 0u) {
		if (memset_async(ptr, 0, bytes) != 0) {
			free_dev(ptr);
			return nullptr;
		}
		if (sync() != 0) {
			(void)rt_.sync_stream();
			free_dev(ptr);
			return nullptr;
		}
	}
	return ptr;
}
int HipBackend::upload_raw_dev_rc(const void *data, size_t bytes, void *&out_ptr)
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
		if (!err.empty())
			CINDER_LOG_ERROR(log_component(), "%s", err.c_str());
		/* Drain the stream before the allocation an in-flight chunk may target is released. */
		stream_dirty_ = true;
		if (sync() != 0)
			(void)rt_.sync_stream();
		free_dev(ptr);
		return rc;
	}
	clear_stream_pending_flags();
	out_ptr = ptr;
	return 0;
}
int HipBackend::launch_kernel(hipFunction_t fn, unsigned int gx, unsigned int gy, unsigned int gz,
                              unsigned int bx, unsigned int by, unsigned int bz,
                              unsigned int shared_bytes, void **params) const
{
	std::string err;
	const int rc =
		rt_.launch_kernel(fn, gx, gy, gz, bx, by, bz, shared_bytes, params, nullptr, &err);
	if (rc != 0) {
		if (!err.empty())
			CINDER_LOG_ERROR(log_component(), "%s", err.c_str());
		return rc;
	}
	stream_dirty_ = true;
	return 0;
}
/* ------------------------------------------------------------------ */
/* Kernel dispatch primitives (all enqueue onto stream_)              */
/* ------------------------------------------------------------------ */

int HipBackend::launch_embed(void *out_ptr, uint32_t n_tokens, int32_t single_tok_id) const
{
	return quant_registry_.launch_embed(quant_launch_ctx(), token_embd_, token_ids_buf_,
	                                    out_ptr, n_tokens, cfg_.d_model, single_tok_id);
}
int HipBackend::launch_vec_scale(void *x, uint64_t count, float scale) const
{
	if (count == 0u)
		return 0;
	return launch(fn_vec_scale_, static_cast<unsigned int>((count + 255u) / 256u), 1u, 256u, 0u,
	              x, count, scale);
}
/* Gemma final-logit soft-cap, applied in place to a device logits buffer. */
int HipBackend::launch_final_logit_softcap(void *logits, uint64_t count) const
{
	if (cfg_.final_logit_softcap <= 0.0f || count == 0u)
		return 0;
	return launch(fn_logit_softcap_, static_cast<unsigned int>((count + 255u) / 256u), 1u, 256u,
	              0u, logits, count, cfg_.final_logit_softcap);
}
int HipBackend::launch_rmsnorm(void *x, uint32_t x_elem_offset, void *w, void *out, uint32_t n_rows,
                               uint32_t dim, float eps) const
{
	if (n_rows == 0u || dim == 0u)
		return 0;
	const unsigned int block = (dim <= 128u) ? 128u : 256u;
	return launch(fn_rmsnorm_, n_rows, 1u, block, 0u, x, w, out, n_rows, dim, eps,
	              x_elem_offset);
}
int HipBackend::launch_matmul(void *x, uint32_t n_tokens, const HipWeight &w, void *bias,
                              void *y) const
{
	int rc = quant_registry_.launch_matmul(quant_launch_ctx(), x, n_tokens, w, bias, y);
	if (rc == 0 && !active_lora_by_key_.empty())
		rc = apply_active_loras_for_weight(x, n_tokens, w, y);
	return rc;
}
/*
 * FP32-activation matmul: the scalar kernel family whatever the backend's matmul path, so the inputs are never
 * staged through the FP16 matrix-core tiles (raw target residuals can exceed the FP16 range).
 */
int HipBackend::launch_matmul_fp32(void *x, uint32_t n_tokens, const HipWeight &w, void *bias,
                                   void *y) const
{
	HipQuantLaunchCtx lc = quant_launch_ctx();
	lc.matmul_path = MatmulPath::Scalar;
	int rc = quant_registry_.launch_matmul(lc, x, n_tokens, w, bias, y);
	if (rc == 0 && !active_lora_by_key_.empty())
		rc = apply_active_loras_for_weight(x, n_tokens, w, y);
	return rc;
}
int HipBackend::launch_add_residual(void *h, void *delta, uint32_t count) const
{
	if (count == 0u)
		return 0;
	return launch(fn_add_res_, (count + 255u) / 256u, 1u, 256u, 0u, h, delta, count);
}
int HipBackend::launch_add_residual_rmsnorm(void *h, void *delta, void *w, void *out,
                                            uint32_t n_rows, uint32_t dim, float eps) const
{
	if (n_rows == 0u)
		return 0;
	const unsigned int block = (dim <= 128u) ? 128u : 256u;
	return launch(fn_add_res_rmsnorm_, n_rows, 1u, block, 0u, h, delta, w, out, n_rows, dim,
	              eps);
}
int HipBackend::launch_zero_f32(void *dst, uint32_t count) const
{
	if (count == 0u)
		return 0;
	const unsigned int blocks = (count + 255u) / 256u;
	return launch(fn_zero_f32_, blocks, 1u, 256u, 0u, dst, count);
}
int HipBackend::launch_concat_2d(void *a, void *b, void *out, uint32_t n_rows, uint32_t dim_a,
                                 uint32_t dim_b) const
{
	const uint32_t total = n_rows * (dim_a + dim_b);
	if (total == 0u)
		return 0;
	return launch(fn_concat_2d_, (total + 255u) / 256u, 1u, 256u, 0u, a, b, out, n_rows, dim_a,
	              dim_b);
}
int HipBackend::launch_pack_f16(void *src_f32, void *dst_f16_base, uint64_t half_offset,
                                uint32_t count) const
{
	if (count == 0u)
		return 0;
	return launch(fn_pack_f16_, (count + 255u) / 256u, 1u, 256u, 0u, src_f32, dst_f16_base,
	              half_offset, count);
}
int HipBackend::launch_unpack_f16(void *src_f16_base, void *dst_f32, uint64_t half_offset,
                                  uint32_t count) const
{
	if (count == 0u)
		return 0;
	return launch(fn_unpack_f16_, (count + 255u) / 256u, 1u, 256u, 0u, src_f16_base, dst_f32,
	              half_offset, count);
}
int HipBackend::launch_add_f16(void *src_f16_base, void *dst_f32, uint64_t half_offset,
                               uint32_t count) const
{
	if (count == 0u)
		return 0;
	const unsigned int blocks = (count + 255u) / 256u;
	return launch(fn_add_f16_, blocks, 1u, 256u, 0u, src_f16_base, dst_f32, half_offset, count);
}
int HipBackend::launch_matmul_split_pair(void *x, uint32_t n_tokens, const HipWeight &w,
                                         uint32_t a_dim, uint32_t b_dim, void *out_a,
                                         void *out_b) const
{
	if (!fused_pair_buf_)
		return -EINVAL;
	int rc = launch_matmul(x, n_tokens, w, nullptr, fused_pair_buf_);
	if (rc != 0)
		return rc;
	const uint64_t total =
		static_cast<uint64_t>(n_tokens) * (static_cast<uint64_t>(a_dim) + b_dim);
	if (total > 0u) {
		const unsigned int grid_x = static_cast<unsigned int>((total + 255u) / 256u);
		rc = launch(fn_split_pair_, grid_x, 1u, 256u, 0u, fused_pair_buf_, out_a, out_b,
		            n_tokens, a_dim, b_dim);
	}
	return rc;
}
/* ------------------------------------------------------------------ */
/* Mamba-2 / ShortConv hybrid mixers + non-gated ReLU^2 FFN helpers     */
/* ------------------------------------------------------------------ */

/* x = max(x, 0)^2 in place. */
int HipBackend::launch_relu2(void *x, uint64_t count) const
{
	if (count == 0u)
		return 0;
	if (count > std::numeric_limits<uint32_t>::max())
		return -EINVAL;
	const uint32_t n = static_cast<uint32_t>(count);
	return launch(fn_relu2_, (n + 255u) / 256u, 1u, 256u, 0u, x, n);
}
/* Block residual h += scale * delta (cfg_.residual_scale), plain add when the scale is 1. */
int HipBackend::launch_block_residual(void *h, void *delta, uint32_t count) const
{
	if (!cfg_.has_residual_scale())
		return launch_add_residual(h, delta, count);
	if (count == 0u)
		return 0;
	const float scale = cfg_.residual_scale;
	return launch(fn_add_scaled_, (count + 255u) / 256u, 1u, 256u, 0u, h, delta, scale, count);
}

} /* namespace cinder::hip_internal */
