/*
 * Cinder: modalities/inkling2/hip/inkling2_hip_runtime.cpp
 */

#include "modalities/inkling2/hip/internal/inkling2_hip_impl.h"
#include "base/log.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>

namespace cinder
{
namespace inkling2_hip_detail
{

const GpuRuntimeSpec &hip_runtime_spec()
{
	static const GpuRuntimeSpec kSpec{
		BackendKind::Hip,     GpuRuntimeFlavor::Hip, kSnapMagicHip,
		"Inkling2HipBackend", "HIP Graph",           &hip_graph_disabled_by_env,
		&load_hip_graph_api,
	};
	return kSpec;
}

const GpuRuntimeSpec &cuda_runtime_spec()
{
	static const GpuRuntimeSpec kSpec{
		BackendKind::Cuda,     GpuRuntimeFlavor::Cuda, kSnapMagicCuda,
		"Inkling2CudaBackend", "CUDA Graph",           &cuda_graph_disabled_by_env,
		&load_cuda_graph_api,
	};
	return kSpec;
}

Inkling2HipBackend::Inkling2HipBackend(const GpuRuntimeSpec &spec) : spec_(spec) {}

Inkling2HipBackend::~Inkling2HipBackend()
{
	if (rt_.ready()) {
		(void)bind_thread();
		(void)sync();
		invalidate_graphs();
		/* Handlers release their device tables in reset(); those live in registry_pool_, which goes last. */
		quant_registry_.reset();
		free_pool(wire_pool_);
		free_pool(steer_pool_);
		free_pool(logits_pool_);
		free_pool(scratch_pool_);
		free_pool(state_pool_);
		free_pool(weight_pool_);
		free_pool(registry_pool_);
		free_pool(persist_pool_);
	}
	rt_.shutdown();
}

int Inkling2HipBackend::init(const std::string &lib_path, const std::string &code_path,
                             const HipQuantOps *extra_ops, void *extra_state)
{
	extra_ops_ = extra_ops;
	extra_state_ = extra_state;
	HipRuntimeConfig rcfg{};
	rcfg.flavor = spec_.flavor;
	rcfg.lib_path = lib_path;
	rcfg.module_path = code_path;
	rcfg.require_memset = true;
	rcfg.load_module = true;
	rcfg.h2d_chunk_bytes = kInk2H2DChunkBytes;

	std::string rerr;
	const int rrc = rt_.init(rcfg, &rerr);
	if (rrc != 0) {
		CINDER_LOG_ERROR(log_component(), "inkling2: %s", rerr.c_str());
		return rrc;
	}
	const HipRuntimeApi &api = rt_.api();
	if (spec_.kind == BackendKind::Hip) {
		if (!api.hipHostMalloc || !api.hipHostGetDevicePointer || !api.hipHostFree) {
			CINDER_LOG_ERROR(log_component(),
			                 "inkling2: missing hipHostMalloc/GetDevicePointer/Free");
			rt_.shutdown();
			return -ENODEV;
		}
		hip_alloc_fns_.host_malloc = api.hipHostMalloc;
		hip_alloc_fns_.host_get_device_pointer = api.hipHostGetDevicePointer;
		hip_alloc_fns_.host_free = api.hipHostFree;
	}
	const HipGraphApi graph_api = spec_.load_graph_api(api.dl);

	int rc = resolve_kernels();
	if (rc != 0)
		return rc;

	dummy_buf_ = alloc_zero(persist_pool_, 16u);
	if (!dummy_buf_)
		return -ENOMEM;

	/*
	 * Graph decode capture is optional: a runtime or code object without it, or a failed buffer, just
	 * leaves decode eager. The DecodeStepArgs buffer stays the last allocation of creation.
	 */
	if (!spec_.graph_disabled_by_env() && graph_api.available() && resolve_graph_kernels()) {
		d_step_args_ = alloc_zero(persist_pool_, kDecodeStepArgsBufferBytes);
		if (d_step_args_) {
			graph_cache_.init(graph_api);
			graph_ready_ = true;
		}
	}
	return 0;
}

BackendKind Inkling2HipBackend::kind() const
{
	return spec_.kind;
}

std::string Inkling2HipBackend::device_name() const
{
	return rt_.device_name() + " (Inkling 2)";
}

ScopeCapability *Inkling2HipBackend::scope_capability()
{
	return this;
}

uint64_t Inkling2HipBackend::total_vram_bytes() const
{
	return rt_.total_vram_bytes();
}

/* HIP has no Metal 4 MPP path: Auto, Scalar and Wmma are accepted, Mpp fails fast. */
int Inkling2HipBackend::set_matmul_path(MatmulPath path)
{
	if (path == MatmulPath::Mpp)
		return -ENOTSUP;
	invalidate_graphs(); /* captured launches froze the kernel family */
	matmul_path_ = path;
	return 0;
}

MatmulPath Inkling2HipBackend::active_matmul_path() const
{
	return (matmul_path_ == MatmulPath::Auto) ? MatmulPath::Wmma : matmul_path_;
}

/*
 * HIP Graph decode capture for this backend only (EngineOptions::enable_hip_graph); CINDER_NO_HIP_GRAPH=1 when
 * the backend was created takes it away for good. Switching it off destroys every recorded graph and keeps
 * decode on the eager launches.
 */
void Inkling2HipBackend::set_hip_graph_enabled(bool enabled)
{
	if (enabled == graph_requested_)
		return;
	graph_requested_ = enabled;
	if (!enabled)
		invalidate_graphs();
}

const struct macrdna_metal_hip_fns *Inkling2HipBackend::hip_alloc_fns() const
{
	return (spec_.kind == BackendKind::Hip && rt_.ready()) ? &hip_alloc_fns_ : nullptr;
}

int Inkling2HipBackend::bind_thread()
{
	if (!rt_.ready())
		return -ENODEV;
	std::string berr;
	const int rc = rt_.bind_current_thread(&berr);
	if (rc != 0) {
		CINDER_LOG_ERROR(log_component(), "inkling2: %s", berr.c_str());
		return -EIO;
	}
	return 0;
}

size_t Inkling2HipBackend::layer_state_bytes(uint32_t, uint32_t) const
{
	return 0u;
}

int Inkling2HipBackend::export_layer_state_slot(uint32_t, uint32_t, uint32_t, uint32_t,
                                                macrdna_metal_buf_t *, size_t)
{
	return -ENOTSUP;
}

int Inkling2HipBackend::import_layer_state_slot(uint32_t, uint32_t, uint32_t, uint32_t,
                                                macrdna_metal_buf_t *, size_t)
{
	return -ENOTSUP;
}

int Inkling2HipBackend::sync()
{
	if (!rt_.ready())
		return -ENODEV;
	if (!stream_dirty_)
		return 0;
	std::string serr;
	const int rc = rt_.sync_stream(nullptr, &serr);
	if (rc != 0) {
		CINDER_LOG_ERROR(log_component(), "inkling2: %s", serr.c_str());
		return rc;
	}
	stream_dirty_ = false;
	token_ids_pending_ = false;
	moe_wts_pending_ = false;
	step_args_pending_ = false;
	block_table_pending_ = false;
	steer_pending_ = false;
	return 0;
}

const char *Inkling2HipBackend::log_component() const
{
	return spec_.kind == BackendKind::Cuda ? "cuda" : "hip";
}

/* Every device allocation belongs to exactly one pool so a failed phase frees all of it. */
void *Inkling2HipBackend::alloc_in(DevPool &pool, size_t bytes)
{
	if (bytes == 0u)
		bytes = 16u;
	void *ptr = nullptr;
	std::string merr;
	if (rt_.malloc_device(&ptr, bytes, &merr) != 0 || !ptr) {
		CINDER_LOG_ERROR(log_component(), "inkling2: %s", merr.c_str());
		return nullptr;
	}
	pool.ptrs.push_back(ptr);
	return ptr;
}

void *Inkling2HipBackend::alloc_zero(DevPool &pool, size_t bytes)
{
	void *ptr = alloc_in(pool, bytes);
	if (!ptr)
		return nullptr;
	if (memset_async(ptr, 0, bytes) != 0)
		return nullptr; /* stays in the pool; freed with it */
	return ptr;
}

/*
 * Drains in-flight work first: nothing may still read a buffer that is about to be freed. A failed
 * drain is dropped here (destructor, load and state teardown); the growth paths that run while a
 * forward may be in flight call sync() themselves and propagate its result before freeing.
 */
void Inkling2HipBackend::free_pool(DevPool &pool)
{
	if (pool.ptrs.empty())
		return;
	(void)sync();
	for (void *p : pool.ptrs)
		rt_.free_device(p);
	pool.ptrs.clear();
}

/* Releases one allocation of `pool`; a pointer the pool does not own is never handed to hipFree. */
void Inkling2HipBackend::free_one(DevPool &pool, void *ptr)
{
	if (!ptr)
		return;
	const auto it = std::find(pool.ptrs.begin(), pool.ptrs.end(), ptr);
	if (it == pool.ptrs.end())
		return;
	(void)sync(); /* teardown-only drain: a failed one is dropped like in free_pool() */
	pool.ptrs.erase(it);
	rt_.free_device(ptr);
}

int Inkling2HipBackend::memcpy_async(void *dst, const void *src, size_t bytes, int kind) const
{
	if (bytes == 0u)
		return 0;
	if (kind == kHipMemcpyDeviceToDevice) {
		if (rt_.copy_d2d(dst, src, bytes, nullptr, nullptr) != 0)
			return -EIO;
		stream_dirty_ = true;
		return 0;
	}
	const HipRuntimeApi &api = rt_.api();
	void *const s = rt_.stream();
	int hrc = 0;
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
	} else {
		if (api.hipMemcpyAsync) {
			hrc = api.hipMemcpyAsync(dst, src, bytes, kind, s);
		} else if (kind == kHipMemcpyHostToDevice && api.hipMemcpyHtoDAsync) {
			hrc = api.hipMemcpyHtoDAsync(dst, src, bytes, s);
		} else if (kind == kHipMemcpyDeviceToHost && api.hipMemcpyDtoHAsync) {
			hrc = api.hipMemcpyDtoHAsync(dst, src, bytes, s);
		} else {
			return -ENOSYS;
		}
	}
	if (hrc != 0) {
		std::fprintf(stderr,
		             "Inkling2HipBackend: memcpyAsync(bytes=%zu, kind=%d) failed: %d\n",
		             bytes, kind, hrc);
		return -EIO;
	}
	stream_dirty_ = true;
	return 0;
}

int Inkling2HipBackend::memset_async(void *dst, int value, size_t bytes) const
{
	if (bytes == 0u)
		return 0;
	std::string merr;
	if (rt_.memset_async(dst, value, bytes, nullptr, &merr) != 0) {
		CINDER_LOG_ERROR(log_component(), "inkling2: %s", merr.c_str());
		return -EIO;
	}
	stream_dirty_ = true;
	return 0;
}

/*
 * Single device allocation in R9700 GDDR6, streamed H2D in <= 128 MiB synchronized chunks so
 * large expert weight planes stay within Apple's DART staging window. The host source can be
 * released as soon as this returns.
 */
int Inkling2HipBackend::upload_raw(DevPool &pool, const void *data, size_t bytes, void *&out_ptr)
{
	out_ptr = nullptr;
	if (!data || bytes == 0u)
		return -EINVAL;
	void *ptr = alloc_in(pool, bytes);
	if (!ptr)
		return -ENOMEM;
	const int rc = rt_.copy_h2d_chunked(ptr, data, bytes, nullptr, nullptr);
	if (rc != 0) {
		free_one(pool, ptr);
		return rc;
	}
	out_ptr = ptr;
	return 0;
}

int Inkling2HipBackend::launch_kernel(hipFunction_t fn, unsigned int gx, unsigned int gy,
                                      unsigned int gz, unsigned int bx, unsigned int by,
                                      unsigned int bz, unsigned int shared_bytes,
                                      void **params) const
{
	std::string lerr;
	const int rc =
		rt_.launch_kernel(fn, gx, gy, gz, bx, by, bz, shared_bytes, params, nullptr, &lerr);
	if (rc != 0) {
		CINDER_LOG_ERROR(log_component(), "inkling2: %s", lerr.c_str());
		return rc;
	}
	stream_dirty_ = true;
	return 0;
}

bool Inkling2HipBackend::is_cuda_symbol_missing(hipError_t hrc, hipFunction_t fn)
{
	if (hrc == 0 && !fn)
		return true;
	return hrc == -ENOENT || hrc == -EINVAL || hrc == -ENOTSUP || hrc == -EOPNOTSUPP ||
	       hrc == 1 || hrc == 500;
}

int Inkling2HipBackend::get_kernel(const char *name, hipFunction_t &out, bool optional)
{
	out = nullptr;
	const HipRuntimeApi &api = rt_.api();
	if (!rt_.ready() || !rt_.module() || !api.hipModuleGetFunction || !name || !name[0])
		return -EINVAL;
	const hipError_t hrc = api.hipModuleGetFunction(&out, rt_.module(), name);
	if (hrc != 0 || !out) {
		const bool missing = is_cuda_symbol_missing(hrc, out);
		out = nullptr;
		if (optional && spec_.kind == BackendKind::Cuda && missing)
			return -ENOTSUP;
		CINDER_LOG_ERROR(log_component(), "inkling2: %s('%s') failed: %d",
		                 spec_.kind == BackendKind::Cuda ? "cuModuleGetFunction"
		                                                 : "hipModuleGetFunction",
		                 name, hrc);
		if (hrc < 0 && hrc != -ENOTSUP)
			return hrc;
		return -EINVAL;
	}
	return 0;
}

int Inkling2HipBackend::get_kernel_thunk(void *ctx, const char *name, hipFunction_t &out)
{
	return static_cast<Inkling2HipBackend *>(ctx)->get_kernel(name, out, false);
}

int Inkling2HipBackend::get_optional_kernel_thunk(void *ctx, const char *name, hipFunction_t &out)
{
	return static_cast<Inkling2HipBackend *>(ctx)->get_kernel(name, out, true);
}

int Inkling2HipBackend::launch_kernel_thunk(void *ctx, hipFunction_t fn, unsigned int gx,
                                            unsigned int gy, unsigned int gz, unsigned int bx,
                                            unsigned int by, unsigned int bz,
                                            unsigned int shared_bytes, void **params)
{
	return static_cast<const Inkling2HipBackend *>(ctx)->launch_kernel(
		fn, gx, gy, gz, bx, by, bz, shared_bytes, params);
}

/*
 * Handler-owned device tables (ADR 0002 section 7: allocated in load_functions, freed by the handler's
 * reset()) live in registry_pool_, which load_model() / clear_model() never release.
 */
int Inkling2HipBackend::alloc_upload_thunk(void *ctx, const void *src, size_t nbytes,
                                           void *&out_dev)
{
	auto *self = static_cast<Inkling2HipBackend *>(ctx);
	return self->upload_raw(self->registry_pool_, src, nbytes, out_dev);
}

int Inkling2HipBackend::alloc_dev_thunk(void *ctx, size_t nbytes, void *&out_dev)
{
	auto *self = static_cast<Inkling2HipBackend *>(ctx);
	out_dev = self->alloc_in(self->registry_pool_, nbytes);
	return out_dev ? 0 : -ENOMEM;
}

void Inkling2HipBackend::free_dev_thunk(void *ctx, void *dev_ptr)
{
	auto *self = static_cast<Inkling2HipBackend *>(ctx);
	self->free_one(self->registry_pool_, dev_ptr);
}

HipQuantLaunchCtx Inkling2HipBackend::quant_launch_ctx() const
{
	HipQuantLaunchCtx lc{};
	lc.ctx = const_cast<Inkling2HipBackend *>(this);
	lc.dummy_buf = dummy_buf_;
	lc.matmul_path = matmul_path_;
	lc.launch_kernel = &Inkling2HipBackend::launch_kernel_thunk;
	return lc;
}

int Inkling2HipBackend::resolve_kernels()
{
	if (extra_ops_ && quant_registry_.register_ops(*extra_ops_, extra_state_) != 0)
		return -EINVAL;
	HipQuantDeviceOps dev_ops{};
	dev_ops.ctx = this;
	dev_ops.alloc_upload = &Inkling2HipBackend::alloc_upload_thunk;
	dev_ops.free_dev = &Inkling2HipBackend::free_dev_thunk;
	dev_ops.alloc_dev = &Inkling2HipBackend::alloc_dev_thunk;
	dev_ops.get_optional_fn = &Inkling2HipBackend::get_optional_kernel_thunk;
	const int qrc = quant_registry_.load_functions(this, &Inkling2HipBackend::get_kernel_thunk,
	                                               &dev_ops);
	if (qrc != 0)
		return qrc;

	struct KernelSpec {
		const char *name;
		hipFunction_t Inkling2HipBackend::*slot;
	};
	static const KernelSpec kSpecs[] = {
		{"ink2_rmsnorm", &Inkling2HipBackend::fn_rmsnorm_},
		{"ink2_mix", &Inkling2HipBackend::fn_mix_},
		{"ink2_copy_bank", &Inkling2HipBackend::fn_copy_bank_},
		{"ink2_ctrl_concat", &Inkling2HipBackend::fn_ctrl_concat_},
		{"ink2_ctrl_apply", &Inkling2HipBackend::fn_ctrl_apply_},
		{"ink2_conv", &Inkling2HipBackend::fn_conv_},
		{"ink2_qkrv_prep", &Inkling2HipBackend::fn_qkrv_prep_},
		{"ink2_qkrv_kv_commit", &Inkling2HipBackend::fn_qkrv_kv_commit_},
		{"ink2_attention", &Inkling2HipBackend::fn_attention_},
		{"ink2_kv_commit", &Inkling2HipBackend::fn_kv_commit_},
		{"ink2_residual_merge", &Inkling2HipBackend::fn_residual_merge_},
		{"ink2_router", &Inkling2HipBackend::fn_router_},
		{"ink2_softcap", &Inkling2HipBackend::fn_softcap_},
		{"moe_group_tokens", &Inkling2HipBackend::fn_moe_group_},
		{"moe_gather_sorted_x", &Inkling2HipBackend::fn_moe_gather_},
		{"moe_ungroup_weighted_reduce", &Inkling2HipBackend::fn_moe_ungroup_},
		{"pack_fp32_to_fp16", &Inkling2HipBackend::fn_pack_f16_},
		{"unpack_fp16_to_fp32", &Inkling2HipBackend::fn_unpack_f16_},
		{"add_fp16_to_fp32", &Inkling2HipBackend::fn_add_f16_},
		{"add_residual", &Inkling2HipBackend::fn_add_residual_},
		{"scope_steer_apply_row", &Inkling2HipBackend::fn_scope_steer_},
	};
	for (const auto &spec : kSpecs) {
		const int krc = get_kernel(spec.name, this->*(spec.slot));
		if (krc != 0)
			return krc;
	}
	return 0;
}

/*
 * The indirect decode kernels HIP Graph capture needs. They are optional: an HSACO built without
 * them runs decode eagerly, so a missing one is not an error.
 */
bool Inkling2HipBackend::resolve_graph_kernels()
{
	struct KernelSpec {
		const char *name;
		hipFunction_t Inkling2HipBackend::*slot;
	};
	static const KernelSpec kGraphSpecs[] = {
		{"ink2_qkrv_kv_commit_ind", &Inkling2HipBackend::fn_qkrv_kv_commit_ind_},
		{"ink2_attention_ind", &Inkling2HipBackend::fn_attention_ind_},
	};
	for (const auto &spec : kGraphSpecs) {
		hipFunction_t &fn = this->*(spec.slot);
		if (rt_.get_function(spec.name, &fn, nullptr) != 0 || !fn) {
			CINDER_LOG_WARN(log_component(),
			                "inkling2: code object has no '%s'; %s decode "
			                "capture disabled",
			                spec.name, spec_.graph_label);
			for (const auto &cleared : kGraphSpecs)
				this->*(cleared.slot) = nullptr;
			return false;
		}
	}
	return true;
}

} /* namespace inkling2_hip_detail */

std::unique_ptr<ComputeBackend> create_inkling2_hip_backend(const std::string &hip_lib_path,
                                                            const std::string &hsaco_path,
                                                            const HipQuantOps *extra_ops,
                                                            void *extra_state)
{
	auto backend = std::make_unique<inkling2_hip_detail::Inkling2HipBackend>();
	if (backend->init(hip_lib_path, hsaco_path, extra_ops, extra_state) != 0)
		return nullptr;
	return backend;
}

std::unique_ptr<ComputeBackend> create_inkling2_cuda_backend(const std::string &cuda_lib_path,
                                                             const std::string &cubin_path,
                                                             const HipQuantOps *extra_ops,
                                                             void *extra_state)
{
	auto backend = std::make_unique<inkling2_hip_detail::Inkling2HipBackend>(
		inkling2_hip_detail::cuda_runtime_spec());
	if (backend->init(cuda_lib_path, cubin_path, extra_ops, extra_state) != 0)
		return nullptr;
	return backend;
}

} /* namespace cinder */
