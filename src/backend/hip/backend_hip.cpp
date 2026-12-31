/*
 * Cinder: backend/hip/backend_hip.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "backend/common/backend.h"
#include "backend/common/backend_capabilities.h"
#include "backend/hip/backend_hip.h"
#include "backend/hip/hip_graph_cache.h"
#include "backend/hip/hip_runtime.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "backend/hip/sidecar_hip.h"
#include "base/log.h"
#include "core/engine_options.h"
#include "core/model_config.h"
#include "quant/quant_format.h"

#include <macrdna/metal.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>

namespace cinder::hip_internal
{

const GpuRuntimeSpec &hip_runtime_spec()
{
	static const GpuRuntimeSpec kSpec{
		BackendKind::Hip, GpuRuntimeFlavor::Hip, kSnapMagicHip,
		"HipBackend",     "HIP Graph",           &hip_graph_disabled_by_env,
	};
	return kSpec;
}

const GpuRuntimeSpec &cuda_runtime_spec()
{
	static const GpuRuntimeSpec kSpec{
		BackendKind::Cuda, GpuRuntimeFlavor::Cuda, kSnapMagicCuda,
		"CudaBackend",     "CUDA Graph",           &cuda_graph_disabled_by_env,
	};
	return kSpec;
}
HipBackend::HipBackend(const GpuRuntimeSpec &spec) : HipBackendData(spec)
{
	sidecar_host_ = make_hip_sidecar_drafter_host(rt_, quant_registry_, make_sidecar_bridge());
}
HipBackend::~HipBackend()
{
	if (rt_.ready()) {
		(void)bind_thread();
		if (sync() != 0)
			(void)rt_.sync_stream();

		clear_state();
		clear_scratch();
		clear_weights();
		free_dev(dummy_buf_);
		free_dev(batch_slots_buf_);
		free_dev(batch_positions_buf_);
		free_multimodal_buffers();
		free_dev(d_step_args_);
		quant_registry_.reset();
	}
	sidecar_host_.reset();
	hip_ = nullptr;
	rt_.shutdown();
}
int HipBackend::init(const std::string &lib_path, const std::string &code_path,
                     const HipQuantOps *extra_ops, void *extra_state)
{
	extra_ops_ = extra_ops;
	extra_state_ = extra_state;

	HipRuntimeConfig rcfg{};
	rcfg.flavor = spec_.flavor;
	rcfg.lib_path = lib_path;
	rcfg.module_path = code_path;
	rcfg.device_id = 0;
	rcfg.require_memset = true;
	rcfg.require_host_alloc = (spec_.flavor == GpuRuntimeFlavor::Hip);
	rcfg.load_module = true;

	std::string rerr;
	const int rrc = rt_.init(rcfg, &rerr);
	if (rrc != 0) {
		if (!rerr.empty())
			CINDER_LOG_ERROR(log_component(), "%s", rerr.c_str());
		return rrc;
	}
	hip_ = &rt_.api();

	if (spec_.kind == BackendKind::Hip) {
		hip_alloc_fns_.host_malloc = hip_->hipHostMalloc;
		hip_alloc_fns_.host_get_device_pointer = hip_->hipHostGetDevicePointer;
		hip_alloc_fns_.host_free = hip_->hipHostFree;
	}

	int rc = resolve_kernels();
	if (rc != 0)
		return rc;

	/* The DFlash2 drafter kernels are optional: an HSACO without them only loses the DFlash2 drafter. */
	resolve_dflash2_kernels();
	rc = resolve_encoder_kernels();
	if (rc != 0)
		return rc;
	rc = resolve_hybrid_kernels();
	if (rc != 0)
		return rc;

	dummy_buf_ = alloc_zero_dev(16u);
	batch_slots_buf_ =
		alloc_zero_dev(static_cast<size_t>(kMaxVerifyBatchItems) * sizeof(uint32_t));
	batch_positions_buf_ =
		alloc_zero_dev(static_cast<size_t>(kMaxVerifyBatchItems) * sizeof(uint32_t));
	if (!dummy_buf_ || !batch_slots_buf_ || !batch_positions_buf_)
		return -ENOMEM;

	/*
	 * Graph decode capture is optional: a runtime or code object without it, or a failed buffer,
	 * just leaves decode eager. The DecodeStepArgs buffer stays the last allocation of creation.
	 */
	if (!spec_.graph_disabled_by_env() && hip_->graph.available() && resolve_graph_kernels()) {
		d_step_args_ = alloc_zero_dev(kDecodeStepArgsBufferBytes);
		if (d_step_args_) {
			graph_cache_.init(hip_->graph);
			graph_ready_ = true;
		}
	}

	return 0;
}
BackendKind HipBackend::kind() const
{
	return spec_.kind;
}
std::string HipBackend::device_name() const
{
	return rt_.device_name();
}
ScopeCapability *HipBackend::scope_capability()
{
	return this;
}
LoraCapability *HipBackend::lora_capability()
{
	return this;
}
MoeCacheCapability *HipBackend::moe_cache_capability()
{
	return this;
}
const MoeCacheCapability *HipBackend::moe_cache_capability() const
{
	return this;
}
uint64_t HipBackend::total_vram_bytes() const
{
	return rt_.total_vram_bytes();
}
/*
 * Smallest per-layer bound of the quantized handlers' fixed grouped-MoE scratch, in tokens: above it a
 * layer's grouped launch returns -ENOTSUP and that layer runs token by token (HipQuantOps::max_grouped_moe_rows).
 */
uint32_t HipBackend::max_grouped_moe_prefill_tokens() const
{
	if (!moe_group_scratch_wanted())
		return 0u;
	uint32_t rows = 0u;
	auto bound = [&](const HipLayerWeights &lw) {
		if (!moe_layer_supports_grouped(lw))
			return;
		const HipExpertWeight &gate_w =
			lw.moe_fused_gate_up ? lw.ffn_gate_up_exps : lw.ffn_gate_exps;
		const HipExpertWeight &up_w =
			lw.moe_fused_gate_up ? lw.ffn_gate_up_exps : lw.ffn_up_exps;
		const uint32_t r = quant_registry_.max_grouped_moe_rows(
			gate_w, up_w, lw.moe_fused_gate_up, lw.ffn_down_exps, cfg_.d_model,
			cfg_.d_ff_expert);
		if (r != 0u)
			rows = (rows == 0u) ? r : std::min(rows, r);
	};
	for (const auto &layer : layers_)
		bound(layer);
	if (mtp_.loaded)
		bound(mtp_.layer);
	return (rows == 0u)
	               ? 0u
	               : std::max<uint32_t>(1u, rows / std::max<uint32_t>(1u, cfg_.n_experts_used));
}
/*
 * HIP has no Metal 4 MPP path: Auto, Scalar and Wmma are accepted (Auto resolves to the RDNA 4
 * matrix cores), Mpp fails fast.
 */
int HipBackend::set_matmul_path(MatmulPath path)
{
	if (path == MatmulPath::Mpp)
		return -ENOTSUP;
	invalidate_graphs(); /* captured launches froze the kernel family */
	matmul_path_ = path;
	return 0;
}
MatmulPath HipBackend::active_matmul_path() const
{
	return (matmul_path_ == MatmulPath::Auto) ? MatmulPath::Wmma : matmul_path_;
}
/*
 * HIP Graph decode capture for this backend only (EngineOptions::enable_hip_graph); CINDER_NO_HIP_GRAPH=1 when
 * the backend was created takes it away for good. Switching it off destroys every recorded graph and keeps
 * decode on the eager launches.
 */
void HipBackend::set_hip_graph_enabled(bool enabled)
{
	if (enabled == graph_requested_)
		return;
	graph_requested_ = enabled;
	if (!enabled)
		invalidate_graphs();
}
void HipBackend::set_head_screen_mode(HeadScreenMode mode)
{
	head_screen_mode_ = mode;
}
void HipBackend::set_fast_prefill(uint32_t min_tokens)
{
	/* Handlers take the INT8 kernels only from `min_tokens` token rows up (above any verify or batched-decode
	 * width, chosen by the scheduler); 0 keeps FP16. */
	fast_prefill_min_tokens_ = min_tokens;
}
const struct macrdna_metal_hip_fns *HipBackend::hip_alloc_fns() const
{
	return (spec_.kind == BackendKind::Hip && hip_) ? &hip_alloc_fns_ : nullptr;
}
int HipBackend::bind_thread()
{
	std::string err;
	const int rc = rt_.bind_current_thread(&err);
	if (rc != 0 && !err.empty())
		CINDER_LOG_ERROR(log_component(), "%s", err.c_str());
	return rc;
}
int HipBackend::sync()
{
	return sync_impl();
}
void HipBackend::clear_stream_pending_flags() const
{
	stream_dirty_ = false;
	token_ids_pending_ = false;
	type_ids_pending_ = false;
	batch_meta_pending_ = false;
	block_table_pending_ = false;
	step_args_pending_ = false;
	steer_pending_ = false;
	gemma4_ple_pending_ = false;
}
/* const so the clamped-SwiGLU expert path (run_moe_limited_experts) can drain the stream in the middle of a layer. */
int HipBackend::sync_impl() const
{
	if (!rt_.ready())
		return -ENODEV;
	if (!stream_dirty_)
		return 0;
	std::string err;
	const int rc = rt_.sync_stream(nullptr, &err);
	if (rc != 0) {
		if (!err.empty())
			CINDER_LOG_ERROR(log_component(), "%s", err.c_str());
		return rc;
	}
	clear_stream_pending_flags();
	return 0;
}
const char *HipBackend::log_component() const
{
	return spec_.kind == BackendKind::Cuda ? "cuda" : "hip";
}

} /* namespace cinder::hip_internal */

namespace cinder
{

int derive_hip_empty_expert_slice(const HipQuantRegistry &quant_registry, const TensorView &tv,
                                  uint32_t exp_start, uint32_t exp_end, HipExpertWeight &out)
{
	if (tv.ndims < 3u || tv.dims[0] == 0u || tv.dims[1] == 0u ||
	    tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
	    tv.dims[1] > std::numeric_limits<uint32_t>::max() ||
	    tv.dims[2] > std::numeric_limits<uint32_t>::max() || exp_start > exp_end ||
	    exp_end > tv.dims[2] || exp_start != exp_end)
		return -EINVAL;

	const WeightBundle meta = weight_bundle_from_tensor_view(tv);
	const int rc = quant_registry.validate_bundle(meta, static_cast<uint32_t>(tv.dims[0]),
	                                              static_cast<uint32_t>(tv.dims[1]), true);
	if (rc != 0)
		return rc;
	if (meta.n_planes == 0u || meta.n_planes > kMaxWeightPlanes)
		return -EINVAL;

	HipExpertWeight tmp{};
	tmp.format = meta.format;
	tmp.type = (meta.ggml_type != GgmlType::Unknown) ? meta.ggml_type : tv.type;
	tmp.n_planes = meta.n_planes;
	tmp.bits = meta.bits;
	tmp.group_size = meta.group_size;
	tmp.format_flags = meta.format_flags;
	tmp.format_meta[0] = meta.format_meta[0];
	tmp.format_meta[1] = meta.format_meta[1];
	tmp.K = static_cast<uint32_t>(tv.dims[0]);
	tmp.R = static_cast<uint32_t>(tv.dims[1]);
	tmp.n_local = 0u;
	for (uint32_t p = 0u; p < meta.n_planes; p++) {
		uint64_t derived_stride = meta.planes[p].expert_stride;
		size_t dummy_off = 0u, dummy_len = 0u;
		if (weight_plane_expert_slice_span(meta.planes[p], tv.dims[1], exp_start, 0u,
		                                   derived_stride, dummy_off, dummy_len) != 0)
			return -EINVAL;
		tmp.plane_dtypes[p] = meta.planes[p].dtype;
		tmp.plane_layouts[p] = meta.planes[p].layout;
		tmp.row_bytes[p] = meta.planes[p].row_bytes;
		tmp.tile_r[p] = meta.planes[p].tile_r;
		tmp.tile_k[p] = meta.planes[p].tile_k;
		tmp.expert_stride[p] = derived_stride;
	}
	out = tmp;
	return 0;
}

int derive_hip_empty_expert_slice(const TensorView &tv, uint32_t exp_start, uint32_t exp_end,
                                  HipExpertWeight &out)
{
	HipQuantRegistry quant_registry;
	return derive_hip_empty_expert_slice(quant_registry, tv, exp_start, exp_end, out);
}

std::unique_ptr<ComputeBackend> create_hip_backend(const std::string &hip_lib_path,
						   const std::string &hsaco_path,
						   const HipQuantOps *extra_ops,
						   void *extra_state)
{
	auto backend = std::make_unique<hip_internal::HipBackend>();
	if (backend->init(hip_lib_path, hsaco_path, extra_ops, extra_state) != 0)
		return nullptr;
	return backend;
}

std::unique_ptr<ComputeBackend> create_cuda_backend(const std::string &cuda_lib_path,
						    const std::string &cubin_path,
						    const HipQuantOps *extra_ops,
						    void *extra_state)
{
	auto backend =
		std::make_unique<hip_internal::HipBackend>(hip_internal::cuda_runtime_spec());
	if (backend->init(cuda_lib_path, cubin_path, extra_ops, extra_state) != 0)
		return nullptr;
	return backend;
}

bool probe_hip_device_vram(const std::string &hip_lib_path,
			   uint64_t &out_total_bytes,
			   uint64_t &out_free_bytes)
{
	out_total_bytes = 0u;
	out_free_bytes  = 0u;
	HipRuntimeConfig rcfg{};
	rcfg.flavor = GpuRuntimeFlavor::Hip;
	rcfg.lib_path = hip_lib_path;
	rcfg.load_module = false;
	if (HipRuntime::probe_device_vram(rcfg, out_free_bytes, out_total_bytes, nullptr,
	                                  nullptr) != 0) {
		out_total_bytes = 0u;
		out_free_bytes = 0u;
		return false;
	}
	return true;
}

} /* namespace cinder */
