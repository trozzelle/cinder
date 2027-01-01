/*
 * Cinder: engine/hip_quant_ops.h
 *
 * Multi-plane HIP weight descriptors (HipWeight, HipExpertWeight),
 * per-format HIP quantization vtable (HipQuantOps), and HipQuantRegistry
 * owning all quant hipFunction_t handles for WeightFormat::GgmlBlock,
 * WeightFormat::MlxAffine (native zero-copy 3-plane),
 * WeightFormat::Fp8Block2D (native zero-copy 2-plane FP8 E4M3FN),
 * WeightFormat::Exl3, WeightFormat::Fp4, WeightFormat::Fitq, and WeightFormat::AwqGptq.
 */
#ifndef CINDER_ENGINE_HIP_QUANT_OPS_H
#define CINDER_ENGINE_HIP_QUANT_OPS_H

#include "backend/common/backend.h"
#include "core/model_config.h"

#include <cstdint>
#include <memory>
#include <type_traits>

namespace cinder {

/* Minimal dynamic HIP 7 handle typedefs (zero compile-time ROCm header dependency) */
using hipError_t    = int;
using hipModule_t   = void *;
using hipFunction_t = void *;
using hipStream_t   = void *;
using hipEvent_t    = void *;

struct HipWeight {
	WeightFormat format                          = WeightFormat::GgmlBlock;
	GgmlType     type                            = GgmlType::Unknown;
	uint32_t     n_planes                        = 0u;
	uint32_t     bits                            = 0u;
	uint32_t     group_size                      = 0u;
	uint32_t     format_flags                    = 0u;
	uint64_t     format_meta[2]                  = {0u, 0u};
	PlaneDtype   plane_dtypes[kMaxWeightPlanes]  = {};
	PlaneLayout  plane_layouts[kMaxWeightPlanes] = {};
	void        *bufs[kMaxWeightPlanes]          = {};
	uint32_t     row_bytes[kMaxWeightPlanes]     = {};
	size_t       plane_bytes[kMaxWeightPlanes]   = {};
	uint16_t     tile_r[kMaxWeightPlanes]        = {};
	uint16_t     tile_k[kMaxWeightPlanes]        = {};
	uint16_t     tile_row_phase[kMaxWeightPlanes]= {};
	uint32_t     K                               = 0u;
	uint32_t     R                               = 0u;

	bool valid() const
	{
		if (n_planes == 0u || n_planes > kMaxWeightPlanes)
			return false;
		for (uint32_t p = 0u; p < n_planes; p++) {
			if (!bufs[p])
				return false;
		}
		return true;
	}
};

struct HipExpertWeight {
	WeightFormat format                          = WeightFormat::GgmlBlock;
	GgmlType     type                            = GgmlType::Unknown;
	uint32_t     n_planes                        = 0u;
	uint32_t     bits                            = 0u;
	uint32_t     group_size                      = 0u;
	uint32_t     format_flags                    = 0u;
	uint64_t     format_meta[2]                  = {0u, 0u};
	PlaneDtype   plane_dtypes[kMaxWeightPlanes]  = {};
	PlaneLayout  plane_layouts[kMaxWeightPlanes] = {};
	void        *bufs[kMaxWeightPlanes]          = {};
	uint32_t     row_bytes[kMaxWeightPlanes]     = {};
	size_t       plane_bytes[kMaxWeightPlanes]   = {};
	uint16_t     tile_r[kMaxWeightPlanes]        = {};
	uint16_t     tile_k[kMaxWeightPlanes]        = {};
	uint64_t     expert_stride[kMaxWeightPlanes] = {};
	uint32_t     K                               = 0u;
	uint32_t     R                               = 0u;
	uint32_t     n_local                         = 0u;

	bool valid() const
	{
		if (n_planes == 0u || n_planes > kMaxWeightPlanes)
			return false;
		for (uint32_t p = 0u; p < n_planes; p++) {
			if (!bufs[p])
				return false;
		}
		return true;
	}
};

struct HipQuantDeviceOps {
	void *ctx = nullptr;
	int  (*alloc_upload)(void *ctx, const void *src, size_t nbytes, void *&out_dev) = nullptr;
	void (*free_dev)(void *ctx, void *dev_ptr)                                      = nullptr;
	/* Optional uninitialized device allocation (avoids host zero buffer + H2D copy). */
	int  (*alloc_dev)(void *ctx, size_t nbytes, void *&out_dev)                     = nullptr;
	int  (*get_optional_fn)(void *ctx, const char *name, hipFunction_t &out)        = nullptr;
};

/*
 * Device-local VRAM L3-pinned deterministic fixed-point int32/int64 MoE combine context.
 * INVARIANT (Thunderbolt 5 no-PCIe-atomics): every buffer pointer here MUST be allocated via
 * device-local hipMalloc VRAM (never host-mapped DART/GTT memory), attested by is_device_local_vram.
 */
struct HipMoeL3AccCtx {
	void    *acc_i32              = nullptr; /* [n_tokens, d_model] int32_t in device-local VRAM */
	void    *ovf_log              = nullptr; /* [kMoeOvfCap] MoeOvfEntry in device-local VRAM */
	void    *ovf_count            = nullptr; /* [1] uint32_t in device-local VRAM */
	void    *sorted_tok_idx       = nullptr; /* [n_slots] uint32_t */
	void    *sorted_weights       = nullptr; /* [n_slots] float */
	uint32_t n_tokens             = 0u;
	uint32_t top_k                = 0u;
	bool     is_device_local_vram = false;
};

struct HipQuantLaunchCtx {
	void *ctx              = nullptr;
	void *dummy_buf        = nullptr;
	MatmulPath matmul_path = MatmulPath::Auto;
	/*
	 * EngineOptions::fast_prefill: matrix-core handlers stage activations as per-32 INT8 (lossy) for forwards of at
	 * least this many token rows (see hip_fast_prefill_a8; the scheduler sets it above its widest verify pass and at
	 * least kFastPrefillMinTokens). 0 keeps FP16 activation staging, the exact default.
	 */
	uint32_t fast_prefill_min_tokens = 0u;
	/*
	 * Token rows of the forward a grouped-MoE launch belongs to. The grouped launchers only see routed rows
	 * (tokens * top_k), so the backend states the forward's token count here for the fast-prefill gate. 0 = unset.
	 */
	uint32_t forward_tokens = 0u;
	/* Optional L3-pinned device-local VRAM atomic combine target for grouped MoE down (M <= 32). */
	const HipMoeL3AccCtx *moe_l3_acc          = nullptr;
	bool                 *moe_l3_acc_consumed = nullptr;
	int (*launch_kernel)(void *ctx,
			     hipFunction_t fn,
			     unsigned int gx, unsigned int gy, unsigned int gz,
			     unsigned int bx, unsigned int by, unsigned int bz,
			     unsigned int shared_bytes,
			     void **params) = nullptr;

	template <typename... Args>
	int launch3d(hipFunction_t fn, unsigned int gx, unsigned int gy, unsigned int gz,
	             unsigned int bx, unsigned int by, unsigned int bz, unsigned int shared_bytes,
	             Args... args) const
	{
		if constexpr (sizeof...(Args) == 0) {
			return launch_kernel(ctx, fn, gx, gy, gz, bx, by, bz, shared_bytes,
			                     nullptr);
		} else {
			static_assert((std::is_trivially_copyable_v<std::remove_cv_t<Args>> && ...),
			              "HIP kernel arguments must be trivially copyable");
			static_assert((!std::is_null_pointer_v<std::remove_cv_t<Args>> && ...),
			              "HIP kernel arguments must not be std::nullptr_t");
			void *params[] = {const_cast<void *>(static_cast<const void *>(&args))...};
			return launch_kernel(ctx, fn, gx, gy, gz, bx, by, bz, shared_bytes, params);
		}
	}

	template <typename... Args>
	int launch(hipFunction_t fn, unsigned int gx, unsigned int gy, unsigned int bx,
	           unsigned int shared_bytes, Args... args) const
	{
		return launch3d(fn, gx, gy, 1u, bx, 1u, 1u, shared_bytes, args...);
	}
};

/* True when a forward of `tokens` rows takes the lossy INT8-activation (`_a8`) kernels. */
inline bool hip_fast_prefill_a8(const HipQuantLaunchCtx &lc, uint32_t tokens)
{
	return lc.fast_prefill_min_tokens != 0u && tokens >= lc.fast_prefill_min_tokens;
}

using HipQuantGetFn = int (*)(void *loader_ctx, const char *name, hipFunction_t &out);

struct HipQuantOps {
	WeightFormat format = WeightFormat::Unknown;
	const char  *name   = nullptr;

	int  (*load_functions)(void *state, void *loader_ctx, HipQuantGetFn get_fn,
			       const HipQuantDeviceOps *dev_ops) = nullptr;
	void (*reset)(void *state, const HipQuantDeviceOps *dev_ops) = nullptr;
	int  (*validate_bundle)(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert) = nullptr;

	int (*launch_embed)(const void *state,
			    const HipQuantLaunchCtx &lc,
			    const HipWeight &emb,
			    void *token_ids_buf,
			    void *out_ptr,
			    uint32_t n_tokens,
			    uint32_t d_model,
			    int32_t single_tok_id) = nullptr;

	int (*launch_matmul)(const void *state,
			     const HipQuantLaunchCtx &lc,
			     void *x,
			     uint32_t n_tokens,
			     const HipWeight &w,
			     void *bias,
			     void *y) = nullptr;

	int (*launch_moe_gate_up)(const void *state,
				  const HipQuantLaunchCtx &lc,
				  void *x,
				  const HipExpertWeight &gate,
				  const HipExpertWeight &up,
				  bool fused_gate_up,
				  void *expert_ids,
				  void *moe_act,
				  uint32_t n_tokens,
				  uint32_t d_model,
				  uint32_t d_ff_exp,
				  uint32_t top_k,
				  uint32_t exp_start,
				  uint32_t exp_end) = nullptr;

	int (*launch_moe_down)(const void *state,
			       const HipQuantLaunchCtx &lc,
			       void *moe_act,
			       const HipExpertWeight &down,
			       void *expert_ids,
			       void *expert_weights,
			       void *out,
			       uint32_t n_tokens,
			       uint32_t d_model,
			       uint32_t d_ff_exp,
			       uint32_t top_k,
			       uint32_t exp_start,
			       uint32_t exp_end) = nullptr;

	/*
	 * Optional token-grouped MoE prefill handlers (nullable; the registry returns
	 * -ENOTSUP when a slot is null). sorted_* buffers hold rows grouped by local
	 * expert; tile_map holds MoeGroupTileDesc entries and tile_count_buf the
	 * device-side tile count produced by moe_group_tokens (max_tiles bounds the grid).
	 */
	int (*launch_moe_grouped_gate_up)(const void *state,
					  const HipQuantLaunchCtx &lc,
					  void *sorted_x,
					  const HipExpertWeight &gate,
					  const HipExpertWeight &up,
					  bool fused_gate_up,
					  void *tile_map,
					  void *tile_count_buf,
					  void *sorted_act,
					  uint32_t max_tiles,
					  uint32_t d_model,
					  uint32_t d_ff_exp,
					  uint32_t max_sorted_rows) = nullptr;

	int (*launch_moe_grouped_down)(const void *state,
				       const HipQuantLaunchCtx &lc,
				       void *sorted_act,
				       const HipExpertWeight &down,
				       void *tile_map,
				       void *tile_count_buf,
				       void *sorted_out,
				       uint32_t max_tiles,
				       uint32_t d_ff_exp,
				       uint32_t d_model,
				       uint32_t max_sorted_rows) = nullptr;

	/*
	 * Optional per-layer veto for the grouped path (nullable). Called only after the
	 * generic format checks pass; return false when this layer's expert weights or
	 * active sorted row count cannot be served by the grouped handlers.
	 */
	bool (*supports_grouped_moe_layer)(const void *state,
					   const HipExpertWeight &gate,
					   const HipExpertWeight &up,
					   bool fused_gate_up,
					   const HipExpertWeight &down,
					   uint32_t max_sorted_rows) = nullptr;

	/*
	 * Optional Inkling 2 SiTU gate+up entry (nullable; the registry returns -ENOTSUP when null).
	 * `gate_up` is the fused [2 * d_ff_exp, d_model] expert stack (gate rows, then up rows, per
	 * expert). act[tk][r] = situ(scale[e] * gate_r . x, scale[e] * up_r . x) with
	 *   situ(g, u) = beta * tanh(g / beta) * sigmoid(g) * (linear_beta * tanh(u / linear_beta))
	 * for tk = token * top_k + slot and e = expert_ids[tk] in [exp_start, exp_end).
	 * `expert_scale` is a device float[n_experts] indexed by the global expert id.
	 */
	int (*launch_moe_gate_up_situ)(const void *state,
				       const HipQuantLaunchCtx &lc,
				       void *x,
				       const HipExpertWeight &gate_up,
				       void *expert_ids,
				       void *expert_scale,
				       void *moe_act,
				       uint32_t n_tokens,
				       uint32_t d_model,
				       uint32_t d_ff_exp,
				       uint32_t top_k,
				       uint32_t exp_start,
				       uint32_t exp_end,
				       float beta,
				       float linear_beta) = nullptr;

	/*
	 * Optional token-grouped Inkling 2 SiTU gate+up entry (nullable; the registry returns
	 * -ENOTSUP when null). sorted_x holds rows grouped by local expert; tile_map holds
	 * MoeGroupTileDesc entries and tile_count_buf the device-side tile count produced by
	 * moe_group_tokens (max_tiles bounds the grid). expert_scale holds one FP32 output scale
	 * per expert indexed by global expert id (exp_start + tile.local_exp).
	 */
	int (*launch_moe_grouped_gate_up_situ)(const void *state,
					       const HipQuantLaunchCtx &lc,
					       void *sorted_x,
					       const HipExpertWeight &gate_up,
					       void *expert_scale,
					       void *tile_map,
					       void *tile_count_buf,
					       void *sorted_act,
					       uint32_t max_tiles,
					       uint32_t d_model,
					       uint32_t d_ff_exp,
					       uint32_t exp_start,
					       float beta,
					       float linear_beta) = nullptr;

	/*
	 * Optional per-layer veto for the grouped SiTU MoE path (nullable). Called only after
	 * format checks pass; return false when this layer's expert weights cannot be served by
	 * launch_moe_grouped_gate_up_situ / launch_moe_grouped_down.
	 */
	bool (*supports_grouped_moe_situ_layer)(const void *state,
						const HipExpertWeight &gate_up,
						const HipExpertWeight &down) = nullptr;

	/*
	 * Optional bound (nullable) on the sorted MoE rows (n_tokens * top_k) one grouped gate/up + down launch
	 * pair serves for this layer inside the handler's fixed scratch; a larger launch returns -ENOTSUP and
	 * the layer runs per token. 0 = unbounded. Called only for layers supports_grouped_moe_layer accepted.
	 */
	uint32_t (*max_grouped_moe_rows)(const void *state,
					 const HipExpertWeight &gate,
					 const HipExpertWeight &up,
					 bool fused_gate_up,
					 const HipExpertWeight &down,
					 uint32_t d_model,
					 uint32_t d_ff_exp) = nullptr;

	/*
	 * Optional lazy per-format device resource preparation (nullable). Called once
	 * a model actually loads weights of this format so non-matching models never
	 * reserve format-private device scratch or issue TB5 uploads at backend init.
	 */
	int (*prepare_format)(void *state, const HipQuantDeviceOps *dev_ops) = nullptr;

	/* Optional sparse-block matmul: evaluates only 128-row blocks where
	 * (use_ids ? block == block_ids[m, idx] for some idx < block_counts[m]
	 *          : block_flags[m * n_blocks + block] != 0)
	 * and writes exact FP32 logits to y. Optional: may be nullptr for formats
	 * that do not implement block-sparse evaluation. */
	int (*launch_matmul_blocks)(const void *state,
				    const HipQuantLaunchCtx &lc,
				    void *x,
				    uint32_t n_tokens,
				    const HipWeight &w,
				    void *y,
				    uint32_t y_stride_floats,
				    uint32_t n_blocks,
				    const void *block_flags,
				    const void *block_ids,
				    const void *block_counts,
				    uint32_t max_hot_blocks,
				    bool use_ids) = nullptr;

	/*
	 * Optional fused dense gate + up + SwiGLU projection (nullable; returns -ENOTSUP when null or
	 * ineligible for the current route). Computes out[t, r] = silu((x @ gate^T)[t, r]) * (x @ up^T)[t, r].
	 */
	int (*launch_gate_up_swiglu)(const void *state,
				     const HipQuantLaunchCtx &lc,
				     void *x,
				     uint32_t n_tokens,
				     const HipWeight &gate,
				     const HipWeight &up,
				     void *out) = nullptr;

	/*
	 * Optional fine-grained embedding admission predicate (nullable). When non-null,
	 * HipQuantRegistry::supports_embed() calls it after confirming launch_embed != nullptr;
	 * when null, supports_embed() returns (launch_embed != nullptr).
	 */
	bool (*supports_embed)(const void *state, const HipWeight &w) = nullptr;
};

class HipQuantRegistry {
public:
	HipQuantRegistry();
	~HipQuantRegistry();

	HipQuantRegistry(const HipQuantRegistry &) = delete;
	HipQuantRegistry &operator=(const HipQuantRegistry &) = delete;

	int  register_ops(const HipQuantOps &ops, void *state);

	int  load_functions(void *loader_ctx, HipQuantGetFn get_fn,
			    const HipQuantDeviceOps *dev_ops = nullptr);
	int  prepare_format(WeightFormat fmt);
	void reset();

	const HipQuantOps *find(WeightFormat fmt) const;
	int validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert) const;
	bool supports_embed(const HipWeight &w) const;
	bool supports_embed_bundle(const WeightBundle &wb, uint32_t K, uint32_t R) const;
	bool supports_grouped_moe(WeightFormat fmt) const;
	/* True when gate/up/down share one grouped-capable format and the format accepts this layer. */
	bool supports_grouped_moe_layer(const HipExpertWeight &gate,
					const HipExpertWeight &up,
					bool fused_gate_up,
					const HipExpertWeight &down,
					uint32_t max_sorted_rows = 0u) const;
	/* Sorted-row bound of one grouped launch pair for this layer (HipQuantOps::max_grouped_moe_rows); 0 = unbounded. */
	uint32_t max_grouped_moe_rows(const HipExpertWeight &gate,
				      const HipExpertWeight &up,
				      bool fused_gate_up,
				      const HipExpertWeight &down,
				      uint32_t d_model,
				      uint32_t d_ff_exp) const;
	bool supports_grouped_moe_situ(WeightFormat fmt) const;
	bool supports_grouped_moe_situ_layer(const HipExpertWeight &gate_up,
					     const HipExpertWeight &down) const;

	int launch_embed(const HipQuantLaunchCtx &lc,
			 const HipWeight &emb,
			 void *token_ids_buf,
			 void *out_ptr,
			 uint32_t n_tokens,
			 uint32_t d_model,
			 int32_t single_tok_id) const;

	int launch_matmul(const HipQuantLaunchCtx &lc,
			  void *x,
			  uint32_t n_tokens,
			  const HipWeight &w,
			  void *bias,
			  void *y) const;
	int launch_gate_up_swiglu(const HipQuantLaunchCtx &lc,
				  void *x,
				  uint32_t n_tokens,
				  const HipWeight &gate,
				  const HipWeight &up,
				  void *out) const;
	bool supports_matmul_blocks(WeightFormat fmt) const;
	int launch_matmul_blocks(const HipQuantLaunchCtx &lc,
				 void *x,
				 uint32_t n_tokens,
				 const HipWeight &w,
				 void *y,
				 uint32_t y_stride_floats,
				 uint32_t n_blocks,
				 const void *block_flags,
				 const void *block_ids,
				 const void *block_counts,
				 uint32_t max_hot_blocks,
				 bool use_ids) const;

	int launch_moe_gate_up(const HipQuantLaunchCtx &lc,
			       void *x,
			       const HipExpertWeight &gate,
			       const HipExpertWeight &up,
			       bool fused_gate_up,
			       void *expert_ids,
			       void *moe_act,
			       uint32_t n_tokens,
			       uint32_t d_model,
			       uint32_t d_ff_exp,
			       uint32_t top_k,
			       uint32_t exp_start,
			       uint32_t exp_end) const;

	int launch_moe_down(const HipQuantLaunchCtx &lc,
			    void *moe_act,
			    const HipExpertWeight &down,
			    void *expert_ids,
			    void *expert_weights,
			    void *out,
			    uint32_t n_tokens,
			    uint32_t d_model,
			    uint32_t d_ff_exp,
			    uint32_t top_k,
			    uint32_t exp_start,
			    uint32_t exp_end) const;

	int launch_moe_grouped_gate_up(const HipQuantLaunchCtx &lc,
				       void *sorted_x,
				       const HipExpertWeight &gate,
				       const HipExpertWeight &up,
				       bool fused_gate_up,
				       void *tile_map,
				       void *tile_count_buf,
				       void *sorted_act,
				       uint32_t max_tiles,
				       uint32_t d_model,
				       uint32_t d_ff_exp,
				       uint32_t max_sorted_rows = 0u) const;

	int launch_moe_grouped_down(const HipQuantLaunchCtx &lc,
				    void *sorted_act,
				    const HipExpertWeight &down,
				    void *tile_map,
				    void *tile_count_buf,
				    void *sorted_out,
				    uint32_t max_tiles,
				    uint32_t d_ff_exp,
				    uint32_t d_model,
				    uint32_t max_sorted_rows = 0u) const;

	/* Fused SiTU gate+up (Inkling 2); -ENOTSUP when the expert format has no handler. */
	int launch_moe_gate_up_situ(const HipQuantLaunchCtx &lc,
				    void *x,
				    const HipExpertWeight &gate_up,
				    void *expert_ids,
				    void *expert_scale,
				    void *moe_act,
				    uint32_t n_tokens,
				    uint32_t d_model,
				    uint32_t d_ff_exp,
				    uint32_t top_k,
				    uint32_t exp_start,
				    uint32_t exp_end,
				    float beta,
				    float linear_beta) const;

	/* Token-grouped SiTU gate+up (Inkling 2); -ENOTSUP when the expert format has no handler. */
	int launch_moe_grouped_gate_up_situ(const HipQuantLaunchCtx &lc,
					    void *sorted_x,
					    const HipExpertWeight &gate_up,
					    void *expert_scale,
					    void *tile_map,
					    void *tile_count_buf,
					    void *sorted_act,
					    uint32_t max_tiles,
					    uint32_t d_model,
					    uint32_t d_ff_exp,
					    uint32_t exp_start,
					    float beta,
					    float linear_beta) const;

private:
	struct Impl;
	std::unique_ptr<Impl> impl_;
};

inline WeightBundle make_sliced_weight_bundle(const WeightBundle &wb,
					      const size_t (&offs)[kMaxWeightPlanes],
					      const size_t (&bytes)[kMaxWeightPlanes],
					      const uint16_t (&phases)[kMaxWeightPlanes])
{
	WeightBundle out = wb;
	for (uint32_t p = 0u; p < wb.n_planes && p < kMaxWeightPlanes; p++) {
		out.planes[p].data           += offs[p];
		out.planes[p].nbytes          = bytes[p];
		out.planes[p].tile_row_phase  = phases[p];
	}
	return out;
}

} /* namespace cinder */

#endif /* CINDER_ENGINE_HIP_QUANT_OPS_H */
