/*
 * Cinder: engine/metal_quant_ops.h
 *
 * Multi-plane Metal weight descriptors (MetalWeight / MetalExpertWeight),
 * per-format MetalQuantOps vtable, and MetalQuantRegistry owning all
 * quantized compute pipelines for WeightFormat::GgmlBlock,
 * WeightFormat::MlxAffine, WeightFormat::Fp8Block2D, WeightFormat::Exl3,
 * WeightFormat::Fp4, WeightFormat::Fitq, and WeightFormat::AwqGptq
 * (-fno-objc-arc, explicit manual retain/release).
 */
#ifndef CINDER_ENGINE_METAL_QUANT_OPS_H
#define CINDER_ENGINE_METAL_QUANT_OPS_H

#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "core/model_config.h"

#include <cstddef>
#include <cstdint>

namespace cinder {

struct MetalWeight {
	WeightFormat  format                         = WeightFormat::Unknown;
	GgmlType      type                           = GgmlType::Unknown;
	uint32_t      n_planes                       = 0u;
	uint32_t      bits                           = 0u;
	uint32_t      group_size                     = 0u;
	uint32_t      format_flags                   = 0u;
	uint64_t      format_meta[2]                 = {0u, 0u};
	PlaneDtype    plane_dtypes[kMaxWeightPlanes] = {};
	PlaneLayout   plane_layouts[kMaxWeightPlanes] = {};
	id<MTLBuffer> bufs[kMaxWeightPlanes]         = {};
	uint32_t      row_bytes[kMaxWeightPlanes]    = {};
	size_t        plane_bytes[kMaxWeightPlanes]  = {};
	uint16_t      tile_r[kMaxWeightPlanes]         = {};
	uint16_t      tile_k[kMaxWeightPlanes]         = {};
	uint16_t      tile_row_phase[kMaxWeightPlanes] = {};
	uint32_t      K                                = 0u;
	uint32_t      R                                = 0u;

	bool valid() const
	{
		if (n_planes == 0u || n_planes > kMaxWeightPlanes)
			return false;
		for (uint32_t p = 0u; p < n_planes; p++) {
			if (bufs[p] == nil)
				return false;
		}
		return true;
	}

	void retain_buffers()
	{
		for (uint32_t p = 0u; p < n_planes && p < kMaxWeightPlanes; p++) {
			if (bufs[p] != nil)
				[bufs[p] retain];
		}
	}

	void release()
	{
		for (uint32_t p = 0u; p < kMaxWeightPlanes; p++) {
			if (bufs[p] != nil) {
				[bufs[p] release];
				bufs[p] = nil;
			}
			plane_dtypes[p]  = PlaneDtype::Unknown;
			plane_layouts[p] = PlaneLayout::RowMajor;
			row_bytes[p]     = 0u;
			plane_bytes[p]   = 0u;
			tile_r[p]         = 0u;
			tile_k[p]         = 0u;
			tile_row_phase[p] = 0u;
		}
		format         = WeightFormat::Unknown;
		type           = GgmlType::Unknown;
		n_planes       = 0u;
		bits           = 0u;
		group_size     = 0u;
		format_flags   = 0u;
		format_meta[0] = 0u;
		format_meta[1] = 0u;
		K              = 0u;
		R              = 0u;
	}
};

struct MetalExpertWeight {
	WeightFormat  format                          = WeightFormat::Unknown;
	GgmlType      type                            = GgmlType::Unknown;
	uint32_t      n_planes                        = 0u;
	uint32_t      bits                            = 0u;
	uint32_t      group_size                      = 0u;
	uint32_t      format_flags                    = 0u;
	uint64_t      format_meta[2]                  = {0u, 0u};
	PlaneDtype    plane_dtypes[kMaxWeightPlanes]  = {};
	PlaneLayout   plane_layouts[kMaxWeightPlanes] = {};
	id<MTLBuffer> bufs[kMaxWeightPlanes]          = {};
	uint32_t      row_bytes[kMaxWeightPlanes]     = {};
	size_t        plane_bytes[kMaxWeightPlanes]   = {};
	uint16_t      tile_r[kMaxWeightPlanes]        = {};
	uint16_t      tile_k[kMaxWeightPlanes]        = {};
	uint64_t      expert_stride[kMaxWeightPlanes] = {};
	uint32_t      K                               = 0u;
	uint32_t      R                               = 0u;
	uint32_t      n_experts                       = 0u;

	bool valid() const
	{
		if (n_planes == 0u || n_planes > kMaxWeightPlanes || n_experts == 0u)
			return false;
		for (uint32_t p = 0u; p < n_planes; p++) {
			if (bufs[p] == nil)
				return false;
		}
		return true;
	}

	void release()
	{
		for (uint32_t p = 0u; p < kMaxWeightPlanes; p++) {
			if (bufs[p] != nil) {
				[bufs[p] release];
				bufs[p] = nil;
			}
			plane_dtypes[p]  = PlaneDtype::Unknown;
			plane_layouts[p] = PlaneLayout::RowMajor;
			row_bytes[p]     = 0u;
			plane_bytes[p]   = 0u;
			tile_r[p]        = 0u;
			tile_k[p]        = 0u;
			expert_stride[p] = 0u;
		}
		format         = WeightFormat::Unknown;
		type           = GgmlType::Unknown;
		n_planes       = 0u;
		bits           = 0u;
		group_size     = 0u;
		format_flags   = 0u;
		format_meta[0] = 0u;
		format_meta[1] = 0u;
		K              = 0u;
		R              = 0u;
		n_experts      = 0u;
	}
};

struct MetalQuantOps {
	WeightFormat format = WeightFormat::Unknown;
	const char  *name   = nullptr;

	int  (*init_pipelines)(void *state,
			       id<MTLDevice> device,
			       id<MTLLibrary> library,
			       id<MTLLibrary> metal4_library) = nullptr;
	void (*release_pipelines)(void *state)                                            = nullptr;
	int  (*validate_bundle)(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert) = nullptr;

	bool (*supports_weight)(const void *state, const MetalWeight &w)              = nullptr;
	bool (*supports_expert_weight)(const void *state, const MetalExpertWeight &w) = nullptr;

	int (*encode_embed)(const void *state,
			    id<MTLComputeCommandEncoder> enc,
			    const MetalWeight &emb,
			    const int32_t *token_ids_inline,
			    id<MTLBuffer> token_ids_buf,
			    id<MTLBuffer> out_buf,
			    uint32_t n_tokens,
			    uint32_t d_model) = nullptr;

	int (*encode_matmul)(const void *state,
			     id<MTLComputeCommandEncoder> enc,
			     id<MTLBuffer> x,
			     size_t x_byte_offset,
			     uint32_t n_tokens,
			     const MetalWeight &w,
			     id<MTLBuffer> bias,
			     id<MTLBuffer> dummy_buf,
			     id<MTLBuffer> y,
			     MatmulPath matmul_path) = nullptr;

	int (*encode_moe_gate_up)(const void *state,
				  id<MTLComputeCommandEncoder> enc,
				  id<MTLBuffer> x,
				  const MetalExpertWeight &gate_w,
				  const MetalExpertWeight &up_w,
				  bool fused_gate_up,
				  id<MTLBuffer> expert_ids,
				  id<MTLBuffer> moe_act,
				  uint32_t n_tokens,
				  uint32_t top_k,
				  uint32_t d_model,
				  uint32_t d_ff_exp,
				  uint32_t exp_start,
				  uint32_t exp_end) = nullptr;

	int (*encode_moe_down)(const void *state,
			       id<MTLComputeCommandEncoder> enc,
			       id<MTLBuffer> moe_act,
			       const MetalExpertWeight &down_w,
			       id<MTLBuffer> expert_ids,
			       id<MTLBuffer> expert_weights,
			       id<MTLBuffer> out_buf,
			       uint32_t n_tokens,
			       uint32_t top_k,
			       uint32_t d_ff_exp,
			       uint32_t d_model,
			       uint32_t exp_start,
			       uint32_t exp_end) = nullptr;

	/*
	 * Optional token-grouped MoE prefill handlers (nullable; the registry returns
	 * -ENOTSUP when a slot is null). sorted_* buffers hold rows grouped by local
	 * expert; tile_map holds MoeGroupTileDesc entries and indirect_args the
	 * indirect threadgroup dispatch arguments produced by moe_group_tokens.
	 */
	int (*encode_moe_grouped_gate_up)(const void *state,
					  id<MTLComputeCommandEncoder> enc,
					  id<MTLBuffer> sorted_x,
					  const MetalExpertWeight &gate_w,
					  const MetalExpertWeight &up_w,
					  bool fused_gate_up,
					  id<MTLBuffer> tile_map,
					  id<MTLBuffer> indirect_args,
					  id<MTLBuffer> sorted_act,
					  uint32_t d_model,
					  uint32_t d_ff_exp,
					  MatmulPath matmul_path,
					  uint32_t max_sorted_rows) = nullptr;

	int (*encode_moe_grouped_down)(const void *state,
				       id<MTLComputeCommandEncoder> enc,
				       id<MTLBuffer> sorted_act,
				       const MetalExpertWeight &down_w,
				       id<MTLBuffer> tile_map,
				       id<MTLBuffer> indirect_args,
				       id<MTLBuffer> sorted_out,
				       uint32_t d_ff_exp,
				       uint32_t d_model,
				       MatmulPath matmul_path,
				       uint32_t max_sorted_rows) = nullptr;

	/*
	 * Optional Inkling 2 fused gate/up MoE with the SiTU activation (nullable; the registry
	 * returns -ENOTSUP when a slot is null). gate_up_w is one fused [2 * d_ff_exp, K] expert
	 * tensor (gate rows first); gate_up_scale holds one FP32 output scale per expert, indexed
	 * by global expert id. moe_act[tk, j] = SiTU(scale * gate_j . x, scale * up_j . x) with
	 *   SiTU(g, u) = beta * tanh(g / beta) * sigmoid(g) * (linear_beta * tanh(u / linear_beta)).
	 */
	int (*encode_moe_gate_up_situ)(const void *state,
				       id<MTLComputeCommandEncoder> enc,
				       id<MTLBuffer> x,
				       const MetalExpertWeight &gate_up_w,
				       id<MTLBuffer> gate_up_scale,
				       id<MTLBuffer> expert_ids,
				       id<MTLBuffer> moe_act,
				       uint32_t n_tokens,
				       uint32_t top_k,
				       uint32_t d_model,
				       uint32_t d_ff_exp,
				       uint32_t exp_start,
				       uint32_t exp_end,
				       float beta,
				       float linear_beta) = nullptr;

	/*
	 * Optional token-grouped Inkling 2 fused gate/up MoE with the SiTU activation
	 * (nullable; the registry returns -ENOTSUP when a slot is null). sorted_x holds
	 * rows grouped by local expert; tile_map holds MoeGroupTileDesc entries and
	 * indirect_args the indirect threadgroup dispatch arguments produced by
	 * moe_group_tokens. gate_up_scale holds one FP32 output scale per expert, indexed
	 * by global expert id (exp_start + tile.local_exp).
	 */
	int (*encode_moe_grouped_gate_up_situ)(const void *state,
					       id<MTLComputeCommandEncoder> enc,
					       id<MTLBuffer> sorted_x,
					       const MetalExpertWeight &gate_up_w,
					       id<MTLBuffer> gate_up_scale,
					       id<MTLBuffer> tile_map,
					       id<MTLBuffer> indirect_args,
					       id<MTLBuffer> sorted_act,
					       uint32_t d_model,
					       uint32_t d_ff_exp,
					       uint32_t exp_start,
					       float beta,
					       float linear_beta,
					       MatmulPath matmul_path) = nullptr;

	/*
	 * Optional per-layer pre-launch veto for token-grouped MoE prefill (nullable).
	 * Called before moe_group / moe_gather so formats with shape or scratch limits
	 * fail fast without enqueuing wasted sort/gather/gate_up work.
	 */
	bool (*supports_grouped_moe_layer)(const void *state,
					   const MetalExpertWeight &gate_w,
					   const MetalExpertWeight &up_w,
					   bool fused_gate_up,
					   const MetalExpertWeight &down_w,
					   uint32_t max_sorted_rows) = nullptr;

	/*
	 * Optional bound (nullable) on the sorted MoE rows (n_tokens * top_k) the grouped gate/up and down
	 * encoders serve for this layer inside the handler's fixed scratch; a larger launch returns -ENOTSUP
	 * and the layer runs per token. 0 = unbounded.
	 */
	uint32_t (*max_grouped_moe_rows)(const void *state,
					 const MetalExpertWeight &gate_w,
					 const MetalExpertWeight &up_w,
					 bool fused_gate_up,
					 const MetalExpertWeight &down_w,
					 uint32_t d_model,
					 uint32_t d_ff_exp) = nullptr;

	/* Optional sparse-block matmul: evaluates only 128-row blocks where
	 * (use_ids ? block == block_ids[m, idx] for some idx < block_counts[m]
	 *          : block_flags[m * n_blocks + block] != 0)
	 * and writes exact FP32 logits to y. Optional: may be nullptr for formats
	 * that do not implement block-sparse evaluation. */
	int (*encode_matmul_blocks)(const void *state,
				    id<MTLComputeCommandEncoder> enc,
				    id<MTLBuffer> x,
				    uint32_t n_tokens,
				    const MetalWeight &w,
				    id<MTLBuffer> dummy_buf,
				    id<MTLBuffer> y,
				    uint32_t y_stride_floats,
				    uint32_t n_blocks,
				    id<MTLBuffer> block_flags,
				    id<MTLBuffer> block_ids,
				    id<MTLBuffer> block_counts,
				    uint32_t max_hot_blocks,
				    bool use_ids) = nullptr;

	/*
	 * Optional embedding-support override (nullable). MetalQuantRegistry::supports_embed()
	 * returns false whenever encode_embed is null; otherwise it calls supports_embed if set,
	 * or falls back to supports_weight.
	 */
	bool (*supports_embed)(const void *state, const MetalWeight &w) = nullptr;
};

class MetalQuantRegistry {
public:
	MetalQuantRegistry();
	~MetalQuantRegistry();

	MetalQuantRegistry(const MetalQuantRegistry &) = delete;
	MetalQuantRegistry &operator=(const MetalQuantRegistry &) = delete;

	int  register_ops(const MetalQuantOps &ops, void *state);

	int  init_pipelines(id<MTLDevice> device,
			    id<MTLLibrary> library,
			    id<MTLLibrary> metal4_library = nil);
	void release_pipelines();

	/* True once init_pipelines() succeeded with a non-nil Metal 4 companion library. */
	bool has_metal4_mpp() const { return metal4_mpp_; }

	const MetalQuantOps *find_ops(WeightFormat fmt) const;
	int validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert) const;

	bool supports_weight(const MetalWeight &w) const;
	bool supports_expert_weight(const MetalExpertWeight &w) const;
	bool supports_embed(const MetalWeight &w) const;
	bool supports_grouped_moe(WeightFormat fmt) const;
	bool supports_grouped_moe_layer(const MetalExpertWeight &gate_w,
					const MetalExpertWeight &up_w,
					bool fused_gate_up,
					const MetalExpertWeight &down_w,
					uint32_t max_sorted_rows = 0u) const;
	/* Sorted-row bound of one grouped launch pair for this layer (MetalQuantOps::max_grouped_moe_rows); 0 = unbounded. */
	uint32_t max_grouped_moe_rows(const MetalExpertWeight &gate_w,
				      const MetalExpertWeight &up_w,
				      bool fused_gate_up,
				      const MetalExpertWeight &down_w,
				      uint32_t d_model,
				      uint32_t d_ff_exp) const;
	bool supports_grouped_moe_situ(WeightFormat fmt) const;

	int encode_embed(id<MTLComputeCommandEncoder> enc,
			 const MetalWeight &emb,
			 const int32_t *token_ids_inline,
			 id<MTLBuffer> token_ids_buf,
			 id<MTLBuffer> out_buf,
			 uint32_t n_tokens,
			 uint32_t d_model) const;

	int encode_matmul(id<MTLComputeCommandEncoder> enc,
			  id<MTLBuffer> x,
			  size_t x_byte_offset,
			  uint32_t n_tokens,
			  const MetalWeight &w,
			  id<MTLBuffer> bias,
			  id<MTLBuffer> dummy_buf,
			  id<MTLBuffer> y,
			  MatmulPath matmul_path = MatmulPath::Auto) const;

	bool supports_matmul_blocks(WeightFormat fmt) const;
	int encode_matmul_blocks(id<MTLComputeCommandEncoder> enc,
				 id<MTLBuffer> x,
				 uint32_t n_tokens,
				 const MetalWeight &w,
				 id<MTLBuffer> dummy_buf,
				 id<MTLBuffer> y,
				 uint32_t y_stride_floats,
				 uint32_t n_blocks,
				 id<MTLBuffer> block_flags,
				 id<MTLBuffer> block_ids,
				 id<MTLBuffer> block_counts,
				 uint32_t max_hot_blocks,
				 bool use_ids) const;

	int encode_moe_gate_up(id<MTLComputeCommandEncoder> enc,
			       id<MTLBuffer> x,
			       const MetalExpertWeight &gate_w,
			       const MetalExpertWeight &up_w,
			       bool fused_gate_up,
			       id<MTLBuffer> expert_ids,
			       id<MTLBuffer> moe_act,
			       uint32_t n_tokens,
			       uint32_t top_k,
			       uint32_t d_model,
			       uint32_t d_ff_exp,
			       uint32_t exp_start,
			       uint32_t exp_end) const;

	int encode_moe_down(id<MTLComputeCommandEncoder> enc,
			    id<MTLBuffer> moe_act,
			    const MetalExpertWeight &down_w,
			    id<MTLBuffer> expert_ids,
			    id<MTLBuffer> expert_weights,
			    id<MTLBuffer> out_buf,
			    uint32_t n_tokens,
			    uint32_t top_k,
			    uint32_t d_ff_exp,
			    uint32_t d_model,
			    uint32_t exp_start,
			    uint32_t exp_end) const;

	/* -ENOTSUP unless the weight's format registered encode_moe_gate_up_situ. */
	int encode_moe_gate_up_situ(id<MTLComputeCommandEncoder> enc,
				    id<MTLBuffer> x,
				    const MetalExpertWeight &gate_up_w,
				    id<MTLBuffer> gate_up_scale,
				    id<MTLBuffer> expert_ids,
				    id<MTLBuffer> moe_act,
				    uint32_t n_tokens,
				    uint32_t top_k,
				    uint32_t d_model,
				    uint32_t d_ff_exp,
				    uint32_t exp_start,
				    uint32_t exp_end,
				    float beta,
				    float linear_beta) const;

	int encode_moe_grouped_gate_up(id<MTLComputeCommandEncoder> enc,
				       id<MTLBuffer> sorted_x,
				       const MetalExpertWeight &gate_w,
				       const MetalExpertWeight &up_w,
				       bool fused_gate_up,
				       id<MTLBuffer> tile_map,
				       id<MTLBuffer> indirect_args,
				       id<MTLBuffer> sorted_act,
				       uint32_t d_model,
				       uint32_t d_ff_exp,
				       MatmulPath matmul_path = MatmulPath::Auto,
				       uint32_t max_sorted_rows = 0u) const;

	/* -ENOTSUP unless the weight's format registered encode_moe_grouped_gate_up_situ. */
	int encode_moe_grouped_gate_up_situ(id<MTLComputeCommandEncoder> enc,
					    id<MTLBuffer> sorted_x,
					    const MetalExpertWeight &gate_up_w,
					    id<MTLBuffer> gate_up_scale,
					    id<MTLBuffer> tile_map,
					    id<MTLBuffer> indirect_args,
					    id<MTLBuffer> sorted_act,
					    uint32_t d_model,
					    uint32_t d_ff_exp,
					    uint32_t exp_start,
					    float beta,
					    float linear_beta,
					    MatmulPath matmul_path = MatmulPath::Auto) const;

	int encode_moe_grouped_down(id<MTLComputeCommandEncoder> enc,
				    id<MTLBuffer> sorted_act,
				    const MetalExpertWeight &down_w,
				    id<MTLBuffer> tile_map,
				    id<MTLBuffer> indirect_args,
				    id<MTLBuffer> sorted_out,
				    uint32_t d_ff_exp,
				    uint32_t d_model,
				    MatmulPath matmul_path = MatmulPath::Auto,
				    uint32_t max_sorted_rows = 0u) const;

private:
	struct Entry {
		MetalQuantOps ops{};
		void         *state = nullptr;
	};

	const Entry *find_entry(WeightFormat fmt) const;

	static constexpr uint32_t kMaxEntries = 16u;
	Entry    entries_[kMaxEntries]{};
	uint32_t count_      = 0u;
	void    *ggml_state_ = nullptr;
	void    *mlx_state_  = nullptr;
	void    *fp8_state_  = nullptr;
	void    *exl3_state_ = nullptr;
	void *fp4_state_ = nullptr;
	void *fitq_state_ = nullptr;
	void *awq_gptq_state_ = nullptr;
	bool metal4_mpp_ = false;
};

/*
 * Populate a 1-plane dense row-major F16 MetalWeight descriptor [R, K] adopting
 * an already-retained MTLBuffer (caller transfers its +1 retain to MetalWeight).
 */
int make_f16_metal_weight(id<MTLBuffer> buf, uint32_t K, uint32_t R, MetalWeight &out);

} /* namespace cinder */

#endif /* CINDER_ENGINE_METAL_QUANT_OPS_H */
