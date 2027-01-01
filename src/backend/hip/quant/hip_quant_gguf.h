/*
 * Cinder: backend/hip/quant/hip_quant_gguf.h
 *
 * HIP handler for WeightFormat::GgmlBlock (1-2 plane GGML blocks):
 * the resolved-kernel table (GgmlHipState) and the HipQuantOps vtable
 * registered as a built-in format by HipQuantRegistry.
 */
#ifndef CINDER_BACKEND_HIP_QUANT_GGUF_H
#define CINDER_BACKEND_HIP_QUANT_GGUF_H

#include "backend/hip/quant/hip_quant_ops.h"
#include "core/model_config.h"
#include "quant/quant_format.h"

#include <cstdint>

namespace cinder
{

constexpr uint32_t kGgmlWmmaTypes = static_cast<uint32_t>(kGgmlTypeCount);

struct GgmlHipState {
	hipFunction_t fn_embed = nullptr;
	hipFunction_t fn_matmul[kGgmlWmmaTypes] = {};
	hipFunction_t fn_moe_gu[kGgmlWmmaTypes] = {};
	hipFunction_t fn_moe_gu_generic = nullptr;
	hipFunction_t fn_moe_dn[kGgmlWmmaTypes] = {};

	/* Matrix-core (WMMA) kernels indexed by ggml_type_index() */
	hipFunction_t fn_matmul_wmma[kGgmlWmmaTypes] = {};
	hipFunction_t fn_moe_gu_wmma[kGgmlWmmaTypes] = {};
	hipFunction_t fn_moe_dn_wmma[kGgmlWmmaTypes] = {};

	/* SiTU gate+up (Inkling 2) kernels indexed by ggml_type_index() */
	hipFunction_t fn_moe_gu_situ[kGgmlWmmaTypes] = {};
	hipFunction_t fn_moe_gu_situ_wmma[kGgmlWmmaTypes] = {};
	/* Narrow-R multi-warp FP16/BF16 decode + fused dense gate+up+SwiGLU decode */
	hipFunction_t fn_matmul_f16_narrow = nullptr;
	hipFunction_t fn_matmul_bf16_narrow = nullptr;
	hipFunction_t fn_gate_up[kGgmlWmmaTypes] = {};
	hipFunction_t fn_matmul_blocks = nullptr;
};

/* Vtable for WeightFormat::GgmlBlock; its `state` is a GgmlHipState. */
const HipQuantOps &ggml_hip_ops();

namespace hip_quant_detail
{

inline bool ggml_type_is_pure(GgmlType t)
{
	return ggml_type_index(t) >= 0;
}

inline hipFunction_t ggml_moe_gu_fn(const GgmlHipState &st, GgmlType t)
{
	const int ti = ggml_type_index(t);
	return (ti >= 0) ? st.fn_moe_gu[ti] : nullptr;
}

inline hipFunction_t ggml_moe_dn_fn(const GgmlHipState &st, GgmlType t)
{
	const int ti = ggml_type_index(t);
	return (ti >= 0) ? st.fn_moe_dn[ti] : nullptr;
}

template <typename W> inline void *ggml_gscale_ptr(const W &w, void *dummy_buf)
{
	return (ggml_has_global_scale(w.format_flags) && w.n_planes >= 2u && w.bufs[1]) ? w.bufs[1]
	                                                                                : dummy_buf;
}

inline uint64_t ggml_gscale_stride(const HipExpertWeight &w)
{
	return (ggml_has_global_scale(w.format_flags) && w.n_planes >= 2u) ? w.expert_stride[1]
	                                                                   : 0ull;
}

bool ggml_expert_planes_valid(const HipExpertWeight &w);

int ggml_launch_moe_gate_up(const void *state, const HipQuantLaunchCtx &lc, void *x,
                            const HipExpertWeight &gate, const HipExpertWeight &up,
                            bool fused_gate_up, void *expert_ids, void *moe_act, uint32_t n_tokens,
                            uint32_t d_model, uint32_t d_ff_exp, uint32_t top_k, uint32_t exp_start,
                            uint32_t exp_end);

int ggml_launch_moe_gate_up_situ(const void *state, const HipQuantLaunchCtx &lc, void *x,
                                 const HipExpertWeight &gate_up, void *expert_ids,
                                 void *expert_scale, void *moe_act, uint32_t n_tokens,
                                 uint32_t d_model, uint32_t d_ff_exp, uint32_t top_k,
                                 uint32_t exp_start, uint32_t exp_end, float beta,
                                 float linear_beta);

int ggml_launch_moe_down(const void *state, const HipQuantLaunchCtx &lc, void *moe_act,
                         const HipExpertWeight &down, void *expert_ids, void *expert_weights,
                         void *out, uint32_t n_tokens, uint32_t d_model, uint32_t d_ff_exp,
                         uint32_t top_k, uint32_t exp_start, uint32_t exp_end);

int ggml_launch_moe_grouped_gate_up(const void *state, const HipQuantLaunchCtx &lc, void *sorted_x,
                                    const HipExpertWeight &gate, const HipExpertWeight &up,
                                    bool fused_gate_up, void *tile_map, void *tile_count_buf,
                                    void *sorted_act, uint32_t max_tiles, uint32_t d_model,
                                    uint32_t d_ff_exp, uint32_t max_sorted_rows);

int ggml_launch_moe_grouped_gate_up_situ(const void *state, const HipQuantLaunchCtx &lc,
                                         void *sorted_x, const HipExpertWeight &gate_up,
                                         void *expert_scale, void *tile_map, void *tile_count_buf,
                                         void *sorted_act, uint32_t max_tiles, uint32_t d_model,
                                         uint32_t d_ff_exp, uint32_t exp_start, float beta,
                                         float linear_beta);

int ggml_launch_moe_grouped_down(const void *state, const HipQuantLaunchCtx &lc, void *sorted_act,
                                 const HipExpertWeight &down, void *tile_map, void *tile_count_buf,
                                 void *sorted_out, uint32_t max_tiles, uint32_t d_ff_exp,
                                 uint32_t d_model, uint32_t max_sorted_rows);

bool ggml_supports_grouped_moe_layer(const void *state, const HipExpertWeight &gate,
                                     const HipExpertWeight &up, bool fused_gate_up,
                                     const HipExpertWeight &down, uint32_t max_sorted_rows);

bool ggml_supports_grouped_moe_situ_layer(const void *state, const HipExpertWeight &gate_up,
                                          const HipExpertWeight &down);

} /* namespace hip_quant_detail */
} /* namespace cinder */

#endif /* CINDER_BACKEND_HIP_QUANT_GGUF_H */
