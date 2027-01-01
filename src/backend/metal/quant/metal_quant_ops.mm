/*
 * Cinder: backend/metal/quant/metal_quant_ops.mm
 *
 * MetalQuantRegistry and shared PSO-creation helpers owning all Metal 3.1 /
 * Metal 4 quantized compute handlers (-fno-objc-arc, manual retain/release).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/metal/quant/metal_quant_awq_gptq.h"
#include "backend/metal/quant/metal_quant_exl3.h"
#include "backend/metal/quant/metal_quant_fitq.h"
#include "backend/metal/quant/metal_quant_fp4.h"
#include "backend/metal/quant/metal_quant_fp8.h"
#include "backend/metal/quant/metal_quant_gguf.h"
#include "backend/metal/quant/metal_quant_helpers.h"
#include "backend/metal/quant/metal_quant_mlx.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "base/log.h"
#include "core/engine_options.h"
#include "core/model_config.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>

namespace cinder
{
namespace metal_quant_internal
{

id<MTLComputePipelineState> make_pso(id<MTLDevice> device, id<MTLLibrary> library,
                                     const char *fn_name)
{
	NSString *name = [NSString stringWithUTF8String:fn_name];
	id<MTLFunction> fn = [library newFunctionWithName:name];
	if (fn == nil) {
		CINDER_LOG_ERROR("metal", "kernel function '%s' not found", fn_name);
		return nil;
	}
	NSError *err = nil;
	id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn
										error:&err];
	[fn release];
	if (pso == nil) {
		const char *desc =
			err != nil ? [[err localizedDescription] UTF8String] : "unknown error";
		CINDER_LOG_ERROR("metal", "PSO '%s' failed: %s", fn_name, desc);
	}
	return pso;
}

bool make_matrix_core_set(id<MTLDevice> device, id<MTLLibrary> library, const char *variant,
                          const char *kind, MatrixCorePsoSet &out)
{
	char name[128];
	std::snprintf(name, sizeof(name), "matmul_%s_%s", variant, kind);
	out.matmul = make_pso(device, library, name);
	std::snprintf(name, sizeof(name), "moe_grouped_gate_up_swiglu_%s_%s", variant, kind);
	out.gate_up = make_pso(device, library, name);
	std::snprintf(name, sizeof(name), "moe_grouped_down_%s_%s", variant, kind);
	out.down = make_pso(device, library, name);
	if (out.matmul == nil || out.gate_up == nil || out.down == nil) {
		out.release();
		return false;
	}
	return true;
}

} /* namespace metal_quant_internal */

MetalQuantRegistry::MetalQuantRegistry()
{
	std::unique_ptr<void, void (*)(void *)> gs(ggml_metal_state_create(),
	                                           &ggml_metal_state_destroy);
	std::unique_ptr<void, void (*)(void *)> ms(mlx_metal_state_create(),
	                                           &mlx_metal_state_destroy);
	std::unique_ptr<void, void (*)(void *)> fs(fp8_metal_state_create(),
	                                           &fp8_metal_state_destroy);
	std::unique_ptr<void, void (*)(void *)> es(exl3_metal_state_create(),
	                                           &exl3_metal_state_destroy);
	std::unique_ptr<void, void (*)(void *)> f4(metal_fp4_state_create(),
	                                           &metal_fp4_state_destroy);
	std::unique_ptr<void, void (*)(void *)> fq(metal_fitq_state_create(),
	                                           &metal_fitq_state_destroy);
	std::unique_ptr<void, void (*)(void *)> ag(metal_awq_gptq_state_create(),
	                                           &metal_awq_gptq_state_destroy);
	ggml_state_ = gs.release();
	mlx_state_ = ms.release();
	fp8_state_ = fs.release();
	exl3_state_ = es.release();
	fp4_state_ = f4.release();
	fitq_state_ = fq.release();
	awq_gptq_state_ = ag.release();
	entries_[count_++] = Entry{ggml_metal_ops(), ggml_state_};
	entries_[count_++] = Entry{mlx_metal_ops(), mlx_state_};
	entries_[count_++] = Entry{fp8_metal_ops(), fp8_state_};
	entries_[count_++] = Entry{exl3_metal_ops(), exl3_state_};
	entries_[count_++] = Entry{metal_fp4_quant_ops(), fp4_state_};
	entries_[count_++] = Entry{metal_fitq_quant_ops(), fitq_state_};
	entries_[count_++] = Entry{metal_awq_gptq_quant_ops(), awq_gptq_state_};
}

MetalQuantRegistry::~MetalQuantRegistry()
{
	@autoreleasepool {
		release_pipelines();
	}
	ggml_metal_state_destroy(ggml_state_);
	mlx_metal_state_destroy(mlx_state_);
	fp8_metal_state_destroy(fp8_state_);
	exl3_metal_state_destroy(exl3_state_);
	metal_fp4_state_destroy(fp4_state_);
	metal_fitq_state_destroy(fitq_state_);
	metal_awq_gptq_state_destroy(awq_gptq_state_);
	ggml_state_ = nullptr;
	mlx_state_ = nullptr;
	fp8_state_ = nullptr;
	exl3_state_ = nullptr;
	fp4_state_ = nullptr;
	fitq_state_ = nullptr;
	awq_gptq_state_ = nullptr;
}

int MetalQuantRegistry::register_ops(const MetalQuantOps &ops, void *state)
{
	if (ops.format == WeightFormat::Unknown || !ops.name || !ops.init_pipelines ||
	    !ops.release_pipelines || !ops.validate_bundle || !ops.supports_weight ||
	    !ops.supports_expert_weight || !ops.encode_matmul || !ops.encode_moe_gate_up ||
	    !ops.encode_moe_down)
		return -EINVAL;
	if (find_entry(ops.format) != nullptr)
		return -EEXIST;
	if (count_ >= kMaxEntries)
		return -ENOSPC;
	entries_[count_++] = Entry{ops, state};
	return 0;
}

int MetalQuantRegistry::init_pipelines(id<MTLDevice> device, id<MTLLibrary> library,
                                       id<MTLLibrary> metal4_library)
{
	int rc = 0;
	@autoreleasepool {
		release_pipelines();
		for (uint32_t i = 0u; i < count_; i++) {
			rc = entries_[i].ops.init_pipelines(entries_[i].state, device, library,
			                                    metal4_library);
			if (rc != 0) {
				release_pipelines();
				break;
			}
		}
		metal4_mpp_ = (rc == 0 && metal4_library != nil);
	}
	return rc;
}

void MetalQuantRegistry::release_pipelines()
{
	metal4_mpp_ = false;
	for (uint32_t i = 0u; i < count_; i++) {
		if (entries_[i].ops.release_pipelines)
			entries_[i].ops.release_pipelines(entries_[i].state);
	}
}

const MetalQuantRegistry::Entry *MetalQuantRegistry::find_entry(WeightFormat fmt) const
{
	for (uint32_t i = 0u; i < count_; i++) {
		if (entries_[i].ops.format == fmt)
			return &entries_[i];
	}
	return nullptr;
}

const MetalQuantOps *MetalQuantRegistry::find_ops(WeightFormat fmt) const
{
	const Entry *e = find_entry(fmt);
	return e ? &e->ops : nullptr;
}

int MetalQuantRegistry::validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R,
                                        bool is_expert) const
{
	const Entry *e = find_entry(wb.format);
	if (!e || !e->ops.validate_bundle)
		return -ENOTSUP;
	return e->ops.validate_bundle(wb, K, R, is_expert);
}

bool MetalQuantRegistry::supports_weight(const MetalWeight &w) const
{
	const Entry *e = find_entry(w.format);
	return e && e->ops.supports_weight && e->ops.supports_weight(e->state, w);
}

bool MetalQuantRegistry::supports_expert_weight(const MetalExpertWeight &w) const
{
	const Entry *e = find_entry(w.format);
	return e && e->ops.supports_expert_weight && e->ops.supports_expert_weight(e->state, w);
}

bool MetalQuantRegistry::supports_embed(const MetalWeight &w) const
{
	const Entry *e = find_entry(w.format);
	if (!e || !e->ops.encode_embed)
		return false;
	if (e->ops.supports_embed)
		return e->ops.supports_embed(e->state, w);
	return e->ops.supports_weight && e->ops.supports_weight(e->state, w);
}

bool MetalQuantRegistry::supports_grouped_moe(WeightFormat fmt) const
{
	const Entry *e = find_entry(fmt);
	return e && e->ops.encode_moe_grouped_gate_up && e->ops.encode_moe_grouped_down;
}

bool MetalQuantRegistry::supports_grouped_moe_layer(const MetalExpertWeight &gate_w,
                                                    const MetalExpertWeight &up_w,
                                                    bool fused_gate_up,
                                                    const MetalExpertWeight &down_w,
                                                    uint32_t max_sorted_rows) const
{
	if (gate_w.format != down_w.format || (!fused_gate_up && gate_w.format != up_w.format))
		return false;
	const Entry *e = find_entry(gate_w.format);
	if (!e || !e->ops.encode_moe_grouped_gate_up || !e->ops.encode_moe_grouped_down)
		return false;
	if (!e->ops.supports_grouped_moe_layer)
		return true;
	return e->ops.supports_grouped_moe_layer(e->state, gate_w, up_w, fused_gate_up, down_w,
	                                         max_sorted_rows);
}

uint32_t MetalQuantRegistry::max_grouped_moe_rows(const MetalExpertWeight &gate_w,
                                                  const MetalExpertWeight &up_w, bool fused_gate_up,
                                                  const MetalExpertWeight &down_w, uint32_t d_model,
                                                  uint32_t d_ff_exp) const
{
	if (!supports_grouped_moe_layer(gate_w, up_w, fused_gate_up, down_w))
		return 0u;
	const Entry *e = find_entry(gate_w.format);
	if (!e->ops.max_grouped_moe_rows)
		return 0u;
	return e->ops.max_grouped_moe_rows(e->state, gate_w, up_w, fused_gate_up, down_w, d_model,
	                                   d_ff_exp);
}

bool MetalQuantRegistry::supports_grouped_moe_situ(WeightFormat fmt) const
{
	const Entry *e = find_entry(fmt);
	return e && e->ops.encode_moe_grouped_gate_up_situ && e->ops.encode_moe_grouped_down;
}

int MetalQuantRegistry::encode_embed(id<MTLComputeCommandEncoder> enc, const MetalWeight &emb,
                                     const int32_t *token_ids_inline, id<MTLBuffer> token_ids_buf,
                                     id<MTLBuffer> out_buf, uint32_t n_tokens,
                                     uint32_t d_model) const
{
	const Entry *e = find_entry(emb.format);
	if (!e || !e->ops.encode_embed)
		return -ENOTSUP;
	return e->ops.encode_embed(e->state, enc, emb, token_ids_inline, token_ids_buf, out_buf,
	                           n_tokens, d_model);
}

int MetalQuantRegistry::encode_matmul(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                                      size_t x_byte_offset, uint32_t n_tokens, const MetalWeight &w,
                                      id<MTLBuffer> bias, id<MTLBuffer> dummy_buf, id<MTLBuffer> y,
                                      MatmulPath matmul_path) const
{
	const Entry *e = find_entry(w.format);
	if (!e || !e->ops.encode_matmul)
		return -ENOTSUP;
	return e->ops.encode_matmul(e->state, enc, x, x_byte_offset, n_tokens, w, bias, dummy_buf,
	                            y, matmul_path);
}

bool MetalQuantRegistry::supports_matmul_blocks(WeightFormat fmt) const
{
	const Entry *e = find_entry(fmt);
	return e && e->ops.encode_matmul_blocks != nullptr;
}

int MetalQuantRegistry::encode_matmul_blocks(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                                             uint32_t n_tokens, const MetalWeight &w,
                                             id<MTLBuffer> dummy_buf, id<MTLBuffer> y,
                                             uint32_t y_stride_floats, uint32_t n_blocks,
                                             id<MTLBuffer> block_flags, id<MTLBuffer> block_ids,
                                             id<MTLBuffer> block_counts, uint32_t max_hot_blocks,
                                             bool use_ids) const
{
	const Entry *e = find_entry(w.format);
	if (!e || !e->ops.encode_matmul_blocks)
		return -ENOTSUP;
	return e->ops.encode_matmul_blocks(e->state, enc, x, n_tokens, w, dummy_buf, y,
	                                   y_stride_floats, n_blocks, block_flags, block_ids,
	                                   block_counts, max_hot_blocks, use_ids);
}

int MetalQuantRegistry::encode_moe_gate_up(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                                           const MetalExpertWeight &gate_w,
                                           const MetalExpertWeight &up_w, bool fused_gate_up,
                                           id<MTLBuffer> expert_ids, id<MTLBuffer> moe_act,
                                           uint32_t n_tokens, uint32_t top_k, uint32_t d_model,
                                           uint32_t d_ff_exp, uint32_t exp_start,
                                           uint32_t exp_end) const
{
	if (!fused_gate_up && gate_w.format != up_w.format)
		return -ENOTSUP;
	const Entry *e = find_entry(gate_w.format);
	if (!e || !e->ops.encode_moe_gate_up)
		return -ENOTSUP;
	return e->ops.encode_moe_gate_up(e->state, enc, x, gate_w, up_w, fused_gate_up, expert_ids,
	                                 moe_act, n_tokens, top_k, d_model, d_ff_exp, exp_start,
	                                 exp_end);
}

int MetalQuantRegistry::encode_moe_down(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> moe_act,
                                        const MetalExpertWeight &down_w, id<MTLBuffer> expert_ids,
                                        id<MTLBuffer> expert_weights, id<MTLBuffer> out_buf,
                                        uint32_t n_tokens, uint32_t top_k, uint32_t d_ff_exp,
                                        uint32_t d_model, uint32_t exp_start,
                                        uint32_t exp_end) const
{
	const Entry *e = find_entry(down_w.format);
	if (!e || !e->ops.encode_moe_down)
		return -ENOTSUP;
	return e->ops.encode_moe_down(e->state, enc, moe_act, down_w, expert_ids, expert_weights,
	                              out_buf, n_tokens, top_k, d_ff_exp, d_model, exp_start,
	                              exp_end);
}

int MetalQuantRegistry::encode_moe_gate_up_situ(
	id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, const MetalExpertWeight &gate_up_w,
	id<MTLBuffer> gate_up_scale, id<MTLBuffer> expert_ids, id<MTLBuffer> moe_act,
	uint32_t n_tokens, uint32_t top_k, uint32_t d_model, uint32_t d_ff_exp, uint32_t exp_start,
	uint32_t exp_end, float beta, float linear_beta) const
{
	const Entry *e = find_entry(gate_up_w.format);
	if (!e || !e->ops.encode_moe_gate_up_situ)
		return -ENOTSUP;
	return e->ops.encode_moe_gate_up_situ(e->state, enc, x, gate_up_w, gate_up_scale,
	                                      expert_ids, moe_act, n_tokens, top_k, d_model,
	                                      d_ff_exp, exp_start, exp_end, beta, linear_beta);
}

int MetalQuantRegistry::encode_moe_grouped_gate_up(
	id<MTLComputeCommandEncoder> enc, id<MTLBuffer> sorted_x, const MetalExpertWeight &gate_w,
	const MetalExpertWeight &up_w, bool fused_gate_up, id<MTLBuffer> tile_map,
	id<MTLBuffer> indirect_args, id<MTLBuffer> sorted_act, uint32_t d_model, uint32_t d_ff_exp,
	MatmulPath matmul_path, uint32_t max_sorted_rows) const
{
	if (!fused_gate_up && gate_w.format != up_w.format)
		return -ENOTSUP;
	const Entry *e = find_entry(gate_w.format);
	if (!e || !e->ops.encode_moe_grouped_gate_up)
		return -ENOTSUP;
	return e->ops.encode_moe_grouped_gate_up(e->state, enc, sorted_x, gate_w, up_w,
	                                         fused_gate_up, tile_map, indirect_args, sorted_act,
	                                         d_model, d_ff_exp, matmul_path, max_sorted_rows);
}

int MetalQuantRegistry::encode_moe_grouped_gate_up_situ(
	id<MTLComputeCommandEncoder> enc, id<MTLBuffer> sorted_x,
	const MetalExpertWeight &gate_up_w, id<MTLBuffer> gate_up_scale, id<MTLBuffer> tile_map,
	id<MTLBuffer> indirect_args, id<MTLBuffer> sorted_act, uint32_t d_model, uint32_t d_ff_exp,
	uint32_t exp_start, float beta, float linear_beta, MatmulPath matmul_path) const
{
	const Entry *e = find_entry(gate_up_w.format);
	if (!e || !e->ops.encode_moe_grouped_gate_up_situ)
		return -ENOTSUP;
	return e->ops.encode_moe_grouped_gate_up_situ(
		e->state, enc, sorted_x, gate_up_w, gate_up_scale, tile_map, indirect_args,
		sorted_act, d_model, d_ff_exp, exp_start, beta, linear_beta, matmul_path);
}

int MetalQuantRegistry::encode_moe_grouped_down(
	id<MTLComputeCommandEncoder> enc, id<MTLBuffer> sorted_act, const MetalExpertWeight &down_w,
	id<MTLBuffer> tile_map, id<MTLBuffer> indirect_args, id<MTLBuffer> sorted_out,
	uint32_t d_ff_exp, uint32_t d_model, MatmulPath matmul_path, uint32_t max_sorted_rows) const
{
	const Entry *e = find_entry(down_w.format);
	if (!e || !e->ops.encode_moe_grouped_down)
		return -ENOTSUP;
	return e->ops.encode_moe_grouped_down(e->state, enc, sorted_act, down_w, tile_map,
	                                      indirect_args, sorted_out, d_ff_exp, d_model,
	                                      matmul_path, max_sorted_rows);
}

int make_f16_metal_weight(id<MTLBuffer> buf, uint32_t K, uint32_t R, MetalWeight &out)
{
	out.release();
	if (buf == nil || K == 0u || R == 0u)
		return -EINVAL;
	const uint64_t row_bytes64 = static_cast<uint64_t>(K) * sizeof(uint16_t);
	uint64_t plane_bytes64 = 0u;
	if (row_bytes64 > std::numeric_limits<uint32_t>::max() ||
	    __builtin_mul_overflow(static_cast<uint64_t>(R), row_bytes64, &plane_bytes64) ||
	    plane_bytes64 > std::numeric_limits<size_t>::max() ||
	    [buf length] < static_cast<NSUInteger>(plane_bytes64)) {
		return -EINVAL;
	}
	out.format = WeightFormat::GgmlBlock;
	out.type = GgmlType::F16;
	out.n_planes = 1u;
	out.plane_dtypes[0] = PlaneDtype::RawBlock;
	out.plane_layouts[0] = PlaneLayout::RowMajor;
	out.bufs[0] = buf;
	out.row_bytes[0] = static_cast<uint32_t>(row_bytes64);
	out.plane_bytes[0] = static_cast<size_t>(plane_bytes64);
	out.K = K;
	out.R = R;
	return 0;
}

} /* namespace cinder */
