/*
 * Cinder: engine/metal_quant_ops.mm
 *
 * Built-in Metal 4 quantization handlers for WeightFormat::GgmlBlock (1-plane)
 * and WeightFormat::MlxAffine (zero-copy 3-plane), owned by MetalQuantRegistry
 * (-fno-objc-arc, manual retain/release).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_quant_ops.h"
#include "kernels/metal_params.h"

#include <cerrno>
#include <cstdio>
#include <memory>

namespace cinder {
namespace {

inline void release_pso(id<MTLComputePipelineState> &pso)
{
	if (pso != nil) {
		[pso release];
		pso = nil;
	}
}

id<MTLComputePipelineState> make_pso(id<MTLDevice> device,
				     id<MTLLibrary> library,
				     const char *fn_name)
{
	NSString *name = [NSString stringWithUTF8String:fn_name];
	id<MTLFunction> fn = [library newFunctionWithName:name];
	if (fn == nil) {
		std::fprintf(stderr, "MetalQuantRegistry: kernel function '%s' not found\n", fn_name);
		return nil;
	}
	NSError *err = nil;
	id<MTLComputePipelineState> pso =
		[device newComputePipelineStateWithFunction:fn error:&err];
	[fn release];
	if (pso == nil) {
		const char *desc = err != nil ? [[err localizedDescription] UTF8String]
					      : "unknown error";
		std::fprintf(stderr, "MetalQuantRegistry: PSO '%s' failed: %s\n", fn_name, desc);
	}
	return pso;
}

/* -------------------------------------------------------------------------- */
/* Built-in handler 1: WeightFormat::GgmlBlock (11 pure GGML block types)     */
/* -------------------------------------------------------------------------- */

struct GgmlMetalState {
	id<MTLComputePipelineState> pso_embed         = nil;

	id<MTLComputePipelineState> pso_matmul_f32    = nil;
	id<MTLComputePipelineState> pso_matmul_f16    = nil;
	id<MTLComputePipelineState> pso_matmul_bf16   = nil;
	id<MTLComputePipelineState> pso_matmul_q4_0   = nil;
	id<MTLComputePipelineState> pso_matmul_q5_0   = nil;
	id<MTLComputePipelineState> pso_matmul_q5_1   = nil;
	id<MTLComputePipelineState> pso_matmul_q8_0   = nil;
	id<MTLComputePipelineState> pso_matmul_q4_k   = nil;
	id<MTLComputePipelineState> pso_matmul_q5_k   = nil;
	id<MTLComputePipelineState> pso_matmul_q6_k   = nil;
	id<MTLComputePipelineState> pso_matmul_iq4_nl = nil;

	id<MTLComputePipelineState> pso_moe_gu_f32     = nil;
	id<MTLComputePipelineState> pso_moe_gu_f16     = nil;
	id<MTLComputePipelineState> pso_moe_gu_bf16    = nil;
	id<MTLComputePipelineState> pso_moe_gu_q4_0    = nil;
	id<MTLComputePipelineState> pso_moe_gu_q5_0    = nil;
	id<MTLComputePipelineState> pso_moe_gu_q5_1    = nil;
	id<MTLComputePipelineState> pso_moe_gu_q8_0    = nil;
	id<MTLComputePipelineState> pso_moe_gu_q4_k    = nil;
	id<MTLComputePipelineState> pso_moe_gu_q5_k    = nil;
	id<MTLComputePipelineState> pso_moe_gu_q6_k    = nil;
	id<MTLComputePipelineState> pso_moe_gu_iq4_nl  = nil;
	id<MTLComputePipelineState> pso_moe_gu_generic = nil;

	id<MTLComputePipelineState> pso_moe_down_f32    = nil;
	id<MTLComputePipelineState> pso_moe_down_f16    = nil;
	id<MTLComputePipelineState> pso_moe_down_bf16   = nil;
	id<MTLComputePipelineState> pso_moe_down_q4_0   = nil;
	id<MTLComputePipelineState> pso_moe_down_q5_0   = nil;
	id<MTLComputePipelineState> pso_moe_down_q5_1   = nil;
	id<MTLComputePipelineState> pso_moe_down_q8_0   = nil;
	id<MTLComputePipelineState> pso_moe_down_q4_k   = nil;
	id<MTLComputePipelineState> pso_moe_down_q5_k   = nil;
	id<MTLComputePipelineState> pso_moe_down_q6_k   = nil;
	id<MTLComputePipelineState> pso_moe_down_iq4_nl = nil;
};

struct GgmlPsoSpec {
	const char *name;
	id<MTLComputePipelineState> GgmlMetalState::*slot;
};

const GgmlPsoSpec kGgmlPsoSpecs[] = {
	{"embed_lookup",                     &GgmlMetalState::pso_embed},
	{"matmul_f32",                       &GgmlMetalState::pso_matmul_f32},
	{"matmul_f16",                       &GgmlMetalState::pso_matmul_f16},
	{"matmul_bf16",                      &GgmlMetalState::pso_matmul_bf16},
	{"matmul_q4_0",                      &GgmlMetalState::pso_matmul_q4_0},
	{"matmul_q5_0",                      &GgmlMetalState::pso_matmul_q5_0},
	{"matmul_q5_1",                      &GgmlMetalState::pso_matmul_q5_1},
	{"matmul_q8_0",                      &GgmlMetalState::pso_matmul_q8_0},
	{"matmul_q4_k",                      &GgmlMetalState::pso_matmul_q4_k},
	{"matmul_q5_k",                      &GgmlMetalState::pso_matmul_q5_k},
	{"matmul_q6_k",                      &GgmlMetalState::pso_matmul_q6_k},
	{"matmul_iq4_nl",                    &GgmlMetalState::pso_matmul_iq4_nl},
	{"moe_gate_up_swiglu_f32",           &GgmlMetalState::pso_moe_gu_f32},
	{"moe_gate_up_swiglu_f16",           &GgmlMetalState::pso_moe_gu_f16},
	{"moe_gate_up_swiglu_bf16",          &GgmlMetalState::pso_moe_gu_bf16},
	{"moe_gate_up_swiglu_q4_0",          &GgmlMetalState::pso_moe_gu_q4_0},
	{"moe_gate_up_swiglu_q5_0",          &GgmlMetalState::pso_moe_gu_q5_0},
	{"moe_gate_up_swiglu_q5_1",          &GgmlMetalState::pso_moe_gu_q5_1},
	{"moe_gate_up_swiglu_q8_0",          &GgmlMetalState::pso_moe_gu_q8_0},
	{"moe_gate_up_swiglu_q4_k",          &GgmlMetalState::pso_moe_gu_q4_k},
	{"moe_gate_up_swiglu_q5_k",          &GgmlMetalState::pso_moe_gu_q5_k},
	{"moe_gate_up_swiglu_q6_k",          &GgmlMetalState::pso_moe_gu_q6_k},
	{"moe_gate_up_swiglu_iq4_nl",        &GgmlMetalState::pso_moe_gu_iq4_nl},
	{"moe_gate_up_swiglu_generic",       &GgmlMetalState::pso_moe_gu_generic},
	{"moe_down_weighted_reduce_f32",     &GgmlMetalState::pso_moe_down_f32},
	{"moe_down_weighted_reduce_f16",     &GgmlMetalState::pso_moe_down_f16},
	{"moe_down_weighted_reduce_bf16",    &GgmlMetalState::pso_moe_down_bf16},
	{"moe_down_weighted_reduce_q4_0",    &GgmlMetalState::pso_moe_down_q4_0},
	{"moe_down_weighted_reduce_q5_0",    &GgmlMetalState::pso_moe_down_q5_0},
	{"moe_down_weighted_reduce_q5_1",    &GgmlMetalState::pso_moe_down_q5_1},
	{"moe_down_weighted_reduce_q8_0",    &GgmlMetalState::pso_moe_down_q8_0},
	{"moe_down_weighted_reduce_q4_k",    &GgmlMetalState::pso_moe_down_q4_k},
	{"moe_down_weighted_reduce_q5_k",    &GgmlMetalState::pso_moe_down_q5_k},
	{"moe_down_weighted_reduce_q6_k",    &GgmlMetalState::pso_moe_down_q6_k},
	{"moe_down_weighted_reduce_iq4_nl",  &GgmlMetalState::pso_moe_down_iq4_nl},
};

void ggml_release_pipelines(void *raw)
{
	auto *st = static_cast<GgmlMetalState *>(raw);
	if (!st)
		return;
	for (const auto &spec : kGgmlPsoSpecs)
		release_pso(st->*(spec.slot));
}

int ggml_init_pipelines(void *raw, id<MTLDevice> device, id<MTLLibrary> library)
{
	auto *st = static_cast<GgmlMetalState *>(raw);
	if (!st || device == nil || library == nil)
		return -EINVAL;
	ggml_release_pipelines(st);
	for (const auto &spec : kGgmlPsoSpecs) {
		st->*(spec.slot) = make_pso(device, library, spec.name);
		if (st->*(spec.slot) == nil) {
			ggml_release_pipelines(st);
			return -EINVAL;
		}
	}
	return 0;
}

id<MTLComputePipelineState> ggml_matmul_pso(const GgmlMetalState *st, GgmlType t)
{
	switch (t) {
	case GgmlType::F32:    return st->pso_matmul_f32;
	case GgmlType::F16:    return st->pso_matmul_f16;
	case GgmlType::BF16:   return st->pso_matmul_bf16;
	case GgmlType::Q4_0:   return st->pso_matmul_q4_0;
	case GgmlType::Q5_0:   return st->pso_matmul_q5_0;
	case GgmlType::Q5_1:   return st->pso_matmul_q5_1;
	case GgmlType::Q8_0:   return st->pso_matmul_q8_0;
	case GgmlType::Q4_K:   return st->pso_matmul_q4_k;
	case GgmlType::Q5_K:   return st->pso_matmul_q5_k;
	case GgmlType::Q6_K:   return st->pso_matmul_q6_k;
	case GgmlType::IQ4_NL: return st->pso_matmul_iq4_nl;
	default:               return nil;
	}
}

id<MTLComputePipelineState> ggml_moe_gu_pso(const GgmlMetalState *st, GgmlType t)
{
	switch (t) {
	case GgmlType::F32:    return st->pso_moe_gu_f32;
	case GgmlType::F16:    return st->pso_moe_gu_f16;
	case GgmlType::BF16:   return st->pso_moe_gu_bf16;
	case GgmlType::Q4_0:   return st->pso_moe_gu_q4_0;
	case GgmlType::Q5_0:   return st->pso_moe_gu_q5_0;
	case GgmlType::Q5_1:   return st->pso_moe_gu_q5_1;
	case GgmlType::Q8_0:   return st->pso_moe_gu_q8_0;
	case GgmlType::Q4_K:   return st->pso_moe_gu_q4_k;
	case GgmlType::Q5_K:   return st->pso_moe_gu_q5_k;
	case GgmlType::Q6_K:   return st->pso_moe_gu_q6_k;
	case GgmlType::IQ4_NL: return st->pso_moe_gu_iq4_nl;
	default:               return nil;
	}
}

id<MTLComputePipelineState> ggml_moe_down_pso(const GgmlMetalState *st, GgmlType t)
{
	switch (t) {
	case GgmlType::F32:    return st->pso_moe_down_f32;
	case GgmlType::F16:    return st->pso_moe_down_f16;
	case GgmlType::BF16:   return st->pso_moe_down_bf16;
	case GgmlType::Q4_0:   return st->pso_moe_down_q4_0;
	case GgmlType::Q5_0:   return st->pso_moe_down_q5_0;
	case GgmlType::Q5_1:   return st->pso_moe_down_q5_1;
	case GgmlType::Q8_0:   return st->pso_moe_down_q8_0;
	case GgmlType::Q4_K:   return st->pso_moe_down_q4_k;
	case GgmlType::Q5_K:   return st->pso_moe_down_q5_k;
	case GgmlType::Q6_K:   return st->pso_moe_down_q6_k;
	case GgmlType::IQ4_NL: return st->pso_moe_down_iq4_nl;
	default:               return nil;
	}
}

int ggml_validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert)
{
	if (wb.n_planes != 1u || K == 0u || R == 0u ||
	    wb.planes[0].layout != PlaneLayout::RowMajor)
		return -EINVAL;
	if (!ggml_type_supported(wb.ggml_type))
		return -ENOTSUP;
	const size_t min_rb = ggml_row_nbytes(wb.ggml_type, K);
	if (min_rb == 0u || static_cast<size_t>(wb.planes[0].row_bytes) < min_rb)
		return -EINVAL;
	if (is_expert) {
		uint64_t min_str = 0u;
		if (__builtin_mul_overflow(static_cast<uint64_t>(R),
					   static_cast<uint64_t>(wb.planes[0].row_bytes),
					   &min_str))
			return -EINVAL;
		if (wb.planes[0].expert_stride != 0u && wb.planes[0].expert_stride < min_str)
			return -EINVAL;
	}
	return 0;
}

bool ggml_supports_weight(const void *raw, const MetalWeight &w)
{
	const auto *st = static_cast<const GgmlMetalState *>(raw);
	if (!st || w.format != WeightFormat::GgmlBlock || w.n_planes != 1u ||
	    w.plane_layouts[0] != PlaneLayout::RowMajor ||
	    w.bufs[0] == nil || w.K == 0u || ggml_matmul_pso(st, w.type) == nil)
		return false;
	const size_t min_rb = ggml_row_nbytes(w.type, w.K);
	return min_rb > 0u && static_cast<size_t>(w.row_bytes[0]) >= min_rb;
}

bool ggml_supports_expert_weight(const void *raw, const MetalExpertWeight &w)
{
	const auto *st = static_cast<const GgmlMetalState *>(raw);
	if (!st || w.format != WeightFormat::GgmlBlock)
		return false;
	if (ggml_moe_down_pso(st, w.type) == nil)
		return false;
	if (w.n_experts == 0u)
		return true;
	const size_t min_rb = ggml_row_nbytes(w.type, w.K);
	uint64_t min_stride = 0u;
	if (w.n_planes != 1u || w.plane_layouts[0] != PlaneLayout::RowMajor ||
	    w.bufs[0] == nil || w.K == 0u || w.R == 0u ||
	    min_rb == 0u || static_cast<size_t>(w.row_bytes[0]) < min_rb ||
	    __builtin_mul_overflow(static_cast<uint64_t>(w.R),
				   static_cast<uint64_t>(w.row_bytes[0]), &min_stride))
		return false;
	return w.expert_stride[0] >= min_stride;
}

int ggml_encode_embed(const void *raw,
		      id<MTLComputeCommandEncoder> enc,
		      const MetalWeight &emb,
		      const int32_t *token_ids_inline,
		      id<MTLBuffer> token_ids_buf,
		      id<MTLBuffer> out_buf,
		      uint32_t n_tokens,
		      uint32_t d_model)
{
	const auto *st = static_cast<const GgmlMetalState *>(raw);
	if (!st || st->pso_embed == nil || enc == nil || out_buf == nil ||
	    n_tokens == 0u || d_model == 0u || d_model != emb.K ||
	    !ggml_supports_weight(raw, emb))
		return -EINVAL;
	if (!token_ids_inline && token_ids_buf == nil)
		return -EINVAL;
	if (token_ids_inline &&
	    static_cast<uint64_t>(n_tokens) * sizeof(int32_t) > 4096u)
		return -EINVAL;

	EmbedParams p{};
	p.n_tokens  = n_tokens;
	p.d_model   = d_model;
	p.row_bytes = emb.row_bytes[0];
	p.ggml_type = static_cast<uint32_t>(emb.type);

	[enc setComputePipelineState:st->pso_embed];
	[enc setBuffer:emb.bufs[0] offset:0 atIndex:0];
	if (token_ids_inline) {
		[enc setBytes:token_ids_inline
		       length:static_cast<NSUInteger>(n_tokens) * sizeof(int32_t)
		      atIndex:1];
	} else {
		[enc setBuffer:token_ids_buf offset:0 atIndex:1];
	}
	[enc setBuffer:out_buf offset:0 atIndex:2];
	[enc setBytes:&p length:sizeof(p) atIndex:3];

	[enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1u, 1u)
	    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	return 0;
}

int ggml_encode_matmul(const void *raw,
		       id<MTLComputeCommandEncoder> enc,
		       id<MTLBuffer> x,
		       size_t x_byte_offset,
		       uint32_t n_tokens,
		       const MetalWeight &w,
		       id<MTLBuffer> bias,
		       id<MTLBuffer> dummy_buf,
		       id<MTLBuffer> y)
{
	const auto *st = static_cast<const GgmlMetalState *>(raw);
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	if (!st || enc == nil || x == nil || y == nil || dummy_buf == nil ||
	    !ggml_supports_weight(raw, w))
		return -EINVAL;

	id<MTLComputePipelineState> pso = ggml_matmul_pso(st, w.type);
	if (pso == nil)
		return -ENOTSUP;

	MatmulParams p{};
	p.n_tokens  = n_tokens;
	p.K         = w.K;
	p.R         = w.R;
	p.row_bytes = w.row_bytes[0];
	p.has_bias  = (bias != nil) ? 1u : 0u;

	[enc setComputePipelineState:pso];
	[enc setBuffer:x offset:static_cast<NSUInteger>(x_byte_offset) atIndex:0];
	[enc setBuffer:w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:(bias != nil ? bias : dummy_buf) offset:0 atIndex:2];
	[enc setBuffer:y offset:0 atIndex:3];
	[enc setBytes:&p length:sizeof(p) atIndex:4];

	const uint32_t row_tgs = (w.R + 3u) / 4u;
	const uint32_t tok_tgs = (n_tokens + 3u) / 4u;
	[enc dispatchThreadgroups:MTLSizeMake(row_tgs, tok_tgs, 1u)
	    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	return 0;
}

int ggml_encode_moe_gate_up(const void *raw,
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
			    uint32_t exp_end)
{
	const auto *st = static_cast<const GgmlMetalState *>(raw);
	if (!st || enc == nil || x == nil || expert_ids == nil || moe_act == nil ||
	    n_tokens == 0u || top_k == 0u || d_model == 0u || d_ff_exp == 0u)
		return -EINVAL;

	const MetalExpertWeight &u_ref = fused_gate_up ? gate_w : up_w;
	if (!ggml_supports_expert_weight(raw, gate_w) || !ggml_supports_expert_weight(raw, u_ref))
		return -EINVAL;
	if (gate_w.bufs[0] == nil || u_ref.bufs[0] == nil)
		return -EINVAL;
	if (exp_start >= exp_end ||
	    (exp_end - exp_start) > gate_w.n_experts ||
	    (exp_end - exp_start) > u_ref.n_experts)
		return -EINVAL;
	if (gate_w.K != d_model || u_ref.K != d_model)
		return -EINVAL;
	if (fused_gate_up
		? (static_cast<uint64_t>(gate_w.R) < 2ULL * static_cast<uint64_t>(d_ff_exp))
		: (gate_w.R < d_ff_exp || u_ref.R < d_ff_exp))
		return -EINVAL;

	MoeGateUpParams gp{};
	gp.gate_exp_stride = gate_w.expert_stride[0];
	gp.up_exp_stride   = u_ref.expert_stride[0];
	gp.up_base_offset  = fused_gate_up
			     ? (static_cast<uint64_t>(d_ff_exp) * gate_w.row_bytes[0])
			     : 0u;
	gp.n_tokens        = n_tokens;
	gp.top_k           = top_k;
	gp.d_model         = d_model;
	gp.d_ff_exp        = d_ff_exp;
	gp.gate_row_bytes  = gate_w.row_bytes[0];
	gp.up_row_bytes    = u_ref.row_bytes[0];
	gp.exp_start       = exp_start;
	gp.exp_end         = exp_end;
	gp.gate_type       = static_cast<uint32_t>(gate_w.type);
	gp.up_type         = static_cast<uint32_t>(u_ref.type);

	id<MTLComputePipelineState> pso = (gate_w.type == u_ref.type)
					  ? ggml_moe_gu_pso(st, gate_w.type)
					  : st->pso_moe_gu_generic;
	if (pso == nil)
		return -ENOTSUP;

	[enc setComputePipelineState:pso];
	[enc setBuffer:x offset:0 atIndex:0];
	[enc setBuffer:gate_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:u_ref.bufs[0] offset:0 atIndex:2];
	[enc setBuffer:expert_ids offset:0 atIndex:3];
	[enc setBuffer:moe_act offset:0 atIndex:4];
	[enc setBytes:&gp length:sizeof(gp) atIndex:5];

	const uint32_t row_tgs = (d_ff_exp + 3u) / 4u;
	[enc dispatchThreadgroups:MTLSizeMake(row_tgs, n_tokens * top_k, 1u)
	    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	return 0;
}

int ggml_encode_moe_down(const void *raw,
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
			 uint32_t exp_end)
{
	const auto *st = static_cast<const GgmlMetalState *>(raw);
	if (!st || enc == nil || moe_act == nil || expert_ids == nil ||
	    expert_weights == nil || out_buf == nil ||
	    n_tokens == 0u || top_k == 0u || d_ff_exp == 0u || d_model == 0u)
		return -EINVAL;
	if (!ggml_supports_expert_weight(raw, down_w) || down_w.bufs[0] == nil)
		return -EINVAL;
	if (exp_start >= exp_end || (exp_end - exp_start) > down_w.n_experts)
		return -EINVAL;
	if (down_w.K != d_ff_exp || down_w.R < d_model)
		return -EINVAL;

	id<MTLComputePipelineState> pso = ggml_moe_down_pso(st, down_w.type);
	if (pso == nil)
		return -ENOTSUP;

	MoeDownParams dp{};
	dp.down_exp_stride = down_w.expert_stride[0];
	dp.n_tokens        = n_tokens;
	dp.top_k           = top_k;
	dp.d_ff_exp        = d_ff_exp;
	dp.d_model         = d_model;
	dp.down_row_bytes  = down_w.row_bytes[0];
	dp.exp_start       = exp_start;
	dp.exp_end         = exp_end;
	dp.pad             = 0u;

	[enc setComputePipelineState:pso];
	[enc setBuffer:moe_act offset:0 atIndex:0];
	[enc setBuffer:down_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:expert_ids offset:0 atIndex:2];
	[enc setBuffer:expert_weights offset:0 atIndex:3];
	[enc setBuffer:out_buf offset:0 atIndex:4];
	[enc setBytes:&dp length:sizeof(dp) atIndex:5];

	const uint32_t row_tgs = (d_model + 3u) / 4u;
	[enc dispatchThreadgroups:MTLSizeMake(row_tgs, n_tokens, 1u)
	    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	return 0;
}

/* -------------------------------------------------------------------------- */
/* Built-in handler 2: WeightFormat::MlxAffine (zero-copy 3-plane)            */
/* -------------------------------------------------------------------------- */

struct MlxMetalState {
	id<MTLComputePipelineState> pso_embed = nil;

	id<MTLComputePipelineState> pso_matmul_q4_g32  = nil;
	id<MTLComputePipelineState> pso_matmul_q4_g64  = nil;
	id<MTLComputePipelineState> pso_matmul_q4_g128 = nil;
	id<MTLComputePipelineState> pso_matmul_q8_g32  = nil;
	id<MTLComputePipelineState> pso_matmul_q8_g64  = nil;
	id<MTLComputePipelineState> pso_matmul_q8_g128 = nil;

	id<MTLComputePipelineState> pso_moe_gu_q4_g32  = nil;
	id<MTLComputePipelineState> pso_moe_gu_q4_g64  = nil;
	id<MTLComputePipelineState> pso_moe_gu_q4_g128 = nil;
	id<MTLComputePipelineState> pso_moe_gu_q8_g32  = nil;
	id<MTLComputePipelineState> pso_moe_gu_q8_g64  = nil;
	id<MTLComputePipelineState> pso_moe_gu_q8_g128 = nil;
	id<MTLComputePipelineState> pso_moe_gu_generic = nil;

	id<MTLComputePipelineState> pso_moe_down_q4_g32  = nil;
	id<MTLComputePipelineState> pso_moe_down_q4_g64  = nil;
	id<MTLComputePipelineState> pso_moe_down_q4_g128 = nil;
	id<MTLComputePipelineState> pso_moe_down_q8_g32  = nil;
	id<MTLComputePipelineState> pso_moe_down_q8_g64  = nil;
	id<MTLComputePipelineState> pso_moe_down_q8_g128 = nil;
};

struct MlxPsoSpec {
	const char *name;
	id<MTLComputePipelineState> MlxMetalState::*slot;
};

const MlxPsoSpec kMlxPsoSpecs[] = {
	{"embed_lookup_mlx",                     &MlxMetalState::pso_embed},
	{"matmul_mlx_q4_g32",                    &MlxMetalState::pso_matmul_q4_g32},
	{"matmul_mlx_q4_g64",                    &MlxMetalState::pso_matmul_q4_g64},
	{"matmul_mlx_q4_g128",                   &MlxMetalState::pso_matmul_q4_g128},
	{"matmul_mlx_q8_g32",                    &MlxMetalState::pso_matmul_q8_g32},
	{"matmul_mlx_q8_g64",                    &MlxMetalState::pso_matmul_q8_g64},
	{"matmul_mlx_q8_g128",                   &MlxMetalState::pso_matmul_q8_g128},
	{"moe_gate_up_swiglu_mlx_q4_g32",        &MlxMetalState::pso_moe_gu_q4_g32},
	{"moe_gate_up_swiglu_mlx_q4_g64",        &MlxMetalState::pso_moe_gu_q4_g64},
	{"moe_gate_up_swiglu_mlx_q4_g128",       &MlxMetalState::pso_moe_gu_q4_g128},
	{"moe_gate_up_swiglu_mlx_q8_g32",        &MlxMetalState::pso_moe_gu_q8_g32},
	{"moe_gate_up_swiglu_mlx_q8_g64",        &MlxMetalState::pso_moe_gu_q8_g64},
	{"moe_gate_up_swiglu_mlx_q8_g128",       &MlxMetalState::pso_moe_gu_q8_g128},
	{"moe_gate_up_swiglu_mlx_generic",       &MlxMetalState::pso_moe_gu_generic},
	{"moe_down_weighted_reduce_mlx_q4_g32",  &MlxMetalState::pso_moe_down_q4_g32},
	{"moe_down_weighted_reduce_mlx_q4_g64",  &MlxMetalState::pso_moe_down_q4_g64},
	{"moe_down_weighted_reduce_mlx_q4_g128", &MlxMetalState::pso_moe_down_q4_g128},
	{"moe_down_weighted_reduce_mlx_q8_g32",  &MlxMetalState::pso_moe_down_q8_g32},
	{"moe_down_weighted_reduce_mlx_q8_g64",  &MlxMetalState::pso_moe_down_q8_g64},
	{"moe_down_weighted_reduce_mlx_q8_g128", &MlxMetalState::pso_moe_down_q8_g128},
};

void mlx_release_pipelines(void *raw)
{
	auto *st = static_cast<MlxMetalState *>(raw);
	if (!st)
		return;
	for (const auto &spec : kMlxPsoSpecs)
		release_pso(st->*(spec.slot));
}

int mlx_init_pipelines(void *raw, id<MTLDevice> device, id<MTLLibrary> library)
{
	auto *st = static_cast<MlxMetalState *>(raw);
	if (!st || device == nil || library == nil)
		return -EINVAL;
	mlx_release_pipelines(st);
	for (const auto &spec : kMlxPsoSpecs) {
		st->*(spec.slot) = make_pso(device, library, spec.name);
		if (st->*(spec.slot) == nil) {
			mlx_release_pipelines(st);
			return -EINVAL;
		}
	}
	return 0;
}

id<MTLComputePipelineState> mlx_matmul_pso(const MlxMetalState *st, uint32_t bits, uint32_t gs)
{
	if (bits == 4u) {
		if (gs == 32u)  return st->pso_matmul_q4_g32;
		if (gs == 64u)  return st->pso_matmul_q4_g64;
		if (gs == 128u) return st->pso_matmul_q4_g128;
	} else if (bits == 8u) {
		if (gs == 32u)  return st->pso_matmul_q8_g32;
		if (gs == 64u)  return st->pso_matmul_q8_g64;
		if (gs == 128u) return st->pso_matmul_q8_g128;
	}
	return nil;
}

id<MTLComputePipelineState> mlx_moe_gu_pso(const MlxMetalState *st, uint32_t bits, uint32_t gs)
{
	if (bits == 4u) {
		if (gs == 32u)  return st->pso_moe_gu_q4_g32;
		if (gs == 64u)  return st->pso_moe_gu_q4_g64;
		if (gs == 128u) return st->pso_moe_gu_q4_g128;
	} else if (bits == 8u) {
		if (gs == 32u)  return st->pso_moe_gu_q8_g32;
		if (gs == 64u)  return st->pso_moe_gu_q8_g64;
		if (gs == 128u) return st->pso_moe_gu_q8_g128;
	}
	return nil;
}

id<MTLComputePipelineState> mlx_moe_down_pso(const MlxMetalState *st, uint32_t bits, uint32_t gs)
{
	if (bits == 4u) {
		if (gs == 32u)  return st->pso_moe_down_q4_g32;
		if (gs == 64u)  return st->pso_moe_down_q4_g64;
		if (gs == 128u) return st->pso_moe_down_q4_g128;
	} else if (bits == 8u) {
		if (gs == 32u)  return st->pso_moe_down_q8_g32;
		if (gs == 64u)  return st->pso_moe_down_q8_g64;
		if (gs == 128u) return st->pso_moe_down_q8_g128;
	}
	return nil;
}

bool mlx_quant_params_valid(uint32_t bits, uint32_t gs, uint32_t K)
{
	return (bits == 4u || bits == 8u) &&
	       (gs == 32u || gs == 64u || gs == 128u) &&
	       K > 0u && (K % gs) == 0u;
}

bool mlx_planes_geometry_valid(uint32_t bits,
			       uint32_t gs,
			       uint32_t K,
			       const PlaneDtype (&dtypes)[kMaxWeightPlanes],
			       const uint32_t (&row_bytes)[kMaxWeightPlanes])
{
	if (!mlx_quant_params_valid(bits, gs, K))
		return false;
	if (dtypes[0] != PlaneDtype::U32 ||
	    !plane_dtype_is_float(dtypes[1]) ||
	    !plane_dtype_is_float(dtypes[2]))
		return false;
	const uint64_t eb0 = static_cast<uint64_t>(plane_dtype_bytes(dtypes[0]));
	const uint64_t eb1 = static_cast<uint64_t>(plane_dtype_bytes(dtypes[1]));
	const uint64_t eb2 = static_cast<uint64_t>(plane_dtype_bytes(dtypes[2]));
	if (eb0 == 0u || eb1 == 0u || eb2 == 0u)
		return false;
	const uint64_t expected_w_rb = static_cast<uint64_t>(K / (32u / bits)) * eb0;
	const uint64_t n_groups      = static_cast<uint64_t>(K / gs);
	const uint64_t expected_s_rb = n_groups * eb1;
	const uint64_t expected_b_rb = n_groups * eb2;
	return row_bytes[0] >= expected_w_rb && (row_bytes[0] % eb0) == 0u &&
	       row_bytes[1] >= expected_s_rb && (row_bytes[1] % eb1) == 0u &&
	       row_bytes[2] >= expected_b_rb && (row_bytes[2] % eb2) == 0u;
}

int mlx_validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert)
{
	if (wb.n_planes != 3u || K == 0u || R == 0u)
		return -EINVAL;
	if (!((wb.bits == 4u || wb.bits == 8u) &&
	      (wb.group_size == 32u || wb.group_size == 64u || wb.group_size == 128u)))
		return -ENOTSUP;

	PlaneDtype dtypes[kMaxWeightPlanes]{};
	uint32_t   row_bytes[kMaxWeightPlanes]{};
	for (uint32_t p = 0u; p < 3u; p++) {
		if (wb.planes[p].layout != PlaneLayout::RowMajor)
			return -EINVAL;
		dtypes[p]    = wb.planes[p].dtype;
		row_bytes[p] = wb.planes[p].row_bytes;
	}
	if (!mlx_planes_geometry_valid(wb.bits, wb.group_size, K, dtypes, row_bytes))
		return -EINVAL;

	if (is_expert) {
		for (uint32_t p = 0u; p < 3u; p++) {
			const uint64_t eb = static_cast<uint64_t>(plane_dtype_bytes(dtypes[p]));
			uint64_t min_stride = 0u;
			if (eb == 0u ||
			    __builtin_mul_overflow(static_cast<uint64_t>(R),
						   static_cast<uint64_t>(row_bytes[p]),
						   &min_stride))
				return -EINVAL;
			const uint64_t stride = (wb.planes[p].expert_stride > 0u)
							? wb.planes[p].expert_stride
							: min_stride;
			if (stride < min_stride || (stride % eb) != 0u)
				return -EINVAL;
		}
	}
	return 0;
}

bool mlx_supports_weight(const void *raw, const MetalWeight &w)
{
	const auto *st = static_cast<const MlxMetalState *>(raw);
	return st && w.format == WeightFormat::MlxAffine && w.n_planes == 3u &&
	       w.plane_layouts[0] == PlaneLayout::RowMajor &&
	       w.plane_layouts[1] == PlaneLayout::RowMajor &&
	       w.plane_layouts[2] == PlaneLayout::RowMajor &&
	       w.bufs[0] != nil && w.bufs[1] != nil && w.bufs[2] != nil &&
	       mlx_planes_geometry_valid(w.bits, w.group_size, w.K, w.plane_dtypes, w.row_bytes) &&
	       mlx_matmul_pso(st, w.bits, w.group_size) != nil;
}

bool mlx_supports_expert_weight(const void *raw, const MetalExpertWeight &w)
{
	const auto *st = static_cast<const MlxMetalState *>(raw);
	if (!st || w.format != WeightFormat::MlxAffine)
		return false;
	if (mlx_moe_down_pso(st, w.bits, w.group_size) == nil ||
	    mlx_moe_gu_pso(st, w.bits, w.group_size) == nil)
		return false;
	if (w.n_experts == 0u)
		return true;
	if (w.n_planes != 3u || w.R == 0u ||
	    w.plane_layouts[0] != PlaneLayout::RowMajor ||
	    w.plane_layouts[1] != PlaneLayout::RowMajor ||
	    w.plane_layouts[2] != PlaneLayout::RowMajor ||
	    w.bufs[0] == nil || w.bufs[1] == nil || w.bufs[2] == nil ||
	    !mlx_planes_geometry_valid(w.bits, w.group_size, w.K, w.plane_dtypes, w.row_bytes))
		return false;
	for (uint32_t p = 0u; p < 3u; p++) {
		const uint64_t eb = static_cast<uint64_t>(plane_dtype_bytes(w.plane_dtypes[p]));
		uint64_t min_stride = 0u;
		if (eb == 0u ||
		    __builtin_mul_overflow(static_cast<uint64_t>(w.R),
					   static_cast<uint64_t>(w.row_bytes[p]), &min_stride) ||
		    w.expert_stride[p] < min_stride ||
		    (w.expert_stride[p] % eb) != 0u)
			return false;
	}
	return true;
}

int mlx_encode_embed(const void *raw,
		     id<MTLComputeCommandEncoder> enc,
		     const MetalWeight &emb,
		     const int32_t *token_ids_inline,
		     id<MTLBuffer> token_ids_buf,
		     id<MTLBuffer> out_buf,
		     uint32_t n_tokens,
		     uint32_t d_model)
{
	const auto *st = static_cast<const MlxMetalState *>(raw);
	if (!st || st->pso_embed == nil || enc == nil || out_buf == nil ||
	    n_tokens == 0u || d_model == 0u || d_model != emb.K ||
	    !mlx_supports_weight(raw, emb))
		return -EINVAL;
	if (!token_ids_inline && token_ids_buf == nil)
		return -EINVAL;
	if (token_ids_inline &&
	    static_cast<uint64_t>(n_tokens) * sizeof(int32_t) > 4096u)
		return -EINVAL;

	MlxEmbedParams p{};
	p.n_tokens    = n_tokens;
	p.d_model     = d_model;
	p.bits        = emb.bits;
	p.group_size  = emb.group_size;
	p.w_row_words = emb.row_bytes[0] >> 2;
	p.s_row_bytes = emb.row_bytes[1];
	p.b_row_bytes = emb.row_bytes[2];
	p.scale_dtype = static_cast<uint32_t>(emb.plane_dtypes[1]);
	p.bias_dtype  = static_cast<uint32_t>(emb.plane_dtypes[2]);
	p.pad         = 0u;

	[enc setComputePipelineState:st->pso_embed];
	[enc setBuffer:emb.bufs[0] offset:0 atIndex:0];
	[enc setBuffer:emb.bufs[1] offset:0 atIndex:1];
	[enc setBuffer:emb.bufs[2] offset:0 atIndex:2];
	if (token_ids_inline) {
		[enc setBytes:token_ids_inline
		       length:static_cast<NSUInteger>(n_tokens) * sizeof(int32_t)
		      atIndex:3];
	} else {
		[enc setBuffer:token_ids_buf offset:0 atIndex:3];
	}
	[enc setBuffer:out_buf offset:0 atIndex:4];
	[enc setBytes:&p length:sizeof(p) atIndex:5];

	[enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1u, 1u)
	    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	return 0;
}

int mlx_encode_matmul(const void *raw,
		      id<MTLComputeCommandEncoder> enc,
		      id<MTLBuffer> x,
		      size_t x_byte_offset,
		      uint32_t n_tokens,
		      const MetalWeight &w,
		      id<MTLBuffer> bias,
		      id<MTLBuffer> dummy_buf,
		      id<MTLBuffer> y)
{
	const auto *st = static_cast<const MlxMetalState *>(raw);
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	if (!st || enc == nil || x == nil || y == nil || dummy_buf == nil ||
	    !mlx_supports_weight(raw, w))
		return -EINVAL;

	id<MTLComputePipelineState> pso = mlx_matmul_pso(st, w.bits, w.group_size);
	if (pso == nil)
		return -ENOTSUP;

	MlxMatmulParams p{};
	p.n_tokens    = n_tokens;
	p.K           = w.K;
	p.R           = w.R;
	p.w_row_words = w.row_bytes[0] >> 2;
	p.s_row_bytes = w.row_bytes[1];
	p.b_row_bytes = w.row_bytes[2];
	p.scale_dtype = static_cast<uint32_t>(w.plane_dtypes[1]);
	p.bias_dtype  = static_cast<uint32_t>(w.plane_dtypes[2]);
	p.has_bias    = (bias != nil) ? 1u : 0u;
	p.pad         = 0u;

	[enc setComputePipelineState:pso];
	[enc setBuffer:x offset:static_cast<NSUInteger>(x_byte_offset) atIndex:0];
	[enc setBuffer:w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:w.bufs[2] offset:0 atIndex:3];
	[enc setBuffer:(bias != nil ? bias : dummy_buf) offset:0 atIndex:4];
	[enc setBuffer:y offset:0 atIndex:5];
	[enc setBytes:&p length:sizeof(p) atIndex:6];

	const uint32_t row_tgs = (w.R + 3u) / 4u;
	const uint32_t tok_tgs = (n_tokens + 3u) / 4u;
	[enc dispatchThreadgroups:MTLSizeMake(row_tgs, tok_tgs, 1u)
	    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	return 0;
}

int mlx_encode_moe_gate_up(const void *raw,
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
			   uint32_t exp_end)
{
	const auto *st = static_cast<const MlxMetalState *>(raw);
	if (!st || enc == nil || x == nil || expert_ids == nil || moe_act == nil ||
	    n_tokens == 0u || top_k == 0u || d_model == 0u || d_ff_exp == 0u)
		return -EINVAL;

	const MetalExpertWeight &u_ref = fused_gate_up ? gate_w : up_w;
	if (!mlx_supports_expert_weight(raw, gate_w) || !mlx_supports_expert_weight(raw, u_ref))
		return -EINVAL;
	if (gate_w.bufs[0] == nil || u_ref.bufs[0] == nil)
		return -EINVAL;
	if (exp_start >= exp_end ||
	    (exp_end - exp_start) > gate_w.n_experts ||
	    (exp_end - exp_start) > u_ref.n_experts)
		return -EINVAL;
	if (gate_w.K != d_model || u_ref.K != d_model)
		return -EINVAL;
	if (fused_gate_up
		? (static_cast<uint64_t>(gate_w.R) < 2ULL * static_cast<uint64_t>(d_ff_exp))
		: (gate_w.R < d_ff_exp || u_ref.R < d_ff_exp))
		return -EINVAL;

	MlxMoeGateUpParams gp{};
	gp.gate_w_exp_words = gate_w.expert_stride[0] >> 2;
	gp.gate_s_exp_bytes = gate_w.expert_stride[1];
	gp.gate_b_exp_bytes = gate_w.expert_stride[2];
	gp.up_w_exp_words   = u_ref.expert_stride[0] >> 2;
	gp.up_s_exp_bytes   = u_ref.expert_stride[1];
	gp.up_b_exp_bytes   = u_ref.expert_stride[2];
	gp.n_tokens         = n_tokens;
	gp.top_k            = top_k;
	gp.d_model          = d_model;
	gp.d_ff_exp         = d_ff_exp;
	gp.up_row_offset    = fused_gate_up ? d_ff_exp : 0u;
	gp.exp_start        = exp_start;
	gp.exp_end          = exp_end;
	gp.gate_w_row_words = gate_w.row_bytes[0] >> 2;
	gp.gate_s_row_bytes = gate_w.row_bytes[1];
	gp.gate_b_row_bytes = gate_w.row_bytes[2];
	gp.gate_scale_dtype = static_cast<uint32_t>(gate_w.plane_dtypes[1]);
	gp.gate_bias_dtype  = static_cast<uint32_t>(gate_w.plane_dtypes[2]);
	gp.gate_bits        = gate_w.bits;
	gp.gate_group_size  = gate_w.group_size;
	gp.up_w_row_words   = u_ref.row_bytes[0] >> 2;
	gp.up_s_row_bytes   = u_ref.row_bytes[1];
	gp.up_b_row_bytes   = u_ref.row_bytes[2];
	gp.up_scale_dtype   = static_cast<uint32_t>(u_ref.plane_dtypes[1]);
	gp.up_bias_dtype    = static_cast<uint32_t>(u_ref.plane_dtypes[2]);
	gp.up_bits          = u_ref.bits;
	gp.up_group_size    = u_ref.group_size;
	gp.pad              = 0u;

	const bool same_quant = (gate_w.bits == u_ref.bits && gate_w.group_size == u_ref.group_size);
	id<MTLComputePipelineState> pso = same_quant
					  ? mlx_moe_gu_pso(st, gate_w.bits, gate_w.group_size)
					  : st->pso_moe_gu_generic;
	if (pso == nil)
		return -ENOTSUP;

	[enc setComputePipelineState:pso];
	[enc setBuffer:x offset:0 atIndex:0];
	[enc setBuffer:gate_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:gate_w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:gate_w.bufs[2] offset:0 atIndex:3];
	[enc setBuffer:u_ref.bufs[0] offset:0 atIndex:4];
	[enc setBuffer:u_ref.bufs[1] offset:0 atIndex:5];
	[enc setBuffer:u_ref.bufs[2] offset:0 atIndex:6];
	[enc setBuffer:expert_ids offset:0 atIndex:7];
	[enc setBuffer:moe_act offset:0 atIndex:8];
	[enc setBytes:&gp length:sizeof(gp) atIndex:9];

	const uint32_t row_tgs = (d_ff_exp + 3u) / 4u;
	[enc dispatchThreadgroups:MTLSizeMake(row_tgs, n_tokens * top_k, 1u)
	    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	return 0;
}

int mlx_encode_moe_down(const void *raw,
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
			uint32_t exp_end)
{
	const auto *st = static_cast<const MlxMetalState *>(raw);
	if (!st || enc == nil || moe_act == nil || expert_ids == nil ||
	    expert_weights == nil || out_buf == nil ||
	    n_tokens == 0u || top_k == 0u || d_ff_exp == 0u || d_model == 0u)
		return -EINVAL;
	if (!mlx_supports_expert_weight(raw, down_w) || down_w.bufs[0] == nil)
		return -EINVAL;
	if (exp_start >= exp_end || (exp_end - exp_start) > down_w.n_experts)
		return -EINVAL;
	if (down_w.K != d_ff_exp || down_w.R < d_model)
		return -EINVAL;

	id<MTLComputePipelineState> pso = mlx_moe_down_pso(st, down_w.bits, down_w.group_size);
	if (pso == nil)
		return -ENOTSUP;

	MlxMoeDownParams dp{};
	dp.down_w_exp_words = down_w.expert_stride[0] >> 2;
	dp.down_s_exp_bytes = down_w.expert_stride[1];
	dp.down_b_exp_bytes = down_w.expert_stride[2];
	dp.n_tokens         = n_tokens;
	dp.top_k            = top_k;
	dp.d_ff_exp         = d_ff_exp;
	dp.d_model          = d_model;
	dp.exp_start        = exp_start;
	dp.exp_end          = exp_end;
	dp.down_w_row_words = down_w.row_bytes[0] >> 2;
	dp.down_s_row_bytes = down_w.row_bytes[1];
	dp.down_b_row_bytes = down_w.row_bytes[2];
	dp.scale_dtype      = static_cast<uint32_t>(down_w.plane_dtypes[1]);
	dp.bias_dtype       = static_cast<uint32_t>(down_w.plane_dtypes[2]);
	dp.pad              = 0u;

	[enc setComputePipelineState:pso];
	[enc setBuffer:moe_act offset:0 atIndex:0];
	[enc setBuffer:down_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:down_w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:down_w.bufs[2] offset:0 atIndex:3];
	[enc setBuffer:expert_ids offset:0 atIndex:4];
	[enc setBuffer:expert_weights offset:0 atIndex:5];
	[enc setBuffer:out_buf offset:0 atIndex:6];
	[enc setBytes:&dp length:sizeof(dp) atIndex:7];

	const uint32_t row_tgs = (d_model + 3u) / 4u;
	[enc dispatchThreadgroups:MTLSizeMake(row_tgs, n_tokens, 1u)
	    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	return 0;
}

const MetalQuantOps kGgmlMetalOps = {
	WeightFormat::GgmlBlock,
	"ggml_block",
	&ggml_init_pipelines,
	&ggml_release_pipelines,
	&ggml_validate_bundle,
	&ggml_supports_weight,
	&ggml_supports_expert_weight,
	&ggml_encode_embed,
	&ggml_encode_matmul,
	&ggml_encode_moe_gate_up,
	&ggml_encode_moe_down,
};

const MetalQuantOps kMlxMetalOps = {
	WeightFormat::MlxAffine,
	"mlx_affine",
	&mlx_init_pipelines,
	&mlx_release_pipelines,
	&mlx_validate_bundle,
	&mlx_supports_weight,
	&mlx_supports_expert_weight,
	&mlx_encode_embed,
	&mlx_encode_matmul,
	&mlx_encode_moe_gate_up,
	&mlx_encode_moe_down,
};

} /* namespace */

MetalQuantRegistry::MetalQuantRegistry()
{
	auto gs = std::make_unique<GgmlMetalState>();
	auto ms = std::make_unique<MlxMetalState>();
	ggml_state_ = gs.release();
	mlx_state_  = ms.release();
	entries_[count_++] = Entry{kGgmlMetalOps, ggml_state_};
	entries_[count_++] = Entry{kMlxMetalOps,  mlx_state_};
}

MetalQuantRegistry::~MetalQuantRegistry()
{
	@autoreleasepool {
		release_pipelines();
	}
	delete static_cast<GgmlMetalState *>(ggml_state_);
	delete static_cast<MlxMetalState *>(mlx_state_);
	ggml_state_ = nullptr;
	mlx_state_  = nullptr;
}

int MetalQuantRegistry::register_ops(const MetalQuantOps &ops, void *state)
{
	if (ops.format == WeightFormat::Unknown || !ops.name ||
	    !ops.init_pipelines || !ops.release_pipelines || !ops.validate_bundle ||
	    !ops.supports_weight || !ops.supports_expert_weight ||
	    !ops.encode_embed || !ops.encode_matmul ||
	    !ops.encode_moe_gate_up || !ops.encode_moe_down)
		return -EINVAL;
	if (find_entry(ops.format) != nullptr)
		return -EEXIST;
	if (count_ >= kMaxEntries)
		return -ENOSPC;
	entries_[count_++] = Entry{ops, state};
	return 0;
}

int MetalQuantRegistry::init_pipelines(id<MTLDevice> device, id<MTLLibrary> library)
{
	int rc = 0;
	@autoreleasepool {
		release_pipelines();
		for (uint32_t i = 0u; i < count_; i++) {
			rc = entries_[i].ops.init_pipelines(entries_[i].state, device, library);
			if (rc != 0) {
				release_pipelines();
				break;
			}
		}
	}
	return rc;
}

void MetalQuantRegistry::release_pipelines()
{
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

int MetalQuantRegistry::validate_bundle(const WeightBundle &wb,
					uint32_t K,
					uint32_t R,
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

int MetalQuantRegistry::encode_embed(id<MTLComputeCommandEncoder> enc,
				     const MetalWeight &emb,
				     const int32_t *token_ids_inline,
				     id<MTLBuffer> token_ids_buf,
				     id<MTLBuffer> out_buf,
				     uint32_t n_tokens,
				     uint32_t d_model) const
{
	const Entry *e = find_entry(emb.format);
	if (!e || !e->ops.encode_embed)
		return -ENOTSUP;
	return e->ops.encode_embed(e->state, enc, emb, token_ids_inline, token_ids_buf,
				   out_buf, n_tokens, d_model);
}

int MetalQuantRegistry::encode_matmul(id<MTLComputeCommandEncoder> enc,
				      id<MTLBuffer> x,
				      size_t x_byte_offset,
				      uint32_t n_tokens,
				      const MetalWeight &w,
				      id<MTLBuffer> bias,
				      id<MTLBuffer> dummy_buf,
				      id<MTLBuffer> y) const
{
	const Entry *e = find_entry(w.format);
	if (!e || !e->ops.encode_matmul)
		return -ENOTSUP;
	return e->ops.encode_matmul(e->state, enc, x, x_byte_offset, n_tokens, w,
				    bias, dummy_buf, y);
}

int MetalQuantRegistry::encode_moe_gate_up(id<MTLComputeCommandEncoder> enc,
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
					   uint32_t exp_end) const
{
	if (!fused_gate_up && gate_w.format != up_w.format)
		return -ENOTSUP;
	const Entry *e = find_entry(gate_w.format);
	if (!e || !e->ops.encode_moe_gate_up)
		return -ENOTSUP;
	return e->ops.encode_moe_gate_up(e->state, enc, x, gate_w, up_w, fused_gate_up,
					 expert_ids, moe_act, n_tokens, top_k,
					 d_model, d_ff_exp, exp_start, exp_end);
}

int MetalQuantRegistry::encode_moe_down(id<MTLComputeCommandEncoder> enc,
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
					uint32_t exp_end) const
{
	const Entry *e = find_entry(down_w.format);
	if (!e || !e->ops.encode_moe_down)
		return -ENOTSUP;
	return e->ops.encode_moe_down(e->state, enc, moe_act, down_w, expert_ids,
				      expert_weights, out_buf, n_tokens, top_k,
				      d_ff_exp, d_model, exp_start, exp_end);
}

} /* namespace cinder */
