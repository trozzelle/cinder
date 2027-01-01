/*
 * Cinder: engine/metal_quant_fitq.mm
 *
 * Metal 3.1 / Metal 4 handler for WeightFormat::Fitq (native zero-copy 2-4
 * plane FITQ v1.0: packed t2..t6, plain8, int8row, packedrow, uniform and
 * mixed-code MoE), registered by MetalQuantRegistry (-fno-objc-arc, explicit
 * manual retain/release).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/metal/quant/metal_quant_fitq.h"
#include "shared/metal_params.h"
#include "base/log.h"
#include "quant/quant_fitq.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <mutex>

namespace cinder {
namespace {

constexpr size_t kFitqMaxScratch = 64u * 1024u * 1024u;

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
		CINDER_LOG_ERROR("metal", "kernel function '%s' not found", fn_name);
		return nil;
	}
	NSError *err = nil;
	id<MTLComputePipelineState> pso =
		[device newComputePipelineStateWithFunction:fn error:&err];
	[fn release];
	if (pso == nil) {
		const char *desc = err != nil ? [[err localizedDescription] UTF8String]
					      : "unknown error";
		CINDER_LOG_ERROR("metal", "PSO '%s' failed: %s", fn_name, desc);
	}
	return pso;
}

enum class KernelClass {
	Scalar, /* Coalesced GEMV (+ fitq_rotate_out epilogue when rot_out > 1) */
	Mma,    /* Metal 3.1 simdgroup_matrix 32x64 prefill */
	Mpp,    /* Metal 4 MetalPerformancePrimitives 64x64 prefill */
};

int select_kernel_class(MatmulPath path, uint32_t n_tokens, bool have_mpp, KernelClass &out)
{
	if (path == MatmulPath::Mpp && !have_mpp)
		return -ENOTSUP;
	if (path == MatmulPath::Scalar || n_tokens < kWmmaMinTokens) {
		out = KernelClass::Scalar;
		return 0;
	}
	out = (path == MatmulPath::Mpp) ? KernelClass::Mpp : KernelClass::Mma;
	return 0;
}

int select_dense_kernel_class(MatmulPath path,
			      uint32_t n_tokens,
			      uint32_t R,
			      bool have_mpp,
			      KernelClass &out)
{
	if (path != MatmulPath::Auto)
		return select_kernel_class(path, n_tokens, have_mpp, out);
	const uint32_t col_tiles = (R + METAL_MATMUL_BN - 1u) / METAL_MATMUL_BN;
	const uint32_t min_mc_m  = (col_tiles >= 128u) ? 16u : 48u;
	if (n_tokens < min_mc_m) {
		out = KernelClass::Scalar;
		return 0;
	}
	if (!have_mpp) {
		out = KernelClass::Mma;
		return 0;
	}
	const uint32_t mpp_tgs =
		col_tiles * ((n_tokens + METAL_MATMUL_BM_MPP - 1u) / METAL_MATMUL_BM_MPP);
	out = (n_tokens > METAL_MATMUL_BM_MPP && mpp_tgs >= 256u)
		      ? KernelClass::Mpp
		      : KernelClass::Mma;
	return 0;
}

struct FitqMetalState {
	id<MTLComputePipelineState> pso_rotate_in               = nil;
	id<MTLComputePipelineState> pso_rotate_out              = nil;
	id<MTLComputePipelineState> pso_embed_int8row           = nil;
	id<MTLComputePipelineState> pso_embed_packedrow         = nil;
	id<MTLComputePipelineState> pso_gemv                    = nil;
	id<MTLComputePipelineState> pso_mma                     = nil;
	id<MTLComputePipelineState> pso_mpp                     = nil;
	id<MTLComputePipelineState> pso_rotate_in_moe           = nil;
	id<MTLComputePipelineState> pso_moe_gu_gemv             = nil;
	id<MTLComputePipelineState> pso_moe_gu                  = nil;
	id<MTLComputePipelineState> pso_moe_down_gemv           = nil;
	id<MTLComputePipelineState> pso_moe_down                = nil;
	id<MTLComputePipelineState> pso_rotate_in_grouped       = nil;
	id<MTLComputePipelineState> pso_moe_grouped_gu_mma      = nil;
	id<MTLComputePipelineState> pso_moe_grouped_gu_mpp      = nil;
	id<MTLComputePipelineState> pso_moe_grouped_gu_epilogue = nil;
	id<MTLComputePipelineState> pso_moe_grouped_down_mma    = nil;
	id<MTLComputePipelineState> pso_moe_grouped_down_mpp    = nil;
	id<MTLComputePipelineState> pso_rotate_out_grouped      = nil;
	id<MTLDevice>               device                      = nil;
	id<MTLBuffer>               dummy_u32_buf               = nil;
	/*
	 * Single-queue serialization invariant: scratch_buf holds ephemeral rotated
	 * activations within one Metal command buffer/encoder serialized on one
	 * MTLCommandQueue. scratch_mu guards lazy growth/release across host callers;
	 * fitq_ensure_scratch() returns a +1 retained MTLBuffer so concurrent growth
	 * or release cannot invalidate a buffer while an encoder is binding it.
	 */
	mutable std::mutex          scratch_mu;
	mutable id<MTLBuffer>       scratch_buf                 = nil;
	mutable size_t              scratch_bytes               = 0u;
	bool                        have_mpp                    = false;
};

struct FitqPsoSpec {
	const char *name;
	bool        metal4;
	uint32_t    min_threads;
	id<MTLComputePipelineState> FitqMetalState::*slot;
};

const FitqPsoSpec kFitqPsoSpecs[] = {
	{"fitq_rotate_in",                           false, 256u,                 &FitqMetalState::pso_rotate_in},
	{"fitq_rotate_out",                          false, 32u,                  &FitqMetalState::pso_rotate_out},
	{"embed_lookup_fitq_int8row",                false, 256u,                 &FitqMetalState::pso_embed_int8row},
	{"embed_lookup_fitq_packedrow",              false, 64u,                  &FitqMetalState::pso_embed_packedrow},
	{"matmul_fitq_gemv",                         false, METAL_MATMUL_THREADS, &FitqMetalState::pso_gemv},
	{"matmul_fitq_mma",                          false, METAL_MATMUL_THREADS, &FitqMetalState::pso_mma},
	{"matmul_fitq_mpp",                          true,  METAL_MATMUL_THREADS, &FitqMetalState::pso_mpp},
	{"fitq_rotate_in_moe",                       false, 256u,                 &FitqMetalState::pso_rotate_in_moe},
	{"moe_gate_up_gemv_fitq",                    false, 128u,                 &FitqMetalState::pso_moe_gu_gemv},
	{"moe_gate_up_swiglu_fitq",                  false, 32u,                  &FitqMetalState::pso_moe_gu},
	{"moe_down_gemv_fitq",                       false, 128u,                 &FitqMetalState::pso_moe_down_gemv},
	{"moe_down_weighted_reduce_fitq",            false, 32u,                  &FitqMetalState::pso_moe_down},
	{"fitq_rotate_in_grouped",                   false, 256u,                 &FitqMetalState::pso_rotate_in_grouped},
	{"moe_grouped_gate_up_fitq_mma",             false, METAL_MATMUL_THREADS, &FitqMetalState::pso_moe_grouped_gu_mma},
	{"moe_grouped_gate_up_fitq_mpp",             true,  METAL_MATMUL_THREADS, &FitqMetalState::pso_moe_grouped_gu_mpp},
	{"moe_grouped_gate_up_swiglu_epilogue_fitq", false, METAL_MATMUL_THREADS, &FitqMetalState::pso_moe_grouped_gu_epilogue},
	{"moe_grouped_down_fitq_mma",                false, METAL_MATMUL_THREADS, &FitqMetalState::pso_moe_grouped_down_mma},
	{"moe_grouped_down_fitq_mpp",                true,  METAL_MATMUL_THREADS, &FitqMetalState::pso_moe_grouped_down_mpp},
	{"fitq_rotate_out_grouped",                  false, METAL_MATMUL_THREADS, &FitqMetalState::pso_rotate_out_grouped},
};

/* Returns a +1 retained MTLBuffer; caller MUST [buf release] after encoding. */
id<MTLBuffer> fitq_ensure_scratch(const FitqMetalState *st, size_t need_bytes)
{
	if (!st || st->device == nil || need_bytes == 0u || need_bytes > kFitqMaxScratch)
		return nil;
	std::lock_guard<std::mutex> lk(st->scratch_mu);
	if (st->scratch_buf != nil && st->scratch_bytes >= need_bytes)
		return [st->scratch_buf retain];
	size_t alloc_bytes = (need_bytes + 4095u) & ~size_t(4095u);
	alloc_bytes = std::min<size_t>(alloc_bytes, kFitqMaxScratch);
	id<MTLBuffer> buf = [st->device newBufferWithLength:alloc_bytes
						    options:MTLResourceStorageModePrivate];
	if (buf == nil)
		return nil;
	if (st->scratch_buf != nil)
		[st->scratch_buf release];
	st->scratch_buf   = buf;
	st->scratch_bytes = alloc_bytes;
	return [buf retain];
}

void fitq_mtl_release_pipelines(void *raw)
{
	auto *st = static_cast<FitqMetalState *>(raw);
	if (!st)
		return;
	{
		std::lock_guard<std::mutex> lk(st->scratch_mu);
		if (st->scratch_buf != nil) {
			[st->scratch_buf release];
			st->scratch_buf = nil;
		}
		st->scratch_bytes = 0u;
	}
	for (const auto &spec : kFitqPsoSpecs)
		release_pso(st->*(spec.slot));
	if (st->dummy_u32_buf != nil) {
		[st->dummy_u32_buf release];
		st->dummy_u32_buf = nil;
	}
	if (st->device != nil) {
		[st->device release];
		st->device = nil;
	}
	st->have_mpp = false;
}

int fitq_mtl_init_pipelines(void *raw,
			    id<MTLDevice> device,
			    id<MTLLibrary> library,
			    id<MTLLibrary> metal4_library)
{
	auto *st = static_cast<FitqMetalState *>(raw);
	if (!st || device == nil || library == nil)
		return -EINVAL;
	fitq_mtl_release_pipelines(st);

	for (const auto &spec : kFitqPsoSpecs) {
		if (spec.metal4 && metal4_library == nil)
			continue;
		id<MTLComputePipelineState> pso =
			make_pso(device, spec.metal4 ? metal4_library : library, spec.name);
		if (pso == nil) {
			fitq_mtl_release_pipelines(st);
			return -EIO;
		}
		if ([pso maxTotalThreadsPerThreadgroup] < spec.min_threads) {
			CINDER_LOG_ERROR(
				"metal",
				"PSO '%s' supports only %lu threads per threadgroup (need %u)",
				spec.name,
				static_cast<unsigned long>([pso maxTotalThreadsPerThreadgroup]),
				static_cast<unsigned>(spec.min_threads));
			release_pso(pso);
			fitq_mtl_release_pipelines(st);
			return -EIO;
		}
		st->*(spec.slot) = pso;
	}

	const uint32_t zeros[4] = {0u, 0u, 0u, 0u};
	st->dummy_u32_buf = [device newBufferWithBytes:zeros
						length:sizeof(zeros)
					       options:MTLResourceStorageModeShared];
	if (st->dummy_u32_buf == nil) {
		fitq_mtl_release_pipelines(st);
		return -ENOMEM;
	}
	st->device   = [device retain];
	st->have_mpp = (metal4_library != nil);
	return 0;
}

/* -------------------------------------------------------------------------- */
/* Bundle reconstruction, validation & shared launch helpers                  */
/* -------------------------------------------------------------------------- */

int fitq_mtl_validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert)
{
	return fitq_validate_bundle(wb, K, R, is_expert);
}

bool fitq_mtl_expert_span_ok(uint32_t n_experts, uint64_t stride, uint64_t per, uint64_t length)
{
	uint64_t off = 0u, need = 0u;
	return !__builtin_mul_overflow(static_cast<uint64_t>(n_experts - 1u), stride, &off) &&
	       !__builtin_add_overflow(off, per, &need) && need <= length;
}

template <typename W>
WeightBundle fitq_mtl_bundle_common(const W &w)
{
	WeightBundle wb{};
	wb.format         = w.format;
	wb.ggml_type      = w.type;
	wb.n_planes       = w.n_planes;
	wb.bits           = w.bits;
	wb.group_size     = w.group_size;
	wb.format_flags   = w.format_flags;
	wb.format_meta[0] = w.format_meta[0];
	wb.format_meta[1] = w.format_meta[1];
	wb.materialized   = false;
	for (uint32_t p = 0u; p < w.n_planes && p < kMaxWeightPlanes; p++) {
		WeightPlane &pl = wb.planes[p];
		pl.data         = nullptr;
		pl.row_bytes    = w.row_bytes[p];
		pl.dtype        = w.plane_dtypes[p];
		pl.layout       = w.plane_layouts[p];
		pl.tile_r       = w.tile_r[p];
		pl.tile_k       = w.tile_k[p];
	}
	return wb;
}

bool fitq_mtl_check_weight(const FitqMetalState *st, const MetalWeight &w, FitqGeom &g)
{
	if (!st || st->pso_rotate_in == nil || st->pso_rotate_out == nil ||
	    st->pso_embed_int8row == nil || st->pso_embed_packedrow == nil ||
	    st->pso_gemv == nil || st->pso_mma == nil ||
	    st->dummy_u32_buf == nil || st->device == nil)
		return false;
	if (w.n_planes == 0u || w.n_planes > kMaxWeightPlanes || w.K == 0u || w.R == 0u)
		return false;

	WeightBundle wb = fitq_mtl_bundle_common(w);
	for (uint32_t p = 0u; p < w.n_planes; p++) {
		if (w.bufs[p] == nil)
			return false;
		const size_t buf_len = static_cast<size_t>([w.bufs[p] length]);
		if (w.plane_bytes[p] > 0u) {
			if (buf_len < w.plane_bytes[p])
				return false;
			wb.planes[p].nbytes = w.plane_bytes[p];
		} else {
			wb.planes[p].nbytes = buf_len;
		}
		wb.planes[p].tile_row_phase = w.tile_row_phase[p];
	}
	if (fitq_validate_bundle(wb, w.K, w.R, false) != 0)
		return false;
	fitq_fill_geom(wb, w.K, w.R, g);
	return true;
}

bool fitq_mtl_check_expert_weight(const FitqMetalState *st,
				  const MetalExpertWeight &w,
				  FitqGeom &g)
{
	if (!st || st->pso_rotate_in_moe == nil || st->pso_moe_gu_gemv == nil ||
	    st->pso_moe_gu == nil || st->pso_moe_down_gemv == nil ||
	    st->pso_moe_down == nil || st->dummy_u32_buf == nil || st->device == nil)
		return false;
	if (w.n_planes == 0u || w.n_planes > kMaxWeightPlanes || w.K == 0u || w.R == 0u)
		return false;

	WeightBundle wb = fitq_mtl_bundle_common(w);
	const uint64_t si_min = ((static_cast<uint64_t>(w.K) + 31u) / 32u) * 4u;
	for (uint32_t p = 0u; p < w.n_planes; p++) {
		wb.planes[p].expert_stride = w.expert_stride[p];
		const uint64_t per = (w.expert_stride[p] > 0u) ? w.expert_stride[p] : si_min;
		if (w.n_experts > 0u) {
			if (w.bufs[p] == nil)
				return false;
			const uint64_t buf_len = static_cast<uint64_t>([w.bufs[p] length]);
			if (!fitq_mtl_expert_span_ok(w.n_experts, w.expert_stride[p], per, buf_len))
				return false;
			if (w.plane_bytes[p] > 0u) {
				if (buf_len < w.plane_bytes[p])
					return false;
				wb.planes[p].nbytes = w.plane_bytes[p];
			} else if (w.expert_stride[p] > 0u) {
				uint64_t exact = 0u;
				if (__builtin_mul_overflow(static_cast<uint64_t>(w.n_experts),
							   w.expert_stride[p], &exact) ||
				    exact > std::numeric_limits<size_t>::max())
					return false;
				wb.planes[p].nbytes = static_cast<size_t>(exact);
			} else {
				wb.planes[p].nbytes = static_cast<size_t>(buf_len);
			}
		} else {
			if (w.plane_bytes[p] > 0u)
				wb.planes[p].nbytes = w.plane_bytes[p];
			else if (per <= std::numeric_limits<size_t>::max())
				wb.planes[p].nbytes = static_cast<size_t>(per);
			else
				return false;
		}
	}
	if (fitq_validate_bundle(wb, w.K, w.R, true) != 0)
		return false;
	fitq_fill_geom(wb, w.K, w.R, g);
	return true;
}

bool fitq_mtl_supports_weight(const void *raw, const MetalWeight &w)
{
	FitqGeom g;
	return fitq_mtl_check_weight(static_cast<const FitqMetalState *>(raw), w, g);
}

bool fitq_mtl_embed_kind_ok(FitqKind kind)
{
	return kind == FitqKind::Int8Row || kind == FitqKind::PackedRow;
}

bool fitq_mtl_supports_embed(const void *raw, const MetalWeight &w)
{
	FitqGeom g;
	return fitq_mtl_check_weight(static_cast<const FitqMetalState *>(raw), w, g) &&
	       fitq_mtl_embed_kind_ok(g.kind);
}

bool fitq_mtl_supports_expert_weight(const void *raw, const MetalExpertWeight &w)
{
	FitqGeom g;
	return fitq_mtl_check_expert_weight(static_cast<const FitqMetalState *>(raw), w, g);
}

struct FitqMtlSignBindings {
	id<MTLBuffer> si_buf    = nil;
	id<MTLBuffer> so_buf    = nil;
	uint64_t      si_stride = 0u;
	uint64_t      so_stride = 0u;
};

FitqMtlSignBindings fitq_mtl_sign_bindings(const FitqMetalState *st,
					   const MetalExpertWeight &w,
					   const FitqGeom &g)
{
	FitqMtlSignBindings b{};
	b.si_buf    = (g.si_plane < kMaxWeightPlanes) ? w.bufs[g.si_plane] : st->dummy_u32_buf;
	b.so_buf    = (g.so_plane < kMaxWeightPlanes) ? w.bufs[g.so_plane] : st->dummy_u32_buf;
	b.si_stride = (g.si_plane < kMaxWeightPlanes) ? w.expert_stride[g.si_plane] : 0u;
	b.so_stride = (g.so_plane < kMaxWeightPlanes) ? w.expert_stride[g.so_plane] : 0u;
	return b;
}

bool fitq_mtl_same_si_buf(const MetalExpertWeight &gate_w,
			  const FitqGeom &gg,
			  const MetalExpertWeight &up_w,
			  const FitqGeom &ug)
{
	return gg.si_plane < kMaxWeightPlanes && ug.si_plane < kMaxWeightPlanes &&
	       gate_w.bufs[gg.si_plane] == up_w.bufs[ug.si_plane] &&
	       gate_w.expert_stride[gg.si_plane] == up_w.expert_stride[ug.si_plane];
}

void fitq_mtl_encode_moe_rotate_in(const FitqMetalState *st,
				   id<MTLComputeCommandEncoder> enc,
				   id<MTLBuffer> x_in,
				   const MetalExpertWeight &w,
				   const FitqGeom &g,
				   const FitqMtlSignBindings &sb,
				   id<MTLBuffer> expert_ids,
				   id<MTLBuffer> scratch,
				   uint32_t chunk,
				   uint32_t top_k,
				   uint32_t K,
				   uint32_t tok_start,
				   uint32_t exp_start,
				   uint32_t exp_end,
				   uint32_t input_is_per_slot,
				   uint32_t out_elem_offset,
				   uint32_t rot_gx,
				   uint32_t rot_threads,
				   size_t rot_tg)
{
	MetalFitqMoeRotateParams rp{};
	rp.w_exp_stride      = w.expert_stride[0];
	rp.si_exp_stride     = sb.si_stride;
	rp.n_tokens          = chunk;
	rp.top_k             = top_k;
	rp.K                 = K;
	rp.tok_offset        = tok_start;
	rp.exp_start         = exp_start;
	rp.exp_end           = exp_end;
	rp.base_flags        = w.format_flags;
	rp.is_mixed          = g.is_mixed ? 1u : 0u;
	rp.input_is_per_slot = input_is_per_slot;
	rp.out_elem_offset   = out_elem_offset;

	[enc setComputePipelineState:st->pso_rotate_in_moe];
	[enc setBuffer:x_in offset:0 atIndex:0];
	[enc setBuffer:w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:sb.si_buf offset:0 atIndex:2];
	[enc setBuffer:expert_ids offset:0 atIndex:3];
	[enc setBuffer:scratch offset:0 atIndex:4];
	[enc setBytes:&rp length:sizeof(rp) atIndex:5];
	[enc setThreadgroupMemoryLength:rot_tg atIndex:0];
	[enc dispatchThreadgroups:MTLSizeMake(rot_gx, chunk * top_k, 1u)
	    threadsPerThreadgroup:MTLSizeMake(rot_threads, 1u, 1u)];
}

void fitq_mtl_encode_grouped_rotate_in(const FitqMetalState *st,
				       id<MTLComputeCommandEncoder> enc,
				       id<MTLBuffer> x_in,
				       const MetalExpertWeight &w,
				       const FitqGeom &g,
				       const FitqMtlSignBindings &sb,
				       id<MTLBuffer> tile_map,
				       id<MTLBuffer> indirect_args,
				       NSUInteger ind_off,
				       id<MTLBuffer> scratch,
				       uint32_t K,
				       uint32_t out_elem_offset)
{
	uint32_t rot_threads = 256u;
	uint32_t rot_tg_u32  = 16u;
	fitq_rotate_in_launch_cfg(g.is_mixed, g.rot_in, K, rot_threads, rot_tg_u32, 16u);

	MetalFitqMoeRotateParams rp{};
	rp.w_exp_stride    = w.expert_stride[0];
	rp.si_exp_stride   = sb.si_stride;
	rp.K               = K;
	rp.base_flags      = w.format_flags;
	rp.is_mixed        = g.is_mixed ? 1u : 0u;
	rp.out_elem_offset = out_elem_offset;

	[enc setComputePipelineState:st->pso_rotate_in_grouped];
	[enc setBuffer:x_in offset:0 atIndex:0];
	[enc setBuffer:w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:sb.si_buf offset:0 atIndex:2];
	[enc setBuffer:tile_map offset:0 atIndex:3];
	[enc setBuffer:scratch offset:0 atIndex:4];
	[enc setBytes:&rp length:sizeof(rp) atIndex:5];
	[enc setThreadgroupMemoryLength:static_cast<size_t>(rot_tg_u32) atIndex:0];
	[enc dispatchThreadgroupsWithIndirectBuffer:indirect_args
			       indirectBufferOffset:ind_off
			      threadsPerThreadgroup:MTLSizeMake(rot_threads, 1u, 1u)];
}

MetalFitqMoeParams fitq_mtl_make_moe_params(const MetalExpertWeight &gate_w,
					    const FitqGeom &gg,
					    const FitqMtlSignBindings &gsb,
					    const MetalExpertWeight &up_w,
					    const FitqGeom &ug,
					    const FitqMtlSignBindings &usb,
					    bool fused_gate_up,
					    uint32_t K,
					    uint32_t R,
					    uint32_t up_x_elem_offset)
{
	MetalFitqMoeParams mp{};
	mp.g_w_stride       = gate_w.expert_stride[0];
	mp.g_s_stride       = gate_w.expert_stride[1];
	mp.g_so_stride      = gsb.so_stride;
	mp.u_w_stride       = up_w.expert_stride[0];
	mp.u_s_stride       = up_w.expert_stride[1];
	mp.u_so_stride      = usb.so_stride;
	mp.K                = K;
	mp.R                = R;
	mp.fused_gate_up    = fused_gate_up ? 1u : 0u;
	mp.g_flags          = gate_w.format_flags;
	mp.g_w_row_bytes    = gate_w.row_bytes[0];
	mp.g_w_words        = gg.w_words;
	mp.g_unit_f32       = gg.unit_f32;
	mp.u_flags          = up_w.format_flags;
	mp.u_w_row_bytes    = up_w.row_bytes[0];
	mp.u_w_words        = ug.w_words;
	mp.u_unit_f32       = ug.unit_f32;
	mp.up_x_elem_offset = up_x_elem_offset;
	return mp;
}

bool fitq_mtl_grouped_gu_scratch(const FitqMoeGateUpPlan &plan,
				 uint64_t max_rows,
				 uint32_t d_model,
				 uint32_t d_ff_exp,
				 uint64_t &raw_up_off,
				 uint64_t &total_scratch,
				 uint32_t &up_elem_off)
{
	const uint64_t x_row_bytes   = static_cast<uint64_t>(d_model) * sizeof(float);
	const uint64_t act_row_bytes = static_cast<uint64_t>(d_ff_exp) * sizeof(float);
	const uint64_t rot_halves    = plan.need_rot_in ? (plan.share_rot ? 1u : 2u) : 0u;
	uint64_t rot_bytes = 0u, raw_up_bytes = 0u;
	if (__builtin_mul_overflow(rot_halves * max_rows, x_row_bytes, &rot_bytes) ||
	    (!plan.fuse_swiglu && __builtin_mul_overflow(max_rows, act_row_bytes, &raw_up_bytes)) ||
	    rot_bytes > std::numeric_limits<uint64_t>::max() - 255u)
		return false;
	raw_up_off = (rot_bytes + 255u) & ~uint64_t(255u);
	if (__builtin_add_overflow(raw_up_off, raw_up_bytes, &total_scratch) ||
	    total_scratch > kFitqMaxScratch)
		return false;
	const uint64_t up_off_u64 = (plan.need_rot_in && !plan.share_rot)
					    ? (max_rows * static_cast<uint64_t>(d_model))
					    : 0u;
	if (up_off_u64 > std::numeric_limits<uint32_t>::max())
		return false;
	up_elem_off = static_cast<uint32_t>(up_off_u64);
	return true;
}

/* True when the grouped down projection reads rotated activations from scratch (mixed experts or rot_in > 1). */
bool fitq_grouped_down_needs_rot_in(const FitqGeom &dg)
{
	return (dg.is_mixed && dg.si_plane < kMaxWeightPlanes) || dg.rot_in > 1u;
}

bool fitq_mtl_grouped_down_scratch(const FitqGeom &dg,
				   uint64_t max_rows,
				   uint32_t d_ff_exp,
				   uint64_t &rot_bytes)
{
	rot_bytes = 0u;
	if (!fitq_grouped_down_needs_rot_in(dg))
		return true;
	const uint64_t act_row_bytes = static_cast<uint64_t>(d_ff_exp) * sizeof(float);
	return !__builtin_mul_overflow(max_rows, act_row_bytes, &rot_bytes) &&
	       rot_bytes <= kFitqMaxScratch;
}

bool fitq_mtl_supports_grouped_moe_layer(const void *raw,
					 const MetalExpertWeight &gate_w,
					 const MetalExpertWeight &up_w,
					 bool fused_gate_up,
					 const MetalExpertWeight &down_w,
					 uint32_t max_sorted_rows)
{
	const auto *st = static_cast<const FitqMetalState *>(raw);
	if (!st || st->pso_rotate_in_grouped == nil || st->pso_moe_grouped_gu_mma == nil ||
	    st->pso_moe_grouped_gu_epilogue == nil || st->pso_moe_grouped_down_mma == nil ||
	    st->pso_rotate_out_grouped == nil)
		return false;
	if (gate_w.n_experts == 0u || down_w.n_experts == 0u ||
	    gate_w.K == 0u || gate_w.R == 0u || down_w.K == 0u || down_w.R == 0u)
		return false;
	const MetalExpertWeight &u_ref = fused_gate_up ? gate_w : up_w;
	if (fused_gate_up) {
		/* Fused gate_up where R/2 % 128 != 0 can have rot_out crossing the gate/up seam. */
		if ((gate_w.R % 256u) != 0u)
			return false;
	} else if (u_ref.n_experts == 0u || u_ref.K != gate_w.K || u_ref.R != gate_w.R) {
		return false;
	}
	const uint32_t d_model  = gate_w.K;
	const uint32_t d_ff_exp = fused_gate_up ? (gate_w.R / 2u) : gate_w.R;
	if (down_w.K != d_ff_exp || down_w.R != d_model)
		return false;

	FitqGeom gg, ug, dg;
	if (!fitq_mtl_check_expert_weight(st, gate_w, gg) ||
	    (!fused_gate_up && !fitq_mtl_check_expert_weight(st, u_ref, ug)) ||
	    !fitq_mtl_check_expert_weight(st, down_w, dg))
		return false;
	if (fused_gate_up)
		ug = gg;

	if (max_sorted_rows > 0u) {
		const FitqMoeGateUpPlan plan = fitq_moe_gate_up_plan(
			gg, ug, fused_gate_up, fitq_mtl_same_si_buf(gate_w, gg, u_ref, ug));
		uint64_t raw_up_off = 0u, total_gu = 0u, dn_rot = 0u;
		uint32_t up_off = 0u;
		if (!fitq_mtl_grouped_gu_scratch(plan, max_sorted_rows, d_model, d_ff_exp,
						 raw_up_off, total_gu, up_off) ||
		    !fitq_mtl_grouped_down_scratch(dg, max_sorted_rows, d_ff_exp, dn_rot))
			return false;
	}
	return true;
}

/* -------------------------------------------------------------------------- */
/* Encoders                                                                   */
/* -------------------------------------------------------------------------- */

int fitq_mtl_encode_embed(const void *raw, id<MTLComputeCommandEncoder> enc, const MetalWeight &emb,
                          const int32_t *token_ids_inline, id<MTLBuffer> token_ids_buf,
                          id<MTLBuffer> out_buf, uint32_t n_tokens, uint32_t d_model)
{
	const auto *st = static_cast<const FitqMetalState *>(raw);
	FitqGeom g;
	if (!st || enc == nil || out_buf == nil || n_tokens == 0u || d_model == 0u ||
	    d_model != emb.K || !fitq_mtl_check_weight(st, emb, g))
		return -EINVAL;
	const uint64_t id_bytes = static_cast<uint64_t>(n_tokens) * sizeof(int32_t);
	if (token_ids_inline ? (id_bytes > 4096u)
	                     : (token_ids_buf == nil ||
	                        static_cast<uint64_t>([token_ids_buf length]) < id_bytes))
		return -EINVAL;

	uint64_t out_need = 0u;
	if (__builtin_mul_overflow(static_cast<uint64_t>(n_tokens),
				   static_cast<uint64_t>(d_model) * sizeof(float), &out_need) ||
	    out_need > static_cast<uint64_t>([out_buf length]))
		return -EINVAL;

	if (!fitq_mtl_embed_kind_ok(g.kind))
		return -ENOTSUP;

	MetalFitqEmbedParams p{
		n_tokens,    d_model,    emb.R,    emb.row_bytes[0], static_cast<uint32_t>(g.code),
		g.row_words, g.unit_f32, g.w_words};

	const bool is_packedrow = (g.kind == FitqKind::PackedRow);
	[enc setComputePipelineState:(is_packedrow ? st->pso_embed_packedrow
	                                           : st->pso_embed_int8row)];
	if (token_ids_inline)
		[enc setBytes:token_ids_inline length:static_cast<NSUInteger>(id_bytes) atIndex:0];
	else
		[enc setBuffer:token_ids_buf offset:0 atIndex:0];
	[enc setBuffer:emb.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:emb.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:out_buf offset:0 atIndex:3];
	[enc setBytes:&p length:sizeof(p) atIndex:4];

	const uint32_t tgs_x   = (d_model + 255u) / 256u;
	const uint32_t threads = is_packedrow ? 64u : 256u;
	[enc dispatchThreadgroups:MTLSizeMake(tgs_x, n_tokens, 1u)
	    threadsPerThreadgroup:MTLSizeMake(threads, 1u, 1u)];
	return 0;
}

int fitq_mtl_encode_matmul(const void *raw,
			   id<MTLComputeCommandEncoder> enc,
			   id<MTLBuffer> x,
			   size_t x_byte_offset,
			   uint32_t n_tokens,
			   const MetalWeight &w,
			   id<MTLBuffer> bias,
			   id<MTLBuffer> dummy_buf,
			   id<MTLBuffer> y,
			   MatmulPath matmul_path)
{
	const auto *st = static_cast<const FitqMetalState *>(raw);
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	FitqGeom g;
	if (!st || enc == nil || x == nil || y == nil || dummy_buf == nil ||
	    (x_byte_offset % sizeof(float)) != 0u || !fitq_mtl_check_weight(st, w, g))
		return -EINVAL;

	uint64_t x_span = 0u, x_need = 0u, y_need = 0u;
	if (__builtin_mul_overflow(static_cast<uint64_t>(n_tokens),
				   static_cast<uint64_t>(g.K) * sizeof(float), &x_span) ||
	    __builtin_add_overflow(static_cast<uint64_t>(x_byte_offset), x_span, &x_need) ||
	    __builtin_mul_overflow(static_cast<uint64_t>(n_tokens),
				   static_cast<uint64_t>(g.R) * sizeof(float), &y_need) ||
	    x_need > static_cast<uint64_t>([x length]) ||
	    y_need > static_cast<uint64_t>([y length]) ||
	    (bias != nil &&
	     static_cast<uint64_t>([bias length]) < static_cast<uint64_t>(g.R) * sizeof(float)))
		return -EINVAL;

	KernelClass cls = KernelClass::Scalar;
	const int src = select_dense_kernel_class(matmul_path, n_tokens, g.R, st->have_mpp, cls);
	if (src != 0)
		return src;
	if (cls == KernelClass::Mpp && st->pso_mpp == nil)
		return -ENOTSUP;

	const uint32_t bm = (cls == KernelClass::Mpp) ? METAL_MATMUL_BM_MPP : METAL_MATMUL_BM_MMA;
	uint32_t chunk_cap = n_tokens;
	id<MTLBuffer> scratch = nil;
	if (g.rot_in > 1u) {
		const uint64_t row_bytes = static_cast<uint64_t>(g.K) * sizeof(float);
		const uint64_t max_toks  = kFitqMaxScratch / row_bytes;
		if (max_toks == 0u)
			return -ENOMEM;
		chunk_cap = fitq_prefill_chunk_cap(n_tokens, max_toks,
						   (cls != KernelClass::Scalar) ? bm : 1u);
		scratch = fitq_ensure_scratch(st, static_cast<size_t>(chunk_cap) * static_cast<size_t>(row_bytes));
		if (scratch == nil)
			return -ENOMEM;
	}

	id<MTLBuffer> bias_buf = (bias != nil) ? bias : dummy_buf;
	id<MTLBuffer> so_buf   = (g.so_plane < kMaxWeightPlanes) ? w.bufs[g.so_plane] : st->dummy_u32_buf;

	for (uint32_t tok_start = 0u; tok_start < n_tokens; tok_start += chunk_cap) {
		const uint32_t chunk = std::min<uint32_t>(chunk_cap, n_tokens - tok_start);
		const size_t x_off   = x_byte_offset +
				       static_cast<size_t>(tok_start) * static_cast<size_t>(g.K) * sizeof(float);
		const size_t y_off   = static_cast<size_t>(tok_start) * static_cast<size_t>(g.R) * sizeof(float);

		id<MTLBuffer> x_mm_buf = x;
		size_t        x_mm_off = x_off;
		if (g.rot_in > 1u) {
			MetalFitqRotateInParams rp{};
			rp.n_tokens    = chunk;
			rp.K           = g.K;
			rp.rot_in      = g.rot_in;
			rp.has_sign_in = 1u;

			uint32_t rot_threads = 256u;
			uint32_t rot_tg_u32  = 16u;
			fitq_rotate_in_launch_cfg(false, g.rot_in, g.K, rot_threads, rot_tg_u32, 16u);
			const uint32_t rot_gx = (g.rot_in <= 128u) ? ((g.K + 127u) / 128u) : (g.K / g.rot_in);

			[enc setComputePipelineState:st->pso_rotate_in];
			[enc setBuffer:x offset:static_cast<NSUInteger>(x_off) atIndex:0];
			[enc setBuffer:w.bufs[g.si_plane] offset:0 atIndex:1];
			[enc setBuffer:scratch offset:0 atIndex:2];
			[enc setBytes:&rp length:sizeof(rp) atIndex:3];
			[enc setThreadgroupMemoryLength:static_cast<size_t>(rot_tg_u32) atIndex:0];
			[enc dispatchThreadgroups:MTLSizeMake(rot_gx, chunk, 1u)
			    threadsPerThreadgroup:MTLSizeMake(rot_threads, 1u, 1u)];

			x_mm_buf = scratch;
			x_mm_off = 0u;
		}

		MetalFitqMatmulParams mp{};
		mp.n_tokens        = chunk;
		mp.K               = g.K;
		mp.R               = g.R;
		mp.w_row_bytes     = w.row_bytes[0];
		mp.kind            = static_cast<uint32_t>(g.kind);
		mp.code            = static_cast<uint32_t>(g.code);
		mp.rot_out         = g.rot_out;
		mp.w_words         = g.w_words;
		mp.unit_f32        = g.unit_f32;
		mp.has_bias        = (bias != nil) ? 1u : 0u;
		mp.out_signs_phase = g.so_phase;
		mp.x_aligned16     = ((x_mm_off & 15u) == 0u) ? 1u : 0u;

		if (cls == KernelClass::Scalar) {
			const bool     use_16row = (g.kind == FitqKind::Packed || g.kind == FitqKind::Plain8) &&
						   (mp.x_aligned16 != 0u);
			const uint32_t tgs_x     = use_16row ? (g.R / 16u) : ((g.R + 3u) / 4u);
			const uint32_t threads   = use_16row ? fitq_gemv_16row_threads(g.K, tgs_x, chunk)
							     : METAL_MATMUL_THREADS;
			[enc setComputePipelineState:st->pso_gemv];
			[enc setBuffer:x_mm_buf offset:static_cast<NSUInteger>(x_mm_off) atIndex:0];
			[enc setBuffer:w.bufs[0] offset:0 atIndex:1];
			[enc setBuffer:w.bufs[1] offset:0 atIndex:2];
			[enc setBuffer:bias_buf offset:0 atIndex:3];
			[enc setBuffer:y offset:static_cast<NSUInteger>(y_off) atIndex:4];
			[enc setBytes:&mp length:sizeof(mp) atIndex:5];
			[enc dispatchThreadgroups:MTLSizeMake(tgs_x, chunk, 1u)
			    threadsPerThreadgroup:MTLSizeMake(threads, 1u, 1u)];
		} else {
			id<MTLComputePipelineState> pso = (cls == KernelClass::Mpp) ? st->pso_mpp : st->pso_mma;
			[enc setComputePipelineState:pso];
			[enc setBuffer:x_mm_buf offset:static_cast<NSUInteger>(x_mm_off) atIndex:0];
			[enc setBuffer:w.bufs[0] offset:0 atIndex:1];
			[enc setBuffer:w.bufs[1] offset:0 atIndex:2];
			[enc setBuffer:bias_buf offset:0 atIndex:3];
			[enc setBuffer:y offset:static_cast<NSUInteger>(y_off) atIndex:4];
			[enc setBytes:&mp length:sizeof(mp) atIndex:5];
			[enc dispatchThreadgroups:MTLSizeMake((g.R + METAL_MATMUL_BN - 1u) / METAL_MATMUL_BN,
							      (chunk + bm - 1u) / bm, 1u)
			    threadsPerThreadgroup:MTLSizeMake(METAL_MATMUL_THREADS, 1u, 1u)];
		}
		if (g.rot_out > 1u) {
			MetalFitqRotateOutParams rop{};
			rop.n_tokens        = chunk;
			rop.R               = g.R;
			rop.rot_out         = g.rot_out;
			rop.has_bias        = (bias != nil) ? 1u : 0u;
			rop.out_signs_phase = g.so_phase;

			[enc setComputePipelineState:st->pso_rotate_out];
			[enc setBuffer:y offset:static_cast<NSUInteger>(y_off) atIndex:0];
			[enc setBuffer:so_buf offset:0 atIndex:1];
			[enc setBuffer:bias_buf offset:0 atIndex:2];
			[enc setBytes:&rop length:sizeof(rop) atIndex:3];
			[enc dispatchThreadgroups:MTLSizeMake((g.R + 127u) / 128u, chunk, 1u)
			    threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
		}
	}
	if (scratch != nil)
		[scratch release];
	return 0;
}

int fitq_mtl_encode_moe_gate_up(const void *raw,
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
	const auto *st = static_cast<const FitqMetalState *>(raw);
	if (!st || enc == nil || x == nil || expert_ids == nil || moe_act == nil ||
	    n_tokens == 0u || top_k == 0u || d_model == 0u || d_ff_exp == 0u ||
	    exp_start >= exp_end)
		return -EINVAL;

	const uint32_t n_local = exp_end - exp_start;
	const MetalExpertWeight &u_ref = fused_gate_up ? gate_w : up_w;
	FitqGeom gg, ug;
	if (!fitq_mtl_check_expert_weight(st, gate_w, gg) ||
	    (!fused_gate_up && !fitq_mtl_check_expert_weight(st, u_ref, ug)))
		return -EINVAL;
	if (fused_gate_up)
		ug = gg;

	const uint64_t expected_gate_r = fused_gate_up ? static_cast<uint64_t>(d_ff_exp) * 2u
						       : static_cast<uint64_t>(d_ff_exp);
	if (gate_w.K != d_model || static_cast<uint64_t>(gate_w.R) != expected_gate_r ||
	    gate_w.n_experts < n_local)
		return -EINVAL;
	if (!fused_gate_up &&
	    (u_ref.K != d_model || u_ref.R != d_ff_exp || u_ref.n_experts < n_local))
		return -EINVAL;

	uint64_t x_need = 0u, tk_total = 0u, ids_need = 0u, act_need = 0u;
	if (__builtin_mul_overflow(static_cast<uint64_t>(n_tokens),
				   static_cast<uint64_t>(d_model) * sizeof(float), &x_need) ||
	    __builtin_mul_overflow(static_cast<uint64_t>(n_tokens),
				   static_cast<uint64_t>(top_k), &tk_total) ||
	    __builtin_mul_overflow(tk_total, sizeof(int32_t), &ids_need) ||
	    __builtin_mul_overflow(tk_total,
				   static_cast<uint64_t>(d_ff_exp) * sizeof(float), &act_need) ||
	    x_need > static_cast<uint64_t>([x length]) ||
	    ids_need > static_cast<uint64_t>([expert_ids length]) ||
	    act_need > static_cast<uint64_t>([moe_act length]))
		return -EINVAL;

	const FitqMoeGateUpPlan plan = fitq_moe_gate_up_plan(
		gg, ug, fused_gate_up, fitq_mtl_same_si_buf(gate_w, gg, u_ref, ug));

	const uint64_t halves = plan.need_rot_in ? (plan.share_rot ? 1u : 2u) : 0u;
	uint64_t per_tok_rot = 0u, per_tok_raw = 0u, per_tok_bytes = 0u;
	if (__builtin_mul_overflow(halves * static_cast<uint64_t>(top_k),
				   static_cast<uint64_t>(d_model) * sizeof(float),
				   &per_tok_rot) ||
	    __builtin_mul_overflow(2ULL * static_cast<uint64_t>(top_k),
				   static_cast<uint64_t>(d_ff_exp) * sizeof(float),
				   &per_tok_raw) ||
	    __builtin_add_overflow(per_tok_rot, per_tok_raw, &per_tok_bytes) ||
	    per_tok_bytes == 0u || per_tok_bytes + 256u > kFitqMaxScratch)
		return -ENOMEM;

	const uint32_t chunk_cap = static_cast<uint32_t>(
		std::min<uint64_t>(n_tokens, (kFitqMaxScratch - 256u) / per_tok_bytes));
	const size_t max_rot_bytes = static_cast<size_t>(chunk_cap) * static_cast<size_t>(per_tok_rot);
	const size_t raw_off       = (max_rot_bytes + 255u) & ~size_t(255u);
	const size_t max_raw_bytes = static_cast<size_t>(chunk_cap) * static_cast<size_t>(per_tok_raw);
	id<MTLBuffer> scratch = fitq_ensure_scratch(st, raw_off + max_raw_bytes);
	if (scratch == nil)
		return -ENOMEM;

	const FitqMtlSignBindings gsb = fitq_mtl_sign_bindings(st, gate_w, gg);
	const FitqMtlSignBindings usb = fitq_mtl_sign_bindings(st, u_ref, ug);

	const uint32_t g_rot_gx = fitq_moe_rotate_grid_x(gg, d_model);
	const uint32_t u_rot_gx = fitq_moe_rotate_grid_x(ug, d_model);
	uint32_t g_rot_threads = 256u, u_rot_threads = 256u;
	uint32_t g_rot_tg = 16u, u_rot_tg = 16u;
	fitq_rotate_in_launch_cfg(gg.is_mixed, gg.rot_in, d_model, g_rot_threads, g_rot_tg, 16u);
	fitq_rotate_in_launch_cfg(ug.is_mixed, ug.rot_in, d_model, u_rot_threads, u_rot_tg, 16u);

	for (uint32_t tok_start = 0u; tok_start < n_tokens; tok_start += chunk_cap) {
		const uint32_t chunk    = std::min<uint32_t>(chunk_cap, n_tokens - tok_start);
		const uint32_t chunk_tk = chunk * top_k;
		const uint32_t up_off   = (plan.need_rot_in && !plan.share_rot) ? (chunk_tk * d_model) : 0u;

		if (plan.need_rot_in) {
			fitq_mtl_encode_moe_rotate_in(st, enc, x, gate_w, gg, gsb, expert_ids, scratch,
						      chunk, top_k, d_model, tok_start, exp_start, exp_end,
						      0u, 0u, g_rot_gx, g_rot_threads, g_rot_tg);
			if (!plan.share_rot) {
				fitq_mtl_encode_moe_rotate_in(st, enc, x, u_ref, ug, usb, expert_ids, scratch,
							      chunk, top_k, d_model, tok_start, exp_start, exp_end,
							      0u, up_off, u_rot_gx, u_rot_threads, u_rot_tg);
			}
		}

		MetalFitqMoeParams mp = fitq_mtl_make_moe_params(
			gate_w, gg, gsb, u_ref, ug, usb, fused_gate_up, d_model, d_ff_exp, up_off);
		mp.n_tokens       = chunk;
		mp.top_k          = top_k;
		mp.tok_offset     = tok_start;
		mp.exp_start      = exp_start;
		mp.exp_end        = exp_end;
		mp.x_is_per_token = plan.need_rot_in ? 0u : 1u;

		[enc setComputePipelineState:st->pso_moe_gu_gemv];
		[enc setBuffer:(plan.need_rot_in ? scratch : x) offset:0 atIndex:0];
		[enc setBuffer:gate_w.bufs[0] offset:0 atIndex:1];
		[enc setBuffer:gate_w.bufs[1] offset:0 atIndex:2];
		[enc setBuffer:u_ref.bufs[0] offset:0 atIndex:3];
		[enc setBuffer:u_ref.bufs[1] offset:0 atIndex:4];
		[enc setBuffer:expert_ids offset:0 atIndex:5];
		[enc setBuffer:scratch offset:static_cast<NSUInteger>(raw_off) atIndex:6];
		[enc setBytes:&mp length:sizeof(mp) atIndex:7];
		const uint32_t gu_tgs_x   = (2u * d_ff_exp) / 16u;
		const uint32_t gu_threads = fitq_gemv_16row_threads(d_model, gu_tgs_x, chunk_tk);
		[enc dispatchThreadgroups:MTLSizeMake(gu_tgs_x, chunk_tk, 1u)
		    threadsPerThreadgroup:MTLSizeMake(gu_threads, 1u, 1u)];

		[enc setComputePipelineState:st->pso_moe_gu];
		[enc setBuffer:scratch offset:static_cast<NSUInteger>(raw_off) atIndex:0];
		[enc setBuffer:gate_w.bufs[0] offset:0 atIndex:1];
		[enc setBuffer:gsb.so_buf offset:0 atIndex:2];
		[enc setBuffer:u_ref.bufs[0] offset:0 atIndex:3];
		[enc setBuffer:usb.so_buf offset:0 atIndex:4];
		[enc setBuffer:expert_ids offset:0 atIndex:5];
		[enc setBuffer:moe_act offset:0 atIndex:6];
		[enc setBytes:&mp length:sizeof(mp) atIndex:7];
		[enc dispatchThreadgroups:MTLSizeMake((d_ff_exp + 127u) / 128u, chunk_tk, 1u)
		    threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
	}
	[scratch release];
	return 0;
}

int fitq_mtl_encode_moe_down(const void *raw,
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
	const auto *st = static_cast<const FitqMetalState *>(raw);
	if (!st || enc == nil || moe_act == nil || expert_ids == nil || expert_weights == nil ||
	    out_buf == nil || n_tokens == 0u || top_k == 0u || d_ff_exp == 0u || d_model == 0u ||
	    exp_start >= exp_end)
		return -EINVAL;

	const uint32_t n_local = exp_end - exp_start;
	FitqGeom dg;
	if (!fitq_mtl_check_expert_weight(st, down_w, dg) ||
	    down_w.K != d_ff_exp || down_w.R != d_model || down_w.n_experts < n_local)
		return -EINVAL;

	uint64_t tk_total = 0u, act_need = 0u, ids_need = 0u, w_need = 0u, out_need = 0u;
	if (__builtin_mul_overflow(static_cast<uint64_t>(n_tokens),
				   static_cast<uint64_t>(top_k), &tk_total) ||
	    __builtin_mul_overflow(tk_total,
				   static_cast<uint64_t>(d_ff_exp) * sizeof(float), &act_need) ||
	    __builtin_mul_overflow(tk_total, sizeof(int32_t), &ids_need) ||
	    __builtin_mul_overflow(tk_total, sizeof(float), &w_need) ||
	    __builtin_mul_overflow(static_cast<uint64_t>(n_tokens),
				   static_cast<uint64_t>(d_model) * sizeof(float), &out_need) ||
	    act_need > static_cast<uint64_t>([moe_act length]) ||
	    ids_need > static_cast<uint64_t>([expert_ids length]) ||
	    w_need > static_cast<uint64_t>([expert_weights length]) ||
	    out_need > static_cast<uint64_t>([out_buf length]))
		return -EINVAL;

	const bool need_rot_in = (dg.is_mixed && dg.si_plane < kMaxWeightPlanes) || dg.rot_in > 1u;
	uint64_t per_tok_rot = 0u, per_tok_raw = 0u, per_tok_bytes = 0u;
	if (need_rot_in &&
	    __builtin_mul_overflow(static_cast<uint64_t>(top_k),
				   static_cast<uint64_t>(d_ff_exp) * sizeof(float),
				   &per_tok_rot))
		return -ENOMEM;
	if (__builtin_mul_overflow(static_cast<uint64_t>(top_k),
				   static_cast<uint64_t>(d_model) * sizeof(float),
				   &per_tok_raw) ||
	    __builtin_add_overflow(per_tok_rot, per_tok_raw, &per_tok_bytes) ||
	    per_tok_bytes == 0u || per_tok_bytes + 256u > kFitqMaxScratch)
		return -ENOMEM;

	const uint32_t chunk_cap = static_cast<uint32_t>(
		std::min<uint64_t>(n_tokens, (kFitqMaxScratch - 256u) / per_tok_bytes));
	const size_t max_rot_bytes = static_cast<size_t>(chunk_cap) * static_cast<size_t>(per_tok_rot);
	const size_t raw_off       = (max_rot_bytes + 255u) & ~size_t(255u);
	const size_t max_raw_bytes = static_cast<size_t>(chunk_cap) * static_cast<size_t>(per_tok_raw);
	id<MTLBuffer> scratch = fitq_ensure_scratch(st, raw_off + max_raw_bytes);
	if (scratch == nil)
		return -ENOMEM;

	const FitqMtlSignBindings dsb = fitq_mtl_sign_bindings(st, down_w, dg);
	const uint32_t d_rot_gx = fitq_moe_rotate_grid_x(dg, d_ff_exp);
	uint32_t d_rot_threads = 256u, d_rot_tg = 16u;
	fitq_rotate_in_launch_cfg(dg.is_mixed, dg.rot_in, d_ff_exp, d_rot_threads, d_rot_tg, 16u);

	for (uint32_t tok_start = 0u; tok_start < n_tokens; tok_start += chunk_cap) {
		const uint32_t chunk    = std::min<uint32_t>(chunk_cap, n_tokens - tok_start);
		const uint32_t chunk_tk = chunk * top_k;

		if (need_rot_in) {
			fitq_mtl_encode_moe_rotate_in(st, enc, moe_act, down_w, dg, dsb, expert_ids, scratch,
						      chunk, top_k, d_ff_exp, tok_start, exp_start, exp_end,
						      1u, 0u, d_rot_gx, d_rot_threads, d_rot_tg);
		}

		MetalFitqMoeParams mp = fitq_mtl_make_moe_params(
			down_w, dg, dsb, down_w, dg, dsb, false, d_ff_exp, d_model, 0u);
		mp.n_tokens       = chunk;
		mp.top_k          = top_k;
		mp.tok_offset     = tok_start;
		mp.exp_start      = exp_start;
		mp.exp_end        = exp_end;
		mp.x_is_per_token = need_rot_in ? 0u : 1u;

		[enc setComputePipelineState:st->pso_moe_down_gemv];
		[enc setBuffer:(need_rot_in ? scratch : moe_act) offset:0 atIndex:0];
		[enc setBuffer:down_w.bufs[0] offset:0 atIndex:1];
		[enc setBuffer:down_w.bufs[1] offset:0 atIndex:2];
		[enc setBuffer:expert_ids offset:0 atIndex:3];
		[enc setBuffer:scratch offset:static_cast<NSUInteger>(raw_off) atIndex:4];
		[enc setBytes:&mp length:sizeof(mp) atIndex:5];
		const uint32_t dn_tgs_x   = d_model / 16u;
		const uint32_t dn_threads = fitq_gemv_16row_threads(d_ff_exp, dn_tgs_x, chunk_tk);
		[enc dispatchThreadgroups:MTLSizeMake(dn_tgs_x, chunk_tk, 1u)
		    threadsPerThreadgroup:MTLSizeMake(dn_threads, 1u, 1u)];

		[enc setComputePipelineState:st->pso_moe_down];
		[enc setBuffer:scratch offset:static_cast<NSUInteger>(raw_off) atIndex:0];
		[enc setBuffer:down_w.bufs[0] offset:0 atIndex:1];
		[enc setBuffer:dsb.so_buf offset:0 atIndex:2];
		[enc setBuffer:expert_ids offset:0 atIndex:3];
		[enc setBuffer:expert_weights offset:0 atIndex:4];
		[enc setBuffer:out_buf offset:0 atIndex:5];
		[enc setBytes:&mp length:sizeof(mp) atIndex:6];
		[enc dispatchThreadgroups:MTLSizeMake((d_model + 127u) / 128u, chunk, 1u)
		    threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
	}
	[scratch release];
	return 0;
}

/*
 * Rows of rot_row_bytes + raw_row_bytes each that fit the fixed scratch (the raw region starts 256-byte
 * aligned after the rotated rows, so 255 bytes stay in reserve); UINT64_MAX when a row needs no scratch.
 */
uint64_t fitq_scratch_rows(size_t scratch_bytes, uint64_t rot_row_bytes, uint64_t raw_row_bytes)
{
	const uint64_t per_row = rot_row_bytes + raw_row_bytes;
	if (per_row == 0u)
		return std::numeric_limits<uint64_t>::max();
	return (scratch_bytes > 255u) ? (static_cast<uint64_t>(scratch_bytes) - 255u) / per_row : 0u;
}

/*
 * Largest sorted-row count (n_tokens * top_k) the grouped gate/up and down encoders both serve for this
 * layer inside the 64 MiB scratch cap; 0 = unbounded (nothing rotates through scratch, or the layer is not
 * served by the grouped path). A launch over more rows returns -ENOTSUP and the layer runs per token.
 * It reads the same FitqMoeGateUpPlan as fitq_mtl_grouped_gu_scratch / fitq_mtl_grouped_down_scratch, so
 * the row bound handed to the scheduler never exceeds what the encoders and the per-layer veto accept.
 */
uint32_t fitq_mtl_max_grouped_moe_rows(const void              *raw,
				       const MetalExpertWeight &gate_w,
				       const MetalExpertWeight &up_w,
				       bool                     fused_gate_up,
				       const MetalExpertWeight &down_w,
				       uint32_t                 d_model,
				       uint32_t                 d_ff_exp)
{
	const auto              *st    = static_cast<const FitqMetalState *>(raw);
	const MetalExpertWeight &u_ref = fused_gate_up ? gate_w : up_w;
	FitqGeom                 gg, ug, dg;
	if (d_model == 0u || d_ff_exp == 0u ||
	    !fitq_mtl_check_expert_weight(st, gate_w, gg) ||
	    (!fused_gate_up && !fitq_mtl_check_expert_weight(st, u_ref, ug)) ||
	    !fitq_mtl_check_expert_weight(st, down_w, dg))
		return 0u; /* the encoders report unsupported weights themselves */
	if (fused_gate_up)
		ug = gg;

	const FitqMoeGateUpPlan plan = fitq_moe_gate_up_plan(
		gg, ug, fused_gate_up, fitq_mtl_same_si_buf(gate_w, gg, u_ref, ug));
	const uint64_t rot_halves = plan.need_rot_in ? (plan.share_rot ? 1u : 2u) : 0u;
	const uint64_t rot_row    = rot_halves * d_model * sizeof(float);
	const uint64_t raw_row    = plan.fuse_swiglu ? 0u : static_cast<uint64_t>(d_ff_exp) * sizeof(float);
	uint64_t       rows       = fitq_scratch_rows(kFitqMaxScratch, rot_row, raw_row);
	if (fitq_grouped_down_needs_rot_in(dg)) {
		rows = std::min(rows, fitq_scratch_rows(kFitqMaxScratch,
							static_cast<uint64_t>(d_ff_exp) * sizeof(float), 0u));
	}
	if (rows == std::numeric_limits<uint64_t>::max())
		return 0u;
	return static_cast<uint32_t>(std::clamp<uint64_t>(rows, 1u, std::numeric_limits<uint32_t>::max()));
}

int fitq_mtl_encode_moe_grouped_gate_up(const void *raw,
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
					MatmulPath path,
					uint32_t max_sorted_rows)
{
	const auto *st = static_cast<const FitqMetalState *>(raw);
	if (!st || enc == nil || sorted_x == nil || tile_map == nil || indirect_args == nil ||
	    sorted_act == nil || d_model == 0u || d_ff_exp == 0u)
		return -EINVAL;
	if (st->pso_rotate_in_grouped == nil || st->pso_moe_grouped_gu_mma == nil ||
	    st->pso_moe_grouped_gu_epilogue == nil)
		return -EINVAL;
	if (path == MatmulPath::Scalar)
		return -ENOTSUP;
	const bool use_mpp = (path == MatmulPath::Mpp) || (path == MatmulPath::Auto && st->have_mpp);
	if (use_mpp && (!st->have_mpp || st->pso_moe_grouped_gu_mpp == nil))
		return -ENOTSUP;
	if (fused_gate_up && (d_ff_exp % 128u != 0u))
		return -ENOTSUP;

	const MetalExpertWeight &u_ref = fused_gate_up ? gate_w : up_w;
	FitqGeom gg, ug;
	if (!fitq_mtl_check_expert_weight(st, gate_w, gg) ||
	    (!fused_gate_up && !fitq_mtl_check_expert_weight(st, u_ref, ug)))
		return -EINVAL;
	if (fused_gate_up)
		ug = gg;

	const uint64_t expected_gate_r = fused_gate_up ? static_cast<uint64_t>(d_ff_exp) * 2u
						       : static_cast<uint64_t>(d_ff_exp);
	if (gate_w.K != d_model || static_cast<uint64_t>(gate_w.R) != expected_gate_r ||
	    gate_w.n_experts == 0u)
		return -EINVAL;
	if (!fused_gate_up && (u_ref.K != d_model || u_ref.R != d_ff_exp || u_ref.n_experts == 0u))
		return -EINVAL;

	const uint64_t x_row_bytes   = static_cast<uint64_t>(d_model) * sizeof(float);
	const uint64_t act_row_bytes = static_cast<uint64_t>(d_ff_exp) * sizeof(float);
	const uint64_t cap_rows      = std::min(static_cast<uint64_t>([sorted_x length]) / x_row_bytes,
						static_cast<uint64_t>([sorted_act length]) / act_row_bytes);
	if (cap_rows == 0u ||
	    static_cast<uint64_t>([indirect_args length]) < sizeof(MetalMoeIndirectArgs) ||
	    (max_sorted_rows > 0u && static_cast<uint64_t>(max_sorted_rows) > cap_rows))
		return -EINVAL;
	const uint64_t max_rows = (max_sorted_rows > 0u) ? static_cast<uint64_t>(max_sorted_rows) : cap_rows;

	const FitqMoeGateUpPlan plan = fitq_moe_gate_up_plan(
		gg, ug, fused_gate_up, fitq_mtl_same_si_buf(gate_w, gg, u_ref, ug));

	uint64_t raw_up_off = 0u, total_scratch = 0u;
	uint32_t up_elem_off = 0u;
	if (!fitq_mtl_grouped_gu_scratch(plan, max_rows, d_model, d_ff_exp,
					 raw_up_off, total_scratch, up_elem_off))
		return -ENOTSUP;

	id<MTLBuffer> scratch = nil;
	if (total_scratch > 0u) {
		scratch = fitq_ensure_scratch(st, static_cast<size_t>(total_scratch));
		if (scratch == nil)
			return -ENOTSUP;
	}
	const FitqMtlSignBindings gsb = fitq_mtl_sign_bindings(st, gate_w, gg);
	const FitqMtlSignBindings usb = fitq_mtl_sign_bindings(st, u_ref, ug);
	const NSUInteger gu_ind_off   = static_cast<NSUInteger>(offsetof(MetalMoeIndirectArgs, gate_up));

	if (plan.need_rot_in) {
		fitq_mtl_encode_grouped_rotate_in(st, enc, sorted_x, gate_w, gg, gsb, tile_map,
						  indirect_args, gu_ind_off, scratch, d_model, 0u);
		if (!plan.share_rot) {
			fitq_mtl_encode_grouped_rotate_in(st, enc, sorted_x, u_ref, ug, usb, tile_map,
							  indirect_args, gu_ind_off, scratch, d_model,
							  up_elem_off);
		}
	}

	const MetalFitqMoeParams mp = fitq_mtl_make_moe_params(
		gate_w, gg, gsb, u_ref, ug, usb, fused_gate_up, d_model, d_ff_exp, up_elem_off);

	id<MTLComputePipelineState> pso_mm = use_mpp ? st->pso_moe_grouped_gu_mpp
						     : st->pso_moe_grouped_gu_mma;
	[enc setComputePipelineState:pso_mm];
	[enc setBuffer:(plan.need_rot_in ? scratch : sorted_x) offset:0 atIndex:0];
	[enc setBuffer:gate_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:gate_w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:u_ref.bufs[0] offset:0 atIndex:3];
	[enc setBuffer:u_ref.bufs[1] offset:0 atIndex:4];
	[enc setBuffer:tile_map offset:0 atIndex:5];
	[enc setBuffer:sorted_act offset:0 atIndex:6];
	[enc setBuffer:(scratch != nil ? scratch : st->dummy_u32_buf)
		offset:(plan.fuse_swiglu ? 0u : static_cast<NSUInteger>(raw_up_off))
	       atIndex:7];
	[enc setBytes:&mp length:sizeof(mp) atIndex:8];
	[enc dispatchThreadgroupsWithIndirectBuffer:indirect_args
			       indirectBufferOffset:gu_ind_off
			      threadsPerThreadgroup:MTLSizeMake(METAL_MATMUL_THREADS, 1u, 1u)];

	if (!plan.fuse_swiglu) {
		[enc setComputePipelineState:st->pso_moe_grouped_gu_epilogue];
		[enc setBuffer:sorted_act offset:0 atIndex:0];
		[enc setBuffer:scratch offset:static_cast<NSUInteger>(raw_up_off) atIndex:1];
		[enc setBuffer:gate_w.bufs[0] offset:0 atIndex:2];
		[enc setBuffer:gsb.so_buf offset:0 atIndex:3];
		[enc setBuffer:u_ref.bufs[0] offset:0 atIndex:4];
		[enc setBuffer:usb.so_buf offset:0 atIndex:5];
		[enc setBuffer:tile_map offset:0 atIndex:6];
		[enc setBytes:&mp length:sizeof(mp) atIndex:7];
		[enc dispatchThreadgroupsWithIndirectBuffer:indirect_args
				       indirectBufferOffset:gu_ind_off
				      threadsPerThreadgroup:MTLSizeMake(METAL_MATMUL_THREADS, 1u, 1u)];
	}

	if (scratch != nil)
		[scratch release];
	return 0;
}

int fitq_mtl_encode_moe_grouped_down(const void *raw,
				     id<MTLComputeCommandEncoder> enc,
				     id<MTLBuffer> sorted_act,
				     const MetalExpertWeight &down_w,
				     id<MTLBuffer> tile_map,
				     id<MTLBuffer> indirect_args,
				     id<MTLBuffer> sorted_out,
				     uint32_t d_ff_exp,
				     uint32_t d_model,
				     MatmulPath path,
				     uint32_t max_sorted_rows)
{
	const auto *st = static_cast<const FitqMetalState *>(raw);
	if (!st || enc == nil || sorted_act == nil || tile_map == nil || indirect_args == nil ||
	    sorted_out == nil || d_ff_exp == 0u || d_model == 0u)
		return -EINVAL;
	if (st->pso_rotate_in_grouped == nil || st->pso_moe_grouped_down_mma == nil ||
	    st->pso_rotate_out_grouped == nil)
		return -EINVAL;
	if (path == MatmulPath::Scalar)
		return -ENOTSUP;
	const bool use_mpp = (path == MatmulPath::Mpp) || (path == MatmulPath::Auto && st->have_mpp);
	if (use_mpp && (!st->have_mpp || st->pso_moe_grouped_down_mpp == nil))
		return -ENOTSUP;

	FitqGeom dg;
	if (!fitq_mtl_check_expert_weight(st, down_w, dg) ||
	    down_w.K != d_ff_exp || down_w.R != d_model || down_w.n_experts == 0u)
		return -EINVAL;

	const uint64_t act_row_bytes = static_cast<uint64_t>(d_ff_exp) * sizeof(float);
	const uint64_t out_row_bytes = static_cast<uint64_t>(d_model) * sizeof(float);
	const uint64_t cap_rows      = std::min(static_cast<uint64_t>([sorted_act length]) / act_row_bytes,
						static_cast<uint64_t>([sorted_out length]) / out_row_bytes);
	if (cap_rows == 0u ||
	    static_cast<uint64_t>([indirect_args length]) < sizeof(MetalMoeIndirectArgs) ||
	    (max_sorted_rows > 0u && static_cast<uint64_t>(max_sorted_rows) > cap_rows))
		return -EINVAL;
	const uint64_t max_rows = (max_sorted_rows > 0u) ? static_cast<uint64_t>(max_sorted_rows) : cap_rows;

	const bool need_rot_in  = fitq_grouped_down_needs_rot_in(dg);
	const bool need_rot_out = dg.is_mixed || dg.rot_out > 1u;
	const NSUInteger dn_ind_off = static_cast<NSUInteger>(offsetof(MetalMoeIndirectArgs, down));
	const FitqMtlSignBindings dsb = fitq_mtl_sign_bindings(st, down_w, dg);

	id<MTLBuffer> scratch = nil;
	if (need_rot_in) {
		uint64_t rot_bytes = 0u;
		if (!fitq_mtl_grouped_down_scratch(dg, max_rows, d_ff_exp, rot_bytes))
			return -ENOTSUP;
		scratch = fitq_ensure_scratch(st, static_cast<size_t>(rot_bytes));
		if (scratch == nil)
			return -ENOTSUP;
		fitq_mtl_encode_grouped_rotate_in(st, enc, sorted_act, down_w, dg, dsb, tile_map,
						  indirect_args, dn_ind_off, scratch, d_ff_exp, 0u);
	}

	const MetalFitqMoeParams mp = fitq_mtl_make_moe_params(
		down_w, dg, dsb, down_w, dg, dsb, false, d_ff_exp, d_model, 0u);

	id<MTLComputePipelineState> pso_mm = use_mpp ? st->pso_moe_grouped_down_mpp
						     : st->pso_moe_grouped_down_mma;
	[enc setComputePipelineState:pso_mm];
	[enc setBuffer:(need_rot_in ? scratch : sorted_act) offset:0 atIndex:0];
	[enc setBuffer:down_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:down_w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:tile_map offset:0 atIndex:3];
	[enc setBuffer:sorted_out offset:0 atIndex:4];
	[enc setBytes:&mp length:sizeof(mp) atIndex:5];
	[enc dispatchThreadgroupsWithIndirectBuffer:indirect_args
			       indirectBufferOffset:dn_ind_off
			      threadsPerThreadgroup:MTLSizeMake(METAL_MATMUL_THREADS, 1u, 1u)];

	if (need_rot_out) {
		[enc setComputePipelineState:st->pso_rotate_out_grouped];
		[enc setBuffer:sorted_out offset:0 atIndex:0];
		[enc setBuffer:down_w.bufs[0] offset:0 atIndex:1];
		[enc setBuffer:dsb.so_buf offset:0 atIndex:2];
		[enc setBuffer:tile_map offset:0 atIndex:3];
		[enc setBytes:&mp length:sizeof(mp) atIndex:4];
		[enc dispatchThreadgroupsWithIndirectBuffer:indirect_args
				       indirectBufferOffset:dn_ind_off
				      threadsPerThreadgroup:MTLSizeMake(METAL_MATMUL_THREADS, 1u, 1u)];
	}

	if (scratch != nil)
		[scratch release];
	return 0;
}

const MetalQuantOps kFitqMetalOps = {
	WeightFormat::Fitq,
	"fitq",
	&fitq_mtl_init_pipelines,
	&fitq_mtl_release_pipelines,
	&fitq_mtl_validate_bundle,
	&fitq_mtl_supports_weight,
	&fitq_mtl_supports_expert_weight,
	&fitq_mtl_encode_embed,
	&fitq_mtl_encode_matmul,
	&fitq_mtl_encode_moe_gate_up,
	&fitq_mtl_encode_moe_down,
	&fitq_mtl_encode_moe_grouped_gate_up,
	&fitq_mtl_encode_moe_grouped_down,
	nullptr, /* encode_moe_gate_up_situ */
	nullptr, /* encode_moe_grouped_gate_up_situ */
	&fitq_mtl_supports_grouped_moe_layer,
	&fitq_mtl_max_grouped_moe_rows,
	nullptr, /* encode_matmul_blocks */
	&fitq_mtl_supports_embed,
};

} /* namespace */

const MetalQuantOps &metal_fitq_quant_ops()
{
	return kFitqMetalOps;
}

void *metal_fitq_state_create()
{
	return new FitqMetalState();
}

void metal_fitq_state_destroy(void *state)
{
	fitq_mtl_release_pipelines(state);
	delete static_cast<FitqMetalState *>(state);
}

} /* namespace cinder */
