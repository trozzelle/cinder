/*
 * Cinder: engine/metal_quant_exl3.mm
 *
 * Metal handler for WeightFormat::Exl3 (native ExLlamaV3 trellis + Hadamard, zero-copy
 * 3-plane bundles), registered by MetalQuantRegistry (-fno-objc-arc, manual retain/release):
 *   plane 0  trellis  I16 OpaqueBlob [K/16, N_pad/16, 8 * halves]
 *   plane 1  suh      F16 / BF16 / F32 InputVec  [K]                (per-expert stride, 0 = shared)
 *   plane 2  svh      F16 / BF16 / F32 OutputVec [R]  or Tiled2D(128, 1) when N_pad > R
 *   format_flags = codebook | (half-bit ? 4 : 0), format_meta = {halves, N_pad}, group_size = 128
 *
 * Dispatch (all kernels run 128 threads per threadgroup, one 128-column Hadamard block per
 * threadgroup column; N_pad is always a multiple of 128):
 *   Scalar, or n_tokens < kWmmaMinTokens   matmul_exl3_gemv        grid (N_pad / 128, n_tokens)
 *   Wmma (Auto without Metal 4)            matmul_exl3_mma         grid (N_pad / 128, ceil(n / 32))
 *   Mpp  (Auto with Metal 4)               matmul_exl3_mpp         grid (N_pad / 128, ceil(n / 64))
 * Embedding lookup is not an EXL3 operation (embeddings stay GgmlBlock): encode_embed is
 * -ENOTSUP. The token-grouped MoE kernels consume the indirect dispatch records of
 * moe_group_tokens unchanged (see quant_exl3.metal for the 64 -> 128 column mapping).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_quant_exl3.h"
#include "kernels/metal_params.h"
#include "quant_exl3.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <type_traits>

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

/* Kernel family used for one dispatch (same selection contract as every other format). */
enum class KernelClass {
	Scalar, /* GEMV kernels */
	Mma,    /* Metal 3.1 simdgroup_matrix kernels, 32-token tiles */
	Mpp,    /* Metal 4 MetalPerformancePrimitives matmul2d kernels, 64-token tiles */
};

/*
 * Scalar, or fewer than kWmmaMinTokens rows -> Scalar; Mpp -> Mpp (or -ENOTSUP without a
 * Metal 4 library); Auto -> Mpp when the Metal 4 library is loaded, else Mma; Wmma -> Mma.
 */
int select_kernel_class(MatmulPath path, uint32_t n_tokens, bool have_mpp, KernelClass &out)
{
	if (path == MatmulPath::Mpp && !have_mpp)
		return -ENOTSUP;
	if (path == MatmulPath::Scalar || n_tokens < kWmmaMinTokens) {
		out = KernelClass::Scalar;
		return 0;
	}
	out = (path == MatmulPath::Mpp || (path == MatmulPath::Auto && have_mpp))
		      ? KernelClass::Mpp
		      : KernelClass::Mma;
	return 0;
}

/* -------------------------------------------------------------------------- */
/* Pipeline state                                                             */
/* -------------------------------------------------------------------------- */

struct Exl3MetalState {
	id<MTLComputePipelineState> pso_gemv                 = nil;
	id<MTLComputePipelineState> pso_mma                  = nil;
	id<MTLComputePipelineState> pso_mpp                  = nil;
	id<MTLComputePipelineState> pso_moe_gu               = nil;
	id<MTLComputePipelineState> pso_moe_down             = nil;
	id<MTLComputePipelineState> pso_moe_grouped_gu_mma   = nil;
	id<MTLComputePipelineState> pso_moe_grouped_down_mma = nil;
	id<MTLComputePipelineState> pso_moe_grouped_gu_mpp   = nil;
	id<MTLComputePipelineState> pso_moe_grouped_down_mpp = nil;
	bool                        have_mpp                 = false;
};

struct Exl3PsoSpec {
	const char *name;
	bool        metal4; /* built from the Metal 4 companion library, only when it is loaded */
	id<MTLComputePipelineState> Exl3MetalState::*slot;
};

const Exl3PsoSpec kExl3PsoSpecs[] = {
	{"matmul_exl3_gemv",                    false, &Exl3MetalState::pso_gemv},
	{"matmul_exl3_mma",                     false, &Exl3MetalState::pso_mma},
	{"moe_gate_up_swiglu_exl3",             false, &Exl3MetalState::pso_moe_gu},
	{"moe_down_weighted_reduce_exl3",       false, &Exl3MetalState::pso_moe_down},
	{"moe_grouped_gate_up_swiglu_exl3_mma", false, &Exl3MetalState::pso_moe_grouped_gu_mma},
	{"moe_grouped_down_exl3_mma",           false, &Exl3MetalState::pso_moe_grouped_down_mma},
	{"matmul_exl3_mpp",                     true,  &Exl3MetalState::pso_mpp},
	{"moe_grouped_gate_up_swiglu_exl3_mpp", true,  &Exl3MetalState::pso_moe_grouped_gu_mpp},
	{"moe_grouped_down_exl3_mpp",           true,  &Exl3MetalState::pso_moe_grouped_down_mpp},
};

void exl3_mtl_release_pipelines(void *raw)
{
	auto *st = static_cast<Exl3MetalState *>(raw);
	if (!st)
		return;
	for (const auto &spec : kExl3PsoSpecs)
		release_pso(st->*(spec.slot));
	st->have_mpp = false;
}

/*
 * Builds the Metal 3.1 PSOs from `library` and, when the Metal 4 companion library is
 * loaded, the MPP PSOs from it. Any failure (missing kernel, PSO compile error, a
 * threadgroup limit below the 128 threads every EXL3 kernel needs) rolls everything back.
 */
int exl3_mtl_init_pipelines(void *raw,
			    id<MTLDevice> device,
			    id<MTLLibrary> library,
			    id<MTLLibrary> metal4_library)
{
	auto *st = static_cast<Exl3MetalState *>(raw);
	if (!st || device == nil || library == nil)
		return -EINVAL;
	exl3_mtl_release_pipelines(st);
	for (const auto &spec : kExl3PsoSpecs) {
		if (spec.metal4 && metal4_library == nil)
			continue;
		id<MTLComputePipelineState> pso =
			make_pso(device, spec.metal4 ? metal4_library : library, spec.name);
		if (pso == nil) {
			exl3_mtl_release_pipelines(st);
			return -EIO;
		}
		if ([pso maxTotalThreadsPerThreadgroup] < METAL_MATMUL_THREADS) {
			std::fprintf(stderr,
				     "MetalQuantRegistry: PSO '%s' supports only %lu threads per threadgroup (need %u)\n",
				     spec.name,
				     static_cast<unsigned long>([pso maxTotalThreadsPerThreadgroup]),
				     static_cast<unsigned>(METAL_MATMUL_THREADS));
			release_pso(pso);
			exl3_mtl_release_pipelines(st);
			return -EIO;
		}
		st->*(spec.slot) = pso;
	}
	st->have_mpp = (metal4_library != nil);
	return 0;
}

/* -------------------------------------------------------------------------- */
/* Geometry & weight checks                                                   */
/* -------------------------------------------------------------------------- */

struct Exl3Geom {
	uint32_t K          = 0u;
	uint32_t R          = 0u;
	uint32_t n_pad      = 0u;
	uint32_t halves     = 0u;
	uint32_t codebook   = 0u;
	uint32_t suh_dtype  = 0u;
	uint32_t svh_dtype  = 0u;
	uint64_t suh_elem   = 0u;
	uint64_t svh_elem   = 0u;
	uint64_t trel_bytes = 0u; /* per matrix / expert */
	uint64_t suh_bytes  = 0u;
	uint64_t svh_bytes  = 0u;
};

/*
 * Validates the plane metadata of a MetalWeight / MetalExpertWeight against the EXL3 bundle
 * contract (the same geometry exl3_validate_bundle() enforces on the host bundle) and derives
 * the per-matrix plane sizes. Buffers are checked by the callers.
 */
template <typename W>
bool exl3_mtl_geom(const W &w, Exl3Geom &g)
{
	if (w.format != WeightFormat::Exl3 || w.type != GgmlType::Unknown || w.n_planes != 3u ||
	    w.group_size != kExl3HadamardDim || w.K == 0u || w.R == 0u ||
	    (w.K % kExl3HadamardDim) != 0u)
		return false;

	Exl3Codebook cb = Exl3Codebook::Inst3;
	if (!exl3_codebook_from_flags(w.format_flags, cb) || w.format_meta[0] == 0u ||
	    w.format_meta[0] > 16u)
		return false;
	const uint32_t halves = static_cast<uint32_t>(w.format_meta[0]);
	if (!exl3_halves_valid(halves, cb) ||
	    ((w.format_flags & kExl3FlagHalfBit) != 0u) != ((halves & 1u) != 0u) ||
	    w.bits != halves / 2u)
		return false;

	const uint64_t n_pad = w.format_meta[1];
	if (n_pad == 0u || n_pad > std::numeric_limits<uint32_t>::max() ||
	    (n_pad % kExl3HadamardDim) != 0u || n_pad < w.R || n_pad - w.R >= kExl3HadamardDim)
		return false;

	if (w.plane_dtypes[0] != PlaneDtype::I16 || w.plane_layouts[0] != PlaneLayout::OpaqueBlob ||
	    w.tile_r[0] != kExl3TileDim || w.tile_k[0] != kExl3TileDim || w.row_bytes[0] != 0u)
		return false;
	if (!plane_dtype_is_float(w.plane_dtypes[1]) || w.plane_layouts[1] != PlaneLayout::InputVec ||
	    w.row_bytes[1] != 0u || !plane_dtype_is_float(w.plane_dtypes[2]))
		return false;
	const uint64_t suh_eb = plane_dtype_bytes(w.plane_dtypes[1]);
	const uint64_t svh_eb = plane_dtype_bytes(w.plane_dtypes[2]);
	if (suh_eb == 0u || svh_eb == 0u)
		return false;
	if (n_pad == w.R) {
		if (w.plane_layouts[2] != PlaneLayout::OutputVec || w.tile_r[2] != 1u ||
		    w.tile_k[2] != 1u || w.row_bytes[2] != svh_eb)
			return false;
	} else {
		if (w.plane_layouts[2] != PlaneLayout::Tiled2D || w.tile_r[2] != kExl3HadamardDim ||
		    w.tile_k[2] != 1u || w.row_bytes[2] != kExl3HadamardDim * svh_eb)
			return false;
	}
	if constexpr (std::is_same_v<W, MetalWeight>) {
		for (uint32_t p = 0u; p < 3u; p++) {
			if (w.tile_row_phase[p] != 0u)
				return false;
		}
	}

	const uint64_t trel = exl3_trellis_nbytes(w.K, n_pad, halves);
	uint64_t suh_bytes = 0u, svh_bytes = 0u;
	if (trel == 0u ||
	    __builtin_mul_overflow(static_cast<uint64_t>(w.K), suh_eb, &suh_bytes) ||
	    __builtin_mul_overflow(n_pad, svh_eb, &svh_bytes))
		return false;

	g.K          = w.K;
	g.R          = w.R;
	g.n_pad      = static_cast<uint32_t>(n_pad);
	g.halves     = halves;
	g.codebook   = static_cast<uint32_t>(cb);
	g.suh_dtype  = static_cast<uint32_t>(w.plane_dtypes[1]);
	g.svh_dtype  = static_cast<uint32_t>(w.plane_dtypes[2]);
	g.suh_elem   = suh_eb;
	g.svh_elem   = svh_eb;
	g.trel_bytes = trel;
	g.suh_bytes  = suh_bytes;
	g.svh_bytes  = svh_bytes;
	return true;
}

bool exl3_mtl_supports_weight(const void *raw, const MetalWeight &w)
{
	const auto *st = static_cast<const Exl3MetalState *>(raw);
	if (!st || st->pso_gemv == nil || st->pso_mma == nil)
		return false;
	Exl3Geom g;
	if (!exl3_mtl_geom(w, g))
		return false;
	if (w.bufs[0] == nil || w.bufs[1] == nil || w.bufs[2] == nil)
		return false;
	return static_cast<uint64_t>([w.bufs[0] length]) >= g.trel_bytes &&
	       static_cast<uint64_t>([w.bufs[1] length]) >= g.suh_bytes &&
	       static_cast<uint64_t>([w.bufs[2] length]) >= g.svh_bytes;
}

/* True when n_experts slabs of `per` bytes at `stride` fit a buffer of `length` bytes. */
bool exl3_mtl_expert_span_ok(uint32_t n_experts, uint64_t stride, uint64_t per, uint64_t length)
{
	uint64_t off = 0u, need = 0u;
	return !__builtin_mul_overflow(static_cast<uint64_t>(n_experts - 1u), stride, &off) &&
	       !__builtin_add_overflow(off, per, &need) && need <= length;
}

bool exl3_mtl_supports_expert_weight(const void *raw, const MetalExpertWeight &w)
{
	const auto *st = static_cast<const Exl3MetalState *>(raw);
	if (!st || st->pso_moe_gu == nil || st->pso_moe_down == nil)
		return false;
	Exl3Geom g;
	if (!exl3_mtl_geom(w, g))
		return false;

	const uint64_t trel_stride = w.expert_stride[0];
	const uint64_t suh_stride  = w.expert_stride[1];
	const uint64_t svh_stride  = w.expert_stride[2];
	/* trellis tiles are read as 32-bit words; suh may be shared (stride 0); svh is per expert */
	if (trel_stride < g.trel_bytes || (trel_stride % 4u) != 0u)
		return false;
	if (suh_stride != 0u && (suh_stride < g.suh_bytes || (suh_stride % g.suh_elem) != 0u))
		return false;
	if (svh_stride < g.svh_bytes || (svh_stride % g.svh_elem) != 0u)
		return false;

	if (w.n_experts > 0u) {
		if (w.bufs[0] == nil || w.bufs[1] == nil || w.bufs[2] == nil)
			return false;
		if (!exl3_mtl_expert_span_ok(w.n_experts, trel_stride, g.trel_bytes,
					     static_cast<uint64_t>([w.bufs[0] length])) ||
		    !exl3_mtl_expert_span_ok(w.n_experts, suh_stride, g.suh_bytes,
					     static_cast<uint64_t>([w.bufs[1] length])) ||
		    !exl3_mtl_expert_span_ok(w.n_experts, svh_stride, g.svh_bytes,
					     static_cast<uint64_t>([w.bufs[2] length])))
			return false;
	}
	return true;
}

/* -------------------------------------------------------------------------- */
/* Encoders                                                                   */
/* -------------------------------------------------------------------------- */

/* Embeddings are never EXL3-quantized (they stay GgmlBlock). */
int exl3_mtl_encode_embed(const void *,
			  id<MTLComputeCommandEncoder>,
			  const MetalWeight &,
			  const int32_t *,
			  id<MTLBuffer>,
			  id<MTLBuffer>,
			  uint32_t,
			  uint32_t)
{
	return -ENOTSUP;
}

int exl3_mtl_encode_matmul(const void *raw,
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
	const auto *st = static_cast<const Exl3MetalState *>(raw);
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	if (!st || enc == nil || x == nil || y == nil || dummy_buf == nil ||
	    !exl3_mtl_supports_weight(raw, w))
		return -EINVAL;
	Exl3Geom g;
	if (!exl3_mtl_geom(w, g))
		return -EINVAL;
	const uint64_t x_need = static_cast<uint64_t>(x_byte_offset) +
				static_cast<uint64_t>(n_tokens) * g.K * sizeof(float);
	const uint64_t y_need = static_cast<uint64_t>(n_tokens) * g.R * sizeof(float);
	if (x_need > static_cast<uint64_t>([x length]) || y_need > static_cast<uint64_t>([y length]) ||
	    (bias != nil && static_cast<uint64_t>([bias length]) < static_cast<uint64_t>(g.R) * sizeof(float)))
		return -EINVAL;

	KernelClass cls = KernelClass::Scalar;
	const int src = select_kernel_class(matmul_path, n_tokens, st->have_mpp, cls);
	if (src != 0)
		return src;
	id<MTLComputePipelineState> pso = nil;
	uint32_t tile_m = 1u;
	switch (cls) {
	case KernelClass::Scalar: pso = st->pso_gemv; tile_m = 1u;                       break;
	case KernelClass::Mma:    pso = st->pso_mma;  tile_m = METAL_MATMUL_BM_MMA;      break;
	case KernelClass::Mpp:    pso = st->pso_mpp;  tile_m = METAL_MATMUL_BM_MPP;      break;
	}
	if (pso == nil)
		return -ENOTSUP;

	MetalExl3MatmulParams p{};
	p.n_tokens  = n_tokens;
	p.K         = g.K;
	p.R         = g.R;
	p.N_pad     = g.n_pad;
	p.halves    = g.halves;
	p.codebook  = g.codebook;
	p.suh_dtype = g.suh_dtype;
	p.svh_dtype = g.svh_dtype;
	p.has_bias  = (bias != nil) ? 1u : 0u;

	[enc setComputePipelineState:pso];
	[enc setBuffer:x offset:static_cast<NSUInteger>(x_byte_offset) atIndex:0];
	[enc setBuffer:w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:w.bufs[2] offset:0 atIndex:3];
	[enc setBuffer:(bias != nil ? bias : dummy_buf) offset:0 atIndex:4];
	[enc setBuffer:y offset:0 atIndex:5];
	[enc setBytes:&p length:sizeof(p) atIndex:6];
	[enc dispatchThreadgroups:MTLSizeMake(g.n_pad / kExl3HadamardDim,
					      (n_tokens + tile_m - 1u) / tile_m, 1u)
	    threadsPerThreadgroup:MTLSizeMake(METAL_MATMUL_THREADS, 1u, 1u)];
	return 0;
}

/*
 * Shared gate/up validation of the decode and grouped paths: both weights are supported
 * EXL3 expert weights over d_model inputs, share one padded width (the kernels walk both
 * trellises with the gate's tile-row stride), and a fused matrix carries gate then up in
 * 128-aligned column halves. Fills the geometry of the gate matrix.
 */
bool exl3_mtl_check_gate_up(const void *raw,
			    const MetalExpertWeight &gate_w,
			    const MetalExpertWeight &u_ref,
			    bool fused_gate_up,
			    uint32_t d_model,
			    uint32_t d_ff_exp,
			    Exl3Geom &gg,
			    Exl3Geom &ug)
{
	if (!exl3_mtl_supports_expert_weight(raw, gate_w) ||
	    !exl3_mtl_supports_expert_weight(raw, u_ref) ||
	    !exl3_mtl_geom(gate_w, gg) || !exl3_mtl_geom(u_ref, ug))
		return false;
	if (gate_w.bufs[0] == nil || gate_w.bufs[1] == nil || gate_w.bufs[2] == nil ||
	    u_ref.bufs[0] == nil || u_ref.bufs[1] == nil || u_ref.bufs[2] == nil)
		return false;
	if (gate_w.K != d_model || u_ref.K != d_model || gg.n_pad != ug.n_pad)
		return false;
	if (fused_gate_up) {
		/* up starts at column d_ff_exp of the same matrix: whole 128-column Hadamard blocks */
		if ((d_ff_exp % kExl3HadamardDim) != 0u ||
		    static_cast<uint64_t>(gate_w.R) < 2ULL * static_cast<uint64_t>(d_ff_exp))
			return false;
	} else if (gate_w.R < d_ff_exp || u_ref.R < d_ff_exp) {
		return false;
	}
	return true;
}

void exl3_mtl_fill_gate_up_strides(MetalExl3MoeParams &p,
				   const MetalExpertWeight &gate_w,
				   const MetalExpertWeight &u_ref,
				   const Exl3Geom &gg,
				   const Exl3Geom &ug)
{
	p.gate_halves      = gg.halves;
	p.gate_codebook    = gg.codebook;
	p.gate_suh_dtype   = gg.suh_dtype;
	p.gate_svh_dtype   = gg.svh_dtype;
	p.up_halves        = ug.halves;
	p.up_codebook      = ug.codebook;
	p.up_suh_dtype     = ug.suh_dtype;
	p.up_svh_dtype     = ug.svh_dtype;
	p.gate_trel_stride = gate_w.expert_stride[0];
	p.gate_suh_stride  = gate_w.expert_stride[1];
	p.gate_svh_stride  = gate_w.expert_stride[2];
	p.up_trel_stride   = u_ref.expert_stride[0];
	p.up_suh_stride    = u_ref.expert_stride[1];
	p.up_svh_stride    = u_ref.expert_stride[2];
}

int exl3_mtl_encode_moe_gate_up(const void *raw,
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
	const auto *st = static_cast<const Exl3MetalState *>(raw);
	if (!st || st->pso_moe_gu == nil || enc == nil || x == nil ||
	    expert_ids == nil || moe_act == nil ||
	    n_tokens == 0u || top_k == 0u || d_model == 0u || d_ff_exp == 0u)
		return -EINVAL;
	if (static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k) >
	    static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
		return -EINVAL;

	const MetalExpertWeight &u_ref = fused_gate_up ? gate_w : up_w;
	Exl3Geom gg, ug;
	if (!exl3_mtl_check_gate_up(raw, gate_w, u_ref, fused_gate_up, d_model, d_ff_exp, gg, ug))
		return -EINVAL;
	if (exp_start >= exp_end ||
	    (exp_end - exp_start) > gate_w.n_experts ||
	    (exp_end - exp_start) > u_ref.n_experts)
		return -EINVAL;

	MetalExl3MoeParams p{};
	p.n_tokens      = n_tokens;
	p.top_k         = top_k;
	p.K             = d_model;
	p.R             = d_ff_exp;
	p.N_pad         = gg.n_pad;
	p.exp_start     = exp_start;
	p.exp_end       = exp_end;
	p.fused_gate_up = fused_gate_up ? 1u : 0u;
	exl3_mtl_fill_gate_up_strides(p, gate_w, u_ref, gg, ug);

	[enc setComputePipelineState:st->pso_moe_gu];
	[enc setBuffer:x offset:0 atIndex:0];
	[enc setBuffer:gate_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:gate_w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:gate_w.bufs[2] offset:0 atIndex:3];
	[enc setBuffer:u_ref.bufs[0] offset:0 atIndex:4];
	[enc setBuffer:u_ref.bufs[1] offset:0 atIndex:5];
	[enc setBuffer:u_ref.bufs[2] offset:0 atIndex:6];
	[enc setBuffer:expert_ids offset:0 atIndex:7];
	[enc setBuffer:moe_act offset:0 atIndex:8];
	[enc setBytes:&p length:sizeof(p) atIndex:9];
	[enc dispatchThreadgroups:MTLSizeMake((d_ff_exp + kExl3HadamardDim - 1u) / kExl3HadamardDim,
					      static_cast<NSUInteger>(n_tokens) * top_k, 1u)
	    threadsPerThreadgroup:MTLSizeMake(METAL_MATMUL_THREADS, 1u, 1u)];
	return 0;
}

/* The down weight rides in the gate_* fields (shared by the decode and grouped paths). */
bool exl3_mtl_check_down(const void *raw,
			 const MetalExpertWeight &down_w,
			 uint32_t d_ff_exp,
			 uint32_t d_model,
			 Exl3Geom &dg)
{
	if (!exl3_mtl_supports_expert_weight(raw, down_w) || !exl3_mtl_geom(down_w, dg))
		return false;
	if (down_w.bufs[0] == nil || down_w.bufs[1] == nil || down_w.bufs[2] == nil)
		return false;
	return down_w.K == d_ff_exp && down_w.R >= d_model;
}

int exl3_mtl_encode_moe_down(const void *raw,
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
	const auto *st = static_cast<const Exl3MetalState *>(raw);
	if (!st || st->pso_moe_down == nil || enc == nil || moe_act == nil ||
	    expert_ids == nil || expert_weights == nil || out_buf == nil ||
	    n_tokens == 0u || top_k == 0u || d_ff_exp == 0u || d_model == 0u)
		return -EINVAL;
	if (static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k) >
	    static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
		return -EINVAL;

	Exl3Geom dg;
	if (!exl3_mtl_check_down(raw, down_w, d_ff_exp, d_model, dg))
		return -EINVAL;
	if (exp_start >= exp_end || (exp_end - exp_start) > down_w.n_experts)
		return -EINVAL;

	MetalExl3MoeParams p{};
	p.n_tokens         = n_tokens;
	p.top_k            = top_k;
	p.K                = d_ff_exp;
	p.R                = d_model;
	p.N_pad            = dg.n_pad;
	p.exp_start        = exp_start;
	p.exp_end          = exp_end;
	p.fused_gate_up    = 0u;
	p.gate_halves      = dg.halves;
	p.gate_codebook    = dg.codebook;
	p.gate_suh_dtype   = dg.suh_dtype;
	p.gate_svh_dtype   = dg.svh_dtype;
	p.gate_trel_stride = down_w.expert_stride[0];
	p.gate_suh_stride  = down_w.expert_stride[1];
	p.gate_svh_stride  = down_w.expert_stride[2];

	[enc setComputePipelineState:st->pso_moe_down];
	[enc setBuffer:moe_act offset:0 atIndex:0];
	[enc setBuffer:down_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:down_w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:down_w.bufs[2] offset:0 atIndex:3];
	[enc setBuffer:expert_ids offset:0 atIndex:4];
	[enc setBuffer:expert_weights offset:0 atIndex:5];
	[enc setBuffer:out_buf offset:0 atIndex:6];
	[enc setBytes:&p length:sizeof(p) atIndex:7];
	[enc dispatchThreadgroups:MTLSizeMake((d_model + kExl3HadamardDim - 1u) / kExl3HadamardDim,
					      n_tokens, 1u)
	    threadsPerThreadgroup:MTLSizeMake(METAL_MATMUL_THREADS, 1u, 1u)];
	return 0;
}

/* Grouped-MoE launch driven by the GPU-written dispatch record at `offset`. */
void exl3_mtl_dispatch_grouped(id<MTLComputeCommandEncoder> enc,
			       id<MTLBuffer> indirect_args,
			       size_t offset)
{
	[enc dispatchThreadgroupsWithIndirectBuffer:indirect_args
			       indirectBufferOffset:static_cast<NSUInteger>(offset)
			      threadsPerThreadgroup:MTLSizeMake(METAL_MATMUL_THREADS, 1u, 1u)];
}

int exl3_mtl_encode_moe_grouped_gate_up(const void *raw,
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
					MatmulPath matmul_path)
{
	const auto *st = static_cast<const Exl3MetalState *>(raw);
	if (!st || enc == nil || sorted_x == nil || tile_map == nil || indirect_args == nil ||
	    sorted_act == nil || d_model == 0u || d_ff_exp == 0u)
		return -EINVAL;

	const MetalExpertWeight &u_ref = fused_gate_up ? gate_w : up_w;
	Exl3Geom gg, ug;
	if (!exl3_mtl_check_gate_up(raw, gate_w, u_ref, fused_gate_up, d_model, d_ff_exp, gg, ug))
		return -EINVAL;

	KernelClass cls = KernelClass::Scalar;
	const int rc = select_kernel_class(matmul_path, kWmmaMinTokens, st->have_mpp, cls);
	if (rc != 0)
		return rc;
	id<MTLComputePipelineState> pso = (cls == KernelClass::Mpp) ? st->pso_moe_grouped_gu_mpp
								    : st->pso_moe_grouped_gu_mma;
	if (cls == KernelClass::Scalar || pso == nil)
		return -ENOTSUP;

	MetalExl3MoeGroupedParams p{};
	p.K               = d_model;
	p.R               = d_ff_exp;
	p.N_pad           = gg.n_pad;
	p.fused_gate_up   = fused_gate_up ? 1u : 0u;
	p.gate_halves     = gg.halves;
	p.gate_codebook   = gg.codebook;
	p.gate_suh_dtype  = gg.suh_dtype;
	p.gate_svh_dtype  = gg.svh_dtype;
	p.up_halves       = ug.halves;
	p.up_codebook     = ug.codebook;
	p.up_suh_dtype    = ug.suh_dtype;
	p.up_svh_dtype    = ug.svh_dtype;
	p.gate_trel_stride = gate_w.expert_stride[0];
	p.gate_suh_stride  = gate_w.expert_stride[1];
	p.gate_svh_stride  = gate_w.expert_stride[2];
	p.up_trel_stride   = u_ref.expert_stride[0];
	p.up_suh_stride    = u_ref.expert_stride[1];
	p.up_svh_stride    = u_ref.expert_stride[2];

	[enc setComputePipelineState:pso];
	[enc setBuffer:sorted_x offset:0 atIndex:0];
	[enc setBuffer:gate_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:gate_w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:gate_w.bufs[2] offset:0 atIndex:3];
	[enc setBuffer:u_ref.bufs[0] offset:0 atIndex:4];
	[enc setBuffer:u_ref.bufs[1] offset:0 atIndex:5];
	[enc setBuffer:u_ref.bufs[2] offset:0 atIndex:6];
	[enc setBuffer:tile_map offset:0 atIndex:7];
	[enc setBuffer:sorted_act offset:0 atIndex:8];
	[enc setBytes:&p length:sizeof(p) atIndex:9];
	exl3_mtl_dispatch_grouped(enc, indirect_args, offsetof(MetalMoeIndirectArgs, gate_up));
	return 0;
}

int exl3_mtl_encode_moe_grouped_down(const void *raw,
				     id<MTLComputeCommandEncoder> enc,
				     id<MTLBuffer> sorted_act,
				     const MetalExpertWeight &down_w,
				     id<MTLBuffer> tile_map,
				     id<MTLBuffer> indirect_args,
				     id<MTLBuffer> sorted_out,
				     uint32_t d_ff_exp,
				     uint32_t d_model,
				     MatmulPath matmul_path)
{
	const auto *st = static_cast<const Exl3MetalState *>(raw);
	if (!st || enc == nil || sorted_act == nil || tile_map == nil || indirect_args == nil ||
	    sorted_out == nil || d_ff_exp == 0u || d_model == 0u)
		return -EINVAL;

	Exl3Geom dg;
	if (!exl3_mtl_check_down(raw, down_w, d_ff_exp, d_model, dg))
		return -EINVAL;

	KernelClass cls = KernelClass::Scalar;
	const int rc = select_kernel_class(matmul_path, kWmmaMinTokens, st->have_mpp, cls);
	if (rc != 0)
		return rc;
	id<MTLComputePipelineState> pso = (cls == KernelClass::Mpp) ? st->pso_moe_grouped_down_mpp
								    : st->pso_moe_grouped_down_mma;
	if (cls == KernelClass::Scalar || pso == nil)
		return -ENOTSUP;

	MetalExl3MoeGroupedParams p{};
	p.K                = d_ff_exp;
	p.R                = d_model;
	p.N_pad            = dg.n_pad;
	p.fused_gate_up    = 0u;
	p.gate_halves      = dg.halves;
	p.gate_codebook    = dg.codebook;
	p.gate_suh_dtype   = dg.suh_dtype;
	p.gate_svh_dtype   = dg.svh_dtype;
	p.gate_trel_stride = down_w.expert_stride[0];
	p.gate_suh_stride  = down_w.expert_stride[1];
	p.gate_svh_stride  = down_w.expert_stride[2];

	[enc setComputePipelineState:pso];
	[enc setBuffer:sorted_act offset:0 atIndex:0];
	[enc setBuffer:down_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:down_w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:down_w.bufs[2] offset:0 atIndex:3];
	[enc setBuffer:tile_map offset:0 atIndex:4];
	[enc setBuffer:sorted_out offset:0 atIndex:5];
	[enc setBytes:&p length:sizeof(p) atIndex:6];
	exl3_mtl_dispatch_grouped(enc, indirect_args, offsetof(MetalMoeIndirectArgs, down));
	return 0;
}

const MetalQuantOps kExl3MetalOps = {
	WeightFormat::Exl3,
	"exl3",
	&exl3_mtl_init_pipelines,
	&exl3_mtl_release_pipelines,
	&exl3_validate_bundle,
	&exl3_mtl_supports_weight,
	&exl3_mtl_supports_expert_weight,
	&exl3_mtl_encode_embed,
	&exl3_mtl_encode_matmul,
	&exl3_mtl_encode_moe_gate_up,
	&exl3_mtl_encode_moe_down,
	&exl3_mtl_encode_moe_grouped_gate_up,
	&exl3_mtl_encode_moe_grouped_down,
};

} /* namespace */

const MetalQuantOps &exl3_metal_ops()
{
	return kExl3MetalOps;
}

void *exl3_metal_state_create()
{
	return new Exl3MetalState();
}

void exl3_metal_state_destroy(void *state)
{
	delete static_cast<Exl3MetalState *>(state);
}

} /* namespace cinder */
