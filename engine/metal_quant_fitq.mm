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

#include "metal_quant_fitq.h"
#include "kernels/metal_params.h"
#include "quant_fitq.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <mutex>
#include <type_traits>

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
	id<MTLComputePipelineState> pso_rotate_in       = nil;
	id<MTLComputePipelineState> pso_rotate_out      = nil;
	id<MTLComputePipelineState> pso_embed_int8row   = nil;
	id<MTLComputePipelineState> pso_embed_packedrow = nil;
	id<MTLComputePipelineState> pso_gemv            = nil;
	id<MTLComputePipelineState> pso_mma             = nil;
	id<MTLComputePipelineState> pso_mpp             = nil;
	id<MTLComputePipelineState> pso_rotate_in_moe   = nil;
	id<MTLComputePipelineState> pso_moe_gu_gemv     = nil;
	id<MTLComputePipelineState> pso_moe_gu          = nil;
	id<MTLComputePipelineState> pso_moe_down_gemv             = nil;
	id<MTLComputePipelineState> pso_moe_down                  = nil;
	id<MTLComputePipelineState> pso_rotate_in_grouped         = nil;
	id<MTLComputePipelineState> pso_moe_grouped_gu_mma        = nil;
	id<MTLComputePipelineState> pso_moe_grouped_gu_mpp        = nil;
	id<MTLComputePipelineState> pso_moe_grouped_gu_epilogue   = nil;
	id<MTLComputePipelineState> pso_moe_grouped_down_mma      = nil;
	id<MTLComputePipelineState> pso_moe_grouped_down_mpp      = nil;
	id<MTLComputePipelineState> pso_rotate_out_grouped        = nil;
	id<MTLDevice>               device              = nil;
	id<MTLBuffer>               dummy_u32_buf       = nil;
	/*
	 * Single-queue serialization invariant: scratch_buf holds ephemeral rotated
	 * activations within one Metal command buffer/encoder serialized on one
	 * MTLCommandQueue. scratch_mu guards lazy growth/release across host callers;
	 * fitq_ensure_scratch() returns a +1 retained MTLBuffer so concurrent growth
	 * or release cannot invalidate a buffer while an encoder is binding it.
	 */
	mutable std::mutex          scratch_mu;
	mutable id<MTLBuffer>       scratch_buf         = nil;
	mutable size_t              scratch_bytes       = 0u;
	bool                        have_mpp            = false;
};

struct FitqPsoSpec {
	const char *name;
	bool        metal4;
	uint32_t    min_threads;
	id<MTLComputePipelineState> FitqMetalState::*slot;
};

const FitqPsoSpec kFitqPsoSpecs[] = {
	{"fitq_rotate_in",                false, 256u,                 &FitqMetalState::pso_rotate_in},
	{"fitq_rotate_out",               false, 32u,                  &FitqMetalState::pso_rotate_out},
	{"embed_lookup_fitq_int8row",     false, 256u,                 &FitqMetalState::pso_embed_int8row},
	{"embed_lookup_fitq_packedrow",   false, 64u,                  &FitqMetalState::pso_embed_packedrow},
	{"matmul_fitq_gemv",              false, METAL_MATMUL_THREADS, &FitqMetalState::pso_gemv},
	{"matmul_fitq_mma",               false, METAL_MATMUL_THREADS, &FitqMetalState::pso_mma},
	{"matmul_fitq_mpp",               true,  METAL_MATMUL_THREADS, &FitqMetalState::pso_mpp},
	{"fitq_rotate_in_moe",            false, 256u,                 &FitqMetalState::pso_rotate_in_moe},
	{"moe_gate_up_gemv_fitq",         false, 128u,                 &FitqMetalState::pso_moe_gu_gemv},
	{"moe_gate_up_swiglu_fitq",       false, 32u,                  &FitqMetalState::pso_moe_gu},
	{"moe_down_gemv_fitq",                        false, 128u,                 &FitqMetalState::pso_moe_down_gemv},
	{"moe_down_weighted_reduce_fitq",             false, 32u,                  &FitqMetalState::pso_moe_down},
	{"fitq_rotate_in_grouped",                    false, 256u,                 &FitqMetalState::pso_rotate_in_grouped},
	{"moe_grouped_gate_up_fitq_mma",              false, METAL_MATMUL_THREADS, &FitqMetalState::pso_moe_grouped_gu_mma},
	{"moe_grouped_gate_up_fitq_mpp",              true,  METAL_MATMUL_THREADS, &FitqMetalState::pso_moe_grouped_gu_mpp},
	{"moe_grouped_gate_up_swiglu_epilogue_fitq",  false, METAL_MATMUL_THREADS, &FitqMetalState::pso_moe_grouped_gu_epilogue},
	{"moe_grouped_down_fitq_mma",                 false, METAL_MATMUL_THREADS, &FitqMetalState::pso_moe_grouped_down_mma},
	{"moe_grouped_down_fitq_mpp",                 true,  METAL_MATMUL_THREADS, &FitqMetalState::pso_moe_grouped_down_mpp},
	{"fitq_rotate_out_grouped",                   false, METAL_MATMUL_THREADS, &FitqMetalState::pso_rotate_out_grouped},
};

uint32_t fitq_max_mixed_rot_in(uint32_t K)
{
	const uint32_t cap = std::min<uint32_t>(K, 4096u);
	uint32_t       p   = 1u;
	while ((p << 1) <= cap)
		p <<= 1;
	return p;
}

void fitq_rotate_in_launch_cfg(bool is_mixed, uint32_t rot_in, uint32_t K,
			       uint32_t &out_threads, size_t &out_tg_bytes)
{
	const uint32_t eff_rot = is_mixed ? fitq_max_mixed_rot_in(K) : rot_in;
	if (eff_rot <= 128u) {
		out_threads  = is_mixed ? 256u : 32u;
		out_tg_bytes = 16u; /* Metal requires nonzero 16B-aligned TG length; unused when rot_in <= 128 */
	} else {
		out_threads  = is_mixed ? 256u : std::min<uint32_t>(256u, eff_rot / 4u);
		out_tg_bytes = static_cast<size_t>(eff_rot) * sizeof(float);
	}
}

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
			std::fprintf(stderr,
				     "MetalQuantRegistry: PSO '%s' supports only %lu threads per threadgroup (need %u)\n",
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
/* Geometry & weight checks                                                   */
/* -------------------------------------------------------------------------- */

struct FitqGeom {
	uint32_t K         = 0u;
	uint32_t R         = 0u;
	FitqKind kind      = FitqKind::Packed;
	FitqCode code      = FitqCode::None;
	uint32_t rot_in    = 1u;
	uint32_t rot_out   = 1u;
	uint32_t w_words   = 0u; /* W (u32 words per 256-val tile/piece) for Packed & PackedRow */
	uint32_t row_words = 0u; /* S (u32 words per row) for PackedRow */
	float    unit_f32  = 1.0f;
	bool     is_mixed  = false;
	uint32_t si_plane  = kMaxWeightPlanes;
	uint32_t so_plane  = kMaxWeightPlanes;
	uint64_t p0_bytes  = 0u; /* per matrix / expert */
	uint64_t p1_bytes  = 0u;
	uint64_t si_bytes  = 0u;
	uint64_t so_bytes  = 0u;
	uint32_t so_phase  = 0u;
};

template <typename W>
bool fitq_mtl_geom(const W &w, FitqGeom &g)
{
	constexpr bool is_expert = std::is_same_v<W, MetalExpertWeight>;
	if (w.format != WeightFormat::Fitq || w.type != GgmlType::Unknown ||
	    w.K == 0u || w.R == 0u)
		return false;
	if (!fitq_flags_valid(w.format_flags) || w.format_meta[1] != 0u)
		return false;

	const bool is_mixed = fitq_is_mixed_expert(w.format_flags);
	if (is_mixed && !is_expert)
		return false;
	if (w.n_planes != fitq_expected_n_planes(w.format_flags))
		return false;

	g = FitqGeom{};
	g.K        = w.K;
	g.R        = w.R;
	g.is_mixed = is_mixed;
	g.si_plane = fitq_sign_in_plane(w.format_flags);
	g.so_plane = fitq_out_signs_plane(w.format_flags);

	if constexpr (!is_expert) {
		for (uint32_t p = 0u; p < w.n_planes; p++) {
			if (p != g.so_plane && w.tile_row_phase[p] != 0u)
				return false;
		}
	}

	if (is_mixed) {
		if constexpr (is_expert) {
			if (w.format_meta[0] != 0u ||
			    (w.K % kFitqTileDim) != 0u || (w.R % kFitqTileDim) != 0u)
				return false;
			if (w.plane_dtypes[0] != PlaneDtype::U8 ||
			    w.plane_layouts[0] != PlaneLayout::OpaqueBlob ||
			    w.expert_stride[0] <= sizeof(FitqExpertMeta) ||
			    (w.expert_stride[0] % 16u) != 0u)
				return false;
			g.p0_bytes = w.expert_stride[0];
		}
	} else {
		const FitqKind kind      = fitq_kind_from_flags(w.format_flags);
		const FitqCode code      = fitq_code_from_flags(w.format_flags);
		const uint32_t rot_in    = fitq_rot_in(w.format_flags);
		const uint32_t rot_out   = fitq_rot_out(w.format_flags);
		const uint32_t unit_bits = fitq_meta0_unit_bits(w.format_meta[0]);
		const uint32_t meta_w    = fitq_meta0_words(w.format_meta[0]);

		if (is_expert && (kind == FitqKind::Int8Row || kind == FitqKind::PackedRow))
			return false;

		g.kind    = kind;
		g.code    = code;
		g.rot_in  = rot_in;
		g.rot_out = rot_out;

		if (kind == FitqKind::Packed) {
			const FitqCodeSpec *spec = fitq_code_spec(code);
			if (!spec || !fitq_unit_bits_valid(unit_bits) || meta_w != spec->W ||
			    w.bits != spec->bits_half / 2u)
				return false;
			if ((w.K % kFitqTileDim) != 0u || (w.R % kFitqTileDim) != 0u ||
			    (w.K % rot_in) != 0u || (w.R % rot_out) != 0u)
				return false;
			const uint64_t strip_bytes = static_cast<uint64_t>(w.K / kFitqTileDim) *
						     static_cast<uint64_t>(spec->W) * 4u;
			if (strip_bytes == 0u || strip_bytes > std::numeric_limits<uint32_t>::max())
				return false;
			if (w.plane_dtypes[0] != PlaneDtype::U32 ||
			    w.plane_layouts[0] != PlaneLayout::Tiled2D ||
			    w.tile_r[0] != kFitqTileDim || w.tile_k[0] != kFitqTileDim ||
			    w.row_bytes[0] != static_cast<uint32_t>(strip_bytes))
				return false;
			if (__builtin_mul_overflow(static_cast<uint64_t>(w.R / kFitqTileDim),
						   strip_bytes, &g.p0_bytes))
				return false;
			g.w_words  = spec->W;
			g.unit_f32 = fitq_unit_from_bits(unit_bits);
		} else if (kind == FitqKind::Plain8) {
			if (code != FitqCode::None || unit_bits != 0x3F800000u ||
			    meta_w != 0u || w.bits != 8u)
				return false;
			if ((w.K % kFitqTileDim) != 0u || (w.R % kFitqTileDim) != 0u ||
			    (w.K % rot_in) != 0u || (w.R % rot_out) != 0u)
				return false;
			if (w.plane_dtypes[0] != PlaneDtype::U8 ||
			    w.plane_layouts[0] != PlaneLayout::RowMajor ||
			    w.row_bytes[0] != w.K)
				return false;
			if (__builtin_mul_overflow(static_cast<uint64_t>(w.R),
						   static_cast<uint64_t>(w.K), &g.p0_bytes))
				return false;
			g.unit_f32 = 1.0f;
		} else if (kind == FitqKind::Int8Row) {
			if (code != FitqCode::None || unit_bits != 0x3F800000u ||
			    meta_w != 0u || w.bits != 8u)
				return false;
			if (w.plane_dtypes[0] != PlaneDtype::U8 ||
			    w.plane_layouts[0] != PlaneLayout::RowMajor ||
			    w.row_bytes[0] != w.K)
				return false;
			if (__builtin_mul_overflow(static_cast<uint64_t>(w.R),
						   static_cast<uint64_t>(w.K), &g.p0_bytes))
				return false;
			g.unit_f32 = 1.0f;
		} else {
			/* FitqKind::PackedRow */
			const FitqCodeSpec *spec = fitq_code_spec(code);
			if (!spec || !fitq_unit_bits_valid(unit_bits) || (w.K % 32u) != 0u)
				return false;
			const uint32_t S = fitq_packedrow_row_words(*spec, w.K);
			if (S == 0u || meta_w != S || w.bits != spec->bits_half / 2u)
				return false;
			const uint64_t rb = static_cast<uint64_t>(S) * 4u;
			if (rb > std::numeric_limits<uint32_t>::max())
				return false;
			if (w.plane_dtypes[0] != PlaneDtype::U32 ||
			    w.plane_layouts[0] != PlaneLayout::RowMajor ||
			    w.row_bytes[0] != static_cast<uint32_t>(rb))
				return false;
			if (__builtin_mul_overflow(static_cast<uint64_t>(w.R), rb, &g.p0_bytes))
				return false;
			g.w_words   = spec->W;
			g.row_words = S;
			g.unit_f32  = fitq_unit_from_bits(unit_bits);
		}
	}

	/* Plane 1: s_row / scale (fp16[R]) */
	if (w.plane_dtypes[1] != PlaneDtype::F16 ||
	    w.plane_layouts[1] != PlaneLayout::OutputVec ||
	    w.row_bytes[1] != 2u)
		return false;
	g.p1_bytes = static_cast<uint64_t>(w.R) * 2u;

	/* Optional sign_in plane */
	if (g.si_plane < kMaxWeightPlanes) {
		if (g.si_plane >= w.n_planes ||
		    w.plane_dtypes[g.si_plane] != PlaneDtype::U32 ||
		    w.plane_layouts[g.si_plane] != PlaneLayout::InputVec ||
		    w.row_bytes[g.si_plane] != 0u)
			return false;
		g.si_bytes = ((static_cast<uint64_t>(w.K) + 31u) / 32u) * 4u;
	}

	/* Optional out_signs plane */
	if (g.so_plane < kMaxWeightPlanes) {
		if (g.so_plane >= w.n_planes || w.plane_dtypes[g.so_plane] != PlaneDtype::U32)
			return false;
		uint32_t phase = 0u;
		if constexpr (!is_expert) {
			phase = w.tile_row_phase[g.so_plane];
			if (phase >= 32u || (g.rot_out > 0u && (phase % g.rot_out) != 0u))
				return false;
		}
		const PlaneLayout lo = w.plane_layouts[g.so_plane];
		if (lo == PlaneLayout::Tiled2D) {
			if (w.tile_r[g.so_plane] != 32u || w.tile_k[g.so_plane] != 1u ||
			    w.row_bytes[g.so_plane] != 4u)
				return false;
		} else if (lo == PlaneLayout::OpaqueBlob) {
			if (phase != 0u)
				return false;
		} else {
			return false;
		}
		g.so_phase = phase;
		g.so_bytes = ((static_cast<uint64_t>(phase) + static_cast<uint64_t>(w.R) + 31u) / 32u) * 4u;
	}

	return true;
}

int fitq_mtl_validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert)
{
	return fitq_validate_bundle(wb, K, R, is_expert);
}

bool fitq_mtl_supports_weight(const void *raw, const MetalWeight &w)
{
	const auto *st = static_cast<const FitqMetalState *>(raw);
	if (!st || st->pso_rotate_in == nil || st->pso_rotate_out == nil ||
	    st->pso_embed_int8row == nil || st->pso_embed_packedrow == nil ||
	    st->pso_gemv == nil || st->pso_mma == nil ||
	    st->dummy_u32_buf == nil || st->device == nil)
		return false;
	FitqGeom g;
	if (!fitq_mtl_geom(w, g))
		return false;
	for (uint32_t p = 0u; p < w.n_planes; p++) {
		if (w.bufs[p] == nil)
			return false;
	}
	if (static_cast<uint64_t>([w.bufs[0] length]) < g.p0_bytes ||
	    static_cast<uint64_t>([w.bufs[1] length]) < g.p1_bytes)
		return false;
	if (g.si_plane < kMaxWeightPlanes &&
	    static_cast<uint64_t>([w.bufs[g.si_plane] length]) < g.si_bytes)
		return false;
	if (g.so_plane < kMaxWeightPlanes &&
	    static_cast<uint64_t>([w.bufs[g.so_plane] length]) < g.so_bytes)
		return false;
	return true;
}

bool fitq_mtl_expert_span_ok(uint32_t n_experts, uint64_t stride, uint64_t per, uint64_t length)
{
	uint64_t off = 0u, need = 0u;
	return !__builtin_mul_overflow(static_cast<uint64_t>(n_experts - 1u), stride, &off) &&
	       !__builtin_add_overflow(off, per, &need) && need <= length;
}

bool fitq_mtl_supports_expert_weight(const void *raw, const MetalExpertWeight &w)
{
	const auto *st = static_cast<const FitqMetalState *>(raw);
	if (!st || st->pso_rotate_in_moe == nil || st->pso_moe_gu_gemv == nil ||
	    st->pso_moe_gu == nil || st->pso_moe_down_gemv == nil ||
	    st->pso_moe_down == nil || st->dummy_u32_buf == nil || st->device == nil)
		return false;
	FitqGeom g;
	if (!fitq_mtl_geom(w, g))
		return false;

	if (w.expert_stride[0] != g.p0_bytes || w.expert_stride[1] != g.p1_bytes)
		return false;
	if (g.si_plane < kMaxWeightPlanes &&
	    w.expert_stride[g.si_plane] != 0u &&
	    w.expert_stride[g.si_plane] != g.si_bytes)
		return false;
	if (g.so_plane < kMaxWeightPlanes &&
	    w.expert_stride[g.so_plane] != g.so_bytes)
		return false;

	if (w.n_experts > 0u) {
		for (uint32_t p = 0u; p < w.n_planes; p++) {
			if (w.bufs[p] == nil)
				return false;
		}
		if (!fitq_mtl_expert_span_ok(w.n_experts, w.expert_stride[0], g.p0_bytes,
					     static_cast<uint64_t>([w.bufs[0] length])) ||
		    !fitq_mtl_expert_span_ok(w.n_experts, w.expert_stride[1], g.p1_bytes,
					     static_cast<uint64_t>([w.bufs[1] length])))
			return false;
		if (g.si_plane < kMaxWeightPlanes &&
		    !fitq_mtl_expert_span_ok(w.n_experts, w.expert_stride[g.si_plane], g.si_bytes,
					     static_cast<uint64_t>([w.bufs[g.si_plane] length])))
			return false;
		if (g.so_plane < kMaxWeightPlanes &&
		    !fitq_mtl_expert_span_ok(w.n_experts, w.expert_stride[g.so_plane], g.so_bytes,
					     static_cast<uint64_t>([w.bufs[g.so_plane] length])))
			return false;
	}
	return true;
}

/* -------------------------------------------------------------------------- */
/* Encoders                                                                   */
/* -------------------------------------------------------------------------- */

int fitq_mtl_encode_embed(const void *raw,
			  id<MTLComputeCommandEncoder> enc,
			  const MetalWeight &emb,
			  const int32_t *token_ids_inline,
			  id<MTLBuffer> token_ids_buf,
			  id<MTLBuffer> out_buf,
			  uint32_t n_tokens,
			  uint32_t d_model)
{
	const auto *st = static_cast<const FitqMetalState *>(raw);
	if (!st || enc == nil || out_buf == nil || n_tokens == 0u || d_model == 0u ||
	    d_model != emb.K || !fitq_mtl_supports_weight(raw, emb))
		return -EINVAL;
	if (!token_ids_inline && token_ids_buf == nil)
		return -EINVAL;
	if (token_ids_inline &&
	    static_cast<uint64_t>(n_tokens) * sizeof(int32_t) > 4096u)
		return -EINVAL;
	if (!token_ids_inline &&
	    static_cast<uint64_t>([token_ids_buf length]) <
		    static_cast<uint64_t>(n_tokens) * sizeof(int32_t))
		return -EINVAL;

	uint64_t out_need = 0u;
	if (__builtin_mul_overflow(static_cast<uint64_t>(n_tokens),
				   static_cast<uint64_t>(d_model) * sizeof(float), &out_need) ||
	    out_need > static_cast<uint64_t>([out_buf length]))
		return -EINVAL;

	FitqGeom g;
	if (!fitq_mtl_geom(emb, g))
		return -EINVAL;
	if (g.kind != FitqKind::Int8Row && g.kind != FitqKind::PackedRow)
		return -ENOTSUP;

	MetalFitqEmbedParams p{};
	p.n_tokens    = n_tokens;
	p.d_model     = d_model;
	p.vocab_size  = emb.R;
	p.w_row_bytes = emb.row_bytes[0];
	p.code        = static_cast<uint32_t>(g.code);
	p.row_words   = g.row_words;
	p.unit_f32    = g.unit_f32;
	p.w_words     = g.w_words;

	const bool is_packedrow = (g.kind == FitqKind::PackedRow);
	id<MTLComputePipelineState> pso = is_packedrow ? st->pso_embed_packedrow : st->pso_embed_int8row;
	[enc setComputePipelineState:pso];
	if (token_ids_inline) {
		[enc setBytes:token_ids_inline
		       length:static_cast<NSUInteger>(n_tokens) * sizeof(int32_t)
		      atIndex:0];
	} else {
		[enc setBuffer:token_ids_buf offset:0 atIndex:0];
	}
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
	if (!st || enc == nil || x == nil || y == nil || dummy_buf == nil ||
	    (x_byte_offset % sizeof(float)) != 0u || !fitq_mtl_supports_weight(raw, w))
		return -EINVAL;

	FitqGeom g;
	if (!fitq_mtl_geom(w, g))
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
		chunk_cap = static_cast<uint32_t>(std::min<uint64_t>(n_tokens, max_toks));
		if (cls != KernelClass::Scalar && chunk_cap > bm)
			chunk_cap = (chunk_cap / bm) * bm;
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
			size_t   rot_tg_bytes = 16u;
			fitq_rotate_in_launch_cfg(false, g.rot_in, g.K, rot_threads, rot_tg_bytes);
			const uint32_t rot_gx = (g.rot_in <= 128u) ? ((g.K + 127u) / 128u) : (g.K / g.rot_in);

			[enc setComputePipelineState:st->pso_rotate_in];
			[enc setBuffer:x offset:static_cast<NSUInteger>(x_off) atIndex:0];
			[enc setBuffer:w.bufs[g.si_plane] offset:0 atIndex:1];
			[enc setBuffer:scratch offset:0 atIndex:2];
			[enc setBytes:&rp length:sizeof(rp) atIndex:3];
			[enc setThreadgroupMemoryLength:rot_tg_bytes atIndex:0];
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
			const bool     use_16row = (g.kind == FitqKind::Packed) && (mp.x_aligned16 != 0u);
			const uint32_t tgs_x     = use_16row ? (g.R / 16u) : ((g.R + 3u) / 4u);
			const bool     use_1wave = use_16row && g.K <= 512u &&
						   static_cast<uint64_t>(tgs_x) * chunk >= 256u;
			const uint32_t threads   = use_1wave ? 32u : METAL_MATMUL_THREADS;
			[enc setComputePipelineState:st->pso_gemv];
			[enc setBuffer:x_mm_buf offset:static_cast<NSUInteger>(x_mm_off) atIndex:0];
			[enc setBuffer:w.bufs[0] offset:0 atIndex:1];
			[enc setBuffer:w.bufs[1] offset:0 atIndex:2];
			[enc setBuffer:so_buf offset:0 atIndex:3];
			[enc setBuffer:bias_buf offset:0 atIndex:4];
			[enc setBuffer:y offset:static_cast<NSUInteger>(y_off) atIndex:5];
			[enc setBytes:&mp length:sizeof(mp) atIndex:6];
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

uint32_t fitq_moe_rotate_grid_x(const FitqGeom &g, uint32_t K)
{
	if (g.is_mixed || g.rot_in <= 1u)
		return 1u;
	return (g.rot_in <= 128u) ? ((K + 127u) / 128u) : (K / g.rot_in);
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
	if (!fitq_mtl_supports_expert_weight(raw, gate_w) ||
	    (!fused_gate_up && !fitq_mtl_supports_expert_weight(raw, u_ref)))
		return -EINVAL;

	const uint64_t expected_gate_r = fused_gate_up ? static_cast<uint64_t>(d_ff_exp) * 2u
						       : static_cast<uint64_t>(d_ff_exp);
	if (gate_w.K != d_model || static_cast<uint64_t>(gate_w.R) != expected_gate_r ||
	    gate_w.n_experts < n_local)
		return -EINVAL;
	if (!fused_gate_up &&
	    (u_ref.K != d_model || u_ref.R != d_ff_exp || u_ref.n_experts < n_local))
		return -EINVAL;

	FitqGeom gg, ug;
	if (!fitq_mtl_geom(gate_w, gg) || !fitq_mtl_geom(u_ref, ug))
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

	bool share_rot = fused_gate_up;
	if (!share_rot && !gg.is_mixed && !ug.is_mixed && gg.rot_in == ug.rot_in) {
		if (gg.rot_in == 1u) {
			share_rot = true;
		} else if (gg.si_plane < kMaxWeightPlanes && ug.si_plane < kMaxWeightPlanes &&
			   gate_w.bufs[gg.si_plane] == u_ref.bufs[ug.si_plane] &&
			   gate_w.expert_stride[gg.si_plane] == u_ref.expert_stride[ug.si_plane]) {
			share_rot = true;
		}
	}

	const bool need_rot_in = (gg.is_mixed && gg.si_plane < kMaxWeightPlanes) ||
				 (ug.is_mixed && ug.si_plane < kMaxWeightPlanes) ||
				 gg.rot_in > 1u || ug.rot_in > 1u;

	const uint64_t halves = need_rot_in ? (share_rot ? 1u : 2u) : 0u;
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

	id<MTLBuffer> g_si_buf = (gg.si_plane < kMaxWeightPlanes) ? gate_w.bufs[gg.si_plane] : st->dummy_u32_buf;
	id<MTLBuffer> g_so_buf = (gg.so_plane < kMaxWeightPlanes) ? gate_w.bufs[gg.so_plane] : st->dummy_u32_buf;
	id<MTLBuffer> u_si_buf = (ug.si_plane < kMaxWeightPlanes) ? u_ref.bufs[ug.si_plane] : st->dummy_u32_buf;
	id<MTLBuffer> u_so_buf = (ug.so_plane < kMaxWeightPlanes) ? u_ref.bufs[ug.so_plane] : st->dummy_u32_buf;
	const uint64_t g_si_stride = (gg.si_plane < kMaxWeightPlanes) ? gate_w.expert_stride[gg.si_plane] : 0u;
	const uint64_t g_so_stride = (gg.so_plane < kMaxWeightPlanes) ? gate_w.expert_stride[gg.so_plane] : 0u;
	const uint64_t u_si_stride = (ug.si_plane < kMaxWeightPlanes) ? u_ref.expert_stride[ug.si_plane] : 0u;
	const uint64_t u_so_stride = (ug.so_plane < kMaxWeightPlanes) ? u_ref.expert_stride[ug.so_plane] : 0u;

	const uint32_t g_rot_gx = fitq_moe_rotate_grid_x(gg, d_model);
	const uint32_t u_rot_gx = fitq_moe_rotate_grid_x(ug, d_model);
	uint32_t g_rot_threads = 256u, u_rot_threads = 256u;
	size_t   g_rot_tg = 16u, u_rot_tg = 16u;
	fitq_rotate_in_launch_cfg(gg.is_mixed, gg.rot_in, d_model, g_rot_threads, g_rot_tg);
	fitq_rotate_in_launch_cfg(ug.is_mixed, ug.rot_in, d_model, u_rot_threads, u_rot_tg);

	for (uint32_t tok_start = 0u; tok_start < n_tokens; tok_start += chunk_cap) {
		const uint32_t chunk    = std::min<uint32_t>(chunk_cap, n_tokens - tok_start);
		const uint32_t chunk_tk = chunk * top_k;
		const uint32_t up_off   = (need_rot_in && !share_rot) ? (chunk_tk * d_model) : 0u;

		if (need_rot_in) {
			MetalFitqMoeRotateParams grp{};
			grp.w_exp_stride      = gate_w.expert_stride[0];
			grp.si_exp_stride     = g_si_stride;
			grp.n_tokens          = chunk;
			grp.top_k             = top_k;
			grp.K                 = d_model;
			grp.tok_offset        = tok_start;
			grp.exp_start         = exp_start;
			grp.exp_end           = exp_end;
			grp.base_flags        = gate_w.format_flags;
			grp.is_mixed          = gg.is_mixed ? 1u : 0u;
			grp.input_is_per_slot = 0u;
			grp.out_elem_offset   = 0u;

			[enc setComputePipelineState:st->pso_rotate_in_moe];
			[enc setBuffer:x offset:0 atIndex:0];
			[enc setBuffer:gate_w.bufs[0] offset:0 atIndex:1];
			[enc setBuffer:g_si_buf offset:0 atIndex:2];
			[enc setBuffer:expert_ids offset:0 atIndex:3];
			[enc setBuffer:scratch offset:0 atIndex:4];
			[enc setBytes:&grp length:sizeof(grp) atIndex:5];
			[enc setThreadgroupMemoryLength:g_rot_tg atIndex:0];
			[enc dispatchThreadgroups:MTLSizeMake(g_rot_gx, chunk_tk, 1u)
			    threadsPerThreadgroup:MTLSizeMake(g_rot_threads, 1u, 1u)];

			if (!share_rot) {
				MetalFitqMoeRotateParams urp{};
				urp.w_exp_stride      = u_ref.expert_stride[0];
				urp.si_exp_stride     = u_si_stride;
				urp.n_tokens          = chunk;
				urp.top_k             = top_k;
				urp.K                 = d_model;
				urp.tok_offset        = tok_start;
				urp.exp_start         = exp_start;
				urp.exp_end           = exp_end;
				urp.base_flags        = u_ref.format_flags;
				urp.is_mixed          = ug.is_mixed ? 1u : 0u;
				urp.input_is_per_slot = 0u;
				urp.out_elem_offset   = up_off;

				[enc setComputePipelineState:st->pso_rotate_in_moe];
				[enc setBuffer:x offset:0 atIndex:0];
				[enc setBuffer:u_ref.bufs[0] offset:0 atIndex:1];
				[enc setBuffer:u_si_buf offset:0 atIndex:2];
				[enc setBuffer:expert_ids offset:0 atIndex:3];
				[enc setBuffer:scratch offset:0 atIndex:4];
				[enc setBytes:&urp length:sizeof(urp) atIndex:5];
				[enc setThreadgroupMemoryLength:u_rot_tg atIndex:0];
				[enc dispatchThreadgroups:MTLSizeMake(u_rot_gx, chunk_tk, 1u)
				    threadsPerThreadgroup:MTLSizeMake(u_rot_threads, 1u, 1u)];
			}
		}

		MetalFitqMoeParams mp{};
		mp.g_w_stride       = gate_w.expert_stride[0];
		mp.g_s_stride       = gate_w.expert_stride[1];
		mp.g_so_stride      = g_so_stride;
		mp.u_w_stride       = u_ref.expert_stride[0];
		mp.u_s_stride       = u_ref.expert_stride[1];
		mp.u_so_stride      = u_so_stride;
		mp.n_tokens         = chunk;
		mp.top_k            = top_k;
		mp.K                = d_model;
		mp.R                = d_ff_exp;
		mp.tok_offset       = tok_start;
		mp.exp_start        = exp_start;
		mp.exp_end          = exp_end;
		mp.fused_gate_up    = fused_gate_up ? 1u : 0u;
		mp.g_flags          = gate_w.format_flags;
		mp.g_w_row_bytes    = gate_w.row_bytes[0];
		mp.g_w_words        = gg.w_words;
		mp.g_unit_f32       = gg.unit_f32;
		mp.u_flags          = u_ref.format_flags;
		mp.u_w_row_bytes    = u_ref.row_bytes[0];
		mp.u_w_words        = ug.w_words;
		mp.u_unit_f32       = ug.unit_f32;
		mp.up_x_elem_offset = up_off;
		mp.x_is_per_token   = need_rot_in ? 0u : 1u;

		[enc setComputePipelineState:st->pso_moe_gu_gemv];
		[enc setBuffer:(need_rot_in ? scratch : x) offset:0 atIndex:0];
		[enc setBuffer:gate_w.bufs[0] offset:0 atIndex:1];
		[enc setBuffer:gate_w.bufs[1] offset:0 atIndex:2];
		[enc setBuffer:u_ref.bufs[0] offset:0 atIndex:3];
		[enc setBuffer:u_ref.bufs[1] offset:0 atIndex:4];
		[enc setBuffer:expert_ids offset:0 atIndex:5];
		[enc setBuffer:scratch offset:static_cast<NSUInteger>(raw_off) atIndex:6];
		[enc setBytes:&mp length:sizeof(mp) atIndex:7];
		const uint32_t gu_tgs_x   = (2u * d_ff_exp) / 16u;
		const uint32_t gu_threads = (d_model <= 512u && static_cast<uint64_t>(gu_tgs_x) * chunk_tk >= 256u)
						    ? 32u
						    : 128u;
		[enc dispatchThreadgroups:MTLSizeMake(gu_tgs_x, chunk_tk, 1u)
		    threadsPerThreadgroup:MTLSizeMake(gu_threads, 1u, 1u)];

		[enc setComputePipelineState:st->pso_moe_gu];
		[enc setBuffer:scratch offset:static_cast<NSUInteger>(raw_off) atIndex:0];
		[enc setBuffer:gate_w.bufs[0] offset:0 atIndex:1];
		[enc setBuffer:gate_w.bufs[1] offset:0 atIndex:2];
		[enc setBuffer:g_so_buf offset:0 atIndex:3];
		[enc setBuffer:u_ref.bufs[0] offset:0 atIndex:4];
		[enc setBuffer:u_ref.bufs[1] offset:0 atIndex:5];
		[enc setBuffer:u_so_buf offset:0 atIndex:6];
		[enc setBuffer:expert_ids offset:0 atIndex:7];
		[enc setBuffer:moe_act offset:0 atIndex:8];
		[enc setBytes:&mp length:sizeof(mp) atIndex:9];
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
	if (!fitq_mtl_supports_expert_weight(raw, down_w) ||
	    down_w.K != d_ff_exp || down_w.R != d_model || down_w.n_experts < n_local)
		return -EINVAL;

	FitqGeom dg;
	if (!fitq_mtl_geom(down_w, dg))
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

	id<MTLBuffer> d_si_buf = (dg.si_plane < kMaxWeightPlanes) ? down_w.bufs[dg.si_plane] : st->dummy_u32_buf;
	id<MTLBuffer> d_so_buf = (dg.so_plane < kMaxWeightPlanes) ? down_w.bufs[dg.so_plane] : st->dummy_u32_buf;
	const uint64_t d_si_stride = (dg.si_plane < kMaxWeightPlanes) ? down_w.expert_stride[dg.si_plane] : 0u;
	const uint64_t d_so_stride = (dg.so_plane < kMaxWeightPlanes) ? down_w.expert_stride[dg.so_plane] : 0u;
	const uint32_t d_rot_gx    = fitq_moe_rotate_grid_x(dg, d_ff_exp);
	uint32_t d_rot_threads = 256u;
	size_t   d_rot_tg      = 16u;
	fitq_rotate_in_launch_cfg(dg.is_mixed, dg.rot_in, d_ff_exp, d_rot_threads, d_rot_tg);

	for (uint32_t tok_start = 0u; tok_start < n_tokens; tok_start += chunk_cap) {
		const uint32_t chunk    = std::min<uint32_t>(chunk_cap, n_tokens - tok_start);
		const uint32_t chunk_tk = chunk * top_k;

		if (need_rot_in) {
			MetalFitqMoeRotateParams rp{};
			rp.w_exp_stride      = down_w.expert_stride[0];
			rp.si_exp_stride     = d_si_stride;
			rp.n_tokens          = chunk;
			rp.top_k             = top_k;
			rp.K                 = d_ff_exp;
			rp.tok_offset        = tok_start;
			rp.exp_start         = exp_start;
			rp.exp_end           = exp_end;
			rp.base_flags        = down_w.format_flags;
			rp.is_mixed          = dg.is_mixed ? 1u : 0u;
			rp.input_is_per_slot = 1u;
			rp.out_elem_offset   = 0u;

			[enc setComputePipelineState:st->pso_rotate_in_moe];
			[enc setBuffer:moe_act offset:0 atIndex:0];
			[enc setBuffer:down_w.bufs[0] offset:0 atIndex:1];
			[enc setBuffer:d_si_buf offset:0 atIndex:2];
			[enc setBuffer:expert_ids offset:0 atIndex:3];
			[enc setBuffer:scratch offset:0 atIndex:4];
			[enc setBytes:&rp length:sizeof(rp) atIndex:5];
			[enc setThreadgroupMemoryLength:d_rot_tg atIndex:0];
			[enc dispatchThreadgroups:MTLSizeMake(d_rot_gx, chunk_tk, 1u)
			    threadsPerThreadgroup:MTLSizeMake(d_rot_threads, 1u, 1u)];
		}

		MetalFitqMoeParams mp{};
		mp.g_w_stride     = down_w.expert_stride[0];
		mp.g_s_stride     = down_w.expert_stride[1];
		mp.g_so_stride    = d_so_stride;
		mp.n_tokens       = chunk;
		mp.top_k          = top_k;
		mp.K              = d_ff_exp;
		mp.R              = d_model;
		mp.tok_offset     = tok_start;
		mp.exp_start      = exp_start;
		mp.exp_end        = exp_end;
		mp.fused_gate_up  = 0u;
		mp.g_flags        = down_w.format_flags;
		mp.g_w_row_bytes  = down_w.row_bytes[0];
		mp.g_w_words      = dg.w_words;
		mp.g_unit_f32     = dg.unit_f32;
		mp.x_is_per_token = need_rot_in ? 0u : 1u;

		[enc setComputePipelineState:st->pso_moe_down_gemv];
		[enc setBuffer:(need_rot_in ? scratch : moe_act) offset:0 atIndex:0];
		[enc setBuffer:down_w.bufs[0] offset:0 atIndex:1];
		[enc setBuffer:down_w.bufs[1] offset:0 atIndex:2];
		[enc setBuffer:expert_ids offset:0 atIndex:3];
		[enc setBuffer:scratch offset:static_cast<NSUInteger>(raw_off) atIndex:4];
		[enc setBytes:&mp length:sizeof(mp) atIndex:5];
		const uint32_t dn_tgs_x   = d_model / 16u;
		const uint32_t dn_threads = (d_ff_exp <= 512u && static_cast<uint64_t>(dn_tgs_x) * chunk_tk >= 256u)
						    ? 32u
						    : 128u;
		[enc dispatchThreadgroups:MTLSizeMake(dn_tgs_x, chunk_tk, 1u)
		    threadsPerThreadgroup:MTLSizeMake(dn_threads, 1u, 1u)];

		[enc setComputePipelineState:st->pso_moe_down];
		[enc setBuffer:scratch offset:static_cast<NSUInteger>(raw_off) atIndex:0];
		[enc setBuffer:down_w.bufs[0] offset:0 atIndex:1];
		[enc setBuffer:down_w.bufs[1] offset:0 atIndex:2];
		[enc setBuffer:d_so_buf offset:0 atIndex:3];
		[enc setBuffer:expert_ids offset:0 atIndex:4];
		[enc setBuffer:expert_weights offset:0 atIndex:5];
		[enc setBuffer:out_buf offset:0 atIndex:6];
		[enc setBytes:&mp length:sizeof(mp) atIndex:7];
		[enc dispatchThreadgroups:MTLSizeMake((d_model + 127u) / 128u, chunk, 1u)
		    threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
	}
	[scratch release];
	return 0;
}

/*
 * Scratch plan of one grouped gate/up encode: the rotated activation copies (two when the gate and up
 * rotations differ), then, unless SwiGLU fuses into the GEMM epilogue, the raw up projection. The encoder
 * and fitq_mtl_max_grouped_moe_rows read the same plan, so the row bound handed to the scheduler is exactly
 * what the encode accepts.
 */
struct FitqGroupedGatePlan {
	bool     need_rot_in = false;
	bool     share_rot   = false;
	bool     fuse_swiglu = false;
	uint64_t rot_halves  = 0u;
};

FitqGroupedGatePlan fitq_plan_grouped_gate_up(const FitqGeom          &gg,
					      const FitqGeom          &ug,
					      bool                     fused_gate_up,
					      const MetalExpertWeight &gate_w,
					      const MetalExpertWeight &u_ref)
{
	FitqGroupedGatePlan p;
	p.need_rot_in = (gg.is_mixed && gg.si_plane < kMaxWeightPlanes) ||
			(ug.is_mixed && ug.si_plane < kMaxWeightPlanes) ||
			gg.rot_in > 1u || ug.rot_in > 1u;
	p.share_rot = fused_gate_up || !p.need_rot_in;
	if (!p.share_rot && !gg.is_mixed && !ug.is_mixed && gg.rot_in == ug.rot_in) {
		if (gg.rot_in == 1u) {
			p.share_rot = true;
		} else if (gg.si_plane < kMaxWeightPlanes && ug.si_plane < kMaxWeightPlanes &&
			   gate_w.bufs[gg.si_plane] == u_ref.bufs[ug.si_plane] &&
			   gate_w.expert_stride[gg.si_plane] == u_ref.expert_stride[ug.si_plane]) {
			p.share_rot = true;
		}
	}
	p.fuse_swiglu = p.share_rot && !gg.is_mixed && !ug.is_mixed &&
			gg.rot_out <= 1u && ug.rot_out <= 1u;
	p.rot_halves  = p.need_rot_in ? (p.share_rot ? 1u : 2u) : 0u;
	return p;
}

bool fitq_grouped_down_needs_rot_in(const FitqGeom &dg)
{
	return (dg.is_mixed && dg.si_plane < kMaxWeightPlanes) || dg.rot_in > 1u;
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
 */
uint32_t fitq_mtl_max_grouped_moe_rows(const void              *raw,
				       const MetalExpertWeight &gate_w,
				       const MetalExpertWeight &up_w,
				       bool                     fused_gate_up,
				       const MetalExpertWeight &down_w,
				       uint32_t                 d_model,
				       uint32_t                 d_ff_exp)
{
	const MetalExpertWeight &u_ref = fused_gate_up ? gate_w : up_w;
	FitqGeom                 gg, ug, dg;
	if (d_model == 0u || d_ff_exp == 0u ||
	    !fitq_mtl_supports_expert_weight(raw, gate_w) ||
	    (!fused_gate_up && !fitq_mtl_supports_expert_weight(raw, u_ref)) ||
	    !fitq_mtl_supports_expert_weight(raw, down_w) ||
	    !fitq_mtl_geom(gate_w, gg) || !fitq_mtl_geom(u_ref, ug) || !fitq_mtl_geom(down_w, dg))
		return 0u; /* the encoders report unsupported weights themselves */

	const FitqGroupedGatePlan plan    = fitq_plan_grouped_gate_up(gg, ug, fused_gate_up, gate_w, u_ref);
	const uint64_t            rot_row = plan.rot_halves * d_model * sizeof(float);
	const uint64_t            raw_row = plan.fuse_swiglu ? 0u : static_cast<uint64_t>(d_ff_exp) * sizeof(float);
	uint64_t                  rows    = fitq_scratch_rows(kFitqMaxScratch, rot_row, raw_row);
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
					MatmulPath path)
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
	const bool use_mpp = (path == MatmulPath::Mpp);
	if (use_mpp && (!st->have_mpp || st->pso_moe_grouped_gu_mpp == nil))
		return -ENOTSUP;
	/* Fused gate_up where R is not a multiple of 128 can have rot_out crossing the gate/up seam;
	 * fall back cleanly to the seam-aware per-token path. */
	if (fused_gate_up && (d_ff_exp % 128u != 0u))
		return -ENOTSUP;

	const MetalExpertWeight &u_ref = fused_gate_up ? gate_w : up_w;
	if (!fitq_mtl_supports_expert_weight(raw, gate_w) ||
	    (!fused_gate_up && !fitq_mtl_supports_expert_weight(raw, u_ref)))
		return -EINVAL;

	const uint64_t expected_gate_r = fused_gate_up ? static_cast<uint64_t>(d_ff_exp) * 2u
						       : static_cast<uint64_t>(d_ff_exp);
	if (gate_w.K != d_model || static_cast<uint64_t>(gate_w.R) != expected_gate_r ||
	    gate_w.n_experts == 0u)
		return -EINVAL;
	if (!fused_gate_up && (u_ref.K != d_model || u_ref.R != d_ff_exp || u_ref.n_experts == 0u))
		return -EINVAL;

	FitqGeom gg, ug;
	if (!fitq_mtl_geom(gate_w, gg) || !fitq_mtl_geom(u_ref, ug))
		return -EINVAL;

	const uint64_t x_row_bytes   = static_cast<uint64_t>(d_model) * sizeof(float);
	const uint64_t act_row_bytes = static_cast<uint64_t>(d_ff_exp) * sizeof(float);
	const uint64_t max_rows_x    = static_cast<uint64_t>([sorted_x length]) / x_row_bytes;
	const uint64_t max_rows_act  = static_cast<uint64_t>([sorted_act length]) / act_row_bytes;
	const uint64_t max_rows      = std::min(max_rows_x, max_rows_act);
	if (max_rows == 0u ||
	    static_cast<uint64_t>([indirect_args length]) < sizeof(MetalMoeIndirectArgs))
		return -EINVAL;

	const FitqGroupedGatePlan plan        = fitq_plan_grouped_gate_up(gg, ug, fused_gate_up, gate_w, u_ref);
	const bool                need_rot_in = plan.need_rot_in;
	const bool                share_rot   = plan.share_rot;
	const bool                fuse_swiglu = plan.fuse_swiglu;
	const uint64_t            rot_halves  = plan.rot_halves;
	uint64_t rot_bytes = 0u, raw_up_bytes = 0u, total_scratch = 0u;
	if (__builtin_mul_overflow(rot_halves * max_rows, x_row_bytes, &rot_bytes) ||
	    (!fuse_swiglu && __builtin_mul_overflow(max_rows, act_row_bytes, &raw_up_bytes)) ||
	    rot_bytes > std::numeric_limits<uint64_t>::max() - 255u)
		return -ENOTSUP;
	const uint64_t raw_up_off = (rot_bytes + 255u) & ~uint64_t(255u);
	if (__builtin_add_overflow(raw_up_off, raw_up_bytes, &total_scratch) ||
	    total_scratch > kFitqMaxScratch)
		return -ENOTSUP;

	const uint64_t up_elem_off_u64 = (need_rot_in && !share_rot) ? (max_rows * static_cast<uint64_t>(d_model)) : 0u;
	if (up_elem_off_u64 > std::numeric_limits<uint32_t>::max())
		return -ENOTSUP;

	id<MTLBuffer> scratch = nil;
	if (total_scratch > 0u) {
		scratch = fitq_ensure_scratch(st, static_cast<size_t>(total_scratch));
		if (scratch == nil)
			return -ENOTSUP;
	}
	id<MTLBuffer> g_si_buf = (gg.si_plane < kMaxWeightPlanes) ? gate_w.bufs[gg.si_plane] : st->dummy_u32_buf;
	id<MTLBuffer> g_so_buf = (gg.so_plane < kMaxWeightPlanes) ? gate_w.bufs[gg.so_plane] : st->dummy_u32_buf;
	id<MTLBuffer> u_si_buf = (ug.si_plane < kMaxWeightPlanes) ? u_ref.bufs[ug.si_plane] : st->dummy_u32_buf;
	id<MTLBuffer> u_so_buf = (ug.so_plane < kMaxWeightPlanes) ? u_ref.bufs[ug.so_plane] : st->dummy_u32_buf;
	const uint64_t g_si_stride = (gg.si_plane < kMaxWeightPlanes) ? gate_w.expert_stride[gg.si_plane] : 0u;
	const uint64_t g_so_stride = (gg.so_plane < kMaxWeightPlanes) ? gate_w.expert_stride[gg.so_plane] : 0u;
	const uint64_t u_si_stride = (ug.si_plane < kMaxWeightPlanes) ? u_ref.expert_stride[ug.si_plane] : 0u;
	const uint64_t u_so_stride = (ug.so_plane < kMaxWeightPlanes) ? u_ref.expert_stride[ug.so_plane] : 0u;
	const NSUInteger gu_ind_off = static_cast<NSUInteger>(offsetof(MetalMoeIndirectArgs, gate_up));

	if (need_rot_in) {
		uint32_t g_rot_threads = 256u;
		size_t   g_rot_tg      = 16u;
		fitq_rotate_in_launch_cfg(gg.is_mixed, gg.rot_in, d_model, g_rot_threads, g_rot_tg);

		MetalFitqMoeRotateParams grp{};
		grp.w_exp_stride    = gate_w.expert_stride[0];
		grp.si_exp_stride   = g_si_stride;
		grp.K               = d_model;
		grp.base_flags      = gate_w.format_flags;
		grp.is_mixed        = gg.is_mixed ? 1u : 0u;
		grp.out_elem_offset = 0u;

		[enc setComputePipelineState:st->pso_rotate_in_grouped];
		[enc setBuffer:sorted_x offset:0 atIndex:0];
		[enc setBuffer:gate_w.bufs[0] offset:0 atIndex:1];
		[enc setBuffer:g_si_buf offset:0 atIndex:2];
		[enc setBuffer:tile_map offset:0 atIndex:3];
		[enc setBuffer:scratch offset:0 atIndex:4];
		[enc setBytes:&grp length:sizeof(grp) atIndex:5];
		[enc setThreadgroupMemoryLength:g_rot_tg atIndex:0];
		[enc dispatchThreadgroupsWithIndirectBuffer:indirect_args
				       indirectBufferOffset:gu_ind_off
				      threadsPerThreadgroup:MTLSizeMake(g_rot_threads, 1u, 1u)];

		if (!share_rot) {
			uint32_t u_rot_threads = 256u;
			size_t   u_rot_tg      = 16u;
			fitq_rotate_in_launch_cfg(ug.is_mixed, ug.rot_in, d_model, u_rot_threads, u_rot_tg);

			MetalFitqMoeRotateParams urp{};
			urp.w_exp_stride    = u_ref.expert_stride[0];
			urp.si_exp_stride   = u_si_stride;
			urp.K               = d_model;
			urp.base_flags      = u_ref.format_flags;
			urp.is_mixed        = ug.is_mixed ? 1u : 0u;
			urp.out_elem_offset = static_cast<uint32_t>(up_elem_off_u64);

			[enc setComputePipelineState:st->pso_rotate_in_grouped];
			[enc setBuffer:sorted_x offset:0 atIndex:0];
			[enc setBuffer:u_ref.bufs[0] offset:0 atIndex:1];
			[enc setBuffer:u_si_buf offset:0 atIndex:2];
			[enc setBuffer:tile_map offset:0 atIndex:3];
			[enc setBuffer:scratch offset:0 atIndex:4];
			[enc setBytes:&urp length:sizeof(urp) atIndex:5];
			[enc setThreadgroupMemoryLength:u_rot_tg atIndex:0];
			[enc dispatchThreadgroupsWithIndirectBuffer:indirect_args
					       indirectBufferOffset:gu_ind_off
					      threadsPerThreadgroup:MTLSizeMake(u_rot_threads, 1u, 1u)];
		}
	}

	MetalFitqMoeParams mp{};
	mp.g_w_stride       = gate_w.expert_stride[0];
	mp.g_s_stride       = gate_w.expert_stride[1];
	mp.g_so_stride      = g_so_stride;
	mp.u_w_stride       = u_ref.expert_stride[0];
	mp.u_s_stride       = u_ref.expert_stride[1];
	mp.u_so_stride      = u_so_stride;
	mp.K                = d_model;
	mp.R                = d_ff_exp;
	mp.fused_gate_up    = fused_gate_up ? 1u : 0u;
	mp.g_flags          = gate_w.format_flags;
	mp.g_w_row_bytes    = gate_w.row_bytes[0];
	mp.g_w_words        = gg.w_words;
	mp.g_unit_f32       = gg.unit_f32;
	mp.u_flags          = u_ref.format_flags;
	mp.u_w_row_bytes    = u_ref.row_bytes[0];
	mp.u_w_words        = ug.w_words;
	mp.u_unit_f32       = ug.unit_f32;
	mp.up_x_elem_offset = static_cast<uint32_t>(up_elem_off_u64);

	id<MTLComputePipelineState> pso_mm = use_mpp ? st->pso_moe_grouped_gu_mpp
						     : st->pso_moe_grouped_gu_mma;
	[enc setComputePipelineState:pso_mm];
	[enc setBuffer:(need_rot_in ? scratch : sorted_x) offset:0 atIndex:0];
	[enc setBuffer:gate_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:gate_w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:u_ref.bufs[0] offset:0 atIndex:3];
	[enc setBuffer:u_ref.bufs[1] offset:0 atIndex:4];
	[enc setBuffer:tile_map offset:0 atIndex:5];
	[enc setBuffer:sorted_act offset:0 atIndex:6];
	[enc setBuffer:(scratch != nil ? scratch : st->dummy_u32_buf)
		offset:(fuse_swiglu ? 0u : static_cast<NSUInteger>(raw_up_off))
	       atIndex:7];
	[enc setBytes:&mp length:sizeof(mp) atIndex:8];
	[enc dispatchThreadgroupsWithIndirectBuffer:indirect_args
			       indirectBufferOffset:gu_ind_off
			      threadsPerThreadgroup:MTLSizeMake(METAL_MATMUL_THREADS, 1u, 1u)];

	if (!fuse_swiglu) {
		[enc setComputePipelineState:st->pso_moe_grouped_gu_epilogue];
		[enc setBuffer:sorted_act offset:0 atIndex:0];
		[enc setBuffer:scratch offset:static_cast<NSUInteger>(raw_up_off) atIndex:1];
		[enc setBuffer:gate_w.bufs[0] offset:0 atIndex:2];
		[enc setBuffer:g_so_buf offset:0 atIndex:3];
		[enc setBuffer:u_ref.bufs[0] offset:0 atIndex:4];
		[enc setBuffer:u_so_buf offset:0 atIndex:5];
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
				     MatmulPath path)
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
	const bool use_mpp = (path == MatmulPath::Mpp);
	if (use_mpp && (!st->have_mpp || st->pso_moe_grouped_down_mpp == nil))
		return -ENOTSUP;
	if (!fitq_mtl_supports_expert_weight(raw, down_w) ||
	    down_w.K != d_ff_exp || down_w.R != d_model || down_w.n_experts == 0u)
		return -EINVAL;

	FitqGeom dg;
	if (!fitq_mtl_geom(down_w, dg))
		return -EINVAL;

	const uint64_t act_row_bytes = static_cast<uint64_t>(d_ff_exp) * sizeof(float);
	const uint64_t out_row_bytes = static_cast<uint64_t>(d_model) * sizeof(float);
	const uint64_t max_rows      = std::min(static_cast<uint64_t>([sorted_act length]) / act_row_bytes,
						static_cast<uint64_t>([sorted_out length]) / out_row_bytes);
	if (max_rows == 0u ||
	    static_cast<uint64_t>([indirect_args length]) < sizeof(MetalMoeIndirectArgs))
		return -EINVAL;

	const bool need_rot_in  = fitq_grouped_down_needs_rot_in(dg);
	const bool need_rot_out = dg.is_mixed || dg.rot_out > 1u;
	const NSUInteger dn_ind_off = static_cast<NSUInteger>(offsetof(MetalMoeIndirectArgs, down));

	id<MTLBuffer> scratch = nil;
	if (need_rot_in) {
		uint64_t rot_bytes = 0u;
		if (__builtin_mul_overflow(max_rows, act_row_bytes, &rot_bytes) ||
		    rot_bytes > kFitqMaxScratch)
			return -ENOTSUP;
		scratch = fitq_ensure_scratch(st, static_cast<size_t>(rot_bytes));
		if (scratch == nil)
			return -ENOTSUP;

		id<MTLBuffer> d_si_buf = (dg.si_plane < kMaxWeightPlanes) ? down_w.bufs[dg.si_plane] : st->dummy_u32_buf;
		MetalFitqMoeRotateParams rp{};
		rp.w_exp_stride    = down_w.expert_stride[0];
		rp.si_exp_stride   = (dg.si_plane < kMaxWeightPlanes) ? down_w.expert_stride[dg.si_plane] : 0u;
		rp.K               = d_ff_exp;
		rp.base_flags      = down_w.format_flags;
		rp.is_mixed        = dg.is_mixed ? 1u : 0u;
		rp.out_elem_offset = 0u;

		uint32_t d_rot_threads = 256u;
		size_t   d_rot_tg      = 16u;
		fitq_rotate_in_launch_cfg(dg.is_mixed, dg.rot_in, d_ff_exp, d_rot_threads, d_rot_tg);

		[enc setComputePipelineState:st->pso_rotate_in_grouped];
		[enc setBuffer:sorted_act offset:0 atIndex:0];
		[enc setBuffer:down_w.bufs[0] offset:0 atIndex:1];
		[enc setBuffer:d_si_buf offset:0 atIndex:2];
		[enc setBuffer:tile_map offset:0 atIndex:3];
		[enc setBuffer:scratch offset:0 atIndex:4];
		[enc setBytes:&rp length:sizeof(rp) atIndex:5];
		[enc setThreadgroupMemoryLength:d_rot_tg atIndex:0];
		[enc dispatchThreadgroupsWithIndirectBuffer:indirect_args
				       indirectBufferOffset:dn_ind_off
				      threadsPerThreadgroup:MTLSizeMake(d_rot_threads, 1u, 1u)];
	}

	MetalFitqMoeParams mp{};
	mp.g_w_stride    = down_w.expert_stride[0];
	mp.g_s_stride    = down_w.expert_stride[1];
	mp.g_so_stride   = (dg.so_plane < kMaxWeightPlanes) ? down_w.expert_stride[dg.so_plane] : 0u;
	mp.K             = d_ff_exp;
	mp.R             = d_model;
	mp.g_flags       = down_w.format_flags;
	mp.g_w_row_bytes = down_w.row_bytes[0];
	mp.g_w_words     = dg.w_words;
	mp.g_unit_f32    = dg.unit_f32;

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
		id<MTLBuffer> d_so_buf = (dg.so_plane < kMaxWeightPlanes) ? down_w.bufs[dg.so_plane] : st->dummy_u32_buf;
		[enc setComputePipelineState:st->pso_rotate_out_grouped];
		[enc setBuffer:sorted_out offset:0 atIndex:0];
		[enc setBuffer:down_w.bufs[0] offset:0 atIndex:1];
		[enc setBuffer:d_so_buf offset:0 atIndex:2];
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
	&fitq_mtl_max_grouped_moe_rows,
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
	delete static_cast<FitqMetalState *>(state);
}

} /* namespace cinder */
