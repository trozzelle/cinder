/*
 * Cinder: tests/test_engine_metal_quant.mm
 *
 * Offline unit tests for MetalQuantRegistry: register_ops(), validate_bundle(),
 * PlaneLayout::RowMajor enforcement on GgmlBlock & MlxAffine, native Exl3 bundle
 * validation and its -ENOTSUP embedding guard, custom Tiled2D + InputVec + OutputVec
 * registration, and MetalWeight balanced retain/release.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_quant_ops.h"
#include "model_config.h"
#include "quant_exl3.h"
#include "quant_fp4.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>

namespace {

int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));     \
			g_fails++;                                                                 \
		}                                                                                  \
	} while (0)

struct CustomMetalState {
	int init_calls    = 0;
	int release_calls = 0;
};

int custom_init(void *raw, id<MTLDevice>, id<MTLLibrary>, id<MTLLibrary>)
{
	auto *st = static_cast<CustomMetalState *>(raw);
	st->init_calls++;
	return 0;
}

void custom_release(void *raw)
{
	auto *st = static_cast<CustomMetalState *>(raw);
	st->release_calls++;
}

int custom_validate(const cinder::WeightBundle &wb, uint32_t K, uint32_t R, bool)
{
	if (wb.n_planes != 3u || K == 0u || R == 0u)
		return -EINVAL;
	if (wb.planes[0].layout != cinder::PlaneLayout::Tiled2D || wb.planes[0].tile_r != 16u ||
	    wb.planes[1].layout != cinder::PlaneLayout::InputVec ||
	    wb.planes[2].layout != cinder::PlaneLayout::OutputVec)
		return -EINVAL;
	return 0;
}

bool custom_supports_weight(const void *, const cinder::MetalWeight &w)
{
	return w.n_planes == 3u &&
	       w.plane_layouts[0] == cinder::PlaneLayout::Tiled2D &&
	       w.plane_layouts[1] == cinder::PlaneLayout::InputVec &&
	       w.plane_layouts[2] == cinder::PlaneLayout::OutputVec &&
	       w.format_flags == 0x7u && w.format_meta[0] == 0xBEEFull;
}

bool custom_supports_expert(const void *, const cinder::MetalExpertWeight &w)
{
	return w.n_planes == 3u &&
	       w.plane_layouts[0] == cinder::PlaneLayout::Tiled2D &&
	       w.plane_layouts[1] == cinder::PlaneLayout::InputVec &&
	       w.plane_layouts[2] == cinder::PlaneLayout::OutputVec;
}

int custom_embed(const void *, id<MTLComputeCommandEncoder>, const cinder::MetalWeight &,
		 const int32_t *, id<MTLBuffer>, id<MTLBuffer>, uint32_t, uint32_t)
{
	return 0;
}

int custom_matmul(const void *, id<MTLComputeCommandEncoder>, id<MTLBuffer>, size_t, uint32_t,
		  const cinder::MetalWeight &, id<MTLBuffer>, id<MTLBuffer>, id<MTLBuffer>,
		  cinder::MatmulPath)
{
	return 0;
}

int custom_moe_gu(const void *, id<MTLComputeCommandEncoder>, id<MTLBuffer>,
		  const cinder::MetalExpertWeight &, const cinder::MetalExpertWeight &, bool,
		  id<MTLBuffer>, id<MTLBuffer>, uint32_t, uint32_t, uint32_t, uint32_t,
		  uint32_t, uint32_t)
{
	return 0;
}

int custom_moe_dn(const void *, id<MTLComputeCommandEncoder>, id<MTLBuffer>,
		  const cinder::MetalExpertWeight &, id<MTLBuffer>, id<MTLBuffer>, id<MTLBuffer>,
		  uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t)
{
	return 0;
}

} /* namespace */

int main()
{
	using namespace cinder;

	@autoreleasepool {
		/* 1. Built-in GgmlBlock and MlxAffine validate_bundle() & RowMajor enforcement */
		MetalQuantRegistry reg;

		WeightBundle wb_gg{};
		wb_gg.format              = WeightFormat::GgmlBlock;
		wb_gg.ggml_type           = GgmlType::Q4_0;
		wb_gg.n_planes            = 1u;
		wb_gg.planes[0].row_bytes = 72u; /* K=128 Q4_0 */
		CHECK(reg.validate_bundle(wb_gg, 128u, 16u, false) == 0, "valid GGML bundle");
		CHECK(reg.validate_bundle(wb_gg, 128u, 16u, true) == 0, "valid GGML expert bundle");

		wb_gg.planes[0].layout = PlaneLayout::Tiled2D;
		CHECK(reg.validate_bundle(wb_gg, 128u, 16u, false) == -EINVAL,
		      "GGML rejects Tiled2D layout");
		wb_gg.planes[0].layout = PlaneLayout::RowMajor;
		wb_gg.ggml_type        = GgmlType::Unknown;
		CHECK(reg.validate_bundle(wb_gg, 128u, 16u, false) == -ENOTSUP,
		      "GGML rejects Unknown GgmlType");

		WeightBundle wb_mlx{};
		wb_mlx.format              = WeightFormat::MlxAffine;
		wb_mlx.n_planes            = 3u;
		wb_mlx.bits                = 4u;
		wb_mlx.group_size          = 64u;
		wb_mlx.planes[0].dtype     = PlaneDtype::U32;  wb_mlx.planes[0].row_bytes = 64u;
		wb_mlx.planes[1].dtype     = PlaneDtype::F16;  wb_mlx.planes[1].row_bytes = 4u;
		wb_mlx.planes[2].dtype     = PlaneDtype::BF16; wb_mlx.planes[2].row_bytes = 4u;
		CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, false) == 0, "valid MLX bundle");
		CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, true) == 0, "valid MLX expert bundle");

		wb_mlx.planes[1].layout = PlaneLayout::InputVec;
		CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, false) == -EINVAL,
		      "MLX rejects InputVec layout");
		wb_mlx.planes[1].layout    = PlaneLayout::RowMajor;
		wb_mlx.planes[1].row_bytes = 3u; /* unaligned for F16 */
		CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, false) == -EINVAL,
		      "MLX rejects unaligned F16 scale row_bytes");
		wb_mlx.planes[1].row_bytes = 4u;
		wb_mlx.bits                = 2u;
		CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, false) == -ENOTSUP,
		      "MLX rejects unsupported bit width");

		/* Built-in Fp8Block2D validate_bundle() & tile_row_phase guards */
		WeightBundle wb_fp8{};
		wb_fp8.format                  = WeightFormat::Fp8Block2D;
		wb_fp8.ggml_type               = GgmlType::Unknown;
		wb_fp8.n_planes                = 2u;
		wb_fp8.bits                    = 8u;
		wb_fp8.planes[0].dtype         = PlaneDtype::F8E4M3;
		wb_fp8.planes[0].layout        = PlaneLayout::RowMajor;
		wb_fp8.planes[0].row_bytes     = 195u;
		wb_fp8.planes[1].dtype         = PlaneDtype::BF16;
		wb_fp8.planes[1].layout        = PlaneLayout::Tiled2D;
		wb_fp8.planes[1].tile_r        = 64u;
		wb_fp8.planes[1].tile_k        = 64u;
		wb_fp8.planes[1].row_bytes     = 4u * 2u; /* ceil(195/64) = 4, BF16 = 2B */
		CHECK(reg.validate_bundle(wb_fp8, 195u, 131u, false) == 0, "valid FP8 Tiled2D bundle");
		CHECK(reg.validate_bundle(wb_fp8, 195u, 131u, true) == 0, "valid FP8 Tiled2D expert bundle");
		wb_fp8.planes[1].tile_row_phase = 6u;
		CHECK(reg.validate_bundle(wb_fp8, 195u, 131u, false) == 0,
		      "FP8 matrix accepts valid tile_row_phase < tile_r");
		CHECK(reg.validate_bundle(wb_fp8, 195u, 131u, true) == -EINVAL,
		      "FP8 expert rejects non-zero tile_row_phase");
		wb_fp8.planes[1].tile_row_phase = 64u;
		CHECK(reg.validate_bundle(wb_fp8, 195u, 131u, false) == -EINVAL,
		      "FP8 rejects tile_row_phase >= tile_r");
		wb_fp8.planes[1].tile_row_phase = 0u;
		wb_gg.ggml_type                 = GgmlType::Q4_0;
		wb_gg.planes[0].tile_row_phase  = 1u;
		CHECK(reg.validate_bundle(wb_gg, 128u, 16u, false) == -EINVAL,
		      "GGML rejects non-zero tile_row_phase");
		wb_mlx.bits                     = 4u;
		wb_mlx.planes[1].tile_row_phase = 1u;
		CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, false) == -EINVAL,
		      "MLX rejects non-zero tile_row_phase");

		/* Built-in Exl3 (native trellis + Hadamard, 3 planes): validate_bundle() and embedding guard */
		CHECK(reg.find_ops(WeightFormat::Exl3) != nullptr, "Exl3 registered as a built-in Metal handler");
		WeightBundle wb_exl3{};
		wb_exl3.format               = WeightFormat::Exl3;
		wb_exl3.ggml_type            = GgmlType::Unknown;
		wb_exl3.n_planes             = 3u;
		wb_exl3.bits                 = 4u;
		wb_exl3.group_size           = kExl3HadamardDim;
		wb_exl3.format_flags         = static_cast<uint32_t>(Exl3Codebook::Mcg);
		wb_exl3.format_meta[0]       = 8u;   /* halves (4.0 bpw) */
		wb_exl3.format_meta[1]       = 256u; /* N_pad */
		wb_exl3.planes[0].dtype      = PlaneDtype::I16;
		wb_exl3.planes[0].layout     = PlaneLayout::OpaqueBlob;
		wb_exl3.planes[0].tile_r     = 16u;
		wb_exl3.planes[0].tile_k     = 16u;
		wb_exl3.planes[0].nbytes     = static_cast<size_t>(exl3_trellis_nbytes(256u, 256u, 8u));
		wb_exl3.planes[0].expert_stride = wb_exl3.planes[0].nbytes;
		wb_exl3.planes[1].dtype      = PlaneDtype::F16;
		wb_exl3.planes[1].layout     = PlaneLayout::InputVec;
		wb_exl3.planes[1].nbytes     = 256u * 2u;
		wb_exl3.planes[1].expert_stride = 0u; /* shared suh */
		wb_exl3.planes[2].dtype      = PlaneDtype::F16;
		wb_exl3.planes[2].layout     = PlaneLayout::OutputVec;
		wb_exl3.planes[2].row_bytes  = 2u;
		wb_exl3.planes[2].nbytes     = 256u * 2u;
		wb_exl3.planes[2].expert_stride = 256u * 2u;
		CHECK(reg.validate_bundle(wb_exl3, 256u, 256u, false) == 0, "valid EXL3 bundle");
		CHECK(reg.validate_bundle(wb_exl3, 256u, 256u, true) == 0, "valid EXL3 expert bundle (shared suh)");

		WeightBundle wb_exl3_pad = wb_exl3; /* R = 200 < N_pad = 256: svh becomes Tiled2D(128, 1) */
		wb_exl3_pad.planes[2].layout    = PlaneLayout::Tiled2D;
		wb_exl3_pad.planes[2].tile_r    = 128u;
		wb_exl3_pad.planes[2].tile_k    = 1u;
		wb_exl3_pad.planes[2].row_bytes = 128u * 2u;
		CHECK(reg.validate_bundle(wb_exl3_pad, 256u, 200u, false) == 0, "valid padded EXL3 bundle");
		CHECK(reg.validate_bundle(wb_exl3_pad, 256u, 256u, false) == -EINVAL,
		      "Tiled2D svh requires N_pad > R");
		CHECK(reg.validate_bundle(wb_exl3_pad, 256u, 100u, false) == -EINVAL,
		      "EXL3 rejects N_pad - R >= 128");

		WeightBundle bad_exl3 = wb_exl3;
		bad_exl3.n_planes = 2u;
		CHECK(reg.validate_bundle(bad_exl3, 256u, 256u, false) == -EINVAL, "EXL3 rejects n_planes != 3");
		bad_exl3 = wb_exl3;
		bad_exl3.ggml_type = GgmlType::F32;
		CHECK(reg.validate_bundle(bad_exl3, 256u, 256u, false) == -EINVAL, "EXL3 rejects non-Unknown GgmlType");
		bad_exl3 = wb_exl3;
		bad_exl3.format_meta[0]  = 5u; /* half-bit width is mul1-only */
		bad_exl3.bits            = 2u;
		bad_exl3.format_flags   |= kExl3FlagHalfBit;
		CHECK(reg.validate_bundle(bad_exl3, 256u, 256u, false) == -EINVAL,
		      "EXL3 rejects half-bit widths with the mcg codebook");
		bad_exl3 = wb_exl3;
		bad_exl3.format_meta[1] = 200u;
		CHECK(reg.validate_bundle(bad_exl3, 256u, 200u, false) == -EINVAL, "EXL3 rejects N_pad % 128 != 0");
		CHECK(reg.validate_bundle(wb_exl3, 192u, 256u, false) == -EINVAL, "EXL3 rejects K % 128 != 0");
		bad_exl3 = wb_exl3;
		bad_exl3.planes[0].dtype = PlaneDtype::U8;
		CHECK(reg.validate_bundle(bad_exl3, 256u, 256u, false) == -EINVAL, "EXL3 rejects non-I16 trellis");
		bad_exl3 = wb_exl3;
		bad_exl3.planes[0].layout = PlaneLayout::RowMajor;
		CHECK(reg.validate_bundle(bad_exl3, 256u, 256u, false) == -EINVAL, "EXL3 rejects non-OpaqueBlob trellis");
		bad_exl3 = wb_exl3;
		bad_exl3.planes[1].layout = PlaneLayout::OutputVec;
		CHECK(reg.validate_bundle(bad_exl3, 256u, 256u, false) == -EINVAL, "EXL3 rejects non-InputVec suh");

		MetalWeight emb_exl3{};
		emb_exl3.format   = WeightFormat::Exl3;
		emb_exl3.n_planes = 3u;
		const int32_t emb_tok = 0;
		CHECK(reg.encode_embed(nil, emb_exl3, &emb_tok, nil, nil, 1u, 256u) == -ENOTSUP,
		      "EXL3 encode_embed must be -ENOTSUP (embeddings stay GgmlBlock)");

		/* Built-in Fp4 (NVFP4 & MXFP4): registration, validate_bundle(), and embedding guard */
		CHECK(reg.find_ops(WeightFormat::Fp4) != nullptr, "Fp4 registered as a built-in Metal handler");
		WeightBundle wb_fp4{};
		wb_fp4.format                  = WeightFormat::Fp4;
		wb_fp4.ggml_type               = GgmlType::Unknown;
		wb_fp4.n_planes                = 3u;
		wb_fp4.bits                    = 4u;
		wb_fp4.group_size              = kFp4Nvfp4GroupSize;
		wb_fp4.format_flags            = kFp4FlagHasGlobalScale;
		wb_fp4.materialized            = false;
		wb_fp4.planes[0].dtype         = PlaneDtype::U8;
		wb_fp4.planes[0].layout        = PlaneLayout::RowMajor;
		wb_fp4.planes[0].row_bytes     = 32u;
		wb_fp4.planes[0].nbytes        = 32u * 16u;
		wb_fp4.planes[0].expert_stride = 32u * 16u;
		wb_fp4.planes[1].dtype         = PlaneDtype::F8E4M3;
		wb_fp4.planes[1].layout        = PlaneLayout::Tiled2D;
		wb_fp4.planes[1].tile_r        = 1u;
		wb_fp4.planes[1].tile_k        = 16u;
		wb_fp4.planes[1].row_bytes     = 4u;
		wb_fp4.planes[1].nbytes        = 4u * 16u;
		wb_fp4.planes[1].expert_stride = 4u * 16u;
		wb_fp4.planes[2].dtype         = PlaneDtype::F32;
		wb_fp4.planes[2].layout        = PlaneLayout::InputVec;
		wb_fp4.planes[2].row_bytes     = 4u;
		wb_fp4.planes[2].nbytes        = 4u;
		wb_fp4.planes[2].expert_stride = 0u;
		CHECK(reg.validate_bundle(wb_fp4, 64u, 16u, false) == 0, "valid NVFP4 bundle");
		CHECK(reg.validate_bundle(wb_fp4, 64u, 16u, true) == 0, "valid NVFP4 expert bundle");
		CHECK(reg.validate_bundle(wb_fp4, 56u, 16u, false) == -EINVAL, "NVFP4 rejects K % 16 != 0");
		MetalWeight emb_fp4{};
		emb_fp4.format   = WeightFormat::Fp4;
		emb_fp4.n_planes = 2u;
		CHECK(reg.encode_embed(nil, emb_fp4, &emb_tok, nil, nil, 1u, 64u) == -ENOTSUP,
		      "FP4 encode_embed must be -ENOTSUP (embeddings stay GgmlBlock)");

		/* 2. register_ops() validation, duplicate rejection, and custom Tiled2D+aux dispatch */
		CustomMetalState cst{};
		{
			MetalQuantRegistry reg2;
			MetalQuantOps empty_ops{};
			CHECK(reg2.register_ops(empty_ops, &cst) == -EINVAL, "empty ops rejected");

			const auto kCustomFmt = static_cast<WeightFormat>(98u);
			MetalQuantOps ops{};
			ops.format                 = kCustomFmt;
			ops.name                   = "custom_tiled_aux_metal";
			ops.init_pipelines         = &custom_init;
			ops.release_pipelines      = &custom_release;
			ops.validate_bundle        = &custom_validate;
			ops.supports_weight        = &custom_supports_weight;
			ops.supports_expert_weight = &custom_supports_expert;
			ops.encode_embed           = &custom_embed;
			ops.encode_matmul          = &custom_matmul;
			ops.encode_moe_gate_up     = &custom_moe_gu;
			ops.encode_moe_down        = &custom_moe_dn;

			CHECK(reg2.register_ops(ops, &cst) == 0, "register custom MetalQuantOps");
			CHECK(reg2.register_ops(ops, &cst) == -EEXIST, "duplicate format rejected");
			CHECK(reg2.find_ops(kCustomFmt) != nullptr, "find_ops returns custom format");

			WeightBundle wb_exl{};
			wb_exl.format              = kCustomFmt;
			wb_exl.n_planes            = 3u;
			wb_exl.bits                = 4u;
			wb_exl.format_flags        = 0x7u;
			wb_exl.format_meta[0]      = 0xBEEFull;
			wb_exl.planes[0].layout    = PlaneLayout::Tiled2D;
			wb_exl.planes[0].tile_r    = 16u;
			wb_exl.planes[0].tile_k    = 16u;
			wb_exl.planes[0].row_bytes = 256u;
			wb_exl.planes[1].layout    = PlaneLayout::InputVec;
			wb_exl.planes[2].layout    = PlaneLayout::OutputVec;
			wb_exl.planes[2].row_bytes = 2u;
			CHECK(reg2.validate_bundle(wb_exl, 128u, 64u, false) == 0,
			      "custom Tiled2D+InputVec+OutputVec validates");
			wb_exl.planes[1].layout = PlaneLayout::RowMajor;
			CHECK(reg2.validate_bundle(wb_exl, 128u, 64u, false) == -EINVAL,
			      "custom validator rejects mismatched layout");

			MetalWeight mw{};
			mw.format           = kCustomFmt;
			mw.n_planes         = 3u;
			mw.format_flags     = 0x7u;
			mw.format_meta[0]   = 0xBEEFull;
			mw.plane_layouts[0] = PlaneLayout::Tiled2D;
			mw.plane_layouts[1] = PlaneLayout::InputVec;
			mw.plane_layouts[2] = PlaneLayout::OutputVec;
			CHECK(reg2.supports_weight(mw), "custom supports_weight passes");

			/* Verify -ENOSPC when filling remaining slots (built-ins use 5 of 8) */
			for (uint32_t slot = 0u; slot < 2u; slot++) {
				MetalQuantOps extra = ops;
				extra.format = static_cast<WeightFormat>(100u + slot);
				CHECK(reg2.register_ops(extra, &cst) == 0, "register up to kMaxEntries");
			}
			MetalQuantOps overflow_ops = ops;
			overflow_ops.format = static_cast<WeightFormat>(200u);
			CHECK(reg2.register_ops(overflow_ops, &cst) == -ENOSPC, "overflow returns -ENOSPC");
		}
		/* Destructor invokes release_pipelines() for all 3 custom entries registered in reg2 */
		CHECK(cst.release_calls == 3, "destructor calls release_pipelines on registered ops");

		/* 3. Balanced retain/release on MetalWeight shared InputVec buffer (when Metal device exists) */
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		if (dev != nil) {
			id<MTLBuffer> shared = [dev newBufferWithLength:256u options:MTLResourceStorageModeShared];
			CHECK(shared != nil, "MTLBuffer allocation");
			if (shared != nil) {
				MetalWeight a{}, b{};
				a.format = b.format = static_cast<WeightFormat>(98u);
				a.n_planes = b.n_planes = 1u;
				a.plane_layouts[0] = b.plane_layouts[0] = PlaneLayout::InputVec;
				a.bufs[0] = shared;          /* transfers +1 from newBufferWithLength */
				b.bufs[0] = [shared retain]; /* balanced +1 for split-row share */
				a.release();
				b.release();
				CHECK(a.bufs[0] == nil && b.bufs[0] == nil && a.n_planes == 0u && b.n_planes == 0u,
				      "shared InputVec MetalWeight release clears cleanly");
			}
			[dev release];
		}
	}

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_metal_quant: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("[PASS] metal_quant_registry (validate_bundle, RowMajor guards, EXL3 bundle + embed guard, register_ops, Tiled2D/aux, shared retain/release)\n");
	std::printf("test_engine_metal_quant: ALL TESTS PASSED\n");
	return 0;
}
