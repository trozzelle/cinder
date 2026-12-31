/*
 * Cinder: tests/test_engine_fp8_metal.mm
 *
 * Live Apple Silicon Metal 4 parity and validation tests for WeightFormat::Fp8Block2D:
 *   - MetalQuantRegistry FP8 pipeline init & positive/negative bundle/weight checks
 *   - Direct Metal 4 kernel parity vs CPU oracle across:
 *       * embed_lookup_fp8 (Tiled2D / OutputVec / InputVec x F32 / BF16 / F16)
 *       * matmul_fp8_gemv (n_tokens=1) & matmul_fp8_gemm (n_tokens=5,7) with/without bias,
 *         non-power-of-two shapes (K=195, R=131), aligned uchar4 fast path (K=260, tile_k=128),
 *         and non-zero x_byte_offset
 *       * Unaligned split-row weights (tile_row_phase > 0)
 *       * moe_gate_up_swiglu_fp8 (separate heterogeneous, fused non-tile-multiple, shared InputVec)
 *       * moe_down_weighted_reduce_fp8 (Tiled2D / OutputVec / per-expert & shared InputVec,
 *         exp_start/exp_end slicing)
 *   - End-to-end MetalBackend vs CpuRefBackend forward-pass parity on synthetic
 *     FP8 dense (Qwen3) and FP8 MoE (Qwen3.5 MoE with unaligned fused qkvz split) checkpoints.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <mach-o/dyld.h>

#include "backend/common/backend.h"
#include "formats/fp8_safetensors.h"
#include "quant/ggml_dequant.h"
#include "base/json.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "quant/quant_format.h"
#include "metal_ops_embedded.inc"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;

namespace {

int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
			g_fails++;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

uint16_t f32_to_bf16(float f)
{
	uint32_t u = 0u;
	std::memcpy(&u, &f, 4u);
	return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

uint16_t f32_to_f16(float f)
{
	uint32_t u = 0u;
	std::memcpy(&u, &f, 4u);
	const uint32_t sign = (u >> 16) & 0x8000u;
	const int32_t  exp  = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
	const uint32_t mant = (u >> 13) & 0x03FFu;
	if (exp <= 0)
		return static_cast<uint16_t>(sign);
	if (exp >= 31)
		return static_cast<uint16_t>(sign | 0x7C00u);
	return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

std::vector<uint8_t> encode_scales(const std::vector<float> &vals,
				   PlaneDtype dt,
				   std::vector<float> &roundtrip_f32)
{
	std::vector<uint8_t> out;
	roundtrip_f32.resize(vals.size());
	if (dt == PlaneDtype::F32) {
		out.resize(vals.size() * 4u);
		std::memcpy(out.data(), vals.data(), out.size());
		roundtrip_f32 = vals;
	} else if (dt == PlaneDtype::BF16) {
		out.resize(vals.size() * 2u);
		for (size_t i = 0u; i < vals.size(); i++) {
			uint16_t h = f32_to_bf16(vals[i]);
			std::memcpy(out.data() + i * 2u, &h, 2u);
			roundtrip_f32[i] = bf16_to_f32(h);
		}
	} else if (dt == PlaneDtype::E8M0) {
		out.resize(vals.size());
		for (size_t i = 0u; i < vals.size(); i++) {
			int exp = 0;
			std::frexp(std::max(vals[i], 1e-6f), &exp);
			const uint8_t e = static_cast<uint8_t>(std::clamp(exp + 126, 0, 254));
			out[i] = e;
			roundtrip_f32[i] = e8m0_to_f32(e);
		}
	} else {
		out.resize(vals.size() * 2u);
		for (size_t i = 0u; i < vals.size(); i++) {
			uint16_t h = f32_to_f16(vals[i]);
			std::memcpy(out.data() + i * 2u, &h, 2u);
			roundtrip_f32[i] = f16_to_f32(h);
		}
	}
	return out;
}

/* Keep random FP8 magnitudes modest (<= 4.0) so synthetic matmuls stay well-conditioned. */
uint8_t random_fp8_byte(std::mt19937 &rng)
{
	std::uniform_int_distribution<uint32_t> sign_dist(0u, 1u);
	std::uniform_int_distribution<uint32_t> exp_dist(0u, 9u); /* 0..9 -> up to ~4.0 */
	std::uniform_int_distribution<uint32_t> man_dist(0u, 7u);
	const uint32_t s = sign_dist(rng);
	const uint32_t e = exp_dist(rng);
	const uint32_t m = man_dist(rng);
	return static_cast<uint8_t>((s << 7) | (e << 3) | m);
}

struct Fp8HostMatrix {
	uint32_t             K            = 0u;
	uint32_t             R            = 0u;
	uint16_t             tile_r       = 1u;
	uint16_t             tile_k       = 1u;
	PlaneLayout          scale_layout = PlaneLayout::Tiled2D;
	PlaneDtype           scale_dtype  = PlaneDtype::F32;
	std::vector<uint8_t> w_bytes;
	std::vector<uint8_t> s_bytes;
	std::vector<float>   s_f32;
	TensorView           tv{};

	void init(uint32_t in_k,
		  uint32_t out_r,
		  PlaneLayout slayout,
		  PlaneDtype sdt,
		  uint16_t tr,
		  uint16_t tk,
		  std::mt19937 &rng)
	{
		K            = in_k;
		R            = out_r;
		tile_r       = tr;
		tile_k       = tk;
		scale_layout = slayout;
		scale_dtype  = sdt;

		w_bytes.resize(static_cast<size_t>(R) * static_cast<size_t>(K));
		for (uint8_t &b : w_bytes)
			b = random_fp8_byte(rng);

		const size_t elem = plane_dtype_bytes(sdt);
		std::uniform_real_distribution<float> sdist(0.05f, 0.5f);
		std::vector<float> raw_s;
		uint32_t s_rb = 0u;
		if (slayout == PlaneLayout::InputVec) {
			raw_s.push_back(sdist(rng));
			s_rb = static_cast<uint32_t>(elem);
		} else if (slayout == PlaneLayout::OutputVec) {
			raw_s.resize(R);
			for (float &v : raw_s) v = sdist(rng);
			s_rb = static_cast<uint32_t>(elem);
		} else {
			const uint32_t sr = (R + tr - 1u) / tr;
			const uint32_t sk = (K + tk - 1u) / tk;
			raw_s.resize(static_cast<size_t>(sr) * static_cast<size_t>(sk));
			for (float &v : raw_s) v = sdist(rng);
			s_rb = static_cast<uint32_t>(sk * elem);
		}
		s_bytes = encode_scales(raw_s, sdt, s_f32);

		tv = TensorView{};
		tv.name        = "test.fp8.mat";
		tv.format      = WeightFormat::Fp8Block2D;
		tv.type        = GgmlType::Unknown;
		tv.ndims       = 2u;
		tv.dims[0]     = K;
		tv.dims[1]     = R;
		tv.dims[2]     = 1u;
		tv.dims[3]     = 1u;
		tv.data        = w_bytes.data();
		tv.nbytes      = w_bytes.size();
		tv.bundle.format       = WeightFormat::Fp8Block2D;
		tv.bundle.ggml_type    = GgmlType::Unknown;
		tv.bundle.n_planes     = 2u;
		tv.bundle.bits         = 8u;
		tv.bundle.group_size   = (slayout == PlaneLayout::Tiled2D) ? tk : 0u;
		tv.bundle.materialized = true;
		tv.bundle.planes[0] = WeightPlane{
			w_bytes.data(), w_bytes.size(), K, static_cast<uint64_t>(w_bytes.size()),
			PlaneDtype::F8E4M3, PlaneLayout::RowMajor, 1u, 1u, 0u
		};
		tv.bundle.planes[1] = WeightPlane{
			s_bytes.data(), s_bytes.size(), s_rb,
			(slayout == PlaneLayout::InputVec) ? 0u : static_cast<uint64_t>(s_bytes.size()),
			sdt, slayout,
			(slayout == PlaneLayout::Tiled2D) ? tr : static_cast<uint16_t>(1u),
			(slayout == PlaneLayout::Tiled2D) ? tk : static_cast<uint16_t>(1u),
			0u
		};
	}

	MetalWeight upload(id<MTLDevice> dev) const
	{
		MetalWeight mw{};
		mw.format           = WeightFormat::Fp8Block2D;
		mw.type             = GgmlType::Unknown;
		mw.n_planes         = 2u;
		mw.bits             = 8u;
		mw.group_size       = tv.bundle.group_size;
		mw.K                = K;
		mw.R                = R;
		for (uint32_t p = 0u; p < 2u; p++) {
			const WeightPlane &pl = tv.bundle.planes[p];
			mw.bufs[p] = [dev newBufferWithBytes:pl.data
						      length:pl.nbytes
						     options:MTLResourceStorageModeShared];
			mw.plane_dtypes[p]   = pl.dtype;
			mw.plane_layouts[p]  = pl.layout;
			mw.row_bytes[p]      = pl.row_bytes;
			mw.plane_bytes[p]    = pl.nbytes;
			mw.tile_r[p]         = pl.tile_r;
			mw.tile_k[p]         = pl.tile_k;
			mw.tile_row_phase[p] = pl.tile_row_phase;
		}
		return mw;
	}
};

struct Fp8HostExpert {
	uint32_t             K            = 0u;
	uint32_t             R            = 0u;
	uint32_t             E            = 0u;
	uint16_t             tile_r       = 1u;
	uint16_t             tile_k       = 1u;
	PlaneLayout          scale_layout = PlaneLayout::Tiled2D;
	PlaneDtype           scale_dtype  = PlaneDtype::F32;
	bool                 shared_scale = false;
	std::vector<uint8_t> w_bytes;
	std::vector<uint8_t> s_bytes;
	std::vector<float>   s_f32;
	TensorView           tv{};

	void init(uint32_t in_k,
		  uint32_t out_r,
		  uint32_t n_exp,
		  PlaneLayout slayout,
		  PlaneDtype sdt,
		  uint16_t tr,
		  uint16_t tk,
		  bool shared_input_vec,
		  std::mt19937 &rng)
	{
		K            = in_k;
		R            = out_r;
		E            = n_exp;
		tile_r       = tr;
		tile_k       = tk;
		scale_layout = slayout;
		scale_dtype  = sdt;
		shared_scale = shared_input_vec && (slayout == PlaneLayout::InputVec);

		const size_t w_per_e = static_cast<size_t>(R) * static_cast<size_t>(K);
		w_bytes.resize(w_per_e * static_cast<size_t>(E));
		for (uint8_t &b : w_bytes)
			b = random_fp8_byte(rng);

		const size_t elem = plane_dtype_bytes(sdt);
		std::uniform_real_distribution<float> sdist(0.05f, 0.4f);
		std::vector<float> raw_s;
		uint32_t s_rb = 0u;
		uint64_t s_stride = 0u;
		if (slayout == PlaneLayout::InputVec) {
			s_rb = static_cast<uint32_t>(elem);
			if (shared_scale) {
				raw_s.push_back(sdist(rng));
				s_stride = 0u;
			} else {
				raw_s.resize(E);
				for (float &v : raw_s) v = sdist(rng);
				s_stride = elem;
			}
		} else if (slayout == PlaneLayout::OutputVec) {
			s_rb = static_cast<uint32_t>(elem);
			raw_s.resize(static_cast<size_t>(E) * static_cast<size_t>(R));
			for (float &v : raw_s) v = sdist(rng);
			s_stride = static_cast<uint64_t>(R) * elem;
		} else {
			const uint32_t sr = (R + tr - 1u) / tr;
			const uint32_t sk = (K + tk - 1u) / tk;
			s_rb = static_cast<uint32_t>(sk * elem);
			raw_s.resize(static_cast<size_t>(E) * sr * sk);
			for (float &v : raw_s) v = sdist(rng);
			s_stride = static_cast<uint64_t>(sr) * s_rb;
		}
		s_bytes = encode_scales(raw_s, sdt, s_f32);

		tv = TensorView{};
		tv.name        = "test.fp8.exp";
		tv.format      = WeightFormat::Fp8Block2D;
		tv.type        = GgmlType::Unknown;
		tv.ndims       = 3u;
		tv.dims[0]     = K;
		tv.dims[1]     = R;
		tv.dims[2]     = E;
		tv.dims[3]     = 1u;
		tv.data        = w_bytes.data();
		tv.nbytes      = w_bytes.size();
		tv.bundle.format       = WeightFormat::Fp8Block2D;
		tv.bundle.ggml_type    = GgmlType::Unknown;
		tv.bundle.n_planes     = 2u;
		tv.bundle.bits         = 8u;
		tv.bundle.group_size   = (slayout == PlaneLayout::Tiled2D) ? tk : 0u;
		tv.bundle.materialized = true;
		tv.bundle.planes[0] = WeightPlane{
			w_bytes.data(), w_bytes.size(), K, static_cast<uint64_t>(w_per_e),
			PlaneDtype::F8E4M3, PlaneLayout::RowMajor, 1u, 1u, 0u
		};
		tv.bundle.planes[1] = WeightPlane{
			s_bytes.data(), s_bytes.size(), s_rb, s_stride,
			sdt, slayout,
			(slayout == PlaneLayout::Tiled2D) ? tr : static_cast<uint16_t>(1u),
			(slayout == PlaneLayout::Tiled2D) ? tk : static_cast<uint16_t>(1u),
			0u
		};
	}

	MetalExpertWeight upload_slice(id<MTLDevice> dev, uint32_t exp_start, uint32_t exp_end) const
	{
		MetalExpertWeight mw{};
		const uint32_t n_local = exp_end - exp_start;
		mw.format     = WeightFormat::Fp8Block2D;
		mw.type       = GgmlType::Unknown;
		mw.n_planes   = 2u;
		mw.bits       = 8u;
		mw.group_size = tv.bundle.group_size;
		mw.K          = K;
		mw.R          = R;
		mw.n_experts  = n_local;
		for (uint32_t p = 0u; p < 2u; p++) {
			const WeightPlane &pl = tv.bundle.planes[p];
			uint64_t stride = 0u;
			size_t off = 0u, len = 0u;
			int rc = weight_plane_expert_slice_span(pl, R, exp_start, n_local,
								stride, off, len);
			if (rc != 0) {
				mw.release();
				return mw;
			}
			if (n_local > 0u) {
				mw.bufs[p] = [dev newBufferWithBytes:pl.data + off
							      length:len
							     options:MTLResourceStorageModeShared];
			}
			mw.plane_dtypes[p]  = pl.dtype;
			mw.plane_layouts[p] = pl.layout;
			mw.row_bytes[p]     = pl.row_bytes;
			mw.plane_bytes[p]   = len;
			mw.tile_r[p]        = pl.tile_r;
			mw.tile_k[p]        = pl.tile_k;
			mw.expert_stride[p] = stride;
		}
		return mw;
	}
};

id<MTLLibrary> load_test_metal_library(id<MTLDevice> dev)
{
	NSError *err = nil;
	NSString *src = [[NSString alloc] initWithBytes:kEmbeddedMetalOpsSource
						 length:sizeof(kEmbeddedMetalOpsSource) - 1u
					       encoding:NSUTF8StringEncoding];
	id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
	[src release];
	if (lib == nil) {
		const char *desc = err != nil ? [[err localizedDescription] UTF8String]
					      : "unknown error";
		std::fprintf(stderr, "Metal library compile failed: %s\n", desc);
	}
	return lib;
}

std::string executable_dir()
{
	char buf[4096];
	uint32_t sz = sizeof(buf);
	if (_NSGetExecutablePath(buf, &sz) != 0)
		return std::string();
	std::error_code ec;
	fs::path p = fs::weakly_canonical(fs::path(buf), ec);
	return ec ? std::string() : p.parent_path().string();
}

id<MTLLibrary> load_metal4_library(id<MTLDevice> dev)
{
#if defined(__MAC_26_0)
	if (@available(macOS 26.0, *)) {
		if (![dev supportsFamily:MTLGPUFamilyApple10])
			return nil;
	} else {
		return nil;
	}
#else
	(void)dev;
	return nil;
#endif
	std::vector<std::string> candidates;
	const char *env = std::getenv("CINDER_METAL4_METALLIB");
	if (env && env[0] != '\0')
		candidates.emplace_back(env);
	const std::string exe = executable_dir();
	if (!exe.empty()) {
		candidates.push_back(exe + "/engine/metal4_ops.metallib");
		candidates.push_back(exe + "/../engine/metal4_ops.metallib");
		candidates.push_back(exe + "/metal4_ops.metallib");
	}
	candidates.emplace_back("build/engine/metal4_ops.metallib");
	for (const auto &path : candidates) {
		if (access(path.c_str(), R_OK) != 0)
			continue;
		NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
		NSError *err = nil;
		id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
		if (lib != nil)
			return lib;
	}
	return nil;
}

void test_registry_and_validation(id<MTLDevice> dev, id<MTLLibrary> lib)
{
	MetalQuantRegistry reg;
	CHECK(reg.find_ops(WeightFormat::Fp8Block2D) != nullptr,
	      "Fp8Block2D must be registered in MetalQuantRegistry");
	CHECK(reg.init_pipelines(dev, lib) == 0,
	      "MetalQuantRegistry::init_pipelines must succeed for all 5 FP8 kernels");

	/* Positive validate_bundle cases */
	WeightBundle wb{};
	wb.format              = WeightFormat::Fp8Block2D;
	wb.ggml_type           = GgmlType::Unknown;
	wb.n_planes            = 2u;
	wb.bits                = 8u;
	wb.planes[0].dtype     = PlaneDtype::F8E4M3;
	wb.planes[0].layout    = PlaneLayout::RowMajor;
	wb.planes[0].row_bytes = 195u;
	wb.planes[1].dtype     = PlaneDtype::F32;
	wb.planes[1].layout    = PlaneLayout::Tiled2D;
	wb.planes[1].tile_r    = 64u;
	wb.planes[1].tile_k    = 64u;
	wb.planes[1].row_bytes = 4u * 4u; /* ceil(195/64) = 4, F32 = 4B */
	CHECK(reg.validate_bundle(wb, 195u, 131u, false) == 0, "valid Tiled2D F32 bundle");
	CHECK(reg.validate_bundle(wb, 195u, 131u, true) == 0, "valid Tiled2D F32 expert bundle");

	/* Valid phased matrix, rejected on expert */
	wb.planes[1].tile_row_phase = 63u;
	CHECK(reg.validate_bundle(wb, 195u, 131u, false) == 0, "valid phased Tiled2D matrix");
	CHECK(reg.validate_bundle(wb, 195u, 131u, true) == -EINVAL,
	      "expert rejects non-zero tile_row_phase");
	wb.planes[1].tile_row_phase = 64u;
	CHECK(reg.validate_bundle(wb, 195u, 131u, false) == -EINVAL,
	      "Tiled2D rejects tile_row_phase == tile_r");
	wb.planes[1].tile_row_phase = 0u;

	/* OutputVec & InputVec (including shared InputVec expert_stride == 0) */
	WeightBundle wb_ov = wb;
	wb_ov.planes[1].dtype     = PlaneDtype::BF16;
	wb_ov.planes[1].layout    = PlaneLayout::OutputVec;
	wb_ov.planes[1].row_bytes = 2u;
	CHECK(reg.validate_bundle(wb_ov, 195u, 131u, false) == 0, "valid OutputVec BF16 bundle");
	wb_ov.planes[1].tile_row_phase = 1u;
	CHECK(reg.validate_bundle(wb_ov, 195u, 131u, false) == -EINVAL,
	      "OutputVec rejects non-zero tile_row_phase");

	WeightBundle wb_iv = wb;
	wb_iv.planes[1].dtype         = PlaneDtype::F16;
	wb_iv.planes[1].layout        = PlaneLayout::InputVec;
	wb_iv.planes[1].row_bytes     = 2u;
	wb_iv.planes[1].expert_stride = 0u;
	CHECK(reg.validate_bundle(wb_iv, 195u, 131u, true) == 0,
	      "shared InputVec expert_stride == 0 validates");
	wb_iv.planes[1].expert_stride = 1u; /* too small / misaligned for F16 */
	CHECK(reg.validate_bundle(wb_iv, 195u, 131u, true) == -EINVAL,
	      "InputVec rejects under-sized/misaligned expert_stride");

	/* Negative validate_bundle checks */
	WeightBundle bad = wb;
	bad.ggml_type = GgmlType::F32;
	CHECK(reg.validate_bundle(bad, 195u, 131u, false) == -EINVAL, "rejects non-Unknown GgmlType");
	bad = wb;
	bad.n_planes = 1u;
	CHECK(reg.validate_bundle(bad, 195u, 131u, false) == -EINVAL, "rejects n_planes != 2");
	bad = wb;
	bad.bits = 4u;
	CHECK(reg.validate_bundle(bad, 195u, 131u, false) == -EINVAL, "rejects bits != 8");
	bad = wb;
	bad.planes[0].dtype = PlaneDtype::U8;
	CHECK(reg.validate_bundle(bad, 195u, 131u, false) == -EINVAL, "rejects plane0 dtype != F8E4M3");
	bad = wb;
	bad.planes[0].tile_row_phase = 1u;
	CHECK(reg.validate_bundle(bad, 195u, 131u, false) == -EINVAL, "rejects plane0 phase != 0");
	bad = wb;
	bad.planes[1].dtype = PlaneDtype::U32;
	CHECK(reg.validate_bundle(bad, 195u, 131u, false) == -EINVAL, "rejects non-float scale dtype");
	bad = wb;
	bad.planes[1].layout = PlaneLayout::OpaqueBlob;
	CHECK(reg.validate_bundle(bad, 195u, 131u, false) == -EINVAL, "rejects OpaqueBlob scale layout");
	bad = wb;
	bad.planes[1].row_bytes = 12u; /* expected 16 */
	CHECK(reg.validate_bundle(bad, 195u, 131u, false) == -EINVAL, "rejects wrong Tiled2D row_bytes");

	/* supports_weight / supports_expert_weight checks */
	std::mt19937 rng(1001u);
	Fp8HostMatrix hm;
	hm.init(195u, 131u, PlaneLayout::Tiled2D, PlaneDtype::BF16, 64u, 64u, rng);
	MetalWeight mw = hm.upload(dev);
	CHECK(reg.supports_weight(mw), "valid FP8 MetalWeight supported");
	mw.tile_row_phase[0] = 1u;
	CHECK(!reg.supports_weight(mw), "FP8 MetalWeight rejects plane0 phase != 0");
	mw.tile_row_phase[0] = 0u;
	mw.tile_row_phase[1] = 64u;
	CHECK(!reg.supports_weight(mw), "FP8 MetalWeight rejects plane1 phase >= tile_r");
	mw.tile_row_phase[1] = 0u;
	mw.release();

	Fp8HostExpert he;
	he.init(64u, 70u, 3u, PlaneLayout::InputVec, PlaneDtype::F16, 1u, 1u, true, rng);
	MetalExpertWeight mew_empty = he.upload_slice(dev, 0u, 0u);
	CHECK(reg.supports_expert_weight(mew_empty), "empty FP8 expert slice metadata supported");
	mew_empty.release();
	MetalExpertWeight mew = he.upload_slice(dev, 0u, 3u);
	CHECK(reg.supports_expert_weight(mew), "shared InputVec FP8 expert supported");
	mew.expert_stride[0] = 10u; /* too small */
	CHECK(!reg.supports_expert_weight(mew), "under-sized weight expert_stride rejected");
	mew.release();

	std::printf("[PASS] fp8_metal_registry_and_validation\n");
}

void test_embed_parity(id<MTLDevice> dev, id<MTLCommandQueue> queue, const MetalQuantRegistry &reg)
{
	std::mt19937 rng(2002u);
	const PlaneLayout layouts[3] = {PlaneLayout::Tiled2D, PlaneLayout::OutputVec, PlaneLayout::InputVec};
	const PlaneDtype  dtypes[3]  = {PlaneDtype::F32, PlaneDtype::BF16, PlaneDtype::F16};

	const uint32_t V = 131u;
	const uint32_t D = 195u;
	const std::vector<int32_t> toks = {
		0, 1, 63, 64, 130, -1, 77,
		static_cast<int32_t>(V), static_cast<int32_t>(V + 17u)
	};
	const uint32_t n_tok = static_cast<uint32_t>(toks.size());

	id<MTLBuffer> tok_buf = [dev newBufferWithBytes:toks.data()
						 length:toks.size() * sizeof(int32_t)
						options:MTLResourceStorageModeShared];
	id<MTLBuffer> out_buf = [dev newBufferWithLength:static_cast<size_t>(n_tok) * D * sizeof(float)
						 options:MTLResourceStorageModeShared];

	float worst = 0.0f;
	for (PlaneLayout layout : layouts) {
		for (PlaneDtype dt : dtypes) {
			Fp8HostMatrix hm;
			hm.init(D, V, layout, dt, 64u, 64u, rng);
			MetalWeight mw = hm.upload(dev);
			CHECK(reg.supports_weight(mw), "embed FP8 weight supported");

			for (int use_buf = 0; use_buf < 2; use_buf++) {
				std::memset([out_buf contents], 0x55,
					    static_cast<size_t>(n_tok) * D * sizeof(float));
				id<MTLCommandBuffer> cb = [queue commandBuffer];
				id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
				int rc = reg.encode_embed(enc, mw,
							  use_buf ? nullptr : toks.data(),
							  use_buf ? tok_buf : nil,
							  out_buf, n_tok, D);
				[enc endEncoding];
				[cb commit];
				[cb waitUntilCompleted];
				CHECK(rc == 0 && [cb status] == MTLCommandBufferStatusCompleted,
				      "embed_lookup_fp8 completed");

				const float *got = static_cast<const float *>([out_buf contents]);
				std::vector<float> ref(D, 0.0f);
				for (uint32_t t = 0u; t < n_tok; t++) {
					if (toks[t] < 0 || static_cast<uint32_t>(toks[t]) >= V) {
						std::fill(ref.begin(), ref.end(), 0.0f);
					} else {
						dequant_weight_row(hm.tv.bundle,
								   static_cast<uint64_t>(toks[t]),
								   D, ref.data());
					}
					for (uint32_t c = 0u; c < D; c++) {
						float diff = std::fabs(got[t * D + c] - ref[c]);
						worst = std::max(worst, diff);
						CHECK(diff < 1e-6f, "embed_lookup_fp8 parity mismatch");
					}
				}
			}
			mw.release();
		}
	}

	[tok_buf release];
	[out_buf release];
	std::printf("[PASS] fp8_metal_embed_parity (all 9 layout x dtype combos, max_diff=%.3e)\n", worst);
}

void test_matmul_gemv_gemm_parity(id<MTLDevice> dev,
				  id<MTLCommandQueue> queue,
				  const MetalQuantRegistry &reg)
{
	std::mt19937 rng(3003u);
	std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
	const PlaneLayout layouts[3] = {PlaneLayout::Tiled2D, PlaneLayout::OutputVec, PlaneLayout::InputVec};
	const PlaneDtype  dtypes[3]  = {PlaneDtype::F32, PlaneDtype::BF16, PlaneDtype::F16};

	struct ShapeCase {
		uint32_t K;
		uint32_t R;
		uint16_t tr;
		uint16_t tk;
	};
	/* Cover both non-multiple-of-4 scalar path (K=195, tk=64) and aligned uchar4 path (K=260, tk=128). */
	const ShapeCase shapes[2] = {
		{195u, 131u, 64u, 64u},
		{260u, 131u, 64u, 128u},
	};
	const uint32_t tok_counts[3] = {1u, 5u, 7u};

	id<MTLBuffer> dummy_buf = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
	float worst = 0.0f;

	for (const ShapeCase &sc : shapes) {
		const uint32_t max_tok = 7u;
		const uint32_t pad_tok = 2u; /* exercise non-zero x_byte_offset */
		std::vector<float> x_host((max_tok + pad_tok) * sc.K);
		for (float &v : x_host) v = xdist(rng);
		std::vector<float> bias_host(sc.R);
		for (float &v : bias_host) v = xdist(rng);

		id<MTLBuffer> x_buf = [dev newBufferWithBytes:x_host.data()
						       length:x_host.size() * sizeof(float)
						      options:MTLResourceStorageModeShared];
		id<MTLBuffer> b_buf = [dev newBufferWithBytes:bias_host.data()
						       length:bias_host.size() * sizeof(float)
						      options:MTLResourceStorageModeShared];
		id<MTLBuffer> y_buf = [dev newBufferWithLength:static_cast<size_t>(max_tok) * sc.R * sizeof(float)
						       options:MTLResourceStorageModeShared];

		for (PlaneLayout layout : layouts) {
			for (PlaneDtype dt : dtypes) {
				Fp8HostMatrix hm;
				hm.init(sc.K, sc.R, layout, dt, sc.tr, sc.tk, rng);
				MetalWeight mw = hm.upload(dev);
				CHECK(reg.supports_weight(mw), "matmul FP8 weight supported");

				for (uint32_t nt : tok_counts) {
					for (int with_bias = 0; with_bias < 2; with_bias++) {
						const uint32_t x_tok_off = (with_bias == 1) ? 1u : 0u;
						const size_t x_byte_off = static_cast<size_t>(x_tok_off) * sc.K * sizeof(float);

						id<MTLCommandBuffer> cb = [queue commandBuffer];
						id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
						int rc = reg.encode_matmul(enc, x_buf, x_byte_off, nt, mw,
									   with_bias ? b_buf : nil,
									   dummy_buf, y_buf);
						[enc endEncoding];
						[cb commit];
						[cb waitUntilCompleted];
						CHECK(rc == 0 && [cb status] == MTLCommandBufferStatusCompleted,
						      "matmul_fp8 completed");

						const float *got = static_cast<const float *>([y_buf contents]);
						for (uint32_t t = 0u; t < nt; t++) {
							const float *xt = x_host.data() + static_cast<size_t>(x_tok_off + t) * sc.K;
							for (uint32_t r = 0u; r < sc.R; r++) {
								float ref = dot_weight_row(hm.tv.bundle, r, xt, sc.K);
								if (with_bias)
									ref += bias_host[r];
								float diff = std::fabs(got[t * sc.R + r] - ref);
								worst = std::max(worst, diff);
								CHECK(diff < 1e-4f, "matmul_fp8 parity mismatch");
							}
						}
					}
				}
				mw.release();
			}
		}

		[x_buf release];
		[b_buf release];
		[y_buf release];
	}

	[dummy_buf release];
	std::printf("[PASS] fp8_metal_matmul_gemv_gemm_parity (K=195 & K=260, nt=1/5/7, bias/nobias, max_diff=%.3e)\n",
		    worst);
}

void test_unaligned_split_row_parity(id<MTLDevice> dev,
				     id<MTLCommandQueue> queue,
				     const MetalQuantRegistry &reg)
{
	/* Split R=192 into rows_a=70, rows_b=122 with tile_r=64 -> phase_a=0, phase_b=6. */
	std::mt19937 rng(4004u);
	std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
	const uint32_t K = 195u, R = 192u, rows_a = 70u, rows_b = 122u;
	const uint16_t tr = 64u, tk = 64u;
	const PlaneDtype dtypes[3] = {PlaneDtype::F32, PlaneDtype::BF16, PlaneDtype::F16};

	std::vector<float> x_host(5u * K);
	for (float &v : x_host) v = xdist(rng);

	id<MTLBuffer> x_buf = [dev newBufferWithBytes:x_host.data()
					       length:x_host.size() * sizeof(float)
					      options:MTLResourceStorageModeShared];
	id<MTLBuffer> dummy_buf = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
	id<MTLBuffer> y_buf = [dev newBufferWithLength:5u * R * sizeof(float)
					       options:MTLResourceStorageModeShared];
	float worst = 0.0f;

	for (PlaneDtype dt : dtypes) {
		Fp8HostMatrix hm;
		hm.init(K, R, PlaneLayout::Tiled2D, dt, tr, tk, rng);

		MetalWeight wa{}, wb{};
		auto build_part = [&](uint32_t row_off, uint32_t n_rows, MetalWeight &dst) {
			dst.format     = WeightFormat::Fp8Block2D;
			dst.type       = GgmlType::Unknown;
			dst.n_planes   = 2u;
			dst.bits       = 8u;
			dst.group_size = tk;
			dst.K          = K;
			dst.R          = n_rows;
			for (uint32_t p = 0u; p < 2u; p++) {
				const WeightPlane &pl = hm.tv.bundle.planes[p];
				size_t boff = 0u, blen = 0u;
				uint16_t phase = 0u;
				int rc = weight_plane_row_slice_span(pl, R, row_off, n_rows,
								     boff, blen, &phase);
				if (rc != 0) {
					dst.release();
					return false;
				}
				dst.bufs[p] = [dev newBufferWithBytes:pl.data + boff
							       length:blen
							      options:MTLResourceStorageModeShared];
				dst.plane_dtypes[p]   = pl.dtype;
				dst.plane_layouts[p]  = pl.layout;
				dst.row_bytes[p]      = pl.row_bytes;
				dst.plane_bytes[p]    = blen;
				dst.tile_r[p]         = pl.tile_r;
				dst.tile_k[p]         = pl.tile_k;
				dst.tile_row_phase[p] = phase;
			}
			return true;
		};

		CHECK(build_part(0u, rows_a, wa) && build_part(rows_a, rows_b, wb),
		      "phased row-split upload succeeded");
		CHECK(wa.tile_row_phase[1] == 0u && wb.tile_row_phase[1] == 6u,
		      "split phases match 0 and 70 % 64 == 6");
		CHECK(reg.supports_weight(wa) && reg.supports_weight(wb),
		      "both phased split weights supported");

		const uint32_t tok_counts[2] = {1u, 5u};
		for (uint32_t nt : tok_counts) {
			/* Verify part A (rows 0..69) and part B (rows 70..191) */
			const MetalWeight *parts[2] = {&wa, &wb};
			const uint32_t row_offs[2]  = {0u, rows_a};
			const uint32_t row_cnts[2]  = {rows_a, rows_b};
			for (int pi = 0; pi < 2; pi++) {
				id<MTLCommandBuffer> cb = [queue commandBuffer];
				id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
				int rc = reg.encode_matmul(enc, x_buf, 0u, nt, *parts[pi],
							   nil, dummy_buf, y_buf);
				[enc endEncoding];
				[cb commit];
				[cb waitUntilCompleted];
				CHECK(rc == 0 && [cb status] == MTLCommandBufferStatusCompleted,
				      "phased split matmul completed");

				const float *got = static_cast<const float *>([y_buf contents]);
				for (uint32_t t = 0u; t < nt; t++) {
					const float *xt = x_host.data() + t * K;
					for (uint32_t r = 0u; r < row_cnts[pi]; r++) {
						float ref = dot_weight_row(hm.tv.bundle, row_offs[pi] + r, xt, K);
						float diff = std::fabs(got[t * row_cnts[pi] + r] - ref);
						worst = std::max(worst, diff);
						CHECK(diff < 1e-4f, "phased split-row parity mismatch");
					}
				}
			}
		}

		wa.release();
		wb.release();
	}

	[x_buf release];
	[dummy_buf release];
	[y_buf release];
	std::printf("[PASS] fp8_metal_unaligned_split_row_parity (phase=6, max_diff=%.3e)\n", worst);
}

void test_moe_kernels_parity(id<MTLDevice> dev,
			     id<MTLCommandQueue> queue,
			     const MetalQuantRegistry &reg)
{
	std::mt19937 rng(5005u);
	std::uniform_real_distribution<float> xdist(-0.8f, 0.8f);

	const uint32_t K         = 195u;
	const uint32_t DFF       = 70u; /* intentionally not a multiple of tile_r = 64! */
	const uint32_t E         = 4u;
	const uint32_t exp_start = 1u;
	const uint32_t exp_end   = 3u;  /* locally owns experts [1, 3) */
	const uint32_t n_tokens  = 3u;
	const uint32_t top_k     = 2u;

	/* Token 0: experts {0 (remote), 1 (local)}; Token 1: {2 (local), 1 (local)}; Token 2: {0, 3} (all remote) */
	const std::vector<int32_t> expert_ids = {0, 1, 2, 1, 0, 3};
	const std::vector<float>   expert_wts = {0.6f, 0.4f, 0.7f, 0.3f, 0.5f, 0.5f};

	std::vector<float> x_host(n_tokens * K);
	for (float &v : x_host) v = xdist(rng);

	id<MTLBuffer> x_buf = [dev newBufferWithBytes:x_host.data()
					       length:x_host.size() * sizeof(float)
					      options:MTLResourceStorageModeShared];
	id<MTLBuffer> eid_buf = [dev newBufferWithBytes:expert_ids.data()
						 length:expert_ids.size() * sizeof(int32_t)
						options:MTLResourceStorageModeShared];
	id<MTLBuffer> ew_buf = [dev newBufferWithBytes:expert_wts.data()
						length:expert_wts.size() * sizeof(float)
					       options:MTLResourceStorageModeShared];
	id<MTLBuffer> act_buf = [dev newBufferWithLength:static_cast<size_t>(n_tokens) * top_k * DFF * sizeof(float)
						 options:MTLResourceStorageModeShared];
	id<MTLBuffer> out_buf = [dev newBufferWithLength:static_cast<size_t>(n_tokens) * K * sizeof(float)
						 options:MTLResourceStorageModeShared];

	auto silu = [](float v) { return v / (1.0f + std::exp(-v)); };
	float worst_gu = 0.0f, worst_dn = 0.0f;

	/* 1. Separate heterogeneous gate (Tiled2D F32) + up (OutputVec BF16) + down (Tiled2D F16) */
	{
		Fp8HostExpert hg, hu, hd;
		hg.init(K, DFF, E, PlaneLayout::Tiled2D, PlaneDtype::F32, 64u, 64u, false, rng);
		hu.init(K, DFF, E, PlaneLayout::OutputVec, PlaneDtype::BF16, 1u, 1u, false, rng);
		hd.init(DFF, K, E, PlaneLayout::Tiled2D, PlaneDtype::F16, 64u, 64u, false, rng);

		MetalExpertWeight mg = hg.upload_slice(dev, exp_start, exp_end);
		MetalExpertWeight mu = hu.upload_slice(dev, exp_start, exp_end);
		MetalExpertWeight md = hd.upload_slice(dev, exp_start, exp_end);
		CHECK(reg.supports_expert_weight(mg) && reg.supports_expert_weight(mu) &&
		      reg.supports_expert_weight(md),
		      "separate heterogeneous FP8 experts supported");

		std::memset([act_buf contents], 0, [act_buf length]);
		std::memset([out_buf contents], 0x55, [out_buf length]);

		id<MTLCommandBuffer> cb = [queue commandBuffer];
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		CHECK(reg.encode_moe_gate_up(enc, x_buf, mg, mu, false,
					     eid_buf, act_buf, 0x10000u, 0x10000u,
					     K, DFF, exp_start, exp_end) == -EINVAL,
		      "moe_gate_up rejects n_tokens * top_k uint32 overflow");
		CHECK(reg.encode_moe_down(enc, act_buf, md, eid_buf, ew_buf, out_buf,
					  0x10000u, 0x10000u, DFF, K, exp_start, exp_end) == -EINVAL,
		      "moe_down rejects n_tokens * top_k uint32 overflow");
		int rc1 = reg.encode_moe_gate_up(enc, x_buf, mg, mu, false,
						 eid_buf, act_buf, n_tokens, top_k,
						 K, DFF, exp_start, exp_end);
		int rc2 = reg.encode_moe_down(enc, act_buf, md, eid_buf, ew_buf, out_buf,
					      n_tokens, top_k, DFF, K, exp_start, exp_end);
		[enc endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		CHECK(rc1 == 0 && rc2 == 0 && [cb status] == MTLCommandBufferStatusCompleted,
		      "separate FP8 MoE gate_up + down completed");

		const float *got_act = static_cast<const float *>([act_buf contents]);
		const float *got_out = static_cast<const float *>([out_buf contents]);
		std::vector<float> ref_act(n_tokens * top_k * DFF, 0.0f);

		for (uint32_t tk = 0u; tk < n_tokens * top_k; tk++) {
			const int eid = expert_ids[tk];
			if (eid < static_cast<int>(exp_start) || eid >= static_cast<int>(exp_end))
				continue;
			const uint32_t t = tk / top_k;
			TensorView g2d{}, u2d{};
			CHECK(slice_weight_expert_2d(hg.tv, static_cast<uint32_t>(eid), 0u, DFF, g2d) == 0,
			      "slice gate expert");
			CHECK(slice_weight_expert_2d(hu.tv, static_cast<uint32_t>(eid), 0u, DFF, u2d) == 0,
			      "slice up expert");
			const float *xt = x_host.data() + t * K;
			for (uint32_t r = 0u; r < DFF; r++) {
				float gv = dot_weight_row(g2d.bundle, r, xt, K);
				float uv = dot_weight_row(u2d.bundle, r, xt, K);
				float rv = silu(gv) * uv;
				ref_act[tk * DFF + r] = rv;
				float diff = std::fabs(got_act[tk * DFF + r] - rv);
				worst_gu = std::max(worst_gu, diff);
				CHECK(diff < 1e-4f, "separate moe_gate_up_swiglu_fp8 parity mismatch");
			}
		}

		for (uint32_t t = 0u; t < n_tokens; t++) {
			for (uint32_t r = 0u; r < K; r++) {
				float acc = 0.0f;
				for (uint32_t s = 0u; s < top_k; s++) {
					const uint32_t tk = t * top_k + s;
					const int eid = expert_ids[tk];
					if (eid < static_cast<int>(exp_start) || eid >= static_cast<int>(exp_end))
						continue;
					TensorView d2d{};
					CHECK(slice_weight_expert_2d(hd.tv, static_cast<uint32_t>(eid), 0u, K, d2d) == 0,
					      "slice down expert");
					float dv = dot_weight_row(d2d.bundle, r, ref_act.data() + tk * DFF, DFF);
					acc += dv * expert_wts[tk];
				}
				float diff = std::fabs(got_out[t * K + r] - acc);
				worst_dn = std::max(worst_dn, diff);
				CHECK(diff < 1e-4f, "moe_down_weighted_reduce_fp8 parity mismatch");
			}
		}

		mg.release();
		mu.release();
		md.release();
	}

	/* 2. Fused gate_up (d_ff_exp=70 not multiple of tile_r=64!) + shared InputVec down (stride=0) */
	{
		Fp8HostExpert hgu, hd_shared;
		hgu.init(K, 2u * DFF, E, PlaneLayout::Tiled2D, PlaneDtype::BF16, 64u, 64u, false, rng);
		hd_shared.init(DFF, K, E, PlaneLayout::InputVec, PlaneDtype::F32, 1u, 1u, true, rng);

		MetalExpertWeight mgu = hgu.upload_slice(dev, exp_start, exp_end);
		MetalExpertWeight mds = hd_shared.upload_slice(dev, exp_start, exp_end);
		MetalExpertWeight empty_up{};
		CHECK(mgu.expert_stride[1] > 0u && mds.expert_stride[1] == 0u,
		      "fused Tiled2D stride > 0 and shared InputVec stride == 0");
		CHECK(reg.supports_expert_weight(mgu) && reg.supports_expert_weight(mds),
		      "fused gate_up + shared InputVec down supported");

		std::memset([act_buf contents], 0, [act_buf length]);
		std::memset([out_buf contents], 0x55, [out_buf length]);

		id<MTLCommandBuffer> cb = [queue commandBuffer];
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		int rc1 = reg.encode_moe_gate_up(enc, x_buf, mgu, empty_up, true,
						 eid_buf, act_buf, n_tokens, top_k,
						 K, DFF, exp_start, exp_end);
		int rc2 = reg.encode_moe_down(enc, act_buf, mds, eid_buf, ew_buf, out_buf,
					      n_tokens, top_k, DFF, K, exp_start, exp_end);
		[enc endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		CHECK(rc1 == 0 && rc2 == 0 && [cb status] == MTLCommandBufferStatusCompleted,
		      "fused FP8 MoE gate_up + shared InputVec down completed");

		const float *got_act = static_cast<const float *>([act_buf contents]);
		const float *got_out = static_cast<const float *>([out_buf contents]);
		std::vector<float> ref_act(n_tokens * top_k * DFF, 0.0f);

		for (uint32_t tk = 0u; tk < n_tokens * top_k; tk++) {
			const int eid = expert_ids[tk];
			if (eid < static_cast<int>(exp_start) || eid >= static_cast<int>(exp_end))
				continue;
			const uint32_t t = tk / top_k;
			TensorView g2d{}, u2d{};
			CHECK(slice_weight_expert_2d(hgu.tv, static_cast<uint32_t>(eid), 0u, DFF, g2d) == 0,
			      "slice fused gate");
			CHECK(slice_weight_expert_2d(hgu.tv, static_cast<uint32_t>(eid), DFF, DFF, u2d) == 0,
			      "slice fused up (phased)");
			CHECK(u2d.bundle.planes[1].tile_row_phase == 6u,
			      "fused up slice has tile_row_phase == 70 % 64 == 6");
			const float *xt = x_host.data() + t * K;
			for (uint32_t r = 0u; r < DFF; r++) {
				float gv = dot_weight_row(g2d.bundle, r, xt, K);
				float uv = dot_weight_row(u2d.bundle, r, xt, K);
				float rv = silu(gv) * uv;
				ref_act[tk * DFF + r] = rv;
				float diff = std::fabs(got_act[tk * DFF + r] - rv);
				worst_gu = std::max(worst_gu, diff);
				CHECK(diff < 1e-4f, "fused moe_gate_up_swiglu_fp8 parity mismatch");
			}
		}

		for (uint32_t t = 0u; t < n_tokens; t++) {
			for (uint32_t r = 0u; r < K; r++) {
				float acc = 0.0f;
				for (uint32_t s = 0u; s < top_k; s++) {
					const uint32_t tk = t * top_k + s;
					const int eid = expert_ids[tk];
					if (eid < static_cast<int>(exp_start) || eid >= static_cast<int>(exp_end))
						continue;
					TensorView d2d{};
					CHECK(slice_weight_expert_2d(hd_shared.tv, static_cast<uint32_t>(eid), 0u, K, d2d) == 0,
					      "slice shared InputVec down expert");
					float dv = dot_weight_row(d2d.bundle, r, ref_act.data() + tk * DFF, DFF);
					acc += dv * expert_wts[tk];
				}
				float diff = std::fabs(got_out[t * K + r] - acc);
				worst_dn = std::max(worst_dn, diff);
				CHECK(diff < 1e-4f, "shared InputVec moe_down parity mismatch");
			}
		}

		mgu.release();
		mds.release();
	}

	/* 3. Shared InputVec (expert_stride == 0) on gate_up + per-expert OutputVec on down */
	{
		Fp8HostExpert hgu_sh, hd_ov;
		hgu_sh.init(K, 2u * DFF, E, PlaneLayout::InputVec, PlaneDtype::F16, 1u, 1u, true, rng);
		hd_ov.init(DFF, K, E, PlaneLayout::OutputVec, PlaneDtype::BF16, 1u, 1u, false, rng);

		MetalExpertWeight mgu = hgu_sh.upload_slice(dev, exp_start, exp_end);
		MetalExpertWeight mdv = hd_ov.upload_slice(dev, exp_start, exp_end);
		MetalExpertWeight empty_up{};
		CHECK(mgu.expert_stride[1] == 0u, "shared InputVec gate_up stride == 0");

		id<MTLCommandBuffer> cb = [queue commandBuffer];
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		int rc1 = reg.encode_moe_gate_up(enc, x_buf, mgu, empty_up, true,
						 eid_buf, act_buf, n_tokens, top_k,
						 K, DFF, exp_start, exp_end);
		int rc2 = reg.encode_moe_down(enc, act_buf, mdv, eid_buf, ew_buf, out_buf,
					      n_tokens, top_k, DFF, K, exp_start, exp_end);
		[enc endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		CHECK(rc1 == 0 && rc2 == 0 && [cb status] == MTLCommandBufferStatusCompleted,
		      "shared InputVec gate_up + OutputVec down completed");

		const float *got_out = static_cast<const float *>([out_buf contents]);
		std::vector<float> ref_act(n_tokens * top_k * DFF, 0.0f);
		for (uint32_t tk = 0u; tk < n_tokens * top_k; tk++) {
			const int eid = expert_ids[tk];
			if (eid < static_cast<int>(exp_start) || eid >= static_cast<int>(exp_end))
				continue;
			const uint32_t t = tk / top_k;
			TensorView g2d{}, u2d{};
			CHECK(slice_weight_expert_2d(hgu_sh.tv, static_cast<uint32_t>(eid), 0u, DFF, g2d) == 0 &&
			      slice_weight_expert_2d(hgu_sh.tv, static_cast<uint32_t>(eid), DFF, DFF, u2d) == 0,
			      "slice shared gate_up");
			const float *xt = x_host.data() + t * K;
			for (uint32_t r = 0u; r < DFF; r++)
				ref_act[tk * DFF + r] = silu(dot_weight_row(g2d.bundle, r, xt, K)) *
							dot_weight_row(u2d.bundle, r, xt, K);
		}
		for (uint32_t t = 0u; t < n_tokens; t++) {
			for (uint32_t r = 0u; r < K; r++) {
				float acc = 0.0f;
				for (uint32_t s = 0u; s < top_k; s++) {
					const uint32_t tk = t * top_k + s;
					const int eid = expert_ids[tk];
					if (eid < static_cast<int>(exp_start) || eid >= static_cast<int>(exp_end))
						continue;
					TensorView d2d{};
					CHECK(slice_weight_expert_2d(hd_ov.tv, static_cast<uint32_t>(eid), 0u, K, d2d) == 0,
					      "slice OutputVec down");
					acc += dot_weight_row(d2d.bundle, r, ref_act.data() + tk * DFF, DFF) *
					       expert_wts[tk];
				}
				float diff = std::fabs(got_out[t * K + r] - acc);
				worst_dn = std::max(worst_dn, diff);
				CHECK(diff < 1e-4f, "shared gate_up + OutputVec down parity mismatch");
			}
		}

		mgu.release();
		mdv.release();
	}

	[x_buf release];
	[eid_buf release];
	[ew_buf release];
	[act_buf release];
	[out_buf release];
	std::printf("[PASS] fp8_metal_moe_kernels_parity (gate_up=%.3e, down=%.3e)\n", worst_gu, worst_dn);
}

void test_fp8_e8m0_metal_parity(id<MTLDevice> dev, id<MTLCommandQueue> queue,
                                const MetalQuantRegistry &reg, const MetalQuantRegistry &reg_no_mpp,
                                bool have_mpp)
{
	std::mt19937 rng(6006u);
	std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);

	/* 1. Validation for PlaneDtype::E8M0 Tiled2D(1, 32) */
	{
		WeightBundle wb{};
		wb.format = WeightFormat::Fp8Block2D;
		wb.ggml_type = GgmlType::Unknown;
		wb.n_planes = 2u;
		wb.bits = 8u;
		wb.group_size = 32u;
		wb.planes[0].dtype = PlaneDtype::F8E4M3;
		wb.planes[0].layout = PlaneLayout::RowMajor;
		wb.planes[0].row_bytes = 192u;
		wb.planes[1].dtype = PlaneDtype::E8M0;
		wb.planes[1].layout = PlaneLayout::Tiled2D;
		wb.planes[1].tile_r = 1u;
		wb.planes[1].tile_k = 32u;
		wb.planes[1].row_bytes = 6u; /* 192 / 32 * 1B */
		CHECK(reg.validate_bundle(wb, 192u, 131u, false) == 0,
		      "valid E8M0 Tiled2D(1,32) matrix bundle");
		CHECK(reg.validate_bundle(wb, 192u, 131u, true) == 0,
		      "valid E8M0 Tiled2D(1,32) expert bundle");
		wb.planes[1].row_bytes = 12u;
		CHECK(reg.validate_bundle(wb, 192u, 131u, false) == -EINVAL,
		      "E8M0 Tiled2D rejects wrong row_bytes");
	}

	/* 2. embed_lookup_fp8 with E8M0 Tiled2D(1, 32) (including 0x00 -> 2^-127 and OOB tokens) */
	float worst_emb = 0.0f;
	{
		const uint32_t V = 73u, D = 288u;
		Fp8HostMatrix hm;
		hm.init(D, V, PlaneLayout::Tiled2D, PlaneDtype::E8M0, 1u, 32u, rng);
		/* Inject boundary E8M0 codes (0x00 = 2^-127, 0x7F = 1.0, 0x81 = 4.0) */
		hm.s_bytes[0] = 0x00u;
		hm.s_bytes[1] = 0x7Fu;
		hm.s_bytes[2] = 0x81u;
		MetalWeight mw = hm.upload(dev);
		CHECK(reg.supports_weight(mw), "E8M0 embed FP8 weight supported");

		const std::vector<int32_t> toks = {0,
		                                   1,
		                                   32,
		                                   72,
		                                   -1,
		                                   -9,
		                                   static_cast<int32_t>(V),
		                                   static_cast<int32_t>(V + 5u)};
		const uint32_t n_tok = static_cast<uint32_t>(toks.size());
		id<MTLBuffer> tok_buf = [dev newBufferWithBytes:toks.data()
							 length:toks.size() * sizeof(int32_t)
							options:MTLResourceStorageModeShared];
		id<MTLBuffer> out_buf =
			[dev newBufferWithLength:static_cast<size_t>(n_tok) * D * sizeof(float)
					 options:MTLResourceStorageModeShared];

		for (int use_buf = 0; use_buf < 2; use_buf++) {
			std::memset([out_buf contents], 0x55,
			            static_cast<size_t>(n_tok) * D * sizeof(float));
			id<MTLCommandBuffer> cb = [queue commandBuffer];
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			int rc = reg.encode_embed(enc, mw, use_buf ? nullptr : toks.data(),
			                          use_buf ? tok_buf : nil, out_buf, n_tok, D);
			[enc endEncoding];
			[cb commit];
			[cb waitUntilCompleted];
			CHECK(rc == 0 && [cb status] == MTLCommandBufferStatusCompleted,
			      "embed_lookup_fp8 E8M0 completed");

			const float *got = static_cast<const float *>([out_buf contents]);
			std::vector<float> ref(D, 0.0f);
			for (uint32_t t = 0u; t < n_tok; t++) {
				if (toks[t] < 0 || static_cast<uint32_t>(toks[t]) >= V) {
					std::fill(ref.begin(), ref.end(), 0.0f);
				} else {
					dequant_weight_row(hm.tv.bundle,
					                   static_cast<uint64_t>(toks[t]), D,
					                   ref.data());
				}
				for (uint32_t c = 0u; c < D; c++) {
					const float diff = std::fabs(got[t * D + c] - ref[c]);
					worst_emb = std::max(worst_emb, diff);
					CHECK(diff < 1e-6f,
					      "embed_lookup_fp8 E8M0 parity mismatch");
				}
			}
		}
		[tok_buf release];
		[out_buf release];
		mw.release();
	}

	/* 3. Matmul GEMV (T=1), GEMM (T=4), MMA (T=32), MPP (T=32/64) with E8M0 Tiled2D(1, 32) */
	double worst_scalar = 0.0, worst_mc_rel = 0.0;
	{
		const uint32_t K = 192u, R = 131u;
		const uint32_t max_tok = 64u, pad_tok = 1u;
		Fp8HostMatrix hm;
		hm.init(K, R, PlaneLayout::Tiled2D, PlaneDtype::E8M0, 1u, 32u, rng);
		MetalWeight mw = hm.upload(dev);
		CHECK(reg.supports_weight(mw), "E8M0 matmul FP8 weight supported");

		std::vector<float> x_host(static_cast<size_t>(max_tok + pad_tok) * K);
		for (float &v : x_host)
			v = xdist(rng);
		std::vector<float> bias_host(R);
		for (float &v : bias_host)
			v = xdist(rng);

		id<MTLBuffer> x_buf = [dev newBufferWithBytes:x_host.data()
						       length:x_host.size() * sizeof(float)
						      options:MTLResourceStorageModeShared];
		id<MTLBuffer> b_buf = [dev newBufferWithBytes:bias_host.data()
						       length:bias_host.size() * sizeof(float)
						      options:MTLResourceStorageModeShared];
		id<MTLBuffer> dummy_buf = [dev newBufferWithLength:64u
							   options:MTLResourceStorageModeShared];
		id<MTLBuffer> y_buf =
			[dev newBufferWithLength:static_cast<size_t>(max_tok) * R * sizeof(float)
					 options:MTLResourceStorageModeShared];

		struct MatCase {
			uint32_t T;
			MatmulPath path;
			bool mc;
			const char *label;
		};
		std::vector<MatCase> cases = {
			{1u, MatmulPath::Scalar, false, "gemv_T1"},
			{4u, MatmulPath::Scalar, false, "gemm_T4"},
			{32u, MatmulPath::Wmma, true, "mma_T32"},
		};
		if (have_mpp) {
			cases.push_back({32u, MatmulPath::Mpp, true, "mpp_T32"});
			cases.push_back({64u, MatmulPath::Mpp, true, "mpp_T64"});
		} else {
			id<MTLCommandBuffer> cb = [queue commandBuffer];
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			int rc_mpp = reg_no_mpp.encode_matmul(enc, x_buf, 0u, 32u, mw, nil,
			                                      dummy_buf, y_buf, MatmulPath::Mpp);
			[enc endEncoding];
			[cb commit];
			[cb waitUntilCompleted];
			CHECK(rc_mpp == -ENOTSUP, "FP8 E8M0 Mpp without Metal 4 returns -ENOTSUP");
		}

		for (const MatCase &mc : cases) {
			for (int with_bias = 0; with_bias < 2; with_bias++) {
				const uint32_t x_tok_off = with_bias ? 1u : 0u;
				const size_t x_byte_off =
					static_cast<size_t>(x_tok_off) * K * sizeof(float);

				id<MTLCommandBuffer> cb = [queue commandBuffer];
				id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
				int rc = reg.encode_matmul(enc, x_buf, x_byte_off, mc.T, mw,
				                           with_bias ? b_buf : nil, dummy_buf,
				                           y_buf, mc.path);
				[enc endEncoding];
				[cb commit];
				[cb waitUntilCompleted];
				CHECK(rc == 0 && [cb status] == MTLCommandBufferStatusCompleted,
				      mc.label);

				const float *got = static_cast<const float *>([y_buf contents]);
				double num = 0.0, den = 0.0;
				for (uint32_t t = 0u; t < mc.T; t++) {
					const float *xt = x_host.data() +
					                  static_cast<size_t>(x_tok_off + t) * K;
					for (uint32_t r = 0u; r < R; r++) {
						double ref = static_cast<double>(
							dot_weight_row(hm.tv.bundle, r, xt, K));
						if (with_bias)
							ref += static_cast<double>(bias_host[r]);
						const double g =
							static_cast<double>(got[t * R + r]);
						CHECK(std::isfinite(g),
						      "E8M0 matmul output finite");
						const double d = std::fabs(g - ref);
						if (mc.mc) {
							if (d > 2e-2 + 1e-2 * std::fabs(ref)) {
								std::fprintf(stderr,
								             "  E8M0 %s bias=%d "
								             "t=%u r=%u got=%.6f "
								             "ref=%.6f diff=%.6f\n",
								             mc.label, with_bias, t,
								             r, g, ref, d);
							}
							CHECK(d <= 2e-2 + 1e-2 * std::fabs(ref),
							      "E8M0 matrix-core elementwise "
							      "tolerance");
							num += d * d;
							den += ref * ref;
						} else {
							worst_scalar = std::max(worst_scalar, d);
							CHECK(d < 1e-4,
							      "E8M0 scalar matmul parity mismatch");
						}
					}
				}
				if (mc.mc) {
					const double rel =
						(den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
					worst_mc_rel = std::max(worst_mc_rel, rel);
					CHECK(rel <= 2e-3, "E8M0 matrix-core rel_l2 tolerance");
				}
			}
		}

		[x_buf release];
		[b_buf release];
		[dummy_buf release];
		[y_buf release];
		mw.release();
	}

	/* 4. MoE gate/up/down with E8M0 Tiled2D(1, 32) (separate and fused) */
	float worst_moe_gu = 0.0f, worst_moe_dn = 0.0f;
	{
		const uint32_t K = 160u, DFF = 70u, E = 4u, exp_start = 1u, exp_end = 3u;
		const uint32_t n_tokens = 3u, top_k = 2u;
		const std::vector<int32_t> expert_ids = {0, 1, 2, 1, 0, 3};
		const std::vector<float> expert_wts = {0.6f, 0.4f, 0.7f, 0.3f, 0.5f, 0.5f};

		std::vector<float> x_host(n_tokens * K);
		for (float &v : x_host)
			v = xdist(rng);

		id<MTLBuffer> x_buf = [dev newBufferWithBytes:x_host.data()
						       length:x_host.size() * sizeof(float)
						      options:MTLResourceStorageModeShared];
		id<MTLBuffer> eid_buf = [dev newBufferWithBytes:expert_ids.data()
							 length:expert_ids.size() * sizeof(int32_t)
							options:MTLResourceStorageModeShared];
		id<MTLBuffer> ew_buf = [dev newBufferWithBytes:expert_wts.data()
							length:expert_wts.size() * sizeof(float)
						       options:MTLResourceStorageModeShared];
		id<MTLBuffer> act_buf = [dev newBufferWithLength:static_cast<size_t>(n_tokens) *
								 top_k * DFF * sizeof(float)
							 options:MTLResourceStorageModeShared];
		id<MTLBuffer> out_buf =
			[dev newBufferWithLength:static_cast<size_t>(n_tokens) * K * sizeof(float)
					 options:MTLResourceStorageModeShared];
		auto silu = [](float v) { return v / (1.0f + std::exp(-v)); };

		for (int fused = 0; fused < 2; fused++) {
			Fp8HostExpert hg, hu, hd;
			hg.init(K, fused ? (2u * DFF) : DFF, E, PlaneLayout::Tiled2D,
			        PlaneDtype::E8M0, 1u, 32u, false, rng);
			if (!fused)
				hu.init(K, DFF, E, PlaneLayout::Tiled2D, PlaneDtype::E8M0, 1u, 32u,
				        false, rng);
			hd.init(DFF, K, E, PlaneLayout::Tiled2D, PlaneDtype::E8M0, 1u, 32u, false,
			        rng);

			MetalExpertWeight mg = hg.upload_slice(dev, exp_start, exp_end);
			MetalExpertWeight mu = fused ? MetalExpertWeight{}
			                             : hu.upload_slice(dev, exp_start, exp_end);
			MetalExpertWeight md = hd.upload_slice(dev, exp_start, exp_end);
			CHECK(reg.supports_expert_weight(mg) && reg.supports_expert_weight(md) &&
			              (fused || reg.supports_expert_weight(mu)),
			      "E8M0 FP8 experts supported");

			std::memset([act_buf contents], 0, [act_buf length]);
			std::memset([out_buf contents], 0x55, [out_buf length]);
			id<MTLCommandBuffer> cb = [queue commandBuffer];
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			int rc1 = reg.encode_moe_gate_up(enc, x_buf, mg, mu, fused != 0, eid_buf,
			                                 act_buf, n_tokens, top_k, K, DFF,
			                                 exp_start, exp_end);
			int rc2 = reg.encode_moe_down(enc, act_buf, md, eid_buf, ew_buf, out_buf,
			                              n_tokens, top_k, DFF, K, exp_start, exp_end);
			[enc endEncoding];
			[cb commit];
			[cb waitUntilCompleted];
			CHECK(rc1 == 0 && rc2 == 0 &&
			              [cb status] == MTLCommandBufferStatusCompleted,
			      "E8M0 FP8 MoE gate_up + down completed");

			const float *got_act = static_cast<const float *>([act_buf contents]);
			const float *got_out = static_cast<const float *>([out_buf contents]);
			std::vector<float> ref_act(n_tokens * top_k * DFF, 0.0f);
			for (uint32_t tk = 0u; tk < n_tokens * top_k; tk++) {
				const int eid = expert_ids[tk];
				if (eid < static_cast<int>(exp_start) ||
				    eid >= static_cast<int>(exp_end))
					continue;
				const uint32_t t = tk / top_k;
				TensorView g2d{}, u2d{};
				CHECK(slice_weight_expert_2d(hg.tv, static_cast<uint32_t>(eid), 0u,
				                             DFF, g2d) == 0 &&
				              slice_weight_expert_2d(fused ? hg.tv : hu.tv,
				                                     static_cast<uint32_t>(eid),
				                                     fused ? DFF : 0u, DFF,
				                                     u2d) == 0,
				      "slice E8M0 gate/up expert");
				const float *xt = x_host.data() + t * K;
				for (uint32_t r = 0u; r < DFF; r++) {
					const float rv =
						silu(dot_weight_row(g2d.bundle, r, xt, K)) *
						dot_weight_row(u2d.bundle, r, xt, K);
					ref_act[tk * DFF + r] = rv;
					const float diff = std::fabs(got_act[tk * DFF + r] - rv);
					worst_moe_gu = std::max(worst_moe_gu, diff);
					CHECK(diff < 1e-4f, "E8M0 moe_gate_up parity mismatch");
				}
			}
			for (uint32_t t = 0u; t < n_tokens; t++) {
				for (uint32_t r = 0u; r < K; r++) {
					float acc = 0.0f;
					for (uint32_t s = 0u; s < top_k; s++) {
						const uint32_t tk = t * top_k + s;
						const int eid = expert_ids[tk];
						if (eid < static_cast<int>(exp_start) ||
						    eid >= static_cast<int>(exp_end))
							continue;
						TensorView d2d{};
						CHECK(slice_weight_expert_2d(
							      hd.tv, static_cast<uint32_t>(eid), 0u,
							      K, d2d) == 0,
						      "slice E8M0 down expert");
						acc += dot_weight_row(d2d.bundle, r,
						                      ref_act.data() + tk * DFF,
						                      DFF) *
						       expert_wts[tk];
					}
					const float diff = std::fabs(got_out[t * K + r] - acc);
					worst_moe_dn = std::max(worst_moe_dn, diff);
					CHECK(diff < 1e-4f, "E8M0 moe_down parity mismatch");
				}
			}
			mg.release();
			mu.release();
			md.release();
		}

		[x_buf release];
		[eid_buf release];
		[ew_buf release];
		[act_buf release];
		[out_buf release];
	}

	std::printf("[PASS] fp8_e8m0_metal_parity (embed=%.3e, scalar=%.3e, mc_rel=%.3e%s, "
	            "moe_gu=%.3e, moe_dn=%.3e)\n",
	            worst_emb, worst_scalar, worst_mc_rel, have_mpp ? ", mpp=ok" : "", worst_moe_gu,
	            worst_moe_dn);
}

/* -------------------------------------------------------------------------- */
/* End-to-end MetalBackend vs CpuRefBackend synthetic FP8 checkpoint helpers  */
/* -------------------------------------------------------------------------- */

struct SfTensor {
	std::string           name;
	std::string           dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t>  bytes;
};

void write_safetensors_file(const fs::path &path, const std::vector<SfTensor> &tensors)
{
	JsonValue hdr = JsonValue::make_object();
	size_t off = 0u;
	for (const auto &t : tensors) {
		JsonValue entry = JsonValue::make_object();
		entry["dtype"] = t.dtype;
		JsonValue sh = JsonValue::make_array();
		for (uint64_t d : t.shape)
			sh.push_back(static_cast<int64_t>(d));
		entry["shape"] = std::move(sh);
		JsonValue offs = JsonValue::make_array();
		offs.push_back(static_cast<int64_t>(off));
		offs.push_back(static_cast<int64_t>(off + t.bytes.size()));
		entry["data_offsets"] = std::move(offs);
		hdr[t.name] = std::move(entry);
		off += t.bytes.size();
	}
	std::string hstr = json_stringify(hdr);
	while ((hstr.size() % 8u) != 0u)
		hstr.push_back(' ');

	std::ofstream f(path, std::ios::binary);
	uint64_t hlen = hstr.size();
	f.write(reinterpret_cast<const char *>(&hlen), 8);
	f.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
	for (const auto &t : tensors) {
		f.write(reinterpret_cast<const char *>(t.bytes.data()),
			static_cast<std::streamsize>(t.bytes.size()));
	}
}

void write_text(const fs::path &path, const std::string &s)
{
	std::ofstream f(path, std::ios::binary);
	f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

struct TempDir {
	fs::path path;
	explicit TempDir(const std::string &tag)
	{
		path = fs::temp_directory_path() /
		       ("cinder_fp8_metal_test_" + tag + "_" + std::to_string(getpid()));
		fs::remove_all(path);
		fs::create_directories(path);
	}
	~TempDir() { fs::remove_all(path); }
};

void add_float_sf_tensor(std::vector<SfTensor> &ts,
			 const std::string &name,
			 const std::vector<uint64_t> &shape,
			 const std::vector<float> &vals,
			 const std::string &dtype)
{
	SfTensor t;
	t.name  = name;
	t.dtype = dtype;
	t.shape = shape;
	std::vector<float> dummy;
	PlaneDtype dt = (dtype == "F32") ? PlaneDtype::F32
					 : ((dtype == "F16") ? PlaneDtype::F16 : PlaneDtype::BF16);
	t.bytes = encode_scales(vals, dt, dummy);
	ts.push_back(std::move(t));
}

void add_fp8_sf_pair_2d(std::vector<SfTensor> &ts,
			const std::string &stem,
			uint32_t R,
			uint32_t K,
			PlaneLayout layout,
			PlaneDtype sdt,
			uint16_t tr,
			uint16_t tk,
			const std::string &scale_suffix,
			std::vector<uint64_t> scale_shape,
			std::mt19937 &rng)
{
	SfTensor wt;
	wt.name  = stem + ".weight";
	wt.dtype = "F8_E4M3";
	wt.shape = {R, K};
	wt.bytes.resize(static_cast<size_t>(R) * static_cast<size_t>(K));
	for (uint8_t &b : wt.bytes)
		b = random_fp8_byte(rng);
	ts.push_back(std::move(wt));

	std::uniform_real_distribution<float> sdist(0.02f, 0.15f);
	size_t n_sc = 1u;
	if (layout == PlaneLayout::InputVec) {
		n_sc = 1u;
		if (scale_shape.empty())
			scale_shape = {1u};
	} else if (layout == PlaneLayout::OutputVec) {
		n_sc = R;
		if (scale_shape.empty())
			scale_shape = {R, 1u};
	} else {
		const uint64_t sr = (R + tr - 1u) / tr;
		const uint64_t sk = (K + tk - 1u) / tk;
		n_sc = static_cast<size_t>(sr * sk);
		scale_shape = {sr, sk};
	}
	std::vector<float> raw_s(n_sc);
	for (float &v : raw_s) v = sdist(rng);

	std::string dt_str = (sdt == PlaneDtype::F32) ? "F32"
						      : ((sdt == PlaneDtype::F16) ? "F16" : "BF16");
	add_float_sf_tensor(ts, stem + scale_suffix, scale_shape, raw_s, dt_str);
}

void test_e2e_metal_vs_cpu_dense()
{
	/* Synthetic 2-layer dense Qwen3 FP8 checkpoint (including FP8 embed_tokens & lm_head,
	 * plus mixed Tiled2D / OutputVec / InputVec and F32 / BF16 / F16 scales).
	 * Omit global weight_block_size so per-row OutputVec coexists with inferred 32x32 Tiled2D. */
	const uint32_t V = 64u, D = 64u, FF = 96u, NH = 4u, NKV = 2u, HD = 16u, L = 2u;
	TempDir td("e2e_dense");
	std::mt19937 rng(6006u);

	JsonValue qcfg = JsonValue::make_object();
	qcfg["quant_method"]      = "fp8";
	qcfg["fmt"]               = "e4m3";
	qcfg["activation_scheme"] = "dynamic";

	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"]          = "qwen3";
	cfg["vocab_size"]          = static_cast<int64_t>(V);
	cfg["num_hidden_layers"]   = static_cast<int64_t>(L);
	cfg["hidden_size"]         = static_cast<int64_t>(D);
	cfg["intermediate_size"]   = static_cast<int64_t>(FF);
	cfg["num_attention_heads"] = static_cast<int64_t>(NH);
	cfg["num_key_value_heads"] = static_cast<int64_t>(NKV);
	cfg["head_dim"]            = static_cast<int64_t>(HD);
	cfg["rms_norm_eps"]        = 1e-6;
	cfg["rope_theta"]          = 10000.0;
	cfg["tie_word_embeddings"] = false;
	cfg["quantization_config"] = std::move(qcfg);
	write_text(td.path / "config.json", json_stringify(cfg));

	std::vector<SfTensor> ts;
	add_fp8_sf_pair_2d(ts, "model.embed_tokens", V, D,
			   PlaneLayout::Tiled2D, PlaneDtype::F32, 32u, 32u, ".weight_scale_inv", {}, rng);
	add_float_sf_tensor(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f), "BF16");
	add_fp8_sf_pair_2d(ts, "lm_head", V, D,
			   PlaneLayout::Tiled2D, PlaneDtype::BF16, 32u, 32u, ".weight_scale_inv", {}, rng);

	for (uint32_t l = 0u; l < L; l++) {
		std::string p = "model.layers." + std::to_string(l) + ".";
		add_float_sf_tensor(ts, p + "input_layernorm.weight", {D}, std::vector<float>(D, 1.0f), "BF16");
		add_float_sf_tensor(ts, p + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 1.0f), "BF16");
		add_float_sf_tensor(ts, p + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f), "BF16");
		add_float_sf_tensor(ts, p + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f), "BF16");

		PlaneDtype sdt = (l == 0u) ? PlaneDtype::F32 : PlaneDtype::BF16;
		add_fp8_sf_pair_2d(ts, p + "self_attn.q_proj", NH * HD, D,
				   PlaneLayout::Tiled2D, sdt, 32u, 32u, ".weight_scale_inv", {}, rng);
		add_fp8_sf_pair_2d(ts, p + "self_attn.k_proj", NKV * HD, D,
				   PlaneLayout::Tiled2D, sdt, 32u, 32u, ".weight_scale_inv", {}, rng);
		add_fp8_sf_pair_2d(ts, p + "self_attn.v_proj", NKV * HD, D,
				   PlaneLayout::OutputVec, PlaneDtype::F16, 1u, 1u, ".weight_scale", {NKV * HD, 1u}, rng);
		add_fp8_sf_pair_2d(ts, p + "self_attn.o_proj", D, NH * HD,
				   PlaneLayout::InputVec, PlaneDtype::F32, 1u, 1u, ".weight_scale", {1u}, rng);
		add_fp8_sf_pair_2d(ts, p + "mlp.gate_proj", FF, D,
				   PlaneLayout::Tiled2D, sdt, 32u, 32u, ".weight_scale_inv", {}, rng);
		add_fp8_sf_pair_2d(ts, p + "mlp.up_proj", FF, D,
				   PlaneLayout::Tiled2D, PlaneDtype::F16, 32u, 32u, ".weight_scale_inv", {}, rng);
		add_fp8_sf_pair_2d(ts, p + "mlp.down_proj", D, FF,
				   PlaneLayout::Tiled2D, sdt, 32u, 32u, ".weight_scale_inv", {}, rng);
	}
	write_safetensors_file(td.path / "model.safetensors", ts);

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
	ModelConfig mcfg{};
	CHECK(store->parse_model_config(mcfg, &err) == 0, err.c_str());

	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu && mtl, "created CPU and Metal backends");
	CHECK(cpu->load_model(*store, mcfg, 0u, L, true, true) == 0, "cpu load dense FP8");
	CHECK(mtl->load_model(*store, mcfg, 0u, L, true, true) == 0, "metal load dense FP8");
	CHECK(cpu->alloc_state(32u) == 0 && mtl->alloc_state(32u) == 0, "alloc_state dense");

	const int32_t prefill_toks[4] = {1, 7, 13, 29};
	std::vector<float> logits_cpu(V, 0.0f), logits_mtl(V, 0.0f);
	CHECK(cpu->embed_tokens(prefill_toks, 4u) == 0 &&
	      cpu->run_layer_range(0u, L, 0u, 4u) == 0 &&
	      cpu->final_norm_and_lm_head(4u, true, logits_cpu.data()) == 0,
	      "cpu dense prefill");
	CHECK(mtl->embed_tokens(prefill_toks, 4u) == 0 &&
	      mtl->run_layer_range(0u, L, 0u, 4u) == 0 &&
	      mtl->final_norm_and_lm_head(4u, true, logits_mtl.data()) == 0,
	      "metal dense prefill");

	float max_prefill = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(logits_cpu[i]) && std::isfinite(logits_mtl[i]),
		      "dense FP8 prefill logits must be finite");
		max_prefill = std::max(max_prefill, std::fabs(logits_cpu[i] - logits_mtl[i]));
	}
	CHECK(max_prefill < 1e-3f, "dense FP8 Metal vs CPU prefill logit diff < 1e-3");

	const int32_t dec_tok = 5;
	CHECK(cpu->embed_tokens(&dec_tok, 1u) == 0 &&
	      cpu->run_layer_range(0u, L, 4u, 1u) == 0 &&
	      cpu->final_norm_and_lm_head(1u, true, logits_cpu.data()) == 0,
	      "cpu dense decode");
	CHECK(mtl->embed_tokens(&dec_tok, 1u) == 0 &&
	      mtl->run_layer_range(0u, L, 4u, 1u) == 0 &&
	      mtl->final_norm_and_lm_head(1u, true, logits_mtl.data()) == 0,
	      "metal dense decode");

	float max_decode = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(logits_cpu[i]) && std::isfinite(logits_mtl[i]),
		      "dense FP8 decode logits must be finite");
		max_decode = std::max(max_decode, std::fabs(logits_cpu[i] - logits_mtl[i]));
	}
	CHECK(max_decode < 1e-3f, "dense FP8 Metal vs CPU decode logit diff < 1e-3");

	std::printf("[PASS] fp8_metal_e2e_dense_parity (prefill=%.3e, decode=%.3e)\n",
		    max_prefill, max_decode);
}

void test_e2e_metal_vs_cpu_qwen35_moe()
{
	/* Synthetic 1-layer Qwen3.5 MoE FP8 checkpoint:
	 *   - Fused linear_attn.in_proj_qkvz ([SQKV + SINN = 96 + 32 = 128, D]) with tile_r = 64:
	 *     MetalBackend::upload_matrix_split_rows splits at rows_a=96, rows_b=32 ->
	 *     tile_row_phase = 96 % 64 = 32 (end-to-end unaligned phased split!)
	 *   - Stacked per-expert FP8 routed experts (d_ff_exp=48 with tile_r=32/64)
	 *   - Shared FP8 expert + zero-centered NormAddOneF32 norms. */
	const uint32_t V = 64u, D = 64u, NH = 4u, NKV = 2u, HD = 16u;
	const uint32_t SKH = 2u, SVH = 2u, SKD = 16u, SVD = 16u;
	const uint32_t SQKV = 2u * SKH * SKD + SVH * SVD; /* 96 */
	const uint32_t SINN = SVH * SVD;                  /* 32 */
	const uint32_t NE = 4u, NK = 2u, DFF_E = 48u, DFF_S = 48u;

	TempDir td("e2e_q35moe");
	std::mt19937 rng(7007u);

	JsonValue tc = JsonValue::make_object();
	tc["model_type"]                      = "qwen3_5_moe_text";
	tc["vocab_size"]                      = static_cast<int64_t>(V);
	tc["num_hidden_layers"]               = 1;
	tc["hidden_size"]                     = static_cast<int64_t>(D);
	tc["num_attention_heads"]             = static_cast<int64_t>(NH);
	tc["num_key_value_heads"]             = static_cast<int64_t>(NKV);
	tc["head_dim"]                        = static_cast<int64_t>(HD);
	tc["rms_norm_eps"]                    = 1e-6;
	tc["tie_word_embeddings"]             = true;
	tc["full_attention_interval"]         = 4;
	tc["linear_conv_kernel_dim"]          = 4;
	tc["linear_num_key_heads"]            = static_cast<int64_t>(SKH);
	tc["linear_num_value_heads"]          = static_cast<int64_t>(SVH);
	tc["linear_key_head_dim"]             = static_cast<int64_t>(SKD);
	tc["linear_value_head_dim"]           = static_cast<int64_t>(SVD);
	tc["num_experts"]                     = static_cast<int64_t>(NE);
	tc["num_experts_per_tok"]             = static_cast<int64_t>(NK);
	tc["moe_intermediate_size"]           = static_cast<int64_t>(DFF_E);
	tc["shared_expert_intermediate_size"] = static_cast<int64_t>(DFF_S);
	JsonValue lt = JsonValue::make_array();
	lt.push_back("linear_attention");
	tc["layer_types"] = std::move(lt);

	JsonValue wbs = JsonValue::make_array();
	wbs.push_back(64);
	wbs.push_back(64);
	JsonValue qcfg = JsonValue::make_object();
	qcfg["quant_method"]      = "fp8";
	qcfg["fmt"]               = "e4m3";
	qcfg["activation_scheme"] = "dynamic";
	qcfg["weight_block_size"] = std::move(wbs);

	JsonValue root = JsonValue::make_object();
	root["model_type"]          = "qwen3_5_moe";
	root["text_config"]         = std::move(tc);
	root["quantization_config"] = std::move(qcfg);
	write_text(td.path / "config.json", json_stringify(root));

	std::vector<SfTensor> ts;
	std::uniform_real_distribution<float> edist(-0.2f, 0.2f);
	std::vector<float> emb_vals(V * D);
	for (float &v : emb_vals) v = edist(rng);
	add_float_sf_tensor(ts, "language_model.model.embed_tokens.weight", {V, D}, emb_vals, "BF16");
	add_float_sf_tensor(ts, "language_model.model.norm.weight", {D}, std::vector<float>(D, 0.1f), "BF16");

	const std::string p0 = "language_model.model.layers.0.";
	add_float_sf_tensor(ts, p0 + "input_layernorm.weight", {D}, std::vector<float>(D, 0.05f), "BF16");
	add_float_sf_tensor(ts, p0 + "post_attention_layernorm.weight", {D}, std::vector<float>(D, -0.05f), "BF16");

	/* Fused in_proj_qkvz: 96 + 32 = 128 rows, tile_r = 64 -> split at 96 yields phase = 32! */
	add_fp8_sf_pair_2d(ts, p0 + "linear_attn.in_proj_qkvz", SQKV + SINN, D,
			   PlaneLayout::Tiled2D, PlaneDtype::F32, 64u, 64u, ".weight_scale_inv", {}, rng);
	add_fp8_sf_pair_2d(ts, p0 + "linear_attn.in_proj_a", SVH, D,
			   PlaneLayout::InputVec, PlaneDtype::F32, 1u, 1u, ".weight_scale", {1u}, rng);
	add_fp8_sf_pair_2d(ts, p0 + "linear_attn.in_proj_b", SVH, D,
			   PlaneLayout::InputVec, PlaneDtype::F32, 1u, 1u, ".weight_scale", {1u}, rng);
	add_fp8_sf_pair_2d(ts, p0 + "linear_attn.out_proj", D, SINN,
			   PlaneLayout::Tiled2D, PlaneDtype::F16, 64u, 64u, ".weight_scale_inv", {}, rng);
	add_float_sf_tensor(ts, p0 + "linear_attn.conv1d.weight", {SQKV, 4u, 1u},
			    std::vector<float>(SQKV * 4u, 0.1f), "BF16");
	add_float_sf_tensor(ts, p0 + "linear_attn.A_log", {SVH}, std::vector<float>(SVH, -1.0f), "F32");
	add_float_sf_tensor(ts, p0 + "linear_attn.dt_bias", {SVH}, std::vector<float>(SVH, 0.05f), "BF16");
	add_float_sf_tensor(ts, p0 + "linear_attn.norm.weight", {SVD}, std::vector<float>(SVD, 1.0f), "BF16");

	/* Router gate + stacked per-expert FP8 routed experts */
	std::vector<float> gate_w(NE * D);
	for (float &v : gate_w) v = edist(rng);
	add_float_sf_tensor(ts, p0 + "mlp.gate.weight", {NE, D}, gate_w, "BF16");

	for (uint32_t e = 0u; e < NE; e++) {
		std::string ep = p0 + "mlp.experts." + std::to_string(e) + ".";
		add_fp8_sf_pair_2d(ts, ep + "gate_proj", DFF_E, D,
				   PlaneLayout::Tiled2D, PlaneDtype::F32, 64u, 64u, ".weight_scale_inv", {}, rng);
		add_fp8_sf_pair_2d(ts, ep + "up_proj", DFF_E, D,
				   PlaneLayout::Tiled2D, PlaneDtype::BF16, 64u, 64u, ".weight_scale_inv", {}, rng);
		add_fp8_sf_pair_2d(ts, ep + "down_proj", D, DFF_E,
				   PlaneLayout::Tiled2D, PlaneDtype::F16, 64u, 64u, ".weight_scale_inv", {}, rng);
	}

	/* Shared expert: unquantized gate + FP8 projections */
	add_float_sf_tensor(ts, p0 + "mlp.shared_expert_gate.weight", {1u, D},
			    std::vector<float>(D, 0.02f), "BF16");
	add_fp8_sf_pair_2d(ts, p0 + "mlp.shared_expert.gate_proj", DFF_S, D,
			   PlaneLayout::Tiled2D, PlaneDtype::F32, 64u, 64u, ".weight_scale_inv", {}, rng);
	add_fp8_sf_pair_2d(ts, p0 + "mlp.shared_expert.up_proj", DFF_S, D,
			   PlaneLayout::Tiled2D, PlaneDtype::BF16, 64u, 64u, ".weight_scale_inv", {}, rng);
	add_fp8_sf_pair_2d(ts, p0 + "mlp.shared_expert.down_proj", D, DFF_S,
			   PlaneLayout::Tiled2D, PlaneDtype::F32, 64u, 64u, ".weight_scale_inv", {}, rng);

	write_safetensors_file(td.path / "model.safetensors", ts);

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
	ModelConfig mcfg{};
	CHECK(store->parse_model_config(mcfg, &err) == 0, err.c_str());

	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu && mtl, "created CPU and Metal backends");
	CHECK(cpu->load_model(*store, mcfg, 0u, 1u, true, true) == 0, "cpu load qwen35moe FP8");
	CHECK(mtl->load_model(*store, mcfg, 0u, 1u, true, true) == 0, "metal load qwen35moe FP8");
	CHECK(cpu->alloc_state(32u) == 0 && mtl->alloc_state(32u) == 0, "alloc_state qwen35moe");

	const int32_t prefill_toks[4] = {2, 6, 10, 14};
	std::vector<float> logits_cpu(V, 0.0f), logits_mtl(V, 0.0f);
	CHECK(cpu->embed_tokens(prefill_toks, 4u) == 0 &&
	      cpu->run_layer_range(0u, 1u, 0u, 4u) == 0 &&
	      cpu->final_norm_and_lm_head(4u, true, logits_cpu.data()) == 0,
	      "cpu qwen35moe prefill");
	CHECK(mtl->embed_tokens(prefill_toks, 4u) == 0 &&
	      mtl->run_layer_range(0u, 1u, 0u, 4u) == 0 &&
	      mtl->final_norm_and_lm_head(4u, true, logits_mtl.data()) == 0,
	      "metal qwen35moe prefill");

	float max_prefill = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(logits_cpu[i]) && std::isfinite(logits_mtl[i]),
		      "Qwen3.5 MoE FP8 prefill logits must be finite");
		max_prefill = std::max(max_prefill, std::fabs(logits_cpu[i] - logits_mtl[i]));
	}
	CHECK(max_prefill < 1e-3f, "Qwen3.5 MoE FP8 Metal vs CPU prefill logit diff < 1e-3");

	const int32_t dec_tok = 9;
	CHECK(cpu->embed_tokens(&dec_tok, 1u) == 0 &&
	      cpu->run_layer_range(0u, 1u, 4u, 1u) == 0 &&
	      cpu->final_norm_and_lm_head(1u, true, logits_cpu.data()) == 0,
	      "cpu qwen35moe decode");
	CHECK(mtl->embed_tokens(&dec_tok, 1u) == 0 &&
	      mtl->run_layer_range(0u, 1u, 4u, 1u) == 0 &&
	      mtl->final_norm_and_lm_head(1u, true, logits_mtl.data()) == 0,
	      "metal qwen35moe decode");

	float max_decode = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(logits_cpu[i]) && std::isfinite(logits_mtl[i]),
		      "Qwen3.5 MoE FP8 decode logits must be finite");
		max_decode = std::max(max_decode, std::fabs(logits_cpu[i] - logits_mtl[i]));
	}
	CHECK(max_decode < 1e-3f, "Qwen3.5 MoE FP8 Metal vs CPU decode logit diff < 1e-3");

	std::printf("[PASS] fp8_metal_e2e_qwen35_moe_parity (prefill=%.3e, decode=%.3e)\n",
		    max_prefill, max_decode);
}

void test_e2e_metal_vs_cpu_fbgemm_fp8()
{
	/* Synthetic 2-layer dense Qwen3 fbgemm_fp8 checkpoint:
	 * OutputVec F32 per-row .weight_scale ([R, 1] and 1D [R]), activation_scale_ub,
	 * and modules_to_not_convert BF16 passthrough modules. */
	const uint32_t V = 64u, D = 64u, FF = 96u, NH = 4u, NKV = 2u, HD = 16u, L = 2u;
	TempDir td("e2e_fbgemm_fp8");
	std::mt19937 rng(20261215u);

	JsonValue qcfg = JsonValue::make_object();
	qcfg["quant_method"] = "fbgemm_fp8";
	qcfg["activation_scale_ub"] = 1200.0;
	JsonValue skip = JsonValue::make_array();
	skip.push_back("lm_head");
	skip.push_back("model.layers.0.self_attn.o_proj");
	qcfg["modules_to_not_convert"] = std::move(skip);

	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"] = "qwen3";
	cfg["vocab_size"] = static_cast<int64_t>(V);
	cfg["num_hidden_layers"] = static_cast<int64_t>(L);
	cfg["hidden_size"] = static_cast<int64_t>(D);
	cfg["intermediate_size"] = static_cast<int64_t>(FF);
	cfg["num_attention_heads"] = static_cast<int64_t>(NH);
	cfg["num_key_value_heads"] = static_cast<int64_t>(NKV);
	cfg["head_dim"] = static_cast<int64_t>(HD);
	cfg["rms_norm_eps"] = 1e-6;
	cfg["rope_theta"] = 10000.0;
	cfg["tie_word_embeddings"] = false;
	cfg["quantization_config"] = std::move(qcfg);
	write_text(td.path / "config.json", json_stringify(cfg));

	std::uniform_real_distribution<float> fdist(-0.15f, 0.15f);
	auto rand_vec = [&](size_t n) {
		std::vector<float> v(n);
		for (float &x : v)
			x = fdist(rng);
		return v;
	};

	std::vector<SfTensor> ts;
	add_float_sf_tensor(ts, "model.embed_tokens.weight", {V, D}, rand_vec(V * D), "BF16");
	add_float_sf_tensor(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f), "BF16");
	add_float_sf_tensor(ts, "lm_head.weight", {V, D}, rand_vec(V * D), "BF16");

	for (uint32_t l = 0u; l < L; l++) {
		std::string p = "model.layers." + std::to_string(l) + ".";
		add_float_sf_tensor(ts, p + "input_layernorm.weight", {D},
		                    std::vector<float>(D, 1.0f), "BF16");
		add_float_sf_tensor(ts, p + "post_attention_layernorm.weight", {D},
		                    std::vector<float>(D, 1.0f), "BF16");
		add_float_sf_tensor(ts, p + "self_attn.q_norm.weight", {HD},
		                    std::vector<float>(HD, 1.0f), "BF16");
		add_float_sf_tensor(ts, p + "self_attn.k_norm.weight", {HD},
		                    std::vector<float>(HD, 1.0f), "BF16");

		add_fp8_sf_pair_2d(ts, p + "self_attn.q_proj", NH * HD, D, PlaneLayout::OutputVec,
		                   PlaneDtype::F32, 1u, 1u, ".weight_scale", {NH * HD, 1u}, rng);
		add_fp8_sf_pair_2d(ts, p + "self_attn.k_proj", NKV * HD, D, PlaneLayout::OutputVec,
		                   PlaneDtype::F32, 1u, 1u, ".weight_scale", {NKV * HD}, rng);
		add_fp8_sf_pair_2d(ts, p + "self_attn.v_proj", NKV * HD, D, PlaneLayout::OutputVec,
		                   PlaneDtype::F32, 1u, 1u, ".weight_scale", {NKV * HD, 1u}, rng);
		if (l == 0u) {
			add_float_sf_tensor(ts, p + "self_attn.o_proj.weight", {D, NH * HD},
			                    rand_vec(D * NH * HD), "BF16");
		} else {
			add_fp8_sf_pair_2d(ts, p + "self_attn.o_proj", D, NH * HD,
			                   PlaneLayout::OutputVec, PlaneDtype::F32, 1u, 1u,
			                   ".weight_scale", {D, 1u}, rng);
		}
		add_fp8_sf_pair_2d(ts, p + "mlp.gate_proj", FF, D, PlaneLayout::OutputVec,
		                   PlaneDtype::F32, 1u, 1u, ".weight_scale", {FF, 1u}, rng);
		add_fp8_sf_pair_2d(ts, p + "mlp.up_proj", FF, D, PlaneLayout::OutputVec,
		                   PlaneDtype::F32, 1u, 1u, ".weight_scale", {FF}, rng);
		add_fp8_sf_pair_2d(ts, p + "mlp.down_proj", D, FF, PlaneLayout::OutputVec,
		                   PlaneDtype::F32, 1u, 1u, ".weight_scale", {D, 1u}, rng);
	}

	write_safetensors_file(td.path / "model.safetensors", ts);

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
	ModelConfig mcfg{};
	CHECK(store->parse_model_config(mcfg, &err) == 0, err.c_str());

	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu && mtl, "created CPU and Metal backends for fbgemm_fp8");
	CHECK(cpu->load_model(*store, mcfg, 0u, L, true, true) == 0, "cpu load fbgemm_fp8");
	CHECK(mtl->load_model(*store, mcfg, 0u, L, true, true) == 0, "metal load fbgemm_fp8");
	CHECK(cpu->alloc_state(32u) == 0 && mtl->alloc_state(32u) == 0, "alloc_state fbgemm_fp8");

	const int32_t prefill_toks[4] = {1, 7, 15, 29};
	std::vector<float> logits_cpu(V, 0.0f), logits_mtl(V, 0.0f);
	CHECK(cpu->embed_tokens(prefill_toks, 4u) == 0 &&
	              cpu->run_layer_range(0u, L, 0u, 4u) == 0 &&
	              cpu->final_norm_and_lm_head(4u, true, logits_cpu.data()) == 0,
	      "cpu fbgemm_fp8 prefill");
	CHECK(mtl->embed_tokens(prefill_toks, 4u) == 0 &&
	              mtl->run_layer_range(0u, L, 0u, 4u) == 0 &&
	              mtl->final_norm_and_lm_head(4u, true, logits_mtl.data()) == 0,
	      "metal fbgemm_fp8 prefill");

	float max_prefill = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(logits_cpu[i]) && std::isfinite(logits_mtl[i]),
		      "fbgemm_fp8 prefill logits must be finite");
		max_prefill = std::max(max_prefill, std::fabs(logits_cpu[i] - logits_mtl[i]));
	}
	CHECK(max_prefill < 1e-3f, "fbgemm_fp8 Metal vs CPU prefill logit diff < 1e-3");

	const int32_t dec_tok = 11;
	CHECK(cpu->embed_tokens(&dec_tok, 1u) == 0 && cpu->run_layer_range(0u, L, 4u, 1u) == 0 &&
	              cpu->final_norm_and_lm_head(1u, true, logits_cpu.data()) == 0,
	      "cpu fbgemm_fp8 decode");
	CHECK(mtl->embed_tokens(&dec_tok, 1u) == 0 && mtl->run_layer_range(0u, L, 4u, 1u) == 0 &&
	              mtl->final_norm_and_lm_head(1u, true, logits_mtl.data()) == 0,
	      "metal fbgemm_fp8 decode");

	float max_decode = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(logits_cpu[i]) && std::isfinite(logits_mtl[i]),
		      "fbgemm_fp8 decode logits must be finite");
		max_decode = std::max(max_decode, std::fabs(logits_cpu[i] - logits_mtl[i]));
	}
	CHECK(max_decode < 1e-3f, "fbgemm_fp8 Metal vs CPU decode logit diff < 1e-3");

	std::printf("[PASS] fbgemm_fp8_metal_e2e_parity (prefill=%.3e, decode=%.3e)\n", max_prefill,
	            max_decode);
}

} /* namespace */

int main()
{
	@autoreleasepool {
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		if (dev == nil) {
			std::fprintf(stderr, "test_engine_fp8_metal: no Metal device available\n");
			return 1;
		}
		id<MTLCommandQueue> queue = [dev newCommandQueue];
		id<MTLLibrary> lib = load_test_metal_library(dev);
		if (queue == nil || lib == nil) {
			if (lib != nil) [lib release];
			if (queue != nil) [queue release];
			[dev release];
			return 1;
		}
		id<MTLLibrary> lib4 = load_metal4_library(dev);
		const bool have_mpp = (lib4 != nil);

		test_registry_and_validation(dev, lib);

		MetalQuantRegistry reg, reg_no_mpp;
		if (reg.init_pipelines(dev, lib, lib4) != 0 ||
		    reg_no_mpp.init_pipelines(dev, lib) != 0) {
			std::fprintf(stderr, "test_engine_fp8_metal: init_pipelines failed\n");
			g_fails++;
		} else {
			test_embed_parity(dev, queue, reg);
			test_matmul_gemv_gemm_parity(dev, queue, reg);
			test_unaligned_split_row_parity(dev, queue, reg);
			test_moe_kernels_parity(dev, queue, reg);
			test_fp8_e8m0_metal_parity(dev, queue, reg, reg_no_mpp, have_mpp);
		}

		test_e2e_metal_vs_cpu_dense();
		test_e2e_metal_vs_cpu_qwen35_moe();
		test_e2e_metal_vs_cpu_fbgemm_fp8();

		if (lib4 != nil)
			[lib4 release];
		[lib release];
		[queue release];
		[dev release];
	}

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_fp8_metal: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_engine_fp8_metal: ALL TESTS PASSED\n");
	return 0;
}
