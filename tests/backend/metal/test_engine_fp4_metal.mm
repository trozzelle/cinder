/*
 * Cinder: tests/test_engine_fp4_metal.mm
 *
 * Live Apple Silicon Metal 3.1 / Metal 4 parity and validation tests for
 * WeightFormat::Fp4 (ModelOpt/HF NVFP4 block-16 F8E4M3 * optional F32
 * weight_scale_2 / validated input_scale, and OCP MXFP4 block-32 U8 E8M0):
 *   1. Exhaustive device-side bit-exactness probes of the MSL scalar decoders
 *      (all 16 E2M1 nibbles, all 256 FP8 E4M3FN bytes, all 256 E8M0 bytes).
 *   2. MetalQuantRegistry registration, bundle/weight validation, -ENOTSUP
 *      embedding and Metal 4 MPP guards, and init_pipelines partial-failure rollback.
 *   3. Dense matmul parity vs CPU oracle across NVFP4 (2/3/4-plane, including odd
 *      multiple-of-16 K tails) and MXFP4 for GEMV (n=1), scalar GEMM (n=5,7,16),
 *      Metal 3.1 MMA (n=8,32,65), Metal 4 MPP (n=8,64,129), and Auto, with/without
 *      bias, non-zero x_byte_offset, and sentinel tail guards.
 *   4. Unaligned split-row slice parity (weight_plane_row_slice_span) across NVFP4
 *      and MXFP4 under GEMV, Scalar, MMA, and MPP.
 *   5. MoE decode (separate heterogeneous NVFP4+MXFP4, fused gate_up, shared &
 *      per-expert global scales, partial exp_start/exp_end, remote-only tokens) and
 *      token-grouped MoE prefill (MMA + MPP, multi-tile experts, separate + fused).
 *   6. End-to-end MetalBackend vs CpuRefBackend forward-pass parity (prefill +
 *      decode) on synthetic dense Qwen3 and Qwen3.5 MoE (linear + full attention,
 *      fused in_proj_qkvz split, routed + shared experts) checkpoints for both
 *      NVFP4 and MXFP4 under Scalar, Wmma, Mpp, and Auto.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <mach-o/dyld.h>

#include "backend/common/backend.h"
#include "quant/ggml_dequant.h"
#include "base/json.h"
#include "shared/metal_params.h"
#include "backend/metal/quant/metal_quant_fp4.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "core/moe_grouping.h"
#include "quant/quant_format.h"
#include "quant/quant_fp4.h"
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

constexpr uint32_t kSentinelBits = 0x7FC0BEEFu;
constexpr uint32_t kSentinelTail = 64u;

/* Numerical tolerances: pure-FP32 scalar/GEMV vs half-staged MMA/MPP matrix-core paths. */
constexpr double kScalarMaxAbs  = 1e-4;
constexpr double kScalarRelL2   = 1e-5;
constexpr double kMcRelL2       = 2e-3;
constexpr double kMcAtol        = 2e-2;
constexpr double kMcRtol        = 1e-2;

void fill_sentinel(id<MTLBuffer> buf)
{
	uint32_t *p = static_cast<uint32_t *>([buf contents]);
	const size_t n = static_cast<size_t>([buf length]) / sizeof(uint32_t);
	for (size_t i = 0u; i < n; i++)
		p[i] = kSentinelBits;
}

bool is_sentinel(float f)
{
	uint32_t u = 0u;
	std::memcpy(&u, &f, sizeof(u));
	return u == kSentinelBits;
}

bool written_exactly(id<MTLBuffer> buf, size_t n)
{
	const float *p = static_cast<const float *>([buf contents]);
	const size_t total = static_cast<size_t>([buf length]) / sizeof(float);
	for (size_t i = 0u; i < n; i++) {
		if (!std::isfinite(p[i]) || is_sentinel(p[i]))
			return false;
	}
	for (size_t i = n; i < total; i++) {
		if (!is_sentinel(p[i]))
			return false;
	}
	return true;
}

struct Err {
	double max_abs     = 0.0;
	double rel_l2      = 0.0;
	bool   mc_elem_ok  = true;
	bool   finite      = true;
};

Err compare(const float *got, const float *ref, size_t n)
{
	Err e;
	double num = 0.0, den = 0.0;
	for (size_t i = 0u; i < n; i++) {
		if (!std::isfinite(got[i])) {
			e.finite = false;
			continue;
		}
		const double r = static_cast<double>(ref[i]);
		const double d = static_cast<double>(got[i]) - r;
		const double d_abs = std::fabs(d);
		const double r_abs = std::fabs(r);
		e.max_abs = std::max(e.max_abs, d_abs);
		if (d_abs > kMcAtol + kMcRtol * r_abs)
			e.mc_elem_ok = false;
		num += d * d;
		den += r * r;
	}
	e.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
	return e;
}

bool within(const Err &e, bool matrix_core)
{
	if (!e.finite)
		return false;
	return matrix_core ? (e.rel_l2 <= kMcRelL2 && e.mc_elem_ok)
			   : (e.max_abs <= kScalarMaxAbs && e.rel_l2 <= kScalarRelL2);
}

template <typename F>
bool gpu_run(id<MTLCommandQueue> queue, F &&encode, int *rc_out = nullptr)
{
	id<MTLCommandBuffer> cb = [queue commandBuffer];
	id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
	const int rc = encode(enc);
	[enc endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	if (rc_out)
		*rc_out = rc;
	return rc == 0 && [cb status] == MTLCommandBufferStatusCompleted;
}

id<MTLBuffer> new_buf(id<MTLDevice> dev, const void *data, size_t bytes)
{
	return data ? [dev newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared]
		    : [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}

float silu_ref(float v)
{
	return static_cast<float>(static_cast<double>(v) / (1.0 + std::exp(-static_cast<double>(v))));
}

/* Random modest positive finite FP8 E4M3FN scale (range ~0.015625 .. 1.875). */
uint8_t random_nvfp4_scale(std::mt19937 &rng)
{
	std::uniform_int_distribution<uint32_t> dist(0x08u, 0x3Fu);
	return static_cast<uint8_t>(dist(rng));
}

/* Random modest E8M0 scale exponent (range 2^-7 .. 2^-2 -> exponents 120..125). */
uint8_t random_mxfp4_scale(std::mt19937 &rng)
{
	std::uniform_int_distribution<uint32_t> dist(120u, 125u);
	return static_cast<uint8_t>(dist(rng));
}

uint8_t random_fp4_byte(std::mt19937 &rng)
{
	std::uniform_int_distribution<uint32_t> dist(0u, 255u);
	return static_cast<uint8_t>(dist(rng));
}

std::vector<uint8_t> encode_f32(const std::vector<float> &vals)
{
	std::vector<uint8_t> out(vals.size() * sizeof(float));
	if (!out.empty())
		std::memcpy(out.data(), vals.data(), out.size());
	return out;
}

std::vector<uint8_t> encode_bf16(const std::vector<float> &vals)
{
	std::vector<uint8_t> out(vals.size() * 2u);
	for (size_t i = 0u; i < vals.size(); i++) {
		uint16_t h = f32_to_bf16(vals[i]);
		std::memcpy(out.data() + i * 2u, &h, 2u);
	}
	return out;
}

/* -------------------------------------------------------------------------- */
/* Metal libraries & probes                                                   */
/* -------------------------------------------------------------------------- */

const char *const kProbeSource = R"MSL(

kernel void fp4_probe_e2m1(device uint *out [[buffer(0)]],
			   uint gid [[thread_position_in_grid]])
{
	out[gid] = as_type<uint>(fp4_e2m1_decode(gid));
}

kernel void fp4_probe_f8e4m3(device uint *out [[buffer(0)]],
			     uint gid [[thread_position_in_grid]])
{
	out[gid] = as_type<uint>(fp4_f8e4m3_to_f32(uchar(gid)));
}

kernel void fp4_probe_e8m0(device uint *out [[buffer(0)]],
			   uint gid [[thread_position_in_grid]])
{
	out[gid] = as_type<uint>(fp4_e8m0_to_f32(uchar(gid)));
}
)MSL";

id<MTLLibrary> compile_metal31_library(id<MTLDevice> dev)
{
	NSString *src = [[NSString alloc] initWithBytes:kEmbeddedMetalOpsSource
						 length:sizeof(kEmbeddedMetalOpsSource) - 1u
					       encoding:NSUTF8StringEncoding];
	NSString *full = [src stringByAppendingString:[NSString stringWithUTF8String:kProbeSource]];
	[src release];
	NSError *err = nil;
	id<MTLLibrary> lib = [dev newLibraryWithSource:full options:nil error:&err];
	if (lib == nil) {
		const char *desc = err != nil ? [[err localizedDescription] UTF8String] : "unknown error";
		std::fprintf(stderr, "Metal 3.1 library compile failed: %s\n", desc);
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
		std::fprintf(stderr, "Metal 4 library '%s' failed to load: %s\n", path.c_str(),
			     err != nil ? [[err localizedDescription] UTF8String] : "unknown error");
	}
	return nil;
}

/* -------------------------------------------------------------------------- */
/* Host FP4 fixtures                                                          */
/* -------------------------------------------------------------------------- */

struct Fp4HostMatrix {
	uint32_t             K = 0u;
	uint32_t             R = 0u;
	bool                 is_mxfp4 = false;
	bool                 has_global = false;
	bool                 has_input = false;
	PlaneLayout          scalar_layout = PlaneLayout::InputVec;
	std::vector<uint8_t> w_bytes;
	std::vector<uint8_t> s_bytes;
	std::vector<uint8_t> g_bytes;
	std::vector<uint8_t> i_bytes;
	float                gscale = 1.0f;
	float                iscale = 1.0f;
	TensorView           tv{};

	void init(uint32_t in_k, uint32_t out_r, bool mxfp4,
		  bool with_global, bool with_input,
		  PlaneLayout sc_layout, std::mt19937 &rng,
		  float gscale_hi = 0.6f)
	{
		K             = in_k;
		R             = out_r;
		is_mxfp4      = mxfp4;
		has_global    = !mxfp4 && with_global;
		has_input     = !mxfp4 && with_input;
		scalar_layout = sc_layout;

		const uint32_t gs   = mxfp4 ? kFp4Mxfp4GroupSize : kFp4Nvfp4GroupSize;
		const uint32_t w_rb = K / 2u;
		const uint32_t s_rb = K / gs;

		w_bytes.resize(static_cast<size_t>(R) * w_rb);
		for (uint8_t &b : w_bytes) b = random_fp4_byte(rng);
		s_bytes.resize(static_cast<size_t>(R) * s_rb);
		for (uint8_t &b : s_bytes)
			b = mxfp4 ? random_mxfp4_scale(rng) : random_nvfp4_scale(rng);

		std::uniform_real_distribution<float> fdist(0.08f, gscale_hi);
		gscale = has_global ? fdist(rng) : 1.0f;
		iscale = has_input  ? fdist(rng) : 1.0f;
		g_bytes = encode_f32({gscale});
		i_bytes = encode_f32({iscale});

		uint32_t flags = 0u;
		if (is_mxfp4)   flags |= kFp4FlagMxfp4;
		if (has_global) flags |= kFp4FlagHasGlobalScale;
		if (has_input)  flags |= kFp4FlagHasInputScale;

		tv = TensorView{};
		tv.name        = "test.fp4.mat";
		tv.format      = WeightFormat::Fp4;
		tv.type        = GgmlType::Unknown;
		tv.ndims       = 2u;
		tv.dims[0]     = K;
		tv.dims[1]     = R;
		tv.dims[2]     = 1u;
		tv.dims[3]     = 1u;
		tv.data        = w_bytes.data();
		tv.nbytes      = w_bytes.size();

		tv.bundle.format       = WeightFormat::Fp4;
		tv.bundle.ggml_type    = GgmlType::Unknown;
		tv.bundle.n_planes     = fp4_expected_n_planes(flags);
		tv.bundle.bits         = 4u;
		tv.bundle.group_size   = gs;
		tv.bundle.format_flags = flags;
		tv.bundle.materialized = true;

		tv.bundle.planes[0] = WeightPlane{
			w_bytes.data(), w_bytes.size(), w_rb, static_cast<uint64_t>(w_bytes.size()),
			PlaneDtype::U8, PlaneLayout::RowMajor, 1u, 1u, 0u
		};
		tv.bundle.planes[1] = WeightPlane{
			s_bytes.data(), s_bytes.size(), s_rb, static_cast<uint64_t>(s_bytes.size()),
			is_mxfp4 ? PlaneDtype::U8 : PlaneDtype::F8E4M3,
			PlaneLayout::Tiled2D, 1u, static_cast<uint16_t>(gs), 0u
		};
		if (has_global) {
			tv.bundle.planes[fp4_global_scale_plane(flags)] = WeightPlane{
				g_bytes.data(), g_bytes.size(), 4u, 0u,
				PlaneDtype::F32, sc_layout, 1u, 1u, 0u
			};
		}
		if (has_input) {
			tv.bundle.planes[fp4_input_scale_plane(flags)] = WeightPlane{
				i_bytes.data(), i_bytes.size(), 4u, 0u,
				PlaneDtype::F32, sc_layout, 1u, 1u, 0u
			};
		}
	}

	MetalWeight upload(id<MTLDevice> dev) const
	{
		MetalWeight mw{};
		mw.format       = tv.bundle.format;
		mw.type         = GgmlType::Unknown;
		mw.n_planes     = tv.bundle.n_planes;
		mw.bits         = tv.bundle.bits;
		mw.group_size   = tv.bundle.group_size;
		mw.format_flags = tv.bundle.format_flags;
		mw.K            = K;
		mw.R            = R;
		for (uint32_t p = 0u; p < tv.bundle.n_planes; p++) {
			const WeightPlane &pl = tv.bundle.planes[p];
			mw.bufs[p]           = new_buf(dev, pl.data, pl.nbytes);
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

struct Fp4HostExpert {
	uint32_t             K = 0u;
	uint32_t             R = 0u;
	uint32_t             E = 0u;
	bool                 is_mxfp4 = false;
	bool                 has_global = false;
	bool                 has_input = false;
	bool                 shared_scalars = false;
	std::vector<uint8_t> w_bytes;
	std::vector<uint8_t> s_bytes;
	std::vector<uint8_t> g_bytes;
	std::vector<uint8_t> i_bytes;
	std::vector<float>   gscales;
	std::vector<float>   iscales;
	TensorView           tv{};

	void init(uint32_t in_k, uint32_t out_r, uint32_t n_exp, bool mxfp4,
		  bool with_global, bool with_input, bool shared,
		  PlaneLayout sc_layout, std::mt19937 &rng)
	{
		K              = in_k;
		R              = out_r;
		E              = n_exp;
		is_mxfp4       = mxfp4;
		has_global     = !mxfp4 && with_global;
		has_input      = !mxfp4 && with_input;
		shared_scalars = shared;

		const uint32_t gs   = mxfp4 ? kFp4Mxfp4GroupSize : kFp4Nvfp4GroupSize;
		const uint32_t w_rb = K / 2u;
		const uint32_t s_rb = K / gs;

		w_bytes.resize(static_cast<size_t>(E) * R * w_rb);
		for (uint8_t &b : w_bytes) b = random_fp4_byte(rng);
		s_bytes.resize(static_cast<size_t>(E) * R * s_rb);
		for (uint8_t &b : s_bytes)
			b = mxfp4 ? random_mxfp4_scale(rng) : random_nvfp4_scale(rng);

		std::uniform_real_distribution<float> fdist(0.08f, 0.55f);
		const size_t n_sc = shared ? 1u : static_cast<size_t>(E);
		gscales.resize(n_sc);
		iscales.resize(n_sc);
		const float inv_sqrt_k = 1.0f / std::sqrt(static_cast<float>(K));
		for (size_t i = 0u; i < n_sc; i++) {
			gscales[i] = has_global ? (fdist(rng) * inv_sqrt_k) : 1.0f;
			iscales[i] = has_input  ? fdist(rng) : 1.0f;
		}
		g_bytes = encode_f32(gscales);
		i_bytes = encode_f32(iscales);

		uint32_t flags = 0u;
		if (is_mxfp4)   flags |= kFp4FlagMxfp4;
		if (has_global) flags |= kFp4FlagHasGlobalScale;
		if (has_input)  flags |= kFp4FlagHasInputScale;

		tv = TensorView{};
		tv.name        = "test.fp4.exp";
		tv.format      = WeightFormat::Fp4;
		tv.type        = GgmlType::Unknown;
		tv.ndims       = 3u;
		tv.dims[0]     = K;
		tv.dims[1]     = R;
		tv.dims[2]     = E;
		tv.dims[3]     = 1u;
		tv.data        = w_bytes.data();
		tv.nbytes      = w_bytes.size();

		tv.bundle.format       = WeightFormat::Fp4;
		tv.bundle.ggml_type    = GgmlType::Unknown;
		tv.bundle.n_planes     = fp4_expected_n_planes(flags);
		tv.bundle.bits         = 4u;
		tv.bundle.group_size   = gs;
		tv.bundle.format_flags = flags;
		tv.bundle.materialized = true;

		tv.bundle.planes[0] = WeightPlane{
			w_bytes.data(), w_bytes.size(), w_rb, static_cast<uint64_t>(R) * w_rb,
			PlaneDtype::U8, PlaneLayout::RowMajor, 1u, 1u, 0u
		};
		tv.bundle.planes[1] = WeightPlane{
			s_bytes.data(), s_bytes.size(), s_rb, static_cast<uint64_t>(R) * s_rb,
			is_mxfp4 ? PlaneDtype::U8 : PlaneDtype::F8E4M3,
			PlaneLayout::Tiled2D, 1u, static_cast<uint16_t>(gs), 0u
		};
		const uint64_t sc_stride = shared ? 0u : sizeof(float);
		if (has_global) {
			tv.bundle.planes[fp4_global_scale_plane(flags)] = WeightPlane{
				g_bytes.data(), g_bytes.size(), 4u, sc_stride,
				PlaneDtype::F32, sc_layout, 1u, 1u, 0u
			};
		}
		if (has_input) {
			tv.bundle.planes[fp4_input_scale_plane(flags)] = WeightPlane{
				i_bytes.data(), i_bytes.size(), 4u, sc_stride,
				PlaneDtype::F32, sc_layout, 1u, 1u, 0u
			};
		}
	}

	MetalExpertWeight upload_slice(id<MTLDevice> dev, uint32_t exp_start, uint32_t exp_end) const
	{
		MetalExpertWeight mw{};
		const uint32_t n_local = exp_end - exp_start;
		mw.format       = tv.bundle.format;
		mw.type         = GgmlType::Unknown;
		mw.n_planes     = tv.bundle.n_planes;
		mw.bits         = tv.bundle.bits;
		mw.group_size   = tv.bundle.group_size;
		mw.format_flags = tv.bundle.format_flags;
		mw.K            = K;
		mw.R            = R;
		mw.n_experts    = n_local;
		for (uint32_t p = 0u; p < tv.bundle.n_planes; p++) {
			const WeightPlane &pl = tv.bundle.planes[p];
			uint64_t stride = 0u;
			size_t off = 0u, len = 0u;
			if (weight_plane_expert_slice_span(pl, R, exp_start, n_local, stride, off, len) != 0) {
				mw.release();
				return mw;
			}
			if (n_local > 0u)
				mw.bufs[p] = new_buf(dev, pl.data + off, len);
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

/* -------------------------------------------------------------------------- */
/* 1. Exhaustive device decoder probes                                        */
/* -------------------------------------------------------------------------- */

id<MTLComputePipelineState> make_probe_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char *name)
{
	id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
	if (fn == nil)
		return nil;
	NSError *err = nil;
	id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
	[fn release];
	return pso;
}

void test_device_decoder_probes(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib)
{
	auto run_probe = [&](const char *fn_name, uint32_t count, std::vector<uint32_t> &out) -> bool {
		id<MTLComputePipelineState> pso = make_probe_pso(dev, lib, fn_name);
		if (pso == nil)
			return false;
		id<MTLBuffer> buf = new_buf(dev, nullptr, static_cast<size_t>(count) * sizeof(uint32_t));
		std::memset([buf contents], 0, [buf length]);
		const bool ok = gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
			[enc setComputePipelineState:pso];
			[enc setBuffer:buf offset:0 atIndex:0];
			const NSUInteger tg = std::min<NSUInteger>(count, [pso maxTotalThreadsPerThreadgroup]);
			[enc dispatchThreads:MTLSizeMake(count, 1u, 1u)
			    threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
			return 0;
		});
		out.resize(count);
		if (ok)
			std::memcpy(out.data(), [buf contents], static_cast<size_t>(count) * sizeof(uint32_t));
		[buf release];
		[pso release];
		return ok;
	};

	std::vector<uint32_t> got;
	CHECK(run_probe("fp4_probe_e2m1", 16u, got), "fp4_probe_e2m1 executed");
	for (uint32_t i = 0u; i < 16u; i++) {
		const float ref = fp4_e2m1_decode(static_cast<uint8_t>(i));
		uint32_t ref_bits = 0u;
		std::memcpy(&ref_bits, &ref, sizeof(ref_bits));
		CHECK(got[i] == ref_bits, "fp4_e2m1_decode bit-exact match");
	}

	CHECK(run_probe("fp4_probe_f8e4m3", 256u, got), "fp4_probe_f8e4m3 executed");
	for (uint32_t b = 0u; b < 256u; b++) {
		const float ref = fp4_f8e4m3_to_f32(static_cast<uint8_t>(b));
		uint32_t ref_bits = 0u;
		std::memcpy(&ref_bits, &ref, sizeof(ref_bits));
		CHECK(got[b] == ref_bits, "fp4_f8e4m3_to_f32 bit-exact match");
	}

	CHECK(run_probe("fp4_probe_e8m0", 256u, got), "fp4_probe_e8m0 executed");
	for (uint32_t e = 0u; e < 256u; e++) {
		const float ref = fp4_e8m0_to_f32(static_cast<uint8_t>(e));
		uint32_t ref_bits = 0u;
		std::memcpy(&ref_bits, &ref, sizeof(ref_bits));
		CHECK(got[e] == ref_bits, "fp4_e8m0_to_f32 bit-exact match");
	}

	std::printf("[PASS] fp4_metal_device_decoder_probes (16 E2M1 + 256 E4M3FN + 256 E8M0: 0 mismatches)\n");
}

/* -------------------------------------------------------------------------- */
/* 2. Registry, validation, and rollback                                      */
/* -------------------------------------------------------------------------- */

void test_registry_and_validation(id<MTLDevice> dev,
				  id<MTLCommandQueue> queue,
				  id<MTLLibrary> lib31,
				  id<MTLLibrary> lib4,
				  MetalQuantRegistry &reg,
				  MetalQuantRegistry &reg_no_mpp)
{
	const MetalQuantOps *ops = reg.find_ops(WeightFormat::Fp4);
	CHECK(ops != nullptr && ops->name != nullptr && std::strcmp(ops->name, "fp4") == 0,
	      "Fp4 registered in MetalQuantRegistry");
	CHECK(reg.supports_grouped_moe(WeightFormat::Fp4), "FP4 provides grouped MoE kernels");
	CHECK(reg.has_metal4_mpp() == (lib4 != nil), "registry reports Metal 4 companion state");
	CHECK(!reg_no_mpp.has_metal4_mpp(), "registry without Metal 4 library has no MPP");

	std::mt19937 rng(9101u);
	Fp4HostMatrix nv4, mx4;
	nv4.init(80u, 33u, false, true, true, PlaneLayout::InputVec, rng);
	mx4.init(96u, 33u, true, false, false, PlaneLayout::InputVec, rng);

	CHECK(reg.validate_bundle(nv4.tv.bundle, 80u, 33u, false) == 0, "valid 4-plane NVFP4 bundle");
	CHECK(reg.validate_bundle(mx4.tv.bundle, 96u, 33u, false) == 0, "valid 2-plane MXFP4 bundle");
	CHECK(reg.validate_bundle(nv4.tv.bundle, 72u, 33u, false) == -EINVAL, "NVFP4 K % 16 != 0 rejected");
	CHECK(reg.validate_bundle(mx4.tv.bundle, 80u, 33u, false) == -EINVAL, "MXFP4 K % 32 != 0 rejected");

	MetalWeight mn = nv4.upload(dev);
	MetalWeight mm = mx4.upload(dev);
	CHECK(reg.supports_weight(mn) && reg.supports_weight(mm), "valid FP4 MetalWeights supported");
	{
		MetalWeight bad = mn;
		bad.group_size = 32u;
		CHECK(!reg.supports_weight(bad), "NVFP4 wrong group_size rejected");
		bad = mn;
		bad.tile_row_phase[1] = 1u;
		CHECK(!reg.supports_weight(bad), "non-zero tile_row_phase rejected");
		bad = mn;
		bad.format_flags |= 0x80u;
		CHECK(!reg.supports_weight(bad), "unknown format_flags rejected");
		bad = mm;
		bad.format_flags |= kFp4FlagHasGlobalScale;
		CHECK(!reg.supports_weight(bad), "MXFP4 with global scale flag rejected");
		bad = mn;
		bad.bufs[2] = nil;
		CHECK(!reg.supports_weight(bad), "missing global scale buffer rejected");
	}
	{
		id<MTLBuffer> tiny = new_buf(dev, nullptr, 2u);
		MetalWeight bad = mn;
		bad.bufs[2] = tiny;
		CHECK(!reg.supports_weight(bad), "short global scale buffer rejected");
		[tiny release];
	}

	Fp4HostExpert he_nv, he_mx;
	he_nv.init(64u, 48u, 3u, false, true, true, false, PlaneLayout::InputVec, rng);
	he_mx.init(64u, 48u, 3u, true, false, false, false, PlaneLayout::InputVec, rng);
	MetalExpertWeight me_empty = he_nv.upload_slice(dev, 0u, 0u);
	CHECK(me_empty.n_experts == 0u && reg.supports_expert_weight(me_empty),
	      "empty FP4 expert slice metadata supported");
	me_empty.release();

	MetalExpertWeight me_nv = he_nv.upload_slice(dev, 0u, 3u);
	MetalExpertWeight me_mx = he_mx.upload_slice(dev, 0u, 3u);
	CHECK(reg.supports_expert_weight(me_nv) && reg.supports_expert_weight(me_mx),
	      "valid FP4 MetalExpertWeights supported");
	{
		MetalExpertWeight bad = me_nv;
		bad.expert_stride[0] = 16u;
		CHECK(!reg.supports_expert_weight(bad), "under-sized weight expert_stride rejected");
		bad = me_nv;
		bad.expert_stride[2] = 8u;
		CHECK(!reg.supports_expert_weight(bad), "invalid global scale expert_stride rejected");
		bad = me_nv;
		bad.n_experts = 4u;
		CHECK(!reg.supports_expert_weight(bad), "n_experts exceeding buffer length rejected");
	}

	/* encode_embed argument & bounds validation */
	{
		const int32_t tok = 0;
		id<MTLBuffer> out = new_buf(dev, nullptr, 80u * sizeof(float));
		id<MTLBuffer> tb = new_buf(dev, &tok, sizeof(int32_t));
		CHECK(reg.encode_embed(nil, mn, &tok, nil, out, 1u, 80u) == -EINVAL,
		      "FP4 encode_embed with nil encoder returns -EINVAL");
		int rc_dim = 0, rc_zero = 0, rc_notok = 0, rc_big_inline = 0, rc_short_out = 0,
		    rc_short_tb = 0;
		gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
			rc_dim = reg.encode_embed(enc, mn, &tok, nil, out, 1u, 64u);
			rc_zero = reg.encode_embed(enc, mn, &tok, nil, out, 0u, 80u);
			rc_notok = reg.encode_embed(enc, mn, nullptr, nil, out, 1u, 80u);
			rc_big_inline = reg.encode_embed(enc, mn, &tok, nil, out, 1025u, 80u);
			rc_short_out = reg.encode_embed(enc, mn, &tok, nil, out, 2u, 80u);
			rc_short_tb = reg.encode_embed(enc, mn, nullptr, tb, out, 2u, 80u);
			return 0;
		});
		CHECK(rc_dim == -EINVAL, "FP4 encode_embed rejects d_model != emb.K");
		CHECK(rc_zero == -EINVAL, "FP4 encode_embed rejects n_tokens == 0");
		CHECK(rc_notok == -EINVAL, "FP4 encode_embed rejects missing token_ids");
		CHECK(rc_big_inline == -EINVAL, "FP4 encode_embed rejects inline > 4096 bytes");
		CHECK(rc_short_out == -EINVAL, "FP4 encode_embed rejects undersized out_buf");
		CHECK(rc_short_tb == -EINVAL, "FP4 encode_embed rejects undersized token_ids_buf");
		[tb release];
		[out release];
	}

	/* encode_matmul argument & path guards */
	{
		std::vector<float> x(8u * 80u, 0.25f);
		id<MTLBuffer> xb = new_buf(dev, x.data(), x.size() * sizeof(float));
		id<MTLBuffer> yb = new_buf(dev, nullptr, 8u * 33u * sizeof(float));
		id<MTLBuffer> dummy = new_buf(dev, nullptr, 64u);
		int rc_zero = -1, rc_mpp = 0, rc_short = 0;
		gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
			rc_zero  = reg.encode_matmul(enc, xb, 0u, 0u, mn, nil, dummy, yb);
			rc_mpp   = reg_no_mpp.encode_matmul(enc, xb, 0u, 8u, mn, nil, dummy, yb, MatmulPath::Mpp);
			rc_short = reg.encode_matmul(enc, xb, 0u, 9u, mn, nil, dummy, yb, MatmulPath::Wmma);
			return 0;
		});
		CHECK(rc_zero == 0, "n_tokens == 0 is a no-op");
		CHECK(rc_mpp == -ENOTSUP, "Mpp without Metal 4 library returns -ENOTSUP");
		CHECK(rc_short == -EINVAL, "x / y buffers shorter than n_tokens rejected");
		[xb release];
		[yb release];
		[dummy release];
	}

	/* init_pipelines partial-failure rollback + clean recovery */
	{
		void *st = metal_fp4_state_create();
		const MetalQuantOps &fops = metal_fp4_quant_ops();
		int rc_fail = fops.init_pipelines(st, dev, lib31, lib31);
		int rc_ok   = fops.init_pipelines(st, dev, lib31, lib4);
		fops.release_pipelines(st);
		metal_fp4_state_destroy(st);
		CHECK(rc_fail == -EIO, "fp4 init_pipelines with invalid metal4_library returns -EIO");
		CHECK(rc_ok == 0, "fp4 handler recovers cleanly after init_pipelines rollback");
	}

	mn.release();
	mm.release();
	me_nv.release();
	me_mx.release();
	std::printf("[PASS] fp4_metal_registry_validation_and_rollback\n");
}

void test_fp4_embed_metal_parity(id<MTLDevice> dev, id<MTLCommandQueue> queue,
                                 const MetalQuantRegistry &reg)
{
	std::mt19937 rng(7201u);
	struct EmbedCfg {
		bool is_mxfp4;
		bool with_global;
		const char *label;
	};
	const EmbedCfg cfgs[] = {
		{true, false, "mxfp4_2plane"},
		{false, false, "nvfp4_2plane"},
		{false, true, "nvfp4_3plane_global"},
	};

	const uint32_t V = 73u;
	const uint32_t D = 288u; /* > 256 threads/TG, divisible by 16 and 32 */
	const std::vector<int32_t> toks = {0,
	                                   1,
	                                   15,
	                                   31,
	                                   32,
	                                   72,
	                                   -1,
	                                   -5,
	                                   static_cast<int32_t>(V),
	                                   static_cast<int32_t>(V + 11u)};
	const uint32_t n_tok = static_cast<uint32_t>(toks.size());

	id<MTLBuffer> tok_buf = new_buf(dev, toks.data(), toks.size() * sizeof(int32_t));
	id<MTLBuffer> out_buf = new_buf(
		dev, nullptr, (static_cast<size_t>(n_tok) * D + kSentinelTail) * sizeof(float));

	float worst = 0.0f;
	for (const EmbedCfg &ec : cfgs) {
		Fp4HostMatrix hm;
		hm.init(D, V, ec.is_mxfp4, ec.with_global, false, PlaneLayout::InputVec, rng);
		MetalWeight mw = hm.upload(dev);
		CHECK(reg.supports_weight(mw), "FP4 embed weight supported");

		for (int use_buf = 0; use_buf < 2; use_buf++) {
			fill_sentinel(out_buf);
			int rc = -1;
			const bool ok = gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
				rc = reg.encode_embed(enc, mw, use_buf ? nullptr : toks.data(),
				                      use_buf ? tok_buf : nil, out_buf, n_tok, D);
				return rc;
			});
			CHECK(ok && rc == 0, ec.label);
			CHECK(written_exactly(out_buf, static_cast<size_t>(n_tok) * D),
			      "embed_lookup_fp4 wrote exact output bounds");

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
					const float g = got[static_cast<size_t>(t) * D + c];
					if (toks[t] < 0 || static_cast<uint32_t>(toks[t]) >= V)
						CHECK(g == 0.0f, "FP4 OOB embed must be 0.0f");
					const float diff = std::fabs(g - ref[c]);
					worst = std::max(worst, diff);
					CHECK(diff < 1e-6f, "embed_lookup_fp4 parity mismatch");
				}
			}
		}
		mw.release();
	}

	[tok_buf release];
	[out_buf release];
	std::printf("[PASS] fp4_embed_metal_parity (mxfp4/nvfp4-2p/nvfp4-3p, inline+buf, OOB, "
	            "max_diff=%.3e)\n",
	            worst);
}

/* -------------------------------------------------------------------------- */
/* 3. Dense matmul parity (GEMV, Scalar GEMM, MMA, MPP, Auto)                 */
/* -------------------------------------------------------------------------- */

void test_dense_matmul_parity(id<MTLDevice> dev,
			      id<MTLCommandQueue> queue,
			      const MetalQuantRegistry &reg,
			      bool have_mpp)
{
	std::mt19937 rng(9201u);
	std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);

	struct DenseCase {
		uint32_t K, R;
		bool     is_mxfp4;
		bool     has_global;
		bool     has_input;
		PlaneLayout sc_layout;
	};
	const DenseCase cases[] = {
		/* NVFP4 odd multiple-of-16 K (tests K % 32 == 16 tail zero-padding in MMA/MPP!) */
		{ 48u,  70u, false, true,  true,  PlaneLayout::InputVec  },
		{ 80u, 131u, false, true,  false, PlaneLayout::OpaqueBlob},
		{192u, 195u, false, false, false, PlaneLayout::InputVec  },
		{256u, 131u, false, true,  true,  PlaneLayout::InputVec  },
		/* MXFP4 block-32 E8M0 */
		{ 64u,  70u, true,  false, false, PlaneLayout::InputVec  },
		{192u, 131u, true,  false, false, PlaneLayout::InputVec  },
		{256u, 195u, true,  false, false, PlaneLayout::InputVec  },
	};

	struct RunSpec {
		uint32_t   n_tokens;
		MatmulPath path;
		bool       is_mc;
	};
	std::vector<RunSpec> runs = {
		{  1u, MatmulPath::Auto,   false}, /* GEMV */
		{  5u, MatmulPath::Auto,   false}, /* Scalar 4-tok GEMM */
		{  7u, MatmulPath::Scalar, false}, /* Scalar 4-tok GEMM tail */
		{ 16u, MatmulPath::Scalar, false}, /* Explicit Scalar above kWmmaMinTokens */
		{  8u, MatmulPath::Wmma,   true }, /* MMA partial M tile */
		{ 32u, MatmulPath::Wmma,   true }, /* MMA exact 1 M tile */
		{ 65u, MatmulPath::Wmma,   true }, /* MMA multi-tile + tail */
		{ 65u, MatmulPath::Auto,   true }, /* Auto above threshold */
	};
	if (have_mpp) {
		runs.push_back({  8u, MatmulPath::Mpp, true});
		runs.push_back({ 64u, MatmulPath::Mpp, true});
		runs.push_back({129u, MatmulPath::Mpp, true});
	}

	id<MTLBuffer> dummy_buf = new_buf(dev, nullptr, 64u);
	double worst_scalar = 0.0, worst_mc = 0.0;

	for (const DenseCase &dc : cases) {
		Fp4HostMatrix hm;
		hm.init(dc.K, dc.R, dc.is_mxfp4, dc.has_global, dc.has_input, dc.sc_layout, rng);
		MetalWeight mw = hm.upload(dev);
		CHECK(reg.supports_weight(mw), "dense FP4 MetalWeight supported");

		const uint32_t max_tok = have_mpp ? 129u : 65u;
		const uint32_t pad_tok = 2u;
		std::vector<float> x_host(static_cast<size_t>(max_tok + pad_tok) * dc.K);
		for (float &v : x_host) v = xdist(rng);
		std::vector<float> bias_host(dc.R);
		for (float &v : bias_host) v = xdist(rng);

		id<MTLBuffer> x_buf = new_buf(dev, x_host.data(), x_host.size() * sizeof(float));
		id<MTLBuffer> b_buf = new_buf(dev, bias_host.data(), bias_host.size() * sizeof(float));
		id<MTLBuffer> y_buf = new_buf(dev, nullptr,
					      (static_cast<size_t>(max_tok) * dc.R + kSentinelTail) * sizeof(float));

		for (const RunSpec &rs : runs) {
			for (int with_bias = 0; with_bias < 2; with_bias++) {
				const uint32_t x_tok_off = (with_bias == 1) ? 1u : 0u;
				const size_t x_byte_off  = static_cast<size_t>(x_tok_off) * dc.K * sizeof(float);
				const size_t n_out       = static_cast<size_t>(rs.n_tokens) * dc.R;
				fill_sentinel(y_buf);

				int rc = -1;
				const bool ok = gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
					return reg.encode_matmul(enc, x_buf, x_byte_off, rs.n_tokens, mw,
								 with_bias ? b_buf : nil,
								 dummy_buf, y_buf, rs.path);
				}, &rc);
				CHECK(ok && rc == 0, "matmul_fp4 completed");
				CHECK(written_exactly(y_buf, n_out), "matmul_fp4 wrote exact output bounds");

				std::vector<float> ref(n_out);
				for (uint32_t t = 0u; t < rs.n_tokens; t++) {
					const float *xt = x_host.data() + static_cast<size_t>(x_tok_off + t) * dc.K;
					for (uint32_t r = 0u; r < dc.R; r++) {
						float v = dot_weight_row(hm.tv.bundle, r, xt, dc.K);
						if (with_bias) v += bias_host[r];
						ref[static_cast<size_t>(t) * dc.R + r] = v;
					}
				}
				const Err e = compare(static_cast<const float *>([y_buf contents]), ref.data(), n_out);
				if (rs.is_mc) worst_mc = std::max(worst_mc, e.max_abs);
				else          worst_scalar = std::max(worst_scalar, e.max_abs);
				if (!within(e, rs.is_mc)) {
					std::fprintf(stderr,
						     "  dense %s K=%u R=%u nt=%u path=%s bias=%d: max_abs=%.3e rel_l2=%.3e\n",
						     dc.is_mxfp4 ? "MXFP4" : "NVFP4", dc.K, dc.R, rs.n_tokens,
						     matmul_path_name(rs.path), with_bias, e.max_abs, e.rel_l2);
				}
				CHECK(within(e, rs.is_mc), "matmul_fp4 parity vs CPU oracle");
			}
		}

		[x_buf release];
		[b_buf release];
		[y_buf release];
		mw.release();
	}

	[dummy_buf release];
	std::printf("[PASS] fp4_metal_dense_matmul_parity (NVFP4 + MXFP4, GEMV/Scalar/MMA%s/Auto, scalar=%.3e, mc=%.3e)\n",
		    have_mpp ? "/MPP" : "", worst_scalar, worst_mc);
}

/* -------------------------------------------------------------------------- */
/* 4. Unaligned split-row slice parity                                        */
/* -------------------------------------------------------------------------- */

void test_unaligned_split_row_parity(id<MTLDevice> dev,
				     id<MTLCommandQueue> queue,
				     const MetalQuantRegistry &reg,
				     bool have_mpp)
{
	std::mt19937 rng(9301u);
	std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
	const uint32_t K = 192u, R = 192u, rows_a = 70u, rows_b = 122u;
	const uint32_t max_tok = have_mpp ? 65u : 16u;

	std::vector<float> x_host(static_cast<size_t>(max_tok) * K);
	for (float &v : x_host) v = xdist(rng);

	id<MTLBuffer> x_buf     = new_buf(dev, x_host.data(), x_host.size() * sizeof(float));
	id<MTLBuffer> dummy_buf = new_buf(dev, nullptr, 64u);
	id<MTLBuffer> y_buf     = new_buf(dev, nullptr,
					  (static_cast<size_t>(max_tok) * R + kSentinelTail) * sizeof(float));

	struct SplitRun {
		uint32_t   nt;
		MatmulPath path;
		bool       is_mc;
	};
	std::vector<SplitRun> runs = {
		{ 1u, MatmulPath::Auto, false},
		{ 5u, MatmulPath::Auto, false},
		{16u, MatmulPath::Wmma, true },
	};
	if (have_mpp)
		runs.push_back({65u, MatmulPath::Mpp, true});

	double worst = 0.0;
	for (int mode = 0; mode < 2; mode++) {
		const bool is_mx = (mode == 1);
		Fp4HostMatrix hm;
		hm.init(K, R, is_mx, !is_mx, !is_mx, PlaneLayout::InputVec, rng);

		auto build_part = [&](uint32_t row_off, uint32_t n_rows, MetalWeight &dst) -> bool {
			dst.format       = WeightFormat::Fp4;
			dst.type         = GgmlType::Unknown;
			dst.n_planes     = hm.tv.bundle.n_planes;
			dst.bits         = 4u;
			dst.group_size   = hm.tv.bundle.group_size;
			dst.format_flags = hm.tv.bundle.format_flags;
			dst.K            = K;
			dst.R            = n_rows;
			for (uint32_t p = 0u; p < hm.tv.bundle.n_planes; p++) {
				const WeightPlane &pl = hm.tv.bundle.planes[p];
				size_t boff = 0u, blen = 0u;
				uint16_t phase = 0u;
				if (weight_plane_row_slice_span(pl, R, row_off, n_rows, boff, blen, &phase) != 0) {
					dst.release();
					return false;
				}
				dst.bufs[p]           = new_buf(dev, pl.data + boff, blen);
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

		MetalWeight wa{}, wb{};
		CHECK(build_part(0u, rows_a, wa) && build_part(rows_a, rows_b, wb),
		      "FP4 split-row upload succeeded");
		CHECK(reg.supports_weight(wa) && reg.supports_weight(wb),
		      "FP4 split-row MetalWeights supported");

		const MetalWeight *parts[2] = {&wa, &wb};
		const uint32_t row_offs[2]  = {0u, rows_a};
		const uint32_t row_cnts[2]  = {rows_a, rows_b};
		for (const SplitRun &sr : runs) {
			for (int pi = 0; pi < 2; pi++) {
				const size_t n_out = static_cast<size_t>(sr.nt) * row_cnts[pi];
				fill_sentinel(y_buf);
				int rc = -1;
				const bool ok = gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
					return reg.encode_matmul(enc, x_buf, 0u, sr.nt, *parts[pi],
								 nil, dummy_buf, y_buf, sr.path);
				}, &rc);
				CHECK(ok && rc == 0, "FP4 split-row matmul completed");
				CHECK(written_exactly(y_buf, n_out), "FP4 split-row wrote exact bounds");

				std::vector<float> ref(n_out);
				for (uint32_t t = 0u; t < sr.nt; t++) {
					const float *xt = x_host.data() + static_cast<size_t>(t) * K;
					for (uint32_t r = 0u; r < row_cnts[pi]; r++)
						ref[static_cast<size_t>(t) * row_cnts[pi] + r] =
							dot_weight_row(hm.tv.bundle, row_offs[pi] + r, xt, K);
				}
				const Err e = compare(static_cast<const float *>([y_buf contents]), ref.data(), n_out);
				worst = std::max(worst, e.max_abs);
				CHECK(within(e, sr.is_mc), "FP4 split-row parity vs CPU oracle");
			}
		}
		wa.release();
		wb.release();
	}

	[x_buf release];
	[dummy_buf release];
	[y_buf release];
	std::printf("[PASS] fp4_metal_unaligned_split_row_parity (NVFP4 + MXFP4, rows 70+122, max_abs=%.3e)\n", worst);
}

/* -------------------------------------------------------------------------- */
/* 5. MoE decode & token-grouped MoE prefill parity                           */
/* -------------------------------------------------------------------------- */

void test_moe_decode_parity(id<MTLDevice> dev,
			    id<MTLCommandQueue> queue,
			    const MetalQuantRegistry &reg)
{
	std::mt19937 rng(9401u);
	std::uniform_real_distribution<float> xdist(-0.8f, 0.8f);

	const uint32_t K = 160u, DFF = 96u, E = 4u, exp_start = 1u, exp_end = 3u;
	const uint32_t n_tokens = 3u, top_k = 2u;
	/* Token 0: {0 (remote), 1 (local)}; Token 1: {2, 1} (both local); Token 2: {0, 3} (all remote) */
	const std::vector<int32_t> expert_ids = {0, 1, 2, 1, 0, 3};
	const std::vector<float>   expert_wts = {0.6f, 0.4f, 0.7f, 0.3f, 0.5f, 0.5f};

	std::vector<float> x_host(n_tokens * K);
	for (float &v : x_host) v = xdist(rng);

	id<MTLBuffer> x_buf   = new_buf(dev, x_host.data(), x_host.size() * sizeof(float));
	id<MTLBuffer> eid_buf = new_buf(dev, expert_ids.data(), expert_ids.size() * sizeof(int32_t));
	id<MTLBuffer> ew_buf  = new_buf(dev, expert_wts.data(), expert_wts.size() * sizeof(float));
	id<MTLBuffer> act_buf = new_buf(dev, nullptr, (static_cast<size_t>(n_tokens) * top_k * DFF + kSentinelTail) * sizeof(float));
	id<MTLBuffer> out_buf = new_buf(dev, nullptr, (static_cast<size_t>(n_tokens) * K + kSentinelTail) * sizeof(float));

	double worst_gu = 0.0, worst_dn = 0.0;

	/* 3 configs:
	 *   0: Separate heterogeneous: NVFP4 per-expert scale gate + NVFP4 shared scale up + MXFP4 down
	 *   1: Fused NVFP4 gate_up (per-expert global+input) + NVFP4 shared global down
	 *   2: Fused MXFP4 gate_up + MXFP4 down */
	for (int cfg = 0; cfg < 3; cfg++) {
		const bool fused = (cfg != 0);
		Fp4HostExpert hg, hu, hd;
		if (cfg == 0) {
			hg.init(K, DFF, E, false, true, true, false, PlaneLayout::InputVec, rng);
			hu.init(K, DFF, E, false, true, false, true, PlaneLayout::OpaqueBlob, rng);
			hd.init(DFF, K, E, true, false, false, false, PlaneLayout::InputVec, rng);
		} else if (cfg == 1) {
			hg.init(K, 2u * DFF, E, false, true, true, false, PlaneLayout::InputVec, rng);
			hd.init(DFF, K, E, false, true, false, true, PlaneLayout::InputVec, rng);
		} else {
			hg.init(K, 2u * DFF, E, true, false, false, false, PlaneLayout::InputVec, rng);
			hd.init(DFF, K, E, true, false, false, false, PlaneLayout::InputVec, rng);
		}

		MetalExpertWeight mg = hg.upload_slice(dev, exp_start, exp_end);
		MetalExpertWeight mu = fused ? MetalExpertWeight{} : hu.upload_slice(dev, exp_start, exp_end);
		MetalExpertWeight md = hd.upload_slice(dev, exp_start, exp_end);
		CHECK(reg.supports_expert_weight(mg) && reg.supports_expert_weight(md) &&
		      (fused || reg.supports_expert_weight(mu)),
		      "FP4 MoE decode expert weights supported");

		std::memset([act_buf contents], 0, [act_buf length]);
		fill_sentinel(out_buf);

		int rc_ovf1 = 0, rc_ovf2 = 0, rc1 = -1, rc2 = -1;
		const bool ok = gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
			rc_ovf1 = reg.encode_moe_gate_up(enc, x_buf, mg, mu, fused, eid_buf, act_buf,
							 0x10000u, 0x10000u, K, DFF, exp_start, exp_end);
			rc_ovf2 = reg.encode_moe_down(enc, act_buf, md, eid_buf, ew_buf, out_buf,
						      0x10000u, 0x10000u, DFF, K, exp_start, exp_end);
			rc1 = reg.encode_moe_gate_up(enc, x_buf, mg, mu, fused, eid_buf, act_buf,
						     n_tokens, top_k, K, DFF, exp_start, exp_end);
			rc2 = reg.encode_moe_down(enc, act_buf, md, eid_buf, ew_buf, out_buf,
						  n_tokens, top_k, DFF, K, exp_start, exp_end);
			return (rc1 == 0 && rc2 == 0) ? 0 : -1;
		});
		CHECK(rc_ovf1 == -EINVAL && rc_ovf2 == -EINVAL, "n_tokens * top_k overflow rejected");
		CHECK(ok && rc1 == 0 && rc2 == 0, "FP4 MoE decode completed");
		CHECK(written_exactly(out_buf, static_cast<size_t>(n_tokens) * K),
		      "moe_down_weighted_reduce_fp4 wrote exact bounds (zeroing remote tokens)");

		const float *got_act = static_cast<const float *>([act_buf contents]);
		const float *got_out = static_cast<const float *>([out_buf contents]);
		const size_t n_act = static_cast<size_t>(n_tokens) * top_k * DFF;
		for (size_t i = n_act; i < n_act + kSentinelTail; i++)
			CHECK(got_act[i] == 0.0f, "moe_gate_up_swiglu_fp4 wrote past bounds");

		std::vector<float> ref_act(n_act, 0.0f), ref_out(static_cast<size_t>(n_tokens) * K, 0.0f);
		for (uint32_t tk = 0u; tk < n_tokens * top_k; tk++) {
			const int eid = expert_ids[tk];
			if (eid < static_cast<int>(exp_start) || eid >= static_cast<int>(exp_end))
				continue;
			const uint32_t t = tk / top_k;
			TensorView g2d{}, u2d{};
			CHECK(slice_weight_expert_2d(hg.tv, static_cast<uint32_t>(eid), 0u, DFF, g2d) == 0,
			      "slice gate expert");
			CHECK(slice_weight_expert_2d(fused ? hg.tv : hu.tv, static_cast<uint32_t>(eid),
						     fused ? DFF : 0u, DFF, u2d) == 0,
			      "slice up expert");
			const float *xt = x_host.data() + static_cast<size_t>(t) * K;
			for (uint32_t r = 0u; r < DFF; r++) {
				const float gv = dot_weight_row(g2d.bundle, r, xt, K);
				const float uv = dot_weight_row(u2d.bundle, r, xt, K);
				ref_act[static_cast<size_t>(tk) * DFF + r] = silu_ref(gv) * uv;
			}
		}
		for (uint32_t t = 0u; t < n_tokens; t++) {
			for (uint32_t s = 0u; s < top_k; s++) {
				const uint32_t tk = t * top_k + s;
				const int eid = expert_ids[tk];
				if (eid < static_cast<int>(exp_start) || eid >= static_cast<int>(exp_end))
					continue;
				TensorView d2d{};
				CHECK(slice_weight_expert_2d(hd.tv, static_cast<uint32_t>(eid), 0u, K, d2d) == 0,
				      "slice down expert");
				const float *act = ref_act.data() + static_cast<size_t>(tk) * DFF;
				for (uint32_t r = 0u; r < K; r++)
					ref_out[static_cast<size_t>(t) * K + r] +=
						dot_weight_row(d2d.bundle, r, act, DFF) * expert_wts[tk];
			}
		}

		const Err ea = compare(got_act, ref_act.data(), n_act);
		const Err eo = compare(got_out, ref_out.data(), ref_out.size());
		worst_gu = std::max(worst_gu, ea.max_abs);
		worst_dn = std::max(worst_dn, eo.max_abs);
		CHECK(within(ea, false), "moe_gate_up_swiglu_fp4 parity vs CPU oracle");
		CHECK(within(eo, false), "moe_down_weighted_reduce_fp4 parity vs CPU oracle");

		mg.release();
		mu.release();
		md.release();
	}

	[x_buf release];
	[eid_buf release];
	[ew_buf release];
	[act_buf release];
	[out_buf release];
	std::printf("[PASS] fp4_metal_moe_decode_parity (separate/fused, NVFP4/MXFP4, gu=%.3e, down=%.3e)\n",
		    worst_gu, worst_dn);
}

void test_moe_grouped_parity(id<MTLDevice> dev,
			     id<MTLCommandQueue> queue,
			     const MetalQuantRegistry &reg,
			     bool have_mpp)
{
	struct GroupedCfg {
		uint32_t K, d_ff, R_down;
		bool     is_mxfp4;
		bool     fused;
		bool     shared_gscale;
	};
	const GroupedCfg cfgs[] = {
		{144u,  96u, 131u, false, false, false}, /* NVFP4 odd-16 K, separate, per-expert scale */
		{192u, 128u, 192u, false, true,  true }, /* NVFP4 fused, shared global scale */
		{192u, 128u, 131u, true,  false, false}, /* MXFP4 separate */
		{160u,  96u, 160u, true,  true,  false}, /* MXFP4 fused */
	};

	struct PathRun {
		MatmulPath path;
		uint32_t   tile_m;
	};
	std::vector<PathRun> runs = {{MatmulPath::Wmma, METAL_MATMUL_BM_MMA}};
	if (have_mpp)
		runs.push_back({MatmulPath::Mpp, METAL_MATMUL_BM_MPP});

	const uint32_t E = 6u, exp_start = 1u, exp_end = 4u;
	const uint32_t n_tokens = 360u, top_k = 2u;
	std::mt19937 rng(9501u);
	std::uniform_real_distribution<float> xdist(-0.8f, 0.8f);

	std::vector<int32_t> ids(static_cast<size_t>(n_tokens) * top_k);
	for (int32_t &id : ids)
		id = static_cast<int32_t>(rng() % E);

	double worst_gu = 0.0, worst_dn = 0.0;

	for (const GroupedCfg &gc : cfgs) {
		Fp4HostExpert hg, hu, hd;
		hg.init(gc.K, gc.fused ? (2u * gc.d_ff) : gc.d_ff, E, gc.is_mxfp4,
			!gc.is_mxfp4, !gc.is_mxfp4 && !gc.shared_gscale, gc.shared_gscale,
			PlaneLayout::InputVec, rng);
		if (!gc.fused) {
			hu.init(gc.K, gc.d_ff, E, gc.is_mxfp4, !gc.is_mxfp4, false,
				!gc.shared_gscale, PlaneLayout::InputVec, rng);
		}
		hd.init(gc.d_ff, gc.R_down, E, gc.is_mxfp4, !gc.is_mxfp4, false,
			gc.shared_gscale, PlaneLayout::InputVec, rng);

		MetalExpertWeight mg = hg.upload_slice(dev, exp_start, exp_end);
		MetalExpertWeight mu = gc.fused ? MetalExpertWeight{} : hu.upload_slice(dev, exp_start, exp_end);
		MetalExpertWeight md = hd.upload_slice(dev, exp_start, exp_end);
		CHECK(reg.supports_expert_weight(mg) && reg.supports_expert_weight(md) &&
		      (gc.fused || reg.supports_expert_weight(mu)),
		      "grouped FP4 weights supported");

		std::vector<float> x(static_cast<size_t>(n_tokens) * gc.K);
		for (float &v : x) v = xdist(rng);

		for (const PathRun &pr : runs) {
			MoeGroupCpuResult g;
			CHECK(moe_group_tokens_cpu(ids.data(), n_tokens, top_k, exp_start, exp_end, pr.tile_m, g) == 0,
			      "host grouping oracle");
			const uint32_t rows = g.total_routed;
			CHECK(g.tile_map.size() > (exp_end - exp_start), "multi-tile experts exercised");

			std::vector<float> sx(static_cast<size_t>(rows) * gc.K);
			for (uint32_t i = 0u; i < rows; i++) {
				std::memcpy(sx.data() + static_cast<size_t>(i) * gc.K,
					    x.data() + static_cast<size_t>(g.sorted_tok_idx[i]) * gc.K,
					    gc.K * sizeof(float));
			}
			std::vector<MetalMoeTileDesc> tiles(g.tile_map.size());
			std::memcpy(tiles.data(), g.tile_map.data(), tiles.size() * sizeof(MetalMoeTileDesc));
			MetalMoeIndirectArgs ia{};
			ia.gate_up[0] = (gc.d_ff + 63u) / 64u;
			ia.gate_up[1] = static_cast<uint32_t>(tiles.size());
			ia.gate_up[2] = 1u;
			ia.down[0]    = (gc.R_down + 63u) / 64u;
			ia.down[1]    = static_cast<uint32_t>(tiles.size());
			ia.down[2]    = 1u;

			std::vector<float> ref_act(static_cast<size_t>(rows) * gc.d_ff);
			std::vector<float> ref_out(static_cast<size_t>(rows) * gc.R_down);
			for (uint32_t le = 0u; le < exp_end - exp_start; le++) {
				const uint32_t e = exp_start + le;
				TensorView g2d{}, u2d{}, d2d{};
				CHECK(slice_weight_expert_2d(hg.tv, e, 0u, gc.d_ff, g2d) == 0 &&
				      slice_weight_expert_2d(gc.fused ? hg.tv : hu.tv, e,
							     gc.fused ? gc.d_ff : 0u, gc.d_ff, u2d) == 0 &&
				      slice_weight_expert_2d(hd.tv, e, 0u, gc.R_down, d2d) == 0,
				      "slice grouped FP4 experts");
				for (uint32_t i = g.expert_offsets[le]; i < g.expert_offsets[le + 1u]; i++) {
					const float *xi = sx.data() + static_cast<size_t>(i) * gc.K;
					float *ai = ref_act.data() + static_cast<size_t>(i) * gc.d_ff;
					for (uint32_t r = 0u; r < gc.d_ff; r++) {
						const float gv = dot_weight_row(g2d.bundle, r, xi, gc.K);
						const float uv = dot_weight_row(u2d.bundle, r, xi, gc.K);
						ai[r] = silu_ref(gv) * uv;
					}
					float *oi = ref_out.data() + static_cast<size_t>(i) * gc.R_down;
					for (uint32_t r = 0u; r < gc.R_down; r++)
						oi[r] = dot_weight_row(d2d.bundle, r, ai, gc.d_ff);
				}
			}

			id<MTLBuffer> sx_buf  = new_buf(dev, sx.data(), sx.size() * sizeof(float));
			id<MTLBuffer> tm_buf  = new_buf(dev, tiles.data(), tiles.size() * sizeof(MetalMoeTileDesc));
			id<MTLBuffer> ia_buf  = new_buf(dev, &ia, sizeof(ia));
			id<MTLBuffer> act_buf = new_buf(dev, nullptr, (ref_act.size() + kSentinelTail) * sizeof(float));
			id<MTLBuffer> in_act  = new_buf(dev, ref_act.data(), ref_act.size() * sizeof(float));
			id<MTLBuffer> out_buf = new_buf(dev, nullptr, (ref_out.size() + kSentinelTail) * sizeof(float));
			fill_sentinel(act_buf);
			fill_sentinel(out_buf);

			int rc_scalar = 0, rc1 = -1, rc2 = -1;
			MetalExpertWeight empty{};
			const bool ok = gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
				rc_scalar = reg.encode_moe_grouped_gate_up(enc, sx_buf, mg, gc.fused ? empty : mu,
									   gc.fused, tm_buf, ia_buf, act_buf,
									   gc.K, gc.d_ff, MatmulPath::Scalar);
				rc1 = reg.encode_moe_grouped_gate_up(enc, sx_buf, mg, gc.fused ? empty : mu,
								     gc.fused, tm_buf, ia_buf, act_buf,
								     gc.K, gc.d_ff, pr.path);
				rc2 = reg.encode_moe_grouped_down(enc, in_act, md, tm_buf, ia_buf, out_buf,
								  gc.d_ff, gc.R_down, pr.path);
				return (rc1 == 0 && rc2 == 0) ? 0 : -1;
			});
			CHECK(rc_scalar == -ENOTSUP, "grouped FP4 kernels reject Scalar with -ENOTSUP");
			CHECK(ok && rc1 == 0 && rc2 == 0, "grouped FP4 MoE completed");
			CHECK(written_exactly(act_buf, ref_act.size()), "grouped gate_up wrote exact bounds");
			CHECK(written_exactly(out_buf, ref_out.size()), "grouped down wrote exact bounds");

			const Err ea = compare(static_cast<const float *>([act_buf contents]), ref_act.data(), ref_act.size());
			const Err eo = compare(static_cast<const float *>([out_buf contents]), ref_out.data(), ref_out.size());
			worst_gu = std::max(worst_gu, ea.max_abs);
			worst_dn = std::max(worst_dn, eo.max_abs);
			if (!within(ea, true) || !within(eo, true)) {
				std::fprintf(stderr, "  grouped %s %s K=%u d_ff=%u R=%u fused=%d: act(%.3e/%.3e) out(%.3e/%.3e)\n",
					     gc.is_mxfp4 ? "MXFP4" : "NVFP4", matmul_path_name(pr.path),
					     gc.K, gc.d_ff, gc.R_down, gc.fused,
					     ea.max_abs, ea.rel_l2, eo.max_abs, eo.rel_l2);
			}
			CHECK(within(ea, true), "moe_grouped_gate_up_swiglu_fp4 parity vs CPU oracle");
			CHECK(within(eo, true), "moe_grouped_down_fp4 parity vs CPU oracle");

			[sx_buf release];
			[tm_buf release];
			[ia_buf release];
			[act_buf release];
			[in_act release];
			[out_buf release];
		}

		mg.release();
		mu.release();
		md.release();
	}
	{
		/* Negative test: n_experts == 0 rejected, including with kFp4FlagHasGlobalScale and nil global buffer. */
		Fp4HostExpert hg0;
		hg0.init(128u, 128u, 1u, false, true, false, false, PlaneLayout::InputVec, rng);
		MetalExpertWeight mg0 = hg0.upload_slice(dev, 0u, 1u);
		MetalExpertWeight bad_w = mg0;
		bad_w.n_experts = 0u;
		bad_w.format_flags = kFp4FlagHasGlobalScale;
		bad_w.bufs[2] = nil;
		id<MTLBuffer> dummy_buf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
		int rc_gu = 0, rc_dn = 0;
		gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
			rc_gu = reg.encode_moe_grouped_gate_up(
				enc, dummy_buf, bad_w, bad_w, false,
				dummy_buf, dummy_buf, dummy_buf, 128u, 128u, MatmulPath::Auto);
			return rc_gu;
		});
		gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
			rc_dn = reg.encode_moe_grouped_down(
				enc, dummy_buf, bad_w,
				dummy_buf, dummy_buf, dummy_buf, 128u, 128u, MatmulPath::Auto);
			return rc_dn;
		});
		CHECK(rc_gu == -EINVAL && rc_dn == -EINVAL,
		      "grouped MoE FP4 rejects n_experts == 0 (with HasGlobalScale + nil global buf)");
		[dummy_buf release];
		mg0.release();
	}

	std::printf("[PASS] fp4_metal_moe_grouped_parity (MMA%s, NVFP4 + MXFP4, gu=%.3e, down=%.3e)\n",
		    have_mpp ? " + MPP" : "", worst_gu, worst_dn);
}

/* -------------------------------------------------------------------------- */
/* 6. End-to-end MetalBackend vs CpuRefBackend synthetic FP4 checkpoints      */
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
		if (!t.bytes.empty()) {
			f.write(reinterpret_cast<const char *>(t.bytes.data()),
				static_cast<std::streamsize>(t.bytes.size()));
		}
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
		       ("cinder_fp4_metal_test_" + tag + "_" + std::to_string(getpid()));
		std::error_code ec;
		fs::remove_all(path, ec);
		fs::create_directories(path);
	}
	~TempDir()
	{
		std::error_code ec;
		fs::remove_all(path, ec);
	}
};

void add_float_sf(std::vector<SfTensor> &ts,
		  const std::string &name,
		  const std::vector<uint64_t> &shape,
		  const std::vector<float> &vals,
		  const std::string &dtype = "BF16")
{
	ts.push_back(SfTensor{name, dtype, shape, (dtype == "F32") ? encode_f32(vals) : encode_bf16(vals)});
}

void add_fp4_sf_2d(std::vector<SfTensor> &ts,
		   const std::string &stem,
		   uint32_t R,
		   uint32_t K,
		   bool is_mxfp4,
		   bool with_input,
		   std::mt19937 &rng)
{
	const uint32_t gs = is_mxfp4 ? kFp4Mxfp4GroupSize : kFp4Nvfp4GroupSize;
	std::vector<uint8_t> wb(static_cast<size_t>(R) * (K / 2u));
	std::vector<uint8_t> sb(static_cast<size_t>(R) * (K / gs));
	for (uint8_t &b : wb) b = random_fp4_byte(rng);
	for (uint8_t &b : sb) b = is_mxfp4 ? random_mxfp4_scale(rng) : random_nvfp4_scale(rng);

	if (is_mxfp4) {
		ts.push_back(SfTensor{stem + ".blocks", "U8", {R, K / 32u, 16u}, std::move(wb)});
		ts.push_back(SfTensor{stem + ".scales", "U8", {R, K / 32u}, std::move(sb)});
	} else {
		std::uniform_real_distribution<float> fdist(0.05f, 0.25f);
		ts.push_back(SfTensor{stem + ".weight", "U8", {R, K / 2u}, std::move(wb)});
		ts.push_back(SfTensor{stem + ".weight_scale", "F8_E4M3", {R, K / 16u}, std::move(sb)});
		ts.push_back(SfTensor{stem + ".weight_scale_2", "F32", {1u}, encode_f32({fdist(rng)})});
		if (with_input)
			ts.push_back(SfTensor{stem + ".input_scale", "F32", {1u}, encode_f32({fdist(rng)})});
	}
}

uint32_t argmax_f32(const std::vector<float> &v)
{
	uint32_t best = 0u;
	for (uint32_t i = 1u; i < static_cast<uint32_t>(v.size()); i++) {
		if (v[i] > v[best]) best = i;
	}
	return best;
}

float top2_margin(const std::vector<float> &v)
{
	float a = -INFINITY, b = -INFINITY;
	for (float x : v) {
		if (x > a) { b = a; a = x; }
		else if (x > b) { b = x; }
	}
	return a - b;
}

struct E2eResult {
	std::vector<float> prefill, decode;
};

bool run_backend(ComputeBackend &be, const ModelStore &store, const ModelConfig &cfg,
		 uint32_t n_layers, uint32_t vocab, const std::vector<int32_t> &prefill,
		 int32_t dec_tok, E2eResult &out)
{
	out.prefill.assign(vocab, 0.0f);
	out.decode.assign(vocab, 0.0f);
	const uint32_t n = static_cast<uint32_t>(prefill.size());
	return be.load_model(store, cfg, 0u, n_layers, true, true) == 0 && be.alloc_state(64u) == 0 &&
	       be.embed_tokens(prefill.data(), n) == 0 && be.run_layer_range(0u, n_layers, 0u, n) == 0 &&
	       be.final_norm_and_lm_head(n, true, out.prefill.data()) == 0 &&
	       be.embed_tokens(&dec_tok, 1u) == 0 && be.run_layer_range(0u, n_layers, n, 1u) == 0 &&
	       be.final_norm_and_lm_head(1u, true, out.decode.data()) == 0;
}

void run_e2e_paths(const char *label, const ModelStore &store, const ModelConfig &cfg,
		   uint32_t n_layers, uint32_t vocab, const std::vector<int32_t> &prefill,
		   int32_t dec_tok, bool have_mpp)
{
	E2eResult cpu;
	{
		auto be = create_cpu_backend();
		CHECK(be != nullptr, "CpuRefBackend created");
		CHECK(run_backend(*be, store, cfg, n_layers, vocab, prefill, dec_tok, cpu),
		      "CPU FP4 forward pass");
	}
	const MatmulPath paths[] = {MatmulPath::Scalar, MatmulPath::Wmma, MatmulPath::Mpp, MatmulPath::Auto};
	double worst = 0.0;
	for (MatmulPath path : paths) {
		auto mtl = create_metal_backend(nullptr);
		CHECK(mtl != nullptr, "MetalBackend created");
		const int src = mtl->set_matmul_path(path);
		if (path == MatmulPath::Mpp && !have_mpp) {
			CHECK(src == -ENOTSUP, "set_matmul_path(Mpp) must return -ENOTSUP without Metal 4");
			continue;
		}
		CHECK(src == 0, "set_matmul_path");
		E2eResult gpu;
		CHECK(run_backend(*mtl, store, cfg, n_layers, vocab, prefill, dec_tok, gpu),
		      "Metal FP4 forward pass");

		for (int phase = 0; phase < 2; phase++) {
			const std::vector<float> &c = (phase == 0) ? cpu.prefill : cpu.decode;
			const std::vector<float> &g = (phase == 0) ? gpu.prefill : gpu.decode;
			float max_diff = 0.0f;
			for (uint32_t i = 0u; i < vocab; i++) {
				CHECK(std::isfinite(c[i]) && std::isfinite(g[i]), "FP4 logits must be finite");
				max_diff = std::max(max_diff, std::fabs(c[i] - g[i]));
			}
			worst = std::max(worst, static_cast<double>(max_diff));
			const float limit = (path == MatmulPath::Scalar) ? 2e-3f : 5e-2f;
			if (max_diff >= limit) {
				std::fprintf(stderr, "  %s path=%s %s: max_abs=%.3e (limit=%.3e)\n",
					     label, matmul_path_name(path),
					     phase == 0 ? "prefill" : "decode", max_diff, limit);
			}
			CHECK(max_diff < limit, "Metal FP4 logits match CPU oracle");
			if (top2_margin(c) > 2.0f * max_diff + 1e-6f)
				CHECK(argmax_f32(c) == argmax_f32(g), "Metal FP4 argmax matches CPU oracle");
		}
	}
	std::printf("[PASS] fp4_metal_e2e_%s (Scalar/Wmma/%sAuto, worst max_abs=%.3e)\n",
		    label, have_mpp ? "Mpp/" : "", worst);
}

void test_e2e_dense(bool is_mxfp4, bool have_mpp)
{
	const uint32_t V = 64u, D = 64u, FF = 96u, NH = 4u, NKV = 2u, HD = 16u, L = 2u;
	TempDir td(is_mxfp4 ? "e2e_dense_mxfp4" : "e2e_dense_nvfp4");
	std::mt19937 rng(is_mxfp4 ? 9602u : 9601u);

	JsonValue qcfg = JsonValue::make_object();
	if (is_mxfp4) {
		qcfg["quant_method"] = "mxfp4";
		qcfg["group_size"]   = 32;
	} else {
		qcfg["quant_method"] = "modelopt";
		qcfg["quant_algo"]   = "NVFP4";
		qcfg["group_size"]   = 16;
	}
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
	std::uniform_real_distribution<float> edist(-0.25f, 0.25f);
	std::vector<float> emb(static_cast<size_t>(V) * D);
	for (float &v : emb) v = edist(rng);
	add_float_sf(ts, "model.embed_tokens.weight", {V, D}, emb, "BF16");
	add_float_sf(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f), "BF16");
	add_fp4_sf_2d(ts, "lm_head", V, D, is_mxfp4, true, rng);

	for (uint32_t l = 0u; l < L; l++) {
		const std::string p = "model.layers." + std::to_string(l) + ".";
		add_float_sf(ts, p + "input_layernorm.weight", {D}, std::vector<float>(D, 1.0f), "BF16");
		add_float_sf(ts, p + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 1.0f), "BF16");
		add_float_sf(ts, p + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f), "BF16");
		add_float_sf(ts, p + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f), "BF16");
		add_fp4_sf_2d(ts, p + "self_attn.q_proj", NH * HD, D, is_mxfp4, true, rng);
		add_fp4_sf_2d(ts, p + "self_attn.k_proj", NKV * HD, D, is_mxfp4, false, rng);
		add_fp4_sf_2d(ts, p + "self_attn.v_proj", NKV * HD, D, is_mxfp4, true, rng);
		add_fp4_sf_2d(ts, p + "self_attn.o_proj", D, NH * HD, is_mxfp4, false, rng);
		add_fp4_sf_2d(ts, p + "mlp.gate_proj", FF, D, is_mxfp4, true, rng);
		add_fp4_sf_2d(ts, p + "mlp.up_proj", FF, D, is_mxfp4, false, rng);
		add_fp4_sf_2d(ts, p + "mlp.down_proj", D, FF, is_mxfp4, true, rng);
	}
	write_safetensors_file(td.path / "model.safetensors", ts);

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
	ModelConfig mcfg{};
	CHECK(store->parse_model_config(mcfg, &err) == 0, err.c_str());

	const std::vector<int32_t> prefill = {1, 7, 13, 29, 4, 19, 35, 51, 2, 11, 23, 47};
	run_e2e_paths(is_mxfp4 ? "dense_mxfp4" : "dense_nvfp4", *store, mcfg, L, V, prefill, 9, have_mpp);
}

void test_e2e_qwen35_moe(bool is_mxfp4, bool have_mpp)
{
	/* 2-layer Qwen3.5 MoE: layer 0 = linear_attention (fused in_proj_qkvz split-row),
	 * layer 1 = full_attention, both with 4 per-expert FP4 routed experts + gated shared expert.
	 * 12-token prefill exercises both dense matrix-core and token-grouped MoE prefill! */
	const uint32_t V = 64u, D = 64u, NH = 4u, NKV = 2u, HD = 16u;
	const uint32_t SKH = 2u, SVH = 2u, SKD = 16u, SVD = 16u;
	const uint32_t SQKV = 2u * SKH * SKD + SVH * SVD; /* 96 */
	const uint32_t SINN = SVH * SVD;                  /* 32 */
	const uint32_t NE = 4u, NK = 2u, DFF_E = 64u, DFF_S = 64u, L = 2u;

	TempDir td(is_mxfp4 ? "e2e_q35moe_mxfp4" : "e2e_q35moe_nvfp4");
	std::mt19937 rng(is_mxfp4 ? 9702u : 9701u);

	JsonValue tc = JsonValue::make_object();
	tc["model_type"]                      = "qwen3_5_moe_text";
	tc["vocab_size"]                      = static_cast<int64_t>(V);
	tc["num_hidden_layers"]               = static_cast<int64_t>(L);
	tc["hidden_size"]                     = static_cast<int64_t>(D);
	tc["num_attention_heads"]             = static_cast<int64_t>(NH);
	tc["num_key_value_heads"]             = static_cast<int64_t>(NKV);
	tc["head_dim"]                        = static_cast<int64_t>(HD);
	tc["rms_norm_eps"]                    = 1e-6;
	tc["tie_word_embeddings"]             = true;
	tc["full_attention_interval"]         = 2;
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
	lt.push_back("full_attention");
	tc["layer_types"] = std::move(lt);

	JsonValue qcfg = JsonValue::make_object();
	if (is_mxfp4) {
		qcfg["quant_method"] = "mxfp4";
		qcfg["group_size"]   = 32;
	} else {
		qcfg["quant_method"] = "modelopt";
		qcfg["quant_algo"]   = "NVFP4";
		qcfg["group_size"]   = 16;
	}
	JsonValue root = JsonValue::make_object();
	root["model_type"]          = "qwen3_5_moe";
	root["text_config"]         = std::move(tc);
	root["quantization_config"] = std::move(qcfg);
	write_text(td.path / "config.json", json_stringify(root));

	std::vector<SfTensor> ts;
	std::uniform_real_distribution<float> edist(-0.2f, 0.2f);
	std::vector<float> emb(static_cast<size_t>(V) * D);
	for (float &v : emb) v = edist(rng);
	add_float_sf(ts, "language_model.model.embed_tokens.weight", {V, D}, emb, "BF16");
	add_float_sf(ts, "language_model.model.norm.weight", {D}, std::vector<float>(D, 0.05f), "BF16");

	for (uint32_t l = 0u; l < L; l++) {
		const std::string p = "language_model.model.layers." + std::to_string(l) + ".";
		add_float_sf(ts, p + "input_layernorm.weight", {D}, std::vector<float>(D, 0.05f), "BF16");
		add_float_sf(ts, p + "post_attention_layernorm.weight", {D}, std::vector<float>(D, -0.05f), "BF16");

		if (l == 0u) {
			/* Fused in_proj_qkvz: 96 + 32 = 128 rows split at 96 */
			add_fp4_sf_2d(ts, p + "linear_attn.in_proj_qkvz", SQKV + SINN, D, is_mxfp4, true, rng);
			add_fp4_sf_2d(ts, p + "linear_attn.in_proj_a", SVH, D, is_mxfp4, false, rng);
			add_fp4_sf_2d(ts, p + "linear_attn.in_proj_b", SVH, D, is_mxfp4, false, rng);
			add_fp4_sf_2d(ts, p + "linear_attn.out_proj", D, SINN, is_mxfp4, true, rng);
			add_float_sf(ts, p + "linear_attn.conv1d.weight", {SQKV, 4u, 1u},
				     std::vector<float>(SQKV * 4u, 0.1f), "BF16");
			add_float_sf(ts, p + "linear_attn.A_log", {SVH}, std::vector<float>(SVH, -1.0f), "F32");
			add_float_sf(ts, p + "linear_attn.dt_bias", {SVH}, std::vector<float>(SVH, 0.05f), "BF16");
			add_float_sf(ts, p + "linear_attn.norm.weight", {SVD}, std::vector<float>(SVD, 1.0f), "BF16");
		} else {
			add_float_sf(ts, p + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 0.0f), "BF16");
			add_float_sf(ts, p + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 0.0f), "BF16");
			add_fp4_sf_2d(ts, p + "self_attn.q_proj", 2u * NH * HD, D, is_mxfp4, true, rng);
			add_fp4_sf_2d(ts, p + "self_attn.k_proj", NKV * HD, D, is_mxfp4, false, rng);
			add_fp4_sf_2d(ts, p + "self_attn.v_proj", NKV * HD, D, is_mxfp4, false, rng);
			add_fp4_sf_2d(ts, p + "self_attn.o_proj", D, NH * HD, is_mxfp4, true, rng);
		}

		std::vector<float> gate_w(static_cast<size_t>(NE) * D);
		for (float &v : gate_w) v = edist(rng);
		add_float_sf(ts, p + "mlp.gate.weight", {NE, D}, gate_w, "BF16");
		for (uint32_t e = 0u; e < NE; e++) {
			const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
			add_fp4_sf_2d(ts, ep + "gate_proj", DFF_E, D, is_mxfp4, true, rng);
			add_fp4_sf_2d(ts, ep + "up_proj", DFF_E, D, is_mxfp4, false, rng);
			add_fp4_sf_2d(ts, ep + "down_proj", D, DFF_E, is_mxfp4, true, rng);
		}
		add_float_sf(ts, p + "mlp.shared_expert_gate.weight", {1u, D},
			     std::vector<float>(D, 0.02f), "BF16");
		add_fp4_sf_2d(ts, p + "mlp.shared_expert.gate_proj", DFF_S, D, is_mxfp4, true, rng);
		add_fp4_sf_2d(ts, p + "mlp.shared_expert.up_proj", DFF_S, D, is_mxfp4, false, rng);
		add_fp4_sf_2d(ts, p + "mlp.shared_expert.down_proj", D, DFF_S, is_mxfp4, true, rng);
	}
	write_safetensors_file(td.path / "model.safetensors", ts);

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
	ModelConfig mcfg{};
	CHECK(store->parse_model_config(mcfg, &err) == 0, err.c_str());
	CHECK(mcfg.arch == ArchKind::Qwen35Moe && mcfg.tied_embeddings,
	      "Qwen3.5 MoE FP4 config parsed cleanly");

	const std::vector<int32_t> prefill = {2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46};
	run_e2e_paths(is_mxfp4 ? "qwen35moe_mxfp4" : "qwen35moe_nvfp4",
		      *store, mcfg, L, V, prefill, 15, have_mpp);
}

void test_e2e_mlx_non_affine(bool have_mpp)
{
	struct MlxModeCfg {
		const char *mode;
		uint32_t bits;
		uint32_t gs;
		WeightFormat fmt;
		PlaneDtype scale_dt;
	};
	const MlxModeCfg modes[] = {
		{"mxfp4", 4u, 32u, WeightFormat::Fp4, PlaneDtype::U8},
		{"nvfp4", 4u, 16u, WeightFormat::Fp4, PlaneDtype::F8E4M3},
		{"mxfp8", 8u, 32u, WeightFormat::Fp8Block2D, PlaneDtype::E8M0},
	};

	const uint32_t V = 64u, D = 64u, FF = 96u, NH = 4u, NKV = 2u, HD = 16u, L = 2u;

	auto add_mlx_2d = [](std::vector<SfTensor> &ts, const std::string &stem, uint32_t R,
	                     uint32_t K, const MlxModeCfg &mc, std::mt19937 &rng) {
		const uint64_t elems_per_u32 = 32u / mc.bits;
		const uint64_t w_cols = K / elems_per_u32;
		const uint64_t s_cols = K / mc.gs;

		SfTensor wt;
		wt.name = stem + ".weight";
		wt.dtype = "U32";
		wt.shape = {R, w_cols};
		wt.bytes.resize(static_cast<size_t>(R) * (mc.bits == 4u ? (K / 2u) : K));
		if (mc.bits == 4u) {
			for (uint8_t &b : wt.bytes)
				b = random_fp4_byte(rng);
		} else {
			std::uniform_int_distribution<uint32_t> sdist(0u, 1u);
			std::uniform_int_distribution<uint32_t> edist(0u, 9u);
			std::uniform_int_distribution<uint32_t> mdist(0u, 7u);
			for (uint8_t &b : wt.bytes)
				b = static_cast<uint8_t>((sdist(rng) << 7) | (edist(rng) << 3) |
				                         mdist(rng));
		}

		SfTensor sc;
		sc.name = stem + ".scales";
		sc.dtype = "U8";
		sc.shape = {R, s_cols};
		sc.bytes.resize(static_cast<size_t>(R) * s_cols);
		for (uint8_t &b : sc.bytes)
			b = (mc.scale_dt == PlaneDtype::F8E4M3) ? random_nvfp4_scale(rng)
			                                        : random_mxfp4_scale(rng);

		ts.push_back(std::move(wt));
		ts.push_back(std::move(sc));
	};

	for (size_t mi = 0u; mi < sizeof(modes) / sizeof(modes[0]); mi++) {
		const MlxModeCfg &mc = modes[mi];
		TempDir td(std::string("e2e_mlx_") + mc.mode);
		std::mt19937 rng(9801u + static_cast<uint32_t>(mi));

		JsonValue qcfg = JsonValue::make_object();
		qcfg["mode"] = mc.mode;
		qcfg["bits"] = static_cast<int64_t>(mc.bits);
		qcfg["group_size"] = static_cast<int64_t>(mc.gs);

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
		cfg["tie_word_embeddings"] = true;
		cfg["quantization"] = qcfg;
		cfg["quantization_config"] = std::move(qcfg);
		write_text(td.path / "config.json", json_stringify(cfg));

		std::vector<SfTensor> ts;
		/* Quantized embed_tokens (and tied lm_head) exercising embed_lookup_fp4 / embed_lookup_fp8 */
		add_mlx_2d(ts, "model.embed_tokens", V, D, mc, rng);
		add_float_sf(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f), "BF16");

		for (uint32_t l = 0u; l < L; l++) {
			const std::string p = "model.layers." + std::to_string(l) + ".";
			add_float_sf(ts, p + "input_layernorm.weight", {D},
			             std::vector<float>(D, 1.0f), "BF16");
			add_float_sf(ts, p + "post_attention_layernorm.weight", {D},
			             std::vector<float>(D, 1.0f), "BF16");
			add_float_sf(ts, p + "self_attn.q_norm.weight", {HD},
			             std::vector<float>(HD, 1.0f), "BF16");
			add_float_sf(ts, p + "self_attn.k_norm.weight", {HD},
			             std::vector<float>(HD, 1.0f), "BF16");
			add_mlx_2d(ts, p + "self_attn.q_proj", NH * HD, D, mc, rng);
			add_mlx_2d(ts, p + "self_attn.k_proj", NKV * HD, D, mc, rng);
			add_mlx_2d(ts, p + "self_attn.v_proj", NKV * HD, D, mc, rng);
			add_mlx_2d(ts, p + "self_attn.o_proj", D, NH * HD, mc, rng);
			add_mlx_2d(ts, p + "mlp.gate_proj", FF, D, mc, rng);
			add_mlx_2d(ts, p + "mlp.up_proj", FF, D, mc, rng);
			add_mlx_2d(ts, p + "mlp.down_proj", D, FF, mc, rng);
		}
		write_safetensors_file(td.path / "model.safetensors", ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
		ModelConfig mcfg{};
		CHECK(store->parse_model_config(mcfg, &err) == 0, err.c_str());
		const TensorView *emb = store->find_tensor("token_embd.weight");
		CHECK(emb != nullptr && emb->format == mc.fmt && emb->bundle.n_planes == 2u &&
		              emb->bundle.planes[1].dtype == mc.scale_dt,
		      "MLX quantized embed_tokens format matches mode");

		const std::vector<int32_t> prefill = {1, 7, 13, 29, 4, 19, 35, 51, 2, 11, 23, 47};
		run_e2e_paths((std::string("mlx_") + mc.mode).c_str(), *store, mcfg, L, V, prefill,
		              9, have_mpp);
	}
}

} /* namespace */

int main()
{
	@autoreleasepool {
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		if (dev == nil) {
			std::printf("[SKIP] test_engine_fp4_metal: no Metal device available\n");
			return 0;
		}
		id<MTLCommandQueue> queue = [dev newCommandQueue];
		id<MTLLibrary> lib31 = compile_metal31_library(dev);
		if (queue == nil || lib31 == nil) {
			if (lib31 != nil) [lib31 release];
			if (queue != nil) [queue release];
			[dev release];
			return 1;
		}
		id<MTLLibrary> lib4 = load_metal4_library(dev);
		const bool have_mpp = (lib4 != nil);
		std::printf("test_engine_fp4_metal: device '%s', Metal 4 MPP %s\n",
			    [[dev name] UTF8String],
			    have_mpp ? "available" : "unavailable (MPP cases skipped)");

		test_device_decoder_probes(dev, queue, lib31);

		{
			MetalQuantRegistry reg, reg_no_mpp;
			if (reg.init_pipelines(dev, lib31, lib4) != 0 ||
			    reg_no_mpp.init_pipelines(dev, lib31) != 0) {
				std::fprintf(stderr, "test_engine_fp4_metal: init_pipelines failed\n");
				g_fails++;
			} else {
				test_registry_and_validation(dev, queue, lib31, lib4, reg, reg_no_mpp);
				test_fp4_embed_metal_parity(dev, queue, reg);
				test_dense_matmul_parity(dev, queue, reg, have_mpp);
				test_unaligned_split_row_parity(dev, queue, reg, have_mpp);
				test_moe_decode_parity(dev, queue, reg);
				test_moe_grouped_parity(dev, queue, reg, have_mpp);
			}
		}

		test_e2e_dense(/*is_mxfp4=*/false, have_mpp);
		test_e2e_dense(/*is_mxfp4=*/true, have_mpp);
		test_e2e_qwen35_moe(/*is_mxfp4=*/false, have_mpp);
		test_e2e_qwen35_moe(/*is_mxfp4=*/true, have_mpp);
		test_e2e_mlx_non_affine(have_mpp);

		if (lib4 != nil) [lib4 release];
		[lib31 release];
		[queue release];
		[dev release];
	}

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_fp4_metal: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_engine_fp4_metal: ALL TESTS PASSED\n");
	return 0;
}
