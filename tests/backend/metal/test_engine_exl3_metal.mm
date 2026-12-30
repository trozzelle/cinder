/*
 * Cinder: tests/test_engine_exl3_metal.mm
 *
 * Live Apple Silicon parity and validation tests for the native EXL3 (WeightFormat::Exl3)
 * Metal handler (engine/metal_quant_exl3.mm, engine/kernels/quant_exl3.metal and, when the
 * Metal 4 companion library is loadable, engine/kernels/metal4_quant_exl3.metal):
 *   1. Exhaustive device-side bit-exactness probes of the shared MSL helpers against the CPU
 *      oracle: all 65536 states x {3inst, mcg, mul1} codebook values, the circular bitstream
 *      decoder for every valid trellis width, and the (tk, tn) -> stream-position mapping.
 *   2. MetalQuantRegistry registration, bundle / weight validation and the -ENOTSUP guards
 *      (embedding lookup, Mpp without a Metal 4 library).
 *   3. Dense matmul parity vs the dequantized CPU oracle across the 3 codebooks, whole and
 *      half-bit widths, F16 / BF16 / F32 scale planes, padded N_pad > R, bias on / off,
 *      GEMV (n = 1, 4), simdgroup_matrix MMA (n = 8, 32, 65) and MPP (n = 8, 64, 129), with
 *      sentinel guards proving that no output element is skipped and none past R is written.
 *   4. MoE: per-token gate/up/SwiGLU + down/weighted-reduce (separate and fused gate_up) and
 *      token-grouped MoE prefill (MMA and MPP) vs the CPU oracle.
 *   5. End-to-end MetalBackend vs CpuRefBackend forward-pass parity on synthetic dense Qwen3
 *      and Qwen3.5 MoE EXL3 checkpoints under the Scalar, Wmma, Mpp and Auto matmul paths.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <mach-o/dyld.h>

#include "backend/common/backend.h"
#include "quant/ggml_dequant.h"
#include "shared/metal_params.h"
#include "formats/lora.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "backend/metal/quant/metal_quant_exl3.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "core/moe_grouping.h"
#include "quant/quant_exl3.h"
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
#include <sstream>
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

/* Numerical contract (spec section 7): GEMV max_abs <= 2e-3 and rel_l2 <= 5e-4, matrix-core rel_l2 <= 2e-3. */
constexpr double kGemvMaxAbs = 2e-3;
constexpr double kGemvRelL2  = 5e-4;
constexpr double kMmaRelL2   = 2e-3;
constexpr double kMmaMaxAbs  = 1e-2;

constexpr uint32_t kSentinelBits = 0x7FC0BEEFu;
constexpr uint32_t kSentinelTail = 64u; /* guard floats after every output buffer */

/* -------------------------------------------------------------------------- */
/* Small host helpers                                                         */
/* -------------------------------------------------------------------------- */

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

/* The first n floats were all written (finite); the guard tail past them is untouched. */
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
	double max_abs = 0.0;
	double rel_l2  = 0.0;
	bool   finite  = true;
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
		const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
		e.max_abs = std::max(e.max_abs, std::fabs(d));
		num += d * d;
		den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
	}
	e.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
	return e;
}

bool within(const Err &e, bool matrix_core)
{
	if (!e.finite)
		return false;
	return matrix_core ? (e.rel_l2 <= kMmaRelL2 && e.max_abs <= kMmaMaxAbs)
			   : (e.max_abs <= kGemvMaxAbs && e.rel_l2 <= kGemvRelL2);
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

std::vector<uint8_t> encode_vec(const std::vector<float> &vals, PlaneDtype dt)
{
	std::vector<uint8_t> out;
	if (dt == PlaneDtype::F32) {
		out.resize(vals.size() * 4u);
		std::memcpy(out.data(), vals.data(), out.size());
	} else {
		out.resize(vals.size() * 2u);
		for (size_t i = 0u; i < vals.size(); i++) {
			const uint16_t h = (dt == PlaneDtype::BF16) ? f32_to_bf16(vals[i]) : f32_to_f16(vals[i]);
			write_u16_le(out.data() + i * 2u, h);
		}
	}
	return out;
}

/* -------------------------------------------------------------------------- */
/* Metal libraries                                                            */
/* -------------------------------------------------------------------------- */

/* Device-side probes appended to the embedded flattened metal_ops.metal. */
const char *const kProbeSource = R"MSL(

kernel void exl3_probe_codebook(device ushort *out [[buffer(0)]],
				constant uint &codebook [[buffer(1)]],
				uint gid [[thread_position_in_grid]])
{
	out[gid] = as_type<ushort>(exl3_codebook_half(gid, codebook));
}

kernel void exl3_probe_decode(device const ushort *tiles [[buffer(0)]],
			      device uint *out [[buffer(1)]],
			      constant uint &halves [[buffer(2)]],
			      uint gid [[thread_position_in_grid]])
{
	out[gid] = exl3_decode_state(tiles + ulong(gid >> 8) * ulong(8u * halves), halves, gid & 255u);
}

kernel void exl3_probe_tile_pos(device uint *out [[buffer(0)]],
				uint gid [[thread_position_in_grid]])
{
	out[gid] = exl3_tile_pos_col(gid & 15u) | exl3_tile_pos_row(gid >> 4);
}
)MSL";

/* Metal 3.1 library: the embedded flattened source (all kernels) plus the probes above. */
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

/* Same discovery contract as MetalBackend::load_metal4_library(); nil without Apple10 / the file. */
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
/* Synthetic EXL3 matrices / expert stacks                                    */
/* -------------------------------------------------------------------------- */

uint32_t ceil_128(uint32_t r)
{
	return (r + 127u) & ~127u;
}

WeightBundle make_exl3_bundle(uint32_t K,
			      uint32_t R,
			      uint32_t E,
			      uint32_t halves,
			      Exl3Codebook cb,
			      bool suh_shared,
			      PlaneDtype suh_dt,
			      PlaneDtype svh_dt,
			      const uint8_t *trellis,
			      const uint8_t *suh,
			      const uint8_t *svh)
{
	const uint32_t N_pad   = ceil_128(R);
	const uint64_t tb      = exl3_trellis_nbytes(K, N_pad, halves);
	const uint64_t suh_eb  = plane_dtype_bytes(suh_dt);
	const uint64_t svh_eb  = plane_dtype_bytes(svh_dt);
	const uint64_t suh_vec = K * suh_eb;
	const uint64_t svh_vec = static_cast<uint64_t>(N_pad) * svh_eb;
	const bool     tiled   = (R != N_pad);

	WeightBundle wb{};
	wb.format          = WeightFormat::Exl3;
	wb.ggml_type       = GgmlType::Unknown;
	wb.n_planes        = 3u;
	wb.bits            = halves / 2u;
	wb.group_size      = kExl3HadamardDim;
	wb.format_flags    = static_cast<uint32_t>(cb) | ((halves & 1u) ? kExl3FlagHalfBit : 0u);
	wb.format_meta[0]  = halves;
	wb.format_meta[1]  = N_pad;
	wb.materialized    = true;
	wb.planes[0] = WeightPlane{trellis, static_cast<size_t>(E * tb), 0u, tb, PlaneDtype::I16,
				   PlaneLayout::OpaqueBlob, static_cast<uint16_t>(kExl3TileDim),
				   static_cast<uint16_t>(kExl3TileDim), 0u};
	wb.planes[1] = WeightPlane{suh, static_cast<size_t>((suh_shared ? 1u : E) * suh_vec), 0u,
				   suh_shared ? 0u : suh_vec, suh_dt, PlaneLayout::InputVec, 1u, 1u, 0u};
	wb.planes[2] = WeightPlane{svh, static_cast<size_t>(E * svh_vec),
				   static_cast<uint32_t>(tiled ? svh_eb * kExl3HadamardDim : svh_eb), svh_vec,
				   svh_dt, tiled ? PlaneLayout::Tiled2D : PlaneLayout::OutputVec,
				   static_cast<uint16_t>(tiled ? kExl3HadamardDim : 1u), 1u, 0u};
	return wb;
}

/* Row-major [R, K] dequantization through the production CPU block dequantizer. */
std::vector<float> dequant_matrix(const WeightBundle &wb, uint32_t K, uint32_t R)
{
	std::vector<float> W(static_cast<size_t>(R) * K);
	std::vector<float> blk(static_cast<size_t>(kExl3HadamardDim) * K);
	const uint32_t n_blk = static_cast<uint32_t>(wb.format_meta[1]) / kExl3HadamardDim;
	for (uint32_t b = 0u; b < n_blk; b++) {
		exl3_dequant_block_128(wb, b, K, blk.data());
		for (uint32_t c = 0u; c < kExl3HadamardDim; c++) {
			const uint32_t r = b * kExl3HadamardDim + c;
			if (r >= R)
				break;
			std::memcpy(W.data() + static_cast<size_t>(r) * K,
				    blk.data() + static_cast<size_t>(c) * K, static_cast<size_t>(K) * sizeof(float));
		}
	}
	return W;
}

struct Exl3Mat {
	uint32_t              K = 0u, R = 0u, N_pad = 0u, halves = 0u;
	Exl3Codebook          cb = Exl3Codebook::Inst3;
	PlaneDtype            suh_dt = PlaneDtype::F16, svh_dt = PlaneDtype::F16;
	std::vector<uint8_t>  trellis;
	std::vector<uint8_t>  suh_bytes, svh_bytes;
	WeightBundle          bundle{};
	std::vector<float>    W; /* dequantized [R, K] */

	/* Random trellis words and +-[0.5, 1] * mag sign / scale vectors. */
	void generate(uint32_t in_K, uint32_t in_R, uint32_t in_halves, Exl3Codebook in_cb,
		      PlaneDtype sdt, PlaneDtype vdt, std::mt19937 &rng, float mag = 0.45f)
	{
		K = in_K; R = in_R; N_pad = ceil_128(in_R); halves = in_halves; cb = in_cb;
		suh_dt = sdt; svh_dt = vdt;
		trellis.resize(static_cast<size_t>(exl3_trellis_nbytes(K, N_pad, halves)));
		std::uniform_int_distribution<uint32_t> bytes(0u, 255u);
		for (uint8_t &b : trellis)
			b = static_cast<uint8_t>(bytes(rng));
		std::uniform_real_distribution<float> mdist(0.5f * mag, mag);
		std::uniform_int_distribution<uint32_t> sgn(0u, 1u);
		std::vector<float> su(K), sv(N_pad);
		for (float &v : su) v = (sgn(rng) ? -1.0f : 1.0f) * mdist(rng);
		for (float &v : sv) v = (sgn(rng) ? -1.0f : 1.0f) * mdist(rng);
		suh_bytes = encode_vec(su, suh_dt);
		svh_bytes = encode_vec(sv, svh_dt);
	}

	void finalize()
	{
		bundle = make_exl3_bundle(K, R, 1u, halves, cb, false, suh_dt, svh_dt, trellis.data(),
					  suh_bytes.data(), svh_bytes.data());
		W = dequant_matrix(bundle, K, R);
	}

	MetalWeight upload(id<MTLDevice> dev) const
	{
		MetalWeight mw{};
		mw.format         = bundle.format;
		mw.type           = GgmlType::Unknown;
		mw.n_planes       = bundle.n_planes;
		mw.bits           = bundle.bits;
		mw.group_size     = bundle.group_size;
		mw.format_flags   = bundle.format_flags;
		mw.format_meta[0] = bundle.format_meta[0];
		mw.format_meta[1] = bundle.format_meta[1];
		mw.K              = K;
		mw.R              = R;
		for (uint32_t p = 0u; p < bundle.n_planes; p++) {
			const WeightPlane &pl = bundle.planes[p];
			uint64_t total = 0u;
			if (weight_plane_byte_span(pl, R, false, total) != 0) {
				mw.release();
				return mw;
			}
			mw.bufs[p]           = new_buf(dev, pl.data, static_cast<size_t>(total));
			mw.plane_dtypes[p]   = pl.dtype;
			mw.plane_layouts[p]  = pl.layout;
			mw.row_bytes[p]      = pl.row_bytes;
			mw.plane_bytes[p]    = static_cast<size_t>(total);
			mw.tile_r[p]         = pl.tile_r;
			mw.tile_k[p]         = pl.tile_k;
			mw.tile_row_phase[p] = pl.tile_row_phase;
		}
		return mw;
	}
};

/* E per-expert matrices stacked contiguously per plane (the loader's Exl3Experts layout). */
struct Exl3Experts {
	uint32_t                              K = 0u, R = 0u, E = 0u, halves = 0u;
	bool                                  shared_suh = false;
	std::vector<std::unique_ptr<Exl3Mat>> mats;
	std::vector<uint8_t>                  trel_all, suh_all, svh_all;
	WeightBundle                          bundle{};

	void init(uint32_t in_K, uint32_t in_R, uint32_t in_E, uint32_t in_halves, Exl3Codebook cb,
		  PlaneDtype sdt, PlaneDtype vdt, bool shared, std::mt19937 &rng)
	{
		K = in_K; R = in_R; E = in_E; halves = in_halves; shared_suh = shared;
		for (uint32_t e = 0u; e < E; e++) {
			mats.push_back(std::make_unique<Exl3Mat>());
			mats.back()->generate(K, R, halves, cb, sdt, vdt, rng);
			if (shared && e > 0u)
				mats.back()->suh_bytes = mats[0]->suh_bytes;
			mats.back()->finalize();
		}
		for (uint32_t e = 0u; e < E; e++) {
			trel_all.insert(trel_all.end(), mats[e]->trellis.begin(), mats[e]->trellis.end());
			svh_all.insert(svh_all.end(), mats[e]->svh_bytes.begin(), mats[e]->svh_bytes.end());
			if (!shared || e == 0u)
				suh_all.insert(suh_all.end(), mats[e]->suh_bytes.begin(), mats[e]->suh_bytes.end());
		}
		bundle = make_exl3_bundle(K, R, E, halves, cb, shared, sdt, vdt, trel_all.data(),
					  suh_all.data(), svh_all.data());
	}

	MetalExpertWeight upload_slice(id<MTLDevice> dev, uint32_t exp_start, uint32_t exp_end) const
	{
		MetalExpertWeight mw{};
		const uint32_t n_local = exp_end - exp_start;
		mw.format         = bundle.format;
		mw.type           = GgmlType::Unknown;
		mw.n_planes       = bundle.n_planes;
		mw.bits           = bundle.bits;
		mw.group_size     = bundle.group_size;
		mw.format_flags   = bundle.format_flags;
		mw.format_meta[0] = bundle.format_meta[0];
		mw.format_meta[1] = bundle.format_meta[1];
		mw.K              = K;
		mw.R              = R;
		mw.n_experts      = n_local;
		for (uint32_t p = 0u; p < bundle.n_planes; p++) {
			const WeightPlane &pl = bundle.planes[p];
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

/* y[t][r] = sum_k W[r][k] * x[t][k] in double precision. */
void ref_matmul(const std::vector<float> &W, uint32_t R, uint32_t K, const float *x, uint32_t n_rows,
		float *y)
{
	for (uint32_t t = 0u; t < n_rows; t++) {
		for (uint32_t r = 0u; r < R; r++) {
			double acc = 0.0;
			const float *w = W.data() + static_cast<size_t>(r) * K;
			const float *xt = x + static_cast<size_t>(t) * K;
			for (uint32_t k = 0u; k < K; k++)
				acc += static_cast<double>(w[k]) * static_cast<double>(xt[k]);
			y[static_cast<size_t>(t) * R + r] = static_cast<float>(acc);
		}
	}
}

float silu_ref(float v)
{
	return static_cast<float>(static_cast<double>(v) / (1.0 + std::exp(-static_cast<double>(v))));
}

/* -------------------------------------------------------------------------- */
/* 1. Exhaustive helper probes                                                */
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

void dispatch_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, NSUInteger n)
{
	const NSUInteger tg = std::min<NSUInteger>(n, [pso maxTotalThreadsPerThreadgroup]);
	[enc dispatchThreads:MTLSizeMake(n, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

void test_device_helper_probes(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib)
{
	/* codebooks: all 65536 states x 3 codebooks, bit for bit */
	id<MTLComputePipelineState> pso_cb = make_probe_pso(dev, lib, "exl3_probe_codebook");
	CHECK(pso_cb != nil, "exl3_probe_codebook PSO");
	id<MTLBuffer> out_cb = new_buf(dev, nullptr, 65536u * sizeof(uint16_t));
	size_t cb_mismatch = 0u;
	for (uint32_t cb = 0u; cb < 3u; cb++) {
		std::memset([out_cb contents], 0, [out_cb length]);
		CHECK(gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
			[enc setComputePipelineState:pso_cb];
			[enc setBuffer:out_cb offset:0 atIndex:0];
			[enc setBytes:&cb length:sizeof(cb) atIndex:1];
			dispatch_1d(enc, pso_cb, 65536u);
			return 0;
		}), "codebook probe completed");
		const uint16_t *got = static_cast<const uint16_t *>([out_cb contents]);
		for (uint32_t s = 0u; s < 65536u; s++) {
			if (got[s] != exl3_codebook_f16_bits(static_cast<uint16_t>(s), static_cast<Exl3Codebook>(cb)))
				cb_mismatch++;
		}
	}
	[out_cb release];
	[pso_cb release];
	CHECK(cb_mismatch == 0u, "exl3_codebook_half must match exl3_codebook_f16_bits for all 3 x 65536 states");

	/* bitstream decoder: every valid trellis width, random tiles, all 256 stream positions */
	id<MTLComputePipelineState> pso_dec = make_probe_pso(dev, lib, "exl3_probe_decode");
	CHECK(pso_dec != nil, "exl3_probe_decode PSO");
	const uint32_t halves_list[] = {2u, 3u, 4u, 5u, 6u, 7u, 8u, 10u, 12u, 14u, 16u};
	const uint32_t n_tiles = 96u;
	std::mt19937 rng(8101u);
	size_t dec_mismatch = 0u;
	for (uint32_t halves : halves_list) {
		const size_t words = static_cast<size_t>(n_tiles) * 8u * halves;
		std::vector<uint16_t> tiles(words);
		for (uint16_t &w : tiles)
			w = static_cast<uint16_t>(rng() & 0xFFFFu);
		id<MTLBuffer> tbuf = new_buf(dev, tiles.data(), words * sizeof(uint16_t));
		id<MTLBuffer> obuf = new_buf(dev, nullptr, static_cast<size_t>(n_tiles) * 256u * sizeof(uint32_t));
		CHECK(gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
			[enc setComputePipelineState:pso_dec];
			[enc setBuffer:tbuf offset:0 atIndex:0];
			[enc setBuffer:obuf offset:0 atIndex:1];
			[enc setBytes:&halves length:sizeof(halves) atIndex:2];
			dispatch_1d(enc, pso_dec, static_cast<NSUInteger>(n_tiles) * 256u);
			return 0;
		}), "decode probe completed");
		const uint32_t *got = static_cast<const uint32_t *>([obuf contents]);
		for (uint32_t t = 0u; t < n_tiles; t++) {
			for (uint32_t p = 0u; p < 256u; p++) {
				const uint32_t want = exl3_decode_state(tiles.data() + static_cast<size_t>(t) * 8u * halves,
									halves, p);
				if (got[t * 256u + p] != want)
					dec_mismatch++;
			}
		}
		[tbuf release];
		[obuf release];
	}
	[pso_dec release];
	CHECK(dec_mismatch == 0u, "exl3_decode_state must match the CPU circular bitstream decoder");

	/* (tk, tn) -> p is the exact inverse of p -> (tk, tn) = (2*(l&3) + (j&1) + 8*((j>>1)&1), (l>>2) + 8*(j>>2)) */
	id<MTLComputePipelineState> pso_pos = make_probe_pso(dev, lib, "exl3_probe_tile_pos");
	CHECK(pso_pos != nil, "exl3_probe_tile_pos PSO");
	id<MTLBuffer> pos_buf = new_buf(dev, nullptr, 256u * sizeof(uint32_t));
	CHECK(gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
		[enc setComputePipelineState:pso_pos];
		[enc setBuffer:pos_buf offset:0 atIndex:0];
		dispatch_1d(enc, pso_pos, 256u);
		return 0;
	}), "tile position probe completed");
	const uint32_t *pos = static_cast<const uint32_t *>([pos_buf contents]);
	size_t pos_mismatch = 0u;
	for (uint32_t p = 0u; p < 256u; p++) {
		const uint32_t l  = p >> 3;
		const uint32_t j  = p & 7u;
		const uint32_t tk = 2u * (l & 3u) + (j & 1u) + 8u * ((j >> 1) & 1u);
		const uint32_t tn = (l >> 2) + 8u * (j >> 2);
		if (pos[tk * 16u + tn] != p)
			pos_mismatch++;
	}
	[pos_buf release];
	[pso_pos release];
	CHECK(pos_mismatch == 0u, "exl3_tile_pos_{col,row} must invert the CPU (tk, tn) placement");

	std::printf("[PASS] exl3_metal_device_helper_probes (3x65536 codebook values, 11 widths x %u tiles x 256 states, 256 tile positions: 0 mismatches)\n",
		    n_tiles);
}

/* -------------------------------------------------------------------------- */
/* 2. Registry & validation                                                   */
/* -------------------------------------------------------------------------- */

void test_registry_and_validation(id<MTLDevice> dev,
				  id<MTLCommandQueue> queue,
				  id<MTLLibrary> lib31,
				  id<MTLLibrary> lib4,
				  MetalQuantRegistry &reg,
				  MetalQuantRegistry &reg_no_mpp)
{
	const MetalQuantOps *ops = reg.find_ops(WeightFormat::Exl3);
	CHECK(ops != nullptr && ops->name != nullptr && std::strcmp(ops->name, "exl3") == 0,
	      "Exl3 must be registered in MetalQuantRegistry");
	CHECK(reg.supports_grouped_moe(WeightFormat::Exl3), "EXL3 provides grouped MoE kernels");
	CHECK(reg.has_metal4_mpp() == (lib4 != nil), "registry reports the Metal 4 companion state");
	CHECK(!reg_no_mpp.has_metal4_mpp(), "registry without Metal 4 library has no MPP");

	std::mt19937 rng(8201u);
	Exl3Mat aligned, padded;
	aligned.generate(256u, 128u, 8u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::BF16, rng);
	aligned.finalize();
	padded.generate(256u, 200u, 5u, Exl3Codebook::Mul1, PlaneDtype::F32, PlaneDtype::F16, rng);
	padded.finalize();
	CHECK(padded.N_pad == 256u && padded.bundle.planes[2].layout == PlaneLayout::Tiled2D,
	      "padded fixture uses Tiled2D(128, 1) svh");

	/* validate_bundle: delegates to exl3_validate_bundle */
	CHECK(reg.validate_bundle(aligned.bundle, 256u, 128u, false) == 0, "valid aligned bundle");
	CHECK(reg.validate_bundle(padded.bundle, 256u, 200u, false) == 0, "valid padded bundle");
	CHECK(reg.validate_bundle(aligned.bundle, 256u, 128u, true) == 0, "valid expert bundle");
	CHECK(reg.validate_bundle(padded.bundle, 256u, 100u, false) == -EINVAL, "N_pad - R >= 128 rejected");
	CHECK(reg.validate_bundle(aligned.bundle, 255u, 128u, false) == -EINVAL, "K % 128 != 0 rejected");
	WeightBundle bad = aligned.bundle;
	bad.n_planes = 2u;
	CHECK(reg.validate_bundle(bad, 256u, 128u, false) == -EINVAL, "n_planes != 3 rejected");
	bad = aligned.bundle;
	bad.group_size = 64u;
	CHECK(reg.validate_bundle(bad, 256u, 128u, false) == -EINVAL, "group_size != 128 rejected");
	bad = aligned.bundle;
	bad.format_meta[0] = 5u; /* half-bit width with the mcg codebook */
	bad.bits           = 2u;
	bad.format_flags  |= kExl3FlagHalfBit;
	CHECK(reg.validate_bundle(bad, 256u, 128u, false) == -EINVAL, "half-bit width with mcg rejected");
	bad = aligned.bundle;
	bad.planes[0].dtype = PlaneDtype::U8;
	CHECK(reg.validate_bundle(bad, 256u, 128u, false) == -EINVAL, "non-I16 trellis rejected");
	bad = aligned.bundle;
	bad.planes[2].layout = PlaneLayout::Tiled2D;
	CHECK(reg.validate_bundle(bad, 256u, 128u, false) == -EINVAL, "Tiled2D svh with N_pad == R rejected");

	/* supports_weight */
	MetalWeight mw = aligned.upload(dev);
	CHECK(reg.supports_weight(mw), "aligned EXL3 MetalWeight supported");
	MetalWeight mwp = padded.upload(dev);
	CHECK(reg.supports_weight(mwp), "padded EXL3 MetalWeight supported");
	{
		MetalWeight t = mw;
		t.format_meta[1] = 256u;
		CHECK(!reg.supports_weight(t), "N_pad inconsistent with R rejected");
		t = mw;
		t.format_meta[0] = 5u;
		CHECK(!reg.supports_weight(t), "half-bit halves with mcg rejected");
		t = mw;
		t.plane_layouts[2] = PlaneLayout::RowMajor;
		CHECK(!reg.supports_weight(t), "svh layout RowMajor rejected");
		t = mw;
		t.tile_row_phase[2] = 1u;
		CHECK(!reg.supports_weight(t), "non-zero tile_row_phase rejected");
		t = mw;
		t.K = 250u;
		CHECK(!reg.supports_weight(t), "K % 128 != 0 rejected");
		t = mw;
		t.bufs[1] = nil;
		CHECK(!reg.supports_weight(t), "missing suh buffer rejected");
	}
	{
		id<MTLBuffer> small = new_buf(dev, nullptr, 16u);
		MetalWeight t = mw;
		t.bufs[0] = small; /* shorter than the K x N_pad trellis */
		CHECK(!reg.supports_weight(t), "short trellis buffer rejected");
		[small release];
	}

	/* supports_expert_weight */
	Exl3Experts ex;
	ex.init(256u, 128u, 3u, 6u, Exl3Codebook::Inst3, PlaneDtype::F16, PlaneDtype::F16, false, rng);
	MetalExpertWeight me = ex.upload_slice(dev, 0u, 3u);
	CHECK(reg.supports_expert_weight(me), "EXL3 expert slab supported");
	{
		MetalExpertWeight empty = ex.upload_slice(dev, 0u, 0u);
		CHECK(empty.n_experts == 0u && reg.supports_expert_weight(empty),
		      "metadata-only (empty slice) EXL3 expert supported");
		empty.release();
		MetalExpertWeight t = me;
		t.expert_stride[0] = 64u;
		CHECK(!reg.supports_expert_weight(t), "under-sized trellis expert_stride rejected");
		t = me;
		t.expert_stride[2] = 2u;
		CHECK(!reg.supports_expert_weight(t), "under-sized svh expert_stride rejected");
		t = me;
		t.n_experts = 4u;
		CHECK(!reg.supports_expert_weight(t), "expert count beyond the buffers rejected");
	}
	Exl3Experts exs;
	exs.init(256u, 128u, 3u, 8u, Exl3Codebook::Mcg, PlaneDtype::BF16, PlaneDtype::F32, true, rng);
	MetalExpertWeight mes = exs.upload_slice(dev, 1u, 3u);
	CHECK(mes.expert_stride[1] == 0u && reg.supports_expert_weight(mes),
	      "shared suh (expert_stride == 0) EXL3 expert supported");

	/* embedding lookup is not an EXL3 operation */
	{
		const int32_t tok = 0;
		id<MTLBuffer> out = new_buf(dev, nullptr, 256u * sizeof(float));
		CHECK(reg.encode_embed(nil, mw, &tok, nil, out, 1u, 256u) == -ENOTSUP,
		      "EXL3 encode_embed must be -ENOTSUP");
		[out release];
	}

	/* encode_matmul argument / path guards */
	{
		std::vector<float> x(8u * 256u, 0.25f);
		id<MTLBuffer> xb = new_buf(dev, x.data(), x.size() * sizeof(float));
		id<MTLBuffer> yb = new_buf(dev, nullptr, 8u * 128u * sizeof(float));
		id<MTLBuffer> dummy = new_buf(dev, nullptr, 64u);
		int rc_zero = -1, rc_mpp = 0, rc_short = 0;
		gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
			rc_zero  = reg.encode_matmul(enc, xb, 0u, 0u, mw, nil, dummy, yb);
			rc_mpp   = reg_no_mpp.encode_matmul(enc, xb, 0u, 8u, mw, nil, dummy, yb, MatmulPath::Mpp);
			rc_short = reg.encode_matmul(enc, xb, 0u, 9u, mw, nil, dummy, yb, MatmulPath::Wmma);
			return 0;
		});
		CHECK(rc_zero == 0, "n_tokens == 0 is a no-op");
		CHECK(rc_mpp == -ENOTSUP, "Mpp without a Metal 4 library must be -ENOTSUP");
		CHECK(rc_short == -EINVAL, "x / y buffers shorter than n_tokens rows rejected");
		[xb release];
		[yb release];
		[dummy release];
	}

	(void)lib31;
	mw.release();
	mwp.release();
	me.release();
	mes.release();
	std::printf("[PASS] exl3_metal_registry_and_validation\n");
}

/* -------------------------------------------------------------------------- */
/* 3. Dense matmul parity                                                     */
/* -------------------------------------------------------------------------- */

struct MatmulCase {
	uint32_t     K, R, halves;
	Exl3Codebook cb;
	PlaneDtype   suh_dt, svh_dt;
};

void test_matmul_parity(id<MTLDevice> dev,
			id<MTLCommandQueue> queue,
			const MetalQuantRegistry &reg,
			bool have_mpp)
{
	std::vector<MatmulCase> cases;
	const PlaneDtype dts[3] = {PlaneDtype::F16, PlaneDtype::BF16, PlaneDtype::F32};
	uint32_t dt_rot = 0u;
	auto add = [&](uint32_t K, uint32_t R, uint32_t halves, Exl3Codebook cb) {
		cases.push_back({K, R, halves, cb, dts[dt_rot % 3u], dts[(dt_rot / 3u + dt_rot) % 3u]});
		dt_rot++;
	};
	/* every codebook x representative whole widths (2, 3, 4, 6, 8 bpw) ... */
	for (Exl3Codebook cb : {Exl3Codebook::Inst3, Exl3Codebook::Mcg, Exl3Codebook::Mul1}) {
		for (uint32_t halves : {4u, 6u, 8u, 12u, 16u})
			add(256u, 128u, halves, cb);
	}
	/* ... and the half-bit widths (1.5, 2.5, 3.5 bpw, mul1 only) */
	for (uint32_t halves : {3u, 5u, 7u})
		add(256u, 128u, halves, Exl3Codebook::Mul1);
	/* padded N_pad > R (R = 200 -> N_pad = 256), 3 K macro-steps, every codebook */
	add(384u, 200u, 8u, Exl3Codebook::Inst3);
	add(384u, 200u, 8u, Exl3Codebook::Mcg);
	add(384u, 200u, 5u, Exl3Codebook::Mul1);
	add(256u, 129u, 16u, Exl3Codebook::Mcg);
	add(128u, 130u, 4u, Exl3Codebook::Mul1);
	/* several 128-column blocks and a single K macro-step */
	add(256u, 384u, 8u, Exl3Codebook::Mcg);
	add(256u, 384u, 6u, Exl3Codebook::Inst3);
	add(128u, 128u, 8u, Exl3Codebook::Mul1);
	/* Split-K > 1 shapes (K >= 512 -> total_chunks >= 4) on unpadded & padded R */
	add(1024u, 256u, 8u, Exl3Codebook::Mcg);
	add(1024u, 200u, 5u, Exl3Codebook::Mul1);

	struct PathCase {
		MatmulPath path;
		uint32_t   n;
		bool       matrix_core;
	};
	std::vector<PathCase> paths = {
		{MatmulPath::Scalar, 1u, false}, {MatmulPath::Auto, 4u, false}, {MatmulPath::Scalar, 4u, false},
		{MatmulPath::Scalar, 8u, false}, {MatmulPath::Wmma, 8u, true},  {MatmulPath::Wmma, 32u, true},
		{MatmulPath::Wmma, 65u, true},
	};
	if (have_mpp) {
		paths.push_back({MatmulPath::Mpp, 8u, true});
		paths.push_back({MatmulPath::Mpp, 64u, true});
		paths.push_back({MatmulPath::Mpp, 129u, true});
		paths.push_back({MatmulPath::Auto, 65u, true}); /* Auto selects MMA/MPP by (n_tokens, R) */
	} else {
		paths.push_back({MatmulPath::Auto, 65u, true}); /* ... and MMA without Metal 4 */
	}

	std::mt19937 rng(8301u);
	std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
	id<MTLBuffer> dummy = new_buf(dev, nullptr, 64u);
	const uint32_t max_n = 129u;
	const uint32_t pad_rows = 1u; /* x_byte_offset != 0 on the biased runs */
	double worst_gemv = 0.0, worst_mma = 0.0;
	size_t runs = 0u;

	for (const MatmulCase &c : cases) {
		Exl3Mat m;
		m.generate(c.K, c.R, c.halves, c.cb, c.suh_dt, c.svh_dt, rng);
		m.finalize();
		MetalWeight mw = m.upload(dev);
		CHECK(reg.supports_weight(mw), "matmul EXL3 weight supported");

		std::vector<float> x(static_cast<size_t>(max_n + pad_rows) * c.K);
		for (float &v : x) v = xdist(rng);
		std::vector<float> bias(c.R);
		for (float &v : bias) v = xdist(rng);
		std::vector<float> ref(static_cast<size_t>(max_n + pad_rows) * c.R);
		ref_matmul(m.W, c.R, c.K, x.data(), max_n + pad_rows, ref.data());

		/* the CPU oracle's row dot product agrees with its dequantized matrix (3 sampled rows) */
		for (uint32_t r : {0u, c.R / 2u, c.R - 1u}) {
			const float d = exl3_cpu_ops().dot_row(m.bundle, r, x.data(), c.K);
			CHECK(std::fabs(d - ref[r]) <= 2e-3f, "dot_row must agree with the dequantized reference");
		}

		id<MTLBuffer> x_buf = new_buf(dev, x.data(), x.size() * sizeof(float));
		id<MTLBuffer> b_buf = new_buf(dev, bias.data(), bias.size() * sizeof(float));
		id<MTLBuffer> y_buf = new_buf(dev, nullptr,
					      (static_cast<size_t>(max_n) * c.R + kSentinelTail) * sizeof(float));
		for (const PathCase &pc : paths) {
			for (int with_bias = 0; with_bias < 2; with_bias++) {
				const uint32_t tok_off = (with_bias == 1) ? pad_rows : 0u;
				fill_sentinel(y_buf);
				int rc = 0;
				const bool ok = gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
					return reg.encode_matmul(enc, x_buf, static_cast<size_t>(tok_off) * c.K * sizeof(float),
								 pc.n, mw, with_bias ? b_buf : nil, dummy, y_buf, pc.path);
				}, &rc);
				CHECK(ok, "EXL3 matmul command completed");

				const size_t n_out = static_cast<size_t>(pc.n) * c.R;
				const float *got = static_cast<const float *>([y_buf contents]);
				CHECK(written_exactly(y_buf, n_out),
				      "every output below n_tokens x R written, nothing written past it");
				std::vector<float> want(n_out);
				for (uint32_t t = 0u; t < pc.n; t++) {
					for (uint32_t r = 0u; r < c.R; r++) {
						want[static_cast<size_t>(t) * c.R + r] =
							ref[static_cast<size_t>(tok_off + t) * c.R + r] +
							(with_bias ? bias[r] : 0.0f);
					}
				}
				const Err e = compare(got, want.data(), n_out);
				if (!within(e, pc.matrix_core)) {
					std::fprintf(stderr,
						     "  K=%u R=%u halves=%u cb=%u path=%s n=%u bias=%d: max_abs=%.3e rel_l2=%.3e\n",
						     c.K, c.R, c.halves, static_cast<unsigned>(c.cb),
						     matmul_path_name(pc.path), pc.n, with_bias, e.max_abs, e.rel_l2);
				}
				CHECK(within(e, pc.matrix_core), "EXL3 matmul parity vs the CPU oracle");
				(pc.matrix_core ? worst_mma : worst_gemv) = std::max(pc.matrix_core ? worst_mma : worst_gemv,
										     e.rel_l2);
				runs++;
			}
		}
		[x_buf release];
		[b_buf release];
		[y_buf release];
		mw.release();
	}
	[dummy release];
	std::printf("[PASS] exl3_metal_matmul_parity (%zu weights x %zu path/size cases x bias on/off = %zu runs, GEMV rel_l2=%.2e, matrix-core rel_l2=%.2e%s)\n",
		    cases.size(), paths.size(), runs, worst_gemv, worst_mma, have_mpp ? ", MPP included" : ", MPP unavailable");
}

/* -------------------------------------------------------------------------- */
/* 4. MoE                                                                     */
/* -------------------------------------------------------------------------- */

struct MoeShape {
	uint32_t K;       /* d_model: gate/up reduction length */
	uint32_t d_ff;    /* d_ff_exp */
	uint32_t R_down;  /* down output columns (d_model) */
	bool     fused;
	bool     shared_down_suh;
};

/* Reference gate/up activation of (token, expert) pairs and the weighted down reduction. */
struct MoeFixture {
	MoeShape     sh;
	uint32_t     E = 4u;
	Exl3Experts  gate, up, down; /* fused: `gate` holds [gate | up] columns, `up` is unused */
	std::vector<float> Wg, Wu;   /* per-expert dense [d_ff, K] gate / up, flattened per expert */

	void init(const MoeShape &s, std::mt19937 &rng)
	{
		sh = s;
		if (s.fused) {
			gate.init(s.K, 2u * s.d_ff, E, 8u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16, false, rng);
		} else {
			gate.init(s.K, s.d_ff, E, 6u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::BF16, false, rng);
			/* heterogeneous up: different width, codebook, and scale dtypes */
			up.init(s.K, s.d_ff, E, 5u, Exl3Codebook::Mul1, PlaneDtype::BF16, PlaneDtype::F32, false, rng);
		}
		down.init(s.d_ff, s.R_down, E, 7u, Exl3Codebook::Mul1, PlaneDtype::F32, PlaneDtype::F16,
			  s.shared_down_suh, rng);
	}

	/* dense [d_ff, K] gate / up weights of expert e */
	void gate_up_dense(uint32_t e, std::vector<float> &g, std::vector<float> &u) const
	{
		const std::vector<float> &wg = gate.mats[e]->W;
		g.assign(wg.begin(), wg.begin() + static_cast<size_t>(sh.d_ff) * sh.K);
		if (sh.fused)
			u.assign(wg.begin() + static_cast<size_t>(sh.d_ff) * sh.K, wg.end());
		else
			u = up.mats[e]->W;
	}
};

void test_moe_decode_parity(id<MTLDevice> dev, id<MTLCommandQueue> queue, const MetalQuantRegistry &reg)
{
	const MoeShape shapes[] = {
		{256u, 128u, 256u, false, false}, /* separate, heterogeneous gate / up */
		{256u, 128u, 200u, false, true},  /* padded down (R = 200 -> N_pad = 256), shared down suh */
		{256u, 128u, 256u, true,  false}, /* fused gate_up, one block per half */
		{256u, 256u, 128u, true,  true},  /* fused gate_up, two blocks per half */
		{384u, 256u, 256u, false, false}, /* three K macro-steps, two column blocks */
		{512u, 512u, 512u, false, false}, /* Split-K > 1 separate heterogeneous gate/up + down */
		{512u, 512u, 300u, true,  true},  /* Split-K > 1 fused gate/up + padded down + shared suh */
	};
	const uint32_t exp_start = 1u, exp_end = 3u; /* local experts [1, 3) of 4 */
	const uint32_t n_tokens = 4u, top_k = 2u;
	/* token 0: {0 remote, 1}; token 1: {2, 1}; token 2: {0, 3} all remote; token 3: {2, -1 invalid} */
	const std::vector<int32_t> expert_ids = {0, 1, 2, 1, 0, 3, 2, -1};
	const std::vector<float>   expert_wts = {0.6f, 0.4f, 0.7f, 0.3f, 0.5f, 0.5f, 0.9f, 0.1f};

	std::mt19937 rng(8401u);
	std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
	for (const MoeShape &sh : shapes) {
		MoeFixture fx;
		fx.init(sh, rng);
		MetalExpertWeight mg = fx.gate.upload_slice(dev, exp_start, exp_end);
		MetalExpertWeight mu = sh.fused ? MetalExpertWeight{} : fx.up.upload_slice(dev, exp_start, exp_end);
		MetalExpertWeight md = fx.down.upload_slice(dev, exp_start, exp_end);
		CHECK(reg.supports_expert_weight(mg) && reg.supports_expert_weight(md) &&
		      (sh.fused || reg.supports_expert_weight(mu)), "MoE EXL3 expert weights supported");

		std::vector<float> x(static_cast<size_t>(n_tokens) * sh.K);
		for (float &v : x) v = xdist(rng);
		id<MTLBuffer> x_buf   = new_buf(dev, x.data(), x.size() * sizeof(float));
		id<MTLBuffer> eid_buf = new_buf(dev, expert_ids.data(), expert_ids.size() * sizeof(int32_t));
		id<MTLBuffer> ew_buf  = new_buf(dev, expert_wts.data(), expert_wts.size() * sizeof(float));
		const size_t n_act = static_cast<size_t>(n_tokens) * top_k * sh.d_ff;
		const size_t n_out = static_cast<size_t>(n_tokens) * sh.R_down;
		id<MTLBuffer> act_buf = new_buf(dev, nullptr, (n_act + kSentinelTail) * sizeof(float));
		id<MTLBuffer> out_buf = new_buf(dev, nullptr, (n_out + kSentinelTail) * sizeof(float));
		std::memset([act_buf contents], 0, [act_buf length]);
		fill_sentinel(out_buf);

		int rc1 = 0, rc2 = 0, rc_bad1 = 0, rc_bad2 = 0;
		const bool ok = gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
			MetalExpertWeight empty{};
			rc_bad1 = reg.encode_moe_gate_up(enc, x_buf, mg, sh.fused ? empty : mu, sh.fused, eid_buf, act_buf,
							 0x10000u, 0x10000u, sh.K, sh.d_ff, exp_start, exp_end);
			rc_bad2 = reg.encode_moe_down(enc, act_buf, md, eid_buf, ew_buf, out_buf, 0x10000u, 0x10000u,
						      sh.d_ff, sh.R_down, exp_start, exp_end);
			rc1 = reg.encode_moe_gate_up(enc, x_buf, mg, sh.fused ? empty : mu, sh.fused, eid_buf, act_buf,
						     n_tokens, top_k, sh.K, sh.d_ff, exp_start, exp_end);
			rc2 = reg.encode_moe_down(enc, act_buf, md, eid_buf, ew_buf, out_buf, n_tokens, top_k, sh.d_ff,
						  sh.R_down, exp_start, exp_end);
			return 0;
		});
		CHECK(rc_bad1 == -EINVAL && rc_bad2 == -EINVAL, "n_tokens * top_k uint32 overflow rejected");
		CHECK(ok && rc1 == 0 && rc2 == 0, "EXL3 MoE decode gate_up + down completed");

		/* reference */
		std::vector<float> ref_act(n_act, 0.0f), ref_out(n_out, 0.0f);
		std::vector<std::vector<float>> gd(4), ud(4);
		for (uint32_t e = exp_start; e < exp_end; e++)
			fx.gate_up_dense(e, gd[e], ud[e]);
		std::vector<float> g(sh.d_ff), u(sh.d_ff);
		for (uint32_t tk = 0u; tk < n_tokens * top_k; tk++) {
			const int eid = expert_ids[tk];
			if (eid < static_cast<int>(exp_start) || eid >= static_cast<int>(exp_end))
				continue;
			const uint32_t t = tk / top_k;
			ref_matmul(gd[eid], sh.d_ff, sh.K, x.data() + static_cast<size_t>(t) * sh.K, 1u, g.data());
			ref_matmul(ud[eid], sh.d_ff, sh.K, x.data() + static_cast<size_t>(t) * sh.K, 1u, u.data());
			for (uint32_t r = 0u; r < sh.d_ff; r++)
				ref_act[static_cast<size_t>(tk) * sh.d_ff + r] = silu_ref(g[r]) * u[r];
		}
		std::vector<float> dn(sh.R_down);
		for (uint32_t t = 0u; t < n_tokens; t++) {
			for (uint32_t s = 0u; s < top_k; s++) {
				const uint32_t tk = t * top_k + s;
				const int eid = expert_ids[tk];
				if (eid < static_cast<int>(exp_start) || eid >= static_cast<int>(exp_end))
					continue;
				ref_matmul(fx.down.mats[eid]->W, sh.R_down, sh.d_ff,
					   ref_act.data() + static_cast<size_t>(tk) * sh.d_ff, 1u, dn.data());
				for (uint32_t r = 0u; r < sh.R_down; r++)
					ref_out[static_cast<size_t>(t) * sh.R_down + r] += expert_wts[tk] * dn[r];
			}
		}

		const float *got_act = static_cast<const float *>([act_buf contents]);
		const float *got_out = static_cast<const float *>([out_buf contents]);
		const Err ea = compare(got_act, ref_act.data(), n_act);
		const Err eo = compare(got_out, ref_out.data(), n_out);
		CHECK(written_exactly(out_buf, n_out), "moe_down writes every (token, column) exactly once (zeros for remote tokens)");
		for (size_t i = n_act; i < n_act + kSentinelTail; i++)
			CHECK(got_act[i] == 0.0f, "moe_gate_up wrote past n_tokens * top_k * d_ff_exp");
		if (!within(ea, false) || !within(eo, false)) {
			std::fprintf(stderr, "  MoE shape K=%u d_ff=%u R_down=%u fused=%d: act max_abs=%.3e rel_l2=%.3e, out max_abs=%.3e rel_l2=%.3e\n",
				     sh.K, sh.d_ff, sh.R_down, sh.fused, ea.max_abs, ea.rel_l2, eo.max_abs, eo.rel_l2);
		}
		CHECK(within(ea, false), "moe_gate_up_swiglu_exl3 parity vs the CPU oracle");
		CHECK(within(eo, false), "moe_down_weighted_reduce_exl3 parity vs the CPU oracle");

		/* fused gate_up with d_ff_exp % 128 != 0 cannot be addressed in whole Hadamard blocks */
		if (sh.fused) {
			int rc_unaligned = 0;
			gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
				MetalExpertWeight empty{};
				rc_unaligned = reg.encode_moe_gate_up(enc, x_buf, mg, empty, true, eid_buf, act_buf, n_tokens,
								      top_k, sh.K, sh.d_ff - 64u, exp_start, exp_end);
				return 0;
			});
			CHECK(rc_unaligned == -EINVAL, "fused gate_up with d_ff_exp % 128 != 0 must be -EINVAL");
		}

		[x_buf release];
		[eid_buf release];
		[ew_buf release];
		[act_buf release];
		[out_buf release];
		mg.release();
		mu.release();
		md.release();
	}
	std::printf("[PASS] exl3_metal_moe_decode_parity (%zu shapes: separate/fused gate_up, shared/per-expert suh, padded down)\n",
		    sizeof(shapes) / sizeof(shapes[0]));
}

void test_moe_grouped_parity(id<MTLDevice> dev,
			     id<MTLCommandQueue> queue,
			     const MetalQuantRegistry &reg,
			     bool have_mpp)
{
	const MoeShape shapes[] = {
		{256u, 128u, 256u, false, false},
		{256u, 256u, 200u, true,  true},  /* fused, two blocks, padded down, shared down suh */
		{256u, 128u, 192u, false, false}, /* odd grouped grid.x = ceil(192/64) = 3 */
		{384u, 128u, 128u, true,  false},
	};
	struct PathRun {
		MatmulPath path;
		uint32_t   tile_m;
	};
	std::vector<PathRun> runs = {{MatmulPath::Wmma, METAL_MATMUL_BM_MMA}};
	if (have_mpp)
		runs.push_back({MatmulPath::Mpp, METAL_MATMUL_BM_MPP});

	const uint32_t exp_start = 1u, exp_end = 4u; /* local experts 1..3 of E = 6 */
	const uint32_t n_tokens = 420u, top_k = 2u;
	std::mt19937 rng(8501u);
	std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);

	std::vector<int32_t> ids(static_cast<size_t>(n_tokens) * top_k);
	for (int32_t &id : ids)
		id = static_cast<int32_t>(rng() % 6u); /* experts 0 and 4, 5 are remote */

	for (const MoeShape &sh : shapes) {
		MoeFixture fx;
		fx.E = 6u;
		fx.init(sh, rng);
		MetalExpertWeight mg = fx.gate.upload_slice(dev, exp_start, exp_end);
		MetalExpertWeight mu = sh.fused ? MetalExpertWeight{} : fx.up.upload_slice(dev, exp_start, exp_end);
		MetalExpertWeight md = fx.down.upload_slice(dev, exp_start, exp_end);
		CHECK(reg.supports_expert_weight(mg) && reg.supports_expert_weight(md), "grouped EXL3 weights supported");

		std::vector<float> x(static_cast<size_t>(n_tokens) * sh.K);
		for (float &v : x) v = xdist(rng);

		for (const PathRun &pr : runs) {
			MoeGroupCpuResult g;
			CHECK(moe_group_tokens_cpu(ids.data(), n_tokens, top_k, exp_start, exp_end, pr.tile_m, g) == 0,
			      "host grouping oracle");
			const uint32_t rows = g.total_routed;
			for (uint32_t le = 0u; le < exp_end - exp_start; le++)
				CHECK(g.expert_counts[le] > pr.tile_m, "every local expert spans more than one tile");
			CHECK(g.tile_map.size() > (exp_end - exp_start), "fixture exercises multi-tile experts");

			std::vector<float> sx(static_cast<size_t>(rows) * sh.K);
			for (uint32_t i = 0u; i < rows; i++)
				std::memcpy(sx.data() + static_cast<size_t>(i) * sh.K,
					    x.data() + static_cast<size_t>(g.sorted_tok_idx[i]) * sh.K, sh.K * sizeof(float));
			std::vector<MetalMoeTileDesc> tiles(g.tile_map.size());
			static_assert(sizeof(MetalMoeTileDesc) == sizeof(MoeGroupTileDesc), "tile layout");
			std::memcpy(tiles.data(), g.tile_map.data(), tiles.size() * sizeof(MetalMoeTileDesc));
			MetalMoeIndirectArgs ia{};
			ia.gate_up[0] = (sh.d_ff + 63u) / 64u;
			ia.gate_up[1] = static_cast<uint32_t>(tiles.size());
			ia.gate_up[2] = 1u;
			ia.down[0]    = (sh.R_down + 63u) / 64u;
			ia.down[1]    = static_cast<uint32_t>(tiles.size());
			ia.down[2]    = 1u;

			/* reference gate/up activations, then down outputs from those reference activations */
			std::vector<float> ref_act(static_cast<size_t>(rows) * sh.d_ff), ref_out(static_cast<size_t>(rows) * sh.R_down);
			std::vector<float> g_row(sh.d_ff), u_row(sh.d_ff);
			std::vector<std::vector<float>> gd(exp_end), ud(exp_end);
			for (uint32_t e = exp_start; e < exp_end; e++)
				fx.gate_up_dense(e, gd[e], ud[e]);
			for (uint32_t le = 0u; le < exp_end - exp_start; le++) {
				const uint32_t e = exp_start + le;
				for (uint32_t i = g.expert_offsets[le]; i < g.expert_offsets[le + 1u]; i++) {
					ref_matmul(gd[e], sh.d_ff, sh.K, sx.data() + static_cast<size_t>(i) * sh.K, 1u, g_row.data());
					ref_matmul(ud[e], sh.d_ff, sh.K, sx.data() + static_cast<size_t>(i) * sh.K, 1u, u_row.data());
					for (uint32_t r = 0u; r < sh.d_ff; r++)
						ref_act[static_cast<size_t>(i) * sh.d_ff + r] = silu_ref(g_row[r]) * u_row[r];
					ref_matmul(fx.down.mats[e]->W, sh.R_down, sh.d_ff, ref_act.data() + static_cast<size_t>(i) * sh.d_ff,
						   1u, ref_out.data() + static_cast<size_t>(i) * sh.R_down);
				}
			}

			id<MTLBuffer> sx_buf   = new_buf(dev, sx.data(), sx.size() * sizeof(float));
			id<MTLBuffer> tm_buf   = new_buf(dev, tiles.data(), tiles.size() * sizeof(MetalMoeTileDesc));
			id<MTLBuffer> ia_buf   = new_buf(dev, &ia, sizeof(ia));
			id<MTLBuffer> act_buf  = new_buf(dev, nullptr, (ref_act.size() + kSentinelTail) * sizeof(float));
			id<MTLBuffer> in_act   = new_buf(dev, ref_act.data(), ref_act.size() * sizeof(float));
			id<MTLBuffer> out_buf  = new_buf(dev, nullptr, (ref_out.size() + kSentinelTail) * sizeof(float));
			fill_sentinel(act_buf);
			fill_sentinel(out_buf);

			int rc1 = 0, rc2 = 0, rc_scalar = 0;
			MetalExpertWeight empty{};
			const bool ok = gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
				rc_scalar = reg.encode_moe_grouped_gate_up(enc, sx_buf, mg, sh.fused ? empty : mu, sh.fused, tm_buf,
									   ia_buf, act_buf, sh.K, sh.d_ff, MatmulPath::Scalar);
				rc1 = reg.encode_moe_grouped_gate_up(enc, sx_buf, mg, sh.fused ? empty : mu, sh.fused, tm_buf,
								     ia_buf, act_buf, sh.K, sh.d_ff, pr.path);
				rc2 = reg.encode_moe_grouped_down(enc, in_act, md, tm_buf, ia_buf, out_buf, sh.d_ff, sh.R_down,
								  pr.path);
				return 0;
			});
			CHECK(rc_scalar == -ENOTSUP, "grouped EXL3 kernels are matrix-core only (Scalar -> -ENOTSUP)");
			CHECK(ok && rc1 == 0 && rc2 == 0, "grouped EXL3 MoE gate_up + down completed");
			CHECK(written_exactly(act_buf, ref_act.size()), "grouped gate_up wrote exactly the routed rows");
			CHECK(written_exactly(out_buf, ref_out.size()), "grouped down wrote exactly the routed rows");

			const Err ea = compare(static_cast<const float *>([act_buf contents]), ref_act.data(), ref_act.size());
			const Err eo = compare(static_cast<const float *>([out_buf contents]), ref_out.data(), ref_out.size());
			if (!within(ea, true) || !within(eo, true)) {
				std::fprintf(stderr, "  grouped %s K=%u d_ff=%u R_down=%u fused=%d: act max_abs=%.3e rel_l2=%.3e, out max_abs=%.3e rel_l2=%.3e\n",
					     matmul_path_name(pr.path), sh.K, sh.d_ff, sh.R_down, sh.fused, ea.max_abs, ea.rel_l2,
					     eo.max_abs, eo.rel_l2);
			}
			CHECK(within(ea, true), "moe_grouped_gate_up_swiglu_exl3 parity vs the CPU oracle");
			CHECK(within(eo, true), "moe_grouped_down_exl3 parity vs the CPU oracle");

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
	std::printf("[PASS] exl3_metal_moe_grouped_parity (MMA%s, %zu shapes, separate + fused gate_up, multi-tile experts)\n",
		    have_mpp ? " + MPP" : "", sizeof(shapes) / sizeof(shapes[0]));
}

/* -------------------------------------------------------------------------- */
/* 5. End-to-end MetalBackend vs CpuRefBackend                                */
/* -------------------------------------------------------------------------- */

struct SfTensor {
	std::string           name;
	std::string           dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t>  bytes;
};

void write_safetensors_file(const fs::path &path, const std::vector<SfTensor> &tensors)
{
	std::ostringstream oss;
	oss << '{';
	size_t off = 0u;
	for (size_t i = 0u; i < tensors.size(); i++) {
		const auto &t = tensors[i];
		if (i > 0u)
			oss << ',';
		oss << '"' << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
		for (size_t d = 0u; d < t.shape.size(); d++) {
			if (d > 0u)
				oss << ',';
			oss << t.shape[d];
		}
		oss << "],\"data_offsets\":[" << off << ',' << (off + t.bytes.size()) << "]}";
		off += t.bytes.size();
	}
	oss << '}';
	std::string hstr = oss.str();
	while ((hstr.size() % 8u) != 0u)
		hstr.push_back(' ');
	std::ofstream f(path, std::ios::binary);
	const uint64_t hlen = hstr.size();
	f.write(reinterpret_cast<const char *>(&hlen), 8);
	f.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
	for (const auto &t : tensors) {
		if (!t.bytes.empty())
			f.write(reinterpret_cast<const char *>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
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
		path = fs::temp_directory_path() / ("cinder_exl3_metal_test_" + tag + "_" + std::to_string(getpid()));
		std::error_code ec;
		fs::remove_all(path, ec);
		fs::create_directories(path);
	}
	TempDir(const TempDir &) = delete;
	TempDir &operator=(const TempDir &) = delete;
	~TempDir()
	{
		std::error_code ec;
		fs::remove_all(path, ec);
	}
};

const char *plane_dtype_sf_str(PlaneDtype dt)
{
	return dt == PlaneDtype::F32 ? "F32" : (dt == PlaneDtype::F16 ? "F16" : "BF16");
}

void add_float_tensor(std::vector<SfTensor> &list, const std::string &name, const std::vector<uint64_t> &shape,
		      const std::vector<float> &vals, PlaneDtype dt)
{
	SfTensor t;
	t.name  = name;
	t.dtype = plane_dtype_sf_str(dt);
	t.shape = shape;
	t.bytes = encode_vec(vals, dt);
	list.push_back(std::move(t));
}

/* Appends <stem>.{trellis,suh,svh[,mcg|mul1]} with random trellis words and +-[0.5, 1] * mag vectors. */
void add_exl3_projection(std::vector<SfTensor> &list, const std::string &stem, uint32_t R, uint32_t K,
			 uint32_t halves, Exl3Codebook cb, PlaneDtype suh_dt, PlaneDtype svh_dt,
			 std::mt19937 &rng, float mag)
{
	const uint32_t N_pad = ceil_128(R);
	SfTensor tr;
	tr.name  = stem + ".trellis";
	tr.dtype = "I16";
	tr.shape = {K / 16u, N_pad / 16u, 8u * static_cast<uint64_t>(halves)};
	tr.bytes.resize(static_cast<size_t>(exl3_trellis_nbytes(K, N_pad, halves)));
	for (uint8_t &b : tr.bytes)
		b = static_cast<uint8_t>(rng() & 0xFFu);
	list.push_back(std::move(tr));

	std::uniform_real_distribution<float> mdist(0.5f * mag, mag);
	std::vector<float> su(K), sv(N_pad);
	for (float &v : su) v = ((rng() & 1u) ? -1.0f : 1.0f) * mdist(rng);
	for (float &v : sv) v = ((rng() & 1u) ? -1.0f : 1.0f) * mdist(rng);
	add_float_tensor(list, stem + ".suh", {K}, su, suh_dt);
	add_float_tensor(list, stem + ".svh", {N_pad}, sv, svh_dt);
	if (cb == Exl3Codebook::Mcg || cb == Exl3Codebook::Mul1) {
		SfTensor mk;
		mk.name  = stem + (cb == Exl3Codebook::Mcg ? ".mcg" : ".mul1");
		mk.dtype = "F16";
		mk.shape = {0u};
		list.push_back(std::move(mk));
	}
}

uint32_t argmax_f32(const std::vector<float> &v)
{
	uint32_t best = 0u;
	for (uint32_t i = 1u; i < static_cast<uint32_t>(v.size()); i++) {
		if (v[i] > v[best])
			best = i;
	}
	return best;
}

/* Top-1 minus top-2 logit: argmax equality is only demanded when the margin is decisive. */
float top2_margin(const std::vector<float> &v)
{
	float a = -INFINITY, b = -INFINITY;
	for (float x : v) {
		if (x > a) {
			b = a;
			a = x;
		} else if (x > b) {
			b = x;
		}
	}
	return a - b;
}

struct E2eResult {
	std::vector<float> prefill, decode;
};

bool run_backend(ComputeBackend &be, const ModelStore &store, const ModelConfig &cfg, uint32_t n_layers,
		 uint32_t vocab, const std::vector<int32_t> &prefill, int32_t dec_tok, E2eResult &out)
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

/* CpuRefBackend (EXL3 oracle) vs MetalBackend under every selectable matmul path. */
void run_e2e_paths(const char *label, const ModelStore &store, const ModelConfig &cfg, uint32_t n_layers,
		   uint32_t vocab, const std::vector<int32_t> &prefill, int32_t dec_tok, bool have_mpp)
{
	E2eResult cpu;
	{
		auto be = create_cpu_backend();
		CHECK(be != nullptr, "CpuRefBackend created");
		CHECK(run_backend(*be, store, cfg, n_layers, vocab, prefill, dec_tok, cpu), "CPU EXL3 forward pass");
	}
	const MatmulPath paths[] = {MatmulPath::Scalar, MatmulPath::Wmma, MatmulPath::Mpp, MatmulPath::Auto};
	double worst = 0.0;
	for (MatmulPath path : paths) {
		auto mtl = create_metal_backend(nullptr);
		CHECK(mtl != nullptr, "MetalBackend created");
		const int src = mtl->set_matmul_path(path);
		if (path == MatmulPath::Mpp && !have_mpp) {
			CHECK(src == -ENOTSUP, "set_matmul_path(Mpp) must be -ENOTSUP without the Metal 4 library");
			continue;
		}
		CHECK(src == 0, "set_matmul_path");
		E2eResult gpu;
		CHECK(run_backend(*mtl, store, cfg, n_layers, vocab, prefill, dec_tok, gpu), "Metal EXL3 forward pass");

		for (int phase = 0; phase < 2; phase++) {
			const std::vector<float> &c = (phase == 0) ? cpu.prefill : cpu.decode;
			const std::vector<float> &g = (phase == 0) ? gpu.prefill : gpu.decode;
			float max_diff = 0.0f;
			for (uint32_t i = 0u; i < vocab; i++) {
				CHECK(std::isfinite(c[i]) && std::isfinite(g[i]), "EXL3 logits must be finite");
				max_diff = std::max(max_diff, std::fabs(c[i] - g[i]));
			}
			worst = std::max(worst, static_cast<double>(max_diff));
			if (max_diff >= 5e-2f) {
				std::fprintf(stderr, "  %s path=%s %s: max_abs=%.3e\n", label, matmul_path_name(path),
					     phase == 0 ? "prefill" : "decode", max_diff);
			}
			CHECK(max_diff < 5e-2f, "Metal EXL3 logits must match the CPU oracle (max_abs < 5e-2)");
			if (top2_margin(c) > 2.0f * max_diff + 1e-6f)
				CHECK(argmax_f32(c) == argmax_f32(g), "Metal EXL3 argmax token must match the CPU oracle");
		}
	}
	std::printf("[PASS] exl3_metal_e2e_%s (Scalar/Wmma/%sAuto, worst max_abs=%.3e)\n", label,
		    have_mpp ? "Mpp/" : "", worst);
}

void test_e2e_dense(bool have_mpp)
{
	/* 1-layer Qwen3: padded EXL3 lm_head (V = 200 -> N_pad = 256), mixed codebooks / widths / dtypes,
	 * 2-macro-step down projection (FF = 256), 12-token prefill so matrix-core paths engage. */
	const uint32_t V = 200u, D = 128u, FF = 256u, NH = 4u, NKV = 4u, HD = 32u;
	TempDir td("dense");
	std::mt19937 rng(8601u);
	write_text(td.path / "config.json",
		   R"({"model_type":"qwen3","vocab_size":200,"num_hidden_layers":1,"hidden_size":128,"intermediate_size":256,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":32,"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":false,"quantization_config":{"quant_method":"exl3","version":1}})");

	std::vector<SfTensor> ts;
	std::uniform_real_distribution<float> edist(-0.25f, 0.25f);
	std::vector<float> emb(static_cast<size_t>(V) * D);
	for (float &v : emb) v = edist(rng);
	add_float_tensor(ts, "model.embed_tokens.weight", {V, D}, emb, PlaneDtype::BF16);
	add_float_tensor(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f), PlaneDtype::BF16);
	const std::string p0 = "model.layers.0.";
	add_float_tensor(ts, p0 + "input_layernorm.weight", {D}, std::vector<float>(D, 1.0f), PlaneDtype::BF16);
	add_float_tensor(ts, p0 + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 1.0f), PlaneDtype::BF16);
	add_float_tensor(ts, p0 + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f), PlaneDtype::BF16);
	add_float_tensor(ts, p0 + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f), PlaneDtype::BF16);

	add_exl3_projection(ts, p0 + "self_attn.q_proj", NH * HD, D, 8u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16, rng, 0.3f);
	add_exl3_projection(ts, p0 + "self_attn.k_proj", NKV * HD, D, 8u, Exl3Codebook::Mcg, PlaneDtype::BF16, PlaneDtype::F16, rng, 0.3f);
	add_exl3_projection(ts, p0 + "self_attn.v_proj", NKV * HD, D, 6u, Exl3Codebook::Inst3, PlaneDtype::F16, PlaneDtype::F32, rng, 0.3f);
	add_exl3_projection(ts, p0 + "self_attn.o_proj", D, NH * HD, 5u, Exl3Codebook::Mul1, PlaneDtype::F16, PlaneDtype::F16, rng, 0.3f);
	add_exl3_projection(ts, p0 + "mlp.gate_proj", FF, D, 5u, Exl3Codebook::Mul1, PlaneDtype::F16, PlaneDtype::BF16, rng, 0.3f);
	add_exl3_projection(ts, p0 + "mlp.up_proj", FF, D, 8u, Exl3Codebook::Mcg, PlaneDtype::F32, PlaneDtype::F16, rng, 0.3f);
	add_exl3_projection(ts, p0 + "mlp.down_proj", D, FF, 8u, Exl3Codebook::Inst3, PlaneDtype::F16, PlaneDtype::F16, rng, 0.3f);
	add_exl3_projection(ts, "lm_head", V, D, 6u, Exl3Codebook::Inst3, PlaneDtype::F16, PlaneDtype::F16, rng, 0.35f);
	write_safetensors_file(td.path / "model.safetensors", ts);

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
	ModelConfig cfg;
	CHECK(store->parse_model_config(cfg, &err) == 0, err.c_str());
	const std::vector<int32_t> prefill = {1, 17, 42, 99, 7, 150, 63, 28, 5, 120, 77, 190};
	run_e2e_paths("dense", *store, cfg, 1u, V, prefill, 11, have_mpp);
}

void test_e2e_qwen35_moe(bool have_mpp)
{
	/* 1-layer qwen35moe (full attention + 4 per-expert EXL3 routed experts, d_ff_exp = 256 -> two
	 * 128-column blocks per expert projection, top-2 routing + gated shared expert). A 12-token
	 * prefill takes the token-grouped MoE path on matrix-core paths; the 1-token decode the
	 * per-token kernels. */
	const uint32_t V = 128u, D = 128u, NH = 4u, NKV = 4u, HD = 32u;
	const uint32_t NE = 4u, DFF_E = 256u, DFF_S = 128u;
	TempDir td("q35moe");
	std::mt19937 rng(8602u);
	const std::string tc_json =
		R"({"model_type":"qwen3_5_moe_text","vocab_size":128,"num_hidden_layers":1,"hidden_size":128,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":32,"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true,"full_attention_interval":1,"num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":256,"shared_expert_intermediate_size":128,"layer_types":["full_attention"]})";
	write_text(td.path / "config.json",
		   std::string(R"({"model_type":"qwen3_5_moe","text_config":)") + tc_json +
			   R"(,"quantization_config":{"quant_method":"exl3","version":1}})");

	std::vector<SfTensor> ts;
	std::uniform_real_distribution<float> edist(-0.25f, 0.25f);
	std::vector<float> emb(static_cast<size_t>(V) * D);
	for (float &v : emb) v = edist(rng);
	add_float_tensor(ts, "language_model.model.embed_tokens.weight", {V, D}, emb, PlaneDtype::BF16);
	add_float_tensor(ts, "language_model.model.norm.weight", {D}, std::vector<float>(D, 0.05f), PlaneDtype::BF16);
	const std::string p0 = "language_model.model.layers.0.";
	add_float_tensor(ts, p0 + "input_layernorm.weight", {D}, std::vector<float>(D, 0.05f), PlaneDtype::BF16);
	add_float_tensor(ts, p0 + "post_attention_layernorm.weight", {D}, std::vector<float>(D, -0.05f), PlaneDtype::BF16);
	add_float_tensor(ts, p0 + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 0.0f), PlaneDtype::BF16);
	add_float_tensor(ts, p0 + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 0.0f), PlaneDtype::BF16);

	add_exl3_projection(ts, p0 + "self_attn.q_proj", 2u * NH * HD, D, 8u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16, rng, 0.25f);
	add_exl3_projection(ts, p0 + "self_attn.k_proj", NKV * HD, D, 8u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16, rng, 0.25f);
	add_exl3_projection(ts, p0 + "self_attn.v_proj", NKV * HD, D, 8u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16, rng, 0.25f);
	add_exl3_projection(ts, p0 + "self_attn.o_proj", D, NH * HD, 5u, Exl3Codebook::Mul1, PlaneDtype::F16, PlaneDtype::F16, rng, 0.25f);

	std::vector<float> gate_w(static_cast<size_t>(NE) * D);
	for (float &v : gate_w) v = edist(rng);
	add_float_tensor(ts, p0 + "mlp.gate.weight", {NE, D}, gate_w, PlaneDtype::BF16);
	for (uint32_t e = 0u; e < NE; e++) {
		const std::string ep = p0 + "mlp.experts." + std::to_string(e) + ".";
		add_exl3_projection(ts, ep + "gate_proj", DFF_E, D, 6u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16, rng, 0.25f);
		add_exl3_projection(ts, ep + "up_proj", DFF_E, D, 6u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16, rng, 0.25f);
		add_exl3_projection(ts, ep + "down_proj", D, DFF_E, 5u, Exl3Codebook::Mul1, PlaneDtype::F16, PlaneDtype::F16, rng, 0.25f);
	}
	add_float_tensor(ts, p0 + "mlp.shared_expert_gate.weight", {1u, D}, std::vector<float>(D, 0.02f), PlaneDtype::BF16);
	add_exl3_projection(ts, p0 + "mlp.shared_expert.gate_proj", DFF_S, D, 8u, Exl3Codebook::Inst3, PlaneDtype::F16, PlaneDtype::F16, rng, 0.25f);
	add_exl3_projection(ts, p0 + "mlp.shared_expert.up_proj", DFF_S, D, 8u, Exl3Codebook::Inst3, PlaneDtype::F16, PlaneDtype::F16, rng, 0.25f);
	add_exl3_projection(ts, p0 + "mlp.shared_expert.down_proj", D, DFF_S, 8u, Exl3Codebook::Inst3, PlaneDtype::F16, PlaneDtype::F16, rng, 0.25f);
	write_safetensors_file(td.path / "model.safetensors", ts);

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
	ModelConfig cfg;
	CHECK(store->parse_model_config(cfg, &err) == 0, err.c_str());
	CHECK(cfg.arch == ArchKind::Qwen35Moe && cfg.tied_embeddings, "Qwen35Moe config must parse with tied embeddings");
	const std::vector<int32_t> prefill = {3, 19, 51, 88, 101, 6, 72, 33, 14, 120, 45, 9};
	run_e2e_paths("qwen35moe", *store, cfg, 1u, V, prefill, 23, have_mpp);
}

void test_e2e_fused_pairs(bool have_mpp)
{
	/* 2-layer hybrid MoE checkpoint exercising all 4 non-row-sliceable fused-pair EXL3
	 * projections (qsa.idx_qk, shared_gate_up, linear_attn.qkvz, linear_attn.ba) across
	 * MetalBackend vs CpuRefBackend on paged KV (engaging QSA sparse attention + split_pair_rows). */
	const uint32_t V = 128u, D = 128u, NH = 4u, NKV = 4u, HD = 32u;
	const uint32_t NE = 4u, DFF_E = 128u, DFF_S = 128u;
	const uint32_t IDX_NH = 2u, IDX_HD = 128u;
	const uint32_t SSM_KH = 2u, SSM_KD = 64u, SSM_VH = 64u, SSM_VD = 4u;
	const uint32_t SSM_INNER = SSM_VH * SSM_VD;
	const uint32_t SSM_QKV = 2u * SSM_KH * SSM_KD + SSM_INNER;
	TempDir td("fused_pairs");
	std::mt19937 rng(8609u);

	const std::string tc_json =
		R"({"model_type":"qwen3_5_moe_text","vocab_size":128,"num_hidden_layers":2,"hidden_size":128,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":32,"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true,"full_attention_interval":2,"num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":128,"shared_expert_intermediate_size":128,"indexer_n_heads":2,"indexer_kv_heads":1,"indexer_head_dim":128,"indexer_budget":8,"indexer_compress_ratio":2,"linear_num_key_heads":2,"linear_key_head_dim":64,"linear_num_value_heads":64,"linear_value_head_dim":4,"linear_conv_kernel_dim":4,"layer_types":["full_attention","linear_attention"]})";
	write_text(td.path / "config.json",
	           std::string(R"({"model_type":"qwen3_5_moe","text_config":)") + tc_json +
	                   R"(,"quantization_config":{"quant_method":"exl3","version":1}})");

	std::vector<SfTensor> ts;
	std::uniform_real_distribution<float> edist(-0.25f, 0.25f);
	std::vector<float> emb(static_cast<size_t>(V) * D);
	for (float &v : emb)
		v = edist(rng);
	add_float_tensor(ts, "language_model.model.embed_tokens.weight", {V, D}, emb,
	                 PlaneDtype::BF16);
	add_float_tensor(ts, "language_model.model.norm.weight", {D}, std::vector<float>(D, 0.05f),
	                 PlaneDtype::BF16);

	auto add_moe = [&](const std::string &p) {
		std::vector<float> gate_w(NE * D);
		for (float &v : gate_w)
			v = edist(rng);
		add_float_tensor(ts, p + "mlp.gate.weight", {NE, D}, gate_w, PlaneDtype::BF16);
		for (uint32_t e = 0u; e < NE; e++) {
			const std::string pe = p + "mlp.experts." + std::to_string(e) + ".";
			add_exl3_projection(ts, pe + "gate_proj", DFF_E, D, 6u, Exl3Codebook::Mcg,
			                    PlaneDtype::F16, PlaneDtype::F16, rng, 0.1f);
			add_exl3_projection(ts, pe + "up_proj", DFF_E, D, 6u, Exl3Codebook::Mcg,
			                    PlaneDtype::F16, PlaneDtype::F16, rng, 0.1f);
			add_exl3_projection(ts, pe + "down_proj", D, DFF_E, 6u, Exl3Codebook::Mcg,
			                    PlaneDtype::F16, PlaneDtype::F16, rng, 0.1f);
		}
		add_exl3_projection(ts, p + "shared_mlp.input_linear", 2u * DFF_S, D, 8u,
		                    Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16, rng, 0.1f);
		add_exl3_projection(ts, p + "shared_mlp.output_linear", D, DFF_S, 8u,
		                    Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16, rng, 0.1f);
		std::vector<float> shg(D);
		for (float &v : shg)
			v = edist(rng);
		add_float_tensor(ts, p + "mlp.shared_expert_gate.weight", {1u, D}, shg,
		                 PlaneDtype::BF16);
	};

	{
		const std::string p0 = "language_model.model.layers.0.";
		add_float_tensor(ts, p0 + "input_layernorm.weight", {D},
		                 std::vector<float>(D, 0.05f), PlaneDtype::BF16);
		add_float_tensor(ts, p0 + "post_attention_layernorm.weight", {D},
		                 std::vector<float>(D, -0.05f), PlaneDtype::BF16);
		add_float_tensor(ts, p0 + "self_attn.q_norm.weight", {HD},
		                 std::vector<float>(HD, 0.0f), PlaneDtype::BF16);
		add_float_tensor(ts, p0 + "self_attn.k_norm.weight", {HD},
		                 std::vector<float>(HD, 0.0f), PlaneDtype::BF16);
		add_float_tensor(ts, p0 + "self_attn.indexer.q_layernorm.weight", {IDX_HD},
		                 std::vector<float>(IDX_HD, 0.05f), PlaneDtype::BF16);
		add_float_tensor(ts, p0 + "self_attn.indexer.k_layernorm.weight", {IDX_HD},
		                 std::vector<float>(IDX_HD, 0.05f), PlaneDtype::BF16);
		add_exl3_projection(ts, p0 + "self_attn.q_proj", 2u * NH * HD, D, 8u,
		                    Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16, rng,
		                    0.12f);
		add_exl3_projection(ts, p0 + "self_attn.k_proj", NKV * HD, D, 8u, Exl3Codebook::Mcg,
		                    PlaneDtype::F16, PlaneDtype::F16, rng, 0.12f);
		add_exl3_projection(ts, p0 + "self_attn.v_proj", NKV * HD, D, 8u, Exl3Codebook::Mcg,
		                    PlaneDtype::F16, PlaneDtype::F16, rng, 0.12f);
		add_exl3_projection(ts, p0 + "self_attn.o_proj", D, NH * HD, 8u, Exl3Codebook::Mcg,
		                    PlaneDtype::F16, PlaneDtype::F16, rng, 0.12f);
		add_exl3_projection(ts, p0 + "self_attn.indexer.index_qk_proj",
		                    IDX_NH * IDX_HD + IDX_HD, D, 8u, Exl3Codebook::Mcg,
		                    PlaneDtype::F16, PlaneDtype::F16, rng, 0.12f);
		add_moe(p0);
	}
	{
		const std::string p1 = "language_model.model.layers.1.";
		add_float_tensor(ts, p1 + "input_layernorm.weight", {D},
		                 std::vector<float>(D, 0.05f), PlaneDtype::BF16);
		add_float_tensor(ts, p1 + "post_attention_layernorm.weight", {D},
		                 std::vector<float>(D, -0.05f), PlaneDtype::BF16);
		add_exl3_projection(ts, p1 + "linear_attn.in_proj_qkvz", SSM_QKV + SSM_INNER, D, 8u,
		                    Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16, rng, 0.1f);
		add_exl3_projection(ts, p1 + "linear_attn.in_proj_ba", 2u * SSM_VH, D, 8u,
		                    Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16, rng, 0.1f);
		add_exl3_projection(ts, p1 + "linear_attn.out_proj", D, SSM_INNER, 8u,
		                    Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16, rng, 0.1f);
		add_float_tensor(ts, p1 + "linear_attn.A_log", {SSM_VH},
		                 std::vector<float>(SSM_VH, -0.5f), PlaneDtype::BF16);
		add_float_tensor(ts, p1 + "linear_attn.dt_bias", {SSM_VH},
		                 std::vector<float>(SSM_VH, 0.1f), PlaneDtype::BF16);
		add_float_tensor(ts, p1 + "linear_attn.norm.weight", {SSM_VD},
		                 std::vector<float>(SSM_VD, 1.0f), PlaneDtype::BF16);
		std::vector<float> conv_w(SSM_QKV * 4u);
		for (float &v : conv_w)
			v = edist(rng) * 0.25f;
		add_float_tensor(ts, p1 + "linear_attn.conv1d.weight", {SSM_QKV, 1u, 4u}, conv_w,
		                 PlaneDtype::BF16);
		add_moe(p1);
	}
	write_safetensors_file(td.path / "model.safetensors", ts);

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0 && store != nullptr,
	      err.c_str());
	ModelConfig cfg{};
	CHECK(store->parse_model_config(cfg, &err) == 0, err.c_str());

	const std::vector<int32_t> prefill = {1, 5, 19, 42, 7, 13, 29, 64, 3, 18, 55, 11};
	const int32_t dec_tok = 23;
	KvPoolConfig kv_cfg{};
	kv_cfg.max_seq_len = 64u;
	kv_cfg.kv_pool_tokens = 64u;
	kv_cfg.max_slots = 1u;

	auto run_paged = [&](ComputeBackend &be, E2eResult &out) -> bool {
		out.prefill.assign(V, 0.0f);
		out.decode.assign(V, 0.0f);
		const uint32_t n = static_cast<uint32_t>(prefill.size());
		return be.load_model(*store, cfg, 0u, 2u, true, true) == 0 &&
		       be.alloc_state_paged(kv_cfg) == 0 &&
		       be.embed_tokens(prefill.data(), n) == 0 &&
		       be.run_layer_range(0u, 2u, 0u, n) == 0 &&
		       be.final_norm_and_lm_head(n, true, out.prefill.data()) == 0 &&
		       be.embed_tokens(&dec_tok, 1u) == 0 &&
		       be.run_layer_range(0u, 2u, n, 1u) == 0 &&
		       be.final_norm_and_lm_head(1u, true, out.decode.data()) == 0;
	};

	E2eResult cpu;
	{
		auto be = create_cpu_backend();
		CHECK(be != nullptr && run_paged(*be, cpu), "CPU paged fused-pair EXL3 forward");
	}
	const MatmulPath paths[] = {MatmulPath::Scalar, MatmulPath::Wmma, MatmulPath::Mpp,
	                            MatmulPath::Auto};
	double worst = 0.0;
	for (MatmulPath path : paths) {
		auto mtl = create_metal_backend(nullptr);
		CHECK(mtl != nullptr, "MetalBackend created");
		const int src = mtl->set_matmul_path(path);
		if (path == MatmulPath::Mpp && !have_mpp) {
			CHECK(src == -ENOTSUP,
			      "set_matmul_path(Mpp) must be -ENOTSUP without Metal 4");
			continue;
		}
		CHECK(src == 0, "set_matmul_path");
		E2eResult gpu;
		CHECK(run_paged(*mtl, gpu), "Metal paged fused-pair EXL3 forward");
		for (int phase = 0; phase < 2; phase++) {
			const std::vector<float> &c = (phase == 0) ? cpu.prefill : cpu.decode;
			const std::vector<float> &g = (phase == 0) ? gpu.prefill : gpu.decode;
			float max_diff = 0.0f;
			for (uint32_t i = 0u; i < V; i++) {
				CHECK(std::isfinite(c[i]) && std::isfinite(g[i]),
				      "fused-pair EXL3 logits must be finite");
				max_diff = std::max(max_diff, std::fabs(c[i] - g[i]));
			}
			worst = std::max(worst, static_cast<double>(max_diff));
			CHECK(max_diff < 5e-2f,
			      "Metal fused-pair EXL3 logits must match CPU oracle");
			if (top2_margin(c) > 2.0f * max_diff + 1e-6f)
				CHECK(argmax_f32(c) == argmax_f32(g),
				      "Metal fused-pair EXL3 argmax must match CPU");
		}
	}
	/* LoRA parity on layer 1 fused attn_qkvz (AttnQkv + AttnGate): Metal vs CPU oracle. */
	{
		auto make_lt = [&](const std::string &canon, uint32_t out_d) {
			LoraTensor lt{};
			lt.key = lora_slot_key_from_canonical(canon);
			lt.canonical_name = canon;
			lt.in_dim = D;
			lt.out_dim = out_d;
			lt.rank = 4u;
			lt.base_scale = 2.0f;
			std::uniform_real_distribution<float> ldist(-0.35f, 0.35f);
			lt.a_f16.resize(static_cast<size_t>(lt.rank) * D);
			lt.b_f16.resize(static_cast<size_t>(out_d) * lt.rank);
			for (uint16_t &h : lt.a_f16)
				h = f32_to_f16(ldist(rng));
			for (uint16_t &h : lt.b_f16)
				h = f32_to_f16(ldist(rng));
			return lt;
		};
		LoraAdapter ad;
		ad.name = "metal_fused_qkvz_lora";
		ad.tensors.push_back(make_lt("blk.1.attn_qkv.weight", SSM_QKV));
		ad.tensors.push_back(make_lt("blk.1.attn_gate.weight", SSM_INNER));

		auto run_paged_lora = [&](ComputeBackend &be, E2eResult &out) -> bool {
			out.prefill.assign(V, 0.0f);
			out.decode.assign(V, 0.0f);
			std::string lerr;
			const ActiveLoraBinding bind{1u, 1.0f};
			const uint32_t n = static_cast<uint32_t>(prefill.size());
			return be.load_model(*store, cfg, 0u, 2u, true, true) == 0 &&
			       be.alloc_state_paged(kv_cfg) == 0 &&
			       be.lora_capability()->load_lora_adapter(1u, ad, &lerr) == 0 &&
			       be.lora_capability()->set_active_loras(&bind, 1u) == 0 &&
			       be.embed_tokens(prefill.data(), n) == 0 &&
			       be.run_layer_range(0u, 2u, 0u, n) == 0 &&
			       be.final_norm_and_lm_head(n, true, out.prefill.data()) == 0 &&
			       be.embed_tokens(&dec_tok, 1u) == 0 &&
			       be.run_layer_range(0u, 2u, n, 1u) == 0 &&
			       be.final_norm_and_lm_head(1u, true, out.decode.data()) == 0;
		};

		E2eResult cpu_lora, gpu_lora;
		auto cpu_be = create_cpu_backend();
		auto mtl_be = create_metal_backend(nullptr);
		CHECK(cpu_be != nullptr && mtl_be != nullptr, "create backends for LoRA parity");
		CHECK(run_paged_lora(*cpu_be, cpu_lora), "CPU fused-qkvz LoRA forward");
		CHECK(run_paged_lora(*mtl_be, gpu_lora), "Metal fused-qkvz LoRA forward");

		float lora_shift = 0.0f;
		for (int phase = 0; phase < 2; phase++) {
			const std::vector<float> &c =
				(phase == 0) ? cpu_lora.prefill : cpu_lora.decode;
			const std::vector<float> &g =
				(phase == 0) ? gpu_lora.prefill : gpu_lora.decode;
			const std::vector<float> &b = (phase == 0) ? cpu.prefill : cpu.decode;
			float max_diff = 0.0f;
			for (uint32_t i = 0u; i < V; i++) {
				CHECK(std::isfinite(c[i]) && std::isfinite(g[i]),
				      "Metal fused-qkvz LoRA logits must be finite");
				max_diff = std::max(max_diff, std::fabs(c[i] - g[i]));
				lora_shift = std::max(lora_shift, std::fabs(g[i] - b[i]));
			}
			worst = std::max(worst, static_cast<double>(max_diff));
			CHECK(max_diff < 5e-2f,
			      "Metal fused-qkvz LoRA logits must match CPU oracle");
		}
		CHECK(lora_shift > 1e-3f,
		      "Metal fused-qkvz LoRA must measurably shift output logits");
	}

	std::printf("[PASS] exl3_metal_e2e_fused_pairs (qsa.idx_qk + shared_gate_up + qkvz + ba "
	            "+ qkvz-LoRA, Scalar/Wmma/%sAuto, worst max_abs=%.3e)\n",
	            have_mpp ? "Mpp/" : "", worst);
}

void test_init_pipelines_rollback(id<MTLDevice> dev, id<MTLLibrary> lib31, id<MTLLibrary> lib4)
{
	/* 1. Direct EXL3 handler rollback: builds all 6 Metal 3.1 PSOs from lib31, then fails
	 *    mid-loop on matmul_exl3_mpp when lib31 is passed as metal4_library; must return
	 *    -EIO, release every partial PSO cleanly, and recover on retry. */
	void *st = exl3_metal_state_create();
	const MetalQuantOps &ops = exl3_metal_ops();
	int rc = ops.init_pipelines(st, dev, lib31, lib31);
	int rc_recover = ops.init_pipelines(st, dev, lib31, lib4);
	ops.release_pipelines(st);
	exl3_metal_state_destroy(st);
	CHECK(rc == -EIO, "exl3 init_pipelines with invalid metal4_library must fail with -EIO");
	CHECK(rc_recover == 0, "exl3 handler must recover cleanly after init_pipelines rollback");

	/* 2. Registry-level rollback across all built-in handlers. */
	MetalQuantRegistry reg_fail;
	CHECK(reg_fail.init_pipelines(dev, lib31, lib31) < 0,
	      "registry init_pipelines with invalid metal4_library must fail");
	CHECK(!reg_fail.has_metal4_mpp(),
	      "failed init_pipelines must leave has_metal4_mpp() false");
	CHECK(reg_fail.init_pipelines(dev, lib31, lib4) == 0,
	      "registry must recover cleanly after init_pipelines rollback");
	std::printf("[PASS] init_pipelines partial-failure rollback\n");
}

} /* namespace */

int main()
{
	@autoreleasepool {
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		if (dev == nil) {
			std::fprintf(stderr, "test_engine_exl3_metal: no Metal device available\n");
			return 1;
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
		std::printf("test_engine_exl3_metal: device '%s', Metal 4 MPP %s\n", [[dev name] UTF8String],
			    have_mpp ? "available" : "unavailable (MPP cases skipped)");

		test_device_helper_probes(dev, queue, lib31);

		{
			MetalQuantRegistry reg, reg_no_mpp;
			if (reg.init_pipelines(dev, lib31, lib4) != 0 || reg_no_mpp.init_pipelines(dev, lib31) != 0) {
				std::fprintf(stderr, "test_engine_exl3_metal: init_pipelines failed\n");
				g_fails++;
			} else {
				test_registry_and_validation(dev, queue, lib31, lib4, reg, reg_no_mpp);
				test_matmul_parity(dev, queue, reg, have_mpp);
				test_moe_decode_parity(dev, queue, reg);
				test_moe_grouped_parity(dev, queue, reg, have_mpp);
			}
			test_init_pipelines_rollback(dev, lib31, lib4);
		}

		test_e2e_dense(have_mpp);
		test_e2e_qwen35_moe(have_mpp);
		test_e2e_fused_pairs(have_mpp);

		if (lib4 != nil) [lib4 release];
		[lib31 release];
		[queue release];
		[dev release];
	}

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_exl3_metal: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_engine_exl3_metal: ALL TESTS PASSED\n");
	return 0;
}
