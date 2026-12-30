/*
 * Cinder: tests/test_engine_awq_gptq_metal.mm
 *
 * Live Apple Silicon Metal 3.1 / Metal 4 parity and validation tests for
 * WeightFormat::AwqGptq (AutoAWQ gemm/gemv and AutoGPTQ/GPTQModel 4-bit & 8-bit,
 * symmetric & asymmetric, gptq & gptq_v2, desc_act false & true):
 *   1. MetalQuantRegistry registration, bundle/weight validation, -ENOTSUP
 *      embedding & Metal 4 MPP guards, and init_pipelines partial-failure rollback.
 *   2. Dense matmul parity vs CPU oracle across AwqGemm, AwqGemv, Gptq 4-bit v1
 *      (desc_act false/true, z_raw=15->16), Gptq 4-bit v2 symmetric (no qzeros),
 *      and Gptq 8-bit (gs=-1 and gs=16/32), for GEMV (n=1), scalar GEMM (n=5,7,16),
 *      Metal 3.1 MMA (n=8,32,65), Metal 4 MPP (n=8,64,129), and Auto, with/without
 *      bias, non-zero x_byte_offset, F16/BF16/F32 scales, and sentinel tail guards.
 *   3. MoE decode (separate heterogeneous + fused gate_up, shared & per-expert
 *      g_idx, partial exp_start/exp_end, remote-only tokens) and token-grouped
 *      MoE prefill (MMA + MPP, multi-tile experts, separate + fused).
 *   4. End-to-end AwqGptqSafetensorsStore -> MetalBackend vs CpuRefBackend parity
 *      (prefill + decode, Scalar / Wmma / Mpp / Auto) across dense Qwen3 (AwqGemm,
 *      AwqGemv, Gptq 4-bit v1 desc_act=true, Gptq 4-bit v2 sym, Gptq 8-bit gs=-1)
 *      and MoE (3D native + stacked per-expert with desc_act=true).
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <mach-o/dyld.h>

#include "formats/awq_gptq_safetensors.h"
#include "backend/common/backend.h"
#include "quant/ggml_dequant.h"
#include "base/json.h"
#include "shared/metal_params.h"
#include "backend/metal/quant/metal_quant_awq_gptq.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "core/moe_grouping.h"
#include "quant/quant_awq_gptq.h"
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

namespace
{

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

constexpr double kScalarMaxAbs = 1e-4;
constexpr double kScalarRelL2 = 1e-5;
constexpr double kMcRelL2 = 2e-3;
constexpr double kMcAtol = 2e-2;
constexpr double kMcRtol = 1e-2;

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
	double max_abs = 0.0;
	double rel_l2 = 0.0;
	bool mc_elem_ok = true;
	bool finite = true;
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
	return matrix_core ? (e.rel_l2 < kMcRelL2 && e.mc_elem_ok)
	                   : (e.max_abs < kScalarMaxAbs && e.rel_l2 < kScalarRelL2);
}

float silu_ref(float x)
{
	return x / (1.0f + std::exp(-x));
}

size_t argmax_f32(const std::vector<float> &v)
{
	return static_cast<size_t>(std::max_element(v.begin(), v.end()) - v.begin());
}

float top2_margin(const std::vector<float> &v)
{
	if (v.size() < 2u)
		return 0.0f;
	std::vector<float> s = v;
	std::partial_sort(s.begin(), s.begin() + 2, s.end(), std::greater<float>());
	return s[0] - s[1];
}

/* -------------------------------------------------------------------------- */
/* Metal library discovery (mirrors test_engine_fp4_metal.mm)                 */
/* -------------------------------------------------------------------------- */

fs::path exe_dir()
{
	uint32_t sz = 0u;
	_NSGetExecutablePath(nullptr, &sz);
	std::string buf(sz, '\0');
	if (_NSGetExecutablePath(buf.data(), &sz) != 0)
		return fs::current_path();
	return fs::path(buf.c_str()).parent_path();
}

id<MTLLibrary> load_metallib(id<MTLDevice> dev, const char *filename)
{
	const fs::path exe = exe_dir();
	const fs::path cands[] = {
		exe / "engine" / filename,
		exe.parent_path() / "engine" / filename,
		exe / filename,
		fs::path("build/engine") / filename,
	};
	for (const fs::path &p : cands) {
		if (access(p.c_str(), R_OK) != 0)
			continue;
		NSError *err = nil;
		NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:p.c_str()]];
		id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
		if (lib != nil)
			return lib;
	}
	return nil;
}

id<MTLLibrary> load_test_metal_library(id<MTLDevice> dev)
{
	if (id<MTLLibrary> lib = load_metallib(dev, "metal_ops.metallib"))
		return lib;
	NSError *err = nil;
	NSString *src = [NSString
		stringWithUTF8String:reinterpret_cast<const char *>(kEmbeddedMetalOpsSource)];
	MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
	id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
	[opts release];
	return lib;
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
	if (const char *env = std::getenv("CINDER_METAL4_METALLIB"); env && env[0] != '\0') {
		if (access(env, R_OK) == 0) {
			NSError *err = nil;
			NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:env]];
			if (id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err])
				return lib;
		}
	}
	return load_metallib(dev, "metal4_ops.metallib");
}

id<MTLBuffer> new_buf(id<MTLDevice> dev, const void *src, size_t nbytes)
{
	const size_t sz = std::max<size_t>(nbytes, 4u);
	if (src && nbytes > 0u)
		return [dev newBufferWithBytes:src length:sz options:MTLResourceStorageModeShared];
	return [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
}

template <typename Fn> bool gpu_run(id<MTLCommandQueue> queue, Fn &&fn)
{
	id<MTLCommandBuffer> cb = [queue commandBuffer];
	id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
	const int rc = fn(enc);
	[enc endEncoding];
	if (rc != 0)
		return false;
	[cb commit];
	[cb waitUntilCompleted];
	return [cb status] == MTLCommandBufferStatusCompleted;
}

/* -------------------------------------------------------------------------- */
/* Host AWQ / GPTQ packing helpers                                            */
/* -------------------------------------------------------------------------- */

uint16_t f32_to_f16_bits(float f)
{
	uint32_t x = 0u;
	std::memcpy(&x, &f, 4u);
	uint32_t s = (x >> 16) & 0x8000u;
	int32_t e = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
	uint32_t m = x & 0x7FFFFFu;
	if (e <= 0)
		return static_cast<uint16_t>(s);
	if (e >= 31)
		return static_cast<uint16_t>(s | 0x7C00u);
	return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | (m >> 13));
}

uint16_t f32_to_bf16_bits(float f)
{
	uint32_t x = 0u;
	std::memcpy(&x, &f, 4u);
	return static_cast<uint16_t>((x + 0x7FFFu + ((x >> 16) & 1u)) >> 16);
}

std::vector<uint8_t> encode_floats(const std::vector<float> &vals, PlaneDtype dt,
                                   std::vector<float> &out_rt)
{
	out_rt.resize(vals.size());
	std::vector<uint8_t> bytes;
	if (dt == PlaneDtype::F32) {
		bytes.resize(vals.size() * 4u);
		std::memcpy(bytes.data(), vals.data(), bytes.size());
		out_rt = vals;
		return bytes;
	}
	bytes.resize(vals.size() * 2u);
	for (size_t i = 0u; i < vals.size(); i++) {
		uint16_t h = (dt == PlaneDtype::F16) ? f32_to_f16_bits(vals[i])
		                                     : f32_to_bf16_bits(vals[i]);
		bytes[2u * i] = static_cast<uint8_t>(h & 0xFFu);
		bytes[2u * i + 1u] = static_cast<uint8_t>((h >> 8) & 0xFFu);
		out_rt[i] = (dt == PlaneDtype::F16) ? f16_to_f32(h) : bf16_to_f32(h);
	}
	return bytes;
}

std::vector<uint8_t> encode_i32s(const std::vector<int32_t> &vals)
{
	std::vector<uint8_t> bytes(vals.size() * 4u);
	if (!vals.empty())
		std::memcpy(bytes.data(), vals.data(), bytes.size());
	return bytes;
}

const char *plane_dtype_sf(PlaneDtype dt)
{
	if (dt == PlaneDtype::F32)
		return "F32";
	if (dt == PlaneDtype::F16)
		return "F16";
	return "BF16";
}

constexpr uint32_t kAwqForwardOrder[8] = {0u, 2u, 4u, 6u, 1u, 3u, 5u, 7u};

struct SfTensor {
	std::string name;
	std::string dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> bytes;
};

void add_float_sf(std::vector<SfTensor> &list, const std::string &name,
                  const std::vector<uint64_t> &shape, const std::vector<float> &vals,
                  PlaneDtype dt = PlaneDtype::BF16)
{
	std::vector<float> rt;
	SfTensor t;
	t.name = name;
	t.dtype = plane_dtype_sf(dt);
	t.shape = shape;
	t.bytes = encode_floats(vals, dt, rt);
	list.push_back(std::move(t));
}

struct PackedLayer {
	SfTensor qweight;
	SfTensor scales;
	bool has_qzeros = false;
	SfTensor qzeros;
	bool has_g_idx = false;
	SfTensor g_idx;
	std::vector<float> ref_f32; /* [E, R, K] */
};

PackedLayer build_packed_layer(const std::string &stem, uint32_t kind, uint32_t bits, uint32_t gs,
                               bool has_qzeros, bool zero_plus_one, bool emit_g_idx,
                               bool permute_g_idx, PlaneDtype scale_dt, uint32_t E, uint32_t R,
                               uint32_t K, std::mt19937 &rng, bool force_z_raw_max = false,
                               bool shared_g_idx = false)
{
	const bool is_3d = (E > 1u);
	const uint32_t ng = K / gs;
	const uint32_t pack = 32u / bits;
	const uint32_t mask = (1u << bits) - 1u;
	const uint32_t z_sym = 1u << (bits - 1u);

	PackedLayer out;
	out.has_qzeros = has_qzeros;
	out.has_g_idx = emit_g_idx;
	out.ref_f32.assign(static_cast<size_t>(E) * R * K, 0.0f);

	std::uniform_int_distribution<uint32_t> qdist(0u, mask);
	const float base_sc =
		0.25f / (static_cast<float>(z_sym) * std::sqrt(static_cast<float>(K)));
	std::uniform_real_distribution<float> sdist(0.5f * base_sc, 1.5f * base_sc);

	std::vector<uint32_t> q_vals(static_cast<size_t>(E) * R * K);
	std::vector<uint32_t> z_raw(static_cast<size_t>(E) * R * ng, z_sym);
	std::vector<float> s_raw(static_cast<size_t>(E) * R * ng);
	const uint32_t gi_sets = shared_g_idx ? 1u : E;
	std::vector<int32_t> g_vals(static_cast<size_t>(gi_sets) * K, 0);

	for (uint32_t e = 0u; e < gi_sets; e++) {
		for (uint32_t k = 0u; k < K; k++)
			g_vals[static_cast<size_t>(e) * K + k] = static_cast<int32_t>(k / gs);
		if (emit_g_idx && permute_g_idx && ng > 1u) {
			auto beg = g_vals.begin() +
			           static_cast<std::ptrdiff_t>(static_cast<size_t>(e) * K);
			std::shuffle(beg, beg + static_cast<std::ptrdiff_t>(K), rng);
			if (g_vals[static_cast<size_t>(e) * K] == 0 &&
			    g_vals[static_cast<size_t>(e) * K + K - 1u] ==
			            static_cast<int32_t>(ng - 1u)) {
				std::swap(g_vals[static_cast<size_t>(e) * K],
				          g_vals[static_cast<size_t>(e) * K + K - 1u]);
			}
		}
	}

	for (uint32_t e = 0u; e < E; e++) {
		for (uint32_t r = 0u; r < R; r++) {
			for (uint32_t k = 0u; k < K; k++)
				q_vals[(static_cast<size_t>(e) * R + r) * K + k] = qdist(rng);
			for (uint32_t g = 0u; g < ng; g++) {
				const size_t idx = (static_cast<size_t>(e) * R + r) * ng + g;
				s_raw[idx] = sdist(rng);
				if (has_qzeros) {
					z_raw[idx] = qdist(rng);
					if (force_z_raw_max && e == 0u && r == 0u && g == 0u)
						z_raw[idx] =
							mask; /* exercises 15->16 or 255->256 on GPTQ v1 */
				}
			}
		}
	}

	std::vector<float> s_layout_raw;
	std::vector<float> s_layout_rt;
	if (kind == kAwqGptqKindAwqGemv) {
		s_layout_raw = s_raw;
		out.scales.shape =
			is_3d ? std::vector<uint64_t>{E, R, ng} : std::vector<uint64_t>{R, ng};
	} else {
		s_layout_raw.resize(static_cast<size_t>(E) * ng * R);
		for (uint32_t e = 0u; e < E; e++) {
			for (uint32_t g = 0u; g < ng; g++) {
				for (uint32_t r = 0u; r < R; r++) {
					s_layout_raw[(static_cast<size_t>(e) * ng + g) * R + r] =
						s_raw[(static_cast<size_t>(e) * R + r) * ng + g];
				}
			}
		}
		out.scales.shape =
			is_3d ? std::vector<uint64_t>{E, ng, R} : std::vector<uint64_t>{ng, R};
	}
	out.scales.name = stem + ".scales";
	out.scales.dtype = plane_dtype_sf(scale_dt);
	out.scales.bytes = encode_floats(s_layout_raw, scale_dt, s_layout_rt);

	auto get_rt_scale = [&](uint32_t e, uint32_t r, uint32_t g) -> float {
		if (kind == kAwqGptqKindAwqGemv)
			return s_layout_rt[(static_cast<size_t>(e) * R + r) * ng + g];
		return s_layout_rt[(static_cast<size_t>(e) * ng + g) * R + r];
	};

	for (uint32_t e = 0u; e < E; e++) {
		const uint32_t ge = shared_g_idx ? 0u : e;
		for (uint32_t r = 0u; r < R; r++) {
			for (uint32_t k = 0u; k < K; k++) {
				const uint32_t q = q_vals[(static_cast<size_t>(e) * R + r) * K + k];
				const uint32_t g = static_cast<uint32_t>(
					g_vals[static_cast<size_t>(ge) * K + k]);
				uint32_t z = z_sym;
				if (has_qzeros) {
					const uint32_t zr =
						z_raw[(static_cast<size_t>(e) * R + r) * ng + g];
					z = zero_plus_one ? (zr + 1u) : zr;
				}
				const float sc = get_rt_scale(e, r, g);
				out.ref_f32[(static_cast<size_t>(e) * R + r) * K + k] =
					(static_cast<float>(q) - static_cast<float>(z)) * sc;
			}
		}
	}

	out.qweight.name = stem + ".qweight";
	out.qweight.dtype = "I32";
	out.qzeros.name = stem + ".qzeros";
	out.qzeros.dtype = "I32";

	if (kind == kAwqGptqKindAwqGemm) {
		const uint32_t r8 = R / 8u;
		std::vector<int32_t> qw(static_cast<size_t>(E) * K * r8, 0);
		for (uint32_t e = 0u; e < E; e++) {
			for (uint32_t k = 0u; k < K; k++) {
				for (uint32_t col = 0u; col < r8; col++) {
					uint32_t word = 0u;
					for (uint32_t i = 0u; i < 8u; i++) {
						const uint32_t r = col * 8u + kAwqForwardOrder[i];
						const uint32_t q =
							q_vals[(static_cast<size_t>(e) * R + r) *
						                       K +
						               k] &
							0xFu;
						word |= q << (i * 4u);
					}
					qw[(static_cast<size_t>(e) * K + k) * r8 + col] =
						static_cast<int32_t>(word);
				}
			}
		}
		out.qweight.shape =
			is_3d ? std::vector<uint64_t>{E, K, r8} : std::vector<uint64_t>{K, r8};
		out.qweight.bytes = encode_i32s(qw);

		if (has_qzeros) {
			std::vector<int32_t> qz(static_cast<size_t>(E) * ng * r8, 0);
			for (uint32_t e = 0u; e < E; e++) {
				for (uint32_t g = 0u; g < ng; g++) {
					for (uint32_t col = 0u; col < r8; col++) {
						uint32_t word = 0u;
						for (uint32_t i = 0u; i < 8u; i++) {
							const uint32_t r =
								col * 8u + kAwqForwardOrder[i];
							const uint32_t z =
								z_raw[(static_cast<size_t>(e) * R +
							               r) * ng +
							              g] &
								0xFu;
							word |= z << (i * 4u);
						}
						qz[(static_cast<size_t>(e) * ng + g) * r8 + col] =
							static_cast<int32_t>(word);
					}
				}
			}
			out.qzeros.shape = is_3d ? std::vector<uint64_t>{E, ng, r8}
			                         : std::vector<uint64_t>{ng, r8};
			out.qzeros.bytes = encode_i32s(qz);
		}
	} else if (kind == kAwqGptqKindAwqGemv) {
		const uint32_t k8 = K / 8u;
		std::vector<int32_t> qw(static_cast<size_t>(E) * R * k8, 0);
		for (uint32_t e = 0u; e < E; e++) {
			for (uint32_t r = 0u; r < R; r++) {
				for (uint32_t col = 0u; col < k8; col++) {
					uint32_t word = 0u;
					for (uint32_t i = 0u; i < 8u; i++) {
						const uint32_t q =
							q_vals[(static_cast<size_t>(e) * R + r) *
						                       K +
						               col * 8u + i] &
							0xFu;
						word |= q << (i * 4u);
					}
					qw[(static_cast<size_t>(e) * R + r) * k8 + col] =
						static_cast<int32_t>(word);
				}
			}
		}
		out.qweight.shape =
			is_3d ? std::vector<uint64_t>{E, R, k8} : std::vector<uint64_t>{R, k8};
		out.qweight.bytes = encode_i32s(qw);

		if (has_qzeros) {
			const uint32_t ng8 = ng / 8u;
			std::vector<int32_t> qz(static_cast<size_t>(E) * R * ng8, 0);
			for (uint32_t e = 0u; e < E; e++) {
				for (uint32_t r = 0u; r < R; r++) {
					for (uint32_t col = 0u; col < ng8; col++) {
						uint32_t word = 0u;
						for (uint32_t i = 0u; i < 8u; i++) {
							const uint32_t z =
								z_raw[(static_cast<size_t>(e) * R +
							               r) * ng +
							              col * 8u + i] &
								0xFu;
							word |= z << (i * 4u);
						}
						qz[(static_cast<size_t>(e) * R + r) * ng8 + col] =
							static_cast<int32_t>(word);
					}
				}
			}
			out.qzeros.shape = is_3d ? std::vector<uint64_t>{E, R, ng8}
			                         : std::vector<uint64_t>{R, ng8};
			out.qzeros.bytes = encode_i32s(qz);
		}
	} else {
		const uint32_t kp = K / pack;
		std::vector<int32_t> qw(static_cast<size_t>(E) * kp * R, 0);
		for (uint32_t e = 0u; e < E; e++) {
			for (uint32_t kb = 0u; kb < kp; kb++) {
				for (uint32_t r = 0u; r < R; r++) {
					uint32_t word = 0u;
					for (uint32_t i = 0u; i < pack; i++) {
						const uint32_t q =
							q_vals[(static_cast<size_t>(e) * R + r) *
						                       K +
						               kb * pack + i] &
							mask;
						word |= q << (i * bits);
					}
					qw[(static_cast<size_t>(e) * kp + kb) * R + r] =
						static_cast<int32_t>(word);
				}
			}
		}
		out.qweight.shape =
			is_3d ? std::vector<uint64_t>{E, kp, R} : std::vector<uint64_t>{kp, R};
		out.qweight.bytes = encode_i32s(qw);

		if (has_qzeros) {
			const uint32_t rp = R / pack;
			std::vector<int32_t> qz(static_cast<size_t>(E) * ng * rp, 0);
			for (uint32_t e = 0u; e < E; e++) {
				for (uint32_t g = 0u; g < ng; g++) {
					for (uint32_t rb = 0u; rb < rp; rb++) {
						uint32_t word = 0u;
						for (uint32_t i = 0u; i < pack; i++) {
							const uint32_t z =
								z_raw[(static_cast<size_t>(e) * R +
							               rb * pack + i) *
							                      ng +
							              g] &
								mask;
							word |= z << (i * bits);
						}
						qz[(static_cast<size_t>(e) * ng + g) * rp + rb] =
							static_cast<int32_t>(word);
					}
				}
			}
			out.qzeros.shape = is_3d ? std::vector<uint64_t>{E, ng, rp}
			                         : std::vector<uint64_t>{ng, rp};
			out.qzeros.bytes = encode_i32s(qz);
		}
	}

	if (emit_g_idx) {
		out.g_idx.name = stem + ".g_idx";
		out.g_idx.dtype = "I32";
		out.g_idx.shape = (is_3d && !shared_g_idx) ? std::vector<uint64_t>{E, K}
		                                           : std::vector<uint64_t>{K};
		out.g_idx.bytes = encode_i32s(g_vals);
	}
	return out;
}

struct AwqGptqHostMatrix {
	uint32_t K = 0u, R = 0u, kind = 0u, bits = 0u, gs = 0u;
	bool has_qz = false, z_plus_1 = false, has_gidx = false;
	PlaneDtype scale_dt = PlaneDtype::F16;
	PackedLayer pl;
	TensorView tv{};

	void init(uint32_t in_k, uint32_t out_r, uint32_t kd, uint32_t bt, uint32_t g_sz, bool qz,
	          bool zp1, bool gidx, PlaneDtype sdt, std::mt19937 &rng, bool force_z_max = false)
	{
		K = in_k;
		R = out_r;
		kind = kd;
		bits = bt;
		gs = g_sz;
		has_qz = qz;
		z_plus_1 = zp1;
		has_gidx = gidx;
		scale_dt = sdt;
		pl = build_packed_layer("test.ag.mat", kind, bits, gs, has_qz, z_plus_1, has_gidx,
		                        /*permute_g_idx=*/has_gidx, scale_dt, 1u, R, K, rng,
		                        force_z_max);

		const uint32_t ng = K / gs;
		const uint32_t pack = 32u / bits;
		uint32_t flags = (kind & kAwqGptqKindMask);
		if (has_qz)
			flags |= kAwqGptqFlagHasQzeros;
		if (z_plus_1)
			flags |= kAwqGptqFlagZeroPlusOne;
		if (has_gidx)
			flags |= kAwqGptqFlagHasGIdx;

		const PlaneLayout lay = (kind == kAwqGptqKindAwqGemv) ? PlaneLayout::RowMajor
		                                                      : PlaneLayout::OpaqueBlob;
		const uint32_t p0_rb = (kind == kAwqGptqKindAwqGemv) ? ((K / 8u) * 4u) : 0u;
		const uint32_t p1_rb =
			(kind == kAwqGptqKindAwqGemv)
				? (ng * static_cast<uint32_t>(plane_dtype_bytes(scale_dt)))
				: 0u;
		const uint32_t p2_rb =
			(kind == kAwqGptqKindAwqGemv && has_qz) ? ((ng / 8u) * 4u) : 0u;
		(void)pack;

		tv = TensorView{};
		tv.name = "test.ag.mat";
		tv.format = WeightFormat::AwqGptq;
		tv.type = GgmlType::Unknown;
		tv.ndims = 2u;
		tv.dims[0] = K;
		tv.dims[1] = R;
		tv.dims[2] = 1u;
		tv.dims[3] = 1u;
		tv.data = pl.qweight.bytes.data();
		tv.nbytes = pl.qweight.bytes.size();

		tv.bundle.format = WeightFormat::AwqGptq;
		tv.bundle.ggml_type = GgmlType::Unknown;
		tv.bundle.n_planes = awq_gptq_expected_n_planes(flags);
		tv.bundle.bits = bits;
		tv.bundle.group_size = gs;
		tv.bundle.format_flags = flags;
		tv.bundle.format_meta[0] = (kind == kAwqGptqKindAwqGemv) ? 0u : R;
		tv.bundle.format_meta[1] = 0u;
		tv.bundle.materialized = true;
		tv.bundle.planes[0] = WeightPlane{pl.qweight.bytes.data(),
		                                  pl.qweight.bytes.size(),
		                                  p0_rb,
		                                  static_cast<uint64_t>(pl.qweight.bytes.size()),
		                                  PlaneDtype::I32,
		                                  lay,
		                                  1u,
		                                  1u,
		                                  0u};
		tv.bundle.planes[1] = WeightPlane{pl.scales.bytes.data(),
		                                  pl.scales.bytes.size(),
		                                  p1_rb,
		                                  static_cast<uint64_t>(pl.scales.bytes.size()),
		                                  scale_dt,
		                                  lay,
		                                  1u,
		                                  1u,
		                                  0u};
		if (has_qz) {
			tv.bundle.planes[2] =
				WeightPlane{pl.qzeros.bytes.data(),
			                    pl.qzeros.bytes.size(),
			                    p2_rb,
			                    static_cast<uint64_t>(pl.qzeros.bytes.size()),
			                    PlaneDtype::I32,
			                    lay,
			                    1u,
			                    1u,
			                    0u};
		}
		if (has_gidx) {
			tv.bundle.planes[awq_gptq_g_idx_plane(flags)] =
				WeightPlane{pl.g_idx.bytes.data(),
			                    pl.g_idx.bytes.size(),
			                    0u,
			                    static_cast<uint64_t>(pl.g_idx.bytes.size()),
			                    PlaneDtype::I32,
			                    PlaneLayout::InputVec,
			                    1u,
			                    1u,
			                    0u};
		}
	}

	MetalWeight upload(id<MTLDevice> dev) const
	{
		MetalWeight mw{};
		mw.format = tv.bundle.format;
		mw.type = GgmlType::Unknown;
		mw.n_planes = tv.bundle.n_planes;
		mw.bits = tv.bundle.bits;
		mw.group_size = tv.bundle.group_size;
		mw.format_flags = tv.bundle.format_flags;
		mw.format_meta[0] = tv.bundle.format_meta[0];
		mw.format_meta[1] = tv.bundle.format_meta[1];
		mw.K = K;
		mw.R = R;
		for (uint32_t p = 0u; p < tv.bundle.n_planes; p++) {
			const WeightPlane &wp = tv.bundle.planes[p];
			mw.bufs[p] = new_buf(dev, wp.data, wp.nbytes);
			mw.plane_dtypes[p] = wp.dtype;
			mw.plane_layouts[p] = wp.layout;
			mw.row_bytes[p] = wp.row_bytes;
			mw.plane_bytes[p] = wp.nbytes;
			mw.tile_r[p] = wp.tile_r;
			mw.tile_k[p] = wp.tile_k;
			mw.tile_row_phase[p] = wp.tile_row_phase;
		}
		return mw;
	}
};

struct AwqGptqHostExpert {
	uint32_t K = 0u, R = 0u, E = 0u, kind = 0u, bits = 0u, gs = 0u;
	bool has_qz = false, z_plus_1 = false, has_gidx = false, shared_gidx = false;
	PlaneDtype scale_dt = PlaneDtype::F16;
	PackedLayer pl;
	TensorView tv{};

	void init(uint32_t in_k, uint32_t out_r, uint32_t n_exp, uint32_t kd, uint32_t bt,
	          uint32_t g_sz, bool qz, bool zp1, bool gidx, bool sh_gi, PlaneDtype sdt,
	          std::mt19937 &rng, bool force_z_max = false)
	{
		K = in_k;
		R = out_r;
		E = n_exp;
		kind = kd;
		bits = bt;
		gs = g_sz;
		has_qz = qz;
		z_plus_1 = zp1;
		has_gidx = gidx;
		shared_gidx = sh_gi;
		scale_dt = sdt;
		pl = build_packed_layer("test.ag.exp", kind, bits, gs, has_qz, z_plus_1, has_gidx,
		                        /*permute_g_idx=*/has_gidx, scale_dt, E, R, K, rng,
		                        force_z_max, shared_gidx);

		const uint32_t ng = K / gs;
		uint32_t flags = (kind & kAwqGptqKindMask);
		if (has_qz)
			flags |= kAwqGptqFlagHasQzeros;
		if (z_plus_1)
			flags |= kAwqGptqFlagZeroPlusOne;
		if (has_gidx)
			flags |= kAwqGptqFlagHasGIdx;

		const PlaneLayout lay = (kind == kAwqGptqKindAwqGemv) ? PlaneLayout::RowMajor
		                                                      : PlaneLayout::OpaqueBlob;
		const uint32_t p0_rb = (kind == kAwqGptqKindAwqGemv) ? ((K / 8u) * 4u) : 0u;
		const uint32_t p1_rb =
			(kind == kAwqGptqKindAwqGemv)
				? (ng * static_cast<uint32_t>(plane_dtype_bytes(scale_dt)))
				: 0u;
		const uint32_t p2_rb =
			(kind == kAwqGptqKindAwqGemv && has_qz) ? ((ng / 8u) * 4u) : 0u;

		tv = TensorView{};
		tv.name = "test.ag.exp";
		tv.format = WeightFormat::AwqGptq;
		tv.type = GgmlType::Unknown;
		tv.ndims = 3u;
		tv.dims[0] = K;
		tv.dims[1] = R;
		tv.dims[2] = E;
		tv.dims[3] = 1u;
		tv.data = pl.qweight.bytes.data();
		tv.nbytes = pl.qweight.bytes.size();

		tv.bundle.format = WeightFormat::AwqGptq;
		tv.bundle.ggml_type = GgmlType::Unknown;
		tv.bundle.n_planes = awq_gptq_expected_n_planes(flags);
		tv.bundle.bits = bits;
		tv.bundle.group_size = gs;
		tv.bundle.format_flags = flags;
		tv.bundle.format_meta[0] = (kind == kAwqGptqKindAwqGemv) ? 0u : R;
		tv.bundle.format_meta[1] = 0u;
		tv.bundle.materialized = true;
		tv.bundle.planes[0] =
			WeightPlane{pl.qweight.bytes.data(),
		                    pl.qweight.bytes.size(),
		                    p0_rb,
		                    static_cast<uint64_t>(pl.qweight.bytes.size() / E),
		                    PlaneDtype::I32,
		                    lay,
		                    1u,
		                    1u,
		                    0u};
		tv.bundle.planes[1] = WeightPlane{pl.scales.bytes.data(),
		                                  pl.scales.bytes.size(),
		                                  p1_rb,
		                                  static_cast<uint64_t>(pl.scales.bytes.size() / E),
		                                  scale_dt,
		                                  lay,
		                                  1u,
		                                  1u,
		                                  0u};
		if (has_qz) {
			tv.bundle.planes[2] =
				WeightPlane{pl.qzeros.bytes.data(),
			                    pl.qzeros.bytes.size(),
			                    p2_rb,
			                    static_cast<uint64_t>(pl.qzeros.bytes.size() / E),
			                    PlaneDtype::I32,
			                    lay,
			                    1u,
			                    1u,
			                    0u};
		}
		if (has_gidx) {
			const uint64_t gi_stride = shared_gidx ? 0u : static_cast<uint64_t>(K * 4u);
			tv.bundle.planes[awq_gptq_g_idx_plane(flags)] =
				WeightPlane{pl.g_idx.bytes.data(),
			                    pl.g_idx.bytes.size(),
			                    0u,
			                    gi_stride,
			                    PlaneDtype::I32,
			                    PlaneLayout::InputVec,
			                    1u,
			                    1u,
			                    0u};
		}
	}

	MetalExpertWeight upload_slice(id<MTLDevice> dev, uint32_t exp_start,
	                               uint32_t exp_end) const
	{
		const uint32_t n_local = exp_end - exp_start;
		MetalExpertWeight ew{};
		ew.format = tv.bundle.format;
		ew.type = GgmlType::Unknown;
		ew.n_planes = tv.bundle.n_planes;
		ew.bits = tv.bundle.bits;
		ew.group_size = tv.bundle.group_size;
		ew.format_flags = tv.bundle.format_flags;
		ew.format_meta[0] = tv.bundle.format_meta[0];
		ew.format_meta[1] = tv.bundle.format_meta[1];
		ew.K = K;
		ew.R = R;
		ew.n_experts = n_local;
		for (uint32_t p = 0u; p < tv.bundle.n_planes; p++) {
			const WeightPlane &wp = tv.bundle.planes[p];
			uint64_t stride = 0u;
			size_t off = 0u, len = 0u;
			weight_plane_expert_slice_span(wp, R, exp_start, n_local, stride, off, len);
			ew.plane_dtypes[p] = wp.dtype;
			ew.plane_layouts[p] = wp.layout;
			ew.row_bytes[p] = wp.row_bytes;
			ew.tile_r[p] = wp.tile_r;
			ew.tile_k[p] = wp.tile_k;
			ew.expert_stride[p] = stride;
			ew.plane_bytes[p] = len;
			if (n_local > 0u)
				ew.bufs[p] = new_buf(dev, wp.data + off, len);
		}
		return ew;
	}
};

/* -------------------------------------------------------------------------- */
/* 1. Registry, validation, -ENOTSUP guards, and pipeline rollback            */
/* -------------------------------------------------------------------------- */

void test_registry_validation_and_rollback(id<MTLDevice> dev, id<MTLCommandQueue> queue,
                                           id<MTLLibrary> lib31, id<MTLLibrary> lib4,
                                           const MetalQuantRegistry &reg,
                                           const MetalQuantRegistry &reg_no_mpp)
{
	std::mt19937 rng(4242u);
	CHECK(reg.find_ops(WeightFormat::AwqGptq) != nullptr,
	      "AwqGptq registered in MetalQuantRegistry");

	AwqGptqHostMatrix hm;
	hm.init(64u, 32u, kAwqGptqKindGptq, 4u, 16u, true, true, true, PlaneDtype::F16, rng, true);
	CHECK(reg.validate_bundle(hm.tv.bundle, 64u, 32u, false) == 0, "valid GPTQ 4-plane bundle");

	MetalWeight mw = hm.upload(dev);
	CHECK(reg.supports_weight(mw), "valid GPTQ MetalWeight supported");

	/* Negative supports_weight checks */
	{
		MetalWeight bad = mw;
		bad.format_meta[0] = 33u;
		CHECK(!reg.supports_weight(bad), "mismatched format_meta[0] rejected");
		bad = mw;
		bad.format_meta[1] = 1u;
		CHECK(!reg.supports_weight(bad), "non-zero format_meta[1] rejected");
		bad = mw;
		bad.plane_dtypes[1] = PlaneDtype::I32;
		CHECK(!reg.supports_weight(bad), "non-float scale dtype rejected");
		bad = mw;
		bad.tile_row_phase[0] = 1u;
		CHECK(!reg.supports_weight(bad), "non-zero tile_row_phase rejected");
		bad = mw;
		bad.n_planes = 3u;
		CHECK(!reg.supports_weight(bad), "wrong n_planes rejected");
		bad = mw;
		bad.bufs[3] = nil;
		CHECK(!reg.supports_weight(bad), "nil g_idx buffer rejected");
	}

	/* Expert validation (including empty n_experts == 0 slice and shared g_idx) */
	AwqGptqHostExpert he;
	he.init(64u, 32u, 3u, kAwqGptqKindGptq, 4u, 16u, true, false, true, true, PlaneDtype::BF16,
	        rng);
	MetalExpertWeight me0 = he.upload_slice(dev, 0u, 0u);
	CHECK(reg.supports_expert_weight(me0), "empty AwqGptq expert slice supported");
	me0.release();

	MetalExpertWeight me = he.upload_slice(dev, 0u, 3u);
	CHECK(reg.supports_expert_weight(me), "shared g_idx AwqGptq expert supported");
	{
		MetalExpertWeight bad = me;
		bad.expert_stride[0] = 4u;
		CHECK(!reg.supports_expert_weight(bad), "bad qweight expert_stride rejected");
		bad = me;
		bad.expert_stride[3] = 8u;
		CHECK(!reg.supports_expert_weight(bad), "bad g_idx expert_stride rejected");
		bad = me;
		bad.n_experts = 4u;
		CHECK(!reg.supports_expert_weight(bad),
		      "n_experts exceeding buffer length rejected");
	}

	/* encode_embed returns -ENOTSUP */
	{
		const int32_t tok = 0;
		id<MTLBuffer> out = new_buf(dev, nullptr, 64u * sizeof(float));
		CHECK(reg.encode_embed(nil, mw, &tok, nil, out, 1u, 64u) == -ENOTSUP,
		      "AwqGptq encode_embed returns -ENOTSUP");
		[out release];
	}

	/* encode_matmul argument & path guards */
	{
		std::vector<float> x(8u * 64u, 0.25f);
		id<MTLBuffer> xb = new_buf(dev, x.data(), x.size() * sizeof(float));
		id<MTLBuffer> yb = new_buf(dev, nullptr, 8u * 32u * sizeof(float));
		id<MTLBuffer> dummy = new_buf(dev, nullptr, 64u);
		int rc_zero = -1, rc_mpp = 0, rc_short = 0;
		gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
			rc_zero = reg.encode_matmul(enc, xb, 0u, 0u, mw, nil, dummy, yb);
			rc_mpp = reg_no_mpp.encode_matmul(enc, xb, 0u, 8u, mw, nil, dummy, yb,
			                                  MatmulPath::Mpp);
			rc_short = reg.encode_matmul(enc, xb, 0u, 9u, mw, nil, dummy, yb,
			                             MatmulPath::Wmma);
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
		void *st = metal_awq_gptq_state_create();
		const MetalQuantOps &ops = metal_awq_gptq_quant_ops();
		int rc_fail = ops.init_pipelines(st, dev, lib31, lib31);
		int rc_ok = ops.init_pipelines(st, dev, lib31, lib4);
		ops.release_pipelines(st);
		metal_awq_gptq_state_destroy(st);
		CHECK(rc_fail == -EIO,
		      "awq_gptq init_pipelines with invalid metal4_library returns -EIO");
		CHECK(rc_ok == 0,
		      "awq_gptq handler recovers cleanly after init_pipelines rollback");
	}

	mw.release();
	me.release();
	std::printf("[PASS] awq_gptq_metal_registry_validation_and_rollback\n");
}

/* -------------------------------------------------------------------------- */
/* 2. Dense matmul parity (GEMV, Scalar GEMM, MMA, MPP, Auto)                 */
/* -------------------------------------------------------------------------- */

void test_dense_matmul_parity(id<MTLDevice> dev, id<MTLCommandQueue> queue,
                              const MetalQuantRegistry &reg, bool have_mpp)
{
	std::mt19937 rng(8201u);
	std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);

	struct DenseCase {
		const char *label;
		uint32_t K, R, kind, bits, gs;
		bool has_qz, zp1, has_gidx, force_z_max;
		PlaneDtype scale_dt;
	};
	const DenseCase cases[] = {
		/* AwqGemm: 4-bit, F16/BF16/F32 scales, odd K tail (K=40 -> 32 + 8 tail) */
		{"awq_gemm_f16", 40u, 72u, kAwqGptqKindAwqGemm, 4u, 20u, true, false, false, false,
	         PlaneDtype::F16},
		{"awq_gemm_bf16_sym", 192u, 136u, kAwqGptqKindAwqGemm, 4u, 64u, false, false, false,
	         false, PlaneDtype::BF16},
		/* AwqGemv: 4-bit, BF16/F32 scales, gs=16 and non-8-divisible gs=12 */
		{"awq_gemv_bf16", 128u, 70u, kAwqGptqKindAwqGemv, 4u, 16u, true, false, false,
	         false, PlaneDtype::BF16},
		{"awq_gemv_f32_gs12", 48u, 68u, kAwqGptqKindAwqGemv, 4u, 12u, false, false, false,
	         false, PlaneDtype::F32},
		/* Gptq 4-bit v1 (z_raw=15->16, desc_act false & true) */
		{"gptq4_v1_no_gidx", 64u, 72u, kAwqGptqKindGptq, 4u, 32u, true, true, false, true,
	         PlaneDtype::F16},
		{"gptq4_v1_desc_act", 192u, 136u, kAwqGptqKindGptq, 4u, 16u, true, true, true, true,
	         PlaneDtype::BF16},
		/* Gptq 4-bit v2 symmetric (no qzeros, desc_act false & true) */
		{"gptq4_v2_sym_gidx", 80u, 70u, kAwqGptqKindGptq, 4u, 16u, false, false, true,
	         false, PlaneDtype::F32},
		/* Gptq 8-bit (gs=-1 full row, and gs=16 with v1+desc_act) */
		{"gptq8_v2_gs_full", 128u, 72u, kAwqGptqKindGptq, 8u, 128u, true, false, false,
	         true, PlaneDtype::F16},
		{"gptq8_v1_gs16_gidx", 48u, 68u, kAwqGptqKindGptq, 8u, 16u, true, true, true, true,
	         PlaneDtype::BF16},
		{"gptq8_sym_gs32", 192u, 131u, kAwqGptqKindGptq, 8u, 32u, false, false, false,
	         false, PlaneDtype::F32},
	};

	struct RunSpec {
		uint32_t n_tokens;
		MatmulPath path;
		bool is_mc;
	};
	std::vector<RunSpec> runs = {
		{1u, MatmulPath::Auto, false},   {5u, MatmulPath::Auto, false},
		{7u, MatmulPath::Scalar, false}, {16u, MatmulPath::Scalar, false},
		{8u, MatmulPath::Wmma, true},    {32u, MatmulPath::Wmma, true},
		{65u, MatmulPath::Wmma, true},   {65u, MatmulPath::Auto, true},
	};
	if (have_mpp) {
		runs.push_back({8u, MatmulPath::Mpp, true});
		runs.push_back({64u, MatmulPath::Mpp, true});
		runs.push_back({129u, MatmulPath::Mpp, true});
	}

	id<MTLBuffer> dummy_buf = new_buf(dev, nullptr, 64u);
	double worst_scalar = 0.0, worst_mc = 0.0;

	for (const DenseCase &dc : cases) {
		AwqGptqHostMatrix hm;
		hm.init(dc.K, dc.R, dc.kind, dc.bits, dc.gs, dc.has_qz, dc.zp1, dc.has_gidx,
		        dc.scale_dt, rng, dc.force_z_max);
		MetalWeight mw = hm.upload(dev);
		CHECK(reg.supports_weight(mw), dc.label);

		const uint32_t max_tok = have_mpp ? 129u : 65u;
		const uint32_t pad_tok = 2u;
		std::vector<float> x_host(static_cast<size_t>(max_tok + pad_tok) * dc.K);
		for (float &v : x_host)
			v = xdist(rng);
		std::vector<float> bias_host(dc.R);
		for (float &v : bias_host)
			v = xdist(rng);

		id<MTLBuffer> x_buf = new_buf(dev, x_host.data(), x_host.size() * sizeof(float));
		id<MTLBuffer> b_buf =
			new_buf(dev, bias_host.data(), bias_host.size() * sizeof(float));
		id<MTLBuffer> y_buf = new_buf(
			dev, nullptr,
			(static_cast<size_t>(max_tok) * dc.R + kSentinelTail) * sizeof(float));

		for (const RunSpec &rs : runs) {
			for (int with_bias = 0; with_bias < 2; with_bias++) {
				const size_t x_off_tok = (with_bias != 0) ? 2u : 0u;
				const size_t x_off_bytes = x_off_tok * dc.K * sizeof(float);
				const float *x_ptr = x_host.data() + x_off_tok * dc.K;

				std::vector<float> ref(static_cast<size_t>(rs.n_tokens) * dc.R);
				for (uint32_t t = 0u; t < rs.n_tokens; t++) {
					const float *xt = x_ptr + static_cast<size_t>(t) * dc.K;
					for (uint32_t r = 0u; r < dc.R; r++) {
						double acc = static_cast<double>(
							dot_weight_row(hm.tv.bundle, r, xt, dc.K));
						if (with_bias != 0)
							acc += static_cast<double>(bias_host[r]);
						ref[static_cast<size_t>(t) * dc.R + r] =
							static_cast<float>(acc);
					}
				}

				fill_sentinel(y_buf);
				int rc = -1;
				const bool ok =
					gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
						rc = reg.encode_matmul(enc, x_buf, x_off_bytes,
					                               rs.n_tokens, mw,
					                               with_bias ? b_buf : nil,
					                               dummy_buf, y_buf, rs.path);
						return rc;
					});
				CHECK(ok && rc == 0, "dense AwqGptq matmul completed");
				CHECK(written_exactly(y_buf, ref.size()),
				      "dense AwqGptq matmul wrote exact bounds");

				const Err e = compare(static_cast<const float *>([y_buf contents]),
				                      ref.data(), ref.size());
				if (rs.is_mc)
					worst_mc = std::max(worst_mc, e.max_abs);
				else
					worst_scalar = std::max(worst_scalar, e.max_abs);
				if (!within(e, rs.is_mc)) {
					std::fprintf(stderr,
					             "  dense %s n=%u path=%s bias=%d: "
					             "max_abs=%.3e rel_l2=%.3e ok=%d\n",
					             dc.label, rs.n_tokens,
					             matmul_path_name(rs.path), with_bias,
					             e.max_abs, e.rel_l2, e.mc_elem_ok ? 1 : 0);
				}
				CHECK(within(e, rs.is_mc),
				      "dense AwqGptq matmul parity vs CPU oracle");
			}
		}

		[x_buf release];
		[b_buf release];
		[y_buf release];
		mw.release();
	}

	[dummy_buf release];
	std::printf("[PASS] awq_gptq_metal_dense_matmul_parity (GEMV/Scalar=%.3e, MMA%s=%.3e)\n",
	            worst_scalar, have_mpp ? "/MPP" : "", worst_mc);
}

void test_awq_gemv_row_slice_parity(id<MTLDevice> dev, id<MTLCommandQueue> queue,
                                    const MetalQuantRegistry &reg, bool have_mpp)
{
	std::mt19937 rng(8309u);
	std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);

	const uint32_t K = 128u;
	const uint32_t R = 96u;
	const uint32_t row_off = 19u;
	const uint32_t n_rows = 67u;
	const uint32_t gs = 16u;

	AwqGptqHostMatrix hm;
	hm.init(K, R, kAwqGptqKindAwqGemv, 4u, gs, true, false, false, PlaneDtype::BF16, rng);
	CHECK(hm.tv.bundle.format_meta[0] == 0u, "AwqGemv bundle format_meta[0] == 0");
	CHECK(reg.validate_bundle(hm.tv.bundle, K, R, false) == 0,
	      "AwqGemv parent bundle validates");

	WeightBundle bad_wb = hm.tv.bundle;
	bad_wb.format_meta[0] = R;
	CHECK(reg.validate_bundle(bad_wb, K, R, false) == -EINVAL,
	      "AwqGemv validate_bundle rejects non-zero format_meta[0]");

	TensorView sliced_tv{};
	CHECK(slice_weight_rows(hm.tv, row_off, n_rows, sliced_tv) == 0,
	      "slice_weight_rows succeeds on AwqGemv");
	CHECK(sliced_tv.bundle.format_meta[0] == 0u,
	      "sliced AwqGemv bundle preserves format_meta[0] == 0");
	CHECK(reg.validate_bundle(sliced_tv.bundle, K, n_rows, false) == 0,
	      "sliced AwqGemv bundle validates");

	/* Simulate MetalBackend::upload_matrix_row_ranges with non-zero byte offsets */
	MetalWeight slice_mw{};
	slice_mw.format = hm.tv.bundle.format;
	slice_mw.type = GgmlType::Unknown;
	slice_mw.n_planes = hm.tv.bundle.n_planes;
	slice_mw.bits = hm.tv.bundle.bits;
	slice_mw.group_size = hm.tv.bundle.group_size;
	slice_mw.format_flags = hm.tv.bundle.format_flags;
	slice_mw.format_meta[0] = hm.tv.bundle.format_meta[0];
	slice_mw.format_meta[1] = hm.tv.bundle.format_meta[1];
	slice_mw.K = K;
	slice_mw.R = n_rows;

	for (uint32_t p = 0u; p < hm.tv.bundle.n_planes; p++) {
		const WeightPlane &pl = hm.tv.bundle.planes[p];
		size_t off = 0u, bytes = 0u;
		uint16_t phase = 0u;
		CHECK(weight_plane_row_slice_span(pl, R, row_off, n_rows, off, bytes, &phase) == 0,
		      "weight_plane_row_slice_span succeeds");
		CHECK(off > 0u && phase == 0u, "AwqGemv slice has non-zero offset and zero phase");
		slice_mw.bufs[p] = new_buf(dev, pl.data + off, bytes);
		slice_mw.plane_dtypes[p] = pl.dtype;
		slice_mw.plane_layouts[p] = pl.layout;
		slice_mw.row_bytes[p] = pl.row_bytes;
		slice_mw.plane_bytes[p] = bytes;
		slice_mw.tile_r[p] = pl.tile_r;
		slice_mw.tile_k[p] = pl.tile_k;
		slice_mw.tile_row_phase[p] = phase;
	}

	CHECK(reg.supports_weight(slice_mw), "row-sliced AwqGemv MetalWeight supported");
	{
		MetalWeight bad_mw = slice_mw;
		bad_mw.format_meta[0] = n_rows;
		CHECK(!reg.supports_weight(bad_mw),
		      "AwqGemv MetalWeight rejects format_meta[0] == n_rows");
		bad_mw.format_meta[0] = R;
		CHECK(!reg.supports_weight(bad_mw),
		      "AwqGemv MetalWeight rejects format_meta[0] == parent R");
	}

	struct RunSpec {
		uint32_t n_tokens;
		MatmulPath path;
		bool is_mc;
	};
	std::vector<RunSpec> runs = {
		{1u, MatmulPath::Auto, false},
		{7u, MatmulPath::Scalar, false},
		{32u, MatmulPath::Wmma, true},
	};
	if (have_mpp)
		runs.push_back({65u, MatmulPath::Mpp, true});

	const uint32_t max_tok = have_mpp ? 65u : 32u;
	std::vector<float> x_host(static_cast<size_t>(max_tok) * K);
	for (float &v : x_host)
		v = xdist(rng);

	id<MTLBuffer> x_buf = new_buf(dev, x_host.data(), x_host.size() * sizeof(float));
	id<MTLBuffer> y_buf =
		new_buf(dev, nullptr,
	                (static_cast<size_t>(max_tok) * n_rows + kSentinelTail) * sizeof(float));
	id<MTLBuffer> dummy_buf = new_buf(dev, nullptr, 64u);

	double worst_scalar = 0.0, worst_mc = 0.0;
	for (const RunSpec &rs : runs) {
		std::vector<float> ref(static_cast<size_t>(rs.n_tokens) * n_rows);
		for (uint32_t t = 0u; t < rs.n_tokens; t++) {
			const float *xt = x_host.data() + static_cast<size_t>(t) * K;
			for (uint32_t r = 0u; r < n_rows; r++) {
				const float parent_dot =
					dot_weight_row(hm.tv.bundle, row_off + r, xt, K);
				const float slice_dot = dot_weight_row(sliced_tv.bundle, r, xt, K);
				CHECK(parent_dot == slice_dot,
				      "CPU parent vs sliced AwqGemv dot_weight_row exact match");
				ref[static_cast<size_t>(t) * n_rows + r] = slice_dot;
			}
		}

		fill_sentinel(y_buf);
		int rc = -1;
		const bool ok = gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
			rc = reg.encode_matmul(enc, x_buf, 0u, rs.n_tokens, slice_mw, nil,
			                       dummy_buf, y_buf, rs.path);
			return rc;
		});
		CHECK(ok && rc == 0, "sliced AwqGemv matmul completed");
		CHECK(written_exactly(y_buf, ref.size()),
		      "sliced AwqGemv matmul wrote exact bounds");

		const Err e = compare(static_cast<const float *>([y_buf contents]), ref.data(),
		                      ref.size());
		if (rs.is_mc)
			worst_mc = std::max(worst_mc, e.max_abs);
		else
			worst_scalar = std::max(worst_scalar, e.max_abs);
		CHECK(within(e, rs.is_mc), "sliced AwqGemv matmul parity vs CPU oracle");
	}

	[x_buf release];
	[y_buf release];
	[dummy_buf release];
	slice_mw.release();
	std::printf("[PASS] awq_gemv_row_slice_parity (GEMV/Scalar=%.3e, MMA%s=%.3e)\n",
	            worst_scalar, have_mpp ? "/MPP" : "", worst_mc);
}

/* -------------------------------------------------------------------------- */
/* 3. MoE decode & token-grouped MoE prefill parity                           */
/* -------------------------------------------------------------------------- */

void test_moe_decode_parity(id<MTLDevice> dev, id<MTLCommandQueue> queue,
                            const MetalQuantRegistry &reg)
{
	std::mt19937 rng(8401u);
	std::uniform_real_distribution<float> xdist(-0.8f, 0.8f);

	const uint32_t K = 128u, DFF = 72u, E = 4u, exp_start = 1u, exp_end = 3u;
	const uint32_t n_tokens = 3u, top_k = 2u;
	/* Token 0: {0 (remote), 1 (local)}; Token 1: {2, 1} (both local); Token 2: {0, 3} (all remote) */
	const std::vector<int32_t> expert_ids = {0, 1, 2, 1, 0, 3};
	const std::vector<float> expert_wts = {0.6f, 0.4f, 0.7f, 0.3f, 0.5f, 0.5f};

	std::vector<float> x_host(n_tokens * K);
	for (float &v : x_host)
		v = xdist(rng);

	id<MTLBuffer> x_buf = new_buf(dev, x_host.data(), x_host.size() * sizeof(float));
	id<MTLBuffer> eid_buf =
		new_buf(dev, expert_ids.data(), expert_ids.size() * sizeof(int32_t));
	id<MTLBuffer> ew_buf = new_buf(dev, expert_wts.data(), expert_wts.size() * sizeof(float));
	id<MTLBuffer> act_buf = new_buf(
		dev, nullptr,
		(static_cast<size_t>(n_tokens) * top_k * DFF + kSentinelTail) * sizeof(float));
	id<MTLBuffer> out_buf = new_buf(
		dev, nullptr, (static_cast<size_t>(n_tokens) * K + kSentinelTail) * sizeof(float));

	double worst_gu = 0.0, worst_dn = 0.0;

	/* 3 configs:
	 *   0: Separate heterogeneous: AwqGemm gate + Gptq 8-bit desc_act (per-expert g_idx) up + Gptq 4-bit sym (shared g_idx) down
	 *   1: Fused AwqGemv gate_up + AwqGemv down
	 *   2: Fused Gptq 4-bit v1 desc_act gate_up + Gptq 4-bit v1 desc_act down */
	for (int cfg = 0; cfg < 3; cfg++) {
		const bool fused = (cfg != 0);
		AwqGptqHostExpert hg, hu, hd;
		if (cfg == 0) {
			hg.init(K, DFF, E, kAwqGptqKindAwqGemm, 4u, 32u, true, false, false, false,
			        PlaneDtype::F16, rng);
			hu.init(K, DFF, E, kAwqGptqKindGptq, 8u, 16u, true, true, true, false,
			        PlaneDtype::BF16, rng, true);
			hd.init(DFF, K, E, kAwqGptqKindGptq, 4u, 24u, false, false, true, true,
			        PlaneDtype::F32, rng);
		} else if (cfg == 1) {
			hg.init(K, 2u * DFF, E, kAwqGptqKindAwqGemv, 4u, 16u, true, false, false,
			        false, PlaneDtype::BF16, rng);
			hd.init(DFF, K, E, kAwqGptqKindAwqGemv, 4u, 9u, false, false, false, false,
			        PlaneDtype::F16, rng);
		} else {
			hg.init(K, 2u * DFF, E, kAwqGptqKindGptq, 4u, 16u, true, true, true, false,
			        PlaneDtype::F16, rng, true);
			hd.init(DFF, K, E, kAwqGptqKindGptq, 4u, 24u, true, true, true, true,
			        PlaneDtype::BF16, rng, true);
		}

		MetalExpertWeight mg = hg.upload_slice(dev, exp_start, exp_end);
		MetalExpertWeight mu =
			fused ? MetalExpertWeight{} : hu.upload_slice(dev, exp_start, exp_end);
		MetalExpertWeight md = hd.upload_slice(dev, exp_start, exp_end);
		CHECK(reg.supports_expert_weight(mg) && reg.supports_expert_weight(md) &&
		              (fused || reg.supports_expert_weight(mu)),
		      "AwqGptq MoE decode expert weights supported");

		std::memset([act_buf contents], 0, [act_buf length]);
		fill_sentinel(out_buf);

		int rc_ovf1 = 0, rc_ovf2 = 0, rc1 = -1, rc2 = -1;
		const bool ok = gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
			rc_ovf1 = reg.encode_moe_gate_up(enc, x_buf, mg, mu, fused, eid_buf,
			                                 act_buf, 0x10000u, 0x10000u, K, DFF,
			                                 exp_start, exp_end);
			rc_ovf2 =
				reg.encode_moe_down(enc, act_buf, md, eid_buf, ew_buf, out_buf,
			                            0x10000u, 0x10000u, DFF, K, exp_start, exp_end);
			rc1 = reg.encode_moe_gate_up(enc, x_buf, mg, mu, fused, eid_buf, act_buf,
			                             n_tokens, top_k, K, DFF, exp_start, exp_end);
			rc2 = reg.encode_moe_down(enc, act_buf, md, eid_buf, ew_buf, out_buf,
			                          n_tokens, top_k, DFF, K, exp_start, exp_end);
			return (rc1 == 0 && rc2 == 0) ? 0 : -1;
		});
		CHECK(rc_ovf1 == -EINVAL && rc_ovf2 == -EINVAL,
		      "n_tokens * top_k overflow rejected");
		CHECK(ok && rc1 == 0 && rc2 == 0, "AwqGptq MoE decode completed");
		CHECK(written_exactly(out_buf, static_cast<size_t>(n_tokens) * K),
		      "moe_down_weighted_reduce_awq_gptq wrote exact bounds (zeroing remote "
		      "tokens)");

		const float *got_act = static_cast<const float *>([act_buf contents]);
		const float *got_out = static_cast<const float *>([out_buf contents]);
		const size_t n_act = static_cast<size_t>(n_tokens) * top_k * DFF;
		for (size_t i = n_act; i < n_act + kSentinelTail; i++)
			CHECK(got_act[i] == 0.0f, "moe_gate_up_swiglu_awq_gptq wrote past bounds");

		std::vector<float> ref_act(n_act, 0.0f),
			ref_out(static_cast<size_t>(n_tokens) * K, 0.0f);
		for (uint32_t tk = 0u; tk < n_tokens * top_k; tk++) {
			const int eid = expert_ids[tk];
			if (eid < static_cast<int>(exp_start) || eid >= static_cast<int>(exp_end))
				continue;
			const uint32_t t = tk / top_k;
			TensorView g2d{}, u2d{};
			CHECK(slice_weight_expert_2d(hg.tv, static_cast<uint32_t>(eid), 0u, 0u,
			                             g2d) == 0,
			      "slice gate expert");
			CHECK(slice_weight_expert_2d(fused ? hg.tv : hu.tv,
			                             static_cast<uint32_t>(eid), 0u, 0u, u2d) == 0,
			      "slice up expert");
			const float *xt = x_host.data() + static_cast<size_t>(t) * K;
			const uint32_t u_row_off = fused ? DFF : 0u;
			for (uint32_t r = 0u; r < DFF; r++) {
				const float gv = dot_weight_row(g2d.bundle, r, xt, K);
				const float uv = dot_weight_row(u2d.bundle, u_row_off + r, xt, K);
				ref_act[static_cast<size_t>(tk) * DFF + r] = silu_ref(gv) * uv;
			}
		}
		for (uint32_t t = 0u; t < n_tokens; t++) {
			for (uint32_t s = 0u; s < top_k; s++) {
				const uint32_t tk = t * top_k + s;
				const int eid = expert_ids[tk];
				if (eid < static_cast<int>(exp_start) ||
				    eid >= static_cast<int>(exp_end))
					continue;
				TensorView d2d{};
				CHECK(slice_weight_expert_2d(hd.tv, static_cast<uint32_t>(eid), 0u,
				                             0u, d2d) == 0,
				      "slice down expert");
				const float *act_tk =
					ref_act.data() + static_cast<size_t>(tk) * DFF;
				const float wt = expert_wts[tk];
				for (uint32_t r = 0u; r < K; r++) {
					ref_out[static_cast<size_t>(t) * K + r] +=
						wt * dot_weight_row(d2d.bundle, r, act_tk, DFF);
				}
			}
		}

		for (uint32_t tk = 0u; tk < n_tokens * top_k; tk++) {
			const int eid = expert_ids[tk];
			if (eid < static_cast<int>(exp_start) || eid >= static_cast<int>(exp_end))
				continue;
			const Err eg = compare(got_act + static_cast<size_t>(tk) * DFF,
			                       ref_act.data() + static_cast<size_t>(tk) * DFF, DFF);
			worst_gu = std::max(worst_gu, eg.max_abs);
			CHECK(within(eg, false), "moe_gate_up_swiglu_awq_gptq parity");
		}
		const Err eo = compare(got_out, ref_out.data(), ref_out.size());
		worst_dn = std::max(worst_dn, eo.max_abs);
		CHECK(within(eo, false), "moe_down_weighted_reduce_awq_gptq parity");

		mg.release();
		mu.release();
		md.release();
	}

	[x_buf release];
	[eid_buf release];
	[ew_buf release];
	[act_buf release];
	[out_buf release];
	std::printf(
		"[PASS] awq_gptq_metal_moe_decode_parity (separate+fused, gu=%.3e, down=%.3e)\n",
		worst_gu, worst_dn);
}

void test_grouped_moe_parity(id<MTLDevice> dev, id<MTLCommandQueue> queue,
                             const MetalQuantRegistry &reg, bool have_mpp)
{
	std::mt19937 rng(8501u);
	std::uniform_real_distribution<float> xdist(-0.8f, 0.8f);

	struct GrpCfg {
		uint32_t kind, bits, gs, K, d_ff, R_down;
		bool fused, has_qz, zp1, has_gidx, shared_gidx;
		PlaneDtype scale_dt;
	};
	const GrpCfg cfgs[] = {
		{kAwqGptqKindAwqGemm, 4u, 32u, 128u, 72u, 136u, false, true, false, false, false,
	         PlaneDtype::F16},
		{kAwqGptqKindAwqGemv, 4u, 16u, 128u, 72u, 80u, true, true, false, false, false,
	         PlaneDtype::BF16},
		{kAwqGptqKindGptq, 4u, 16u, 96u, 72u, 80u, false, true, true, true, false,
	         PlaneDtype::F16},
		{kAwqGptqKindGptq, 8u, 32u, 96u, 72u, 70u, true, false, false, true, true,
	         PlaneDtype::F32},
	};
	struct PathRun {
		MatmulPath path;
		uint32_t tile_m;
	};
	std::vector<PathRun> path_runs = {{MatmulPath::Wmma, METAL_MATMUL_BM_MMA}};
	if (have_mpp)
		path_runs.push_back({MatmulPath::Mpp, METAL_MATMUL_BM_MPP});

	double worst_gu = 0.0, worst_dn = 0.0;

	for (const GrpCfg &gc : cfgs) {
		const uint32_t E = 3u;
		const std::vector<uint32_t> counts = {68u, 0u, 13u};
		const uint32_t total_rows = 81u;

		AwqGptqHostExpert hg, hu, hd;
		hg.init(gc.K, gc.fused ? (2u * gc.d_ff) : gc.d_ff, E, gc.kind, gc.bits, gc.gs,
		        gc.has_qz, gc.zp1, gc.has_gidx, gc.shared_gidx, gc.scale_dt, rng, true);
		if (!gc.fused) {
			hu.init(gc.K, gc.d_ff, E, gc.kind, gc.bits, gc.gs, gc.has_qz, gc.zp1,
			        gc.has_gidx, gc.shared_gidx, gc.scale_dt, rng, true);
		}
		const uint32_t d_gs = (gc.kind == kAwqGptqKindAwqGemv && gc.has_qz)
		                              ? (gc.d_ff / 8u)
		                              : ((gc.d_ff % gc.gs == 0u) ? gc.gs : gc.d_ff);
		hd.init(gc.d_ff, gc.R_down, E, gc.kind, gc.bits, d_gs, gc.has_qz, gc.zp1,
		        gc.has_gidx, gc.shared_gidx, gc.scale_dt, rng, true);

		MetalExpertWeight mg = hg.upload_slice(dev, 0u, E);
		MetalExpertWeight mu = gc.fused ? MetalExpertWeight{} : hu.upload_slice(dev, 0u, E);
		MetalExpertWeight md = hd.upload_slice(dev, 0u, E);

		std::vector<float> sx_host(static_cast<size_t>(total_rows) * gc.K);
		for (float &v : sx_host)
			v = xdist(rng);

		std::vector<float> ref_act(static_cast<size_t>(total_rows) * gc.d_ff);
		std::vector<float> ref_out(static_cast<size_t>(total_rows) * gc.R_down);
		uint32_t row_off = 0u;
		for (uint32_t le = 0u; le < E; le++) {
			TensorView g2d{}, u2d{}, d2d{};
			CHECK(slice_weight_expert_2d(hg.tv, le, 0u, 0u, g2d) == 0,
			      "grp slice gate");
			CHECK(slice_weight_expert_2d(gc.fused ? hg.tv : hu.tv, le, 0u, 0u, u2d) ==
			              0,
			      "grp slice up");
			CHECK(slice_weight_expert_2d(hd.tv, le, 0u, 0u, d2d) == 0,
			      "grp slice down");
			const uint32_t u_row_off = gc.fused ? gc.d_ff : 0u;
			for (uint32_t m = 0u; m < counts[le]; m++) {
				const uint32_t row = row_off + m;
				const float *xr = sx_host.data() + static_cast<size_t>(row) * gc.K;
				float *ar = ref_act.data() + static_cast<size_t>(row) * gc.d_ff;
				for (uint32_t r = 0u; r < gc.d_ff; r++) {
					const float gv = dot_weight_row(g2d.bundle, r, xr, gc.K);
					const float uv =
						dot_weight_row(u2d.bundle, u_row_off + r, xr, gc.K);
					ar[r] = silu_ref(gv) * uv;
				}
				float *orow = ref_out.data() + static_cast<size_t>(row) * gc.R_down;
				for (uint32_t r = 0u; r < gc.R_down; r++)
					orow[r] = dot_weight_row(d2d.bundle, r, ar, gc.d_ff);
			}
			row_off += counts[le];
		}

		for (const PathRun &pr : path_runs) {
			std::vector<uint32_t> exp_offsets(E + 1u, 0u);
			for (uint32_t e = 0u; e < E; e++)
				exp_offsets[e + 1u] = exp_offsets[e] + counts[e];
			std::vector<MoeGroupTileDesc> tile_map;
			for (uint32_t e = 0u; e < E; e++) {
				for (uint32_t m = 0u; m < counts[e]; m += pr.tile_m) {
					tile_map.push_back(MoeGroupTileDesc{
						e, exp_offsets[e] + m,
						std::min(pr.tile_m, counts[e] - m), 0u});
				}
			}
			const uint32_t n_tiles = static_cast<uint32_t>(tile_map.size());
			MetalMoeIndirectArgs ind{};
			ind.gate_up[0] = (gc.d_ff + METAL_MATMUL_BN - 1u) / METAL_MATMUL_BN;
			ind.gate_up[1] = n_tiles;
			ind.gate_up[2] = 1u;
			ind.down[0] = (gc.R_down + METAL_MATMUL_BN - 1u) / METAL_MATMUL_BN;
			ind.down[1] = n_tiles;
			ind.down[2] = 1u;

			id<MTLBuffer> sx_buf =
				new_buf(dev, sx_host.data(), sx_host.size() * sizeof(float));
			id<MTLBuffer> tm_buf = new_buf(dev, tile_map.data(),
			                               tile_map.size() * sizeof(MetalMoeTileDesc));
			id<MTLBuffer> ia_buf = new_buf(dev, &ind, sizeof(ind));
			id<MTLBuffer> act_buf = new_buf(
				dev, nullptr, (ref_act.size() + kSentinelTail) * sizeof(float));
			id<MTLBuffer> in_act =
				new_buf(dev, ref_act.data(), ref_act.size() * sizeof(float));
			id<MTLBuffer> out_buf = new_buf(
				dev, nullptr, (ref_out.size() + kSentinelTail) * sizeof(float));
			fill_sentinel(act_buf);
			fill_sentinel(out_buf);

			int rc_scalar = 0, rc1 = -1, rc2 = -1;
			const bool ok = gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
				rc_scalar = reg.encode_moe_grouped_gate_up(
					enc, sx_buf, mg, mu, gc.fused, tm_buf, ia_buf, act_buf,
					gc.K, gc.d_ff, MatmulPath::Scalar);
				rc1 = reg.encode_moe_grouped_gate_up(enc, sx_buf, mg, mu, gc.fused,
				                                     tm_buf, ia_buf, act_buf, gc.K,
				                                     gc.d_ff, pr.path);
				rc2 = reg.encode_moe_grouped_down(enc, in_act, md, tm_buf, ia_buf,
				                                  out_buf, gc.d_ff, gc.R_down,
				                                  pr.path);
				return (rc1 == 0 && rc2 == 0) ? 0 : -1;
			});
			CHECK(rc_scalar == -ENOTSUP,
			      "grouped AwqGptq kernels reject Scalar with -ENOTSUP");
			CHECK(ok && rc1 == 0 && rc2 == 0, "grouped AwqGptq MoE completed");
			CHECK(written_exactly(act_buf, ref_act.size()),
			      "grouped gate_up wrote exact bounds");
			CHECK(written_exactly(out_buf, ref_out.size()),
			      "grouped down wrote exact bounds");

			const Err ea = compare(static_cast<const float *>([act_buf contents]),
			                       ref_act.data(), ref_act.size());
			const Err eo = compare(static_cast<const float *>([out_buf contents]),
			                       ref_out.data(), ref_out.size());
			worst_gu = std::max(worst_gu, ea.max_abs);
			worst_dn = std::max(worst_dn, eo.max_abs);
			CHECK(within(ea, true),
			      "moe_grouped_gate_up_swiglu_awq_gptq parity vs CPU oracle");
			CHECK(within(eo, true), "moe_grouped_down_awq_gptq parity vs CPU oracle");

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

	/* Negative test: n_experts == 0 rejected even with qzeros/g_idx */
	{
		AwqGptqHostExpert hg0;
		hg0.init(64u, 64u, 1u, kAwqGptqKindGptq, 4u, 16u, true, true, true, false,
		         PlaneDtype::F16, rng);
		MetalExpertWeight mg0 = hg0.upload_slice(dev, 0u, 1u);
		MetalExpertWeight bad_w = mg0;
		bad_w.n_experts = 0u;
		bad_w.bufs[2] = nil;
		id<MTLBuffer> dummy_buf = [dev newBufferWithLength:256
							   options:MTLResourceStorageModeShared];
		int rc_gu = 0, rc_dn = 0;
		gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
			rc_gu = reg.encode_moe_grouped_gate_up(enc, dummy_buf, bad_w, bad_w, false,
			                                       dummy_buf, dummy_buf, dummy_buf, 64u,
			                                       64u, MatmulPath::Auto);
			return rc_gu;
		});
		gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
			rc_dn = reg.encode_moe_grouped_down(enc, dummy_buf, bad_w, dummy_buf,
			                                    dummy_buf, dummy_buf, 64u, 64u,
			                                    MatmulPath::Auto);
			return rc_dn;
		});
		CHECK(rc_gu == -EINVAL && rc_dn == -EINVAL,
		      "grouped MoE AwqGptq rejects n_experts == 0");
		[dummy_buf release];
		mg0.release();
	}

	std::printf("[PASS] awq_gptq_metal_moe_grouped_parity (MMA%s, gu=%.3e, down=%.3e)\n",
	            have_mpp ? " + MPP" : "", worst_gu, worst_dn);
}

/* -------------------------------------------------------------------------- */
/* 4. End-to-end AwqGptqSafetensorsStore -> MetalBackend vs CpuRefBackend    */
/* -------------------------------------------------------------------------- */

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
		static uint64_t seq = 0u;
		path = fs::temp_directory_path() /
		       ("cinder_awq_gptq_metal_test_" + tag + "_" + std::to_string(getpid()) + "_" +
		        std::to_string(seq++));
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

void push_packed_layer(std::vector<SfTensor> &dst, const PackedLayer &pl)
{
	dst.push_back(pl.qweight);
	dst.push_back(pl.scales);
	if (pl.has_qzeros)
		dst.push_back(pl.qzeros);
	if (pl.has_g_idx)
		dst.push_back(pl.g_idx);
}

struct E2eResult {
	std::vector<float> prefill;
	std::vector<float> decode;
};

bool run_backend(ComputeBackend &be, const ModelStore &store, const ModelConfig &cfg,
                 uint32_t n_layers, uint32_t vocab, const std::vector<int32_t> &prefill,
                 int32_t dec_tok, E2eResult &out)
{
	out.prefill.assign(vocab, 0.0f);
	out.decode.assign(vocab, 0.0f);
	const uint32_t n = static_cast<uint32_t>(prefill.size());
	return be.load_model(store, cfg, 0u, n_layers, true, true) == 0 &&
	       be.alloc_state(64u) == 0 && be.embed_tokens(prefill.data(), n) == 0 &&
	       be.run_layer_range(0u, n_layers, 0u, n) == 0 &&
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
		      "CPU AwqGptq forward pass");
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
			      "set_matmul_path(Mpp) must return -ENOTSUP without Metal 4");
			continue;
		}
		CHECK(src == 0, "set_matmul_path");
		E2eResult gpu;
		CHECK(run_backend(*mtl, store, cfg, n_layers, vocab, prefill, dec_tok, gpu),
		      "Metal AwqGptq forward pass");

		for (int phase = 0; phase < 2; phase++) {
			const std::vector<float> &c = (phase == 0) ? cpu.prefill : cpu.decode;
			const std::vector<float> &g = (phase == 0) ? gpu.prefill : gpu.decode;
			float max_diff = 0.0f;
			for (uint32_t i = 0u; i < vocab; i++) {
				CHECK(std::isfinite(c[i]) && std::isfinite(g[i]),
				      "AwqGptq logits must be finite");
				max_diff = std::max(max_diff, std::fabs(c[i] - g[i]));
			}
			worst = std::max(worst, static_cast<double>(max_diff));
			const float limit = (path == MatmulPath::Scalar) ? 2e-3f : 5e-2f;
			if (max_diff >= limit) {
				std::fprintf(stderr, "  %s path=%s %s: max_abs=%.3e (limit=%.3e)\n",
				             label, matmul_path_name(path),
				             phase == 0 ? "prefill" : "decode", max_diff, limit);
			}
			CHECK(max_diff < limit, "Metal AwqGptq logits match CPU oracle");
			if (top2_margin(c) > 2.0f * max_diff + 1e-6f)
				CHECK(argmax_f32(c) == argmax_f32(g),
				      "Metal AwqGptq argmax matches CPU oracle");
		}
	}
	std::printf("[PASS] awq_gptq_metal_e2e_%s (Scalar/Wmma/%sAuto, worst max_abs=%.3e)\n",
	            label, have_mpp ? "Mpp/" : "", worst);
}

void test_e2e_dense(const char *tag, const JsonValue &qcfg, uint32_t kind, uint32_t bits,
                    uint32_t gs, bool has_qz, bool zp1, bool emit_gidx, bool perm_gidx,
                    PlaneDtype scale_dt, bool have_mpp)
{
	const uint32_t V = 64u, D = 64u, NH = 4u, NKV = 2u, HD = 16u, L = 2u;
	const uint32_t FF = (kind == kAwqGptqKindAwqGemv) ? 128u : 96u;
	TempDir td(tag);
	std::mt19937 rng(8601u + kind * 100u + bits * 10u + (has_qz ? 1u : 0u));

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
	cfg["quantization_config"] = qcfg;
	write_text(td.path / "config.json", json_stringify(cfg));

	std::vector<SfTensor> ts;
	std::uniform_real_distribution<float> edist(-0.25f, 0.25f);
	std::vector<float> emb(static_cast<size_t>(V) * D), head(static_cast<size_t>(V) * D);
	for (float &v : emb)
		v = edist(rng);
	for (float &v : head)
		v = edist(rng);
	add_float_sf(ts, "model.embed_tokens.weight", {V, D}, emb, PlaneDtype::BF16);
	add_float_sf(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f), PlaneDtype::BF16);
	add_float_sf(ts, "lm_head.weight", {V, D}, head, PlaneDtype::BF16);

	for (uint32_t l = 0u; l < L; l++) {
		const std::string p = "model.layers." + std::to_string(l) + ".";
		add_float_sf(ts, p + "input_layernorm.weight", {D}, std::vector<float>(D, 1.0f),
		             PlaneDtype::BF16);
		add_float_sf(ts, p + "post_attention_layernorm.weight", {D},
		             std::vector<float>(D, 1.0f), PlaneDtype::BF16);
		add_float_sf(ts, p + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f),
		             PlaneDtype::BF16);
		add_float_sf(ts, p + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f),
		             PlaneDtype::BF16);

		auto emit_proj = [&](const std::string &sub, uint32_t R, uint32_t K) {
			const uint32_t proj_gs = (gs == 0u) ? K : gs;
			PackedLayer pl = build_packed_layer(p + sub, kind, bits, proj_gs, has_qz,
			                                    zp1, emit_gidx, perm_gidx, scale_dt, 1u,
			                                    R, K, rng, (l == 0u));
			push_packed_layer(ts, pl);
		};
		emit_proj("self_attn.q_proj", NH * HD, D);
		emit_proj("self_attn.k_proj", NKV * HD, D);
		emit_proj("self_attn.v_proj", NKV * HD, D);
		emit_proj("self_attn.o_proj", D, NH * HD);
		emit_proj("mlp.gate_proj", FF, D);
		emit_proj("mlp.up_proj", FF, D);
		emit_proj("mlp.down_proj", D, FF);
	}
	write_safetensors_file(td.path / "model.safetensors", ts);

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
	ModelConfig mcfg{};
	CHECK(store->parse_model_config(mcfg, &err) == 0, err.c_str());

	const std::vector<int32_t> prefill = {1, 7, 13, 29, 4, 19, 35, 51, 2, 11, 23, 47};
	run_e2e_paths(tag, *store, mcfg, L, V, prefill, 9, have_mpp);
}

void test_e2e_moe(const char *tag, const JsonValue &qcfg, uint32_t kind, uint32_t bits, uint32_t gs,
                  bool has_qz, bool zp1, bool emit_gidx, bool perm_gidx, bool use_3d_switch,
                  PlaneDtype scale_dt, bool have_mpp)
{
	const uint32_t V = 64u, D = 64u, FF = 64u, NH = 4u, NKV = 2u, HD = 16u, E = 4u;
	TempDir td(tag);
	std::mt19937 rng(8701u + kind * 50u + (use_3d_switch ? 1u : 0u));

	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"] = "qwen3_moe";
	cfg["vocab_size"] = static_cast<int64_t>(V);
	cfg["num_hidden_layers"] = 1;
	cfg["hidden_size"] = static_cast<int64_t>(D);
	cfg["intermediate_size"] = static_cast<int64_t>(FF);
	cfg["moe_intermediate_size"] = static_cast<int64_t>(FF);
	cfg["num_experts"] = static_cast<int64_t>(E);
	cfg["num_experts_per_tok"] = 2;
	cfg["num_attention_heads"] = static_cast<int64_t>(NH);
	cfg["num_key_value_heads"] = static_cast<int64_t>(NKV);
	cfg["head_dim"] = static_cast<int64_t>(HD);
	cfg["rms_norm_eps"] = 1e-6;
	cfg["rope_theta"] = 10000.0;
	cfg["tie_word_embeddings"] = false;
	cfg["quantization_config"] = qcfg;
	write_text(td.path / "config.json", json_stringify(cfg));

	std::vector<SfTensor> ts;
	std::uniform_real_distribution<float> edist(-0.2f, 0.2f);
	std::vector<float> emb(V * D), head(V * D), router(E * D);
	for (float &v : emb)
		v = edist(rng);
	for (float &v : head)
		v = edist(rng);
	for (float &v : router)
		v = edist(rng);
	add_float_sf(ts, "model.embed_tokens.weight", {V, D}, emb, PlaneDtype::BF16);
	add_float_sf(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f), PlaneDtype::BF16);
	add_float_sf(ts, "lm_head.weight", {V, D}, head, PlaneDtype::BF16);
	add_float_sf(ts, "model.layers.0.input_layernorm.weight", {D}, std::vector<float>(D, 1.0f),
	             PlaneDtype::BF16);
	add_float_sf(ts, "model.layers.0.post_attention_layernorm.weight", {D},
	             std::vector<float>(D, 1.0f), PlaneDtype::BF16);
	add_float_sf(ts, "model.layers.0.self_attn.q_norm.weight", {HD},
	             std::vector<float>(HD, 1.0f), PlaneDtype::BF16);
	add_float_sf(ts, "model.layers.0.self_attn.k_norm.weight", {HD},
	             std::vector<float>(HD, 1.0f), PlaneDtype::BF16);
	add_float_sf(ts, "model.layers.0.mlp.gate.weight", {E, D}, router, PlaneDtype::BF16);

	auto emit2d = [&](const std::string &stem, uint32_t R, uint32_t K, bool perm) {
		PackedLayer pl = build_packed_layer(stem, kind, bits, gs, has_qz, zp1, emit_gidx,
		                                    perm, scale_dt, 1u, R, K, rng, true);
		push_packed_layer(ts, pl);
	};
	emit2d("model.layers.0.self_attn.q_proj", NH * HD, D, perm_gidx);
	emit2d("model.layers.0.self_attn.k_proj", NKV * HD, D, false);
	emit2d("model.layers.0.self_attn.v_proj", NKV * HD, D, perm_gidx);
	emit2d("model.layers.0.self_attn.o_proj", D, NH * HD, false);

	if (use_3d_switch) {
		const std::string sp = "model.layers.0.mlp.switch_mlp.";
		push_packed_layer(ts, build_packed_layer(sp + "gate_proj", kind, bits, gs, has_qz,
		                                         zp1, emit_gidx, perm_gidx, scale_dt, E, FF,
		                                         D, rng, true));
		push_packed_layer(ts, build_packed_layer(sp + "up_proj", kind, bits, gs, has_qz,
		                                         zp1, emit_gidx, perm_gidx, scale_dt, E, FF,
		                                         D, rng, true));
		push_packed_layer(ts, build_packed_layer(sp + "down_proj", kind, bits, gs, has_qz,
		                                         zp1, emit_gidx, perm_gidx, scale_dt, E, D,
		                                         FF, rng, true));
	} else {
		for (uint32_t e = 0u; e < E; e++) {
			const std::string ep =
				"model.layers.0.mlp.experts." + std::to_string(e) + ".";
			const bool perm = perm_gidx && (e > 0u);
			emit2d(ep + "gate_proj", FF, D, perm);
			emit2d(ep + "up_proj", FF, D, perm);
			emit2d(ep + "down_proj", D, FF, perm);
		}
	}

	write_safetensors_file(td.path / "model.safetensors", ts);

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
	ModelConfig mcfg{};
	CHECK(store->parse_model_config(mcfg, &err) == 0, err.c_str());

	const std::vector<int32_t> prefill = {1, 5, 11, 17, 23, 31, 37, 43, 47, 53, 59, 61};
	run_e2e_paths(tag, *store, mcfg, 1u, V, prefill, 7, have_mpp);
}

void test_all_e2e(bool have_mpp)
{
	/* 1. Dense AWQ GEMM */
	{
		JsonValue q = JsonValue::make_object();
		q["quant_method"] = "awq";
		q["bits"] = 4;
		q["group_size"] = 32;
		q["zero_point"] = true;
		q["version"] = "gemm";
		test_e2e_dense("dense_awq_gemm", q, kAwqGptqKindAwqGemm, 4u, 32u, true, false,
		               false, false, PlaneDtype::F16, have_mpp);
	}
	/* 2. Dense AWQ GEMV */
	{
		JsonValue q = JsonValue::make_object();
		q["quant_method"] = "awq";
		q["bits"] = 4;
		q["group_size"] = 8;
		q["zero_point"] = true;
		q["version"] = "gemv";
		test_e2e_dense("dense_awq_gemv", q, kAwqGptqKindAwqGemv, 4u, 8u, true, false, false,
		               false, PlaneDtype::BF16, have_mpp);
	}
	/* 3. Dense GPTQ 4-bit v1, desc_act=true */
	{
		JsonValue q = JsonValue::make_object();
		q["quant_method"] = "gptq";
		q["bits"] = 4;
		q["group_size"] = 16;
		q["sym"] = false;
		q["desc_act"] = true;
		q["checkpoint_format"] = "gptq";
		test_e2e_dense("dense_gptq4_v1_desc_act", q, kAwqGptqKindGptq, 4u, 16u, true, true,
		               true, true, PlaneDtype::F16, have_mpp);
	}
	/* 4. Dense GPTQ 4-bit v2 symmetric (no qzeros) */
	{
		JsonValue q = JsonValue::make_object();
		q["quant_method"] = "gptq";
		q["bits"] = 4;
		q["group_size"] = 32;
		q["sym"] = true;
		q["desc_act"] = false;
		q["checkpoint_format"] = "gptq_v2";
		test_e2e_dense("dense_gptq4_v2_sym", q, kAwqGptqKindGptq, 4u, 32u, false, false,
		               false, false, PlaneDtype::BF16, have_mpp);
	}
	/* 5. Dense GPTQ 8-bit group_size=-1 */
	{
		JsonValue q = JsonValue::make_object();
		q["quant_method"] = "gptq";
		q["bits"] = 8;
		q["group_size"] = -1;
		q["sym"] = false;
		q["desc_act"] = false;
		q["checkpoint_format"] = "gptq_v2";
		test_e2e_dense("dense_gptq8_gs_full", q, kAwqGptqKindGptq, 8u, 0u, true, false,
		               false, false, PlaneDtype::F16, have_mpp);
	}
	/* 6. MoE stacked per-expert GPTQ 4-bit v2 desc_act=true (mixed seq + permuted experts) */
	{
		JsonValue q = JsonValue::make_object();
		q["quant_method"] = "gptq";
		q["bits"] = 4;
		q["group_size"] = 16;
		q["sym"] = false;
		q["desc_act"] = true;
		q["checkpoint_format"] = "gptq_v2";
		test_e2e_moe("moe_stacked_gptq4_v2_desc_act", q, kAwqGptqKindGptq, 4u, 16u, true,
		             false, true, true, false, PlaneDtype::F16, have_mpp);
	}
	/* 7. MoE native 3D AWQ GEMM */
	{
		JsonValue q = JsonValue::make_object();
		q["quant_method"] = "awq";
		q["bits"] = 4;
		q["group_size"] = 32;
		q["zero_point"] = true;
		q["version"] = "gemm";
		test_e2e_moe("moe_3d_awq_gemm", q, kAwqGptqKindAwqGemm, 4u, 32u, true, false, false,
		             false, true, PlaneDtype::F16, have_mpp);
	}
}

} /* namespace */

int main()
{
	@autoreleasepool {
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		if (dev == nil) {
			std::fprintf(stderr,
			             "test_engine_awq_gptq_metal: no Metal device available\n");
			return 1;
		}
		id<MTLCommandQueue> queue = [dev newCommandQueue];
		id<MTLLibrary> lib = load_test_metal_library(dev);
		if (queue == nil || lib == nil) {
			if (lib != nil)
				[lib release];
			if (queue != nil)
				[queue release];
			[dev release];
			return 1;
		}
		id<MTLLibrary> lib4 = load_metal4_library(dev);
		const bool have_mpp = (lib4 != nil);

		MetalQuantRegistry reg, reg_no_mpp;
		if (reg.init_pipelines(dev, lib, lib4) != 0 ||
		    reg_no_mpp.init_pipelines(dev, lib) != 0) {
			std::fprintf(stderr, "test_engine_awq_gptq_metal: init_pipelines failed\n");
			g_fails++;
		} else {
			test_registry_validation_and_rollback(dev, queue, lib, lib4, reg,
			                                      reg_no_mpp);
			test_dense_matmul_parity(dev, queue, reg, have_mpp);
			test_awq_gemv_row_slice_parity(dev, queue, reg, have_mpp);
			test_moe_decode_parity(dev, queue, reg);
			test_grouped_moe_parity(dev, queue, reg, have_mpp);
		}

		test_all_e2e(have_mpp);

		if (lib4 != nil)
			[lib4 release];
		[lib release];
		[queue release];
		[dev release];
	}

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_awq_gptq_metal: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_engine_awq_gptq_metal: ALL TESTS PASSED\n");
	return 0;
}
