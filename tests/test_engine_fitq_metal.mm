/*
 * Cinder: tests/test_engine_fitq_metal.mm
 *
 * Live Apple Silicon Metal 3.1 / Metal 4 parity and validation tests for
 * WeightFormat::Fitq (native zero-copy 2-4 plane FITQ v1.0):
 *   1. MetalQuantRegistry registration, bundle/weight/expert validation,
 *      -ENOTSUP embedding (Packed/Plain8) and Metal 4 MPP guards.
 *   2. Embedding lookup parity vs CPU oracle for int8row and packedrow across
 *      all 7 codes (t2..t6), including short circular tail rings, inline vs
 *      buffer token_ids, OOB token IDs, and sentinel tail guards.
 *   3. Dense matmul parity vs CPU oracle across all 7 codes (t2..t6), plain8,
 *      int8row, and packedrow; rot_in in {1, 16, 128, 512, 4096}; rot_out in
 *      {1, 16, 32, 128}; Scalar, Wmma, Mpp, and Auto; bias, non-zero
 *      x_byte_offset, non-32-multiple K, non-128-multiple R, sentinel tails.
 *   4. MoE parity (encode_moe_gate_up + encode_moe_down): uniform fused &
 *      separate (distinct sign_in/rot_in), heterogeneous mixed-code experts
 *      (t2p5/t3p5/t4/plain8 with mixed rot_in in {1, 2, 16, 64} and mixed
 *      rot_out in {1, 16, 32}), partial exp_start/exp_end, remote-only tokens.
 *   5. End-to-end MetalBackend vs CpuRefBackend forward-pass parity (prefill +
 *      decode) on synthetic dense Qwen3 and mixed-expert Qwen35Moe .fitq
 *      checkpoints across Scalar, Wmma, Mpp, and Auto.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <mach-o/dyld.h>

#include "backend.h"
#include "ggml_dequant.h"
#include "json.h"
#include "kernels/metal_params.h"
#include "metal_quant_fitq.h"
#include "metal_quant_ops.h"
#include "model_config.h"
#include "model_store.h"
#include "quant_fitq.h"
#include "quant_format.h"
#include "scheduler.h"
#include "metal_ops_embedded.inc"

#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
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

constexpr double kScalarMaxAbs = 2e-4;
constexpr double kScalarRelL2  = 2e-5;
constexpr double kMcRelL2      = 3e-3;
constexpr double kMcAtol       = 2.5e-2;
constexpr double kMcRtol       = 1.5e-2;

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
	double max_abs    = 0.0;
	double rel_l2     = 0.0;
	bool   mc_elem_ok = true;
	bool   finite     = true;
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
		const double r     = static_cast<double>(ref[i]);
		const double d     = static_cast<double>(got[i]) - r;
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

uint16_t f32_to_f16_bits(float v)
{
	return f32_to_f16(v);
}

uint32_t f32_bits(float v)
{
	uint32_t u = 0u;
	std::memcpy(&u, &v, sizeof(u));
	return u;
}

float silu_ref(float v)
{
	return static_cast<float>(static_cast<double>(v) / (1.0 + std::exp(-static_cast<double>(v))));
}

uint32_t ulog2(uint32_t v)
{
	uint32_t lg = 0u;
	while ((1u << lg) < v)
		lg++;
	return lg;
}

/* -------------------------------------------------------------------------- */
/* Metal libraries                                                            */
/* -------------------------------------------------------------------------- */

id<MTLLibrary> compile_metal31_library(id<MTLDevice> dev)
{
	NSString *src = [[NSString alloc] initWithBytes:kEmbeddedMetalOpsSource
						 length:sizeof(kEmbeddedMetalOpsSource) - 1u
					       encoding:NSUTF8StringEncoding];
	NSError *err = nil;
	id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
	[src release];
	if (lib == nil) {
		const char *desc = err != nil ? [[err localizedDescription] UTF8String] : "unknown error";
		std::fprintf(stderr, "Metal 3.1 library compile failed: %s\n", desc);
	}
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
	std::vector<fs::path> cands;
	const char *env = std::getenv("CINDER_METAL4_METALLIB");
	if (env && env[0] != '\0')
		cands.emplace_back(env);
	char exe[4096];
	uint32_t sz = sizeof(exe);
	if (_NSGetExecutablePath(exe, &sz) == 0) {
		std::error_code ec;
		fs::path dir = fs::weakly_canonical(fs::path(exe), ec).parent_path();
		if (!ec) {
			cands.push_back(dir / "engine" / "metal4_ops.metallib");
			cands.push_back(dir.parent_path() / "engine" / "metal4_ops.metallib");
			cands.push_back(dir.parent_path().parent_path() / "engine" / "metal4_ops.metallib");
			cands.push_back(dir / "metal4_ops.metallib");
		}
	}
	cands.emplace_back("build/engine/metal4_ops.metallib");
	for (const fs::path &p : cands) {
		if (access(p.c_str(), R_OK) != 0)
			continue;
		NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:p.c_str()]];
		NSError *err = nil;
		id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
		if (lib != nil)
			return lib;
		std::fprintf(stderr, "Metal 4 library '%s' failed to load: %s\n", p.c_str(),
			     err != nil ? [[err localizedDescription] UTF8String] : "unknown error");
	}
	return nil;
}

/* -------------------------------------------------------------------------- */
/* Synthetic WeightBundle + MetalWeight / MetalExpertWeight builders          */
/* -------------------------------------------------------------------------- */

struct HostFitqMatrix {
	std::vector<uint8_t> p0;
	std::vector<uint8_t> p1;
	std::vector<uint8_t> si;
	std::vector<uint8_t> so;
	TensorView           tv{};
};

void fill_random_signs(std::vector<uint8_t> &dst, uint32_t n, std::mt19937 &rng)
{
	const size_t nw = (n + 31u) / 32u;
	dst.assign(nw * 4u, 0u);
	for (size_t i = 0u; i < nw; i++) {
		uint32_t w = rng();
		if (i + 1u == nw && (n & 31u) != 0u)
			w &= (1u << (n & 31u)) - 1u;
		std::memcpy(dst.data() + i * 4u, &w, 4u);
	}
}

void clear_packedrow_tail_pad(const FitqCodeSpec &sp, uint32_t d, uint8_t *row_ptr, uint32_t S)
{
	const uint32_t rem = d & 255u;
	if (rem == 0u)
		return;
	const uint32_t full_w  = (d / 256u) * sp.W;
	const uint32_t n_steps = rem / 4u;
	if (sp.f_bits != 0u) {
		const uint32_t B_c  = n_steps * sp.kS_c;
		const uint32_t W_c  = (B_c + 31u) / 32u;
		const uint32_t cpad = 32u * W_c - B_c;
		if (cpad > 0u && full_w + W_c <= S) {
			uint8_t *p = row_ptr + static_cast<size_t>(full_w + W_c - 1u) * 4u;
			uint32_t v = read_u32_le(p) & ~((1u << cpad) - 1u);
			std::memcpy(p, &v, 4u);
		}
	} else {
		const uint32_t B   = n_steps * sp.kS;
		const uint32_t nw  = (B + 31u) / 32u;
		const uint32_t pad = 32u * nw - B;
		if (pad > 0u && full_w + nw <= S) {
			uint8_t *p = row_ptr + static_cast<size_t>(full_w + nw - 1u) * 4u;
			uint32_t v = read_u32_le(p) & ~((1u << pad) - 1u);
			std::memcpy(p, &v, 4u);
		}
	}
}

HostFitqMatrix make_host_matrix(FitqKind kind,
				FitqCode code,
				uint32_t K,
				uint32_t R,
				uint32_t rot_in,
				uint32_t rot_out,
				std::mt19937 &rng,
				float scale_base = 0.02f)
{
	HostFitqMatrix m;
	const bool has_si = (rot_in > 1u);
	const bool has_so = (rot_out > 1u);
	const uint32_t flags = fitq_pack_flags(kind, code, ulog2(rot_in), ulog2(rot_out),
					       has_si, has_so, false);

	m.p1.resize(static_cast<size_t>(R) * 2u);
	for (uint32_t r = 0u; r < R; r++) {
		uint16_t h = f32_to_f16_bits(scale_base * (0.75f + 0.03f * (r % 13u)));
		std::memcpy(m.p1.data() + r * 2u, &h, 2u);
	}
	if (has_si)
		fill_random_signs(m.si, K, rng);
	if (has_so)
		fill_random_signs(m.so, R, rng);

	WeightBundle &wb = m.tv.bundle;
	wb.format       = WeightFormat::Fitq;
	wb.ggml_type    = GgmlType::Unknown;
	wb.n_planes     = fitq_expected_n_planes(flags);
	wb.format_flags = flags;
	wb.materialized = true;

	if (kind == FitqKind::Packed) {
		const FitqCodeSpec *sp = fitq_code_spec(code);
		const uint32_t strip_b = (K / 16u) * sp->W * 4u;
		m.p0.resize(static_cast<size_t>(R / 16u) * strip_b);
		for (size_t i = 0u; i < m.p0.size(); i += 4u) {
			uint32_t w = rng();
			std::memcpy(m.p0.data() + i, &w, 4u);
		}
		const float unit_f = 0.0625f;
		wb.bits              = sp->bits_half / 2u;
		wb.format_meta[0]    = fitq_pack_meta0(f32_bits(unit_f), sp->W);
		wb.planes[0].dtype   = PlaneDtype::U32;
		wb.planes[0].layout  = PlaneLayout::Tiled2D;
		wb.planes[0].tile_r  = 16u;
		wb.planes[0].tile_k  = 16u;
		wb.planes[0].row_bytes = strip_b;
		wb.planes[0].data    = m.p0.data();
		wb.planes[0].nbytes  = m.p0.size();
	} else if (kind == FitqKind::Plain8 || kind == FitqKind::Int8Row) {
		m.p0.resize(static_cast<size_t>(R) * K);
		for (uint8_t &b : m.p0)
			b = static_cast<uint8_t>(rng() & 0xFFu);
		wb.bits                = 8u;
		wb.format_meta[0]      = fitq_pack_meta0(0x3F800000u, 0u);
		wb.planes[0].dtype     = PlaneDtype::U8;
		wb.planes[0].layout    = PlaneLayout::RowMajor;
		wb.planes[0].row_bytes = K;
		wb.planes[0].data      = m.p0.data();
		wb.planes[0].nbytes    = m.p0.size();
	} else {
		/* PackedRow */
		const FitqCodeSpec *sp = fitq_code_spec(code);
		const uint32_t S = fitq_packedrow_row_words(*sp, K);
		m.p0.resize(static_cast<size_t>(R) * S * 4u);
		for (size_t i = 0u; i < m.p0.size(); i += 4u) {
			uint32_t w = rng();
			std::memcpy(m.p0.data() + i, &w, 4u);
		}
		for (uint32_t r = 0u; r < R; r++)
			clear_packedrow_tail_pad(*sp, K, m.p0.data() + static_cast<size_t>(r) * S * 4u, S);
		const float unit_f = 0.05f;
		wb.bits                = sp->bits_half / 2u;
		wb.format_meta[0]      = fitq_pack_meta0(f32_bits(unit_f), S);
		wb.planes[0].dtype     = PlaneDtype::U32;
		wb.planes[0].layout    = PlaneLayout::RowMajor;
		wb.planes[0].row_bytes = S * 4u;
		wb.planes[0].data      = m.p0.data();
		wb.planes[0].nbytes    = m.p0.size();
	}

	wb.planes[1].dtype     = PlaneDtype::F16;
	wb.planes[1].layout    = PlaneLayout::OutputVec;
	wb.planes[1].row_bytes = 2u;
	wb.planes[1].data      = m.p1.data();
	wb.planes[1].nbytes    = m.p1.size();

	if (has_si) {
		const uint32_t idx = fitq_sign_in_plane(flags);
		wb.planes[idx].dtype     = PlaneDtype::U32;
		wb.planes[idx].layout    = PlaneLayout::InputVec;
		wb.planes[idx].row_bytes = 0u;
		wb.planes[idx].data      = m.si.data();
		wb.planes[idx].nbytes    = m.si.size();
	}
	if (has_so) {
		const uint32_t idx = fitq_out_signs_plane(flags);
		wb.planes[idx].dtype     = PlaneDtype::U32;
		wb.planes[idx].layout    = PlaneLayout::Tiled2D;
		wb.planes[idx].tile_r    = 32u;
		wb.planes[idx].tile_k    = 1u;
		wb.planes[idx].row_bytes = 4u;
		wb.planes[idx].data      = m.so.data();
		wb.planes[idx].nbytes    = m.so.size();
	}

	m.tv.format  = WeightFormat::Fitq;
	m.tv.type    = GgmlType::Unknown;
	m.tv.ndims   = 2u;
	m.tv.dims[0] = K;
	m.tv.dims[1] = R;
	m.tv.dims[2] = 1u;
	m.tv.dims[3] = 1u;
	m.tv.data    = m.p0.data();
	m.tv.nbytes  = m.p0.size();
	return m;
}

MetalWeight upload_metal_weight(id<MTLDevice> dev, const TensorView &tv)
{
	MetalWeight mw{};
	const WeightBundle &wb = tv.bundle;
	mw.format         = wb.format;
	mw.type           = GgmlType::Unknown;
	mw.n_planes       = wb.n_planes;
	mw.bits           = wb.bits;
	mw.group_size     = wb.group_size;
	mw.format_flags   = wb.format_flags;
	mw.format_meta[0] = wb.format_meta[0];
	mw.format_meta[1] = wb.format_meta[1];
	mw.K              = static_cast<uint32_t>(tv.dims[0]);
	mw.R              = static_cast<uint32_t>(tv.dims[1]);
	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		mw.plane_dtypes[p]   = wb.planes[p].dtype;
		mw.plane_layouts[p]  = wb.planes[p].layout;
		mw.row_bytes[p]      = wb.planes[p].row_bytes;
		mw.plane_bytes[p]    = wb.planes[p].nbytes;
		mw.tile_r[p]         = wb.planes[p].tile_r;
		mw.tile_k[p]         = wb.planes[p].tile_k;
		mw.tile_row_phase[p] = wb.planes[p].tile_row_phase;
		mw.bufs[p]           = new_buf(dev, wb.planes[p].data, wb.planes[p].nbytes);
	}
	return mw;
}

std::vector<float> cpu_matmul_ref(const TensorView &tv,
				  const std::vector<float> &x,
				  uint32_t n_tokens,
				  const std::vector<float> *bias)
{
	const uint32_t K = static_cast<uint32_t>(tv.dims[0]);
	const uint32_t R = static_cast<uint32_t>(tv.dims[1]);
	std::vector<float> y(static_cast<size_t>(n_tokens) * R, 0.0f);
	std::vector<float> row(K);
	for (uint32_t r = 0u; r < R; r++) {
		dequant_weight_row(tv.bundle, r, K, row.data());
		const double bv = bias ? static_cast<double>((*bias)[r]) : 0.0;
		for (uint32_t t = 0u; t < n_tokens; t++) {
			double acc = 0.0;
			for (uint32_t k = 0u; k < K; k++)
				acc += static_cast<double>(x[static_cast<size_t>(t) * K + k]) *
				       static_cast<double>(row[k]);
			y[static_cast<size_t>(t) * R + r] = static_cast<float>(acc + bv);
		}
	}
	return y;
}

/* -------------------------------------------------------------------------- */
/* Test 1: Registry, validation, and error guards                             */
/* -------------------------------------------------------------------------- */

void test_registry_and_validation(id<MTLDevice> dev,
				  id<MTLCommandQueue> queue,
				  const MetalQuantRegistry &reg,
				  const MetalQuantRegistry &reg_no_mpp)
{
	CHECK(reg.find_ops(WeightFormat::Fitq) != nullptr, "Fitq registered in MetalQuantRegistry");
	CHECK(reg.supports_grouped_moe(WeightFormat::Fitq),
	      "FITQ reports supports_grouped_moe == true");

	std::mt19937 rng(1001u);
	HostFitqMatrix hm = make_host_matrix(FitqKind::Packed, FitqCode::T4, 64u, 32u, 16u, 16u, rng);
	MetalWeight mw = upload_metal_weight(dev, hm.tv);
	CHECK(reg.supports_weight(mw), "valid 4-plane FITQ MetalWeight accepted");

	/* Non-zero tile_row_phase rejected */
	mw.tile_row_phase[0] = 1u;
	CHECK(!reg.supports_weight(mw), "FITQ rejects non-zero tile_row_phase");
	mw.tile_row_phase[0] = 0u;

	/* Short plane buffer rejected */
	id<MTLBuffer> orig_p0 = mw.bufs[0];
	mw.bufs[0] = new_buf(dev, nullptr, 16u);
	CHECK(!reg.supports_weight(mw), "FITQ rejects undersized plane 0 buffer");
	[mw.bufs[0] release];
	mw.bufs[0] = orig_p0;

	/* Packed/Plain8 embedding must return -ENOTSUP */
	id<MTLBuffer> out_buf = new_buf(dev, nullptr, 64u * sizeof(float));
	id<MTLBuffer> x_buf   = new_buf(dev, nullptr, 16u * 64u * sizeof(float));
	id<MTLBuffer> y_buf   = new_buf(dev, nullptr, 16u * 32u * sizeof(float));
	id<MTLBuffer> dummy   = new_buf(dev, nullptr, 64u);
	const int32_t tok0 = 0;
	int rc = 0;
	gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
		return reg.encode_embed(enc, mw, &tok0, nil, out_buf, 1u, 64u);
	}, &rc);
	CHECK(rc == -ENOTSUP, "FITQ Packed encode_embed returns -ENOTSUP");

	/* Mpp without Metal 4 library returns -ENOTSUP */
	gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
		return reg_no_mpp.encode_matmul(enc, x_buf, 0u, 16u, mw, nil, dummy, y_buf, MatmulPath::Mpp);
	}, &rc);
	CHECK(rc == -ENOTSUP, "FITQ MatmulPath::Mpp without metal4_library returns -ENOTSUP");

	/* Misaligned x_byte_offset returns -EINVAL */
	gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
		return reg.encode_matmul(enc, x_buf, 2u, 1u, mw, nil, dummy, y_buf, MatmulPath::Scalar);
	}, &rc);
	CHECK(rc == -EINVAL, "FITQ rejects unaligned x_byte_offset");

	/* init_pipelines partial-failure rollback: library has fitq_rotate_in only, missing subsequent kernels */
	{
		NSString *partial_src =
			@"#include <metal_stdlib>\n"
			 "using namespace metal;\n"
			 "kernel void fitq_rotate_in(device float *a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] = 0.0f; }\n";
		NSError *perr = nil;
		id<MTLLibrary> partial_lib = [dev newLibraryWithSource:partial_src options:nil error:&perr];
		CHECK(partial_lib != nil, "partial Metal library compile failed");
		const MetalQuantOps &ops = metal_fitq_quant_ops();
		void *pst = metal_fitq_state_create();
		CHECK(pst != nullptr, "metal_fitq_state_create returned null");
		CHECK(ops.init_pipelines(pst, dev, partial_lib, nil) == -EIO,
		      "FITQ init_pipelines must return -EIO on missing kernel symbols");
		CHECK(!ops.supports_weight(pst, mw),
		      "FITQ state must remain unusable after partial init_pipelines failure");
		ops.release_pipelines(pst);
		metal_fitq_state_destroy(pst);
		[partial_lib release];
	}

	[dummy release];
	[y_buf release];
	[x_buf release];
	[out_buf release];
	mw.release();
	std::printf("[PASS] fitq_metal_registry_and_validation\n");
}

/* -------------------------------------------------------------------------- */
/* Test 2: Embedding lookups (int8row & packedrow across all 7 codes)         */
/* -------------------------------------------------------------------------- */

void test_embed_parity(id<MTLDevice> dev,
		       id<MTLCommandQueue> queue,
		       const MetalQuantRegistry &reg)
{
	std::mt19937 rng(2002u);
	const std::vector<int32_t> toks = {0, 7, 15, -1, 32, 3, 14}; /* includes negative & OOB */
	const uint32_t V = 32u;
	double worst = 0.0;

	/* 2a. int8row with non-256-multiple d_model=300 and inline vs buffer token_ids */
	for (uint32_t d : {128u, 300u}) {
		HostFitqMatrix hm = make_host_matrix(FitqKind::Int8Row, FitqCode::None, d, V, 1u, 1u, rng);
		MetalWeight mw = upload_metal_weight(dev, hm.tv);
		CHECK(reg.supports_weight(mw), "int8row embed weight supported");

		std::vector<float> ref(toks.size() * d, 0.0f);
		for (size_t t = 0u; t < toks.size(); t++) {
			if (toks[t] >= 0 && static_cast<uint32_t>(toks[t]) < V)
				dequant_weight_row(hm.tv.bundle, static_cast<uint64_t>(toks[t]), d,
						   ref.data() + t * d);
		}

		id<MTLBuffer> tok_buf = new_buf(dev, toks.data(), toks.size() * sizeof(int32_t));
		id<MTLBuffer> out_buf = new_buf(dev, nullptr, (toks.size() * d + kSentinelTail) * sizeof(float));
		for (int use_buf = 0; use_buf < 2; use_buf++) {
			fill_sentinel(out_buf);
			CHECK(gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
				return reg.encode_embed(enc, mw,
							use_buf ? nullptr : toks.data(),
							use_buf ? tok_buf : nil,
							out_buf,
							static_cast<uint32_t>(toks.size()), d);
			}), "int8row embed dispatch");
			CHECK(written_exactly(out_buf, toks.size() * d), "int8row embed sentinel tail intact");
			const Err e = compare(static_cast<const float *>([out_buf contents]),
					      ref.data(), toks.size() * d);
			worst = std::max(worst, e.max_abs);
			CHECK(e.finite && e.max_abs <= 1e-6, "int8row embed matches CPU oracle");
		}
		[out_buf release];
		[tok_buf release];
		mw.release();
	}

	/* 2b. packedrow across all 7 codes, full 256-val piece and short tail rings (288, 320) */
	const FitqCode codes[] = {FitqCode::T2, FitqCode::T2p5, FitqCode::T3, FitqCode::T3p5,
				  FitqCode::T4, FitqCode::T5, FitqCode::T6};
	for (FitqCode c : codes) {
		for (uint32_t d : {256u, 288u, 320u}) {
			HostFitqMatrix hm = make_host_matrix(FitqKind::PackedRow, c, d, V, 1u, 1u, rng);
			MetalWeight mw = upload_metal_weight(dev, hm.tv);
			CHECK(reg.supports_weight(mw), "packedrow embed weight supported");

			std::vector<float> ref(toks.size() * d, 0.0f);
			for (size_t t = 0u; t < toks.size(); t++) {
				if (toks[t] >= 0 && static_cast<uint32_t>(toks[t]) < V)
					dequant_weight_row(hm.tv.bundle, static_cast<uint64_t>(toks[t]), d,
							   ref.data() + t * d);
			}
			id<MTLBuffer> out_buf = new_buf(dev, nullptr,
							(toks.size() * d + kSentinelTail) * sizeof(float));
			fill_sentinel(out_buf);
			CHECK(gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
				return reg.encode_embed(enc, mw, toks.data(), nil, out_buf,
							static_cast<uint32_t>(toks.size()), d);
			}), "packedrow embed dispatch");
			CHECK(written_exactly(out_buf, toks.size() * d), "packedrow embed sentinel tail intact");
			const Err e = compare(static_cast<const float *>([out_buf contents]),
					      ref.data(), toks.size() * d);
			worst = std::max(worst, e.max_abs);
			if (!e.finite || e.max_abs > 1e-6) {
				std::fprintf(stderr, "  packedrow code=%u d=%u max_abs=%.3e\n",
					     static_cast<unsigned>(c), d, e.max_abs);
			}
			CHECK(e.finite && e.max_abs <= 1e-6, "packedrow embed matches CPU oracle");
			[out_buf release];
			mw.release();
		}
	}
	std::printf("[PASS] fitq_metal_embed_parity (int8row + all 7 packedrow codes, worst max_abs=%.3e)\n",
		    worst);
}

/* -------------------------------------------------------------------------- */
/* Test 3: Dense matmul parity across all 7 codes, plain8/int8row/packedrow   */
/* -------------------------------------------------------------------------- */

void test_dense_matmul_parity(id<MTLDevice> dev,
			      id<MTLCommandQueue> queue,
			      const MetalQuantRegistry &reg,
			      bool have_mpp)
{
	struct Case {
		const char *label;
		FitqKind    kind;
		FitqCode    code;
		uint32_t    K;
		uint32_t    R;
		uint32_t    rot_in;
		uint32_t    rot_out;
		bool        with_bias;
		size_t      x_off_elems;
	};

	const Case cases[] = {
		{"t2_r1_r1",          FitqKind::Packed,    FitqCode::T2,   64u,   48u,    1u,   1u, false, 0u},
		{"t2p5_r16_r16",      FitqKind::Packed,    FitqCode::T2p5, 64u,   48u,   16u,  16u, true,  16u},
		{"t3_r128_r128",      FitqKind::Packed,    FitqCode::T3,   128u,  128u, 128u, 128u, true,  0u},
		{"t3p5_k48_r80",      FitqKind::Packed,    FitqCode::T3p5, 48u,   80u,   16u,  16u, false, 8u},
		{"t4_r512_r32",       FitqKind::Packed,    FitqCode::T4,   512u,  96u,  512u,  32u, true,  0u},
		{"t5_r1_r64",         FitqKind::Packed,    FitqCode::T5,   128u,  128u,   1u,  64u, true,  0u},
		{"t6_r4096_r16",      FitqKind::Packed,    FitqCode::T6,   4096u, 32u, 4096u,  16u, false, 0u},
		{"plain8_r128_r32",   FitqKind::Plain8,    FitqCode::None, 128u,  96u,  128u,  32u, true,  32u},
		{"int8row_k100_r40",  FitqKind::Int8Row,   FitqCode::None, 100u,  40u,    1u,   1u, true,  0u},
		{"packedrow_t4_k288", FitqKind::PackedRow, FitqCode::T4,   288u,  48u,    1u,   1u, false, 0u},
	};

	std::mt19937 rng(3003u);
	std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
	id<MTLBuffer> dummy = new_buf(dev, nullptr, 64u);
	double worst_scalar = 0.0, worst_mc = 0.0;

	for (const Case &c : cases) {
		HostFitqMatrix hm = make_host_matrix(c.kind, c.code, c.K, c.R, c.rot_in, c.rot_out, rng,
						     (c.K >= 512u) ? 0.008f : 0.02f);
		MetalWeight mw = upload_metal_weight(dev, hm.tv);
		CHECK(reg.supports_weight(mw), c.label);

		std::vector<float> bias_vec;
		id<MTLBuffer> bias_buf = nil;
		if (c.with_bias) {
			bias_vec.resize(c.R);
			for (float &v : bias_vec)
				v = xdist(rng) * 0.25f;
			bias_buf = new_buf(dev, bias_vec.data(), bias_vec.size() * sizeof(float));
		}

		struct RunSpec {
			uint32_t   n;
			MatmulPath path;
			bool       mc;
		};
		std::vector<RunSpec> runs = {
			{1u,  MatmulPath::Scalar, false},
			{5u,  MatmulPath::Scalar, false},
			{8u,  MatmulPath::Wmma,   true},
			{33u, MatmulPath::Wmma,   true},
			{16u, MatmulPath::Auto,   false},
		};
		if (have_mpp) {
			runs.push_back({8u,  MatmulPath::Mpp, true});
			if (c.K <= 512u)
				runs.push_back({65u, MatmulPath::Mpp, true});
		}

		for (const RunSpec &rs : runs) {
			std::vector<float> x_raw(c.x_off_elems + static_cast<size_t>(rs.n) * c.K);
			for (float &v : x_raw)
				v = xdist(rng);
			std::vector<float> x_sub(x_raw.begin() + static_cast<ptrdiff_t>(c.x_off_elems),
						 x_raw.end());
			const std::vector<float> ref =
				cpu_matmul_ref(hm.tv, x_sub, rs.n, c.with_bias ? &bias_vec : nullptr);

			id<MTLBuffer> x_buf = new_buf(dev, x_raw.data(), x_raw.size() * sizeof(float));
			id<MTLBuffer> y_buf = new_buf(dev, nullptr,
						      (static_cast<size_t>(rs.n) * c.R + kSentinelTail) * sizeof(float));
			fill_sentinel(y_buf);
			CHECK(gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
				return reg.encode_matmul(enc, x_buf, c.x_off_elems * sizeof(float),
							 rs.n, mw, bias_buf, dummy, y_buf, rs.path);
			}), c.label);
			CHECK(written_exactly(y_buf, static_cast<size_t>(rs.n) * c.R),
			      "dense matmul sentinel tail intact");

			const Err e = compare(static_cast<const float *>([y_buf contents]),
					      ref.data(), static_cast<size_t>(rs.n) * c.R);
			const bool is_mc = rs.mc || (rs.path == MatmulPath::Auto && rs.n >= 16u &&
						     ((c.R + METAL_MATMUL_BN - 1u) / METAL_MATMUL_BN) >= 128u);
			if (is_mc)
				worst_mc = std::max(worst_mc, e.rel_l2);
			else
				worst_scalar = std::max(worst_scalar, e.max_abs);
			if (!within(e, is_mc)) {
				std::fprintf(stderr,
					     "  %s n=%u path=%d: max_abs=%.3e rel_l2=%.3e mc_ok=%d\n",
					     c.label, rs.n, static_cast<int>(rs.path),
					     e.max_abs, e.rel_l2, e.mc_elem_ok ? 1 : 0);
			}
			CHECK(within(e, is_mc), c.label);
			[y_buf release];
			[x_buf release];
		}

		if (bias_buf != nil)
			[bias_buf release];
		mw.release();
	}

	/* Regression: positive-mean rot_in=1 precision (catches acc_q - centre * acc_x cancellation) */
	{
		struct PosMeanCase {
			const char *label;
			FitqKind    kind;
			FitqCode    code;
		};
		const PosMeanCase pm_cases[] = {
			{"pos_mean_plain8",    FitqKind::Plain8,    FitqCode::None},
			{"pos_mean_packed_t4", FitqKind::Packed,    FitqCode::T4},
			{"pos_mean_packedrow", FitqKind::PackedRow, FitqCode::T3p5},
		};
		const uint32_t K = 2048u, R = 32u;
		std::vector<float> x_pos(K);
		for (uint32_t c = 0u; c < K; c++)
			x_pos[c] = 10.0f + 0.01f * xdist(rng);
		id<MTLBuffer> x_buf = new_buf(dev, x_pos.data(), x_pos.size() * sizeof(float));
		for (const PosMeanCase &pm : pm_cases) {
			HostFitqMatrix hm = make_host_matrix(pm.kind, pm.code, K, R, 1u, 1u, rng);
			MetalWeight mw = upload_metal_weight(dev, hm.tv);
			CHECK(reg.supports_weight(mw), pm.label);
			std::vector<float> ref = cpu_matmul_ref(hm.tv, x_pos, 1u, nullptr);
			id<MTLBuffer> y_buf = new_buf(dev, nullptr, (R + kSentinelTail) * sizeof(float));
			fill_sentinel(y_buf);
			CHECK(gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
				return reg.encode_matmul(enc, x_buf, 0u, 1u, mw, nil, dummy, y_buf, MatmulPath::Scalar);
			}), pm.label);
			CHECK(written_exactly(y_buf, R), pm.label);
			const Err e = compare(static_cast<const float *>([y_buf contents]), ref.data(), R);
			CHECK(e.finite && e.max_abs < 1e-3f && e.rel_l2 < 1e-4f, pm.label);
			[y_buf release];
			mw.release();
		}
		[x_buf release];
	}

	/* Regression: 16-row GEMV adaptive 1-wave (K<=512, tgs_x>=256) + odd n_ktiles (K=80 -> 5 tiles) */
	{
		const FitqCode odd_codes[] = {
			FitqCode::T2, FitqCode::T3p5, FitqCode::T4, FitqCode::T5, FitqCode::T6,
		};
		const uint32_t K = 80u, R_1w = 4096u, R_4w = 48u;
		std::vector<float> x(K);
		for (float &v : x)
			v = xdist(rng);
		id<MTLBuffer> x_buf = new_buf(dev, x.data(), x.size() * sizeof(float));
		for (FitqCode code : odd_codes) {
			for (uint32_t R : {R_4w, R_1w}) {
				HostFitqMatrix hm = make_host_matrix(FitqKind::Packed, code, K, R, 1u, 1u, rng);
				MetalWeight mw = upload_metal_weight(dev, hm.tv);
				std::vector<float> ref = cpu_matmul_ref(hm.tv, x, 1u, nullptr);
				id<MTLBuffer> y_buf = new_buf(dev, nullptr, (R + kSentinelTail) * sizeof(float));
				fill_sentinel(y_buf);
				CHECK(gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
					return reg.encode_matmul(enc, x_buf, 0u, 1u, mw, nil, dummy, y_buf, MatmulPath::Scalar);
				}), "16-row odd n_ktiles GEMV");
				CHECK(written_exactly(y_buf, R), "16-row odd n_ktiles sentinel");
				const Err e = compare(static_cast<const float *>([y_buf contents]), ref.data(), R);
				CHECK(e.finite && e.max_abs < 1e-4f, "16-row odd n_ktiles parity");
				[y_buf release];
				mw.release();
			}
		}
		[x_buf release];
	}

	/* Regression: 16-row split with rot_out=16 (tile_row_phase == 16) across Scalar/Wmma/Mpp */
	{
		const uint32_t K = 64u, R_full = 48u, R_slice = 16u;
		HostFitqMatrix hm = make_host_matrix(FitqKind::Packed, FitqCode::T4, K, R_full, 64u, 16u, rng);
		TensorView sliced{};
		CHECK(slice_weight_rows(hm.tv, 16u, R_slice, sliced) == 0, "slice_weight_rows phase-16 failed");
		const uint32_t so_idx = fitq_out_signs_plane(sliced.bundle.format_flags);
		CHECK(sliced.bundle.planes[so_idx].tile_row_phase == 16u, "expected tile_row_phase == 16");
		MetalWeight mw = upload_metal_weight(dev, sliced);
		CHECK(reg.supports_weight(mw), "FITQ Metal must support phase-16 split out_signs");

		std::vector<float> bias(R_slice);
		for (float &v : bias) v = xdist(rng) * 0.25f;
		id<MTLBuffer> bias_buf = new_buf(dev, bias.data(), bias.size() * sizeof(float));

		struct PhaseRun { uint32_t n; MatmulPath path; bool mc; };
		std::vector<PhaseRun> pruns = {
			{1u,  MatmulPath::Scalar, false},
			{16u, MatmulPath::Wmma,   true},
		};
		if (have_mpp)
			pruns.push_back({16u, MatmulPath::Mpp, true});

		for (const PhaseRun &pr : pruns) {
			std::vector<float> x(static_cast<size_t>(pr.n) * K);
			for (float &v : x) v = xdist(rng);
			std::vector<float> ref = cpu_matmul_ref(sliced, x, pr.n, &bias);
			id<MTLBuffer> x_buf = new_buf(dev, x.data(), x.size() * sizeof(float));
			id<MTLBuffer> y_buf = new_buf(dev, nullptr,
						      (static_cast<size_t>(pr.n) * R_slice + kSentinelTail) * sizeof(float));
			fill_sentinel(y_buf);
			CHECK(gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
				return reg.encode_matmul(enc, x_buf, 0u, pr.n, mw, bias_buf, dummy, y_buf, pr.path);
			}), "phase-16 split matmul encode");
			CHECK(written_exactly(y_buf, static_cast<size_t>(pr.n) * R_slice),
			      "phase-16 split sentinel tail intact");
			const Err e = compare(static_cast<const float *>([y_buf contents]),
					      ref.data(), static_cast<size_t>(pr.n) * R_slice);
			CHECK(within(e, pr.mc), "phase-16 split matmul parity failed");
			[y_buf release];
			[x_buf release];
		}
		[bias_buf release];
		mw.release();
	}

	/* Regression: unrotated FitqKind::Packed with 4-byte-aligned (non-16-byte-aligned) x_byte_offset */
	{
		const uint32_t K = 64u, R = 32u;
		HostFitqMatrix hm = make_host_matrix(FitqKind::Packed, FitqCode::T4, K, R, 1u, 1u, rng);
		MetalWeight mw = upload_metal_weight(dev, hm.tv);
		CHECK(reg.supports_weight(mw), "unrotated Packed T4 must be supported");
		std::vector<float> x_padded(1u + K, 0.0f);
		x_padded[0] = 999.0f;
		for (uint32_t c = 0u; c < K; c++)
			x_padded[1u + c] = xdist(rng);
		std::vector<float> x_slice(x_padded.begin() + 1, x_padded.end());
		std::vector<float> ref = cpu_matmul_ref(hm.tv, x_slice, 1u, nullptr);

		id<MTLBuffer> x_buf = new_buf(dev, x_padded.data(), x_padded.size() * sizeof(float));
		id<MTLBuffer> y_buf = new_buf(dev, nullptr, (R + kSentinelTail) * sizeof(float));
		fill_sentinel(y_buf);
		CHECK(gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
			return reg.encode_matmul(enc, x_buf, sizeof(float), 1u, mw, nil, dummy, y_buf, MatmulPath::Scalar);
		}), "misaligned x_byte_offset Packed Scalar encode");
		CHECK(written_exactly(y_buf, R), "misaligned x_byte_offset sentinel tail intact");
		const Err e = compare(static_cast<const float *>([y_buf contents]), ref.data(), R);
		CHECK(e.finite && e.max_abs < 1e-4f, "misaligned x_byte_offset Packed Scalar parity");
		[y_buf release];
		[x_buf release];
		mw.release();
	}

	[dummy release];
	std::printf("[PASS] fitq_metal_dense_matmul_parity (all 7 codes + plain8/int8row/packedrow, "
		    "rot_in<=4096, rot_out<=128, pos-mean + phase-16 split, worst scalar=%.3e, worst mc_rel_l2=%.3e)\n",
		    worst_scalar, worst_mc);
}

/* -------------------------------------------------------------------------- */
/* Test 4: MoE parity (uniform fused/separate + mixed-code heterogeneous)     */
/* -------------------------------------------------------------------------- */

struct HostFitqExpertStack {
	std::vector<uint8_t> p0;
	std::vector<uint8_t> p1;
	std::vector<uint8_t> si;
	std::vector<uint8_t> so;
	TensorView           tv{};
};

struct ExpertSpec {
	FitqKind kind;
	FitqCode code;
	uint32_t rot_in;
	uint32_t rot_out;
};

HostFitqExpertStack make_host_expert_stack(uint32_t K,
					   uint32_t R,
					   const std::vector<ExpertSpec> &specs,
					   bool shared_sign_in,
					   std::mt19937 &rng)
{
	HostFitqExpertStack s;
	const uint32_t E = static_cast<uint32_t>(specs.size());
	bool mixed = false;
	for (uint32_t e = 1u; e < E; e++) {
		if (specs[e].kind != specs[0].kind || specs[e].code != specs[0].code ||
		    specs[e].rot_in != specs[0].rot_in || specs[e].rot_out != specs[0].rot_out)
			mixed = true;
	}

	bool any_si = false, any_so = false;
	for (const auto &es : specs) {
		if (es.rot_in > 1u) any_si = true;
		if (es.rot_out > 1u) any_so = true;
	}

	std::vector<HostFitqMatrix> mats;
	mats.reserve(E);
	for (uint32_t e = 0u; e < E; e++)
		mats.push_back(make_host_matrix(specs[e].kind, specs[e].code, K, R,
						specs[e].rot_in, specs[e].rot_out, rng, 0.02f));

	const uint64_t si_per = ((static_cast<uint64_t>(K) + 31u) / 32u) * 4u;
	const uint64_t so_per = ((static_cast<uint64_t>(R) + 31u) / 32u) * 4u;
	const uint64_t p1_per = static_cast<uint64_t>(R) * 2u;

	s.p1.resize(E * p1_per);
	for (uint32_t e = 0u; e < E; e++)
		std::memcpy(s.p1.data() + e * p1_per, mats[e].p1.data(), p1_per);

	if (any_si) {
		if (shared_sign_in) {
			fill_random_signs(s.si, K, rng);
			for (uint32_t e = 0u; e < E; e++) {
				if (specs[e].rot_in > 1u)
					mats[e].si = s.si;
			}
		} else {
			s.si.assign(E * si_per, 0u);
			for (uint32_t e = 0u; e < E; e++) {
				if (specs[e].rot_in > 1u)
					std::memcpy(s.si.data() + e * si_per, mats[e].si.data(), si_per);
			}
		}
	}
	if (any_so) {
		s.so.assign(E * so_per, 0u);
		for (uint32_t e = 0u; e < E; e++) {
			if (specs[e].rot_out > 1u)
				std::memcpy(s.so.data() + e * so_per, mats[e].so.data(), so_per);
		}
	}

	WeightBundle &wb = s.tv.bundle;
	wb.format       = WeightFormat::Fitq;
	wb.ggml_type    = GgmlType::Unknown;
	wb.materialized = true;

	uint32_t flags = 0u;
	if (!mixed) {
		flags = mats[0].tv.bundle.format_flags;
		const uint64_t p0_per = mats[0].p0.size();
		s.p0.resize(E * p0_per);
		for (uint32_t e = 0u; e < E; e++)
			std::memcpy(s.p0.data() + e * p0_per, mats[e].p0.data(), p0_per);
		wb.bits                    = mats[0].tv.bundle.bits;
		wb.format_flags            = flags;
		wb.format_meta[0]          = mats[0].tv.bundle.format_meta[0];
		wb.n_planes                = fitq_expected_n_planes(flags);
		wb.planes[0]               = mats[0].tv.bundle.planes[0];
		wb.planes[0].data          = s.p0.data();
		wb.planes[0].nbytes        = s.p0.size();
		wb.planes[0].expert_stride = p0_per;
	} else {
		flags = fitq_pack_flags(FitqKind::Packed, FitqCode::None, 0u, 0u, any_si, any_so, true);
		size_t max_pay = 0u;
		for (uint32_t e = 0u; e < E; e++)
			max_pay = std::max(max_pay, mats[e].p0.size());
		const size_t stride0 = sizeof(FitqExpertMeta) + ((max_pay + 15u) & ~size_t(15u));
		s.p0.assign(E * stride0, 0u);
		for (uint32_t e = 0u; e < E; e++) {
			FitqExpertMeta em{};
			em.flags         = mats[e].tv.bundle.format_flags;
			em.unit_f32_bits = fitq_meta0_unit_bits(mats[e].tv.bundle.format_meta[0]);
			em.payload_bytes = static_cast<uint32_t>(mats[e].p0.size());
			em.w_words       = fitq_meta0_words(mats[e].tv.bundle.format_meta[0]);
			std::memcpy(s.p0.data() + e * stride0, &em, sizeof(em));
			std::memcpy(s.p0.data() + e * stride0 + sizeof(em), mats[e].p0.data(), mats[e].p0.size());
		}
		wb.bits                    = 0u;
		wb.format_flags            = flags;
		wb.format_meta[0]          = 0u;
		wb.n_planes                = fitq_expected_n_planes(flags);
		wb.planes[0].dtype         = PlaneDtype::U8;
		wb.planes[0].layout        = PlaneLayout::OpaqueBlob;
		wb.planes[0].data          = s.p0.data();
		wb.planes[0].nbytes        = s.p0.size();
		wb.planes[0].expert_stride = stride0;
	}

	wb.planes[1].dtype         = PlaneDtype::F16;
	wb.planes[1].layout        = PlaneLayout::OutputVec;
	wb.planes[1].row_bytes     = 2u;
	wb.planes[1].data          = s.p1.data();
	wb.planes[1].nbytes        = s.p1.size();
	wb.planes[1].expert_stride = p1_per;

	if (any_si) {
		const uint32_t idx = fitq_sign_in_plane(flags);
		wb.planes[idx].dtype         = PlaneDtype::U32;
		wb.planes[idx].layout        = PlaneLayout::InputVec;
		wb.planes[idx].row_bytes     = 0u;
		wb.planes[idx].data          = s.si.data();
		wb.planes[idx].nbytes        = s.si.size();
		wb.planes[idx].expert_stride = shared_sign_in ? 0u : si_per;
	}
	if (any_so) {
		const uint32_t idx = fitq_out_signs_plane(flags);
		wb.planes[idx].dtype         = PlaneDtype::U32;
		wb.planes[idx].layout        = PlaneLayout::Tiled2D;
		wb.planes[idx].tile_r        = 32u;
		wb.planes[idx].tile_k        = 1u;
		wb.planes[idx].row_bytes     = 4u;
		wb.planes[idx].data          = s.so.data();
		wb.planes[idx].nbytes        = s.so.size();
		wb.planes[idx].expert_stride = so_per;
	}

	s.tv.format  = WeightFormat::Fitq;
	s.tv.type    = GgmlType::Unknown;
	s.tv.ndims   = 3u;
	s.tv.dims[0] = K;
	s.tv.dims[1] = R;
	s.tv.dims[2] = E;
	s.tv.dims[3] = 1u;
	s.tv.data    = s.p0.data();
	s.tv.nbytes  = s.p0.size();
	return s;
}

MetalExpertWeight upload_metal_expert(id<MTLDevice> dev,
				      const TensorView &tv,
				      uint32_t exp_start,
				      uint32_t n_local)
{
	MetalExpertWeight mw{};
	const WeightBundle &wb = tv.bundle;
	mw.format         = wb.format;
	mw.type           = GgmlType::Unknown;
	mw.n_planes       = wb.n_planes;
	mw.bits           = wb.bits;
	mw.group_size     = wb.group_size;
	mw.format_flags   = wb.format_flags;
	mw.format_meta[0] = wb.format_meta[0];
	mw.format_meta[1] = wb.format_meta[1];
	mw.K              = static_cast<uint32_t>(tv.dims[0]);
	mw.R              = static_cast<uint32_t>(tv.dims[1]);
	mw.n_experts      = n_local;
	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		uint64_t stride = 0u;
		size_t byte_off = 0u, slice_bytes = 0u;
		(void)weight_plane_expert_slice_span(wb.planes[p], tv.dims[1], exp_start, n_local,
						     stride, byte_off, slice_bytes);
		mw.plane_dtypes[p]  = wb.planes[p].dtype;
		mw.plane_layouts[p] = wb.planes[p].layout;
		mw.row_bytes[p]     = wb.planes[p].row_bytes;
		mw.plane_bytes[p]   = slice_bytes;
		mw.tile_r[p]        = wb.planes[p].tile_r;
		mw.tile_k[p]        = wb.planes[p].tile_k;
		mw.expert_stride[p] = stride;
		mw.bufs[p]          = new_buf(dev, wb.planes[p].data + byte_off, slice_bytes);
	}
	return mw;
}

void test_moe_parity(id<MTLDevice> dev,
		     id<MTLCommandQueue> queue,
		     const MetalQuantRegistry &reg)
{
	std::mt19937 rng(4004u);
	std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
	double worst = 0.0;

	struct MoeScenario {
		const char             *label;
		bool                    fused;
		bool                    shared_si;
		uint32_t                K;
		uint32_t                R_ff;
		uint32_t                n_tokens;
		uint32_t                top_k;
		uint32_t                exp_start;
		uint32_t                exp_end;
		std::vector<ExpertSpec> gate_specs;
		std::vector<ExpertSpec> up_specs;
		std::vector<ExpertSpec> down_specs;
	};

	const MoeScenario scenarios[] = {
		{
			"uniform_fused_shared_si", true, true, 64u, 80u, 6u, 2u, 0u, 4u,
			std::vector<ExpertSpec>(4u, {FitqKind::Packed, FitqCode::T4, 64u, 16u}),
			{},
			std::vector<ExpertSpec>(4u, {FitqKind::Packed, FitqCode::T3, 16u, 32u}),
		},
		{
			"uniform_separate_distinct_rot", false, false, 64u, 64u, 5u, 2u, 0u, 4u,
			std::vector<ExpertSpec>(4u, {FitqKind::Packed, FitqCode::T3p5, 32u, 16u}),
			std::vector<ExpertSpec>(4u, {FitqKind::Plain8, FitqCode::None, 16u, 32u}),
			std::vector<ExpertSpec>(4u, {FitqKind::Packed, FitqCode::T5, 64u, 1u}),
		},
		{
			"mixed_heterogeneous_partial_shard", true, true, 64u, 80u, 7u, 2u, 1u, 4u,
			{
				{FitqKind::Packed, FitqCode::T2p5, 16u, 16u},
				{FitqKind::Packed, FitqCode::T3p5,  2u, 16u}, /* local expert 0 (global 1): exercises rot_in=2 grid-stride */
				{FitqKind::Packed, FitqCode::T4,   64u,  1u},
				{FitqKind::Plain8, FitqCode::None,  1u, 16u},
			},
			{},
			{
				{FitqKind::Packed, FitqCode::T2,   16u, 32u},
				{FitqKind::Packed, FitqCode::T3,    1u, 16u},
				{FitqKind::Plain8, FitqCode::None, 16u,  1u},
				{FitqKind::Packed, FitqCode::T6,   16u, 64u},
			},
		},
		{
			"fused_rot_out_seam_crossing", true, true, 64u, 48u, 4u, 2u, 0u, 2u,
			{
				{FitqKind::Packed, FitqCode::T4,   64u, 32u},
				{FitqKind::Plain8, FitqCode::None, 16u, 32u},
			},
			{},
			{
				{FitqKind::Packed, FitqCode::T3,   16u, 32u},
				{FitqKind::Plain8, FitqCode::None, 16u, 16u},
			},
		},
	};

	for (const MoeScenario &sc : scenarios) {
		const uint32_t E = static_cast<uint32_t>(sc.gate_specs.size());
		const uint32_t n_local = sc.exp_end - sc.exp_start;
		HostFitqExpertStack g_stack = make_host_expert_stack(
			sc.K, sc.fused ? (2u * sc.R_ff) : sc.R_ff, sc.gate_specs, sc.shared_si, rng);
		HostFitqExpertStack u_stack;
		if (!sc.fused)
			u_stack = make_host_expert_stack(sc.K, sc.R_ff, sc.up_specs, false, rng);
		HostFitqExpertStack d_stack = make_host_expert_stack(
			sc.R_ff, sc.K, sc.down_specs, false, rng);

		MetalExpertWeight g_mw = upload_metal_expert(dev, g_stack.tv, sc.exp_start, n_local);
		MetalExpertWeight u_mw = sc.fused ? MetalExpertWeight{}
						  : upload_metal_expert(dev, u_stack.tv, sc.exp_start, n_local);
		MetalExpertWeight d_mw = upload_metal_expert(dev, d_stack.tv, sc.exp_start, n_local);
		CHECK(reg.supports_expert_weight(g_mw), sc.label);
		if (!sc.fused)
			CHECK(reg.supports_expert_weight(u_mw), sc.label);
		CHECK(reg.supports_expert_weight(d_mw), sc.label);

		std::vector<float> x(static_cast<size_t>(sc.n_tokens) * sc.K);
		for (float &v : x) v = xdist(rng);

		std::vector<int32_t> eids(static_cast<size_t>(sc.n_tokens) * sc.top_k);
		std::vector<float> ews(static_cast<size_t>(sc.n_tokens) * sc.top_k);
		for (uint32_t t = 0u; t < sc.n_tokens; t++) {
			for (uint32_t s = 0u; s < sc.top_k; s++) {
				/* Force last token remote-only when exp_start > 0 */
				int32_t eid = (sc.exp_start > 0u && t + 1u == sc.n_tokens)
						      ? 0
						      : static_cast<int32_t>((t + s) % E);
				eids[t * sc.top_k + s] = eid;
				ews[t * sc.top_k + s]  = 0.35f + 0.3f * static_cast<float>(s);
			}
		}

		/* CPU reference */
		std::vector<float> act_ref(static_cast<size_t>(sc.n_tokens) * sc.top_k * sc.R_ff, 0.0f);
		std::vector<float> out_ref(static_cast<size_t>(sc.n_tokens) * sc.K, 0.0f);
		for (uint32_t t = 0u; t < sc.n_tokens; t++) {
			const float *xt = x.data() + static_cast<size_t>(t) * sc.K;
			for (uint32_t s = 0u; s < sc.top_k; s++) {
				const int32_t eid = eids[t * sc.top_k + s];
				if (eid < static_cast<int32_t>(sc.exp_start) ||
				    eid >= static_cast<int32_t>(sc.exp_end))
					continue;
				TensorView g2d{}, u2d{}, d2d{};
				CHECK(slice_weight_expert_2d(g_stack.tv, static_cast<uint32_t>(eid), 0u, 0u, g2d) == 0,
				      "slice gate expert");
				if (!sc.fused)
					CHECK(slice_weight_expert_2d(u_stack.tv, static_cast<uint32_t>(eid), 0u, 0u, u2d) == 0,
					      "slice up expert");
				CHECK(slice_weight_expert_2d(d_stack.tv, static_cast<uint32_t>(eid), 0u, 0u, d2d) == 0,
				      "slice down expert");

				float *at = act_ref.data() + (static_cast<size_t>(t) * sc.top_k + s) * sc.R_ff;
				std::vector<float> row_k(sc.K);
				for (uint32_t r = 0u; r < sc.R_ff; r++) {
					dequant_weight_row(g2d.bundle, r, sc.K, row_k.data());
					double gv = 0.0;
					for (uint32_t k = 0u; k < sc.K; k++)
						gv += static_cast<double>(xt[k]) * row_k[k];

					if (sc.fused)
						dequant_weight_row(g2d.bundle, sc.R_ff + r, sc.K, row_k.data());
					else
						dequant_weight_row(u2d.bundle, r, sc.K, row_k.data());
					double uv = 0.0;
					for (uint32_t k = 0u; k < sc.K; k++)
						uv += static_cast<double>(xt[k]) * row_k[k];
					at[r] = silu_ref(static_cast<float>(gv)) * static_cast<float>(uv);
				}

				std::vector<float> row_ff(sc.R_ff);
				const float w = ews[t * sc.top_k + s];
				for (uint32_t r = 0u; r < sc.K; r++) {
					dequant_weight_row(d2d.bundle, r, sc.R_ff, row_ff.data());
					double dv = 0.0;
					for (uint32_t k = 0u; k < sc.R_ff; k++)
						dv += static_cast<double>(at[k]) * row_ff[k];
					out_ref[static_cast<size_t>(t) * sc.K + r] += w * static_cast<float>(dv);
				}
			}
		}

		id<MTLBuffer> x_buf   = new_buf(dev, x.data(), x.size() * sizeof(float));
		id<MTLBuffer> eid_buf = new_buf(dev, eids.data(), eids.size() * sizeof(int32_t));
		id<MTLBuffer> ew_buf  = new_buf(dev, ews.data(), ews.size() * sizeof(float));
		id<MTLBuffer> act_buf = new_buf(dev, nullptr, (act_ref.size() + kSentinelTail) * sizeof(float));
		id<MTLBuffer> out_buf = new_buf(dev, nullptr, (out_ref.size() + kSentinelTail) * sizeof(float));
		fill_sentinel(act_buf);
		fill_sentinel(out_buf);

		CHECK(gpu_run(queue, [&](id<MTLComputeCommandEncoder> enc) {
			int rc = reg.encode_moe_gate_up(enc, x_buf, g_mw, sc.fused ? g_mw : u_mw,
							sc.fused, eid_buf, act_buf,
							sc.n_tokens, sc.top_k, sc.K, sc.R_ff,
							sc.exp_start, sc.exp_end);
			if (rc != 0)
				return rc;
			return reg.encode_moe_down(enc, act_buf, d_mw, eid_buf, ew_buf, out_buf,
						   sc.n_tokens, sc.top_k, sc.R_ff, sc.K,
						   sc.exp_start, sc.exp_end);
		}), sc.label);

		CHECK(written_exactly(out_buf, out_ref.size()), "MoE down sentinel tail intact");
		const Err e = compare(static_cast<const float *>([out_buf contents]),
				      out_ref.data(), out_ref.size());
		worst = std::max(worst, e.max_abs);
		if (!within(e, /*matrix_core=*/false)) {
			std::fprintf(stderr, "  MoE %s: max_abs=%.3e rel_l2=%.3e\n",
				     sc.label, e.max_abs, e.rel_l2);
		}
		CHECK(within(e, /*matrix_core=*/false), sc.label);

		/* Verify remote-only token is exactly 0.0f */
		if (sc.exp_start > 0u) {
			const float *got = static_cast<const float *>([out_buf contents]);
			const size_t base = static_cast<size_t>(sc.n_tokens - 1u) * sc.K;
			for (uint32_t k = 0u; k < sc.K; k++)
				CHECK(got[base + k] == 0.0f, "remote-only token outputs exact 0.0f");
		}

		[out_buf release];
		[act_buf release];
		[ew_buf release];
		[eid_buf release];
		[x_buf release];
		g_mw.release();
		u_mw.release();
		d_mw.release();
	}

	std::printf("[PASS] fitq_metal_moe_parity (uniform fused/separate + mixed heterogeneous + "
		    "partial shard, worst max_abs=%.3e)\n", worst);
}

/* -------------------------------------------------------------------------- */
/* Test 5: End-to-end MetalBackend vs CpuRefBackend on synthetic .fitq files  */
/* -------------------------------------------------------------------------- */

struct TempDir {
	fs::path path;
	explicit TempDir(const char *tag)
	{
		path = fs::temp_directory_path() /
		       ("cinder_fitq_metal_" + std::string(tag) + "_" + std::to_string(getpid()));
		std::error_code ec;
		fs::remove_all(path, ec);
		fs::create_directories(path, ec);
	}
	~TempDir()
	{
		std::error_code ec;
		fs::remove_all(path, ec);
	}
};

std::string sha256_hex(const uint8_t *data, size_t len)
{
	uint8_t digest[CC_SHA256_DIGEST_LENGTH];
	CC_SHA256_CTX ctx;
	CC_SHA256_Init(&ctx);
	size_t off = 0u;
	while (off < len) {
		const CC_LONG chunk = static_cast<CC_LONG>(std::min<size_t>(len - off, 0x40000000u));
		CC_SHA256_Update(&ctx, data + off, chunk);
		off += chunk;
	}
	CC_SHA256_Final(digest, &ctx);
	static const char kHex[] = "0123456789abcdef";
	std::string out(64u, '0');
	for (size_t i = 0u; i < 32u; i++) {
		out[2u * i]     = kHex[digest[i] >> 4];
		out[2u * i + 1] = kHex[digest[i] & 0xFu];
	}
	return out;
}

void write_bytes(const fs::path &p, const std::vector<uint8_t> &b)
{
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(reinterpret_cast<const char *>(b.data()), static_cast<std::streamsize>(b.size()));
}

void write_text(const fs::path &p, const std::string &s)
{
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void json_append_escaped(std::string &out, const std::string &s)
{
	out.push_back('"');
	for (unsigned char c : s) {
		if (c == '"')       out += "\\\"";
		else if (c == '\\') out += "\\\\";
		else if (c == '\n') out += "\\n";
		else if (c == '\r') out += "\\r";
		else if (c == '\t') out += "\\t";
		else if (c < 0x20u) {
			char buf[8];
			std::snprintf(buf, sizeof(buf), "\\u%04x", c);
			out += buf;
		} else {
			out.push_back(static_cast<char>(c));
		}
	}
	out.push_back('"');
}

struct FitqRecSpec {
	std::string                        kind;
	std::string                        role;
	std::vector<uint64_t>              shape;
	std::map<std::string, JsonValue>   extra;
	std::map<std::string, std::vector<uint8_t>> parts;
};

struct FitqBuilder {
	std::map<std::string, FitqRecSpec> records;
	std::string layers_pfx  = "model.layers.";
	std::string experts_pfx = "mlp.experts";
	std::string embed_name  = "model.embed_tokens.weight";
	std::string head_name   = "lm_head.weight";
	std::map<std::string, std::string> sidecar_files;

	static std::string canonical_json(const JsonValue &v)
	{
		switch (v.type()) {
		case JsonValue::Type::Null: return "null";
		case JsonValue::Type::Bool: return v.as_bool() ? "true" : "false";
		case JsonValue::Type::Int:  return std::to_string(v.as_int());
		case JsonValue::Type::Number: {
			char buf[64];
			std::snprintf(buf, sizeof(buf), "%.17g", v.as_double());
			std::string s(buf);
			if (s.find('.') == std::string::npos && s.find('e') == std::string::npos &&
			    s.find('E') == std::string::npos)
				s += ".0";
			return s;
		}
		case JsonValue::Type::String: {
			std::string s;
			json_append_escaped(s, v.as_string());
			return s;
		}
		case JsonValue::Type::Array: {
			std::string s = "[";
			for (size_t i = 0u; i < v.as_array().size(); i++) {
				if (i > 0u) s.push_back(',');
				s += canonical_json(v.as_array()[i]);
			}
			s.push_back(']');
			return s;
		}
		case JsonValue::Type::Object: {
			std::string s = "{";
			bool first = true;
			for (const auto &kv : v.as_object()) {
				if (!first) s.push_back(',');
				first = false;
				json_append_escaped(s, kv.first);
				s.push_back(':');
				s += canonical_json(kv.second);
			}
			s.push_back('}');
			return s;
		}
		}
		return "null";
	}

	void add_signs(const std::string &name, uint32_t n, uint32_t block, std::mt19937 &rng)
	{
		std::vector<uint8_t> bits;
		fill_random_signs(bits, n, rng);
		FitqRecSpec r{};
		r.kind           = "signs";
		r.role           = "signs";
		r.shape          = {n};
		r.parts["bits"]  = std::move(bits);
		r.extra["n"]     = JsonValue(static_cast<int64_t>(n));
		r.extra["block"] = JsonValue(static_cast<int64_t>(block));
		records[name]    = std::move(r);
	}

	void add_exact_f32(const std::string &name, const std::string &role,
			   const std::vector<uint64_t> &shape, const std::vector<float> &vals)
	{
		std::vector<uint8_t> bytes(vals.size() * 4u);
		std::memcpy(bytes.data(), vals.data(), bytes.size());
		FitqRecSpec r{};
		r.kind           = "exact";
		r.role           = role;
		r.shape          = shape;
		r.parts["data"]  = std::move(bytes);
		r.extra["dtype"] = JsonValue("F32");
		records[name]    = std::move(r);
	}

	void add_exact_i64(const std::string &name, const std::string &role,
			   const std::vector<uint64_t> &shape, const std::vector<int64_t> &vals)
	{
		std::vector<uint8_t> bytes(vals.size() * 8u);
		std::memcpy(bytes.data(), vals.data(), bytes.size());
		FitqRecSpec r{};
		r.kind           = "exact";
		r.role           = role;
		r.shape          = shape;
		r.parts["data"]  = std::move(bytes);
		r.extra["dtype"] = JsonValue("I64");
		records[name]    = std::move(r);
	}

	void add_int8row(const std::string &name, const std::string &role,
			 uint32_t R, uint32_t d, std::mt19937 &rng, float scale_base = 0.01f)
	{
		HostFitqMatrix hm = make_host_matrix(FitqKind::Int8Row, FitqCode::None, d, R, 1u, 1u, rng, scale_base);
		FitqRecSpec r{};
		r.kind           = "int8row";
		r.role           = role;
		r.shape          = {R, d};
		r.parts["scale"] = std::move(hm.p1);
		r.parts["u8"]    = std::move(hm.p0);
		records[name]    = std::move(r);
	}

	void add_packedrow(const std::string &name, const std::string &role,
			   const char *code_name, uint32_t R, uint32_t d,
			   std::mt19937 &rng, float scale_base = 0.02f)
	{
		const FitqCodeSpec *sp = fitq_code_spec_by_name(code_name);
		HostFitqMatrix hm = make_host_matrix(FitqKind::PackedRow, sp->code, d, R, 1u, 1u, rng, scale_base);
		FitqRecSpec r{};
		r.kind             = "packedrow";
		r.role             = role;
		r.shape            = {R, d};
		r.parts["scale"]   = std::move(hm.p1);
		r.parts["streams"] = std::move(hm.p0);
		r.extra["code"]    = JsonValue(code_name);
		r.extra["effort"]  = JsonValue("1x");
		r.extra["unit"]    = JsonValue(0.0625);
		r.extra["centre"]  = JsonValue(static_cast<double>(sp->centre256) / 256.0);
		r.extra["L"]       = JsonValue(static_cast<int64_t>(sp->L));
		r.extra["kS"]      = JsonValue(static_cast<int64_t>(sp->kS));
		r.extra["V"]       = JsonValue(static_cast<int64_t>(4));
		records[name]      = std::move(r);
	}

	void add_plain8(const std::string &name, const std::string &role,
			uint32_t N, uint32_t K, uint32_t rot_in, uint32_t rot_out,
			const std::string &si_name, std::mt19937 &rng, float scale_base = 0.005f)
	{
		HostFitqMatrix hm = make_host_matrix(FitqKind::Plain8, FitqCode::None, K, N, rot_in, rot_out, rng, scale_base);
		FitqRecSpec r{};
		r.kind           = "plain8";
		r.role           = role;
		r.shape          = {N, K};
		r.parts["s_row"] = std::move(hm.p1);
		r.parts["u8"]    = std::move(hm.p0);
		if (rot_out > 1u)
			r.parts["out_signs"] = std::move(hm.so);
		r.extra["rot_in"]  = JsonValue(static_cast<int64_t>(rot_in));
		r.extra["rot_out"] = JsonValue(static_cast<int64_t>(rot_out));
		r.extra["sign_in"] = (rot_in > 1u) ? JsonValue(si_name) : JsonValue(nullptr);
		records[name]      = std::move(r);
	}

	void add_packed(const std::string &name, const std::string &role,
			const char *code_name, uint32_t N, uint32_t K,
			uint32_t rot_in, uint32_t rot_out,
			const std::string &si_name, std::mt19937 &rng, float scale_base = 0.02f)
	{
		const FitqCodeSpec *sp = fitq_code_spec_by_name(code_name);
		HostFitqMatrix hm = make_host_matrix(FitqKind::Packed, sp->code, K, N, rot_in, rot_out, rng, scale_base);
		FitqRecSpec r{};
		r.kind             = "packed";
		r.role             = role;
		r.shape            = {N, K};
		r.parts["s_row"]   = std::move(hm.p1);
		r.parts["streams"] = std::move(hm.p0);
		if (rot_out > 1u)
			r.parts["out_signs"] = std::move(hm.so);
		r.extra["code"]    = JsonValue(code_name);
		r.extra["effort"]  = JsonValue("1x");
		r.extra["unit"]    = JsonValue(0.0625);
		r.extra["centre"]  = JsonValue(static_cast<double>(sp->centre256) / 256.0);
		r.extra["L"]       = JsonValue(static_cast<int64_t>(sp->L));
		r.extra["kS"]      = JsonValue(static_cast<int64_t>(sp->kS));
		r.extra["V"]       = JsonValue(static_cast<int64_t>(4));
		r.extra["rot_in"]  = JsonValue(static_cast<int64_t>(rot_in));
		r.extra["rot_out"] = JsonValue(static_cast<int64_t>(rot_out));
		r.extra["sign_in"] = (rot_in > 1u) ? JsonValue(si_name) : JsonValue(nullptr);
		records[name]      = std::move(r);
	}

	std::vector<uint8_t> build_bytes(const fs::path &dir) const
	{
		std::vector<uint8_t> payload;
		JsonValue tensors = JsonValue::make_object();
		JsonValue tsha    = JsonValue::make_object();

		for (const auto &rkv : records) {
			const FitqRecSpec &rec = rkv.second;
			JsonValue rj = JsonValue::make_object();
			rj["kind"] = JsonValue(rec.kind);
			rj["role"] = JsonValue(rec.role);
			JsonValue sh = JsonValue::make_array();
			for (uint64_t d : rec.shape)
				sh.push_back(JsonValue(static_cast<int64_t>(d)));
			rj["shape"] = std::move(sh);
			for (const auto &ek : rec.extra)
				rj[ek.first] = ek.second;

			JsonValue pj = JsonValue::make_object();
			std::vector<uint8_t> concat;
			for (const auto &pkv : rec.parts) {
				if (!payload.empty()) {
					const size_t aligned = (payload.size() + 63u) & ~size_t{63u};
					payload.resize(aligned, 0u);
				}
				const uint64_t off = payload.size();
				const uint64_t len = pkv.second.size();
				payload.insert(payload.end(), pkv.second.begin(), pkv.second.end());
				concat.insert(concat.end(), pkv.second.begin(), pkv.second.end());
				JsonValue range = JsonValue::make_array();
				range.push_back(JsonValue(static_cast<int64_t>(off)));
				range.push_back(JsonValue(static_cast<int64_t>(len)));
				pj[pkv.first] = std::move(range);
			}
			rj["parts"]        = std::move(pj);
			tensors[rkv.first] = std::move(rj);
			tsha[rkv.first]    = JsonValue(sha256_hex(concat.data(), concat.size()));
		}

		JsonValue names = JsonValue::make_object();
		names["embedding"] = JsonValue(embed_name);
		names["experts"]   = JsonValue(experts_pfx);
		names["head"]      = JsonValue(head_name);
		names["layers"]    = JsonValue(layers_pfx);

		JsonValue sf = JsonValue::make_object();
		for (const auto &kv : sidecar_files) {
			write_text(dir / kv.first, kv.second);
			JsonValue e = JsonValue::make_object();
			e["bytes"]  = JsonValue(static_cast<int64_t>(kv.second.size()));
			e["sha256"] = JsonValue(sha256_hex(
				reinterpret_cast<const uint8_t *>(kv.second.data()), kv.second.size()));
			sf[kv.first] = std::move(e);
		}

		JsonValue meta = JsonValue::make_object();
		meta["names"]         = std::move(names);
		meta["partial"]       = JsonValue(nullptr);
		meta["snapshot"]      = JsonValue("1.0");
		meta["source_files"]  = std::move(sf);
		meta["tensor_sha256"] = tsha;

		const std::string T = canonical_json(tsha);
		const std::string R = canonical_json(tensors);
		const std::string w_in = "{\"tensor_sha256\":" + T + ",\"tensors\":" + R + "}";
		meta["weights_sha256"] = JsonValue(sha256_hex(
			reinterpret_cast<const uint8_t *>(w_in.data()), w_in.size()));
		meta["signature"] = JsonValue(std::string(64u, '0'));

		JsonValue root = JsonValue::make_object();
		root["format"]  = JsonValue("FITQ");
		root["meta"]    = std::move(meta);
		root["tensors"] = std::move(tensors);
		root["version"] = JsonValue(static_cast<int64_t>(1));

		std::string hdr = canonical_json(root);
		const std::string needle = "\"signature\":\"";
		const size_t pos = hdr.find(needle);
		if (pos != std::string::npos) {
			std::string masked = hdr;
			masked.replace(pos + needle.size(), 64u, 64u, '0');
			const std::string sig = sha256_hex(
				reinterpret_cast<const uint8_t *>(masked.data()), masked.size());
			hdr.replace(pos + needle.size(), 64u, sig);
		}
		const size_t total_hdr = ((16u + hdr.size() + 63u) & ~size_t{63u}) - 16u;
		hdr.append(total_hdr - hdr.size(), ' ');

		std::vector<uint8_t> file;
		file.reserve(16u + hdr.size() + payload.size());
		file.insert(file.end(), {'F', 'I', 'T', 'Q'});
		const uint32_t ver = 1u;
		const uint64_t H   = hdr.size();
		file.insert(file.end(), reinterpret_cast<const uint8_t *>(&ver),
			    reinterpret_cast<const uint8_t *>(&ver) + 4u);
		file.insert(file.end(), reinterpret_cast<const uint8_t *>(&H),
			    reinterpret_cast<const uint8_t *>(&H) + 8u);
		file.insert(file.end(), hdr.begin(), hdr.end());
		file.insert(file.end(), payload.begin(), payload.end());
		return file;
	}
};

struct E2eResult {
	std::vector<float> prefill;
	std::vector<float> decode;
};

bool run_backend(ComputeBackend &be,
		 const ModelStore &store,
		 const ModelConfig &cfg,
		 uint32_t n_layers,
		 uint32_t vocab,
		 const std::vector<int32_t> &prefill,
		 int32_t dec_tok,
		 E2eResult &out)
{
	out.prefill.assign(vocab, 0.0f);
	out.decode.assign(vocab, 0.0f);
	const uint32_t n = static_cast<uint32_t>(prefill.size());
	return be.load_model(store, cfg, 0u, n_layers, true, true) == 0 &&
	       be.alloc_state(64u) == 0 &&
	       be.embed_tokens(prefill.data(), n) == 0 &&
	       be.run_layer_range(0u, n_layers, 0u, n) == 0 &&
	       be.final_norm_and_lm_head(n, true, out.prefill.data()) == 0 &&
	       be.embed_tokens(&dec_tok, 1u) == 0 &&
	       be.run_layer_range(0u, n_layers, n, 1u) == 0 &&
	       be.final_norm_and_lm_head(1u, true, out.decode.data()) == 0;
}

uint32_t argmax_f32(const std::vector<float> &v)
{
	uint32_t best = 0u;
	for (uint32_t i = 1u; i < v.size(); i++) {
		if (v[i] > v[best])
			best = i;
	}
	return best;
}

float top2_margin(const std::vector<float> &v)
{
	if (v.size() < 2u)
		return 0.0f;
	float a = -1e30f, b = -1e30f;
	for (float x : v) {
		if (x > a) { b = a; a = x; }
		else if (x > b) { b = x; }
	}
	return a - b;
}

void run_e2e_paths(const char *label,
		   const ModelStore &store,
		   const ModelConfig &cfg,
		   uint32_t n_layers,
		   uint32_t vocab,
		   const std::vector<int32_t> &prefill,
		   int32_t dec_tok,
		   bool have_mpp)
{
	auto cpu_be = create_cpu_backend();
	E2eResult cpu;
	CHECK(run_backend(*cpu_be, store, cfg, n_layers, vocab, prefill, dec_tok, cpu),
	      "CPU FITQ forward pass");

	const MatmulPath paths[] = {MatmulPath::Scalar, MatmulPath::Wmma, MatmulPath::Mpp, MatmulPath::Auto};
	double worst = 0.0;
	for (MatmulPath path : paths) {
		auto mtl = create_metal_backend(nullptr);
		CHECK(mtl != nullptr, "create_metal_backend");
		const int src = mtl->set_matmul_path(path);
		if (path == MatmulPath::Mpp && !have_mpp) {
			CHECK(src == -ENOTSUP, "set_matmul_path(Mpp) must return -ENOTSUP without Metal 4");
			continue;
		}
		CHECK(src == 0, "set_matmul_path");
		E2eResult gpu;
		CHECK(run_backend(*mtl, store, cfg, n_layers, vocab, prefill, dec_tok, gpu),
		      "Metal FITQ forward pass");

		for (int phase = 0; phase < 2; phase++) {
			const std::vector<float> &c = (phase == 0) ? cpu.prefill : cpu.decode;
			const std::vector<float> &g = (phase == 0) ? gpu.prefill : gpu.decode;
			float max_diff = 0.0f;
			for (uint32_t i = 0u; i < vocab; i++) {
				CHECK(std::isfinite(c[i]) && std::isfinite(g[i]),
				      "FITQ logits must be finite");
				max_diff = std::max(max_diff, std::fabs(c[i] - g[i]));
			}
			worst = std::max(worst, static_cast<double>(max_diff));
			const float limit = (path == MatmulPath::Scalar) ? 2e-3f : 5e-2f;
			if (max_diff >= limit) {
				std::fprintf(stderr, "  %s path=%s %s: max_abs=%.3e (limit=%.3e)\n",
					     label, matmul_path_name(path),
					     phase == 0 ? "prefill" : "decode", max_diff, limit);
			}
			CHECK(max_diff < limit, "Metal FITQ logits match CPU oracle");
			if (top2_margin(c) > 2.0f * max_diff + 1e-6f)
				CHECK(argmax_f32(c) == argmax_f32(g), "Metal FITQ argmax matches CPU oracle");
		}
	}
	std::printf("[PASS] fitq_metal_e2e_%s (Scalar/Wmma/%sAuto, worst max_abs=%.3e)\n",
		    label, have_mpp ? "Mpp/" : "", worst);
}

void test_e2e_dense_qwen3(bool have_mpp)
{
	const uint32_t V = 64u, D = 64u, FF = 96u, NH = 4u, NKV = 2u, HD = 16u, L = 1u;
	TempDir td("e2e_dense");
	std::mt19937 rng(5001u);

	const std::string cfg_str = R"({
		"model_type": "qwen3",
		"vocab_size": 64,
		"num_hidden_layers": 1,
		"hidden_size": 64,
		"intermediate_size": 96,
		"num_attention_heads": 4,
		"num_key_value_heads": 2,
		"head_dim": 16,
		"rms_norm_eps": 1e-6,
		"rope_theta": 10000.0,
		"tie_word_embeddings": false
	})";

	FitqBuilder b;
	b.sidecar_files["config.json"] = cfg_str;
	b.add_packedrow("model.embed_tokens.weight", "embedding", "t4", V, D, rng, 0.02f);
	b.add_exact_f32("model.norm.weight", "norm", {D}, std::vector<float>(D, 1.0f));
	b.add_signs("s_head", D, 64u, rng);
	b.add_plain8("lm_head.weight", "head", V, D, 64u, 1u, "s_head", rng, 0.005f);

	b.add_exact_f32("model.layers.0.input_layernorm.weight", "norm", {D}, std::vector<float>(D, 1.0f));
	b.add_exact_f32("model.layers.0.post_attention_layernorm.weight", "norm", {D}, std::vector<float>(D, 1.0f));
	b.add_exact_f32("model.layers.0.self_attn.q_norm.weight", "norm", {HD}, std::vector<float>(HD, 1.0f));
	b.add_exact_f32("model.layers.0.self_attn.k_norm.weight", "norm", {HD}, std::vector<float>(HD, 1.0f));
	b.add_signs("s_attn_in", D, 64u, rng);
	b.add_signs("s_o_in", NH * HD, 64u, rng);
	b.add_signs("s_mlp_in", D, 64u, rng);
	b.add_signs("s_down_in", FF, 32u, rng);

	b.add_packed("model.layers.0.self_attn.q_proj.weight", "linear", "t2",   NH * HD, D,  64u, 16u, "s_attn_in", rng);
	b.add_packed("model.layers.0.self_attn.k_proj.weight", "linear", "t2p5", NKV * HD, D, 64u, 16u, "s_attn_in", rng);
	b.add_packed("model.layers.0.self_attn.v_proj.weight", "linear", "t3",   NKV * HD, D, 64u,  1u, "s_attn_in", rng);
	b.add_packed("model.layers.0.self_attn.o_proj.weight", "linear", "t3p5", D, NH * HD,  64u, 32u, "s_o_in",    rng);
	b.add_packed("model.layers.0.mlp.gate_proj.weight",    "linear", "t4",   FF, D,       64u, 32u, "s_mlp_in",  rng);
	b.add_packed("model.layers.0.mlp.up_proj.weight",      "linear", "t5",   FF, D,       64u,  1u, "s_mlp_in",  rng);
	b.add_packed("model.layers.0.mlp.down_proj.weight",    "linear", "t6",   D, FF,       32u, 64u, "s_down_in", rng);

	write_bytes(td.path / "model.fitq", b.build_bytes(td.path));

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
	ModelConfig mcfg{};
	CHECK(store->parse_model_config(mcfg, &err) == 0, err.c_str());

	const std::vector<int32_t> prefill = {1, 5, 9, 13, 17, 21, 25, 29, 33, 37};
	run_e2e_paths("dense_qwen3", *store, mcfg, L, V, prefill, 11, have_mpp);
}

void test_e2e_qwen35_moe_mixed(bool have_mpp)
{
	const uint32_t V = 64u, D = 64u, NH = 4u, NKV = 2u, HD = 16u;
	const uint32_t NE = 4u, DFF_E = 64u, DFF_S = 64u, L = 1u;
	TempDir td("e2e_moe");
	std::mt19937 rng(5002u);

	const std::string cfg_str = R"({
		"model_type": "qwen3_5_moe",
		"text_config": {
			"model_type": "qwen3_5_moe_text",
			"vocab_size": 64,
			"num_hidden_layers": 1,
			"hidden_size": 64,
			"num_attention_heads": 4,
			"num_key_value_heads": 2,
			"head_dim": 16,
			"num_experts": 4,
			"num_experts_per_tok": 2,
			"moe_intermediate_size": 64,
			"shared_expert_intermediate_size": 64,
			"full_attention_interval": 1,
			"layer_types": ["full_attention"],
			"rms_norm_eps": 1e-6,
			"rope_theta": 10000.0,
			"tie_word_embeddings": false
		}
	})";

	FitqBuilder b;
	b.sidecar_files["config.json"] = cfg_str;
	b.add_int8row("model.embed_tokens.weight", "embedding", V, D, rng, 0.01f);
	b.add_exact_f32("model.norm.weight", "norm", {D}, std::vector<float>(D, 0.0f));
	b.add_signs("s_head", D, 64u, rng);
	b.add_plain8("lm_head.weight", "head", V, D, 64u, 1u, "s_head", rng, 0.005f);

	const std::string lp = "model.layers.0.";
	b.add_exact_f32(lp + "input_layernorm.weight", "norm", {D}, std::vector<float>(D, 0.0f));
	b.add_exact_f32(lp + "post_attention_layernorm.weight", "norm", {D}, std::vector<float>(D, 0.0f));
	b.add_exact_f32(lp + "self_attn.q_norm.weight", "norm", {HD}, std::vector<float>(HD, 0.0f));
	b.add_exact_f32(lp + "self_attn.k_norm.weight", "norm", {HD}, std::vector<float>(HD, 0.0f));
	b.add_signs("s_attn", D, 64u, rng);
	b.add_signs("s_o", NH * HD, 64u, rng);
	b.add_packed(lp + "self_attn.q_proj.weight", "linear", "t4", 2u * NH * HD, D, 64u, 16u, "s_attn", rng);
	b.add_packed(lp + "self_attn.k_proj.weight", "linear", "t4", NKV * HD, D,     64u, 16u, "s_attn", rng);
	b.add_packed(lp + "self_attn.v_proj.weight", "linear", "t4", NKV * HD, D,     64u, 16u, "s_attn", rng);
	b.add_packed(lp + "self_attn.o_proj.weight", "linear", "t4", D, NH * HD,      64u, 16u, "s_o",    rng);

	std::uniform_real_distribution<float> gdist(-0.3f, 0.3f);
	std::vector<float> gate_w(static_cast<size_t>(NE) * D);
	for (float &v : gate_w) v = gdist(rng);
	b.add_exact_f32(lp + "mlp.gate.weight", "router", {NE, D}, gate_w);
	b.add_exact_f32(lp + "mlp.shared_expert_gate.weight", "router", {1u, D},
			std::vector<float>(D, 0.05f));

	/* Shared expert */
	b.add_signs("s_sh_in", D, 64u, rng);
	b.add_signs("s_sh_dn", DFF_S, 64u, rng);
	b.add_packed(lp + "mlp.shared_expert.gate_proj.weight", "linear", "t4", DFF_S, D, 64u, 16u, "s_sh_in", rng);
	b.add_packed(lp + "mlp.shared_expert.up_proj.weight",   "linear", "t4", DFF_S, D, 64u, 16u, "s_sh_in", rng);
	b.add_packed(lp + "mlp.shared_expert.down_proj.weight", "linear", "t4", D, DFF_S, 64u, 16u, "s_sh_dn", rng);

	/* Heterogeneous mixed-code routed experts: t2p5, t3p5, t4, plain8 */
	b.add_signs("s_exp_gu", D, 64u, rng);
	const char *gu_codes[4] = {"t2p5", "t3p5", "t4", nullptr};
	const uint32_t gu_ro[4] = {16u, 32u, 1u, 16u};
	for (uint32_t e = 0u; e < NE; e++) {
		const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
		if (gu_codes[e])
			b.add_packed(ep + "gate_up", "expert", gu_codes[e], 2u * DFF_E, D, 64u, gu_ro[e], "s_exp_gu", rng);
		else
			b.add_plain8(ep + "gate_up", "expert", 2u * DFF_E, D, 64u, gu_ro[e], "s_exp_gu", rng);

		const std::string s_dn = "s_exp_dn_" + std::to_string(e);
		const uint32_t dn_ri = (e == 2u) ? 1u : 16u;
		if (dn_ri > 1u)
			b.add_signs(s_dn, DFF_E, dn_ri, rng);
		if (e == 3u)
			b.add_plain8(ep + "down", "expert", D, DFF_E, dn_ri, 16u, s_dn, rng);
		else
			b.add_packed(ep + "down", "expert", gu_codes[e], D, DFF_E, dn_ri, (e == 1u ? 1u : 16u), s_dn, rng);
	}

	write_bytes(td.path / "model.fitq", b.build_bytes(td.path));

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
	ModelConfig mcfg{};
	CHECK(store->parse_model_config(mcfg, &err) == 0, err.c_str());
	CHECK(mcfg.arch == ArchKind::Qwen35Moe, "Qwen35Moe FITQ config parsed");

	const std::vector<int32_t> prefill = {2, 6, 10, 14, 18, 22, 26, 30, 34, 38};
	run_e2e_paths("qwen35moe_mixed", *store, mcfg, L, V, prefill, 15, have_mpp);
}

/* -------------------------------------------------------------------------- */
/* Test 6: DualGpuEngine heterogeneous Metal+CPU FITQ parity (all topologies) */
/* -------------------------------------------------------------------------- */

void test_e2e_dual_gpu_fitq(bool have_mpp)
{
	(void)have_mpp;
	const uint32_t V = 64u, D = 64u, NH = 4u, NKV = 2u, HD = 16u;
	const uint32_t NE = 4u, DFF_E = 64u, DFF_S = 64u, L = 2u;
	TempDir td("dual_gpu_fitq");
	std::mt19937 rng(7007u);

	const std::string cfg_str = R"({
		"model_type": "qwen3_5_moe",
		"text_config": {
			"model_type": "qwen3_5_moe_text",
			"vocab_size": 64,
			"hidden_size": 64,
			"num_hidden_layers": 2,
			"num_attention_heads": 4,
			"num_key_value_heads": 2,
			"head_dim": 16,
			"rms_norm_eps": 1e-6,
			"rope_theta": 10000.0,
			"tie_word_embeddings": false,
			"num_experts": 4,
			"num_experts_per_tok": 2,
			"moe_intermediate_size": 64,
			"shared_expert_intermediate_size": 64,
			"full_attention_interval": 1,
			"layer_types": ["full_attention", "full_attention"]
		}
	})";

	/* Minimal HF BPE tokenizer covering all 64 vocab IDs so DualGpuEngine::init() loads end-to-end */
	std::string vocab_json = "{";
	for (uint32_t i = 0u; i < V; i++) {
		if (i > 0u) vocab_json += ",";
		vocab_json += "\"t" + std::to_string(i) + "\":" + std::to_string(i);
	}
	vocab_json += "}";
	const std::string tok_json =
		"{\"model\":{\"type\":\"BPE\",\"vocab\":" + vocab_json + ",\"merges\":[]},\"added_tokens\":[]}";
	const std::string tok_cfg = "{\"bos_token\":\"t0\",\"eos_token\":\"t63\"}";

	FitqBuilder b;
	b.layers_pfx  = "model.language_model.layers.";
	b.experts_pfx = "mlp.experts";
	b.embed_name  = "model.language_model.embed_tokens.weight";
	b.head_name   = "lm_head.weight";
	b.sidecar_files["config.json"]           = cfg_str;
	b.sidecar_files["tokenizer.json"]        = tok_json;
	b.sidecar_files["tokenizer_config.json"] = tok_cfg;

	b.add_signs("s_head", D, 64u, rng);
	b.add_packedrow(b.embed_name, "embedding", "t3p5", V, D, rng, 0.03f);
	b.add_plain8(b.head_name, "head", V, D, 64u, 1u, "s_head", rng, 0.004f);
	b.add_exact_f32("model.language_model.norm.weight", "norm", {D}, std::vector<float>(D, 0.0f));

	const char *gu_codes[4] = {"t2p5", "t3p5", "t4", "plain8"};
	const uint32_t gu_ro[4] = {16u, 32u, 1u, 16u};
	for (uint32_t l = 0u; l < L; l++) {
		const std::string lp = b.layers_pfx + std::to_string(l) + ".";
		const std::string sp = "L" + std::to_string(l) + "_";
		b.add_signs(sp + "attn", D, 64u, rng);
		b.add_signs(sp + "o", NH * HD, 64u, rng);
		b.add_signs(sp + "exp_gu", D, 64u, rng);
		b.add_signs(sp + "sh_dn", DFF_S, 64u, rng);

		b.add_exact_f32(lp + "input_layernorm.weight", "norm", {D}, std::vector<float>(D, 0.0f));
		b.add_exact_f32(lp + "post_attention_layernorm.weight", "norm", {D}, std::vector<float>(D, 0.0f));
		b.add_exact_f32(lp + "self_attn.q_norm.weight", "norm", {HD}, std::vector<float>(HD, 0.0f));
		b.add_exact_f32(lp + "self_attn.k_norm.weight", "norm", {HD}, std::vector<float>(HD, 0.0f));

		b.add_packed(lp + "self_attn.q_proj.weight", "attn", "t4",   2u * NH * HD, D, 64u, 32u, sp + "attn", rng);
		b.add_packed(lp + "self_attn.k_proj.weight", "attn", "t3",   NKV * HD,     D, 64u, 16u, sp + "attn", rng);
		b.add_packed(lp + "self_attn.v_proj.weight", "attn", "t5",   NKV * HD,     D, 64u, 16u, sp + "attn", rng);
		b.add_packed(lp + "self_attn.o_proj.weight", "attn", "t3p5", D,      NH * HD, 64u, 32u, sp + "o", rng);

		std::vector<float> router(NE * D);
		for (float &v : router) v = (static_cast<float>(rng() & 1023u) - 512.0f) * 0.002f;
		b.add_exact_f32(lp + "mlp.gate.weight", "router", {NE, D}, router);
		std::vector<float> sg(D);
		for (float &v : sg) v = (static_cast<float>(rng() & 1023u) - 512.0f) * 0.002f;
		b.add_exact_f32(lp + "mlp.shared_expert_gate.weight", "router", {1u, D}, sg);
		b.add_packed(lp + "mlp.shared_expert.gate_proj.weight", "shared", "t4", DFF_S, D, 64u, 32u, sp + "exp_gu", rng);
		b.add_packed(lp + "mlp.shared_expert.up_proj.weight",   "shared", "t4", DFF_S, D, 64u, 32u, sp + "exp_gu", rng);
		b.add_packed(lp + "mlp.shared_expert.down_proj.weight", "shared", "t4", D, DFF_S, 64u, 32u, sp + "sh_dn", rng);

		for (uint32_t e = 0u; e < NE; e++) {
			const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
			if (e < 3u)
				b.add_packed(ep + "gate_up", "expert", gu_codes[e], 2u * DFF_E, D, 64u, gu_ro[e], sp + "exp_gu", rng);
			else
				b.add_plain8(ep + "gate_up", "expert", 2u * DFF_E, D, 64u, gu_ro[e], sp + "exp_gu", rng);
			const std::string s_dn = sp + "exp_dn_" + std::to_string(e);
			const uint32_t dn_ri = (e == 2u) ? 1u : 16u;
			if (dn_ri > 1u) b.add_signs(s_dn, DFF_E, dn_ri, rng);
			if (e == 3u)
				b.add_plain8(ep + "down", "expert", D, DFF_E, dn_ri, 16u, s_dn, rng);
			else
				b.add_packed(ep + "down", "expert", gu_codes[e], D, DFF_E, dn_ri, (e == 1u ? 1u : 16u), s_dn, rng);
		}
	}

	write_bytes(td.path / "model.fitq", b.build_bytes(td.path));

	const std::vector<int32_t> prompt = {1, 5, 9, 13, 17, 21};
	const uint32_t gen_n = 4u;

	auto run_mode = [&](ExecMode mode, GpuChoice a, GpuChoice b_gpu, uint32_t split_l,
			    RunStats &st, const char *label) -> bool {
		EngineOptions o;
		o.mode               = mode;
		o.model_path         = td.path.string();
		o.first_gpu          = a;
		o.second_gpu         = b_gpu;
		o.prefill_gpu        = a;
		o.decode_gpu         = b_gpu;
		o.split_layer        = split_l;
		o.expert_ratio       = 0.5f;
		o.context_len        = 64u;
		o.max_tokens         = gen_n;
		o.temperature        = 0.0f;
		o.dump_logits        = true;
		o.wire_f32           = true;
		o.prefix_cache_slots = 0u;
		o.matmul_path        = MatmulPath::Scalar;
		DualGpuEngine eng;
		std::string err;
		int rc = eng.init(o, &err);
		if (rc == 0)
			rc = eng.generate(prompt, gen_n, st, nullptr, &err);
		if (rc != 0) {
			std::fprintf(stderr, "[FAIL] dual_gpu_fitq %s: rc=%d (%s)\n", label, rc, err.c_str());
			g_fails++;
			return false;
		}
		return true;
	};

	RunStats ref_st{};
	CHECK(run_mode(ExecMode::SingleCpu, GpuChoice::Cpu, GpuChoice::Cpu, 0u, ref_st, "single-cpu"),
	      "dual_gpu_fitq single-cpu failed");
	CHECK(ref_st.generated_ids.size() == gen_n && ref_st.last_logits.size() == V,
	      "dual_gpu_fitq ref output shape");

	struct Topo { const char *name; ExecMode mode; GpuChoice a; GpuChoice b; uint32_t split_l; };
	const Topo topos[] = {
		{"single-metal",   ExecMode::SingleMetal,   GpuChoice::Metal, GpuChoice::Metal, 0u},
		{"layer-split",    ExecMode::LayerSplit,    GpuChoice::Metal, GpuChoice::Cpu,   1u},
		{"expert-split",   ExecMode::ExpertSplit,   GpuChoice::Metal, GpuChoice::Cpu,   0u},
		{"prefill-decode", ExecMode::PrefillDecode, GpuChoice::Metal, GpuChoice::Cpu,   0u},
	};
	double worst = 0.0;
	for (const Topo &tp : topos) {
		RunStats got{};
		CHECK(run_mode(tp.mode, tp.a, tp.b, tp.split_l, got, tp.name), tp.name);
		CHECK(got.generated_ids == ref_st.generated_ids, tp.name);
		const Err e = compare(got.last_logits.data(), ref_st.last_logits.data(), V);
		worst = std::max(worst, e.max_abs);
		CHECK(e.finite && e.max_abs < 1e-3, tp.name);
	}
	std::printf("[PASS] fitq_metal_dual_gpu_topologies (single-metal/layer-split/expert-split/prefill-decode == single-cpu, worst=%.3e)\n",
		    worst);
}

/* -------------------------------------------------------------------------- */
/* Test 7: MetalBackend vs CpuRefBackend Qwen4Exp FITQ PackedRow PLE table    */
/* -------------------------------------------------------------------------- */

void test_e2e_ple_fitq_metal()
{
	std::mt19937 rng(8008u);
	const uint32_t V = 32u, D = 32u, NH = 2u, NKV = 2u, HD = 16u;
	const uint32_t HC = 2u, HC_LR = 16u, HC_DIM = D * HC;
	const uint32_t ple_ng = 3u, ple_hpg = 2u, ple_nh = 4u, ple_hd = 32u, ple_rows = 64u;
	const uint32_t PLE_IN = ple_nh * ple_hd, PLE_CK = 4u;
	const uint32_t NE = 4u, TK = 2u, DFF_E = 32u, DFF_S = 32u;
	const float ple_scale = 1.5f;

	class MemPleFitqStore final : public ModelStore {
	public:
		ModelConfig cfg;
		bool        return_unmaterialized_ple = false;
		std::vector<std::unique_ptr<std::vector<uint8_t>>> blobs;
		std::unordered_map<std::string, TensorView> views;

		void add_f32(const std::string &name, std::vector<uint64_t> dims, std::vector<float> vals)
		{
			auto b = std::make_unique<std::vector<uint8_t>>(vals.size() * sizeof(float));
			std::memcpy(b->data(), vals.data(), b->size());
			TensorView tv{};
			tv.name = name; tv.format = WeightFormat::GgmlBlock; tv.type = GgmlType::F32;
			tv.ndims = static_cast<uint32_t>(dims.size());
			for (size_t i = 0u; i < dims.size(); i++) tv.dims[i] = dims[i];
			for (size_t i = dims.size(); i < 4u; i++) tv.dims[i] = 1u;
			tv.data = b->data(); tv.nbytes = b->size();
			blobs.push_back(std::move(b));
			views.emplace(name, std::move(tv));
		}
		void add_fitq_packedrow(const std::string &name, uint32_t K, uint32_t R, std::mt19937 &rgen)
		{
			const FitqCodeSpec *t4 = fitq_code_spec(FitqCode::T4);
			const uint32_t S = fitq_packedrow_row_words(*t4, K);
			auto b0 = std::make_unique<std::vector<uint8_t>>(static_cast<size_t>(R) * S * 4u, 0u);
			for (size_t i = 0u; i < b0->size(); i += 4u) {
				uint32_t v = rgen();
				std::memcpy(b0->data() + i, &v, 4u);
			}
			auto b1 = std::make_unique<std::vector<uint8_t>>(static_cast<size_t>(R) * 2u, 0u);
			for (uint32_t r = 0u; r < R; r++) {
				uint16_t h = f32_to_f16_bits(0.08f + 0.004f * static_cast<float>(r % 13u));
				std::memcpy(b1->data() + r * 2u, &h, 2u);
			}
			TensorView tv{};
			tv.name = name; tv.format = WeightFormat::Fitq; tv.type = GgmlType::Unknown;
			tv.ndims = 2u; tv.dims[0] = K; tv.dims[1] = R; tv.dims[2] = 1u; tv.dims[3] = 1u;
			tv.data = b0->data(); tv.nbytes = b0->size();
			WeightBundle &wb = tv.bundle;
			wb.format = WeightFormat::Fitq; wb.ggml_type = GgmlType::Unknown;
			wb.n_planes = 2u; wb.bits = t4->bits_half / 2u; wb.materialized = true;
			wb.format_flags = fitq_pack_flags(FitqKind::PackedRow, FitqCode::T4, 0u, 0u, false, false, false);
			wb.format_meta[0] = fitq_pack_meta0(0x3DF62ACFu, S);
			wb.planes[0] = {b0->data(), b0->size(), S * 4u, 0u, PlaneDtype::U32, PlaneLayout::RowMajor, 0u, 0u, 0u};
			wb.planes[1] = {b1->data(), b1->size(), 2u, 0u, PlaneDtype::F16, PlaneLayout::OutputVec, 0u, 0u, 0u};
			blobs.push_back(std::move(b0));
			blobs.push_back(std::move(b1));
			views.emplace(name, std::move(tv));
		}

		bool is_open() const override { return true; }
		size_t file_size() const override { return 0u; }
		size_t shard_count() const override { return 1u; }
		const TensorView *find_tensor(const std::string &name) const override
		{
			auto it = views.find(name);
			return it == views.end() ? nullptr : &it->second;
		}
		void for_each_tensor(const std::function<void(const std::string &, const TensorView &)> &fn) const override
		{
			for (const auto &kv : views) fn(kv.first, kv.second);
		}
		int parse_model_config(ModelConfig &out, std::string *) const override { out = cfg; return 0; }
		int load_tokenizer(Tokenizer &, std::string *) const override { return -ENOTSUP; }
		int materialize_tensor(const TensorView &tv, std::vector<uint8_t> &,
				       const uint8_t **out_ptr, size_t *out_nbytes, std::string *) const override
		{
			if (tv.format == WeightFormat::Fitq)
				return -ENOTSUP;
			*out_ptr = tv.data; *out_nbytes = tv.nbytes;
			return 0;
		}
		int materialize_bundle(const TensorView &tv,
				       std::vector<std::vector<uint8_t>> &psc,
				       WeightBundle &out,
				       std::string *err) const override
		{
			if (tv.format == WeightFormat::Fitq) {
				psc.clear();
				out = tv.bundle;
				if (return_unmaterialized_ple && tv.name == "per_layer_token_embd.weight")
					out.materialized = false;
				return 0;
			}
			return ModelStore::materialize_bundle(tv, psc, out, err);
		}
	};

	auto rand_vec = [&](size_t n, float s) {
		std::vector<float> v(n);
		for (float &x : v) x = (static_cast<float>(rng() & 1023u) - 512.0f) * s;
		return v;
	};

	MemPleFitqStore st;
	st.cfg.arch = ArchKind::Qwen4Exp;
	st.cfg.arch_name = "qwen4exp";
	st.cfg.vocab_size = V; st.cfg.n_layers = 1u; st.cfg.d_model = D;
	st.cfg.n_heads = NH; st.cfg.n_kv_heads = NKV; st.cfg.head_dim = HD;
	st.cfg.rotary_dim = HD; st.cfg.max_seq_len = 64u; st.cfg.rms_eps = 1e-6f;
	st.cfg.rope_theta = 10000.0f; st.cfg.rope_neox = true;
	st.cfg.has_qk_norm = true; st.cfg.has_attn_output_gate = true;
	st.cfg.full_attention_interval = 1u;
	st.cfg.layer_kinds = {LayerKind::FullAttention};
	st.cfg.hc_mult = HC; st.cfg.hc_low_rank = HC_LR;
	st.cfg.n_experts = NE; st.cfg.n_experts_used = TK;
	st.cfg.d_ff_expert = DFF_E; st.cfg.d_ff_shared = DFF_S;
	st.cfg.has_shared_expert = true;
	st.cfg.ple_layers = {0u};
	st.cfg.ple_ngram_size = ple_ng; st.cfg.ple_heads_per_ngram = ple_hpg;
	st.cfg.ple_n_heads = ple_nh; st.cfg.ple_head_dim = ple_hd;
	st.cfg.ple_conv_kernel = PLE_CK;
	st.cfg.ple_eos_token_id = 2; st.cfg.ple_image_token_id = 3;
	st.cfg.ple_layer_multipliers.resize(ple_nh * ple_ng);
	for (size_t i = 0u; i < st.cfg.ple_layer_multipliers.size(); i++)
		st.cfg.ple_layer_multipliers[i] = 1315423911ULL + i * 2654435761ULL;
	st.cfg.ple_head_vocab_sizes.assign(ple_nh, 16u);
	st.cfg.ple_head_offsets = {0u, 16u, 32u, 48u};

	st.add_fitq_packedrow("token_embd.weight", D, V, rng);
	st.add_f32("output.weight", {D, V}, rand_vec(D * V, 0.0004f));
	st.add_f32("output_hc_norm.weight", {HC_DIM}, std::vector<float>(HC_DIM, 1.0f));
	st.add_f32("output_hc_down.weight", {HC_DIM, HC_LR}, rand_vec(HC_DIM * HC_LR, 0.0004f));
	st.add_f32("output_hc_up.weight", {HC_LR, HC_DIM}, rand_vec(HC_LR * HC_DIM, 0.0004f));
	st.add_fitq_packedrow("per_layer_token_embd.weight", ple_hd, ple_rows, rng);
	st.add_f32("per_layer_token_embd.scale", {1u}, {ple_scale});

	const std::string p = "blk.0.";
	st.add_f32(p + "hc_attn_norm.weight", {HC_DIM}, std::vector<float>(HC_DIM, 1.0f));
	st.add_f32(p + "hc_attn_down.weight", {HC_DIM, HC_LR}, rand_vec(HC_DIM * HC_LR, 0.0004f));
	st.add_f32(p + "hc_attn_up.weight", {HC_LR, HC_DIM}, rand_vec(HC_LR * HC_DIM, 0.0004f));
	st.add_f32(p + "hc_attn_inject.weight", {HC_DIM, HC}, rand_vec(HC_DIM * HC, 0.0004f));
	st.add_f32(p + "hc_ffn_norm.weight", {HC_DIM}, std::vector<float>(HC_DIM, 1.0f));
	st.add_f32(p + "hc_ffn_down.weight", {HC_DIM, HC_LR}, rand_vec(HC_DIM * HC_LR, 0.0004f));
	st.add_f32(p + "hc_ffn_up.weight", {HC_LR, HC_DIM}, rand_vec(HC_LR * HC_DIM, 0.0004f));
	st.add_f32(p + "hc_ffn_inject.weight", {HC_DIM, HC}, rand_vec(HC_DIM * HC, 0.0004f));
	st.add_f32(p + "ple_key.weight", {PLE_IN, HC_DIM}, rand_vec(PLE_IN * HC_DIM, 0.0004f));
	st.add_f32(p + "ple_value.weight", {PLE_IN, D}, rand_vec(PLE_IN * D, 0.0004f));
	st.add_f32(p + "ple_norm_key.weight", {HC_DIM}, std::vector<float>(HC_DIM, 1.0f));
	st.add_f32(p + "ple_norm_query.weight", {HC_DIM}, std::vector<float>(HC_DIM, 1.0f));
	st.add_f32(p + "ple_norm_conv.weight", {HC_DIM}, std::vector<float>(HC_DIM, 1.0f));
	st.add_f32(p + "ple_conv1d.weight", {PLE_CK, HC_DIM}, rand_vec(PLE_CK * HC_DIM, 0.0004f));
	st.add_f32(p + "attn_q_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
	st.add_f32(p + "attn_k_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
	st.add_f32(p + "attn_q.weight", {D, 2u * NH * HD}, rand_vec(D * 2u * NH * HD, 0.0004f));
	st.add_f32(p + "attn_k.weight", {D, NKV * HD}, rand_vec(D * NKV * HD, 0.0004f));
	st.add_f32(p + "attn_v.weight", {D, NKV * HD}, rand_vec(D * NKV * HD, 0.0004f));
	st.add_f32(p + "attn_output.weight", {NH * HD, D}, rand_vec(NH * HD * D, 0.0004f));
	st.add_f32(p + "ffn_gate_inp.weight", {D, NE}, rand_vec(D * NE, 0.0004f));
	st.add_f32(p + "ffn_gate_exps.weight", {D, DFF_E, NE}, rand_vec(D * DFF_E * NE, 0.0004f));
	st.add_f32(p + "ffn_up_exps.weight", {D, DFF_E, NE}, rand_vec(D * DFF_E * NE, 0.0004f));
	st.add_f32(p + "ffn_down_exps.weight", {DFF_E, D, NE}, rand_vec(DFF_E * D * NE, 0.0004f));
	st.add_f32(p + "ffn_gate_inp_shexp.weight", {D}, rand_vec(D, 0.0004f));
	st.add_f32(p + "ffn_gate_shexp.weight", {D, DFF_S}, rand_vec(D * DFF_S, 0.0004f));
	st.add_f32(p + "ffn_up_shexp.weight", {D, DFF_S}, rand_vec(D * DFF_S, 0.0004f));
	st.add_f32(p + "ffn_down_shexp.weight", {DFF_S, D}, rand_vec(DFF_S * D, 0.0004f));

	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu != nullptr && mtl != nullptr, "PLE backends created");
	mtl->set_matmul_path(MatmulPath::Scalar);

	/* Post-materialization refusal: MetalBackend must fail load_model when materialize_bundle returns !materialized. */
	st.return_unmaterialized_ple = true;
	CHECK(mtl->load_model(st, st.cfg, 0u, 1u, true, true) == -EINVAL,
	      "MetalBackend must reject unmaterialized PLE bundle");
	st.return_unmaterialized_ple = false;

	const int32_t prefill[4] = {1, 5, 11, 17};
	const int32_t dec = 9;
	std::vector<float> ref_p(V, 0.0f), ref_d(V, 0.0f), got_p(V, 0.0f), got_d(V, 0.0f);
	CHECK(cpu->load_model(st, st.cfg, 0u, 1u, true, true) == 0 &&
	      mtl->load_model(st, st.cfg, 0u, 1u, true, true) == 0, "PLE load_model");
	CHECK(cpu->alloc_state(32u) == 0 && mtl->alloc_state(32u) == 0, "PLE alloc_state");
	CHECK(cpu->set_ple_tokens(prefill, 0u, 4u) == 0 &&
	      cpu->embed_tokens(prefill, 4u) == 0 &&
	      cpu->run_layer_range(0u, 1u, 0u, 4u) == 0 &&
	      cpu->final_norm_and_lm_head(4u, true, ref_p.data()) == 0, "PLE cpu prefill");
	CHECK(mtl->set_ple_tokens(prefill, 0u, 4u) == 0 &&
	      mtl->embed_tokens(prefill, 4u) == 0 &&
	      mtl->run_layer_range(0u, 1u, 0u, 4u) == 0 &&
	      mtl->final_norm_and_lm_head(4u, true, got_p.data()) == 0, "PLE metal prefill");
	CHECK(cpu->set_ple_tokens(&dec, 4u, 1u) == 0 &&
	      cpu->embed_tokens(&dec, 1u) == 0 &&
	      cpu->run_layer_range(0u, 1u, 4u, 1u) == 0 &&
	      cpu->final_norm_and_lm_head(1u, true, ref_d.data()) == 0, "PLE cpu decode");
	CHECK(mtl->set_ple_tokens(&dec, 4u, 1u) == 0 &&
	      mtl->embed_tokens(&dec, 1u) == 0 &&
	      mtl->run_layer_range(0u, 1u, 4u, 1u) == 0 &&
	      mtl->final_norm_and_lm_head(1u, true, got_d.data()) == 0, "PLE metal decode");

	const Err ep = compare(got_p.data(), ref_p.data(), V);
	const Err ed = compare(got_d.data(), ref_d.data(), V);
	CHECK(ep.finite && ep.max_abs < 1e-3 && argmax_f32(got_p) == argmax_f32(ref_p),
	      "PLE FITQ Metal prefill mismatch");
	CHECK(ed.finite && ed.max_abs < 1e-3 && argmax_f32(got_d) == argmax_f32(ref_d),
	      "PLE FITQ Metal decode mismatch");
	std::printf("[PASS] fitq_metal_e2e_qwen4exp_ple (FITQ PackedRow PLE table, prefill=%.3e, decode=%.3e)\n",
		    ep.max_abs, ed.max_abs);
}

void test_e2e_qwen4_hf_sharded_ple_fused_qsa_metal(bool have_mpp)
{
	const uint32_t V = 64u, D = 64u, NH = 4u, NKV = 2u, HD = 16u;
	const uint32_t HC = 2u, HC_LR = 16u, HC_DIM = D * HC;
	const uint32_t IDX_NH = 2u, IDX_HD = 32u, IDX_Q_OUT = IDX_NH * IDX_HD;
	const uint32_t PLE_NH = 4u, PLE_HD = 32u, PLE_IN = PLE_NH * PLE_HD, PLE_CK = 4u;
	const uint32_t SHARD_ROWS[4] = {17u, 15u, 19u, 13u};
	const uint32_t NE = 4u, DFF_E = 64u, DFF_S = 64u;
	TempDir td("e2e_qwen4_hf");
	std::mt19937 rng(5004u);

	const std::string cfg_str = R"({
		"model_type": "qwen4_moe",
		"image_token_id": 3,
		"text_config": {
			"model_type": "qwen4_moe_text",
			"vocab_size": 64,
			"num_hidden_layers": 1,
			"hidden_size": 64,
			"num_attention_heads": 4,
			"num_key_value_heads": 2,
			"head_dim": 16,
			"rms_norm_eps": 1e-6,
			"rope_theta": 10000.0,
			"tie_word_embeddings": false,
			"hc_count": 2,
			"hc_lowrank": 16,
			"num_experts": 4,
			"num_experts_per_tok": 2,
			"moe_intermediate_size": 64,
			"shared_expert_intermediate_size": 64,
			"layer_types": ["full_attention"],
			"indexer_n_heads": 2,
			"indexer_head_dim": 32,
			"indexer_budget": 16,
			"indexer_compress_ratio": 2,
			"ple_layer_ids": [1],
			"ngram_size": 3,
			"heads_per_ngram": 2,
			"ple_embed_dim": 128,
			"ple_conv_kernel_size": 4,
			"eos_token_id": 2
		}
	})";

	auto rand_vec = [&](size_t n, float s) {
		std::vector<float> v(n);
		for (float &x : v) x = (static_cast<float>(rng() & 1023u) - 512.0f) * s;
		return v;
	};

	FitqBuilder b;
	b.sidecar_files["config.json"] = cfg_str;
	b.add_packedrow("model.embed_tokens.weight", "embedding", "t4", V, D, rng, 0.02f);
	b.add_signs("s_head", D, 64u, rng);
	b.add_plain8("lm_head.weight", "head", V, D, 64u, 1u, "s_head", rng, 0.005f);

	b.add_exact_f32("model.hyper_connection_mixer.hc_norm.weight", "norm", {HC_DIM}, std::vector<float>(HC_DIM, 0.0f));
	b.add_exact_f32("model.hyper_connection_mixer.input_mix_weight_down.weight", "mhc", {HC_LR, HC_DIM}, rand_vec(HC_LR * HC_DIM, 0.0005f));
	b.add_exact_f32("model.hyper_connection_mixer.input_mix_weight_up.weight", "mhc", {HC_DIM, HC_LR}, rand_vec(HC_DIM * HC_LR, 0.0005f));

	const std::string lp = "model.layers.0.";
	b.add_exact_f32(lp + "attn_hyper_connection.hc_norm.weight", "norm", {HC_DIM}, std::vector<float>(HC_DIM, 0.0f));
	b.add_exact_f32(lp + "attn_hyper_connection.input_mix_weight_down.weight", "mhc", {HC_LR, HC_DIM}, rand_vec(HC_LR * HC_DIM, 0.0005f));
	b.add_exact_f32(lp + "attn_hyper_connection.input_mix_weight_up.weight", "mhc", {HC_DIM, HC_LR}, rand_vec(HC_DIM * HC_LR, 0.0005f));
	b.add_exact_f32(lp + "attn_hyper_connection.block_inject_weight.weight", "mhc", {HC, HC_DIM}, rand_vec(HC * HC_DIM, 0.0005f));
	b.add_exact_f32(lp + "mlp_hyper_connection.hc_norm.weight", "norm", {HC_DIM}, std::vector<float>(HC_DIM, 0.0f));
	b.add_exact_f32(lp + "mlp_hyper_connection.input_mix_weight_down.weight", "mhc", {HC_LR, HC_DIM}, rand_vec(HC_LR * HC_DIM, 0.0005f));
	b.add_exact_f32(lp + "mlp_hyper_connection.input_mix_weight_up.weight", "mhc", {HC_DIM, HC_LR}, rand_vec(HC_DIM * HC_LR, 0.0005f));
	b.add_exact_f32(lp + "mlp_hyper_connection.block_inject_weight.weight", "mhc", {HC, HC_DIM}, rand_vec(HC * HC_DIM, 0.0005f));

	b.add_exact_i64(lp + "ple.ple_embedding.layer_multipliers", "table_const", {3u},
			{1315423911LL, 2654435761LL, 975312468LL});
	b.add_exact_i64(lp + "ple.ple_embedding.ngram_heads_offsets", "table_const", {4u}, {0LL, 16LL, 32LL, 48LL});
	b.add_exact_i64(lp + "ple.ple_embedding.ngram_heads_vocab_sizes", "table_const", {4u}, {16LL, 16LL, 16LL, 16LL});
	for (uint32_t s = 0u; s < 4u; s++) {
		b.add_packedrow(lp + "ple.ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight",
				"table", "t4", SHARD_ROWS[s], PLE_HD, rng, 0.04f);
	}
	b.add_exact_f32(lp + "ple.key_proj.weight", "linear", {HC_DIM, PLE_IN}, rand_vec(HC_DIM * PLE_IN, 0.0005f));
	b.add_exact_f32(lp + "ple.value_proj.weight", "linear", {D, PLE_IN}, rand_vec(D * PLE_IN, 0.0005f));
	b.add_exact_f32(lp + "ple.norm_key.weight", "norm", {HC_DIM}, std::vector<float>(HC_DIM, 0.0f));
	b.add_exact_f32(lp + "ple.norm_query.weight", "norm", {HC_DIM}, std::vector<float>(HC_DIM, 0.0f));
	b.add_exact_f32(lp + "ple.norm_conv.weight", "norm", {HC_DIM}, std::vector<float>(HC_DIM, 0.0f));
	b.add_exact_f32(lp + "ple.conv1d.weight", "conv", {HC_DIM, 1u, PLE_CK}, rand_vec(HC_DIM * PLE_CK, 0.0005f));

	b.add_exact_f32(lp + "self_attn.q_norm.weight", "norm", {HD}, std::vector<float>(HD, 0.0f));
	b.add_exact_f32(lp + "self_attn.k_norm.weight", "norm", {HD}, std::vector<float>(HD, 0.0f));
	b.add_exact_f32(lp + "self_attn.indexer.q_layernorm.weight", "norm", {IDX_HD}, std::vector<float>(IDX_HD, 0.0f));
	b.add_exact_f32(lp + "self_attn.indexer.k_layernorm.weight", "norm", {IDX_HD}, std::vector<float>(IDX_HD, 0.0f));
	b.add_signs("s_attn", D, 64u, rng);
	b.add_signs("s_o", NH * HD, 64u, rng);
	b.add_packed(lp + "self_attn.q_proj.weight", "linear", "t4", 2u * NH * HD, D, 64u, 16u, "s_attn", rng);
	b.add_packed(lp + "self_attn.k_proj.weight", "linear", "t4", NKV * HD, D, 64u, 16u, "s_attn", rng);
	b.add_packed(lp + "self_attn.v_proj.weight", "linear", "t4", NKV * HD, D, 64u, 16u, "s_attn", rng);
	b.add_packed(lp + "self_attn.o_proj.weight", "linear", "t4", D, NH * HD, 64u, 16u, "s_o", rng);
	b.add_packed(lp + "self_attn.indexer.index_qk_proj.weight", "linear", "t4",
		     IDX_Q_OUT + IDX_HD, D, 64u, 32u, "s_attn", rng);

	b.add_exact_f32(lp + "mlp.gate.weight", "router", {NE, D}, rand_vec(NE * D, 0.002f));
	b.add_exact_f32(lp + "mlp.shared_expert_gate.weight", "router", {1u, D}, std::vector<float>(D, 0.05f));
	b.add_signs("s_moe", D, 64u, rng);
	b.add_signs("s_sh_dn", DFF_S, 64u, rng);
	b.add_packed(lp + "mlp.shared_expert.gate_proj.weight", "shared", "t4", DFF_S, D, 64u, 16u, "s_moe", rng);
	b.add_packed(lp + "mlp.shared_expert.up_proj.weight",   "shared", "t4", DFF_S, D, 64u, 16u, "s_moe", rng);
	b.add_packed(lp + "mlp.shared_expert.down_proj.weight", "shared", "t4", D, DFF_S, 64u, 16u, "s_sh_dn", rng);
	for (uint32_t e = 0u; e < NE; e++) {
		const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
		const std::string ds = "s_dn_" + std::to_string(e);
		b.add_signs(ds, DFF_E, 64u, rng);
		b.add_packed(ep + "gate_up", "expert", (e == 0u ? "t3" : "t4"), 2u * DFF_E, D, 64u, 32u, "s_moe", rng);
		b.add_packed(ep + "down",    "expert", "t4", D, DFF_E, 64u, 16u, ds, rng);
	}

	write_bytes(td.path / "model.fitq", b.build_bytes(td.path));

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
	ModelConfig cfg{};
	CHECK(store->parse_model_config(cfg, &err) == 0, err.c_str());

	const std::vector<int32_t> prefill = {1, 5, 9, 13, 17, 21, 25, 29};
	const int32_t dec_tok = 11;

	auto cpu = create_cpu_backend();
	std::vector<float> ref_p(V, 0.0f), ref_d(V, 0.0f);
	CHECK(cpu->load_model(*store, cfg, 0u, 1u, true, true) == 0 &&
	      cpu->alloc_state(32u) == 0 &&
	      cpu->set_ple_tokens(prefill.data(), 0u, static_cast<uint32_t>(prefill.size())) == 0 &&
	      cpu->embed_tokens(prefill.data(), static_cast<uint32_t>(prefill.size())) == 0 &&
	      cpu->run_layer_range(0u, 1u, 0u, static_cast<uint32_t>(prefill.size())) == 0 &&
	      cpu->final_norm_and_lm_head(static_cast<uint32_t>(prefill.size()), true, ref_p.data()) == 0 &&
	      cpu->set_ple_tokens(&dec_tok, static_cast<uint32_t>(prefill.size()), 1u) == 0 &&
	      cpu->embed_tokens(&dec_tok, 1u) == 0 &&
	      cpu->run_layer_range(0u, 1u, static_cast<uint32_t>(prefill.size()), 1u) == 0 &&
	      cpu->final_norm_and_lm_head(1u, true, ref_d.data()) == 0,
	      "Qwen4Exp HF FITQ CPU oracle forward pass");

	const MatmulPath paths[] = {MatmulPath::Scalar, MatmulPath::Wmma, MatmulPath::Mpp, MatmulPath::Auto};
	double worst = 0.0;
	for (MatmulPath path : paths) {
		auto mtl = create_metal_backend(nullptr);
		CHECK(mtl != nullptr, "create_metal_backend");
		const int src = mtl->set_matmul_path(path);
		if (path == MatmulPath::Mpp && !have_mpp) {
			CHECK(src == -ENOTSUP, "set_matmul_path(Mpp) must return -ENOTSUP without Metal 4");
			continue;
		}
		CHECK(src == 0, "set_matmul_path");
		std::vector<float> got_p(V, 0.0f), got_d(V, 0.0f);
		CHECK(mtl->load_model(*store, cfg, 0u, 1u, true, true) == 0 &&
		      mtl->alloc_state(32u) == 0 &&
		      mtl->set_ple_tokens(prefill.data(), 0u, static_cast<uint32_t>(prefill.size())) == 0 &&
		      mtl->embed_tokens(prefill.data(), static_cast<uint32_t>(prefill.size())) == 0 &&
		      mtl->run_layer_range(0u, 1u, 0u, static_cast<uint32_t>(prefill.size())) == 0 &&
		      mtl->final_norm_and_lm_head(static_cast<uint32_t>(prefill.size()), true, got_p.data()) == 0 &&
		      mtl->set_ple_tokens(&dec_tok, static_cast<uint32_t>(prefill.size()), 1u) == 0 &&
		      mtl->embed_tokens(&dec_tok, 1u) == 0 &&
		      mtl->run_layer_range(0u, 1u, static_cast<uint32_t>(prefill.size()), 1u) == 0 &&
		      mtl->final_norm_and_lm_head(1u, true, got_d.data()) == 0,
		      "Qwen4Exp HF FITQ Metal forward pass");

		const Err ep = compare(got_p.data(), ref_p.data(), V);
		const Err ed = compare(got_d.data(), ref_d.data(), V);
		const double limit = (path == MatmulPath::Scalar) ? 2e-3 : 5e-2;
		worst = std::max(worst, std::max(ep.max_abs, ed.max_abs));
		CHECK(ep.finite && ep.max_abs < limit && ed.finite && ed.max_abs < limit,
		      "Qwen4Exp HF FITQ Metal logits match CPU oracle");
		if (top2_margin(ref_p) > 2.0f * static_cast<float>(ep.max_abs) + 1e-6f)
			CHECK(argmax_f32(got_p) == argmax_f32(ref_p), "Qwen4Exp HF FITQ Metal prefill argmax");
		if (top2_margin(ref_d) > 2.0f * static_cast<float>(ed.max_abs) + 1e-6f)
			CHECK(argmax_f32(got_d) == argmax_f32(ref_d), "Qwen4Exp HF FITQ Metal decode argmax");
	}
	std::printf("[PASS] fitq_metal_e2e_qwen4_hf_sharded_ple_fused_qsa (Scalar/Wmma/%sAuto, worst=%.3e)\n",
		    have_mpp ? "Mpp/" : "", worst);
}

void test_moe_grouped_parity(id<MTLDevice> dev,
			     id<MTLCommandQueue> queue,
			     const MetalQuantRegistry &reg,
			     bool have_mpp)
{
	std::mt19937 rng(4099u);
	std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
	double worst_rel = 0.0;

	struct GroupedScenario {
		const char             *label;
		bool                    fused;
		bool                    shared_si;
		uint32_t                K;
		uint32_t                R_ff;
		uint32_t                n_tokens;
		uint32_t                top_k;
		std::vector<ExpertSpec> gate_specs;
		std::vector<ExpertSpec> up_specs;
		std::vector<ExpertSpec> down_specs;
	};

	const GroupedScenario scenarios[] = {
		{
			"grouped_uniform_fused_rot128", true, true, 128u, 128u, 12u, 2u,
			std::vector<ExpertSpec>(4u, {FitqKind::Packed, FitqCode::T4, 128u, 128u}),
			{},
			std::vector<ExpertSpec>(4u, {FitqKind::Packed, FitqCode::T5, 128u, 128u}),
		},
		{
			"grouped_separate_distinct_rot", false, false, 128u, 128u, 10u, 2u,
			std::vector<ExpertSpec>(4u, {FitqKind::Packed, FitqCode::T6, 64u, 32u}),
			std::vector<ExpertSpec>(4u, {FitqKind::Plain8, FitqCode::None, 128u, 64u}),
			std::vector<ExpertSpec>(4u, {FitqKind::Packed, FitqCode::T3p5, 64u, 128u}),
		},
		{
			"grouped_separate_non128_ff", false, false, 128u, 80u, 10u, 2u,
			std::vector<ExpertSpec>(4u, {FitqKind::Packed, FitqCode::T4, 64u, 16u}),
			std::vector<ExpertSpec>(4u, {FitqKind::Packed, FitqCode::T5, 32u, 16u}),
			std::vector<ExpertSpec>(4u, {FitqKind::Packed, FitqCode::T3, 16u, 64u}),
		},
		{
			"grouped_mixed_heterogeneous", true, true, 128u, 256u, 16u, 2u,
			{
				{FitqKind::Packed, FitqCode::T2p5, 16u, 128u},
				{FitqKind::Packed, FitqCode::T4,  128u, 128u},
				{FitqKind::Packed, FitqCode::T6,  128u,  64u},
				{FitqKind::Plain8, FitqCode::None,  1u,  32u},
			},
			{},
			{
				{FitqKind::Packed, FitqCode::T3,   64u, 128u},
				{FitqKind::Plain8, FitqCode::None, 128u,  1u},
				{FitqKind::Packed, FitqCode::T5,  128u, 128u},
				{FitqKind::Packed, FitqCode::T6,  256u,  64u},
			},
		},
		{
			"grouped_uniform_fused_unrot_out", true, true, 128u, 128u, 12u, 2u,
			std::vector<ExpertSpec>(4u, {FitqKind::Packed, FitqCode::T4, 128u, 1u}),
			{},
			std::vector<ExpertSpec>(4u, {FitqKind::Packed, FitqCode::T5, 1u, 1u}),
		},
		{
			"grouped_uniform_separate_unrot", false, true, 128u, 80u, 10u, 2u,
			std::vector<ExpertSpec>(4u, {FitqKind::Packed, FitqCode::T3p5, 1u, 1u}),
			std::vector<ExpertSpec>(4u, {FitqKind::Packed, FitqCode::T5,   1u, 1u}),
			std::vector<ExpertSpec>(4u, {FitqKind::Packed, FitqCode::T4,   1u, 128u}),
		},
	};

	for (const GroupedScenario &sc : scenarios) {
		const uint32_t E      = static_cast<uint32_t>(sc.gate_specs.size());
		const uint32_t R_gate = sc.fused ? (2u * sc.R_ff) : sc.R_ff;
		HostFitqExpertStack g_stack = make_host_expert_stack(sc.K, R_gate, sc.gate_specs, sc.shared_si, rng);
		HostFitqExpertStack u_stack;
		if (!sc.fused)
			u_stack = make_host_expert_stack(sc.K, sc.R_ff, sc.up_specs, sc.shared_si, rng);
		HostFitqExpertStack d_stack = make_host_expert_stack(sc.R_ff, sc.K, sc.down_specs, false, rng);

		const uint32_t n_slots = sc.n_tokens * sc.top_k;
		std::vector<float> X(static_cast<size_t>(sc.n_tokens) * sc.K);
		for (float &v : X) v = xdist(rng);

		std::vector<int32_t> eids(n_slots);
		std::vector<float>   ewts(n_slots);
		for (uint32_t t = 0u; t < sc.n_tokens; t++) {
			for (uint32_t k = 0u; k < sc.top_k; k++) {
				eids[t * sc.top_k + k] = static_cast<int32_t>((t * 3u + k) % E);
				ewts[t * sc.top_k + k] = 0.25f + 0.5f * static_cast<float>(k);
			}
		}

		/* Group rows by local expert on host to build sorted_x, tile_map, indirect_args */
		std::vector<std::vector<uint32_t>> by_exp(E);
		for (uint32_t s = 0u; s < n_slots; s++)
			by_exp[static_cast<uint32_t>(eids[s])].push_back(s);

		std::vector<float>    sorted_x(static_cast<size_t>(n_slots) * sc.K, 0.0f);
		std::vector<uint32_t> slot_to_sorted(n_slots, 0u);
		uint32_t cursor = 0u;
		std::vector<uint32_t> exp_off(E + 1u, 0u);
		for (uint32_t e = 0u; e < E; e++) {
			exp_off[e] = cursor;
			for (uint32_t s : by_exp[e]) {
				const uint32_t tok = s / sc.top_k;
				std::memcpy(sorted_x.data() + static_cast<size_t>(cursor) * sc.K,
					    X.data() + static_cast<size_t>(tok) * sc.K,
					    sc.K * sizeof(float));
				slot_to_sorted[s] = cursor++;
			}
		}
		exp_off[E] = cursor;

		/* CPU reference on sorted rows */
		std::vector<float> ref_act(static_cast<size_t>(n_slots) * sc.R_ff, 0.0f);
		std::vector<float> ref_out(static_cast<size_t>(n_slots) * sc.K, 0.0f);
		for (uint32_t e = 0u; e < E; e++) {
			if (exp_off[e] == exp_off[e + 1u])
				continue;
			TensorView g2d{}, u2d{}, d2d{};
			if (sc.fused) {
				CHECK(slice_weight_expert_2d(g_stack.tv, e, 0u, sc.R_ff, g2d) == 0, "slice fused g");
				CHECK(slice_weight_expert_2d(g_stack.tv, e, sc.R_ff, sc.R_ff, u2d) == 0, "slice fused u");
			} else {
				CHECK(slice_weight_expert_2d(g_stack.tv, e, 0u, sc.R_ff, g2d) == 0, "slice g");
				CHECK(slice_weight_expert_2d(u_stack.tv, e, 0u, sc.R_ff, u2d) == 0, "slice u");
			}
			CHECK(slice_weight_expert_2d(d_stack.tv, e, 0u, sc.K, d2d) == 0, "slice d");
			for (uint32_t m = exp_off[e]; m < exp_off[e + 1u]; m++) {
				const float *xr = sorted_x.data() + static_cast<size_t>(m) * sc.K;
				float *ar = ref_act.data() + static_cast<size_t>(m) * sc.R_ff;
				std::vector<float> row_k(sc.K);
				for (uint32_t r = 0u; r < sc.R_ff; r++) {
					dequant_weight_row(g2d.bundle, r, sc.K, row_k.data());
					double gv = 0.0;
					for (uint32_t k = 0u; k < sc.K; k++)
						gv += static_cast<double>(xr[k]) * row_k[k];
					dequant_weight_row(u2d.bundle, r, sc.K, row_k.data());
					double uv = 0.0;
					for (uint32_t k = 0u; k < sc.K; k++)
						uv += static_cast<double>(xr[k]) * row_k[k];
					ar[r] = silu_ref(static_cast<float>(gv)) * static_cast<float>(uv);
				}
				std::vector<float> row_ff(sc.R_ff);
				float *orow = ref_out.data() + static_cast<size_t>(m) * sc.K;
				for (uint32_t r = 0u; r < sc.K; r++) {
					dequant_weight_row(d2d.bundle, r, sc.R_ff, row_ff.data());
					double dv = 0.0;
					for (uint32_t k = 0u; k < sc.R_ff; k++)
						dv += static_cast<double>(ar[k]) * row_ff[k];
					orow[r] = static_cast<float>(dv);
				}
			}
		}

		MetalExpertWeight mg = upload_metal_expert(dev, g_stack.tv, 0u, E);
		MetalExpertWeight mu = sc.fused ? MetalExpertWeight{} : upload_metal_expert(dev, u_stack.tv, 0u, E);
		MetalExpertWeight md = upload_metal_expert(dev, d_stack.tv, 0u, E);

		const MatmulPath paths[] = {MatmulPath::Wmma, MatmulPath::Mpp};
		for (MatmulPath path : paths) {
			if (path == MatmulPath::Mpp && !have_mpp)
				continue;
			const uint32_t tile_m = (path == MatmulPath::Mpp) ? METAL_MATMUL_BM_MPP : METAL_MATMUL_BM_MMA;
			std::vector<MetalMoeTileDesc> tiles;
			for (uint32_t e = 0u; e < E; e++) {
				for (uint32_t m = exp_off[e]; m < exp_off[e + 1u]; m += tile_m) {
					MetalMoeTileDesc td{};
					td.local_exp = e;
					td.m_start   = m;
					td.m_len     = std::min<uint32_t>(tile_m, exp_off[e + 1u] - m);
					tiles.push_back(td);
				}
			}
			MetalMoeIndirectArgs ind{};
			ind.gate_up[0] = (sc.R_ff + METAL_MATMUL_BN - 1u) / METAL_MATMUL_BN;
			ind.gate_up[1] = static_cast<uint32_t>(tiles.size());
			ind.gate_up[2] = 1u;
			ind.down[0]    = (sc.K + METAL_MATMUL_BN - 1u) / METAL_MATMUL_BN;
			ind.down[1]    = static_cast<uint32_t>(tiles.size());
			ind.down[2]    = 1u;

			id<MTLBuffer> bx   = new_buf(dev, sorted_x.data(), sorted_x.size() * sizeof(float));
			id<MTLBuffer> btm  = new_buf(dev, tiles.data(), tiles.size() * sizeof(MetalMoeTileDesc));
			id<MTLBuffer> bind = new_buf(dev, &ind, sizeof(ind));
			id<MTLBuffer> bact = new_buf(dev, nullptr, ref_act.size() * sizeof(float));
			id<MTLBuffer> bout = new_buf(dev, nullptr, ref_out.size() * sizeof(float));

			id<MTLCommandBuffer> cb = [queue commandBuffer];
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			CHECK(reg.encode_moe_grouped_gate_up(enc, bx, mg, sc.fused ? mg : mu, sc.fused,
							     btm, bind, bact, sc.K, sc.R_ff, path) == 0,
			      "encode_moe_grouped_gate_up failed");
			CHECK(reg.encode_moe_grouped_down(enc, bact, md, btm, bind, bout,
							  sc.R_ff, sc.K, path) == 0,
			      "encode_moe_grouped_down failed");
			[enc endEncoding];
			[cb commit];
			[cb waitUntilCompleted];

			const Err ea = compare(static_cast<const float *>([bact contents]), ref_act.data(), ref_act.size());
			const Err eo = compare(static_cast<const float *>([bout contents]), ref_out.data(), ref_out.size());
			worst_rel = std::max(worst_rel, std::max(ea.rel_l2, eo.rel_l2));
			CHECK(ea.finite && ea.rel_l2 < 5e-3 && eo.finite && eo.rel_l2 < 5e-3,
			      "FITQ grouped MoE parity mismatch");

			[bx release]; [btm release]; [bind release]; [bact release]; [bout release];
		}

		auto rel_exp = [](MetalExpertWeight &ew) {
			for (uint32_t p = 0u; p < ew.n_planes; p++)
				if (ew.bufs[p] != nil) [ew.bufs[p] release];
		};
		rel_exp(mg);
		if (!sc.fused) rel_exp(mu);
		rel_exp(md);
	}

	/* Seam-crossing fused gate_up (d_ff_exp=48 not divisible by 128) must return -ENOTSUP so caller falls back;
	 * invalid expert weights (nil buffer, bad stride, truncated buffer) must return -EINVAL;
	 * scratch-cap overflow must return -ENOTSUP. */
	{
		HostFitqExpertStack gs = make_host_expert_stack(
			64u, 96u, std::vector<ExpertSpec>(2u, {FitqKind::Packed, FitqCode::T4, 64u, 32u}), true, rng);
		HostFitqExpertStack gs128 = make_host_expert_stack(
			128u, 256u, std::vector<ExpertSpec>(2u, {FitqKind::Packed, FitqCode::T4, 64u, 32u}), true, rng);
		HostFitqExpertStack ds128 = make_host_expert_stack(
			128u, 128u, std::vector<ExpertSpec>(2u, {FitqKind::Packed, FitqCode::T4, 64u, 32u}), true, rng);
		MetalExpertWeight mg    = upload_metal_expert(dev, gs.tv, 0u, 2u);
		MetalExpertWeight mg128 = upload_metal_expert(dev, gs128.tv, 0u, 2u);
		MetalExpertWeight md128 = upload_metal_expert(dev, ds128.tv, 0u, 2u);
		id<MTLBuffer> bx    = new_buf(dev, nullptr, 4u * 128u * sizeof(float));
		id<MTLBuffer> btm   = new_buf(dev, nullptr, sizeof(MetalMoeTileDesc));
		id<MTLBuffer> bind  = new_buf(dev, nullptr, sizeof(MetalMoeIndirectArgs));
		id<MTLBuffer> bact  = new_buf(dev, nullptr, 4u * 128u * sizeof(float));
		id<MTLBuffer> tiny  = new_buf(dev, nullptr, 16u);
		id<MTLBuffer> huge  = [dev newBufferWithLength:(68u * 1024u * 1024u)
						       options:MTLResourceStorageModePrivate];
		CHECK(huge != nil, "alloc private buffer for grouped scratch-cap test");

		id<MTLCommandBuffer> cb = [queue commandBuffer];
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		CHECK(reg.encode_moe_grouped_gate_up(enc, bx, mg, mg, true, btm, bind, bact,
						     64u, 48u, MatmulPath::Wmma) == -ENOTSUP,
		      "FITQ grouped fused gate_up with d_ff_exp % 128 != 0 must return -ENOTSUP");

		/* Zero n_experts with nil buffer (must not bypass supports_expert_weight buffer checks) -> -EINVAL */
		{
			MetalExpertWeight bad = mg128;
			bad.n_experts = 0u;
			bad.bufs[0]   = nil;
			CHECK(reg.encode_moe_grouped_gate_up(enc, bx, bad, bad, true, btm, bind, bact,
							     128u, 128u, MatmulPath::Wmma) == -EINVAL,
			      "grouped gate_up n_experts==0 must return -EINVAL");
			MetalExpertWeight bad_d = md128;
			bad_d.n_experts = 0u;
			bad_d.bufs[0]   = nil;
			CHECK(reg.encode_moe_grouped_down(enc, bact, bad_d, btm, bind, bx,
							  128u, 128u, MatmulPath::Wmma) == -EINVAL,
			      "grouped down n_experts==0 must return -EINVAL");
		}
		/* Nil plane buffer -> -EINVAL */
		{
			MetalExpertWeight bad = mg128;
			bad.bufs[0] = nil;
			CHECK(reg.encode_moe_grouped_gate_up(enc, bx, bad, bad, true, btm, bind, bact,
							     128u, 128u, MatmulPath::Wmma) == -EINVAL,
			      "grouped gate_up nil weight buffer must return -EINVAL");
			MetalExpertWeight bad_d = md128;
			bad_d.bufs[1] = nil;
			CHECK(reg.encode_moe_grouped_down(enc, bact, bad_d, btm, bind, bx,
							  128u, 128u, MatmulPath::Wmma) == -EINVAL,
			      "grouped down nil scale buffer must return -EINVAL");
		}
		/* Mismatched expert_stride -> -EINVAL */
		{
			MetalExpertWeight bad = mg128;
			bad.expert_stride[0] = 16u;
			CHECK(reg.encode_moe_grouped_gate_up(enc, bx, bad, bad, true, btm, bind, bact,
							     128u, 128u, MatmulPath::Wmma) == -EINVAL,
			      "grouped gate_up bad expert_stride must return -EINVAL");
			MetalExpertWeight bad_d = md128;
			bad_d.expert_stride[0] = 16u;
			CHECK(reg.encode_moe_grouped_down(enc, bact, bad_d, btm, bind, bx,
							  128u, 128u, MatmulPath::Wmma) == -EINVAL,
			      "grouped down bad expert_stride must return -EINVAL");
		}
		/* Truncated weight buffer -> -EINVAL */
		{
			MetalExpertWeight bad = mg128;
			bad.bufs[0] = tiny;
			CHECK(reg.encode_moe_grouped_gate_up(enc, bx, bad, bad, true, btm, bind, bact,
							     128u, 128u, MatmulPath::Wmma) == -EINVAL,
			      "grouped gate_up truncated buffer must return -EINVAL");
			MetalExpertWeight bad_d = md128;
			bad_d.bufs[0] = tiny;
			CHECK(reg.encode_moe_grouped_down(enc, bact, bad_d, btm, bind, bx,
							  128u, 128u, MatmulPath::Wmma) == -EINVAL,
			      "grouped down truncated buffer must return -EINVAL");
		}
		/* Oversized sorted buffers exceeding kFitqMaxScratch (64 MiB) -> -ENOTSUP */
		CHECK(reg.encode_moe_grouped_gate_up(enc, huge, mg128, mg128, true, btm, bind, huge,
						     128u, 128u, MatmulPath::Wmma) == -ENOTSUP,
		      "grouped gate_up exceeding scratch cap must return -ENOTSUP");
		CHECK(reg.encode_moe_grouped_down(enc, huge, md128, btm, bind, huge,
						  128u, 128u, MatmulPath::Wmma) == -ENOTSUP,
		      "grouped down exceeding scratch cap must return -ENOTSUP");

		[enc endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		[bx release]; [btm release]; [bind release]; [bact release]; [tiny release]; [huge release];
		auto rel_w = [](MetalExpertWeight &ew) {
			for (uint32_t p = 0u; p < ew.n_planes; p++)
				if (ew.bufs[p] != nil) [ew.bufs[p] release];
		};
		rel_w(mg);
		rel_w(mg128);
		rel_w(md128);
	}

	std::printf("[PASS] fitq_metal_moe_grouped_parity (Wmma%s, uniform+separate+mixed+seam-fallback, worst rel_l2=%.3e)\n",
		    have_mpp ? "+Mpp" : "", worst_rel);
}

void test_qsa_splitk_sparse_attn_metal()
{
	/* Verify qsa_select_blocks (4-pass radix top-k) + gqa_attention_sparse_splitk (> 512 tokens)
	 * matches CPU backend bit-accurately on a tiny 1-layer Qwen4Exp QSA model. */
	const uint32_t V = 32u, D = 32u, NH = 4u, NKV = 2u, HD = 16u;
	const uint32_t HC = 2u, HC_LR = 16u, HC_DIM = D * HC;
	const uint32_t IDX_NH = 2u, IDX_HD = 16u, IDX_Q_OUT = IDX_NH * IDX_HD;
	const uint32_t NE = 2u, DFF_E = 32u, DFF_S = 32u;
	TempDir td("e2e_qsa_splitk");
	std::mt19937 rng(5099u);

	const std::string cfg_str = R"({
		"model_type": "qwen4_moe",
		"text_config": {
			"model_type": "qwen4_moe_text",
			"vocab_size": 32,
			"num_hidden_layers": 1,
			"hidden_size": 32,
			"num_attention_heads": 4,
			"num_key_value_heads": 2,
			"head_dim": 16,
			"rms_norm_eps": 1e-6,
			"rope_theta": 10000.0,
			"tie_word_embeddings": false,
			"hc_count": 2,
			"hc_lowrank": 16,
			"num_experts": 2,
			"num_experts_per_tok": 1,
			"moe_intermediate_size": 32,
			"shared_expert_intermediate_size": 32,
			"layer_types": ["full_attention"],
			"indexer_n_heads": 2,
			"indexer_head_dim": 16,
			"indexer_budget": 528,
			"indexer_compress_ratio": 16,
			"eos_token_id": 2
		}
	})";

	auto rand_vec = [&](size_t n, float s) {
		std::vector<float> v(n);
		for (float &x : v) x = (static_cast<float>(rng() & 1023u) - 512.0f) * s;
		return v;
	};

	FitqBuilder b;
	b.sidecar_files["config.json"] = cfg_str;
	b.add_int8row("model.embed_tokens.weight", "embedding", V, D, rng, 0.02f);
	b.add_plain8("lm_head.weight", "head", V, D, 1u, 1u, "", rng, 0.01f);
	b.add_exact_f32("model.hyper_connection_mixer.hc_norm.weight", "norm", {HC_DIM}, std::vector<float>(HC_DIM, 0.0f));
	b.add_exact_f32("model.hyper_connection_mixer.input_mix_weight_down.weight", "mhc", {HC_LR, HC_DIM}, rand_vec(HC_LR * HC_DIM, 0.0005f));
	b.add_exact_f32("model.hyper_connection_mixer.input_mix_weight_up.weight", "mhc", {HC_DIM, HC_LR}, rand_vec(HC_DIM * HC_LR, 0.0005f));

	const std::string p = "model.layers.0.";
	b.add_exact_f32(p + "attn_hyper_connection.hc_norm.weight", "norm", {HC_DIM}, std::vector<float>(HC_DIM, 0.0f));
	b.add_exact_f32(p + "attn_hyper_connection.input_mix_weight_down.weight", "mhc", {HC_LR, HC_DIM}, rand_vec(HC_LR * HC_DIM, 0.0005f));
	b.add_exact_f32(p + "attn_hyper_connection.input_mix_weight_up.weight", "mhc", {HC_DIM, HC_LR}, rand_vec(HC_DIM * HC_LR, 0.0005f));
	b.add_exact_f32(p + "attn_hyper_connection.block_inject_weight.weight", "mhc", {HC, HC_DIM}, rand_vec(HC * HC_DIM, 0.0005f));
	b.add_exact_f32(p + "mlp_hyper_connection.hc_norm.weight", "norm", {HC_DIM}, std::vector<float>(HC_DIM, 0.0f));
	b.add_exact_f32(p + "mlp_hyper_connection.input_mix_weight_down.weight", "mhc", {HC_LR, HC_DIM}, rand_vec(HC_LR * HC_DIM, 0.0005f));
	b.add_exact_f32(p + "mlp_hyper_connection.input_mix_weight_up.weight", "mhc", {HC_DIM, HC_LR}, rand_vec(HC_DIM * HC_LR, 0.0005f));
	b.add_exact_f32(p + "mlp_hyper_connection.block_inject_weight.weight", "mhc", {HC, HC_DIM}, rand_vec(HC * HC_DIM, 0.0005f));

	b.add_plain8(p + "self_attn.q_proj.weight", "attention", 2u * NH * HD, D, 1u, 1u, "", rng, 0.01f);
	b.add_exact_f32(p + "self_attn.k_proj.weight", "attention", {NKV * HD, D}, rand_vec(NKV * HD * D, 0.002f));
	b.add_exact_f32(p + "self_attn.v_proj.weight", "attention", {NKV * HD, D}, rand_vec(NKV * HD * D, 0.002f));
	b.add_plain8(p + "self_attn.o_proj.weight", "attention", D, NH * HD, 1u, 1u, "", rng, 0.01f);
	b.add_exact_f32(p + "self_attn.q_norm.weight", "norm", {HD}, std::vector<float>(HD, 0.0f));
	b.add_exact_f32(p + "self_attn.k_norm.weight", "norm", {HD}, std::vector<float>(HD, 0.0f));
	b.add_exact_f32(p + "self_attn.indexer.index_qk_proj.weight", "indexer", {IDX_Q_OUT + IDX_HD, D}, rand_vec((IDX_Q_OUT + IDX_HD) * D, 0.002f));
	b.add_exact_f32(p + "self_attn.indexer.q_layernorm.weight", "norm", {IDX_HD}, std::vector<float>(IDX_HD, 0.0f));
	b.add_exact_f32(p + "self_attn.indexer.k_layernorm.weight", "norm", {IDX_HD}, std::vector<float>(IDX_HD, 0.0f));
	b.add_exact_f32(p + "mlp.gate.weight", "router", {NE, D}, rand_vec(NE * D, 0.01f));
	b.add_exact_f32(p + "mlp.shared_expert_gate.weight", "router", {1u, D}, rand_vec(D, 0.01f));
	b.add_exact_f32(p + "mlp.shared_expert.gate_proj.weight", "shared", {DFF_S, D}, rand_vec(DFF_S * D, 0.002f));
	b.add_exact_f32(p + "mlp.shared_expert.up_proj.weight", "shared", {DFF_S, D}, rand_vec(DFF_S * D, 0.002f));
	b.add_exact_f32(p + "mlp.shared_expert.down_proj.weight", "shared", {D, DFF_S}, rand_vec(D * DFF_S, 0.002f));
	for (uint32_t e = 0u; e < NE; e++) {
		const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
		b.add_plain8(ep + "gate_up", "expert", 2u * DFF_E, D, 1u, 1u, "", rng, 0.01f);
		b.add_plain8(ep + "down", "expert", D, DFF_E, 1u, 1u, "", rng, 0.01f);
	}

	write_bytes(td.path / "model.fitq", b.build_bytes(td.path));
	std::unique_ptr<ModelStore> store;
	ModelConfig cfg{};
	CHECK(open_model_store(td.path.string(), store) == 0 && store->parse_model_config(cfg) == 0, "open QSA Split-K model");

	/* Prefill 576 tokens (exceeds indexer_budget=528 AND kSplitKMinSeq=512) then decode 1 token */
	std::vector<int32_t> prompt(576u);
	for (uint32_t i = 0u; i < 576u; i++) prompt[i] = static_cast<int32_t>((i * 7u + 3u) % V);
	const int32_t dec_tok = 11;

	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu && mtl, "create CPU & Metal backends for QSA Split-K");
	CHECK(cpu->load_model(*store, cfg, 0u, 1u, true, true) == 0 && cpu->alloc_state(640u) == 0, "CPU QSA init");
	CHECK(mtl->load_model(*store, cfg, 0u, 1u, true, true) == 0 && mtl->alloc_state(640u) == 0, "Metal QSA init");

	/* Prefill 576 tokens (exercises both k_sel == n_full_blocks fast-path early on and
	 * radix top-k + Split-K once pos > indexer_budget=528 && pos > kSplitKMinSeq=512). */
	std::vector<float> ref_d(V, 0.0f), got_d(V, 0.0f);
	for (uint32_t pos = 0u; pos < 576u; pos += 128u) {
		const uint32_t n = std::min<uint32_t>(128u, 576u - pos);
		CHECK(cpu->embed_tokens(prompt.data() + pos, n) == 0 && cpu->run_layer_range(0u, 1u, pos, n) == 0, "CPU prefill");
		CHECK(mtl->embed_tokens(prompt.data() + pos, n) == 0 && mtl->run_layer_range(0u, 1u, pos, n) == 0, "Metal prefill");
		if (pos == 0u) {
			/* Early pos=128 <= budget=528: k_sel == n_full_blocks fast-path parity */
			CHECK(cpu->final_norm_and_lm_head(n, true, ref_d.data()) == 0, "CPU QSA early logits");
			CHECK(mtl->final_norm_and_lm_head(n, true, got_d.data()) == 0, "Metal QSA early logits");
			const Err e0 = compare(got_d.data(), ref_d.data(), V);
			CHECK(e0.finite && e0.max_abs < 2e-3, "QSA early fast-path logits match CPU oracle");
		}
	}
	CHECK(cpu->embed_tokens(&dec_tok, 1u) == 0 && cpu->run_layer_range(0u, 1u, 576u, 1u) == 0 &&
	      cpu->final_norm_and_lm_head(1u, true, ref_d.data()) == 0, "CPU QSA decode");
	CHECK(mtl->embed_tokens(&dec_tok, 1u) == 0 && mtl->run_layer_range(0u, 1u, 576u, 1u) == 0 &&
	      mtl->final_norm_and_lm_head(1u, true, got_d.data()) == 0, "Metal QSA Split-K decode");

	const Err e = compare(got_d.data(), ref_d.data(), V);
	CHECK(e.finite && e.max_abs < 2e-3, "QSA Split-K Metal decode logits match CPU oracle");

	/* Multi-token Split-K step (n_tokens = 2 at pos = 577) */
	const int32_t batch_toks[2] = {5, 19};
	std::vector<float> ref_b(2u * V, 0.0f), got_b(2u * V, 0.0f);
	CHECK(cpu->embed_tokens(batch_toks, 2u) == 0 && cpu->run_layer_range(0u, 1u, 577u, 2u) == 0 &&
	      cpu->final_norm_and_lm_head(2u, false, ref_b.data()) == 0, "CPU QSA n=2");
	CHECK(mtl->embed_tokens(batch_toks, 2u) == 0 && mtl->run_layer_range(0u, 1u, 577u, 2u) == 0 &&
	      mtl->final_norm_and_lm_head(2u, false, got_b.data()) == 0, "Metal QSA Split-K n=2");
	const Err eb = compare(got_b.data(), ref_b.data(), 2u * V);
	CHECK(eb.finite && eb.max_abs < 2e-3, "QSA Split-K Metal n=2 logits match CPU oracle");

	std::printf("[PASS] fitq_metal_qsa_splitk_sparse_attn (pos=576+n2, budget=528, max_abs=%.3e/%.3e)\n",
		    e.max_abs, eb.max_abs);
}

} /* namespace */

int main()
{
	@autoreleasepool {
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		if (dev == nil) {
			std::printf("[SKIP] test_engine_fitq_metal: no Metal device available\n");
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
		std::printf("test_engine_fitq_metal: device '%s', Metal 4 MPP %s\n",
			    [[dev name] UTF8String],
			    have_mpp ? "available" : "unavailable (MPP cases skipped)");

		{
			MetalQuantRegistry reg, reg_no_mpp;
			if (reg.init_pipelines(dev, lib31, lib4) != 0 ||
			    reg_no_mpp.init_pipelines(dev, lib31) != 0) {
				std::fprintf(stderr, "test_engine_fitq_metal: init_pipelines failed\n");
				g_fails++;
			} else {
				test_registry_and_validation(dev, queue, reg, reg_no_mpp);
				test_embed_parity(dev, queue, reg);
				test_dense_matmul_parity(dev, queue, reg, have_mpp);
				test_moe_parity(dev, queue, reg);
				test_moe_grouped_parity(dev, queue, reg, have_mpp);
			}
		}

		test_e2e_dense_qwen3(have_mpp);
		test_e2e_qwen35_moe_mixed(have_mpp);
		test_e2e_dual_gpu_fitq(have_mpp);
		test_e2e_ple_fitq_metal();
		test_e2e_qwen4_hf_sharded_ple_fused_qsa_metal(have_mpp);
		test_qsa_splitk_sparse_attn_metal();

		if (lib4 != nil) [lib4 release];
		[lib31 release];
		[queue release];
		[dev release];
	}

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_fitq_metal: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_engine_fitq_metal: ALL TESTS PASSED\n");
	return 0;
}
