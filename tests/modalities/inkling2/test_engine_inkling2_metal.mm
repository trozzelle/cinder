/*
 * Cinder: tests/test_engine_inkling2_metal.mm
 *
 * Live Apple Silicon Metal parity tests for Inkling 2 (inkling2_loop), against the CPU
 * oracle (engine/inkling2_cpu.cpp) and CPU dequantization:
 *   - NVFP4 GGML kernels: bundle validation, embed_lookup, matmul (scalar + matrix-core),
 *     fused gate/up SiTU MoE and the weighted down reduce (NVFP4 and Q8_0 experts, expert
 *     slices and skipped slots, global-id per-expert scales)
 *   - MetalQuantRegistry::encode_moe_gate_up_situ is -ENOTSUP for non-GGML formats
 *   - Inkling2MetalBackend vs the CPU backend on a tiny synthetic checkpoint: token-by-token
 *     decode, chunked prefill with chunks larger than the sliding window, two-slot batched
 *     decode at different positions, reset_slot, the matrix-core (Auto) path, rejections
 *   - DualGpuEngine single-metal greedy generation == single-cpu greedy generation
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "modalities/inkling2/inkling2_model.h"
#include "shared/metal_params.h"
#include "quant/ggml_dequant.h"
#include "harness/inkling2_synth.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "core/moe_grouping.h"
#include "quant/quant_format.h"
#include "runtime/scheduler/scheduler.h"
#include "metal_ops_embedded.inc"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;
using namespace ink2_synth;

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

/* ------------------------------------------------------------------------ */
/* Metal helpers                                                            */
/* ------------------------------------------------------------------------ */

id<MTLLibrary> load_test_metal_library(id<MTLDevice> dev)
{
	NSError *err = nil;
	NSString *src = [[NSString alloc] initWithBytes:kEmbeddedMetalOpsSource
						 length:sizeof(kEmbeddedMetalOpsSource) - 1u
					       encoding:NSUTF8StringEncoding];
	id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
	[src release];
	if (lib == nil)
		std::fprintf(stderr, "Metal library compile failed: %s\n",
			     err != nil ? [[err localizedDescription] UTF8String] : "unknown error");
	return lib;
}

id<MTLBuffer> upload(id<MTLDevice> dev, const void *data, size_t bytes)
{
	return [dev newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
}

template <typename T>
id<MTLBuffer> upload_vec(id<MTLDevice> dev, const std::vector<T> &v)
{
	return upload(dev, v.data(), v.size() * sizeof(T));
}

id<MTLBuffer> alloc(id<MTLDevice> dev, size_t bytes)
{
	id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
	std::memset([b contents], 0, bytes);
	return b;
}

/* Runs `fn(enc)` in one compute pass and waits; false on any Metal error. */
template <typename Fn>
bool run_gpu(id<MTLCommandQueue> queue, Fn fn)
{
	bool ok = true;
	@autoreleasepool {
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		if (fn(enc) != 0)
			ok = false;
		[enc endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		if ([cb status] != MTLCommandBufferStatusCompleted)
			ok = false;
	}
	return ok;
}

std::vector<float> read_floats(id<MTLBuffer> b, size_t n)
{
	const float *p = static_cast<const float *>([b contents]);
	return std::vector<float>(p, p + n);
}

/* Largest |a - b| and the largest |b| (the reference magnitude). */
struct Diff {
	double max_abs = 0.0;
	double ref_max = 0.0;
	double rel() const { return ref_max > 0.0 ? max_abs / ref_max : max_abs; }
};

Diff diff_of(const std::vector<float> &got, const std::vector<float> &ref)
{
	Diff d;
	if (got.size() != ref.size()) {
		d.max_abs = INFINITY;
		return d;
	}
	for (size_t i = 0u; i < got.size(); i++) {
		const double e = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
		d.max_abs = std::isfinite(e) ? std::max(d.max_abs, e) : INFINITY;
		d.ref_max = std::max(d.ref_max, std::fabs(static_cast<double>(ref[i])));
	}
	return d;
}

std::vector<float> random_floats(std::mt19937 &rng, size_t n, float scale)
{
	std::uniform_real_distribution<float> u(-scale, scale);
	std::vector<float> v(n);
	for (float &x : v)
		x = u(rng);
	return v;
}

/* ------------------------------------------------------------------------ */
/* Host GGML matrices and expert stacks                                     */
/* ------------------------------------------------------------------------ */

struct HostGgml {
	GgmlType             type = GgmlType::Unknown;
	uint32_t             K = 0u, R = 0u, n_experts = 1u;
	size_t               row_bytes = 0u;
	std::vector<uint8_t> bytes; /* [n_experts][R][row_bytes] */

	void init(GgmlType t, uint32_t k, uint32_t r, uint32_t experts, Synth &s)
	{
		type = t;
		K = k;
		R = r;
		n_experts = experts;
		row_bytes = ggml_row_nbytes(t, k);
		const size_t n = static_cast<size_t>(experts) * r * k;
		bytes = (t == GgmlType::NVFP4) ? s.nvfp4(n) : s.q8_0(n, 0.02f);
	}

	size_t expert_stride() const { return static_cast<size_t>(R) * row_bytes; }

	WeightBundle bundle(uint32_t expert = 0u) const
	{
		WeightBundle wb{};
		wb.format             = WeightFormat::GgmlBlock;
		wb.ggml_type          = type;
		wb.n_planes           = 1u;
		wb.planes[0].data     = bytes.data() + static_cast<size_t>(expert) * expert_stride();
		wb.planes[0].nbytes   = expert_stride();
		wb.planes[0].row_bytes = static_cast<uint32_t>(row_bytes);
		wb.planes[0].dtype    = PlaneDtype::RawBlock;
		wb.planes[0].layout   = PlaneLayout::RowMajor;
		return wb;
	}

	/* Dequantized row r of `expert`. */
	std::vector<float> row(uint32_t r, uint32_t expert = 0u) const
	{
		std::vector<float> out(K);
		dequant_weight_row(bundle(expert), r, K, out.data());
		return out;
	}

	MetalWeight to_weight(id<MTLDevice> dev) const
	{
		MetalWeight w;
		w.format          = WeightFormat::GgmlBlock;
		w.type            = type;
		w.n_planes        = 1u;
		w.K               = K;
		w.R               = R;
		w.row_bytes[0]    = static_cast<uint32_t>(row_bytes);
		w.plane_dtypes[0] = PlaneDtype::RawBlock;
		w.plane_layouts[0] = PlaneLayout::RowMajor;
		w.plane_bytes[0]  = expert_stride();
		w.bufs[0]         = upload(dev, bytes.data(), expert_stride());
		return w;
	}

	/* Experts [first, first + count) as one expert stack. */
	MetalExpertWeight to_experts(id<MTLDevice> dev, uint32_t first, uint32_t count) const
	{
		MetalExpertWeight w;
		w.format           = WeightFormat::GgmlBlock;
		w.type             = type;
		w.n_planes         = 1u;
		w.K                = K;
		w.R                = R;
		w.n_experts        = count;
		w.row_bytes[0]     = static_cast<uint32_t>(row_bytes);
		w.plane_dtypes[0]  = PlaneDtype::RawBlock;
		w.plane_layouts[0] = PlaneLayout::RowMajor;
		w.plane_bytes[0]   = expert_stride() * count;
		w.expert_stride[0] = expert_stride();
		w.bufs[0]          = upload(dev, bytes.data() + static_cast<size_t>(first) * expert_stride(),
					    expert_stride() * count);
		return w;
	}
};

double dot_ref(const std::vector<float> &a, const float *b)
{
	double s = 0.0;
	for (size_t i = 0u; i < a.size(); i++)
		s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
	return s;
}

/* ------------------------------------------------------------------------ */
/* NVFP4 / SiTU kernel checks                                               */
/* ------------------------------------------------------------------------ */

void test_nvfp4_dense(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib)
{
	MetalQuantRegistry reg;
	CHECK(reg.init_pipelines(dev, lib) == 0, "registry pipelines (NVFP4, SiTU) initialize");

	Synth synth(101u);
	std::mt19937 rng(7u);
	HostGgml m;
	m.init(GgmlType::NVFP4, 192u, 70u, 1u, synth); /* 3 blocks per row, R not a tile multiple */

	const WeightBundle wb = m.bundle();
	CHECK(reg.validate_bundle(wb, m.K, m.R, false) == 0, "NVFP4 bundle validates");
	CHECK(reg.validate_bundle(wb, 100u, m.R, false) == -EINVAL, "K not a multiple of 64 is rejected");
	MetalWeight w = m.to_weight(dev);
	CHECK(reg.supports_weight(w), "NVFP4 weight is supported");

	id<MTLBuffer> dummy = alloc(dev, 64u);
	const uint32_t counts[] = {1u, 5u, 13u};
	for (uint32_t n : counts) {
		const std::vector<float> x = random_floats(rng, static_cast<size_t>(n) * m.K, 1.0f);
		id<MTLBuffer> xb = upload_vec(dev, x);
		id<MTLBuffer> yb = alloc(dev, static_cast<size_t>(n) * m.R * sizeof(float));
		const bool ok = run_gpu(queue, [&](id<MTLComputeCommandEncoder> enc) {
			return reg.encode_matmul(enc, xb, 0u, n, w, nil, dummy, yb, MatmulPath::Scalar);
		});
		CHECK(ok, "NVFP4 scalar matmul executes");
		std::vector<float> ref(static_cast<size_t>(n) * m.R);
		for (uint32_t r = 0u; r < m.R; r++) {
			const std::vector<float> row = m.row(r);
			for (uint32_t t = 0u; t < n; t++)
				ref[static_cast<size_t>(t) * m.R + r] =
					static_cast<float>(dot_ref(row, x.data() + static_cast<size_t>(t) * m.K));
		}
		const Diff d = diff_of(read_floats(yb, ref.size()), ref);
		std::printf("    NVFP4 scalar matmul n=%u: max |gpu - cpu| = %.3e (ref max %.3f)\n", n,
			    d.max_abs, d.ref_max);
		CHECK(d.rel() < 1e-5, "NVFP4 scalar matmul matches the CPU dequant dot products");
		[xb release];
		[yb release];
	}

	/* Matrix-core path: half operands, so a looser (relative) bound. */
	{
		const uint32_t n = 40u;
		const std::vector<float> x = random_floats(rng, static_cast<size_t>(n) * m.K, 1.0f);
		id<MTLBuffer> xb = upload_vec(dev, x);
		id<MTLBuffer> yb = alloc(dev, static_cast<size_t>(n) * m.R * sizeof(float));
		const bool ok = run_gpu(queue, [&](id<MTLComputeCommandEncoder> enc) {
			return reg.encode_matmul(enc, xb, 0u, n, w, nil, dummy, yb, MatmulPath::Wmma);
		});
		CHECK(ok, "NVFP4 matrix-core matmul executes");
		std::vector<float> ref(static_cast<size_t>(n) * m.R);
		for (uint32_t r = 0u; r < m.R; r++) {
			const std::vector<float> row = m.row(r);
			for (uint32_t t = 0u; t < n; t++)
				ref[static_cast<size_t>(t) * m.R + r] =
					static_cast<float>(dot_ref(row, x.data() + static_cast<size_t>(t) * m.K));
		}
		const Diff d = diff_of(read_floats(yb, ref.size()), ref);
		std::printf("    NVFP4 matrix-core matmul n=%u: max |gpu - cpu| = %.3e (ref max %.3f)\n", n,
			    d.max_abs, d.ref_max);
		CHECK(d.rel() < 1e-2, "NVFP4 matrix-core matmul matches the CPU dequant within half precision");
		[xb release];
		[yb release];
	}

	/* embed_lookup: dequantized rows. */
	{
		const int32_t ids[4] = {0, 69, 33, 7};
		id<MTLBuffer> ob = alloc(dev, 4u * m.K * sizeof(float));
		const bool ok = run_gpu(queue, [&](id<MTLComputeCommandEncoder> enc) {
			return reg.encode_embed(enc, w, ids, nil, ob, 4u, m.K);
		});
		CHECK(ok, "NVFP4 embed executes");
		std::vector<float> ref;
		for (int32_t id : ids) {
			const std::vector<float> row = m.row(static_cast<uint32_t>(id));
			ref.insert(ref.end(), row.begin(), row.end());
		}
		const Diff d = diff_of(read_floats(ob, ref.size()), ref);
		CHECK(d.max_abs == 0.0, "NVFP4 embed rows are bit-exact");
		[ob release];
	}

	/*
	 * Every UE4M3 sub-block scale code (zero, subnormals, the NaN pattern, the largest exponents)
	 * with random nibbles, each code in four sub-blocks. The device decoder builds the float from
	 * the code bits, so the embedded rows must equal the CPU dequantization exactly; the scalar
	 * matmul decodes the same codes through its own dot-product path.
	 */
	{
		HostGgml codes;
		codes.type      = GgmlType::NVFP4;
		codes.K         = 64u;
		codes.R         = 256u;
		codes.n_experts = 1u;
		codes.row_bytes = ggml_row_nbytes(GgmlType::NVFP4, codes.K);
		std::uniform_int_distribution<int> nib(0, 255);
		for (uint32_t r = 0u; r < codes.R; r++) {
			for (uint32_t s = 0u; s < 4u; s++)
				codes.bytes.push_back(static_cast<uint8_t>(4u * r + s));
			for (uint32_t i = 0u; i < 32u; i++)
				codes.bytes.push_back(static_cast<uint8_t>(nib(rng)));
		}
		CHECK(codes.bytes.size() == static_cast<size_t>(codes.R) * codes.row_bytes, "all-codes NVFP4 matrix layout");
		MetalWeight cw = codes.to_weight(dev);
		int32_t ids[256];
		for (uint32_t r = 0u; r < 256u; r++)
			ids[r] = static_cast<int32_t>(r);
		id<MTLBuffer> ob = alloc(dev, 256u * codes.K * sizeof(float));
		const bool ok = run_gpu(queue, [&](id<MTLComputeCommandEncoder> enc) {
			return reg.encode_embed(enc, cw, ids, nil, ob, 256u, codes.K);
		});
		CHECK(ok, "NVFP4 all-codes embed executes");
		std::vector<std::vector<float>> rows;
		std::vector<float> ref;
		for (uint32_t r = 0u; r < codes.R; r++) {
			rows.push_back(codes.row(r));
			ref.insert(ref.end(), rows.back().begin(), rows.back().end());
		}
		const std::vector<float> got = read_floats(ob, ref.size());
		CHECK(std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)) == 0,
		      "NVFP4 embed is bit-exact for all 256 UE4M3 scale codes");

		const uint32_t n = 3u;
		const std::vector<float> x = random_floats(rng, static_cast<size_t>(n) * codes.K, 1.0f);
		id<MTLBuffer> xb = upload_vec(dev, x);
		id<MTLBuffer> yb = alloc(dev, static_cast<size_t>(n) * codes.R * sizeof(float));
		const bool mok = run_gpu(queue, [&](id<MTLComputeCommandEncoder> enc) {
			return reg.encode_matmul(enc, xb, 0u, n, cw, nil, dummy, yb, MatmulPath::Scalar);
		});
		CHECK(mok, "NVFP4 all-codes scalar matmul executes");
		std::vector<float> mref(static_cast<size_t>(n) * codes.R);
		for (uint32_t r = 0u; r < codes.R; r++)
			for (uint32_t t = 0u; t < n; t++)
				mref[static_cast<size_t>(t) * codes.R + r] =
					static_cast<float>(dot_ref(rows[r], x.data() + static_cast<size_t>(t) * codes.K));
		const Diff d = diff_of(read_floats(yb, mref.size()), mref);
		std::printf("    NVFP4 all 256 scale codes: embed bit-exact, scalar matmul max |gpu - cpu| = %.3e "
			    "(ref max %.3f)\n", d.max_abs, d.ref_max);
		CHECK(d.rel() < 1e-5, "NVFP4 scalar matmul matches the CPU dequant for all scale codes");
		[xb release];
		[yb release];
		[ob release];
		cw.release();
	}
	w.release();
	[dummy release];
	std::printf("  [PASS] NVFP4 matmul (scalar + matrix-core) and embed vs CPU dequant\n");
}

float situ_ref(float g, float u, float beta, float lbeta)
{
	const float a = beta * std::tanh(g / beta) * (1.0f / (1.0f + std::exp(-g)));
	const float b = lbeta * std::tanh(u / lbeta);
	return a * b;
}

/*
 * Fused gate/up SiTU experts + weighted down reduce for one expert format. `slice` true
 * uploads only experts [first, last) and filters the rest, like an expert-split worker.
 */
void check_situ_moe(id<MTLDevice> dev, id<MTLCommandQueue> queue, const MetalQuantRegistry &reg,
		    GgmlType type, bool slice, uint32_t seed)
{
	const uint32_t E = 6u, topk = 2u, n = 3u, d = 128u, ff = 64u;
	const float beta = 4.0f, lbeta = 25.0f;
	Synth synth(seed);
	std::mt19937 rng(seed);
	HostGgml gu, dn;
	gu.init(type, d, 2u * ff, E, synth);
	dn.init(type, ff, d, E, synth);
	std::vector<float> gscale = random_floats(rng, E, 0.4f);
	for (float &s : gscale)
		s += 1.0f;
	const std::vector<float> x = random_floats(rng, static_cast<size_t>(n) * d, 2.0f);
	/* Expert -1 and (for slices) experts outside [first, last) contribute nothing. */
	const int32_t ids[n * topk] = {0, 3, 5, 3, 2, -1};
	const float wts[n * topk] = {0.7f, 1.3f, -0.4f, 2.1f, 0.9f, 5.0f};
	const uint32_t first = slice ? 1u : 0u, last = slice ? 4u : E;

	MetalExpertWeight wgu = gu.to_experts(dev, first, last - first);
	MetalExpertWeight wdn = dn.to_experts(dev, first, last - first);
	id<MTLBuffer> xb = upload_vec(dev, x);
	id<MTLBuffer> sb = upload_vec(dev, gscale);
	id<MTLBuffer> ib = upload(dev, ids, sizeof(ids));
	id<MTLBuffer> wb = upload(dev, wts, sizeof(wts));
	const float sentinel = 12345.0f;
	std::vector<float> act_init(static_cast<size_t>(n) * topk * ff, sentinel);
	id<MTLBuffer> ab = upload_vec(dev, act_init);
	id<MTLBuffer> ob = alloc(dev, static_cast<size_t>(n) * d * sizeof(float));

	const bool ok = run_gpu(queue, [&](id<MTLComputeCommandEncoder> enc) {
		int rc = reg.encode_moe_gate_up_situ(enc, xb, wgu, sb, ib, ab, n, topk, d, ff, first, last,
						     beta, lbeta);
		if (rc != 0)
			return rc;
		return reg.encode_moe_down(enc, ab, wdn, ib, wb, ob, n, topk, ff, d, first, last);
	});
	CHECK(ok, "SiTU gate/up + down execute");

	std::vector<float> act_ref = act_init;
	std::vector<float> out_ref(static_cast<size_t>(n) * d, 0.0f);
	for (uint32_t t = 0u; t < n; t++) {
		for (uint32_t k = 0u; k < topk; k++) {
			const int32_t e = ids[t * topk + k];
			if (e < 0 || static_cast<uint32_t>(e) < first || static_cast<uint32_t>(e) >= last)
				continue;
			float *act = act_ref.data() + (static_cast<size_t>(t) * topk + k) * ff;
			for (uint32_t j = 0u; j < ff; j++) {
				const float g = static_cast<float>(dot_ref(gu.row(j, e), x.data() + t * d)) * gscale[e];
				const float u = static_cast<float>(dot_ref(gu.row(ff + j, e), x.data() + t * d)) * gscale[e];
				act[j] = situ_ref(g, u, beta, lbeta);
			}
			const std::vector<float> a(act, act + ff);
			for (uint32_t r = 0u; r < d; r++)
				out_ref[static_cast<size_t>(t) * d + r] +=
					wts[t * topk + k] * static_cast<float>(dot_ref(dn.row(r, e), a.data()));
		}
	}
	const Diff da = diff_of(read_floats(ab, act_ref.size()), act_ref);
	const Diff dout = diff_of(read_floats(ob, out_ref.size()), out_ref);
	std::printf("    SiTU %s%s: act max |gpu - cpu| = %.3e (ref max %.3f), down = %.3e (ref max %.3f)\n",
		    type == GgmlType::NVFP4 ? "NVFP4" : "Q8_0", slice ? " (expert slice)" : "",
		    da.max_abs, da.ref_max, dout.max_abs, dout.ref_max);
	CHECK(da.rel() < 1e-4, "SiTU activations match the CPU formula (skipped slots untouched)");
	CHECK(dout.rel() < 1e-4, "weighted down reduce matches the CPU");

	[xb release];
	[sb release];
	[ib release];
	[wb release];
	[ab release];
	[ob release];
	wgu.release();
	wdn.release();
}

void test_situ_moe(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib)
{
	MetalQuantRegistry reg;
	CHECK(reg.init_pipelines(dev, lib) == 0, "registry pipelines initialize");
	check_situ_moe(dev, queue, reg, GgmlType::NVFP4, false, 11u);
	check_situ_moe(dev, queue, reg, GgmlType::NVFP4, true, 12u);
	check_situ_moe(dev, queue, reg, GgmlType::Q8_0, false, 13u);
	check_situ_moe(dev, queue, reg, GgmlType::Q8_0, true, 14u);
	std::printf("  [PASS] SiTU fused gate/up + weighted down reduce vs CPU (NVFP4, Q8_0, slices)\n");
}

id<MTLLibrary> load_test_metal4_library(id<MTLDevice> dev)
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
	const char *candidates[] = {
		"build/engine/metal4_ops.metallib",
		"engine/metal4_ops.metallib",
	};
	for (const char *cpath : candidates) {
		if (access(cpath, R_OK) != 0)
			continue;
		NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:cpath]];
		NSError *err = nil;
		id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
		if (lib != nil)
			return lib;
	}
	return nil;
}

void check_grouped_situ_moe(id<MTLDevice> dev,
			    id<MTLCommandQueue> queue,
			    id<MTLLibrary> lib,
			    const MetalQuantRegistry &reg,
			    GgmlType type,
			    MatmulPath path,
			    bool slice,
			    uint32_t seed)
{
	const uint32_t E = 6u, topk = 2u, n = 12u, d = 128u, ff = 64u;
	const float beta = 4.0f, lbeta = 25.0f;
	Synth synth(seed);
	std::mt19937 rng(seed);
	HostGgml gu, dn;
	gu.init(type, d, 2u * ff, E, synth);
	dn.init(type, ff, d, E, synth);
	std::vector<float> gscale = random_floats(rng, E, 0.4f);
	for (float &s : gscale)
		s += 1.0f;
	const std::vector<float> x = random_floats(rng, static_cast<size_t>(n) * d, 1.5f);
	std::uniform_int_distribution<int> edist(0, static_cast<int>(E) - 1);
	std::vector<int32_t> ids(static_cast<size_t>(n) * topk);
	for (size_t i = 0u; i < ids.size(); i++)
		ids[i] = (i == 5u) ? -1 : edist(rng);
	const std::vector<float> wts = random_floats(rng, static_cast<size_t>(n) * topk, 1.5f);
	const uint32_t first = slice ? 1u : 0u, last = slice ? 4u : E;
	const uint32_t n_local = last - first;

	NSError *err = nil;
	auto mk_pso = [&](const char *name) -> id<MTLComputePipelineState> {
		id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
		if (fn == nil)
			return nil;
		id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
		[fn release];
		return pso;
	};
	id<MTLComputePipelineState> pso_grp = mk_pso("moe_group_tokens");
	id<MTLComputePipelineState> pso_gat = mk_pso("moe_gather_sorted_x");
	id<MTLComputePipelineState> pso_ung = mk_pso("moe_ungroup_weighted_reduce");
	CHECK(pso_grp != nil && pso_gat != nil && pso_ung != nil, "grouped MoE helper PSOs");

	MetalExpertWeight wgu = gu.to_experts(dev, first, n_local);
	MetalExpertWeight wdn = dn.to_experts(dev, first, n_local);
	id<MTLBuffer> xb = upload_vec(dev, x);
	id<MTLBuffer> sb = upload_vec(dev, gscale);
	id<MTLBuffer> ib = upload_vec(dev, ids);
	id<MTLBuffer> wb = upload_vec(dev, wts);
	const uint32_t tile_m = (path == MatmulPath::Mpp) ? METAL_MATMUL_BM_MPP : METAL_MATMUL_BM_MMA;
	const uint32_t max_tiles = moe_max_group_tiles(n, topk, n_local, tile_m);
	const uint32_t n_rows = n * topk;
	id<MTLBuffer> eoff = alloc(dev, (n_local + 1u) * sizeof(uint32_t));
	id<MTLBuffer> toff = alloc(dev, (n_local + 1u) * sizeof(uint32_t));
	id<MTLBuffer> sidx = alloc(dev, n_rows * sizeof(uint32_t));
	id<MTLBuffer> tmap = alloc(dev, std::max(1u, max_tiles) * sizeof(MetalMoeTileDesc));
	id<MTLBuffer> ts2s = alloc(dev, n_rows * sizeof(uint32_t));
	id<MTLBuffer> ind  = alloc(dev, sizeof(MetalMoeIndirectArgs));
	id<MTLBuffer> sx   = alloc(dev, static_cast<size_t>(n_rows) * d * sizeof(float));
	id<MTLBuffer> sact = alloc(dev, static_cast<size_t>(n_rows) * ff * sizeof(float));
	id<MTLBuffer> ob   = alloc(dev, static_cast<size_t>(n) * d * sizeof(float));

	const bool ok = run_gpu(queue, [&](id<MTLComputeCommandEncoder> enc) {
		MetalMoeGroupParams gp{};
		gp.n_tokens     = n;
		gp.top_k        = topk;
		gp.exp_start    = first;
		gp.exp_end      = last;
		gp.tile_m       = tile_m;
		gp.gate_up_cols = ff;
		gp.down_cols    = d;
		gp.col_tile     = METAL_MATMUL_BN;
		[enc setComputePipelineState:pso_grp];
		[enc setBuffer:ib offset:0 atIndex:0];
		[enc setBuffer:eoff offset:0 atIndex:1];
		[enc setBuffer:toff offset:0 atIndex:2];
		[enc setBuffer:sidx offset:0 atIndex:3];
		[enc setBuffer:ts2s offset:0 atIndex:4];
		[enc setBuffer:tmap offset:0 atIndex:5];
		[enc setBuffer:ind offset:0 atIndex:6];
		[enc setBytes:&gp length:sizeof(gp) atIndex:7];
		[enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
		    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

		MetalMoeGatherParams ga{d, n_local, n_rows, 0u};
		[enc setComputePipelineState:pso_gat];
		[enc setBuffer:xb offset:0 atIndex:0];
		[enc setBuffer:sidx offset:0 atIndex:1];
		[enc setBuffer:eoff offset:0 atIndex:2];
		[enc setBuffer:sx offset:0 atIndex:3];
		[enc setBytes:&ga length:sizeof(ga) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake((d + 255u) / 256u, n_rows, 1u)
		    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

		int rc = reg.encode_moe_grouped_gate_up_situ(
			enc, sx, wgu, sb, tmap, ind, sact, d, ff, first, beta, lbeta, path);
		if (rc != 0)
			return rc;
		rc = reg.encode_moe_grouped_down(enc, sact, wdn, tmap, ind, sx, ff, d, path);
		if (rc != 0)
			return rc;

		MetalMoeUngroupParams ug{n, topk, d, 0u};
		[enc setComputePipelineState:pso_ung];
		[enc setBuffer:sx offset:0 atIndex:0];
		[enc setBuffer:ts2s offset:0 atIndex:1];
		[enc setBuffer:wb offset:0 atIndex:2];
		[enc setBuffer:ob offset:0 atIndex:3];
		[enc setBytes:&ug length:sizeof(ug) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake((d + 255u) / 256u, n, 1u)
		    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
		return 0;
	});
	CHECK(ok, "grouped SiTU gate/up + down execute");

	std::vector<float> out_ref(static_cast<size_t>(n) * d, 0.0f);
	for (uint32_t t = 0u; t < n; t++) {
		for (uint32_t k = 0u; k < topk; k++) {
			const int32_t e = ids[t * topk + k];
			if (e < 0 || static_cast<uint32_t>(e) < first || static_cast<uint32_t>(e) >= last)
				continue;
			std::vector<float> act(ff);
			for (uint32_t j = 0u; j < ff; j++) {
				const float g = static_cast<float>(dot_ref(gu.row(j, e), x.data() + t * d)) * gscale[e];
				const float u = static_cast<float>(dot_ref(gu.row(ff + j, e), x.data() + t * d)) * gscale[e];
				act[j] = situ_ref(g, u, beta, lbeta);
			}
			for (uint32_t r = 0u; r < d; r++)
				out_ref[static_cast<size_t>(t) * d + r] +=
					wts[t * topk + k] * static_cast<float>(dot_ref(dn.row(r, e), act.data()));
		}
	}
	const Diff dout = diff_of(read_floats(ob, out_ref.size()), out_ref);
	std::printf("    grouped SiTU %s %s%s: max |gpu - cpu| = %.3e (ref max %.3f, rel %.3e)\n",
		    matmul_path_name(path),
		    type == GgmlType::NVFP4 ? "NVFP4" : "Q8_0",
		    slice ? " (slice)" : "",
		    dout.max_abs, dout.ref_max, dout.rel());
	CHECK(dout.rel() < 2e-2, "grouped SiTU matches CPU within half-precision matrix-core tolerance");

	for (id<MTLBuffer> b : {xb, sb, ib, wb, eoff, toff, sidx, tmap, ts2s, ind, sx, sact, ob})
		[b release];
	wgu.release();
	wdn.release();
	[pso_grp release];
	[pso_gat release];
	[pso_ung release];
}

void test_grouped_situ_moe(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib)
{
	id<MTLLibrary> m4lib = load_test_metal4_library(dev);
	MetalQuantRegistry reg;
	CHECK(reg.init_pipelines(dev, lib, m4lib) == 0, "registry pipelines with optional Metal 4");
	CHECK(reg.supports_grouped_moe_situ(WeightFormat::GgmlBlock), "GGML supports grouped SiTU");
	CHECK(!reg.supports_grouped_moe_situ(WeightFormat::MlxAffine), "MLX does not support grouped SiTU");
	CHECK(!reg.supports_grouped_moe_situ(WeightFormat::Fp8Block2D), "FP8 does not support grouped SiTU");
	CHECK(!reg.supports_grouped_moe_situ(WeightFormat::Exl3), "EXL3 does not support grouped SiTU");

	check_grouped_situ_moe(dev, queue, lib, reg, GgmlType::NVFP4, MatmulPath::Wmma, false, 21u);
	check_grouped_situ_moe(dev, queue, lib, reg, GgmlType::NVFP4, MatmulPath::Wmma, true, 22u);
	check_grouped_situ_moe(dev, queue, lib, reg, GgmlType::Q8_0, MatmulPath::Wmma, false, 23u);
	check_grouped_situ_moe(dev, queue, lib, reg, GgmlType::Q8_0, MatmulPath::Wmma, true, 24u);
	if (reg.has_metal4_mpp()) {
		check_grouped_situ_moe(dev, queue, lib, reg, GgmlType::NVFP4, MatmulPath::Mpp, false, 25u);
		check_grouped_situ_moe(dev, queue, lib, reg, GgmlType::NVFP4, MatmulPath::Mpp, true, 26u);
		check_grouped_situ_moe(dev, queue, lib, reg, GgmlType::Q8_0, MatmulPath::Mpp, false, 27u);
		check_grouped_situ_moe(dev, queue, lib, reg, GgmlType::Q8_0, MatmulPath::Mpp, true, 28u);
	} else {
		std::printf("    grouped SiTU MPP: Metal 4 unavailable on this device; skipped\n");
	}
	if (m4lib != nil)
		[m4lib release];
	std::printf("  [PASS] Grouped SiTU matrix-core MoE (MMA%s, NVFP4 & Q8_0, full & slices)\n",
		    reg.has_metal4_mpp() ? " + MPP" : "");
}

void test_fused_copy_bank_and_prep_commit(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib)
{
	NSError *err = nil;
	id<MTLFunction> cb_fn = [lib newFunctionWithName:@"ink2_copy_bank"];
	CHECK(cb_fn != nil, "ink2_copy_bank exists");
	id<MTLComputePipelineState> cb_pso = [dev newComputePipelineStateWithFunction:cb_fn error:&err];
	[cb_fn release];
	CHECK(cb_pso != nil, "ink2_copy_bank pipeline");

	/* Coalesced strided multi-block copy: 4 blocks, src_stride=96, dst_stride=128, count=64. */
	const uint32_t n_blocks = 4u, count = 64u, src_stride = 96u, dst_stride = 128u;
	std::mt19937 rng(901u);
	const std::vector<float> src = random_floats(rng, n_blocks * src_stride, 5.0f);
	const std::vector<float> dst_init(n_blocks * dst_stride, -999.0f);
	id<MTLBuffer> bsrc = upload_vec(dev, src);
	id<MTLBuffer> bdst = upload_vec(dev, dst_init);
	Ink2CopyBankParams cbp{};
	cbp.src_stride = src_stride;
	cbp.dst_stride = dst_stride;
	cbp.count      = count;
	cbp.n_blocks   = n_blocks;
	const bool ok_cb = run_gpu(queue, [&](id<MTLComputeCommandEncoder> enc) {
		[enc setComputePipelineState:cb_pso];
		[enc setBuffer:bsrc offset:0 atIndex:0];
		[enc setBuffer:bdst offset:0 atIndex:1];
		[enc setBytes:&cbp length:sizeof(cbp) atIndex:2];
		[enc dispatchThreads:MTLSizeMake(count, n_blocks, 1u)
		 threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
		return 0;
	});
	CHECK(ok_cb, "ink2_copy_bank executes");
	const std::vector<float> got_dst = read_floats(bdst, dst_init.size());
	std::vector<float> want_dst = dst_init;
	for (uint32_t b = 0u; b < n_blocks; b++)
		for (uint32_t i = 0u; i < count; i++)
			want_dst[b * dst_stride + i] = src[b * src_stride + i];
	CHECK(std::equal(want_dst.begin(), want_dst.end(), got_dst.begin()),
	      "ink2_copy_bank copies all blocks with exact stride and leaves padding untouched");
	[bsrc release];
	[bdst release];
	[cb_pso release];

	/*
	 * ink2_qkrv_kv_commit vs ink2_qkrv_prep + ink2_kv_commit on a wrapped sliding ring (slot 1 of 2) for
	 * every cache row format. A quantized store scales K / V in place before packing, so afterwards the
	 * scratch holds exactly the values the CPU codec has to reproduce byte for byte.
	 */
	auto mk_pso = [&](const char *name) -> id<MTLComputePipelineState> {
		id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
		if (fn == nil)
			return nil;
		id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
		[fn release];
		return pso;
	};
	id<MTLComputePipelineState> p_prep = mk_pso("ink2_qkrv_prep");
	id<MTLComputePipelineState> p_comm = mk_pso("ink2_kv_commit");
	id<MTLComputePipelineState> p_fuse = mk_pso("ink2_qkrv_kv_commit");
	CHECK(p_prep != nil && p_comm != nil && p_fuse != nil, "prep/commit/fused PSOs");

	const uint32_t H = 4u, Hkv = 2u, hd = 32u, R = 8u;
	const uint32_t ring_blocks = 2u, ring_base = 2u; /* slot 1 of a 2-slot ring */
	const uint32_t pos = 40u;                        /* ring block (40 >> 4) % 2 = 0, row 8: the ring has wrapped */
	const uint32_t kvd = Hkv * hd;
	const std::vector<float> q0 = random_floats(rng, H * hd, 2.0f);
	const std::vector<float> qc = random_floats(rng, H * hd, 1.0f);
	const std::vector<float> r0 = random_floats(rng, H * R, 2.0f);
	const std::vector<float> rc = random_floats(rng, H * R, 1.0f);
	const std::vector<float> k0 = random_floats(rng, kvd, 2.0f);
	const std::vector<float> v0 = random_floats(rng, kvd, 2.0f);
	struct Fmt {
		const char *name;
		KvCacheType k, v;
	};
	const Fmt fmts[] = {{"F16", KvCacheType::F16, KvCacheType::F16},
			    {"Q8_0", KvCacheType::Q8_0, KvCacheType::Q8_0},
			    {"Q4_0", KvCacheType::Q4_0, KvCacheType::Q4_0},
			    {"K Q8_0 / V Q4_0", KvCacheType::Q8_0, KvCacheType::Q4_0}};
	id<MTLBuffer> btab = alloc(dev, 16u); /* a sliding visit never reads the block table */
	for (const Fmt &f : fmts) {
		const uint32_t krb = static_cast<uint32_t>(kv_row_bytes(f.k, hd));
		const uint32_t vrb = static_cast<uint32_t>(kv_row_bytes(f.v, hd));
		const size_t kpool_bytes = static_cast<size_t>(2u * ring_blocks) * Hkv * 16u * krb;
		const size_t vpool_bytes = static_cast<size_t>(2u * ring_blocks) * Hkv * 16u * vrb;
		const std::vector<uint8_t> kinit(kpool_bytes, 0x3Cu), vinit(vpool_bytes, 0x3Cu);

		id<MTLBuffer> bq1 = upload_vec(dev, q0), bq2 = upload_vec(dev, q0);
		id<MTLBuffer> br1 = upload_vec(dev, r0), br2 = upload_vec(dev, r0);
		id<MTLBuffer> bqc = upload_vec(dev, qc), brc = upload_vec(dev, rc);
		id<MTLBuffer> bk1 = upload_vec(dev, k0), bk2 = upload_vec(dev, k0);
		id<MTLBuffer> bv1 = upload_vec(dev, v0), bv2 = upload_vec(dev, v0);
		id<MTLBuffer> bkc = alloc(dev, static_cast<size_t>(Hkv) * krb);
		id<MTLBuffer> bvc = alloc(dev, static_cast<size_t>(Hkv) * vrb);
		id<MTLBuffer> bkr1 = upload_vec(dev, kinit), bvr1 = upload_vec(dev, vinit);
		id<MTLBuffer> bkr2 = upload_vec(dev, kinit), bvr2 = upload_vec(dev, vinit);

		const bool ok_ref = run_gpu(queue, [&](id<MTLComputeCommandEncoder> enc) {
			Ink2PrepParams pp{};
			pp.n = 1u;
			pp.pos = pos;
			pp.H = H;
			pp.Hkv = Hkv;
			pp.hd = hd;
			pp.R = R;
			pp.log_floor = 4u;
			pp.use_tau = 1u;
			pp.alpha = 0.1f;
			pp.qk_clip = 3.0f;
			pp.rel_clip = 1.5f;
			pp.rms_eps = 1e-6f;
			pp.kv_type_k = static_cast<uint32_t>(f.k);
			pp.kv_type_v = static_cast<uint32_t>(f.v);
			pp.k_row_bytes = krb;
			pp.v_row_bytes = vrb;
			[enc setComputePipelineState:p_prep];
			[enc setBuffer:bq1 offset:0 atIndex:0];
			[enc setBuffer:bqc offset:0 atIndex:1];
			[enc setBuffer:br1 offset:0 atIndex:2];
			[enc setBuffer:brc offset:0 atIndex:3];
			[enc setBuffer:bk1 offset:0 atIndex:4];
			[enc setBuffer:bv1 offset:0 atIndex:5];
			[enc setBuffer:bkc offset:0 atIndex:6];
			[enc setBuffer:bvc offset:0 atIndex:7];
			[enc setBytes:&pp length:sizeof(pp) atIndex:8];
			[enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

			Ink2CommitParams cp{};
			cp.pos = pos;
			cp.Hkv = Hkv;
			cp.k_row_bytes = krb;
			cp.v_row_bytes = vrb;
			cp.ring_blocks = ring_blocks;
			cp.ring_base = ring_base;
			cp.t0 = 0u;
			cp.n_write = 1u;
			[enc setComputePipelineState:p_comm];
			[enc setBuffer:bkc offset:0 atIndex:0];
			[enc setBuffer:bvc offset:0 atIndex:1];
			[enc setBuffer:bkr1 offset:0 atIndex:2];
			[enc setBuffer:bvr1 offset:0 atIndex:3];
			[enc setBuffer:btab offset:0 atIndex:4];
			[enc setBytes:&cp length:sizeof(cp) atIndex:5];
			[enc dispatchThreads:MTLSizeMake(Hkv * (std::max(krb, vrb) / 2u), 1u, 1u)
			 threadsPerThreadgroup:MTLSizeMake(8u, 1u, 1u)];
			return 0;
		});
		const bool ok_fuse = run_gpu(queue, [&](id<MTLComputeCommandEncoder> enc) {
			Ink2PrepCommitParams pcp{};
			pcp.pos = pos;
			pcp.H = H;
			pcp.Hkv = Hkv;
			pcp.hd = hd;
			pcp.R = R;
			pcp.log_floor = 4u;
			pcp.use_tau = 1u;
			pcp.alpha = 0.1f;
			pcp.qk_clip = 3.0f;
			pcp.rel_clip = 1.5f;
			pcp.rms_eps = 1e-6f;
			pcp.kv_type_k = static_cast<uint32_t>(f.k);
			pcp.kv_type_v = static_cast<uint32_t>(f.v);
			pcp.k_row_bytes = krb;
			pcp.v_row_bytes = vrb;
			pcp.ring_blocks = ring_blocks;
			pcp.ring_base = ring_base;
			[enc setComputePipelineState:p_fuse];
			[enc setBuffer:bq2 offset:0 atIndex:0];
			[enc setBuffer:bqc offset:0 atIndex:1];
			[enc setBuffer:br2 offset:0 atIndex:2];
			[enc setBuffer:brc offset:0 atIndex:3];
			[enc setBuffer:bk2 offset:0 atIndex:4];
			[enc setBuffer:bv2 offset:0 atIndex:5];
			[enc setBuffer:bkr2 offset:0 atIndex:6];
			[enc setBuffer:bvr2 offset:0 atIndex:7];
			[enc setBytes:&pcp length:sizeof(pcp) atIndex:8];
			[enc setBuffer:btab offset:0 atIndex:9];
			[enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
			return 0;
		});
		CHECK(ok_ref && ok_fuse, "prep+commit and fused ink2_qkrv_kv_commit execute");
		CHECK(diff_of(read_floats(bq2, q0.size()), read_floats(bq1, q0.size())).max_abs == 0.0,
		      "fused Q output is bit-exact");
		CHECK(diff_of(read_floats(br2, r0.size()), read_floats(br1, r0.size())).max_abs == 0.0,
		      "fused rel output is bit-exact");
		CHECK(std::memcmp([bkr1 contents], [bkr2 contents], kpool_bytes) == 0 &&
		      std::memcmp([bvr1 contents], [bvr2 contents], vpool_bytes) == 0,
		      "fused KV ring output is bit-exact across wrap-around");

		/* Quantized rows are byte-identical to the CPU codec applied to the values the kernel packed. */
		const uint32_t phys = ring_base + ((pos >> 4) % ring_blocks);
		const uint32_t off  = pos & 15u;
		struct Stream {
			KvCacheType t;
			uint32_t    rb;
			id<MTLBuffer> vals, pool;
		};
		for (const Stream &st : {Stream{f.k, krb, bk2, bkr2}, Stream{f.v, vrb, bv2, bvr2}}) {
			if (st.t == KvCacheType::F16)
				continue;
			const float *vals = static_cast<const float *>([st.vals contents]);
			const uint8_t *pool = static_cast<const uint8_t *>([st.pool contents]);
			std::vector<uint8_t> want(st.rb);
			for (uint32_t h = 0u; h < Hkv; h++) {
				quantize_kv_row(st.t, vals + h * hd, want.data(), hd);
				CHECK(std::memcmp(pool + kv_pool_row_offset(phys, h, off, Hkv, st.rb), want.data(), st.rb) == 0,
				      "quantized KV row == CPU codec of the packed values");
			}
		}
		std::printf("    fused prep+commit %-16s bit-exact vs prep + commit\n", f.name);
		for (id<MTLBuffer> b : {bq1, bq2, br1, br2, bqc, brc, bk1, bk2, bv1, bv2, bkc, bvc, bkr1, bvr1, bkr2, bvr2})
			[b release];
	}
	[btab release];
	[p_prep release];
	[p_comm release];
	[p_fuse release];
	std::printf("  [PASS] ink2_copy_bank and decode-fused ink2_qkrv_kv_commit (F16 / Q8_0 / Q4_0) are bit-exact\n");
}

void test_situ_registry_contract(id<MTLDevice> dev, id<MTLLibrary> lib)
{
	MetalQuantRegistry reg;
	CHECK(reg.init_pipelines(dev, lib) == 0, "registry pipelines initialize");
	const WeightFormat others[] = {WeightFormat::MlxAffine, WeightFormat::Fp8Block2D,
				       WeightFormat::Exl3, WeightFormat::Unknown};
	for (WeightFormat f : others) {
		MetalExpertWeight w;
		w.format = f;
		w.n_experts = 1u;
		CHECK(reg.encode_moe_gate_up_situ(nil, nil, w, nil, nil, nil, 1u, 1u, 64u, 32u, 0u, 1u,
						  4.0f, 25.0f) == -ENOTSUP,
		      "SiTU is -ENOTSUP for formats without the entry");
		CHECK(reg.encode_moe_grouped_gate_up_situ(nil, nil, w, nil, nil, nil, nil, 64u, 32u, 0u,
							  4.0f, 25.0f, MatmulPath::Wmma) == -ENOTSUP,
		      "grouped SiTU is -ENOTSUP for formats without the entry");
		const MetalQuantOps *ops = reg.find_ops(f);
		CHECK(ops == nullptr || ops->encode_moe_gate_up_situ == nullptr,
		      "only the GGML handler offers SiTU");
		CHECK(ops == nullptr || ops->encode_moe_grouped_gate_up_situ == nullptr,
		      "only the GGML handler offers grouped SiTU");
	}
	const MetalQuantOps *ggml = reg.find_ops(WeightFormat::GgmlBlock);
	CHECK(ggml != nullptr && ggml->encode_moe_gate_up_situ != nullptr, "GGML handler offers SiTU");
	CHECK(ggml->encode_moe_grouped_gate_up_situ != nullptr, "GGML handler offers grouped SiTU");

	/* Invalid GGML arguments are -EINVAL, not a dispatch. */
	Synth synth(5u);
	HostGgml gu;
	gu.init(GgmlType::NVFP4, 128u, 128u, 2u, synth);
	MetalExpertWeight w = gu.to_experts(dev, 0u, 2u);
	id<MTLBuffer> buf = alloc(dev, 4096u);
	@autoreleasepool {
		id<MTLCommandQueue> q = [dev newCommandQueue];
		id<MTLCommandBuffer> cb = [q commandBuffer];
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		CHECK(reg.encode_moe_gate_up_situ(enc, buf, w, buf, buf, buf, 1u, 1u, 128u, 64u, 0u, 2u,
						  0.0f, 25.0f) == -EINVAL, "zero gate softcap is rejected");
		CHECK(reg.encode_moe_gate_up_situ(enc, buf, w, buf, buf, buf, 1u, 1u, 96u, 64u, 0u, 2u,
						  4.0f, 25.0f) == -EINVAL, "d_model mismatch is rejected");
		CHECK(reg.encode_moe_gate_up_situ(enc, buf, w, buf, buf, buf, 1u, 1u, 128u, 65u, 0u, 2u,
						  4.0f, 25.0f) == -EINVAL, "d_ff larger than half the rows is rejected");
		CHECK(reg.encode_moe_gate_up_situ(enc, buf, w, buf, buf, buf, 1u, 1u, 128u, 64u, 0u, 3u,
						  4.0f, 25.0f) == -EINVAL, "expert range beyond the stack is rejected");
		id<MTLBuffer> small = alloc(dev, 4u); /* scale buffer holds one expert, two are needed */
		CHECK(reg.encode_moe_gate_up_situ(enc, buf, w, small, buf, buf, 1u, 1u, 128u, 64u, 0u, 2u,
						  4.0f, 25.0f) == -EINVAL, "short scale buffer is rejected");
		CHECK(reg.encode_moe_grouped_gate_up_situ(enc, buf, w, buf, buf, buf, buf, 128u, 64u, 0u,
							  4.0f, 25.0f, MatmulPath::Scalar) == -ENOTSUP,
		      "grouped SiTU rejects Scalar path");
		CHECK(reg.encode_moe_grouped_gate_up_situ(enc, buf, w, buf, buf, buf, buf, 128u, 64u, 0u,
							  0.0f, 25.0f, MatmulPath::Wmma) == -EINVAL,
		      "grouped SiTU zero gate softcap is rejected");
		CHECK(reg.encode_moe_grouped_gate_up_situ(enc, buf, w, buf, buf, buf, buf, 96u, 64u, 0u,
							  4.0f, 25.0f, MatmulPath::Wmma) == -EINVAL,
		      "grouped SiTU d_model mismatch is rejected");
		CHECK(reg.encode_moe_grouped_gate_up_situ(enc, buf, w, buf, buf, buf, buf, 128u, 65u, 0u,
							  4.0f, 25.0f, MatmulPath::Wmma) == -EINVAL,
		      "grouped SiTU d_ff larger than half the rows is rejected");
		CHECK(reg.encode_moe_grouped_gate_up_situ(enc, buf, w, small, buf, buf, buf, 128u, 64u, 1u,
							  4.0f, 25.0f, MatmulPath::Wmma) == -EINVAL,
		      "grouped SiTU short scale buffer is rejected");
		[small release];
		[enc endEncoding];
		[q release];
	}
	[buf release];
	w.release();
	std::printf("  [PASS] SiTU registry contract (-ENOTSUP outside GGML, -EINVAL on bad arguments)\n");
}

/* ------------------------------------------------------------------------ */
/* Attention and KV ring kernels vs a double-precision reference            */
/* ------------------------------------------------------------------------ */

struct AttnCase {
	const char *name;
	uint32_t n, pos, H, Hkv, hd, R, window, ring_blocks, rel_extent;
	uint32_t committed; /* 1: the token itself is already in the cache (fused decode commit), cache_end = pos + 1 */
};

/* Host mirror of the kernels' paged addressing: a sliding visit rings over its slot's blocks, a full one uses a table row. */
struct PagedView {
	uint32_t              ring_blocks = 0u;
	uint32_t              ring_base   = 0u;
	std::vector<uint32_t> table;
	uint32_t phys(uint32_t p) const
	{
		const uint32_t lb = p >> 4;
		return ring_blocks != 0u ? ring_base + lb % ring_blocks : table[lb];
	}
};

/* Largest |gpu - reference| of ink2_attention for one geometry, key split and cache row formats. */
double attention_diff(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLComputePipelineState> pso,
		      const AttnCase &c, uint32_t split, KvCacheType kt, KvCacheType vt, bool *ran)
{
	std::mt19937 rng(1234u + c.pos);
	const uint32_t kvd = c.Hkv * c.hd;
	const uint32_t krb = static_cast<uint32_t>(kv_row_bytes(kt, c.hd));
	const uint32_t vrb = static_cast<uint32_t>(kv_row_bytes(vt, c.hd));
	const uint32_t cache_end = c.pos + c.committed;
	const uint32_t total = c.pos + c.n;
	const std::vector<float> q = random_floats(rng, static_cast<size_t>(c.n) * c.H * c.hd, 1.0f);
	const std::vector<float> rel = random_floats(rng, static_cast<size_t>(c.n) * c.H * c.R, 1.0f);
	const std::vector<float> sink = random_floats(rng, static_cast<size_t>(c.n) * c.H, 2.0f);
	const std::vector<float> gate = random_floats(rng, static_cast<size_t>(c.n) * c.H * c.hd, 2.0f);
	const std::vector<float> bias = random_floats(rng, static_cast<size_t>(c.rel_extent) * c.R, 0.5f);
	const std::vector<float> kf = random_floats(rng, static_cast<size_t>(total) * kvd, 1.0f);
	const std::vector<float> vf = random_floats(rng, static_cast<size_t>(total) * kvd, 1.0f);

	PagedView view;
	view.ring_blocks = c.ring_blocks;
	uint32_t pool_blocks = 0u;
	std::vector<uint32_t> tables;
	if (c.ring_blocks != 0u) {
		view.ring_base = c.ring_blocks; /* slot 1 of 2 */
		pool_blocks    = 2u * c.ring_blocks;
		tables.assign(2u, 0u);
	} else {
		const uint32_t nblk = (total + 15u) / 16u + 1u;
		pool_blocks = nblk;
		view.table.resize(nblk);
		for (uint32_t b = 0u; b < nblk; b++)
			view.table[b] = nblk - 1u - b; /* reversed: no block maps to itself */
		tables.assign(2u * nblk, kInvalidKvBlock); /* slot 0's row stays invalid; the kernel gets slot 1's */
		std::copy(view.table.begin(), view.table.end(), tables.begin() + nblk);
	}
	const uint32_t table_off = c.ring_blocks != 0u ? 0u : static_cast<uint32_t>(view.table.size() * sizeof(uint32_t));
	std::vector<uint8_t> kpool(static_cast<size_t>(pool_blocks) * c.Hkv * 16u * krb, 0xA5u);
	std::vector<uint8_t> vpool(static_cast<size_t>(pool_blocks) * c.Hkv * 16u * vrb, 0xA5u);
	std::vector<uint8_t> kstage(static_cast<size_t>(c.n) * c.Hkv * krb, 0u);
	std::vector<uint8_t> vstage(static_cast<size_t>(c.n) * c.Hkv * vrb, 0u);

	auto row_k = [&](uint32_t j, uint32_t g) -> uint8_t * {
		if (j >= cache_end)
			return &kstage[(static_cast<size_t>(j - c.pos) * c.Hkv + g) * krb];
		return &kpool[kv_pool_row_offset(view.phys(j), g, j & 15u, c.Hkv, krb)];
	};
	auto row_v = [&](uint32_t j, uint32_t g) -> uint8_t * {
		if (j >= cache_end)
			return &vstage[(static_cast<size_t>(j - c.pos) * c.Hkv + g) * vrb];
		return &vpool[kv_pool_row_offset(view.phys(j), g, j & 15u, c.Hkv, vrb)];
	};
	for (uint32_t j = 0u; j < total; j++) { /* increasing positions: the newest writer of a ring row wins */
		for (uint32_t g = 0u; g < c.Hkv; g++) {
			quantize_kv_row(kt, &kf[(static_cast<size_t>(j) * c.Hkv + g) * c.hd], row_k(j, g), c.hd);
			quantize_kv_row(vt, &vf[(static_cast<size_t>(j) * c.Hkv + g) * c.hd], row_v(j, g), c.hd);
		}
	}

	id<MTLBuffer> bq = upload_vec(dev, q), brel = upload_vec(dev, rel), bsink = upload_vec(dev, sink);
	id<MTLBuffer> bgate = upload_vec(dev, gate), bbias = upload_vec(dev, bias);
	id<MTLBuffer> bks = upload_vec(dev, kstage), bvs = upload_vec(dev, vstage);
	id<MTLBuffer> bkp = upload_vec(dev, kpool), bvp = upload_vec(dev, vpool);
	id<MTLBuffer> btab = upload_vec(dev, tables);
	id<MTLBuffer> bout = alloc(dev, static_cast<size_t>(c.n) * c.H * c.hd * sizeof(float));

	Ink2AttnParams ap{};
	ap.n = c.n;
	ap.pos = c.pos;
	ap.H = c.H;
	ap.Hkv = c.Hkv;
	ap.hd = c.hd;
	ap.R = c.R;
	ap.window = c.window;
	ap.cache_end = cache_end;
	ap.rel_extent = c.rel_extent;
	ap.scale = 1.0f / std::sqrt(static_cast<float>(c.hd));
	ap.split = split;
	ap.kv_type_k = static_cast<uint32_t>(kt);
	ap.kv_type_v = static_cast<uint32_t>(vt);
	ap.k_row_bytes = krb;
	ap.v_row_bytes = vrb;
	ap.ring_blocks = c.ring_blocks;
	ap.ring_base = view.ring_base;
	*ran = run_gpu(queue, [&](id<MTLComputeCommandEncoder> enc) {
		[enc setComputePipelineState:pso];
		id<MTLBuffer> bufs[] = {bq, brel, bsink, bgate, bks, bvs, bkp, bvp, bbias, bout};
		for (NSUInteger i = 0u; i < 10u; i++)
			[enc setBuffer:bufs[i] offset:0 atIndex:i];
		[enc setBytes:&ap length:sizeof(ap) atIndex:10];
		[enc setBuffer:btab offset:table_off atIndex:11];
		const uint32_t pairs_per_tg = 8u / split;
		[enc dispatchThreadgroups:MTLSizeMake((c.n * c.H + pairs_per_tg - 1u) / pairs_per_tg, 1u, 1u)
		    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
		return 0;
	});

	std::vector<float> want(static_cast<size_t>(c.n) * c.H * c.hd);
	for (uint32_t t = 0u; t < c.n; t++) {
		for (uint32_t h = 0u; h < c.H; h++) {
			const uint32_t pa = c.pos + t;
			const uint32_t j0 = (c.window > 0u && pa + 1u > c.window) ? pa + 1u - c.window : 0u;
			const uint32_t g = h / (c.H / c.Hkv);
			const size_t th = static_cast<size_t>(t) * c.H + h;
			std::vector<double> s;
			for (uint32_t j = j0; j <= pa; j++) {
				double sc = static_cast<double>(dot_kv_row(kt, row_k(j, g), &q[th * c.hd], c.hd)) *
					    static_cast<double>(ap.scale);
				const uint32_t dist = pa - j;
				if (dist < c.rel_extent)
					for (uint32_t r = 0u; r < c.R; r++)
						sc += static_cast<double>(bias[static_cast<size_t>(dist) * c.R + r]) *
						      static_cast<double>(rel[th * c.R + r]);
				s.push_back(sc);
			}
			double m = sink[th];
			for (double v : s)
				m = std::max(m, v);
			double denom = std::exp(static_cast<double>(sink[th]) - m);
			std::vector<float> acc(c.hd, 0.0f);
			for (size_t i = 0u; i < s.size(); i++) {
				const double w = std::exp(s[i] - m);
				denom += w;
				axpy_kv_row(vt, row_v(j0 + static_cast<uint32_t>(i), g), static_cast<float>(w), acc.data(), c.hd);
			}
			for (uint32_t d = 0u; d < c.hd; d++) {
				const double gt = gate[th * c.hd + d];
				want[th * c.hd + d] = static_cast<float>(acc[d] / denom / (1.0 + std::exp(-gt)));
			}
		}
	}
	const Diff d = diff_of(read_floats(bout, want.size()), want);
	for (id<MTLBuffer> b : {bq, brel, bsink, bgate, bbias, bks, bvs, bkp, bvp, btab, bout})
		[b release];
	return d.max_abs;
}

void test_attention_kernels(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib)
{
	id<MTLFunction> fn = [lib newFunctionWithName:@"ink2_attention"];
	CHECK(fn != nil, "ink2_attention is in the library");
	NSError *err = nil;
	id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
	[fn release];
	CHECK(pso != nil, "ink2_attention pipeline");

	/* Geometry of the real checkpoint (hd 128, 16 relative channels, 3 query heads per KV head), an
	 * odd head size with a scalar relative-bias tail, and the widest supported head. Cases cross
	 * 32-key blocks, the window edge, ring wrap-around, the chunk / cache boundary, table-addressed
	 * (reversed block table) full attention and the decode that already committed its own key. */
	const AttnCase cases[] = {
		{"decode, table-addressed full attention, 201 keys", 1u, 200u, 6u, 2u, 128u, 16u, 0u, 0u, 150u, 1u},
		{"decode, window 100 on an 8-block ring past a wrap", 1u, 300u, 6u, 2u, 128u, 16u, 100u, 8u, 1024u, 1u},
		{"chunk of 40 across cache and chunk keys, 5-block ring", 40u, 75u, 6u, 2u, 128u, 16u, 64u, 5u, 48u, 0u},
		{"hd 20, R 3, 3 tokens, table-addressed", 3u, 90u, 4u, 2u, 20u, 3u, 0u, 0u, 60u, 0u},
		{"hd 256, R 64, window 50, 5-block ring", 2u, 70u, 2u, 1u, 256u, 64u, 50u, 5u, 40u, 0u},
	};
	struct Fmt {
		const char *name;
		KvCacheType k, v;
	};
	const Fmt fmts[] = {{"F16", KvCacheType::F16, KvCacheType::F16},
			    {"Q8_0", KvCacheType::Q8_0, KvCacheType::Q8_0},
			    {"Q4_0", KvCacheType::Q4_0, KvCacheType::Q4_0},
			    {"K Q4_0 / V F16", KvCacheType::Q4_0, KvCacheType::F16}};
	double worst = 0.0;
	for (const AttnCase &c : cases) {
		for (const Fmt &f : fmts) {
			if (c.hd % 32u != 0u && f.k != KvCacheType::F16)
				continue; /* quantized rows need whole groups of 32 */
			if (c.hd % 32u != 0u && f.v != KvCacheType::F16)
				continue;
			double case_worst = 0.0;
			for (uint32_t split : {1u, 2u, 4u, 8u}) {
				bool ran = false;
				const double d = attention_diff(dev, queue, pso, c, split, f.k, f.v, &ran);
				CHECK(ran, "attention kernel executes");
				case_worst = std::max(case_worst, d);
			}
			std::printf("    attention %-52s %-15s max |gpu - ref| over splits 1/2/4/8 = %.3e\n", c.name,
				    f.name, case_worst);
			CHECK(case_worst < 5e-5, "ink2_attention matches the reference for every key split and KV format");
			worst = std::max(worst, case_worst);
		}
	}
	[pso release];

	/*
	 * ink2_kv_commit: the newest token wins every ring row of a sliding visit, a table-addressed visit
	 * keeps every token, and rows beyond the chunk stay untouched.
	 */
	id<MTLFunction> cfn = [lib newFunctionWithName:@"ink2_kv_commit"];
	CHECK(cfn != nil, "ink2_kv_commit is in the library");
	id<MTLComputePipelineState> cpso = [dev newComputePipelineStateWithFunction:cfn error:&err];
	[cfn release];
	CHECK(cpso != nil, "ink2_kv_commit pipeline");
	struct CommitCase {
		uint32_t n, pos, ring_blocks;
	};
	const CommitCase ccases[] = {{50u, 30u, 2u}, {5u, 14u, 2u}, {32u, 0u, 2u}, {40u, 8u, 0u}};
	const Fmt cfmts[] = {{"F16", KvCacheType::F16, KvCacheType::F16},
			     {"K Q8_0 / V Q4_0", KvCacheType::Q8_0, KvCacheType::Q4_0},
			     {"K Q4_0 / V Q8_0", KvCacheType::Q4_0, KvCacheType::Q8_0}};
	const uint32_t Hkv = 2u, hd = 32u;
	for (const CommitCase &cc : ccases) {
		for (const Fmt &f : cfmts) {
			const uint32_t krb = static_cast<uint32_t>(kv_row_bytes(f.k, hd));
			const uint32_t vrb = static_cast<uint32_t>(kv_row_bytes(f.v, hd));
			std::mt19937 rng(77u + cc.n);
			std::uniform_int_distribution<int> byte(0, 255);
			std::vector<uint8_t> kc(static_cast<size_t>(cc.n) * Hkv * krb), vc(static_cast<size_t>(cc.n) * Hkv * vrb);
			for (uint8_t &b : kc)
				b = static_cast<uint8_t>(byte(rng));
			for (uint8_t &b : vc)
				b = static_cast<uint8_t>(byte(rng));
			PagedView view;
			view.ring_blocks = cc.ring_blocks;
			uint32_t pool_blocks;
			if (cc.ring_blocks != 0u) {
				view.ring_base = cc.ring_blocks;
				pool_blocks    = 2u * cc.ring_blocks;
			} else {
				pool_blocks = (cc.pos + cc.n + 15u) / 16u + 1u;
				view.table.resize(pool_blocks);
				for (uint32_t b = 0u; b < pool_blocks; b++)
					view.table[b] = (b * 3u + 1u) % pool_blocks; /* a permutation: pool_blocks is coprime to 3 */
			}
			const std::vector<uint8_t> kinit(static_cast<size_t>(pool_blocks) * Hkv * 16u * krb, 0x7Bu);
			const std::vector<uint8_t> vinit(static_cast<size_t>(pool_blocks) * Hkv * 16u * vrb, 0x7Bu);
			std::vector<uint32_t> tab = view.table.empty() ? std::vector<uint32_t>(1u, 0u) : view.table;
			id<MTLBuffer> bkc = upload_vec(dev, kc), bvc = upload_vec(dev, vc);
			id<MTLBuffer> bkr = upload_vec(dev, kinit), bvr = upload_vec(dev, vinit);
			id<MTLBuffer> btab = upload_vec(dev, tab);
			const uint32_t keep = cc.ring_blocks != 0u ? cc.ring_blocks * 16u : cc.n;
			Ink2CommitParams cp{};
			cp.pos = cc.pos;
			cp.Hkv = Hkv;
			cp.k_row_bytes = krb;
			cp.v_row_bytes = vrb;
			cp.ring_blocks = cc.ring_blocks;
			cp.ring_base = view.ring_base;
			cp.t0 = cc.n > keep ? cc.n - keep : 0u;
			cp.n_write = cc.n - cp.t0;
			const bool ok = run_gpu(queue, [&](id<MTLComputeCommandEncoder> enc) {
				[enc setComputePipelineState:cpso];
				[enc setBuffer:bkc offset:0 atIndex:0];
				[enc setBuffer:bvc offset:0 atIndex:1];
				[enc setBuffer:bkr offset:0 atIndex:2];
				[enc setBuffer:bvr offset:0 atIndex:3];
				[enc setBuffer:btab offset:0 atIndex:4];
				[enc setBytes:&cp length:sizeof(cp) atIndex:5];
				[enc dispatchThreads:MTLSizeMake(cp.n_write * Hkv * (std::max(krb, vrb) / 2u), 1u, 1u)
				    threadsPerThreadgroup:MTLSizeMake(8u, 1u, 1u)];
				return 0;
			});
			CHECK(ok, "kv commit executes");
			std::vector<uint8_t> want_k = kinit, want_v = vinit;
			for (uint32_t t = cp.t0; t < cc.n; t++) {
				const uint32_t p = cc.pos + t;
				for (uint32_t g = 0u; g < Hkv; g++) {
					std::memcpy(&want_k[kv_pool_row_offset(view.phys(p), g, p & 15u, Hkv, krb)],
						    &kc[(static_cast<size_t>(t) * Hkv + g) * krb], krb);
					std::memcpy(&want_v[kv_pool_row_offset(view.phys(p), g, p & 15u, Hkv, vrb)],
						    &vc[(static_cast<size_t>(t) * Hkv + g) * vrb], vrb);
				}
			}
			CHECK(std::memcmp([bkr contents], want_k.data(), want_k.size()) == 0 &&
			      std::memcmp([bvr contents], want_v.data(), want_v.size()) == 0,
			      "pool rows hold the newest chunk tokens and nothing else");
			for (id<MTLBuffer> b : {bkc, bvc, bkr, bvr, btab})
				[b release];
		}
	}
	[cpso release];
	std::printf("  [PASS] ink2_attention (F16 / Q8_0 / Q4_0, paged ring + table, split 1/2/4/8, worst %.3e) "
		    "and ink2_kv_commit paged semantics\n", worst);
}

/* ------------------------------------------------------------------------ */
/* Backend vs CPU oracle on the synthetic checkpoint                        */
/* ------------------------------------------------------------------------ */

const std::vector<int32_t> kSeq = {3, 17, 5, 29, 11, 2, 38, 7, 21, 13, 34, 9, 1};

struct Loaded {
	std::unique_ptr<ModelStore>      store;
	ModelConfig                      cfg;
	std::unique_ptr<ComputeBackend>  cpu;
	std::unique_ptr<ComputeBackend>  gpu;
};

std::string tmp_path(const char *tag)
{
	return "/tmp/cinder_inkling2_metal_" + std::string(tag) + "_" + std::to_string(getpid()) + ".gguf";
}

int load_one(const ModelStore &store, const ModelConfig &cfg, ComputeBackend &be, uint32_t slots)
{
	int rc = be.load_model(store, cfg, 0u, cfg.n_layers, true, true);
	if (rc != 0)
		return rc;
	KvPoolConfig kv{};
	kv.max_seq_len = 64u;
	kv.max_slots   = slots;
	return be.alloc_state_paged(kv);
}

int load_pair(const std::string &path, Loaded &m, MatmulPath path_mode, uint32_t slots = 3u)
{
	std::string err;
	int rc = open_model_store(path, m.store, &err);
	if (rc != 0)
		return rc;
	rc = m.store->parse_model_config(m.cfg, &err);
	if (rc != 0)
		return rc;
	m.cpu = create_inkling2_cpu_backend();
	m.gpu = create_inkling2_metal_backend(nullptr);
	if (!m.gpu)
		return -ENODEV;
	rc = m.gpu->set_matmul_path(path_mode);
	if (rc != 0)
		return rc;
	rc = load_one(*m.store, m.cfg, *m.cpu, slots);
	if (rc != 0)
		return rc;
	return load_one(*m.store, m.cfg, *m.gpu, slots);
}

/* Logits of the last token after feeding ids[from, to) as one chunk. */
int step(ComputeBackend &be, uint32_t n_layers, uint32_t vocab, const std::vector<int32_t> &ids,
	 uint32_t from, uint32_t to, uint32_t slot, std::vector<float> &logits)
{
	int rc = be.embed_tokens(ids.data() + from, to - from);
	if (rc == 0)
		rc = be.run_layer_range_slot(0u, n_layers, slot, from, to - from);
	logits.assign(vocab, 0.0f);
	if (rc == 0)
		rc = be.final_norm_and_lm_head(to - from, true, logits.data());
	return rc;
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	float m = 0.0f;
	for (size_t i = 0u; i < a.size() && i < b.size(); i++)
		m = std::max(m, std::fabs(a[i] - b[i]));
	return a.size() == b.size() ? m : INFINITY;
}

/*
 * Seeds for the Metal-vs-CPU comparisons. The Scalar path is FP32 end to end and must agree with the
 * oracle on every seed (seeds 1-24 at kParityRmsEps all stay within 1.7e-3). The half-precision
 * matrix-core paths are different: top-k expert selection is discontinuous, so on a random checkpoint a
 * router score can land within their rounding noise of the selection cut and the two implementations
 * pick different experts and diverge by O(1) (2 of seeds 1-24 do on the Auto path; a 1e-4 relative
 * change to one weight of the CPU oracle itself does it on about one seed in twelve). A defect in a
 * kernel diverges on every seed, so those comparisons pass when at least kMatrixCoreMinAgree of the
 * kSeeds agree.
 */
constexpr uint32_t kSeeds[]  = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u};
constexpr size_t   kNumSeeds = sizeof(kSeeds) / sizeof(kSeeds[0]);
constexpr size_t   kMatrixCoreMinAgree = 5u;

constexpr float kExactTol      = 5e-3f; /* Scalar path vs the FP32 CPU oracle; logits are softcapped to +-3 */
constexpr float kMatrixCoreTol = 0.25f; /* matrix-core paths use half-precision operands */

/*
 * The checkpoints of the parity tests use an RMS-norm epsilon far from the 1e-6 depth-mix epsilon,
 * so a norm that took the wrong one of the two diverges from the oracle by far more than the tolerance.
 */
constexpr float kParityRmsEps = 1e-2f;

std::string write_parity_model(const std::string &path, uint32_t seed)
{
	return write_model(path, seed, false, kPasses, false, kParityRmsEps);
}

double cosine(const std::vector<float> &a, const std::vector<float> &b)
{
	double dot = 0.0, na = 0.0, nb = 0.0;
	for (size_t i = 0u; i < a.size() && i < b.size(); i++) {
		dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
		na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
		nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
	}
	return (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
}

#define RC(expr)                                                                                   \
	do {                                                                                       \
		if ((expr) != 0)                                                                   \
			return false;                                                              \
	} while (0)

struct Parity {
	float spread         = 0.0f; /* CPU logit range at the last position: non-degeneracy guard */
	float decode         = 0.0f; /* token-by-token decode vs CPU, worst over all 13 positions */
	float chunked        = 0.0f; /* chunked prefill {3, 6, 4} vs CPU (last-token logits) */
	float chunked_decode = 0.0f; /* the same chunked prefill vs Metal token-by-token decode */
	float single         = 0.0f; /* one 13-token chunk after reset_slot vs CPU */
	float batched        = 0.0f; /* two-slot batched decode at positions 6 and 3 vs CPU */
	float resumed        = 0.0f; /* both slots continued by one token after the batch vs CPU */

	float worst() const
	{
		return std::max({decode, chunked, chunked_decode, single, batched, resumed});
	}
};

bool run_parity(uint32_t seed, Parity &r)
{
	const std::string p = tmp_path("parity");
	if (write_parity_model(p, seed).empty())
		return false;
	Loaded m;
	const int lrc = load_pair(p, m, MatmulPath::Scalar);
	unlink(p.c_str());
	if (lrc != 0)
		return false;
	const uint32_t T = static_cast<uint32_t>(kSeq.size());

	std::vector<float> want, got, cpu_last, tok_last, chunk;
	for (uint32_t t = 0u; t < T; t++) {
		RC(step(*m.cpu, kLayers, kVocab, kSeq, t, t + 1u, 0u, want));
		RC(step(*m.gpu, kLayers, kVocab, kSeq, t, t + 1u, 0u, got));
		r.decode = std::max(r.decode, max_abs_diff(got, want));
	}
	cpu_last = want;
	tok_last = got;
	const auto [lo, hi] = std::minmax_element(cpu_last.begin(), cpu_last.end());
	r.spread = *hi - *lo;

	/* Chunks larger than the 4-row sliding ring: the chunk attends itself, then the ring keeps its tail. */
	const uint32_t cuts[] = {0u, 3u, 9u, T};
	for (size_t i = 0u; i + 1u < 4u; i++)
		RC(step(*m.gpu, kLayers, kVocab, kSeq, cuts[i], cuts[i + 1u], 1u, chunk));
	r.chunked        = max_abs_diff(chunk, cpu_last);
	r.chunked_decode = max_abs_diff(chunk, tok_last);

	/* One chunk covering the whole sequence (n = 13 > window 4); reset_slot must give a clean slot. */
	m.gpu->reset_slot(1u);
	RC(step(*m.gpu, kLayers, kVocab, kSeq, 0u, T, 1u, chunk));
	r.single = max_abs_diff(chunk, cpu_last);

	/* Batched decode at different positions per slot. */
	const std::vector<int32_t> other = {8, 8, 30, 4, 19};
	m.gpu->reset_slot(0u);
	m.gpu->reset_slot(2u);
	m.cpu->reset_slot(0u);
	m.cpu->reset_slot(2u);
	std::vector<float> scratch;
	for (uint32_t t = 0u; t < 6u; t++)
		RC(step(*m.gpu, kLayers, kVocab, kSeq, t, t + 1u, 0u, scratch));
	for (uint32_t t = 0u; t < 3u; t++)
		RC(step(*m.gpu, kLayers, kVocab, other, t, t + 1u, 2u, scratch));
	const int32_t pair[2] = {kSeq[6], other[3]};
	const BatchItem items[2] = {{0u, 6u}, {2u, 3u}};
	std::vector<float> both(2u * kVocab);
	RC(m.gpu->embed_tokens(pair, 2u));
	RC(m.gpu->run_layer_range_batched(0u, kLayers, items, 2u));
	RC(m.gpu->final_norm_and_lm_head(2u, false, both.data()));

	std::vector<float> want0, want2;
	for (uint32_t t = 0u; t < 7u; t++)
		RC(step(*m.cpu, kLayers, kVocab, kSeq, t, t + 1u, 0u, want0));
	for (uint32_t t = 0u; t < 4u; t++)
		RC(step(*m.cpu, kLayers, kVocab, other, t, t + 1u, 2u, want2));
	r.batched = std::max(
		max_abs_diff(std::vector<float>(both.begin(), both.begin() + kVocab), want0),
		max_abs_diff(std::vector<float>(both.begin() + kVocab, both.end()), want2));

	/* The batched decode left both slots usable: continue each by one token. */
	std::vector<float> next0, next2, cnext0, cnext2;
	RC(step(*m.gpu, kLayers, kVocab, kSeq, 7u, 8u, 0u, next0));
	RC(step(*m.gpu, kLayers, kVocab, other, 4u, 5u, 2u, next2));
	RC(step(*m.cpu, kLayers, kVocab, kSeq, 7u, 8u, 0u, cnext0));
	RC(step(*m.cpu, kLayers, kVocab, other, 4u, 5u, 2u, cnext2));
	r.resumed = std::max(max_abs_diff(next0, cnext0), max_abs_diff(next2, cnext2));
	RC(m.gpu->sync());
	return true;
}

void test_scalar_parity()
{
	size_t agree = 0u;
	float  worst_agreeing = 0.0f;
	for (uint32_t seed : kSeeds) {
		Parity r;
		CHECK(run_parity(seed, r), "CPU and Metal backends run the synthetic checkpoint");
		CHECK(r.spread > 0.5f, "synthetic logits must be non-degenerate");
		std::printf("    seed %u: decode %.2e, chunked %.2e (vs decode %.2e), single chunk %.2e, "
			    "batched %.2e, resumed %.2e\n",
			    seed, static_cast<double>(r.decode), static_cast<double>(r.chunked),
			    static_cast<double>(r.chunked_decode), static_cast<double>(r.single),
			    static_cast<double>(r.batched), static_cast<double>(r.resumed));
		if (r.worst() <= kExactTol) {
			agree++;
			worst_agreeing = std::max(worst_agreeing, r.worst());
		}
	}
	std::printf("    %zu of %zu seeds agree within %.0e (largest agreeing difference %.3e)\n", agree,
		    kNumSeeds, static_cast<double>(kExactTol), static_cast<double>(worst_agreeing));
	CHECK(agree == kNumSeeds, "Metal Scalar path matches the CPU oracle on every seed");
	std::printf("  [PASS] Metal Inkling 2 decode, chunked prefill, reset_slot and batched decode == CPU oracle\n");
}

bool run_matrix_core(uint32_t seed, MatmulPath path, float &diff, double &cos, const char **active)
{
	const std::string p = tmp_path("mcore");
	if (write_parity_model(p, seed).empty())
		return false;
	Loaded m;
	const int lrc = load_pair(p, m, path);
	unlink(p.c_str());
	if (lrc != 0)
		return false;
	*active = matmul_path_name(m.gpu->active_matmul_path());

	/* A 12-token prefill exercises grouped SiTU MoE (>= kMoeGroupMinTokens = 8) on Wmma/Mpp/Auto. */
	const uint32_t T = 12u;
	std::vector<float> want, got;
	RC(step(*m.cpu, kLayers, kVocab, kSeq, 0u, T, 0u, want));
	RC(step(*m.gpu, kLayers, kVocab, kSeq, 0u, T, 0u, got));
	RC(m.gpu->sync());
	diff = max_abs_diff(got, want);
	cos  = cosine(got, want);
	return true;
}

void test_matrix_core_paths()
{
	const MatmulPath paths[] = {MatmulPath::Scalar, MatmulPath::Wmma, MatmulPath::Mpp, MatmulPath::Auto};
	for (MatmulPath path : paths) {
		if (path == MatmulPath::Mpp) {
			auto probe = create_inkling2_metal_backend(nullptr);
			CHECK(probe != nullptr, "create the Metal backend");
			if (probe->set_matmul_path(MatmulPath::Mpp) != 0) {
				std::printf("    mpp: Metal 4 matrix operations unavailable on this device; skipped\n");
				continue;
			}
		}
		size_t agree = 0u;
		float  worst_agreeing = 0.0f;
		double min_cos = 1.0;
		const char *active = "";
		const float tol = (path == MatmulPath::Scalar) ? kExactTol : kMatrixCoreTol;
		const size_t min_agree = (path == MatmulPath::Scalar) ? kNumSeeds : kMatrixCoreMinAgree;
		for (uint32_t seed : kSeeds) {
			float diff = 0.0f;
			double cos = 0.0;
			CHECK(run_matrix_core(seed, path, diff, cos, &active), "prefill n=12 runs");
			CHECK(std::isfinite(diff) && cos > 0.5, "prefill logits are finite and correlated with the CPU oracle");
			min_cos = std::min(min_cos, cos);
			if (diff <= tol) {
				agree++;
				worst_agreeing = std::max(worst_agreeing, diff);
			}
		}
		std::printf("    n=12 --matmul-path %s (runs as %s): %zu of %zu seeds within %.3g of the CPU oracle "
			    "(largest agreeing difference %.3e), lowest cosine %.4f\n",
			    matmul_path_name(path), active, agree, kNumSeeds, static_cast<double>(tol),
			    static_cast<double>(worst_agreeing), min_cos);
		CHECK(agree >= min_agree, "n=12 prefill stays close to the CPU oracle");
	}
	std::printf("  [PASS] Metal Inkling 2 n=12 prefill (Scalar + grouped SiTU MMA/MPP/Auto) == CPU oracle\n");
}

class ScopedSharedBuf {
public:
	ScopedSharedBuf() = default;
	~ScopedSharedBuf()
	{
		if (buf_)
			macrdna_metal_buf_destroy(buf_);
		if (mctx_)
			macrdna_metal_ctx_destroy(mctx_);
	}
	ScopedSharedBuf(const ScopedSharedBuf &) = delete;
	ScopedSharedBuf &operator=(const ScopedSharedBuf &) = delete;

	bool init(size_t min_bytes)
	{
		if (macrdna_metal_ctx_create(&mctx_) != 0 || !mctx_)
			return false;
		const size_t sz = ((std::max<size_t>(min_bytes, MACRDNA_METAL_PAGE_SIZE) +
				    MACRDNA_METAL_PAGE_SIZE - 1u) /
				   MACRDNA_METAL_PAGE_SIZE) * MACRDNA_METAL_PAGE_SIZE;
		void *raw = nullptr;
		if (posix_memalign(&raw, MACRDNA_METAL_PAGE_SIZE, sz) != 0 || !raw)
			return false;
		std::memset(raw, 0, sz);
		auto free_raw = [](void *, void *ptr, size_t) { std::free(ptr); };
		if (macrdna_metal_buf_wrap(mctx_, raw, 0u, sz, MACRDNA_METAL_FLAG_ALLOW_STAGED,
					  free_raw, nullptr, &buf_) != 0 || !buf_) {
			std::free(raw);
			return false;
		}
		return true;
	}

	macrdna_metal_ctx_t *mctx() const { return mctx_; }
	macrdna_metal_buf_t *buf() const { return buf_; }

private:
	macrdna_metal_ctx_t *mctx_ = nullptr;
	macrdna_metal_buf_t *buf_  = nullptr;
};

/* Synthetic Inkling 2 checkpoint with configurable attn_res.block_size (block_size=1 gives n_bank=1). */
std::string write_model_block_size(const std::string &path, uint32_t seed, uint32_t block_size)
{
	Synth s(seed);
	GgufWriter w;
	const std::string a = "inkling2_loop.";
	w.str("general.architecture", "inkling2_loop");
	w.u32(a + "block_count", kLayers);
	w.u32(a + "context_length", 4096u);
	w.u32(a + "embedding_length", kD);
	w.u32(a + "feed_forward_length", kFf);
	w.u32_arr(a + "attention.head_count", std::vector<uint32_t>(kLayers, kH));
	w.u32_arr(a + "attention.head_count_kv", std::vector<uint32_t>(kLayers, kHkv));
	w.f32(a + "attention.layer_norm_rms_epsilon", kParityRmsEps);
	w.u32(a + "expert_count", kExperts);
	w.u32(a + "expert_used_count", kTopK);
	w.u32(a + "attention.key_length", kHd);
	w.u32(a + "attention.value_length", kHd);
	w.u32(a + "attention.key_length_swa", kHd);
	w.u32(a + "attention.value_length_swa", kHd);
	w.u32(a + "loop.count", kPasses);
	w.u32(a + "loop.start", kLoopStart);
	w.u32(a + "loop.end", kLoopEnd);
	w.u32(a + "loop.gate_rank", kRank);
	w.boolean(a + "loop.varying", false);
	w.u32(a + "vocab_size", kVocabPad);
	w.u32(a + "vocab_size_unpadded", kVocab);
	w.u32(a + "expert_feed_forward_length", kFf);
	w.u32(a + "rope.dimension_count", 0u);
	w.u32(a + "attention.sliding_window", kWindow);
	std::vector<bool> pattern;
	for (uint32_t l = 0u; l < kLayers; l++)
		pattern.push_back(is_swa_layer(l));
	w.bool_arr(a + "attention.sliding_window_pattern", pattern);
	w.u32(a + "shortconv.l_cache", kConv);
	w.f32(a + "expert_weights_scale", 8.0f);
	w.f32(a + "activation.situ_beta", 4.0f);
	w.f32(a + "activation.situ_linear_beta", 25.0f);
	w.u32(a + "attn_res.block_size", block_size);
	w.f32(a + "final_logit_softcapping", kSoftcap);
	w.u32(a + "attention.relative_length", kRel);
	w.u32(a + "attention.relative_extent", kExtent);
	w.f32(a + "attention.qk_clip", kQkClip);
	w.f32(a + "attention.relative_clip", kRelClip);
	w.u32(a + "attention.log_scale_floor", kLogFloor);
	w.f32(a + "attention.log_scale_alpha", kAlpha);
	w.str("tokenizer.ggml.model", "gpt2");
	w.str("tokenizer.ggml.pre", "inkling2");
	std::vector<std::string> vocab;
	for (uint32_t i = 0u; i < kVocab; i++)
		vocab.push_back("t" + std::to_string(i));
	w.str_arr("tokenizer.ggml.tokens", vocab);
	w.u32("tokenizer.ggml.eos_token_id", kVocab - 1u);

	const uint32_t qd = kH * kHd, kvd = kHkv * kHd;
	w.tensor("token_embd.weight", {kD, kVocabPad}, kTypeQ8_0, s.q8_0(kD * kVocabPad, 0.01f));
	w.tensor("token_embd_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
	w.tensor("output.weight", {kD, kVocabPad}, kTypeQ8_0, s.q8_0(kD * kVocabPad, 0.004f));
	w.tensor("output_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
	w.tensor("output_res_query.weight", {kD}, kTypeF32, s.f32(kD, 0.5f));
	for (uint32_t l = 0u; l < kLayers; l++) {
		const std::string b = "blk." + std::to_string(l) + ".";
		const bool swa = is_swa_layer(l);
		const uint32_t ext = swa ? kWindow : kExtent;
		w.tensor(b + "attn_q.weight", {kD, qd}, kTypeQ8_0, s.q8_0(kD * qd, 0.003f));
		w.tensor(b + "attn_k.weight", {kD, kvd}, kTypeQ8_0, s.q8_0(kD * kvd, 0.003f));
		w.tensor(b + "attn_v.weight", {kD, kvd}, kTypeQ8_0, s.q8_0(kD * kvd, 0.003f));
		w.tensor(b + "attn_output.weight", {qd, kD}, kTypeQ8_0, s.q8_0(qd * kD, 0.003f));
		w.tensor(b + "attn_gate.weight", {kD, qd}, kTypeQ8_0, s.q8_0(kD * qd, 0.003f));
		w.tensor(b + "attn_rel.weight", {kD, kH * kRel}, kTypeQ8_0, s.q8_0(kD * kH * kRel, 0.003f));
		w.tensor(b + "attn_sink_proj.weight", {kD, kH}, kTypeBf16, s.bf16(kD * kH, 0.2f));
		w.tensor(b + "attn_q_clip.weight", {kHd, kH}, kTypeF32, s.f32(kHd * kH, 0.3f, 1.0f));
		w.tensor(b + "attn_rel_clip.weight", {kRel, kH}, kTypeF32, s.f32(kRel * kH, 0.3f, 1.0f));
		w.tensor(b + "attn_rel_bias.weight", {kRel, ext}, kTypeF32, s.f32(kRel * ext, 0.8f));
		w.tensor(b + "attn_k_conv.weight", {kConv, kvd}, kTypeF32, s.f32(kConv * kvd, 0.5f));
		w.tensor(b + "attn_v_conv.weight", {kConv, kvd}, kTypeF32, s.f32(kConv * kvd, 0.5f));
		w.tensor(b + "attn_post_conv.weight", {kConv, kD}, kTypeF32, s.f32(kConv * kD, 0.5f));
		w.tensor(b + "ffn_post_conv.weight", {kConv, kD}, kTypeF32, s.f32(kConv * kD, 0.5f));
		if (swa) {
			w.tensor(b + "attn_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
		} else {
			w.tensor(b + "attn_q_inp_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
			w.tensor(b + "attn_k_inp_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
			w.tensor(b + "attn_v_inp_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
			w.tensor(b + "attn_k_conv_proj.weight", {kD, kConv * kHkv}, kTypeBf16,
				 s.bf16(kD * kConv * kHkv, 0.1f));
			w.tensor(b + "attn_v_conv_proj.weight", {kD, kConv * kHkv}, kTypeBf16,
				 s.bf16(kD * kConv * kHkv, 0.1f));
		}
		if (l > 0u) {
			const uint32_t nq = swa ? 1u : 3u;
			w.tensor(b + "attn_res_query.weight", {kD, nq}, kTypeF32, s.f32(kD * nq, 0.5f));
		}
		w.tensor(b + "ffn_res_query.weight", {kD}, kTypeF32, s.f32(kD, 0.5f));
		w.tensor(b + "ffn_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
		w.tensor(b + "ffn_gate_inp.weight", {kD, kExperts}, kTypeF32, s.f32(kD * kExperts, 0.3f));
		w.tensor(b + "exp_probs_b.bias", {kExperts}, kTypeF32, s.f32(kExperts, 0.2f));
		w.tensor(b + "ffn_gate_up_exps.weight", {kD, 2u * kFf, kExperts}, kTypeQ8_0,
			 s.q8_0(static_cast<size_t>(kD) * 2u * kFf * kExperts, 0.002f));
		w.tensor(b + "ffn_down_exps.weight", {kFf, kD, kExperts}, kTypeQ8_0,
			 s.q8_0(static_cast<size_t>(kFf) * kD * kExperts, 0.002f));
		w.tensor(b + "ffn_gate_up_exps.scale", {kExperts}, kTypeF32, s.f32(kExperts, 0.3f, 1.0f));
		w.tensor(b + "ffn_down_exps.scale", {kExperts}, kTypeF32, s.f32(kExperts, 0.3f, 1.0f));
		if (l >= kLoopStart && l < kLoopEnd) {
			w.tensor(b + "loop_msg_query.weight", {kD, 4u}, kTypeF32, s.f32(kD * 4u, 0.5f));
			for (const char *c : {"q", "k", "v", "ffn"}) {
				const std::string cb = b + "loop_" + c + "_ctrl_";
				w.tensor(cb + "down.weight", {2u * kD, kRank}, kTypeF32, s.f32(2u * kD * kRank, 0.2f));
				w.tensor(cb + "gain.weight", {kRank, kD}, kTypeF32, s.f32(kRank * kD, 0.3f));
				w.tensor(cb + "forget.weight", {kRank, kD}, kTypeF32, s.f32(kRank * kD, 0.3f));
			}
		}
	}
	return w.write(path) ? path : std::string();
}

int run_expert_split_step(ComputeBackend &primary,
			  ComputeBackend &secondary,
			  const ModelConfig &cfg,
			  uint32_t remote_start,
			  uint32_t remote_end,
			  macrdna_metal_buf_t *shared,
			  const std::vector<int32_t> &ids,
			  uint32_t from,
			  uint32_t to,
			  uint32_t slot,
			  bool wire_f32,
			  std::vector<float> &logits,
			  uint32_t &active_visits_out)
{
	const uint32_t n = to - from;
	const uint32_t n_visits = cfg.inkling2.n_visits(cfg.n_layers);
	const size_t elem_b = wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t io_b   = static_cast<size_t>(n) * cfg.d_model * elem_b;
	const size_t in_off    = 0u;
	const size_t out_off   = ((io_b + 63u) & ~size_t(63u));
	const size_t route_off = ((out_off + io_b + 63u) & ~size_t(63u));

	int rc = primary.embed_tokens(ids.data() + from, n);
	if (rc != 0)
		return rc;
	for (uint32_t v = 0u; v < n_visits; v++) {
		uint32_t remote_active = 0u;
		rc = primary.run_layer_split_moe_begin_slot(
			v, slot, from, n, remote_start, remote_end,
			shared, in_off, route_off, wire_f32, &remote_active);
		if (rc != 0)
			return rc;
		if (remote_active > 0u) {
			active_visits_out++;
			rc = secondary.run_moe_experts_from_shared(
				v, n, shared, in_off, route_off, out_off, wire_f32);
			if (rc != 0)
				return rc;
		}
		rc = primary.run_layer_split_moe_local(v, n);
		if (rc != 0)
			return rc;
		rc = primary.run_layer_split_moe_finish(
			v, n, shared, out_off, remote_active > 0u, wire_f32);
		if (rc != 0)
			return rc;
	}
	logits.assign(cfg.vocab_size, 0.0f);
	return primary.final_norm_and_lm_head(n, true, logits.data());
}

int run_layer_split_step(ComputeBackend &primary,
			 ComputeBackend &secondary,
			 const ModelConfig &cfg,
			 const std::vector<Inkling2VisitSegment> &segs,
			 macrdna_metal_buf_t *shared,
			 const std::vector<int32_t> &ids,
			 uint32_t from,
			 uint32_t to,
			 uint32_t slot,
			 bool wire_f32,
			 std::vector<float> &logits)
{
	const uint32_t n = to - from;
	int rc = primary.embed_tokens(ids.data() + from, n);
	if (rc != 0)
		return rc;
	for (size_t s = 0u; s < segs.size(); s++) {
		ComputeBackend &owner = (segs[s].owner_gpu == 0u) ? primary : secondary;
		if (s > 0u) {
			rc = owner.read_hidden_from_shared(shared, 0u, n, wire_f32);
			if (rc != 0)
				return rc;
		}
		rc = owner.run_layer_range_slot(segs[s].visit_start, segs[s].visit_end,
						slot, from, n);
		if (rc != 0)
			return rc;
		if (s + 1u < segs.size()) {
			rc = owner.write_hidden_to_shared(shared, 0u, n, wire_f32);
			if (rc != 0)
				return rc;
		}
	}
	logits.assign(cfg.vocab_size, 0.0f);
	return secondary.final_norm_and_lm_head(n, true, logits.data());
}

void test_metal_cpu_expert_split_parity()
{
	const std::string p = tmp_path("expsplit");
	CHECK(!write_parity_model(p, 41u).empty(), "write model");
	std::unique_ptr<ModelStore> store;
	ModelConfig cfg;
	std::string err;
	CHECK(open_model_store(p, store, &err) == 0 && store->parse_model_config(cfg, &err) == 0,
	      "open/parse expert-split model");
	unlink(p.c_str());

	ScopedSharedBuf slab;
	CHECK(slab.init(256u * 1024u), "alloc shared slab");

	auto ref_cpu = create_inkling2_cpu_backend();
	CHECK(load_one(*store, cfg, *ref_cpu, 3u) == 0, "load CPU oracle");
	const uint32_t T = static_cast<uint32_t>(kSeq.size());
	const uint32_t cuts[] = {0u, 4u, 9u, T};
	std::vector<float> ref_logits;
	for (size_t i = 0u; i + 1u < 4u; i++)
		CHECK(step(*ref_cpu, kLayers, kVocab, kSeq, cuts[i], cuts[i + 1u], 0u, ref_logits) == 0,
		      "ref chunked");

	/* Both directions (Metal primary + CPU secondary, and CPU primary + Metal secondary), FP32 & FP16 wire. */
	for (bool metal_primary : {true, false}) {
		for (bool wire_f32 : {true, false}) {
			const uint32_t remote_n = 4u;
			auto prim = metal_primary ? create_inkling2_metal_backend(slab.mctx())
						  : create_inkling2_cpu_backend();
			auto sec  = metal_primary ? create_inkling2_cpu_backend()
						  : create_inkling2_metal_backend(slab.mctx());
			CHECK(prim != nullptr && sec != nullptr, "create split pair");
			if (metal_primary)
				CHECK(prim->set_matmul_path(MatmulPath::Scalar) == 0, "scalar primary");
			else
				CHECK(sec->set_matmul_path(MatmulPath::Scalar) == 0, "scalar secondary");

			ExpertSlice pslice{};
			pslice.exp_start    = remote_n;
			pslice.exp_end      = kExperts;
			pslice.experts_only = false;
			ExpertSlice sslice{};
			sslice.exp_start    = 0u;
			sslice.exp_end      = remote_n;
			sslice.experts_only = true;
			CHECK(prim->load_model(*store, cfg, 0u, kLayers, true, true, pslice) == 0,
			      "load primary expert-split");
			CHECK(sec->load_model(*store, cfg, 0u, kLayers, false, false, sslice) == 0,
			      "load secondary experts_only");
			KvPoolConfig kv{64u, 3u, 0u, KvCacheType::F16, KvCacheType::F16};
			CHECK(prim->alloc_state_paged(kv) == 0 && sec->alloc_state_paged(kv) == 0,
			      "alloc expert-split state");

			std::vector<float> got_logits;
			uint32_t active_v = 0u;
			for (size_t i = 0u; i + 1u < 4u; i++) {
				CHECK(run_expert_split_step(*prim, *sec, cfg, 0u, remote_n, slab.buf(),
							    kSeq, cuts[i], cuts[i + 1u], 0u, wire_f32,
							    got_logits, active_v) == 0,
				      "expert-split chunk");
			}
			const float diff = max_abs_diff(ref_logits, got_logits);
			const float tol  = wire_f32 ? kExactTol : 5e-2f;
			std::printf("    expert-split %s wire=%s: diff=%.3e (active_visits=%u)\n",
				    metal_primary ? "Metal+CPU" : "CPU+Metal",
				    wire_f32 ? "f32" : "f16", static_cast<double>(diff), active_v);
			CHECK(diff <= tol && active_v > 0u, "expert-split chunked parity");

			/* Single-token decode (exercises fused ink2_qkrv_kv_commit) + batched multi-slot decode. */
			if (wire_f32) {
				std::vector<int32_t> other = {8, 30, 4, 19, 12};
				std::vector<float> ref_tok, split_tok;
				ref_cpu->reset_slot(1u);
				prim->reset_slot(1u);
				for (uint32_t t = 0u; t < 4u; t++) {
					CHECK(step(*ref_cpu, kLayers, kVocab, other, t, t + 1u, 1u, ref_tok) == 0, "ref s1");
					CHECK(run_expert_split_step(*prim, *sec, cfg, 0u, remote_n, slab.buf(),
								    other, t, t + 1u, 1u, true, split_tok, active_v) == 0,
					      "split s1");
				}
				CHECK(max_abs_diff(ref_tok, split_tok) <= kExactTol, "expert-split decode parity");

				const int32_t pair[2] = {kSeq[0], other[4]};
				const BatchItem items[2] = {{0u, T}, {1u, 4u}};
				std::vector<float> ref_both(2u * kVocab), split_both(2u * kVocab);
				auto ref_b = create_inkling2_cpu_backend();
				CHECK(load_one(*store, cfg, *ref_b, 3u) == 0, "fresh ref");
				std::vector<float> tmp;
				for (size_t i = 0u; i + 1u < 4u; i++)
					CHECK(step(*ref_b, kLayers, kVocab, kSeq, cuts[i], cuts[i + 1u], 0u, tmp) == 0, "s0");
				for (uint32_t t = 0u; t < 4u; t++)
					CHECK(step(*ref_b, kLayers, kVocab, other, t, t + 1u, 1u, tmp) == 0, "s1");
				CHECK(ref_b->embed_tokens(pair, 2u) == 0 &&
				      ref_b->run_layer_range_batched(0u, kLayers, items, 2u) == 0 &&
				      ref_b->final_norm_and_lm_head(2u, false, ref_both.data()) == 0, "ref batched");

				const uint32_t n_visits = cfg.inkling2.n_visits(cfg.n_layers);
				const size_t io_b = 2u * kD * sizeof(float);
				const size_t out_off = ((io_b + 63u) & ~size_t(63u));
				const size_t route_off = ((out_off + io_b + 63u) & ~size_t(63u));
				CHECK(prim->embed_tokens(pair, 2u) == 0, "split batched embed");
				for (uint32_t v = 0u; v < n_visits; v++) {
					uint32_t ra = 0u;
					CHECK(prim->run_layer_split_moe_begin_batched(
						      v, items, 2u, 0u, remote_n, slab.buf(),
						      0u, route_off, true, &ra) == 0, "split batched begin");
					if (ra > 0u) {
						CHECK(sec->run_moe_experts_from_shared(
							      v, 2u, slab.buf(), 0u, route_off,
							      out_off, true) == 0, "split batched remote");
					}
					CHECK(prim->run_layer_split_moe_local(v, 2u) == 0 &&
					      prim->run_layer_split_moe_finish(
						      v, 2u, slab.buf(), out_off, ra > 0u, true) == 0,
					      "split batched local+finish");
				}
				CHECK(prim->final_norm_and_lm_head(2u, false, split_both.data()) == 0, "split batched head");
				CHECK(max_abs_diff(ref_both, split_both) <= kExactTol,
				      "expert-split batched decode parity");
			}
			CHECK(prim->sync() == 0 && sec->sync() == 0, "expert-split sync");
				/* 12-token prefill (>= kMoeGroupMinTokens) under MatmulPath::Wmma. */
				std::vector<int32_t> prefill12(12u);
				for (size_t i = 0u; i < prefill12.size(); i++)
					prefill12[i] = static_cast<int32_t>((i * 5u + 3u) % kVocab);
				ComputeBackend &metal_be = metal_primary ? *prim : *sec;
				CHECK(metal_be.set_matmul_path(MatmulPath::Wmma) == 0, "set Wmma path");
				ref_cpu->reset_slot(2u);
				prim->reset_slot(2u);
				std::vector<float> ref12, split12;
				CHECK(step(*ref_cpu, kLayers, kVocab, prefill12, 0u, 12u, 2u, ref12) == 0,
				      "ref 12-token prefill");
				CHECK(run_expert_split_step(*prim, *sec, cfg, 0u, remote_n, slab.buf(),
							    prefill12, 0u, 12u, 2u, true, split12, active_v) == 0,
				      "split 12-token prefill");
				CHECK(max_abs_diff(ref12, split12) <= 5e-2f && active_v > 0u,
				      "expert-split 12-token Wmma parity");
				CHECK(metal_be.set_matmul_path(MatmulPath::Auto) == 0, "restore Auto path");
		}
	}
	std::printf("  [PASS] Metal+CPU & CPU+Metal expert-split parity (chunked, decode, batched; FP32/FP16)\n");
}

void test_metal_cpu_layer_split_parity()
{
	const std::string p = tmp_path("lyrsplit");
	CHECK(!write_parity_model(p, 53u).empty(), "write model");
	std::unique_ptr<ModelStore> store;
	ModelConfig cfg;
	std::string err;
	CHECK(open_model_store(p, store, &err) == 0 && store->parse_model_config(cfg, &err) == 0,
	      "open/parse layer-split model");
	unlink(p.c_str());

	ScopedSharedBuf slab;
	CHECK(slab.init(256u * 1024u), "alloc shared slab");

	auto ref_cpu = create_inkling2_cpu_backend();
	CHECK(load_one(*store, cfg, *ref_cpu, 3u) == 0, "load CPU oracle");
	const uint32_t T = static_cast<uint32_t>(kSeq.size());
	const uint32_t cuts[] = {0u, 3u, 8u, T};
	std::vector<float> ref_logits;
	for (size_t i = 0u; i + 1u < 4u; i++)
		CHECK(step(*ref_cpu, kLayers, kVocab, kSeq, cuts[i], cuts[i + 1u], 0u, ref_logits) == 0,
		      "ref chunked");

	/* Test splits at loop_start, loop_end, and mid-core (loop_start + 1), both Metal+CPU and CPU+Metal. */
	const uint32_t splits[] = {kLoopStart, kLoopEnd, kLoopStart + 1u};
	for (uint32_t split_layer : splits) {
		std::vector<Inkling2VisitSegment> segs;
		CHECK(inkling2_plan_layer_split_segments(cfg, split_layer, segs) == 0, "plan");
		for (bool metal_primary : {true, false}) {
			for (bool wire_f32 : {true, false}) {
				auto prim = metal_primary ? create_inkling2_metal_backend(slab.mctx())
							  : create_inkling2_cpu_backend();
				auto sec  = metal_primary ? create_inkling2_cpu_backend()
							  : create_inkling2_metal_backend(slab.mctx());
				CHECK(prim != nullptr && sec != nullptr, "create layer-split pair");
				if (metal_primary)
					CHECK(prim->set_matmul_path(MatmulPath::Scalar) == 0, "scalar prim");
				else
					CHECK(sec->set_matmul_path(MatmulPath::Scalar) == 0, "scalar sec");

				CHECK(prim->load_model(*store, cfg, 0u, split_layer, true, false) == 0,
				      "load primary layer-split");
				CHECK(sec->load_model(*store, cfg, split_layer, kLayers, false, true) == 0,
				      "load secondary layer-split");
				KvPoolConfig kv{64u, 3u, 0u, KvCacheType::F16, KvCacheType::F16};
				CHECK(prim->alloc_state_paged(kv) == 0 && sec->alloc_state_paged(kv) == 0,
				      "alloc layer-split state");

				std::vector<float> got_logits;
				for (size_t i = 0u; i + 1u < 4u; i++) {
					CHECK(run_layer_split_step(*prim, *sec, cfg, segs, slab.buf(),
								   kSeq, cuts[i], cuts[i + 1u], 0u,
								   wire_f32, got_logits) == 0,
					      "layer-split chunk");
				}
				const float diff = max_abs_diff(ref_logits, got_logits);
				const float tol  = wire_f32 ? kExactTol : 5e-2f;
				std::printf("    layer-split L=%u %s wire=%s: diff=%.3e\n",
					    split_layer, metal_primary ? "Metal+CPU" : "CPU+Metal",
					    wire_f32 ? "f32" : "f16", static_cast<double>(diff));
				CHECK(diff <= tol, "layer-split chunked parity");

				if (wire_f32 && split_layer == kLoopStart + 1u) {
					std::vector<int32_t> other = {6, 15, 22};
					std::vector<float> tmp;
					for (uint32_t t = 0u; t < 3u; t++)
						CHECK(run_layer_split_step(*prim, *sec, cfg, segs, slab.buf(),
									   other, t, t + 1u, 1u, true, tmp) == 0,
						      "layer-split s1");

					auto ref_b = create_inkling2_cpu_backend();
					CHECK(load_one(*store, cfg, *ref_b, 3u) == 0, "fresh ref");
					for (size_t i = 0u; i + 1u < 4u; i++)
						CHECK(step(*ref_b, kLayers, kVocab, kSeq, cuts[i], cuts[i + 1u], 0u, tmp) == 0, "s0");
					for (uint32_t t = 0u; t < 3u; t++)
						CHECK(step(*ref_b, kLayers, kVocab, other, t, t + 1u, 1u, tmp) == 0, "s1");

					const int32_t pair[2] = {kSeq[1], other[0]};
					const BatchItem items[2] = {{0u, T}, {1u, 3u}};
					std::vector<float> ref_both(2u * kVocab), lyr_both(2u * kVocab);
					CHECK(ref_b->embed_tokens(pair, 2u) == 0 &&
					      ref_b->run_layer_range_batched(0u, kLayers, items, 2u) == 0 &&
					      ref_b->final_norm_and_lm_head(2u, false, ref_both.data()) == 0, "ref batched");

					CHECK(prim->embed_tokens(pair, 2u) == 0, "lyr batched embed");
					for (size_t s = 0u; s < segs.size(); s++) {
						ComputeBackend &owner = (segs[s].owner_gpu == 0u) ? *prim : *sec;
						if (s > 0u)
							CHECK(owner.read_hidden_from_shared(slab.buf(), 0u, 2u, true) == 0,
							      "lyr batched read");
						CHECK(owner.run_layer_range_batched(segs[s].visit_start,
										    segs[s].visit_end,
										    items, 2u) == 0,
						      "lyr batched range");
						if (s + 1u < segs.size())
							CHECK(owner.write_hidden_to_shared(slab.buf(), 0u, 2u, true) == 0,
							      "lyr batched write");
					}
					CHECK(sec->final_norm_and_lm_head(2u, false, lyr_both.data()) == 0,
					      "lyr batched head");
					CHECK(max_abs_diff(ref_both, lyr_both) <= kExactTol,
					      "layer-split mid-core batched parity");
				}
				CHECK(prim->sync() == 0 && sec->sync() == 0, "layer-split sync");
			}
		}
	}

	/*
	 * Verify non-empty bank[0..n_bank) + bank_out + prelude_x round-trip AND coalesced
	 * ink2_copy_bank across a mid-core split using block_size = 1 (n_bank = 1 > 0).
	 */
	const std::string pb = tmp_path("lyrsplit_bank");
	CHECK(!write_model_block_size(pb, 67u, 1u).empty(), "write block_size=1 model");
	std::unique_ptr<ModelStore> bstore;
	ModelConfig bcfg;
	CHECK(open_model_store(pb, bstore, &err) == 0 && bstore->parse_model_config(bcfg, &err) == 0,
	      "open/parse block_size=1 model");
	unlink(pb.c_str());
	CHECK(inkling2_bank_blocks(bcfg) == 1u, "n_bank == 1 for block_size=1 core");

	auto ref_b_cpu = create_inkling2_cpu_backend();
	auto ref_b_mtl = create_inkling2_metal_backend(slab.mctx());
	CHECK(ref_b_mtl != nullptr && ref_b_mtl->set_matmul_path(MatmulPath::Scalar) == 0, "metal block_size=1");
	CHECK(load_one(*bstore, bcfg, *ref_b_cpu, 1u) == 0 && load_one(*bstore, bcfg, *ref_b_mtl, 1u) == 0,
	      "load block_size=1 single");
	std::vector<float> ref_b_logits, mtl_b_logits;
	CHECK(step(*ref_b_cpu, kLayers, kVocab, kSeq, 0u, 5u, 0u, ref_b_logits) == 0 &&
	      step(*ref_b_cpu, kLayers, kVocab, kSeq, 5u, 6u, 0u, ref_b_logits) == 0, "cpu bank");
	CHECK(step(*ref_b_mtl, kLayers, kVocab, kSeq, 0u, 5u, 0u, mtl_b_logits) == 0 &&
	      step(*ref_b_mtl, kLayers, kVocab, kSeq, 5u, 6u, 0u, mtl_b_logits) == 0, "metal bank");
	CHECK(max_abs_diff(ref_b_logits, mtl_b_logits) <= kExactTol,
	      "single-Metal block_size=1 (ink2_copy_bank + ink2_qkrv_kv_commit) == CPU");

	std::vector<Inkling2VisitSegment> segs_b;
	CHECK(inkling2_plan_layer_split_segments(bcfg, kLoopStart + 1u, segs_b) == 0, "plan bank mid-core");
	for (bool metal_primary : {true, false}) {
		auto pb0 = metal_primary ? create_inkling2_metal_backend(slab.mctx()) : create_inkling2_cpu_backend();
		auto pb1 = metal_primary ? create_inkling2_cpu_backend() : create_inkling2_metal_backend(slab.mctx());
		CHECK(pb0 != nullptr && pb1 != nullptr, "create bank pair");
		if (metal_primary)
			CHECK(pb0->set_matmul_path(MatmulPath::Scalar) == 0, "scalar pb0");
		else
			CHECK(pb1->set_matmul_path(MatmulPath::Scalar) == 0, "scalar pb1");
		CHECK(pb0->load_model(*bstore, bcfg, 0u, kLoopStart + 1u, true, false) == 0 &&
		      pb1->load_model(*bstore, bcfg, kLoopStart + 1u, kLayers, false, true) == 0,
		      "load bank layer-split");
		KvPoolConfig kv1{64u, 1u, 0u, KvCacheType::F16, KvCacheType::F16};
		CHECK(pb0->alloc_state_paged(kv1) == 0 && pb1->alloc_state_paged(kv1) == 0, "alloc bank state");
		std::vector<float> got_b_logits;
		CHECK(run_layer_split_step(*pb0, *pb1, bcfg, segs_b, slab.buf(),
					   kSeq, 0u, 5u, 0u, true, got_b_logits) == 0 &&
		      run_layer_split_step(*pb0, *pb1, bcfg, segs_b, slab.buf(),
					   kSeq, 5u, 6u, 0u, true, got_b_logits) == 0,
		      "bank mid-core prefill+decode");
		const float bdiff = max_abs_diff(ref_b_logits, got_b_logits);
		std::printf("    layer-split block_size=1 mid-core %s: diff=%.3e\n",
			    metal_primary ? "Metal+CPU" : "CPU+Metal", static_cast<double>(bdiff));
		CHECK(bdiff <= kExactTol, "mid-core block_size=1 bank transfer parity");
		CHECK(pb0->sync() == 0 && pb1->sync() == 0, "bank sync");
	}
	std::printf("  [PASS] Metal+CPU & CPU+Metal layer-split parity (loop_start, loop_end, mid-core, block_size=1)\n");
}

void test_rejections()
{
	const std::string p = tmp_path("rej");
	CHECK(!write_model(p, 5u).empty(), "write model");
	std::unique_ptr<ModelStore> store;
	ModelConfig cfg;
	std::string err;
	CHECK(open_model_store(p, store, &err) == 0, "open");
	CHECK(store->parse_model_config(cfg, &err) == 0, "parse");
	unlink(p.c_str());

	auto be = create_inkling2_metal_backend(nullptr);
	CHECK(be != nullptr, "create the Metal backend");
	CHECK(be->kind() == BackendKind::Metal, "backend kind");
	ExpertSlice bad_exp_only{};
	bad_exp_only.experts_only = true;
	CHECK(be->load_model(*store, cfg, 0u, kLayers, true, false, bad_exp_only) == -EINVAL,
	      "experts_only with load_embed is rejected");
	CHECK(be->load_model(*store, cfg, 0u, kLayers, false, true, bad_exp_only) == -EINVAL,
	      "experts_only with load_head is rejected");
	ExpertSlice bad_exp_range{};
	bad_exp_range.exp_start = 5u;
	bad_exp_range.exp_end   = 3u;
	CHECK(be->load_model(*store, cfg, 0u, kLayers, true, true, bad_exp_range) == -EINVAL,
	      "inverted expert range is rejected");
	CHECK(be->load_model(*store, cfg, 4u, 2u, true, true) == -EINVAL, "inverted layer range is rejected");
	CHECK(be->load_model(*store, cfg, 0u, kLayers + 1u, true, true) == -EINVAL, "out-of-bounds layer_end");
	ModelConfig dense = cfg;
	dense.arch = ArchKind::Llama;
	CHECK(be->load_model(*store, dense, 0u, kLayers, true, true) == -EINVAL, "non-Inkling 2 configs are rejected");
	CHECK(be->alloc_state_paged(KvPoolConfig{16u, 1u, 0u, KvCacheType::F16, KvCacheType::F16}) == -EINVAL,
	      "state needs a loaded model");

	/* Partial layer-split load validates unowned layer visits and missing lm_head. */
	CHECK(be->load_model(*store, cfg, 0u, 3u, true, false) == 0, "partial layer-split load");
	KvPoolConfig kv{};
	kv.max_seq_len = 32u;
	kv.max_slots   = 2u;
	kv.kv_type_k   = KvCacheType::F16;
	CHECK(be->alloc_state_paged(kv) == 0, "alloc partial state");
	const int32_t tok0 = 1;
	CHECK(be->embed_tokens(&tok0, 1u) == 0, "embed on partial primary");
	CHECK(be->run_layer_range_slot(0u, 4u, 0u, 0u, 1u) == -EINVAL,
	      "visit owning unowned physical layer is rejected");
	std::vector<float> logits(kVocab);
	CHECK(be->final_norm_and_lm_head(1u, true, logits.data()) == -ENOTSUP,
	      "lm_head without load_head is rejected");

	CHECK(be->load_model(*store, cfg, 0u, kLayers, true, true) == 0, "full load");
	kv.kv_type_k   = KvCacheType::Q8_0;
	CHECK(be->alloc_state_paged(kv) == -EINVAL, "quantized KV needs head_dim % 32 == 0 (the model has 16)");
	kv.kv_type_k = static_cast<KvCacheType>(7);
	CHECK(be->alloc_state_paged(kv) == -EINVAL, "an unknown KV type is rejected");
	kv.kv_type_k = KvCacheType::F16;
	kv.max_slots = kMaxBatchSlots + 1u;
	CHECK(be->alloc_state_paged(kv) == -EINVAL, "too many slots");
	kv.max_slots = 2u;
	CHECK(be->alloc_state_paged(kv) == 0, "F16 KV");
	CHECK(be->max_slots() == 2u, "max_slots");

	const int32_t ids[3] = {1, 2, 3};
	CHECK(be->embed_tokens(nullptr, 1u) == -EINVAL, "null ids");
	const int32_t bad[1] = {static_cast<int32_t>(kVocab)};
	CHECK(be->embed_tokens(bad, 1u) == -EINVAL, "padded-vocabulary ids are rejected");
	const int32_t neg[1] = {-1};
	CHECK(be->embed_tokens(neg, 1u) == -EINVAL, "negative ids are rejected");
	CHECK(be->embed_tokens(ids, 3u) == 0, "embed");
	CHECK(be->run_layer_range_slot(0u, kLayers, 2u, 0u, 3u) == -EINVAL, "slot out of range");
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 0u, 4u) == -EINVAL, "more tokens than embedded");
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 30u, 3u) == -EINVAL, "past the context");
	CHECK(be->final_norm_and_lm_head(3u, true, logits.data()) == -EINVAL, "head before any forward");
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 0u, 3u) == 0, "forward");
	CHECK(be->final_norm_and_lm_head(4u, true, logits.data()) == -EINVAL, "head beyond the hidden rows");
	CHECK(be->final_norm_and_lm_head(3u, true, nullptr) == -EINVAL, "null logits");
	CHECK(be->final_norm_and_lm_head(3u, true, logits.data()) == 0, "head");
	const int32_t ids4[4] = {2, 7, 11, 15};
	CHECK(be->embed_tokens(ids4, 4u) == 0, "embed 4 tokens");
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 0u, 2u) == 0, "forward 2-token sub-batch");
	CHECK(be->final_norm_and_lm_head(4u, true, logits.data()) == -EINVAL,
	      "head with more tokens than forwarded is rejected");
	const BatchItem dup[2] = {{0u, 3u}, {0u, 4u}};
	CHECK(be->embed_tokens(ids, 2u) == 0, "embed pair");
	CHECK(be->run_layer_range_batched(0u, kLayers, dup, 2u) == -EINVAL, "duplicate slots are rejected");
	CHECK(be->snapshot_recurrent_state() == -ENOTSUP, "no recurrent snapshots");
	CHECK(be->write_hidden_to_shared(nullptr, 0u, 1u, true) == -EINVAL, "null shared buffer rejected");
	CHECK(be->read_hidden_from_shared(nullptr, 0u, 1u, true) == -EINVAL, "null shared buffer read rejected");
	{
		ScopedSharedBuf slab;
		CHECK(slab.init(64u * 1024u), "alloc shared slab for rejection checks");
		CHECK(be->embed_tokens(ids, 1u) == 0, "embed single token for shared rejection checks");
		CHECK(be->write_hidden_to_shared(slab.buf(), 2u, 1u, true) == -EINVAL,
		      "misaligned byte_offset rejected on write_hidden_to_shared");
		CHECK(be->read_hidden_from_shared(slab.buf(), 2u, 1u, true) == -EINVAL,
		      "misaligned byte_offset rejected on read_hidden_from_shared");
		CHECK(be->write_hidden_to_shared(slab.buf(), 0u, 1u, true) == 0,
		      "aligned write_hidden_to_shared succeeds");
		struct macrdna_metal_buf_info info{};
		CHECK(macrdna_metal_buf_get_info(slab.buf(), &info) == 0 && info.cpu_ptr != nullptr,
		      "inspect shared slab");
		Inkling2BoundaryHeader hdr{};
		std::memcpy(&hdr, info.cpu_ptr, sizeof(hdr));
		hdr.nb = 1u; /* visit 0 expects nb == 0 */
		std::memcpy(info.cpu_ptr, &hdr, sizeof(hdr));
		CHECK(be->read_hidden_from_shared(slab.buf(), 0u, 1u, true) == -EINVAL,
		      "malformed boundary header shape mismatch rejected");
		uint32_t ra = 0u;
		CHECK(be->run_layer_split_moe_begin_slot(0u, 0u, 0u, 1u, 0u, 1u,
							 slab.buf(), 0u, 258u, true, &ra) == -EINVAL,
		      "misaligned route_offset rejected on run_layer_split_moe_begin_slot");
		CHECK(be->run_moe_experts_from_shared(0u, 1u, slab.buf(), 0u, 258u, 512u, true) == -EINVAL,
		      "misaligned route_offset rejected on run_moe_experts_from_shared");
		CHECK(be->run_layer_split_moe_finish(0u, 1u, slab.buf(), 512u, false, true) == -EINVAL,
		      "run_layer_split_moe_finish without local rejected");
	}
	CHECK(be->set_matmul_path(MatmulPath::Scalar) == 0, "scalar path");
	CHECK(be->sync() == 0, "no pending Metal error");

	/* Larger embed than the initial scratch capacity regrows it (and ids beyond the inline limit). */
	std::vector<int32_t> many(1500u);
	for (size_t i = 0u; i < many.size(); i++)
		many[i] = static_cast<int32_t>(i % kVocab);
	KvPoolConfig big{};
	big.max_seq_len = 2048u;
	big.max_slots   = 1u;
	CHECK(be->alloc_state_paged(big) == 0, "re-allocate larger state");
	CHECK(be->embed_tokens(many.data(), static_cast<uint32_t>(many.size())) == 0, "embed 1500 tokens");
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 0u, static_cast<uint32_t>(many.size())) == 0,
	      "forward 1500 tokens");
	CHECK(be->final_norm_and_lm_head(static_cast<uint32_t>(many.size()), true, logits.data()) == 0, "head");
	for (float v : logits)
		CHECK(std::isfinite(v), "finite logits after a 1500-token chunk");
	CHECK(be->sync() == 0, "no pending Metal error");
	std::printf("  [PASS] Metal Inkling 2 rejections, validation and scratch regrowth\n");
}

void test_engine_single_metal_generate()
{
	/* Greedy chains are compared per seed: a flipped near-tie expert pick or a near-tied argmax can change
	 * one chain, while a defect in decode or chunking changes nearly all of them. */
	const std::vector<int32_t> prompt(kSeq.begin(), kSeq.begin() + 9);
	constexpr uint32_t kEngineSeeds = 6u;
	constexpr uint32_t kEngineMinAgree = 5u;
	uint32_t agree = 0u;
	for (uint32_t i = 0u; i < kEngineSeeds; i++) {
		const std::string p = tmp_path("eng");
		CHECK(!write_parity_model(p, 31u + i).empty(), "write model");
		auto generate = [&](ExecMode mode, RunStats &st, std::string &err) {
			EngineOptions opts{};
			opts.model_path         = p;
			opts.mode               = mode;
			opts.context_len        = 48u;
			opts.prefill_chunk      = 5u; /* a 9-token prompt prefills as 5 + 4 */
			opts.prefix_cache_slots = 0u;
			opts.matmul_path        = MatmulPath::Scalar;
			DualGpuEngine eng;
			const int rc = eng.init(opts, &err);
			if (rc != 0)
				return rc;
			return eng.generate(prompt, 6u, st, nullptr, &err);
		};
		RunStats cpu_stats, metal_stats;
		std::string err;
		int rc = generate(ExecMode::SingleCpu, cpu_stats, err);
		if (rc != 0)
			std::fprintf(stderr, "  single-cpu: %s\n", err.c_str());
		CHECK(rc == 0, "single-cpu generate");
		rc = generate(ExecMode::SingleMetal, metal_stats, err);
		if (rc != 0)
			std::fprintf(stderr, "  single-metal: %s\n", err.c_str());
		CHECK(rc == 0, "single-metal generate");
		unlink(p.c_str());
		CHECK(metal_stats.generated_tokens >= 1u, "generated tokens");
		const bool same = metal_stats.generated_ids == cpu_stats.generated_ids;
		std::printf("    seed %2u: single-cpu [", 31u + i);
		for (int32_t id : cpu_stats.generated_ids)
			std::printf(" %d", id);
		std::printf(" ] single-metal [");
		for (int32_t id : metal_stats.generated_ids)
			std::printf(" %d", id);
		std::printf(" ] %s\n", same ? "same" : "different");
		if (same)
			agree++;
	}
	CHECK(agree >= kEngineMinAgree, "single-metal greedy chains equal the single-cpu chains on nearly every seed");

	/* Speculative and prefill-decode topologies stay rejected for Inkling 2. */
	const std::string q = tmp_path("eng_split");
	CHECK(!write_model(q, 31u).empty(), "write model");
	for (ExecMode bad_mode : {ExecMode::Speculative, ExecMode::PrefillDecode}) {
		EngineOptions opts{};
		opts.model_path       = q;
		opts.draft_model_path = q;
		opts.mode             = bad_mode;
		opts.context_len      = 32u;
		DualGpuEngine bad;
		std::string err;
		CHECK(bad.init(opts, &err) == -ENOTSUP, "speculative/prefill-decode rejected for inkling2_loop");
		CHECK(err.find("single-metal") != std::string::npos, "the rejection names single-metal");
	}
	unlink(q.c_str());
	std::printf("  [PASS] single-metal engine greedy generation == single-cpu on %u of %u seeds\n", agree,
		    kEngineSeeds);
}

int run_batched_prompts_metal(const EngineOptions &opts,
			      const std::vector<std::vector<int32_t>> &prompts,
			      uint32_t max_tokens,
			      std::vector<RunStats> &out_stats,
			      std::string *err_out)
{
	DualGpuEngine eng;
	int rc = eng.init(opts, err_out);
	if (rc != 0)
		return rc;

	const size_t n = prompts.size();
	out_stats.assign(n, RunStats{});
	std::vector<int> rcs(n, -1);
	std::vector<std::string> errs(n);
	size_t done_cnt = 0u;

	for (size_t i = 0u; i < n; i++) {
		BatchSubmitItem item{};
		item.req.prompt_ids = prompts[i];
		item.req.max_tokens = max_tokens;
		item.on_done = [&, i](int cb_rc, const RunStats &st, const std::string &cb_err) {
			rcs[i]       = cb_rc;
			out_stats[i] = st;
			errs[i]      = cb_err;
			done_cnt++;
		};
		rc = eng.submit_batch_request(std::move(item));
		if (rc != 0) {
			if (err_out)
				*err_out = "submit_batch_request failed";
			return rc;
		}
	}

	std::string step_err;
	while (done_cnt < n) {
		if (!eng.step_batch(&step_err, false) && done_cnt < n) {
			if (err_out)
				*err_out = step_err.empty() ? "batch stalled" : step_err;
			return -EIO;
		}
	}
	for (size_t i = 0u; i < n; i++) {
		if (rcs[i] != 0) {
			if (err_out)
				*err_out = errs[i];
			return rcs[i];
		}
	}
	return 0;
}

void test_engine_metal_expert_split()
{
	const std::string p = tmp_path("eng_mtl_expsplit");
	CHECK(!write_parity_model(p, 41u).empty(), "write model");
	const std::vector<int32_t> prompt(kSeq.begin(), kSeq.begin() + 9);

	EngineOptions ref_opts{};
	ref_opts.model_path         = p;
	ref_opts.mode               = ExecMode::SingleCpu;
	ref_opts.context_len        = 48u;
	ref_opts.prefill_chunk      = 5u;
	ref_opts.prefix_cache_slots = 0u;
	ref_opts.dump_logits        = true;
	ref_opts.matmul_path        = MatmulPath::Scalar;

	DualGpuEngine ref_eng, ref_1_eng;
	std::string err;
	RunStats ref_st, ref_1tok;
	CHECK(ref_eng.init(ref_opts, &err) == 0 &&
	      ref_eng.generate(prompt, 6u, ref_st, nullptr, &err) == 0, "single-cpu ref");
	CHECK(ref_1_eng.init(ref_opts, &err) == 0 &&
	      ref_1_eng.generate(prompt, 1u, ref_1tok, nullptr, &err) == 0, "single-cpu 1-tok ref");

	for (bool metal_primary : {true, false}) {
		for (bool wire_f32 : {true, false}) {
			EngineOptions opts = ref_opts;
			opts.mode         = ExecMode::ExpertSplit;
			opts.first_gpu    = metal_primary ? GpuChoice::Metal : GpuChoice::Cpu;
			opts.second_gpu   = metal_primary ? GpuChoice::Cpu : GpuChoice::Metal;
			opts.expert_ratio = wire_f32 ? 0.5f : 0.0f;
			opts.wire_f32     = wire_f32;

			DualGpuEngine eng;
			CHECK(eng.init(opts, &err) == 0, "expert-split init");
			RunStats st;
			CHECK(eng.generate(prompt, 6u, st, nullptr, &err) == 0, "expert-split generate");
			CHECK(st.generated_tokens == 6u, "generated 6 tokens");
			CHECK(st.expert_split_count > 0u, "expert_split_count > 0");
			CHECK(st.expert_split_active_layers > 0u, "expert_split_active_layers > 0");
			CHECK(st.handoff_count > 0u, "handoff_count > 0");

			if (wire_f32) {
				const float d = max_abs_diff(st.last_logits, ref_st.last_logits);
				std::printf("    engine expert-split %s wire=f32: logit_diff=%.3e\n",
					    metal_primary ? "Metal+CPU" : "CPU+Metal", static_cast<double>(d));
				CHECK(st.generated_ids == ref_st.generated_ids,
				      "expert-split FP32 greedy tokens match single-cpu");
				CHECK(d <= kExactTol, "expert-split FP32 logits match single-cpu");
			} else {
				DualGpuEngine eng1;
				RunStats st1;
				CHECK(eng1.init(opts, &err) == 0 &&
				      eng1.generate(prompt, 1u, st1, nullptr, &err) == 0, "expert-split f16 1-tok");
				const float d16 = max_abs_diff(st1.last_logits, ref_1tok.last_logits);
				std::printf("    engine expert-split %s wire=f16: prefill_diff=%.3e\n",
					    metal_primary ? "Metal+CPU" : "CPU+Metal", static_cast<double>(d16));
				CHECK(d16 <= 5e-2f, "expert-split FP16 prefill logits match single-cpu");
			}
		}

		/* Batched multi-slot parity */
		const std::vector<std::vector<int32_t>> prompts = {
			std::vector<int32_t>(kSeq.begin(), kSeq.begin() + 9),
			{8, 30, 4, 19, 12},
		};
		EngineOptions bref = ref_opts;
		bref.prefill_chunk  = 4u;
		bref.max_batch_size = 2u;
		EngineOptions bes = bref;
		bes.mode         = ExecMode::ExpertSplit;
		bes.first_gpu    = metal_primary ? GpuChoice::Metal : GpuChoice::Cpu;
		bes.second_gpu   = metal_primary ? GpuChoice::Cpu : GpuChoice::Metal;
		bes.expert_ratio = 0.5f;
		bes.wire_f32     = true;

		std::vector<RunStats> ref_batch, es_batch;
		CHECK(run_batched_prompts_metal(bref, prompts, 4u, ref_batch, &err) == 0, "cpu batched");
		CHECK(run_batched_prompts_metal(bes, prompts, 4u, es_batch, &err) == 0, "expert-split batched");
		for (size_t i = 0u; i < prompts.size(); i++) {
			CHECK(es_batch[i].generated_ids == ref_batch[i].generated_ids,
			      "batched expert-split tokens match single-cpu");
			CHECK(max_abs_diff(es_batch[i].last_logits, ref_batch[i].last_logits) <= kExactTol,
			      "batched expert-split logits match single-cpu");
		}

		/* Staged fallback (--force-staged) parity for ExpertSplit */
		{
			EngineOptions es_staged = ref_opts;
			es_staged.mode         = ExecMode::ExpertSplit;
			es_staged.first_gpu    = metal_primary ? GpuChoice::Metal : GpuChoice::Cpu;
			es_staged.second_gpu   = metal_primary ? GpuChoice::Cpu : GpuChoice::Metal;
			es_staged.expert_ratio = 0.5f;
			es_staged.wire_f32     = true;
			es_staged.force_staged = true;

			DualGpuEngine eng_st;
			RunStats st_st;
			CHECK(eng_st.init(es_staged, &err) == 0 &&
			      eng_st.generate(prompt, 6u, st_st, nullptr, &err) == 0,
			      "expert-split force-staged generate");
			CHECK(!st_st.shared_zero_copy, "expert-split force-staged disables zero-copy");
			CHECK(st_st.generated_ids == ref_st.generated_ids,
			      "expert-split force-staged tokens match single-cpu");
			CHECK(max_abs_diff(st_st.last_logits, ref_st.last_logits) <= kExactTol,
			      "expert-split force-staged logits match single-cpu");
		}
	}
	unlink(p.c_str());

	/* MatmulPath::Auto multi-seed greedy agreement guard (Metal+CPU) */
	constexpr uint32_t kAutoSeeds = 5u;
	constexpr uint32_t kAutoMinAgree = 4u;
	uint32_t agree = 0u;
	for (uint32_t i = 0u; i < kAutoSeeds; i++) {
		const std::string sp = tmp_path("eng_es_auto");
		CHECK(!write_parity_model(sp, 41u + i).empty(), "write model");
		EngineOptions o_cpu = ref_opts;
		o_cpu.model_path = sp;
		EngineOptions o_es = o_cpu;
		o_es.mode         = ExecMode::ExpertSplit;
		o_es.first_gpu    = GpuChoice::Metal;
		o_es.second_gpu   = GpuChoice::Cpu;
		o_es.expert_ratio = 0.5f;
		o_es.wire_f32     = true;
		o_es.matmul_path  = MatmulPath::Auto;

		DualGpuEngine ec, ee;
		RunStats sc, se;
		CHECK(ec.init(o_cpu, &err) == 0 && ec.generate(prompt, 4u, sc, nullptr, &err) == 0 &&
		      ee.init(o_es, &err) == 0 && ee.generate(prompt, 4u, se, nullptr, &err) == 0,
		      "expert-split auto generate");
		unlink(sp.c_str());
		if (sc.generated_ids == se.generated_ids)
			agree++;
	}
	CHECK(agree >= kAutoMinAgree, "Metal+CPU ExpertSplit Auto agrees with SingleCpu on nearly all seeds");
	std::printf("  [PASS] Metal+CPU & CPU+Metal DualGpuEngine ExpertSplit (Scalar+Auto, f32/f16, batched)\n");
}

void test_engine_metal_layer_split()
{
	const std::string p = tmp_path("eng_mtl_lyrsplit");
	CHECK(!write_parity_model(p, 53u).empty(), "write model");
	const std::vector<int32_t> prompt(kSeq.begin(), kSeq.begin() + 9);

	EngineOptions ref_opts{};
	ref_opts.model_path         = p;
	ref_opts.mode               = ExecMode::SingleCpu;
	ref_opts.context_len        = 48u;
	ref_opts.prefill_chunk      = 5u; /* 9-token prompt prefills as 5 + 4 */
	ref_opts.prefix_cache_slots = 0u;
	ref_opts.dump_logits        = true;
	ref_opts.matmul_path        = MatmulPath::Scalar;

	DualGpuEngine ref_eng, ref_1_eng;
	std::string err;
	RunStats ref_st, ref_1tok;
	CHECK(ref_eng.init(ref_opts, &err) == 0 &&
	      ref_eng.generate(prompt, 6u, ref_st, nullptr, &err) == 0, "single-cpu ref");
	CHECK(ref_1_eng.init(ref_opts, &err) == 0 &&
	      ref_1_eng.generate(prompt, 1u, ref_1tok, nullptr, &err) == 0, "single-cpu 1-tok ref");

	struct Case {
		uint32_t split_layer;
		bool     wire_f32;
		uint64_t expected_handoffs;
	};
	const Case cases[] = {
		{0u, true, 7u},
		{kLoopStart, true, 7u},
		{kLoopStart, false, 7u},
		{kLoopEnd, true, 7u},
		{kLoopStart + 1u, true, 35u},
		{kLoopStart + 1u, false, 35u},
	};
	for (bool metal_primary : {true, false}) {
		for (const Case &c : cases) {
			EngineOptions opts = ref_opts;
			opts.mode        = ExecMode::LayerSplit;
			opts.first_gpu   = metal_primary ? GpuChoice::Metal : GpuChoice::Cpu;
			opts.second_gpu  = metal_primary ? GpuChoice::Cpu : GpuChoice::Metal;
			opts.split_layer = c.split_layer;
			opts.wire_f32    = c.wire_f32;

			DualGpuEngine eng;
			CHECK(eng.init(opts, &err) == 0, "layer-split init");
			RunStats st;
			CHECK(eng.generate(prompt, 6u, st, nullptr, &err) == 0, "layer-split generate");
			CHECK(st.generated_tokens == 6u, "generated 6 tokens");
			CHECK(st.handoff_count == c.expected_handoffs, "handoff_count matches schedule");

			if (c.wire_f32) {
				const float d = max_abs_diff(st.last_logits, ref_st.last_logits);
				std::printf("    engine layer-split L=%u %s wire=f32: logit_diff=%.3e\n",
					    c.split_layer, metal_primary ? "Metal+CPU" : "CPU+Metal",
					    static_cast<double>(d));
				CHECK(st.generated_ids == ref_st.generated_ids,
				      "layer-split FP32 greedy tokens match single-cpu");
				CHECK(d <= kExactTol, "layer-split FP32 logits match single-cpu");
			} else {
				DualGpuEngine eng1;
				RunStats st1;
				CHECK(eng1.init(opts, &err) == 0 &&
				      eng1.generate(prompt, 1u, st1, nullptr, &err) == 0, "layer-split f16 1-tok");
				const float d16 = max_abs_diff(st1.last_logits, ref_1tok.last_logits);
				std::printf("    engine layer-split L=%u %s wire=f16: prefill_diff=%.3e\n",
					    c.split_layer, metal_primary ? "Metal+CPU" : "CPU+Metal",
					    static_cast<double>(d16));
				CHECK(d16 <= 5e-2f, "layer-split FP16 prefill logits match single-cpu");
			}
		}
		/* Staged fallback (--force-staged) parity at loop_start (solo prefill pipe) and mid-core */
		for (uint32_t split_l : {kLoopStart, kLoopStart + 1u}) {
			EngineOptions ls_staged = ref_opts;
			ls_staged.mode         = ExecMode::LayerSplit;
			ls_staged.first_gpu    = metal_primary ? GpuChoice::Metal : GpuChoice::Cpu;
			ls_staged.second_gpu   = metal_primary ? GpuChoice::Cpu : GpuChoice::Metal;
			ls_staged.split_layer  = split_l;
			ls_staged.wire_f32     = true;
			ls_staged.force_staged = true;

			DualGpuEngine eng_st;
			RunStats st_st;
			CHECK(eng_st.init(ls_staged, &err) == 0 &&
			      eng_st.generate(prompt, 6u, st_st, nullptr, &err) == 0,
			      "layer-split force-staged generate");
			CHECK(!st_st.shared_zero_copy, "layer-split force-staged disables zero-copy");
			CHECK(st_st.generated_ids == ref_st.generated_ids,
			      "layer-split force-staged tokens match single-cpu");
			CHECK(max_abs_diff(st_st.last_logits, ref_st.last_logits) <= kExactTol,
			      "layer-split force-staged logits match single-cpu");
		}

		/* Batched multi-slot parity at loop_start and mid-core */
		const std::vector<std::vector<int32_t>> prompts = {
			std::vector<int32_t>(kSeq.begin(), kSeq.begin() + 9),
			{8, 30, 4, 19, 12},
		};
		EngineOptions bref = ref_opts;
		bref.prefill_chunk  = 4u;
		bref.max_batch_size = 2u;
		std::vector<RunStats> ref_batch;
		CHECK(run_batched_prompts_metal(bref, prompts, 4u, ref_batch, &err) == 0, "cpu batched");

		for (uint32_t split_l : {kLoopStart, kLoopStart + 1u}) {
			EngineOptions bls = bref;
			bls.mode        = ExecMode::LayerSplit;
			bls.first_gpu   = metal_primary ? GpuChoice::Metal : GpuChoice::Cpu;
			bls.second_gpu  = metal_primary ? GpuChoice::Cpu : GpuChoice::Metal;
			bls.split_layer = split_l;
			bls.wire_f32    = true;

			std::vector<RunStats> ls_batch;
			CHECK(run_batched_prompts_metal(bls, prompts, 4u, ls_batch, &err) == 0,
			      "layer-split batched");
			for (size_t i = 0u; i < prompts.size(); i++) {
				CHECK(ls_batch[i].generated_ids == ref_batch[i].generated_ids,
				      "batched layer-split tokens match single-cpu");
				CHECK(max_abs_diff(ls_batch[i].last_logits, ref_batch[i].last_logits) <= kExactTol,
				      "batched layer-split logits match single-cpu");
			}
		}
	}

	unlink(p.c_str());
	std::printf("  [PASS] Metal+CPU & CPU+Metal DualGpuEngine LayerSplit (auto, loop_start/end, mid-core, batched)\n");
}

/* ------------------------------------------------------------------------ */
/* Paged / quantized KV and copy-on-write prefix snapshots                    */
/* ------------------------------------------------------------------------ */

constexpr uint32_t kHd32 = 32u; /* quantized KV rows need head_dim % 32 == 0 */

std::vector<int32_t> lcg_ids(uint32_t n, uint32_t seed)
{
	std::vector<int32_t> ids(n);
	uint32_t x = seed * 2654435761u + 1u;
	for (int32_t &id : ids) {
		x  = x * 1664525u + 1013904223u;
		id = static_cast<int32_t>((x >> 16) % (kVocab - 1u));
	}
	return ids;
}

int load_pair_kv(const std::string &path, Loaded &m, const KvPoolConfig &kv, bool with_cpu)
{
	std::string err;
	int rc = open_model_store(path, m.store, &err);
	if (rc != 0)
		return rc;
	rc = m.store->parse_model_config(m.cfg, &err);
	if (rc != 0)
		return rc;
	m.gpu = create_inkling2_metal_backend(nullptr);
	if (!m.gpu)
		return -ENODEV;
	rc = m.gpu->set_matmul_path(MatmulPath::Scalar);
	if (rc != 0)
		return rc;
	rc = m.gpu->load_model(*m.store, m.cfg, 0u, m.cfg.n_layers, true, true);
	if (rc == 0)
		rc = m.gpu->alloc_state_paged(kv);
	if (rc != 0 || !with_cpu)
		return rc;
	m.cpu = create_inkling2_cpu_backend();
	rc = m.cpu->load_model(*m.store, m.cfg, 0u, m.cfg.n_layers, true, true);
	return rc != 0 ? rc : m.cpu->alloc_state_paged(kv);
}

/*
 * Metal against the CPU backend with the same quantized cache. Both quantize with the same codec, but a
 * rounding tie flipped by FP noise moves a whole quantization step, so (like the matrix-core paths) the
 * comparison passes when most seeds agree; a defective kernel disagrees on every seed.
 */
void test_metal_quantized_kv_parity()
{
	struct Fmt {
		const char *name;
		KvCacheType k, v;
		float       tol;
	};
	const Fmt fmts[] = {{"bf16", KvCacheType::BF16, KvCacheType::BF16, 1e-2f},
			    {"f8_e4m3", KvCacheType::F8_E4M3, KvCacheType::F8_E4M3, 3e-2f},
			    {"q8_0", KvCacheType::Q8_0, KvCacheType::Q8_0, 2e-2f},
			    {"q4_0", KvCacheType::Q4_0, KvCacheType::Q4_0, 5e-2f},
			    {"tq4", KvCacheType::TQ4, KvCacheType::TQ4, 5e-2f},
			    {"tq3", KvCacheType::TQ3, KvCacheType::TQ3, 8e-2f},
			    {"k=q8_0 v=tq4", KvCacheType::Q8_0, KvCacheType::TQ4, 5e-2f},
			    {"k=f8_e4m3 v=tq3", KvCacheType::F8_E4M3, KvCacheType::TQ3, 8e-2f},
			    {"k=bf16 v=tq4", KvCacheType::BF16, KvCacheType::TQ4, 5e-2f},
			    {"k=q8_0 v=q4_0", KvCacheType::Q8_0, KvCacheType::Q4_0, 5e-2f},
			    {"k=f16 v=q8_0", KvCacheType::F16, KvCacheType::Q8_0, 2e-2f}};
	constexpr uint32_t kTokens = 20u;
	for (const Fmt &f : fmts) {
		size_t agree = 0u;
		float  worst_agreeing = 0.0f;
		for (uint32_t seed : kSeeds) {
			const std::string p = tmp_path("qkv");
			CHECK(!write_model(p, seed, false, kPasses, false, kParityRmsEps, kHd32).empty(), "write model");
			KvPoolConfig kv{};
			kv.max_seq_len = 64u;
			kv.max_slots   = 2u;
			kv.kv_type_k   = f.k;
			kv.kv_type_v   = f.v;
			Loaded m;
			const int lrc = load_pair_kv(p, m, kv, true);
			unlink(p.c_str());
			CHECK(lrc == 0, "load CPU and Metal with the same KV types");
			const std::vector<int32_t> ids = lcg_ids(kTokens, seed);
			float worst = 0.0f;
			std::vector<float> want, got, chunk;
			for (uint32_t t = 0u; t < kTokens; t++) {
				CHECK(step(*m.cpu, kLayers, kVocab, ids, t, t + 1u, 0u, want) == 0, "CPU decode");
				CHECK(step(*m.gpu, kLayers, kVocab, ids, t, t + 1u, 0u, got) == 0, "Metal decode");
				worst = std::max(worst, max_abs_diff(got, want));
			}
			/* A chunked prefill reads every key back through the cache exactly like decode does. */
			const uint32_t cuts[] = {0u, 3u, 9u, kTokens};
			for (size_t i = 0u; i + 1u < 4u; i++)
				CHECK(step(*m.gpu, kLayers, kVocab, ids, cuts[i], cuts[i + 1u], 1u, chunk) == 0,
				      "Metal chunked prefill");
			worst = std::max(worst, max_abs_diff(chunk, want));
			CHECK(m.gpu->sync() == 0, "sync");
			if (worst <= f.tol) {
				agree++;
				worst_agreeing = std::max(worst_agreeing, worst);
			}
		}
		std::printf("    Metal vs CPU, KV %-14s %zu of %zu seeds agree within %.0e (largest agreeing %.3e)\n",
			    f.name, agree, kNumSeeds, static_cast<double>(f.tol), static_cast<double>(worst_agreeing));
		CHECK(agree >= kMatrixCoreMinAgree, "Metal quantized KV matches the CPU backend on most seeds");
	}
	std::printf("  [PASS] Metal paged BF16 / F8_E4M3 / Q8_0 / Q4_0 / TQ4 / TQ3 / mixed KV decode + chunked prefill == CPU backend\n");
}

void test_metal_cow_prefix_snapshots()
{
	const std::string p = tmp_path("cow");
	CHECK(!write_model(p, 53u, false, kPasses, false, 1e-6f, kHd32).empty(), "write model");
	const std::vector<int32_t> ids = lcg_ids(48u, 9u);
	const KvCacheType kts[] = {KvCacheType::F16, KvCacheType::BF16, KvCacheType::F8_E4M3,
				   KvCacheType::Q8_0, KvCacheType::Q4_0, KvCacheType::TQ4, KvCacheType::TQ3};

	for (KvCacheType kt : kts) {
		KvPoolConfig kv{};
		kv.max_seq_len = 64u;
		kv.max_slots   = 2u;
		kv.kv_type_k   = kt;
		kv.kv_type_v   = kt;
		Loaded m;
		CHECK(load_pair_kv(p, m, kv, false) == 0, "load");
		ComputeBackend &be = *m.gpu;
		CHECK(be.kv_pool_stats().total_blocks == 8u, "pool = 2 slots * 4 blocks");

		/* Slot 0: 40 tokens in one chunk; sealing publishes the two full blocks. */
		std::vector<float> l0;
		CHECK(step(be, kLayers, kVocab, ids, 0u, 40u, 0u, l0) == 0, "slot 0 prefill");
		CHECK(be.commit_full_kv_blocks(0u, ids.data(), 0u, 40u) == 0, "seal blocks");
		KvPoolStats ps = be.kv_pool_stats();
		CHECK(ps.used_blocks == 3u && ps.shared_block_hits == 0u, "3 blocks held, nothing shared yet");

		StateSnapshot snap;
		CHECK(be.capture_state_snapshot_slot(0u, 40u, 0u, snap) == 0, "capture");
		StateSnapshotHeader hdr{};
		std::memcpy(&hdr, snap.payload.data(), sizeof(hdr));
		CHECK(snap.seq_len == 40u && hdr.magic == kSnapMagicMetal && hdr.seq_len == 40u &&
			      hdr.kv_type_k == static_cast<uint32_t>(kt) && hdr.kv_type_v == static_cast<uint32_t>(kt),
		      "snapshot header names the backend, length and KV types");

		/* Slot 1 shares the two sealed blocks and copies only the tail block. */
		uint32_t matched = 0u;
		CHECK(be.match_and_pin_prefix_blocks(1u, ids.data(), 40u, matched) == 0 && matched == 32u,
		      "two full blocks match");
		CHECK(be.kv_pool_stats().shared_block_hits == 2u, "two shared-block hits");
		CHECK(be.restore_state_snapshot_slot(1u, snap, 40u, matched >> kKvBlockShift) == 0, "restore");
		CHECK(be.kv_pool_stats().used_blocks == 4u, "shared blocks are not copied: one private tail block");

		/* A forward never writes a shared (immutable) block. */
		const int32_t tok0 = ids[16];
		CHECK(be.embed_tokens(&tok0, 1u) == 0, "embed");
		CHECK(be.run_layer_range_slot(0u, kLayers, 1u, 16u, 1u) == -EINVAL,
		      "write into a shared block is rejected");

		/* Both slots continue identically: the restored state is byte-for-byte the original one. */
		std::vector<float> a, b;
		for (uint32_t t = 40u; t < 46u; t++) {
			CHECK(step(be, kLayers, kVocab, ids, t, t + 1u, 0u, a) == 0 &&
			      step(be, kLayers, kVocab, ids, t, t + 1u, 1u, b) == 0, "continue");
			CHECK(max_abs_diff(a, b) <= 1e-5f, "restored slot continues like the original");
		}

		/* Releasing both slots leaves the sealed blocks warm and nothing in use. */
		be.reset_slot(0u);
		be.reset_slot(1u);
		ps = be.kv_pool_stats();
		CHECK(ps.used_blocks == 0u && ps.warm_blocks == 2u, "slot release: used == 0, sealed blocks warm");

		/* A cold restore (nothing pinned) copies every row and matches a full recompute. */
		CHECK(be.restore_state_snapshot_slot(1u, snap, 40u, 0u) == 0, "cold restore");
		CHECK(step(be, kLayers, kVocab, ids, 40u, 41u, 1u, b) == 0, "continue after the cold restore");
		Loaded cold;
		KvPoolConfig kv1 = kv;
		kv1.max_slots    = 1u;
		CHECK(load_pair_kv(p, cold, kv1, false) == 0, "reference");
		std::vector<float> r;
		CHECK(step(*cold.gpu, kLayers, kVocab, ids, 0u, 41u, 0u, r) == 0, "full recompute");
		CHECK(max_abs_diff(b, r) <= 1e-3f, "cold-restored slot == full recompute");
		be.reset_slot(1u);
		CHECK(be.kv_pool_stats().used_blocks == 0u, "clean");

		/* Malformed snapshots are rejected before anything is modified. */
		StateSnapshot bad = snap;
		bad.payload[0] ^= 0x5Au;
		CHECK(be.restore_state_snapshot_slot(1u, bad, 40u, 0u) == -EINVAL, "wrong magic");
		bad = snap;
		bad.payload.pop_back();
		CHECK(be.restore_state_snapshot_slot(1u, bad, 40u, 0u) == -EINVAL, "truncated payload");
		CHECK(be.restore_state_snapshot_slot(1u, snap, 32u, 0u) == -EINVAL,
		      "recurrent state only restores at the captured length");
		CHECK(be.kv_pool_stats().used_blocks == 0u, "rejections allocate nothing");
		CHECK(be.capture_state_snapshot_slot(1u, 8u, 0u, snap) == -EINVAL, "capture of an empty slot");
		CHECK(be.sync() == 0, "sync");
	}
	unlink(p.c_str());
	std::printf("  [PASS] Metal CoW block sharing + state snapshots (all 7 KV formats, cold + shared restore)\n");
}

} /* namespace */

int main()
{
	std::printf("=== test_engine_inkling2_metal ===\n");
	id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
	if (dev == nil) {
		std::printf("No Metal device available; skipping.\n");
		return 0;
	}
	id<MTLCommandQueue> queue = [dev newCommandQueue];
	id<MTLLibrary> lib = load_test_metal_library(dev);
	if (lib == nil || queue == nil) {
		std::fprintf(stderr, "[FAIL] cannot create the Metal library or queue\n");
		return 1;
	}
	test_nvfp4_dense(dev, queue, lib);
	test_situ_moe(dev, queue, lib);
	test_grouped_situ_moe(dev, queue, lib);
	test_situ_registry_contract(dev, lib);
	test_fused_copy_bank_and_prep_commit(dev, queue, lib);
	test_attention_kernels(dev, queue, lib);
	[lib release];
	[queue release];
	[dev release];

	test_scalar_parity();
	test_matrix_core_paths();
	test_metal_cpu_expert_split_parity();
	test_metal_cpu_layer_split_parity();
	test_rejections();
	test_metal_quantized_kv_parity();
	test_metal_cow_prefix_snapshots();
	test_engine_single_metal_generate();
	test_engine_metal_expert_split();
	test_engine_metal_layer_split();
	if (g_fails) {
		std::printf("test_engine_inkling2_metal: %d FAILED\n", g_fails);
		return 1;
	}
	std::printf("=== ALL test_engine_inkling2_metal PASSED ===\n");
	return 0;
}
