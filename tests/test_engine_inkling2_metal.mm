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

#include "backend.h"
#include "kernels/metal_params.h"
#include "ggml_dequant.h"
#include "inkling2_synth.h"
#include "metal_quant_ops.h"
#include "model_config.h"
#include "model_store.h"
#include "quant_format.h"
#include "scheduler.h"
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
		const MetalQuantOps *ops = reg.find_ops(f);
		CHECK(ops == nullptr || ops->encode_moe_gate_up_situ == nullptr,
		      "only the GGML handler offers SiTU");
	}
	const MetalQuantOps *ggml = reg.find_ops(WeightFormat::GgmlBlock);
	CHECK(ggml != nullptr && ggml->encode_moe_gate_up_situ != nullptr, "GGML handler offers SiTU");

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
	uint32_t n, pos, H, Hkv, hd, R, window, rows, rel_extent;
};

std::vector<uint16_t> random_halves(std::mt19937 &rng, size_t n)
{
	std::uniform_real_distribution<float> u(-1.0f, 1.0f);
	std::vector<uint16_t> v(n);
	for (uint16_t &x : v)
		x = f32_to_f16(u(rng));
	return v;
}

/* Largest |gpu - reference| of ink2_attention for one geometry and key split. */
double attention_diff(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLComputePipelineState> pso,
		      const AttnCase &c, uint32_t split, bool *ran)
{
	std::mt19937 rng(1234u + c.pos);
	const uint32_t kvd = c.Hkv * c.hd;
	const std::vector<float> q = random_floats(rng, static_cast<size_t>(c.n) * c.H * c.hd, 1.0f);
	const std::vector<float> rel = random_floats(rng, static_cast<size_t>(c.n) * c.H * c.R, 1.0f);
	const std::vector<float> sink = random_floats(rng, static_cast<size_t>(c.n) * c.H, 2.0f);
	const std::vector<float> gate = random_floats(rng, static_cast<size_t>(c.n) * c.H * c.hd, 2.0f);
	const std::vector<float> bias = random_floats(rng, static_cast<size_t>(c.rel_extent) * c.R, 0.5f);
	const std::vector<uint16_t> kc = random_halves(rng, static_cast<size_t>(c.n) * kvd);
	const std::vector<uint16_t> vc = random_halves(rng, static_cast<size_t>(c.n) * kvd);
	const std::vector<uint16_t> kr = random_halves(rng, static_cast<size_t>(c.rows) * kvd);
	const std::vector<uint16_t> vr = random_halves(rng, static_cast<size_t>(c.rows) * kvd);

	id<MTLBuffer> bq = upload_vec(dev, q), brel = upload_vec(dev, rel), bsink = upload_vec(dev, sink);
	id<MTLBuffer> bgate = upload_vec(dev, gate), bbias = upload_vec(dev, bias);
	id<MTLBuffer> bkc = upload_vec(dev, kc), bvc = upload_vec(dev, vc);
	id<MTLBuffer> bkr = upload_vec(dev, kr), bvr = upload_vec(dev, vr);
	id<MTLBuffer> bout = alloc(dev, static_cast<size_t>(c.n) * c.H * c.hd * sizeof(float));

	Ink2AttnParams ap{};
	ap.n = c.n;
	ap.pos = c.pos;
	ap.H = c.H;
	ap.Hkv = c.Hkv;
	ap.hd = c.hd;
	ap.R = c.R;
	ap.window = c.window;
	ap.rows = c.rows;
	ap.rel_extent = c.rel_extent;
	ap.scale = 1.0f / std::sqrt(static_cast<float>(c.hd));
	ap.split = split;
	*ran = run_gpu(queue, [&](id<MTLComputeCommandEncoder> enc) {
		[enc setComputePipelineState:pso];
		id<MTLBuffer> bufs[] = {bq, brel, bsink, bgate, bkc, bvc, bkr, bvr, bbias, bout};
		for (NSUInteger i = 0u; i < 10u; i++)
			[enc setBuffer:bufs[i] offset:0 atIndex:i];
		[enc setBytes:&ap length:sizeof(ap) atIndex:10];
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
				const uint16_t *krow = (j >= c.pos) ? &kc[static_cast<size_t>(j - c.pos) * kvd + g * c.hd]
								    : &kr[static_cast<size_t>(j % c.rows) * kvd + g * c.hd];
				double dp = 0.0;
				for (uint32_t d = 0u; d < c.hd; d++)
					dp += static_cast<double>(q[th * c.hd + d]) * static_cast<double>(f16_to_f32(krow[d]));
				double sc = dp * static_cast<double>(ap.scale);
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
			std::vector<double> acc(c.hd, 0.0);
			for (size_t i = 0u; i < s.size(); i++) {
				const double w = std::exp(s[i] - m);
				denom += w;
				const uint32_t j = j0 + static_cast<uint32_t>(i);
				const uint16_t *vrow = (j >= c.pos) ? &vc[static_cast<size_t>(j - c.pos) * kvd + g * c.hd]
								    : &vr[static_cast<size_t>(j % c.rows) * kvd + g * c.hd];
				for (uint32_t d = 0u; d < c.hd; d++)
					acc[d] += w * static_cast<double>(f16_to_f32(vrow[d]));
			}
			for (uint32_t d = 0u; d < c.hd; d++) {
				const double gt = gate[th * c.hd + d];
				want[th * c.hd + d] = static_cast<float>(acc[d] / denom / (1.0 + std::exp(-gt)));
			}
		}
	}
	const Diff d = diff_of(read_floats(bout, want.size()), want);
	for (id<MTLBuffer> b : {bq, brel, bsink, bgate, bbias, bkc, bvc, bkr, bvr, bout})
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
	 * 32-key blocks, the window edge, ring wrap-around and the chunk / cache boundary. */
	const AttnCase cases[] = {
		{"decode, full attention, 201 keys", 1u, 200u, 6u, 2u, 128u, 16u, 0u, 256u, 150u},
		{"decode, window 100 on a 100-row ring past a wrap", 1u, 300u, 6u, 2u, 128u, 16u, 100u, 100u, 1024u},
		{"chunk of 40 across cache and chunk keys", 40u, 75u, 6u, 2u, 128u, 16u, 64u, 64u, 48u},
		{"hd 20, R 3, 3 tokens", 3u, 90u, 4u, 2u, 20u, 3u, 0u, 128u, 60u},
		{"hd 256, R 64, window 50", 2u, 70u, 2u, 1u, 256u, 64u, 50u, 64u, 40u},
	};
	double worst = 0.0;
	for (const AttnCase &c : cases) {
		double case_worst = 0.0;
		for (uint32_t split : {1u, 2u, 4u, 8u}) {
			bool ran = false;
			const double d = attention_diff(dev, queue, pso, c, split, &ran);
			CHECK(ran, "attention kernel executes");
			case_worst = std::max(case_worst, d);
		}
		std::printf("    attention %-52s max |gpu - ref| over splits 1/2/4/8 = %.3e\n", c.name, case_worst);
		CHECK(case_worst < 5e-5, "ink2_attention matches the reference for every key split");
		worst = std::max(worst, case_worst);
	}
	[pso release];

	/* ink2_kv_commit: the newest token wins every ring row and rows beyond the chunk stay untouched. */
	id<MTLFunction> cfn = [lib newFunctionWithName:@"ink2_kv_commit"];
	CHECK(cfn != nil, "ink2_kv_commit is in the library");
	id<MTLComputePipelineState> cpso = [dev newComputePipelineStateWithFunction:cfn error:&err];
	[cfn release];
	CHECK(cpso != nil, "ink2_kv_commit pipeline");
	struct CommitCase { uint32_t n, pos, rows; };
	for (const CommitCase &cc : {CommitCase{50u, 30u, 16u}, CommitCase{5u, 14u, 16u}, CommitCase{16u, 0u, 16u}}) {
		const uint32_t kvd = 8u;
		std::mt19937 rng(77u + cc.n);
		const std::vector<uint16_t> kc = random_halves(rng, static_cast<size_t>(cc.n) * kvd);
		const std::vector<uint16_t> vc = random_halves(rng, static_cast<size_t>(cc.n) * kvd);
		std::vector<uint16_t> kr(static_cast<size_t>(cc.rows) * kvd, 0x7bffu), vr = kr; /* sentinel: 65504 */
		id<MTLBuffer> bkc = upload_vec(dev, kc), bvc = upload_vec(dev, vc);
		id<MTLBuffer> bkr = upload_vec(dev, kr), bvr = upload_vec(dev, vr);
		Ink2CommitParams cp{};
		cp.pos = cc.pos;
		cp.kvd = kvd;
		cp.rows = cc.rows;
		cp.t0 = cc.n > cc.rows ? cc.n - cc.rows : 0u;
		cp.n_write = cc.n - cp.t0;
		const bool ok = run_gpu(queue, [&](id<MTLComputeCommandEncoder> enc) {
			[enc setComputePipelineState:cpso];
			[enc setBuffer:bkc offset:0 atIndex:0];
			[enc setBuffer:bvc offset:0 atIndex:1];
			[enc setBuffer:bkr offset:0 atIndex:2];
			[enc setBuffer:bvr offset:0 atIndex:3];
			[enc setBytes:&cp length:sizeof(cp) atIndex:4];
			[enc dispatchThreads:MTLSizeMake(cp.n_write * kvd, 1u, 1u)
			    threadsPerThreadgroup:MTLSizeMake(8u, 1u, 1u)];
			return 0;
		});
		CHECK(ok, "kv commit executes");
		std::vector<uint16_t> want_k = kr, want_v = vr;
		for (uint32_t t = cp.t0; t < cc.n; t++)
			for (uint32_t i = 0u; i < kvd; i++) {
				want_k[static_cast<size_t>((cc.pos + t) % cc.rows) * kvd + i] = kc[static_cast<size_t>(t) * kvd + i];
				want_v[static_cast<size_t>((cc.pos + t) % cc.rows) * kvd + i] = vc[static_cast<size_t>(t) * kvd + i];
			}
		const uint16_t *gk = static_cast<const uint16_t *>([bkr contents]);
		const uint16_t *gv = static_cast<const uint16_t *>([bvr contents]);
		CHECK(std::equal(want_k.begin(), want_k.end(), gk) && std::equal(want_v.begin(), want_v.end(), gv),
		      "ring rows hold the newest chunk tokens and nothing else");
		for (id<MTLBuffer> b : {bkc, bvc, bkr, bvr})
			[b release];
	}
	[cpso release];
	std::printf("  [PASS] ink2_attention (split 1/2/4/8, worst %.3e) and ink2_kv_commit ring semantics\n", worst);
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

	/* A 13-token prefill is matrix-core eligible (>= 8 tokens): half operands, FP32 accumulation. */
	const uint32_t T = static_cast<uint32_t>(kSeq.size());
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
	const MatmulPath paths[] = {MatmulPath::Wmma, MatmulPath::Mpp, MatmulPath::Auto};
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
		for (uint32_t seed : kSeeds) {
			float diff = 0.0f;
			double cos = 0.0;
			CHECK(run_matrix_core(seed, path, diff, cos, &active), "matrix-core prefill runs");
			CHECK(std::isfinite(diff) && cos > 0.5, "matrix-core logits are finite and correlated with the CPU oracle");
			min_cos = std::min(min_cos, cos);
			if (diff <= kMatrixCoreTol) {
				agree++;
				worst_agreeing = std::max(worst_agreeing, diff);
			}
		}
		std::printf("    --matmul-path %s (runs as %s): %zu of %zu seeds within %.2f of the CPU oracle "
			    "(largest agreeing difference %.3e), lowest cosine %.4f\n",
			    matmul_path_name(path), active, agree, kNumSeeds, static_cast<double>(kMatrixCoreTol),
			    static_cast<double>(worst_agreeing), min_cos);
		CHECK(agree >= kMatrixCoreMinAgree, "matrix-core prefill stays close to the CPU oracle on most seeds");
	}
	std::printf("  [PASS] Metal Inkling 2 matrix-core paths stay close to the CPU oracle\n");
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
	CHECK(be->load_model(*store, cfg, 0u, 3u, true, false) == -ENOTSUP, "partial layer ranges are rejected");
	ExpertSlice slice{};
	slice.experts_only = true;
	CHECK(be->load_model(*store, cfg, 0u, kLayers, true, true, slice) == -ENOTSUP, "expert slices are rejected");
	ModelConfig dense = cfg;
	dense.arch = ArchKind::Llama;
	CHECK(be->load_model(*store, dense, 0u, kLayers, true, true) == -EINVAL, "non-Inkling 2 configs are rejected");
	CHECK(be->alloc_state_paged(KvPoolConfig{16u, 1u, 0u, KvCacheType::F16, KvCacheType::F16}) == -EINVAL,
	      "state needs a loaded model");
	CHECK(be->load_model(*store, cfg, 0u, kLayers, true, true) == 0, "full load");
	KvPoolConfig kv{};
	kv.max_seq_len = 32u;
	kv.max_slots   = 2u;
	kv.kv_type_k   = KvCacheType::Q8_0;
	CHECK(be->alloc_state_paged(kv) == -ENOTSUP, "quantized KV is rejected");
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
	CHECK(be->run_layer_range_slot(0u, 3u, 0u, 0u, 3u) == -ENOTSUP, "partial forward rejected");
	CHECK(be->run_layer_range_slot(0u, kLayers, 2u, 0u, 3u) == -EINVAL, "slot out of range");
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 0u, 4u) == -EINVAL, "more tokens than embedded");
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 30u, 3u) == -EINVAL, "past the context");
	std::vector<float> logits(kVocab);
	CHECK(be->final_norm_and_lm_head(3u, true, logits.data()) == -EINVAL, "head before any forward");
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 0u, 3u) == 0, "forward");
	CHECK(be->final_norm_and_lm_head(4u, true, logits.data()) == -EINVAL, "head beyond the hidden rows");
	CHECK(be->final_norm_and_lm_head(3u, true, nullptr) == -EINVAL, "null logits");
	CHECK(be->final_norm_and_lm_head(3u, true, logits.data()) == 0, "head");
	const BatchItem dup[2] = {{0u, 3u}, {0u, 4u}};
	CHECK(be->embed_tokens(ids, 2u) == 0, "embed pair");
	CHECK(be->run_layer_range_batched(0u, kLayers, dup, 2u) == -EINVAL, "duplicate slots are rejected");
	CHECK(be->snapshot_recurrent_state() == -ENOTSUP, "no recurrent snapshots");
	CHECK(be->write_hidden_to_shared(nullptr, 0u, 1u, true) == -ENOTSUP, "no hidden transport");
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

	/* Multi-backend topologies stay rejected: Inkling 2 runs only on single-cpu, single-metal or single-hip. */
	const std::string q = tmp_path("eng_split");
	CHECK(!write_model(q, 31u).empty(), "write model");
	EngineOptions opts{};
	opts.model_path  = q;
	opts.mode        = ExecMode::LayerSplit;
	opts.context_len = 32u;
	DualGpuEngine bad;
	std::string err;
	CHECK(bad.init(opts, &err) == -ENOTSUP, "layer-split is rejected for inkling2_loop");
	CHECK(err.find("single-metal") != std::string::npos, "the rejection names single-metal");
	unlink(q.c_str());
	std::printf("  [PASS] single-metal engine greedy generation == single-cpu on %u of %u seeds\n", agree,
		    kEngineSeeds);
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
	test_situ_registry_contract(dev, lib);
	test_attention_kernels(dev, queue, lib);
	[lib release];
	[queue release];
	[dev release];

	test_scalar_parity();
	test_matrix_core_paths();
	test_rejections();
	test_engine_single_metal_generate();
	if (g_fails) {
		std::printf("test_engine_inkling2_metal: %d FAILED\n", g_fails);
		return 1;
	}
	std::printf("=== ALL test_engine_inkling2_metal PASSED ===\n");
	return 0;
}
