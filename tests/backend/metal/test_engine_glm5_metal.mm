/*
 * Cinder: tests/test_engine_glm5_metal.mm
 *
 * Apple Silicon Metal parity suite for GLM-5.3-Flash (ArchKind::Glm5Next): engine/kernels/glm5_ops.metal and the
 * Glm5Next wiring of MetalBackend, against the FP32 host references of engine/glm5_model.{h,cpp} and CpuRefBackend.
 *   - Direct kernel checks:
 *       glm5_mhc_pre / glm5_mhc_post      generalized mHC: flat-stream projection, gates, Sinkhorn mix, collapse
 *       kda_gate_prep / kda_conv_silu     decay gate, beta, causal q | k | v convolution (single slot, batched,
 *                                         history ring) / kda_l2norm_qk / kda_output_gate
 *       kda_decode_step                   the delta-rule recurrence (single slot, batched, history ring)
 *       kda_chunk_wy_prep + state_out     the chunked (C = 32) WY prefill, state carried across calls
 *       dsa_idx_prep / dsa_pool_blocks    indexer key LayerNorm + RoPE rows, index_kpool compression
 *       dsa_select_blocks                 top-k block selection (ties, tail, dense sentinel, many tiles)
 *       mla_decode_sparse_splitk_p1       absorbed MLA over the selected keys + dense p2 merge (1-5 splits)
 *   - Synthetic Glm5Next checkpoints (original and mlx-lm layouts, F32 and MLX 4-bit; NoPE and a RoPE branch;
 *     dense and sparse DSA regimes; 4 and 2 mHC streams; clamped SwiGLU) run on MetalBackend across the Scalar,
 *     Wmma and Mpp matmul paths and checked against CpuRefBackend: one-shot / chunked / single-token prefill,
 *     batched decode, state snapshots, expert-split, layer-state transfer (Metal <-> Metal and CPU -> Metal),
 *     recurrent rollback + zero-replay history, latent KV cache types, and the embedded and the standalone
 *     [0, 0) MTP block.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "quant/ggml_dequant.h"
#include "core/glm5_model.h"
#include "base/json.h"
#ifndef CINDER_LIVE_HIP_TEST
#include "shared/metal_params.h"
#endif
#include "backend/common/kv_block_pool.h"
#ifndef CINDER_LIVE_HIP_TEST
#include "metal_ops_embedded.inc"
#endif
#include "core/mla_model.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "runtime/scheduler/scheduler.h"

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
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;

namespace {

int g_fails = 0;
/* Largest |got - ref| / max(1, max|ref|) seen by logits_match since the caller last reset it. */
double g_worst_rel = 0.0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
			g_fails++;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

#ifdef CINDER_LIVE_HIP_TEST
std::string test_env_or(const char *name, const char *fallback)
{
	const char *v = std::getenv(name);
	return (v && v[0]) ? std::string(v) : std::string(fallback);
}
#endif

std::unique_ptr<ComputeBackend> create_primary_gpu_backend()
{
#ifdef CINDER_LIVE_HIP_TEST
	return create_hip_backend(test_env_or("CINDER_HIP_LIB", ""),
				  test_env_or("CINDER_HSACO", ""));
#else
	return create_metal_backend(nullptr);
#endif
}

#ifdef CINDER_LIVE_HIP_TEST
constexpr const char *kPrimaryName        = "HIP";
constexpr const char *kPrimaryBackendName = "HipBackend";
constexpr const char *kPairLabel          = "HIP+Metal";
constexpr const char *kSingleLabel        = "single-hip";
constexpr const char *kPrimarySuiteTag    = "test_engine_glm5_hip";
constexpr ExecMode    kPrimarySingle      = ExecMode::SingleHip;
constexpr GpuChoice   kPrimaryGpu         = GpuChoice::Hip;
constexpr GpuChoice   kPartnerGpu         = GpuChoice::Metal;
#else
constexpr const char *kPrimaryName        = "Metal";
constexpr const char *kPrimaryBackendName = "MetalBackend";
constexpr const char *kPairLabel          = "Metal+CPU";
constexpr const char *kSingleLabel        = "single-metal";
constexpr const char *kPrimarySuiteTag    = "test_engine_glm5_metal";
constexpr ExecMode    kPrimarySingle      = ExecMode::SingleMetal;
constexpr GpuChoice   kPrimaryGpu         = GpuChoice::Metal;
constexpr GpuChoice   kPartnerGpu         = GpuChoice::Cpu;
#endif

#ifndef CINDER_LIVE_HIP_TEST

/* ------------------------------------------------------------------------ */
/* Metal helpers                                                            */
/* ------------------------------------------------------------------------ */

struct Gpu {
	id<MTLDevice>       dev   = nil;
	id<MTLCommandQueue> queue = nil;
	id<MTLLibrary>      lib   = nil;
};

/* The prebuilt metallib (the sources MetalBackend loads); falls back to the embedded MSL. */
id<MTLLibrary> load_test_metal_library(id<MTLDevice> dev)
{
	const char *candidates[] = {"build/engine/metal_ops.metallib", "engine/metal_ops.metallib"};
	for (const char *c : candidates) {
		if (access(c, R_OK) != 0)
			continue;
		NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:c]];
		NSError *err = nil;
		id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
		if (lib != nil)
			return lib;
	}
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

/* Owning MTLBuffer. */
class Buf {
public:
	Buf() = default;
	explicit Buf(id<MTLBuffer> b) : b_(b) {}
	Buf(Buf &&o) noexcept : b_(o.b_) { o.b_ = nil; }
	Buf &operator=(Buf &&o) noexcept
	{
		if (this != &o) {
			if (b_ != nil)
				[b_ release];
			b_ = o.b_;
			o.b_ = nil;
		}
		return *this;
	}
	Buf(const Buf &) = delete;
	Buf &operator=(const Buf &) = delete;
	~Buf()
	{
		if (b_ != nil)
			[b_ release];
	}
	id<MTLBuffer> get() const { return b_; }
	void *ptr() const { return [b_ contents]; }
	template <typename T>
	std::vector<T> read(size_t n) const
	{
		const T *p = static_cast<const T *>([b_ contents]);
		return std::vector<T>(p, p + n);
	}

private:
	id<MTLBuffer> b_ = nil;
};

template <typename T>
Buf upload_vec(const Gpu &g, const std::vector<T> &v)
{
	const size_t bytes = std::max<size_t>(v.size() * sizeof(T), 16u);
	id<MTLBuffer> b = [g.dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
	std::memset([b contents], 0, bytes);
	if (!v.empty())
		std::memcpy([b contents], v.data(), v.size() * sizeof(T));
	return Buf(b);
}

Buf alloc_buf(const Gpu &g, size_t bytes, uint8_t fill = 0u)
{
	bytes = std::max<size_t>(bytes, 16u);
	id<MTLBuffer> b = [g.dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
	std::memset([b contents], fill, bytes);
	return Buf(b);
}

/* Owning compute pipeline state of one library function; valid() is false when the kernel is missing. */
class Pso {
public:
	Pso(const Gpu &g, const char *name)
	{
		id<MTLFunction> fn = [g.lib newFunctionWithName:[NSString stringWithUTF8String:name]];
		if (fn == nil) {
			std::fprintf(stderr, "kernel '%s' not found in the Metal library\n", name);
			return;
		}
		NSError *err = nil;
		pso_ = [g.dev newComputePipelineStateWithFunction:fn error:&err];
		[fn release];
		if (pso_ == nil)
			std::fprintf(stderr, "PSO '%s' failed: %s\n", name,
				     err != nil ? [[err localizedDescription] UTF8String] : "unknown error");
	}
	Pso(const Pso &) = delete;
	Pso &operator=(const Pso &) = delete;
	~Pso()
	{
		if (pso_ != nil)
			[pso_ release];
	}
	bool valid() const { return pso_ != nil; }
	id<MTLComputePipelineState> get() const { return pso_; }

private:
	id<MTLComputePipelineState> pso_ = nil;
};

/* Runs `fn(enc)` in one compute pass and waits; false on any Metal error. */
template <typename Fn>
bool run_gpu(const Gpu &g, Fn fn)
{
	bool ok = true;
	@autoreleasepool {
		id<MTLCommandBuffer> cb = [g.queue commandBuffer];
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

void dispatch_1d(id<MTLComputeCommandEncoder> enc, const Pso &pso, uint32_t count)
{
	const NSUInteger tg = std::min<NSUInteger>(256u, [pso.get() maxTotalThreadsPerThreadgroup]);
	[enc dispatchThreads:MTLSizeMake(count, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(tg, count), 1u, 1u)];
}

size_t align16(size_t n)
{
	return (n + 15u) & ~size_t{15u};
}

std::vector<float> rand_vec(std::mt19937 &rng, size_t n, float scale)
{
	std::uniform_real_distribution<float> u(-scale, scale);
	std::vector<float> v(n);
	for (float &x : v)
		x = u(rng);
	return v;
}

/* got within rel_tol * max(1, max|ref|) of ref, elementwise (and finite). */
template <typename R>
bool close_vec(const std::vector<float> &got, const std::vector<R> &ref, double rel_tol, const std::string &what)
{
	if (got.size() != ref.size()) {
		std::fprintf(stderr, "[FAIL] %s: %zu values, expected %zu\n", what.c_str(), got.size(), ref.size());
		g_fails++;
		return false;
	}
	double scale = 1.0, worst = 0.0;
	size_t at = 0u;
	for (size_t i = 0u; i < ref.size(); i++)
		scale = std::max(scale, std::fabs(static_cast<double>(ref[i])));
	for (size_t i = 0u; i < ref.size(); i++) {
		const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
		if (!(d <= worst)) {
			worst = d;
			at = i;
		}
	}
	if (!(worst <= rel_tol * scale)) {
		std::fprintf(stderr, "[FAIL] %s: max |diff| %.3e at element %zu (got %.6g, want %.6g; limit %.3e)\n", what.c_str(), worst,
			     at, static_cast<double>(got[at]), static_cast<double>(ref[at]), rel_tol * scale);
		g_fails++;
		return false;
	}
	return true;
}

/* ------------------------------------------------------------------------ */
/* Generalized mHC                                                          */
/* ------------------------------------------------------------------------ */

void test_mhc_kernels(const Gpu &g)
{
	Pso pre(g, "glm5_mhc_pre"), post(g, "glm5_mhc_post");
	CHECK(pre.valid() && post.valid(), "glm5_mhc_pre / glm5_mhc_post exist");
	struct Case {
		const char *name;
		uint32_t    hc, D, iters, n;
	};
	const Case cases[] = {
		{"hc 4, dim 64, 6 Sinkhorn iterations", 4u, 64u, 6u, 5u},
		{"hc 2, dim 32, 20 iterations", 2u, 32u, 20u, 3u},
		{"hc 3, dim 40 (not a power of two), 1 iteration", 3u, 40u, 1u, 4u},
		{"hc 16 (the kernel limit), dim 24", 16u, 24u, 4u, 2u},
		{"hc 4, d_model 4096 (GLM-5.3-Flash)", 4u, 4096u, 20u, 2u},
	};
	for (const Case &c : cases) {
		const uint32_t hc = c.hc, D = c.D, F = hc * D, rows = (2u + hc) * hc, W = glm5_mhc_inject_width(hc);
		std::mt19937 rng(77u + hc * 131u + D);
		std::vector<float> x = rand_vec(rng, static_cast<size_t>(c.n) * F, 2.0f);
		const std::vector<float> fn = rand_vec(rng, static_cast<size_t>(rows) * F, 2.0f / std::sqrt(static_cast<float>(F)));
		const std::vector<float> base = rand_vec(rng, rows, 1.0f);
		const std::vector<float> norm_w = rand_vec(rng, D, 0.25f);
		std::vector<float> nw(D);
		for (uint32_t i = 0u; i < D; i++)
			nw[i] = 1.0f + norm_w[i];
		const float scale[3] = {0.9f, 0.55f, 1.1f};

		Glm5MhcParams mp;
		mp.hc             = hc;
		mp.dim            = D;
		mp.sinkhorn_iters = c.iters;
		mp.eps            = 1e-6f;
		mp.rms_eps        = 1e-5f;
		std::vector<float> ref_xn(static_cast<size_t>(c.n) * D), ref_inj(static_cast<size_t>(c.n) * W);
		for (uint32_t t = 0u; t < c.n; t++) {
			float pre_g[16], post_g[16], comb[256];
			const float *xt = x.data() + static_cast<size_t>(t) * F;
			glm5_mhc_mix_cpu(xt, fn.data(), base.data(), scale, mp, pre_g, post_g, comb);
			std::vector<float> col(D);
			glm5_mhc_collapse_cpu(xt, pre_g, hc, D, col.data());
			mla_rmsnorm(col.data(), nw.data(), ref_xn.data() + static_cast<size_t>(t) * D, D, mp.rms_eps);
			float *rec = ref_inj.data() + static_cast<size_t>(t) * W;
			std::memcpy(rec, post_g, hc * sizeof(float));
			std::memcpy(rec + hc, comb, hc * hc * sizeof(float));
		}

		Buf bx = upload_vec(g, x), bfn = upload_vec(g, fn), bbase = upload_vec(g, base), bnw = upload_vec(g, nw);
		Buf bxn = alloc_buf(g, static_cast<size_t>(c.n) * D * 4u, 0xFFu), binj = alloc_buf(g, static_cast<size_t>(c.n) * W * 4u, 0xFFu);
		Glm5MhcPreParams pp{};
		pp.n_tokens       = c.n;
		pp.hc             = hc;
		pp.dim            = D;
		pp.sinkhorn_iters = c.iters;
		pp.eps            = mp.eps;
		pp.rms_eps        = mp.rms_eps;
		pp.scale_pre      = scale[0];
		pp.scale_post     = scale[1];
		pp.scale_comb     = scale[2];
		CHECK(run_gpu(g, [&](id<MTLComputeCommandEncoder> enc) {
			[enc setComputePipelineState:pre.get()];
			[enc setBuffer:bx.get() offset:0 atIndex:0];
			[enc setBuffer:bfn.get() offset:0 atIndex:1];
			[enc setBuffer:bbase.get() offset:0 atIndex:2];
			[enc setBuffer:bnw.get() offset:0 atIndex:3];
			[enc setBuffer:bxn.get() offset:0 atIndex:4];
			[enc setBuffer:binj.get() offset:0 atIndex:5];
			[enc setBytes:&pp length:sizeof(pp) atIndex:6];
			[enc dispatchThreadgroups:MTLSizeMake(c.n, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
			return 0;
		}), "glm5_mhc_pre runs");
		if (!close_vec(bxn.read<float>(ref_xn.size()), ref_xn, 5e-5, std::string("glm5_mhc_pre branch input / ") + c.name) ||
		    !close_vec(binj.read<float>(ref_inj.size()), ref_inj, 2e-5, std::string("glm5_mhc_pre inject record / ") + c.name))
			return;

		/* the residual update, in place, from the host's exact record */
		const std::vector<float> branch = rand_vec(rng, static_cast<size_t>(c.n) * D, 1.5f);
		std::vector<float> ref_x = x;
		for (uint32_t t = 0u; t < c.n; t++) {
			const float *rec = ref_inj.data() + static_cast<size_t>(t) * W;
			glm5_mhc_expand_cpu(x.data() + static_cast<size_t>(t) * F, branch.data() + static_cast<size_t>(t) * D, rec, rec + hc, hc, D,
					    ref_x.data() + static_cast<size_t>(t) * F);
		}
		Buf bbr = upload_vec(g, branch), brec = upload_vec(g, ref_inj);
		Glm5MhcPostParams qp{};
		qp.n_tokens = c.n;
		qp.hc       = hc;
		qp.dim      = D;
		CHECK(run_gpu(g, [&](id<MTLComputeCommandEncoder> enc) {
			[enc setComputePipelineState:post.get()];
			[enc setBuffer:bx.get() offset:0 atIndex:0];
			[enc setBuffer:bbr.get() offset:0 atIndex:1];
			[enc setBuffer:brec.get() offset:0 atIndex:2];
			[enc setBytes:&qp length:sizeof(qp) atIndex:3];
			dispatch_1d(enc, post, c.n * D);
			return 0;
		}), "glm5_mhc_post runs");
		if (!close_vec(bx.read<float>(ref_x.size()), ref_x, 2e-5, std::string("glm5_mhc_post / ") + c.name))
			return;
	}
	std::printf("  [PASS] glm5_mhc_pre / glm5_mhc_post (hc 2-16, Sinkhorn depths 1-20, d_model up to 4096)\n");
}

/* ------------------------------------------------------------------------ */
/* Kimi Delta Attention: gates, convolution, norms                          */
/* ------------------------------------------------------------------------ */

void test_kda_gate_norm_kernels(const Gpu &g)
{
	Pso gate(g, "kda_gate_prep"), l2(g, "kda_l2norm_qk"), og(g, "kda_output_gate");
	CHECK(gate.valid() && l2.valid() && og.valid(), "kda_gate_prep / kda_l2norm_qk / kda_output_gate exist");
	for (uint32_t hd : {32u, 128u, 96u}) {
		const uint32_t n = 5u, H = 3u, W = H * hd;
		std::mt19937 rng(300u + hd);
		const float lb = -5.0f;
		std::vector<float> f_raw = rand_vec(rng, static_cast<size_t>(n) * W, 3.0f);
		const std::vector<float> dt_bias = rand_vec(rng, W, 1.0f), a_log = rand_vec(rng, H, 0.7f);
		std::vector<float> b_raw = rand_vec(rng, static_cast<size_t>(n) * H, 3.0f);
		std::vector<float> ref_g(f_raw.size()), ref_b(b_raw.size());
		for (uint32_t t = 0u; t < n; t++) {
			for (uint32_t h = 0u; h < H; h++) {
				for (uint32_t d = 0u; d < hd; d++) {
					const size_t i = static_cast<size_t>(t) * W + h * hd + d;
					ref_g[i] = kda_log_decay(f_raw[i], dt_bias[h * hd + d], a_log[h], lb);
				}
				const size_t bi = static_cast<size_t>(t) * H + h;
				ref_b[bi] = static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(b_raw[bi]))));
			}
		}
		Buf bf = upload_vec(g, f_raw), bdt = upload_vec(g, dt_bias), bal = upload_vec(g, a_log), bb = upload_vec(g, b_raw);
		Glm5KdaGateParams gp{};
		gp.n_tokens    = n;
		gp.n_heads     = H;
		gp.head_dim    = hd;
		gp.lower_bound = lb;
		CHECK(run_gpu(g, [&](id<MTLComputeCommandEncoder> enc) {
			[enc setComputePipelineState:gate.get()];
			[enc setBuffer:bf.get() offset:0 atIndex:0];
			[enc setBuffer:bdt.get() offset:0 atIndex:1];
			[enc setBuffer:bal.get() offset:0 atIndex:2];
			[enc setBuffer:bb.get() offset:0 atIndex:3];
			[enc setBytes:&gp length:sizeof(gp) atIndex:4];
			dispatch_1d(enc, gate, n * (W + H));
			return 0;
		}), "kda_gate_prep runs");
		if (!close_vec(bf.read<float>(ref_g.size()), ref_g, 1e-5, "kda_gate_prep g_log") ||
		    !close_vec(bb.read<float>(ref_b.size()), ref_b, 1e-6, "kda_gate_prep beta"))
			return;

		/* L2 norms of q (scaled) and k */
		std::vector<float> q = rand_vec(rng, static_cast<size_t>(n) * W, 2.0f), k = rand_vec(rng, static_cast<size_t>(n) * W, 2.0f);
		std::vector<float> rq = q, rk = k;
		const float q_scale = 1.0f / std::sqrt(static_cast<float>(hd));
		for (uint32_t t = 0u; t < n; t++) {
			kda_l2norm_heads_cpu(rq.data() + static_cast<size_t>(t) * W, H, hd, 1e-6f, q_scale);
			kda_l2norm_heads_cpu(rk.data() + static_cast<size_t>(t) * W, H, hd, 1e-6f, 1.0f);
		}
		Buf bq = upload_vec(g, q), bk = upload_vec(g, k);
		Glm5KdaNormParams np{};
		np.n_tokens = n;
		np.n_heads  = H;
		np.head_dim = hd;
		np.q_scale  = q_scale;
		np.eps      = 1e-6f;
		CHECK(run_gpu(g, [&](id<MTLComputeCommandEncoder> enc) {
			[enc setComputePipelineState:l2.get()];
			[enc setBuffer:bq.get() offset:0 atIndex:0];
			[enc setBuffer:bk.get() offset:0 atIndex:1];
			[enc setBytes:&np length:sizeof(np) atIndex:2];
			[enc dispatchThreadgroups:MTLSizeMake(H, n, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
			return 0;
		}), "kda_l2norm_qk runs");
		if (!close_vec(bq.read<float>(rq.size()), rq, 2e-6, "kda_l2norm_qk q") || !close_vec(bk.read<float>(rk.size()), rk, 2e-6, "kda_l2norm_qk k"))
			return;

		/* output gate */
		std::vector<float> y = rand_vec(rng, static_cast<size_t>(n) * W, 2.0f);
		const std::vector<float> g_raw = rand_vec(rng, static_cast<size_t>(n) * W, 3.0f), o_norm = rand_vec(rng, hd, 1.0f);
		std::vector<float> ref_o(y.size());
		for (uint32_t t = 0u; t < n; t++)
			kda_output_gate_cpu(y.data() + static_cast<size_t>(t) * W, g_raw.data() + static_cast<size_t>(t) * W, o_norm.data(), 1e-5f, H, hd,
					    ref_o.data() + static_cast<size_t>(t) * W);
		Buf by = upload_vec(g, y), bg = upload_vec(g, g_raw), bn = upload_vec(g, o_norm);
		Glm5KdaOutGateParams op{};
		op.n_tokens = n;
		op.n_heads  = H;
		op.head_dim = hd;
		op.eps      = 1e-5f;
		CHECK(run_gpu(g, [&](id<MTLComputeCommandEncoder> enc) {
			[enc setComputePipelineState:og.get()];
			[enc setBuffer:by.get() offset:0 atIndex:0];
			[enc setBuffer:bg.get() offset:0 atIndex:1];
			[enc setBuffer:bn.get() offset:0 atIndex:2];
			[enc setBytes:&op length:sizeof(op) atIndex:3];
			[enc dispatchThreadgroups:MTLSizeMake(H, n, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
			return 0;
		}), "kda_output_gate runs");
		if (!close_vec(by.read<float>(ref_o.size()), ref_o, 5e-6, "kda_output_gate"))
			return;
	}
	std::printf("  [PASS] kda_gate_prep / kda_l2norm_qk / kda_output_gate (head_dim 32 / 96 / 128)\n");
}

void test_kda_conv_kernels(const Gpu &g)
{
	Pso conv(g, "kda_conv_silu"), convb(g, "kda_conv_silu_batched");
	CHECK(conv.valid() && convb.valid(), "kda_conv_silu kernels exist");
	for (uint32_t K : {4u, 3u, 5u, 1u}) {
		const uint32_t W = 40u, hist = K > 1u ? K - 1u : 0u, n = 7u;
		std::mt19937 rng(900u + K);
		const std::vector<float> w = rand_vec(rng, static_cast<size_t>(3u) * W * K, 0.8f);
		std::vector<float> st = rand_vec(rng, static_cast<size_t>(3u) * W * std::max(hist, 1u), 1.0f);
		st.resize(static_cast<size_t>(3u) * W * hist);
		std::vector<float> x[3];
		for (auto &s : x)
			s = rand_vec(rng, static_cast<size_t>(n) * W, 2.0f);

		/* host: one stream at a time, then token by token for the history ring */
		std::vector<float> ref_out[3], ref_st = st;
		std::vector<float> ref_hist(static_cast<size_t>(n) * st.size());
		{
			std::vector<float> run = st;
			for (int s = 0; s < 3; s++) {
				ref_out[s].assign(x[s].size(), 0.0f);
				kda_conv_silu_cpu(w.data() + static_cast<size_t>(s) * W * K, K, W, n, x[s].data(), ref_st.data() + static_cast<size_t>(s) * W * hist,
						  ref_out[s].data());
			}
			for (uint32_t t = 0u; t < n; t++) {
				for (int s = 0; s < 3; s++) {
					std::vector<float> tmp(W);
					kda_conv_silu_cpu(w.data() + static_cast<size_t>(s) * W * K, K, W, 1u, x[s].data() + static_cast<size_t>(t) * W,
							  run.data() + static_cast<size_t>(s) * W * hist, tmp.data());
				}
				std::copy(run.begin(), run.end(), ref_hist.begin() + static_cast<size_t>(t) * run.size());
			}
		}
		Buf bx[3] = {upload_vec(g, x[0]), upload_vec(g, x[1]), upload_vec(g, x[2])};
		Buf bw = upload_vec(g, w), bst = upload_vec(g, st);
		const uint32_t hist_slots = n + 2u, hist_off = 1u;
		Buf bh = alloc_buf(g, std::max<size_t>(static_cast<size_t>(hist_slots) * st.size() * 4u, 16u), 0u);
		Glm5KdaConvParams cp{};
		cp.n_tokens         = n;
		cp.width            = W;
		cp.conv_k           = K;
		cp.record_history   = 1u;
		cp.max_hist_slots   = hist_slots;
		cp.hist_slot_offset = hist_off;
		CHECK(run_gpu(g, [&](id<MTLComputeCommandEncoder> enc) {
			[enc setComputePipelineState:conv.get()];
			for (uint32_t s = 0u; s < 3u; s++)
				[enc setBuffer:bx[s].get() offset:0 atIndex:s];
			[enc setBuffer:bw.get() offset:0 atIndex:3];
			[enc setBuffer:bst.get() offset:0 atIndex:4];
			[enc setBuffer:bh.get() offset:0 atIndex:5];
			[enc setBytes:&cp length:sizeof(cp) atIndex:6];
			dispatch_1d(enc, conv, 3u * W);
			return 0;
		}), "kda_conv_silu runs");
		const std::string tag = "kda_conv_silu (conv_k " + std::to_string(K) + ")";
		for (int s = 0; s < 3; s++)
			if (!close_vec(bx[s].read<float>(x[s].size()), ref_out[s], 2e-5, tag + " stream " + std::to_string(s)))
				return;
		if (!close_vec(bst.read<float>(st.size()), ref_st, 1e-6, tag + " carried state"))
			return;
		if (hist > 0u) {
			const std::vector<float> got_hist = bh.read<float>(static_cast<size_t>(hist_slots) * st.size());
			for (uint32_t t = 0u; t < n; t++) {
				std::vector<float> got(got_hist.begin() + static_cast<size_t>(hist_off + t) * st.size(),
						       got_hist.begin() + static_cast<size_t>(hist_off + t + 1u) * st.size());
				std::vector<float> want(ref_hist.begin() + static_cast<size_t>(t) * st.size(),
							ref_hist.begin() + static_cast<size_t>(t + 1u) * st.size());
				if (!close_vec(got, want, 1e-6, tag + " history ring slot " + std::to_string(t)))
					return;
			}
		}

		/* batched: item i advances slot slots[i] by one token */
		const uint32_t n_slots = 4u, items = 3u, slots[3] = {2u, 0u, 3u};
		std::vector<float> bst_all = rand_vec(rng, static_cast<size_t>(n_slots) * st.size(), 1.0f);
		std::vector<float> bx_in[3];
		for (auto &s : bx_in)
			s = rand_vec(rng, static_cast<size_t>(items) * W, 2.0f);
		std::vector<float> want_st = bst_all, want_out[3];
		for (int s = 0; s < 3; s++)
			want_out[s].assign(bx_in[s].size(), 0.0f);
		for (uint32_t i = 0u; i < items; i++) {
			for (int s = 0; s < 3; s++)
				kda_conv_silu_cpu(w.data() + static_cast<size_t>(s) * W * K, K, W, 1u, bx_in[s].data() + static_cast<size_t>(i) * W,
						  want_st.data() + static_cast<size_t>(slots[i]) * st.size() + static_cast<size_t>(s) * W * hist,
						  want_out[s].data() + static_cast<size_t>(i) * W);
		}
		Buf bb[3] = {upload_vec(g, bx_in[0]), upload_vec(g, bx_in[1]), upload_vec(g, bx_in[2])};
		Buf bsa = upload_vec(g, bst_all);
		Glm5KdaConvParams cb{};
		cb.n_tokens = items;
		cb.width    = W;
		cb.conv_k   = K;
		CHECK(run_gpu(g, [&](id<MTLComputeCommandEncoder> enc) {
			[enc setComputePipelineState:convb.get()];
			for (uint32_t s = 0u; s < 3u; s++)
				[enc setBuffer:bb[s].get() offset:0 atIndex:s];
			[enc setBuffer:bw.get() offset:0 atIndex:3];
			[enc setBuffer:bsa.get() offset:0 atIndex:4];
			[enc setBytes:slots length:sizeof(slots) atIndex:5];
			[enc setBytes:&cb length:sizeof(cb) atIndex:6];
			[enc dispatchThreads:MTLSizeMake(3u * W, items, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
			return 0;
		}), "kda_conv_silu_batched runs");
		for (int s = 0; s < 3; s++)
			if (!close_vec(bb[s].read<float>(bx_in[s].size()), want_out[s], 2e-5, tag + " batched stream " + std::to_string(s)))
				return;
		if (!close_vec(bsa.read<float>(bst_all.size()), want_st, 1e-6, tag + " batched states (other slots untouched)"))
			return;
	}
	std::printf("  [PASS] kda_conv_silu / kda_conv_silu_batched (conv_k 1 / 3 / 4 / 5, carried state, history ring, batched slots)\n");
}

/* ------------------------------------------------------------------------ */
/* Kimi Delta Attention: the recurrence                                     */
/* ------------------------------------------------------------------------ */

struct KdaStream {
	uint32_t n = 0u, H = 0u, hd = 0u;
	std::vector<float> q, k, v, g, beta;
};

KdaStream make_kda_stream(uint32_t seed, uint32_t n, uint32_t H, uint32_t hd, float g_amp = 4.0f)
{
	KdaStream s;
	s.n = n;
	s.H = H;
	s.hd = hd;
	std::mt19937 rng(seed);
	const size_t W = static_cast<size_t>(H) * hd;
	s.q = rand_vec(rng, n * W, 1.0f);
	s.k = rand_vec(rng, n * W, 1.0f);
	s.v = rand_vec(rng, n * W, 1.0f);
	for (uint32_t t = 0u; t < n; t++) {
		kda_l2norm_heads_cpu(s.q.data() + t * W, H, hd, 1e-6f, 1.0f / std::sqrt(static_cast<float>(hd)));
		kda_l2norm_heads_cpu(s.k.data() + t * W, H, hd, 1e-6f, 1.0f);
	}
	s.g = rand_vec(rng, n * W, 1.0f);
	for (float &x : s.g)
		x = -std::fabs(x) * g_amp / 1.0f * 0.5f; /* log-decay in (-g_amp / 2, 0] */
	std::uniform_real_distribution<float> ub(0.05f, 0.95f);
	s.beta.resize(static_cast<size_t>(n) * H);
	for (float &b : s.beta)
		b = ub(rng);
	return s;
}

void test_kda_decode_step(const Gpu &g)
{
	Pso step(g, "kda_decode_step");
	CHECK(step.valid(), "kda_decode_step exists");
	struct Case {
		const char *name;
		uint32_t    hd, H, n;
		bool        batched;
	};
	const Case cases[] = {
		{"head_dim 32, single slot, 1 token", 32u, 3u, 1u, false},
		{"head_dim 128, single slot, 6 tokens", 128u, 2u, 6u, false},
		{"head_dim 96 (3 elements per lane), single slot", 96u, 2u, 5u, false},
		{"head_dim 64, batched slots", 64u, 3u, 3u, true},
		{"head_dim 256 (8 elements per lane), single slot", 256u, 1u, 3u, false},
		{"head_dim 48 (partial lane), batched slots", 48u, 2u, 4u, true},
	};
	for (const uint32_t is_bf16 : {0u, 1u}) {
		for (const Case &c : cases) {
			const KdaStream s = make_kda_stream(1000u + c.hd * 7u + c.n, c.n, c.H, c.hd);
			const size_t W = static_cast<size_t>(c.H) * c.hd, SS = static_cast<size_t>(c.H) * c.hd * c.hd;
			std::mt19937 rng(2000u + c.hd);
			const uint32_t n_slots = c.batched ? 5u : 1u;
			const uint32_t slots[4] = {3u, 0u, 4u, 1u};
			std::vector<float> state = rand_vec(rng, static_cast<size_t>(n_slots) * SS, 0.4f);
			if (is_bf16 != 0u) {
				for (float &x : state)
					x = bf16_to_f32(f32_to_bf16(x));
			}

			std::vector<float> ref_state = state, ref_y(static_cast<size_t>(c.n) * W, 0.0f);
			std::vector<std::vector<float>> ref_hist;
			if (c.batched) {
				for (uint32_t i = 0u; i < c.n; i++) {
					float *sp_slot = ref_state.data() + static_cast<size_t>(slots[i]) * SS;
					kda_step_ref_cpu(s.q.data() + i * W, s.k.data() + i * W, s.v.data() + i * W, s.g.data() + i * W,
							 s.beta.data() + static_cast<size_t>(i) * c.H,
							 sp_slot, ref_y.data() + i * W, c.H, c.hd);
					if (is_bf16 != 0u) {
						for (size_t j = 0u; j < SS; j++)
							sp_slot[j] = bf16_to_f32(f32_to_bf16(sp_slot[j]));
					}
				}
			} else {
				for (uint32_t t = 0u; t < c.n; t++) {
					kda_step_ref_cpu(s.q.data() + t * W, s.k.data() + t * W, s.v.data() + t * W, s.g.data() + t * W,
							 s.beta.data() + static_cast<size_t>(t) * c.H,
							 ref_state.data(), ref_y.data() + t * W, c.H, c.hd);
					if (is_bf16 != 0u) {
						for (float &x : ref_state)
							x = bf16_to_f32(f32_to_bf16(x));
					}
					ref_hist.push_back(ref_state);
				}
			}

			Buf bq = upload_vec(g, s.q), bk = upload_vec(g, s.k), bv = upload_vec(g, s.v), bg = upload_vec(g, s.g), bb = upload_vec(g, s.beta);
			Buf bs;
			if (is_bf16 != 0u) {
				std::vector<uint16_t> s16(state.size());
				for (size_t i = 0u; i < state.size(); i++)
					s16[i] = f32_to_bf16(state[i]);
				bs = upload_vec(g, s16);
			} else {
				bs = upload_vec(g, state);
			}
			Buf by = alloc_buf(g, static_cast<size_t>(c.n) * W * 4u, 0xFFu);
			const uint32_t hist_slots = c.n + 1u, hist_off = 1u;
			const size_t hist_elem_bytes = (is_bf16 != 0u) ? 2u : 4u;
			Buf bh = alloc_buf(g, static_cast<size_t>(hist_slots) * SS * hist_elem_bytes, 0u);
			Glm5KdaStepParams sp{};
			sp.n_tokens         = c.batched ? 1u : c.n;
			sp.n_items          = c.batched ? c.n : 1u;
			sp.n_heads          = c.H;
			sp.head_dim         = c.hd;
			sp.is_batched       = c.batched ? 1u : 0u;
			sp.record_history   = c.batched ? 0u : 1u;
			sp.max_hist_slots   = hist_slots;
			sp.hist_slot_offset = hist_off;
			sp.state_is_bf16    = is_bf16;
			CHECK(run_gpu(g, [&](id<MTLComputeCommandEncoder> enc) {
				[enc setComputePipelineState:step.get()];
				[enc setBuffer:bq.get() offset:0 atIndex:0];
				[enc setBuffer:bk.get() offset:0 atIndex:1];
				[enc setBuffer:bv.get() offset:0 atIndex:2];
				[enc setBuffer:bg.get() offset:0 atIndex:3];
				[enc setBuffer:bb.get() offset:0 atIndex:4];
				[enc setBuffer:bs.get() offset:0 atIndex:5];
				[enc setBuffer:by.get() offset:0 atIndex:6];
				[enc setBuffer:bh.get() offset:0 atIndex:7];
				[enc setBytes:slots length:sizeof(slots) atIndex:8];
				[enc setBytes:&sp length:sizeof(sp) atIndex:9];
				[enc dispatchThreadgroups:MTLSizeMake((c.hd + 3u) / 4u, c.H, sp.n_items) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
				return 0;
			}), "kda_decode_step runs");
			const std::string tag = std::string("kda_decode_step") + (is_bf16 ? " [bf16] / " : " / ") + c.name;
			std::vector<float> got_state;
			if (is_bf16 != 0u) {
				const std::vector<uint16_t> s16 = bs.read<uint16_t>(state.size());
				got_state.resize(s16.size());
				for (size_t i = 0u; i < s16.size(); i++)
					got_state[i] = bf16_to_f32(s16[i]);
			} else {
				got_state = bs.read<float>(state.size());
			}
			/* BF16 has 7 mantissa bits: a single exp/fma rounding tie-flip is 1 BF16 ULP (~1e-3). */
			const double state_tol = (is_bf16 != 0u) ? 2e-3 : 1e-4;
			const double y_tol     = (is_bf16 != 0u) ? 5e-4 : 1e-4;
			if (!close_vec(by.read<float>(ref_y.size()), ref_y, y_tol, tag + " y") ||
			    !close_vec(got_state, ref_state, state_tol, tag + " state"))
				return;
			if (!c.batched) {
				std::vector<float> got_hist;
				if (is_bf16 != 0u) {
					const std::vector<uint16_t> h16 = bh.read<uint16_t>(static_cast<size_t>(hist_slots) * SS);
					got_hist.resize(h16.size());
					for (size_t i = 0u; i < h16.size(); i++)
						got_hist[i] = bf16_to_f32(h16[i]);
				} else {
					got_hist = bh.read<float>(static_cast<size_t>(hist_slots) * SS);
				}
				for (uint32_t t = 0u; t < c.n; t++) {
					std::vector<float> got(got_hist.begin() + static_cast<size_t>(hist_off + t) * SS,
							       got_hist.begin() + static_cast<size_t>(hist_off + t + 1u) * SS);
					if (!close_vec(got, ref_hist[t], state_tol, tag + " history slot " + std::to_string(t)))
						return;
				}
			}
		}
	}
	std::printf("  [PASS] kda_decode_step (fp32 + bf16 state, head_dim 32-256, multi-token, batched slots, history ring)\n");
}

/* Runs the chunked WY kernels over `s` with the carried `state`; returns y. */
bool run_kda_chunks(const Gpu &g, const Pso &prep, const Pso &out, const KdaStream &s,
		    std::vector<float> &state, std::vector<float> &y, uint32_t is_bf16 = 0u)
{
	const uint32_t n = s.n, H = s.H, hd = s.hd, n_chunks = (n + 31u) / 32u;
	const size_t W = static_cast<size_t>(H) * hd;
	Buf bq = upload_vec(g, s.q), bk = upload_vec(g, s.k), bv = upload_vec(g, s.v), bg = upload_vec(g, s.g), bb = upload_vec(g, s.beta);
	Buf bs;
	if (is_bf16 != 0u) {
		std::vector<uint16_t> s16(state.size());
		for (size_t i = 0u; i < state.size(); i++)
			s16[i] = f32_to_bf16(state[i]);
		bs = upload_vec(g, s16);
	} else {
		bs = upload_vec(g, state);
	}
	Buf by = alloc_buf(g, static_cast<size_t>(n) * W * 4u, 0xFFu);
	Buf gc = alloc_buf(g, static_cast<size_t>(n) * W * 4u, 0xFFu), wm = alloc_buf(g, static_cast<size_t>(n) * W * 4u, 0xFFu);
	Buf um = alloc_buf(g, static_cast<size_t>(n) * W * 4u, 0xFFu), qt = alloc_buf(g, static_cast<size_t>(n) * W * 4u, 0xFFu);
	Buf kh = alloc_buf(g, static_cast<size_t>(n) * W * 4u, 0xFFu);
	Buf aq = alloc_buf(g, static_cast<size_t>(n_chunks) * H * 32u * 32u * 4u, 0xFFu);
	Buf dend = alloc_buf(g, static_cast<size_t>(n_chunks) * W * 4u, 0xFFu);
	Glm5KdaChunkParams cp{};
	cp.n_tokens      = n;
	cp.n_heads       = H;
	cp.head_dim      = hd;
	cp.n_chunks      = n_chunks;
	cp.state_is_bf16 = is_bf16;
	const bool ok = run_gpu(g, [&](id<MTLComputeCommandEncoder> enc) {
		[enc setComputePipelineState:prep.get()];
		[enc setBuffer:bq.get() offset:0 atIndex:0];
		[enc setBuffer:bk.get() offset:0 atIndex:1];
		[enc setBuffer:bv.get() offset:0 atIndex:2];
		[enc setBuffer:bg.get() offset:0 atIndex:3];
		[enc setBuffer:bb.get() offset:0 atIndex:4];
		[enc setBuffer:gc.get() offset:0 atIndex:5];
		[enc setBuffer:wm.get() offset:0 atIndex:6];
		[enc setBuffer:um.get() offset:0 atIndex:7];
		[enc setBuffer:qt.get() offset:0 atIndex:8];
		[enc setBuffer:kh.get() offset:0 atIndex:9];
		[enc setBuffer:aq.get() offset:0 atIndex:10];
		[enc setBuffer:dend.get() offset:0 atIndex:11];
		[enc setBytes:&cp length:sizeof(cp) atIndex:12];
		[enc dispatchThreadgroups:MTLSizeMake(n_chunks, H, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		[enc setComputePipelineState:out.get()];
		[enc setBuffer:wm.get() offset:0 atIndex:0];
		[enc setBuffer:um.get() offset:0 atIndex:1];
		[enc setBuffer:qt.get() offset:0 atIndex:2];
		[enc setBuffer:kh.get() offset:0 atIndex:3];
		[enc setBuffer:aq.get() offset:0 atIndex:4];
		[enc setBuffer:dend.get() offset:0 atIndex:5];
		[enc setBuffer:bs.get() offset:0 atIndex:6];
		[enc setBuffer:by.get() offset:0 atIndex:7];
		[enc setBytes:&cp length:sizeof(cp) atIndex:8];
		[enc dispatchThreadgroups:MTLSizeMake((hd + 3u) / 4u, H, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		return 0;
	});
	if (!ok)
		return false;
	y = by.read<float>(static_cast<size_t>(n) * W);
	if (is_bf16 != 0u) {
		const std::vector<uint16_t> s16 = bs.read<uint16_t>(state.size());
		for (size_t i = 0u; i < s16.size(); i++)
			state[i] = bf16_to_f32(s16[i]);
	} else {
		state = bs.read<float>(state.size());
	}
	return true;
}

void test_kda_chunk_wy(const Gpu &g)
{
	Pso prep(g, "kda_chunk_wy_prep"), out(g, "kda_chunk_wy_state_out");
	CHECK(prep.valid() && out.valid(), "kda_chunk_wy kernels exist");
	struct Case {
		uint32_t hd, H, n1, n2;
	};
	const Case cases[] = {
		{32u, 2u, 32u, 40u},  /* one full chunk, then a full + a short one */
		{128u, 2u, 70u, 5u},  /* two full chunks + a short tail, then a short call */
		{96u, 1u, 7u, 33u},   /* a single short chunk, then a full + a 1-token one */
		{64u, 3u, 64u, 1u},
		{256u, 1u, 33u, 9u},
	};
	for (const uint32_t is_bf16 : {0u, 1u}) {
		for (const Case &c : cases) {
			const size_t W = static_cast<size_t>(c.H) * c.hd, SS = static_cast<size_t>(c.H) * c.hd * c.hd;
			std::mt19937 rng(4000u + c.hd + c.n1);
			std::vector<float> state = rand_vec(rng, SS, 0.4f);
			if (is_bf16 != 0u) {
				for (float &x : state)
					x = bf16_to_f32(f32_to_bf16(x));
			}
			std::vector<float> ref_state = state;
			/* Two consecutive calls: the state carried by the first is the second's S0. */
			for (int call = 0; call < 2; call++) {
				const uint32_t n = call == 0 ? c.n1 : c.n2;
				const KdaStream s = make_kda_stream(5000u + c.hd + n + static_cast<uint32_t>(call) * 11u, n, c.H, c.hd);
				std::vector<float> ref_y(static_cast<size_t>(n) * W, 0.0f), got_y;
				kda_chunk_wy_ref_cpu(kKdaChunkSize, s.q.data(), s.k.data(), s.v.data(), s.g.data(), s.beta.data(), ref_state.data(), ref_y.data(), n,
						     c.H, c.hd);
				if (is_bf16 != 0u) {
					for (float &x : ref_state)
						x = bf16_to_f32(f32_to_bf16(x));
				}
				CHECK(run_kda_chunks(g, prep, out, s, state, got_y, is_bf16), "kda chunk kernels run");
				const std::string tag = std::string("kda_chunk_wy") + (is_bf16 ? " [bf16]" : "") + " (head_dim " + std::to_string(c.hd) + ", call " + std::to_string(call) + ", " + std::to_string(n) + " tokens)";
				const double tol = (is_bf16 != 0u) ? 5e-3 : 2e-4;
				if (!close_vec(got_y, ref_y, tol, tag + " y") || !close_vec(state, ref_state, tol, tag + " state"))
					return;
			}
		}
	}
	/* The chunked form and the step recurrence are the same function. */
	{
		const uint32_t hd = 64u, H = 2u, n = 45u;
		const size_t W = static_cast<size_t>(H) * hd, SS = static_cast<size_t>(H) * hd * hd;
		const KdaStream s = make_kda_stream(6000u, n, H, hd);
		std::mt19937 rng(6001u);
		std::vector<float> st_chunk = rand_vec(rng, SS, 0.3f), st_step = st_chunk, y_chunk, y_step(static_cast<size_t>(n) * W);
		CHECK(run_kda_chunks(g, prep, out, s, st_chunk, y_chunk), "kda chunk kernels run");
		for (uint32_t t = 0u; t < n; t++)
			kda_step_ref_cpu(s.q.data() + t * W, s.k.data() + t * W, s.v.data() + t * W, s.g.data() + t * W, s.beta.data() + static_cast<size_t>(t) * H,
					 st_step.data(), y_step.data() + t * W, H, hd);
		if (!close_vec(y_chunk, y_step, 3e-4, "kda_chunk_wy == step recurrence (y)") ||
		    !close_vec(st_chunk, st_step, 3e-4, "kda_chunk_wy == step recurrence (state)"))
			return;
	}
	std::printf("  [PASS] kda_chunk_wy_prep / kda_chunk_wy_state_out (head_dim 32-256, short / full / ragged chunks, state carried across calls)\n");
}

/* ------------------------------------------------------------------------ */
/* DeepSeek Sparse Attention: indexer rows, pooling, selection              */
/* ------------------------------------------------------------------------ */

void test_dsa_idx_pool_kernels(const Gpu &g)
{
	Pso prep(g, "dsa_idx_prep"), pool(g, "dsa_pool_blocks");
	CHECK(prep.valid() && pool.valid(), "dsa_idx_prep / dsa_pool_blocks exist");
	struct Case {
		const char *name;
		uint32_t    idim, rope, kpool;
		bool        neox, bias, batched;
	};
	const Case cases[] = {
		{"NoPE, bias, kpool 4, single slot", 32u, 0u, 4u, false, true, false},
		{"interleaved RoPE 8, no bias, kpool 2, single slot", 32u, 8u, 2u, false, false, false},
		{"NeoX RoPE 32, bias, kpool 5, batched", 64u, 32u, 5u, true, true, true},
		{"RoPE 16 over a 128-wide key, kpool 1, batched", 128u, 16u, 1u, false, true, true},
	};
	for (const Case &c : cases) {
		const uint32_t idim = c.idim;
		const uint32_t n_slots = 3u, max_seq = 40u;
		const uint32_t idx_stride = max_seq * 2u * idim;
		const uint32_t n_items = c.batched ? 4u : 1u;
		const uint32_t n_tok = c.batched ? 4u : 11u;
		const uint32_t b_slots[4] = {2u, 0u, 1u, 2u}, b_pos[4] = {17u, 3u, 23u, 9u};
		const uint32_t s_slot = 1u, s_pos0 = 6u;
		std::mt19937 rng(7000u + idim + c.rope);
		const std::vector<float> k_in = rand_vec(rng, static_cast<size_t>(n_tok) * idim, 2.0f), g_in = rand_vec(rng, static_cast<size_t>(n_tok) * idim, 2.0f);
		std::vector<float> ln_w(idim), ln_b(idim);
		for (uint32_t i = 0u; i < idim; i++) {
			ln_w[i] = 1.0f + 0.25f * (static_cast<float>(rng() % 1000u) / 500.0f - 1.0f);
			ln_b[i] = c.bias ? 0.3f * (static_cast<float>(rng() % 1000u) / 500.0f - 1.0f) : 0.0f;
		}
		MlaParams mp;
		mp.kv_lora_rank     = 32u;
		mp.qk_nope_head_dim = 32u;
		mp.qk_rope_head_dim = c.rope;
		mp.mla_use_nope     = c.rope == 0u;
		mp.v_head_dim       = 32u;
		std::vector<float> inv;
		mla_rope_inv_freq(mp, 10000.0f, inv);
		if (inv.empty())
			inv.assign(1u, 0.0f);

		std::vector<float> want(static_cast<size_t>(n_slots) * idx_stride, 0.0f);
		auto slot_of = [&](uint32_t t) { return c.batched ? b_slots[t] : s_slot; };
		auto pos_of  = [&](uint32_t t) { return c.batched ? b_pos[t] : s_pos0 + t; };
		for (uint32_t t = 0u; t < n_tok; t++) {
			std::vector<float> key(idim);
			dsa_layernorm_cpu(k_in.data() + static_cast<size_t>(t) * idim, ln_w.data(), c.bias ? ln_b.data() : nullptr, key.data(), idim, 1e-6f);
			if (c.rope > 0u)
				mla_apply_rope(key.data(), c.rope, pos_of(t), inv.data(), 1.0f, !c.neox);
			float *dst = want.data() + static_cast<size_t>(slot_of(t)) * idx_stride + static_cast<size_t>(pos_of(t)) * 2u * idim;
			std::memcpy(dst, key.data(), idim * sizeof(float));
			if (c.kpool > 1u) /* a one-key block is its own pooled key: the row keeps its [key | gate] layout with a zero gate */
				std::memcpy(dst + idim, g_in.data() + static_cast<size_t>(t) * idim, idim * sizeof(float));
		}

		Buf bk = upload_vec(g, k_in), bg = upload_vec(g, g_in), bw = upload_vec(g, ln_w), bb = upload_vec(g, ln_b), bi = upload_vec(g, inv);
		Buf bidx = alloc_buf(g, static_cast<size_t>(n_slots) * idx_stride * 4u, 0u);
		Glm5DsaIdxParams ip{};
		ip.n_tokens    = n_tok;
		ip.head_dim    = idim;
		ip.rope_dim    = c.rope;
		ip.slot_id     = s_slot;
		ip.pos_base    = s_pos0;
		ip.is_batched  = c.batched ? 1u : 0u;
		ip.rope_neox   = c.neox ? 1u : 0u;
		ip.has_bias    = c.bias ? 1u : 0u;
		ip.slot_stride = idx_stride;
		ip.eps         = 1e-6f;
		ip.has_gate    = c.kpool > 1u ? 1u : 0u;
		CHECK(run_gpu(g, [&](id<MTLComputeCommandEncoder> enc) {
			[enc setComputePipelineState:prep.get()];
			[enc setBuffer:bk.get() offset:0 atIndex:0];
			[enc setBuffer:bg.get() offset:0 atIndex:1];
			[enc setBuffer:bw.get() offset:0 atIndex:2];
			[enc setBuffer:bb.get() offset:0 atIndex:3];
			[enc setBuffer:bi.get() offset:0 atIndex:4];
			[enc setBuffer:bidx.get() offset:0 atIndex:5];
			[enc setBytes:b_slots length:sizeof(b_slots) atIndex:6];
			[enc setBytes:b_pos length:sizeof(b_pos) atIndex:7];
			[enc setBytes:&ip length:sizeof(ip) atIndex:8];
			[enc dispatchThreadgroups:MTLSizeMake(n_tok, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
			return 0;
		}), "dsa_idx_prep runs");
		const std::string tag = std::string("dsa_idx_prep / ") + c.name;
		if (!close_vec(bidx.read<float>(want.size()), want, 3e-5, tag + " rows (other rows untouched)"))
			return;

		/* pooling: write the pooled blocks of a call that filled `want` rows [first, first + n) of each item */
		const std::vector<float> ape = rand_vec(rng, static_cast<size_t>(c.kpool) * idim, 1.0f);
		const uint32_t pool_blocks = max_seq / c.kpool + 1u;
		const uint32_t pool_stride = pool_blocks * idim;
		std::vector<float> want_pool(static_cast<size_t>(n_slots) * pool_stride, -7.0f);
		uint32_t widest = 0u;
		for (uint32_t t = 0u; t < n_tok; t++) {
			const uint32_t first = pos_of(t);
			const uint32_t n_per = c.batched ? 1u : n_tok;
			if (!c.batched && t > 0u)
				break;
			const uint32_t b0 = first / c.kpool, b1 = (first + n_per) / c.kpool;
			widest = std::max(widest, b1 > b0 ? b1 - b0 : 0u);
			for (uint32_t b = b0; b < b1; b++) {
				std::vector<float> kb(static_cast<size_t>(c.kpool) * idim), gb(static_cast<size_t>(c.kpool) * idim);
				for (uint32_t j = 0u; j < c.kpool; j++) {
					const float *row = want.data() + static_cast<size_t>(slot_of(t)) * idx_stride + static_cast<size_t>(b * c.kpool + j) * 2u * idim;
					std::memcpy(kb.data() + static_cast<size_t>(j) * idim, row, idim * sizeof(float));
					std::memcpy(gb.data() + static_cast<size_t>(j) * idim, row + idim, idim * sizeof(float));
				}
				dsa_pool_block_cpu(kb.data(), gb.data(), ape.data(), c.kpool, idim,
						   want_pool.data() + static_cast<size_t>(slot_of(t)) * pool_stride + static_cast<size_t>(b) * idim);
			}
		}
		Buf bape = upload_vec(g, ape), bpool = upload_vec(g, std::vector<float>(want_pool.size(), -7.0f));
		Glm5DsaPoolParams pp{};
		pp.n_items          = n_items;
		pp.n_per_item       = c.batched ? 1u : n_tok;
		pp.max_blocks       = std::max(widest, 1u);
		pp.kpool            = c.kpool;
		pp.head_dim         = idim;
		pp.slot_id          = s_slot;
		pp.pos_base         = s_pos0;
		pp.is_batched       = c.batched ? 1u : 0u;
		pp.idx_slot_stride  = idx_stride;
		pp.pool_slot_stride = pool_stride;
		CHECK(run_gpu(g, [&](id<MTLComputeCommandEncoder> enc) {
			[enc setComputePipelineState:pool.get()];
			[enc setBuffer:bidx.get() offset:0 atIndex:0];
			[enc setBuffer:bape.get() offset:0 atIndex:1];
			[enc setBuffer:bpool.get() offset:0 atIndex:2];
			[enc setBytes:b_slots length:sizeof(b_slots) atIndex:3];
			[enc setBytes:b_pos length:sizeof(b_pos) atIndex:4];
			[enc setBytes:&pp length:sizeof(pp) atIndex:5];
			[enc dispatchThreadgroups:MTLSizeMake(pp.max_blocks, n_items, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
			return 0;
		}), "dsa_pool_blocks runs");
		if (!close_vec(bpool.read<float>(want_pool.size()), want_pool, 3e-5, std::string("dsa_pool_blocks / ") + c.name + " (other blocks untouched)"))
			return;
	}
	std::printf("  [PASS] dsa_idx_prep / dsa_pool_blocks (NoPE / interleaved / NeoX RoPE, bias, kpool 1-5, single slot and batched)\n");
}

/* A selection problem: pooled keys for some slots, per-item indexer queries and weights. */
struct SelectProblem {
	uint32_t ih = 0u, id = 0u, kpool = 0u, keep = 0u, max_blocks = 0u, n_slots = 0u;
	std::vector<float> pool; /* [slot][max_blocks][id] */
	std::vector<float> q, w; /* [item][ih][id], [item][ih] */
};

/*
 * Host result of dsa_select_topk_cpu for one item at absolute position `pos` of `slot`: dense (nullopt-like flag) or the
 * ascending selected blocks.
 */
bool host_select(const SelectProblem &sp, uint32_t item, uint32_t slot, uint32_t pos, std::vector<uint32_t> &blocks)
{
	DsaIndexerParams dp;
	dp.n_heads = sp.ih;
	dp.head_dim = sp.id;
	dp.kpool = sp.kpool;
	dp.topk = sp.keep * sp.kpool;
	const uint32_t seq = pos + 1u;
	std::vector<int32_t> ids(static_cast<size_t>(dp.topk) + sp.kpool + seq);
	uint32_t cnt = 0u;
	std::vector<float> wsc(sp.ih);
	const float w_scale = 1.0f / std::sqrt(static_cast<float>(sp.ih) * static_cast<float>(sp.id));
	for (uint32_t h = 0u; h < sp.ih; h++)
		wsc[h] = sp.w[static_cast<size_t>(item) * sp.ih + h] * w_scale;
	dsa_select_topk_cpu(sp.q.data() + static_cast<size_t>(item) * sp.ih * sp.id, wsc.data(),
			    sp.pool.data() + static_cast<size_t>(slot) * sp.max_blocks * sp.id, seq, dp, ids.data(), &cnt);
	blocks.clear();
	if (seq / sp.kpool <= sp.keep)
		return true; /* dense: every key */
	for (uint32_t i = 0u; i < sp.keep * sp.kpool; i += sp.kpool)
		blocks.push_back(static_cast<uint32_t>(ids[i]) / sp.kpool);
	return false;
}

void test_dsa_select_kernel(const Gpu &g)
{
	Pso sel(g, "dsa_select_blocks");
	CHECK(sel.valid(), "dsa_select_blocks exists");
	struct Case {
		const char *name;
		uint32_t    ih, id, kpool, keep, np_max;
		bool        ties;
		bool        batched;
	};
	const Case cases[] = {
		{"kpool 2, keep 8, random scores", 4u, 32u, 2u, 8u, 60u, false, false},
		{"kpool 4, keep 16, batched slots", 6u, 64u, 4u, 16u, 90u, false, true},
		{"kpool 1, keep 6, exact score ties (duplicated blocks)", 3u, 32u, 1u, 6u, 40u, true, false},
		{"kpool 4, keep 512 over 3000 blocks (many tiles, 512 picks)", 8u, 32u, 4u, 512u, 3000u, false, false},
		{"kpool 3, keep 5, relu floor (many zero scores)", 4u, 32u, 3u, 5u, 33u, true, true},
	};
	for (const Case &c : cases) {
		SelectProblem sp;
		sp.ih = c.ih;
		sp.id = c.id;
		sp.kpool = c.kpool;
		sp.keep = c.keep;
		sp.n_slots = 3u;
		sp.max_blocks = c.np_max + 2u;
		std::mt19937 rng(8000u + c.keep + c.kpool);
		const uint32_t n_items = c.batched ? 5u : 6u;
		sp.pool = rand_vec(rng, static_cast<size_t>(sp.n_slots) * sp.max_blocks * c.id, 1.0f);
		sp.q = rand_vec(rng, static_cast<size_t>(n_items) * c.ih * c.id, 1.0f);
		sp.w = rand_vec(rng, static_cast<size_t>(n_items) * c.ih, 2.0f);
		if (c.ties) {
			/* Every block of a slot is one of a few rows, so equal scores abound; with `relu floor` also push most dots negative. */
			for (uint32_t s = 0u; s < sp.n_slots; s++) {
				const uint32_t distinct = 4u;
				for (uint32_t b = 0u; b < sp.max_blocks; b++)
					std::memcpy(sp.pool.data() + (static_cast<size_t>(s) * sp.max_blocks + b) * c.id,
						    sp.pool.data() + (static_cast<size_t>(s) * sp.max_blocks + (b % distinct)) * c.id, c.id * sizeof(float));
			}
		}
		/* positions: np near the dense / sparse boundary, then well past it */
		const uint32_t b_slot[5] = {2u, 0u, 1u, 2u, 0u};
		std::vector<uint32_t> b_pos(5), s_pos(6);
		const uint32_t seq_max = c.np_max * c.kpool;
		const uint32_t seq_dense = c.keep * c.kpool + c.kpool - 1u; /* np == keep: still dense */
		const uint32_t seq_pts[6] = {seq_dense, seq_dense + 1u, seq_dense + c.kpool + 1u, seq_max - 1u, seq_max / 2u + 1u, seq_max};
		for (uint32_t i = 0u; i < 5u; i++)
			b_pos[i] = std::min(seq_pts[i], seq_max) - 1u;
		const uint32_t s_slot = 1u, s_pos0 = std::min(seq_dense, seq_max) - 1u;
		for (uint32_t i = 0u; i < 6u; i++)
			s_pos[i] = s_pos0 + i;

		Buf bq = upload_vec(g, sp.q), bw = upload_vec(g, sp.w), bp = upload_vec(g, sp.pool);
		Buf bsc = alloc_buf(g, static_cast<size_t>(n_items) * sp.max_blocks * 4u, 0u);
		Buf bsel = alloc_buf(g, static_cast<size_t>(n_items) * c.keep * 4u, 0xFFu), bcnt = alloc_buf(g, static_cast<size_t>(n_items) * 4u, 0xFEu);
		Glm5DsaSelectParams p{};
		p.n_items          = n_items;
		p.kpool            = c.kpool;
		p.keep_blocks      = c.keep;
		p.n_heads          = c.ih;
		p.head_dim         = c.id;
		p.max_blocks       = sp.max_blocks;
		p.slot_id          = s_slot;
		p.pos_base         = s_pos0;
		p.is_batched       = c.batched ? 1u : 0u;
		p.pool_slot_stride = sp.max_blocks * c.id;
		p.w_scale          = 1.0f / std::sqrt(static_cast<float>(c.ih) * static_cast<float>(c.id));
		CHECK(run_gpu(g, [&](id<MTLComputeCommandEncoder> enc) {
			[enc setComputePipelineState:sel.get()];
			[enc setBuffer:bq.get() offset:0 atIndex:0];
			[enc setBuffer:bw.get() offset:0 atIndex:1];
			[enc setBuffer:bp.get() offset:0 atIndex:2];
			[enc setBuffer:bsc.get() offset:0 atIndex:3];
			[enc setBuffer:bsel.get() offset:0 atIndex:4];
			[enc setBuffer:bcnt.get() offset:0 atIndex:5];
			[enc setBytes:b_slot length:sizeof(b_slot) atIndex:6];
			[enc setBytes:b_pos.data() length:b_pos.size() * sizeof(uint32_t) atIndex:7];
			[enc setBytes:&p length:sizeof(p) atIndex:8];
			[enc dispatchThreadgroups:MTLSizeMake(n_items, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
			return 0;
		}), "dsa_select_blocks runs");
		const std::vector<uint32_t> cnt = bcnt.read<uint32_t>(n_items), sel_got = bsel.read<uint32_t>(static_cast<size_t>(n_items) * c.keep);
		uint32_t n_sparse = 0u;
		for (uint32_t i = 0u; i < n_items; i++) {
			const uint32_t slot = c.batched ? b_slot[i] : s_slot, pos = c.batched ? b_pos[i] : s_pos[i];
			std::vector<uint32_t> want;
			const bool dense = host_select(sp, i, slot, pos, want);
			const std::string tag = std::string("dsa_select_blocks / ") + c.name + " / item " + std::to_string(i) + " (seq " + std::to_string(pos + 1u) + ")";
			if (dense) {
				if (cnt[i] != GLM5_DSA_DENSE_SENTINEL) {
					std::fprintf(stderr, "[FAIL] %s: expected the dense sentinel, got count %u\n", tag.c_str(), cnt[i]);
					g_fails++;
					return;
				}
				continue;
			}
			n_sparse++;
			if (cnt[i] != c.keep) {
				std::fprintf(stderr, "[FAIL] %s: expected %u selected blocks, got count %u\n", tag.c_str(), c.keep, cnt[i]);
				g_fails++;
				return;
			}
			std::vector<uint32_t> got(sel_got.begin() + static_cast<size_t>(i) * c.keep, sel_got.begin() + static_cast<size_t>(i + 1u) * c.keep);
			if (got != want) {
				size_t k = 0u;
				while (k < want.size() && got[k] == want[k])
					k++;
				std::fprintf(stderr, "[FAIL] %s: selection differs at rank %zu (got block %u, want %u)\n", tag.c_str(), k, got[k], want[k]);
				g_fails++;
				return;
			}
		}
		CHECK(n_sparse >= 2u, "the selection test exercises sparse items");
	}
	std::printf("  [PASS] dsa_select_blocks (radix top-k: ties to the lower block, ascending order, dense sentinel, 512 of 3000 blocks)\n");
}

/* One head-major KV pool (a single KV head) holding latent rows for several slots over shuffled blocks. */
struct HostPool {
	KvCacheType type       = KvCacheType::F16;
	uint32_t    row_elems  = 0u;
	uint32_t    row_bytes  = 0u;
	uint32_t    max_blocks = 0u;
	uint32_t    n_slots    = 0u;
	uint32_t    n_phys     = 0u;
	std::vector<uint32_t>           bt;    /* [n_slots][max_blocks] physical block ids */
	std::vector<uint8_t>            bytes; /* [n_phys * 16 * row_bytes] */
	std::vector<std::vector<float>> deq;   /* per slot [len][row_elems]: what attention must read back */

	const float *row(uint32_t slot, uint32_t pos) const { return deq[slot].data() + static_cast<size_t>(pos) * row_elems; }
};

HostPool build_pool(KvCacheType type, uint32_t row_elems, const std::vector<uint32_t> &lens, uint32_t seed, float amp)
{
	HostPool p;
	p.type      = type;
	p.row_elems = row_elems;
	p.row_bytes = static_cast<uint32_t>(kv_row_bytes(type, row_elems));
	p.n_slots   = static_cast<uint32_t>(lens.size());
	uint32_t max_len = 0u;
	for (uint32_t l : lens)
		max_len = std::max(max_len, l);
	p.max_blocks = KvBlockPool::blocks_for_tokens(max_len) + 1u;
	std::vector<uint32_t> order;
	for (uint32_t s = 0u; s < p.n_slots; s++)
		for (uint32_t b = 0u; b < KvBlockPool::blocks_for_tokens(lens[s]); b++)
			order.push_back(static_cast<uint32_t>(order.size()));
	p.n_phys = static_cast<uint32_t>(order.size()) + 1u;
	std::mt19937 rng(seed);
	std::shuffle(order.begin(), order.end(), rng);
	p.bt.assign(static_cast<size_t>(p.n_slots) * p.max_blocks, 0u);
	p.bytes.assign(static_cast<size_t>(p.n_phys) * kKvBlockSize * p.row_bytes, 0u);
	size_t next = 0u;
	std::uniform_real_distribution<float> u(-amp, amp);
	p.deq.resize(p.n_slots);
	for (uint32_t s = 0u; s < p.n_slots; s++) {
		for (uint32_t b = 0u; b < KvBlockPool::blocks_for_tokens(lens[s]); b++)
			p.bt[static_cast<size_t>(s) * p.max_blocks + b] = order[next++];
		p.deq[s].assign(static_cast<size_t>(lens[s]) * row_elems, 0.0f);
		for (uint32_t pos = 0u; pos < lens[s]; pos++) {
			std::vector<float> src(row_elems);
			for (float &x : src)
				x = u(rng);
			const uint32_t phys = p.bt[static_cast<size_t>(s) * p.max_blocks + (pos >> kKvBlockShift)];
			const uint64_t off = kv_pool_row_offset(phys, 0u, pos & (kKvBlockSize - 1u), 1u, p.row_bytes);
			quantize_kv_row(type, src.data(), p.bytes.data() + off, row_elems);
			axpy_kv_row(type, p.bytes.data() + off, 1.0f, p.deq[s].data() + static_cast<size_t>(pos) * row_elems, row_elems);
		}
	}
	return p;
}

void test_dsa_sparse_decode(const Gpu &g)
{
	Pso p1(g, "mla_decode_sparse_splitk_p1"), p2(g, "mla_decode_splitk_p2");
	CHECK(p1.valid() && p2.valid(), "mla_decode_sparse_splitk_p1 / mla_decode_splitk_p2 exist");
	struct Case {
		const char *name;
		KvCacheType type;
		uint32_t    kvl, rope, kpool, keep;
		bool        batched;
	};
	const Case cases[] = {
		{"F16 NoPE kpool 2 keep 8, single slot", KvCacheType::F16, 32u, 0u, 2u, 8u, false},
		{"F16 RoPE 8 kpool 4 keep 4, batched", KvCacheType::F16, 40u, 8u, 4u, 4u, true},
		{"Q8_0 NoPE kpool 1 keep 6, batched", KvCacheType::Q8_0, 64u, 0u, 1u, 6u, true},
		{"Q4_0 RoPE 32 kpool 3 keep 5, single slot", KvCacheType::Q4_0, 64u, 32u, 3u, 5u, false},
		{"F16 kv_lora 512 (full lane width) kpool 4 keep 24, batched", KvCacheType::F16, 512u, 0u, 4u, 24u, true},
		{"BF16 NoPE kpool 2 keep 8, single slot", KvCacheType::BF16, 32u, 0u, 2u, 8u, false},
		{"F8_E4M3 RoPE 8 kpool 4 keep 4, batched", KvCacheType::F8_E4M3, 40u, 8u, 4u, 4u, true},
		{"TQ4 RoPE 32 kpool 3 keep 5, single slot", KvCacheType::TQ4, 64u, 32u, 3u, 5u, false},
		{"TQ3 RoPE 32 kpool 2 keep 6, batched", KvCacheType::TQ3, 64u, 32u, 2u, 6u, true},
	};
	const uint32_t H = 3u, nope = 12u;
	for (const Case &c : cases) {
		const uint32_t row = c.kvl + c.rope, dq = nope + c.rope;
		const std::vector<uint32_t> lens = {150u, 131u, 90u};
		HostPool pool = build_pool(c.type, row, lens, 91u + c.kvl, 1.0f);
		const uint32_t n = 4u;
		const uint32_t b_slots[4] = {2u, 0u, 1u, 0u}, b_pos[4] = {80u, 12u, 120u, 149u}; /* 12: dense; others sparse */
		const uint32_t s_slot = 1u, s_pos0 = 60u;
		std::mt19937 rng(321u + c.kvl);
		const float amp = 1.0f / std::sqrt(static_cast<float>(row));
		const std::vector<float> q_abs = rand_vec(rng, static_cast<size_t>(n) * H * c.kvl, amp), q = rand_vec(rng, static_cast<size_t>(n) * H * dq, amp);
		const float scale = 1.5f;
		auto item_slot = [&](uint32_t t) { return c.batched ? b_slots[t] : s_slot; };
		auto item_pos  = [&](uint32_t t) { return c.batched ? b_pos[t] : s_pos0 + t; };

		/* Selection state as dsa_select_blocks would leave it: pick blocks by a deterministic pattern. */
		std::vector<uint32_t> sel(static_cast<size_t>(n) * c.keep, 0u), cnt(n, 0u);
		std::vector<std::vector<uint32_t>> ids(n);
		for (uint32_t t = 0u; t < n; t++) {
			const uint32_t seq = item_pos(t) + 1u, np = seq / c.kpool;
			if (np <= c.keep) {
				cnt[t] = GLM5_DSA_DENSE_SENTINEL;
				for (uint32_t s = 0u; s < seq; s++)
					ids[t].push_back(s);
				continue;
			}
			std::vector<uint32_t> blocks(np);
			std::iota(blocks.begin(), blocks.end(), 0u);
			std::shuffle(blocks.begin(), blocks.end(), rng);
			blocks.resize(c.keep);
			std::sort(blocks.begin(), blocks.end());
			cnt[t] = c.keep;
			for (uint32_t k = 0u; k < c.keep; k++) {
				sel[static_cast<size_t>(t) * c.keep + k] = blocks[k];
				for (uint32_t j = 0u; j < c.kpool; j++)
					ids[t].push_back(blocks[k] * c.kpool + j);
			}
			for (uint32_t s = np * c.kpool; s < seq; s++)
				ids[t].push_back(s);
		}

		/* Reference o_lat [n][H][kvl] in double over exactly those keys. */
		std::vector<double> ref(static_cast<size_t>(n) * H * c.kvl, 0.0);
		for (uint32_t t = 0u; t < n; t++) {
			for (uint32_t h = 0u; h < H; h++) {
				const float *qa = q_abs.data() + (static_cast<size_t>(t) * H + h) * c.kvl;
				const float *qp = q.data() + (static_cast<size_t>(t) * H + h) * dq + nope;
				std::vector<double> sc(ids[t].size());
				double mx = -1e300;
				for (size_t i = 0u; i < ids[t].size(); i++) {
					const float *r = pool.row(item_slot(t), ids[t][i]);
					double a = 0.0;
					for (uint32_t j = 0u; j < c.kvl; j++)
						a += static_cast<double>(qa[j]) * r[j];
					for (uint32_t j = 0u; j < c.rope; j++)
						a += static_cast<double>(qp[j]) * r[c.kvl + j];
					sc[i] = a * scale;
					mx = std::max(mx, sc[i]);
				}
				double z = 0.0;
				for (double &v : sc) {
					v = std::exp(v - mx);
					z += v;
				}
				for (size_t i = 0u; i < ids[t].size(); i++) {
					const float *r = pool.row(item_slot(t), ids[t][i]);
					for (uint32_t j = 0u; j < c.kvl; j++)
						ref[(static_cast<size_t>(t) * H + h) * c.kvl + j] += sc[i] / z * r[j];
				}
			}
		}

		for (uint32_t n_splits : {1u, 2u, 5u}) {
			Buf bqa = upload_vec(g, q_abs), bq = upload_vec(g, q), bpool = upload_vec(g, pool.bytes), bbt = upload_vec(g, pool.bt);
			Buf bsel = upload_vec(g, sel), bcnt = upload_vec(g, cnt);
			Buf bo_part = alloc_buf(g, static_cast<size_t>(n) * H * n_splits * c.kvl * 4u, 0xFFu);
			Buf bml = alloc_buf(g, static_cast<size_t>(n) * H * n_splits * 8u, 0xFFu);
			Buf bo = alloc_buf(g, static_cast<size_t>(n) * H * c.kvl * 4u);
			Glm5DsaSparseDecodeParams dp{};
			dp.n_items             = n;
			dp.n_heads             = H;
			dp.kv_lora             = c.kvl;
			dp.rope_dim            = c.rope;
			dp.slot_id             = s_slot;
			dp.pos_base            = s_pos0;
			dp.max_blocks_per_slot = pool.max_blocks;
			dp.kv_type             = static_cast<uint32_t>(c.type);
			dp.row_bytes           = pool.row_bytes;
			dp.is_batched          = c.batched ? 1u : 0u;
			dp.is_paged            = 1u;
			dp.n_splits            = n_splits;
			dp.q_stride            = dq;
			dp.q_pe_off            = nope;
			dp.kpool               = c.kpool;
			dp.keep_blocks         = c.keep;
			dp.scale               = scale;
			MlaDecodeReduceParams rp{};
			rp.n_items  = n;
			rp.n_heads  = H;
			rp.kv_lora  = c.kvl;
			rp.n_splits = n_splits;
			rp.kv_type  = static_cast<uint32_t>(c.type);
			CHECK(run_gpu(g, [&](id<MTLComputeCommandEncoder> enc) {
				[enc setComputePipelineState:p1.get()];
				[enc setBuffer:bqa.get() offset:0 atIndex:0];
				[enc setBuffer:bq.get() offset:0 atIndex:1];
				[enc setBuffer:bpool.get() offset:0 atIndex:2];
				[enc setBuffer:bbt.get() offset:0 atIndex:3];
				[enc setBytes:b_slots length:sizeof(b_slots) atIndex:4];
				[enc setBytes:b_pos length:sizeof(b_pos) atIndex:5];
				[enc setBuffer:bsel.get() offset:0 atIndex:6];
				[enc setBuffer:bcnt.get() offset:0 atIndex:7];
				[enc setBuffer:bo_part.get() offset:0 atIndex:8];
				[enc setBuffer:bml.get() offset:0 atIndex:9];
				[enc setBytes:&dp length:sizeof(dp) atIndex:10];
				[enc setThreadgroupMemoryLength:align16(4u * static_cast<size_t>(c.kvl) * 4u) atIndex:0];
				[enc dispatchThreadgroups:MTLSizeMake(H, n, n_splits) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
				[enc setComputePipelineState:p2.get()];
				[enc setBuffer:bo_part.get() offset:0 atIndex:0];
				[enc setBuffer:bml.get() offset:0 atIndex:1];
				[enc setBuffer:bo.get() offset:0 atIndex:2];
				[enc setBytes:&rp length:sizeof(rp) atIndex:3];
				[enc dispatchThreadgroups:MTLSizeMake(H, n, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
				return 0;
			}), "sparse decode kernels run");
			if (!close_vec(bo.read<float>(ref.size()), ref, 5e-5,
				       std::string("mla_decode_sparse_splitk_p1 + p2 / ") + c.name + " / " + std::to_string(n_splits) + " splits"))
				return;
		}
	}
	std::printf("  [PASS] mla_decode_sparse_splitk_p1 + p2 (F16 / Q8_0 / Q4_0, RoPE and NoPE, selected blocks + tail, dense items, 1-5 splits)\n");
}


#endif /* !CINDER_LIVE_HIP_TEST */
enum class QuantKind { None, Mlx4 };
enum class Layout { Original, MlxLm };

float bf16_round(float x)
{
	return bf16_to_f32(f32_to_bf16(x));
}

struct TempDir {
	fs::path path;
	explicit TempDir(const std::string &tag)
	{
		path = fs::temp_directory_path() / ("cinder_glm5_test_" + tag + "_" + std::to_string(getpid()));
		fs::remove_all(path);
		fs::create_directories(path);
	}
	~TempDir() { fs::remove_all(path); }
};

struct SynthCfg {
	uint32_t D = 64u, vocab = 48u;
	uint32_t layers = 4u, first_dense = 2u;
	std::vector<uint8_t> dsa_layer = {0u, 1u, 0u, 1u}; /* per trunk layer: 1 = DSA-MLA, 0 = KDA */
	uint32_t hc = 4u, sinkhorn = 6u;
	float    hc_eps = 1e-6f, rms_eps = 1e-5f;
	/* Kimi Delta Attention */
	uint32_t kh = 2u, kd = 32u, conv = 4u;
	float    lb = -5.0f;
	/* MLA geometry of the DSA layers (rope == 0: NoPE, the GLM-5.3-Flash configuration) */
	uint32_t H = 4u, nope = 32u, v = 32u, kvl = 32u, qlora = 32u, rope = 0u;
	float    rope_theta = 10000.0f;
	/* DSA indexer */
	uint32_t ih = 4u, id = 32u, kpool = 2u, topk = 64u;
	bool     compress = true; /* index_kpool_compress; false: an uncompressed indexer (kpool 1) with no key-pool tensors */
	/* MoE */
	uint32_t dense_ff = 64u, n_exp = 8u, top_k = 2u, d_ff_exp = 32u, n_shared = 1u;
	float    routed_scale = 1.7f;
	bool     norm_topk = true;
	float    swiglu_limit = 2.0f;
	bool     mtp = true, tied = false, presplit_kv_b = false;
	Layout   layout = Layout::Original;
	bool     wrapped = true; /* text_config wrapper (glm5_next) vs the flat glm5_next_text config */

	uint32_t kw() const { return kh * kd; }
	uint32_t dq() const { return nope + rope; }
	uint32_t row() const { return kvl + rope; }
	uint32_t d_ff_shared() const { return d_ff_exp * n_shared; }
	/* qk_head_dim ^ -0.5 (no YaRN), written independently of the library. */
	float    attn_scale() const { return static_cast<float>(1.0 / std::sqrt(static_cast<double>(dq()))); }
	bool     is_dsa(uint32_t l) const { return dsa_layer[l] != 0u; }
};

/* A weight matrix [rows][cols]: `w` holds exactly what the loader will reconstruct. */
struct Mat {
	uint32_t rows = 0u, cols = 0u;
	std::vector<float> w;
	QuantKind kind = QuantKind::None;
	std::vector<uint32_t> mlx_w;        /* MLX 4-bit codes, 8 per word, [rows][cols / 8] */
	std::vector<uint16_t> mlx_s, mlx_b; /* MLX bf16 scales / biases, [rows][cols / 32] */
};

Mat gen_mat(std::mt19937 &rng, uint32_t rows, uint32_t cols, float amp, QuantKind kind)
{
	Mat m;
	m.rows = rows;
	m.cols = cols;
	m.kind = kind;
	m.w.resize(static_cast<size_t>(rows) * cols);
	std::uniform_real_distribution<float> u(-amp, amp), jit(0.7f, 1.3f);
	if (kind == QuantKind::None) {
		for (float &x : m.w)
			x = bf16_round(u(rng));
		return m;
	}
	std::uniform_int_distribution<int> c4(0, 15);
	const uint32_t groups = cols / 32u;
	m.mlx_w.assign(static_cast<size_t>(rows) * (cols / 8u), 0u);
	m.mlx_s.resize(static_cast<size_t>(rows) * groups);
	m.mlx_b.resize(static_cast<size_t>(rows) * groups);
	for (uint32_t r = 0u; r < rows; r++) {
		for (uint32_t g = 0u; g < groups; g++) {
			const float j = jit(rng);
			const float s = bf16_round(2.0f * amp * j / 15.0f);
			const float b = bf16_round(-amp * j);
			m.mlx_s[static_cast<size_t>(r) * groups + g] = f32_to_bf16(s);
			m.mlx_b[static_cast<size_t>(r) * groups + g] = f32_to_bf16(b);
			for (uint32_t i = 0u; i < 32u; i++) {
				const uint32_t q = static_cast<uint32_t>(c4(rng));
				m.w[static_cast<size_t>(r) * cols + g * 32u + i] = static_cast<float>(q) * s + b;
				m.mlx_w[static_cast<size_t>(r) * (cols / 8u) + g * 4u + i / 8u] |= q << (4u * (i % 8u));
			}
		}
	}
	return m;
}

/* Row-wise concatenation of same-shaped matrices: the stacked-experts tensor of an mlx-lm checkpoint. */
Mat stack_mats(const std::vector<Mat> &ms)
{
	Mat s;
	s.rows = 0u;
	s.cols = ms[0].cols;
	s.kind = ms[0].kind;
	for (const Mat &m : ms) {
		s.rows += m.rows;
		s.w.insert(s.w.end(), m.w.begin(), m.w.end());
		s.mlx_w.insert(s.mlx_w.end(), m.mlx_w.begin(), m.mlx_w.end());
		s.mlx_s.insert(s.mlx_s.end(), m.mlx_s.begin(), m.mlx_s.end());
		s.mlx_b.insert(s.mlx_b.end(), m.mlx_b.begin(), m.mlx_b.end());
	}
	return s;
}

std::vector<float> norm_vec(std::mt19937 &rng, size_t n)
{
	std::uniform_real_distribution<float> u(-0.25f, 0.25f);
	std::vector<float> v(n);
	for (float &x : v)
		x = bf16_round(1.0f + u(rng));
	return v;
}

std::vector<float> small_vec(std::mt19937 &rng, size_t n, float amp)
{
	std::uniform_real_distribution<float> u(-amp, amp);
	std::vector<float> v(n);
	for (float &x : v)
		x = bf16_round(u(rng));
	return v;
}

struct HcW {
	std::vector<float> fn, base, scale;
};

struct KdaW {
	Mat q, k, v, f_a, f_b, g_a, g_b, b, o;
	std::vector<float> conv_q, conv_k, conv_v; /* [width][conv] taps, oldest first */
	std::vector<float> a_log, dt_bias, o_norm;
};

struct DsaW {
	Mat q_a, q_b, kv_a, kv_b, embed_q, unembed_out, o;
	std::vector<float> q_a_norm, kv_a_norm;
	Mat wq_b, wk, wproj, gate;                 /* indexer; `gate` is index_kpool_compress_gate [id][D], never quantized */
	std::vector<float> k_norm_w, k_norm_b, ape; /* ape [kpool][id] */
};

struct FfnW {
	bool moe = false;
	Mat gate, up, down;
	Mat router; /* [E][D], never quantized */
	std::vector<float> router_bias;
	std::vector<Mat> exp_gate, exp_up, exp_down;
	Mat sh_gate, sh_up, sh_down;
};

struct SynthLayer {
	bool dsa = false;
	std::vector<float> attn_norm, ffn_norm;
	HcW hc_attn, hc_ffn; /* empty for the MTP layer */
	KdaW kda;
	DsaW mla;
	FfnW ffn;
};

struct SynthModel {
	SynthCfg c;
	Mat embed, lm_head;
	std::vector<float> out_norm;
	std::vector<SynthLayer> layers;
	SynthLayer mtp;
	Mat eh;
	std::vector<float> enorm, hnorm, head_norm;
};

HcW gen_hc(const SynthCfg &c, std::mt19937 &rng)
{
	HcW h;
	const uint32_t rows = (2u + c.hc) * c.hc;
	h.fn    = small_vec(rng, static_cast<size_t>(rows) * c.hc * c.D, 1.0f / 16.0f);
	h.base  = small_vec(rng, rows, 1.0f);
	std::uniform_real_distribution<float> us(0.3f, 1.2f);
	h.scale = {bf16_round(us(rng)), bf16_round(us(rng)), bf16_round(us(rng))};
	return h;
}

FfnW gen_ffn(const SynthCfg &c, std::mt19937 &rng, QuantKind qk, bool moe)
{
	auto amp = [](uint32_t in) { return 1.7f / std::sqrt(static_cast<float>(in)); };
	FfnW f;
	f.moe = moe;
	if (!moe) {
		f.gate = gen_mat(rng, c.dense_ff, c.D, amp(c.D), qk);
		f.up   = gen_mat(rng, c.dense_ff, c.D, amp(c.D), qk);
		f.down = gen_mat(rng, c.D, c.dense_ff, amp(c.dense_ff), qk);
		return f;
	}
	f.router = gen_mat(rng, c.n_exp, c.D, 3.0f / std::sqrt(static_cast<float>(c.D)), QuantKind::None);
	f.router_bias = small_vec(rng, c.n_exp, 0.4f);
	for (uint32_t e = 0u; e < c.n_exp; e++) {
		f.exp_gate.push_back(gen_mat(rng, c.d_ff_exp, c.D, amp(c.D), qk));
		f.exp_up.push_back(gen_mat(rng, c.d_ff_exp, c.D, amp(c.D), qk));
		f.exp_down.push_back(gen_mat(rng, c.D, c.d_ff_exp, amp(c.d_ff_exp), qk));
	}
	f.sh_gate = gen_mat(rng, c.d_ff_shared(), c.D, amp(c.D), qk);
	f.sh_up   = gen_mat(rng, c.d_ff_shared(), c.D, amp(c.D), qk);
	f.sh_down = gen_mat(rng, c.D, c.d_ff_shared(), amp(c.d_ff_shared()), qk);
	return f;
}

SynthLayer gen_layer(const SynthCfg &c, std::mt19937 &rng, QuantKind qk, bool dsa, bool moe, bool with_hc)
{
	auto amp = [](uint32_t in) { return 1.7f / std::sqrt(static_cast<float>(in)); };
	SynthLayer L;
	L.dsa       = dsa;
	L.attn_norm = norm_vec(rng, c.D);
	L.ffn_norm  = norm_vec(rng, c.D);
	if (with_hc) {
		L.hc_attn = gen_hc(c, rng);
		L.hc_ffn  = gen_hc(c, rng);
	}
	if (!dsa) {
		KdaW &k = L.kda;
		k.q = gen_mat(rng, c.kw(), c.D, amp(c.D), qk);
		k.k = gen_mat(rng, c.kw(), c.D, amp(c.D), qk);
		k.v = gen_mat(rng, c.kw(), c.D, amp(c.D), qk);
		k.f_a = gen_mat(rng, c.kd, c.D, amp(c.D), qk);
		k.f_b = gen_mat(rng, c.kw(), c.kd, 2.5f * amp(c.kd), qk);
		k.g_a = gen_mat(rng, c.kd, c.D, amp(c.D), qk);
		k.g_b = gen_mat(rng, c.kw(), c.kd, 2.5f * amp(c.kd), qk);
		k.b   = gen_mat(rng, c.kh, c.D, 2.0f * amp(c.D), qk);
		k.o   = gen_mat(rng, c.D, c.kw(), amp(c.kw()), qk);
		k.conv_q = small_vec(rng, static_cast<size_t>(c.kw()) * c.conv, 0.8f);
		k.conv_k = small_vec(rng, static_cast<size_t>(c.kw()) * c.conv, 0.8f);
		k.conv_v = small_vec(rng, static_cast<size_t>(c.kw()) * c.conv, 0.8f);
		k.a_log    = small_vec(rng, c.kh, 0.7f);
		k.dt_bias  = small_vec(rng, c.kw(), 1.0f);
		k.o_norm   = norm_vec(rng, c.kd);
	} else {
		DsaW &m = L.mla;
		m.q_a      = gen_mat(rng, c.qlora, c.D, amp(c.D), qk);
		m.q_a_norm = norm_vec(rng, c.qlora);
		m.q_b      = gen_mat(rng, c.H * c.dq(), c.qlora, amp(c.qlora), qk);
		m.kv_a      = gen_mat(rng, c.row(), c.D, amp(c.D), qk);
		m.kv_a_norm = norm_vec(rng, c.kvl);
		m.kv_b      = gen_mat(rng, c.H * (c.nope + c.v), c.kvl, amp(c.kvl), qk);
		if (c.presplit_kv_b) {
			/* mlx-lm splits kv_b per head: embed_q[h] = W_UK[h]^T ([kv_lora][nope]), unembed_out[h] = W_UV[h] ([v][kv_lora]). */
			m.embed_q     = gen_mat(rng, c.H * c.kvl, c.nope, amp(c.nope), qk);
			m.unembed_out = gen_mat(rng, c.H * c.v, c.kvl, amp(c.kvl), qk);
			for (uint32_t h = 0u; h < c.H; h++) {
				for (uint32_t j = 0u; j < c.kvl; j++) {
					for (uint32_t i = 0u; i < c.nope; i++)
						m.kv_b.w[(static_cast<size_t>(h) * (c.nope + c.v) + i) * c.kvl + j] =
							m.embed_q.w[(static_cast<size_t>(h) * c.kvl + j) * c.nope + i];
					for (uint32_t i = 0u; i < c.v; i++)
						m.kv_b.w[(static_cast<size_t>(h) * (c.nope + c.v) + c.nope + i) * c.kvl + j] =
							m.unembed_out.w[(static_cast<size_t>(h) * c.v + i) * c.kvl + j];
				}
			}
		}
		m.o       = gen_mat(rng, c.D, c.H * c.v, amp(c.H * c.v), qk);
		m.wq_b    = gen_mat(rng, c.ih * c.id, c.qlora, 2.0f * amp(c.qlora), qk);
		m.wk      = gen_mat(rng, c.id, c.D, amp(c.D), qk);
		m.wproj   = gen_mat(rng, c.ih, c.D, 4.0f * amp(c.D), qk);
		m.gate    = gen_mat(rng, c.id, c.D, 2.0f * amp(c.D), QuantKind::None);
		m.k_norm_w = norm_vec(rng, c.id);
		m.k_norm_b = small_vec(rng, c.id, 0.3f);
		m.ape      = small_vec(rng, static_cast<size_t>(c.kpool) * c.id, 1.0f);
	}
	L.ffn = gen_ffn(c, rng, qk, moe);
	return L;
}

SynthModel gen_model(const SynthCfg &c, uint32_t seed, QuantKind qk)
{
	std::mt19937 rng(seed);
	SynthModel m;
	m.c = c;
	m.embed    = gen_mat(rng, c.vocab, c.D, 1.0f, qk);
	m.lm_head  = gen_mat(rng, c.vocab, c.D, 1.7f / std::sqrt(static_cast<float>(c.D)), qk);
	m.out_norm = norm_vec(rng, c.D);
	for (uint32_t l = 0u; l < c.layers; l++)
		m.layers.push_back(gen_layer(c, rng, qk, c.is_dsa(l), l >= c.first_dense, true));
	if (c.mtp) {
		m.mtp       = gen_layer(c, rng, qk, true, true, false);
		m.eh        = gen_mat(rng, c.D, 2u * c.D, 1.2f / std::sqrt(static_cast<float>(2u * c.D)), qk);
		m.enorm     = norm_vec(rng, c.D);
		m.hnorm     = norm_vec(rng, c.D);
		m.head_norm = norm_vec(rng, c.D);
	}
	return m;
}

std::vector<uint8_t> f32_bytes(const std::vector<float> &v)
{
	std::vector<uint8_t> b(v.size() * 4u);
	std::memcpy(b.data(), v.data(), b.size());
	return b;
}

/* ---- safetensors writer ---------------------------------------------------- */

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
	const uint64_t hlen = hstr.size();
	f.write(reinterpret_cast<const char *>(&hlen), 8);
	f.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
	for (const auto &t : tensors)
		f.write(reinterpret_cast<const char *>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
}

void write_text(const fs::path &path, const std::string &s)
{
	std::ofstream f(path, std::ios::binary);
	f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

/* A float tensor of any shape as BF16 (every small tensor is generated bf16-representable) or F32. */
void sf_floats(std::vector<SfTensor> &ts, const std::string &name, const std::vector<float> &v,
	       std::vector<uint64_t> shape, bool f32 = false)
{
	SfTensor t;
	t.name  = name;
	t.shape = std::move(shape);
	if (f32) {
		t.dtype = "F32";
		t.bytes = f32_bytes(v);
	} else {
		t.dtype = "BF16";
		t.bytes.resize(v.size() * 2u);
		for (size_t i = 0u; i < v.size(); i++) {
			const uint16_t h = f32_to_bf16(v[i]);
			std::memcpy(t.bytes.data() + i * 2u, &h, 2u);
		}
	}
	ts.push_back(std::move(t));
}

void sf_vec(std::vector<SfTensor> &ts, const std::string &name, const std::vector<float> &v)
{
	sf_floats(ts, name, v, {v.size()});
}

/* `heads` stacked matrices as one tensor [heads][rows / heads][cols] (heads == 0: a plain 2D matrix). */
void sf_mat_n(std::vector<SfTensor> &ts, const std::string &stem, const Mat &m, uint32_t heads)
{
	const uint64_t per = heads ? m.rows / heads : m.rows;
	auto shape = [&](uint64_t cols) {
		return heads ? std::vector<uint64_t>{heads, per, cols} : std::vector<uint64_t>{per, cols};
	};
	if (m.kind == QuantKind::Mlx4) {
		SfTensor w;
		w.name  = stem + ".weight";
		w.dtype = "U32";
		w.shape = shape(m.cols / 8u);
		w.bytes.resize(m.mlx_w.size() * 4u);
		std::memcpy(w.bytes.data(), m.mlx_w.data(), w.bytes.size());
		ts.push_back(std::move(w));
		for (int which = 0; which < 2; which++) {
			const std::vector<uint16_t> &src = which == 0 ? m.mlx_s : m.mlx_b;
			SfTensor t;
			t.name  = stem + (which == 0 ? ".scales" : ".biases");
			t.dtype = "BF16";
			t.shape = shape(m.cols / 32u);
			t.bytes.resize(src.size() * 2u);
			std::memcpy(t.bytes.data(), src.data(), t.bytes.size());
			ts.push_back(std::move(t));
		}
		return;
	}
	sf_floats(ts, stem + ".weight", m.w, shape(m.cols), /*f32=*/true);
}

void sf_mat(std::vector<SfTensor> &ts, const std::string &stem, const Mat &m)
{
	sf_mat_n(ts, stem, m, 0u);
}

/* One hyper-connection parameter set: original `hc_attn_fn` / mlx-lm `attn_hc.fn` names. */
void sf_hc(std::vector<SfTensor> &ts, const SynthCfg &c, const std::string &p, const char *site, const HcW &h)
{
	const bool mlx = c.layout == Layout::MlxLm;
	const std::string base = mlx ? p + site + "_hc." : p + "hc_" + site + "_";
	const uint64_t rows = (2u + c.hc) * c.hc;
	sf_floats(ts, base + "fn", h.fn, {rows, static_cast<uint64_t>(c.hc) * c.D});
	sf_vec(ts, base + "base", h.base);
	sf_vec(ts, base + "scale", h.scale);
}

void sf_ffn(std::vector<SfTensor> &ts, const SynthCfg &c, const std::string &p, const FfnW &f)
{
	if (!f.moe) {
		sf_mat(ts, p + "mlp.gate_proj", f.gate);
		sf_mat(ts, p + "mlp.up_proj", f.up);
		sf_mat(ts, p + "mlp.down_proj", f.down);
		return;
	}
	sf_mat(ts, p + "mlp.gate", f.router);
	sf_vec(ts, p + "mlp.gate.e_score_correction_bias", f.router_bias);
	if (c.layout == Layout::MlxLm) {
		sf_mat_n(ts, p + "mlp.switch_mlp.gate_proj", stack_mats(f.exp_gate), c.n_exp);
		sf_mat_n(ts, p + "mlp.switch_mlp.up_proj", stack_mats(f.exp_up), c.n_exp);
		sf_mat_n(ts, p + "mlp.switch_mlp.down_proj", stack_mats(f.exp_down), c.n_exp);
	} else {
		for (uint32_t e = 0u; e < c.n_exp; e++) {
			const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
			sf_mat(ts, ep + "gate_proj", f.exp_gate[e]);
			sf_mat(ts, ep + "up_proj", f.exp_up[e]);
			sf_mat(ts, ep + "down_proj", f.exp_down[e]);
		}
	}
	sf_mat(ts, p + "mlp.shared_experts.gate_proj", f.sh_gate);
	sf_mat(ts, p + "mlp.shared_experts.up_proj", f.sh_up);
	sf_mat(ts, p + "mlp.shared_experts.down_proj", f.sh_down);
}

/* `p` is the layer prefix; the MTP block is the layer after the trunk (original) or `mtp.0.block.` (mlx-lm). */
void sf_layer(std::vector<SfTensor> &ts, const SynthCfg &c, const SynthLayer &L, const std::string &p, bool with_hc)
{
	const bool mlx = c.layout == Layout::MlxLm;
	sf_vec(ts, p + "input_layernorm.weight", L.attn_norm);
	sf_vec(ts, p + "post_attention_layernorm.weight", L.ffn_norm);
	if (with_hc) {
		sf_hc(ts, c, p, "attn", L.hc_attn);
		sf_hc(ts, c, p, "ffn", L.hc_ffn);
	}
	const std::string a = p + "self_attn.";
	if (!L.dsa) {
		const KdaW &k = L.kda;
		sf_mat(ts, a + "q_proj", k.q);
		sf_mat(ts, a + "k_proj", k.k);
		sf_mat(ts, a + "v_proj", k.v);
		sf_mat(ts, a + "o_proj", k.o);
		sf_mat(ts, a + "g_a_proj", k.g_a);
		sf_mat(ts, a + "g_b_proj", k.g_b);
		sf_mat(ts, a + "b_proj", k.b);
		sf_vec(ts, a + "o_norm.weight", k.o_norm);
		const std::string f = mlx ? a + "forget_gate." : a;
		sf_mat(ts, f + "f_a_proj", k.f_a);
		sf_mat(ts, f + "f_b_proj", k.f_b);
		sf_floats(ts, f + "A_log", k.a_log, mlx ? std::vector<uint64_t>{c.kh} : std::vector<uint64_t>{1u, 1u, c.kh, 1u}, /*f32=*/true);
		sf_vec(ts, f + "dt_bias", k.dt_bias);
		const uint64_t W = c.kw();
		if (mlx) {
			std::vector<float> fused(k.conv_q);
			fused.insert(fused.end(), k.conv_k.begin(), k.conv_k.end());
			fused.insert(fused.end(), k.conv_v.begin(), k.conv_v.end());
			sf_floats(ts, a + "conv1d.weight", fused, {3u * W, c.conv, 1u});
		} else {
			sf_floats(ts, a + "q_conv1d.weight", k.conv_q, {W, 1u, c.conv});
			sf_floats(ts, a + "k_conv1d.weight", k.conv_k, {W, 1u, c.conv});
			sf_floats(ts, a + "v_conv1d.weight", k.conv_v, {W, 1u, c.conv});
		}
	} else {
		const DsaW &m = L.mla;
		sf_mat(ts, a + "q_a_proj", m.q_a);
		sf_vec(ts, a + "q_a_layernorm.weight", m.q_a_norm);
		sf_mat(ts, a + "q_b_proj", m.q_b);
		sf_mat(ts, a + "kv_a_proj_with_mqa", m.kv_a);
		sf_vec(ts, a + "kv_a_layernorm.weight", m.kv_a_norm);
		if (c.presplit_kv_b) {
			sf_mat_n(ts, a + "embed_q", m.embed_q, c.H);
			sf_mat_n(ts, a + "unembed_out", m.unembed_out, c.H);
		} else {
			sf_mat(ts, a + "kv_b_proj", m.kv_b);
		}
		sf_mat(ts, a + "o_proj", m.o);
		const std::string ix = a + "indexer.";
		sf_mat(ts, ix + "wq_b", m.wq_b);
		sf_mat(ts, ix + "wk", m.wk);
		sf_mat(ts, ix + "weights_proj", m.wproj);
		sf_vec(ts, ix + "k_norm.weight", m.k_norm_w);
		sf_vec(ts, ix + "k_norm.bias", m.k_norm_b);
		if (c.compress) {
			sf_floats(ts, ix + "index_kpool_compress_ape", m.ape, {c.kpool, c.id});
			sf_floats(ts, ix + "index_kpool_compress_gate", m.gate.w, {c.id, c.D});
		}
	}
	sf_ffn(ts, c, p, L.ffn);
}

JsonValue hf_config_json(const SynthCfg &c, QuantKind qk)
{
	JsonValue t = JsonValue::make_object();
	t["model_type"] = "glm5_next_text";
	t["vocab_size"] = static_cast<int64_t>(c.vocab);
	t["hidden_size"] = static_cast<int64_t>(c.D);
	t["intermediate_size"] = static_cast<int64_t>(c.dense_ff);
	t["moe_intermediate_size"] = static_cast<int64_t>(c.d_ff_exp);
	t["num_hidden_layers"] = static_cast<int64_t>(c.layers);
	t["num_attention_heads"] = static_cast<int64_t>(c.H);
	t["num_key_value_heads"] = static_cast<int64_t>(c.H);
	t["head_dim"] = 0;
	t["n_routed_experts"] = static_cast<int64_t>(c.n_exp);
	t["n_shared_experts"] = static_cast<int64_t>(c.n_shared);
	t["num_experts_per_tok"] = static_cast<int64_t>(c.top_k);
	t["first_k_dense_replace"] = static_cast<int64_t>(c.first_dense);
	t["n_group"] = 1;
	t["topk_group"] = 1;
	t["routed_scaling_factor"] = static_cast<double>(c.routed_scale);
	t["norm_topk_prob"] = c.norm_topk;
	t["scoring_func"] = "sigmoid";
	t["topk_method"] = "noaux_tc";
	if (c.swiglu_limit > 0.0f)
		t["swiglu_limit"] = static_cast<double>(c.swiglu_limit);
	t["q_lora_rank"] = static_cast<int64_t>(c.qlora);
	t["kv_lora_rank"] = static_cast<int64_t>(c.kvl);
	t["qk_nope_head_dim"] = static_cast<int64_t>(c.nope);
	t["v_head_dim"] = static_cast<int64_t>(c.v);
	t["qk_rope_head_dim"] = static_cast<int64_t>(c.rope);
	if (c.rope == 0u)
		t["mla_use_nope"] = true;
	t["rope_theta"] = static_cast<double>(c.rope_theta);
	t["index_n_heads"] = static_cast<int64_t>(c.ih);
	t["index_head_dim"] = static_cast<int64_t>(c.id);
	t["index_topk"] = static_cast<int64_t>(c.topk);
	t["index_kpool"] = static_cast<int64_t>(c.kpool);
	t["index_kpool_compress"] = c.compress;
	t["index_kpool_always_select_tail"] = true;
	t["index_share_for_mtp_iteration"] = true;
	t["indexer_rope_interleave"] = true;
	t["mhc"] = true;
	t["hc_mult"] = static_cast<int64_t>(c.hc);
	t["hc_eps"] = static_cast<double>(c.hc_eps);
	t["hc_sinkhorn_iters"] = static_cast<int64_t>(c.sinkhorn);
	t["rms_norm_eps"] = static_cast<double>(c.rms_eps);
	t["max_position_embeddings"] = 256;
	t["tie_word_embeddings"] = c.tied;
	t["num_nextn_predict_layers"] = static_cast<int64_t>(c.mtp ? 1 : 0);

	JsonValue lac = JsonValue::make_object();
	lac["num_heads"] = static_cast<int64_t>(c.kh);
	lac["head_dim"] = static_cast<int64_t>(c.kd);
	lac["short_conv_kernel_size"] = static_cast<int64_t>(c.conv);
	lac["gate_lower_bound"] = static_cast<double>(c.lb);
	JsonValue full = JsonValue::make_array(), kda = JsonValue::make_array();
	JsonValue types = JsonValue::make_array(), mlp = JsonValue::make_array(), indexer = JsonValue::make_array();
	for (uint32_t l = 0u; l < c.layers; l++) {
		(c.is_dsa(l) ? full : kda).push_back(static_cast<int64_t>(l));
		types.push_back(c.is_dsa(l) ? "deepseek_sparse_attention" : "linear_attention");
		mlp.push_back(l < c.first_dense ? "dense" : "sparse");
		indexer.push_back("full");
	}
	lac["full_attn_layers"] = std::move(full);
	lac["kda_layers"] = std::move(kda);
	t["linear_attn_config"] = std::move(lac);
	t["layer_types"] = std::move(types);
	t["mlp_layer_types"] = std::move(mlp);
	t["indexer_types"] = std::move(indexer);

	JsonValue root;
	if (c.wrapped) {
		root = JsonValue::make_object();
		root["model_type"] = "glm5_next";
		root["tie_word_embeddings"] = c.tied;
		root["text_config"] = std::move(t);
	} else {
		root = std::move(t);
	}
	if (qk == QuantKind::Mlx4) {
		JsonValue q = JsonValue::make_object();
		q["bits"] = 4;
		q["group_size"] = 32;
		root["quantization"] = std::move(q);
	}
	return root;
}

/* A minimal HF tokenizer.json whose vocabulary is the placeholder pieces t0 .. t<vocab - 1>. */
void write_tiny_tokenizer(const fs::path &dir, uint32_t vocab_size)
{
	JsonValue vocab = JsonValue::make_object();
	for (uint32_t i = 0u; i < vocab_size; i++)
		vocab["t" + std::to_string(i)] = static_cast<int64_t>(i);
	JsonValue model = JsonValue::make_object();
	model["type"]   = "BPE";
	model["vocab"]  = std::move(vocab);
	model["merges"] = JsonValue::make_array();
	JsonValue root  = JsonValue::make_object();
	root["model"]   = std::move(model);
	write_text(dir / "tokenizer.json", json_stringify(root));
}

void write_mlx_dir(const SynthModel &m, const fs::path &dir, QuantKind qk, const JsonValue *cfg_override = nullptr,
		   const std::function<void(std::vector<SfTensor> &)> &mutate = nullptr, bool mtp_only = false)
{
	const SynthCfg &c = m.c;
	const bool mlx = c.layout == Layout::MlxLm;
	const std::string root = mlx ? "language_model.model." : "model.language_model.";
	std::vector<SfTensor> ts;
	sf_mat(ts, root + "embed_tokens", m.embed);
	sf_vec(ts, root + "norm.weight", m.out_norm);
	if (!c.tied)
		sf_mat(ts, mlx ? "language_model.lm_head" : "lm_head", m.lm_head);
	for (uint32_t l = 0u; !mtp_only && l < c.layers; l++)
		sf_layer(ts, c, m.layers[l], root + "layers." + std::to_string(l) + ".", true);
	if (c.mtp) {
		if (mlx) {
			const std::string p = "language_model.mtp.0.";
			sf_layer(ts, c, m.mtp, p + "block.", false);
			sf_mat(ts, p + "eh_proj", m.eh);
			sf_vec(ts, p + "enorm.weight", m.enorm);
			sf_vec(ts, p + "hnorm.weight", m.hnorm);
			sf_vec(ts, p + "norm.weight", m.head_norm);
		} else {
			const std::string p = root + "layers." + std::to_string(c.layers) + ".";
			sf_layer(ts, c, m.mtp, p, false);
			sf_mat(ts, p + "eh_proj", m.eh);
			sf_vec(ts, p + "enorm.weight", m.enorm);
			sf_vec(ts, p + "hnorm.weight", m.hnorm);
			sf_vec(ts, p + "shared_head.norm.weight", m.head_norm);
			/* Duplicates of the trunk embedding / head the loader must ignore. */
			sf_mat(ts, p + "embed_tokens", m.embed);
			sf_mat(ts, p + "shared_head.head", m.lm_head);
		}
	}
	if (mutate)
		mutate(ts);
	write_safetensors_file(dir / "model.safetensors", ts);
	write_text(dir / "config.json", json_stringify(cfg_override ? *cfg_override : hf_config_json(c, qk)));
	write_tiny_tokenizer(dir, c.vocab);
}

class ScopedSharedBuf {
public:
	ScopedSharedBuf() = default;
	~ScopedSharedBuf()
	{
		if (buf_)
			(void)macrdna_metal_buf_destroy(buf_);
		if (mctx_)
			macrdna_metal_ctx_destroy(mctx_);
	}
	ScopedSharedBuf(const ScopedSharedBuf &) = delete;
	ScopedSharedBuf &operator=(const ScopedSharedBuf &) = delete;

	bool init(size_t min_bytes)
	{
		if (macrdna_metal_ctx_create(&mctx_) != 0 || !mctx_)
			return false;
		const size_t sz = ((std::max<size_t>(min_bytes, MACRDNA_METAL_PAGE_SIZE) + MACRDNA_METAL_PAGE_SIZE - 1u) /
				   MACRDNA_METAL_PAGE_SIZE) * MACRDNA_METAL_PAGE_SIZE;
		void *raw = nullptr;
		if (posix_memalign(&raw, MACRDNA_METAL_PAGE_SIZE, sz) != 0 || !raw)
			return false;
		std::memset(raw, 0, sz);
		auto free_raw = [](void *, void *ptr, size_t) { std::free(ptr); };
		if (macrdna_metal_buf_wrap(mctx_, raw, 0u, sz, MACRDNA_METAL_FLAG_ALLOW_STAGED, free_raw, nullptr,
					  &buf_) != 0 || !buf_) {
			std::free(raw);
			return false;
		}
		return true;
	}
	macrdna_metal_buf_t *buf() const { return buf_; }
	uint8_t *host() const
	{
		struct macrdna_metal_buf_info info{};
		return (buf_ && macrdna_metal_buf_get_info(buf_, &info) == 0) ? static_cast<uint8_t *>(info.cpu_ptr) : nullptr;
	}

private:
	macrdna_metal_ctx_t *mctx_ = nullptr;
	macrdna_metal_buf_t *buf_  = nullptr;
};


/* ------------------------------------------------------------------------ */
/* Glm5Next end to end: MetalBackend against CpuRefBackend                  */
/* ------------------------------------------------------------------------ */

#define CHECK_NEAR(a, b, tol, msg)                                                                 \
	do {                                                                                       \
		const double a_ = static_cast<double>(a);                                          \
		const double b_ = static_cast<double>(b);                                          \
		if (!(std::fabs(a_ - b_) <= static_cast<double>(tol))) {                           \
			std::fprintf(stderr, "[FAIL] %s:%d: %s (%.9g vs %.9g)\n", __FILE__, __LINE__, (msg), a_, b_); \
			g_fails++;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

std::vector<int32_t> rand_tokens(uint32_t seed, size_t n, uint32_t vocab)
{
	std::mt19937 rng(seed);
	std::uniform_int_distribution<int32_t> u(0, static_cast<int32_t>(vocab) - 1);
	std::vector<int32_t> t(n);
	for (int32_t &x : t)
		x = u(rng);
	return t;
}

enum class Dev { Cpu, Metal };

struct Rig {
	std::unique_ptr<ModelStore> store;
	ModelConfig cfg;
	std::unique_ptr<ComputeBackend> be;
};

/* Opens the checkpoint and loads layers [first, last) into a fresh backend; returns the load's errno (0: ok). */
int open_rig_range(const std::string &path, Dev dev, MatmulPath mp, Rig &r, uint32_t first, uint32_t last, const ExpertSlice &slice,
		   bool embed, bool head)
{
	std::string err;
	if (open_model_store(path, r.store, &err) != 0 || r.store->parse_model_config(r.cfg, &err) != 0) {
		std::fprintf(stderr, "[FAIL] cannot open '%s': %s\n", path.c_str(), err.c_str());
		g_fails++;
		return -EIO;
	}
	r.be = dev == Dev::Metal ? create_primary_gpu_backend() : create_cpu_backend();
	if (!r.be)
		return -ENODEV;
	if (dev == Dev::Metal) {
		const int prc = r.be->set_matmul_path(mp);
		if (prc != 0)
			return prc;
	}
	return r.be->load_model(*r.store, r.cfg, first, last, embed, head, slice);
}

int open_rig(const std::string &path, Dev dev, MatmulPath mp, Rig &r, const ExpertSlice &slice = {}, bool embed = true, bool head = true)
{
	std::string err;
	ModelConfig probe;
	std::unique_ptr<ModelStore> st;
	const uint32_t n_layers = (open_model_store(path, st, &err) == 0 && st->parse_model_config(probe, &err) == 0) ? probe.n_layers : 0u;
	return open_rig_range(path, dev, mp, r, 0u, n_layers, slice, embed, head);
}

bool make_rig(const std::string &path, Dev dev, MatmulPath mp, Rig &r, uint32_t max_seq, uint32_t slots, bool load_mtp = false)
{
	ExpertSlice slice;
	slice.load_mtp = load_mtp;
	int rc = open_rig(path, dev, mp, r, slice);
	if (rc == 0)
		rc = r.be->alloc_state_slots(max_seq, slots);
	if (rc != 0) {
		std::fprintf(stderr, "[FAIL] %s rig for '%s': %d\n", dev == Dev::Metal ? kPrimaryName : "CPU", path.c_str(), rc);
		g_fails++;
		return false;
	}
	return true;
}

bool forward(Rig &r, uint32_t slot, uint32_t pos, const int32_t *toks, uint32_t n, std::vector<float> &logits)
{
	logits.assign(static_cast<size_t>(n) * r.cfg.vocab_size, 0.0f);
	int rc = r.be->embed_tokens(toks, n);
	if (rc == 0)
		rc = r.be->run_layer_range_slot(0u, r.cfg.n_layers, slot, pos, n);
	if (rc == 0)
		rc = r.be->final_norm_and_lm_head(n, false, logits.data());
	if (rc != 0) {
		std::fprintf(stderr, "[FAIL] forward slot %u pos %u n %u -> %d\n", slot, pos, n, rc);
		g_fails++;
		return false;
	}
	return true;
}

bool logits_match(const float *got, const float *want, size_t n, double tol, const std::string &what)
{
	double scale = 1.0, worst = 0.0;
	size_t at = 0u;
	for (size_t i = 0u; i < n; i++)
		scale = std::max(scale, std::fabs(static_cast<double>(want[i])));
	for (size_t i = 0u; i < n; i++) {
		const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(want[i]));
		if (!(d <= worst)) {
			worst = d;
			at = i;
		}
	}
	g_worst_rel = std::max(g_worst_rel, worst / scale);
	if (!(worst <= tol * scale)) {
		std::fprintf(stderr, "[FAIL] %s: logits differ by %.3e at element %zu (got %.6g, want %.6g; limit %.3e)\n", what.c_str(), worst, at,
			     static_cast<double>(got[at]), static_cast<double>(want[at]), tol * scale);
		g_fails++;
		return false;
	}
	return true;
}

float max_abs_diff(const float *a, const float *b, size_t n)
{
	float d = 0.0f;
	for (size_t i = 0u; i < n; i++)
		d = std::max(d, std::fabs(a[i] - b[i]));
	return d;
}

bool materialize(const SynthModel &m, QuantKind qk, TempDir &td, const std::string &tag, std::string &path,
		 bool mtp_only = false)
{
	const fs::path dir = td.path / tag;
	fs::create_directories(dir);
	write_mlx_dir(m, dir, qk, nullptr, nullptr, mtp_only);
	path = dir.string();
	return true;
}

/* A matmul path of MetalBackend and the tolerance its logits keep against CpuRefBackend (FP16 operands on the matrix-core paths). */
struct PathCase {
	const char *name;
	MatmulPath  mp;
	double      tol;
};

std::vector<PathCase> metal_paths()
{
	std::vector<PathCase> v;
#ifdef CINDER_LIVE_HIP_TEST
	for (const PathCase &p : {PathCase{"scalar", MatmulPath::Scalar, 2e-3}, PathCase{"wmma", MatmulPath::Wmma, 5e-3}}) {
#else
	for (const PathCase &p : {PathCase{"scalar", MatmulPath::Scalar, 2e-3}, PathCase{"wmma", MatmulPath::Wmma, 5e-3},
				  PathCase{"mpp", MatmulPath::Mpp, 5e-3}}) {
#endif
		auto be = create_primary_gpu_backend();
		if (be && be->set_matmul_path(p.mp) == 0)
			v.push_back(p);
		else
			std::printf("  [SKIP] matmul path '%s' is unavailable on this device\n", p.name);
	}
	return v;
}

struct E2eVariant {
	const char *name;
	SynthCfg    cfg;
	QuantKind   qk;
	uint32_t    seed;
};

SynthCfg sparse_cfg(uint32_t kpool, uint32_t topk)
{
	SynthCfg c;
	c.kpool = kpool;
	c.topk = topk;
	return c;
}

std::vector<E2eVariant> e2e_variants()
{
	std::vector<E2eVariant> v;
	v.push_back({"original layout, F32: every key attended (topk 64), dense + MoE, KDA + DSA, mHC x4", SynthCfg{}, QuantKind::None, 5000u});
	v.push_back({"original layout, F32: sparse DSA (kpool 2, topk 8)", sparse_cfg(2u, 8u), QuantKind::None, 5001u});
	v.push_back({"original layout, MLX 4-bit: sparse DSA (kpool 4, topk 8)", sparse_cfg(4u, 8u), QuantKind::Mlx4, 5002u});
	{
		SynthCfg c = sparse_cfg(1u, 6u); /* an uncompressed indexer: one pooled entry per token */
		c.layout = Layout::MlxLm;
		c.tied = true;
		v.push_back({"mlx-lm layout, F32: kpool 1, tied head, fused conv, stacked experts", c, QuantKind::None, 5003u});
	}
	{
		SynthCfg c = sparse_cfg(2u, 8u);
		c.layout = Layout::MlxLm;
		c.presplit_kv_b = true;
		v.push_back({"mlx-lm layout, MLX 4-bit: pre-split kv_b, sparse DSA", c, QuantKind::Mlx4, 5008u});
	}
	{
		SynthCfg c = sparse_cfg(2u, 8u);
		c.rope = 8u;
		v.push_back({"original layout, F32: RoPE branch on the latent row and the indexer", c, QuantKind::None, 5005u});
	}
	{
		SynthCfg c = sparse_cfg(2u, 8u);
		c.hc = 2u;
		c.sinkhorn = 20u;
		c.n_shared = 2u;
		c.swiglu_limit = 0.0f;
		v.push_back({"original layout, F32: two mHC streams, unclamped SwiGLU, two shared experts", c, QuantKind::None, 5011u});
	}
	{
		SynthCfg c = sparse_cfg(1u, 6u); /* index_kpool 1, index_kpool_compress false: no key-pool tensors in the checkpoint */
		c.compress = false;
		v.push_back({"original layout, F32: uncompressed indexer (index_kpool 1), no key-pool tensors", c, QuantKind::None, 5021u});
	}
	return v;
}

void test_e2e_variants_match_cpu()
{
	TempDir td("e2e");
	const std::vector<PathCase> paths = metal_paths();
	const std::vector<E2eVariant> variants = e2e_variants();
	/*
	 * The matrix-core paths multiply FP16 operands: a MoE routing or DSA block-selection decision that sits within that
	 * rounding of a tie can flip against the FP32 reference and change the logits by O(1). These token streams keep every
	 * decision of every checkpoint clear of it on all three paths.
	 */
	constexpr uint32_t kTokenSeed = 901u;
	size_t ran = 0u;
	for (size_t vi = 0u; vi < variants.size(); vi++) {
		const E2eVariant &V = variants[vi];
		const std::string name = V.name;
		SynthCfg cfg = V.cfg;
		cfg.mtp = false;
		const SynthModel m = gen_model(cfg, V.seed, V.qk);
		std::string path;
		if (!materialize(m, V.qk, td, "v" + std::to_string(vi), path))
			return;
		constexpr uint32_t kPrefill = 14u, kDecode = 6u, kTotal = kPrefill + kDecode;
		const uint32_t Vn = cfg.vocab;
		const std::vector<int32_t> toks = rand_tokens(kTokenSeed + static_cast<uint32_t>(vi), kTotal, Vn);

		Rig cpu;
		const int orc = open_rig(path, Dev::Cpu, MatmulPath::Scalar, cpu);
		CHECK(orc == 0, "CpuRefBackend loads the variant");
		CHECK(cpu.be->alloc_state_slots(64u, 1u) == 0, "CPU state");
		std::vector<float> ref(static_cast<size_t>(kTotal) * Vn), lg;
		if (!forward(cpu, 0u, 0u, toks.data(), kPrefill, lg))
			return;
		std::copy(lg.begin(), lg.end(), ref.begin());
		for (uint32_t p = kPrefill; p < kTotal; p++) {
			if (!forward(cpu, 0u, p, &toks[p], 1u, lg))
				return;
			std::copy(lg.begin(), lg.end(), ref.begin() + static_cast<size_t>(p) * Vn);
		}
		{
			double lo = 1e9, hi = -1e9;
			for (uint32_t i = 0u; i < Vn; i++) {
				lo = std::min(lo, static_cast<double>(ref[static_cast<size_t>(kPrefill - 1u) * Vn + i]));
				hi = std::max(hi, static_cast<double>(ref[static_cast<size_t>(kPrefill - 1u) * Vn + i]));
			}
			CHECK(hi - lo > 0.5, "the reference logits carry signal (the comparison is not vacuous)");
		}

		for (const PathCase &pc : paths) {
			const std::string tag = name + " / " + pc.name;
			/* (a) one-shot prefill (chunked KDA, per-token sparse DSA), then single-token decode */
			{
				Rig r;
				if (!make_rig(path, Dev::Metal, pc.mp, r, 64u, 1u) || !forward(r, 0u, 0u, toks.data(), kPrefill, lg))
					return;
				if (!logits_match(lg.data(), ref.data(), static_cast<size_t>(kPrefill) * Vn, pc.tol, tag + " / prefill"))
					return;
				for (uint32_t p = kPrefill; p < kTotal; p++) {
					if (!forward(r, 0u, p, &toks[p], 1u, lg) ||
					    !logits_match(lg.data(), ref.data() + static_cast<size_t>(p) * Vn, Vn, pc.tol, tag + " / decode"))
						return;
				}
			}
			/* (b) chunked prefill 9 + 5: a chunked KDA call, then a step call over its state */
			{
				Rig r;
				if (!make_rig(path, Dev::Metal, pc.mp, r, 64u, 1u) || !forward(r, 0u, 0u, toks.data(), 9u, lg) ||
				    !logits_match(lg.data(), ref.data(), static_cast<size_t>(9u) * Vn, pc.tol, tag + " / chunk 1") ||
				    !forward(r, 0u, 9u, &toks[9], 5u, lg) ||
				    !logits_match(lg.data(), ref.data() + static_cast<size_t>(9u) * Vn, static_cast<size_t>(5u) * Vn, pc.tol, tag + " / chunk 2"))
					return;
			}
			/* (c) every token as its own step */
			{
				Rig r;
				if (!make_rig(path, Dev::Metal, pc.mp, r, 64u, 1u))
					return;
				for (uint32_t p = 0u; p < kTotal; p++) {
					if (!forward(r, 0u, p, &toks[p], 1u, lg) ||
					    !logits_match(lg.data(), ref.data() + static_cast<size_t>(p) * Vn, Vn, pc.tol, tag + " / single-token"))
						return;
				}
			}
		}
		ran++;
	}
	std::printf("  [PASS] %s GLM-5.3 == CpuRefBackend (%zu checkpoints x %zu matmul paths: prefill / chunked / decode, worst relative error %.2e)\n",
		    kPrimaryBackendName, ran, paths.size(), g_worst_rel);
}

void test_e2e_kda_prefill_across_chunk_boundary()
{
	TempDir td("kda_chunks");
	SynthCfg c;
	c.mtp = false;
	const SynthModel m = gen_model(c, 5100u, QuantKind::None);
	std::string path;
	if (!materialize(m, QuantKind::None, td, "m", path))
		return;
	constexpr uint32_t N = 40u; /* a full 32-token WY chunk and an 8-token one */
	const std::vector<int32_t> toks = rand_tokens(51u, N + 3u, c.vocab);
	Rig cpu;
	std::vector<float> ref(static_cast<size_t>(N + 3u) * c.vocab), lg;
	if (!make_rig(path, Dev::Cpu, MatmulPath::Scalar, cpu, 64u, 1u) || !forward(cpu, 0u, 0u, toks.data(), N, lg))
		return;
	std::copy(lg.begin(), lg.end(), ref.begin());
	for (uint32_t p = N; p < N + 3u; p++) {
		if (!forward(cpu, 0u, p, &toks[p], 1u, lg))
			return;
		std::copy(lg.begin(), lg.end(), ref.begin() + static_cast<size_t>(p) * c.vocab);
	}
	for (const PathCase &pc : metal_paths()) {
		Rig r;
		if (!make_rig(path, Dev::Metal, pc.mp, r, 64u, 1u) || !forward(r, 0u, 0u, toks.data(), N, lg) ||
		    !logits_match(lg.data(), ref.data(), static_cast<size_t>(N) * c.vocab, pc.tol, std::string("40-token prefill / ") + pc.name))
			return;
		for (uint32_t p = N; p < N + 3u; p++)
			if (!forward(r, 0u, p, &toks[p], 1u, lg) ||
			    !logits_match(lg.data(), ref.data() + static_cast<size_t>(p) * c.vocab, c.vocab, pc.tol,
					  std::string("decode after a chunked prefill / ") + pc.name))
				return;
	}
	std::printf("  [PASS] KDA prefill across the 32-token chunk boundary (40 + 3 tokens) == CpuRefBackend\n");
}

void test_e2e_chunked_prefill_equals_single_steps()
{
	TempDir td("chunk_vs_step");
	SynthCfg c = sparse_cfg(2u, 8u);
	c.mtp = false;
	const SynthModel m = gen_model(c, 5200u, QuantKind::None);
	std::string path;
	if (!materialize(m, QuantKind::None, td, "m", path))
		return;
	constexpr uint32_t n = 12u;
	const std::vector<int32_t> toks = rand_tokens(52u, n, c.vocab);
	for (const PathCase &pc : metal_paths()) {
		Rig a, b;
		std::vector<float> la, lb(static_cast<size_t>(n) * c.vocab), one;
		if (!make_rig(path, Dev::Metal, pc.mp, a, 64u, 1u) || !make_rig(path, Dev::Metal, pc.mp, b, 64u, 1u) ||
		    !forward(a, 0u, 0u, toks.data(), n, la))
			return;
		for (uint32_t p = 0u; p < n; p++) {
			if (!forward(b, 0u, p, &toks[p], 1u, one))
				return;
			std::memcpy(lb.data() + static_cast<size_t>(p) * c.vocab, one.data(), c.vocab * sizeof(float));
		}
		if (!logits_match(la.data(), lb.data(), la.size(), pc.tol, std::string("chunked prefill vs 12 single-token steps / ") + pc.name))
			return;
	}
	std::printf("  [PASS] chunked prefill == token-by-token steps on every matmul path\n");
}

void test_e2e_batched_slots_are_isolated()
{
	TempDir td("batch");
	SynthCfg c = sparse_cfg(2u, 8u);
	c.mtp = false;
	const SynthModel m = gen_model(c, 5300u, QuantKind::None);
	std::string path;
	if (!materialize(m, QuantKind::None, td, "m", path))
		return;
	const uint32_t lens[3] = {6u, 11u, 3u};
	std::vector<int32_t> seq[3];
	for (uint32_t s = 0u; s < 3u; s++)
		seq[s] = rand_tokens(300u + s, lens[s] + 4u, c.vocab);
	/* The same schedule on both backends: per-slot prefill, then batched decode steps over distinct positions. */
	auto run = [&](Dev dev, MatmulPath mp, std::vector<std::vector<float>> &steps) {
		Rig r;
		if (!make_rig(path, dev, mp, r, 64u, 3u))
			return false;
		std::vector<float> lg;
		for (uint32_t s = 0u; s < 3u; s++)
			if (!forward(r, s, 0u, seq[s].data(), lens[s], lg))
				return false;
		uint32_t done[3] = {0u, 0u, 0u};
		const std::vector<std::vector<uint32_t>> order = {{0u, 1u, 2u}, {2u, 0u}, {1u, 2u, 0u}, {1u}};
		for (const auto &ord : order) {
			std::vector<BatchItem> items;
			std::vector<int32_t> tk;
			for (uint32_t s : ord) {
				const uint32_t pos = lens[s] + done[s];
				items.push_back({s, pos});
				tk.push_back(seq[s][pos]);
				done[s]++;
			}
			const uint32_t n = static_cast<uint32_t>(items.size());
			std::vector<float> out(static_cast<size_t>(n) * c.vocab);
			if (r.be->embed_tokens(tk.data(), n) != 0 || r.be->run_layer_range_batched(0u, r.cfg.n_layers, items.data(), n) != 0 ||
			    r.be->final_norm_and_lm_head(n, false, out.data()) != 0) {
				std::fprintf(stderr, "[FAIL] batched decode step failed\n");
				g_fails++;
				return false;
			}
			steps.push_back(std::move(out));
		}
		return true;
	};
	std::vector<std::vector<float>> ref;
	if (!run(Dev::Cpu, MatmulPath::Scalar, ref))
		return;
	for (const PathCase &pc : metal_paths()) {
		std::vector<std::vector<float>> got;
		if (!run(Dev::Metal, pc.mp, got))
			return;
		for (size_t i = 0u; i < ref.size(); i++)
			if (!logits_match(got[i].data(), ref[i].data(), ref[i].size(), pc.tol, "batched decode step " + std::to_string(i) + " / " + pc.name))
				return;
	}
	std::printf("  [PASS] batched decode across slots (KDA states, DSA indexer caches) with distinct positions == CpuRefBackend\n");
}

/* Bytes one trunk layer adds to a snapshot of `n` tokens (F16 latent rows). */
size_t layer_payload_bytes(const SynthCfg &c, uint32_t l, uint32_t n)
{
	if (c.is_dsa(l))
		return static_cast<size_t>(n) * c.row() * 2u + static_cast<size_t>(n) * 2u * c.id * sizeof(float);
	return (static_cast<size_t>(3u) * c.kw() * (c.conv - 1u) + static_cast<size_t>(c.kh) * c.kd * c.kd) * sizeof(float);
}

void test_e2e_snapshot_restore()
{
	TempDir td("snap");
	SynthCfg c = sparse_cfg(2u, 8u);
	c.mtp = false;
	const SynthModel m = gen_model(c, 5400u, QuantKind::None);
	std::string path;
	if (!materialize(m, QuantKind::None, td, "m", path))
		return;
	constexpr uint32_t N = 14u;
	const std::vector<int32_t> toks = rand_tokens(54u, N + 4u, c.vocab);
	Rig cpu;
	std::vector<float> ref(static_cast<size_t>(N + 4u) * c.vocab), lg;
	if (!make_rig(path, Dev::Cpu, MatmulPath::Scalar, cpu, 64u, 1u) || !forward(cpu, 0u, 0u, toks.data(), N, lg))
		return;
	std::copy(lg.begin(), lg.end(), ref.begin());
	for (uint32_t p = N; p < N + 4u; p++) {
		if (!forward(cpu, 0u, p, &toks[p], 1u, lg))
			return;
		std::copy(lg.begin(), lg.end(), ref.begin() + static_cast<size_t>(p) * c.vocab);
	}
	for (const PathCase &pc : metal_paths()) {
		const std::string tag = std::string(" / ") + pc.name;
		Rig a;
		std::vector<float> lg0, lg1;
		if (!make_rig(path, Dev::Metal, pc.mp, a, 64u, 2u) || !forward(a, 0u, 0u, toks.data(), N, lg))
			return;
		StateSnapshot snap;
		CHECK(a.be->capture_state_snapshot_slot(0u, N, 0u, snap) == 0, "capture slot 0");
		size_t want = sizeof(StateSnapshotHeader);
		for (uint32_t l = 0u; l < c.layers; l++)
			want += layer_payload_bytes(c, l, N);
		CHECK(snap.payload.size() == want, "the snapshot carries latent rows + indexer rows (DSA) and conv + delta state (KDA)");

		/* Restore into another slot of the same backend: the indexer pool is re-derived from the restored rows. */
		CHECK(a.be->restore_state_snapshot_slot(1u, snap, 0u, 0u) == 0, "restore into slot 1");
		if (!forward(a, 1u, N, &toks[N], 1u, lg1) || !forward(a, 0u, N, &toks[N], 1u, lg0))
			return;
		CHECK(max_abs_diff(lg0.data(), lg1.data(), c.vocab) == 0.0f, "restored slot decodes bit-identically to the original");
		if (!logits_match(lg1.data(), ref.data() + static_cast<size_t>(N) * c.vocab, c.vocab, pc.tol, "restored slot decode" + tag))
			return;
		for (uint32_t p = N + 1u; p < N + 4u; p++)
			if (!forward(a, 1u, p, &toks[p], 1u, lg1) ||
			    !logits_match(lg1.data(), ref.data() + static_cast<size_t>(p) * c.vocab, c.vocab, pc.tol, "restored slot, later decode" + tag))
				return;

		Rig b;
		if (!make_rig(path, Dev::Metal, pc.mp, b, 64u, 1u))
			return;
		CHECK(b.be->restore_state_snapshot_slot(0u, snap, 0u, 0u) == 0, "restore into a fresh backend");
		if (!forward(b, 0u, N, &toks[N], 1u, lg) ||
		    !logits_match(lg.data(), ref.data() + static_cast<size_t>(N) * c.vocab, c.vocab, pc.tol, "fresh backend decode" + tag))
			return;

		Rig t;
		if (!make_rig(path, Dev::Metal, pc.mp, t, 64u, 1u))
			return;
		CHECK(t.be->restore_state_snapshot_slot(0u, snap, 8u, 0u) == -EINVAL, "truncated restore is refused: KDA state is not positional");
		StateSnapshot cut = snap;
		cut.payload.resize(cut.payload.size() - 4u);
		CHECK(t.be->restore_state_snapshot_slot(0u, cut, 0u, 0u) == -EINVAL, "short payload is refused");
	}
	std::printf("  [PASS] state snapshot: capture, cross-slot / fresh-backend restore, indexer pool rebuild, refusals\n");
}

void test_e2e_layer_state_transfer()
{
	TempDir td("xfer");
	SynthCfg c = sparse_cfg(2u, 8u);
	c.mtp = false;
	const SynthModel m = gen_model(c, 5600u, QuantKind::None);
	std::string path;
	if (!materialize(m, QuantKind::None, td, "m", path))
		return;
	constexpr uint32_t N = 12u;
	const std::vector<int32_t> toks = rand_tokens(56u, N + 2u, c.vocab);
	for (const PathCase &pc : metal_paths()) {
		/* Metal -> Metal and CpuRefBackend -> Metal: the layouts are shared, the indexer pool is rebuilt on import. */
		for (int from_cpu = 0; from_cpu < 2; from_cpu++) {
			Rig a, b;
			std::vector<float> lg, la, lb;
			if (!make_rig(path, from_cpu ? Dev::Cpu : Dev::Metal, pc.mp, a, 64u, 1u) ||
			    !make_rig(path, Dev::Metal, pc.mp, b, 64u, 1u) || !forward(a, 0u, 0u, toks.data(), N, lg))
				return;
			ScopedSharedBuf sh;
			CHECK(sh.init(1u << 17), "shared buffer");
			std::vector<size_t> offs;
			size_t off = 0u;
			for (uint32_t l = 0u; l < c.layers; l++) {
				const size_t need = a.be->layer_state_bytes(l, N);
				CHECK(need == layer_payload_bytes(c, l, N), "layer state is latent + indexer rows (DSA) or conv + delta state (KDA)");
				CHECK(b.be->layer_state_bytes(l, N) == need, "both backends agree on the layer state size");
				CHECK(a.be->export_layer_state(l, 0u, N, sh.buf(), off) == 0, "export layer state");
				offs.push_back(off);
				off += need;
			}
			for (uint32_t l = 0u; l < c.layers; l++)
				CHECK(b.be->import_layer_state(l, 0u, N, sh.buf(), offs[l]) == 0, "import layer state");
			if (!forward(a, 0u, N, &toks[N], 1u, la) || !forward(b, 0u, N, &toks[N], 1u, lb))
				return;
			const std::string tag = std::string(from_cpu ? "CPU -> Metal" : "Metal -> Metal") + " / " + pc.name;
			if (!from_cpu)
				CHECK(max_abs_diff(la.data(), lb.data(), c.vocab) == 0.0f, "decode over imported layer state is bit-identical");
			if (!logits_match(lb.data(), la.data(), c.vocab, pc.tol, "decode after layer-state import " + tag))
				return;
			if (!forward(a, 0u, N + 1u, &toks[N + 1u], 1u, la) || !forward(b, 0u, N + 1u, &toks[N + 1u], 1u, lb) ||
			    !logits_match(lb.data(), la.data(), c.vocab, pc.tol, "second decode after import " + tag))
				return;
		}
	}
	std::printf("  [PASS] prefill/decode layer-state export + import (KDA conv + delta state, DSA latent + indexer rows; %s and CPU sources)\n", kPrimaryName);
}

void test_e2e_recurrent_rollback_and_history()
{
	TempDir td("rollback");
	SynthCfg c = sparse_cfg(2u, 8u);
	c.mtp = false;
	const SynthModel m = gen_model(c, 5700u, QuantKind::None);
	std::string path;
	if (!materialize(m, QuantKind::None, td, "m", path))
		return;
	constexpr uint32_t N = 11u;
	const std::vector<int32_t> toks = rand_tokens(58u, N + 6u, c.vocab);
	std::vector<int32_t> alt = toks;
	for (uint32_t i = N; i < N + 6u; i++)
		alt[i] = (toks[i] + 7) % static_cast<int32_t>(c.vocab);
	/* One scenario, run on any backend: collects the logits of every step. */
	auto scenario = [&](Dev dev, MatmulPath mp, std::vector<float> &out) {
		out.clear();
		std::vector<float> lg;
		auto push = [&] { out.insert(out.end(), lg.begin(), lg.end()); };
		{
			Rig r;
			if (!make_rig(path, dev, mp, r, 64u, 1u) || !forward(r, 0u, 0u, toks.data(), N, lg))
				return false;
			if (r.be->snapshot_recurrent_state() != 0)
				return false;
			for (uint32_t p = N; p < N + 3u; p++) {
				if (!forward(r, 0u, p, &toks[p], 1u, lg))
					return false;
				push();
			}
			if (r.be->rollback_recurrent_state() != 0)
				return false;
			for (uint32_t p = N; p < N + 5u; p++) {
				if (!forward(r, 0u, p, &alt[p], 1u, lg))
					return false;
				push();
			}
		}
		{
			Rig r;
			if (!make_rig(path, dev, mp, r, 64u, 1u) || !forward(r, 0u, 0u, toks.data(), N, lg))
				return false;
			if (r.be->set_recurrent_history_mode(true, 4u) != 0 || !forward(r, 0u, N, &toks[N], 4u, lg))
				return false;
			push();
			if (r.be->commit_recurrent_slot(1u) != 0)
				return false;
			for (uint32_t p = N + 2u; p < N + 5u; p++) {
				if (!forward(r, 0u, p, &toks[p], 1u, lg))
					return false;
				push();
			}
		}
		return true;
	};
	std::vector<float> ref;
	if (!scenario(Dev::Cpu, MatmulPath::Scalar, ref))
		return;
	for (const PathCase &pc : metal_paths()) {
		std::vector<float> got;
		if (!scenario(Dev::Metal, pc.mp, got)) {
			std::fprintf(stderr, "[FAIL] rollback / history scenario failed on the Metal %s path\n", pc.name);
			g_fails++;
			return;
		}
		CHECK(got.size() == ref.size(), "same number of logits");
		const size_t per = c.vocab;
		for (size_t i = 0u; i * per < ref.size(); i++) {
			if (!logits_match(got.data() + i * per, ref.data() + i * per, per, pc.tol,
					  "rollback / history scenario row " + std::to_string(i) + " / " + pc.name))
				return;
		}
	}
	std::printf("  [PASS] recurrent snapshot / rollback and zero-replay history commit (KDA state, DSA pools after rewrites) == CpuRefBackend\n");
}

void test_e2e_expert_split_matches_monolithic()
{
	TempDir td("split");
	SynthCfg c = sparse_cfg(2u, 8u);
	c.mtp = false;
	const SynthModel m = gen_model(c, 5805u, QuantKind::None);
	std::string path;
	if (!materialize(m, QuantKind::None, td, "m", path))
		return;
	const uint32_t half = c.n_exp / 2u;
	for (const PathCase &pc : metal_paths()) {
		ExpertSlice pri_sl, sec_sl;
		pri_sl.exp_start = 0u;
		pri_sl.exp_end = half;
		sec_sl.exp_start = half;
		sec_sl.exp_end = c.n_exp;
		sec_sl.experts_only = true;
		Rig mono, pri, sec;
		if (open_rig(path, Dev::Metal, pc.mp, mono) != 0 || open_rig(path, Dev::Metal, pc.mp, pri, pri_sl) != 0 ||
		    open_rig(path, Dev::Metal, pc.mp, sec, sec_sl, false, false) != 0) {
			std::fprintf(stderr, "[FAIL] expert-split rigs failed to load (%s)\n", pc.name);
			g_fails++;
			return;
		}
		CHECK(mono.be->alloc_state_slots(64u, 1u) == 0 && pri.be->alloc_state_slots(64u, 1u) == 0 && sec.be->alloc_state(64u) == 0,
		      "allocate state");
		ScopedSharedBuf sh;
		CHECK(sh.init(1u << 16), "shared buffer");
		const size_t in_off = 0u, route_off = 16384u, out_off = 32768u;
		const std::vector<int32_t> toks = rand_tokens(58u, 12u, c.vocab);
		uint32_t remote_hits = 0u;
		auto split_forward = [&](uint32_t pos, uint32_t n, std::vector<float> &out) {
			out.assign(static_cast<size_t>(n) * c.vocab, 0.0f);
			if (pri.be->embed_tokens(&toks[pos], n) != 0)
				return false;
			for (uint32_t l = 0u; l < pri.cfg.n_layers; l++) {
				uint32_t rem = 0u;
				if (pri.be->run_layer_split_moe_begin_slot(l, 0u, pos, n, sec_sl.exp_start, sec_sl.exp_end, sh.buf(), in_off, route_off,
									   true, &rem) != 0)
					return false;
				if (rem > 0u) {
					remote_hits += rem;
					if (sec.be->run_moe_experts_from_shared(l, n, sh.buf(), in_off, route_off, out_off, true) != 0)
						return false;
				}
				if (pri.be->run_layer_split_moe_local(l, n) != 0 ||
				    pri.be->run_layer_split_moe_finish(l, n, sh.buf(), out_off, rem > 0u, true) != 0)
					return false;
			}
			return pri.be->final_norm_and_lm_head(n, false, out.data()) == 0;
		};
		std::vector<float> lm, ls;
		if (!forward(mono, 0u, 0u, toks.data(), 9u, lm))
			return;
		CHECK(split_forward(0u, 9u, ls), "split prefill");
		if (!logits_match(ls.data(), lm.data(), lm.size(), 1e-4, std::string("expert-split prefill == monolithic / ") + pc.name))
			return;
		for (uint32_t p = 9u; p < 12u; p++) {
			if (!forward(mono, 0u, p, &toks[p], 1u, lm))
				return;
			CHECK(split_forward(p, 1u, ls), "split decode");
			if (!logits_match(ls.data(), lm.data(), lm.size(), 1e-4, std::string("expert-split decode == monolithic / ") + pc.name))
				return;
		}
		CHECK(remote_hits >= 8u, "the worker served a substantial share of the routed experts");
	}
	std::printf("  [PASS] expert-split MoE with mHC streams and mixed KDA / DSA layers == monolithic\n");
}

void test_e2e_embedded_and_standalone_mtp()
{
	TempDir td("mtp");
	for (int layout = 0; layout < 2; layout++) {
		SynthCfg c = sparse_cfg(2u, 8u); /* mtp = true */
		c.layout = layout ? Layout::MlxLm : Layout::Original;
		const SynthModel m = gen_model(c, 5500u + static_cast<uint32_t>(layout), QuantKind::None);
		std::string path;
		if (!materialize(m, QuantKind::None, td, "m" + std::to_string(layout), path))
			return;
		const std::string what = layout ? "mlx-lm MTP" : "original MTP";
		constexpr uint32_t N = 10u;
		const uint32_t V = c.vocab;
		const std::vector<int32_t> toks = rand_tokens(55u + static_cast<uint32_t>(layout), N + 2u, V);

		/* CpuRefBackend: trunk, exported hidden, one MTP position per trunk position, then a chained draft. */
		Rig cpu;
		std::vector<float> lg, ref_h(static_cast<size_t>(N) * c.D), ref_mtp(static_cast<size_t>(N) * V), ref_chain(V);
		if (!make_rig(path, Dev::Cpu, MatmulPath::Scalar, cpu, 64u, 1u, true) || !forward(cpu, 0u, 0u, toks.data(), N, lg))
			return;
		{
			ScopedSharedBuf sh;
			CHECK(sh.init(1u << 16), "shared buffer");
			CHECK(cpu.be->export_mtp_hidden(sh.buf(), 0u, N, true) == 0, "CPU exports the MTP hidden");
			std::memcpy(ref_h.data(), sh.host(), ref_h.size() * sizeof(float));
			CHECK(cpu.be->run_mtp_step(&toks[1], 0u, N, sh.buf(), 0u, true, ref_mtp.data()) == 0, "CPU MTP over the prefix");
			const int32_t draft = toks[N + 1u];
			CHECK(cpu.be->run_mtp_step(&draft, N, 1u, nullptr, 0u, true, ref_chain.data()) == 0, "CPU chained MTP draft");
		}
		for (const PathCase &pc : metal_paths()) {
			const std::string tag = what + " / " + pc.name;
			Rig r;
			if (!make_rig(path, Dev::Metal, pc.mp, r, 64u, 1u, true) || !forward(r, 0u, 0u, toks.data(), N, lg))
				return;
			ScopedSharedBuf sh;
			CHECK(sh.init(1u << 16), "shared buffer");
			CHECK(r.be->export_mtp_hidden(sh.buf(), 0u, N, true) == 0, "export the trunk hidden for the MTP block");
			/* The exported rows are the final-normed trunk hidden states (d_model wide, not the mHC streams). */
			if (!logits_match(reinterpret_cast<const float *>(sh.host()), ref_h.data(), ref_h.size(), pc.tol, "exported MTP hidden / " + tag))
				return;
			std::vector<float> mlg(static_cast<size_t>(N) * V), clg(V);
			CHECK(r.be->run_mtp_step(&toks[1], 0u, N, sh.buf(), 0u, true, mlg.data()) == 0, "MTP over the prefix");
			if (!logits_match(mlg.data(), ref_mtp.data(), mlg.size(), pc.tol, "MTP positions / " + tag))
				return;
			const int32_t draft = toks[N + 1u];
			CHECK(r.be->run_mtp_step(&draft, N, 1u, nullptr, 0u, true, clg.data()) == 0, "chained MTP draft step");
			if (!logits_match(clg.data(), ref_chain.data(), V, pc.tol, "chained MTP draft / " + tag))
				return;

			/* Snapshot: the MTP cache travels as latent rows plus its own indexer rows. */
			StateSnapshot snap;
			CHECK(r.be->capture_state_snapshot_slot(0u, N, N - 1u, snap) == 0, "capture with MTP rows");
			size_t want = sizeof(StateSnapshotHeader);
			for (uint32_t l = 0u; l < c.layers; l++)
				want += layer_payload_bytes(c, l, N);
			want += static_cast<size_t>(N - 1u) * c.row() * 2u + static_cast<size_t>(N - 1u) * 2u * c.id * sizeof(float);
			CHECK(snap.payload.size() == want, "MTP snapshot payload: K rows + indexer rows, no V plane");
			Rig r2;
			if (!make_rig(path, Dev::Metal, pc.mp, r2, 64u, 1u, true))
				return;
			CHECK(r2.be->restore_state_snapshot_slot(0u, snap, 0u, 0u) == 0, "restore MTP snapshot");
			std::memcpy(sh.host(), ref_h.data() + static_cast<size_t>(N - 1u) * c.D, c.D * sizeof(float));
			std::vector<float> one(V);
			CHECK(r2.be->run_mtp_step(&toks[N], N - 1u, 1u, sh.buf(), 0u, true, one.data()) == 0, "MTP step after restore");
			if (!logits_match(one.data(), ref_mtp.data() + static_cast<size_t>(N - 1u) * V, V, pc.tol, "MTP after restore / " + tag))
				return;

			/* A standalone MTP-only slice ([0, 0) with the MTP block): same hidden in, same logits out, with its own scratch. */
			Rig solo;
			ExpertSlice slice;
			slice.load_mtp = true;
			if (open_rig_range(path, Dev::Metal, pc.mp, solo, 0u, 0u, slice, true, true) != 0 || solo.be->alloc_state_slots(64u, 1u) != 0) {
				std::fprintf(stderr, "[FAIL] standalone MTP slice failed to load / %s\n", tag.c_str());
				g_fails++;
				return;
			}
			ScopedSharedBuf sh2;
			CHECK(sh2.init(1u << 16), "shared buffer");
			std::memcpy(sh2.host(), ref_h.data(), ref_h.size() * sizeof(float));
			std::vector<float> slg(static_cast<size_t>(N) * V);
			CHECK(solo.be->run_mtp_step(&toks[1], 0u, N, sh2.buf(), 0u, true, slg.data()) == 0, "standalone MTP over the prefix");
			if (!logits_match(slg.data(), ref_mtp.data(), slg.size(), pc.tol, "standalone MTP slice / " + tag))
				return;
		}
	}
	std::printf("  [PASS] embedded MTP block (prefix, chained draft, snapshot over the latent + indexer caches) and the standalone [0, 0) slice\n");
}

/*
 * export_mtp_hidden hands the MTP block the trailing n rows of the last trunk pass, head-normed. MetalBackend keeps the rows the head
 * pass produced as a staging window and recomputes them over the same buffer when an export is wider than that window. Whatever the
 * order of head passes and export widths, every export must still be the trailing n rows, as CpuRefBackend returns them.
 */
void test_e2e_mtp_hidden_export_windows()
{
	TempDir td("mtpwin");
	SynthCfg c = sparse_cfg(2u, 8u);
	c.mtp = false; /* exporting the trunk hidden needs no MTP block */
	const SynthModel m = gen_model(c, 5700u, QuantKind::None);
	std::string path;
	if (!materialize(m, QuantKind::None, td, "win", path))
		return;
	constexpr uint32_t N = 7u;
	const size_t D = c.D;
	const std::vector<int32_t> toks = rand_tokens(61u, N, c.vocab);

	struct Sequence {
		const char           *name;
		bool                  last_token_only; /* the head pass covers the last row only, or every row */
		std::vector<uint32_t> widths;          /* export widths in call order */
	};
	const std::vector<Sequence> sequences = {
		{"last-token head, every row, then one row", true, {N, 1u}},
		{"last-token head, one row, every row, then one row again", true, {1u, N, 1u}},
		{"last-token head, every row, narrower windows, every row again", true, {N, 3u, 1u, N}},
		{"all-rows head, mixed widths", false, {1u, 3u, N, 2u}},
	};

	/* One trunk pass over the prompt, the head pass, then each export in order; rows[i] holds export i. */
	auto run = [&](Rig &r, const Sequence &s, std::vector<std::vector<float>> &rows) {
		std::vector<float> logits(static_cast<size_t>(s.last_token_only ? 1u : N) * c.vocab);
		if (r.be->embed_tokens(toks.data(), N) != 0 || r.be->run_layer_range_slot(0u, r.cfg.n_layers, 0u, 0u, N) != 0 ||
		    r.be->final_norm_and_lm_head(N, s.last_token_only, logits.data()) != 0)
			return false;
		ScopedSharedBuf sh;
		if (!sh.init(1u << 16))
			return false;
		rows.clear();
		for (const uint32_t w : s.widths) {
			if (r.be->export_mtp_hidden(sh.buf(), 0u, w, true) != 0)
				return false;
			const float *p = reinterpret_cast<const float *>(sh.host());
			rows.emplace_back(p, p + static_cast<size_t>(w) * D);
		}
		return true;
	};

	for (const Sequence &s : sequences) {
		Rig cpu;
		std::vector<std::vector<float>> ref;
		if (!make_rig(path, Dev::Cpu, MatmulPath::Scalar, cpu, 64u, 1u))
			return;
		CHECK(run(cpu, s, ref), "CpuRefBackend runs the head pass and the exports");
		if (&s == &sequences.front())
			CHECK(max_abs_diff(ref[0].data(), ref[0].data() + (N - 1u) * D, D) > 0.1f,
			      "the first and last exported rows differ, so a window that serves the wrong row is visible");

		for (const PathCase &pc : metal_paths()) {
			Rig r;
			std::vector<std::vector<float>> got;
			if (!make_rig(path, Dev::Metal, pc.mp, r, 64u, 1u))
				return;
			CHECK(run(r, s, got), "MetalBackend runs the head pass and the exports");
			const std::string tag = std::string(s.name) + " / " + pc.name;
			for (size_t i = 0u; i < s.widths.size(); i++) {
				const std::string what = "export " + std::to_string(i) + " (" + std::to_string(s.widths[i]) + " rows): " + tag;
				if (!logits_match(got[i].data(), ref[i].data(), ref[i].size(), pc.tol, what))
					return;
			}
			/* Exports of one trunk pass agree on every shared trailing row, whatever window served them. */
			for (size_t i = 0u; i < s.widths.size(); i++) {
				for (size_t j = 0u; j < s.widths.size(); j++) {
					if (s.widths[j] < s.widths[i])
						continue;
					const float *tail = got[j].data() + static_cast<size_t>(s.widths[j] - s.widths[i]) * D;
					const std::string what = "export " + std::to_string(i) + " is the tail of export " + std::to_string(j) + ": " + tag;
					if (!logits_match(got[i].data(), tail, got[i].size(), 1e-5, what))
						return;
				}
			}
		}
	}
	std::printf("  [PASS] MTP hidden export windows: any export width after any head pass == CpuRefBackend (4 sequences x 3 matmul paths)\n");
}

void test_e2e_kv_cache_types()
{
	TempDir td("kvtypes");
	SynthCfg nope = sparse_cfg(2u, 8u); /* NoPE: 32-element latent rows, a multiple of the Q8_0 block size */
	nope.mtp = false;
	const SynthModel mn = gen_model(nope, 5900u, QuantKind::None);
	std::string pn;
	if (!materialize(mn, QuantKind::None, td, "nope", pn))
		return;
	KvPoolConfig q8{};
	q8.max_seq_len = 64u;
	q8.max_slots = 1u;
	q8.kv_type_k = KvCacheType::Q8_0;
	q8.kv_type_v = KvCacheType::Q4_0; /* no V cache: any valid type is accepted and unused */
	const std::vector<int32_t> toks = rand_tokens(59u, 14u, nope.vocab);
	std::vector<float> cq, lq, lf;
	{
		Rig r;
		if (open_rig(pn, Dev::Cpu, MatmulPath::Scalar, r) != 0 || r.be->alloc_state_paged(q8) != 0 || !forward(r, 0u, 0u, toks.data(), 12u, cq))
			return;
	}
	for (const PathCase &pc : metal_paths()) {
		Rig rq, rf;
		if (open_rig(pn, Dev::Metal, pc.mp, rq) != 0 || open_rig(pn, Dev::Metal, pc.mp, rf) != 0)
			return;
		CHECK(rq.be->alloc_state_paged(q8) == 0, "Q8_0 latent cache over a 32-element row");
		CHECK(rf.be->alloc_state(64u) == 0, "F16 latent cache");
		if (!forward(rq, 0u, 0u, toks.data(), 12u, lq) || !forward(rf, 0u, 0u, toks.data(), 12u, lf))
			return;
		const float d = max_abs_diff(lq.data(), lf.data(), lq.size());
		CHECK(d > 1e-6f, "quantizing the cache changes the result");
		CHECK(d < 0.3f, "a Q8_0 latent cache stays close to the F16 cache");
		if (!logits_match(lq.data(), cq.data(), lq.size(), pc.tol, std::string("Q8_0 latent cache == CpuRefBackend Q8_0 / ") + pc.name))
			return;
	}
	/* A 40-element row (kv_lora 32 + rope 8) cannot use Q8_0 blocks. */
	SynthCfg roped = sparse_cfg(2u, 8u);
	roped.rope = 8u;
	roped.mtp = false;
	const SynthModel mr = gen_model(roped, 5901u, QuantKind::None);
	std::string pr;
	if (!materialize(mr, QuantKind::None, td, "roped", pr))
		return;
	Rig rr;
	if (open_rig(pr, Dev::Metal, MatmulPath::Scalar, rr) != 0)
		return;
	CHECK(rr.be->alloc_state_paged(q8) == -EINVAL, "Q8_0 over a 40-element row is rejected");
	std::printf("  [PASS] latent KV cache types (F16, Q8_0) under the DSA path and row-width validation\n");
}

#ifndef CINDER_LIVE_HIP_TEST
void test_e2e_extended_kv_and_bf16_kda()
{
	TempDir td("ext_kv_kda");
	SynthCfg cfg = sparse_cfg(2u, 8u);
	cfg.rope = 32u; /* kvl 32 + rope 32 = 64 (% 32 == 0) */
	cfg.mtp  = false;
	const SynthModel m = gen_model(cfg, 5910u, QuantKind::None);
	std::string path;
	if (!materialize(m, QuantKind::None, td, "glm5_ext", path))
		return;
	const std::vector<int32_t> toks = rand_tokens(5911u, 40u, cfg.vocab);

	/* 1. DSA across BF16 / F8_E4M3 / TQ4 / TQ3 + live BF16 KDA state (chunked prefill + decode). */
	struct Combo {
		const char          *name;
		KvCacheType          kv;
		RecurrentStateFormat live_s;
		RecurrentStateFormat cached_s;
		double               tol_scalar;
		double               tol_auto;
	};
	const Combo combos[] = {
		{"bf16 + fp32",           KvCacheType::BF16,    RecurrentStateFormat::Fp32, RecurrentStateFormat::Fp32, 3e-3, 8e-3},
		{"f8_e4m3 + bf16",        KvCacheType::F8_E4M3, RecurrentStateFormat::Bf16, RecurrentStateFormat::Bf16, 1e-2, 2e-2},
		{"tq4 + bf16/q8_0",       KvCacheType::TQ4,     RecurrentStateFormat::Bf16, RecurrentStateFormat::Q8_0, 2e-2, 3e-2},
		{"tq3 + bf16/q8_0",       KvCacheType::TQ3,     RecurrentStateFormat::Bf16, RecurrentStateFormat::Q8_0, 3e-2, 5e-2},
	};
	for (const Combo &c : combos) {
		KvPoolConfig kv{};
		kv.max_seq_len         = 96u;
		kv.max_slots           = 2u;
		kv.kv_type_k           = c.kv;
		kv.kv_type_v           = c.kv;
		kv.live_state_format   = c.live_s;
		kv.cached_state_format = c.cached_s;

		std::vector<float> cpu_prefill, cpu_dec;
		{
			Rig rc;
			if (open_rig(path, Dev::Cpu, MatmulPath::Scalar, rc) != 0)
				return;
			CHECK(rc.be->alloc_state_paged(kv) == 0, "CPU alloc extended KV+KDA state");
			if (!forward(rc, 0u, 0u, toks.data(), 36u, cpu_prefill) ||
			    !forward(rc, 0u, 36u, toks.data() + 36u, 4u, cpu_dec))
				return;
		}
		for (const PathCase &pc : metal_paths()) {
			Rig rm;
			if (open_rig(path, Dev::Metal, pc.mp, rm) != 0)
				return;
			CHECK(rm.be->alloc_state_paged(kv) == 0, "Metal alloc extended KV+KDA state");
			std::vector<float> mp_pre, mp_dec;
			if (!forward(rm, 0u, 0u, toks.data(), 36u, mp_pre) ||
			    !forward(rm, 0u, 36u, toks.data() + 36u, 4u, mp_dec))
				return;
			const double tol = (pc.mp == MatmulPath::Scalar) ? c.tol_scalar : c.tol_auto;
			if (!logits_match(mp_pre.data() + static_cast<size_t>(35u) * cfg.vocab,
					  cpu_prefill.data() + static_cast<size_t>(35u) * cfg.vocab,
					  cfg.vocab, tol, std::string(c.name) + " prefill / " + pc.name) ||
			    !logits_match(mp_dec.data() + static_cast<size_t>(3u) * cfg.vocab,
					  cpu_dec.data() + static_cast<size_t>(3u) * cfg.vocab,
					  cfg.vocab, tol, std::string(c.name) + " decode / " + pc.name))
				return;
		}
	}

	/* 2. KDA live=bf16 speculative history ring + v3 Q8_0 snapshot restore on Metal. */
	KvPoolConfig kv_rec{};
	kv_rec.max_seq_len         = 96u;
	kv_rec.max_slots           = 2u;
	kv_rec.kv_type_k           = KvCacheType::TQ4;
	kv_rec.kv_type_v           = KvCacheType::TQ4;
	kv_rec.live_state_format   = RecurrentStateFormat::Bf16;
	kv_rec.cached_state_format = RecurrentStateFormat::Q8_0;
	Rig r;
	if (open_rig(path, Dev::Metal, MatmulPath::Scalar, r) != 0)
		return;
	CHECK(r.be->alloc_state_paged(kv_rec) == 0, "Metal alloc live=bf16 cached=q8_0");
	std::vector<float> lg;
	CHECK(forward(r, 0u, 0u, toks.data(), 10u, lg), "prefill 10");
	CHECK(r.be->snapshot_recurrent_state() == 0, "snapshot_recurrent_state");
	CHECK(r.be->set_recurrent_history_mode(true, 6u) == 0, "set_recurrent_history_mode");
	std::vector<float> draft_lg;
	CHECK(forward(r, 0u, 10u, toks.data() + 10u, 3u, draft_lg), "draft 3");
	CHECK(r.be->commit_recurrent_slot(1u) == 0, "commit_recurrent_slot(1)");
	CHECK(r.be->set_recurrent_history_mode(false, 0u) == 0, "disable history");
	std::vector<float> cont_hist;
	CHECK(forward(r, 0u, 12u, &toks[12], 1u, cont_hist), "continue after commit(1)");

	CHECK(r.be->rollback_recurrent_state() == 0, "rollback_recurrent_state");
	std::vector<float> cont_rep;
	CHECK(forward(r, 0u, 10u, &toks[10], 1u, lg), "replay tok 10");
	CHECK(forward(r, 0u, 11u, &toks[11], 1u, lg), "replay tok 11");
	CHECK(forward(r, 0u, 12u, &toks[12], 1u, cont_rep), "replay tok 12");
	CHECK(max_abs_diff(cont_hist.data(), cont_rep.data(), cfg.vocab) < 1e-4f,
	      "KDA live=bf16 multi-step history commit(1) == rollback + 1-by-1 replay");

	StateSnapshot snap;
	CHECK(r.be->capture_state_snapshot_slot(0u, 13u, 0u, snap) == 0, "capture v3 Q8_0 KDA snapshot");
	StateSnapshotHeader hdr{};
	std::memcpy(&hdr, snap.payload.data(), sizeof(hdr));
	CHECK(hdr.version == 3u && hdr.magic == kSnapMagicMetal, "v3 Metal snapshot header");
	CHECK(r.be->restore_state_snapshot_slot(1u, snap, 13u, 0u) == 0, "restore v3 Q8_0 snapshot to slot 1");
	std::vector<float> s0_lg, s1_lg;
	CHECK(forward(r, 0u, 13u, &toks[13], 1u, s0_lg) &&
	      forward(r, 1u, 13u, &toks[13], 1u, s1_lg), "decode slot 0 and restored slot 1");
	const float q8_diff = max_abs_diff(s0_lg.data(), s1_lg.data(), cfg.vocab);
	std::printf("  GLM-5 live=bf16 cached=q8_0 KDA+TQ4 snapshot restore diff=%.5f\n", q8_diff);
	CHECK(logits_match(s1_lg.data(), s0_lg.data(), cfg.vocab, 3e-2, "restored v3 Q8_0 KDA+TQ4 slot stays close to live slot"),
	      "restored v3 Q8_0 KDA+TQ4 slot stays close to live slot");
	std::printf("  [PASS] Metal GLM-5 extended KV (BF16/F8_E4M3/TQ4/TQ3) + live BF16 / cached Q8_0 KDA parity\n");
}
#endif

/* ------------------------------------------------------------------------- */
/* DualGpuEngine Metal+CPU integration: topologies, batching, cache, embeds  */
/* ------------------------------------------------------------------------- */

const char *device_name(GpuChoice g)
{
	return g == GpuChoice::Metal ? "Metal" : g == GpuChoice::Hip ? "HIP" : "CPU";
}

EngineOptions engine_opts(const std::string &path, ExecMode mode, GpuChoice a = GpuChoice::Cpu, GpuChoice b = GpuChoice::Cpu)
{
	EngineOptions o;
	o.model_path    = path;
	o.mode          = mode;
	o.first_gpu     = a;
	o.second_gpu    = b;
	o.target_gpu    = a;
	o.draft_gpu     = b;
	o.prefill_gpu   = a;
	o.decode_gpu    = b;
	o.context_len   = 96u;
	o.prefill_chunk = 64u;
	o.max_tokens    = 8u;
	o.draft_tokens  = 3u;
	o.temperature   = 0.0f;
	o.wire_f32      = true;
	o.dump_logits   = true;
#ifdef CINDER_LIVE_HIP_TEST
	o.hip_lib_path  = test_env_or("CINDER_HIP_LIB", "");
	o.hsaco_path    = test_env_or("CINDER_HSACO", "");
#endif
	return o;
}

bool engine_run(const EngineOptions &o, const std::vector<int32_t> &prompt, RunStats &st, const std::string &what)
{
	DualGpuEngine eng;
	std::string err;
	int rc = eng.init(o, &err);
	if (rc != 0) {
		std::fprintf(stderr, "[FAIL] %s: init returned %d (%s)\n", what.c_str(), rc, err.c_str());
		g_fails++;
		return false;
	}
	rc = eng.generate(prompt, o.max_tokens, st, nullptr, &err);
	if (rc != 0) {
		std::fprintf(stderr, "[FAIL] %s: generate returned %d (%s)\n", what.c_str(), rc, err.c_str());
		g_fails++;
		return false;
	}
	return true;
}

int run_batched(const EngineOptions &o, const std::vector<std::vector<int32_t>> &prompts, uint32_t max_tokens,
		std::vector<RunStats> &out, std::string *err)
{
	DualGpuEngine eng;
	int rc = eng.init(o, err);
	if (rc != 0)
		return rc;
	const size_t N = prompts.size();
	out.assign(N, RunStats{});
	std::vector<int> rcs(N, -1);
	std::vector<bool> done(N, false);
	std::string done_err;
	for (size_t i = 0u; i < N; i++) {
		BatchSubmitItem item;
		item.req.prompt_ids = prompts[i];
		item.req.max_tokens = max_tokens;
		item.on_done = [&, i](int r, const RunStats &s, const std::string &e) {
			rcs[i] = r;
			out[i] = s;
			if (r != 0 && done_err.empty())
				done_err = e;
			done[i] = true;
		};
		rc = eng.submit_batch_request(std::move(item));
		if (rc != 0)
			return rc;
	}
	std::string step_err;
	while (eng.step_batch(&step_err, false)) {
	}
	for (size_t i = 0u; i < N; i++) {
		if (!done[i] || rcs[i] != 0) {
			if (err)
				*err = !done_err.empty() ? done_err : step_err;
			return rcs[i] != 0 ? rcs[i] : -EIO;
		}
	}
	return 0;
}

bool same_generation(const RunStats &got, const RunStats &ref, double tol, const std::string &what)
{
	if (got.generated_ids != ref.generated_ids) {
		std::fprintf(stderr, "[FAIL] %s: greedy tokens differ from the reference\n", what.c_str());
		g_fails++;
		return false;
	}
	if (ref.last_logits.empty() || got.last_logits.size() != ref.last_logits.size()) {
		std::fprintf(stderr, "[FAIL] %s: last logits missing (%zu vs %zu values)\n", what.c_str(), got.last_logits.size(),
			     ref.last_logits.size());
		g_fails++;
		return false;
	}
	double scale = 1.0, worst = 0.0;
	for (size_t i = 0u; i < ref.last_logits.size(); i++) {
		scale = std::max(scale, static_cast<double>(std::fabs(ref.last_logits[i])));
		worst = std::max(worst, static_cast<double>(std::fabs(got.last_logits[i] - ref.last_logits[i])));
	}
	if (!(worst <= tol * scale)) {
		std::fprintf(stderr, "[FAIL] %s: last logits differ by %.3e (limit %.3e)\n", what.c_str(), worst, tol * scale);
		g_fails++;
		return false;
	}
	return true;
}

/* Verifies the reference greedy chain has a clear margin above FP16/Metal rounding at every generated step. */
bool greedy_is_decisive(const std::string &path, const std::vector<int32_t> &prompt, const RunStats &ref, double min_margin,
			const std::string &what)
{
	std::vector<int32_t> seq = prompt;
	seq.insert(seq.end(), ref.generated_ids.begin(), ref.generated_ids.end() - 1);
	Rig cpu;
	std::vector<float> lg;
	if (!make_rig(path, Dev::Cpu, MatmulPath::Scalar, cpu, 96u, 1u) ||
	    !forward(cpu, 0u, 0u, seq.data(), static_cast<uint32_t>(seq.size()), lg))
		return false;
	const uint32_t vocab = cpu.cfg.vocab_size;
	double worst = 1e300;
	for (size_t k = 0u; k < ref.generated_ids.size(); k++) {
		const float *row = lg.data() + (prompt.size() - 1u + k) * vocab;
		size_t best = 0u;
		double scale = 1.0, second = -1e300;
		for (size_t i = 0u; i < vocab; i++) {
			scale = std::max(scale, static_cast<double>(std::fabs(row[i])));
			if (row[i] > row[best])
				best = i;
		}
		for (size_t i = 0u; i < vocab; i++)
			if (i != best)
				second = std::max(second, static_cast<double>(row[i]));
		if (static_cast<int32_t>(best) != ref.generated_ids[k]) {
			std::fprintf(stderr, "[FAIL] %s: generated token %zu is %d, CpuRefBackend greedy is %zu\n", what.c_str(), k,
				     ref.generated_ids[k], best);
			g_fails++;
			return false;
		}
		worst = std::min(worst, (static_cast<double>(row[best]) - second) / scale);
	}
	if (!(worst > min_margin)) {
		std::fprintf(stderr, "[FAIL] %s: greedy margin %.2e is too thin for cross-device parity (reseed)\n", what.c_str(), worst);
		g_fails++;
		return false;
	}
	return true;
}

struct EngineModel {
	SynthModel  m;
	std::string path;
	std::string mtp_path;
};

bool make_engine_model(const SynthCfg &c, uint32_t seed, QuantKind qk, TempDir &td, const std::string &tag, EngineModel &em)
{
	em.m = gen_model(c, seed, qk);
	if (!materialize(em.m, qk, td, tag, em.path))
		return false;
	return !c.mtp || materialize(em.m, qk, td, tag + "_mtp", em.mtp_path, /*mtp_only=*/true);
}

size_t expected_pd_transfer_bytes(const SynthCfg &c, uint32_t prompt_len, KvCacheType kv_k)
{
	const size_t kda_b = (static_cast<size_t>(3u) * c.kw() * (c.conv > 1u ? c.conv - 1u : 0u) +
			      static_cast<size_t>(c.kh) * c.kd * c.kd) *
			     sizeof(float);
	const size_t dsa_b = static_cast<size_t>(prompt_len) *
			     (kv_row_bytes(kv_k, c.row()) + 2u * static_cast<size_t>(c.id) * sizeof(float));
	size_t total = 0u;
	for (uint32_t l = 0u; l < c.layers; l++)
		total += c.is_dsa(l) ? dsa_b : kda_b;
	return total;
}

void test_engine_metal_cpu_topologies()
{
	TempDir td("engine_topo");
	struct Variant {
		const char *name;
		SynthCfg    cfg;
		QuantKind   qk;
		uint32_t    seed;
	};
	std::vector<Variant> variants;
	{
		SynthCfg c    = sparse_cfg(2u, 8u);
		c.first_dense = 1u;
		variants.push_back({"original F32: KDA+DSA, mHC x4, sparse DSA, MTP", c, QuantKind::None, 7210u});
	}
	{
		SynthCfg c    = sparse_cfg(2u, 8u);
		c.vocab       = 6u; /* small vocab exercises both accepted and rejected MTP drafts */
		c.first_dense = 1u;
		variants.push_back({"original F32: 6-token vocab (accepted + rejected MTP drafts)", c, QuantKind::None, 7211u});
	}
	{
		SynthCfg c      = sparse_cfg(4u, 8u);
		c.layout        = Layout::MlxLm;
		c.presplit_kv_b = true;
		c.first_dense   = 1u;
		variants.push_back({"mlx-lm 4-bit: pre-split kv_b, KDA+DSA, mHC x4, MTP", c, QuantKind::Mlx4, 7212u});
	}

	constexpr uint32_t kPrompt = 22u;
	constexpr double   kTol    = 8e-3;
	uint64_t mtp_drafted = 0u, mtp_accepted = 0u;

	for (size_t vi = 0u; vi < variants.size(); vi++) {
		const Variant &V      = variants[vi];
		const std::string tag = V.name;
		EngineModel em;
		if (!make_engine_model(V.cfg, V.seed, V.qk, td, "v" + std::to_string(vi), em))
			return;
		const std::vector<int32_t> prompt = rand_tokens(720u + static_cast<uint32_t>(vi), kPrompt, V.cfg.vocab);

		RunStats ref;
		if (!engine_run(engine_opts(em.path, ExecMode::SingleCpu), prompt, ref, tag + " / single-cpu") ||
		    !greedy_is_decisive(em.path, prompt, ref, 1.5e-2, tag + " / single-cpu"))
			return;

		/* SingleMetal */
		{
			RunStats st;
			const EngineOptions o = engine_opts(em.path, kPrimarySingle, kPrimaryGpu, kPrimaryGpu);
			if (!engine_run(o, prompt, st, tag + " / single-" + device_name(kPrimaryGpu)) ||
			    !same_generation(st, ref, kTol, tag + " / single-" + device_name(kPrimaryGpu)))
				return;
		}

		/* LayerSplit: Metal->CPU, CPU->Metal (auto cut), Metal->Metal (FP16 wire), Metal->CPU (chunked overlap) */
		{
			struct LsCase { GpuChoice a, b; uint32_t split; bool f32; uint32_t chunk; };
			const LsCase cases[] = {
				{kPrimaryGpu, kPartnerGpu, 2u, true, 64u},
				{kPartnerGpu, kPrimaryGpu, 0u, true, 64u},
				{kPrimaryGpu, kPartnerGpu, 2u, false, 64u},
				{kPrimaryGpu, kPartnerGpu, 2u, true, 7u},
			};
			for (const LsCase &k : cases) {
				EngineOptions o = engine_opts(em.path, ExecMode::LayerSplit, k.a, k.b);
				o.split_layer   = k.split;
				o.wire_f32      = k.f32;
				o.prefill_chunk = k.chunk;
				const std::string what = tag + " / layer-split " + device_name(k.a) + "->" + device_name(k.b) +
							 (k.f32 ? "" : " (FP16 wire)") + (k.chunk != 64u ? " (chunked)" : "");
				RunStats st;
				if (!engine_run(o, prompt, st, what) || !same_generation(st, ref, k.f32 ? kTol : 1.5e-2, what))
					return;
				CHECK(st.handoff_count > 0u, "layer-split hands the 4x mHC residual across devices");
			}
		}

		/* ExpertSplit: Metal+CPU, CPU+Metal (auto ratio), Metal+Metal (FP16 wire) */
		{
			struct EsCase { GpuChoice a, b; float ratio; bool f32; };
			const EsCase cases[] = {
				{kPrimaryGpu, kPartnerGpu, 0.375f, true},
				{kPartnerGpu, kPrimaryGpu, 0.0f, true},
				{kPrimaryGpu, kPartnerGpu, 0.375f, false},
			};
			for (const EsCase &k : cases) {
				EngineOptions o = engine_opts(em.path, ExecMode::ExpertSplit, k.a, k.b);
				o.expert_ratio  = k.ratio;
				o.wire_f32      = k.f32;
				const std::string what = tag + " / expert-split " + device_name(k.a) + "+" + device_name(k.b) +
							 (k.f32 ? "" : " (FP16 wire)");
				RunStats st;
				if (!engine_run(o, prompt, st, what) || !same_generation(st, ref, k.f32 ? kTol : 1.5e-2, what))
					return;
				CHECK(st.expert_split_count == 3u, "3 of the 8 routed experts live on the worker");
				CHECK(st.expert_split_active_layers > 0u, "the worker serves routed experts");
				if (V.cfg.first_dense > 0u)
					CHECK(st.expert_split_skip_layers > 0u, "the leading dense layer runs locally");
			}
		}

		/* PrefillDecode: Metal->CPU (overlapped) and CPU->Metal (chunked) */
		{
			struct PdCase { GpuChoice a, b; uint32_t chunk; };
			const PdCase cases[] = {
				{kPrimaryGpu, kPartnerGpu, 64u},
				{kPartnerGpu, kPrimaryGpu, 6u},
			};
			for (const PdCase &k : cases) {
				EngineOptions o = engine_opts(em.path, ExecMode::PrefillDecode, k.a, k.b);
				o.prefill_chunk = k.chunk;
				const std::string what = tag + " / prefill-decode " + device_name(k.a) + "->" + device_name(k.b) +
							 (k.chunk != 64u ? " (chunked)" : "");
				RunStats st;
				if (!engine_run(o, prompt, st, what) || !same_generation(st, ref, kTol, what))
					return;
				CHECK(st.state_transfer_bytes == expected_pd_transfer_bytes(V.cfg, kPrompt, KvCacheType::F16),
				      "prefill-decode streams KDA recurrent state and DSA latent+indexer rows without V");
			}
		}

		/* Native MTP: Metal target + CPU drafter, CPU target + Metal standalone drafter, Metal+Metal chunked */
		if (V.cfg.mtp) {
			struct MtpCase { GpuChoice target, draft; bool standalone; uint32_t chunk; };
			const MtpCase mtp_cases[] = {
				{kPrimaryGpu, kPartnerGpu, false, 64u},
				{kPartnerGpu, kPrimaryGpu, true, 64u},
				{kPrimaryGpu, kPrimaryGpu, false, 7u},
			};
			for (const MtpCase &k : mtp_cases) {
				EngineOptions o = engine_opts(em.path, ExecMode::Speculative, k.target, k.draft);
				o.draft_mode    = DraftMode::Mtp;
				o.prefill_chunk = k.chunk;
				if (k.standalone)
					o.mtp_model_path = em.mtp_path;
				const std::string what = tag + " / native MTP " + device_name(k.target) + " target, " +
							 device_name(k.draft) + " drafter" +
							 (k.standalone ? " (standalone)" : "") +
							 (k.chunk != 64u ? " (chunked)" : "");
				RunStats st;
				if (!engine_run(o, prompt, st, what) || !same_generation(st, ref, kTol, what))
					return;
				CHECK(st.spec_zero_replay, "Glm5Next KDA+DSA target speculates zero-replay via KDA history ring");
				CHECK(st.spec_rounds > 0u && st.spec_drafted > 0u, "the MTP block drafted tokens");
				mtp_drafted += st.spec_drafted;
				mtp_accepted += st.spec_accepted;
			}
		}
	}
	if (!(mtp_accepted > 0u && mtp_accepted < mtp_drafted)) {
		std::fprintf(stderr,
			     "[FAIL] Glm5Next %s MTP runs must both accept and reject drafts, got %llu of %llu\n",
			     kPairLabel, static_cast<unsigned long long>(mtp_accepted), static_cast<unsigned long long>(mtp_drafted));
		g_fails++;
		return;
	}
	std::printf("  [PASS] DualGpuEngine Glm5Next %s: %s / layer-split / expert-split / prefill-decode / "
		    "zero-replay MTP == single-cpu (%zu checkpoints; MTP accepted %llu of %llu drafts)\n",
		    kPairLabel, kSingleLabel, variants.size(), static_cast<unsigned long long>(mtp_accepted),
		    static_cast<unsigned long long>(mtp_drafted));
}

void test_engine_metal_cpu_batched_slots()
{
	TempDir td("engine_batch");
	SynthCfg c    = sparse_cfg(2u, 8u);
	c.vocab       = 12u;
	c.first_dense = 1u;
	EngineModel em;
	if (!make_engine_model(c, 7321u, QuantKind::None, td, "m", em))
		return;
	const uint32_t lens[4] = {6u, 21u, 3u, 35u};
	std::vector<std::vector<int32_t>> prompts;
	for (uint32_t i = 0u; i < 4u; i++)
		prompts.push_back(rand_tokens(730u + i, lens[i], c.vocab));
	constexpr uint32_t kTokens = 6u;

	EngineOptions one = engine_opts(em.path, ExecMode::SingleCpu);
	one.max_tokens    = kTokens;
	one.prefill_chunk = 4u;
	std::vector<RunStats> ref(prompts.size());
	for (size_t i = 0u; i < prompts.size(); i++)
		if (!engine_run(one, prompts[i], ref[i], "single-slot reference " + std::to_string(i)) ||
		    !greedy_is_decisive(em.path, prompts[i], ref[i], 1.5e-2, "single-slot reference " + std::to_string(i)))
			return;

	struct Case { const char *name; ExecMode mode; GpuChoice a, b; };
	const Case cases[] = {
		{"single-gpu", kPrimarySingle, kPrimaryGpu, kPrimaryGpu},
		{"layer-split", ExecMode::LayerSplit, kPrimaryGpu, kPartnerGpu},
		{"expert-split", ExecMode::ExpertSplit, kPrimaryGpu, kPartnerGpu},
		{"native MTP", ExecMode::Speculative, kPrimaryGpu, kPartnerGpu},
	};
	for (const Case &k : cases) {
		EngineOptions o  = engine_opts(em.path, k.mode, k.a, k.b);
		o.max_tokens     = kTokens;
		o.prefill_chunk  = 4u;
		o.max_batch_size = 4u;
		o.split_layer    = 2u;
		o.expert_ratio   = 0.375f;
		o.draft_mode     = DraftMode::Mtp;
		std::vector<RunStats> st;
		std::string err;
		const int rc = run_batched(o, prompts, kTokens, st, &err);
		if (rc != 0) {
			std::fprintf(stderr, "[FAIL] batched %s: engine returned %d (%s)\n", k.name, rc, err.c_str());
			g_fails++;
			return;
		}
		for (size_t i = 0u; i < prompts.size(); i++)
			if (!same_generation(st[i], ref[i], 8e-3, std::string("batched ") + k.name + " slot " + std::to_string(i)))
				return;
	}
	std::printf("  [PASS] DualGpuEngine Glm5Next batched decode over 4 slots on %s topologies == single-slot CpuRefBackend\n", kPairLabel);
}

void test_engine_metal_cpu_prefix_cache()
{
	TempDir td("engine_prefix");
	SynthCfg c    = sparse_cfg(2u, 8u);
	c.vocab       = 12u;
	c.first_dense = 1u;
	EngineModel em;
	if (!make_engine_model(c, 7420u, QuantKind::None, td, "m", em))
		return;
	const std::vector<int32_t> a = rand_tokens(740u, 22u, c.vocab);

	struct CacheCase { const char *name; ExecMode mode; GpuChoice a, b; };
	const CacheCase cases[] = {
		{"single-gpu", kPrimarySingle, kPrimaryGpu, kPrimaryGpu},
		{"layer-split", ExecMode::LayerSplit, kPrimaryGpu, kPartnerGpu},
		{"native MTP", ExecMode::Speculative, kPrimaryGpu, kPartnerGpu},
	};
	for (const CacheCase &k : cases) {
		EngineOptions o      = engine_opts(em.path, k.mode, k.a, k.b);
		o.max_tokens         = 7u;
		o.split_layer        = 2u;
		o.draft_mode         = DraftMode::Mtp;
		o.prefix_cache_slots = 4u;
		o.prefix_cache_mb    = 64u;
		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(o, &err) == 0, (std::string(k.name) + " prefix-cache init").c_str());
		RunStats sa;
		CHECK(eng.generate(a, o.max_tokens, sa, nullptr, &err) == 0, (std::string(k.name) + " generate A").c_str());
		CHECK(eng.prefix_cache_stats().entries >= 1u, "finished Metal request stored a Glm5Next snapshot");

		std::vector<int32_t> b = a;
		b.insert(b.end(), sa.generated_ids.begin(), sa.generated_ids.end());
		const std::vector<int32_t> tail = rand_tokens(741u, 5u, c.vocab);
		b.insert(b.end(), tail.begin(), tail.end());

		RunStats sb;
		CHECK(eng.generate(b, 6u, sb, nullptr, &err) == 0, (std::string(k.name) + " generate B").c_str());
		CHECK(sb.prefix_cache_hit && sb.cached_prompt_tokens == a.size() + sa.generated_ids.size() - 1u,
		      "Metal B restored KDA + DSA (+ MTP boundary hidden) from host PrefixCache");

		EngineOptions cold = engine_opts(em.path, ExecMode::SingleCpu);
		cold.max_tokens    = 6u;
		RunStats ref_b;
		if (!engine_run(cold, b, ref_b, std::string(k.name) + " cold B") ||
		    !greedy_is_decisive(em.path, b, ref_b, 1.5e-2, std::string(k.name) + " cold B") ||
		    !same_generation(sb, ref_b, 8e-3, std::string(k.name) + " restored B == cold B"))
			return;
	}

	/* Pure-DSA Glm5Next on SingleMetal with PrefixCache OFF must not CoW-skip per-slot indexer prefill. */
	{
		SynthCfg dsa_only  = sparse_cfg(2u, 8u);
		dsa_only.dsa_layer = {1u, 1u, 1u, 1u};
		dsa_only.mtp       = false;
		std::string dpath;
		if (!materialize(gen_model(dsa_only, 7412u, QuantKind::None), QuantKind::None, td, "pure_dsa", dpath))
			return;
		const std::vector<int32_t> pa = rand_tokens(742u, 38u, dsa_only.vocab);
		std::vector<int32_t> pb(pa.begin(), pa.begin() + 33u);
		const std::vector<int32_t> tail = rand_tokens(743u, 5u, dsa_only.vocab);
		pb.insert(pb.end(), tail.begin(), tail.end());

		EngineOptions cold = engine_opts(dpath, ExecMode::SingleCpu);
		cold.max_tokens    = 6u;
		RunStats ref_b;
		if (!engine_run(cold, pb, ref_b, "pure-DSA cold B") ||
		    !greedy_is_decisive(dpath, pb, ref_b, 1.5e-2, "pure-DSA cold B"))
			return;

		EngineOptions o = engine_opts(dpath, kPrimarySingle, kPrimaryGpu, kPrimaryGpu);
		o.max_tokens    = 6u;
		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(o, &err) == 0, "pure-DSA single-metal init");
		RunStats sa, sb;
		CHECK(eng.generate(pa, o.max_tokens, sa, nullptr, &err) == 0, "pure-DSA single-metal A");
		CHECK(eng.generate(pb, o.max_tokens, sb, nullptr, &err) == 0, "pure-DSA single-metal B");
		CHECK(!sb.prefix_cache_hit, "pure-DSA Metal without PrefixCache does not KV-only CoW-skip indexer rows");
		if (!same_generation(sb, ref_b, 8e-3, "pure-DSA single-metal B == cold CPU"))
			return;
	}
	std::printf("  [PASS] DualGpuEngine Glm5Next %s PrefixCache (%s / layer-split / MTP) and pure-DSA safety\n", kPrimaryName, kSingleLabel);
}

bool embeddings_close_to_cpu(const EngineOptions &o, const std::vector<int32_t> &prompt,
			     const std::vector<std::vector<float>> &ref, double tol, const std::string &what)
{
	static const struct {
		EmbedPoolMode pool;
		bool          l2;
		const char   *name;
	} kPools[] = {{EmbedPoolMode::Mean, false, "mean"},
		      {EmbedPoolMode::LastToken, false, "last token"},
		      {EmbedPoolMode::Mean, true, "mean, unit length"}};
	DualGpuEngine eng;
	std::string err;
	int rc = eng.init(o, &err);
	if (rc != 0) {
		std::fprintf(stderr, "[FAIL] %s: init returned %d (%s)\n", what.c_str(), rc, err.c_str());
		g_fails++;
		return false;
	}
	for (size_t k = 0u; k < 3u; k++) {
		std::vector<float> got;
		rc = eng.embed_sequence(prompt, kPools[k].pool, kPools[k].l2, got, &err);
		if (rc != 0 || got.size() != ref[k].size()) {
			std::fprintf(stderr, "[FAIL] %s / %s embedding: returned %d with %zu values (%s)\n", what.c_str(),
				     kPools[k].name, rc, got.size(), err.c_str());
			g_fails++;
			return false;
		}
		double scale = 1.0, worst = 0.0;
		for (size_t j = 0u; j < got.size(); j++) {
			scale = std::max(scale, static_cast<double>(std::fabs(ref[k][j])));
			worst = std::max(worst, static_cast<double>(std::fabs(got[j] - ref[k][j])));
		}
		if (!(worst <= tol * scale)) {
			std::fprintf(stderr, "[FAIL] %s / %s embedding differs from CPU engine by %.3e (limit %.3e)\n", what.c_str(),
				     kPools[k].name, worst, tol * scale);
			g_fails++;
			return false;
		}
	}
	return true;
}

void test_engine_metal_cpu_embeddings()
{
	TempDir td("engine_embed");
	SynthCfg c    = sparse_cfg(2u, 8u);
	c.first_dense = 1u;
	EngineModel em;
	if (!make_engine_model(c, 7610u, QuantKind::None, td, "m", em))
		return;
	const std::vector<int32_t> prompt = rand_tokens(760u, 22u, c.vocab);

	std::vector<std::vector<float>> ref(3u);
	{
		DualGpuEngine eng;
		std::string err;
		const EngineOptions cpu = engine_opts(em.path, ExecMode::SingleCpu);
		if (eng.init(cpu, &err) != 0 ||
		    eng.embed_sequence(prompt, EmbedPoolMode::Mean, false, ref[0], &err) != 0 ||
		    eng.embed_sequence(prompt, EmbedPoolMode::LastToken, false, ref[1], &err) != 0 ||
		    eng.embed_sequence(prompt, EmbedPoolMode::Mean, true, ref[2], &err) != 0) {
			std::fprintf(stderr, "[FAIL] CPU reference embeddings: %s\n", err.c_str());
			g_fails++;
			return;
		}
	}

	struct Case { const char *name; ExecMode mode; GpuChoice a, b; uint32_t split; uint32_t chunk; };
	const Case cases[] = {
		{"single-gpu", kPrimarySingle, kPrimaryGpu, kPrimaryGpu, 2u, 64u},
		{"single-gpu, chunked prefill", kPrimarySingle, kPrimaryGpu, kPrimaryGpu, 2u, 6u},
		{"layer-split primary->partner", ExecMode::LayerSplit, kPrimaryGpu, kPartnerGpu, 2u, 64u},
		{"layer-split partner->primary (auto cut), chunked prefill", ExecMode::LayerSplit, kPartnerGpu, kPrimaryGpu, 0u, 6u},
		{"expert-split primary+partner", ExecMode::ExpertSplit, kPrimaryGpu, kPartnerGpu, 2u, 64u},
		{"prefill-decode primary->partner", ExecMode::PrefillDecode, kPrimaryGpu, kPartnerGpu, 2u, 64u},
		{"native MTP primary target", ExecMode::Speculative, kPrimaryGpu, kPartnerGpu, 2u, 64u},
	};
	for (const Case &k : cases) {
		EngineOptions o = engine_opts(em.path, k.mode, k.a, k.b);
		o.split_layer   = k.split;
		o.prefill_chunk = k.chunk;
		o.expert_ratio  = 0.375f;
		o.draft_mode    = DraftMode::Mtp;
		if (!embeddings_close_to_cpu(o, prompt, ref, 8e-3, k.name))
			return;
	}
	std::printf("  [PASS] DualGpuEngine Glm5Next embeddings: %s topologies pool the CPU engine's final hidden states\n", kPairLabel);
}

} /* namespace */

int main()
{
	std::printf("=== %s ===\n", kPrimarySuiteTag);
#ifdef CINDER_LIVE_HIP_TEST
	{
		auto probe = create_primary_gpu_backend();
		if (!probe) {
			const char *req = std::getenv("CINDER_REQUIRE_HIP");
			if (req && req[0] && std::strcmp(req, "0") != 0) {
				std::fprintf(stderr, "[FAIL] CINDER_REQUIRE_HIP=1 set but no live R9700 HIP device is available\n");
				return 1;
			}
			std::printf("[SKIP] No live R9700 HIP device available (set CINDER_REQUIRE_HIP=1 to fail).\n");
			return 0;
		}
	}
	{
		id<MTLDevice> mdev = MTLCreateSystemDefaultDevice();
		if (mdev == nil) {
			std::fprintf(stderr, "[FAIL] No Metal device available for HIP+Metal dual-GPU suite\n");
			return 1;
		}
		[mdev release];
	}
	@autoreleasepool {
#else
	Gpu g;
	@autoreleasepool {
		g.dev = MTLCreateSystemDefaultDevice();
		if (g.dev == nil) {
			std::fprintf(stderr, "no Metal device\n");
			return 1;
		}
		g.queue = [g.dev newCommandQueue];
		g.lib   = load_test_metal_library(g.dev);
		if (g.lib == nil)
			return 1;

		test_mhc_kernels(g);
		test_kda_gate_norm_kernels(g);
		test_kda_conv_kernels(g);
		test_kda_decode_step(g);
		test_kda_chunk_wy(g);
		test_dsa_idx_pool_kernels(g);
		test_dsa_select_kernel(g);
		test_dsa_sparse_decode(g);
#endif
		test_e2e_variants_match_cpu();
		test_e2e_kda_prefill_across_chunk_boundary();
		test_e2e_chunked_prefill_equals_single_steps();
		test_e2e_batched_slots_are_isolated();
		test_e2e_snapshot_restore();
		test_e2e_layer_state_transfer();
		test_e2e_recurrent_rollback_and_history();
		test_e2e_expert_split_matches_monolithic();
		test_e2e_embedded_and_standalone_mtp();
		test_e2e_mtp_hidden_export_windows();
		test_e2e_kv_cache_types();
#ifndef CINDER_LIVE_HIP_TEST
		test_e2e_extended_kv_and_bf16_kda();
#endif
		test_engine_metal_cpu_topologies();
		test_engine_metal_cpu_batched_slots();
		test_engine_metal_cpu_prefix_cache();
		test_engine_metal_cpu_embeddings();
	}
	if (g_fails != 0) {
		std::fprintf(stderr, "=== %s: %d FAILED ===\n", kPrimarySuiteTag, g_fails);
		return 1;
	}
	std::printf("=== ALL %s PASSED ===\n", kPrimarySuiteTag);
	return 0;
}
