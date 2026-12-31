/*
 * Cinder: tests/test_engine_mla_metal.mm
 *
 * Apple Silicon Metal parity suite for DeepSeek-family Multi-head Latent Attention
 * (ArchKind::DeepSeekMla): engine/kernels/mla_ops.metal and the MLA wiring of MetalBackend.
 *   - Direct kernel checks against double-precision host references:
 *       mla_rope_interleaved        interleaved / NeoX / YaRN rotation of q_pe and k_pe
 *       mla_kv_commit               RMS-normed [c_kv | k_pe] rows into the paged F16 / Q8_0 / Q4_0
 *                                   latent cache and the contiguous FP16 MTP cache
 *       mla_absorb_q_proj / _o_proj W_UK / W_UV absorption over the FP16 kv_b cache
 *       mla_decode_splitk_p1 / p2   absorbed FlashDecoding over [c_kv | k_pe] (RoPE and NoPE,
 *                                   single-slot, batched, split-K)
 *       mla_decompress_kv + mla_prefill_flash  decompressed causal FlashAttention (qk_dim != v_dim)
 *       moe_router_noaux_tc         noaux_tc sigmoid and softmax group-limited routing
 *       swiglu_limit / mla_moe_gate_up_limit  clamped SwiGLU
 *   - Synthetic DeepSeekMla checkpoints (GGUF F32 / Q8_0, HF F32, MLX 4-bit; RoPE, NoPE, YaRN, with and
 *     without q_lora_rank; dense + MoE + shared experts + MTP) run on MetalBackend and checked against
 *     CpuRefBackend: decompressed prefill, absorbed decode, chunked prefill, batched slots, F16 / Q8_0
 *     latent KV, state snapshots, prefix sharing, layer-state transfer, expert-split and embedded MTP.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "quant/ggml_dequant.h"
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
constexpr const char *kPrimarySuiteTag    = "test_engine_mla_hip";
constexpr ExecMode    kPrimarySingle      = ExecMode::SingleHip;
constexpr GpuChoice   kPrimaryGpu         = GpuChoice::Hip;
constexpr GpuChoice   kPartnerGpu         = GpuChoice::Metal;
constexpr uint32_t    kWideKvLoraReject   = 1056u; /* > MLA_MAX_KVL (1024) */
#else
constexpr const char *kPrimaryName        = "Metal";
constexpr const char *kPrimaryBackendName = "MetalBackend";
constexpr const char *kPairLabel          = "Metal+CPU";
constexpr const char *kSingleLabel        = "single-metal";
constexpr const char *kPrimarySuiteTag    = "test_engine_mla_metal";
constexpr ExecMode    kPrimarySingle      = ExecMode::SingleMetal;
constexpr GpuChoice   kPrimaryGpu         = GpuChoice::Metal;
constexpr GpuChoice   kPartnerGpu         = GpuChoice::Cpu;
constexpr uint32_t    kWideKvLoraReject   = 544u; /* > Metal 512 tile */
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

/* Values exactly representable in FP16 (the weight cache and the latent F16 rows are). */
std::vector<float> rand_half_vec(std::mt19937 &rng, size_t n, float scale)
{
	std::vector<float> v = rand_vec(rng, n, scale);
	for (float &x : v)
		x = f16_to_f32(f32_to_f16(x));
	return v;
}

std::vector<uint16_t> to_half(const std::vector<float> &v)
{
	std::vector<uint16_t> h(v.size());
	for (size_t i = 0u; i < v.size(); i++)
		h[i] = f32_to_f16(v[i]);
	return h;
}

double max_abs(const std::vector<float> &v)
{
	double m = 0.0;
	for (float x : v)
		m = std::max(m, static_cast<double>(std::fabs(x)));
	return m;
}

/* ------------------------------------------------------------------------ */
/* Host paged latent cache                                                  */
/* ------------------------------------------------------------------------ */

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
	std::vector<uint32_t>           lens;

	const float *row(uint32_t slot, uint32_t pos) const
	{
		return deq[slot].data() + static_cast<size_t>(pos) * row_elems;
	}
};

HostPool build_pool(KvCacheType type, uint32_t row_elems, const std::vector<uint32_t> &lens, uint32_t seed, float amp)
{
	HostPool p;
	p.type      = type;
	p.row_elems = row_elems;
	p.row_bytes = static_cast<uint32_t>(kv_row_bytes(type, row_elems));
	p.n_slots   = static_cast<uint32_t>(lens.size());
	p.lens      = lens;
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
			axpy_kv_row(type, p.bytes.data() + off, 1.0f, p.deq[s].data() + static_cast<size_t>(pos) * row_elems,
				    row_elems);
		}
	}
	return p;
}

/* ------------------------------------------------------------------------ */
/* mla_rope_interleaved                                                     */
/* ------------------------------------------------------------------------ */

void test_rope_kernel(const Gpu &g)
{
	Pso pso(g, "mla_rope_interleaved");
	CHECK(pso.valid(), "mla_rope_interleaved exists");
	struct Case {
		const char *name;
		uint32_t    H, nope, rope;
		bool        neox, yarn, batched;
	};
	const Case cases[] = {
		{"interleaved, single-slot", 4u, 16u, 8u, false, false, false},
		{"NeoX, batched", 3u, 8u, 64u, true, false, true},
		{"interleaved + YaRN, batched", 5u, 24u, 32u, false, true, true},
		{"NeoX + YaRN, single-slot", 2u, 16u, 16u, true, true, false},
	};
	const uint32_t n = 5u, pos_base = 21u;
	const uint32_t bpos[5] = {5u, 1000u, 3u, 77u, 9u};
	for (const Case &c : cases) {
		MlaParams mp;
		mp.kv_lora_rank     = 32u;
		mp.qk_nope_head_dim = c.nope;
		mp.qk_rope_head_dim = c.rope;
		mp.v_head_dim       = 16u;
		mp.rope_interleave  = !c.neox;
		if (c.yarn) {
			mp.rope_yarn_factor   = 4.0f;
			mp.rope_yarn_orig_ctx = 64u;
			mp.rope_yarn_mscale   = 1.17f;
		}
		std::vector<float> inv;
		mla_rope_inv_freq(mp, 10000.0f, inv);
		const uint32_t dq = mp.qk_head_dim(), row = mp.kv_row_elems();
		std::mt19937 rng(11u + c.H);
		const std::vector<float> q  = rand_vec(rng, static_cast<size_t>(n) * c.H * dq, 1.0f);
		const std::vector<float> kv = rand_vec(rng, static_cast<size_t>(n) * row, 1.0f);
		auto pos_of = [&](uint32_t t) { return c.batched ? bpos[t] : pos_base + t; };

		std::vector<float> q_ref = q, kv_ref = kv;
		for (uint32_t t = 0u; t < n; t++) {
			mla_rope_q(mp, c.H, pos_of(t), inv.data(), q_ref.data() + static_cast<size_t>(t) * c.H * dq);
			mla_apply_rope(kv_ref.data() + static_cast<size_t>(t) * row + mp.kv_lora_rank, c.rope, pos_of(t),
				       inv.data(), mp.rope_yarn_mscale, mp.rope_interleave);
		}

		Buf bq = upload_vec(g, q), bkv = upload_vec(g, kv), binv = upload_vec(g, inv);
		auto run = [&](const Buf &vec, uint32_t n_rows, uint32_t stride, uint32_t col_off) {
			MlaRopeParams rp{};
			rp.n_tokens   = n;
			rp.n_rows     = n_rows;
			rp.row_stride = stride;
			rp.col_off    = col_off;
			rp.rope_dim   = c.rope;
			rp.pos_base   = pos_base;
			rp.is_batched = c.batched ? 1u : 0u;
			rp.neox       = c.neox ? 1u : 0u;
			rp.mscale     = mp.rope_yarn_mscale;
			return run_gpu(g, [&](id<MTLComputeCommandEncoder> enc) {
				[enc setComputePipelineState:pso.get()];
				[enc setBuffer:vec.get() offset:0 atIndex:0];
				[enc setBytes:bpos length:sizeof(bpos) atIndex:1];
				[enc setBuffer:binv.get() offset:0 atIndex:2];
				[enc setBytes:&rp length:sizeof(rp) atIndex:3];
				dispatch_1d(enc, pso, n * n_rows * (c.rope / 2u));
				return 0;
			});
		};
		CHECK(run(bq, c.H, dq, c.nope), "rope kernel runs on q");
		CHECK(run(bkv, 1u, row, mp.kv_lora_rank), "rope kernel runs on kv_a");
		const std::vector<float> q_got = bq.read<float>(q.size()), kv_got = bkv.read<float>(kv.size());
		double dq_max = 0.0, dk_max = 0.0;
		for (size_t i = 0u; i < q.size(); i++)
			dq_max = std::max(dq_max, static_cast<double>(std::fabs(q_got[i] - q_ref[i])));
		for (size_t i = 0u; i < kv.size(); i++)
			dk_max = std::max(dk_max, static_cast<double>(std::fabs(kv_got[i] - kv_ref[i])));
		if (dq_max > 5e-5 || dk_max > 5e-5) {
			std::fprintf(stderr, "[FAIL] mla_rope_interleaved '%s': q diff %.3e, k_pe diff %.3e\n", c.name, dq_max, dk_max);
			g_fails++;
			return;
		}
		/* Columns outside the rotated slice are untouched. */
		for (uint32_t t = 0u; t < n; t++)
			for (uint32_t i = 0u; i < mp.kv_lora_rank; i++)
				CHECK(kv_got[static_cast<size_t>(t) * row + i] == kv[static_cast<size_t>(t) * row + i],
				      "c_kv columns of kv_a are untouched");
	}
	std::printf("  [PASS] mla_rope_interleaved (interleaved / NeoX / YaRN, single-slot / batched, q_pe and k_pe)\n");
}

/* ------------------------------------------------------------------------ */
/* mla_kv_commit                                                            */
/* ------------------------------------------------------------------------ */

void test_commit_kernel(const Gpu &g)
{
	Pso pso(g, "mla_kv_commit");
	CHECK(pso.valid(), "mla_kv_commit exists");
	struct Case {
		const char *name;
		KvCacheType type;
		uint32_t    kvl, rope;
		bool        paged, batched;
	};
	const Case cases[] = {
		{"paged F16 RoPE, single-slot", KvCacheType::F16, 32u, 8u, true, false},
		{"paged F16 NoPE, batched", KvCacheType::F16, 48u, 0u, true, true},
		{"paged Q8_0, single-slot", KvCacheType::Q8_0, 64u, 32u, true, false},
		{"paged Q8_0, batched", KvCacheType::Q8_0, 32u, 0u, true, true},
		{"paged Q4_0, single-slot", KvCacheType::Q4_0, 64u, 32u, true, false},
		{"contiguous FP16 (MTP cache)", KvCacheType::F16, 32u, 8u, false, false},
		{"paged BF16 RoPE, single-slot", KvCacheType::BF16, 32u, 8u, true, false},
		{"paged F8_E4M3 RoPE, batched", KvCacheType::F8_E4M3, 32u, 8u, true, true},
		{"paged TQ4, single-slot", KvCacheType::TQ4, 64u, 32u, true, false},
		{"paged TQ3, batched", KvCacheType::TQ3, 64u, 32u, true, true},
	};
	for (const Case &c : cases) {
		const uint32_t row = c.kvl + c.rope;
		const uint32_t n = 6u;
		const uint32_t slot_ids[6]   = {2u, 0u, 1u, 2u, 0u, 1u};
		const uint32_t positions[6]  = {20u, 3u, 35u, 21u, 4u, 17u};
		const uint32_t single_slot = 1u, single_pos = 14u; /* 14..19 crosses a block boundary */
		HostPool pool = build_pool(c.type, row, {24u, 40u, 40u}, 77u, 1.0f); /* contents are overwritten where committed */
		const uint32_t row_bytes = c.paged ? pool.row_bytes : row * 2u;
		const uint32_t kv_type   = c.paged ? static_cast<uint32_t>(c.type) : 0u;
		std::mt19937 rng(123u + c.kvl);
		const std::vector<float> kv = rand_vec(rng, static_cast<size_t>(n) * row, 1.0f);
		std::vector<float> w(c.kvl);
		for (float &x : w)
			x = 0.5f + std::uniform_real_distribution<float>(0.0f, 1.0f)(rng);
		const float eps = 1e-5f;

		/* Destination: the paged pool, or a contiguous FP16 cache [pos][row] (slot 0 only). */
		std::vector<uint8_t> dst_bytes = c.paged ? pool.bytes : std::vector<uint8_t>(static_cast<size_t>(64u) * row_bytes, 0xA5u);
		const std::vector<uint8_t> dst_before = dst_bytes;
		Buf bkv = upload_vec(g, kv), bw = upload_vec(g, w), bstage = alloc_buf(g, static_cast<size_t>(n) * row * 4u);
		Buf bdst = upload_vec(g, dst_bytes), bbt = upload_vec(g, pool.bt);
		MlaCommitParams cp{};
		cp.n_tokens            = n;
		cp.kv_lora             = c.kvl;
		cp.rope_dim            = c.rope;
		cp.row_elems           = row;
		cp.slot_id             = c.paged ? single_slot : 0u;
		cp.pos_base            = c.paged ? single_pos : 9u;
		cp.max_blocks_per_slot = pool.max_blocks;
		cp.kv_type             = kv_type;
		cp.row_bytes           = row_bytes;
		cp.is_batched          = c.batched ? 1u : 0u;
		cp.is_paged            = c.paged ? 1u : 0u;
		cp.eps                 = eps;
		CHECK(run_gpu(g, [&](id<MTLComputeCommandEncoder> enc) {
			[enc setComputePipelineState:pso.get()];
			[enc setBuffer:bkv.get() offset:0 atIndex:0];
			[enc setBuffer:bw.get() offset:0 atIndex:1];
			[enc setBuffer:bstage.get() offset:0 atIndex:2];
			[enc setBuffer:bdst.get() offset:0 atIndex:3];
			[enc setBuffer:bbt.get() offset:0 atIndex:4];
			[enc setBytes:slot_ids length:sizeof(slot_ids) atIndex:5];
			[enc setBytes:positions length:sizeof(positions) atIndex:6];
			[enc setBytes:&cp length:sizeof(cp) atIndex:7];
			[enc dispatchThreadgroups:MTLSizeMake(n, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
			return 0;
		}), "commit kernel runs");
		const std::vector<uint8_t> after = bdst.read<uint8_t>(dst_bytes.size());

		std::vector<uint8_t> expect = dst_before;
		for (uint32_t t = 0u; t < n; t++) {
			const uint32_t sid = c.paged ? (c.batched ? slot_ids[t] : single_slot) : 0u;
			const uint32_t pos = c.batched ? positions[t] : (c.paged ? single_pos : 9u) + t;
			std::vector<float> ref(row);
			mla_rmsnorm(kv.data() + static_cast<size_t>(t) * row, w.data(), ref.data(), c.kvl, eps);
			for (uint32_t i = 0u; i < c.rope; i++)
				ref[c.kvl + i] = kv[static_cast<size_t>(t) * row + c.kvl + i];
			uint64_t off;
			if (c.paged)
				off = kv_pool_row_offset(pool.bt[static_cast<size_t>(sid) * pool.max_blocks + (pos >> kKvBlockShift)], 0u,
							 pos & (kKvBlockSize - 1u), 1u, row_bytes);
			else
				off = static_cast<uint64_t>(pos) * row_bytes;
			/* the CPU-quantized row is the reference; the GPU may differ by one quantization step */
			std::vector<float> want(row, 0.0f), got(row, 0.0f);
			std::vector<uint8_t> tmp(row_bytes);
			quantize_kv_row(static_cast<KvCacheType>(kv_type), ref.data(), tmp.data(), row);
			axpy_kv_row(static_cast<KvCacheType>(kv_type), tmp.data(), 1.0f, want.data(), row);
			axpy_kv_row(static_cast<KvCacheType>(kv_type), after.data() + off, 1.0f, got.data(), row);
			std::memcpy(expect.data() + off, tmp.data(), row_bytes);
			for (uint32_t gi = 0u; gi < (row + 31u) / 32u; gi++) {
				double amax = 0.0;
				for (uint32_t j = gi * 32u; j < std::min(row, gi * 32u + 32u); j++)
					amax = std::max(amax, static_cast<double>(std::fabs(ref[j])));
				for (uint32_t j = gi * 32u; j < std::min(row, gi * 32u + 32u); j++) {
					double quantum = 0.0;
					switch (static_cast<KvCacheType>(kv_type)) {
					case KvCacheType::F16:     quantum = 2.5e-3 * std::fabs(ref[j]) + 1e-6; break;
					case KvCacheType::BF16:    quantum = 1.6e-2 * std::fabs(ref[j]) + 1e-6; break;
					case KvCacheType::F8_E4M3: quantum = 1.5e-1 * std::fabs(ref[j]) + 1e-3; break;
					case KvCacheType::Q8_0:    quantum = amax / 127.0 * 1.25 + 1e-6; break;
					case KvCacheType::Q4_0:
					case KvCacheType::TQ4:     quantum = amax / 8.0 * 1.25 + 1e-6; break;
					case KvCacheType::TQ3:     quantum = amax / 4.0 * 1.25 + 1e-6; break;
					}
					if (std::fabs(got[j] - want[j]) > quantum) {
						std::fprintf(stderr, "[FAIL] mla_kv_commit '%s': token %u element %u: %.6f vs %.6f (limit %.3e)\n",
							     c.name, t, j, got[j], want[j], quantum);
						g_fails++;
						return;
					}
				}
			}
		}
		/* Every byte outside the committed rows is untouched (no stray writes into neighbours). */
		for (size_t i = 0u; i < after.size(); i++) {
			if (expect[i] == dst_before[i] && after[i] != dst_before[i]) {
				std::fprintf(stderr, "[FAIL] mla_kv_commit '%s': stray write at byte %zu\n", c.name, i);
				g_fails++;
				return;
			}
		}
	}
	std::printf("  [PASS] mla_kv_commit (paged F16 / Q8_0 / Q4_0, contiguous FP16, RoPE and NoPE, single-slot and batched)\n");
}

/* ------------------------------------------------------------------------ */
/* mla_absorb_q_proj / mla_absorb_o_proj                                    */
/* ------------------------------------------------------------------------ */

void test_absorb_kernels(const Gpu &g)
{
	Pso pq(g, "mla_absorb_q_proj"), po(g, "mla_absorb_o_proj");
	CHECK(pq.valid() && po.valid(), "mla_absorb kernels exist");
	struct Case {
		uint32_t n, H, nope, rope, v, kvl;
	};
	const Case cases[] = {
		{5u, 4u, 16u, 8u, 24u, 40u},   /* kv_lora not a multiple of the 128-thread tile */
		{3u, 3u, 8u, 0u, 8u, 32u},     /* NoPE */
		{2u, 2u, 32u, 16u, 22u, 300u}, /* multi-tile kv_lora, v_head not a multiple of the 4-row group */
	};
	for (const Case &c : cases) {
		const uint32_t dq = c.nope + c.rope;
		std::mt19937 rng(900u + c.kvl);
		const std::vector<float> w = rand_half_vec(rng, static_cast<size_t>(c.H) * (c.nope + c.v) * c.kvl, 1.0f);
		const std::vector<float> q = rand_vec(rng, static_cast<size_t>(c.n) * c.H * dq, 1.0f);
		const std::vector<float> o_lat = rand_vec(rng, static_cast<size_t>(c.n) * c.H * c.kvl, 1.0f);
		Buf bw = upload_vec(g, to_half(w)), bq = upload_vec(g, q), bo = upload_vec(g, o_lat);
		Buf bqabs = alloc_buf(g, static_cast<size_t>(c.n) * c.H * c.kvl * 4u);
		Buf bout = alloc_buf(g, static_cast<size_t>(c.n) * c.H * c.v * 4u);
		MlaAbsorbParams ap{};
		ap.n_items  = c.n;
		ap.n_heads  = c.H;
		ap.kv_lora  = c.kvl;
		ap.qk_nope  = c.nope;
		ap.v_head   = c.v;
		ap.q_stride = dq;
		CHECK(run_gpu(g, [&](id<MTLComputeCommandEncoder> enc) {
			[enc setComputePipelineState:pq.get()];
			[enc setBuffer:bq.get() offset:0 atIndex:0];
			[enc setBuffer:bw.get() offset:0 atIndex:1];
			[enc setBuffer:bqabs.get() offset:0 atIndex:2];
			[enc setBytes:&ap length:sizeof(ap) atIndex:3];
			[enc setThreadgroupMemoryLength:align16(static_cast<size_t>(c.nope) * 4u) atIndex:0];
			[enc dispatchThreadgroups:MTLSizeMake((c.kvl + 127u) / 128u, c.H, c.n) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
			[enc setComputePipelineState:po.get()];
			[enc setBuffer:bo.get() offset:0 atIndex:0];
			[enc setBuffer:bw.get() offset:0 atIndex:1];
			[enc setBuffer:bout.get() offset:0 atIndex:2];
			[enc setBytes:&ap length:sizeof(ap) atIndex:3];
			[enc setThreadgroupMemoryLength:align16(static_cast<size_t>(c.kvl) * 4u) atIndex:0];
			[enc dispatchThreadgroups:MTLSizeMake((c.v + 3u) / 4u, c.H, c.n) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
			return 0;
		}), "absorb kernels run");
		const std::vector<float> qabs = bqabs.read<float>(static_cast<size_t>(c.n) * c.H * c.kvl);
		const std::vector<float> out  = bout.read<float>(static_cast<size_t>(c.n) * c.H * c.v);
		double dq_max = 0.0, do_max = 0.0, q_scale = 1e-6, o_scale = 1e-6;
		for (uint32_t t = 0u; t < c.n; t++) {
			for (uint32_t h = 0u; h < c.H; h++) {
				const size_t wh = static_cast<size_t>(h) * (c.nope + c.v) * c.kvl;
				for (uint32_t j = 0u; j < c.kvl; j++) {
					double acc = 0.0;
					for (uint32_t i = 0u; i < c.nope; i++)
						acc += static_cast<double>(q[(static_cast<size_t>(t) * c.H + h) * dq + i]) *
						       w[wh + static_cast<size_t>(i) * c.kvl + j];
					q_scale = std::max(q_scale, std::fabs(acc));
					dq_max = std::max(dq_max, std::fabs(acc - qabs[(static_cast<size_t>(t) * c.H + h) * c.kvl + j]));
				}
				for (uint32_t i = 0u; i < c.v; i++) {
					double acc = 0.0;
					for (uint32_t j = 0u; j < c.kvl; j++)
						acc += static_cast<double>(w[wh + static_cast<size_t>(c.nope + i) * c.kvl + j]) *
						       o_lat[(static_cast<size_t>(t) * c.H + h) * c.kvl + j];
					o_scale = std::max(o_scale, std::fabs(acc));
					do_max = std::max(do_max, std::fabs(acc - out[(static_cast<size_t>(t) * c.H + h) * c.v + i]));
				}
			}
		}
		if (dq_max > 2e-5 * q_scale || do_max > 2e-5 * o_scale) {
			std::fprintf(stderr, "[FAIL] mla_absorb (kvl %u): q_proj diff %.3e (scale %.3f), o_proj diff %.3e (scale %.3f)\n",
				     c.kvl, dq_max, q_scale, do_max, o_scale);
			g_fails++;
			return;
		}
	}
	std::printf("  [PASS] mla_absorb_q_proj / mla_absorb_o_proj (W_UK / W_UV over the FP16 kv_b cache)\n");
}

/* ------------------------------------------------------------------------ */
/* mla_decode_splitk_p1 / p2                                                */
/* ------------------------------------------------------------------------ */

void test_decode_splitk(const Gpu &g)
{
	Pso p1(g, "mla_decode_splitk_p1"), p2(g, "mla_decode_splitk_p2");
	CHECK(p1.valid() && p2.valid(), "mla_decode_splitk kernels exist");
	struct Case {
		const char *name;
		KvCacheType type;
		uint32_t    kvl, rope;
		bool        paged, batched;
	};
	const Case cases[] = {
		{"F16 RoPE single-slot chunk", KvCacheType::F16, 40u, 8u, true, false},
		{"F16 NoPE batched", KvCacheType::F16, 32u, 0u, true, true},
		{"Q8_0 RoPE batched", KvCacheType::Q8_0, 64u, 32u, true, true},
		{"Q4_0 RoPE single-slot chunk", KvCacheType::Q4_0, 64u, 32u, true, false},
		{"F16 kv_lora 512 (full lane width), rope 64", KvCacheType::F16, 512u, 64u, true, true},
		{"contiguous FP16 cache (MTP block)", KvCacheType::F16, 40u, 8u, false, false},
		{"BF16 RoPE single-slot chunk", KvCacheType::BF16, 40u, 8u, true, false},
		{"F8_E4M3 RoPE batched", KvCacheType::F8_E4M3, 40u, 8u, true, true},
		{"TQ4 RoPE batched", KvCacheType::TQ4, 64u, 32u, true, true},
		{"TQ3 RoPE single-slot chunk", KvCacheType::TQ3, 64u, 32u, true, false},
	};
	const uint32_t H = 5u, nope = 12u;
	for (const Case &c : cases) {
		const uint32_t row = c.kvl + c.rope;
		const std::vector<uint32_t> lens = {70u, 61u, 50u}; /* every (slot, position) below addresses a written row */
		HostPool pool = build_pool(c.type, row, lens, 31u + c.kvl, 1.0f);
		const uint32_t n = 3u;
		const uint32_t b_slots[3] = {2u, 0u, 1u}, b_pos[3] = {45u, 6u, 60u};
		const uint32_t s_slot = 1u, s_pos0 = 37u; /* positions 37, 38, 39 of slot 1 */
		/* A contiguous cache holds slot 0's rows only. */
		std::vector<uint8_t> pool_bytes = pool.bytes;
		uint32_t row_bytes = pool.row_bytes, kv_type = static_cast<uint32_t>(c.type);
		if (!c.paged) {
			row_bytes = row * 2u;
			kv_type   = 0u;
			pool_bytes.assign(static_cast<size_t>(lens[0]) * row_bytes, 0u);
			for (uint32_t pos = 0u; pos < lens[0]; pos++)
				for (uint32_t j = 0u; j < row; j++)
					write_u16_le(pool_bytes.data() + static_cast<size_t>(pos) * row_bytes + 2u * j,
						     f32_to_f16(pool.row(0u, pos)[j]));
			for (uint32_t pos = 0u; pos < lens[0]; pos++)
				for (uint32_t j = 0u; j < row; j++)
					pool.deq[0][static_cast<size_t>(pos) * row + j] =
						f16_to_f32(read_u16_le(pool_bytes.data() + static_cast<size_t>(pos) * row_bytes + 2u * j));
		}
		const uint32_t dq = nope + c.rope;
		std::mt19937 rng(555u + c.kvl);
		const std::vector<float> q_abs = rand_vec(rng, static_cast<size_t>(n) * H * c.kvl, 1.0f / std::sqrt(static_cast<float>(row)));
		const std::vector<float> q = rand_vec(rng, static_cast<size_t>(n) * H * dq, 1.0f / std::sqrt(static_cast<float>(row)));
		const float scale = 1.5f;
		auto item_slot = [&](uint32_t t) { return !c.paged ? 0u : (c.batched ? b_slots[t] : s_slot); };
		auto item_pos  = [&](uint32_t t) { return c.batched ? b_pos[t] : (c.paged ? s_pos0 : 20u) + t; };
		if (!c.paged && c.batched)
			continue; /* a contiguous cache is slot-0, single-slot only */

		/* Reference o_lat [n][H][kvl] in double. */
		std::vector<double> ref(static_cast<size_t>(n) * H * c.kvl, 0.0);
		for (uint32_t t = 0u; t < n; t++) {
			const uint32_t L = item_pos(t) + 1u;
			for (uint32_t h = 0u; h < H; h++) {
				const float *qa = q_abs.data() + (static_cast<size_t>(t) * H + h) * c.kvl;
				const float *qp = q.data() + (static_cast<size_t>(t) * H + h) * dq + nope;
				std::vector<double> sc(L);
				double mx = -1e300;
				for (uint32_t s = 0u; s < L; s++) {
					const float *r = pool.row(item_slot(t), s);
					double a = 0.0;
					for (uint32_t j = 0u; j < c.kvl; j++)
						a += static_cast<double>(qa[j]) * r[j];
					for (uint32_t j = 0u; j < c.rope; j++)
						a += static_cast<double>(qp[j]) * r[c.kvl + j];
					sc[s] = a * scale;
					mx = std::max(mx, sc[s]);
				}
				double z = 0.0;
				for (double &v : sc) {
					v = std::exp(v - mx);
					z += v;
				}
				for (uint32_t s = 0u; s < L; s++) {
					const float *r = pool.row(item_slot(t), s);
					for (uint32_t j = 0u; j < c.kvl; j++)
						ref[(static_cast<size_t>(t) * H + h) * c.kvl + j] += sc[s] / z * r[j];
				}
			}
		}

		for (uint32_t n_splits : {1u, 2u, 5u}) {
			Buf bqa = upload_vec(g, q_abs), bq = upload_vec(g, q), bpool = upload_vec(g, pool_bytes), bbt = upload_vec(g, pool.bt);
			Buf bo_part = alloc_buf(g, static_cast<size_t>(n) * H * n_splits * c.kvl * 4u, 0xFFu);
			Buf bml = alloc_buf(g, static_cast<size_t>(n) * H * n_splits * 8u, 0xFFu);
			Buf bo = alloc_buf(g, static_cast<size_t>(n) * H * c.kvl * 4u);
			MlaDecodeParams dp{};
			dp.n_items             = n;
			dp.n_heads             = H;
			dp.kv_lora             = c.kvl;
			dp.rope_dim            = c.rope;
			dp.slot_id             = c.paged ? s_slot : 0u;
			dp.pos_base            = c.paged ? s_pos0 : 20u;
			dp.max_blocks_per_slot = pool.max_blocks;
			dp.kv_type             = kv_type;
			dp.row_bytes           = row_bytes;
			dp.is_batched          = c.batched ? 1u : 0u;
			dp.is_paged            = c.paged ? 1u : 0u;
			dp.n_splits            = n_splits;
			dp.q_stride            = dq;
			dp.q_pe_off            = nope;
			dp.scale               = scale;
			MlaDecodeReduceParams rp{};
			rp.n_items  = n;
			rp.n_heads  = H;
			rp.kv_lora  = c.kvl;
			rp.n_splits = n_splits;
			rp.kv_type  = kv_type;
			CHECK(run_gpu(g, [&](id<MTLComputeCommandEncoder> enc) {
				[enc setComputePipelineState:p1.get()];
				[enc setBuffer:bqa.get() offset:0 atIndex:0];
				[enc setBuffer:bq.get() offset:0 atIndex:1];
				[enc setBuffer:bpool.get() offset:0 atIndex:2];
				[enc setBuffer:bbt.get() offset:0 atIndex:3];
				[enc setBytes:b_slots length:sizeof(b_slots) atIndex:4];
				[enc setBytes:b_pos length:sizeof(b_pos) atIndex:5];
				[enc setBuffer:bo_part.get() offset:0 atIndex:6];
				[enc setBuffer:bml.get() offset:0 atIndex:7];
				[enc setBytes:&dp length:sizeof(dp) atIndex:8];
				[enc setThreadgroupMemoryLength:align16(4u * static_cast<size_t>(c.kvl) * 4u) atIndex:0];
				[enc dispatchThreadgroups:MTLSizeMake(H, n, n_splits) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
				[enc setComputePipelineState:p2.get()];
				[enc setBuffer:bo_part.get() offset:0 atIndex:0];
				[enc setBuffer:bml.get() offset:0 atIndex:1];
				[enc setBuffer:bo.get() offset:0 atIndex:2];
				[enc setBytes:&rp length:sizeof(rp) atIndex:3];
				[enc dispatchThreadgroups:MTLSizeMake(H, n, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
				return 0;
			}), "decode kernels run");
			const std::vector<float> got = bo.read<float>(ref.size());
			double worst = 0.0, scale_ref = 1e-6;
			for (size_t i = 0u; i < ref.size(); i++) {
				scale_ref = std::max(scale_ref, std::fabs(ref[i]));
				worst = std::max(worst, std::fabs(ref[i] - got[i]));
			}
			if (!(worst <= 5e-5 * scale_ref)) {
				std::fprintf(stderr, "[FAIL] mla_decode_splitk '%s' (%u splits): o_lat diff %.3e (scale %.3f)\n", c.name,
					     n_splits, worst, scale_ref);
				g_fails++;
				return;
			}
		}
	}
	std::printf("  [PASS] mla_decode_splitk_p1 / p2 (F16 / Q8_0 / Q4_0 / contiguous, RoPE and NoPE, single-slot, batched, 1-5 splits)\n");
}

/* ------------------------------------------------------------------------ */
/* mla_decompress_kv + mla_prefill_flash                                    */
/* ------------------------------------------------------------------------ */

size_t flash_tg_bytes(uint32_t dq, uint32_t dv)
{
	const size_t dqp = (dq + 7u) & ~7u, dvp = (dv + 7u) & ~7u, dmax = std::max(dqp, dvp);
	size_t b = 0u;
	b += 32u * (dqp + 8u) * 2u;
	b += 16u * (dmax + 8u) * 2u;
	b += 32u * 16u * 4u;
	b += 32u * 16u * 2u;
	b += 4u * 64u * 4u;
	b += 3u * 32u * 4u;
	return align16(b);
}

void test_prefill_flash(const Gpu &g)
{
	Pso pd(g, "mla_decompress_kv"), pf(g, "mla_prefill_flash");
	CHECK(pd.valid() && pf.valid(), "mla_decompress_kv / mla_prefill_flash exist");
	struct Case {
		const char *name;
		KvCacheType type;
		uint32_t    H, nope, rope, v, kvl, n, pos0;
	};
	const Case cases[] = {
		{"RoPE, one-shot (n=37)", KvCacheType::F16, 4u, 16u, 8u, 16u, 32u, 37u, 0u},
		{"RoPE, chunk over a prefix (n=21, pos0=13)", KvCacheType::F16, 3u, 16u, 8u, 24u, 32u, 21u, 13u},
		{"NoPE, v > qk (n=9, pos0=40)", KvCacheType::F16, 2u, 16u, 0u, 24u, 40u, 9u, 40u},
		{"Q8_0 latent, qk 48 / v 32 (n=33, pos0=31)", KvCacheType::Q8_0, 4u, 16u, 32u, 32u, 32u, 33u, 31u},
		{"DeepSeek geometry nope 128 / rope 64 / v 128 (n=17)", KvCacheType::F16, 2u, 128u, 64u, 128u, 96u, 17u, 3u},
		{"GLM geometry qk 256 / v 256 (n=10)", KvCacheType::F16, 2u, 192u, 64u, 256u, 64u, 10u, 6u},
		{"single query (n=1, pos0=70)", KvCacheType::F16, 4u, 16u, 8u, 16u, 32u, 1u, 70u},
		{"BF16 latent, qk 48 / v 32 (n=20, pos0=15)", KvCacheType::BF16, 4u, 16u, 32u, 32u, 32u, 20u, 15u},
		{"F8_E4M3 latent, qk 48 / v 32 (n=20, pos0=15)", KvCacheType::F8_E4M3, 4u, 16u, 32u, 32u, 32u, 20u, 15u},
		{"TQ4 latent, qk 48 / v 32 (n=33, pos0=31)", KvCacheType::TQ4, 4u, 16u, 32u, 32u, 64u, 33u, 31u},
		{"TQ3 latent, qk 48 / v 32 (n=33, pos0=31)", KvCacheType::TQ3, 4u, 16u, 32u, 32u, 64u, 33u, 31u},
	};
	for (const Case &c : cases) {
		const uint32_t total = c.pos0 + c.n, row = c.kvl + c.rope, dq = c.nope + c.rope, ncols = c.H * (c.nope + c.v);
		HostPool pool = build_pool(c.type, row, {total}, 4242u + c.kvl, 1.0f);
		std::mt19937 rng(777u + c.n);
		const std::vector<float> w = rand_half_vec(rng, static_cast<size_t>(ncols) * c.kvl, 1.0f / std::sqrt(static_cast<float>(c.kvl)));
		const std::vector<float> q = rand_vec(rng, static_cast<size_t>(c.n) * c.H * dq, 1.5f);
		MlaParams mp;
		mp.kv_lora_rank     = c.kvl;
		mp.qk_nope_head_dim = c.nope;
		mp.qk_rope_head_dim = c.rope;
		mp.v_head_dim       = c.v;
		mp.mla_use_nope     = (c.rope == 0u);
		mp.attn_scale       = 1.0f / std::sqrt(static_cast<float>(dq));
		/* host reference over the dequantized latent rows with the (half-exact) kv_b cache */
		std::vector<float> w_uk(static_cast<size_t>(c.H) * c.nope * c.kvl), w_uv(static_cast<size_t>(c.H) * c.v * c.kvl);
		for (uint32_t h = 0u; h < c.H; h++) {
			const float *src = w.data() + static_cast<size_t>(h) * (c.nope + c.v) * c.kvl;
			std::memcpy(w_uk.data() + static_cast<size_t>(h) * c.nope * c.kvl, src, sizeof(float) * c.nope * c.kvl);
			std::memcpy(w_uv.data() + static_cast<size_t>(h) * c.v * c.kvl, src + static_cast<size_t>(c.nope) * c.kvl,
				    sizeof(float) * c.v * c.kvl);
		}
		std::vector<float> ref(static_cast<size_t>(c.n) * c.H * c.v, 0.0f);
		mla_attention_decompressed_ref(mp, c.H, q.data(), pool.deq[0].data(), w_uk.data(), w_uv.data(), c.pos0, c.n,
					       ref.data());

		Buf bpool = upload_vec(g, pool.bytes), bbt = upload_vec(g, pool.bt), bw = upload_vec(g, to_half(w)), bq = upload_vec(g, q);
		Buf bkvb = alloc_buf(g, static_cast<size_t>(total) * ncols * 2u), bout = alloc_buf(g, ref.size() * 4u);
		MlaDecompressParams dp{};
		dp.total               = total;
		dp.kv_lora             = c.kvl;
		dp.out_cols            = ncols;
		dp.slot_id             = 0u;
		dp.max_blocks_per_slot = pool.max_blocks;
		dp.kv_type             = static_cast<uint32_t>(c.type);
		dp.row_bytes           = pool.row_bytes;
		dp.is_paged            = 1u;
		MlaFlashParams fp{};
		fp.n_tokens            = c.n;
		fp.n_heads             = c.H;
		fp.qk_nope             = c.nope;
		fp.rope_dim            = c.rope;
		fp.v_head              = c.v;
		fp.kv_lora             = c.kvl;
		fp.pos_base            = c.pos0;
		fp.slot_id             = 0u;
		fp.max_blocks_per_slot = pool.max_blocks;
		fp.kv_type             = static_cast<uint32_t>(c.type);
		fp.row_bytes           = pool.row_bytes;
		fp.is_paged            = 1u;
		fp.scale               = mp.attn_scale;
		CHECK(flash_tg_bytes(dq, c.v) <= [g.dev maxThreadgroupMemoryLength], "flash threadgroup memory fits");
		CHECK(run_gpu(g, [&](id<MTLComputeCommandEncoder> enc) {
			[enc setComputePipelineState:pd.get()];
			[enc setBuffer:bpool.get() offset:0 atIndex:0];
			[enc setBuffer:bw.get() offset:0 atIndex:1];
			[enc setBuffer:bkvb.get() offset:0 atIndex:2];
			[enc setBuffer:bbt.get() offset:0 atIndex:3];
			[enc setBytes:&dp length:sizeof(dp) atIndex:4];
			[enc dispatchThreadgroups:MTLSizeMake((ncols + 63u) / 64u, (total + 31u) / 32u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
			[enc setComputePipelineState:pf.get()];
			[enc setBuffer:bq.get() offset:0 atIndex:0];
			[enc setBuffer:bkvb.get() offset:0 atIndex:1];
			[enc setBuffer:bpool.get() offset:0 atIndex:2];
			[enc setBuffer:bbt.get() offset:0 atIndex:3];
			[enc setBuffer:bout.get() offset:0 atIndex:4];
			[enc setBytes:&fp length:sizeof(fp) atIndex:5];
			[enc setThreadgroupMemoryLength:flash_tg_bytes(dq, c.v) atIndex:0];
			[enc dispatchThreadgroups:MTLSizeMake(c.H, (c.n + 31u) / 32u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
			return 0;
		}), "decompress + flash kernels run");

		/* decompressed K / V against the exact double product */
		const std::vector<uint16_t> kvb = bkvb.read<uint16_t>(static_cast<size_t>(total) * ncols);
		double kv_bad = 0.0;
		/* A-operand FP16 rounding: exact for an F16 cache, up to 2^-11 per element for a quantized one */
		const double a_round = (c.type == KvCacheType::F16) ? 0.0 : 4.9e-4;
		for (uint32_t s = 0u; s < total; s += 3u) {
			for (uint32_t col = 0u; col < ncols; col++) {
				double acc = 0.0, abs_sum = 0.0;
				for (uint32_t j = 0u; j < c.kvl; j++) {
					const double term = static_cast<double>(w[static_cast<size_t>(col) * c.kvl + j]) * pool.row(0u, s)[j];
					acc += term;
					abs_sum += std::fabs(term);
				}
				const double got = f16_to_f32(kvb[static_cast<size_t>(s) * ncols + col]);
				kv_bad = std::max(kv_bad, std::fabs(got - acc) - 6e-4 * std::fabs(acc) - a_round * abs_sum);
			}
		}
		if (kv_bad > 1e-5) {
			std::fprintf(stderr, "[FAIL] mla_decompress_kv '%s': K/V off by %.3e beyond FP16 rounding\n", c.name, kv_bad);
			g_fails++;
			return;
		}
		const std::vector<float> got = bout.read<float>(ref.size());
		double worst = 0.0;
		const double scale_ref = std::max(1e-3, max_abs(ref));
		for (size_t i = 0u; i < ref.size(); i++)
			worst = std::max(worst, static_cast<double>(std::fabs(got[i] - ref[i])));
		if (!(worst <= 4e-3 * scale_ref)) {
			std::fprintf(stderr, "[FAIL] mla_prefill_flash '%s': output diff %.3e (scale %.3f)\n", c.name, worst, scale_ref);
			g_fails++;
			return;
		}
	}
	std::printf("  [PASS] mla_decompress_kv + mla_prefill_flash (qk_dim != v_dim, chunked over a cached prefix, F16 / Q8_0 latent)\n");
}

/* ------------------------------------------------------------------------ */
/* moe_router_noaux_tc / swiglu_limit / mla_moe_gate_up_limit               */
/* ------------------------------------------------------------------------ */

void test_router_kernel(const Gpu &g)
{
	Pso pso(g, "moe_router_noaux_tc");
	CHECK(pso.valid(), "moe_router_noaux_tc exists");
	struct Case {
		const char *name;
		uint32_t    E, K, G, TG;
		bool        norm;
		float       scale;
		bool        sigmoid, bias;
	};
	const Case cases[] = {
		{"8 experts, 4 groups, noaux_tc", 8u, 2u, 4u, 2u, true, 1.7f, true, true},
		{"64 experts, 8 groups, noaux_tc", 64u, 6u, 8u, 4u, true, 2.5f, true, true},
		{"256 experts (DeepSeek-V3), noaux_tc", 256u, 8u, 8u, 4u, true, 2.5f, true, true},
		{"288 experts, ungrouped, no norm", 288u, 8u, 1u, 1u, false, 1.0f, true, true},
		{"384 experts (Kimi-K2), ungrouped", 384u, 8u, 1u, 1u, true, 2.827f, true, true},
		{"16 experts, 4 groups, no bias", 16u, 4u, 4u, 2u, true, 1.0f, true, false},
		{"64 experts, 8 groups, softmax group-limited", 64u, 6u, 8u, 3u, false, 1.0f, false, false},
		{"32 experts, softmax norm", 32u, 4u, 1u, 1u, true, 1.5f, false, false},
		{"6 experts, top-4 of 2 groups of 3 (unfillable pick)", 6u, 4u, 2u, 1u, true, 1.0f, true, true},
	};
	const uint32_t n = 12u;
	for (const Case &c : cases) {
		std::mt19937 rng(c.E * 7u + c.K);
		const std::vector<float> logits = rand_vec(rng, static_cast<size_t>(n) * c.E, 3.0f);
		const std::vector<float> bias = rand_vec(rng, c.E, 0.4f);
		Buf bl = upload_vec(g, logits), bb = upload_vec(g, bias);
		Buf bids = alloc_buf(g, static_cast<size_t>(n) * c.K * 4u, 0x7Fu), bw = alloc_buf(g, static_cast<size_t>(n) * c.K * 4u, 0x7Fu);
		MlaRouterParams rp{};
		rp.n_tokens     = n;
		rp.n_experts    = c.E;
		rp.top_k        = c.K;
		rp.n_group      = c.G;
		rp.topk_group   = c.TG;
		rp.norm_topk    = c.norm ? 1u : 0u;
		rp.sigmoid      = c.sigmoid ? 1u : 0u;
		rp.has_bias     = c.bias ? 1u : 0u;
		rp.routed_scale = c.scale;
		CHECK(run_gpu(g, [&](id<MTLComputeCommandEncoder> enc) {
			[enc setComputePipelineState:pso.get()];
			[enc setBuffer:bl.get() offset:0 atIndex:0];
			[enc setBuffer:bb.get() offset:0 atIndex:1];
			[enc setBuffer:bids.get() offset:0 atIndex:2];
			[enc setBuffer:bw.get() offset:0 atIndex:3];
			[enc setBytes:&rp length:sizeof(rp) atIndex:4];
			[enc setThreadgroupMemoryLength:align16((2u * static_cast<size_t>(c.E) + 2u * std::max(c.G, 1u)) * 4u) atIndex:0];
			[enc dispatchThreadgroups:MTLSizeMake(n, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
			return 0;
		}), "router kernel runs");
		const std::vector<int32_t> ids = bids.read<int32_t>(static_cast<size_t>(n) * c.K);
		const std::vector<float> wts = bw.read<float>(static_cast<size_t>(n) * c.K);
		for (uint32_t t = 0u; t < n; t++) {
			std::vector<int32_t> ref_ids(c.K);
			std::vector<float> ref_w(c.K);
			if (c.sigmoid)
				mla_route_noaux_tc_cpu(logits.data() + static_cast<size_t>(t) * c.E, c.bias ? bias.data() : nullptr, c.E,
						       c.K, c.G, c.TG, c.norm, c.scale, ref_ids.data(), ref_w.data());
			else
				mla_route_softmax_cpu(logits.data() + static_cast<size_t>(t) * c.E, c.E, c.K, c.G, c.TG, c.norm, c.scale,
						      ref_ids.data(), ref_w.data());
			for (uint32_t k = 0u; k < c.K; k++) {
				const int32_t gi = ids[static_cast<size_t>(t) * c.K + k];
				const float gw = wts[static_cast<size_t>(t) * c.K + k];
				if (gi != ref_ids[k] || std::fabs(gw - ref_w[k]) > 2e-5f * std::max(1.0f, std::fabs(ref_w[k]))) {
					std::fprintf(stderr, "[FAIL] moe_router_noaux_tc '%s' token %u slot %u: id %d (want %d), weight %.6f (want %.6f)\n",
						     c.name, t, k, gi, ref_ids[k], static_cast<double>(gw), static_cast<double>(ref_w[k]));
					g_fails++;
					return;
				}
			}
		}
	}
	std::printf("  [PASS] moe_router_noaux_tc (sigmoid + bias + group top-k, softmax group-limited, unfillable slots)\n");
}

void test_swiglu_kernels(const Gpu &g)
{
	Pso ps(g, "swiglu_limit"), pm(g, "mla_moe_gate_up_limit");
	CHECK(ps.valid() && pm.valid(), "swiglu_limit kernels exist");
	std::mt19937 rng(2468u);
	/* elementwise */
	for (float limit : {0.45f, 3.0f}) {
		const uint32_t count = 1000u;
		const std::vector<float> gate = rand_vec(rng, count, 4.0f), up = rand_vec(rng, count, 4.0f);
		Buf bg = upload_vec(g, gate), bu = upload_vec(g, up), bo = alloc_buf(g, count * 4u);
		SwigluLimitParams sp{};
		sp.count = count;
		sp.limit = limit;
		CHECK(run_gpu(g, [&](id<MTLComputeCommandEncoder> enc) {
			[enc setComputePipelineState:ps.get()];
			[enc setBuffer:bg.get() offset:0 atIndex:0];
			[enc setBuffer:bu.get() offset:0 atIndex:1];
			[enc setBuffer:bo.get() offset:0 atIndex:2];
			[enc setBytes:&sp length:sizeof(sp) atIndex:3];
			dispatch_1d(enc, ps, count);
			return 0;
		}), "swiglu_limit runs");
		const std::vector<float> out = bo.read<float>(count);
		uint32_t clamped = 0u;
		for (uint32_t i = 0u; i < count; i++) {
			const float want = mla_swiglu(gate[i], up[i], limit);
			clamped += (gate[i] > limit || std::fabs(up[i]) > limit) ? 1u : 0u;
			CHECK(std::fabs(out[i] - want) <= 2e-6f * std::max(1.0f, std::fabs(want)), "swiglu_limit element matches mla_swiglu");
		}
		CHECK(clamped > count / 10u, "the limit clamps a substantial share of the elements");
	}
	/* routed experts: [n_local][d_ff][d_model] FP16 gate / up with ids in and out of the local range and -1 */
	const uint32_t n = 4u, K = 3u, D = 40u, F = 36u, E = 6u, lo = 2u, hi = 5u; /* local experts 2, 3, 4 */
	const std::vector<float> x = rand_vec(rng, static_cast<size_t>(n) * D, 1.0f);
	const std::vector<float> gw = rand_half_vec(rng, static_cast<size_t>(hi - lo) * F * D, 0.6f);
	const std::vector<float> uw = rand_half_vec(rng, static_cast<size_t>(hi - lo) * F * D, 0.6f);
	std::vector<int32_t> ids(static_cast<size_t>(n) * K);
	for (size_t i = 0u; i < ids.size(); i++)
		ids[i] = (i % 7u == 3u) ? -1 : static_cast<int32_t>((i * 5u + 1u) % E);
	for (float limit : {0.3f, 1.0f}) {
		Buf bx = upload_vec(g, x), bg = upload_vec(g, to_half(gw)), bu = upload_vec(g, to_half(uw)), bi = upload_vec(g, ids);
		Buf bact = alloc_buf(g, static_cast<size_t>(n) * K * F * 4u, 0xFFu);
		MlaMoeLimitParams mp{};
		mp.n_tokens = n;
		mp.top_k    = K;
		mp.d_model  = D;
		mp.d_ff_exp = F;
		mp.exp_start = lo;
		mp.exp_end   = hi;
		mp.limit     = limit;
		CHECK(run_gpu(g, [&](id<MTLComputeCommandEncoder> enc) {
			[enc setComputePipelineState:pm.get()];
			[enc setBuffer:bx.get() offset:0 atIndex:0];
			[enc setBuffer:bg.get() offset:0 atIndex:1];
			[enc setBuffer:bu.get() offset:0 atIndex:2];
			[enc setBuffer:bi.get() offset:0 atIndex:3];
			[enc setBuffer:bact.get() offset:0 atIndex:4];
			[enc setBytes:&mp length:sizeof(mp) atIndex:5];
			[enc dispatchThreadgroups:MTLSizeMake((F + 3u) / 4u, n * K, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
			return 0;
		}), "mla_moe_gate_up_limit runs");
		const std::vector<float> act = bact.read<float>(static_cast<size_t>(n) * K * F);
		for (uint32_t tk = 0u; tk < n * K; tk++) {
			const int32_t e = ids[tk];
			const bool local = e >= static_cast<int32_t>(lo) && e < static_cast<int32_t>(hi);
			for (uint32_t r = 0u; r < F; r++) {
				const float got = act[static_cast<size_t>(tk) * F + r];
				if (!local) {
					uint32_t bits = 0u;
					std::memcpy(&bits, &got, 4u);
					CHECK(bits == 0xFFFFFFFFu, "a slot outside the local expert range is left untouched");
					continue;
				}
				double gv = 0.0, uv = 0.0;
				const size_t base = (static_cast<size_t>(e - lo) * F + r) * D;
				for (uint32_t d = 0u; d < D; d++) {
					gv += static_cast<double>(gw[base + d]) * x[static_cast<size_t>(tk / K) * D + d];
					uv += static_cast<double>(uw[base + d]) * x[static_cast<size_t>(tk / K) * D + d];
				}
				const float want = mla_swiglu(static_cast<float>(gv), static_cast<float>(uv), limit);
				CHECK(std::fabs(got - want) <= 1e-4f * std::max(1.0f, std::fabs(want)), "routed expert activation matches the host");
			}
		}
	}
	std::printf("  [PASS] swiglu_limit + mla_moe_gate_up_limit (clamped SwiGLU, routed expert range filter)\n");
}

#endif /* !CINDER_LIVE_HIP_TEST */
/* ------------------------------------------------------------------------ */
/* Synthetic DeepSeek-MLA checkpoints                                       */
/* (the generator of tests/test_engine_mla.cpp, without its textbook oracle) */
/* ------------------------------------------------------------------------ */

enum class QuantKind { None, Q8_0, Mlx4 };

float bf16_round(float x)
{
	return bf16_to_f32(f32_to_bf16(x));
}

struct TempDir {
	fs::path path;
	explicit TempDir(const std::string &tag)
	{
		path = fs::temp_directory_path() / ("cinder_mla_metal_test_" + tag + "_" + std::to_string(getpid()));
		fs::remove_all(path);
		fs::create_directories(path);
	}
	~TempDir() { fs::remove_all(path); }
};

struct SynthCfg {
	uint32_t D = 64u, H = 4u, nope = 16u, rope = 8u, v = 16u, kvl = 32u, qlora = 32u;
	bool     use_nope   = false; /* NoPE: no positional branch at all */
	bool     interleave = true;
	uint32_t layers = 2u, first_dense = 1u, vocab = 48u;
	uint32_t dense_ff = 64u, n_exp = 8u, top_k = 2u, d_ff_exp = 32u, n_shared = 1u;
	uint32_t n_group = 4u, topk_group = 2u;
	float    routed_scale = 1.7f;
	bool     norm_topk = true, sigmoid = true, bias = true;
	float    swiglu_limit = 0.0f;
	bool     mtp  = true;
	bool     tied = false;
	float    yarn_factor = 1.0f, yarn_mscale = 1.0f;
	uint32_t yarn_orig = 16u;
	float    yarn_mscale_rope = 0.0f; /* YaRN "mscale" of the RoPE magnitude; 0: equals mscale_all_dim */
	float    rms_eps = 1e-5f, rope_theta = 10000.0f;
	std::string hf_model_type = "deepseek_v3";

	uint32_t rope_dim() const { return use_nope ? 0u : rope; }
	uint32_t dq() const { return nope + rope_dim(); }
	uint32_t d_ff_shared() const { return d_ff_exp * n_shared; }
	uint32_t row_elems() const { return kvl + rope_dim(); }
	float    rope_mscale() const { return yarn_mscale_rope > 0.0f ? yarn_mscale_rope : yarn_mscale; }
};

/* A weight matrix [rows][cols]: `w` holds exactly what the loader reconstructs. */
struct Mat {
	uint32_t rows = 0u, cols = 0u;
	std::vector<float> w;
	QuantKind kind = QuantKind::None;
	std::vector<uint8_t>  q8;           /* Q8_0 blocks, row-major */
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
			x = u(rng);
		return m;
	}
	std::uniform_int_distribution<int> c8(-127, 127), c4(0, 15);
	const uint32_t groups = cols / 32u;
	if (kind == QuantKind::Mlx4) {
		m.mlx_w.assign(static_cast<size_t>(rows) * (cols / 8u), 0u);
		m.mlx_s.resize(static_cast<size_t>(rows) * groups);
		m.mlx_b.resize(static_cast<size_t>(rows) * groups);
	}
	for (uint32_t r = 0u; r < rows; r++) {
		for (uint32_t g = 0u; g < groups; g++) {
			const float j = jit(rng);
			if (kind == QuantKind::Q8_0) {
				const uint16_t dh = f32_to_f16(amp * j / 127.0f);
				const float d = f16_to_f32(dh);
				m.q8.push_back(static_cast<uint8_t>(dh & 0xFFu));
				m.q8.push_back(static_cast<uint8_t>(dh >> 8));
				for (uint32_t i = 0u; i < 32u; i++) {
					const int q = c8(rng);
					m.q8.push_back(static_cast<uint8_t>(static_cast<int8_t>(q)));
					m.w[static_cast<size_t>(r) * cols + g * 32u + i] = d * static_cast<float>(q);
				}
			} else {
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
	}
	return m;
}

std::vector<float> norm_vec(std::mt19937 &rng, size_t n)
{
	std::uniform_real_distribution<float> u(-0.25f, 0.25f);
	std::vector<float> v(n);
	for (float &x : v)
		x = bf16_round(1.0f + u(rng));
	return v;
}

struct SynthLayer {
	std::vector<float> attn_norm, ffn_norm, q_a_norm, kv_a_norm;
	Mat q_a, q_b, q, kv_a, kv_b, o;
	bool moe = false;
	Mat gate, up, down;                          /* dense FFN */
	Mat router;                                  /* [E][D], never quantized */
	std::vector<float> router_bias;
	std::vector<Mat> exp_gate, exp_up, exp_down; /* per expert [Fe][D], [Fe][D], [D][Fe] */
	Mat sh_gate, sh_up, sh_down;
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

SynthLayer gen_layer(const SynthCfg &c, std::mt19937 &rng, QuantKind qk, bool moe)
{
	SynthLayer L;
	auto amp = [](uint32_t in) { return 1.7f / std::sqrt(static_cast<float>(in)); };
	L.attn_norm = norm_vec(rng, c.D);
	L.ffn_norm  = norm_vec(rng, c.D);
	if (c.qlora > 0u) {
		L.q_a      = gen_mat(rng, c.qlora, c.D, amp(c.D), qk);
		L.q_a_norm = norm_vec(rng, c.qlora);
		L.q_b      = gen_mat(rng, c.H * c.dq(), c.qlora, amp(c.qlora), qk);
	} else {
		L.q = gen_mat(rng, c.H * c.dq(), c.D, amp(c.D), qk);
	}
	L.kv_a      = gen_mat(rng, c.row_elems(), c.D, amp(c.D), qk);
	L.kv_a_norm = norm_vec(rng, c.kvl);
	L.kv_b      = gen_mat(rng, c.H * (c.nope + c.v), c.kvl, amp(c.kvl), qk);
	L.o         = gen_mat(rng, c.D, c.H * c.v, amp(c.H * c.v), qk);
	L.moe       = moe;
	if (!moe) {
		L.gate = gen_mat(rng, c.dense_ff, c.D, amp(c.D), qk);
		L.up   = gen_mat(rng, c.dense_ff, c.D, amp(c.D), qk);
		L.down = gen_mat(rng, c.D, c.dense_ff, amp(c.dense_ff), qk);
		return L;
	}
	L.router = gen_mat(rng, c.n_exp, c.D, 3.0f / std::sqrt(static_cast<float>(c.D)), QuantKind::None);
	for (float &x : L.router.w)
		x = bf16_round(x);
	std::uniform_real_distribution<float> ub(-0.4f, 0.4f);
	L.router_bias.resize(c.n_exp);
	for (float &x : L.router_bias)
		x = bf16_round(ub(rng));
	for (uint32_t e = 0u; e < c.n_exp; e++) {
		L.exp_gate.push_back(gen_mat(rng, c.d_ff_exp, c.D, amp(c.D), qk));
		L.exp_up.push_back(gen_mat(rng, c.d_ff_exp, c.D, amp(c.D), qk));
		L.exp_down.push_back(gen_mat(rng, c.D, c.d_ff_exp, amp(c.d_ff_exp), qk));
	}
	L.sh_gate = gen_mat(rng, c.d_ff_shared(), c.D, amp(c.D), qk);
	L.sh_up   = gen_mat(rng, c.d_ff_shared(), c.D, amp(c.D), qk);
	L.sh_down = gen_mat(rng, c.D, c.d_ff_shared(), amp(c.d_ff_shared()), qk);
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
		m.layers.push_back(gen_layer(c, rng, qk, l >= c.first_dense));
	if (c.mtp) {
		m.mtp       = gen_layer(c, rng, qk, true);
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

/* ---- GGUF writer ---------------------------------------------------------- */

class GgufWriter {
public:
	void u32(const std::string &k, uint32_t v) { scalar(k, 4u, &v, 4u); }
	void f32(const std::string &k, float v) { scalar(k, 6u, &v, 4u); }
	void boolean(const std::string &k, bool v)
	{
		const uint8_t b = v ? 1u : 0u;
		scalar(k, 7u, &b, 1u);
	}
	void str(const std::string &k, const std::string &s)
	{
		Kv e{k, 8u, {}};
		app64(e.raw, s.size());
		e.raw.insert(e.raw.end(), s.begin(), s.end());
		kvs_.push_back(std::move(e));
	}
	void str_arr(const std::string &k, const std::vector<std::string> &v)
	{
		Kv e{k, 9u, {}};
		app32(e.raw, 8u);
		app64(e.raw, v.size());
		for (const auto &s : v) {
			app64(e.raw, s.size());
			e.raw.insert(e.raw.end(), s.begin(), s.end());
		}
		kvs_.push_back(std::move(e));
	}
	void tensor(const std::string &name, std::vector<uint64_t> dims, uint32_t type, std::vector<uint8_t> bytes)
	{
		tensors_.push_back({name, std::move(dims), type, std::move(bytes)});
	}
	bool write(const std::string &path) const
	{
		std::vector<uint8_t> h{'G', 'G', 'U', 'F'};
		app32(h, 3u);
		app64(h, tensors_.size());
		app64(h, kvs_.size());
		for (const auto &kv : kvs_) {
			app64(h, kv.key.size());
			h.insert(h.end(), kv.key.begin(), kv.key.end());
			app32(h, kv.type);
			h.insert(h.end(), kv.raw.begin(), kv.raw.end());
		}
		uint64_t off = 0u;
		for (const auto &t : tensors_) {
			app64(h, t.name.size());
			h.insert(h.end(), t.name.begin(), t.name.end());
			app32(h, static_cast<uint32_t>(t.dims.size()));
			for (uint64_t d : t.dims)
				app64(h, d);
			app32(h, t.type);
			app64(h, off);
			off = (off + t.bytes.size() + 31u) & ~uint64_t(31u);
		}
		while (h.size() % 32u)
			h.push_back(0u);
		std::ofstream f(path, std::ios::binary);
		f.write(reinterpret_cast<const char *>(h.data()), static_cast<std::streamsize>(h.size()));
		for (const auto &t : tensors_) {
			f.write(reinterpret_cast<const char *>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
			const size_t pad = ((t.bytes.size() + 31u) & ~size_t(31u)) - t.bytes.size();
			const uint8_t z[32]{};
			f.write(reinterpret_cast<const char *>(z), static_cast<std::streamsize>(pad));
		}
		return f.good();
	}

private:
	struct Kv {
		std::string key;
		uint32_t type;
		std::vector<uint8_t> raw;
	};
	struct T {
		std::string name;
		std::vector<uint64_t> dims;
		uint32_t type;
		std::vector<uint8_t> bytes;
	};
	static void app32(std::vector<uint8_t> &b, uint32_t v)
	{
		const uint8_t *p = reinterpret_cast<const uint8_t *>(&v);
		b.insert(b.end(), p, p + 4);
	}
	static void app64(std::vector<uint8_t> &b, uint64_t v)
	{
		const uint8_t *p = reinterpret_cast<const uint8_t *>(&v);
		b.insert(b.end(), p, p + 8);
	}
	void scalar(const std::string &k, uint32_t type, const void *v, size_t n)
	{
		Kv e{k, type, std::vector<uint8_t>(n)};
		std::memcpy(e.raw.data(), v, n);
		kvs_.push_back(std::move(e));
	}
	std::vector<Kv> kvs_;
	std::vector<T> tensors_;
};

constexpr uint32_t kGgmlF32 = 0u, kGgmlQ8_0 = 8u;

void gguf_mat(GgufWriter &w, const std::string &name, const Mat &m)
{
	if (m.kind == QuantKind::Q8_0)
		w.tensor(name, {m.cols, m.rows}, kGgmlQ8_0, m.q8);
	else
		w.tensor(name, {m.cols, m.rows}, kGgmlF32, f32_bytes(m.w));
}

void gguf_vec(GgufWriter &w, const std::string &name, const std::vector<float> &v)
{
	w.tensor(name, {v.size()}, kGgmlF32, f32_bytes(v));
}

void gguf_experts(GgufWriter &w, const std::string &name, const std::vector<Mat> &es)
{
	std::vector<uint8_t> bytes;
	for (const Mat &m : es) {
		const std::vector<uint8_t> b = (m.kind == QuantKind::Q8_0) ? m.q8 : f32_bytes(m.w);
		bytes.insert(bytes.end(), b.begin(), b.end());
	}
	const uint32_t type = (es[0].kind == QuantKind::Q8_0) ? kGgmlQ8_0 : kGgmlF32;
	w.tensor(name, {es[0].cols, es[0].rows, es.size()}, type, std::move(bytes));
}

void gguf_layer(GgufWriter &w, const SynthCfg &c, const SynthLayer &L, const std::string &b, bool split_kv_b)
{
	gguf_vec(w, b + "attn_norm.weight", L.attn_norm);
	if (c.qlora > 0u) {
		gguf_mat(w, b + "attn_q_a.weight", L.q_a);
		gguf_vec(w, b + "attn_q_a_norm.weight", L.q_a_norm);
		gguf_mat(w, b + "attn_q_b.weight", L.q_b);
	} else {
		gguf_mat(w, b + "attn_q.weight", L.q);
	}
	gguf_mat(w, b + "attn_kv_a_mqa.weight", L.kv_a);
	gguf_vec(w, b + "attn_kv_a_norm.weight", L.kv_a_norm);
	if (split_kv_b) {
		/* attn_k_b is [H][kv_lora][nope] (the transpose of W_UK), attn_v_b is [H][v][kv_lora] (W_UV). */
		std::vector<float> kb(static_cast<size_t>(c.H) * c.kvl * c.nope), vb(static_cast<size_t>(c.H) * c.v * c.kvl);
		for (uint32_t h = 0u; h < c.H; h++) {
			for (uint32_t i = 0u; i < c.nope; i++)
				for (uint32_t j = 0u; j < c.kvl; j++)
					kb[(static_cast<size_t>(h) * c.kvl + j) * c.nope + i] =
						L.kv_b.w[(static_cast<size_t>(h) * (c.nope + c.v) + i) * c.kvl + j];
			for (uint32_t i = 0u; i < c.v; i++)
				for (uint32_t j = 0u; j < c.kvl; j++)
					vb[(static_cast<size_t>(h) * c.v + i) * c.kvl + j] =
						L.kv_b.w[(static_cast<size_t>(h) * (c.nope + c.v) + c.nope + i) * c.kvl + j];
		}
		w.tensor(b + "attn_k_b.weight", {c.nope, c.kvl, c.H}, kGgmlF32, f32_bytes(kb));
		w.tensor(b + "attn_v_b.weight", {c.kvl, c.v, c.H}, kGgmlF32, f32_bytes(vb));
	} else {
		gguf_mat(w, b + "attn_kv_b.weight", L.kv_b);
	}
	gguf_mat(w, b + "attn_output.weight", L.o);
	gguf_vec(w, b + "ffn_norm.weight", L.ffn_norm);
	if (!L.moe) {
		gguf_mat(w, b + "ffn_gate.weight", L.gate);
		gguf_mat(w, b + "ffn_up.weight", L.up);
		gguf_mat(w, b + "ffn_down.weight", L.down);
		return;
	}
	gguf_mat(w, b + "ffn_gate_inp.weight", L.router);
	if (c.bias)
		gguf_vec(w, b + "exp_probs_b.bias", L.router_bias);
	gguf_experts(w, b + "ffn_gate_exps.weight", L.exp_gate);
	gguf_experts(w, b + "ffn_up_exps.weight", L.exp_up);
	gguf_experts(w, b + "ffn_down_exps.weight", L.exp_down);
	gguf_mat(w, b + "ffn_gate_shexp.weight", L.sh_gate);
	gguf_mat(w, b + "ffn_up_shexp.weight", L.sh_up);
	gguf_mat(w, b + "ffn_down_shexp.weight", L.sh_down);
}

bool write_gguf(const SynthModel &m, const std::string &path, bool split_kv_b, bool mtp_only = false)
{
	const SynthCfg &c = m.c;
	GgufWriter w;
	const std::string a = "deepseek2.";
	w.str("general.architecture", "deepseek2");
	w.u32(a + "block_count", c.layers + (c.mtp ? 1u : 0u));
	w.u32(a + "context_length", 1024u);
	w.u32(a + "embedding_length", c.D);
	w.u32(a + "feed_forward_length", c.dense_ff);
	w.u32(a + "attention.head_count", c.H);
	w.u32(a + "attention.head_count_kv", 1u);
	w.f32(a + "attention.layer_norm_rms_epsilon", c.rms_eps);
	w.f32(a + "rope.freq_base", c.rope_theta);
	w.u32(a + "leading_dense_block_count", c.first_dense);
	if (c.qlora > 0u)
		w.u32(a + "attention.q_lora_rank", c.qlora);
	w.u32(a + "attention.kv_lora_rank", c.kvl);
	w.u32(a + "attention.key_length", c.kvl + c.rope_dim());
	w.u32(a + "attention.value_length", c.kvl);
	w.u32(a + "attention.key_length_mla", c.dq());
	w.u32(a + "attention.value_length_mla", c.v);
	w.u32(a + "rope.dimension_count", c.rope_dim());
	w.u32(a + "expert_feed_forward_length", c.d_ff_exp);
	w.u32(a + "expert_count", c.n_exp);
	w.u32(a + "expert_used_count", c.top_k);
	w.u32(a + "expert_shared_count", c.n_shared);
	w.f32(a + "expert_weights_scale", c.routed_scale);
	w.boolean(a + "expert_weights_norm", c.norm_topk);
	w.u32(a + "expert_gating_func", c.sigmoid ? 2u : 1u);
	if (c.n_group > 1u) {
		w.u32(a + "expert_group_count", c.n_group);
		w.u32(a + "expert_group_used_count", c.topk_group);
	}
	if (c.mtp)
		w.u32(a + "nextn_predict_layers", 1u);
	if (c.yarn_factor > 1.0f) {
		w.str(a + "rope.scaling.type", "yarn");
		w.f32(a + "rope.scaling.factor", c.yarn_factor);
		w.u32(a + "rope.scaling.original_context_length", c.yarn_orig);
		w.f32(a + "rope.scaling.yarn_log_multiplier", 0.1f * c.yarn_mscale);
	}

	/* Placeholder pieces: the engine tests feed token ids and never detokenize. */
	{
		std::vector<std::string> vocab;
		for (uint32_t i = 0u; i < c.vocab; i++)
			vocab.push_back("t" + std::to_string(i));
		w.str("tokenizer.ggml.model", "gpt2");
		w.str_arr("tokenizer.ggml.tokens", vocab);
	}

	gguf_mat(w, "token_embd.weight", m.embed);
	gguf_vec(w, "output_norm.weight", m.out_norm);
	if (!c.tied)
		gguf_mat(w, "output.weight", m.lm_head);
	for (uint32_t l = 0u; !mtp_only && l < c.layers; l++)
		gguf_layer(w, c, m.layers[l], "blk." + std::to_string(l) + ".", split_kv_b);
	if (c.mtp) {
		const std::string b = "blk." + std::to_string(c.layers) + ".";
		gguf_layer(w, c, m.mtp, b, split_kv_b);
		gguf_mat(w, b + "nextn.eh_proj.weight", m.eh);
		gguf_vec(w, b + "nextn.enorm.weight", m.enorm);
		gguf_vec(w, b + "nextn.hnorm.weight", m.hnorm);
		gguf_vec(w, b + "nextn.shared_head_norm.weight", m.head_norm);
	}
	return w.write(path);
}

/* ---- HF / MLX safetensors writer ---------------------------------------------- */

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

void sf_vec(std::vector<SfTensor> &ts, const std::string &name, const std::vector<float> &v)
{
	SfTensor t;
	t.name = name;
	t.dtype = "BF16"; /* every small tensor is generated bf16-representable */
	t.shape = {v.size()};
	t.bytes.resize(v.size() * 2u);
	for (size_t i = 0u; i < v.size(); i++) {
		const uint16_t h = f32_to_bf16(v[i]);
		std::memcpy(t.bytes.data() + i * 2u, &h, 2u);
	}
	ts.push_back(std::move(t));
}

void sf_mat(std::vector<SfTensor> &ts, const std::string &stem, const Mat &m)
{
	SfTensor w;
	w.name = stem + ".weight";
	if (m.kind == QuantKind::Mlx4) {
		w.dtype = "U32";
		w.shape = {m.rows, m.cols / 8u};
		w.bytes.resize(m.mlx_w.size() * 4u);
		std::memcpy(w.bytes.data(), m.mlx_w.data(), w.bytes.size());
		ts.push_back(std::move(w));
		for (int which = 0; which < 2; which++) {
			const std::vector<uint16_t> &src = which == 0 ? m.mlx_s : m.mlx_b;
			SfTensor t;
			t.name = stem + (which == 0 ? ".scales" : ".biases");
			t.dtype = "BF16";
			t.shape = {m.rows, m.cols / 32u};
			t.bytes.resize(src.size() * 2u);
			std::memcpy(t.bytes.data(), src.data(), t.bytes.size());
			ts.push_back(std::move(t));
		}
		return;
	}
	w.dtype = "F32";
	w.shape = {m.rows, m.cols};
	w.bytes = f32_bytes(m.w);
	ts.push_back(std::move(w));
}

void sf_layer(std::vector<SfTensor> &ts, const SynthCfg &c, const SynthLayer &L, const std::string &p)
{
	sf_vec(ts, p + "input_layernorm.weight", L.attn_norm);
	if (c.qlora > 0u) {
		sf_mat(ts, p + "self_attn.q_a_proj", L.q_a);
		sf_vec(ts, p + "self_attn.q_a_layernorm.weight", L.q_a_norm);
		sf_mat(ts, p + "self_attn.q_b_proj", L.q_b);
	} else {
		sf_mat(ts, p + "self_attn.q_proj", L.q);
	}
	sf_mat(ts, p + "self_attn.kv_a_proj_with_mqa", L.kv_a);
	sf_vec(ts, p + "self_attn.kv_a_layernorm.weight", L.kv_a_norm);
	sf_mat(ts, p + "self_attn.kv_b_proj", L.kv_b);
	sf_mat(ts, p + "self_attn.o_proj", L.o);
	sf_vec(ts, p + "post_attention_layernorm.weight", L.ffn_norm);
	if (!L.moe) {
		sf_mat(ts, p + "mlp.gate_proj", L.gate);
		sf_mat(ts, p + "mlp.up_proj", L.up);
		sf_mat(ts, p + "mlp.down_proj", L.down);
		return;
	}
	sf_mat(ts, p + "mlp.gate", L.router);
	if (c.bias)
		sf_vec(ts, p + "mlp.gate.e_score_correction_bias", L.router_bias);
	for (uint32_t e = 0u; e < c.n_exp; e++) {
		const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
		sf_mat(ts, ep + "gate_proj", L.exp_gate[e]);
		sf_mat(ts, ep + "up_proj", L.exp_up[e]);
		sf_mat(ts, ep + "down_proj", L.exp_down[e]);
	}
	sf_mat(ts, p + "mlp.shared_experts.gate_proj", L.sh_gate);
	sf_mat(ts, p + "mlp.shared_experts.up_proj", L.sh_up);
	sf_mat(ts, p + "mlp.shared_experts.down_proj", L.sh_down);
}

JsonValue hf_config_json(const SynthCfg &c, QuantKind qk)
{
	JsonValue j = JsonValue::make_object();
	j["model_type"] = c.hf_model_type;
	j["vocab_size"] = static_cast<int64_t>(c.vocab);
	j["hidden_size"] = static_cast<int64_t>(c.D);
	j["intermediate_size"] = static_cast<int64_t>(c.dense_ff);
	j["moe_intermediate_size"] = static_cast<int64_t>(c.d_ff_exp);
	j["num_hidden_layers"] = static_cast<int64_t>(c.layers);
	j["num_attention_heads"] = static_cast<int64_t>(c.H);
	j["num_key_value_heads"] = static_cast<int64_t>(c.H);
	j["n_routed_experts"] = static_cast<int64_t>(c.n_exp);
	j["n_shared_experts"] = static_cast<int64_t>(c.n_shared);
	j["num_experts_per_tok"] = static_cast<int64_t>(c.top_k);
	j["first_k_dense_replace"] = static_cast<int64_t>(c.first_dense);
	j["n_group"] = static_cast<int64_t>(c.n_group);
	j["topk_group"] = static_cast<int64_t>(c.topk_group);
	j["routed_scaling_factor"] = static_cast<double>(c.routed_scale);
	j["norm_topk_prob"] = c.norm_topk;
	j["scoring_func"] = c.sigmoid ? "sigmoid" : "softmax";
	j["topk_method"] = c.bias ? "noaux_tc" : "greedy";
	if (c.qlora > 0u)
		j["q_lora_rank"] = static_cast<int64_t>(c.qlora);
	else
		j["q_lora_rank"] = JsonValue(nullptr);
	j["kv_lora_rank"] = static_cast<int64_t>(c.kvl);
	j["qk_nope_head_dim"] = static_cast<int64_t>(c.nope);
	j["qk_rope_head_dim"] = static_cast<int64_t>(c.use_nope ? 0u : c.rope);
	j["v_head_dim"] = static_cast<int64_t>(c.v);
	j["rope_theta"] = static_cast<double>(c.rope_theta);
	j["rope_interleave"] = c.interleave;
	if (c.use_nope)
		j["mla_use_nope"] = true;
	if (c.yarn_factor > 1.0f) {
		JsonValue rs = JsonValue::make_object();
		rs["type"] = "yarn";
		rs["factor"] = static_cast<double>(c.yarn_factor);
		rs["original_max_position_embeddings"] = static_cast<int64_t>(c.yarn_orig);
		rs["beta_fast"] = 32.0;
		rs["beta_slow"] = 1.0;
		rs["mscale"] = static_cast<double>(c.rope_mscale());
		rs["mscale_all_dim"] = static_cast<double>(c.yarn_mscale);
		j["rope_scaling"] = std::move(rs);
	} else {
		j["rope_scaling"] = JsonValue(nullptr);
	}
	if (c.swiglu_limit > 0.0f)
		j["swiglu_limit"] = static_cast<double>(c.swiglu_limit);
	j["rms_norm_eps"] = static_cast<double>(c.rms_eps);
	j["max_position_embeddings"] = 1024;
	j["tie_word_embeddings"] = c.tied;
	j["num_nextn_predict_layers"] = static_cast<int64_t>(c.mtp ? 1 : 0);
	if (qk == QuantKind::Mlx4) {
		JsonValue q = JsonValue::make_object();
		q["bits"] = 4;
		q["group_size"] = 32;
		j["quantization"] = std::move(q);
	}
	return j;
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

void write_mlx_dir(const SynthModel &m, const fs::path &dir, QuantKind qk, bool mtp_only = false)
{
	const SynthCfg &c = m.c;
	std::vector<SfTensor> ts;
	sf_mat(ts, "model.embed_tokens", m.embed);
	sf_vec(ts, "model.norm.weight", m.out_norm);
	if (!c.tied)
		sf_mat(ts, "lm_head", m.lm_head);
	for (uint32_t l = 0u; !mtp_only && l < c.layers; l++)
		sf_layer(ts, c, m.layers[l], "model.layers." + std::to_string(l) + ".");
	if (c.mtp) {
		const std::string p = "model.layers." + std::to_string(c.layers) + ".";
		sf_layer(ts, c, m.mtp, p);
		sf_mat(ts, p + "eh_proj", m.eh);
		sf_vec(ts, p + "enorm.weight", m.enorm);
		sf_vec(ts, p + "hnorm.weight", m.hnorm);
		sf_vec(ts, p + "shared_head.norm.weight", m.head_norm);
		/* Duplicates of the trunk embedding / head that the loader must ignore. */
		sf_mat(ts, p + "embed_tokens", m.embed);
		sf_mat(ts, p + "shared_head.head", m.lm_head);
	}
	write_safetensors_file(dir / "model.safetensors", ts);
	write_text(dir / "config.json", json_stringify(hf_config_json(c, qk)));
	write_tiny_tokenizer(dir, c.vocab);
}

bool materialize(const SynthModel &m, bool gguf, QuantKind qk, bool split_kv_b, TempDir &td, const std::string &tag,
		 std::string &path, bool mtp_only = false)
{
	if (gguf) {
		path = (td.path / (tag + ".gguf")).string();
		if (write_gguf(m, path, split_kv_b, mtp_only))
			return true;
		std::fprintf(stderr, "[FAIL] cannot write synthetic GGUF '%s'\n", tag.c_str());
		g_fails++;
		return false;
	}
	const fs::path dir = td.path / tag;
	fs::create_directories(dir);
	write_mlx_dir(m, dir, qk, mtp_only);
	path = dir.string();
	return true;
}

std::vector<int32_t> rand_tokens(uint32_t seed, size_t n, uint32_t vocab)
{
	std::mt19937 rng(seed);
	std::uniform_int_distribution<int32_t> u(0, static_cast<int32_t>(vocab) - 1);
	std::vector<int32_t> t(n);
	for (int32_t &x : t)
		x = u(rng);
	return t;
}

/* ------------------------------------------------------------------------ */
/* CpuRefBackend / MetalBackend rigs                                        */
/* ------------------------------------------------------------------------ */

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
		if (macrdna_metal_buf_wrap(mctx_, raw, 0u, sz, MACRDNA_METAL_FLAG_ALLOW_STAGED, free_raw, nullptr, &buf_) != 0 ||
		    !buf_) {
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

struct Rig {
	std::unique_ptr<ModelStore> store;
	ModelConfig cfg;
	std::unique_ptr<ComputeBackend> be;
};

enum class Open { Ok, Skip, Fail };

/*
 * Opens `path` on a CPU or Metal backend; a matmul path the device cannot run (Mpp without the Metal 4 library) is a skip.
 * mtp_only loads the standalone MTP slice a speculative draft backend owns: no trunk layers, only the embedded block.
 */
Open open_rig(const std::string &path, Rig &r, bool metal, MatmulPath mp, const ExpertSlice &slice = {}, bool embed = true,
	      bool head = true, bool mtp_only = false)
{
	std::string err;
	if (open_model_store(path, r.store, &err) != 0 || r.store->parse_model_config(r.cfg, &err) != 0) {
		std::fprintf(stderr, "[FAIL] cannot open '%s': %s\n", path.c_str(), err.c_str());
		g_fails++;
		return Open::Fail;
	}
	r.be = metal ? create_primary_gpu_backend() : create_cpu_backend();
	if (!r.be) {
		std::fprintf(stderr, "[FAIL] cannot create the %s backend\n", metal ? kPrimaryName : "CPU");
		g_fails++;
		return Open::Fail;
	}
	if (metal && r.be->set_matmul_path(mp) != 0)
		return Open::Skip;
	const int rc = r.be->load_model(*r.store, r.cfg, 0u, mtp_only ? 0u : r.cfg.n_layers, embed, head, slice);
	if (rc != 0) {
		std::fprintf(stderr, "[FAIL] %s load_model('%s') -> %d\n", metal ? kPrimaryBackendName : "CpuRefBackend", path.c_str(), rc);
		g_fails++;
		return Open::Fail;
	}
	return Open::Ok;
}

bool alloc_rig(Rig &r, uint32_t max_seq, uint32_t slots, KvCacheType kv = KvCacheType::F16)
{
	KvPoolConfig cfg{};
	cfg.max_seq_len = max_seq;
	cfg.max_slots   = slots;
	cfg.kv_type_k   = kv;
	cfg.kv_type_v   = KvCacheType::F16;
	const int rc = r.be->alloc_state_paged(cfg);
	if (rc != 0) {
		std::fprintf(stderr, "[FAIL] alloc_state_paged(%u, %u, %s) -> %d\n", max_seq, slots, kv_cache_type_name(kv), rc);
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

/* got within tol * max(1, max|ref|) of ref, elementwise; also the argmax when the reference margin is decisive. */
bool logits_match(const float *got, const float *ref, size_t n, double tol, const std::string &what, uint32_t pos)
{
	double scale = 1.0, worst = 0.0;
	for (size_t i = 0u; i < n; i++)
		scale = std::max(scale, static_cast<double>(std::fabs(ref[i])));
	size_t arg_ref = 0u, arg_got = 0u;
	double top1 = -1e300, top2 = -1e300;
	for (size_t i = 0u; i < n; i++) {
		worst = std::max(worst, static_cast<double>(std::fabs(got[i] - ref[i])));
		if (ref[i] > top1) {
			top2 = top1;
			top1 = ref[i];
			arg_ref = i;
		} else if (ref[i] > top2) {
			top2 = ref[i];
		}
		if (got[i] > got[arg_got])
			arg_got = i;
	}
	g_worst_rel = std::max(g_worst_rel, worst / scale);
	if (!(worst <= tol * scale)) {
		std::fprintf(stderr, "[FAIL] %s: position %u logits differ by %.3e (limit %.3e)\n", what.c_str(), pos, worst, tol * scale);
		g_fails++;
		return false;
	}
	if (top1 - top2 > 4.0 * tol * scale && arg_got != arg_ref) {
		std::fprintf(stderr, "[FAIL] %s: position %u greedy token %zu != %zu (margin %.3e)\n", what.c_str(), pos, arg_got, arg_ref,
			     top1 - top2);
		g_fails++;
		return false;
	}
	return true;
}

float max_abs_diff(const float *a, const float *b, size_t n)
{
	float m = 0.0f;
	for (size_t i = 0u; i < n; i++)
		m = std::max(m, std::fabs(a[i] - b[i]));
	return m;
}

/* One-token-at-a-time CpuRefBackend logits for `toks`: out[pos * vocab + v]. */
bool cpu_reference(const std::string &path, const std::vector<int32_t> &toks, KvCacheType kv, uint32_t max_seq,
		   const ExpertSlice &slice, std::vector<float> &out, uint32_t &vocab)
{
	Rig r;
	if (open_rig(path, r, false, MatmulPath::Scalar, slice) != Open::Ok || !alloc_rig(r, max_seq, 1u, kv))
		return false;
	vocab = r.cfg.vocab_size;
	out.assign(toks.size() * vocab, 0.0f);
	std::vector<float> lg;
	for (uint32_t p = 0u; p < toks.size(); p++) {
		if (!forward(r, 0u, p, &toks[p], 1u, lg))
			return false;
		std::memcpy(out.data() + static_cast<size_t>(p) * vocab, lg.data(), vocab * sizeof(float));
	}
	return true;
}

#ifdef CINDER_LIVE_HIP_TEST
const MatmulPath kPaths[] = {MatmulPath::Scalar, MatmulPath::Wmma};
#else
const MatmulPath kPaths[] = {MatmulPath::Scalar, MatmulPath::Wmma, MatmulPath::Mpp};
#endif

/*
 * Logit tolerance against CpuRefBackend, relative to max(1, max |logit|). The Metal side keeps kv_b as
 * an FP16 weight cache (a 2^-11 relative rounding of every W_UK / W_UV entry, ~1e-3 in the logits)
 * and the matrix-core paths additionally round every GEMM operand to FP16.
 */
double path_tol(MatmulPath mp)
{
	return (mp == MatmulPath::Scalar) ? 2e-3 : 5e-3;
}

/* ------------------------------------------------------------------------ */
/* End to end: MetalBackend == CpuRefBackend                                */
/* ------------------------------------------------------------------------ */

struct E2eVariant {
	const char *name;
	SynthCfg    cfg;
	QuantKind   qk;
	bool        gguf;
	bool        split_kv_b;
	KvCacheType kv;
	double      tol_scalar; /* relative to max(1, max |logit|) */
	double      tol_mma;
};

std::vector<E2eVariant> e2e_variants()
{
	std::vector<E2eVariant> v;
	{
		SynthCfg c;
		v.push_back({"GGUF F32: LoRA-Q, interleaved RoPE, noaux_tc groups, shared expert, dense layer 0", c,
			     QuantKind::None, true, false, KvCacheType::F16, 2e-3, 5e-3});
		v.push_back({"GGUF F32: kv_b shipped as split attn_k_b / attn_v_b", c, QuantKind::None, true, true, KvCacheType::F16,
			     2e-3, 5e-3});
	}
	{
		SynthCfg c;
		c.hf_model_type = "deepseek_v2";
		c.qlora = 0u;
		c.interleave = false;
		c.sigmoid = false;
		c.bias = false;
		c.norm_topk = false;
		c.mtp = false;
		v.push_back({"HF F32 deepseek_v2: direct Q, NeoX RoPE, softmax group-limited routing", c, QuantKind::None, false,
			     false, KvCacheType::F16, 2e-3, 5e-3});
	}
	{
		SynthCfg c;
		c.hf_model_type = "kimi_k2";
		c.use_nope = true;
		c.swiglu_limit = 0.45f;
		c.tied = true;
		c.first_dense = 0u;
		c.mtp = false;
		v.push_back({"HF F32 kimi_k2: NoPE, SwiGLU limit, tied embeddings, every layer MoE", c, QuantKind::None, false, false,
			     KvCacheType::F16, 2e-3, 5e-3});
	}
	{
		SynthCfg c;
		c.yarn_factor = 4.0f;
		c.yarn_orig = 64u;
		c.yarn_mscale = 0.8f;
		c.yarn_mscale_rope = 1.0f;
		c.mtp = false;
		v.push_back({"HF F32 deepseek_v3: YaRN RoPE (mscale != mscale_all_dim)", c, QuantKind::None, false, false,
			     KvCacheType::F16, 2e-3, 5e-3});
	}
	{
		SynthCfg c;
		v.push_back({"GGUF Q8_0 weights", c, QuantKind::Q8_0, true, false, KvCacheType::F16, 2e-3, 5e-3});
	}
	{
		SynthCfg c;
		c.hf_model_type = "glm4_moe_lite";
		c.n_shared = 2u;
		v.push_back({"MLX 4-bit affine: GLM-4.7-Flash layout, two shared experts", c, QuantKind::Mlx4, false, false,
			     KvCacheType::F16, 2e-3, 5e-3});
	}
	{
		SynthCfg c; /* a 64-element latent row: kv_lora 32 + rope 32 */
		c.rope = 32u;
		c.mtp = false;
		v.push_back({"GGUF F32 over a Q8_0 latent KV cache (RoPE, 64-element rows)", c, QuantKind::None, true, false,
			     KvCacheType::Q8_0, 1e-2, 1.2e-2});
	}
	{
		SynthCfg c;
		c.use_nope = true;
		c.hf_model_type = "kimi_k2";
		c.mtp = false;
		v.push_back({"HF F32 NoPE over a Q8_0 latent KV cache (32-element rows)", c, QuantKind::None, false, false,
			     KvCacheType::Q8_0, 1e-2, 1.2e-2});
	}
	return v;
}

void test_metal_matches_cpu_variants()
{
	TempDir td("e2e");
	const std::vector<E2eVariant> variants = e2e_variants();
	constexpr uint32_t kPrefill = 14u, kDecode = 6u, kTotal = kPrefill + kDecode;
	bool mpp_seen = false;
	double path_worst[3] = {0.0, 0.0, 0.0}; /* Scalar, Wmma, Mpp */
	const bool verbose = std::getenv("MLA_METAL_TEST_VERBOSE") != nullptr;
	for (size_t vi = 0u; vi < variants.size(); vi++) {
		const E2eVariant &V = variants[vi];
		const SynthModel m = gen_model(V.cfg, 5000u + static_cast<uint32_t>(vi), V.qk);
		std::string path;
		if (!materialize(m, V.gguf, V.qk, V.split_kv_b, td, "v" + std::to_string(vi), path))
			return;
		const uint32_t Vn = V.cfg.vocab;
		const std::vector<int32_t> toks = rand_tokens(900u + static_cast<uint32_t>(vi), kTotal, Vn);
		std::vector<float> ref;
		uint32_t vocab = 0u;
		if (!cpu_reference(path, toks, V.kv, 64u, {}, ref, vocab))
			return;
		{
			double lo = 1e9, hi = -1e9;
			for (uint32_t i = 0u; i < Vn; i++) {
				lo = std::min(lo, static_cast<double>(ref[static_cast<size_t>(kPrefill - 1u) * Vn + i]));
				hi = std::max(hi, static_cast<double>(ref[static_cast<size_t>(kPrefill - 1u) * Vn + i]));
			}
			CHECK(hi - lo > 0.5, "the reference logits carry signal (the comparison is not vacuous)");
		}
		for (MatmulPath mp : kPaths) {
			const std::string tag = std::string(V.name) + " [" + matmul_path_name(mp) + "]";
			const double tol = (mp == MatmulPath::Scalar) ? V.tol_scalar : V.tol_mma;
			Rig r;
			const Open o = open_rig(path, r, true, mp);
			if (o == Open::Skip) {
				if (!mpp_seen) {
					std::printf("  [NOTE] %s matmul path unavailable on this device; skipped\n", matmul_path_name(mp));
					mpp_seen = true;
				}
				continue;
			}
			if (o == Open::Fail || !alloc_rig(r, 64u, 1u, V.kv))
				return;
			std::vector<float> lg;
			/* (a) one-shot prefill (decompressed attention on the matrix-core paths), then single-token decode */
			if (!forward(r, 0u, 0u, toks.data(), kPrefill, lg))
				return;
			for (uint32_t p = 0u; p < kPrefill; p++)
				if (!logits_match(lg.data() + static_cast<size_t>(p) * Vn, ref.data() + static_cast<size_t>(p) * Vn, Vn, tol,
						  tag + " / prefill", p))
					return;
			for (uint32_t p = kPrefill; p < kTotal; p++) {
				if (!forward(r, 0u, p, &toks[p], 1u, lg) ||
				    !logits_match(lg.data(), ref.data() + static_cast<size_t>(p) * Vn, Vn, tol, tag + " / decode", p))
					return;
			}
			/* (b) chunked prefill 9 + 5: an absorbed chunk over a cache a decompressed chunk filled */
			r.be->reset_state();
			if (!forward(r, 0u, 0u, toks.data(), 9u, lg))
				return;
			for (uint32_t p = 0u; p < 9u; p++)
				if (!logits_match(lg.data() + static_cast<size_t>(p) * Vn, ref.data() + static_cast<size_t>(p) * Vn, Vn, tol,
						  tag + " / chunk 1", p))
					return;
			if (!forward(r, 0u, 9u, &toks[9], 5u, lg))
				return;
			for (uint32_t p = 9u; p < kPrefill; p++)
				if (!logits_match(lg.data() + static_cast<size_t>(p - 9u) * Vn, ref.data() + static_cast<size_t>(p) * Vn, Vn,
						  tol, tag + " / chunk 2", p))
					return;
			/* (c) every token as its own step (absorbed attention throughout) */
			r.be->reset_state();
			for (uint32_t p = 0u; p < kTotal; p++) {
				if (!forward(r, 0u, p, &toks[p], 1u, lg) ||
				    !logits_match(lg.data(), ref.data() + static_cast<size_t>(p) * Vn, Vn, tol, tag + " / single-token", p))
					return;
			}
			path_worst[static_cast<size_t>(mp) - 1u] = std::max(path_worst[static_cast<size_t>(mp) - 1u], g_worst_rel);
			if (verbose)
				std::printf("  [%s] worst relative logit error %.3e (limit %.1e)\n", tag.c_str(), g_worst_rel, tol);
			g_worst_rel = 0.0;
		}
	}
#ifdef CINDER_LIVE_HIP_TEST
	std::printf("  [PASS] %s MLA == CpuRefBackend (%zu checkpoints x matmul paths: prefill / chunked / decode;"
		    " worst relative logit error scalar %.1e, wmma %.1e)\n",
		    kPrimaryBackendName, variants.size(), path_worst[0], path_worst[1]);
#else
	std::printf("  [PASS] %s MLA == CpuRefBackend (%zu checkpoints x matmul paths: prefill / chunked / decode;"
		    " worst relative logit error scalar %.1e, wmma %.1e, mpp %.1e)\n",
		    kPrimaryBackendName, variants.size(), path_worst[0], path_worst[1], path_worst[2]);
#endif
}

void test_batched_slots_are_isolated()
{
	TempDir td("batch");
	SynthCfg c;
	c.mtp = false;
	const SynthModel m = gen_model(c, 6200u, QuantKind::None);
	std::string path;
	if (!materialize(m, true, QuantKind::None, false, td, "m", path))
		return;
	const uint32_t lens[3] = {6u, 11u, 3u};
	std::vector<int32_t> seq[3];
	std::vector<float> ref[3];
	uint32_t vocab = 0u;
	for (uint32_t s = 0u; s < 3u; s++) {
		seq[s] = rand_tokens(300u + s, lens[s] + 4u, c.vocab);
		if (!cpu_reference(path, seq[s], KvCacheType::F16, 64u, {}, ref[s], vocab))
			return;
	}
	for (MatmulPath mp : {MatmulPath::Scalar, MatmulPath::Wmma}) {
		Rig r;
		if (open_rig(path, r, true, mp) != Open::Ok || !alloc_rig(r, 64u, 3u))
			return;
		std::vector<float> lg;
		for (uint32_t s = 0u; s < 3u; s++)
			if (!forward(r, s, 0u, seq[s].data(), lens[s], lg))
				return;
		uint32_t done[3] = {0u, 0u, 0u};
		auto step = [&](const std::vector<uint32_t> &order) {
			std::vector<BatchItem> items;
			std::vector<int32_t> tk;
			for (uint32_t s : order) {
				const uint32_t pos = lens[s] + done[s];
				items.push_back({s, pos});
				tk.push_back(seq[s][pos]);
			}
			const uint32_t n = static_cast<uint32_t>(items.size());
			std::vector<float> out(static_cast<size_t>(n) * vocab);
			const int rc = r.be->embed_tokens(tk.data(), n) == 0
					       ? (r.be->run_layer_range_batched(0u, r.cfg.n_layers, items.data(), n) == 0
							  ? r.be->final_norm_and_lm_head(n, false, out.data())
							  : -1)
					       : -1;
			if (rc != 0) {
				std::fprintf(stderr, "[FAIL] batched decode step failed (%d)\n", rc);
				g_fails++;
				return false;
			}
			for (uint32_t i = 0u; i < n; i++) {
				const uint32_t s = order[i];
				if (!logits_match(out.data() + static_cast<size_t>(i) * vocab,
						  ref[s].data() + static_cast<size_t>(items[i].pos) * vocab, vocab, path_tol(mp),
						  "batched decode slot " + std::to_string(s) + " [" + matmul_path_name(mp) + "]", items[i].pos))
					return false;
				done[s]++;
			}
			return true;
		};
		if (!step({0u, 1u, 2u}) || !step({2u, 0u}) || !step({1u, 2u, 0u}) || !step({1u}))
			return;
	}
	std::printf("  [PASS] batched decode across slots with distinct positions == CpuRefBackend\n");
}

void test_snapshot_and_prefix_sharing()
{
	TempDir td("snap");
	SynthCfg c;
	c.mtp = false;
	const SynthModel m = gen_model(c, 6300u, QuantKind::None);
	std::string path;
	if (!materialize(m, true, QuantKind::None, false, td, "m", path))
		return;
	constexpr uint32_t N = 14u;
	const std::vector<int32_t> toks = rand_tokens(63u, N + 3u, c.vocab);
	std::vector<float> ref;
	uint32_t V = 0u;
	if (!cpu_reference(path, toks, KvCacheType::F16, 128u, {}, ref, V))
		return;
	for (MatmulPath mp : {MatmulPath::Scalar, MatmulPath::Wmma}) {
		const double tol = path_tol(mp);
		const std::string tag = std::string("[") + matmul_path_name(mp) + "]";
		Rig a;
		std::vector<float> lg0, lg1, lg;
		if (open_rig(path, a, true, mp) != Open::Ok || !alloc_rig(a, 128u, 2u) || !forward(a, 0u, 0u, toks.data(), N, lg))
			return;
		StateSnapshot snap;
		CHECK(a.be->capture_state_snapshot_slot(0u, N, 0u, snap) == 0, "capture slot 0");
		CHECK(snap.payload.size() == sizeof(StateSnapshotHeader) + static_cast<size_t>(c.layers) * N * c.row_elems() * 2u,
		      "the snapshot carries the FP16 latent rows only (no V cache)");
		CHECK(a.be->restore_state_snapshot_slot(1u, snap, 0u, 0u) == 0, "restore into slot 1");
		if (!forward(a, 1u, N, &toks[N], 1u, lg1) || !forward(a, 0u, N, &toks[N], 1u, lg0))
			return;
		CHECK(max_abs_diff(lg0.data(), lg1.data(), V) == 0.0f, "a restored slot decodes bit-identically to the original");
		if (!logits_match(lg1.data(), ref.data() + static_cast<size_t>(N) * V, V, tol, "restored slot decode " + tag, N))
			return;

		/* Restore into a fresh backend, truncated to the first 8 positions, then re-decode from there. */
		Rig b;
		if (open_rig(path, b, true, mp) != Open::Ok || !alloc_rig(b, 128u, 1u))
			return;
		CHECK(b.be->restore_state_snapshot_slot(0u, snap, 8u, 0u) == 0, "truncated restore");
		for (uint32_t p = 8u; p < N + 2u; p++) {
			if (!forward(b, 0u, p, &toks[p], 1u, lg) ||
			    !logits_match(lg.data(), ref.data() + static_cast<size_t>(p) * V, V, tol, "decode after truncated restore " + tag, p))
				return;
		}
	}

	/* Prefix sharing: slot 1 continues over slot 0's two sealed 16-token blocks of the paged latent pool. */
	constexpr uint32_t P = 40u;
	const std::vector<int32_t> ptoks = rand_tokens(67u, P + 1u, c.vocab);
	std::vector<float> pref;
	if (!cpu_reference(path, ptoks, KvCacheType::F16, 128u, {}, pref, V))
		return;
	for (MatmulPath mp : {MatmulPath::Scalar, MatmulPath::Wmma}) {
		const double tol = path_tol(mp);
		Rig r;
		std::vector<float> lg;
		if (open_rig(path, r, true, mp) != Open::Ok || !alloc_rig(r, 128u, 2u) || !forward(r, 0u, 0u, ptoks.data(), P, lg))
			return;
		CHECK(r.be->kv_pool_stats().used_blocks == 3u, "40 tokens occupy 3 blocks of one latent pool");
		CHECK(r.be->layer_state_bytes(0u, P) == static_cast<size_t>(P) * c.row_elems() * 2u, "backend layer_state_bytes");
		CHECK(r.cfg.layer_state_bytes(0u, P) == r.be->layer_state_bytes(0u, P), "ModelConfig::layer_state_bytes agrees");
		CHECK(r.be->commit_full_kv_blocks(0u, ptoks.data(), 0u, P) == 0, "seal the full blocks");
		uint32_t matched = 0u;
		CHECK(r.be->match_and_pin_prefix_blocks(1u, ptoks.data(), P, matched) == 0 && matched == 32u,
		      "slot 1 pins the two sealed blocks");
		/* a write into a sealed (shared) block is refused and leaves the donor intact */
		std::vector<float> junk;
		r.be->embed_tokens(&ptoks[24], 1u);
		CHECK(r.be->run_layer_range_slot(0u, r.cfg.n_layers, 1u, 24u, 1u) != 0, "writing into a shared sealed block is refused");
		/* attention over the shared rows: slot 1 continues from the block boundary */
		if (!forward(r, 1u, 32u, &ptoks[32], 8u, lg))
			return;
		for (uint32_t p = 32u; p < P; p++)
			if (!logits_match(lg.data() + static_cast<size_t>(p - 32u) * V, pref.data() + static_cast<size_t>(p) * V, V, tol,
					  std::string("continuation over a shared prefix [") + matmul_path_name(mp) + "]", p))
				return;
		if (!forward(r, 0u, P, &ptoks[P], 1u, lg) ||
		    !logits_match(lg.data(), pref.data() + static_cast<size_t>(P) * V, V, tol, "donor slot decodes unchanged", P))
			return;
	}
	std::printf("  [PASS] latent-KV snapshots (capture, cross-slot / truncated restore) and prefix-cache block sharing\n");
}

void test_embedded_mtp()
{
	TempDir td("mtp");
	for (int fmt = 0; fmt < 2; fmt++) {
		SynthCfg c; /* mtp = true */
		const bool gguf = (fmt == 0);
		const SynthModel m = gen_model(c, 6400u + static_cast<uint32_t>(fmt), QuantKind::None);
		std::string path;
		if (!materialize(m, gguf, QuantKind::None, false, td, "m" + std::to_string(fmt), path))
			return;
		const std::string what = gguf ? "GGUF MTP" : "HF MTP";
		constexpr uint32_t N = 10u;
		const uint32_t V = c.vocab;
		const std::vector<int32_t> toks = rand_tokens(64u + static_cast<uint32_t>(fmt), N + 2u, V);
		ExpertSlice mtp_slice;
		mtp_slice.load_mtp = true;

		/* CpuRefBackend reference: MTP logits over the prefix, a chained draft step, and the step after a restore. */
		std::vector<float> cpu_mlg(static_cast<size_t>(N) * V), cpu_clg(V), cpu_last(V);
		{
			Rig r;
			std::vector<float> lg;
			if (open_rig(path, r, false, MatmulPath::Scalar, mtp_slice) != Open::Ok || !alloc_rig(r, 64u, 1u) ||
			    !forward(r, 0u, 0u, toks.data(), N, lg))
				return;
			ScopedSharedBuf sh;
			CHECK(sh.init(1u << 16), "shared buffer");
			CHECK(r.be->export_mtp_hidden(sh.buf(), 0u, N, true) == 0, "CPU: export the trunk hidden");
			CHECK(r.be->run_mtp_step(&toks[1], 0u, N, sh.buf(), 0u, true, cpu_mlg.data()) == 0, "CPU: MTP over the prefix");
			const int32_t draft = toks[N + 1u];
			CHECK(r.be->run_mtp_step(&draft, N, 1u, nullptr, 0u, true, cpu_clg.data()) == 0, "CPU: chained MTP draft step");
		}
		{
			Rig r;
			std::vector<float> lg;
			if (open_rig(path, r, false, MatmulPath::Scalar, mtp_slice) != Open::Ok || !alloc_rig(r, 64u, 1u) ||
			    !forward(r, 0u, 0u, toks.data(), N, lg))
				return;
			ScopedSharedBuf sh;
			CHECK(sh.init(1u << 16), "shared buffer");
			CHECK(r.be->export_mtp_hidden(sh.buf(), 0u, N, true) == 0, "CPU: export the trunk hidden (restore reference)");
			std::vector<float> all(static_cast<size_t>(N) * V);
			CHECK(r.be->run_mtp_step(&toks[1], 0u, N, sh.buf(), 0u, true, all.data()) == 0, "CPU: MTP over the prefix again");
			std::memcpy(cpu_last.data(), all.data() + static_cast<size_t>(N - 1u) * V, V * sizeof(float));
		}

		for (MatmulPath mp : {MatmulPath::Scalar, MatmulPath::Wmma}) {
			const double tol = path_tol(mp);
			const std::string tag = what + " [" + matmul_path_name(mp) + "]";
			Rig r;
			std::vector<float> lg;
			if (open_rig(path, r, true, mp, mtp_slice) != Open::Ok || !alloc_rig(r, 64u, 1u) ||
			    !forward(r, 0u, 0u, toks.data(), N, lg))
				return;
			CHECK(r.cfg.n_mtp_layers == 1u, "an MTP block is configured");
			ScopedSharedBuf sh;
			CHECK(sh.init(1u << 16), "shared buffer");
			CHECK(r.be->export_mtp_hidden(sh.buf(), 0u, N, true) == 0, "Metal: export the trunk hidden for the MTP block");
			std::vector<float> mlg(static_cast<size_t>(N) * V);
			CHECK(r.be->run_mtp_step(&toks[1], 0u, N, sh.buf(), 0u, true, mlg.data()) == 0, "Metal: MTP over the prefix");
			for (uint32_t i = 0u; i < N; i++)
				if (!logits_match(mlg.data() + static_cast<size_t>(i) * V, cpu_mlg.data() + static_cast<size_t>(i) * V, V, tol,
						  tag + " / position", i))
					return;
			std::vector<float> clg(V);
			const int32_t draft = toks[N + 1u];
			CHECK(r.be->run_mtp_step(&draft, N, 1u, nullptr, 0u, true, clg.data()) == 0, "Metal: chained MTP draft step");
			if (!logits_match(clg.data(), cpu_clg.data(), V, tol, tag + " / chained draft", N))
				return;

			/*
			 * Standalone MTP-only slice, as a speculative draft backend loads it: no trunk layers, hence no paged
			 * cache, while the block's absorbed attention still needs its split-K scratch.
			 */
			{
				Rig d;
				if (open_rig(path, d, true, mp, mtp_slice, true, true, /*mtp_only=*/true) != Open::Ok || !alloc_rig(d, 64u, 1u))
					return;
				std::vector<float> dlg(static_cast<size_t>(N) * V), dclg(V);
				CHECK(d.be->run_mtp_step(&toks[1], 0u, N, sh.buf(), 0u, true, dlg.data()) == 0,
				      "MTP-only slice: MTP over the prefix");
				for (uint32_t i = 0u; i < N; i++)
					if (!logits_match(dlg.data() + static_cast<size_t>(i) * V, cpu_mlg.data() + static_cast<size_t>(i) * V, V, tol,
							  tag + " / MTP-only slice position", i))
						return;
				CHECK(d.be->run_mtp_step(&draft, N, 1u, nullptr, 0u, true, dclg.data()) == 0,
				      "MTP-only slice: chained draft step");
				if (!logits_match(dclg.data(), cpu_clg.data(), V, tol, tag + " / MTP-only slice chained draft", N))
					return;
			}

			/* Snapshot: the MTP cache travels as latent rows only. */
			StateSnapshot snap;
			CHECK(r.be->capture_state_snapshot_slot(0u, N, N - 1u, snap) == 0, "capture with MTP rows");
			const size_t row_b = static_cast<size_t>(c.row_elems()) * 2u;
			CHECK(snap.payload.size() == sizeof(StateSnapshotHeader) + static_cast<size_t>(c.layers) * N * row_b +
							     static_cast<size_t>(N - 1u) * row_b,
			      "MTP snapshot payload holds one K row per token and no V");
			Rig r2;
			if (open_rig(path, r2, true, mp, mtp_slice) != Open::Ok || !alloc_rig(r2, 64u, 1u))
				return;
			CHECK(r2.be->restore_state_snapshot_slot(0u, snap, 0u, 0u) == 0, "restore MTP snapshot");
			/* Recompute the MTP row of the last trunk position over the restored rows 0..N-2. */
			CHECK(r.be->export_mtp_hidden(sh.buf(), 0u, N, true) == 0, "re-export the trunk hidden");
			uint8_t *host = sh.host();
			CHECK(host != nullptr, "shared buffer host pointer");
			std::vector<float> hlast(c.D);
			std::memcpy(hlast.data(), host + static_cast<size_t>(N - 1u) * c.D * sizeof(float), hlast.size() * sizeof(float));
			std::memcpy(host, hlast.data(), hlast.size() * sizeof(float));
			std::vector<float> one(V);
			CHECK(r2.be->run_mtp_step(&toks[N], N - 1u, 1u, sh.buf(), 0u, true, one.data()) == 0, "MTP step after restore");
			if (!logits_match(one.data(), cpu_last.data(), V, tol, tag + " / after restore", N - 1u))
				return;
		}
	}
	std::printf("  [PASS] embedded MTP block: prefix, chained draft and snapshot over the latent cache == CpuRefBackend\n");
}

void test_expert_split_matches_monolithic()
{
	TempDir td("split");
	for (int variant = 0; variant < 2; variant++) {
		SynthCfg c;
		c.mtp = false;
		std::string name = "noaux_tc, dense layer 0";
		bool gguf = true;
		if (variant == 1) { /* the clamped SwiGLU runs in every routed expert of the primary and the worker */
			c.hf_model_type = "kimi_k2";
			c.use_nope = true;
			c.swiglu_limit = 0.45f;
			c.first_dense = 0u;
			name = "SwiGLU limit, every layer MoE";
			gguf = false;
		}
		const SynthModel m = gen_model(c, 6805u + static_cast<uint32_t>(variant), QuantKind::None);
		std::string path;
		if (!materialize(m, gguf, QuantKind::None, false, td, "m" + std::to_string(variant), path))
			return;
		const uint32_t half = c.n_exp / 2u;
		ExpertSlice pri_sl, sec_sl;
		pri_sl.exp_start = 0u;
		pri_sl.exp_end = half;
		sec_sl.exp_start = half;
		sec_sl.exp_end = c.n_exp;
		sec_sl.experts_only = true;
		const std::vector<int32_t> toks = rand_tokens(68u + static_cast<uint32_t>(variant), 12u, c.vocab);
		std::vector<float> cpu_ref;
		uint32_t V = 0u;
		if (!cpu_reference(path, toks, KvCacheType::F16, 64u, {}, cpu_ref, V))
			return;
		for (MatmulPath mp : {MatmulPath::Scalar, MatmulPath::Wmma}) {
			const std::string tag = name + " [" + matmul_path_name(mp) + "]";
			Rig mono, pri, sec;
			if (open_rig(path, mono, true, mp) != Open::Ok || open_rig(path, pri, true, mp, pri_sl) != Open::Ok ||
			    open_rig(path, sec, true, mp, sec_sl, false, false) != Open::Ok)
				return;
			CHECK(mono.be->alloc_state_slots(64u, 1u) == 0 && pri.be->alloc_state_slots(64u, 1u) == 0 &&
				      sec.be->alloc_state(64u) == 0,
			      "allocate state");
			ScopedSharedBuf sh;
			CHECK(sh.init(1u << 16), "shared buffer");
			const size_t in_off = 0u, route_off = 16384u, out_off = 32768u;
			uint32_t remote_hits = 0u;
			auto split_forward = [&](uint32_t pos, uint32_t n, std::vector<float> &out) {
				out.assign(static_cast<size_t>(n) * V, 0.0f);
				if (pri.be->embed_tokens(&toks[pos], n) != 0)
					return false;
				for (uint32_t l = 0u; l < pri.cfg.n_layers; l++) {
					uint32_t rem = 0u;
					if (pri.be->run_layer_split_moe_begin_slot(l, 0u, pos, n, sec_sl.exp_start, sec_sl.exp_end, sh.buf(), in_off,
										   route_off, true, &rem) != 0)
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
			CHECK(max_abs_diff(lm.data(), ls.data(), lm.size()) < 1e-3f, "expert-split prefill == monolithic");
			const std::vector<float> lm_prefill = lm;
			for (uint32_t p = 0u; p < 9u; p++)
				if (!logits_match(ls.data() + static_cast<size_t>(p) * V, cpu_ref.data() + static_cast<size_t>(p) * V, V,
						  path_tol(mp), "expert-split prefill vs CPU, " + tag, p))
					return;
			for (uint32_t p = 9u; p < 12u; p++) {
				if (!forward(mono, 0u, p, &toks[p], 1u, lm))
					return;
				CHECK(split_forward(p, 1u, ls), "split decode");
				CHECK(max_abs_diff(lm.data(), ls.data(), lm.size()) < 1e-3f, "expert-split decode == monolithic");
				if (!logits_match(ls.data(), cpu_ref.data() + static_cast<size_t>(p) * V, V, path_tol(mp),
						  "expert-split decode vs CPU, " + tag, p))
					return;
			}
			CHECK(remote_hits > 0u, "some routed slots reach the worker's experts");
			/* Sensitivity: without the worker's partial sums the logits must move, or this test could not see a broken worker. */
			{
				pri.be->reset_state();
				std::vector<float> lp(static_cast<size_t>(9u) * V);
				CHECK(pri.be->embed_tokens(&toks[0], 9u) == 0, "primary-only embed");
				for (uint32_t l = 0u; l < pri.cfg.n_layers; l++) {
					uint32_t rem = 0u;
					CHECK(pri.be->run_layer_split_moe_begin_slot(l, 0u, 0u, 9u, sec_sl.exp_start, sec_sl.exp_end, sh.buf(), in_off,
										     route_off, true, &rem) == 0 &&
						      pri.be->run_layer_split_moe_local(l, 9u) == 0 &&
						      pri.be->run_layer_split_moe_finish(l, 9u, sh.buf(), out_off, false, true) == 0,
					      "primary-only layer");
				}
				CHECK(pri.be->final_norm_and_lm_head(9u, false, lp.data()) == 0, "primary-only logits");
				CHECK(max_abs_diff(lm_prefill.data(), lp.data(), lp.size()) > 1e-2f, "the worker's experts contribute to the output");
			}
		}
	}
	std::printf("  [PASS] expert-split MoE (noaux_tc routing, clamped SwiGLU, dense layer 0) == monolithic == CpuRefBackend\n");
}

void test_layer_state_transfer()
{
	TempDir td("xfer");
	SynthCfg c;
	c.mtp = false;
	const SynthModel m = gen_model(c, 6500u, QuantKind::None);
	std::string path;
	if (!materialize(m, true, QuantKind::None, false, td, "m", path))
		return;
	constexpr uint32_t N = 12u;
	const std::vector<int32_t> toks = rand_tokens(65u, N + 1u, c.vocab);
	std::vector<float> ref;
	uint32_t V = 0u;
	if (!cpu_reference(path, toks, KvCacheType::F16, 64u, {}, ref, V))
		return;
	Rig a, b;
	std::vector<float> lg, la, lb;
	if (open_rig(path, a, true, MatmulPath::Scalar) != Open::Ok || open_rig(path, b, true, MatmulPath::Scalar) != Open::Ok ||
	    !alloc_rig(a, 64u, 1u) || !alloc_rig(b, 64u, 1u) || !forward(a, 0u, 0u, toks.data(), N, lg))
		return;
	ScopedSharedBuf sh;
	CHECK(sh.init(1u << 16), "shared buffer");
	std::vector<size_t> offs;
	size_t off = 0u;
	for (uint32_t l = 0u; l < c.layers; l++) {
		const size_t need = a.be->layer_state_bytes(l, N);
		CHECK(need == static_cast<size_t>(N) * c.row_elems() * 2u, "layer state is the latent rows only");
		CHECK(a.be->export_layer_state(l, 0u, N, sh.buf(), off) == 0, "export layer state");
		offs.push_back(off);
		off += need;
	}
	for (uint32_t l = 0u; l < c.layers; l++)
		CHECK(b.be->import_layer_state(l, 0u, N, sh.buf(), offs[l]) == 0, "import layer state");
	if (!forward(a, 0u, N, &toks[N], 1u, la) || !forward(b, 0u, N, &toks[N], 1u, lb))
		return;
	CHECK(max_abs_diff(la.data(), lb.data(), V) == 0.0f, "decode over imported layer state is bit-identical");
	if (!logits_match(lb.data(), ref.data() + static_cast<size_t>(N) * V, V, 2e-3, "decode after layer-state import", N))
		return;
	std::printf("  [PASS] prefill/decode layer-state export + import of latent rows\n");
}

/* A long context exercises the multi-split absorbed decode and a decompressed prefill over many KV blocks. */
void test_long_context_split_k()
{
	TempDir td("long");
	SynthCfg c;
	c.mtp = false;
	c.layers = 2u;
	const SynthModel m = gen_model(c, 7100u, QuantKind::None);
	std::string path;
	if (!materialize(m, true, QuantKind::None, false, td, "m", path))
		return;
	constexpr uint32_t kPrefill = 600u, kDecode = 4u;
	const std::vector<int32_t> toks = rand_tokens(71u, kPrefill + kDecode, c.vocab);
	std::vector<float> ref;
	uint32_t V = 0u;
	if (!cpu_reference(path, toks, KvCacheType::F16, 640u, {}, ref, V))
		return;
	for (MatmulPath mp : {MatmulPath::Scalar, MatmulPath::Wmma}) {
		const double tol = path_tol(mp);
		const std::string tag = std::string("long context [") + matmul_path_name(mp) + "]";
		Rig r;
		std::vector<float> lg;
		if (open_rig(path, r, true, mp) != Open::Ok || !alloc_rig(r, 640u, 1u))
			return;
		/* prefill in two chunks (the second attends over 300 cached rows), then decode across the split-K threshold */
		if (!forward(r, 0u, 0u, toks.data(), 300u, lg))
			return;
		for (uint32_t p = 0u; p < 300u; p += 37u)
			if (!logits_match(lg.data() + static_cast<size_t>(p) * V, ref.data() + static_cast<size_t>(p) * V, V, tol,
					  tag + " / chunk 1", p))
				return;
		if (!forward(r, 0u, 300u, &toks[300], kPrefill - 300u, lg))
			return;
		for (uint32_t p = 300u; p < kPrefill; p += 41u)
			if (!logits_match(lg.data() + static_cast<size_t>(p - 300u) * V, ref.data() + static_cast<size_t>(p) * V, V, tol,
					  tag + " / chunk 2", p))
				return;
		for (uint32_t p = kPrefill; p < kPrefill + kDecode; p++)
			if (!forward(r, 0u, p, &toks[p], 1u, lg) ||
			    !logits_match(lg.data(), ref.data() + static_cast<size_t>(p) * V, V, tol, tag + " / split-K decode", p))
				return;
	}
	std::printf("  [PASS] 600-token prefill + decode over a multi-block latent cache (split-K) == CpuRefBackend\n");
}

void test_kv_cache_types_and_limits()
{
	TempDir td("limits");
	/* A 40-element row (kv_lora 32 + rope 8) cannot use Q8_0 blocks. */
	SynthCfg dflt;
	dflt.mtp = false;
	const SynthModel md = gen_model(dflt, 6601u, QuantKind::None);
	std::string pd;
	if (!materialize(md, true, QuantKind::None, false, td, "dflt", pd))
		return;
	Rig rd;
	if (open_rig(pd, rd, true, MatmulPath::Scalar) != Open::Ok)
		return;
	KvPoolConfig q8{};
	q8.max_seq_len = 64u;
	q8.max_slots   = 1u;
	q8.kv_type_k   = KvCacheType::Q8_0;
	q8.kv_type_v   = KvCacheType::Q4_0; /* there is no V cache: any valid type is accepted and unused */
	CHECK(rd.be->alloc_state_paged(q8) == -EINVAL, "Q8_0 over a 40-element row is rejected");

	/* A 64-element row where kv_lora (48) and rope (16) straddle a 32-element boundary rejects rotated TQ4/TQ3. */
	{
		SynthCfg straddle;
		straddle.mtp  = false;
		straddle.kvl  = 48u;
		straddle.rope = 16u;
		const SynthModel ms = gen_model(straddle, 6604u, QuantKind::None);
		std::string ps;
		if (!materialize(ms, true, QuantKind::None, false, td, "straddle", ps))
			return;
		Rig rs;
		if (open_rig(ps, rs, true, MatmulPath::Scalar) != Open::Ok)
			return;
		KvPoolConfig kv{};
		kv.max_seq_len = 64u;
		kv.max_slots   = 1u;
		kv.kv_type_k   = KvCacheType::Q8_0;
		kv.kv_type_v   = KvCacheType::F16;
		CHECK(rs.be->alloc_state_paged(kv) == 0, "Q8_0 accepted on 48+16=64 MLA row");
		kv.kv_type_k = KvCacheType::TQ4;
		CHECK(rs.be->alloc_state_paged(kv) == -ENOTSUP, "TQ4 rejected on unaligned 48+16 MLA split");
		kv.kv_type_k = KvCacheType::TQ3;
		CHECK(rs.be->alloc_state_paged(kv) == -ENOTSUP, "TQ3 rejected on unaligned 48+16 MLA split");
	}

	/* A latent row wider than the kernels' register tiles is refused up front, not mis-executed. */
	SynthCfg wide;
	wide.mtp = false;
	wide.kvl = kWideKvLoraReject;
	wide.dense_ff = 64u;
	const SynthModel mw = gen_model(wide, 6602u, QuantKind::None);
	std::string pw;
	if (!materialize(mw, true, QuantKind::None, false, td, "wide", pw))
		return;
	std::string err;
	std::unique_ptr<ModelStore> store;
	ModelConfig cfg;
	CHECK(open_model_store(pw, store, &err) == 0 && store->parse_model_config(cfg, &err) == 0, "wide checkpoint parses");
	auto be = create_primary_gpu_backend();
	CHECK(be != nullptr, "primary GPU backend");
	CHECK(be->load_model(*store, cfg, 0u, cfg.n_layers, true, true, {}) == -ENOTSUP,
	      "kv_lora_rank above kernel limit is rejected with -ENOTSUP");

#ifndef CINDER_LIVE_HIP_TEST
	/*
	 * A query nope width whose staged fp32 row alone exceeds the device's threadgroup memory passes the register-tile
	 * limits, yet is refused at load (once the pipelines are compiled) instead of failing at the first forward.
	 */
	id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
	CHECK(dev != nil, "Metal device");
	const uint32_t max_tg = dev != nil ? static_cast<uint32_t>([dev maxThreadgroupMemoryLength]) : 0u;
	[dev release];
	SynthCfg deep;
	deep.mtp  = false;
	deep.nope = max_tg / 4u + 16u;
	const SynthModel md_deep = gen_model(deep, 6603u, QuantKind::None);
	std::string path_deep;
	if (!materialize(md_deep, true, QuantKind::None, false, td, "deep", path_deep))
		return;
	std::unique_ptr<ModelStore> store_deep;
	ModelConfig cfg_deep;
	CHECK(open_model_store(path_deep, store_deep, &err) == 0 && store_deep->parse_model_config(cfg_deep, &err) == 0,
	      "deep checkpoint parses");
	auto be_deep = create_metal_backend(nullptr);
	CHECK(be_deep != nullptr, "Metal backend");
	CHECK(be_deep->load_model(*store_deep, cfg_deep, 0u, cfg_deep.n_layers, true, true, {}) == -ENOTSUP,
	      "an MLA row beyond the device's threadgroup memory is rejected with -ENOTSUP");
#endif
	std::printf("  [PASS] latent KV cache row-width validation, unsupported MLA geometry and threadgroup-memory limit\n");
}

#ifndef CINDER_LIVE_HIP_TEST
void test_metal_extended_kv_types()
{
	TempDir td("ext_kv");
	SynthCfg c;
	c.kvl  = 64u;
	c.rope = 32u;
	c.nope = 32u;
	c.v    = 32u;
	c.mtp  = false;
	const SynthModel m = gen_model(c, 6610u, QuantKind::None);
	std::string path;
	if (!materialize(m, true, QuantKind::None, false, td, "extkv", path))
		return;
	const std::vector<int32_t> toks = rand_tokens(6611u, 20u, c.vocab);
	const KvCacheType kts[] = {KvCacheType::BF16, KvCacheType::F8_E4M3, KvCacheType::TQ4, KvCacheType::TQ3};
	for (KvCacheType kt : kts) {
		std::vector<float> ref;
		uint32_t vocab = 0u;
		if (!cpu_reference(path, toks, kt, 64u, {}, ref, vocab))
			return;
		for (MatmulPath mp : {MatmulPath::Scalar, MatmulPath::Auto}) {
			Rig r;
			const Open o = open_rig(path, r, true, mp);
			if (o == Open::Skip)
				continue;
			if (o == Open::Fail || !alloc_rig(r, 64u, 1u, kt))
				return;
			std::vector<float> lg;
			if (!forward(r, 0u, 0u, toks.data(), 14u, lg))
				return;
			const double tol = (mp == MatmulPath::Scalar) ? 2e-2 : 3e-2;
			const std::string tag = std::string("MLA ") + kv_cache_type_name(kt) + " [" + matmul_path_name(mp) + "]";
			if (!logits_match(lg.data() + static_cast<size_t>(13u) * vocab,
					  ref.data() + static_cast<size_t>(13u) * vocab, vocab, tol, tag + " / prefill", 13u))
				return;
			for (uint32_t p = 14u; p < 20u; p++) {
				if (!forward(r, 0u, p, &toks[p], 1u, lg) ||
				    !logits_match(lg.data(), ref.data() + static_cast<size_t>(p) * vocab, vocab, tol, tag + " / decode", p))
					return;
			}
		}
	}
	std::printf("  [PASS] MetalBackend MLA == CpuRefBackend across BF16 / F8_E4M3 / TQ4 / TQ3\n");
}
#endif

/* ------------------------------------------------------------------------ */
/* DualGpuEngine: Metal + CPU topologies over synthetic MLA checkpoints      */
/* ------------------------------------------------------------------------ */

/* Engine options over `path` for a pair of devices: greedy, scalar kernels, last logits dumped, FP32 wire, no host prefix cache. */
EngineOptions engine_opts(const std::string &path, ExecMode mode, GpuChoice a = GpuChoice::Cpu, GpuChoice b = GpuChoice::Cpu)
{
	EngineOptions o;
	o.mode               = mode;
	o.model_path         = path;
	o.first_gpu          = a; /* layer-split / expert-split: trunk (or head half) first, second device next */
	o.second_gpu         = b;
	o.prefill_gpu        = a;
	o.decode_gpu         = b;
	o.target_gpu         = a; /* speculative: the target, then its MTP drafter */
	o.draft_gpu          = b;
	o.context_len        = 96u;
	o.max_tokens         = 8u;
	o.prefill_chunk      = 64u;
	o.draft_tokens       = 3u;
	o.temperature        = 0.0f;
	o.dump_logits        = true;
	o.wire_f32           = true;
	o.prefix_cache_slots = 0u;
	o.matmul_path        = MatmulPath::Scalar;
#ifdef CINDER_LIVE_HIP_TEST
	o.hip_lib_path       = test_env_or("CINDER_HIP_LIB", "");
	o.hsaco_path         = test_env_or("CINDER_HSACO", "");
#endif
	return o;
}

bool engine_run(const EngineOptions &o, const std::vector<int32_t> &prompt, RunStats &st, const std::string &what)
{
	DualGpuEngine eng;
	std::string err;
	int rc = eng.init(o, &err);
	if (rc == 0)
		rc = eng.generate(prompt, o.max_tokens, st, nullptr, &err);
	if (rc != 0) {
		std::fprintf(stderr, "[FAIL] %s: engine returned %d (%s)\n", what.c_str(), rc, err.c_str());
		g_fails++;
		return false;
	}
	return true;
}

/* `got` generated the very tokens of `ref`, and its last logits row is within tol * max(1, max|ref|) of the reference's. */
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

/*
 * The reference generation is a decisive greedy chain: teacher-forced over prompt + generated tokens, CpuRefBackend picks every
 * generated token with a margin far above the Metal error, so token equality across devices is not a coin flip.
 */
bool greedy_is_decisive(const std::string &path, const std::vector<int32_t> &prompt, const RunStats &ref, double min_margin,
			const std::string &what)
{
	std::vector<int32_t> seq = prompt;
	seq.insert(seq.end(), ref.generated_ids.begin(), ref.generated_ids.end() - 1);
	std::vector<float> lg;
	uint32_t vocab = 0u;
	if (!cpu_reference(path, seq, KvCacheType::F16, 96u, {}, lg, vocab))
		return false;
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
			std::fprintf(stderr, "[FAIL] %s: generated token %zu is %d, CpuRefBackend's greedy token is %zu\n", what.c_str(), k,
				     ref.generated_ids[k], best);
			g_fails++;
			return false;
		}
		worst = std::min(worst, (static_cast<double>(row[best]) - second) / scale);
	}
	if (std::getenv("MLA_METAL_TEST_VERBOSE") != nullptr)
		std::printf("  [%s] smallest greedy margin %.3e\n", what.c_str(), worst);
	if (!(worst > min_margin)) {
		std::fprintf(stderr, "[FAIL] %s: greedy margin %.2e is too thin for a cross-device comparison (reseed the model)\n",
			     what.c_str(), worst);
		g_fails++;
		return false;
	}
	return true;
}

struct EngineModel {
	SynthModel  m;
	std::string path;     /* the full checkpoint */
	std::string mtp_path; /* its standalone MTP slice (empty when the model has no MTP block) */
};

bool make_engine_model(const SynthCfg &c, uint32_t seed, QuantKind qk, bool gguf, TempDir &td, const std::string &tag,
		       EngineModel &em)
{
	em.m = gen_model(c, seed, qk);
	if (!materialize(em.m, gguf, qk, false, td, tag, em.path))
		return false;
	return !c.mtp || materialize(em.m, gguf, qk, false, td, tag + "_mtp", em.mtp_path, /*mtp_only=*/true);
}

struct EngineVariant {
	const char *name;
	SynthCfg    cfg;
	QuantKind   qk;
	bool        gguf;
};

std::vector<EngineVariant> engine_variants()
{
	std::vector<EngineVariant> v;
	v.push_back({"GGUF F32: dense layer 0, LoRA-Q, interleaved RoPE, MTP", SynthCfg{}, QuantKind::None, true});
	{
		SynthCfg c;
		c.vocab = 6u; /* few tokens: the MTP drafter often agrees with the target, so accepted drafts get exercised */
		v.push_back({"GGUF F32: 6-token vocabulary, MTP drafts often accepted", c, QuantKind::None, true});
	}
	{
		SynthCfg c;
		c.hf_model_type = "glm4_moe_lite";
		c.n_shared      = 2u;
		v.push_back({"MLX 4-bit affine: GLM-4.7-Flash layout, two shared experts, MTP", c, QuantKind::Mlx4, false});
	}
	{
		SynthCfg c;
		c.hf_model_type = "kimi_k2";
		c.use_nope      = true;
		c.swiglu_limit  = 0.45f;
		c.tied          = true;
		c.first_dense   = 0u;
		c.mtp           = false;
		v.push_back({"HF F32 kimi_k2: NoPE, SwiGLU limit, tied embeddings, every layer MoE", c, QuantKind::None, false});
	}
	return v;
}

/* Runs `prompts` through submit_batch_request() / step_batch() on one engine; out[i] is request i's final stats. */
int run_batched(const EngineOptions &opts, const std::vector<std::vector<int32_t>> &prompts, uint32_t max_tokens,
		std::vector<RunStats> &out, std::string *err)
{
	DualGpuEngine eng;
	int rc = eng.init(opts, err);
	if (rc != 0)
		return rc;
	const size_t n = prompts.size();
	out.assign(n, RunStats{});
	std::vector<int> rcs(n, -1);
	size_t done = 0u;
	for (size_t i = 0u; i < n; i++) {
		BatchSubmitItem item{};
		item.req.prompt_ids = prompts[i];
		item.req.max_tokens = max_tokens;
		item.on_done = [&, i](int cb_rc, const RunStats &st, const std::string &cb_err) {
			rcs[i] = cb_rc;
			out[i] = st;
			if (cb_rc != 0 && err)
				*err = cb_err;
			done++;
		};
		rc = eng.submit_batch_request(std::move(item));
		if (rc != 0)
			return rc;
	}
	std::string step_err;
	while (done < n) {
		if (!eng.step_batch(&step_err, false) && done < n) {
			if (err)
				*err = step_err.empty() ? "the batch stalled" : step_err;
			return -EIO;
		}
	}
	for (size_t i = 0u; i < n; i++)
		if (rcs[i] != 0)
			return rcs[i];
	return 0;
}

const char *device_name(GpuChoice g)
{
	return g == GpuChoice::Metal ? "metal" : g == GpuChoice::Hip ? "hip" : "cpu";
}

void test_engine_metal_cpu_topologies()
{
	TempDir td("engine_topo");
	const std::vector<EngineVariant> variants = engine_variants();
	constexpr double kTol = 5e-3, kTolF16Wire = 1e-2; /* the FP16 kv_b cache of MetalBackend is ~1e-3 of the logits */
	uint64_t mtp_drafted = 0u, mtp_accepted = 0u;
	for (size_t vi = 0u; vi < variants.size(); vi++) {
		const EngineVariant &V = variants[vi];
		const std::string tag  = V.name;
		EngineModel em;
		if (!make_engine_model(V.cfg, 7000u + static_cast<uint32_t>(vi), V.qk, V.gguf, td, "m" + std::to_string(vi), em))
			return;
		constexpr uint32_t kPrompt = 20u;
		const std::vector<int32_t> prompt = rand_tokens(700u + static_cast<uint32_t>(vi), kPrompt, V.cfg.vocab);

		RunStats ref;
		const EngineOptions cpu = engine_opts(em.path, ExecMode::SingleCpu);
		if (!engine_run(cpu, prompt, ref, tag + " / single-cpu"))
			return;
		CHECK(ref.generated_ids.size() == cpu.max_tokens, "single-cpu generates every requested token");
		if (!greedy_is_decisive(em.path, prompt, ref, 1.5e-2, tag))
			return;

		/* single-metal: scalar kernels, then the matrix-core path (decompressed FlashAttention prefill) */
		for (MatmulPath mp : {MatmulPath::Scalar, MatmulPath::Wmma}) {
			EngineOptions o = engine_opts(em.path, kPrimarySingle, kPrimaryGpu, kPrimaryGpu);
			o.matmul_path   = mp;
			const std::string what = tag + " / single-" + device_name(kPrimaryGpu) + " [" + matmul_path_name(mp) + "]";
			RunStats st;
			if (!engine_run(o, prompt, st, what) || !same_generation(st, ref, kTol, what))
				return;
		}

		/* layer-split: both directions with an explicit cut, the automatic cut, and the FP16 hidden-state wire */
		struct LsCase { GpuChoice a, b; uint32_t split; bool f32; };
		const LsCase ls_cases[] = {
			{kPrimaryGpu, kPartnerGpu, 1u, true},
			{kPartnerGpu, kPrimaryGpu, 0u, true},
			{kPrimaryGpu, kPartnerGpu, 1u, false},
		};
		for (const LsCase &k : ls_cases) {
			EngineOptions o = engine_opts(em.path, ExecMode::LayerSplit, k.a, k.b);
			o.split_layer   = k.split;
			o.wire_f32      = k.f32;
			const std::string what = tag + " / layer-split " + device_name(k.a) + "->" + device_name(k.b) +
						 (k.split == 0u ? " (auto cut)" : "") + (k.f32 ? "" : " (FP16 wire)");
			RunStats st;
			if (!engine_run(o, prompt, st, what) || !same_generation(st, ref, k.f32 ? kTol : kTolF16Wire, what))
				return;
			CHECK(st.handoff_count > 0u, "layer-split hands the residual across the devices");
		}

		/* expert-split: Metal trunk + CPU worker, CPU trunk + Metal worker (automatic ratio), FP16 wire */
		struct EsCase { GpuChoice a, b; float ratio; bool f32; };
		const EsCase es_cases[] = {
			{kPrimaryGpu, kPartnerGpu, 0.375f, true},
			{kPartnerGpu, kPrimaryGpu, 0.0f, true},
			{kPrimaryGpu, kPartnerGpu, 0.375f, false},
		};
		for (const EsCase &k : es_cases) {
			EngineOptions o = engine_opts(em.path, ExecMode::ExpertSplit, k.a, k.b);
			o.expert_ratio  = k.ratio;
			o.wire_f32      = k.f32;
			const std::string what = tag + " / expert-split " + device_name(k.a) + "+" + device_name(k.b) +
						 (k.ratio == 0.0f ? " (auto ratio)" : "") + (k.f32 ? "" : " (FP16 wire)");
			RunStats st;
			if (!engine_run(o, prompt, st, what) || !same_generation(st, ref, k.f32 ? kTol : kTolF16Wire, what))
				return;
			CHECK(st.expert_split_count == 3u, "3 of the 8 routed experts live on the worker");
			CHECK(st.expert_split_active_layers > 0u, "the worker serves routed experts");
			if (V.cfg.first_dense > 0u)
				CHECK(st.expert_split_skip_layers > 0u, "the leading dense layers run on the trunk alone");
		}

		/* prefill-decode: Metal prefills for the CPU and the CPU for Metal (overlapped pass, then chunked prefill) */
		for (int dir = 0; dir < 2; dir++) {
			EngineOptions o = engine_opts(em.path, ExecMode::PrefillDecode,
						      dir == 0 ? kPrimaryGpu : kPartnerGpu,
						      dir == 0 ? kPartnerGpu : kPrimaryGpu);
			o.prefill_chunk = (dir == 0) ? 64u : 6u;
			const std::string what = tag + " / prefill-decode " +
						 device_name(dir == 0 ? kPrimaryGpu : kPartnerGpu) + "->" +
						 device_name(dir == 0 ? kPartnerGpu : kPrimaryGpu) +
						 (dir == 1 ? ", chunked" : "");
			RunStats st;
			if (!engine_run(o, prompt, st, what) || !same_generation(st, ref, kTol, what))
				return;
			CHECK(st.state_transfer_bytes ==
				      static_cast<size_t>(V.cfg.layers) * kPrompt * V.cfg.row_elems() * sizeof(uint16_t),
			      "prefill-decode streams one latent K row per token per layer and no V rows");
		}

		/* native MTP: a Metal target with a CPU drafter, the reverse with a standalone checkpoint, Metal on both */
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
				const std::string what = tag + " / native MTP " + device_name(k.target) + " target, " + device_name(k.draft) +
							 " drafter" + (k.standalone ? " (standalone checkpoint)" : "") +
							 (k.chunk != 64u ? " (chunked prefill)" : "");
				RunStats st;
				if (!engine_run(o, prompt, st, what) || !same_generation(st, ref, kTol, what))
					return;
				CHECK(st.spec_zero_replay, "an attention-only target speculates without replay");
				CHECK(st.spec_rounds > 0u && st.spec_drafted > 0u, "the MTP block drafted tokens");
				mtp_drafted += st.spec_drafted;
				mtp_accepted += st.spec_accepted;
			}
		}
	}
	if (!(mtp_accepted > 0u && mtp_accepted < mtp_drafted)) {
		std::fprintf(stderr,
			     "[FAIL] the MTP runs must accept some drafts and reject others (verification, KV refresh and rollback), "
			     "got %llu of %llu\n",
			     static_cast<unsigned long long>(mtp_accepted), static_cast<unsigned long long>(mtp_drafted));
		g_fails++;
		return;
	}
	std::printf("  [PASS] DualGpuEngine MLA %s: %s / layer-split / expert-split / prefill-decode / native MTP == "
		    "single-cpu (%zu checkpoints; MTP accepted %llu of %llu drafts)\n",
		    kPairLabel, kSingleLabel, variants.size(), static_cast<unsigned long long>(mtp_accepted),
		    static_cast<unsigned long long>(mtp_drafted));
}

void test_engine_metal_cpu_batched_slots()
{
	TempDir td("engine_batch");
	SynthCfg c;
	EngineModel em;
	if (!make_engine_model(c, 7300u, QuantKind::None, true, td, "m", em))
		return;
	const uint32_t lens[4] = {6u, 21u, 3u, 35u};
	std::vector<std::vector<int32_t>> prompts;
	for (uint32_t i = 0u; i < 4u; i++)
		prompts.push_back(rand_tokens(730u + i, lens[i], c.vocab));
	constexpr uint32_t kTokens = 6u;

	EngineOptions one = engine_opts(em.path, ExecMode::SingleCpu);
	one.max_tokens    = kTokens;
	one.prefill_chunk = 4u; /* chunked prefill interleaves with the other slots' decode steps */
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
		o.split_layer    = 1u;
		o.expert_ratio   = 0.375f;
		o.draft_mode     = DraftMode::Mtp; /* four requests at once decode batched on the target */
		std::vector<RunStats> st;
		std::string err;
		const int rc = run_batched(o, prompts, kTokens, st, &err);
		if (rc != 0) {
			std::fprintf(stderr, "[FAIL] batched %s: engine returned %d (%s)\n", k.name, rc, err.c_str());
			g_fails++;
			return;
		}
		for (size_t i = 0u; i < prompts.size(); i++)
			if (!same_generation(st[i], ref[i], 5e-3, std::string("batched ") + k.name + " slot " + std::to_string(i)))
				return;
	}
	std::printf("  [PASS] DualGpuEngine MLA batched decode over 4 slots on %s topologies == single-slot CpuRefBackend\n", kPairLabel);
}

/* Every pooling mode of embed_sequence() on `o` is within tol * max(1, max|reference|) of the CPU engine's. */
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
			std::fprintf(stderr, "[FAIL] %s / %s embedding differs from the CPU engine's by %.3e (limit %.3e)\n",
				     what.c_str(), kPools[k].name, worst, tol * scale);
			g_fails++;
			return false;
		}
	}
	return true;
}

void test_engine_metal_cpu_embeddings()
{
	TempDir td("engine_embed");
	SynthCfg c;
	EngineModel em;
	if (!make_engine_model(c, 7600u, QuantKind::None, true, td, "m", em))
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
		{"single-gpu", kPrimarySingle, kPrimaryGpu, kPrimaryGpu, 1u, 64u},
		{"single-gpu, chunked prefill", kPrimarySingle, kPrimaryGpu, kPrimaryGpu, 1u, 6u},
		{"layer-split primary->partner", ExecMode::LayerSplit, kPrimaryGpu, kPartnerGpu, 1u, 64u},
		{"layer-split partner->primary (auto cut), chunked prefill", ExecMode::LayerSplit, kPartnerGpu, kPrimaryGpu, 0u, 6u},
		{"expert-split primary+partner", ExecMode::ExpertSplit, kPrimaryGpu, kPartnerGpu, 1u, 64u},
		{"prefill-decode primary->partner", ExecMode::PrefillDecode, kPrimaryGpu, kPartnerGpu, 1u, 64u},
		{"native MTP primary target", ExecMode::Speculative, kPrimaryGpu, kPartnerGpu, 1u, 64u},
	};
	for (const Case &k : cases) {
		EngineOptions o = engine_opts(em.path, k.mode, k.a, k.b);
		o.split_layer   = k.split;
		o.prefill_chunk = k.chunk;
		o.expert_ratio  = 0.375f;
		o.draft_mode    = DraftMode::Mtp;
		if (!embeddings_close_to_cpu(o, prompt, ref, 5e-3, k.name))
			return;
	}
	std::printf("  [PASS] DualGpuEngine MLA embeddings: %s topologies pool the CPU engine's final hidden states\n", kPairLabel);
}

void test_engine_metal_cpu_prefix_sharing()
{
	TempDir td("engine_prefix");
	SynthCfg c; /* an MTP block is present: the speculative half below snapshots it */
	EngineModel em;
	if (!make_engine_model(c, 7500u, QuantKind::None, true, td, "m", em))
		return;
	/* B shares A's first 33 tokens: two full 16-token latent blocks plus one more token. */
	const std::vector<int32_t> a = rand_tokens(750u, 40u, c.vocab);
	std::vector<int32_t> b(a.begin(), a.begin() + 33u);
	const std::vector<int32_t> tail = rand_tokens(751u, 7u, c.vocab);
	b.insert(b.end(), tail.begin(), tail.end());

	EngineOptions cpu = engine_opts(em.path, ExecMode::SingleCpu);
	cpu.max_tokens    = 6u;
	RunStats ref_a, ref_b;
	if (!engine_run(cpu, a, ref_a, "cold A") || !greedy_is_decisive(em.path, a, ref_a, 1.5e-2, "cold A") ||
	    !engine_run(cpu, b, ref_b, "cold B") || !greedy_is_decisive(em.path, b, ref_b, 1.5e-2, "cold B"))
		return;

	/* Metal pins A's sealed latent blocks for B, with no host snapshot cache involved. */
	{
		EngineOptions o = engine_opts(em.path, kPrimarySingle, kPrimaryGpu, kPrimaryGpu);
		o.max_tokens    = 6u;
		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(o, &err) == 0, "single-metal init");
		RunStats sa, sb;
		CHECK(eng.generate(a, o.max_tokens, sa, nullptr, &err) == 0, "generate A");
		CHECK(!sa.prefix_cache_hit, "the first request finds nothing to share");
		CHECK(eng.generate(b, o.max_tokens, sb, nullptr, &err) == 0, "generate B");
		CHECK(sb.prefix_cache_hit && sb.cached_prompt_tokens == 32u && sb.prefill_tokens_computed == 8u,
		      "B reuses the two sealed latent blocks and prefills only the other 8 tokens");
		CHECK(eng.kv_pool_stats().pool.shared_block_hits >= 2u, "the pool counted two shared blocks");
		if (!same_generation(sa, ref_a, 5e-3, "Metal A") || !same_generation(sb, ref_b, 5e-3, "Metal B over shared blocks"))
			return;
	}

	/* Metal target + CPU MTP drafter: B continues A's exact history from a host snapshot (latent KV, MTP cache, boundary hidden). */
	{
		EngineOptions o      = engine_opts(em.path, ExecMode::Speculative, kPrimaryGpu, kPartnerGpu);
		o.draft_mode         = DraftMode::Mtp;
		o.max_tokens         = 7u;
		o.prefix_cache_slots = 4u;
		o.prefix_cache_mb    = 64u;
		const std::vector<int32_t> a2 = rand_tokens(760u, 20u, c.vocab);
		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(o, &err) == 0, "native MTP init");
		RunStats sa;
		CHECK(eng.generate(a2, o.max_tokens, sa, nullptr, &err) == 0, "generate A");
		CHECK(sa.spec_rounds > 0u, "A decoded speculatively");
		CHECK(eng.prefix_cache_stats().entries >= 1u, "the finished request left a snapshot behind");
		std::vector<int32_t> b2 = a2;
		b2.insert(b2.end(), sa.generated_ids.begin(), sa.generated_ids.end());
		const std::vector<int32_t> tail2 = rand_tokens(761u, 4u, c.vocab);
		b2.insert(b2.end(), tail2.begin(), tail2.end());
		RunStats sb;
		CHECK(eng.generate(b2, 6u, sb, nullptr, &err) == 0, "generate B");
		CHECK(sb.prefix_cache_hit && sb.cached_prompt_tokens == a2.size() + sa.generated_ids.size() - 1u,
		      "B restores the latent KV, the MTP cache and the boundary hidden state of A's snapshot");
		EngineOptions cold = engine_opts(em.path, ExecMode::SingleCpu);
		cold.max_tokens    = 6u;
		RunStats ref_b2;
		if (!engine_run(cold, b2, ref_b2, "cold B (snapshot continuation)") ||
		    !greedy_is_decisive(em.path, b2, ref_b2, 1.5e-2, "cold B (snapshot continuation)") ||
		    !same_generation(sb, ref_b2, 5e-3, "B restored from a snapshot"))
			return;
	}
	std::printf("  [PASS] DualGpuEngine MLA prefix sharing: %s CoW over latent blocks and host snapshots through native MTP\n", kPrimaryName);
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
	id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
	if (dev == nil) {
		std::printf("No Metal device available; skipping.\n");
		return 0;
	}
	{
		Gpu g;
		g.dev   = dev;
		g.queue = [dev newCommandQueue];
		g.lib   = load_test_metal_library(dev);
		if (g.lib == nil || g.queue == nil) {
			std::fprintf(stderr, "[FAIL] cannot create the Metal library or queue\n");
			return 1;
		}
		test_rope_kernel(g);
		test_commit_kernel(g);
		test_absorb_kernels(g);
		test_decode_splitk(g);
		test_prefill_flash(g);
		test_router_kernel(g);
		test_swiglu_kernels(g);
		[g.lib release];
		[g.queue release];
	}
	[dev release];
#endif

	test_metal_matches_cpu_variants();
	test_batched_slots_are_isolated();
	test_snapshot_and_prefix_sharing();
	test_embedded_mtp();
	test_expert_split_matches_monolithic();
	test_layer_state_transfer();
	test_long_context_split_k();
	test_kv_cache_types_and_limits();
#ifndef CINDER_LIVE_HIP_TEST
	test_metal_extended_kv_types();
#endif
	test_engine_metal_cpu_topologies();
	test_engine_metal_cpu_batched_slots();
	test_engine_metal_cpu_prefix_sharing();
	test_engine_metal_cpu_embeddings();
#ifdef CINDER_LIVE_HIP_TEST
	}
#endif
	if (g_fails) {
		std::printf("%s: %d FAILED\n", kPrimarySuiteTag, g_fails);
		return 1;
	}
	std::printf("=== ALL %s PASSED ===\n", kPrimarySuiteTag);
	return 0;
}
