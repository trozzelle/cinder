/*
 * Cinder engine: tests/test_engine_inkling2_hip_mock.cpp
 *
 * Offline unit & ASan/UBSan tests for the Inkling 2 (inkling2_loop) R9700 HIP backend over
 * build/test_mock_hip.dylib (no GPU: the mock records launches and copies and checks allocation
 * hygiene, it never executes a kernel):
 *   1. library / HSACO load failures and symbol-lookup rollback (every resolved kernel name,
 *      including the fused Inkling 2 kernels and the grouped SiTU matrix-core kernels, is looked up
 *      exactly once and rolls back cleanly),
 *   2. weight upload (<= 128 MiB synchronized host-to-device chunks: exact chunk count, destination
 *      offsets and total bytes of a > 256 MiB plane, failure rollback), per-slot state and scratch
 *      allocation with injected allocation failures (zero leaked allocations, no hipFree while work
 *      is in flight),
 *   3. launch structure of a full forward (decode, chunked prefill past the sliding window, batched
 *      decode): kernel counts, launch geometry and decoded kernel arguments per visit, including the
 *      fused depth mix + RMSNorm, the single-launch bank copy and the decode Q/K/R/V + KV commit,
 *   4. token-grouped SiTU matrix-core MoE prefill (n_tokens >= 8): sort / gather / grouped gate+up /
 *      grouped down / un-group sequence, per-token kernels for decode and the scalar matmul path,
 *   5. visit-aware layer-split (Inkling2BoundaryState transport, exact boundary-shape validation)
 *      and expert-split (4-stage split MoE, experts_only slices) primitives,
 *   6. -ENOTSUP / -EINVAL contract of every unsupported format, range, slice and size,
 *   7. NVFP4 and K-/I-quant (Q2_K, Q3_K, IQ3_XXS, IQ3_S, IQ4_XS) dispatch, SiTU gate-up and grouped SiTU
 *      gate-up dispatch in the GGML HIP registry (kernel selection, geometry, argument order, per-layer
 *      veto, -ENOTSUP for formats without a handler),
 *   8. scheduler wiring: single-hip on an Inkling 2 model runs the Inkling 2 HIP backend.
 */

#include "backend/common/backend.h"
#include <macrdna/metal.h>
#include <macrdna/metal_hip.h>
#include "fit/cli_options.h"
#include "backend/hip/hip_graph_cache.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "modalities/inkling2/inkling2_model.h"
#include "harness/mock_hip.h"
#include "formats/model_store.h"
#include "core/moe_grouping.h"
#include "quant/quant_format.h"
#include "runtime/scheduler/scheduler.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                          \
	do {                                                                                 \
		if (!(cond)) {                                                               \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
			g_failures++;                                                        \
			return;                                                              \
		}                                                                            \
	} while (0)

#define CHECK_EQ(actual, expected)                                                                   \
	do {                                                                                         \
		const long long a_ = static_cast<long long>(actual);                                 \
		const long long e_ = static_cast<long long>(expected);                               \
		if (a_ != e_) {                                                                      \
			std::fprintf(stderr, "FAIL %s:%d: %s == %s (actual %lld, expected %lld)\n",  \
				     __FILE__, __LINE__, #actual, #expected, a_, e_);                \
			g_failures++;                                                                \
			return;                                                                      \
		}                                                                                    \
	} while (0)

/* Helper variants of the checks for functions returning bool: report, count and fail the helper. */
#define REQUIRE(cond)                                                                        \
	do {                                                                                 \
		if (!(cond)) {                                                               \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
			g_failures++;                                                        \
			return false;                                                        \
		}                                                                            \
	} while (0)

#define REQUIRE_EQ(actual, expected)                                                                 \
	do {                                                                                         \
		const long long a_ = static_cast<long long>(actual);                                 \
		const long long e_ = static_cast<long long>(expected);                               \
		if (a_ != e_) {                                                                      \
			std::fprintf(stderr, "FAIL %s:%d: %s == %s (actual %lld, expected %lld)\n",  \
				     __FILE__, __LINE__, #actual, #expected, a_, e_);                \
			g_failures++;                                                                \
			return false;                                                                \
		}                                                                                    \
	} while (0)

/* -------------------------------------------------------------------------- */
/* Mock handle                                                                 */
/* -------------------------------------------------------------------------- */

struct Mock {
	mock_hip_state *(*get_state)()                          = nullptr;
	void (*reset_state)()                                   = nullptr;
	const char *(*function_name)(int)                       = nullptr;
	int (*set_signature)(const char *, const char *)        = nullptr;
};

Mock g_mock;

mock_hip_state *st() { return g_mock.get_state(); }

struct TempFile {
	std::string path;
	TempFile()
	{
		char tmpl[] = "/tmp/cinder_ink2_hip_mock_XXXXXX";
		const int fd = ::mkstemp(tmpl);
		if (fd >= 0) {
			::close(fd);
			path = tmpl;
		}
	}
	~TempFile()
	{
		if (!path.empty())
			::unlink(path.c_str());
	}
	bool write_bytes(const void *data, size_t n) const
	{
		std::ofstream f(path, std::ios::binary | std::ios::trunc);
		f.write(static_cast<const char *>(data), static_cast<std::streamsize>(n));
		return f.good();
	}
};

/* Kernel ABI contract: one char per parameter ('p' pointer, 'u' u32, 'i' i32, 'Q' u64, 'f' f32). */
struct KernelSig {
	const char *name;
	const char *sig;
};

/*
 * Parameter indices of the kernels that address the paged KV cache of a visit. Position p of a slot lives in
 * physical block (Ring != 0 ? RingBase + (p >> 4) % Ring : Table[p >> 4]) of the visit's [block][Hkv][16][row
 * bytes] K / V arrays; TypeK / TypeV are the KvCacheType codes (0 F16, 1 Q8_0, 2 Q4_0) and RowK / RowV the bytes
 * of one head's row in that format. Each namespace pairs the indices with the signature string the mock decodes
 * the launch with, and Count must equal that string's length.
 */
namespace prep { /* ink2_qkrv_prep: chunk Q / R / K / V preparation, K / V leave as staged rows in the cache format */
enum Arg { Q, Rel, K, V, QClip, RelClip, KOut, VOut, H, Hkv, Hd, R, Pos, Tau, Floor, TypeK, TypeV, RowK, RowV,
	   Alpha, QkClip, RelThr, Eps, Count };
constexpr const char *kSig = "ppppppppuuuuuuuuuuuffff";
static_assert(std::char_traits<char>::length(kSig) == Count, "ink2_qkrv_prep signature");
} /* namespace prep */

namespace commit { /* ink2_qkrv_kv_commit: decode Q / R / K / V preparation fused with the paged KV commit */
enum Arg { Q, Rel, K, V, QClip, RelClip, KCache, VCache, Table, H, Hkv, Hd, R, Pos, Tau, Floor, TypeK, TypeV,
	   RowK, RowV, Ring, RingBase, Alpha, QkClip, RelThr, Eps, Count };
constexpr const char *kSig = "pppppppppuuuuuuuuuuuuuffff";
static_assert(std::char_traits<char>::length(kSig) == Count, "ink2_qkrv_kv_commit signature");
} /* namespace commit */

namespace commit_ind { /* ink2_qkrv_kv_commit_ind: the same with the position read from the DecodeStepArgs */
enum Arg { Q, Rel, K, V, QClip, RelClip, KCache, VCache, Table, Step, H, Hkv, Hd, R, Tau, Floor, TypeK, TypeV,
	   RowK, RowV, Ring, RingBase, Alpha, QkClip, RelThr, Eps, Count };
constexpr const char *kSig = "ppppppppppuuuuuuuuuuuuffff";
static_assert(std::char_traits<char>::length(kSig) == Count, "ink2_qkrv_kv_commit_ind signature");
} /* namespace commit_ind */

namespace attn { /* ink2_attention: keys >= CacheEnd come from the staged chunk rows, the others from the cache */
enum Arg { Q, Rel, Sink, Gate, KChunk, VChunk, KCache, VCache, RelBias, Out, Table, H, Hkv, Hd, R, Pos, Window,
	   CacheEnd, TypeK, TypeV, RowK, RowV, Ring, RingBase, Extent, Count };
constexpr const char *kSig = "pppppppppppuuuuuuuuuuuuuu";
static_assert(std::char_traits<char>::length(kSig) == Count, "ink2_attention signature");
} /* namespace attn */

namespace attn_ind { /* ink2_attention_ind: single-token attention over the cache, position from the step args */
enum Arg { Q, Rel, Sink, Gate, KCache, VCache, RelBias, Out, Table, Step, H, Hkv, Hd, R, Window, TypeK, TypeV,
	   RowK, RowV, Ring, RingBase, Extent, Count };
constexpr const char *kSig = "ppppppppppuuuuuuuuuuuu";
static_assert(std::char_traits<char>::length(kSig) == Count, "ink2_attention_ind signature");
} /* namespace attn_ind */

namespace kvc { /* ink2_kv_commit: staged chunk rows [T0, T0 + NWrite) -> the paged cache */
enum Arg { KChunk, VChunk, KCache, VCache, Table, Hkv, RowK, RowV, Ring, RingBase, Pos, T0, NWrite, Count };
constexpr const char *kSig = "pppppuuuuuuuu";
static_assert(std::char_traits<char>::length(kSig) == Count, "ink2_kv_commit signature");
} /* namespace kvc */

const KernelSig kInk2Sigs[] = {
	{"ink2_rmsnorm",        "pppuuf"},
	{"ink2_mix",            "pQuppppQuuuff"},
	{"ink2_copy_bank",      "ppQuu"},
	{"ink2_ctrl_concat",    "pppuuf"},
	{"ink2_ctrl_apply",     "pppppu"},
	{"ink2_conv",           "pppppuuuu"},
	{"ink2_qkrv_prep",      prep::kSig},
	{"ink2_qkrv_kv_commit", commit::kSig},
	{"ink2_attention",      attn::kSig},
	{"ink2_kv_commit",      kvc::kSig},
	{"ink2_residual_merge", "ppuu"},
	{"ink2_router",         "pppppuuuf"},
	{"ink2_softcap",        "pQf"},
};

/* Token-grouped MoE prefill and shared-slab wire kernels the backend resolves next to the Inkling 2 ones. */
const KernelSig kSupportSigs[] = {
	{"moe_group_tokens",            "ppppppuuuu"},
	{"moe_gather_sorted_x",         "ppppuu"},
	{"moe_ungroup_weighted_reduce", "ppppuuu"},
	{"pack_fp32_to_fp16",           "ppQu"},
	{"unpack_fp16_to_fp32",         "ppQu"},
	{"add_fp16_to_fp32",            "ppQu"},
	{"add_residual",                "ppu"},
};

/*
 * Indirect decode kernels the HIP Graph path launches instead of ink2_qkrv_kv_commit / ink2_attention: the position
 * is read from the device-side DecodeStepArgs (the Step pointer), not passed as a scalar.
 */
const KernelSig kInk2IndSigs[] = {
	{"ink2_qkrv_kv_commit_ind", commit_ind::kSig},
	{"ink2_attention_ind",      attn_ind::kSig},
};

const char *const kGgmlTags[17] = {"f32", "f16", "bf16", "q4_0", "q5_0", "q5_1", "q8_0", "q4_k", "q5_k",
				   "q6_k", "iq4_nl", "nvfp4", "q2_k", "q3_k", "iq3_xxs", "iq3_s", "iq4_xs"};

std::map<std::string, std::string> g_sig_of; /* kernel name -> signature, for launch-shape comparisons */

void set_sig(const std::string &name, const char *sig)
{
	g_mock.set_signature(name.c_str(), sig);
	g_sig_of[name] = sig;
}

void register_signatures()
{
	for (const auto &k : kInk2Sigs)
		set_sig(k.name, k.sig);
	for (const auto &k : kSupportSigs)
		set_sig(k.name, k.sig);
	for (const auto &k : kInk2IndSigs)
		set_sig(k.name, k.sig);
	set_sig("embed_lookup", "pppuuuui");
	for (const char *tag : kGgmlTags) {
		set_sig(std::string("matmul_") + tag, "ppppuuuuu");
		set_sig(std::string("matmul_") + tag + "_wmma", "ppppuuuuu");
		set_sig(std::string("moe_gate_up_situ_") + tag, "pppppuuuuuuuQQff");
		set_sig(std::string("moe_down_weighted_reduce_") + tag, "pppppuuuuuuuQ");
		set_sig(std::string("moe_grouped_gate_up_situ_") + tag + "_wmma", "ppppppuuuuQQff");
		set_sig(std::string("moe_grouped_down_") + tag + "_wmma", "pppppuuuQ");
	}
}

/* -------------------------------------------------------------------------- */
/* Launch log helpers                                                          */
/* -------------------------------------------------------------------------- */

struct Launch {
	std::string        name;
	unsigned int       g[3] = {0u, 0u, 0u};
	unsigned int       b[3] = {0u, 0u, 0u};
	int                n_args = 0;
	unsigned long long a[MOCK_HIP_MAX_ARGS] = {};

	float f(int i) const
	{
		const uint32_t bits = static_cast<uint32_t>(a[i]);
		float v;
		std::memcpy(&v, &bits, sizeof(v));
		return v;
	}
};

/* A launch or graph-node record as a plain value. */
Launch to_launch(const mock_hip_launch_record &r)
{
	Launch l;
	l.name = r.name;
	l.g[0] = r.gx; l.g[1] = r.gy; l.g[2] = r.gz;
	l.b[0] = r.bx; l.b[1] = r.by; l.b[2] = r.bz;
	l.n_args = r.n_args;
	for (int k = 0; k < r.n_args; k++)
		l.a[k] = r.args[k];
	return l;
}

/* Launches recorded since log entry `first` (0: since the last log clear). */
std::vector<Launch> launches(int first = 0)
{
	std::vector<Launch> out;
	const mock_hip_state *s = st();
	for (int i = first; i < s->launch_log_count; i++)
		out.push_back(to_launch(s->launch_log[i]));
	return out;
}

/* Kernel nodes recorded into HIP Graph captures since the graph-node log was last cleared. */
std::vector<Launch> graph_nodes()
{
	std::vector<Launch> out;
	const mock_hip_state *s = st();
	for (int i = 0; i < s->graph_node_log_count; i++)
		out.push_back(to_launch(s->graph_node_log[i]));
	return out;
}

std::vector<const Launch *> by_name(const std::vector<Launch> &all, const std::string &name)
{
	std::vector<const Launch *> out;
	for (const auto &l : all) {
		if (l.name == name)
			out.push_back(&l);
	}
	return out;
}

int count_prefix(const std::vector<Launch> &all, const std::string &prefix)
{
	int n = 0;
	for (const auto &l : all) {
		if (l.name.compare(0u, prefix.size(), prefix) == 0)
			n++;
	}
	return n;
}

/* Same kernel, geometry and non-pointer arguments (pointers differ between two backends' allocations). */
bool same_shape(const Launch &a, const Launch &b)
{
	if (a.name != b.name || a.n_args != b.n_args)
		return false;
	for (int i = 0; i < 3; i++) {
		if (a.g[i] != b.g[i] || a.b[i] != b.b[i])
			return false;
	}
	const auto it = g_sig_of.find(a.name);
	if (it == g_sig_of.end())
		return true;
	for (int i = 0; i < a.n_args; i++) {
		if (it->second[static_cast<size_t>(i)] != 'p' && a.a[i] != b.a[i])
			return false;
	}
	return true;
}

/* The kernels that only move a boundary / partial sum over the shared slab. */
bool is_wire_kernel(const std::string &name)
{
	return name == "pack_fp32_to_fp16" || name == "unpack_fp16_to_fp32" || name == "add_fp16_to_fp32" ||
	       name == "add_residual";
}

std::vector<Launch> without_wire_kernels(const std::vector<Launch> &all)
{
	std::vector<Launch> out;
	for (const Launch &l : all) {
		if (!is_wire_kernel(l.name))
			out.push_back(l);
	}
	return out;
}

/* -------------------------------------------------------------------------- */
/* Tiny synthetic checkpoint (same architecture and dimensions as the CPU test) */
/* -------------------------------------------------------------------------- */

constexpr uint32_t kD = 64, kH = 4, kHkv = 2, kHd = 16, kRel = 4;
constexpr uint32_t kLayers = 6, kBlock = 2, kLoopStart = 2, kLoopEnd = 4, kPasses = 3;
constexpr uint32_t kWindow = 4, kExtent = 6, kConv = 4, kExperts = 8, kTopK = 2, kFf = 64;
constexpr uint32_t kRank = 8, kVocab = 40, kVocabPad = 48, kLogFloor = 4;
constexpr uint32_t kTypeF32 = 0u, kTypeQ8_0 = 8u, kTypeBf16 = 30u, kTypeNvfp4 = 40u;
constexpr uint32_t kVisits = kLayers + (kPasses - 1u) * (kLoopEnd - kLoopStart); /* 10 */
constexpr uint32_t kQd = kH * kHd, kKvd = kHkv * kHd;

/*
 * Layer geometry of a synthetic checkpoint: prelude [0, loop_start), core [loop_start, loop_end), coda; head_dim is
 * 16 unless the checkpoint exercises a quantized KV cache, whose rows need a multiple of 32.
 */
struct Geo {
	uint32_t layers, loop_start, loop_end;
	uint32_t head_dim = kHd;
};
constexpr uint32_t kHd32 = 32u;
constexpr Geo kGeoDefault{kLayers, kLoopStart, kLoopEnd}; /* the loop core is one attention-residual block */
constexpr Geo kGeoTwoBlock{8u, 2u, 6u};                   /* the core spans two blocks: a non-empty loop bank */
constexpr Geo kGeoThreeBlock{10u, 2u, 8u};               /* the core spans three blocks: a bank of two blocks */
constexpr Geo kGeoHd32{kLayers, kLoopStart, kLoopEnd, kHd32}; /* head_dim 32: every KV cache type fits */
/* Differs from the depth-mix / controller epsilon (1e-6) so a swapped epsilon changes a decoded argument. */
constexpr float kFixtureRmsEps = 1e-5f;

bool is_swa_layer(uint32_t l) { return ((l + 1u) % 2u) != 0u; }
bool nvfp4_layer(uint32_t l) { return l < 4u; }

class GgufWriter {
public:
	void u32(const std::string &k, uint32_t v) { scalar(k, 4u, &v, 4u); }
	void f32(const std::string &k, float v) { scalar(k, 6u, &v, 4u); }
	void boolean(const std::string &k, bool v)
	{
		uint8_t b = v ? 1u : 0u;
		scalar(k, 7u, &b, 1u);
	}
	void str(const std::string &k, const std::string &s)
	{
		Kv e{k, 8u, {}};
		app64(e.raw, s.size());
		e.raw.insert(e.raw.end(), s.begin(), s.end());
		kvs_.push_back(std::move(e));
	}
	void u32_arr(const std::string &k, const std::vector<uint32_t> &v)
	{
		Kv e{k, 9u, {}};
		app32(e.raw, 4u);
		app64(e.raw, v.size());
		for (uint32_t x : v)
			app32(e.raw, x);
		kvs_.push_back(std::move(e));
	}
	void bool_arr(const std::string &k, const std::vector<bool> &v)
	{
		Kv e{k, 9u, {}};
		app32(e.raw, 7u);
		app64(e.raw, v.size());
		for (bool x : v)
			e.raw.push_back(x ? 1u : 0u);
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
	void tensor(const std::string &name, std::vector<uint64_t> dims, uint32_t type,
		    std::vector<uint8_t> bytes)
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
			f.write(reinterpret_cast<const char *>(t.bytes.data()),
				static_cast<std::streamsize>(t.bytes.size()));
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

/* Payloads: the mock never decodes them, so deterministic constants are enough. */
std::vector<uint8_t> f32s(size_t n, float v)
{
	std::vector<uint8_t> b(n * 4u);
	for (size_t i = 0u; i < n; i++)
		std::memcpy(b.data() + i * 4u, &v, 4u);
	return b;
}
std::vector<uint8_t> raw_bytes(size_t n) { return std::vector<uint8_t>(n, 0u); }
std::vector<uint8_t> f32_bytes(const std::vector<float> &v)
{
	std::vector<uint8_t> b(v.size() * 4u);
	std::memcpy(b.data(), v.data(), b.size());
	return b;
}
size_t q8_bytes(size_t elems) { return elems / 32u * 34u; }
size_t nvfp4_bytes(size_t elems) { return elems / 64u * 36u; }

bool write_model(const std::string &path, const Geo &g = kGeoDefault,
		 const std::vector<float> *down_scales = nullptr)
{
	GgufWriter w;
	const std::string a = "inkling2_loop.";
	w.str("general.architecture", "inkling2_loop");
	w.u32(a + "block_count", g.layers);
	w.u32(a + "context_length", 4096u);
	w.u32(a + "embedding_length", kD);
	w.u32(a + "feed_forward_length", kFf);
	w.u32_arr(a + "attention.head_count", std::vector<uint32_t>(g.layers, kH));
	w.u32_arr(a + "attention.head_count_kv", std::vector<uint32_t>(g.layers, kHkv));
	w.f32(a + "attention.layer_norm_rms_epsilon", kFixtureRmsEps);
	w.u32(a + "expert_count", kExperts);
	w.u32(a + "expert_used_count", kTopK);
	w.u32(a + "attention.key_length", g.head_dim);
	w.u32(a + "attention.value_length", g.head_dim);
	w.u32(a + "attention.key_length_swa", g.head_dim);
	w.u32(a + "attention.value_length_swa", g.head_dim);
	w.u32(a + "loop.count", kPasses);
	w.u32(a + "loop.start", g.loop_start);
	w.u32(a + "loop.end", g.loop_end);
	w.u32(a + "loop.gate_rank", kRank);
	w.boolean(a + "loop.varying", false);
	w.u32(a + "vocab_size", kVocabPad);
	w.u32(a + "vocab_size_unpadded", kVocab);
	w.u32(a + "expert_feed_forward_length", kFf);
	w.u32(a + "rope.dimension_count", 0u);
	w.u32(a + "attention.sliding_window", kWindow);
	std::vector<bool> pattern;
	for (uint32_t l = 0u; l < g.layers; l++)
		pattern.push_back(is_swa_layer(l));
	w.bool_arr(a + "attention.sliding_window_pattern", pattern);
	w.u32(a + "shortconv.l_cache", kConv);
	w.f32(a + "expert_weights_scale", 8.0f);
	w.f32(a + "activation.situ_beta", 4.0f);
	w.f32(a + "activation.situ_linear_beta", 25.0f);
	w.u32(a + "attn_res.block_size", kBlock);
	w.f32(a + "final_logit_softcapping", 3.0f);
	w.u32(a + "attention.relative_length", kRel);
	w.u32(a + "attention.relative_extent", kExtent);
	w.f32(a + "attention.qk_clip", 3.0f);
	w.f32(a + "attention.relative_clip", 1.5f);
	w.u32(a + "attention.log_scale_floor", kLogFloor);
	w.f32(a + "attention.log_scale_alpha", 0.1f);
	w.str("tokenizer.ggml.model", "gpt2");
	w.str("tokenizer.ggml.pre", "inkling2");
	std::vector<std::string> vocab;
	for (uint32_t i = 0u; i < kVocab; i++)
		vocab.push_back("t" + std::to_string(i));
	w.str_arr("tokenizer.ggml.tokens", vocab);
	w.u32("tokenizer.ggml.eos_token_id", kVocab - 1u);

	w.tensor("token_embd.weight", {kD, kVocabPad}, kTypeQ8_0, raw_bytes(q8_bytes(kD * kVocabPad)));
	w.tensor("token_embd_norm.weight", {kD}, kTypeF32, f32s(kD, 1.0f));
	w.tensor("output.weight", {kD, kVocabPad}, kTypeQ8_0, raw_bytes(q8_bytes(kD * kVocabPad)));
	w.tensor("output_norm.weight", {kD}, kTypeF32, f32s(kD, 1.0f));
	w.tensor("output_res_query.weight", {kD}, kTypeF32, f32s(kD, 0.1f));
	const uint32_t qd = kH * g.head_dim, kvd = kHkv * g.head_dim;
	for (uint32_t l = 0u; l < g.layers; l++) {
		const std::string b = "blk." + std::to_string(l) + ".";
		const bool swa = is_swa_layer(l);
		const uint32_t ext = swa ? kWindow : kExtent;
		w.tensor(b + "attn_q.weight", {kD, qd}, kTypeQ8_0, raw_bytes(q8_bytes(kD * qd)));
		w.tensor(b + "attn_k.weight", {kD, kvd}, kTypeQ8_0, raw_bytes(q8_bytes(kD * kvd)));
		w.tensor(b + "attn_v.weight", {kD, kvd}, kTypeQ8_0, raw_bytes(q8_bytes(kD * kvd)));
		w.tensor(b + "attn_output.weight", {qd, kD}, kTypeQ8_0, raw_bytes(q8_bytes(qd * kD)));
		w.tensor(b + "attn_gate.weight", {kD, qd}, kTypeQ8_0, raw_bytes(q8_bytes(kD * qd)));
		w.tensor(b + "attn_rel.weight", {kD, kH * kRel}, kTypeQ8_0, raw_bytes(q8_bytes(kD * kH * kRel)));
		w.tensor(b + "attn_sink_proj.weight", {kD, kH}, kTypeBf16, raw_bytes(kD * kH * 2u));
		w.tensor(b + "attn_q_clip.weight", {g.head_dim, kH}, kTypeF32, f32s(g.head_dim * kH, 1.0f));
		w.tensor(b + "attn_rel_clip.weight", {kRel, kH}, kTypeF32, f32s(kRel * kH, 1.0f));
		w.tensor(b + "attn_rel_bias.weight", {kRel, ext}, kTypeF32, f32s(kRel * ext, 0.1f));
		w.tensor(b + "attn_k_conv.weight", {kConv, kvd}, kTypeF32, f32s(kConv * kvd, 0.1f));
		w.tensor(b + "attn_v_conv.weight", {kConv, kvd}, kTypeF32, f32s(kConv * kvd, 0.1f));
		w.tensor(b + "attn_post_conv.weight", {kConv, kD}, kTypeF32, f32s(kConv * kD, 0.1f));
		w.tensor(b + "ffn_post_conv.weight", {kConv, kD}, kTypeF32, f32s(kConv * kD, 0.1f));
		if (swa) {
			w.tensor(b + "attn_norm.weight", {kD}, kTypeF32, f32s(kD, 1.0f));
		} else {
			w.tensor(b + "attn_q_inp_norm.weight", {kD}, kTypeF32, f32s(kD, 1.0f));
			w.tensor(b + "attn_k_inp_norm.weight", {kD}, kTypeF32, f32s(kD, 1.0f));
			w.tensor(b + "attn_v_inp_norm.weight", {kD}, kTypeF32, f32s(kD, 1.0f));
			w.tensor(b + "attn_k_conv_proj.weight", {kD, kConv * kHkv}, kTypeBf16,
				 raw_bytes(kD * kConv * kHkv * 2u));
			w.tensor(b + "attn_v_conv_proj.weight", {kD, kConv * kHkv}, kTypeBf16,
				 raw_bytes(kD * kConv * kHkv * 2u));
		}
		if (l > 0u) {
			const uint32_t nq = swa ? 1u : 3u;
			w.tensor(b + "attn_res_query.weight", {kD, nq}, kTypeF32, f32s(kD * nq, 0.1f));
		}
		w.tensor(b + "ffn_res_query.weight", {kD}, kTypeF32, f32s(kD, 0.1f));
		w.tensor(b + "ffn_norm.weight", {kD}, kTypeF32, f32s(kD, 1.0f));
		w.tensor(b + "ffn_gate_inp.weight", {kD, kExperts}, kTypeF32, f32s(kD * kExperts, 0.1f));
		w.tensor(b + "exp_probs_b.bias", {kExperts}, kTypeF32, f32s(kExperts, 0.0f));
		if (nvfp4_layer(l)) {
			w.tensor(b + "ffn_gate_up_exps.weight", {kD, 2u * kFf, kExperts}, kTypeNvfp4,
				 raw_bytes(nvfp4_bytes(static_cast<size_t>(kD) * 2u * kFf * kExperts)));
			w.tensor(b + "ffn_down_exps.weight", {kFf, kD, kExperts}, kTypeNvfp4,
				 raw_bytes(nvfp4_bytes(static_cast<size_t>(kFf) * kD * kExperts)));
		} else {
			w.tensor(b + "ffn_gate_up_exps.weight", {kD, 2u * kFf, kExperts}, kTypeQ8_0,
				 raw_bytes(q8_bytes(static_cast<size_t>(kD) * 2u * kFf * kExperts)));
			w.tensor(b + "ffn_down_exps.weight", {kFf, kD, kExperts}, kTypeQ8_0,
				 raw_bytes(q8_bytes(static_cast<size_t>(kFf) * kD * kExperts)));
		}
		/* Per-expert output scales: NVFP4 layers always carry them (unit unless requested), Q8_0 layers only on request. */
		if (nvfp4_layer(l) || down_scales != nullptr) {
			w.tensor(b + "ffn_gate_up_exps.scale", {kExperts}, kTypeF32, f32s(kExperts, 1.0f));
			w.tensor(b + "ffn_down_exps.scale", {kExperts}, kTypeF32,
				 down_scales != nullptr ? f32_bytes(*down_scales) : f32s(kExperts, 1.0f));
		}
		if (l >= g.loop_start && l < g.loop_end) {
			w.tensor(b + "loop_msg_query.weight", {kD, 4u}, kTypeF32, f32s(kD * 4u, 0.1f));
			for (const char *c : {"q", "k", "v", "ffn"}) {
				const std::string cb = b + "loop_" + c + "_ctrl_";
				w.tensor(cb + "down.weight", {2u * kD, kRank}, kTypeF32, f32s(2u * kD * kRank, 0.1f));
				w.tensor(cb + "gain.weight", {kRank, kD}, kTypeF32, f32s(kRank * kD, 0.1f));
				w.tensor(cb + "forget.weight", {kRank, kD}, kTypeF32, f32s(kRank * kD, 0.1f));
			}
		}
	}
	return w.write(path);
}

struct Model {
	TempFile                    file;
	std::unique_ptr<ModelStore> store;
	ModelConfig                 cfg;

	bool open(const Geo &g = kGeoDefault, const std::vector<float> *down_scales = nullptr)
	{
		if (!write_model(file.path, g, down_scales))
			return false;
		std::string err;
		if (open_model_store(file.path, store, &err) != 0)
			return false;
		return store->parse_model_config(cfg, &err) == 0;
	}
};

constexpr uint32_t kMaxSeq = 32u;
constexpr uint32_t kScratchGrainRows = 64u; /* scratch token capacity granularity of the backend */

/* A KV pool of `slots` slots over `max_seq` positions; K and V default to F16 rows, pool_tokens 0 sizes the pool automatically. */
KvPoolConfig kv_cfg(uint32_t slots, KvCacheType k = KvCacheType::F16, KvCacheType v = KvCacheType::F16,
		    uint32_t max_seq = kMaxSeq, uint32_t pool_tokens = 0u)
{
	KvPoolConfig kv{};
	kv.max_seq_len    = max_seq;
	kv.max_slots      = slots;
	kv.kv_pool_tokens = pool_tokens;
	kv.kv_type_k      = k;
	kv.kv_type_v      = v;
	return kv;
}

std::vector<int32_t> tokens(uint32_t n, uint32_t first = 3u)
{
	std::vector<int32_t> t(n);
	for (uint32_t i = 0u; i < n; i++)
		t[i] = static_cast<int32_t>((first + 7u * i) % kVocab);
	return t;
}

/* Layer of every visit, in schedule order: prelude, core x passes, coda. */
std::vector<uint32_t> visit_layers(const Geo &g = kGeoDefault)
{
	std::vector<uint32_t> v;
	for (uint32_t l = 0u; l < g.loop_start; l++)
		v.push_back(l);
	for (uint32_t p = 0u; p < kPasses; p++)
		for (uint32_t l = g.loop_start; l < g.loop_end; l++)
			v.push_back(l);
	for (uint32_t l = g.loop_end; l < g.layers; l++)
		v.push_back(l);
	return v;
}

/* -------------------------------------------------------------------------- */
/* Fixture                                                                     */
/* -------------------------------------------------------------------------- */

struct Env {
	TempFile hsaco;
	Model    model;
	std::string lib;
};

Env *g_env = nullptr;

std::unique_ptr<ComputeBackend> make_backend()
{
	return create_inkling2_hip_backend(g_env->lib, g_env->hsaco.path);
}

/* A loaded backend over a synthetic checkpoint with the given KV pool. */
std::unique_ptr<ComputeBackend> make_ready_cfg(const Model &m, const KvPoolConfig &kv)
{
	auto be = make_backend();
	if (!be)
		return nullptr;
	if (be->load_model(*m.store, m.cfg, 0u, m.cfg.n_layers, true, true) != 0 || be->alloc_state_paged(kv) != 0)
		return nullptr;
	return be;
}

/* A loaded backend with `slots` F16 KV slots over a synthetic checkpoint. */
std::unique_ptr<ComputeBackend> make_ready_for(const Model &m, uint32_t slots)
{
	return make_ready_cfg(m, kv_cfg(slots));
}

/* A loaded backend over the default checkpoint. */
std::unique_ptr<ComputeBackend> make_ready(uint32_t slots)
{
	return make_ready_for(g_env->model, slots);
}

/* -------------------------------------------------------------------------- */
/* Paged KV geometry                                                           */
/* -------------------------------------------------------------------------- */

uint32_t blocks_for(uint32_t tokens) { return (tokens + 15u) / 16u; }

/* Bytes of one head's row: F16, GGML Q8_0 (34 B per 32 elements) or Q4_0 (18 B per 32 elements). */
uint32_t row_bytes_of(KvCacheType t, uint32_t hd)
{
	return static_cast<uint32_t>(kv_row_bytes(t, hd));
}

/*
 * What the KV cache of a backend must look like, derived from first principles (the geometry the CPU and Metal
 * backends use): a sliding visit rings over ceil(window / 16) + 1 private blocks per slot (never more than the
 * context has), every other visit addresses one pool of slots * ceil(max_seq / 16) blocks through its slot's
 * block-table row.
 */
struct KvCtx {
	uint32_t    hd          = kHd;
	KvCacheType k           = KvCacheType::F16;
	KvCacheType v           = KvCacheType::F16;
	uint32_t    max_seq     = kMaxSeq;
	uint32_t    slots       = 1u;
	uint32_t    pool_tokens = 0u;

	uint32_t row_k() const { return row_bytes_of(k, hd); }
	uint32_t row_v() const { return row_bytes_of(v, hd); }
	uint32_t blocks_per_slot() const { return blocks_for(max_seq); }
	uint32_t pool_blocks() const
	{
		return pool_tokens != 0u ? std::max(1u, blocks_for(pool_tokens)) : slots * blocks_per_slot();
	}
	uint32_t ring_blocks(uint32_t layer) const
	{
		return is_swa_layer(layer) ? std::min(blocks_for(kWindow) + 1u, blocks_per_slot()) : 0u;
	}
	uint32_t phys_blocks(uint32_t layer) const
	{
		const uint32_t ring = ring_blocks(layer);
		return ring != 0u ? slots * ring : pool_blocks();
	}
	uint64_t array_bytes(uint32_t layer, uint32_t row) const
	{
		return static_cast<uint64_t>(phys_blocks(layer)) * kHkv * 16u * row;
	}
	KvPoolConfig cfg() const { return kv_cfg(slots, k, v, max_seq, pool_tokens); }
};

/* The cache-addressing arguments of one KV-touching launch. */
struct KvView {
	unsigned long long kcache = 0u, vcache = 0u, table = 0u, ring = 0u, ring_base = 0u;
	unsigned long long type_k = 0u, type_v = 0u, row_k = 0u, row_v = 0u;
};

KvView view_of(const Launch &l)
{
	KvView w;
	if (l.name == "ink2_qkrv_kv_commit") {
		w = {l.a[commit::KCache], l.a[commit::VCache], l.a[commit::Table], l.a[commit::Ring],
		     l.a[commit::RingBase], l.a[commit::TypeK], l.a[commit::TypeV], l.a[commit::RowK], l.a[commit::RowV]};
	} else if (l.name == "ink2_qkrv_kv_commit_ind") {
		w = {l.a[commit_ind::KCache], l.a[commit_ind::VCache], l.a[commit_ind::Table], l.a[commit_ind::Ring],
		     l.a[commit_ind::RingBase], l.a[commit_ind::TypeK], l.a[commit_ind::TypeV], l.a[commit_ind::RowK],
		     l.a[commit_ind::RowV]};
	} else if (l.name == "ink2_attention") {
		w = {l.a[attn::KCache], l.a[attn::VCache], l.a[attn::Table], l.a[attn::Ring], l.a[attn::RingBase],
		     l.a[attn::TypeK], l.a[attn::TypeV], l.a[attn::RowK], l.a[attn::RowV]};
	} else if (l.name == "ink2_attention_ind") {
		w = {l.a[attn_ind::KCache], l.a[attn_ind::VCache], l.a[attn_ind::Table], l.a[attn_ind::Ring],
		     l.a[attn_ind::RingBase], l.a[attn_ind::TypeK], l.a[attn_ind::TypeV], l.a[attn_ind::RowK],
		     l.a[attn_ind::RowV]};
	}
	return w;
}

/* ink2_kv_commit carries no KV types: they only matter for the rows the preparation kernel staged. */
KvView view_of_kv_commit(const Launch &l)
{
	KvView w;
	w.kcache    = l.a[kvc::KCache];
	w.vcache    = l.a[kvc::VCache];
	w.table     = l.a[kvc::Table];
	w.ring      = l.a[kvc::Ring];
	w.ring_base = l.a[kvc::RingBase];
	w.row_k     = l.a[kvc::RowK];
	w.row_v     = l.a[kvc::RowV];
	return w;
}

/*
 * A launch of one visit of physical `layer` on `slot` addresses the cache the way the geometry says: ring visits
 * pass their ring length and the slot's first ring block, table visits the slot's row of the block table (the
 * base of the table buffer is `table_base`); the row format follows the configured K / V types.
 */
bool check_kv_view(const KvView &w, const KvCtx &c, uint32_t layer, uint32_t slot, unsigned long long table_base,
		   bool with_types = true)
{
	const uint32_t ring = c.ring_blocks(layer);
	REQUIRE_EQ(w.ring, ring);
	REQUIRE_EQ(w.ring_base, ring * slot);
	REQUIRE_EQ(w.row_k, c.row_k());
	REQUIRE_EQ(w.row_v, c.row_v());
	if (with_types) {
		REQUIRE_EQ(w.type_k, static_cast<uint32_t>(c.k));
		REQUIRE_EQ(w.type_v, static_cast<uint32_t>(c.v));
	}
	REQUIRE(w.kcache != 0u && w.vcache != 0u && w.kcache != w.vcache);
	if (ring == 0u) {
		REQUIRE_EQ(w.table, table_base + static_cast<unsigned long long>(slot) * c.blocks_per_slot() * 4u);
	} else {
		REQUIRE(w.table != 0u); /* never dereferenced: any valid device pointer */
	}
	return true;
}

/* Base of the device block-table buffer, from a table-addressed visit's launch on `slot`. */
unsigned long long table_base_of(const KvView &w, const KvCtx &c, uint32_t slot)
{
	return w.table - static_cast<unsigned long long>(slot) * c.blocks_per_slot() * 4u;
}

/* Byte size of the device allocation that starts at `p` (0 when the mock never handed it out). */
size_t alloc_bytes(unsigned long long p)
{
	const mock_hip_state *s = st();
	for (int i = s->alloc_log_count - 1; i >= 0; i--) {
		if (reinterpret_cast<uintptr_t>(s->alloc_log[i].ptr) == p)
			return s->alloc_log[i].bytes;
	}
	return 0u;
}

/* -------------------------------------------------------------------------- */
/* Shared slab (the layer-split / expert-split transport) over plain host memory */
/* -------------------------------------------------------------------------- */

size_t slab_round_up(size_t bytes)
{
	const size_t page = MACRDNA_METAL_PAGE_SIZE;
	return (std::max<size_t>(bytes, page) + page - 1u) / page * page;
}

class Slab {
public:
	Slab() = default;
	~Slab() { release(); }
	Slab(const Slab &) = delete;
	Slab &operator=(const Slab &) = delete;

	/* Host-staged slab: no R9700 address, so the backend copies through its own staging buffer. */
	bool init_host(size_t min_bytes)
	{
		if (macrdna_metal_ctx_create(&mctx_) != 0 || !mctx_)
			return false;
		const size_t sz  = slab_round_up(min_bytes);
		void        *raw = nullptr;
		if (posix_memalign(&raw, MACRDNA_METAL_PAGE_SIZE, sz) != 0 || !raw)
			return false;
		std::memset(raw, 0, sz);
		auto free_raw = [](void *, void *ptr, size_t) { std::free(ptr); };
		if (macrdna_metal_buf_wrap(mctx_, raw, 0u, sz, MACRDNA_METAL_FLAG_ALLOW_STAGED, free_raw, nullptr,
					  &buf_) != 0 || !buf_) {
			std::free(raw);
			return false;
		}
		return refresh();
	}

	/* Zero-copy slab: HIP host-mapped memory with an R9700 address (under the mock it is the host pointer). */
	bool init_hip(const ComputeBackend &be, size_t min_bytes)
	{
		if (macrdna_metal_ctx_create(&mctx_) != 0 || !mctx_ || !be.hip_alloc_fns())
			return false;
		if (macrdna_metal_hip_alloc(mctx_, be.hip_alloc_fns(), slab_round_up(min_bytes),
					   MACRDNA_METAL_FLAG_ALLOW_STAGED, &buf_) != 0 || !buf_)
			return false;
		return refresh();
	}

	macrdna_metal_buf_t *buf() const { return buf_; }
	uint8_t            *cpu() const { return static_cast<uint8_t *>(info_.cpu_ptr); }
	size_t              size() const { return info_.size; }
	uint64_t            gpuva() const { return info_.r9700_gpuva; }
	void                zero() const { std::memset(info_.cpu_ptr, 0, info_.size); }

private:
	bool refresh()
	{
		return macrdna_metal_buf_get_info(buf_, &info_) == 0 && info_.cpu_ptr != nullptr;
	}
	void release()
	{
		if (buf_)
			(void)macrdna_metal_buf_destroy(buf_);
		if (mctx_)
			macrdna_metal_ctx_destroy(mctx_);
		buf_  = nullptr;
		mctx_ = nullptr;
	}

	macrdna_metal_ctx_t         *mctx_ = nullptr;
	macrdna_metal_buf_t         *buf_  = nullptr;
	struct macrdna_metal_buf_info info_{};
};

/*
 * Addresses of one backend's scratch roles, read from its launch arguments (the mock's "device"
 * pointers are host pointers). Block slots sit `stride_bytes` apart; bank / bank_out exist once a
 * message mix has been launched.
 */
struct ScratchView {
	unsigned long long x            = 0u; /* residual stream: ink2_residual_merge a[0] */
	unsigned long long blocks       = 0u; /* block-state slot 0: first ink2_mix a[0] */
	unsigned long long stride_bytes = 0u;
	unsigned long long bank         = 0u; /* previous-pass blocks: message mix a[0] */
	unsigned long long bank_out     = 0u; /* previous-pass stream: message mix a[3] */
};

bool scratch_view(const std::vector<Launch> &all, ScratchView &v)
{
	v = ScratchView{};
	const auto mix = by_name(all, "ink2_mix");
	const auto mrg = by_name(all, "ink2_residual_merge");
	REQUIRE(!mix.empty() && !mrg.empty());
	v.x            = mrg[0]->a[0];
	v.blocks       = mix[0]->a[0];
	v.stride_bytes = mix[0]->a[1] * 4u;
	for (const Launch *l : mix) {
		if (l->a[9] == kInkling2CtrlCount) { /* nq of the message mix */
			v.bank     = l->a[0];
			v.bank_out = l->a[3];
			break;
		}
	}
	return true;
}

/* -------------------------------------------------------------------------- */
/* 1. Library / HSACO / symbol failures                                        */
/* -------------------------------------------------------------------------- */

void test_load_failures()
{
	TempFile bad;
	const char junk[64] = "NOT_AN_ELF_OR_BUNDLE";
	CHECK(bad.write_bytes(junk, sizeof(junk)));
	TempFile bundle;
	std::vector<uint8_t> bundle_data(128, 0);
	std::memcpy(bundle_data.data(), "__CLANG_OFFLOAD_BUNDLE__", 24u);
	CHECK(bundle.write_bytes(bundle_data.data(), bundle_data.size()));

	/* An explicit library path never falls back to another library. */
	CHECK(create_inkling2_hip_backend("/tmp/nonexistent_cinder_ink2_hip.dylib", g_env->hsaco.path) == nullptr);
	CHECK(create_inkling2_hip_backend("/usr/lib/libSystem.B.dylib", g_env->hsaco.path) == nullptr);

	g_mock.reset_state();
	st()->fail_init = 1;
	CHECK(create_inkling2_hip_backend(g_env->lib, g_env->hsaco.path) == nullptr);
	g_mock.reset_state();
	st()->device_count = 0;
	CHECK(create_inkling2_hip_backend(g_env->lib, g_env->hsaco.path) == nullptr);
	g_mock.reset_state();
	st()->fail_set_device = 1;
	CHECK(create_inkling2_hip_backend(g_env->lib, g_env->hsaco.path) == nullptr);

	g_mock.reset_state();
	CHECK(create_inkling2_hip_backend(g_env->lib, "/tmp/nonexistent_cinder_ink2.hsaco") == nullptr);
	CHECK_EQ(st()->module_load_count, 0);
	CHECK(create_inkling2_hip_backend(g_env->lib, bad.path) == nullptr);
	CHECK_EQ(st()->module_load_count, 0); /* rejected before hipModuleLoadData */
	CHECK_EQ(st()->active_allocs, 0);

	/* A clang offload bundle is accepted; stream / event flags match the HIP backend. */
	g_mock.reset_state();
	{
		auto be = create_inkling2_hip_backend(g_env->lib, bundle.path);
		CHECK(be != nullptr);
		CHECK(be->kind() == BackendKind::Hip);
		CHECK(be->device_name().find("Mock R9700 (gfx1201)") != std::string::npos);
		/* The shared-slab allocator hooks of the layer-/expert-split transport are exposed. */
		const struct macrdna_metal_hip_fns *fns = be->hip_alloc_fns();
		CHECK(fns != nullptr && fns->host_malloc != nullptr && fns->host_get_device_pointer != nullptr &&
		      fns->host_free != nullptr);
		CHECK_EQ(st()->module_load_count, 1);
		CHECK_EQ(st()->last_stream_flags, 0x01u);
		CHECK_EQ(st()->last_event_flags, 0x02u);
		CHECK_EQ(st()->active_allocs, 2); /* the null-argument placeholder and EXL3 registry scratch (FITQ allocates lazily) */
	}
	CHECK_EQ(st()->module_unload_count, 1);
	CHECK_EQ(st()->active_allocs, 0);
	std::printf("  [PASS] library, HSACO and device-init failures\n");
}

void test_kernel_lookups_and_rollback()
{
	g_mock.reset_state();
	std::vector<std::string> names;
	{
		auto be = make_backend();
		CHECK(be != nullptr);
		const int n = st()->get_fn_calls;
		CHECK(n > 0);
		for (int i = 0; i < n; i++)
			names.push_back(g_mock.function_name(i));
	}

	/* Every Inkling 2 kernel, grouped-MoE / wire kernel and NVFP4 / SiTU quant kernel is resolved exactly once. */
	std::map<std::string, int> seen;
	for (const auto &nm : names)
		seen[nm]++;
	for (const auto &k : kInk2Sigs)
		CHECK_EQ(seen[k.name], 1);
	for (const auto &k : kSupportSigs)
		CHECK_EQ(seen[k.name], 1);
	for (const char *tag : kGgmlTags) {
		CHECK_EQ(seen[std::string("moe_gate_up_situ_") + tag], 1);
		CHECK_EQ(seen[std::string("moe_grouped_gate_up_situ_") + tag + "_wmma"], 1);
		CHECK_EQ(seen[std::string("matmul_") + tag], 1);
		CHECK_EQ(seen[std::string("matmul_") + tag + "_wmma"], 1);
		CHECK_EQ(seen[std::string("moe_down_weighted_reduce_") + tag], 1);
		CHECK_EQ(seen[std::string("moe_grouped_down_") + tag + "_wmma"], 1);
	}
	CHECK_EQ(seen["embed_lookup"], 1);
	CHECK_EQ(seen["moe_grouped_gate_up_swiglu_nvfp4_wmma"], 1);

	/*
	 * A failed lookup at any position rolls the whole backend back: nothing leaks. That includes the INT8-activation
	 * prefill kernels (`*_a8`, --fast-prefill), which are mandatory with the base symbols.
	 */
	for (size_t i = 0u; i < names.size(); i++) {
		g_mock.reset_state();
		st()->fail_get_fn_index = static_cast<int>(i);
		CHECK(make_backend() == nullptr);
		CHECK_EQ(st()->module_load_count, 1);
		CHECK_EQ(st()->module_unload_count, 1);
		CHECK_EQ(st()->active_allocs, 0);
	}
	std::printf("  [PASS] %zu kernel lookups resolved once each and roll back cleanly\n", names.size());
}

/* -------------------------------------------------------------------------- */
/* 2. Allocation hygiene                                                       */
/* -------------------------------------------------------------------------- */

void test_allocation_rollback()
{
	g_mock.reset_state();
	int load_mallocs = 0;
	{
		auto be = make_backend();
		CHECK(be != nullptr);
		const int before = st()->malloc_count;
		CHECK(be->load_model(*g_env->model.store, g_env->model.cfg, 0u, kLayers, true, true) == 0);
		load_mallocs = st()->malloc_count - before;
		CHECK(load_mallocs > 100);
		CHECK(be->alloc_state_paged(kv_cfg(2u)) == 0);
	}
	CHECK_EQ(st()->active_allocs, 0);
	CHECK_EQ(st()->free_while_async_pending, 0);

	/* Failing the k-th upload allocation leaves only the base buffer; a retry then succeeds. */
	std::set<int> probes = {0, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, load_mallocs - 2, load_mallocs - 1};
	for (int k : probes) {
		if (k < 0 || k >= load_mallocs)
			continue;
		g_mock.reset_state();
		auto be = make_backend();
		CHECK(be != nullptr);
		const int base = st()->active_allocs;
		st()->fail_malloc_after = k;
		CHECK(be->load_model(*g_env->model.store, g_env->model.cfg, 0u, kLayers, true, true) == -ENOMEM);
		CHECK_EQ(st()->active_allocs, base);
		CHECK(be->alloc_state_paged(kv_cfg(1u)) == -EINVAL); /* no model is loaded */
		st()->fail_malloc_after = -1;
		CHECK(be->load_model(*g_env->model.store, g_env->model.cfg, 0u, kLayers, true, true) == 0);
		CHECK(be->alloc_state_paged(kv_cfg(1u)) == 0);
		be.reset();
		CHECK_EQ(st()->active_allocs, 0);
		CHECK_EQ(st()->free_while_async_pending, 0);
	}

	/* Per-slot state arenas: a failure on any slot frees the earlier ones. */
	for (int k = 0; k < 3; k++) {
		g_mock.reset_state();
		auto be = make_backend();
		CHECK(be != nullptr);
		CHECK(be->load_model(*g_env->model.store, g_env->model.cfg, 0u, kLayers, true, true) == 0);
		const int base = st()->active_allocs;
		st()->fail_malloc_after = k;
		CHECK(be->alloc_state_paged(kv_cfg(3u)) == -ENOMEM);
		CHECK_EQ(st()->active_allocs, base);
		st()->fail_malloc_after = -1;
		CHECK(be->alloc_state_paged(kv_cfg(3u)) == 0);
		CHECK_EQ(st()->free_while_async_pending, 0);
	}

	/* Scratch allocation failure on the first embedding leaves state intact and is retryable. */
	g_mock.reset_state();
	{
		auto be = make_ready(1u);
		CHECK(be != nullptr);
		const int base = st()->active_allocs;
		const auto ids = tokens(2u);
		st()->fail_malloc_after = 0;
		CHECK(be->embed_tokens(ids.data(), 2u) == -ENOMEM);
		CHECK_EQ(st()->active_allocs, base);
		st()->fail_malloc_after = -1;
		CHECK(be->embed_tokens(ids.data(), 2u) == 0);
		CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 0u, 2u) == 0);
		std::vector<float> logits(2u * kVocab, -1.0f);
		CHECK(be->final_norm_and_lm_head(2u, false, logits.data()) == 0);
		/* A chunk beyond the scratch capacity regrows it: one new block, the old one freed after the drain. */
		const int  mallocs = st()->malloc_count;
		const int  frees   = st()->free_count;
		const auto more    = tokens(kScratchGrainRows + 1u);
		CHECK(be->embed_tokens(more.data(), kScratchGrainRows + 1u) == 0);
		CHECK_EQ(st()->malloc_count, mallocs + 1);
		CHECK_EQ(st()->free_count, frees + 1);
		CHECK_EQ(st()->free_while_async_pending, 0);
	}
	CHECK_EQ(st()->active_allocs, 0);
	CHECK_EQ(st()->free_while_async_pending, 0);
	std::printf("  [PASS] allocation failures roll back with zero leaks (%d upload allocations)\n",
		    load_mallocs);
}

/*
 * A failed asynchronous operation must surface at the next sync point. The drain in front of a scratch or
 * logits regrowth is one: the free must neither swallow the failure nor release buffers that failed work
 * may still touch, otherwise the next call runs on partial state and returns 0.
 */
void test_sync_failure_on_regrowth()
{
	g_mock.reset_state();
	auto be = make_ready(1u);
	CHECK(be != nullptr);
	CHECK(be->set_matmul_path(MatmulPath::Scalar) == 0);
	const mock_hip_state *s = st();

	/* sync() reports the failure and keeps the work pending; the retry drains the same queue. */
	const auto two = tokens(2u);
	CHECK(be->embed_tokens(two.data(), 2u) == 0);
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 0u, 2u) == 0);
	st()->fail_event_sync_after = 0;
	CHECK(be->sync() == -EIO);
	CHECK(s->pending_async_ops > 0);
	CHECK(be->sync() == 0);
	CHECK_EQ(s->pending_async_ops, 0);

	/* Scratch regrowth with a forward in flight: the failure is returned and nothing is freed or reallocated. */
	CHECK(be->embed_tokens(two.data(), 2u) == 0);
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 0u, 2u) == 0);
	const auto big     = tokens(kScratchGrainRows + 1u);
	const int  allocs  = s->active_allocs;
	const int  mallocs = s->malloc_count;
	const int  frees   = s->free_count;
	st()->fail_event_sync_after = 0;
	CHECK(be->embed_tokens(big.data(), kScratchGrainRows + 1u) == -EIO);
	CHECK_EQ(s->free_count, frees);
	CHECK_EQ(s->malloc_count, mallocs);
	CHECK_EQ(s->active_allocs, allocs);
	CHECK_EQ(s->free_while_async_pending, 0);
	CHECK(be->embed_tokens(big.data(), kScratchGrainRows + 1u) == 0); /* retry: drains, then regrows */
	CHECK_EQ(s->malloc_count, mallocs + 1);
	CHECK_EQ(s->free_count, frees + 1);
	CHECK_EQ(s->free_while_async_pending, 0);

	/* Logits regrowth with a forward in flight: one logits row first, then a chunk that needs three. */
	be.reset();
	CHECK_EQ(s->active_allocs, 0);
	CHECK_EQ(s->free_while_async_pending, 0);
	g_mock.reset_state();
	be = make_ready(1u);
	CHECK(be != nullptr);
	CHECK(be->set_matmul_path(MatmulPath::Scalar) == 0);
	const int32_t one = 11;
	std::vector<float> row(kVocab, 0.0f);
	CHECK(be->embed_tokens(&one, 1u) == 0);
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 0u, 1u) == 0);
	CHECK(be->final_norm_and_lm_head(1u, true, row.data()) == 0);
	const auto three = tokens(3u);
	CHECK(be->embed_tokens(three.data(), 3u) == 0);
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 1u, 3u) == 0);
	const int logits_allocs  = s->active_allocs;
	const int logits_mallocs = s->malloc_count;
	const int logits_frees   = s->free_count;
	std::vector<float> rows(3u * kVocab, 0.0f);
	st()->fail_event_sync_after = 0;
	CHECK(be->final_norm_and_lm_head(3u, false, rows.data()) == -EIO);
	CHECK_EQ(s->free_count, logits_frees);
	CHECK_EQ(s->malloc_count, logits_mallocs);
	CHECK_EQ(s->active_allocs, logits_allocs);
	CHECK_EQ(s->free_while_async_pending, 0);
	CHECK(be->final_norm_and_lm_head(3u, false, rows.data()) == 0); /* retry: drains, regrows, computes */
	CHECK_EQ(s->malloc_count, logits_mallocs + 1);
	CHECK_EQ(s->free_count, logits_frees + 1);
	CHECK_EQ(s->free_while_async_pending, 0);

	be.reset();
	CHECK_EQ(st()->active_allocs, 0);
	CHECK_EQ(st()->free_while_async_pending, 0);
	std::printf("  [PASS] a failed drain before scratch / logits regrowth is returned, not swallowed\n");
}

/* -------------------------------------------------------------------------- */
/* 3. Launch structure of a forward                                            */
/* -------------------------------------------------------------------------- */

/*
 * Launch wiring of one decode token, derived by hand from the visit schedule: the block states every depth
 * and message mix reads, which mixes carry their RMSNorm, the residual-stream slot every block push writes,
 * how the kernels of a visit feed one another and the epsilon of every norm class.
 */
struct Wiring {
	std::string           mix_kind;  /* F: FFN depth mix, A: attention depth mix, M: message mix, X: final head mix */
	std::string           mix_fused; /* y: the mix applies its RMSNorm in the same launch, n: it does not */
	std::vector<uint32_t> mix_nb;    /* block states every mix reads (a[2]) */
	std::vector<uint32_t> mix_nq;    /* queries every mix produces (a[9]) */
	std::vector<uint32_t> push_slot; /* residual-stream slot every block push writes */
};

/*
 * Layers 0..5, blocks of 2, core [2, 4) x 3 passes: one core block, so the loop bank is empty. Visits of
 * passes 1 and 2 read cross-pass messages: their attention / FFN inputs go through a controller before the
 * norm, so those mixes (and the message mixes) are plain; every other mix carries its norm.
 */
Wiring default_wiring()
{
	return {"FAFAFAF" "MAFMAFMAFMAF" "AFAF" "X",
		"yyyyyyy" "nnnnnnnnnnnn" "yyyy" "y",
		{1, 1, 1, 1, 2, 2, 2, 0, 1, 2, 0, 2, 2, 0, 1, 2, 0, 2, 2, 2, 3, 3, 3, 3},
		{1, 3, 1, 1, 1, 3, 1, 4, 1, 1, 4, 3, 1, 4, 1, 1, 4, 3, 1, 1, 1, 3, 1, 1},
		{0, 1, 1, 1, 2}};
}

/* Layers 0..7, blocks of 2, core [2, 6) x 3 passes: two core blocks, so one block sits in the loop bank. */
Wiring two_block_wiring()
{
	return {"FAFAFAFAFAF" "MAFMAFMAFMAF" "MAFMAFMAFMAF" "AFAF" "X",
		"yyyyyyyyyyy" "nnnnnnnnnnnn" "nnnnnnnnnnnn" "yyyy" "y",
		{1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 1, 1, 2, 1, 2, 2, 1, 2, 3, 1, 3, 3, 1, 1, 2, 1, 2, 2, 1, 2, 3, 1, 3, 3,
		 3, 4, 4, 4, 4},
		{1, 3, 1, 1, 1, 3, 1, 1, 1, 3, 1, 4, 1, 1, 4, 3, 1, 4, 1, 1, 4, 3, 1, 4, 1, 1, 4, 3, 1, 4, 1, 1, 4, 3, 1,
		 1, 1, 3, 1, 1},
		{0, 1, 2, 1, 2, 1, 2, 3}};
}

void check_wiring(const Geo &g, const std::vector<Launch> &all, const Wiring &want)
{
	const auto               layers = visit_layers(g);
	const unsigned long long stride = static_cast<unsigned long long>(kScratchGrainRows) * kD; /* elements per block slot */
	const float              mix_eps = 1e-6f; /* depth mixes, block pushes and controller gates */

	const auto mix = by_name(all, "ink2_mix");
	CHECK(!mix.empty());
	CHECK_EQ(mix.size(), want.mix_kind.size());
	CHECK_EQ(want.mix_fused.size(), want.mix_kind.size());
	CHECK_EQ(want.mix_nb.size(), want.mix_kind.size());
	CHECK_EQ(want.mix_nq.size(), want.mix_kind.size());
	for (size_t i = 0u; i < mix.size(); i++) {
		const Launch &m     = *mix[i];
		const bool    wide  = want.mix_kind[i] == 'A' || want.mix_kind[i] == 'M';
		const bool    fused = want.mix_fused[i] == 'y';
		CHECK_EQ(m.n_args, 13);
		CHECK_EQ(m.a[1], stride);
		CHECK_EQ(m.a[2], want.mix_nb[i]);
		CHECK_EQ(m.a[7], wide ? stride : 0ull);
		CHECK_EQ(m.a[8], 1u);
		CHECK_EQ(m.a[9], want.mix_nq[i]);
		CHECK_EQ(m.a[10], kD);
		CHECK(m.f(11) == mix_eps);
		/* Norm weights make the mix apply its RMSNorm (model rms_eps) before it returns; without them the
		 * norm epsilon is a plain zero. */
		CHECK((m.a[5] != 0u) == fused);
		CHECK(m.f(12) == (fused ? kFixtureRmsEps : 0.0f));
	}

	/* Block pushes are unweighted, use the mix epsilon and write consecutive residual-stream slots; every
	 * weighted norm (embedding, controller outputs, layer-0 input) uses the model's rms_eps. */
	const unsigned long long blocks_base = mix[0]->a[0];
	std::vector<uint32_t>    pushes;
	for (const Launch *r : by_name(all, "ink2_rmsnorm")) {
		if (r->a[1] == 0u) {
			CHECK(r->f(5) == mix_eps);
			CHECK_EQ((r->a[2] - blocks_base) % (stride * 4u), 0u);
			pushes.push_back(static_cast<uint32_t>((r->a[2] - blocks_base) / (stride * 4u)));
		} else {
			CHECK(r->f(5) == kFixtureRmsEps);
		}
	}
	CHECK(pushes == want.push_slot);

	/* Message mixes read one bank and write one message buffer; the controllers read slot (i % 4) of it. */
	const Launch *first_msg = nullptr;
	for (size_t i = 0u; i < mix.size(); i++) {
		if (want.mix_kind[i] != 'M')
			continue;
		if (!first_msg)
			first_msg = mix[i];
		CHECK_EQ(mix[i]->a[0], first_msg->a[0]); /* previous-pass block bank */
		CHECK_EQ(mix[i]->a[3], first_msg->a[3]); /* previous-pass output stream */
		CHECK_EQ(mix[i]->a[6], first_msg->a[6]); /* message buffers */
	}
	CHECK(first_msg != nullptr);
	CHECK(first_msg->a[0] != blocks_base);
	const auto cc = by_name(all, "ink2_ctrl_concat");
	const auto ca = by_name(all, "ink2_ctrl_apply");
	CHECK_EQ(cc.size(), ca.size());
	CHECK(!cc.empty());
	for (size_t i = 0u; i < cc.size(); i++) {
		CHECK(cc[i]->f(5) == mix_eps);
		CHECK_EQ(cc[i]->a[0], ca[i]->a[0]);
		CHECK_EQ(cc[i]->a[1], ca[i]->a[1]);
		CHECK_EQ(ca[i]->a[5], kD);
		const unsigned long long off = ca[i]->a[1] - first_msg->a[6];
		CHECK_EQ(off % (stride * 4u), 0u);
		CHECK_EQ(off / (stride * 4u), i % 4u);
		CHECK_EQ(ca[i]->a[0] == ca[i]->a[4], i % 4u == 3u); /* only the FFN controller updates its input in place */
	}

	/* Producer -> consumer pointers inside every visit. One decode token prepares Q / K / R / V and commits
	 * the token's K / V row into the paged cache in a single launch: the chunk-path pair is never launched. */
	const auto kvc = by_name(all, "ink2_qkrv_kv_commit");
	const auto att = by_name(all, "ink2_attention");
	const auto cv  = by_name(all, "ink2_conv");
	const auto mrg = by_name(all, "ink2_residual_merge");
	const auto rt  = by_name(all, "ink2_router");
	std::vector<const Launch *> situ, down;
	for (const Launch &l : all) {
		if (l.name.compare(0u, 17u, "moe_gate_up_situ_") == 0)
			situ.push_back(&l);
		else if (l.name.compare(0u, 25u, "moe_down_weighted_reduce_") == 0)
			down.push_back(&l);
	}
	const size_t nv = layers.size();
	CHECK(by_name(all, "ink2_qkrv_prep").empty());
	CHECK(by_name(all, "ink2_kv_commit").empty());
	CHECK_EQ(kvc.size(), nv);
	CHECK_EQ(att.size(), nv);
	CHECK_EQ(rt.size(), nv);
	CHECK_EQ(situ.size(), nv);
	CHECK_EQ(down.size(), nv);
	CHECK_EQ(cv.size(), 4u * nv);
	CHECK_EQ(mrg.size(), 2u * nv);
	for (size_t v = 0u; v < nv; v++) {
		const bool    swa = is_swa_layer(layers[v]);
		const Launch &p = *kvc[v], &a = *att[v], &r = *rt[v], &s = *situ[v], &d = *down[v];
		CHECK_EQ(p.n_args, commit::Count);
		CHECK_EQ(p.a[commit::Pos], 0u);
		CHECK_EQ(p.a[commit::Ring], swa ? 2u : 0u);   /* ring length of a sliding visit; table-addressed otherwise */
		CHECK_EQ(p.a[commit::Tau], swa ? 0u : 1u);    /* log-length scale on full layers only */
		CHECK_EQ(p.a[commit::Floor], kLogFloor);
		CHECK(p.f(commit::Alpha) == 0.1f);            /* log-scale alpha */
		CHECK(p.f(commit::QkClip) == 3.0f);           /* qk clip */
		CHECK(p.f(commit::RelThr) == 1.5f);           /* relative clip */
		CHECK(p.f(commit::Eps) == kFixtureRmsEps);
		CHECK_EQ(cv[4u * v + 0u]->a[4], p.a[commit::K]); /* K enters the commit after its short convolution */
		CHECK_EQ(cv[4u * v + 1u]->a[4], p.a[commit::V]); /* so does V */
		CHECK_EQ(p.a[commit::Q], a.a[attn::Q]);          /* clipped / scaled queries and relative states */
		CHECK_EQ(p.a[commit::Rel], a.a[attn::Rel]);
		CHECK_EQ(p.a[commit::KCache], a.a[attn::KCache]); /* the commit writes the very cache the attention reads ... */
		CHECK_EQ(p.a[commit::VCache], a.a[attn::VCache]);
		CHECK_EQ(p.a[commit::Table], a.a[attn::Table]);
		CHECK_EQ(a.a[attn::Pos], 0u);
		CHECK_EQ(a.a[attn::CacheEnd], 1u);               /* ... and the token's own K / V are read back from it (pos + 1) */
		CHECK_EQ(r.a[3], s.a[2]);                /* routed ids and weights reach the SiTU and down kernels */
		CHECK_EQ(s.a[2], d.a[2]);
		CHECK_EQ(r.a[4], d.a[3]);
		CHECK_EQ(s.a[4], d.a[0]);                /* activations */
		CHECK_EQ(d.a[4], cv[4u * v + 3u]->a[0]); /* MoE output -> FFN post-convolution */
		CHECK_EQ(cv[4u * v + 2u]->a[4], mrg[2u * v]->a[1]);
		CHECK_EQ(cv[4u * v + 3u]->a[4], mrg[2u * v + 1u]->a[1]);
		CHECK_EQ(mrg[2u * v]->a[0], mrg[0]->a[0]); /* every merge updates the same residual stream */
		CHECK_EQ(mrg[2u * v + 1u]->a[0], mrg[0]->a[0]);
		CHECK_EQ(mrg[2u * v]->a[2], kD);
		CHECK_EQ(mrg[2u * v]->a[3], layers[v] % kBlock == 0u ? 1u : 0u); /* the first layer of a block replaces */
		CHECK_EQ(mrg[2u * v + 1u]->a[3], 0u);
	}
}

void test_decode_launches()
{
	g_mock.reset_state();
	auto be = make_ready(2u);
	CHECK(be != nullptr);
	CHECK(be->set_matmul_path(MatmulPath::Scalar) == 0);
	const mock_hip_state *s = st();

	const int32_t tok = 11;
	st()->launch_log_count = 0;
	CHECK(be->embed_tokens(&tok, 1u) == 0);
	const int copies = st()->memcpy_count;
	CHECK(be->run_layer_range_slot(0u, kLayers, 1u, 0u, 1u) == 0);
	/* prelude stream + 2 passes x (previous-pass output + stream restore); the bank holds no blocks. The first
	 * token of the slot also allocates its first pool block, so one block-table upload precedes the forward. */
	CHECK_EQ(st()->memcpy_count - copies, 5 + 1);
	std::vector<float> logits(kVocab, 0.0f);
	CHECK(be->final_norm_and_lm_head(1u, true, logits.data()) == 0);
	CHECK_EQ(s->pending_async_ops, 0); /* the logits copy is synchronized before returning */

	const auto all = launches();
	CHECK(all.size() > 100u);
	CHECK(all.front().name == "embed_lookup");
	CHECK(all.back().name == "ink2_softcap");
	CHECK_EQ(all.back().g[0], 200u / 200u * ((kVocab + 255u) / 256u));

	/* Counts follow the 10-visit schedule: prelude {0, 1}, core {2, 3} x 3, coda {4, 5}. */
	CHECK_EQ(by_name(all, "ink2_attention").size(), kVisits);
	/* Decode fuses the Q / K / R / V preparation with the KV ring commit: one launch per visit, and the chunk
	 * path's prep + commit pair is never launched. */
	CHECK_EQ(by_name(all, "ink2_qkrv_kv_commit").size(), kVisits);
	CHECK(by_name(all, "ink2_qkrv_prep").empty());
	CHECK(by_name(all, "ink2_kv_commit").empty());
	CHECK(by_name(all, "ink2_copy_bank").empty()); /* the one-block core keeps no bank */
	CHECK_EQ(by_name(all, "ink2_conv").size(), 4u * kVisits);
	CHECK_EQ(by_name(all, "ink2_router").size(), kVisits);
	CHECK_EQ(by_name(all, "ink2_residual_merge").size(), 2u * kVisits);
	/* 9 attention mixes (layer 0 has none) + 10 FFN mixes + 4 message mixes + the final mix. */
	CHECK_EQ(by_name(all, "ink2_mix").size(), 24u);
	/* Standalone RMSNorms left after the depth mixes absorbed theirs: the embedding norm, 5 block pushes, the
	 * layer-0 attention input (no depth mix precedes it) and the 16 controller outputs (4 per message visit). */
	CHECK_EQ(by_name(all, "ink2_rmsnorm").size(), 1u + 5u + 1u + 16u);
	/* Messages exist for the 4 looped visits of passes 1 and 2: 3 attention + 1 FFN controller each. */
	CHECK_EQ(by_name(all, "ink2_ctrl_concat").size(), 16u);
	CHECK_EQ(by_name(all, "ink2_ctrl_apply").size(), 16u);
	CHECK_EQ(by_name(all, "ink2_softcap").size(), 1u);
	/* Decode never reaches the grouped matrix-core MoE kernels: one SiTU + one down launch per visit. */
	CHECK_EQ(count_prefix(all, "moe_gate_up_situ_"), static_cast<int>(kVisits));
	CHECK_EQ(by_name(all, "moe_gate_up_situ_nvfp4").size(), 8u); /* layers 0..3: 2 + 3 + 3 visits */
	CHECK_EQ(by_name(all, "moe_gate_up_situ_q8_0").size(), 2u);
	CHECK_EQ(by_name(all, "moe_down_weighted_reduce_nvfp4").size(), 8u);
	CHECK_EQ(by_name(all, "moe_down_weighted_reduce_q8_0").size(), 2u);
	CHECK_EQ(count_prefix(all, "moe_grouped_"), 0);
	CHECK(by_name(all, "moe_group_tokens").empty());
	/*
	 * The whole token in 330 launches: embedding 1, norms 23, depth mixes 24, controllers 32, convolutions 40,
	 * attention path 20 (fused commit + attention), residual merges 20, router 10, SiTU + down 20, softcap 1
	 * and 139 matmuls (8 per sliding / 10 per full visit incl. router and output projection, 12 per message
	 * visit, the output head). Before the fusions the same token needed 357.
	 */
	CHECK_EQ(all.size(), 330u);

	/* Padded lm_head keeps physical row stride kVocabPad on device and crops to kVocab on host. */
	const auto lm = by_name(all, "matmul_q8_0");
	CHECK(!lm.empty());
	CHECK_EQ(lm.back()->g[0], (kVocabPad + 3u) / 4u);
	CHECK_EQ(lm.back()->a[5], kD);        /* K */
	CHECK_EQ(lm.back()->a[6], kVocabPad); /* R */

	/* Per-visit attention arguments: window / relative extent follow the layer kind, the cache arguments the paged geometry. */
	const auto layers = visit_layers();
	const auto att = by_name(all, "ink2_attention");
	const auto kvc = by_name(all, "ink2_qkrv_kv_commit");
	CHECK_EQ(att.size(), layers.size());
	CHECK_EQ(kvc.size(), layers.size());
	KvCtx kv0;
	kv0.slots = 2u;
	CHECK(layers.size() > 1u && !is_swa_layer(layers[1]));
	const unsigned long long table_base = table_base_of(view_of(*kvc[1]), kv0, 1u); /* visit 1: a table-addressed layer */
	std::set<unsigned long long> k_caches;
	for (size_t v = 0u; v < layers.size(); v++) {
		const bool swa = is_swa_layer(layers[v]);
		const Launch &l = *att[v];
		CHECK_EQ(l.n_args, attn::Count);
		CHECK_EQ(l.g[0], 1u);  /* tokens */
		CHECK_EQ(l.g[1], kH);  /* heads */
		CHECK_EQ(l.b[0], 128u);
		CHECK_EQ(l.a[attn::H], kH);
		CHECK_EQ(l.a[attn::Hkv], kHkv);
		CHECK_EQ(l.a[attn::Hd], kHd);
		CHECK_EQ(l.a[attn::R], kRel);
		CHECK_EQ(l.a[attn::Pos], 0u);
		CHECK_EQ(l.a[attn::Window], swa ? kWindow : 0u);
		CHECK_EQ(l.a[attn::CacheEnd], 1u);                    /* the token itself is read back from the cache */
		CHECK_EQ(l.a[attn::Extent], swa ? kWindow : kExtent); /* relative extent */
		CHECK(check_kv_view(view_of(l), kv0, layers[v], 1u, table_base));
		CHECK(k_caches.insert(l.a[attn::KCache]).second);     /* every visit owns its cache */
		const Launch &c = *kvc[v];
		CHECK_EQ(c.g[0], (2u * kH + 2u * kHkv + 3u) / 4u);    /* one wave32 per Q / R / K / V head row */
		CHECK_EQ(c.g[1], 1u);
		CHECK_EQ(c.b[0], 128u);
		CHECK_EQ(c.a[commit::H], kH);
		CHECK_EQ(c.a[commit::Hkv], kHkv);
		CHECK_EQ(c.a[commit::Hd], kHd);
		CHECK_EQ(c.a[commit::R], kRel);
		CHECK(check_kv_view(view_of(c), kv0, layers[v], 1u, table_base));
		CHECK_EQ(c.a[commit::KCache], l.a[attn::KCache]);     /* the commit writes the cache attention reads */
		CHECK_EQ(c.a[commit::VCache], l.a[attn::VCache]);
		CHECK_EQ(c.a[commit::Table], l.a[attn::Table]);
	}

	/* Convolution histories of one visit sit back to back: K, V, attention out, FFN out. */
	const auto cv = by_name(all, "ink2_conv");
	for (size_t v = 0u; v < layers.size(); v++) {
		const bool swa = is_swa_layer(layers[v]);
		const Launch &kk = *cv[4u * v + 0u];
		const Launch &vv = *cv[4u * v + 1u];
		const Launch &ao = *cv[4u * v + 2u];
		const Launch &fo = *cv[4u * v + 3u];
		const unsigned long long P = kConv - 1u;
		CHECK_EQ(kk.a[5], 1u); /* tokens */
		CHECK_EQ(kk.a[6], kKvd);
		CHECK_EQ(kk.a[7], kConv);
		CHECK_EQ(kk.a[8], swa ? 0u : kHkv); /* dynamic taps on full-attention layers only */
		CHECK((kk.a[2] == 0u) == swa);
		CHECK_EQ(vv.a[3] - kk.a[3], kKvd * P * 4u);
		CHECK_EQ(ao.a[3] - vv.a[3], kKvd * P * 4u);
		CHECK_EQ(fo.a[3] - ao.a[3], kD * P * 4u);
		CHECK_EQ(ao.a[6], kD);
		CHECK_EQ(ao.a[2], 0u);
	}

	/* MoE geometry: router grid, SiTU grid (rows / 4 by tokens * top_k), per-expert scale pointer. */
	const auto rt = by_name(all, "ink2_router");
	for (const Launch *r : rt) {
		CHECK_EQ(r->g[0], 1u);
		CHECK_EQ(r->a[5], kExperts);
		CHECK_EQ(r->a[6], kTopK);
		CHECK_EQ(r->a[7], 1u);                 /* normalized routing weights */
		CHECK_EQ(r->f(8), 8.0f);               /* expert_weights_scale */
	}
	for (const char *tag : {"nvfp4", "q8_0"}) {
		for (const Launch *l : by_name(all, std::string("moe_gate_up_situ_") + tag)) {
			CHECK_EQ(l->g[0], kFf / 4u);
			CHECK_EQ(l->g[1], 1u * kTopK);
			CHECK_EQ(l->b[0], 128u);
			CHECK_EQ(l->a[5], 1u);
			CHECK_EQ(l->a[6], kD);
			CHECK_EQ(l->a[7], kFf);
			CHECK_EQ(l->a[8], kTopK);
			CHECK_EQ(l->a[9], 0u);
			CHECK_EQ(l->a[10], kExperts);
			CHECK(l->a[3] != 0u);                       /* per-expert gate/up scale */
			CHECK_EQ(l->a[13], kFf * l->a[11]);         /* up rows follow the gate rows */
			CHECK_EQ(l->f(14), 4.0f);
			CHECK_EQ(l->f(15), 25.0f);
		}
	}

	/* Epsilons, depth-mix / message nb sequence, block-push slots and producer -> consumer pointers. */
	check_wiring(kGeoDefault, all, default_wiring());
	std::printf("  [PASS] decode forward: %zu launches, per-visit arguments and geometry\n", all.size());
}

/*
 * A core spanning several attention-residual blocks: the loop bank holds the blocks pushed after the first
 * core block. One ink2_copy_bank launch per pass boundary fills it however many blocks it holds (the old
 * path issued one device copy per block), and the message mixes read that bank.
 */
void test_multi_block_core_launches()
{
	Model m;
	CHECK(m.open(kGeoTwoBlock));
	CHECK_EQ(m.cfg.n_layers, kGeoTwoBlock.layers);
	g_mock.reset_state();
	auto be = make_ready_for(m, 1u);
	CHECK(be != nullptr);
	CHECK(be->set_matmul_path(MatmulPath::Scalar) == 0);
	const mock_hip_state *s = st();

	const int32_t tok = 11;
	st()->launch_log_count = 0;
	CHECK(be->embed_tokens(&tok, 1u) == 0);
	const int copies = s->memcpy_count;
	CHECK(be->run_layer_range_slot(0u, kGeoTwoBlock.layers, 0u, 0u, 1u) == 0);
	/* prelude stream + 2 passes x (previous-pass output + stream restore); the bank is copied by a kernel; the
	 * slot's first pool block reaches the device block table in one more upload */
	CHECK_EQ(s->memcpy_count - copies, 5 + 1);
	std::vector<float> logits(kVocab, 0.0f);
	CHECK(be->final_norm_and_lm_head(1u, true, logits.data()) == 0);
	const auto all = launches();
	check_wiring(kGeoTwoBlock, all, two_block_wiring());

	/* The bank receives the blocks pushed after the first core block (slot 2 here), nothing else. */
	ScratchView sv;
	CHECK(scratch_view(all, sv));
	CHECK(sv.bank != 0u && sv.bank_out != 0u);
	const unsigned long long stride = static_cast<unsigned long long>(kScratchGrainRows) * kD;
	const auto               cb     = by_name(all, "ink2_copy_bank");
	CHECK_EQ(cb.size(), 2u); /* pass 1 and pass 2 */
	for (const Launch *l : cb) {
		CHECK_EQ(l->n_args, 5);
		CHECK_EQ(l->g[0], 1u); /* the 64-element row of one token */
		CHECK_EQ(l->g[1], 1u); /* one bank block */
		CHECK_EQ(l->b[0], 256u);
		CHECK_EQ(l->a[0], sv.blocks + 2u * sv.stride_bytes);
		CHECK_EQ(l->a[1], sv.bank);
		CHECK_EQ(l->a[2], stride);
		CHECK_EQ(l->a[3], kD);
		CHECK_EQ(l->a[4], 1u);
	}
	/* The remaining copies are plain device copies: the previous pass' stream lands in bank_out. */
	auto *x        = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(sv.x));
	auto *bank_out = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(sv.bank_out));
	const size_t row_bytes = static_cast<size_t>(kD) * 4u;
	std::memset(bank_out, 0xDD, row_bytes);
	std::memset(x, 0x77, row_bytes);
	CHECK(be->embed_tokens(&tok, 1u) == 0); /* no kernel runs under the mock: only the copies move data */
	CHECK(be->run_layer_range_slot(0u, kGeoTwoBlock.layers, 0u, 0u, 1u) == 0);
	for (size_t i = 0u; i < row_bytes; i++)
		CHECK_EQ(bank_out[i], 0x77); /* the stream at the end of the previous pass */
	be.reset();
	CHECK_EQ(st()->active_allocs, 0);
	CHECK_EQ(st()->free_while_async_pending, 0);

	/* A three-block core keeps a two-block bank: still one launch per pass boundary, still five device copies. */
	Model m3;
	CHECK(m3.open(kGeoThreeBlock));
	CHECK_EQ(m3.cfg.n_layers, kGeoThreeBlock.layers);
	g_mock.reset_state();
	auto be3 = make_ready_for(m3, 1u);
	CHECK(be3 != nullptr);
	CHECK(be3->set_matmul_path(MatmulPath::Scalar) == 0);
	st()->launch_log_count = 0;
	CHECK(be3->embed_tokens(&tok, 1u) == 0);
	const int copies3 = s->memcpy_count;
	CHECK(be3->run_layer_range_slot(0u, kGeoThreeBlock.layers, 0u, 0u, 1u) == 0);
	CHECK_EQ(s->memcpy_count - copies3, 5 + 1); /* five stream copies and the block-table upload */
	CHECK(be3->final_norm_and_lm_head(1u, true, logits.data()) == 0);
	const auto all3 = launches();
	ScratchView sv3;
	CHECK(scratch_view(all3, sv3));
	const auto cb3 = by_name(all3, "ink2_copy_bank");
	CHECK_EQ(cb3.size(), 2u);
	for (const Launch *l : cb3) {
		CHECK_EQ(l->g[1], 2u); /* both bank blocks in one grid */
		CHECK_EQ(l->a[0], sv3.blocks + 2u * sv3.stride_bytes);
		CHECK_EQ(l->a[1], sv3.bank);
		CHECK_EQ(l->a[4], 2u);
	}
	be3.reset();
	CHECK_EQ(st()->active_allocs, 0);
	CHECK_EQ(st()->free_while_async_pending, 0);
	std::printf("  [PASS] multi-block core: one bank-copy launch per pass boundary, message mixes, block-push slots\n");
}

/* A weight-format handler that keeps one shared device table for the backend's lifetime (ADR 0002 section 7). */
struct TableHandler {
	void *table  = nullptr;
	int   loads  = 0;
	int   resets = 0;
};

HipQuantOps table_handler_ops()
{
	HipQuantOps ops{};
	ops.format         = static_cast<WeightFormat>(97u);
	ops.name           = "table_handler";
	ops.load_functions = [](void *state, void *, HipQuantGetFn, const HipQuantDeviceOps *dev_ops) -> int {
		auto *h = static_cast<TableHandler *>(state);
		if (!dev_ops || !dev_ops->alloc_upload)
			return -EINVAL;
		uint8_t host[64];
		for (size_t i = 0u; i < sizeof(host); i++)
			host[i] = static_cast<uint8_t>(0xA0u + i);
		void     *dev = nullptr;
		const int rc  = dev_ops->alloc_upload(dev_ops->ctx, host, sizeof(host), dev);
		if (rc != 0)
			return rc;
		h->table = dev;
		h->loads++;
		return 0;
	};
	ops.reset = [](void *state, const HipQuantDeviceOps *dev_ops) {
		auto *h = static_cast<TableHandler *>(state);
		h->resets++;
		if (h->table && dev_ops && dev_ops->free_dev) {
			dev_ops->free_dev(dev_ops->ctx, h->table);
			dev_ops->free_dev(dev_ops->ctx, h->table); /* a repeated free must be ignored, never a second hipFree */
			h->table = nullptr;
		}
	};
	ops.validate_bundle = [](const WeightBundle &, uint32_t, uint32_t, bool) -> int { return 0; };
	ops.launch_embed    = [](const void *, const HipQuantLaunchCtx &, const HipWeight &, void *, void *,
				 uint32_t, uint32_t, int32_t) -> int { return 0; };
	ops.launch_matmul   = [](const void *, const HipQuantLaunchCtx &, void *, uint32_t, const HipWeight &,
				 void *, void *) -> int { return 0; };
	ops.launch_moe_gate_up = [](const void *, const HipQuantLaunchCtx &, void *, const HipExpertWeight &,
				    const HipExpertWeight &, bool, void *, void *, uint32_t, uint32_t, uint32_t,
				    uint32_t, uint32_t, uint32_t) -> int { return 0; };
	ops.launch_moe_down = [](const void *, const HipQuantLaunchCtx &, void *, const HipExpertWeight &, void *,
				 void *, void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) -> int {
		return 0;
	};
	return ops;
}

/*
 * Device tables a handler allocates in load_functions belong to the registry, not to the weights: a model
 * reload must not free them, teardown frees them exactly once (reset() before the pool), and a failed
 * creation after they were allocated releases them.
 */
void test_registry_tables_isolated_from_model_reload()
{
	g_mock.reset_state();
	TableHandler h;
	HipQuantOps  ops = table_handler_ops();
	{
		auto be = create_inkling2_hip_backend(g_env->lib, g_env->hsaco.path, &ops, &h);
		CHECK(be != nullptr);
		CHECK_EQ(h.loads, 1);
		CHECK(h.table != nullptr);
		CHECK_EQ(st()->active_allocs, 3); /* the placeholder, EXL3 registry scratch, and the handler's table */

		const Model &m = g_env->model;
		CHECK(be->load_model(*m.store, m.cfg, 0u, m.cfg.n_layers, true, true) == 0);
		void     *table = h.table;
		const int live  = st()->active_allocs;
		/* A reload releases the weights only; ASan flags a freed table in the reads below. */
		CHECK(be->load_model(*m.store, m.cfg, 0u, m.cfg.n_layers, true, true) == 0);
		CHECK(h.table == table);
		CHECK_EQ(h.resets, 1); /* only the registry's own load-time reset: load_model never resets handlers */
		CHECK_EQ(st()->active_allocs, live);
		const auto *bytes = static_cast<const uint8_t *>(table);
		CHECK_EQ(bytes[0], 0xA0u);
		CHECK_EQ(bytes[63], 0xA0u + 63u);
		CHECK(be->alloc_state_paged(kv_cfg(1u)) == 0);
		const auto ids = tokens(2u);
		CHECK(be->embed_tokens(ids.data(), 2u) == 0);
		CHECK(be->run_layer_range_slot(0u, m.cfg.n_layers, 0u, 0u, 2u) == 0);
	}
	CHECK(h.table == nullptr);
	CHECK_EQ(st()->active_allocs, 0);
	CHECK_EQ(st()->free_while_async_pending, 0);

	/* A failure after the table was allocated (the last kernel lookup) releases it once. */
	g_mock.reset_state();
	TableHandler counted;
	int          lookups = 0;
	{
		auto be = create_inkling2_hip_backend(g_env->lib, g_env->hsaco.path, &ops, &counted);
		CHECK(be != nullptr);
		lookups = st()->get_fn_calls;
	}
	CHECK(lookups > 0);
	CHECK_EQ(st()->active_allocs, 0);
	g_mock.reset_state();
	TableHandler failed;
	st()->fail_get_fn_index = lookups - 1;
	CHECK(create_inkling2_hip_backend(g_env->lib, g_env->hsaco.path, &ops, &failed) == nullptr);
	CHECK_EQ(failed.loads, 1);
	CHECK(failed.table == nullptr);
	CHECK_EQ(st()->active_allocs, 0);
	CHECK_EQ(st()->module_unload_count, st()->module_load_count);

	/* A handler for an already registered format is rejected before anything is loaded. */
	g_mock.reset_state();
	HipQuantOps  dup = ops;
	TableHandler unused;
	dup.format = WeightFormat::GgmlBlock;
	CHECK(create_inkling2_hip_backend(g_env->lib, g_env->hsaco.path, &dup, &unused) == nullptr);
	CHECK_EQ(unused.loads, 0);
	CHECK_EQ(st()->active_allocs, 0);
	std::printf("  [PASS] handler device tables survive model reloads and are released exactly once\n");
}

/* -------------------------------------------------------------------------- */
/* Chunked host-to-device weight upload                                        */
/* -------------------------------------------------------------------------- */

/* Contract: one host-to-device copy never exceeds 128 MiB (the DART staging window is 256 MiB). */
constexpr size_t kUploadChunk = 128u * 1024u * 1024u;

/*
 * A weight-format handler that uploads one synthetic plane through the backend's device-allocation hook (the
 * upload_raw() every weight plane takes) and records what the allocator, the copy log and the stream did
 * around it.
 */
struct BigUpload {
	const uint8_t *host          = nullptr;
	size_t         bytes         = 0u;
	void          *dev           = nullptr;
	int            rc            = 1;
	int            log_first     = 0; /* [log_first, log_last): the copy log entries of the upload */
	int            log_last      = 0;
	int            copies_before = 0; /* hipMemcpyAsync calls issued before the upload */
	int            mallocs       = 0; /* device allocations made by the upload */
	int            syncs         = 0; /* event synchronizations inside the upload */
	int            pending       = -1; /* asynchronous operations still in flight when the upload returned */
	int            live_before   = -1; /* device allocations alive before the upload ... */
	int            live_after    = -1; /* ... and the moment it returned, before any backend teardown */
};

HipQuantOps big_upload_ops()
{
	HipQuantOps ops    = table_handler_ops();
	ops.format         = static_cast<WeightFormat>(98u);
	ops.name           = "big_upload_handler";
	ops.load_functions = [](void *state, void *, HipQuantGetFn, const HipQuantDeviceOps *dev_ops) -> int {
		auto *u = static_cast<BigUpload *>(state);
		if (!dev_ops || !dev_ops->alloc_upload)
			return -EINVAL;
		const mock_hip_state *s = st();
		u->log_first            = s->copy_log_count;
		u->copies_before        = s->memcpy_count;
		const int mallocs       = s->malloc_count;
		const int syncs         = s->event_sync_count;
		u->live_before          = s->active_allocs;
		u->rc                   = dev_ops->alloc_upload(dev_ops->ctx, u->host, u->bytes, u->dev);
		u->log_last             = s->copy_log_count;
		u->pending              = s->pending_async_ops;
		u->live_after           = s->active_allocs;
		u->mallocs              = s->malloc_count - mallocs;
		u->syncs                = s->event_sync_count - syncs;
		return u->rc;
	};
	ops.reset = [](void *state, const HipQuantDeviceOps *dev_ops) {
		auto *u = static_cast<BigUpload *>(state);
		if (u->dev && dev_ops && dev_ops->free_dev)
			dev_ops->free_dev(dev_ops->ctx, u->dev);
		u->dev = nullptr;
	};
	return ops;
}

/*
 * Weight planes stream to the device in synchronized chunks of at most 128 MiB: a plane above 256 MiB becomes
 * three copies at consecutive destination / source offsets whose sizes add up to the plane, each one
 * synchronized before the next is queued, and a failing chunk drains the stream and leaks nothing.
 */
void test_chunked_h2d_upload()
{
	constexpr size_t kBigPlane = 2u * kUploadChunk + 4097u; /* > 256 MiB */
	/* Never read: the mock skips the byte movement of host-to-device copies below, so no page is touched. */
	std::unique_ptr<uint8_t[]> host(new uint8_t[kBigPlane]);

	struct Case {
		size_t bytes;
		size_t chunks;
	};
	const Case cases[] = {
		{64u, 1u},                /* a small tensor is one copy */
		{kUploadChunk - 1u, 1u},
		{kUploadChunk, 1u},       /* exactly one full chunk */
		{kUploadChunk + 1u, 2u},  /* one byte more: a second, one-byte chunk */
		{2u * kUploadChunk, 2u},
		{kBigPlane, 3u},          /* 128 MiB + 128 MiB + 4097 B */
	};
	int copies_before_upload = -1;
	for (const Case &c : cases) {
		g_mock.reset_state();
		st()->copy_skip_h2d_data = 1;
		BigUpload u;
		u.host  = host.get();
		u.bytes = c.bytes;
		HipQuantOps ops = big_upload_ops();
		{
			auto be = create_inkling2_hip_backend(g_env->lib, g_env->hsaco.path, &ops, &u);
			CHECK(be != nullptr);
			CHECK_EQ(u.rc, 0);
			CHECK(u.dev != nullptr);
			CHECK_EQ(u.mallocs, 1); /* one device allocation holds the whole plane */
			CHECK_EQ(u.log_last - u.log_first, static_cast<int>(c.chunks));
			CHECK_EQ(u.syncs, static_cast<int>(c.chunks)); /* every chunk is synchronized before the next */
			size_t copied = 0u;
			for (size_t k = 0u; k < c.chunks; k++) {
				const mock_hip_copy_record &r    = st()->copy_log[u.log_first + static_cast<int>(k)];
				const size_t                want = std::min(kUploadChunk, c.bytes - k * kUploadChunk);
				CHECK_EQ(r.kind, MOCK_HIP_COPY_H2D);
				CHECK(r.dst == static_cast<uint8_t *>(u.dev) + k * kUploadChunk); /* consecutive destination offsets */
				CHECK(r.src == host.get() + k * kUploadChunk);
				CHECK_EQ(r.bytes, want);
				CHECK(r.bytes <= kUploadChunk);
				copied += r.bytes;
			}
			CHECK_EQ(copied, c.bytes);              /* nothing lost, nothing copied twice */
			CHECK_EQ(u.pending, 0);                 /* the host source is releasable on return */
			copies_before_upload = u.copies_before;
		}
		CHECK_EQ(st()->active_allocs, 0);
		CHECK_EQ(st()->free_while_async_pending, 0);
	}

	/* A failing chunk fails the upload and the backend, drains the stream before any buffer is freed and leaks
	 * nothing: the first, a middle and the last chunk of the > 256 MiB plane in turn. */
	CHECK(copies_before_upload >= 0);
	for (int fail_chunk = 0; fail_chunk < 3; fail_chunk++) {
		g_mock.reset_state();
		st()->copy_skip_h2d_data = 1;
		st()->fail_memcpy_after  = copies_before_upload + fail_chunk;
		BigUpload u;
		u.host  = host.get();
		u.bytes = kBigPlane;
		HipQuantOps ops = big_upload_ops();
		CHECK(create_inkling2_hip_backend(g_env->lib, g_env->hsaco.path, &ops, &u) == nullptr);
		CHECK_EQ(u.rc, -EIO);
		CHECK(u.dev == nullptr);
		CHECK_EQ(u.mallocs, 1);
		CHECK_EQ(u.live_after, u.live_before); /* the failed plane is freed on return, not at backend teardown */
		CHECK_EQ(u.log_last - u.log_first, fail_chunk); /* the chunks before the failing one went through */
		CHECK_EQ(st()->active_allocs, 0);
		CHECK_EQ(st()->free_while_async_pending, 0);
		CHECK_EQ(st()->pending_async_ops, 0);
	}
	std::printf("  [PASS] weight planes upload in <= 128 MiB synchronized chunks (%zu-byte plane: 3 copies)\n",
		    kBigPlane);
}

/* -------------------------------------------------------------------------- */
/* Token-grouped SiTU matrix-core MoE prefill                                  */
/* -------------------------------------------------------------------------- */

/* The forward of one `n`-token chunk (embedding included) on the default checkpoint. */
bool chunk_launches(uint32_t n, MatmulPath path, std::vector<Launch> &out)
{
	g_mock.reset_state();
	auto be = make_ready(1u);
	REQUIRE(be != nullptr);
	REQUIRE(be->set_matmul_path(path) == 0);
	const auto ids = tokens(n);
	st()->launch_log_count = 0;
	REQUIRE(be->embed_tokens(ids.data(), n) == 0);
	REQUIRE(be->run_layer_range_slot(0u, kLayers, 0u, 0u, n) == 0);
	out = launches();
	REQUIRE(be->sync() == 0);
	return true;
}

/* The launches that make up the MoE of every visit, in order: the router, then the experts' kernels. */
std::vector<const Launch *> moe_launches(const std::vector<Launch> &all)
{
	static const char *const kPrefixes[] = {"ink2_router", "moe_group", "moe_gather", "moe_ungroup",
						"moe_gate_up", "moe_down"};
	std::vector<const Launch *> out;
	for (const Launch &l : all) {
		for (const char *p : kPrefixes) {
			if (l.name.compare(0u, std::strlen(p), p) == 0) {
				out.push_back(&l);
				break;
			}
		}
	}
	return out;
}

/*
 * With the matrix-core path active and at least 8 tokens, every visit sorts the (token, slot) pairs by local
 * expert, gathers the activations, runs the grouped SiTU gate+up and the grouped down projection and un-groups
 * the weighted rows. Decode, short chunks and an explicit scalar path keep the per-token kernels.
 */
void test_grouped_situ_prefill_dispatch()
{
	constexpr uint32_t n = 12u;
	const auto         layers = visit_layers();
	/* Tile bound of the grouped grids: min(24 routed rows, 8 experts + 24 / 64). */
	const uint32_t max_tiles = moe_max_group_tiles(n, kTopK, kExperts, 64u);
	CHECK_EQ(max_tiles, 8u);

	for (MatmulPath path : {MatmulPath::Auto, MatmulPath::Wmma}) {
		std::vector<Launch> all;
		if (!chunk_launches(n, path, all))
			return;
		const auto moe = moe_launches(all);
		CHECK_EQ(moe.size(), 6u * kVisits); /* router + 5 grouped kernels per visit */
		for (size_t v = 0u; v < kVisits; v++) {
			const bool               nv  = nvfp4_layer(layers[v]);
			const std::string        tag = nv ? "nvfp4" : "q8_0";
			const unsigned long long rb  = nv ? 36u : 68u; /* weight row bytes at K = 64 */
			const Launch &rt = *moe[6u * v + 0u], &grp = *moe[6u * v + 1u], &gat = *moe[6u * v + 2u];
			const Launch &gu = *moe[6u * v + 3u], &dn = *moe[6u * v + 4u], &ung = *moe[6u * v + 5u];
			CHECK(rt.name == "ink2_router");
			CHECK(grp.name == "moe_group_tokens");
			CHECK(gat.name == "moe_gather_sorted_x");
			CHECK(gu.name == "moe_grouped_gate_up_situ_" + tag + "_wmma");
			CHECK(dn.name == "moe_grouped_down_" + tag + "_wmma");
			CHECK(ung.name == "moe_ungroup_weighted_reduce");

			/* 1. sort: one 256-thread workgroup over the routed ids of all local experts */
			CHECK_EQ(grp.g[0], 1u);
			CHECK_EQ(grp.g[1], 1u);
			CHECK_EQ(grp.b[0], 256u);
			CHECK_EQ(grp.a[0], rt.a[3]);
			CHECK_EQ(grp.a[6], n);
			CHECK_EQ(grp.a[7], kTopK);
			CHECK_EQ(grp.a[8], 0u);
			CHECK_EQ(grp.a[9], kExperts);
			/* 2. gather: one workgroup per (token, slot) row, rows past the device-side total exit */
			CHECK_EQ(gat.g[0], n * kTopK);
			CHECK_EQ(gat.b[0], 256u);
			CHECK_EQ(gat.a[1], grp.a[2]);
			CHECK_EQ(gat.a[2], grp.a[1]);
			CHECK_EQ(gat.a[4], kExperts);
			CHECK_EQ(gat.a[5], kD);
			/* 3. grouped SiTU gate+up: 64-column tiles x the tile bound, 128 threads (4 wave32s) */
			CHECK_EQ(gu.g[0], (kFf + 63u) / 64u);
			CHECK_EQ(gu.g[1], max_tiles);
			CHECK_EQ(gu.b[0], 128u);
			CHECK_EQ(gu.a[0], gat.a[3]);
			CHECK(gu.a[1] != 0u);                 /* the fused [gate; up] expert planes */
			CHECK(gu.a[2] != 0u);                 /* per-expert gate / up scale */
			CHECK_EQ(gu.a[3], grp.a[4]);          /* tile map and tile count come from the sort */
			CHECK_EQ(gu.a[4], grp.a[5]);
			CHECK_EQ(gu.a[6], kD);
			CHECK_EQ(gu.a[7], kFf);
			CHECK_EQ(gu.a[8], 0u);                /* first local expert */
			CHECK_EQ(gu.a[9], rb);
			CHECK_EQ(gu.a[10], 2u * kFf * rb);    /* expert stride */
			CHECK_EQ(gu.a[11], kFf * rb);         /* up rows follow the gate rows */
			CHECK(gu.f(12) == 4.0f);
			CHECK(gu.f(13) == 25.0f);
			/* 4. grouped down projection writes back over the gathered rows */
			CHECK_EQ(dn.g[0], (kD + 63u) / 64u);
			CHECK_EQ(dn.g[1], max_tiles);
			CHECK_EQ(dn.b[0], 128u);
			CHECK_EQ(dn.a[0], gu.a[5]);
			CHECK_EQ(dn.a[2], grp.a[4]);
			CHECK_EQ(dn.a[3], grp.a[5]);
			CHECK_EQ(dn.a[4], gat.a[3]);
			CHECK_EQ(dn.a[5], kFf);
			CHECK_EQ(dn.a[6], kD);
			CHECK_EQ(dn.a[7], rb);
			CHECK_EQ(dn.a[8], kD * rb);
			/* 5. weighted un-group: one row of 256-column strips per token, in fixed slot order */
			CHECK_EQ(ung.g[0], (kD + 255u) / 256u);
			CHECK_EQ(ung.g[1], n);
			CHECK_EQ(ung.b[0], 256u);
			CHECK_EQ(ung.a[0], dn.a[4]);
			CHECK_EQ(ung.a[1], grp.a[3]);
			CHECK_EQ(ung.a[2], rt.a[4]);
			CHECK_EQ(ung.a[4], n);
			CHECK_EQ(ung.a[5], kD);
			CHECK_EQ(ung.a[6], kTopK);
		}
		CHECK_EQ(by_name(all, "moe_grouped_gate_up_situ_nvfp4_wmma").size(), 8u); /* layers 0..3: 2 + 3 + 3 visits */
		CHECK_EQ(by_name(all, "moe_grouped_gate_up_situ_q8_0_wmma").size(), 2u);
		CHECK_EQ(count_prefix(all, "moe_gate_up_situ_"), 0);
		CHECK_EQ(count_prefix(all, "moe_down_weighted_reduce_"), 0);
	}

	/* Below 8 tokens, or on an explicit scalar path, the per-token SiTU / down kernels run instead. */
	struct PerToken {
		uint32_t  n;
		MatmulPath path;
	};
	for (const PerToken &c : {PerToken{7u, MatmulPath::Auto}, PerToken{12u, MatmulPath::Scalar}}) {
		std::vector<Launch> all;
		if (!chunk_launches(c.n, c.path, all))
			return;
		CHECK_EQ(count_prefix(all, "moe_grouped_"), 0);
		CHECK(by_name(all, "moe_group_tokens").empty());
		CHECK(by_name(all, "moe_gather_sorted_x").empty());
		CHECK(by_name(all, "moe_ungroup_weighted_reduce").empty());
		CHECK_EQ(count_prefix(all, "moe_gate_up_situ_"), static_cast<int>(kVisits));
		CHECK_EQ(count_prefix(all, "moe_down_weighted_reduce_"), static_cast<int>(kVisits));
		for (const Launch *l : by_name(all, "moe_gate_up_situ_nvfp4"))
			CHECK_EQ(l->g[1], c.n * kTopK); /* one workgroup row per (token, slot) */
	}

	/* The threshold itself: exactly kMoeGroupMinTokens tokens already take the grouped path. */
	std::vector<Launch> at_threshold;
	if (!chunk_launches(kMoeGroupMinTokens, MatmulPath::Auto, at_threshold))
		return;
	CHECK_EQ(by_name(at_threshold, "moe_group_tokens").size(), kVisits);
	CHECK_EQ(count_prefix(at_threshold, "moe_gate_up_situ_"), 0);
	for (const Launch *l : by_name(at_threshold, "moe_grouped_gate_up_situ_nvfp4_wmma"))
		CHECK_EQ(l->g[1], moe_max_group_tiles(kMoeGroupMinTokens, kTopK, kExperts, 64u));
	std::printf("  [PASS] grouped SiTU matrix-core MoE: 12-token prefill sequence, per-token fallbacks\n");
}

void test_prefill_and_batched_launches()
{
	g_mock.reset_state();
	auto be = make_ready(2u);
	CHECK(be != nullptr);

	/* Chunked prefill larger than the sliding window; Auto routes the quantized matmuls to WMMA. */
	const uint32_t n = 9u; /* > kWindow and >= kWmmaMinTokens */
	const auto ids = tokens(n);
	st()->launch_log_count = 0;
	CHECK(be->embed_tokens(ids.data(), n) == 0);
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 5u, n) == 0);
	auto all = launches();
	const auto layers = visit_layers();
	const auto att = by_name(all, "ink2_attention");
	const auto com = by_name(all, "ink2_kv_commit");
	const auto prep = by_name(all, "ink2_qkrv_prep");
	CHECK_EQ(att.size(), layers.size());
	CHECK_EQ(com.size(), layers.size());
	CHECK_EQ(prep.size(), layers.size());
	KvCtx kv0;
	kv0.slots = 2u;
	CHECK(layers.size() > 1u && !is_swa_layer(layers[1]));
	const unsigned long long table_base = table_base_of(view_of(*att[1]), kv0, 0u); /* visit 1: a table-addressed layer */
	for (size_t v = 0u; v < layers.size(); v++) {
		const bool swa = is_swa_layer(layers[v]);
		const Launch &a = *att[v], &k = *com[v], &p = *prep[v];
		CHECK_EQ(a.n_args, attn::Count);
		CHECK_EQ(a.g[0], n);
		CHECK_EQ(a.a[attn::Pos], 5u);
		CHECK_EQ(a.a[attn::CacheEnd], 5u); /* a chunk reads its own keys (from pos on) from the staged rows */
		CHECK(check_kv_view(view_of(a), kv0, layers[v], 0u, table_base));
		CHECK_EQ(a.a[attn::KChunk], p.a[prep::KOut]); /* the attention reads the rows the preparation staged ... */
		CHECK_EQ(a.a[attn::VChunk], p.a[prep::VOut]);
		CHECK_EQ(k.a[kvc::KChunk], p.a[prep::KOut]);  /* ... and the commit moves those same rows into the cache */
		CHECK_EQ(k.a[kvc::VChunk], p.a[prep::VOut]);
		CHECK(check_kv_view(view_of_kv_commit(k), kv0, layers[v], 0u, table_base, false));
		CHECK_EQ(k.a[kvc::KCache], a.a[attn::KCache]);
		CHECK_EQ(k.a[kvc::VCache], a.a[attn::VCache]);
		CHECK_EQ(k.a[kvc::Table], a.a[attn::Table]);
		/* A sliding visit only keeps its newest 16 * ring_blocks positions (32 here, more than the 9-token chunk),
		 * so a long chunk commits just its tail; the 9 tokens all fit. */
		const unsigned long long ring = kv0.ring_blocks(layers[v]);
		const unsigned long long keep = swa ? ring * 16u : n;
		const unsigned long long t0   = n > keep ? n - keep : 0u;
		const unsigned long long words = std::max(kv0.row_k(), kv0.row_v()) / 2u;
		CHECK_EQ(k.a[kvc::Hkv], kHkv);
		CHECK_EQ(k.a[kvc::Pos], 5u);
		CHECK_EQ(k.a[kvc::T0], t0);
		CHECK_EQ(k.a[kvc::NWrite], n - t0);
		CHECK_EQ(k.g[0], ((n - t0) * kHkv * words + 255u) / 256u); /* one thread per 16-bit word of each row */
		CHECK_EQ(k.b[0], 256u);
		CHECK_EQ(p.n_args, prep::Count);
		CHECK_EQ(p.g[0], (2u * kH + 2u * kHkv + 3u) / 4u);
		CHECK_EQ(p.g[1], n);
		CHECK_EQ(p.a[prep::Pos], 5u);
		CHECK_EQ(p.a[prep::Tau], swa ? 0u : 1u);    /* tau only on full layers */
		CHECK_EQ(p.a[prep::Floor], kLogFloor);
		CHECK_EQ(p.a[prep::TypeK], 0u);             /* F16 rows */
		CHECK_EQ(p.a[prep::TypeV], 0u);
		CHECK_EQ(p.a[prep::RowK], kv0.row_k());
		CHECK_EQ(p.a[prep::RowV], kv0.row_v());
	}
	CHECK(by_name(all, "ink2_qkrv_kv_commit").empty()); /* the fused commit is a single-token kernel */
	/* 9 >= 8 tokens on the matrix-core path: every visit runs the token-grouped SiTU sequence, never the
	 * per-token SiTU / down kernels. */
	CHECK_EQ(by_name(all, "moe_group_tokens").size(), kVisits);
	CHECK_EQ(count_prefix(all, "moe_grouped_gate_up_situ_"), static_cast<int>(kVisits));
	CHECK_EQ(count_prefix(all, "moe_grouped_down_"), static_cast<int>(kVisits));
	CHECK_EQ(count_prefix(all, "moe_gate_up_situ_"), 0);
	CHECK_EQ(count_prefix(all, "moe_down_weighted_reduce_"), 0);
	CHECK(!by_name(all, "matmul_q8_0_wmma").empty());
	CHECK(by_name(all, "matmul_q8_0").size() <= 1u); /* only the F32 / small matrices stay scalar */
	CHECK(!by_name(all, "matmul_f32").empty());      /* the router and controllers keep exact FP32 */

	/* The padded batch path: one single-token pass per item over its own scratch row. */
	st()->launch_log_count = 0;
	const int32_t two[2] = {5, 9};
	BatchItem items[2] = {{0u, 6u}, {1u, 2u}};
	CHECK(be->embed_tokens(two, 2u) == 0);
	CHECK(be->run_layer_range_batched(0u, kLayers, items, 2u) == 0);
	all = launches();
	const auto batt = by_name(all, "ink2_attention");
	CHECK_EQ(batt.size(), 2u * kVisits);
	for (size_t v = 0u; v < kVisits; v++) {
		CHECK_EQ(batt[v]->a[attn::Pos], 6u);           /* item 0 */
		CHECK_EQ(batt[kVisits + v]->a[attn::Pos], 2u); /* item 1 */
		/* The cache arrays belong to the visit, not to a slot: both items address the same arrays, each through
		 * its own block-table row or ring (checked below). */
		CHECK_EQ(batt[v]->a[attn::KCache], batt[kVisits + v]->a[attn::KCache]);
		CHECK_EQ(batt[v]->a[attn::VCache], batt[kVisits + v]->a[attn::VCache]);
		CHECK_EQ(batt[v]->a[attn::Q] + kQd * 4u, batt[kVisits + v]->a[attn::Q]); /* next token row of the scratch */
	}
	/* Every single-token pass commits its token's row into its own slot's blocks in the fused Q / K / R / V
	 * kernel and the attention then reads the token's own K / V back from the cache (cache_end = pos + 1). */
	const auto bkvc = by_name(all, "ink2_qkrv_kv_commit");
	CHECK_EQ(bkvc.size(), 2u * kVisits);
	CHECK(by_name(all, "ink2_qkrv_prep").empty());
	CHECK(by_name(all, "ink2_kv_commit").empty());
	const unsigned long long item_pos[2] = {6u, 2u};
	for (size_t i = 0u; i < 2u; i++) {
		for (size_t v = 0u; v < kVisits; v++) {
			const Launch &c = *bkvc[i * kVisits + v];
			const Launch &a = *batt[i * kVisits + v];
			CHECK_EQ(c.a[commit::Pos], item_pos[i]);
			CHECK_EQ(a.a[attn::Pos], item_pos[i]);
			CHECK_EQ(a.a[attn::CacheEnd], item_pos[i] + 1u);
			CHECK(check_kv_view(view_of(c), kv0, layers[v], static_cast<uint32_t>(i), table_base));
			CHECK(check_kv_view(view_of(a), kv0, layers[v], static_cast<uint32_t>(i), table_base));
			CHECK_EQ(c.a[commit::KCache], a.a[attn::KCache]);
			CHECK_EQ(c.a[commit::VCache], a.a[attn::VCache]);
			CHECK_EQ(c.a[commit::Table], a.a[attn::Table]);
		}
	}
	std::vector<float> logits(2u * kVocab, 0.0f);
	CHECK(be->final_norm_and_lm_head(2u, false, logits.data()) == 0);
	all = launches();
	CHECK_EQ(by_name(all, "ink2_softcap").back()->a[1], 2u * kVocabPad);

	/* reset_slot clears the convolution history of that slot and returns its pool blocks (slot 0 keeps its own). */
	CHECK_EQ(be->kv_pool_stats().used_blocks, 2u); /* one block per slot: slot 0 up to position 13, slot 1 up to 2 */
	const int memsets = st()->memset_count;
	be->reset_slot(1u);
	CHECK_EQ(st()->memset_count, memsets + 1);
	CHECK_EQ(be->kv_pool_stats().used_blocks, 1u);
	be->reset_slot(99u); /* out of range: silent no-op */
	CHECK_EQ(st()->memset_count, memsets + 1);
	CHECK_EQ(be->kv_pool_stats().used_blocks, 1u);
	CHECK(be->sync() == 0);
	std::printf("  [PASS] chunked prefill past the window and batched decode launch structure\n");
}

/* -------------------------------------------------------------------------- */
/* 4. Unsupported / invalid requests                                           */
/* -------------------------------------------------------------------------- */

void test_rejections()
{
	g_mock.reset_state();
	auto be = make_backend();
	CHECK(be != nullptr);
	const Model &m = g_env->model;

	/* Nothing is loaded yet. */
	const int32_t tok = 1;
	CHECK(be->alloc_state_paged(kv_cfg(1u)) == -EINVAL);
	CHECK(be->embed_tokens(&tok, 1u) == -EINVAL);
	std::vector<float> logits(kVocab);
	CHECK(be->final_norm_and_lm_head(1u, true, logits.data()) == -EINVAL);

	/* Load requests the backend cannot honour are rejected before any weight is read. */
	ExpertSlice slice{};
	slice.load_mtp = true;
	CHECK(be->load_model(*m.store, m.cfg, 0u, kLayers, true, true, slice) == -ENOTSUP);
	slice = ExpertSlice{};
	slice.experts_only = true; /* an experts-only worker carries neither the embedding nor the head */
	CHECK(be->load_model(*m.store, m.cfg, 0u, kLayers, true, true, slice) == -EINVAL);
	CHECK(be->load_model(*m.store, m.cfg, 0u, kLayers, true, false, slice) == -EINVAL);
	CHECK(be->load_model(*m.store, m.cfg, 0u, kLayers, false, true, slice) == -EINVAL);
	slice = ExpertSlice{};
	slice.exp_start = kExperts + 1u; /* expert range outside the checkpoint */
	CHECK(be->load_model(*m.store, m.cfg, 0u, kLayers, true, true, slice) == -EINVAL);
	slice = ExpertSlice{};
	slice.exp_start = 5u;
	slice.exp_end   = 2u;
	CHECK(be->load_model(*m.store, m.cfg, 0u, kLayers, true, true, slice) == -EINVAL);
	slice = ExpertSlice{};
	slice.exp_end = kExperts + 1u;
	CHECK(be->load_model(*m.store, m.cfg, 0u, kLayers, true, true, slice) == -EINVAL);
	CHECK(be->load_model(*m.store, m.cfg, 4u, 3u, true, true) == -EINVAL);           /* reversed layer range */
	CHECK(be->load_model(*m.store, m.cfg, 0u, kLayers + 1u, true, true) == -EINVAL); /* beyond the stack */
	ModelConfig other = m.cfg;
	other.arch = ArchKind::Llama;
	CHECK(be->load_model(*m.store, other, 0u, kLayers, true, true) == -EINVAL);
	CHECK_EQ(st()->malloc_count, 2); /* placeholder + EXL3 registry scratch: every rejection precedes any upload */

	/* Dimensions outside the kernel bounds are rejected before any weight is read. */
	ModelConfig big_head = m.cfg;
	big_head.head_dim = 512u;
	CHECK(be->load_model(*m.store, big_head, 0u, kLayers, true, true) == -ENOTSUP);
	ModelConfig many_blocks = m.cfg;
	many_blocks.n_layers = 70u;
	many_blocks.inkling2.attn_res_block = 1u;
	CHECK(be->load_model(*m.store, many_blocks, 0u, 70u, true, true) == -ENOTSUP);
	ModelConfig many_experts = m.cfg;
	many_experts.n_experts = 1024u;
	CHECK(be->load_model(*m.store, many_experts, 0u, kLayers, true, true) == -ENOTSUP);
	CHECK_EQ(st()->malloc_count, 2);

	CHECK(be->load_model(*m.store, m.cfg, 0u, kLayers, true, true) == 0);
	/* A quantized row is whole 32-element groups: the fixture's head_dim of 16 cannot hold one. An unknown type
	 * is as invalid. Nothing is allocated for a rejected request. */
	const int state_mallocs = st()->malloc_count;
	KvPoolConfig kv = kv_cfg(2u, KvCacheType::Q8_0);
	CHECK(be->alloc_state_paged(kv) == -EINVAL);
	kv = kv_cfg(2u, KvCacheType::TQ4, KvCacheType::F16);
	CHECK(be->alloc_state_paged(kv) == -EINVAL);
	kv = kv_cfg(2u, KvCacheType::F16, KvCacheType::Q4_0);
	CHECK(be->alloc_state_paged(kv) == -EINVAL);
	kv = kv_cfg(2u, KvCacheType::F16, KvCacheType::TQ3);
	CHECK(be->alloc_state_paged(kv) == -EINVAL);
	kv = kv_cfg(2u, KvCacheType::Q4_0, KvCacheType::Q8_0);
	CHECK(be->alloc_state_paged(kv) == -EINVAL);
	kv = kv_cfg(2u, static_cast<KvCacheType>(7u));
	CHECK(be->alloc_state_paged(kv) == -EINVAL);
	kv = kv_cfg(2u, KvCacheType::F16, static_cast<KvCacheType>(8u));
	CHECK(be->alloc_state_paged(kv) == -EINVAL);
	CHECK_EQ(st()->malloc_count, state_mallocs);
	CHECK(be->alloc_state_paged(kv_cfg(0u)) == -EINVAL);
	CHECK(be->alloc_state_paged(kv_cfg(kMaxBatchSlots + 1u)) == -EINVAL);
	kv = kv_cfg(2u);
	kv.max_seq_len = 0u;
	CHECK(be->alloc_state_paged(kv) == -EINVAL);
	CHECK(be->alloc_state_paged(kv_cfg(2u)) == 0);
	CHECK(be->alloc_state_paged(kv_cfg(2u, KvCacheType::BF16)) == 0);
	CHECK(be->alloc_state_paged(kv_cfg(2u, KvCacheType::F8_E4M3)) == 0);
	CHECK(be->alloc_state_paged(kv_cfg(2u)) == 0);
	CHECK_EQ(be->max_slots(), 2u);

	/* Forward preconditions. */
	const auto ids = tokens(3u);
	CHECK(be->embed_tokens(nullptr, 1u) == -EINVAL);
	CHECK(be->embed_tokens(ids.data(), 0u) == -EINVAL);
	const int32_t bad_hi[2] = {1, static_cast<int32_t>(kVocab)}; /* the padded rows are not tokens */
	const int32_t bad_lo[2] = {1, -1};
	CHECK(be->embed_tokens(bad_hi, 2u) == -EINVAL);
	CHECK(be->embed_tokens(bad_lo, 2u) == -EINVAL);
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 0u, 1u) == -EINVAL); /* nothing embedded */
	CHECK(be->embed_tokens(ids.data(), 3u) == 0);
	CHECK(be->run_layer_range_slot(2u, 2u, 0u, 0u, 3u) == 0);             /* empty range */
	CHECK(be->run_layer_range_slot(0u, kLayers, 2u, 0u, 3u) == -EINVAL);  /* slot out of range */
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 0u, 4u) == -EINVAL);  /* more than embedded */
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 0u, 0u) == -EINVAL);
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, kMaxSeq, 1u) == -EINVAL);
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, kMaxSeq - 2u, 3u) == -EINVAL);
	CHECK(be->run_layer_range_slot(0u, kVisits + 1u, 0u, 0u, 3u) == -EINVAL); /* past the visit schedule */
	/* Visit ranges: [0, 3) runs the first three visits, the next range has to start where the state stands. */
	CHECK(be->run_layer_range_slot(0u, 3u, 0u, 0u, 3u) == 0);
	CHECK(be->run_layer_range_slot(1u, kLayers, 0u, 0u, 3u) == -EINVAL); /* behind the state (visit 3) */
	CHECK(be->run_layer_range_slot(4u, kVisits, 0u, 0u, 3u) == -EINVAL); /* ahead of it */
	CHECK(be->run_layer_range_slot(3u, kVisits, 0u, 0u, 3u) == 0);       /* the rest of the schedule */
	CHECK(be->embed_tokens(ids.data(), 3u) == 0);
	BatchItem dup[2] = {{0u, 0u}, {0u, 1u}};
	CHECK(be->run_layer_range_batched(0u, kLayers, dup, 2u) == -EINVAL);
	BatchItem oob[1] = {{0u, kMaxSeq}};
	CHECK(be->run_layer_range_batched(0u, kLayers, oob, 1u) == -EINVAL);
	BatchItem ok2[2] = {{0u, 0u}, {1u, 0u}};
	CHECK(be->run_layer_range_batched(0u, kLayers, ok2, 0u) == 0);
	CHECK(be->run_layer_range_batched(0u, 3u, ok2, 2u) == 0);            /* visit range [0, 3) */
	CHECK(be->run_layer_range_batched(4u, kVisits, ok2, 2u) == -EINVAL); /* ahead of the state */
	CHECK(be->run_layer_range_batched(3u, kVisits, ok2, 2u) == 0);
	CHECK(be->embed_tokens(ids.data(), 1u) == 0);
	CHECK(be->run_layer_range_batched(0u, kLayers, ok2, 2u) == -EINVAL); /* more items than embedded rows */
	CHECK(be->embed_tokens(ids.data(), 3u) == 0);
	CHECK(be->final_norm_and_lm_head(1u, true, nullptr) == -EINVAL);
	CHECK(be->final_norm_and_lm_head(0u, true, logits.data()) == -EINVAL);

	/* The head only serves the tokens the last pass forwarded: a run over 2 of the 3 embedded tokens leaves 2. */
	std::vector<float> two_rows(2u * kVocab);
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 0u, 2u) == 0);
	CHECK(be->final_norm_and_lm_head(3u, false, logits.data()) == -EINVAL);
	CHECK(be->final_norm_and_lm_head(2u, false, two_rows.data()) == 0);
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 0u, 3u) == -EINVAL); /* the state holds 2 rows now */
	CHECK(be->embed_tokens(ids.data(), 3u) == 0);
	CHECK(be->run_layer_range_batched(0u, kLayers, ok2, 2u) == 0);       /* one row per item */
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 0u, 3u) == -EINVAL);
	CHECK(be->final_norm_and_lm_head(3u, false, logits.data()) == -EINVAL);
	CHECK(be->embed_tokens(ids.data(), 3u) == 0);

	/* Boundary transport needs a slab; the layer-state transport, snapshots and the Metal-4-only matmul path
	 * stay unsupported. */
	CHECK(be->write_hidden_to_shared(nullptr, 0u, 1u, false) == -EINVAL);
	CHECK(be->read_hidden_from_shared(nullptr, 0u, 1u, true) == -EINVAL);
	CHECK_EQ(be->layer_state_bytes(0u, 4u), 0u);
	CHECK(be->export_layer_state(0u, 0u, 1u, nullptr, 0u) == -ENOTSUP);
	CHECK(be->import_layer_state(0u, 0u, 1u, nullptr, 0u) == -ENOTSUP);
	CHECK(be->snapshot_recurrent_state() == -ENOTSUP);
	CHECK(be->rollback_recurrent_state() == -ENOTSUP);
	CHECK(be->set_matmul_path(MatmulPath::Mpp) == -ENOTSUP);
	CHECK(be->set_matmul_path(MatmulPath::Wmma) == 0);
	CHECK(be->active_matmul_path() == MatmulPath::Wmma);
	CHECK(be->set_matmul_path(MatmulPath::Auto) == 0);
	CHECK(be->active_matmul_path() == MatmulPath::Wmma);
	CHECK(be->set_matmul_path(MatmulPath::Scalar) == 0);
	CHECK(be->active_matmul_path() == MatmulPath::Scalar);
	CHECK(be->bind_thread() == 0);
	st()->fail_set_device = 1;
	CHECK(be->bind_thread() == -EIO);
	st()->fail_set_device = 0;

	/* A failing launch surfaces as -EIO and the next call recovers after a drain. */
	CHECK(be->embed_tokens(ids.data(), 3u) == 0);
	st()->fail_launch_after = 7;
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 0u, 3u) == -EIO);
	st()->fail_launch_after = -1;
	CHECK(be->sync() == 0);
	CHECK(be->embed_tokens(ids.data(), 3u) == 0);
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 0u, 3u) == 0);
	CHECK(be->final_norm_and_lm_head(3u, true, logits.data()) == 0);
	be.reset();
	CHECK_EQ(st()->active_allocs, 0);
	CHECK_EQ(st()->free_while_async_pending, 0);
	std::printf("  [PASS] unsupported ranges, slices, formats, sizes and transport requests\n");
}

/* -------------------------------------------------------------------------- */
/* 4b. Visit-aware layer-split primitives                                      */
/* -------------------------------------------------------------------------- */

constexpr size_t kBoundaryOff = 64u; /* a 4-byte aligned, non-zero slab offset for boundary packets */
constexpr size_t kSlabBytes   = 65536u;

unsigned long long addr(const void *p) { return static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(p)); }

/* One boundary packet crossing the slab: the copies and wire kernels of its export and of its import. */
struct Handoff {
	int                               writer = 0;
	int                               reader = 1;
	Inkling2BoundaryHeader            hdr{};
	std::vector<mock_hip_copy_record> out_copies, in_copies;
	std::vector<Launch>               out_wire, in_wire; /* pack / unpack kernel launches */
};

struct SplitRun {
	std::vector<Launch>  launches;      /* every launch of the run in order, wire kernels excluded */
	std::vector<Launch>  by_backend[2]; /* ... and what each backend issued */
	std::vector<Handoff> handoffs;
	uint64_t             slab_cpu   = 0u;
	uint64_t             slab_gpuva = 0u;
};

/* One `ids.size()`-token step on a single backend: the reference every split run is compared with. */
bool run_single(const Model &m, const std::vector<int32_t> &ids, uint32_t pos, SplitRun &out)
{
	const uint32_t n = static_cast<uint32_t>(ids.size());
	g_mock.reset_state();
	auto be = make_ready_for(m, 1u);
	REQUIRE(be != nullptr);
	st()->launch_log_count = 0;
	REQUIRE(be->embed_tokens(ids.data(), n) == 0);
	REQUIRE(be->run_layer_range_slot(0u, m.cfg.n_layers, 0u, pos, n) == 0);
	std::vector<float> logits(kVocab, 0.0f);
	REQUIRE(be->final_norm_and_lm_head(n, true, logits.data()) == 0);
	out.launches = without_wire_kernels(launches());
	return true;
}

/*
 * The same step on two backends cut at `split_layer`: the visit segments of inkling2_plan_layer_split_segments
 * alternate between them (the first owns layers [0, split_layer) and the embedding, the second the rest and the
 * head) and every handoff crosses one slab as an Inkling2BoundaryState packet.
 */
bool run_layer_split(const Model &m, uint32_t split_layer, const std::vector<int32_t> &ids, uint32_t pos,
		     bool wire_f32, bool zero_copy, SplitRun &out)
{
	const ModelConfig &cfg = m.cfg;
	const uint32_t     n   = static_cast<uint32_t>(ids.size());
	std::vector<Inkling2VisitSegment> segs;
	REQUIRE_EQ(inkling2_plan_layer_split_segments(cfg, split_layer, segs), 0);
	REQUIRE(segs.size() >= 2u);

	g_mock.reset_state();
	std::unique_ptr<ComputeBackend> be[2] = {make_backend(), make_backend()};
	REQUIRE(be[0] != nullptr && be[1] != nullptr);
	REQUIRE(be[0]->load_model(*m.store, cfg, 0u, split_layer, true, false) == 0);
	REQUIRE(be[1]->load_model(*m.store, cfg, split_layer, cfg.n_layers, false, true) == 0);
	REQUIRE(be[0]->alloc_state_paged(kv_cfg(1u)) == 0);
	REQUIRE(be[1]->alloc_state_paged(kv_cfg(1u)) == 0);
	Slab slab;
	REQUIRE(zero_copy ? slab.init_hip(*be[0], kSlabBytes) : slab.init_host(kSlabBytes));
	out.slab_cpu   = reinterpret_cast<uintptr_t>(slab.cpu());
	out.slab_gpuva = slab.gpuva();
	st()->launch_log_count = 0;
	st()->copy_log_count   = 0;

	auto record = [&](int b, int first) {
		for (const Launch &l : launches(first)) {
			if (is_wire_kernel(l.name))
				continue;
			out.launches.push_back(l);
			out.by_backend[b].push_back(l);
		}
	};
	int mark = st()->launch_log_count;
	REQUIRE(be[0]->embed_tokens(ids.data(), n) == 0);
	record(0, mark);
	int prev = -1;
	for (const Inkling2VisitSegment &sg : segs) {
		const int cur = static_cast<int>(sg.owner_gpu);
		REQUIRE(cur == 0 || cur == 1);
		if (prev >= 0) {
			Handoff h;
			h.writer          = prev;
			h.reader          = cur;
			const int w_copy  = st()->copy_log_count;
			const int w_mark  = st()->launch_log_count;
			REQUIRE(be[prev]->write_hidden_to_shared(slab.buf(), kBoundaryOff, n, wire_f32) == 0);
			h.out_copies.assign(st()->copy_log + w_copy, st()->copy_log + st()->copy_log_count);
			h.out_wire = launches(w_mark);
			std::memcpy(&h.hdr, slab.cpu() + kBoundaryOff, sizeof(h.hdr));
			const int r_copy = st()->copy_log_count;
			const int r_mark = st()->launch_log_count;
			REQUIRE(be[cur]->read_hidden_from_shared(slab.buf(), kBoundaryOff, n, wire_f32) == 0);
			h.in_copies.assign(st()->copy_log + r_copy, st()->copy_log + st()->copy_log_count);
			h.in_wire = launches(r_mark);
			out.handoffs.push_back(std::move(h));
		}
		mark = st()->launch_log_count;
		REQUIRE(be[cur]->run_layer_range_slot(sg.visit_start, sg.visit_end, 0u, pos, n) == 0);
		record(cur, mark);
		prev = cur;
	}
	REQUIRE_EQ(prev, 1); /* the head lives on the second backend */
	std::vector<float> logits(kVocab, 0.0f);
	mark = st()->launch_log_count;
	REQUIRE(be[1]->final_norm_and_lm_head(n, true, logits.data()) == 0);
	record(1, mark);
	return true;
}

bool launches_match(const std::vector<Launch> &want, const std::vector<Launch> &got)
{
	REQUIRE_EQ(got.size(), want.size());
	for (size_t i = 0u; i < want.size(); i++) {
		if (!same_shape(want[i], got[i])) {
			std::fprintf(stderr, "FAIL launch %zu: expected %s (grid %u,%u,%u), saw %s (grid %u,%u,%u)\n", i,
				     want[i].name.c_str(), want[i].g[0], want[i].g[1], want[i].g[2], got[i].name.c_str(),
				     got[i].g[0], got[i].g[1], got[i].g[2]);
			g_failures++;
			return false;
		}
	}
	return true;
}

constexpr unsigned long long kUnknownRole = ~0ull;

/* Scratch role of payload tensor `k` in a backend whose scratch is `v` (kUnknownRole: the prelude stream). */
unsigned long long tensor_role(const ScratchView &v, const Inkling2BoundaryHeader &hdr, size_t k)
{
	if (k == 0u)
		return v.x;
	if (k <= hdr.nb)
		return v.blocks + (k - 1u) * v.stride_bytes;
	size_t j = k - 1u - hdr.nb;
	if (hdr.has_prelude_x != 0u) {
		if (j == 0u)
			return kUnknownRole;
		j--;
	}
	return (j < hdr.n_bank) ? v.bank + j * v.stride_bytes : v.bank_out;
}

/*
 * One boundary packet: its header is the exact shape of the state before `visit_idx`, its tensors sit back to back
 * after the header in the order x, blk[0..nb), prelude_x, bank[0..n_bank), bank_out, and every tensor leaves the
 * writer from, and lands in the reader at, the same scratch role (device copy, or pack / unpack kernel on FP16).
 */
bool check_handoff_payload(const Handoff &h, const ModelConfig &cfg, uint32_t n, bool wire_f32, bool zero_copy,
			   uint64_t slab_cpu, uint64_t slab_gpuva, const ScratchView &w, const ScratchView &r)
{
	const Inkling2BoundaryHeader &hdr = h.hdr;
	REQUIRE_EQ(hdr.magic, kInkling2BoundaryMagic);
	REQUIRE_EQ(hdr.version, kInkling2BoundaryVersion);
	REQUIRE_EQ(hdr.n_tokens, n);
	REQUIRE_EQ(hdr.d_model, kD);
	REQUIRE_EQ(hdr.wire_f32, wire_f32 ? 1u : 0u);
	uint32_t nb = 0u, n_bank = 0u;
	bool     hp = false, hb = false;
	REQUIRE_EQ(inkling2_expected_boundary_shape(cfg, hdr.visit_idx, nb, n_bank, hp, hb), 0);
	REQUIRE_EQ(hdr.nb, nb);
	REQUIRE_EQ(hdr.n_bank, n_bank);
	REQUIRE_EQ(hdr.has_prelude_x, hp ? 1u : 0u);
	REQUIRE_EQ(hdr.has_bank, hb ? 1u : 0u);
	REQUIRE(!hb || (w.bank != 0u && r.bank != 0u));

	const size_t tensors      = inkling2_boundary_tensor_count(nb, n_bank, hp, hb);
	const size_t nd           = static_cast<size_t>(n) * kD;
	const size_t tensor_bytes = nd * (wire_f32 ? 4u : 2u);
	for (size_t k = 0u; k < tensors; k++) {
		const size_t pkt_off = kBoundaryOff + sizeof(hdr) + k * tensor_bytes; /* tensor k inside the slab */
		unsigned long long src = 0u, dst = 0u;
		if (wire_f32) {
			REQUIRE(h.out_wire.empty() && h.in_wire.empty());
			REQUIRE_EQ(h.out_copies.size(), tensors);
			REQUIRE_EQ(h.in_copies.size(), tensors);
			const mock_hip_copy_record &o  = h.out_copies[k];
			const mock_hip_copy_record &i  = h.in_copies[k];
			const unsigned long long    at = (zero_copy ? slab_gpuva : slab_cpu) + pkt_off;
			REQUIRE_EQ(o.kind, zero_copy ? MOCK_HIP_COPY_D2D : MOCK_HIP_COPY_D2H);
			REQUIRE_EQ(i.kind, zero_copy ? MOCK_HIP_COPY_D2D : MOCK_HIP_COPY_H2D);
			REQUIRE_EQ(addr(o.dst), at);
			REQUIRE_EQ(addr(i.src), at);
			REQUIRE_EQ(o.bytes, tensor_bytes);
			REQUIRE_EQ(i.bytes, tensor_bytes);
			src = addr(o.src);
			dst = addr(i.dst);
		} else if (zero_copy) {
			REQUIRE(h.out_copies.empty() && h.in_copies.empty());
			REQUIRE_EQ(h.out_wire.size(), tensors);
			REQUIRE_EQ(h.in_wire.size(), tensors);
			const Launch &p = h.out_wire[k], &u = h.in_wire[k];
			REQUIRE(p.name == "pack_fp32_to_fp16" && u.name == "unpack_fp16_to_fp32");
			REQUIRE_EQ(p.a[1], slab_gpuva);
			REQUIRE_EQ(p.a[2], pkt_off / 2u); /* offsets of the halves */
			REQUIRE_EQ(p.a[3], nd);
			REQUIRE_EQ(u.a[0], slab_gpuva);
			REQUIRE_EQ(u.a[2], pkt_off / 2u);
			REQUIRE_EQ(u.a[3], nd);
			src = p.a[0];
			dst = u.a[1];
		} else {
			REQUIRE_EQ(h.out_wire.size(), tensors);
			REQUIRE_EQ(h.in_wire.size(), tensors);
			REQUIRE_EQ(h.out_copies.size(), tensors);
			REQUIRE_EQ(h.in_copies.size(), tensors);
			const Launch &p = h.out_wire[k], &u = h.in_wire[k];
			const mock_hip_copy_record &o = h.out_copies[k], &i = h.in_copies[k];
			REQUIRE(p.name == "pack_fp32_to_fp16" && u.name == "unpack_fp16_to_fp32");
			REQUIRE_EQ(p.a[2], 0u); /* packed into the staging buffer, then copied out */
			REQUIRE_EQ(p.a[3], nd);
			REQUIRE_EQ(u.a[2], 0u);
			REQUIRE_EQ(u.a[3], nd);
			REQUIRE_EQ(o.kind, MOCK_HIP_COPY_D2H);
			REQUIRE_EQ(i.kind, MOCK_HIP_COPY_H2D);
			REQUIRE_EQ(addr(o.src), p.a[1]);
			REQUIRE_EQ(addr(o.dst), slab_cpu + pkt_off);
			REQUIRE_EQ(addr(i.dst), u.a[0]);
			REQUIRE_EQ(addr(i.src), slab_cpu + pkt_off);
			REQUIRE_EQ(o.bytes, tensor_bytes);
			REQUIRE_EQ(i.bytes, tensor_bytes);
			src = p.a[0];
			dst = u.a[1];
		}
		const unsigned long long w_role = tensor_role(w, hdr, k);
		const unsigned long long r_role = tensor_role(r, hdr, k);
		if (w_role != kUnknownRole)
			REQUIRE_EQ(src, w_role);
		if (r_role != kUnknownRole)
			REQUIRE_EQ(dst, r_role);
		REQUIRE_EQ(src - w.x, dst - r.x);
	}
	return true;
}

/*
 * Cutting the stack at layer `split_layer` and handing the Inkling2BoundaryState over a slab at every segment
 * boundary must reproduce the single-backend forward kernel for kernel (same kernels, geometry and arguments
 * everywhere: the block count of every depth mix, the loop bank, the message controllers, the block pushes),
 * on both wire formats, over a host-staged and a zero-copy slab, at loop_start, loop_end and inside the core
 * (including a core of two blocks, where a bank and the previous-pass stream are in flight).
 */
void test_layer_split_matches_single_backend()
{
	Model two;
	CHECK(two.open(kGeoTwoBlock));
	struct Case {
		const char  *what;
		const Model *model;
		uint32_t     split;
		size_t       handoffs;
	};
	const Case cases[] = {
		{"at loop_start", &g_env->model, kLoopStart, 1u},
		{"at loop_end", &g_env->model, kLoopEnd, 1u},
		{"inside the core", &g_env->model, kLoopStart + 1u, 2u * kPasses - 1u},
		{"inside a two-block core (bank in flight)", &two, 4u, 2u * kPasses - 1u},
	};
	struct Shape {
		uint32_t n, pos;
	};
	const Shape shapes[] = {{1u, 0u}, {3u, 5u}};
	struct Wire {
		bool        f32, zero_copy;
		const char *what;
	};
	const Wire wires[] = {{true, false, "FP32 host-staged"},
			      {false, false, "FP16 host-staged"},
			      {true, true, "FP32 zero-copy"},
			      {false, true, "FP16 zero-copy"}};
	size_t runs = 0u;
	for (const Case &c : cases) {
		for (const Shape &sh : shapes) {
			const auto ids = tokens(sh.n);
			SplitRun   ref;
			if (!run_single(*c.model, ids, sh.pos, ref))
				return;
			for (const Wire &w : wires) {
				SplitRun got;
				if (!run_layer_split(*c.model, c.split, ids, sh.pos, w.f32, w.zero_copy, got)) {
					std::fprintf(stderr, "  layer-split %s, n=%u, %s\n", c.what, sh.n, w.what);
					return;
				}
				CHECK_EQ(got.handoffs.size(), c.handoffs);
				if (!launches_match(ref.launches, got.launches)) {
					std::fprintf(stderr, "  layer-split %s, n=%u, %s\n", c.what, sh.n, w.what);
					return;
				}
				ScratchView view[2];
				if (!scratch_view(got.by_backend[0], view[0]) || !scratch_view(got.by_backend[1], view[1]))
					return;
				for (const Handoff &h : got.handoffs) {
					if (!check_handoff_payload(h, c.model->cfg, sh.n, w.f32, w.zero_copy, got.slab_cpu,
								   got.slab_gpuva, view[h.writer], view[h.reader])) {
						std::fprintf(stderr, "  layer-split %s, n=%u, %s, boundary before visit %u\n",
							     c.what, sh.n, w.what, h.hdr.visit_idx);
						return;
					}
				}
				runs++;
			}
		}
	}
	std::printf("  [PASS] layer-split: %zu split runs match the single-backend launch trace and boundary layout\n",
		    runs);
}

/*
 * Boundary packets are validated against the exact state a backend can be at before the visit they name; a
 * rejected packet changes nothing, and alignment, size and wire format are checked on both sides.
 */
void test_layer_split_boundary_validation()
{
	Model two;
	CHECK(two.open(kGeoTwoBlock));
	const ModelConfig &cfg = two.cfg;
	constexpr uint32_t n   = 2u;
	/* Pass 1, second visit of a two-block core: the prelude stream and a one-block bank are in flight. */
	constexpr uint32_t kCut     = 7u;
	constexpr uint32_t n_visits = 16u;
	uint32_t nb = 0u, n_bank = 0u;
	bool     hp = false, hb = false;
	CHECK_EQ(inkling2_expected_boundary_shape(cfg, kCut, nb, n_bank, hp, hb), 0);
	CHECK(hp && hb && nb == 2u && n_bank == 1u);
	const size_t total32 = inkling2_boundary_state_bytes(n, kD, nb, n_bank, hp, hb, true);
	const size_t total16 = inkling2_boundary_state_bytes(n, kD, nb, n_bank, hp, hb, false);
	CHECK(total32 > sizeof(Inkling2BoundaryHeader) && total16 < total32);

	g_mock.reset_state();
	auto writer = make_ready_for(two, 1u);
	CHECK(writer != nullptr);
	Slab slab;
	CHECK(slab.init_host(kSlabBytes));
	const auto ids = tokens(n);
	CHECK(writer->write_hidden_to_shared(slab.buf(), kBoundaryOff, n, true) == -EINVAL); /* nothing to hand over yet */
	CHECK(writer->embed_tokens(ids.data(), n) == 0);
	CHECK(writer->run_layer_range_slot(0u, kCut, 0u, 0u, n) == 0); /* visits [0, 7): not the (0, n_layers) sentinel */

	/* Export: misaligned offsets, a wrong token count and a slab that is too small are rejected. */
	for (const bool f32 : {true, false}) {
		const size_t total = f32 ? total32 : total16;
		for (const size_t skew : {1u, 2u, 3u})
			CHECK(writer->write_hidden_to_shared(slab.buf(), kBoundaryOff + skew, n, f32) == -EINVAL);
		CHECK(writer->write_hidden_to_shared(slab.buf(), kBoundaryOff, n + 1u, f32) == -EINVAL);
		CHECK(writer->write_hidden_to_shared(slab.buf(), kBoundaryOff, 0u, f32) == -EINVAL);
		CHECK(writer->write_hidden_to_shared(slab.buf(), slab.size() - total + 4u, n, f32) == -EINVAL);
		CHECK(writer->write_hidden_to_shared(slab.buf(), slab.size(), n, f32) == -EINVAL);
		CHECK(writer->write_hidden_to_shared(slab.buf(), slab.size() + 4u, n, f32) == -EINVAL);
		CHECK(writer->write_hidden_to_shared(slab.buf(), slab.size() - total, n, f32) == 0); /* exact fit */
	}

	CHECK(writer->write_hidden_to_shared(slab.buf(), kBoundaryOff, n, true) == 0);
	Inkling2BoundaryHeader good{};
	std::memcpy(&good, slab.cpu() + kBoundaryOff, sizeof(good));
	CHECK_EQ(good.visit_idx, kCut);
	CHECK_EQ(good.nb, nb);
	CHECK_EQ(good.n_bank, n_bank);
	CHECK_EQ(good.has_prelude_x, 1u);
	CHECK_EQ(good.has_bank, 1u);

	/* Import: every rejection leaves the reader without state (it cannot run the next visits). */
	auto reader = make_ready_for(two, 1u);
	CHECK(reader != nullptr);
	CHECK(reader->read_hidden_from_shared(slab.buf(), kBoundaryOff, n, false) == -EINVAL); /* wire format */
	CHECK(reader->read_hidden_from_shared(slab.buf(), kBoundaryOff, n + 1u, true) == -EINVAL);
	CHECK(reader->read_hidden_from_shared(slab.buf(), kBoundaryOff, 0u, true) == -EINVAL);
	for (const bool f32 : {true, false}) {
		/* A valid packet moved off its alignment is rejected for the alignment alone. */
		CHECK(writer->write_hidden_to_shared(slab.buf(), kBoundaryOff, n, f32) == 0);
		std::memmove(slab.cpu() + kBoundaryOff + 2u, slab.cpu() + kBoundaryOff, f32 ? total32 : total16);
		CHECK(reader->read_hidden_from_shared(slab.buf(), kBoundaryOff + 2u, n, f32) == -EINVAL);
	}
	CHECK(writer->write_hidden_to_shared(slab.buf(), kBoundaryOff, n, true) == 0);
	const size_t near_end = slab.size() - sizeof(good); /* the header fits, its payload does not */
	std::memcpy(slab.cpu() + near_end, &good, sizeof(good));
	CHECK(reader->read_hidden_from_shared(slab.buf(), near_end, n, true) == -EINVAL);
	CHECK(reader->read_hidden_from_shared(slab.buf(), slab.size() - 16u, n, true) == -EINVAL);
	CHECK(reader->read_hidden_from_shared(slab.buf(), slab.size(), n, true) == -EINVAL);

	auto mutated = [&](auto mutate) {
		Inkling2BoundaryHeader h = good;
		mutate(h);
		std::memcpy(slab.cpu() + kBoundaryOff, &h, sizeof(h));
		return reader->read_hidden_from_shared(slab.buf(), kBoundaryOff, n, true);
	};
	CHECK(mutated([](Inkling2BoundaryHeader &h) { h.magic = 0xDEADBEEFu; }) == -EINVAL);
	CHECK(mutated([](Inkling2BoundaryHeader &h) { h.version = h.version + 1u; }) == -EINVAL);
	CHECK(mutated([](Inkling2BoundaryHeader &h) { h.d_model = h.d_model + 1u; }) == -EINVAL);
	CHECK(mutated([](Inkling2BoundaryHeader &h) { h.nb = h.nb + 1u; }) == -EINVAL);
	CHECK(mutated([](Inkling2BoundaryHeader &h) { h.nb = h.nb - 1u; }) == -EINVAL);
	CHECK(mutated([](Inkling2BoundaryHeader &h) { h.n_bank = 0u; }) == -EINVAL);
	CHECK(mutated([](Inkling2BoundaryHeader &h) { h.n_bank = h.n_bank + 1u; }) == -EINVAL);
	CHECK(mutated([](Inkling2BoundaryHeader &h) { h.has_prelude_x = 0u; }) == -EINVAL);
	CHECK(mutated([](Inkling2BoundaryHeader &h) { h.has_bank = 0u; h.n_bank = 0u; }) == -EINVAL);
	CHECK(mutated([](Inkling2BoundaryHeader &h) { h.has_prelude_x = 2u; }) == -EINVAL);
	CHECK(mutated([](Inkling2BoundaryHeader &h) { h.has_bank = 2u; }) == -EINVAL);
	CHECK(mutated([](Inkling2BoundaryHeader &h) { h.visit_idx = n_visits + 1u; }) == -EINVAL);
	CHECK(mutated([](Inkling2BoundaryHeader &h) { h.visit_idx = kCut - 1u; }) == -EINVAL); /* another shape */
	CHECK(reader->run_layer_range_slot(kCut, n_visits, 0u, 0u, n) == -EINVAL);              /* nothing was adopted */

	/* The untouched packet imports, restores the depth state and lets the visits continue from visit 7. */
	std::memcpy(slab.cpu() + kBoundaryOff, &good, sizeof(good));
	CHECK(reader->read_hidden_from_shared(slab.buf(), kBoundaryOff, n, true) == 0);
	std::vector<float> logits(kVocab, 0.0f);
	CHECK(reader->final_norm_and_lm_head(n, true, logits.data()) == -EINVAL); /* the stack is not finished */
	CHECK(reader->run_layer_range_slot(kCut + 1u, n_visits, 0u, 0u, n) == -EINVAL);
	CHECK(reader->run_layer_range_slot(kCut, n_visits, 0u, 0u, n + 1u) == -EINVAL);
	CHECK(reader->run_layer_range_slot(kCut, n_visits, 0u, 0u, n) == 0);
	CHECK(reader->final_norm_and_lm_head(n, true, logits.data()) == 0);
	CHECK(reader->final_norm_and_lm_head(n + 1u, true, logits.data()) == -EINVAL);

	/* Experts-only workers hold no residual stream: neither direction is available. */
	ExpertSlice es;
	es.experts_only = true;
	auto worker = make_backend();
	CHECK(worker != nullptr);
	CHECK(worker->load_model(*two.store, cfg, 0u, cfg.n_layers, false, false, es) == 0);
	CHECK(worker->write_hidden_to_shared(slab.buf(), kBoundaryOff, n, true) == -EINVAL);
	CHECK(worker->read_hidden_from_shared(slab.buf(), kBoundaryOff, n, true) == -EINVAL);

	writer.reset();
	reader.reset();
	worker.reset();
	CHECK_EQ(st()->active_allocs, 0);
	CHECK_EQ(st()->free_while_async_pending, 0);
	std::printf("  [PASS] layer-split boundary: exact shape, alignment, size, wire format and untouched state on reject\n");
}

/* -------------------------------------------------------------------------- */
/* 4c. Expert-split primitives                                                 */
/* -------------------------------------------------------------------------- */

constexpr size_t kInOff    = 0u;     /* FFN input of the visit */
constexpr size_t kRouteOff = 16384u; /* MoeRouteHeader, expert ids, routing weights */
constexpr size_t kOutOff   = 32768u; /* the worker's partial sum */

/* Per-expert down scale of the expert-split checkpoint: distinct per expert, so a wrong expert index shows. */
std::vector<float> expert_down_scales()
{
	std::vector<float> s(kExperts);
	for (uint32_t e = 0u; e < kExperts; e++)
		s[e] = 1.0f + static_cast<float>(e);
	return s;
}

void *dev_ptr(unsigned long long a) { return reinterpret_cast<void *>(static_cast<uintptr_t>(a)); }

/* Routing of visit `v` over `n` tokens: token t picks experts (3 t + 5 k + v) mod 8, weights 0.125 .. 1.0. */
void make_route(uint32_t v, uint32_t n, std::vector<int32_t> &ids, std::vector<float> &wts)
{
	ids.resize(static_cast<size_t>(n) * kTopK);
	wts.resize(ids.size());
	for (uint32_t t = 0u; t < n; t++) {
		for (uint32_t k = 0u; k < kTopK; k++) {
			const size_t i = static_cast<size_t>(t) * kTopK + k;
			ids[i]         = static_cast<int32_t>((3u * t + 5u * k + v) % kExperts);
			wts[i]         = 0.125f * static_cast<float>(1u + (static_cast<uint32_t>(i) + v) % 8u);
		}
	}
}

uint32_t count_in_range(const std::vector<int32_t> &ids, uint32_t first, uint32_t last)
{
	uint32_t c = 0u;
	for (int32_t id : ids) {
		if (id >= static_cast<int32_t>(first) && id < static_cast<int32_t>(last))
			c++;
	}
	return c;
}

void append_unwired(std::vector<Launch> &dst, const std::vector<Launch> &src)
{
	for (const Launch &l : src) {
		if (!is_wire_kernel(l.name))
			dst.push_back(l);
	}
}

/* The primary holds the whole stack plus the routed experts [local_start, local_end); the worker only experts [remote). */
struct ExpertPair {
	std::unique_ptr<ComputeBackend> primary;
	std::unique_ptr<ComputeBackend> worker;
	Slab                            slab;
};

bool make_expert_pair(const Model &m, uint32_t local_start, uint32_t local_end, uint32_t remote_start,
		      uint32_t remote_end, bool zero_copy, ExpertPair &out)
{
	g_mock.reset_state();
	out.primary = make_backend();
	out.worker  = make_backend();
	REQUIRE(out.primary != nullptr && out.worker != nullptr);
	ExpertSlice ps;
	ps.exp_start = local_start;
	ps.exp_end   = local_end;
	ExpertSlice ws;
	ws.exp_start    = remote_start;
	ws.exp_end      = remote_end;
	ws.experts_only = true;
	REQUIRE(out.primary->load_model(*m.store, m.cfg, 0u, m.cfg.n_layers, true, true, ps) == 0);
	REQUIRE(out.worker->load_model(*m.store, m.cfg, 0u, m.cfg.n_layers, false, false, ws) == 0);
	REQUIRE(out.primary->alloc_state_paged(kv_cfg(2u)) == 0);
	REQUIRE(out.worker->alloc_state_paged(kv_cfg(2u)) == 0);
	REQUIRE(zero_copy ? out.slab.init_hip(*out.primary, kSlabBytes) : out.slab.init_host(kSlabBytes));
	return true;
}

/* Device buffers of the expert kernels of one call (the per-token pair or the grouped sequence). */
struct MoeBufs {
	unsigned long long f = 0u, ids = 0u, wts = 0u, out = 0u;
};

bool moe_buffers(const std::vector<Launch> &moe, bool grouped, MoeBufs &b)
{
	if (grouped) {
		REQUIRE_EQ(moe.size(), 5u); /* sort, gather, gate+up, down, un-group */
		b.f   = moe[1].a[0];
		b.ids = moe[0].a[0];
		b.wts = moe[4].a[2];
		b.out = moe[4].a[3];
	} else {
		REQUIRE_EQ(moe.size(), 2u); /* gate+up, down */
		b.f   = moe[0].a[0];
		b.ids = moe[0].a[2];
		b.wts = moe[1].a[3];
		b.out = moe[1].a[4];
	}
	return true;
}

/* The expert kernels of one call: the per-token pair, or from 8 tokens the five grouped kernels, over [e0, e1). */
bool check_expert_kernels(const std::vector<Launch> &moe, bool nvfp4, uint32_t n, uint32_t e0, uint32_t e1)
{
	const std::string tag = nvfp4 ? "nvfp4" : "q8_0";
	if (n < kMoeGroupMinTokens) {
		REQUIRE_EQ(moe.size(), 2u);
		const Launch &gu = moe[0], &dn = moe[1];
		REQUIRE(gu.name == "moe_gate_up_situ_" + tag);
		REQUIRE(dn.name == "moe_down_weighted_reduce_" + tag);
		REQUIRE_EQ(gu.g[0], kFf / 4u);
		REQUIRE_EQ(gu.g[1], n * kTopK);
		REQUIRE_EQ(dn.g[0], (kD + 3u) / 4u);
		REQUIRE_EQ(dn.g[1], n);
		for (const Launch *l : {&gu, &dn}) {
			REQUIRE_EQ(l->a[5], n);
			REQUIRE_EQ(l->a[6], kD);
			REQUIRE_EQ(l->a[7], kFf);
			REQUIRE_EQ(l->a[8], kTopK);
			REQUIRE_EQ(l->a[9], e0);
			REQUIRE_EQ(l->a[10], e1);
		}
		return true;
	}
	REQUIRE_EQ(moe.size(), 5u);
	const Launch &grp = moe[0], &gat = moe[1], &gu = moe[2], &dn = moe[3], &ung = moe[4];
	const uint32_t max_tiles = moe_max_group_tiles(n, kTopK, e1 - e0, 64u);
	REQUIRE(grp.name == "moe_group_tokens");
	REQUIRE(gat.name == "moe_gather_sorted_x");
	REQUIRE(gu.name == "moe_grouped_gate_up_situ_" + tag + "_wmma");
	REQUIRE(dn.name == "moe_grouped_down_" + tag + "_wmma");
	REQUIRE(ung.name == "moe_ungroup_weighted_reduce");
	REQUIRE_EQ(grp.a[6], n);
	REQUIRE_EQ(grp.a[7], kTopK);
	REQUIRE_EQ(grp.a[8], e0);
	REQUIRE_EQ(grp.a[9], e1);
	REQUIRE_EQ(gat.g[0], n * kTopK);
	REQUIRE_EQ(gat.a[4], e1 - e0);
	REQUIRE_EQ(gu.g[1], max_tiles);
	REQUIRE_EQ(gu.a[8], e0);
	REQUIRE_EQ(dn.g[1], max_tiles);
	REQUIRE_EQ(ung.g[1], n);
	return true;
}

/* One tensor of n * d_model values crossing the slab at `off` between the slab and device buffer `dev`. */
bool check_wire_leg(const std::vector<Launch> &raw, const std::vector<mock_hip_copy_record> &copies,
		    bool import_leg, bool wire_f32, bool zero_copy, size_t off, uint64_t slab_cpu, uint64_t slab_gpuva,
		    unsigned long long dev, size_t nd)
{
	const size_t       bytes = nd * (wire_f32 ? 4u : 2u);
	const char *const  kern  = import_leg ? "unpack_fp16_to_fp32" : "pack_fp32_to_fp16";
	const Launch      *k     = nullptr;
	for (const Launch &l : raw) {
		if (l.name == kern)
			k = &l;
	}
	const mock_hip_copy_record *cp = nullptr;
	for (const mock_hip_copy_record &r : copies) {
		const unsigned long long slab_side = addr(import_leg ? r.src : r.dst);
		if (slab_side == slab_cpu + off || slab_side == slab_gpuva + off)
			cp = &r;
	}
	if (wire_f32) {
		REQUIRE(k == nullptr && cp != nullptr);
		REQUIRE_EQ(cp->bytes, bytes);
		const unsigned long long at = (zero_copy ? slab_gpuva : slab_cpu) + off;
		if (import_leg) {
			REQUIRE_EQ(cp->kind, zero_copy ? MOCK_HIP_COPY_D2D : MOCK_HIP_COPY_H2D);
			REQUIRE_EQ(addr(cp->src), at);
			REQUIRE_EQ(addr(cp->dst), dev);
		} else {
			REQUIRE_EQ(cp->kind, zero_copy ? MOCK_HIP_COPY_D2D : MOCK_HIP_COPY_D2H);
			REQUIRE_EQ(addr(cp->dst), at);
			REQUIRE_EQ(addr(cp->src), dev);
		}
	} else if (zero_copy) {
		REQUIRE(k != nullptr && cp == nullptr);
		REQUIRE_EQ(k->a[import_leg ? 0 : 1], slab_gpuva);
		REQUIRE_EQ(k->a[import_leg ? 1 : 0], dev);
		REQUIRE_EQ(k->a[2], off / 2u);
		REQUIRE_EQ(k->a[3], nd);
	} else {
		REQUIRE(k != nullptr && cp != nullptr);
		REQUIRE_EQ(cp->bytes, bytes);
		REQUIRE_EQ(k->a[2], 0u);
		REQUIRE_EQ(k->a[3], nd);
		const unsigned long long staging = k->a[import_leg ? 0 : 1];
		REQUIRE_EQ(k->a[import_leg ? 1 : 0], dev);
		if (import_leg) {
			REQUIRE_EQ(cp->kind, MOCK_HIP_COPY_H2D);
			REQUIRE_EQ(addr(cp->dst), staging);
			REQUIRE_EQ(addr(cp->src), slab_cpu + off);
		} else {
			REQUIRE_EQ(cp->kind, MOCK_HIP_COPY_D2H);
			REQUIRE_EQ(addr(cp->src), staging);
			REQUIRE_EQ(addr(cp->dst), slab_cpu + off);
		}
	}
	return true;
}

/* The worker's partial sum is added into the primary's MoE output: from the slab, or from a staged device copy. */
bool check_accumulate_leg(const std::vector<Launch> &raw, const std::vector<mock_hip_copy_record> &copies,
			  bool wire_f32, bool zero_copy, uint64_t slab_cpu, uint64_t slab_gpuva,
			  unsigned long long moe_out, size_t nd, int pattern)
{
	const size_t bytes = nd * (wire_f32 ? 4u : 2u);
	REQUIRE_EQ(raw.size(), 1u);
	const Launch &k = raw[0];
	if (wire_f32) {
		REQUIRE(k.name == "add_residual");
		REQUIRE_EQ(k.a[0], moe_out);
		REQUIRE_EQ(k.a[2], nd);
		if (zero_copy) {
			REQUIRE(copies.empty());
			REQUIRE_EQ(k.a[1], slab_gpuva + kOutOff);
		} else {
			REQUIRE_EQ(copies.size(), 1u); /* the partial sum is staged on the device first */
			REQUIRE_EQ(copies[0].kind, MOCK_HIP_COPY_H2D);
			REQUIRE_EQ(addr(copies[0].src), slab_cpu + kOutOff);
			REQUIRE_EQ(addr(copies[0].dst), k.a[1]);
			REQUIRE_EQ(copies[0].bytes, bytes);
			if (pattern >= 0) {
				const uint8_t *staged = static_cast<const uint8_t *>(dev_ptr(k.a[1]));
				for (size_t i = 0u; i < bytes; i++)
					REQUIRE_EQ(staged[i], pattern); /* the staged partial sum is the slab's */
			}
		}
	} else {
		REQUIRE(k.name == "add_fp16_to_fp32");
		REQUIRE_EQ(k.a[1], moe_out);
		REQUIRE_EQ(k.a[3], nd);
		if (zero_copy) {
			REQUIRE(copies.empty());
			REQUIRE_EQ(k.a[0], slab_gpuva);
			REQUIRE_EQ(k.a[2], kOutOff / 2u);
		} else {
			REQUIRE_EQ(copies.size(), 1u);
			REQUIRE_EQ(copies[0].kind, MOCK_HIP_COPY_H2D);
			REQUIRE_EQ(addr(copies[0].src), slab_cpu + kOutOff);
			REQUIRE_EQ(addr(copies[0].dst), k.a[0]);
			REQUIRE_EQ(copies[0].bytes, bytes);
			REQUIRE_EQ(k.a[2], 0u);
		}
	}
	return true;
}

struct ExpertCase {
	uint32_t n;
	bool     wire_f32;
	bool     zero_copy;
};

/*
 * The 4-stage protocol over the whole stack of one `c.n`-token chunk. The primary keeps experts [4, 8) and the
 * worker [0, 4). The mock never executes a kernel, so the routing is injected: from the second visit on the
 * test seeds the router's output buffers with a per-visit routing (a mix of local and remote experts, and for
 * some visits no remote expert at all), and patterns into the FFN input and the worker's output.
 */
bool run_expert_split_case(const Model &m, const std::vector<float> &scales, const ExpertCase &c)
{
	const uint32_t n        = c.n;
	const uint32_t pos      = 5u;
	const auto     toks     = tokens(n);
	const auto     layers   = visit_layers();
	const size_t   nd       = static_cast<size_t>(n) * kD;
	const size_t   total_tk = static_cast<size_t>(n) * kTopK;
	SplitRun       ref;
	REQUIRE(run_single(m, toks, pos, ref));

	ExpertPair p;
	REQUIRE(make_expert_pair(m, 4u, 8u, 0u, 4u, c.zero_copy, p));
	ComputeBackend &prim = *p.primary;
	ComputeBackend &work = *p.worker;
	const uint64_t  slab_cpu   = reinterpret_cast<uintptr_t>(p.slab.cpu());
	const uint64_t  slab_gpuva = p.slab.gpuva();
	st()->launch_log_count = 0;
	st()->copy_log_count   = 0;

	std::vector<Launch> prim_all;
	int                 mark = st()->launch_log_count;
	REQUIRE(prim.embed_tokens(toks.data(), n) == 0);
	append_unwired(prim_all, launches(mark));

	bool                 have = false, have_w = false;
	unsigned long long   ffn_in = 0u, router_ids = 0u, router_wts = 0u;
	MoeBufs              pbuf, wbuf;
	size_t               remote_visits = 0u, skipped_visits = 0u;
	for (uint32_t v = 0u; v < kVisits; v++) {
		const bool nv = nvfp4_layer(layers[v]);
		/* Visit 0 routes every slot to expert 0 (the mock's zeroed router buffers): all of it is remote. */
		std::vector<int32_t> r_ids(total_tk, 0);
		std::vector<float>   r_wts(total_tk, 0.0f);
		if (have) {
			make_route(v, n, r_ids, r_wts);
			std::memcpy(dev_ptr(router_ids), r_ids.data(), total_tk * sizeof(int32_t));
			std::memcpy(dev_ptr(router_wts), r_wts.data(), total_tk * sizeof(float));
			std::memset(dev_ptr(ffn_in), 0x30 + static_cast<int>(v), nd * sizeof(float));
		}
		const uint32_t want_active = count_in_range(r_ids, 0u, 4u);

		/* Stage 1: depth mix + attention + router on the primary; the slab receives the FFN input and the route. */
		const size_t route_bytes_n = sizeof(MoeRouteHeader) + total_tk * (sizeof(int32_t) + sizeof(float));
		const std::vector<uint8_t> route_before(p.slab.cpu() + kRouteOff,
							p.slab.cpu() + kRouteOff + route_bytes_n);
		uint32_t active = 0xDEADu;
		mark                      = st()->launch_log_count;
		const int begin_copy_mark = st()->copy_log_count;
		REQUIRE_EQ(prim.run_layer_split_moe_begin_slot(v, 0u, pos, n, 0u, 4u, p.slab.buf(), kInOff, kRouteOff,
							       c.wire_f32, &active),
			   0);
		const auto begin_raw = launches(mark);
		const std::vector<mock_hip_copy_record> begin_copies(st()->copy_log + begin_copy_mark,
								       st()->copy_log + st()->copy_log_count);
		append_unwired(prim_all, begin_raw);
		REQUIRE_EQ(active, want_active);
		size_t ri = 0u;
		while (ri < begin_raw.size() && begin_raw[ri].name != "ink2_router")
			ri++;
		REQUIRE(ri > 0u && ri < begin_raw.size());
		REQUIRE(begin_raw[ri - 1u].name == "matmul_f32");
		REQUIRE_EQ(begin_raw[ri].a[2], 0u); /* the routing weights on the wire carry no down scale */
		if (!have) {
			ffn_in     = begin_raw[ri - 1u].a[0];
			router_ids = begin_raw[ri].a[3];
			router_wts = begin_raw[ri].a[4];
		} else {
			/* The primary folds the per-expert down scale into its own copy of the weights. */
			const float *dw = static_cast<const float *>(dev_ptr(router_wts));
			for (size_t i = 0u; i < total_tk; i++)
				REQUIRE(dw[i] == r_wts[i] * scales[static_cast<size_t>(r_ids[i])]);
		}
		/* The primary re-uploads its routing weights once, scaled for its own experts. */
		size_t reuploads = 0u;
		for (const mock_hip_copy_record &r : begin_copies) {
			if (r.kind == MOCK_HIP_COPY_H2D && addr(r.dst) == router_wts) {
				reuploads++;
				REQUIRE_EQ(r.bytes, total_tk * sizeof(float));
			}
		}
		REQUIRE_EQ(reuploads, 1u);
		if (want_active > 0u) {
			MoeRouteHeader hdr{};
			std::memcpy(&hdr, p.slab.cpu() + kRouteOff, sizeof(hdr));
			REQUIRE_EQ(hdr.n_tokens, n);
			REQUIRE_EQ(hdr.top_k, kTopK);
			REQUIRE_EQ(hdr.n_active_remote, want_active);
			std::vector<int32_t> s_ids(total_tk);
			std::vector<float>   s_wts(total_tk);
			std::memcpy(s_ids.data(), p.slab.cpu() + kRouteOff + sizeof(hdr), total_tk * sizeof(int32_t));
			std::memcpy(s_wts.data(), p.slab.cpu() + kRouteOff + sizeof(hdr) + total_tk * sizeof(int32_t),
				    total_tk * sizeof(float));
			REQUIRE(s_ids == r_ids);
			REQUIRE(s_wts == r_wts);
			if (c.wire_f32 && have) {
				for (size_t i = 0u; i < nd * sizeof(float); i++)
					REQUIRE_EQ(p.slab.cpu()[kInOff + i], 0x30 + static_cast<int>(v));
			}
			REQUIRE(check_wire_leg(begin_raw, begin_copies, false, c.wire_f32, c.zero_copy, kInOff, slab_cpu,
					       slab_gpuva, ffn_in, nd));
		} else {
			/* No remote expert is active: the table the worker would read is not touched. */
			REQUIRE(std::memcmp(p.slab.cpu() + kRouteOff, route_before.data(), route_bytes_n) == 0);
		}

		/* Stage 2a: the worker runs its experts over the slab and writes its partial sum back. */
		bool seeded_out = false;
		if (want_active > 0u) {
			remote_visits++;
			if (have_w && c.wire_f32) {
				std::memset(dev_ptr(wbuf.out), 0x50 + static_cast<int>(v), nd * sizeof(float));
				seeded_out = true;
			}
			mark                 = st()->launch_log_count;
			const int copy_mark  = st()->copy_log_count;
			REQUIRE_EQ(work.run_moe_experts_from_shared(v, n, p.slab.buf(), kInOff, kRouteOff, kOutOff,
								    c.wire_f32),
				   0);
			const auto w_raw = launches(mark);
			const std::vector<mock_hip_copy_record> w_copies(st()->copy_log + copy_mark,
									  st()->copy_log + st()->copy_log_count);
			const auto w_moe = without_wire_kernels(w_raw);
			REQUIRE(check_expert_kernels(w_moe, nv, n, 0u, 4u));
			MoeBufs wb;
			REQUIRE(moe_buffers(w_moe, n >= kMoeGroupMinTokens, wb));
			if (!have_w) {
				wbuf   = wb;
				have_w = true;
			}
			REQUIRE(check_wire_leg(w_raw, w_copies, true, c.wire_f32, c.zero_copy, kInOff, slab_cpu,
					       slab_gpuva, wb.f, nd));
			REQUIRE(check_wire_leg(w_raw, w_copies, false, c.wire_f32, c.zero_copy, kOutOff, slab_cpu,
					       slab_gpuva, wb.out, nd));
			if (have) {
				/* The worker applies its own down scale to the received routing weights. */
				const int32_t *w_ids = static_cast<const int32_t *>(dev_ptr(wb.ids));
				const float   *w_wts = static_cast<const float *>(dev_ptr(wb.wts));
				for (size_t i = 0u; i < total_tk; i++) {
					REQUIRE_EQ(w_ids[i], r_ids[i]);
					REQUIRE(w_wts[i] == r_wts[i] * scales[static_cast<size_t>(r_ids[i])]);
				}
				if (c.wire_f32) {
					const uint8_t *wf = static_cast<const uint8_t *>(dev_ptr(wb.f));
					for (size_t i = 0u; i < nd * sizeof(float); i++) {
						REQUIRE_EQ(wf[i], 0x30 + static_cast<int>(v));              /* FFN input arrived */
						REQUIRE_EQ(p.slab.cpu()[kOutOff + i], 0x50 + static_cast<int>(v)); /* partial sum left */
					}
				}
			}
		} else {
			skipped_visits++;
		}

		/* Stage 2b: the primary runs its own experts. */
		mark                     = st()->launch_log_count;
		REQUIRE_EQ(prim.run_layer_split_moe_local(v, n), 0);
		const auto loc_raw = launches(mark);
		append_unwired(prim_all, loc_raw);
		const auto loc_moe = without_wire_kernels(loc_raw);
		REQUIRE(check_expert_kernels(loc_moe, nv, n, 4u, 8u));
		MoeBufs lb;
		REQUIRE(moe_buffers(loc_moe, n >= kMoeGroupMinTokens, lb));
		if (!have) {
			pbuf = lb;
			have = true;
		}
		REQUIRE_EQ(lb.f, ffn_in);
		REQUIRE_EQ(lb.ids, router_ids);
		REQUIRE_EQ(lb.wts, router_wts);

		/* Stage 3: the primary accumulates the worker's partial sum (if any) and finishes the visit. */
		mark                    = st()->launch_log_count;
		const int fin_copy_mark = st()->copy_log_count;
		REQUIRE_EQ(prim.run_layer_split_moe_finish(v, n, want_active > 0u ? p.slab.buf() : nullptr, kOutOff,
							   want_active > 0u, c.wire_f32),
			   0);
		const auto fin_raw = launches(mark);
		append_unwired(prim_all, fin_raw);
		if (want_active > 0u) {
			std::vector<Launch> wire_only;
			for (const Launch &l : fin_raw) {
				if (is_wire_kernel(l.name))
					wire_only.push_back(l);
			}
			const std::vector<mock_hip_copy_record> fin_copies(st()->copy_log + fin_copy_mark,
									    st()->copy_log + st()->copy_log_count);
			REQUIRE(check_accumulate_leg(wire_only, fin_copies, c.wire_f32, c.zero_copy, slab_cpu, slab_gpuva,
						     lb.out, nd, seeded_out ? 0x50 + static_cast<int>(v) : -1));
		} else {
			for (const Launch &l : fin_raw)
				REQUIRE(!is_wire_kernel(l.name)); /* nothing to accumulate */
		}
	}
	REQUIRE(remote_visits > 0u);
	REQUIRE(c.n != 1u || skipped_visits > 0u); /* a single token routes some visit fully to the primary */

	std::vector<float> logits(kVocab, 0.0f);
	mark = st()->launch_log_count;
	REQUIRE(prim.final_norm_and_lm_head(n, true, logits.data()) == 0);
	append_unwired(prim_all, launches(mark));

	/* Apart from the experts, the primary issued exactly the single-backend forward. */
	auto non_moe = [](const std::vector<Launch> &all) {
		std::vector<Launch> out;
		for (const Launch &l : all) {
			if (l.name != "ink2_router" && l.name.compare(0u, 4u, "moe_") != 0)
				out.push_back(l);
		}
		return out;
	};
	REQUIRE(launches_match(non_moe(ref.launches), non_moe(prim_all)));
	REQUIRE_EQ(by_name(prim_all, "ink2_router").size(), kVisits);
	for (const Launch *r : by_name(ref.launches, "ink2_router"))
		REQUIRE(r->a[2] != 0u); /* the unsplit router folds the down scale into the weights */
	return true;
}

/*
 * expert-split: the primary routes and keeps experts [4, 8), the experts-only worker serves [0, 4). Per visit the
 * four stages (begin / worker / local / finish) reproduce the single-backend forward around the experts, the
 * wire carries the FFN input, the unscaled routing and the partial sum (FP32 and FP16, host-staged and
 * zero-copy), both sides apply their own per-expert down scale, and the per-token pair (decode, short
 * chunks) or the grouped sequence (12 tokens) runs over each side's expert range.
 */
void test_expert_split_primitives()
{
	const auto scales = expert_down_scales();
	Model      m;
	CHECK(m.open(kGeoDefault, &scales));
	size_t runs = 0u;
	for (const uint32_t n : {1u, 3u, 12u}) {
		for (const bool f32 : {true, false}) {
			for (const bool zc : {false, true}) {
				if (!run_expert_split_case(m, scales, ExpertCase{n, f32, zc})) {
					std::fprintf(stderr, "  expert-split n=%u, %s, %s\n", n, f32 ? "FP32" : "FP16",
						     zc ? "zero-copy" : "host-staged");
					return;
				}
				runs++;
			}
		}
	}
	std::printf("  [PASS] expert-split: %zu protocol runs (wire formats, slabs, decode / chunk / grouped experts)\n",
		    runs);
}

/*
 * Argument and ordering contracts of the expert-split calls. Every rejection happens before the call issues any
 * device work, so the visit it named still runs afterwards; the experts of a visit run before its finish, and a
 * pass that reuses the scratch of a pending visit drops that visit.
 */
void test_expert_split_validation()
{
	const auto scales = expert_down_scales();
	Model      m;
	CHECK(m.open(kGeoDefault, &scales));
	constexpr uint32_t n    = 2u;
	constexpr uint32_t pos  = 3u;
	const auto         toks = tokens(n);
	ExpertPair         p;
	CHECK(make_expert_pair(m, 4u, 8u, 0u, 4u, false, p));
	ComputeBackend           &prim   = *p.primary;
	ComputeBackend           &work   = *p.worker;
	macrdna_metal_buf_t *const slab   = p.slab.buf();
	const size_t              sz     = p.slab.size();
	const size_t              route_bytes =
		sizeof(MoeRouteHeader) + static_cast<size_t>(n) * kTopK * (sizeof(int32_t) + sizeof(float));
	uint32_t           active = 0xDEADu;
	std::vector<float> logits(kVocab, 0.0f);

	auto begin = [&](uint32_t visit, uint32_t tokens_n, uint32_t slot, size_t in_off, size_t route_off, bool f32) {
		active = 0xDEADu;
		return prim.run_layer_split_moe_begin_slot(visit, slot, pos, tokens_n, 0u, 4u, slab, in_off, route_off,
							   f32, &active);
	};
	auto work_call = [&](uint32_t visit, uint32_t tokens_n, macrdna_metal_buf_t *buf, size_t in_off,
			     size_t route_off, size_t out_off, bool f32) {
		return work.run_moe_experts_from_shared(visit, tokens_n, buf, in_off, route_off, out_off, f32);
	};
	auto work_done = [&]() { return st()->launch_count + st()->memcpy_count + st()->memset_count; };

	/* Nothing is embedded: there is no visit to split. */
	CHECK(begin(0u, n, 0u, kInOff, kRouteOff, true) == -EINVAL);
	CHECK_EQ(active, 0u); /* the out parameter is cleared on every path */
	CHECK(prim.embed_tokens(toks.data(), n) == 0);

	/* Rejected begin: bad visit, token count, slot, position, buffer or wire layout. */
	const int before_begin = work_done();
	CHECK(prim.run_layer_split_moe_begin_slot(0u, 0u, pos, n, 0u, 4u, nullptr, kInOff, kRouteOff, true, &active) ==
	      -EINVAL);
	CHECK(prim.run_layer_split_moe_begin_slot(0u, 0u, pos, n, 0u, 4u, slab, kInOff, kRouteOff, true, nullptr) ==
	      -EINVAL);
	CHECK(begin(0u, n, 2u, kInOff, kRouteOff, true) == -EINVAL);      /* slot out of range */
	CHECK(begin(kVisits, n, 0u, kInOff, kRouteOff, true) == -EINVAL); /* past the visit schedule */
	CHECK(begin(1u, n, 0u, kInOff, kRouteOff, true) == -EINVAL);      /* the state stands before visit 0 */
	CHECK(begin(0u, n + 1u, 0u, kInOff, kRouteOff, true) == -EINVAL); /* more tokens than the state holds */
	CHECK(begin(0u, 0u, 0u, kInOff, kRouteOff, true) == -EINVAL);
	CHECK(prim.run_layer_split_moe_begin_slot(0u, 0u, kMaxSeq - 1u, n, 0u, 4u, slab, kInOff, kRouteOff, true,
						  &active) == -EINVAL); /* the chunk leaves the context */
	CHECK(begin(0u, n, 0u, 2u, kRouteOff, true) == -EINVAL);   /* FP32 input at a 2-byte offset */
	CHECK(begin(0u, n, 0u, 1u, kRouteOff, false) == -EINVAL);  /* FP16 input at an odd offset */
	CHECK(begin(0u, n, 0u, kInOff, kRouteOff + 2u, true) == -EINVAL); /* route table off a 4-byte boundary, FP32 */
	CHECK(begin(0u, n, 0u, kInOff, kRouteOff + 2u, false) == -EINVAL); /* ... and FP16 */
	CHECK(begin(0u, n, 0u, sz - 4u, kRouteOff, true) == -EINVAL);      /* input does not fit */
	CHECK(begin(0u, n, 0u, sz, kRouteOff, true) == -EINVAL);
	CHECK(begin(0u, n, 0u, kInOff, sz - route_bytes + 4u, true) == -EINVAL); /* route table does not fit */
	CHECK(begin(0u, n, 0u, kInOff, sz + 4u, true) == -EINVAL);
	CHECK_EQ(work_done(), before_begin);

	/* Nothing was consumed: the same visit runs. The mock's zeroed router sends every slot to expert 0. */
	CHECK(begin(0u, n, 0u, kInOff, kRouteOff, true) == 0);
	CHECK_EQ(active, n * kTopK);

	/* Order: experts of the visit, then its finish. */
	/* The attention half of the open visit is not part of the cursor yet: no boundary hand-over until finish. */
	CHECK(prim.write_hidden_to_shared(slab, kBoundaryOff, n, true) == -EINVAL);
	CHECK(prim.write_hidden_to_shared(slab, kBoundaryOff, n, false) == -EINVAL);
	CHECK(prim.run_layer_split_moe_finish(0u, n, nullptr, kOutOff, false, true) == -EINVAL); /* before the experts */
	CHECK(prim.run_layer_split_moe_local(1u, n) == -EINVAL);                                 /* another visit */
	CHECK(prim.run_layer_split_moe_local(0u, n + 1u) == -EINVAL);                            /* another token count */
	CHECK(prim.run_layer_split_moe_local(0u, n) == 0);
	CHECK(prim.run_layer_split_moe_finish(1u, n, nullptr, kOutOff, false, true) == -EINVAL);
	CHECK(prim.run_layer_split_moe_finish(0u, n + 1u, nullptr, kOutOff, false, true) == -EINVAL);
	CHECK(prim.run_layer_split_moe_finish(0u, n, nullptr, kOutOff, true, true) == -EINVAL); /* a partial sum needs the slab */
	const int before_finish = work_done();
	for (const bool f32 : {true, false}) {
		CHECK(prim.run_layer_split_moe_finish(0u, n, slab, kOutOff + (f32 ? 2u : 1u), true, f32) == -EINVAL);
		CHECK(prim.run_layer_split_moe_finish(0u, n, slab, sz - 4u, true, f32) == -EINVAL); /* does not fit */
		CHECK(prim.run_layer_split_moe_finish(0u, n, slab, sz + 4u, true, f32) == -EINVAL);
	}
	CHECK_EQ(work_done(), before_finish);
	CHECK(prim.write_hidden_to_shared(slab, kBoundaryOff, n, true) == -EINVAL); /* still open after the experts */
	CHECK(prim.run_layer_split_moe_finish(0u, n, nullptr, kOutOff, false, true) == 0);
	CHECK(prim.run_layer_split_moe_finish(0u, n, nullptr, kOutOff, false, true) == -EINVAL); /* the visit is consumed */
	CHECK(prim.run_layer_split_moe_local(0u, n) == -EINVAL);
	{
		/* Finish committed the cursor: one block opened by visit 0, the state stands before visit 1. */
		CHECK(prim.write_hidden_to_shared(slab, kBoundaryOff, n, true) == 0);
		Inkling2BoundaryHeader h{};
		std::memcpy(&h, p.slab.cpu() + kBoundaryOff, sizeof(h));
		CHECK_EQ(h.visit_idx, 1u);
		CHECK_EQ(h.nb, 1u);
	}

	/* A visit-range pass, a batched pass or an expert pass overwrites the scratch of a pending visit: it is dropped. */
	CHECK(begin(1u, n, 0u, kInOff, kRouteOff, true) == 0);
	CHECK(prim.run_layer_range_slot(1u, 2u, 0u, pos, n) == 0);
	CHECK(prim.run_layer_split_moe_local(1u, n) == -EINVAL);
	CHECK(begin(2u, n, 0u, kInOff, kRouteOff, true) == 0);
	BatchItem items[2] = {{0u, pos}, {1u, pos}};
	CHECK(prim.run_layer_range_batched(2u, 3u, items, 2u) == 0);
	CHECK(prim.run_layer_split_moe_local(2u, n) == -EINVAL);
	CHECK(begin(3u, n, 0u, kInOff, kRouteOff, true) == 0);
	CHECK(prim.run_moe_experts_from_shared(3u, n, slab, kInOff, kRouteOff, kOutOff, true) == 0);
	CHECK(prim.run_layer_split_moe_local(3u, n) == -EINVAL);
	CHECK(prim.run_layer_split_moe_finish(3u, n, nullptr, kOutOff, false, true) == -EINVAL);

	/* The head serves exactly the rows the stack was run over. */
	CHECK(prim.run_layer_range_slot(3u, kVisits, 0u, pos, n) == 0);
	CHECK(prim.final_norm_and_lm_head(n, true, logits.data()) == 0);
	CHECK(prim.final_norm_and_lm_head(n + 1u, true, logits.data()) == -EINVAL);

	/* The worker validates what it reads from the slab: layout, bounds and the route header. */
	CHECK(begin(0u, n, 0u, kInOff, kRouteOff, true) == -EINVAL); /* the state is past the schedule */
	CHECK(prim.embed_tokens(toks.data(), n) == 0);
	CHECK(begin(0u, n, 0u, kInOff, kRouteOff, true) == 0); /* leaves a route table for the worker to read */
	constexpr uint32_t wv = 3u;
	const int          before_worker = work_done();
	CHECK(work_call(wv, n, nullptr, kInOff, kRouteOff, kOutOff, true) == -EINVAL);
	CHECK(work_call(wv, 0u, slab, kInOff, kRouteOff, kOutOff, true) == -EINVAL);
	CHECK(work_call(kVisits, n, slab, kInOff, kRouteOff, kOutOff, true) == -EINVAL);
	CHECK(work_call(wv, n + 1u, slab, kInOff, kRouteOff, kOutOff, true) == -EINVAL); /* the table announces n tokens */
	for (const bool f32 : {true, false}) {
		const size_t skew = f32 ? 2u : 1u;
		CHECK(work_call(wv, n, slab, kInOff + skew, kRouteOff, kOutOff, f32) == -EINVAL);
		CHECK(work_call(wv, n, slab, kInOff, kRouteOff, kOutOff + skew, f32) == -EINVAL);
		CHECK(work_call(wv, n, slab, kInOff, kRouteOff + 2u, kOutOff, f32) == -EINVAL); /* 4-byte aligned for both wires */
		CHECK(work_call(wv, n, slab, sz - 4u, kRouteOff, kOutOff, f32) == -EINVAL);
		CHECK(work_call(wv, n, slab, kInOff, kRouteOff, sz - 4u, f32) == -EINVAL);
		CHECK(work_call(wv, n, slab, kInOff, sz - route_bytes + 4u, kOutOff, f32) == -EINVAL);
	}
	MoeRouteHeader hdr{};
	std::memcpy(&hdr, p.slab.cpu() + kRouteOff, sizeof(hdr));
	CHECK_EQ(hdr.n_tokens, n);
	CHECK_EQ(hdr.top_k, kTopK);
	for (const bool top_k_wrong : {true, false}) {
		MoeRouteHeader bad = hdr;
		(top_k_wrong ? bad.top_k : bad.n_tokens) += 1u;
		std::memcpy(p.slab.cpu() + kRouteOff, &bad, sizeof(bad));
		CHECK(work_call(wv, n, slab, kInOff, kRouteOff, kOutOff, true) == -EINVAL);
	}
	CHECK_EQ(work_done(), before_worker);
	std::memcpy(p.slab.cpu() + kRouteOff, &hdr, sizeof(hdr));
	CHECK(work_call(wv, n, slab, kInOff, kRouteOff, kOutOff, true) == 0);
	CHECK(work_call(wv, n, slab, kInOff, kRouteOff, kOutOff, false) == 0);

	/* Experts-only workers hold neither the residual stream nor the router: only the expert call is theirs. */
	CHECK(work.run_layer_split_moe_begin_slot(0u, 0u, pos, n, 0u, 4u, slab, kInOff, kRouteOff, true, &active) ==
	      -EINVAL);
	CHECK(work.run_layer_split_moe_begin_batched(0u, items, 2u, 0u, 4u, slab, kInOff, kRouteOff, true, &active) ==
	      -EINVAL);
	CHECK(work.run_layer_split_moe_local(0u, n) == -EINVAL);
	CHECK(work.run_layer_split_moe_finish(0u, n, nullptr, kOutOff, false, true) == -EINVAL);
	CHECK(work.embed_tokens(toks.data(), n) == -EINVAL);
	CHECK(work.run_layer_range_slot(0u, 3u, 0u, pos, n) == -EINVAL);
	CHECK(work.run_layer_range_batched(0u, 3u, items, 2u) == -EINVAL);
	CHECK(work.final_norm_and_lm_head(n, true, logits.data()) == -ENOTSUP);

	p.primary.reset();
	p.worker.reset();

	/*
	 * A pending visit that opens an attention-residual block stages its cursor: dropping it (a visit-range pass
	 * re-runs the visit) must not leave that block counted, or the re-run opens a second one and walks off the
	 * block-state buffer. The hand-over after the full re-run carries the block count of an undisturbed run.
	 */
	{
		Model two;
		CHECK(two.open(kGeoTwoBlock, &scales));
		const uint32_t n_visits = static_cast<uint32_t>(visit_layers(kGeoTwoBlock).size());
		const uint32_t coda     = n_visits - (kGeoTwoBlock.layers - kGeoTwoBlock.loop_end);
		const uint32_t core_open = kGeoTwoBlock.loop_start + 2u; /* layer 4: opens a block inside the first pass */
		CHECK_EQ(visit_layers(kGeoTwoBlock)[core_open] % kBlock, 0u);
		CHECK_EQ(visit_layers(kGeoTwoBlock)[coda] % kBlock, 0u);
		for (const uint32_t open_visit : {core_open, coda}) {
			ExpertPair q;
			CHECK(make_expert_pair(two, 4u, 8u, 0u, 4u, false, q));
			ComputeBackend           &qp   = *q.primary;
			macrdna_metal_buf_t *const qslab = q.slab.buf();
			auto handed_blocks = [&](uint32_t &nb_out) {
				if (qp.write_hidden_to_shared(qslab, kBoundaryOff, n, true) != 0)
					return false;
				Inkling2BoundaryHeader h{};
				std::memcpy(&h, q.slab.cpu() + kBoundaryOff, sizeof(h));
				nb_out = h.nb;
				return true;
			};
			CHECK(qp.embed_tokens(toks.data(), n) == 0);
			CHECK(qp.run_layer_range_slot(0u, n_visits, 0u, pos, n) == 0);
			uint32_t nb_clean = 0xDEADu;
			CHECK(handed_blocks(nb_clean));

			CHECK(qp.embed_tokens(toks.data(), n) == 0);
			CHECK(qp.run_layer_range_slot(0u, open_visit, 0u, pos, n) == 0);
			uint32_t nb_before = 0xDEADu;
			CHECK(handed_blocks(nb_before));
			active = 0xDEADu;
			CHECK(qp.run_layer_split_moe_begin_slot(open_visit, 0u, pos, n, 0u, 4u, qslab, kInOff, kRouteOff,
								true, &active) == 0);
			CHECK(qp.write_hidden_to_shared(qslab, kBoundaryOff, n, true) == -EINVAL); /* the visit is open */
			CHECK(qp.run_layer_range_slot(open_visit, open_visit + 1u, 0u, pos, n) == 0); /* drops it, re-runs it */
			uint32_t nb_after = 0xDEADu;
			CHECK(handed_blocks(nb_after));
			CHECK_EQ(nb_after, nb_before + 1u); /* exactly the one block the visit opens */

			/* The same through the batched begin, then on to the end of the schedule. */
			CHECK(qp.embed_tokens(toks.data(), n) == 0);
			CHECK(qp.run_layer_range_slot(0u, open_visit, 0u, pos, n) == 0);
			BatchItem two_items[2] = {{0u, pos}, {1u, pos}};
			CHECK(qp.run_layer_split_moe_begin_batched(open_visit, two_items, 2u, 0u, 4u, qslab, kInOff,
								   kRouteOff, true, &active) == 0);
			CHECK(qp.write_hidden_to_shared(qslab, kBoundaryOff, n, true) == -EINVAL);
			CHECK(qp.run_layer_range_batched(open_visit, n_visits, two_items, 2u) == 0);
			uint32_t nb_end = 0xDEADu;
			CHECK(handed_blocks(nb_end));
			CHECK_EQ(nb_end, nb_clean);
			q.primary.reset();
			q.worker.reset();
		}
	}
	CHECK_EQ(st()->active_allocs, 0);
	CHECK_EQ(st()->free_while_async_pending, 0);
	std::printf("  [PASS] expert-split validation: order, layout, bounds, route header, dropped visits, worker limits\n");
}

/*
 * begin_batched runs one single-token pass per item over its own scratch row and slot state, then routes all
 * rows at once; finish convolves every row on its own slot's history and merges the rows in one launch.
 */
void test_expert_split_batched()
{
	const auto scales = expert_down_scales();
	Model      m;
	CHECK(m.open(kGeoDefault, &scales));
	constexpr uint32_t n = 2u;
	ExpertPair         p;
	CHECK(make_expert_pair(m, 4u, 8u, 0u, 4u, false, p));
	ComputeBackend           &prim = *p.primary;
	ComputeBackend           &work = *p.worker;
	macrdna_metal_buf_t *const slab = p.slab.buf();
	const int32_t             two[2] = {5, 9};
	BatchItem                 items[2] = {{0u, 6u}, {1u, 2u}};
	uint32_t                  active = 0xDEADu;
	CHECK(prim.embed_tokens(two, n) == 0);

	BatchItem dup[2]  = {{0u, 6u}, {0u, 2u}};
	BatchItem past[2] = {{0u, kMaxSeq}, {1u, 2u}};
	const int before  = st()->launch_count + st()->memcpy_count;
	CHECK(prim.run_layer_split_moe_begin_batched(0u, dup, n, 0u, 4u, slab, kInOff, kRouteOff, true, &active) ==
	      -EINVAL);
	CHECK(prim.run_layer_split_moe_begin_batched(0u, past, n, 0u, 4u, slab, kInOff, kRouteOff, true, &active) ==
	      -EINVAL);
	CHECK(prim.run_layer_split_moe_begin_batched(0u, items, n, 0u, 4u, nullptr, kInOff, kRouteOff, true, &active) ==
	      -EINVAL);
	CHECK(prim.run_layer_split_moe_begin_batched(0u, items, n, 0u, 4u, slab, kInOff, kRouteOff + 2u, true,
						     &active) == -EINVAL);
	CHECK(prim.run_layer_split_moe_begin_batched(1u, items, n, 0u, 4u, slab, kInOff, kRouteOff, true, &active) ==
	      -EINVAL); /* the state stands before visit 0 */
	BatchItem three[3] = {{0u, 6u}, {1u, 2u}, {2u, 1u}};
	CHECK(prim.run_layer_split_moe_begin_batched(0u, three, 3u, 0u, 4u, slab, kInOff, kRouteOff, true, &active) ==
	      -EINVAL); /* a third item: its slot does not exist */
	CHECK_EQ(st()->launch_count + st()->memcpy_count, before);
	active = 0xDEADu;
	CHECK(prim.run_layer_split_moe_begin_batched(0u, items, 0u, 0u, 4u, slab, kInOff, kRouteOff, true, &active) ==
	      0); /* an empty batch has nothing to do */
	CHECK_EQ(active, 0u);
	CHECK_EQ(st()->launch_count + st()->memcpy_count, before);

	const auto layers = visit_layers();
	const KvCtx kv0 = [] { KvCtx c; c.slots = 2u; return c; }();
	unsigned long long arena_delta = 0u; /* distance between the two slots' history arenas, equal at every visit */
	unsigned long long table_base  = 0u; /* block-table buffer, learned from the first table-addressed visit */
	for (uint32_t v = 0u; v < kVisits; v++) {
		const bool nv   = nvfp4_layer(layers[v]);
		int        mark = st()->launch_log_count;
		CHECK(prim.run_layer_split_moe_begin_batched(v, items, n, 0u, 4u, slab, kInOff, kRouteOff, true, &active) ==
		      0);
		const auto begin = launches(mark);
		CHECK_EQ(active, n * kTopK); /* zeroed router: every slot is expert 0, a remote one */
		const auto att = by_name(begin, "ink2_attention");
		const auto kvc = by_name(begin, "ink2_qkrv_kv_commit");
		const auto rt  = by_name(begin, "ink2_router");
		CHECK_EQ(att.size(), n);
		CHECK_EQ(kvc.size(), n);
		CHECK_EQ(rt.size(), 1u);
		if (table_base == 0u && kv0.ring_blocks(layers[v]) == 0u)
			table_base = table_base_of(view_of(*att[0]), kv0, items[0].slot_id);
		for (uint32_t i = 0u; i < n; i++) {
			CHECK_EQ(att[i]->a[attn::Pos], items[i].pos);
			CHECK_EQ(kvc[i]->a[commit::Pos], items[i].pos);
			CHECK(check_kv_view(view_of(*att[i]), kv0, layers[v], items[i].slot_id, table_base));
			CHECK(check_kv_view(view_of(*kvc[i]), kv0, layers[v], items[i].slot_id, table_base));
		}
		/* The cache arrays belong to the visit; each item reaches its own blocks through its slot's ring / table row. */
		CHECK_EQ(att[0]->a[attn::KCache], att[1]->a[attn::KCache]);
		if (kv0.ring_blocks(layers[v]) != 0u)
			CHECK_EQ(att[1]->a[attn::RingBase] - att[0]->a[attn::RingBase], kv0.ring_blocks(layers[v]));
		else
			CHECK_EQ(att[1]->a[attn::Table] - att[0]->a[attn::Table], kv0.blocks_per_slot() * 4u);
		CHECK_EQ(att[0]->a[0] + kQd * 4u, att[1]->a[0]);           /* and its own row of the scratch */
		CHECK_EQ(rt[0]->g[0], n);                                  /* one router launch over both rows */
		MoeRouteHeader hdr{};
		std::memcpy(&hdr, p.slab.cpu() + kRouteOff, sizeof(hdr));
		CHECK_EQ(hdr.n_tokens, n);
		CHECK_EQ(hdr.n_active_remote, active);

		mark = st()->launch_log_count;
		CHECK(work.run_moe_experts_from_shared(v, n, slab, kInOff, kRouteOff, kOutOff, true) == 0);
		CHECK(check_expert_kernels(without_wire_kernels(launches(mark)), nv, n, 0u, 4u));
		mark = st()->launch_log_count;
		CHECK(prim.run_layer_split_moe_local(v, n) == 0);
		CHECK(check_expert_kernels(without_wire_kernels(launches(mark)), nv, n, 4u, 8u));

		mark = st()->launch_log_count;
		CHECK(prim.run_layer_split_moe_finish(v, n, slab, kOutOff, true, true) == 0);
		const auto fin  = launches(mark);
		const auto conv = by_name(fin, "ink2_conv");
		const auto mrg  = by_name(fin, "ink2_residual_merge");
		CHECK_EQ(conv.size(), n);
		CHECK_EQ(mrg.size(), 1u);
		for (uint32_t i = 0u; i < n; i++)
			CHECK_EQ(conv[i]->a[5], 1u); /* one token per item */
		CHECK_EQ(conv[0]->a[0] + kD * 4u, conv[1]->a[0]);                  /* its own row of the MoE output */
		{
			const unsigned long long delta = conv[1]->a[3] - conv[0]->a[3]; /* its own slot's history */
			if (v == 0u)
				arena_delta = delta;
			CHECK(delta != 0u);
			CHECK_EQ(delta, arena_delta);
		}
		CHECK_EQ(mrg[0]->a[2], n * kD);
	}
	std::vector<float> logits(n * kVocab, 0.0f);
	const int          mark = st()->launch_log_count;
	CHECK(prim.final_norm_and_lm_head(n, false, logits.data()) == 0);
	CHECK_EQ(by_name(launches(mark), "ink2_softcap").back()->a[1], n * kVocabPad);
	p.primary.reset();
	p.worker.reset();
	CHECK_EQ(st()->active_allocs, 0);
	CHECK_EQ(st()->free_while_async_pending, 0);
	std::printf("  [PASS] expert-split batched: per-item passes, one router over %u rows, per-slot convolutions\n", n);
}

/*
 * A primary that keeps no routed expert hands every slot to the worker: its own expert step is a zeroed output
 * (no kernel), and it uploads no scaled routing weights.
 */
void test_expert_split_primary_without_experts()
{
	const auto scales = expert_down_scales();
	Model      m;
	CHECK(m.open(kGeoDefault, &scales));
	constexpr uint32_t n = 3u;
	const auto         toks = tokens(n);
	ExpertPair         p;
	CHECK(make_expert_pair(m, 0u, 0u, 0u, kExperts, false, p));
	ComputeBackend           &prim = *p.primary;
	ComputeBackend           &work = *p.worker;
	macrdna_metal_buf_t *const slab = p.slab.buf();
	uint32_t                  active = 0u;
	CHECK(prim.embed_tokens(toks.data(), n) == 0);

	const int h2d = st()->h2d_memcpy_count;
	CHECK(prim.run_layer_split_moe_begin_slot(0u, 0u, 5u, n, 0u, kExperts, slab, kInOff, kRouteOff, true, &active) ==
	      0);
	CHECK_EQ(active, n * kTopK); /* every slot is remote */
	CHECK_EQ(st()->h2d_memcpy_count, h2d); /* no local expert: the routing weights stay as routed */

	int mark = st()->launch_log_count;
	CHECK(work.run_moe_experts_from_shared(0u, n, slab, kInOff, kRouteOff, kOutOff, true) == 0);
	CHECK(check_expert_kernels(without_wire_kernels(launches(mark)), true, n, 0u, kExperts));

	mark = st()->launch_log_count;
	const int memsets_before_local = st()->memset_count;
	CHECK(prim.run_layer_split_moe_local(0u, n) == 0);
	CHECK(launches(mark).empty());                                /* no expert kernel */
	CHECK_EQ(st()->memset_count, memsets_before_local + 1);       /* the zeroed local output */
	CHECK(prim.run_layer_split_moe_finish(0u, n, slab, kOutOff, true, true) == 0);
	p.primary.reset();
	p.worker.reset();
	CHECK_EQ(st()->active_allocs, 0);
	std::printf("  [PASS] expert-split: a primary without routed experts sends every slot to the worker\n");
}

/* The experts-only worker uploads exactly its routed experts and their scales, and holds no residual stream. */
void test_experts_only_worker()
{
	const auto scales = expert_down_scales();
	Model      m;
	CHECK(m.open(kGeoDefault, &scales));
	g_mock.reset_state();
	auto worker = make_backend();
	CHECK(worker != nullptr);
	constexpr uint32_t local = 4u; /* experts [0, 4) */
	ExpertSlice        ws;
	ws.exp_end      = local;
	ws.experts_only = true;

	size_t want = 0u;
	for (uint32_t l = 0u; l < kLayers; l++) {
		const size_t per_expert = nvfp4_layer(l) ? nvfp4_bytes(kD * 2u * kFf) + nvfp4_bytes(kFf * kD)
							  : q8_bytes(kD * 2u * kFf) + q8_bytes(kFf * kD);
		want += local * per_expert + 2u * kExperts * sizeof(float); /* gate+up and down scale vectors */
	}
	const int    copies = st()->h2d_memcpy_count;
	const size_t bytes  = st()->h2d_memcpy_bytes;
	CHECK(worker->load_model(*m.store, m.cfg, 0u, kLayers, false, false, ws) == 0);
	CHECK_EQ(st()->h2d_memcpy_count - copies, 4 * static_cast<int>(kLayers)); /* two planes + two scale vectors */
	CHECK_EQ(st()->h2d_memcpy_bytes - bytes, want);

	/* The state allocation keeps no arena (no slot state, no KV cache): nothing is allocated on the device. */
	const int mallocs = st()->malloc_count;
	CHECK(worker->alloc_state_paged(kv_cfg(2u)) == 0);
	CHECK_EQ(st()->malloc_count, mallocs);
	CHECK_EQ(worker->max_slots(), 1u);
	const int memsets = st()->memset_count;
	worker->reset_slot(0u);
	worker->reset_state();
	CHECK_EQ(st()->memset_count, memsets);

	const auto toks = tokens(2u);
	std::vector<float> logits(kVocab, 0.0f);
	BatchItem items[1] = {{0u, 0u}};
	CHECK(worker->embed_tokens(toks.data(), 2u) == -EINVAL);
	CHECK(worker->run_layer_range_slot(0u, 3u, 0u, 0u, 2u) == -EINVAL);
	CHECK(worker->run_layer_range_batched(0u, 3u, items, 1u) == -EINVAL);
	CHECK(worker->final_norm_and_lm_head(2u, true, logits.data()) == -ENOTSUP);

	/* A full-stack backend with the same experts uploads more: the dense weights and the embedding. */
	auto full = make_backend();
	CHECK(full != nullptr);
	ExpertSlice fs;
	fs.exp_end = local;
	const size_t bytes_full = st()->h2d_memcpy_bytes;
	CHECK(full->load_model(*m.store, m.cfg, 0u, kLayers, true, true, fs) == 0);
	CHECK(st()->h2d_memcpy_bytes - bytes_full > want);
	worker.reset();
	full.reset();
	CHECK_EQ(st()->active_allocs, 0);
	std::printf("  [PASS] experts-only worker: %zu bytes of routed experts and scales, no state or residual stream\n",
		    want);
}

/* -------------------------------------------------------------------------- */
/* 5. NVFP4 and SiTU gate-up in the GGML HIP registry                          */
/* -------------------------------------------------------------------------- */

struct Capture {
	std::vector<std::string> names; /* loader order; handle value = index + 1 */
	struct One {
		std::string                 name;
		unsigned int                g[3], b[3], shared;
		std::vector<unsigned long long> a;
	};
	const char        *sig = "";
	std::vector<One>   launches;
};

int capture_launch(void *ctx, hipFunction_t fn, unsigned int gx, unsigned int gy, unsigned int gz,
		   unsigned int bx, unsigned int by, unsigned int bz, unsigned int shared,
		   void **params)
{
	auto &cap = *static_cast<Capture *>(ctx);
	Capture::One o;
	const uintptr_t h = reinterpret_cast<uintptr_t>(fn);
	o.name = (h >= 1u && h <= cap.names.size()) ? cap.names[h - 1u] : std::string("<unknown>");
	o.g[0] = gx; o.g[1] = gy; o.g[2] = gz;
	o.b[0] = bx; o.b[1] = by; o.b[2] = bz;
	o.shared = shared;
	for (size_t i = 0u; cap.sig[i] != '\0'; i++) {
		switch (cap.sig[i]) {
		case 'p': o.a.push_back(reinterpret_cast<uintptr_t>(*static_cast<void *const *>(params[i]))); break;
		case 'u': o.a.push_back(*static_cast<const uint32_t *>(params[i])); break;
		case 'i': o.a.push_back(static_cast<uint32_t>(*static_cast<const int32_t *>(params[i]))); break;
		case 'f': o.a.push_back(*static_cast<const uint32_t *>(params[i])); break;
		default:  o.a.push_back(*static_cast<const uint64_t *>(params[i])); break;
		}
	}
	cap.launches.push_back(std::move(o));
	return 0;
}

int record_lookup(void *ctx, const char *name, hipFunction_t &out)
{
	auto &cap = *static_cast<Capture *>(ctx);
	cap.names.emplace_back(name);
	out = reinterpret_cast<hipFunction_t>(cap.names.size());
	return 0;
}

uint32_t f32_bits(float v)
{
	uint32_t b;
	std::memcpy(&b, &v, sizeof(b));
	return b;
}

void *fake(uintptr_t v) { return reinterpret_cast<void *>(v); }

constexpr uint32_t kRegD = 256u; /* model width of the registry fixtures: one K-/I-quant super-block */

struct GgmlRow {
	GgmlType    type;
	const char *tag;
	uint32_t    row_bytes; /* bytes of one weight row with K = kRegD */
};
constexpr GgmlRow kGgmlRows[17] = {
	{GgmlType::F32, "f32", 1024},   {GgmlType::F16, "f16", 512},     {GgmlType::BF16, "bf16", 512},
	{GgmlType::Q4_0, "q4_0", 144},  {GgmlType::Q5_0, "q5_0", 176},   {GgmlType::Q5_1, "q5_1", 192},
	{GgmlType::Q8_0, "q8_0", 272},  {GgmlType::Q4_K, "q4_k", 144},   {GgmlType::Q5_K, "q5_k", 176},
	{GgmlType::Q6_K, "q6_k", 210},  {GgmlType::IQ4_NL, "iq4_nl", 144}, {GgmlType::NVFP4, "nvfp4", 144},
	{GgmlType::Q2_K, "q2_k", 84},   {GgmlType::Q3_K, "q3_k", 110},   {GgmlType::IQ3_XXS, "iq3_xxs", 98},
	{GgmlType::IQ3_S, "iq3_s", 110}, {GgmlType::IQ4_XS, "iq4_xs", 136},
};

HipExpertWeight ggml_experts(GgmlType type, uint32_t K, uint32_t R, uint32_t row_bytes, uint32_t n_exp)
{
	HipExpertWeight w{};
	w.format           = WeightFormat::GgmlBlock;
	w.type             = type;
	w.n_planes         = 1u;
	w.plane_layouts[0] = PlaneLayout::RowMajor;
	w.plane_dtypes[0]  = PlaneDtype::RawBlock;
	w.bufs[0]          = fake(0x7000u);
	w.row_bytes[0]     = row_bytes;
	w.expert_stride[0] = static_cast<uint64_t>(R) * row_bytes;
	w.plane_bytes[0]   = static_cast<size_t>(w.expert_stride[0]) * n_exp;
	w.K                = K;
	w.R                = R;
	w.n_local          = n_exp;
	return w;
}

void test_nvfp4_and_situ_registry()
{
	HipQuantRegistry reg;
	Capture cap;
	CHECK(reg.load_functions(&cap, &record_lookup) == 0);
	for (const char *tag : kGgmlTags) {
		CHECK(std::count(cap.names.begin(), cap.names.end(), std::string("moe_gate_up_situ_") + tag) == 1);
		CHECK(std::count(cap.names.begin(), cap.names.end(), std::string("matmul_") + tag) == 1);
	}
	HipQuantLaunchCtx lc{};
	lc.ctx           = &cap;
	lc.dummy_buf     = fake(0x10u);
	lc.matmul_path   = MatmulPath::Auto;
	lc.launch_kernel = &capture_launch;

	/* NVFP4 rows validate (64-element blocks of 36 bytes); other lengths do not. */
	WeightBundle wb{};
	wb.format              = WeightFormat::GgmlBlock;
	wb.ggml_type           = GgmlType::NVFP4;
	wb.n_planes            = 1u;
	wb.planes[0].layout    = PlaneLayout::RowMajor;
	wb.planes[0].dtype     = PlaneDtype::RawBlock;
	wb.planes[0].row_bytes = 72u;
	CHECK_EQ(reg.validate_bundle(wb, 128u, 8u, false), 0);
	CHECK_EQ(reg.validate_bundle(wb, 100u, 8u, false), -EINVAL); /* not a whole number of blocks */
	CHECK_EQ(reg.validate_bundle(wb, 192u, 8u, false), -EINVAL); /* row_bytes too small for K */
	wb.planes[0].expert_stride = 8u * 72u;
	CHECK_EQ(reg.validate_bundle(wb, 128u, 8u, true), 0);
	wb.planes[0].expert_stride = 8u * 72u - 1u;
	CHECK_EQ(reg.validate_bundle(wb, 128u, 8u, true), -EINVAL);

	/* NVFP4 dense matmul: scalar GEMV at decode, matrix cores for batches, scalar again on request. */
	HipWeight w{};
	w.format           = WeightFormat::GgmlBlock;
	w.type             = GgmlType::NVFP4;
	w.n_planes         = 1u;
	w.plane_layouts[0] = PlaneLayout::RowMajor;
	w.bufs[0]          = fake(0x1000u);
	w.row_bytes[0]     = 72u;
	w.K                = 128u;
	w.R                = 70u;
	cap.sig = "ppppuuuuu";
	CHECK_EQ(reg.launch_matmul(lc, fake(0x2000u), 1u, w, nullptr, fake(0x3000u)), 0);
	CHECK(cap.launches.back().name == "matmul_nvfp4");
	CHECK_EQ(cap.launches.back().g[0], 18u);   /* ceil(70 / 4) */
	CHECK_EQ(cap.launches.back().a[2], 0x10u); /* the null bias reads the placeholder buffer */
	CHECK_EQ(cap.launches.back().a[5], 128u);
	CHECK_EQ(cap.launches.back().a[7], 72u);
	CHECK_EQ(cap.launches.back().a[8], 0u);
	CHECK_EQ(reg.launch_matmul(lc, fake(0x2000u), 16u, w, nullptr, fake(0x3000u)), 0);
	CHECK(cap.launches.back().name == "matmul_nvfp4_wmma");
	CHECK_EQ(cap.launches.back().g[0], 2u); /* ceil(70 / 64) */
	CHECK_EQ(cap.launches.back().g[1], 1u);
	CHECK_EQ(cap.launches.back().b[0], 128u);
	lc.matmul_path = MatmulPath::Scalar;
	CHECK_EQ(reg.launch_matmul(lc, fake(0x2000u), 16u, w, nullptr, fake(0x3000u)), 0);
	CHECK(cap.launches.back().name == "matmul_nvfp4");
	CHECK_EQ(cap.launches.back().g[1], 2u); /* 8-token tiles */
	lc.matmul_path = MatmulPath::Auto;

	/* Embedding rows of NVFP4 tensors decode through embed_lookup (ggml type 40). */
	cap.sig = "pppuuuui";
	CHECK_EQ(reg.launch_embed(lc, w, nullptr, fake(0x3000u), 1u, 128u, 7), 0);
	CHECK(cap.launches.back().name == "embed_lookup");
	CHECK_EQ(cap.launches.back().a[6], 40u);
	CHECK_EQ(cap.launches.back().a[7], 7u);

	/* K-/I-quant rows decode through embed_lookup under their upstream GGUF type id, the id the kernel switches on. */
	struct SuperEmbed {
		GgmlType type;
		uint32_t id;
		uint32_t block_bytes;
	};
	static const SuperEmbed kSuperEmbeds[] = {
		{GgmlType::Q2_K, 10u, 84u},    {GgmlType::Q3_K, 11u, 110u}, {GgmlType::IQ3_XXS, 18u, 98u},
		{GgmlType::IQ3_S, 21u, 110u}, {GgmlType::IQ4_XS, 23u, 136u},
	};
	for (const SuperEmbed &s : kSuperEmbeds) {
		HipWeight emb    = w;
		emb.type         = s.type;
		emb.row_bytes[0] = 2u * s.block_bytes; /* d_model 512: two super-blocks per row */
		cap.launches.clear();
		CHECK_EQ(reg.launch_embed(lc, emb, nullptr, fake(0x3000u), 1u, 512u, 7), 0);
		CHECK_EQ(cap.launches.size(), 1u);
		CHECK(cap.launches.back().name == "embed_lookup");
		CHECK_EQ(cap.launches.back().a[4], 512u);
		CHECK_EQ(cap.launches.back().a[5], 2u * s.block_bytes);
		CHECK_EQ(cap.launches.back().a[6], s.id);
		CHECK_EQ(cap.launches.back().a[7], 7u);
	}

	/* NVFP4 experts through the existing SwiGLU / down kernels (d_model 256, d_ff 64). */
	const uint32_t         ff64 = 64u;
	const HipExpertWeight  gu   = ggml_experts(GgmlType::NVFP4, kRegD, 2u * ff64, 144u, 8u);
	const HipExpertWeight  dn   = ggml_experts(GgmlType::NVFP4, ff64, kRegD, 36u, 8u);
	cap.launches.clear();
	cap.sig = "pppppuuuuuuuuQQQ";
	CHECK_EQ(reg.launch_moe_gate_up(lc, fake(0x2000u), gu, gu, true, fake(0x4000u), fake(0x5000u), 3u,
					kRegD, ff64, 2u, 0u, 8u),
		 0);
	CHECK_EQ(cap.launches.size(), 1u);
	CHECK(cap.launches.back().name == "moe_gate_up_swiglu_nvfp4");
	CHECK_EQ(cap.launches.back().g[0], ff64 / 4u);
	CHECK_EQ(cap.launches.back().g[1], 6u);                       /* 3 tokens x top-2 */
	CHECK_EQ(cap.launches.back().a[11], 144u);                    /* gate row bytes */
	CHECK_EQ(cap.launches.back().a[13], 2u * ff64 * 144u);        /* expert stride */
	CHECK_EQ(cap.launches.back().a[15], ff64 * 144u);             /* up rows start here */
	cap.launches.clear();
	cap.sig = "pppppuuuuuuuQ";
	CHECK_EQ(reg.launch_moe_down(lc, fake(0x5000u), dn, fake(0x4000u), fake(0x6000u), fake(0x7000u), 3u, kRegD,
				     ff64, 2u, 0u, 8u),
		 0);
	CHECK_EQ(cap.launches.size(), 1u);
	CHECK(cap.launches.back().name == "moe_down_weighted_reduce_nvfp4");
	CHECK_EQ(cap.launches.back().g[0], kRegD / 4u);
	CHECK_EQ(cap.launches.back().g[1], 3u);
	CHECK_EQ(cap.launches.back().a[11], 36u);
	CHECK_EQ(cap.launches.back().a[12], static_cast<unsigned long long>(kRegD) * 36u);

	/* SiTU gate+up: one kernel per GGML type, fused [gate; up] rows, per-expert scale, softcaps. */
	for (const GgmlRow &row : kGgmlRows) {
		const uint32_t ff = 30u; /* not a multiple of 4: the last row block is partial */
		const HipExpertWeight fused = ggml_experts(row.type, kRegD, 2u * ff, row.row_bytes, 8u);
		cap.launches.clear();
		cap.sig = "pppppuuuuuuuQQff";
		CHECK_EQ(reg.launch_moe_gate_up_situ(lc, fake(0x2000u), fused, fake(0x4000u), fake(0x6000u),
						     fake(0x5000u), 5u, kRegD, ff, 3u, 0u, 8u, 4.0f, 25.0f),
			 0);
		CHECK_EQ(cap.launches.size(), 1u);
		const auto &o = cap.launches[0];
		CHECK(o.name == std::string("moe_gate_up_situ_") + row.tag);
		CHECK_EQ(o.g[0], 8u);  /* ceil(30 / 4) */
		CHECK_EQ(o.g[1], 15u); /* 5 tokens x top-3 */
		CHECK_EQ(o.g[2], 1u);
		CHECK_EQ(o.b[0], 128u);
		CHECK_EQ(o.b[1], 1u);
		CHECK_EQ(o.shared, 0u);
		const std::vector<unsigned long long> want = {
			0x2000u, 0x7000u, 0x4000u, 0x6000u, 0x5000u, /* x, weights, ids, scale, act */
			5u, kRegD, ff, 3u, 0u, 8u,                   /* tokens, d_model, ff, top-k, expert range */
			row.row_bytes,                               /* row bytes */
			static_cast<unsigned long long>(2u * ff) * row.row_bytes, /* expert stride */
			static_cast<unsigned long long>(ff) * row.row_bytes,      /* up rows start here */
			f32_bits(4.0f), f32_bits(25.0f)};
		CHECK(o.a == want);
	}

	/* Contract violations. */
	const HipExpertWeight q8 = ggml_experts(GgmlType::Q8_0, kRegD, 2u * 30u, 272u, 8u);
	auto situ = [&](const HipQuantLaunchCtx &ctx, void *x, const HipExpertWeight &wt, void *scale,
			uint32_t n, uint32_t d_model, uint32_t ff, float beta, float linear_beta) {
		return reg.launch_moe_gate_up_situ(ctx, x, wt, fake(0x4000u), scale, fake(0x5000u), n, d_model, ff,
						   3u, 0u, 8u, beta, linear_beta);
	};
	cap.launches.clear();
	CHECK_EQ(situ(lc, fake(0x2000u), q8, fake(0x6000u), 0u, kRegD, 30u, 4.0f, 25.0f), 0); /* nothing to do */
	CHECK(cap.launches.empty());
	CHECK_EQ(situ(lc, nullptr, q8, fake(0x6000u), 1u, kRegD, 30u, 4.0f, 25.0f), -EINVAL);
	CHECK_EQ(situ(lc, fake(0x2000u), q8, nullptr, 1u, kRegD, 30u, 4.0f, 25.0f), -EINVAL);
	CHECK_EQ(situ(lc, fake(0x2000u), q8, fake(0x6000u), 1u, kRegD, 31u, 4.0f, 25.0f), -EINVAL); /* R != 2 ff */
	CHECK_EQ(situ(lc, fake(0x2000u), q8, fake(0x6000u), 1u, 128u, 30u, 4.0f, 25.0f), -EINVAL);  /* K != d_model */
	CHECK_EQ(situ(lc, fake(0x2000u), q8, fake(0x6000u), 1u, kRegD, 30u, 0.0f, 25.0f), -EINVAL);
	CHECK_EQ(situ(lc, fake(0x2000u), q8, fake(0x6000u), 1u, kRegD, 30u, 4.0f, -1.0f), -EINVAL);
	CHECK_EQ(situ(lc, fake(0x2000u), q8, fake(0x6000u), 1u, kRegD, 30u, std::nanf(""), 25.0f), -EINVAL);
	HipExpertWeight two_planes = q8;
	two_planes.n_planes = 2u;
	two_planes.bufs[1]  = fake(0x8000u);
	CHECK_EQ(situ(lc, fake(0x2000u), two_planes, fake(0x6000u), 1u, kRegD, 30u, 4.0f, 25.0f), -EINVAL);
	HipExpertWeight tiled = q8;
	tiled.plane_layouts[0] = PlaneLayout::Tiled2D;
	CHECK_EQ(situ(lc, fake(0x2000u), tiled, fake(0x6000u), 1u, kRegD, 30u, 4.0f, 25.0f), -EINVAL);
	HipExpertWeight unknown_type = q8;
	unknown_type.type = GgmlType::Unknown;
	CHECK_EQ(situ(lc, fake(0x2000u), unknown_type, fake(0x6000u), 1u, kRegD, 30u, 4.0f, 25.0f), -ENOTSUP);
	/* Formats without a SiTU handler (and unregistered ones) report -ENOTSUP, never a wrong kernel. */
	for (WeightFormat f : {WeightFormat::MlxAffine, WeightFormat::Fp8Block2D, WeightFormat::Exl3,
			       WeightFormat::Unknown}) {
		HipExpertWeight other = q8;
		other.format = f;
		CHECK_EQ(situ(lc, fake(0x2000u), other, fake(0x6000u), 1u, kRegD, 30u, 4.0f, 25.0f), -ENOTSUP);
	}
	HipQuantLaunchCtx no_launch = lc;
	no_launch.launch_kernel = nullptr;
	CHECK_EQ(situ(no_launch, fake(0x2000u), q8, fake(0x6000u), 1u, kRegD, 30u, 4.0f, 25.0f), -EINVAL);
	CHECK(cap.launches.empty());

	/* After a reset the kernels are gone: -ENOTSUP, not a launch of a null function. */
	reg.reset();
	CHECK_EQ(situ(lc, fake(0x2000u), q8, fake(0x6000u), 1u, kRegD, 30u, 4.0f, 25.0f), -ENOTSUP);
	CHECK(cap.launches.empty());

	/* A lookup that fails mid-way (here: one SiTU kernel) leaves no half-loaded GGML handler. */
	HipQuantRegistry broken;
	Capture          bcap;
	struct Fail {
		Capture    *cap;
		std::string name;
	} fail{&bcap, "moe_gate_up_situ_nvfp4"};
	auto lookup = [](void *ctx, const char *name, hipFunction_t &out) -> int {
		auto &f = *static_cast<Fail *>(ctx);
		if (f.name == name) {
			out = nullptr;
			return -EINVAL;
		}
		f.cap->names.emplace_back(name);
		out = reinterpret_cast<hipFunction_t>(f.cap->names.size());
		return 0;
	};
	CHECK(broken.load_functions(&fail, lookup) == -EINVAL);
	HipQuantLaunchCtx blc = lc;
	blc.ctx = &bcap;
	bcap.sig = "pppppuuuuuuuQQff";
	CHECK_EQ(broken.launch_moe_gate_up_situ(blc, fake(0x2000u), q8, fake(0x4000u), fake(0x6000u), fake(0x5000u),
						1u, kRegD, 30u, 3u, 0u, 8u, 4.0f, 25.0f),
		 -ENOTSUP);
	CHECK(bcap.launches.empty());
	std::printf("  [PASS] NVFP4 dense / expert dispatch and SiTU gate-up for %zu GGML types\n",
		    sizeof(kGgmlRows) / sizeof(kGgmlRows[0]));
}

/*
 * Token-grouped SiTU gate+up in the GGML registry: one matrix-core kernel per GGML type over the expert-sorted
 * rows, the contract of its arguments, and the per-layer veto that keeps a layer the loaded kernels cannot serve
 * on the per-token path.
 */
void test_grouped_situ_registry()
{
	HipQuantRegistry reg;
	Capture          cap;
	CHECK(reg.load_functions(&cap, &record_lookup) == 0);
	for (const char *tag : kGgmlTags) {
		CHECK(std::count(cap.names.begin(), cap.names.end(),
				 std::string("moe_grouped_gate_up_situ_") + tag + "_wmma") == 1);
		CHECK(std::count(cap.names.begin(), cap.names.end(),
				 std::string("moe_grouped_down_") + tag + "_wmma") == 1);
	}
	HipQuantLaunchCtx lc{};
	lc.ctx           = &cap;
	lc.dummy_buf     = fake(0x10u);
	lc.matmul_path   = MatmulPath::Auto;
	lc.launch_kernel = &capture_launch;

	/* One launch per GGML type: row tiles over the fused [gate; up] rows, one grid row per possible token tile. */
	constexpr uint32_t ff = 100u; /* two 64-row tiles, the second one partial */
	for (const GgmlRow &row : kGgmlRows) {
		const HipExpertWeight fused = ggml_experts(row.type, kRegD, 2u * ff, row.row_bytes, 8u);
		cap.launches.clear();
		cap.sig = "ppppppuuuuQQff";
		CHECK_EQ(reg.launch_moe_grouped_gate_up_situ(lc, fake(0x2000u), fused, fake(0x6000u), fake(0x4000u),
							     fake(0x4100u), fake(0x5000u), 9u, kRegD, ff, 4u, 4.0f, 25.0f),
			 0);
		CHECK_EQ(cap.launches.size(), 1u);
		const auto &o = cap.launches[0];
		CHECK(o.name == std::string("moe_grouped_gate_up_situ_") + row.tag + "_wmma");
		CHECK_EQ(o.g[0], 2u); /* ceil(100 / 64) */
		CHECK_EQ(o.g[1], 9u);
		CHECK_EQ(o.g[2], 1u);
		CHECK_EQ(o.b[0], 128u);
		CHECK_EQ(o.b[1], 1u);
		CHECK_EQ(o.shared, 0u);
		const std::vector<unsigned long long> want = {
			0x2000u, 0x7000u, 0x6000u, 0x4000u, 0x4100u, 0x5000u, /* x, weights, scale, tiles, count, act */
			kRegD, ff, 4u, row.row_bytes,                          /* d_model, ff, first expert, row bytes */
			static_cast<unsigned long long>(2u * ff) * row.row_bytes, /* expert stride */
			static_cast<unsigned long long>(ff) * row.row_bytes,      /* up rows start here */
			f32_bits(4.0f), f32_bits(25.0f)};
		CHECK(o.a == want);
	}

	/* Contract violations. */
	const HipExpertWeight q8 = ggml_experts(GgmlType::Q8_0, kRegD, 2u * 30u, 272u, 8u);
	auto grouped = [&](const HipQuantLaunchCtx &ctx, void *x, const HipExpertWeight &wt, void *scale, void *tmap,
			   void *tcount, void *act, uint32_t max_tiles, uint32_t d_model, uint32_t ffn, float beta,
			   float linear_beta) {
		return reg.launch_moe_grouped_gate_up_situ(ctx, x, wt, scale, tmap, tcount, act, max_tiles, d_model, ffn,
							   4u, beta, linear_beta);
	};
	auto ok_call = [&](const HipExpertWeight &wt) {
		return grouped(lc, fake(0x2000u), wt, fake(0x6000u), fake(0x4000u), fake(0x4100u), fake(0x5000u), 3u,
			       kRegD, 30u, 4.0f, 25.0f);
	};
	cap.launches.clear();
	CHECK_EQ(ok_call(q8), 0);
	CHECK_EQ(cap.launches.size(), 1u);
	cap.launches.clear();
	CHECK_EQ(grouped(lc, fake(0x2000u), q8, fake(0x6000u), fake(0x4000u), fake(0x4100u), fake(0x5000u), 0u, kRegD,
			 30u, 4.0f, 25.0f),
		 0); /* an empty grid has nothing to do */
	CHECK(cap.launches.empty());
	CHECK_EQ(grouped(lc, nullptr, q8, fake(0x6000u), fake(0x4000u), fake(0x4100u), fake(0x5000u), 3u, kRegD, 30u,
			 4.0f, 25.0f),
		 -EINVAL);
	CHECK_EQ(grouped(lc, fake(0x2000u), q8, nullptr, fake(0x4000u), fake(0x4100u), fake(0x5000u), 3u, kRegD, 30u,
			 4.0f, 25.0f),
		 -EINVAL);
	CHECK_EQ(grouped(lc, fake(0x2000u), q8, fake(0x6000u), nullptr, fake(0x4100u), fake(0x5000u), 3u, kRegD, 30u,
			 4.0f, 25.0f),
		 -EINVAL);
	CHECK_EQ(grouped(lc, fake(0x2000u), q8, fake(0x6000u), fake(0x4000u), nullptr, fake(0x5000u), 3u, kRegD, 30u,
			 4.0f, 25.0f),
		 -EINVAL);
	CHECK_EQ(grouped(lc, fake(0x2000u), q8, fake(0x6000u), fake(0x4000u), fake(0x4100u), nullptr, 3u, kRegD, 30u,
			 4.0f, 25.0f),
		 -EINVAL);
	auto shaped = [&](uint32_t d_model, uint32_t ffn, float beta, float linear_beta) {
		return grouped(lc, fake(0x2000u), q8, fake(0x6000u), fake(0x4000u), fake(0x4100u), fake(0x5000u), 3u, d_model,
			       ffn, beta, linear_beta);
	};
	CHECK_EQ(shaped(kRegD, 31u, 4.0f, 25.0f), -EINVAL);                /* R != 2 ff */
	CHECK_EQ(shaped(128u, 30u, 4.0f, 25.0f), -EINVAL);                 /* K != d_model */
	CHECK_EQ(shaped(kRegD, 30u, 0.0f, 25.0f), -EINVAL);
	CHECK_EQ(shaped(kRegD, 30u, -4.0f, 25.0f), -EINVAL);
	CHECK_EQ(shaped(kRegD, 30u, 4.0f, 0.0f), -EINVAL);
	CHECK_EQ(shaped(kRegD, 30u, 4.0f, std::nanf("")), -EINVAL);
	CHECK_EQ(shaped(kRegD, 30u, std::nanf(""), 25.0f), -EINVAL);
	HipExpertWeight two_planes = q8;
	two_planes.n_planes = 2u;
	two_planes.bufs[1]  = fake(0x8000u);
	CHECK_EQ(ok_call(two_planes), -EINVAL);
	HipExpertWeight tiled = q8;
	tiled.plane_layouts[0] = PlaneLayout::Tiled2D;
	CHECK_EQ(ok_call(tiled), -EINVAL);
	HipExpertWeight unbound = q8;
	unbound.bufs[0] = nullptr;
	CHECK_EQ(ok_call(unbound), -EINVAL);
	HipExpertWeight unknown_type = q8;
	unknown_type.type = GgmlType::Unknown;
	CHECK_EQ(ok_call(unknown_type), -ENOTSUP);
	/* Formats without a grouped SiTU handler (and unregistered ones) report -ENOTSUP, never a wrong kernel. */
	for (WeightFormat f : {WeightFormat::MlxAffine, WeightFormat::Fp8Block2D, WeightFormat::Exl3,
			       WeightFormat::Unknown}) {
		HipExpertWeight other = q8;
		other.format = f;
		CHECK_EQ(ok_call(other), -ENOTSUP);
	}
	/* The grouped kernels exist for the matrix-core path only. */
	HipQuantLaunchCtx scalar = lc;
	scalar.matmul_path       = MatmulPath::Scalar;
	CHECK_EQ(grouped(scalar, fake(0x2000u), q8, fake(0x6000u), fake(0x4000u), fake(0x4100u), fake(0x5000u), 3u,
			 kRegD, 30u, 4.0f, 25.0f),
		 -ENOTSUP);
	HipQuantLaunchCtx wmma = lc;
	wmma.matmul_path       = MatmulPath::Wmma;
	CHECK_EQ(grouped(wmma, fake(0x2000u), q8, fake(0x6000u), fake(0x4000u), fake(0x4100u), fake(0x5000u), 3u,
			 kRegD, 30u, 4.0f, 25.0f),
		 0);
	HipQuantLaunchCtx no_launch = lc;
	no_launch.launch_kernel     = nullptr;
	CHECK_EQ(grouped(no_launch, fake(0x2000u), q8, fake(0x6000u), fake(0x4000u), fake(0x4100u), fake(0x5000u), 3u,
			 kRegD, 30u, 4.0f, 25.0f),
		 -EINVAL);
	cap.launches.clear();

	/*
	 * The per-layer veto: the gate+up and down types are independent (the expert kernels are per type), but each
	 * weight must be a pure single-plane row-major GGML stack whose kernel is loaded.
	 */
	const uint32_t        ff64 = 64u;
	const HipExpertWeight gu   = ggml_experts(GgmlType::Q8_0, kRegD, 2u * ff64, 272u, 8u);
	const HipExpertWeight dn   = ggml_experts(GgmlType::NVFP4, ff64, kRegD, 36u, 8u);
	CHECK(reg.supports_grouped_moe_situ(WeightFormat::GgmlBlock));
	for (WeightFormat f : {WeightFormat::MlxAffine, WeightFormat::Fp8Block2D, WeightFormat::Exl3,
			       WeightFormat::Unknown})
		CHECK(!reg.supports_grouped_moe_situ(f));
	CHECK(reg.supports_grouped_moe_situ_layer(gu, dn));
	for (const GgmlRow &a : kGgmlRows) {
		for (const GgmlRow &b : kGgmlRows) {
			CHECK(reg.supports_grouped_moe_situ_layer(ggml_experts(a.type, kRegD, 2u * ff64, a.row_bytes, 8u),
								  ggml_experts(b.type, ff64, kRegD, b.row_bytes, 8u)));
		}
	}
	CHECK(!reg.supports_grouped_moe_situ_layer(two_planes, dn));
	CHECK(!reg.supports_grouped_moe_situ_layer(gu, two_planes));
	CHECK(!reg.supports_grouped_moe_situ_layer(tiled, dn));
	CHECK(!reg.supports_grouped_moe_situ_layer(gu, tiled));
	CHECK(!reg.supports_grouped_moe_situ_layer(unbound, dn));
	CHECK(!reg.supports_grouped_moe_situ_layer(gu, unbound));
	CHECK(!reg.supports_grouped_moe_situ_layer(unknown_type, dn));
	CHECK(!reg.supports_grouped_moe_situ_layer(gu, unknown_type));
	HipExpertWeight mixed_format = dn;
	mixed_format.format          = WeightFormat::MlxAffine;
	CHECK(!reg.supports_grouped_moe_situ_layer(gu, mixed_format));
	HipExpertWeight mlx_gu = gu;
	mlx_gu.format          = WeightFormat::MlxAffine;
	CHECK(!reg.supports_grouped_moe_situ_layer(mlx_gu, mixed_format)); /* a format without the grouped SiTU kernel */

	/* Nothing loaded, nothing to run: the veto is closed before any kernel exists and after a reset. */
	HipQuantRegistry unloaded;
	CHECK(!unloaded.supports_grouped_moe_situ_layer(gu, dn));
	reg.reset();
	CHECK(!reg.supports_grouped_moe_situ_layer(gu, dn));
	CHECK_EQ(ok_call(q8), -ENOTSUP);
	CHECK(cap.launches.empty());

	/* A lookup that fails mid-way (here: one grouped SiTU kernel) leaves no half-loaded GGML handler. */
	HipQuantRegistry broken;
	Capture          bcap;
	struct Fail {
		Capture    *cap;
		std::string name;
	} fail{&bcap, "moe_grouped_gate_up_situ_nvfp4_wmma"};
	auto lookup = [](void *ctx, const char *name, hipFunction_t &out) -> int {
		auto &f = *static_cast<Fail *>(ctx);
		if (f.name == name) {
			out = nullptr;
			return -EINVAL;
		}
		f.cap->names.emplace_back(name);
		out = reinterpret_cast<hipFunction_t>(f.cap->names.size());
		return 0;
	};
	CHECK(broken.load_functions(&fail, lookup) == -EINVAL);
	CHECK(!broken.supports_grouped_moe_situ_layer(gu, dn));
	HipQuantLaunchCtx blc = lc;
	blc.ctx = &bcap;
	bcap.sig = "ppppppuuuuQQff";
	CHECK_EQ(broken.launch_moe_grouped_gate_up_situ(blc, fake(0x2000u), q8, fake(0x6000u), fake(0x4000u),
							fake(0x4100u), fake(0x5000u), 3u, kRegD, 30u, 4u, 4.0f, 25.0f),
		 -ENOTSUP);
	CHECK(bcap.launches.empty());
	std::printf("  [PASS] grouped SiTU registry: kernel per GGML type, argument contract and layer veto\n");
}

/* -------------------------------------------------------------------------- */
/* 6. Scheduler wiring                                                         */
/* -------------------------------------------------------------------------- */

void test_scheduler_single_hip()
{
	g_mock.reset_state();
	EngineOptions opts{};
	opts.model_path     = g_env->model.file.path;
	opts.mode           = ExecMode::SingleHip;
	opts.context_len    = 48u;
	opts.prefill_chunk  = 5u;
	opts.prefix_cache_slots = 0u;
	opts.hip_lib_path   = g_env->lib;
	opts.hsaco_path     = g_env->hsaco.path;
	opts.matmul_path    = MatmulPath::Scalar;
	std::string err;
	{
		DualGpuEngine eng;
		const int rc = eng.init(opts, &err);
		if (rc != 0)
			std::fprintf(stderr, "  init: %s\n", err.c_str());
		CHECK_EQ(rc, 0);
		RunStats stats;
		const std::vector<int32_t> prompt = tokens(7u);
		CHECK_EQ(eng.generate(prompt, 3u, stats, nullptr, &err), 0);
		CHECK(stats.generated_tokens >= 1u);
		/* The Inkling 2 backend, not the generic HIP backend, served the model. */
		const auto all = launches();
		CHECK(!by_name(all, "ink2_attention").empty());
		CHECK(by_name(all, "gqa_attention_paged").empty());
		CHECK_EQ(st()->active_allocs > 0, 1);
	}
	CHECK_EQ(st()->active_allocs, 0);
	CHECK_EQ(st()->free_while_async_pending, 0);

	/* Speculative and prefill-decode topologies stay unavailable for the looped core. */
	for (ExecMode bad_mode : {ExecMode::Speculative, ExecMode::PrefillDecode}) {
		EngineOptions bad = opts;
		bad.mode             = bad_mode;
		bad.draft_model_path = opts.model_path;
		DualGpuEngine eng2;
		CHECK_EQ(eng2.init(bad, &err), -ENOTSUP);
		CHECK(err.find("single-hip") != std::string::npos);
	}
	std::printf("  [PASS] scheduler: single-hip serves inkling2_loop with the Inkling 2 HIP backend\n");
}

/* -------------------------------------------------------------------------- */
/* 9. HIP Graph decode capture                                                 */
/* -------------------------------------------------------------------------- */

/* Overrides CINDER_NO_HIP_GRAPH for one scope (nullptr unsets it); the previous value is restored on exit. */
struct ScopedGraphEnv {
	std::string saved;
	bool        had = false;

	explicit ScopedGraphEnv(const char *value)
	{
		if (const char *old = std::getenv(kHipGraphDisableEnv)) {
			had   = true;
			saved = old;
		}
		set(value);
	}
	~ScopedGraphEnv() { set(had ? saved.c_str() : nullptr); }
	ScopedGraphEnv(const ScopedGraphEnv &) = delete;
	ScopedGraphEnv &operator=(const ScopedGraphEnv &) = delete;

private:
	static void set(const char *value)
	{
		if (value)
			::setenv(kHipGraphDisableEnv, value, 1);
		else
			::unsetenv(kHipGraphDisableEnv);
	}
};

/* One decode token on `slot` at `pos`: embedding, the whole 10-visit forward, the output head. */
int decode_token(ComputeBackend &be, uint32_t slot, uint32_t pos)
{
	const int32_t      tok = 11;
	std::vector<float> logits(kVocab, 0.0f);
	int rc = be.embed_tokens(&tok, 1u);
	if (rc == 0)
		rc = be.run_layer_range_slot(0u, kLayers, slot, pos, 1u);
	if (rc == 0)
		rc = be.final_norm_and_lm_head(1u, true, logits.data());
	return rc;
}

/* A ready backend on the scalar matmul path (the path test_decode_launches counts kernels on). */
std::unique_ptr<ComputeBackend> make_graph_ready(uint32_t slots)
{
	auto be = make_ready(slots);
	if (!be || be->set_matmul_path(MatmulPath::Scalar) != 0)
		return nullptr;
	return be;
}

bool is_indirect_kernel(const std::string &name)
{
	return name.size() > 4u && name.compare(name.size() - 4u, 4u, "_ind") == 0;
}

/* The embedding (embed + embedding norm) and the output head (final mix, lm head, softcap) bracket the visits. */
constexpr size_t kEagerHead = 2u, kEagerTail = 3u;

/* The launches of one decode token with graphs off, and the allocations a freshly created backend holds. */
struct EagerToken {
	std::vector<Launch> launches;
	int                 created_allocs = 0;
};

bool eager_token(EagerToken &out)
{
	ScopedGraphEnv off("1");
	g_mock.reset_state();
	auto be = make_backend();
	REQUIRE(be != nullptr);
	out.created_allocs = st()->active_allocs;
	REQUIRE(be->load_model(*g_env->model.store, g_env->model.cfg, 0u, kLayers, true, true) == 0);
	REQUIRE(be->alloc_state_paged(kv_cfg(2u)) == 0);
	REQUIRE(be->set_matmul_path(MatmulPath::Scalar) == 0);
	st()->launch_log_count = 0;
	REQUIRE_EQ(decode_token(*be, 0u, 0u), 0);
	REQUIRE_EQ(st()->capture_begin_calls, 0);
	out.launches = launches();
	return true;
}

/* The DecodeStepArgs of the last host-to-device upload (the mock's "device" pointers are host pointers). */
const DecodeStepArgs *uploaded_step_args()
{
	const mock_hip_state *s = st();
	for (int i = s->copy_log_count - 1; i >= 0; i--) {
		const mock_hip_copy_record &c = s->copy_log[i];
		if (c.kind == MOCK_HIP_COPY_H2D && c.bytes == sizeof(DecodeStepArgs))
			return static_cast<const DecodeStepArgs *>(c.dst);
	}
	return nullptr;
}

constexpr int kStepArgsArg = commit_ind::Step; /* d_step_args: the same slot in ink2_qkrv_kv_commit_ind and ink2_attention_ind */
static_assert(static_cast<int>(commit_ind::Step) == static_cast<int>(attn_ind::Step),
	      "both indirect kernels take the step args at one index");

void test_graph_decode_capture_and_replay()
{
	EagerToken eager;
	CHECK(eager_token(eager));
	const std::vector<Launch> &ref = eager.launches;
	CHECK_EQ(ref.size(), 330u); /* the full token, see test_decode_launches */
	CHECK(ref[0].name == "embed_lookup" && ref[1].name == "ink2_rmsnorm");
	CHECK(ref[ref.size() - 3u].name == "ink2_mix" && ref[ref.size() - 2u].name == "matmul_q8_0" &&
	      ref.back().name == "ink2_softcap");
	const size_t body = ref.size() - kEagerHead - kEagerTail;
	const Launch &ref_final_mix = ref[ref.size() - 3u];

	ScopedGraphEnv on(nullptr);
	g_mock.reset_state();
	auto be = make_backend();
	CHECK(be != nullptr);
	CHECK_EQ(st()->active_allocs, eager.created_allocs + 1); /* the 64-byte DecodeStepArgs buffer */
	CHECK(be->load_model(*g_env->model.store, g_env->model.cfg, 0u, kLayers, true, true) == 0);
	CHECK(be->alloc_state_paged(kv_cfg(2u)) == 0);
	CHECK(be->set_matmul_path(MatmulPath::Scalar) == 0);
	const mock_hip_state *s = st();

	/* The first token of a slot records the 10-visit forward once and launches it: 325 kernels and the 5 stream
	 * copies at the loop boundaries become graph nodes; only the embedding and the output head stay eager. */
	st()->launch_log_count = 0;
	st()->copy_log_count   = 0;
	const int launches0    = s->launch_count;
	const int copies0      = s->memcpy_count;
	CHECK_EQ(decode_token(*be, 1u, 0u), 0);
	CHECK_EQ(s->capture_begin_calls, 1);
	CHECK_EQ(s->captures, 1);
	CHECK_EQ(s->graph_instantiates, 1);
	CHECK_EQ(s->graph_launches, 1);
	CHECK_EQ(s->live_graphs, 0);
	CHECK_EQ(s->live_graph_execs, 1);
	CHECK_EQ(s->capture_active, 0);
	CHECK_EQ(s->illegal_capture_ops, 0); /* no host copy, sync or allocation inside the captured forward */
	CHECK_EQ(s->pending_async_ops, 0);
	CHECK_EQ(s->launch_count - launches0, static_cast<int>(kEagerHead + kEagerTail));
	CHECK_EQ(s->captured_kernel_nodes, static_cast<int>(body));
	CHECK_EQ(s->captured_copy_nodes, 5);
	/* The slot's first block-table entry, the DecodeStepArgs upload and the logits readback: the table upload is an
	 * ordinary copy ahead of the graph, never a node of it. */
	CHECK_EQ(s->memcpy_count - copies0, 3);
	const DecodeStepArgs *dev = uploaded_step_args();
	CHECK(dev != nullptr);
	CHECK_EQ(dev->pos, 0u);
	CHECK_EQ(dev->n_kv, 1u);
	CHECK_EQ(dev->slot_id, 1u);
	CHECK_EQ(dev->flags, 0u);
	{
		/* Same kernels in the same order as the eager forward; the fused commit and the attention are the indirect
		 * variants and keep every other (non-pointer) argument. */
		const auto nodes = graph_nodes();
		CHECK_EQ(nodes.size(), body);
		size_t        ind    = 0u;
		const Launch *commit = nullptr;
		for (size_t i = 0u; i < body; i++) {
			const Launch &n = nodes[i];
			const Launch &e = ref[kEagerHead + i];
			for (int k = 0; k < 3; k++) {
				CHECK_EQ(n.g[k], e.g[k]);
				CHECK_EQ(n.b[k], e.b[k]);
			}
			if (!is_indirect_kernel(n.name)) {
				CHECK(same_shape(n, e));
				continue;
			}
			ind++;
			CHECK_EQ(n.a[kStepArgsArg], reinterpret_cast<uintptr_t>(dev));
			if (n.name == "ink2_qkrv_kv_commit_ind") {
				CHECK(e.name == "ink2_qkrv_kv_commit");
				CHECK_EQ(n.a[commit_ind::H], e.a[commit::H]);
				CHECK_EQ(n.a[commit_ind::Hkv], e.a[commit::Hkv]);
				CHECK_EQ(n.a[commit_ind::Hd], e.a[commit::Hd]);
				CHECK_EQ(n.a[commit_ind::R], e.a[commit::R]);
				CHECK_EQ(n.a[commit_ind::Tau], e.a[commit::Tau]);
				CHECK_EQ(n.a[commit_ind::Floor], e.a[commit::Floor]);
				CHECK_EQ(n.a[commit_ind::TypeK], e.a[commit::TypeK]);
				CHECK_EQ(n.a[commit_ind::TypeV], e.a[commit::TypeV]);
				CHECK_EQ(n.a[commit_ind::RowK], e.a[commit::RowK]);
				CHECK_EQ(n.a[commit_ind::RowV], e.a[commit::RowV]);
				CHECK_EQ(n.a[commit_ind::Ring], e.a[commit::Ring]);
				CHECK_EQ(n.a[commit_ind::RingBase], e.a[commit::Ring] * 1u); /* the graph recorded slot 1 (the eager token slot 0) */
				CHECK_EQ(n.a[commit_ind::Alpha], e.a[commit::Alpha]);        /* log alpha, clips, eps */
				CHECK_EQ(n.a[commit_ind::QkClip], e.a[commit::QkClip]);
				CHECK_EQ(n.a[commit_ind::RelThr], e.a[commit::RelThr]);
				CHECK_EQ(n.a[commit_ind::Eps], e.a[commit::Eps]);
				commit = &n;
			} else {
				CHECK(n.name == "ink2_attention_ind" && e.name == "ink2_attention");
				CHECK_EQ(n.a[attn_ind::H], e.a[attn::H]);
				CHECK_EQ(n.a[attn_ind::Hkv], e.a[attn::Hkv]);
				CHECK_EQ(n.a[attn_ind::Hd], e.a[attn::Hd]);
				CHECK_EQ(n.a[attn_ind::R], e.a[attn::R]);
				CHECK_EQ(n.a[attn_ind::Window], e.a[attn::Window]);
				CHECK_EQ(n.a[attn_ind::TypeK], e.a[attn::TypeK]);
				CHECK_EQ(n.a[attn_ind::TypeV], e.a[attn::TypeV]);
				CHECK_EQ(n.a[attn_ind::RowK], e.a[attn::RowK]);
				CHECK_EQ(n.a[attn_ind::RowV], e.a[attn::RowV]);
				CHECK_EQ(n.a[attn_ind::Ring], e.a[attn::Ring]);
				CHECK_EQ(n.a[attn_ind::RingBase], e.a[attn::Ring] * 1u);
				CHECK_EQ(n.a[attn_ind::Extent], e.a[attn::Extent]);
				/* The attention reads the visit cache (through the slot's table row or ring) the commit of the same
				 * visit just wrote. */
				CHECK(commit != nullptr);
				CHECK_EQ(n.a[attn_ind::KCache], commit->a[commit_ind::KCache]);
				CHECK_EQ(n.a[attn_ind::VCache], commit->a[commit_ind::VCache]);
				CHECK_EQ(n.a[attn_ind::Table], commit->a[commit_ind::Table]);
				commit = nullptr;
			}
		}
		CHECK_EQ(ind, 2u * kVisits);
		CHECK_EQ(by_name(nodes, "ink2_attention").size(), 0u);
		CHECK_EQ(by_name(nodes, "ink2_qkrv_kv_commit").size(), 0u);
		CHECK_EQ(by_name(nodes, "ink2_attention_ind").size(), kVisits);
		CHECK_EQ(by_name(nodes, "ink2_qkrv_kv_commit_ind").size(), kVisits);
	}

	/* Tokens 1..9 replay it: one graph launch each, only the 5 eager kernels enqueued, the step args follow the
	 * position, and the output head sees the same block-state count the recording left behind. */
	for (uint32_t pos = 1u; pos < 10u; pos++) {
		st()->launch_log_count = 0;
		st()->copy_log_count   = 0;
		const int l0           = s->launch_count;
		const int c0           = s->memcpy_count;
		CHECK_EQ(decode_token(*be, 1u, pos), 0);
		CHECK_EQ(s->captures, 1);
		CHECK_EQ(s->graph_launches, static_cast<int>(pos) + 1);
		CHECK_EQ(s->launch_count - l0, static_cast<int>(kEagerHead + kEagerTail));
		CHECK_EQ(s->memcpy_count - c0, 2);
		CHECK_EQ(s->illegal_capture_ops, 0);
		CHECK_EQ(s->pending_async_ops, 0);
		const DecodeStepArgs *d = uploaded_step_args();
		CHECK(d == dev); /* the same device buffer, rewritten */
		CHECK_EQ(d->pos, pos);
		CHECK_EQ(d->n_kv, pos + 1u);
		CHECK_EQ(d->slot_id, 1u);
		const auto host = launches();
		CHECK_EQ(host.size(), kEagerHead + kEagerTail);
		CHECK(host[2].name == "ink2_mix");
		CHECK_EQ(host[2].a[2], ref_final_mix.a[2]);
	}
	CHECK_EQ(s->graph_node_log_count, static_cast<int>(body)); /* nothing was recorded again */

	/* Another slot owns other state arenas, so it records its own graph; slot 1's graph stays valid. */
	CHECK_EQ(decode_token(*be, 0u, 0u), 0);
	CHECK_EQ(s->captures, 2);
	CHECK_EQ(s->live_graph_execs, 2);
	CHECK_EQ(decode_token(*be, 1u, 10u), 0);
	CHECK_EQ(decode_token(*be, 0u, 1u), 0);
	CHECK_EQ(s->captures, 2);
	CHECK_EQ(s->graph_launches, 10 + 1 + 2);

	/* The engine's decode loop calls the batched entry point: a batch of one is a single-token decode too and
	 * replays slot 1's graph, while a batch of two keeps the per-item eager passes. */
	{
		const int captures = s->captures;
		const int replays  = s->graph_launches;
		const int32_t tok  = 11;
		CHECK(be->embed_tokens(&tok, 1u) == 0);
		const BatchItem one[1] = {{1u, 11u}};
		st()->launch_log_count = 0;
		st()->copy_log_count   = 0;
		CHECK(be->run_layer_range_batched(0u, kLayers, one, 1u) == 0);
		CHECK_EQ(s->captures, captures);
		CHECK_EQ(s->graph_launches, replays + 1);
		CHECK_EQ(launches().size(), 0u); /* the layer range is one graph launch, nothing else enqueued */
		const DecodeStepArgs *d = uploaded_step_args();
		CHECK(d != nullptr);
		CHECK_EQ(d->pos, 11u);
		CHECK_EQ(d->slot_id, 1u);
		CHECK(be->sync() == 0);

		const int32_t two_tok[2] = {11, 11};
		const BatchItem two[2]   = {{0u, 2u}, {1u, 12u}};
		CHECK(be->embed_tokens(two_tok, 2u) == 0);
		const int begins       = s->capture_begin_calls;
		st()->launch_log_count = 0;
		CHECK(be->run_layer_range_batched(0u, kLayers, two, 2u) == 0);
		CHECK_EQ(s->capture_begin_calls, begins);
		CHECK_EQ(s->graph_launches, replays + 1);
		const auto host = launches();
		CHECK_EQ(by_name(host, "ink2_attention").size(), 2u * kVisits);
		CHECK_EQ(by_name(host, "ink2_attention_ind").size(), 0u);
		CHECK(be->sync() == 0);
	}

	/* A prefill chunk never takes the graph path: the position-argument kernels, no capture attempt. */
	{
		const int begins = s->capture_begin_calls;
		const auto ids   = tokens(3u);
		CHECK(be->embed_tokens(ids.data(), 3u) == 0);
		st()->launch_log_count = 0;
		CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 2u, 3u) == 0);
		CHECK_EQ(s->capture_begin_calls, begins);
		const auto host = launches();
		CHECK_EQ(by_name(host, "ink2_qkrv_prep").size(), kVisits);
		CHECK_EQ(by_name(host, "ink2_attention_ind").size(), 0u);
		CHECK(be->sync() == 0);
	}

	be.reset();
	CHECK_EQ(s->live_graph_execs, 0);
	CHECK_EQ(s->live_graphs, 0);
	CHECK_EQ(s->graph_bad_destroys, 0);
	CHECK_EQ(s->active_allocs, 0);
	std::printf("  [PASS] graph decode: one capture, %d replays at 1 graph launch + %zu eager launches per token\n",
		    9, kEagerHead + kEagerTail);
}

/* A replay is only valid if the recording baked in nothing that changes with the position. */
void test_graph_recording_is_position_independent()
{
	ScopedGraphEnv on(nullptr);
	g_mock.reset_state();
	auto be = make_graph_ready(1u);
	CHECK(be != nullptr);
	const mock_hip_state *s = st();
	st()->graph_node_log_count = 0;
	CHECK_EQ(decode_token(*be, 0u, 0u), 0);
	const auto first = graph_nodes();
	CHECK_EQ(first.size(), 325u);

	be->reset_slot(0u); /* drops the graph: the next token records the forward again, at another position */
	CHECK_EQ(s->live_graph_execs, 0);
	st()->graph_node_log_count = 0;
	CHECK_EQ(decode_token(*be, 0u, 5u), 0);
	const auto second = graph_nodes();
	CHECK_EQ(s->captures, 2);
	CHECK_EQ(second.size(), first.size());
	for (size_t i = 0u; i < first.size(); i++) {
		CHECK(first[i].name == second[i].name);
		CHECK_EQ(first[i].n_args, second[i].n_args);
		for (int k = 0; k < 3; k++) {
			CHECK_EQ(first[i].g[k], second[i].g[k]);
			CHECK_EQ(first[i].b[k], second[i].b[k]);
		}
		for (int k = 0; k < first[i].n_args; k++)
			CHECK_EQ(first[i].a[k], second[i].a[k]);
	}
	std::printf("  [PASS] graph recording: %zu nodes identical when captured at position 0 and at position 5\n",
		    first.size());
}

/* Every event that can change a buffer, weight or kernel choice a graph froze destroys all graphs. */
void test_graph_invalidation()
{
	ScopedGraphEnv on(nullptr);
	g_mock.reset_state();
	auto be = make_ready(2u);
	CHECK(be != nullptr);
	const mock_hip_state *s = st();
	int captures = 0;
	/* A decode step on `slot` that must (re)record the forward. */
	auto capture = [&](uint32_t slot) {
		CHECK_EQ(decode_token(*be, slot, 0u), 0);
		captures++;
		CHECK_EQ(s->captures, captures);
		CHECK(s->live_graph_execs >= 1);
	};
	auto all_destroyed = [&]() {
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(s->live_graphs, 0);
		CHECK_EQ(s->graph_bad_destroys, 0);
	};

	capture(0u);
	capture(1u);
	CHECK_EQ(s->live_graph_execs, 2);

	be->reset_slot(1u); /* a slot's state was rewritten: every graph goes, not only its own */
	all_destroyed();
	capture(0u);

	be->reset_state();
	all_destroyed();
	capture(1u);

	CHECK(be->set_matmul_path(MatmulPath::Scalar) == 0); /* another kernel family */
	all_destroyed();
	capture(0u);

	/* The per-slot state arenas are reallocated. */
	CHECK(be->alloc_state_paged(kv_cfg(2u)) == 0);
	all_destroyed();
	capture(0u);

	/* The token scratch regrows past its capacity: every scratch pointer a graph froze moved. */
	{
		const auto big = tokens(kScratchGrainRows + 1u);
		CHECK(be->embed_tokens(big.data(), kScratchGrainRows + 1u) == 0);
		all_destroyed();
		capture(0u);
	}

	/* A new model replaces the weights (and with them the state arenas). */
	CHECK(be->load_model(*g_env->model.store, g_env->model.cfg, 0u, kLayers, true, true) == 0);
	all_destroyed();
	CHECK(be->alloc_state_paged(kv_cfg(1u)) == 0);
	capture(0u);

	be.reset();
	all_destroyed();
	CHECK_EQ(s->active_allocs, 0);
	std::printf("  [PASS] graph invalidation: slot / state reset, matmul path, state, scratch, model reload, teardown\n");
}

/* A failed capture, instantiate or launch never fails inference: the token runs eagerly and nothing leaks. */
void test_graph_eager_fallback()
{
	EagerToken eager;
	CHECK(eager_token(eager));
	struct Case {
		const char *name;
		int mock_hip_state::*knob;
		int                  captures; /* completed captures the injected failure still allows */
	};
	const Case cases[] = {
		{"hipStreamBeginCapture", &mock_hip_state::fail_capture, 0},
		{"hipStreamEndCapture", &mock_hip_state::fail_end_capture, 0},
		{"hipGraphInstantiate", &mock_hip_state::fail_instantiate, 1},
		{"hipGraphLaunch", &mock_hip_state::fail_graph_launch, 1},
	};
	ScopedGraphEnv on(nullptr);
	for (const Case &c : cases) {
		g_mock.reset_state();
		auto be = make_graph_ready(1u);
		CHECK(be != nullptr);
		const mock_hip_state *s = st();
		st()->*(c.knob)         = 1;
		st()->launch_log_count  = 0;
		const int l0            = s->launch_count;
		CHECK_EQ(decode_token(*be, 0u, 0u), 0);
		CHECK_EQ(s->captures, c.captures);
		CHECK_EQ(s->live_graphs, 0);
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(s->capture_active, 0);
		CHECK_EQ(s->graph_bad_destroys, 0);
		/* The whole token ran for real, through the indirect kernels the failed graph would have replayed. */
		CHECK_EQ(static_cast<size_t>(s->launch_count - l0), eager.launches.size());
		const auto host = launches();
		CHECK_EQ(by_name(host, "ink2_attention_ind").size(), kVisits);
		CHECK_EQ(by_name(host, "ink2_qkrv_kv_commit_ind").size(), kVisits);
		CHECK_EQ(s->pending_async_ops, 0);

		/* Later tokens do not retry the capture on every step. */
		const int begins = s->capture_begin_calls;
		CHECK_EQ(decode_token(*be, 0u, 1u), 0);
		CHECK_EQ(s->capture_begin_calls, begins);
		CHECK_EQ(s->live_graph_execs, 0);

		/* A new request (the slot is reset) tries again, and succeeds once the runtime does. */
		st()->*(c.knob) = 0;
		be->reset_slot(0u);
		const int captures = s->captures;
		CHECK_EQ(decode_token(*be, 0u, 0u), 0);
		CHECK_EQ(s->captures, captures + 1);
		CHECK_EQ(s->live_graph_execs, 1);
		CHECK_EQ(s->illegal_capture_ops, 0);
		be.reset();
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(s->active_allocs, 0);
	}

	/* A replay that fails to launch drops its graph and runs that token eagerly. */
	g_mock.reset_state();
	{
		auto be = make_graph_ready(1u);
		CHECK(be != nullptr);
		const mock_hip_state *s = st();
		CHECK_EQ(decode_token(*be, 0u, 0u), 0);
		CHECK_EQ(s->live_graph_execs, 1);
		st()->fail_graph_launch = 1;
		st()->launch_log_count  = 0;
		const int l0            = s->launch_count;
		CHECK_EQ(decode_token(*be, 0u, 1u), 0);
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(static_cast<size_t>(s->launch_count - l0), eager.launches.size());
		CHECK_EQ(s->graph_bad_destroys, 0);
	}
	CHECK_EQ(st()->active_allocs, 0);
	std::printf("  [PASS] graph fallback: capture / end-capture / instantiate / launch failures run eagerly with rc 0\n");
}

/* Graphs stay off when asked to and when the HSACO or device memory lacks what they need. */
void test_graph_disabled_and_missing_kernels()
{
	EagerToken eager;
	CHECK(eager_token(eager));

	/* Decodes one token and checks it ran the ordinary eager kernels, with no capture attempt. */
	auto expect_eager_token = [&](ComputeBackend &be, uint32_t pos) {
		st()->launch_log_count = 0;
		const int begins       = st()->capture_begin_calls;
		CHECK_EQ(decode_token(be, 0u, pos), 0);
		CHECK_EQ(st()->capture_begin_calls, begins);
		CHECK_EQ(st()->live_graph_execs, 0);
		const auto host = launches();
		CHECK_EQ(host.size(), eager.launches.size());
		for (size_t i = 0u; i < host.size(); i++)
			CHECK(host[i].name == eager.launches[i].name);
	};

	/* 1. CINDER_NO_HIP_GRAPH=1: eager kernels and no step buffer; "0" does not disable. */
	{
		ScopedGraphEnv off("1");
		g_mock.reset_state();
		auto be = make_graph_ready(1u);
		CHECK(be != nullptr);
		expect_eager_token(*be, 0u);
		expect_eager_token(*be, 1u);
		CHECK_EQ(st()->captures, 0);
		CHECK_EQ(st()->graph_launches, 0);
	}
	CHECK_EQ(st()->active_allocs, 0);
	{
		ScopedGraphEnv zero("0");
		g_mock.reset_state();
		auto be = make_graph_ready(1u);
		CHECK(be != nullptr);
		CHECK_EQ(decode_token(*be, 0u, 0u), 0);
		CHECK_EQ(st()->captures, 1);
	}

	ScopedGraphEnv on(nullptr);

	/* 2. An HSACO without the indirect decode kernels: graphs are off, inference runs on the eager kernels. */
	std::vector<int> ind_slots;
	g_mock.reset_state();
	{
		auto be = make_backend();
		CHECK(be != nullptr);
		for (int i = 0; i < st()->get_fn_calls; i++) {
			if (is_indirect_kernel(g_mock.function_name(i)))
				ind_slots.push_back(i);
		}
	}
	CHECK_EQ(ind_slots.size(), 2u); /* the fused commit and the attention */
	for (int slot : ind_slots) {
		g_mock.reset_state();
		st()->fail_get_fn_index = slot;
		auto be = make_backend();
		CHECK(be != nullptr);
		CHECK(be->load_model(*g_env->model.store, g_env->model.cfg, 0u, kLayers, true, true) == 0);
		CHECK(be->alloc_state_paged(kv_cfg(2u)) == 0);
		CHECK(be->set_matmul_path(MatmulPath::Scalar) == 0);
		expect_eager_token(*be, 0u);
		be.reset();
		CHECK_EQ(st()->active_allocs, 0);
	}

	/* 3. The step buffer is the last allocation of backend creation: when it fails, graphs are off, nothing leaks. */
	g_mock.reset_state();
	{
		auto be = make_backend();
		CHECK(be != nullptr);
	}
	const int creation_mallocs = st()->malloc_count;
	g_mock.reset_state();
	st()->fail_malloc_after = creation_mallocs - 1;
	{
		auto be = make_backend();
		CHECK(be != nullptr);
		st()->fail_malloc_after = -1;
		CHECK_EQ(st()->active_allocs, eager.created_allocs);
		CHECK(be->load_model(*g_env->model.store, g_env->model.cfg, 0u, kLayers, true, true) == 0);
		CHECK(be->alloc_state_paged(kv_cfg(2u)) == 0);
		CHECK(be->set_matmul_path(MatmulPath::Scalar) == 0);
		expect_eager_token(*be, 0u);
	}
	CHECK_EQ(st()->active_allocs, 0);
	std::printf("  [PASS] graph off: CINDER_NO_HIP_GRAPH, missing indirect kernels, step buffer allocation failure\n");
}

/*
 * EngineOptions::enable_hip_graph (cinder-infer / cinder-serve --no-hip-graph) is applied to the backends of the
 * engine it belongs to: it never goes through the process environment, so it cannot leak into another engine.
 */
void test_graph_scheduler_single_hip()
{
	ScopedGraphEnv on(nullptr);
	EngineOptions opts{};
	opts.model_path         = g_env->model.file.path;
	opts.mode               = ExecMode::SingleHip;
	opts.context_len        = 48u;
	opts.prefill_chunk      = 5u;
	opts.prefix_cache_slots = 0u;
	opts.hip_lib_path       = g_env->lib;
	opts.hsaco_path         = g_env->hsaco.path;
	opts.matmul_path        = MatmulPath::Scalar;
	CHECK(opts.enable_hip_graph); /* graphs are on unless asked otherwise */

	/* --no-hip-graph is one of the shared engine flags of both CLIs. */
	EngineOptions off = opts;
	{
		cli::EngineCliState cli_state;
		const char *argv[] = {"prog", "--no-hip-graph"};
		int         i      = 1;
		CHECK_EQ(cli::try_parse_engine_flag(2, const_cast<char **>(argv), i, off, cli_state), 1);
		CHECK(!off.enable_hip_graph);
		CHECK(opts.enable_hip_graph);
	}
	const std::vector<int32_t> prompt = tokens(7u);
	std::string err;

	/* 1. Graphs off: nothing is captured, every token takes the eager kernels, the environment is untouched. */
	g_mock.reset_state();
	{
		DualGpuEngine eng;
		const int rc = eng.init(off, &err);
		if (rc != 0)
			std::fprintf(stderr, "  init: %s\n", err.c_str());
		CHECK_EQ(rc, 0);
		RunStats stats;
		CHECK_EQ(eng.generate(prompt, 4u, stats, nullptr, &err), 0);
		CHECK(stats.generated_tokens >= 3u);
		CHECK_EQ(st()->capture_begin_calls, 0);
		CHECK_EQ(st()->graph_launches, 0);
		CHECK(!by_name(launches(), "ink2_attention").empty());
		CHECK(by_name(launches(), "ink2_attention_ind").empty());
	}
	CHECK(std::getenv(kHipGraphDisableEnv) == nullptr);
	CHECK(!hip_graph_disabled_by_env());
	CHECK_EQ(st()->active_allocs, 0);

	/* 2. The next engine of the process, left at the default, runs its decode steps through one recorded graph. */
	g_mock.reset_state();
	{
		DualGpuEngine eng;
		const int rc = eng.init(opts, &err);
		if (rc != 0)
			std::fprintf(stderr, "  init: %s\n", err.c_str());
		CHECK_EQ(rc, 0);
		RunStats stats;
		CHECK_EQ(eng.generate(prompt, 4u, stats, nullptr, &err), 0);
		CHECK(stats.generated_tokens >= 3u);
		CHECK(st()->captures >= 1);
		CHECK(st()->graph_launches > st()->captures); /* later decode steps replay instead of recording */
		CHECK_EQ(st()->illegal_capture_ops, 0);
	}
	CHECK_EQ(st()->live_graph_execs, 0);
	CHECK_EQ(st()->active_allocs, 0);

	/* 3. Engines of both settings alive at once each keep their own. */
	g_mock.reset_state();
	{
		DualGpuEngine eng_off;
		DualGpuEngine eng_on;
		CHECK_EQ(eng_off.init(off, &err), 0);
		CHECK_EQ(eng_on.init(opts, &err), 0);
		RunStats stats_on;
		CHECK_EQ(eng_on.generate(prompt, 4u, stats_on, nullptr, &err), 0);
		const int captures = st()->captures;
		const int replays  = st()->graph_launches;
		CHECK(captures >= 1);
		RunStats stats_off;
		CHECK_EQ(eng_off.generate(prompt, 4u, stats_off, nullptr, &err), 0);
		CHECK_EQ(st()->captures, captures); /* the engine with graphs off neither recorded nor replayed */
		CHECK_EQ(st()->graph_launches, replays);
		CHECK(!by_name(launches(), "ink2_attention").empty());
	}
	CHECK_EQ(st()->live_graph_execs, 0);
	CHECK_EQ(st()->active_allocs, 0);
	std::printf("  [PASS] scheduler: enable_hip_graph is per engine (--no-hip-graph keeps it eager, the next engine replays)\n");
}

/* ComputeBackend::set_hip_graph_enabled on the Inkling 2 backend: per backend, destroys graphs when switched off. */
void test_graph_per_backend_switch()
{
	EagerToken eager;
	CHECK(eager_token(eager));

	ScopedGraphEnv on(nullptr);
	g_mock.reset_state();
	auto off  = make_graph_ready(1u);
	auto live = make_graph_ready(1u);
	CHECK(off != nullptr && live != nullptr);
	const mock_hip_state *s = st();

	off->set_hip_graph_enabled(false);
	CHECK(std::getenv(kHipGraphDisableEnv) == nullptr);
	st()->launch_log_count = 0;
	CHECK_EQ(decode_token(*off, 0u, 0u), 0);
	CHECK_EQ(s->capture_begin_calls, 0);
	CHECK_EQ(launches().size(), eager.launches.size());

	/* Another backend of the process still records and replays. */
	CHECK_EQ(decode_token(*live, 0u, 0u), 0);
	CHECK_EQ(s->captures, 1);
	CHECK_EQ(s->live_graph_execs, 1);
	CHECK_EQ(decode_token(*live, 0u, 1u), 0);
	CHECK_EQ(s->captures, 1);
	CHECK_EQ(s->graph_launches, 2);

	/* Switching it off destroys its graph and returns it to the eager kernels; the other one is untouched. */
	live->set_hip_graph_enabled(false);
	CHECK_EQ(s->live_graph_execs, 0);
	CHECK_EQ(s->live_graphs, 0);
	CHECK_EQ(s->graph_bad_destroys, 0);
	st()->launch_log_count = 0;
	const int begins = s->capture_begin_calls;
	CHECK_EQ(decode_token(*live, 0u, 2u), 0);
	CHECK_EQ(s->capture_begin_calls, begins);
	CHECK_EQ(launches().size(), eager.launches.size());

	/* Switching the first one on records its own graph. */
	off->set_hip_graph_enabled(true);
	CHECK_EQ(decode_token(*off, 0u, 1u), 0);
	CHECK_EQ(s->captures, 2);
	CHECK_EQ(s->live_graph_execs, 1);
	CHECK(std::getenv(kHipGraphDisableEnv) == nullptr);

	live.reset();
	off.reset();
	CHECK_EQ(s->live_graph_execs, 0);
	CHECK_EQ(s->graph_bad_destroys, 0);
	CHECK_EQ(s->active_allocs, 0);
	std::printf("  [PASS] graph switch: set_hip_graph_enabled is per backend, off destroys graphs, on records again\n");
}

/* -------------------------------------------------------------------------- */
/* 10. Paged / quantized KV, copy-on-write prefix blocks, state snapshots        */
/* -------------------------------------------------------------------------- */

struct KvTypeCase {
	const char *name;
	KvCacheType k, v;
};

/* Plain, quantized and mixed cache types: K and V choose their row format independently. */
const KvTypeCase kKvTypeCases[] = {
	{"f16", KvCacheType::F16, KvCacheType::F16},
	{"q8_0", KvCacheType::Q8_0, KvCacheType::Q8_0},
	{"q4_0", KvCacheType::Q4_0, KvCacheType::Q4_0},
	{"k=q8_0 v=q4_0", KvCacheType::Q8_0, KvCacheType::Q4_0},
	{"k=f16 v=q8_0", KvCacheType::F16, KvCacheType::Q8_0},
	{"bf16", KvCacheType::BF16, KvCacheType::BF16},
	{"f8_e4m3", KvCacheType::F8_E4M3, KvCacheType::F8_E4M3},
	{"tq4", KvCacheType::TQ4, KvCacheType::TQ4},
	{"tq3", KvCacheType::TQ3, KvCacheType::TQ3},
	{"k=tq4 v=tq3", KvCacheType::TQ4, KvCacheType::TQ3},
};
constexpr size_t kKvTypeCaseCount = sizeof(kKvTypeCases) / sizeof(kKvTypeCases[0]);

/* The launches of one decode token of `slot` at `pos`. */
bool decode_launches(ComputeBackend &be, uint32_t slot, uint32_t pos, std::vector<Launch> &out)
{
	st()->launch_log_count = 0;
	REQUIRE_EQ(decode_token(be, slot, pos), 0);
	out = launches();
	return true;
}

/* Entry `i` of the device block table that starts at `base` (the mock's device pointers are host pointers). */
uint32_t table_entry(unsigned long long base, size_t i)
{
	return static_cast<const uint32_t *>(dev_ptr(base))[i];
}

/* Host-to-device copies since copy-log entry `from` that land inside [base, base + bytes). */
std::vector<mock_hip_copy_record> copies_into(int from, unsigned long long base, size_t bytes)
{
	std::vector<mock_hip_copy_record> out;
	const mock_hip_state             *s = st();
	for (int i = from; i < s->copy_log_count; i++) {
		const mock_hip_copy_record &r = s->copy_log[i];
		const unsigned long long    d = addr(r.dst);
		if (r.kind == MOCK_HIP_COPY_H2D && d >= base && d < base + bytes)
			out.push_back(r);
	}
	return out;
}

void fill_pattern(unsigned long long a, size_t n, uint32_t tag)
{
	auto    *p = static_cast<uint8_t *>(dev_ptr(a));
	uint32_t x = 0x9E3779B9u * (tag + 1u);
	for (size_t i = 0u; i < n; i++) {
		x    = x * 1664525u + 1013904223u;
		p[i] = static_cast<uint8_t>(x >> 24);
	}
}

struct PoolCounters {
	int launches, copies;
};

PoolCounters device_work() { return {st()->launch_count, st()->memcpy_count + st()->memset_count}; }

bool same_pool(const KvPoolStats &a, const KvPoolStats &b)
{
	return a.used_blocks == b.used_blocks && a.free_blocks == b.free_blocks && a.warm_blocks == b.warm_blocks &&
	       a.shared_block_hits == b.shared_block_hits;
}

/* Per visit: the K / V arrays (shared by every slot), the slot's convolution arena and the block table base. */
struct SlotView {
	std::vector<unsigned long long> kcache, vcache, hist;
	unsigned long long              table = 0u;
};

bool slot_view_of(const std::vector<Launch> &all, const KvCtx &c, uint32_t slot, SlotView &out)
{
	const auto layers = visit_layers();
	const auto att    = by_name(all, "ink2_attention");
	const auto cv     = by_name(all, "ink2_conv");
	REQUIRE_EQ(att.size(), layers.size());
	REQUIRE_EQ(cv.size(), 4u * layers.size());
	out = SlotView{};
	for (size_t v = 0u; v < layers.size(); v++) {
		out.kcache.push_back(att[v]->a[attn::KCache]);
		out.vcache.push_back(att[v]->a[attn::VCache]);
		out.hist.push_back(cv[4u * v]->a[3]); /* the K convolution history opens the visit's arena */
		if (out.table == 0u && c.ring_blocks(layers[v]) == 0u)
			out.table = table_base_of(view_of(*att[v]), c, slot);
	}
	REQUIRE(out.table != 0u);
	return true;
}

/* Physical block holding position `p` of `slot` in a visit of `layer`, from the geometry alone. */
uint32_t phys_of(const SlotView &sv, const KvCtx &c, uint32_t layer, uint32_t slot, uint32_t p)
{
	const uint32_t ring = c.ring_blocks(layer);
	if (ring != 0u)
		return slot * ring + (p >> 4) % ring;
	return table_entry(sv.table, static_cast<size_t>(slot) * c.blocks_per_slot() + (p >> 4));
}

/* Row of position `p`, head `g` in a [block][Hkv][16 rows][row bytes] array. */
const uint8_t *row_at(unsigned long long array, uint32_t phys, uint32_t g, uint32_t p, uint32_t row_bytes)
{
	return static_cast<const uint8_t *>(dev_ptr(array)) +
	       ((static_cast<size_t>(phys) * kHkv + g) * 16u + (p & 15u)) * row_bytes;
}

/*
 * Every K / V row and convolution history a snapshot carries equals the device bytes of `slot`. Rows of a full
 * visit below `skip_blocks` blocks live in blocks shared with other slots and are not compared.
 */
bool snapshot_matches_device(const StateSnapshot &snap, const Inkling2SnapshotLayout &lay, const SlotView &arr,
			     const std::vector<unsigned long long> &hist, const KvCtx &c, uint32_t slot,
			     uint32_t skip_blocks)
{
	const auto     layers = visit_layers();
	const uint8_t *pl     = snap.payload.data();
	for (const Inkling2SnapshotVisit &e : lay.visits) {
		for (uint32_t i = 0u; i < e.n_rows; i++) {
			const uint32_t p = e.pos_start + i;
			if (!e.swa && p < skip_blocks * 16u)
				continue;
			const uint32_t phys = phys_of(arr, c, layers[e.visit], slot, p);
			REQUIRE(phys != kInvalidKvBlock);
			for (uint32_t g = 0u; g < kHkv; g++) {
				const size_t row = static_cast<size_t>(i) * kHkv + g;
				REQUIRE(std::memcmp(pl + e.k_offset + row * c.row_k(),
						    row_at(arr.kcache[e.visit], phys, g, p, c.row_k()), c.row_k()) == 0);
				REQUIRE(std::memcmp(pl + e.v_offset + row * c.row_v(),
						    row_at(arr.vcache[e.visit], phys, g, p, c.row_v()), c.row_v()) == 0);
			}
		}
		REQUIRE(std::memcmp(pl + e.conv_offset, dev_ptr(hist[e.visit]), lay.conv_bytes) == 0);
	}
	return true;
}

void test_paged_kv_geometry_across_types()
{
	Model m32;
	CHECK(m32.open(kGeoHd32));
	const auto layers = visit_layers();
	for (const KvTypeCase &t : kKvTypeCases) {
		for (const uint32_t pool_tokens : {0u, 48u, 80u}) {
			KvCtx c;
			c.hd          = kHd32;
			c.k           = t.k;
			c.v           = t.v;
			c.slots       = 2u;
			c.pool_tokens = pool_tokens;
			g_mock.reset_state();
			auto be = make_ready_cfg(m32, c.cfg());
			CHECK(be != nullptr);
			const KvPoolStats ps = be->kv_pool_stats();
			CHECK_EQ(ps.total_blocks, c.pool_blocks());
			CHECK_EQ(static_cast<int>(ps.kv_type_k), static_cast<int>(t.k));
			CHECK_EQ(static_cast<int>(ps.kv_type_v), static_cast<int>(t.v));

			std::vector<Launch> all;
			CHECK(decode_launches(*be, 1u, 0u, all));
			const auto com = by_name(all, "ink2_qkrv_kv_commit");
			const auto att = by_name(all, "ink2_attention");
			CHECK_EQ(com.size(), layers.size());
			CHECK_EQ(att.size(), layers.size());
			CHECK(!is_swa_layer(layers[1]));
			const unsigned long long table_base = table_base_of(view_of(*com[1]), c, 1u);
			CHECK_EQ(alloc_bytes(table_base), static_cast<size_t>(c.slots) * c.blocks_per_slot() * 4u);
			for (size_t v = 0u; v < layers.size(); v++) {
				const KvView w = view_of(*com[v]);
				CHECK(check_kv_view(w, c, layers[v], 1u, table_base));
				CHECK(check_kv_view(view_of(*att[v]), c, layers[v], 1u, table_base));
				/* blocks x kv heads x 16 rows x row bytes, separately for K and V */
				CHECK_EQ(alloc_bytes(w.kcache), c.array_bytes(layers[v], c.row_k()));
				CHECK_EQ(alloc_bytes(w.vcache), c.array_bytes(layers[v], c.row_v()));
			}
		}
	}
	std::printf("  [PASS] paged KV geometry: %zu K / V type pairs x 3 pool sizes (array and table sizes, row formats)\n",
		    kKvTypeCaseCount);
}

void test_chunk_commit_window_on_sliding_rings()
{
	Model m32;
	CHECK(m32.open(kGeoHd32));
	const auto layers = visit_layers();
	for (const size_t ti : {size_t{0}, size_t{3}}) {
		const KvTypeCase &t = kKvTypeCases[ti];
		g_mock.reset_state();
		KvCtx c;
		c.hd      = kHd32;
		c.k       = t.k;
		c.v       = t.v;
		c.max_seq = 80u; /* 5 blocks per slot: a sliding visit's ring is 2 blocks = 32 rows */
		auto be = make_ready_cfg(m32, c.cfg());
		CHECK(be != nullptr);
		const uint32_t n   = 40u;
		const auto     ids = tokens(n);
		st()->launch_log_count = 0;
		CHECK(be->embed_tokens(ids.data(), n) == 0);
		CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 0u, n) == 0);
		auto       all = launches();
		const auto com = by_name(all, "ink2_kv_commit");
		CHECK_EQ(com.size(), layers.size());
		const unsigned long long words = std::max(c.row_k(), c.row_v()) / 2u;
		for (size_t v = 0u; v < layers.size(); v++) {
			const bool               swa   = is_swa_layer(layers[v]);
			const unsigned long long first = swa ? n - 32u : 0u; /* a 40-token chunk overruns a 32-row ring by 8 rows */
			CHECK_EQ(c.ring_blocks(layers[v]), swa ? 2u : 0u);
			CHECK_EQ(com[v]->a[kvc::T0], first);
			CHECK_EQ(com[v]->a[kvc::NWrite], n - first);
			CHECK_EQ(com[v]->g[0], ((n - first) * kHkv * words + 255u) / 256u);
		}
		/* The next chunk reads everything before it from the cache and stages only its own rows. */
		st()->launch_log_count = 0;
		CHECK(be->embed_tokens(ids.data(), 8u) == 0);
		CHECK(be->run_layer_range_slot(0u, kLayers, 0u, n, 8u) == 0);
		all            = launches();
		const auto att = by_name(all, "ink2_attention");
		CHECK_EQ(att.size(), layers.size());
		for (const Launch *a : att) {
			CHECK_EQ(a->a[attn::Pos], n);
			CHECK_EQ(a->a[attn::CacheEnd], n);
		}
	}
	std::printf("  [PASS] chunk commit: a chunk longer than a sliding ring writes only the ring's newest rows\n");
}

void test_block_table_upload_and_growth()
{
	g_mock.reset_state();
	KvCtx c;
	c.slots   = 2u;
	c.max_seq = 48u; /* 3 blocks per slot, a pool of 6 */
	auto be = make_ready_cfg(g_env->model, c.cfg());
	CHECK(be != nullptr);
	const mock_hip_state *s      = st();
	const size_t          stride = c.blocks_per_slot();
	const size_t          bytes  = c.slots * stride * 4u;

	/* A pass over sliding visits only has no table to maintain: no block is taken, nothing is uploaded. */
	const int32_t tok = 11;
	CHECK(be->embed_tokens(&tok, 1u) == 0);
	int mark = s->copy_log_count;
	CHECK(be->run_layer_range_slot(0u, 1u, 0u, 0u, 1u) == 0);
	CHECK_EQ(be->kv_pool_stats().used_blocks, 0u);
	CHECK_EQ(s->copy_log_count, mark);

	std::vector<Launch> all;
	mark = s->copy_log_count;
	CHECK(decode_launches(*be, 0u, 0u, all));
	const auto com0 = by_name(all, "ink2_qkrv_kv_commit");
	CHECK(com0.size() > 1u && !is_swa_layer(visit_layers()[1]));
	const unsigned long long base = table_base_of(view_of(*com0[1]), c, 0u);
	/* A fresh table is unmapped; the first token maps block 0 of slot 0 with one 4-byte copy ahead of the forward. */
	auto up = copies_into(mark, base, bytes);
	CHECK_EQ(up.size(), 1u);
	CHECK_EQ(up[0].bytes, 4u);
	CHECK_EQ(addr(up[0].dst), base);
	CHECK(table_entry(base, 0u) != kInvalidKvBlock);
	for (size_t i = 1u; i < c.slots * stride; i++)
		CHECK_EQ(table_entry(base, i), kInvalidKvBlock);

	/* Inside a block the table does not change, so nothing is uploaded. */
	for (uint32_t pos = 1u; pos < 16u; pos++) {
		mark = s->copy_log_count;
		CHECK(decode_launches(*be, 0u, pos, all));
		CHECK_EQ(copies_into(mark, base, bytes).size(), 0u);
	}
	/* Position 16 opens block 1: one new entry. */
	mark = s->copy_log_count;
	CHECK(decode_launches(*be, 0u, 16u, all));
	up = copies_into(mark, base, bytes);
	CHECK_EQ(up.size(), 1u);
	CHECK_EQ(up[0].bytes, 4u);
	CHECK_EQ(addr(up[0].dst), base + 4u);
	const uint32_t b0 = table_entry(base, 0u), b1 = table_entry(base, 1u);
	CHECK(b1 != kInvalidKvBlock && b1 != b0);
	/* Slot 1 owns the next row of the table. */
	mark = s->copy_log_count;
	CHECK(decode_launches(*be, 1u, 0u, all));
	up = copies_into(mark, base, bytes);
	CHECK_EQ(up.size(), 1u);
	CHECK_EQ(addr(up[0].dst), base + stride * 4u);
	const uint32_t c0 = table_entry(base, stride);
	CHECK(c0 != kInvalidKvBlock && c0 != b0 && c0 != b1);
	CHECK_EQ(be->kv_pool_stats().used_blocks, 3u);
	CHECK_EQ(table_entry(base, 2u), kInvalidKvBlock); /* slot 0's third block is not mapped yet */

	/* Releasing a slot unmaps its entries: a stale one would let the kernels read a block another slot owns. */
	be->reset_slot(0u);
	mark = s->copy_log_count;
	CHECK(decode_launches(*be, 0u, 0u, all));
	CHECK(!copies_into(mark, base, bytes).empty());
	CHECK(table_entry(base, 0u) != kInvalidKvBlock);
	CHECK_EQ(table_entry(base, 1u), kInvalidKvBlock);
	CHECK_EQ(be->kv_pool_stats().used_blocks, 2u);
	std::printf("  [PASS] block table: first mapping, growth at a block boundary, per-slot rows, entries unmapped on release\n");
}

void test_cow_prefix_sharing_and_write_guards()
{
	KvCtx c;
	c.slots   = 2u;
	c.max_seq = 48u;
	const auto   ids    = tokens(48u);
	const size_t stride = c.blocks_per_slot();
	{
		g_mock.reset_state();
		auto be = make_ready_cfg(g_env->model, c.cfg());
		CHECK(be != nullptr);
		const mock_hip_state *s = st();

		/* Slot 0 prefills 40 tokens in one chunk (blocks 0..2) and seals the two full ones. */
		st()->launch_log_count = 0;
		CHECK(be->embed_tokens(ids.data(), 40u) == 0);
		CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 0u, 40u) == 0);
		const auto all0 = launches();
		const auto att0 = by_name(all0, "ink2_attention");
		CHECK(att0.size() > 1u);
		const unsigned long long base = table_base_of(view_of(*att0[1]), c, 0u);
		CHECK_EQ(be->kv_pool_stats().used_blocks, 3u);
		CHECK(be->commit_full_kv_blocks(0u, ids.data(), 0u, 40u) == 0);
		CHECK_EQ(be->count_matching_prefix_blocks(ids.data(), 40u), 2u);
		const uint32_t sealed0 = table_entry(base, 0u), sealed1 = table_entry(base, 1u);

		/* Slot 1 pins the sealed blocks instead of recomputing them. */
		uint32_t matched = 0u;
		CHECK(be->match_and_pin_prefix_blocks(1u, ids.data(), 40u, matched) == 0);
		CHECK_EQ(matched, 32u);
		KvPoolStats ps = be->kv_pool_stats();
		CHECK_EQ(ps.shared_block_hits, 2u);
		CHECK_EQ(ps.used_blocks, 3u); /* shared, not copied */

		/* Its first forward continues at position 32: shared blocks 0 and 1 plus one private block. */
		CHECK(be->embed_tokens(&ids[32], 1u) == 0);
		CHECK(be->run_layer_range_slot(0u, kLayers, 1u, 32u, 1u) == 0);
		CHECK_EQ(be->kv_pool_stats().used_blocks, 4u);
		CHECK_EQ(table_entry(base, stride + 0u), sealed0);
		CHECK_EQ(table_entry(base, stride + 1u), sealed1);
		const uint32_t tail1 = table_entry(base, stride + 2u);
		CHECK(tail1 != kInvalidKvBlock && tail1 != table_entry(base, 2u));

		/* Sealed and shared blocks are immutable: a write into one is refused before anything is launched. */
		CHECK(be->embed_tokens(ids.data(), 4u) == 0);
		const PoolCounters work   = device_work();
		const KvPoolStats  before = be->kv_pool_stats();
		CHECK_EQ(be->run_layer_range_slot(0u, kLayers, 1u, 16u, 1u), -EINVAL); /* slot 1: shared block 1 */
		CHECK_EQ(be->run_layer_range_slot(0u, kLayers, 0u, 16u, 1u), -EINVAL); /* slot 0: its own sealed block 1 */
		CHECK_EQ(be->run_layer_range_slot(0u, kLayers, 1u, 30u, 4u), -EINVAL); /* a chunk that starts in block 1 */
		BatchItem hit[2] = {{0u, 16u}, {1u, 40u}};
		CHECK_EQ(be->run_layer_range_batched(0u, kLayers, hit, 2u), -EINVAL); /* one item writes a sealed block */
		CHECK_EQ(s->launch_count, work.launches);
		CHECK_EQ(s->memcpy_count + s->memset_count, work.copies);
		CHECK(same_pool(be->kv_pool_stats(), before));
		/* The private tail blocks stay writable. */
		CHECK(be->run_layer_range_slot(0u, kLayers, 1u, 40u, 1u) == 0);
		CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 40u, 1u) == 0);

		/* A released slot leaves its sealed blocks warm; the next request pins them again. */
		be->reset_slot(0u);
		be->reset_slot(1u);
		ps = be->kv_pool_stats();
		CHECK_EQ(ps.used_blocks, 0u);
		CHECK_EQ(ps.warm_blocks, 2u);
		matched = 0u;
		CHECK(be->match_and_pin_prefix_blocks(0u, ids.data(), 40u, matched) == 0);
		CHECK_EQ(matched, 32u);
		ps = be->kv_pool_stats();
		CHECK(ps.shared_block_hits > 2u);
		CHECK_EQ(ps.warm_blocks, 0u);
		CHECK_EQ(ps.used_blocks, 2u);
		CHECK(be->embed_tokens(&ids[32], 1u) == 0);
		CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 32u, 1u) == 0);
		CHECK_EQ(table_entry(base, 0u), sealed0); /* the device table maps the reused blocks again */
		CHECK_EQ(table_entry(base, 1u), sealed1);
		CHECK(table_entry(base, 2u) != kInvalidKvBlock);

		/* Truncating drops the blocks past the kept prefix from the pool and from the device table. */
		be->truncate_slot_kv_blocks(0u, 1u);
		CHECK_EQ(be->kv_pool_stats().used_blocks, 1u);
		CHECK(be->embed_tokens(&ids[16], 1u) == 0);
		CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 16u, 1u) == 0);
		CHECK(table_entry(base, 1u) != kInvalidKvBlock && table_entry(base, 1u) != sealed1);
		CHECK_EQ(table_entry(base, 2u), kInvalidKvBlock);
	}

	/* An exhausted pool refuses the write with nothing modified, and the preflight agrees. */
	{
		g_mock.reset_state();
		KvCtx tight   = c;
		tight.pool_tokens = 48u; /* 3 blocks shared by two slots */
		auto be = make_ready_cfg(g_env->model, tight.cfg());
		CHECK(be != nullptr);
		const mock_hip_state *s = st();
		CHECK(be->embed_tokens(ids.data(), 40u) == 0);
		CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 0u, 40u) == 0); /* takes all three */
		CHECK(be->embed_tokens(ids.data(), 1u) == 0);
		const PoolCounters work   = device_work();
		const KvPoolStats  before = be->kv_pool_stats();
		const BatchItem    need[1] = {{1u, 0u}};
		CHECK_EQ(be->run_layer_range_slot(0u, kLayers, 1u, 0u, 1u), -ENOSPC);
		CHECK_EQ(be->run_layer_range_batched(0u, kLayers, need, 1u), -ENOSPC);
		CHECK(!be->can_reserve_batch_kv_blocks(need, 1u));
		CHECK_EQ(be->reserve_batch_kv_blocks(need, 1u), -ENOSPC);
		CHECK_EQ(s->launch_count, work.launches);
		CHECK_EQ(s->memcpy_count + s->memset_count, work.copies);
		CHECK(same_pool(be->kv_pool_stats(), before));
		CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 40u, 1u) == 0); /* slot 0 still has its own blocks */
	}
	std::printf("  [PASS] CoW prefix blocks: pin / share / seal / warm reuse / truncate, write guards, -ENOSPC without mutation\n");
}

void test_expert_split_begin_write_guards()
{
	Model m;
	CHECK(m.open(kGeoDefault));
	ExpertPair p;
	CHECK(make_expert_pair(m, 4u, 8u, 0u, 4u, false, p));
	ComputeBackend           &prim = *p.primary;
	macrdna_metal_buf_t *const slab = p.slab.buf();
	constexpr uint32_t        n    = 2u;
	const auto                toks = tokens(n);
	const auto                ids  = tokens(32u);
	uint32_t                  active = 0u;

	/* Visit 0 is a sliding layer; its finish leaves the cursor before visit 1, the first table-addressed one. */
	CHECK(prim.embed_tokens(toks.data(), n) == 0);
	CHECK(prim.run_layer_split_moe_begin_slot(0u, 0u, 3u, n, 0u, 4u, slab, kInOff, kRouteOff, true, &active) == 0);
	CHECK(prim.run_layer_split_moe_local(0u, n) == 0);
	CHECK(prim.run_layer_split_moe_finish(0u, n, nullptr, kOutOff, false, true) == 0);
	CHECK(prim.run_layer_split_moe_begin_slot(1u, 0u, 3u, n, 0u, 4u, slab, kInOff, kRouteOff, true, &active) == 0);
	CHECK_EQ(prim.kv_pool_stats().used_blocks, 1u); /* block 0 of slot 0 now exists ... */
	CHECK(prim.commit_full_kv_blocks(0u, ids.data(), 0u, 16u) == 0); /* ... and is sealed */

	const PoolCounters work = device_work();
	CHECK_EQ(prim.run_layer_split_moe_begin_slot(1u, 0u, 3u, n, 0u, 4u, slab, kInOff, kRouteOff, true, &active),
		 -EINVAL);
	const BatchItem hit[2] = {{0u, 3u}, {1u, 3u}};
	CHECK_EQ(prim.run_layer_split_moe_begin_batched(1u, hit, 2u, 0u, 4u, slab, kInOff, kRouteOff, true, &active),
		 -EINVAL);
	CHECK_EQ(st()->launch_count, work.launches);
	CHECK_EQ(st()->memcpy_count + st()->memset_count, work.copies);
	/* The guard is per slot: slot 1 has no sealed block. */
	CHECK(prim.run_layer_split_moe_begin_slot(1u, 1u, 3u, n, 0u, 4u, slab, kInOff, kRouteOff, true, &active) == 0);
	CHECK_EQ(prim.kv_pool_stats().used_blocks, 2u);
	std::printf("  [PASS] expert-split begin: writes into sealed blocks are refused (slot and batched entry points)\n");
}

void test_state_snapshots()
{
	Model m32;
	CHECK(m32.open(kGeoHd32));
	const auto     layers = visit_layers();
	const auto     sched  = inkling2_visit_schedule(m32.cfg);
	const auto     ids    = tokens(48u);
	const uint32_t n      = 40u;
	const size_t   conv   = static_cast<size_t>(2u * kHkv * kHd32 + 2u * kD) * (kConv - 1u) * 4u;
	for (const KvTypeCase &t : kKvTypeCases) {
		g_mock.reset_state();
		KvCtx c;
		c.hd      = kHd32;
		c.k       = t.k;
		c.v       = t.v;
		c.slots   = 2u;
		c.max_seq = 48u;
		auto be = make_ready_cfg(m32, c.cfg());
		CHECK(be != nullptr);
		const mock_hip_state *s      = st();
		const size_t          stride = c.blocks_per_slot();

		/* Slot 1's convolution arena first (then released); slot 0 prefills 40 tokens and seals its full blocks. */
		std::vector<Launch> all;
		CHECK(decode_launches(*be, 1u, 0u, all));
		SlotView sv1;
		CHECK(slot_view_of(all, c, 1u, sv1));
		be->reset_slot(1u);
		st()->launch_log_count = 0;
		CHECK(be->embed_tokens(ids.data(), n) == 0);
		CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 0u, n) == 0);
		all = launches();
		SlotView sv0;
		CHECK(slot_view_of(all, c, 0u, sv0));
		CHECK(be->commit_full_kv_blocks(0u, ids.data(), 0u, n) == 0);

		/* The mock runs no kernel: seed the K / V arrays and both convolution histories with patterns. */
		for (size_t v = 0u; v < layers.size(); v++) {
			const uint32_t tag = static_cast<uint32_t>(v);
			fill_pattern(sv0.kcache[v], alloc_bytes(sv0.kcache[v]), 100u + tag);
			fill_pattern(sv0.vcache[v], alloc_bytes(sv0.vcache[v]), 200u + tag);
			fill_pattern(sv0.hist[v], conv, 300u + tag);
			fill_pattern(sv1.hist[v], conv, 400u + tag);
		}

		/* Capture: header, size, every K / V row (token-major) and convolution history of the slot. */
		StateSnapshot snap;
		CHECK(be->capture_state_snapshot_slot(0u, n, 0u, snap) == 0);
		Inkling2SnapshotLayout lay;
		CHECK(inkling2_snapshot_layout(m32.cfg, sched, 0u, kLayers, n, t.k, t.v, lay) == 0);
		CHECK_EQ(lay.conv_bytes, conv);
		CHECK_EQ(snap.seq_len, n);
		CHECK_EQ(snap.payload.size(), lay.total_bytes);
		StateSnapshotHeader hdr{};
		std::memcpy(&hdr, snap.payload.data(), sizeof(hdr));
		CHECK(hdr.magic == kSnapMagicHip && hdr.version == 2u && hdr.layer_start == 0u && hdr.layer_end == kLayers &&
		      hdr.seq_len == n && hdr.kv_type_k == static_cast<uint32_t>(t.k) &&
		      hdr.kv_type_v == static_cast<uint32_t>(t.v));
		CHECK(snapshot_matches_device(snap, lay, sv0, sv0.hist, c, 0u, 0u));

		/* Cold restore into slot 1: its rows and history equal the snapshot's. */
		CHECK(be->restore_state_snapshot_slot(1u, snap, n, 0u) == 0);
		CHECK(decode_launches(*be, 1u, n, all)); /* the next token uploads slot 1's table row */
		CHECK(snapshot_matches_device(snap, lay, sv0, sv1.hist, c, 1u, 0u));

		/* Shared restore: slot 1 pins slot 0's sealed blocks and only the private tail is written. */
		be->reset_slot(1u);
		uint32_t matched = 0u;
		CHECK(be->match_and_pin_prefix_blocks(1u, ids.data(), n, matched) == 0);
		CHECK_EQ(matched, 32u);
		const uint32_t shared[2] = {table_entry(sv0.table, 0u), table_entry(sv0.table, 1u)};
		for (size_t v = 0u; v < layers.size(); v++) { /* poison them: a restore that touched them would erase it */
			if (c.ring_blocks(layers[v]) != 0u)
				continue;
			for (const uint32_t blk : shared) {
				std::memset(static_cast<uint8_t *>(dev_ptr(sv0.kcache[v])) + static_cast<size_t>(blk) * kHkv * 16u * c.row_k(),
					    0xEE, static_cast<size_t>(kHkv) * 16u * c.row_k());
				std::memset(static_cast<uint8_t *>(dev_ptr(sv0.vcache[v])) + static_cast<size_t>(blk) * kHkv * 16u * c.row_v(),
					    0xEE, static_cast<size_t>(kHkv) * 16u * c.row_v());
			}
		}
		CHECK(be->restore_state_snapshot_slot(1u, snap, n, 2u) == 0);
		CHECK(decode_launches(*be, 1u, n, all));
		CHECK_EQ(be->kv_pool_stats().used_blocks, 4u);
		CHECK_EQ(table_entry(sv0.table, stride + 0u), shared[0]);
		CHECK_EQ(table_entry(sv0.table, stride + 1u), shared[1]);
		CHECK(snapshot_matches_device(snap, lay, sv0, sv1.hist, c, 1u, 2u));
		for (size_t v = 0u; v < layers.size(); v++) {
			if (c.ring_blocks(layers[v]) != 0u)
				continue;
			for (const uint32_t blk : shared) {
				const uint8_t *kb = static_cast<const uint8_t *>(dev_ptr(sv0.kcache[v])) + static_cast<size_t>(blk) * kHkv * 16u * c.row_k();
				const uint8_t *vb = static_cast<const uint8_t *>(dev_ptr(sv0.vcache[v])) + static_cast<size_t>(blk) * kHkv * 16u * c.row_v();
				for (size_t i = 0u; i < static_cast<size_t>(kHkv) * 16u * c.row_k(); i++)
					CHECK_EQ(kb[i], 0xEE); /* shared blocks are never written by a restore */
				for (size_t i = 0u; i < static_cast<size_t>(kHkv) * 16u * c.row_v(); i++)
					CHECK_EQ(vb[i], 0xEE);
			}
		}

		/* Malformed or mismatched snapshots are refused before the pool or the device is touched. */
		be->reset_slot(1u);
		const KvPoolStats pool0 = be->kv_pool_stats();
		const PoolCounters work = device_work();
		StateSnapshot      bad  = snap;
		bad.payload[0] ^= 0x5Au;
		CHECK_EQ(be->restore_state_snapshot_slot(1u, bad, n, 0u), -EINVAL); /* wrong magic */
		bad = snap;
		bad.payload.pop_back();
		CHECK_EQ(be->restore_state_snapshot_slot(1u, bad, n, 0u), -EINVAL);   /* truncated payload */
		CHECK_EQ(be->restore_state_snapshot_slot(1u, snap, 32u, 0u), -EINVAL); /* recurrent state: full length only */
		CHECK_EQ(be->restore_state_snapshot_slot(1u, snap, n, 3u), -EINVAL);  /* more shared blocks than the slot has */
		CHECK_EQ(be->restore_state_snapshot_slot(99u, snap, n, 0u), -EINVAL); /* no such slot */
		StateSnapshot none;
		CHECK_EQ(be->capture_state_snapshot_slot(1u, 8u, 0u, none), -EINVAL);  /* slot 1 holds no block */
		CHECK_EQ(be->capture_state_snapshot_slot(0u, 49u, 0u, none), -EINVAL); /* beyond the context */
		CHECK(none.empty());
		CHECK_EQ(s->launch_count, work.launches);
		CHECK_EQ(s->memcpy_count + s->memset_count, work.copies);
		CHECK(same_pool(be->kv_pool_stats(), pool0));
		KvCtx other = c; /* a backend with other KV types cannot take the snapshot */
		other.k     = (t.k == KvCacheType::F16) ? KvCacheType::Q8_0 : KvCacheType::F16;
		auto be2 = make_ready_cfg(m32, other.cfg());
		CHECK(be2 != nullptr);
		CHECK_EQ(be2->restore_state_snapshot_slot(0u, snap, n, 0u), -EINVAL);
		CHECK_EQ(be2->kv_pool_stats().used_blocks, 0u);
	}

	/* A restore into an exhausted pool is refused and changes nothing. */
	{
		g_mock.reset_state();
		KvCtx c;
		c.hd          = kHd32;
		c.slots       = 2u;
		c.max_seq     = 48u;
		c.pool_tokens = 48u; /* 3 blocks */
		auto be = make_ready_cfg(m32, c.cfg());
		CHECK(be != nullptr);
		CHECK(be->embed_tokens(ids.data(), n) == 0);
		CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 0u, n) == 0);
		StateSnapshot snap;
		CHECK(be->capture_state_snapshot_slot(0u, n, 0u, snap) == 0);
		const KvPoolStats before = be->kv_pool_stats();
		const PoolCounters work  = device_work();
		CHECK_EQ(be->restore_state_snapshot_slot(1u, snap, n, 0u), -ENOSPC);
		CHECK(same_pool(be->kv_pool_stats(), before));
		CHECK_EQ(st()->memcpy_count + st()->memset_count, work.copies);
	}

	/* Experts-only workers hold no KV and no recurrent state: nothing to capture or restore. */
	{
		g_mock.reset_state();
		auto be = make_backend();
		CHECK(be != nullptr);
		ExpertSlice ws;
		ws.exp_start    = 0u;
		ws.exp_end      = 4u;
		ws.experts_only = true;
		CHECK(be->load_model(*g_env->model.store, g_env->model.cfg, 0u, kLayers, false, false, ws) == 0);
		CHECK(be->alloc_state_paged(kv_cfg(2u)) == 0);
		StateSnapshot snap, none;
		CHECK_EQ(be->capture_state_snapshot_slot(0u, 4u, 0u, none), -EINVAL);
		CHECK_EQ(be->restore_state_snapshot_slot(0u, snap, 4u, 0u), -EINVAL);
	}
	std::printf("  [PASS] state snapshots: %zu K / V type pairs (capture rows + history, cold and shared restore, rejections, -ENOSPC)\n",
		    kKvTypeCaseCount);
}

void test_scheduler_prefix_cache()
{
	struct Case {
		const char *name;
		Geo         geo;
		KvCacheType k, v;
	};
	const Case cases[] = {
		{"f16", kGeoDefault, KvCacheType::F16, KvCacheType::F16},
		{"k=q8_0 v=q4_0", kGeoHd32, KvCacheType::Q8_0, KvCacheType::Q4_0},
	};
	for (const Case &cs : cases) {
		g_mock.reset_state();
		Model m;
		CHECK(m.open(cs.geo));
		EngineOptions opts{};
		opts.model_path         = m.file.path;
		opts.mode               = ExecMode::SingleHip;
		opts.context_len        = 64u;
		opts.prefill_chunk      = 7u;
		opts.prefix_cache_slots = 4u;
		opts.hip_lib_path       = g_env->lib;
		opts.hsaco_path         = g_env->hsaco.path;
		opts.matmul_path        = MatmulPath::Scalar;
		opts.kv_type_k          = cs.k;
		opts.kv_type_v          = cs.v;
		std::string err;
		{
			DualGpuEngine eng;
			const int     rc = eng.init(opts, &err);
			if (rc != 0)
				std::fprintf(stderr, "  init: %s\n", err.c_str());
			CHECK_EQ(rc, 0);

			/* Turn 1: 20 prompt tokens and 3 generated; the finished request leaves a snapshot at 22 tokens. */
			const std::vector<int32_t> prompt = tokens(20u);
			RunStats                   t1;
			CHECK(eng.generate(prompt, 3u, t1, nullptr, &err) == 0 && t1.generated_ids.size() == 3u);
			CHECK(!t1.prefix_cache_hit && t1.cached_prompt_tokens == 0u);
			CHECK(eng.prefix_cache_stats().entries >= 1u);
			CHECK_EQ(eng.kv_pool_stats().pool.used_blocks, 0u);

			/* Turn 2 extends turn 1 (its prompt and first two generated tokens) with new text. */
			std::vector<int32_t> prompt2 = prompt;
			prompt2.push_back(t1.generated_ids[0]);
			prompt2.push_back(t1.generated_ids[1]);
			const std::vector<int32_t> tail = tokens(6u, 17u);
			prompt2.insert(prompt2.end(), tail.begin(), tail.end());
			RunStats t2;
			CHECK(eng.generate(prompt2, 3u, t2, nullptr, &err) == 0);
			CHECK(t2.prefix_cache_hit && t2.cached_prompt_tokens == 22u);
			CHECK_EQ(t2.prefill_tokens_computed, prompt2.size() - 22u);
			const KvPoolStats pool = eng.kv_pool_stats().pool;
			CHECK(pool.shared_block_hits > 0u); /* the sealed 16-token block was shared copy-on-write */
			CHECK_EQ(pool.used_blocks, 0u);

			eng.clear_prefix_cache();
			RunStats full;
			CHECK(eng.generate(prompt2, 3u, full, nullptr, &err) == 0);
			CHECK(!full.prefix_cache_hit && full.cached_prompt_tokens == 0u);
			CHECK(full.generated_ids == t2.generated_ids);
			CHECK_EQ(eng.kv_pool_stats().pool.used_blocks, 0u);
		}
		CHECK_EQ(st()->active_allocs, 0);
		CHECK_EQ(st()->free_while_async_pending, 0);
		std::printf("  [PASS] scheduler: prefix-cache hit through the Inkling 2 HIP backend (%s)\n", cs.name);
	}
}

void test_graph_paged_kv_table_and_types()
{
	ScopedGraphEnv on(nullptr);
	Model m32;
	CHECK(m32.open(kGeoHd32));
	g_mock.reset_state();
	KvCtx c;
	c.hd      = kHd32;
	c.slots   = 2u;
	c.max_seq = 48u;
	auto be = make_ready_cfg(m32, c.cfg());
	CHECK(be != nullptr && be->set_matmul_path(MatmulPath::Scalar) == 0);
	const mock_hip_state *s = st();

	/* One recording serves every position, the one that opens a new block included: the table is read at replay. */
	for (uint32_t pos = 0u; pos < 18u; pos++) {
		CHECK_EQ(decode_token(*be, 0u, pos), 0);
		CHECK_EQ(s->captures, 1);
		CHECK_EQ(s->graph_launches, static_cast<int>(pos) + 1);
		CHECK_EQ(s->illegal_capture_ops, 0); /* the table upload is an ordinary copy outside the capture */
	}
	/* Another slot records its own graph over its own block-table row. */
	CHECK_EQ(decode_token(*be, 1u, 0u), 0);
	CHECK_EQ(s->captures, 2);
	const auto nodes0  = graph_nodes();
	const auto commits = by_name(nodes0, "ink2_qkrv_kv_commit_ind");
	CHECK_EQ(commits.size(), 2u * kVisits);
	CHECK_EQ(commits[kVisits + 1u]->a[commit_ind::Table], commits[1]->a[commit_ind::Table] + c.blocks_per_slot() * 4u);
	CHECK_EQ(commits[kVisits]->a[commit_ind::RingBase], commits[0]->a[commit_ind::Ring]); /* ring base = ring * slot */

	/* New KV types change the frozen row formats: the state reallocation drops the graphs and the next token records again. */
	KvCtx q = c;
	q.k     = KvCacheType::Q8_0;
	q.v     = KvCacheType::Q4_0;
	CHECK(be->alloc_state_paged(q.cfg()) == 0);
	CHECK_EQ(s->live_graph_execs, 0);
	st()->graph_node_log_count = 0;
	CHECK_EQ(decode_token(*be, 0u, 0u), 0);
	CHECK_EQ(s->captures, 3);
	const auto nodes1 = graph_nodes();
	const auto atts   = by_name(nodes1, "ink2_attention_ind");
	CHECK_EQ(atts.size(), kVisits);
	for (const Launch *a : atts) {
		CHECK_EQ(a->a[attn_ind::TypeK], 1u);
		CHECK_EQ(a->a[attn_ind::TypeV], 2u);
		CHECK_EQ(a->a[attn_ind::RowK], q.row_k());
		CHECK_EQ(a->a[attn_ind::RowV], q.row_v());
	}

	KvCtx tq = c;
	tq.k     = KvCacheType::TQ4;
	tq.v     = KvCacheType::TQ3;
	CHECK(be->alloc_state_paged(tq.cfg()) == 0);
	CHECK_EQ(s->live_graph_execs, 0);
	st()->graph_node_log_count = 0;
	CHECK_EQ(decode_token(*be, 0u, 0u), 0);
	CHECK_EQ(s->captures, 4);
	const auto tq_nodes = graph_nodes();
	const auto tq_atts  = by_name(tq_nodes, "ink2_attention_ind");
	CHECK_EQ(tq_atts.size(), kVisits);
	for (const Launch *a : tq_atts) {
		CHECK_EQ(a->a[attn_ind::TypeK], static_cast<unsigned>(KvCacheType::TQ4));
		CHECK_EQ(a->a[attn_ind::TypeV], static_cast<unsigned>(KvCacheType::TQ3));
		CHECK_EQ(a->a[attn_ind::RowK], tq.row_k());
		CHECK_EQ(a->a[attn_ind::RowV], tq.row_v());
	}
	CHECK(be->alloc_state_paged(q.cfg()) == 0);
	CHECK_EQ(decode_token(*be, 0u, 0u), 0);
	CHECK_EQ(s->captures, 5);

	/* A rejected reallocation changes nothing: the recorded graph replays. */
	KvPoolConfig bad = q.cfg();
	bad.kv_type_v    = static_cast<KvCacheType>(7u);
	CHECK_EQ(be->alloc_state_paged(bad), -EINVAL);
	CHECK_EQ(s->live_graph_execs, 1);
	const int replays = s->graph_launches;
	CHECK_EQ(decode_token(*be, 0u, 1u), 0);
	CHECK_EQ(s->captures, 5);
	CHECK_EQ(s->graph_launches, replays + 1);
	CHECK_EQ(s->illegal_capture_ops, 0);
	be.reset();
	CHECK_EQ(s->live_graph_execs, 0);
	CHECK_EQ(s->active_allocs, 0);
	std::printf("  [PASS] graph decode over paged KV: replay across a block boundary, per-slot table rows, new KV types re-record\n");
}

} /* namespace */

int main(int argc, char **argv)
{
	const std::string mock_path = (argc > 1) ? argv[1] : "./build/test_mock_hip.dylib";
	void *dl = dlopen(mock_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	if (!dl) {
		std::fprintf(stderr, "cannot load %s: %s\n", mock_path.c_str(), dlerror());
		return 1;
	}
	g_mock.get_state     = reinterpret_cast<mock_hip_state *(*)()>(dlsym(dl, "mock_hip_get_state"));
	g_mock.reset_state   = reinterpret_cast<void (*)()>(dlsym(dl, "mock_hip_reset_state"));
	g_mock.function_name = reinterpret_cast<const char *(*)(int)>(dlsym(dl, "mock_hip_function_name"));
	g_mock.set_signature = reinterpret_cast<int (*)(const char *, const char *)>(dlsym(dl, "mock_hip_set_signature"));
	if (!g_mock.get_state || !g_mock.reset_state || !g_mock.function_name || !g_mock.set_signature) {
		std::fprintf(stderr, "mock HIP dylib is missing entry points\n");
		return 1;
	}
	register_signatures();

	Env env;
	env.lib = mock_path;
	std::vector<uint8_t> elf(128, 0);
	elf[0] = 0x7Fu; elf[1] = 'E'; elf[2] = 'L'; elf[3] = 'F';
	if (!env.hsaco.write_bytes(elf.data(), elf.size()) || !env.model.open()) {
		std::fprintf(stderr, "cannot create the synthetic Inkling 2 checkpoint\n");
		return 1;
	}
	g_env = &env;
	/* The suites before the HIP Graph ones assert the eager launch structure kernel by kernel, so they run with graph
	 * capture off; the graph suites switch it back on for the backends they create. */
	::setenv(kHipGraphDisableEnv, "1", 1);

	std::printf("=== test_engine_inkling2_hip_mock ===\n");
	test_load_failures();
	test_kernel_lookups_and_rollback();
	test_allocation_rollback();
	test_sync_failure_on_regrowth();
	test_decode_launches();
	test_multi_block_core_launches();
	test_registry_tables_isolated_from_model_reload();
	test_chunked_h2d_upload();
	test_grouped_situ_prefill_dispatch();
	test_prefill_and_batched_launches();
	test_rejections();
	test_layer_split_matches_single_backend();
	test_layer_split_boundary_validation();
	test_expert_split_primitives();
	test_expert_split_validation();
	test_expert_split_batched();
	test_expert_split_primary_without_experts();
	test_experts_only_worker();
	test_nvfp4_and_situ_registry();
	test_grouped_situ_registry();
	test_scheduler_single_hip();
	test_graph_decode_capture_and_replay();
	test_graph_recording_is_position_independent();
	test_graph_invalidation();
	test_graph_eager_fallback();
	test_graph_disabled_and_missing_kernels();
	test_graph_scheduler_single_hip();
	test_graph_per_backend_switch();
	test_paged_kv_geometry_across_types();
	test_chunk_commit_window_on_sliding_rings();
	test_block_table_upload_and_growth();
	test_cow_prefix_sharing_and_write_guards();
	test_expert_split_begin_write_guards();
	test_state_snapshots();
	test_scheduler_prefix_cache();
	test_graph_paged_kv_table_and_types();
	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_inkling2_hip_mock: %d FAILED\n", g_failures);
		return 1;
	}
	std::printf("=== ALL test_engine_inkling2_hip_mock PASSED ===\n");
	return 0;
}
