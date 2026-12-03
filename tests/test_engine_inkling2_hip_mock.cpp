/*
 * Cinder engine: tests/test_engine_inkling2_hip_mock.cpp
 *
 * Offline unit & ASan/UBSan tests for the Inkling 2 (inkling2_loop) R9700 HIP backend over
 * build/test_mock_hip.dylib (no GPU: the mock records launches and checks allocation hygiene,
 * it never executes a kernel):
 *   1. library / HSACO load failures and symbol-lookup rollback (every resolved kernel name,
 *      including the new Inkling 2 kernels, is looked up exactly once and rolls back cleanly),
 *   2. weight upload, per-slot state and scratch allocation with injected allocation failures
 *      (zero leaked allocations, no hipFree while work is in flight),
 *   3. launch structure of a full forward (decode, chunked prefill past the sliding window, batched
 *      decode): kernel counts, launch geometry and decoded kernel arguments per visit,
 *   4. -ENOTSUP / -EINVAL contract of every unsupported topology, range, format and size,
 *   5. NVFP4 and SiTU gate-up dispatch in the GGML HIP registry (kernel selection, geometry,
 *      argument order, -ENOTSUP for formats without a SiTU handler),
 *   6. scheduler wiring: single-hip on an Inkling 2 model runs the Inkling 2 HIP backend.
 */

#include "backend.h"
#include "hip_quant_ops.h"
#include "inkling2_model.h"
#include "mock_hip.h"
#include "model_store.h"
#include "quant_format.h"
#include "scheduler.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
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

const KernelSig kInk2Sigs[] = {
	{"ink2_rmsnorm",        "pppuuf"},
	{"ink2_mix",            "pQupppQuuuf"},
	{"ink2_ctrl_concat",    "pppuuf"},
	{"ink2_ctrl_apply",     "pppppu"},
	{"ink2_conv",           "pppppuuuu"},
	{"ink2_qkrv_prep",      "ppppppppuuuuuuuffff"},
	{"ink2_attention",      "ppppppppppuuuuuuuu"},
	{"ink2_kv_commit",      "ppppuuuu"},
	{"ink2_residual_merge", "ppuu"},
	{"ink2_router",         "pppppuuuf"},
	{"ink2_softcap",        "pQf"},
};

const char *const kGgmlTags[12] = {"f32", "f16", "bf16", "q4_0", "q5_0", "q5_1",
				   "q8_0", "q4_k", "q5_k", "q6_k", "iq4_nl", "nvfp4"};

void register_signatures()
{
	for (const auto &k : kInk2Sigs)
		g_mock.set_signature(k.name, k.sig);
	g_mock.set_signature("embed_lookup", "pppuuuui");
	for (const char *tag : kGgmlTags) {
		g_mock.set_signature((std::string("matmul_") + tag).c_str(), "ppppuuuuu");
		g_mock.set_signature((std::string("matmul_") + tag + "_wmma").c_str(), "ppppuuuuu");
		g_mock.set_signature((std::string("moe_gate_up_situ_") + tag).c_str(), "pppppuuuuuuuQQff");
		g_mock.set_signature((std::string("moe_down_weighted_reduce_") + tag).c_str(), "pppppuuuuuuuQ");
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

std::vector<Launch> launches()
{
	std::vector<Launch> out;
	const mock_hip_state *s = st();
	for (int i = 0; i < s->launch_log_count; i++) {
		const mock_hip_launch_record &r = s->launch_log[i];
		Launch l;
		l.name = r.name;
		l.g[0] = r.gx; l.g[1] = r.gy; l.g[2] = r.gz;
		l.b[0] = r.bx; l.b[1] = r.by; l.b[2] = r.bz;
		l.n_args = r.n_args;
		for (int k = 0; k < r.n_args; k++)
			l.a[k] = r.args[k];
		out.push_back(std::move(l));
	}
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

/* Layer geometry of a synthetic checkpoint: prelude [0, loop_start), core [loop_start, loop_end), coda. */
struct Geo {
	uint32_t layers, loop_start, loop_end;
};
constexpr Geo kGeoDefault{kLayers, kLoopStart, kLoopEnd}; /* the loop core is one attention-residual block */
constexpr Geo kGeoTwoBlock{8u, 2u, 6u};                   /* the core spans two blocks: a non-empty loop bank */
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
size_t q8_bytes(size_t elems) { return elems / 32u * 34u; }
size_t nvfp4_bytes(size_t elems) { return elems / 64u * 36u; }

bool write_model(const std::string &path, const Geo &g = kGeoDefault)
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
	w.u32(a + "attention.key_length", kHd);
	w.u32(a + "attention.value_length", kHd);
	w.u32(a + "attention.key_length_swa", kHd);
	w.u32(a + "attention.value_length_swa", kHd);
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
	for (uint32_t l = 0u; l < g.layers; l++) {
		const std::string b = "blk." + std::to_string(l) + ".";
		const bool swa = is_swa_layer(l);
		const uint32_t ext = swa ? kWindow : kExtent;
		w.tensor(b + "attn_q.weight", {kD, kQd}, kTypeQ8_0, raw_bytes(q8_bytes(kD * kQd)));
		w.tensor(b + "attn_k.weight", {kD, kKvd}, kTypeQ8_0, raw_bytes(q8_bytes(kD * kKvd)));
		w.tensor(b + "attn_v.weight", {kD, kKvd}, kTypeQ8_0, raw_bytes(q8_bytes(kD * kKvd)));
		w.tensor(b + "attn_output.weight", {kQd, kD}, kTypeQ8_0, raw_bytes(q8_bytes(kQd * kD)));
		w.tensor(b + "attn_gate.weight", {kD, kQd}, kTypeQ8_0, raw_bytes(q8_bytes(kD * kQd)));
		w.tensor(b + "attn_rel.weight", {kD, kH * kRel}, kTypeQ8_0, raw_bytes(q8_bytes(kD * kH * kRel)));
		w.tensor(b + "attn_sink_proj.weight", {kD, kH}, kTypeBf16, raw_bytes(kD * kH * 2u));
		w.tensor(b + "attn_q_clip.weight", {kHd, kH}, kTypeF32, f32s(kHd * kH, 1.0f));
		w.tensor(b + "attn_rel_clip.weight", {kRel, kH}, kTypeF32, f32s(kRel * kH, 1.0f));
		w.tensor(b + "attn_rel_bias.weight", {kRel, ext}, kTypeF32, f32s(kRel * ext, 0.1f));
		w.tensor(b + "attn_k_conv.weight", {kConv, kKvd}, kTypeF32, f32s(kConv * kKvd, 0.1f));
		w.tensor(b + "attn_v_conv.weight", {kConv, kKvd}, kTypeF32, f32s(kConv * kKvd, 0.1f));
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
			w.tensor(b + "ffn_gate_up_exps.scale", {kExperts}, kTypeF32, f32s(kExperts, 1.0f));
			w.tensor(b + "ffn_down_exps.scale", {kExperts}, kTypeF32, f32s(kExperts, 1.0f));
		} else {
			w.tensor(b + "ffn_gate_up_exps.weight", {kD, 2u * kFf, kExperts}, kTypeQ8_0,
				 raw_bytes(q8_bytes(static_cast<size_t>(kD) * 2u * kFf * kExperts)));
			w.tensor(b + "ffn_down_exps.weight", {kFf, kD, kExperts}, kTypeQ8_0,
				 raw_bytes(q8_bytes(static_cast<size_t>(kFf) * kD * kExperts)));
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

	bool open(const Geo &g = kGeoDefault)
	{
		if (!write_model(file.path, g))
			return false;
		std::string err;
		if (open_model_store(file.path, store, &err) != 0)
			return false;
		return store->parse_model_config(cfg, &err) == 0;
	}
};

constexpr uint32_t kMaxSeq = 32u;
constexpr uint32_t kScratchGrainRows = 64u; /* scratch token capacity granularity of the backend */

KvPoolConfig kv_cfg(uint32_t slots)
{
	KvPoolConfig kv{};
	kv.max_seq_len = kMaxSeq;
	kv.max_slots   = slots;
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

/* A loaded backend with `slots` state arenas over a synthetic checkpoint. */
std::unique_ptr<ComputeBackend> make_ready_for(const Model &m, uint32_t slots)
{
	auto be = make_backend();
	if (!be)
		return nullptr;
	if (be->load_model(*m.store, m.cfg, 0u, m.cfg.n_layers, true, true) != 0 ||
	    be->alloc_state_paged(kv_cfg(slots)) != 0)
		return nullptr;
	return be;
}

/* A loaded backend over the default checkpoint. */
std::unique_ptr<ComputeBackend> make_ready(uint32_t slots)
{
	return make_ready_for(g_env->model, slots);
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
		CHECK(be->hip_alloc_fns() == nullptr);
		CHECK_EQ(st()->module_load_count, 1);
		CHECK_EQ(st()->last_stream_flags, 0x01u);
		CHECK_EQ(st()->last_event_flags, 0x02u);
		CHECK_EQ(st()->active_allocs, 2); /* the null-argument placeholder and the EXL3 registry scratch */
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

	/* Every Inkling 2 kernel and every NVFP4 / SiTU quant kernel is resolved exactly once. */
	std::map<std::string, int> seen;
	for (const auto &nm : names)
		seen[nm]++;
	for (const auto &k : kInk2Sigs)
		CHECK_EQ(seen[k.name], 1);
	for (const char *tag : kGgmlTags) {
		CHECK_EQ(seen[std::string("moe_gate_up_situ_") + tag], 1);
		CHECK_EQ(seen[std::string("matmul_") + tag], 1);
		CHECK_EQ(seen[std::string("matmul_") + tag + "_wmma"], 1);
		CHECK_EQ(seen[std::string("moe_down_weighted_reduce_") + tag], 1);
	}
	CHECK_EQ(seen["embed_lookup"], 1);
	CHECK_EQ(seen["moe_grouped_gate_up_swiglu_nvfp4_wmma"], 1);
	CHECK_EQ(seen["moe_grouped_down_nvfp4_wmma"], 1);

	/* A failed lookup at any position rolls the whole backend back: nothing leaks. */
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
 * and message mix reads, the residual-stream slot every block push writes, how the kernels of a visit feed
 * one another and the epsilon of every norm class.
 */
struct Wiring {
	std::string           mix_kind;  /* F: FFN depth mix, A: attention depth mix, M: message mix, X: final head mix */
	std::vector<uint32_t> mix_nb;    /* block states every mix reads (a[2]) */
	std::vector<uint32_t> mix_nq;    /* queries every mix produces (a[8]) */
	std::vector<uint32_t> push_slot; /* residual-stream slot every block push writes */
};

/* Layers 0..5, blocks of 2, core [2, 4) x 3 passes: one core block, so the loop bank is empty. */
Wiring default_wiring()
{
	return {"FAFAFAF" "MAFMAFMAFMAF" "AFAF" "X",
		{1, 1, 1, 1, 2, 2, 2, 0, 1, 2, 0, 2, 2, 0, 1, 2, 0, 2, 2, 2, 3, 3, 3, 3},
		{1, 3, 1, 1, 1, 3, 1, 4, 1, 1, 4, 3, 1, 4, 1, 1, 4, 3, 1, 1, 1, 3, 1, 1},
		{0, 1, 1, 1, 2}};
}

/* Layers 0..7, blocks of 2, core [2, 6) x 3 passes: two core blocks, so one block sits in the loop bank. */
Wiring two_block_wiring()
{
	return {"FAFAFAFAFAF" "MAFMAFMAFMAF" "MAFMAFMAFMAF" "AFAF" "X",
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
	CHECK_EQ(want.mix_nb.size(), want.mix_kind.size());
	CHECK_EQ(want.mix_nq.size(), want.mix_kind.size());
	for (size_t i = 0u; i < mix.size(); i++) {
		const Launch &m    = *mix[i];
		const bool    wide = want.mix_kind[i] == 'A' || want.mix_kind[i] == 'M';
		CHECK_EQ(m.a[1], stride);
		CHECK_EQ(m.a[2], want.mix_nb[i]);
		CHECK_EQ(m.a[6], wide ? stride : 0ull);
		CHECK_EQ(m.a[7], 1u);
		CHECK_EQ(m.a[8], want.mix_nq[i]);
		CHECK_EQ(m.a[9], kD);
		CHECK(m.f(10) == mix_eps);
	}

	/* Block pushes are unweighted, use the mix epsilon and write consecutive residual-stream slots; every
	 * weighted norm (embedding, attention / FFN inputs, output) uses the model's rms_eps. */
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
		CHECK_EQ(mix[i]->a[5], first_msg->a[5]); /* message buffers */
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
		const unsigned long long off = ca[i]->a[1] - first_msg->a[5];
		CHECK_EQ(off % (stride * 4u), 0u);
		CHECK_EQ(off / (stride * 4u), i % 4u);
		CHECK_EQ(ca[i]->a[0] == ca[i]->a[4], i % 4u == 3u); /* only the FFN controller updates its input in place */
	}

	/* Producer -> consumer pointers inside every visit. */
	const auto prep = by_name(all, "ink2_qkrv_prep");
	const auto att  = by_name(all, "ink2_attention");
	const auto com  = by_name(all, "ink2_kv_commit");
	const auto cv   = by_name(all, "ink2_conv");
	const auto mrg  = by_name(all, "ink2_residual_merge");
	const auto rt   = by_name(all, "ink2_router");
	std::vector<const Launch *> situ, down;
	for (const Launch &l : all) {
		if (l.name.compare(0u, 17u, "moe_gate_up_situ_") == 0)
			situ.push_back(&l);
		else if (l.name.compare(0u, 25u, "moe_down_weighted_reduce_") == 0)
			down.push_back(&l);
	}
	const size_t nv = layers.size();
	CHECK_EQ(prep.size(), nv);
	CHECK_EQ(att.size(), nv);
	CHECK_EQ(com.size(), nv);
	CHECK_EQ(rt.size(), nv);
	CHECK_EQ(situ.size(), nv);
	CHECK_EQ(down.size(), nv);
	CHECK_EQ(cv.size(), 4u * nv);
	CHECK_EQ(mrg.size(), 2u * nv);
	for (size_t v = 0u; v < nv; v++) {
		const Launch &p = *prep[v], &a = *att[v], &c = *com[v], &r = *rt[v], &s = *situ[v], &d = *down[v];
		CHECK(p.f(15) == 0.1f);  /* log-scale alpha */
		CHECK(p.f(16) == 3.0f);  /* qk clip */
		CHECK(p.f(17) == 1.5f);  /* relative clip */
		CHECK(p.f(18) == kFixtureRmsEps);
		CHECK_EQ(cv[4u * v + 0u]->a[4], p.a[2]); /* K enters the prep after its short convolution */
		CHECK_EQ(cv[4u * v + 1u]->a[4], p.a[3]); /* so does V */
		CHECK_EQ(p.a[0], a.a[0]);                /* clipped / scaled queries and relative states */
		CHECK_EQ(p.a[1], a.a[1]);
		CHECK_EQ(p.a[6], a.a[4]);                /* F16 chunk K / V feed the attention ... */
		CHECK_EQ(p.a[7], a.a[5]);
		CHECK_EQ(a.a[4], c.a[0]);                /* ... and the commit */
		CHECK_EQ(a.a[5], c.a[1]);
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
	/* prelude stream + 2 passes x (previous-pass output + stream restore); the bank holds no blocks */
	CHECK_EQ(st()->memcpy_count - copies, 5);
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
	CHECK_EQ(by_name(all, "ink2_kv_commit").size(), kVisits);
	CHECK_EQ(by_name(all, "ink2_qkrv_prep").size(), kVisits);
	CHECK_EQ(by_name(all, "ink2_conv").size(), 4u * kVisits);
	CHECK_EQ(by_name(all, "ink2_router").size(), kVisits);
	CHECK_EQ(by_name(all, "ink2_residual_merge").size(), 2u * kVisits);
	/* 9 attention mixes (layer 0 has none) + 10 FFN mixes + 4 message mixes + the final mix. */
	CHECK_EQ(by_name(all, "ink2_mix").size(), 24u);
	/* Messages exist for the 4 looped visits of passes 1 and 2: 3 attention + 1 FFN controller each. */
	CHECK_EQ(by_name(all, "ink2_ctrl_concat").size(), 16u);
	CHECK_EQ(by_name(all, "ink2_ctrl_apply").size(), 16u);
	CHECK_EQ(by_name(all, "ink2_softcap").size(), 1u);
	CHECK_EQ(count_prefix(all, "moe_gate_up_situ_"), static_cast<int>(kVisits));
	CHECK_EQ(by_name(all, "moe_gate_up_situ_nvfp4").size(), 8u); /* layers 0..3: 2 + 3 + 3 visits */
	CHECK_EQ(by_name(all, "moe_gate_up_situ_q8_0").size(), 2u);
	CHECK_EQ(by_name(all, "moe_down_weighted_reduce_nvfp4").size(), 8u);
	CHECK_EQ(by_name(all, "moe_down_weighted_reduce_q8_0").size(), 2u);

	/* The padded vocabulary rows are never computed: lm_head covers the 40 real rows. */
	const auto lm = by_name(all, "matmul_q8_0");
	CHECK(!lm.empty());
	CHECK_EQ(lm.back()->g[0], (kVocab + 3u) / 4u);
	CHECK_EQ(lm.back()->a[5], kD);     /* K */
	CHECK_EQ(lm.back()->a[6], kVocab); /* R */

	/* Per-visit attention arguments: window / ring rows / relative extent follow the layer kind. */
	const auto layers = visit_layers();
	const auto att = by_name(all, "ink2_attention");
	const auto com = by_name(all, "ink2_kv_commit");
	CHECK_EQ(att.size(), layers.size());
	std::set<unsigned long long> k_caches;
	for (size_t v = 0u; v < layers.size(); v++) {
		const bool swa = is_swa_layer(layers[v]);
		const Launch &l = *att[v];
		CHECK_EQ(l.n_args, 18);
		CHECK_EQ(l.g[0], 1u);  /* tokens */
		CHECK_EQ(l.g[1], kH);  /* heads */
		CHECK_EQ(l.b[0], 128u);
		CHECK_EQ(l.a[10], kH);
		CHECK_EQ(l.a[11], kHkv);
		CHECK_EQ(l.a[12], kHd);
		CHECK_EQ(l.a[13], kRel);
		CHECK_EQ(l.a[14], 0u);                                /* pos */
		CHECK_EQ(l.a[15], swa ? kWindow : 0u);                /* window */
		CHECK_EQ(l.a[16], swa ? kWindow : kMaxSeq);           /* kv_rows */
		CHECK_EQ(l.a[17], swa ? kWindow : kExtent);           /* rel_extent */
		CHECK(k_caches.insert(l.a[6]).second);                /* every visit owns its cache */
		CHECK(l.a[6] != l.a[7]);                              /* K and V caches are distinct */
		const Launch &c = *com[v];
		CHECK_EQ(c.a[4], 1u);
		CHECK_EQ(c.a[5], kKvd);
		CHECK_EQ(c.a[6], 0u);
		CHECK_EQ(c.a[7], l.a[16]);
		CHECK_EQ(c.a[2], l.a[6]); /* commit writes the cache attention just read */
		CHECK_EQ(c.a[3], l.a[7]);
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
 * A core spanning two attention-residual blocks: the loop bank holds one block, so the bank copy and the
 * message mixes over a non-empty bank execute.
 */
void test_two_block_core_launches()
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
	/* prelude stream + 2 passes x (1 bank block + previous-pass output + stream restore) */
	CHECK_EQ(s->memcpy_count - copies, 7);
	std::vector<float> logits(kVocab, 0.0f);
	CHECK(be->final_norm_and_lm_head(1u, true, logits.data()) == 0);
	const auto all = launches();
	check_wiring(kGeoTwoBlock, all, two_block_wiring());

	/* The bank receives the blocks pushed after the first core block (slot 2 here), nothing else. */
	const auto   mix = by_name(all, "ink2_mix");
	const Launch *msg = nullptr;
	for (const Launch *l : mix) {
		if (l->a[8] == 4u) {
			msg = l;
			break;
		}
	}
	CHECK(msg != nullptr);
	auto *blocks   = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(mix[0]->a[0]));
	auto *bank     = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(msg->a[0]));
	auto *bank_out = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(msg->a[3]));
	auto *x        = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(by_name(all, "ink2_residual_merge")[0]->a[0]));
	const size_t row_bytes  = static_cast<size_t>(kD) * 4u;
	const size_t slot_bytes = static_cast<size_t>(kScratchGrainRows) * kD * 4u;
	for (unsigned k = 1u; k <= 3u; k++)
		std::memset(blocks + k * slot_bytes, static_cast<int>(0x10u + k), row_bytes);
	std::memset(bank, 0xEE, row_bytes);
	std::memset(bank_out, 0xDD, row_bytes);
	std::memset(x, 0x77, row_bytes);
	CHECK(be->embed_tokens(&tok, 1u) == 0); /* no kernel runs under the mock: only the copies move data */
	CHECK(be->run_layer_range_slot(0u, kGeoTwoBlock.layers, 0u, 0u, 1u) == 0);
	for (size_t i = 0u; i < row_bytes; i++) {
		CHECK_EQ(bank[i], 0x12);     /* block slot nb_prelude + 1 + 0 */
		CHECK_EQ(bank_out[i], 0x77); /* the stream at the end of the previous pass */
	}
	be.reset();
	CHECK_EQ(st()->active_allocs, 0);
	CHECK_EQ(st()->free_while_async_pending, 0);
	std::printf("  [PASS] two-block core: bank copy, message mixes over a non-empty bank, block-push slots\n");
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
		CHECK_EQ(st()->active_allocs, 3); /* the placeholder, the EXL3 registry scratch and the handler's table */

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
	for (size_t v = 0u; v < layers.size(); v++) {
		const bool swa = is_swa_layer(layers[v]);
		CHECK_EQ(att[v]->g[0], n);
		CHECK_EQ(att[v]->a[14], 5u); /* pos */
		/* Only the last kv_rows tokens of the chunk are committed (latest writer wins in the ring). */
		const unsigned long long rows = swa ? kWindow : kMaxSeq;
		const unsigned long long first = n > rows ? n - rows : 0u;
		CHECK_EQ(com[v]->g[0], (((n - first) * kKvd) + 255u) / 256u);
		CHECK_EQ(com[v]->a[4], n);
		CHECK_EQ(com[v]->a[6], 5u);
		CHECK_EQ(com[v]->a[7], rows);
		CHECK_EQ(prep[v]->g[0], (2u * kH + 2u * kHkv + 3u) / 4u);
		CHECK_EQ(prep[v]->g[1], n);
		CHECK_EQ(prep[v]->a[12], 5u);               /* pos */
		CHECK_EQ(prep[v]->a[13], swa ? 0u : 1u);    /* tau only on full layers */
		CHECK_EQ(prep[v]->a[14], kLogFloor);
	}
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
		CHECK_EQ(batt[v]->a[14], 6u);          /* item 0 */
		CHECK_EQ(batt[kVisits + v]->a[14], 2u); /* item 1 */
		CHECK(batt[v]->a[6] != batt[kVisits + v]->a[6]); /* slot state is independent */
		CHECK_EQ(batt[v]->a[0] + kQd * 4u, batt[kVisits + v]->a[0]); /* next token row of the scratch */
	}
	std::vector<float> logits(2u * kVocab, 0.0f);
	CHECK(be->final_norm_and_lm_head(2u, false, logits.data()) == 0);
	all = launches();
	CHECK_EQ(by_name(all, "ink2_softcap").back()->a[1], 2u * kVocab);

	/* reset_slot only clears the convolution history of that slot. */
	const int memsets = st()->memset_count;
	be->reset_slot(1u);
	CHECK_EQ(st()->memset_count, memsets + 1);
	be->reset_slot(99u); /* out of range: silent no-op */
	CHECK_EQ(st()->memset_count, memsets + 1);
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

	/* Topology / format restrictions mirror the CPU reference. */
	CHECK(be->load_model(*m.store, m.cfg, 0u, 3u, true, false) == -ENOTSUP);
	CHECK(be->load_model(*m.store, m.cfg, 1u, kLayers, true, true) == -ENOTSUP);
	CHECK(be->load_model(*m.store, m.cfg, 0u, kLayers, false, true) == -ENOTSUP);
	ExpertSlice slice{};
	slice.experts_only = true;
	CHECK(be->load_model(*m.store, m.cfg, 0u, kLayers, true, true, slice) == -ENOTSUP);
	slice = ExpertSlice{};
	slice.exp_start = 2u;
	CHECK(be->load_model(*m.store, m.cfg, 0u, kLayers, true, true, slice) == -ENOTSUP);
	slice = ExpertSlice{};
	slice.load_mtp = true;
	CHECK(be->load_model(*m.store, m.cfg, 0u, kLayers, true, true, slice) == -ENOTSUP);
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
	KvPoolConfig kv = kv_cfg(2u);
	kv.kv_type_k = KvCacheType::Q8_0;
	CHECK(be->alloc_state_paged(kv) == -ENOTSUP);
	kv = kv_cfg(2u);
	kv.kv_type_v = KvCacheType::Q4_0;
	CHECK(be->alloc_state_paged(kv) == -ENOTSUP);
	CHECK(be->alloc_state_paged(kv_cfg(0u)) == -EINVAL);
	CHECK(be->alloc_state_paged(kv_cfg(kMaxBatchSlots + 1u)) == -EINVAL);
	kv = kv_cfg(2u);
	kv.max_seq_len = 0u;
	CHECK(be->alloc_state_paged(kv) == -EINVAL);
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
	CHECK(be->run_layer_range_slot(0u, 3u, 0u, 0u, 3u) == -ENOTSUP);     /* partial range */
	CHECK(be->run_layer_range_slot(1u, kLayers, 0u, 0u, 3u) == -ENOTSUP);
	CHECK(be->run_layer_range_slot(2u, 2u, 0u, 0u, 3u) == 0);             /* empty range */
	CHECK(be->run_layer_range_slot(0u, kLayers, 2u, 0u, 3u) == -EINVAL);  /* slot out of range */
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 0u, 4u) == -EINVAL);  /* more than embedded */
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, 0u, 0u) == -EINVAL);
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, kMaxSeq, 1u) == -EINVAL);
	CHECK(be->run_layer_range_slot(0u, kLayers, 0u, kMaxSeq - 2u, 3u) == -EINVAL);
	BatchItem dup[2] = {{0u, 0u}, {0u, 1u}};
	CHECK(be->run_layer_range_batched(0u, kLayers, dup, 2u) == -EINVAL);
	BatchItem oob[1] = {{0u, kMaxSeq}};
	CHECK(be->run_layer_range_batched(0u, kLayers, oob, 1u) == -EINVAL);
	BatchItem ok2[2] = {{0u, 0u}, {1u, 0u}};
	CHECK(be->run_layer_range_batched(0u, kLayers, ok2, 0u) == 0);
	CHECK(be->run_layer_range_batched(0u, 3u, ok2, 2u) == -ENOTSUP);
	CHECK(be->embed_tokens(ids.data(), 1u) == 0);
	CHECK(be->run_layer_range_batched(0u, kLayers, ok2, 2u) == -EINVAL); /* more items than embedded rows */
	CHECK(be->embed_tokens(ids.data(), 3u) == 0);
	CHECK(be->final_norm_and_lm_head(1u, true, nullptr) == -EINVAL);
	CHECK(be->final_norm_and_lm_head(0u, true, logits.data()) == -EINVAL);

	/* No hidden-state / state transport, snapshots or Metal-4-only matmul path. */
	CHECK(be->write_hidden_to_shared(nullptr, 0u, 1u, false) == -ENOTSUP);
	CHECK(be->read_hidden_from_shared(nullptr, 0u, 1u, true) == -ENOTSUP);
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

constexpr uint32_t kRegD = 256u; /* model width of the registry fixtures: one Q4_K..Q6_K super-block */

struct GgmlRow {
	GgmlType    type;
	const char *tag;
	uint32_t    row_bytes; /* bytes of one weight row with K = kRegD */
};
constexpr GgmlRow kGgmlRows[12] = {
	{GgmlType::F32, "f32", 1024},   {GgmlType::F16, "f16", 512},     {GgmlType::BF16, "bf16", 512},
	{GgmlType::Q4_0, "q4_0", 144},  {GgmlType::Q5_0, "q5_0", 176},   {GgmlType::Q5_1, "q5_1", 192},
	{GgmlType::Q8_0, "q8_0", 272},  {GgmlType::Q4_K, "q4_k", 144},   {GgmlType::Q5_K, "q5_k", 176},
	{GgmlType::Q6_K, "q6_k", 210},  {GgmlType::IQ4_NL, "iq4_nl", 144}, {GgmlType::NVFP4, "nvfp4", 144},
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

	/* Multi-backend topologies stay unavailable for the looped core. */
	EngineOptions split = opts;
	split.mode       = ExecMode::LayerSplit;
	split.first_gpu  = GpuChoice::Hip;
	split.second_gpu = GpuChoice::Cpu;
	DualGpuEngine eng2;
	CHECK_EQ(eng2.init(split, &err), -ENOTSUP);
	CHECK(err.find("single-hip") != std::string::npos);
	std::printf("  [PASS] scheduler: single-hip serves inkling2_loop with the Inkling 2 HIP backend\n");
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

	std::printf("=== test_engine_inkling2_hip_mock ===\n");
	test_load_failures();
	test_kernel_lookups_and_rollback();
	test_allocation_rollback();
	test_sync_failure_on_regrowth();
	test_decode_launches();
	test_two_block_core_launches();
	test_registry_tables_isolated_from_model_reload();
	test_prefill_and_batched_launches();
	test_rejections();
	test_nvfp4_and_situ_registry();
	test_scheduler_single_hip();
	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_inkling2_hip_mock: %d FAILED\n", g_failures);
		return 1;
	}
	std::printf("=== ALL test_engine_inkling2_hip_mock PASSED ===\n");
	return 0;
}
