/*
 * Cinder: tests/test_engine_ws1c.cpp
 *
 * Offline unit and CPU reference oracle verification for WS-1C:
 *   - Nemotron-H / Nemotron-3 (ArchKind::NemotronH): single-sublayer Mamba-2,
 *     NoPE FullAttention, 2-matrix ReLU^2 MLP, latent ReLU^2 MoE + shared
 *     ReLU^2 expert + noaux_tc routing, ignored trailing mtp.* blocks.
 *   - Liquid LFM2 / LFM2.5 / LFM2-MoE (ArchKind::Lfm2): gated depthwise
 *     ShortConv (conv-only state, s_elems == 0), QK-norm GQA, GGUF
 *     token_embd_norm final norm, HF block_auto_adjust_ff_dim, sigmoid MoE
 *     with and without expert_bias.
 *   - IBM Granite 4.0 Hybrid Dense & MoE (ArchKind::GraniteHybrid): Mamba-2
 *     (ssm_norm_groups = 1), NoPE/RoPE attention, all 4 multipliers including
 *     divisor logits_scaling / granitehybrid.logit_scale, shared_mlp +
 *     softmax-after-topK MoE.
 *   - IBM Bamba (ArchKind::Bamba): Mamba-2 + partial NeoX RoPE GQA + SwiGLU.
 *   - ADR 0002 FP8 safetensors transform coverage for Mamba-2 & ShortConv,
 *     StateSnapshot v2/v3 (Fp32/Bf16/Q8_0), PrefixCache, LayerSplit,
 *     ExpertSplit (including latent MoE), PrefillDecode, and footprint checks.
 */

#include "backend/common/backend.h"
#include "quant/ggml_dequant.h"
#include "formats/gguf.h"
#include "formats/hf_config.h"
#include "base/json.h"
#include "core/model_config.h"
#include "fit/model_fit.h"
#include "formats/model_store.h"
#include "formats/model_weight_manifest.h"
#include "runtime/scheduler/scheduler.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;
namespace fs = std::filesystem;

namespace
{

int g_failures = 0;

void check_impl(bool cond, const std::string &msg, const char *file, int line)
{
	if (!cond) {
		std::fprintf(stderr, "[FAIL] %s:%d: %s\n", file, line, msg.c_str());
		g_failures++;
	}
}

#define CHECK(cond, msg) check_impl((cond), (msg), __FILE__, __LINE__)

struct TempDir {
	fs::path path;
	explicit TempDir(const char *tag)
	{
		static uint64_t seq = 0u;
		path = fs::temp_directory_path() /
		       ("cinder_ws1c_" + std::string(tag) + "_" + std::to_string(::getpid()) + "_" +
		        std::to_string(seq++));
		fs::remove_all(path);
		fs::create_directories(path);
	}
	~TempDir()
	{
		std::error_code ec;
		fs::remove_all(path, ec);
	}
};

std::vector<float> det_weights(size_t n, uint32_t seed, float scale = 0.14f)
{
	std::vector<float> out(n);
	uint64_t st = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(seed) * 0xBF58476D1CE4E5B9ULL);
	for (size_t i = 0u; i < n; i++) {
		st ^= st >> 12;
		st ^= st << 25;
		st ^= st >> 27;
		const uint64_t r = st * 2685821657736338717ULL;
		const float u = static_cast<float>((r >> 40) & 0xFFFFFFu) / 16777216.0f;
		out[i] = (u * 2.0f - 1.0f) * scale;
	}
	return out;
}

std::vector<float> det_pos_weights(size_t n, uint32_t seed, float lo = 0.7f, float hi = 1.3f)
{
	std::vector<float> v = det_weights(n, seed, 1.0f);
	for (float &x : v)
		x = lo + (x * 0.5f + 0.5f) * (hi - lo);
	return v;
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size())
		return 1e9f;
	float m = 0.0f;
	for (size_t i = 0u; i < a.size(); i++)
		m = std::max(m, std::fabs(a[i] - b[i]));
	return m;
}

bool write_text_file(const fs::path &p, const std::string &text)
{
	std::ofstream f(p, std::ios::binary);
	if (!f)
		return false;
	f.write(text.data(), static_cast<std::streamsize>(text.size()));
	return static_cast<bool>(f);
}

class MiniGgufWriter
{
public:
	struct Kv {
		std::string key;
		uint32_t type = 0u;
		std::vector<uint8_t> payload;
	};
	struct Tensor {
		std::string name;
		std::vector<uint64_t> dims;
		uint32_t ggml_type = 0u;
		std::vector<uint8_t> data;
	};

	static void push_u32(std::vector<uint8_t> &b, uint32_t v)
	{
		for (int i = 0; i < 4; i++)
			b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
	}
	static void push_u64(std::vector<uint8_t> &b, uint64_t v)
	{
		for (int i = 0; i < 8; i++)
			b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
	}
	static void push_f32(std::vector<uint8_t> &b, float v)
	{
		uint32_t u = 0u;
		std::memcpy(&u, &v, 4u);
		push_u32(b, u);
	}
	static void push_str(std::vector<uint8_t> &b, const std::string &s)
	{
		push_u64(b, s.size());
		b.insert(b.end(), s.begin(), s.end());
	}

	void add_string(const std::string &k, const std::string &v)
	{
		Kv kv{k, 8u, {}};
		push_str(kv.payload, v);
		kvs_.push_back(std::move(kv));
	}
	void add_u32(const std::string &k, uint32_t v)
	{
		Kv kv{k, 4u, {}};
		push_u32(kv.payload, v);
		kvs_.push_back(std::move(kv));
	}
	void add_u32_array(const std::string &k, const std::vector<uint32_t> &arr)
	{
		Kv kv{k, 9u, {}};
		push_u32(kv.payload, 4u);
		push_u64(kv.payload, arr.size());
		for (uint32_t v : arr)
			push_u32(kv.payload, v);
		kvs_.push_back(std::move(kv));
	}
	void add_string_array(const std::string &k, const std::vector<std::string> &arr)
	{
		Kv kv{k, 9u, {}};
		push_u32(kv.payload, 8u);
		push_u64(kv.payload, arr.size());
		for (const std::string &v : arr)
			push_str(kv.payload, v);
		kvs_.push_back(std::move(kv));
	}
	void add_f32(const std::string &k, float v)
	{
		Kv kv{k, 6u, {}};
		push_f32(kv.payload, v);
		kvs_.push_back(std::move(kv));
	}
	void add_bool(const std::string &k, bool v)
	{
		Kv kv{k, 7u, {}};
		kv.payload.push_back(v ? 1u : 0u);
		kvs_.push_back(std::move(kv));
	}
	void add_f32_tensor(const std::string &name, const std::vector<uint64_t> &dims,
	                    const std::vector<float> &vals)
	{
		Tensor t;
		t.name = name;
		t.dims = dims;
		t.ggml_type = 0u; /* F32 */
		t.data.resize(vals.size() * sizeof(float));
		std::memcpy(t.data.data(), vals.data(), t.data.size());
		tensors_.push_back(std::move(t));
	}

	bool write(const fs::path &path) const
	{
		std::vector<uint8_t> hdr;
		hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
		push_u32(hdr, 3u);
		push_u64(hdr, tensors_.size());
		push_u64(hdr, kvs_.size());
		for (const auto &kv : kvs_) {
			push_str(hdr, kv.key);
			push_u32(hdr, kv.type);
			hdr.insert(hdr.end(), kv.payload.begin(), kv.payload.end());
		}

		constexpr uint64_t kAlign = 32u;
		std::vector<uint64_t> offsets(tensors_.size(), 0u);
		uint64_t cur = 0u;
		for (size_t i = 0u; i < tensors_.size(); i++) {
			cur = (cur + kAlign - 1u) & ~(kAlign - 1u);
			offsets[i] = cur;
			cur += tensors_[i].data.size();
		}
		for (size_t i = 0u; i < tensors_.size(); i++) {
			const auto &t = tensors_[i];
			push_str(hdr, t.name);
			push_u32(hdr, static_cast<uint32_t>(t.dims.size()));
			for (uint64_t d : t.dims)
				push_u64(hdr, d);
			push_u32(hdr, t.ggml_type);
			push_u64(hdr, offsets[i]);
		}
		while ((hdr.size() % kAlign) != 0u)
			hdr.push_back(0u);

		std::ofstream f(path, std::ios::binary);
		if (!f)
			return false;
		f.write(reinterpret_cast<const char *>(hdr.data()),
		        static_cast<std::streamsize>(hdr.size()));
		uint64_t written = 0u;
		for (size_t i = 0u; i < tensors_.size(); i++) {
			while (written < offsets[i]) {
				char z = 0;
				f.write(&z, 1);
				written++;
			}
			f.write(reinterpret_cast<const char *>(tensors_[i].data.data()),
			        static_cast<std::streamsize>(tensors_[i].data.size()));
			written += tensors_[i].data.size();
		}
		return static_cast<bool>(f);
	}

private:
	std::vector<Kv> kvs_;
	std::vector<Tensor> tensors_;
};

class MiniSafetensorsWriter
{
public:
	struct Entry {
		std::string name;
		std::string dtype;
		std::vector<uint64_t> shape;
		std::vector<uint8_t> bytes;
	};

	void add_f32(const std::string &name, const std::vector<uint64_t> &shape,
	             const std::vector<float> &vals)
	{
		Entry e;
		e.name = name;
		e.dtype = "F32";
		e.shape = shape;
		e.bytes.resize(vals.size() * sizeof(float));
		std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
		entries_.push_back(std::move(e));
	}

	void add_raw(const std::string &name, const std::string &dtype,
	             const std::vector<uint64_t> &shape, const std::vector<uint8_t> &raw)
	{
		entries_.push_back(Entry{name, dtype, shape, raw});
	}

	bool write(const fs::path &path) const
	{
		JsonValue hdr = JsonValue::make_object();
		uint64_t off = 0u;
		for (const auto &e : entries_) {
			const uint64_t nb = e.bytes.size();
			JsonValue obj = JsonValue::make_object();
			obj["dtype"] = e.dtype;
			JsonValue sh = JsonValue::make_array();
			for (uint64_t d : e.shape)
				sh.push_back(static_cast<int64_t>(d));
			obj["shape"] = std::move(sh);
			JsonValue offs = JsonValue::make_array();
			offs.push_back(static_cast<int64_t>(off));
			offs.push_back(static_cast<int64_t>(off + nb));
			obj["data_offsets"] = std::move(offs);
			hdr[e.name] = std::move(obj);
			off += nb;
		}
		std::string hstr = json_stringify(hdr);
		while ((hstr.size() % 8u) != 0u)
			hstr.push_back(' ');
		const uint64_t hlen = hstr.size();
		std::ofstream f(path, std::ios::binary);
		if (!f)
			return false;
		uint8_t len_le[8];
		for (int i = 0; i < 8; i++)
			len_le[i] = static_cast<uint8_t>((hlen >> (8 * i)) & 0xFFu);
		f.write(reinterpret_cast<const char *>(len_le), 8);
		f.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
		for (const auto &e : entries_) {
			if (!e.bytes.empty()) {
				f.write(reinterpret_cast<const char *>(e.bytes.data()),
				        static_cast<std::streamsize>(e.bytes.size()));
			}
		}
		return static_cast<bool>(f);
	}

private:
	std::vector<Entry> entries_;
};

void add_minimal_gguf_tokenizer(MiniGgufWriter &w, uint32_t vocab_size)
{
	w.add_string("tokenizer.ggml.model", "gpt2");
	std::vector<std::string> toks;
	toks.reserve(vocab_size);
	for (uint32_t i = 0u; i < vocab_size; i++)
		toks.push_back("t" + std::to_string(i));
	w.add_string_array("tokenizer.ggml.tokens", toks);
	w.add_u32("tokenizer.ggml.bos_token_id", 0u);
	w.add_u32("tokenizer.ggml.eos_token_id", 1u);
}

void write_minimal_hf_tokenizer(const fs::path &dir, uint32_t vocab_size)
{
	JsonValue vocab = JsonValue::make_object();
	for (uint32_t i = 0u; i < vocab_size; i++)
		vocab["t" + std::to_string(i)] = static_cast<int64_t>(i);
	JsonValue model = JsonValue::make_object();
	model["type"] = std::string("BPE");
	model["vocab"] = std::move(vocab);
	model["merges"] = JsonValue::make_array();
	JsonValue root = JsonValue::make_object();
	root["version"] = std::string("1.0");
	root["model"] = std::move(model);
	write_text_file(dir / "tokenizer.json", json_stringify(root));
}

/* Evaluate final-token logits for a prompt using prefill vs token-by-token decode. */
bool eval_prefill_and_decode(const ModelStore &store, const ModelConfig &cfg,
                             const std::vector<int32_t> &toks, std::vector<float> &out_prefill,
                             std::vector<float> &out_decode,
                             RecurrentStateFormat live_fmt = RecurrentStateFormat::Fp32,
                             RecurrentStateFormat cached_fmt = RecurrentStateFormat::Fp32)
{
	auto be = create_cpu_backend();
	if (!be)
		return false;
	if (be->load_model(store, cfg, 0u, cfg.n_layers, true, true) != 0)
		return false;
	KvPoolConfig kv{};
	kv.max_seq_len = 64u;
	kv.max_slots = 4u;
	kv.prefill_chunk = 16u;
	kv.live_state_format = live_fmt;
	kv.cached_state_format = cached_fmt;
	if (be->alloc_state_paged(kv) != 0)
		return false;

	const uint32_t n = static_cast<uint32_t>(toks.size());
	BatchItem bi0{0u, n - 1u};
	if (be->reserve_batch_kv_blocks(&bi0, 1u) != 0)
		return false;
	out_prefill.assign(cfg.vocab_size, 0.0f);
	if (be->embed_tokens(toks.data(), n) != 0)
		return false;
	if (be->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, n) != 0)
		return false;
	if (be->final_norm_and_lm_head(n, true, out_prefill.data()) != 0)
		return false;

	/* Token-by-token on slot 1 */
	out_decode.assign(cfg.vocab_size, 0.0f);
	for (uint32_t i = 0u; i < n; i++) {
		BatchItem bi1{1u, i};
		if (be->reserve_batch_kv_blocks(&bi1, 1u) != 0)
			return false;
		if (be->embed_tokens(&toks[i], 1u) != 0)
			return false;
		if (be->run_layer_range_slot(0u, cfg.n_layers, 1u, i, 1u) != 0)
			return false;
		if (i + 1u == n) {
			if (be->final_norm_and_lm_head(1u, true, out_decode.data()) != 0)
				return false;
		}
	}
	return true;
}

/* Verify multi-slot batched decode matches solo decode, plus StateSnapshot & history rollback. */
void verify_batch_snapshot_and_history(const ModelStore &store, const ModelConfig &cfg,
                                       const std::vector<int32_t> &prompt_a,
                                       const std::vector<int32_t> &prompt_b, int32_t next_a,
                                       int32_t next_b, const char *label)
{
	auto be = create_cpu_backend();
	CHECK(be != nullptr, std::string(label) + ": create_cpu_backend");
	CHECK(be->load_model(store, cfg, 0u, cfg.n_layers, true, true) == 0,
	      std::string(label) + ": load_model");
	KvPoolConfig kv{};
	kv.max_seq_len = 64u;
	kv.max_slots = 4u;
	kv.prefill_chunk = 16u;
	CHECK(be->alloc_state_paged(kv) == 0, std::string(label) + ": alloc_state_paged");

	const uint32_t na = static_cast<uint32_t>(prompt_a.size());
	const uint32_t nb = static_cast<uint32_t>(prompt_b.size());

	/* Prefill slot 0 (prompt_a) and slot 1 (prompt_b), copy to slots 2 and 3 */
	BatchItem r0{0u, na - 1u}, r1{1u, nb - 1u};
	CHECK(be->reserve_batch_kv_blocks(&r0, 1u) == 0 &&
	              be->reserve_batch_kv_blocks(&r1, 1u) == 0,
	      std::string(label) + ": reserve prefill");
	CHECK(be->embed_tokens(prompt_a.data(), na) == 0, std::string(label) + ": embed a");
	CHECK(be->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, na) == 0,
	      std::string(label) + ": fwd a");
	CHECK(be->embed_tokens(prompt_b.data(), nb) == 0, std::string(label) + ": embed b");
	CHECK(be->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, nb) == 0,
	      std::string(label) + ": fwd b");

	/* Snapshot slot 0 and restore into slot 2; snapshot slot 1 and restore into slot 3 */
	StateSnapshot snap_a{}, snap_b{};
	CHECK(be->capture_state_snapshot_slot(0u, na, 0u, snap_a) == 0,
	      std::string(label) + ": capture snap_a");
	CHECK(be->capture_state_snapshot_slot(1u, nb, 0u, snap_b) == 0,
	      std::string(label) + ": capture snap_b");
	CHECK(be->restore_state_snapshot_slot(2u, snap_a, na) == 0,
	      std::string(label) + ": restore snap_a -> slot 2");
	CHECK(be->restore_state_snapshot_slot(3u, snap_b, nb) == 0,
	      std::string(label) + ": restore snap_b -> slot 3");

	/* Solo decode next_a on slot 0 and next_b on slot 1 */
	std::vector<float> solo_a(cfg.vocab_size, 0.0f);
	std::vector<float> solo_b(cfg.vocab_size, 0.0f);
	BatchItem ra{0u, na}, rb{1u, nb};
	CHECK(be->reserve_batch_kv_blocks(&ra, 1u) == 0 && be->embed_tokens(&next_a, 1u) == 0 &&
	              be->run_layer_range_slot(0u, cfg.n_layers, 0u, na, 1u) == 0 &&
	              be->final_norm_and_lm_head(1u, true, solo_a.data()) == 0,
	      std::string(label) + ": solo decode a");
	CHECK(be->reserve_batch_kv_blocks(&rb, 1u) == 0 && be->embed_tokens(&next_b, 1u) == 0 &&
	              be->run_layer_range_slot(0u, cfg.n_layers, 1u, nb, 1u) == 0 &&
	              be->final_norm_and_lm_head(1u, true, solo_b.data()) == 0,
	      std::string(label) + ": solo decode b");

	/* Batched decode (next_a on slot 2, next_b on slot 3) */
	int32_t batch_toks[2] = {next_a, next_b};
	BatchItem items[2] = {{2u, na}, {3u, nb}};
	std::vector<float> batch_logits(2u * cfg.vocab_size, 0.0f);
	CHECK(be->reserve_batch_kv_blocks(items, 2u) == 0 &&
	              be->embed_tokens(batch_toks, 2u) == 0 &&
	              be->run_layer_range_batched(0u, cfg.n_layers, items, 2u) == 0 &&
	              be->final_norm_and_lm_head(2u, false, batch_logits.data()) == 0,
	      std::string(label) + ": batched decode");

	std::vector<float> ba(batch_logits.begin(), batch_logits.begin() + cfg.vocab_size);
	std::vector<float> bb(batch_logits.begin() + cfg.vocab_size, batch_logits.end());
	CHECK(max_abs_diff(solo_a, ba) < 1e-5f, std::string(label) + ": batch_a == solo_a");
	CHECK(max_abs_diff(solo_b, bb) < 1e-5f, std::string(label) + ": batch_b == solo_b");

	/* Speculative recurrent history commit/rollback check on slot 0 */
	CHECK(be->restore_state_snapshot_slot(0u, snap_a, na) == 0,
	      std::string(label) + ": restore snap_a for history");
	CHECK(be->snapshot_recurrent_state() == 0,
	      std::string(label) + ": snapshot_recurrent_state");
	CHECK(be->set_recurrent_history_mode(true, 4u) == 0,
	      std::string(label) + ": enable recurrent history");
	int32_t draft[2] = {next_a, next_b};
	BatchItem rd{0u, na + 1u};
	std::vector<float> draft_logits(2u * cfg.vocab_size, 0.0f);
	CHECK(be->reserve_batch_kv_blocks(&rd, 1u) == 0 && be->embed_tokens(draft, 2u) == 0 &&
	              be->run_layer_range_slot(0u, cfg.n_layers, 0u, na, 2u) == 0 &&
	              be->final_norm_and_lm_head(2u, false, draft_logits.data()) == 0,
	      std::string(label) + ": draft 2 tokens");
	/* Commit after first draft token (slot_idx = 0) and verify next token matches */
	CHECK(be->commit_recurrent_slot(0u) == 0,
	      std::string(label) + ": commit_recurrent_slot(0)");
	CHECK(be->set_recurrent_history_mode(false, 0u) == 0,
	      std::string(label) + ": disable recurrent history");
	std::vector<float> post_commit(cfg.vocab_size, 0.0f);
	CHECK(be->embed_tokens(&next_b, 1u) == 0 &&
	              be->run_layer_range_slot(0u, cfg.n_layers, 0u, na + 1u, 1u) == 0 &&
	              be->final_norm_and_lm_head(1u, true, post_commit.data()) == 0,
	      std::string(label) + ": post-commit token");
	std::vector<float> draft_tok1(draft_logits.begin() + cfg.vocab_size, draft_logits.end());
	CHECK(max_abs_diff(post_commit, draft_tok1) < 1e-5f,
	      std::string(label) + ": post-commit == 2nd draft token");
}

/* Verify DualGpuEngine Single / LayerSplit / ExpertSplit / PrefillDecode + PrefixCache. */
void verify_dual_gpu_modes(const fs::path &model_path, const std::vector<int32_t> &toks,
                           bool test_expert_split, const char *label)
{
	auto run_mode = [&](ExecMode mode, bool prefix_cache, std::vector<int32_t> &out_toks) {
		DualGpuEngine eng;
		EngineOptions opts{};
		opts.model_path = model_path.string();
		opts.mode = mode;
		opts.first_gpu = GpuChoice::Cpu;
		opts.second_gpu = GpuChoice::Cpu;
		opts.prefill_gpu = GpuChoice::Cpu;
		opts.decode_gpu = GpuChoice::Cpu;
		opts.context_len = 64u;
		opts.prefill_chunk = 8u;
		opts.max_batch_size = 2u;
		opts.prefix_cache_slots = prefix_cache ? 4u : 0u;
		opts.temperature = 0.0f;
		if (mode == ExecMode::LayerSplit)
			opts.split_layer = 1u;
		if (mode == ExecMode::ExpertSplit)
			opts.expert_ratio = 0.5f;
		std::string err;
		int rc = eng.init(opts, &err);
		if (rc != 0) {
			std::fprintf(stderr, "[%s] DualGpuEngine::init(mode=%d) failed: %d (%s)\n",
			             label, static_cast<int>(mode), rc, err.c_str());
			return false;
		}
		RunStats st{};
		rc = eng.generate(toks, 4u, st, nullptr, &err);
		if (rc != 0 || st.generated_ids.size() != 4u)
			return false;
		out_toks = st.generated_ids;
		if (prefix_cache) {
			/* Second request sharing prefix must produce identical greedy tokens */
			RunStats st2{};
			rc = eng.generate(toks, 4u, st2, nullptr, &err);
			if (rc != 0 || st2.generated_ids != out_toks)
				return false;
		}
		return true;
	};

	std::vector<int32_t> ref_toks, ls_toks, es_toks, pd_toks;
	CHECK(run_mode(ExecMode::SingleCpu, true, ref_toks),
	      std::string(label) + ": DualGpuEngine SingleCpu + PrefixCache");
	CHECK(run_mode(ExecMode::LayerSplit, false, ls_toks),
	      std::string(label) + ": DualGpuEngine LayerSplit");
	CHECK(ls_toks == ref_toks, std::string(label) + ": LayerSplit == SingleCpu");
	if (test_expert_split) {
		CHECK(run_mode(ExecMode::ExpertSplit, false, es_toks),
		      std::string(label) + ": DualGpuEngine ExpertSplit");
		CHECK(es_toks == ref_toks, std::string(label) + ": ExpertSplit == SingleCpu");
	}
	CHECK(run_mode(ExecMode::PrefillDecode, false, pd_toks),
	      std::string(label) + ": DualGpuEngine PrefillDecode");
	CHECK(pd_toks == ref_toks, std::string(label) + ": PrefillDecode == SingleCpu");
}

/* ========================================================================== */
/* 1. Nemotron-H / Nemotron-3 (M, *, -, E with latent MoE + ignored mtp.*)   */
/* ========================================================================== */

void test_nemotron_h_gguf_and_hf()
{
	std::printf("--- test_nemotron_h_gguf_and_hf ---\n");
	TempDir tmp("nemotron_h");

	const uint32_t V = 32u;
	const uint32_t D = 16u;
	const uint32_t H = 2u;
	const uint32_t KV = 1u;
	const uint32_t HD = 8u;
	const uint32_t D_FF = 24u;
	const uint32_t D_LAT = 12u;
	const uint32_t D_FF_EXP = 16u;
	const uint32_t D_FF_SH = 20u;
	const uint32_t N_EXP = 4u;
	const uint32_t TOP_K = 2u;
	/* Mamba-2 geometry */
	const uint32_t M_HEADS = 4u;
	const uint32_t M_HD = 8u;
	const uint32_t M_INNER = M_HEADS * M_HD; /* 32 */
	const uint32_t M_GROUPS = 2u;
	const uint32_t M_DSTATE = 4u;
	const uint32_t M_CONV_K = 4u;
	const uint32_t M_CONV_DIM = M_INNER + 2u * M_GROUPS * M_DSTATE; /* 48 */
	const uint32_t M_IN_DIM = M_INNER + M_CONV_DIM + M_HEADS;       /* 84 */

	const auto tok_embd = det_weights(V * D, 100u);
	const auto out_norm = det_pos_weights(D, 101u);
	const auto out_head = det_weights(V * D, 102u);

	/* Layer 0: Mamba2 */
	const auto l0_norm = det_pos_weights(D, 110u);
	const auto l0_in = det_weights(M_IN_DIM * D, 111u);
	const auto l0_conv_w = det_weights(M_CONV_DIM * M_CONV_K, 112u);
	const auto l0_conv_b = det_weights(M_CONV_DIM, 113u, 0.05f);
	const auto l0_dt_b = det_weights(M_HEADS, 114u, 0.3f);
	const auto l0_a_log = det_weights(M_HEADS, 115u, 0.4f);
	std::vector<float> l0_a_negexp(M_HEADS);
	for (uint32_t i = 0u; i < M_HEADS; i++)
		l0_a_negexp[i] = -std::exp(l0_a_log[i]);
	const auto l0_d = det_pos_weights(M_HEADS, 116u, 0.5f, 1.5f);
	const auto l0_ssm_norm = det_pos_weights(M_INNER, 117u);
	const auto l0_out = det_weights(D * M_INNER, 118u);

	/* Layer 1: FullAttention (NoPE) */
	const auto l1_norm = det_pos_weights(D, 120u);
	const auto l1_q = det_weights(H * HD * D, 121u);
	const auto l1_k = det_weights(KV * HD * D, 122u);
	const auto l1_v = det_weights(KV * HD * D, 123u);
	const auto l1_o = det_weights(D * H * HD, 124u);

	/* Layer 2: MlpOnly (2-matrix ReLU^2) */
	const auto l2_norm = det_pos_weights(D, 130u);
	const auto l2_up = det_weights(D_FF * D, 131u);
	const auto l2_down = det_weights(D * D_FF, 132u);

	/* Layer 3: MoeOnly (latent ReLU^2 + shared ReLU^2 + noaux_tc) */
	const auto l3_norm = det_pos_weights(D, 140u);
	const auto l3_router = det_weights(N_EXP * D, 141u);
	const auto l3_rbias = det_weights(N_EXP, 142u, 0.2f);
	const auto l3_lat_down = det_weights(D_LAT * D, 143u);
	const auto l3_lat_up = det_weights(D * D_LAT, 144u);
	const auto l3_up_exps = det_weights(N_EXP * D_FF_EXP * D_LAT, 145u);
	const auto l3_down_exps = det_weights(N_EXP * D_LAT * D_FF_EXP, 146u);
	const auto l3_sh_up = det_weights(D_FF_SH * D, 147u);
	const auto l3_sh_down = det_weights(D * D_FF_SH, 148u);

	/* Build GGUF */
	fs::path gguf_path = tmp.path / "nemotron_h.gguf";
	{
		MiniGgufWriter w;
		w.add_string("general.architecture", "nemotron_h_moe");
		w.add_u32("nemotron_h_moe.block_count", 4u);
		w.add_u32("nemotron_h_moe.embedding_length", D);
		w.add_u32("nemotron_h_moe.context_length", 128u);
		w.add_u32_array("nemotron_h_moe.attention.head_count", {0u, H, 0u, 0u});
		w.add_u32_array("nemotron_h_moe.attention.head_count_kv", {0u, KV, 0u, 0u});
		w.add_u32("nemotron_h_moe.attention.key_length", HD);
		w.add_u32("nemotron_h_moe.attention.value_length", HD);
		w.add_f32("nemotron_h_moe.attention.layer_norm_rms_epsilon", 1e-5f);
		w.add_u32_array("nemotron_h_moe.feed_forward_length", {0u, 0u, D_FF, 0u});
		w.add_u32("nemotron_h_moe.ssm.conv_kernel", M_CONV_K);
		w.add_u32("nemotron_h_moe.ssm.state_size", M_DSTATE);
		w.add_u32("nemotron_h_moe.ssm.group_count", M_GROUPS);
		w.add_u32("nemotron_h_moe.ssm.inner_size", M_INNER);
		w.add_u32("nemotron_h_moe.ssm.time_step_rank", M_HEADS);
		w.add_u32("nemotron_h_moe.expert_count", N_EXP);
		w.add_u32("nemotron_h_moe.expert_used_count", TOP_K);
		w.add_u32("nemotron_h_moe.expert_feed_forward_length", D_FF_EXP);
		w.add_u32("nemotron_h_moe.expert_shared_feed_forward_length", D_FF_SH);
		w.add_u32("nemotron_h_moe.moe_latent_size", D_LAT);
		w.add_bool("nemotron_h_moe.expert_weights_norm", true);
		w.add_f32("nemotron_h_moe.expert_weights_scale", 2.5f);
		add_minimal_gguf_tokenizer(w, V);

		w.add_f32_tensor("token_embd.weight", {D, V}, tok_embd);
		w.add_f32_tensor("output_norm.weight", {D}, out_norm);
		w.add_f32_tensor("output.weight", {D, V}, out_head);

		/* blk.0 Mamba2 (test 2D {1, M_HEADS} ssm_a/ssm_d and 2D {M_INNER/g, g} ssm_norm!) */
		w.add_f32_tensor("blk.0.attn_norm.weight", {D}, l0_norm);
		w.add_f32_tensor("blk.0.ssm_in.weight", {D, M_IN_DIM}, l0_in);
		w.add_f32_tensor("blk.0.ssm_conv1d.weight", {M_CONV_K, M_CONV_DIM}, l0_conv_w);
		w.add_f32_tensor("blk.0.ssm_conv1d.bias", {M_CONV_DIM}, l0_conv_b);
		w.add_f32_tensor("blk.0.ssm_dt.bias", {M_HEADS}, l0_dt_b);
		w.add_f32_tensor("blk.0.ssm_a", {1u, M_HEADS}, l0_a_negexp);
		w.add_f32_tensor("blk.0.ssm_d", {1u, M_HEADS}, l0_d);
		w.add_f32_tensor("blk.0.ssm_norm.weight", {M_INNER / M_GROUPS, M_GROUPS},
		                 l0_ssm_norm);
		w.add_f32_tensor("blk.0.ssm_out.weight", {M_INNER, D}, l0_out);

		/* blk.1 FullAttention */
		w.add_f32_tensor("blk.1.attn_norm.weight", {D}, l1_norm);
		w.add_f32_tensor("blk.1.attn_q.weight", {D, H * HD}, l1_q);
		w.add_f32_tensor("blk.1.attn_k.weight", {D, KV * HD}, l1_k);
		w.add_f32_tensor("blk.1.attn_v.weight", {D, KV * HD}, l1_v);
		w.add_f32_tensor("blk.1.attn_output.weight", {H * HD, D}, l1_o);

		/* blk.2 MlpOnly */
		w.add_f32_tensor("blk.2.attn_norm.weight", {D}, l2_norm);
		w.add_f32_tensor("blk.2.ffn_up.weight", {D, D_FF}, l2_up);
		w.add_f32_tensor("blk.2.ffn_down.weight", {D_FF, D}, l2_down);

		/* blk.3 MoeOnly */
		w.add_f32_tensor("blk.3.attn_norm.weight", {D}, l3_norm);
		w.add_f32_tensor("blk.3.ffn_gate_inp.weight", {D, N_EXP}, l3_router);
		w.add_f32_tensor("blk.3.exp_probs_b.bias", {N_EXP}, l3_rbias);
		w.add_f32_tensor("blk.3.ffn_latent_down.weight", {D, D_LAT}, l3_lat_down);
		w.add_f32_tensor("blk.3.ffn_latent_up.weight", {D_LAT, D}, l3_lat_up);
		w.add_f32_tensor("blk.3.ffn_up_exps.weight", {D_LAT, D_FF_EXP, N_EXP}, l3_up_exps);
		w.add_f32_tensor("blk.3.ffn_down_exps.weight", {D_FF_EXP, D_LAT, N_EXP},
		                 l3_down_exps);
		w.add_f32_tensor("blk.3.ffn_up_shexp.weight", {D, D_FF_SH}, l3_sh_up);
		w.add_f32_tensor("blk.3.ffn_down_shexp.weight", {D_FF_SH, D}, l3_sh_down);

		CHECK(w.write(gguf_path), "write nemotron_h.gguf");
	}

	/* Build HF safetensors directory with backbone.* + per-expert 2-matrix weights + ignored mtp.* */
	fs::path hf_dir = tmp.path / "nemotron_h_hf";
	fs::create_directories(hf_dir);
	{
		JsonValue cfg = JsonValue::make_object();
		cfg["model_type"] = std::string("nemotron_h");
		cfg["vocab_size"] = static_cast<int64_t>(V);
		cfg["hidden_size"] = static_cast<int64_t>(D);
		cfg["num_hidden_layers"] = static_cast<int64_t>(4);
		cfg["hybrid_override_pattern"] = std::string("M*-E");
		cfg["num_attention_heads"] = static_cast<int64_t>(H);
		cfg["num_key_value_heads"] = static_cast<int64_t>(KV);
		cfg["head_dim"] = static_cast<int64_t>(HD);
		cfg["intermediate_size"] = static_cast<int64_t>(D_FF);
		cfg["max_position_embeddings"] = static_cast<int64_t>(128);
		cfg["layer_norm_epsilon"] = 1e-5;
		cfg["mamba_num_heads"] = static_cast<int64_t>(M_HEADS);
		cfg["mamba_head_dim"] = static_cast<int64_t>(M_HD);
		cfg["ssm_state_size"] = static_cast<int64_t>(M_DSTATE);
		cfg["n_groups"] = static_cast<int64_t>(M_GROUPS);
		cfg["conv_kernel"] = static_cast<int64_t>(M_CONV_K);
		cfg["n_routed_experts"] = static_cast<int64_t>(N_EXP);
		cfg["num_experts_per_tok"] = static_cast<int64_t>(TOP_K);
		cfg["moe_intermediate_size"] = static_cast<int64_t>(D_FF_EXP);
		cfg["moe_shared_expert_intermediate_size"] = static_cast<int64_t>(D_FF_SH);
		cfg["moe_latent_size"] = static_cast<int64_t>(D_LAT);
		cfg["routed_scaling_factor"] = 2.5;
		cfg["norm_topk_prob"] = true;
		cfg["tie_word_embeddings"] = false;
		/* Verify HF config.json accepts Python json.dump() Infinity in time_step_limit */
		std::string cfg_str = json_stringify(cfg);
		cfg_str.pop_back();
		cfg_str += ",\"time_step_limit\":[0.0,Infinity]}";
		CHECK(write_text_file(hf_dir / "config.json", cfg_str), "write nemotron config");
		write_minimal_hf_tokenizer(hf_dir, V);

		MiniSafetensorsWriter sw;
		sw.add_f32("backbone.embeddings.weight", {V, D}, tok_embd);
		sw.add_f32("backbone.norm_f.weight", {D}, out_norm);
		sw.add_f32("lm_head.weight", {V, D}, out_head);

		sw.add_f32("backbone.layers.0.norm.weight", {D}, l0_norm);
		sw.add_f32("backbone.layers.0.mixer.in_proj.weight", {M_IN_DIM, D}, l0_in);
		sw.add_f32("backbone.layers.0.mixer.conv1d.weight", {M_CONV_DIM, 1u, M_CONV_K},
		           l0_conv_w);
		sw.add_f32("backbone.layers.0.mixer.conv1d.bias", {M_CONV_DIM}, l0_conv_b);
		sw.add_f32("backbone.layers.0.mixer.dt_bias", {M_HEADS}, l0_dt_b);
		sw.add_f32("backbone.layers.0.mixer.A_log", {M_HEADS}, l0_a_log);
		sw.add_f32("backbone.layers.0.mixer.D", {M_HEADS}, l0_d);
		sw.add_f32("backbone.layers.0.mixer.norm.weight", {M_INNER}, l0_ssm_norm);
		sw.add_f32("backbone.layers.0.mixer.out_proj.weight", {D, M_INNER}, l0_out);

		sw.add_f32("backbone.layers.1.norm.weight", {D}, l1_norm);
		sw.add_f32("backbone.layers.1.mixer.q_proj.weight", {H * HD, D}, l1_q);
		sw.add_f32("backbone.layers.1.mixer.k_proj.weight", {KV * HD, D}, l1_k);
		sw.add_f32("backbone.layers.1.mixer.v_proj.weight", {KV * HD, D}, l1_v);
		sw.add_f32("backbone.layers.1.mixer.o_proj.weight", {D, H * HD}, l1_o);

		sw.add_f32("backbone.layers.2.norm.weight", {D}, l2_norm);
		sw.add_f32("backbone.layers.2.mixer.up_proj.weight", {D_FF, D}, l2_up);
		sw.add_f32("backbone.layers.2.mixer.down_proj.weight", {D, D_FF}, l2_down);

		sw.add_f32("backbone.layers.3.norm.weight", {D}, l3_norm);
		sw.add_f32("backbone.layers.3.mixer.gate.weight", {N_EXP, D}, l3_router);
		sw.add_f32("backbone.layers.3.mixer.gate.e_score_correction_bias", {N_EXP},
		           l3_rbias);
		sw.add_f32("backbone.layers.3.mixer.fc1_latent_proj.weight", {D_LAT, D},
		           l3_lat_down);
		sw.add_f32("backbone.layers.3.mixer.fc2_latent_proj.weight", {D, D_LAT}, l3_lat_up);
		for (uint32_t e = 0u; e < N_EXP; e++) {
			std::vector<float> eu(l3_up_exps.begin() + e * D_FF_EXP * D_LAT,
			                      l3_up_exps.begin() + (e + 1u) * D_FF_EXP * D_LAT);
			std::vector<float> ed(l3_down_exps.begin() + e * D_LAT * D_FF_EXP,
			                      l3_down_exps.begin() + (e + 1u) * D_LAT * D_FF_EXP);
			sw.add_f32("backbone.layers.3.mixer.experts." + std::to_string(e) +
			                   ".up_proj.weight",
			           {D_FF_EXP, D_LAT}, eu);
			sw.add_f32("backbone.layers.3.mixer.experts." + std::to_string(e) +
			                   ".down_proj.weight",
			           {D_LAT, D_FF_EXP}, ed);
		}
		sw.add_f32("backbone.layers.3.mixer.shared_experts.up_proj.weight", {D_FF_SH, D},
		           l3_sh_up);
		sw.add_f32("backbone.layers.3.mixer.shared_experts.down_proj.weight", {D, D_FF_SH},
		           l3_sh_down);
		/* Trailing MTP keys must be cleanly ignored */
		sw.add_f32("mtp.layers.0.norm.weight", {D}, l0_norm);
		sw.add_f32("mtp.layers.0.enorm.weight", {D}, l0_norm);

		CHECK(sw.write(hf_dir / "model.safetensors"), "write nemotron model.safetensors");
	}

	std::unique_ptr<ModelStore> gstore, hstore;
	ModelConfig gcfg{}, hcfg{};
	std::string err;
	CHECK(open_model_store(gguf_path.string(), gstore, &err) == 0,
	      "open nemotron GGUF: " + err);
	CHECK(gstore->parse_model_config(gcfg, &err) == 0, "parse nemotron GGUF cfg: " + err);
	CHECK(open_model_store(hf_dir.string(), hstore, &err) == 0, "open nemotron HF: " + err);
	CHECK(hstore->parse_model_config(hcfg, &err) == 0, "parse nemotron HF cfg: " + err);

	CHECK(gcfg.arch == ArchKind::NemotronH && hcfg.arch == ArchKind::NemotronH,
	      "NemotronH arch");
	CHECK(gcfg.single_sublayer_blocks && hcfg.single_sublayer_blocks,
	      "NemotronH single_sublayer_blocks");
	CHECK(gcfg.layer_kind(0u) == LayerKind::Mamba2 &&
	              gcfg.layer_kind(1u) == LayerKind::FullAttention &&
	              gcfg.layer_kind(2u) == LayerKind::MlpOnly &&
	              gcfg.layer_kind(3u) == LayerKind::MoeOnly,
	      "NemotronH GGUF layer kinds");
	CHECK(hcfg.layer_kind(0u) == LayerKind::Mamba2 &&
	              hcfg.layer_kind(1u) == LayerKind::FullAttention &&
	              hcfg.layer_kind(2u) == LayerKind::MlpOnly &&
	              hcfg.layer_kind(3u) == LayerKind::MoeOnly,
	      "NemotronH HF layer kinds");
	CHECK(gcfg.ssm_norm_groups == M_GROUPS && hcfg.ssm_norm_groups == M_GROUPS,
	      "NemotronH ssm_norm_groups");
	CHECK(gcfg.moe_latent_size == D_LAT && hcfg.moe_latent_size == D_LAT,
	      "NemotronH moe_latent_size");
	CHECK(!gcfg.layer_uses_rope(1u) && !hcfg.layer_uses_rope(1u), "NemotronH NoPE");

	const std::vector<int32_t> prompt = {2, 5, 9, 3, 12};
	std::vector<float> gp, gd, hp, hd;
	CHECK(eval_prefill_and_decode(*gstore, gcfg, prompt, gp, gd),
	      "NemotronH GGUF prefill+decode");
	CHECK(eval_prefill_and_decode(*hstore, hcfg, prompt, hp, hd),
	      "NemotronH HF prefill+decode");
	CHECK(max_abs_diff(gp, gd) < 1e-5f, "NemotronH GGUF prefill == decode");
	CHECK(max_abs_diff(hp, hd) < 1e-5f, "NemotronH HF prefill == decode");
	CHECK(max_abs_diff(gp, hp) < 1e-5f, "NemotronH GGUF == HF logits");

	/* Also verify BF16 live / Q8_0 cached state snapshot round-trip */
	std::vector<float> bp, bd;
	CHECK(eval_prefill_and_decode(*gstore, gcfg, prompt, bp, bd, RecurrentStateFormat::Bf16,
	                              RecurrentStateFormat::Q8_0),
	      "NemotronH BF16 live / Q8_0 cached");
	CHECK(max_abs_diff(bp, bd) < 1e-5f, "NemotronH BF16 prefill == decode");

	verify_batch_snapshot_and_history(*gstore, gcfg, {2, 5, 9}, {4, 7}, 11, 13, "NemotronH");
	verify_dual_gpu_modes(gguf_path, prompt, /*test_expert_split=*/true, "NemotronH");

	/* Footprint check: only layer 0 contributes recurrent state (conv + S), layers 2 & 3 = 0 */
	ModelFootprint fp{};
	CHECK(inspect_model_footprint(gguf_path.string(), KvCacheType::F16, KvCacheType::F16, fp,
	                              &err) == 0,
	      "NemotronH inspect_model_footprint");
	const uint64_t expected_rec =
		static_cast<uint64_t>(M_CONV_DIM) * (M_CONV_K - 1u) * sizeof(float) +
		static_cast<uint64_t>(M_HEADS) * M_DSTATE * M_HD * sizeof(float);
	CHECK(fp.recurrent_state_per_slot == expected_rec,
	      "NemotronH exact recurrent_state_per_slot (MlpOnly/MoeOnly = 0)");
}

/* ========================================================================== */
/* 2. Liquid LFM2 / LFM2-MoE (ShortConv + QK-norm GQA + token_embd_norm)     */
/* ========================================================================== */

void test_lfm2_gguf_and_hf()
{
	std::printf("--- test_lfm2_gguf_and_hf ---\n");
	TempDir tmp("lfm2");

	const uint32_t V = 32u;
	const uint32_t D = 16u;
	const uint32_t H = 2u;
	const uint32_t KV = 1u;
	const uint32_t HD = 8u;
	const uint32_t D_FF = 24u;
	const uint32_t D_FF_EXP = 16u;
	const uint32_t N_EXP = 4u;
	const uint32_t TOP_K = 2u;
	const uint32_t L_CACHE = 3u;

	const auto tok_embd = det_weights(V * D, 200u);
	const auto out_norm = det_pos_weights(D, 201u);

	struct LfmLayerW {
		std::vector<float> anorm, fnorm;
		std::vector<float> sc_in, sc_conv, sc_out;
		std::vector<float> q, k, v, o, qn, kn;
		std::vector<float> fg, fu, fd;
		std::vector<float> router, rbias, ge, ue, de;
	};
	std::vector<LfmLayerW> lw(4);
	for (uint32_t l = 0u; l < 4u; l++) {
		const uint32_t s = 210u + l * 20u;
		lw[l].anorm = det_pos_weights(D, s + 0u);
		lw[l].fnorm = det_pos_weights(D, s + 1u);
		if ((l & 1u) == 0u) {
			lw[l].sc_in = det_weights(3u * D * D, s + 2u);
			lw[l].sc_conv = det_weights(D * L_CACHE, s + 3u);
			lw[l].sc_out = det_weights(D * D, s + 4u);
		} else {
			lw[l].q = det_weights(H * HD * D, s + 2u);
			lw[l].k = det_weights(KV * HD * D, s + 3u);
			lw[l].v = det_weights(KV * HD * D, s + 4u);
			lw[l].o = det_weights(D * H * HD, s + 5u);
			lw[l].qn = det_pos_weights(HD, s + 6u);
			lw[l].kn = det_pos_weights(HD, s + 7u);
		}
		if (l < 2u) {
			lw[l].fg = det_weights(D_FF * D, s + 10u);
			lw[l].fu = det_weights(D_FF * D, s + 11u);
			lw[l].fd = det_weights(D * D_FF, s + 12u);
		} else {
			lw[l].router = det_weights(N_EXP * D, s + 10u);
			lw[l].rbias = det_weights(N_EXP, s + 11u, 0.25f);
			lw[l].ge = det_weights(N_EXP * D_FF_EXP * D, s + 12u);
			lw[l].ue = det_weights(N_EXP * D_FF_EXP * D, s + 13u);
			lw[l].de = det_weights(N_EXP * D * D_FF_EXP, s + 14u);
		}
	}

	/* Build GGUF using llama.cpp's LFM2 final norm name `token_embd_norm.weight` */
	fs::path gguf_path = tmp.path / "lfm2moe.gguf";
	{
		MiniGgufWriter w;
		w.add_string("general.architecture", "lfm2moe");
		w.add_u32("lfm2moe.block_count", 4u);
		w.add_u32("lfm2moe.embedding_length", D);
		w.add_u32("lfm2moe.context_length", 128u);
		w.add_u32_array("lfm2moe.attention.head_count", {0u, H, 0u, H});
		w.add_u32_array("lfm2moe.attention.head_count_kv", {0u, KV, 0u, KV});
		w.add_u32("lfm2moe.attention.key_length", HD);
		w.add_u32("lfm2moe.attention.value_length", HD);
		w.add_f32("lfm2moe.attention.layer_norm_rms_epsilon", 1e-5f);
		w.add_f32("lfm2moe.rope.freq_base", 1000000.0f);
		w.add_u32("lfm2moe.shortconv.l_cache", L_CACHE);
		w.add_u32("lfm2moe.feed_forward_length", D_FF);
		w.add_u32("lfm2moe.leading_dense_block_count", 2u);
		w.add_u32("lfm2moe.expert_count", N_EXP);
		w.add_u32("lfm2moe.expert_used_count", TOP_K);
		w.add_u32("lfm2moe.expert_feed_forward_length", D_FF_EXP);
		w.add_bool("lfm2moe.expert_weights_norm", true);
		w.add_f32("lfm2moe.expert_weights_scale", 1.0f);
		add_minimal_gguf_tokenizer(w, V);

		w.add_f32_tensor("token_embd.weight", {D, V}, tok_embd);
		/* Tied output.weight + LFM2 GGUF final norm name `token_embd_norm.weight` */
		w.add_f32_tensor("token_embd_norm.weight", {D}, out_norm);

		for (uint32_t l = 0u; l < 4u; l++) {
			const std::string p = "blk." + std::to_string(l) + ".";
			w.add_f32_tensor(p + "attn_norm.weight", {D}, lw[l].anorm);
			w.add_f32_tensor(p + "ffn_norm.weight", {D}, lw[l].fnorm);
			if ((l & 1u) == 0u) {
				w.add_f32_tensor(p + "shortconv.in_proj.weight", {D, 3u * D},
				                 lw[l].sc_in);
				w.add_f32_tensor(p + "shortconv.conv.weight", {L_CACHE, D},
				                 lw[l].sc_conv);
				w.add_f32_tensor(p + "shortconv.out_proj.weight", {D, D},
				                 lw[l].sc_out);
			} else {
				w.add_f32_tensor(p + "attn_q.weight", {D, H * HD}, lw[l].q);
				w.add_f32_tensor(p + "attn_k.weight", {D, KV * HD}, lw[l].k);
				w.add_f32_tensor(p + "attn_v.weight", {D, KV * HD}, lw[l].v);
				w.add_f32_tensor(p + "attn_output.weight", {H * HD, D}, lw[l].o);
				w.add_f32_tensor(p + "attn_q_norm.weight", {HD}, lw[l].qn);
				w.add_f32_tensor(p + "attn_k_norm.weight", {HD}, lw[l].kn);
			}
			if (l < 2u) {
				w.add_f32_tensor(p + "ffn_gate.weight", {D, D_FF}, lw[l].fg);
				w.add_f32_tensor(p + "ffn_up.weight", {D, D_FF}, lw[l].fu);
				w.add_f32_tensor(p + "ffn_down.weight", {D_FF, D}, lw[l].fd);
			} else {
				w.add_f32_tensor(p + "ffn_gate_inp.weight", {D, N_EXP},
				                 lw[l].router);
				w.add_f32_tensor(p + "exp_probs_b.bias", {N_EXP}, lw[l].rbias);
				w.add_f32_tensor(p + "ffn_gate_exps.weight", {D, D_FF_EXP, N_EXP},
				                 lw[l].ge);
				w.add_f32_tensor(p + "ffn_up_exps.weight", {D, D_FF_EXP, N_EXP},
				                 lw[l].ue);
				w.add_f32_tensor(p + "ffn_down_exps.weight", {D_FF_EXP, D, N_EXP},
				                 lw[l].de);
			}
		}
		CHECK(w.write(gguf_path), "write lfm2moe.gguf");
	}

	/* Build HF safetensors with block_auto_adjust_ff_dim=true (reconciled to actual D_FF) */
	fs::path hf_dir = tmp.path / "lfm2moe_hf";
	fs::create_directories(hf_dir);
	{
		JsonValue cfg = JsonValue::make_object();
		cfg["model_type"] = std::string("lfm2_moe");
		cfg["vocab_size"] = static_cast<int64_t>(V);
		cfg["hidden_size"] = static_cast<int64_t>(D);
		cfg["num_hidden_layers"] = static_cast<int64_t>(4);
		cfg["num_attention_heads"] = static_cast<int64_t>(H);
		cfg["num_key_value_heads"] = static_cast<int64_t>(KV);
		cfg["intermediate_size"] = static_cast<int64_t>(D_FF);
		cfg["moe_intermediate_size"] = static_cast<int64_t>(D_FF_EXP);
		cfg["num_experts"] = static_cast<int64_t>(N_EXP);
		cfg["num_experts_per_tok"] = static_cast<int64_t>(TOP_K);
		cfg["num_dense_layers"] = static_cast<int64_t>(2);
		cfg["conv_L_cache"] = static_cast<int64_t>(L_CACHE);
		cfg["conv_bias"] = false;
		cfg["use_expert_bias"] = true;
		cfg["norm_topk_prob"] = true;
		cfg["routed_scaling_factor"] = 1.0;
		cfg["norm_eps"] = 1e-5;
		cfg["rope_theta"] = 1000000.0;
		cfg["max_position_embeddings"] = static_cast<int64_t>(128);
		cfg["tie_word_embeddings"] = true;
		JsonValue lt = JsonValue::make_array();
		lt.push_back(std::string("conv"));
		lt.push_back(std::string("full_attention"));
		lt.push_back(std::string("conv"));
		lt.push_back(std::string("full_attention"));
		cfg["layer_types"] = std::move(lt);
		CHECK(write_text_file(hf_dir / "config.json", json_stringify(cfg)),
		      "write lfm2 config");
		write_minimal_hf_tokenizer(hf_dir, V);

		MiniSafetensorsWriter sw;
		sw.add_f32("model.embed_tokens.weight", {V, D}, tok_embd);
		sw.add_f32("model.embedding_norm.weight", {D}, out_norm);
		for (uint32_t l = 0u; l < 4u; l++) {
			const std::string p = "model.layers." + std::to_string(l) + ".";
			sw.add_f32(p + "operator_norm.weight", {D}, lw[l].anorm);
			sw.add_f32(p + "ffn_norm.weight", {D}, lw[l].fnorm);
			if ((l & 1u) == 0u) {
				sw.add_f32(p + "conv.in_proj.weight", {3u * D, D}, lw[l].sc_in);
				sw.add_f32(p + "conv.conv.weight", {D, 1u, L_CACHE}, lw[l].sc_conv);
				sw.add_f32(p + "conv.out_proj.weight", {D, D}, lw[l].sc_out);
			} else {
				sw.add_f32(p + "self_attn.q_proj.weight", {H * HD, D}, lw[l].q);
				sw.add_f32(p + "self_attn.k_proj.weight", {KV * HD, D}, lw[l].k);
				sw.add_f32(p + "self_attn.v_proj.weight", {KV * HD, D}, lw[l].v);
				sw.add_f32(p + "self_attn.out_proj.weight", {D, H * HD}, lw[l].o);
				sw.add_f32(p + "self_attn.q_layernorm.weight", {HD}, lw[l].qn);
				sw.add_f32(p + "self_attn.k_layernorm.weight", {HD}, lw[l].kn);
			}
			if (l < 2u) {
				sw.add_f32(p + "feed_forward.w1.weight", {D_FF, D}, lw[l].fg);
				sw.add_f32(p + "feed_forward.w3.weight", {D_FF, D}, lw[l].fu);
				sw.add_f32(p + "feed_forward.w2.weight", {D, D_FF}, lw[l].fd);
			} else {
				sw.add_f32(p + "feed_forward.gate.weight", {N_EXP, D},
				           lw[l].router);
				sw.add_f32(p + "feed_forward.expert_bias", {N_EXP}, lw[l].rbias);
				for (uint32_t e = 0u; e < N_EXP; e++) {
					const std::string ep = p + "feed_forward.experts." +
					                       std::to_string(e) + ".";
					std::vector<float> eg(lw[l].ge.begin() + e * D_FF_EXP * D,
					                      lw[l].ge.begin() +
					                              (e + 1u) * D_FF_EXP * D);
					std::vector<float> eu(lw[l].ue.begin() + e * D_FF_EXP * D,
					                      lw[l].ue.begin() +
					                              (e + 1u) * D_FF_EXP * D);
					std::vector<float> ed(lw[l].de.begin() + e * D * D_FF_EXP,
					                      lw[l].de.begin() +
					                              (e + 1u) * D * D_FF_EXP);
					sw.add_f32(ep + "w1.weight", {D_FF_EXP, D}, eg);
					sw.add_f32(ep + "w3.weight", {D_FF_EXP, D}, eu);
					sw.add_f32(ep + "w2.weight", {D, D_FF_EXP}, ed);
				}
			}
		}
		CHECK(sw.write(hf_dir / "model.safetensors"), "write lfm2moe model.safetensors");
	}

	std::unique_ptr<ModelStore> gstore, hstore;
	ModelConfig gcfg{}, hcfg{};
	std::string err;
	CHECK(open_model_store(gguf_path.string(), gstore, &err) == 0, "open lfm2 GGUF: " + err);
	CHECK(gstore->parse_model_config(gcfg, &err) == 0, "parse lfm2 GGUF cfg: " + err);
	CHECK(open_model_store(hf_dir.string(), hstore, &err) == 0, "open lfm2 HF: " + err);
	CHECK(hstore->parse_model_config(hcfg, &err) == 0, "parse lfm2 HF cfg: " + err);

	CHECK(gcfg.arch == ArchKind::Lfm2 && hcfg.arch == ArchKind::Lfm2, "Lfm2 arch");
	CHECK(gcfg.layer_kind(0u) == LayerKind::ShortConv &&
	              gcfg.layer_kind(1u) == LayerKind::FullAttention &&
	              gcfg.layer_kind(2u) == LayerKind::ShortConv &&
	              gcfg.layer_kind(3u) == LayerKind::FullAttention,
	      "Lfm2 layer kinds");

	const std::vector<int32_t> prompt = {1, 6, 3, 14, 7};
	std::vector<float> gp, gd, hp, hd;
	CHECK(eval_prefill_and_decode(*gstore, gcfg, prompt, gp, gd), "Lfm2 GGUF prefill+decode");
	CHECK(eval_prefill_and_decode(*hstore, hcfg, prompt, hp, hd), "Lfm2 HF prefill+decode");
	CHECK(max_abs_diff(gp, gd) < 1e-5f, "Lfm2 GGUF prefill == decode");
	CHECK(max_abs_diff(hp, hd) < 1e-5f, "Lfm2 HF prefill == decode");
	CHECK(max_abs_diff(gp, hp) < 1e-5f, "Lfm2 GGUF == HF logits (token_embd_norm final-only)");

	verify_batch_snapshot_and_history(*gstore, gcfg, {1, 6, 3}, {8, 2}, 9, 4, "Lfm2");
	verify_dual_gpu_modes(gguf_path, prompt, /*test_expert_split=*/true, "Lfm2");

	/* Footprint check: 2 ShortConv layers -> conv-only state, 0 S matrix bytes */
	ModelFootprint fp{};
	CHECK(inspect_model_footprint(gguf_path.string(), KvCacheType::F16, KvCacheType::F16, fp,
	                              &err) == 0,
	      "Lfm2 inspect_model_footprint");
	const uint64_t expected_rec =
		2ull * static_cast<uint64_t>(D) * (L_CACHE - 1u) * sizeof(float);
	CHECK(fp.recurrent_state_per_slot == expected_rec,
	      "Lfm2 exact recurrent_state_per_slot (conv-only)");

	/* Also verify LFM2-MoE with use_expert_bias = false */
	fs::path hf_nobias = tmp.path / "lfm2moe_nobias_hf";
	fs::create_directories(hf_nobias);
	{
		JsonValue cfg = JsonValue::make_object();
		cfg["model_type"] = std::string("lfm2_moe");
		cfg["vocab_size"] = static_cast<int64_t>(V);
		cfg["hidden_size"] = static_cast<int64_t>(D);
		cfg["num_hidden_layers"] = static_cast<int64_t>(2);
		cfg["num_attention_heads"] = static_cast<int64_t>(H);
		cfg["num_key_value_heads"] = static_cast<int64_t>(KV);
		cfg["intermediate_size"] = static_cast<int64_t>(D_FF);
		cfg["moe_intermediate_size"] = static_cast<int64_t>(D_FF_EXP);
		cfg["num_experts"] = static_cast<int64_t>(N_EXP);
		cfg["num_experts_per_tok"] = static_cast<int64_t>(TOP_K);
		cfg["num_dense_layers"] = static_cast<int64_t>(0);
		cfg["conv_L_cache"] = static_cast<int64_t>(L_CACHE);
		cfg["use_expert_bias"] = false;
		cfg["norm_topk_prob"] = true;
		cfg["norm_eps"] = 1e-5;
		cfg["rope_theta"] = 1000000.0;
		cfg["max_position_embeddings"] = static_cast<int64_t>(128);
		cfg["tie_word_embeddings"] = true;
		JsonValue lt = JsonValue::make_array();
		lt.push_back(std::string("conv"));
		lt.push_back(std::string("full_attention"));
		cfg["layer_types"] = std::move(lt);
		write_text_file(hf_nobias / "config.json", json_stringify(cfg));
		write_minimal_hf_tokenizer(hf_nobias, V);

		MiniSafetensorsWriter sw;
		sw.add_f32("model.embed_tokens.weight", {V, D}, tok_embd);
		sw.add_f32("model.embedding_norm.weight", {D}, out_norm);
		for (uint32_t l = 0u; l < 2u; l++) {
			const auto &src = lw[l + 2u];
			const std::string p = "model.layers." + std::to_string(l) + ".";
			sw.add_f32(p + "operator_norm.weight", {D}, src.anorm);
			sw.add_f32(p + "ffn_norm.weight", {D}, src.fnorm);
			if (l == 0u) {
				sw.add_f32(p + "conv.in_proj.weight", {3u * D, D}, src.sc_in);
				sw.add_f32(p + "conv.conv.weight", {D, 1u, L_CACHE}, src.sc_conv);
				sw.add_f32(p + "conv.out_proj.weight", {D, D}, src.sc_out);
			} else {
				sw.add_f32(p + "self_attn.q_proj.weight", {H * HD, D}, src.q);
				sw.add_f32(p + "self_attn.k_proj.weight", {KV * HD, D}, src.k);
				sw.add_f32(p + "self_attn.v_proj.weight", {KV * HD, D}, src.v);
				sw.add_f32(p + "self_attn.out_proj.weight", {D, H * HD}, src.o);
				sw.add_f32(p + "self_attn.q_layernorm.weight", {HD}, src.qn);
				sw.add_f32(p + "self_attn.k_layernorm.weight", {HD}, src.kn);
			}
			sw.add_f32(p + "feed_forward.gate.weight", {N_EXP, D}, src.router);
			for (uint32_t e = 0u; e < N_EXP; e++) {
				const std::string ep =
					p + "feed_forward.experts." + std::to_string(e) + ".";
				std::vector<float> eg(src.ge.begin() + e * D_FF_EXP * D,
				                      src.ge.begin() + (e + 1u) * D_FF_EXP * D);
				std::vector<float> eu(src.ue.begin() + e * D_FF_EXP * D,
				                      src.ue.begin() + (e + 1u) * D_FF_EXP * D);
				std::vector<float> ed(src.de.begin() + e * D * D_FF_EXP,
				                      src.de.begin() + (e + 1u) * D * D_FF_EXP);
				sw.add_f32(ep + "w1.weight", {D_FF_EXP, D}, eg);
				sw.add_f32(ep + "w3.weight", {D_FF_EXP, D}, eu);
				sw.add_f32(ep + "w2.weight", {D, D_FF_EXP}, ed);
			}
		}
		CHECK(sw.write(hf_nobias / "model.safetensors"), "write lfm2moe nobias");
	}
	std::unique_ptr<ModelStore> nb_store;
	ModelConfig nb_cfg{};
	CHECK(open_model_store(hf_nobias.string(), nb_store, &err) == 0 &&
	              nb_store->parse_model_config(nb_cfg, &err) == 0,
	      "open+parse Lfm2MoE use_expert_bias=false");
	CHECK(!nb_cfg.has_router_bias && nb_cfg.moe_router_sigmoid,
	      "Lfm2MoE use_expert_bias=false flags");
	std::vector<float> nbp, nbd;
	CHECK(eval_prefill_and_decode(*nb_store, nb_cfg, prompt, nbp, nbd) &&
	              max_abs_diff(nbp, nbd) < 1e-5f,
	      "Lfm2MoE use_expert_bias=false prefill == decode");
}

/* ========================================================================== */
/* 3. IBM Granite 4.0 Hybrid Dense & MoE (4 multipliers, divisor logit_scale) */
/* ========================================================================== */

void test_granite_hybrid_dense_and_moe()
{
	std::printf("--- test_granite_hybrid_dense_and_moe ---\n");
	TempDir tmp("granite");

	const uint32_t V = 32u;
	const uint32_t D = 16u;
	const uint32_t H = 2u;
	const uint32_t KV = 1u;
	const uint32_t HD = 8u;
	const uint32_t D_SH = 20u;
	const uint32_t D_EXP = 12u;
	const uint32_t N_EXP = 4u;
	const uint32_t TOP_K = 2u;
	const uint32_t M_HEADS = 4u;
	const uint32_t M_HD = 8u;
	const uint32_t M_INNER = M_HEADS * M_HD;
	const uint32_t M_GROUPS = 2u;
	const uint32_t M_DSTATE = 4u;
	const uint32_t M_CONV_K = 4u;
	const uint32_t M_CONV_DIM = M_INNER + 2u * M_GROUPS * M_DSTATE;
	const uint32_t M_IN_DIM = M_INNER + M_CONV_DIM + M_HEADS;

	const float EMB_MULT = 1.5f;
	const float ATTN_MULT = 0.25f;
	const float RES_MULT = 0.22f;
	const float LOGIT_DIV = 8.0f;

	const auto tok_embd = det_weights(V * D, 300u);
	const auto out_norm = det_pos_weights(D, 301u);

	const auto l0_an = det_pos_weights(D, 310u);
	const auto l0_fn = det_pos_weights(D, 311u);
	const auto l0_in = det_weights(M_IN_DIM * D, 312u);
	const auto l0_cw = det_weights(M_CONV_DIM * M_CONV_K, 313u);
	const auto l0_cb = det_weights(M_CONV_DIM, 314u, 0.05f);
	const auto l0_dtb = det_weights(M_HEADS, 315u, 0.2f);
	const auto l0_alog = det_weights(M_HEADS, 316u, 0.3f);
	std::vector<float> l0_aneg(M_HEADS);
	for (uint32_t i = 0u; i < M_HEADS; i++)
		l0_aneg[i] = -std::exp(l0_alog[i]);
	const auto l0_d = det_pos_weights(M_HEADS, 317u, 0.5f, 1.5f);
	const auto l0_sn = det_pos_weights(M_INNER, 318u);
	const auto l0_out = det_weights(D * M_INNER, 319u);

	const auto l1_an = det_pos_weights(D, 320u);
	const auto l1_fn = det_pos_weights(D, 321u);
	const auto l1_q = det_weights(H * HD * D, 322u);
	const auto l1_k = det_weights(KV * HD * D, 323u);
	const auto l1_v = det_weights(KV * HD * D, 324u);
	const auto l1_o = det_weights(D * H * HD, 325u);

	const auto l0_sh_in = det_weights(2u * D_SH * D, 330u);
	const auto l0_sh_out = det_weights(D * D_SH, 331u);
	const auto l1_sh_in = det_weights(2u * D_SH * D, 332u);
	const auto l1_sh_out = det_weights(D * D_SH, 333u);

	const auto l0_rt = det_weights(N_EXP * D, 340u);
	const auto l0_e_in = det_weights(N_EXP * 2u * D_EXP * D, 341u);
	const auto l0_e_out = det_weights(N_EXP * D * D_EXP, 342u);
	const auto l1_rt = det_weights(N_EXP * D, 343u);
	const auto l1_e_in = det_weights(N_EXP * 2u * D_EXP * D, 344u);
	const auto l1_e_out = det_weights(N_EXP * D * D_EXP, 345u);

	/* Test MoE variant across both GGUF and HF */
	fs::path gguf_moe = tmp.path / "granite_moe.gguf";
	{
		MiniGgufWriter w;
		w.add_string("general.architecture", "granitehybrid");
		w.add_u32("granitehybrid.block_count", 2u);
		w.add_u32("granitehybrid.embedding_length", D);
		w.add_u32("granitehybrid.context_length", 128u);
		w.add_u32_array("granitehybrid.attention.head_count", {0u, H});
		w.add_u32_array("granitehybrid.attention.head_count_kv", {0u, KV});
		w.add_u32("granitehybrid.attention.key_length", HD);
		w.add_u32("granitehybrid.attention.value_length", HD);
		w.add_f32("granitehybrid.attention.layer_norm_rms_epsilon", 1e-5f);
		w.add_bool("granitehybrid.rope.scaling.finetuned", false); /* NoPE */
		w.add_f32("granitehybrid.embedding_scale", EMB_MULT);
		w.add_f32("granitehybrid.attention.scale", ATTN_MULT);
		w.add_f32("granitehybrid.residual_scale", RES_MULT);
		w.add_f32("granitehybrid.logit_scale", LOGIT_DIV); /* DIVISOR! */
		w.add_u32("granitehybrid.ssm.conv_kernel", M_CONV_K);
		w.add_u32("granitehybrid.ssm.state_size", M_DSTATE);
		w.add_u32("granitehybrid.ssm.group_count", M_GROUPS);
		w.add_u32("granitehybrid.ssm.inner_size", M_INNER);
		w.add_u32("granitehybrid.ssm.time_step_rank", M_HEADS);
		w.add_u32("granitehybrid.expert_count", N_EXP);
		w.add_u32("granitehybrid.expert_used_count", TOP_K);
		w.add_u32("granitehybrid.expert_feed_forward_length", D_EXP);
		w.add_u32("granitehybrid.expert_shared_feed_forward_length", D_SH);
		add_minimal_gguf_tokenizer(w, V);

		w.add_f32_tensor("token_embd.weight", {D, V}, tok_embd);
		w.add_f32_tensor("output_norm.weight", {D}, out_norm);

		w.add_f32_tensor("blk.0.attn_norm.weight", {D}, l0_an);
		w.add_f32_tensor("blk.0.ffn_norm.weight", {D}, l0_fn);
		w.add_f32_tensor("blk.0.ssm_in.weight", {D, M_IN_DIM}, l0_in);
		w.add_f32_tensor("blk.0.ssm_conv1d.weight", {M_CONV_K, M_CONV_DIM}, l0_cw);
		w.add_f32_tensor("blk.0.ssm_conv1d.bias", {M_CONV_DIM}, l0_cb);
		w.add_f32_tensor("blk.0.ssm_dt.bias", {M_HEADS}, l0_dtb);
		w.add_f32_tensor("blk.0.ssm_a", {M_HEADS}, l0_aneg);
		w.add_f32_tensor("blk.0.ssm_d", {M_HEADS}, l0_d);
		w.add_f32_tensor("blk.0.ssm_norm.weight", {M_INNER}, l0_sn);
		w.add_f32_tensor("blk.0.ssm_out.weight", {M_INNER, D}, l0_out);
		w.add_f32_tensor("blk.0.ffn_gate_inp.weight", {D, N_EXP}, l0_rt);
		w.add_f32_tensor("blk.0.ffn_gate_up_exps.weight", {D, 2u * D_EXP, N_EXP}, l0_e_in);
		w.add_f32_tensor("blk.0.ffn_down_exps.weight", {D_EXP, D, N_EXP}, l0_e_out);
		w.add_f32_tensor("blk.0.ffn_gate_up_shexp.weight", {D, 2u * D_SH}, l0_sh_in);
		w.add_f32_tensor("blk.0.ffn_down_shexp.weight", {D_SH, D}, l0_sh_out);

		w.add_f32_tensor("blk.1.attn_norm.weight", {D}, l1_an);
		w.add_f32_tensor("blk.1.ffn_norm.weight", {D}, l1_fn);
		w.add_f32_tensor("blk.1.attn_q.weight", {D, H * HD}, l1_q);
		w.add_f32_tensor("blk.1.attn_k.weight", {D, KV * HD}, l1_k);
		w.add_f32_tensor("blk.1.attn_v.weight", {D, KV * HD}, l1_v);
		w.add_f32_tensor("blk.1.attn_output.weight", {H * HD, D}, l1_o);
		w.add_f32_tensor("blk.1.ffn_gate_inp.weight", {D, N_EXP}, l1_rt);
		w.add_f32_tensor("blk.1.ffn_gate_up_exps.weight", {D, 2u * D_EXP, N_EXP}, l1_e_in);
		w.add_f32_tensor("blk.1.ffn_down_exps.weight", {D_EXP, D, N_EXP}, l1_e_out);
		w.add_f32_tensor("blk.1.ffn_gate_up_shexp.weight", {D, 2u * D_SH}, l1_sh_in);
		w.add_f32_tensor("blk.1.ffn_down_shexp.weight", {D_SH, D}, l1_sh_out);

		CHECK(w.write(gguf_moe), "write granite_moe.gguf");
	}

	fs::path hf_moe = tmp.path / "granite_moe_hf";
	fs::create_directories(hf_moe);
	{
		JsonValue cfg = JsonValue::make_object();
		cfg["model_type"] = std::string("granitemoehybrid");
		cfg["vocab_size"] = static_cast<int64_t>(V);
		cfg["hidden_size"] = static_cast<int64_t>(D);
		cfg["num_hidden_layers"] = static_cast<int64_t>(2);
		cfg["num_attention_heads"] = static_cast<int64_t>(H);
		cfg["num_key_value_heads"] = static_cast<int64_t>(KV);
		cfg["intermediate_size"] = static_cast<int64_t>(D_EXP);
		cfg["shared_intermediate_size"] = static_cast<int64_t>(D_SH);
		cfg["num_local_experts"] = static_cast<int64_t>(N_EXP);
		cfg["num_experts_per_tok"] = static_cast<int64_t>(TOP_K);
		cfg["max_position_embeddings"] = static_cast<int64_t>(128);
		cfg["rms_norm_eps"] = 1e-5;
		cfg["position_embedding_type"] = std::string("nope");
		cfg["embedding_multiplier"] = EMB_MULT;
		cfg["attention_multiplier"] = ATTN_MULT;
		cfg["residual_multiplier"] = RES_MULT;
		cfg["logits_scaling"] = LOGIT_DIV;
		cfg["mamba_n_heads"] = static_cast<int64_t>(M_HEADS);
		cfg["mamba_d_head"] = static_cast<int64_t>(M_HD);
		cfg["mamba_d_state"] = static_cast<int64_t>(M_DSTATE);
		cfg["mamba_n_groups"] = static_cast<int64_t>(M_GROUPS);
		cfg["mamba_d_conv"] = static_cast<int64_t>(M_CONV_K);
		cfg["tie_word_embeddings"] = true;
		JsonValue lt = JsonValue::make_array();
		lt.push_back(std::string("mamba"));
		lt.push_back(std::string("attention"));
		cfg["layer_types"] = std::move(lt);
		write_text_file(hf_moe / "config.json", json_stringify(cfg));
		write_minimal_hf_tokenizer(hf_moe, V);

		MiniSafetensorsWriter sw;
		sw.add_f32("model.embed_tokens.weight", {V, D}, tok_embd);
		sw.add_f32("model.norm.weight", {D}, out_norm);

		sw.add_f32("model.layers.0.input_layernorm.weight", {D}, l0_an);
		sw.add_f32("model.layers.0.post_attention_layernorm.weight", {D}, l0_fn);
		sw.add_f32("model.layers.0.mamba.in_proj.weight", {M_IN_DIM, D}, l0_in);
		sw.add_f32("model.layers.0.mamba.conv1d.weight", {M_CONV_DIM, 1u, M_CONV_K}, l0_cw);
		sw.add_f32("model.layers.0.mamba.conv1d.bias", {M_CONV_DIM}, l0_cb);
		sw.add_f32("model.layers.0.mamba.dt_bias", {M_HEADS}, l0_dtb);
		sw.add_f32("model.layers.0.mamba.A_log", {M_HEADS}, l0_alog);
		sw.add_f32("model.layers.0.mamba.D", {M_HEADS}, l0_d);
		sw.add_f32("model.layers.0.mamba.norm.weight", {M_INNER}, l0_sn);
		sw.add_f32("model.layers.0.mamba.out_proj.weight", {D, M_INNER}, l0_out);
		sw.add_f32("model.layers.0.block_sparse_moe.router.layer.weight", {N_EXP, D},
		           l0_rt);
		sw.add_f32("model.layers.0.block_sparse_moe.input_linear.weight",
		           {N_EXP, 2u * D_EXP, D}, l0_e_in);
		sw.add_f32("model.layers.0.block_sparse_moe.output_linear.weight",
		           {N_EXP, D, D_EXP}, l0_e_out);
		sw.add_f32("model.layers.0.shared_mlp.input_linear.weight", {2u * D_SH, D},
		           l0_sh_in);
		sw.add_f32("model.layers.0.shared_mlp.output_linear.weight", {D, D_SH}, l0_sh_out);

		sw.add_f32("model.layers.1.input_layernorm.weight", {D}, l1_an);
		sw.add_f32("model.layers.1.post_attention_layernorm.weight", {D}, l1_fn);
		sw.add_f32("model.layers.1.self_attn.q_proj.weight", {H * HD, D}, l1_q);
		sw.add_f32("model.layers.1.self_attn.k_proj.weight", {KV * HD, D}, l1_k);
		sw.add_f32("model.layers.1.self_attn.v_proj.weight", {KV * HD, D}, l1_v);
		sw.add_f32("model.layers.1.self_attn.o_proj.weight", {D, H * HD}, l1_o);
		sw.add_f32("model.layers.1.block_sparse_moe.router.layer.weight", {N_EXP, D},
		           l1_rt);
		sw.add_f32("model.layers.1.block_sparse_moe.input_linear.weight",
		           {N_EXP, 2u * D_EXP, D}, l1_e_in);
		sw.add_f32("model.layers.1.block_sparse_moe.output_linear.weight",
		           {N_EXP, D, D_EXP}, l1_e_out);
		sw.add_f32("model.layers.1.shared_mlp.input_linear.weight", {2u * D_SH, D},
		           l1_sh_in);
		sw.add_f32("model.layers.1.shared_mlp.output_linear.weight", {D, D_SH}, l1_sh_out);

		CHECK(sw.write(hf_moe / "model.safetensors"), "write granite_moe safetensors");
	}

	std::unique_ptr<ModelStore> gstore, hstore;
	ModelConfig gcfg{}, hcfg{};
	std::string err;
	CHECK(open_model_store(gguf_moe.string(), gstore, &err) == 0 &&
	              gstore->parse_model_config(gcfg, &err) == 0,
	      "open+parse granite_moe GGUF: " + err);
	CHECK(open_model_store(hf_moe.string(), hstore, &err) == 0 &&
	              hstore->parse_model_config(hcfg, &err) == 0,
	      "open+parse granite_moe HF: " + err);

	CHECK(std::fabs(gcfg.logit_scale - 1.0f / LOGIT_DIV) < 1e-6f &&
	              std::fabs(hcfg.logit_scale - 1.0f / LOGIT_DIV) < 1e-6f,
	      "GraniteHybrid divisor logit_scale inverted");
	CHECK(std::fabs(gcfg.residual_scale - RES_MULT) < 1e-6f &&
	              std::fabs(hcfg.residual_scale - RES_MULT) < 1e-6f,
	      "GraniteHybrid residual_scale");
	CHECK(gcfg.ssm_norm_groups == 1u && hcfg.ssm_norm_groups == 1u,
	      "GraniteHybrid ssm_norm_groups == 1");
	CHECK(!gcfg.layer_uses_rope(1u) && !hcfg.layer_uses_rope(1u), "GraniteHybrid NoPE");

	const std::vector<int32_t> prompt = {3, 8, 1, 15};
	std::vector<float> gp, gd, hp, hd;
	CHECK(eval_prefill_and_decode(*gstore, gcfg, prompt, gp, gd), "Granite MoE GGUF");
	CHECK(eval_prefill_and_decode(*hstore, hcfg, prompt, hp, hd), "Granite MoE HF");
	CHECK(max_abs_diff(gp, gd) < 1e-5f, "Granite MoE GGUF prefill == decode");
	CHECK(max_abs_diff(hp, hd) < 1e-5f, "Granite MoE HF prefill == decode");
	CHECK(max_abs_diff(gp, hp) < 1e-5f, "Granite MoE GGUF == HF logits");

	verify_batch_snapshot_and_history(*gstore, gcfg, {3, 8}, {5, 1, 12}, 7, 2, "GraniteMoE");
	verify_dual_gpu_modes(gguf_moe, prompt, /*test_expert_split=*/true, "GraniteMoE");

	/* Dense Granite 4.0 Hybrid (num_local_experts = 0, shared_mlp as sole FFN, RoPE enabled) */
	fs::path hf_dense = tmp.path / "granite_dense_hf";
	fs::create_directories(hf_dense);
	{
		JsonValue cfg = JsonValue::make_object();
		cfg["model_type"] = std::string("granitemoehybrid");
		cfg["vocab_size"] = static_cast<int64_t>(V);
		cfg["hidden_size"] = static_cast<int64_t>(D);
		cfg["num_hidden_layers"] = static_cast<int64_t>(2);
		cfg["num_attention_heads"] = static_cast<int64_t>(H);
		cfg["num_key_value_heads"] = static_cast<int64_t>(KV);
		cfg["shared_intermediate_size"] = static_cast<int64_t>(D_SH);
		cfg["num_local_experts"] = static_cast<int64_t>(0);
		cfg["max_position_embeddings"] = static_cast<int64_t>(128);
		cfg["rms_norm_eps"] = 1e-5;
		cfg["position_embedding_type"] = std::string("rope");
		cfg["rope_theta"] = 10000.0;
		cfg["embedding_multiplier"] = EMB_MULT;
		cfg["attention_multiplier"] = ATTN_MULT;
		cfg["residual_multiplier"] = RES_MULT;
		cfg["logits_scaling"] = LOGIT_DIV;
		cfg["mamba_n_heads"] = static_cast<int64_t>(M_HEADS);
		cfg["mamba_d_head"] = static_cast<int64_t>(M_HD);
		cfg["mamba_d_state"] = static_cast<int64_t>(M_DSTATE);
		cfg["mamba_n_groups"] = static_cast<int64_t>(M_GROUPS);
		cfg["mamba_d_conv"] = static_cast<int64_t>(M_CONV_K);
		cfg["tie_word_embeddings"] = true;
		JsonValue lt = JsonValue::make_array();
		lt.push_back(std::string("mamba"));
		lt.push_back(std::string("attention"));
		cfg["layer_types"] = std::move(lt);
		write_text_file(hf_dense / "config.json", json_stringify(cfg));
		write_minimal_hf_tokenizer(hf_dense, V);

		MiniSafetensorsWriter sw;
		sw.add_f32("model.embed_tokens.weight", {V, D}, tok_embd);
		sw.add_f32("model.norm.weight", {D}, out_norm);
		sw.add_f32("model.layers.0.input_layernorm.weight", {D}, l0_an);
		sw.add_f32("model.layers.0.post_attention_layernorm.weight", {D}, l0_fn);
		sw.add_f32("model.layers.0.mamba.in_proj.weight", {M_IN_DIM, D}, l0_in);
		sw.add_f32("model.layers.0.mamba.conv1d.weight", {M_CONV_DIM, 1u, M_CONV_K}, l0_cw);
		sw.add_f32("model.layers.0.mamba.conv1d.bias", {M_CONV_DIM}, l0_cb);
		sw.add_f32("model.layers.0.mamba.dt_bias", {M_HEADS}, l0_dtb);
		sw.add_f32("model.layers.0.mamba.A_log", {M_HEADS}, l0_alog);
		sw.add_f32("model.layers.0.mamba.D", {M_HEADS}, l0_d);
		sw.add_f32("model.layers.0.mamba.norm.weight", {M_INNER}, l0_sn);
		sw.add_f32("model.layers.0.mamba.out_proj.weight", {D, M_INNER}, l0_out);
		sw.add_f32("model.layers.0.shared_mlp.input_linear.weight", {2u * D_SH, D},
		           l0_sh_in);
		sw.add_f32("model.layers.0.shared_mlp.output_linear.weight", {D, D_SH}, l0_sh_out);

		sw.add_f32("model.layers.1.input_layernorm.weight", {D}, l1_an);
		sw.add_f32("model.layers.1.post_attention_layernorm.weight", {D}, l1_fn);
		sw.add_f32("model.layers.1.self_attn.q_proj.weight", {H * HD, D}, l1_q);
		sw.add_f32("model.layers.1.self_attn.k_proj.weight", {KV * HD, D}, l1_k);
		sw.add_f32("model.layers.1.self_attn.v_proj.weight", {KV * HD, D}, l1_v);
		sw.add_f32("model.layers.1.self_attn.o_proj.weight", {D, H * HD}, l1_o);
		sw.add_f32("model.layers.1.shared_mlp.input_linear.weight", {2u * D_SH, D},
		           l1_sh_in);
		sw.add_f32("model.layers.1.shared_mlp.output_linear.weight", {D, D_SH}, l1_sh_out);
		CHECK(sw.write(hf_dense / "model.safetensors"), "write granite_dense safetensors");
	}
	std::unique_ptr<ModelStore> dstore;
	ModelConfig dcfg{};
	CHECK(open_model_store(hf_dense.string(), dstore, &err) == 0 &&
	              dstore->parse_model_config(dcfg, &err) == 0,
	      "open+parse granite_dense HF: " + err);
	CHECK(!dcfg.is_moe() && dcfg.layer_uses_rope(1u), "Granite dense + RoPE enabled");
	std::vector<float> dp, dd;
	CHECK(eval_prefill_and_decode(*dstore, dcfg, prompt, dp, dd) &&
	              max_abs_diff(dp, dd) < 1e-5f,
	      "Granite dense prefill == decode");
}

/* ========================================================================== */
/* 4. IBM Bamba (Mamba-2 + partial NeoX RoPE GQA + SwiGLU)                    */
/* ========================================================================== */

void test_bamba_gguf_and_hf()
{
	std::printf("--- test_bamba_gguf_and_hf ---\n");
	TempDir tmp("bamba");

	const uint32_t V = 32u;
	const uint32_t D = 16u;
	const uint32_t H = 2u;
	const uint32_t KV = 1u;
	const uint32_t HD = 8u;
	const uint32_t D_FF = 24u;
	const uint32_t M_HEADS = 4u;
	const uint32_t M_HD = 8u;
	const uint32_t M_INNER = M_HEADS * M_HD;
	const uint32_t M_GROUPS = 2u;
	const uint32_t M_DSTATE = 4u;
	const uint32_t M_CONV_K = 4u;
	const uint32_t M_CONV_DIM = M_INNER + 2u * M_GROUPS * M_DSTATE;
	const uint32_t M_IN_DIM = M_INNER + M_CONV_DIM + M_HEADS;

	const auto tok_embd = det_weights(V * D, 400u);
	const auto out_norm = det_pos_weights(D, 401u);
	const auto out_head = det_weights(V * D, 402u);

	const auto l0_an = det_pos_weights(D, 410u);
	const auto l0_fn = det_pos_weights(D, 411u);
	const auto l0_in = det_weights(M_IN_DIM * D, 412u);
	const auto l0_cw = det_weights(M_CONV_DIM * M_CONV_K, 413u);
	const auto l0_cb = det_weights(M_CONV_DIM, 414u, 0.05f);
	const auto l0_dtb = det_weights(M_HEADS, 415u, 0.25f);
	const auto l0_alog = det_weights(M_HEADS, 416u, 0.35f);
	std::vector<float> l0_aneg(M_HEADS);
	for (uint32_t i = 0u; i < M_HEADS; i++)
		l0_aneg[i] = -std::exp(l0_alog[i]);
	const auto l0_d = det_pos_weights(M_HEADS, 417u, 0.6f, 1.4f);
	const auto l0_sn = det_pos_weights(M_INNER, 418u);
	const auto l0_out = det_weights(D * M_INNER, 419u);
	const auto l0_fg = det_weights(D_FF * D, 420u);
	const auto l0_fu = det_weights(D_FF * D, 421u);
	const auto l0_fd = det_weights(D * D_FF, 422u);

	const auto l1_an = det_pos_weights(D, 430u);
	const auto l1_fn = det_pos_weights(D, 431u);
	const auto l1_q = det_weights(H * HD * D, 432u);
	const auto l1_k = det_weights(KV * HD * D, 433u);
	const auto l1_v = det_weights(KV * HD * D, 434u);
	const auto l1_o = det_weights(D * H * HD, 435u);
	const auto l1_fg = det_weights(D_FF * D, 436u);
	const auto l1_fu = det_weights(D_FF * D, 437u);
	const auto l1_fd = det_weights(D * D_FF, 438u);

	/*
	 * Permute Q/K weight rows [n_heads * head_dim, d_model] from HF NeoX half-split
	 * layout into llama.cpp's GGUF interleaved layout for [0 .. rotary_dim), leaving
	 * unrotated tail [rotary_dim .. head_dim) untouched.
	 */
	auto permute_neox_to_interleaved = [&](const std::vector<float> &w, uint32_t n_h,
	                                       uint32_t hd, uint32_t rdim, uint32_t d_in) {
		std::vector<float> out = w;
		const uint32_t half = rdim / 2u;
		for (uint32_t h = 0u; h < n_h; h++) {
			for (uint32_t i = 0u; i < half; i++) {
				const size_t src0 = (static_cast<size_t>(h) * hd + i) * d_in;
				const size_t src1 = (static_cast<size_t>(h) * hd + half + i) * d_in;
				const size_t dst0 = (static_cast<size_t>(h) * hd + 2u * i) * d_in;
				const size_t dst1 =
					(static_cast<size_t>(h) * hd + 2u * i + 1u) * d_in;
				std::memcpy(out.data() + dst0, w.data() + src0,
				            static_cast<size_t>(d_in) * sizeof(float));
				std::memcpy(out.data() + dst1, w.data() + src1,
				            static_cast<size_t>(d_in) * sizeof(float));
			}
		}
		return out;
	};
	const auto l1_q_gguf = permute_neox_to_interleaved(l1_q, H, HD, HD / 2u, D);
	const auto l1_k_gguf = permute_neox_to_interleaved(l1_k, KV, HD, HD / 2u, D);

	/* Test real llama.cpp GGUF arch `granitehybrid` with interleaved RoPE (rope_neox=false) */
	fs::path gguf_path = tmp.path / "bamba.gguf";
	{
		MiniGgufWriter w;
		w.add_string("general.architecture", "bamba");
		w.add_u32("bamba.block_count", 2u);
		w.add_u32("bamba.embedding_length", D);
		w.add_u32("bamba.context_length", 128u);
		w.add_u32_array("bamba.attention.head_count", {0u, H});
		w.add_u32_array("bamba.attention.head_count_kv", {0u, KV});
		w.add_u32("bamba.attention.key_length", HD);
		w.add_u32("bamba.attention.value_length", HD);
		w.add_u32("bamba.rope.dimension_count", HD / 2u); /* partial_rotary_factor = 0.5 */
		w.add_f32("bamba.rope.freq_base", 10000.0f);
		w.add_f32("bamba.attention.layer_norm_rms_epsilon", 1e-5f);
		w.add_u32("bamba.feed_forward_length", D_FF);
		w.add_u32("bamba.ssm.conv_kernel", M_CONV_K);
		w.add_u32("bamba.ssm.state_size", M_DSTATE);
		w.add_u32("bamba.ssm.group_count", M_GROUPS);
		w.add_u32("bamba.ssm.inner_size", M_INNER);
		w.add_u32("bamba.ssm.time_step_rank", M_HEADS);
		add_minimal_gguf_tokenizer(w, V);

		w.add_f32_tensor("token_embd.weight", {D, V}, tok_embd);
		w.add_f32_tensor("output_norm.weight", {D}, out_norm);
		w.add_f32_tensor("output.weight", {D, V}, out_head);

		w.add_f32_tensor("blk.0.attn_norm.weight", {D}, l0_an);
		w.add_f32_tensor("blk.0.ffn_norm.weight", {D}, l0_fn);
		w.add_f32_tensor("blk.0.ssm_in.weight", {D, M_IN_DIM}, l0_in);
		w.add_f32_tensor("blk.0.ssm_conv1d.weight", {M_CONV_K, M_CONV_DIM}, l0_cw);
		w.add_f32_tensor("blk.0.ssm_conv1d.bias", {M_CONV_DIM}, l0_cb);
		w.add_f32_tensor("blk.0.ssm_dt.bias", {M_HEADS}, l0_dtb);
		w.add_f32_tensor("blk.0.ssm_a", {M_HEADS}, l0_aneg);
		w.add_f32_tensor("blk.0.ssm_d", {M_HEADS}, l0_d);
		w.add_f32_tensor("blk.0.ssm_norm.weight", {M_INNER}, l0_sn);
		w.add_f32_tensor("blk.0.ssm_out.weight", {M_INNER, D}, l0_out);
		w.add_f32_tensor("blk.0.ffn_gate.weight", {D, D_FF}, l0_fg);
		w.add_f32_tensor("blk.0.ffn_up.weight", {D, D_FF}, l0_fu);
		w.add_f32_tensor("blk.0.ffn_down.weight", {D_FF, D}, l0_fd);

		w.add_f32_tensor("blk.1.attn_norm.weight", {D}, l1_an);
		w.add_f32_tensor("blk.1.ffn_norm.weight", {D}, l1_fn);
		w.add_f32_tensor("blk.1.attn_q.weight", {D, H * HD}, l1_q_gguf);
		w.add_f32_tensor("blk.1.attn_k.weight", {D, KV * HD}, l1_k_gguf);
		w.add_f32_tensor("blk.1.attn_v.weight", {D, KV * HD}, l1_v);
		w.add_f32_tensor("blk.1.attn_output.weight", {H * HD, D}, l1_o);
		w.add_f32_tensor("blk.1.ffn_gate.weight", {D, D_FF}, l1_fg);
		w.add_f32_tensor("blk.1.ffn_up.weight", {D, D_FF}, l1_fu);
		w.add_f32_tensor("blk.1.ffn_down.weight", {D_FF, D}, l1_fd);
		CHECK(w.write(gguf_path), "write bamba.gguf");
	}

	fs::path hf_dir = tmp.path / "bamba_hf";
	fs::create_directories(hf_dir);
	{
		JsonValue cfg = JsonValue::make_object();
		cfg["model_type"] = std::string("bamba");
		cfg["vocab_size"] = static_cast<int64_t>(V);
		cfg["hidden_size"] = static_cast<int64_t>(D);
		cfg["num_hidden_layers"] = static_cast<int64_t>(2);
		cfg["num_attention_heads"] = static_cast<int64_t>(H);
		cfg["num_key_value_heads"] = static_cast<int64_t>(KV);
		cfg["intermediate_size"] = static_cast<int64_t>(D_FF);
		cfg["max_position_embeddings"] = static_cast<int64_t>(128);
		cfg["rms_norm_eps"] = 1e-5;
		cfg["rope_theta"] = 10000.0;
		/* Omit partial_rotary_factor to verify Bamba default = 0.5 */
		cfg["mamba_n_heads"] = static_cast<int64_t>(M_HEADS);
		cfg["mamba_d_head"] = static_cast<int64_t>(M_HD);
		cfg["mamba_d_state"] = static_cast<int64_t>(M_DSTATE);
		cfg["mamba_n_groups"] = static_cast<int64_t>(M_GROUPS);
		cfg["mamba_d_conv"] = static_cast<int64_t>(M_CONV_K);
		cfg["tie_word_embeddings"] = false;
		JsonValue attn_idx = JsonValue::make_array();
		attn_idx.push_back(static_cast<int64_t>(1));
		cfg["attn_layer_indices"] = std::move(attn_idx);
		write_text_file(hf_dir / "config.json", json_stringify(cfg));
		write_minimal_hf_tokenizer(hf_dir, V);

		MiniSafetensorsWriter sw;
		sw.add_f32("model.embed_tokens.weight", {V, D}, tok_embd);
		sw.add_f32("model.final_layernorm.weight", {D}, out_norm);
		sw.add_f32("lm_head.weight", {V, D}, out_head);

		sw.add_f32("model.layers.0.input_layernorm.weight", {D}, l0_an);
		sw.add_f32("model.layers.0.pre_ff_layernorm.weight", {D}, l0_fn);
		sw.add_f32("model.layers.0.mamba.in_proj.weight", {M_IN_DIM, D}, l0_in);
		sw.add_f32("model.layers.0.mamba.conv1d.weight", {M_CONV_DIM, 1u, M_CONV_K}, l0_cw);
		sw.add_f32("model.layers.0.mamba.conv1d.bias", {M_CONV_DIM}, l0_cb);
		sw.add_f32("model.layers.0.mamba.dt_bias", {M_HEADS}, l0_dtb);
		sw.add_f32("model.layers.0.mamba.A_log", {M_HEADS}, l0_alog);
		sw.add_f32("model.layers.0.mamba.D", {M_HEADS}, l0_d);
		sw.add_f32("model.layers.0.mamba.norm.weight", {M_INNER}, l0_sn);
		sw.add_f32("model.layers.0.mamba.out_proj.weight", {D, M_INNER}, l0_out);
		sw.add_f32("model.layers.0.feed_forward.gate_proj.weight", {D_FF, D}, l0_fg);
		sw.add_f32("model.layers.0.feed_forward.up_proj.weight", {D_FF, D}, l0_fu);
		sw.add_f32("model.layers.0.feed_forward.down_proj.weight", {D, D_FF}, l0_fd);

		sw.add_f32("model.layers.1.input_layernorm.weight", {D}, l1_an);
		sw.add_f32("model.layers.1.pre_ff_layernorm.weight", {D}, l1_fn);
		sw.add_f32("model.layers.1.self_attn.q_proj.weight", {H * HD, D}, l1_q);
		sw.add_f32("model.layers.1.self_attn.k_proj.weight", {KV * HD, D}, l1_k);
		sw.add_f32("model.layers.1.self_attn.v_proj.weight", {KV * HD, D}, l1_v);
		sw.add_f32("model.layers.1.self_attn.o_proj.weight", {D, H * HD}, l1_o);
		sw.add_f32("model.layers.1.feed_forward.gate_proj.weight", {D_FF, D}, l1_fg);
		sw.add_f32("model.layers.1.feed_forward.up_proj.weight", {D_FF, D}, l1_fu);
		sw.add_f32("model.layers.1.feed_forward.down_proj.weight", {D, D_FF}, l1_fd);
		CHECK(sw.write(hf_dir / "model.safetensors"), "write bamba safetensors");
	}

	std::unique_ptr<ModelStore> gstore, hstore;
	ModelConfig gcfg{}, hcfg{};
	std::string err;
	CHECK(open_model_store(gguf_path.string(), gstore, &err) == 0 &&
	              gstore->parse_model_config(gcfg, &err) == 0,
	      "open+parse bamba GGUF: " + err);
	CHECK(open_model_store(hf_dir.string(), hstore, &err) == 0 &&
	              hstore->parse_model_config(hcfg, &err) == 0,
	      "open+parse bamba HF: " + err);

	CHECK(gcfg.arch == ArchKind::Bamba && hcfg.arch == ArchKind::Bamba, "Bamba arch");
	CHECK(!gcfg.rope_neox && hcfg.rope_neox,
	      "Bamba GGUF uses interleaved RoPE while HF uses NeoX RoPE");
	CHECK(gcfg.rotary_dim == HD / 2u && hcfg.rotary_dim == HD / 2u,
	      "Bamba partial rotary_dim == head_dim / 2");

	const std::vector<int32_t> prompt = {2, 10, 4, 6};
	std::vector<float> gp, gd, hp, hd;
	CHECK(eval_prefill_and_decode(*gstore, gcfg, prompt, gp, gd), "Bamba GGUF");
	CHECK(eval_prefill_and_decode(*hstore, hcfg, prompt, hp, hd), "Bamba HF");
	CHECK(max_abs_diff(gp, gd) < 1e-5f, "Bamba GGUF prefill == decode");
	CHECK(max_abs_diff(hp, hd) < 1e-5f, "Bamba HF prefill == decode");
	CHECK(max_abs_diff(gp, hp) < 1e-5f, "Bamba GGUF == HF logits");

	verify_batch_snapshot_and_history(*gstore, gcfg, {2, 10}, {7, 3, 1}, 5, 9, "Bamba");
	verify_dual_gpu_modes(gguf_path, prompt, /*test_expert_split=*/false, "Bamba");
}

/* ========================================================================== */
/* 5. ADR 0002 FP8 safetensors transform check for Mamba-2 & ShortConv        */
/* ========================================================================== */

void test_fp8_safetensors_shortconv()
{
	std::printf("--- test_fp8_safetensors_shortconv ---\n");
	TempDir tmp("fp8_lfm2");
	fs::path dir = tmp.path / "lfm2_fp8";
	fs::create_directories(dir);

	const uint32_t V = 16u;
	const uint32_t D = 128u; /* multiple of FP8 block size 128 */
	const uint32_t D_FF = 128u;
	const uint32_t L_CACHE = 3u;

	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"] = std::string("lfm2");
	cfg["vocab_size"] = static_cast<int64_t>(V);
	cfg["hidden_size"] = static_cast<int64_t>(D);
	cfg["num_hidden_layers"] = static_cast<int64_t>(1);
	cfg["num_attention_heads"] = static_cast<int64_t>(2);
	cfg["num_key_value_heads"] = static_cast<int64_t>(1);
	cfg["intermediate_size"] = static_cast<int64_t>(D_FF);
	cfg["conv_L_cache"] = static_cast<int64_t>(L_CACHE);
	cfg["conv_bias"] = true;
	cfg["norm_eps"] = 1e-5;
	cfg["max_position_embeddings"] = static_cast<int64_t>(64);
	cfg["tie_word_embeddings"] = true;
	JsonValue lt = JsonValue::make_array();
	lt.push_back(std::string("conv"));
	cfg["layer_types"] = std::move(lt);
	JsonValue qcfg = JsonValue::make_object();
	qcfg["quant_method"] = std::string("fp8");
	JsonValue wbs = JsonValue::make_array();
	wbs.push_back(static_cast<int64_t>(128));
	wbs.push_back(static_cast<int64_t>(128));
	qcfg["weight_block_size"] = std::move(wbs);
	cfg["quantization_config"] = std::move(qcfg);
	write_text_file(dir / "config.json", json_stringify(cfg));
	write_minimal_hf_tokenizer(dir, V);

	/* Helper to add an FP8_E4M3 2D weight with 128x128 scale_inv */
	MiniSafetensorsWriter sw;
	auto add_fp8 = [&](const std::string &stem, uint32_t rows, uint32_t cols, uint8_t val) {
		std::vector<uint8_t> raw(static_cast<size_t>(rows) * cols, val);
		sw.add_raw(stem + ".weight", "F8_E4M3", {rows, cols}, raw);
		std::vector<float> sc((rows / 128u) * (cols / 128u), 0.05f);
		sw.add_f32(stem + ".weight_scale_inv", {rows / 128u, cols / 128u}, sc);
	};
	/* Convert F32 to BF16 raw bytes to test BF16 -> CastF32 on conv.conv.weight & bias */
	auto add_bf16 = [&](const std::string &name, const std::vector<uint64_t> &shape,
	                    const std::vector<float> &vals) {
		std::vector<uint8_t> raw(vals.size() * 2u);
		for (size_t i = 0u; i < vals.size(); i++) {
			uint32_t u = 0u;
			std::memcpy(&u, &vals[i], 4u);
			const uint16_t b = static_cast<uint16_t>(u >> 16);
			raw[2u * i] = static_cast<uint8_t>(b & 0xFFu);
			raw[2u * i + 1u] = static_cast<uint8_t>(b >> 8);
		}
		sw.add_raw(name, "BF16", shape, raw);
	};

	sw.add_f32("model.embed_tokens.weight", {V, D}, det_weights(V * D, 500u, 0.08f));
	sw.add_f32("model.embedding_norm.weight", {D}, det_pos_weights(D, 501u));
	sw.add_f32("model.layers.0.operator_norm.weight", {D}, det_pos_weights(D, 502u));
	sw.add_f32("model.layers.0.ffn_norm.weight", {D}, det_pos_weights(D, 503u));
	add_fp8("model.layers.0.conv.in_proj", 3u * D, D, 0x38u /* 1.0 in E4M3 */);
	add_bf16("model.layers.0.conv.conv.weight", {D, 1u, L_CACHE},
	         det_weights(D * L_CACHE, 504u, 0.2f));
	add_bf16("model.layers.0.conv.conv.bias", {D}, det_weights(D, 505u, 0.05f));
	add_fp8("model.layers.0.conv.out_proj", D, D, 0x38u);
	add_fp8("model.layers.0.feed_forward.w1", D_FF, D, 0x38u);
	add_fp8("model.layers.0.feed_forward.w3", D_FF, D, 0x38u);
	add_fp8("model.layers.0.feed_forward.w2", D, D_FF, 0x38u);
	CHECK(sw.write(dir / "model.safetensors"), "write lfm2_fp8 safetensors");

	std::unique_ptr<ModelStore> store;
	ModelConfig mcfg{};
	std::string err;
	CHECK(open_model_store(dir.string(), store, &err) == 0, "open lfm2_fp8: " + err);
	CHECK(store->parse_model_config(mcfg, &err) == 0, "parse lfm2_fp8: " + err);
	std::vector<float> p, d;
	CHECK(eval_prefill_and_decode(*store, mcfg, {1, 4, 2}, p, d) && max_abs_diff(p, d) < 1e-4f,
	      "Lfm2 FP8 safetensors prefill == decode");
}

/* ========================================================================== */
/* 6. Negative validation & arch metadata checks                              */
/* ========================================================================== */

void test_negative_validation()
{
	std::printf("--- test_negative_validation ---\n");
	TempDir tmp("neg");

	/* Invalid zero shortconv.l_cache in GGUF */
	{
		fs::path p = tmp.path / "bad_lfm2.gguf";
		MiniGgufWriter w;
		w.add_string("general.architecture", "lfm2");
		w.add_u32("lfm2.block_count", 1u);
		w.add_u32("lfm2.embedding_length", 16u);
		w.add_u32("lfm2.context_length", 32u);
		w.add_u32("lfm2.attention.head_count", 2u);
		w.add_u32("lfm2.attention.head_count_kv", 1u);
		w.add_u32("lfm2.shortconv.l_cache", 0u);
		w.add_u32("lfm2.feed_forward_length", 16u);
		w.add_f32_tensor("token_embd.weight", {16u, 8u}, det_weights(128u, 1u));
		CHECK(w.write(p), "write bad_lfm2.gguf");
		std::unique_ptr<ModelStore> s;
		ModelConfig c{};
		std::string err;
		CHECK(open_model_store(p.string(), s, &err) == 0, "open bad_lfm2");
		CHECK(s->parse_model_config(c, &err) == -EINVAL, "reject zero shortconv.l_cache");
	}

	/* Invalid negative granitehybrid.logit_scale in GGUF */
	{
		fs::path p = tmp.path / "bad_granite.gguf";
		MiniGgufWriter w;
		w.add_string("general.architecture", "granitehybrid");
		w.add_u32("granitehybrid.block_count", 1u);
		w.add_u32("granitehybrid.embedding_length", 16u);
		w.add_u32("granitehybrid.context_length", 32u);
		w.add_u32("granitehybrid.attention.head_count", 2u);
		w.add_u32("granitehybrid.attention.head_count_kv", 1u);
		w.add_f32("granitehybrid.logit_scale", -2.0f);
		w.add_u32("granitehybrid.feed_forward_length", 16u);
		w.add_f32_tensor("token_embd.weight", {16u, 8u}, det_weights(128u, 2u));
		CHECK(w.write(p), "write bad_granite.gguf");
		std::unique_ptr<ModelStore> s;
		ModelConfig c{};
		std::string err;
		CHECK(open_model_store(p.string(), s, &err) == 0, "open bad_granite");
		CHECK(s->parse_model_config(c, &err) == -EINVAL,
		      "reject negative granitehybrid.logit_scale");
	}

	/* Invalid ssm_dt_min > ssm_dt_max in manifest validation */
	{
		ModelConfig cfg{};
		cfg.arch = ArchKind::NemotronH;
		cfg.n_layers = 1u;
		cfg.d_model = 16u;
		cfg.vocab_size = 8u;
		cfg.ssm_dt_min = 5.0f;
		cfg.ssm_dt_max = 1.0f;
		cfg.residual_scale = 1.0f;
		cfg.layer_kinds = {LayerKind::MlpOnly};
		fs::path p = tmp.path / "empty.gguf";
		MiniGgufWriter w;
		w.add_string("general.architecture", "nemotron_h");
		w.add_f32_tensor("token_embd.weight", {16u, 8u}, det_weights(128u, 3u));
		w.write(p);
		std::unique_ptr<ModelStore> s;
		std::string err;
		CHECK(open_model_store(p.string(), s, &err) == 0, "open empty");
		ModelWeightManifest man{};
		WeightLoadPlan plan{0u, 1u, true, true, {}};
		CHECK(resolve_model_weights(*s, cfg, plan, man) == -EINVAL,
		      "reject ssm_dt_min > ssm_dt_max");
		cfg.ssm_dt_min = 0.0f;
		cfg.residual_scale = 0.0f;
		CHECK(resolve_model_weights(*s, cfg, plan, man) == -EINVAL,
		      "reject residual_scale <= 0");
	}

	/* Verify strict json_parse still rejects Infinity while opt-in allow_nonfinite accepts it */
	{
		JsonValue jv;
		CHECK(json_parse("[0.0, Infinity]", jv) != 0,
		      "strict json_parse rejects Infinity by default");
		JsonParseOptions opts{};
		opts.allow_nonfinite = true;
		CHECK(json_parse("[0.0, Infinity, -Infinity, NaN]", jv, nullptr, opts) == 0 &&
		              jv.is_array() && jv.as_array().size() == 4u &&
		              std::isinf(jv.as_array()[1].as_double()) &&
		              jv.as_array()[1].as_double() > 0.0 &&
		              std::isinf(jv.as_array()[2].as_double()) &&
		              jv.as_array()[2].as_double() < 0.0 &&
		              std::isnan(jv.as_array()[3].as_double()),
		      "allow_nonfinite json_parse accepts Infinity/-Infinity/NaN");
		CHECK(json_stringify(jv) == "[0,null,null,null]",
		      "strict json_stringify stays RFC 8259");
		CHECK(json_stringify_allow_nonfinite(jv) == "[0,Infinity,-Infinity,NaN]",
		      "json_stringify_allow_nonfinite preserves Infinity/-Infinity/NaN");
	}

	/* Verify Tokenizer::load_from_hf_dir reads eos_token_id even when config.json has Infinity */
	{
		fs::path tdir = tmp.path / "tok_inf";
		fs::create_directories(tdir);
		write_minimal_hf_tokenizer(tdir, 16u);
		write_text_file(tdir / "config.json",
		                "{\"model_type\":\"nemotron_h\",\"eos_token_id\":12,\"time_step_"
		                "limit\":[0.0,Infinity]}");
		Tokenizer tok;
		std::string terr;
		CHECK(tok.load_from_hf_json(tdir.string(), &terr) == 0,
		      "Tokenizer loads HF dir with Infinity in config.json: " + terr);
		CHECK(tok.is_eos(12),
		      "Tokenizer scans eos_token_id=12 from config.json with Infinity");
	}

	/* Verify non-finite or non-positive LFM2 block_ffn_dim_multiplier is rejected (no UB) */
	for (const char *bad_mult : {"NaN", "Infinity", "-1.0", "0.0"}) {
		JsonValue jcfg;
		JsonParseOptions opts{};
		opts.allow_nonfinite = true;
		const std::string raw =
			std::string(
				"{\"model_type\":\"lfm2\",\"vocab_size\":16,\"hidden_size\":16,"
				"\"num_hidden_layers\":1,\"num_attention_heads\":2,"
				"\"num_key_value_heads\":1,\"intermediate_size\":32,"
				"\"block_auto_adjust_ff_dim\":true,\"block_ffn_dim_multiplier\":") +
			bad_mult + "}";
		CHECK(json_parse(raw, jcfg, nullptr, opts) == 0, "parse bad_mult JSON");
		ModelConfig mc{};
		std::string merr;
		CHECK(hf_parse_model_config_json(jcfg, mc, &merr) == -EINVAL,
		      std::string("reject bad LFM2 block_ffn_dim_multiplier=") + bad_mult);
	}

	/* Verify arch helper strings & tool call format defaults */
	CHECK(std::string(fit_arch_name(ArchKind::NemotronH)) == "nemotron_h",
	      "fit_arch_name NemotronH");
	CHECK(std::string(fit_arch_name(ArchKind::Lfm2)) == "lfm2", "fit_arch_name Lfm2");
	CHECK(std::string(fit_arch_name(ArchKind::GraniteHybrid)) == "granitehybrid",
	      "fit_arch_name GraniteHybrid");
	CHECK(std::string(fit_arch_name(ArchKind::Bamba)) == "bamba", "fit_arch_name Bamba");
	CHECK(tool_call_format_for(ArchKind::NemotronH, false) == ToolCallFormat::None,
	      "tool_call_format NemotronH");
	CHECK(tool_call_format_for(ArchKind::Lfm2, false) == ToolCallFormat::None,
	      "tool_call_format Lfm2");
}

/* ========================================================================== */
/* 7. Independent inline analytical reference oracle (no engine math reuse)   */
/* ========================================================================== */

void test_inline_math_oracles()
{
	std::printf("--- test_inline_math_oracles ---\n");
	TempDir tmp("oracle");

	auto ref_matvec = [](const float *x, const float *W, uint32_t d_in, uint32_t d_out,
	                     float *y) {
		for (uint32_t o = 0u; o < d_out; o++) {
			double acc = 0.0;
			const float *row = W + static_cast<size_t>(o) * d_in;
			for (uint32_t i = 0u; i < d_in; i++)
				acc += static_cast<double>(x[i]) * static_cast<double>(row[i]);
			y[o] = static_cast<float>(acc);
		}
	};
	auto ref_rmsnorm = [](const float *x, const float *w, uint32_t n, float eps, float *y) {
		double ss = 0.0;
		for (uint32_t i = 0u; i < n; i++)
			ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
		const double inv = 1.0 / std::sqrt(ss / static_cast<double>(n) + eps);
		for (uint32_t i = 0u; i < n; i++)
			y[i] = static_cast<float>(static_cast<double>(x[i]) * inv * w[i]);
	};
	auto ref_silu = [](float x) { return x / (1.0f + std::exp(-x)); };
	auto ref_relu2 = [](float x) { return (x > 0.0f) ? (x * x) : 0.0f; };

	/* A. 2-token Mamba-2 + 2-matrix ReLU^2 + latent ReLU^2 MoE exact analytical oracle */
	{
		const uint32_t V = 8u, D = 8u, D_FF = 6u, D_LAT = 4u, D_EXP = 4u, D_SH = 4u;
		const uint32_t N_EXP = 2u, TOP_K = 1u;
		const uint32_t MH = 2u, MHD = 4u, MINNER = 8u, MG = 2u, MDS = 2u, MK = 3u;
		const uint32_t MCONV = MINNER + 2u * MG * MDS; /* 16 */
		const uint32_t MINP = MINNER + MCONV + MH;     /* 26 */
		const float EPS = 1e-5f;

		const auto emb = det_weights(V * D, 701u, 0.3f);
		const auto onorm = det_pos_weights(D, 702u);
		const auto head = det_weights(V * D, 703u, 0.2f);
		/* L0 Mamba2 */
		const auto n0 = det_pos_weights(D, 710u);
		const auto in0 = det_weights(MINP * D, 711u, 0.25f);
		const auto cw0 = det_weights(MCONV * MK, 712u, 0.25f);
		const auto cb0 = det_weights(MCONV, 713u, 0.1f);
		const auto dtb0 = det_weights(MH, 714u, 0.3f);
		const auto alog0 = det_weights(MH, 715u, 0.3f);
		const auto d0 = det_pos_weights(MH, 716u, 0.5f, 1.5f);
		const auto sn0 = det_pos_weights(MINNER, 717u);
		const auto out0 = det_weights(D * MINNER, 718u, 0.25f);
		/* L1 MlpOnly ReLU^2 */
		const auto n1 = det_pos_weights(D, 720u);
		const auto up1 = det_weights(D_FF * D, 721u, 0.25f);
		const auto dn1 = det_weights(D * D_FF, 722u, 0.25f);
		/* L2 MoeOnly latent ReLU^2 + shared ReLU^2 */
		const auto n2 = det_pos_weights(D, 730u);
		const auto rt2 = det_weights(N_EXP * D, 731u, 0.3f);
		const auto rb2 = det_weights(N_EXP, 732u, 0.2f);
		const auto ld2 = det_weights(D_LAT * D, 733u, 0.25f);
		const auto lu2 = det_weights(D * D_LAT, 734u, 0.25f);
		const auto ue2 = det_weights(N_EXP * D_EXP * D_LAT, 735u, 0.25f);
		const auto de2 = det_weights(N_EXP * D_LAT * D_EXP, 736u, 0.25f);
		const auto su2 = det_weights(D_SH * D, 737u, 0.25f);
		const auto sd2 = det_weights(D * D_SH, 738u, 0.25f);

		fs::path hdir = tmp.path / "oracle_nem";
		fs::create_directories(hdir);
		JsonValue cfg = JsonValue::make_object();
		cfg["model_type"] = std::string("nemotron_h");
		cfg["vocab_size"] = static_cast<int64_t>(V);
		cfg["hidden_size"] = static_cast<int64_t>(D);
		cfg["num_hidden_layers"] = static_cast<int64_t>(3);
		cfg["hybrid_override_pattern"] = std::string("M-E");
		cfg["num_attention_heads"] = static_cast<int64_t>(2);
		cfg["num_key_value_heads"] = static_cast<int64_t>(1);
		cfg["head_dim"] = static_cast<int64_t>(4);
		cfg["intermediate_size"] = static_cast<int64_t>(D_FF);
		cfg["max_position_embeddings"] = static_cast<int64_t>(32);
		cfg["layer_norm_epsilon"] = static_cast<double>(EPS);
		cfg["mamba_num_heads"] = static_cast<int64_t>(MH);
		cfg["mamba_head_dim"] = static_cast<int64_t>(MHD);
		cfg["ssm_state_size"] = static_cast<int64_t>(MDS);
		cfg["n_groups"] = static_cast<int64_t>(MG);
		cfg["conv_kernel"] = static_cast<int64_t>(MK);
		cfg["n_routed_experts"] = static_cast<int64_t>(N_EXP);
		cfg["num_experts_per_tok"] = static_cast<int64_t>(TOP_K);
		cfg["moe_intermediate_size"] = static_cast<int64_t>(D_EXP);
		cfg["moe_shared_expert_intermediate_size"] = static_cast<int64_t>(D_SH);
		cfg["moe_latent_size"] = static_cast<int64_t>(D_LAT);
		cfg["routed_scaling_factor"] = 2.0;
		cfg["norm_topk_prob"] = true;
		cfg["tie_word_embeddings"] = false;
		write_text_file(hdir / "config.json", json_stringify(cfg));
		write_minimal_hf_tokenizer(hdir, V);
		MiniSafetensorsWriter sw;
		sw.add_f32("backbone.embeddings.weight", {V, D}, emb);
		sw.add_f32("backbone.norm_f.weight", {D}, onorm);
		sw.add_f32("lm_head.weight", {V, D}, head);
		sw.add_f32("backbone.layers.0.norm.weight", {D}, n0);
		sw.add_f32("backbone.layers.0.mixer.in_proj.weight", {MINP, D}, in0);
		sw.add_f32("backbone.layers.0.mixer.conv1d.weight", {MCONV, 1u, MK}, cw0);
		sw.add_f32("backbone.layers.0.mixer.conv1d.bias", {MCONV}, cb0);
		sw.add_f32("backbone.layers.0.mixer.dt_bias", {MH}, dtb0);
		sw.add_f32("backbone.layers.0.mixer.A_log", {MH}, alog0);
		sw.add_f32("backbone.layers.0.mixer.D", {MH}, d0);
		sw.add_f32("backbone.layers.0.mixer.norm.weight", {MINNER}, sn0);
		sw.add_f32("backbone.layers.0.mixer.out_proj.weight", {D, MINNER}, out0);
		sw.add_f32("backbone.layers.1.norm.weight", {D}, n1);
		sw.add_f32("backbone.layers.1.mixer.up_proj.weight", {D_FF, D}, up1);
		sw.add_f32("backbone.layers.1.mixer.down_proj.weight", {D, D_FF}, dn1);
		sw.add_f32("backbone.layers.2.norm.weight", {D}, n2);
		sw.add_f32("backbone.layers.2.mixer.gate.weight", {N_EXP, D}, rt2);
		sw.add_f32("backbone.layers.2.mixer.gate.e_score_correction_bias", {N_EXP}, rb2);
		sw.add_f32("backbone.layers.2.mixer.fc1_latent_proj.weight", {D_LAT, D}, ld2);
		sw.add_f32("backbone.layers.2.mixer.fc2_latent_proj.weight", {D, D_LAT}, lu2);
		sw.add_f32("backbone.layers.2.mixer.experts.up_proj.weight", {N_EXP, D_EXP, D_LAT},
		           ue2);
		sw.add_f32("backbone.layers.2.mixer.experts.down_proj.weight",
		           {N_EXP, D_LAT, D_EXP}, de2);
		sw.add_f32("backbone.layers.2.mixer.shared_experts.up_proj.weight", {D_SH, D}, su2);
		sw.add_f32("backbone.layers.2.mixer.shared_experts.down_proj.weight", {D, D_SH},
		           sd2);
		CHECK(sw.write(hdir / "model.safetensors"), "write oracle_nem");

		/* Hand-compute 2 tokens [1, 4] */
		const std::vector<int32_t> toks = {1, 4};
		std::vector<float> cstate(MCONV * (MK - 1u), 0.0f);
		std::vector<float> sstate(MH * MHD * MDS, 0.0f);
		std::vector<float> expected_logits(V, 0.0f);
		for (int32_t tid : toks) {
			std::vector<float> h(emb.begin() + tid * D, emb.begin() + (tid + 1) * D);
			/* L0 Mamba2 */
			std::vector<float> xn(D);
			ref_rmsnorm(h.data(), n0.data(), D, EPS, xn.data());
			std::vector<float> proj(MINP);
			ref_matvec(xn.data(), in0.data(), D, MINP, proj.data());
			std::vector<float> xbc(MCONV);
			for (uint32_t c = 0u; c < MCONV; c++) {
				float acc = cb0[c];
				for (uint32_t m = 0u; m < MK - 1u; m++)
					acc += cstate[c * (MK - 1u) + m] * cw0[c * MK + m];
				acc += proj[MINNER + c] * cw0[c * MK + (MK - 1u)];
				for (uint32_t m = 0u; m + 1u < MK - 1u; m++)
					cstate[c * (MK - 1u) + m] = cstate[c * (MK - 1u) + m + 1u];
				cstate[c * (MK - 1u) + (MK - 2u)] = proj[MINNER + c];
				xbc[c] = ref_silu(acc);
			}
			std::vector<float> y(MINNER);
			for (uint32_t hd_i = 0u; hd_i < MH; hd_i++) {
				const uint32_t g = hd_i / (MH / MG);
				const float dt_in = proj[MINNER + MCONV + hd_i] + dtb0[hd_i];
				const float dt = std::log1pf(std::expf(dt_in));
				const float dA = std::expf(dt * (-std::expf(alog0[hd_i])));
				for (uint32_t di = 0u; di < MHD; di++) {
					const float xv = xbc[hd_i * MHD + di];
					float sum = 0.0f;
					for (uint32_t si = 0u; si < MDS; si++) {
						const size_t idx = (hd_i * MHD + di) * MDS + si;
						const float b = xbc[MINNER + g * MDS + si];
						const float c =
							xbc[MINNER + MG * MDS + g * MDS + si];
						sstate[idx] = dA * sstate[idx] + dt * xv * b;
						sum += sstate[idx] * c;
					}
					y[hd_i * MHD + di] = sum + d0[hd_i] * xv;
				}
			}
			for (uint32_t i = 0u; i < MINNER; i++)
				y[i] *= ref_silu(proj[i]);
			const uint32_t gs = MINNER / MG;
			for (uint32_t grp = 0u; grp < MG; grp++)
				ref_rmsnorm(y.data() + grp * gs, sn0.data() + grp * gs, gs, EPS,
				            y.data() + grp * gs);
			std::vector<float> o0(D);
			ref_matvec(y.data(), out0.data(), MINNER, D, o0.data());
			for (uint32_t i = 0u; i < D; i++)
				h[i] += o0[i];

			/* L1 MlpOnly ReLU^2 */
			ref_rmsnorm(h.data(), n1.data(), D, EPS, xn.data());
			std::vector<float> u1(D_FF), o1(D);
			ref_matvec(xn.data(), up1.data(), D, D_FF, u1.data());
			for (float &v : u1)
				v = ref_relu2(v);
			ref_matvec(u1.data(), dn1.data(), D_FF, D, o1.data());
			for (uint32_t i = 0u; i < D; i++)
				h[i] += o1[i];

			/* L2 MoeOnly latent ReLU^2 + shared ReLU^2 (top_k = 1 -> weight = 2.0) */
			ref_rmsnorm(h.data(), n2.data(), D, EPS, xn.data());
			std::vector<float> rl(N_EXP);
			ref_matvec(xn.data(), rt2.data(), D, N_EXP, rl.data());
			const float s0 = 1.0f / (1.0f + std::exp(-rl[0])) + rb2[0];
			const float s1 = 1.0f / (1.0f + std::exp(-rl[1])) + rb2[1];
			const uint32_t best_e = (s0 >= s1) ? 0u : 1u;
			std::vector<float> xlat(D_LAT), eh(D_EXP), ed(D_LAT), rout(D);
			ref_matvec(xn.data(), ld2.data(), D, D_LAT, xlat.data());
			ref_matvec(xlat.data(), ue2.data() + best_e * D_EXP * D_LAT, D_LAT, D_EXP,
			           eh.data());
			for (float &v : eh)
				v = ref_relu2(v);
			ref_matvec(eh.data(), de2.data() + best_e * D_LAT * D_EXP, D_EXP, D_LAT,
			           ed.data());
			for (float &v : ed)
				v *= 2.0f; /* norm_topk_prob=true, top_k=1, routed_scaling_factor=2.0 */
			ref_matvec(ed.data(), lu2.data(), D_LAT, D, rout.data());
			std::vector<float> shh(D_SH), sho(D);
			ref_matvec(xn.data(), su2.data(), D, D_SH, shh.data());
			for (float &v : shh)
				v = ref_relu2(v);
			ref_matvec(shh.data(), sd2.data(), D_SH, D, sho.data());
			for (uint32_t i = 0u; i < D; i++)
				h[i] += rout[i] + sho[i];

			/* Final norm & head */
			ref_rmsnorm(h.data(), onorm.data(), D, EPS, xn.data());
			ref_matvec(xn.data(), head.data(), D, V, expected_logits.data());
		}

		std::unique_ptr<ModelStore> st;
		ModelConfig mc{};
		std::string err;
		CHECK(open_model_store(hdir.string(), st, &err) == 0 &&
		              st->parse_model_config(mc, &err) == 0,
		      "open+parse oracle_nem: " + err);
		std::vector<float> gp, gd;
		CHECK(eval_prefill_and_decode(*st, mc, toks, gp, gd), "run oracle_nem");
		CHECK(max_abs_diff(gp, expected_logits) < 1e-5f,
		      "Nemotron-H Mamba2+ReLU2+LatentMoE matches hand-computed analytical oracle");
	}

	/* B. 2-token ShortConv + SwiGLU exact analytical oracle */
	{
		const uint32_t V = 8u, D = 8u, D_FF = 6u, K = 3u;
		const float EPS = 1e-5f;
		const auto emb = det_weights(V * D, 801u, 0.3f);
		const auto onorm = det_pos_weights(D, 802u);
		const auto an = det_pos_weights(D, 810u);
		const auto fn = det_pos_weights(D, 811u);
		const auto sc_in = det_weights(3u * D * D, 812u, 0.25f);
		const auto sc_cw = det_weights(D * K, 813u, 0.25f);
		const auto sc_cb = det_weights(D, 814u, 0.1f);
		const auto sc_out = det_weights(D * D, 815u, 0.25f);
		const auto fg = det_weights(D_FF * D, 816u, 0.25f);
		const auto fu = det_weights(D_FF * D, 817u, 0.25f);
		const auto fd = det_weights(D * D_FF, 818u, 0.25f);

		fs::path hdir = tmp.path / "oracle_lfm2";
		fs::create_directories(hdir);
		JsonValue cfg = JsonValue::make_object();
		cfg["model_type"] = std::string("lfm2");
		cfg["vocab_size"] = static_cast<int64_t>(V);
		cfg["hidden_size"] = static_cast<int64_t>(D);
		cfg["num_hidden_layers"] = static_cast<int64_t>(1);
		cfg["num_attention_heads"] = static_cast<int64_t>(2);
		cfg["num_key_value_heads"] = static_cast<int64_t>(1);
		cfg["intermediate_size"] = static_cast<int64_t>(D_FF);
		cfg["block_auto_adjust_ff_dim"] = false;
		cfg["conv_L_cache"] = static_cast<int64_t>(K);
		cfg["conv_bias"] = true;
		cfg["norm_eps"] = static_cast<double>(EPS);
		cfg["max_position_embeddings"] = static_cast<int64_t>(32);
		cfg["tie_word_embeddings"] = true;
		JsonValue lt = JsonValue::make_array();
		lt.push_back(std::string("conv"));
		cfg["layer_types"] = std::move(lt);
		write_text_file(hdir / "config.json", json_stringify(cfg));
		write_minimal_hf_tokenizer(hdir, V);
		MiniSafetensorsWriter sw;
		sw.add_f32("model.embed_tokens.weight", {V, D}, emb);
		sw.add_f32("model.embedding_norm.weight", {D}, onorm);
		sw.add_f32("model.layers.0.operator_norm.weight", {D}, an);
		sw.add_f32("model.layers.0.ffn_norm.weight", {D}, fn);
		sw.add_f32("model.layers.0.conv.in_proj.weight", {3u * D, D}, sc_in);
		sw.add_f32("model.layers.0.conv.conv.weight", {D, 1u, K}, sc_cw);
		sw.add_f32("model.layers.0.conv.conv.bias", {D}, sc_cb);
		sw.add_f32("model.layers.0.conv.out_proj.weight", {D, D}, sc_out);
		sw.add_f32("model.layers.0.feed_forward.w1.weight", {D_FF, D}, fg);
		sw.add_f32("model.layers.0.feed_forward.w3.weight", {D_FF, D}, fu);
		sw.add_f32("model.layers.0.feed_forward.w2.weight", {D, D_FF}, fd);
		CHECK(sw.write(hdir / "model.safetensors"), "write oracle_lfm2");

		const std::vector<int32_t> toks = {2, 5};
		std::vector<float> cstate(D * (K - 1u), 0.0f);
		std::vector<float> expected_logits(V, 0.0f);
		for (int32_t tid : toks) {
			std::vector<float> h(emb.begin() + tid * D, emb.begin() + (tid + 1) * D);
			std::vector<float> xn(D), bcx(3u * D), y(D), sc_o(D);
			ref_rmsnorm(h.data(), an.data(), D, EPS, xn.data());
			ref_matvec(xn.data(), sc_in.data(), D, 3u * D, bcx.data());
			for (uint32_t c = 0u; c < D; c++) {
				const float bx = bcx[c] * bcx[2u * D + c];
				float acc = sc_cb[c];
				for (uint32_t m = 0u; m < K - 1u; m++)
					acc += cstate[c * (K - 1u) + m] * sc_cw[c * K + m];
				acc += bx * sc_cw[c * K + (K - 1u)];
				for (uint32_t m = 0u; m + 1u < K - 1u; m++)
					cstate[c * (K - 1u) + m] = cstate[c * (K - 1u) + m + 1u];
				cstate[c * (K - 1u) + (K - 2u)] = bx;
				y[c] = bcx[D + c] * acc;
			}
			ref_matvec(y.data(), sc_out.data(), D, D, sc_o.data());
			for (uint32_t i = 0u; i < D; i++)
				h[i] += sc_o[i];

			ref_rmsnorm(h.data(), fn.data(), D, EPS, xn.data());
			std::vector<float> g(D_FF), u(D_FF), fo(D);
			ref_matvec(xn.data(), fg.data(), D, D_FF, g.data());
			ref_matvec(xn.data(), fu.data(), D, D_FF, u.data());
			for (uint32_t i = 0u; i < D_FF; i++)
				g[i] = ref_silu(g[i]) * u[i];
			ref_matvec(g.data(), fd.data(), D_FF, D, fo.data());
			for (uint32_t i = 0u; i < D; i++)
				h[i] += fo[i];

			ref_rmsnorm(h.data(), onorm.data(), D, EPS, xn.data());
			ref_matvec(xn.data(), emb.data(), D, V, expected_logits.data());
		}

		std::unique_ptr<ModelStore> st;
		ModelConfig mc{};
		std::string err;
		CHECK(open_model_store(hdir.string(), st, &err) == 0 &&
		              st->parse_model_config(mc, &err) == 0,
		      "open+parse oracle_lfm2: " + err);
		std::vector<float> gp, gd;
		CHECK(eval_prefill_and_decode(*st, mc, toks, gp, gd), "run oracle_lfm2");
		CHECK(max_abs_diff(gp, expected_logits) < 1e-5f,
		      "LFM2 ShortConv+SwiGLU matches hand-computed analytical oracle");
	}
}

} /* namespace */

int main()
{
	test_nemotron_h_gguf_and_hf();
	test_lfm2_gguf_and_hf();
	test_granite_hybrid_dense_and_moe();
	test_bamba_gguf_and_hf();
	test_fp8_safetensors_shortconv();
	test_negative_validation();
	test_inline_math_oracles();

	if (g_failures == 0) {
		std::printf(
			"[PASS] test_engine_ws1c: all WS-1C contract & CPU oracle tests passed\n");
		return 0;
	}
	std::fprintf(stderr, "[FAIL] test_engine_ws1c: %d failure(s)\n", g_failures);
	return 1;
}
