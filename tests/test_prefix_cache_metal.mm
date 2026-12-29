/*
 * Cinder Tier 1B: tests/test_prefix_cache_metal.mm
 *
 * Real Apple Silicon Metal 4 cross-backend SSD prefix-cache verification:
 *   1. Synthetic 2-layer pure-attention Qwen3:
 *      - Both CpuRefBackend and MetalBackend report is_portable_pure_kv() == true
 *      - Capture StateSnapshot on CpuRefBackend (magic CSNP), persist to SSD via
 *        PrefixCache::flush_to_disk(), reopen in fresh PrefixCache, restore onto
 *        MetalBackend (magic MSNP), and verify next-token logits match fresh
 *        MetalBackend full prefill (< 1e-2 max abs diff) for both full-length and
 *        partial-prefix restores.
 *   2. Synthetic 2-layer hybrid Qwen3.5 (1 LinearAttention + 1 FullAttention):
 *      - Both CpuRefBackend and MetalBackend report is_portable_pure_kv() == false
 *      - MetalBackend rejects a CSNP snapshot from CpuRefBackend with -EINVAL.
 */
#include "backend/common/backend.h"
#include "base/json.h"
#include "formats/model_store.h"
#include "runtime/cache/prefix_cache.h"

#include <algorithm>
#include <cassert>
#include <cmath>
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

namespace {

struct ScopedTempDir {
	fs::path path;
	ScopedTempDir()
	{
		std::string tmpl = "/tmp/cinder_cpx_metal_XXXXXX";
		char *d = ::mkdtemp(tmpl.data());
		assert(d != nullptr);
		path = d;
	}
	~ScopedTempDir()
	{
		std::error_code ec;
		fs::remove_all(path, ec);
	}
};

uint16_t f32_to_bf16(float f)
{
	uint32_t u = 0u;
	std::memcpy(&u, &f, 4u);
	return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

void write_text(const fs::path &p, const std::string &s)
{
	std::ofstream f(p, std::ios::binary);
	f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

struct SfT {
	std::string           name, dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t>  bytes;
};

void add_bf16(std::vector<SfT> &v, const std::string &name,
	      const std::vector<uint64_t> &shape, const std::vector<float> &vals)
{
	SfT t{name, "BF16", shape, std::vector<uint8_t>(vals.size() * 2u)};
	for (size_t i = 0u; i < vals.size(); ++i) {
		uint16_t b = f32_to_bf16(vals[i]);
		std::memcpy(t.bytes.data() + i * 2u, &b, 2u);
	}
	v.push_back(std::move(t));
}

void add_f32(std::vector<SfT> &v, const std::string &name,
	     const std::vector<uint64_t> &shape, const std::vector<float> &vals)
{
	SfT t{name, "F32", shape, std::vector<uint8_t>(vals.size() * 4u)};
	std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
	v.push_back(std::move(t));
}

void write_sf(const fs::path &p, const std::vector<SfT> &ts)
{
	JsonValue hdr = JsonValue::make_object();
	size_t    off = 0u;
	for (const auto &t : ts) {
		JsonValue e = JsonValue::make_object();
		e["dtype"]  = t.dtype;
		JsonValue sh = JsonValue::make_array();
		for (uint64_t d : t.shape)
			sh.push_back(static_cast<int64_t>(d));
		e["shape"] = std::move(sh);
		JsonValue offs = JsonValue::make_array();
		offs.push_back(static_cast<int64_t>(off));
		offs.push_back(static_cast<int64_t>(off + t.bytes.size()));
		e["data_offsets"] = std::move(offs);
		hdr[t.name]       = std::move(e);
		off += t.bytes.size();
	}
	std::string hs = json_stringify(hdr);
	while ((hs.size() & 7u) != 0u)
		hs.push_back(' ');
	uint64_t hlen = hs.size();
	std::ofstream f(p, std::ios::binary);
	f.write(reinterpret_cast<const char *>(&hlen), 8);
	f.write(hs.data(), static_cast<std::streamsize>(hs.size()));
	for (const auto &t : ts)
		f.write(reinterpret_cast<const char *>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
}

void write_tiny_tokenizer(const fs::path &dir, uint32_t vocab_size)
{
	JsonValue vocab = JsonValue::make_object();
	for (uint32_t i = 0u; i < vocab_size; ++i)
		vocab["t" + std::to_string(i)] = static_cast<int64_t>(i);
	JsonValue m   = JsonValue::make_object();
	m["type"]     = "BPE";
	m["vocab"]    = std::move(vocab);
	m["merges"]   = JsonValue::make_array();
	JsonValue dec = JsonValue::make_object();
	dec["type"]   = "ByteLevel";
	JsonValue tj  = JsonValue::make_object();
	tj["model"]        = std::move(m);
	tj["added_tokens"] = JsonValue::make_array();
	tj["decoder"]      = std::move(dec);
	write_text(dir / "tokenizer.json", json_stringify(tj));
}

void create_tiny_pure_qwen3(const fs::path &dir, uint32_t HD = 32u)
{
	fs::create_directories(dir);
	const uint32_t V = 48u, D = 64u, FF = 64u, NH = 2u, NKV = 1u;
	std::mt19937 rng(1234u);
	std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
	auto rvec = [&](size_t n) {
		std::vector<float> r(n);
		for (float &x : r)
			x = dist(rng);
		return r;
	};

	JsonValue cfg              = JsonValue::make_object();
	cfg["model_type"]          = "qwen3";
	cfg["vocab_size"]          = static_cast<int64_t>(V);
	cfg["num_hidden_layers"]   = 2;
	cfg["hidden_size"]         = static_cast<int64_t>(D);
	cfg["intermediate_size"]   = static_cast<int64_t>(FF);
	cfg["num_attention_heads"] = static_cast<int64_t>(NH);
	cfg["num_key_value_heads"] = static_cast<int64_t>(NKV);
	cfg["head_dim"]            = static_cast<int64_t>(HD);
	cfg["rms_norm_eps"]        = 1e-6;
	cfg["rope_theta"]          = 10000.0;
	cfg["tie_word_embeddings"] = true;
	write_text(dir / "config.json", json_stringify(cfg));
	write_tiny_tokenizer(dir, V);

	std::vector<SfT> ts;
	add_bf16(ts, "model.embed_tokens.weight", {V, D}, rvec(V * D));
	add_bf16(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f));
	for (uint32_t l = 0u; l < 2u; ++l) {
		const std::string p = "model.layers." + std::to_string(l) + ".";
		add_bf16(ts, p + "input_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
		add_bf16(ts, p + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
		add_bf16(ts, p + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
		add_bf16(ts, p + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
		add_bf16(ts, p + "self_attn.q_proj.weight", {NH * HD, D}, rvec(NH * HD * D));
		add_bf16(ts, p + "self_attn.k_proj.weight", {NKV * HD, D}, rvec(NKV * HD * D));
		add_bf16(ts, p + "self_attn.v_proj.weight", {NKV * HD, D}, rvec(NKV * HD * D));
		add_bf16(ts, p + "self_attn.o_proj.weight", {D, NH * HD}, rvec(D * NH * HD));
		add_bf16(ts, p + "mlp.gate_proj.weight", {FF, D}, rvec(FF * D));
		add_bf16(ts, p + "mlp.up_proj.weight", {FF, D}, rvec(FF * D));
		add_bf16(ts, p + "mlp.down_proj.weight", {D, FF}, rvec(D * FF));
	}
	write_sf(dir / "model.safetensors", ts);
}

void create_tiny_hybrid_qwen35(const fs::path &dir,
			       uint32_t HD = 32u,
			       uint32_t SKD = 16u,
			       uint32_t SVD = 16u)
{
	fs::create_directories(dir);
	const uint32_t V = 48u, D = 64u, FF = 64u, NH = 2u, NKV = 1u;
	const uint32_t SKH = 2u, SVH = 2u;
	const uint32_t SQKV = 2u * SKH * SKD + SVH * SVD;
	const uint32_t SINN = SVH * SVD;
	std::mt19937 rng(5678u);
	std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
	auto rvec = [&](size_t n) {
		std::vector<float> r(n);
		for (float &x : r)
			x = dist(rng);
		return r;
	};

	JsonValue cfg                  = JsonValue::make_object();
	cfg["model_type"]              = "qwen3_5";
	cfg["vocab_size"]              = static_cast<int64_t>(V);
	cfg["num_hidden_layers"]       = 2;
	cfg["hidden_size"]             = static_cast<int64_t>(D);
	cfg["intermediate_size"]       = static_cast<int64_t>(FF);
	cfg["num_attention_heads"]     = static_cast<int64_t>(NH);
	cfg["num_key_value_heads"]     = static_cast<int64_t>(NKV);
	cfg["head_dim"]                = static_cast<int64_t>(HD);
	cfg["rms_norm_eps"]            = 1e-6;
	cfg["rope_theta"]              = 10000.0;
	cfg["tie_word_embeddings"]     = true;
	cfg["attn_output_gate"]        = true;
	cfg["full_attention_interval"] = 2;
	cfg["linear_conv_kernel_dim"]  = 4;
	cfg["linear_num_key_heads"]    = static_cast<int64_t>(SKH);
	cfg["linear_num_value_heads"]  = static_cast<int64_t>(SVH);
	cfg["linear_key_head_dim"]     = static_cast<int64_t>(SKD);
	cfg["linear_value_head_dim"]   = static_cast<int64_t>(SVD);
	write_text(dir / "config.json", json_stringify(cfg));
	write_tiny_tokenizer(dir, V);

	std::vector<SfT> ts;
	add_bf16(ts, "model.embed_tokens.weight", {V, D}, rvec(V * D));
	add_bf16(ts, "model.norm.weight", {D}, std::vector<float>(D, 0.0f));

	const std::string p0 = "model.layers.0.";
	add_bf16(ts, p0 + "input_layernorm.weight", {D}, std::vector<float>(D, 0.0f));
	add_bf16(ts, p0 + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 0.0f));
	add_bf16(ts, p0 + "linear_attn.in_proj_qkv.weight", {SQKV, D}, rvec(SQKV * D));
	add_bf16(ts, p0 + "linear_attn.in_proj_z.weight", {SINN, D}, rvec(SINN * D));
	add_bf16(ts, p0 + "linear_attn.in_proj_a.weight", {SVH, D}, rvec(SVH * D));
	add_bf16(ts, p0 + "linear_attn.in_proj_b.weight", {SVH, D}, rvec(SVH * D));
	add_bf16(ts, p0 + "linear_attn.out_proj.weight", {D, SINN}, rvec(D * SINN));
	add_bf16(ts, p0 + "linear_attn.conv1d.weight", {SQKV, 4u, 1u}, std::vector<float>(SQKV * 4u, 0.1f));
	add_f32(ts, p0 + "linear_attn.A_log", {SVH}, std::vector<float>(SVH, -1.0f));
	add_bf16(ts, p0 + "linear_attn.dt_bias", {SVH}, std::vector<float>(SVH, 0.05f));
	add_bf16(ts, p0 + "linear_attn.norm.weight", {SVD}, std::vector<float>(SVD, 1.0f));
	add_bf16(ts, p0 + "mlp.gate_proj.weight", {FF, D}, rvec(FF * D));
	add_bf16(ts, p0 + "mlp.up_proj.weight", {FF, D}, rvec(FF * D));
	add_bf16(ts, p0 + "mlp.down_proj.weight", {D, FF}, rvec(D * FF));

	const std::string p1 = "model.layers.1.";
	add_bf16(ts, p1 + "input_layernorm.weight", {D}, std::vector<float>(D, 0.0f));
	add_bf16(ts, p1 + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 0.0f));
	add_bf16(ts, p1 + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 0.0f));
	add_bf16(ts, p1 + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 0.0f));
	add_bf16(ts, p1 + "self_attn.q_proj.weight", {2u * NH * HD, D}, rvec(2u * NH * HD * D));
	add_bf16(ts, p1 + "self_attn.k_proj.weight", {NKV * HD, D}, rvec(NKV * HD * D));
	add_bf16(ts, p1 + "self_attn.v_proj.weight", {NKV * HD, D}, rvec(NKV * HD * D));
	add_bf16(ts, p1 + "self_attn.o_proj.weight", {D, NH * HD}, rvec(D * NH * HD));
	add_bf16(ts, p1 + "mlp.gate_proj.weight", {FF, D}, rvec(FF * D));
	add_bf16(ts, p1 + "mlp.up_proj.weight", {FF, D}, rvec(FF * D));
	add_bf16(ts, p1 + "mlp.down_proj.weight", {D, FF}, rvec(D * FF));
	write_sf(dir / "model.safetensors", ts);
}

int run_forward(ComputeBackend &b, uint32_t n_layers, const int32_t *toks,
		uint32_t n_tokens, uint32_t pos, float *logits_out)
{
	int rc = b.embed_tokens(toks, n_tokens);
	if (rc == 0)
		rc = b.run_layer_range(0u, n_layers, pos, n_tokens);
	if (rc == 0)
		rc = b.final_norm_and_lm_head(n_tokens, /*last_token_only=*/true, logits_out);
	return rc;
}

void test_pure_kv_cpu_to_metal_ssd_roundtrip()
{
	ScopedTempDir td;
	const fs::path model_dir = td.path / "qwen3_pure";
	create_tiny_pure_qwen3(model_dir);

	std::unique_ptr<ModelStore> store;
	std::string err;
	assert(open_model_store(model_dir.string(), store, &err) == 0);
	ModelConfig cfg{};
	assert(store->parse_model_config(cfg, &err) == 0);

	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	assert(cpu && mtl);
	assert(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
	assert(mtl->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
	assert(cpu->is_portable_pure_kv());
	assert(mtl->is_portable_pure_kv());

	const KvPoolConfig kv_cfg{64u, 1u, 64u, KvCacheType::F16, KvCacheType::F16};
	assert(cpu->alloc_state_paged(kv_cfg) == 0);
	assert(mtl->alloc_state_paged(kv_cfg) == 0);

	const std::vector<int32_t> prefix = {1, 2, 3, 4, 5, 6, 7, 8};
	const int32_t next_tok = 9;
	std::vector<float> cpu_logits(cfg.vocab_size, 0.0f);
	assert(run_forward(*cpu, cfg.n_layers, prefix.data(), static_cast<uint32_t>(prefix.size()),
			   0u, cpu_logits.data()) == 0);

	StateSnapshot cpu_snap;
	assert(cpu->capture_state_snapshot_slot(0u, static_cast<uint32_t>(prefix.size()), 0u, cpu_snap) == 0);
	StateSnapshotHeader hdr{};
	std::memcpy(&hdr, cpu_snap.payload.data(), sizeof(hdr));
	assert(hdr.magic == kSnapMagicCpu);

	/* Persist CSNP snapshot to SSD via PrefixCache #1 */
	PrefixCacheConfig pcfg;
	pcfg.max_slots             = 4u;
	pcfg.max_bytes             = 64ull * 1024ull * 1024ull;
	pcfg.history_spacing       = 0u;
	pcfg.disk.dir              = (td.path / "cpx").string();
	pcfg.disk.namespace_hash   = sha256_prefix16("portable-qwen3", 14u);
	pcfg.disk.portable_pure_kv = true;
	pcfg.disk.max_disk_bytes   = 64ull * 1024ull * 1024ull;
	{
		PrefixCache pc1(pcfg);
		pc1.insert(prefix, cpu_snap, StateSnapshot{});
		assert(pc1.flush_to_disk(5000u) == 1u);
	}

	/* Reference Metal full prefill [1..9] */
	std::vector<int32_t> full_seq = prefix;
	full_seq.push_back(next_tok);
	std::vector<float> ref_metal_logits(cfg.vocab_size, 0.0f);
	assert(run_forward(*mtl, cfg.n_layers, full_seq.data(), static_cast<uint32_t>(full_seq.size()),
			   0u, ref_metal_logits.data()) == 0);

	/* Reopen SSD cache in PrefixCache #2 and restore CSNP onto MetalBackend (full 8 tokens) */
	mtl->reset_state();
	PrefixCache pc2(pcfg);
	uint32_t matched = 0u;
	auto hit = pc2.find_best_match(full_seq, /*is_hybrid=*/false, matched);
	assert(hit != nullptr && matched == 8u);
	assert(pc2.stats().disk_hits == 0u);
	assert(mtl->restore_state_snapshot_slot(0u, hit->primary_snap, matched, 0u) == 0);
	pc2.record_hit(hit, matched);
	assert(pc2.stats().disk_hits == 1u);

	std::vector<float> restored_logits(cfg.vocab_size, 0.0f);
	assert(run_forward(*mtl, cfg.n_layers, &next_tok, 1u, matched, restored_logits.data()) == 0);

	float max_diff = 0.0f;
	for (size_t i = 0u; i < cfg.vocab_size; ++i)
		max_diff = std::max(max_diff, std::fabs(ref_metal_logits[i] - restored_logits[i]));
	std::printf("  pure-KV CPU->SSD->Metal full restore max_diff=%.6f\n", max_diff);
	assert(max_diff < 1e-2f);

	/* Partial prefix restore (5 of 8 tokens) from CPU .cpx onto MetalBackend */
	const std::vector<int32_t> partial_seq = {1, 2, 3, 4, 5, 11};
	mtl->reset_state();
	std::vector<float> ref_partial_logits(cfg.vocab_size, 0.0f);
	assert(run_forward(*mtl, cfg.n_layers, partial_seq.data(), static_cast<uint32_t>(partial_seq.size()),
			   0u, ref_partial_logits.data()) == 0);

	mtl->reset_state();
	uint32_t pmatched = 0u;
	auto phit = pc2.find_best_match(partial_seq, /*is_hybrid=*/false, pmatched);
	assert(phit != nullptr && pmatched == 5u);
	assert(mtl->restore_state_snapshot_slot(0u, phit->primary_snap, pmatched, 0u) == 0);
	const int32_t pnext = 11;
	std::vector<float> restored_partial(cfg.vocab_size, 0.0f);
	assert(run_forward(*mtl, cfg.n_layers, &pnext, 1u, pmatched, restored_partial.data()) == 0);

	float partial_diff = 0.0f;
	for (size_t i = 0u; i < cfg.vocab_size; ++i)
		partial_diff = std::max(partial_diff, std::fabs(ref_partial_logits[i] - restored_partial[i]));
	std::printf("  pure-KV CPU->SSD->Metal partial restore max_diff=%.6f\n", partial_diff);
	assert(partial_diff < 1e-2f);
}

void test_hybrid_cross_backend_rejected()
{
	ScopedTempDir td;
	const fs::path model_dir = td.path / "qwen35_hybrid";
	create_tiny_hybrid_qwen35(model_dir);

	std::unique_ptr<ModelStore> store;
	std::string err;
	assert(open_model_store(model_dir.string(), store, &err) == 0);
	ModelConfig cfg{};
	assert(store->parse_model_config(cfg, &err) == 0);

	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	assert(cpu && mtl);
	assert(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
	assert(mtl->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
	assert(!cpu->is_portable_pure_kv());
	assert(!mtl->is_portable_pure_kv());

	const KvPoolConfig kv_cfg{64u, 1u, 64u, KvCacheType::F16, KvCacheType::F16};
	assert(cpu->alloc_state_paged(kv_cfg) == 0);
	assert(mtl->alloc_state_paged(kv_cfg) == 0);

	const std::vector<int32_t> prefix = {1, 2, 3, 4};
	std::vector<float> logits(cfg.vocab_size, 0.0f);
	assert(run_forward(*cpu, cfg.n_layers, prefix.data(), static_cast<uint32_t>(prefix.size()),
			   0u, logits.data()) == 0);

	StateSnapshot cpu_snap;
	assert(cpu->capture_state_snapshot_slot(0u, static_cast<uint32_t>(prefix.size()), 0u, cpu_snap) == 0);

	/* Hybrid recurrent snapshot from CPU MUST be rejected by Metal */
	assert(mtl->restore_state_snapshot_slot(0u, cpu_snap, static_cast<uint32_t>(prefix.size()), 0u) == -EINVAL);
}

void test_gqa_kv_types_parity()
{
	ScopedTempDir td;
	const fs::path model_dir = td.path / "qwen3_hd64";
	create_tiny_pure_qwen3(model_dir, 64u); /* HD=64 enables FlashAttention prefill */

	std::unique_ptr<ModelStore> store;
	std::string err;
	assert(open_model_store(model_dir.string(), store, &err) == 0);
	ModelConfig cfg{};
	assert(store->parse_model_config(cfg, &err) == 0);

	struct Combo {
		const char *name;
		KvCacheType k, v;
		float       tol_scalar;
		float       tol_auto;
	};
	const Combo combos[] = {
		{"f16",        KvCacheType::F16,     KvCacheType::F16,     1e-2f, 2e-2f},
		{"bf16",       KvCacheType::BF16,    KvCacheType::BF16,    1e-2f, 2e-2f},
		{"f8_e4m3",    KvCacheType::F8_E4M3, KvCacheType::F8_E4M3, 2e-2f, 4e-2f},
		{"q8_0",       KvCacheType::Q8_0,    KvCacheType::Q8_0,    2e-2f, 4e-2f},
		{"q4_0",       KvCacheType::Q4_0,    KvCacheType::Q4_0,    8e-2f, 1e-1f},
		{"tq4",        KvCacheType::TQ4,     KvCacheType::TQ4,     5e-2f, 8e-2f},
		{"tq3",        KvCacheType::TQ3,     KvCacheType::TQ3,     8e-2f, 1.2e-1f},
		{"q8_0/tq4",   KvCacheType::Q8_0,    KvCacheType::TQ4,     5e-2f, 8e-2f},
		{"f8_e4m3/tq3",KvCacheType::F8_E4M3, KvCacheType::TQ3,     8e-2f, 1.2e-1f},
		{"bf16/tq4",   KvCacheType::BF16,    KvCacheType::TQ4,     5e-2f, 8e-2f},
	};

	std::vector<int32_t> prefill(36u);
	for (size_t i = 0u; i < prefill.size(); ++i)
		prefill[i] = static_cast<int32_t>((i * 7u + 3u) % 48u);
	const std::vector<int32_t> dec = {5, 19, 31, 12};

	for (const Combo &c : combos) {
		auto cpu = create_cpu_backend();
		auto mtl_s = create_metal_backend(nullptr);
		auto mtl_a = create_metal_backend(nullptr);
		assert(cpu && mtl_s && mtl_a);
		assert(mtl_s->set_matmul_path(MatmulPath::Scalar) == 0);
		assert(mtl_a->set_matmul_path(MatmulPath::Auto) == 0);
		assert(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
		assert(mtl_s->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
		assert(mtl_a->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);

		const KvPoolConfig kv_cfg{64u, 1u, 64u, c.k, c.v};
		assert(cpu->alloc_state_paged(kv_cfg) == 0);
		assert(mtl_s->alloc_state_paged(kv_cfg) == 0);
		assert(mtl_a->alloc_state_paged(kv_cfg) == 0);

		std::vector<float> lc(cfg.vocab_size), ls(cfg.vocab_size), la(cfg.vocab_size);
		assert(run_forward(*cpu,   cfg.n_layers, prefill.data(), static_cast<uint32_t>(prefill.size()), 0u, lc.data()) == 0);
		assert(run_forward(*mtl_s, cfg.n_layers, prefill.data(), static_cast<uint32_t>(prefill.size()), 0u, ls.data()) == 0);
		assert(run_forward(*mtl_a, cfg.n_layers, prefill.data(), static_cast<uint32_t>(prefill.size()), 0u, la.data()) == 0);

		uint32_t pos = static_cast<uint32_t>(prefill.size());
		for (int32_t tok : dec) {
			assert(run_forward(*cpu,   cfg.n_layers, &tok, 1u, pos, lc.data()) == 0);
			assert(run_forward(*mtl_s, cfg.n_layers, &tok, 1u, pos, ls.data()) == 0);
			assert(run_forward(*mtl_a, cfg.n_layers, &tok, 1u, pos, la.data()) == 0);
			pos++;
		}

		float diff_s = 0.0f, diff_a = 0.0f;
		for (size_t i = 0u; i < cfg.vocab_size; ++i) {
			assert(std::isfinite(ls[i]) && std::isfinite(la[i]));
			diff_s = std::max(diff_s, std::fabs(lc[i] - ls[i]));
			diff_a = std::max(diff_a, std::fabs(lc[i] - la[i]));
		}
		std::printf("  GQA prefill+decode %-11s scalar_diff=%.5f auto_diff=%.5f\n",
			    c.name, diff_s, diff_a);
		assert(diff_s < c.tol_scalar);
		assert(diff_a < c.tol_auto);

		/* Verify CPU -> Metal StateSnapshot portability for pure-KV formats. */
		StateSnapshot snap;
		assert(cpu->capture_state_snapshot_slot(0u, pos, 0u, snap) == 0);
		mtl_s->reset_state();
		assert(mtl_s->restore_state_snapshot_slot(0u, snap, pos, 0u) == 0);
		const int32_t next_tok = 41;
		std::vector<float> lc2(cfg.vocab_size), ls2(cfg.vocab_size);
		assert(run_forward(*cpu,   cfg.n_layers, &next_tok, 1u, pos, lc2.data()) == 0);
		assert(run_forward(*mtl_s, cfg.n_layers, &next_tok, 1u, pos, ls2.data()) == 0);
		float snap_diff = 0.0f;
		for (size_t i = 0u; i < cfg.vocab_size; ++i)
			snap_diff = std::max(snap_diff, std::fabs(lc2[i] - ls2[i]));
		assert(snap_diff < c.tol_scalar);
	}

	/* Split-K decode path (seq_len >= 512) for new KV formats including rotated TQ4/TQ3. */
	const Combo splitk_combos[] = {
		{"bf16",    KvCacheType::BF16,    KvCacheType::BF16,    1e-2f, 2e-2f},
		{"f8_e4m3", KvCacheType::F8_E4M3, KvCacheType::F8_E4M3, 3e-2f, 5e-2f},
		{"tq4",     KvCacheType::TQ4,     KvCacheType::TQ4,     6e-2f, 1e-1f},
		{"tq3",     KvCacheType::TQ3,     KvCacheType::TQ3,     1e-1f, 1.4e-1f},
	};
	std::vector<int32_t> long_seq(520u);
	for (size_t i = 0u; i < long_seq.size(); ++i)
		long_seq[i] = static_cast<int32_t>((i * 13u + 5u) % 48u);
	for (const Combo &c : splitk_combos) {
		auto cpu = create_cpu_backend();
		auto mtl = create_metal_backend(nullptr);
		assert(cpu && mtl);
		assert(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
		assert(mtl->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
		const KvPoolConfig kv_cfg{560u, 1u, 560u, c.k, c.v};
		assert(cpu->alloc_state_paged(kv_cfg) == 0);
		assert(mtl->alloc_state_paged(kv_cfg) == 0);
		std::vector<float> lc(cfg.vocab_size), lm(cfg.vocab_size);
		assert(run_forward(*cpu, cfg.n_layers, long_seq.data(), static_cast<uint32_t>(long_seq.size()), 0u, lc.data()) == 0);
		assert(run_forward(*mtl, cfg.n_layers, long_seq.data(), static_cast<uint32_t>(long_seq.size()), 0u, lm.data()) == 0);
		const int32_t dtok = 17;
		assert(run_forward(*cpu, cfg.n_layers, &dtok, 1u, static_cast<uint32_t>(long_seq.size()), lc.data()) == 0);
		assert(run_forward(*mtl, cfg.n_layers, &dtok, 1u, static_cast<uint32_t>(long_seq.size()), lm.data()) == 0);
		float diff = 0.0f;
		for (size_t i = 0u; i < cfg.vocab_size; ++i) {
			assert(std::isfinite(lm[i]));
			diff = std::max(diff, std::fabs(lc[i] - lm[i]));
		}
		std::printf("  GQA Split-K %-11s max_diff=%.5f\n", c.name, diff);
		assert(diff < c.tol_auto);
	}
}

void test_gdn_live_bf16_and_cached_q8_parity()
{
	ScopedTempDir td;
	const fs::path model_dir = td.path / "qwen35_bf16_state";
	create_tiny_hybrid_qwen35(model_dir, 64u, 64u, 64u); /* SKD=64 enables chunked DeltaNet prefill */

	std::unique_ptr<ModelStore> store;
	std::string err;
	assert(open_model_store(model_dir.string(), store, &err) == 0);
	ModelConfig cfg{};
	assert(store->parse_model_config(cfg, &err) == 0);

	auto cpu   = create_cpu_backend();
	auto mtl_s = create_metal_backend(nullptr);
	auto mtl_a = create_metal_backend(nullptr);
	assert(cpu && mtl_s && mtl_a);
	assert(mtl_s->set_matmul_path(MatmulPath::Scalar) == 0);
	assert(mtl_a->set_matmul_path(MatmulPath::Auto) == 0);
	assert(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
	assert(mtl_s->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
	assert(mtl_a->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);

	const KvPoolConfig kv_cfg{128u, 2u, 128u, KvCacheType::TQ4, KvCacheType::TQ3,
				  RecurrentStateFormat::Bf16, RecurrentStateFormat::Q8_0};
	assert(cpu->alloc_state_paged(kv_cfg) == 0);
	assert(mtl_s->alloc_state_paged(kv_cfg) == 0);
	assert(mtl_a->alloc_state_paged(kv_cfg) == 0);

	/* 1. Chunked DeltaNet prefill (n=36) + single-step decode parity against CPU BF16 state. */
	std::vector<int32_t> prompt(36u);
	for (size_t i = 0u; i < prompt.size(); ++i)
		prompt[i] = static_cast<int32_t>((i * 5u + 1u) % 48u);
	std::vector<float> lc(cfg.vocab_size), ls(cfg.vocab_size), la(cfg.vocab_size);
	assert(run_forward(*cpu,   cfg.n_layers, prompt.data(), static_cast<uint32_t>(prompt.size()), 0u, lc.data()) == 0);
	assert(run_forward(*mtl_s, cfg.n_layers, prompt.data(), static_cast<uint32_t>(prompt.size()), 0u, ls.data()) == 0);
	assert(run_forward(*mtl_a, cfg.n_layers, prompt.data(), static_cast<uint32_t>(prompt.size()), 0u, la.data()) == 0);

	uint32_t pos = static_cast<uint32_t>(prompt.size());
	const std::vector<int32_t> dec = {9, 17, 25, 33};
	for (int32_t tok : dec) {
		assert(run_forward(*cpu,   cfg.n_layers, &tok, 1u, pos, lc.data()) == 0);
		assert(run_forward(*mtl_s, cfg.n_layers, &tok, 1u, pos, ls.data()) == 0);
		assert(run_forward(*mtl_a, cfg.n_layers, &tok, 1u, pos, la.data()) == 0);
		pos++;
	}

	float diff_s = 0.0f, diff_a = 0.0f;
	for (size_t i = 0u; i < cfg.vocab_size; ++i) {
		assert(std::isfinite(ls[i]) && std::isfinite(la[i]));
		diff_s = std::max(diff_s, std::fabs(lc[i] - ls[i]));
		diff_a = std::max(diff_a, std::fabs(lc[i] - la[i]));
	}
	std::printf("  GDN live=bf16 KV=tq4/tq3 scalar_diff=%.5f auto_diff=%.5f\n", diff_s, diff_a);
	assert(diff_s < 8e-2f);
	assert(diff_a < 1.2e-1f);

	/* 2. Speculative history ring + rollback under live BF16 state on Metal. */
	assert(mtl_s->snapshot_recurrent_state() == 0);
	assert(mtl_s->set_recurrent_history_mode(true, 6u) == 0);
	const std::vector<int32_t> draft = {2, 11, 23};
	std::vector<float> ld(cfg.vocab_size);
	assert(run_forward(*mtl_s, cfg.n_layers, draft.data(), static_cast<uint32_t>(draft.size()), pos, ld.data()) == 0);
	assert(mtl_s->commit_recurrent_slot(0u) == 0); /* keep token 0 of draft */
	assert(mtl_s->set_recurrent_history_mode(false, 0u) == 0);
	const int32_t cont = 14;
	std::vector<float> l_hist(cfg.vocab_size);
	assert(run_forward(*mtl_s, cfg.n_layers, &cont, 1u, pos + 1u, l_hist.data()) == 0);

	/* Roll back to pre-draft snapshot and replay [draft[0], cont] directly. */
	assert(mtl_s->rollback_recurrent_state() == 0);
	assert(run_forward(*mtl_s, cfg.n_layers, &draft[0], 1u, pos, ld.data()) == 0);
	std::vector<float> l_rep(cfg.vocab_size);
	assert(run_forward(*mtl_s, cfg.n_layers, &cont, 1u, pos + 1u, l_rep.data()) == 0);
	float hist_diff = 0.0f;
	for (size_t i = 0u; i < cfg.vocab_size; ++i)
		hist_diff = std::max(hist_diff, std::fabs(l_hist[i] - l_rep[i]));
	std::printf("  GDN live=bf16 history commit vs rollback+replay diff=%.6f\n", hist_diff);
	assert(hist_diff < 1e-5f);

	/* 3. Capture v3 Q8_0 snapshot on Metal slot 0, restore onto Metal slot 1, and verify continuation. */
	StateSnapshot snap;
	assert(mtl_s->capture_state_snapshot_slot(0u, pos + 2u, 0u, snap) == 0);
	StateSnapshotHeader hdr{};
	std::memcpy(&hdr, snap.payload.data(), sizeof(hdr));
	assert(hdr.version == 3u && hdr.magic == kSnapMagicMetal);
	assert(mtl_s->restore_state_snapshot_slot(1u, snap, pos + 2u, 0u) == 0);

	const int32_t after = 7;
	std::vector<float> l0(cfg.vocab_size), l1(cfg.vocab_size);
	assert(mtl_s->embed_tokens(&after, 1u) == 0);
	assert(mtl_s->run_layer_range_slot(0u, cfg.n_layers, 0u, pos + 2u, 1u) == 0);
	assert(mtl_s->final_norm_and_lm_head(1u, true, l0.data()) == 0);
	assert(mtl_s->embed_tokens(&after, 1u) == 0);
	assert(mtl_s->run_layer_range_slot(0u, cfg.n_layers, 1u, pos + 2u, 1u) == 0);
	assert(mtl_s->final_norm_and_lm_head(1u, true, l1.data()) == 0);
	float q8_snap_diff = 0.0f;
	for (size_t i = 0u; i < cfg.vocab_size; ++i)
		q8_snap_diff = std::max(q8_snap_diff, std::fabs(l0[i] - l1[i]));
	std::printf("  GDN live=bf16 cached=q8_0 snapshot restore diff=%.5f\n", q8_snap_diff);
	assert(q8_snap_diff < 2e-2f);
}

} /* namespace */

int main()
{
	test_pure_kv_cpu_to_metal_ssd_roundtrip();
	test_hybrid_cross_backend_rejected();
	test_gqa_kv_types_parity();
	test_gdn_live_bf16_and_cached_q8_parity();
	std::printf("PASS: test_prefix_cache_metal\n");
	return 0;
}
