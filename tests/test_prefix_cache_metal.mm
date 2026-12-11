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
#include "backend.h"
#include "json.h"
#include "model_store.h"
#include "prefix_cache.h"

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

void create_tiny_pure_qwen3(const fs::path &dir)
{
	fs::create_directories(dir);
	const uint32_t V = 48u, D = 64u, FF = 64u, NH = 2u, NKV = 1u, HD = 32u;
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

void create_tiny_hybrid_qwen35(const fs::path &dir)
{
	fs::create_directories(dir);
	const uint32_t V = 48u, D = 64u, FF = 64u, NH = 2u, NKV = 1u, HD = 32u;
	const uint32_t SKH = 2u, SVH = 2u, SKD = 16u, SVD = 16u;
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

} /* namespace */

int main()
{
	test_pure_kv_cpu_to_metal_ssd_roundtrip();
	test_hybrid_cross_backend_rejected();
	std::printf("PASS: test_prefix_cache_metal\n");
	return 0;
}
