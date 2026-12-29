/*
 * Cinder: tests/test_engine_lora.cpp
 *
 * Unit and CPU end-to-end tests for canonical LoRA adapter loading (HF PEFT,
 * MLX-LM, GGUF LoRA), CLI spec parsing, fused-projection target resolution,
 * fingerprinting, and CpuRefBackend runtime LoRA equivalence (single, stacked,
 * hot-swap, unload, and quantized base weights).
 */

#include "backend/common/backend.h"
#include "quant/ggml_dequant.h"
#include "base/json.h"
#include "formats/lora.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "fit/quant_isq.h"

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
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;

namespace
{

int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
			g_fails++;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

struct TempDir {
	fs::path path;
	explicit TempDir(const char *tag)
	{
		char tmpl[128];
		std::snprintf(tmpl, sizeof(tmpl), "/tmp/cinder_lora_%s_%d_XXXXXX", tag,
		              static_cast<int>(::getpid()));
		char *d = ::mkdtemp(tmpl);
		if (d)
			path = d;
	}
	~TempDir()
	{
		if (!path.empty()) {
			std::error_code ec;
			fs::remove_all(path, ec);
		}
	}
};

void write_text(const fs::path &p, const std::string &s)
{
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

struct SfTensor {
	std::string name;
	std::string dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> bytes;
};

void add_f32_st(std::vector<SfTensor> &list, const std::string &name, std::vector<uint64_t> shape,
                const std::vector<float> &vals)
{
	SfTensor t;
	t.name = name;
	t.dtype = "F32";
	t.shape = std::move(shape);
	t.bytes.resize(vals.size() * 4u);
	std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
	list.push_back(std::move(t));
}

void write_safetensors_file(const fs::path &p, const std::vector<SfTensor> &tensors)
{
	JsonValue hdr = JsonValue::make_object();
	uint64_t off = 0u;
	for (const SfTensor &t : tensors) {
		JsonValue entry = JsonValue::make_object();
		entry["dtype"] = t.dtype;
		JsonValue sh = JsonValue::make_array();
		for (uint64_t d : t.shape)
			sh.push_back(JsonValue(static_cast<int64_t>(d)));
		entry["shape"] = std::move(sh);
		JsonValue offs = JsonValue::make_array();
		offs.push_back(JsonValue(static_cast<int64_t>(off)));
		offs.push_back(JsonValue(static_cast<int64_t>(off + t.bytes.size())));
		entry["data_offsets"] = std::move(offs);
		hdr[t.name] = std::move(entry);
		off += t.bytes.size();
	}
	std::string hdr_str = json_stringify(hdr);
	while ((hdr_str.size() % 8u) != 0u)
		hdr_str.push_back(' ');
	const uint64_t hdr_len = hdr_str.size();
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(reinterpret_cast<const char *>(&hdr_len), 8);
	f.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
	for (const SfTensor &t : tensors)
		f.write(reinterpret_cast<const char *>(t.bytes.data()),
		        static_cast<std::streamsize>(t.bytes.size()));
}

/* Minimal valid GGUF v3 LoRA writer for testing GGUF LoRA loading. */
struct GgufTestTensor {
	std::string name;
	uint64_t ne0 = 0u;
	uint64_t ne1 = 0u;
	std::vector<float> data; /* row-major [ne1, ne0] */
};

void write_gguf_lora_file(const fs::path &p, float alpha,
                          const std::vector<GgufTestTensor> &tensors)
{
	std::vector<uint8_t> buf;
	auto put_raw = [&](const void *src, size_t n) {
		const auto *b = static_cast<const uint8_t *>(src);
		buf.insert(buf.end(), b, b + n);
	};
	auto put_u32 = [&](uint32_t v) { put_raw(&v, 4u); };
	auto put_u64 = [&](uint64_t v) { put_raw(&v, 8u); };
	auto put_f32 = [&](float v) { put_raw(&v, 4u); };
	auto put_str = [&](const std::string &s) {
		put_u64(s.size());
		put_raw(s.data(), s.size());
	};
	auto put_kv_str = [&](const std::string &k, const std::string &v) {
		put_str(k);
		put_u32(8u); /* GGUF_TYPE_STRING */
		put_str(v);
	};
	auto put_kv_f32 = [&](const std::string &k, float v) {
		put_str(k);
		put_u32(6u); /* GGUF_TYPE_FLOAT32 */
		put_f32(v);
	};

	put_raw("GGUF", 4u);
	put_u32(3u); /* version 3 */
	put_u64(tensors.size());
	put_u64(3u); /* 3 KV entries */
	put_kv_str("general.type", "adapter");
	put_kv_str("adapter.type", "lora");
	put_kv_f32("adapter.lora.alpha", alpha);

	uint64_t rel_off = 0u;
	for (const GgufTestTensor &t : tensors) {
		put_str(t.name);
		put_u32(2u); /* ndims */
		put_u64(t.ne0);
		put_u64(t.ne1);
		put_u32(0u); /* GGML_TYPE_F32 */
		put_u64(rel_off);
		const uint64_t nb = t.data.size() * 4u;
		rel_off += (nb + 31ull) & ~31ull;
	}
	while ((buf.size() % 32u) != 0u)
		buf.push_back(0u);
	for (const GgufTestTensor &t : tensors) {
		put_raw(t.data.data(), t.data.size() * 4u);
		while ((buf.size() % 32u) != 0u)
			buf.push_back(0u);
	}
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(reinterpret_cast<const char *>(buf.data()),
	        static_cast<std::streamsize>(buf.size()));
}

std::vector<float> transpose_2d(const std::vector<float> &m, uint32_t R, uint32_t C)
{
	std::vector<float> out(m.size());
	for (uint32_t r = 0u; r < R; r++)
		for (uint32_t c = 0u; c < C; c++)
			out[static_cast<size_t>(c) * R + r] = m[static_cast<size_t>(r) * C + c];
	return out;
}

void test_spec_parsing_and_fused_binding()
{
	LoraSpec sp{};
	std::string err;

	CHECK(parse_lora_spec("/tmp/my_lora", sp, &err), "unnamed path");
	CHECK(sp.name.empty() && sp.path == "/tmp/my_lora" && sp.scale == 1.0f && sp.default_active,
	      "unnamed defaults");

	CHECK(parse_lora_spec("/tmp/my_lora:0.75", sp, &err), "unnamed path with scale");
	CHECK(sp.name.empty() && sp.path == "/tmp/my_lora" && std::fabs(sp.scale - 0.75f) < 1e-6f &&
	              sp.default_active,
	      "unnamed scale parsed");

	CHECK(parse_lora_spec("coder=/tmp/code_lora:1.25", sp, &err), "named path with scale");
	CHECK(sp.name == "coder" && sp.path == "/tmp/code_lora" &&
	              std::fabs(sp.scale - 1.25f) < 1e-6f && !sp.default_active,
	      "named spec parsed");

	CHECK(!parse_lora_spec("", sp, &err), "reject empty spec");
	CHECK(!parse_lora_spec("-bad=/tmp/x", sp, &err), "reject leading dash name");
	CHECK(!parse_lora_spec("bad name=/tmp/x", sp, &err), "reject space in name");

	/* Canonical slot keys & fused QKV / gate_up offset resolution */
	CHECK(lora_slot_key_from_canonical("blk.3.attn_q.weight") ==
	              (LoraSlotKey{3, LoraTarget::AttnQ}),
	      "attn_q slot key");
	CHECK(lora_slot_key_from_canonical("output.weight") ==
	              (LoraSlotKey{-1, LoraTarget::LmHead}),
	      "lm_head slot key");
	CHECK(!lora_slot_key_from_canonical("blk.0.attn_norm.weight").valid(),
	      "norm not a LoRA target");

	ModelConfig cfg{};
	cfg.n_layers = 4u;
	cfg.n_heads = 4u;
	cfg.n_kv_heads = 2u;
	cfg.head_dim = 16u;
	cfg.d_model = 64u;
	cfg.d_ff = 128u;

	LoraTensor t_k{};
	t_k.key = {1, LoraTarget::AttnK};
	t_k.in_dim = 64u;
	t_k.out_dim = 32u;
	t_k.rank = 4u;
	ResolvedLoraTarget res{};
	CHECK(resolve_lora_target_for_model(t_k, cfg, true, false, res, &err),
	      "resolve split K into fused QKV");
	CHECK(res.base_key == (LoraSlotKey{1, LoraTarget::AttnQkv}) && res.out_offset == 64u &&
	              res.out_dim == 32u,
	      "fused QKV K offset == q_dim");

	LoraTensor t_up{};
	t_up.key = {2, LoraTarget::FfnUp};
	t_up.in_dim = 64u;
	t_up.out_dim = 128u;
	t_up.rank = 4u;
	CHECK(resolve_lora_target_for_model(t_up, cfg, false, true, res, &err),
	      "resolve split Up into fused gate_up");
	CHECK(res.base_key == (LoraSlotKey{2, LoraTarget::FfnGateUp}) && res.out_offset == 128u &&
	              res.out_dim == 128u,
	      "fused gate_up Up offset == d_ff");

	cfg.ssm_qkv_dim = 96u;
	cfg.ssm_inner_dim = 48u;
	LoraTensor t_lin_qkv{};
	t_lin_qkv.key = {3, LoraTarget::AttnQkv};
	t_lin_qkv.in_dim = 64u;
	t_lin_qkv.out_dim = 96u;
	t_lin_qkv.rank = 4u;
	CHECK(resolve_lora_target_for_model(t_lin_qkv, cfg, false, false, res, &err, true),
	      "resolve split LinearAttention AttnQkv into fused attn_qkvz");
	CHECK(res.base_key == (LoraSlotKey{3, LoraTarget::AttnQkv}) && res.out_offset == 0u &&
	              res.out_dim == 96u,
	      "fused attn_qkvz AttnQkv offset == 0");

	LoraTensor t_lin_gate{};
	t_lin_gate.key = {3, LoraTarget::AttnGate};
	t_lin_gate.in_dim = 64u;
	t_lin_gate.out_dim = 48u;
	t_lin_gate.rank = 4u;
	CHECK(resolve_lora_target_for_model(t_lin_gate, cfg, false, false, res, &err, true),
	      "resolve split LinearAttention AttnGate into fused attn_qkvz");
	CHECK(res.base_key == (LoraSlotKey{3, LoraTarget::AttnQkv}) && res.out_offset == 96u &&
	              res.out_dim == 48u,
	      "fused attn_qkvz AttnGate offset == ssm_qkv_dim");

	LoraTensor t_bad_qkv = t_lin_qkv;
	t_bad_qkv.out_dim = 64u;
	err.clear();
	CHECK(!resolve_lora_target_for_model(t_bad_qkv, cfg, false, false, res, &err, true) &&
	              !err.empty(),
	      "mismatched AttnQkv out_dim against fused attn_qkvz must fail");

	LoraTensor t_bad_gate = t_lin_gate;
	t_bad_gate.out_dim = 32u;
	err.clear();
	CHECK(!resolve_lora_target_for_model(t_bad_gate, cfg, false, false, res, &err, true) &&
	              !err.empty(),
	      "mismatched AttnGate out_dim against fused attn_qkvz must fail");

	std::printf("[PASS] lora_spec_parsing_and_fused_binding\n");
}

void test_three_format_loaders_equivalence()
{
	/* Same logical LoRA weights encoded as HF PEFT, MLX-LM, and GGUF LoRA must yield identical canonical tensors. */
	const uint32_t D = 32u, R = 4u, QOUT = 32u;
	std::mt19937 rng(4242u);
	std::normal_distribution<float> dist(0.0f, 0.1f);
	std::vector<float> A(R * D), B(QOUT * R);
	for (float &v : A)
		v = f16_to_f32(f32_to_f16(dist(rng)));
	for (float &v : B)
		v = f16_to_f32(f32_to_f16(dist(rng)));

	ModelConfig cfg{};
	cfg.arch = ArchKind::Qwen3;
	cfg.n_layers = 2u;
	cfg.d_model = D;

	/* 1. HF PEFT (alpha=8, r=4 -> base_scale=2.0) */
	TempDir peft_dir("peft");
	write_text(peft_dir.path / "adapter_config.json",
	           R"({"peft_type":"LORA","r":4,"lora_alpha":8,"use_rslora":false})");
	std::vector<SfTensor> peft_ts;
	add_f32_st(peft_ts, "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
	           {R, D}, A);
	add_f32_st(peft_ts, "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
	           {QOUT, R}, B);
	write_safetensors_file(peft_dir.path / "adapter_model.safetensors", peft_ts);

	/* 2. MLX-LM (scale=2.0, transposed lora_a [D, R] and lora_b [R, QOUT]) */
	TempDir mlx_dir("mlx");
	write_text(mlx_dir.path / "adapter_config.json",
	           R"({"lora_parameters":{"rank":4,"scale":2.0}})");
	std::vector<SfTensor> mlx_ts;
	add_f32_st(mlx_ts, "model.layers.0.self_attn.q_proj.lora_a", {D, R}, transpose_2d(A, R, D));
	add_f32_st(mlx_ts, "model.layers.0.self_attn.q_proj.lora_b", {R, QOUT},
	           transpose_2d(B, QOUT, R));
	write_safetensors_file(mlx_dir.path / "adapters.safetensors", mlx_ts);

	/* 3. GGUF LoRA (alpha=8 -> scale=8/4=2.0; GGML dims ne0=D,ne1=R and ne0=R,ne1=QOUT) */
	TempDir gguf_dir("gguf");
	const fs::path gguf_path = gguf_dir.path / "adapter.gguf";
	write_gguf_lora_file(gguf_path, 8.0f,
	                     {{"blk.0.attn_q.weight.lora_a", D, R, A},
	                      {"blk.0.attn_q.weight.lora_b", R, QOUT, B}});

	LoraAdapter ad_peft, ad_mlx, ad_gguf;
	std::string err;
	CHECK(load_lora_adapter(peft_dir.path.string(), &cfg, ad_peft, &err) == 0, err.c_str());
	CHECK(load_lora_adapter(mlx_dir.path.string(), &cfg, ad_mlx, &err) == 0, err.c_str());
	CHECK(load_lora_adapter(gguf_path.string(), &cfg, ad_gguf, &err) == 0, err.c_str());

	CHECK(ad_peft.format == LoraFormat::HfPeft && ad_mlx.format == LoraFormat::MlxLm &&
	              ad_gguf.format == LoraFormat::GgufLora,
	      "formats detected cleanly");
	CHECK(ad_peft.tensors.size() == 1u && ad_mlx.tensors.size() == 1u &&
	              ad_gguf.tensors.size() == 1u,
	      "all 3 adapters have 1 tensor");

	const LoraTensor &tp = ad_peft.tensors[0];
	const LoraTensor &tm = ad_mlx.tensors[0];
	const LoraTensor &tg = ad_gguf.tensors[0];
	CHECK(tp.key == tm.key && tp.key == tg.key, "identical LoraSlotKey across all 3 formats");
	CHECK(tp.a_f16 == tm.a_f16 && tp.a_f16 == tg.a_f16,
	      "identical FP16 A across all 3 formats");
	CHECK(tp.b_f16 == tm.b_f16 && tp.b_f16 == tg.b_f16,
	      "identical FP16 B across all 3 formats");
	CHECK(std::fabs(tp.base_scale - 2.0f) < 1e-6f && std::fabs(tm.base_scale - 2.0f) < 1e-6f &&
	              std::fabs(tg.base_scale - 2.0f) < 1e-6f,
	      "identical base_scale across all 3 formats");

	/* rsLoRA + rank_pattern + alpha_pattern test */
	TempDir rs_dir("rslora");
	write_text(
		rs_dir.path / "adapter_config.json",
		R"({"peft_type":"LORA","r":8,"lora_alpha":16,"use_rslora":true,"rank_pattern":{"q_proj":4},"alpha_pattern":{"q_proj":6}})");
	write_safetensors_file(rs_dir.path / "adapter_model.safetensors", peft_ts);
	LoraAdapter ad_rs;
	CHECK(load_lora_adapter(rs_dir.path.string(), &cfg, ad_rs, &err) == 0, err.c_str());
	/* rsLoRA scale = alpha / sqrt(r) = 6 / sqrt(4) = 3.0 */
	CHECK(std::fabs(ad_rs.tensors[0].base_scale - 3.0f) < 1e-6f,
	      "rsLoRA + pattern scale == 3.0");

	/* PEFT dotted boundary check: "0.self_attn.q_proj" must NOT match layer 10 */
	{
		ModelConfig cfg12 = cfg;
		cfg12.n_layers = 12u;
		TempDir pat_dir("pat_bound");
		write_text(
			pat_dir.path / "adapter_config.json",
			R"({"peft_type":"LORA","r":4,"lora_alpha":8,"alpha_pattern":{"0.self_attn.q_proj":32}})");
		std::vector<SfTensor> pts;
		add_f32_st(pts, "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
		           {R, D}, A);
		add_f32_st(pts, "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
		           {QOUT, R}, B);
		add_f32_st(pts, "base_model.model.model.layers.10.self_attn.q_proj.lora_A.weight",
		           {R, D}, A);
		add_f32_st(pts, "base_model.model.model.layers.10.self_attn.q_proj.lora_B.weight",
		           {QOUT, R}, B);
		write_safetensors_file(pat_dir.path / "adapter_model.safetensors", pts);
		LoraAdapter ad_pat;
		CHECK(load_lora_adapter(pat_dir.path.string(), &cfg12, ad_pat, &err) == 0,
		      err.c_str());
		CHECK(ad_pat.tensors.size() == 2u, "pattern boundary adapter has 2 tensors");
		float s0 = 0.0f, s10 = 0.0f;
		for (const LoraTensor &t : ad_pat.tensors) {
			if (t.key.layer_idx == 0)
				s0 = t.base_scale;
			else if (t.key.layer_idx == 10)
				s10 = t.base_scale;
		}
		CHECK(std::fabs(s0 - 8.0f) < 1e-6f, "layer 0 uses alpha_pattern 32/4 = 8.0");
		CHECK(std::fabs(s10 - 2.0f) < 1e-6f,
		      "layer 10 must NOT match 0.self_attn.q_proj (uses default 8/4 = 2.0)");
	}

	/* PEFT fan_in_fan_out=true keeps standard [r, in] / [out, r] on non-square projections */
	{
		TempDir fifo_dir("fifo");
		write_text(fifo_dir.path / "adapter_config.json",
		           R"({"peft_type":"LORA","r":4,"lora_alpha":8,"fan_in_fan_out":true})");
		write_safetensors_file(fifo_dir.path / "adapter_model.safetensors", peft_ts);
		LoraAdapter ad_fifo;
		CHECK(load_lora_adapter(fifo_dir.path.string(), &cfg, ad_fifo, &err) == 0,
		      err.c_str());
		CHECK(ad_fifo.tensors.size() == 1u && ad_fifo.tensors[0].in_dim == D &&
		              ad_fifo.tensors[0].out_dim == QOUT &&
		              ad_fifo.tensors[0].a_f16 == tp.a_f16 &&
		              ad_fifo.tensors[0].b_f16 == tp.b_f16,
		      "fan_in_fan_out=true preserves [r, in] and [out, r] weights");
	}

	/* Renamed MLX-LM safetensors with top-level "scale" in adapter_config.json + mixed-suffix rejection */
	{
		TempDir mlx_ren("mlx_renamed");
		write_text(mlx_ren.path / "adapter_config.json", R"({"scale":2.0})");
		const fs::path renamed = mlx_ren.path / "custom_mlx.safetensors";
		write_safetensors_file(renamed, mlx_ts);
		LoraAdapter ad_ren;
		CHECK(load_lora_adapter(renamed.string(), &cfg, ad_ren, &err) == 0, err.c_str());
		CHECK(ad_ren.format == LoraFormat::MlxLm &&
		              std::fabs(ad_ren.tensors[0].base_scale - 2.0f) < 1e-6f,
		      "renamed MLX-LM file reads top-level scale after suffix detection");

		TempDir mix_dir("mixed_suffix");
		std::vector<SfTensor> mix_ts;
		add_f32_st(mix_ts, "model.layers.0.self_attn.q_proj.lora_A.weight", {R, D}, A);
		add_f32_st(mix_ts, "model.layers.0.self_attn.q_proj.lora_b", {R, QOUT},
		           transpose_2d(B, QOUT, R));
		write_safetensors_file(mix_dir.path / "adapter_model.safetensors", mix_ts);
		LoraAdapter ad_mix;
		CHECK(load_lora_adapter(mix_dir.path.string(), &cfg, ad_mix, &err) == -EINVAL,
		      "mixed PEFT/MLX suffixes must fail with -EINVAL");
	}

	/* GGUF LoRA rejects unrecognized non-lora_a/lora_b tensors with -ENOTSUP */
	{
		TempDir bad_gguf("bad_gguf");
		const fs::path p = bad_gguf.path / "extra.gguf";
		std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
		auto w32 = [&](uint32_t v) { ofs.write(reinterpret_cast<const char *>(&v), 4); };
		auto w64 = [&](uint64_t v) { ofs.write(reinterpret_cast<const char *>(&v), 8); };
		auto wstr = [&](const std::string &s) {
			w64(s.size());
			ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
		};
		ofs.write("GGUF", 4);
		w32(3u);
		w64(1u); /* 1 unrecognized tensor */
		w64(2u); /* 2 KV pairs */
		wstr("general.type");
		w32(8u);
		wstr("adapter");
		wstr("adapter.type");
		w32(8u);
		wstr("lora");
		wstr("blk.0.attn_q.weight.dora_scale");
		w32(1u);
		w64(4u);
		w32(0u);
		w64(0u);
		while ((static_cast<uint64_t>(ofs.tellp()) % 32u) != 0u) {
			char z = 0;
			ofs.write(&z, 1);
		}
		float dummy[4] = {1.0f, 1.0f, 1.0f, 1.0f};
		ofs.write(reinterpret_cast<const char *>(dummy), sizeof(dummy));
		ofs.close();
		LoraAdapter ad_u;
		CHECK(load_lora_adapter(p.string(), &cfg, ad_u, &err) == -ENOTSUP,
		      "unrecognized GGUF LoRA tensor must fail with -ENOTSUP");
	}

	/* parse_lora_spec rejects non-finite or overflowed scale tokens */
	{
		LoraSpec sp{};
		CHECK(!parse_lora_spec("/tmp/a.gguf:nan", sp, &err), ":nan scale must fail");
		CHECK(!parse_lora_spec("/tmp/a.gguf:inf", sp, &err), ":inf scale must fail");
		CHECK(!parse_lora_spec("/tmp/a.gguf:-inf", sp, &err), ":-inf scale must fail");
		CHECK(!parse_lora_spec("/tmp/a.gguf:1e99", sp, &err), ":1e99 scale must fail");
	}

	/* Reject NaN payload */
	TempDir nan_dir("nan");
	write_text(nan_dir.path / "adapter_config.json",
	           R"({"peft_type":"LORA","r":4,"lora_alpha":4})");
	std::vector<float> bad_A = A;
	bad_A[0] = std::numeric_limits<float>::quiet_NaN();
	std::vector<SfTensor> nan_ts;
	add_f32_st(nan_ts, "model.layers.0.self_attn.q_proj.lora_A.weight", {R, D}, bad_A);
	add_f32_st(nan_ts, "model.layers.0.self_attn.q_proj.lora_B.weight", {QOUT, R}, B);
	write_safetensors_file(nan_dir.path / "adapter_model.safetensors", nan_ts);
	LoraAdapter ad_bad;
	CHECK(load_lora_adapter(nan_dir.path.string(), &cfg, ad_bad, &err) == -EINVAL,
	      "NaN adapter tensor must fail with -EINVAL");

	std::printf("[PASS] lora_three_format_loaders_equivalence\n");
}

void test_cpu_runtime_lora_matches_explicit_folded_weights()
{
	/*
	 * Build a synthetic F32 Qwen3 checkpoint and two adapters (PEFT + MLX-LM) targeting
	 * attention, FFN, and lm_head. Compare CpuRefBackend with runtime LoRA against a second
	 * F32 checkpoint whose weights have (scale * B @ A) explicitly folded in FP32.
	 */
	const uint32_t V = 48u, L = 2u, D = 64u, FF = 64u, NH = 4u, NKV = 2u, HD = 16u;
	const uint32_t R1 = 4u, R2 = 2u;
	std::mt19937 rng(20261214u);
	std::normal_distribution<float> wdist(0.0f, 0.08f);
	auto rand_f16_exact = [&](size_t n) {
		std::vector<float> v(n);
		for (float &x : v)
			x = f16_to_f32(f32_to_f16(wdist(rng)));
		return v;
	};

	auto make_cfg_json = [&]() {
		JsonValue c = JsonValue::make_object();
		c["model_type"] = "qwen3";
		c["vocab_size"] = static_cast<int64_t>(V);
		c["num_hidden_layers"] = static_cast<int64_t>(L);
		c["hidden_size"] = static_cast<int64_t>(D);
		c["intermediate_size"] = static_cast<int64_t>(FF);
		c["num_attention_heads"] = static_cast<int64_t>(NH);
		c["num_key_value_heads"] = static_cast<int64_t>(NKV);
		c["head_dim"] = static_cast<int64_t>(HD);
		c["rms_norm_eps"] = 1e-6;
		c["rope_theta"] = 10000.0;
		c["tie_word_embeddings"] = false;
		return json_stringify(c);
	};

	std::map<std::string, std::pair<std::vector<uint64_t>, std::vector<float>>> base_w;
	auto put_w = [&](const std::string &name, std::vector<uint64_t> sh, std::vector<float> v) {
		base_w[name] = {std::move(sh), std::move(v)};
	};
	put_w("model.embed_tokens.weight", {V, D}, rand_f16_exact(V * D));
	put_w("model.norm.weight", {D}, std::vector<float>(D, 1.0f));
	put_w("lm_head.weight", {V, D}, rand_f16_exact(V * D));
	for (uint32_t l = 0u; l < L; l++) {
		const std::string lp = "model.layers." + std::to_string(l) + ".";
		put_w(lp + "input_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
		put_w(lp + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
		put_w(lp + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
		put_w(lp + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
		put_w(lp + "self_attn.q_proj.weight", {NH * HD, D}, rand_f16_exact(NH * HD * D));
		put_w(lp + "self_attn.k_proj.weight", {NKV * HD, D}, rand_f16_exact(NKV * HD * D));
		put_w(lp + "self_attn.v_proj.weight", {NKV * HD, D}, rand_f16_exact(NKV * HD * D));
		put_w(lp + "self_attn.o_proj.weight", {D, NH * HD}, rand_f16_exact(D * NH * HD));
		put_w(lp + "mlp.gate_proj.weight", {FF, D}, rand_f16_exact(FF * D));
		put_w(lp + "mlp.up_proj.weight", {FF, D}, rand_f16_exact(FF * D));
		put_w(lp + "mlp.down_proj.weight", {D, FF}, rand_f16_exact(D * FF));
	}

	auto folded_w = base_w;
	auto fold_ba = [&](const std::string &wname, const std::vector<float> &A,
	                   const std::vector<float> &B, uint32_t rank, float scale) {
		auto &entry = folded_w[wname];
		const uint32_t out_d = static_cast<uint32_t>(entry.first[0]);
		const uint32_t in_d = static_cast<uint32_t>(entry.first[1]);
		for (uint32_t o = 0u; o < out_d; o++) {
			for (uint32_t k = 0u; k < in_d; k++) {
				double sum = 0.0;
				for (uint32_t r = 0u; r < rank; r++)
					sum += static_cast<double>(B[o * rank + r]) *
					       static_cast<double>(A[r * in_d + k]);
				entry.second[o * in_d + k] += scale * static_cast<float>(sum);
			}
		}
	};

	/* Adapter 1 (HF PEFT, alpha=6, r=4 -> base_scale=1.5; runtime scale=0.8 -> eff=1.2) */
	std::vector<SfTensor> peft_ts;
	const float eff1 = 1.5f * 0.8f;
	for (uint32_t l = 0u; l < L; l++) {
		const std::string lp = "model.layers." + std::to_string(l) + ".";
		const std::string targets[] = {
			lp + "self_attn.q_proj", lp + "self_attn.v_proj", lp + "self_attn.o_proj",
			lp + "mlp.gate_proj",    lp + "mlp.down_proj",
		};
		for (const std::string &stem : targets) {
			const auto &sh = base_w[stem + ".weight"].first;
			const uint32_t out_d = static_cast<uint32_t>(sh[0]);
			const uint32_t in_d = static_cast<uint32_t>(sh[1]);
			auto A = rand_f16_exact(R1 * in_d);
			auto B = rand_f16_exact(out_d * R1);
			add_f32_st(peft_ts, "base_model.model." + stem + ".lora_A.weight",
			           {R1, in_d}, A);
			add_f32_st(peft_ts, "base_model.model." + stem + ".lora_B.weight",
			           {out_d, R1}, B);
			fold_ba(stem + ".weight", A, B, R1, eff1);
		}
	}
	{
		auto A = rand_f16_exact(R1 * D);
		auto B = rand_f16_exact(V * R1);
		add_f32_st(peft_ts, "base_model.model.lm_head.lora_A.weight", {R1, D}, A);
		add_f32_st(peft_ts, "base_model.model.lm_head.lora_B.weight", {V, R1}, B);
		fold_ba("lm_head.weight", A, B, R1, eff1);
	}

	/* Adapter 2 (MLX-LM, scale=0.5; runtime scale=1.4 -> eff=0.7) */
	std::vector<SfTensor> mlx_ts;
	const float eff2 = 0.5f * 1.4f;
	{
		const std::string stem = "model.layers.0.self_attn.q_proj";
		auto A = rand_f16_exact(R2 * D);
		auto B = rand_f16_exact(NH * HD * R2);
		add_f32_st(mlx_ts, stem + ".lora_a", {D, R2}, transpose_2d(A, R2, D));
		add_f32_st(mlx_ts, stem + ".lora_b", {R2, NH * HD}, transpose_2d(B, NH * HD, R2));
		fold_ba(stem + ".weight", A, B, R2, eff2);
	}

	TempDir base_dir("base"), fold_dir("fold"), ad1_dir("ad1"), ad2_dir("ad2");
	write_text(base_dir.path / "config.json", make_cfg_json());
	write_text(fold_dir.path / "config.json", make_cfg_json());
	{
		std::vector<SfTensor> bt, ft;
		for (const auto &[k, v] : base_w)
			add_f32_st(bt, k, v.first, v.second);
		for (const auto &[k, v] : folded_w)
			add_f32_st(ft, k, v.first, v.second);
		write_safetensors_file(base_dir.path / "model.safetensors", bt);
		write_safetensors_file(fold_dir.path / "model.safetensors", ft);
	}
	write_text(ad1_dir.path / "adapter_config.json",
	           R"({"peft_type":"LORA","r":4,"lora_alpha":6})");
	write_safetensors_file(ad1_dir.path / "adapter_model.safetensors", peft_ts);
	write_text(ad2_dir.path / "adapter_config.json",
	           R"({"lora_parameters":{"rank":2,"scale":0.5}})");
	write_safetensors_file(ad2_dir.path / "adapters.safetensors", mlx_ts);

	std::unique_ptr<ModelStore> st_base, st_fold;
	std::string err;
	CHECK(open_model_store(base_dir.path.string(), st_base, &err) == 0, err.c_str());
	CHECK(open_model_store(fold_dir.path.string(), st_fold, &err) == 0, err.c_str());
	ModelConfig cfg{};
	CHECK(st_base->parse_model_config(cfg, &err) == 0, err.c_str());

	LoraAdapter ad1, ad2;
	CHECK(load_lora_adapter(ad1_dir.path.string(), &cfg, ad1, &err) == 0, err.c_str());
	CHECK(load_lora_adapter(ad2_dir.path.string(), &cfg, ad2, &err) == 0, err.c_str());
	CHECK(ad1.content_fingerprint != ad2.content_fingerprint, "distinct fingerprints");

	auto cpu_fold = create_cpu_backend();
	CHECK(cpu_fold->load_model(*st_fold, cfg, 0u, L, true, true) == 0, "load folded");
	CHECK(cpu_fold->alloc_state(16u) == 0, "alloc folded");

	auto cpu_lora = create_cpu_backend();
	CHECK(cpu_lora->load_model(*st_base, cfg, 0u, L, true, true) == 0, "load base");
	CHECK(cpu_lora->alloc_state(16u) == 0, "alloc base");

	const int32_t prefill[4] = {1, 5, 13, 29};
	const int32_t dec = 7;

	/* Record pure base logits first */
	std::vector<float> base_p(V), base_d(V);
	CHECK(cpu_lora->embed_tokens(prefill, 4u) == 0 &&
	              cpu_lora->run_layer_range(0u, L, 0u, 4u) == 0 &&
	              cpu_lora->final_norm_and_lm_head(4u, true, base_p.data()) == 0,
	      "base prefill");
	CHECK(cpu_lora->embed_tokens(&dec, 1u) == 0 &&
	              cpu_lora->run_layer_range(0u, L, 4u, 1u) == 0 &&
	              cpu_lora->final_norm_and_lm_head(1u, true, base_d.data()) == 0,
	      "base decode");

	/* Load & stack both adapters */
	auto *cpu_lora_cap = cpu_lora->lora_capability();
	CHECK(cpu_lora_cap != nullptr, "LoraCapability expected");
	CHECK(cpu_lora_cap->load_lora_adapter(1u, ad1, &err) == 0, err.c_str());
	CHECK(cpu_lora_cap->load_lora_adapter(2u, ad2, &err) == 0, err.c_str());
	const ActiveLoraBinding stack[2] = {{1u, 0.8f}, {2u, 1.4f}};
	CHECK(cpu_lora_cap->set_active_loras(stack, 2u) == 0, "activate stacked LoRAs");

	cpu_lora->reset_state();
	std::vector<float> lora_p(V), lora_d(V), fold_p(V), fold_d(V);
	CHECK(cpu_lora->embed_tokens(prefill, 4u) == 0 &&
	              cpu_lora->run_layer_range(0u, L, 0u, 4u) == 0 &&
	              cpu_lora->final_norm_and_lm_head(4u, true, lora_p.data()) == 0,
	      "lora prefill");
	CHECK(cpu_lora->embed_tokens(&dec, 1u) == 0 &&
	              cpu_lora->run_layer_range(0u, L, 4u, 1u) == 0 &&
	              cpu_lora->final_norm_and_lm_head(1u, true, lora_d.data()) == 0,
	      "lora decode");

	CHECK(cpu_fold->embed_tokens(prefill, 4u) == 0 &&
	              cpu_fold->run_layer_range(0u, L, 0u, 4u) == 0 &&
	              cpu_fold->final_norm_and_lm_head(4u, true, fold_p.data()) == 0,
	      "fold prefill");
	CHECK(cpu_fold->embed_tokens(&dec, 1u) == 0 &&
	              cpu_fold->run_layer_range(0u, L, 4u, 1u) == 0 &&
	              cpu_fold->final_norm_and_lm_head(1u, true, fold_d.data()) == 0,
	      "fold decode");

	double max_err_p = 0.0, max_err_d = 0.0, diff_vs_base = 0.0;
	for (uint32_t i = 0u; i < V; i++) {
		max_err_p = std::max<double>(max_err_p, std::fabs(lora_p[i] - fold_p[i]));
		max_err_d = std::max<double>(max_err_d, std::fabs(lora_d[i] - fold_d[i]));
		diff_vs_base = std::max<double>(diff_vs_base, std::fabs(lora_p[i] - base_p[i]));
	}
	CHECK(diff_vs_base > 1e-3, "LoRA must meaningfully shift logits relative to base");
	CHECK(max_err_p < 1e-4 && max_err_d < 1e-4,
	      "stacked runtime LoRA must match explicitly folded weights within 1e-4");

	/* Deactivating LoRAs restores bit-exact base logits */
	CHECK(cpu_lora_cap->set_active_loras(nullptr, 0u) == 0, "deactivate LoRAs");
	cpu_lora->reset_state();
	std::vector<float> restored_p(V);
	CHECK(cpu_lora->embed_tokens(prefill, 4u) == 0 &&
	              cpu_lora->run_layer_range(0u, L, 0u, 4u) == 0 &&
	              cpu_lora->final_norm_and_lm_head(4u, true, restored_p.data()) == 0,
	      "restored prefill");
	for (uint32_t i = 0u; i < V; i++)
		CHECK(restored_p[i] == base_p[i], "deactivated LoRA must match base bit-for-bit");

	/* Unload rejects reactivation */
	cpu_lora_cap->unload_lora_adapter(1u);
	CHECK(cpu_lora_cap->set_active_loras(stack, 2u) == -ENOENT,
	      "unloaded adapter ID must fail with -ENOENT");

	/* Unloaded backend rejects load_lora_adapter with -EINVAL */
	{
		auto cpu_empty = create_cpu_backend();
		CHECK(cpu_empty->lora_capability() != nullptr &&
		              cpu_empty->lora_capability()->load_lora_adapter(1u, ad1, &err) ==
		                      -EINVAL,
		      "load_lora_adapter before load_model must fail with -EINVAL");
	}

	/* Quantized base (ISQ Q8_0) + runtime LoRA works format-agnostically */
	std::unique_ptr<ModelStore> st_q8_raw;
	CHECK(open_model_store(base_dir.path.string(), st_q8_raw, &err) == 0, err.c_str());
	IsqOptions isq_q8{};
	isq_q8.scheme = IsqScheme::Q8_0;
	auto st_q8 = wrap_model_store_isq(std::move(st_q8_raw), isq_q8);
	auto cpu_q8 = create_cpu_backend();
	auto *cpu_q8_lora = cpu_q8->lora_capability();
	CHECK(cpu_q8_lora != nullptr, "LoraCapability expected");
	CHECK(cpu_q8->load_model(*st_q8, cfg, 0u, L, true, true) == 0, "load Q8_0 base");
	CHECK(cpu_q8->alloc_state(16u) == 0, "alloc Q8_0 base");
	CHECK(cpu_q8_lora->load_lora_adapter(1u, ad1, &err) == 0, "load LoRA over Q8_0 base");
	CHECK(cpu_q8_lora->load_lora_adapter(2u, ad2, &err) == 0, "load LoRA 2 over Q8_0 base");
	CHECK(cpu_q8_lora->set_active_loras(stack, 2u) == 0, "activate LoRAs over Q8_0 base");
	std::vector<float> q8_p(V);
	CHECK(cpu_q8->embed_tokens(prefill, 4u) == 0 &&
	              cpu_q8->run_layer_range(0u, L, 0u, 4u) == 0 &&
	              cpu_q8->final_norm_and_lm_head(4u, true, q8_p.data()) == 0,
	      "Q8_0 + LoRA prefill");
	double q8_err = 0.0;
	for (uint32_t i = 0u; i < V; i++)
		q8_err = std::max<double>(q8_err, std::fabs(q8_p[i] - fold_p[i]));
	CHECK(q8_err < 5e-2, "Q8_0 quantized base + runtime LoRA must track folded FP32 closely");

	std::printf("[PASS] cpu_runtime_lora_matches_explicit_folded_weights (max_err=%.2e, "
	            "q8_err=%.2e)\n",
	            std::max(max_err_p, max_err_d), q8_err);
}

} /* namespace */

int main()
{
	test_spec_parsing_and_fused_binding();
	test_three_format_loaders_equivalence();
	test_cpu_runtime_lora_matches_explicit_folded_weights();

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_lora: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_engine_lora: ALL TESTS PASSED\n");
	return 0;
}
