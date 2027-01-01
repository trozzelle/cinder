/*
 * Cinder: tests/backend/metal/test_metal_slice_plan_admission.mm
 *
 * Metal unit/integration tests for Wave 2 slice-plan admission, fused fallbacks,
 * nullable encode_embed + supports_embed upfront admission, and unified 4-quadrant LoRA:
 *   1. MetalQuantRegistry: nullable encode_embed registration, supports_embed() across
 *      EXL3/AWQ/GPTQ (false), FITQ Plain8/Packed (false) vs Int8Row/PackedRow (true),
 *      and GgmlBlock (true).
 *   2. Upfront embed admission: MetalBackend::load_model() rejects Plain8 embed with -ENOTSUP
 *      at load time and recovers cleanly on subsequent valid load.
 *   3. ModernBERT unsliceable Wqkv fused fallback + 4-quadrant LoRA (fused Wqkv + split
 *      q/k/v adapters over fused base) parity vs CpuRefBackend.
 *   4. Gemma 4 PLE unsliceable 2D per_layer_model_proj fused fallback parity vs CpuRefBackend.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "base/json.h"
#include "core/lora_types.h"
#include "core/model_config.h"
#include "formats/lora.h"
#include "formats/model_store.h"
#include "harness/fitq_test_helpers.h"
#include "metal_ops_embedded.inc"
#include "quant/quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;
using namespace cinder::fitq_test;

namespace
{

int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__,             \
			             std::string(msg).c_str());                                    \
			g_fails++;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

id<MTLLibrary> compile_metal31_library(id<MTLDevice> dev)
{
	NSString *src = [[NSString alloc] initWithBytes:kEmbeddedMetalOpsSource
						 length:sizeof(kEmbeddedMetalOpsSource) - 1u
					       encoding:NSUTF8StringEncoding];
	NSError *err = nil;
	id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
	[src release];
	if (lib == nil) {
		const char *desc =
			err != nil ? [[err localizedDescription] UTF8String] : "unknown error";
		std::fprintf(stderr, "Metal 3.1 library compile failed: %s\n", desc);
	}
	return lib;
}

id<MTLBuffer> new_shared_buf(id<MTLDevice> dev, size_t bytes)
{
	return [dev newBufferWithLength:static_cast<NSUInteger>(bytes)
				options:MTLResourceStorageModeShared];
}

int noop_init(void *, id<MTLDevice>, id<MTLLibrary>, id<MTLLibrary>)
{
	return 0;
}
void noop_release(void *) {}
int noop_validate(const WeightBundle &, uint32_t, uint32_t, bool)
{
	return 0;
}
bool noop_supports_weight(const void *, const MetalWeight &)
{
	return true;
}
bool noop_supports_expert(const void *, const MetalExpertWeight &)
{
	return true;
}
int noop_matmul(const void *, id<MTLComputeCommandEncoder>, id<MTLBuffer>, size_t, uint32_t,
                const MetalWeight &, id<MTLBuffer>, id<MTLBuffer>, id<MTLBuffer>, MatmulPath)
{
	return 0;
}
int noop_moe_gu(const void *, id<MTLComputeCommandEncoder>, id<MTLBuffer>,
                const MetalExpertWeight &, const MetalExpertWeight &, bool, id<MTLBuffer>,
                id<MTLBuffer>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t)
{
	return 0;
}
int noop_moe_dn(const void *, id<MTLComputeCommandEncoder>, id<MTLBuffer>,
                const MetalExpertWeight &, id<MTLBuffer>, id<MTLBuffer>, id<MTLBuffer>, uint32_t,
                uint32_t, uint32_t, uint32_t, uint32_t, uint32_t)
{
	return 0;
}

void write_safetensors_f32(
	const fs::path &p,
	const std::vector<std::pair<std::string,
                                    std::pair<std::vector<uint64_t>, std::vector<float>>>> &tensors)
{
	JsonValue hdr = JsonValue::make_object();
	uint64_t off = 0u;
	for (const auto &kv : tensors) {
		JsonValue entry = JsonValue::make_object();
		entry["dtype"] = "F32";
		JsonValue sh = JsonValue::make_array();
		for (uint64_t d : kv.second.first)
			sh.push_back(JsonValue(static_cast<int64_t>(d)));
		entry["shape"] = std::move(sh);
		const uint64_t nb = static_cast<uint64_t>(kv.second.second.size()) * sizeof(float);
		JsonValue offs = JsonValue::make_array();
		offs.push_back(JsonValue(static_cast<int64_t>(off)));
		offs.push_back(JsonValue(static_cast<int64_t>(off + nb)));
		entry["data_offsets"] = std::move(offs);
		hdr[kv.first] = std::move(entry);
		off += nb;
	}
	const std::string hs = json_stringify(hdr);
	const uint64_t hlen = hs.size();
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(reinterpret_cast<const char *>(&hlen), sizeof(hlen));
	f.write(hs.data(), static_cast<std::streamsize>(hs.size()));
	for (const auto &kv : tensors) {
		f.write(reinterpret_cast<const char *>(kv.second.second.data()),
		        static_cast<std::streamsize>(kv.second.second.size() * sizeof(float)));
	}
}

void write_minimal_tokenizer(const fs::path &dir, uint32_t vocab)
{
	std::string v = "{";
	for (uint32_t i = 0u; i < vocab; i++) {
		if (i > 0u)
			v += ",";
		v += "\"t" + std::to_string(i) + "\":" + std::to_string(i);
	}
	v += "}";
	write_text(dir / "tokenizer.json", "{\"model\":{\"type\":\"BPE\",\"vocab\":" + v +
	                                           ",\"merges\":[]},\"added_tokens\":[]}");
	write_text(dir / "tokenizer_config.json", "{\"bos_token\":\"t0\",\"eos_token\":\"t1\"}");
}

/* 1. Nullable encode_embed registration and supports_embed() routing. */
void test_registry_supports_embed(id<MTLDevice> dev, id<MTLLibrary> lib31)
{
	MetalQuantRegistry reg;
	CHECK(reg.init_pipelines(dev, lib31) == 0, "init_pipelines failed");

	/* Custom format with encode_embed == nullptr must register and report supports_embed == false. */
	const auto kNoEmbedFmt = static_cast<WeightFormat>(95u);
	MetalQuantOps custom{};
	custom.format = kNoEmbedFmt;
	custom.name = "custom_no_embed";
	custom.init_pipelines = &noop_init;
	custom.release_pipelines = &noop_release;
	custom.validate_bundle = &noop_validate;
	custom.supports_weight = &noop_supports_weight;
	custom.supports_expert_weight = &noop_supports_expert;
	custom.encode_embed = nullptr;
	custom.encode_matmul = &noop_matmul;
	custom.encode_moe_gate_up = &noop_moe_gu;
	custom.encode_moe_down = &noop_moe_dn;
	int dummy_state = 0;
	CHECK(reg.register_ops(custom, &dummy_state) == 0,
	      "register_ops must allow encode_embed == nullptr");

	MetalWeight w_custom{};
	w_custom.format = kNoEmbedFmt;
	CHECK(!reg.supports_embed(w_custom),
	      "supports_embed must return false when encode_embed is nullptr");

	/* EXL3 and AWQ/GPTQ set encode_embed = nullptr and must report supports_embed == false. */
	const MetalQuantOps *exl3_ops = reg.find_ops(WeightFormat::Exl3);
	const MetalQuantOps *awq_ops = reg.find_ops(WeightFormat::AwqGptq);
	CHECK(exl3_ops && exl3_ops->encode_embed == nullptr, "EXL3 encode_embed must be nullptr");
	CHECK(awq_ops && awq_ops->encode_embed == nullptr, "AWQ/GPTQ encode_embed must be nullptr");
	MetalWeight w_exl3{};
	w_exl3.format = WeightFormat::Exl3;
	MetalWeight w_awq{};
	w_awq.format = WeightFormat::AwqGptq;
	CHECK(!reg.supports_embed(w_exl3), "supports_embed must return false for EXL3");
	CHECK(!reg.supports_embed(w_awq), "supports_embed must return false for AWQ/GPTQ");

	/* FITQ: Int8Row/PackedRow -> supports_embed == true; Plain8/Packed -> supports_embed == false. */
	TempDir td("reg_fitq");
	std::mt19937 rng(42u);
	const uint32_t R = 32u, K = 64u;
	FitqBuilder fb;
	fb.sidecar_files["config.json"] = R"({
		"model_type": "qwen3", "vocab_size": 32, "hidden_size": 64,
		"num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
		"head_dim": 16, "intermediate_size": 64
	})";
	fb.add_signs("s_in", K, 64u, rng);
	fb.add_int8row(fb.embed_name, "embedding", R, K, rng);
	fb.add_packedrow("model.layers.0.self_attn.q_proj.weight", "embedding", "t3p5", R, K, rng);
	fb.add_plain8(fb.head_name, "linear", R, K, 64u, 1u, "s_in", rng);
	fb.add_packed("model.layers.0.self_attn.k_proj.weight", "linear", "t4", R, K, 64u, 1u,
	              "s_in", rng);
	write_bytes(td.path / "model.fitq", fb.build_bytes(td.path));

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0, err);

	auto make_fitq_mw = [&](const std::string &name, MetalWeight &out) {
		const TensorView *tv = store->find_tensor(name);
		CHECK(tv != nullptr, "missing FITQ tensor");
		if (!tv)
			return;
		std::vector<std::vector<uint8_t>> scratch;
		WeightBundle wb{};
		CHECK(store->materialize_bundle(*tv, scratch, wb, &err) == 0, err);
		CHECK(reg.validate_bundle(wb, K, R, false) == 0, "validate_bundle failed");
		out.format = wb.format;
		out.type = wb.ggml_type;
		out.n_planes = wb.n_planes;
		out.bits = wb.bits;
		out.group_size = wb.group_size;
		out.format_flags = wb.format_flags;
		out.format_meta[0] = wb.format_meta[0];
		out.format_meta[1] = wb.format_meta[1];
		out.K = K;
		out.R = R;
		for (uint32_t p = 0u; p < wb.n_planes; p++) {
			uint64_t nb = 0u;
			CHECK(weight_plane_byte_span(wb.planes[p], R, false, nb) == 0 && nb > 0u,
			      "plane span");
			out.bufs[p] = new_shared_buf(dev, static_cast<size_t>(nb));
			std::memcpy([out.bufs[p] contents], wb.planes[p].data,
			            static_cast<size_t>(nb));
			out.plane_dtypes[p] = wb.planes[p].dtype;
			out.plane_layouts[p] = wb.planes[p].layout;
			out.row_bytes[p] = wb.planes[p].row_bytes;
			out.plane_bytes[p] = static_cast<size_t>(nb);
			out.tile_r[p] = wb.planes[p].tile_r;
			out.tile_k[p] = wb.planes[p].tile_k;
			out.tile_row_phase[p] = wb.planes[p].tile_row_phase;
		}
	};

	MetalWeight mw_i8{}, mw_pr{}, mw_p8{}, mw_pk{}, mw_f16{};
	make_fitq_mw("token_embd.weight", mw_i8);
	make_fitq_mw("blk.0.attn_q.weight", mw_pr);
	make_fitq_mw("output.weight", mw_p8);
	make_fitq_mw("blk.0.attn_k.weight", mw_pk);
	CHECK(reg.supports_embed(mw_i8), "FITQ Int8Row must support embed");
	CHECK(reg.supports_embed(mw_pr), "FITQ PackedRow must support embed");
	CHECK(reg.supports_weight(mw_p8) && !reg.supports_embed(mw_p8),
	      "FITQ Plain8 must support matmul weight but reject supports_embed");
	CHECK(reg.supports_weight(mw_pk) && !reg.supports_embed(mw_pk),
	      "FITQ Packed must support matmul weight but reject supports_embed");

	id<MTLBuffer> f16_buf = new_shared_buf(dev, static_cast<size_t>(R) * K * sizeof(uint16_t));
	CHECK(make_f16_metal_weight(f16_buf, K, R, mw_f16) == 0, "make_f16_metal_weight");
	CHECK(reg.supports_embed(mw_f16), "GgmlBlock F16 must support embed");

	mw_i8.release();
	mw_pr.release();
	mw_p8.release();
	mw_pk.release();
	mw_f16.release();
	std::printf("[PASS] registry_supports_embed_and_nullable_encode_embed\n");
}

void build_qwen3_fitq_dir(const fs::path &dir, bool plain8_embed)
{
	const uint32_t V = 64u, D = 64u, NH = 4u, NKV = 2u, HD = 16u, DFF = 64u;
	std::mt19937 rng(9101u);
	FitqBuilder b;
	b.embed_name = "model.embed_tokens.weight";
	b.head_name = "lm_head.weight";
	b.sidecar_files["config.json"] = R"({
		"model_type": "qwen3",
		"vocab_size": 64,
		"hidden_size": 64,
		"num_hidden_layers": 1,
		"num_attention_heads": 4,
		"num_key_value_heads": 2,
		"head_dim": 16,
		"intermediate_size": 64,
		"rms_norm_eps": 1e-6,
		"rope_theta": 10000.0,
		"tie_word_embeddings": false
	})";
	b.add_signs("s_emb", D, 64u, rng);
	if (plain8_embed)
		b.add_plain8(b.embed_name, "embedding", V, D, 64u, 1u, "s_emb", rng, 0.01f);
	else
		b.add_int8row(b.embed_name, "embedding", V, D, rng, 0.01f);
	b.add_plain8(b.head_name, "head", V, D, 64u, 1u, "s_emb", rng, 0.01f);
	b.add_exact_f32("model.norm.weight", "norm", {D}, std::vector<float>(D, 0.0f));

	const std::string lp = "model.layers.0.";
	b.add_exact_f32(lp + "input_layernorm.weight", "norm", {D}, std::vector<float>(D, 0.0f));
	b.add_exact_f32(lp + "post_attention_layernorm.weight", "norm", {D},
	                std::vector<float>(D, 0.0f));
	b.add_exact_f32(lp + "self_attn.q_norm.weight", "norm", {HD}, std::vector<float>(HD, 0.0f));
	b.add_exact_f32(lp + "self_attn.k_norm.weight", "norm", {HD}, std::vector<float>(HD, 0.0f));
	b.add_plain8(lp + "self_attn.q_proj.weight", "attn", NH * HD, D, 64u, 1u, "s_emb", rng);
	b.add_plain8(lp + "self_attn.k_proj.weight", "attn", NKV * HD, D, 64u, 1u, "s_emb", rng);
	b.add_plain8(lp + "self_attn.v_proj.weight", "attn", NKV * HD, D, 64u, 1u, "s_emb", rng);
	b.add_plain8(lp + "self_attn.o_proj.weight", "attn", D, NH * HD, 64u, 1u, "s_emb", rng);
	b.add_plain8(lp + "mlp.gate_proj.weight", "ffn", DFF, D, 64u, 1u, "s_emb", rng);
	b.add_plain8(lp + "mlp.up_proj.weight", "ffn", DFF, D, 64u, 1u, "s_emb", rng);
	b.add_plain8(lp + "mlp.down_proj.weight", "ffn", D, DFF, 64u, 1u, "s_emb", rng);
	write_bytes(dir / "model.fitq", b.build_bytes(dir));
}

/* 2. Upfront supports_embed admission failure on Plain8 embed + clean recovery. */
void test_upfront_embed_admission()
{
	TempDir td_bad("plain8_emb"), td_ok("int8_emb");
	build_qwen3_fitq_dir(td_bad.path, /*plain8_embed=*/true);
	build_qwen3_fitq_dir(td_ok.path, /*plain8_embed=*/false);

	std::unique_ptr<ModelStore> store_bad, store_ok;
	std::string err;
	CHECK(open_model_store(td_bad.path.string(), store_bad, &err) == 0, err);
	CHECK(open_model_store(td_ok.path.string(), store_ok, &err) == 0, err);
	ModelConfig cfg_bad{}, cfg_ok{};
	CHECK(store_bad->parse_model_config(cfg_bad, &err) == 0, err);
	CHECK(store_ok->parse_model_config(cfg_ok, &err) == 0, err);

	auto mtl = create_metal_backend(nullptr);
	CHECK(mtl != nullptr, "create_metal_backend");
	CHECK(mtl->load_model(*store_bad, cfg_bad, 0u, 1u, true, true) == -ENOTSUP,
	      "Plain8 token_embd must be rejected upfront with -ENOTSUP at load_model()");
	CHECK(mtl->load_model(*store_ok, cfg_ok, 0u, 1u, true, true) == 0,
	      "MetalBackend must recover cleanly and load Int8Row model after -ENOTSUP");
	std::printf("[PASS] upfront_embed_admission_reject_and_recover\n");
}

/* 3. ModernBERT unsliceable Wqkv fused fallback + 4-quadrant LoRA parity. */
void test_modernbert_unsliceable_wqkv_and_lora()
{
	const uint32_t V = 64u, D = 64u, NH = 4u, NKV = 1u, HD = 16u, FF = 64u, L = 2u;
	const uint32_t Q_DIM = NH * HD;
	const uint32_t KV_DIM = NKV * HD;
	const uint32_t QKV_TOTAL =
		Q_DIM + 2u * KV_DIM; /* 64 + 32 = 96; rot_out=32 vs KV_DIM=16 -> Unsliceable */
	TempDir base_dir("mb_unsliceable"), ad_fused_dir("mb_ad_fused"),
		ad_split_dir("mb_ad_split");
	std::mt19937 rng(9202u);

	FitqBuilder b;
	b.embed_name = "model.embeddings.tok_embeddings.weight";
	b.sidecar_files["config.json"] = R"({
		"model_type": "modernbert",
		"architectures": ["ModernBertModel"],
		"hidden_size": 64,
		"num_hidden_layers": 2,
		"num_attention_heads": 4,
		"num_key_value_heads": 1,
		"intermediate_size": 64,
		"vocab_size": 64,
		"max_position_embeddings": 128,
		"norm_eps": 1e-5,
		"global_rope_theta": 10000.0,
		"local_rope_theta": 10000.0,
		"global_attn_every_n_layers": 1,
		"local_attention": 16,
		"classifier_pooling": "mean"
	})";
	b.add_int8row(b.embed_name, "embedding", V, D, rng, 0.02f);
	b.add_exact_f32("model.embeddings.norm.weight", "norm", {D}, std::vector<float>(D, 1.0f));
	b.add_signs("s_d", D, 64u, rng);
	b.add_signs("s_ff", FF, 64u, rng);
	for (uint32_t l = 0u; l < L; l++) {
		const std::string lp = "model.layers." + std::to_string(l) + ".";
		if (l > 0u)
			b.add_exact_f32(lp + "attn_norm.weight", "norm", {D},
			                std::vector<float>(D, 1.0f));
		b.add_plain8(lp + "attn.Wqkv.weight", "attn", QKV_TOTAL, D, 64u, 32u, "s_d", rng);
		std::vector<float> qkv_b(QKV_TOTAL);
		for (float &v : qkv_b)
			v = (static_cast<float>(rng() & 255u) - 128.0f) * 0.002f;
		b.add_exact_f32(lp + "attn.Wqkv.bias", "bias", {QKV_TOTAL}, qkv_b);
		b.add_plain8(lp + "attn.Wo.weight", "attn", D, Q_DIM, 64u, 1u, "s_d", rng);
		b.add_exact_f32(lp + "mlp_norm.weight", "norm", {D}, std::vector<float>(D, 1.0f));
		b.add_plain8(lp + "mlp.Wi.weight", "ffn", 2u * FF, D, 64u, 1u, "s_d", rng);
		b.add_plain8(lp + "mlp.Wo.weight", "ffn", D, FF, 64u, 1u, "s_ff", rng);
	}
	b.add_exact_f32("model.final_norm.weight", "norm", {D}, std::vector<float>(D, 1.0f));
	write_bytes(base_dir.path / "model.fitq", b.build_bytes(base_dir.path));
	write_minimal_tokenizer(base_dir.path, V);

	auto rand_f16_vals = [&](size_t n) {
		std::vector<float> out(n);
		for (float &v : out)
			v = static_cast<float>(static_cast<int32_t>(rng() & 63u) - 32) * 0.01f;
		return out;
	};
	const uint32_t R1 = 4u;
	std::vector<std::pair<std::string, std::pair<std::vector<uint64_t>, std::vector<float>>>>
		ad_fused_ts, ad_split_ts;
	for (uint32_t l = 0u; l < L; l++) {
		const std::string lp = "base_model.model.model.layers." + std::to_string(l) + ".";
		ad_fused_ts.push_back(
			{lp + "attn.Wqkv.lora_A.weight", {{R1, D}, rand_f16_vals(R1 * D)}});
		ad_fused_ts.push_back({lp + "attn.Wqkv.lora_B.weight",
		                       {{QKV_TOTAL, R1}, rand_f16_vals(QKV_TOTAL * R1)}});
		ad_split_ts.push_back(
			{lp + "self_attn.q_proj.lora_A.weight", {{R1, D}, rand_f16_vals(R1 * D)}});
		ad_split_ts.push_back({lp + "self_attn.q_proj.lora_B.weight",
		                       {{Q_DIM, R1}, rand_f16_vals(Q_DIM * R1)}});
		ad_split_ts.push_back(
			{lp + "self_attn.k_proj.lora_A.weight", {{R1, D}, rand_f16_vals(R1 * D)}});
		ad_split_ts.push_back({lp + "self_attn.k_proj.lora_B.weight",
		                       {{KV_DIM, R1}, rand_f16_vals(KV_DIM * R1)}});
		ad_split_ts.push_back(
			{lp + "self_attn.v_proj.lora_A.weight", {{R1, D}, rand_f16_vals(R1 * D)}});
		ad_split_ts.push_back({lp + "self_attn.v_proj.lora_B.weight",
		                       {{KV_DIM, R1}, rand_f16_vals(KV_DIM * R1)}});
	}
	write_text(ad_fused_dir.path / "adapter_config.json",
	           R"({"peft_type":"LORA","r":4,"lora_alpha":8})");
	write_safetensors_f32(ad_fused_dir.path / "adapter_model.safetensors", ad_fused_ts);
	write_text(ad_split_dir.path / "adapter_config.json",
	           R"({"peft_type":"LORA","r":4,"lora_alpha":8})");
	write_safetensors_f32(ad_split_dir.path / "adapter_model.safetensors", ad_split_ts);

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(base_dir.path.string(), store, &err) == 0, err);
	ModelConfig cfg{};
	CHECK(store->parse_model_config(cfg, &err) == 0, err);
	CHECK(cfg.is_bidirectional(), "ModernBERT must be bidirectional");

	LoraAdapter ad_fused, ad_split;
	CHECK(load_lora_adapter(ad_fused_dir.path.string(), &cfg, ad_fused, &err) == 0, err);
	CHECK(load_lora_adapter(ad_split_dir.path.string(), &cfg, ad_split, &err) == 0, err);

	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu && mtl, "create backends");
	CHECK(cpu->load_model(*store, cfg, 0u, L, true, true) == 0, "cpu load ModernBERT");
	CHECK(mtl->load_model(*store, cfg, 0u, L, true, true) == 0,
	      "metal load unsliceable ModernBERT");

	KvPoolConfig kpc{};
	kpc.max_seq_len = cfg.max_seq_len;
	kpc.max_slots = 1u;
	CHECK(cpu->alloc_state_paged(kpc) == 0 && mtl->alloc_state_paged(kpc) == 0,
	      "alloc_state_paged");

	const std::vector<int32_t> toks = {2, 7, 13, 21};
	const uint32_t N = static_cast<uint32_t>(toks.size());

	auto run_and_check = [&](const char *label) {
		std::vector<float> hc(N * D, 0.0f), hm(N * D, 0.0f);
		cpu->reset_slot(0u);
		mtl->reset_slot(0u);
		CHECK(cpu->embed_tokens(toks.data(), N) == 0 &&
		              cpu->run_layer_range_slot(0u, L, 0u, 0u, N) == 0 &&
		              cpu->extract_last_hidden(N, hc.data()) == 0,
		      std::string("cpu run ") + label);
		CHECK(mtl->embed_tokens(toks.data(), N) == 0 &&
		              mtl->run_layer_range_slot(0u, L, 0u, 0u, N) == 0 &&
		              mtl->extract_last_hidden(N, hm.data()) == 0,
		      std::string("metal run ") + label);
		float max_diff = 0.0f;
		for (size_t i = 0u; i < hc.size(); i++) {
			CHECK(std::isfinite(hc[i]) && std::isfinite(hm[i]), "finite hidden");
			max_diff = std::max(max_diff, std::fabs(hc[i] - hm[i]));
		}
		CHECK(max_diff < 2e-3f, std::string(label) + " max_diff exceeded 2e-3");
	};

	run_and_check("base");
	CHECK(cpu->lora_capability()->load_lora_adapter(1u, ad_fused, &err) == 0, err);
	CHECK(cpu->lora_capability()->load_lora_adapter(2u, ad_split, &err) == 0, err);
	CHECK(mtl->lora_capability()->load_lora_adapter(1u, ad_fused, &err) == 0, err);
	CHECK(mtl->lora_capability()->load_lora_adapter(2u, ad_split, &err) == 0, err);
	const ActiveLoraBinding stack[2] = {{1u, 0.8f}, {2u, 1.1f}};
	CHECK(cpu->lora_capability()->set_active_loras(stack, 2u) == 0 &&
	              mtl->lora_capability()->set_active_loras(stack, 2u) == 0,
	      "activate LoRAs");
	run_and_check("fused+split LoRA over fused Wqkv");
	std::printf("[PASS] modernbert_unsliceable_wqkv_fused_fallback_and_lora\n");
}

/* 4. Gemma 4 PLE unsliceable 2D per_layer_model_proj fused fallback parity. */
void test_gemma4_ple_unsliceable_2d_model_proj()
{
	const uint32_t V = 64u, D = 64u, NH = 4u, KVH = 1u, HD = 16u, DFF = 64u, L = 2u,
		       PLE_D = 16u;
	const uint32_t PLE_TOTAL =
		L * PLE_D; /* 32 total rows (valid FITQ); rot_out=32 vs 16/layer -> Unsliceable */
	TempDir td("gemma4_ple_fused");
	std::mt19937 rng(9303u);

	FitqBuilder b;
	b.layers_pfx = "model.language_model.layers.";
	b.embed_name = "model.language_model.embed_tokens.weight";
	b.sidecar_files["config.json"] = R"({
		"model_type": "gemma4",
		"text_config": {
			"model_type": "gemma4_text",
			"vocab_size": 64,
			"hidden_size": 64,
			"num_hidden_layers": 2,
			"num_attention_heads": 4,
			"num_key_value_heads": 1,
			"head_dim": 16,
			"global_head_dim": 16,
			"num_global_key_value_heads": 1,
			"intermediate_size": 64,
			"sliding_window": 8,
			"layer_types": ["sliding_attention", "full_attention"],
			"rms_norm_eps": 1e-6,
			"rope_parameters": {
				"sliding_attention": {"rope_theta": 10000.0},
				"full_attention": {"rope_theta": 1000000.0}
			},
			"attention_k_eq_v": true,
			"hidden_size_per_layer_input": 16,
			"vocab_size_per_layer_input": 64,
			"tie_word_embeddings": true
		}
	})";

	b.add_int8row(b.embed_name, "embedding", V, D, rng, 0.02f);
	b.add_exact_f32("model.language_model.norm.weight", "norm", {D},
	                std::vector<float>(D, 1.0f));
	b.add_int8row("model.language_model.embed_tokens_per_layer.weight", "embedding", V,
	              PLE_TOTAL, rng, 0.02f);
	b.add_signs("s_d", D, 64u, rng);
	b.add_signs("s_ple", PLE_D, 16u, rng);
	b.add_signs("s_ff", DFF, 64u, rng);
	b.add_plain8("model.language_model.per_layer_model_projection.weight", "ple", PLE_TOTAL, D,
	             64u, 32u, "s_d", rng, 0.01f);
	b.add_exact_f32("model.language_model.per_layer_projection_norm.weight", "norm", {PLE_D},
	                std::vector<float>(PLE_D, 1.0f));

	for (uint32_t l = 0u; l < L; l++) {
		const std::string lp = b.layers_pfx + std::to_string(l) + ".";
		b.add_exact_f32(lp + "input_layernorm.weight", "norm", {D},
		                std::vector<float>(D, 1.0f));
		b.add_exact_f32(lp + "post_attention_layernorm.weight", "norm", {D},
		                std::vector<float>(D, 1.0f));
		b.add_exact_f32(lp + "pre_feedforward_layernorm.weight", "norm", {D},
		                std::vector<float>(D, 1.0f));
		b.add_exact_f32(lp + "post_feedforward_layernorm.weight", "norm", {D},
		                std::vector<float>(D, 1.0f));
		b.add_exact_f32(lp + "self_attn.q_norm.weight", "norm", {HD},
		                std::vector<float>(HD, 1.0f));
		b.add_exact_f32(lp + "self_attn.k_norm.weight", "norm", {HD},
		                std::vector<float>(HD, 1.0f));
		b.add_plain8(lp + "self_attn.q_proj.weight", "attn", NH * HD, D, 64u, 1u, "s_d",
		             rng);
		b.add_plain8(lp + "self_attn.k_proj.weight", "attn", KVH * HD, D, 64u, 1u, "s_d",
		             rng);
		if (l == 0u)
			b.add_plain8(lp + "self_attn.v_proj.weight", "attn", KVH * HD, D, 64u, 1u,
			             "s_d", rng);
		b.add_plain8(lp + "self_attn.o_proj.weight", "attn", D, NH * HD, 64u, 1u, "s_d",
		             rng);
		b.add_plain8(lp + "mlp.gate_proj.weight", "ffn", DFF, D, 64u, 1u, "s_d", rng);
		b.add_plain8(lp + "mlp.up_proj.weight", "ffn", DFF, D, 64u, 1u, "s_d", rng);
		b.add_plain8(lp + "mlp.down_proj.weight", "ffn", D, DFF, 64u, 1u, "s_ff", rng);
		b.add_plain8(lp + "per_layer_input_gate.weight", "ple", PLE_D, D, 64u, 1u, "s_d",
		             rng);
		b.add_plain8(lp + "per_layer_projection.weight", "ple", D, PLE_D, 16u, 1u, "s_ple",
		             rng);
		b.add_exact_f32(lp + "post_per_layer_input_norm.weight", "norm", {D},
		                std::vector<float>(D, 1.0f));
	}
	write_bytes(td.path / "model.fitq", b.build_bytes(td.path));

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0, err);
	ModelConfig cfg{};
	CHECK(store->parse_model_config(cfg, &err) == 0, err);
	CHECK(cfg.has_gemma4_ple(), "Gemma4 PLE must be active");

	/* Decode per_layer_model_proj.weight to F32 for the CPU reference so PR 2b stays standalone. */
	struct F32ProjOverlay final : ModelStore {
		const ModelStore &base;
		TensorView f32_tv{};
		std::vector<float> f32_data;
		F32ProjOverlay(const ModelStore &b, uint32_t K, uint32_t R) : base(b)
		{
			const TensorView *orig = b.find_tensor("per_layer_model_proj.weight");
			if (!orig)
				return;
			std::vector<std::vector<uint8_t>> psc;
			WeightBundle wb{};
			if (b.materialize_bundle(*orig, psc, wb) != 0)
				return;
			f32_data.resize(static_cast<size_t>(R) * K, 0.0f);
			for (uint32_t r = 0u; r < R; r++)
				dequant_weight_row(wb, r, K,
				                   f32_data.data() + static_cast<size_t>(r) * K);
			f32_tv = *orig;
			f32_tv.format = WeightFormat::GgmlBlock;
			f32_tv.type = GgmlType::F32;
			f32_tv.data = reinterpret_cast<const uint8_t *>(f32_data.data());
			f32_tv.nbytes = f32_data.size() * sizeof(float);
			f32_tv.bundle = WeightBundle{};
		}
		bool is_open() const override
		{
			return base.is_open();
		}
		size_t file_size() const override
		{
			return base.file_size();
		}
		size_t shard_count() const override
		{
			return base.shard_count();
		}
		const TensorView *find_tensor(const std::string &nm) const override
		{
			return (nm == "per_layer_model_proj.weight" && !f32_data.empty())
			               ? &f32_tv
			               : base.find_tensor(nm);
		}
		void for_each_tensor(
			const std::function<void(const std::string &, const TensorView &)> &fn)
			const override
		{
			base.for_each_tensor([&](const std::string &nm, const TensorView &tv) {
				fn(nm, nm == "per_layer_model_proj.weight" ? f32_tv : tv);
			});
		}
		int parse_model_config(ModelConfig &c, std::string *e) const override
		{
			return base.parse_model_config(c, e);
		}
		int materialize_tensor(const TensorView &tv, std::vector<uint8_t> &sc,
		                       const uint8_t **p, size_t *nb, std::string *e) const override
		{
			if (tv.name == "per_layer_model_proj.weight" && !f32_data.empty()) {
				*p = f32_tv.data;
				*nb = f32_tv.nbytes;
				return 0;
			}
			return base.materialize_tensor(tv, sc, p, nb, e);
		}
		int materialize_bundle(const TensorView &tv, std::vector<std::vector<uint8_t>> &psc,
		                       WeightBundle &wb, std::string *e) const override
		{
			if (tv.name == "per_layer_model_proj.weight" && !f32_data.empty())
				return ModelStore::materialize_bundle(f32_tv, psc, wb, e);
			return base.materialize_bundle(tv, psc, wb, e);
		}
	};
	F32ProjOverlay cpu_store(*store, D, PLE_TOTAL);

	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu && mtl, "create backends");
	CHECK(cpu->load_model(cpu_store, cfg, 0u, L, true, true) == 0, "cpu load Gemma4 PLE");
	CHECK(mtl->load_model(*store, cfg, 0u, L, true, true) == 0,
	      "metal load unsliceable Gemma4 PLE");
	CHECK(cpu->alloc_state(64u) == 0 && mtl->alloc_state(64u) == 0, "alloc_state");

	const std::vector<int32_t> prefill = {2, 5, 9};
	const int32_t dec_tok = 11;
	std::vector<float> lc(V, 0.0f), lm(V, 0.0f);
	CHECK(cpu->set_ple_tokens_slot(0u, prefill.data(), 0u, 3u) == 0 &&
	              cpu->embed_tokens(prefill.data(), 3u) == 0 &&
	              cpu->run_layer_range(0u, L, 0u, 3u) == 0 &&
	              cpu->final_norm_and_lm_head(3u, true, lc.data()) == 0,
	      "cpu Gemma4 PLE prefill");
	CHECK(mtl->set_ple_tokens_slot(0u, prefill.data(), 0u, 3u) == 0 &&
	              mtl->embed_tokens(prefill.data(), 3u) == 0 &&
	              mtl->run_layer_range(0u, L, 0u, 3u) == 0 &&
	              mtl->final_norm_and_lm_head(3u, true, lm.data()) == 0,
	      "metal Gemma4 PLE prefill");
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(lc[i]) && std::isfinite(lm[i]) &&
		              std::fabs(lc[i] - lm[i]) < 2e-3f,
		      "Gemma4 PLE prefill logits parity");
	}
	CHECK(cpu->set_ple_tokens_slot(0u, &dec_tok, 3u, 1u) == 0 &&
	              cpu->embed_tokens(&dec_tok, 1u) == 0 &&
	              cpu->run_layer_range(0u, L, 3u, 1u) == 0 &&
	              cpu->final_norm_and_lm_head(1u, true, lc.data()) == 0,
	      "cpu Gemma4 PLE decode");
	CHECK(mtl->set_ple_tokens_slot(0u, &dec_tok, 3u, 1u) == 0 &&
	              mtl->embed_tokens(&dec_tok, 1u) == 0 &&
	              mtl->run_layer_range(0u, L, 3u, 1u) == 0 &&
	              mtl->final_norm_and_lm_head(1u, true, lm.data()) == 0,
	      "metal Gemma4 PLE decode");
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(lc[i]) && std::isfinite(lm[i]) &&
		              std::fabs(lc[i] - lm[i]) < 2e-3f,
		      "Gemma4 PLE decode logits parity");
	}
	std::printf("[PASS] gemma4_ple_unsliceable_2d_model_proj\n");
}

} /* namespace */

int main()
{
	@autoreleasepool {
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		if (dev == nil) {
			std::printf("[SKIP] test_metal_slice_plan_admission: no Metal device "
			            "available\n");
			return 0;
		}
		id<MTLCommandQueue> queue = [dev newCommandQueue];
		id<MTLLibrary> lib31 = compile_metal31_library(dev);
		if (queue == nil || lib31 == nil) {
			if (lib31 != nil)
				[lib31 release];
			if (queue != nil)
				[queue release];
			[dev release];
			return 1;
		}
		test_registry_supports_embed(dev, lib31);
		test_upfront_embed_admission();
		test_modernbert_unsliceable_wqkv_and_lora();
		test_gemma4_ple_unsliceable_2d_model_proj();
		[lib31 release];
		[queue release];
		[dev release];
	}
	if (g_fails != 0) {
		std::fprintf(stderr, "test_metal_slice_plan_admission: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_metal_slice_plan_admission: ALL TESTS PASSED\n");
	return 0;
}
