/*
 * Cinder: tests/test_engine_lora_metal.mm
 *
 * Live Apple Silicon Metal 3.1 / Metal 4 parity and lifecycle tests for runtime LoRA:
 *   1. Direct kernel verification of lora_project_a_f16 & lora_project_b_add_f16
 *      (rank up to 2048, arbitrary n_tokens, non-zero x/y_byte_offset, out_offset < out_stride,
 *      and zero out-of-bounds writes).
 *   2. Synthetic BF16 Qwen3 dense model + 2 stacked adapters (HF PEFT + MLX-LM targeting
 *      attention, FFN, and lm_head): MetalBackend (Auto, Scalar, Wmma, Mpp) vs CpuRefBackend
 *      for prefill (n=8) + decode (n=1), plus project_hidden_to_logits(), deactivation
 *      bit-exact restoration, and unload (-ENOENT) lifecycle checks.
 *   3. Runtime LoRA over quantized base weights (ISQ Q8_0 and Mlx4) vs CpuRefBackend.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "quant/ggml_dequant.h"
#include "base/json.h"
#include "formats/lora.h"
#include "metal_ops_embedded.inc"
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
		std::snprintf(tmpl, sizeof(tmpl), "/tmp/cinder_lora_metal_%s_%d_XXXXXX", tag,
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

uint16_t f32_to_bf16_bits(float v)
{
	uint32_t u = 0u;
	std::memcpy(&u, &v, sizeof(u));
	if ((u & 0x7F800000u) == 0x7F800000u)
		return static_cast<uint16_t>((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
	uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
	return static_cast<uint16_t>((u + round_bias) >> 16);
}

struct SfTensor {
	std::string name;
	std::string dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> bytes;
};

void add_bf16_tensor(std::vector<SfTensor> &list, const std::string &name,
                     std::vector<uint64_t> shape, const std::vector<float> &vals)
{
	SfTensor t;
	t.name = name;
	t.dtype = "BF16";
	t.shape = std::move(shape);
	t.bytes.resize(vals.size() * 2u);
	for (size_t i = 0u; i < vals.size(); i++) {
		uint16_t b = f32_to_bf16_bits(vals[i]);
		std::memcpy(t.bytes.data() + i * 2u, &b, 2u);
	}
	list.push_back(std::move(t));
}

void add_f32_tensor(std::vector<SfTensor> &list, const std::string &name,
                    std::vector<uint64_t> shape, const std::vector<float> &vals)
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
	uint64_t hdr_len = hdr_str.size();
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(reinterpret_cast<const char *>(&hdr_len), 8);
	f.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
	for (const SfTensor &t : tensors)
		f.write(reinterpret_cast<const char *>(t.bytes.data()),
		        static_cast<std::streamsize>(t.bytes.size()));
}

void write_minimal_tokenizer(const fs::path &dir, uint32_t vocab_size)
{
	JsonValue vocab = JsonValue::make_object();
	vocab["<pad>"] = 0;
	vocab["<eos>"] = 1;
	vocab["<bos>"] = 2;
	for (uint32_t i = 3u; i < vocab_size; i++)
		vocab["tok" + std::to_string(i)] = static_cast<int64_t>(i);
	JsonValue model = JsonValue::make_object();
	model["type"] = "BPE";
	model["vocab"] = std::move(vocab);
	model["merges"] = JsonValue::make_array();
	JsonValue added = JsonValue::make_array();
	auto add_tok = [&](int64_t id, const char *content) {
		JsonValue o = JsonValue::make_object();
		o["id"] = id;
		o["content"] = content;
		o["special"] = true;
		added.push_back(std::move(o));
	};
	add_tok(1, "<eos>");
	add_tok(2, "<bos>");
	JsonValue root = JsonValue::make_object();
	root["model"] = std::move(model);
	root["added_tokens"] = std::move(added);
	write_text(dir / "tokenizer.json", json_stringify(root));
}

std::vector<float> transpose_2d(const std::vector<float> &m, uint32_t R, uint32_t C)
{
	std::vector<float> out(m.size());
	for (uint32_t r = 0u; r < R; r++)
		for (uint32_t c = 0u; c < C; c++)
			out[static_cast<size_t>(c) * R + r] = m[static_cast<size_t>(r) * C + c];
	return out;
}

struct ParityErr {
	double max_abs = 0.0;
	double rel_l2 = 0.0;
	bool finite = true;
};

ParityErr compare_logits(const std::vector<float> &got, const std::vector<float> &ref)
{
	ParityErr e;
	double num = 0.0;
	double den = 0.0;
	for (size_t i = 0u; i < ref.size(); i++) {
		if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
			e.finite = false;
			return e;
		}
		const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
		e.max_abs = std::max(e.max_abs, std::fabs(d));
		num += d * d;
		den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
	}
	e.rel_l2 = (den > 1e-18) ? std::sqrt(num / den) : std::sqrt(num);
	return e;
}

const char *path_name(MatmulPath p)
{
	switch (p) {
	case MatmulPath::Auto:
		return "auto";
	case MatmulPath::Scalar:
		return "scalar";
	case MatmulPath::Wmma:
		return "wmma";
	case MatmulPath::Mpp:
		return "mpp";
	}
	return "unknown";
}

struct LoraProjectAParams {
	uint64_t x_byte_offset;
	uint32_t in_dim;
	uint32_t rank;
	uint32_t n_tokens;
	uint32_t pad0;
	uint32_t pad1;
	uint32_t pad2;
};

struct LoraProjectBParams {
	uint64_t y_byte_offset;
	uint32_t out_stride;
	uint32_t out_offset;
	uint32_t out_dim;
	uint32_t rank;
	uint32_t n_tokens;
	float eff_scale;
};

void test_metal_lora_kernels_direct()
{
	@autoreleasepool {
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		CHECK(dev != nil, "MTLCreateSystemDefaultDevice");

		NSString *src = [NSString stringWithUTF8String:reinterpret_cast<const char *>(
								       kEmbeddedMetalOpsSource)];
		CHECK(src != nil, "embedded MSL source");
		MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
		opts.languageVersion = MTLLanguageVersion3_1;
		NSError *ns_err = nil;
		id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&ns_err];
		[opts release];
		CHECK(lib != nil, "compile embedded MSL library");

		id<MTLFunction> fn_a = [lib newFunctionWithName:@"lora_project_a_f16"];
		id<MTLFunction> fn_b = [lib newFunctionWithName:@"lora_project_b_add_f16"];
		CHECK(fn_a != nil && fn_b != nil,
		      "find lora_project_a_f16 and lora_project_b_add_f16");

		id<MTLComputePipelineState> pso_a =
			[dev newComputePipelineStateWithFunction:fn_a error:&ns_err];
		id<MTLComputePipelineState> pso_b =
			[dev newComputePipelineStateWithFunction:fn_b error:&ns_err];
		[fn_a release];
		[fn_b release];
		CHECK(pso_a != nil && pso_b != nil, "create LoRA PSOs");

		id<MTLCommandQueue> queue = [dev newCommandQueue];
		CHECK(queue != nil, "newCommandQueue");

		struct Case {
			uint32_t n_tokens;
			uint32_t in_dim;
			uint32_t rank;
			uint32_t out_dim;
			uint32_t out_offset;
			uint32_t out_stride;
			uint32_t x_lead_floats;
			uint32_t y_lead_floats;
			float eff_scale;
		};
		const Case cases[] = {
			{1u, 65u, 17u, 53u, 0u, 53u, 0u, 0u, 1.25f},
			{7u, 97u, 2048u, 113u, 19u, 160u, 16u, 12u, -0.75f},
			{13u, 128u, 64u, 96u, 32u, 128u, 8u, 20u, 2.0f},
		};

		std::mt19937 rng(778899u);
		std::normal_distribution<float> dist(0.0f, 0.25f);
		constexpr uint32_t kSentinelBits = 0xDEADBEEFu;

		for (const Case &tc : cases) {
			const uint32_t tail_rows = 3u;
			std::vector<float> x_vals(static_cast<size_t>(tc.n_tokens) * tc.in_dim);
			for (float &v : x_vals)
				v = dist(rng);

			std::vector<uint16_t> a_f16(static_cast<size_t>(tc.rank) * tc.in_dim);
			std::vector<float> a_f32(a_f16.size());
			for (size_t i = 0u; i < a_f16.size(); i++) {
				a_f16[i] = f32_to_f16(dist(rng) * 0.2f);
				a_f32[i] = f16_to_f32(a_f16[i]);
			}

			std::vector<uint16_t> b_f16(static_cast<size_t>(tc.out_dim) * tc.rank);
			std::vector<float> b_f32(b_f16.size());
			for (size_t i = 0u; i < b_f16.size(); i++) {
				b_f16[i] = f32_to_f16(dist(rng) * 0.2f);
				b_f32[i] = f16_to_f32(b_f16[i]);
			}

			std::vector<float> x_host(tc.x_lead_floats + x_vals.size(), 999.0f);
			std::memcpy(x_host.data() + tc.x_lead_floats, x_vals.data(),
			            x_vals.size() * sizeof(float));

			const size_t y_body_floats =
				static_cast<size_t>(tc.n_tokens + tail_rows) * tc.out_stride;
			std::vector<uint32_t> y_bits(tc.y_lead_floats + y_body_floats,
			                             kSentinelBits);
			std::vector<float> y_ref(static_cast<size_t>(tc.n_tokens) * tc.out_stride,
			                         0.0f);
			for (uint32_t t = 0u; t < tc.n_tokens; t++) {
				for (uint32_t o = 0u; o < tc.out_dim; o++) {
					const float init_val = dist(rng);
					const size_t idx = static_cast<size_t>(t) * tc.out_stride +
					                   tc.out_offset + o;
					y_ref[idx] = init_val;
					std::memcpy(&y_bits[tc.y_lead_floats + idx], &init_val,
					            sizeof(float));
				}
			}

			lora_add_residual_cpu(x_vals.data(), tc.n_tokens, tc.in_dim, a_f32.data(),
			                      b_f32.data(), tc.rank, tc.out_dim, tc.out_stride,
			                      tc.out_offset, tc.eff_scale, y_ref.data());

			id<MTLBuffer> x_buf = [dev newBufferWithBytes:x_host.data()
							       length:x_host.size() * sizeof(float)
							      options:MTLResourceStorageModeShared];
			id<MTLBuffer> a_buf =
				[dev newBufferWithBytes:a_f16.data()
						 length:a_f16.size() * sizeof(uint16_t)
						options:MTLResourceStorageModeShared];
			id<MTLBuffer> tmp_buf =
				[dev newBufferWithLength:static_cast<size_t>(tc.n_tokens) *
							 tc.rank * sizeof(float)
						 options:MTLResourceStorageModeShared];
			id<MTLBuffer> b_buf =
				[dev newBufferWithBytes:b_f16.data()
						 length:b_f16.size() * sizeof(uint16_t)
						options:MTLResourceStorageModeShared];
			id<MTLBuffer> y_buf =
				[dev newBufferWithBytes:y_bits.data()
						 length:y_bits.size() * sizeof(uint32_t)
						options:MTLResourceStorageModeShared];
			CHECK(x_buf && a_buf && tmp_buf && b_buf && y_buf,
			      "alloc kernel test bufs");

			id<MTLCommandBuffer> cb = [queue commandBuffer];
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

			LoraProjectAParams pa{};
			pa.x_byte_offset = static_cast<uint64_t>(tc.x_lead_floats) * sizeof(float);
			pa.in_dim = tc.in_dim;
			pa.rank = tc.rank;
			pa.n_tokens = tc.n_tokens;
			[enc setComputePipelineState:pso_a];
			[enc setBuffer:x_buf offset:0 atIndex:0];
			[enc setBuffer:a_buf offset:0 atIndex:1];
			[enc setBuffer:tmp_buf offset:0 atIndex:2];
			[enc setBytes:&pa length:sizeof(pa) atIndex:3];
			[enc dispatchThreadgroups:MTLSizeMake((tc.rank + 3u) / 4u,
			                                      (tc.n_tokens + 3u) / 4u, 1u)
				threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

			LoraProjectBParams pb{};
			pb.y_byte_offset = static_cast<uint64_t>(tc.y_lead_floats) * sizeof(float);
			pb.out_stride = tc.out_stride;
			pb.out_offset = tc.out_offset;
			pb.out_dim = tc.out_dim;
			pb.rank = tc.rank;
			pb.n_tokens = tc.n_tokens;
			pb.eff_scale = tc.eff_scale;
			[enc setComputePipelineState:pso_b];
			[enc setBuffer:tmp_buf offset:0 atIndex:0];
			[enc setBuffer:b_buf offset:0 atIndex:1];
			[enc setBuffer:y_buf offset:0 atIndex:2];
			[enc setBytes:&pb length:sizeof(pb) atIndex:3];
			[enc dispatchThreadgroups:MTLSizeMake((tc.out_dim + 3u) / 4u,
			                                      (tc.n_tokens + 3u) / 4u, 1u)
				threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

			[enc endEncoding];
			[cb commit];
			[cb waitUntilCompleted];
			const bool ok_cb = ([cb status] == MTLCommandBufferStatusCompleted);

			const auto *got_bits = static_cast<const uint32_t *>([y_buf contents]);
			double max_abs = 0.0;
			bool oob_untouched = true;
			bool finite = true;
			for (size_t i = 0u; i < tc.y_lead_floats; i++) {
				if (got_bits[i] != kSentinelBits)
					oob_untouched = false;
			}
			for (uint32_t t = 0u; t < tc.n_tokens + tail_rows; t++) {
				for (uint32_t c = 0u; c < tc.out_stride; c++) {
					const size_t body_idx =
						static_cast<size_t>(t) * tc.out_stride + c;
					const bool in_target =
						(t < tc.n_tokens && c >= tc.out_offset &&
					         c < tc.out_offset + tc.out_dim);
					if (!in_target) {
						if (got_bits[tc.y_lead_floats + body_idx] !=
						    kSentinelBits)
							oob_untouched = false;
					} else {
						float gv = 0.0f;
						std::memcpy(&gv,
						            &got_bits[tc.y_lead_floats + body_idx],
						            sizeof(float));
						if (!std::isfinite(gv)) {
							finite = false;
						} else {
							max_abs = std::max<double>(
								max_abs,
								std::fabs(gv - y_ref[body_idx]));
						}
					}
				}
			}

			[x_buf release];
			[a_buf release];
			[tmp_buf release];
			[b_buf release];
			[y_buf release];

			CHECK(ok_cb, "LoRA direct kernel command buffer completed");
			CHECK(oob_untouched, "LoRA kernels must perform zero out-of-bounds writes");
			CHECK(finite && max_abs < 5e-3,
			      "LoRA direct kernel must match CPU FP32 reference");
		}

		[queue release];
		[pso_a release];
		[pso_b release];
		[lib release];
		[dev release];
	}
	std::printf("[PASS] metal_lora_kernels_direct (rank up to 2048, offsets, guard bands)\n");
}

struct SyntheticLoraSuite {
	TempDir base_dir{"base"};
	TempDir ad1_dir{"ad1"};
	TempDir ad2_dir{"ad2"};
	ModelConfig cfg{};
	LoraAdapter ad1;
	LoraAdapter ad2;
	uint32_t V = 64u, L = 2u, D = 128u, FF = 128u, NH = 4u, NKV = 2u, HD = 32u;
};

void build_synthetic_suite(SyntheticLoraSuite &s)
{
	std::mt19937 rng(20261214u);
	std::normal_distribution<float> wdist(0.0f, 0.06f);
	auto rand_vec = [&](size_t n) {
		std::vector<float> v(n);
		for (float &x : v)
			x = wdist(rng);
		return v;
	};
	auto rand_f16_exact = [&](size_t n) {
		std::vector<float> v(n);
		for (float &x : v)
			x = f16_to_f32(f32_to_f16(wdist(rng)));
		return v;
	};

	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"] = "qwen3";
	cfg["vocab_size"] = static_cast<int64_t>(s.V);
	cfg["num_hidden_layers"] = static_cast<int64_t>(s.L);
	cfg["hidden_size"] = static_cast<int64_t>(s.D);
	cfg["intermediate_size"] = static_cast<int64_t>(s.FF);
	cfg["num_attention_heads"] = static_cast<int64_t>(s.NH);
	cfg["num_key_value_heads"] = static_cast<int64_t>(s.NKV);
	cfg["head_dim"] = static_cast<int64_t>(s.HD);
	cfg["rms_norm_eps"] = 1e-6;
	cfg["rope_theta"] = 10000.0;
	cfg["max_position_embeddings"] = 2048;
	cfg["bos_token_id"] = 2;
	cfg["eos_token_id"] = 1;
	cfg["tie_word_embeddings"] = false;
	write_text(s.base_dir.path / "config.json", json_stringify(cfg));
	write_minimal_tokenizer(s.base_dir.path, s.V);

	std::vector<SfTensor> ts;
	add_bf16_tensor(ts, "model.embed_tokens.weight", {s.V, s.D}, rand_vec(s.V * s.D));
	add_bf16_tensor(ts, "model.norm.weight", {s.D}, std::vector<float>(s.D, 1.0f));
	add_bf16_tensor(ts, "lm_head.weight", {s.V, s.D}, rand_vec(s.V * s.D));
	for (uint32_t l = 0u; l < s.L; l++) {
		const std::string lp = "model.layers." + std::to_string(l) + ".";
		add_bf16_tensor(ts, lp + "input_layernorm.weight", {s.D},
		                std::vector<float>(s.D, 1.0f));
		add_bf16_tensor(ts, lp + "post_attention_layernorm.weight", {s.D},
		                std::vector<float>(s.D, 1.0f));
		add_bf16_tensor(ts, lp + "self_attn.q_norm.weight", {s.HD},
		                std::vector<float>(s.HD, 1.0f));
		add_bf16_tensor(ts, lp + "self_attn.k_norm.weight", {s.HD},
		                std::vector<float>(s.HD, 1.0f));
		add_bf16_tensor(ts, lp + "self_attn.q_proj.weight", {s.NH * s.HD, s.D},
		                rand_vec(s.NH * s.HD * s.D));
		add_bf16_tensor(ts, lp + "self_attn.k_proj.weight", {s.NKV * s.HD, s.D},
		                rand_vec(s.NKV * s.HD * s.D));
		add_bf16_tensor(ts, lp + "self_attn.v_proj.weight", {s.NKV * s.HD, s.D},
		                rand_vec(s.NKV * s.HD * s.D));
		add_bf16_tensor(ts, lp + "self_attn.o_proj.weight", {s.D, s.NH * s.HD},
		                rand_vec(s.D * s.NH * s.HD));
		add_bf16_tensor(ts, lp + "mlp.gate_proj.weight", {s.FF, s.D}, rand_vec(s.FF * s.D));
		add_bf16_tensor(ts, lp + "mlp.up_proj.weight", {s.FF, s.D}, rand_vec(s.FF * s.D));
		add_bf16_tensor(ts, lp + "mlp.down_proj.weight", {s.D, s.FF}, rand_vec(s.D * s.FF));
	}
	write_safetensors_file(s.base_dir.path / "model.safetensors", ts);

	/* Adapter 1: HF PEFT (alpha=6, r=4 -> base_scale=1.5), targeting attn, FFN, lm_head */
	const uint32_t R1 = 4u;
	std::vector<SfTensor> peft_ts;
	for (uint32_t l = 0u; l < s.L; l++) {
		const std::string lp = "model.layers." + std::to_string(l) + ".";
		struct TargetDims {
			std::string stem;
			uint32_t out_d;
			uint32_t in_d;
		};
		const TargetDims tlist[] = {
			{lp + "self_attn.q_proj", s.NH * s.HD, s.D},
			{lp + "self_attn.v_proj", s.NKV * s.HD, s.D},
			{lp + "self_attn.o_proj", s.D, s.NH * s.HD},
			{lp + "mlp.gate_proj", s.FF, s.D},
			{lp + "mlp.down_proj", s.D, s.FF},
		};
		for (const auto &td : tlist) {
			add_f32_tensor(peft_ts, "base_model.model." + td.stem + ".lora_A.weight",
			               {R1, td.in_d}, rand_f16_exact(R1 * td.in_d));
			add_f32_tensor(peft_ts, "base_model.model." + td.stem + ".lora_B.weight",
			               {td.out_d, R1}, rand_f16_exact(td.out_d * R1));
		}
	}
	add_f32_tensor(peft_ts, "base_model.model.lm_head.lora_A.weight", {R1, s.D},
	               rand_f16_exact(R1 * s.D));
	add_f32_tensor(peft_ts, "base_model.model.lm_head.lora_B.weight", {s.V, R1},
	               rand_f16_exact(s.V * R1));
	write_text(s.ad1_dir.path / "adapter_config.json",
	           R"({"peft_type":"LORA","r":4,"lora_alpha":6})");
	write_safetensors_file(s.ad1_dir.path / "adapter_model.safetensors", peft_ts);

	/* Adapter 2: MLX-LM (rank=2, scale=0.5), targeting layer 0 attn/FFN + lm_head */
	const uint32_t R2 = 2u;
	std::vector<SfTensor> mlx_ts;
	auto add_mlx = [&](const std::string &stem, uint32_t out_d, uint32_t in_d) {
		auto A = rand_f16_exact(R2 * in_d);
		auto B = rand_f16_exact(out_d * R2);
		add_f32_tensor(mlx_ts, stem + ".lora_a", {in_d, R2}, transpose_2d(A, R2, in_d));
		add_f32_tensor(mlx_ts, stem + ".lora_b", {R2, out_d}, transpose_2d(B, out_d, R2));
	};
	add_mlx("model.layers.0.self_attn.q_proj", s.NH * s.HD, s.D);
	add_mlx("model.layers.0.self_attn.k_proj", s.NKV * s.HD, s.D);
	add_mlx("model.layers.0.mlp.up_proj", s.FF, s.D);
	add_mlx("lm_head", s.V, s.D);
	write_text(s.ad2_dir.path / "adapter_config.json",
	           R"({"lora_parameters":{"rank":2,"scale":0.5}})");
	write_safetensors_file(s.ad2_dir.path / "adapters.safetensors", mlx_ts);

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(s.base_dir.path.string(), store, &err) == 0, err.c_str());
	CHECK(store->parse_model_config(s.cfg, &err) == 0, err.c_str());
	CHECK(load_lora_adapter(s.ad1_dir.path.string(), &s.cfg, s.ad1, &err) == 0, err.c_str());
	CHECK(load_lora_adapter(s.ad2_dir.path.string(), &s.cfg, s.ad2, &err) == 0, err.c_str());
}

void run_parity_for_store(const SyntheticLoraSuite &s, const ModelStore &store, const char *label,
                          bool test_lifecycle)
{
	const std::vector<int32_t> prefill_toks = {2, 5, 11, 17, 23, 31, 42, 55};
	const int32_t decode_tok = 19;
	const ActiveLoraBinding stack[2] = {{1u, 0.8f}, {2u, 1.4f}};
	static constexpr MatmulPath kPaths[] = {
		MatmulPath::Auto,
		MatmulPath::Scalar,
		MatmulPath::Wmma,
		MatmulPath::Mpp,
	};

	std::string err;
	auto cpu = create_cpu_backend();
	CHECK(cpu->load_model(store, s.cfg, 0u, s.L, true, true) == 0, "cpu load");
	CHECK(cpu->alloc_state(32u) == 0, "cpu alloc_state");

	std::vector<float> cpu_base_p(s.V, 0.0f);
	CHECK(cpu->embed_tokens(prefill_toks.data(), prefill_toks.size()) == 0 &&
	              cpu->run_layer_range(0u, s.L, 0u, prefill_toks.size()) == 0 &&
	              cpu->final_norm_and_lm_head(prefill_toks.size(), true, cpu_base_p.data()) ==
	                      0,
	      "cpu base prefill");

	auto *cpu_lora = cpu->lora_capability();
	auto *cpu_scope = cpu->scope_capability();
	CHECK(cpu_lora != nullptr && cpu_scope != nullptr, "CPU capabilities expected");
	CHECK(cpu_lora->load_lora_adapter(1u, s.ad1, &err) == 0, err.c_str());
	CHECK(cpu_lora->load_lora_adapter(2u, s.ad2, &err) == 0, err.c_str());
	CHECK(cpu_lora->set_active_loras(stack, 2u) == 0, "cpu activate LoRAs");
	cpu->reset_state();

	std::vector<float> cpu_lora_p(s.V, 0.0f), cpu_lora_d(s.V, 0.0f);
	CHECK(cpu->embed_tokens(prefill_toks.data(), prefill_toks.size()) == 0 &&
	              cpu->run_layer_range(0u, s.L, 0u, prefill_toks.size()) == 0 &&
	              cpu->final_norm_and_lm_head(prefill_toks.size(), true, cpu_lora_p.data()) ==
	                      0,
	      "cpu lora prefill");
	CHECK(cpu->embed_tokens(&decode_tok, 1u) == 0 &&
	              cpu->run_layer_range(0u, s.L, prefill_toks.size(), 1u) == 0 &&
	              cpu->final_norm_and_lm_head(1u, true, cpu_lora_d.data()) == 0,
	      "cpu lora decode");

	double cpu_shift = 0.0;
	for (uint32_t i = 0u; i < s.V; i++)
		cpu_shift = std::max<double>(cpu_shift, std::fabs(cpu_lora_p[i] - cpu_base_p[i]));
	CHECK(cpu_shift > 1e-3, "LoRA must shift logits substantially relative to base");

	std::vector<float> hidden_probe(3u * s.D, 0.0f);
	for (size_t i = 0u; i < hidden_probe.size(); i++)
		hidden_probe[i] = 0.1f * std::sin(static_cast<float>(i) * 0.37f);
	std::vector<float> cpu_proj(3u * s.V, 0.0f);
	CHECK(cpu_scope->project_hidden_to_logits(hidden_probe.data(), 3u, cpu_proj.data()) == 0,
	      "cpu project_hidden_to_logits");

	for (MatmulPath mp : kPaths) {
		auto mtl = create_metal_backend(nullptr);
		CHECK(mtl != nullptr, "create_metal_backend");
		const int mrc = mtl->set_matmul_path(mp);
		if (mp == MatmulPath::Mpp && mrc == -ENOTSUP)
			continue;
		CHECK(mrc == 0, "set_matmul_path");
		CHECK(mtl->load_model(store, s.cfg, 0u, s.L, true, true) == 0, "metal load");
		CHECK(mtl->alloc_state(32u) == 0, "metal alloc_state");

		std::vector<float> mtl_base_p(s.V, 0.0f), mtl_base_d(s.V, 0.0f);
		CHECK(mtl->embed_tokens(prefill_toks.data(), prefill_toks.size()) == 0 &&
		              mtl->run_layer_range(0u, s.L, 0u, prefill_toks.size()) == 0 &&
		              mtl->final_norm_and_lm_head(prefill_toks.size(), true,
		                                          mtl_base_p.data()) == 0,
		      "metal base prefill");
		CHECK(mtl->embed_tokens(&decode_tok, 1u) == 0 &&
		              mtl->run_layer_range(0u, s.L, prefill_toks.size(), 1u) == 0 &&
		              mtl->final_norm_and_lm_head(1u, true, mtl_base_d.data()) == 0,
		      "metal base decode");

		auto *mtl_lora = mtl->lora_capability();
		auto *mtl_scope = mtl->scope_capability();
		CHECK(mtl_lora != nullptr && mtl_scope != nullptr, "Metal capabilities expected");
		CHECK(mtl_lora->load_lora_adapter(1u, s.ad1, &err) == 0, err.c_str());
		CHECK(mtl_lora->load_lora_adapter(2u, s.ad2, &err) == 0, err.c_str());
		CHECK(mtl_lora->set_active_loras(stack, 2u) == 0, "metal activate LoRAs");
		mtl->reset_state();

		std::vector<float> mtl_lora_p(s.V, 0.0f), mtl_lora_d(s.V, 0.0f);
		CHECK(mtl->embed_tokens(prefill_toks.data(), prefill_toks.size()) == 0 &&
		              mtl->run_layer_range(0u, s.L, 0u, prefill_toks.size()) == 0 &&
		              mtl->final_norm_and_lm_head(prefill_toks.size(), true,
		                                          mtl_lora_p.data()) == 0,
		      "metal lora prefill");
		CHECK(mtl->embed_tokens(&decode_tok, 1u) == 0 &&
		              mtl->run_layer_range(0u, s.L, prefill_toks.size(), 1u) == 0 &&
		              mtl->final_norm_and_lm_head(1u, true, mtl_lora_d.data()) == 0,
		      "metal lora decode");

		const ParityErr ep = compare_logits(mtl_lora_p, cpu_lora_p);
		const ParityErr ed = compare_logits(mtl_lora_d, cpu_lora_d);
		const double max_rel = (mp == MatmulPath::Scalar) ? 2e-3 : 1e-2;
		if (!ep.finite || !ed.finite || ep.rel_l2 > max_rel || ed.rel_l2 > max_rel) {
			std::fprintf(stderr,
			             "[FAIL] %s path=%s: prefill(fin=%d rel=%.5g abs=%.5g) "
			             "decode(fin=%d rel=%.5g abs=%.5g) limit=%.5g\n",
			             label, path_name(mp), ep.finite ? 1 : 0, ep.rel_l2, ep.max_abs,
			             ed.finite ? 1 : 0, ed.rel_l2, ed.max_abs, max_rel);
			g_fails++;
		}

		std::vector<float> mtl_proj(3u * s.V, 0.0f);
		CHECK(mtl_scope->project_hidden_to_logits(hidden_probe.data(), 3u,
		                                          mtl_proj.data()) == 0,
		      "metal project_hidden_to_logits");
		const ParityErr eproj = compare_logits(mtl_proj, cpu_proj);
		if (!eproj.finite || eproj.rel_l2 > max_rel) {
			std::fprintf(stderr,
			             "[FAIL] %s path=%s project_hidden_to_logits: "
			             "fin=%d rel=%.5g abs=%.5g limit=%.5g\n",
			             label, path_name(mp), eproj.finite ? 1 : 0, eproj.rel_l2,
			             eproj.max_abs, max_rel);
			g_fails++;
		}

		if (test_lifecycle && mp == MatmulPath::Auto) {
			/* Deactivation must restore exact base logits bit-for-bit. */
			CHECK(mtl_lora->set_active_loras(nullptr, 0u) == 0,
			      "metal deactivate LoRAs");
			mtl->reset_state();
			std::vector<float> restored_p(s.V, 0.0f), restored_d(s.V, 0.0f);
			CHECK(mtl->embed_tokens(prefill_toks.data(), prefill_toks.size()) == 0 &&
			              mtl->run_layer_range(0u, s.L, 0u, prefill_toks.size()) == 0 &&
			              mtl->final_norm_and_lm_head(prefill_toks.size(), true,
			                                          restored_p.data()) == 0,
			      "metal restored prefill");
			CHECK(mtl->embed_tokens(&decode_tok, 1u) == 0 &&
			              mtl->run_layer_range(0u, s.L, prefill_toks.size(), 1u) == 0 &&
			              mtl->final_norm_and_lm_head(1u, true, restored_d.data()) == 0,
			      "metal restored decode");
			for (uint32_t i = 0u; i < s.V; i++) {
				CHECK(restored_p[i] == mtl_base_p[i],
				      "deactivated prefill must match base bit-for-bit");
				CHECK(restored_d[i] == mtl_base_d[i],
				      "deactivated decode must match base bit-for-bit");
			}

			/* Unload removes adapter 1 and rejects reactivation with -ENOENT. */
			mtl_lora->unload_lora_adapter(1u);
			CHECK(mtl_lora->set_active_loras(stack, 2u) == -ENOENT,
			      "reactivating unloaded adapter must return -ENOENT");

			/* Adapter 2 alone still works and matches CPU with adapter 2 alone. */
			CHECK(cpu_lora->set_active_loras(&stack[1], 1u) == 0, "cpu ad2 only");
			CHECK(mtl_lora->set_active_loras(&stack[1], 1u) == 0, "metal ad2 only");
			cpu->reset_state();
			mtl->reset_state();
			std::vector<float> cpu_a2(s.V, 0.0f), mtl_a2(s.V, 0.0f);
			CHECK(cpu->embed_tokens(prefill_toks.data(), prefill_toks.size()) == 0 &&
			              cpu->run_layer_range(0u, s.L, 0u, prefill_toks.size()) == 0 &&
			              cpu->final_norm_and_lm_head(prefill_toks.size(), true,
			                                          cpu_a2.data()) == 0,
			      "cpu ad2 prefill");
			CHECK(mtl->embed_tokens(prefill_toks.data(), prefill_toks.size()) == 0 &&
			              mtl->run_layer_range(0u, s.L, 0u, prefill_toks.size()) == 0 &&
			              mtl->final_norm_and_lm_head(prefill_toks.size(), true,
			                                          mtl_a2.data()) == 0,
			      "metal ad2 prefill");
			const ParityErr ea2 = compare_logits(mtl_a2, cpu_a2);
			CHECK(ea2.finite && ea2.rel_l2 < 1e-2,
			      "single remaining adapter matches CPU after peer unload");

			/* Shape mismatch validation returns -EINVAL. */
			LoraAdapter bad = s.ad2;
			bad.tensors[0].in_dim += 16u;
			bad.tensors[0].a_f16.resize(static_cast<size_t>(bad.tensors[0].rank) *
			                            bad.tensors[0].in_dim);
			CHECK(mtl_lora->load_lora_adapter(99u, bad, &err) == -EINVAL,
			      "mismatched LoRA shape must fail with -EINVAL");
		}
	}
	std::printf("[PASS] metal_lora_parity_%s (Scalar/Wmma/Mpp/Auto%s)\n", label,
	            test_lifecycle ? " + lifecycle" : "");
}

void test_metal_lora_unloaded_rejects(const LoraAdapter &ad)
{
	std::string err;
	auto mtl_empty = create_metal_backend(nullptr);
	CHECK(mtl_empty != nullptr, "create_metal_backend");
	CHECK(mtl_empty->lora_capability() != nullptr &&
	              mtl_empty->lora_capability()->load_lora_adapter(1u, ad, &err) == -EINVAL,
	      "load_lora_adapter before load_model must fail with -EINVAL");
	CHECK(err.find("before loading a base model") != std::string::npos,
	      "unloaded error message should mention missing base model");
	std::printf("[PASS] metal_lora_unloaded_rejects\n");
}

void test_metal_lora_fused_causal()
{
	std::mt19937 rng(20261215u);
	std::normal_distribution<float> wdist(0.0f, 0.06f);
	auto rand_vec = [&](size_t n) {
		std::vector<float> v(n);
		for (float &x : v)
			x = wdist(rng);
		return v;
	};
	auto rand_f16_exact = [&](size_t n) {
		std::vector<float> v(n);
		for (float &x : v)
			x = f16_to_f32(f32_to_f16(wdist(rng)));
		return v;
	};

	SyntheticLoraSuite s;
	const uint32_t q_dim = s.NH * s.HD;
	const uint32_t kv_dim = s.NKV * s.HD;
	const uint32_t qkv_dim = q_dim + 2u * kv_dim;

	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"] = "qwen3";
	cfg["vocab_size"] = static_cast<int64_t>(s.V);
	cfg["num_hidden_layers"] = static_cast<int64_t>(s.L);
	cfg["hidden_size"] = static_cast<int64_t>(s.D);
	cfg["intermediate_size"] = static_cast<int64_t>(s.FF);
	cfg["num_attention_heads"] = static_cast<int64_t>(s.NH);
	cfg["num_key_value_heads"] = static_cast<int64_t>(s.NKV);
	cfg["head_dim"] = static_cast<int64_t>(s.HD);
	cfg["rms_norm_eps"] = 1e-6;
	cfg["rope_theta"] = 10000.0;
	cfg["max_position_embeddings"] = 2048;
	cfg["bos_token_id"] = 2;
	cfg["eos_token_id"] = 1;
	cfg["tie_word_embeddings"] = false;
	write_text(s.base_dir.path / "config.json", json_stringify(cfg));
	write_minimal_tokenizer(s.base_dir.path, s.V);

	std::vector<SfTensor> ts;
	add_bf16_tensor(ts, "model.embed_tokens.weight", {s.V, s.D}, rand_vec(s.V * s.D));
	add_bf16_tensor(ts, "model.norm.weight", {s.D}, std::vector<float>(s.D, 1.0f));
	add_bf16_tensor(ts, "lm_head.weight", {s.V, s.D}, rand_vec(s.V * s.D));
	for (uint32_t l = 0u; l < s.L; l++) {
		const std::string lp = "model.layers." + std::to_string(l) + ".";
		add_bf16_tensor(ts, lp + "input_layernorm.weight", {s.D},
		                std::vector<float>(s.D, 1.0f));
		add_bf16_tensor(ts, lp + "post_attention_layernorm.weight", {s.D},
		                std::vector<float>(s.D, 1.0f));
		add_bf16_tensor(ts, lp + "self_attn.q_norm.weight", {s.HD},
		                std::vector<float>(s.HD, 1.0f));
		add_bf16_tensor(ts, lp + "self_attn.k_norm.weight", {s.HD},
		                std::vector<float>(s.HD, 1.0f));
		add_bf16_tensor(ts, lp + "self_attn.qkv_proj.weight", {qkv_dim, s.D},
		                rand_vec(qkv_dim * s.D));
		add_bf16_tensor(ts, lp + "self_attn.o_proj.weight", {s.D, q_dim},
		                rand_vec(s.D * q_dim));
		add_bf16_tensor(ts, lp + "mlp.gate_up_proj.weight", {2u * s.FF, s.D},
		                rand_vec(2u * s.FF * s.D));
		add_bf16_tensor(ts, lp + "mlp.down_proj.weight", {s.D, s.FF}, rand_vec(s.D * s.FF));
	}
	write_safetensors_file(s.base_dir.path / "model.safetensors", ts);

	/* Adapter 1: separate LoRA targets resolving onto fused attn_qkv and ffn_gate_up with out_offset. */
	const uint32_t R1 = 4u;
	std::vector<SfTensor> ad1_ts;
	for (uint32_t l = 0u; l < s.L; l++) {
		const std::string lp = "model.layers." + std::to_string(l) + ".";
		struct TargetDims {
			std::string stem;
			uint32_t out_d;
			uint32_t in_d;
		};
		const TargetDims tlist[] = {
			{lp + "self_attn.q_proj", q_dim, s.D},
			{lp + "self_attn.k_proj", kv_dim, s.D},
			{lp + "self_attn.v_proj", kv_dim, s.D},
			{lp + "mlp.gate_proj", s.FF, s.D},
			{lp + "mlp.up_proj", s.FF, s.D},
		};
		for (const auto &td : tlist) {
			add_f32_tensor(ad1_ts, "base_model.model." + td.stem + ".lora_A.weight",
			               {R1, td.in_d}, rand_f16_exact(R1 * td.in_d));
			add_f32_tensor(ad1_ts, "base_model.model." + td.stem + ".lora_B.weight",
			               {td.out_d, R1}, rand_f16_exact(td.out_d * R1));
		}
	}
	write_text(s.ad1_dir.path / "adapter_config.json",
	           R"({"peft_type":"LORA","r":4,"lora_alpha":6})");
	write_safetensors_file(s.ad1_dir.path / "adapter_model.safetensors", ad1_ts);

	/* Adapter 2: direct fused LoRA targets (self_attn.qkv_proj + mlp.gate_up_proj). */
	const uint32_t R2 = 3u;
	std::vector<SfTensor> ad2_ts;
	for (uint32_t l = 0u; l < s.L; l++) {
		const std::string lp = "model.layers." + std::to_string(l) + ".";
		add_f32_tensor(ad2_ts,
		               "base_model.model." + lp + "self_attn.qkv_proj.lora_A.weight",
		               {R2, s.D}, rand_f16_exact(R2 * s.D));
		add_f32_tensor(ad2_ts,
		               "base_model.model." + lp + "self_attn.qkv_proj.lora_B.weight",
		               {qkv_dim, R2}, rand_f16_exact(qkv_dim * R2));
		add_f32_tensor(ad2_ts, "base_model.model." + lp + "mlp.gate_up_proj.lora_A.weight",
		               {R2, s.D}, rand_f16_exact(R2 * s.D));
		add_f32_tensor(ad2_ts, "base_model.model." + lp + "mlp.gate_up_proj.lora_B.weight",
		               {2u * s.FF, R2}, rand_f16_exact(2u * s.FF * R2));
	}
	write_text(s.ad2_dir.path / "adapter_config.json",
	           R"({"peft_type":"LORA","r":3,"lora_alpha":6})");
	write_safetensors_file(s.ad2_dir.path / "adapter_model.safetensors", ad2_ts);

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(s.base_dir.path.string(), store, &err) == 0, err.c_str());
	CHECK(store->parse_model_config(s.cfg, &err) == 0, err.c_str());
	CHECK(load_lora_adapter(s.ad1_dir.path.string(), &s.cfg, s.ad1, &err) == 0, err.c_str());
	CHECK(load_lora_adapter(s.ad2_dir.path.string(), &s.cfg, s.ad2, &err) == 0, err.c_str());

	run_parity_for_store(s, *store, "fused_causal", true);
}

void test_metal_lora_modernbert_split_qkv()
{
	std::mt19937 rng(20261216u);
	std::normal_distribution<float> wdist(0.0f, 0.06f);
	auto rand_vec = [&](size_t n) {
		std::vector<float> v(n);
		for (float &x : v)
			x = wdist(rng);
		return v;
	};
	auto rand_f16_exact = [&](size_t n) {
		std::vector<float> v(n);
		for (float &x : v)
			x = f16_to_f32(f32_to_f16(wdist(rng)));
		return v;
	};

	const uint32_t V = 64u, L = 2u, D = 128u, FF = 128u, NH = 4u, HD = 32u;
	TempDir base_dir{"mbert_base"};
	TempDir ad1_dir{"mbert_ad1"};
	TempDir ad2_dir{"mbert_ad2"};

	const std::string cfg_json = "{\n"
				     "\t\"model_type\": \"modernbert\",\n"
				     "\t\"architectures\": [\"ModernBertModel\"],\n"
				     "\t\"hidden_size\": 128,\n"
				     "\t\"num_hidden_layers\": 2,\n"
				     "\t\"num_attention_heads\": 4,\n"
				     "\t\"intermediate_size\": 128,\n"
				     "\t\"vocab_size\": 64,\n"
				     "\t\"max_position_embeddings\": 256,\n"
				     "\t\"norm_eps\": 1e-5,\n"
				     "\t\"global_rope_theta\": 160000.0,\n"
				     "\t\"local_rope_theta\": 10000.0,\n"
				     "\t\"global_attn_every_n_layers\": 2,\n"
				     "\t\"local_attention\": 16,\n"
				     "\t\"classifier_pooling\": \"mean\"\n"
				     "}";
	write_text(base_dir.path / "config.json", cfg_json);
	write_minimal_tokenizer(base_dir.path, V);

	std::vector<SfTensor> ts;
	add_bf16_tensor(ts, "model.embeddings.tok_embeddings.weight", {V, D}, rand_vec(V * D));
	add_bf16_tensor(ts, "model.embeddings.norm.weight", {D}, std::vector<float>(D, 1.0f));
	for (uint32_t l = 0u; l < L; l++) {
		const std::string lp = "model.layers." + std::to_string(l) + ".";
		if (l > 0u)
			add_bf16_tensor(ts, lp + "attn_norm.weight", {D},
			                std::vector<float>(D, 1.0f));
		add_bf16_tensor(ts, lp + "attn.Wqkv.weight", {3u * D, D}, rand_vec(3u * D * D));
		add_f32_tensor(ts, lp + "attn.Wqkv.bias", {3u * D}, rand_vec(3u * D));
		add_bf16_tensor(ts, lp + "attn.Wo.weight", {D, D}, rand_vec(D * D));
		add_bf16_tensor(ts, lp + "mlp_norm.weight", {D}, std::vector<float>(D, 1.0f));
		add_bf16_tensor(ts, lp + "mlp.Wi.weight", {2u * FF, D}, rand_vec(2u * FF * D));
		add_bf16_tensor(ts, lp + "mlp.Wo.weight", {D, FF}, rand_vec(D * FF));
	}
	add_bf16_tensor(ts, "model.final_norm.weight", {D}, std::vector<float>(D, 1.0f));
	write_safetensors_file(base_dir.path / "model.safetensors", ts);

	/* Adapter 1: fused ModernBERT Wqkv + Wi + Wo projections across all layers. */
	const uint32_t R1 = 4u;
	std::vector<SfTensor> ad1_ts;
	for (uint32_t l = 0u; l < L; l++) {
		const std::string lp = "model.layers." + std::to_string(l) + ".";
		struct TargetDims {
			std::string stem;
			uint32_t out_d;
			uint32_t in_d;
		};
		const TargetDims tlist[] = {
			{lp + "attn.Wqkv", 3u * D, D},
			{lp + "attn.Wo", D, D},
			{lp + "mlp.Wi", 2u * FF, D},
			{lp + "mlp.Wo", D, FF},
		};
		for (const auto &td : tlist) {
			add_f32_tensor(ad1_ts, "base_model.model." + td.stem + ".lora_A.weight",
			               {R1, td.in_d}, rand_f16_exact(R1 * td.in_d));
			add_f32_tensor(ad1_ts, "base_model.model." + td.stem + ".lora_B.weight",
			               {td.out_d, R1}, rand_f16_exact(td.out_d * R1));
		}
	}
	write_text(ad1_dir.path / "adapter_config.json",
	           R"({"peft_type":"LORA","r":4,"lora_alpha":8})");
	write_safetensors_file(ad1_dir.path / "adapter_model.safetensors", ad1_ts);

	/* Adapter 2: second stacked Wqkv/Wi adapter on layer 0 + split q_proj/up_proj on layer 1. */
	const uint32_t R2 = 2u;
	std::vector<SfTensor> ad2_ts;
	{
		const std::string lp0 = "model.layers.0.";
		add_f32_tensor(ad2_ts, "base_model.model." + lp0 + "attn.Wqkv.lora_A.weight",
		               {R2, D}, rand_f16_exact(R2 * D));
		add_f32_tensor(ad2_ts, "base_model.model." + lp0 + "attn.Wqkv.lora_B.weight",
		               {3u * D, R2}, rand_f16_exact(3u * D * R2));
		add_f32_tensor(ad2_ts, "base_model.model." + lp0 + "mlp.Wi.lora_A.weight", {R2, D},
		               rand_f16_exact(R2 * D));
		add_f32_tensor(ad2_ts, "base_model.model." + lp0 + "mlp.Wi.lora_B.weight",
		               {2u * FF, R2}, rand_f16_exact(2u * FF * R2));
		const std::string lp1 = "model.layers.1.";
		add_f32_tensor(ad2_ts, "base_model.model." + lp1 + "self_attn.q_proj.lora_A.weight",
		               {R2, D}, rand_f16_exact(R2 * D));
		add_f32_tensor(ad2_ts, "base_model.model." + lp1 + "self_attn.q_proj.lora_B.weight",
		               {NH * HD, R2}, rand_f16_exact(NH * HD * R2));
		add_f32_tensor(ad2_ts, "base_model.model." + lp1 + "mlp.up_proj.lora_A.weight",
		               {R2, D}, rand_f16_exact(R2 * D));
		add_f32_tensor(ad2_ts, "base_model.model." + lp1 + "mlp.up_proj.lora_B.weight",
		               {FF, R2}, rand_f16_exact(FF * R2));
	}
	write_text(ad2_dir.path / "adapter_config.json",
	           R"({"peft_type":"LORA","r":2,"lora_alpha":4})");
	write_safetensors_file(ad2_dir.path / "adapter_model.safetensors", ad2_ts);

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(base_dir.path.string(), store, &err) == 0, err.c_str());
	ModelConfig cfg{};
	CHECK(store->parse_model_config(cfg, &err) == 0, err.c_str());
	CHECK(cfg.is_bidirectional(), "ModernBERT config must be bidirectional");

	LoraAdapter ad1, ad2;
	CHECK(load_lora_adapter(ad1_dir.path.string(), &cfg, ad1, &err) == 0, err.c_str());
	CHECK(load_lora_adapter(ad2_dir.path.string(), &cfg, ad2, &err) == 0, err.c_str());

	const std::vector<int32_t> toks = {2, 7, 13, 19, 27, 35, 44, 59};
	const uint32_t N = static_cast<uint32_t>(toks.size());
	const ActiveLoraBinding stack[2] = {{1u, 0.75f}, {2u, 1.25f}};

	auto cpu = create_cpu_backend();
	CHECK(cpu != nullptr, "create_cpu_backend");
	CHECK(cpu->load_model(*store, cfg, 0u, L, true, true) == 0, "cpu load modernbert");
	KvPoolConfig kpc{};
	kpc.max_seq_len = cfg.max_seq_len;
	kpc.max_slots = 1u;
	CHECK(cpu->alloc_state_paged(kpc) == 0, "cpu alloc_state_paged modernbert");

	std::vector<float> cpu_base(static_cast<size_t>(N) * D, 0.0f);
	cpu->reset_slot(0u);
	CHECK(cpu->embed_tokens(toks.data(), N) == 0 &&
	              cpu->run_layer_range_slot(0u, L, 0u, 0u, N) == 0 &&
	              cpu->extract_last_hidden(N, cpu_base.data()) == 0,
	      "cpu base modernbert");

	auto *cpu_lora_cap = cpu->lora_capability();
	CHECK(cpu_lora_cap != nullptr, "CPU LoraCapability expected");
	CHECK(cpu_lora_cap->load_lora_adapter(1u, ad1, &err) == 0, err.c_str());
	CHECK(cpu_lora_cap->load_lora_adapter(2u, ad2, &err) == 0, err.c_str());
	CHECK(cpu_lora_cap->set_active_loras(stack, 2u) == 0, "cpu activate modernbert LoRAs");
	std::vector<float> cpu_lora(static_cast<size_t>(N) * D, 0.0f);
	cpu->reset_slot(0u);
	CHECK(cpu->embed_tokens(toks.data(), N) == 0 &&
	              cpu->run_layer_range_slot(0u, L, 0u, 0u, N) == 0 &&
	              cpu->extract_last_hidden(N, cpu_lora.data()) == 0,
	      "cpu lora modernbert");

	double cpu_shift = 0.0;
	for (size_t i = 0u; i < cpu_lora.size(); i++)
		cpu_shift = std::max<double>(cpu_shift, std::fabs(cpu_lora[i] - cpu_base[i]));
	CHECK(cpu_shift > 1e-3, "ModernBERT LoRA must shift hidden states relative to base");

	static constexpr MatmulPath kPaths[] = {
		MatmulPath::Auto,
		MatmulPath::Scalar,
		MatmulPath::Wmma,
		MatmulPath::Mpp,
	};
	for (MatmulPath mp : kPaths) {
		auto mtl = create_metal_backend(nullptr);
		CHECK(mtl != nullptr, "create_metal_backend");
		const int mrc = mtl->set_matmul_path(mp);
		if (mp == MatmulPath::Mpp && mrc == -ENOTSUP)
			continue;
		CHECK(mrc == 0, "set_matmul_path");
		CHECK(mtl->load_model(*store, cfg, 0u, L, true, true) == 0,
		      "metal load modernbert");
		CHECK(mtl->alloc_state_paged(kpc) == 0, "metal alloc_state_paged modernbert");

		std::vector<float> mtl_base(static_cast<size_t>(N) * D, 0.0f);
		mtl->reset_slot(0u);
		CHECK(mtl->embed_tokens(toks.data(), N) == 0 &&
		              mtl->run_layer_range_slot(0u, L, 0u, 0u, N) == 0 &&
		              mtl->extract_last_hidden(N, mtl_base.data()) == 0,
		      "metal base modernbert");

		auto *mtl_lora_cap = mtl->lora_capability();
		CHECK(mtl_lora_cap != nullptr, "Metal LoraCapability expected");
		CHECK(mtl_lora_cap->load_lora_adapter(1u, ad1, &err) == 0, err.c_str());
		CHECK(mtl_lora_cap->load_lora_adapter(2u, ad2, &err) == 0, err.c_str());
		CHECK(mtl_lora_cap->set_active_loras(stack, 2u) == 0,
		      "metal activate modernbert LoRAs");

		std::vector<float> mtl_lora(static_cast<size_t>(N) * D, 0.0f);
		mtl->reset_slot(0u);
		CHECK(mtl->embed_tokens(toks.data(), N) == 0 &&
		              mtl->run_layer_range_slot(0u, L, 0u, 0u, N) == 0 &&
		              mtl->extract_last_hidden(N, mtl_lora.data()) == 0,
		      "metal lora modernbert");

		const ParityErr ep = compare_logits(mtl_lora, cpu_lora);
		const double max_rel = (mp == MatmulPath::Scalar) ? 2e-3 : 1e-2;
		if (!ep.finite || ep.rel_l2 > max_rel) {
			std::fprintf(stderr,
			             "[FAIL] modernbert path=%s: fin=%d rel=%.5g abs=%.5g "
			             "limit=%.5g\n",
			             path_name(mp), ep.finite ? 1 : 0, ep.rel_l2, ep.max_abs,
			             max_rel);
			g_fails++;
		}

		if (mp == MatmulPath::Auto) {
			CHECK(mtl_lora_cap->set_active_loras(nullptr, 0u) == 0,
			      "metal deactivate modernbert LoRAs");
			std::vector<float> restored(static_cast<size_t>(N) * D, 0.0f);
			mtl->reset_slot(0u);
			CHECK(mtl->embed_tokens(toks.data(), N) == 0 &&
			              mtl->run_layer_range_slot(0u, L, 0u, 0u, N) == 0 &&
			              mtl->extract_last_hidden(N, restored.data()) == 0,
			      "metal restored modernbert");
			for (size_t i = 0u; i < restored.size(); i++) {
				CHECK(restored[i] == mtl_base[i],
				      "deactivated ModernBERT hidden states must match base "
				      "bit-for-bit");
			}

			LoraAdapter bad = ad1;
			for (LoraTensor &lt : bad.tensors) {
				if (lt.key.target == LoraTarget::AttnQkv) {
					lt.out_dim -= 16u;
					lt.b_f16.resize(static_cast<size_t>(lt.out_dim) * lt.rank);
					break;
				}
			}
			CHECK(mtl_lora_cap->load_lora_adapter(99u, bad, &err) == -EINVAL,
			      "split Wqkv shape mismatch must fail with -EINVAL");
		}
	}
	std::printf("[PASS] metal_lora_modernbert_split_qkv (Wqkv + Wi, Scalar/Wmma/Mpp/Auto)\n");
}

void test_metal_lora_bf16_and_quantized()
{
	SyntheticLoraSuite suite;
	build_synthetic_suite(suite);
	if (g_fails != 0)
		return;

	test_metal_lora_unloaded_rejects(suite.ad1);

	std::unique_ptr<ModelStore> bf16_store;
	std::string err;
	CHECK(open_model_store(suite.base_dir.path.string(), bf16_store, &err) == 0, err.c_str());
	run_parity_for_store(suite, *bf16_store, "bf16", true);

	for (IsqScheme sc : {IsqScheme::Q8_0, IsqScheme::Mlx4}) {
		std::unique_ptr<ModelStore> raw;
		CHECK(open_model_store(suite.base_dir.path.string(), raw, &err) == 0, err.c_str());
		IsqOptions isq{};
		isq.scheme = sc;
		auto qstore = wrap_model_store_isq(std::move(raw), isq);
		const auto *isq_st = dynamic_cast<const IsqModelStore *>(qstore.get());
		CHECK(isq_st != nullptr && isq_st->quantized_tensor_count() > 0u,
		      "ISQ store must quantize eligible tensors");
		run_parity_for_store(suite, *qstore, isq_scheme_name(sc), false);
	}
}

} /* namespace */

int main()
{
	test_metal_lora_kernels_direct();
	test_metal_lora_bf16_and_quantized();
	test_metal_lora_fused_causal();
	test_metal_lora_modernbert_split_qkv();

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_lora_metal: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_engine_lora_metal: ALL TESTS PASSED\n");
	return 0;
}
