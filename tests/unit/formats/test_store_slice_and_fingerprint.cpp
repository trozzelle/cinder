/*
 * Cinder: tests/unit/formats/test_store_slice_and_fingerprint.cpp
 *
 * Regression tests for:
 *  1. ModelStore::for_each_fingerprint_source() hashing all experts of 3D tensors
 *     (GGUF cache identity detects mutations in expert E-1).
 *  2. SafetensorsRecipeStore, FitqStore, and IsqModelStore rejecting pre-sliced
 *     TensorViews carrying a parent's name in materialize_bundle().
 *  3. HipBackend::upload_altup_set() loading stacked 3D AltUp tensors from a lazy
 *     unmaterialized recipe-backed store without pre-slicing or reloading slice 0.
 */

#include "backend/common/backend.h"
#include "backend/hip/backend_hip.h"
#include "core/model_config.h"
#include "fit/quant_isq.h"
#include "formats/gguf.h"
#include "formats/model_store.h"
#include "harness/fitq_test_helpers.h"
#include "harness/mini_gguf.h"
#include "harness/test_fixtures.h"
#include "quant/quant_format.h"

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
#include <unordered_map>
#include <vector>

using namespace cinder;
using namespace cinder::test_fixtures;
using namespace cinder::test_synth;

namespace
{

int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
			g_fails++;                                                                 \
		}                                                                                  \
	} while (0)

uint64_t fnv1a_bytes(const uint8_t *p, size_t n, uint64_t h = 14695981039346656037ull)
{
	for (size_t i = 0u; i < n; i++) {
		h ^= static_cast<uint64_t>(p[i]);
		h *= 1099511628211ull;
	}
	return h;
}

uint64_t fingerprint_store(const ModelStore &store, size_t *out_exp_span)
{
	uint64_t acc = 14695981039346656037ull;
	store.for_each_fingerprint_source([&](const std::string &name, const uint8_t *data,
	                                      size_t nbytes) {
		acc = fnv1a_bytes(reinterpret_cast<const uint8_t *>(name.data()), name.size(), acc);
		acc = fnv1a_bytes(data, nbytes, acc);
		if (out_exp_span && name == "blk.0.ffn_down_exps.weight")
			*out_exp_span = nbytes;
	});
	return acc;
}

void write_gguf_3d_expert_fixture(const std::filesystem::path &path, float last_expert_bias)
{
	const uint32_t D = 32u, E = 4u;
	MiniGgufWriter w;
	w.add_str("general.architecture", "qwen3");
	w.add_u32("qwen3.block_count", 1u);
	w.add_u32("qwen3.embedding_length", D);
	w.add_u32("qwen3.attention.head_count", 2u);
	w.add_u32("qwen3.attention.head_count_kv", 2u);
	w.add_u32("qwen3.feed_forward_length", D);
	w.add_u32("qwen3.expert_count", E);
	w.add_u32("qwen3.expert_used_count", 2u);
	w.add_u32("qwen3.expert_feed_forward_length", D);

	std::vector<float> down(static_cast<size_t>(D) * D * E, 0.25f);
	const size_t last_off = static_cast<size_t>(E - 1u) * D * D;
	for (size_t i = 0u; i < static_cast<size_t>(D) * D; i++)
		down[last_off + i] = last_expert_bias;
	w.add_f32_tensor("blk.0.ffn_down_exps.weight", {D, D, E}, down);
	w.add_f32_tensor("output_norm.weight", {D}, std::vector<float>(D, 1.0f));
	CHECK(w.write(path.string()), "MiniGgufWriter write failed");
}

void test_gguf_fingerprint_detects_later_expert_mutation()
{
	TempDir td("gguf_fp_exp");
	const auto p1 = td.path / "m1.gguf";
	const auto p2 = td.path / "m2.gguf";
	write_gguf_3d_expert_fixture(p1, 0.5f);
	write_gguf_3d_expert_fixture(p2, -3.75f);

	std::unique_ptr<ModelStore> s1, s2;
	std::string err;
	CHECK(open_model_store(p1.string(), s1, &err) == 0, err.c_str());
	CHECK(open_model_store(p2.string(), s2, &err) == 0, err.c_str());
	if (!s1 || !s2)
		return;

	size_t span1 = 0u, span2 = 0u;
	const uint64_t h1 = fingerprint_store(*s1, &span1);
	const uint64_t h2 = fingerprint_store(*s2, &span2);
	const size_t expected_span = static_cast<size_t>(32u) * 32u * 4u * sizeof(float);
	CHECK(span1 == expected_span, "3D GGUF fingerprint span must cover all E experts");
	CHECK(span2 == expected_span, "3D GGUF fingerprint span2 must cover all E experts");
	CHECK(h1 != h2, "mutating expert E-1 must change GGUF store fingerprint");

	/* Also verify 4D GGUF Conv2d tensors (both in_ch == 1 and in_ch > 1) hash all dims[3]. */
	for (uint32_t in_ch : {1u, 2u}) {
		const uint32_t kw = 4u, kh = 4u, out_ch = 3u;
		const size_t total_elems = static_cast<size_t>(kw) * kh * in_ch * out_ch;
		auto write_4d = [&](const std::filesystem::path &p, float tail_val) {
			MiniGgufWriter w;
			w.add_str("general.architecture", "qwen3");
			w.add_u32("qwen3.block_count", 1u);
			w.add_u32("qwen3.embedding_length", 32u);
			w.add_u32("qwen3.attention.head_count", 2u);
			w.add_u32("qwen3.attention.head_count_kv", 2u);
			w.add_u32("qwen3.feed_forward_length", 32u);
			std::vector<float> conv(total_elems, 0.25f);
			conv.back() = tail_val;
			w.add_f32_tensor("audio.conv2d.weight", {kw, kh, in_ch, out_ch}, conv);
			CHECK(w.write(p.string()), "MiniGgufWriter 4D write failed");
		};
		const auto c1 = td.path / ("c4d_a_" + std::to_string(in_ch) + ".gguf");
		const auto c2 = td.path / ("c4d_b_" + std::to_string(in_ch) + ".gguf");
		write_4d(c1, 0.5f);
		write_4d(c2, -9.25f);
		std::unique_ptr<ModelStore> cs1, cs2;
		CHECK(open_model_store(c1.string(), cs1, &err) == 0, err.c_str());
		CHECK(open_model_store(c2.string(), cs2, &err) == 0, err.c_str());
		size_t conv_span1 = 0u, conv_span2 = 0u;
		auto fp4 = [&](const ModelStore &s, size_t &span_out) {
			uint64_t acc = 14695981039346656037ull;
			s.for_each_fingerprint_source(
				[&](const std::string &name, const uint8_t *data, size_t nb) {
					acc = fnv1a_bytes(data, nb, acc);
					if (name == "audio.conv2d.weight")
						span_out = nb;
				});
			return acc;
		};
		const uint64_t fh1 = fp4(*cs1, conv_span1);
		const uint64_t fh2 = fp4(*cs2, conv_span2);
		CHECK(conv_span1 == total_elems * sizeof(float),
		      "4D GGUF fingerprint span must cover dims[2] * dims[3]");
		CHECK(conv_span2 == total_elems * sizeof(float),
		      "4D GGUF fingerprint span2 must cover dims[2] * dims[3]");
		CHECK(fh1 != fh2, "mutating final 4D out_ch must change GGUF store fingerprint");
	}
	std::printf("[PASS] gguf_fingerprint_detects_later_expert_mutation (span=%zu)\n", span1);
}

void test_recipe_stores_reject_presliced_materialize_bundle()
{
	/* 1. SafetensorsRecipeStore (FP8) */
	{
		TempDir td("sf_preslice");
		const std::string cfg_json = R"({
			"model_type": "qwen3",
			"architectures": ["Qwen3ForCausalLM"],
			"hidden_size": 128,
			"intermediate_size": 128,
			"num_hidden_layers": 1,
			"num_attention_heads": 2,
			"num_key_value_heads": 2,
			"head_dim": 64,
			"vocab_size": 16,
			"quantization_config": {
				"quant_method": "fp8",
				"activation_scheme": "dynamic",
				"weight_block_size": [128, 128]
			}
		})";
		cinder::fitq_test::write_text(td.path / "config.json", cfg_json);

		std::vector<SfTensor> tensors;
		auto add_f32_sf = [&](const std::string &name, std::vector<uint64_t> shape) {
			size_t n = 1u;
			for (uint64_t d : shape)
				n *= static_cast<size_t>(d);
			std::vector<float> v(n, 0.1f);
			SfTensor t;
			t.name = name;
			t.dtype = "F32";
			t.shape = std::move(shape);
			t.bytes.resize(n * 4u);
			std::memcpy(t.bytes.data(), v.data(), t.bytes.size());
			tensors.push_back(std::move(t));
		};
		auto add_fp8_sf = [&](const std::string &prefix, uint64_t out_r, uint64_t in_c) {
			SfTensor w;
			w.name = prefix + ".weight";
			w.dtype = "F8_E4M3";
			w.shape = {out_r, in_c};
			w.bytes.assign(static_cast<size_t>(out_r * in_c), 0x38u);
			tensors.push_back(std::move(w));
			SfTensor s;
			s.name = prefix + ".weight_scale_inv";
			s.dtype = "F32";
			s.shape = {out_r / 128u, in_c / 128u};
			std::vector<float> sv(static_cast<size_t>((out_r / 128u) * (in_c / 128u)),
			                      1.0f);
			s.bytes.resize(sv.size() * 4u);
			std::memcpy(s.bytes.data(), sv.data(), s.bytes.size());
			tensors.push_back(std::move(s));
		};

		add_f32_sf("model.embed_tokens.weight", {16, 128});
		add_f32_sf("model.norm.weight", {128});
		add_f32_sf("lm_head.weight", {16, 128});
		add_f32_sf("model.layers.0.input_layernorm.weight", {128});
		add_f32_sf("model.layers.0.post_attention_layernorm.weight", {128});
		add_f32_sf("model.layers.0.self_attn.q_norm.weight", {64});
		add_f32_sf("model.layers.0.self_attn.k_norm.weight", {64});
		add_fp8_sf("model.layers.0.self_attn.q_proj", 128, 128);
		add_fp8_sf("model.layers.0.self_attn.k_proj", 128, 128);
		add_fp8_sf("model.layers.0.self_attn.v_proj", 128, 128);
		add_fp8_sf("model.layers.0.self_attn.o_proj", 128, 128);
		add_fp8_sf("model.layers.0.mlp.gate_proj", 128, 128);
		add_fp8_sf("model.layers.0.mlp.up_proj", 128, 128);
		add_fp8_sf("model.layers.0.mlp.down_proj", 128, 128);
		bool ok = false;
		write_safetensors_file(td.path / "model.safetensors", tensors, &ok);
		CHECK(ok, "write FP8 safetensors");

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
		const TensorView *q = store ? store->find_tensor("blk.0.attn_q.weight") : nullptr;
		CHECK(q != nullptr, "missing blk.0.attn_q.weight");
		if (q) {
			TensorView fake_sliced = *q;
			fake_sliced.dims[1] = q->dims[1] / 2u;
			std::vector<std::vector<uint8_t>> psc;
			WeightBundle wb{};
			CHECK(store->materialize_bundle(fake_sliced, psc, wb) == -EINVAL,
			      "SafetensorsRecipeStore must reject pre-sliced view");
			TensorView phase_sliced = *q;
			phase_sliced.bundle.planes[1].tile_row_phase = 16u;
			CHECK(store->materialize_bundle(phase_sliced, psc, wb) == -EINVAL,
			      "SafetensorsRecipeStore must reject non-zero plane-1 tile_row_phase");
			CHECK(store->materialize_bundle(*q, psc, wb) == 0,
			      "SafetensorsRecipeStore must accept matching view");
		}
	}

	/* 2. FitqStore */
	{
		TempDir td("fitq_preslice");
		std::mt19937 rng(4242u);
		cinder::fitq_test::FitqBuilder fb;
		fb.layers_pfx = "model.language_model.layers.";
		fb.embed_name = "model.language_model.embed_tokens.weight";
		fb.head_name = "lm_head.weight";
		fb.config_json_str = R"({
			"model_type": "qwen3_5_moe",
			"text_config": {
				"model_type": "qwen3_5_moe_text",
				"hidden_size": 64,
				"num_hidden_layers": 1,
				"num_attention_heads": 2,
				"num_key_value_heads": 1,
				"head_dim": 32,
				"vocab_size": 16,
				"num_experts": 2,
				"num_experts_per_tok": 1,
				"moe_intermediate_size": 64,
				"shared_expert_intermediate_size": 64,
				"layer_types": ["full_attention"]
			}
		})";
		fb.add_signs("L0.in", 64u, 64u, rng);
		fb.add_int8row(fb.embed_name, "emb", 16u, 64u, rng, 0.01f);
		fb.add_plain8(fb.head_name, "head", 16u, 64u, 64u, 1u, "L0.in", rng, 0.01f);
		fb.add_exact_f32("model.language_model.norm.weight", "n", {64u},
		                 std::vector<float>(64u, 1.0f));
		const std::string lp = fb.layers_pfx + "0.";
		fb.add_exact_f32(lp + "input_layernorm.weight", "n", {64u},
		                 std::vector<float>(64u, 1.0f));
		fb.add_exact_f32(lp + "post_attention_layernorm.weight", "n", {64u},
		                 std::vector<float>(64u, 1.0f));
		fb.add_exact_f32(lp + "self_attn.q_norm.weight", "n", {32u},
		                 std::vector<float>(32u, 1.0f));
		fb.add_exact_f32(lp + "self_attn.k_norm.weight", "n", {32u},
		                 std::vector<float>(32u, 1.0f));
		fb.add_packed(lp + "self_attn.q_proj.weight", "a", "t4", 128u, 64u, 64u, 64u,
		              "L0.in", rng, 0.02f);
		fb.add_packed(lp + "self_attn.k_proj.weight", "a", "t4", 32u, 64u, 64u, 32u,
		              "L0.in", rng, 0.02f);
		fb.add_packed(lp + "self_attn.v_proj.weight", "a", "t4", 32u, 64u, 64u, 32u,
		              "L0.in", rng, 0.02f);
		fb.add_packed(lp + "self_attn.o_proj.weight", "a", "t4", 64u, 64u, 64u, 64u,
		              "L0.in", rng, 0.02f);
		fb.add_exact_f32(lp + "mlp.gate.weight", "r", {2u, 64u},
		                 std::vector<float>(128u, 0.01f));
		for (uint32_t e = 0u; e < 2u; e++) {
			const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
			fb.add_packed(ep + "gate_up", "e", "t4", 128u, 64u, 64u, 64u, "L0.in", rng,
			              0.02f);
			fb.add_packed(ep + "down", "e", "t4", 64u, 64u, 64u, 64u, "L0.in", rng,
			              0.02f);
		}
		const auto bytes = fb.build_bytes(&td.path);
		cinder::fitq_test::write_bytes(td.path / "preslice.fitq", bytes.data(),
		                               bytes.size());

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
		const TensorView *gu =
			store ? store->find_tensor("blk.0.ffn_gate_up_exps.weight") : nullptr;
		CHECK(gu != nullptr, "missing FITQ 3D expert tensor");
		if (gu) {
			TensorView fake_2d = *gu;
			fake_2d.ndims = 2u;
			fake_2d.dims[2] = 1u;
			std::vector<std::vector<uint8_t>> psc;
			WeightBundle wb{};
			CHECK(store->materialize_bundle(fake_2d, psc, wb) == -EINVAL,
			      "FitqStore must reject pre-sliced 2D view carrying 3D parent name");
			CHECK(store->materialize_bundle(*gu, psc, wb) == 0,
			      "FitqStore must accept matching 3D view");
		}
	}

	/* 3. IsqModelStore */
	{
		TempDir td("isq_preslice");
		const auto gp = td.path / "isq.gguf";
		write_gguf_3d_expert_fixture(gp, 1.25f);
		std::unique_ptr<ModelStore> inner;
		std::string err;
		CHECK(open_model_store(gp.string(), inner, &err) == 0, err.c_str());
		IsqOptions opts{};
		opts.scheme = IsqScheme::Q8_0;
		IsqModelStore isq(std::move(inner), opts);
		const TensorView *dn = isq.find_tensor("blk.0.ffn_down_exps.weight");
		CHECK(dn != nullptr, "missing ISQ 3D expert tensor");
		if (dn) {
			TensorView fake_2d = *dn;
			fake_2d.ndims = 2u;
			fake_2d.dims[2] = 1u;
			std::vector<std::vector<uint8_t>> psc;
			WeightBundle wb{};
			CHECK(isq.materialize_bundle(fake_2d, psc, wb) == -EINVAL,
			      "IsqModelStore must reject pre-sliced 2D view carrying 3D name");
			CHECK(isq.materialize_bundle(*dn, psc, wb) == 0,
			      "IsqModelStore must accept matching 3D view");
		}
	}
	std::printf("[PASS] recipe_stores_reject_presliced_materialize_bundle\n");
}

/* Lazy unmaterialized store that poisons reused scratch and rejects pre-sliced materialize_bundle. */
class LazyAltUpStore final : public ModelStore
{
public:
	explicit LazyAltUpStore(const ModelConfig &cfg) : cfg_(cfg) {}

	void add_f32(const std::string &name, const std::vector<uint64_t> &dims,
	             const std::vector<float> &vals)
	{
		auto buf = std::make_unique<std::vector<uint8_t>>(vals.size() * 4u);
		std::memcpy(buf->data(), vals.data(), buf->size());
		TensorView tv{};
		tv.name = name;
		tv.format = WeightFormat::GgmlBlock;
		tv.type = GgmlType::F32;
		tv.ndims = static_cast<uint32_t>(dims.size());
		for (size_t i = 0u; i < dims.size() && i < 4u; i++)
			tv.dims[i] = dims[i];
		tv.data = buf->data();
		tv.nbytes = buf->size();
		storage_.push_back(std::move(buf));
		views_.emplace(name, std::move(tv));
	}

	void add_lazy_3d_altup(const std::string &name, uint32_t d, uint32_t n_extra,
	                       const std::vector<std::vector<float>> &slices)
	{
		TensorView tv{};
		tv.name = name;
		tv.format = WeightFormat::GgmlBlock;
		tv.type = GgmlType::F32;
		tv.ndims = 3u;
		tv.dims[0] = d;
		tv.dims[1] = d;
		tv.dims[2] = n_extra;
		const size_t exp_bytes = static_cast<size_t>(d) * d * 4u;
		const size_t total_bytes = exp_bytes * n_extra;
		tv.data = nullptr; /* Unmaterialized! Forces materialize_expert_slice() */
		tv.nbytes = total_bytes;
		tv.bundle.format = WeightFormat::GgmlBlock;
		tv.bundle.ggml_type = GgmlType::F32;
		tv.bundle.n_planes = 1u;
		tv.bundle.materialized = false;
		tv.bundle.planes[0] = {nullptr,
		                       total_bytes,
		                       d * 4u,
		                       exp_bytes,
		                       PlaneDtype::RawBlock,
		                       PlaneLayout::RowMajor,
		                       1u,
		                       1u,
		                       0u};
		views_.emplace(name, std::move(tv));
		lazy_slices_[name] = slices;
	}

	bool is_open() const override
	{
		return true;
	}
	size_t file_size() const override
	{
		return 0u;
	}
	size_t shard_count() const override
	{
		return 1u;
	}
	const TensorView *find_tensor(const std::string &name) const override
	{
		auto it = views_.find(name);
		return (it == views_.end()) ? nullptr : &it->second;
	}
	void for_each_tensor(const std::function<void(const std::string &, const TensorView &)> &fn)
		const override
	{
		for (const auto &kv : views_)
			fn(kv.first, kv.second);
	}
	int parse_model_config(ModelConfig &out, std::string *) const override
	{
		out = cfg_;
		return 0;
	}
	int materialize_tensor(const TensorView &tv, std::vector<uint8_t> &,
	                       const uint8_t **out_ptr, size_t *out_nbytes,
	                       std::string *) const override
	{
		auto it = views_.find(tv.name);
		if (it == views_.end() || !tensor_view_shape_matches(tv, it->second))
			return -EINVAL;
		if (!it->second.data)
			return -ENOTSUP;
		*out_ptr = it->second.data;
		*out_nbytes = it->second.nbytes;
		return 0;
	}
	int materialize_expert_slice(const TensorView &tv, uint32_t expert_id,
	                             std::vector<std::vector<uint8_t>> &plane_scratch,
	                             WeightBundle &out, std::string *) const override
	{
		/* Poison any prior buffer before overwriting to catch dangling slice pointers. */
		for (auto &b : plane_scratch)
			std::fill(b.begin(), b.end(), static_cast<uint8_t>(0xCDu));
		plane_scratch.clear();
		out = WeightBundle{};

		auto lit = lazy_slices_.find(tv.name);
		if (lit == lazy_slices_.end() || expert_id >= lit->second.size())
			return -EINVAL;
		const auto &src = lit->second[expert_id];
		plane_scratch.resize(1u);
		plane_scratch[0].resize(src.size() * sizeof(float));
		std::memcpy(plane_scratch[0].data(), src.data(), plane_scratch[0].size());

		out.format = WeightFormat::GgmlBlock;
		out.ggml_type = GgmlType::F32;
		out.n_planes = 1u;
		out.materialized = true;
		out.planes[0].data = plane_scratch[0].data();
		out.planes[0].nbytes = plane_scratch[0].size();
		out.planes[0].row_bytes = static_cast<size_t>(tv.dims[0]) * sizeof(float);
		out.planes[0].expert_stride = plane_scratch[0].size();
		out.planes[0].dtype = PlaneDtype::RawBlock;
		out.planes[0].layout = PlaneLayout::RowMajor;
		expert_slice_calls_[tv.name].push_back(expert_id);
		return 0;
	}

	const std::vector<uint32_t> &slice_calls_for(const std::string &name) const
	{
		static const std::vector<uint32_t> kEmpty;
		auto it = expert_slice_calls_.find(name);
		return (it == expert_slice_calls_.end()) ? kEmpty : it->second;
	}

private:
	ModelConfig cfg_;
	std::vector<std::unique_ptr<std::vector<uint8_t>>> storage_;
	std::unordered_map<std::string, TensorView> views_;
	std::unordered_map<std::string, std::vector<std::vector<float>>> lazy_slices_;
	mutable std::unordered_map<std::string, std::vector<uint32_t>> expert_slice_calls_;
};

void test_hip_mock_altup_lazy_stacked_upload(const char *mock_hip_path)
{
	TempDir td("hip_altup_lazy");
	const auto hsaco_path = td.path / "dummy.hsaco";
	{
		/* Minimal valid 64-bit ELF header so HipRuntime accepts the mock HSACO file. */
		std::vector<uint8_t> elf(64u, 0u);
		elf[0] = 0x7Fu;
		elf[1] = 'E';
		elf[2] = 'L';
		elf[3] = 'F';
		elf[4] = 2u;
		elf[5] = 1u;
		elf[6] = 1u;
		cinder::fitq_test::write_bytes(hsaco_path, elf.data(), elf.size());
	}

	const uint32_t V = 16u, D = 32u, P = 3u, N_EXTRA = P - 1u;
	ModelConfig cfg{};
	cfg.arch = ArchKind::Gemma;
	cfg.vocab_size = V;
	cfg.n_layers = 1u;
	cfg.d_model = D;
	cfg.n_heads = 2u;
	cfg.n_kv_heads = 2u;
	cfg.head_dim = 16u;
	cfg.d_ff = 64u;
	cfg.max_seq_len = 32u;
	cfg.rms_eps = 1e-6f;
	cfg.rope_theta = 10000.0f;
	cfg.has_qk_norm = true;
	cfg.has_post_norms = true;
	cfg.altup_num_inputs = P;
	cfg.altup_active_idx = 0u;
	cfg.altup_correct_scale = true;

	LazyAltUpStore store(cfg);
	store.add_f32("token_embd.weight", {D, V}, std::vector<float>(D * V, 0.1f));
	store.add_f32("output_norm.weight", {D}, std::vector<float>(D, 1.0f));
	store.add_f32("output.weight", {D, V}, std::vector<float>(D * V, 0.1f));
	store.add_lazy_3d_altup(
		"altup_proj.weight", D, N_EXTRA,
		{std::vector<float>(D * D, 0.25f), std::vector<float>(D * D, 0.75f)});
	store.add_lazy_3d_altup(
		"altup_unembd_proj.weight", D, N_EXTRA,
		{std::vector<float>(D * D, -0.25f), std::vector<float>(D * D, -0.75f)});
	store.add_f32("blk.0.attn_norm.weight", {D}, std::vector<float>(D, 1.0f));
	store.add_f32("blk.0.attn_post_norm.weight", {D}, std::vector<float>(D, 1.0f));
	store.add_f32("blk.0.ffn_norm.weight", {D}, std::vector<float>(D, 1.0f));
	store.add_f32("blk.0.ffn_post_norm.weight", {D}, std::vector<float>(D, 1.0f));
	store.add_f32("blk.0.attn_q_norm.weight", {16u}, std::vector<float>(16u, 1.0f));
	store.add_f32("blk.0.attn_k_norm.weight", {16u}, std::vector<float>(16u, 1.0f));
	store.add_f32("blk.0.attn_q.weight", {D, D}, std::vector<float>(D * D, 0.05f));
	store.add_f32("blk.0.attn_k.weight", {D, D}, std::vector<float>(D * D, 0.05f));
	store.add_f32("blk.0.attn_v.weight", {D, D}, std::vector<float>(D * D, 0.05f));
	store.add_f32("blk.0.attn_output.weight", {D, D}, std::vector<float>(D * D, 0.05f));
	store.add_f32("blk.0.ffn_gate.weight", {D, 64u}, std::vector<float>(D * 64u, 0.05f));
	store.add_f32("blk.0.ffn_up.weight", {D, 64u}, std::vector<float>(D * 64u, 0.05f));
	store.add_f32("blk.0.ffn_down.weight", {64u, D}, std::vector<float>(64u * D, 0.05f));
	store.add_f32("blk.0.altup_router.weight", {D, P}, std::vector<float>(D * P, 0.05f));
	store.add_f32("blk.0.altup_router_norm.weight", {D}, std::vector<float>(D, 1.0f));
	store.add_f32("blk.0.altup_predict_coef.weight", {P, P * P},
	              std::vector<float>(P * P * P, 0.1f));
	store.add_f32("blk.0.altup_correct_coef.weight", {P, P}, std::vector<float>(P * P, 0.1f));
	store.add_f32("blk.0.altup_correct_scale.weight", {D}, std::vector<float>(D, 1.0f));

	auto hip = create_hip_backend(mock_hip_path, hsaco_path.string());
	CHECK(hip != nullptr, "create_hip_backend failed");
	if (!hip)
		return;
	const int rc = hip->load_model(store, cfg, 0u, 1u, true, true);
	CHECK(rc == 0, "HipBackend::load_model must load lazy unmaterialized 3D AltUp");
	const auto &proj_calls = store.slice_calls_for("altup_proj.weight");
	const auto &unembd_calls = store.slice_calls_for("altup_unembd_proj.weight");
	CHECK(proj_calls.size() == N_EXTRA && proj_calls[0] == 0u && proj_calls[1] == 1u,
	      "HipBackend must materialize_expert_slice(0, 1) for altup_proj");
	CHECK(unembd_calls.size() == N_EXTRA && unembd_calls[0] == 0u && unembd_calls[1] == 1u,
	      "HipBackend must materialize_expert_slice(0, 1) for altup_unembd_proj");
	std::printf("[PASS] hip_mock_altup_lazy_stacked_upload\n");
}

} /* namespace */

int main(int argc, char **argv)
{
	test_gguf_fingerprint_detects_later_expert_mutation();
	test_recipe_stores_reject_presliced_materialize_bundle();
	if (argc >= 2 && argv[1] && argv[1][0] != '\0')
		test_hip_mock_altup_lazy_stacked_upload(argv[1]);
	else {
		std::fprintf(stderr, "[FAIL] missing mock_hip dylib argument\n");
		g_fails++;
	}
	return g_fails == 0 ? 0 : 1;
}
