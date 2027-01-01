/*
 * Cinder: tests/backend/cpu/test_cpu_oracle_regressions.cpp
 *
 * Regression tests for Wave 0 PR 0a Task 0a.2:
 *   1. CPU non-interleaved fused EXL3 MoE parity vs decoded-F32 reference
 *      (and sensitivity when expert weights change).
 *   2. CPU mHC inferred low_rank (cfg.hc_low_rank == 0) on both fused EXL3
 *      down_inject and pre-split down/inject (no ASan heap overflow + parity).
 *   3. CPU LoRA payload validation (rejects rank==0, truncated a_f16/b_f16,
 *      NaN/Inf base_scale with -EINVAL).
 */

#include "backend/common/backend.h"
#include "core/lora_types.h"
#include "core/model_config.h"
#include "formats/lora.h"
#include "formats/model_store.h"
#include "quant/ggml_dequant.h"
#include "quant/quant_exl3.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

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

class MemStore final : public ModelStore
{
public:
	explicit MemStore(ModelConfig cfg) : cfg_(std::move(cfg)) {}

	void add_f32(const std::string &name, std::vector<uint64_t> dims,
	             const std::vector<float> &v)
	{
		auto buf = std::make_unique<std::vector<uint8_t>>(v.size() * sizeof(float));
		std::memcpy(buf->data(), v.data(), buf->size());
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

	void add_exl3(const std::string &name, uint32_t K, uint32_t R, uint32_t E, bool is_3d,
	              uint32_t halves, Exl3Codebook cb, std::mt19937 &rng, float scale = 0.25f)
	{
		const uint64_t n_pad = ((static_cast<uint64_t>(R) + 127u) / 128u) * 128u;
		const uint64_t t_per = exl3_trellis_nbytes(K, n_pad, halves);
		const uint64_t suh_per = static_cast<uint64_t>(K) * 2u;
		const uint64_t svh_per = n_pad * 2u;
		const uint32_t n_exp = is_3d ? E : 1u;

		auto b0 =
			std::make_unique<std::vector<uint8_t>>(static_cast<size_t>(t_per * n_exp));
		auto b1 = std::make_unique<std::vector<uint8_t>>(
			static_cast<size_t>(suh_per * n_exp));
		auto b2 = std::make_unique<std::vector<uint8_t>>(
			static_cast<size_t>(svh_per * n_exp));

		std::uniform_real_distribution<float> dist(-scale, scale);
		for (size_t i = 0u; i + 1u < b0->size(); i += 2u) {
			const uint16_t w = static_cast<uint16_t>(rng() & 0xFFFFu);
			std::memcpy(b0->data() + i, &w, 2u);
		}
		for (size_t i = 0u; i + 1u < b1->size(); i += 2u) {
			const uint16_t h =
				f32_to_f16(dist(rng) >= 0.0f ? (0.4f + std::fabs(dist(rng)))
			                                     : -(0.4f + std::fabs(dist(rng))));
			std::memcpy(b1->data() + i, &h, 2u);
		}
		for (size_t i = 0u; i + 1u < b2->size(); i += 2u) {
			const uint16_t h =
				f32_to_f16(dist(rng) >= 0.0f ? (0.4f + std::fabs(dist(rng)))
			                                     : -(0.4f + std::fabs(dist(rng))));
			std::memcpy(b2->data() + i, &h, 2u);
		}

		WeightBundle wb{};
		wb.format = WeightFormat::Exl3;
		wb.ggml_type = GgmlType::Unknown;
		wb.n_planes = 3u;
		wb.bits = halves / 2u;
		wb.group_size = kExl3HadamardDim;
		wb.format_flags =
			static_cast<uint32_t>(cb) | ((halves & 1u) ? kExl3FlagHalfBit : 0u);
		wb.format_meta[0] = halves;
		wb.format_meta[1] = n_pad;
		wb.materialized = true;
		wb.planes[0] = {
			b0->data(), b0->size(), 0u, t_per, PlaneDtype::I16, PlaneLayout::OpaqueBlob,
			16u,        16u,        0u};
		wb.planes[1] = {
			b1->data(), b1->size(), 0u, suh_per, PlaneDtype::F16, PlaneLayout::InputVec,
			1u,         1u,         0u};
		if (n_pad == R) {
			wb.planes[2] = {b2->data(),
			                b2->size(),
			                2u,
			                svh_per,
			                PlaneDtype::F16,
			                PlaneLayout::OutputVec,
			                1u,
			                1u,
			                0u};
		} else {
			wb.planes[2] = {b2->data(),
			                b2->size(),
			                128u * 2u,
			                svh_per,
			                PlaneDtype::F16,
			                PlaneLayout::Tiled2D,
			                128u,
			                1u,
			                0u};
		}

		TensorView tv{};
		tv.name = name;
		tv.format = WeightFormat::Exl3;
		tv.type = GgmlType::Unknown;
		tv.ndims = is_3d ? 3u : 2u;
		tv.dims[0] = K;
		tv.dims[1] = R;
		tv.dims[2] = is_3d ? E : 1u;
		tv.data = wb.planes[0].data;
		tv.nbytes = wb.planes[0].nbytes;
		tv.bundle = wb;

		storage_.push_back(std::move(b0));
		storage_.push_back(std::move(b1));
		storage_.push_back(std::move(b2));
		views_.emplace(name, std::move(tv));
	}

	std::unique_ptr<MemStore> clone_as_f32() const
	{
		auto out = std::make_unique<MemStore>(cfg_);
		for (const auto &kv : views_) {
			const TensorView &tv = kv.second;
			std::vector<float> f32;
			if (load_weight_f32(&tv, f32) != 0)
				return nullptr;
			std::vector<uint64_t> dims;
			for (uint32_t d = 0u; d < tv.ndims; d++)
				dims.push_back(tv.dims[d]);
			out->add_f32(kv.first, dims, f32);
		}
		return out;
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
		if (tv.format != WeightFormat::GgmlBlock)
			return -ENOTSUP;
		*out_ptr = tv.data;
		*out_nbytes = tv.nbytes;
		return 0;
	}
	void set_corrupt_on_materialize(std::string name, bool corrupt_meta = false)
	{
		corrupt_name_ = std::move(name);
		corrupt_meta_ = corrupt_meta;
	}

	int materialize_bundle(const TensorView &tv,
	                       std::vector<std::vector<uint8_t>> &plane_scratch, WeightBundle &out,
	                       std::string *err) const override
	{
		plane_scratch.clear();
		int rc = 0;
		if (tv.bundle.materialized && tv.bundle.n_planes > 0u)
			out = tv.bundle;
		else
			rc = ModelStore::materialize_bundle(tv, plane_scratch, out, err);
		if (rc == 0 && !corrupt_name_.empty() && tv.name == corrupt_name_) {
			if (corrupt_meta_)
				out.format_meta[1] = 0u;
			else
				out.planes[0].nbytes = 1u;
		}
		return rc;
	}

private:
	ModelConfig cfg_;
	std::vector<std::unique_ptr<std::vector<uint8_t>>> storage_;
	std::unordered_map<std::string, TensorView> views_;
	std::string corrupt_name_;
	bool corrupt_meta_ = false;
};

std::vector<float> rand_vec(size_t n, std::mt19937 &rng, float scale = 0.2f)
{
	std::uniform_real_distribution<float> dist(-scale, scale);
	std::vector<float> v(n);
	for (float &x : v)
		x = dist(rng);
	return v;
}

void build_base_attn_layer(MemStore &st, const std::string &pfx, uint32_t d, uint32_t nh,
                           uint32_t nkv, uint32_t hd, std::mt19937 &rng)
{
	st.add_f32(pfx + "attn_q.weight", {d, nh * hd}, rand_vec(d * nh * hd, rng, 0.1f));
	st.add_f32(pfx + "attn_k.weight", {d, nkv * hd}, rand_vec(d * nkv * hd, rng, 0.1f));
	st.add_f32(pfx + "attn_v.weight", {d, nkv * hd}, rand_vec(d * nkv * hd, rng, 0.1f));
	st.add_f32(pfx + "attn_output.weight", {nh * hd, d}, rand_vec(nh * hd * d, rng, 0.1f));
}

ModelConfig make_base_cfg(ArchKind arch, uint32_t v, uint32_t nl, uint32_t d, uint32_t nh,
                          uint32_t nkv, uint32_t hd, uint32_t dff)
{
	ModelConfig cfg{};
	cfg.arch = arch;
	cfg.vocab_size = v;
	cfg.n_layers = nl;
	cfg.d_model = d;
	cfg.n_heads = nh;
	cfg.n_kv_heads = nkv;
	cfg.head_dim = hd;
	cfg.d_ff = dff;
	cfg.rms_eps = 1e-6f;
	cfg.rope_theta = 10000.0f;
	return cfg;
}

void add_embed_head_and_ffn(MemStore &st, uint32_t d, uint32_t v, uint32_t n_layers, uint32_t dff,
                            std::mt19937 &rng)
{
	st.add_f32("token_embd.weight", {d, v}, rand_vec(d * v, rng, 0.1f));
	st.add_f32("output_norm.weight", {d}, std::vector<float>(d, 1.0f));
	st.add_f32("output.weight", {d, v}, rand_vec(d * v, rng, 0.1f));
	for (uint32_t l = 0u; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		st.add_f32(p + "attn_norm.weight", {d}, std::vector<float>(d, 1.0f));
		st.add_f32(p + "ffn_norm.weight", {d}, std::vector<float>(d, 1.0f));
		st.add_f32(p + "ffn_gate.weight", {d, dff}, rand_vec(d * dff, rng, 0.1f));
		st.add_f32(p + "ffn_up.weight", {d, dff}, rand_vec(d * dff, rng, 0.1f));
		st.add_f32(p + "ffn_down.weight", {dff, d}, rand_vec(dff * d, rng, 0.1f));
	}
}

void test_cpu_moe_non_interleaved_fused_exl3_parity()
{
	const uint32_t V = 16u, D = 128u, NH = 4u, NKV = 2u, HD = 32u, NE = 2u, DFF_E = 128u;
	ModelConfig cfg{};
	cfg.arch = ArchKind::Qwen3;
	cfg.vocab_size = V;
	cfg.n_layers = 1u;
	cfg.d_model = D;
	cfg.n_heads = NH;
	cfg.n_kv_heads = NKV;
	cfg.head_dim = HD;
	cfg.d_ff_expert = DFF_E;
	cfg.n_experts = NE;
	cfg.n_experts_used = 2u;
	cfg.expert_weights_norm = true;
	cfg.moe_gate_up_interleaved = false;
	cfg.rms_eps = 1e-6f;
	cfg.rope_theta = 10000.0f;

	auto run_with_seed = [&](uint32_t seed, std::vector<float> &out_exl3,
	                         std::vector<float> &out_f32) {
		std::mt19937 rng(seed);
		MemStore st(cfg);
		st.add_f32("token_embd.weight", {D, V}, rand_vec(D * V, rng, 0.3f));
		st.add_f32("output_norm.weight", {D}, std::vector<float>(D, 1.0f));
		st.add_f32("output.weight", {D, V}, rand_vec(D * V, rng, 0.15f));

		st.add_f32("blk.0.attn_norm.weight", {D}, std::vector<float>(D, 1.0f));
		st.add_f32("blk.0.ffn_norm.weight", {D}, std::vector<float>(D, 1.0f));
		build_base_attn_layer(st, "blk.0.", D, NH, NKV, HD, rng);
		st.add_f32("blk.0.ffn_gate_inp.weight", {D, NE}, rand_vec(D * NE, rng, 0.25f));
		/* 2*DFF_E == 128: slicing [0, 64) or [64, 128) fails EXL3 Hadamard-128 block rule! */
		st.add_exl3("blk.0.ffn_gate_up_exps.weight", D, 2u * DFF_E, NE, true, 4u,
		            Exl3Codebook::Mcg, rng, 0.3f);
		st.add_exl3("blk.0.ffn_down_exps.weight", DFF_E, D, NE, true, 4u,
		            Exl3Codebook::Inst3, rng, 0.3f);

		auto st_f32 = st.clone_as_f32();
		CHECK(st_f32 != nullptr, "clone_as_f32 failed");

		auto be_exl3 = create_cpu_backend();
		auto be_f32 = create_cpu_backend();
		CHECK(be_exl3->load_model(st, cfg, 0u, 1u, true, true) == 0, "load EXL3 MoE");
		CHECK(be_f32->load_model(*st_f32, cfg, 0u, 1u, true, true) == 0, "load F32 MoE");

		KvPoolConfig kvc{16u, 1u, 16u};
		CHECK(be_exl3->alloc_state_paged(kvc) == 0, "alloc kv EXL3");
		CHECK(be_f32->alloc_state_paged(kvc) == 0, "alloc kv F32");

		const int32_t toks[2] = {1, 5};
		CHECK(be_exl3->embed_tokens(toks, 2u) == 0 && be_f32->embed_tokens(toks, 2u) == 0,
		      "embed");
		CHECK(be_exl3->run_layer_range_slot(0u, 1u, 0u, 0u, 2u) == 0, "run EXL3");
		CHECK(be_f32->run_layer_range_slot(0u, 1u, 0u, 0u, 2u) == 0, "run F32");

		out_exl3.assign(2u * V, 0.0f);
		out_f32.assign(2u * V, 0.0f);
		CHECK(be_exl3->final_norm_and_lm_head(2u, false, out_exl3.data()) == 0,
		      "head EXL3");
		CHECK(be_f32->final_norm_and_lm_head(2u, false, out_f32.data()) == 0, "head F32");
	};

	std::vector<float> e1, f1, e2, f2;
	run_with_seed(7001u, e1, f1);
	if (g_fails > 0)
		return;
	run_with_seed(7002u, e2, f2);
	if (g_fails > 0)
		return;

	double norm2 = 0.0, diff_seeds = 0.0;
	float max_abs = 0.0f;
	for (size_t i = 0u; i < f1.size(); i++) {
		norm2 += static_cast<double>(f1[i]) * static_cast<double>(f1[i]);
		max_abs = std::max(max_abs, std::fabs(e1[i] - f1[i]));
		diff_seeds += std::fabs(e1[i] - e2[i]);
	}
	CHECK(std::sqrt(norm2) > 1e-2, "MoE F32 reference norm must be > 1e-2");
	CHECK(diff_seeds > 1e-2, "changing expert weights must change output");
	CHECK(max_abs < 1e-4f, "non-interleaved fused EXL3 MoE CPU parity must be < 1e-4");
	std::printf("[PASS] cpu_moe_non_interleaved_fused_exl3_parity (max_abs=%.3e)\n", max_abs);
}

void test_cpu_mhc_inferred_low_rank_and_fused_exl3()
{
	const uint32_t V = 16u, D = 32u, HC = 4u, HC_DIM = D * HC, LR = 16u;
	const uint32_t NH = 4u, NKV = 2u, HD = 8u, DFF = 64u;

	auto run_variant = [&](bool fused_exl3, const char *label) {
		ModelConfig cfg{};
		cfg.arch = ArchKind::Qwen3;
		cfg.vocab_size = V;
		cfg.n_layers = 1u;
		cfg.d_model = D;
		cfg.n_heads = NH;
		cfg.n_kv_heads = NKV;
		cfg.head_dim = HD;
		cfg.d_ff = DFF;
		cfg.hc_mult = HC;
		cfg.hc_low_rank = 0u; /* Inferred by resolve_mhc_block! */
		cfg.mhc_variant = MhcVariant::Qwen4Exp;
		cfg.rms_eps = 1e-6f;
		cfg.rope_theta = 10000.0f;

		std::mt19937 rng(fused_exl3 ? 8001u : 8002u);
		MemStore st(cfg);
		st.add_f32("token_embd.weight", {D, V}, rand_vec(D * V, rng, 0.25f));
		st.add_f32("output_norm.weight", {D}, std::vector<float>(D, 1.0f));
		st.add_f32("output.weight", {D, V}, rand_vec(D * V, rng, 0.15f));

		st.add_f32("hc_head_norm.weight", {HC_DIM}, std::vector<float>(HC_DIM, 1.0f));
		st.add_f32("hc_head_down.weight", {HC_DIM, LR}, rand_vec(HC_DIM * LR, rng, 0.15f));
		st.add_f32("hc_head_up.weight", {LR, HC_DIM}, rand_vec(LR * HC_DIM, rng, 0.15f));

		st.add_f32("blk.0.hc_attn_norm.weight", {HC_DIM}, std::vector<float>(HC_DIM, 1.0f));
		st.add_f32("blk.0.hc_ffn_norm.weight", {HC_DIM}, std::vector<float>(HC_DIM, 1.0f));
		st.add_f32("blk.0.hc_attn_up.weight", {LR, HC_DIM},
		           rand_vec(LR * HC_DIM, rng, 0.15f));
		st.add_f32("blk.0.hc_ffn_up.weight", {LR, HC_DIM},
		           rand_vec(LR * HC_DIM, rng, 0.15f));
		if (fused_exl3) {
			st.add_exl3("blk.0.hc_attn_down_inject.weight", HC_DIM, LR + HC, 1u, false,
			            4u, Exl3Codebook::Mcg, rng, 0.25f);
			st.add_exl3("blk.0.hc_ffn_down_inject.weight", HC_DIM, LR + HC, 1u, false,
			            4u, Exl3Codebook::Inst3, rng, 0.25f);
		} else {
			st.add_f32("blk.0.hc_attn_down.weight", {HC_DIM, LR},
			           rand_vec(HC_DIM * LR, rng, 0.15f));
			st.add_f32("blk.0.hc_attn_inject.weight", {HC_DIM, HC},
			           rand_vec(HC_DIM * HC, rng, 0.15f));
			st.add_f32("blk.0.hc_ffn_down.weight", {HC_DIM, LR},
			           rand_vec(HC_DIM * LR, rng, 0.15f));
			st.add_f32("blk.0.hc_ffn_inject.weight", {HC_DIM, HC},
			           rand_vec(HC_DIM * HC, rng, 0.15f));
		}

		build_base_attn_layer(st, "blk.0.", D, NH, NKV, HD, rng);
		st.add_f32("blk.0.ffn_gate.weight", {D, DFF}, rand_vec(D * DFF, rng, 0.1f));
		st.add_f32("blk.0.ffn_up.weight", {D, DFF}, rand_vec(D * DFF, rng, 0.1f));
		st.add_f32("blk.0.ffn_down.weight", {DFF, D}, rand_vec(DFF * D, rng, 0.1f));

		/* Reference store with explicit cfg.hc_low_rank = LR and F32 weights */
		auto st_f32 = st.clone_as_f32();
		CHECK(st_f32 != nullptr, "clone_as_f32 mHC failed");
		ModelConfig cfg_ref = cfg;
		cfg_ref.hc_low_rank = LR;

		auto be_dut = create_cpu_backend();
		auto be_ref = create_cpu_backend();
		CHECK(be_dut->load_model(st, cfg, 0u, 1u, true, true) == 0, "load mHC dut");
		CHECK(be_ref->load_model(*st_f32, cfg_ref, 0u, 1u, true, true) == 0,
		      "load mHC ref");

		KvPoolConfig kvc{16u, 1u, 16u};
		CHECK(be_dut->alloc_state_paged(kvc) == 0 && be_ref->alloc_state_paged(kvc) == 0,
		      "alloc kv mHC");

		const int32_t toks[2] = {2, 7};
		CHECK(be_dut->embed_tokens(toks, 2u) == 0 && be_ref->embed_tokens(toks, 2u) == 0,
		      "embed mHC");
		CHECK(be_dut->run_layer_range_slot(0u, 1u, 0u, 0u, 2u) == 0, "run dut mHC");
		CHECK(be_ref->run_layer_range_slot(0u, 1u, 0u, 0u, 2u) == 0, "run ref mHC");

		std::vector<float> out_dut(2u * V, 0.0f), out_ref(2u * V, 0.0f);
		CHECK(be_dut->final_norm_and_lm_head(2u, false, out_dut.data()) == 0,
		      "head dut mHC");
		CHECK(be_ref->final_norm_and_lm_head(2u, false, out_ref.data()) == 0,
		      "head ref mHC");

		double norm2 = 0.0;
		float max_abs = 0.0f;
		for (size_t i = 0u; i < out_ref.size(); i++) {
			norm2 += static_cast<double>(out_ref[i]) * static_cast<double>(out_ref[i]);
			max_abs = std::max(max_abs, std::fabs(out_dut[i] - out_ref[i]));
		}
		CHECK(std::sqrt(norm2) > 1e-2, "mHC ref norm must be > 1e-2");
		CHECK(max_abs < 1e-4f, "mHC parity exceeded 1e-4");
		std::printf("[PASS] %s (max_abs=%.3e)\n", label, max_abs);
	};

	run_variant(true, "cpu_mhc_inferred_low_rank_fused_exl3");
	if (g_fails == 0)
		run_variant(false, "cpu_mhc_inferred_low_rank_presplit");
}

void test_cpu_lora_rejects_malformed_payloads()
{
	const uint32_t V = 16u, D = 32u, NH = 4u, NKV = 2u, HD = 8u, DFF = 64u;
	ModelConfig cfg = make_base_cfg(ArchKind::Qwen3, V, 1u, D, NH, NKV, HD, DFF);
	std::mt19937 rng(9001u);
	MemStore st(cfg);
	add_embed_head_and_ffn(st, D, V, 1u, DFF, rng);
	build_base_attn_layer(st, "blk.0.", D, NH, NKV, HD, rng);

	auto be = create_cpu_backend();
	CHECK(be->load_model(st, cfg, 0u, 1u, true, true) == 0, "load base for LoRA");
	LoraCapability *lc = be->lora_capability();
	CHECK(lc != nullptr, "CPU backend exposes LoraCapability");

	auto make_adapter = [&](uint32_t rank, size_t a_len, size_t b_len, float scale) {
		LoraAdapter ad{};
		ad.format = LoraFormat::HfPeft;
		LoraTensor lt{};
		lt.canonical_name = "blk.0.attn_q.weight";
		lt.key = {0, LoraTarget::AttnQ};
		lt.in_dim = D;
		lt.out_dim = NH * HD;
		lt.rank = rank;
		lt.base_scale = scale;
		lt.a_f16.assign(a_len, f32_to_f16(0.01f));
		lt.b_f16.assign(b_len, f32_to_f16(0.01f));
		ad.tensors.push_back(std::move(lt));
		return ad;
	};

	std::string err;
	CHECK(lc->load_lora_adapter(1u, make_adapter(0u, 0u, 0u, 1.0f), &err) == -EINVAL &&
	              !err.empty(),
	      "LoRA rank == 0 must return -EINVAL");
	err.clear();
	CHECK(lc->load_lora_adapter(2u, make_adapter(4u, 4u * D - 1u, 4u * NH * HD, 1.0f), &err) ==
	                      -EINVAL &&
	              !err.empty(),
	      "LoRA truncated a_f16 must return -EINVAL");
	err.clear();
	CHECK(lc->load_lora_adapter(3u, make_adapter(4u, 4u * D, 4u * NH * HD - 1u, 1.0f), &err) ==
	                      -EINVAL &&
	              !err.empty(),
	      "LoRA truncated b_f16 must return -EINVAL");
	err.clear();
	{
		LoraAdapter zero_out = make_adapter(4u, 4u * D, 0u, 1.0f);
		zero_out.tensors[0].out_dim = 0u;
		CHECK(lc->load_lora_adapter(6u, zero_out, &err) == -EINVAL && !err.empty(),
		      "LoRA out_dim == 0 must return -EINVAL");
	}
	err.clear();
	CHECK(lc->load_lora_adapter(4u,
	                            make_adapter(4u, 4u * D, 4u * NH * HD,
	                                         std::numeric_limits<float>::quiet_NaN()),
	                            &err) == -EINVAL &&
	              !err.empty(),
	      "LoRA NaN base_scale must return -EINVAL");
	err.clear();
	CHECK(lc->load_lora_adapter(5u,
	                            make_adapter(4u, 4u * D, 4u * NH * HD,
	                                         std::numeric_limits<float>::infinity()),
	                            &err) == -EINVAL &&
	              !err.empty(),
	      "LoRA Inf base_scale must return -EINVAL");
	err.clear();
	CHECK(lc->load_lora_adapter(6u, make_adapter(4u, 4u * D, 4u * NH * HD, 1.0f), &err) == 0,
	      "valid LoRA payload must succeed");
	LoraAdapter oob = make_adapter(4u, 4u * D, 4u * NH * HD, 1.0f);
	oob.tensors[0].key = {1, LoraTarget::AttnQ};
	CHECK(lc->load_lora_adapter(7u, oob, &err) == -EINVAL, "OOB layer must fail -EINVAL");
	LoraAdapter kvb = make_adapter(4u, 4u * D, 4u * NH * HD, 1.0f);
	kvb.tensors[0].key = {0, LoraTarget::AttnKvB};
	CHECK(lc->load_lora_adapter(8u, kvb, &err) == -ENOTSUP, "AttnKvB must fail -ENOTSUP");
	ModelConfig cfg_inf = cfg;
	cfg_inf.d_ff = 0u;
	cfg_inf.has_attn_output_gate = true;
	auto be2 = create_cpu_backend();
	CHECK(be2->load_model(st, cfg_inf, 0u, 1u, true, true) == 0, "load inferred d_ff");
	LoraAdapter ad_ff = make_adapter(4u, 4u * D, 4u * DFF, 1.0f);
	ad_ff.tensors[0].key = {0, LoraTarget::FfnUp};
	ad_ff.tensors[0].out_dim = DFF;
	CHECK(be2->lora_capability()->load_lora_adapter(
		      9u, make_adapter(4u, 4u * D, 4u * NH * HD, 1.0f), &err) == 0 &&
	              be2->lora_capability()->load_lora_adapter(10u, ad_ff, &err) == 0,
	      "LoRA reconciles layout q_dim and d_ff against loaded layer weights");
	std::printf("[PASS] cpu_lora_rejects_malformed_payloads\n");
}

void test_cpu_lora_fused_adapter_to_split_base_parity()
{
	const uint32_t V = 16u, D = 16u, NH = 2u, NKV = 1u, HD = 8u, DFF = 24u;
	const uint32_t KH = 2u, VH = 2u, KD = 4u, VD = 4u, CONV_K = 2u;
	const uint32_t SSM_INNER = VH * VD, SSM_QKV = 2u * KH * KD + SSM_INNER;
	ModelConfig cfg = make_base_cfg(ArchKind::Qwen35, V, 2u, D, NH, NKV, HD, DFF);
	cfg.layer_kinds = {LayerKind::FullAttention, LayerKind::LinearAttention};
	cfg.ssm_key_heads = KH;
	cfg.ssm_val_heads = VH;
	cfg.ssm_key_dim = KD;
	cfg.ssm_val_dim = VD;
	cfg.ssm_conv_kernel = CONV_K;
	cfg.ssm_qkv_dim = SSM_QKV;
	cfg.ssm_inner_dim = SSM_INNER;

	std::mt19937 rng(4242u);
	MemStore st(cfg);
	add_embed_head_and_ffn(st, D, V, 2u, DFF, rng);
	build_base_attn_layer(st, "blk.0.", D, NH, NKV, HD, rng);
	st.add_f32("blk.1.attn_qkv.weight", {D, SSM_QKV}, rand_vec(D * SSM_QKV, rng, 0.1f));
	st.add_f32("blk.1.attn_gate.weight", {D, SSM_INNER}, rand_vec(D * SSM_INNER, rng, 0.1f));
	st.add_f32("blk.1.ssm_beta.weight", {D, VH}, rand_vec(D * VH, rng, 0.1f));
	st.add_f32("blk.1.ssm_alpha.weight", {D, VH}, rand_vec(D * VH, rng, 0.1f));
	st.add_f32("blk.1.ssm_dt.bias", {VH}, rand_vec(VH, rng, 0.1f));
	st.add_f32("blk.1.ssm_a", {VH}, rand_vec(VH, rng, 0.1f));
	st.add_f32("blk.1.ssm_conv1d.weight", {CONV_K, SSM_QKV},
	           rand_vec(CONV_K * SSM_QKV, rng, 0.1f));
	st.add_f32("blk.1.ssm_norm.weight", {VD}, std::vector<float>(VD, 1.0f));
	st.add_f32("blk.1.ssm_out.weight", {SSM_INNER, D}, rand_vec(SSM_INNER * D, rng, 0.1f));

	auto be = create_cpu_backend();
	CHECK(be->load_model(st, cfg, 0u, 2u, true, true) == 0, "load hybrid split base");
	CHECK(be->alloc_state_paged(KvPoolConfig{16u, 1u, 16u}) == 0, "alloc kv");
	LoraCapability *lc = be->lora_capability();
	CHECK(lc != nullptr, "cpu LoraCapability");

	auto make_t = [&](int32_t l, LoraTarget tgt, uint32_t out_d, uint32_t r,
	                  const std::vector<uint16_t> &a, const std::vector<uint16_t> &b) {
		return LoraTensor{{l, tgt}, lora_target_name(tgt), D, out_d, r, 1.5f, a, b};
	};
	auto rand_f16 = [&](size_t n) {
		auto fv = rand_vec(n, rng, 0.3f);
		std::vector<uint16_t> v(n);
		for (size_t i = 0u; i < n; i++)
			v[i] = f32_to_f16(fv[i]);
		return v;
	};
	auto slice_b = [](const std::vector<uint16_t> &b, uint32_t r, uint32_t off, uint32_t cnt) {
		return std::vector<uint16_t>(b.begin() + static_cast<ptrdiff_t>(off * r),
		                             b.begin() + static_cast<ptrdiff_t>((off + cnt) * r));
	};

	const uint32_t R = 3u, Q0 = NH * HD, KV0 = NKV * HD;
	const auto a_qkv = rand_f16(R * D), b_qkv = rand_f16((Q0 + 2u * KV0) * R);
	const auto a_gu = rand_f16(R * D), b_gu = rand_f16(2u * DFF * R);
	const auto a_qkvz = rand_f16(R * D), b_qkvz = rand_f16((SSM_QKV + SSM_INNER) * R);
	const auto a_ba = rand_f16(R * D), b_ba = rand_f16(2u * VH * R);

	LoraAdapter fused_ad, split_ad;
	fused_ad.tensors = {make_t(0, LoraTarget::AttnQkv, Q0 + 2u * KV0, R, a_qkv, b_qkv),
	                    make_t(0, LoraTarget::FfnGateUp, 2u * DFF, R, a_gu, b_gu),
	                    make_t(1, LoraTarget::AttnQkvz, SSM_QKV + SSM_INNER, R, a_qkvz, b_qkvz),
	                    make_t(1, LoraTarget::SsmBa, 2u * VH, R, a_ba, b_ba)};
	split_ad.tensors = {
		make_t(0, LoraTarget::AttnQ, Q0, R, a_qkv, slice_b(b_qkv, R, 0u, Q0)),
		make_t(0, LoraTarget::AttnK, KV0, R, a_qkv, slice_b(b_qkv, R, Q0, KV0)),
		make_t(0, LoraTarget::AttnV, KV0, R, a_qkv, slice_b(b_qkv, R, Q0 + KV0, KV0)),
		make_t(0, LoraTarget::FfnGate, DFF, R, a_gu, slice_b(b_gu, R, 0u, DFF)),
		make_t(0, LoraTarget::FfnUp, DFF, R, a_gu, slice_b(b_gu, R, DFF, DFF)),
		make_t(1, LoraTarget::AttnQkv, SSM_QKV, R, a_qkvz, slice_b(b_qkvz, R, 0u, SSM_QKV)),
		make_t(1, LoraTarget::AttnGate, SSM_INNER, R, a_qkvz,
	               slice_b(b_qkvz, R, SSM_QKV, SSM_INNER)),
		make_t(1, LoraTarget::SsmBeta, VH, R, a_ba, slice_b(b_ba, R, 0u, VH)),
		make_t(1, LoraTarget::SsmAlpha, VH, R, a_ba, slice_b(b_ba, R, VH, VH))};

	std::string err;
	CHECK(lc->load_lora_adapter(1u, fused_ad, &err) == 0, err.c_str());
	CHECK(lc->load_lora_adapter(2u, split_ad, &err) == 0, err.c_str());
	LoraAdapter kvb_ad;
	kvb_ad.tensors = {make_t(0, LoraTarget::AttnKvB, D, R, a_qkv, rand_f16(D * R))};
	CHECK(lc->load_lora_adapter(3u, kvb_ad, &err) == -ENOTSUP, "AttnKvB must return -ENOTSUP");

	auto run_step = [&](uint32_t ad_id, std::vector<float> &logits) {
		if (ad_id == 0u) {
			CHECK(lc->set_active_loras(nullptr, 0u) == 0, "clear active LoRA");
		} else {
			ActiveLoraBinding b{ad_id, 1.0f};
			CHECK(lc->set_active_loras(&b, 1u) == 0, "set active LoRA");
		}
		be->reset_slot(0u);
		const int32_t toks[2] = {1, 4};
		CHECK(be->embed_tokens(toks, 2u) == 0, "embed");
		CHECK(be->run_layer_range_slot(0u, 2u, 0u, 0u, 2u) == 0, "run layers");
		logits.assign(2u * V, 0.0f);
		CHECK(be->final_norm_and_lm_head(2u, false, logits.data()) == 0, "head");
	};
	std::vector<float> out_base, out_fused, out_split;
	run_step(0u, out_base);
	run_step(1u, out_fused);
	run_step(2u, out_split);
	float diff_fs = 0.0f, diff_base = 0.0f;
	for (size_t i = 0u; i < out_fused.size(); i++) {
		diff_fs = std::max(diff_fs, std::fabs(out_fused[i] - out_split[i]));
		diff_base = std::max(diff_base, std::fabs(out_fused[i] - out_base[i]));
	}
	CHECK(diff_base > 1e-3f && diff_fs < 1e-5f,
	      "fused adapter -> split base must match split adapter and perturb logits");
	std::printf("[PASS] cpu_lora_fused_adapter_to_split_base_parity (max_abs=%.3e)\n", diff_fs);
}

void test_cpu_hard_error_rejects_malformed_fused_projections()
{
	const uint32_t V = 16u, D = 128u, NH = 4u, NKV = 2u, HD = 32u, DFF = 64u;
	const uint32_t IDX_NH = 2u, IDX_HD = 16u, KH = 2u, VH = 2u, KD = 4u, VD = 4u, CONV_K = 2u;
	const uint32_t SSM_INNER = VH * VD, SSM_QKV = 2u * KH * KD + SSM_INNER;
	for (int which = 0; which < 3; which++) {
		ModelConfig cfg = make_base_cfg(ArchKind::Qwen35, V, 1u, D, NH, NKV, HD, DFF);
		std::mt19937 rng(7700u + static_cast<uint32_t>(which));
		MemStore st(cfg);
		add_embed_head_and_ffn(st, D, V, 1u, DFF, rng);
		const char *target = nullptr;
		if (which == 0) {
			cfg.indexer_n_heads = IDX_NH;
			cfg.indexer_head_dim = IDX_HD;
			cfg.indexer_kpool = 4u;
			cfg.compress_ratios = {4u};
			build_base_attn_layer(st, "blk.0.", D, NH, NKV, HD, rng);
			st.add_exl3("blk.0.indexer.qk_proj.weight", D, (IDX_NH + 1u) * IDX_HD, 1u,
			            false, 4u, Exl3Codebook::Mcg, rng, 0.2f);
			target = "blk.0.indexer.qk_proj.weight";
		} else {
			cfg.layer_kinds = {LayerKind::LinearAttention};
			cfg.ssm_key_heads = KH;
			cfg.ssm_val_heads = VH;
			cfg.ssm_key_dim = KD;
			cfg.ssm_val_dim = VD;
			cfg.ssm_conv_kernel = CONV_K;
			cfg.ssm_qkv_dim = SSM_QKV;
			cfg.ssm_inner_dim = SSM_INNER;
			st.add_exl3("blk.0.attn_qkvz.weight", D, SSM_QKV + SSM_INNER, 1u, false, 4u,
			            Exl3Codebook::Mcg, rng, 0.2f);
			st.add_exl3("blk.0.ssm_ba.weight", D, 2u * VH, 1u, false, 4u,
			            Exl3Codebook::Mcg, rng, 0.2f);
			st.add_f32("blk.0.ssm_dt.bias", {VH}, rand_vec(VH, rng, 0.1f));
			st.add_f32("blk.0.ssm_a", {VH}, rand_vec(VH, rng, 0.1f));
			st.add_f32("blk.0.ssm_conv1d.weight", {CONV_K, SSM_QKV},
			           rand_vec(CONV_K * SSM_QKV, rng, 0.1f));
			st.add_f32("blk.0.ssm_norm.weight", {VD}, std::vector<float>(VD, 1.0f));
			st.add_f32("blk.0.ssm_out.weight", {SSM_INNER, D},
			           rand_vec(SSM_INNER * D, rng, 0.1f));
			target = (which == 1) ? "blk.0.attn_qkvz.weight" : "blk.0.ssm_ba.weight";
		}
		CHECK(create_cpu_backend()->load_model(st, cfg, 0u, 1u, true, true) == 0,
		      "valid fused EXL3 model must load before corruption");
		st.set_corrupt_on_materialize(target, true);
		CHECK(create_cpu_backend()->load_model(st, cfg, 0u, 1u, true, true) < 0,
		      "malformed fused idx_qk/qkvz/ba must fail HardError without fallback");
	}
	std::printf("[PASS] cpu_hard_error_rejects_malformed_fused_projections\n");
}

void test_cpu_gemma4_2d_fused_ple_model_proj_exl3()
{
	const uint32_t V = 16u, D = 128u, NH = 4u, NKV = 2u, HD = 32u, DFF = 64u, PLE_D = 16u;
	ModelConfig cfg = make_base_cfg(ArchKind::Gemma4, V, 2u, D, NH, NKV, HD, DFF);
	cfg.gemma4_ple_dim = PLE_D;
	cfg.gemma4_ple_vocab_size = V;
	cfg.embed_scale = std::sqrt(static_cast<float>(D));

	std::mt19937 rng(8811u);
	MemStore st(cfg);
	add_embed_head_and_ffn(st, D, V, 2u, DFF, rng);
	st.add_f32("per_layer_token_embd.weight", {2u * PLE_D, V},
	           rand_vec(2u * PLE_D * V, rng, 0.1f));
	st.add_exl3("per_layer_model_proj.weight", D, 2u * PLE_D, 1u, false, 4u, Exl3Codebook::Mcg,
	            rng, 0.2f);
	st.add_f32("per_layer_proj_norm.weight", {PLE_D}, std::vector<float>(PLE_D, 1.0f));
	for (uint32_t l = 0u; l < 2u; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		build_base_attn_layer(st, p, D, NH, NKV, HD, rng);
		st.add_f32(p + "inp_gate.weight", {D, PLE_D}, rand_vec(D * PLE_D, rng, 0.1f));
		st.add_f32(p + "proj.weight", {PLE_D, D}, rand_vec(PLE_D * D, rng, 0.1f));
		st.add_f32(p + "post_norm.weight", {D}, std::vector<float>(D, 1.0f));
	}
	auto st_f32 = st.clone_as_f32();
	CHECK(st_f32 != nullptr, "clone_as_f32 gemma4");

	auto run_be = [&](const ModelStore &s, std::vector<float> &logits) {
		auto be = create_cpu_backend();
		CHECK(be->load_model(s, cfg, 0u, 2u, true, true) == 0, "load gemma4");
		CHECK(be->alloc_state_paged(KvPoolConfig{16u, 1u, 16u}) == 0, "alloc kv gemma4");
		const int32_t toks[2] = {2, 7};
		CHECK(be->set_ple_tokens_slot(0u, toks, 0u, 2u) == 0, "set_ple_tokens");
		CHECK(be->embed_tokens(toks, 2u) == 0, "embed");
		CHECK(be->run_layer_range_slot(0u, 2u, 0u, 0u, 2u) == 0, "run");
		logits.assign(2u * V, 0.0f);
		CHECK(be->final_norm_and_lm_head(2u, false, logits.data()) == 0, "head");
	};
	std::vector<float> out_exl3, out_f32;
	run_be(st, out_exl3);
	run_be(*st_f32, out_f32);
	float max_abs = 0.0f;
	for (size_t i = 0u; i < out_exl3.size(); i++)
		max_abs = std::max(max_abs, std::fabs(out_exl3[i] - out_f32[i]));
	CHECK(max_abs < 1e-4f, "Gemma 4 2D fused EXL3 PLE model_proj must match F32 reference");
	std::printf("[PASS] cpu_gemma4_2d_fused_ple_model_proj_exl3 (max_abs=%.3e)\n", max_abs);
}

} /* namespace */

int main()
{
	test_cpu_moe_non_interleaved_fused_exl3_parity();
	test_cpu_mhc_inferred_low_rank_and_fused_exl3();
	test_cpu_lora_rejects_malformed_payloads();
	test_cpu_lora_fused_adapter_to_split_base_parity();
	test_cpu_hard_error_rejects_malformed_fused_projections();
	test_cpu_gemma4_2d_fused_ple_model_proj_exl3();
	return (g_fails == 0) ? 0 : 1;
}
