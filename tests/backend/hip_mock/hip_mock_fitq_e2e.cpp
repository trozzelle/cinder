#include "backend/hip_mock/hip_mock_suites.h"
#include "backend/hip_mock/hip_mock_synth_gguf.h"
#include "backend/hip_mock/hip_mock_wmma_helpers.h"
#include "backend/hip_mock/hip_mock_graph_helpers.h"
#include "base/artifact_paths.h"
#include "base/json.h"
#include "core/rope_math.h"
#include "core/scope_types.h"
#include "fit/cli_options.h"
#include "fit/head_screen.h"
#include "formats/lora.h"
#include "harness/mini_gguf.h"
#include "quant/quant_awq_gptq.h"
#include "quant/quant_exl3.h"
#include "quant/quant_fitq.h"
#include "quant/quant_format.h"
#include "quant/quant_fp4.h"
#include "runtime/scheduler/scheduler.h"
#include "runtime/spec/spec_drafter.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace cinder::hip_mock_test
{

void test_hip_fitq_ple_end_to_end(const std::string &mock_lib_path, const std::string &hsaco_path,
                                  mock_hip_state *(*get_state)(), void (*reset_state)())
{
	std::printf("[test_hip_fitq_ple_end_to_end]\n");

	/* Build a 1-layer qwen4exp GGUF with ple_hd=32 so PackedRow(T4) (K % 32 == 0) is valid. */
	TempFile base_tf;
	write_minimal_qwen4exp_ple_qsa_gguf(base_tf, 64u, 32u);
	GgufFile base_gguf;
	ModelConfig cfg{};
	CHECK(base_gguf.open(base_tf.path) == 0);
	CHECK(base_gguf.parse_model_config(cfg) == 0);
	CHECK(cfg.ple_head_dim == 32u);

	const uint32_t K = cfg.ple_head_dim;
	const uint32_t R = 128u;
	const FitqCodeSpec *spec = fitq_code_spec(FitqCode::T4);
	CHECK(spec != nullptr);
	const uint32_t S = fitq_packedrow_row_words(*spec, K);
	CHECK(S > 0u);

	/* Construct a valid 2-plane FITQ PackedRow(T4) PLE table + F32 scalar scale = 1.5f. */
	std::vector<uint8_t> ple_words(static_cast<size_t>(R) * S * 4u, 0u);
	std::vector<uint8_t> ple_scales(static_cast<size_t>(R) * 2u, 0u);
	for (uint32_t r = 0u; r < R; r++) {
		for (uint32_t w = 0u; w < S; w++) {
			const uint32_t v = 0x5A3C1973u ^ (r * 0x9E3779B9u + w * 17u);
			std::memcpy(ple_words.data() + (static_cast<size_t>(r) * S + w) * 4u, &v,
			            4u);
		}
		const uint16_t s16 =
			hip_test_f32_to_f16(0.25f + 0.01f * static_cast<float>(r & 7u));
		std::memcpy(ple_scales.data() + static_cast<size_t>(r) * 2u, &s16, 2u);
	}
	const float ple_scale_val = 1.5f;
	std::vector<uint8_t> ple_scale_bytes(sizeof(float));
	std::memcpy(ple_scale_bytes.data(), &ple_scale_val, sizeof(float));

	uint32_t unit_bits = 0u;
	const float unit_f = 0.5f;
	std::memcpy(&unit_bits, &unit_f, 4u);

	class FitqPleOverlayStore final : public ModelStore
	{
	public:
		FitqPleOverlayStore(const GgufFile &base, uint32_t K_in, uint32_t R_in,
		                    uint32_t S_in, uint32_t unit_bits_in,
		                    const std::vector<uint8_t> &words,
		                    const std::vector<uint8_t> &scales,
		                    const std::vector<uint8_t> &scalar_scale, bool corrupt_ple,
		                    bool corrupt_post_mat = false)
		    : base_(base), words_(words), scales_(scales), scalar_scale_(scalar_scale),
		      corrupt_post_mat_(corrupt_post_mat)
		{
			const FitqCodeSpec *sp = fitq_code_spec(FitqCode::T4);
			ple_tv_.name = "per_layer_token_embd.weight";
			ple_tv_.format = WeightFormat::Fitq;
			ple_tv_.type = GgmlType::Unknown;
			ple_tv_.ndims = 2u;
			ple_tv_.dims[0] = K_in;
			ple_tv_.dims[1] = R_in;
			ple_tv_.dims[2] = 1u;
			ple_tv_.dims[3] = 1u;
			ple_tv_.bundle.format = WeightFormat::Fitq;
			ple_tv_.bundle.ggml_type = GgmlType::Unknown;
			ple_tv_.bundle.bits = sp ? (sp->bits_half / 2u) : 4u;
			ple_tv_.bundle.format_flags = fitq_pack_flags(
				FitqKind::PackedRow, FitqCode::T4, 0u, 0u, false, false, false);
			ple_tv_.bundle.format_meta[0] =
				fitq_pack_meta0(unit_bits_in, corrupt_ple ? (S_in + 1u) : S_in);
			ple_tv_.bundle.n_planes = 2u;
			ple_tv_.bundle.materialized = false;
			ple_tv_.bundle.planes[0].dtype = PlaneDtype::U32;
			ple_tv_.bundle.planes[0].layout = PlaneLayout::RowMajor;
			ple_tv_.bundle.planes[0].tile_r = 1u;
			ple_tv_.bundle.planes[0].tile_k = 1u;
			ple_tv_.bundle.planes[0].row_bytes = S_in * 4u;
			ple_tv_.bundle.planes[0].nbytes = words_.size();
			ple_tv_.bundle.planes[1].dtype = PlaneDtype::F16;
			ple_tv_.bundle.planes[1].layout = PlaneLayout::OutputVec;
			ple_tv_.bundle.planes[1].tile_r = 1u;
			ple_tv_.bundle.planes[1].tile_k = 1u;
			ple_tv_.bundle.planes[1].row_bytes = 2u;
			ple_tv_.bundle.planes[1].nbytes = scales_.size();

			scale_tv_.name = "per_layer_token_embd.scale";
			scale_tv_.format = WeightFormat::GgmlBlock;
			scale_tv_.type = GgmlType::F32;
			scale_tv_.ndims = 1u;
			scale_tv_.dims[0] = 1u;
			scale_tv_.dims[1] = 1u;
			scale_tv_.dims[2] = 1u;
			scale_tv_.dims[3] = 1u;
			scale_tv_.data = scalar_scale_.data();
			scale_tv_.nbytes = scalar_scale_.size();
			scale_tv_.bundle.format = WeightFormat::GgmlBlock;
			scale_tv_.bundle.ggml_type = GgmlType::F32;
			scale_tv_.bundle.n_planes = 1u;
			scale_tv_.bundle.materialized = true;
			scale_tv_.bundle.planes[0].data = scalar_scale_.data();
			scale_tv_.bundle.planes[0].nbytes = scalar_scale_.size();
			scale_tv_.bundle.planes[0].dtype = PlaneDtype::F32;
			scale_tv_.bundle.planes[0].layout = PlaneLayout::RowMajor;
			scale_tv_.bundle.planes[0].row_bytes = 4u;
		}

		bool is_open() const override
		{
			return base_.is_open();
		}
		size_t file_size() const override
		{
			return base_.file_size();
		}
		size_t shard_count() const override
		{
			return base_.shard_count();
		}

		const TensorView *find_tensor(const std::string &name) const override
		{
			if (name == "per_layer_token_embd.weight")
				return &ple_tv_;
			if (name == "per_layer_token_embd.scale")
				return &scale_tv_;
			return base_.find_tensor(name);
		}
		void for_each_tensor(
			const std::function<void(const std::string &, const TensorView &)> &fn)
			const override
		{
			base_.for_each_tensor([&](const std::string &name, const TensorView &tv) {
				if (name == "per_layer_token_embd.weight")
					fn(name, ple_tv_);
				else
					fn(name, tv);
			});
			fn(scale_tv_.name, scale_tv_);
		}
		int parse_model_config(ModelConfig &out, std::string *err = nullptr) const override
		{
			return base_.parse_model_config(out, err);
		}
		int resolve_tokenizer_source(TokenizerSource &tok,
		                             std::string *err = nullptr) const override
		{
			return base_.resolve_tokenizer_source(tok, err);
		}
		int materialize_tensor(const TensorView &tv, std::vector<uint8_t> &scratch,
		                       const uint8_t **out_ptr, size_t *out_nbytes,
		                       std::string *err = nullptr) const override
		{
			if (tv.name == "per_layer_token_embd.weight")
				return -ENOTSUP;
			if (tv.name == "per_layer_token_embd.scale") {
				*out_ptr = scalar_scale_.data();
				*out_nbytes = scalar_scale_.size();
				return 0;
			}
			return base_.materialize_tensor(tv, scratch, out_ptr, out_nbytes, err);
		}
		int materialize_bundle(const TensorView &tv,
		                       std::vector<std::vector<uint8_t>> &plane_scratch,
		                       WeightBundle &out, std::string *err = nullptr) const override
		{
			if (tv.name == "per_layer_token_embd.weight") {
				/* Populate plane_scratch to exercise HipBackend::ple_table_scratch_ lifetime. */
				plane_scratch.clear();
				plane_scratch.push_back(words_);
				plane_scratch.push_back(scales_);
				out = ple_tv_.bundle;
				out.materialized = !corrupt_post_mat_;
				out.planes[0].data = plane_scratch[0].data();
				out.planes[1].data = plane_scratch[1].data();
				return 0;
			}
			if (tv.name == "per_layer_token_embd.scale") {
				plane_scratch.clear();
				out = scale_tv_.bundle;
				return 0;
			}
			return base_.materialize_bundle(tv, plane_scratch, out, err);
		}

	private:
		const GgufFile &base_;
		std::vector<uint8_t> words_;
		std::vector<uint8_t> scales_;
		std::vector<uint8_t> scalar_scale_;
		bool corrupt_post_mat_ = false;
		TensorView ple_tv_{};
		TensorView scale_tv_{};
	};

	/* Negative: malformed pre- and post-materialization FITQ PLE bundles are rejected with zero leaks */
	reset_state();
	{
		FitqPleOverlayStore bad_store(base_gguf, K, R, S, unit_bits, ple_words, ple_scales,
		                              ple_scale_bytes, /*corrupt_ple=*/true);
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(bad_store, cfg, 0u, 1u, true, true) == -EINVAL);
	}
	CHECK(get_state()->active_allocs == 0);
	CHECK(get_state()->host_malloc_count == get_state()->host_free_count);

	reset_state();
	{
		FitqPleOverlayStore bad_post(base_gguf, K, R, S, unit_bits, ple_words, ple_scales,
		                             ple_scale_bytes,
		                             /*corrupt_ple=*/false, /*corrupt_post_mat=*/true);
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(bad_post, cfg, 0u, 1u, true, true) == -EINVAL);
	}
	CHECK(get_state()->active_allocs == 0);
	CHECK(get_state()->host_malloc_count == get_state()->host_free_count);

	/* Positive: FITQ PackedRow(T4) PLE table + scale=1.5f loads, runs single-slot & batched, cleans up */
	reset_state();
	{
		FitqPleOverlayStore store(base_gguf, K, R, S, unit_bits, ple_words, ple_scales,
		                          ple_scale_bytes, /*corrupt_ple=*/false);
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(store, cfg, 0u, 1u, true, true) == 0);

		KvPoolConfig kv_cfg{64u, 2u, 32u, KvCacheType::F16, KvCacheType::F16};
		CHECK(hip->alloc_state_paged(kv_cfg) == 0);

		mock_hip_state *st = get_state();
		const int32_t prompt[4] = {3, 5, 7, 9};
		const int h2d_before = st->h2d_memcpy_count;
		const size_t h2d_bytes_before = st->h2d_memcpy_bytes;
		CHECK(hip->set_ple_tokens_slot(0u, prompt, 0u, 4u) == 0);
		/* set_ple_tokens_slot() gathers from FITQ PackedRow PLE table and uploads 4 * ple_in * 4 bytes H2D */
		CHECK(st->h2d_memcpy_count > h2d_before);
		CHECK(st->h2d_memcpy_bytes == h2d_bytes_before + 4u * 4u * K * sizeof(float));
		CHECK(hip->embed_tokens(prompt, 4u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 1u, 0u, 0u, 4u) == 0);

		/* Batched decode step with FITQ PLE table */
		const BatchItem batch[2] = {{0u, 4u}, {1u, 0u}};
		const int32_t btoks[2] = {11, 13};
		CHECK(hip->set_ple_tokens_batched(batch, btoks, 2u) == 0);
		CHECK(hip->embed_tokens(btoks, 2u) == 0);
		CHECK(hip->run_layer_range_batched(0u, 1u, batch, 2u) == 0);
	}
	CHECK(get_state()->active_allocs == 0);
	CHECK(get_state()->host_malloc_count == get_state()->host_free_count);

	/* Sharded FITQ PackedRow PLE (4 shards) + rotated FITQ Packed fused QSA blk.0.indexer.qk_proj.weight */
	{
		class ShardedPleFusedQsaStore final : public ModelStore
		{
		public:
			ShardedPleFusedQsaStore(
				const GgufFile &base, const ModelConfig &mcfg, uint32_t K_in,
				uint32_t S_in, uint32_t unit_bits_in,
				const std::vector<uint8_t> &words,
				const std::vector<uint8_t> &scales, bool skip_shard_2,
				uint32_t qk_rot_out_log2 = 4u /* rot_out=16 divides 32 and 16 */)
			    : base_(base), skip_shard_2_(skip_shard_2)
			{
				const uint32_t shard_rows[4] = {33u, 31u, 35u, 29u};
				const FitqCodeSpec *sp = fitq_code_spec(FitqCode::T4);
				uint32_t r_off = 0u;
				for (uint32_t s = 0u; s < 4u; s++) {
					const uint32_t nr = shard_rows[s];
					const size_t w_off = static_cast<size_t>(r_off) * S_in * 4u;
					const size_t w_len = static_cast<size_t>(nr) * S_in * 4u;
					const size_t s_off = static_cast<size_t>(r_off) * 2u;
					const size_t s_len = static_cast<size_t>(nr) * 2u;
					shard_words_[s].assign(
						words.begin() + static_cast<ptrdiff_t>(w_off),
						words.begin() +
							static_cast<ptrdiff_t>(w_off + w_len));
					shard_scales_[s].assign(
						scales.begin() + static_cast<ptrdiff_t>(s_off),
						scales.begin() +
							static_cast<ptrdiff_t>(s_off + s_len));
					TensorView &tv = shard_tv_[s];
					tv.name = "per_layer_token_embd.shard." +
					          std::to_string(s) + ".weight";
					tv.format = WeightFormat::Fitq;
					tv.type = GgmlType::Unknown;
					tv.ndims = 2u;
					tv.dims[0] = K_in;
					tv.dims[1] = nr;
					tv.dims[2] = 1u;
					tv.dims[3] = 1u;
					tv.bundle.format = WeightFormat::Fitq;
					tv.bundle.ggml_type = GgmlType::Unknown;
					tv.bundle.bits = sp ? (sp->bits_half / 2u) : 4u;
					tv.bundle.format_flags =
						fitq_pack_flags(FitqKind::PackedRow, FitqCode::T4,
					                        0u, 0u, false, false, false);
					tv.bundle.format_meta[0] =
						fitq_pack_meta0(unit_bits_in, S_in);
					tv.bundle.n_planes = 2u;
					tv.bundle.materialized = false;
					tv.bundle.planes[0] = {nullptr,
					                       w_len,
					                       S_in * 4u,
					                       0u,
					                       PlaneDtype::U32,
					                       PlaneLayout::RowMajor,
					                       1u,
					                       1u,
					                       0u};
					tv.bundle.planes[1] = {nullptr,
					                       s_len,
					                       2u,
					                       0u,
					                       PlaneDtype::F16,
					                       PlaneLayout::OutputVec,
					                       1u,
					                       1u,
					                       0u};
					r_off += nr;
				}
				/* Build 4-plane rotated FITQ Packed T4 fused QSA blk.0.indexer.qk_proj.weight [d=32, R=48] */
				const uint64_t qk_rows =
					static_cast<uint64_t>(mcfg.indexer_n_heads) *
						mcfg.indexer_head_dim +
					mcfg.indexer_head_dim;
				const uint32_t qk_k = mcfg.d_model;
				const uint32_t W = sp ? sp->W : 32u;
				const uint32_t row_bytes0 = (qk_k / 16u) * W * 4u;
				const size_t p0_bytes =
					static_cast<size_t>(qk_rows / 16u) * row_bytes0;
				const size_t p1_bytes = static_cast<size_t>(qk_rows) * 2u;
				const size_t p2_bytes =
					static_cast<size_t>((qk_k + 31u) / 32u) * 4u;
				const size_t p3_bytes =
					static_cast<size_t>((qk_rows + 31u) / 32u) * 4u;
				qk_p0_.assign(p0_bytes, 0x5Au);
				qk_p1_.resize(p1_bytes, 0u);
				for (uint64_t r = 0u; r < qk_rows; r++) {
					const uint16_t s16 = hip_test_f32_to_f16(0.125f);
					std::memcpy(qk_p1_.data() + r * 2u, &s16, 2u);
				}
				qk_p2_.assign(p2_bytes, 0xA5u);
				qk_p3_.assign(p3_bytes, 0x0Fu);
				if ((qk_rows & 31u) != 0u) {
					uint32_t last = 0u;
					std::memcpy(&last, qk_p3_.data() + p3_bytes - 4u, 4u);
					last &= (1u << (qk_rows & 31u)) - 1u;
					std::memcpy(qk_p3_.data() + p3_bytes - 4u, &last, 4u);
				}
				qk_tv_.name = "blk.0.indexer.qk_proj.weight";
				qk_tv_.format = WeightFormat::Fitq;
				qk_tv_.type = GgmlType::Unknown;
				qk_tv_.ndims = 2u;
				qk_tv_.dims[0] = qk_k;
				qk_tv_.dims[1] = qk_rows;
				qk_tv_.dims[2] = 1u;
				qk_tv_.dims[3] = 1u;
				qk_tv_.bundle.format = WeightFormat::Fitq;
				qk_tv_.bundle.ggml_type = GgmlType::Unknown;
				qk_tv_.bundle.bits = sp ? (sp->bits_half / 2u) : 4u;
				qk_tv_.bundle.format_flags = fitq_pack_flags(
					FitqKind::Packed, FitqCode::T4, 5u /* rot_in=32 */,
					qk_rot_out_log2, true, true, false);
				qk_tv_.bundle.format_meta[0] = fitq_pack_meta0(unit_bits_in, W);
				qk_tv_.bundle.n_planes = 4u;
				qk_tv_.bundle.materialized = true;
				qk_tv_.bundle.planes[0] = {qk_p0_.data(),
				                           p0_bytes,
				                           row_bytes0,
				                           0u,
				                           PlaneDtype::U32,
				                           PlaneLayout::Tiled2D,
				                           16u,
				                           16u,
				                           0u};
				qk_tv_.bundle.planes[1] = {
					qk_p1_.data(),          p1_bytes, 2u, 0u, PlaneDtype::F16,
					PlaneLayout::OutputVec, 1u,       1u, 0u};
				qk_tv_.bundle.planes[2] = {
					qk_p2_.data(),         p2_bytes, 0u, 0u, PlaneDtype::U32,
					PlaneLayout::InputVec, 1u,       1u, 0u};
				qk_tv_.bundle.planes[3] = {
					qk_p3_.data(),        p3_bytes, 4u, 0u, PlaneDtype::U32,
					PlaneLayout::Tiled2D, 32u,      1u, 0u};
			}

			bool is_open() const override
			{
				return base_.is_open();
			}
			size_t file_size() const override
			{
				return base_.file_size();
			}
			size_t shard_count() const override
			{
				return base_.shard_count();
			}

			const TensorView *find_tensor(const std::string &name) const override
			{
				if (name == "per_layer_token_embd.weight" ||
				    name == "blk.0.indexer.q_proj.weight" ||
				    name == "blk.0.indexer.k_proj.weight")
					return nullptr;
				if (name == qk_tv_.name)
					return &qk_tv_;
				for (uint32_t s = 0u; s < 4u; s++) {
					if (skip_shard_2_ && s == 2u)
						continue;
					if (name == shard_tv_[s].name)
						return &shard_tv_[s];
				}
				return base_.find_tensor(name);
			}
			void for_each_tensor(
				const std::function<void(const std::string &, const TensorView &)>
					&fn) const override
			{
				base_.for_each_tensor(
					[&](const std::string &name, const TensorView &tv) {
						if (name == "per_layer_token_embd.weight" ||
					            name == "blk.0.indexer.q_proj.weight" ||
					            name == "blk.0.indexer.k_proj.weight")
							return;
						fn(name, tv);
					});
				fn(qk_tv_.name, qk_tv_);
				for (uint32_t s = 0u; s < 4u; s++) {
					if (skip_shard_2_ && s == 2u)
						continue;
					fn(shard_tv_[s].name, shard_tv_[s]);
				}
			}
			int parse_model_config(ModelConfig &out,
			                       std::string *err = nullptr) const override
			{
				return base_.parse_model_config(out, err);
			}
			int resolve_tokenizer_source(TokenizerSource &tok,
			                             std::string *err = nullptr) const override
			{
				return base_.resolve_tokenizer_source(tok, err);
			}
			int materialize_tensor(const TensorView &tv, std::vector<uint8_t> &scratch,
			                       const uint8_t **out_ptr, size_t *out_nbytes,
			                       std::string *err = nullptr) const override
			{
				if (tv.format == WeightFormat::Fitq)
					return -ENOTSUP;
				return base_.materialize_tensor(tv, scratch, out_ptr, out_nbytes,
				                                err);
			}
			int materialize_bundle(const TensorView &tv,
			                       std::vector<std::vector<uint8_t>> &plane_scratch,
			                       WeightBundle &out,
			                       std::string *err = nullptr) const override
			{
				for (uint32_t s = 0u; s < 4u; s++) {
					if (tv.name == shard_tv_[s].name) {
						plane_scratch.clear();
						plane_scratch.push_back(shard_words_[s]);
						plane_scratch.push_back(shard_scales_[s]);
						out = shard_tv_[s].bundle;
						out.materialized = true;
						out.planes[0].data = plane_scratch[0].data();
						out.planes[1].data = plane_scratch[1].data();
						return 0;
					}
				}
				if (tv.name == qk_tv_.name) {
					plane_scratch.clear();
					out = qk_tv_.bundle;
					return 0;
				}
				return base_.materialize_bundle(tv, plane_scratch, out, err);
			}

		private:
			const GgufFile &base_;
			bool skip_shard_2_ = false;
			std::vector<uint8_t> shard_words_[4];
			std::vector<uint8_t> shard_scales_[4];
			TensorView shard_tv_[4]{};
			std::vector<uint8_t> qk_p0_;
			std::vector<uint8_t> qk_p1_;
			std::vector<uint8_t> qk_p2_;
			std::vector<uint8_t> qk_p3_;
			TensorView qk_tv_{};
		};

		/* Non-contiguous shard gap (0,1,3 without 2) must fail manifest validation cleanly */
		reset_state();
		{
			ShardedPleFusedQsaStore gap_store(base_gguf, cfg, K, S, unit_bits,
			                                  ple_words, ple_scales,
			                                  /*skip_shard_2=*/true);
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(gap_store, cfg, 0u, 1u, true, true) == -EINVAL);
		}
		CHECK(get_state()->active_allocs == 0);
		CHECK(get_state()->host_malloc_count == get_state()->host_free_count);

		/* Rotated FITQ fused QSA with rot_out=32 not dividing idx_k rows (16) must fail cleanly */
		reset_state();
		{
			ShardedPleFusedQsaStore bad_ro(base_gguf, cfg, K, S, unit_bits, ple_words,
			                               ple_scales, /*skip_shard_2=*/false,
			                               /*qk_rot_out_log2=*/5u /* rot_out=32 */);
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(bad_ro, cfg, 0u, 1u, true, true) == -EINVAL);
		}
		CHECK(get_state()->active_allocs == 0);
		CHECK(get_state()->host_malloc_count == get_state()->host_free_count);

		/* Valid 4-shard FITQ PLE + rotated FITQ Packed fused QSA loads, runs, zero leaks */
		reset_state();
		{
			ShardedPleFusedQsaStore sh_store(base_gguf, cfg, K, S, unit_bits, ple_words,
			                                 ple_scales, /*skip_shard_2=*/false);
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(sh_store, cfg, 0u, 1u, true, true) == 0);

			KvPoolConfig kv_cfg{64u, 2u, 32u, KvCacheType::F16, KvCacheType::F16};
			CHECK(hip->alloc_state_paged(kv_cfg) == 0);

			mock_hip_state *st = get_state();
			const int32_t prompt[4] = {3, 5, 7, 9};
			const size_t h2d_bytes_before = st->h2d_memcpy_bytes;
			CHECK(hip->set_ple_tokens_slot(0u, prompt, 0u, 4u) == 0);
			CHECK(st->h2d_memcpy_bytes ==
			      h2d_bytes_before + 4u * 4u * K * sizeof(float));
			CHECK(hip->embed_tokens(prompt, 4u) == 0);
			CHECK(hip->run_layer_range_slot(0u, 1u, 0u, 0u, 4u) == 0);

			const BatchItem batch[2] = {{0u, 4u}, {1u, 0u}};
			const int32_t btoks[2] = {11, 13};
			CHECK(hip->set_ple_tokens_batched(batch, btoks, 2u) == 0);
			CHECK(hip->embed_tokens(btoks, 2u) == 0);
			CHECK(hip->run_layer_range_batched(0u, 1u, batch, 2u) == 0);
		}
		CHECK(get_state()->active_allocs == 0);
		CHECK(get_state()->host_malloc_count == get_state()->host_free_count);
	}
}

} /* namespace cinder::hip_mock_test */
