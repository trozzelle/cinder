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

void test_hip_ggml_superblock_registry()
{
	struct MockLoader {
		std::vector<std::string> names;
	};
	auto mock_get_fn = [](void *ctx, const char *name, hipFunction_t &out) -> int {
		auto &ml = *static_cast<MockLoader *>(ctx);
		ml.names.emplace_back(name);
		out = reinterpret_cast<hipFunction_t>(static_cast<uintptr_t>(ml.names.size()));
		return 0;
	};

	WmmaCapture cap;
	int dummy = 0;
	const uint64_t dummy_p = reinterpret_cast<uintptr_t>(&dummy);
	HipQuantLaunchCtx lc{};
	lc.ctx = &cap;
	lc.dummy_buf = &dummy;
	lc.launch_kernel = wmma_capture_launch;

	HipQuantRegistry reg;
	MockLoader loader;
	CHECK(reg.load_functions(&loader, mock_get_fn) == 0);
	cap.names = &loader.names;

	const uint32_t d_model = 512u, d_ff = 256u, n_tok = 5u, top_k = 2u, exp_start = 1u,
		       exp_end = 3u;
	void *const x_ptr = wmma_ptr(0x5000u), *const ids_ptr = wmma_ptr(0x6000u),
		    *const act_ptr = wmma_ptr(0x8000u);
	void *const wt_ptr = wmma_ptr(0x7000u), *const out_ptr = wmma_ptr(0x9000u);

	for (const SuperBlockCase &c : kSuperBlockCases) {
		const std::string tag = c.tag;
		const uint32_t row_bytes = (d_model / 256u) * c.block_bytes;

		/* Bundle validation accepts whole 256-element super-blocks with a long-enough row only. */
		WeightBundle wb{};
		wb.format = WeightFormat::GgmlBlock;
		wb.ggml_type = c.type;
		wb.n_planes = 1u;
		wb.planes[0].layout = PlaneLayout::RowMajor;
		wb.planes[0].dtype = PlaneDtype::RawBlock;
		wb.planes[0].row_bytes = row_bytes;
		CHECK_EQ(reg.validate_bundle(wb, d_model, 8u, false), 0);
		CHECK_EQ(reg.validate_bundle(wb, d_model - 128u, 8u, false),
		         -EINVAL); /* 384: not a whole number of blocks */
		CHECK_EQ(reg.validate_bundle(wb, d_model + 256u, 8u, false),
		         -EINVAL); /* row_bytes too small for K */
		wb.planes[0].expert_stride = 8ull * row_bytes;
		CHECK_EQ(reg.validate_bundle(wb, d_model, 8u, true), 0);
		wb.planes[0].expert_stride = 8ull * row_bytes - 1u;
		CHECK_EQ(reg.validate_bundle(wb, d_model, 8u, true), -EINVAL);

		/* Embedding rows decode through embed_lookup with the upstream GGUF type id (decode id, then id buffer). */
		const HipWeight emb = wmma_ggml_weight(c.type, d_model, 70u, 0x1000u);
		CHECK_EQ(emb.row_bytes[0], row_bytes);
		cap.sig = kSigGgmlEmbed;
		cap.launches.clear();
		CHECK(reg.launch_embed(lc, emb, nullptr, out_ptr, 1u, d_model, 7) == 0);
		CHECK(wmma_expect_launch(
			cap, "embed_lookup", 1u, 1u, 256u,
			{0x1000u, dummy_p, 0x9000u, 1u, d_model, row_bytes, c.id, 7u}));
		cap.launches.clear();
		CHECK(reg.launch_embed(lc, emb, ids_ptr, out_ptr, 4u, d_model, -1) == 0);
		CHECK(wmma_expect_launch(
			cap, "embed_lookup", 4u, 1u, 256u,
			{0x1000u, 0x6000u, 0x9000u, 4u, d_model, row_bytes, c.id, 0xFFFFFFFFu}));

		/* Per-token SwiGLU gate+up: split gate / up tensors, then one fused [gate; up] tensor. */
		const HipExpertWeight g = wmma_ggml_expert(c.type, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight u = wmma_ggml_expert(c.type, d_model, d_ff, 4u, 0x3000u);
		const HipExpertWeight gf =
			wmma_ggml_expert(c.type, d_model, 2u * d_ff, 4u, 0x2000u);
		const HipExpertWeight dn = wmma_ggml_expert(c.type, d_ff, d_model, 4u, 0x4000u);
		cap.sig = kSigGgmlMoeGU;
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids_ptr, act_ptr, n_tok,
		                             d_model, d_ff, top_k, exp_start, exp_end) == 0);
		CHECK(wmma_expect_launch(
			cap, "moe_gate_up_swiglu_" + tag, (d_ff + 3u) / 4u, n_tok * top_k, 128u,
			{0x5000u, 0x2000u, 0x3000u, 0x6000u, 0x8000u, n_tok, d_model, d_ff, top_k,
		         exp_start, exp_end, g.row_bytes[0], u.row_bytes[0], g.expert_stride[0],
		         u.expert_stride[0], 0u}));
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, gf, gf, true, ids_ptr, act_ptr, n_tok,
		                             d_model, d_ff, top_k, exp_start, exp_end) == 0);
		CHECK(wmma_expect_launch(
			cap, "moe_gate_up_swiglu_" + tag, (d_ff + 3u) / 4u, n_tok * top_k, 128u,
			{0x5000u, 0x2000u, 0x2000u, 0x6000u, 0x8000u, n_tok, d_model, d_ff, top_k,
		         exp_start, exp_end, gf.row_bytes[0], gf.row_bytes[0], gf.expert_stride[0],
		         gf.expert_stride[0], static_cast<uint64_t>(d_ff) * gf.row_bytes[0]}));

		/* Per-token weighted down reduce. */
		cap.sig = kSigGgmlMoeDown;
		cap.launches.clear();
		CHECK(reg.launch_moe_down(lc, act_ptr, dn, ids_ptr, wt_ptr, out_ptr, n_tok, d_model,
		                          d_ff, top_k, exp_start, exp_end) == 0);
		CHECK(wmma_expect_launch(
			cap, "moe_down_weighted_reduce_" + tag, (d_model + 3u) / 4u, n_tok, 128u,
			{0x8000u, 0x4000u, 0x6000u, 0x7000u, 0x9000u, n_tok, d_model, d_ff, top_k,
		         exp_start, exp_end, dn.row_bytes[0], dn.expert_stride[0]}));
	}

	/* Mixed gate / up types run the generic kernel, which switches on the two upstream GGUF type ids. */
	cap.sig = kSigGgmlMoeGUGen;
	size_t n_pairs = 0u;
	for (const SuperBlockCase &a : kSuperBlockCases) {
		for (const SuperBlockCase &b : kSuperBlockCases) {
			if (a.id == b.id)
				continue;
			const HipExpertWeight g =
				wmma_ggml_expert(a.type, d_model, d_ff, 4u, 0x2000u);
			const HipExpertWeight u =
				wmma_ggml_expert(b.type, d_model, d_ff, 4u, 0x3000u);
			cap.launches.clear();
			CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids_ptr, act_ptr,
			                             n_tok, d_model, d_ff, top_k, exp_start,
			                             exp_end) == 0);
			CHECK(wmma_expect_launch(cap, "moe_gate_up_swiglu_generic",
			                         (d_ff + 3u) / 4u, n_tok * top_k, 128u,
			                         {0x5000u, 0x2000u, 0x3000u, 0x6000u, 0x8000u,
			                          n_tok, d_model, d_ff, top_k, exp_start, exp_end,
			                          a.id, b.id, g.row_bytes[0], u.row_bytes[0],
			                          g.expert_stride[0], u.expert_stride[0], 0u}));
			n_pairs++;
		}
	}
	CHECK_EQ(n_pairs, 20u);
	{
		/* A K-quant that predates these formats mixes with an I-quant through the same generic kernel. */
		const HipExpertWeight g =
			wmma_ggml_expert(GgmlType::Q4_K, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight u =
			wmma_ggml_expert(GgmlType::IQ3_S, d_model, d_ff, 4u, 0x3000u);
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids_ptr, act_ptr, n_tok,
		                             d_model, d_ff, top_k, exp_start, exp_end) == 0);
		CHECK(wmma_expect_launch(
			cap, "moe_gate_up_swiglu_generic", (d_ff + 3u) / 4u, n_tok * top_k, 128u,
			{0x5000u, 0x2000u, 0x3000u, 0x6000u, 0x8000u, n_tok, d_model, d_ff, top_k,
		         exp_start, exp_end, 12u, 21u, g.row_bytes[0], u.row_bytes[0],
		         g.expert_stride[0], u.expert_stride[0], 0u}));
	}

	/* Block types without a kernel (here Q8_K, raw id 15) stay rejected on every entry point, never a wrong kernel. */
	{
		const GgmlType q8k = static_cast<GgmlType>(15u);
		WeightBundle wb{};
		wb.format = WeightFormat::GgmlBlock;
		wb.ggml_type = q8k;
		wb.n_planes = 1u;
		wb.planes[0].layout = PlaneLayout::RowMajor;
		wb.planes[0].dtype = PlaneDtype::RawBlock;
		wb.planes[0].row_bytes = 292u;
		CHECK_EQ(reg.validate_bundle(wb, 256u, 8u, false), -ENOTSUP);
		HipWeight w = wmma_ggml_weight(GgmlType::Q2_K, d_model, 70u, 0x1000u);
		w.type = q8k;
		HipExpertWeight e = wmma_ggml_expert(GgmlType::Q2_K, d_model, d_ff, 4u, 0x2000u);
		e.type = q8k;
		cap.launches.clear();
		CHECK_EQ(reg.launch_embed(lc, w, nullptr, out_ptr, 1u, d_model, 7), -EINVAL);
		CHECK_EQ(reg.launch_matmul(lc, x_ptr, 1u, w, nullptr, out_ptr), -EINVAL);
		CHECK_EQ(reg.launch_matmul(lc, x_ptr, 64u, w, nullptr, out_ptr), -EINVAL);
		CHECK_EQ(reg.launch_moe_gate_up(lc, x_ptr, e, e, false, ids_ptr, act_ptr, n_tok,
		                                d_model, d_ff, top_k, exp_start, exp_end),
		         -ENOTSUP);
		CHECK_EQ(reg.launch_moe_down(lc, act_ptr, e, ids_ptr, wt_ptr, out_ptr, n_tok,
		                             d_model, d_ff, top_k, exp_start, exp_end),
		         -EINVAL);
		CHECK(cap.launches.empty());
	}
	std::printf("  [PASS] K-/I-quant super-block registry: bundle validation, embed ids, "
	            "per-token MoE, mixed-type pairs\n");

	/* Verify the 9 new GGUF quant types + 2-plane kGgmlFlagHasGlobalScale across all HIP launchers. */
	{
		struct NewGgmlCase {
			GgmlType type;
			const char *tag;
			uint32_t id;
		};
		static const NewGgmlCase kNewCases[] = {
			{GgmlType::Q4_1, "q4_1", 3u},        {GgmlType::MXFP4, "mxfp4", 39u},
			{GgmlType::IQ2_XXS, "iq2_xxs", 16u}, {GgmlType::IQ2_XS, "iq2_xs", 17u},
			{GgmlType::IQ1_S, "iq1_s", 19u},     {GgmlType::IQ2_S, "iq2_s", 22u},
			{GgmlType::IQ1_M, "iq1_m", 29u},     {GgmlType::TQ1_0, "tq1_0", 34u},
			{GgmlType::TQ2_0, "tq2_0", 35u},
		};
		static constexpr const char *kSigEmbedGs = "ppp"
							   "uuuuu"
							   "pu";
		static constexpr const char *kSigDenseGs = "pppp"
							   "uuuuu"
							   "pu";
		static constexpr const char *kSigMoeGUGs = "ppppp"
							   "uuuuuuuu"
							   "qqq"
							   "puqpuq";
		static constexpr const char *kSigMoeDnGs = "ppppp"
							   "uuuuuuu"
							   "q"
							   "puq";
		static constexpr const char *kSigGrpGUGs = "pppppp"
							   "uuuu"
							   "qqq"
							   "puqpuq";
		static constexpr const char *kSigGrpDnGs = "ppppp"
							   "uuu"
							   "q"
							   "puq";
		static constexpr const char *kSigBlocksGs = "ppp"
							    "uuuuuuu"
							    "ppp"
							    "uu"
							    "pu";

		auto make_scaled_w = [&](GgmlType t, uint64_t s_addr) {
			HipWeight w = wmma_ggml_weight(t, d_model, 70u, 0x1000u);
			w.n_planes = 2u;
			w.format_flags = kGgmlFlagHasGlobalScale;
			w.bufs[1] = reinterpret_cast<void *>(s_addr);
			w.plane_dtypes[1] = PlaneDtype::F32;
			w.plane_layouts[1] = PlaneLayout::InputVec;
			w.row_bytes[1] = 0u;
			w.tile_row_phase[1] = 0u;
			return w;
		};
		auto make_scaled_e = [&](GgmlType t, uint64_t base, uint64_t s_addr,
		                         uint64_t s_stride) {
			HipExpertWeight e = wmma_ggml_expert(t, d_model, d_ff, 4u, base);
			e.n_planes = 2u;
			e.format_flags = kGgmlFlagHasGlobalScale;
			e.bufs[1] = reinterpret_cast<void *>(s_addr);
			e.plane_dtypes[1] = PlaneDtype::F32;
			e.plane_layouts[1] = PlaneLayout::InputVec;
			e.row_bytes[1] = 0u;
			e.expert_stride[1] = s_stride;
			return e;
		};

		/* Validate 2-plane bundle acceptance and malformed rejections. */
		WeightBundle wb{};
		wb.format = WeightFormat::GgmlBlock;
		wb.ggml_type = GgmlType::MXFP4;
		wb.n_planes = 2u;
		wb.format_flags = kGgmlFlagHasGlobalScale;
		wb.materialized = false;
		wb.planes[0].layout = PlaneLayout::RowMajor;
		wb.planes[0].dtype = PlaneDtype::RawBlock;
		wb.planes[0].row_bytes =
			static_cast<uint32_t>(ggml_row_nbytes(GgmlType::MXFP4, d_model));
		wb.planes[1].layout = PlaneLayout::InputVec;
		wb.planes[1].dtype = PlaneDtype::F32;
		wb.planes[1].nbytes = 4u;
		wb.planes[1].expert_stride = 0u;
		CHECK_EQ(reg.validate_bundle(wb, d_model, 70u, false), 0);
		wb.planes[1].nbytes = 16u;
		wb.planes[1].expert_stride = 4u;
		CHECK_EQ(reg.validate_bundle(wb, d_model, 70u, true), 0);
		wb.format_flags = 0u; /* 2 planes without flag */
		CHECK_EQ(reg.validate_bundle(wb, d_model, 70u, true), -EINVAL);
		wb.format_flags = kGgmlFlagHasGlobalScale | (1u << 5); /* unknown flag */
		CHECK_EQ(reg.validate_bundle(wb, d_model, 70u, true), -EINVAL);
		wb.format_flags = kGgmlFlagHasGlobalScale;
		wb.planes[1].layout = PlaneLayout::RowMajor;
		CHECK_EQ(reg.validate_bundle(wb, d_model, 70u, true), -EINVAL);
		wb.planes[1].layout = PlaneLayout::InputVec;
		wb.planes[1].expert_stride = 4u;
		wb.planes[0].nbytes = static_cast<size_t>(wb.planes[0].row_bytes) * 70u * 4u;
		wb.planes[1].nbytes = 8u; /* truncated for 4 experts */
		CHECK_EQ(reg.validate_bundle(wb, d_model, 70u, true), -EINVAL);
		wb.planes[1].nbytes = 16u;
		CHECK_EQ(reg.validate_bundle(wb, d_model, 70u, true), 0);
		wb.materialized = true;
		wb.planes[1].data = nullptr;
		CHECK_EQ(reg.validate_bundle(wb, d_model, 70u, true), -EINVAL);
		const float ok_sc[4] = {1.0f, 0.5f, 2.0f, 0.25f};
		wb.planes[1].data = reinterpret_cast<const uint8_t *>(ok_sc);
		CHECK_EQ(reg.validate_bundle(wb, d_model, 70u, true), 0);
		const float nan_sc[4] = {1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f,
		                         0.25f};
		wb.planes[1].data = reinterpret_cast<const uint8_t *>(nan_sc);
		CHECK_EQ(reg.validate_bundle(wb, d_model, 70u, true), -EINVAL);
		const float inf_sc[4] = {1.0f, 0.5f, std::numeric_limits<float>::infinity(), 0.25f};
		wb.planes[1].data = reinterpret_cast<const uint8_t *>(inf_sc);
		CHECK_EQ(reg.validate_bundle(wb, d_model, 70u, true), -EINVAL);

		void *tmap_ptr = reinterpret_cast<void *>(0xA000u);
		void *tcnt_ptr = reinterpret_cast<void *>(0xB000u);
		void *fl_ptr = reinterpret_cast<void *>(0xC000u);

		for (const NewGgmlCase &c : kNewCases) {
			const std::string tag = c.tag;
			const HipWeight sw = make_scaled_w(c.type, 0xD100u);
			const HipExpertWeight sg = make_scaled_e(c.type, 0x2000u, 0xD200u, 4u);
			const HipExpertWeight su = make_scaled_e(c.type, 0x3000u, 0xD300u, 0u);
			const HipExpertWeight sd = make_scaled_e(c.type, 0x4000u, 0xD400u, 4u);

			/* Scaled embed_lookup */
			cap.sig = kSigEmbedGs;
			cap.launches.clear();
			CHECK_EQ(reg.launch_embed(lc, sw, nullptr, out_ptr, 1u, d_model, 5), 0);
			CHECK(wmma_expect_launch(cap, "embed_lookup", 1u, 1u, 256u,
			                         {0x1000u, reinterpret_cast<uint64_t>(lc.dummy_buf),
			                          0x9000u, 1u, d_model, sw.row_bytes[0], c.id, 5u,
			                          0xD100u, 1u}));

			/* Scaled dense scalar + WMMA matmul */
			cap.sig = kSigDenseGs;
			cap.launches.clear();
			lc.matmul_path = MatmulPath::Scalar;
			CHECK_EQ(reg.launch_matmul(lc, x_ptr, 1u, sw, nullptr, out_ptr), 0);
			CHECK(wmma_expect_launch(
				cap, "matmul_" + tag, (70u + 3u) / 4u, 1u, 128u,
				{0x5000u, 0x1000u, reinterpret_cast<uint64_t>(lc.dummy_buf),
			         0x9000u, 1u, d_model, 70u, sw.row_bytes[0], 0u, 0xD100u, 1u}));
			cap.launches.clear();
			lc.matmul_path = MatmulPath::Wmma;
			CHECK_EQ(reg.launch_matmul(lc, x_ptr, 64u, sw, nullptr, out_ptr), 0);
			CHECK(wmma_expect_launch(
				cap, "matmul_" + tag + "_wmma", 2u, 1u, 128u,
				{0x5000u, 0x1000u, reinterpret_cast<uint64_t>(lc.dummy_buf),
			         0x9000u, 64u, d_model, 70u, sw.row_bytes[0], 0u, 0xD100u, 1u}));

			/* Scaled MoE decode gate+up and down */
			cap.sig = kSigMoeGUGs;
			cap.launches.clear();
			CHECK_EQ(reg.launch_moe_gate_up(lc, x_ptr, sg, su, false, ids_ptr, act_ptr,
			                                n_tok, d_model, d_ff, top_k, exp_start,
			                                exp_end),
			         0);
			CHECK(wmma_expect_launch(cap, "moe_gate_up_swiglu_" + tag, (d_ff + 3u) / 4u,
			                         n_tok * top_k, 128u,
			                         {0x5000u,
			                          0x2000u,
			                          0x3000u,
			                          0x6000u,
			                          0x8000u,
			                          n_tok,
			                          d_model,
			                          d_ff,
			                          top_k,
			                          exp_start,
			                          exp_end,
			                          sg.row_bytes[0],
			                          su.row_bytes[0],
			                          sg.expert_stride[0],
			                          su.expert_stride[0],
			                          0u,
			                          0xD200u,
			                          1u,
			                          4u,
			                          0xD300u,
			                          1u,
			                          0u}));

			cap.sig = kSigMoeDnGs;
			cap.launches.clear();
			CHECK_EQ(reg.launch_moe_down(lc, act_ptr, sd, ids_ptr, wt_ptr, out_ptr,
			                             n_tok, d_model, d_ff, top_k, exp_start,
			                             exp_end),
			         0);
			CHECK(wmma_expect_launch(cap, "moe_down_weighted_reduce_" + tag,
			                         (d_model + 3u) / 4u, n_tok, 128u,
			                         {0x8000u, 0x4000u, 0x6000u, 0x7000u, 0x9000u,
			                          n_tok, d_model, d_ff, top_k, exp_start, exp_end,
			                          sd.row_bytes[0], sd.expert_stride[0], 0xD400u, 1u,
			                          4u}));

			/* Scaled grouped WMMA MoE gate+up and down */
			CHECK(reg.supports_grouped_moe_layer(sg, su, false, sd, 64u));
			cap.sig = kSigGrpGUGs;
			cap.launches.clear();
			CHECK_EQ(reg.launch_moe_grouped_gate_up(lc, x_ptr, sg, su, false, tmap_ptr,
			                                        tcnt_ptr, act_ptr, 4u, d_model,
			                                        d_ff, 64u),
			         0);
			CHECK(wmma_expect_launch(
				cap, "moe_grouped_gate_up_swiglu_" + tag + "_wmma",
				(d_ff + 63u) / 64u, 4u, 128u,
				{0x5000u, 0x2000u, 0x3000u, 0xA000u, 0xB000u, 0x8000u, d_model,
			         d_ff, sg.row_bytes[0], su.row_bytes[0], sg.expert_stride[0],
			         su.expert_stride[0], 0u, 0xD200u, 1u, 4u, 0xD300u, 1u, 0u}));

			cap.sig = kSigGrpDnGs;
			cap.launches.clear();
			CHECK_EQ(reg.launch_moe_grouped_down(lc, act_ptr, sd, tmap_ptr, tcnt_ptr,
			                                     out_ptr, 4u, d_ff, d_model, 64u),
			         0);
			CHECK(wmma_expect_launch(cap, "moe_grouped_down_" + tag + "_wmma",
			                         (d_model + 63u) / 64u, 4u, 128u,
			                         {0x8000u, 0x4000u, 0xA000u, 0xB000u, 0x9000u, d_ff,
			                          d_model, sd.row_bytes[0], sd.expert_stride[0],
			                          0xD400u, 1u, 4u}));

			/* Scaled HeadScreen matmul_ggml_blocks */
			cap.sig = kSigBlocksGs;
			cap.launches.clear();
			CHECK_EQ(reg.launch_matmul_blocks(lc, x_ptr, 1u, sw, out_ptr, 128u, 1u,
			                                  fl_ptr, nullptr, nullptr, 0u, false),
			         0);
			CHECK(wmma_expect_launch(
				cap, "matmul_ggml_blocks", 32u, 1u, 128u,
				{0x5000u, 0x1000u, 0x9000u, 1u, d_model, 70u, c.id, sw.row_bytes[0],
			         128u, 1u, 0xC000u, reinterpret_cast<uint64_t>(lc.dummy_buf),
			         reinterpret_cast<uint64_t>(lc.dummy_buf), 0u, 0u, 0xD100u, 1u}));
		}
		/* Scaled SiTU (decode + grouped WMMA), mixed-type scaled generic MoE, and zero-expert guards */
		{
			static constexpr const char *kSigSituGs = "ppppp"
								  "uuuuuuu"
								  "qquu"
								  "puq";
			static constexpr const char *kSigGrpSituGs = "pppppp"
								     "uuuu"
								     "qquu"
								     "puq";
			static constexpr const char *kSigGenGUGs = "ppppp"
								   "uuuuuuuuuu"
								   "qqq"
								   "puqpuq";
			auto f32_bits = [](float v) -> uint64_t {
				uint32_t u = 0u;
				std::memcpy(&u, &v, sizeof(u));
				return u;
			};
			void *es_ptr = reinterpret_cast<void *>(0xE100u);
			HipExpertWeight s_situ =
				wmma_ggml_expert(GgmlType::Q4_1, d_model, 2u * d_ff, 4u, 0x2200u);
			s_situ.n_planes = 2u;
			s_situ.format_flags = kGgmlFlagHasGlobalScale;
			s_situ.bufs[1] = reinterpret_cast<void *>(0xD500u);
			s_situ.plane_dtypes[1] = PlaneDtype::F32;
			s_situ.plane_layouts[1] = PlaneLayout::InputVec;
			s_situ.row_bytes[1] = 0u;
			s_situ.expert_stride[1] = 4u;
			HipExpertWeight s_dn = make_scaled_e(GgmlType::Q4_1, 0x4400u, 0xD600u, 4u);
			CHECK(reg.supports_grouped_moe_situ_layer(s_situ, s_dn));

			cap.sig = kSigSituGs;
			cap.launches.clear();
			const uint64_t uoff_situ = static_cast<uint64_t>(d_ff) *
			                           static_cast<uint64_t>(s_situ.row_bytes[0]);
			CHECK_EQ(reg.launch_moe_gate_up_situ(lc, x_ptr, s_situ, ids_ptr, es_ptr,
			                                     act_ptr, n_tok, d_model, d_ff, top_k,
			                                     exp_start, exp_end, 4.0f, 25.0f),
			         0);
			CHECK(wmma_expect_launch(
				cap, "moe_gate_up_situ_q4_1", (d_ff + 3u) / 4u, n_tok * top_k, 128u,
				{0x5000u, 0x2200u, 0x6000u, 0xE100u, 0x8000u, n_tok, d_model, d_ff,
			         top_k, exp_start, exp_end, s_situ.row_bytes[0],
			         s_situ.expert_stride[0], uoff_situ, f32_bits(4.0f),
			         f32_bits(25.0f), 0xD500u, 1u, 4u}));

			cap.sig = kSigGrpSituGs;
			cap.launches.clear();
			CHECK_EQ(reg.launch_moe_grouped_gate_up_situ(
					 lc, x_ptr, s_situ, es_ptr, tmap_ptr, tcnt_ptr, act_ptr, 4u,
					 d_model, d_ff, exp_start, 4.0f, 25.0f),
			         0);
			CHECK(wmma_expect_launch(
				cap, "moe_grouped_gate_up_situ_q4_1_wmma", (d_ff + 63u) / 64u, 4u,
				128u,
				{0x5000u, 0x2200u, 0xE100u, 0xA000u, 0xB000u, 0x8000u, d_model,
			         d_ff, exp_start, s_situ.row_bytes[0], s_situ.expert_stride[0],
			         uoff_situ, f32_bits(4.0f), f32_bits(25.0f), 0xD500u, 1u, 4u}));

			/* Mixed-type generic MoE: scaled Q4_1 gate + unscaled MXFP4 up */
			HipExpertWeight g_sc = make_scaled_e(GgmlType::Q4_1, 0x2000u, 0xD200u, 4u);
			HipExpertWeight u_plain =
				wmma_ggml_expert(GgmlType::MXFP4, d_model, d_ff, 4u, 0x3000u);
			cap.sig = kSigGenGUGs;
			cap.launches.clear();
			CHECK_EQ(reg.launch_moe_gate_up(lc, x_ptr, g_sc, u_plain, false, ids_ptr,
			                                act_ptr, n_tok, d_model, d_ff, top_k,
			                                exp_start, exp_end),
			         0);
			CHECK(wmma_expect_launch(cap, "moe_gate_up_swiglu_generic",
			                         (d_ff + 3u) / 4u, n_tok * top_k, 128u,
			                         {0x5000u,
			                          0x2000u,
			                          0x3000u,
			                          0x6000u,
			                          0x8000u,
			                          n_tok,
			                          d_model,
			                          d_ff,
			                          top_k,
			                          exp_start,
			                          exp_end,
			                          3u,
			                          39u,
			                          g_sc.row_bytes[0],
			                          u_plain.row_bytes[0],
			                          g_sc.expert_stride[0],
			                          u_plain.expert_stride[0],
			                          0u,
			                          0xD200u,
			                          1u,
			                          4u,
			                          reinterpret_cast<uint64_t>(lc.dummy_buf),
			                          0u,
			                          0u}));

			/* Zero-expert slice (n_local == 0): valid descriptor, rejected by grouped launches, safe down zeroing */
			HipExpertWeight empty_e = g_sc;
			empty_e.n_local = 0u;
			empty_e.bufs[0] = nullptr;
			empty_e.bufs[1] = nullptr;
			CHECK(reg.supports_grouped_moe_layer(empty_e, empty_e, false, empty_e,
			                                     64u));
			CHECK_EQ(reg.launch_moe_grouped_gate_up(lc, x_ptr, empty_e, empty_e, false,
			                                        tmap_ptr, tcnt_ptr, act_ptr, 4u,
			                                        d_model, d_ff, 64u),
			         -EINVAL);
			CHECK_EQ(reg.launch_moe_grouped_down(lc, act_ptr, empty_e, tmap_ptr,
			                                     tcnt_ptr, out_ptr, 4u, d_ff, d_model,
			                                     64u),
			         -EINVAL);
			cap.sig = kSigMoeDnGs;
			cap.launches.clear();
			CHECK_EQ(reg.launch_moe_down(lc, act_ptr, empty_e, ids_ptr, wt_ptr, out_ptr,
			                             n_tok, d_model, d_ff, top_k, 2u, 2u),
			         0);
			CHECK(wmma_expect_launch(
				cap, "moe_down_weighted_reduce_q4_1", (d_model + 3u) / 4u, n_tok,
				128u,
				{0x8000u, reinterpret_cast<uint64_t>(lc.dummy_buf), 0x6000u,
			         0x7000u, 0x9000u, n_tok, d_model, d_ff, top_k, 2u, 2u,
			         empty_e.row_bytes[0], empty_e.expert_stride[0],
			         reinterpret_cast<uint64_t>(lc.dummy_buf), 1u, 4u}));
		}
		lc.matmul_path = MatmulPath::Auto;
		std::printf("  [PASS] 9 new GGML quant types + 2-plane global scale across "
		            "embed/dense/MoE/grouped/HeadScreen\n");
	}
}

} /* namespace cinder::hip_mock_test */
