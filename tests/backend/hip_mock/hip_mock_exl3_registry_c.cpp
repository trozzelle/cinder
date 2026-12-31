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
#include "backend/hip_mock/hip_mock_wmma_registry_helpers.h"

namespace cinder::hip_mock_test
{

void test_hip_exl3_registry_part3(WmmaRegistryRig &rig)
{
	auto &cap = rig.cap;
	auto &lc = rig.lc;
	auto &reg = rig.reg;
	auto &loader = rig.loader;
	const uint64_t dummy_p = rig.dummy_p;
	void *const x_ptr = rig.x_ptr;
	void *const y_ptr = rig.y_ptr;
	auto with_path = [&](MatmulPath p) { return rig.with_path(p); };
	constexpr auto mock_get_fn = wmma_mock_get_fn;
	using MockLoader = WmmaMockLoader;
	const auto &kShapes = kExl3Shapes;
	(void)cap;
	(void)lc;
	(void)reg;
	(void)loader;
	(void)dummy_p;
	(void)x_ptr;
	(void)y_ptr;
	(void)with_path;
	(void)mock_get_fn;
	(void)kShapes;

	/* 9. Direct handler: a partial symbol load leaves no half-populated table and reset() zeroes it */
	{
		const HipQuantOps &ops = exl3_hip_ops();
		CHECK(ops.format == WeightFormat::Exl3);
		CHECK(std::strcmp(ops.name, "exl3") == 0);
		auto empty = [](const Exl3HipState &s) -> bool {
			if (s.fn_gemv || s.fn_wmma || s.fn_moe_gu || s.fn_moe_down ||
			    s.fn_moe_grouped_gu_wmma || s.fn_moe_grouped_down_wmma ||
			    s.fn_gemv_splitk || s.fn_splitk_reduce || s.fn_moe_gu_partial ||
			    s.fn_moe_gu_reduce || s.fn_moe_down_partial || s.fn_moe_down_reduce ||
			    s.fn_gate_up_swiglu || s.fn_gate_up_splitk || s.fn_gate_up_reduce ||
			    s.fn_moe_grouped_down_acc_i32 || s.fn_wmma_a8 ||
			    s.fn_moe_grouped_gu_wmma_a8 || s.fn_moe_grouped_down_wmma_a8 ||
			    s.scratch_dev || s.scratch_bytes != 0u)
				return false;
			for (uint32_t i = 0u; i < kExl3HipHotCombos; i++) {
				if (s.spec[i].fn_gemv || s.spec[i].fn_gemv_splitk ||
				    s.spec[i].fn_wmma || s.spec[i].fn_moe_gu ||
				    s.spec[i].fn_moe_gu_partial || s.spec[i].fn_moe_down_partial ||
				    s.spec[i].fn_gate_up_swiglu || s.spec[i].fn_gate_up_splitk)
					return false;
			}
			return true;
		};
		Exl3HipState st{};
		MockLoader ok;
		CHECK(ops.load_functions(&st, &ok, mock_get_fn, nullptr) == 0);
		CHECK(ok.names.size() == 59u);
		for (size_t i = 0u; i < 56u; i++)
			CHECK_EQ_STR(ok.names[i], kExl3Symbols[i]);
		for (size_t i = 0u; i < 3u; i++)
			CHECK_EQ_STR(ok.names[56u + i], kExl3A8Symbols[i]);
		auto handle = [](uintptr_t i) -> hipFunction_t {
			return reinterpret_cast<hipFunction_t>(i);
		};
		CHECK(st.fn_gemv == handle(1u));
		CHECK(st.fn_wmma == handle(2u));
		CHECK(st.fn_moe_gu == handle(3u));
		CHECK(st.fn_moe_down == handle(4u));
		CHECK(st.fn_moe_grouped_gu_wmma == handle(5u));
		CHECK(st.fn_moe_grouped_down_wmma == handle(6u));
		CHECK(st.fn_gemv_splitk == handle(7u));
		CHECK(st.fn_splitk_reduce == handle(8u));
		CHECK(st.fn_moe_gu_partial == handle(9u));
		CHECK(st.fn_moe_gu_reduce == handle(10u));
		CHECK(st.fn_moe_down_partial == handle(11u));
		CHECK(st.fn_moe_down_reduce == handle(12u));
		CHECK(st.fn_gate_up_swiglu == handle(13u));
		CHECK(st.fn_gate_up_splitk == handle(14u));
		CHECK(st.fn_gate_up_reduce == handle(15u));
		CHECK(st.fn_moe_grouped_down_acc_i32 == handle(16u));
		CHECK(st.spec[0].fn_gemv == handle(17u));
		CHECK(st.spec[4].fn_gate_up_splitk == handle(56u));
		CHECK(st.fn_wmma_a8 == handle(57u));
		CHECK(st.fn_moe_grouped_gu_wmma_a8 == handle(58u));
		CHECK(st.fn_moe_grouped_down_wmma_a8 == handle(59u));
		for (int slot = 0; slot < 59;
		     slot++) { /* the 3 `_a8` symbols (56..58) are mandatory like the rest */
			MockLoader fl;
			Exl3HipState again =
				st; /* a previously loaded table must not survive a failed reload */
			fl.fail_at = slot;
			CHECK(ops.load_functions(&again, &fl, mock_get_fn, nullptr) == -ENOENT);
			CHECK(fl.names.size() == static_cast<size_t>(slot));
			CHECK(empty(again));
		}
		/* --fast-prefill takes the INT8 kernel only for prompt-sized batches (the handles index ok.names) */
		{
			HipQuantLaunchCtx fp_lc = lc;
			fp_lc.fast_prefill_min_tokens = kFastPrefillMinTokens;
			cap.names = &ok.names;
			cap.sig = kSigExl3Dense;
			const HipWeight w = exl3_test_weight(kShapes[2], 256u, 256u, 0x1000u);
			for (uint32_t n : {kFastPrefillMinTokens - 1u, 17u, 8u}) {
				cap.launches.clear();
				CHECK(ops.launch_matmul(&st, fp_lc, x_ptr, n, w, nullptr, y_ptr) ==
				      0);
				CHECK_EQ(cap.launches.size(), 1u);
				CHECK_EQ_STR(cap.launches[0].name, "matmul_exl3_wmma");
			}
			cap.launches.clear();
			CHECK(ops.launch_matmul(&st, fp_lc, x_ptr, kFastPrefillMinTokens, w,
			                        nullptr, y_ptr) == 0);
			CHECK_EQ(cap.launches.size(), 1u);
			CHECK_EQ_STR(cap.launches[0].name, "matmul_exl3_wmma_a8");
			cap.names = &loader.names;
		}
		ops.reset(&st, nullptr);
		CHECK(empty(st));
	}

	/* 10. Split-K GEMV, top_k-parallel + Split-K MoE down, and HipQuantDeviceOps scratch lifecycle */
	{
		struct FakeDevCtx {
			int allocs = 0;
			int frees = 0;
			size_t first_bytes = 0u;
			size_t last_bytes = 0u;
			bool fail_alloc = false;
			void *next_ptr = wmma_ptr(0x70000u);
		} fctx;
		auto fake_alloc = [](void *raw, const void *src, size_t nbytes,
		                     void *&out_dev) -> int {
			auto &c = *static_cast<FakeDevCtx *>(raw);
			if (c.fail_alloc || !src || nbytes == 0u)
				return -ENOMEM;
			if (c.allocs == 0)
				c.first_bytes = nbytes;
			c.allocs++;
			c.last_bytes = nbytes;
			out_dev = c.next_ptr;
			c.next_ptr = reinterpret_cast<void *>(
				reinterpret_cast<uintptr_t>(c.next_ptr) + 0x10000u);
			return 0;
		};
		auto fake_free = [](void *raw, void *ptr) {
			auto &c = *static_cast<FakeDevCtx *>(raw);
			if (ptr)
				c.frees++;
		};
		HipQuantDeviceOps dops{};
		dops.ctx = &fctx;
		dops.alloc_upload = fake_alloc;
		dops.free_dev = fake_free;

		HipQuantRegistry reg_sk;
		MockLoader lsk;
		CHECK(reg_sk.load_functions(&lsk, mock_get_fn, &dops) == 0);
		CHECK(fctx.allocs == 1 && fctx.frees == 0 &&
		      fctx.first_bytes == 4u * 1024u * 1024u &&
		      fctx.last_bytes == 4u * 1024u * 1024u);
		cap.names = &lsk.names;
		const uint64_t scratch_p = 0x70000u;

		/* Dense Split-K GEMV: K=4096 (32 chunks), R=4096 (32 blocks), M=1 -> split_k=8 (256 WGs), hot h8_mcg */
		const Exl3Shape s_h8 = {8u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16};
		const HipWeight w_big = exl3_test_weight(s_h8, 4096u, 4096u, 0x1000u);
		cap.sig = kSigExl3SplitK;
		cap.sig2 = kSigExl3SplitKReduce;
		cap.launches.clear();
		CHECK(reg_sk.launch_matmul(lc, x_ptr, 1u, w_big, wmma_ptr(0xB000u), y_ptr) == 0);
		CHECK(cap.launches.size() == 2u);
		{
			const WmmaLaunch &p1 = cap.launches[0];
			const WmmaLaunch &p2 = cap.launches[1];
			CHECK_EQ_STR(p1.name, "matmul_exl3_gemv_splitk_h8_mcg");
			CHECK(p1.gx == 32u && p1.gy == 1u && p1.gz == 8u && p1.bx == 128u);
			const std::vector<uint64_t> want_p1 = {
				0xA000u,
				0x1000u,
				0x1100u,
				scratch_p,
				1u,
				4096u,
				4096u,
				8u,
				static_cast<uint64_t>(Exl3Codebook::Mcg),
				static_cast<uint64_t>(PlaneDtype::F16),
				8u};
			CHECK(p1.args == want_p1);
			CHECK_EQ_STR(p2.name, "matmul_exl3_splitk_reduce");
			CHECK(p2.gx == 32u && p2.gy == 1u && p2.gz == 1u && p2.bx == 32u);
			const std::vector<uint64_t> want_p2 = {
				scratch_p, 0x1200u, 0xB000u, 0xC000u,
				1u,        4096u,   4096u,   static_cast<uint64_t>(PlaneDtype::F16),
				1u,        8u};
			CHECK(p2.args == want_p2);
		}

		/* Dense single-pass fallback when K=128 (only 1 Hadamard chunk -> cannot Split-K) */
		const HipWeight w_k128 = exl3_test_weight(s_h8, 128u, 256u, 0x1000u);
		cap.sig = kSigExl3Dense;
		cap.sig2 = nullptr;
		cap.launches.clear();
		CHECK(reg_sk.launch_matmul(lc, x_ptr, 1u, w_k128, nullptr, y_ptr) == 0);
		CHECK(cap.launches.size() == 1u &&
		      cap.launches[0].name == "matmul_exl3_gemv_h8_mcg");

		/* Dense single-pass fallback when base grid already fills >= 256 WGs (R=32768 -> gx=256, M=1) */
		const HipWeight w_wide = exl3_test_weight(s_h8, 4096u, 32768u, 0x1000u);
		cap.launches.clear();
		CHECK(reg_sk.launch_matmul(lc, x_ptr, 1u, w_wide, nullptr, y_ptr) == 0);
		CHECK(cap.launches.size() == 1u &&
		      cap.launches[0].name == "matmul_exl3_gemv_h8_mcg");

		/* Dense WMMA route still selected at n_tokens >= 8 even with Split-K scratch present */
		cap.launches.clear();
		CHECK(reg_sk.launch_matmul(lc, x_ptr, 8u, w_big, nullptr, y_ptr) == 0);
		CHECK(cap.launches.size() == 1u &&
		      cap.launches[0].name == "matmul_exl3_wmma_h8_mcg");

		/* Non-hot combo (halves=10, Inst3) launches generic matmul_exl3_gemv_splitk + reduce */
		const Exl3Shape s_gen = {10u, Exl3Codebook::Inst3, PlaneDtype::F32,
		                         PlaneDtype::F32};
		const HipWeight w_gen = exl3_test_weight(s_gen, 2048u, 256u, 0x1000u);
		cap.sig = kSigExl3SplitK;
		cap.sig2 = kSigExl3SplitKReduce;
		cap.launches.clear();
		CHECK(reg_sk.launch_matmul(lc, x_ptr, 1u, w_gen, nullptr, y_ptr) == 0);
		CHECK(cap.launches.size() == 2u &&
		      cap.launches[0].name == "matmul_exl3_gemv_splitk" &&
		      cap.launches[0].gz == 8u &&
		      cap.launches[1].name == "matmul_exl3_splitk_reduce");

		/* split_k clamps at K=256 (k_chunks=2 -> sk=2), K=384 (k_chunks=3 -> sk=3), and K=512 (k_chunks/2 -> sk=2) */
		for (auto [k_dim, want_sk] :
		     std::initializer_list<std::pair<uint32_t, unsigned int>>{
			     {256u, 2u}, {384u, 3u}, {512u, 2u}}) {
			const HipWeight wk = exl3_test_weight(s_gen, k_dim, 256u, 0x1000u);
			cap.launches.clear();
			CHECK(reg_sk.launch_matmul(lc, x_ptr, 1u, wk, nullptr, y_ptr) == 0);
			CHECK(cap.launches.size() == 2u &&
			      cap.launches[0].name == "matmul_exl3_gemv_splitk" &&
			      cap.launches[0].gz == want_sk && cap.launches[1].args[9] == want_sk);
		}

		/* top_k-parallel + Split-K MoE down: d_model=2048 (16 blocks), d_ff=1024 (8 chunks), top_k=8, M=1 ->
		 * total_slots=8, base_wgs=128, split_k=2 -> 256 WGs; hot h5_mul1 */
		const Exl3Shape s_h5 = {5u, Exl3Codebook::Mul1, PlaneDtype::BF16, PlaneDtype::F16};
		const HipExpertWeight d_moe = exl3_test_expert(s_h5, 1024u, 2048u, 4u, 0x4000u);
		void *const ids = wmma_ptr(0xD000u);
		void *const act = wmma_ptr(0xE000u);
		void *const wts = wmma_ptr(0xF000u);
		void *const out = wmma_ptr(0x9000u);
		cap.sig = kSigExl3DownPartial;
		cap.sig2 = kSigExl3DownReduce;
		cap.launches.clear();
		CHECK(reg_sk.launch_moe_down(lc, act, d_moe, ids, wts, out, 1u, 2048u, 1024u, 8u,
		                             0u, 4u) == 0);
		CHECK(cap.launches.size() == 2u);
		{
			const WmmaLaunch &p1 = cap.launches[0];
			const WmmaLaunch &p2 = cap.launches[1];
			CHECK_EQ_STR(p1.name, "moe_down_exl3_partial_h5_mul1");
			CHECK(p1.gx == 16u && p1.gy == 8u && p1.gz == 2u && p1.bx == 128u);
			const std::vector<uint64_t> want_p1 = {
				0xE000u,
				0x4000u,
				0x4100u,
				0xD000u,
				scratch_p,
				1u,
				1024u,
				8u,
				0u,
				4u,
				2048u,
				5u,
				static_cast<uint64_t>(Exl3Codebook::Mul1),
				static_cast<uint64_t>(PlaneDtype::BF16),
				2u,
				d_moe.expert_stride[0],
				d_moe.expert_stride[1]};
			CHECK(p1.args == want_p1);
			CHECK_EQ_STR(p2.name, "moe_down_exl3_reduce");
			CHECK(p2.gx == 16u && p2.gy == 1u && p2.gz == 1u && p2.bx == 32u);
			const std::vector<uint64_t> want_p2 = {
				scratch_p, 0x4200u,
				0xD000u,   0xF000u,
				0x9000u,   1u,
				2048u,     8u,
				0u,        4u,
				2048u,     static_cast<uint64_t>(PlaneDtype::F16),
				2u,        d_moe.expert_stride[2]};
			CHECK(p2.args == want_p2);
		}

		/* MoE two-pass with split_k == 1 (gz == 1): d_model=4096 (32 blocks) x top_k=8 -> 256 WGs */
		const HipExpertWeight d_moe_w = exl3_test_expert(s_h5, 1024u, 4096u, 4u, 0x4000u);
		cap.launches.clear();
		CHECK(reg_sk.launch_moe_down(lc, act, d_moe_w, ids, wts, out, 1u, 4096u, 1024u, 8u,
		                             0u, 4u) == 0);
		CHECK(cap.launches.size() == 2u &&
		      cap.launches[0].name == "moe_down_exl3_partial_h5_mul1" &&
		      cap.launches[0].gx == 32u && cap.launches[0].gy == 8u &&
		      cap.launches[0].gz == 1u && cap.launches[1].name == "moe_down_exl3_reduce" &&
		      cap.launches[1].args[12] == 1u);

		/* Non-hot MoE down launches generic moe_down_exl3_partial + moe_down_exl3_reduce */
		const HipExpertWeight d_gen = exl3_test_expert(s_gen, 1024u, 2048u, 4u, 0x4000u);
		cap.launches.clear();
		CHECK(reg_sk.launch_moe_down(lc, act, d_gen, ids, wts, out, 1u, 2048u, 1024u, 8u,
		                             0u, 4u) == 0);
		CHECK(cap.launches.size() == 2u &&
		      cap.launches[0].name == "moe_down_exl3_partial" &&
		      cap.launches[1].name == "moe_down_exl3_reduce");

		/* MoE down single-pass fallback when per_split exceeds 4 MiB scratch (129 * 4 * 2048 * 4 > 4 MiB) */
		cap.sig = kSigExl3Down;
		cap.sig2 = nullptr;
		cap.launches.clear();
		CHECK(reg_sk.launch_moe_down(lc, act, d_moe, ids, wts, out, 129u, 2048u, 1024u, 4u,
		                             0u, 4u) == 0);
		CHECK(cap.launches.size() == 1u &&
		      cap.launches[0].name == "moe_down_weighted_reduce_exl3");

		/* MoE down single-pass fallback when top_k == 1 */
		cap.launches.clear();
		CHECK(reg_sk.launch_moe_down(lc, act, d_moe, ids, wts, out, 1u, 2048u, 1024u, 1u,
		                             0u, 4u) == 0);
		CHECK(cap.launches.size() == 1u &&
		      cap.launches[0].name == "moe_down_weighted_reduce_exl3");
		/* Split-K MoE gate+up: d_model=2048 (16 chunks), d_ff=512 (4 blocks), top_k=8, M=1 ->
		 * total_slots=8, base_wgs=32, split_k=8 -> 256 WGs; hot h6_mcg */
		const Exl3Shape s_h6 = {6u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::BF16};
		const HipExpertWeight g_moe = exl3_test_expert(s_h6, 2048u, 512u, 4u, 0x5000u);
		const HipExpertWeight u_moe = exl3_test_expert(s_h6, 2048u, 512u, 4u, 0x6000u);
		cap.sig = kSigExl3GUPartial;
		cap.sig2 = kSigExl3GUReduce;
		cap.launches.clear();
		CHECK(reg_sk.launch_moe_gate_up(lc, x_ptr, g_moe, u_moe, false, ids, act, 1u, 2048u,
		                                512u, 8u, 0u, 4u) == 0);
		CHECK(cap.launches.size() == 2u);
		{
			const WmmaLaunch &p1 = cap.launches[0];
			const WmmaLaunch &p2 = cap.launches[1];
			CHECK_EQ_STR(p1.name, "moe_gate_up_exl3_partial_h6_mcg");
			CHECK(p1.gx == 4u && p1.gy == 8u && p1.gz == 8u && p1.bx == 128u);
			const std::vector<uint64_t> want_p1 = {
				0xA000u,
				0x5000u,
				0x5100u,
				0x6000u,
				0x6100u,
				0xD000u,
				scratch_p,
				1u,
				2048u,
				512u,
				8u,
				0u,
				4u,
				0u,
				512u,
				6u,
				static_cast<uint64_t>(Exl3Codebook::Mcg),
				static_cast<uint64_t>(PlaneDtype::F16),
				512u,
				6u,
				static_cast<uint64_t>(Exl3Codebook::Mcg),
				static_cast<uint64_t>(PlaneDtype::F16),
				8u,
				g_moe.expert_stride[0],
				g_moe.expert_stride[1],
				u_moe.expert_stride[0],
				u_moe.expert_stride[1]};
			CHECK(p1.args == want_p1);
			CHECK_EQ_STR(p2.name, "moe_gate_up_exl3_reduce_swiglu");
			CHECK(p2.gx == 4u && p2.gy == 8u && p2.gz == 1u && p2.bx == 32u);
			const std::vector<uint64_t> want_p2 = {
				scratch_p,
				0x5200u,
				0x6200u,
				0xD000u,
				0xE000u,
				1u,
				512u,
				8u,
				0u,
				4u,
				0u,
				static_cast<uint64_t>(PlaneDtype::BF16),
				static_cast<uint64_t>(PlaneDtype::BF16),
				8u,
				g_moe.expert_stride[2],
				u_moe.expert_stride[2]};
			CHECK(p2.args == want_p2);
		}

		/* MoE gate+up single-pass fallback when d_model=128 (cannot Split-K) */
		const HipExpertWeight g_k128 = exl3_test_expert(s_h6, 128u, 512u, 4u, 0x5000u);
		cap.sig = kSigExl3GateUp;
		cap.sig2 = nullptr;
		cap.launches.clear();
		CHECK(reg_sk.launch_moe_gate_up(lc, x_ptr, g_k128, g_k128, false, ids, act, 1u,
		                                128u, 512u, 8u, 0u, 4u) == 0);
		CHECK(cap.launches.size() == 1u &&
		      cap.launches[0].name == "moe_gate_up_swiglu_exl3_h6_mcg");

		/* Hot 6.0 bpw (h12_mcg) specialization for wide lm_head (single-pass GEMV) and narrow GEMV (Split-K) */
		const Exl3Shape s_h12 = {12u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16};
		const HipWeight w_lm_head = exl3_test_weight(s_h12, 2048u, 32768u, 0x1000u);
		cap.sig = kSigExl3Dense;
		cap.sig2 = nullptr;
		cap.launches.clear();
		CHECK(reg_sk.launch_matmul(lc, x_ptr, 1u, w_lm_head, nullptr, y_ptr) == 0);
		CHECK(cap.launches.size() == 1u &&
		      cap.launches[0].name == "matmul_exl3_gemv_h12_mcg");

		/* Fused dense EXL3 gate+up+SwiGLU: Split-K 2-pass for K=2048, R=512 (M=1), single-pass for K=128,
		 * -ENOTSUP on WMMA prefill (M=8) and non-EXL3 weights, -EINVAL on shape mismatch */
		{
			constexpr const char *kSigExl3DenseGuSingle = "pppppppp"
								      "uuuuuuuuuuuu";
			constexpr const char *kSigExl3DenseGuSplitK = "pppppp"
								      "uuuuuuuuuu";
			constexpr const char *kSigExl3DenseGuReduce = "pppp"
								      "uuuuuu";
			const HipWeight w_gate = exl3_test_weight(s_h6, 2048u, 512u, 0x3000u);
			const HipWeight w_up = exl3_test_weight(s_h6, 2048u, 512u, 0x4000u);
			cap.sig = kSigExl3DenseGuSplitK;
			cap.sig2 = kSigExl3DenseGuReduce;
			cap.launches.clear();
			CHECK(reg_sk.launch_gate_up_swiglu(lc, x_ptr, 1u, w_gate, w_up, y_ptr) ==
			      0);
			CHECK(cap.launches.size() == 2u);
			const auto &p1 = cap.launches[0];
			const auto &p2 = cap.launches[1];
			CHECK_EQ_STR(p1.name, "matmul_exl3_gate_up_splitk_h6_mcg");
			CHECK(p1.gx == 4u && p1.gy == 1u && p1.gz == 8u && p1.bx == 128u);
			const std::vector<uint64_t> want_p1 = {
				0xA000u,
				0x3000u,
				0x3100u,
				0x4000u,
				0x4100u,
				scratch_p,
				1u,
				2048u,
				512u,
				6u,
				static_cast<uint64_t>(Exl3Codebook::Mcg),
				static_cast<uint64_t>(PlaneDtype::F16),
				6u,
				static_cast<uint64_t>(Exl3Codebook::Mcg),
				static_cast<uint64_t>(PlaneDtype::F16),
				8u};
			CHECK(p1.args == want_p1);
			CHECK_EQ_STR(p2.name, "matmul_exl3_gate_up_reduce_swiglu");
			CHECK(p2.gx == 4u && p2.gy == 1u && p2.gz == 1u && p2.bx == 32u);
			const std::vector<uint64_t> want_p2 = {
				scratch_p,
				0x3200u,
				0x4200u,
				0xC000u,
				1u,
				512u,
				512u,
				static_cast<uint64_t>(PlaneDtype::BF16),
				static_cast<uint64_t>(PlaneDtype::BF16),
				8u};
			CHECK(p2.args == want_p2);

			/* Single-pass when K=128 (cannot Split-K) */
			const HipWeight w_gk128 = exl3_test_weight(s_h6, 128u, 512u, 0x3000u);
			const HipWeight w_uk128 = exl3_test_weight(s_h6, 128u, 512u, 0x4000u);
			cap.sig = kSigExl3DenseGuSingle;
			cap.sig2 = nullptr;
			cap.launches.clear();
			CHECK(reg_sk.launch_gate_up_swiglu(lc, x_ptr, 1u, w_gk128, w_uk128,
			                                   y_ptr) == 0);
			CHECK(cap.launches.size() == 1u &&
			      cap.launches[0].name == "matmul_exl3_gate_up_swiglu_h6_mcg");

			/* WMMA prefill (n_tokens=8) returns -ENOTSUP so callers stay on WMMA tensor cores */
			cap.launches.clear();
			CHECK(reg_sk.launch_gate_up_swiglu(lc, x_ptr, 8u, w_gate, w_up, y_ptr) ==
			      -ENOTSUP);
			CHECK(cap.launches.empty());

			/* Unsupported format (FP8 has no fused dense gate+up) returns -ENOTSUP; shape mismatch returns -EINVAL */
			HipWeight w_fp8{};
			w_fp8.format = WeightFormat::Fp8Block2D;
			w_fp8.K = 2048u;
			w_fp8.R = 512u;
			w_fp8.bufs[0] = reinterpret_cast<void *>(static_cast<uintptr_t>(0x9000u));
			CHECK(reg_sk.launch_gate_up_swiglu(lc, x_ptr, 1u, w_fp8, w_fp8, y_ptr) ==
			      -ENOTSUP);
			CHECK(reg_sk.launch_gate_up_swiglu(lc, x_ptr, 1u, w_gate, w_uk128, y_ptr) ==
			      -EINVAL);
		}

		/* reset() frees the pre-allocated scratch (zero leaks) */
		reg_sk.reset();
		CHECK(fctx.allocs == 1 && fctx.frees == 1);

		/* Symbol-load failure sweep with dev_ops allocates nothing when any EXL3 symbol fails */
		for (int slot = 0; slot < 55; slot++) {
			Exl3HipState bad_st{};
			MockLoader fl;
			fl.fail_at = slot;
			CHECK(exl3_hip_ops().load_functions(&bad_st, &fl, mock_get_fn, &dops) ==
			      -ENOENT);
			CHECK(fctx.allocs == 1 && fctx.frees == 1 && bad_st.scratch_dev == nullptr);
		}
		/* OOM during optional scratch pre-alloc degrades gracefully to single-pass dense & MoE with zero leaks */
		fctx.fail_alloc = true;
		MockLoader loom;
		CHECK(reg_sk.load_functions(&loom, mock_get_fn, &dops) == 0);
		cap.names = &loom.names;
		cap.sig = kSigExl3Dense;
		cap.sig2 = nullptr;
		cap.launches.clear();
		CHECK(reg_sk.launch_matmul(lc, x_ptr, 1u, w_big, nullptr, y_ptr) == 0);
		CHECK(cap.launches.size() == 1u &&
		      cap.launches[0].name == "matmul_exl3_gemv_h8_mcg");
		cap.sig = "pppppppp"
			  "uuuuuuuuuuuu";
		cap.launches.clear();
		const HipWeight w_gate_oom = exl3_test_weight(s_h6, 2048u, 512u, 0x3000u);
		const HipWeight w_up_oom = exl3_test_weight(s_h6, 2048u, 512u, 0x4000u);
		CHECK(reg_sk.launch_gate_up_swiglu(lc, x_ptr, 1u, w_gate_oom, w_up_oom, y_ptr) ==
		      0);
		CHECK(cap.launches.size() == 1u &&
		      cap.launches[0].name == "matmul_exl3_gate_up_swiglu_h6_mcg");
		cap.sig = kSigExl3Down;
		cap.launches.clear();
		CHECK(reg_sk.launch_moe_down(lc, act, d_moe, ids, wts, out, 1u, 2048u, 1024u, 8u,
		                             0u, 4u) == 0);
		CHECK(cap.launches.size() == 1u &&
		      cap.launches[0].name == "moe_down_weighted_reduce_exl3");
		reg_sk.reset();
		CHECK(fctx.allocs == 1 && fctx.frees == 1);
	}
}

} /* namespace cinder::hip_mock_test */
