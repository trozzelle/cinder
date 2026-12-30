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

/* Stage 1A HipBackend: matmul path selection, dense prefill routing and token-grouped MoE dispatch */
void test_hip_wmma_backend(const std::string &mock_lib_path, const std::string &hsaco_path,
                           mock_hip_state *(*get_state)(), void (*reset_state)())
{
	/* 1. set_matmul_path: Auto / Scalar / Wmma accepted (Auto resolves to the RDNA 4 matrix cores); Mpp
	 *    (Metal 4 only) is rejected with -ENOTSUP and leaves the previous selection untouched */
	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->active_matmul_path() == MatmulPath::Wmma);
		CHECK(hip->set_matmul_path(MatmulPath::Scalar) == 0);
		CHECK(hip->active_matmul_path() == MatmulPath::Scalar);
		CHECK(hip->set_matmul_path(MatmulPath::Mpp) == -ENOTSUP);
		CHECK(hip->active_matmul_path() == MatmulPath::Scalar);
		CHECK(hip->set_matmul_path(MatmulPath::Wmma) == 0);
		CHECK(hip->active_matmul_path() == MatmulPath::Wmma);
		CHECK(hip->set_matmul_path(MatmulPath::Mpp) == -ENOTSUP);
		CHECK(hip->active_matmul_path() == MatmulPath::Wmma);
		CHECK(hip->set_matmul_path(MatmulPath::Auto) == 0);
		CHECK(hip->active_matmul_path() == MatmulPath::Wmma);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 2. Every kernel symbol is required: a missing one (any of the 232 quant symbols, including the
	 *    *_wmma / grouped ones, the 34 SiTU ones and the 30 EXL3 ones, or the three MoE grouping kernels) fails creation with the module unloaded */
	reset_state();
	int n_symbols = 0;
	std::vector<std::string> symbol_names;
	{
		void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
		CHECK(mock != nullptr);
		auto function_name = reinterpret_cast<const char *(*)(int)>(
			dlsym(mock, "mock_hip_function_name"));
		CHECK(function_name != nullptr);
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		n_symbols = get_state()->get_fn_calls;
		for (int k = 0; k < n_symbols; k++)
			symbol_names.emplace_back(function_name(k));
	}
	CHECK(n_symbols > static_cast<int>(kSymTotal) + 3);
	for (int k = 0; k < n_symbols; k++) {
		reset_state();
		get_state()->fail_get_fn_index = k;
		if (symbol_names[static_cast<size_t>(k)].rfind("dflash2_", 0) == 0) {
			/* The DFlash2 drafter kernels are optional: a missing one only disables the DFlash2 drafter. */
			auto be_no_d2 = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(be_no_d2 != nullptr);
			std::string d2_err;
			CHECK(be_no_d2->sidecar_drafter_host() != nullptr);
			CHECK_EQ(be_no_d2->sidecar_drafter_host()->load(SidecarDrafterKind::DFlash2,
			                                                "/nonexistent", &d2_err),
			         -ENOTSUP);
			CHECK_EQ(be_no_d2->set_hidden_tap_layers({0u}), -ENOTSUP);
			be_no_d2.reset();
			CHECK(get_state()->active_allocs == 0);
			continue;
		}
		CHECK(create_hip_backend(mock_lib_path, hsaco_path) == nullptr);
		CHECK(get_state()->module_load_count == 1);
		CHECK(get_state()->module_unload_count == 1);
		CHECK(get_state()->active_allocs == 0);
	}

	/* 3. Dense prefill (Qwen3, F16 weights): n_tokens < 8 stays on the scalar kernels, n_tokens >= 8 takes the
	 *    matrix-core kernels, and an explicit Scalar selection pins the scalar kernels again */
	TempFile q3_tf;
	write_minimal_qwen3_gguf(q3_tf, 16u, GgmlType::F16);
	GgufFile q3_gguf;
	ModelConfig q3_cfg;
	CHECK(q3_gguf.open(q3_tf.path) == 0);
	CHECK(q3_gguf.parse_model_config(q3_cfg) == 0);

	/* Missing only a DFlash2-only kernel (dflash2_sw_gqa_attn) keeps tap capture enabled once a model is loaded,
	 * whereas missing dflash2_capture_tap keeps set_hidden_tap_layers returning -ENOTSUP. */
	for (int k = 0; k < n_symbols; k++) {
		const std::string &sym = symbol_names[static_cast<size_t>(k)];
		if (sym != "dflash2_capture_tap" && sym != "dflash2_sw_gqa_attn")
			continue;
		reset_state();
		get_state()->fail_get_fn_index = k;
		auto be_tap = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(be_tap != nullptr);
		CHECK_EQ(be_tap->load_model(q3_gguf, q3_cfg, 0u, q3_cfg.n_layers, true, true), 0);
		std::string d2_err;
		CHECK_EQ(be_tap->sidecar_drafter_host()->load(SidecarDrafterKind::DFlash2,
		                                              "/nonexistent", &d2_err),
		         -ENOTSUP);
		const int expected_tap_rc = (sym == "dflash2_capture_tap") ? -ENOTSUP : 0;
		CHECK_EQ(be_tap->set_hidden_tap_layers({0u}), expected_tap_rc);
		be_tap.reset();
		CHECK_EQ(get_state()->active_allocs, 0);
	}
	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(q3_gguf, q3_cfg, 0u, q3_cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state(32u) == 0);
		mock_hip_state *st = get_state();

		std::vector<int32_t> toks(16);
		for (size_t i = 0u; i < toks.size(); i++)
			toks[i] = static_cast<int32_t>(i % q3_cfg.vocab_size);
		auto prefill = [&](uint32_t n) -> int {
			st->launch_log_count = 0;
			int rc = hip->embed_tokens(toks.data(), n);
			if (rc == 0)
				rc = hip->run_layer_range(0u, q3_cfg.n_layers, 0u, n);
			return rc;
		};
		/* matmul_* launches in the mock log, split into WMMA (…_wmma) and scalar / GEMV kernels */
		auto matmuls = [&](bool wmma) -> int {
			int count = 0;
			for (int i = 0; i < st->launch_log_count; i++) {
				const std::string nm = st->launch_log[i].name;
				const bool is_wmma = nm.size() > 5u &&
				                     nm.compare(nm.size() - 5u, 5u, "_wmma") == 0;
				if (nm.rfind("matmul_", 0u) == 0 && is_wmma == wmma)
					count++;
			}
			return count;
		};

		CHECK(prefill(7u) == 0);
		CHECK_EQ(matmuls(true), 0);
		CHECK(matmuls(false) > 0);
		auto count_k = [&](const char *name) -> int {
			int count = 0;
			for (int i = 0; i < st->launch_log_count; i++) {
				if (std::strcmp(st->launch_log[i].name, name) == 0)
					count++;
			}
			return count;
		};
		/* 2-layer dense model fuses pre-FFN + inter-layer residual+norm (leaving layer 0 rmsnorm & last add_residual). */
		CHECK_EQ(count_k("rmsnorm"), 1);
		CHECK_EQ(count_k("add_residual_rmsnorm"),
		         static_cast<int>(2u * q3_cfg.n_layers - 1u));
		CHECK_EQ(count_k("add_residual"), 1);
		CHECK(prefill(8u) == 0);
		CHECK(matmuls(true) > 0);
		CHECK_EQ(matmuls(false), 0);
		CHECK(prefill(16u) == 0);
		const int wmma_matmuls_16 = matmuls(true);
		CHECK(wmma_matmuls_16 > 0);

		CHECK(hip->set_matmul_path(MatmulPath::Scalar) == 0);
		CHECK(prefill(16u) == 0);
		CHECK_EQ(matmuls(true), 0);
		CHECK(matmuls(false) > 0);
		CHECK(hip->set_matmul_path(MatmulPath::Wmma) == 0);
		CHECK(prefill(16u) == 0);
		CHECK_EQ(matmuls(true), wmma_matmuls_16);
		CHECK_EQ(matmuls(false), 0);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 3b. F32 projection weights keep the exact FP32 scalar kernels at every batch size and path */
	{
		TempFile q3_f32_tf;
		write_minimal_qwen3_gguf(q3_f32_tf);
		GgufFile q3f_gguf;
		ModelConfig q3f_cfg;
		CHECK(q3f_gguf.open(q3_f32_tf.path) == 0);
		CHECK(q3f_gguf.parse_model_config(q3f_cfg) == 0);
		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(q3f_gguf, q3f_cfg, 0u, q3f_cfg.n_layers, true,
			                      true) == 0);
			CHECK(hip->alloc_state(32u) == 0);
			mock_hip_state *st = get_state();
			std::vector<int32_t> toks(16);
			for (size_t i = 0u; i < toks.size(); i++)
				toks[i] = static_cast<int32_t>(i % q3f_cfg.vocab_size);
			for (MatmulPath p : {MatmulPath::Auto, MatmulPath::Wmma}) {
				CHECK(hip->set_matmul_path(p) == 0);
				st->launch_log_count = 0;
				CHECK(hip->embed_tokens(toks.data(), 16u) == 0);
				CHECK(hip->run_layer_range(0u, q3f_cfg.n_layers, 0u, 16u) == 0);
				int scalar = 0, wmma = 0;
				for (int i = 0; i < st->launch_log_count; i++) {
					const std::string nm = st->launch_log[i].name;
					if (nm.rfind("matmul_", 0u) != 0u)
						continue;
					if (nm.size() > 5u &&
					    nm.compare(nm.size() - 5u, 5u, "_wmma") == 0)
						wmma++;
					else
						scalar++;
				}
				CHECK_EQ(wmma, 0);
				CHECK(scalar > 0);
			}
		}
		CHECK(get_state()->active_allocs == 0);
	}

	/* 3c. K-quant / I-quant projections and token embedding end to end (Qwen3, d_model = d_ff = 256, head_dim 128):
	 *     the embedding decodes through embed_lookup, n_tokens < 8 runs matmul_<fmt>, n_tokens >= 8 matmul_<fmt>_wmma,
	 *     and a pinned Scalar path keeps the scalar kernels */
	for (const SuperBlockCase &c : kSuperBlockCases) {
		TempFile sb_tf;
		write_minimal_qwen3_gguf(sb_tf, 128u, c.type, 256u, 256u, c.type);
		GgufFile sb_gguf;
		ModelConfig sb_cfg;
		CHECK(sb_gguf.open(sb_tf.path) == 0);
		CHECK(sb_gguf.parse_model_config(sb_cfg) == 0);
		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(sb_gguf, sb_cfg, 0u, sb_cfg.n_layers, true, true) ==
			      0);
			CHECK(hip->alloc_state(32u) == 0);
			mock_hip_state *st = get_state();
			std::vector<int32_t> toks(16);
			for (size_t i = 0u; i < toks.size(); i++)
				toks[i] = static_cast<int32_t>(i % sb_cfg.vocab_size);
			const std::string scalar_name = std::string("matmul_") + c.tag;
			const std::string wmma_name = scalar_name + "_wmma";
			auto launches_of = [&](const std::string &name) -> int {
				int count = 0;
				for (int i = 0; i < st->launch_log_count; i++) {
					if (name == st->launch_log[i].name)
						count++;
				}
				return count;
			};
			auto pass = [&](uint32_t n) -> int {
				st->launch_log_count = 0;
				int rc = hip->embed_tokens(toks.data(), n);
				if (rc == 0)
					rc = hip->run_layer_range(0u, sb_cfg.n_layers, 0u, n);
				return rc;
			};
			CHECK(pass(7u) == 0);
			CHECK_EQ(launches_of("embed_lookup"), 1);
			CHECK(launches_of(scalar_name) > 0);
			CHECK_EQ(launches_of(wmma_name), 0);
			CHECK(pass(8u) == 0);
			CHECK_EQ(launches_of("embed_lookup"), 1);
			CHECK(launches_of(wmma_name) > 0);
			CHECK_EQ(launches_of(scalar_name), 0);
			CHECK(hip->set_matmul_path(MatmulPath::Scalar) == 0);
			CHECK(pass(8u) == 0);
			CHECK(launches_of(scalar_name) > 0);
			CHECK_EQ(launches_of(wmma_name), 0);
		}
		CHECK(get_state()->active_allocs == 0);
	}

	/* 4. Token-grouped MoE on an experts-only worker (4-expert F32 model, top_k = 2, d_model = d_ff = 32) */
	TempFile moe_tf;
	write_minimal_qwen35moe_gguf(moe_tf);
	GgufFile moe_gguf;
	ModelConfig moe_cfg;
	CHECK(moe_gguf.open(moe_tf.path) == 0);
	CHECK(moe_gguf.parse_model_config(moe_cfg) == 0);
	const uint32_t top_k = moe_cfg.n_experts_used, d_model = moe_cfg.d_model,
		       d_ff = moe_cfg.d_ff_expert;
	CHECK(top_k == 2u && d_model == 32u && d_ff == 32u && moe_cfg.n_experts == 4u);
	const std::string kGu = "moe_grouped_gate_up_swiglu_f32_wmma",
			  kDn = "moe_grouped_down_f32_wmma";
	const std::string kGuScalar = "moe_gate_up_swiglu_f32",
			  kDnScalar = "moe_down_weighted_reduce_f32";
	const uint32_t gu_gx = (d_ff + 63u) / 64u, dn_gx = (d_model + 63u) / 64u;

	reset_state();
	{
		WmmaMoeWorker w;
		CHECK(wmma_open_moe_worker(w, mock_lib_path, hsaco_path, moe_gguf, moe_cfg, 0u,
		                           2u));
		mock_hip_state *st = get_state();

		/* n_tokens < kMoeGroupMinTokens keeps the per-token kernels: zero decode regression */
		for (uint32_t n : {1u, 7u}) {
			st->launch_log_count = 0;
			CHECK(wmma_run_moe(w, n, top_k, 4u) == 0);
			CHECK(wmma_per_token_sequence_ok(st, kGuScalar, kDnScalar));
		}

		/* n_tokens = 8 / 16 / 100 on 2 local experts: max_tiles = min(T, n_local + T / 64) = 2 / 2 / 5 */
		const struct {
			uint32_t n, max_tiles;
		} kGrouped[] = {{8u, 2u}, {16u, 2u}, {100u, 5u}};
		for (const auto &c : kGrouped) {
			st->launch_log_count = 0;
			CHECK(wmma_run_moe(w, c.n, top_k, 4u) == 0);
			CHECK(wmma_grouped_sequence_ok(st, kGu, kDn, gu_gx, dn_gx, c.max_tiles, c.n,
			                               top_k, d_model));
		}

		/* 200 tokens exceed the 128-token scratch capacity: scratch (grouped buffers included) is regrown and
		 * the grid bound follows the new batch: T = 400 -> max_tiles = 2 + 6 = 8 */
		st->launch_log_count = 0;
		CHECK(wmma_run_moe(w, 200u, top_k, 4u) == 0);
		CHECK(wmma_grouped_sequence_ok(st, kGu, kDn, gu_gx, dn_gx, 8u, 200u, top_k,
		                               d_model));
		/* ...and a smaller batch afterwards reuses the larger scratch with its own (smaller) bound */
		st->launch_log_count = 0;
		CHECK(wmma_run_moe(w, 16u, top_k, 4u) == 0);
		CHECK(wmma_grouped_sequence_ok(st, kGu, kDn, gu_gx, dn_gx, 2u, 16u, top_k,
		                               d_model));

		/* Scalar pins the per-token kernels, Auto / Wmma regroup */
		CHECK(w.hip->set_matmul_path(MatmulPath::Scalar) == 0);
		st->launch_log_count = 0;
		CHECK(wmma_run_moe(w, 16u, top_k, 4u) == 0);
		CHECK(wmma_per_token_sequence_ok(st, kGuScalar, kDnScalar));
		CHECK(w.hip->set_matmul_path(MatmulPath::Wmma) == 0);
		st->launch_log_count = 0;
		CHECK(wmma_run_moe(w, 16u, top_k, 4u) == 0);
		CHECK(wmma_grouped_sequence_ok(st, kGu, kDn, gu_gx, dn_gx, 2u, 16u, top_k,
		                               d_model));
	}
	CHECK(get_state()->active_allocs == 0);

	/* Full 4-expert range: max_tiles = min(32, 4) = 4 */
	reset_state();
	{
		WmmaMoeWorker w;
		CHECK(wmma_open_moe_worker(w, mock_lib_path, hsaco_path, moe_gguf, moe_cfg, 0u,
		                           4u));
		get_state()->launch_log_count = 0;
		CHECK(wmma_run_moe(w, 16u, top_k, 4u) == 0);
		CHECK(wmma_grouped_sequence_ok(get_state(), kGu, kDn, gu_gx, dn_gx, 4u, 16u, top_k,
		                               d_model));
	}
	CHECK(get_state()->active_allocs == 0);

	/* Trunk backend (not experts-only, owns experts [2, 4) + the embedded MTP block): the split-MoE local step
	 * takes the same grouped path */
	reset_state();
	{
		auto trunk = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(trunk != nullptr);
		ExpertSlice sl{};
		sl.exp_start = 2u;
		sl.exp_end = 4u;
		sl.load_mtp = true;
		CHECK(trunk->load_model(moe_gguf, moe_cfg, 0u, moe_cfg.n_layers, true, true, sl) ==
		      0);
		CHECK(trunk->alloc_state(32u) == 0);
		std::vector<int32_t> toks(16);
		for (size_t i = 0u; i < toks.size(); i++)
			toks[i] = static_cast<int32_t>(i % moe_cfg.vocab_size);
		CHECK(trunk->embed_tokens(toks.data(), 16u) == 0);
		get_state()->launch_log_count = 0;
		CHECK(trunk->run_layer_split_moe_local(0u, 16u) == 0);
		CHECK(wmma_grouped_sequence_ok(get_state(), kGu, kDn, gu_gx, dn_gx, 2u, 16u, top_k,
		                               d_model));
	}
	CHECK(get_state()->active_allocs == 0);

	/* 5. Grouped scratch policy: the Scalar path never provisions it (exactly the 6 grouping buffers
	 *    fewer), and switching to Auto afterwards re-provisions it on the next pass */
	const int allocs_scalar =
		wmma_first_pass_allocs(mock_lib_path, hsaco_path, get_state, reset_state, moe_gguf,
	                               moe_cfg, 0u, 2u, MatmulPath::Scalar, 16u);
	const int allocs_auto =
		wmma_first_pass_allocs(mock_lib_path, hsaco_path, get_state, reset_state, moe_gguf,
	                               moe_cfg, 0u, 2u, MatmulPath::Auto, 16u);
	CHECK(allocs_scalar > 0);
	CHECK_EQ(allocs_auto - allocs_scalar, 6);
	reset_state();
	{
		WmmaMoeWorker w;
		CHECK(wmma_open_moe_worker(w, mock_lib_path, hsaco_path, moe_gguf, moe_cfg, 0u, 2u,
		                           MatmulPath::Scalar));
		mock_hip_state *st = get_state();
		CHECK(wmma_run_moe(w, 16u, top_k, 4u) == 0);
		const int base = st->active_allocs;
		CHECK(w.hip->set_matmul_path(MatmulPath::Auto) == 0);
		st->launch_log_count = 0;
		CHECK(wmma_run_moe(w, 16u, top_k, 4u) == 0);
		CHECK(wmma_grouped_sequence_ok(st, kGu, kDn, gu_gx, dn_gx, 2u, 16u, top_k,
		                               d_model));
		CHECK_EQ(st->active_allocs - base, 6);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 6. Rollback: a hipMalloc failure at ANY scratch allocation of the first pass (the 6 grouping buffers
	 *    included) returns -ENOMEM with nothing leaked, and a clean retry then groups normally */
	for (int k = 0; k < allocs_auto; k++) {
		reset_state();
		WmmaMoeWorker w;
		CHECK(wmma_open_moe_worker(w, mock_lib_path, hsaco_path, moe_gguf, moe_cfg, 0u,
		                           2u));
		mock_hip_state *st = get_state();
		const int base = st->active_allocs;
		st->fail_malloc_after = k;
		const int rc = wmma_run_moe(w, 16u, top_k, 4u);
		st->fail_malloc_after = -1;
		CHECK_EQ(rc, -ENOMEM);
		CHECK_EQ(st->active_allocs, base);
		CHECK_EQ(st->pending_async_ops, 0);
		st->launch_log_count = 0;
		CHECK(wmma_run_moe(w, 16u, top_k, 4u) == 0);
		CHECK(wmma_grouped_sequence_ok(st, kGu, kDn, gu_gx, dn_gx, 2u, 16u, top_k,
		                               d_model));
		CHECK_EQ(st->active_allocs - base, allocs_auto);
	}

	/* A launch failure at ANY kernel of a grouped pass surfaces as an error with the stream drained and no
	 * leaked allocation; the backend then runs the same pass cleanly */
	reset_state();
	{
		WmmaMoeWorker w;
		CHECK(wmma_open_moe_worker(w, mock_lib_path, hsaco_path, moe_gguf, moe_cfg, 0u,
		                           2u));
		mock_hip_state *st = get_state();
		CHECK(wmma_run_moe(w, 16u, top_k, 4u) == 0);
		const int base_allocs = st->active_allocs;
		const int before = st->launch_count;
		CHECK(wmma_run_moe(w, 16u, top_k, 4u) == 0);
		const int n_launches = st->launch_count - before;
		CHECK(n_launches >= 5);
		for (int k = 0; k < n_launches; k++) {
			st->fail_launch_after = k;
			const int rc = wmma_run_moe(w, 16u, top_k, 4u);
			st->fail_launch_after = -1;
			CHECK(rc != 0);
			CHECK_EQ(st->pending_async_ops, 0);
			CHECK_EQ(st->active_allocs, base_allocs);
		}
		st->launch_log_count = 0;
		CHECK(wmma_run_moe(w, 16u, top_k, 4u) == 0);
		CHECK(wmma_grouped_sequence_ok(st, kGu, kDn, gu_gx, dn_gx, 2u, 16u, top_k,
		                               d_model));
	}
	CHECK(get_state()->active_allocs == 0);

	/* 7. Local-expert bound: moe_group_tokens sorts at most 512 local experts in one workgroup. A 512-expert
	 *    slice still groups (max_tiles = min(T, n_local) = 32); a 513-expert slice falls back to the per-token
	 *    kernels and never provisions grouped scratch; a 512-expert slice of a 513-expert model groups again */
	{
		TempFile tf512;
		write_minimal_qwen35moe_gguf(tf512, 512u);
		GgufFile g512;
		ModelConfig c512;
		CHECK(g512.open(tf512.path) == 0);
		CHECK(g512.parse_model_config(c512) == 0);
		CHECK(c512.n_experts == 512u);
		reset_state();
		{
			WmmaMoeWorker w;
			CHECK(wmma_open_moe_worker(w, mock_lib_path, hsaco_path, g512, c512, 0u,
			                           512u));
			get_state()->launch_log_count = 0;
			CHECK(wmma_run_moe(w, 16u, top_k, 512u) == 0);
			CHECK(wmma_grouped_sequence_ok(get_state(), kGu, kDn, gu_gx, dn_gx, 32u,
			                               16u, top_k, d_model));
		}
		CHECK(get_state()->active_allocs == 0);

		TempFile tf513;
		write_minimal_qwen35moe_gguf(tf513, 513u);
		GgufFile g513;
		ModelConfig c513;
		CHECK(g513.open(tf513.path) == 0);
		CHECK(g513.parse_model_config(c513) == 0);
		CHECK(c513.n_experts == 513u);
		const int allocs_513 =
			wmma_first_pass_allocs(mock_lib_path, hsaco_path, get_state, reset_state,
		                               g513, c513, 0u, 513u, MatmulPath::Auto, 16u);
		const int allocs_513_scalar =
			wmma_first_pass_allocs(mock_lib_path, hsaco_path, get_state, reset_state,
		                               g513, c513, 0u, 513u, MatmulPath::Scalar, 16u);
		CHECK(allocs_513 > 0);
		CHECK_EQ(allocs_513, allocs_513_scalar);
		reset_state();
		{
			WmmaMoeWorker w;
			CHECK(wmma_open_moe_worker(w, mock_lib_path, hsaco_path, g513, c513, 0u,
			                           513u));
			get_state()->launch_log_count = 0;
			CHECK(wmma_run_moe(w, 16u, top_k, 513u) == 0);
			CHECK(wmma_per_token_sequence_ok(get_state(), kGuScalar, kDnScalar));
		}
		CHECK(get_state()->active_allocs == 0);
		reset_state();
		{
			WmmaMoeWorker w;
			CHECK(wmma_open_moe_worker(w, mock_lib_path, hsaco_path, g513, c513, 0u,
			                           512u));
			get_state()->launch_log_count = 0;
			CHECK(wmma_run_moe(w, 16u, top_k, 513u) == 0);
			CHECK(wmma_grouped_sequence_ok(get_state(), kGu, kDn, gu_gx, dn_gx, 32u,
			                               16u, top_k, d_model));
		}
		CHECK(get_state()->active_allocs == 0);
	}

	/* 8. Gate and up projections of different GGML types have no grouped kernel: the layer veto sends the pass
	 *    straight to the per-token generic gate/up kernel, with no sort or gather launched first, and it completes */
	{
		TempFile mixed_tf;
		write_minimal_qwen35moe_gguf(mixed_tf, 4u, GgmlType::F16);
		GgufFile gm;
		ModelConfig cm;
		CHECK(gm.open(mixed_tf.path) == 0);
		CHECK(gm.parse_model_config(cm) == 0);
		reset_state();
		{
			WmmaMoeWorker w;
			CHECK(wmma_open_moe_worker(w, mock_lib_path, hsaco_path, gm, cm, 0u, 2u));
			get_state()->launch_log_count = 0;
			CHECK(wmma_run_moe(w, 16u, top_k, 4u) == 0);
			const std::string names = wmma_launch_names(wmma_moe_launches(get_state()));
			CHECK(names.find("moe_group") ==
			      std::string::npos); /* moe_group_tokens + moe_grouped_* */
			CHECK(names.find("moe_gather") == std::string::npos);
			CHECK(names.find("moe_ungroup") == std::string::npos);
			const std::string tail = "moe_gate_up_swiglu_generic," + kDnScalar;
			CHECK(names.size() >= tail.size() &&
			      names.compare(names.size() - tail.size(), tail.size(), tail) == 0);
		}
		CHECK(get_state()->active_allocs == 0);
	}
}

} /* namespace cinder::hip_mock_test */
