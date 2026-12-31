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
#include "backend/hip_mock/hip_mock_dflash2_helpers.h"

namespace cinder::hip_mock_test
{

/*
 * DFlash2 on an mHC (Qwen4Exp, hc_mult = 4) target: tap L is the d_model-wide hc_attn readout (mixed_out) at the entry of
 * layer L + 1, as upstream SGLang captures it. The capture kernel therefore reads the buffer the attention-stage pre-mix of
 * layer L + 1 just wrote, before that layer's FFN-stage mix: the multi-launch pre-mix ending in mhc_mix_gated. The last
 * layer cannot be tapped; a checkpoint cut for the stream-concatenated residual is refused; the draft pass never touches
 * the hyper-connection kernels; and a sidecar checkpoint drafts through the target's d_model-wide embedding and lm_head.
 */
void test_hip_dflash2_mhc_target(const std::string &mock_lib_path, const std::string &hsaco_path,
                                 mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	auto set_sig = reinterpret_cast<int (*)(const char *, const char *)>(
		dlsym(mock, "mock_hip_set_signature"));
	CHECK(set_sig != nullptr);
	CHECK(register_dflash2_signatures(set_sig));
	/* xn, gate, mixed_out, n_tokens, hc_mult, d_model */
	CHECK(set_sig("mhc_mix_gated", "pppuuu") == 0);

	TempFile tf;
	write_minimal_qwen4exp_mhc_trunk_gguf(tf, 4u, 3u);
	GgufFile gguf;
	ModelConfig cfg;
	CHECK(gguf.open(tf.path) == 0);
	CHECK(gguf.parse_model_config(cfg) == 0);
	CHECK_EQ(cfg.hc_mult, 4);
	CHECK_EQ(cfg.n_layers, 3);
	CHECK_EQ(cfg.d_model, 32);
	CHECK_EQ(cfg.vocab_size, 16);

	Dflash2CkptSpec sidecar_spec;
	sidecar_spec.sidecar = true;
	TempDir ckpt("d2_mhc_ok"), sidecar("d2_mhc_side"), stream_wide("d2_mhc_wide");
	write_dflash2_checkpoint(ckpt.path, 32u, 16u, "[0, 1]", 2u);
	write_dflash2_checkpoint(sidecar.path, 32u, 16u, "[0, 1]", 2u, sidecar_spec);
	write_dflash2_checkpoint(stream_wide.path, 128u, 16u, "[0, 1]",
	                         2u); /* the 4 * d_model stream concatenation */

	/*
	 * A slot-0 forward of `rows` prompt tokens over all three four-stream layers with both taps armed: one capture per tap
	 * layer, of the hc_attn readout. The pre-mix's last launch, mhc_mix_gated, writes the readout (argument 2), and the
	 * capture kernel reads that very buffer right after the attention-stage pre-mix of layer L + 1.
	 */
	auto check_tapped_forward = [&](ComputeBackend &hip, mock_hip_state *st, uint32_t rows) {
		const char *mix = "mhc_mix_gated";
		const int mix_args = 6;
		const int out_arg = 2;
		std::vector<int32_t> prompt(rows);
		for (uint32_t i = 0u; i < rows; i++)
			prompt[i] = static_cast<int32_t>(1u + i % 15u);
		st->launch_log_count = 0;
		CHECK(hip.embed_tokens(prompt.data(), rows) == 0);
		CHECK(hip.run_layer_range_slot(0u, 3u, 0u, 0u, rows) == 0);
		CHECK(hip.sync() == 0);
		int taps = 0;
		int mixes =
			0; /* pre-mix launches so far: [attn0, ffn0, attn1, ffn1, attn2, ffn2] */
		uint64_t last_mix_out = 0u;
		for (int i = 0; i < st->launch_log_count; i++) {
			const mock_hip_launch_record &r = st->launch_log[i];
			if (std::strcmp(r.name, mix) == 0) {
				CHECK_EQ(r.n_args, mix_args);
				last_mix_out = r.args[out_arg];
				mixes++;
				continue;
			}
			if (std::strcmp(r.name, "dflash2_capture_tap") != 0)
				continue;
			CHECK_EQ(r.n_args, 6);
			CHECK_EQ(
				mixes,
				2 * (taps + 1) +
					1); /* right after the hc_attn mix of layer L + 1 (L = taps) */
			CHECK(last_mix_out != 0u &&
			      r.args[0] ==
			              last_mix_out); /* the readout buffer itself, not the stream residual */
			CHECK_EQ(r.gx, (rows * 32u + 255u) /
			                       256u); /* one thread per tap element: rows * 32 */
			CHECK_EQ(r.args[2], rows);    /* rows */
			CHECK_EQ(r.args[3], 32); /* d_model: a tap is one plain residual wide */
			CHECK_EQ(r.args[4], 64); /* row stride: n_taps * d_model */
			CHECK_EQ(r.args[5], taps * 32); /* column block of tap k */
			CHECK_EQ(alloc_bytes_of(st, r.args[1]),
			         rows * 2 * 32 *
			                 4); /* staging: d_model wide, not hc_mult * d_model */
			taps++;
		}
		CHECK_EQ(mixes, 6);
		CHECK_EQ(taps, 2);
		CHECK(dflash2_launches_decode(st));
	};

	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state(32u) == 0);
		mock_hip_state *st = get_state();

		SidecarDrafterHost *host = hip->sidecar_drafter_host();
		CHECK(host != nullptr);
		std::string err;
		SidecarDraftResult res;
		CHECK(host->load(SidecarDrafterKind::DFlash2, stream_wide.path.string(), &err) ==
		              -EINVAL &&
		      err.find("target_hidden_size") != std::string::npos);
		CHECK_EQ(host->block_size(), 0);

		auto count_launches = [&](const char *name) {
			int n = 0;
			for (int i = 0; i < st->launch_log_count; i++) {
				if (std::strcmp(st->launch_log[i].name, name) == 0)
					n++;
			}
			return n;
		};

		const std::string dirs[] = {ckpt.path.string(), sidecar.path.string()};
		for (int variant = 0; variant < 2; variant++) {
			CHECK(host->load(SidecarDrafterKind::DFlash2, dirs[variant], &err) == 0);
			CHECK_EQ(host->block_size(), 8);
			CHECK(hip->set_hidden_tap_layers({0u, 2u}) ==
			      -ENOTSUP); /* layer 2 is the last: no layer 3 readout */
			CHECK(hip->set_hidden_tap_layers({0u, 7u}) == -EINVAL);
			CHECK(hip->set_hidden_tap_layers({0u, 1u}) == 0);

			/* The slot-0 forward over the four-stream target: one capture per tap layer, of the hc_attn readout. */
			check_tapped_forward(*hip, st, 6u);
			CHECK(host->commit_taps(nullptr, 6u) == 0);

			/* The draft pass runs the drafter's own plain-residual layers: no hyper-connection kernel, one D2H copy of tokens. */
			st->launch_log_count = 0;
			st->copy_log_count = 0;
			CHECK(host->propose(3, 6u, 5u, res, false, &err) == 0);
			CHECK_EQ(res.tokens.size(), 5);
			CHECK(dflash2_launches_decode(st));
			for (int i = 0; i < st->launch_log_count; i++) {
				const std::string nm = st->launch_log[i].name;
				CHECK(nm.rfind("mhc_", 0u) != 0u);
				CHECK(nm.rfind("glm5_hc_", 0u) != 0u);
			}
			int d2h_copies = 0;
			size_t d2h_bytes = 0u;
			for (int i = 0; i < st->copy_log_count; i++) {
				if (st->copy_log[i].kind == MOCK_HIP_COPY_D2H) {
					d2h_copies++;
					d2h_bytes += st->copy_log[i].bytes;
				}
			}
			CHECK_EQ(d2h_copies, 1);
			CHECK_EQ(d2h_bytes, 7u * sizeof(int32_t));
			CHECK_EQ(count_launches("dflash2_causal_conv"), 8);
			CHECK_EQ(count_launches("dflash2_sw_gqa_attn"), 2);
			CHECK_EQ(count_launches("dflash2_selector_topk"), 1);
			const std::vector<mock_hip_launch_record> topk =
				launches_of(st, "dflash2_selector_topk");
			if (variant == 0) {
				CHECK_EQ(count_launches("dflash2_selector_greedy"), 1);
				CHECK_EQ(topk[0].args[5], 4); /* K = selector_top_k */
			} else {
				CHECK_EQ(count_launches("dflash2_selector_greedy"),
				         0); /* no selector: the unary argmax drafts */
				CHECK_EQ(topk[0].args[5], 1); /* K = 1 */
			}
		}
	}
	CHECK(get_state()->active_allocs == 0);
	CHECK(get_state()->free_while_async_pending == 0);

	/* A prefill-sized chunk (more than 16 rows) taps the same mhc_mix_gated readout. */
	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state(32u) == 0);
		SidecarDrafterHost *host = hip->sidecar_drafter_host();
		CHECK(host != nullptr);
		std::string err;
		CHECK(host->load(SidecarDrafterKind::DFlash2, ckpt.path.string(), &err) == 0);
		CHECK(hip->set_hidden_tap_layers({0u, 1u}) == 0);
		check_tapped_forward(*hip, get_state(), 20u);
	}
	CHECK(get_state()->active_allocs == 0);
	CHECK(get_state()->free_while_async_pending == 0);
}

/*
 * Speculative MTP with draft_gpu == target_gpu == HIP and no separate MTP checkpoint: the embedded MTP block loads next to the
 * trunk on ONE HipBackend (one HSACO module, no second upload of the trunk, embedding and head) and the engine serves a
 * request through it. A separate MTP checkpoint keeps two backends and uploads more.
 */
void test_hip_same_gpu_mtp_engine(const std::string &mock_lib_path, const std::string &hsaco_path,
                                  mock_hip_state *(*get_state)(), void (*reset_state)())
{
	struct Unlink {
		std::string path;
		~Unlink()
		{
			::unlink(path.c_str());
		}
	} model{cinder::test_synth::write_cycle_model(971u, 8u, /*with_mtp=*/true, "hip_mock_mtp")};

	EngineOptions o{};
	o.mode = ExecMode::Speculative;
	o.draft_mode = DraftMode::Mtp;
	o.model_path = model.path;
	o.target_gpu = GpuChoice::Hip;
	o.draft_gpu = GpuChoice::Hip;
	o.hip_lib_path = mock_lib_path;
	o.hsaco_path = hsaco_path;
	o.draft_tokens = 2u;
	o.context_len = 64u;
	o.prefill_chunk = 8u;
	o.wire_f32 = true;
	o.max_batch_size = 1u;
	o.prefix_cache_slots = 0u;
	o.matmul_path = MatmulPath::Scalar;

	std::string err;
	size_t one_backend_h2d = 0u;
	int one_backend_mallocs = 0;
	int one_backend_get_fn = 0;
	reset_state();
	{
		DualGpuEngine eng;
		CHECK(eng.init(o, &err) == 0);
		mock_hip_state *st = get_state();
		CHECK_EQ(st->module_load_count, 1);
		CHECK(st->active_allocs > 0);
		one_backend_h2d = st->h2d_memcpy_bytes;
		one_backend_mallocs = st->malloc_count;
		one_backend_get_fn = st->get_fn_calls;

		std::vector<int32_t> prompt;
		for (int32_t t = 5; t < 13; t++)
			prompt.push_back(t);
		RunStats stats{};
		CHECK(eng.generate(prompt, 6u, stats, nullptr, &err) == 0);
		CHECK(stats.generated_tokens == 6u && stats.spec_rounds > 0u);
		CHECK_EQ(st->module_load_count, 1);
	}
	CHECK_EQ(get_state()->active_allocs, 0);
	CHECK_EQ(get_state()->module_unload_count, 1);
	CHECK_EQ(get_state()->free_while_async_pending, 0);

	reset_state();
	{
		EngineOptions sep = o;
		sep.mtp_model_path = model.path;
		DualGpuEngine eng;
		CHECK(eng.init(sep, &err) == 0);
		mock_hip_state *st = get_state();
		CHECK_EQ(st->module_load_count, 1);
		CHECK(st->get_fn_calls > one_backend_get_fn);
		CHECK(st->h2d_memcpy_bytes > one_backend_h2d);
		CHECK(st->malloc_count > one_backend_mallocs);
	}
	CHECK_EQ(get_state()->active_allocs, 0);
	CHECK_EQ(get_state()->module_unload_count, 1);
}

/*
 * Edge cases for HIP DFlash2: ring wrap & skip (> kv_cap), chunked ingest (> 128 rows), position-gap restart,
 * rollback at/below ring watermark, upload/ingest/draft fault injection with stream drain & zero leaks, eager
 * (non-captured) tapped 1-token forward under HIP Graph mode, and DualGpuEngine DraftMode::DFlash2 on HIP.
 */
void test_hip_dflash2_edge_cases_and_engine(const std::string &mock_lib_path,
                                            const std::string &hsaco_path,
                                            mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	auto set_sig = reinterpret_cast<int (*)(const char *, const char *)>(
		dlsym(mock, "mock_hip_set_signature"));
	CHECK(set_sig != nullptr);

	TempFile q3_tf;
	write_minimal_qwen3_gguf(q3_tf, 16u, GgmlType::F16);
	GgufFile q3_gguf;
	ModelConfig q3_cfg;
	CHECK(q3_gguf.open(q3_tf.path) == 0);
	CHECK(q3_gguf.parse_model_config(q3_cfg) == 0);

	TempDir ckpt("dflash2_edge");
	write_dflash2_checkpoint(ckpt.path, q3_cfg.d_model, q3_cfg.vocab_size, "[0, 1]", 2u);

	/* 1. Upload memcpy failure cleans up every allocation cleanly. */
	reset_state();
	CHECK(register_dflash2_signatures(set_sig));
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(q3_gguf, q3_cfg, 0u, q3_cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state(256u) == 0);
		mock_hip_state *st = get_state();
		auto *host = hip->sidecar_drafter_host();
		CHECK(host != nullptr);
		st->fail_memcpy_after = 2;
		std::string err;
		CHECK(host->load(SidecarDrafterKind::DFlash2, ckpt.path.string(), &err) != 0);
		st->fail_memcpy_after = -1;
		CHECK_EQ(host->block_size(), 0u);
		/* Subsequent clean load succeeds on the same backend. */
		CHECK(host->load(SidecarDrafterKind::DFlash2, ckpt.path.string(), &err) == 0);
		CHECK_EQ(host->block_size(), 8u);
	}
	CHECK_EQ(get_state()->active_allocs, 0);
	CHECK_EQ(get_state()->free_while_async_pending, 0);

	/* 2. Ring wrap, win_start > 0, commit > kv_cap (skip path), chunked ingest (>128), restart, rollback & faults. */
	reset_state();
	CHECK(register_dflash2_signatures(set_sig));
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(q3_gguf, q3_cfg, 0u, q3_cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state(256u) == 0);
		std::string err;
		auto *host = hip->sidecar_drafter_host();
		CHECK(host != nullptr);
		CHECK(host->load(SidecarDrafterKind::DFlash2, ckpt.path.string(), &err) == 0);
		CHECK(hip->set_hidden_tap_layers({0u, 1u}) == 0);
		mock_hip_state *st = get_state();

		/* Ingest 140 rows (> kv_cap=40 and > 128-row chunk size) in one commit -> skip path + win_start > 0. */
		std::vector<int32_t> long_prompt(140u, 1);
		CHECK(hip->embed_tokens(long_prompt.data(), 140u) == 0);
		CHECK(hip->run_layer_range_slot(0u, q3_cfg.n_layers, 0u, 0u, 140u) == 0);
		CHECK(hip->sync() == 0);
		CHECK(host->commit_taps(nullptr, 140u) == 0);

		SidecarDraftResult res;
		st->launch_log_count = 0;
		CHECK(host->propose(2, 140u, 4u, res, false, &err) == 0);
		CHECK_EQ(res.tokens.size(), 4u);
		const auto attn = launches_of(st, "dflash2_sw_gqa_attn");
		CHECK_EQ(attn.size(), 2u);
		for (const auto &r : attn) {
			CHECK_EQ(r.args[10], 132); /* win_start = 140 - 8 */
			CHECK_EQ(r.args[11], 8);   /* win_len = sliding_window */
			CHECK_EQ(r.shared, (8u + 8u) * sizeof(float));
		}

		/* Rollback below ring_lo (100) restarts context cleanly; next draft sees win_len = 0. */
		CHECK(host->rollback_kv(50u, &err) == 0);
		st->launch_log_count = 0;
		CHECK(host->propose(2, 50u, 4u, res, false, &err) == 0);
		const auto attn_rb = launches_of(st, "dflash2_sw_gqa_attn");
		CHECK_EQ(attn_rb.size(), 2u);
		CHECK_EQ(attn_rb[0].args[10], 50);
		CHECK_EQ(attn_rb[0].args[11], 0);
		CHECK_EQ(attn_rb[0].shared, 8u * sizeof(float));

		/* Position-gap restart: draft at pos=90 after committed pos=50 restarts context to win_len = 0. */
		st->launch_log_count = 0;
		CHECK(host->propose(2, 90u, 4u, res, false, &err) == 0);
		const auto attn_gap = launches_of(st, "dflash2_sw_gqa_attn");
		CHECK_EQ(attn_gap.size(), 2u);
		CHECK_EQ(attn_gap[0].args[10], 90);
		CHECK_EQ(attn_gap[0].args[11], 0);

		/* Fault injection: ingest launch failure restarts ring, then next draft recovers cleanly. */
		std::vector<int32_t> chunk4 = {1, 2, 3, 4};
		CHECK(hip->embed_tokens(chunk4.data(), 4u) == 0);
		CHECK(hip->run_layer_range_slot(0u, q3_cfg.n_layers, 0u, 90u, 4u) == 0);
		CHECK(hip->sync() == 0);
		st->fail_launch_after = 1;
		CHECK(host->commit_taps(nullptr, 4u) != 0);
		st->fail_launch_after = -1;
		CHECK_EQ(st->pending_async_ops, 0);

		/* Fault injection: mid-queue draft failure drains stream, leaves res.tokens empty, and next draft succeeds. */
		st->fail_launch_after = 3;
		CHECK(host->propose(2, 94u, 4u, res, false, &err) != 0);
		CHECK(res.tokens.empty());
		CHECK_EQ(st->pending_async_ops, 0);
		st->fail_launch_after = -1;
		CHECK(host->propose(2, 94u, 4u, res, false, &err) == 0);
		CHECK_EQ(res.tokens.size(), 4u);
	}
	CHECK_EQ(get_state()->active_allocs, 0);
	CHECK_EQ(get_state()->free_while_async_pending, 0);

	/* 3. Tapped 1-token slot-0 forward stays eager (zero HIP Graph captures) even when graph capture is enabled. */
	::unsetenv(kHipGraphDisableEnv);
	reset_state();
	CHECK(register_dflash2_signatures(set_sig));
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(q3_gguf, q3_cfg, 0u, q3_cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state(32u) == 0);
		std::string err;
		auto *host = hip->sidecar_drafter_host();
		CHECK(host != nullptr);
		CHECK(host->load(SidecarDrafterKind::DFlash2, ckpt.path.string(), &err) == 0);
		CHECK(hip->set_hidden_tap_layers({0u, 1u}) == 0);
		const int32_t tok = 3;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		CHECK(hip->run_layer_range_slot(0u, q3_cfg.n_layers, 0u, 0u, 1u) == 0);
		CHECK(hip->sync() == 0);
		CHECK_EQ(get_state()->captures, 0);
		CHECK_EQ(get_state()->illegal_capture_ops, 0);
		CHECK(host->commit_taps(nullptr, 1u) == 0);
	}
	::setenv(kHipGraphDisableEnv, "1", 1);
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 4. Engine-level DualGpuEngine run with DraftMode::DFlash2 on GpuChoice::Hip. */
	struct Unlink {
		std::string path;
		~Unlink()
		{
			::unlink(path.c_str());
		}
	} model{cinder::test_synth::write_cycle_model(973u, 8u, /*with_mtp=*/false,
	                                              "hip_mock_d2_eng")};
	GgufFile eng_gguf;
	ModelConfig eng_cfg;
	CHECK(eng_gguf.open(model.path) == 0 && eng_gguf.parse_model_config(eng_cfg) == 0);
	TempDir eng_ckpt("dflash2_hip_eng");
	write_dflash2_checkpoint(eng_ckpt.path, eng_cfg.d_model, eng_cfg.vocab_size, "[0, 1]", 2u);

	EngineOptions o{};
	o.mode = ExecMode::Speculative;
	o.draft_mode = DraftMode::DFlash2;
	o.model_path = model.path;
	o.dflash2_model_path = eng_ckpt.path.string();
	o.target_gpu = GpuChoice::Hip;
	o.draft_gpu = GpuChoice::Hip;
	o.hip_lib_path = mock_lib_path;
	o.hsaco_path = hsaco_path;
	o.context_len = 64u;
	o.prefill_chunk = 8u;
	o.max_batch_size =
		2u; /* exercises resolve_auto_kv_pool_tokens with DFlash2 HIP VRAM estimate */
	o.prefix_cache_slots = 0u;
	o.matmul_path = MatmulPath::Scalar;

	reset_state();
	CHECK(register_dflash2_signatures(set_sig));
	{
		std::string err;
		DualGpuEngine eng;
		CHECK(eng.init(o, &err) == 0);
		mock_hip_state *st = get_state();
		CHECK_EQ(st->module_load_count, 1);
		std::vector<int32_t> prompt = {5, 6, 7, 8, 9, 10};
		RunStats stats{};
		CHECK(eng.generate(prompt, 6u, stats, nullptr, &err) == 0);
		CHECK(stats.generated_tokens == 6u && stats.spec_rounds > 0u);
		CHECK_EQ(st->module_load_count, 1);
	}
	CHECK_EQ(get_state()->active_allocs, 0);
	CHECK_EQ(get_state()->module_unload_count, 1);
	CHECK_EQ(get_state()->free_while_async_pending, 0);

	dlclose(mock);
}

} /* namespace cinder::hip_mock_test */
