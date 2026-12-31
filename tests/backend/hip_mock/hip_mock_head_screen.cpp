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

void test_hip_head_screen(const std::string &mock_lib_path, const std::string &hsaco_path,
                          mock_hip_state *(*get_state)(), void (*reset_state)())
{
	/* 1. Registry supports_matmul_blocks & launch_matmul_blocks validation/dispatch */
	{
		struct MockLoader {
			std::vector<std::string> names;
		} loader;
		auto mock_get_fn = [](void *ctx, const char *name, hipFunction_t &out) -> int {
			auto *l = static_cast<MockLoader *>(ctx);
			l->names.emplace_back(name);
			out = reinterpret_cast<hipFunction_t>(
				static_cast<uintptr_t>(l->names.size()));
			return 0;
		};
		HipQuantRegistry reg;
		CHECK(reg.load_functions(&loader, mock_get_fn) == 0);
		CHECK(reg.supports_matmul_blocks(WeightFormat::GgmlBlock));
		CHECK(reg.supports_matmul_blocks(WeightFormat::MlxAffine));
		CHECK(reg.supports_matmul_blocks(WeightFormat::Fp8Block2D));
		CHECK(reg.supports_matmul_blocks(WeightFormat::Fp4));
		CHECK(!reg.supports_matmul_blocks(WeightFormat::Exl3));
		CHECK(!reg.supports_matmul_blocks(WeightFormat::Fitq));
		CHECK(!reg.supports_matmul_blocks(WeightFormat::AwqGptq));

		struct Cap {
			struct Rec {
				hipFunction_t fn;
				unsigned int gx, gy, bx;
			} last{};
			int count = 0;
		} cap;
		HipQuantLaunchCtx lc{};
		lc.ctx = &cap;
		lc.dummy_buf = reinterpret_cast<void *>(0xD000u);
		lc.launch_kernel = [](void *ctx, hipFunction_t fn, unsigned int gx, unsigned int gy,
		                      unsigned int /*gz*/, unsigned int bx, unsigned int /*by*/,
		                      unsigned int /*bz*/, unsigned int /*shmem*/,
		                      void ** /*params*/) -> int {
			auto *c = static_cast<Cap *>(ctx);
			c->last = Cap::Rec{fn, gx, gy, bx};
			c->count++;
			return 0;
		};

		HipWeight gw{};
		gw.format = WeightFormat::GgmlBlock;
		gw.type = GgmlType::F16;
		gw.n_planes = 1u;
		gw.K = 128u;
		gw.R = 512u;
		gw.bufs[0] = reinterpret_cast<void *>(0x10000u);
		gw.row_bytes[0] = 256u;
		gw.plane_layouts[0] = PlaneLayout::RowMajor;
		gw.plane_dtypes[0] = PlaneDtype::F16;

		void *x_p = reinterpret_cast<void *>(0x20000u);
		void *y_p = reinterpret_cast<void *>(0x30000u);
		void *flg_p = reinterpret_cast<void *>(0x40000u);
		void *ids_p = reinterpret_cast<void *>(0x50000u);
		void *cnt_p = reinterpret_cast<void *>(0x60000u);
		CHECK(reg.launch_matmul_blocks(lc, x_p, 2u, gw, y_p, 2048u, 4u, flg_p, ids_p, cnt_p,
		                               16u, true) == 0);
		CHECK(cap.count == 1);
		CHECK(cap.last.gx == 16u * 32u);
		CHECK(cap.last.gy == 2u);
		CHECK(cap.last.bx == 128u);

		CHECK(reg.launch_matmul_blocks(lc, x_p, 3u, gw, y_p, 512u, 4u, flg_p, ids_p, cnt_p,
		                               16u, false) == 0);
		CHECK(cap.count == 2);
		CHECK(cap.last.gx == 4u * 32u);
		CHECK(cap.last.gy == 3u);
		CHECK(cap.last.bx == 128u);

		CHECK(reg.launch_matmul_blocks(lc, x_p, 1u, gw, y_p, 512u, 4u, flg_p, nullptr,
		                               cnt_p, 16u, true) == -EINVAL);
		CHECK(reg.launch_matmul_blocks(lc, x_p, 1u, gw, y_p, 512u, 4u, nullptr, ids_p,
		                               cnt_p, 16u, false) == -EINVAL);

		HipWeight exl = gw;
		exl.format = WeightFormat::Exl3;
		CHECK(reg.launch_matmul_blocks(lc, x_p, 1u, exl, y_p, 512u, 4u, flg_p, ids_p, cnt_p,
		                               16u, false) == -ENOTSUP);
	}

	/* 2. Small-vocab model skips HeadScreen and returns -ENOTSUP */
	{
		reset_state();
		get_state()->total_vram_bytes = 512ULL << 20;
		TempFile small_tf;
		write_minimal_qwen3_gguf(small_tf, 16u, GgmlType::F16, 128u, 256u, GgmlType::F16,
		                         16u);
		GgufFile small_gguf;
		ModelConfig small_cfg;
		CHECK(small_gguf.open(small_tf.path) == 0);
		CHECK(small_gguf.parse_model_config(small_cfg) == 0);

		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		hip->set_head_screen_mode(HeadScreenMode::Auto);
		CHECK(hip->load_model(small_gguf, small_cfg, 0u, small_cfg.n_layers, true, true) ==
		      0);
		hip->prepare_head_screen(0u);
		CHECK(hip->alloc_state(8u) == 0);
		int32_t tok = 1;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		CHECK(hip->run_layer_range(0u, small_cfg.n_layers, 0u, 1u) == 0);
		CompactLogitRow row{};
		CHECK(hip->final_norm_and_lm_head_topk(1u, true, 1u, &row) == -ENOTSUP);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 3. Large-vocab (V=65536, K=128) uploads index, runs 2-stage kernels & copies only CompactLogitRow */
	TempFile big_tf;
	write_minimal_qwen3_gguf(big_tf, 64u, GgmlType::F16, 128u, 256u, GgmlType::F16, 65536u);
	GgufFile big_gguf;
	ModelConfig big_cfg;
	CHECK(big_gguf.open(big_tf.path) == 0);
	CHECK(big_gguf.parse_model_config(big_cfg) == 0);
	CHECK(big_cfg.vocab_size == 65536u);

	{
		reset_state();
		mock_hip_state *st = get_state();
		st->total_vram_bytes = 512ULL << 20;
		st->copy_skip_h2d_data = 1;
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		hip->set_head_screen_mode(HeadScreenMode::Auto);
		CHECK(hip->load_model(big_gguf, big_cfg, 0u, big_cfg.n_layers, true, true) == 0);
		/* load_model only stages the index; nothing is uploaded until the engine calls prepare_head_screen. */
		const int h2d_after_load = st->h2d_memcpy_count;
		hip->prepare_head_screen(0u);
		/* 6 uploaded HeadScreen device buffers (codes4, scales4, enorm4, codes2, scales2, enorm6). */
		CHECK(st->h2d_memcpy_count >= h2d_after_load + 6);
		/* A second call is a no-op: the staged index is consumed once. */
		const int h2d_after_build = st->h2d_memcpy_count;
		hip->prepare_head_screen(0u);
		CHECK(st->h2d_memcpy_count == h2d_after_build);
		CHECK(hip->alloc_state(8u) == 0);

		int32_t tok = 3;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		CHECK(hip->run_layer_range(0u, big_cfg.n_layers, 0u, 1u) == 0);
		st->launch_log_count = 0;
		st->copy_log_count = 0;
		CompactLogitRow row{};
		CHECK(hip->final_norm_and_lm_head_topk(1u, true, 1u, &row) == 0);

		/* Assert exact 2-stage kernel pipeline: rmsnorm -> 4b -> mark_topk -> matmul_blocks(ids)
		 * -> refine_2b -> matmul_blocks(flags) -> gather_topk. */
		CHECK(st->launch_log_count == 7);
		CHECK(std::string(st->launch_log[0].name) == "rmsnorm");
		CHECK(std::string(st->launch_log[1].name) == "head_screen_4b");
		CHECK(st->launch_log[1].gx == 512u);
		CHECK(st->launch_log[1].gy == 1u);
		CHECK(st->launch_log[1].bx == 128u);
		CHECK(std::string(st->launch_log[2].name) == "head_screen_mark_topk");
		CHECK(st->launch_log[2].gx == 1u);
		CHECK(st->launch_log[2].bx == 256u);
		CHECK(std::string(st->launch_log[3].name) == "matmul_ggml_blocks");
		CHECK(st->launch_log[3].gx == 16u * 32u);
		CHECK(st->launch_log[3].gy == 1u);
		CHECK(st->launch_log[3].bx == 128u);
		CHECK(std::string(st->launch_log[4].name) == "head_screen_refine_2b");
		CHECK(st->launch_log[4].gx == 512u);
		CHECK(st->launch_log[4].gy == 1u);
		CHECK(std::string(st->launch_log[5].name) == "matmul_ggml_blocks");
		CHECK(st->launch_log[5].gx == 512u * 32u);
		CHECK(st->launch_log[5].gy == 1u);
		CHECK(std::string(st->launch_log[6].name) == "head_screen_gather_topk");
		CHECK(st->launch_log[6].gx == 1u);
		CHECK(st->launch_log[6].bx == 256u);

		/* Assert ONLY 1 D2H copy of sizeof(CompactLogitRow) bytes occurred (not 65536*4). */
		int d2h_cnt = 0;
		size_t d2h_bytes = 0u;
		for (int c = 0; c < st->copy_log_count; c++) {
			if (st->copy_log[c].kind == MOCK_HIP_COPY_D2H) {
				d2h_cnt++;
				d2h_bytes += st->copy_log[c].bytes;
			}
		}
		CHECK(d2h_cnt == 1);
		CHECK(d2h_bytes == sizeof(CompactLogitRow));

		/* Multi-token verify path (n_tokens=2, last_token_only=false, top_k=40). */
		int32_t toks2[2] = {4, 5};
		CHECK(hip->embed_tokens(toks2, 2u) == 0);
		CHECK(hip->run_layer_range(0u, big_cfg.n_layers, 1u, 2u) == 0);
		st->launch_log_count = 0;
		st->copy_log_count = 0;
		CompactLogitRow rows2[2]{};
		CHECK(hip->final_norm_and_lm_head_topk(2u, false, 40u, rows2) == 0);
		CHECK(st->launch_log_count == 7);
		CHECK(st->launch_log[1].gy == 2u);
		CHECK(st->launch_log[2].gx == 2u);
		CHECK(st->launch_log[6].gx == 2u);
		d2h_cnt = 0;
		d2h_bytes = 0u;
		for (int c = 0; c < st->copy_log_count; c++) {
			if (st->copy_log[c].kind == MOCK_HIP_COPY_D2H) {
				d2h_cnt++;
				d2h_bytes += st->copy_log[c].bytes;
			}
		}
		CHECK(d2h_cnt == 1);
		CHECK(d2h_bytes == 2u * sizeof(CompactLogitRow));

		/* Invalid top_k & runtime disable fallbacks. */
		CHECK(hip->final_norm_and_lm_head_topk(1u, true, 0u, &row) == -ENOTSUP);
		CHECK(hip->final_norm_and_lm_head_topk(1u, true, kCompactLogitMaxK + 1u, &row) ==
		      -ENOTSUP);
		hip->set_head_screen_mode(HeadScreenMode::Off);
		CHECK(hip->final_norm_and_lm_head_topk(1u, true, 1u, &row) == -ENOTSUP);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 3b. A failing HeadScreen launch disables the index and reports -ENOTSUP so the dense head runs instead */
	{
		reset_state();
		mock_hip_state *st = get_state();
		st->total_vram_bytes = 512ULL << 20;
		st->copy_skip_h2d_data = 1;
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		hip->set_head_screen_mode(HeadScreenMode::Auto);
		CHECK(hip->load_model(big_gguf, big_cfg, 0u, big_cfg.n_layers, true, true) == 0);
		hip->prepare_head_screen(0u);
		CHECK(hip->alloc_state(8u) == 0);
		int32_t tok = 3;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		CHECK(hip->run_layer_range(0u, big_cfg.n_layers, 0u, 1u) == 0);
		st->fail_launch_after =
			2; /* rmsnorm and head_screen_4b launch, head_screen_mark_topk fails */
		CompactLogitRow row{};
		CHECK(hip->final_norm_and_lm_head_topk(1u, true, 1u, &row) == -ENOTSUP);
		st->fail_launch_after = -1;
		CHECK(hip->final_norm_and_lm_head_topk(1u, true, 1u, &row) ==
		      -ENOTSUP); /* stays disabled */
		std::vector<float> full_logits(big_cfg.vocab_size, 0.0f);
		CHECK(hip->final_norm_and_lm_head(1u, true, full_logits.data()) == 0);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 4. Disabled before load_model skips upload and falls back cleanly */
	{
		reset_state();
		mock_hip_state *st = get_state();
		st->total_vram_bytes = 512ULL << 20;
		st->copy_skip_h2d_data = 1;
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		hip->set_head_screen_mode(HeadScreenMode::Off);
		CHECK(hip->load_model(big_gguf, big_cfg, 0u, big_cfg.n_layers, true, true) == 0);
		hip->prepare_head_screen(0u);
		CHECK(hip->alloc_state(8u) == 0);
		int32_t tok = 1;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		CHECK(hip->run_layer_range(0u, big_cfg.n_layers, 0u, 1u) == 0);
		CompactLogitRow row{};
		CHECK(hip->final_norm_and_lm_head_topk(1u, true, 1u, &row) == -ENOTSUP);
		std::vector<float> full_logits(big_cfg.vocab_size, 0.0f);
		CHECK(hip->final_norm_and_lm_head(1u, true, full_logits.data()) == 0);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 5. Insufficient VRAM headroom skips HeadScreen without failing load_model */
	{
		reset_state();
		mock_hip_state *st = get_state();
		st->total_vram_bytes = 8ULL << 20; /* < est (~6.75 MiB) + reserve (2 MiB) */
		st->copy_skip_h2d_data = 1;
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		hip->set_head_screen_mode(HeadScreenMode::On);
		CHECK(hip->load_model(big_gguf, big_cfg, 0u, big_cfg.n_layers, true, true) == 0);
		hip->prepare_head_screen(0u);
		CHECK(hip->alloc_state(8u) == 0);
		int32_t tok = 1;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		CHECK(hip->run_layer_range(0u, big_cfg.n_layers, 0u, 1u) == 0);
		CompactLogitRow row{};
		CHECK(hip->final_norm_and_lm_head_topk(1u, true, 1u, &row) == -ENOTSUP);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 5b. HeadScreenMode::On builds and uses the index below the 64k auto threshold; Auto skips it */
	{
		TempFile small_tf;
		write_minimal_qwen3_gguf(small_tf, 16u, GgmlType::F16, 128u, 256u, GgmlType::F16,
		                         16u);
		GgufFile small_gguf;
		ModelConfig small_cfg;
		CHECK(small_gguf.open(small_tf.path) == 0);
		CHECK(small_gguf.parse_model_config(small_cfg) == 0);

		int h2d_by_mode[3] = {0, 0, 0};
		const HeadScreenMode modes[3] = {HeadScreenMode::Auto, HeadScreenMode::Off,
		                                 HeadScreenMode::On};
		for (int mi = 0; mi < 3; mi++) {
			reset_state();
			mock_hip_state *st = get_state();
			st->total_vram_bytes = 512ULL << 20;
			st->copy_skip_h2d_data = 1;
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			hip->set_head_screen_mode(modes[mi]);
			CHECK(hip->load_model(small_gguf, small_cfg, 0u, small_cfg.n_layers, true,
			                      true) == 0);
			hip->prepare_head_screen(0u);
			h2d_by_mode[mi] = st->h2d_memcpy_count;
			CHECK(hip->alloc_state(8u) == 0);
			int32_t tok = 1;
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			CHECK(hip->run_layer_range(0u, small_cfg.n_layers, 0u, 1u) == 0);
			CompactLogitRow row{};
			const int rc = hip->final_norm_and_lm_head_topk(1u, true, 1u, &row);
			if (modes[mi] == HeadScreenMode::On)
				CHECK(rc == 0);
			else
				CHECK(rc == -ENOTSUP);
		}
		CHECK(h2d_by_mode[0] ==
		      h2d_by_mode[1]); /* Auto == Off below 64k: no HeadScreen upload */
		CHECK(h2d_by_mode[2] >=
		      h2d_by_mode[1] + 6); /* On uploads the six HeadScreen buffers */
	}
	CHECK(get_state()->active_allocs == 0);

	/* 5c. An MTP-only drafter backend (no trunk layers) never uploads a HeadScreen index, even with mode On */
	{
		MlaGgufSpec mtp_spec;
		mtp_spec.mtp = true;
		mtp_spec.D = 128u; /* HeadScreen needs d_model % 128 == 0 */
		TempFile mtp_tf;
		write_minimal_deepseek2_gguf(mtp_tf, mtp_spec);
		GgufFile mtp_gguf;
		ModelConfig mtp_cfg;
		CHECK(mtp_gguf.open(mtp_tf.path) == 0);
		CHECK(mtp_gguf.parse_model_config(mtp_cfg) == 0);
		CHECK(mtp_cfg.d_model == 128u);

		auto h2d_count = [&](HeadScreenMode mode, uint32_t layer_end, int &out) -> bool {
			reset_state();
			mock_hip_state *st = get_state();
			st->total_vram_bytes = 512ULL << 20;
			st->copy_skip_h2d_data = 1;
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			if (!hip)
				return false;
			hip->set_head_screen_mode(mode);
			ExpertSlice sl{};
			sl.load_mtp = true;
			if (hip->load_model(mtp_gguf, mtp_cfg, 0u, layer_end, true, true, sl) != 0)
				return false;
			hip->prepare_head_screen(0u);
			out = st->h2d_memcpy_count;
			return true;
		};
		int trunk_on = 0, trunk_off = 0, mtp_on = 0, mtp_off = 0;
		CHECK(h2d_count(HeadScreenMode::On, mtp_cfg.n_layers, trunk_on));
		CHECK(h2d_count(HeadScreenMode::Off, mtp_cfg.n_layers, trunk_off));
		CHECK(h2d_count(HeadScreenMode::On, 0u, mtp_on));
		CHECK(h2d_count(HeadScreenMode::Off, 0u, mtp_off));
		CHECK(trunk_on >=
		      trunk_off + 6); /* control: the trunk backend does upload the index */
		CHECK(mtp_on == mtp_off);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 6. CLI flag parsing for --head-screen auto|on|off */
	{
		EngineOptions opts;
		CHECK(opts.head_screen == HeadScreenMode::Auto);
		cli::EngineCliState cli_st;
		const char *argv_on[] = {"prog", "--head-screen", "on"};
		const char *argv_off[] = {"prog", "--head-screen", "off"};
		const char *argv_auto[] = {"prog", "--head-screen", "auto"};
		const char *argv_bad[] = {"prog", "--head-screen", "bogus"};
		int idx = 1;
		CHECK(cli::try_parse_engine_flag(3, const_cast<char **>(argv_on), idx, opts,
		                                 cli_st) == 1);
		CHECK(opts.head_screen == HeadScreenMode::On);
		idx = 1;
		CHECK(cli::try_parse_engine_flag(3, const_cast<char **>(argv_off), idx, opts,
		                                 cli_st) == 1);
		CHECK(opts.head_screen == HeadScreenMode::Off);
		idx = 1;
		CHECK(cli::try_parse_engine_flag(3, const_cast<char **>(argv_auto), idx, opts,
		                                 cli_st) == 1);
		CHECK(opts.head_screen == HeadScreenMode::Auto);
		idx = 1;
		CHECK(cli::try_parse_engine_flag(3, const_cast<char **>(argv_bad), idx, opts,
		                                 cli_st) == -1);
	}
}

} /* namespace cinder::hip_mock_test */
