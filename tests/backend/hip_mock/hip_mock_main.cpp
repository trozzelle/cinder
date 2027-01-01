#include "backend/hip_mock/hip_mock_harness.h"
#include "backend/hip_mock/hip_mock_suites.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace cinder::hip_mock_test
{
namespace
{

void run_quant_suite(const HipMockContext &ctx)
{
	test_hip_quant_registry();
	test_hip_mlx_end_to_end(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state,
	                        ctx.reset_state);
	test_hip_fp8_quant_registry();
	test_hip_fp8_end_to_end(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state,
	                        ctx.reset_state);
	test_hip_wmma_registry();
	test_hip_ggml_superblock_registry();
	test_hip_exl3_registry();
	test_hip_wmma_backend(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state,
	                      ctx.reset_state);
	test_hip_fp4_registry();
	test_hip_fp4_end_to_end(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state,
	                        ctx.reset_state);
	test_hip_awq_gptq_registry();
	test_hip_fitq_registry();
	test_hip_fitq_ple_end_to_end(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state,
	                             ctx.reset_state);
	test_hip_fitq_moe_chunk_cap(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state,
	                            ctx.reset_state);
	test_hip_slice_plan_regressions(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state,
	                                ctx.reset_state);
}

void run_graphs_suite(const HipMockContext &ctx)
{
	test_hip_stage1b_prefill_dispatch(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state,
	                                  ctx.reset_state);
	test_hip_graph_api_and_env(ctx.mock_lib_path);
	test_hip_graph_cache(ctx.mock_lib_path, ctx.get_state, ctx.reset_state);
	test_hip_graph_decode(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state,
	                      ctx.reset_state);
	test_hip_graph_split_k_shapes(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state,
	                              ctx.reset_state);
	test_hip_gqa_splitk_grouped(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state,
	                            ctx.reset_state);
	test_hip_graph_invalidation(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state,
	                            ctx.reset_state);
	test_hip_graph_eager_fallback(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state,
	                              ctx.reset_state);
	test_hip_graph_disabled_and_ineligible(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state,
	                                       ctx.reset_state);
	test_hip_graph_per_backend_option(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state,
	                                  ctx.reset_state);
}

void run_models_suite(const HipMockContext &ctx)
{
	test_artifact_path_layouts();
	test_hip_chunked_h2d_upload(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state,
	                            ctx.reset_state);
	test_hip_swa_ring_and_rope(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state,
	                           ctx.reset_state);
	test_hip_mock_gemma_1_2_3(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state,
	                          ctx.reset_state);
	test_hip_mock_phi3(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state, ctx.reset_state);
	test_hip_mock_gptoss(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state, ctx.reset_state);
	test_hip_mock_llama4(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state, ctx.reset_state);
	test_hip_mock_gemma4(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state, ctx.reset_state);
	test_hip_mock_ws1d(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state, ctx.reset_state);
	test_hip_mla(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state, ctx.reset_state);
	test_hip_glm5(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state, ctx.reset_state);
	test_hip_head_screen(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state, ctx.reset_state);
	test_hip_dflash2(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state, ctx.reset_state);
	test_hip_dflash2_mhc_target(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state,
	                            ctx.reset_state);
	test_hip_dflash2_edge_cases_and_engine(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state,
	                                       ctx.reset_state);
	test_hip_same_gpu_mtp_engine(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state,
	                             ctx.reset_state);
	test_hip_kv_recurrent_compression(ctx.mock_lib_path, ctx.elf_hsaco_path, ctx.get_state,
	                                  ctx.reset_state);
}

void run_core_suite(const HipMockContext &ctx)
{
	run_core_lifecycle_tests(ctx);
	run_core_multislot_tests(ctx);
	run_core_paged_kv_tests_a(ctx);
	run_core_paged_kv_tests_b(ctx);
	run_core_vram_and_errors_tests(ctx);
}

void run_suite_driver(const std::string &mock_lib_path, const std::string &suite)
{
	void *dl = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(dl != nullptr);
	auto get_state = reinterpret_cast<mock_hip_state *(*)()>(dlsym(dl, "mock_hip_get_state"));
	auto reset_state = reinterpret_cast<void (*)()>(dlsym(dl, "mock_hip_reset_state"));
	CHECK(get_state != nullptr && reset_state != nullptr);

	TempFile bad_hsaco;
	const char bad_data[64] = "NOT_AN_ELF_OR_BUNDLE";
	CHECK(bad_hsaco.write_bytes(bad_data, sizeof(bad_data)));

	TempFile short_elf_hsaco;
	std::vector<uint8_t> short_elf(32, 0);
	short_elf[0] = 0x7Fu;
	short_elf[1] = 'E';
	short_elf[2] = 'L';
	short_elf[3] = 'F';
	CHECK(short_elf_hsaco.write_bytes(short_elf.data(), short_elf.size()));

	TempFile short_ccob_hsaco;
	std::vector<uint8_t> short_ccob(16, 0);
	std::memcpy(short_ccob.data(), "CCOB", 4u);
	CHECK(short_ccob_hsaco.write_bytes(short_ccob.data(), short_ccob.size()));

	TempFile elf_hsaco;
	std::vector<uint8_t> elf_data(128, 0);
	elf_data[0] = 0x7Fu;
	elf_data[1] = 'E';
	elf_data[2] = 'L';
	elf_data[3] = 'F';
	CHECK(elf_hsaco.write_bytes(elf_data.data(), elf_data.size()));

	TempFile bundle_hsaco;
	std::vector<uint8_t> bundle_data(128, 0);
	std::memcpy(bundle_data.data(), "__CLANG_OFFLOAD_BUNDLE__", 24u);
	CHECK(bundle_hsaco.write_bytes(bundle_data.data(), bundle_data.size()));

	TempFile ccob_hsaco;
	std::vector<uint8_t> ccob_data(64, 0);
	std::memcpy(ccob_data.data(), "CCOB", 4u);
	CHECK(ccob_hsaco.write_bytes(ccob_data.data(), ccob_data.size()));

	HipMockContext ctx;
	ctx.mock_lib_path = mock_lib_path;
	ctx.elf_hsaco_path = elf_hsaco.path;
	ctx.bundle_hsaco_path = bundle_hsaco.path;
	ctx.ccob_hsaco_path = ccob_hsaco.path;
	ctx.bad_hsaco_path = bad_hsaco.path;
	ctx.short_elf_hsaco_path = short_elf_hsaco.path;
	ctx.short_ccob_hsaco_path = short_ccob_hsaco.path;
	ctx.dl = dl;
	ctx.get_state = get_state;
	ctx.reset_state = reset_state;

	if (suite == "all") {
		run_core_lifecycle_tests(ctx);
		run_core_multislot_tests(ctx);
		run_core_paged_kv_tests_a(ctx);
		run_core_paged_kv_tests_b(ctx);
		run_quant_suite(ctx);
		run_graphs_suite(ctx);
		run_models_suite(ctx);
		run_core_vram_and_errors_tests(ctx);
	} else if (suite == "quant") {
		run_quant_suite(ctx);
	} else if (suite == "graphs") {
		run_graphs_suite(ctx);
	} else if (suite == "models") {
		run_models_suite(ctx);
	} else if (suite == "core") {
		run_core_suite(ctx);
	} else {
		std::fprintf(stderr, "Unknown --suite: %s\n", suite.c_str());
		g_failures++;
		return;
	}

	CHECK(get_state()->active_allocs == 0);
	CHECK(get_state()->host_malloc_count == get_state()->host_free_count);
	if (suite == "all") {
		std::printf("[PASS] test_engine_hip_mock: all "
		            "error/rollback/sync-elision/linear/multi-slot/paged-kv/mlx-3plane/"
		            "fp8-2plane/fp4/exl3-3plane/zero-leak checks passed\n");
	} else {
		std::printf("[PASS] test_engine_hip_mock (%s): checks passed\n", suite.c_str());
	}
}

} /* namespace */
} /* namespace cinder::hip_mock_test */

int main(int argc, char **argv)
{
	std::string mock_path = "./build/test_mock_hip.dylib";
	std::string suite = "all";
	bool got_mock = false;
	for (int i = 1; i < argc; i++) {
		std::string arg = argv[i];
		if (arg.rfind("--suite=", 0) == 0) {
			suite = arg.substr(8);
		} else if (arg == "--suite" && i + 1 < argc) {
			suite = argv[++i];
		} else if (!got_mock) {
			mock_path = std::move(arg);
			got_mock = true;
		} else {
			std::fprintf(stderr, "Unexpected argument: %s\n", arg.c_str());
			return 1;
		}
	}
	/* The suites below assert the eager launch structure kernel by kernel, so they run with HIP Graph capture
	 * off; the HIP Graph suites switch it back on for the backends they create. */
	::setenv(cinder::kHipGraphDisableEnv, "1", 1);
	cinder::hip_mock_test::run_suite_driver(mock_path, suite);
	if (cinder::hip_mock_test::g_failures > 0) {
		std::fprintf(stderr, "test_engine_hip_mock: %d FAILED\n",
		             cinder::hip_mock_test::g_failures);
		return 1;
	}
	return 0;
}
