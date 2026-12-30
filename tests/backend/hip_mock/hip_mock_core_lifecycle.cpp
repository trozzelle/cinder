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

void run_core_lifecycle_tests(const HipMockContext &ctx)
{
	const std::string &mock_lib_path = ctx.mock_lib_path;
	const auto get_state = ctx.get_state;
	const auto reset_state = ctx.reset_state;
	struct PathRef {
		const std::string &path;
	};
	const PathRef elf_hsaco{ctx.elf_hsaco_path};
	const PathRef bundle_hsaco{ctx.bundle_hsaco_path};
	const PathRef ccob_hsaco{ctx.ccob_hsaco_path};
	const PathRef bad_hsaco{ctx.bad_hsaco_path};
	const PathRef short_elf_hsaco{ctx.short_elf_hsaco_path};
	const PathRef short_ccob_hsaco{ctx.short_ccob_hsaco_path};
	(void)bundle_hsaco;
	(void)ccob_hsaco;
	(void)bad_hsaco;
	(void)short_elf_hsaco;
	(void)short_ccob_hsaco;

	/* 1. Nonexistent dylib path fails cleanly (must NOT fall back to ./build/hip/libamdhip64.dylib) */
	CHECK(create_hip_backend("/tmp/nonexistent_cinder_mock_hip_12345.dylib", elf_hsaco.path) ==
	      nullptr);

	/* 2. Missing symbols dylib (libc/libSystem) fails cleanly */
	CHECK(create_hip_backend("/usr/lib/libSystem.B.dylib", elf_hsaco.path) == nullptr);

	/* 3. hipInit / hipGetDeviceCount(0) / hipSetDevice failures before g_ready latches */
	reset_state();
	get_state()->fail_init = 1;
	CHECK(create_hip_backend(mock_lib_path, elf_hsaco.path) == nullptr);

	reset_state();
	get_state()->device_count = 0;
	CHECK(create_hip_backend(mock_lib_path, elf_hsaco.path) == nullptr);

	reset_state();
	get_state()->fail_set_device = 1;
	CHECK(create_hip_backend(mock_lib_path, elf_hsaco.path) == nullptr);

	/* 4. Now let HIP init succeed and test HSACO validation + explicit non-fallback + missing kernel rollback */
	reset_state();
	CHECK(create_hip_backend(mock_lib_path, "/tmp/nonexistent_cinder_hsaco_12345.hsaco") ==
	      nullptr);
	CHECK(get_state()->module_load_count == 0);

	reset_state();
	CHECK(create_hip_backend(mock_lib_path, bad_hsaco.path) == nullptr);
	CHECK(get_state()->module_load_count == 0); /* rejected BEFORE hipModuleLoadData! */

	reset_state();
	CHECK(create_hip_backend(mock_lib_path, short_elf_hsaco.path) == nullptr);
	CHECK(get_state()->module_load_count == 0);

	reset_state();
	CHECK(create_hip_backend(mock_lib_path, short_ccob_hsaco.path) == nullptr);
	CHECK(get_state()->module_load_count == 0);

	/* Valid CCOB header accepted and stream/event flags verified */
	reset_state();
	{
		auto hip_ccob = create_hip_backend(mock_lib_path, ccob_hsaco.path);
		CHECK(hip_ccob != nullptr);
		CHECK(get_state()->module_load_count == 1);
		CHECK(get_state()->last_stream_flags == 0x01u); /* hipStreamNonBlocking */
		CHECK(get_state()->last_event_flags == 0x02u);  /* hipEventDisableTiming */
	}
	CHECK(get_state()->module_unload_count == 1);

	reset_state();
	get_state()->fail_get_fn_index = 5;
	CHECK(create_hip_backend(mock_lib_path, elf_hsaco.path) == nullptr);
	CHECK(get_state()->module_load_count == 1);
	CHECK(get_state()->module_unload_count == 1); /* cleanly unloaded in ~HipBackend */

	/* Reported device memory and device-name fallback (hipMemGetInfo / hipDeviceGetName) */
	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, bundle_hsaco.path);
		CHECK(hip != nullptr);
		CHECK(hip->total_vram_bytes() ==
		      0u); /* mock hipMemGetInfo fails until configured */
	}
	reset_state();
	{
		constexpr unsigned long long kSixteenGiB = 16ull * 1024ull * 1024ull * 1024ull;
		get_state()->total_vram_bytes = kSixteenGiB;
		auto hip = create_hip_backend(mock_lib_path, bundle_hsaco.path);
		CHECK(hip != nullptr);
		CHECK(hip->total_vram_bytes() == kSixteenGiB);
		CHECK(hip->device_name() == "Mock R9700 (gfx1201)");
	}
	reset_state();
	{
		get_state()->device_name_empty = 1;
		auto hip = create_hip_backend(mock_lib_path, bundle_hsaco.path);
		CHECK(hip != nullptr);
		CHECK(hip->device_name() ==
		      "AMD GPU (HIP)"); /* generic label, not a specific card */
		CHECK(hip->total_vram_bytes() == 0u);
	}

	/* 5. Valid __CLANG_OFFLOAD_BUNDLE__ HSACO + alloc_state mid-way OOM rollback check */
	reset_state();
	TempFile model_tf;
	write_minimal_qwen3_gguf(model_tf);
	GgufFile gguf;
	ModelConfig cfg;
	CHECK(gguf.open(model_tf.path) == 0);
	CHECK(gguf.parse_model_config(cfg) == 0);

	{
		auto hip = create_hip_backend(mock_lib_path, bundle_hsaco.path);
		CHECK(hip != nullptr);
		CHECK(hip->kind() == BackendKind::Hip);
		CHECK(hip->device_name() == "Mock R9700 (gfx1201)");
		CHECK(hip->hip_alloc_fns() != nullptr);

		CHECK(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);

		/* Force OOM on 3rd hipMalloc inside alloc_state (after layer 0 k_cache & v_cache
		 * have queued hipMemsetAsync!) -> must sync BEFORE hipFree! */
		mock_hip_state *st = get_state();
		st->free_while_async_pending = 0;
		st->fail_malloc_after = 2;
		CHECK(hip->alloc_state(32u) == -ENOMEM);
		CHECK(st->free_while_async_pending ==
		      0); /* C2 invariant: sync ran before hipFree! */
		st->fail_malloc_after = -1;

		/* Allocate state cleanly */
		CHECK(hip->alloc_state(32u) == 0);

		/* 6. Verify stream_dirty_ elides redundant back-to-back sync() calls (R1) */
		const int syncs_before = st->event_sync_count;
		CHECK(hip->sync() == 0);
		CHECK(hip->sync() == 0);
		CHECK(st->event_sync_count == syncs_before); /* 0 extra syncs when clean! */

		/* 7. Multi-token embed_tokens + full forward + zero-copy shared buffer + layer state transfer */
		const int32_t multi_toks[2] = {3, 5};
		const int memcpy_before_embed = st->memcpy_count;
		CHECK(hip->embed_tokens(multi_toks, 2u) == 0);
		CHECK(st->memcpy_count > memcpy_before_embed); /* uploaded host_token_ids_ */
		CHECK(hip->embed_tokens(multi_toks, 2u) ==
		      0); /* drains token_ids_pending_ cleanly */

		const int32_t tok = 3;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		CHECK(hip->run_layer_range(0u, cfg.n_layers, 0u, 1u) == 0);
		std::vector<float> logits(cfg.vocab_size, 1.0f);
		CHECK(hip->final_norm_and_lm_head(1u, true, logits.data()) == 0);
		/* Calling sync() immediately after final_norm_and_lm_head must be a no-op! */
		const int syncs_after_lm = st->event_sync_count;
		CHECK(hip->sync() == 0);
		CHECK(st->event_sync_count == syncs_after_lm);

		macrdna_metal_ctx_t *mctx = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK(macrdna_metal_ctx_create(&mctx) == 0);
		CHECK(macrdna_metal_hip_alloc(mctx, hip->hip_alloc_fns(), 65536u,
		                              MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
		CHECK(hip->write_hidden_to_shared(shared, 0u, 1u, false) == 0);
		CHECK(hip->read_hidden_from_shared(shared, 0u, 1u, false) == 0);
		CHECK(hip->export_layer_state(0u, 0u, 1u, shared, 0u) == 0);
		CHECK(hip->import_layer_state(0u, 0u, 1u, shared, 0u) == 0);

		/* Test transfer_layer_state partial copy failure drains async op cleanly */
		st->fail_memcpy_after = 1; /* k_cache succeeds, v_cache fails */
		CHECK(hip->export_layer_state(0u, 0u, 1u, shared, 0u) == -EIO);
		CHECK(st->pending_async_ops == 0); /* synced before returning! */
		st->fail_memcpy_after = -1;

		/* 8. Host-only fallback (r9700_gpuva == 0): write/read + unpack failure drains H2D DMA */
		void *host_raw = nullptr;
		CHECK(posix_memalign(&host_raw, 16384u, 65536u) == 0 && host_raw != nullptr);
		std::memset(host_raw, 0, 65536u);
		macrdna_metal_buf_t *host_shared = nullptr;
		CHECK(macrdna_metal_buf_wrap(mctx, host_raw, 0u, 65536u,
		                             MACRDNA_METAL_FLAG_ALLOW_STAGED, nullptr, nullptr,
		                             &host_shared) == 0);
		CHECK(hip->write_hidden_to_shared(host_shared, 0u, 1u, false) == 0);
		CHECK(hip->read_hidden_from_shared(host_shared, 0u, 1u, false) == 0);

		/* Fail launch_unpack_f16 right after H2D memcpy_async succeeds -> must sync()! */
		st->fail_launch_after = 0;
		CHECK(hip->read_hidden_from_shared(host_shared, 0u, 1u, false) != 0);
		CHECK(st->pending_async_ops == 0);
		st->fail_launch_after = -1;

		CHECK(macrdna_metal_buf_destroy(host_shared) == 0);
		std::free(host_raw);
		CHECK(macrdna_metal_buf_destroy(shared) == 0);
		macrdna_metal_ctx_destroy(mctx);
	}

	/* 9. Qwen3.5 LinearAttention (alloc OOM, snapshot/rollback, linear state transfer, LDS guard) */
	{
		TempFile q35_tf;
		write_minimal_qwen35_gguf(q35_tf);
		GgufFile q35_gguf;
		ModelConfig q35_cfg;
		CHECK(q35_gguf.open(q35_tf.path) == 0);
		CHECK(q35_gguf.parse_model_config(q35_cfg) == 0);

		auto hip = create_hip_backend(mock_lib_path, elf_hsaco.path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(q35_gguf, q35_cfg, 0u, q35_cfg.n_layers, true, true) == 0);

		/* Force OOM after conv_state & snap_conv_state allocate + memset_async -> sync before free */
		mock_hip_state *st = get_state();
		st->free_while_async_pending = 0;
		st->fail_malloc_after = 2;
		CHECK(hip->alloc_state(32u) == -ENOMEM);
		CHECK(st->free_while_async_pending == 0);
		st->fail_malloc_after = -1;

		CHECK(hip->alloc_state(32u) == 0);
		const int32_t tok = 2;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		CHECK(hip->run_layer_range(0u, q35_cfg.n_layers, 0u, 1u) == 0);
		CHECK(hip->snapshot_recurrent_state() == 0);
		CHECK(hip->rollback_recurrent_state() == 0);

		macrdna_metal_ctx_t *mctx = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK(macrdna_metal_ctx_create(&mctx) == 0);
		CHECK(macrdna_metal_hip_alloc(mctx, hip->hip_alloc_fns(), 65536u,
		                              MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
		CHECK(hip->export_layer_state(0u, 0u, 1u, shared, 0u) == 0);
		CHECK(hip->import_layer_state(0u, 0u, 1u, shared, 0u) == 0);
		CHECK(macrdna_metal_buf_destroy(shared) == 0);
		macrdna_metal_ctx_destroy(mctx);

		/* LDS guard rejects oversized FullAttention head_dim and LinearAttention dims > 64 KiB */
		ModelConfig bad_lds_cfg = cfg;
		bad_lds_cfg.head_dim = 4100u; /* 4 * 4100 * 4 + 64 > 64 KiB */
		CHECK(hip->load_model(gguf, bad_lds_cfg, 0u, 1u, false, false) == -EINVAL);
		ModelConfig bad_dn_cfg = q35_cfg;
		bad_dn_cfg.ssm_key_dim = 8192u; /* (2*8192 + 8) * 4 + 256 > 64 KiB */
		CHECK(hip->load_model(q35_gguf, bad_dn_cfg, 0u, 1u, false, false) == -EINVAL);
	}
}

} /* namespace cinder::hip_mock_test */
