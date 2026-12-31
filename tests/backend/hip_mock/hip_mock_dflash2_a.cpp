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
 * HipBackend DFlash2 drafter: checkpoints that do not fit the target (or ship half a conv or selector) are refused before any
 * device allocation, a drafter that runs out of device memory part-way through the upload rolls every buffer back (and a
 * failed reload keeps the loaded drafter), tap capture launches one capture kernel per tap layer into the right column block
 * of a slot-0 forward that spans all of them, commit ingests the staged rows without leaving the device (fc over the raw
 * residual taps through the FP32 kernel), the draft pass launches the seven DFlash2 kernels with the arguments they expect
 * (the two sides of the linear conv, the block mask, the anchor-seeded greedy walk) and only the (B - 1) int32 draft token
 * IDs come back to the host.
 */
void test_hip_dflash2(const std::string &mock_lib_path, const std::string &hsaco_path,
                      mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	auto set_sig = reinterpret_cast<int (*)(const char *, const char *)>(
		dlsym(mock, "mock_hip_set_signature"));
	CHECK(set_sig != nullptr);
	CHECK(register_dflash2_signatures(set_sig));

	TempFile tf;
	write_minimal_qwen3_gguf(tf, 16u, GgmlType::F32, 32u, 64u, GgmlType::F32, 16u);
	GgufFile gguf;
	ModelConfig cfg;
	CHECK(gguf.open(tf.path) == 0);
	CHECK(gguf.parse_model_config(cfg) == 0);
	CHECK_EQ(cfg.n_layers, 2);
	CHECK_EQ(cfg.d_model, 32);
	CHECK_EQ(cfg.vocab_size, 16);

	Dflash2CkptSpec published, causal_spec, half_conv_spec, half_selector_spec;
	published.prefix = "";
	causal_spec.is_causal = true;
	half_conv_spec.omit = "model.layers.1.mlp_conv.base_kernel";
	half_selector_spec.omit = "candidate_selector.successor_codebook";

	Dflash2CkptSpec sidecar_spec;
	sidecar_spec.sidecar = true;
	TempDir ckpt("d2_ok"), causal("d2_causal"), sidecar("d2_sidecar"), wide("d2_wide"),
		bad_layer("d2_layer"), big_vocab("d2_vocab"), half_conv("d2_half_conv"),
		half_selector("d2_half_sel");
	write_dflash2_checkpoint(ckpt.path, 32u, 16u, "[0, 1]", 2u, published);
	write_dflash2_checkpoint(causal.path, 32u, 16u, "[0, 1]", 2u, causal_spec);
	write_dflash2_checkpoint(sidecar.path, 32u, 16u, "[0, 1]", 2u, sidecar_spec);
	write_dflash2_checkpoint(wide.path, 24u, 16u, "[0, 1]", 2u);
	write_dflash2_checkpoint(bad_layer.path, 32u, 16u, "[0, 5]", 2u);
	write_dflash2_checkpoint(big_vocab.path, 32u, 32u, "[0, 1]", 2u);
	write_dflash2_checkpoint(half_conv.path, 32u, 16u, "[0, 1]", 2u, half_conv_spec);
	write_dflash2_checkpoint(half_selector.path, 32u, 16u, "[0, 1]", 2u, half_selector_spec);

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
		CHECK_EQ(host->block_size(), 0);
		CHECK(host->propose(1, 0u, 3u, res, false, &err) == -ENOTSUP);

		/* A checkpoint that does not fit the target, or ships half a conv or selector, is refused before any device allocation. */
		const int base_allocs = st->active_allocs;
		const int base_mallocs = st->malloc_count;
		CHECK(host->load(SidecarDrafterKind::DFlash2, wide.path.string(), &err) ==
		              -EINVAL &&
		      err.find("target_hidden_size") != std::string::npos);
		CHECK(host->load(SidecarDrafterKind::DFlash2, bad_layer.path.string(), &err) ==
		              -EINVAL &&
		      err.find("layer") != std::string::npos);
		CHECK(host->load(SidecarDrafterKind::DFlash2, big_vocab.path.string(), &err) ==
		              -EINVAL &&
		      err.find("vocab_size") != std::string::npos);
		CHECK(host->load(SidecarDrafterKind::DFlash2, half_conv.path.string(), &err) ==
		              -EINVAL &&
		      err.find("conv") != std::string::npos);
		CHECK(host->load(SidecarDrafterKind::DFlash2, half_selector.path.string(), &err) ==
		              -EINVAL &&
		      err.find("selector") != std::string::npos);
		CHECK(host->load(SidecarDrafterKind::DFlash2, "/nonexistent/dflash2", &err) != 0);
		CHECK_EQ(st->malloc_count, base_mallocs);
		CHECK_EQ(host->block_size(), 0);

		/* Device memory runs out after n successful allocations: every n rolls back to the pre-load state. */
		int ok_after = -1;
		for (int n = 0; n < 2048; n++) {
			st->fail_malloc_after = n;
			const int rc =
				host->load(SidecarDrafterKind::DFlash2, ckpt.path.string(), &err);
			st->fail_malloc_after = -1;
			if (rc == 0) {
				ok_after = n;
				break;
			}
			CHECK_EQ(rc, -ENOMEM);
			CHECK_EQ(st->active_allocs, base_allocs);
			CHECK_EQ(host->block_size(), 0);
		}
		CHECK(ok_after >
		      40); /* weights, rings and scratch of both layers, convs, selector, embedding and head */
		CHECK_EQ(host->block_size(), 8);
		const int with_drafter = st->active_allocs;
		CHECK(with_drafter > base_allocs);

		/* Reloading replaces the drafter; a reload that runs out of memory keeps the loaded one. */
		CHECK(host->load(SidecarDrafterKind::DFlash2, ckpt.path.string(), &err) == 0);
		CHECK_EQ(st->active_allocs, with_drafter);
		st->fail_malloc_after = 3;
		CHECK(host->load(SidecarDrafterKind::DFlash2, ckpt.path.string(), &err) == -ENOMEM);
		st->fail_malloc_after = -1;
		CHECK_EQ(st->active_allocs, with_drafter);
		CHECK_EQ(host->block_size(), 8);

		CHECK(hip->set_hidden_tap_layers({0u, 7u}) == -EINVAL);
		CHECK(hip->set_hidden_tap_layers({1u, 1u}) == -EINVAL);
		CHECK(hip->set_hidden_tap_layers({0u}) == -EINVAL);
		CHECK(hip->set_hidden_tap_layers({0u, 1u}) == 0);

		auto count_launches = [&](const char *name) {
			int n = 0;
			for (int i = 0; i < st->launch_log_count; i++) {
				if (std::strcmp(st->launch_log[i].name, name) == 0)
					n++;
			}
			return n;
		};

		/* A slot-0 forward over both tap layers: one capture kernel per tap into its own column block. */
		const std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6};
		st->launch_log_count = 0;
		st->alloc_log_count = 0;
		CHECK(hip->embed_tokens(prompt.data(), 6u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 2u, 0u, 0u, 6u) == 0);
		CHECK(hip->sync() == 0);
		int taps = 0;
		for (int i = 0; i < st->launch_log_count; i++) {
			const mock_hip_launch_record &r = st->launch_log[i];
			if (std::strcmp(r.name, "dflash2_capture_tap") != 0)
				continue;
			CHECK_EQ(r.n_args, 6);
			CHECK(r.args[0] != 0u && r.args[1] != 0u && r.args[0] != r.args[1]);
			CHECK_EQ(r.args[2], 6);         /* rows */
			CHECK_EQ(r.args[3], 32);        /* d_model */
			CHECK_EQ(r.args[4], 64);        /* row stride: n_taps * d_model */
			CHECK_EQ(r.args[5], taps * 32); /* column block of tap k */
			CHECK_EQ(alloc_bytes_of(st, r.args[1]),
			         6 * 2 * 32 * 4); /* staging: [rows, n_taps * d_model] floats */
			taps++;
		}
		CHECK_EQ(taps, 2);
		CHECK(dflash2_launches_decode(st));

		/* Commit ingests the staged rows on the device: one ring store per layer, no host transfer. */
		CHECK(host->commit_taps(nullptr, 7u) == -EINVAL);
		st->launch_log_count = 0;
		st->copy_log_count = 0;
		CHECK(host->commit_taps(nullptr, 6u) == 0);
		CHECK_EQ(count_launches("dflash2_ring_store"), 2);
		CHECK_EQ(st->copy_log_count, 0);
		CHECK(dflash2_launches_decode(st));
		for (const mock_hip_launch_record &r : launches_of(st, "dflash2_ring_store")) {
			CHECK_EQ(r.n_args, 8);
			CHECK_EQ(r.args[4], 6);  /* rows */
			CHECK_EQ(r.args[5], 16); /* kv_dim: n_kv * head_dim */
			CHECK_EQ(r.args[6], 0);  /* first absolute position */
			CHECK_EQ(r.args[7],
			         40); /* ring capacity: sliding_window + max(block_size, 32) */
		}
		const std::vector<mock_hip_launch_record> ctx_rope =
			launches_of(st, "dflash2_head_norm_rope");
		CHECK_EQ(ctx_rope.size(), 2); /* K of the context rows, one per layer */
		for (const mock_hip_launch_record &r : ctx_rope) {
			CHECK_EQ(r.n_args, 7);
			CHECK_EQ(r.gx, 2);      /* n_kv heads */
			CHECK_EQ(r.gy, 6);      /* context rows */
			CHECK_EQ(r.args[2], 2); /* n_heads */
			CHECK_EQ(r.args[3], 8); /* head_dim */
			CHECK_EQ(r.args[4], f32_arg_bits(1e-6f));
			CHECK_EQ(r.args[5], 0); /* absolute position of the first context row */
			CHECK_EQ(r.args[6], f32_arg_bits(10000.0f));
		}
		CHECK(host->commit_taps(nullptr, 1u) ==
		      -EINVAL); /* a commit consumes the staging area */

		/* The draft pass: only the (B - 1) token IDs travel back (plus the logits when asked for). */
		st->launch_log_count = 0;
		st->copy_log_count = 0;
		CHECK(host->propose(3, 6u, 5u, res, false, &err) == 0);
		CHECK_EQ(res.tokens.size(), 5);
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
		CHECK_EQ(count_launches("dflash2_sw_gqa_attn"), 2);
		CHECK_EQ(count_launches("dflash2_selector_topk"), 1);
		CHECK_EQ(count_launches("dflash2_selector_greedy"), 1);
		CHECK_EQ(count_launches("dflash2_selector_viterbi"), 0);
		CHECK(dflash2_launches_decode(st));

		/* Linear two-sided DFlashGroupedConv: attention and MLP of each layer filter their input (side 0), then their output (side 1). */
		const std::vector<mock_hip_launch_record> convs =
			launches_of(st, "dflash2_causal_conv");
		CHECK_EQ(convs.size(), 8);
		for (size_t i = 0u; i < convs.size(); i++) {
			CHECK_EQ(convs[i].n_args, 8);
			CHECK_EQ(convs[i].gx, 1); /* ceil(hidden / 256) */
			CHECK_EQ(convs[i].gy, 8); /* one row per block position */
			CHECK(convs[i].args[0] != convs[i].args[3]); /* out of place */
			CHECK_EQ(
				convs[i].args[1],
				convs[0].args
					[1]); /* every launch reads the same kernel-delta projection */
			CHECK_EQ(convs[i].args[4], 32);     /* hidden */
			CHECK_EQ(convs[i].args[5], 8);      /* group_size */
			CHECK_EQ(convs[i].args[6], 2);      /* taps */
			CHECK_EQ(convs[i].args[7], i % 2u); /* side */
		}
		CHECK_EQ(convs[0].args[2],
		         convs[1].args[2]); /* both sides of one sublayer share its base kernel */
		CHECK_EQ(convs[2].args[2], convs[3].args[2]);
		CHECK(convs[0].args[2] !=
		      convs[2].args[2]); /* attention_conv and mlp_conv have their own */
		CHECK(convs[0].args[2] != convs[4].args[2]); /* and so does every layer */

		const std::vector<mock_hip_launch_record> ropes =
			launches_of(st, "dflash2_head_norm_rope");
		CHECK_EQ(ropes.size(), 4); /* Q and K of the block rows, per layer */
		for (size_t i = 0u; i < ropes.size(); i++) {
			CHECK_EQ(ropes[i].n_args, 7);
			CHECK_EQ(ropes[i].gx, (i % 2u == 0u) ? 4 : 2); /* Q heads, then K heads */
			CHECK_EQ(ropes[i].gy, 8);
			CHECK_EQ(ropes[i].args[3], 8);
			CHECK_EQ(ropes[i].args[5], 6); /* the block starts at the draft position */
		}

		/* Block mask: bidirectional (is_causal 0) here; the window is the whole committed context (6 rows). */
		const std::vector<mock_hip_launch_record> attn =
			launches_of(st, "dflash2_sw_gqa_attn");
		for (const mock_hip_launch_record &r : attn) {
			CHECK_EQ(r.n_args, 15);
			CHECK_EQ(r.gx, 4); /* head */
			CHECK_EQ(r.gy, 8); /* block row */
			CHECK_EQ(r.shared, (6u + 8u) * sizeof(float));
			CHECK_EQ(r.args[6], 8);   /* block_rows */
			CHECK_EQ(r.args[7], 4);   /* n_head */
			CHECK_EQ(r.args[8], 2);   /* n_kv */
			CHECK_EQ(r.args[9], 8);   /* head_dim */
			CHECK_EQ(r.args[10], 0);  /* win_start */
			CHECK_EQ(r.args[11], 6);  /* win_len */
			CHECK_EQ(r.args[12], 40); /* kv_cap */
			CHECK_EQ(r.args[13], 8);  /* sliding_window */
			CHECK_EQ(r.args[14], 0);  /* is_causal */
		}

		/* Raw backbone logits -> top-K per position -> the walk seeded with the anchor token. */
		const std::vector<mock_hip_launch_record> topk =
			launches_of(st, "dflash2_selector_topk");
		const std::vector<mock_hip_launch_record> greedy =
			launches_of(st, "dflash2_selector_greedy");
		CHECK_EQ(topk.size(), 1);
		CHECK_EQ(greedy.size(), 1);
		CHECK(first_launch(st, "dflash2_selector_topk") <
		      first_launch(st, "dflash2_selector_greedy"));
		CHECK_EQ(topk[0].n_args, 6);
		CHECK_EQ(topk[0].gx, 7);       /* one workgroup per drafted position */
		CHECK_EQ(topk[0].args[4], 16); /* V */
		CHECK_EQ(topk[0].args[5], 4);  /* K = selector_top_k */
		CHECK_EQ(greedy[0].n_args, 10);
		CHECK_EQ(greedy[0].gx, 1); /* one workgroup walks the positions in order */
		CHECK_EQ(greedy[0].args[0],
		         topk[0].args
		                 [1]); /* the walk reads the ids and the unary scores top-K wrote */
		CHECK_EQ(greedy[0].args[1], topk[0].args[2]);
		CHECK_EQ(greedy[0].args[5],
		         topk[0].args[3]); /* and overwrites the unary-argmax drafts in place */
		CHECK_EQ(greedy[0].args[6], 3);  /* anchor_token */
		CHECK_EQ(greedy[0].args[7], 7);  /* n_draft = block_size - 1 */
		CHECK_EQ(greedy[0].args[8], 4);  /* K */
		CHECK_EQ(greedy[0].args[9], 16); /* selector_rank */

		st->copy_log_count = 0;
		CHECK(host->propose(3, 6u, 5u, res, true, &err) == 0);
		CHECK_EQ(res.logits.size(), 5u * 16u);
		d2h_copies = 0;
		d2h_bytes = 0u;
		for (int i = 0; i < st->copy_log_count; i++) {
			if (st->copy_log[i].kind == MOCK_HIP_COPY_D2H) {
				d2h_copies++;
				d2h_bytes += st->copy_log[i].bytes;
			}
		}
		CHECK_EQ(d2h_copies, 2);
		CHECK_EQ(d2h_bytes, 7u * sizeof(int32_t) + 7u * 16u * sizeof(float));
		CHECK(host->propose(16, 6u, 5u, res, false, &err) ==
		      -EINVAL); /* anchor outside the vocabulary */

		/* Rewinding past the committed end is refused, rewinding inside it is not. */
		CHECK(host->rollback_kv(10u, &err) == -ERANGE);
		CHECK(host->rollback_kv(4u, &err) == 0);
		CHECK(host->reset_state() == 0);

		/* A forward that does not span every tap layer stages nothing. */
		CHECK(hip->run_layer_range_slot(0u, 2u, 0u, 0u, 6u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range_slot(0u, 1u, 0u, 0u, 6u) == 0);
		CHECK_EQ(count_launches("dflash2_capture_tap"), 0);
		CHECK(host->commit_taps(nullptr, 1u) == -EINVAL);

		/* Out of device memory while growing the staging area fails the forward and leaves the backend usable. */
		const std::vector<int32_t> longer = {1, 2,  3,  4,  5,  6,  7, 8,
		                                     9, 10, 11, 12, 13, 14, 15};
		CHECK(hip->embed_tokens(longer.data(), 15u) == 0);
		st->fail_malloc_after = 0;
		CHECK_EQ(hip->run_layer_range_slot(0u, 2u, 0u, 0u, 15u), -ENOMEM);
		st->fail_malloc_after = -1;
		CHECK(hip->embed_tokens(longer.data(), 15u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 2u, 0u, 0u, 15u) == 0);

		/*
		 * fc projects the raw target residuals, which can exceed the FP16 range: it takes the FP32 scalar kernel even
		 * when 15 rows would send a projection to the FP16 matrix cores (the K / V projections of the same rows do).
		 */
		st->launch_log_count = 0;
		CHECK(host->commit_taps(nullptr, 15u) == 0);
		std::string first_matmul;
		bool wmma_projection = false;
		for (int i = 0; i < st->launch_log_count; i++) {
			const std::string nm = st->launch_log[i].name;
			if (nm.rfind("matmul_", 0u) != 0u)
				continue;
			if (first_matmul.empty())
				first_matmul = nm;
			wmma_projection = wmma_projection || nm == "matmul_f16_wmma";
		}
		CHECK_EQ_STR(first_matmul, "matmul_f16");
		CHECK(wmma_projection);

		/* Capture off keeps the drafter resident but stages nothing. */
		CHECK(hip->set_hidden_tap_layers({}) == 0);
		st->launch_log_count = 0;
		CHECK(hip->embed_tokens(prompt.data(), 6u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 2u, 0u, 0u, 6u) == 0);
		CHECK_EQ(count_launches("dflash2_capture_tap"), 0);
		CHECK(host->commit_taps(nullptr, 1u) == -EINVAL);
		CHECK_EQ(host->block_size(), 8);

		/* A causal checkpoint (is_causal in config.json) reaches the attention kernel as is_causal = 1. */
		CHECK(host->load(SidecarDrafterKind::DFlash2, causal.path.string(), &err) == 0);
		CHECK(hip->set_hidden_tap_layers({0u, 1u}) == 0);
		CHECK(hip->embed_tokens(prompt.data(), 6u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 2u, 0u, 0u, 6u) == 0);
		CHECK(host->commit_taps(nullptr, 6u) == 0);
		st->launch_log_count = 0;
		CHECK(host->propose(3, 6u, 5u, res, false, &err) == 0);
		const std::vector<mock_hip_launch_record> causal_attn =
			launches_of(st, "dflash2_sw_gqa_attn");
		CHECK_EQ(causal_attn.size(), 2);
		for (const mock_hip_launch_record &r : causal_attn) {
			CHECK_EQ(r.n_args, 15);
			CHECK_EQ(r.shared, (6u + 8u) * sizeof(float));
			CHECK_EQ(r.args[13], 8);
			CHECK_EQ(r.args[14], 1);
		}

		/*
		 * Tap-stage invalidation per spec_drafter.h: early-return forward paths and failed
		 * drafter loads invalidate uncommitted staged taps.
		 */
		CHECK(hip->embed_tokens(prompt.data(), 6u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 2u, 0u, 0u, 6u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 0u, 0u, 0u, 1u) == 0); /* empty layer range */
		CHECK(host->commit_taps(nullptr, 1u) == -EINVAL);

		CHECK(hip->embed_tokens(prompt.data(), 6u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 2u, 0u, 0u, 6u) == 0);
		CHECK(hip->run_layer_range_batched(0u, 2u, nullptr, 0u) == 0); /* empty batch */
		CHECK(host->commit_taps(nullptr, 1u) == -EINVAL);

		CHECK(hip->embed_tokens(prompt.data(), 6u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 2u, 0u, 0u, 6u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 2u, 99u, 0u, 1u) == -EINVAL); /* invalid slot */
		CHECK(host->commit_taps(nullptr, 1u) == -EINVAL);

		CHECK(hip->embed_tokens(prompt.data(), 6u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 2u, 0u, 0u, 6u) == 0);
		CHECK(host->load(SidecarDrafterKind::DFlash2, "/nonexistent/dflash2", &err) != 0);
		CHECK(host->commit_taps(nullptr, 1u) == -EINVAL);
		CHECK_EQ(host->block_size(), 8);

		/*
		 * Target output-head LoRA applies ONLY when DFlash2 projects through the borrowed
		 * target lm_head_ (!own_head), never when the drafter owns its own lm_head.weight.
		 */
		CHECK(set_sig("lora_project_a_f16", "pppuiu") == 0);
		CHECK(set_sig("lora_project_b_add_f16", "pppuuuuuf") == 0);
		LoraAdapter head_lora;
		head_lora.name = "head_only";
		{
			LoraTensor lt;
			lt.key = LoraSlotKey{-1, LoraTarget::LmHead};
			lt.canonical_name = "output.weight";
			lt.in_dim = 32u;
			lt.out_dim = 16u;
			lt.rank = 4u;
			lt.base_scale = 1.0f;
			lt.a_f16.assign(4u * 32u, 0x3C00u);
			lt.b_f16.assign(16u * 4u, 0x3800u);
			head_lora.tensors.push_back(std::move(lt));
		}
		CHECK(hip->lora_capability() != nullptr);
		CHECK(hip->lora_capability()->load_lora_adapter(1u, head_lora, &err) == 0);
		const ActiveLoraBinding head_bind{1u, 1.0f};
		CHECK(hip->lora_capability()->set_active_loras(&head_bind, 1u) == 0);

		/* Owned lm_head (causal): zero target LoRA launches. */
		hip->set_head_screen_mode(HeadScreenMode::Off);
		st->launch_log_count = 0;
		CHECK(host->propose(3, 6u, 5u, res, false, &err) == 0);
		CHECK_EQ(count_launches("lora_project_a_f16"), 0);
		CHECK_EQ(count_launches("lora_project_b_add_f16"), 0);

		/* Borrowed target lm_head (sidecar): active target LmHead LoRA applies. */
		CHECK(host->load(SidecarDrafterKind::DFlash2, sidecar.path.string(), &err) == 0);
		CHECK(hip->set_hidden_tap_layers({0u, 1u}) == 0);
		CHECK(hip->embed_tokens(prompt.data(), 6u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 2u, 0u, 0u, 6u) == 0);
		CHECK(host->commit_taps(nullptr, 6u) == 0);
		st->launch_log_count = 0;
		CHECK(host->propose(3, 6u, 5u, res, false, &err) == 0);
		CHECK_EQ(count_launches("lora_project_a_f16"), 1);
		CHECK_EQ(count_launches("lora_project_b_add_f16"), 1);
		CHECK(hip->lora_capability()->set_active_loras(nullptr, 0u) == 0);
		hip->lora_capability()->unload_lora_adapter(1u);

		/*
		 * Upload error-path stream drain: failing copy_h2d_chunked's event sync during
		 * drafter weight upload drains the stream before freeing host staging or device
		 * buffers (zero pending async ops, zero frees while pending, prior drafter intact).
		 */
		CHECK(hip->sync() == 0);
		const int allocs_before_sync_fail = st->active_allocs;
		st->free_while_async_pending = 0;
		st->fail_event_sync_after = 0;
		CHECK(host->load(SidecarDrafterKind::DFlash2, ckpt.path.string(), &err) != 0);
		CHECK_EQ(st->pending_async_ops, 0);
		CHECK_EQ(st->free_while_async_pending, 0);
		CHECK_EQ(st->active_allocs, allocs_before_sync_fail);
		CHECK_EQ(host->block_size(), 8);
	}
	CHECK(get_state()->active_allocs == 0);
	CHECK(get_state()->free_while_async_pending == 0);
}

} /* namespace cinder::hip_mock_test */
