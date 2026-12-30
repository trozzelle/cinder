/*
 * Cinder: tests/test_scheduler_topology.cpp
 *
 * Unit & integration verification for engine/scheduler_topology.{h,cpp}:
 *   1. Exhaustive resolve_kv_holders() matrix across all 9 ExecModes x 5 DraftModes.
 *   2. Engine-level Speculative + DraftMode::External min_total/min_max/min_avail
 *      KV block bound consistency check.
 *   3. CPU+CPU DualGpuEngine parity matrix across SingleCpu, LayerSplit (sync,
 *      solo-lookahead, microbatch pipeline), ExpertSplit, PrefillDecode, and
 *      PrefillAccel, with clean worker/ring shutdown.
 */
#include "harness/mini_gguf.h"
#include "runtime/scheduler/scheduler.h"
#include "runtime/scheduler/scheduler_topology.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unistd.h>
#include <vector>

namespace
{

int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));     \
			g_fails++;                                                                 \
		}                                                                                  \
	} while (0)

struct ScopedTempFile {
	std::string path;
	explicit ScopedTempFile(std::string p) : path(std::move(p)) {}
	~ScopedTempFile()
	{
		if (!path.empty())
			std::remove(path.c_str());
	}
	ScopedTempFile(const ScopedTempFile &) = delete;
	ScopedTempFile &operator=(const ScopedTempFile &) = delete;
};

using namespace cinder;

void test_resolve_kv_holders_matrix()
{
	ComputeBackend *const pri = reinterpret_cast<ComputeBackend *>(uintptr_t{0x1000u});
	ComputeBackend *const sec = reinterpret_cast<ComputeBackend *>(uintptr_t{0x2000u});

	constexpr ExecMode kModes[] = {
		ExecMode::SingleCpu,   ExecMode::SingleMetal, ExecMode::SingleHip,
		ExecMode::LayerSplit,  ExecMode::Speculative, ExecMode::PrefillDecode,
		ExecMode::ExpertSplit, ExecMode::SingleCuda,  ExecMode::PrefillAccel,
	};
	constexpr DraftMode kDrafts[] = {
		DraftMode::External, DraftMode::Mtp,    DraftMode::DFlash2,
		DraftMode::Ngram,    DraftMode::Eagle3,
	};

	for (ExecMode m : kModes) {
		for (DraftMode d : kDrafts) {
			/* Both primary and secondary present. */
			const KvHolderSet both = resolve_kv_holders(m, d, pri, sec);
			switch (m) {
			case ExecMode::SingleCpu:
			case ExecMode::SingleMetal:
			case ExecMode::SingleHip:
			case ExecMode::SingleCuda:
			case ExecMode::ExpertSplit:
				CHECK(both.count == 1u && both.holders[0] == pri &&
				              both.holders[1] == nullptr,
				      "Single/ExpertSplit holds primary only");
				CHECK(both.decode_owner == pri && !both.dual_layer_split,
				      "Single/ExpertSplit decode_owner is primary");
				{
					const KvHolderSet batch = both.batch_kv_holders();
					CHECK(batch.count == 1u && batch.holders[0] == pri,
					      "Single/ExpertSplit batch holders == {primary}");
				}
				break;

			case ExecMode::LayerSplit:
				CHECK(both.count == 2u && both.holders[0] == pri &&
				              both.holders[1] == sec,
				      "LayerSplit holds primary and secondary");
				CHECK(both.decode_owner == pri && both.dual_layer_split,
				      "LayerSplit decode_owner is primary and dual_layer_split");
				{
					const KvHolderSet batch = both.batch_kv_holders();
					CHECK(batch.count == 2u && batch.holders[0] == pri &&
					              batch.holders[1] == sec,
					      "LayerSplit batch holders == {primary, secondary}");
				}
				break;

			case ExecMode::PrefillDecode:
			case ExecMode::PrefillAccel:
				CHECK(both.count == 1u && both.holders[0] == sec &&
				              both.holders[1] == nullptr,
				      "Disagg holds secondary KV only");
				CHECK(both.decode_owner == sec && !both.dual_layer_split,
				      "Disagg decode_owner is secondary");
				{
					const KvHolderSet batch = both.batch_kv_holders();
					CHECK(batch.count == 1u && batch.holders[0] == sec,
					      "Disagg batch holders == {secondary}");
				}
				break;

			case ExecMode::Speculative:
				if (d == DraftMode::External) {
					CHECK(both.count == 2u && both.holders[0] == pri &&
					              both.holders[1] == sec,
					      "Speculative+External holds primary and secondary");
				} else {
					CHECK(both.count == 1u && both.holders[0] == pri &&
					              both.holders[1] == nullptr,
					      "Speculative non-External holds primary only");
				}
				CHECK(both.decode_owner == pri && !both.dual_layer_split,
				      "Speculative decode_owner is primary");
				{
					const KvHolderSet batch = both.batch_kv_holders();
					CHECK(batch.count == 1u && batch.holders[0] == pri &&
					              batch.holders[1] == nullptr,
					      "Speculative batch holders exclude solo-only "
					      "secondary");
				}
				break;
			}

			/* Secondary null fallback. */
			const KvHolderSet pri_only = resolve_kv_holders(m, d, pri, nullptr);
			CHECK(pri_only.count == 1u && pri_only.holders[0] == pri &&
			              pri_only.holders[1] == nullptr,
			      "Null secondary falls back to primary holder");
			CHECK(!pri_only.dual_layer_split,
			      "dual_layer_split false when secondary is null");
			if (m == ExecMode::PrefillDecode || m == ExecMode::PrefillAccel) {
				CHECK(pri_only.decode_owner == nullptr,
				      "Disagg decode_owner tracks secondary even when null");
			} else {
				CHECK(pri_only.decode_owner == pri,
				      "Non-disagg decode_owner is primary");
			}

			/* Same pointer passed for both sides should not duplicate holder entry. */
			const KvHolderSet aliased = resolve_kv_holders(m, d, pri, pri);
			CHECK(aliased.count == 1u && aliased.holders[0] == pri,
			      "Aliased primary==secondary avoids duplicate KV holder");

			/* Null pointers yield empty holder set cleanly. */
			const KvHolderSet empty = resolve_kv_holders(m, d, nullptr, nullptr);
			CHECK(empty.count == 0u && empty.holders[0] == nullptr &&
			              empty.holders[1] == nullptr &&
			              empty.decode_owner == nullptr && !empty.dual_layer_split,
			      "Null backends yield empty KvHolderSet");
		}
	}

	std::printf("[PASS] test_resolve_kv_holders_matrix (45 mode combinations)\n");
}

void test_speculative_external_kv_bounds_consistency()
{
	ScopedTempFile target_tmp(test_synth::write_cycle_model(20261u, 6u, false, "topo_spec_t"));
	ScopedTempFile draft_tmp(test_synth::write_cycle_model(20262u, 6u, false, "topo_spec_d"));

	/*
	 * Give primary a larger KV pool (128 tokens = 8 blocks) than the draft backend's
	 * context_len-sized pool (64 tokens = 4 blocks). Previously min_avail_kv_blocks()
	 * omitted secondary_ for Speculative+External and reported avail=8 > total=4.
	 */
	EngineOptions opts{};
	opts.mode = ExecMode::Speculative;
	opts.draft_mode = DraftMode::External;
	opts.model_path = target_tmp.path;
	opts.draft_model_path = draft_tmp.path;
	opts.target_gpu = GpuChoice::Cpu;
	opts.draft_gpu = GpuChoice::Cpu;
	opts.context_len = 64u;
	opts.kv_pool_tokens = 128u;
	opts.kv_pool_grow = false;
	opts.prefill_chunk = 32u;
	opts.draft_tokens = 3u;
	opts.temperature = 0.0f;
	opts.max_batch_size = 1u;
	opts.prefix_cache_slots = 0u;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, err.c_str());

	uint32_t total = 0u, max_b = 0u, avail = 0u;
	CHECK(eng.debug_kv_block_bounds(total, max_b, avail), "debug_kv_block_bounds ok");
	CHECK(total == 4u && max_b == 4u && avail == 4u,
	      "Speculative+External min_avail matches min_total/min_max across target & draft");

	const std::vector<int32_t> prompt = {5, 6, 7, 8, 9, 10};
	RunStats st{};
	CHECK(eng.generate(prompt, 10u, st, nullptr, &err) == 0, err.c_str());
	CHECK(st.generated_ids.size() == 10u, "Speculative+External generated 10 tokens");

	uint32_t total2 = 0u, max2 = 0u, avail2 = 0u;
	CHECK(eng.debug_kv_block_bounds(total2, max2, avail2), "debug_kv_block_bounds post-run");
	CHECK(avail2 == total2 && total2 == 4u && max2 == 4u,
	      "Speculative+External KV bounds return to initial min cleanly after generate");

	eng.shutdown();
	std::printf("[PASS] test_speculative_external_kv_bounds_consistency\n");
}

void test_topology_cpu_parity_matrix()
{
	ScopedTempFile model_tmp(test_synth::write_cycle_model(20263u, 8u, false, "topo_parity"));

	const std::vector<int32_t> p0 = {5, 6, 7, 8, 9, 10, 11, 12};
	const std::vector<int32_t> p1 = {7, 8, 9, 10, 11, 12, 5, 6};
	constexpr uint32_t kGen = 12u;

	auto configure_base = [&](ExecMode mode) {
		EngineOptions o{};
		o.mode = mode;
		o.model_path = model_tmp.path;
		o.first_gpu = GpuChoice::Cpu;
		o.second_gpu = GpuChoice::Cpu;
		o.prefill_gpu = GpuChoice::Cpu;
		o.decode_gpu = GpuChoice::Cpu;
		o.split_layer = 1u;
		o.wire_f32 = true;
		o.context_len = 64u;
		o.prefill_chunk = 4u;
		o.pd_min_prompt_tokens = 4u;
		o.temperature = 0.0f;
		o.max_batch_size = 4u;
		o.prefix_cache_slots = 0u;
		return o;
	};

	auto run_batch2 = [&](const EngineOptions &o, const char *label,
	                      std::vector<std::vector<int32_t>> &out_toks) {
		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(o, &err) == 0, err.c_str());

		out_toks.assign(2u, {});
		std::vector<int> rcs(2u, -1);
		std::mutex mu;
		std::condition_variable cv;
		uint32_t done = 0u;

		const std::vector<std::vector<int32_t>> prompts = {p0, p1};
		for (uint32_t i = 0u; i < 2u; i++) {
			BatchSubmitItem item{};
			item.req.prompt_ids = prompts[i];
			item.req.max_tokens = kGen;
			item.on_done = [&, i](int rc, const RunStats &st, const std::string &) {
				std::lock_guard<std::mutex> lk(mu);
				rcs[i] = rc;
				out_toks[i] = st.generated_ids;
				done++;
				cv.notify_all();
			};
			CHECK(eng.submit_batch_request(std::move(item)) == 0, label);
		}
		while (true) {
			{
				std::lock_guard<std::mutex> lk(mu);
				if (done == 2u)
					break;
			}
			if (!eng.step_batch(&err))
				break;
		}
		CHECK(done == 2u, label);
		CHECK(rcs[0] == 0 && rcs[1] == 0, label);
		eng.shutdown();
	};

	std::vector<std::vector<int32_t>> ref_toks;
	run_batch2(configure_base(ExecMode::SingleCpu), "SingleCpu", ref_toks);

	/* LayerSplit sync (pipeline off) */
	{
		EngineOptions o = configure_base(ExecMode::LayerSplit);
		o.layer_split_pipeline = false;
		std::vector<std::vector<int32_t>> got;
		run_batch2(o, "LayerSplit sync", got);
		CHECK(got == ref_toks, "LayerSplit sync == SingleCpu");
	}

	/* LayerSplit microbatch pipeline */
	{
		EngineOptions o = configure_base(ExecMode::LayerSplit);
		o.layer_split_pipeline = true;
		std::vector<std::vector<int32_t>> got;
		run_batch2(o, "LayerSplit microbatch", got);
		CHECK(got == ref_toks, "LayerSplit microbatch == SingleCpu");
	}

	/* LayerSplit solo lookahead pipeline */
	{
		EngineOptions o = configure_base(ExecMode::LayerSplit);
		o.layer_split_pipeline = true;
		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(o, &err) == 0, err.c_str());

		std::vector<int32_t> got_solo;
		int done_rc = -1;
		bool finished = false;
		BatchSubmitItem it{};
		it.req.prompt_ids = p0;
		it.req.max_tokens = kGen;
		it.req.prediction_ids = ref_toks[0];
		it.on_done = [&](int rc, const RunStats &st, const std::string &) {
			done_rc = rc;
			got_solo = st.generated_ids;
			finished = true;
		};
		CHECK(eng.submit_batch_request(std::move(it)) == 0, "LayerSplit solo submit");
		while (!finished && eng.step_batch(&err)) {}
		CHECK(finished && done_rc == 0 && got_solo == ref_toks[0],
		      "LayerSplit solo lookahead == SingleCpu");
		eng.shutdown();
	}

	/* ExpertSplit */
	{
		EngineOptions o = configure_base(ExecMode::ExpertSplit);
		o.split_layer = 0u;
		o.expert_ratio = 0.5f;
		std::vector<std::vector<int32_t>> got;
		run_batch2(o, "ExpertSplit", got);
		CHECK(got == ref_toks, "ExpertSplit == SingleCpu");
	}

	/* PrefillDecode */
	{
		EngineOptions o = configure_base(ExecMode::PrefillDecode);
		o.split_layer = 0u;
		std::vector<std::vector<int32_t>> got;
		run_batch2(o, "PrefillDecode", got);
		CHECK(got == ref_toks, "PrefillDecode == SingleCpu");
	}

	/* PrefillAccel */
	{
		EngineOptions o = configure_base(ExecMode::PrefillAccel);
		o.split_layer = 1u;
		std::vector<std::vector<int32_t>> got;
		run_batch2(o, "PrefillAccel", got);
		CHECK(got == ref_toks, "PrefillAccel == SingleCpu");
	}

	std::printf("[PASS] test_topology_cpu_parity_matrix\n");
}

std::string write_qwen3_tiny(uint32_t seed, const char *tag)
{
	std::mt19937 rng(seed);
	constexpr uint32_t V = 48u, D = 32u, NH = 2u, NKV = 1u, HD = 16u, FF = 32u;
	constexpr uint32_t n_layers = 2u;

	test_synth::MiniGgufWriter w;
	w.add_str("general.architecture", "qwen3");
	w.add_str("tokenizer.ggml.model", "gpt2");
	w.add_u32("qwen3.vocab_size", V);
	w.add_u32("qwen3.context_length", 64u);
	w.add_u32("qwen3.embedding_length", D);
	w.add_u32("qwen3.block_count", n_layers);
	w.add_u32("qwen3.attention.head_count", NH);
	w.add_u32("qwen3.attention.head_count_kv", NKV);
	w.add_u32("qwen3.attention.key_length", HD);
	w.add_u32("qwen3.feed_forward_length", FF);
	w.add_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32("qwen3.rope.freq_base", 10000.0f);
	w.add_u32("qwen3.rope.dimension_count", HD);

	std::vector<std::string> vocab(V);
	for (uint32_t i = 0u; i < V; i++)
		vocab[i] = "t" + std::to_string(i);
	vocab[1] = "<|im_end|>";
	w.add_str_arr("tokenizer.ggml.tokens", vocab);
	w.add_u32("tokenizer.ggml.eos_token_id", 1u);

	const float s = 0.08f;
	w.add_f32_tensor("token_embd.weight", {D, V}, test_synth::rvec(rng, V * D, 0.25f));
	w.add_f32_tensor("output_norm.weight", {D}, test_synth::nvec(rng, D));
	w.add_f32_tensor("output.weight", {D, V}, test_synth::rvec(rng, V * D, s));

	for (uint32_t l = 0u; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(p + "attn_norm.weight", {D}, test_synth::nvec(rng, D));
		w.add_f32_tensor(p + "ffn_norm.weight", {D}, test_synth::nvec(rng, D));
		w.add_f32_tensor(p + "attn_q_norm.weight", {HD}, test_synth::nvec(rng, HD));
		w.add_f32_tensor(p + "attn_k_norm.weight", {HD}, test_synth::nvec(rng, HD));
		w.add_f32_tensor(p + "attn_q.weight", {D, NH * HD},
		                 test_synth::rvec(rng, D * NH * HD, s));
		w.add_f32_tensor(p + "attn_k.weight", {D, NKV * HD},
		                 test_synth::rvec(rng, D * NKV * HD, s));
		w.add_f32_tensor(p + "attn_v.weight", {D, NKV * HD},
		                 test_synth::rvec(rng, D * NKV * HD, s));
		w.add_f32_tensor(p + "attn_output.weight", {NH * HD, D},
		                 test_synth::rvec(rng, NH * HD * D, s));
		w.add_f32_tensor(p + "ffn_gate.weight", {D, FF}, test_synth::rvec(rng, D * FF, s));
		w.add_f32_tensor(p + "ffn_up.weight", {D, FF}, test_synth::rvec(rng, D * FF, s));
		w.add_f32_tensor(p + "ffn_down.weight", {FF, D}, test_synth::rvec(rng, FF * D, s));
	}

	const std::string path = std::string("/tmp/cinder_") + tag + "_" + std::to_string(seed) +
	                         "_" + std::to_string(getpid()) + ".gguf";
	if (!w.write(path))
		std::abort();
	return path;
}

void test_speculative_external_multislot_batch_and_prefix()
{
	ScopedTempFile target_tmp(write_qwen3_tiny(20271u, "topo_spec_batch_t"));
	ScopedTempFile draft_tmp(write_qwen3_tiny(20272u, "topo_spec_batch_d"));

	std::vector<std::vector<int32_t>> prompts(3u, std::vector<int32_t>(40u));
	for (uint32_t i = 0u; i < 32u; i++) {
		const int32_t tok = static_cast<int32_t>(3u + (i % 35u));
		for (uint32_t r = 0u; r < 3u; r++)
			prompts[r][i] = tok;
	}
	for (uint32_t r = 0u; r < 3u; r++) {
		for (uint32_t i = 32u; i < 40u; i++)
			prompts[r][i] = static_cast<int32_t>(4u + ((i + r * 7u) % 35u));
	}
	constexpr uint32_t kGen = 6u;

	/* Reference SingleCpu outputs */
	std::vector<std::vector<int32_t>> ref_ids(3u);
	{
		EngineOptions ro{};
		ro.mode = ExecMode::SingleCpu;
		ro.model_path = target_tmp.path;
		ro.first_gpu = GpuChoice::Cpu;
		ro.context_len = 64u;
		ro.prefill_chunk = 32u;
		ro.temperature = 0.0f;
		ro.max_batch_size = 1u;
		ro.prefix_cache_slots = 0u;
		DualGpuEngine ref_eng;
		std::string err;
		CHECK(ref_eng.init(ro, &err) == 0, err.c_str());
		for (uint32_t r = 0u; r < 3u; r++) {
			RunStats st{};
			CHECK(ref_eng.generate(prompts[r], kGen, st, nullptr, &err) == 0,
			      err.c_str());
			ref_ids[r] = std::move(st.generated_ids);
		}
		ref_eng.shutdown();
	}

	/*
	 * Multi-slot Speculative + External: secondary_ is a 1-slot 64-token (4-block)
	 * non-growable pool, while primary_ is 128-token (8-block) growable. Request 0 fills
	 * 3 of 4 blocks on secondary_ (leaving 1 free block on secondary_); requests 1 & 2
	 * arrive while request 0 is decoding and share 32 tokens (2 blocks) on primary_.
	 * Batch admission & prefix sharing must ignore solo-only secondary_ so primary_
	 * neither loop-grows nor starves, and slot_id >= 1 cleanly reclaims on finish.
	 */
	EngineOptions so{};
	so.mode = ExecMode::Speculative;
	so.draft_mode = DraftMode::External;
	so.model_path = target_tmp.path;
	so.draft_model_path = draft_tmp.path;
	so.target_gpu = GpuChoice::Cpu;
	so.draft_gpu = GpuChoice::Cpu;
	so.context_len = 64u;
	so.kv_pool_tokens = 128u;
	so.kv_pool_grow = true;
	so.prefill_chunk = 64u;
	so.draft_tokens = 2u;
	so.temperature = 0.0f;
	so.max_batch_size = 3u;
	so.prefix_cache_slots = 4u;
	so.prefix_cache_mb = 8u;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(so, &err) == 0, err.c_str());
	const uint32_t init_pri_blocks = eng.kv_pool_stats().pool.total_blocks;
	CHECK(init_pri_blocks == 8u, "Speculative+External primary starts at 8 blocks");

	std::vector<std::vector<int32_t>> got_ids(3u);
	std::vector<uint32_t> cached_toks(3u, 0u);
	std::vector<int> rcs(3u, -1);
	uint32_t done = 0u;

	auto submit_req = [&](uint32_t idx) {
		BatchSubmitItem item{};
		item.req.prompt_ids = prompts[idx];
		item.req.max_tokens = kGen;
		item.on_done = [&, idx](int rc, const RunStats &st, const std::string &) {
			rcs[idx] = rc;
			got_ids[idx] = st.generated_ids;
			cached_toks[idx] = st.cached_prompt_tokens;
			done++;
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0, "submit spec-ext req");
	};

	submit_req(0u);
	/* Step until request 0 completes prefill (now Decoding in solo spec, holding 3/4 draft blocks). */
	for (int step = 0; step < 8 && eng.batch_status().decoding_slots == 0u; step++)
		CHECK(eng.step_batch(&err), err.c_str());
	CHECK(eng.batch_status().decoding_slots == 1u, "slot 0 entered decoding");

	submit_req(1u);
	submit_req(2u);
	/* First step_batch admits slots 1 and 2 via batch_kv_holders() without stalling or growing primary_. */
	CHECK(eng.step_batch(&err), err.c_str());
	CHECK(eng.batch_status().active_slots == 3u, "requests 1 & 2 admitted concurrently without "
	                                             "clamping to 1-slot External draft pool");
	CHECK(eng.kv_pool_stats().pool.total_blocks == init_pri_blocks,
	      "primary KV pool did not spuriously grow during multi-slot Speculative+External "
	      "admission");

	while (done < 3u) {
		if (!eng.step_batch(&err))
			break;
	}
	CHECK(done == 3u, "all 3 Speculative+External batch requests completed");
	for (uint32_t r = 0u; r < 3u; r++) {
		CHECK(rcs[r] == 0, "Speculative+External req rc == 0");
		CHECK(got_ids[r] == ref_ids[r], "Speculative+External batch greedy parity");
	}
	CHECK(cached_toks[1] >= 32u && cached_toks[2] >= 32u,
	      "batched Speculative+External requests hit primary CoW/prefix cache");
	CHECK(eng.kv_pool_stats().pool.total_blocks == init_pri_blocks,
	      "primary KV pool stayed at initial 8 blocks with zero runaway grow");

	uint32_t tot = 0u, mx = 0u, av = 0u;
	CHECK(eng.debug_kv_block_bounds(tot, mx, av) && av == tot,
	      "Speculative+External KV bounds return clean after multi-slot batch");

	eng.shutdown();
	std::printf("[PASS] test_speculative_external_multislot_batch_and_prefix\n");
}

void test_shutdown_reclaims_active_kv_blocks()
{
	ScopedTempFile model_tmp(write_qwen3_tiny(20273u, "topo_shutdown_reclaim"));

	/* 1. SingleCpu active slot shutdown reclaims KV blocks before on_done / ~ExecState finishes. */
	{
		EngineOptions o{};
		o.mode = ExecMode::SingleCpu;
		o.model_path = model_tmp.path;
		o.first_gpu = GpuChoice::Cpu;
		o.context_len = 64u;
		o.prefill_chunk = 32u;
		o.temperature = 0.0f;
		o.max_batch_size = 2u;
		o.prefix_cache_slots = 0u;

		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(o, &err) == 0, err.c_str());

		bool cb_called = false;
		uint32_t used_in_cb = UINT32_MAX;
		BatchSubmitItem item{};
		item.req.prompt_ids.assign(24u, 7);
		item.req.max_tokens = 16u;
		item.on_done = [&](int rc, const RunStats &st, const std::string &) {
			cb_called = true;
			used_in_cb = eng.kv_pool_stats().pool.used_blocks;
			CHECK(rc == 0 && st.cancelled, "active slot cancelled cleanly on shutdown");
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0, "submit active shutdown req");
		CHECK(eng.step_batch(&err), "step active slot before shutdown");
		CHECK(eng.kv_pool_stats().pool.used_blocks > 0u,
		      "active slot holds KV blocks prior to shutdown");

		eng.shutdown();
		CHECK(cb_called, "on_done fired during shutdown sweep_cancelled()");
		CHECK(used_in_cb == 0u,
		      "shutdown reclaimed active KV blocks BEFORE on_done and topology_.reset()");
	}

	/* 2. PrefillDecode mid-RemotePrefilling shutdown drains worker, resets ring, and reclaims KV. */
	{
		EngineOptions o{};
		o.mode = ExecMode::PrefillDecode;
		o.model_path = model_tmp.path;
		o.prefill_gpu = GpuChoice::Cpu;
		o.decode_gpu = GpuChoice::Cpu;
		o.wire_f32 = true;
		o.context_len = 64u;
		o.prefill_chunk = 4u;
		o.pd_min_prompt_tokens = 4u;
		o.temperature = 0.0f;
		o.max_batch_size = 2u;
		o.prefix_cache_slots = 0u;

		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(o, &err) == 0, err.c_str());

		bool cb_called = false;
		uint32_t used_in_cb = UINT32_MAX;
		BatchSubmitItem item{};
		item.req.prompt_ids.assign(24u, 9);
		item.req.max_tokens = 8u;
		item.on_done = [&](int, const RunStats &st, const std::string &) {
			cb_called = true;
			used_in_cb = eng.kv_pool_stats().pool.used_blocks;
			CHECK(st.cancelled,
			      "PrefillDecode active slot marked cancelled on shutdown");
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0, "submit PD shutdown req");
		CHECK(eng.step_batch(&err), "step PD slot into RemotePrefilling");

		eng.shutdown();
		CHECK(cb_called, "PrefillDecode on_done fired on shutdown");
		CHECK(used_in_cb == 0u,
		      "PrefillDecode shutdown reclaimed secondary KV blocks cleanly");
	}

	std::printf("[PASS] test_shutdown_reclaims_active_kv_blocks\n");
}

void test_debug_swap_backend_after_expert_split()
{
	ScopedTempFile model_tmp(test_synth::write_cycle_model(20274u, 8u, false, "topo_swap_es"));
	EngineOptions o{};
	o.mode = ExecMode::ExpertSplit;
	o.model_path = model_tmp.path;
	o.first_gpu = GpuChoice::Cpu;
	o.second_gpu = GpuChoice::Cpu;
	o.expert_ratio = 0.5f;
	o.wire_f32 = true;
	o.context_len = 64u;
	o.prefill_chunk = 8u;
	o.temperature = 0.0f;
	o.max_batch_size = 2u;
	o.prefix_cache_slots = 0u;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(o, &err) == 0, err.c_str());

	const std::vector<int32_t> prompt = {5, 6, 7, 8, 9, 10};
	RunStats st1{};
	CHECK(eng.generate(prompt, 8u, st1, nullptr, &err) == 0, err.c_str());

	/* Swap secondary_ and primary_ out and back after ew_thread_ was active: must join worker
	 * and refresh TopologyRunner + LoRA caches without UAF under ASan. */
	auto old_sec = eng.debug_swap_secondary_backend(nullptr);
	CHECK(old_sec != nullptr, "swapped out secondary backend after ExpertSplit run");
	CHECK(eng.debug_swap_secondary_backend(std::move(old_sec)) == nullptr,
	      "restored secondary backend");

	auto old_pri = eng.debug_swap_primary_backend(nullptr);
	CHECK(old_pri != nullptr, "swapped out primary backend after ExpertSplit run");
	CHECK(eng.debug_swap_primary_backend(std::move(old_pri)) == nullptr,
	      "restored primary backend");

	RunStats st2{};
	CHECK(eng.generate(prompt, 8u, st2, nullptr, &err) == 0, err.c_str());
	CHECK(st2.generated_ids == st1.generated_ids,
	      "ExpertSplit post-swap generation matches pre-swap greedy tokens");

	eng.shutdown();
	std::printf("[PASS] test_debug_swap_backend_after_expert_split\n");
}

struct DummyTopologyHost final : public TopologyHost {
	EngineOptions opts{};
	ModelConfig cfg{};
	ModelConfig draft_cfg{};
	ComputeBackend *pri = nullptr;
	ComputeBackend *sec = nullptr;
	std::vector<Inkling2VisitSegment> segs;
	std::atomic<bool> cancel{false};

	const EngineOptions &options() const override
	{
		return opts;
	}
	const ModelConfig &config() const override
	{
		return cfg;
	}
	const ModelConfig &draft_config() const override
	{
		return draft_cfg;
	}
	ComputeBackend *primary() const override
	{
		return pri;
	}
	ComputeBackend *secondary() const override
	{
		return sec;
	}
	ComputeBackend *draft_backend() const override
	{
		return nullptr;
	}
	macrdna_metal_buf_t *shared_buf() const override
	{
		return nullptr;
	}
	macrdna_metal_ring_t *ring() const override
	{
		return nullptr;
	}
	uint32_t resolved_split_layer() const override
	{
		return 0u;
	}
	const std::vector<Inkling2VisitSegment> &inkling2_segments() const override
	{
		return segs;
	}
	uint32_t resolved_hip_experts() const override
	{
		return 0u;
	}
	size_t expert_in_offset() const override
	{
		return 0u;
	}
	size_t expert_route_offset() const override
	{
		return 0u;
	}
	size_t expert_out_offset() const override
	{
		return 0u;
	}
	SpecDrafter *spec_drafter() const override
	{
		return nullptr;
	}
	uint32_t effective_kv_seq_limit() const override
	{
		return 64u;
	}
	bool verify_batched_unsupported() const override
	{
		return false;
	}
	const std::atomic<bool> &global_cancel_flag() const override
	{
		return cancel;
	}
	void sync_backends() override {}
	int apply_backend_loras(ComputeBackend *, const std::vector<ActiveLoraBinding> &) override
	{
		return 0;
	}
	void invalidate_primary_lora_cache() override {}
	void publish_ls_pipe_stats(const LayerSplitPipeStats &) override {}
	void add_slot_handoff_stats(uint32_t, double, uint64_t) override {}
	void add_slot_expert_split_stats(uint32_t, bool) override {}
	void abort_slot_from_topology(uint32_t, int, const std::string &) override {}
	bool query_slot_lookahead_info(uint32_t, uint64_t &, uint64_t &, uint32_t &) const override
	{
		return false;
	}
	bool propose_solo_lookahead_token(uint32_t, uint32_t, int32_t &) override
	{
		return false;
	}
	bool slot_req_cancelled(uint32_t) const override
	{
		return false;
	}
};

void test_resolve_slot0_eval_target()
{
	ComputeBackend *const pri = reinterpret_cast<ComputeBackend *>(uintptr_t{0x1000u});
	ComputeBackend *const sec = reinterpret_cast<ComputeBackend *>(uintptr_t{0x2000u});

	constexpr ExecMode kModes[] = {
		ExecMode::SingleCpu,   ExecMode::SingleMetal, ExecMode::SingleHip,
		ExecMode::LayerSplit,  ExecMode::Speculative, ExecMode::PrefillDecode,
		ExecMode::ExpertSplit, ExecMode::SingleCuda,  ExecMode::PrefillAccel,
	};

	for (ExecMode m : kModes) {
		DummyTopologyHost host;
		host.opts.mode = m;
		host.pri = pri;
		host.sec = sec;

		auto runner = create_topology_runner(m, host);
		const Slot0EvalTarget prefill_eval = runner->resolve_slot0_eval_target(false);
		const Slot0EvalTarget decode_eval = runner->resolve_slot0_eval_target(true);

		switch (m) {
		case ExecMode::LayerSplit:
			CHECK(prefill_eval.util_be == pri && prefill_eval.secondary_kv == sec &&
			              prefill_eval.dual_kv,
			      "LayerSplit prefill eval uses primary + dual_kv secondary");
			CHECK(decode_eval.util_be == pri && decode_eval.secondary_kv == sec &&
			              decode_eval.dual_kv,
			      "LayerSplit decode eval uses primary + dual_kv secondary");
			break;

		case ExecMode::PrefillAccel:
			CHECK(prefill_eval.util_be == sec && prefill_eval.secondary_kv == nullptr &&
			              !prefill_eval.dual_kv,
			      "PrefillAccel prefill eval uses secondary without dual_kv");
			CHECK(decode_eval.util_be == sec && decode_eval.secondary_kv == nullptr &&
			              !decode_eval.dual_kv,
			      "PrefillAccel decode eval uses secondary without dual_kv");
			break;

		case ExecMode::PrefillDecode:
			CHECK(prefill_eval.util_be == pri && prefill_eval.secondary_kv == nullptr &&
			              !prefill_eval.dual_kv,
			      "PrefillDecode non-decode eval uses primary without dual_kv");
			CHECK(decode_eval.util_be == sec && decode_eval.secondary_kv == nullptr &&
			              !decode_eval.dual_kv,
			      "PrefillDecode decode eval uses secondary without dual_kv");
			break;

		case ExecMode::SingleCpu:
		case ExecMode::SingleMetal:
		case ExecMode::SingleHip:
		case ExecMode::SingleCuda:
		case ExecMode::Speculative:
		case ExecMode::ExpertSplit:
			CHECK(prefill_eval.util_be == pri && prefill_eval.secondary_kv == nullptr &&
			              !prefill_eval.dual_kv,
			      "Single/Speculative/ExpertSplit prefill eval uses primary");
			CHECK(decode_eval.util_be == pri && decode_eval.secondary_kv == nullptr &&
			              !decode_eval.dual_kv,
			      "Single/Speculative/ExpertSplit decode eval uses primary");
			break;
		}

		/* Null secondary fallback. */
		host.sec = nullptr;
		const Slot0EvalTarget null_prefill = runner->resolve_slot0_eval_target(false);
		const Slot0EvalTarget null_decode = runner->resolve_slot0_eval_target(true);
		CHECK(null_prefill.util_be == pri && null_prefill.secondary_kv == nullptr &&
		              !null_prefill.dual_kv,
		      "Null secondary prefill eval falls back to primary without dual_kv");
		CHECK(null_decode.util_be == pri && null_decode.secondary_kv == nullptr &&
		              !null_decode.dual_kv,
		      "Null secondary decode eval falls back to primary without dual_kv");
	}

	std::printf("[PASS] test_resolve_slot0_eval_target\n");
}

} /* namespace */

int main()
{
	test_resolve_kv_holders_matrix();
	test_resolve_slot0_eval_target();
	test_speculative_external_kv_bounds_consistency();
	test_topology_cpu_parity_matrix();
	test_speculative_external_multislot_batch_and_prefix();
	test_shutdown_reclaims_active_kv_blocks();
	test_debug_swap_backend_after_expert_split();

	if (g_fails != 0) {
		std::fprintf(stderr, "test_scheduler_topology: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_scheduler_topology: ALL TESTS PASSED\n");
	return 0;
}
