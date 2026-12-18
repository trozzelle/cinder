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
#include "mini_gguf.h"
#include "scheduler.h"
#include "scheduler_topology.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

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
	explicit ScopedTempFile(std::string p) : path(std::move(p))
	{
	}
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
		ExecMode::SingleCpu,     ExecMode::SingleMetal,  ExecMode::SingleHip,
		ExecMode::LayerSplit,    ExecMode::Speculative,  ExecMode::PrefillDecode,
		ExecMode::ExpertSplit,   ExecMode::SingleCuda,   ExecMode::PrefillAccel,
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
				break;

			case ExecMode::LayerSplit:
				CHECK(both.count == 2u && both.holders[0] == pri &&
				              both.holders[1] == sec,
				      "LayerSplit holds primary and secondary");
				CHECK(both.decode_owner == pri && both.dual_layer_split,
				      "LayerSplit decode_owner is primary and dual_layer_split");
				break;

			case ExecMode::PrefillDecode:
			case ExecMode::PrefillAccel:
				CHECK(both.count == 1u && both.holders[0] == sec &&
				              both.holders[1] == nullptr,
				      "Disagg holds secondary KV only");
				CHECK(both.decode_owner == sec && !both.dual_layer_split,
				      "Disagg decode_owner is secondary");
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
			              empty.holders[1] == nullptr && empty.decode_owner == nullptr &&
			              !empty.dual_layer_split,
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
		while (!finished && eng.step_batch(&err)) {
		}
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

} /* namespace */

int main()
{
	test_resolve_kv_holders_matrix();
	test_speculative_external_kv_bounds_consistency();
	test_topology_cpu_parity_matrix();

	if (g_fails != 0) {
		std::fprintf(stderr, "test_scheduler_topology: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_scheduler_topology: ALL TESTS PASSED\n");
	return 0;
}
