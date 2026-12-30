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

void run_core_vram_and_errors_tests(const HipMockContext &ctx)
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

	void *dl = ctx.dl;
	/* 19. L3-pinned device-local atomic MoE combine (M <= 32, d_model >= 512) vs M > 32 fallback */
	{
		/* Construct a 1-layer MoE GGUF with d_model=512, d_ff_exp=128, overlaid with EXL3 experts. */
		TempFile l3_tf;
		{
			std::vector<uint8_t> out;
			auto push_pod = [&](auto v) {
				uint8_t b[sizeof(v)];
				std::memcpy(b, &v, sizeof(v));
				out.insert(out.end(), b, b + sizeof(v));
			};
			auto push_str = [&](const std::string &s) {
				push_pod(static_cast<uint64_t>(s.size()));
				out.insert(out.end(), s.begin(), s.end());
			};
			auto add_kv_str = [&](const std::string &k, const std::string &v) {
				push_str(k);
				push_pod(static_cast<uint32_t>(GgufValType::String));
				push_str(v);
			};
			auto add_kv_u32 = [&](const std::string &k, uint32_t v) {
				push_str(k);
				push_pod(static_cast<uint32_t>(GgufValType::Uint32));
				push_pod(v);
			};
			const uint32_t d = 512u, nh = 8u, nkv = 2u, hd = 64u, vocab = 16u;
			const uint32_t n_layers = 1u, n_exp = 4u, top_k = 2u, d_ff_exp = 128u,
				       d_ff_sh = 128u;
			struct TSpec {
				std::string name;
				std::vector<uint64_t> dims;
				size_t nbytes;
				GgmlType type;
			};
			std::vector<TSpec> tensors;
			auto add_t = [&](const std::string &name, std::vector<uint64_t> dims,
			                 GgmlType type = GgmlType::F32) {
				size_t n = 1u;
				for (uint64_t v : dims)
					n *= static_cast<size_t>(v);
				tensors.push_back(TSpec{name, std::move(dims),
				                        n * ggml_type_size(type), type});
			};
			add_t("token_embd.weight", {d, vocab});
			add_t("output_norm.weight", {d});
			add_t("output.weight", {d, vocab});
			add_t("blk.0.attn_norm.weight", {d});
			add_t("blk.0.post_attention_norm.weight", {d});
			add_t("blk.0.attn_q.weight", {d, nh * hd});
			add_t("blk.0.attn_k.weight", {d, nkv * hd});
			add_t("blk.0.attn_v.weight", {d, nkv * hd});
			add_t("blk.0.attn_output.weight", {nh * hd, d});
			add_t("blk.0.ffn_gate_inp.weight", {d, n_exp});
			add_t("blk.0.ffn_gate_exps.weight", {d, d_ff_exp, n_exp});
			add_t("blk.0.ffn_up_exps.weight", {d, d_ff_exp, n_exp});
			add_t("blk.0.ffn_down_exps.weight", {d_ff_exp, d, n_exp});
			add_t("blk.0.ffn_gate_shexp.weight", {d, d_ff_sh});
			add_t("blk.0.ffn_up_shexp.weight", {d, d_ff_sh});
			add_t("blk.0.ffn_down_shexp.weight", {d_ff_sh, d});

			push_pod(static_cast<uint32_t>(0x46554747u));
			push_pod(static_cast<uint32_t>(3u));
			push_pod(static_cast<uint64_t>(tensors.size()));
			push_pod(static_cast<uint64_t>(12u));
			add_kv_str("general.architecture", "qwen35moe");
			add_kv_u32("qwen35moe.block_count", n_layers);
			add_kv_u32("qwen35moe.embedding_length", d);
			add_kv_u32("qwen35moe.attention.head_count", nh);
			add_kv_u32("qwen35moe.attention.head_count_kv", nkv);
			add_kv_u32("qwen35moe.attention.key_length", hd);
			add_kv_u32("qwen35moe.full_attention_interval", 1u);
			add_kv_u32("qwen35moe.context_length", 128u);
			add_kv_u32("qwen35moe.expert_count", n_exp);
			add_kv_u32("qwen35moe.expert_used_count", top_k);
			add_kv_u32("qwen35moe.expert_feed_forward_length", d_ff_exp);
			add_kv_u32("qwen35moe.expert_shared_feed_forward_length", d_ff_sh);
			uint64_t off = 0u;
			for (const auto &ts : tensors) {
				push_str(ts.name);
				push_pod(static_cast<uint32_t>(ts.dims.size()));
				for (uint64_t dv : ts.dims)
					push_pod(dv);
				push_pod(static_cast<uint32_t>(ts.type));
				push_pod(off);
				off = (off + ts.nbytes + 31u) & ~uint64_t(31u);
			}
			while (out.size() % 32u != 0u)
				out.push_back(0u);
			out.resize(out.size() + static_cast<size_t>(off), 0u);
			FILE *f = std::fopen(l3_tf.path.c_str(), "wb");
			CHECK(f != nullptr);
			CHECK(std::fwrite(out.data(), 1u, out.size(), f) == out.size());
			std::fclose(f);
		}
		GgufFile l3_gguf;
		ModelConfig l3_cfg{};
		CHECK(l3_gguf.open(l3_tf.path) == 0);
		CHECK(l3_gguf.parse_model_config(l3_cfg) == 0);
		CHECK_EQ(l3_cfg.d_model, 512u);

		class Exl3MoeOverlayStore final : public ModelStore
		{
		public:
			explicit Exl3MoeOverlayStore(const GgufFile &base) : base_(base)
			{
				make_exl3_exp("blk.0.ffn_gate_exps.weight", 512u, 128u, 4u,
				              gate_tv_, gate_p0_, gate_p1_, gate_p2_);
				make_exl3_exp("blk.0.ffn_up_exps.weight", 512u, 128u, 4u, up_tv_,
				              up_p0_, up_p1_, up_p2_);
				make_exl3_exp("blk.0.ffn_down_exps.weight", 128u, 512u, 4u,
				              down_tv_, down_p0_, down_p1_, down_p2_);
			}
			bool is_open() const override
			{
				return base_.is_open();
			}
			size_t file_size() const override
			{
				return base_.file_size();
			}
			size_t shard_count() const override
			{
				return base_.shard_count();
			}
			const TensorView *find_tensor(const std::string &name) const override
			{
				if (name == gate_tv_.name)
					return &gate_tv_;
				if (name == up_tv_.name)
					return &up_tv_;
				if (name == down_tv_.name)
					return &down_tv_;
				return base_.find_tensor(name);
			}
			void for_each_tensor(
				const std::function<void(const std::string &, const TensorView &)>
					&fn) const override
			{
				base_.for_each_tensor(
					[&](const std::string &name, const TensorView &tv) {
						if (name == gate_tv_.name)
							fn(name, gate_tv_);
						else if (name == up_tv_.name)
							fn(name, up_tv_);
						else if (name == down_tv_.name)
							fn(name, down_tv_);
						else
							fn(name, tv);
					});
			}
			int parse_model_config(ModelConfig &out,
			                       std::string *err = nullptr) const override
			{
				return base_.parse_model_config(out, err);
			}
			int resolve_tokenizer_source(TokenizerSource &tok,
			                             std::string *err = nullptr) const override
			{
				return base_.resolve_tokenizer_source(tok, err);
			}
			int materialize_tensor(const TensorView &tv, std::vector<uint8_t> &scratch,
			                       const uint8_t **out_ptr, size_t *out_nbytes,
			                       std::string *err = nullptr) const override
			{
				if (&tv == &gate_tv_ || &tv == &up_tv_ || &tv == &down_tv_)
					return -ENOTSUP;
				return base_.materialize_tensor(tv, scratch, out_ptr, out_nbytes,
				                                err);
			}
			int materialize_bundle(const TensorView &tv,
			                       std::vector<std::vector<uint8_t>> &plane_scratch,
			                       WeightBundle &out,
			                       std::string *err = nullptr) const override
			{
				if (&tv == &gate_tv_ || &tv == &up_tv_ || &tv == &down_tv_) {
					plane_scratch.clear();
					out = tv.bundle;
					out.materialized = true;
					return 0;
				}
				return base_.materialize_bundle(tv, plane_scratch, out, err);
			}

		private:
			static void make_exl3_exp(const char *name, uint32_t K, uint32_t R,
			                          uint32_t E, TensorView &tv,
			                          std::vector<uint8_t> &p0,
			                          std::vector<uint8_t> &p1,
			                          std::vector<uint8_t> &p2)
			{
				const Exl3Shape sh{8u, Exl3Codebook::Mcg, PlaneDtype::F16,
				                   PlaneDtype::F16};
				WeightBundle wb =
					exl3_test_bundle(sh, K, R, exl3_pad128(R), E, false);
				p0.assign(wb.planes[0].nbytes, 0u);
				p1.assign(wb.planes[1].nbytes, 0u);
				p2.assign(wb.planes[2].nbytes, 0u);
				wb.planes[0].data = p0.data();
				wb.planes[1].data = p1.data();
				wb.planes[2].data = p2.data();
				wb.materialized = true;
				tv.name = name;
				tv.format = WeightFormat::Exl3;
				tv.type = GgmlType::Unknown;
				tv.ndims = 3u;
				tv.dims[0] = K;
				tv.dims[1] = R;
				tv.dims[2] = E;
				tv.dims[3] = 1u;
				tv.bundle = wb;
			}
			const GgufFile &base_;
			TensorView gate_tv_{}, up_tv_{}, down_tv_{};
			std::vector<uint8_t> gate_p0_, gate_p1_, gate_p2_;
			std::vector<uint8_t> up_p0_, up_p1_, up_p2_;
			std::vector<uint8_t> down_p0_, down_p1_, down_p2_;
		};

		Exl3MoeOverlayStore l3_store(l3_gguf);
		reset_state();
		auto hip = create_hip_backend(mock_lib_path, elf_hsaco.path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(l3_store, l3_cfg, 0u, 1u, true, true) == 0);
		CHECK(hip->alloc_state_paged(KvPoolConfig{128u, 1u, 128u, KvCacheType::F16,
		                                          KvCacheType::F16}) == 0);
		auto *s = get_state();

		/* M=8 and M=16 (<= 32): use L3-pinned device-local atomic combine path */
		for (uint32_t m : {8u, 16u}) {
			std::vector<int32_t> toks(m, 3);
			s->launch_log_count = 0;
			CHECK(hip->embed_tokens(toks.data(), m) == 0);
			CHECK(hip->run_layer_range_slot(0u, 1u, 0u, 0u, m) == 0);
			const auto launches = host_launches(s);
			CHECK_EQ(count_kernel(launches, "moe_scatter_sorted_weights"), 1);
			CHECK_EQ(count_kernel(launches, "moe_grouped_down_exl3_wmma_acc_i32"), 1);
			CHECK_EQ(count_kernel(launches, "moe_combine_i32_to_f32"), 1);
			CHECK_EQ(count_kernel(launches, "moe_reset_ovf_count"), 1);
			CHECK_EQ(count_kernel(launches, "moe_ungroup_weighted_reduce"), 0);
		}

		/* M=64 (> 32): falls back to standard sorted_out + moe_ungroup_weighted_reduce */
		{
			std::vector<int32_t> toks(64u, 3);
			s->launch_log_count = 0;
			CHECK(hip->embed_tokens(toks.data(), 64u) == 0);
			CHECK(hip->run_layer_range_slot(0u, 1u, 0u, 0u, 64u) == 0);
			const auto launches = host_launches(s);
			CHECK_EQ(count_kernel(launches, "moe_scatter_sorted_weights"), 0);
			CHECK_EQ(count_kernel(launches, "moe_grouped_down_exl3_wmma_acc_i32"), 0);
			CHECK_EQ(count_kernel(launches, "moe_combine_i32_to_f32"), 0);
			CHECK_EQ(count_kernel(launches, "moe_reset_ovf_count"), 0);
			CHECK_EQ(count_kernel(launches, "moe_grouped_down_exl3_wmma"), 1);
			CHECK_EQ(count_kernel(launches, "moe_ungroup_weighted_reduce"), 1);
		}

		/*
		 * --fast-prefill reaches the handlers through HipBackend::set_fast_prefill: the INT8-activation grouped
		 * kernels run only from the backend's token threshold up (token rows, not routed rows); verify and
		 * batched-decode widths below it and the default (threshold 0) stay on the FP16 kernels.
		 */
		{
			std::vector<NodeView> launches;
			auto run_forward = [&](uint32_t m) {
				std::vector<int32_t> toks(m, 3);
				s->launch_log_count = 0;
				CHECK(hip->embed_tokens(toks.data(), m) == 0);
				CHECK(hip->run_layer_range_slot(0u, 1u, 0u, 0u, m) == 0);
				launches = host_launches(s);
			};
			auto expect_a8 = [&](bool a8) {
				CHECK_EQ(count_kernel(launches,
				                      "moe_grouped_gate_up_swiglu_exl3_wmma_a8"),
				         a8 ? 1 : 0);
				CHECK_EQ(count_kernel(launches,
				                      "moe_grouped_gate_up_swiglu_exl3_wmma"),
				         a8 ? 0 : 1);
				CHECK_EQ(count_kernel(launches, "moe_grouped_down_exl3_wmma_a8"),
				         a8 ? 1 : 0);
			};
			hip->set_fast_prefill(kFastPrefillMinTokens);
			for (uint32_t m : {kWmmaMinTokens, 16u, 17u, kFastPrefillMinTokens - 1u}) {
				run_forward(m);
				expect_a8(false);
				CHECK_EQ(count_kernel(launches, "moe_grouped_down_exl3_wmma") +
				                 count_kernel(launches,
				                              "moe_grouped_down_exl3_wmma_acc_i32"),
				         1);
			}
			run_forward(kFastPrefillMinTokens);
			expect_a8(true);
			CHECK_EQ(count_kernel(launches, "moe_grouped_down_exl3_wmma"), 0);
			/* A scheduler with a wide verify window raises the threshold: 64 rows stay FP16, 100 rows take INT8 */
			hip->set_fast_prefill(100u);
			run_forward(kFastPrefillMinTokens);
			expect_a8(false);
			CHECK_EQ(count_kernel(launches, "moe_grouped_down_exl3_wmma"), 1);
			run_forward(100u);
			expect_a8(true);
			CHECK_EQ(count_kernel(launches, "moe_grouped_down_exl3_wmma"), 0);
			hip->set_fast_prefill(0u);
			run_forward(100u);
			expect_a8(false);
			CHECK_EQ(count_kernel(launches, "moe_grouped_down_exl3_wmma"), 1);
		}

		/*
		 * Failure paths of the L3 slabs. The mock never runs a kernel, so the dirty-slab scenarios plant the partial
		 * sums a failed combine would leave behind. Every scenario runs on a fresh backend over a freshly reset mock.
		 */
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
		auto set_signature = reinterpret_cast<int (*)(const char *, const char *)>(
			dlsym(dl, "mock_hip_set_signature"));
		CHECK(set_signature != nullptr);
		/* moe_combine_i32_to_f32(acc, ovf_log, ovf_count, out, n_tokens, d_model) exposes the slab pointers */
		CHECK(set_signature("moe_combine_i32_to_f32", "ppppuu") == 0);

		const std::vector<int32_t> toks8(8u, 3);
		auto make_l3_backend = [&]() -> std::unique_ptr<ComputeBackend> {
			reset_state();
			auto b = create_hip_backend(mock_lib_path, elf_hsaco.path);
			if (b && (b->load_model(l3_store, l3_cfg, 0u, 1u, true, true) != 0 ||
			          b->alloc_state_paged(KvPoolConfig{128u, 1u, 64u, KvCacheType::F16,
			                                            KvCacheType::F16}) != 0))
				b.reset();
			return b;
		};

		/* Calibration: the first scratch growth allocates the sorted weights, the int32 accumulator, the 4 MiB
		 * overflow log and the overflow count back to back, and zeroes only the accumulator and the count. */
		int i_ovf = -1;
		{
			auto cal = make_l3_backend();
			CHECK(cal != nullptr);
			s->alloc_log_count = 0;
			s->memset_count = 0;
			CHECK(cal->embed_tokens(toks8.data(), 8u) == 0);
			for (int i = 0; i < s->alloc_log_count; i++) {
				if (s->alloc_log[i].bytes == 4194304u)
					i_ovf = i;
			}
			CHECK(i_ovf >= 3 && i_ovf + 1 < s->alloc_log_count);
			CHECK_EQ(s->alloc_log[i_ovf - 2].bytes,
			         128u * 2u * sizeof(float)); /* cap * top_k weights */
			CHECK_EQ(s->alloc_log[i_ovf - 1].bytes,
			         32u * 512u * sizeof(int32_t)); /* 32 tokens x d_model */
			CHECK_EQ(s->alloc_log[i_ovf + 1].bytes, sizeof(uint32_t));
			CHECK_EQ(s->memset_count, 2);
		}
		CHECK_EQ(s->active_allocs, 0);

		/* An allocation failure at every point around the slabs fails the scratch growth cleanly: the slab zeroing
		 * memsets are drained before any slab is freed, and nothing leaks. */
		for (int k = i_ovf - 3; k <= i_ovf + 3; k++) {
			{
				auto b = make_l3_backend();
				CHECK(b != nullptr);
				s->free_while_async_pending = 0;
				s->fail_malloc_after = k;
				const int rc = b->embed_tokens(toks8.data(), 8u);
				s->fail_malloc_after = -1;
				CHECK_EQ(rc, -ENOMEM);
				CHECK_EQ(s->free_while_async_pending, 0);
				CHECK(b->sync() == 0);
				CHECK_EQ(s->pending_async_ops, 0);
			}
			CHECK_EQ(s->active_allocs, 0);
		}

		/* A failed zeroing memset disables the optional slabs (none is freed while a memset on it is in flight) and
		 * grouped MoE keeps the sorted_out path. f = 0 fails the accumulator memset, f = 1 the count memset that
		 * follows the accumulator's. */
		for (int f : {0, 1}) {
			{
				auto b = make_l3_backend();
				CHECK(b != nullptr);
				s->free_while_async_pending = 0;
				s->fail_memset_after = f;
				CHECK(b->embed_tokens(toks8.data(), 8u) == 0);
				s->fail_memset_after = -1;
				CHECK_EQ(s->free_while_async_pending, 0);
				s->launch_log_count = 0;
				CHECK(b->run_layer_range_slot(0u, 1u, 0u, 0u, 8u) == 0);
				const auto launches = host_launches(s);
				CHECK_EQ(count_kernel(launches, "moe_scatter_sorted_weights"), 0);
				CHECK_EQ(count_kernel(launches,
				                      "moe_grouped_down_exl3_wmma_acc_i32"),
				         0);
				CHECK_EQ(count_kernel(launches, "moe_combine_i32_to_f32"), 0);
				CHECK_EQ(count_kernel(launches, "moe_grouped_down_exl3_wmma"), 1);
				CHECK_EQ(count_kernel(launches, "moe_ungroup_weighted_reduce"), 1);
				CHECK(b->sync() == 0);
			}
			CHECK_EQ(s->active_allocs, 0);
		}

		/* A combine or reset launch that fails after the down kernel accumulated leaves stale partial sums in the
		 * slabs. The next grouped MoE call zeroes the accumulator and the count before accumulating again; a clean
		 * call issues no such memsets. */
		{
			auto b = make_l3_backend();
			CHECK(b != nullptr);
			/* embed + one MoE layer of 8 tokens; the mock failures are armed for the layer only */
			auto run8 = [&](int fail_launch_at, int fail_memset_at) -> int {
				int rc = b->embed_tokens(toks8.data(), 8u);
				if (rc != 0)
					return rc;
				s->launch_log_count = 0;
				s->fail_launch_after = fail_launch_at;
				s->fail_memset_after = fail_memset_at;
				rc = b->run_layer_range_slot(0u, 1u, 0u, 0u, 8u);
				s->fail_launch_after = -1;
				s->fail_memset_after = -1;
				return rc;
			};

			CHECK(run8(-1, -1) ==
			      0); /* warm-up: later runs repeat the steady-state launch sequence */
			CHECK(run8(-1, -1) == 0);
			const auto ref = host_launches(s);
			int i_comb = -1;
			for (size_t i = 0u; i < ref.size(); i++) {
				if (ref[i].name == "moe_combine_i32_to_f32")
					i_comb = static_cast<int>(i);
			}
			CHECK(i_comb >= 0 && static_cast<size_t>(i_comb) + 1u < ref.size());
			CHECK_EQ_STR(ref[i_comb + 1].name, "moe_reset_ovf_count");
			CHECK_EQ(ref[i_comb].n_args, 6);
			auto *acc = reinterpret_cast<uint8_t *>(
				static_cast<uintptr_t>(ref[i_comb].a[0]));
			auto *cnt = reinterpret_cast<uint32_t *>(
				static_cast<uintptr_t>(ref[i_comb].a[2]));
			constexpr size_t kAccBytes = 32u * 512u * sizeof(int32_t);
			auto slabs_zero = [&]() -> bool {
				for (size_t i = 0u; i < kAccBytes; i++) {
					if (acc[i] != 0u)
						return false;
				}
				return *cnt == 0u;
			};
			auto plant_partial_sums = [&]() {
				std::memset(acc, 0x5A, kAccBytes);
				*cnt = 7u;
			};

			/* A clean call re-zeroes nothing: combine and reset leave the slabs clean on their own */
			int before = s->memset_count;
			CHECK(run8(-1, -1) == 0);
			const int clean_memsets = s->memset_count - before;
			CHECK_EQ(host_launches(s).size(), ref.size());
			CHECK(slabs_zero());

			/* The combine launch fails: the down kernel already accumulated */
			CHECK(run8(i_comb, -1) != 0);
			plant_partial_sums();
			before = s->memset_count;
			CHECK(run8(-1, -1) == 0);
			CHECK_EQ(s->memset_count - before,
			         clean_memsets + 2); /* accumulator and count, once */
			CHECK(slabs_zero());

			/* Recovered: the dirty flag is cleared, so the next call issues no recovery memsets */
			plant_partial_sums();
			before = s->memset_count;
			CHECK(run8(-1, -1) == 0);
			CHECK_EQ(s->memset_count - before, clean_memsets);
			CHECK(!slabs_zero());
			std::memset(acc, 0, kAccBytes);
			*cnt = 0u;

			/* The reset launch fails after a successful combine: the count is stale, and the call zeroes both */
			CHECK(run8(i_comb + 1, -1) != 0);
			plant_partial_sums();
			before = s->memset_count;
			CHECK(run8(-1, -1) == 0);
			CHECK_EQ(s->memset_count - before, clean_memsets + 2);
			CHECK(slabs_zero());

			/* A failing recovery memset fails the call instead of accumulating onto stale sums, and the slabs stay
			 * dirty until a later call zeroes them */
			CHECK(run8(i_comb, -1) != 0);
			plant_partial_sums();
			CHECK(run8(-1, 0) != 0);
			CHECK(!slabs_zero());
			before = s->memset_count;
			CHECK(run8(-1, -1) == 0);
			CHECK_EQ(s->memset_count - before, clean_memsets + 2);
			CHECK(slabs_zero());
		}
		CHECK_EQ(s->active_allocs, 0);
	}

	/* 21. Overlapped PrefillDecode primary worker failure propagates non-zero error (never as cancellation) */
	{
		reset_state();
		struct Unlink {
			std::string path;
			~Unlink()
			{
				::unlink(path.c_str());
			}
		} pd_model{cinder::test_synth::write_cycle_model(7712u, 8u, /*with_mtp=*/false,
		                                                 "hip_mock_pd_err")};
		EngineOptions o{};
		o.mode = ExecMode::PrefillDecode;
		o.model_path = pd_model.path;
		o.prefill_gpu = GpuChoice::Hip;
		o.decode_gpu = GpuChoice::Cpu;
		o.hip_lib_path = mock_lib_path;
		o.hsaco_path = elf_hsaco.path;
		o.context_len = 64u;
		o.prefill_chunk = 16u;
		o.max_batch_size = 4u;
		o.prefix_cache_slots = 0u;
		o.pd_min_prompt_tokens = 0u;
		o.force_staged = true;
		o.matmul_path = MatmulPath::Scalar;
		std::string err;
		DualGpuEngine eng;
		CHECK(eng.init(o, &err) == 0);
		std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8};
		RunStats st_fail{};
		get_state()->fail_launch_after =
			0; /* force primary prefill worker kernel failure */
		int rc_fail = eng.generate(prompt, 4u, st_fail, nullptr, &err);
		get_state()->fail_launch_after = -1;
		CHECK(rc_fail != 0);
		CHECK(!st_fail.cancelled);
		CHECK(!err.empty());

		/* Follow-up request succeeds cleanly once fault injection is cleared */
		RunStats st_ok{};
		err.clear();
		CHECK(eng.generate(prompt, 2u, st_ok, nullptr, &err) == 0);
		CHECK(!st_ok.cancelled && st_ok.generated_tokens == 2u);
	}

	/* 22. PrefillAccel auto-chunk ([0, K) headroom + post-load MoE clamp) & Hip+Hip shared budget */
	{
		reset_state();
		struct Unlink {
			std::string path;
			~Unlink()
			{
				::unlink(path.c_str());
			}
		} pa_model{cinder::test_synth::write_cycle_model(7713u, 8u, /*with_mtp=*/false,
		                                                 "hip_mock_pa_sizing")};

		/*
		 * 22a. Auto-chunk scales above 128 on PrefillAccel(Hip+Cpu) with K=1 (out of 2 layers)
		 * and post-load grouped-MoE clamp runs after primary_->load_model().
		 */
		EngineOptions o{};
		o.mode = ExecMode::PrefillAccel;
		o.model_path = pa_model.path;
		o.prefill_gpu = GpuChoice::Hip;
		o.decode_gpu = GpuChoice::Cpu;
		o.hip_lib_path = mock_lib_path;
		o.hsaco_path = elf_hsaco.path;
		o.context_len = 64u;
		o.prefill_chunk = kDefaultPrefillChunk;
		o.prefill_chunk_explicit = false;
		o.split_layer = 1u;
		o.max_batch_size = 2u;
		o.prefix_cache_slots = 0u;
		o.pd_min_prompt_tokens = 0u;
		o.force_staged = true;
		o.matmul_path = MatmulPath::Auto;
		o.hip_vram_budget_gb = 2.0f;
		std::string err;
		DualGpuEngine eng;
		CHECK(eng.init(o, &err) == 0);
		CHECK(eng.options().prefill_chunk > kDefaultPrefillChunk);
		/*
		 * 22b. Same-device Hip+Hip PrefillAccel rejects with a non-empty error when the decode
		 * side already exhausts the shared HIP VRAM budget (16M KV tokens * 64 B/tok = 1 GiB > 0.9 GB).
		 */
		EngineOptions tight = o;
		tight.decode_gpu = GpuChoice::Hip;
		tight.split_layer = 0u;
		tight.kv_pool_tokens = 16000000u;
		tight.hip_vram_budget_gb = 1.0f;
		err.clear();
		DualGpuEngine eng_tight;
		CHECK(eng_tight.init(tight, &err) == -ENOMEM);
		CHECK(!err.empty());
		CHECK(err.find("shared HIP VRAM budget") != std::string::npos);
	}

	/* 23. probe_hip_device_vram online/offline & upload_raw_dev_rc drain on failed H2D sync */
	{
		TempFile model_tf;
		write_minimal_qwen3_gguf(model_tf);
		GgufFile gguf;
		ModelConfig cfg;
		CHECK(gguf.open(model_tf.path) == 0);
		CHECK(gguf.parse_model_config(cfg) == 0);

		reset_state();
		uint64_t total_b = 123u;
		uint64_t free_b = 456u;
		CHECK(probe_hip_device_vram(mock_lib_path, total_b, free_b));
		CHECK_EQ(total_b, 0u);
		CHECK_EQ(free_b, 0u);

		constexpr uint64_t kTestVramBytes = 8ull * 1024ull * 1024ull * 1024ull;
		get_state()->total_vram_bytes = kTestVramBytes;
		CHECK(probe_hip_device_vram(mock_lib_path, total_b, free_b));
		CHECK_EQ(total_b, kTestVramBytes);

		get_state()->device_count = 0;
		CHECK(!probe_hip_device_vram(mock_lib_path, total_b, free_b));
		CHECK_EQ(total_b, 0u);
		CHECK_EQ(free_b, 0u);

		reset_state();
		auto hip = create_hip_backend(mock_lib_path, elf_hsaco.path);
		CHECK(hip != nullptr);
		mock_hip_state *st = get_state();
		CHECK(hip->sync() == 0); /* stream_dirty_ is false on entry */
		const int allocs_before = st->active_allocs;
		const int syncs_before = st->event_sync_count;
		st->free_while_async_pending = 0;
		st->fail_event_sync_after = 0; /* fail copy_h2d_chunked's sync once */
		CHECK(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) != 0);
		CHECK_EQ(st->event_sync_count, syncs_before + 2);
		CHECK_EQ(st->free_while_async_pending, 0);
		CHECK_EQ(st->pending_async_ops, 0);
		CHECK_EQ(st->active_allocs, allocs_before);
		hip.reset();
		CHECK_EQ(st->active_allocs, 0);
	}
}

} /* namespace cinder::hip_mock_test */
