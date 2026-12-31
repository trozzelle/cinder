/*
 * Cinder Stage 2b.3b: tests/test_engine_batch.cpp
 *
 * Offline multi-slot & continuous-batching parity tests across:
 *   - qwen3     (pure GQA FullAttention + RoPE)
 *   - qwen35    (hybrid Gated DeltaNet + gated FullAttention)
 *   - qwen35moe (hybrid GDN + FullAttention + routed top-K & shared MoE)
 *   - qwen4exp  (2-stream mHC + QSA sparse indexer + PLE + GDN + MoE)
 *   - Multi-slot expert-split MoE, chunked prefill on non-zero slots,
 *     StateSnapshot isolation (including QSA kpool + PLE), negative/contract
 *     validation, and ComputeBackend base-class defaults.
 */
#include "backend/common/backend.h"
#include "fit/cli_options.h"
#include "quant/ggml_dequant.h"
#include "formats/gguf.h"
#include "harness/mini_gguf.h"
#include "core/model_config.h"
#include "text/sampling.h"
#include "runtime/scheduler/scheduler.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace cinder;

namespace {

int g_fails = 0;

#define CHECK(cond, msg) do {                                             \
	if (!(cond)) {                                                    \
		std::fprintf(stderr, "[FAIL] %s:%d: %s\n",                \
			     __FILE__, __LINE__, (msg));                  \
		g_fails++;                                                \
		return;                                                   \
	}                                                                 \
} while (0)

template <typename Pred>
void step_batch_until(DualGpuEngine &eng, std::string &err, Pred &&pred,
                      uint32_t timeout_ms = 30000u)
{
	const auto deadline =
		std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
	while (!pred() && std::chrono::steady_clock::now() < deadline) {
		if (!eng.step_batch(&err))
			break;
	}
}

class ScopedTempFile {
public:
	explicit ScopedTempFile(std::string p) : path_(std::move(p)) {}
	~ScopedTempFile()
	{
		if (!path_.empty())
			unlink(path_.c_str());
	}
	ScopedTempFile(const ScopedTempFile &) = delete;
	ScopedTempFile &operator=(const ScopedTempFile &) = delete;
	const std::string &path() const { return path_; }

private:
	std::string path_;
};

class ScopedSharedBuf {
public:
	ScopedSharedBuf() = default;
	~ScopedSharedBuf()
	{
		if (buf_)
			(void)macrdna_metal_buf_destroy(buf_);
		if (mctx_)
			macrdna_metal_ctx_destroy(mctx_);
	}
	ScopedSharedBuf(const ScopedSharedBuf &) = delete;
	ScopedSharedBuf &operator=(const ScopedSharedBuf &) = delete;

	bool init(size_t min_bytes)
	{
		if (macrdna_metal_ctx_create(&mctx_) != 0 || !mctx_)
			return false;
		const size_t sz = ((std::max<size_t>(min_bytes, MACRDNA_METAL_PAGE_SIZE) +
				    MACRDNA_METAL_PAGE_SIZE - 1u) /
				   MACRDNA_METAL_PAGE_SIZE) * MACRDNA_METAL_PAGE_SIZE;
		void *raw = nullptr;
		if (posix_memalign(&raw, MACRDNA_METAL_PAGE_SIZE, sz) != 0 || !raw)
			return false;
		std::memset(raw, 0, sz);
		auto free_raw = [](void *, void *ptr, size_t) { std::free(ptr); };
		if (macrdna_metal_buf_wrap(mctx_, raw, 0u, sz, MACRDNA_METAL_FLAG_ALLOW_STAGED,
					  free_raw, nullptr, &buf_) != 0 || !buf_) {
			std::free(raw);
			return false;
		}
		size_ = sz;
		return true;
	}

	macrdna_metal_buf_t *buf() const { return buf_; }
	size_t size() const { return size_; }

private:
	macrdna_metal_ctx_t *mctx_ = nullptr;
	macrdna_metal_buf_t *buf_  = nullptr;
	size_t              size_ = 0u;
};

using cinder::test_synth::MiniGgufWriter;
using cinder::test_synth::nvec;
using cinder::test_synth::rvec;

std::vector<std::string> make_vocab(uint32_t V)
{
	std::vector<std::string> v(V);
	for (uint32_t i = 0; i < V; i++)
		v[i] = "t" + std::to_string(i);
	return v;
}

std::string write_tiny_model(ArchKind arch, uint32_t seed, uint32_t idx_topk_override = 2u,
                             uint32_t idx_kpool_override = 2u, bool with_mtp = false,
                             uint32_t conv_k_override = 4u, uint32_t head_dim_override = 16u,
                             GgmlType qtype = GgmlType::F32, uint32_t n_trunk_override = 2u,
                             uint32_t context_len_override = 128u)
{
	const uint32_t NH = 4u, NKV = 2u;
	const uint32_t HD = head_dim_override;
	const uint32_t D  = NH * HD;
	const uint32_t FF = D;
	const uint32_t V  = 48u;
	const uint32_t R  = HD;
	std::mt19937 rng(seed);
	MiniGgufWriter w;
	const float s = 1.0f / std::sqrt(static_cast<float>(D));

	std::string a = (arch == ArchKind::Qwen3)     ? "qwen3" :
			(arch == ArchKind::Qwen35)    ? "qwen35" :
			(arch == ArchKind::Qwen35Moe) ? "qwen35moe" : "qwen4exp";
	w.add_str("general.architecture", a);
	w.add_str("tokenizer.ggml.model", "gpt2");
	w.add_str_arr("tokenizer.ggml.tokens", make_vocab(V));
	w.add_u32("tokenizer.ggml.eos_token_id", 1u);

	const uint32_t n_trunk = std::max<uint32_t>(1u, n_trunk_override);
	const uint32_t n_mtp    = with_mtp ? 1u : 0u;
	const uint32_t n_layers = n_trunk + n_mtp;
	w.add_u32(a + ".block_count", n_layers);
	if (with_mtp)
		w.add_u32(a + ".nextn_predict_layers", n_mtp);
	w.add_u32(a + ".embedding_length", D);
	w.add_u32(a + ".attention.head_count", NH);
	w.add_u32(a + ".attention.head_count_kv", NKV);
	w.add_u32(a + ".attention.key_length", HD);
	w.add_u32(a + ".rope.dimension_count", (arch == ArchKind::Qwen3) ? R : (HD / 2u));
	w.add_u32(a + ".context_length", context_len_override);
	w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32(a + ".rope.freq_base", 10000.0f);

	const uint32_t conv_k = conv_k_override;
	const uint32_t ssm_kh = 2u;
	const uint32_t ssm_vh = (HD > 32u) ? 4u : 2u;
	const uint32_t ssm_kd = HD;
	const uint32_t ssm_vd = HD;
	const uint32_t ssm_in = ssm_vh * ssm_vd;
	const uint32_t ssm_qkv = 2u * ssm_kh * ssm_kd + ssm_in;
	const uint32_t NE = 4u, TOPK = 2u, DFF_E = 32u, DFF_S = 32u;

	const uint32_t hc_mult = 2u, hc_lr = 16u, hc_dim = D * hc_mult;
	const uint32_t idx_nh = 2u, idx_hd = 16u;
	const uint32_t idx_topk  = idx_topk_override;
	const uint32_t idx_kpool = idx_kpool_override;
	const uint32_t ple_ng = 3u, ple_hpg = 2u, ple_nh = 4u, ple_hd = 16u, ple_in = ple_nh * ple_hd;
	const uint32_t ple_ck = 4u, ple_rows = 128u;

	if (arch == ArchKind::Qwen3 || arch == ArchKind::Qwen35) {
		w.add_u32(a + ".feed_forward_length", FF);
	} else {
		w.add_u32(a + ".expert_count", NE);
		w.add_u32(a + ".expert_used_count", TOPK);
		w.add_u32(a + ".expert_feed_forward_length", DFF_E);
		w.add_u32(a + ".expert_shared_feed_forward_length", DFF_S);
	}

	if (arch != ArchKind::Qwen3) {
		w.add_u32(a + ".full_attention_interval", 2u);
		w.add_u32(a + ".ssm.conv_kernel", conv_k);
		w.add_u32(a + ".ssm.state_size", ssm_kd);
		w.add_u32(a + ".ssm.group_count", ssm_kh);
		w.add_u32(a + ".ssm.time_step_rank", ssm_vh);
		w.add_u32(a + ".ssm.inner_size", ssm_in);
	}

	if (arch == ArchKind::Qwen4Exp) {
		w.add_u32(a + ".hyper_connection.count", hc_mult);
		w.add_u32(a + ".hyper_connection.low_rank", hc_lr);
		w.add_u32(a + ".attention.indexer.head_count", idx_nh);
		w.add_u32(a + ".attention.indexer.key_length", idx_hd);
		w.add_u32(a + ".attention.indexer.top_k", idx_topk);
		w.add_u32_arr(a + ".attention.compress_ratios", {0u, idx_kpool});
		w.add_u32_arr(a + ".ple.layers", {0u});
		w.add_u32(a + ".ple.ngram_size", ple_ng);
		w.add_u32(a + ".ple.heads_per_ngram", ple_hpg);
		w.add_u32(a + ".ple.conv_kernel", ple_ck);
		w.add_u32(a + ".ple.eos_token_id", 1u);
		w.add_u32(a + ".ple.image_token_id", 2u);
		w.add_u32(a + ".embedding_length_per_layer_input", ple_hd);
		w.add_u64_arr(a + ".ple.layer_multipliers", {23703573157769ull, 20109073645365ull, 8052911324071ull});
		w.add_u64_arr(a + ".ple.head_offsets", {0ull, 31ull, 61ull, 91ull});
		w.add_u64_arr(a + ".ple.head_vocab_sizes", {31ull, 29ull, 29ull, 31ull});
	}

	w.add_matrix_quant("token_embd.weight", D, V, qtype, rvec(rng, D * V, 0.25f));
	if (arch == ArchKind::Qwen4Exp) {
		const float shc = 1.0f / std::sqrt(static_cast<float>(hc_dim));
		w.add_f32_tensor("output_hc_norm.weight", {hc_dim}, nvec(rng, hc_dim));
		w.add_f32_tensor("output_hc_down.weight", {hc_dim, hc_lr}, rvec(rng, hc_dim * hc_lr, shc));
		w.add_f32_tensor("output_hc_up.weight", {hc_lr, hc_dim}, rvec(rng, hc_lr * hc_dim, 0.15f));
		w.add_matrix_quant("output.weight", D, V, qtype, rvec(rng, D * V, s * 2.0f));
		w.add_f32_tensor("per_layer_token_embd.weight", {ple_hd, ple_rows}, rvec(rng, ple_hd * ple_rows, 0.25f));
	} else {
		w.add_f32_tensor("output_norm.weight", {D}, nvec(rng, D));
		w.add_matrix_quant("output.weight", D, V, qtype, rvec(rng, D * V, s * 2.0f));
	}

	for (uint32_t l = 0; l < n_layers; l++) {
		std::string p = "blk." + std::to_string(l) + ".";
		if (arch == ArchKind::Qwen4Exp) {
			const float shc = 1.0f / std::sqrt(static_cast<float>(hc_dim));
			w.add_f32_tensor(p + "hc_attn_norm.weight", {hc_dim}, nvec(rng, hc_dim));
			w.add_f32_tensor(p + "hc_attn_down.weight", {hc_dim, hc_lr}, rvec(rng, hc_dim * hc_lr, shc));
			w.add_f32_tensor(p + "hc_attn_up.weight", {hc_lr, hc_dim}, rvec(rng, hc_lr * hc_dim, 0.15f));
			w.add_f32_tensor(p + "hc_attn_inject.weight", {hc_dim, hc_mult}, rvec(rng, hc_dim * hc_mult, shc));
			w.add_f32_tensor(p + "hc_ffn_norm.weight", {hc_dim}, nvec(rng, hc_dim));
			w.add_f32_tensor(p + "hc_ffn_down.weight", {hc_dim, hc_lr}, rvec(rng, hc_dim * hc_lr, shc));
			w.add_f32_tensor(p + "hc_ffn_up.weight", {hc_lr, hc_dim}, rvec(rng, hc_lr * hc_dim, 0.15f));
			w.add_f32_tensor(p + "hc_ffn_inject.weight", {hc_dim, hc_mult}, rvec(rng, hc_dim * hc_mult, shc));
			if (l == 0u) {
				w.add_f32_tensor(p + "ple_key.weight", {ple_in, hc_dim}, rvec(rng, ple_in * hc_dim, s));
				w.add_f32_tensor(p + "ple_value.weight", {ple_in, D}, rvec(rng, ple_in * D, s));
				w.add_f32_tensor(p + "ple_norm_key.weight", {hc_dim}, nvec(rng, hc_dim));
				w.add_f32_tensor(p + "ple_norm_query.weight", {hc_dim}, nvec(rng, hc_dim));
				w.add_f32_tensor(p + "ple_norm_conv.weight", {hc_dim}, nvec(rng, hc_dim));
				w.add_f32_tensor(p + "ple_conv1d.weight", {ple_ck, hc_dim}, rvec(rng, ple_ck * hc_dim, 0.25f));
			}
		} else {
			w.add_f32_tensor(p + "attn_norm.weight", {D}, nvec(rng, D));
			w.add_f32_tensor(p + ((arch == ArchKind::Qwen3) ? "ffn_norm.weight" : "post_attention_norm.weight"),
					 {D}, nvec(rng, D));
		}

		bool is_lin = (arch != ArchKind::Qwen3) && (l == 0u);
		if (is_lin) {
			w.add_matrix_quant(p + "attn_qkv.weight", D, ssm_qkv, qtype, rvec(rng, D * ssm_qkv, s));
			w.add_matrix_quant(p + "attn_gate.weight", D, ssm_in, qtype, rvec(rng, D * ssm_in, s));
			w.add_f32_tensor(p + "ssm_alpha.weight", {D, ssm_vh}, rvec(rng, D * ssm_vh, s));
			w.add_f32_tensor(p + "ssm_beta.weight", {D, ssm_vh}, rvec(rng, D * ssm_vh, s));
			w.add_f32_tensor(p + "ssm_dt.bias", {ssm_vh}, rvec(rng, ssm_vh, 0.2f));
			std::vector<float> a_vals(ssm_vh);
			for (uint32_t i = 0u; i < ssm_vh; i++)
				a_vals[i] = -0.35f - 0.15f * static_cast<float>(i);
			w.add_f32_tensor(p + "ssm_a", {ssm_vh}, a_vals);
			w.add_f32_tensor(p + "ssm_conv1d.weight", {conv_k, ssm_qkv}, rvec(rng, conv_k * ssm_qkv, 0.25f));
			w.add_f32_tensor(p + "ssm_norm.weight", {ssm_vd}, nvec(rng, ssm_vd));
			w.add_matrix_quant(p + "ssm_out.weight", ssm_in, D, qtype, rvec(rng, ssm_in * D, s * 2.0f));
		} else {
			w.add_f32_tensor(p + "attn_q_norm.weight", {HD}, nvec(rng, HD));
			w.add_f32_tensor(p + "attn_k_norm.weight", {HD}, nvec(rng, HD));
			uint32_t q_out = (arch == ArchKind::Qwen3) ? (NH * HD) : (2u * NH * HD);
			w.add_matrix_quant(p + "attn_q.weight", D, q_out, qtype, rvec(rng, D * q_out, s));
			w.add_matrix_quant(p + "attn_k.weight", D, NKV * HD, qtype, rvec(rng, D * NKV * HD, s));
			w.add_matrix_quant(p + "attn_v.weight", D, NKV * HD, qtype, rvec(rng, D * NKV * HD, s));
			w.add_matrix_quant(p + "attn_output.weight", NH * HD, D, qtype, rvec(rng, NH * HD * D, s * 2.0f));
			if (arch == ArchKind::Qwen4Exp) {
				w.add_f32_tensor(p + "indexer.q_proj.weight", {D, idx_nh * idx_hd}, rvec(rng, D * idx_nh * idx_hd, s));
				w.add_f32_tensor(p + "indexer.k_proj.weight", {D, idx_hd}, rvec(rng, D * idx_hd, s));
				w.add_f32_tensor(p + "indexer.q_norm.weight", {idx_hd}, nvec(rng, idx_hd));
				w.add_f32_tensor(p + "indexer.k_norm.weight", {idx_hd}, nvec(rng, idx_hd));
			}
		}

		if (with_mtp && l == n_trunk) {
			w.add_f32_tensor(p + "nextn.eh_proj.weight", {2u * D, D}, rvec(rng, 2u * D * D, s));
			w.add_f32_tensor(p + "nextn.enorm.weight", {D}, nvec(rng, D));
			w.add_f32_tensor(p + "nextn.hnorm.weight", {D}, nvec(rng, D));
			w.add_f32_tensor(p + "nextn.shared_head_norm.weight", {D}, nvec(rng, D));
		}

		if (arch == ArchKind::Qwen3 || arch == ArchKind::Qwen35) {
			w.add_matrix_quant(p + "ffn_gate.weight", D, FF, qtype, rvec(rng, D * FF, s));
			w.add_matrix_quant(p + "ffn_up.weight", D, FF, qtype, rvec(rng, D * FF, s));
			w.add_matrix_quant(p + "ffn_down.weight", FF, D, qtype, rvec(rng, FF * D, s * 2.0f));
		} else {
			w.add_f32_tensor(p + "ffn_gate_inp.weight", {D, NE}, rvec(rng, D * NE, 0.25f));
			w.add_f32_tensor(p + "ffn_gate_exps.weight", {D, DFF_E, NE}, rvec(rng, D * DFF_E * NE, s));
			w.add_f32_tensor(p + "ffn_up_exps.weight", {D, DFF_E, NE}, rvec(rng, D * DFF_E * NE, s));
			w.add_f32_tensor(p + "ffn_down_exps.weight", {DFF_E, D, NE}, rvec(rng, DFF_E * D * NE, s * 2.0f));
			w.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {D}, rvec(rng, D, 0.2f));
			w.add_f32_tensor(p + "ffn_gate_shexp.weight", {D, DFF_S}, rvec(rng, D * DFF_S, s));
			w.add_f32_tensor(p + "ffn_up_shexp.weight", {D, DFF_S}, rvec(rng, D * DFF_S, s));
			w.add_f32_tensor(p + "ffn_down_shexp.weight", {DFF_S, D}, rvec(rng, DFF_S * D, s * 2.0f));
		}
	}

	std::string tmpl = "/tmp/cinder_batch_test_" + a + "_XXXXXX";
	std::vector<char> path_buf(tmpl.begin(), tmpl.end());
	path_buf.push_back('\0');
	int fd = ::mkstemp(path_buf.data());
	if (fd < 0)
		std::abort();
	::close(fd);
	std::string path(path_buf.data());
	if (!w.write(path)) {
		::unlink(path.c_str());
		std::abort();
	}
	return path;
}

int32_t argmax_row(const float *logits, uint32_t V)
{
	uint32_t best = 0u;
	bool finite_ok = (V > 0u) && std::isfinite(logits[0]);
	for (uint32_t i = 1u; i < V; i++) {
		if (!std::isfinite(logits[i]))
			finite_ok = false;
		if (logits[i] > logits[best])
			best = i;
	}
	if (!finite_ok) {
		std::fprintf(stderr, "[FAIL] argmax_row encountered non-finite logit!\n");
		g_fails++;
	}
	return static_cast<int32_t>(best);
}

bool compare_logits_finite(const float *a, const float *b, uint32_t V, float &max_err)
{
	for (uint32_t v = 0u; v < V; v++) {
		if (!std::isfinite(a[v]) || !std::isfinite(b[v]))
			return false;
		max_err = std::max(max_err, std::fabs(a[v] - b[v]));
	}
	return true;
}

/* Run single-slot reference sequence: prefill prompt, then greedy decode n_steps, returning final logits */
void run_single_ref(ComputeBackend &be,
		    const ModelConfig &cfg,
		    const std::vector<int32_t> &prompt,
		    uint32_t n_steps,
		    std::vector<int32_t> &gen_out,
		    std::vector<float> &last_logits)
{
	be.reset_state();
	const uint32_t V = cfg.vocab_size;
	last_logits.assign(V, 0.0f);
	gen_out.clear();

	CHECK(be.set_ple_tokens(prompt.data(), 0u, static_cast<uint32_t>(prompt.size())) == 0, "ref set_ple");
	CHECK(be.embed_tokens(prompt.data(), static_cast<uint32_t>(prompt.size())) == 0, "ref embed");
	CHECK(be.run_layer_range(0u, cfg.n_layers, 0u, static_cast<uint32_t>(prompt.size())) == 0, "ref prefill");
	CHECK(be.final_norm_and_lm_head(static_cast<uint32_t>(prompt.size()), true, last_logits.data()) == 0, "ref head");
	CHECK(be.sync() == 0, "ref sync");

	int32_t tok = argmax_row(last_logits.data(), V);
	gen_out.push_back(tok);
	uint32_t pos = static_cast<uint32_t>(prompt.size());
	for (uint32_t s = 1u; s < n_steps; s++) {
		CHECK(be.set_ple_tokens(&tok, pos, 1u) == 0, "ref dec ple");
		CHECK(be.embed_tokens(&tok, 1u) == 0, "ref dec embed");
		CHECK(be.run_layer_range(0u, cfg.n_layers, pos, 1u) == 0, "ref dec layers");
		CHECK(be.final_norm_and_lm_head(1u, true, last_logits.data()) == 0, "ref dec head");
		CHECK(be.sync() == 0, "ref dec sync");
		tok = argmax_row(last_logits.data(), V);
		gen_out.push_back(tok);
		pos++;
	}
}

void run_multislot_suite(const char *label,
			 ComputeBackend &ref_be,
			 ComputeBackend &batch_be,
			 const ModelConfig &cfg,
			 float tol)
{
	const uint32_t V = cfg.vocab_size;
	const std::vector<std::vector<int32_t>> prompts = {
		{3, 7, 11},
		{4, 9, 15, 22, 6},
		{8, 19},
		{5, 12, 17, 29},
		{10, 21, 33, 41}, /* re-admitted into slot 2 mid-run while {0,1,3} remain active */
	};
	/* Prompts 0,1,3 run 6 steps; prompt 2 runs 3 steps then is evicted; prompt 4 runs 5 steps */
	const uint32_t steps_per_req[5] = {6u, 6u, 3u, 6u, 5u};

	/* 1. Compute single-slot references for all 5 prompts */
	std::vector<std::vector<int32_t>> ref_gen(5);
	std::vector<std::vector<float>>   ref_logits(5);
	for (size_t i = 0; i < 5u; i++)
		run_single_ref(ref_be, cfg, prompts[i], steps_per_req[i], ref_gen[i], ref_logits[i]);

	/* 2. Prefill slots 0..3 with prompts 0..3 via run_layer_range_slot */
	batch_be.reset_state();
	std::vector<int32_t>  cur_tok(4, 0);
	std::vector<uint32_t> cur_pos(4, 0);
	std::vector<std::vector<int32_t>> got_gen(5);
	std::vector<std::vector<float>>   got_logits(5, std::vector<float>(V, 0.0f));
	std::vector<size_t>   slot_req = {0u, 1u, 2u, 3u};

	auto prefill_slot = [&](uint32_t s, size_t req_i) {
		batch_be.reset_slot(s);
		const auto &pr = prompts[req_i];
		const uint32_t n = static_cast<uint32_t>(pr.size());
		std::vector<float> lg(V, 0.0f);
		CHECK(batch_be.set_ple_tokens_slot(s, pr.data(), 0u, n) == 0, "slot ple");
		CHECK(batch_be.embed_tokens(pr.data(), n) == 0, "slot embed");
		CHECK(batch_be.run_layer_range_slot(0u, cfg.n_layers, s, 0u, n) == 0, "slot prefill");
		CHECK(batch_be.final_norm_and_lm_head(n, true, lg.data()) == 0, "slot head");
		CHECK(batch_be.sync() == 0, "slot sync");
		cur_tok[s] = argmax_row(lg.data(), V);
		cur_pos[s] = n;
		got_gen[req_i].push_back(cur_tok[s]);
		got_logits[req_i] = lg;
	};

	for (uint32_t s = 0u; s < 4u; s++)
		prefill_slot(s, s);

	/* 3. Batched decode with permuted/sparse slot orders and true mid-run eviction/re-admission */
	auto decode_active = [&](const std::vector<uint32_t> &active_slots) {
		const uint32_t B = static_cast<uint32_t>(active_slots.size());
		std::vector<int32_t>   toks(B);
		std::vector<BatchItem> items(B);
		for (uint32_t i = 0u; i < B; i++) {
			uint32_t s = active_slots[i];
			toks[i]  = cur_tok[s];
			items[i] = BatchItem{s, cur_pos[s]};
		}
		std::vector<float> logits(static_cast<size_t>(B) * V, 0.0f);
		CHECK(batch_be.set_ple_tokens_batched(items.data(), toks.data(), B) == 0, "batch ple");
		CHECK(batch_be.embed_tokens(toks.data(), B) == 0, "batch embed");
		CHECK(batch_be.run_layer_range_batched(0u, cfg.n_layers, items.data(), B) == 0, "batch layers");
		CHECK(batch_be.final_norm_and_lm_head(B, false, logits.data()) == 0, "batch head");
		CHECK(batch_be.sync() == 0, "batch sync");
		for (uint32_t i = 0u; i < B; i++) {
			uint32_t s = active_slots[i];
			size_t ri = slot_req[s];
			const float *row = logits.data() + static_cast<size_t>(i) * V;
			cur_tok[s] = argmax_row(row, V);
			cur_pos[s]++;
			got_gen[ri].push_back(cur_tok[s]);
			got_logits[ri].assign(row, row + V);
		}
	};

	/* Decode 2 steps across all 4 slots (identity then reversed order) -> prompt 2 completes 3 steps */
	decode_active({0u, 1u, 2u, 3u});
	decode_active({3u, 2u, 1u, 0u});

	/* Mid-run eviction of slot 2 while {0, 1, 3} remain mid-sequence */
	batch_be.reset_slot(2u);
	/* Sparse non-identity decode across {3, 1, 0} while slot 2 is evicted */
	decode_active({3u, 1u, 0u});

	/* Re-admit prompt 4 into slot 2 while {0, 1, 3} are still mid-sequence */
	slot_req[2] = 4u;
	prefill_slot(2u, 4u);

	/* Continue concurrent permuted batched decode with all 4 slots */
	decode_active({2u, 3u, 0u, 1u});
	decode_active({1u, 2u, 3u, 0u});

	/* Finish prompt 4's remaining 2 steps on slot 2 */
	decode_active({2u});
	decode_active({2u});

	float worst = 0.0f;
	for (size_t i = 0; i < 5u; i++) {
		CHECK(got_gen[i] == ref_gen[i], "batched greedy tokens diverged from single-slot ref");
		CHECK(compare_logits_finite(got_logits[i].data(), ref_logits[i].data(), V, worst),
		      "non-finite logit in batched parity check");
	}
	if (worst > tol) {
		std::fprintf(stderr, "[INFO] %s: max_err=%.6e (tol=%.3e)\n", label, worst, tol);
	}
	CHECK(worst <= tol, "batched logit error exceeded tolerance");
	std::printf("[PASS] %s (4-slot concurrent evict/readmit + permuted/sparse): max_err=%.3e\n",
		    label, worst);
}

void test_arch_cpu(ArchKind arch, const char *name)
{
	ScopedTempFile tmp(write_tiny_model(arch, 100u + static_cast<uint32_t>(arch)));
	GgufFile gguf;
	std::string err;
	CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
	ModelConfig cfg;
	CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

	auto ref = create_cpu_backend();
	auto bat = create_cpu_backend();
	CHECK(ref->max_slots() == 1u && bat->max_slots() == 1u, "max_slots pre-alloc must be 1");
	CHECK(ref->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
	      ref->alloc_state(64u) == 0, "cpu ref init");
	CHECK(bat->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
	      bat->alloc_state_slots(64u, 4u) == 0 && bat->max_slots() == 4u, "cpu batch init");

	run_multislot_suite(name, *ref, *bat, cfg, 0.0f);
}

void test_cpu_split_moe_batched(ArchKind arch, const char *name)
{
	ScopedTempFile tmp(write_tiny_model(arch, 300u + static_cast<uint32_t>(arch)));
	GgufFile gguf;
	std::string err;
	CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
	ModelConfig cfg;
	CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

	ScopedSharedBuf sh;
	CHECK(sh.init(65536u), "ScopedSharedBuf init");
	const size_t in_off    = 0u;
	const size_t route_off = 16384u;
	const size_t out_off   = 32768u;

	auto mono = create_cpu_backend();
	auto pri  = create_cpu_backend();
	auto sec  = create_cpu_backend();

	ExpertSlice pri_sl{};
	pri_sl.exp_start = 0u;
	pri_sl.exp_end   = 2u;
	ExpertSlice sec_sl{};
	sec_sl.exp_start    = 2u;
	sec_sl.exp_end      = cfg.n_experts;
	sec_sl.experts_only = true;

	CHECK(mono->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
	      mono->alloc_state_slots(64u, 3u) == 0, "mono init");
	CHECK(pri->load_model(gguf, cfg, 0u, cfg.n_layers, true, true, pri_sl) == 0 &&
	      pri->alloc_state_slots(64u, 3u) == 0, "pri init");
	CHECK(sec->load_model(gguf, cfg, 0u, cfg.n_layers, false, false, sec_sl) == 0 &&
	      sec->alloc_state(64u) == 0, "sec init");

	const std::vector<int32_t> p0 = {3, 11, 21};
	const std::vector<int32_t> p1 = {5, 14, 27, 9};
	const uint32_t V = cfg.vocab_size;

	uint32_t remote_hits_slot = 0u;
	auto run_split_slot = [&](uint32_t s, const std::vector<int32_t> &toks, uint32_t pos) {
		const uint32_t n = static_cast<uint32_t>(toks.size());
		CHECK(pri->set_ple_tokens_slot(s, toks.data(), pos, n) == 0, "split slot ple");
		CHECK(pri->embed_tokens(toks.data(), n) == 0, "split slot embed");
		for (uint32_t l = 0u; l < cfg.n_layers; l++) {
			uint32_t rem = 0u;
			CHECK(pri->run_layer_split_moe_begin_slot(
				      l, s, pos, n, sec_sl.exp_start, sec_sl.exp_end,
				      sh.buf(), in_off, route_off, true, &rem) == 0,
			      "split begin slot");
			if (rem > 0u) {
				remote_hits_slot += rem;
				CHECK(sec->run_moe_experts_from_shared(
					      l, n, sh.buf(), in_off, route_off, out_off, true) == 0,
				      "sec remote slot");
			}
			CHECK(pri->run_layer_split_moe_local(l, n) == 0, "split local slot");
			CHECK(pri->run_layer_split_moe_finish(l, n, sh.buf(), out_off, rem > 0u, true) == 0,
			      "split finish slot");
		}
	};

	/* Prefill slots 0 & 2 on both mono and split-MoE */
	CHECK(mono->set_ple_tokens_slot(0u, p0.data(), 0u, static_cast<uint32_t>(p0.size())) == 0 &&
	      mono->embed_tokens(p0.data(), static_cast<uint32_t>(p0.size())) == 0 &&
	      mono->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, static_cast<uint32_t>(p0.size())) == 0,
	      "mono prefill 0");
	CHECK(mono->set_ple_tokens_slot(2u, p1.data(), 0u, static_cast<uint32_t>(p1.size())) == 0 &&
	      mono->embed_tokens(p1.data(), static_cast<uint32_t>(p1.size())) == 0 &&
	      mono->run_layer_range_slot(0u, cfg.n_layers, 2u, 0u, static_cast<uint32_t>(p1.size())) == 0,
	      "mono prefill 2");
	run_split_slot(0u, p0, 0u);
	run_split_slot(2u, p1, 0u);

	/* Batched decode in non-identity order {2, 0} */
	const int32_t dec_toks[2] = {17, 25};
	const BatchItem dec_items[2] = {{2u, static_cast<uint32_t>(p1.size())},
					{0u, static_cast<uint32_t>(p0.size())}};
	std::vector<float> mono_lg(2u * V, 0.0f);
	std::vector<float> split_lg(2u * V, 0.0f);

	CHECK(mono->set_ple_tokens_batched(dec_items, dec_toks, 2u) == 0 &&
	      mono->embed_tokens(dec_toks, 2u) == 0 &&
	      mono->run_layer_range_batched(0u, cfg.n_layers, dec_items, 2u) == 0 &&
	      mono->final_norm_and_lm_head(2u, false, mono_lg.data()) == 0, "mono batched dec");

	uint32_t remote_hits_batched = 0u;
	CHECK(pri->set_ple_tokens_batched(dec_items, dec_toks, 2u) == 0 &&
	      pri->embed_tokens(dec_toks, 2u) == 0, "split batched embed");
	for (uint32_t l = 0u; l < cfg.n_layers; l++) {
		uint32_t rem = 0u;
		CHECK(pri->run_layer_split_moe_begin_batched(
			      l, dec_items, 2u, sec_sl.exp_start, sec_sl.exp_end,
			      sh.buf(), in_off, route_off, true, &rem) == 0,
		      "split begin batched");
		if (rem > 0u) {
			remote_hits_batched += rem;
			CHECK(sec->run_moe_experts_from_shared(
				      l, 2u, sh.buf(), in_off, route_off, out_off, true) == 0,
			      "sec remote batched");
		}
		CHECK(pri->run_layer_split_moe_local(l, 2u) == 0, "split local batched");
		CHECK(pri->run_layer_split_moe_finish(l, 2u, sh.buf(), out_off, rem > 0u, true) == 0,
		      "split finish batched");
	}
	CHECK(remote_hits_slot > 0u && remote_hits_batched > 0u,
	      "split MoE test must exercise remote expert execution path (rem > 0)");
	CHECK(pri->run_layer_split_moe_finish(cfg.n_layers - 1u, 2u, sh.buf(), out_off, false, true) == -EINVAL,
	      "duplicate split_finish after completion must fail (state disarmed)");
	CHECK(pri->final_norm_and_lm_head(2u, false, split_lg.data()) == 0, "split batched head");

	float worst = 0.0f;
	CHECK(compare_logits_finite(mono_lg.data(), split_lg.data(), 2u * V, worst),
	      "non-finite logit in split MoE batched test");
	CHECK(worst < 1e-5f, "split MoE batched parity diverged from monolithic");

	/* Negative tests: arming then failing with bad shared offset/alignment must disarm split state */
	uint32_t rem = 99u;
	CHECK(pri->run_layer_split_moe_begin_batched(
		      0u, nullptr, 0u, sec_sl.exp_start, sec_sl.exp_end,
		      sh.buf(), in_off, route_off, true, &rem) == 0 && rem == 0u,
	      "split begin batched n_items==0 must be no-op and zero out_remote_active");

	/* First arm layer 0 cleanly, then fail on unaligned wire_f32 in_offset */
	const BatchItem arm_item[1] = {{0u, static_cast<uint32_t>(p0.size()) + 1u}};
	const int32_t arm_tok[1] = {7};
	CHECK(pri->set_ple_tokens_batched(arm_item, arm_tok, 1u) == 0 &&
	      pri->embed_tokens(arm_tok, 1u) == 0, "arm embed");
	CHECK(pri->run_layer_split_moe_begin_batched(
		      0u, arm_item, 1u, sec_sl.exp_start, sec_sl.exp_end,
		      sh.buf(), in_off, route_off, true, &rem) == 0, "arm layer 0");
	CHECK(pri->run_layer_split_moe_local(0u, 1u) == 0, "arm local layer 0");
	CHECK(pri->run_layer_split_moe_finish(0u, 1u, sh.buf(), out_off + 2u, true, true) == -EINVAL,
	      "unaligned wire_f32 out_offset must fail with -EINVAL");
	CHECK(pri->run_layer_split_moe_finish(0u, 1u, sh.buf(), out_off + 1u, true, false) == -EINVAL,
	      "unaligned f16 out_offset must fail with -EINVAL");

	/* Now trigger failure with unaligned in_offset (2u with wire_f32=true) */
	rem = 77u;
	CHECK(pri->run_layer_split_moe_begin_batched(
		      0u, arm_item, 1u, sec_sl.exp_start, sec_sl.exp_end,
		      sh.buf(), 2u, route_off, true, &rem) == -EINVAL && rem == 0u,
	      "unaligned wire_f32 in_offset must fail with -EINVAL and zero out_remote_active");
	CHECK(pri->run_layer_split_moe_local(0u, 1u) == -EINVAL,
	      "split_local must reject after failed split_begin (no stale armed state)");
	CHECK(pri->run_layer_split_moe_finish(0u, 1u, sh.buf(), out_off, false, true) == -EINVAL,
	      "split_finish must reject after failed split_begin (no stale armed state)");

	/* OOB shared offset & duplicate slot_id in split_moe_begin_batched */
	CHECK(pri->run_layer_split_moe_begin_slot(
		      0u, 0u, 0u, 1u, sec_sl.exp_start, sec_sl.exp_end,
		      sh.buf(), sh.size() - 4u, route_off, true, &rem) == -EINVAL,
	      "oob shared in_offset must fail");
	const BatchItem dup_items[2] = {{0u, 0u}, {0u, 1u}};
	CHECK(pri->run_layer_split_moe_begin_batched(
		      0u, dup_items, 2u, sec_sl.exp_start, sec_sl.exp_end,
		      sh.buf(), in_off, route_off, true, &rem) == -EINVAL,
	      "duplicate slot_id in split_moe_begin_batched must fail");

	std::printf("[PASS] cpu_split_moe_batched (%s): max_err=%.3e\n", name, worst);
}

void test_cpu_qwen4exp_snapshot_and_chunked_prefill()
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen4Exp, 555u));
	GgufFile gguf;
	std::string err;
	CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
	ModelConfig cfg;
	CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

	const uint32_t V = cfg.vocab_size;
	auto be = create_cpu_backend();
	CHECK(be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0, "q4e init load");

	/* Pre-alloc checks on PLE model: set_ple_tokens_{slot,batched} must reject before alloc_state* */
	const int32_t pre_tok[1] = {3};
	const BatchItem pre_item[1] = {{0u, 0u}};
	CHECK(be->set_ple_tokens_slot(0u, pre_tok, 0u, 1u) == -EINVAL,
	      "PLE set_ple_tokens_slot before alloc_state must fail");
	CHECK(be->set_ple_tokens_batched(pre_item, pre_tok, 1u) == -EINVAL,
	      "PLE set_ple_tokens_batched before alloc_state must fail");

	CHECK(be->alloc_state_slots(64u, 3u) == 0 && be->max_slots() == 3u, "q4e init alloc");

	/* pos = UINT32_MAX overflow guard on set_ple_tokens_slot */
	CHECK(be->set_ple_tokens_slot(0u, pre_tok, UINT32_MAX, 1u) == -EINVAL,
	      "set_ple_tokens_slot pos=UINT32_MAX overflow must fail");

	/* 1. Multi-slot StateSnapshot isolation on Qwen4Exp (QSA kpool rebuild + PLE conv/history) */
	const std::vector<int32_t> p0 = {3, 7, 11, 15, 19};         /* len 5 > idx_topk(2) -> QSA active */
	const std::vector<int32_t> p1 = {4, 8, 12, 16, 20, 24};     /* len 6 neighbor slot */

	CHECK(be->set_ple_tokens_slot(0u, p0.data(), 0u, static_cast<uint32_t>(p0.size())) == 0 &&
	      be->embed_tokens(p0.data(), static_cast<uint32_t>(p0.size())) == 0 &&
	      be->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, static_cast<uint32_t>(p0.size())) == 0,
	      "q4e prefill slot 0");
	StateSnapshot snap0;
	CHECK(be->capture_state_snapshot_slot(0u, static_cast<uint32_t>(p0.size()), 0u, snap0) == 0 &&
	      !snap0.empty(), "q4e capture slot 0");

	CHECK(be->set_ple_tokens_slot(1u, p1.data(), 0u, static_cast<uint32_t>(p1.size())) == 0 &&
	      be->embed_tokens(p1.data(), static_cast<uint32_t>(p1.size())) == 0 &&
	      be->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, static_cast<uint32_t>(p1.size())) == 0,
	      "q4e prefill slot 1");

	/* Restore snap0 into slot 2; verify QSA idx_k_pool + PLE history/conv match slot 0 & isolate slot 1 */
	CHECK(be->restore_state_snapshot_slot(2u, snap0) == 0, "q4e restore into slot 2");

	/* Truncated snapshot restore into slot 1 MUST return -EINVAL and NOT corrupt slot 1! */
	StateSnapshot trunc_snap = snap0;
	trunc_snap.payload.resize(trunc_snap.payload.size() - 4u);
	CHECK(be->restore_state_snapshot_slot(1u, trunc_snap) == -EINVAL,
	      "truncated snapshot must fail with -EINVAL");

	/* Partially invalid set_ple_tokens_batched (item 0 valid slot 1 at in-window pos, item 1 OOB pos) must NOT mutate slot 1 */
	const BatchItem bad_ple_items[2] = {{1u, static_cast<uint32_t>(p1.size()) - 1u}, {1u, 64u}};
	const int32_t   bad_ple_toks[2]  = {42, 43};
	CHECK(be->set_ple_tokens_batched(bad_ple_items, bad_ple_toks, 2u) == -EINVAL,
	      "partial-invalid set_ple_tokens_batched must reject before mutating slot 1");

	/* Decode 2 batched steps across {2, 1, 0} */
	float diff_02 = 0.0f;
	float diff_1  = 0.0f;
	auto ref1 = create_cpu_backend();
	CHECK(ref1->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
	      ref1->alloc_state(64u) == 0, "q4e ref1 init");
	CHECK(ref1->set_ple_tokens(p1.data(), 0u, static_cast<uint32_t>(p1.size())) == 0 &&
	      ref1->embed_tokens(p1.data(), static_cast<uint32_t>(p1.size())) == 0 &&
	      ref1->run_layer_range(0u, cfg.n_layers, 0u, static_cast<uint32_t>(p1.size())) == 0,
	      "q4e ref1 prefill");

	const int32_t step_toks[2][3] = {{29, 31, 29}, {35, 37, 35}};
	for (uint32_t st = 0u; st < 2u; st++) {
		const BatchItem items[3] = {
			{2u, static_cast<uint32_t>(p0.size()) + st},
			{1u, static_cast<uint32_t>(p1.size()) + st},
			{0u, static_cast<uint32_t>(p0.size()) + st},
		};
		std::vector<float> lg(3u * V, 0.0f);
		CHECK(be->set_ple_tokens_batched(items, step_toks[st], 3u) == 0 &&
		      be->embed_tokens(step_toks[st], 3u) == 0 &&
		      be->run_layer_range_batched(0u, cfg.n_layers, items, 3u) == 0 &&
		      be->final_norm_and_lm_head(3u, false, lg.data()) == 0, "q4e dec 2/1/0");

		CHECK(compare_logits_finite(lg.data(), lg.data() + 2u * V, V, diff_02),
		      "non-finite logit in q4e snap slot 0 vs 2");

		std::vector<float> ref_lg(V, 0.0f);
		const int32_t t1 = step_toks[st][1];
		CHECK(ref1->set_ple_tokens(&t1, static_cast<uint32_t>(p1.size()) + st, 1u) == 0 &&
		      ref1->embed_tokens(&t1, 1u) == 0 &&
		      ref1->run_layer_range(0u, cfg.n_layers, static_cast<uint32_t>(p1.size()) + st, 1u) == 0 &&
		      ref1->final_norm_and_lm_head(1u, true, ref_lg.data()) == 0, "q4e ref1 dec");
		CHECK(compare_logits_finite(lg.data() + V, ref_lg.data(), V, diff_1),
		      "non-finite logit in q4e slot 1 vs ref");
	}
	CHECK(diff_02 < 1e-6f, "q4e slot 2 restored from snap0 must match slot 0");
	CHECK(diff_1 < 1e-6f, "q4e slot 1 must remain intact after failed trunc restore & bad PLE");

	/* 2. Chunked prefill (pos > 0, n_tokens > 1) on non-zero slot 2 */
	const std::vector<int32_t> long_p = {6, 13, 22, 31, 4, 18, 27, 40};
	be->reset_slot(2u);
	const uint32_t chunks[3][2] = {{0u, 3u}, {3u, 3u}, {6u, 2u}};
	std::vector<float> chunk_lg(V, 0.0f);
	for (uint32_t c = 0u; c < 3u; c++) {
		const uint32_t pos = chunks[c][0];
		const uint32_t len = chunks[c][1];
		CHECK(be->set_ple_tokens_slot(2u, long_p.data() + pos, pos, len) == 0 &&
		      be->embed_tokens(long_p.data() + pos, len) == 0 &&
		      be->run_layer_range_slot(0u, cfg.n_layers, 2u, pos, len) == 0,
		      "chunked prefill slot 2");
		if (c == 2u)
			CHECK(be->final_norm_and_lm_head(len, true, chunk_lg.data()) == 0, "chunked head");
	}

	auto ref2 = create_cpu_backend();
	CHECK(ref2->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
	      ref2->alloc_state(64u) == 0, "q4e ref2 init");
	std::vector<float> ref2_lg(V, 0.0f);
	CHECK(ref2->set_ple_tokens(long_p.data(), 0u, static_cast<uint32_t>(long_p.size())) == 0 &&
	      ref2->embed_tokens(long_p.data(), static_cast<uint32_t>(long_p.size())) == 0 &&
	      ref2->run_layer_range(0u, cfg.n_layers, 0u, static_cast<uint32_t>(long_p.size())) == 0 &&
	      ref2->final_norm_and_lm_head(static_cast<uint32_t>(long_p.size()), true, ref2_lg.data()) == 0,
	      "q4e ref2 full prefill");

	float chunk_err = 0.0f;
	CHECK(compare_logits_finite(chunk_lg.data(), ref2_lg.data(), V, chunk_err),
	      "non-finite logit in chunked prefill");
	CHECK(chunk_err < 1e-5f, "chunked prefill on non-zero slot diverged from full prefill");

	std::printf("[PASS] cpu_qwen4exp_snapshot_and_chunked_prefill: diff_02=%.3e diff_1=%.3e chunk_err=%.3e\n",
		    diff_02, diff_1, chunk_err);
}

void test_cpu_negative_and_recurrent_history_isolation()
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen35, 999u));
	GgufFile gguf;
	std::string err;
	CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
	ModelConfig cfg;
	CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

	auto be = create_cpu_backend();
	CHECK(be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0, "load");

	/* Pre-alloc export/import must return -EINVAL without dereferencing empty slot_states_ */
	ScopedSharedBuf sh;
	CHECK(sh.init(65536u), "neg shared init");
	CHECK(be->export_layer_state(0u, 0u, 1u, sh.buf(), 0u) == -EINVAL,
	      "export_layer_state before alloc_state must fail");
	CHECK(be->import_layer_state(0u, 0u, 1u, sh.buf(), 0u) == -EINVAL,
	      "import_layer_state before alloc_state must fail");

	/* Bounds & contract checks */
	CHECK(be->alloc_state_slots(0u, 1u) == -EINVAL, "max_seq_len==0 must fail");
	CHECK(be->alloc_state_slots(64u, 0u) == -EINVAL, "0 slots must fail");
	CHECK(be->alloc_state_slots(64u, kMaxBatchSlots + 1u) == -EINVAL, ">max slots must fail");
	CHECK(be->alloc_state_slots(64u, 3u) == 0 && be->max_slots() == 3u, "3 slots alloc");

	/* Unsigned 32-bit pos + n_tokens overflow checks (UINT32_MAX + 1 wraps to 0) */
	const int32_t ovf_tok[1] = {3};
	CHECK(be->embed_tokens(ovf_tok, 1u) == 0, "embed 1 for overflow checks");
	CHECK(be->run_layer_range_slot(0u, cfg.n_layers, 0u, UINT32_MAX, 1u) == -EINVAL,
	      "run_layer_range_slot pos=UINT32_MAX overflow must fail");
	uint32_t ovf_rem = 5u;
	CHECK(be->run_layer_split_moe_begin_slot(
		      0u, 0u, UINT32_MAX, 1u, 0u, 0u, sh.buf(), 0u, 4096u, true, &ovf_rem) == -EINVAL &&
	      ovf_rem == 0u,
	      "run_layer_split_moe_begin_slot pos=UINT32_MAX overflow must fail");
	CHECK(be->export_layer_state(1u, UINT32_MAX, 1u, sh.buf(), 0u) == -EINVAL,
	      "export_layer_state pos=UINT32_MAX overflow must fail");
	CHECK(be->import_layer_state(1u, UINT32_MAX, 1u, sh.buf(), 0u) == -EINVAL,
	      "import_layer_state pos=UINT32_MAX overflow must fail");

	/* Dense-layer (!lw.is_moe) split-MoE alignment with Metal/HIP: returns 0, remote_active==0, matches monolithic */
	{
		auto ref_dense = create_cpu_backend();
		CHECK(ref_dense->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      ref_dense->alloc_state_slots(64u, 2u) == 0, "dense ref init");
		be->reset_state();
		const std::vector<int32_t> dp0 = {3, 7, 11};
		const std::vector<int32_t> dp1 = {5, 9};
		CHECK(ref_dense->embed_tokens(dp0.data(), 3u) == 0 &&
		      ref_dense->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 3u) == 0 &&
		      ref_dense->embed_tokens(dp1.data(), 2u) == 0 &&
		      ref_dense->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 2u) == 0,
		      "dense ref prefill");

		auto run_dense_split_slot = [&](uint32_t sid, const std::vector<int32_t> &toks) {
			const uint32_t n = static_cast<uint32_t>(toks.size());
			CHECK(be->embed_tokens(toks.data(), n) == 0, "dense split embed");
			for (uint32_t l = 0u; l < cfg.n_layers; l++) {
				uint32_t rem = 9u;
				CHECK(be->run_layer_split_moe_begin_slot(
					      l, sid, 0u, n, 0u, 0u, sh.buf(), 0u, 8192u, true, &rem) == 0 &&
				      rem == 0u, "dense split begin slot must return 0 with rem==0");
				CHECK(be->run_layer_split_moe_local(l, n) == 0, "dense split local slot");
				CHECK(be->run_layer_split_moe_finish(l, n, sh.buf(), 16384u, false, true) == 0,
				      "dense split finish slot");
			}
		};
		run_dense_split_slot(0u, dp0);
		run_dense_split_slot(1u, dp1);

		const BatchItem d_items[2] = {{1u, 2u}, {0u, 3u}};
		const int32_t   d_toks[2]  = {14, 18};
		std::vector<float> ref_lg(2u * cfg.vocab_size, 0.0f);
		std::vector<float> spl_lg(2u * cfg.vocab_size, 0.0f);
		CHECK(ref_dense->embed_tokens(d_toks, 2u) == 0 &&
		      ref_dense->run_layer_range_batched(0u, cfg.n_layers, d_items, 2u) == 0 &&
		      ref_dense->final_norm_and_lm_head(2u, false, ref_lg.data()) == 0,
		      "dense ref batched");

		CHECK(be->embed_tokens(d_toks, 2u) == 0, "dense split batched embed");
		for (uint32_t l = 0u; l < cfg.n_layers; l++) {
			uint32_t rem = 9u;
			CHECK(be->run_layer_split_moe_begin_batched(
				      l, d_items, 2u, 0u, 0u, sh.buf(), 0u, 8192u, true, &rem) == 0 &&
			      rem == 0u, "dense split begin batched must return 0 with rem==0");
			CHECK(be->run_layer_split_moe_local(l, 2u) == 0, "dense split local batched");
			CHECK(be->run_layer_split_moe_finish(l, 2u, sh.buf(), 16384u, false, true) == 0,
			      "dense split finish batched");
		}
		CHECK(be->final_norm_and_lm_head(2u, false, spl_lg.data()) == 0, "dense split head");

		float dense_err = 0.0f;
		CHECK(compare_logits_finite(ref_lg.data(), spl_lg.data(), 2u * cfg.vocab_size, dense_err),
		      "non-finite logit in dense split-MoE parity");
		CHECK(dense_err < 1e-6f, "dense split-MoE diverged from monolithic");
		be->reset_state();
	}

	/* n_items == 0 no-op checks */
	CHECK(be->set_ple_tokens_batched(nullptr, nullptr, 0u) == 0, "set_ple batched n==0 no-op");
	CHECK(be->run_layer_range_batched(0u, cfg.n_layers, nullptr, 0u) == 0, "run_layer batched n==0 no-op");

	/* Null pointer rejection even on non-PLE models */
	const BatchItem one_item[1] = {{0u, 0u}};
	const int32_t   one_tok[1]  = {3};
	CHECK(be->set_ple_tokens_batched(nullptr, one_tok, 1u) == -EINVAL, "null items must fail");
	CHECK(be->set_ple_tokens_batched(one_item, nullptr, 1u) == -EINVAL, "null token_ids must fail");
	CHECK(be->run_layer_range_batched(0u, cfg.n_layers, nullptr, 1u) == -EINVAL, "null items run_layer must fail");

	/* Duplicate slot_id, n_items > max_slots, OOB slot_id, OOB pos */
	const int32_t four_toks[4] = {3, 4, 5, 6};
	CHECK(be->embed_tokens(four_toks, 4u) == 0, "embed 4");
	const BatchItem dup_items[2] = {{1u, 0u}, {1u, 1u}};
	CHECK(be->run_layer_range_batched(0u, cfg.n_layers, dup_items, 2u) == -EINVAL,
	      "duplicate slot_id must fail with -EINVAL");
	const BatchItem too_many[4] = {{0u, 0u}, {1u, 0u}, {2u, 0u}, {0u, 1u}};
	CHECK(be->run_layer_range_batched(0u, cfg.n_layers, too_many, 4u) == -EINVAL,
	      "n_items > max_slots must fail with -EINVAL");
	const BatchItem oob_slot[1] = {{3u, 0u}};
	CHECK(be->run_layer_range_batched(0u, cfg.n_layers, oob_slot, 1u) == -EINVAL,
	      "oob slot_id must fail");
	const BatchItem oob_pos[1] = {{0u, 64u}};
	CHECK(be->run_layer_range_batched(0u, cfg.n_layers, oob_pos, 1u) == -EINVAL,
	      "oob pos >= max_seq_len must fail");
	CHECK(be->run_layer_range_slot(0u, cfg.n_layers, 3u, 0u, 1u) == -EINVAL,
	      "oob slot_id in run_layer_range_slot must fail");

	/* OOB reset_slot is a silent no-op and does not perturb existing slots */
	be->reset_slot(99u);

	/* Speculative recurrent history ring must stay isolated from non-zero slots & batched decode */
	CHECK(be->set_recurrent_history_mode(true, 4u) == 0, "enable recurrent history");
	const std::vector<int32_t> p0 = {3, 7, 11};
	const std::vector<int32_t> p1 = {5, 13, 19};
	CHECK(be->embed_tokens(p0.data(), 3u) == 0 &&
	      be->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 3u) == 0, "slot 0 verify step");
	/* Now run non-zero slot 1 AND batched decode on slot 1 — must NOT touch slot-0 history ring */
	CHECK(be->embed_tokens(p1.data(), 3u) == 0 &&
	      be->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 3u) == 0, "slot 1 prefill");
	const BatchItem b1[1] = {{1u, 3u}};
	const int32_t t1 = 23;
	CHECK(be->embed_tokens(&t1, 1u) == 0 &&
	      be->run_layer_range_batched(0u, cfg.n_layers, b1, 1u) == 0, "batched slot 1");
	/* Commit slot-0 history index 1 (state after tokens {3, 7}) and verify against clean oracle */
	CHECK(be->commit_recurrent_slot(1u) == 0, "commit slot 0 history idx 1");
	CHECK(be->set_recurrent_history_mode(false, 0u) == 0, "disable recurrent history");

	const int32_t next_tok = 29;
	std::vector<float> got_lg(cfg.vocab_size, 0.0f);
	std::vector<float> ref_lg(cfg.vocab_size, 0.0f);
	CHECK(be->embed_tokens(&next_tok, 1u) == 0 &&
	      be->run_layer_range_slot(0u, cfg.n_layers, 0u, 2u, 1u) == 0 &&
	      be->final_norm_and_lm_head(1u, true, got_lg.data()) == 0, "slot 0 post-commit");

	auto ref = create_cpu_backend();
	CHECK(ref->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
	      ref->alloc_state(64u) == 0, "ref init");
	const int32_t p0_prefix[2] = {3, 7};
	CHECK(ref->embed_tokens(p0_prefix, 2u) == 0 &&
	      ref->run_layer_range(0u, cfg.n_layers, 0u, 2u) == 0 &&
	      ref->embed_tokens(&next_tok, 1u) == 0 &&
	      ref->run_layer_range(0u, cfg.n_layers, 2u, 1u) == 0 &&
	      ref->final_norm_and_lm_head(1u, true, ref_lg.data()) == 0, "ref prefix");

	float err_hist = 0.0f;
	CHECK(compare_logits_finite(got_lg.data(), ref_lg.data(), cfg.vocab_size, err_hist),
	      "non-finite logit in recurrent history isolation");
	CHECK(err_hist < 1e-6f, "slot-0 recurrent history ring was perturbed by slot 1 / batched decode");

	std::printf("[PASS] cpu_negative_and_recurrent_history_isolation: err_hist=%.3e\n", err_hist);
}

/* Minimal subclass exercising ComputeBackend base-class default implementations */
class DummySingleSlotBackend final : public ComputeBackend {
public:
	BackendKind kind() const override { return BackendKind::Cpu; }
	std::string device_name() const override { return "Dummy"; }
	int load_model(const ModelStore &, const ModelConfig &, uint32_t, uint32_t,
		       bool, bool, const ExpertSlice &) override { return 0; }
	int alloc_state_paged(const KvPoolConfig &cfg) override
	{
		if (cfg.max_slots > 1u)
			return -ENOSYS;
		last_alloc_seq = cfg.max_seq_len;
		return 0;
	}
	void reset_state() override { reset_calls++; }
	int snapshot_recurrent_state() override { return 0; }
	int rollback_recurrent_state() override { return 0; }
	int set_ple_tokens_slot(uint32_t slot_id, const int32_t *, uint32_t pos, uint32_t n) override
	{
		if (slot_id != 0u)
			return -ENOSYS;
		ple_calls++;
		last_pos = pos;
		last_n   = n;
		return 0;
	}
	int embed_tokens(const int32_t *, uint32_t) override { return 0; }
	int run_layer_range_slot(uint32_t, uint32_t, uint32_t slot_id, uint32_t pos, uint32_t n) override
	{
		if (slot_id != 0u)
			return -ENOSYS;
		layer_calls++;
		last_pos = pos;
		last_n   = n;
		return 0;
	}
	int run_layer_split_moe_begin_slot(uint32_t, uint32_t slot_id, uint32_t pos, uint32_t n, uint32_t, uint32_t,
					   macrdna_metal_buf_t *, size_t, size_t, bool,
					   uint32_t *out_remote_active) override
	{
		if (slot_id != 0u) {
			if (out_remote_active)
				*out_remote_active = 0u;
			return -ENOSYS;
		}
		split_calls++;
		last_pos = pos;
		last_n   = n;
		if (out_remote_active)
			*out_remote_active = 1u;
		return 0;
	}
	int final_norm_and_lm_head(uint32_t, bool, float *) override { return 0; }
	int write_hidden_to_shared(macrdna_metal_buf_t *, size_t, uint32_t, bool) override { return 0; }
	int read_hidden_from_shared(macrdna_metal_buf_t *, size_t, uint32_t, bool) override { return 0; }
	size_t layer_state_bytes(uint32_t, uint32_t) const override { return 0u; }
	int export_layer_state_slot(uint32_t, uint32_t, uint32_t, uint32_t, macrdna_metal_buf_t *,
	                            size_t) override
	{
		return 0;
	}
	int import_layer_state_slot(uint32_t, uint32_t, uint32_t, uint32_t, macrdna_metal_buf_t *,
	                            size_t) override
	{
		return 0;
	}
	int sync() override { return 0; }

	uint32_t last_alloc_seq = 0u;
	uint32_t reset_calls    = 0u;
	uint32_t ple_calls      = 0u;
	uint32_t layer_calls    = 0u;
	uint32_t split_calls    = 0u;
	uint32_t last_pos       = 0u;
	uint32_t last_n         = 0u;
};

void test_base_contract_defaults()
{
	DummySingleSlotBackend d;
	CHECK(d.max_slots() == 1u, "base max_slots must be 1");
	CHECK(d.alloc_state_slots(0u, 1u) == -EINVAL, "base alloc_state_slots(0,1) must be -EINVAL");
	CHECK(d.alloc_state_slots(32u, 0u) == -EINVAL, "base alloc_state_slots(32,0) must be -EINVAL");
	CHECK(d.alloc_state_slots(32u, kMaxBatchSlots + 1u) == -EINVAL,
	      "base alloc_state_slots > kMaxBatchSlots must be -EINVAL");
	CHECK(d.alloc_state_slots(32u, 1u) == 0 && d.last_alloc_seq == 32u,
	      "base alloc_state_slots(32,1) must forward to alloc_state");
	CHECK(d.alloc_state_slots(32u, 2u) == -ENOSYS,
	      "base alloc_state_slots(32,2) must return -ENOSYS");

	d.reset_slot(1u);
	CHECK(d.reset_calls == 0u, "base reset_slot(1) must be no-op");
	d.reset_slot(0u);
	CHECK(d.reset_calls == 1u, "base reset_slot(0) must forward to reset_state");

	/* n_items == 0 no-op & null rejection */
	uint32_t rem = 55u;
	CHECK(d.set_ple_tokens_batched(nullptr, nullptr, 0u) == 0, "base ple n==0");
	CHECK(d.run_layer_range_batched(0u, 1u, nullptr, 0u) == 0, "base layer n==0");
	CHECK(d.run_layer_split_moe_begin_batched(0u, nullptr, 0u, 0u, 1u, nullptr, 0u, 0u, true, &rem) == 0 &&
	      rem == 0u, "base split n==0 must zero out_remote_active");

	const BatchItem s0[1] = {{0u, 7u}};
	const BatchItem s1[1] = {{1u, 7u}};
	const BatchItem s2[2] = {{0u, 7u}, {1u, 8u}};
	const int32_t   toks[2] = {10, 11};

	CHECK(d.set_ple_tokens_batched(nullptr, toks, 1u) == -EINVAL, "base ple null items");
	CHECK(d.set_ple_tokens_batched(s0, nullptr, 1u) == -EINVAL, "base ple null toks");
	CHECK(d.run_layer_range_batched(0u, 1u, nullptr, 1u) == -EINVAL, "base layer null items");
	rem = 77u;
	CHECK(d.run_layer_split_moe_begin_batched(0u, nullptr, 1u, 0u, 1u, nullptr, 0u, 0u, true, &rem) == -EINVAL &&
	      rem == 0u, "base split null items must zero out_remote_active");

	/* n_items == 1 forwards via *_slot (slot 0 succeeds, slot 1 returns -ENOSYS) */
	CHECK(d.set_ple_tokens_batched(s0, toks, 1u) == 0 && d.ple_calls == 1u &&
	      d.last_pos == 7u && d.last_n == 1u, "base ple n==1 slot 0 forward");
	CHECK(d.set_ple_tokens_batched(s1, toks, 1u) == -ENOSYS, "base ple n==1 slot 1 -ENOSYS");
	CHECK(d.set_ple_tokens_batched(s2, toks, 2u) == -ENOSYS, "base ple n==2 -ENOSYS");

	CHECK(d.run_layer_range_batched(0u, 1u, s0, 1u) == 0 && d.layer_calls == 1u &&
	      d.last_pos == 7u && d.last_n == 1u, "base layer n==1 slot 0 forward");
	CHECK(d.run_layer_range_batched(0u, 1u, s1, 1u) == -ENOSYS, "base layer n==1 slot 1 -ENOSYS");
	CHECK(d.run_layer_range_batched(0u, 1u, s2, 2u) == -ENOSYS, "base layer n==2 -ENOSYS");

	rem = 0u;
	CHECK(d.run_layer_split_moe_begin_batched(0u, s0, 1u, 0u, 1u, nullptr, 0u, 0u, true, &rem) == 0 &&
	      d.split_calls == 1u && rem == 1u, "base split n==1 slot 0 forward");
	CHECK(d.run_layer_split_moe_begin_batched(0u, s1, 1u, 0u, 1u, nullptr, 0u, 0u, true, &rem) == -ENOSYS &&
	      rem == 0u, "base split n==1 slot 1 -ENOSYS must zero out_remote_active");
	rem = 1u;
	CHECK(d.run_layer_split_moe_begin_batched(0u, s2, 2u, 0u, 1u, nullptr, 0u, 0u, true, &rem) == -ENOSYS &&
	      rem == 0u, "base split n==2 -ENOSYS must zero out_remote_active");

	/* validate_batch_items direct unit checks */
	CHECK(validate_batch_items(nullptr, 0u, 4u, 64u, true) == 0, "vbi n==0");
	CHECK(validate_batch_items(s2, 2u, 4u, 64u, true) == 0, "vbi unique valid");
	const BatchItem dup[2] = {{2u, 3u}, {2u, 4u}};
	CHECK(validate_batch_items(dup, 2u, 4u, 64u, true) == -EINVAL, "vbi dup rejected when unique");
	CHECK(validate_batch_items(dup, 2u, 4u, 64u, false) == 0, "vbi dup allowed when !unique");
	CHECK(validate_batch_items(s0, 1u, 0u, 64u, true) == -EINVAL, "vbi max_slots==0");
	CHECK(validate_batch_items(s0, 1u, kMaxBatchSlots + 1u, 64u, true) == -EINVAL,
	      "vbi max_slots>kMaxBatchSlots");
	CHECK(validate_batch_items(s0, 1u, 4u, 0u, true) == -EINVAL, "vbi max_seq_len==0");
	CHECK(validate_batch_items(s0, 1u, 4u, 7u, true) == -EINVAL, "vbi pos >= max_seq_len");

	/* validate_state_snapshot_header MTP & prefix-truncation edge cases */
	{
		StateSnapshot s;
		StateSnapshotHeader in_hdr{kSnapMagicCpu, 2u, 0u, 2u, 40u, 39u, 1u, 0u, 0u, 0u};
		s.payload.resize(sizeof(in_hdr));
		std::memcpy(s.payload.data(), &in_hdr, sizeof(in_hdr));

		StateSnapshotHeader out_hdr{};
		uint32_t copy_seq = 0u, mtp_copy = 0u;
		/* restore_seq_len > hdr.seq_len must fail */
		CHECK(validate_state_snapshot_header(s, kSnapMagicCpu, 0u, 2u, true, false, false,
						     64u, 41u, out_hdr, copy_seq, mtp_copy, true) == -EINVAL,
		      "vsh restore_seq_len > hdr.seq_len must fail");
		/* Truncated restore on smaller max_seq_len (32) with hdr.mtp_seq_len=39 > 32 must succeed when mtp_copy=15 <= 32 */
		CHECK(validate_state_snapshot_header(s, kSnapMagicCpu, 0u, 2u, true, false, false,
						     32u, 16u, out_hdr, copy_seq, mtp_copy, true) == 0 &&
		      copy_seq == 16u && mtp_copy == 15u,
		      "vsh truncated restore with hdr.mtp_seq_len > max_seq_len must succeed when mtp_copy <= max_seq_len");
		/* Non-zero slot restore (restore_mtp=false) skips MTP even when hdr.mtp_seq_len > max_seq_len */
		StateSnapshotHeader in_hdr2{kSnapMagicCpu, 2u, 0u, 2u, 12u, 40u, 1u, 0u, 0u, 0u};
		std::memcpy(s.payload.data(), &in_hdr2, sizeof(in_hdr2));
		CHECK(validate_state_snapshot_header(s, kSnapMagicCpu, 0u, 2u, true, false, false,
						     32u, 0u, out_hdr, copy_seq, mtp_copy, false) == 0 &&
		      copy_seq == 12u && mtp_copy == 0u,
		      "vsh slot > 0 restore must skip MTP when hdr.mtp_seq_len > max_seq_len");
		/* MTP-only snapshot with hdr.mtp_seq_len=40 > max_seq_len=32: fails on slot 0, succeeds on slot > 0 only when restore_seq_len==0 */
		StateSnapshotHeader in_hdr3{kSnapMagicCpu, 2u, 0u, 2u, 0u, 40u, 1u, 0u, 0u, 0u};
		std::memcpy(s.payload.data(), &in_hdr3, sizeof(in_hdr3));
		CHECK(validate_state_snapshot_header(s, kSnapMagicCpu, 0u, 2u, true, false, false,
						     32u, 0u, out_hdr, copy_seq, mtp_copy, true) == -EINVAL,
		      "vsh slot 0 MTP-only with mtp_copy > max_seq_len must fail");
		CHECK(validate_state_snapshot_header(s, kSnapMagicCpu, 0u, 2u, true, false, false,
						     32u, 0u, out_hdr, copy_seq, mtp_copy, false) == 0 &&
		      copy_seq == 0u && mtp_copy == 0u,
		      "vsh slot > 0 MTP-only skips MTP cleanly when restore_seq_len==0");
		CHECK(validate_state_snapshot_header(s, kSnapMagicCpu, 0u, 2u, true, false, false,
						     32u, 5u, out_hdr, copy_seq, mtp_copy, false) == -EINVAL,
		      "vsh slot > 0 MTP-only with restore_seq_len > 0 must fail");
	}

	std::printf("[PASS] base_contract_defaults_and_validate_batch_items\n");
}

void test_cpu_snapshot_prefix_truncation_and_nonzero_capture()
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen3, 777u));
	GgufFile gguf;
	std::string err;
	CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
	ModelConfig cfg;
	CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

	const uint32_t V = cfg.vocab_size;
	auto be = create_cpu_backend();
	CHECK(be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
	      be->alloc_state_slots(32u, 3u) == 0, "q3 snap init");

	/* Prefill slot 2 (non-zero!) with 5 tokens, slot 0 with a distinct prompt */
	const std::vector<int32_t> p2 = {3, 8, 13, 18, 23};
	const std::vector<int32_t> p0 = {5, 10, 15, 20};
	CHECK(be->embed_tokens(p2.data(), 5u) == 0 &&
	      be->run_layer_range_slot(0u, cfg.n_layers, 2u, 0u, 5u) == 0, "q3 prefill slot 2");
	CHECK(be->embed_tokens(p0.data(), 4u) == 0 &&
	      be->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 4u) == 0, "q3 prefill slot 0");

	/* Capture from non-zero slot 2 with oversized mtp_seq_len=999 -> must succeed & ignore mtp_seq_len */
	StateSnapshot snap2;
	CHECK(be->capture_state_snapshot_slot(2u, 5u, 999u, snap2) == 0 &&
	      snap2.seq_len == 5u && snap2.mtp_seq_len == 0u && !snap2.empty(),
	      "capture from slot > 0 must ignore mtp_seq_len");

	/* restore_seq_len > hdr.seq_len must fail with -EINVAL and not corrupt slot 0 */
	CHECK(be->restore_state_snapshot_slot(0u, snap2, 6u) == -EINVAL,
	      "restore_seq_len > hdr.seq_len must fail");

	/* Prefix-truncated restore (restore_seq_len = 3 < hdr.seq_len = 5) into slot 1 */
	CHECK(be->restore_state_snapshot_slot(1u, snap2, 3u) == 0,
	      "prefix-truncated restore_seq_len=3 into slot 1 must succeed");

	/* Decode next token on slot 1 (at pos 3) and slot 0 (at pos 4) in one batch */
	const BatchItem items[2] = {{1u, 3u}, {0u, 4u}};
	const int32_t   toks[2]  = {27, 31};
	std::vector<float> got_lg(2u * V, 0.0f);
	CHECK(be->embed_tokens(toks, 2u) == 0 &&
	      be->run_layer_range_batched(0u, cfg.n_layers, items, 2u) == 0 &&
	      be->final_norm_and_lm_head(2u, false, got_lg.data()) == 0, "q3 trunc batch dec");

	/* Compare slot 1 against fresh 3-token prefix + token 27, and slot 0 against fresh p0 + token 31 */
	auto ref = create_cpu_backend();
	CHECK(ref->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
	      ref->alloc_state(32u) == 0, "q3 ref init");

	std::vector<float> ref1_lg(V, 0.0f);
	CHECK(ref->embed_tokens(p2.data(), 3u) == 0 &&
	      ref->run_layer_range(0u, cfg.n_layers, 0u, 3u) == 0 &&
	      ref->embed_tokens(&toks[0], 1u) == 0 &&
	      ref->run_layer_range(0u, cfg.n_layers, 3u, 1u) == 0 &&
	      ref->final_norm_and_lm_head(1u, true, ref1_lg.data()) == 0, "q3 ref1");

	ref->reset_state();
	std::vector<float> ref0_lg(V, 0.0f);
	CHECK(ref->embed_tokens(p0.data(), 4u) == 0 &&
	      ref->run_layer_range(0u, cfg.n_layers, 0u, 4u) == 0 &&
	      ref->embed_tokens(&toks[1], 1u) == 0 &&
	      ref->run_layer_range(0u, cfg.n_layers, 4u, 1u) == 0 &&
	      ref->final_norm_and_lm_head(1u, true, ref0_lg.data()) == 0, "q3 ref0");

	float err_trunc = 0.0f;
	float err_s0    = 0.0f;
	CHECK(compare_logits_finite(got_lg.data(), ref1_lg.data(), V, err_trunc),
	      "non-finite logit in truncated snapshot parity");
	CHECK(compare_logits_finite(got_lg.data() + V, ref0_lg.data(), V, err_s0),
	      "non-finite logit in slot 0 isolation check");
	CHECK(err_trunc < 1e-6f, "truncated snapshot restore diverged from fresh prefix");
	CHECK(err_s0 < 1e-6f, "slot 0 was perturbed by failed oversized restore_seq_len");

	std::printf("[PASS] cpu_snapshot_prefix_truncation_and_nonzero_capture: err_trunc=%.3e err_s0=%.3e\n",
		    err_trunc, err_s0);
}

#ifndef CINDER_BATCH_TEST_CPU_ONLY
void test_arch_metal(macrdna_metal_ctx_t *mctx, ArchKind arch, const char *name)
{
	ScopedTempFile tmp(write_tiny_model(arch, 200u + static_cast<uint32_t>(arch)));
	GgufFile gguf;
	std::string err;
	CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
	ModelConfig cfg;
	CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

	auto ref_cpu = create_cpu_backend();
	auto ref_mtl = create_metal_backend(mctx);
	auto bat     = create_metal_backend(mctx);
	CHECK(ref_cpu && ref_mtl && bat, "create backends");
	CHECK(ref_mtl->max_slots() == 1u && bat->max_slots() == 1u, "metal pre-alloc max_slots == 1");
	CHECK(ref_cpu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
	      ref_cpu->alloc_state(64u) == 0, "cpu ref init");
	CHECK(ref_mtl->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
	      ref_mtl->alloc_state(64u) == 0, "metal single ref init");
	CHECK(bat->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
	      bat->alloc_state_slots(64u, 4u) == 0 && bat->max_slots() == 4u, "metal batch init");

	std::string label_mtl = std::string(name) + " vs metal-single";
	std::string label_cpu = std::string(name) + " vs cpu-ref";
	run_multislot_suite(label_mtl.c_str(), *ref_mtl, *bat, cfg, 1e-5f);
	run_multislot_suite(label_cpu.c_str(), *ref_cpu, *bat, cfg, 1e-3f);
}

void test_metal_qsa_mixed_and_fallback(macrdna_metal_ctx_t *mctx)
{
	/* 1. Mixed sparse+dense QSA batch (pos=0 dense, pos=1 dense, pos=4 sparse, pos=5 sparse) */
	{
		ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen4Exp, 601u, 2u, 2u));
		GgufFile gguf;
		std::string err;
		CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
		ModelConfig cfg;
		CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

		auto ref_cpu = create_cpu_backend();
		auto ref_mtl = create_metal_backend(mctx);
		auto bat     = create_metal_backend(mctx);
		CHECK(ref_cpu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      ref_cpu->alloc_state(64u) == 0, "qsa mixed cpu ref init");
		CHECK(ref_mtl->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      ref_mtl->alloc_state(64u) == 0, "qsa mixed mtl ref init");
		CHECK(bat->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      bat->alloc_state_slots(64u, 4u) == 0, "qsa mixed bat init");

		const std::vector<std::vector<int32_t>> prefixes = {
			{3, 7, 11, 15},         /* slot 0: len 4 -> dec at pos=4 (end_pos=5 > 2, sparse) */
			{5},                    /* slot 1: len 1 -> dec at pos=1 (end_pos=2 <= 2, dense) */
			{},                     /* slot 2: len 0 -> dec at pos=0 (end_pos=1 <= 2, dense) */
			{4, 8, 12, 16, 20},     /* slot 3: len 5 -> dec at pos=5 (end_pos=6 > 2, sparse) */
		};
		for (uint32_t s = 0u; s < 4u; s++) {
			if (prefixes[s].empty())
				continue;
			const uint32_t n = static_cast<uint32_t>(prefixes[s].size());
			CHECK(bat->set_ple_tokens_slot(s, prefixes[s].data(), 0u, n) == 0 &&
			      bat->embed_tokens(prefixes[s].data(), n) == 0 &&
			      bat->run_layer_range_slot(0u, cfg.n_layers, s, 0u, n) == 0 &&
			      bat->sync() == 0, "qsa mixed prefill");
		}

		/* Permuted batch combining sparse + dense + pos==0 in one call */
		const uint32_t order[4] = {3u, 2u, 0u, 1u};
		const int32_t  toks[4]  = {29, 31, 33, 35};
		BatchItem items[4];
		for (uint32_t i = 0u; i < 4u; i++)
			items[i] = BatchItem{order[i], static_cast<uint32_t>(prefixes[order[i]].size())};

		const uint32_t V = cfg.vocab_size;
		std::vector<float> bat_lg(4u * V, 0.0f);
		CHECK(bat->set_ple_tokens_batched(items, toks, 4u) == 0 &&
		      bat->embed_tokens(toks, 4u) == 0 &&
		      bat->run_layer_range_batched(0u, cfg.n_layers, items, 4u) == 0 &&
		      bat->final_norm_and_lm_head(4u, false, bat_lg.data()) == 0 &&
		      bat->sync() == 0, "qsa mixed batched dec");

		float err_mtl = 0.0f, err_cpu = 0.0f;
		for (uint32_t i = 0u; i < 4u; i++) {
			const uint32_t s = order[i];
			const auto &pr = prefixes[s];
			auto eval_ref = [&](ComputeBackend &be, std::vector<float> &out) {
				be.reset_state();
				out.assign(V, 0.0f);
				if (!pr.empty()) {
					const uint32_t n = static_cast<uint32_t>(pr.size());
					CHECK(be.set_ple_tokens(pr.data(), 0u, n) == 0 &&
					      be.embed_tokens(pr.data(), n) == 0 &&
					      be.run_layer_range(0u, cfg.n_layers, 0u, n) == 0, "qsa ref pf");
				}
				const uint32_t p = static_cast<uint32_t>(pr.size());
				CHECK(be.set_ple_tokens(&toks[i], p, 1u) == 0 &&
				      be.embed_tokens(&toks[i], 1u) == 0 &&
				      be.run_layer_range(0u, cfg.n_layers, p, 1u) == 0 &&
				      be.final_norm_and_lm_head(1u, true, out.data()) == 0 &&
				      be.sync() == 0, "qsa ref dec");
			};
			std::vector<float> rm, rc;
			eval_ref(*ref_mtl, rm);
			eval_ref(*ref_cpu, rc);
			CHECK(compare_logits_finite(bat_lg.data() + static_cast<size_t>(i) * V, rm.data(), V, err_mtl),
			      "non-finite logit in qsa mixed vs metal-single");
			CHECK(compare_logits_finite(bat_lg.data() + static_cast<size_t>(i) * V, rc.data(), V, err_cpu),
			      "non-finite logit in qsa mixed vs cpu-ref");
		}
		CHECK(err_mtl <= 1e-5f, "qsa mixed batch vs metal-single exceeded tol");
		CHECK(err_cpu <= 1e-3f, "qsa mixed batch vs cpu-ref exceeded tol");
		std::printf("[PASS] metal_qsa_mixed_sparse_dense: mtl_err=%.3e cpu_err=%.3e\n", err_mtl, err_cpu);
	}

	/* 2. 0 < indexer_top_k < qsa_kpool (1 < 2): dense fallback parity between single-slot & batched */
	{
		ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen4Exp, 602u, 1u, 2u));
		GgufFile gguf;
		std::string err;
		CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
		ModelConfig cfg;
		CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());
		CHECK(cfg.indexer_top_k == 1u && cfg.qsa_compress_ratio(1u) == 2u, "fallback cfg check");

		auto ref_cpu = create_cpu_backend();
		auto ref_mtl = create_metal_backend(mctx);
		auto bat     = create_metal_backend(mctx);
		CHECK(ref_cpu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      ref_cpu->alloc_state(64u) == 0, "qsa fb cpu init");
		CHECK(ref_mtl->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      ref_mtl->alloc_state(64u) == 0, "qsa fb mtl init");
		CHECK(bat->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      bat->alloc_state_slots(64u, 2u) == 0, "qsa fb bat init");

		const std::vector<int32_t> p0 = {3, 7, 11, 15};
		const std::vector<int32_t> p1 = {5, 13, 21};
		CHECK(bat->set_ple_tokens_slot(0u, p0.data(), 0u, 4u) == 0 &&
		      bat->embed_tokens(p0.data(), 4u) == 0 &&
		      bat->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 4u) == 0, "qsa fb pf0");
		CHECK(bat->set_ple_tokens_slot(1u, p1.data(), 0u, 3u) == 0 &&
		      bat->embed_tokens(p1.data(), 3u) == 0 &&
		      bat->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 3u) == 0, "qsa fb pf1");

		const BatchItem items[2] = {{1u, 3u}, {0u, 4u}};
		const int32_t   toks[2]  = {19, 23};
		const uint32_t  V        = cfg.vocab_size;
		std::vector<float> bat_lg(2u * V, 0.0f);
		CHECK(bat->set_ple_tokens_batched(items, toks, 2u) == 0 &&
		      bat->embed_tokens(toks, 2u) == 0 &&
		      bat->run_layer_range_batched(0u, cfg.n_layers, items, 2u) == 0 &&
		      bat->final_norm_and_lm_head(2u, false, bat_lg.data()) == 0 &&
		      bat->sync() == 0, "qsa fb dec");

		float err_mtl = 0.0f, err_cpu = 0.0f;
		for (int i = 0; i < 2; i++) {
			const auto &pr = (i == 0) ? p1 : p0;
			const uint32_t p = static_cast<uint32_t>(pr.size());
			auto eval = [&](ComputeBackend &be, std::vector<float> &out) {
				be.reset_state();
				out.assign(V, 0.0f);
				CHECK(be.set_ple_tokens(pr.data(), 0u, p) == 0 &&
				      be.embed_tokens(pr.data(), p) == 0 &&
				      be.run_layer_range(0u, cfg.n_layers, 0u, p) == 0 &&
				      be.set_ple_tokens(&toks[i], p, 1u) == 0 &&
				      be.embed_tokens(&toks[i], 1u) == 0 &&
				      be.run_layer_range(0u, cfg.n_layers, p, 1u) == 0 &&
				      be.final_norm_and_lm_head(1u, true, out.data()) == 0 &&
				      be.sync() == 0, "qsa fb ref");
			};
			std::vector<float> rm, rc;
			eval(*ref_mtl, rm);
			eval(*ref_cpu, rc);
			CHECK(compare_logits_finite(bat_lg.data() + static_cast<size_t>(i) * V, rm.data(), V, err_mtl),
			      "non-finite logit in qsa fallback vs mtl");
			CHECK(compare_logits_finite(bat_lg.data() + static_cast<size_t>(i) * V, rc.data(), V, err_cpu),
			      "non-finite logit in qsa fallback vs cpu");
		}
		CHECK(err_mtl <= 1e-5f, "qsa dense fallback vs metal-single exceeded tol");
		CHECK(err_cpu <= 1e-3f, "qsa dense fallback vs cpu-ref exceeded tol");
		std::printf("[PASS] metal_qsa_topk_lt_kpool_dense_fallback: mtl_err=%.3e cpu_err=%.3e\n",
			    err_mtl, err_cpu);
	}
}

void test_metal_max_slots_and_pos0(macrdna_metal_ctx_t *mctx)
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen35, 650u));
	GgufFile gguf;
	std::string err;
	CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
	ModelConfig cfg;
	CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

	auto ref_cpu = create_cpu_backend();
	auto ref_mtl = create_metal_backend(mctx);
	auto bat     = create_metal_backend(mctx);
	CHECK(ref_cpu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
	      ref_cpu->alloc_state(64u) == 0, "max_slots cpu init");
	CHECK(ref_mtl->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
	      ref_mtl->alloc_state(64u) == 0, "max_slots mtl init");
	CHECK(bat->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
	      bat->alloc_state_slots(64u, kMaxBatchSlots) == 0 &&
	      bat->max_slots() == kMaxBatchSlots, "max_slots bat init");

	const uint32_t V = cfg.vocab_size;
	/* 3-token sequences for all kMaxBatchSlots (16 > MATMUL_TILE_T=4) starting directly at pos==0 */
	int32_t seq[kMaxBatchSlots][3];
	for (uint32_t s = 0u; s < kMaxBatchSlots; s++) {
		seq[s][0] = static_cast<int32_t>((s * 3u + 2u) % V);
		seq[s][1] = static_cast<int32_t>((s * 5u + 7u) % V);
		seq[s][2] = static_cast<int32_t>((s * 7u + 13u) % V);
	}

	/* Step 0: all 16 slots at pos==0 in permuted order (exercises pos==0 + B=16 > tile 4) */
	{
		std::vector<BatchItem> items(kMaxBatchSlots);
		std::vector<int32_t>   toks(kMaxBatchSlots);
		for (uint32_t i = 0u; i < kMaxBatchSlots; i++) {
			const uint32_t s = (i * 5u + 3u) % kMaxBatchSlots;
			items[i] = BatchItem{s, 0u};
			toks[i]  = seq[s][0];
		}
		CHECK(bat->embed_tokens(toks.data(), kMaxBatchSlots) == 0 &&
		      bat->run_layer_range_batched(0u, cfg.n_layers, items.data(), kMaxBatchSlots) == 0 &&
		      bat->sync() == 0, "max_slots step 0 (pos==0)");
	}

	/* Step 1: all 16 slots at pos==1 in reversed order */
	{
		std::vector<BatchItem> items(kMaxBatchSlots);
		std::vector<int32_t>   toks(kMaxBatchSlots);
		for (uint32_t i = 0u; i < kMaxBatchSlots; i++) {
			const uint32_t s = kMaxBatchSlots - 1u - i;
			items[i] = BatchItem{s, 1u};
			toks[i]  = seq[s][1];
		}
		CHECK(bat->embed_tokens(toks.data(), kMaxBatchSlots) == 0 &&
		      bat->run_layer_range_batched(0u, cfg.n_layers, items.data(), kMaxBatchSlots) == 0 &&
		      bat->sync() == 0, "max_slots step 1");
	}

	/* Step 2: 9-slot non-multiple-of-4 batch at pos==2 (B=9 > 4) */
	const uint32_t sub_slots[9] = {15u, 0u, 8u, 3u, 12u, 5u, 14u, 7u, 1u};
	std::vector<BatchItem> items2(9u);
	std::vector<int32_t>   toks2(9u);
	for (uint32_t i = 0u; i < 9u; i++) {
		items2[i] = BatchItem{sub_slots[i], 2u};
		toks2[i]  = seq[sub_slots[i]][2];
	}
	std::vector<float> bat_lg(9u * V, 0.0f);
	CHECK(bat->embed_tokens(toks2.data(), 9u) == 0 &&
	      bat->run_layer_range_batched(0u, cfg.n_layers, items2.data(), 9u) == 0 &&
	      bat->final_norm_and_lm_head(9u, false, bat_lg.data()) == 0 &&
	      bat->sync() == 0, "max_slots step 2 (B=9)");

	float err_mtl = 0.0f, err_cpu = 0.0f;
	for (uint32_t i = 0u; i < 9u; i++) {
		const uint32_t s = sub_slots[i];
		auto eval = [&](ComputeBackend &be, std::vector<float> &out) {
			be.reset_state();
			out.assign(V, 0.0f);
			for (uint32_t p = 0u; p < 3u; p++) {
				CHECK(be.embed_tokens(&seq[s][p], 1u) == 0 &&
				      be.run_layer_range(0u, cfg.n_layers, p, 1u) == 0, "max_slots ref step");
			}
			CHECK(be.final_norm_and_lm_head(1u, true, out.data()) == 0 && be.sync() == 0,
			      "max_slots ref head");
		};
		std::vector<float> rm, rc;
		eval(*ref_mtl, rm);
		eval(*ref_cpu, rc);
		const float *row = bat_lg.data() + static_cast<size_t>(i) * V;
		CHECK(argmax_row(row, V) == argmax_row(rm.data(), V), "max_slots argmax vs mtl mismatch");
		CHECK(argmax_row(row, V) == argmax_row(rc.data(), V), "max_slots argmax vs cpu mismatch");
		CHECK(compare_logits_finite(row, rm.data(), V, err_mtl),
		      "non-finite logit in max_slots vs mtl");
		CHECK(compare_logits_finite(row, rc.data(), V, err_cpu),
		      "non-finite logit in max_slots vs cpu");
	}
	/* Note: B>1 uses scalar tiled matmul while B==1 uses float4 simdgroup matmul; a 1-ULP
	 * FMA rounding difference across an FP16 KV boundary can shift logits by ~5e-5. */
	CHECK(err_mtl <= 1e-4f, "max_slots (B=16/B=9, pos==0) vs metal-single exceeded tol");
	CHECK(err_cpu <= 1e-3f, "max_slots (B=16/B=9, pos==0) vs cpu-ref exceeded tol");
	std::printf("[PASS] metal_max_slots_and_pos0 (B=%u & B=9): mtl_err=%.3e cpu_err=%.3e\n",
		    kMaxBatchSlots, err_mtl, err_cpu);
}

void test_metal_negative_mtp_and_history(macrdna_metal_ctx_t *mctx)
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen35Moe, 700u, 2u, 2u, /*with_mtp=*/true));
	GgufFile gguf;
	std::string err;
	CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
	ModelConfig cfg;
	CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());
	CHECK(cfg.n_mtp_layers == 1u, "mtp config parsed");

	ScopedSharedBuf sh;
	CHECK(sh.init(256u * 1024u), "metal neg shared buf");

	auto mtl = create_metal_backend(mctx);
	ExpertSlice full_with_mtp{0u, cfg.n_experts, false, /*load_mtp=*/true};
	CHECK(mtl && mtl->max_slots() == 1u, "mtl pre-alloc max_slots == 1");
	CHECK(mtl->load_model(gguf, cfg, 0u, cfg.n_layers, true, true, full_with_mtp) == 0, "mtl mtp load");
	CHECK(mtl->alloc_state_slots(0u, 1u) == -EINVAL &&
	      mtl->alloc_state_slots(64u, 0u) == -EINVAL &&
	      mtl->alloc_state_slots(64u, kMaxBatchSlots + 1u) == -EINVAL, "mtl alloc bounds");
	CHECK(mtl->alloc_state_slots(64u, 3u) == 0 && mtl->max_slots() == 3u, "mtl 3 slots");

	/* n_items == 0 no-op checks */
	uint32_t rem = 77u;
	CHECK(mtl->set_ple_tokens_slot(0u, nullptr, 0u, 0u) == 0, "mtl set_ple_slot n==0");
	CHECK(mtl->set_ple_tokens_batched(nullptr, nullptr, 0u) == 0, "mtl set_ple_batched n==0");
	CHECK(mtl->run_layer_range_batched(0u, cfg.n_layers, nullptr, 0u) == 0, "mtl run_layer n==0");
	CHECK(mtl->run_layer_split_moe_begin_batched(0u, nullptr, 0u, 2u, 4u, sh.buf(), 0u, 65536u, true, &rem) == 0 &&
	      rem == 0u, "mtl split_begin n==0 must return 0 and zero out_remote_active");

	/* Null rejection even on non-PLE models */
	const BatchItem one_item[1] = {{0u, 0u}};
	const int32_t   one_tok[1]  = {3};
	CHECK(mtl->set_ple_tokens_slot(0u, nullptr, 0u, 1u) == -EINVAL, "mtl ple_slot null toks");
	CHECK(mtl->set_ple_tokens_batched(nullptr, one_tok, 1u) == -EINVAL, "mtl ple_batched null items");
	CHECK(mtl->set_ple_tokens_batched(one_item, nullptr, 1u) == -EINVAL, "mtl ple_batched null toks");
	CHECK(mtl->run_layer_range_batched(0u, cfg.n_layers, nullptr, 1u) == -EINVAL, "mtl run_layer null items");

	/* Duplicate slot_id, n_items > max_slots, OOB slot_id, OOB pos */
	const int32_t four_toks[4] = {3, 4, 5, 6};
	CHECK(mtl->embed_tokens(four_toks, 4u) == 0, "mtl embed 4");
	const BatchItem dup_items[2] = {{1u, 0u}, {1u, 1u}};
	CHECK(mtl->run_layer_range_batched(0u, cfg.n_layers, dup_items, 2u) == -EINVAL,
	      "mtl duplicate slot_id in run_layer_range_batched must fail");
	rem = 55u;
	CHECK(mtl->run_layer_split_moe_begin_batched(0u, dup_items, 2u, 2u, 4u, sh.buf(), 0u, 65536u, true, &rem) == -EINVAL &&
	      rem == 0u, "mtl duplicate slot_id in split_moe_begin_batched must fail and zero rem");
	const BatchItem too_many[4] = {{0u, 0u}, {1u, 0u}, {2u, 0u}, {0u, 1u}};
	CHECK(mtl->run_layer_range_batched(0u, cfg.n_layers, too_many, 4u) == -EINVAL,
	      "mtl n_items > max_slots must fail");
	const BatchItem oob_slot[1] = {{3u, 0u}};
	CHECK(mtl->run_layer_range_batched(0u, cfg.n_layers, oob_slot, 1u) == -EINVAL, "mtl oob slot");
	const BatchItem oob_pos[1] = {{0u, 64u}};
	CHECK(mtl->run_layer_range_batched(0u, cfg.n_layers, oob_pos, 1u) == -EINVAL, "mtl oob pos");
	CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, 3u, 0u, 1u) == -EINVAL, "mtl oob slot single");
	mtl->reset_slot(99u); /* OOB reset_slot silent no-op */

	/* Verify reset_slot(0u) clears mtp_h_tokens_ while reset_slot(1u) leaves it intact */
	const int32_t mtp_pf[2] = {3, 7};
	const int32_t mtp_t     = 11;
	std::vector<float> mtp_lg(cfg.vocab_size, 0.0f);
	CHECK(mtl->run_mtp_step(mtp_pf, 0u, 2u, sh.buf(), 0u, true, nullptr) == 0, "mtl mtp seed h");
	mtl->reset_slot(1u);
	CHECK(mtl->run_mtp_step(&mtp_t, 2u, 1u, nullptr, 0u, true, mtp_lg.data()) == 0,
	      "reset_slot(1u) must NOT clear slot-0 mtp_h_tokens_");

	/* Capture slot-0 snapshot with MTP KV (mtp_seq_len=3) and restore into slot 1;
	 * slot-0 MTP state must stay unperturbed, payload truncation must fail on slot 1,
	 * and oversized mtp_copy > max_seq_len_ must fail header validation on slot 0. */
	const int32_t s0_pf[4] = {3, 7, 11, 15};
	CHECK(mtl->embed_tokens(s0_pf, 4u) == 0 &&
	      mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 4u) == 0 &&
	      mtl->sync() == 0, "mtl mtp snap prefill");
	StateSnapshot mtp_snap;
	CHECK(mtl->capture_state_snapshot_slot(0u, 4u, 3u, mtp_snap) == 0 &&
	      mtp_snap.mtp_seq_len == 3u, "mtl capture slot 0 with mtp");
	CHECK(mtl->restore_state_snapshot_slot(1u, mtp_snap) == 0,
	      "mtl restore mtp snapshot into slot 1 must succeed and skip MTP KV");
	/* Claim hdr.mtp_seq_len = 65 without growing payload -> verifies payload-length truncation rejection on slot 1 */
	StateSnapshot bad_mtp_snap = mtp_snap;
	StateSnapshotHeader bad_hdr{};
	std::memcpy(&bad_hdr, bad_mtp_snap.payload.data(), sizeof(bad_hdr));
	bad_hdr.mtp_seq_len = 65u;
	std::memcpy(bad_mtp_snap.payload.data(), &bad_hdr, sizeof(bad_hdr));
	CHECK(mtl->restore_state_snapshot_slot(1u, bad_mtp_snap) == -EINVAL,
	      "mtl restore_state_snapshot_slot on slot 1 must reject truncated MTP payload");
	/* MTP-only snapshot with hdr.mtp_seq_len = 65 > max_seq_len_ (64) and ample payload ->
	 * verifies header-level mtp_copy > max_seq_len_ rejection on slot 0 before mutating state */
	StateSnapshot oversized_mtp_snap = mtp_snap;
	const size_t kv_row_bytes = static_cast<size_t>(cfg.n_kv_heads) * cfg.head_dim * sizeof(uint16_t);
	oversized_mtp_snap.payload.resize(mtp_snap.payload.size() + 2u * 65u * kv_row_bytes, 0u);
	bad_hdr.seq_len     = 0u;
	bad_hdr.mtp_seq_len = 65u;
	std::memcpy(oversized_mtp_snap.payload.data(), &bad_hdr, sizeof(bad_hdr));
	CHECK(mtl->restore_state_snapshot_slot(0u, oversized_mtp_snap) == -EINVAL,
	      "mtl restore_state_snapshot_slot on slot 0 must reject hdr mtp_copy > max_seq_len_");

	mtl->reset_slot(0u);
	CHECK(mtl->run_mtp_step(&mtp_t, 0u, 1u, nullptr, 0u, true, mtp_lg.data()) == -EINVAL,
	      "reset_slot(0u) must clear mtp_h_tokens_ so chained h_shared==nullptr fails");

	/* Recurrent history survives alloc_state_slots re-allocation & stays isolated from slot 1 / batched */
	CHECK(mtl->set_recurrent_history_mode(true, 4u) == 0, "mtl enable rec history");
	CHECK(mtl->alloc_state_slots(64u, 3u) == 0, "mtl realloc preserving rec history");
	const int32_t p0[3] = {3, 7, 11};
	const int32_t p1[3] = {5, 13, 19};
	CHECK(mtl->embed_tokens(p0, 3u) == 0 &&
	      mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 3u) == 0, "mtl hist slot 0");
	CHECK(mtl->embed_tokens(p1, 3u) == 0 &&
	      mtl->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 3u) == 0, "mtl hist slot 1");
	const BatchItem b1[1] = {{1u, 3u}};
	const int32_t t1 = 23;
	CHECK(mtl->embed_tokens(&t1, 1u) == 0 &&
	      mtl->run_layer_range_batched(0u, cfg.n_layers, b1, 1u) == 0, "mtl hist batched slot 1");
	CHECK(mtl->commit_recurrent_slot(1u) == 0, "mtl commit slot 0 history idx 1");
	CHECK(mtl->set_recurrent_history_mode(false, 0u) == 0, "mtl disable rec history");

	const int32_t next_tok = 29;
	std::vector<float> got_lg(cfg.vocab_size, 0.0f);
	std::vector<float> ref_lg(cfg.vocab_size, 0.0f);
	CHECK(mtl->embed_tokens(&next_tok, 1u) == 0 &&
	      mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 2u, 1u) == 0 &&
	      mtl->final_norm_and_lm_head(1u, true, got_lg.data()) == 0 &&
	      mtl->sync() == 0, "mtl hist post-commit");

	auto ref = create_metal_backend(mctx);
	CHECK(ref->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
	      ref->alloc_state(64u) == 0, "mtl hist ref init");
	CHECK(ref->embed_tokens(p0, 2u) == 0 &&
	      ref->run_layer_range(0u, cfg.n_layers, 0u, 2u) == 0 &&
	      ref->embed_tokens(&next_tok, 1u) == 0 &&
	      ref->run_layer_range(0u, cfg.n_layers, 2u, 1u) == 0 &&
	      ref->final_norm_and_lm_head(1u, true, ref_lg.data()) == 0 &&
	      ref->sync() == 0, "mtl hist ref prefix");

	float err_hist = 0.0f;
	CHECK(compare_logits_finite(got_lg.data(), ref_lg.data(), cfg.vocab_size, err_hist),
	      "non-finite logit in mtl rec history");
	CHECK(err_hist <= 1e-5f, "mtl slot-0 rec history perturbed by realloc/slot1/batched");
	std::printf("[PASS] metal_negative_mtp_and_history: err_hist=%.3e\n", err_hist);
}

void test_metal_qwen4exp_snapshot_and_ple_contracts(macrdna_metal_ctx_t *mctx)
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen4Exp, 755u));
	GgufFile gguf;
	std::string err;
	CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
	ModelConfig cfg;
	CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

	const uint32_t V = cfg.vocab_size;
	auto be = create_metal_backend(mctx);
	CHECK(be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
	      be->alloc_state_slots(64u, 3u) == 0 && be->max_slots() == 3u, "mtl q4e init");

	/* PLE pre-allocation bounds, overflow, and n_tokens==0 contracts */
	const int32_t dummy_toks[2] = {3, 4};
	CHECK(be->set_ple_tokens_slot(0u, nullptr, 0u, 0u) == 0, "mtl q4e ple n==0");
	CHECK(be->set_ple_tokens_slot(0u, dummy_toks, 0xFFFFFFFFu, 2u) == -EINVAL,
	      "mtl q4e ple pos+n overflow must reject before alloc");
	CHECK(be->set_ple_tokens_slot(3u, dummy_toks, 0u, 1u) == -EINVAL, "mtl q4e ple oob slot");
	CHECK(be->set_ple_tokens_slot(0u, dummy_toks, 64u, 1u) == -EINVAL, "mtl q4e ple oob pos");

	const std::vector<int32_t> p0 = {3, 7, 11, 15, 19};     /* len 5 > idx_topk(2) -> QSA active */
	const std::vector<int32_t> p1 = {4, 8, 12, 16, 20, 24}; /* len 6 neighbor slot */

	CHECK(be->set_ple_tokens_slot(0u, p0.data(), 0u, static_cast<uint32_t>(p0.size())) == 0 &&
	      be->embed_tokens(p0.data(), static_cast<uint32_t>(p0.size())) == 0 &&
	      be->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, static_cast<uint32_t>(p0.size())) == 0 &&
	      be->sync() == 0, "mtl q4e pf 0");
	StateSnapshot snap0;
	CHECK(be->capture_state_snapshot_slot(0u, static_cast<uint32_t>(p0.size()), 0u, snap0) == 0 &&
	      !snap0.empty(), "mtl q4e snap 0");

	CHECK(be->set_ple_tokens_slot(1u, p1.data(), 0u, static_cast<uint32_t>(p1.size())) == 0 &&
	      be->embed_tokens(p1.data(), static_cast<uint32_t>(p1.size())) == 0 &&
	      be->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, static_cast<uint32_t>(p1.size())) == 0 &&
	      be->sync() == 0, "mtl q4e pf 1");

	/* Restore snap0 into slot 2 (triggers GPU QSA kpool repool + PLE history/conv copy) */
	CHECK(be->restore_state_snapshot_slot(2u, snap0) == 0, "mtl q4e restore slot 2");

	/* Truncated snapshot restore into slot 1 must fail with -EINVAL and NOT corrupt slot 1 */
	StateSnapshot trunc_snap = snap0;
	trunc_snap.payload.resize(trunc_snap.payload.size() - 4u);
	CHECK(be->restore_state_snapshot_slot(1u, trunc_snap) == -EINVAL,
	      "mtl truncated snapshot must fail with -EINVAL");

	/* Partially invalid set_ple_tokens_batched (item 0 valid slot 1 at in-window pos, item 1 OOB pos) must NOT mutate slot 1 PLE history */
	const BatchItem bad_ple[2] = {{1u, static_cast<uint32_t>(p1.size()) - 1u}, {1u, 64u}};
	const int32_t   bad_tok[2] = {42, 43};
	CHECK(be->set_ple_tokens_batched(bad_ple, bad_tok, 2u) == -EINVAL,
	      "mtl partial-invalid set_ple_tokens_batched must reject before mutating slot 1");

	auto ref1 = create_metal_backend(mctx);
	CHECK(ref1->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
	      ref1->alloc_state(64u) == 0, "mtl q4e ref1 init");
	CHECK(ref1->set_ple_tokens(p1.data(), 0u, static_cast<uint32_t>(p1.size())) == 0 &&
	      ref1->embed_tokens(p1.data(), static_cast<uint32_t>(p1.size())) == 0 &&
	      ref1->run_layer_range(0u, cfg.n_layers, 0u, static_cast<uint32_t>(p1.size())) == 0 &&
	      ref1->sync() == 0, "mtl q4e ref1 pf");

	float diff_02 = 0.0f, diff_1 = 0.0f;
	const int32_t step_toks[2][3] = {{29, 31, 29}, {35, 37, 35}};
	for (uint32_t st = 0u; st < 2u; st++) {
		const BatchItem items[3] = {
			{2u, static_cast<uint32_t>(p0.size()) + st},
			{1u, static_cast<uint32_t>(p1.size()) + st},
			{0u, static_cast<uint32_t>(p0.size()) + st},
		};
		std::vector<float> lg(3u * V, 0.0f);
		CHECK(be->set_ple_tokens_batched(items, step_toks[st], 3u) == 0 &&
		      be->embed_tokens(step_toks[st], 3u) == 0 &&
		      be->run_layer_range_batched(0u, cfg.n_layers, items, 3u) == 0 &&
		      be->final_norm_and_lm_head(3u, false, lg.data()) == 0 &&
		      be->sync() == 0, "mtl q4e dec 2/1/0");

		CHECK(compare_logits_finite(lg.data(), lg.data() + 2u * V, V, diff_02),
		      "non-finite logit in mtl q4e slot 0 vs 2");

		std::vector<float> ref_lg(V, 0.0f);
		const int32_t t1 = step_toks[st][1];
		CHECK(ref1->set_ple_tokens(&t1, static_cast<uint32_t>(p1.size()) + st, 1u) == 0 &&
		      ref1->embed_tokens(&t1, 1u) == 0 &&
		      ref1->run_layer_range(0u, cfg.n_layers, static_cast<uint32_t>(p1.size()) + st, 1u) == 0 &&
		      ref1->final_norm_and_lm_head(1u, true, ref_lg.data()) == 0 &&
		      ref1->sync() == 0, "mtl q4e ref1 dec");
		CHECK(compare_logits_finite(lg.data() + V, ref_lg.data(), V, diff_1),
		      "non-finite logit in mtl q4e slot 1 vs ref");
	}
	CHECK(diff_02 <= 1e-5f, "mtl q4e slot 2 restored from snap0 must match slot 0");
	CHECK(diff_1 <= 1e-5f, "mtl q4e slot 1 must remain intact after failed trunc restore & bad PLE");
	std::printf("[PASS] metal_qwen4exp_snapshot_and_ple_contracts: diff_02=%.3e diff_1=%.3e\n",
		    diff_02, diff_1);
}

void test_metal_snapshot_isolation_and_expert_split(macrdna_metal_ctx_t *mctx)
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen35Moe, 777u));
	GgufFile gguf;
	std::string err;
	CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
	ModelConfig cfg;
	CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

	const uint32_t V = cfg.vocab_size;

	/* 1. Metal multi-slot snapshot + neighbor-slot isolation */
	auto mtl  = create_metal_backend(mctx);
	auto ref1 = create_metal_backend(mctx);
	CHECK(mtl && mtl->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0, "mtl load");
	CHECK(mtl->alloc_state_slots(64u, 3u) == 0 && mtl->max_slots() == 3u, "mtl 3 slots");
	CHECK(ref1 && ref1->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
	      ref1->alloc_state(64u) == 0, "mtl ref1 init");

	const std::vector<int32_t> p0 = {3, 7, 11};
	const std::vector<int32_t> p1 = {5, 13, 19, 23};
	CHECK(mtl->embed_tokens(p0.data(), 3u) == 0 &&
	      mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 3u) == 0 && mtl->sync() == 0, "mtl slot 0");
	StateSnapshot snap0;
	CHECK(mtl->capture_state_snapshot_slot(0u, 3u, 0u, snap0) == 0 && !snap0.empty(), "mtl snap 0");

	CHECK(mtl->embed_tokens(p1.data(), 4u) == 0 &&
	      mtl->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 4u) == 0 && mtl->sync() == 0, "mtl slot 1");
	CHECK(mtl->restore_state_snapshot_slot(2u, snap0) == 0, "mtl restore slot 2");

	const int32_t next_toks[3] = {15, 21, 15};
	const BatchItem items[3]   = {{0u, 3u}, {1u, 4u}, {2u, 3u}};
	std::vector<float> lg(3u * V, 0.0f);
	CHECK(mtl->embed_tokens(next_toks, 3u) == 0 &&
	      mtl->run_layer_range_batched(0u, cfg.n_layers, items, 3u) == 0 &&
	      mtl->final_norm_and_lm_head(3u, false, lg.data()) == 0 && mtl->sync() == 0, "mtl decode 0/1/2");

	std::vector<float> ref1_lg(V, 0.0f);
	CHECK(ref1->embed_tokens(p1.data(), 4u) == 0 &&
	      ref1->run_layer_range(0u, cfg.n_layers, 0u, 4u) == 0 &&
	      ref1->embed_tokens(&next_toks[1], 1u) == 0 &&
	      ref1->run_layer_range(0u, cfg.n_layers, 4u, 1u) == 0 &&
	      ref1->final_norm_and_lm_head(1u, true, ref1_lg.data()) == 0 &&
	      ref1->sync() == 0, "mtl ref1 dec");

	float diff_02 = 0.0f, diff_1 = 0.0f;
	CHECK(compare_logits_finite(lg.data(), lg.data() + 2u * V, V, diff_02),
	      "non-finite logit in mtl slot 0 vs 2");
	CHECK(compare_logits_finite(lg.data() + V, ref1_lg.data(), V, diff_1),
	      "non-finite logit in mtl neighbor slot 1");
	CHECK(diff_02 <= 1e-5f, "mtl slot 2 restore must match slot 0");
	CHECK(diff_1 <= 1e-5f, "mtl neighbor slot 1 must be unperturbed by slot 0->2 restore");

	/* 2. Batched ExpertSplit (Metal primary [0..2) + CPU worker [2..4)) in non-identity order {1, 0} */
	auto ref = create_cpu_backend();
	CHECK(ref->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
	      ref->alloc_state(64u) == 0, "cpu ref");

	ExpertSlice pri_sl{0u, 2u, false, false};
	ExpertSlice sec_sl{2u, 4u, true,  false};
	auto pri = create_metal_backend(mctx);
	auto sec = create_cpu_backend();
	CHECK(pri->load_model(gguf, cfg, 0u, cfg.n_layers, true, true, pri_sl) == 0 &&
	      pri->alloc_state_slots(64u, 2u) == 0, "pri split");
	CHECK(sec->load_model(gguf, cfg, 0u, cfg.n_layers, false, false, sec_sl) == 0 &&
	      sec->alloc_state_slots(64u, 2u) == 0, "sec split");

	ScopedSharedBuf sh;
	CHECK(sh.init(256u * 1024u), "metal split ScopedSharedBuf");

	auto run_split_layer_slot = [&](uint32_t l, uint32_t slot, uint32_t pos, uint32_t nt) {
		uint32_t rem = 0u;
		CHECK(pri->run_layer_split_moe_begin_slot(l, slot, pos, nt, 2u, 4u, sh.buf(), 0u, 65536u, true, &rem) == 0,
		      "split begin slot");
		if (rem > 0u)
			CHECK(sec->run_moe_experts_from_shared(l, nt, sh.buf(), 0u, 65536u, 131072u, true) == 0, "split sec");
		CHECK(pri->run_layer_split_moe_local(l, nt) == 0 &&
		      pri->run_layer_split_moe_finish(l, nt, sh.buf(), 131072u, rem > 0u, true) == 0, "split finish");
	};

	CHECK(pri->embed_tokens(p0.data(), 3u) == 0, "es p0");
	for (uint32_t l = 0u; l < cfg.n_layers; l++) run_split_layer_slot(l, 0u, 0u, 3u);
	CHECK(pri->embed_tokens(p1.data(), 4u) == 0, "es p1");
	for (uint32_t l = 0u; l < cfg.n_layers; l++) run_split_layer_slot(l, 1u, 0u, 4u);

	const int32_t   bt[2] = {21, 15};
	const BatchItem bi[2] = {{1u, 4u}, {0u, 3u}};
	CHECK(pri->embed_tokens(bt, 2u) == 0, "es batch embed");
	for (uint32_t l = 0u; l < cfg.n_layers; l++) {
		uint32_t rem = 0u;
		CHECK(pri->run_layer_split_moe_begin_batched(l, bi, 2u, 2u, 4u, sh.buf(), 0u, 65536u, true, &rem) == 0,
		      "es batch begin");
		if (rem > 0u)
			CHECK(sec->run_moe_experts_from_shared(l, 2u, sh.buf(), 0u, 65536u, 131072u, true) == 0, "es batch sec");
		CHECK(pri->run_layer_split_moe_local(l, 2u) == 0 &&
		      pri->run_layer_split_moe_finish(l, 2u, sh.buf(), 131072u, rem > 0u, true) == 0, "es batch finish");
	}
	std::vector<float> es_lg(2u * V, 0.0f);
	CHECK(pri->final_norm_and_lm_head(2u, false, es_lg.data()) == 0 && pri->sync() == 0, "es head");

	float max_es = 0.0f;
	for (int i = 0; i < 2; i++) {
		ref->reset_state();
		const auto &pr = (bi[i].slot_id == 0u) ? p0 : p1;
		int32_t tok = bt[i];
		std::vector<float> rl(V, 0.0f);
		CHECK(ref->embed_tokens(pr.data(), static_cast<uint32_t>(pr.size())) == 0 &&
		      ref->run_layer_range(0u, cfg.n_layers, 0u, static_cast<uint32_t>(pr.size())) == 0 &&
		      ref->embed_tokens(&tok, 1u) == 0 &&
		      ref->run_layer_range(0u, cfg.n_layers, static_cast<uint32_t>(pr.size()), 1u) == 0 &&
		      ref->final_norm_and_lm_head(1u, true, rl.data()) == 0, "es ref");
		CHECK(compare_logits_finite(es_lg.data() + static_cast<size_t>(i) * V, rl.data(), V, max_es),
		      "non-finite logit in batched expert-split");
	}
	CHECK(max_es < 1e-4f, "batched expert-split logit error >= 1e-4");
	std::printf("[PASS] metal_snapshot_isolation_and_batched_expert_split: diff_02=%.3e diff_1=%.3e es_err=%.3e\n",
		    diff_02, diff_1, max_es);
}

void test_metal_conv_k_head_dim_quant_and_realloc(macrdna_metal_ctx_t *mctx)
{
	/* 1. DeltaNet conv_k != 4 (conv_k=3 & conv_k=1 where conv_state==nil) + alloc_state_slots grow/shrink */
	for (uint32_t ck : {3u, 1u}) {
		ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen35, 810u + ck, 2u, 2u, false, ck));
		GgufFile gguf;
		std::string err;
		CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
		ModelConfig cfg;
		CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());
		CHECK(cfg.ssm_conv_kernel == ck, "conv_k config check");

		auto ref_cpu = create_cpu_backend();
		auto ref_mtl = create_metal_backend(mctx);
		auto bat     = create_metal_backend(mctx);
		CHECK(ref_cpu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      ref_cpu->alloc_state(64u) == 0, "ck cpu init");
		CHECK(ref_mtl->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      ref_mtl->alloc_state(64u) == 0, "ck mtl init");
		CHECK(bat->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      bat->alloc_state_slots(64u, 4u) == 0 && bat->max_slots() == 4u, "ck bat init");

		std::string lbl_m = "metal qwen35 conv_k=" + std::to_string(ck) + " vs metal-single";
		std::string lbl_c = "metal qwen35 conv_k=" + std::to_string(ck) + " vs cpu-ref";
		/* B>1 tiled matmul vs B==1 float4 matmul can differ by ~2e-5 across FP16 KV boundaries */
		run_multislot_suite(lbl_m.c_str(), *ref_mtl, *bat, cfg, 1e-4f);
		run_multislot_suite(lbl_c.c_str(), *ref_cpu, *bat, cfg, 1e-3f);

		if (ck == 1u) {
			/* Regression check: run_layer_split_moe_begin_batched on dense (!lw.is_moe)
			 * layer must still invalidate h_nextn_tokens_ so export_mtp_hidden recomputes
			 * output_norm instead of exporting stale pre-FFN x_norm_buf_. */
			ScopedSharedBuf sh_a, sh_b;
			CHECK(sh_a.init(65536u) && sh_b.init(65536u), "dense split h_nextn shared buf");
			bat->reset_state();
			ref_mtl->reset_state();
			const int32_t t1 = 9;
			std::vector<float> tmp_lg(cfg.vocab_size, 0.0f);
			/* Embed t1 on both; arm h_nextn_tokens_=1 ONLY on bat via final_norm_and_lm_head
			 * (which does not mutate hidden_buf_). Then run dense layer 0 via split_moe_begin. */
			CHECK(bat->embed_tokens(&t1, 1u) == 0 &&
			      bat->final_norm_and_lm_head(1u, true, tmp_lg.data()) == 0, "arm h_nextn");
			const BatchItem item1[1] = {{1u, 0u}};
			uint32_t rem_a = 99u, rem_b = 99u;
			CHECK(bat->run_layer_split_moe_begin_batched(0u, item1, 1u, 0u, 0u, sh_a.buf(), 0u, 16384u, true, &rem_a) == 0 &&
			      rem_a == 0u, "dense split begin bat");
			CHECK(ref_mtl->embed_tokens(&t1, 1u) == 0 &&
			      ref_mtl->run_layer_split_moe_begin_slot(0u, 0u, 0u, 1u, 0u, 0u, sh_b.buf(), 0u, 16384u, true, &rem_b) == 0 &&
			      rem_b == 0u, "dense split begin ref");
			/* Export post-output_norm hidden from both; must match exactly */
			CHECK(bat->export_mtp_hidden(sh_a.buf(), 32768u, 1u, true) == 0 && bat->sync() == 0 &&
			      ref_mtl->export_mtp_hidden(sh_b.buf(), 32768u, 1u, true) == 0 && ref_mtl->sync() == 0,
			      "export_mtp_hidden after dense split begin");
			struct macrdna_metal_buf_info ia{}, ib{};
			CHECK(macrdna_metal_buf_get_info(sh_a.buf(), &ia) == 0 &&
			      macrdna_metal_buf_get_info(sh_b.buf(), &ib) == 0, "buf info");
			const float *pa = reinterpret_cast<const float *>(static_cast<const uint8_t *>(ia.cpu_ptr) + 32768u);
			const float *pb = reinterpret_cast<const float *>(static_cast<const uint8_t *>(ib.cpu_ptr) + 32768u);
			float h_err = 0.0f;
			CHECK(compare_logits_finite(pa, pb, cfg.d_model, h_err) && h_err <= 1e-6f,
			      "dense split_moe_begin_batched failed to invalidate h_nextn_tokens_");
			std::printf("[PASS] metal_dense_split_moe_begin_invalidates_h_nextn: err=%.3e\n", h_err);
		}

		if (ck == 3u) {
			/* Grow 4 -> 8 slots, run batched decode across high slots {7, 5, 0} */
			CHECK(bat->alloc_state_slots(64u, 8u) == 0 && bat->max_slots() == 8u, "grow 4->8");
			const int32_t t0[3] = {4, 9, 14};
			const BatchItem b0[3] = {{7u, 0u}, {5u, 0u}, {0u, 0u}};
			const int32_t t1[3] = {11, 21, 31};
			const BatchItem b1[3] = {{5u, 1u}, {0u, 1u}, {7u, 1u}};
			const uint32_t V = cfg.vocab_size;
			std::vector<float> lg_grow(3u * V, 0.0f);
			CHECK(bat->embed_tokens(t0, 3u) == 0 &&
			      bat->run_layer_range_batched(0u, cfg.n_layers, b0, 3u) == 0 &&
			      bat->embed_tokens(t1, 3u) == 0 &&
			      bat->run_layer_range_batched(0u, cfg.n_layers, b1, 3u) == 0 &&
			      bat->final_norm_and_lm_head(3u, false, lg_grow.data()) == 0 &&
			      bat->sync() == 0, "grow batched run");

			float grow_err = 0.0f;
			const int32_t seq_for_b1[3][2] = {{9, 11}, {14, 21}, {4, 31}};
			for (int i = 0; i < 3; i++) {
				std::vector<float> rl(V, 0.0f);
				ref_mtl->reset_state();
				CHECK(ref_mtl->embed_tokens(&seq_for_b1[i][0], 1u) == 0 &&
				      ref_mtl->run_layer_range(0u, cfg.n_layers, 0u, 1u) == 0 &&
				      ref_mtl->embed_tokens(&seq_for_b1[i][1], 1u) == 0 &&
				      ref_mtl->run_layer_range(0u, cfg.n_layers, 1u, 1u) == 0 &&
				      ref_mtl->final_norm_and_lm_head(1u, true, rl.data()) == 0 &&
				      ref_mtl->sync() == 0, "grow ref");
				CHECK(compare_logits_finite(lg_grow.data() + static_cast<size_t>(i) * V,
							    rl.data(), V, grow_err),
				      "non-finite logit after grow");
			}
			CHECK(grow_err <= 1e-4f, "grow 4->8 parity exceeded tol");

			/* Shrink 8 -> 2 slots: slot 2 must now be OOB, slots {1, 0} must work cleanly */
			CHECK(bat->alloc_state_slots(32u, 2u) == 0 && bat->max_slots() == 2u, "shrink 8->2");
			const BatchItem oob_after_shrink[1] = {{2u, 0u}};
			CHECK(bat->embed_tokens(t0, 2u) == 0 &&
			      bat->run_layer_range_batched(0u, cfg.n_layers, oob_after_shrink, 1u) == -EINVAL,
			      "slot 2 must be rejected after shrink to 2 slots");
			const BatchItem s2_b0[2] = {{1u, 0u}, {0u, 0u}};
			const int32_t   s2_t0[2] = {6, 12};
			std::vector<float> lg_shrink(2u * V, 0.0f);
			CHECK(bat->embed_tokens(s2_t0, 2u) == 0 &&
			      bat->run_layer_range_batched(0u, cfg.n_layers, s2_b0, 2u) == 0 &&
			      bat->final_norm_and_lm_head(2u, false, lg_shrink.data()) == 0 &&
			      bat->sync() == 0, "shrink batched run");
			float shrink_err = 0.0f;
			for (int i = 0; i < 2; i++) {
				std::vector<float> rl(V, 0.0f);
				ref_mtl->reset_state();
				CHECK(ref_mtl->embed_tokens(&s2_t0[i], 1u) == 0 &&
				      ref_mtl->run_layer_range(0u, cfg.n_layers, 0u, 1u) == 0 &&
				      ref_mtl->final_norm_and_lm_head(1u, true, rl.data()) == 0 &&
				      ref_mtl->sync() == 0, "shrink ref");
				CHECK(compare_logits_finite(lg_shrink.data() + static_cast<size_t>(i) * V,
							    rl.data(), V, shrink_err),
				      "non-finite logit after shrink");
			}
			CHECK(shrink_err <= 1e-4f, "shrink 8->2 parity exceeded tol");
			std::printf("[PASS] metal_alloc_state_slots_grow_shrink (4->8->2): grow_err=%.3e shrink_err=%.3e\n",
				    grow_err, shrink_err);
		}
	}

	/* 2. head_dim = 64 (> 32) + quantized weights (Q4_0, Q8_0, Q4_K) in batched Metal decode */
	const struct { GgmlType qt; const char *name; float cpu_tol; } qcases[] = {
		{GgmlType::Q4_0, "Q4_0", 2e-3f},
		{GgmlType::Q8_0, "Q8_0", 2e-3f},
		{GgmlType::Q4_K, "Q4_K", 2e-3f},
	};
	for (size_t qi = 0u; qi < sizeof(qcases) / sizeof(qcases[0]); qi++) {
		ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen35, 850u + static_cast<uint32_t>(qi),
						    2u, 2u, false, 4u, /*head_dim=*/64u, qcases[qi].qt));
		GgufFile gguf;
		std::string err;
		CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
		ModelConfig cfg;
		CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());
		CHECK(cfg.head_dim == 64u && cfg.d_model == 256u, "hd64 quant cfg check");

		auto ref_cpu = create_cpu_backend();
		auto ref_mtl = create_metal_backend(mctx);
		auto bat     = create_metal_backend(mctx);
		CHECK(ref_cpu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      ref_cpu->alloc_state(64u) == 0, "quant cpu init");
		CHECK(ref_mtl->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      ref_mtl->alloc_state(64u) == 0, "quant mtl init");
		CHECK(bat->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      bat->alloc_state_slots(64u, 4u) == 0, "quant bat init");

		std::string lbl_m = std::string("metal qwen35 hd64 ") + qcases[qi].name + " vs metal-single";
		std::string lbl_c = std::string("metal qwen35 hd64 ") + qcases[qi].name + " vs cpu-ref";
		run_multislot_suite(lbl_m.c_str(), *ref_mtl, *bat, cfg, 2e-4f);
		run_multislot_suite(lbl_c.c_str(), *ref_cpu, *bat, cfg, qcases[qi].cpu_tol);
	}
}

void test_metal_expert_split_fp16_qwen4exp_and_edges(macrdna_metal_ctx_t *mctx)
{
	/* 1. Batched ExpertSplit with FP16 wire (wire_f32=false) on Qwen35Moe & Qwen4Exp (mHC+PLE+QSA) */
	const struct { ArchKind arch; bool wire_f32; const char *label; float tol; } cases[] = {
		{ArchKind::Qwen35Moe, false, "metal_split_moe_qwen35moe_fp16", 3e-3f},
		{ArchKind::Qwen4Exp,  true,  "metal_split_moe_qwen4exp_f32",   2e-4f},
		{ArchKind::Qwen4Exp,  false, "metal_split_moe_qwen4exp_fp16",  3e-3f},
	};

	for (size_t ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
		const auto &tc = cases[ci];
		ScopedTempFile tmp(write_tiny_model(tc.arch, 900u + static_cast<uint32_t>(ci)));
		GgufFile gguf;
		std::string err;
		CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
		ModelConfig cfg;
		CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

		const uint32_t V = cfg.vocab_size;
		auto mono = create_metal_backend(mctx);
		auto pri  = create_metal_backend(mctx);
		auto sec  = create_cpu_backend();

		ExpertSlice pri_sl{0u, 2u, false, false};
		ExpertSlice sec_sl{2u, 4u, true,  false};
		CHECK(mono->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      mono->alloc_state_slots(64u, 3u) == 0, "es mono init");
		CHECK(pri->load_model(gguf, cfg, 0u, cfg.n_layers, true, true, pri_sl) == 0 &&
		      pri->alloc_state_slots(64u, 3u) == 0, "es pri init");
		CHECK(sec->load_model(gguf, cfg, 0u, cfg.n_layers, false, false, sec_sl) == 0 &&
		      sec->alloc_state_slots(64u, 3u) == 0, "es sec init");

		ScopedSharedBuf sh;
		CHECK(sh.init(256u * 1024u), "es shared buf");

		/* Check experts_only_ edge cases on a Metal experts_only backend once */
		if (ci == 0u) {
			auto mtl_sec = create_metal_backend(mctx);
			CHECK(mtl_sec->load_model(gguf, cfg, 0u, cfg.n_layers, false, false, sec_sl) == 0 &&
			      mtl_sec->alloc_state_slots(64u, 2u) == 0, "mtl experts_only init");
			uint32_t rem = 42u;
			CHECK(mtl_sec->run_layer_range_batched(0u, cfg.n_layers, nullptr, 0u) == 0,
			      "experts_only run_layer_range_batched n_items==0 must return 0");
			CHECK(mtl_sec->run_layer_split_moe_begin_batched(0u, nullptr, 0u, 2u, 4u,
									 sh.buf(), 0u, 65536u, false, &rem) == 0 &&
			      rem == 0u,
			      "experts_only split_moe_begin_batched n_items==0 must return 0 & zero rem");
			const BatchItem one[1] = {{0u, 0u}};
			CHECK(mtl_sec->run_layer_range_batched(0u, cfg.n_layers, one, 1u) == -EINVAL,
			      "experts_only run_layer_range_batched n_items>0 must return -EINVAL");
			rem = 13u;
			CHECK(mtl_sec->run_layer_split_moe_begin_batched(0u, one, 1u, 2u, 4u,
									 sh.buf(), 0u, 65536u, false, &rem) == -EINVAL &&
			      rem == 0u,
			      "experts_only split_moe_begin_batched n_items>0 must return -EINVAL & zero rem");
		}

		/* Prefill slots 0 & 2 (len 5 > idx_topk=2 for QSA sparse activation on Qwen4Exp) */
		const std::vector<int32_t> p0 = {3, 7, 11, 15, 19};
		const std::vector<int32_t> p2 = {5, 13, 21, 29, 37, 41};

		auto prefill_both = [&](uint32_t s, const std::vector<int32_t> &pr) {
			const uint32_t n = static_cast<uint32_t>(pr.size());
			CHECK(mono->set_ple_tokens_slot(s, pr.data(), 0u, n) == 0 &&
			      mono->embed_tokens(pr.data(), n) == 0 &&
			      mono->run_layer_range_slot(0u, cfg.n_layers, s, 0u, n) == 0 &&
			      mono->sync() == 0, "mono pf");

			CHECK(pri->set_ple_tokens_slot(s, pr.data(), 0u, n) == 0 &&
			      pri->embed_tokens(pr.data(), n) == 0, "pri pf embed");
			for (uint32_t l = 0u; l < cfg.n_layers; l++) {
				uint32_t rem = 0u;
				CHECK(pri->run_layer_split_moe_begin_slot(
					      l, s, 0u, n, 2u, 4u, sh.buf(), 0u, 65536u, tc.wire_f32, &rem) == 0,
				      "pri pf split begin");
				if (rem > 0u) {
					CHECK(sec->run_moe_experts_from_shared(
						      l, n, sh.buf(), 0u, 65536u, 131072u, tc.wire_f32) == 0,
					      "sec pf split");
				}
				CHECK(pri->run_layer_split_moe_local(l, n) == 0 &&
				      pri->run_layer_split_moe_finish(l, n, sh.buf(), 131072u,
								      rem > 0u, tc.wire_f32) == 0,
				      "pri pf split finish");
			}
			CHECK(pri->sync() == 0, "pri pf sync");
		};
		prefill_both(0u, p0);
		prefill_both(2u, p2);

		/* Batched decode in permuted order {2, 0} */
		const int32_t   bt[2] = {23, 31};
		const BatchItem bi[2] = {{2u, static_cast<uint32_t>(p2.size())},
					 {0u, static_cast<uint32_t>(p0.size())}};
		std::vector<float> mono_lg(2u * V, 0.0f);
		std::vector<float> split_lg(2u * V, 0.0f);

		CHECK(mono->set_ple_tokens_batched(bi, bt, 2u) == 0 &&
		      mono->embed_tokens(bt, 2u) == 0 &&
		      mono->run_layer_range_batched(0u, cfg.n_layers, bi, 2u) == 0 &&
		      mono->final_norm_and_lm_head(2u, false, mono_lg.data()) == 0 &&
		      mono->sync() == 0, "mono batched dec");

		CHECK(pri->set_ple_tokens_batched(bi, bt, 2u) == 0 &&
		      pri->embed_tokens(bt, 2u) == 0, "pri batched embed");
		for (uint32_t l = 0u; l < cfg.n_layers; l++) {
			uint32_t rem = 0u;
			CHECK(pri->run_layer_split_moe_begin_batched(
				      l, bi, 2u, 2u, 4u, sh.buf(), 0u, 65536u, tc.wire_f32, &rem) == 0,
			      "pri batched split begin");
			if (rem > 0u) {
				CHECK(sec->run_moe_experts_from_shared(
					      l, 2u, sh.buf(), 0u, 65536u, 131072u, tc.wire_f32) == 0,
				      "sec batched split");
			}
			CHECK(pri->run_layer_split_moe_local(l, 2u) == 0 &&
			      pri->run_layer_split_moe_finish(l, 2u, sh.buf(), 131072u,
							      rem > 0u, tc.wire_f32) == 0,
			      "pri batched split finish");
		}
		CHECK(pri->final_norm_and_lm_head(2u, false, split_lg.data()) == 0 &&
		      pri->sync() == 0, "pri batched head");

		float max_err = 0.0f;
		CHECK(compare_logits_finite(mono_lg.data(), split_lg.data(), 2u * V, max_err),
		      "non-finite logit in fp16/qwen4exp split-moe");
		CHECK(max_err <= tc.tol, "fp16/qwen4exp split-moe error exceeded tol");
		std::printf("[PASS] %s: max_err=%.3e\n", tc.label, max_err);
	}
}
#endif /* !CINDER_BATCH_TEST_CPU_ONLY */

void test_continuous_batcher_modes_and_cancel(bool cpu_only)
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen35Moe, 808u));
	const std::string &path = tmp.path();
	const GpuChoice pri_gpu = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
	const ExecMode single_mode = cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;

	const std::vector<std::vector<int32_t>> prompts = {
		{3, 7, 11},
		{5, 13, 19, 23, 29},
		{2, 4, 6, 8},
		{10, 15, 20, 25, 30, 35},
	};
	constexpr uint32_t kMaxToks = 6u;

	/* Reference outputs from independent single-request engine */
	std::vector<std::vector<int32_t>> ref_ids(4u);
	{
		EngineOptions ref_opts{};
		ref_opts.mode               = single_mode;
		ref_opts.model_path         = path;
		ref_opts.context_len        = 64u;
		ref_opts.prefill_chunk      = 2u;
		ref_opts.temperature        = 0.0f;
		ref_opts.prefix_cache_slots = 0u;
		DualGpuEngine ref_eng;
		std::string err;
		CHECK(ref_eng.init(ref_opts, &err) == 0, err.c_str());
		for (size_t i = 0u; i < 4u; i++) {
			RunStats st{};
			CHECK(ref_eng.generate(prompts[i], kMaxToks, st, nullptr, &err) == 0, err.c_str());
			ref_ids[i] = st.generated_ids;
		}
	}

	auto run_batch_mode = [&](const char *label, ExecMode mode, GpuChoice first, GpuChoice second,
				  bool force_staged = false) {
		EngineOptions opts{};
		opts.mode               = mode;
		opts.model_path         = path;
		opts.first_gpu          = first;
		opts.second_gpu         = second;
		opts.split_layer        = 1u;
		opts.expert_ratio       = 0.5f;
		opts.wire_f32           = true;
		opts.force_staged       = force_staged;
		opts.context_len        = 64u;
		opts.prefill_chunk      = 2u;
		opts.temperature        = 0.0f;
		opts.max_batch_size     = 4u;
		opts.prefix_cache_slots = 4u;
		opts.prefix_cache_mb    = 64u;

		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(opts, &err) == 0, err.c_str());
		CHECK(eng.max_batch_slots() == 4u, "max_batch_slots must be 4");
		CHECK(eng.options().max_batch_size == 4u, "opts_.max_batch_size synced with effective_slots_");

		std::vector<std::vector<int32_t>> got(4u);
		std::vector<RunStats> stats_out(4u);
		std::vector<bool> done(4u, false);
		std::vector<int> rcs(4u, -1);

		for (size_t i = 0u; i < 4u; i++) {
			BatchSubmitItem item{};
			item.req.prompt_ids = prompts[i];
			item.req.max_tokens = kMaxToks;
			item.on_done = [&, i](int rc, const RunStats &st, const std::string &) {
				rcs[i]       = rc;
				got[i]       = st.generated_ids;
				stats_out[i] = st;
				done[i]      = true;
			};
			CHECK(eng.submit_batch_request(std::move(item)) == 0, "submit batch item");
		}

		uint32_t guard = 0u;
		while (eng.step_batch(&err) && guard++ < 512u) {}
		CHECK(guard < 512u, "batcher loop did not terminate");
		for (size_t i = 0u; i < 4u; i++) {
			CHECK(done[i] && rcs[i] == 0, "batch item failed");
			CHECK(got[i] == ref_ids[i], "batcher greedy tokens diverged from batch=1 ref");
			if (force_staged && mode == ExecMode::ExpertSplit) {
				CHECK(!stats_out[i].shared_zero_copy,
				      "force_staged ExpertSplit must run in staged (!zero_copy) mode");
				CHECK(stats_out[i].expert_split_active_layers > 0u,
				      "force_staged ExpertSplit must exercise remote expert routing");
			}
		}
		std::printf("[PASS] batcher %s (4-slot staggered chunk=2): exact token match\n", label);
	};

	run_batch_mode(cpu_only ? "single-cpu" : "single-metal", single_mode, pri_gpu, pri_gpu);
	run_batch_mode(cpu_only ? "layer-split(Cpu+Cpu)" : "layer-split(Metal+Cpu)",
		       ExecMode::LayerSplit, pri_gpu, GpuChoice::Cpu);
	run_batch_mode(cpu_only ? "expert-split(Cpu+Cpu)" : "expert-split(Metal+Cpu)",
		       ExecMode::ExpertSplit, pri_gpu, GpuChoice::Cpu);
	if (!cpu_only) {
		/* Verify staged (!is_zero_copy) ExpertSplit does NOT clobber CPU-written routes
		 * in both ContinuousBatcher and DualGpuEngine::generate paths. */
		run_batch_mode("expert-split-staged(Metal+Cpu)",
			       ExecMode::ExpertSplit, GpuChoice::Metal, GpuChoice::Cpu,
			       /*force_staged=*/true);

		EngineOptions staged_opts{};
		staged_opts.mode               = ExecMode::ExpertSplit;
		staged_opts.model_path         = path;
		staged_opts.first_gpu          = GpuChoice::Metal;
		staged_opts.second_gpu         = GpuChoice::Cpu;
		staged_opts.expert_ratio       = 0.5f;
		staged_opts.wire_f32           = true;
		staged_opts.force_staged       = true;
		staged_opts.context_len        = 64u;
		staged_opts.prefill_chunk      = 2u;
		staged_opts.temperature        = 0.0f;
		staged_opts.prefix_cache_slots = 0u;
		DualGpuEngine staged_eng;
		std::string err;
		CHECK(staged_eng.init(staged_opts, &err) == 0, err.c_str());
		for (size_t i = 0u; i < 4u; i++) {
			RunStats st{};
			CHECK(staged_eng.generate(prompts[i], kMaxToks, st, nullptr, &err) == 0, err.c_str());
			CHECK(!st.shared_zero_copy, "generate() force_staged must run !zero_copy");
			CHECK(st.expert_split_active_layers > 0u,
			      "generate() force_staged ExpertSplit must exercise remote expert routing");
			CHECK(st.generated_ids == ref_ids[i],
			      "generate() force_staged ExpertSplit tokens diverged from single-metal ref");
		}
		std::printf("[PASS] generate() expert-split-staged(Metal+Cpu): exact token match\n");
	}

	/* Mid-stream cancellation: cancel slot 1 after 2 tokens, verify slots {0,2,3} match ref */
	{
		EngineOptions opts{};
		opts.mode               = single_mode;
		opts.model_path         = path;
		opts.context_len        = 64u;
		opts.prefill_chunk      = 4u;
		opts.temperature        = 0.0f;
		opts.max_batch_size     = 4u;
		opts.prefix_cache_slots = 0u;

		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(opts, &err) == 0, err.c_str());

		std::atomic<bool> cancel_1{false};
		std::vector<RunStats> stats(4u);
		std::vector<bool> done(4u, false);
		uint32_t slot1_toks = 0u;

		for (size_t i = 0u; i < 4u; i++) {
			BatchSubmitItem item{};
			item.req.prompt_ids = prompts[i];
			item.req.max_tokens = kMaxToks;
			if (i == 1u) {
				item.req.cancel_flag = &cancel_1;
				item.on_token = [&](int32_t, const std::string &) {
					if (++slot1_toks >= 2u)
						cancel_1.store(true, std::memory_order_relaxed);
				};
			}
			item.on_done = [&, i](int rc, const RunStats &st, const std::string &) {
				CHECK(rc == 0, "cancel test item rc");
				stats[i] = st;
				done[i]  = true;
			};
			CHECK(eng.submit_batch_request(std::move(item)) == 0, "cancel submit");
		}

		uint32_t guard = 0u;
		while (eng.step_batch(&err) && guard++ < 512u) {}
		CHECK(done[0] && done[1] && done[2] && done[3], "all cancel items done");
		CHECK(stats[1].cancelled && stats[1].generated_tokens < kMaxToks, "slot 1 must be cancelled early");
		CHECK(!stats[0].cancelled && stats[0].generated_ids == ref_ids[0], "slot 0 unperturbed");
		CHECK(!stats[2].cancelled && stats[2].generated_ids == ref_ids[2], "slot 2 unperturbed");
		CHECK(!stats[3].cancelled && stats[3].generated_ids == ref_ids[3], "slot 3 unperturbed");
		std::printf("[PASS] batcher_midstream_cancel_1_of_4 (%s): slot1_toks=%u\n",
			    cpu_only ? "cpu" : "metal", stats[1].generated_tokens);
	}
}

void test_option2_hybrid_speculative_autoswitch(bool cpu_only)
{
	ScopedTempFile target_tmp(write_tiny_model(ArchKind::Qwen35, 910u));
	ScopedTempFile draft_tmp(write_tiny_model(ArchKind::Qwen35, 911u));
	const GpuChoice tgt_gpu = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
	const ExecMode single_mode = cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;

	const std::vector<int32_t> pA = {3, 7, 11, 15};
	const std::vector<int32_t> pB = {5, 13, 19, 23, 29};
	const std::vector<int32_t> pC = {2, 6, 10};

	/* Ground-truth greedy tokens from single-slot target */
	std::vector<int32_t> refA, refB, refC;
	{
		EngineOptions ro{};
		ro.mode               = single_mode;
		ro.model_path         = target_tmp.path();
		ro.context_len        = 64u;
		ro.temperature        = 0.0f;
		ro.prefix_cache_slots = 0u;
		DualGpuEngine reng;
		std::string err;
		CHECK(reng.init(ro, &err) == 0, err.c_str());
		RunStats sA, sB, sC;
		CHECK(reng.generate(pA, 8u, sA, nullptr, &err) == 0 &&
		      reng.generate(pB, 6u, sB, nullptr, &err) == 0 &&
		      reng.generate(pC, 6u, sC, nullptr, &err) == 0, "ref spec generate");
		refA = sA.generated_ids;
		refB = sB.generated_ids;
		refC = sC.generated_ids;
	}

	EngineOptions opts{};
	opts.mode               = ExecMode::Speculative;
	opts.draft_mode         = DraftMode::External;
	opts.model_path         = target_tmp.path();
	opts.draft_model_path   = draft_tmp.path();
	opts.target_gpu         = tgt_gpu;
	opts.draft_gpu          = GpuChoice::Cpu;
	opts.draft_tokens       = 2u;
	opts.context_len        = 64u;
	opts.prefill_chunk      = 16u;
	opts.temperature        = 0.0f;
	opts.max_batch_size     = 4u;
	opts.prefix_cache_slots = 4u;
	opts.prefix_cache_mb    = 64u;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, err.c_str());

	RunStats stA{}, stB{}, stC{};
	bool doneA = false, doneB = false, doneC = false;

	/* 1. Submit solo request A */
	{
		BatchSubmitItem itA{};
		itA.req.prompt_ids = pA;
		itA.req.max_tokens = 8u;
		itA.on_done = [&](int rc, const RunStats &st, const std::string &) {
			CHECK(rc == 0, "A rc");
			stA   = st;
			doneA = true;
		};
		CHECK(eng.submit_batch_request(std::move(itA)) == 0, "submit A");
	}

	/* Step 1 prefills A (solo spec eligible), step 2 runs 1 speculative round on slot 0 */
	CHECK(eng.step_batch(&err), "step 1 (prefill A)");
	CHECK(eng.batch_status().spec_mode_active, "spec_mode_active must be true for solo A");
	CHECK(eng.step_batch(&err), "step 2 (spec round 1 on A)");
	CHECK(!doneA && eng.batch_status().spec_mode_active, "A still solo spec after round 1");

	/* 2. Inject concurrent request B mid-run -> must auto-switch to batched target decode! */
	{
		BatchSubmitItem itB{};
		itB.req.prompt_ids = pB;
		itB.req.max_tokens = 6u;
		itB.on_done = [&](int rc, const RunStats &st, const std::string &) {
			CHECK(rc == 0, "B rc");
			stB   = st;
			doneB = true;
		};
		CHECK(eng.submit_batch_request(std::move(itB)) == 0, "submit B");
	}

	bool saw_batched_non_spec = false;
	uint32_t guard = 0u;
	while (eng.step_batch(&err) && guard++ < 256u) {
		auto bs = eng.batch_status();
		if (bs.active_slots >= 2u && !bs.spec_mode_active)
			saw_batched_non_spec = true;
	}
	CHECK(doneA && doneB, "A and B must both finish");
	CHECK(saw_batched_non_spec, "must observe concurrency>=2 with spec_mode_active==false");
	CHECK(stA.spec_drafted > 0u, "A must have used speculative drafting before switch");
	CHECK(stB.spec_drafted == 0u, "B must have run in batched target decode");
	CHECK(stA.generated_ids == refA, "A greedy tokens must survive spec->batch transition identically");
	CHECK(stB.generated_ids == refB, "B greedy tokens must match batch=1 target");

	/* 3. Now idle: submit solo request C -> must auto-re-engage speculative decoding! */
	{
		BatchSubmitItem itC{};
		itC.req.prompt_ids = pC;
		itC.req.max_tokens = 6u;
		itC.on_done = [&](int rc, const RunStats &st, const std::string &) {
			CHECK(rc == 0, "C rc");
			stC   = st;
			doneC = true;
		};
		CHECK(eng.submit_batch_request(std::move(itC)) == 0, "submit C");
	}
	bool saw_resumed_spec = false;
	guard = 0u;
	while (eng.step_batch(&err) && guard++ < 256u) {
		if (eng.batch_status().spec_mode_active)
			saw_resumed_spec = true;
	}
	CHECK(doneC && saw_resumed_spec && stC.spec_drafted > 0u, "C must re-engage solo speculative mode");
	CHECK(stC.generated_ids == refC, "C greedy tokens must match target");

	std::printf("[PASS] option2_hybrid_speculative_autoswitch (%s): A_drafted=%llu B_drafted=%llu C_drafted=%llu\n",
		    cpu_only ? "cpu" : "metal",
		    static_cast<unsigned long long>(stA.spec_drafted),
		    static_cast<unsigned long long>(stB.spec_drafted),
		    static_cast<unsigned long long>(stC.spec_drafted));
}

/*
 * Tiny Qwen35Moe GGUF with an embedded nextn MTP layer whose target and MTP heads agree strongly on a deterministic
 * 4-token cycle (see write_cycle_model) while keeping non-zero attention / GDN weights, so MTP KV refresh
 * (n_accepted == K) and turn-end boundary_h snapshots are strictly verified against cold single-slot runs.
 */
std::string write_high_accept_mtp_model(uint32_t seed)
{
	return cinder::test_synth::write_cycle_model(seed, 4u, /*with_mtp=*/true, "batch_mtp");
}

void test_option2_native_mtp_and_prefix_cache(bool cpu_only)
{
	ScopedTempFile tmp(write_high_accept_mtp_model(950u));
	const GpuChoice gpu = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;

	EngineOptions opts{};
	opts.mode               = ExecMode::Speculative;
	opts.draft_mode         = DraftMode::Mtp;
	opts.model_path         = tmp.path();
	opts.target_gpu         = gpu;
	opts.draft_gpu          = gpu;
	opts.draft_tokens       = 2u;
	opts.wire_f32           = true;
	opts.context_len        = 64u;
	opts.prefill_chunk      = 3u;
	opts.temperature        = 0.0f;
	opts.dump_logits        = true;
	opts.max_batch_size     = 4u;
	opts.prefix_cache_slots = 8u;
	opts.prefix_cache_mb    = 64u;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, err.c_str());

	auto run_batch_solo = [&](const std::vector<int32_t> &prompt, uint32_t max_toks,
				  uint32_t ckpt_pos, RunStats &out_st) {
		bool done = false;
		int rc_out = -1;
		BatchSubmitItem item{};
		item.req.prompt_ids            = prompt;
		item.req.max_tokens            = max_toks;
		item.req.prefix_checkpoint_pos = ckpt_pos;
		item.on_done = [&](int rc, const RunStats &st, const std::string &) {
			rc_out = rc;
			out_st = st;
			done   = true;
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0, "mtp submit solo");
		uint32_t g = 0u;
		while (eng.step_batch(&err) && g++ < 256u) {}
		CHECK(done && rc_out == 0 && g < 256u, "mtp solo finished cleanly");
	};

	/* 1. Solo multi-round MTP with K=2 hitting n_accepted == K, saving sys + turn-end checkpoints */
	const std::vector<int32_t> turn1_prompt = {3, 4, 5, 6, 7, 8};
	RunStats st1{};
	run_batch_solo(turn1_prompt, 8u, 3u, st1);
	CHECK(st1.spec_rounds >= 2u && st1.spec_accepted == st1.spec_drafted && st1.spec_accepted >= 4u,
	      "MTP solo must hit multi-round n_accepted == K");

	/* Cold DualGpuEngine::generate() reference for turn 1 */
	RunStats ref1{};
	{
		EngineOptions ro = opts;
		ro.max_batch_size     = 1u;
		ro.prefix_cache_slots = 0u;
		DualGpuEngine reng;
		CHECK(reng.init(ro, &err) == 0, err.c_str());
		CHECK(reng.generate(turn1_prompt, 8u, ref1, nullptr, &err) == 0, err.c_str());
	}
	CHECK(st1.generated_ids == ref1.generated_ids, "MTP batcher solo tokens must match generate()");
	CHECK(st1.spec_drafted == ref1.spec_drafted && st1.spec_accepted == ref1.spec_accepted,
	      "MTP batcher solo draft/accept counts must match generate()");
	float err1 = 0.0f;
	CHECK(compare_logits_finite(st1.last_logits.data(), ref1.last_logits.data(),
				    eng.config().vocab_size, err1) && err1 < 1e-4f,
	      "MTP batcher solo logits diverged from generate()");

	/* 2. Turn 2 extends Turn 1's turn-end checkpoint -> verifies cur_mtp_h_offset & MTP KV refresh! */
	std::vector<int32_t> turn2_prompt = turn1_prompt;
	for (size_t i = 0u; i + 1u < st1.generated_ids.size(); i++)
		turn2_prompt.push_back(st1.generated_ids[i]);
	turn2_prompt.push_back(5);
	turn2_prompt.push_back(6);

	RunStats st2_hit{}, st2_cold{};
	run_batch_solo(turn2_prompt, 6u, 0u, st2_hit);
	CHECK(st2_hit.prefix_cache_hit && st2_hit.cached_prompt_tokens == turn2_prompt.size() - 2u,
	      "MTP turn-end PrefixCache hit expected");

	/* Compare Turn 2 cached hit against cold single-slot run */
	{
		EngineOptions ro = opts;
		ro.max_batch_size     = 1u;
		ro.prefix_cache_slots = 0u;
		DualGpuEngine reng;
		CHECK(reng.init(ro, &err) == 0, err.c_str());
		CHECK(reng.generate(turn2_prompt, 6u, st2_cold, nullptr, &err) == 0, err.c_str());
	}
	CHECK(st2_hit.generated_ids == st2_cold.generated_ids &&
	      st2_hit.spec_drafted == st2_cold.spec_drafted &&
	      st2_hit.spec_accepted == st2_cold.spec_accepted,
	      "MTP turn-end PrefixCache hit must match cold run identically");
	float err2 = 0.0f;
	CHECK(compare_logits_finite(st2_hit.last_logits.data(), st2_cold.last_logits.data(),
				    eng.config().vocab_size, err2) && err2 < 1e-4f,
	      "MTP turn-end PrefixCache hit logits diverged from cold run");

	/* 3. Concurrent batch (2 requests sharing Turn 1's sys checkpoint at pos=3) ->
	 *    must transition cleanly to batched target decode AND NOT poison PrefixCache secondary_snap! */
	RunStats stB0{}, stB1{};
	bool doneB0 = false, doneB1 = false;
	const std::vector<int32_t> pB0 = {3, 4, 5, 11, 12};
	const std::vector<int32_t> pB1 = {3, 4, 5, 13, 14};
	{
		BatchSubmitItem it0{}, it1{};
		it0.req.prompt_ids            = pB0;
		it0.req.max_tokens            = 6u;
		it0.req.prefix_checkpoint_pos = 3u; /* re-inserts same sys key with empty secondary_snap! */
		it0.on_done = [&](int rc, const RunStats &st, const std::string &) {
			CHECK(rc == 0, "MTP batch 0 rc");
			stB0 = st; doneB0 = true;
		};
		it1.req.prompt_ids = pB1;
		it1.req.max_tokens = 6u;
		it1.on_done = [&](int rc, const RunStats &st, const std::string &) {
			CHECK(rc == 0, "MTP batch 1 rc");
			stB1 = st; doneB1 = true;
		};
		CHECK(eng.submit_batch_request(std::move(it0)) == 0 &&
		      eng.submit_batch_request(std::move(it1)) == 0, "MTP concurrent submit");
	}
	bool saw_batched = false;
	uint32_t g = 0u;
	while (eng.step_batch(&err) && g++ < 256u) {
		auto bs = eng.batch_status();
		if (bs.active_slots >= 2u && !bs.spec_mode_active)
			saw_batched = true;
	}
	CHECK(doneB0 && doneB1 && saw_batched, "MTP concurrent batch must complete");
	CHECK(stB0.spec_drafted == 0u && stB1.spec_drafted == 0u, "concurrent batch runs target decode");

	/* 4. Resume solo MTP using the sys prefix {3,4,5} -> MUST STILL hit PrefixCache (not poisoned!) */
	const std::vector<int32_t> pResume = {3, 4, 5, 15, 16};
	RunStats stRes{}, stResCold{};
	run_batch_solo(pResume, 6u, 0u, stRes);
	CHECK(stRes.spec_drafted > 0u && stRes.spec_accepted == stRes.spec_drafted,
	      "MTP solo resume must re-engage speculative drafting");
	CHECK(stRes.prefix_cache_hit && stRes.cached_prompt_tokens == 3u,
	      "MTP sys checkpoint must survive concurrent target-only re-insert without poisoning");
	{
		EngineOptions ro = opts;
		ro.max_batch_size     = 1u;
		ro.prefix_cache_slots = 0u;
		DualGpuEngine reng;
		CHECK(reng.init(ro, &err) == 0, err.c_str());
		CHECK(reng.generate(pResume, 6u, stResCold, nullptr, &err) == 0, err.c_str());
	}
	CHECK(stRes.generated_ids == stResCold.generated_ids &&
	      stRes.spec_drafted == stResCold.spec_drafted &&
	      stRes.spec_accepted == stResCold.spec_accepted,
	      "MTP resumed solo run must match cold reference");

	std::printf("[PASS] option2_native_mtp_and_prefix_cache (%s): acc=%llu/%llu err1=%.3e err2=%.3e\n",
		    cpu_only ? "cpu" : "metal",
		    static_cast<unsigned long long>(st1.spec_accepted),
		    static_cast<unsigned long long>(st1.spec_drafted), err1, err2);
}

/*
 * --draft-mode dflash2, --dflash2-model, --draft-hybrid-agree and --no-prompt-copy reach EngineOptions, and a malformed
 * value is refused instead of silently keeping the default.
 */
void test_cli_dflash2_and_hybrid_flags()
{
	auto parse = [](std::vector<std::string> args, EngineOptions &opts) -> int {
		std::vector<char *> argv;
		for (std::string &a : args)
			argv.push_back(a.data());
		cli::EngineCliState st;
		const int argc = static_cast<int>(argv.size());
		for (int i = 0; i < argc; i++) {
			const int rc = cli::try_parse_engine_flag(argc, argv.data(), i, opts, st);
			if (rc != 1)
				return rc;
		}
		return 1;
	};

	EngineOptions def{};
	CHECK(def.draft_mode == DraftMode::External && def.dflash2_model_path.empty() &&
	      def.hybrid_draft.enable_prompt_copy && def.hybrid_draft.copy_agree_tokens == 1u,
	      "hybrid prompt-copy defaults: on, agree 1, no dflash2 checkpoint");

	EngineOptions o{};
	CHECK(parse({"--draft-mode", "dflash2", "--dflash2-model", "/tmp/d2_ckpt", "--draft-hybrid-agree", "3",
		     "--no-prompt-copy"}, o) == 1,
	      "dflash2 + hybrid flags parse");
	CHECK(o.draft_mode == DraftMode::DFlash2 && o.dflash2_model_path == "/tmp/d2_ckpt" &&
	      o.hybrid_draft.copy_agree_tokens == 3u && !o.hybrid_draft.enable_prompt_copy,
	      "dflash2 + hybrid flags land in EngineOptions");

	EngineOptions zero{};
	CHECK(parse({"--draft-hybrid-agree", "0"}, zero) == 1 && zero.hybrid_draft.copy_agree_tokens == 0u &&
	      zero.hybrid_draft.enable_prompt_copy,
	      "--draft-hybrid-agree 0 means 'whenever the copy is longer' and keeps prompt copy on");

	EngineOptions mtp{};
	CHECK(parse({"--draft-mode", "mtp"}, mtp) == 1 && mtp.draft_mode == DraftMode::Mtp, "--draft-mode mtp still parses");

	EngineOptions bad{};
	CHECK(parse({"--draft-mode", "bogus"}, bad) == -1, "unknown --draft-mode is refused");
	CHECK(parse({"--draft-hybrid-agree", "many"}, bad) == -1, "non-numeric --draft-hybrid-agree is refused");
	CHECK(parse({"--draft-hybrid-agree", "-1"}, bad) == -1, "negative --draft-hybrid-agree is refused");
	CHECK(parse({"--draft-hybrid-agree"}, bad) == -1, "--draft-hybrid-agree without a value is refused");
	CHECK(parse({"--dflash2-model"}, bad) == -1, "--dflash2-model without a value is refused");
	CHECK(bad.hybrid_draft.copy_agree_tokens == 1u && bad.dflash2_model_path.empty() &&
	      bad.draft_mode == DraftMode::External,
	      "refused flags leave EngineOptions untouched");

	std::printf("[PASS] cli_dflash2_and_hybrid_flags\n");
}

/*
 * Solo speculative MTP with the MTP block on the target backend (draft_gpu == target_gpu, no separate MTP model) plus the
 * hybrid prompt-copy lookup. The target walks a 32-token cycle and the prompt already holds one full turn of it, so the
 * lookup proposes the next 16 cycle tokens and one verify pass accepts them all. Greedy output must stay exactly the
 * single-backend greedy decode, with and without the lookup, with the prompt computed from scratch and with its prefix
 * restored from the PrefixCache (the lookup still has to see the restored tokens).
 */
void test_mtp_same_gpu_hybrid_prompt_copy(bool cpu_only)
{
	ScopedTempFile tmp(cinder::test_synth::write_cycle_model(951u, 32u, /*with_mtp=*/true, "batch_mtp_hybrid"));
	const GpuChoice gpu = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
	constexpr uint32_t kDraftTokens = 2u;
	constexpr uint32_t kMaxTokens   = 20u;

	std::vector<int32_t> prompt;
	for (int32_t t = 5; t < 37; t++)
		prompt.push_back(t); /* one full turn of the cycle ... */
	for (int32_t t = 5; t < 14; t++)
		prompt.push_back(t); /* ... and the start of the next one: the target continues with token 14 */

	EngineOptions base{};
	base.mode               = ExecMode::Speculative;
	base.draft_mode         = DraftMode::Mtp;
	base.model_path         = tmp.path();
	base.target_gpu         = gpu;
	base.draft_gpu          = gpu;
	base.draft_tokens       = kDraftTokens;
	base.wire_f32           = true;
	base.context_len        = 64u;
	base.prefill_chunk      = 8u;
	base.temperature        = 0.0f;
	base.max_batch_size     = 1u;
	base.prefix_cache_slots = 0u;

	std::string err;
	RunStats ref{};
	{
		EngineOptions ro = base;
		ro.mode = cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;
		DualGpuEngine reng;
		CHECK(reng.init(ro, &err) == 0, err.c_str());
		CHECK(reng.generate(prompt, kMaxTokens, ref, nullptr, &err) == 0, err.c_str());
	}
	CHECK(ref.generated_ids.size() == kMaxTokens && ref.generated_ids[0] == 14 && ref.generated_ids[1] == 15,
	      "the cycle model must keep walking the cycle from the prompt's last token");

	auto run_solo = [&](DualGpuEngine &eng, uint32_t ckpt_pos, RunStats &out) {
		bool done = false;
		int rc_out = -1;
		BatchSubmitItem item{};
		item.req.prompt_ids            = prompt;
		item.req.max_tokens            = kMaxTokens;
		item.req.prefix_checkpoint_pos = ckpt_pos;
		item.on_done = [&](int rc, const RunStats &st, const std::string &) {
			rc_out = rc;
			out    = st;
			done   = true;
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0, "hybrid mtp submit");
		uint32_t g = 0u;
		while (eng.step_batch(&err) && g++ < 256u) {}
		CHECK(done && rc_out == 0 && g < 256u, "hybrid mtp solo finished cleanly");
	};

	/* MTP only: no verify pass is wider than draft_tokens */
	RunStats mtp_only{};
	{
		EngineOptions o = base;
		o.hybrid_draft.enable_prompt_copy = false;
		DualGpuEngine eng;
		CHECK(eng.init(o, &err) == 0, err.c_str());
		run_solo(eng, 0u, mtp_only);
	}
	CHECK(mtp_only.generated_ids == ref.generated_ids, "MTP-only tokens must match the single-backend greedy decode");
	CHECK(mtp_only.spec_rounds > 0u && mtp_only.spec_drafted <= kDraftTokens * mtp_only.spec_rounds &&
	      mtp_only.spec_accepted == mtp_only.spec_drafted,
	      "MTP-only drafts stay within draft_tokens and agree with the target");

	/* Hybrid: the prompt-copy window widens a round beyond draft_tokens and saves rounds */
	RunStats hyb{};
	RunStats hyb_hit{};
	{
		EngineOptions o = base;
		o.prefix_cache_slots = 4u;
		o.prefix_cache_mb    = 16u;
		DualGpuEngine eng;
		CHECK(eng.init(o, &err) == 0, err.c_str());
		run_solo(eng, 36u, hyb);
		CHECK(!hyb.prefix_cache_hit, "first hybrid request is a cold prefill");
		run_solo(eng, 0u, hyb_hit);
		CHECK(hyb_hit.prefix_cache_hit && hyb_hit.cached_prompt_tokens == 36u,
		      "second request restores the checkpoint saved at the 36-token boundary");
	}
	CHECK(hyb.generated_ids == ref.generated_ids, "hybrid tokens must match the single-backend greedy decode");
	CHECK(hyb_hit.generated_ids == ref.generated_ids,
	      "hybrid tokens after a PrefixCache restore must match the single-backend greedy decode");
	for (const RunStats *st : {&hyb, &hyb_hit}) {
		CHECK(st->spec_drafted > kDraftTokens * st->spec_rounds,
		      "some round must verify a prompt-copy window wider than draft_tokens");
		CHECK(st->spec_accepted > kDraftTokens * st->spec_rounds && st->spec_accepted == st->spec_drafted,
		      "the copied cycle tokens must all be accepted");
		CHECK(st->spec_rounds < mtp_only.spec_rounds, "the prompt-copy window must save speculative rounds");
	}

	std::printf("[PASS] mtp_same_gpu_hybrid_prompt_copy (%s): rounds mtp_only=%llu hybrid=%llu restored=%llu "
		    "accepted=%llu/%llu\n",
		    cpu_only ? "cpu" : "metal",
		    static_cast<unsigned long long>(mtp_only.spec_rounds),
		    static_cast<unsigned long long>(hyb.spec_rounds),
		    static_cast<unsigned long long>(hyb_hit.spec_rounds),
		    static_cast<unsigned long long>(hyb.spec_accepted),
		    static_cast<unsigned long long>(hyb.spec_drafted));
}

void test_prefill_progress_and_cache_created(bool cpu_only)
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen35, 960u));

	EngineOptions opts{};
	opts.mode = cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;
	opts.model_path = tmp.path();
	opts.context_len = 32u;
	opts.prefill_chunk = 4u;
	opts.temperature = 0.0f;
	opts.max_batch_size = 2u;
	opts.prefix_cache_slots = 4u;
	opts.prefix_cache_mb = 64u;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, err.c_str());

	struct Progress {
		uint32_t processed, total, cached;
	};
	auto run = [&](const std::vector<int32_t> &prompt, uint32_t ckpt, RunStats &st,
	               std::vector<Progress> &prog) {
		bool done = false;
		BatchSubmitItem item{};
		item.req.prompt_ids = prompt;
		item.req.max_tokens = 2u;
		item.req.temperature = 0.0f;
		item.req.prefix_checkpoint_pos = ckpt;
		item.on_prefill_progress = [&](uint32_t processed, uint32_t total,
		                               uint32_t cached) {
			prog.push_back({processed, total, cached});
		};
		item.on_done = [&](int rc, const RunStats &s, const std::string &) {
			CHECK(rc == 0, "prefill progress request");
			st = s;
			done = true;
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0, "progress submit");
		uint32_t g = 0u;
		while (eng.step_batch(&err) && g++ < 256u) {}
		CHECK(done && g < 256u, "progress drain");
	};

	const std::vector<int32_t> prompt = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39};
	RunStats cold{};
	std::vector<Progress> cold_prog;
	run(prompt, 8u, cold, cold_prog);
	CHECK(!cold.prefix_cache_hit && cold.cached_prompt_tokens == 0u,
	      "first request is a cold prefill");
	CHECK(cold.cache_created_tokens >= 8u,
	      "a stored checkpoint is reported as cache_created_tokens");
	CHECK(cold.cache_created_tokens <= cold.prompt_tokens + cold.generated_tokens,
	      "cache_created_tokens stays bounded");
	CHECK(!cold_prog.empty(), "prefill progress fires after each chunk");
	uint32_t prev = 0u;
	for (const Progress &pr : cold_prog) {
		CHECK(pr.total == prompt.size() && pr.cached == 0u,
		      "cold progress reports total and no cached tokens");
		CHECK(pr.processed > prev && pr.processed <= pr.total,
		      "progress is strictly increasing within the prompt");
		prev = pr.processed;
	}
	CHECK(cold_prog.back().processed == prompt.size(),
	      "the last progress event covers the whole prompt");

	std::vector<int32_t> longer = prompt;
	longer.push_back(43);
	longer.push_back(47);
	RunStats warm{};
	std::vector<Progress> warm_prog;
	run(longer, 0u, warm, warm_prog);
	CHECK(warm.prefix_cache_hit && warm.cached_prompt_tokens > 0u,
	      "second request restores the checkpoint");
	CHECK(!warm_prog.empty() && warm_prog.front().processed == warm.cached_prompt_tokens &&
	              warm_prog.front().cached == warm.cached_prompt_tokens,
	      "a prefix-cache hit emits one progress event with processed == cached");
	CHECK(warm_prog.back().processed == longer.size() &&
	              warm_prog.back().cached == warm.cached_prompt_tokens,
	      "progress after a hit still ends at the full prompt");

	std::printf("[PASS] prefill_progress_and_cache_created (%s): created=%u cold_events=%zu "
	            "warm_events=%zu\n",
	            cpu_only ? "cpu" : "metal", cold.cache_created_tokens, cold_prog.size(),
	            warm_prog.size());
}

void test_batcher_sampling_and_boundaries(bool cpu_only)
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen35, 960u));
	const ExecMode single_mode = cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;

	EngineOptions opts{};
	opts.mode               = single_mode;
	opts.model_path         = tmp.path();
	opts.context_len        = 16u;
	opts.prefill_chunk      = 4u;
	opts.temperature        = 0.0f;
	opts.max_batch_size     = 4u;
	opts.prefix_cache_slots = 4u;
	opts.prefix_cache_mb    = 64u;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, err.c_str());

	const std::vector<int32_t> prompt = {3, 7, 11, 15};

	auto submit_and_drain = [&](GenerateRequest req, RunStats &out_st, int &out_rc,
				    std::string &emitted_text) {
		bool done = false;
		out_rc = -1;
		emitted_text.clear();
		BatchSubmitItem item{};
		item.req = std::move(req);
		item.on_token = [&](int32_t, const std::string &piece) { emitted_text.append(piece); };
		item.on_done  = [&](int rc, const RunStats &st, const std::string &) {
			out_rc = rc;
			out_st = st;
			done   = true;
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0, "edge submit");
		uint32_t g = 0u;
		while (eng.step_batch(&err) && g++ < 256u) {}
		CHECK(done && g < 256u, "edge drain");
	};

	/* 1. Greedy baseline vs subnormal temperature = 1e-40 & NaN temperature */
	RunStats st_greedy{}, st_subnorm{}, st_nan{};
	int rc_g = -1, rc_s = -1, rc_n = -1;
	std::string txt_g, txt_s, txt_n;
	{
		GenerateRequest r{};
		r.prompt_ids  = prompt;
		r.max_tokens  = 5u;
		r.temperature = 0.0f;
		submit_and_drain(r, st_greedy, rc_g, txt_g);
		CHECK(rc_g == 0 && st_greedy.generated_tokens == 5u, "greedy baseline");

		r.temperature = 1e-40f;
		submit_and_drain(r, st_subnorm, rc_s, txt_s);
		CHECK(rc_s == 0 && st_subnorm.generated_ids == st_greedy.generated_ids,
		      "subnormal temperature 1e-40 must match greedy without NaN/inversion");

		r.temperature = std::numeric_limits<float>::quiet_NaN();
		submit_and_drain(r, st_nan, rc_n, txt_n);
		CHECK(rc_n == 0 && st_nan.generated_ids == st_greedy.generated_ids,
		      "NaN temperature must safely fall back to greedy");
	}

	/* 2. StopSequenceFilter match sets stopped_by_sequence & matched_stop */
	{
		std::string stop_seq = eng.tokenizer().decode_token(st_greedy.generated_ids[1]);
		GenerateRequest r{};
		r.prompt_ids   = prompt;
		r.max_tokens   = 5u;
		r.stop_strings = {stop_seq};
		RunStats st_stop{};
		int rc_stop = -1;
		std::string txt_stop;
		submit_and_drain(r, st_stop, rc_stop, txt_stop);
		CHECK(rc_stop == 0 && st_stop.stopped_by_sequence &&
		      st_stop.matched_stop == stop_seq && !st_stop.cancelled &&
		      st_stop.generated_tokens == 2u,
		      "StopSequenceFilter must stop cleanly at matched stop string");
		CHECK(txt_stop.find(stop_seq) == std::string::npos,
		      "emitted text must not contain matched stop string");
	}

	/* 3. max_tokens == 0 completes cleanly with 0 generated tokens */
	{
		GenerateRequest r{};
		r.prompt_ids = {2, 4, 6};
		r.max_tokens = 0u;
		RunStats st0{};
		int rc0 = -1;
		std::string txt0;
		submit_and_drain(r, st0, rc0, txt0);
		CHECK(rc0 == 0 && st0.generated_tokens == 0u && txt0.empty(),
		      "max_tokens == 0 must complete cleanly with 0 tokens");
	}

	/* 4. prompt_len == context_len (16 == 16): must complete with 1st sampled token, no OOB,
	 *    and NOT cache a full-context entry in PrefixCache! */
	{
		eng.clear_prefix_cache();
		GenerateRequest r{};
		r.prompt_ids.assign(16u, 3);
		r.max_tokens = 5u;
		RunStats st_full{};
		int rc_full = -1;
		std::string txt_full;
		submit_and_drain(r, st_full, rc_full, txt_full);
		CHECK(rc_full == 0 && st_full.generated_tokens == 1u,
		      "prompt_len == context_len must emit first sampled token and stop cleanly");
		CHECK(eng.prefix_cache_stats().entries == 0u,
		      "prompt_len == context_len must not be cached in PrefixCache");
	}

	/* 5. Stochastic top_k/top_p multi-slot parity with independent per-slot seeds */
	{
		const std::vector<std::vector<int32_t>> sprompts = {
			{3, 7, 11},
			{3, 7, 11},       /* identical prompt, distinct seed -> verifies per-slot RNG isolation */
			{5, 13, 19, 23},
			{2, 4, 6, 8, 10},
		};
		const uint64_t seeds[4] = {101u, 202u, 303u, 404u};
		constexpr float    kTemp = 0.85f;
		constexpr int32_t  kTopK = 12;
		constexpr float    kTopP = 0.90f;
		constexpr uint32_t kGen  = 6u;

		/* Ground-truth independent single-slot stochastic runs */
		std::vector<std::vector<int32_t>> ref_stoch(4u);
		{
			EngineOptions ro = opts;
			ro.max_batch_size     = 1u;
			ro.prefix_cache_slots = 0u;
			DualGpuEngine reng;
			CHECK(reng.init(ro, &err) == 0, err.c_str());
			for (size_t i = 0u; i < 4u; i++) {
				GenerateRequest gr{};
				gr.prompt_ids  = sprompts[i];
				gr.max_tokens  = kGen;
				gr.temperature = kTemp;
				gr.top_k       = kTopK;
				gr.top_p       = kTopP;
				gr.seed        = seeds[i];
				gr.has_seed    = true;
				RunStats rst{};
				CHECK(reng.generate(gr, rst, nullptr, &err) == 0, err.c_str());
				ref_stoch[i] = rst.generated_ids;
			}
		}

		eng.clear_prefix_cache();
		std::vector<std::vector<int32_t>> got_stoch(4u);
		std::vector<bool> done_s(4u, false);
		std::vector<int> rcs_s(4u, -1);
		for (size_t i = 0u; i < 4u; i++) {
			BatchSubmitItem item{};
			item.req.prompt_ids  = sprompts[i];
			item.req.max_tokens  = kGen;
			item.req.temperature = kTemp;
			item.req.top_k       = kTopK;
			item.req.top_p       = kTopP;
			item.req.seed        = seeds[i];
			item.req.has_seed    = true;
			item.on_done = [&, i](int rc, const RunStats &st, const std::string &) {
				rcs_s[i]     = rc;
				got_stoch[i] = st.generated_ids;
				done_s[i]    = true;
			};
			CHECK(eng.submit_batch_request(std::move(item)) == 0, "stoch batch submit");
		}
		uint32_t g = 0u;
		while (eng.step_batch(&err) && g++ < 256u) {}
		CHECK(g < 256u, "stoch batch drain");
		for (size_t i = 0u; i < 4u; i++) {
			CHECK(done_s[i] && rcs_s[i] == 0, "stoch batch item rc");
			CHECK(got_stoch[i] == ref_stoch[i],
			      "stochastic top_k/top_p batched tokens must match independent per-slot seeded ref");
		}
		CHECK(got_stoch[0] != got_stoch[1],
		      "distinct per-slot seeds on identical prompt must produce independent stochastic draws");
	}

	std::printf("[PASS] batcher_sampling_and_boundaries (%s): subnorm/NaN/stop/max0/full-ctx/stoch-seeds ok\n",
		    cpu_only ? "cpu" : "metal");
}

void test_option2_concurrent_submit_waiters_and_cancel_all(bool cpu_only)
{
	ScopedTempFile target_tmp(write_tiny_model(ArchKind::Qwen35, 970u));
	ScopedTempFile draft_tmp(write_tiny_model(ArchKind::Qwen35, 971u));
	const GpuChoice tgt_gpu = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
	const ExecMode single_mode = cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;

	const std::vector<int32_t> pA = {3, 7, 11, 15};
	std::vector<int32_t> refA;
	{
		EngineOptions ro{};
		ro.mode               = single_mode;
		ro.model_path         = target_tmp.path();
		ro.context_len        = 64u;
		ro.temperature        = 0.0f;
		ro.prefix_cache_slots = 0u;
		DualGpuEngine reng;
		std::string err;
		CHECK(reng.init(ro, &err) == 0, err.c_str());
		RunStats sA;
		CHECK(reng.generate(pA, 8u, sA, nullptr, &err) == 0, err.c_str());
		refA = sA.generated_ids;
	}

	EngineOptions opts{};
	opts.mode               = ExecMode::Speculative;
	opts.draft_mode         = DraftMode::External;
	opts.model_path         = target_tmp.path();
	opts.draft_model_path   = draft_tmp.path();
	opts.target_gpu         = tgt_gpu;
	opts.draft_gpu          = GpuChoice::Cpu;
	opts.draft_tokens       = 2u;
	opts.context_len        = 64u;
	opts.prefill_chunk      = 16u;
	opts.temperature        = 0.0f;
	opts.max_batch_size     = 2u;
	opts.prefix_cache_slots = 0u;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, err.c_str());

	/* 1. External waiter arrives while slot 0 is Decoding in solo spec mode ->
	 *    step_batch(&err, has_external_waiters=true) must disable recurrent_history_mode
	 *    and fall through to target decode cleanly with exact greedy parity! */
	{
		RunStats stA{};
		bool doneA = false;
		BatchSubmitItem itA{};
		itA.req.prompt_ids = pA;
		itA.req.max_tokens = 8u;
		itA.on_done = [&](int rc, const RunStats &st, const std::string &) {
			CHECK(rc == 0, "ext-waiter A rc");
			stA = st; doneA = true;
		};
		CHECK(eng.submit_batch_request(std::move(itA)) == 0, "ext-waiter submit A");
		CHECK(eng.step_batch(&err, false), "prefill A");
		CHECK(eng.batch_status().spec_mode_active, "A solo spec before external waiter");
		CHECK(eng.step_batch(&err, false), "spec round 1 on A");
		CHECK(!doneA && eng.batch_status().spec_mode_active, "A still solo spec");

		/* Now signal has_external_waiters=true even though pending_ is empty */
		CHECK(eng.step_batch(&err, true), "step with external waiter");
		CHECK(!eng.batch_status().spec_mode_active, "spec_mode_active must turn off on external waiter");
		uint32_t g = 0u;
		while (eng.step_batch(&err, false) && g++ < 128u) {}
		CHECK(doneA && stA.generated_ids == refA,
		      "A greedy tokens must match target after external-waiter transition");
	}

	/* 2. Concurrent submit() + cancel_all() stress while stepping -> zero hangs/leaks */
	{
		constexpr int kItems = 12;
		std::atomic<int> done_count{0};
		std::atomic<bool> producer_done{false};
		std::thread producer([&]() {
			for (int i = 0; i < kItems; i++) {
				BatchSubmitItem it{};
				it.req.prompt_ids = {3 + (i % 5), 7, 11};
				it.req.max_tokens = 8u;
				it.on_done = [&](int, const RunStats &, const std::string &) {
					done_count.fetch_add(1, std::memory_order_relaxed);
				};
				(void)eng.submit_batch_request(std::move(it));
				if (i == 3 || i == 8)
					eng.cancel_all_batch_requests();
				usleep(300);
			}
			producer_done.store(true, std::memory_order_release);
		});

		uint32_t g = 0u;
		while ((!producer_done.load(std::memory_order_acquire) ||
			done_count.load(std::memory_order_relaxed) < kItems) && g++ < 2000u) {
			if (!eng.step_batch(&err, false))
				usleep(200);
		}
		producer.join();
		CHECK(done_count.load(std::memory_order_relaxed) == kItems,
		      "every submitted item must invoke on_done across concurrent submit/cancel_all");
	}

	/* 3. Subsequent clean solo request must re-engage spec & match refA identically
	 *    (proving recurrent_history_mode was never leaked!) */
	{
		RunStats stPost{};
		bool donePost = false;
		BatchSubmitItem it{};
		it.req.prompt_ids = pA;
		it.req.max_tokens = 8u;
		it.on_done = [&](int rc, const RunStats &st, const std::string &) {
			CHECK(rc == 0, "post-stress A rc");
			stPost = st; donePost = true;
		};
		CHECK(eng.submit_batch_request(std::move(it)) == 0, "post-stress submit");
		uint32_t g = 0u;
		while (eng.step_batch(&err, false) && g++ < 128u) {}
		CHECK(donePost && stPost.spec_drafted > 0u && stPost.generated_ids == refA,
		      "post-stress solo spec must re-engage cleanly with exact greedy parity");
	}

	std::printf("[PASS] option2_concurrent_submit_waiters_and_cancel_all (%s)\n",
		    cpu_only ? "cpu" : "metal");
}

void test_sampling_edge_cases()
{
	const float kNan  = std::numeric_limits<float>::quiet_NaN();
	const float kPInf = std::numeric_limits<float>::infinity();
	const float kNInf = -std::numeric_limits<float>::infinity();

	/* 1. Temperature predicate */
	CHECK(!is_stochastic_temperature(0.0f) && !is_stochastic_temperature(-1.0f) &&
	      !is_stochastic_temperature(kNan) && !is_stochastic_temperature(kPInf) &&
	      !is_stochastic_temperature(kNInf),
	      "non-positive / non-finite temperatures must not be stochastic");
	CHECK(is_stochastic_temperature(1e-40f) && is_stochastic_temperature(0.8f),
	      "positive finite temperatures must be stochastic");

	/* 2. Null pointer and zero vocab safety */
	std::vector<float> probs;
	std::mt19937_64 rng(42u);
	EngineOptions opts{};
	opts.temperature = 1.0f;
	opts.top_k       = 0u;
	opts.top_p       = 1.0f;
	CHECK(argmax_token(nullptr, 4u) == 0 && argmax_token(nullptr, 0u) == 0,
	      "argmax_token null/zero safety");
	build_filtered_probs(nullptr, 4u, 1.0f, 0u, 1.0f, probs);
	CHECK(probs.size() == 4u && probs[0] == 0.0f && probs[3] == 0.0f,
	      "build_filtered_probs(nullptr) must zero probs safely");
	const float fin4[4] = {1.0f, 5.0f, 2.0f, 3.0f};
	build_filtered_probs(fin4, 0u, 1.0f, 0u, 1.0f, probs);
	CHECK(probs.empty(), "build_filtered_probs(vocab=0) must return empty");
	CHECK(sample_token(nullptr, 4u, opts, rng, &probs) == 0 &&
	      probs.size() == 4u && probs[0] == 0.0f,
	      "sample_token(nullptr) must return 0 with zero probs");

	/* 3. NaN / +Inf / -Inf temperatures fall back to greedy argmax */
	const float bad_temps[5] = {kNan, kPInf, kNInf, 0.0f, -0.5f};
	for (float t : bad_temps) {
		build_filtered_probs(fin4, 4u, t, 0u, 1.0f, probs);
		CHECK(probs.size() == 4u && probs[1] == 1.0f &&
		      probs[0] == 0.0f && probs[2] == 0.0f && probs[3] == 0.0f,
		      "non-stochastic temperature must place mass 1.0 on argmax");
		opts.temperature = t;
		CHECK(sample_token(fin4, 4u, opts, rng) == 1,
		      "sample_token with non-stochastic temperature must return argmax");
	}

	/* 4. +Inf mixed with finite logits must NOT invert to finite logits */
	{
		const float mixed_inf[2] = {-1e30f, kPInf};
		CHECK(argmax_token(mixed_inf, 2u) == 1, "argmax of {-1e30, +Inf} must be 1");
		build_filtered_probs(mixed_inf, 2u, 1.0f, 0u, 1.0f, probs);
		CHECK(probs.size() == 2u && probs[0] == 0.0f && probs[1] == 1.0f,
		      "build_filtered_probs({-1e30, +Inf}) must put mass 1.0 on +Inf entry");
		opts.temperature = 1.0f;
		opts.top_k       = 0u;
		opts.top_p       = 1.0f;
		for (int i = 0; i < 8; i++)
			CHECK(sample_token(mixed_inf, 2u, opts, rng) == 1,
			      "sample_token({-1e30, +Inf}) must always pick +Inf");
	}
	{
		const float multi_inf[4] = {kPInf, 1.0f, kPInf, kNInf};
		build_filtered_probs(multi_inf, 4u, 1.0f, 0u, 1.0f, probs);
		CHECK(std::fabs(probs[0] - 0.5f) < 1e-6f && probs[1] == 0.0f &&
		      std::fabs(probs[2] - 0.5f) < 1e-6f && probs[3] == 0.0f,
		      "multiple +Inf logits must receive uniform mass");
		build_filtered_probs(multi_inf, 4u, 1.0f, 1u, 1.0f, probs);
		CHECK(probs[0] == 1.0f && probs[1] == 0.0f && probs[2] == 0.0f && probs[3] == 0.0f,
		      "multiple +Inf with top_k=1 must keep lowest-index +Inf");
	}

	/* 5. All -Inf and all NaN logits fall back safely to index 0 */
	{
		const float all_ninf[3] = {kNInf, kNInf, kNInf};
		build_filtered_probs(all_ninf, 3u, 1.0f, 0u, 1.0f, probs);
		CHECK(probs[0] == 1.0f && probs[1] == 0.0f && probs[2] == 0.0f,
		      "all -Inf logits must fall back to index 0");

		const float all_nan[3] = {kNan, kNan, kNan};
		build_filtered_probs(all_nan, 3u, 1.0f, 0u, 1.0f, probs);
		CHECK(probs[0] == 1.0f && probs[1] == 0.0f && probs[2] == 0.0f,
		      "all NaN logits must fall back to index 0");

		const float nan_mix[3] = {kNan, kNInf, 2.0f};
		build_filtered_probs(nan_mix, 3u, 1.0f, 0u, 1.0f, probs);
		CHECK(probs[0] == 0.0f && probs[1] == 0.0f && probs[2] == 1.0f,
		      "NaN/-Inf/finite mix must isolate finite entry");
	}

	/* 6. top_k, top_p, and subnormal temperature boundaries */
	{
		const float asc[4] = {0.0f, 1.0f, 2.0f, 3.0f};
		build_filtered_probs(asc, 4u, 1.0f, 1u, 1.0f, probs);
		CHECK(probs[3] == 1.0f && probs[0] == 0.0f && probs[1] == 0.0f && probs[2] == 0.0f,
		      "top_k=1 must select argmax");

		build_filtered_probs(asc, 4u, 1.0f, 2u, 1.0f, probs);
		CHECK(probs[0] == 0.0f && probs[1] == 0.0f && probs[2] > 0.0f && probs[3] > probs[2] &&
		      std::fabs((probs[2] + probs[3]) - 1.0f) < 1e-6f,
		      "top_k=2 must keep top 2 normalized");

		build_filtered_probs(asc, 4u, 1.0f, 0u, 1e-6f, probs);
		CHECK(probs[3] == 1.0f && probs[2] == 0.0f,
		      "tiny top_p must keep at least top-1 token");

		for (float tp : {kNan, -1.0f, 2.0f}) {
			build_filtered_probs(asc, 4u, 1.0f, 0u, tp, probs);
			float s = probs[0] + probs[1] + probs[2] + probs[3];
			CHECK(std::fabs(s - 1.0f) < 1e-6f && probs[0] > 0.0f && probs[3] > probs[2],
			      "out-of-range/NaN top_p must keep full normalized distribution");
		}

		build_filtered_probs(asc, 4u, 1e-40f, 0u, 1.0f, probs);
		CHECK(probs[3] == 1.0f && probs[0] == 0.0f && probs[1] == 0.0f && probs[2] == 0.0f,
		      "subnormal temperature 1e-40 must concentrate mass on argmax without inversion");
	}

	std::printf("[PASS] sampling_edge_cases: temps/null/+Inf/NaN/-Inf/top_k/top_p/subnormal ok\n");
}

void test_batch_cow_prefix_sharing(bool cpu_only)
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen3, 1401u, 2u, 2u, false, 4u, 32u));
	const ExecMode mode = cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;

	/* Shared 48-token prefix (3 full 16-token blocks) + 4 distinct tail tokens each */
	std::vector<int32_t> shared_pfx(48u);
	for (uint32_t i = 0u; i < 48u; i++)
		shared_pfx[i] = static_cast<int32_t>(3u + (i % 37u));

	std::vector<std::vector<int32_t>> prompts(4u);
	for (uint32_t r = 0u; r < 4u; r++) {
		prompts[r] = shared_pfx;
		prompts[r].push_back(static_cast<int32_t>(10u + r * 3u));
		prompts[r].push_back(static_cast<int32_t>(11u + r * 3u));
		prompts[r].push_back(static_cast<int32_t>(12u + r * 3u));
		prompts[r].push_back(static_cast<int32_t>(13u + r * 3u));
	}
	constexpr uint32_t kGen = 8u;

	/* Solo reference runs */
	std::vector<std::vector<int32_t>> ref_ids(4u);
	{
		EngineOptions ro{};
		ro.mode               = mode;
		ro.model_path         = tmp.path();
		ro.context_len        = 128u;
		ro.prefill_chunk      = 64u;
		ro.temperature        = 0.0f;
		ro.prefix_cache_slots = 0u;
		DualGpuEngine reng;
		std::string err;
		CHECK(reng.init(ro, &err) == 0, err.c_str());
		for (uint32_t r = 0u; r < 4u; r++) {
			RunStats st{};
			CHECK(reng.generate(prompts[r], kGen, st, nullptr, &err) == 0, err.c_str());
			ref_ids[r] = st.generated_ids;
		}
	}

	/* 4 concurrent requests in ContinuousBatcher sharing 3 full blocks in VRAM */
	EngineOptions bo{};
	bo.mode               = mode;
	bo.model_path         = tmp.path();
	bo.context_len        = 128u;
	bo.prefill_chunk      = 64u;
	bo.temperature        = 0.0f;
	bo.max_batch_size     = 4u;
	bo.prefix_cache_slots = 0u; /* pure in-VRAM CoW without host-RAM PrefixCache */

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(bo, &err) == 0, err.c_str());

	std::vector<RunStats> stats(4u);
	std::vector<bool>     done(4u, false);
	for (uint32_t r = 0u; r < 4u; r++) {
		BatchSubmitItem item{};
		item.req.prompt_ids = prompts[r];
		item.req.max_tokens = kGen;
		item.on_done = [&, r](int rc, const RunStats &st, const std::string &) {
			CHECK(rc == 0, "CoW batch request failed");
			stats[r] = st;
			done[r]  = true;
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0, "CoW submit");
	}

	uint32_t guard = 0u;
	while (eng.step_batch(&err) && guard++ < 512u) {}
	CHECK(guard < 512u, "CoW batcher did not converge");

	for (uint32_t r = 0u; r < 4u; r++) {
		CHECK(done[r], "CoW request did not finish");
		CHECK(stats[r].generated_ids == ref_ids[r], "CoW greedy tokens diverged from solo ref");
	}
	const KvPoolRuntimeStats kvs = eng.kv_pool_stats();
	CHECK(kvs.pool.shared_block_hits >= 9u,
	      "expected >= 9 in-VRAM CoW shared_block_hits across 4 requests x 3 prefix blocks");
	CHECK(kvs.pool.used_blocks == 0u, "immediate block reclamation must leave used_blocks == 0 after finish");
	CHECK(kvs.pool.warm_blocks >= 3u, "sealed prefix blocks must remain in Warm LRU after finish");

	/* Tight-pool CoW watermark discounting check: 7-block pool (112 tokens) with 52-token
	 * prompts (3 shared blocks + 1 tail = 4 blocks). After slot 0 prefills (used=4, avail=3),
	 * slot 1 shares 3 blocks so need = 1 + 2 = 3 <= avail (3) and must be admitted concurrently
	 * while slot 0 is still decoding (without CoW discounting, 4 + 2 = 6 > 3 would serialize). */
	{
		EngineOptions to = bo;
		to.max_batch_size = 2u;
		to.kv_pool_tokens = 112u; /* 7 blocks */
		DualGpuEngine teng;
		CHECK(teng.init(to, &err) == 0, err.c_str());

		std::vector<RunStats> tstats(2u);
		std::vector<bool> tdone(2u, false);
		{
			BatchSubmitItem item0{};
			item0.req.prompt_ids = prompts[0];
			item0.req.max_tokens = kGen;
			item0.on_done = [&](int rc, const RunStats &st, const std::string &) {
				CHECK(rc == 0, "CoW watermark slot 0 failed");
				tstats[0] = st;
				tdone[0]  = true;
			};
			CHECK(teng.submit_batch_request(std::move(item0)) == 0, "CoW wm submit 0");
		}
		uint32_t g0 = 0u;
		while (teng.batch_status().decoding_slots == 0u && teng.step_batch(&err) && g0++ < 32u) {}
		CHECK(teng.batch_status().decoding_slots == 1u && !tdone[0],
		      "slot 0 must be actively decoding with 3 shared blocks sealed");

		{
			BatchSubmitItem item1{};
			item1.req.prompt_ids = prompts[1];
			item1.req.max_tokens = kGen;
			item1.on_done = [&](int rc, const RunStats &st, const std::string &) {
				CHECK(rc == 0, "CoW watermark slot 1 failed");
				tstats[1] = st;
				tdone[1]  = true;
			};
			CHECK(teng.submit_batch_request(std::move(item1)) == 0, "CoW wm submit 1");
		}
		(void)teng.step_batch(&err);
		CHECK(teng.batch_status().active_slots == 2u,
		      "CoW watermark discounting must admit shared-prefix request concurrently in tight pool");

		uint32_t g1 = 0u;
		while (teng.step_batch(&err) && g1++ < 256u) {}
		CHECK(tdone[0] && tdone[1], "CoW watermark concurrent requests must finish");
		CHECK(tstats[0].generated_ids == ref_ids[0] && tstats[1].generated_ids == ref_ids[1],
		      "CoW watermark concurrent greedy parity");
		CHECK(teng.kv_pool_stats().pool.used_blocks == 0u, "CoW watermark used_blocks == 0 after drain");
	}

	std::printf("[PASS] batch_cow_prefix_sharing (%s): shared_hits=%llu warm=%u used=%u + tight-pool CoW watermark ok\n",
		    cpu_only ? "cpu" : "metal",
		    static_cast<unsigned long long>(kvs.pool.shared_block_hits),
		    kvs.pool.warm_blocks, kvs.pool.used_blocks);
}

void test_batch_forced_preemption(bool cpu_only)
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen3, 1402u, 2u, 2u, false, 4u, 32u));
	const ExecMode mode = cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;

	/* 4 distinct 24-token prompts generating 28 tokens each (52 tokens = 4 blocks each -> 2 concurrent slots need 8 > 6 blocks mid-decode) */
	std::vector<std::vector<int32_t>> prompts(4u);
	for (uint32_t r = 0u; r < 4u; r++) {
		prompts[r].resize(24u);
		for (uint32_t i = 0u; i < 24u; i++)
			prompts[r][i] = static_cast<int32_t>(3u + ((i * 7u + r * 11u + 1u) % 40u));
	}
	constexpr uint32_t kGen = 28u;

	std::vector<std::vector<int32_t>> ref_ids(4u);
	{
		EngineOptions ro{};
		ro.mode               = mode;
		ro.model_path         = tmp.path();
		ro.context_len        = 128u;
		ro.prefill_chunk      = 32u;
		ro.temperature        = 0.0f;
		ro.prefix_cache_slots = 0u;
		DualGpuEngine reng;
		std::string err;
		CHECK(reng.init(ro, &err) == 0, err.c_str());
		for (uint32_t r = 0u; r < 4u; r++) {
			RunStats st{};
			CHECK(reng.generate(prompts[r], kGen, st, nullptr, &err) == 0, err.c_str());
			ref_ids[r] = st.generated_ids;
		}
	}

	EngineOptions bo{};
	bo.mode               = mode;
	bo.model_path         = tmp.path();
	bo.context_len        = 128u;
	bo.prefill_chunk      = 32u;
	bo.temperature        = 0.0f;
	bo.max_batch_size     = 4u;
	bo.kv_pool_tokens     = 96u; /* 6 blocks total across 4 slots */
	bo.prefix_cache_slots = 0u;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(bo, &err) == 0, err.c_str());
	CHECK(eng.kv_pool_stats().pool.total_blocks == 6u, "expected 6 blocks for kv_pool_tokens=96");

	std::vector<RunStats> stats(4u);
	std::vector<bool>     done(4u, false);
	for (uint32_t r = 0u; r < 4u; r++) {
		BatchSubmitItem item{};
		item.req.prompt_ids = prompts[r];
		item.req.max_tokens = kGen;
		item.on_done = [&, r](int rc, const RunStats &st, const std::string &) {
			CHECK(rc == 0, "preemption batch request failed");
			stats[r] = st;
			done[r]  = true;
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0, "preempt submit");
	}

	uint32_t guard = 0u;
	while (eng.step_batch(&err) && guard++ < 1024u) {}
	CHECK(guard < 1024u, "forced preemption batcher did not converge");

	for (uint32_t r = 0u; r < 4u; r++) {
		CHECK(done[r], "forced preemption request did not finish");
		CHECK(stats[r].generated_ids == ref_ids[r],
		      "forced preemption greedy tokens diverged from solo ref");
	}
	const KvPoolRuntimeStats kvs = eng.kv_pool_stats();
	CHECK(kvs.preemptions >= 1u, "expected >= 1 KV preemption under tight 96-token pool");
	CHECK(kvs.pool.used_blocks == 0u, "used_blocks must return to 0 after all requests finish");

	std::printf("[PASS] batch_forced_preemption (%s): preemptions=%llu 4/4 exact greedy parity\n",
		    cpu_only ? "cpu" : "metal",
		    static_cast<unsigned long long>(kvs.preemptions));
}

void test_batch_preempt_cancelled(bool cpu_only)
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen3, 1402u, 2u, 2u, false, 4u, 32u));
	const ExecMode mode = cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;

	std::vector<std::vector<int32_t>> prompts(3u);
	for (uint32_t r = 0u; r < 3u; r++) {
		prompts[r].resize(24u);
		for (uint32_t i = 0u; i < 24u; i++)
			prompts[r][i] = static_cast<int32_t>(3u + ((i * 7u + r * 11u + 1u) % 40u));
	}
	constexpr uint32_t kGen = 28u;

	std::vector<std::vector<int32_t>> ref_ids(3u);
	{
		EngineOptions ro{};
		ro.mode               = mode;
		ro.model_path         = tmp.path();
		ro.context_len        = 128u;
		ro.prefill_chunk      = 32u;
		ro.temperature        = 0.0f;
		ro.prefix_cache_slots = 0u;
		DualGpuEngine reng;
		std::string err;
		CHECK(reng.init(ro, &err) == 0, err.c_str());
		for (uint32_t r = 0u; r < 3u; r++) {
			RunStats st{};
			CHECK(reng.generate(prompts[r], kGen, st, nullptr, &err) == 0, err.c_str());
			ref_ids[r] = st.generated_ids;
		}
	}

	EngineOptions bo{};
	bo.mode               = mode;
	bo.model_path         = tmp.path();
	bo.context_len        = 128u;
	bo.prefill_chunk      = 32u;
	bo.temperature        = 0.0f;
	bo.max_batch_size     = 3u;
	bo.kv_pool_tokens     = 96u; /* 6 blocks: slots 0 & 1 decode concurrently until slot 1 is preempted mid-decode */
	bo.prefix_cache_slots = 0u;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(bo, &err) == 0, err.c_str());

	std::atomic<bool> cancel_1{false};
	std::vector<RunStats> stats(3u);
	std::vector<bool>     done(3u, false);
	uint32_t pending_in_cancel_cb = UINT32_MAX;
	for (uint32_t r = 0u; r < 3u; r++) {
		BatchSubmitItem item{};
		item.req.prompt_ids = prompts[r];
		item.req.max_tokens = kGen;
		if (r == 1u)
			item.req.cancel_flag = &cancel_1;
		item.on_done = [&, r](int rc, const RunStats &st, const std::string &) {
			CHECK(rc == 0, "preempt-cancel request rc");
			stats[r] = st;
			done[r]  = true;
			if (r == 1u)
				pending_in_cancel_cb = eng.batch_status().pending_slots;
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0, "preempt-cancel submit");
	}

	bool cancelled_while_preempted = false;
	uint32_t guard = 0u;
	while (eng.step_batch(&err) && guard++ < 512u) {
		if (!cancelled_while_preempted &&
		    eng.kv_pool_stats().preemptions >= 1u &&
		    eng.batch_status().pending_slots >= 2u && !done[1]) {
			const uint32_t pending_before = eng.batch_status().pending_slots;
			cancel_1.store(true, std::memory_order_relaxed);
			cancelled_while_preempted = true;
			/* Next step must immediately sweep slot 1 out of preempted_ and update gauges BEFORE on_done */
			(void)eng.step_batch(&err);
			CHECK(done[1] && stats[1].cancelled,
			      "preempted request must complete immediately as cancelled on next sweep");
			CHECK(pending_in_cancel_cb < pending_before,
			      "sweep_cancelled() must update pending_slots gauge before invoking preempted on_done");
		}
	}
	CHECK(cancelled_while_preempted, "test must observe mid-decode preemption before cancelling");
	CHECK(done[0] && done[1] && done[2], "all requests must complete");
	CHECK(stats[1].cancelled, "slot 1 must be marked cancelled");
	CHECK(!stats[0].cancelled && stats[0].generated_ids == ref_ids[0], "slot 0 greedy parity");
	CHECK(!stats[2].cancelled && stats[2].generated_ids == ref_ids[2], "slot 2 greedy parity");
	CHECK(eng.kv_pool_stats().pool.used_blocks == 0u, "used_blocks must be 0 after drain");

	std::printf("[PASS] batch_preempt_cancelled (%s): preemptions=%llu cancelled-in-preempted ok\n",
		    cpu_only ? "cpu" : "metal",
		    static_cast<unsigned long long>(eng.kv_pool_stats().preemptions));
}

void test_batch_layersplit_hybrid_preemption(bool cpu_only)
{
	/* Hybrid Qwen35: layer 0 = DeltaNet linear (primary), layer 1 = FullAttention (secondary) */
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen35, 1404u, 2u, 2u, false, 4u, 32u));

	std::vector<std::vector<int32_t>> prompts(4u);
	for (uint32_t r = 0u; r < 4u; r++) {
		prompts[r].resize(24u);
		for (uint32_t i = 0u; i < 24u; i++)
			prompts[r][i] = static_cast<int32_t>(3u + ((i * 9u + r * 7u + 2u) % 40u));
	}
	constexpr uint32_t kGen = 28u;

	EngineOptions base{};
	base.mode               = ExecMode::LayerSplit;
	base.model_path         = tmp.path();
	base.split_layer        = 1u;
	base.first_gpu          = GpuChoice::Cpu;
	base.second_gpu         = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
	base.wire_f32           = true;
	base.context_len        = 128u;
	base.prefill_chunk      = 32u;
	base.temperature        = 0.0f;
	base.prefix_cache_slots = 0u;

	std::vector<std::vector<int32_t>> ref_ids(4u);
	{
		DualGpuEngine reng;
		std::string err;
		CHECK(reng.init(base, &err) == 0, err.c_str());
		for (uint32_t r = 0u; r < 4u; r++) {
			RunStats st{};
			CHECK(reng.generate(prompts[r], kGen, st, nullptr, &err) == 0, err.c_str());
			ref_ids[r] = st.generated_ids;
		}
	}

	EngineOptions bo = base;
	bo.max_batch_size = 4u;
	bo.kv_pool_tokens = 96u; /* 6 blocks total across 4 hybrid LayerSplit slots */

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(bo, &err) == 0, err.c_str());
	CHECK(eng.kv_pool_stats().pool.total_blocks == 6u, "LayerSplit hybrid pool blocks == 6");

	std::vector<RunStats> stats(4u);
	std::vector<bool>     done(4u, false);
	for (uint32_t r = 0u; r < 4u; r++) {
		BatchSubmitItem item{};
		item.req.prompt_ids = prompts[r];
		item.req.max_tokens = kGen;
		item.on_done = [&, r](int rc, const RunStats &st, const std::string &) {
			CHECK(rc == 0, "LayerSplit hybrid preemption request failed");
			stats[r] = st;
			done[r]  = true;
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0, "LS hybrid submit");
	}

	uint32_t guard = 0u;
	while (eng.step_batch(&err) && guard++ < 1024u) {}
	CHECK(guard < 1024u, "LayerSplit hybrid preemption did not converge");

	for (uint32_t r = 0u; r < 4u; r++) {
		CHECK(done[r], "LS hybrid request did not finish");
		CHECK(stats[r].generated_ids == ref_ids[r],
		      "LayerSplit hybrid preemption greedy tokens diverged from solo ref");
	}
	const KvPoolRuntimeStats kvs = eng.kv_pool_stats();
	CHECK(kvs.preemptions >= 1u, "expected >= 1 preemption in LayerSplit hybrid test");
	CHECK(kvs.pool.used_blocks == 0u, "LayerSplit hybrid used_blocks must be 0 after drain");

	std::printf("[PASS] batch_layersplit_hybrid_preemption (%s): preemptions=%llu 4/4 exact greedy parity\n",
		    cpu_only ? "cpu" : "metal",
		    static_cast<unsigned long long>(kvs.preemptions));
}

void test_batch_oversized_prompt_enospc(bool cpu_only)
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen3, 1405u, 2u, 2u, false, 4u, 32u));
	EngineOptions bo{};
	bo.mode               = cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;
	bo.model_path         = tmp.path();
	bo.context_len        = 128u;
	bo.prefill_chunk      = 32u;
	bo.temperature        = 0.0f;
	bo.max_batch_size     = 2u;
	bo.kv_pool_tokens     = 32u; /* 2 blocks total */
	bo.prefix_cache_slots = 0u;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(bo, &err) == 0, err.c_str());

	/* 40-token prompt needs 3 blocks > 2 total_blocks -> immediate -ENOSPC */
	int bad_rc = 0;
	std::string bad_err;
	bool bad_done = false;
	{
		BatchSubmitItem item{};
		item.req.prompt_ids.assign(40u, 5);
		item.req.max_tokens = 4u;
		item.on_done = [&](int rc, const RunStats &, const std::string &e) {
			bad_rc   = rc;
			bad_err  = e;
			bad_done = true;
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0, "oversized submit");
	}
	uint32_t guard = 0u;
	while (eng.step_batch(&err) && guard++ < 64u) {}
	CHECK(bad_done && bad_rc == -ENOSPC && bad_err.find("kv-pool-tokens") != std::string::npos,
	      "oversized prompt must fail immediately with -ENOSPC");

	/* Subsequent valid 20-token prompt (2 blocks <= 2) must still succeed */
	int ok_rc = -1;
	bool ok_done = false;
	RunStats ok_st{};
	{
		BatchSubmitItem item{};
		item.req.prompt_ids.assign(20u, 6);
		item.req.max_tokens = 4u;
		item.on_done = [&](int rc, const RunStats &st, const std::string &) {
			ok_rc   = rc;
			ok_st   = st;
			ok_done = true;
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0, "followup submit");
	}
	guard = 0u;
	while (eng.step_batch(&err) && guard++ < 64u) {}
	CHECK(ok_done && ok_rc == 0 && ok_st.generated_tokens == 4u,
	      "subsequent valid prompt after -ENOSPC rejection must succeed");

	/* Active-slot head-of-line check (prior_active > 0): oversized prompt must be rejected
	 * immediately with -ENOSPC without stalling a valid follow-up request behind it. */
	{
		EngineOptions ao = bo;
		ao.max_batch_size = 3u;
		ao.kv_pool_tokens = 96u; /* 6 blocks total */
		DualGpuEngine aeng;
		CHECK(aeng.init(ao, &err) == 0, err.c_str());

		bool a_done = false, b_done = false, c_done = false;
		int  a_rc = -1, b_rc = 0, c_rc = -1;
		RunStats a_st{}, c_st{};
		{
			BatchSubmitItem item_a{};
			item_a.req.prompt_ids.assign(16u, 5);
			item_a.req.max_tokens = 12u;
			item_a.on_done = [&](int rc, const RunStats &st, const std::string &) {
				a_rc = rc; a_st = st; a_done = true;
			};
			CHECK(aeng.submit_batch_request(std::move(item_a)) == 0, "hol submit A");
		}
		uint32_t g0 = 0u;
		while (aeng.batch_status().decoding_slots == 0u && aeng.step_batch(&err) && g0++ < 16u) {}
		CHECK(aeng.batch_status().active_slots == 1u && !a_done, "A must be actively decoding");

		{
			BatchSubmitItem item_b{};
			item_b.req.prompt_ids.assign(100u, 7); /* 7 blocks > 6 total_blocks */
			item_b.req.max_tokens = 4u;
			item_b.on_done = [&](int rc, const RunStats &, const std::string &) {
				b_rc = rc; b_done = true;
			};
			CHECK(aeng.submit_batch_request(std::move(item_b)) == 0, "hol submit oversized B");
		}
		{
			BatchSubmitItem item_c{};
			item_c.req.prompt_ids.assign(16u, 8); /* 1 block + 2 headroom <= 5 avail */
			item_c.req.max_tokens = 8u;
			item_c.on_done = [&](int rc, const RunStats &st, const std::string &) {
				c_rc = rc; c_st = st; c_done = true;
			};
			CHECK(aeng.submit_batch_request(std::move(item_c)) == 0, "hol submit valid C");
		}

		(void)aeng.step_batch(&err);
		CHECK(b_done && b_rc == -ENOSPC && !a_done,
		      "oversized prompt B must fail immediately with -ENOSPC while A is active");
		CHECK(aeng.batch_status().active_slots == 2u,
		      "valid follow-up prompt C must be admitted immediately without head-of-line blocking");

		uint32_t g1 = 0u;
		while (aeng.step_batch(&err) && g1++ < 128u) {}
		CHECK(a_done && a_rc == 0 && a_st.generated_tokens == 12u, "A completed cleanly");
		CHECK(c_done && c_rc == 0 && c_st.generated_tokens == 8u, "C completed cleanly");
		CHECK(aeng.kv_pool_stats().pool.used_blocks == 0u, "used_blocks == 0 after drain");
	}

	std::printf("[PASS] batch_oversized_prompt_enospc (%s): idle + active prior_active>0 -ENOSPC ok\n",
		    cpu_only ? "cpu" : "metal");
}

void test_generate_kv_pool_cap_and_cleanup(bool cpu_only)
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen3, 1409u, 2u, 2u, false, 4u, 32u));
	std::vector<int32_t> prompt_24(24u);
	for (uint32_t i = 0u; i < 24u; i++)
		prompt_24[i] = static_cast<int32_t>(3u + (i % 35u));
	std::vector<int32_t> prompt_40(40u, 5);

	auto check_mode = [&](const char *label, ExecMode mode) {
		EngineOptions opts{};
		opts.mode               = mode;
		opts.model_path         = tmp.path();
		opts.context_len        = 128u;
		opts.kv_pool_tokens     = 32u; /* 2 blocks = 32 tokens < context_len */
		opts.prefill_chunk      = 32u;
		opts.temperature        = 0.0f;
		opts.max_batch_size     = 1u;
		opts.prefix_cache_slots = 0u;
		if (mode == ExecMode::LayerSplit) {
			opts.split_layer = 1u;
			opts.first_gpu   = GpuChoice::Cpu;
			opts.second_gpu  = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
			opts.wire_f32    = true;
		} else if (mode == ExecMode::PrefillDecode) {
			opts.prefill_gpu = GpuChoice::Cpu;
			opts.decode_gpu  = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
		}

		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(opts, &err) == 0, err.c_str());
		CHECK(eng.effective_kv_seq_limit() == 32u, label);

		RunStats st{};
		uint32_t max_seen_used = 0u;
		int rc = eng.generate(
			prompt_24, 20u, st,
			[&](int32_t, const std::string &) {
				max_seen_used = std::max(max_seen_used, eng.kv_pool_stats().pool.used_blocks);
			},
			&err);
		CHECK(rc == 0, err.c_str());
		CHECK(st.generated_tokens >= 1u && st.generated_tokens <= 9u,
		      "generate() must stop cleanly at effective_kv_seq_limit (pos <= 32) without -ENOSPC");
		CHECK(max_seen_used >= 2u, "live kv_pool_stats must report used_blocks > 0 during generate()");
		CHECK(eng.kv_pool_stats().pool.used_blocks == 0u,
		      "generate() exit guard must reset slot 0 so idle used_blocks returns to 0");

		RunStats bad_st{};
		int bad_rc = eng.generate(prompt_40, 4u, bad_st, nullptr, &err);
		CHECK(bad_rc == -ENOSPC, "generate() oversized prompt must return -ENOSPC");
		CHECK(eng.kv_pool_stats().pool.used_blocks == 0u, "used_blocks stays 0 after -ENOSPC");
	};

	check_mode("single", cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal);
	check_mode("layer-split", ExecMode::LayerSplit);
	check_mode("prefill-decode", ExecMode::PrefillDecode);

	std::printf("[PASS] generate_kv_pool_cap_and_cleanup (%s): single/layer-split/prefill-decode ok\n",
		    cpu_only ? "cpu" : "metal");
}

void test_batch_hybrid_cow_prefix_cache(bool cpu_only)
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen35, 1406u, 2u, 2u, false, 4u, 32u));
	const ExecMode mode = cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;

	std::vector<int32_t> shared_pfx(48u);
	for (uint32_t i = 0u; i < 48u; i++)
		shared_pfx[i] = static_cast<int32_t>(3u + ((i * 3u + 1u) % 39u));

	std::vector<std::vector<int32_t>> prompts(3u);
	for (uint32_t r = 0u; r < 3u; r++) {
		prompts[r] = shared_pfx;
		for (uint32_t t = 0u; t < 6u; t++)
			prompts[r].push_back(static_cast<int32_t>(10u + r * 5u + t));
	}
	constexpr uint32_t kGen = 8u;

	std::vector<std::vector<int32_t>> ref_ids(3u);
	{
		EngineOptions ro{};
		ro.mode               = mode;
		ro.model_path         = tmp.path();
		ro.context_len        = 128u;
		ro.prefill_chunk      = 64u;
		ro.temperature        = 0.0f;
		ro.prefix_cache_slots = 0u;
		DualGpuEngine reng;
		std::string err;
		CHECK(reng.init(ro, &err) == 0, err.c_str());
		for (uint32_t r = 0u; r < 3u; r++) {
			RunStats st{};
			CHECK(reng.generate(prompts[r], kGen, st, nullptr, &err) == 0, err.c_str());
			ref_ids[r] = st.generated_ids;
		}
	}

	EngineOptions bo{};
	bo.mode               = mode;
	bo.model_path         = tmp.path();
	bo.context_len        = 128u;
	bo.prefill_chunk      = 64u;
	bo.temperature        = 0.0f;
	bo.max_batch_size     = 4u;
	bo.prefix_cache_slots = 4u;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(bo, &err) == 0, err.c_str());

	std::vector<RunStats> stats(3u);
	std::vector<bool>     done(3u, false);

	/* Request 0 populates PrefixCache at checkpoint 48 and seals 3 full CoW KV blocks */
	{
		BatchSubmitItem item{};
		item.req.prompt_ids            = prompts[0];
		item.req.max_tokens            = kGen;
		item.req.prefix_checkpoint_pos = 48u;
		item.on_done = [&](int rc, const RunStats &st, const std::string &) {
			CHECK(rc == 0, "hybrid CoW warmup failed");
			stats[0] = st;
			done[0]  = true;
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0, "hybrid CoW submit 0");
	}
	uint32_t guard = 0u;
	while (eng.step_batch(&err) && guard++ < 256u) {}
	CHECK(done[0] && stats[0].generated_ids == ref_ids[0], "hybrid CoW warmup parity");
	CHECK(eng.kv_pool_stats().pool.warm_blocks >= 3u, "warmup must leave >= 3 warm CoW blocks");

	/* Requests 1 & 2 concurrently hit PrefixCache AND pin the 3 warm blocks via skip_kv_blocks */
	for (uint32_t r = 1u; r < 3u; r++) {
		BatchSubmitItem item{};
		item.req.prompt_ids            = prompts[r];
		item.req.max_tokens            = kGen;
		item.req.prefix_checkpoint_pos = 48u;
		item.on_done = [&, r](int rc, const RunStats &st, const std::string &) {
			CHECK(rc == 0, "hybrid CoW hit request failed");
			stats[r] = st;
			done[r]  = true;
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0, "hybrid CoW submit hit");
	}
	guard = 0u;
	while (eng.step_batch(&err) && guard++ < 256u) {}

	for (uint32_t r = 0u; r < 3u; r++) {
		CHECK(done[r], "hybrid CoW request did not finish");
		CHECK(stats[r].generated_ids == ref_ids[r], "hybrid CoW + PrefixCache greedy parity");
	}
	CHECK(stats[1].prefix_cache_hit && stats[1].cached_prompt_tokens == 48u,
	      "request 1 must hit hybrid PrefixCache at 48 tokens");
	CHECK(stats[2].prefix_cache_hit && stats[2].cached_prompt_tokens == 48u,
	      "request 2 must hit hybrid PrefixCache at 48 tokens");
	const KvPoolRuntimeStats kvs = eng.kv_pool_stats();
	CHECK(kvs.pool.shared_block_hits >= 6u,
	      "hybrid PrefixCache + skip_kv_blocks must record >= 6 CoW shared_block_hits");
	CHECK(kvs.pool.used_blocks == 0u, "hybrid CoW used_blocks must be 0 after drain");

	std::printf("[PASS] batch_hybrid_cow_prefix_cache (%s): shared_hits=%llu 3/3 exact parity\n",
		    cpu_only ? "cpu" : "metal",
		    static_cast<unsigned long long>(kvs.pool.shared_block_hits));
}

void test_batch_speculative_cow_rejected_draft_isolation(bool cpu_only)
{
	/* Distinct target vs draft seeds guarantee frequent draft rejections across 16-token boundaries */
	ScopedTempFile target_tmp(write_tiny_model(ArchKind::Qwen3, 1407u, 2u, 2u, false, 4u, 32u));
	ScopedTempFile draft_tmp(write_tiny_model(ArchKind::Qwen3, 1408u, 2u, 2u, false, 4u, 32u));
	const GpuChoice gpu = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;

	EngineOptions so{};
	so.mode               = ExecMode::Speculative;
	so.draft_mode         = DraftMode::External;
	so.model_path         = target_tmp.path();
	so.draft_model_path   = draft_tmp.path();
	so.target_gpu         = gpu;
	so.draft_gpu          = gpu;
	so.draft_tokens       = 4u;
	so.context_len        = 128u;
	so.prefill_chunk      = 32u;
	so.temperature        = 0.0f;
	so.max_batch_size     = 2u;
	so.prefix_cache_slots = 0u;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(so, &err) == 0, err.c_str());

	std::vector<int32_t> prompt0(12u);
	for (uint32_t i = 0u; i < 12u; i++)
		prompt0[i] = static_cast<int32_t>(3u + i * 2u);

	auto run_one = [&](const std::vector<int32_t> &p, uint32_t max_toks, RunStats &out) {
		out = RunStats{};
		bool done = false;
		BatchSubmitItem item{};
		item.req.prompt_ids = p;
		item.req.max_tokens = max_toks;
		item.on_done = [&](int rc, const RunStats &st, const std::string &e) {
			CHECK(rc == 0, e.c_str());
			out  = st;
			done = true;
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0, "spec CoW submit");
		uint32_t g = 0u;
		while (eng.step_batch(&err) && g++ < 256u) {}
		CHECK(done, "spec CoW request did not finish");
	};

	RunStats st0{};
	run_one(prompt0, 24u, st0);
	CHECK(st0.spec_rounds >= 1u && st0.spec_drafted > st0.spec_accepted,
	      "speculative CoW test must exercise rejected drafts across block boundaries");
	CHECK(st0.generated_ids.size() >= 20u, "need >= 20 generated tokens to seal 2 full blocks");
	CHECK(eng.kv_pool_stats().pool.used_blocks == 0u, "used_blocks == 0 after spec request");

	/* Probe 1: corrupt token at pos 15 (end of block 0) -> must NOT match any CoW block */
	std::vector<int32_t> bad_prompt = prompt0;
	bad_prompt.push_back(st0.generated_ids[0]);
	bad_prompt.push_back(st0.generated_ids[1]);
	bad_prompt.push_back(st0.generated_ids[2]);
	const int32_t wrong_tok = static_cast<int32_t>(3u + ((st0.generated_ids[3] + 7) % 40));
	bad_prompt.push_back(wrong_tok == st0.generated_ids[3] ? (wrong_tok + 1) : wrong_tok);
	for (uint32_t k = 0u; k < 4u; k++)
		bad_prompt.push_back(static_cast<int32_t>(10u + k));
	RunStats st_bad{};
	run_one(bad_prompt, 4u, st_bad);
	CHECK(!st_bad.prefix_cache_hit && st_bad.cached_prompt_tokens == 0u,
	      "divergent/rejected token at block boundary must never match CoW hash table");

	/* Probe 2: exact accepted trajectory (32 accepted prefix tokens = 2 full blocks) + 4 new tokens */
	std::vector<int32_t> good_prompt = prompt0;
	for (uint32_t i = 0u; i < 20u; i++)
		good_prompt.push_back(st0.generated_ids[i]);
	for (uint32_t k = 0u; k < 4u; k++)
		good_prompt.push_back(static_cast<int32_t>(20u + k));
	RunStats st_good{};
	run_one(good_prompt, 6u, st_good);
	CHECK(st_good.prefix_cache_hit && st_good.cached_prompt_tokens == 32u,
	      "verified accepted speculative blocks must be sealed and CoW-reusable (32 tokens)");

	/* Verify exact greedy parity of Probe 2 against clean non-speculative reference */
	{
		EngineOptions ro{};
		ro.mode               = cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;
		ro.model_path         = target_tmp.path();
		ro.context_len        = 128u;
		ro.prefill_chunk      = 32u;
		ro.temperature        = 0.0f;
		ro.prefix_cache_slots = 0u;
		DualGpuEngine reng;
		CHECK(reng.init(ro, &err) == 0, err.c_str());
		RunStats ref_st{};
		CHECK(reng.generate(good_prompt, 6u, ref_st, nullptr, &err) == 0, err.c_str());
		CHECK(st_good.generated_ids == ref_st.generated_ids,
		      "speculative CoW-reused continuation must match non-speculative greedy reference");
	}
	CHECK(eng.kv_pool_stats().pool.used_blocks == 0u, "used_blocks == 0 after spec CoW probes");

	std::printf("[PASS] batch_speculative_cow_rejected_draft_isolation (%s): rejected=%llu accepted_cow=32 parity ok\n",
		    cpu_only ? "cpu" : "metal",
		    static_cast<unsigned long long>(st0.spec_drafted - st0.spec_accepted));
}

void test_unified_prefill_decode_step_and_busy_guard(bool cpu_only)
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen35, 31337u));

	const std::vector<int32_t> short_prompt = {1, 2, 3, 4};
	const std::vector<int32_t> long_prompt  = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
	std::string err;

	/* Reference single-device outputs */
	RunStats ref_short{}, ref_long{};
	{
		EngineOptions ro{};
		ro.mode               = cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;
		ro.model_path         = tmp.path();
		ro.context_len        = 64u;
		ro.prefill_chunk      = 4u;
		ro.temperature        = 0.0f;
		ro.prefix_cache_slots = 0u;
		DualGpuEngine reng;
		CHECK(reng.init(ro, &err) == 0, err.c_str());
		CHECK(reng.generate(short_prompt, 5u, ref_short, nullptr, &err) == 0, err.c_str());
		CHECK(reng.generate(long_prompt, 5u, ref_long, nullptr, &err) == 0, err.c_str());
	}

	/* 1. PrefillDecode directly via submit_batch_request() + step_batch() (overlapped & chunked) */
	{
		EngineOptions opts{};
		opts.mode               = ExecMode::PrefillDecode;
		opts.model_path         = tmp.path();
		opts.prefill_gpu        = GpuChoice::Cpu;
		opts.decode_gpu         = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
		opts.context_len        = 64u;
		opts.prefill_chunk      = 4u;
		opts.temperature        = 0.0f;
		opts.prefix_cache_slots =
			4u; /* enabled in PrefillDecode; pd_min_prompt_tokens == 0 forces offload */
		opts.max_batch_size = 4u;

		/* Declare callback-captured state before eng so eng unwinds first on early return. */
		RunStats pd_short{}, pd_long{};
		bool done = false;
		int done_rc = -1;
		DualGpuEngine eng;
		CHECK(eng.init(opts, &err) == 0, err.c_str());
		CHECK(eng.max_batch_slots() == 4u, "PrefillDecode must honor max_batch_size");
		auto run_via_step = [&](const std::vector<int32_t> &prompt, RunStats &out_st) {
			done = false;
			done_rc = -1;
			BatchSubmitItem item{};
			item.req.prompt_ids = prompt;
			item.req.max_tokens = 5u;
			item.on_done = [&](int rc, const RunStats &st, const std::string &e) {
				done_rc = rc;
				out_st = st;
				if (rc != 0)
					err = e;
				done = true;
			};
			CHECK(eng.submit_batch_request(std::move(item)) == 0,
			      "PrefillDecode submit");
			/* generate() must reject with -EBUSY while batch work is queued/active */
			RunStats busy_st{};
			CHECK(eng.generate(prompt, 1u, busy_st, nullptr, &err) == -EBUSY,
			      "generate() must return -EBUSY while batch work is active");
			step_batch_until(eng, err, [&]() { return done; });
			CHECK(done && done_rc == 0, err.c_str());
			CHECK(eng.kv_pool_stats().pool.used_blocks == 0u,
			      "PrefillDecode step_batch must release all KV blocks on completion");
		};

		run_via_step(short_prompt, pd_short);
		if (!done || done_rc != 0)
			return;
		run_via_step(long_prompt, pd_long);
		if (!done || done_rc != 0)
			return;
		CHECK(pd_short.generated_ids == ref_short.generated_ids,
		      "PrefillDecode overlapped (<=chunk) via step_batch diverged from single ref");
		CHECK(pd_short.state_transfer_bytes > 0u && pd_short.handoff_count > 0u,
		      "PrefillDecode overlapped must report state_transfer_bytes & handoff_count");
		CHECK(pd_long.generated_ids == ref_long.generated_ids,
		      "PrefillDecode chunked (>chunk) via step_batch diverged from single ref");
		CHECK(pd_long.state_transfer_bytes > 0u && pd_long.handoff_count > 0u,
		      "PrefillDecode chunked must report state_transfer_bytes & handoff_count");
	}

	/* 2. Solo LayerSplit overlapped prefill (>chunk) parity + mid-stream cancellation cleanup */
	{
		EngineOptions opts{};
		opts.mode               = ExecMode::LayerSplit;
		opts.model_path         = tmp.path();
		opts.split_layer        = 1u;
		opts.first_gpu          = GpuChoice::Cpu;
		opts.second_gpu         = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
		opts.wire_f32           = true;
		opts.context_len        = 64u;
		opts.prefill_chunk      = 4u;
		opts.temperature        = 0.0f;
		opts.max_batch_size     = 1u;
		opts.prefix_cache_slots = 0u;

		DualGpuEngine eng;
		CHECK(eng.init(opts, &err) == 0, err.c_str());
		RunStats ls_long{};
		CHECK(eng.generate(long_prompt, 5u, ls_long, nullptr, &err) == 0, err.c_str());
		CHECK(ls_long.generated_ids == ref_long.generated_ids,
		      "solo LayerSplit overlapped prefill diverged from single ref");
		CHECK(ls_long.handoff_count == 3u + 4u, /* 3 prefill chunks + 4 decode steps */
		      "solo LayerSplit overlapped prefill handoff_count mismatch");
		CHECK(eng.kv_pool_stats().pool.used_blocks == 0u,
		      "solo LayerSplit must release KV blocks after generate()");
	}

	std::printf("[PASS] unified_prefill_decode_step_and_busy_guard (%s): PD step_batch + -EBUSY + solo LS pipe ok\n",
		    cpu_only ? "cpu" : "metal");
}

/* --prefill-chunk: 0 asks for auto sizing; any positive value, even the 128 default, is explicit and kept. */
void test_cli_prefill_chunk_auto_and_explicit()
{
	auto parse = [](std::initializer_list<const char *> args, EngineOptions &opts) {
		std::vector<char *> argv{const_cast<char *>("prog")};
		for (const char *a : args)
			argv.push_back(const_cast<char *>(a));
		cli::EngineCliState st;
		int                 i = 1;
		return cli::try_parse_engine_flag(static_cast<int>(argv.size()), argv.data(), i, opts, st);
	};

	EngineOptions opts{};
	CHECK(opts.prefill_chunk == kDefaultPrefillChunk && !opts.prefill_chunk_explicit,
	      "an untouched chunk is the auto-sized default");

	CHECK(parse({"--prefill-chunk", "256"}, opts) == 1, "positive chunk accepted");
	CHECK(opts.prefill_chunk == 256u && opts.prefill_chunk_explicit, "a positive chunk is explicit");
	CHECK(parse({"--prefill-chunk", "0"}, opts) == 1, "--prefill-chunk 0 (auto) accepted");
	CHECK(opts.prefill_chunk == 0u && !opts.prefill_chunk_explicit,
	      "0 hands the chunk size back to the engine, undoing an earlier explicit chunk");
	CHECK(parse({"--prefill-chunk", "128"}, opts) == 1 && opts.prefill_chunk == 128u &&
		      opts.prefill_chunk_explicit,
	      "an explicit chunk equal to the default is not auto");

	const EngineOptions kept = opts;
	for (const char *bad : {"abc", "-1", "", "12x", "4294967296"}) {
		EngineOptions o = kept;
		CHECK(parse({"--prefill-chunk", bad}, o) == -1, "malformed --prefill-chunk rejected");
		CHECK(o.prefill_chunk == kept.prefill_chunk && o.prefill_chunk_explicit == kept.prefill_chunk_explicit,
		      "a rejected --prefill-chunk leaves the options untouched");
	}
	EngineOptions missing = kept;
	CHECK(parse({"--prefill-chunk"}, missing) == -1, "--prefill-chunk without a value rejected");
	std::printf("[PASS] cli --prefill-chunk: 0 = auto, positive = explicit, malformed rejected\n");
}

/* Auto prefill chunk resolvers: which device is sized, its ceiling, the headroom step-down and the backend clamp. */
void test_auto_prefill_chunk_resolvers()
{
	ModelConfig dense{};
	ModelConfig few_experts{};
	few_experts.n_experts = 63u;
	ModelConfig many_experts{};
	many_experts.n_experts = 64u;

	auto device = [](ExecMode mode, GpuChoice prefill = GpuChoice::Hip, GpuChoice decode = GpuChoice::Metal) {
		EngineOptions o{};
		o.mode        = mode;
		o.prefill_gpu = prefill;
		o.decode_gpu  = decode;
		return auto_prefill_chunk_device(o);
	};
	CHECK(device(ExecMode::SingleHip) == AutoChunkDevice::Hip, "single-hip sizes the HIP chunk");
	CHECK(device(ExecMode::SingleMetal) == AutoChunkDevice::Metal, "single-metal sizes the Metal chunk");
	for (ExecMode m : {ExecMode::SingleCpu, ExecMode::LayerSplit, ExecMode::ExpertSplit, ExecMode::Speculative})
		CHECK(device(m) == AutoChunkDevice::None, "other modes keep the default chunk");
	/* prefill-decode follows the GPU that runs prefill; the decode GPU never picks the tier */
	CHECK(device(ExecMode::PrefillDecode, GpuChoice::Hip, GpuChoice::Metal) == AutoChunkDevice::Hip,
	      "HIP prefill GPU gets the HIP tier");
	CHECK(device(ExecMode::PrefillDecode, GpuChoice::Hip, GpuChoice::Hip) == AutoChunkDevice::Hip,
	      "HIP prefill + HIP decode still sizes for HIP");
	CHECK(device(ExecMode::PrefillDecode, GpuChoice::Metal, GpuChoice::Hip) == AutoChunkDevice::Metal,
	      "Metal prefill GPU never gets the HIP tier, even with a HIP decode GPU");
	CHECK(device(ExecMode::PrefillDecode, GpuChoice::Metal, GpuChoice::Metal) == AutoChunkDevice::Metal,
	      "Metal prefill GPU gets the Metal tier");
	CHECK(device(ExecMode::PrefillDecode, GpuChoice::Cpu, GpuChoice::Metal) == AutoChunkDevice::None,
	      "a CPU prefill GPU keeps the default chunk");

	CHECK(auto_prefill_chunk_ceiling(AutoChunkDevice::Hip, dense) == 512u, "HIP dense ceiling");
	CHECK(auto_prefill_chunk_ceiling(AutoChunkDevice::Hip, few_experts) == 512u, "HIP < 64 experts ceiling");
	CHECK(auto_prefill_chunk_ceiling(AutoChunkDevice::Hip, many_experts) == 2048u, "HIP >= 64 experts ceiling");
	CHECK(auto_prefill_chunk_ceiling(AutoChunkDevice::Metal, dense) == kDefaultPrefillChunk,
	      "Metal dense keeps the default");
	CHECK(auto_prefill_chunk_ceiling(AutoChunkDevice::Metal, few_experts) == kDefaultPrefillChunk,
	      "Metal < 64 experts keeps the default");
	CHECK(auto_prefill_chunk_ceiling(AutoChunkDevice::Metal, many_experts) == 512u, "Metal >= 64 experts ceiling");
	CHECK(auto_prefill_chunk_ceiling(AutoChunkDevice::None, many_experts) == kDefaultPrefillChunk,
	      "no device, no tier");

	/* Scratch grows by 100 B per token: 12800 B (256), 38400 B (512), 89600 B (1024), 192000 B (2048) over the
	 * default chunk, and each step needs four times that much headroom. */
	auto linear = [](uint32_t chunk) -> uint64_t { return 1000u + 100u * static_cast<uint64_t>(chunk); };
	CHECK(fit_auto_prefill_chunk(2048u, 4u * 192000u, linear) == 2048u, "ample headroom reaches the ceiling");
	CHECK(fit_auto_prefill_chunk(2048u, 4u * 192000u - 1u, linear) == 1024u, "one byte short of 2048 steps down");
	CHECK(fit_auto_prefill_chunk(2048u, 4u * 89600u, linear) == 1024u, "exact fit at 1024");
	CHECK(fit_auto_prefill_chunk(2048u, 4u * 89600u - 1u, linear) == 512u, "one byte short of 1024 steps down");
	CHECK(fit_auto_prefill_chunk(2048u, 4u * 38400u, linear) == 512u, "exact fit at 512");
	CHECK(fit_auto_prefill_chunk(2048u, 4u * 38400u - 1u, linear) == 256u, "one byte short of 512 steps down");
	CHECK(fit_auto_prefill_chunk(2048u, 4u * 12800u, linear) == 256u, "exact fit at 256");
	CHECK(fit_auto_prefill_chunk(2048u, 4u * 12800u - 1u, linear) == kDefaultPrefillChunk,
	      "no room above the default keeps the default");
	CHECK(fit_auto_prefill_chunk(2048u, 0u, linear) == kDefaultPrefillChunk, "no headroom keeps the default");
	CHECK(fit_auto_prefill_chunk(512u, std::numeric_limits<uint64_t>::max(), linear) == 512u,
	      "unbounded headroom (device reports no limit) reaches the ceiling");
	CHECK(fit_auto_prefill_chunk(kDefaultPrefillChunk, std::numeric_limits<uint64_t>::max(), linear) ==
		      kDefaultPrefillChunk,
	      "a ceiling at the default leaves nothing to grow");
	CHECK(fit_auto_prefill_chunk(2048u, 0u, [](uint32_t) -> uint64_t { return 5u; }) == 2048u,
	      "scratch that does not grow with the chunk never limits it");

	CHECK(clamp_auto_prefill_chunk(2048u, 0u) == 2048u, "0 = the backend's grouped MoE is unbounded");
	CHECK(clamp_auto_prefill_chunk(2048u, 4096u) == 2048u, "a chunk inside the cap is kept");
	CHECK(clamp_auto_prefill_chunk(2048u, 2048u) == 2048u, "a chunk at the cap is kept");
	CHECK(clamp_auto_prefill_chunk(2048u, 300u) == 300u, "a larger chunk clamps to the cap");
	CHECK(clamp_auto_prefill_chunk(2048u, 128u) == 128u, "clamp to a cap equal to the default");
	CHECK(clamp_auto_prefill_chunk(2048u, 100u) == kDefaultPrefillChunk,
	      "a cap below the default clamps to the default, never below");
	CHECK(clamp_auto_prefill_chunk(kDefaultPrefillChunk, 100u) == kDefaultPrefillChunk,
	      "the default chunk is never reduced");
	std::printf("[PASS] auto prefill chunk resolvers: device, ceiling, headroom step-down, backend clamp\n");
}

/*
 * DualGpuEngine::init resolves the chunk per mode: 0 and the untouched default mean auto, a chunk the caller
 * chose is kept, and a prefill-decode engine whose prefill GPU is neither HIP nor a large-MoE Metal model keeps
 * the default rather than inheriting the HIP tier.
 */
void test_auto_prefill_chunk_engine_modes(bool cpu_only)
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen3, 1501u, 2u, 2u, false, 4u, 32u));

	auto resolved_chunk = [&](EngineOptions opts, uint32_t &chunk) -> bool {
		opts.model_path         = tmp.path();
		opts.context_len        = 128u;
		opts.max_batch_size     = 1u;
		opts.prefix_cache_slots = 0u;
		DualGpuEngine eng;
		std::string   err;
		if (eng.init(opts, &err) != 0) {
			std::fprintf(stderr, "[FAIL] engine init: %s\n", err.c_str());
			return false;
		}
		chunk = eng.options().prefill_chunk;
		return true;
	};

	uint32_t chunk = 0u;
	EngineOptions cpu{};
	cpu.mode          = ExecMode::SingleCpu;
	cpu.prefill_chunk = 0u; /* --prefill-chunk 0 */
	CHECK(resolved_chunk(cpu, chunk), "single-cpu init with --prefill-chunk 0");
	CHECK(chunk == kDefaultPrefillChunk, "--prefill-chunk 0 resolves to the default, never 0");

	cpu.prefill_chunk          = 64u;
	cpu.prefill_chunk_explicit = true;
	CHECK(resolved_chunk(cpu, chunk) && chunk == 64u, "an explicit chunk is kept");

	/* prefill-decode with a CPU prefill GPU has no device to size: the default chunk, not the HIP tier */
	EngineOptions pd{};
	pd.mode        = ExecMode::PrefillDecode;
	pd.prefill_gpu = GpuChoice::Cpu;
	pd.decode_gpu  = GpuChoice::Cpu;
	CHECK(resolved_chunk(pd, chunk), "prefill-decode (cpu, cpu) init");
	CHECK(chunk == kDefaultPrefillChunk, "a non-HIP prefill GPU never gets the HIP chunk tier");

	if (!cpu_only) {
		/* A dense model has no Metal tier above the default, so neither Metal mode may raise the chunk. */
		EngineOptions pd_metal = pd;
		pd_metal.prefill_gpu   = GpuChoice::Metal;
		pd_metal.decode_gpu    = GpuChoice::Cpu;
		CHECK(resolved_chunk(pd_metal, chunk), "prefill-decode (metal, cpu) init");
		CHECK(chunk == kDefaultPrefillChunk, "a Metal prefill GPU never gets the HIP chunk tier");

		EngineOptions metal{};
		metal.mode = ExecMode::SingleMetal;
		CHECK(resolved_chunk(metal, chunk), "single-metal init");
		CHECK(chunk == kDefaultPrefillChunk, "dense single-metal keeps the default chunk");
	}
	std::printf("[PASS] auto prefill chunk engine modes (%s)\n", cpu_only ? "cpu" : "metal");
}

class ScopedTempDir
{
public:
	explicit ScopedTempDir(std::filesystem::path p) : path_(std::move(p))
	{
		std::error_code ec;
		std::filesystem::remove_all(path_, ec);
		std::filesystem::create_directories(path_, ec);
	}
	~ScopedTempDir()
	{
		std::error_code ec;
		if (!path_.empty())
			std::filesystem::remove_all(path_, ec);
	}
	ScopedTempDir(const ScopedTempDir &) = delete;
	ScopedTempDir &operator=(const ScopedTempDir &) = delete;
	std::string string() const
	{
		return path_.string();
	}

private:
	std::filesystem::path path_;
};

bool swa_env_enabled(const char *name)
{
	const char *v = std::getenv(name);
	return v && v[0] && std::strcmp(v, "0") != 0;
}

std::string write_tiny_swa_model(uint32_t seed, const std::vector<uint32_t> &layer_windows,
                                 bool yarn_rope)
{
	const uint32_t NL = static_cast<uint32_t>(layer_windows.size());
	const uint32_t NH = 4u;
	const uint32_t NKV = 2u;
	const uint32_t HD = 32u;
	const uint32_t D = NH * HD;
	const uint32_t FF = D;
	const uint32_t V = 48u;
	std::mt19937 rng(seed);
	MiniGgufWriter w;
	const float s = 1.0f / std::sqrt(static_cast<float>(D));

	const std::string a = yarn_rope ? "ministral3" : "mistral3";
	const std::string p = a + ".";
	w.add_str("general.architecture", a);
	w.add_u32(p + "block_count", NL);
	w.add_u32(p + "embedding_length", D);
	w.add_u32(p + "feed_forward_length", FF);
	w.add_u32(p + "attention.head_count", NH);
	w.add_u32(p + "attention.head_count_kv", NKV);
	w.add_u32(p + "attention.key_length", HD);
	w.add_u32(p + "context_length", 256u);
	w.add_f32(p + "attention.layer_norm_rms_epsilon", 1e-5f);
	w.add_f32(p + "rope.freq_base", yarn_rope ? 1000000.0f : 10000.0f);
	w.add_u32_arr(p + "attention.sliding_window", layer_windows);
	if (yarn_rope) {
		w.add_str(p + "rope.scaling.type", "yarn");
		w.add_f32(p + "rope.scaling.factor", 4.0f);
		w.add_u32(p + "rope.scaling.original_context_length", 64u);
		w.add_f32(p + "rope.scaling.yarn_log_multiplier", 0.1f);
	}
	w.add_str("tokenizer.ggml.model", "gpt2");
	w.add_str_arr("tokenizer.ggml.tokens", make_vocab(V));
	w.add_u32("tokenizer.ggml.eos_token_id", 1u);

	w.add_f32_tensor("token_embd.weight", {D, V}, rvec(rng, D * V, 0.25f));
	w.add_f32_tensor("output_norm.weight", {D}, nvec(rng, D));
	w.add_f32_tensor("output.weight", {D, V}, rvec(rng, D * V, s * 1.5f));
	for (uint32_t l = 0u; l < NL; l++) {
		const std::string blk = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(blk + "attn_norm.weight", {D}, nvec(rng, D));
		w.add_f32_tensor(blk + "ffn_norm.weight", {D}, nvec(rng, D));
		w.add_f32_tensor(blk + "attn_q.weight", {D, NH * HD}, rvec(rng, D * NH * HD, s));
		w.add_f32_tensor(blk + "attn_k.weight", {D, NKV * HD}, rvec(rng, D * NKV * HD, s));
		w.add_f32_tensor(blk + "attn_v.weight", {D, NKV * HD}, rvec(rng, D * NKV * HD, s));
		w.add_f32_tensor(blk + "attn_output.weight", {NH * HD, D},
		                 rvec(rng, NH * HD * D, s));
		w.add_f32_tensor(blk + "ffn_gate.weight", {D, FF}, rvec(rng, D * FF, s));
		w.add_f32_tensor(blk + "ffn_up.weight", {D, FF}, rvec(rng, D * FF, s));
		w.add_f32_tensor(blk + "ffn_down.weight", {FF, D}, rvec(rng, FF * D, s * 1.5f));
	}

	char tmpl[96];
	std::snprintf(tmpl, sizeof(tmpl), "/tmp/cinder_swa_batch_%u_%d_XXXXXX", seed, getpid());
	int fd = mkstemp(tmpl);
	if (fd < 0)
		return "";
	close(fd);
	std::string path(tmpl);
	if (!w.write(path)) {
		::unlink(path.c_str());
		return "";
	}
	return path;
}

void test_batch_swa_layersplit_and_prefill_decode(bool cpu_only)
{
	const GpuChoice peer_gpu = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
	const ExecMode ref_mode = cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;

	bool use_hip = false;
	if (!cpu_only &&
	    (swa_env_enabled("CINDER_TEST_HIP") || swa_env_enabled("CINDER_REQUIRE_HIP"))) {
		const char *hip_lib = std::getenv("CINDER_HIP_LIB");
		const char *hsaco = std::getenv("CINDER_HSACO");
		auto probe = create_hip_backend(hip_lib ? hip_lib : "", hsaco ? hsaco : "");
		if (!probe) {
			if (swa_env_enabled("CINDER_REQUIRE_HIP")) {
				CHECK(false, "CINDER_REQUIRE_HIP=1 set but no live R9700 HIP "
				             "device is available");
			}
			std::printf("[SKIP] batch SWA R9700 dual-GPU checks (no live R9700 "
			            "attached)\n");
		} else {
			use_hip = true;
		}
	}

	struct Case {
		const char *label;
		uint32_t seed;
		std::vector<uint32_t> windows;
		bool yarn;
	};
	const Case cases[] = {
		{"pure-swa", 6101u, {16u, 16u, 16u, 16u}, false},
		{"hybrid-swa-yarn", 6102u, {16u, 0u, 16u, 0u}, true},
	};

	/* Two distinct prompts of length 52 (> 3 * W = 48) for concurrent batched LayerSplit & PD. */
	std::vector<int32_t> prompts[2];
	for (int r = 0; r < 2; r++) {
		prompts[r].resize(52u);
		for (uint32_t i = 0u; i < 52u; i++)
			prompts[r][i] = static_cast<int32_t>(
				2u + ((i * (5u + 2u * r) + 3u + r * 7u) % 44u));
	}
	constexpr uint32_t kGen = 6u;

	for (const Case &c : cases) {
		ScopedTempFile tmp(write_tiny_swa_model(c.seed, c.windows, c.yarn));
		CHECK(!tmp.path().empty(), "write tiny SWA model");

		std::vector<int32_t> ref_ids[2];
		{
			EngineOptions ro{};
			ro.mode = ref_mode;
			ro.model_path = tmp.path();
			ro.context_len = 256u;
			ro.prefill_chunk = 16u;
			ro.prefill_chunk_explicit = true;
			ro.temperature = 0.0f;
			ro.prefix_cache_slots = 0u;
			DualGpuEngine reng;
			std::string err;
			CHECK(reng.init(ro, &err) == 0, err.c_str());
			for (int r = 0; r < 2; r++) {
				RunStats st{};
				CHECK(reng.generate(prompts[r], kGen, st, nullptr, &err) == 0,
				      err.c_str());
				ref_ids[r] = st.generated_ids;
			}
		}

		/* 1. Batched LayerSplit (peer_gpu + Cpu) */
		auto run_layersplit = [&](GpuChoice first, GpuChoice second, const char *tag) {
			EngineOptions bo{};
			bo.mode = ExecMode::LayerSplit;
			bo.model_path = tmp.path();
			bo.split_layer = 2u;
			bo.first_gpu = first;
			bo.second_gpu = second;
			bo.wire_f32 = true;
			bo.context_len = 256u;
			bo.prefill_chunk = 16u;
			bo.prefill_chunk_explicit = true;
			bo.max_batch_size = 2u;
			bo.temperature = 0.0f;
			bo.prefix_cache_slots = 0u;

			DualGpuEngine eng;
			std::string err;
			CHECK(eng.init(bo, &err) == 0, err.c_str());
			RunStats sts[2];
			bool done[2] = {false, false};
			for (int r = 0; r < 2; r++) {
				BatchSubmitItem item{};
				item.req.prompt_ids = prompts[r];
				item.req.max_tokens = kGen;
				item.on_done = [&, r](int rc, const RunStats &st,
				                      const std::string &) {
					CHECK(rc == 0, tag);
					sts[r] = st;
					done[r] = true;
				};
				CHECK(eng.submit_batch_request(std::move(item)) == 0, tag);
			}
			uint32_t guard = 0u;
			while (eng.step_batch(&err) && guard++ < 512u) {}
			CHECK(done[0] && done[1], tag);
			CHECK(sts[0].generated_ids == ref_ids[0], tag);
			CHECK(sts[1].generated_ids == ref_ids[1], tag);
			CHECK(eng.kv_pool_stats().pool.used_blocks == 0u, tag);
		};

		run_layersplit(peer_gpu, GpuChoice::Cpu, "SWA batched LayerSplit(peer+Cpu)");
		if (use_hip)
			run_layersplit(GpuChoice::Metal, GpuChoice::Hip,
			               "SWA batched LayerSplit(Metal+Hip)");

		/* 2. PrefillDecode with SWA ring state transfer past 3 * W */
		auto run_pd = [&](GpuChoice prefill, GpuChoice decode, const char *tag) {
			EngineOptions po{};
			po.mode = ExecMode::PrefillDecode;
			po.model_path = tmp.path();
			po.prefill_gpu = prefill;
			po.decode_gpu = decode;
			po.context_len = 256u;
			po.prefill_chunk = 16u;
			po.prefill_chunk_explicit = true;
			po.temperature = 0.0f;
			po.prefix_cache_slots = 0u;

			DualGpuEngine eng;
			std::string err;
			CHECK(eng.init(po, &err) == 0, err.c_str());
			RunStats st{};
			CHECK(eng.generate(prompts[0], kGen, st, nullptr, &err) == 0, err.c_str());
			CHECK(st.generated_ids == ref_ids[0], tag);
			CHECK(st.state_transfer_bytes > 0u, tag);
		};

		run_pd(GpuChoice::Cpu, peer_gpu, "SWA PrefillDecode(Cpu->peer)");
		run_pd(peer_gpu, GpuChoice::Cpu, "SWA PrefillDecode(peer->Cpu)");
		if (use_hip)
			run_pd(GpuChoice::Hip, GpuChoice::Metal, "SWA PrefillDecode(Hip->Metal)");
	}

	std::printf("[PASS] batch_swa_layersplit_and_prefill_decode (%s%s)\n",
	            cpu_only ? "cpu" : "metal", use_hip ? "+hip" : "");
}

void test_batch_swa_prefix_cache_and_disk_store(bool cpu_only)
{
	const ExecMode mode = cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;

	struct Case {
		const char *label;
		uint32_t seed;
		std::vector<uint32_t> windows;
		bool yarn;
	};
	const Case cases[] = {
		{"pure-swa", 6201u, {16u, 16u, 16u, 16u}, false},
		{"hybrid-swa-yarn", 6202u, {16u, 0u, 16u, 0u}, true},
	};

	/* Shared 40-token prefix (> 2 * W = 32), divergent 8-token tails, plus unrelated filler prompt C. */
	std::vector<int32_t> shared(40u);
	for (uint32_t i = 0u; i < 40u; i++)
		shared[i] = static_cast<int32_t>(2u + ((i * 3u + 1u) % 40u));
	std::vector<int32_t> prompt_a = shared;
	std::vector<int32_t> prompt_b = shared;
	for (uint32_t i = 0u; i < 8u; i++) {
		prompt_a.push_back(static_cast<int32_t>(10u + i));
		prompt_b.push_back(static_cast<int32_t>(26u + i));
	}
	std::vector<int32_t> prompt_c(44u);
	for (uint32_t i = 0u; i < 44u; i++)
		prompt_c[i] = static_cast<int32_t>(2u + ((i * 7u + 19u) % 40u));
	constexpr uint32_t kGen = 6u;

	for (const Case &c : cases) {
		ScopedTempFile tmp(write_tiny_swa_model(c.seed, c.windows, c.yarn));
		CHECK(!tmp.path().empty(), "write tiny SWA cache model");
		ScopedTempDir disk_dir(std::filesystem::temp_directory_path() /
		                       ("cinder_swa_cpx_" + std::to_string(c.seed) + "_" +
		                        std::to_string(getpid()) + (cpu_only ? "_cpu" : "_mtl")));

		auto run_req = [](DualGpuEngine &eng, const std::vector<int32_t> &prompt,
		                  uint32_t ckpt, RunStats &out, std::string &err) -> int {
			GenerateRequest req{};
			req.prompt_ids = prompt;
			req.max_tokens = kGen;
			req.prefix_checkpoint_pos = ckpt;
			req.temperature = 0.0f;
			return eng.generate(req, out, nullptr, &err);
		};

		/* 1. Uncached reference on prompt_b */
		std::vector<int32_t> ref_b;
		{
			EngineOptions ro{};
			ro.mode = mode;
			ro.model_path = tmp.path();
			ro.context_len = 128u;
			ro.prefill_chunk = 16u;
			ro.prefill_chunk_explicit = true;
			ro.temperature = 0.0f;
			ro.prefix_cache_slots = 0u;
			DualGpuEngine reng;
			std::string err;
			CHECK(reng.init(ro, &err) == 0, err.c_str());
			RunStats st{};
			CHECK(run_req(reng, prompt_b, 0u, st, err) == 0, err.c_str());
			ref_b = st.generated_ids;
		}

		/* 2. Host-RAM PrefixCache hit past 2 * W + eviction spill to PrefixDiskStore */
		{
			EngineOptions co{};
			co.mode = mode;
			co.model_path = tmp.path();
			co.context_len = 128u;
			co.prefill_chunk = 16u;
			co.prefill_chunk_explicit = true;
			co.max_batch_size = 2u;
			co.temperature = 0.0f;
			co.prefix_cache_slots = 2u;
			co.prefix_cache_mb = 32u;
			co.prefix_cache_disk_mb = 16u;
			co.prefix_cache_dir = disk_dir.string();
			co.cache_history_spacing = 0u;

			DualGpuEngine eng;
			std::string err;
			CHECK(eng.init(co, &err) == 0, err.c_str());

			RunStats st_a{}, st_b_ram{}, st_c{};
			CHECK(run_req(eng, prompt_a, 40u, st_a, err) == 0, err.c_str());
			CHECK(run_req(eng, prompt_b, 40u, st_b_ram, err) == 0, err.c_str());
			CHECK(st_b_ram.prefix_cache_hit && st_b_ram.cached_prompt_tokens == 40u,
			      "SWA RAM PrefixCache hit at 40 tokens (> 2 * W)");
			CHECK(eng.prefix_cache_stats().disk_hits == 0u,
			      "SWA RAM PrefixCache hit must be served from host RAM without disk "
			      "read");
			CHECK(st_b_ram.generated_ids == ref_b, "SWA RAM PrefixCache greedy parity");

			/* Unrelated prompt_c inserts a checkpoint + end-of-turn snapshot, evicting the 40-token RAM entry to SSD */
			CHECK(run_req(eng, prompt_c, 40u, st_c, err) == 0, err.c_str());
			CHECK(eng.prefix_cache_stats().disk_writes >= 1u,
			      "SWA RAM eviction must spill snapshot to PrefixDiskStore");
			eng.shutdown();
		}

		/* 3. Cold restore from PrefixDiskStore in a fresh DualGpuEngine (0 VRAM / 0 RAM cache) */
		{
			EngineOptions do_opts{};
			do_opts.mode = mode;
			do_opts.model_path = tmp.path();
			do_opts.context_len = 128u;
			do_opts.prefill_chunk = 16u;
			do_opts.prefill_chunk_explicit = true;
			do_opts.max_batch_size = 2u;
			do_opts.temperature = 0.0f;
			do_opts.prefix_cache_slots = 2u;
			do_opts.prefix_cache_mb = 32u;
			do_opts.prefix_cache_disk_mb = 16u;
			do_opts.prefix_cache_dir = disk_dir.string();
			do_opts.cache_history_spacing = 0u;

			DualGpuEngine eng;
			std::string err;
			CHECK(eng.init(do_opts, &err) == 0, err.c_str());
			RunStats st_b_disk{};
			CHECK(run_req(eng, prompt_b, 40u, st_b_disk, err) == 0, err.c_str());
			CHECK(st_b_disk.prefix_cache_hit && st_b_disk.cached_prompt_tokens == 40u,
			      "SWA PrefixDiskStore cold restore hit at 40 tokens (> 2 * W)");
			CHECK(eng.prefix_cache_stats().disk_hits >= 1u,
			      "SWA PrefixDiskStore must record disk_hits >= 1");
			CHECK(st_b_disk.generated_ids == ref_b,
			      "SWA PrefixDiskStore cold restore greedy parity");
			eng.shutdown();
		}
	}

	std::printf("[PASS] batch_swa_prefix_cache_and_disk_store (%s): pure + hybrid RAM & SSD "
	            "restore ok\n",
	            cpu_only ? "cpu" : "metal");
}

void test_prefill_decode_prefix_cache_and_short_bypass()
{
	/* 1. CLI default (256) and explicit override (--pd-min-prompt-tokens 0 / 64) */
	{
		EngineOptions opts{};
		cli::EngineCliState st{};
		cli::finalize_engine_options(opts, st);
		CHECK(opts.pd_min_prompt_tokens == kDefaultPdMinPromptTokens,
		      "finalize_engine_options must default pd_min_prompt_tokens to 256");

		EngineOptions opts0{};
		cli::EngineCliState st0{};
		char a0[] = "cinder-serve", a1[] = "--pd-min-prompt-tokens", a2[] = "0";
		char *argv[] = {a0, a1, a2};
		int idx = 1;
		CHECK(cli::try_parse_engine_flag(3, argv, idx, opts0, st0) == 1,
		      "parse --pd-min-prompt-tokens 0");
		cli::finalize_engine_options(opts0, st0);
		CHECK(opts0.pd_min_prompt_tokens == 0u,
		      "explicit --pd-min-prompt-tokens 0 must be preserved");
	}

	/* 2. Pure-attention Qwen3: short bypass, cold offload, partial hit short bypass,
	 *    partial hit long suffix offload (RAM + primary CoW), and VRAM-only reverse-stream fallback */
	{
		ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen3, 41414u));
		std::string err;

		std::vector<int32_t> short_p(10u), cold_long_p(36u), hit_short_suf(38u),
			hit_long_suf(60u);
		for (size_t i = 0; i < 60u; i++) {
			int32_t tok = static_cast<int32_t>(3u + (i * 5u) % 24u);
			if (i < short_p.size())
				short_p[i] = static_cast<int32_t>(20u + (i % 8u));
			if (i < cold_long_p.size())
				cold_long_p[i] = tok;
			if (i < hit_short_suf.size())
				hit_short_suf[i] =
					(i < 32u) ? tok
						  : static_cast<int32_t>(18u + (i - 32u) % 10u);
			hit_long_suf[i] =
				(i < 32u) ? tok : static_cast<int32_t>(12u + (i - 32u) % 16u);
		}

		auto run_ref = [&](const std::vector<int32_t> &p, RunStats &rs) {
			EngineOptions ro{};
			ro.mode = ExecMode::SingleCpu;
			ro.model_path = tmp.path();
			ro.context_len = 128u;
			ro.prefill_chunk = 16u;
			ro.temperature = 0.0f;
			ro.prefix_cache_slots = 0u;
			DualGpuEngine re;
			CHECK(re.init(ro, &err) == 0, err.c_str());
			CHECK(re.generate(p, 4u, rs, nullptr, &err) == 0, err.c_str());
		};
		RunStats ref_short{}, ref_cold{}, ref_hsuf{}, ref_lsuf{};
		run_ref(short_p, ref_short);
		run_ref(cold_long_p, ref_cold);
		run_ref(hit_short_suf, ref_hsuf);
		run_ref(hit_long_suf, ref_lsuf);

		EngineOptions opts{};
		opts.mode = ExecMode::PrefillDecode;
		opts.model_path = tmp.path();
		opts.prefill_gpu = GpuChoice::Cpu;
		opts.decode_gpu = GpuChoice::Cpu;
		opts.context_len = 128u;
		opts.prefill_chunk = 16u;
		opts.temperature = 0.0f;
		opts.prefix_cache_slots = 4u;
		opts.pd_min_prompt_tokens = 20u;

		DualGpuEngine eng;
		CHECK(eng.init(opts, &err) == 0, err.c_str());

		/* 2a. Short prompt (10 < 20): local bypass on decode GPU, zero transfer */
		RunStats st_short{};
		CHECK(eng.generate(short_p, 4u, st_short, nullptr, &err) == 0, err.c_str());
		CHECK(st_short.generated_ids == ref_short.generated_ids, "PD short bypass parity");
		CHECK(st_short.state_transfer_bytes == 0u,
		      "PD short bypass must have zero state transfer");

		/* 2b. Cold long prompt (36 >= 20): offloaded to prefill GPU */
		RunStats st_cold{};
		CHECK(eng.generate(cold_long_p, 4u, st_cold, nullptr, &err) == 0, err.c_str());
		CHECK(st_cold.generated_ids == ref_cold.generated_ids,
		      "PD cold long offload parity");
		CHECK(!st_cold.prefix_cache_hit,
		      "cold prompt must not hit unrelated short_p cache");
		CHECK(st_cold.state_transfer_bytes > 0u,
		      "PD cold long offload must transfer state");

		/* 2c. Partial prefix hit (32 cached) + short suffix (6 < 20): local bypass! */
		RunStats st_hsuf{};
		CHECK(eng.generate(hit_short_suf, 4u, st_hsuf, nullptr, &err) == 0, err.c_str());
		CHECK(st_hsuf.generated_ids == ref_hsuf.generated_ids,
		      "PD prefix hit + short suffix parity");
		CHECK(st_hsuf.prefix_cache_hit && st_hsuf.cached_prompt_tokens >= 32u,
		      "PD prefix hit recorded");
		CHECK(st_hsuf.state_transfer_bytes == 0u,
		      "PD short suffix after prefix hit must bypass TB5");

		/* 2d. Partial prefix hit (32 cached) + long suffix (28 >= 20): offloaded, only suffix streamed! */
		RunStats st_lsuf{};
		CHECK(eng.generate(hit_long_suf, 4u, st_lsuf, nullptr, &err) == 0, err.c_str());
		CHECK(st_lsuf.generated_ids == ref_lsuf.generated_ids,
		      "PD prefix hit + long suffix parity");
		CHECK(st_lsuf.prefix_cache_hit && st_lsuf.cached_prompt_tokens >= 32u,
		      "PD long suffix prefix hit");
		CHECK(st_lsuf.state_transfer_bytes > 0u &&
		              st_lsuf.state_transfer_bytes < st_cold.state_transfer_bytes,
		      "PD long suffix must stream strictly fewer bytes than full cold prompt");

		/* 2e. VRAM-only CoW hit (prefix_cache_slots = 0) + reverse-stream fallback:
		 *     first run a short prompt (24 tokens < 26) locally on secondary_ so ONLY secondary_ has
		 *     block 0 (16 tokens) in warm VRAM CoW, then run a 44-token prompt sharing block 0
		 *     (suffix 28 >= 26) -> triggers reverse-stream from secondary_ -> primary_! */
		{
			EngineOptions vopts = opts;
			vopts.prefix_cache_slots = 0u;
			vopts.pd_min_prompt_tokens = 26u;
			DualGpuEngine veng;
			CHECK(veng.init(vopts, &err) == 0, err.c_str());
			std::vector<int32_t> local_seed(cold_long_p.begin(),
			                                cold_long_p.begin() + 24);
			std::vector<int32_t> rev_prompt(hit_long_suf.begin(),
			                                hit_long_suf.begin() + 44);
			RunStats ref_rev{};
			run_ref(rev_prompt, ref_rev);
			RunStats st_seed{}, st_rev{};
			CHECK(veng.generate(local_seed, 2u, st_seed, nullptr, &err) == 0,
			      err.c_str());
			CHECK(st_seed.state_transfer_bytes == 0u, "local seed stays on secondary_");
			CHECK(veng.generate(rev_prompt, 4u, st_rev, nullptr, &err) == 0,
			      err.c_str());
			CHECK(st_rev.prefix_cache_hit && st_rev.cached_prompt_tokens == 16u,
			      "VRAM-only CoW hit on secondary_");
			CHECK(st_rev.state_transfer_bytes > 0u,
			      "long suffix after VRAM-only hit offloads to primary_");
			CHECK(st_rev.generated_ids == ref_rev.generated_ids,
			      "VRAM-only CoW hit + reverse-stream fallback greedy parity");
		}
	}

	/* 3. Hybrid Qwen3.5 + persistent SSD PrefixDiskStore in PrefillDecode (cross-restart hit + offload) */
	{
		ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen35, 42424u));
		const std::string cache_dir =
			"/tmp/cinder_pd_disk_test_" + std::to_string(getpid());
		std::error_code ec;
		std::filesystem::remove_all(cache_dir, ec);
		std::string err;

		std::vector<int32_t> p1(24u), p2(44u);
		for (size_t i = 0; i < 44u; i++) {
			int32_t tok = static_cast<int32_t>(3u + (i * 7u) % 24u);
			if (i < 24u)
				p1[i] = tok;
			p2[i] = (i < 16u) ? tok : static_cast<int32_t>(10u + (i - 16u) % 18u);
		}

		EngineOptions ro{};
		ro.mode = ExecMode::SingleCpu;
		ro.model_path = tmp.path();
		ro.context_len = 128u;
		ro.prefill_chunk = 16u;
		ro.temperature = 0.0f;
		ro.prefix_cache_slots = 0u;
		DualGpuEngine re;
		CHECK(re.init(ro, &err) == 0, err.c_str());
		RunStats ref_p2{};
		CHECK(re.generate(p2, 4u, ref_p2, nullptr, &err) == 0, err.c_str());

		EngineOptions opts{};
		opts.mode = ExecMode::PrefillDecode;
		opts.model_path = tmp.path();
		opts.prefill_gpu = GpuChoice::Cpu;
		opts.decode_gpu = GpuChoice::Cpu;
		opts.context_len = 128u;
		opts.prefill_chunk = 16u;
		opts.temperature = 0.0f;
		opts.prefix_cache_slots = 4u;
		opts.prefix_cache_disk_mb = 64u;
		opts.prefix_cache_dir = cache_dir;
		opts.pd_min_prompt_tokens = 20u;

		/* Engine 1: save checkpoint at 16 tokens and flush to SSD on shutdown */
		{
			DualGpuEngine eng1;
			CHECK(eng1.init(opts, &err) == 0, err.c_str());
			CHECK(eng1.prefix_cache_stats().disk_enabled,
			      "PrefillDecode must enable PrefixDiskStore");
			GenerateRequest req{};
			req.prompt_ids = p1;
			req.max_tokens = 2u;
			req.prefix_checkpoint_pos = 16u;
			RunStats st1{};
			CHECK(eng1.generate(req, st1, nullptr, &err) == 0, err.c_str());
			eng1.shutdown();
		}

		/* Engine 2 (cold restart): restore 16-token hybrid checkpoint from SSD and offload 28-token suffix */
		{
			DualGpuEngine eng2;
			CHECK(eng2.init(opts, &err) == 0, err.c_str());
			RunStats st2{};
			CHECK(eng2.generate(p2, 4u, st2, nullptr, &err) == 0, err.c_str());
			CHECK(st2.prefix_cache_hit && st2.cached_prompt_tokens == 16u,
			      "PrefillDecode cold restart hit 16-token hybrid checkpoint from SSD");
			CHECK(eng2.prefix_cache_stats().disk_hits > 0u,
			      "PrefillDecode SSD disk_hits > 0");
			CHECK(st2.state_transfer_bytes > 0u,
			      "PrefillDecode offloaded 28-token suffix after SSD hit");
			CHECK(st2.generated_ids == ref_p2.generated_ids,
			      "PrefillDecode hybrid SSD hit + suffix offload greedy parity");
		}

		std::filesystem::remove_all(cache_dir, ec);
	}

	/* 4. Scope-isolated steered checkpointed request in PrefillDecode must neither reuse nor pollute primary CoW */
	{
		ScopedTempFile tmp_q3(write_tiny_model(ArchKind::Qwen3, 42425u));
		std::string err;
		std::vector<int32_t> p(40u);
		for (size_t i = 0; i < p.size(); i++)
			p[i] = static_cast<int32_t>(3u + (i * 5u + 1u) % 36u);

		auto plan = std::make_shared<scope::ScopePlan>();
		plan->steer_signature = 0xCAFEBABEu;
		scope::SteerOp op{};
		op.layer = 0u;
		op.add_vec.assign(64u, 3.5f); /* d_model = 4 * 16 = 64 */
		plan->steer_ops.push_back(std::move(op));

		EngineOptions ro{};
		ro.mode = ExecMode::SingleCpu;
		ro.model_path = tmp_q3.path();
		ro.context_len = 128u;
		ro.prefill_chunk = 32u;
		ro.temperature = 0.0f;
		ro.prefix_cache_slots = 0u;
		DualGpuEngine re;
		CHECK(re.init(ro, &err) == 0, err.c_str());
		RunStats ref_plain{}, ref_steered{};
		CHECK(re.generate(p, 4u, ref_plain, nullptr, &err) == 0, err.c_str());
		GenerateRequest sreq{};
		sreq.prompt_ids = p;
		sreq.max_tokens = 4u;
		sreq.prefix_checkpoint_pos = 16u;
		sreq.scope_plan = plan;
		CHECK(re.generate(sreq, ref_steered, nullptr, &err) == 0, err.c_str());
		CHECK(ref_steered.generated_ids != ref_plain.generated_ids,
		      "steering dose must perturb reference output to prove isolation");

		EngineOptions opts{};
		opts.mode = ExecMode::PrefillDecode;
		opts.model_path = tmp_q3.path();
		opts.prefill_gpu = GpuChoice::Cpu;
		opts.decode_gpu = GpuChoice::Cpu;
		opts.context_len = 128u;
		opts.prefill_chunk = 32u;
		opts.temperature = 0.0f;
		opts.prefix_cache_slots = 4u;
		opts.prefix_cache_mb = 64u;
		opts.pd_min_prompt_tokens =
			20u; /* segment 1 [0,16) local on secondary_, segment 2 [16,40) offloaded */
		DualGpuEngine eng;
		CHECK(eng.init(opts, &err) == 0, err.c_str());

		/* First: steered checkpointed request on cold primary -> must match steered ref & not pollute primary CoW */
		RunStats st_steered1{}, st_plain{}, st_steered2{};
		CHECK(eng.generate(sreq, st_steered1, nullptr, &err) == 0, err.c_str());
		CHECK(st_steered1.generated_ids == ref_steered.generated_ids,
		      "PD steered checkpointed request (cold) must match steered SingleCpu");

		/* Second: plain request on same prompt -> must match plain ref (not corrupted by steered blocks!) */
		CHECK(eng.generate(p, 4u, st_plain, nullptr, &err) == 0, err.c_str());
		CHECK(st_plain.generated_ids == ref_plain.generated_ids,
		      "PD plain request after steered request must match unsteered SingleCpu");

		/* Third: steered checkpointed request with warm unsteered primary CoW -> must NOT pin unsteered blocks */
		CHECK(eng.generate(sreq, st_steered2, nullptr, &err) == 0, err.c_str());
		CHECK(st_steered2.generated_ids == ref_steered.generated_ids,
		      "PD steered checkpointed request (warm) must match steered SingleCpu");
	}

	std::printf("[PASS] test_prefill_decode_prefix_cache_and_short_bypass\n");
}

void test_prefill_decode_overlapped_async_preempt_and_cancel()
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen35, 43434u));
	std::string err;

	auto run_ref = [&](const std::vector<int32_t> &p, uint32_t max_toks, RunStats &rs) {
		EngineOptions ro{};
		ro.mode = ExecMode::SingleCpu;
		ro.model_path = tmp.path();
		ro.context_len = 128u;
		ro.prefill_chunk = 8u;
		ro.temperature = 0.0f;
		ro.prefix_cache_slots = 0u;
		DualGpuEngine re;
		CHECK(re.init(ro, &err) == 0, err.c_str());
		CHECK(re.generate(p, max_toks, rs, nullptr, &err) == 0, err.c_str());
	};

	/* 1. True non-blocking overlap: slot 0 decodes on secondary_ while slot 1 is RemotePrefilling */
	{
		const std::vector<int32_t> p_dec = {2, 3, 4, 5, 6, 7};
		std::vector<int32_t> p_long(48u);
		for (size_t i = 0; i < p_long.size(); i++)
			p_long[i] = static_cast<int32_t>(3u + (i * 5u) % 24u);
		RunStats ref_dec{}, ref_long{};
		run_ref(p_dec, 12u, ref_dec);
		run_ref(p_long, 6u, ref_long);

		EngineOptions opts{};
		opts.mode = ExecMode::PrefillDecode;
		opts.model_path = tmp.path();
		opts.prefill_gpu = GpuChoice::Cpu;
		opts.decode_gpu = GpuChoice::Cpu;
		opts.context_len = 128u;
		opts.prefill_chunk = 8u;
		opts.max_batch_size = 4u;
		opts.temperature = 0.0f;
		opts.prefix_cache_slots = 0u;
		opts.pd_min_prompt_tokens = 0u;

		RunStats st_dec{}, st_long{};
		bool done_dec = false, done_long = false;
		int rc_dec = -1, rc_long = -1;
		uint32_t dec_toks = 0u, long_toks = 0u;
		uint32_t dec_advanced_during_remote_pf = 0u;
		bool submitted_long = false;

		DualGpuEngine eng;
		CHECK(eng.init(opts, &err) == 0, err.c_str());

		BatchSubmitItem item_dec{};
		item_dec.req.prompt_ids = p_dec;
		item_dec.req.max_tokens = 12u;
		item_dec.on_token = [&](int32_t, const std::string &) { dec_toks++; };
		item_dec.on_done = [&](int rc, const RunStats &st, const std::string &e) {
			rc_dec = rc;
			st_dec = st;
			if (rc != 0)
				err = e;
			done_dec = true;
		};
		CHECK(eng.submit_batch_request(std::move(item_dec)) == 0, "submit dec");

		const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
		while (!(done_dec && done_long) && std::chrono::steady_clock::now() < deadline) {
			if (!submitted_long && dec_toks >= 1u) {
				BatchSubmitItem item_long{};
				item_long.req.prompt_ids = p_long;
				item_long.req.max_tokens = 6u;
				item_long.on_token = [&](int32_t, const std::string &) {
					long_toks++;
				};
				item_long.on_done = [&](int rc, const RunStats &st,
				                        const std::string &e) {
					rc_long = rc;
					st_long = st;
					if (rc != 0)
						err = e;
					done_long = true;
				};
				CHECK(eng.submit_batch_request(std::move(item_long)) == 0,
				      "submit long");
				submitted_long = true;
			}
			const uint32_t dec_before = dec_toks;
			const bool has_more = eng.step_batch(&err);
			if (submitted_long && long_toks == 0u && dec_toks > dec_before)
				dec_advanced_during_remote_pf++;
			if (!has_more)
				break;
		}
		CHECK(done_dec && rc_dec == 0, err.c_str());
		CHECK(done_long && rc_long == 0, err.c_str());
		CHECK(st_dec.generated_ids == ref_dec.generated_ids, "overlapped PD slot 0 parity");
		CHECK(st_long.generated_ids == ref_long.generated_ids,
		      "overlapped PD slot 1 parity");
		CHECK(st_long.state_transfer_bytes > 0u, "overlapped PD slot 1 transferred state");
		CHECK(dec_advanced_during_remote_pf > 0u,
		      "slot 0 must decode while slot 1 is RemotePrefilling");
		CHECK(eng.kv_pool_stats().pool.used_blocks == 0u,
		      "overlapped PD released all KV blocks");
	}

	/* 2. Mid-prefill cancellation of slot 1 must not disrupt decoding slot 0, and ring recovers cleanly */
	{
		const std::vector<int32_t> p0 = {2, 3, 4, 5, 6};
		std::vector<int32_t> p1(48u);
		for (size_t i = 0; i < p1.size(); i++)
			p1[i] = static_cast<int32_t>(4u + (i * 3u) % 22u);
		const std::vector<int32_t> p2 = {8, 9, 10, 11, 12, 13, 14, 15, 16, 17};
		RunStats ref0{}, ref2{};
		run_ref(p0, 10u, ref0);
		run_ref(p2, 5u, ref2);

		EngineOptions opts{};
		opts.mode = ExecMode::PrefillDecode;
		opts.model_path = tmp.path();
		opts.prefill_gpu = GpuChoice::Cpu;
		opts.decode_gpu = GpuChoice::Cpu;
		opts.context_len = 128u;
		opts.prefill_chunk = 8u;
		opts.max_batch_size = 4u;
		opts.temperature = 0.0f;
		opts.prefix_cache_slots = 0u;
		opts.pd_min_prompt_tokens = 0u;

		std::atomic<bool> cancel_p1{false};
		RunStats st0{}, st1{}, st2{};
		bool d0 = false, d1 = false, d2 = false;
		int rc0 = -1, rc1 = -1, rc2 = -1;
		uint32_t toks0 = 0u;

		DualGpuEngine eng;
		CHECK(eng.init(opts, &err) == 0, err.c_str());

		BatchSubmitItem it0{};
		it0.req.prompt_ids = p0;
		it0.req.max_tokens = 10u;
		it0.on_token = [&](int32_t, const std::string &) { toks0++; };
		it0.on_done = [&](int rc, const RunStats &st, const std::string &e) {
			rc0 = rc;
			st0 = st;
			if (rc != 0)
				err = e;
			d0 = true;
		};
		CHECK(eng.submit_batch_request(std::move(it0)) == 0, "submit p0");
		/* Advance p0 into Decoding */
		step_batch_until(eng, err, [&]() { return toks0 >= 1u; });
		CHECK(toks0 >= 1u, "p0 entered Decoding");

		BatchSubmitItem it1{};
		it1.req.prompt_ids = p1;
		it1.req.max_tokens = 6u;
		it1.req.cancel_flag = &cancel_p1;
		it1.on_done = [&](int rc, const RunStats &st, const std::string &e) {
			rc1 = rc;
			st1 = st;
			if (rc != 0)
				err = e;
			d1 = true;
		};
		CHECK(eng.submit_batch_request(std::move(it1)) == 0, "submit p1");
		/* Launch p1 RemotePrefilling on primary_, then immediately cancel it */
		(void)eng.step_batch(&err);
		cancel_p1.store(true, std::memory_order_release);

		step_batch_until(eng, err, [&]() { return d0 && d1; });
		CHECK(d0 && rc0 == 0 && st0.generated_ids == ref0.generated_ids,
		      "slot 0 unaffected by slot 1 mid-prefill cancel");
		CHECK(d1 && rc1 == 0 && st1.cancelled, "slot 1 finished cleanly as cancelled");

		/* Follow-up request p2 must succeed cleanly after mid-prefill cancellation */
		BatchSubmitItem it2{};
		it2.req.prompt_ids = p2;
		it2.req.max_tokens = 5u;
		it2.on_done = [&](int rc, const RunStats &st, const std::string &e) {
			rc2 = rc;
			st2 = st;
			if (rc != 0)
				err = e;
			d2 = true;
		};
		CHECK(eng.submit_batch_request(std::move(it2)) == 0, "submit p2");
		step_batch_until(eng, err, [&]() { return d2; });
		CHECK(d2 && rc2 == 0 && st2.generated_ids == ref2.generated_ids,
		      "follow-up request after mid-prefill cancel matches SingleCpu");
		CHECK(eng.kv_pool_stats().pool.used_blocks == 0u,
		      "cancel recovery released all KV blocks");
	}

	/* 3. 4-slot concurrent PrefillDecode with tight KV pool -> secondary_ preemption + 100% parity */
	{
		ScopedTempFile tmp_q3(
			write_tiny_model(ArchKind::Qwen3, 1402u, 2u, 2u, false, 4u, 32u));
		std::vector<std::vector<int32_t>> prompts(4u);
		std::vector<RunStats> refs(4u);
		for (uint32_t r = 0u; r < 4u; r++) {
			prompts[r].resize(24u);
			for (uint32_t i = 0u; i < 24u; i++)
				prompts[r][i] =
					static_cast<int32_t>(3u + ((i * 7u + r * 11u + 1u) % 40u));
			EngineOptions ro{};
			ro.mode = ExecMode::SingleCpu;
			ro.model_path = tmp_q3.path();
			ro.context_len = 128u;
			ro.prefill_chunk = 32u;
			ro.temperature = 0.0f;
			ro.prefix_cache_slots = 0u;
			DualGpuEngine re;
			CHECK(re.init(ro, &err) == 0, err.c_str());
			CHECK(re.generate(prompts[r], 64u, refs[r], nullptr, &err) == 0,
			      err.c_str());
		}

		EngineOptions opts{};
		opts.mode = ExecMode::PrefillDecode;
		opts.model_path = tmp_q3.path();
		opts.prefill_gpu = GpuChoice::Cpu;
		opts.decode_gpu = GpuChoice::Cpu;
		opts.context_len = 128u;
		opts.kv_pool_tokens =
			96u; /* 6 blocks total: 2 x (24+28) = 8 > 6 forces preemption mid-decode */
		opts.prefill_chunk = 16u;
		opts.max_batch_size = 4u;
		opts.temperature = 0.0f;
		opts.prefix_cache_slots = 0u;
		opts.pd_min_prompt_tokens = 0u;

		std::vector<RunStats> got(4u);
		std::vector<bool> done(4u, false);
		std::vector<int> rcs(4u, -1);
		DualGpuEngine eng;
		CHECK(eng.init(opts, &err) == 0, err.c_str());
		for (uint32_t r = 0u; r < 4u; r++) {
			BatchSubmitItem it{};
			it.req.prompt_ids = prompts[r];
			it.req.max_tokens = 64u;
			it.on_done = [&, r](int rc, const RunStats &st, const std::string &e) {
				rcs[r] = rc;
				got[r] = st;
				if (rc != 0)
					err = e;
				done[r] = true;
			};
			CHECK(eng.submit_batch_request(std::move(it)) == 0, "submit tight-pool PD");
		}
		step_batch_until(eng, err,
		                 [&]() { return done[0] && done[1] && done[2] && done[3]; });
		for (uint32_t r = 0u; r < 4u; r++) {
			CHECK(done[r] && rcs[r] == 0, err.c_str());
			CHECK(got[r].generated_ids == refs[r].generated_ids,
			      "4-slot tight-pool PD preemption greedy parity");
		}
		CHECK(eng.kv_pool_stats().preemptions > 0u,
		      "4-slot tight-pool PD must trigger preemption");
		CHECK(eng.kv_pool_stats().pool.used_blocks == 0u,
		      "4-slot PD released all KV blocks");
	}

	/* 4. Decoding slot hitting -ENOSPC while a cold (pos==0) RemotePrefilling slot holds KV blocks must
	 *    preempt and resume rather than terminate early as length-limited; short-prompt bypass must
	 *    record exactly 1 prefix-cache miss (not 2). */
	{
		ScopedTempFile tmp_q3(
			write_tiny_model(ArchKind::Qwen35, 1409u, 2u, 2u, false, 4u, 32u));
		std::vector<int32_t> p_dec(15u), p_rem(64u);
		for (size_t i = 0; i < p_dec.size(); i++)
			p_dec[i] = static_cast<int32_t>(3u + (i * 3u) % 40u);
		for (size_t i = 0; i < p_rem.size(); i++)
			p_rem[i] = static_cast<int32_t>(5u + (i * 5u + 1u) % 40u);

		EngineOptions ro{};
		ro.mode = ExecMode::SingleCpu;
		ro.model_path = tmp_q3.path();
		ro.context_len = 128u;
		ro.prefill_chunk = 32u;
		ro.temperature = 0.0f;
		ro.prefix_cache_slots = 0u;
		DualGpuEngine re;
		CHECK(re.init(ro, &err) == 0, err.c_str());
		RunStats ref_dec{}, ref_rem{};
		GenerateRequest rdec_req{};
		rdec_req.prompt_ids = p_dec;
		rdec_req.max_tokens = 48u;
		rdec_req.logit_bias = {
			{1, -100.0f}}; /* prevent early EOS so decode crosses 3 block boundaries */
		CHECK(re.generate(rdec_req, ref_dec, nullptr, &err) == 0, err.c_str());
		CHECK(ref_dec.generated_ids.size() == 48u, "ref_dec must generate all 48 tokens");
		CHECK(re.generate(p_rem, 4u, ref_rem, nullptr, &err) == 0, err.c_str());
		EngineOptions opts{};
		opts.mode = ExecMode::PrefillDecode;
		opts.model_path = tmp_q3.path();
		opts.prefill_gpu = GpuChoice::Cpu;
		opts.decode_gpu = GpuChoice::Cpu;
		opts.context_len = 128u;
		opts.kv_pool_tokens =
			112u; /* 7 blocks: p_dec (1 blk) + p_rem (4 blks) + 2 headroom -> -ENOSPC at pos=48 */
		opts.prefill_chunk = 1u;
		opts.max_batch_size = 4u;
		opts.temperature = 0.0f;
		opts.prefix_cache_slots = 4u;
		opts.prefix_cache_mb = 32u;
		opts.pd_min_prompt_tokens =
			24u; /* p_dec (16 < 24) takes local bypass; p_rem (48 >= 24) remote */
		bool d0 = false, d1 = false;
		int rc0 = -1, rc1 = -1;
		uint32_t t0 = 0u;
		RunStats st0{}, st1{};
		DualGpuEngine eng;
		CHECK(eng.init(opts, &err) == 0, err.c_str());

		BatchSubmitItem it0{};
		it0.req.prompt_ids = p_dec;
		it0.req.max_tokens = 48u;
		it0.req.logit_bias = {{1, -100.0f}};
		it0.on_token = [&](int32_t, const std::string &) { t0++; };
		it0.on_done = [&](int rc, const RunStats &st, const std::string &e) {
			rc0 = rc;
			st0 = st;
			if (rc != 0)
				err = e;
			d0 = true;
		};
		CHECK(eng.submit_batch_request(std::move(it0)) == 0, "submit p_dec");
		step_batch_until(eng, err, [&]() { return t0 >= 1u; });
		CHECK(t0 >= 1u, "p_dec entered Decoding via local bypass");
		CHECK(eng.prefix_cache_stats().misses == 1u,
		      "short-prompt local bypass must record exactly 1 prefix-cache miss");

		BatchSubmitItem it1{};
		it1.req.prompt_ids = p_rem;
		it1.req.max_tokens = 4u;
		it1.on_done = [&](int rc, const RunStats &st, const std::string &e) {
			rc1 = rc;
			st1 = st;
			if (rc != 0)
				err = e;
			d1 = true;
		};
		CHECK(eng.submit_batch_request(std::move(it1)) == 0, "submit p_rem");
		step_batch_until(eng, err, [&]() { return d0 && d1; });
		CHECK(d0 && rc0 == 0 && st0.generated_ids == ref_dec.generated_ids,
		      "decoding slot alongside cold RemotePrefilling slot must preempt+resume "
		      "without truncation");
		CHECK(d1 && rc1 == 0 && st1.generated_ids == ref_rem.generated_ids,
		      "remote prefilling slot completed with exact greedy parity");
		CHECK(eng.kv_pool_stats().preemptions > 0u,
		      "tight 2-slot decode + cold RemotePrefilling must trigger preemption");
	}

	std::printf("[PASS] test_prefill_decode_overlapped_async_preempt_and_cancel\n");
}

void test_prefill_accel_bypass_prefix_cancel()
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen35, 51515u, 2u, 2u, false, 4u, 16u,
	                                    GgmlType::F32, 4u));
	std::string err;

	/* 1. Validation errors: split_layer >= n_layers -> -EINVAL, n_layers < 2 -> -EINVAL */
	{
		EngineOptions bad{};
		bad.mode = ExecMode::PrefillAccel;
		bad.model_path = tmp.path();
		bad.prefill_gpu = GpuChoice::Cpu;
		bad.decode_gpu = GpuChoice::Cpu;
		bad.split_layer = 4u; /* == n_layers */
		bad.context_len = 64u;
		DualGpuEngine e;
		CHECK(e.init(bad, &err) == -EINVAL,
		      "PrefillAccel split_layer >= n_layers must fail -EINVAL");

		ScopedTempFile tmp1(write_tiny_model(ArchKind::Qwen3, 51516u, 2u, 2u, false, 4u,
		                                     16u, GgmlType::F32, 1u));
		bad.model_path = tmp1.path();
		bad.split_layer = 0u;
		DualGpuEngine e1;
		CHECK(e1.init(bad, &err) == -EINVAL, "PrefillAccel n_layers < 2 must fail -EINVAL");
	}

	auto run_ref = [&](const std::vector<int32_t> &prompt, uint32_t max_tok, RunStats &out) {
		EngineOptions ro{};
		ro.mode = ExecMode::SingleCpu;
		ro.model_path = tmp.path();
		ro.context_len = 128u;
		ro.prefill_chunk = 32u;
		ro.temperature = 0.0f;
		ro.prefix_cache_slots = 0u;
		DualGpuEngine re;
		CHECK(re.init(ro, &err) == 0, err.c_str());
		CHECK(re.generate(prompt, max_tok, out, nullptr, &err) == 0, err.c_str());
	};

	std::vector<int32_t> short_p(8u), cold_p(36u), ext_p(60u), dec_p(10u), cancel_p(52u);
	for (size_t i = 0; i < 60u; i++) {
		const int32_t tok = static_cast<int32_t>(3u + ((i * 5u + 2u) % 32u));
		if (i < short_p.size())
			short_p[i] = static_cast<int32_t>(11u + (i % 15u));
		if (i < cold_p.size())
			cold_p[i] = tok;
		ext_p[i] = (i < 32u) ? tok : static_cast<int32_t>(7u + ((i * 3u) % 28u));
		if (i < dec_p.size())
			dec_p[i] = static_cast<int32_t>(4u + (i % 19u));
		if (i < cancel_p.size())
			cancel_p[i] = static_cast<int32_t>(9u + ((i * 11u) % 27u));
	}
	RunStats ref_short{}, ref_cold{}, ref_ext{}, ref_dec{};
	run_ref(short_p, 4u, ref_short);
	run_ref(cold_p, 4u, ref_cold);
	run_ref(ext_p, 4u, ref_ext);
	run_ref(dec_p, 12u, ref_dec);

	const std::string cache_dir = "/tmp/cinder_pa_disk_test_" + std::to_string(getpid());
	std::error_code ec;
	std::filesystem::remove_all(cache_dir, ec);

	/* 2. Short-prompt bypass + RAM/SSD prefix cache hit + long suffix offload on [0, K) */
	{
		EngineOptions opts{};
		opts.mode = ExecMode::PrefillAccel;
		opts.model_path = tmp.path();
		opts.prefill_gpu = GpuChoice::Cpu;
		opts.decode_gpu = GpuChoice::Cpu;
		opts.split_layer = 2u;
		opts.context_len = 128u;
		opts.prefill_chunk = 16u;
		opts.max_batch_size = 4u;
		opts.wire_f32 = true;
		opts.force_staged = true;
		opts.temperature = 0.0f;
		opts.prefix_cache_slots = 8u;
		opts.prefix_cache_mb = 64u;
		opts.prefix_cache_disk_mb = 64u;
		opts.prefix_cache_dir = cache_dir;
		opts.pd_min_prompt_tokens = 20u;

		{
			DualGpuEngine eng;
			CHECK(eng.init(opts, &err) == 0, err.c_str());
			RunStats st_short{}, st_cold{};
			CHECK(eng.generate(short_p, 4u, st_short, nullptr, &err) == 0, err.c_str());
			CHECK(st_short.generated_ids == ref_short.generated_ids,
			      "PA short bypass parity");
			CHECK(st_short.state_transfer_bytes == 0u,
			      "PA short bypass must have zero state transfer");

			GenerateRequest creq{};
			creq.prompt_ids = cold_p;
			creq.max_tokens = 4u;
			creq.prefix_checkpoint_pos = 32u;
			CHECK(eng.generate(creq, st_cold, nullptr, &err) == 0, err.c_str());
			CHECK(st_cold.generated_ids == ref_cold.generated_ids,
			      "PA cold offload parity");
			CHECK(st_cold.state_transfer_bytes > 0u,
			      "PA cold offload transfers [0, K) + BoundaryHidden");

			/* Also verify score_sequence / embed_sequence / project_hidden_to_logits on secondary_ */
			std::vector<float> emb;
			CHECK(eng.embed_sequence(short_p, EmbedPoolMode::LastToken, true, emb,
			                         &err) == 0,
			      err.c_str());
			CHECK(!emb.empty(), "PA embed_sequence non-empty");
			ScoreSequenceOptions sopts{};
			ScoreSequenceResult sres{};
			CHECK(eng.score_sequence(short_p, sopts, sres, &err) == 0, err.c_str());
			CHECK(sres.target_ids.size() == short_p.size() - 1u,
			      "PA score_sequence count");
			eng.shutdown();
		}

		/* Second engine instance: cold RAM, warm SSD PrefixDiskStore -> prefix hit + [0, K) slice restore */
		{
			DualGpuEngine eng2;
			CHECK(eng2.init(opts, &err) == 0, err.c_str());
			RunStats st_ext{};
			CHECK(eng2.generate(ext_p, 4u, st_ext, nullptr, &err) == 0, err.c_str());
			CHECK(st_ext.generated_ids == ref_ext.generated_ids,
			      "PA SSD prefix hit + long suffix parity");
			CHECK(st_ext.prefix_cache_hit && st_ext.cached_prompt_tokens == 32u,
			      "PA restored 32-token checkpoint from SSD PrefixDiskStore");
			CHECK(eng2.prefix_cache_stats().disk_hits > 0u, "PA SSD disk_hits > 0");
			CHECK(st_ext.state_transfer_bytes > 0u,
			      "PA offloaded long suffix after SSD hit");
		}
	}
	std::filesystem::remove_all(cache_dir, ec);

	/* 3. Concurrent decode on secondary_ overlapped with PrefillAccel [0, K) + BoundaryHidden + mid-prefill cancel */
	{
		EngineOptions opts{};
		opts.mode = ExecMode::PrefillAccel;
		opts.model_path = tmp.path();
		opts.prefill_gpu = GpuChoice::Cpu;
		opts.decode_gpu = GpuChoice::Cpu;
		opts.split_layer = 2u;
		opts.context_len = 128u;
		opts.prefill_chunk = 12u;
		opts.max_batch_size = 4u;
		opts.wire_f32 = true;
		opts.force_staged = true;
		opts.temperature = 0.0f;
		opts.prefix_cache_slots = 0u;
		opts.pd_min_prompt_tokens = 0u;

		bool d0 = false, d1 = false;
		int rc0 = -1, rc1 = -1;
		uint32_t toks0 = 0u, toks1 = 0u, overlap_toks0 = 0u;
		RunStats st0{}, st1{};
		std::atomic<bool> cancel_flag{false};
		bool dc0 = false, dc1 = false, dc2 = false;
		int rcc0 = -1, rcc1 = -1, rcc2 = -1;
		uint32_t tc0 = 0u;
		RunStats stc0{}, stc1{}, stc2{};

		DualGpuEngine eng;
		CHECK(eng.init(opts, &err) == 0, err.c_str());

		/* First: true overlap proof (dec_p decoding while ext_p remote prefilling) */
		BatchSubmitItem it0{};
		it0.req.prompt_ids = dec_p;
		it0.req.max_tokens = 12u;
		it0.on_token = [&](int32_t, const std::string &) {
			toks0++;
			if (toks1 == 0u)
				overlap_toks0++;
		};
		it0.on_done = [&](int rc, const RunStats &st, const std::string &e) {
			rc0 = rc;
			st0 = st;
			if (rc != 0)
				err = e;
			d0 = true;
		};
		CHECK(eng.submit_batch_request(std::move(it0)) == 0, "PA submit dec_p");
		step_batch_until(eng, err, [&]() { return toks0 >= 1u; });
		CHECK(toks0 >= 1u, "PA dec_p entered Decoding");
		overlap_toks0 = 0u;

		BatchSubmitItem it1{};
		it1.req.prompt_ids = ext_p;
		it1.req.max_tokens = 4u;
		it1.on_token = [&](int32_t, const std::string &) { toks1++; };
		it1.on_done = [&](int rc, const RunStats &st, const std::string &e) {
			rc1 = rc;
			st1 = st;
			if (rc != 0)
				err = e;
			d1 = true;
		};
		CHECK(eng.submit_batch_request(std::move(it1)) == 0, "PA submit ext_p");
		step_batch_until(eng, err, [&]() { return d0 && d1; });
		CHECK(d0 && rc0 == 0 && st0.generated_ids == ref_dec.generated_ids,
		      "PA overlapped dec_p parity");
		CHECK(d1 && rc1 == 0 && st1.generated_ids == ref_ext.generated_ids,
		      "PA overlapped ext_p parity");
		CHECK(overlap_toks0 >= 2u,
		      "PA active decode must advance while slot 1 is RemotePrefilling");

		/* Second: mid-prefill cancellation isolation + follow-up recovery */
		BatchSubmitItem ci0{};
		ci0.req.prompt_ids = dec_p;
		ci0.req.max_tokens = 12u;
		ci0.on_token = [&](int32_t, const std::string &) { tc0++; };
		ci0.on_done = [&](int rc, const RunStats &st, const std::string &e) {
			rcc0 = rc;
			stc0 = st;
			if (rc != 0)
				err = e;
			dc0 = true;
		};
		CHECK(eng.submit_batch_request(std::move(ci0)) == 0,
		      "PA cancel test submit slot 0");
		step_batch_until(eng, err, [&]() { return tc0 >= 1u; });
		CHECK(tc0 >= 1u, "PA cancel test slot 0 entered Decoding");
		BatchSubmitItem ci1{};
		ci1.req.prompt_ids = cancel_p;
		ci1.req.max_tokens = 4u;
		ci1.req.cancel_flag = &cancel_flag;
		ci1.on_done = [&](int rc, const RunStats &st, const std::string &e) {
			rcc1 = rc;
			stc1 = st;
			if (rc != 0)
				err = e;
			dc1 = true;
		};
		CHECK(eng.submit_batch_request(std::move(ci1)) == 0,
		      "PA cancel test submit slot 1");
		(void)eng.step_batch(&err);
		cancel_flag.store(true, std::memory_order_release);
		step_batch_until(eng, err, [&]() { return dc0 && dc1; });
		CHECK(dc0 && rcc0 == 0 && stc0.generated_ids == ref_dec.generated_ids,
		      "PA slot 0 unaffected by mid-prefill cancel");
		CHECK(dc1 && rcc1 == 0 && stc1.cancelled, "PA slot 1 cancelled cleanly");

		BatchSubmitItem ci2{};
		ci2.req.prompt_ids = cold_p;
		ci2.req.max_tokens = 4u;
		ci2.on_done = [&](int rc, const RunStats &st, const std::string &e) {
			rcc2 = rc;
			stc2 = st;
			if (rc != 0)
				err = e;
			dc2 = true;
		};
		CHECK(eng.submit_batch_request(std::move(ci2)) == 0, "PA post-cancel submit");
		step_batch_until(eng, err, [&]() { return dc2; });
		CHECK(dc2 && rcc2 == 0 && stc2.generated_ids == ref_cold.generated_ids,
		      "PA post-cancel follow-up matches SingleCpu");
		CHECK(eng.kv_pool_stats().pool.used_blocks == 0u, "PA released all KV blocks");
	}

	std::printf("[PASS] test_prefill_accel_bypass_prefix_cancel\n");
}

void test_batch_dynamic_kv_grow_and_nvme_swap(bool cpu_only)
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen3, 1901u, 2u, 2u, false, 4u, 32u));
	const ExecMode mode = cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;

	std::vector<std::vector<int32_t>> prompts(4u);
	for (uint32_t r = 0u; r < 4u; r++) {
		prompts[r].resize(24u);
		for (uint32_t i = 0u; i < 24u; i++)
			prompts[r][i] = static_cast<int32_t>(3u + ((i * 7u + r * 13u + 1u) % 40u));
	}
	constexpr uint32_t kGen = 28u;

	/* Reference single-slot greedy token IDs */
	std::vector<std::vector<int32_t>> ref_ids(4u);
	{
		EngineOptions ro{};
		ro.mode = mode;
		ro.model_path = tmp.path();
		ro.context_len = 128u;
		ro.prefill_chunk = 32u;
		ro.temperature = 0.0f;
		ro.prefix_cache_slots = 0u;
		ro.kv_pool_grow = false;
		DualGpuEngine reng;
		std::string err;
		CHECK(reng.init(ro, &err) == 0, err.c_str());
		for (uint32_t r = 0u; r < 4u; r++) {
			RunStats st{};
			CHECK(reng.generate(prompts[r], kGen, st, nullptr, &err) == 0, err.c_str());
			ref_ids[r] = st.generated_ids;
		}
	}

	/* 1. Dynamic KV pool growth avoids preemption when kv_pool_tokens == 0 and kv_pool_grow == true */
	{
		EngineOptions bo{};
		bo.mode = mode;
		bo.model_path = tmp.path();
		bo.context_len = 128u;
		bo.prefill_chunk = 32u;
		bo.temperature = 0.0f;
		bo.max_batch_size = 4u;
		bo.kv_pool_tokens =
			0u; /* auto: starts at 128 toks (8 blks), grows up to 512 toks (32 blks) */
		bo.kv_pool_grow = true;
		bo.prefix_cache_slots = 0u;

		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(bo, &err) == 0, err.c_str());
		const auto init_st = eng.kv_pool_stats();
		CHECK(init_st.pool.initial_blocks == 8u && init_st.pool.max_blocks == 32u &&
		              init_st.pool.total_blocks == 8u && init_st.pool.grow_count == 0u,
		      "dynamic KV pool starts at initial_blocks=8 with max_blocks=32");

		std::vector<std::vector<int32_t>> got(4u);
		std::vector<int> rcs(4u, -1);
		uint32_t done = 0u;
		for (uint32_t r = 0u; r < 4u; r++) {
			BatchSubmitItem item{};
			item.req.prompt_ids = prompts[r];
			item.req.max_tokens = kGen;
			item.on_done = [&, r](int rc, const RunStats &st, const std::string &) {
				rcs[r] = rc;
				got[r] = st.generated_ids;
				done++;
			};
			CHECK(eng.submit_batch_request(std::move(item)) == 0, "submit grow req");
		}
		while (done < 4u) {
			if (!eng.step_batch(&err))
				break;
		}
		CHECK(done == 4u, "all 4 dynamic-grow requests finished");
		for (uint32_t r = 0u; r < 4u; r++) {
			CHECK(rcs[r] == 0 && got[r] == ref_ids[r],
			      "dynamic-grow request matches single-slot reference");
		}
		const auto end_st = eng.kv_pool_stats();
		CHECK(end_st.pool.grow_count >= 1u &&
		              end_st.pool.total_blocks > init_st.pool.initial_blocks,
		      "dynamic KV pool grew on demand");
		CHECK(end_st.preemptions == 0u, "dynamic KV growth avoided preemption");
	}

	/* 2. Forced preemption with bounded RAM -> ephemeral NVMe .cswp spill & restore */
	{
		char tmpl[] = "/tmp/cinder_batch_swap_XXXXXX";
		char *d = ::mkdtemp(tmpl);
		CHECK(d != nullptr, "mkdtemp for batch kv swap");
		std::string swap_dir = d ? d : "";

		EngineOptions bo{};
		bo.mode = mode;
		bo.model_path = tmp.path();
		bo.context_len = 128u;
		bo.prefill_chunk = 32u;
		bo.temperature = 0.0f;
		bo.max_batch_size = 4u;
		bo.kv_pool_tokens = 96u; /* fixed 6 blocks -> forces preemption */
		bo.kv_pool_grow = false;
		bo.prefix_cache_slots = 0u;
		bo.kv_swap_ram_mb = 0u; /* spill preempted slots directly to NVMe */
		bo.kv_swap_disk_mb = 64u;
		bo.kv_swap_dir = swap_dir;
		bo.kv_swap_disk_writes_gb = 10u;

		{
			DualGpuEngine eng;
			std::string err;
			CHECK(eng.init(bo, &err) == 0, err.c_str());

			std::vector<std::vector<int32_t>> got(4u);
			std::vector<int> rcs(4u, -1);
			uint32_t done = 0u;
			for (uint32_t r = 0u; r < 4u; r++) {
				BatchSubmitItem item{};
				item.req.prompt_ids = prompts[r];
				item.req.max_tokens = kGen;
				item.on_done = [&, r](int rc, const RunStats &st,
				                      const std::string &) {
					rcs[r] = rc;
					got[r] = st.generated_ids;
					done++;
				};
				CHECK(eng.submit_batch_request(std::move(item)) == 0,
				      "submit swap req");
			}
			while (done < 4u) {
				if (!eng.step_batch(&err))
					break;
			}
			CHECK(done == 4u, "all 4 NVMe-swapped requests finished");
			for (uint32_t r = 0u; r < 4u; r++) {
				CHECK(rcs[r] == 0 && got[r] == ref_ids[r],
				      "NVMe-swapped request matches single-slot reference");
			}
			const auto kvs = eng.kv_pool_stats();
			const auto sws = eng.kv_swap_stats();
			CHECK(kvs.preemptions >= 1u,
			      "preemptions triggered under tight fixed pool");
			CHECK(sws.disk_enabled && sws.errors == 0u && sws.ram_entries == 0u &&
			              sws.disk_entries == 0u,
			      "NVMe swap drained cleanly with zero errors");
		}
		if (!swap_dir.empty()) {
			(void)::unlink((swap_dir + "/.sweep.lock").c_str());
			(void)::rmdir(swap_dir.c_str());
		}
	}

	/* 3. CLI flag parsing for --kv-pool-grow / --no-kv-pool-grow / --kv-swap-* */
	if (cpu_only) {
		EngineOptions o{};
		cinder::cli::EngineCliState st{};
		const char *argv[] = {"prog",
		                      "--no-kv-pool-grow",
		                      "--kv-swap-ram-mb",
		                      "512",
		                      "--kv-swap-disk-mb",
		                      "4096",
		                      "--kv-swap-dir",
		                      "/tmp/cswp-test",
		                      "--kv-swap-disk-writes-gb",
		                      "15"};
		int argc = static_cast<int>(sizeof(argv) / sizeof(argv[0]));
		for (int i = 1; i < argc; i++) {
			int r = cinder::cli::try_parse_engine_flag(argc, const_cast<char **>(argv),
			                                           i, o, st);
			CHECK(r == 1, "parse kv-grow/swap CLI flag");
		}
		CHECK(!o.kv_pool_grow && o.kv_swap_ram_mb == 512u && o.kv_swap_disk_mb == 4096u &&
		              o.kv_swap_dir == "/tmp/cswp-test" && o.kv_swap_disk_writes_gb == 15u,
		      "CLI kv-grow and kv-swap flags parsed cleanly");
	}

	/* 4. One-sided full-attention SWA LayerSplit dynamic KV growth (primary has 0 paged KV layers) */
	{
		ScopedTempFile swa_tmp(
			write_tiny_swa_model(1902u, {16u, 16u, 0u, 0u}, /*yarn=*/false));
		EngineOptions base{};
		base.mode = ExecMode::LayerSplit;
		base.model_path = swa_tmp.path();
		base.split_layer =
			2u; /* layers 0..1 SWA-only (0 paged KV), layers 2..3 FullAttention */
		base.first_gpu = GpuChoice::Cpu;
		base.second_gpu = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
		base.wire_f32 = true;
		base.context_len = 128u;
		base.prefill_chunk = 32u;
		base.temperature = 0.0f;
		base.prefix_cache_slots = 0u;
		base.kv_pool_grow = false;

		std::vector<std::vector<int32_t>> swa_ref(4u);
		{
			DualGpuEngine reng;
			std::string err;
			CHECK(reng.init(base, &err) == 0, err.c_str());
			for (uint32_t r = 0u; r < 4u; r++) {
				RunStats st{};
				CHECK(reng.generate(prompts[r], kGen, st, nullptr, &err) == 0,
				      err.c_str());
				swa_ref[r] = st.generated_ids;
			}
		}

		EngineOptions bo = base;
		bo.max_batch_size = 4u;
		bo.kv_pool_tokens = 0u;
		bo.kv_pool_grow = true;
		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(bo, &err) == 0, err.c_str());
		const auto init_st = eng.kv_pool_stats();
		CHECK(init_st.pool.initial_blocks == 8u && init_st.pool.max_blocks == 32u &&
		              init_st.pool.grow_count == 0u,
		      "one-sided SWA LayerSplit starts at 8/32 blocks");

		std::vector<std::vector<int32_t>> got(4u);
		std::vector<int> rcs(4u, -1);
		uint32_t done = 0u;
		for (uint32_t r = 0u; r < 4u; r++) {
			BatchSubmitItem item{};
			item.req.prompt_ids = prompts[r];
			item.req.max_tokens = kGen;
			item.on_done = [&, r](int rc, const RunStats &st, const std::string &) {
				rcs[r] = rc;
				got[r] = st.generated_ids;
				done++;
			};
			CHECK(eng.submit_batch_request(std::move(item)) == 0,
			      "submit one-sided SWA LS req");
		}
		while (done < 4u) {
			if (!eng.step_batch(&err))
				break;
		}
		CHECK(done == 4u, "all 4 one-sided SWA LayerSplit grow requests finished");
		for (uint32_t r = 0u; r < 4u; r++) {
			CHECK(rcs[r] == 0 && got[r] == swa_ref[r],
			      "one-sided SWA LayerSplit dynamic grow parity");
		}
		const auto end_st = eng.kv_pool_stats();
		CHECK(end_st.pool.grow_count >= 1u &&
		              end_st.pool.total_blocks > init_st.pool.initial_blocks &&
		              end_st.preemptions == 0u,
		      "one-sided SWA LayerSplit grew cleanly without preemption");
	}

	/*
	 * 5. Beyond-initial-blocks regression suite (context_len=5120 -> initial_blocks=256 (4096 toks),
	 *    max_blocks=320 (5120 toks)):
	 *    (a) prompt > initial_blocks * 16 admitted and grown dynamically
	 *    (b) solo ExecMode::Speculative (DraftMode::Ngram) verify window crossing initial_blocks * 16
	 *    (c) cold PrefixCache (.cpx) restore > initial_blocks * 16 grows instead of discarding hit
	 *    (d) score_sequence() > initial_blocks * 16 grows via reserve_slot0_or_grow()
	 */
	{
		ScopedTempFile long_tmp(write_tiny_model(ArchKind::Qwen3, 1903u, 2u, 2u, false, 4u,
		                                         16u, GgmlType::F32, /*n_trunk=*/1u,
		                                         /*context_len=*/5120u));
		/* Repeating 8-token motif so N-gram drafts across the 4096-token boundary. */
		std::vector<int32_t> prompt_4112(4112u);
		for (uint32_t i = 0u; i < 4112u; i++)
			prompt_4112[i] = static_cast<int32_t>(4u + (i % 8u));
		std::vector<int32_t> prompt_4094(prompt_4112.begin(), prompt_4112.begin() + 4094u);
		std::vector<int32_t> prompt_4120 = prompt_4112;
		for (uint32_t i = 0u; i < 8u; i++)
			prompt_4120.push_back(static_cast<int32_t>(12u + i));

		/* Reference greedy outputs with static pool (kv_pool_grow = false) */
		std::vector<int32_t> ref_4112, ref_4094;
		{
			EngineOptions ro{};
			ro.mode = mode;
			ro.model_path = long_tmp.path();
			ro.context_len = 5120u;
			ro.prefill_chunk = 512u;
			ro.temperature = 0.0f;
			ro.max_batch_size = 1u;
			ro.prefix_cache_slots = 0u;
			ro.kv_pool_grow = false;
			DualGpuEngine reng;
			std::string err;
			CHECK(reng.init(ro, &err) == 0, err.c_str());
			RunStats st1{}, st2{};
			CHECK(reng.generate(prompt_4112, 4u, st1, nullptr, &err) == 0, err.c_str());
			CHECK(reng.generate(prompt_4094, 8u, st2, nullptr, &err) == 0, err.c_str());
			ref_4112 = st1.generated_ids;
			ref_4094 = st2.generated_ids;
		}

		/* (a) Prompt > initial_blocks * 16 (257 blocks > 256 initial) + (c) warm .cpx */
		char pfx_tmpl[] = "/tmp/cinder_grow_pfx_XXXXXX";
		char *pd = ::mkdtemp(pfx_tmpl);
		CHECK(pd != nullptr, "mkdtemp for grow prefix cache");
		std::string pfx_dir = pd ? pd : "";
		{
			EngineOptions bo{};
			bo.mode = mode;
			bo.model_path = long_tmp.path();
			bo.context_len = 5120u;
			bo.prefill_chunk = 512u;
			bo.temperature = 0.0f;
			bo.max_batch_size = 1u;
			bo.kv_pool_tokens = 0u;
			bo.kv_pool_grow = true;
			bo.prefix_cache_slots = 2u;
			bo.prefix_cache_mb = 64u;
			bo.prefix_cache_disk_mb = 64u;
			bo.prefix_cache_dir = pfx_dir;

			DualGpuEngine eng;
			std::string err;
			CHECK(eng.init(bo, &err) == 0, err.c_str());
			const auto init_st = eng.kv_pool_stats();
			CHECK(init_st.pool.initial_blocks == 256u &&
			              init_st.pool.max_blocks == 320u &&
			              init_st.pool.grow_count == 0u,
			      "5120-ctx starts at 256/320 blocks");

			GenerateRequest req{};
			req.prompt_ids = prompt_4112;
			req.max_tokens = 4u;
			req.prefix_checkpoint_pos = 4112u;
			RunStats st{};
			CHECK(eng.generate(req, st, nullptr, &err) == 0, err.c_str());
			CHECK(st.generated_ids == ref_4112,
			      "prompt > initial_blocks*16 exact greedy parity");
			const auto end_st = eng.kv_pool_stats();
			CHECK(end_st.pool.grow_count >= 1u && end_st.pool.total_blocks >= 257u,
			      "prompt > initial_blocks*16 grew KV pool dynamically");
			eng.shutdown();
		}

		/* (c) Fresh engine restores 4112-tok .cpx prefix (> initial_blocks*16) via grow */
		{
			EngineOptions bo{};
			bo.mode = mode;
			bo.model_path = long_tmp.path();
			bo.context_len = 5120u;
			bo.prefill_chunk = 512u;
			bo.temperature = 0.0f;
			bo.max_batch_size = 1u;
			bo.kv_pool_tokens = 0u;
			bo.kv_pool_grow = true;
			bo.prefix_cache_slots = 2u;
			bo.prefix_cache_mb = 64u;
			bo.prefix_cache_disk_mb = 64u;
			bo.prefix_cache_dir = pfx_dir;

			DualGpuEngine eng;
			std::string err;
			CHECK(eng.init(bo, &err) == 0, err.c_str());
			CHECK(eng.kv_pool_stats().pool.total_blocks == 256u,
			      "cold restore engine starts at 256 blocks");
			RunStats st{};
			CHECK(eng.generate(prompt_4120, 2u, st, nullptr, &err) == 0, err.c_str());
			CHECK(st.prefix_cache_hit && st.cached_prompt_tokens >= 4096u,
			      "cold PrefixCache restore > initial_blocks*16 preserved hit via "
			      "grow");
			const auto end_st = eng.kv_pool_stats();
			CHECK(end_st.pool.grow_count >= 1u && end_st.pool.total_blocks >= 258u,
			      "cold PrefixCache restore triggered dynamic KV growth");
			eng.shutdown();
		}
		if (!pfx_dir.empty()) {
			std::error_code ec;
			std::filesystem::remove_all(pfx_dir, ec);
		}

		/* (b) Solo ExecMode::Speculative (DraftMode::Ngram) crossing initial_blocks * 16 */
		{
			EngineOptions so{};
			so.mode = ExecMode::Speculative;
			so.draft_mode = DraftMode::Ngram;
			so.target_gpu = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
			so.model_path = long_tmp.path();
			so.context_len = 5120u;
			so.prefill_chunk = 512u;
			so.draft_tokens = 4u;
			so.draft_tokens_explicit = true;
			so.temperature = 0.0f;
			so.max_batch_size = 1u;
			so.kv_pool_tokens = 0u;
			so.kv_pool_grow = true;
			so.prefix_cache_slots = 0u;

			DualGpuEngine eng;
			std::string err;
			CHECK(eng.init(so, &err) == 0, err.c_str());
			CHECK(eng.kv_pool_stats().pool.total_blocks == 256u,
			      "solo spec engine starts at 256 blocks");
			RunStats st{};
			CHECK(eng.generate(prompt_4094, 8u, st, nullptr, &err) == 0, err.c_str());
			CHECK(st.generated_ids == ref_4094,
			      "solo spec crossing initial_blocks*16 exact greedy parity");
			const auto end_st = eng.kv_pool_stats();
			CHECK(end_st.pool.grow_count >= 1u && end_st.pool.total_blocks > 256u,
			      "solo spec verify window grew KV pool across initial_blocks*16");
		}

		/* (d) score_sequence() > initial_blocks * 16 grows via reserve_slot0_or_grow() */
		{
			EngineOptions sco{};
			sco.mode = mode;
			sco.model_path = long_tmp.path();
			sco.context_len = 5120u;
			sco.prefill_chunk = 512u;
			sco.temperature = 0.0f;
			sco.max_batch_size = 1u;
			sco.kv_pool_tokens = 0u;
			sco.kv_pool_grow = true;
			sco.prefix_cache_slots = 0u;

			DualGpuEngine eng;
			std::string err;
			CHECK(eng.init(sco, &err) == 0, err.c_str());
			CHECK(eng.kv_pool_stats().pool.total_blocks == 256u,
			      "score_sequence engine starts at 256 blocks");
			ScoreSequenceOptions sopts{};
			sopts.score_start_pos = 4100u;
			ScoreSequenceResult sres{};
			CHECK(eng.score_sequence(prompt_4112, sopts, sres, &err) == 0, err.c_str());
			CHECK(sres.target_ids.size() == 4111u - 4100u,
			      "score_sequence beyond initial_blocks*16 scored tail positions");
			const auto end_st = eng.kv_pool_stats();
			CHECK(end_st.pool.grow_count >= 1u && end_st.pool.total_blocks >= 257u,
			      "score_sequence beyond initial_blocks*16 grew KV pool dynamically");
		}
	}

	std::printf("[PASS] test_batch_dynamic_kv_grow_and_nvme_swap (%s)\n",
	            cpu_only ? "cpu" : "metal");
}

void test_batch_moe_expert_cache(bool cpu_only)
{
	const std::string path = write_tiny_model(ArchKind::Qwen35Moe, 0x4B0Eu);
	ScopedTempFile guard(path);

	const std::vector<std::vector<int32_t>> prompts = {
		{2, 5, 9, 13, 17, 21, 25, 29, 3, 7},
		{4, 8, 12, 16, 20, 24, 28, 32, 6, 10, 14, 18},
		{11, 15, 19, 23, 27, 31, 35, 39, 12, 16, 20},
		{3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39},
	};
	constexpr uint32_t kGenTokens = 6u;

	auto run_batch = [&](const EngineOptions &opts, std::vector<std::vector<int32_t>> &out_toks,
	                     MoeCacheStats &out_stats) -> bool {
		DualGpuEngine eng;
		std::string err;
		if (eng.init(opts, &err) != 0) {
			std::fprintf(stderr, "  moe_cache init failed: %s\n", err.c_str());
			return false;
		}
		out_toks.assign(prompts.size(), {});
		std::vector<int> rcs(prompts.size(), -1);
		uint32_t done = 0u;
		for (size_t i = 0u; i < prompts.size(); ++i) {
			BatchSubmitItem item{};
			item.req.prompt_ids = prompts[i];
			item.req.max_tokens = kGenTokens;
			item.req.temperature = 0.0f;
			item.req.seed = 42u + i;
			item.on_done = [&, i](int rc, const RunStats &st, const std::string &gerr) {
				rcs[i] = rc;
				out_toks[i] = st.generated_ids;
				if (rc != 0) {
					std::fprintf(stderr,
					             "  moe_cache batch[%zu] failed (%d): %s\n", i,
					             rc, gerr.c_str());
				}
				done++;
			};
			if (eng.submit_batch_request(std::move(item)) != 0) {
				eng.shutdown();
				return false;
			}
		}
		uint32_t guard = 0u;
		while (done < prompts.size() && guard++ < 512u) {
			if (!eng.step_batch(&err))
				break;
		}
		if (done < prompts.size()) {
			std::fprintf(stderr, "  moe_cache batch incomplete (%u/%zu): %s\n", done,
			             prompts.size(), err.c_str());
			eng.shutdown();
			return false;
		}
		out_stats = eng.moe_cache_stats();
		eng.shutdown();
		for (int rc : rcs) {
			if (rc != 0)
				return false;
		}
		return true;
	};

	EngineOptions ref_opts{};
	ref_opts.mode = cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;
	ref_opts.model_path = path;
	ref_opts.context_len = 128u;
	ref_opts.max_batch_size = 4u;
	ref_opts.prefix_cache_slots = 0u;
	std::vector<std::vector<int32_t>> ref_toks;
	MoeCacheStats ref_stats{};
	CHECK(run_batch(ref_opts, ref_toks, ref_stats),
	      "moe_cache uncached reference run succeeds");
	CHECK(!ref_stats.enabled, "uncached reference has moe_cache disabled");

	/* 1. Single device with moe_cache_slots = 2 (E = 4) */
	{
		EngineOptions o = ref_opts;
		o.moe_cache_slots = 2u;
		o.moe_cold_tier = MoeColdTier::Auto;
		std::vector<std::vector<int32_t>> got;
		MoeCacheStats st{};
		CHECK(run_batch(o, got, st), "moe_cache single-device run succeeds");
		CHECK(got == ref_toks, "moe_cache single-device tokens match uncached reference");
		if (cpu_only) {
			CHECK(!st.enabled, "SingleCpu leaves moe_cache disabled");
		} else {
			CHECK(st.enabled && st.slots_per_layer == 2u &&
			              st.total_local_experts == 4u && st.n_cached_layers == 2u &&
			              st.cache_vram_bytes > 0u && st.misses > 0u && st.hits > 0u,
			      "SingleMetal moe_cache stats populated with hits & misses");
		}
	}

	/* 2. SingleMetal with MoeColdTier::Cpu */
	if (!cpu_only) {
		EngineOptions o = ref_opts;
		o.moe_cache_slots = 2u;
		o.moe_cold_tier = MoeColdTier::Cpu;
		std::vector<std::vector<int32_t>> got;
		MoeCacheStats st{};
		CHECK(run_batch(o, got, st), "moe_cache cpu-cold run succeeds");
		CHECK(got == ref_toks, "moe_cache cpu-cold tokens match uncached reference");
		CHECK(st.enabled && st.cpu_cold_evals > 0u,
		      "moe_cache cpu-cold records cpu_cold_evals > 0");
	}

	/* 3. LayerSplit (split_layer = 1) with moe_cache_slots = 2 */
	{
		EngineOptions o = ref_opts;
		o.mode = ExecMode::LayerSplit;
		o.first_gpu = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
		o.second_gpu = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
		o.split_layer = 1u;
		o.moe_cache_slots = 2u;
		std::vector<std::vector<int32_t>> got;
		MoeCacheStats st{};
		CHECK(run_batch(o, got, st), "moe_cache layer-split run succeeds");
		CHECK(got == ref_toks, "moe_cache layer-split tokens match uncached reference");
		if (!cpu_only) {
			CHECK(st.enabled && st.n_cached_layers == 2u && st.slots_per_layer == 2u &&
			              st.misses > 0u,
			      "LayerSplit aggregates moe_cache stats across both partitions");
		}
	}

	/* 4. ExpertSplit (50/50 split: 2 experts/side) with moe_cache_slots = 1 */
	{
		EngineOptions o = ref_opts;
		o.mode = ExecMode::ExpertSplit;
		o.first_gpu = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
		o.second_gpu = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
		o.expert_ratio = 0.5f;
		o.moe_cache_slots = 1u;
		std::vector<std::vector<int32_t>> got;
		MoeCacheStats st{};
		CHECK(run_batch(o, got, st), "moe_cache expert-split run succeeds");
		CHECK(got == ref_toks, "moe_cache expert-split tokens match uncached reference");
		if (!cpu_only) {
			CHECK(st.enabled && st.slots_per_layer == 2u &&
			              st.total_local_experts == 4u && st.n_cached_layers == 2u &&
			              st.misses > 0u,
			      "ExpertSplit aggregates moe_cache stats across trunk and worker");
		}
	}

	/* 5. CLI flag parsing via try_parse_engine_flag */
	{
		EngineOptions parsed{};
		cli::EngineCliState st{};
		char a0[] = "cinder-infer", a1[] = "--moe-cache-gb", a2[] = "6.5",
		     a3[] = "--moe-cache-slots", a4[] = "2", a5[] = "--moe-cold-tier",
		     a6[] = "gpu-stream";
		char *argv[] = {a0, a1, a2, a3, a4, a5, a6};
		for (int i = 1; i < 7; ++i)
			CHECK(cli::try_parse_engine_flag(7, argv, i, parsed, st) == 1,
			      "parse --moe-cache-* CLI flags");
		CHECK(parsed.moe_cache_gb == 6.5f && parsed.moe_cache_slots == 2u &&
		              parsed.moe_cold_tier == MoeColdTier::GpuStream,
		      "--moe-cache-* CLI values stored");
	}

	std::printf("[PASS] test_batch_moe_expert_cache (%s)\n", cpu_only ? "cpu" : "metal");
}

void test_layer_split_microbatch_pipeline(bool cpu_only)
{
	/* Verify CLI flag parsing for --no-layer-split-pipeline (CPU pass only). */
	if (cpu_only) {
		EngineOptions o;
		CHECK(o.layer_split_pipeline, "layer_split_pipeline defaults to true");
		cli::EngineCliState st;
		char a0[] = "cinder-serve";
		char a1[] = "--no-layer-split-pipeline";
		char *argv[] = {a0, a1};
		int idx = 1;
		CHECK(cli::try_parse_engine_flag(2, argv, idx, o, st) == 1,
		      "--no-layer-split-pipeline parsed");
		CHECK(!o.layer_split_pipeline, "--no-layer-split-pipeline disables pipeline");
	}

	const ArchKind arches[] = {ArchKind::Qwen3, ArchKind::Qwen35, ArchKind::Qwen35Moe};
	const char *arch_names[] = {"qwen3", "qwen35", "qwen35moe"};

	for (size_t ai = 0; ai < 3u; ++ai) {
		const std::string path = write_tiny_model(
			arches[ai], static_cast<uint32_t>(7100u + ai),
			/*idx_topk=*/2u, /*idx_kpool=*/2u, /*with_mtp=*/false,
			/*conv_k=*/4u, /*head_dim=*/16u, GgmlType::F32, /*n_trunk=*/4u);
		ScopedTempFile cleanup(path);

		auto run_concurrent = [&](bool pipeline_on, uint32_t n_reqs,
		                          std::vector<std::vector<int32_t>> &out_toks,
		                          LayerSplitPipeStats &out_stats) -> bool {
			EngineOptions o{};
			o.mode = ExecMode::LayerSplit;
			o.first_gpu = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
			o.second_gpu = GpuChoice::Cpu;
			o.split_layer = 2u;
			o.model_path = path;
			o.context_len = 128u;
			o.max_batch_size = 4u;
			o.prefix_cache_slots = 0u;
			o.layer_split_pipeline = pipeline_on;

			DualGpuEngine eng;
			std::string err;
			if (eng.init(o, &err) != 0) {
				std::fprintf(stderr, "init failed (%s): %s\n", arch_names[ai],
				             err.c_str());
				return false;
			}
			out_toks.assign(n_reqs, {});
			std::vector<int> rcs(n_reqs, -1);
			std::vector<std::mutex> mus(n_reqs);
			std::vector<std::condition_variable> cvs(n_reqs);
			std::vector<bool> done(n_reqs, false);

			for (uint32_t r = 0; r < n_reqs; ++r) {
				BatchSubmitItem it;
				it.req.prompt_ids = {
					static_cast<int32_t>(1 + (r * 3u) % 20u),
					static_cast<int32_t>(4 + (r * 5u) % 20u),
					static_cast<int32_t>(7 + (r * 7u) % 20u),
					static_cast<int32_t>(11 + r),
				};
				it.req.max_tokens = 8u;
				it.req.temperature = (r % 2u == 0u) ? 0.0f : 0.7f;
				it.req.seed = 42u + r;
				it.on_token = [&, r](int32_t tid, const std::string &) {
					out_toks[r].push_back(tid);
				};
				it.on_done = [&, r](int rc, const RunStats &, const std::string &) {
					std::lock_guard<std::mutex> lk(mus[r]);
					rcs[r] = rc;
					done[r] = true;
					cvs[r].notify_one();
				};
				if (eng.submit_batch_request(std::move(it)) != 0)
					return false;
			}
			for (uint32_t step = 0; step < 256u; ++step) {
				std::string serr;
				const bool did_work = eng.step_batch(&serr);
				if (!serr.empty()) {
					std::fprintf(stderr, "step_batch failed (%s): %s\n",
					             arch_names[ai], serr.c_str());
					return false;
				}
				bool all_done = true;
				for (uint32_t r = 0; r < n_reqs; ++r) {
					std::lock_guard<std::mutex> lk(mus[r]);
					if (!done[r])
						all_done = false;
				}
				if (all_done || !did_work)
					break;
			}
			out_stats = eng.layer_split_pipe_stats();
			for (uint32_t r = 0; r < n_reqs; ++r) {
				if (!done[r] || rcs[r] != 0 || out_toks[r].size() != 8u)
					return false;
			}
			return true;
		};

		/* Test both odd (B=3: A=2, B=1) and even (B=4: A=2, B=2) micro-batch splits. */
		for (uint32_t n_reqs : {3u, 4u}) {
			std::vector<std::vector<int32_t>> ref_toks, pipe_toks;
			LayerSplitPipeStats ref_st{}, pipe_st{};
			CHECK(run_concurrent(/*pipeline_on=*/false, n_reqs, ref_toks, ref_st),
			      "layer-split serial baseline succeeds");
			CHECK(!ref_st.enabled && ref_st.microbatch_steps == 0u,
			      "serial baseline reports pipeline disabled and 0 microbatch steps");
			CHECK(run_concurrent(/*pipeline_on=*/true, n_reqs, pipe_toks, pipe_st),
			      "layer-split microbatch pipeline succeeds");
			CHECK(pipe_st.enabled && pipe_st.microbatch_steps > 0u,
			      "microbatch pipeline enabled and records microbatch_steps > 0");
			CHECK(pipe_toks == ref_toks,
			      "layer-split 2-micro-batch tokens match serial baseline exactly");
		}
	}

	std::printf("[PASS] test_layer_split_microbatch_pipeline (%s)\n",
	            cpu_only ? "cpu" : "metal");
}

void test_layer_split_solo_spec_pipeline(bool cpu_only)
{
	const ArchKind arches[] = {ArchKind::Qwen3, ArchKind::Qwen35};
	const char *arch_names[] = {"qwen3", "qwen35"};

	for (size_t ai = 0; ai < 2u; ++ai) {
		const std::string path = write_tiny_model(
			arches[ai], static_cast<uint32_t>(7200u + ai),
			/*idx_topk=*/2u, /*idx_kpool=*/2u, /*with_mtp=*/false,
			/*conv_k=*/4u, /*head_dim=*/16u, GgmlType::F32, /*n_trunk=*/4u);
		ScopedTempFile cleanup(path);

		const std::vector<int32_t> prompt = {2, 5, 9, 13, 17, 21};

		auto run_solo = [&](bool pipeline_on, const std::vector<int32_t> &pred_ids,
		                    uint32_t max_tokens, uint32_t cancel_after,
		                    std::vector<int32_t> &out_toks,
		                    LayerSplitPipeStats &out_stats) -> bool {
			EngineOptions o{};
			o.mode = ExecMode::LayerSplit;
			o.first_gpu = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
			o.second_gpu = GpuChoice::Cpu;
			o.split_layer = 2u;
			o.model_path = path;
			o.context_len = 128u;
			o.max_batch_size = 4u;
			o.prefix_cache_slots = 2u;
			o.layer_split_pipeline = pipeline_on;

			DualGpuEngine eng;
			std::string err;
			if (eng.init(o, &err) != 0) {
				std::fprintf(stderr, "solo init failed (%s): %s\n", arch_names[ai],
				             err.c_str());
				return false;
			}
			out_toks.clear();
			std::atomic<bool> cancel_flag{false};
			int done_rc = -1;
			bool finished = false;
			BatchSubmitItem it;
			it.req.prompt_ids = prompt;
			it.req.max_tokens = max_tokens;
			it.req.temperature = 0.0f;
			it.req.prediction_ids = pred_ids;
			if (cancel_after > 0u)
				it.req.cancel_flag = &cancel_flag;
			it.on_token = [&](int32_t tid, const std::string &) {
				out_toks.push_back(tid);
				if (cancel_after > 0u && out_toks.size() >= cancel_after)
					cancel_flag.store(true, std::memory_order_release);
			};
			it.on_done = [&](int rc, const RunStats &, const std::string &) {
				done_rc = rc;
				finished = true;
			};
			if (eng.submit_batch_request(std::move(it)) != 0)
				return false;
			for (uint32_t step = 0; step < 256u && !finished; ++step) {
				std::string serr;
				const bool did = eng.step_batch(&serr);
				if (!serr.empty()) {
					std::fprintf(stderr, "solo step failed (%s): %s\n",
					             arch_names[ai], serr.c_str());
					return false;
				}
				if (!did)
					break;
			}
			out_stats = eng.layer_split_pipe_stats();
			if (!finished || (cancel_after == 0u && done_rc != 0))
				return false;
			return true;
		};

		/* 1. Serial baseline (20 tokens -> crosses 16-token KV block boundary). */
		std::vector<int32_t> ref_toks;
		LayerSplitPipeStats ref_st{};
		CHECK(run_solo(/*pipeline_on=*/false, {}, 20u, 0u, ref_toks, ref_st),
		      "solo serial baseline succeeds");
		CHECK(ref_toks.size() == 20u, "solo serial baseline emitted 20 tokens");

		/* 2. High-hit lookahead via exact prediction_ids. */
		{
			std::vector<int32_t> hit_toks;
			LayerSplitPipeStats hit_st{};
			CHECK(run_solo(/*pipeline_on=*/true, ref_toks, 20u, 0u, hit_toks, hit_st),
			      "solo high-hit lookahead succeeds");
			CHECK(hit_toks == ref_toks,
			      "solo high-hit lookahead tokens match serial baseline exactly");
			CHECK(hit_st.enabled && hit_st.solo_attempts > 0u &&
			              hit_st.solo_hits > 0u && hit_st.solo_misses == 0u,
			      "solo high-hit lookahead records hits > 0 and misses == 0");
		}

		/* 3. Forced-miss + KV block-boundary (pos=16) & DeltaNet rollback + cooldown backoff. */
		{
			/* Corrupt specific tokens (including pos=16 block boundary at index 10, since
			 * prompt.size()==6) while keeping surrounding anchors intact so PredictionCursor
			 * stays synced and forces real lookahead misses + rollbacks across the run. */
			std::vector<int32_t> bad_pred = ref_toks;
			for (size_t idx : {1u, 6u, 10u, 15u}) {
				if (idx < bad_pred.size())
					bad_pred[idx] = (bad_pred[idx] + 1) % 32;
			}
			std::vector<int32_t> miss_toks;
			LayerSplitPipeStats miss_st{};
			CHECK(run_solo(/*pipeline_on=*/true, bad_pred, 20u, 0u, miss_toks, miss_st),
			      "solo forced-miss lookahead succeeds");
			CHECK(miss_toks == ref_toks,
			      "solo forced-miss rollback preserves exact token parity");
			CHECK(miss_st.solo_misses >= 2u &&
			              miss_st.solo_rollbacks >= miss_st.solo_misses,
			      "solo forced-miss records misses and KV/recurrent rollbacks");
		}

		/* 4. Mid-stream cancel safety + interruption by a 2nd arriving prompt (prefill + microbatch). */
		{
			std::vector<int32_t> canc_toks;
			LayerSplitPipeStats canc_st{};
			CHECK(run_solo(/*pipeline_on=*/true, ref_toks, 20u, /*cancel_after=*/4u,
			               canc_toks, canc_st),
			      "solo mid-stream cancel succeeds cleanly");
			CHECK(canc_toks.size() >= 4u && canc_toks.size() < 20u,
			      "solo mid-stream cancel stopped early");

			/* Submit req0 (solo with prediction_ids), advance 3 decode steps so a buffered
			 * lookahead is live, then submit req1 to trigger discard_solo_spec_pipe() on prefill
			 * and transition into 2-micro-batch decode, then back to solo. */
			EngineOptions o{};
			o.mode = ExecMode::LayerSplit;
			o.first_gpu = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
			o.second_gpu = GpuChoice::Cpu;
			o.split_layer = 2u;
			o.model_path = path;
			o.context_len = 128u;
			o.max_batch_size = 4u;
			o.prefix_cache_slots = 0u;
			o.layer_split_pipeline = true;

			DualGpuEngine eng;
			std::string err;
			CHECK(eng.init(o, &err) == 0, "interruption test init succeeds");

			std::vector<int32_t> t0, t1;
			bool d0 = false, d1 = false;
			int rc0 = -1, rc1 = -1;
			BatchSubmitItem it0;
			it0.req.prompt_ids = prompt;
			it0.req.max_tokens = 12u;
			it0.req.temperature = 0.0f;
			it0.req.prediction_ids = ref_toks;
			it0.on_token = [&](int32_t tid, const std::string &) { t0.push_back(tid); };
			it0.on_done = [&](int rc, const RunStats &, const std::string &) {
				rc0 = rc;
				d0 = true;
			};
			CHECK(eng.submit_batch_request(std::move(it0)) == 0, "submit req0");
			for (int s = 0; s < 4 && !d0; ++s) {
				std::string serr;
				(void)eng.step_batch(&serr);
				CHECK(serr.empty(), "early solo steps clean");
			}
			BatchSubmitItem it1;
			it1.req.prompt_ids = {3, 6, 9, 12};
			it1.req.max_tokens = 6u;
			it1.req.temperature = 0.0f;
			it1.on_token = [&](int32_t tid, const std::string &) { t1.push_back(tid); };
			it1.on_done = [&](int rc, const RunStats &, const std::string &) {
				rc1 = rc;
				d1 = true;
			};
			CHECK(eng.submit_batch_request(std::move(it1)) == 0,
			      "submit req1 mid-solo");
			for (int s = 0; s < 128 && (!d0 || !d1); ++s) {
				std::string serr;
				const bool did = eng.step_batch(&serr);
				CHECK(serr.empty(), "interleaved steps clean");
				if (!did)
					break;
			}
			CHECK(d0 && rc0 == 0 && d1 && rc1 == 0,
			      "both interrupted requests finished cleanly");
			std::vector<int32_t> ref12(ref_toks.begin(), ref_toks.begin() + 12);
			CHECK(t0 == ref12, "interrupted solo request preserves exact token parity");
			const LayerSplitPipeStats ist = eng.layer_split_pipe_stats();
			CHECK(ist.solo_hits > 0u && ist.solo_rollbacks > 0u &&
			              ist.microbatch_steps > 0u,
			      "interruption exercised solo hit, prefill-interrupt rollback, and "
			      "microbatch");
		}

		/* 5. Prompt-copy n-gram solo lookahead (empty prediction_ids) + consecutive-miss cooldown backoff. */
		{
			/* Include all 32 vocab tokens in the prompt with ngram_min_match = 1 so
			 * PromptCopyMatcher proposes continuations on every decode step without
			 * prediction_ids, exercising both the prompt-copy drafter path and
			 * consecutive-miss exponential cooldown backoff. */
			std::vector<int32_t> ng_prompt;
			ng_prompt.reserve(32u);
			for (int32_t v = 0; v < 32; ++v)
				ng_prompt.push_back(v);

			auto run_ngram = [&](bool pipeline_on, std::vector<int32_t> &out_toks,
			                     LayerSplitPipeStats &out_st) -> bool {
				EngineOptions o{};
				o.mode = ExecMode::LayerSplit;
				o.first_gpu = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
				o.second_gpu = GpuChoice::Cpu;
				o.split_layer = 2u;
				o.model_path = path;
				o.context_len = 128u;
				o.max_batch_size = 4u;
				o.prefix_cache_slots = 0u;
				o.layer_split_pipeline = pipeline_on;
				o.ngram_min_match = 1u;

				DualGpuEngine eng;
				std::string err;
				if (eng.init(o, &err) != 0)
					return false;
				out_toks.clear();
				bool finished = false;
				int done_rc = -1;
				BatchSubmitItem it;
				it.req.prompt_ids = ng_prompt;
				it.req.max_tokens = 20u;
				it.req.temperature = 0.0f;
				it.on_token = [&](int32_t tid, const std::string &) {
					out_toks.push_back(tid);
				};
				it.on_done = [&](int rc, const RunStats &, const std::string &) {
					done_rc = rc;
					finished = true;
				};
				if (eng.submit_batch_request(std::move(it)) != 0)
					return false;
				for (uint32_t step = 0u; step < 256u && !finished; ++step) {
					std::string serr;
					const bool did = eng.step_batch(&serr);
					if (!serr.empty() || !did)
						break;
				}
				out_st = eng.layer_split_pipe_stats();
				return finished && done_rc == 0;
			};

			std::vector<int32_t> ng_ref, ng_pipe;
			LayerSplitPipeStats ng_ref_st{}, ng_pipe_st{};
			CHECK(run_ngram(false, ng_ref, ng_ref_st),
			      "ngram solo serial baseline succeeds");
			CHECK(run_ngram(true, ng_pipe, ng_pipe_st), "ngram solo pipeline succeeds");
			CHECK(ng_pipe == ng_ref,
			      "ngram solo lookahead matches serial baseline exactly");
			CHECK(ng_pipe_st.solo_attempts > 0u,
			      "ngram solo lookahead proposed drafts without prediction_ids");
			CHECK(ng_pipe_st.solo_misses >= 2u &&
			              ng_pipe_st.solo_rollbacks >= ng_pipe_st.solo_misses,
			      "ngram solo misses always matched by rollbacks");
			CHECK(ng_pipe_st.solo_attempts < 18u,
			      "consecutive ngram misses triggered cooldown backoff");
		}
	}

	std::printf("[PASS] test_layer_split_solo_spec_pipeline (%s)\n",
	            cpu_only ? "cpu" : "metal");
}

class FaultInjectBackend final : public ComputeBackend
{
public:
	explicit FaultInjectBackend(std::unique_ptr<ComputeBackend> inner)
	    : inner_(std::move(inner))
	{
	}

	std::atomic<bool> fail_next_rollback{false};
	std::atomic<int> rollback_calls{0};
	std::atomic<int> fail_next_restore_rc{0};
	std::atomic<int> restore_calls{0};

	BackendKind kind() const override
	{
		return inner_->kind();
	}
	std::string device_name() const override
	{
		return inner_->device_name();
	}
	uint64_t total_vram_bytes() const override
	{
		return inner_->total_vram_bytes();
	}
	uint64_t recommended_working_set_bytes() const override
	{
		return inner_->recommended_working_set_bytes();
	}
	uint64_t max_buffer_length() const override
	{
		return inner_->max_buffer_length();
	}
	int load_model(const ModelStore &store, const ModelConfig &cfg, uint32_t layer_start,
	               uint32_t layer_end, bool load_embed, bool load_head,
	               const ExpertSlice &slice) override
	{
		return inner_->load_model(store, cfg, layer_start, layer_end, load_embed, load_head,
		                          slice);
	}
	int alloc_state_paged(const KvPoolConfig &cfg) override
	{
		return inner_->alloc_state_paged(cfg);
	}
	int grow_kv_pool(uint32_t new_num_blocks) override
	{
		return inner_->grow_kv_pool(new_num_blocks);
	}
	bool can_reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) const override
	{
		return inner_->can_reserve_batch_kv_blocks(items, n_items);
	}
	int reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) override
	{
		return inner_->reserve_batch_kv_blocks(items, n_items);
	}
	uint32_t count_matching_prefix_blocks(const int32_t *token_ids,
	                                      uint32_t n_tokens) const override
	{
		return inner_->count_matching_prefix_blocks(token_ids, n_tokens);
	}
	int match_and_pin_prefix_blocks(uint32_t slot_id, const int32_t *token_ids,
	                                uint32_t n_tokens, uint32_t &matched_tokens_out) override
	{
		return inner_->match_and_pin_prefix_blocks(slot_id, token_ids, n_tokens,
		                                           matched_tokens_out);
	}
	int commit_full_kv_blocks(uint32_t slot_id, const int32_t *all_token_ids,
	                          uint32_t pos_start, uint32_t n_tokens) override
	{
		return inner_->commit_full_kv_blocks(slot_id, all_token_ids, pos_start, n_tokens);
	}
	void truncate_slot_kv_blocks(uint32_t slot_id, uint32_t keep_blocks) override
	{
		inner_->truncate_slot_kv_blocks(slot_id, keep_blocks);
	}
	KvPoolStats kv_pool_stats() const override
	{
		return inner_->kv_pool_stats();
	}
	bool is_portable_pure_kv() const override
	{
		return inner_->is_portable_pure_kv();
	}
	uint32_t max_slots() const override
	{
		return inner_->max_slots();
	}
	void reset_state() override
	{
		inner_->reset_state();
	}
	void reset_slot(uint32_t slot_id) override
	{
		inner_->reset_slot(slot_id);
	}
	int capture_state_snapshot_slot(uint32_t slot_id, uint32_t seq_len, uint32_t mtp_seq_len,
	                                StateSnapshot &out) override
	{
		return inner_->capture_state_snapshot_slot(slot_id, seq_len, mtp_seq_len, out);
	}
	int restore_state_snapshot_slot(uint32_t slot_id, const StateSnapshot &snap,
	                                uint32_t restore_seq_len, uint32_t skip_kv_blocks) override
	{
		restore_calls.fetch_add(1, std::memory_order_relaxed);
		const int inj_rc = fail_next_restore_rc.exchange(0, std::memory_order_acq_rel);
		if (inj_rc != 0)
			return inj_rc;
		return inner_->restore_state_snapshot_slot(slot_id, snap, restore_seq_len,
		                                           skip_kv_blocks);
	}
	int restore_state_snapshot_prefix_slot(uint32_t slot_id, const StateSnapshot &snap,
	                                       uint32_t restore_seq_len,
	                                       uint32_t skip_kv_blocks) override
	{
		return inner_->restore_state_snapshot_prefix_slot(slot_id, snap, restore_seq_len,
		                                                  skip_kv_blocks);
	}
	int snapshot_recurrent_state() override
	{
		return inner_->snapshot_recurrent_state();
	}
	int rollback_recurrent_state() override
	{
		rollback_calls.fetch_add(1, std::memory_order_relaxed);
		if (fail_next_rollback.exchange(false, std::memory_order_acq_rel))
			return -EIO;
		return inner_->rollback_recurrent_state();
	}
	int set_recurrent_history_mode(bool enabled, uint32_t max_slots) override
	{
		return inner_->set_recurrent_history_mode(enabled, max_slots);
	}
	int commit_recurrent_slot(uint32_t slot_idx) override
	{
		return inner_->commit_recurrent_slot(slot_idx);
	}
	int set_ple_tokens_slot(uint32_t slot_id, const int32_t *token_ids, uint32_t pos,
	                        uint32_t n_tokens) override
	{
		return inner_->set_ple_tokens_slot(slot_id, token_ids, pos, n_tokens);
	}
	int set_ple_tokens_batched(const BatchItem *items, const int32_t *token_ids,
	                           uint32_t n_items) override
	{
		return inner_->set_ple_tokens_batched(items, token_ids, n_items);
	}
	int embed_tokens(const int32_t *token_ids, uint32_t n_tokens) override
	{
		return inner_->embed_tokens(token_ids, n_tokens);
	}
	int embed_tokens_with_types(const int32_t *token_ids, const int32_t *token_type_ids,
	                            uint32_t n_tokens) override
	{
		return inner_->embed_tokens_with_types(token_ids, token_type_ids, n_tokens);
	}
	int inject_token_embeddings(uint32_t n_tokens, const uint32_t *row_indices,
	                            const float *embeddings, uint32_t n_rows) override
	{
		return inner_->inject_token_embeddings(n_tokens, row_indices, embeddings, n_rows);
	}
	int set_deepstack_embeddings(uint32_t layer, uint32_t n_tokens, const uint32_t *row_indices,
	                             const float *embeddings, uint32_t n_rows) override
	{
		return inner_->set_deepstack_embeddings(layer, n_tokens, row_indices, embeddings,
		                                        n_rows);
	}
	int set_mrope_positions(const int32_t *pos_3d, uint32_t n_tokens) override
	{
		return inner_->set_mrope_positions(pos_3d, n_tokens);
	}
	int set_bidir_attention_spans(const uint32_t *max_k_pos, uint32_t n_tokens) override
	{
		return inner_->set_bidir_attention_spans(max_k_pos, n_tokens);
	}
	void set_slot_mrope_delta(uint32_t slot_id, int32_t delta) override
	{
		inner_->set_slot_mrope_delta(slot_id, delta);
	}
	int32_t slot_mrope_delta(uint32_t slot_id) const override
	{
		return inner_->slot_mrope_delta(slot_id);
	}
	int run_layer_range_slot(uint32_t layer_start, uint32_t layer_end, uint32_t slot_id,
	                         uint32_t pos, uint32_t n_tokens) override
	{
		return inner_->run_layer_range_slot(layer_start, layer_end, slot_id, pos, n_tokens);
	}
	int run_layer_range_batched(uint32_t layer_start, uint32_t layer_end,
	                            const BatchItem *items, uint32_t n_items) override
	{
		return inner_->run_layer_range_batched(layer_start, layer_end, items, n_items);
	}
	int run_layer_range_verify_batched(uint32_t layer_start, uint32_t layer_end,
	                                   const BatchItem *items, uint32_t n_items) override
	{
		return inner_->run_layer_range_verify_batched(layer_start, layer_end, items,
		                                              n_items);
	}
	int final_norm_and_lm_head(uint32_t n_tokens, bool last_token_only,
	                           float *logits_out) override
	{
		return inner_->final_norm_and_lm_head(n_tokens, last_token_only, logits_out);
	}
	int final_norm_and_lm_head_topk(uint32_t n_tokens, bool last_token_only, uint32_t top_k,
	                                CompactLogitRow *out_rows) override
	{
		return inner_->final_norm_and_lm_head_topk(n_tokens, last_token_only, top_k,
		                                           out_rows);
	}
	int extract_last_hidden(uint32_t n_tokens, float *out_hidden) override
	{
		return inner_->extract_last_hidden(n_tokens, out_hidden);
	}
	int write_hidden_to_shared(macrdna_metal_buf_t *shared, size_t byte_offset,
	                           uint32_t n_tokens, bool wire_f32) override
	{
		return inner_->write_hidden_to_shared(shared, byte_offset, n_tokens, wire_f32);
	}
	int read_hidden_from_shared(macrdna_metal_buf_t *shared, size_t byte_offset,
	                            uint32_t n_tokens, bool wire_f32) override
	{
		return inner_->read_hidden_from_shared(shared, byte_offset, n_tokens, wire_f32);
	}
	size_t layer_state_bytes(uint32_t layer, uint32_t n_tokens) const override
	{
		return inner_->layer_state_bytes(layer, n_tokens);
	}
	int export_layer_state_slot(uint32_t slot_id, uint32_t layer, uint32_t pos_start,
	                            uint32_t n_tokens, macrdna_metal_buf_t *shared,
	                            size_t byte_offset) override
	{
		return inner_->export_layer_state_slot(slot_id, layer, pos_start, n_tokens, shared,
		                                       byte_offset);
	}
	int import_layer_state_slot(uint32_t slot_id, uint32_t layer, uint32_t pos_start,
	                            uint32_t n_tokens, macrdna_metal_buf_t *shared,
	                            size_t byte_offset) override
	{
		return inner_->import_layer_state_slot(slot_id, layer, pos_start, n_tokens, shared,
		                                       byte_offset);
	}
	int run_layer_split_moe_begin_slot(uint32_t layer, uint32_t slot_id, uint32_t pos,
	                                   uint32_t n_tokens, uint32_t remote_exp_start,
	                                   uint32_t remote_exp_end, macrdna_metal_buf_t *shared,
	                                   size_t in_offset, size_t route_offset, bool wire_f32,
	                                   uint32_t *out_remote_active) override
	{
		return inner_->run_layer_split_moe_begin_slot(
			layer, slot_id, pos, n_tokens, remote_exp_start, remote_exp_end, shared,
			in_offset, route_offset, wire_f32, out_remote_active);
	}
	int run_layer_split_moe_begin_batched(uint32_t layer, const BatchItem *items,
	                                      uint32_t n_items, uint32_t remote_exp_start,
	                                      uint32_t remote_exp_end, macrdna_metal_buf_t *shared,
	                                      size_t in_offset, size_t route_offset, bool wire_f32,
	                                      uint32_t *out_remote_active) override
	{
		return inner_->run_layer_split_moe_begin_batched(
			layer, items, n_items, remote_exp_start, remote_exp_end, shared, in_offset,
			route_offset, wire_f32, out_remote_active);
	}
	int run_layer_split_moe_local(uint32_t layer, uint32_t n_tokens) override
	{
		return inner_->run_layer_split_moe_local(layer, n_tokens);
	}
	int run_layer_split_moe_finish(uint32_t layer, uint32_t n_tokens,
	                               macrdna_metal_buf_t *shared, size_t out_offset,
	                               bool has_remote, bool wire_f32) override
	{
		return inner_->run_layer_split_moe_finish(layer, n_tokens, shared, out_offset,
		                                          has_remote, wire_f32);
	}
	int run_moe_experts_from_shared(uint32_t layer, uint32_t n_tokens,
	                                macrdna_metal_buf_t *shared, size_t in_offset,
	                                size_t route_offset, size_t out_offset,
	                                bool wire_f32) override
	{
		return inner_->run_moe_experts_from_shared(layer, n_tokens, shared, in_offset,
		                                           route_offset, out_offset, wire_f32);
	}
	int export_mtp_hidden(macrdna_metal_buf_t *shared, size_t byte_offset, uint32_t n_tokens,
	                      bool wire_f32) override
	{
		return inner_->export_mtp_hidden(shared, byte_offset, n_tokens, wire_f32);
	}
	int run_mtp_step(const int32_t *token_ids, uint32_t pos, uint32_t n_tokens,
	                 macrdna_metal_buf_t *h_shared, size_t h_offset, bool wire_f32,
	                 float *logits_out) override
	{
		return inner_->run_mtp_step(token_ids, pos, n_tokens, h_shared, h_offset, wire_f32,
		                            logits_out);
	}
	int bind_thread() override
	{
		return inner_->bind_thread();
	}
	int sync() override
	{
		return inner_->sync();
	}
	const struct macrdna_metal_hip_fns *hip_alloc_fns() const override
	{
		return inner_->hip_alloc_fns();
	}
	int set_matmul_path(MatmulPath path) override
	{
		return inner_->set_matmul_path(path);
	}
	MatmulPath active_matmul_path() const override
	{
		return inner_->active_matmul_path();
	}
	void set_hip_graph_enabled(bool enabled) override
	{
		inner_->set_hip_graph_enabled(enabled);
	}
	void set_head_screen_mode(HeadScreenMode mode) override
	{
		inner_->set_head_screen_mode(mode);
	}
	void set_fast_prefill(uint32_t min_tokens) override
	{
		inner_->set_fast_prefill(min_tokens);
	}
	void prepare_head_screen(uint64_t reserve_bytes) override
	{
		inner_->prepare_head_screen(reserve_bytes);
	}
	int set_hidden_tap_layers(const std::vector<uint32_t> &layer_ids) override
	{
		return inner_->set_hidden_tap_layers(layer_ids);
	}
	SidecarDrafterHost *sidecar_drafter_host() override
	{
		return inner_->sidecar_drafter_host();
	}
	ScopeCapability *scope_capability() override
	{
		return inner_->scope_capability();
	}
	LoraCapability *lora_capability() override
	{
		return inner_->lora_capability();
	}
	MoeCacheCapability *moe_cache_capability() override
	{
		return inner_->moe_cache_capability();
	}
	const MoeCacheCapability *moe_cache_capability() const override
	{
		return inner_->moe_cache_capability();
	}

private:
	std::unique_ptr<ComputeBackend> inner_;
};

void test_layer_split_solo_spec_rollback_failure()
{
	const std::string path =
		write_tiny_model(ArchKind::Qwen35, 7250u,
	                         /*idx_topk=*/2u, /*idx_kpool=*/2u, /*with_mtp=*/false,
	                         /*conv_k=*/4u, /*head_dim=*/16u, GgmlType::F32, /*n_trunk=*/4u);
	ScopedTempFile cleanup(path);

	const std::vector<int32_t> prompt = {2, 5, 9, 13, 17, 21};

	auto make_opts = [&](bool pipeline_on, uint32_t prefix_slots) {
		EngineOptions o{};
		o.mode = ExecMode::LayerSplit;
		o.first_gpu = GpuChoice::Cpu;
		o.second_gpu = GpuChoice::Cpu;
		o.split_layer = 2u;
		o.model_path = path;
		o.context_len = 128u;
		o.max_batch_size = 4u;
		o.prefix_cache_slots = prefix_slots;
		o.layer_split_pipeline = pipeline_on;
		return o;
	};

	auto install_fault = [](DualGpuEngine &eng) -> FaultInjectBackend * {
		auto orig = eng.debug_swap_primary_backend(nullptr);
		auto wrapped = std::make_unique<FaultInjectBackend>(std::move(orig));
		auto *raw = wrapped.get();
		eng.debug_swap_primary_backend(std::move(wrapped));
		return raw;
	};

	/* 0. Capture greedy serial baseline tokens for lookahead prediction_ids. */
	std::vector<int32_t> ref_toks;
	{
		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(make_opts(/*pipeline_on=*/false, /*prefix_slots=*/0u), &err) == 0,
		      "rollback failure test serial baseline init succeeds");
		GenerateRequest req{};
		req.prompt_ids = prompt;
		req.max_tokens = 8u;
		req.temperature = 0.0f;
		RunStats st{};
		CHECK(eng.generate(
			      req, st,
			      [&](int32_t tid, const std::string &) { ref_toks.push_back(tid); },
			      &err) == 0,
		      "rollback failure test serial baseline generate succeeds");
		CHECK(ref_toks.size() >= 4u, "rollback failure test baseline produced >= 4 tokens");
	}

	/* 1. Lookahead miss with rollback_recurrent_state() returning -EIO -> must fail with -EIO. */
	{
		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(make_opts(/*pipeline_on=*/true, /*prefix_slots=*/2u), &err) == 0,
		      "rollback miss test init succeeds");
		FaultInjectBackend *fault = install_fault(eng);
		fault->fail_next_rollback.store(true, std::memory_order_release);

		std::vector<int32_t> bad_pred = ref_toks;
		bad_pred[1] = (bad_pred[1] + 1) % 32;

		GenerateRequest req{};
		req.prompt_ids = prompt;
		req.max_tokens = 8u;
		req.temperature = 0.0f;
		req.prediction_ids = bad_pred;
		RunStats st{};
		std::string gerr;
		const int rc = eng.generate(req, st, nullptr, &gerr);
		CHECK(fault->rollback_calls.load(std::memory_order_relaxed) >= 1,
		      "lookahead miss invoked rollback_recurrent_state()");
		CHECK(rc == -EIO,
		      "lookahead miss rollback failure propagates -EIO instead of continuing");
		CHECK(!gerr.empty(), "lookahead miss rollback failure populates error string");
		CHECK(eng.prefix_cache_stats().entries == 0u,
		      "lookahead miss rollback failure saves no prefix cache entry");
	}

	/* 2. Stop (EOS) while solo lookahead is buffered -> rollback -EIO must fail & skip checkpoint. */
	uint64_t eos_seed = 0u;
	std::vector<int32_t> eos_toks;
	{
		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(make_opts(/*pipeline_on=*/true, /*prefix_slots=*/2u), &err) == 0,
		      "rollback stop baseline init succeeds");
		for (uint64_t seed = 1u; seed <= 512u; ++seed) {
			eng.clear_prefix_cache();
			eos_toks.clear();
			GenerateRequest req{};
			req.prompt_ids = prompt;
			req.max_tokens = 16u;
			req.temperature = 1.0f;
			req.has_seed = true;
			req.seed = seed;
			RunStats st{};
			if (eng.generate(
				    req, st,
				    [&](int32_t tid, const std::string &) {
					    eos_toks.push_back(tid);
				    },
				    &err) == 0 &&
			    eos_toks.size() >= 2u && eos_toks.size() < 16u &&
			    eng.prefix_cache_stats().entries == 1u) {
				eos_seed = seed;
				break;
			}
		}
		CHECK(eos_seed != 0u,
		      "found deterministic seed that stops on EOS in [2, 15] tokens");
	}

	{
		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(make_opts(/*pipeline_on=*/true, /*prefix_slots=*/2u), &err) == 0,
		      "rollback stop fault test init succeeds");
		FaultInjectBackend *fault = install_fault(eng);
		fault->fail_next_rollback.store(true, std::memory_order_release);

		GenerateRequest req{};
		req.prompt_ids = prompt;
		req.max_tokens = 16u;
		req.temperature = 1.0f;
		req.has_seed = true;
		req.seed = eos_seed;
		req.prediction_ids = eos_toks;
		RunStats st{};
		std::string gerr;
		const int rc = eng.generate(req, st, nullptr, &gerr);
		CHECK(fault->rollback_calls.load(std::memory_order_relaxed) == 1,
		      "EOS stop with buffered lookahead invoked rollback_recurrent_state() once");
		CHECK(rc == -EIO,
		      "EOS stop rollback failure propagates -EIO instead of silently succeeding");
		CHECK(!gerr.empty(), "EOS stop rollback failure populates error string");
		CHECK(eng.prefix_cache_stats().entries == 0u,
		      "EOS stop rollback failure does NOT save a corrupted prefix cache entry");
	}

	std::printf("[PASS] test_layer_split_solo_spec_rollback_failure\n");
}

void test_transactional_preempt_resume_secondary_failure()
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen3, 1951u, 2u, 2u, false, 4u, 32u));

	std::vector<std::vector<int32_t>> prompts(3u);
	for (uint32_t r = 0u; r < 3u; r++) {
		prompts[r].resize(16u);
		for (uint32_t i = 0u; i < 16u; i++)
			prompts[r][i] = static_cast<int32_t>(3u + ((i * 5u + r * 11u + 1u) % 40u));
	}
	const uint32_t gen_lens[3] = {22u, 40u, 20u};

	std::vector<std::vector<int32_t>> ref_ids(3u);
	{
		EngineOptions ro{};
		ro.mode = ExecMode::LayerSplit;
		ro.first_gpu = GpuChoice::Cpu;
		ro.second_gpu = GpuChoice::Cpu;
		ro.split_layer = 1u;
		ro.wire_f32 = true;
		ro.model_path = tmp.path();
		ro.context_len = 128u;
		ro.prefill_chunk = 32u;
		ro.temperature = 0.0f;
		ro.prefix_cache_slots = 0u;
		ro.kv_pool_grow = false;

		DualGpuEngine reng;
		std::string err;
		CHECK(reng.init(ro, &err) == 0, err.c_str());
		for (uint32_t r = 0u; r < 3u; r++) {
			RunStats st{};
			CHECK(reng.generate(prompts[r], gen_lens[r], st, nullptr, &err) == 0,
			      err.c_str());
			ref_ids[r] = st.generated_ids;
		}
	}

	/* 1. Retryable -ENOSPC on secondary_ restore: primary rolls back, zero re-spill, parity recovers. */
	{
		char tmpl[] = "/tmp/cinder_tx_swap_XXXXXX";
		char *d = ::mkdtemp(tmpl);
		CHECK(d != nullptr, "mkdtemp for transactional swap retry");
		std::string swap_dir = d ? d : "";

		EngineOptions bo{};
		bo.mode = ExecMode::LayerSplit;
		bo.first_gpu = GpuChoice::Cpu;
		bo.second_gpu = GpuChoice::Cpu;
		bo.split_layer = 1u;
		bo.layer_split_pipeline = false;
		bo.wire_f32 = true;
		bo.model_path = tmp.path();
		bo.context_len = 128u;
		bo.prefill_chunk = 32u;
		bo.temperature = 0.0f;
		bo.max_batch_size = 3u;
		bo.kv_pool_tokens =
			112u; /* 7 blocks: preempts 2-blk victim cleanly and leaves >= 4 free on finish */
		bo.kv_pool_grow = false;
		bo.prefix_cache_slots = 0u;
		bo.kv_swap_ram_mb = 0u;
		bo.kv_swap_disk_mb = 64u;
		bo.kv_swap_dir = swap_dir;
		bo.kv_swap_disk_writes_gb = 10u;

		{
			std::vector<std::vector<int32_t>> got(3u);
			std::vector<int> rcs(3u, -1);
			uint32_t done = 0u;

			DualGpuEngine eng;
			std::string err;
			CHECK(eng.init(bo, &err) == 0, err.c_str());

			auto orig_sec = eng.debug_swap_secondary_backend(nullptr);
			CHECK(orig_sec != nullptr,
			      "acquired secondary backend for fault injection");
			auto fi_ptr = std::make_unique<FaultInjectBackend>(std::move(orig_sec));
			FaultInjectBackend *fault = fi_ptr.get();
			CHECK(eng.debug_swap_secondary_backend(std::move(fi_ptr)) == nullptr,
			      "installed FaultInjectBackend on secondary");
			for (uint32_t r = 0u; r < 3u; r++) {
				BatchSubmitItem item{};
				item.req.prompt_ids = prompts[r];
				item.req.max_tokens = gen_lens[r];
				item.on_done = [&, r](int rc, const RunStats &st,
				                      const std::string &) {
					rcs[r] = rc;
					got[r] = st.generated_ids;
					done++;
				};
				CHECK(eng.submit_batch_request(std::move(item)) == 0,
				      "submit transactional swap req");
			}

			bool armed_enospc = false;
			bool observed_enospc_deferral = false;
			int restores_before = 0;
			uint64_t spills_at_arm = 0u;
			uint64_t disk_restores_at_arm = 0u;

			while (done < 3u) {
				if (!eng.step_batch(&err))
					break;
				if (!armed_enospc && eng.kv_pool_stats().preemptions >= 1u) {
					for (int w = 0;
					     w < 500 && eng.kv_swap_stats().disk_entries == 0u;
					     w++) {
						std::this_thread::sleep_for(
							std::chrono::milliseconds(1));
					}
					const auto sw = eng.kv_swap_stats();
					if (sw.disk_entries >= 1u) {
						armed_enospc = true;
						restores_before = fault->restore_calls.load(
							std::memory_order_acquire);
						spills_at_arm = sw.disk_spills;
						disk_restores_at_arm = sw.disk_restores;
						fault->fail_next_restore_rc.store(
							-ENOSPC, std::memory_order_release);
					}
				} else if (armed_enospc && !observed_enospc_deferral &&
				           fault->restore_calls.load(std::memory_order_acquire) >
				                   restores_before) {
					const auto sw = eng.kv_swap_stats();
					observed_enospc_deferral = true;
					CHECK((sw.disk_entries + sw.ram_entries) >= 1u,
					      "deferred -ENOSPC retains swap entry intact");
					CHECK(sw.disk_spills == spills_at_arm,
					      "deferred -ENOSPC avoids re-spilling to disk");
					CHECK(sw.disk_restores <= disk_restores_at_arm + 1u,
					      "deferred -ENOSPC leaves swap entry for retry");
				}
			}

			CHECK(armed_enospc && observed_enospc_deferral,
			      "secondary -ENOSPC injection triggered during preempt resume");
			CHECK(done == 3u, "all 3 transactional-swap requests completed");
			for (uint32_t r = 0u; r < 3u; r++) {
				CHECK(rcs[r] == 0 && got[r] == ref_ids[r],
				      "resumed request matches greedy reference after rollback");
			}
			uint32_t tot = 0u, mx = 0u, av = 0u;
			CHECK(eng.debug_kv_block_bounds(tot, mx, av) && av == tot,
			      "zero leaked KV blocks on primary/secondary after recovery");
			const auto sw_end = eng.kv_swap_stats();
			CHECK(sw_end.errors == 0u && sw_end.ram_entries == 0u &&
			              sw_end.disk_entries == 0u,
			      "swap store drained cleanly after fault cleared");
		}
		if (!swap_dir.empty()) {
			(void)::unlink((swap_dir + "/.sweep.lock").c_str());
			(void)::rmdir(swap_dir.c_str());
		}
	}

	/* 2. Terminal -EIO when active_now == 0 drops preempted req and releases .cswp entry. */
	{
		char tmpl[] = "/tmp/cinder_tx_eio_XXXXXX";
		char *d = ::mkdtemp(tmpl);
		CHECK(d != nullptr, "mkdtemp for transactional swap EIO");
		std::string swap_dir = d ? d : "";

		EngineOptions bo{};
		bo.mode = ExecMode::LayerSplit;
		bo.first_gpu = GpuChoice::Cpu;
		bo.second_gpu = GpuChoice::Cpu;
		bo.split_layer = 1u;
		bo.layer_split_pipeline = false;
		bo.wire_f32 = true;
		bo.model_path = tmp.path();
		bo.context_len = 128u;
		bo.prefill_chunk = 32u;
		bo.temperature = 0.0f;
		bo.max_batch_size = 2u;
		bo.kv_pool_tokens = 64u; /* 4 blocks: req0 + req1 (2 blks each) preempt at tok 33 */
		bo.kv_pool_grow = false;
		bo.prefix_cache_slots = 0u;
		bo.kv_swap_ram_mb = 0u;
		bo.kv_swap_disk_mb = 64u;
		bo.kv_swap_dir = swap_dir;
		bo.kv_swap_disk_writes_gb = 10u;

		{
			std::vector<int> rcs(2u, 0);
			uint32_t done = 0u;

			DualGpuEngine eng;
			std::string err;
			CHECK(eng.init(bo, &err) == 0, err.c_str());

			auto orig_sec = eng.debug_swap_secondary_backend(nullptr);
			auto fi_ptr = std::make_unique<FaultInjectBackend>(std::move(orig_sec));
			FaultInjectBackend *fault = fi_ptr.get();
			(void)eng.debug_swap_secondary_backend(std::move(fi_ptr));
			for (uint32_t r = 0u; r < 2u; r++) {
				BatchSubmitItem item{};
				item.req.prompt_ids = prompts[r];
				item.req.max_tokens = 20u;
				item.on_done = [&, r](int rc, const RunStats &,
				                      const std::string &) {
					rcs[r] = rc;
					done++;
				};
				CHECK(eng.submit_batch_request(std::move(item)) == 0,
				      "submit EIO terminal swap req");
			}

			bool armed_eio = false;
			while (done < 2u) {
				if (!eng.step_batch(&err))
					break;
				if (!armed_eio && eng.kv_pool_stats().preemptions >= 1u) {
					for (int w = 0;
					     w < 500 && eng.kv_swap_stats().disk_entries == 0u;
					     w++) {
						std::this_thread::sleep_for(
							std::chrono::milliseconds(1));
					}
					if (eng.kv_swap_stats().disk_entries >= 1u) {
						armed_eio = true;
						fault->fail_next_restore_rc.store(
							-EIO, std::memory_order_release);
					}
				}
			}

			CHECK(armed_eio && done == 2u, "terminal EIO resume test completed");
			CHECK((rcs[0] == 0 && rcs[1] == -EIO) || (rcs[1] == 0 && rcs[0] == -EIO),
			      "survivor finishes ok while preempted req fails with -EIO");
			uint32_t tot = 0u, mx = 0u, av = 0u;
			CHECK(eng.debug_kv_block_bounds(tot, mx, av) && av == tot,
			      "terminal EIO rollback leaks zero primary/secondary KV blocks");
			const auto sw_end = eng.kv_swap_stats();
			CHECK(sw_end.ram_entries == 0u && sw_end.disk_entries == 0u,
			      "terminal failure unlinks orphaned .cswp entry");
		}
		if (!swap_dir.empty()) {
			(void)::unlink((swap_dir + "/.sweep.lock").c_str());
			(void)::rmdir(swap_dir.c_str());
		}
	}

	std::printf("[PASS] test_transactional_preempt_resume_secondary_failure\n");
}

} /* namespace */

int main()
{
	test_sampling_edge_cases();
	test_base_contract_defaults();
	test_cli_prefill_chunk_auto_and_explicit();
	test_auto_prefill_chunk_resolvers();
	test_arch_cpu(ArchKind::Qwen3,     "cpu qwen3");
	test_arch_cpu(ArchKind::Qwen35,    "cpu qwen35");
	test_arch_cpu(ArchKind::Qwen35Moe, "cpu qwen35moe");
	test_arch_cpu(ArchKind::Qwen4Exp,  "cpu qwen4exp");
	test_cpu_split_moe_batched(ArchKind::Qwen35Moe, "qwen35moe");
	test_cpu_split_moe_batched(ArchKind::Qwen4Exp,  "qwen4exp");
	test_cpu_qwen4exp_snapshot_and_chunked_prefill();
	test_cpu_snapshot_prefix_truncation_and_nonzero_capture();
	test_cpu_negative_and_recurrent_history_isolation();

	/* Always run ContinuousBatcher + Option 2 tests on CPU (including under ASan/UBSan!) */
	test_continuous_batcher_modes_and_cancel(/*cpu_only=*/true);
	test_option2_hybrid_speculative_autoswitch(/*cpu_only=*/true);
	test_option2_native_mtp_and_prefix_cache(/*cpu_only=*/true);
	test_cli_dflash2_and_hybrid_flags();
	test_mtp_same_gpu_hybrid_prompt_copy(/*cpu_only=*/true);
	test_batcher_sampling_and_boundaries(/*cpu_only=*/true);
	test_prefill_progress_and_cache_created(/*cpu_only=*/true);
	test_option2_concurrent_submit_waiters_and_cancel_all(/*cpu_only=*/true);
	test_batch_cow_prefix_sharing(/*cpu_only=*/true);
	test_batch_forced_preemption(/*cpu_only=*/true);
	test_batch_preempt_cancelled(/*cpu_only=*/true);
	test_batch_layersplit_hybrid_preemption(/*cpu_only=*/true);
	test_batch_oversized_prompt_enospc(/*cpu_only=*/true);
	test_generate_kv_pool_cap_and_cleanup(/*cpu_only=*/true);
	test_batch_hybrid_cow_prefix_cache(/*cpu_only=*/true);
	test_batch_speculative_cow_rejected_draft_isolation(/*cpu_only=*/true);
	test_unified_prefill_decode_step_and_busy_guard(/*cpu_only=*/true);
	test_prefill_decode_prefix_cache_and_short_bypass();
	test_prefill_decode_overlapped_async_preempt_and_cancel();
	test_prefill_accel_bypass_prefix_cancel();
	test_auto_prefill_chunk_engine_modes(/*cpu_only=*/true);
	test_batch_swa_layersplit_and_prefill_decode(/*cpu_only=*/true);
	test_batch_swa_prefix_cache_and_disk_store(/*cpu_only=*/true);
	test_batch_dynamic_kv_grow_and_nvme_swap(/*cpu_only=*/true);
	test_batch_moe_expert_cache(/*cpu_only=*/true);
	test_layer_split_microbatch_pipeline(/*cpu_only=*/true);
	test_layer_split_solo_spec_pipeline(/*cpu_only=*/true);
	test_layer_split_solo_spec_rollback_failure();
	test_transactional_preempt_resume_secondary_failure();
#ifndef CINDER_BATCH_TEST_CPU_ONLY
	macrdna_metal_ctx_t *mctx = nullptr;
	if (macrdna_metal_ctx_create(&mctx) != 0 || !mctx) {
		std::fprintf(stderr, "Failed to create Metal context\n");
		return 1;
	}
	test_arch_metal(mctx, ArchKind::Qwen3,     "metal qwen3");
	test_arch_metal(mctx, ArchKind::Qwen35,    "metal qwen35");
	test_arch_metal(mctx, ArchKind::Qwen35Moe, "metal qwen35moe");
	test_arch_metal(mctx, ArchKind::Qwen4Exp,  "metal qwen4exp");
	test_metal_qsa_mixed_and_fallback(mctx);
	test_metal_max_slots_and_pos0(mctx);
	test_metal_negative_mtp_and_history(mctx);
	test_metal_qwen4exp_snapshot_and_ple_contracts(mctx);
	test_metal_snapshot_isolation_and_expert_split(mctx);
	test_metal_conv_k_head_dim_quant_and_realloc(mctx);
	test_metal_expert_split_fp16_qwen4exp_and_edges(mctx);
	macrdna_metal_ctx_destroy(mctx);
	test_continuous_batcher_modes_and_cancel(/*cpu_only=*/false);
	test_option2_hybrid_speculative_autoswitch(/*cpu_only=*/false);
	test_option2_native_mtp_and_prefix_cache(/*cpu_only=*/false);
	test_mtp_same_gpu_hybrid_prompt_copy(/*cpu_only=*/false);
	test_batcher_sampling_and_boundaries(/*cpu_only=*/false);
	test_option2_concurrent_submit_waiters_and_cancel_all(/*cpu_only=*/false);
	test_batch_cow_prefix_sharing(/*cpu_only=*/false);
	test_batch_forced_preemption(/*cpu_only=*/false);
	test_batch_preempt_cancelled(/*cpu_only=*/false);
	test_batch_layersplit_hybrid_preemption(/*cpu_only=*/false);
	test_batch_oversized_prompt_enospc(/*cpu_only=*/false);
	test_generate_kv_pool_cap_and_cleanup(/*cpu_only=*/false);
	test_batch_hybrid_cow_prefix_cache(/*cpu_only=*/false);
	test_batch_speculative_cow_rejected_draft_isolation(/*cpu_only=*/false);
	test_unified_prefill_decode_step_and_busy_guard(/*cpu_only=*/false);
	test_auto_prefill_chunk_engine_modes(/*cpu_only=*/false);
	test_batch_swa_layersplit_and_prefill_decode(/*cpu_only=*/false);
	test_batch_swa_prefix_cache_and_disk_store(/*cpu_only=*/false);
	test_batch_dynamic_kv_grow_and_nvme_swap(/*cpu_only=*/false);
	test_batch_moe_expert_cache(/*cpu_only=*/false);
	test_layer_split_microbatch_pipeline(/*cpu_only=*/false);
	test_layer_split_solo_spec_pipeline(/*cpu_only=*/false);
#endif

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_batch: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_engine_batch: ALL TESTS PASSED\n");
	return 0;
}
