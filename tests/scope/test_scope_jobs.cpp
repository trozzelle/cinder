/*
 * Cinder Scope Wave 4 unit & integration tests: tests/test_scope_jobs.cpp
 *
 * Covers:
 *   1. JlensGramAccumulator FP64 Gram/Cholesky ridge recovery, resume.gram.bin
 *      checkpoints, checksum/shape validation, and near-singular lambda escalation.
 *   2. DualGpuEngine::harvest_hidden_sequence + project_hidden_to_logits across
 *      SingleCpu, LayerSplit (CPU+CPU), and Inkling2 (SingleCpu & LayerSplit).
 *   3. ScopeStore job CRUD, oldest-first listing, mark_job_seen, and PID crash recovery.
 *   4. ScopeJobManager end-to-end /jlens learn (fit + resume + cancel + overlap 409)
 *      and /concept learn + /concept calibrate (version 4 schema + chats.json).
 */
#include "harness/inkling2_synth.h"
#include "base/json.h"
#include "runtime/scheduler/scheduler.h"
#include "scope/scope_fit.h"
#include "scope/scope_jobs.h"
#include "scope/store/scope_lens.h"
#include "scope/store/scope_store.h"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace cinder;
using namespace cinder::scope;
namespace fs = std::filesystem;

static void write_synth_llama_gguf(const std::string &path, uint32_t L = 2u, uint32_t seed = 42u)
{
	using namespace ink2_synth;
	const uint32_t D = 32u, H = 2u, Hkv = 2u, FF = 64u;
	std::vector<std::string> vocab;
	for (char c = 'a'; c <= 'z'; ++c)
		vocab.emplace_back(1u, c);
	for (char c = '0'; c <= '9'; ++c)
		vocab.emplace_back(1u, c);
	vocab.push_back("\xC4\xA0"); /* space */
	vocab.push_back("\xC4\x8A"); /* newline */
	vocab.push_back(":");
	vocab.push_back(".");
	vocab.push_back(",");
	vocab.push_back("<|eos|>");
	const uint32_t V = static_cast<uint32_t>(vocab.size());

	Synth      s(seed);
	GgufWriter w;
	w.str("general.architecture", "llama");
	w.u32("llama.block_count", L);
	w.u32("llama.context_length", 256u);
	w.u32("llama.embedding_length", D);
	w.u32("llama.feed_forward_length", FF);
	w.u32("llama.attention.head_count", H);
	w.u32("llama.attention.head_count_kv", Hkv);
	w.f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
	w.str("tokenizer.ggml.model", "gpt2");
	w.str_arr("tokenizer.ggml.tokens", vocab);
	w.u32("tokenizer.ggml.eos_token_id", V - 1u);

	w.tensor("token_embd.weight", {D, V}, kTypeF32, s.f32(D * V, 0.25f));
	w.tensor("output_norm.weight", {D}, kTypeF32, s.f32(D, 0.05f, 1.0f));
	w.tensor("output.weight", {D, V}, kTypeF32, s.f32(D * V, 0.25f));
	for (uint32_t l = 0u; l < L; ++l) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.tensor(p + "attn_norm.weight", {D}, kTypeF32, s.f32(D, 0.05f, 1.0f));
		w.tensor(p + "attn_q.weight", {D, D}, kTypeF32, s.f32(D * D, 0.12f));
		w.tensor(p + "attn_k.weight", {D, D}, kTypeF32, s.f32(D * D, 0.12f));
		w.tensor(p + "attn_v.weight", {D, D}, kTypeF32, s.f32(D * D, 0.12f));
		w.tensor(p + "attn_output.weight", {D, D}, kTypeF32, s.f32(D * D, 0.12f));
		w.tensor(p + "ffn_norm.weight", {D}, kTypeF32, s.f32(D, 0.05f, 1.0f));
		w.tensor(p + "ffn_gate.weight", {D, FF}, kTypeF32, s.f32(D * FF, 0.12f));
		w.tensor(p + "ffn_up.weight", {D, FF}, kTypeF32, s.f32(D * FF, 0.12f));
		w.tensor(p + "ffn_down.weight", {FF, D}, kTypeF32, s.f32(FF * D, 0.12f));
	}
	assert(w.write(path));
}

static void write_synth_ink2_gguf(const std::string &path, uint32_t seed = 99u)
{
	using namespace ink2_synth;
	Synth             s(seed);
	GgufWriter        w;
	const std::string a = "inkling2_loop.";
	w.str("general.architecture", "inkling2_loop");
	w.u32(a + "block_count", kLayers);
	w.u32(a + "context_length", 256u);
	w.u32(a + "embedding_length", kD);
	w.u32(a + "feed_forward_length", kFf);
	w.u32_arr(a + "attention.head_count", std::vector<uint32_t>(kLayers, kH));
	w.u32_arr(a + "attention.head_count_kv", std::vector<uint32_t>(kLayers, kHkv));
	w.f32(a + "attention.layer_norm_rms_epsilon", 1e-6f);
	w.u32(a + "expert_count", kExperts);
	w.u32(a + "expert_used_count", kTopK);
	w.u32(a + "attention.key_length", kHd);
	w.u32(a + "attention.value_length", kHd);
	w.u32(a + "attention.key_length_swa", kHd);
	w.u32(a + "attention.value_length_swa", kHd);
	w.u32(a + "loop.count", kPasses);
	w.u32(a + "loop.start", kLoopStart);
	w.u32(a + "loop.end", kLoopEnd);
	w.u32(a + "loop.gate_rank", kRank);
	w.boolean(a + "loop.varying", false);
	w.u32(a + "vocab_size", kVocabPad);
	w.u32(a + "vocab_size_unpadded", kVocab);
	w.u32(a + "expert_feed_forward_length", kFf);
	w.u32(a + "rope.dimension_count", 0u);
	w.u32(a + "attention.sliding_window", kWindow);
	std::vector<bool> pattern;
	for (uint32_t l = 0u; l < kLayers; ++l)
		pattern.push_back(is_swa_layer(l));
	w.bool_arr(a + "attention.sliding_window_pattern", pattern);
	w.u32(a + "shortconv.l_cache", kConv);
	w.f32(a + "expert_weights_scale", 8.0f);
	w.f32(a + "activation.situ_beta", 4.0f);
	w.f32(a + "activation.situ_linear_beta", 25.0f);
	w.u32(a + "attn_res.block_size", kBlock);
	w.f32(a + "final_logit_softcapping", kSoftcap);
	w.u32(a + "attention.relative_length", kRel);
	w.u32(a + "attention.relative_extent", kExtent);
	w.f32(a + "attention.qk_clip", kQkClip);
	w.f32(a + "attention.relative_clip", kRelClip);
	w.u32(a + "attention.log_scale_floor", kLogFloor);
	w.f32(a + "attention.log_scale_alpha", kAlpha);
	w.str("tokenizer.ggml.model", "gpt2");
	w.str("tokenizer.ggml.pre", "inkling2");
	std::vector<std::string> vocab;
	for (char c = 'a'; c <= 'z'; ++c)
		vocab.emplace_back(1u, c);
	for (char c = '0'; c <= '9'; ++c)
		vocab.emplace_back(1u, c);
	vocab.push_back("\xC4\xA0");
	vocab.push_back("\xC4\x8A");
	vocab.push_back(":");
	vocab.push_back("<|eos|>");
	assert(vocab.size() == kVocab);
	w.str_arr("tokenizer.ggml.tokens", vocab);
	w.u32("tokenizer.ggml.eos_token_id", kVocab - 1u);

	const uint32_t qd = kH * kHd, kvd = kHkv * kHd;
	w.tensor("token_embd.weight", {kD, kVocabPad}, kTypeQ8_0, s.q8_0(kD * kVocabPad, 0.01f));
	w.tensor("token_embd_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
	w.tensor("output.weight", {kD, kVocabPad}, kTypeQ8_0, s.q8_0(kD * kVocabPad, 0.004f));
	w.tensor("output_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
	w.tensor("output_res_query.weight", {kD}, kTypeF32, s.f32(kD, 0.5f));
	for (uint32_t l = 0u; l < kLayers; ++l) {
		const std::string b   = "blk." + std::to_string(l) + ".";
		const bool        swa = is_swa_layer(l);
		const uint32_t    ext = swa ? kWindow : kExtent;
		w.tensor(b + "attn_q.weight", {kD, qd}, kTypeQ8_0, s.q8_0(kD * qd, 0.003f));
		w.tensor(b + "attn_k.weight", {kD, kvd}, kTypeQ8_0, s.q8_0(kD * kvd, 0.003f));
		w.tensor(b + "attn_v.weight", {kD, kvd}, kTypeQ8_0, s.q8_0(kD * kvd, 0.003f));
		w.tensor(b + "attn_output.weight", {qd, kD}, kTypeQ8_0, s.q8_0(qd * kD, 0.003f));
		w.tensor(b + "attn_gate.weight", {kD, qd}, kTypeQ8_0, s.q8_0(kD * qd, 0.003f));
		w.tensor(b + "attn_rel.weight", {kD, kH * kRel}, kTypeQ8_0, s.q8_0(kD * kH * kRel, 0.003f));
		w.tensor(b + "attn_sink_proj.weight", {kD, kH}, kTypeBf16, s.bf16(kD * kH, 0.2f));
		w.tensor(b + "attn_q_clip.weight", {kHd, kH}, kTypeF32, s.f32(kHd * kH, 0.3f, 1.0f));
		w.tensor(b + "attn_rel_clip.weight", {kRel, kH}, kTypeF32, s.f32(kRel * kH, 0.3f, 1.0f));
		w.tensor(b + "attn_rel_bias.weight", {kRel, ext}, kTypeF32, s.f32(kRel * ext, 0.8f));
		w.tensor(b + "attn_k_conv.weight", {kConv, kvd}, kTypeF32, s.f32(kConv * kvd, 0.5f));
		w.tensor(b + "attn_v_conv.weight", {kConv, kvd}, kTypeF32, s.f32(kConv * kvd, 0.5f));
		w.tensor(b + "attn_post_conv.weight", {kConv, kD}, kTypeF32, s.f32(kConv * kD, 0.5f));
		w.tensor(b + "ffn_post_conv.weight", {kConv, kD}, kTypeF32, s.f32(kConv * kD, 0.5f));
		if (swa) {
			w.tensor(b + "attn_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
		} else {
			w.tensor(b + "attn_q_inp_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
			w.tensor(b + "attn_k_inp_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
			w.tensor(b + "attn_v_inp_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
			w.tensor(b + "attn_k_conv_proj.weight", {kD, kConv * kHkv}, kTypeBf16, s.bf16(kD * kConv * kHkv, 0.1f));
			w.tensor(b + "attn_v_conv_proj.weight", {kD, kConv * kHkv}, kTypeBf16, s.bf16(kD * kConv * kHkv, 0.1f));
		}
		if (l > 0u) {
			const uint32_t nq = swa ? 1u : 3u;
			w.tensor(b + "attn_res_query.weight", {kD, nq}, kTypeF32, s.f32(kD * nq, 0.5f));
		}
		w.tensor(b + "ffn_res_query.weight", {kD}, kTypeF32, s.f32(kD, 0.5f));
		w.tensor(b + "ffn_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
		w.tensor(b + "ffn_gate_inp.weight", {kD, kExperts}, kTypeF32, s.f32(kD * kExperts, 0.3f));
		w.tensor(b + "exp_probs_b.bias", {kExperts}, kTypeF32, s.f32(kExperts, 0.2f));
		if (l < 4u) {
			w.tensor(b + "ffn_gate_up_exps.weight", {kD, 2u * kFf, kExperts}, kTypeNvfp4,
				 s.nvfp4(static_cast<size_t>(kD) * 2u * kFf * kExperts));
			w.tensor(b + "ffn_down_exps.weight", {kFf, kD, kExperts}, kTypeNvfp4,
				 s.nvfp4(static_cast<size_t>(kFf) * kD * kExperts));
			w.tensor(b + "ffn_gate_up_exps.scale", {kExperts}, kTypeF32, s.f32(kExperts, 0.3f, 1.0f));
			w.tensor(b + "ffn_down_exps.scale", {kExperts}, kTypeF32, s.f32(kExperts, 0.3f, 1.0f));
		} else {
			w.tensor(b + "ffn_gate_up_exps.weight", {kD, 2u * kFf, kExperts}, kTypeQ8_0,
				 s.q8_0(static_cast<size_t>(kD) * 2u * kFf * kExperts, 0.002f));
			w.tensor(b + "ffn_down_exps.weight", {kFf, kD, kExperts}, kTypeQ8_0,
				 s.q8_0(static_cast<size_t>(kFf) * kD * kExperts, 0.002f));
		}
		if (l >= kLoopStart && l < kLoopEnd) {
			w.tensor(b + "loop_msg_query.weight", {kD, 4u}, kTypeF32, s.f32(kD * 4u, 0.5f));
			for (const char *c : {"q", "k", "v", "ffn"}) {
				const std::string cb = b + "loop_" + c + "_ctrl_";
				w.tensor(cb + "down.weight", {2u * kD, kRank}, kTypeF32, s.f32(2u * kD * kRank, 0.2f));
				w.tensor(cb + "gain.weight", {kRank, kD}, kTypeF32, s.f32(kRank * kD, 0.3f));
				w.tensor(cb + "forget.weight", {kRank, kD}, kTypeF32, s.f32(kRank * kD, 0.3f));
			}
		}
	}
	assert(w.write(path));
}

static void test_gram_accumulator_exact_and_resume()
{
	const uint32_t L = 2u;
	const uint32_t D = 16u;
	const uint32_t N = 256u;

	std::mt19937                          rng(12345u);
	std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

	/* Ground-truth non-symmetric linear maps J_0, J_1 mapping x_l -> y */
	std::vector<float> J0_true(D * D);
	std::vector<float> J1_true(D * D);
	for (float &v : J0_true)
		v = dist(rng);
	for (float &v : J1_true)
		v = dist(rng);

	/* Generate well-conditioned X_0 and Y = J0_true * X_0, X_1 = Y with J1_true = I or separate X_0, X_1 */
	std::vector<float> Y(N * D, 0.0f);
	std::vector<float> H(N * L * D, 0.0f);
	for (uint32_t t = 0u; t < N; ++t) {
		for (uint32_t i = 0u; i < D; ++i)
			H[(t * L + 0u) * D + i] = dist(rng);
		for (uint32_t r = 0u; r < D; ++r) {
			double s = 0.0;
			for (uint32_t c = 0u; c < D; ++c)
				s += static_cast<double>(J0_true[r * D + c]) * static_cast<double>(H[(t * L + 0u) * D + c]);
			Y[t * D + r] = static_cast<float>(s);
		}
		/* Layer 1 equals Y directly so true J_1 = Identity */
		for (uint32_t i = 0u; i < D; ++i)
			H[(t * L + 1u) * D + i] = Y[t * D + i];
	}

	JlensGramAccumulator acc;
	assert(acc.init(L, D, 0xCAFEBABEull) == 0);
	/* Feed in two batches to test incremental accumulation */
	assert(acc.add_batch(H.data(), Y.data(), N / 2u) == 0);
	assert(acc.add_batch(H.data() + (N / 2u) * L * D, Y.data() + (N / 2u) * D, N / 2u) == 0);
	assert(acc.total_tokens() == N);

	std::map<std::string, ScopeTensor> solved;
	std::string                        err;
	assert(acc.solve_ridge(1e-8, solved, &err) == 0);
	assert(solved.count("J_0") == 1u && solved.count("J_1") == 1u);

	float max_err0 = 0.0f;
	for (size_t i = 0u; i < D * D; ++i)
		max_err0 = std::max(max_err0, std::fabs(solved["J_0"].data[i] - J0_true[i]));
	assert(max_err0 < 1e-3f);

	float max_err1 = 0.0f;
	for (uint32_t r = 0u; r < D; ++r) {
		for (uint32_t c = 0u; c < D; ++c) {
			const float expect = (r == c) ? 1.0f : 0.0f;
			max_err1 = std::max(max_err1, std::fabs(solved["J_1"].data[r * D + c] - expect));
		}
	}
	assert(max_err1 < 1e-3f);

	/* Checkpoint save / peek / reload equivalence + corruption rejection */
	const fs::path ckpt = fs::temp_directory_path() / ("cinder_gram_" + std::to_string(::getpid()) + ".bin");
	std::error_code ec;
	fs::remove(ckpt, ec);
	assert(acc.save_checkpoint(ckpt.string(), 3u, &err) == 0);

	uint32_t peek_w = 0u;
	assert(JlensGramAccumulator::peek_checkpoint_windows(ckpt.string(), L, D, 0xCAFEBABEull, peek_w));
	assert(peek_w == 3u);
	assert(!JlensGramAccumulator::peek_checkpoint_windows(ckpt.string(), L, D, 0xDEADull, peek_w));

	JlensGramAccumulator acc2;
	uint32_t             loaded_w = 0u;
	assert(acc2.load_checkpoint(ckpt.string(), L, D, 0xCAFEBABEull, loaded_w, &err) == 0);
	assert(loaded_w == 3u && acc2.total_tokens() == N);
	std::map<std::string, ScopeTensor> solved2;
	assert(acc2.solve_ridge(1e-8, solved2, &err) == 0);
	for (size_t i = 0u; i < D * D; ++i)
		assert(std::fabs(solved["J_0"].data[i] - solved2["J_0"].data[i]) < 1e-6f);

	/* Corrupt one byte -> checksum mismatch */
	{
		std::fstream fs_corrupt(ckpt, std::ios::binary | std::ios::in | std::ios::out);
		fs_corrupt.seekp(64);
		char b = 0;
		fs_corrupt.read(&b, 1);
		b ^= 0x55;
		fs_corrupt.seekp(64);
		fs_corrupt.write(&b, 1);
	}
	assert(acc2.load_checkpoint(ckpt.string(), L, D, 0xCAFEBABEull, loaded_w, &err) == -EINVAL);
	fs::remove(ckpt, ec);

	/* Rank-deficient all-zero activations: ridge regularization still succeeds cleanly */
	JlensGramAccumulator acc_zero;
	assert(acc_zero.init(1u, 8u, 1ull) == 0);
	std::vector<float> z(4u * 8u, 0.0f);
	assert(acc_zero.add_batch(z.data(), z.data(), 4u) == 0);
	std::map<std::string, ScopeTensor> solved_z;
	assert(acc_zero.solve_ridge(1e-3, solved_z, &err) == 0);
	for (float v : solved_z["J_0"].data)
		assert(std::isfinite(v));

	std::printf("[PASS] test_gram_accumulator_exact_and_resume (max_err0=%.2e)\n", static_cast<double>(max_err0));
}

static void test_harvest_hidden_and_project_multi_topology()
{
	const fs::path root = fs::temp_directory_path() / ("cinder_scope_harvest_" + std::to_string(::getpid()));
	std::error_code ec;
	fs::remove_all(root, ec);
	fs::create_directories(root, ec);

	/* 1. Dense 4-layer Llama: SingleCpu vs LayerSplit (CPU+CPU) parity + stride + cancel */
	const fs::path llama_p = root / "llama4.gguf";
	write_synth_llama_gguf(llama_p.string(), 4u, 77u);
	const std::vector<int32_t> seq = {0, 1, 2, 3, 4, 5, 6, 7};

	auto run_harvest = [&](ExecMode mode, int split_layer, uint32_t start_pos, uint32_t stride,
			       std::vector<uint32_t> &out_pos,
			       std::vector<std::vector<float>> &out_h,
			       std::vector<std::vector<float>> &out_logits) {
		EngineOptions eopts;
		eopts.model_path    = llama_p.string();
		eopts.mode          = mode;
		eopts.first_gpu     = GpuChoice::Cpu;
		eopts.second_gpu    = GpuChoice::Cpu;
		eopts.wire_f32      = true;
		eopts.context_len   = 64u;
		eopts.prefill_chunk = 4u;
		eopts.split_layer   = split_layer;
		DualGpuEngine eng;
		std::string   err;
		assert(eng.init(eopts, &err) == 0);

		DualGpuEngine::HarvestHiddenOptions hopts;
		hopts.harvest_start_pos = start_pos;
		hopts.stride            = stride;
		hopts.need_logits       = true;
		const uint32_t n_depth  = eng.config().n_layers;
		const uint32_t d        = eng.config().d_model;
		const uint32_t vocab    = eng.config().vocab_size;
		int rc = eng.harvest_hidden_sequence(
		    seq, hopts,
		    [&](uint32_t pos, int32_t, const float *h_ld, const float *logits) -> bool {
			    out_pos.push_back(pos);
			    out_h.emplace_back(h_ld, h_ld + static_cast<size_t>(n_depth) * d);
			    assert(logits != nullptr);
			    out_logits.emplace_back(logits, logits + vocab);
			    return true;
		    },
		    &err);
		assert(rc == 0);

		/* Also verify project_hidden_to_logits matches final layer logits on last harvested token */
		std::vector<float> proj(vocab, 0.0f);
		const float       *last_layer_h = out_h.back().data() + static_cast<size_t>(n_depth - 1u) * d;
		assert(eng.project_hidden_to_logits(last_layer_h, 1u, proj.data(), &err) == 0);
		float max_pdiff = 0.0f;
		for (uint32_t v = 0u; v < vocab; ++v)
			max_pdiff = std::max(max_pdiff, std::fabs(proj[v] - out_logits.back()[v]));
		assert(max_pdiff < 1e-4f);

		/* Verify cancel_flag returns -ECANCELED */
		std::atomic<bool> cancel{true};
		hopts.cancel_flag = &cancel;
		assert(eng.harvest_hidden_sequence(seq, hopts, [](uint32_t, int32_t, const float *, const float *) { return true; }, &err) == -ECANCELED);

		eng.shutdown();
	};

	std::vector<uint32_t>           p_single, p_split, p_stride;
	std::vector<std::vector<float>> h_single, h_split, h_stride;
	std::vector<std::vector<float>> l_single, l_split, l_stride;
	run_harvest(ExecMode::SingleCpu, -1, 2u, 1u, p_single, h_single, l_single);
	run_harvest(ExecMode::LayerSplit, 2, 2u, 1u, p_split, h_split, l_split);
	run_harvest(ExecMode::SingleCpu, -1, 2u, 2u, p_stride, h_stride, l_stride);

	assert(p_single == std::vector<uint32_t>({2u, 3u, 4u, 5u, 6u, 7u}));
	assert(p_split == p_single);
	assert(p_stride == std::vector<uint32_t>({2u, 4u, 6u}));

	for (size_t i = 0u; i < h_single.size(); ++i) {
		for (size_t j = 0u; j < h_single[i].size(); ++j)
			assert(std::fabs(h_single[i][j] - h_split[i][j]) < 1e-4f);
	}
	for (size_t i = 0u; i < h_stride.size(); ++i) {
		const size_t ref_i = i * 2u;
		for (size_t j = 0u; j < h_stride[i].size(); ++j)
			assert(std::fabs(h_stride[i][j] - h_single[ref_i][j]) < 1e-5f);
	}

	/* 2. Inkling 2 looped MoE: SingleCpu vs LayerSplit (CPU+CPU) harvest parity */
	const fs::path ink_p = root / "ink2.gguf";
	write_synth_ink2_gguf(ink_p.string(), 99u);
	auto run_ink = [&](ExecMode mode, int split_layer, std::vector<float> &last_h) {
		EngineOptions eopts;
		eopts.model_path    = ink_p.string();
		eopts.mode          = mode;
		eopts.first_gpu     = GpuChoice::Cpu;
		eopts.second_gpu    = GpuChoice::Cpu;
		eopts.wire_f32      = true;
		eopts.context_len   = 64u;
		eopts.prefill_chunk = 4u;
		eopts.split_layer   = split_layer;
		DualGpuEngine eng;
		std::string   err;
		assert(eng.init(eopts, &err) == 0);
		const uint32_t n_depth = eng.config().inkling2.n_visits(eng.config().n_layers);
		const uint32_t d       = eng.config().d_model;
		DualGpuEngine::HarvestHiddenOptions hopts;
		hopts.harvest_start_pos = 3u;
		int rc = eng.harvest_hidden_sequence(
		    {0, 1, 2, 3, 4}, hopts,
		    [&](uint32_t, int32_t, const float *h_ld, const float *) -> bool {
			    last_h.assign(h_ld, h_ld + static_cast<size_t>(n_depth) * d);
			    return true;
		    },
		    &err);
		assert(rc == 0);
		eng.shutdown();
	};
	std::vector<float> ink_single, ink_split;
	run_ink(ExecMode::SingleCpu, -1, ink_single);
	run_ink(ExecMode::LayerSplit, 2, ink_split);
	assert(!ink_single.empty() && ink_single.size() == ink_split.size());
	for (size_t i = 0u; i < ink_single.size(); ++i)
		assert(std::fabs(ink_single[i] - ink_split[i]) < 1e-4f);

	fs::remove_all(root, ec);
	std::printf("[PASS] test_harvest_hidden_and_project_multi_topology\n");
}

static void test_scope_store_jobs_and_crash_recovery()
{
	const fs::path  root = fs::temp_directory_path() / ("cinder_scope_store_jobs_" + std::to_string(::getpid()));
	std::error_code ec;
	fs::remove_all(root, ec);
	fs::create_directories(root, ec);

	ScopeStore  st;
	std::string err;
	assert(st.open(root.string(), &err) == 0);

	ScopeJobRecord j1;
	j1.job_id     = "job-1";
	j1.kind       = "learn";
	j1.name       = "warm";
	j1.model_id   = "m1";
	j1.origin     = "pi";
	j1.started_at = 100;
	j1.updated_at = 105;
	j1.outcome    = "done";
	j1.state_json = R"({"kind":"learn","job":"job-1","name":"warm","seen":false,"outcome":"done"})";
	assert(st.upsert_job(j1, &err) == 0);

	/* Stale running job with dead PID */
	ScopeJobRecord j2;
	j2.job_id     = "job-stale";
	j2.kind       = "lens-learn";
	j2.name       = "m1";
	j2.model_id   = "m1";
	j2.origin     = "cli";
	j2.started_at = 200;
	j2.updated_at = 205;
	j2.outcome    = "";
	j2.state_json = R"({"kind":"lens-learn","job":"job-stale","name":"m1","pid":9999999,"outcome":null})";
	assert(st.upsert_job(j2, &err) == 0);

	assert(st.mark_job_seen("job-1", &err) == 0);
	ScopeJobRecord got1;
	assert(st.get_job("job-1", got1) == 0);
	JsonValue gj1;
	assert(json_parse(got1.state_json, gj1) == 0);
	assert(gj1["seen"].as_bool() == true);

	assert(st.recover_stale_jobs(static_cast<int64_t>(::getpid()), &err) == 0);
	ScopeJobRecord got2;
	assert(st.get_job("job-stale", got2) == 0);
	assert(got2.outcome == "interrupted");
	JsonValue gj2;
	assert(json_parse(got2.state_json, gj2) == 0);
	assert(gj2["outcome"].as_string() == "interrupted");

	auto list = st.list_recent_jobs(10u);
	assert(list.size() == 2u);
	assert(list[0].job_id == "job-1");
	assert(list[1].job_id == "job-stale");

	st.close();
	fs::remove_all(root, ec);
	std::printf("[PASS] test_scope_store_jobs_and_crash_recovery\n");
}

static void test_job_manager_jlens_and_concept_lifecycle()
{
	const fs::path  root = fs::temp_directory_path() / ("cinder_scope_jobmgr_" + std::to_string(::getpid()));
	std::error_code ec;
	fs::remove_all(root, ec);
	fs::create_directories(root, ec);

	const fs::path model_p   = root / "llama2.gguf";
	const fs::path scope_dir = root / "scope";
	write_synth_llama_gguf(model_p.string(), 2u, 33u);

	EngineOptions eopts;
	eopts.model_path    = model_p.string();
	eopts.mode          = ExecMode::SingleCpu;
	eopts.context_len   = 128u;
	eopts.prefill_chunk = 8u;
	DualGpuEngine eng;
	std::string   err;
	assert(eng.init(eopts, &err) == 0);

	auto store = std::make_shared<ScopeStore>();
	assert(store->open(scope_dir.string(), &err) == 0);
	ScopeModelRecord mrec;
	mrec.model_id      = "synth-w4";
	mrec.checkpoint_id = "synth-w4";
	mrec.n_layers      = eng.config().n_layers;
	mrec.d_model       = eng.config().d_model;
	assert(store->upsert_model(mrec, &err) == 0);

	std::mutex eng_mu;
	auto       excl_runner = [&](const std::string &,
				     std::function<int(DualGpuEngine &, std::string *)> fn,
				     std::atomic<bool> *,
				     std::string *rerr) -> int {
		std::lock_guard<std::mutex> lk(eng_mu);
		return fn(eng, rerr);
	};
	auto gen_runner = [&](const GenerateRequest &req, std::string &text_out, std::string *rerr) -> int {
		std::lock_guard<std::mutex> lk(eng_mu);
		text_out.clear();
		RunStats st;
		return eng.generate(
		    req, st,
		    [&](int32_t, const std::string &piece) { text_out.append(piece); },
		    rerr);
	};

	std::atomic<int> lens_reload_count{0};
	ScopeJobManager  mgr;
	mgr.bind(&eng, store, "synth-w4", excl_runner, gen_runner, [&]() { lens_reload_count++; });

	/* 1. Plan & run /jlens learn (1 window), then verify resume plan + 2nd window */
	JsonValue jplan;
	assert(mgr.plan_lens_learn("synth-w4", "", "", 1u, 16u, jplan, &err) == 0);
	assert(jplan["kind"].as_string() == "default");
	assert(jplan["resume"].as_int() == 0);
	const std::string expected_lens = jplan["lens"].as_string();
	assert(!expected_lens.empty());

	LensLearnRequest lreq;
	lreq.model         = "synth-w4";
	lreq.windows       = 1u;
	lreq.window_tokens = 16u;
	lreq.stride        = 2u;
	lreq.origin        = "pi";
	std::string jid1;
	assert(mgr.start_lens_learn(lreq, jid1, &err) == 0);
	mgr.wait_idle();
	assert(lens_reload_count.load() == 1);

	JsonValue jobs_snap = mgr.get_jobs_json();
	assert(jobs_snap["latest"].is_object());
	assert(jobs_snap["latest"]["job"].as_string() == jid1);
	assert(jobs_snap["latest"]["outcome"].as_string() == "done");
	assert(jobs_snap["latest"]["window"].as_string() == "cinder");
	assert(jobs_snap["latest"]["result"]["lens"].as_string() == expected_lens);
	assert(jobs_snap["latest"]["result"]["windows"].as_int() == 1);
	assert(jobs_snap["latest"]["result"]["heldout"]["hit10"].is_number());
	assert(jobs_snap["jobs"].as_array().size() == 1u);

	/* Verify saved J-lens loads cleanly with edit_band */
	const auto lenses = store->list_lenses("synth-w4", eng.config().n_layers, eng.config().d_model);
	assert(!lenses.empty());
	LoadedJlens jl;
	assert(jl.load_from_dir(lenses.front().dir, eng.config().n_layers, eng.config().d_model, &err) == 0);
	assert(jl.has_edit_band);

	/* Plan again -> resume == 1; run window 2 */
	JsonValue jplan2;
	assert(mgr.plan_lens_learn("synth-w4", "", "", 2u, 16u, jplan2, &err) == 0);
	assert(jplan2["resume"].as_int() == 1);
	lreq.windows = 2u;
	std::string jid2;
	assert(mgr.start_lens_learn(lreq, jid2, &err) == 0);
	mgr.wait_idle();
	JsonValue snap2 = mgr.get_jobs_json();
	assert(snap2["latest"]["result"]["windows"].as_int() == 2);

	/* 2. Plan & run /concept learn with supplied corpus -> verify artifacts + auto-calibration */
	const fs::path corpus_file = root / "warm_corpus.json";
	{
		std::ofstream ofs(corpus_file);
		ofs << R"({"description":"warm friendly tone","pairs":[)"
		    << R"({"prompt":"hello","positive":"hello warm friend glad to help","neutral":"ok done"},)"
		    << R"({"prompt":"thanks","positive":"so happy to assist you warmly","neutral":"acknowledged"},)"
		    << R"({"prompt":"help","positive":"gladly here with warm care","neutral":"proceed"},)"
		    << R"({"prompt":"bye","positive":"wishing you a wonderful bright day","neutral":"end"}]})";
	}
	JsonValue cplan;
	assert(mgr.plan_concept_learn("warm", "synth-w4", corpus_file.string(), cplan, &err) == 0);
	assert(cplan["source"].as_string() == "corpus");
	assert(cplan["taken"].is_null());

	ConceptLearnRequest creq;
	creq.name        = "warm";
	creq.description = "warm friendly tone";
	creq.model       = "synth-w4";
	creq.corpus_path = corpus_file.string();
	std::string cid1;
	assert(mgr.start_concept_learn(creq, cid1, &err) == 0);
	mgr.wait_idle();

	JsonValue csnap = mgr.get_jobs_json();
	assert(csnap["latest"]["job"].as_string() == cid1);
	assert(csnap["latest"]["outcome"].as_string() == "done");
	assert(csnap["latest"]["result"]["steerable"].is_bool());
	if (csnap["latest"]["result"]["steerable"].as_bool()) {
		assert(csnap["latest"]["result"]["calibration"]["version"].as_int() == kCalibrationVersion);

		/* Stored corpus is now discovered as source="own" */
		JsonValue cplan_own;
		assert(mgr.plan_concept_learn("warm", "synth-w4", "", cplan_own, &err) == 0);
		assert(cplan_own["source"].as_string() == "own");

		/* Standalone /concept calibrate */
		ConceptCalibrateRequest cal_req;
		cal_req.name  = "warm";
		cal_req.model = "synth-w4";
		std::string cal_jid;
		assert(mgr.start_concept_calibrate(cal_req, cal_jid, &err) == 0);
		mgr.wait_idle();
		JsonValue calsnap = mgr.get_jobs_json();
		assert(calsnap["latest"]["job"].as_string() == cal_jid);
		assert(calsnap["latest"]["outcome"].as_string() == "done");
		assert(calsnap["latest"]["result"]["calibration"]["version"].as_int() == kCalibrationVersion);
		std::string chats_json;
		assert(store->get_concept_chats_json("synth-w4", "warm", chats_json, &err) == 0);
		assert(chats_json.find("by_dose") != std::string::npos);
	}

	/* 3. Overlap 409 (-EEXIST) and cooperative cancel */
	std::atomic<bool> entered{false};
	auto              slow_excl = [&](const std::string &,
					  std::function<int(DualGpuEngine &, std::string *)>,
					  std::atomic<bool> *cf,
					  std::string *rerr) -> int {
		entered.store(true, std::memory_order_release);
		while (!(cf && cf->load(std::memory_order_relaxed)))
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
		if (rerr)
			*rerr = "cancelled";
		return -ECANCELED;
	};
	ScopeJobManager mgr_slow;
	mgr_slow.bind(&eng, store, "synth-w4", slow_excl, gen_runner);
	LensLearnRequest lslow;
	lslow.model         = "synth-w4";
	lslow.windows       = 5u;
	lslow.window_tokens = 16u;
	std::string j_slow, j_dup;
	assert(mgr_slow.start_lens_learn(lslow, j_slow, &err) == 0);
	while (!entered.load(std::memory_order_acquire))
		std::this_thread::sleep_for(std::chrono::milliseconds(5));
	assert(mgr_slow.start_lens_learn(lslow, j_dup, &err) == -EEXIST);
	bool cancelled = false;
	assert(mgr_slow.cancel_job(j_slow, cancelled, &err) == 0 && cancelled);
	mgr_slow.wait_idle();
	JsonValue slow_snap = mgr_slow.get_jobs_json();
	assert(slow_snap["latest"]["outcome"].as_string() == "interrupted");

	mgr_slow.unbind();
	mgr.unbind();
	store->close();
	eng.shutdown();
	fs::remove_all(root, ec);
	std::printf("[PASS] test_job_manager_jlens_and_concept_lifecycle\n");
}
static void test_scope_jobs_review_regressions()
{
	const fs::path  root = fs::temp_directory_path() / ("cinder_scope_regress_" + std::to_string(::getpid()));
	std::error_code ec;
	fs::remove_all(root, ec);
	fs::create_directories(root, ec);

	const fs::path gguf_path = root / "synth.gguf";
	const fs::path scope_dir = root / "scope_home";
	write_synth_llama_gguf(gguf_path.string(), 4u, 77u);

	DualGpuEngine eng;
	EngineOptions eopts;
	eopts.model_path    = gguf_path.string();
	eopts.mode          = ExecMode::SingleCpu;
	eopts.context_len   = 64u;
	eopts.prefill_chunk = 8u;
	std::string err;
	assert(eng.init(eopts, &err) == 0);
	auto store = std::make_shared<ScopeStore>();
	assert(store->open(scope_dir.string(), &err) == 0);

	/* Finding 7: Path-like >128-char model name produces valid <=128-char lens slug with no leading '-' */
	const std::string long_path_model =
	    "/very/deep/directory/structure/" + std::string(110u, 'a') + "/---weird.model.gguf";
	ScopeModelRecord mrec;
	mrec.model_id      = long_path_model;
	mrec.checkpoint_id = long_path_model;
	mrec.n_layers      = eng.config().n_layers;
	mrec.d_model       = eng.config().d_model;
	assert(store->upsert_model(mrec, &err) == 0);

	/* Finding 4: Disjoint train/held-out split even when corpus fits inside window_tokens */
	{
		std::vector<std::vector<int32_t>> train_w, held_w;
		std::string                       kind;
		uint64_t                          chash = 0u;
		assert(load_corpus_train_heldout_windows("", eng.tokenizer(), 2048u,
							 train_w, held_w, kind, chash, &err) == 0);
		assert(kind == "default");
		assert(!train_w.empty());
		assert(held_w.size() == 1u);
		assert(train_w != held_w);
	}

	/* Finding 5: Long prompts exceeding context_len preserve contrastive answer tokens */
	{
		std::string long_prompt;
		for (int i = 0; i < 40; ++i)
			long_prompt += "hello world ";
		std::vector<ContrastivePair> pairs = {
		    {long_prompt, "warm friendly bright", "cold terse flat"},
		    {long_prompt, "kind helpful glad", "no end stop"},
		    {long_prompt, "cheerful kind smile", "plain dull neutral"},
		    {long_prompt, "gentle sunny care", "brief dry bare"},
		};
		std::map<std::string, ScopeTensor> vecs;
		assert(harvest_concept_vectors(eng, pairs, vecs, nullptr, nullptr, &err) == 0);
		assert(!vecs.empty());
		bool any_nonzero = false;
		for (const auto &kv : vecs) {
			for (float v : kv.second.data) {
				if (std::fabs(v) > 1e-6f)
					any_nonzero = true;
			}
		}
		assert(any_nonzero);
		ConceptReaderSweepResult sw;
		assert(sweep_concept_reader_layer(eng, vecs, pairs, sw, nullptr, nullptr, &err) == 0);
	}

	/* Finding 2: run_concept_calibration emits calibration.json v4 + chats.json nested schema + canonical by_dose keys */
	{
		std::map<std::string, ScopeTensor> vecs;
		for (uint32_t l = 0u; l < eng.config().n_layers; ++l) {
			ScopeTensor t;
			t.shape = {eng.config().d_model};
			t.data.assign(eng.config().d_model, 0.0f);
			t.data[0] = 1.0f; /* unit norm */
			vecs["layer_" + std::to_string(l)] = std::move(t);
		}
		auto mock_gen = [&](const GenerateRequest &req, std::string &text_out, std::string *) -> int {
			if (!req.scope_plan) {
				const std::string decoded = eng.tokenizer().decode(req.prompt_ids);
				if (decoded.find("strict JSON") != std::string::npos) {
					text_out = R"({"style":3,"coherence":3,"useful":true})";
				} else {
					text_out = "short plain reply.";
				}
				return 0;
			}
			/* L2 norm of add_vec equals the dose (unit vector, no layer_norms) */
			double dose_sq = 0.0;
			for (const auto &op : req.scope_plan->steer_ops) {
				for (float v : op.add_vec)
					dose_sq += static_cast<double>(v) * static_cast<double>(v);
			}
			const double dose = std::sqrt(dose_sq);
			if (dose >= 0.9)
				text_out = std::string(200u, 'x'); /* runaway (>3x plain_len & degenerate) */
			else
				text_out = "warm helpful reply.";
			return 0;
		};
		ConceptCalibrationResult cal;
		assert(run_concept_calibration(eng, "warm", "warm tone", vecs, 1u, 1.0f,
					       mock_gen, cal, nullptr, nullptr, &err) == 0);

		JsonValue cal_j;
		assert(json_parse(cal.calibration_json, cal_j) == 0 && cal_j.is_object());
		assert(cal_j["version"].as_int() == kCalibrationVersion);
		assert(cal_j["plain"].is_object());
		assert(cal_j["plain"]["dose"].as_double() == 0.0);
		assert(cal_j["plain"]["good"].is_int());
		assert(cal_j["plain"]["turns"].as_int() == 6);
		assert(cal_j["plain"]["style"].is_number());
		assert(cal_j["plain"]["coherence"].is_number());

		bool saw_graded_dose  = false;
		bool saw_runaway_dose = false;
		for (const auto &sj : cal_j["strengths"].as_array()) {
			const JsonValue *dv = sj.find("dose");
			const JsonValue *sv = sj.find("style");
			const JsonValue *cv = sj.find("coherence");
			const JsonValue *rv = sj.find("runaway");
			assert(dv && dv->is_number());
			if (dv->as_double() >= 0.9) {
				saw_runaway_dose = true;
				assert(sv && sv->is_null());
				assert(cv && cv->is_null());
				assert(rv && rv->is_number() && rv->as_double() >= 2.0);
			} else {
				saw_graded_dose = true;
				assert(sv && sv->is_number());
				assert(cv && cv->is_number());
				assert(!rv);
			}
		}
		assert(saw_graded_dose && saw_runaway_dose);

		JsonValue chats_j;
		assert(json_parse(cal.chats_json, chats_j) == 0 && chats_j.is_object());
		assert(chats_j["by_dose"].is_object());
		assert(chats_j["by_dose"].find("0.5") != nullptr);
		assert(chats_j["by_dose"].find("1") != nullptr);
		assert(chats_j["by_dose"].find("0.50") == nullptr);
		assert(chats_j["conversations"].is_array() && !chats_j["conversations"].as_array().empty());
		const JsonValue &c0 = chats_j["conversations"].as_array()[0];
		assert(c0.find("title") && c0.find("title")->is_string() && !c0.find("title")->as_string().empty());
		assert(c0.find("turns") && c0.find("turns")->is_array() && !c0.find("turns")->as_array().empty());
		const JsonValue &t0 = c0.find("turns")->as_array()[0];
		assert(t0.find("turn") && t0.find("turn")->as_int() == 1);
		assert(t0.find("user") && t0.find("user")->is_string());
		const JsonValue *pl = t0.find("plain");
		const JsonValue *st = t0.find("steered");
		assert(pl && pl->is_object() && pl->find("text")->is_string() &&
		       pl->find("grade")->is_object() && pl->find("good")->is_bool() &&
		       pl->find("why_not")->is_array());
		assert(st && st->is_object() && st->find("text")->is_string() &&
		       st->find("good")->is_bool() && st->find("why_not")->is_array());
	}

	/* Findings 3, 4, 6, 7: Model validation, words collision, GPU_PHASES, unique window cap, eta=null on done */
	std::mutex               eng_mu;
	std::vector<std::string> observed_phases;
	ScopeJobManager          mgr;
	auto                     excl_runner = [&](const std::string &,
				     std::function<int(DualGpuEngine &, std::string *)> fn,
				     std::atomic<bool> *,
				     std::string *rerr) -> int {
		JsonValue snap = mgr.get_jobs_json();
		if (snap["latest"].is_object() && snap["latest"]["phase"].is_string())
			observed_phases.push_back(snap["latest"]["phase"].as_string());
		std::lock_guard<std::mutex> lk(eng_mu);
		return fn(eng, rerr);
	};
	auto gen_runner = [&](const GenerateRequest &req, std::string &text_out, std::string *rerr) -> int {
		std::lock_guard<std::mutex> lk(eng_mu);
		text_out.clear();
		RunStats st;
		return eng.generate(
		    req, st,
		    [&](int32_t, const std::string &piece) { text_out.append(piece); },
		    rerr);
	};
	mgr.bind(&eng, store, long_path_model, excl_runner, gen_runner);

	/* Finding 6: Reject mismatched model across plan & start entry points */
	JsonValue bad_plan;
	assert(mgr.plan_concept_learn("c1", "other-model", "", bad_plan, &err) == -EINVAL);
	assert(mgr.plan_lens_learn("other-model", "", "", 1u, 16u, bad_plan, &err) == -EINVAL);
	ConceptLearnRequest bad_creq;
	bad_creq.name  = "c1";
	bad_creq.model = "other-model";
	std::string bad_jid;
	assert(mgr.start_concept_learn(bad_creq, bad_jid, &err) == -EINVAL);
	LensLearnRequest bad_lreq;
	bad_lreq.model   = "other-model";
	bad_lreq.windows = 1u;
	assert(mgr.start_lens_learn(bad_lreq, bad_jid, &err) == -EINVAL);
	ConceptCalibrateRequest bad_cal;
	bad_cal.name  = "c1";
	bad_cal.model = "other-model";
	assert(mgr.start_concept_calibrate(bad_cal, bad_jid, &err) == -EINVAL);

	/* Finding 6: words/<name> collision in plan, start, and ScopeStore::save_concept_artifacts */
	{
		std::map<std::string, ScopeTensor> wvecs;
		ScopeTensor                        wt;
		wt.shape = {eng.config().d_model};
		wt.data.assign(eng.config().d_model, 0.5f);
		wvecs["layer_0"] = std::move(wt);
		assert(store->save_word_vectors(long_path_model, "collide_word", "hello", 1, 0u, 1u, wvecs, &err) == 0);

		JsonValue cplan;
		assert(mgr.plan_concept_learn("collide_word", long_path_model, "", cplan, &err) == 0);
		assert(cplan["taken"].is_string() && !cplan["taken"].as_string().empty());

		ConceptLearnRequest col_req;
		col_req.name        = "collide_word";
		col_req.model       = long_path_model;
		col_req.description = "desc";
		assert(mgr.start_concept_learn(col_req, bad_jid, &err) == -EEXIST);
		assert(store->save_concept_artifacts(long_path_model, "collide_word", wvecs, "{}", "", &err) == -EEXIST);
	}

	/* Findings 3, 4, 7: Long path model lens plan & learn with large window_tokens caps unique passes */
	const fs::path tiny_corpus = root / "tiny_corpus.txt";
	{
		std::ofstream ofs(tiny_corpus);
		ofs << "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi";
	}
	JsonValue lplan;
	assert(mgr.plan_lens_learn(long_path_model, tiny_corpus.string(), "", 10u, 64u, lplan, &err) == 0);
	const std::string slug_lens = lplan["lens"].as_string();
	assert(is_valid_steer_name(slug_lens));
	assert(slug_lens.size() <= 128u);
	assert(slug_lens[0] != '-' && slug_lens[0] != '.');
	assert(lplan["windows_estimate"].as_int() == 1);

	LensLearnRequest lreq;
	lreq.model         = long_path_model;
	lreq.source_path   = tiny_corpus.string();
	lreq.windows       = 10u; /* Larger than 1 train window * stride(2) = 2 unique passes */
	lreq.window_tokens = 64u;
	lreq.stride        = 2u;
	std::string ljid;
	assert(mgr.start_lens_learn(lreq, ljid, &err) == 0);
	mgr.wait_idle();
	JsonValue lsnap = mgr.get_jobs_json();
	assert(lsnap["latest"]["outcome"].as_string() == "done");
	assert(lsnap["latest"]["eta"].is_null());
	assert(lsnap["latest"]["result"]["lens"].as_string() == slug_lens);
	assert(lsnap["latest"]["result"]["windows"].as_int() == 2); /* capped at 1 train window * stride 2 */
	assert(!observed_phases.empty() && observed_phases.back() == "fitting");

	/* Finding 8: Fresh cancel before any window saved emits outcome="interrupted" and result=null */
	{
		std::atomic<bool> entered_cancel{false};
		auto              cancel_in_loop = [&](const std::string &,
					  std::function<int(DualGpuEngine &, std::string *)> fn,
					  std::atomic<bool> *cf,
					  std::string *rerr) -> int {
			entered_cancel.store(true, std::memory_order_release);
			while (!(cf && cf->load(std::memory_order_relaxed)))
				std::this_thread::sleep_for(std::chrono::milliseconds(5));
			/* Invoke fn after cancel_flag is set to test in-loop zero-saved-window cancel */
			return fn(eng, rerr);
		};
		ScopeJobManager mgr_c;
		mgr_c.bind(&eng, store, long_path_model, cancel_in_loop, gen_runner);
		LensLearnRequest creq_fresh;
		creq_fresh.model         = long_path_model;
		creq_fresh.source_path   = tiny_corpus.string();
		creq_fresh.windows       = 2u;
		creq_fresh.window_tokens = 64u;
		creq_fresh.fresh         = true;
		std::string cjid;
		assert(mgr_c.start_lens_learn(creq_fresh, cjid, &err) == 0);
		while (!entered_cancel.load(std::memory_order_acquire))
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
		bool cancelled = false;
		assert(mgr_c.cancel_job(cjid, cancelled, &err) == 0 && cancelled);
		mgr_c.wait_idle();
		JsonValue csnap = mgr_c.get_jobs_json();
		assert(csnap["latest"]["job"].as_string() == cjid);
		assert(csnap["latest"]["outcome"].as_string() == "interrupted");
		assert(csnap["latest"]["result"].is_null());
		assert(csnap["latest"]["eta"].is_null());
		mgr_c.unbind();
	}

	/* Finding 1: Concurrent wait_idle() + unbind() wait for worker exit before either returns */
	{
		std::atomic<bool> worker_started{false};
		std::atomic<bool> worker_exited{false};
		auto              delayed_excl = [&](const std::string &,
					std::function<int(DualGpuEngine &, std::string *)>,
					std::atomic<bool> *,
					std::string *rerr) -> int {
			worker_started.store(true, std::memory_order_release);
			std::this_thread::sleep_for(std::chrono::milliseconds(40));
			worker_exited.store(true, std::memory_order_release);
			if (rerr)
				*rerr = "cancelled";
			return -ECANCELED;
		};
		ScopeJobManager mgr_race;
		mgr_race.bind(&eng, store, long_path_model, delayed_excl, gen_runner);
		LensLearnRequest rreq;
		rreq.model         = long_path_model;
		rreq.source_path   = tiny_corpus.string();
		rreq.windows       = 1u;
		rreq.window_tokens = 64u;
		rreq.fresh         = true;
		std::string rjid;
		assert(mgr_race.start_lens_learn(rreq, rjid, &err) == 0);
		while (!worker_started.load(std::memory_order_acquire))
			std::this_thread::sleep_for(std::chrono::milliseconds(2));

		std::atomic<bool> waiter_saw_exit{false};
		std::atomic<bool> unbinder_saw_exit{false};
		std::thread       t_wait([&]() {
			mgr_race.wait_idle();
			waiter_saw_exit.store(worker_exited.load(std::memory_order_acquire), std::memory_order_release);
		});
		std::thread t_unbind([&]() {
			mgr_race.unbind();
			unbinder_saw_exit.store(worker_exited.load(std::memory_order_acquire), std::memory_order_release);
		});
		t_wait.join();
		t_unbind.join();
		assert(waiter_saw_exit.load(std::memory_order_acquire));
		assert(unbinder_saw_exit.load(std::memory_order_acquire));
		/* After unbind, starting a job must fail cleanly with -ENODEV */
		assert(mgr_race.start_lens_learn(rreq, bad_jid, &err) == -ENODEV);
	}

	mgr.unbind();
	store->close();
	eng.shutdown();
	fs::remove_all(root, ec);
	std::printf("[PASS] test_scope_jobs_review_regressions\n");
}

int main()
{
	test_gram_accumulator_exact_and_resume();
	test_harvest_hidden_and_project_multi_topology();
	test_scope_store_jobs_and_crash_recovery();
	test_job_manager_jlens_and_concept_lifecycle();
	test_scope_jobs_review_regressions();
	std::printf("test_scope_jobs: ALL TESTS PASSED\n");
	return 0;
}
