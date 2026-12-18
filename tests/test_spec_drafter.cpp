/*
 * Cinder: tests/test_spec_drafter.cpp
 *
 * Offline unit & ASan tests for SpecDrafter & SidecarDrafterHost seams:
 *   1. ComputeBackend::sidecar_drafter_host() returns nullptr by default and
 *      CpuRefBackend exposes a non-null SidecarDrafterHost.
 *   2. SidecarDrafterHost + SidecarSpecDrafter for DFlash2 and Eagle3 (tap arming,
 *      propose truncation, stochastic point-mass probs, constraint truncation,
 *      hybrid prompt-copy extension, error fallback preserving state, commit,
 *      rollback, reset).
 *   3. NgramSpecDrafter and PredictionCursorSpecDrafter (supports_batched() == true,
 *      truncation to max_drafts, ngram_miss, constraint truncation).
 *   4. MtpSpecDrafter and ExternalSpecDrafter (greedy propose, constrained logit
 *      masking + stochastic sampling, zero-draft KV maintenance, commit_slot0_round
 *      & External recurrent/KV rollback).
 *   5. resolve_adaptive_draft_k() integration.
 */

#include "backend.h"
#include "model_config.h"
#include "scheduler.h"
#include "spec_drafter.h"
#include "token_constraint.h"
#include "tokenizer.h"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace
{

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg));     \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

class NullBackend : public cinder::ComputeBackend
{
public:
	cinder::BackendKind kind() const override
	{
		return cinder::BackendKind::Cpu;
	}
	std::string device_name() const override
	{
		return "Null";
	}
	int load_model(const cinder::ModelStore &, const cinder::ModelConfig &, uint32_t, uint32_t,
	               bool, bool, const cinder::ExpertSlice &) override
	{
		return 0;
	}
	int alloc_state_paged(const cinder::KvPoolConfig &) override
	{
		return 0;
	}
	void reset_state() override {}
	int snapshot_recurrent_state() override
	{
		return 0;
	}
	int rollback_recurrent_state() override
	{
		return 0;
	}
	int embed_tokens(const int32_t *, uint32_t) override
	{
		return 0;
	}
	int run_layer_range_slot(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) override
	{
		return 0;
	}
	int final_norm_and_lm_head(uint32_t, bool, float *) override
	{
		return 0;
	}
	int sync() override
	{
		return 0;
	}
	int write_hidden_to_shared(macrdna_metal_buf_t *, size_t, uint32_t, bool) override
	{
		return 0;
	}
	int read_hidden_from_shared(macrdna_metal_buf_t *, size_t, uint32_t, bool) override
	{
		return 0;
	}
	size_t layer_state_bytes(uint32_t, uint32_t) const override
	{
		return 0;
	}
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
};

class MockTargetBackend final : public NullBackend
{
public:
	int set_hidden_tap_layers(const std::vector<uint32_t> &layer_ids) override
	{
		last_tap_layers = layer_ids;
		if (fail_set_taps_rc != 0 && !layer_ids.empty())
			return fail_set_taps_rc;
		return 0;
	}

	int export_mtp_hidden(macrdna_metal_buf_t *, size_t, uint32_t n_tokens, bool) override
	{
		exported_mtp_tokens = n_tokens;
		return 0;
	}

	std::vector<uint32_t> last_tap_layers;
	int fail_set_taps_rc = 0;
	uint32_t exported_mtp_tokens = 0u;
};

class MockDraftBackend final : public NullBackend
{
public:
	uint32_t vocab_size = 16u;
	std::vector<int32_t> scripted_tokens;
	size_t step_idx = 0u;
	uint32_t mtp_calls = 0u;
	uint32_t last_mtp_pos = 0u;
	uint32_t last_mtp_tokens = 0u;
	bool rec_snapshotted = false;
	uint32_t rec_committed_slot = 999u;
	bool rec_rolled_back = false;
	uint32_t truncated_keep_blks = 999u;
	std::vector<int32_t> replayed_tokens;
	std::vector<size_t> mtp_h_offsets;
	uint32_t layer_calls = 0u;
	uint32_t last_layer_pos = 0u;
	uint32_t last_layer_n_tokens = 0u;

	int run_mtp_step(const int32_t *, uint32_t pos, uint32_t n_tokens, macrdna_metal_buf_t *,
	                 size_t h_offset, bool, float *logits_out) override
	{
		mtp_calls++;
		last_mtp_pos = pos;
		last_mtp_tokens = n_tokens;
		mtp_h_offsets.push_back(h_offset);
		if (logits_out) {
			std::fill(logits_out,
			          logits_out + static_cast<size_t>(n_tokens) * vocab_size, -10.0f);
			for (uint32_t r = 0u; r < n_tokens; r++) {
				const int32_t tok = (step_idx < scripted_tokens.size())
				                            ? scripted_tokens[step_idx++]
				                            : 1;
				logits_out[static_cast<size_t>(r) * vocab_size +
				           static_cast<size_t>(tok)] = 10.0f;
			}
		}
		return 0;
	}

	int embed_tokens(const int32_t *token_ids, uint32_t n_tokens) override
	{
		replayed_tokens.assign(token_ids, token_ids + n_tokens);
		return 0;
	}

	int run_layer_range_slot(uint32_t, uint32_t, uint32_t, uint32_t pos,
	                         uint32_t n_tokens) override
	{
		layer_calls++;
		last_layer_pos = pos;
		last_layer_n_tokens = n_tokens;
		return 0;
	}

	int final_norm_and_lm_head(uint32_t n_tokens, bool, float *logits_out) override
	{
		if (logits_out && n_tokens > 0u) {
			std::fill(logits_out, logits_out + vocab_size, -10.0f);
			const int32_t tok = (step_idx < scripted_tokens.size())
			                            ? scripted_tokens[step_idx++]
			                            : 2;
			logits_out[static_cast<size_t>(tok)] = 10.0f;
		}
		return 0;
	}

	int snapshot_recurrent_state() override
	{
		rec_snapshotted = true;
		return 0;
	}
	int commit_recurrent_slot(uint32_t slot) override
	{
		rec_committed_slot = slot;
		return 0;
	}
	int rollback_recurrent_state() override
	{
		rec_rolled_back = true;
		return 0;
	}
	void truncate_slot_kv_blocks(uint32_t, uint32_t keep_blocks) override
	{
		truncated_keep_blks = keep_blocks;
	}
};

class MockSidecarHost final : public cinder::SidecarDrafterHost
{
public:
	explicit MockSidecarHost(cinder::SidecarDrafterKind kind) : kind_(kind) {}

	int load(cinder::SidecarDrafterKind kind, const std::string &, std::string *) override
	{
		kind_ = kind;
		loaded_ = true;
		return 0;
	}
	bool has_loaded(cinder::SidecarDrafterKind kind) const override
	{
		return loaded_ && kind_ == kind;
	}
	uint32_t max_draft_tokens() const override
	{
		return (loaded_ && kind_ == cinder::SidecarDrafterKind::DFlash2)
		               ? (block_size_ - 1u)
		               : 0u;
	}
	uint32_t block_size() const override
	{
		return (loaded_ && kind_ == cinder::SidecarDrafterKind::DFlash2) ? block_size_ : 0u;
	}
	int propose(int32_t anchor_token, uint32_t pos, uint32_t max_drafts,
	            cinder::SidecarDraftResult &out, bool want_logits, std::string *err) override
	{
		(void)anchor_token;
		(void)pos;
		(void)want_logits;
		out.tokens.clear();
		out.logits.clear();
		if (fail_propose_rc != 0) {
			if (err)
				*err = "mock propose error";
			return fail_propose_rc;
		}
		const size_t n = std::min<size_t>(max_drafts, scripted_drafts.size());
		out.tokens.assign(scripted_drafts.begin(),
		                  scripted_drafts.begin() + static_cast<ptrdiff_t>(n));
		return 0;
	}
	int commit_taps(const int32_t *accepted_tokens, uint32_t n_accepted) override
	{
		if (fail_commit_rc != 0)
			return fail_commit_rc;
		last_committed_count = n_accepted;
		last_committed_tokens.clear();
		if (accepted_tokens && n_accepted > 0u)
			last_committed_tokens.assign(accepted_tokens, accepted_tokens + n_accepted);
		return 0;
	}
	int rollback_kv(size_t new_kv_len, std::string *) override
	{
		kv_len = new_kv_len;
		return 0;
	}
	int reset_state() override
	{
		if (fail_reset_rc != 0)
			return fail_reset_rc;
		kv_len = 0u;
		reset_calls++;
		return 0;
	}

	cinder::SidecarDrafterKind kind_;
	bool loaded_ = true;
	uint32_t block_size_ = 8u;
	std::vector<int32_t> scripted_drafts = {3, 4, 5, 6, 7};
	int fail_propose_rc = 0;
	int fail_commit_rc = 0;
	int fail_reset_rc = 0;
	size_t kv_len = 4u;
	uint32_t reset_calls = 0u;
	uint32_t last_committed_count = 0u;
	std::vector<int32_t> last_committed_tokens;
};

class RejectTokenConstraint final : public cinder::TokenConstraint
{
public:
	explicit RejectTokenConstraint(int32_t bad_tok) : bad_tok_(bad_tok) {}

	void mask_logits(float *logits, uint32_t vocab_size) override
	{
		if (bad_tok_ >= 0 && static_cast<uint32_t>(bad_tok_) < vocab_size)
			logits[bad_tok_] = -std::numeric_limits<float>::infinity();
	}
	bool accept_token(int32_t token_id) override
	{
		accepted_log.push_back(token_id);
		return token_id != bad_tok_;
	}
	void save_checkpoint() override
	{
		saved_len_ = accepted_log.size();
	}
	void restore_checkpoint() override
	{
		accepted_log.resize(saved_len_);
	}

	int32_t bad_tok_;
	std::vector<int32_t> accepted_log;
	size_t saved_len_ = 0u;
};

void test_backend_defaults_and_cpu_host()
{
	NullBackend null_be;
	CHECK(null_be.sidecar_drafter_host() == nullptr,
	      "ComputeBackend::sidecar_drafter_host() returns nullptr by default");
	CHECK(null_be.set_hidden_tap_layers({0u}) == -ENOTSUP,
	      "ComputeBackend::set_hidden_tap_layers() returns -ENOTSUP by default");

	auto cpu_be = cinder::create_cpu_backend();
	CHECK(cpu_be != nullptr && cpu_be->sidecar_drafter_host() != nullptr,
	      "CpuRefBackend exposes non-null SidecarDrafterHost");
	CHECK(!cpu_be->sidecar_drafter_host()->has_loaded(cinder::SidecarDrafterKind::DFlash2) &&
	              !cpu_be->sidecar_drafter_host()->has_loaded(
			      cinder::SidecarDrafterKind::Eagle3),
	      "CpuRefBackend SidecarDrafterHost initially has no loaded drafter");
}

void test_sidecar_spec_drafter_dflash2_and_eagle3()
{
	for (cinder::SidecarDrafterKind sk :
	     {cinder::SidecarDrafterKind::DFlash2, cinder::SidecarDrafterKind::Eagle3}) {
		MockTargetBackend target;
		MockSidecarHost host(sk);
		auto drafter = cinder::make_sidecar_spec_drafter(host, sk, &target);
		CHECK(!drafter->supports_batched(), "sidecar does not support batched");
		CHECK(drafter->supports_hybrid_copy(), "sidecar supports hybrid copy");
		CHECK(drafter->fallback_to_plain_on_propose_error(),
		      "sidecar falls back to plain on propose error");
		CHECK(drafter->uses_target_taps(), "sidecar uses target taps");
		CHECK(drafter->mode() == (sk == cinder::SidecarDrafterKind::DFlash2
		                                  ? cinder::DraftMode::DFlash2
		                                  : cinder::DraftMode::Eagle3),
		      "sidecar mode matches");

		/* Arming taps sets layers and resets host; failure clears target taps. */
		host.fail_reset_rc = -EIO;
		CHECK(drafter->arm_slot0_taps(target, {0u, 2u}) == -EIO,
		      "arm_slot0_taps propagates host reset error");
		CHECK(target.last_tap_layers.empty(),
		      "failed arm_slot0_taps clears target tap layers");
		host.fail_reset_rc = 0;

		CHECK(drafter->arm_slot0_taps(target, {0u, 2u}) == 0, "arm_slot0_taps succeeds");
		CHECK(target.last_tap_layers == std::vector<uint32_t>({0u, 2u}),
		      "arm_slot0_taps sets target tap layers");

		/* Propose round: constraint truncation + stochastic point-mass probs. */
		RejectTokenConstraint constraint(5);
		cinder::EngineOptions eff{};
		eff.temperature = 0.8f;
		std::mt19937_64 rng(42u);

		cinder::SpecProposeContext pctx{};
		pctx.anchor_token = 2;
		pctx.pos = 10u;
		pctx.max_drafts = 4u;
		pctx.vocab_size = 16u;
		pctx.stochastic = true;
		pctx.eff_opts = &eff;
		pctx.rng = &rng;
		pctx.constraint = &constraint;

		cinder::SpecProposeOutcome pout{};
		constraint.save_checkpoint();
		CHECK(drafter->propose_slot0_round(pctx, pout) == 0,
		      "propose_slot0_round succeeds");
		CHECK(pout.tokens == std::vector<int32_t>({3, 4, 5}),
		      "constraint stops at rejected token 5");
		CHECK(pout.draft_probs.size() == 3u && pout.draft_probs[1][4] == 1.0f &&
		              pout.draft_probs[2][5] == 1.0f,
		      "stochastic point-mass draft_probs populated");
		constraint.restore_checkpoint();

		/* Greedy round with hybrid prompt-copy extension. */
		cinder::PromptCopyMatcher matcher;
		const std::vector<int32_t> hist = {10, 11, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13};
		matcher.append_tokens(hist.data(), hist.size());
		cinder::HybridDraftConfig hcfg{};
		hcfg.enable_prompt_copy = true;
		hcfg.min_match_tokens = 2u;
		hcfg.copy_agree_tokens = 1u;
		hcfg.max_verify_window = 16u;
		hcfg.max_spec_concurrency = 4u;

		cinder::SpecProposeContext hctx{};
		hctx.anchor_token = 2;
		hctx.pos = 12u;
		hctx.max_drafts = 3u;
		hctx.vocab_size = 16u;
		hctx.copy_matcher = &matcher;
		hctx.hybrid_cfg = &hcfg;
		hctx.hybrid_copy_allowed = true;
		hctx.hybrid_max_k = 10u;
		hctx.active_slots = 1u;

		cinder::SpecProposeOutcome hout{};
		CHECK(drafter->propose_slot0_round(hctx, hout) == 0, "hybrid propose succeeds");
		CHECK(hout.tokens.size() > 3u && hout.tokens[0] == 3 && hout.tokens.back() == 13,
		      "hybrid prompt-copy extends sidecar drafts");

		/* Error fallback leaves host state untouched. */
		host.kv_len = 7u;
		host.fail_propose_rc = -ERANGE;
		cinder::SpecProposeOutcome err_out{};
		std::string err;
		CHECK(drafter->propose_slot0_round(pctx, err_out, &err) == -ERANGE &&
		              err_out.tokens.empty() && host.kv_len == 7u,
		      "failed propose leaves host state untouched");
		host.fail_propose_rc = 0;

		/* Commit, commit failure flag, rollback, disarm. */
		const int32_t vtoks[] = {2, 3, 4};
		cinder::SpecCommitContext cctx{};
		cctx.verify_tokens = vtoks;
		cctx.K = 2u;
		cctx.commit_idx = 1u;
		cctx.taps_armed = true;
		cinder::SpecCommitOutcome cout{};
		CHECK(drafter->commit_slot0_round(cctx, cout) == 0 && !cout.tap_commit_failed,
		      "commit_slot0_round succeeds");
		CHECK(host.last_committed_count == 2u &&
		              host.last_committed_tokens == std::vector<int32_t>({2, 3}),
		      "commit_slot0_round promotes commit_idx + 1 tokens");

		host.fail_commit_rc = -EINVAL;
		CHECK(drafter->commit_slot0_round(cctx, cout) == 0 && cout.tap_commit_failed &&
		              cout.tap_commit_rc == -EINVAL,
		      "commit failure surfaces tap_commit_failed flag");
		host.fail_commit_rc = 0;

		CHECK(drafter->rollback_slot0(3u) == 0 && host.kv_len == 3u,
		      "rollback_slot0 forwards to host");
		CHECK(drafter->disarm_slot0_taps(target) == 0 && target.last_tap_layers.empty() &&
		              host.kv_len == 0u,
		      "disarm_slot0_taps clears target taps and resets host");
	}
}

void test_ngram_and_prediction_cursor_drafters()
{
	cinder::PromptCopyMatcher matcher;
	const std::vector<int32_t> hist = {1, 2, 3, 4, 5, 6, 7, 1, 2, 3};
	matcher.append_tokens(hist.data(), hist.size());

	auto ng = cinder::make_ngram_spec_drafter(&matcher, 3u);
	CHECK(ng->supports_batched(), "Ngram supports batched");
	CHECK(!ng->supports_hybrid_copy(), "Ngram does not re-apply hybrid copy");
	CHECK(ng->kind() == cinder::SpecDrafterKind::Ngram, "Ngram kind");

	std::vector<int32_t> out;
	CHECK(ng->propose_slot0(3, 10u, 2u, out) == 0, "Ngram propose succeeds");
	CHECK(out == std::vector<int32_t>({4, 5}), "Ngram truncates proposal to max_drafts");

	cinder::PromptCopyMatcher empty_matcher;
	cinder::SpecProposeContext miss_ctx{};
	miss_ctx.max_drafts = 4u;
	miss_ctx.vocab_size = 16u;
	miss_ctx.copy_matcher = &empty_matcher;
	miss_ctx.ngram_min_match = 3u;
	cinder::SpecProposeOutcome miss_out{};
	CHECK(ng->propose_slot0_round(miss_ctx, miss_out) == 0 && miss_out.ngram_miss &&
	              !miss_out.counts_draft_time && miss_out.tokens.empty(),
	      "Ngram miss flags ngram_miss and counts_draft_time == false");

	cinder::PredictionCursor cursor;
	cursor.init({8, 9, 10, 11}, -1);
	auto pc = cinder::make_prediction_cursor_spec_drafter(&cursor);
	CHECK(pc->supports_batched(), "PredictionCursor supports batched");
	CHECK(pc->kind() == cinder::SpecDrafterKind::PredictionCursor, "PredictionCursor kind");
	CHECK(pc->propose_slot0(0, 0u, 2u, out) == 0, "PredictionCursor propose succeeds");
	CHECK(out == std::vector<int32_t>({8, 9}),
	      "PredictionCursor truncates proposal to max_drafts");
}

void test_mtp_external_and_adaptive()
{
	MockTargetBackend primary;
	MockDraftBackend draft;
	draft.scripted_tokens = {4, 5, 6};

	auto mtp = cinder::make_mtp_spec_drafter(&primary, &draft, nullptr, 32u, 16u, false);
	CHECK(mtp->kind() == cinder::SpecDrafterKind::Mtp, "Mtp kind");
	CHECK(!mtp->supports_batched(), "Mtp is solo");
	CHECK(mtp->supports_hybrid_copy(), "Mtp supports hybrid copy");

	cinder::EngineOptions eff{};
	eff.temperature = 0.0f;
	std::mt19937_64 rng(7u);
	std::vector<float> scratch;
	cinder::SpecProposeContext mctx{};
	mctx.anchor_token = 1;
	mctx.pos = 4u;
	mctx.max_drafts = 3u;
	mctx.vocab_size = 16u;
	mctx.eff_opts = &eff;
	mctx.rng = &rng;
	mctx.scratch_logits = &scratch;
	cinder::SpecProposeOutcome mout{};
	CHECK(mtp->propose_slot0_round(mctx, mout) == 0 &&
	              mout.tokens == std::vector<int32_t>({4, 5, 6}),
	      "Mtp propose_slot0_round matches scripted logits");

	mctx.max_drafts = 0u;
	mctx.mtp_has_prev_h = true;
	mctx.cur_mtp_h_offset = 64u;
	const uint32_t before_calls = draft.mtp_calls;
	CHECK(mtp->maintain_on_zero_draft(mctx) == 0 && draft.mtp_calls == before_calls + 1u &&
	              draft.last_mtp_pos == 3u && draft.last_mtp_tokens == 1u,
	      "Mtp zero-draft maintenance advances KV at pos - 1");

	const int32_t vtoks[] = {1, 4, 5};
	cinder::SpecCommitContext mcctx{};
	mcctx.verify_tokens = vtoks;
	mcctx.K = 2u;
	mcctx.commit_idx = 1u;
	mcctx.slot_pos = 4u;
	cinder::SpecCommitOutcome mcout{};
	CHECK(mtp->commit_slot0_round(mcctx, mcout) == 0 && primary.exported_mtp_tokens == 3u &&
	              mcout.next_mtp_has_prev_h &&
	              mcout.next_mtp_h_offset == 32u * sizeof(uint16_t) &&
	              mcout.handoff_count == 1u,
	      "Mtp commit_slot0_round exports hidden and updates boundary offset");

	/* MtpSpecDrafter propose_slot0 -> commit_slot0 -> next propose_slot0 propagation. */
	CHECK(mtp->reset_slot0() == 0, "Mtp reset_slot0 resets offset tracking");
	draft.scripted_tokens = {3, 4, 5, 6, 7, 8, 9, 10};
	draft.step_idx = 0u;
	draft.mtp_h_offsets.clear();
	std::vector<int32_t> mtp_solo_out;
	CHECK(mtp->propose_slot0(1, 4u, 3u, mtp_solo_out) == 0 &&
	              mtp_solo_out == std::vector<int32_t>({3, 4, 5}),
	      "Mtp solo propose_slot0 generates K=3 greedy drafts");
	CHECK(draft.mtp_h_offsets == std::vector<size_t>({0u, 0u, 0u}),
	      "Mtp propose_slot0 uses h_offset=0 initially");

	/* Partial acceptance: accepted_len=1 (< K+1=4), so K=3 exports K+1=4 hidden rows, h_offset=0. */
	const int32_t mtp_partial1[] = {1, 9};
	primary.exported_mtp_tokens = 0u;
	CHECK(mtp->commit_slot0(mtp_partial1, 1u, 5u) == 0 && primary.exported_mtp_tokens == 4u,
	      "Mtp partial commit_slot0 exports K+1 hidden rows even when accepted_len=1");

	/* Partial multi-token acceptance: propose K=3, accept accepted_len=2 (< K+1), check h_offset propagation. */
	CHECK(mtp->propose_slot0(9, 5u, 3u, mtp_solo_out) == 0 && mtp_solo_out.size() == 3u,
	      "Mtp propose_slot0 after partial accept");
	const int32_t mtp_multi2[] = {9, 6, 11};
	primary.exported_mtp_tokens = 0u;
	const uint32_t calls_before_refresh = draft.mtp_calls;
	CHECK(mtp->commit_slot0(mtp_multi2, 2u, 7u) == 0 && primary.exported_mtp_tokens == 4u &&
	              draft.mtp_calls == calls_before_refresh + 1u && draft.last_mtp_pos == 5u &&
	              draft.last_mtp_tokens == 1u,
	      "Mtp multi-token commit_slot0 exports K+1 rows and refreshes KV");

	draft.mtp_h_offsets.clear();
	CHECK(mtp->propose_slot0(11, 7u, 2u, mtp_solo_out) == 0 && mtp_solo_out.size() == 2u,
	      "Mtp next propose_slot0 after multi-token commit_slot0");
	CHECK(draft.mtp_h_offsets == std::vector<size_t>({1u * 32u * sizeof(uint16_t), 0u}),
	      "Mtp next propose_slot0 propagates last_mtp_h_offset_ on i==0 only");

	CHECK(mtp->reset_slot0() == 0, "Mtp reset_slot0 clears saved h_offset");
	draft.mtp_h_offsets.clear();
	CHECK(mtp->propose_slot0(11, 7u, 1u, mtp_solo_out) == 0 &&
	              draft.mtp_h_offsets == std::vector<size_t>({0u}),
	      "Mtp propose_slot0 after reset_slot0 restarts at h_offset=0");

	cinder::ModelConfig dcfg{};
	dcfg.n_layers = 2u;
	dcfg.vocab_size = 16u;
	auto ext = cinder::make_external_spec_drafter(&draft, &dcfg);
	CHECK(ext->kind() == cinder::SpecDrafterKind::External && ext->owns_secondary_kv_blocks(),
	      "External owns secondary KV blocks");
	CHECK(ext->max_round_drafts(10000u) < 10000u && ext->max_round_drafts(100u) == 100u,
	      "External caps max_round_drafts to shared page capacity");
	CHECK(ext->prepare_round_state(false, true) == 0 && draft.rec_snapshotted,
	      "External prepare_round_state snapshots recurrent state");
	ext->truncate_kv_on_reject(5u);
	CHECK(draft.truncated_keep_blks == 5u, "External truncate_kv_on_reject forwards");

	/* Pure-attention External propose_slot0 -> all-accepted commit_slot0 advances pos + K. */
	draft.scripted_tokens = {2, 3, 4};
	draft.step_idx = 0u;
	draft.rec_snapshotted = false;
	draft.rec_rolled_back = false;
	draft.replayed_tokens.clear();
	draft.layer_calls = 0u;
	std::vector<int32_t> ext_out;
	CHECK(ext->propose_slot0(1, 10u, 3u, ext_out) == 0 &&
	              ext_out == std::vector<int32_t>({2, 3, 4}) && !draft.rec_snapshotted &&
	              draft.layer_calls == 3u,
	      "Pure-attention External propose_slot0 generates K=3 drafts without recurrent "
	      "snapshot");
	const int32_t ext_all_acc[] = {2, 3, 4, 9};
	draft.replayed_tokens.clear();
	CHECK(ext->commit_slot0(ext_all_acc, 4u, 14u) == 0 && !draft.rec_rolled_back &&
	              draft.replayed_tokens == std::vector<int32_t>({9}) &&
	              draft.last_layer_pos == 13u && draft.last_layer_n_tokens == 1u,
	      "Pure-attention External all-accepted commit_slot0 forwards final token at pos + K");

	/* Recurrent External propose_slot0 -> partial commit_slot0 snapshots and rolls back cleanly. */
	cinder::ModelConfig rec_cfg{};
	rec_cfg.n_layers = 2u;
	rec_cfg.vocab_size = 16u;
	rec_cfg.layer_kinds = {cinder::LayerKind::LinearAttention,
	                       cinder::LayerKind::FullAttention};
	auto ext_rec = cinder::make_external_spec_drafter(&draft, &rec_cfg);
	draft.scripted_tokens = {5, 6, 7};
	draft.step_idx = 0u;
	draft.rec_snapshotted = false;
	draft.rec_rolled_back = false;
	draft.replayed_tokens.clear();
	CHECK(ext_rec->propose_slot0(1, 20u, 3u, ext_out) == 0 && draft.rec_snapshotted &&
	              ext_out == std::vector<int32_t>({5, 6, 7}),
	      "Recurrent External propose_slot0 snapshots pre-draft recurrent state");
	const int32_t ext_partial[] = {5, 12};
	CHECK(ext_rec->commit_slot0(ext_partial, 2u, 22u) == 0 && draft.rec_rolled_back &&
	              draft.replayed_tokens == std::vector<int32_t>({5, 12}) &&
	              draft.last_layer_pos == 20u && draft.last_layer_n_tokens == 2u,
	      "Recurrent External partial commit_slot0 rolls back and replays accepted_len tokens");

	/* Adaptive draft depth resolution. */
	cinder::EngineOptions aopts{};
	aopts.adaptive_draft.enabled = true;
	aopts.adaptive_draft.max_k = 4u;
	aopts.hybrid_draft.max_spec_concurrency = 2u;
	cinder::AdaptiveDraftController ctrl(aopts.adaptive_draft);
	ctrl.reset(4u);
	bool backed_off = false;
	CHECK(cinder::resolve_adaptive_draft_k(aopts, ctrl, 8u, 1u, backed_off) == 4u &&
	              !backed_off,
	      "adaptive k clamps to controller k when active < concurrency");
	CHECK(cinder::resolve_adaptive_draft_k(aopts, ctrl, 8u, 2u, backed_off) == 0u && backed_off,
	      "adaptive k backs off to 0 at concurrency cutoff");
}

} /* namespace */

int main()
{
	test_backend_defaults_and_cpu_host();
	test_sidecar_spec_drafter_dflash2_and_eagle3();
	test_ngram_and_prediction_cursor_drafters();
	test_mtp_external_and_adaptive();

	if (g_failures == 0) {
		std::printf("[PASS] test_spec_drafter\n");
		return 0;
	}
	std::fprintf(stderr, "[FAIL] test_spec_drafter: %d failure(s)\n", g_failures);
	return 1;
}
