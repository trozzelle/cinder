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

#include "backend/common/backend.h"
#include "core/model_config.h"
#include "runtime/scheduler/scheduler.h"
#include "runtime/spec/spec_drafter.h"
#include "text/token_constraint.h"
#include "text/tokenizer.h"
#include "formats/weight_materializer.h"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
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
	uint32_t bind_calls = 0u;
	bool rec_snapshotted = false;
	uint32_t rec_committed_slot = 999u;
	std::vector<uint32_t> rec_committed_slots;
	bool rec_rolled_back = false;
	uint32_t truncated_keep_blks = 999u;
	std::vector<int32_t> replayed_tokens;
	std::vector<int32_t> ple_tokens;
	uint32_t last_ple_pos = 0u;
	std::vector<size_t> mtp_h_offsets;
	uint32_t layer_calls = 0u;
	uint32_t last_layer_pos = 0u;
	uint32_t last_layer_n_tokens = 0u;
	int fail_bind_rc = 0;
	int fail_rollback_rc = 0;
	int fail_ple_rc = 0;
	int fail_embed_rc = 0;
	int fail_layer_rc = 0;
	int fail_sync_rc = 0;
	int fail_commit_slot_rc = 0;

	int bind_thread() override
	{
		bind_calls++;
		return fail_bind_rc;
	}

	int sync() override
	{
		return fail_sync_rc;
	}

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

	int set_ple_tokens_slot(uint32_t, const int32_t *token_ids, uint32_t pos,
	                        uint32_t n_tokens) override
	{
		if (fail_ple_rc != 0)
			return fail_ple_rc;
		last_ple_pos = pos;
		if (token_ids && n_tokens > 0u)
			ple_tokens.assign(token_ids, token_ids + n_tokens);
		else
			ple_tokens.clear();
		return 0;
	}

	int embed_tokens(const int32_t *token_ids, uint32_t n_tokens) override
	{
		if (fail_embed_rc != 0)
			return fail_embed_rc;
		replayed_tokens.assign(token_ids, token_ids + n_tokens);
		return 0;
	}

	int run_layer_range_slot(uint32_t, uint32_t, uint32_t, uint32_t pos,
	                         uint32_t n_tokens) override
	{
		if (fail_layer_rc != 0)
			return fail_layer_rc;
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
		if (fail_commit_slot_rc != 0)
			return fail_commit_slot_rc;
		rec_committed_slot = slot;
		rec_committed_slots.push_back(slot);
		return 0;
	}
	int rollback_recurrent_state() override
	{
		if (fail_rollback_rc != 0)
			return fail_rollback_rc;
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

		/* Zero-draft round is a no-op with counts_draft_time == false. */
		cinder::SpecProposeContext zctx{};
		zctx.max_drafts = 0u;
		cinder::SpecProposeOutcome zout{};
		CHECK(drafter->propose_slot0_round(zctx, zout) == 0 && !zout.counts_draft_time &&
		              zout.tokens.empty(),
		      "sidecar zero-draft propose_slot0_round does not count draft time");

		/* Greedy round truncates scripted_drafts to max_drafts. */
		cinder::SpecProposeContext gctx{};
		gctx.anchor_token = 2;
		gctx.pos = 10u;
		gctx.max_drafts = 2u;
		gctx.vocab_size = 16u;
		cinder::SpecProposeOutcome gout{};
		CHECK(drafter->propose_slot0_round(gctx, gout) == 0 && gout.counts_draft_time &&
		              gout.tokens == std::vector<int32_t>({3, 4}),
		      "sidecar propose_slot0_round truncates to max_drafts");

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

		/* Disarmed or done rounds skip commit_taps cleanly. */
		host.last_committed_count = 0u;
		cctx.done = true;
		CHECK(drafter->commit_slot0_round(cctx, cout) == 0 &&
		              host.last_committed_count == 0u && !cout.tap_commit_failed,
		      "commit_slot0_round skips tap commit when done");
		cctx.done = false;
		cctx.taps_armed = false;
		CHECK(drafter->commit_slot0_round(cctx, cout) == 0 &&
		              host.last_committed_count == 0u && !cout.tap_commit_failed,
		      "commit_slot0_round skips tap commit when taps are not armed");
		cctx.taps_armed = true;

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

	cinder::SpecProposeContext ng_ctx{};
	ng_ctx.anchor_token = 3;
	ng_ctx.pos = 10u;
	ng_ctx.max_drafts = 2u;
	ng_ctx.vocab_size = 16u;
	cinder::SpecProposeOutcome ng_out{};
	CHECK(ng->propose_slot0_round(ng_ctx, ng_out) == 0, "Ngram propose_slot0_round succeeds");
	CHECK(ng_out.tokens == std::vector<int32_t>({4, 5}),
	      "Ngram truncates proposal to max_drafts");
	cinder::SpecCommitContext ng_cctx{};
	cinder::SpecCommitOutcome ng_cout{};
	CHECK(ng->commit_slot0_round(ng_cctx, ng_cout) == 0 && !ng_cout.tap_commit_failed,
	      "Ngram commit_slot0_round is a clean no-op");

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
	cinder::SpecProposeContext pc_ctx{};
	pc_ctx.max_drafts = 2u;
	pc_ctx.vocab_size = 16u;
	cinder::SpecProposeOutcome pc_out{};
	CHECK(pc->propose_slot0_round(pc_ctx, pc_out) == 0,
	      "PredictionCursor propose_slot0_round succeeds");
	CHECK(pc_out.tokens == std::vector<int32_t>({8, 9}),
	      "PredictionCursor truncates proposal to max_drafts");
	CHECK(pc->commit_slot0_round(ng_cctx, ng_cout) == 0 && !ng_cout.tap_commit_failed,
	      "PredictionCursor commit_slot0_round is a clean no-op");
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

	/* MtpSpecDrafter propose_slot0_round -> commit_slot0_round -> next propose_slot0_round propagation. */
	CHECK(mtp->reset_slot0() == 0, "Mtp reset_slot0 succeeds");
	draft.scripted_tokens = {3, 4, 5, 6, 7, 8, 9, 10};
	draft.step_idx = 0u;
	draft.mtp_h_offsets.clear();
	mctx.anchor_token = 1;
	mctx.pos = 4u;
	mctx.max_drafts = 3u;
	mctx.cur_mtp_h_offset = 0u;
	mctx.mtp_has_prev_h = false;
	CHECK(mtp->propose_slot0_round(mctx, mout) == 0 &&
	              mout.tokens == std::vector<int32_t>({3, 4, 5}),
	      "Mtp solo propose_slot0_round generates K=3 greedy drafts");
	CHECK(draft.mtp_h_offsets == std::vector<size_t>({0u, 0u, 0u}),
	      "Mtp propose_slot0_round uses cur_mtp_h_offset=0 initially");

	/* Partial acceptance: commit_idx=0 (< K=3), so K=3 exports K+1=4 hidden rows, h_offset=0. */
	const int32_t mtp_partial1[] = {1, 9};
	primary.exported_mtp_tokens = 0u;
	mcctx.verify_tokens = mtp_partial1;
	mcctx.K = 3u;
	mcctx.commit_idx = 0u;
	mcctx.slot_pos = 4u;
	CHECK(mtp->commit_slot0_round(mcctx, mcout) == 0 && primary.exported_mtp_tokens == 4u &&
	              mcout.next_mtp_has_prev_h && mcout.next_mtp_h_offset == 0u,
	      "Mtp partial commit_slot0_round exports K+1 hidden rows even when commit_idx=0");

	/* Partial multi-token acceptance: propose K=3, accept commit_idx=1 (< K), check h_offset propagation. */
	mctx.anchor_token = 9;
	mctx.pos = 5u;
	mctx.max_drafts = 3u;
	mctx.cur_mtp_h_offset = mcout.next_mtp_h_offset;
	mctx.mtp_has_prev_h = mcout.next_mtp_has_prev_h;
	CHECK(mtp->propose_slot0_round(mctx, mout) == 0 && mout.tokens.size() == 3u,
	      "Mtp propose_slot0_round after partial accept");
	const int32_t mtp_multi2[] = {9, 6, 11};
	primary.exported_mtp_tokens = 0u;
	const uint32_t calls_before_refresh = draft.mtp_calls;
	mcctx.verify_tokens = mtp_multi2;
	mcctx.K = 3u;
	mcctx.commit_idx = 1u;
	mcctx.slot_pos = 5u;
	CHECK(mtp->commit_slot0_round(mcctx, mcout) == 0 && primary.exported_mtp_tokens == 4u &&
	              draft.mtp_calls == calls_before_refresh + 1u && draft.last_mtp_pos == 5u &&
	              draft.last_mtp_tokens == 1u && mcout.next_mtp_has_prev_h &&
	              mcout.next_mtp_h_offset == 1u * 32u * sizeof(uint16_t),
	      "Mtp multi-token commit_slot0_round exports K+1 rows and refreshes KV");

	draft.mtp_h_offsets.clear();
	mctx.anchor_token = 11;
	mctx.pos = 7u;
	mctx.max_drafts = 2u;
	mctx.cur_mtp_h_offset = mcout.next_mtp_h_offset;
	mctx.mtp_has_prev_h = mcout.next_mtp_has_prev_h;
	CHECK(mtp->propose_slot0_round(mctx, mout) == 0 && mout.tokens.size() == 2u,
	      "Mtp next propose_slot0_round after multi-token commit_slot0_round");
	CHECK(draft.mtp_h_offsets == std::vector<size_t>({1u * 32u * sizeof(uint16_t), 0u}),
	      "Mtp next propose_slot0_round propagates cur_mtp_h_offset on i==0 only");

	CHECK(mtp->reset_slot0() == 0, "Mtp reset_slot0 succeeds");
	draft.mtp_h_offsets.clear();
	mctx.max_drafts = 1u;
	mctx.cur_mtp_h_offset = 0u;
	mctx.mtp_has_prev_h = false;
	CHECK(mtp->propose_slot0_round(mctx, mout) == 0 &&
	              draft.mtp_h_offsets == std::vector<size_t>({0u}),
	      "Mtp propose_slot0_round after reset restarts at h_offset=0");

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

	/* Pure-attention External propose_slot0_round -> all-accepted commit_slot0_round fast path. */
	draft.scripted_tokens = {2, 3, 4};
	draft.step_idx = 0u;
	draft.rec_snapshotted = false;
	draft.rec_rolled_back = false;
	draft.replayed_tokens.clear();
	draft.layer_calls = 0u;
	cinder::SpecProposeContext ectx{};
	ectx.anchor_token = 1;
	ectx.pos = 10u;
	ectx.max_drafts = 3u;
	ectx.vocab_size = 16u;
	ectx.eff_opts = &eff;
	ectx.rng = &rng;
	cinder::SpecProposeOutcome eout{};
	CHECK(ext->prepare_round_state(false, false) == 0 && !draft.rec_snapshotted,
	      "Pure-attention External prepare_round_state skips recurrent snapshot");
	CHECK(ext->propose_slot0_round(ectx, eout) == 0 &&
	              eout.tokens == std::vector<int32_t>({2, 3, 4}) && !draft.rec_snapshotted &&
	              draft.layer_calls == 3u,
	      "Pure-attention External propose_slot0_round generates K=3 drafts");
	/* Scheduler verification array layout: [anchor, draft_1, ..., draft_K]. */
	const int32_t ext_verify_attn[] = {1, 2, 3, 4};
	draft.replayed_tokens.clear();
	draft.bind_calls = 0u;
	cinder::SpecCommitContext ecctx{};
	ecctx.verify_tokens = ext_verify_attn;
	ecctx.K = 3u;
	ecctx.commit_idx = 3u;
	ecctx.slot_pos = 10u;
	ecctx.draft_has_recurrent = false;
	cinder::SpecCommitOutcome ecout{};
	CHECK(ext->commit_slot0_round(ecctx, ecout) == 0 && !draft.rec_rolled_back &&
	              draft.bind_calls == 1u &&
	              draft.replayed_tokens == std::vector<int32_t>({4}) &&
	              draft.last_layer_pos == 13u && draft.last_layer_n_tokens == 1u,
	      "Pure-attention External full-accept commit_slot0_round forwards draft_K at pos "
	      "+ K");

	/* accepted_len == K (commit_idx == K - 1, e.g. done on final draft) is a non-replay no-op. */
	draft.replayed_tokens.clear();
	draft.rec_rolled_back = false;
	draft.rec_committed_slots.clear();
	draft.bind_calls = 0u;
	ecctx.commit_idx = 2u;
	ecctx.draft_has_recurrent = false;
	CHECK(ext->commit_slot0_round(ecctx, ecout) == 0 && !draft.rec_rolled_back &&
	              draft.replayed_tokens.empty() && draft.rec_committed_slots.empty() &&
	              draft.bind_calls == 0u,
	      "Pure-attention External accepted_len==K commit_slot0_round skips forward/rollback");

	/* Recurrent External prepare_round_state + propose_slot0_round -> partial commit_slot0_round rollback+replay. */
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
	ectx.anchor_token = 1;
	ectx.pos = 20u;
	CHECK(ext_rec->prepare_round_state(false, true) == 0 && draft.rec_snapshotted,
	      "Recurrent External prepare_round_state snapshots pre-draft recurrent state");
	CHECK(ext_rec->propose_slot0_round(ectx, eout) == 0 &&
	              eout.tokens == std::vector<int32_t>({5, 6, 7}),
	      "Recurrent External propose_slot0_round generates K=3 drafts");
	const int32_t ext_verify_rec[] = {1, 5, 6, 7};
	draft.bind_calls = 0u;
	ecctx.verify_tokens = ext_verify_rec;
	ecctx.K = 3u;
	ecctx.commit_idx = 1u; /* accepted_len == 2: [anchor=1, draft_1=5] */
	ecctx.slot_pos = 20u;
	ecctx.draft_has_recurrent = true;
	CHECK(ext_rec->commit_slot0_round(ecctx, ecout) == 0 && draft.rec_rolled_back &&
	              draft.bind_calls == 1u &&
	              draft.replayed_tokens == std::vector<int32_t>({1, 5}) &&
	              draft.last_layer_pos == 20u && draft.last_layer_n_tokens == 2u,
	      "Recurrent External partial commit_slot0_round binds once, rolls back, and replays "
	      "accepted_len tokens");

	/* Recurrent External accepted_len == K (commit_idx == K - 1) skips rollback and forward. */
	draft.rec_rolled_back = false;
	draft.replayed_tokens.clear();
	draft.bind_calls = 0u;
	ecctx.commit_idx = 2u;
	CHECK(ext_rec->commit_slot0_round(ecctx, ecout) == 0 && !draft.rec_rolled_back &&
	              draft.replayed_tokens.empty() && draft.bind_calls == 0u,
	      "Recurrent External accepted_len==K commit_slot0_round skips rollback/replay");

	/* Recurrent External full-accept commit_slot0_round fast path skips rollback. */
	draft.rec_rolled_back = false;
	draft.replayed_tokens.clear();
	draft.bind_calls = 0u;
	ecctx.verify_tokens = ext_verify_rec;
	ecctx.K = 3u;
	ecctx.commit_idx = 3u;
	ecctx.slot_pos = 20u;
	ecctx.draft_has_recurrent = true;
	CHECK(ext_rec->commit_slot0_round(ecctx, ecout) == 0 && !draft.rec_rolled_back &&
	              draft.bind_calls == 1u &&
	              draft.replayed_tokens == std::vector<int32_t>({7}) &&
	              draft.last_layer_pos == 23u && draft.last_layer_n_tokens == 1u,
	      "Recurrent External full-accept commit_slot0_round fast path skips rollback");

	/* Zero-replay recurrent External commits (partial, accepted_len==K, full-accept). */
	draft.rec_snapshotted = false;
	CHECK(ext_rec->prepare_round_state(true, true) == 0 && !draft.rec_snapshotted,
	      "Zero-replay External prepare_round_state skips recurrent snapshot");
	draft.rec_rolled_back = false;
	draft.replayed_tokens.clear();
	draft.rec_committed_slots.clear();
	draft.bind_calls = 0u;
	ecctx.draft_zero_replay = true;
	ecctx.commit_idx = 1u;
	CHECK(ext_rec->commit_slot0_round(ecctx, ecout) == 0 && !draft.rec_rolled_back &&
	              draft.replayed_tokens.empty() && draft.bind_calls == 1u &&
	              draft.rec_committed_slots == std::vector<uint32_t>({1u}),
	      "Zero-replay External partial commit_slot0_round commits recurrent slot commit_idx");
	draft.rec_committed_slots.clear();
	ecctx.commit_idx = 2u; /* accepted_len == K */
	CHECK(ext_rec->commit_slot0_round(ecctx, ecout) == 0 && !draft.rec_rolled_back &&
	              draft.replayed_tokens.empty() &&
	              draft.rec_committed_slots == std::vector<uint32_t>({2u}),
	      "Zero-replay External accepted_len==K commit_slot0_round commits slot K-1");
	draft.rec_committed_slots.clear();
	draft.replayed_tokens.clear();
	ecctx.commit_idx = 3u; /* commit_idx == K */
	CHECK(ext_rec->commit_slot0_round(ecctx, ecout) == 0 && !draft.rec_rolled_back &&
	              draft.rec_committed_slots == std::vector<uint32_t>({2u, 0u}) &&
	              draft.replayed_tokens == std::vector<int32_t>({7}) &&
	              draft.last_layer_pos == 23u && draft.last_layer_n_tokens == 1u,
	      "Zero-replay External full-accept commit_slot0_round commits K-1, forwards K, "
	      "commits slot 0");
	ecctx.draft_zero_replay = false;

	/* Direct unit tests for sync_recurrent_after_verify(). */
	draft.rec_rolled_back = false;
	draft.replayed_tokens.clear();
	draft.ple_tokens.clear();
	CHECK(cinder::sync_recurrent_after_verify(draft, rec_cfg, ext_verify_rec, 0u, 30u) == 0 &&
	              !draft.rec_rolled_back && draft.replayed_tokens.empty(),
	      "sync_recurrent_after_verify with accepted_len==0 is a no-op");
	std::string sync_err;
	CHECK(cinder::sync_recurrent_after_verify(draft, rec_cfg, nullptr, 2u, 30u, &sync_err) ==
	                      -EINVAL &&
	              !sync_err.empty(),
	      "sync_recurrent_after_verify rejects null verify_tokens");
	CHECK(cinder::sync_recurrent_after_verify(draft, rec_cfg, ext_verify_rec, 2u, 30u) == 0 &&
	              draft.rec_rolled_back &&
	              draft.replayed_tokens == std::vector<int32_t>({1, 5}) &&
	              draft.last_layer_pos == 30u && draft.last_layer_n_tokens == 2u &&
	              draft.ple_tokens.empty(),
	      "sync_recurrent_after_verify rolls back and replays non-PLE tokens");

	cinder::ModelConfig ple_cfg = rec_cfg;
	ple_cfg.gemma4_ple_dim = 8u;
	draft.rec_rolled_back = false;
	draft.replayed_tokens.clear();
	draft.ple_tokens.clear();
	CHECK(cinder::sync_recurrent_after_verify(draft, ple_cfg, ext_verify_rec, 2u, 40u) == 0 &&
	              draft.rec_rolled_back && draft.ple_tokens == std::vector<int32_t>({1, 5}) &&
	              draft.last_ple_pos == 40u &&
	              draft.replayed_tokens == std::vector<int32_t>({1, 5}) &&
	              draft.last_layer_pos == 40u && draft.last_layer_n_tokens == 2u,
	      "sync_recurrent_after_verify populates PLE tokens when cfg.needs_ple_tokens()");

	/* Injected rollback, PLE, and replay failure paths on External / sync_recurrent_after_verify. */
	auto ext_ple = cinder::make_external_spec_drafter(&draft, &ple_cfg);
	ecctx.commit_idx = 1u;
	ecctx.draft_has_recurrent = true;
	ecctx.draft_zero_replay = false;

	draft.fail_rollback_rc = -EIO;
	sync_err.clear();
	CHECK(ext_ple->commit_slot0_round(ecctx, ecout, &sync_err) == -EIO && !sync_err.empty(),
	      "External partial commit_slot0_round propagates rollback_recurrent_state failure");
	draft.fail_rollback_rc = 0;

	draft.fail_ple_rc = -EINVAL;
	sync_err.clear();
	CHECK(ext_ple->commit_slot0_round(ecctx, ecout, &sync_err) == -EINVAL && !sync_err.empty(),
	      "External partial commit_slot0_round propagates set_ple_tokens failure");
	draft.fail_ple_rc = 0;

	draft.fail_embed_rc = -EIO;
	sync_err.clear();
	CHECK(cinder::sync_recurrent_after_verify(draft, ple_cfg, ext_verify_rec, 2u, 40u,
	                                          &sync_err) == -EIO &&
	              !sync_err.empty(),
	      "sync_recurrent_after_verify propagates embed_tokens failure");
	draft.fail_embed_rc = 0;

	draft.fail_layer_rc = -EIO;
	sync_err.clear();
	CHECK(ext_ple->commit_slot0_round(ecctx, ecout, &sync_err) == -EIO && !sync_err.empty(),
	      "External partial commit_slot0_round propagates run_layer_range failure");
	draft.fail_layer_rc = 0;

	draft.fail_sync_rc = -EIO;
	sync_err.clear();
	CHECK(ext_ple->commit_slot0_round(ecctx, ecout, &sync_err) == -EIO && !sync_err.empty(),
	      "External partial commit_slot0_round propagates sync failure");
	draft.fail_sync_rc = 0;

	draft.fail_commit_slot_rc = -EIO;
	ecctx.draft_zero_replay = true;
	sync_err.clear();
	CHECK(ext_ple->commit_slot0_round(ecctx, ecout, &sync_err) == -EIO && !sync_err.empty(),
	      "Zero-replay External commit_slot0_round propagates commit_recurrent_slot failure");
	draft.fail_commit_slot_rc = 0;
	ecctx.draft_zero_replay = false;

	/* SidecarTargetBridge defaults. */
	cinder::SidecarTargetBridge bridge{};
	CHECK(bridge.target_cfg == nullptr && bridge.embed_tokens_weight == nullptr &&
	              bridge.lm_head_weight == nullptr && bridge.tap_stage_view == nullptr &&
	              bridge.tap_stage_rows == 0u && bridge.tap_stage_pos == 0u,
	      "SidecarTargetBridge zero-initializes cleanly");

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

void test_weight_materializer_raw_safetensors()
{
	std::unordered_map<std::string, cinder::SafetensorsRawTensor> raw;

	const float f32_vals[2] = {1.5f, -2.25f};
	cinder::SafetensorsRawTensor rt_f32{};
	rt_f32.raw_name = "fc.weight";
	rt_f32.dtype = cinder::PlaneDtype::F32;
	rt_f32.shape = {1u, 2u};
	rt_f32.data = reinterpret_cast<const uint8_t *>(f32_vals);
	rt_f32.nbytes = sizeof(f32_vals);
	raw[rt_f32.raw_name] = rt_f32;

	/* F16: 1.0 (0x3C00), -3.0 (0xC200), 0.5 (0x3800) little-endian */
	const uint8_t f16_bytes[6] = {0x00u, 0x3Cu, 0x00u, 0xC2u, 0x00u, 0x38u};
	cinder::SafetensorsRawTensor rt_f16{};
	rt_f16.raw_name = "model.norm.weight";
	rt_f16.dtype = cinder::PlaneDtype::F16;
	rt_f16.shape = {3u};
	rt_f16.data = f16_bytes;
	rt_f16.nbytes = sizeof(f16_bytes);
	raw[rt_f16.raw_name] = rt_f16;

	/* BF16: 1.0 (0x3F80), -3.0 (0xC040) little-endian */
	const uint8_t bf16_bytes[4] = {0x80u, 0x3Fu, 0x40u, 0xC0u};
	cinder::SafetensorsRawTensor rt_bf16{};
	rt_bf16.raw_name = "draft_model.hidden_norm.weight";
	rt_bf16.dtype = cinder::PlaneDtype::BF16;
	rt_bf16.shape = {2u};
	rt_bf16.data = bf16_bytes;
	rt_bf16.nbytes = sizeof(bf16_bytes);
	raw[rt_bf16.raw_name] = rt_bf16;

	CHECK(cinder::find_safetensor_alias(raw, "fc.weight") == &raw.at("fc.weight"),
	      "find_safetensor_alias resolves unprefixed stem");
	CHECK(cinder::find_safetensor_alias(raw, "norm.weight") == &raw.at("model.norm.weight"),
	      "find_safetensor_alias resolves model. prefix");
	CHECK(cinder::find_safetensor_alias(raw, "hidden_norm.weight") ==
	              &raw.at("draft_model.hidden_norm.weight"),
	      "find_safetensor_alias resolves draft_model. prefix");
	CHECK(cinder::find_safetensor_alias(raw, "missing.weight") == nullptr,
	      "find_safetensor_alias returns nullptr when absent");
	CHECK(cinder::find_safetensor_alias(
		      raw, std::vector<std::string>{"absent.weight", "norm.weight", "fc.weight"}) ==
	              &raw.at("model.norm.weight"),
	      "find_safetensor_alias resolves first matching candidate");

	std::vector<float> out;
	std::string err;
	CHECK(cinder::decode_raw_safetensor_f32(rt_f32, out, &err) == 0 && out.size() == 2u &&
	              out[0] == 1.5f && out[1] == -2.25f,
	      "decode_raw_safetensor_f32 decodes F32");
	CHECK(cinder::decode_raw_safetensor_f32(rt_f16, out, &err) == 0 && out.size() == 3u &&
	              out[0] == 1.0f && out[1] == -3.0f && out[2] == 0.5f,
	      "decode_raw_safetensor_f32 decodes F16");
	CHECK(cinder::decode_raw_safetensor_f32(rt_bf16, out, &err) == 0 && out.size() == 2u &&
	              out[0] == 1.0f && out[1] == -3.0f,
	      "decode_raw_safetensor_f32 decodes BF16");

	cinder::SafetensorsRawTensor bad_size = rt_f16;
	bad_size.nbytes = 4u;
	CHECK(cinder::decode_raw_safetensor_f32(bad_size, out, &err) == -EINVAL,
	      "decode_raw_safetensor_f32 rejects byte mismatch");

	cinder::SafetensorsRawTensor bad_dtype = rt_f32;
	bad_dtype.dtype = cinder::PlaneDtype::I32;
	CHECK(cinder::decode_raw_safetensor_f32(bad_dtype, out, &err) == -ENOTSUP,
	      "decode_raw_safetensor_f32 rejects unsupported dtype");

	/* Oversized shape & null data checks must reject BEFORE calling out.resize(n). */
	cinder::SafetensorsRawTensor mul_overflow = rt_f32;
	mul_overflow.shape = {uint64_t{1} << 40, uint64_t{1} << 40};
	mul_overflow.nbytes = 0u;
	mul_overflow.data = nullptr;
	out = {1.0f};
	CHECK(cinder::decode_raw_safetensor_f32(mul_overflow, out, &err) == -EINVAL && out.empty(),
	      "decode_raw_safetensor_f32 rejects uint64 shape multiplication overflow");

	cinder::SafetensorsRawTensor max_size_overflow = rt_f32;
	max_size_overflow.shape = {static_cast<uint64_t>(out.max_size()) + 1u};
	max_size_overflow.nbytes = 0u;
	max_size_overflow.data = nullptr;
	out = {1.0f};
	CHECK(cinder::decode_raw_safetensor_f32(max_size_overflow, out, &err) == -EINVAL &&
	              out.empty(),
	      "decode_raw_safetensor_f32 rejects shape exceeding vector max_size without alloc");

	cinder::SafetensorsRawTensor huge_shape_small_buf = rt_f32;
	huge_shape_small_buf.shape = {uint64_t{1} << 34};
	huge_shape_small_buf.nbytes = sizeof(f32_vals);
	out = {1.0f};
	CHECK(cinder::decode_raw_safetensor_f32(huge_shape_small_buf, out, &err) == -EINVAL &&
	              out.empty(),
	      "decode_raw_safetensor_f32 rejects huge shape before resize");

	for (auto dt :
	     {cinder::PlaneDtype::F32, cinder::PlaneDtype::F16, cinder::PlaneDtype::BF16}) {
		cinder::SafetensorsRawTensor null_data{};
		null_data.raw_name = "null.weight";
		null_data.dtype = dt;
		null_data.shape = {2u};
		null_data.data = nullptr;
		null_data.nbytes = (dt == cinder::PlaneDtype::F32) ? 8u : 4u;
		out = {1.0f};
		CHECK(cinder::decode_raw_safetensor_f32(null_data, out, &err) == -EINVAL &&
		              out.empty(),
		      "decode_raw_safetensor_f32 rejects null data with n > 0");
	}

	cinder::SafetensorsRawTensor empty_tensor{};
	empty_tensor.raw_name = "empty.weight";
	empty_tensor.dtype = cinder::PlaneDtype::F16;
	empty_tensor.shape = {0u};
	empty_tensor.data = nullptr;
	empty_tensor.nbytes = 0u;
	out = {1.0f};
	CHECK(cinder::decode_raw_safetensor_f32(empty_tensor, out, &err) == 0 && out.empty(),
	      "decode_raw_safetensor_f32 accepts zero-element tensor");
}

} /* namespace */

int main()
{
	test_backend_defaults_and_cpu_host();
	test_sidecar_spec_drafter_dflash2_and_eagle3();
	test_ngram_and_prediction_cursor_drafters();
	test_mtp_external_and_adaptive();
	test_weight_materializer_raw_safetensors();

	if (g_failures == 0) {
		std::printf("[PASS] test_spec_drafter\n");
		return 0;
	}
	std::fprintf(stderr, "[FAIL] test_spec_drafter: %d failure(s)\n", g_failures);
	return 1;
}
