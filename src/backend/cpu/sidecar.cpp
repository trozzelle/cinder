/*
 * Cinder: backend/cpu/sidecar.cpp
 */
#include "backend/cpu/internal/cpu_backend_impl.h"
#include "backend/common/backend.h"
#include "backend/common/sidecar_host.h"
#include "core/model_config.h"
#include "formats/dflash2_model.h"
#include "formats/eagle3_model.h"
#include "quant/quant_format.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cinder::cpu_internal
{

class CpuSidecarHost final : public SidecarDrafterHost
{
public:
	explicit CpuSidecarHost(CpuRefBackend &owner) : owner_(owner) {}

	int load(SidecarDrafterKind kind, const std::string &dir, std::string *err) override
	{
		return (kind == SidecarDrafterKind::DFlash2) ? load_dflash2_drafter(dir, err)
		                                             : load_eagle3_drafter(dir, err);
	}

	bool has_loaded(SidecarDrafterKind kind) const override
	{
		return (kind == SidecarDrafterKind::DFlash2) ? dflash2_runner_.is_initialized()
		                                             : eagle3_runner_.is_initialized();
	}

	uint32_t max_draft_tokens() const override
	{
		const uint32_t b = dflash2_block_size();
		return (b > 1u) ? (b - 1u) : 0u;
	}

	uint32_t block_size() const override
	{
		return dflash2_block_size();
	}

	int propose(int32_t anchor_token, uint32_t pos, uint32_t max_drafts,
	            SidecarDraftResult &out, bool want_logits, std::string *err) override
	{
		out.tokens.clear();
		out.logits.clear();
		if (dflash2_runner_.is_initialized()) {
			return run_dflash2_draft_block(anchor_token, pos, max_drafts, out.tokens,
			                               want_logits ? &out.logits : nullptr, err);
		}
		if (eagle3_runner_.is_initialized()) {
			return run_eagle3_draft_chain(anchor_token, pos, max_drafts, out.tokens,
			                              want_logits ? &out.logits : nullptr, err);
		}
		if (err)
			*err = "no sidecar drafter is loaded";
		return -ENOTSUP;
	}

	int commit_taps(const int32_t *accepted_tokens, uint32_t n_accepted) override
	{
		if (n_accepted > owner_.tap_stage_rows_)
			return -EINVAL;
		if (n_accepted == 0u) {
			owner_.tap_stage_rows_ = 0u;
			return 0;
		}
		if (dflash2_runner_.is_initialized())
			return commit_dflash2_taps(n_accepted);
		if (eagle3_runner_.is_initialized())
			return commit_eagle3_taps(accepted_tokens, n_accepted);
		return -ENOTSUP;
	}

	int rollback_kv(size_t new_kv_len, std::string *err) override
	{
		if (dflash2_runner_.is_initialized())
			return rollback_dflash2_kv(new_kv_len, err);
		if (eagle3_runner_.is_initialized())
			return rollback_eagle3_kv(new_kv_len, err);
		owner_.tap_stage_rows_ = 0u;
		return 0;
	}

	int reset_state() override
	{
		if (dflash2_runner_.is_initialized())
			return reset_dflash2_state();
		if (eagle3_runner_.is_initialized())
			return reset_eagle3_state();
		owner_.tap_stage_rows_ = 0u;
		return 0;
	}

	int load_dflash2_drafter(const std::string &dir, std::string *err);
	int commit_dflash2_taps(uint32_t n_accepted_tokens);
	int run_dflash2_draft_block(int32_t anchor_token, uint32_t pos, uint32_t max_drafts,
	                            std::vector<int32_t> &out_tokens,
	                            std::vector<float> *out_logits, std::string *err);
	int rollback_dflash2_kv(size_t new_kv_len, std::string *err);
	int reset_dflash2_state();
	uint32_t dflash2_block_size() const;
	int load_eagle3_drafter(const std::string &dir, std::string *err);
	int commit_eagle3_taps(const int32_t *accepted_tokens, uint32_t n_accepted_tokens);
	int run_eagle3_draft_chain(int32_t anchor_token, uint32_t pos, uint32_t n_steps,
	                           std::vector<int32_t> &out_tokens, std::vector<float> *out_logits,
	                           std::string *err);
	int rollback_eagle3_kv(size_t new_kv_len, std::string *err);
	int reset_eagle3_state();
	bool has_eagle3_drafter() const;
	void dflash2_restart(uint64_t at);
	void clear_dflash2();
	void clear_eagle3();

	CpuRefBackend &owner_;
	DFlash2CpuRunner dflash2_runner_;
	bool dflash2_target_embed_ = false;
	bool dflash2_target_head_ = false;
	uint64_t dflash2_origin_ = 0u;
	uint64_t dflash2_next_pos_ = 0u;
	Eagle3CpuRunner eagle3_runner_;
	bool eagle3_target_embed_ = false;
	bool eagle3_target_head_ = false;
	uint64_t eagle3_origin_ = 0u;
	uint64_t eagle3_next_pos_ = 0u;
};

std::unique_ptr<SidecarDrafterHost> create_cpu_sidecar_host(CpuRefBackend &owner)
{
	return std::make_unique<CpuSidecarHost>(owner);
}

void CpuRefBackend::clear_sidecars()
{
	if (auto *host = static_cast<CpuSidecarHost *>(sidecar_host_.get())) {
		host->clear_dflash2();
		host->clear_eagle3();
	}
}

int CpuRefBackend::set_hidden_tap_layers(const std::vector<uint32_t> &layer_ids)
{
	tap_stage_rows_ = 0u;
	if (layer_ids.empty()) {
		tap_layer_ids_.clear();
		return 0;
	}
	if (experts_only_ || layers_.empty())
		return -ENOTSUP;
	for (size_t i = 0u; i < layer_ids.size(); i++) {
		if (layer_ids[i] < layer_start_ || layer_ids[i] >= layer_end_)
			return -EINVAL;
		for (size_t j = 0u; j < i; j++) {
			if (layer_ids[j] == layer_ids[i])
				return -EINVAL;
		}
	}
	if (int src = tap_layers_supported(layer_ids); src != 0)
		return src;
	if (static_cast<CpuSidecarHost *>(sidecar_host_.get())->dflash2_runner_.is_initialized() &&
	    layer_ids != static_cast<CpuSidecarHost *>(sidecar_host_.get())
	                         ->dflash2_runner_.config()
	                         .target_layer_ids)
		return -EINVAL;
	if (static_cast<CpuSidecarHost *>(sidecar_host_.get())->eagle3_runner_.is_initialized() &&
	    layer_ids != static_cast<CpuSidecarHost *>(sidecar_host_.get())
	                         ->eagle3_runner_.config()
	                         .target_layer_ids)
		return -EINVAL;
	tap_layer_ids_ = layer_ids;
	return 0;
}

int CpuSidecarHost::load_dflash2_drafter(const std::string &dir, std::string *err)
{
	auto fail = [&](int rc, const std::string &msg) {
		if (err)
			*err = msg;
		return rc;
	};
	if (owner_.experts_only_ || owner_.layers_.empty())
		return fail(-EINVAL, "DFlash2 needs a backend that owns the target trunk layers");
	if (eagle3_runner_.is_initialized())
		return fail(-EBUSY, "cannot load DFlash2 while an EAGLE-3 drafter is loaded");

	DFlash2ModelStore store;
	std::string sub_err;
	int rc = store.open(dir, &sub_err);
	if (rc != 0)
		return fail(rc, "DFlash2 checkpoint '" + dir + "': " + sub_err);
	const DFlash2Config &dc = store.config();
	const DFlash2Weights &dw = store.weights();
	if (dw.target_hidden_size != owner_.cfg_.d_model) {
		return fail(-EINVAL,
		            "DFlash2 target_hidden_size " + std::to_string(dw.target_hidden_size) +
		                    " != target d_model " + std::to_string(owner_.cfg_.d_model));
	}
	for (uint32_t id : dc.target_layer_ids) {
		if (id < owner_.layer_start_ || id >= owner_.layer_end_) {
			return fail(-EINVAL, "DFlash2 target layer " + std::to_string(id) +
			                             " is not an owned trunk layer [" +
			                             std::to_string(owner_.layer_start_) + ", " +
			                             std::to_string(owner_.layer_end_) + ")");
		}
	}
	if (std::string why; owner_.tap_layers_supported(dc.target_layer_ids, &why) != 0)
		return fail(-ENOTSUP, "DFlash2 target_layer_ids: " + why);

	/* A sidecar checkpoint without its own tables drafts through the target's embedding and lm_head. */
	const bool same_width = (dc.hidden_size == owner_.cfg_.d_model);
	const bool use_target_embed = dw.embed_tokens_w.empty();
	const bool use_target_head = dw.lm_head_w.empty();
	if (use_target_embed && !(owner_.has_embed_ && same_width))
		return fail(-EINVAL, "DFlash2 checkpoint has no embed_tokens and no target "
		                     "embedding of its width");
	if (use_target_head &&
	    !(owner_.has_head_ && same_width && owner_.lm_head_.dims[0] == dc.hidden_size))
		return fail(-EINVAL,
		            "DFlash2 checkpoint has no lm_head and no target lm_head of its width");

	DFlash2CpuRunner runner;
	rc = runner.init(store, &sub_err, owner_.cfg_.vocab_size);
	if (rc != 0)
		return fail(rc, "DFlash2 init: " + sub_err);
	if (runner.config().vocab_size != owner_.cfg_.vocab_size) {
		return fail(-EINVAL, "DFlash2 vocab_size " +
		                             std::to_string(runner.config().vocab_size) +
		                             " != target vocab_size " +
		                             std::to_string(owner_.cfg_.vocab_size));
	}

	dflash2_runner_ = std::move(runner);
	dflash2_target_embed_ = use_target_embed;
	dflash2_target_head_ = use_target_head;
	owner_.tap_layer_ids_ = dflash2_runner_.config().target_layer_ids;
	owner_.tap_stage_rows_ = 0u;
	dflash2_restart(0u);
	return 0;
}

int CpuSidecarHost::commit_dflash2_taps(uint32_t n_accepted_tokens)
{
	if (n_accepted_tokens > owner_.tap_stage_rows_)
		return -EINVAL;
	const uint32_t n = n_accepted_tokens;
	if (n == 0u) {
		owner_.tap_stage_rows_ = 0u;
		return 0;
	}
	if (!dflash2_runner_.is_initialized())
		return -ENOTSUP;

	const size_t row_dim =
		owner_.tap_layer_ids_.size() * static_cast<size_t>(owner_.cfg_.d_model);
	const uint64_t first_pos = owner_.tap_stage_pos_;
	/* Rows that do not continue the committed context (first commit of a slot, restored prefix, gap) restart it. */
	if (first_pos != dflash2_next_pos_)
		dflash2_restart(first_pos);
	owner_.tap_pending_.insert(
		owner_.tap_pending_.end(), owner_.tap_stage_.begin(),
		owner_.tap_stage_.begin() +
			static_cast<ptrdiff_t>(static_cast<size_t>(n) * row_dim));
	owner_.tap_pending_rows_ += n;
	dflash2_next_pos_ = first_pos + n;
	owner_.tap_stage_rows_ = 0u;

	/* Only the newest kv_capacity() rows can ever be attended: bound the backlog of a long prefill. */
	const size_t cap = dflash2_runner_.kv_capacity();
	if (owner_.tap_pending_rows_ > cap) {
		const size_t drop = owner_.tap_pending_rows_ - cap;
		owner_.tap_pending_.erase(owner_.tap_pending_.begin(),
		                          owner_.tap_pending_.begin() +
		                                  static_cast<ptrdiff_t>(drop * row_dim));
		owner_.tap_pending_rows_ = cap;
		(void)dflash2_runner_.rollback_kv(0u);
		dflash2_origin_ = dflash2_next_pos_ - cap;
	}
	return 0;
}

int CpuSidecarHost::run_dflash2_draft_block(int32_t anchor_token, uint32_t pos, uint32_t max_drafts,
                                            std::vector<int32_t> &out_tokens,
                                            std::vector<float> *out_logits, std::string *err)
{
	out_tokens.clear();
	if (out_logits)
		out_logits->clear();
	if (!dflash2_runner_.is_initialized()) {
		if (err)
			*err = "no DFlash2 drafter is loaded";
		return -ENOTSUP;
	}
	if (max_drafts == 0u)
		return 0;
	/* A draft that does not follow the committed context (restored prefix, rewind) starts from an empty one. */
	if (pos != dflash2_next_pos_)
		dflash2_restart(pos);

	/*
	 * The drafter runs at the width of a plain residual stream whatever the target's: an embedding row is
	 * d_model wide (stream 0 of the hc_mult replicas embed_tokens() writes) and the lm_head, mHC targets
	 * included, takes a d_model-wide row, here the drafter's own final-norm output.
	 */
	DFlash2CpuRunner::EmbedFn embed_fn;
	if (dflash2_target_embed_) {
		embed_fn = [this](const int32_t *toks, size_t count, float *out_h) {
			const WeightBundle emb_b =
				weight_bundle_from_tensor_view(owner_.token_embd_);
			for (size_t i = 0u; i < count; i++) {
				dequant_weight_row(emb_b, static_cast<uint64_t>(toks[i]),
				                   owner_.cfg_.d_model,
				                   out_h + i * owner_.cfg_.d_model);
			}
		};
	}
	DFlash2CpuRunner::HeadFn head_fn;
	if (dflash2_target_head_) {
		head_fn = [this](const float *rows, size_t n_rows, float *logits) {
			owner_.matmul(rows, static_cast<uint32_t>(n_rows), owner_.lm_head_, nullptr,
			              logits);
		};
	}

	std::vector<int32_t> tokens;
	std::vector<float> logits;
	const uint32_t vpos = static_cast<uint32_t>(pos - dflash2_origin_);
	int rc = dflash2_runner_.draft_block(anchor_token, owner_.tap_pending_.data(),
	                                     owner_.tap_pending_rows_, vpos, embed_fn, head_fn,
	                                     tokens, out_logits ? &logits : nullptr, err);
	if (rc != 0)
		return rc;
	owner_.tap_pending_.clear();
	owner_.tap_pending_rows_ = 0u;
	if (tokens.size() > max_drafts)
		tokens.resize(max_drafts);
	if (out_logits) {
		logits.resize(tokens.size() * static_cast<size_t>(owner_.cfg_.vocab_size));
		*out_logits = std::move(logits);
	}
	out_tokens = std::move(tokens);
	return 0;
}

int CpuSidecarHost::rollback_dflash2_kv(size_t new_kv_len, std::string *err)
{
	if (!dflash2_runner_.is_initialized())
		return 0;
	if (new_kv_len > dflash2_next_pos_) {
		if (err)
			*err = "cannot roll the DFlash2 context forward past its committed end";
		return -ERANGE;
	}
	if (new_kv_len <= dflash2_origin_) {
		dflash2_restart(new_kv_len);
		owner_.tap_stage_rows_ = 0u;
		return 0;
	}
	const size_t virt = static_cast<size_t>(new_kv_len - dflash2_origin_);
	const size_t ingested = dflash2_runner_.kv_len();
	const size_t row_dim = dflash2_runner_.config().target_layer_ids.size() *
	                       static_cast<size_t>(dflash2_runner_.config().target_hidden_size);
	if (virt < ingested) {
		int rc = dflash2_runner_.rollback_kv(virt, err);
		if (rc != 0)
			return rc;
		owner_.tap_pending_.clear();
		owner_.tap_pending_rows_ = 0u;
	} else {
		owner_.tap_pending_rows_ = virt - ingested;
		owner_.tap_pending_.resize(owner_.tap_pending_rows_ * row_dim);
	}
	dflash2_next_pos_ = new_kv_len;
	owner_.tap_stage_rows_ = 0u;
	return 0;
}

int CpuSidecarHost::reset_dflash2_state()
{
	dflash2_restart(0u);
	owner_.tap_stage_rows_ = 0u;
	return 0;
}

uint32_t CpuSidecarHost::dflash2_block_size() const
{
	return dflash2_runner_.is_initialized() ? dflash2_runner_.config().block_size : 0u;
}

int CpuSidecarHost::load_eagle3_drafter(const std::string &dir, std::string *err)
{
	auto fail = [&](int rc, const std::string &msg) {
		if (err)
			*err = msg;
		return rc;
	};
	if (owner_.experts_only_ || owner_.layers_.empty())
		return fail(-EINVAL, "EAGLE-3 needs a backend that owns the target trunk layers");
	if (dflash2_runner_.is_initialized())
		return fail(-EBUSY, "cannot load EAGLE-3 while a DFlash2 drafter is loaded");

	Eagle3ModelStore store;
	std::string sub_err;
	int rc = store.open(dir, owner_.cfg_.n_layers, &sub_err);
	if (rc != 0)
		return fail(rc, "EAGLE-3 checkpoint '" + dir + "': " + sub_err);
	const Eagle3Config &ec = store.config();
	const Eagle3Weights &ew = store.weights();
	if (ew.target_hidden_size != owner_.cfg_.d_model) {
		return fail(-EINVAL,
		            "EAGLE-3 target_hidden_size " + std::to_string(ew.target_hidden_size) +
		                    " != target d_model " + std::to_string(owner_.cfg_.d_model));
	}
	if (ec.target_layer_ids.size() != ew.n_taps) {
		return fail(-EINVAL,
		            "EAGLE-3 target_layer_ids count does not match fc.weight tap count");
	}
	for (uint32_t id : ec.target_layer_ids) {
		if (id < owner_.layer_start_ || id >= owner_.layer_end_) {
			return fail(-EINVAL, "EAGLE-3 target layer " + std::to_string(id) +
			                             " is not an owned trunk layer");
		}
	}
	if (std::string why; owner_.tap_layers_supported(ec.target_layer_ids, &why) != 0)
		return fail(-ENOTSUP, "EAGLE-3 target_layer_ids: " + why);

	const bool same_width = (ec.hidden_size == owner_.cfg_.d_model);
	const bool use_target_embed = ew.embed_tokens_w.empty();
	const bool use_target_head = ew.lm_head_w.empty();
	if (use_target_embed && !(owner_.has_embed_ && same_width))
		return fail(-EINVAL, "EAGLE-3 checkpoint has no embed_tokens and no target "
		                     "embedding of its width");
	if (use_target_head &&
	    !(owner_.has_head_ && same_width && owner_.lm_head_.dims[0] == ec.hidden_size))
		return fail(-EINVAL,
		            "EAGLE-3 checkpoint has no lm_head and no target lm_head of its width");

	Eagle3CpuRunner runner;
	rc = runner.init(store, &sub_err, owner_.cfg_.vocab_size);
	if (rc != 0)
		return fail(rc, "EAGLE-3 init: " + sub_err);
	if (runner.config().vocab_size != owner_.cfg_.vocab_size) {
		return fail(-EINVAL, "EAGLE-3 vocab_size " +
		                             std::to_string(runner.config().vocab_size) +
		                             " != target vocab_size " +
		                             std::to_string(owner_.cfg_.vocab_size));
	}
	if (use_target_head && (runner.config().effective_draft_vocab() != owner_.cfg_.vocab_size ||
	                        owner_.lm_head_.dims[1] != owner_.cfg_.vocab_size)) {
		return fail(-EINVAL,
		            "EAGLE-3 checkpoint omits lm_head.weight but draft_vocab_size (" +
		                    std::to_string(runner.config().effective_draft_vocab()) +
		                    ") != target vocab_size (" +
		                    std::to_string(owner_.cfg_.vocab_size) + ")");
	}

	eagle3_runner_ = std::move(runner);
	eagle3_target_embed_ = use_target_embed;
	eagle3_target_head_ = use_target_head;
	eagle3_origin_ = 0u;
	eagle3_next_pos_ = 0u;
	owner_.tap_layer_ids_ = eagle3_runner_.config().target_layer_ids;
	owner_.tap_stage_rows_ = 0u;
	eagle3_runner_.reset();
	return 0;
}

int CpuSidecarHost::commit_eagle3_taps(const int32_t *accepted_tokens, uint32_t n_accepted_tokens)
{
	if (n_accepted_tokens > owner_.tap_stage_rows_)
		return -EINVAL;
	if (n_accepted_tokens == 0u) {
		owner_.tap_stage_rows_ = 0u;
		return 0;
	}
	if (!eagle3_runner_.is_initialized())
		return -ENOTSUP;
	if (!accepted_tokens)
		return -EINVAL;
	for (uint32_t i = 0u; i < n_accepted_tokens; i++) {
		if (accepted_tokens[i] < 0 ||
		    static_cast<uint32_t>(accepted_tokens[i]) >= owner_.cfg_.vocab_size) {
			return -EINVAL;
		}
	}

	const uint64_t first_pos = owner_.tap_stage_pos_;
	if (first_pos != eagle3_next_pos_) {
		eagle3_runner_.reset();
		eagle3_origin_ = first_pos;
		eagle3_next_pos_ = first_pos;
	}

	Eagle3CpuRunner::EmbedFn emb_fn;
	if (eagle3_target_embed_) {
		emb_fn = [this](const int32_t *toks, size_t count, float *out_h) {
			const WeightBundle emb_b =
				weight_bundle_from_tensor_view(owner_.token_embd_);
			const uint32_t d = owner_.cfg_.d_model;
			for (size_t i = 0u; i < count; i++) {
				const int32_t t = toks[i];
				if (t >= 0 && static_cast<uint32_t>(t) < owner_.cfg_.vocab_size) {
					dequant_weight_row(emb_b, static_cast<uint64_t>(t), d,
					                   out_h + i * d);
				} else {
					std::memset(out_h + i * d, 0, d * sizeof(float));
				}
			}
		};
	}
	int rc =
		eagle3_runner_.commit_target_taps(accepted_tokens, owner_.tap_stage_.data(),
	                                          n_accepted_tokens, owner_.tap_stage_pos_, emb_fn);
	owner_.tap_stage_rows_ = 0u;
	if (rc == 0)
		eagle3_next_pos_ = first_pos + n_accepted_tokens;
	return rc;
}

int CpuSidecarHost::run_eagle3_draft_chain(int32_t anchor_token, uint32_t pos, uint32_t n_steps,
                                           std::vector<int32_t> &out_tokens,
                                           std::vector<float> *out_logits, std::string *err)
{
	out_tokens.clear();
	if (out_logits)
		out_logits->clear();
	if (!eagle3_runner_.is_initialized()) {
		if (err)
			*err = "no EAGLE-3 drafter is loaded";
		return -ENOTSUP;
	}
	if (n_steps == 0u)
		return 0;
	if (pos != eagle3_next_pos_) {
		eagle3_runner_.reset();
		eagle3_origin_ = pos;
		eagle3_next_pos_ = pos;
		if (err)
			*err = "EAGLE-3 draft position does not match committed tap context";
		return -EINVAL;
	}

	Eagle3CpuRunner::EmbedFn emb_fn;
	if (eagle3_target_embed_) {
		emb_fn = [this](const int32_t *toks, size_t count, float *out_h) {
			const WeightBundle emb_b =
				weight_bundle_from_tensor_view(owner_.token_embd_);
			const uint32_t d = owner_.cfg_.d_model;
			for (size_t i = 0u; i < count; i++) {
				const int32_t t = toks[i];
				if (t >= 0 && static_cast<uint32_t>(t) < owner_.cfg_.vocab_size) {
					dequant_weight_row(emb_b, static_cast<uint64_t>(t), d,
					                   out_h + i * d);
				} else {
					std::memset(out_h + i * d, 0, d * sizeof(float));
				}
			}
		};
	}
	Eagle3CpuRunner::HeadFn head_fn;
	if (eagle3_target_head_) {
		head_fn = [this](const float *hid_rows, size_t n_rows, float *out_l) {
			owner_.matmul(hid_rows, static_cast<uint32_t>(n_rows), owner_.lm_head_,
			              nullptr, out_l);
		};
	}
	return eagle3_runner_.draft_chain(anchor_token, pos, n_steps, emb_fn, head_fn, out_tokens,
	                                  out_logits, err);
}

int CpuSidecarHost::rollback_eagle3_kv(size_t new_kv_len, std::string *err)
{
	owner_.tap_stage_rows_ = 0u;
	if (!eagle3_runner_.is_initialized())
		return 0;
	const size_t old_kv_len = eagle3_runner_.kv_len();
	const int rc = eagle3_runner_.rollback_kv(new_kv_len, err);
	if (rc == 0) {
		if (new_kv_len == 0u) {
			eagle3_origin_ = 0u;
			eagle3_next_pos_ = 0u;
		} else if (new_kv_len < old_kv_len) {
			eagle3_next_pos_ = eagle3_origin_ + new_kv_len;
		}
	}
	return rc;
}

int CpuSidecarHost::reset_eagle3_state()
{
	owner_.tap_stage_rows_ = 0u;
	eagle3_origin_ = 0u;
	eagle3_next_pos_ = 0u;
	eagle3_runner_.reset();
	return 0;
}

bool CpuSidecarHost::has_eagle3_drafter() const
{
	return eagle3_runner_.is_initialized();
}

bool CpuRefBackend::tap_stage_begin(uint32_t layer_start, uint32_t layer_end, uint32_t slot_id,
                                    uint32_t pos, uint32_t n_tokens)
{
	tap_stage_rows_ = 0u;
	if (tap_layer_ids_.empty() || slot_id != 0u)
		return false;
	/* An mHC tap is read at the entry of the next layer, which therefore has to run in this call too. */
	const uint32_t tap_reach = cfg_.has_mhc() ? 1u : 0u;
	for (uint32_t id : tap_layer_ids_) {
		if (id < layer_start || id + tap_reach >= layer_end)
			return false;
	}
	tap_stage_.resize(static_cast<size_t>(n_tokens) * tap_layer_ids_.size() * cfg_.d_model);
	tap_stage_pos_ = pos;
	return true;
}

int CpuRefBackend::tap_layers_supported(const std::vector<uint32_t> &ids, std::string *why) const
{
	if (cfg_.is_glm5() || cfg_.has_altup() ||
	    (cfg_.has_mhc() && cfg_.mhc_variant != MhcVariant::Qwen4Exp)) {
		if (why)
			*why = "DFlash2/EAGLE-3 taps are not defined for GLM-5, AltUp, or "
			       "non-Qwen4Exp mHC trunks";
		return -ENOTSUP;
	}
	if (!cfg_.has_mhc())
		return 0;
	for (uint32_t id : ids) {
		if (id + 1u >= layer_end_ || !layers_[id + 1u - layer_start_].uses_mhc) {
			if (why)
				*why = "an mHC DFlash2 tap L reads the hc_attn readout at the "
				       "entry of layer L + 1, which this "
				       "backend does not own for L = " +
				       std::to_string(id);
			return -ENOTSUP;
		}
	}
	return 0;
}

void CpuRefBackend::tap_stage_store(size_t k, const float *rows, uint32_t n_tokens)
{
	const size_t d = cfg_.d_model;
	const size_t n_taps = tap_layer_ids_.size();
	for (uint32_t t = 0u; t < n_tokens; t++)
		std::memcpy(tap_stage_.data() + static_cast<size_t>(t) * n_taps * d + k * d,
		            rows + static_cast<size_t>(t) * d, d * sizeof(float));
}

void CpuRefBackend::tap_stage_capture(uint32_t layer, uint32_t n_tokens)
{
	for (size_t k = 0u; k < tap_layer_ids_.size(); k++) {
		if (tap_layer_ids_[k] == layer)
			tap_stage_store(k, hidden_.data(), n_tokens);
	}
}

void CpuRefBackend::tap_stage_capture_mixed(uint32_t layer, const float *x_norm, uint32_t n_tokens)
{
	if (layer == 0u)
		return;
	for (size_t k = 0u; k < tap_layer_ids_.size(); k++) {
		if (tap_layer_ids_[k] == layer - 1u)
			tap_stage_store(k, x_norm, n_tokens);
	}
}

void CpuSidecarHost::dflash2_restart(uint64_t at)
{
	if (dflash2_runner_.is_initialized())
		(void)dflash2_runner_.rollback_kv(0u);
	owner_.tap_pending_.clear();
	owner_.tap_pending_rows_ = 0u;
	dflash2_origin_ = at;
	dflash2_next_pos_ = at;
}

void CpuSidecarHost::clear_dflash2()
{
	dflash2_runner_ = DFlash2CpuRunner{};
	dflash2_target_embed_ = false;
	dflash2_target_head_ = false;
	owner_.tap_layer_ids_.clear();
	std::vector<float>().swap(owner_.tap_stage_);
	std::vector<float>().swap(owner_.tap_pending_);
	owner_.tap_stage_rows_ = 0u;
	owner_.tap_stage_pos_ = 0u;
	owner_.tap_pending_rows_ = 0u;
	dflash2_origin_ = 0u;
	dflash2_next_pos_ = 0u;
}

void CpuSidecarHost::clear_eagle3()
{
	eagle3_runner_ = Eagle3CpuRunner{};
	eagle3_target_embed_ = false;
	eagle3_target_head_ = false;
	eagle3_origin_ = 0u;
	eagle3_next_pos_ = 0u;
	owner_.tap_layer_ids_.clear();
	std::vector<float>().swap(owner_.tap_stage_);
	owner_.tap_stage_rows_ = 0u;
	owner_.tap_stage_pos_ = 0u;
}

} /* namespace cinder::cpu_internal */
