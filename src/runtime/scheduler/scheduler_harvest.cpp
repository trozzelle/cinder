#include "runtime/scheduler/internal/scheduler_impl.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cinder
{
using namespace scheduler_internal;

int DualGpuEngine::ExecState::harvest_hidden_sequence(
	const std::vector<int32_t> &all_tokens, const DualGpuEngine::HarvestHiddenOptions &opts,
	const DualGpuEngine::HarvestTokenCallback &on_token, std::string *err)
{
	if (has_work()) {
		set_err(err, "engine has active batch work");
		return -EBUSY;
	}
	if (topology_) {
		if (const int rb_rc = topology_->discard_lookahead(err); rb_rc != 0)
			return rb_rc;
	}
	if (all_tokens.empty()) {
		set_err(err, "harvest_hidden_sequence requires at least 1 token");
		return -EINVAL;
	}
	const uint32_t n_tokens = static_cast<uint32_t>(all_tokens.size());
	if (opts.harvest_start_pos >= n_tokens) {
		set_err(err, "harvest_start_pos out of range");
		return -EINVAL;
	}
	if (n_tokens > eng_.opts_.context_len) {
		set_err(err, "harvest_hidden_sequence input exceeds context_len");
		return -EINVAL;
	}
	if (n_tokens > eng_.effective_kv_seq_limit()) {
		set_err(err, "harvest_hidden_sequence input exceeds --kv-pool-tokens capacity");
		return -ENOSPC;
	}
	const uint32_t vocab = eng_.cfg_.vocab_size;
	for (int32_t id : all_tokens) {
		if (id < 0 || static_cast<uint32_t>(id) >= vocab) {
			set_err(err, "harvest_hidden_sequence token id outside vocabulary");
			return -EINVAL;
		}
	}
	if (!on_token) {
		set_err(err, "harvest_hidden_sequence requires a non-null callback");
		return -EINVAL;
	}

	const uint32_t n_depth = eng_.cfg_.is_inkling2()
	                                 ? eng_.cfg_.inkling2.n_visits(eng_.cfg_.n_layers)
	                                 : eng_.cfg_.n_layers;
	std::vector<uint32_t> layers = opts.layers;
	if (layers.empty()) {
		layers.resize(n_depth);
		for (uint32_t l = 0u; l < n_depth; l++)
			layers[l] = l;
	} else {
		for (uint32_t l : layers) {
			if (l >= n_depth) {
				set_err(err, "harvest_hidden_sequence layer index out of range");
				return -EINVAL;
			}
		}
		std::sort(layers.begin(), layers.end());
		layers.erase(std::unique(layers.begin(), layers.end()), layers.end());
	}
	const uint32_t stride = std::max<uint32_t>(1u, opts.stride);
	const uint32_t chunk_cap = std::max<uint32_t>(1u, eng_.opts_.prefill_chunk);
	const Slot0EvalTarget eval = resolve_slot0_eval_target(/*use_decode_backend=*/false);
	ComputeBackend *head = head_backend_for_step(/*is_prefill=*/true);
	if (!head)
		head = eval.util_be;
	const uint32_t d_model = eng_.cfg_.d_model;
	const uint32_t rdim = eng_.cfg_.residual_dim();

	scope::ScopePlan cap_plan;
	if (opts.base_plan)
		cap_plan = *opts.base_plan;
	cap_plan.flags |= scope::kScopeCaptureLens;
	cap_plan.lens_layers = layers;

	eval.reset_slot0();

	auto reserve_up_to = [&](uint32_t end_pos) -> int {
		int r = reserve_slot0_or_grow(eval, end_pos);
		if (r != 0) {
			set_err(err, r == -ENOSPC
			                     ? "harvest_hidden_sequence exceeds KV pool capacity"
			                     : "reserve_batch_kv_blocks failed (" +
			                               std::to_string(r) + ")");
		}
		return r;
	};

	std::vector<float> logits_buf;
	if (opts.need_logits)
		logits_buf.resize(vocab);
	std::vector<float> collapsed(static_cast<size_t>(layers.size()) * d_model);

	int rc = 0;
	uint32_t p = 0u;
	auto check_cancel = [&]() -> bool {
		if ((opts.cancel_flag && opts.cancel_flag->load(std::memory_order_relaxed)) ||
		    cancel_all_flag_.load(std::memory_order_acquire)) {
			set_err(err, "harvest_hidden_sequence cancelled");
			rc = -ECANCELED;
			return true;
		}
		return false;
	};

	/* Chunk-prefill unharvested prefix [0, harvest_start_pos) without capture. */
	while (p < opts.harvest_start_pos && rc == 0) {
		if (check_cancel())
			break;
		const uint32_t n = std::min(chunk_cap, opts.harvest_start_pos - p);
		rc = reserve_up_to(p + n - 1u);
		if (rc != 0)
			break;
		std::string cerr;
		rc = run_score_chunk(all_tokens.data() + p, p, n,
		                     opts.base_plan ? opts.base_plan.get() : nullptr, nullptr,
		                     &cerr, nullptr);
		if (rc != 0) {
			set_err(err, cerr.empty() ? "harvest prefix forward failed" : cerr);
			break;
		}
		p += n;
		if (opts.on_progress)
			opts.on_progress(p, n_tokens);
	}

	/* Step through harvested region [harvest_start_pos, n_tokens). */
	while (p < n_tokens && rc == 0) {
		if (check_cancel())
			break;
		const bool want_this = (((p - opts.harvest_start_pos) % stride) == 0u);
		if (!want_this) {
			const uint32_t rem_to_next =
				stride - ((p - opts.harvest_start_pos) % stride);
			const uint32_t n = std::min(chunk_cap, std::min(rem_to_next, n_tokens - p));
			rc = reserve_up_to(p + n - 1u);
			if (rc != 0)
				break;
			std::string cerr;
			rc = run_score_chunk(all_tokens.data() + p, p, n,
			                     opts.base_plan ? opts.base_plan.get() : nullptr,
			                     nullptr, &cerr, nullptr);
			if (rc != 0) {
				set_err(err, cerr.empty() ? "harvest skip forward failed" : cerr);
				break;
			}
			p += n;
			if (opts.on_progress)
				opts.on_progress(p, n_tokens);
			continue;
		}

		rc = reserve_up_to(p);
		if (rc != 0)
			break;
		scope::ScopeStepCapture cap;
		std::string cerr;
		rc = run_score_chunk(all_tokens.data() + p, p, 1u, &cap_plan,
		                     opts.need_logits ? logits_buf.data() : nullptr, &cerr, &cap);
		if (rc != 0) {
			set_err(err, cerr.empty() ? "harvest step forward failed" : cerr);
			break;
		}
		bool all_captured =
			(cap.lens_hidden.size() >= static_cast<size_t>(layers.size()) * rdim) &&
			(cap.lens_captured.size() >= layers.size());
		for (size_t i = 0u; all_captured && i < layers.size(); ++i) {
			if (cap.lens_captured[i] == 0u)
				all_captured = false;
		}
		if (!all_captured) {
			set_err(err, "backend did not capture expected lens_hidden layers");
			rc = -EIO;
			break;
		}
		const float *row_ptr = cap.lens_hidden.data();
		if (rdim != d_model) {
			ScopeCapability *head_scope = head->scope_capability();
			if (!head_scope) {
				rc = -ENOTSUP;
			} else {
				rc = head->bind_thread();
				if (rc == 0)
					rc = head_scope->collapse_hc_hidden(
						cap.lens_hidden.data(),
						static_cast<uint32_t>(layers.size()),
						collapsed.data());
			}
			if (rc != 0) {
				set_err(err, "collapse_hc_hidden failed during harvest");
				break;
			}
			row_ptr = collapsed.data();
		}
		const int32_t next_tok = (p + 1u < n_tokens) ? all_tokens[p + 1u] : -1;
		const bool keep_going = on_token(p, next_tok, row_ptr,
		                                 opts.need_logits ? logits_buf.data() : nullptr);
		p += 1u;
		if (opts.on_progress)
			opts.on_progress(p, n_tokens);
		if (!keep_going)
			break;
	}

	eval.reset_slot0();
	eng_.refresh_kv_pool_stats();
	return rc;
}

int DualGpuEngine::ExecState::project_hidden_to_logits(const float *d_model_rows, uint32_t n_rows,
                                                       float *logits_out, std::string *err)
{
	if (!d_model_rows || !logits_out || n_rows == 0u) {
		set_err(err, "project_hidden_to_logits requires non-null buffers and n_rows > 0");
		return -EINVAL;
	}
	if (has_work()) {
		set_err(err, "engine has active batch work");
		return -EBUSY;
	}
	ComputeBackend *head = ((eng_.opts_.mode == ExecMode::LayerSplit ||
	                         eng_.opts_.mode == ExecMode::PrefillAccel) &&
	                        eng_.secondary_)
	                               ? eng_.secondary_.get()
	                               : eng_.primary_.get();
	int rc = apply_backend_loras(head, eng_.default_active_loras());
	if (rc != 0) {
		set_err(err, "project_hidden_to_logits set_active_loras failed");
		return rc;
	}
	ScopeCapability *head_scope = head->scope_capability();
	if (!head_scope) {
		rc = -ENOTSUP;
	} else {
		rc = head->bind_thread();
		if (rc == 0)
			rc = head_scope->project_hidden_to_logits(d_model_rows, n_rows, logits_out);
	}
	if (rc != 0)
		set_err(err, "project_hidden_to_logits failed (" + std::to_string(rc) + ")");
	return rc;
}

int DualGpuEngine::harvest_hidden_sequence(const std::vector<int32_t> &all_tokens,
                                           const HarvestHiddenOptions &opts,
                                           const HarvestTokenCallback &on_token, std::string *err)
{
	if (!primary_ || !exec_) {
		set_err(err, "engine not initialized");
		return -EINVAL;
	}
	return exec_->harvest_hidden_sequence(all_tokens, opts, on_token, err);
}

int DualGpuEngine::project_hidden_to_logits(const float *d_model_rows, uint32_t n_rows,
                                            float *logits_out, std::string *err)
{
	if (!primary_ || !exec_) {
		set_err(err, "engine not initialized");
		return -EINVAL;
	}
	return exec_->project_hidden_to_logits(d_model_rows, n_rows, logits_out, err);
}

int DualGpuEngine::extract_lm_head_row(int32_t token_id, std::vector<float> &lm_row_out,
                                       std::vector<float> &output_norm_out, std::string *err) const
{
	lm_row_out.clear();
	output_norm_out.clear();
	if (!store_) {
		set_err(err, "engine model store is not initialized");
		return -EINVAL;
	}
	if (token_id < 0 || static_cast<uint32_t>(token_id) >= cfg_.vocab_size) {
		set_err(err, "token_id out of vocabulary range");
		return -EINVAL;
	}
	const TensorView *head = store_->find_tensor("output.weight");
	if (!head && cfg_.tied_embeddings)
		head = store_->find_tensor("token_embd.weight");
	if (!head) {
		set_err(err, "model has no output.weight (and embeddings are not tied)");
		return -ENOENT;
	}

	const uint64_t expected_rows = (cfg_.is_inkling2() && cfg_.inkling2.vocab_padded > 0u)
	                                       ? static_cast<uint64_t>(cfg_.inkling2.vocab_padded)
	                                       : static_cast<uint64_t>(cfg_.vocab_size);
	int rc = validate_weight_matrix(head, cfg_.d_model, expected_rows);
	if (rc != 0) {
		set_err(err, "lm_head tensor validation failed");
		return rc;
	}

	std::vector<std::vector<uint8_t>> plane_scratch;
	WeightBundle bundle{};
	rc = store_->materialize_bundle(*head, plane_scratch, bundle, err);
	if (rc != 0)
		return rc;
	const QuantCpuOps *head_ops = find_quant_cpu_ops(bundle.format);
	if (!head_ops || !head_ops->dequant_row) {
		set_err(err, "unsupported lm_head weight format for row extraction");
		return -ENOTSUP;
	}

	lm_row_out.assign(cfg_.d_model, 0.0f);
	dequant_weight_row(bundle, static_cast<uint64_t>(token_id), cfg_.d_model,
	                   lm_row_out.data());

	/* Only Qwen4Exp mHC omits output_norm.weight; GLM-5.3 and standard/Inkling2 models apply it. */
	const bool uses_output_norm = !(cfg_.has_mhc() && cfg_.mhc_variant == MhcVariant::Qwen4Exp);
	if (uses_output_norm) {
		const TensorView *onorm = store_->find_tensor("output_norm.weight");
		if (onorm) {
			if (onorm->dims[0] != cfg_.d_model || onorm->nelements() != cfg_.d_model) {
				set_err(err, "output_norm.weight shape mismatch");
				return -EINVAL;
			}
			std::vector<std::vector<uint8_t>> norm_scratch;
			WeightBundle norm_bundle{};
			rc = store_->materialize_bundle(*onorm, norm_scratch, norm_bundle, err);
			if (rc != 0)
				return rc;
			const QuantCpuOps *norm_ops = find_quant_cpu_ops(norm_bundle.format);
			if (!norm_ops || !norm_ops->dequant_row) {
				set_err(err, "unsupported output_norm.weight format");
				return -ENOTSUP;
			}
			output_norm_out.assign(cfg_.d_model, 0.0f);
			dequant_weight_row(norm_bundle, 0u, cfg_.d_model, output_norm_out.data());
		}
	}
	return 0;
}

} /* namespace cinder */
