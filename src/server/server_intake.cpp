/*
 * Cinder server: unified generation intake, sampling validation, grammar, and thinking constraints.
 */
#include "server/internal/server_impl.h"
#include "modalities/audio/audio_decode.h"
#include "modalities/vision/vision_preprocess.h"
#include "server/media_ingest.h"
#include "server/routes/server_anthropic.h"
#include "server/routes/server_ollama.h"
#include "server/routes/server_openai.h"
#include "text/grammar_gbnf.h"
#include "text/sampling.h"
#include "text/thinking_budget.h"
#include "text/tool_call.h"
#include <algorithm>
#include <cctype>
#include <cerrno>

namespace cinder
{
using namespace server_internal;

namespace
{
void check_scope_headers_for_multi_choice(
	const std::unordered_map<std::string, std::string> &headers, bool peer_is_loopback,
	scope::ScopeHookError &scope_err)
{
	const scope::ScopeRequestHeaders hdrs = scope::parse_scope_headers(headers);
	const bool has_steer = hdrs.has_steer && !hdrs.steer.empty();
	const bool has_edit = hdrs.has_edit && !hdrs.edit.empty();
	if (has_steer || has_edit) {
		std::string hdr_err;
		if (!peer_is_loopback ||
		    !scope::validate_scope_request_headers(headers, &hdr_err)) {
			scope_err.http_status = 403;
			scope_err.detail =
				!peer_is_loopback ? "scope steering is loopback-only" : hdr_err;
			return;
		}
		scope_err.http_status = 400;
		scope_err.detail =
			"X-Scope-Steer and X-Scope-Edit headers are not supported when n > 1";
		return;
	}
	if (hdrs.trace) {
		scope_err.http_status = 400;
		scope_err.detail = "X-Scope-Trace is not supported when n > 1";
	}
}

int build_request_grammar(bool tools_active, ToolCallFormat fmt, ToolFormatVariant variant,
                          const std::vector<ToolFunction> &tools, const ToolChoice &choice,
                          bool parallel, const ResponseFormat &rf, const GrammarRootOptions &root,
                          std::shared_ptr<const Grammar> &out, std::string &err)
{
	out.reset();
	const bool forced = tools_active && (choice.mode == ToolChoiceMode::Required ||
	                                     choice.mode == ToolChoiceMode::Function);
	const bool wants_json = rf.kind != OpenAiResponseFormat::Kind::Text;
	if (!forced && !wants_json)
		return 0;
	auto g = std::make_shared<Grammar>();
	int rc = 0;
	if (tools_active) {
		ToolGrammarSpec spec;
		spec.fmt = fmt;
		spec.variant = variant;
		spec.tools = &tools;
		spec.choice = choice;
		spec.parallel = parallel;
		spec.allow_json_content = !forced;
		spec.content_schema =
			rf.kind == OpenAiResponseFormat::Kind::JsonSchema ? rf.schema : nullptr;
		spec.root = root;
		rc = build_tool_call_grammar(spec, *g, &err);
	} else if (rf.kind == OpenAiResponseFormat::Kind::JsonObject) {
		rc = build_json_object_grammar(*g, &err, root);
	} else {
		rc = build_json_schema_grammar(*rf.schema, *g, &err, root);
	}
	if (rc != 0) {
		if (err.empty())
			err = "invalid response_format or tool parameter schema";
		return rc;
	}
	out = std::move(g);
	return 0;
}

int apply_sampler_fields(const OpenAiSamplerFields &f, const EngineOptions &defaults,
                         uint32_t vocab_size, GenerateRequest &req, std::string &err)
{
	req.min_p = f.min_p;
	req.typical_p = f.typical_p;
	req.repeat_penalty = f.repeat_penalty;
	req.repeat_last_n = f.repeat_last_n;
	req.xtc_probability = f.xtc_probability;
	req.xtc_threshold = f.xtc_threshold;
	req.dry_multiplier = f.dry_multiplier;
	req.dry_base = f.dry_base;
	req.dry_allowed_length = f.dry_allowed_length;
	req.dry_penalty_last_n = f.dry_penalty_last_n;
	req.dry_sequence_breakers = f.dry_sequence_breakers;
	req.has_dry_sequence_breakers = f.has_dry_sequence_breakers;

	SamplingPenalties pen;
	pen.frequency_penalty = req.frequency_penalty;
	pen.presence_penalty = req.presence_penalty;
	pen.repeat_penalty = f.repeat_penalty > 0.0f ? f.repeat_penalty : defaults.repeat_penalty;
	pen.repeat_last_n = f.repeat_last_n >= -1 ? f.repeat_last_n : defaults.repeat_last_n;
	pen.dry_multiplier = f.dry_multiplier >= 0.0f ? f.dry_multiplier : defaults.dry_multiplier;
	pen.dry_base = f.dry_base > 0.0f ? f.dry_base : defaults.dry_base;
	pen.dry_allowed_length = f.dry_allowed_length != UINT32_MAX ? f.dry_allowed_length
	                                                            : defaults.dry_allowed_length;
	pen.dry_penalty_last_n =
		f.dry_penalty_last_n >= -1 ? f.dry_penalty_last_n : defaults.dry_penalty_last_n;
	pen.dry_sequence_breakers = f.has_dry_sequence_breakers ? f.dry_sequence_breakers
	                                                        : defaults.dry_sequence_breakers;
	if (validate_sampling_penalties(pen, vocab_size, &err) != 0)
		return -EINVAL;

	SamplingFilters filt = sampling_filters_from_options(defaults);
	if (req.temperature >= 0.0f)
		filt.temperature = req.temperature;
	if (req.top_p > 0.0f)
		filt.top_p = req.top_p;
	if (f.min_p >= 0.0f)
		filt.min_p = f.min_p;
	if (f.typical_p > 0.0f)
		filt.typical_p = f.typical_p;
	if (f.xtc_probability >= 0.0f)
		filt.xtc_probability = f.xtc_probability;
	if (f.xtc_threshold >= 0.0f)
		filt.xtc_threshold = f.xtc_threshold;
	return validate_sampling_filters(filt, &err);
}
} /* namespace */

std::shared_ptr<const TokenTrie> CinderServer::token_trie()
{
	std::lock_guard<std::mutex> lk(trie_mu_);
	if (!token_trie_)
		token_trie_ = TokenTrie::build(engine_.tokenizer());
	return token_trie_;
}

std::shared_ptr<const ThinkingTokenIds> CinderServer::thinking_ids()
{
	std::lock_guard<std::mutex> lk(trie_mu_);
	if (!thinking_ids_)
		thinking_ids_ = std::make_shared<const ThinkingTokenIds>(
			resolve_thinking_token_ids(engine_.tokenizer()));
	return thinking_ids_;
}

int CinderServer::resolve_thinking_plan(int32_t explicit_budget, std::string_view effort,
                                        bool enable_thinking, ThinkingPlan &plan,
                                        std::string &err) const
{
	plan = ThinkingPlan{};
	plan.strict_thinking = opts_.strict_thinking;
	plan.max_thinking_tokens = opts_.thinking_token_budget;
	if (explicit_budget >= 0) {
		plan.max_thinking_tokens = explicit_budget;
	} else if (!effort.empty()) {
		const ReasoningEffortResolution r = resolve_reasoning_effort(effort);
		if (!r.valid) {
			err = "reasoning effort must be one of none, minimal, low, medium, high";
			return 400;
		}
		plan.max_thinking_tokens = r.budget_tokens;
		plan.strict_thinking = plan.strict_thinking || r.strict_thinking;
	}
	/* Strict mode: with thinking off and no explicit per-request budget/effort, forbid <think> even when a server default budget is set. */
	if (plan.strict_thinking && !enable_thinking && explicit_budget < 0 && effort.empty())
		plan.max_thinking_tokens = 0;
	return 0;
}

std::shared_ptr<TokenConstraint>
CinderServer::compose_thinking_constraint(const ThinkingPlan &plan, bool enable_thinking,
                                          const std::vector<int32_t> &prompt_ids,
                                          std::shared_ptr<TokenConstraint> inner)
{
	if (!(plan.max_thinking_tokens >= 0 || (plan.strict_thinking && !enable_thinking)))
		return inner;
	const std::shared_ptr<const ThinkingTokenIds> ids = thinking_ids();
	if (ids->open_ids.empty() && ids->close_ids.empty())
		return inner; /* the model has no <think> tags: nothing to budget */

	ThinkingBudgetConfig cfg;
	cfg.max_thinking_tokens = plan.max_thinking_tokens;
	cfg.strict_thinking = plan.strict_thinking;
	cfg.open_think_ids = ids->open_ids;
	cfg.close_think_ids = ids->close_ids;
	cfg.leading_whitespace = ids->leading_whitespace;
	/* The chat template may have opened the block already: the prompt then ends with <think> (and whitespace). */
	if (enable_thinking && !ids->open_ids.empty()) {
		size_t end = prompt_ids.size();
		while (end > 0u && ids->leading_whitespace.count(prompt_ids[end - 1u]) != 0u)
			end--;
		const size_t n = ids->open_ids.size();
		cfg.prompt_prefilled_think =
			end >= n &&
			std::equal(ids->open_ids.begin(), ids->open_ids.end(),
		                   prompt_ids.begin() + static_cast<ptrdiff_t>(end - n));
	}
	return std::make_shared<ThinkingBudgetConstraint>(std::move(cfg), std::move(inner));
}

bool CinderServer::acquire_ready_inference_lease(int fd, EngineLease &lease,
                                                 const http::HttpReplyContext &reply_ctx,
                                                 ApiErrorStyle style)
{
	auto reject = [&](int code, const std::string &msg, const char *openai_type) {
		if (style == ApiErrorStyle::Anthropic)
			send_anthropic_error(fd, code, msg, reply_ctx);
		else if (style == ApiErrorStyle::Ollama)
			send_ollama_error(fd, code, msg, reply_ctx);
		else
			send_json_error(fd, code, msg, reply_ctx, openai_type);
	};
	/* The lease keeps the engine resident until the caller's handler returns: handlers read its tokenizer and
	 * config throughout, and the idle release never unloads an engine that is leased. A dormant engine is woken
	 * first and the request waits for the reload. */
	if (!acquire_engine_lease(lease, /*wake=*/true)) {
		reject(503, lease_failure_reason(), "service_unavailable");
		return false;
	}
	if (audio_capable_.load(std::memory_order_acquire)) {
		reject(400,
		       "loaded model is a speech-to-text model (use /v1/audio/transcriptions or "
		       "/v1/audio/translations)",
		       "invalid_request_error");
		return false;
	}
	if (tts_capable_.load(std::memory_order_acquire)) {
		reject(400, "loaded model is a text-to-speech model (use /v1/audio/speech)",
		       "invalid_request_error");
		return false;
	}
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		if (exclusive_lease_active_) {
			reject(503,
			       exclusive_pause_reason_.empty()
			               ? "server is paused for an exclusive scope job"
			               : exclusive_pause_reason_,
			       "service_unavailable");
			return false;
		}
	}
	return true;
}

bool CinderServer::parse_ready_json_request(int fd, const std::string &body, JsonValue &out,
                                            EngineLease &lease,
                                            const http::HttpReplyContext &reply_ctx,
                                            ApiErrorStyle style)
{
	auto reject = [&](int code, const std::string &msg, const char *openai_type) {
		if (style == ApiErrorStyle::Anthropic)
			send_anthropic_error(fd, code, msg, reply_ctx);
		else if (style == ApiErrorStyle::Ollama)
			send_ollama_error(fd, code, msg, reply_ctx);
		else
			send_json_error(fd, code, msg, reply_ctx, openai_type);
	};
	if (!acquire_ready_inference_lease(fd, lease, reply_ctx, style))
		return false;
	std::string perr;
	JsonParseOptions po;
	po.preserve_key_order =
		true; /* tool schemas / response_format property order is significant */
	if (json_parse(body, out, &perr, po) != 0 || !out.is_object()) {
		reject(400, perr.empty() ? "invalid JSON body" : perr, "invalid_request_error");
		return false;
	}
	return true;
}

namespace
{

/* The sampler options of an Ollama request, applied over the engine defaults (every unset one stays the sentinel). */
void apply_ollama_options(const OllamaOptions &o, GenerateRequest &req)
{
	req.min_p = o.min_p;
	req.typical_p = o.typical_p;
	req.repeat_penalty = o.repeat_penalty;
	req.repeat_last_n = o.repeat_last_n;
	req.xtc_probability = o.xtc_probability;
	req.xtc_threshold = o.xtc_threshold;
	req.dry_multiplier = o.dry_multiplier;
	req.dry_base = o.dry_base;
	req.dry_allowed_length = o.dry_allowed_length;
	req.dry_penalty_last_n = o.dry_penalty_last_n;
	req.dry_sequence_breakers = o.dry_sequence_breakers;
	req.has_dry_sequence_breakers = o.has_dry_sequence_breakers;
	req.presence_penalty = o.presence_penalty;
	req.frequency_penalty = o.frequency_penalty;
	req.seed = o.seed;
	req.has_seed = o.has_seed;
}

/* True when the rendered prompt ends inside an open <think> block (the template prefilled it). */
bool prompt_ends_in_open_think(const Tokenizer &tok, const std::vector<int32_t> &ids)
{
	constexpr std::string_view kOpen = "<think>";
	std::string tail;
	for (size_t i = ids.size() > 4u ? ids.size() - 4u : 0u; i < ids.size(); i++)
		tail += tok.decode_token(ids[i]);
	while (!tail.empty() && std::isspace(static_cast<unsigned char>(tail.back())))
		tail.pop_back();
	return tail.size() >= kOpen.size() &&
	       tail.compare(tail.size() - kOpen.size(), kOpen.size(), kOpen) == 0;
}

} /* namespace */

int CinderServer::prepare_generation_intake(const GenerationIntakeSpec &spec,
                                            PreparedGenerationIntake &out, std::string &err)
{
	out.jobs.clear();
	out.constraints.clear();
	out.grammar.reset();
	out.scope_err = scope::ScopeHookError{};
	out.scope_guard = scope::ScopeServer::RequestHookGuard{};
	out.split_reasoning = reasoning_enabled_for_model() && spec.enable_thinking;

	const std::vector<ToolFunction> no_tools;
	const std::vector<ToolFunction> &tools = spec.tools ? *spec.tools : no_tools;
	const ResolvedToolFormat resolved_tool = resolve_tool_call_format(
		opts_.tool_call_parser, engine_.tokenizer().chat_template(), engine_.tokenizer(),
		engine_.config().arch);
	out.tool_format = resolved_tool.format;
	out.tools_active = !tools.empty() && spec.tool_choice.mode != ToolChoiceMode::None;
	if (out.tools_active && out.tool_format == ToolCallFormat::None) {
		err = "tool calling is not supported for this model's chat template";
		return 400;
	}
	if (!spec.gbnf_grammar.empty()) {
		if (spec.format.kind != OpenAiResponseFormat::Kind::Text) {
			err = "'grammar' cannot be combined with non-text 'response_format'";
			return 400;
		}
		if (out.tools_active) {
			err = "'grammar' cannot be combined with active 'tools'";
			return 400;
		}
	}

	/* With reasoning enabled the answer may follow one <think>...</think> block, which the grammar admits. */
	GrammarRootOptions root_opts;
	if (out.split_reasoning) {
		root_opts.optional_block_open = "<think>";
		root_opts.optional_block_close = "</think>";
	}
	std::shared_ptr<const Grammar> grammar;
	if (!spec.gbnf_grammar.empty()) {
		auto g = std::make_shared<Grammar>();
		GbnfCompileOptions gopts;
		gopts.root = root_opts;
		if (build_gbnf_grammar(spec.gbnf_grammar, *g, &err, gopts) != 0)
			return 400;
		grammar = std::move(g);
	} else if (build_request_grammar(out.tools_active, out.tool_format, resolved_tool.variant,
	                                 tools, spec.tool_choice, spec.parallel_tool_calls,
	                                 spec.format, root_opts, grammar, err) != 0) {
		return 400;
	}
	out.grammar = grammar;

	GenerateRequest base_req;
	base_req.prompt_cache_key = spec.prompt_cache_key;
	base_req.preferred_slot = spec.preferred_slot;
	if (spec.openai_sampling) {
		const OpenAiSamplingControls &sc = *spec.openai_sampling;
		base_req.max_tokens = sc.max_tokens;
		base_req.temperature = sc.temperature;
		base_req.top_p = sc.top_p;
		base_req.top_k = sc.top_k;
		base_req.seed = sc.seed;
		base_req.has_seed = sc.has_seed;
		base_req.stop_strings = sc.stop_strings;
		base_req.frequency_penalty = sc.frequency_penalty;
		base_req.presence_penalty = sc.presence_penalty;
		base_req.logit_bias = sc.logit_bias;
		base_req.include_logprobs = sc.include_logprobs;
		base_req.top_logprobs = sc.top_logprobs;
		if (validate_logprobs_request(base_req.include_logprobs, base_req.top_logprobs,
		                              &err) != 0)
			return 400;
		if (apply_sampler_fields(sc.samplers, opts_.engine, engine_.config().vocab_size,
		                         base_req, err) != 0)
			return 400;
	} else {
		base_req.max_tokens =
			spec.max_tokens != 0u
				? spec.max_tokens
				: (opts_.engine.max_tokens > 0u ? opts_.engine.max_tokens : 256u);
		base_req.temperature = spec.temperature;
		base_req.top_p = spec.top_p;
		base_req.top_k = spec.top_k;
		if (spec.stop_sequences)
			base_req.stop_strings = *spec.stop_sequences;
		if (spec.samplers &&
		    apply_sampler_fields(*spec.samplers, opts_.engine, engine_.config().vocab_size,
		                         base_req, err) != 0)
			return 400;
	}
	if (spec.ollama_options)
		apply_ollama_options(*spec.ollama_options, base_req);

	ThinkingPlan thinking;
	if (spec.apply_thinking_budget) {
		if (spec.has_thinking_override) {
			thinking.max_thinking_tokens = spec.thinking_budget_tokens;
			thinking.strict_thinking = spec.strict_thinking_override;
		} else if (const int code = resolve_thinking_plan(
				   spec.thinking_budget_tokens, spec.reasoning_effort,
				   spec.enable_thinking, thinking, err);
		           code != 0) {
			return code;
		}
	}

	const bool has_images = spec.images && !spec.images->empty();
	const bool has_videos = spec.videos && !spec.videos->empty();
	const bool has_audios = spec.audios && !spec.audios->empty();
	if ((has_images || has_videos) && !engine_.has_vision()) {
		err = kNoVisionMessage;
		return 400;
	}
	if (has_audios && !engine_.has_audio_vlm()) {
		err = kNoAudioVlmMessage;
		return 400;
	}
	uint32_t sys_prefix_len = 0u;
	if (spec.raw_prompt) {
		const bool add_bos =
			spec.raw_add_bos && engine_.tokenizer().should_add_bos(*spec.raw_prompt);
		base_req.prompt_ids = engine_.tokenizer().encode(*spec.raw_prompt, add_bos);
		if (has_images) {
			const int32_t img_tok =
				image_placeholder_id(engine_.tokenizer(), engine_.vision_config());
			if (img_tok < 0) {
				err = "image placeholder token not found in vocabulary";
				return 400;
			}
			auto &ids = base_req.prompt_ids;
			if (std::find(ids.begin(), ids.end(), img_tok) == ids.end()) {
				const size_t at =
					!ids.empty() && ids[0] == engine_.tokenizer().bos_id() ? 1u
											       : 0u;
				ids.insert(ids.begin() + static_cast<std::ptrdiff_t>(at),
				           spec.images->size(), img_tok);
			}
		}
	} else if (!spec.messages ||
	           engine_.tokenizer().format_messages(engine_.config().arch, *spec.messages, true,
	                                               spec.enable_thinking, base_req.prompt_ids,
	                                               &sys_prefix_len,
	                                               out.tools_active ? spec.chat_tools : nullptr,
	                                               spec.chat_template_kwargs, &err) != 0) {
		if (err.empty())
			err = "failed to render chat template";
		return 400;
	}
	base_req.prefix_checkpoint_pos = sys_prefix_len;
	if (has_images || has_videos) {
		std::vector<DecodedImage> empty_imgs;
		std::vector<VisionDetailLevel> empty_img_d;
		std::vector<DecodedVideo> empty_vids;
		std::vector<VisionDetailLevel> empty_vid_d;
		auto &imgs = spec.images ? *spec.images : empty_imgs;
		auto &img_d = spec.image_details ? *spec.image_details : empty_img_d;
		auto &vids = spec.videos ? *spec.videos : empty_vids;
		auto &vid_d = spec.video_details ? *spec.video_details : empty_vid_d;
		if (attach_media(engine_.tokenizer(), engine_.vision_config(), imgs, img_d, vids,
		                 vid_d, base_req, err) != 0)
			return 400;
	}
	if (has_audios) {
		if (attach_vlm_audio(engine_.tokenizer(), engine_.audio_vlm_config(), *spec.audios,
		                     base_req, err) != 0)
			return 400;
	}
	if (base_req.prompt_ids.empty()) {
		err = "formatted prompt is empty";
		return 400;
	}
	if (base_req.prompt_ids.size() > engine_.options().context_len) {
		err = "prompt is too long: " + std::to_string(base_req.prompt_ids.size()) +
		      " tokens exceed the server context_len (" +
		      std::to_string(engine_.options().context_len) + ")";
		return 400;
	}
	if (base_req.prompt_ids.size() > engine_.effective_kv_seq_limit()) {
		err = "prompt is too long: " + std::to_string(base_req.prompt_ids.size()) +
		      " tokens exceed the --kv-pool-tokens capacity (" +
		      std::to_string(engine_.effective_kv_seq_limit()) + ")";
		return 400;
	}
	if (spec.lora_json) {
		if (const int lcode = parse_request_lora_selection(*spec.lora_json, base_req, err);
		    lcode != 0)
			return lcode;
	} else if (spec.preparsed_loras) {
		base_req.loras = *spec.preparsed_loras;
		base_req.has_explicit_loras = spec.preparsed_has_explicit_loras;
	}

	const uint32_t n_choices = std::max<uint32_t>(1u, spec.n);
	if (spec.has_prediction && n_choices == 1u && !spec.prediction_text.empty()) {
		auto pred_ids =
			engine_.tokenizer().encode(std::string(spec.prediction_text), false);
		if (pred_ids.size() > engine_.options().context_len)
			pred_ids.resize(engine_.options().context_len);
		base_req.prediction_ids = std::move(pred_ids);
		if (out.split_reasoning) {
			auto close_ids = engine_.tokenizer().encode("</think>", false);
			if (close_ids.size() == 1u && close_ids[0] >= 0)
				base_req.prediction_think_close_id = close_ids[0];
		}
	}

	out.jobs.reserve(n_choices);
	out.constraints.reserve(n_choices);
	for (uint32_t ci = 0u; ci < n_choices; ci++) {
		auto jptr = std::make_shared<PendingJob>();
		jptr->req = base_req;
		if (n_choices > 1u) {
			jptr->req.has_seed = true;
			const uint64_t seed_base =
				base_req.has_seed ? base_req.seed
						  : (opts_.engine.seed ^
			                             (spec.request_seq * 0x9E3779B97F4A7C15ULL));
			jptr->req.seed = seed_base + static_cast<uint64_t>(ci);
			if (ci > 0u)
				jptr->req.preferred_slot = -1;
		}
		jptr->req.cancel_flag = &jptr->cancel_flag;
		std::shared_ptr<GrammarConstraint> gc;
		if (grammar)
			gc = std::make_shared<GrammarConstraint>(grammar, token_trie());
		if (spec.apply_thinking_budget) {
			if (spec.has_thinking_override) {
				if (reasoning_enabled_for_model() &&
				    (thinking.max_thinking_tokens >= 0 ||
				     (thinking.strict_thinking && !spec.enable_thinking))) {
					const std::shared_ptr<const ThinkingTokenIds> ids =
						thinking_ids();
					ThinkingBudgetConfig cfg;
					cfg.max_thinking_tokens =
						(thinking.strict_thinking && !spec.enable_thinking)
							? 0
							: thinking.max_thinking_tokens;
					cfg.strict_thinking =
						thinking.strict_thinking && !spec.enable_thinking;
					cfg.prompt_prefilled_think = prompt_ends_in_open_think(
						engine_.tokenizer(), jptr->req.prompt_ids);
					cfg.open_think_ids = ids->open_ids;
					cfg.close_think_ids = ids->close_ids;
					cfg.leading_whitespace = ids->leading_whitespace;
					auto wrapped = std::make_shared<ThinkingBudgetConstraint>(
						std::move(cfg), gc);
					if (wrapped->active())
						jptr->req.constraint = std::move(wrapped);
					else
						jptr->req.constraint = gc;
				} else {
					jptr->req.constraint = gc;
				}
			} else {
				jptr->req.constraint = compose_thinking_constraint(
					thinking, spec.enable_thinking, jptr->req.prompt_ids, gc);
			}
		} else {
			jptr->req.constraint = gc;
		}
		out.constraints.push_back(std::move(gc));
		out.jobs.push_back(std::move(jptr));
	}

	if (scope_server_ && spec.headers) {
		if (n_choices == 1u) {
			out.scope_guard = scope_server_->attach_request_hooks(
				*spec.headers, model_alias_, engine_.tokenizer(), out.jobs[0]->req,
				out.jobs[0]->on_scope_prefill, out.jobs[0]->on_scope_token,
				http::is_loopback_peer(spec.client_fd), &out.scope_err);
		} else {
			check_scope_headers_for_multi_choice(*spec.headers,
			                                     http::is_loopback_peer(spec.client_fd),
			                                     out.scope_err);
		}
		if (out.scope_err.http_status != 0) {
			err = out.scope_err.detail;
			return out.scope_err.http_status;
		}
	}
	return 0;
}

} /* namespace cinder */
