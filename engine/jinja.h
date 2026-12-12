/*
 * Cinder Tier 1E-1: engine/jinja.h
 *
 * Zero-dependency C++20 taint-tracking Jinja2 chat-template engine.
 * Compiles Hugging Face / GGUF chat templates once into an immutable AST and
 * renders directly into ChatSegment runs so client-controlled values (messages,
 * tools, chat_template_kwargs) stay marked special == false and can never inject
 * special/control token IDs into the tokenizer.
 */
#ifndef CINDER_ENGINE_JINJA_H
#define CINDER_ENGINE_JINJA_H

#include "json.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace cinder {

struct ChatSegment;

struct JinjaLimits {
	uint32_t max_ast_depth    = 64u;
	uint32_t max_call_depth   = 32u;
	uint64_t max_eval_steps   = 2000000ull;
	size_t   max_output_bytes = 16u * 1024u * 1024u;
};

struct JinjaContext {
	JsonValue   messages;                     /* array of normalized message objects (untrusted) */
	JsonValue   tools;                        /* array or null (untrusted) */
	bool        add_generation_prompt = true;
	bool        enable_thinking       = true;
	std::string bos_token;                    /* trusted */
	std::string eos_token;                    /* trusted */
	std::string unk_token;                    /* trusted */
	std::string pad_token;                    /* trusted */
	JsonValue   extra_kwargs;                 /* object from chat_template_kwargs (untrusted) */
};

class JinjaTemplate {
public:
	JinjaTemplate();
	~JinjaTemplate();
	JinjaTemplate(const JinjaTemplate &) = delete;
	JinjaTemplate &operator=(const JinjaTemplate &) = delete;
	JinjaTemplate(JinjaTemplate &&) noexcept;
	JinjaTemplate &operator=(JinjaTemplate &&) noexcept;

	/*
	 * Lex and parse a Jinja2 chat template into an immutable AST.
	 * Returns 0 on success, -EINVAL on syntax error or AST depth overflow.
	 */
	static int compile(std::string_view source,
			   JinjaTemplate &out,
			   std::string *err = nullptr,
			   const JinjaLimits &limits = {});

	bool               valid() const;
	const std::string &source() const { return source_; }

	/*
	 * Evaluate the compiled template into ChatSegment runs preserving trusted
	 * vs. untrusted provenance.
	 * Returns:
	 *   0       on success
	 *  -EINVAL  on runtime error or explicit raise_exception(...)
	 *           (out_raised_exception is set true when raise_exception() triggered)
	 *  -E2BIG   when max_eval_steps, max_call_depth, or max_output_bytes is exceeded
	 */
	int render(const JinjaContext &ctx,
		   std::vector<ChatSegment> &out,
		   std::string *err = nullptr,
		   bool *out_raised_exception = nullptr,
		   const JinjaLimits &limits = {}) const;

private:
	struct Program;
	std::string              source_;
	std::shared_ptr<Program> prog_;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_JINJA_H */
