/*
 * Cinder: text/jinja/program.cpp
 */
#include "text/jinja/internal/jinja_runtime.h"

#include <cerrno>

namespace cinder
{

using namespace jinja_internal;

struct JinjaTemplate::Program {
	std::vector<StmtPtr> stmts;
};

JinjaTemplate::JinjaTemplate() = default;
JinjaTemplate::~JinjaTemplate() = default;
JinjaTemplate::JinjaTemplate(const JinjaTemplate &) = default;
JinjaTemplate &JinjaTemplate::operator=(const JinjaTemplate &) = default;
JinjaTemplate::JinjaTemplate(JinjaTemplate &&) noexcept = default;
JinjaTemplate &JinjaTemplate::operator=(JinjaTemplate &&) noexcept = default;

bool JinjaTemplate::valid() const
{
	return prog_ != nullptr;
}

int JinjaTemplate::compile(std::string_view source, JinjaTemplate &out, std::string *err,
                           const JinjaLimits &limits)
{
	out = JinjaTemplate();
	std::vector<TplChunk> chunks;
	int rc = lex_template(source, chunks, err);
	if (rc != 0)
		return rc;

	auto prog = std::make_shared<Program>();
	TemplateParser tp(chunks, limits.max_ast_depth, err);
	std::string unused_kw;
	std::vector<Tok> unused_toks;
	rc = tp.parse_block(prog->stmts, {}, unused_kw, unused_toks, 0u);
	if (rc != 0)
		return rc;

	out.source_.assign(source.data(), source.size());
	out.prog_ = std::move(prog);
	return 0;
}

int JinjaTemplate::render(const JinjaContext &ctx, std::vector<ChatSegment> &out, std::string *err,
                          bool *out_raised_exception, const JinjaLimits &limits) const
{
	out.clear();
	if (out_raised_exception)
		*out_raised_exception = false;
	if (!prog_) {
		set_err(err, "JinjaTemplate is not compiled");
		return -EINVAL;
	}

	Evaluator ev(limits, err, out_raised_exception);

	/* Extra kwargs first (untrusted), then re-register built-ins and core variables so client
	 * chat_template_kwargs can never clobber built-ins or trusted template globals. */
	if (ctx.extra_kwargs.is_object()) {
		for (const std::string *k : ctx.extra_kwargs.ordered_keys()) {
			const JsonValue *v = ctx.extra_kwargs.find(*k);
			if (v)
				ev.set_global(*k, from_json_untrusted(*v));
		}
	}
	ev.register_builtins();

	ev.set_global("messages", ctx.messages.is_array() ? from_json_untrusted(ctx.messages)
	                                                  : JinjaVal::make_list());
	if (ctx.tools.is_array() && !ctx.tools.as_array().empty())
		ev.set_global("tools", from_json_untrusted(ctx.tools));
	else
		ev.set_global("tools", JinjaVal::make_none());

	ev.set_global("add_generation_prompt", JinjaVal::make_bool(ctx.add_generation_prompt));
	/* Respect enable_thinking override if extra_kwargs explicitly supplied it, else use ctx.enable_thinking. */
	if (!ctx.extra_kwargs.is_object() || !ctx.extra_kwargs.find("enable_thinking"))
		ev.set_global("enable_thinking", JinjaVal::make_bool(ctx.enable_thinking));

	/* Tokenizer control tokens are trusted (special = true). */
	ev.set_global("bos_token", JinjaVal::make_string(ctx.bos_token, true));
	ev.set_global("eos_token", JinjaVal::make_string(ctx.eos_token, true));
	ev.set_global("unk_token", JinjaVal::make_string(ctx.unk_token, true));
	ev.set_global("pad_token", JinjaVal::make_string(ctx.pad_token, true));

	return ev.run(prog_->stmts, out);
}

} /* namespace cinder */
