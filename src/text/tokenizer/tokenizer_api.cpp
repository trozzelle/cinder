/*
 * Cinder: text/tokenizer/tokenizer_api.cpp
 */

#include "text/tokenizer/internal/tokenizer_internal.h"
#include "base/log.h"
#include <algorithm>
#include <cerrno>
#include <cstdio>

namespace cinder
{
using namespace cinder::tok_detail;

Tokenizer::Tokenizer(const Tokenizer &other)
    : vocab_(other.vocab_), scores_(other.scores_), token_types_(other.token_types_),
      token_to_id_(other.token_to_id_), merge_ranks_(other.merge_ranks_),
      special_tokens_(other.special_tokens_), special_list_(other.special_list_),
      eos_ids_(other.eos_ids_), bos_id_(other.bos_id_), eos_id_(other.eos_id_),
      cls_id_(other.cls_id_), sep_id_(other.sep_id_), pad_id_(other.pad_id_),
      unk_id_(other.unk_id_), is_wordpiece_(other.is_wordpiece_),
      wp_lowercase_(other.wp_lowercase_), wp_strip_accents_(other.wp_strip_accents_),
      wp_handle_chinese_(other.wp_handle_chinese_),
      wp_gguf_phantom_space_(other.wp_gguf_phantom_space_), wp_prefix_(other.wp_prefix_),
      wp_max_word_chars_(other.wp_max_word_chars_), is_gpt2_(other.is_gpt2_),
      pre_o200k_(other.pre_o200k_), add_bos_default_(other.add_bos_default_),
      chat_template_(other.chat_template_), compiled_template_(other.compiled_template_),
      template_source_(other.template_source_),
      runtime_fallback_warned_(std::make_shared<std::atomic<bool>>(false)),
      qwen_xml_json_scalars_(other.qwen_xml_json_scalars_), special_start_(other.special_start_)
{
}

Tokenizer &Tokenizer::operator=(const Tokenizer &other)
{
	if (this == &other)
		return *this;
	vocab_ = other.vocab_;
	scores_ = other.scores_;
	token_types_ = other.token_types_;
	token_to_id_ = other.token_to_id_;
	merge_ranks_ = other.merge_ranks_;
	special_tokens_ = other.special_tokens_;
	special_list_ = other.special_list_;
	eos_ids_ = other.eos_ids_;
	bos_id_ = other.bos_id_;
	eos_id_ = other.eos_id_;
	cls_id_ = other.cls_id_;
	sep_id_ = other.sep_id_;
	pad_id_ = other.pad_id_;
	unk_id_ = other.unk_id_;
	is_wordpiece_ = other.is_wordpiece_;
	wp_lowercase_ = other.wp_lowercase_;
	wp_strip_accents_ = other.wp_strip_accents_;
	wp_handle_chinese_ = other.wp_handle_chinese_;
	wp_gguf_phantom_space_ = other.wp_gguf_phantom_space_;
	wp_prefix_ = other.wp_prefix_;
	wp_max_word_chars_ = other.wp_max_word_chars_;
	is_gpt2_ = other.is_gpt2_;
	pre_o200k_ = other.pre_o200k_;
	add_bos_default_ = other.add_bos_default_;
	chat_template_ = other.chat_template_;
	compiled_template_ = other.compiled_template_;
	template_source_ = other.template_source_;
	runtime_fallback_warned_ = std::make_shared<std::atomic<bool>>(false);
	qwen_xml_json_scalars_ = other.qwen_xml_json_scalars_;
	special_start_ = other.special_start_;
	return *this;
}

void Tokenizer::set_chat_template(std::string tmpl)
{
	chat_template_ = std::move(tmpl);
	qwen_xml_json_scalars_ = template_renders_json_scalar_args(chat_template_);
	compiled_template_ = JinjaTemplate();
	template_source_ = ChatTemplateSource::Builtin;
	runtime_fallback_warned_ = std::make_shared<std::atomic<bool>>(false);
	if (chat_template_.empty() || chat_template_.find("messages") == std::string::npos)
		return;
	std::string cerr;
	if (JinjaTemplate::compile(chat_template_, compiled_template_, &cerr) == 0) {
		template_source_ = ChatTemplateSource::Embedded;
	} else {
		CINDER_LOG_WARN("tokenizer",
		                "failed to compile embedded chat_template (%s); falling back to "
		                "built-in renderer",
		                cerr.c_str());
		compiled_template_ = JinjaTemplate();
		template_source_ = ChatTemplateSource::Builtin;
	}
}

int Tokenizer::load_chat_template_file(const std::string &path, std::string *err)
{
	constexpr size_t kMaxTemplateFileBytes = 1024u * 1024u;
	if (path.empty()) {
		if (err)
			*err = "chat template file path is empty";
		return -EINVAL;
	}
	FILE *fp = std::fopen(path.c_str(), "rb");
	if (!fp) {
		if (err)
			*err = "failed to open chat template file '" + path + "'";
		return -ENOENT;
	}
	std::string content;
	char buf[4096];
	for (;;) {
		const size_t n = std::fread(buf, 1u, sizeof(buf), fp);
		if (n > 0u) {
			if (content.size() + n > kMaxTemplateFileBytes) {
				std::fclose(fp);
				if (err)
					*err = "chat template file exceeds 1 MiB limit: '" + path +
					       "'";
				return -E2BIG;
			}
			content.append(buf, n);
		}
		if (n < sizeof(buf)) {
			if (std::ferror(fp)) {
				std::fclose(fp);
				if (err)
					*err = "failed to read chat template file '" + path + "'";
				return -EIO;
			}
			break;
		}
	}
	std::fclose(fp);

	JinjaTemplate compiled;
	std::string cerr;
	int rc = JinjaTemplate::compile(content, compiled, &cerr);
	if (rc != 0) {
		if (err)
			*err = "invalid Jinja2 chat template in '" + path + "': " + cerr;
		return rc;
	}
	chat_template_ = std::move(content);
	qwen_xml_json_scalars_ = template_renders_json_scalar_args(chat_template_);
	compiled_template_ = std::move(compiled);
	template_source_ = ChatTemplateSource::File;
	runtime_fallback_warned_ = std::make_shared<std::atomic<bool>>(false);
	return 0;
}
void Tokenizer::index_special_tokens()
{
	std::sort(special_list_.begin(), special_list_.end(),
	          [](const std::string &a, const std::string &b) {
			  if (a.size() != b.size())
				  return a.size() > b.size();
			  return a < b;
		  });
	special_start_.fill(false);
	for (const std::string &sp : special_list_) {
		if (!sp.empty())
			special_start_[static_cast<unsigned char>(sp[0])] = true;
	}
}

size_t Tokenizer::match_special(const std::string &text, size_t pos, int32_t &id) const
{
	if (!special_start_[static_cast<unsigned char>(text[pos])])
		return 0u;
	for (const std::string &sp : special_list_) {
		if (sp.size() <= text.size() - pos && text.compare(pos, sp.size(), sp) == 0) {
			id = special_tokens_.at(sp);
			return sp.size();
		}
	}
	return 0u;
}

} /* namespace cinder */
