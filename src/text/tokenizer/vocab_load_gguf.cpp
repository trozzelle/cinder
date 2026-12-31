/*
 * Cinder: text/tokenizer/vocab_load_gguf.cpp
 */

#include "text/tokenizer/internal/tokenizer_internal.h"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <limits>

namespace cinder
{
using namespace cinder::tok_detail;

int Tokenizer::load_from_gguf(const GgufFile &gguf, std::string *err)
{
	vocab_.clear();
	scores_.clear();
	token_types_.clear();
	token_to_id_.clear();
	merge_ranks_.clear();
	special_tokens_.clear();
	special_list_.clear();
	eos_ids_.clear();
	bos_id_ = -1;
	eos_id_ = -1;
	cls_id_ = -1;
	sep_id_ = -1;
	pad_id_ = -1;
	unk_id_ = -1;
	is_wordpiece_ = false;
	wp_lowercase_ = true;
	wp_strip_accents_ = true;
	wp_handle_chinese_ = true;
	wp_gguf_phantom_space_ = false;
	wp_prefix_ = "##";
	wp_max_word_chars_ = 100u;
	is_gpt2_ = false;
	pre_o200k_ = false;
	add_bos_default_ = false;
	special_start_.fill(false);
	set_chat_template(std::string());

	if (!gguf.is_open()) {
		set_err(err, "GgufFile is not open");
		return -EINVAL;
	}

	if (!gguf.get_string_array("tokenizer.ggml.tokens", vocab_) || vocab_.empty()) {
		set_err(err, "missing or empty 'tokenizer.ggml.tokens' metadata");
		return -EINVAL;
	}

	token_to_id_.reserve(vocab_.size());
	for (size_t i = 0; i < vocab_.size(); i++)
		token_to_id_.try_emplace(vocab_[i], static_cast<int32_t>(i));

	gguf.get_f32_array("tokenizer.ggml.scores", scores_);
	for (float &sc : scores_) {
		if (std::isnan(sc))
			sc = -std::numeric_limits<float>::infinity();
	}
	gguf.get_i32_array("tokenizer.ggml.token_type", token_types_);

	std::vector<std::string> merges;
	gguf.get_string_array("tokenizer.ggml.merges", merges);
	merge_ranks_.reserve(merges.size());
	for (size_t rank = 0; rank < merges.size(); rank++) {
		const std::string &m = merges[rank];
		size_t sp = m.find(' ');
		if (sp != std::string::npos && sp > 0 && sp + 1 < m.size()) {
			std::string key = make_merge_key(m.substr(0, sp), m.substr(sp + 1));
			merge_ranks_.try_emplace(std::move(key), static_cast<uint32_t>(rank));
		}
	}

	std::string tok_model;
	std::string tok_pre;
	gguf.get_string("tokenizer.ggml.model", tok_model);
	gguf.get_string("tokenizer.ggml.pre", tok_pre);

	std::string chat_tmpl;
	gguf.get_string("tokenizer.chat_template", chat_tmpl);
	set_chat_template(std::move(chat_tmpl));

	if (tok_model == "bert") {
		is_wordpiece_ = true;
		is_gpt2_ = false;
	} else if (tok_model == "gpt2") {
		is_gpt2_ = true;
	} else if (!merges.empty() && (tok_pre.find("qwen") != std::string::npos ||
	                               tok_pre.find("llama-bpe") != std::string::npos ||
	                               tok_pre.find("gpt") != std::string::npos)) {
		is_gpt2_ = true;
	}

	pre_o200k_ = is_gpt2_ && (tok_pre == "inkling2" || tok_pre == "gpt-4o" ||
	                          tok_pre == "gpt4o" || tok_pre == "o200k");

	uint32_t tmp = 0;
	if (gguf.get_u32("tokenizer.ggml.bos_token_id", tmp) && tmp < vocab_.size())
		bos_id_ = static_cast<int32_t>(tmp);
	if (gguf.get_u32("tokenizer.ggml.eos_token_id", tmp) && tmp < vocab_.size())
		eos_id_ = static_cast<int32_t>(tmp);
	if (gguf.get_u32("tokenizer.ggml.cls_token_id", tmp) && tmp < vocab_.size())
		cls_id_ = static_cast<int32_t>(tmp);
	if (gguf.get_u32("tokenizer.ggml.sep_token_id", tmp) && tmp < vocab_.size())
		sep_id_ = static_cast<int32_t>(tmp);
	if (gguf.get_u32("tokenizer.ggml.padding_token_id", tmp) && tmp < vocab_.size())
		pad_id_ = static_cast<int32_t>(tmp);
	if (gguf.get_u32("tokenizer.ggml.unknown_token_id", tmp) && tmp < vocab_.size())
		unk_id_ = static_cast<int32_t>(tmp);
	if (is_wordpiece_) {
		auto find_tok = [&](const char *s, int32_t &dst) {
			if (dst >= 0)
				return;
			auto it = token_to_id_.find(s);
			if (it != token_to_id_.end())
				dst = it->second;
		};
		find_tok("[CLS]", cls_id_);
		find_tok("[SEP]", sep_id_);
		find_tok("[PAD]", pad_id_);
		find_tok("[UNK]", unk_id_);
		/* Detect llama.cpp GGUF phantom-space BERT encoding (leading U+2581 on word starts, bare continuations). */
		static constexpr const char kMetaSpace[] = "\xE2\x96\x81";
		bool has_meta = false, has_hash = false;
		for (const std::string &tok_s : vocab_) {
			if (tok_s.size() > 3u && tok_s.compare(0u, 3u, kMetaSpace) == 0)
				has_meta = true;
			else if (tok_s.size() > 2u && tok_s[0] == '#' && tok_s[1] == '#')
				has_hash = true;
			if (has_meta && has_hash)
				break;
		}
		if (has_meta && !has_hash) {
			wp_gguf_phantom_space_ = true;
			wp_prefix_.clear();
		}
		/* Infer lowercase mode when vocab lacks uppercase word-start tokens. */
		const std::string cap_a =
			wp_gguf_phantom_space_ ? (std::string(kMetaSpace) + "A") : "A";
		const std::string cap_the =
			wp_gguf_phantom_space_ ? (std::string(kMetaSpace) + "The") : "The";
		wp_lowercase_ = (token_to_id_.find(cap_a) == token_to_id_.end() &&
		                 token_to_id_.find(cap_the) == token_to_id_.end());
		wp_strip_accents_ = wp_lowercase_;
	}
	bool explicit_add_bos = false;
	if (gguf.get_bool("tokenizer.ggml.add_bos_token", explicit_add_bos))
		add_bos_default_ = explicit_add_bos;
	else
		add_bos_default_ = (!is_gpt2_ && bos_id_ >= 0);

	if (eos_id_ >= 0)
		eos_ids_.insert(eos_id_);
	if (gguf.get_u32("tokenizer.ggml.eot_token_id", tmp) && tmp < vocab_.size())
		eos_ids_.insert(static_cast<int32_t>(tmp));

	const bool has_harmony_return = (token_to_id_.find("<|return|>") != token_to_id_.end());
	const char *extra_eos[] = {
		"<|im_end|>",      "<|endoftext|>", "<|eot_id|>",    "<|eot|>", "<|eom|>",
		"<|end_of_text|>", "</s>",          "<end_of_turn>", "<turn|>", "<|return|>",
	};
	for (const char *tok : extra_eos) {
		auto it = token_to_id_.find(tok);
		if (it != token_to_id_.end())
			eos_ids_.insert(it->second);
	}
	/* In Harmony (gpt-oss), <|end|> terminates internal channels while <|return|> ends the turn;
	 * only auto-register <|end|> as EOG when <|return|> is absent (e.g. Phi-3/Phi-4). */
	if (!has_harmony_return) {
		auto it = token_to_id_.find("<|end|>");
		if (it != token_to_id_.end())
			eos_ids_.insert(it->second);
	}

	for (size_t i = 0; i < vocab_.size(); i++) {
		const std::string &tok = vocab_[i];
		if (tok.empty())
			continue;
		bool is_special = false;
		if (i < token_types_.size() && (token_types_[i] == 3 || token_types_[i] == 4))
			is_special = true;
		else if (is_special_pattern(tok))
			is_special = true;

		if (is_special) {
			auto [it, inserted] =
				special_tokens_.try_emplace(tok, static_cast<int32_t>(i));
			if (inserted)
				special_list_.push_back(tok);
		}
	}

	index_special_tokens();

	return 0;
}

bool Tokenizer::is_eos(int32_t id) const
{
	return eos_ids_.find(id) != eos_ids_.end();
}

bool Tokenizer::should_add_bos(const std::string &text) const
{
	if (!add_bos_default_ || bos_id_ < 0 || static_cast<size_t>(bos_id_) >= vocab_.size())
		return false;
	const std::string &bos_tok = vocab_[static_cast<size_t>(bos_id_)];
	if (!bos_tok.empty() && text.size() >= bos_tok.size() &&
	    text.compare(0, bos_tok.size(), bos_tok) == 0)
		return false;
	return true;
}

bool Tokenizer::has_llama3_chat_tokens() const
{
	return token_to_id_.find("<|begin_of_text|>") != token_to_id_.end() &&
	       token_to_id_.find("<|start_header_id|>") != token_to_id_.end();
}
std::vector<int32_t> Tokenizer::eos_token_ids() const
{
	std::vector<int32_t> ids(eos_ids_.begin(), eos_ids_.end());
	std::sort(ids.begin(), ids.end());
	return ids;
}

namespace
{

/*
 * Inkling 2 frames every message with single tokens, and its tool-call grammar spells three of them out. To a grammar
 * <|message_model|>, <|content_invoke_tool_json|> and <|end_message|> are plain text (like Qwen's <tool_call>); the other
 * chat markers are control tokens that grammars never emit.
 */
bool is_tool_framing_token(const std::string &t)
{
	return t == "<|message_model|>" || t == "<|content_invoke_tool_json|>" ||
	       t == "<|end_message|>" || t == "<|tool_calls_section_begin|>" ||
	       t == "<|tool_call_begin|>" || t == "<|tool_call_argument_begin|>" ||
	       t == "<|tool_call_end|>" || t == "<|tool_calls_section_end|>" ||
	       t == "[TOOL_CALLS]" || t == "[ARGS]" ||
	       t == "<\xef\xbd\x9c"
	            "tool\xe2\x96\x81"
	            "calls\xe2\x96\x81"
	            "begin\xef\xbd\x9c>" ||
	       t == "<\xef\xbd\x9c"
	            "tool\xe2\x96\x81"
	            "call\xe2\x96\x81"
	            "begin\xef\xbd\x9c>" ||
	       t == "<\xef\xbd\x9c"
	            "tool\xe2\x96\x81"
	            "sep\xef\xbd\x9c>" ||
	       t == "<\xef\xbd\x9c"
	            "tool\xe2\x96\x81"
	            "call\xe2\x96\x81"
	            "end\xef\xbd\x9c>" ||
	       t == "<\xef\xbd\x9c"
	            "tool\xe2\x96\x81"
	            "calls\xe2\x96\x81"
	            "end\xef\xbd\x9c>" ||
	       t == "<start_function_call>" || t == "<end_function_call>" || t == "<escape>";
}

} /* namespace */

bool Tokenizer::is_control_token(int32_t id) const
{
	if (id < 0 || static_cast<size_t>(id) >= vocab_.size())
		return false;
	if (id == bos_id_ || is_eos(id))
		return true;
	const std::string &t = vocab_[static_cast<size_t>(id)];
	if (is_tool_framing_token(t))
		return false;
	if (static_cast<size_t>(id) < token_types_.size() &&
	    token_types_[static_cast<size_t>(id)] == 3)
		return true;
	return special_tokens_.find(t) != special_tokens_.end() && is_special_pattern(t);
}

} /* namespace cinder */
