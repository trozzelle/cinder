/*
 * Cinder Stage 2b.1: engine/tokenizer.h
 *
 * Self-contained BPE (GPT-2 byte-level for Qwen2/Qwen3/Qwen3.5) and
 * SentencePiece (Unigram/BPE for Llama) tokenizer loaded directly from
 * GGUF metadata with zero external dependencies.
 */
#ifndef CINDER_ENGINE_TOKENIZER_H
#define CINDER_ENGINE_TOKENIZER_H

#include "gguf.h"

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cinder {

/*
 * Native tool-calling chat-template family of a model:
 *   - Hermes JSON (qwen2, qwen3): <tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>
 *   - Qwen XML (qwen35, qwen35moe, qwen4exp):
 *       <tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>
 *   - Llama 3.x JSON: {"name": ..., "parameters": {...}}
 *   - Inkling 2 JSON (inkling2_loop):
 *       <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>
 */
enum class ToolCallFormat : uint8_t {
	None       = 0,
	Hermes     = 1,
	QwenXml    = 2,
	Llama3Json = 3,
	Inkling2   = 4,
};

ToolCallFormat tool_call_format_for(ArchKind arch, bool llama3_chat_tokens);
const char    *tool_call_format_name(ToolCallFormat fmt);

class JsonValue;

/* One OpenAI tool call in assistant message history. */
struct ChatToolCall {
	std::string id;
	std::string name;
	std::string arguments; /* JSON object text as sent by the client */
};

struct ChatMessage {
	std::string role;
	std::string content;
	std::string reasoning_content{};        /* assistant history (optional) */
	std::vector<ChatToolCall> tool_calls{}; /* assistant history (optional) */
	std::string tool_call_id{};             /* tool role (optional) */
	std::string name{};                     /* tool role: function name; assistant: participant name (optional) */
};

/*
 * Rendered chat-template piece. special == true marks trusted template text whose
 * special/added tokens are matched atomically; client-controlled text (message
 * content, tool schemas, arguments) is encoded with special == false.
 */
struct ChatSegment {
	std::string text;
	bool        special = false;
	int32_t     token   = -1; /* >= 0: emit this token id directly (e.g. BOS), text ignored */
};

/*
 * Regex-free GPT-4o / o200k pre-tokenizer (case-split words with attached
 * contractions, digit runs of 1..3, punctuation runs absorbing trailing
 * \r \n /, newline-aware whitespace). Non-ASCII UTF-8 codepoints are
 * treated as letters.
 */
std::vector<std::string> pretokenize_o200k(const std::string &seg);

class Tokenizer {
public:
	Tokenizer() = default;

	int load_from_gguf(const GgufFile &gguf, std::string *err = nullptr);
	int load_from_hf_json(const std::string &dir_path, std::string *err = nullptr);

	std::vector<int32_t> encode(const std::string &text,
				    bool add_bos = false,
				    bool parse_special = true) const;
	std::string          decode_token(int32_t token_id) const;
	std::string          decode(const std::vector<int32_t> &ids) const;

	std::string format_chat_prompt(ArchKind arch,
				       const std::string &user_prompt,
				       const std::string &system_prompt = "") const;

	/*
	 * Render multi-turn OpenAI messages into token IDs, optionally computing
	 * out_system_prefix_len at the end of leading system messages for hybrid
	 * PrefixCache checkpointing. tools (optional) is the OpenAI `tools` array,
	 * rendered in the model family's native tool-calling chat template.
	 *
	 * The ids equal encode() of the joined template text: plain text (trusted template
	 * literals and client text alike) is encoded in maximal runs between special tokens, so
	 * BPE pre-tokenization never restarts at a segment boundary. Only trusted template
	 * literals can produce special/added tokens; client text never does. The system prefix
	 * always ends a run (in the chat templates it ends right before a special token), so its
	 * ids never depend on the text that follows.
	 */
	void format_messages(ArchKind arch,
			     const std::vector<ChatMessage> &messages,
			     bool add_generation_prompt,
			     bool enable_thinking,
			     std::vector<int32_t> &out_ids,
			     uint32_t *out_system_prefix_len = nullptr,
			     const JsonValue *tools = nullptr) const;

	/*
	 * Template rendering behind format_messages(). out_system_prefix_segments
	 * receives the number of leading segments forming the system prefix.
	 */
	std::vector<ChatSegment> render_messages(ArchKind arch,
						 const std::vector<ChatMessage> &messages,
						 bool add_generation_prompt,
						 bool enable_thinking,
						 const JsonValue *tools = nullptr,
						 size_t *out_system_prefix_segments = nullptr) const;

	uint32_t vocab_size() const { return static_cast<uint32_t>(vocab_.size()); }
	int32_t  bos_id() const { return bos_id_; }
	int32_t  eos_id() const { return eos_id_; }
	bool     is_eos(int32_t id) const;
	std::vector<int32_t> eos_token_ids() const;
	/*
	 * Control tokens (chat-turn markers, BOS/EOS, ...) that grammar-constrained decoding never emits. Inkling 2's
	 * <|message_model|>, <|content_invoke_tool_json|> and <|end_message|> are not: its tool-call grammar spells them out.
	 */
	bool     is_control_token(int32_t id) const;
	/* True for Llama 3.x header-token vocabularies (<|start_header_id|> chat format). */
	bool     has_llama3_chat_tokens() const;
	bool     is_gpt2_bpe() const { return is_gpt2_; }
	bool     add_bos_default() const { return add_bos_default_; }
	bool     should_add_bos(const std::string &text) const;
	/* The model's Jinja chat template (GGUF tokenizer.chat_template, HF chat_template.jinja or tokenizer_config.json); empty if none. */
	const std::string &chat_template() const { return chat_template_; }

private:
	std::vector<std::string>            vocab_;
	std::vector<float>                  scores_;
	std::vector<int32_t>                token_types_;
	std::unordered_map<std::string, int32_t> token_to_id_;
	std::unordered_map<std::string, uint32_t> merge_ranks_;
	std::unordered_map<std::string, int32_t> special_tokens_;
	std::vector<std::string>            special_list_; /* sorted longest-first */
	std::unordered_set<int32_t>         eos_ids_;

	int32_t bos_id_  = -1;
	int32_t eos_id_  = -1;
	bool    is_gpt2_ = false;
	bool    pre_o200k_ = false;
	bool    add_bos_default_ = false;
	std::string chat_template_;
	/* Qwen XML tool-call history: non-string scalars render as JSON (true/null) instead of Python str() (True/None). */
	bool qwen_xml_json_scalars_ = false;
	std::array<bool, 256> special_start_{}; /* first bytes of special_list_ entries */

	std::vector<int32_t> encode_segment_gpt2(const std::string &seg) const;
	std::vector<int32_t> encode_segment_spm(const std::string &seg) const;

	/* Stores the chat template and derives the template-dependent rendering rules. */
	void   set_chat_template(std::string tmpl);
	/* Sorts special_list_ longest-first and indexes its first bytes; call after filling special_list_. */
	void   index_special_tokens();
	/* Length of the special/added-token string at text[pos] (0 if none); id receives its token. */
	size_t match_special(const std::string &text, size_t pos, int32_t &id) const;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_TOKENIZER_H */
