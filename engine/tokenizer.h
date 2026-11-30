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

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cinder {

struct ChatMessage {
	std::string role;
	std::string content;
};

class Tokenizer {
public:
	Tokenizer() = default;

	int load_from_gguf(const GgufFile &gguf, std::string *err = nullptr);
	int load_from_hf_json(const std::string &dir_path, std::string *err = nullptr);

	std::vector<int32_t> encode(const std::string &text, bool add_bos = false) const;
	std::string          decode_token(int32_t token_id) const;
	std::string          decode(const std::vector<int32_t> &ids) const;

	std::string format_chat_prompt(ArchKind arch,
				       const std::string &user_prompt,
				       const std::string &system_prompt = "") const;

	/*
	 * Render multi-turn OpenAI messages into token IDs, optionally computing
	 * out_system_prefix_len at the end of leading system messages for hybrid
	 * PrefixCache checkpointing.
	 */
	void format_messages(ArchKind arch,
			     const std::vector<ChatMessage> &messages,
			     bool add_generation_prompt,
			     bool enable_thinking,
			     std::vector<int32_t> &out_ids,
			     uint32_t *out_system_prefix_len = nullptr,
			     bool *out_starts_in_think = nullptr) const;

	uint32_t vocab_size() const { return static_cast<uint32_t>(vocab_.size()); }
	int32_t  bos_id() const { return bos_id_; }
	int32_t  eos_id() const { return eos_id_; }
	bool     is_eos(int32_t id) const;
	bool     is_gpt2_bpe() const { return is_gpt2_; }
	bool     add_bos_default() const { return add_bos_default_; }
	bool     should_add_bos(const std::string &text) const;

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
	bool    add_bos_default_ = false;

	std::vector<int32_t> encode_segment_gpt2(const std::string &seg) const;
	std::vector<int32_t> encode_segment_spm(const std::string &seg) const;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_TOKENIZER_H */
