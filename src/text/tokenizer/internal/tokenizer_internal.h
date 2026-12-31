/*
 * Cinder: text/tokenizer/internal/tokenizer_internal.h
 *
 * Private shared helpers and internal declarations for src/text/tokenizer/.
 * Never include outside src/text/tokenizer/.
 */
#ifndef CINDER_TEXT_TOKENIZER_INTERNAL_H
#define CINDER_TEXT_TOKENIZER_INTERNAL_H

#include "base/json.h"
#include "text/tokenizer.h"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cinder::tok_detail
{

constexpr const char *kSpmSpace = "\xe2\x96\x81"; /* U+2581 LOWER ONE EIGHTH BLOCK */
constexpr size_t kSpmSpaceLen = 3;

inline void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

struct Gpt2ByteMap {
	std::array<std::string, 256> byte_to_utf8;
	std::unordered_map<uint32_t, uint8_t> cp_to_byte;
	Gpt2ByteMap();
};

struct MergeNode {
	std::string text;
	int prev = -1;
	int next = -1;
	uint32_t version = 0u;
	bool alive = true;
};

std::string encode_utf8(uint32_t cp);
size_t decode_utf8(const std::string &s, size_t pos, uint32_t &cp);
const Gpt2ByteMap &gpt2_byte_map();
std::string make_merge_key(const std::string &a, const std::string &b);
bool is_special_pattern(const std::string &tok);
std::string format_spm_byte_token(uint8_t b);
bool parse_spm_byte_token(const std::string &tok, uint8_t &out_byte);
std::vector<std::string> pretokenize_gpt2(const std::string &seg);

void apply_rank_merges(std::vector<std::string> &syms,
                       const std::unordered_map<std::string, uint32_t> &merge_ranks);

bool template_renders_json_scalar_args(const std::string &tmpl);
std::string trim_copy(std::string_view s);
std::string strip_char(std::string_view s, char c, bool left, bool right);
std::string dumps(const JsonValue &v);

void append_tools_system_body(ToolCallFormat fmt, const JsonValue &tools,
                              const std::string *system_text, bool default_system,
                              std::vector<ChatSegment> &out);

void append_llama3_tools_user_prefix(const JsonValue &tools, std::vector<ChatSegment> &out);

void append_assistant_tool_calls(ToolCallFormat fmt, const std::vector<ChatToolCall> &calls,
                                 bool content_nonempty, bool json_scalars,
                                 std::vector<ChatSegment> &out);

void render_inkling2(const std::vector<ChatMessage> &messages, bool enable_thinking,
                     const JsonValue *decl, std::vector<ChatSegment> &out,
                     size_t *out_system_prefix_segments);

} /* namespace cinder::tok_detail */

#endif /* CINDER_TEXT_TOKENIZER_INTERNAL_H */
