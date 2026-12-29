/*
 * Cinder Stage 2b.1: engine/tokenizer.cpp
 *
 * Self-contained GPT-2 byte-level BPE (Qwen2/Qwen3/Qwen3.5) and
 * SentencePiece (Llama) tokenizer loaded directly from GGUF metadata.
 */
#include "text/tokenizer.h"
#include "base/json.h"
#include "base/log.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <limits>
#include <queue>
#include <sstream>

namespace cinder {

namespace {

constexpr const char *kSpmSpace = "\xe2\x96\x81"; /* U+2581 LOWER ONE EIGHTH BLOCK */
constexpr size_t      kSpmSpaceLen = 3;

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

std::string encode_utf8(uint32_t cp)
{
	std::string out;
	if (cp <= 0x7Fu) {
		out.push_back(static_cast<char>(cp));
	} else if (cp <= 0x7FFu) {
		out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
		out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
	} else if (cp <= 0xFFFFu) {
		out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
		out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
		out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
	} else if (cp <= 0x10FFFFu) {
		out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
		out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
		out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
		out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
	}
	return out;
}

/* Decode one valid UTF-8 codepoint at s[pos]. Returns byte length (1..4) on
 * success, or 0 on invalid/truncated UTF-8. */
size_t decode_utf8(const std::string &s, size_t pos, uint32_t &cp)
{
	if (pos >= s.size())
		return 0;
	uint8_t b0 = static_cast<uint8_t>(s[pos]);
	if (b0 < 0x80u) {
		cp = b0;
		return 1;
	}
	if ((b0 & 0xE0u) == 0xC0u) {
		if (pos + 1 >= s.size())
			return 0;
		uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
		if ((b1 & 0xC0u) != 0x80u)
			return 0;
		uint32_t v = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
		if (v < 0x80u)
			return 0;
		cp = v;
		return 2;
	}
	if ((b0 & 0xF0u) == 0xE0u) {
		if (pos + 2 >= s.size())
			return 0;
		uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
		uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
		if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u)
			return 0;
		uint32_t v = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
		if (v < 0x800u || (v >= 0xD800u && v <= 0xDFFFu))
			return 0;
		cp = v;
		return 3;
	}
	if ((b0 & 0xF8u) == 0xF0u) {
		if (pos + 3 >= s.size())
			return 0;
		uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
		uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
		uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
		if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u)
			return 0;
		uint32_t v = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) |
			     ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
		if (v < 0x10000u || v > 0x10FFFFu)
			return 0;
		cp = v;
		return 4;
	}
	return 0;
}

struct Gpt2ByteMap {
	std::array<std::string, 256> byte_to_utf8;
	std::unordered_map<uint32_t, uint8_t> cp_to_byte;

	Gpt2ByteMap()
	{
		std::array<bool, 256> direct{};
		for (int b = '!'; b <= '~'; b++)
			direct[static_cast<size_t>(b)] = true;
		for (int b = 0xA1; b <= 0xAC; b++)
			direct[static_cast<size_t>(b)] = true;
		for (int b = 0xAE; b <= 0xFF; b++)
			direct[static_cast<size_t>(b)] = true;

		uint32_t extra = 0;
		for (uint32_t b = 0; b < 256; b++) {
			uint32_t cp = direct[b] ? b : (256u + extra++);
			byte_to_utf8[b] = encode_utf8(cp);
			cp_to_byte[cp] = static_cast<uint8_t>(b);
		}
	}
};

const Gpt2ByteMap &gpt2_byte_map()
{
	static const Gpt2ByteMap kMap;
	return kMap;
}

std::string make_merge_key(const std::string &a, const std::string &b)
{
	std::string key;
	key.reserve(a.size() + 1 + b.size());
	key.append(a);
	key.push_back('\0');
	key.append(b);
	return key;
}

bool is_special_pattern(const std::string &tok)
{
	if (tok == "<s>" || tok == "</s>" || tok == "<unk>")
		return true;
	if (tok.size() >= 5 &&
	    tok[0] == '<' && tok[1] == '|' &&
	    tok[tok.size() - 2] == '|' && tok[tok.size() - 1] == '>')
		return true;
	return false;
}

std::string format_spm_byte_token(uint8_t b)
{
	char buf[8];
	std::snprintf(buf, sizeof(buf), "<0x%02X>", static_cast<unsigned>(b));
	return std::string(buf);
}

int hex_nibble(char c)
{
	if (c >= '0' && c <= '9')
		return c - '0';
	if (c >= 'A' && c <= 'F')
		return 10 + (c - 'A');
	if (c >= 'a' && c <= 'f')
		return 10 + (c - 'a');
	return -1;
}

bool parse_spm_byte_token(const std::string &tok, uint8_t &out_byte)
{
	if (tok.size() != 6)
		return false;
	if (tok[0] != '<' || tok[1] != '0' || (tok[2] != 'x' && tok[2] != 'X') || tok[5] != '>')
		return false;
	int hi = hex_nibble(tok[3]);
	int lo = hex_nibble(tok[4]);
	if (hi < 0 || lo < 0)
		return false;
	out_byte = static_cast<uint8_t>((hi << 4) | lo);
	return true;
}

bool is_ascii_letter(unsigned char c)
{
	return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

bool is_ascii_digit(unsigned char c)
{
	return (c >= '0' && c <= '9');
}

bool is_ascii_space(unsigned char c)
{
	return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

bool is_newline(unsigned char c)
{
	return c == '\n' || c == '\r';
}

/* Returns byte length of letter-like unit at s[pos] (ASCII letter or valid
 * non-ASCII UTF-8 codepoint), or 0 if not a letter. */
size_t letter_unit_len(const std::string &s, size_t pos)
{
	if (pos >= s.size())
		return 0;
	unsigned char c = static_cast<unsigned char>(s[pos]);
	if (is_ascii_letter(c))
		return 1;
	if (c >= 0x80u) {
		uint32_t cp = 0;
		return decode_utf8(s, pos, cp);
	}
	return 0;
}

size_t match_contraction(const std::string &s, size_t pos)
{
	if (pos + 1 >= s.size() || s[pos] != '\'')
		return 0;
	char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[pos + 1])));
	if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd')
		return 2;
	if (pos + 2 < s.size()) {
		char c2 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[pos + 2])));
		if ((c1 == 'r' && c2 == 'e') ||
		    (c1 == 'v' && c2 == 'e') ||
		    (c1 == 'l' && c2 == 'l'))
			return 3;
	}
	return 0;
}

/* Lightweight Qwen/GPT-2 regex-free pre-tokenizer. */
std::vector<std::string> pretokenize_gpt2(const std::string &seg)
{
	std::vector<std::string> chunks;
	size_t i = 0;
	const size_t n = seg.size();

	while (i < n) {
		/* 1. English contractions: 's, 't, 're, 've, 'm, 'll, 'd */
		if (size_t clen = match_contraction(seg, i); clen > 0) {
			chunks.push_back(seg.substr(i, clen));
			i += clen;
			continue;
		}

		unsigned char c = static_cast<unsigned char>(seg[i]);

		/* 2. Optional single non-CR/LF/letter/digit prefix followed by 1+ letters */
		if (size_t l0 = letter_unit_len(seg, i); l0 > 0) {
			size_t j = i + l0;
			while (j < n) {
				size_t lj = letter_unit_len(seg, j);
				if (lj == 0)
					break;
				j += lj;
			}
			chunks.push_back(seg.substr(i, j - i));
			i = j;
			continue;
		}
		if (!is_newline(c) && !is_ascii_digit(c) && i + 1 < n) {
			if (size_t l1 = letter_unit_len(seg, i + 1); l1 > 0) {
				size_t j = i + 1 + l1;
				while (j < n) {
					size_t lj = letter_unit_len(seg, j);
					if (lj == 0)
						break;
					j += lj;
				}
				chunks.push_back(seg.substr(i, j - i));
				i = j;
				continue;
			}
		}

		/* 3. Single ASCII digit (matches Qwen2/Qwen3/Qwen3.5 \p{N}) */
		if (is_ascii_digit(c)) {
			chunks.push_back(seg.substr(i, 1));
			i += 1;
			continue;
		}

		/* 4. Optional space + 1+ punctuation/symbol chars + trailing [\r\n]* */
		auto is_punct_or_other = [&](size_t pos) -> bool {
			if (pos >= n)
				return false;
			unsigned char b = static_cast<unsigned char>(seg[pos]);
			if (is_ascii_space(b) || is_ascii_digit(b))
				return false;
			return letter_unit_len(seg, pos) == 0;
		};
		if (is_punct_or_other(i) || (c == ' ' && i + 1 < n && is_punct_or_other(i + 1))) {
			size_t j = (c == ' ') ? (i + 1) : i;
			while (j < n && is_punct_or_other(j))
				j++;
			while (j < n && is_newline(static_cast<unsigned char>(seg[j])))
				j++;
			chunks.push_back(seg.substr(i, j - i));
			i = j;
			continue;
		}

		/* 5. Whitespace: check for horizontal space + newline run */
		if (is_ascii_space(c)) {
			size_t j = i;
			while (j < n && is_ascii_space(static_cast<unsigned char>(seg[j])) &&
			       !is_newline(static_cast<unsigned char>(seg[j]))) {
				j++;
			}
			if (j < n && is_newline(static_cast<unsigned char>(seg[j]))) {
				while (j < n && is_newline(static_cast<unsigned char>(seg[j])))
					j++;
				chunks.push_back(seg.substr(i, j - i));
				i = j;
				continue;
			}
			/* Pure horizontal whitespace run: leave final space attached to next word
			 * if followed by a non-space character and run length > 1. */
			if (j > i + 1 && j < n && !is_ascii_space(static_cast<unsigned char>(seg[j])))
				j--;
			chunks.push_back(seg.substr(i, j - i));
			i = j;
			continue;
		}

		/* Fallback: guarantee strict progress */
		chunks.push_back(seg.substr(i, 1));
		i += 1;
	}

	return chunks;
}

struct MergeNode {
	std::string text;
	int         prev    = -1;
	int         next    = -1;
	uint32_t    version = 0u;
	bool        alive   = true;
};

void apply_rank_merges(std::vector<std::string> &syms,
		       const std::unordered_map<std::string, uint32_t> &merge_ranks)
{
	if (merge_ranks.empty() || syms.size() < 2)
		return;

	const size_t n = syms.size();
	std::vector<MergeNode> nodes(n);
	for (size_t i = 0; i < n; i++) {
		nodes[i].text = std::move(syms[i]);
		nodes[i].prev = (i > 0) ? static_cast<int>(i - 1) : -1;
		nodes[i].next = (i + 1 < n) ? static_cast<int>(i + 1) : -1;
	}

	struct Cand {
		uint32_t rank;
		int      left;
		int      right;
		uint32_t left_ver;
		uint32_t right_ver;
		bool operator>(const Cand &o) const
		{
			if (rank != o.rank)
				return rank > o.rank;
			return left > o.left;
		}
	};

	std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
	auto try_push = [&](int l, int r) {
		if (l < 0 || r < 0)
			return;
		auto it = merge_ranks.find(make_merge_key(nodes[l].text, nodes[r].text));
		if (it != merge_ranks.end())
			pq.push(Cand{it->second, l, r, nodes[l].version, nodes[r].version});
	};

	for (size_t i = 0; i + 1 < n; i++)
		try_push(static_cast<int>(i), static_cast<int>(i + 1));

	while (!pq.empty()) {
		Cand c = pq.top();
		pq.pop();

		MergeNode &ln = nodes[c.left];
		MergeNode &rn = nodes[c.right];
		if (!ln.alive || !rn.alive || ln.next != c.right ||
		    ln.version != c.left_ver || rn.version != c.right_ver) {
			continue;
		}

		ln.text += rn.text;
		ln.version++;
		rn.alive = false;

		int nxt = rn.next;
		ln.next = nxt;
		if (nxt >= 0)
			nodes[nxt].prev = c.left;

		if (ln.prev >= 0)
			try_push(ln.prev, c.left);
		if (ln.next >= 0)
			try_push(c.left, ln.next);
	}

	syms.clear();
	for (int cur = 0; cur >= 0; cur = nodes[cur].next) {
		if (nodes[cur].alive)
			syms.push_back(std::move(nodes[cur].text));
	}
}

/*
 * Qwen3.6+ and qwen4exp templates render tool-call history parameters with
 * `args_value | string if args_value is string else args_value | tojson` (JSON true/null);
 * Qwen3.5 templates end that expression in `else args_value | string` (Python True/None).
 * Whitespace is ignored so `args_value|tojson` spellings match too.
 */
bool template_renders_json_scalar_args(const std::string &tmpl)
{
	std::string compact;
	compact.reserve(tmpl.size());
	for (char c : tmpl) {
		if (!std::isspace(static_cast<unsigned char>(c)))
			compact.push_back(c);
	}
	return compact.find("elseargs_value|tojson") != std::string::npos;
}

} /* namespace */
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
	vocab_                   = other.vocab_;
	scores_                  = other.scores_;
	token_types_             = other.token_types_;
	token_to_id_             = other.token_to_id_;
	merge_ranks_             = other.merge_ranks_;
	special_tokens_          = other.special_tokens_;
	special_list_            = other.special_list_;
	eos_ids_                 = other.eos_ids_;
	bos_id_                  = other.bos_id_;
	eos_id_                  = other.eos_id_;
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
	is_gpt2_                 = other.is_gpt2_;
	pre_o200k_               = other.pre_o200k_;
	add_bos_default_         = other.add_bos_default_;
	chat_template_           = other.chat_template_;
	compiled_template_       = other.compiled_template_;
	template_source_         = other.template_source_;
	runtime_fallback_warned_ = std::make_shared<std::atomic<bool>>(false);
	qwen_xml_json_scalars_   = other.qwen_xml_json_scalars_;
	special_start_           = other.special_start_;
	return *this;
}


void Tokenizer::set_chat_template(std::string tmpl)
{
	chat_template_         = std::move(tmpl);
	qwen_xml_json_scalars_ = template_renders_json_scalar_args(chat_template_);
	compiled_template_     = JinjaTemplate();
	template_source_       = ChatTemplateSource::Builtin;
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
		template_source_   = ChatTemplateSource::Builtin;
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
	char        buf[4096];
	for (;;) {
		const size_t n = std::fread(buf, 1u, sizeof(buf), fp);
		if (n > 0u) {
			if (content.size() + n > kMaxTemplateFileBytes) {
				std::fclose(fp);
				if (err)
					*err = "chat template file exceeds 1 MiB limit: '" + path + "'";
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
	std::string   cerr;
	int rc = JinjaTemplate::compile(content, compiled, &cerr);
	if (rc != 0) {
		if (err)
			*err = "invalid Jinja2 chat template in '" + path + "': " + cerr;
		return rc;
	}
	chat_template_         = std::move(content);
	qwen_xml_json_scalars_ = template_renders_json_scalar_args(chat_template_);
	compiled_template_     = std::move(compiled);
	template_source_       = ChatTemplateSource::File;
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

namespace {

enum class O200kClass : uint8_t { Upper, Lower, Letter, Digit, Newline, Space, Other };

struct O200kUnit {
	O200kClass cls;
	size_t     len;
};

/* Classify the unit at s[pos]. ASCII is exact; any valid non-ASCII codepoint
 * is a Letter (Lo: member of both the "upper" and "lower" word classes);
 * invalid UTF-8 bytes are single-byte Other units. */
O200kUnit o200k_unit(const std::string &s, size_t pos)
{
	const unsigned char c = static_cast<unsigned char>(s[pos]);
	if (c >= 'A' && c <= 'Z')
		return {O200kClass::Upper, 1};
	if (c >= 'a' && c <= 'z')
		return {O200kClass::Lower, 1};
	if (c >= '0' && c <= '9')
		return {O200kClass::Digit, 1};
	if (c == '\n' || c == '\r')
		return {O200kClass::Newline, 1};
	if (is_ascii_space(c))
		return {O200kClass::Space, 1};
	if (c >= 0x80u) {
		uint32_t cp = 0;
		const size_t len = decode_utf8(s, pos, cp);
		if (len > 0)
			return {O200kClass::Letter, len};
	}
	return {O200kClass::Other, 1};
}

/* Alternatives 1 and 2 (case-split words) starting at `start`, after the
 * optional prefix has been consumed. Returns the match end or 0.
 *   alt 1: U* L+ contraction?      alt 2: U+ L* contraction?
 * with U = [Lu Lt Lm Lo M], L = [Ll Lm Lo M]. A Letter belongs to both, an
 * ASCII uppercase only to U and an ASCII lowercase only to L; the regex
 * backtracking of U* is resolved in closed form below. */
size_t o200k_match_word(const std::string &s, size_t start)
{
	const size_t n = s.size();
	size_t p = start;
	size_t last_letter_end = 0;
	while (p < n) {
		const O200kUnit u = o200k_unit(s, p);
		if (u.cls == O200kClass::Upper) {
			p += u.len;
		} else if (u.cls == O200kClass::Letter) {
			p += u.len;
			last_letter_end = p;
		} else {
			break;
		}
	}

	size_t end = 0;
	if (p < n && o200k_unit(s, p).cls == O200kClass::Lower) {
		end = p;
		while (end < n) {
			const O200kUnit u = o200k_unit(s, end);
			if (u.cls != O200kClass::Lower && u.cls != O200kClass::Letter)
				break;
			end += u.len;
		}
	} else if (last_letter_end > 0) {
		/* U* backs off to the last Letter, which L+ then consumes alone. */
		end = last_letter_end;
	} else if (p > start) {
		end = p; /* alt 2: all-uppercase run */
	} else {
		return 0;
	}
	return end + match_contraction(s, end);
}

} /* namespace */

/* Regex-free equivalent of the GPT-4o / o200k pre-tokenizer pattern. */
std::vector<std::string> pretokenize_o200k(const std::string &seg)
{
	std::vector<std::string> chunks;
	const size_t n = seg.size();
	size_t i = 0;

	while (i < n) {
		const O200kUnit u = o200k_unit(seg, i);
		size_t end = 0;

		/* 1/2. [^\r\n\p{L}\p{N}]? word */
		const bool is_word_start = u.cls == O200kClass::Upper || u.cls == O200kClass::Lower ||
					   u.cls == O200kClass::Letter;
		if (is_word_start) {
			end = o200k_match_word(seg, i);
		} else if (u.cls != O200kClass::Newline && u.cls != O200kClass::Digit &&
			   i + u.len < n) {
			end = o200k_match_word(seg, i + u.len);
		}

		/* 3. \p{N}{1,3} */
		if (end == 0 && u.cls == O200kClass::Digit) {
			end = i;
			while (end < n && end - i < 3 && o200k_unit(seg, end).cls == O200kClass::Digit)
				end++;
		}

		/* 4.  ?[^\s\p{L}\p{N}]+[\r\n/]* */
		if (end == 0) {
			size_t p = (seg[i] == ' ') ? i + 1 : i;
			size_t q = p;
			while (q < n) {
				const O200kUnit v = o200k_unit(seg, q);
				if (v.cls != O200kClass::Other)
					break;
				q += v.len;
			}
			if (q > p) {
				while (q < n && (seg[q] == '\r' || seg[q] == '\n' || seg[q] == '/'))
					q++;
				end = q;
			}
		}

		if (end == 0 && (u.cls == O200kClass::Space || u.cls == O200kClass::Newline)) {
			size_t j = i;
			size_t last_nl = 0;
			while (j < n) {
				const O200kClass c = o200k_unit(seg, j).cls;
				if (c != O200kClass::Space && c != O200kClass::Newline)
					break;
				j++;
				if (c == O200kClass::Newline)
					last_nl = j;
			}
			if (last_nl > 0)
				end = last_nl;               /* 5. \s*[\r\n]+ */
			else if (j == n || j - i >= 2)
				end = (j == n) ? j : j - 1;  /* 6. \s+(?!\S) */
			else
				end = j;                     /* 7. \s+ */
		}

		if (end <= i)
			end = i + u.len; /* unreachable for valid classification; guarantees progress */
		chunks.push_back(seg.substr(i, end - i));
		i = end;
	}

	return chunks;
}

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
			auto [it, inserted] = special_tokens_.try_emplace(tok, static_cast<int32_t>(i));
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
	if (!add_bos_default_ || bos_id_ < 0 ||
	    static_cast<size_t>(bos_id_) >= vocab_.size())
		return false;
	const std::string &bos_tok = vocab_[static_cast<size_t>(bos_id_)];
	if (!bos_tok.empty() && text.size() >= bos_tok.size() &&
	    text.compare(0, bos_tok.size(), bos_tok) == 0)
		return false;
	return true;
}

std::vector<int32_t> Tokenizer::encode_segment_gpt2(const std::string &seg) const
{
	std::vector<int32_t> ids;
	if (seg.empty())
		return ids;

	const Gpt2ByteMap &bmap = gpt2_byte_map();
	std::vector<std::string> chunks = pre_o200k_ ? pretokenize_o200k(seg)
							     : pretokenize_gpt2(seg);

	for (const std::string &chunk : chunks) {
		std::vector<std::string> syms;
		syms.reserve(chunk.size());
		for (unsigned char b : chunk)
			syms.push_back(bmap.byte_to_utf8[b]);

		/* ignore_merges (inkling2 / GPT-4o): a pre-token that is a whole
		 * vocab entry is emitted directly, without running BPE merges. */
		if (pre_o200k_) {
			std::string whole;
			whole.reserve(chunk.size() * 2u);
			for (const std::string &sym : syms)
				whole += sym;
			if (auto wit = token_to_id_.find(whole); wit != token_to_id_.end()) {
				ids.push_back(wit->second);
				continue;
			}
		}

		apply_rank_merges(syms, merge_ranks_);

		for (const std::string &sym : syms) {
			auto it = token_to_id_.find(sym);
			if (it != token_to_id_.end()) {
				ids.push_back(it->second);
				continue;
			}
			/* Fallback: split piece into individual UTF-8 GPT-2 symbols */
			size_t pos = 0;
			while (pos < sym.size()) {
				uint32_t cp = 0;
				size_t clen = decode_utf8(sym, pos, cp);
				if (clen == 0)
					clen = 1;
				auto sub_it = token_to_id_.find(sym.substr(pos, clen));
				if (sub_it != token_to_id_.end())
					ids.push_back(sub_it->second);
				pos += clen;
			}
		}
	}

	return ids;
}

std::vector<int32_t> Tokenizer::encode_segment_spm(const std::string &seg) const
{
	std::vector<int32_t> ids;
	if (seg.empty())
		return ids;

	std::string norm;
	norm.reserve(seg.size() + 16);
	norm.append(kSpmSpace, kSpmSpaceLen);
	for (char c : seg) {
		if (c == ' ')
			norm.append(kSpmSpace, kSpmSpaceLen);
		else
			norm.push_back(c);
	}

	const bool has_unk = (token_to_id_.find("<unk>") != token_to_id_.end());
	auto push_byte_fallbacks = [&](const std::string &bytes, std::vector<std::string> &dst) {
		for (unsigned char b : bytes) {
			std::string btok = format_spm_byte_token(b);
			if (token_to_id_.find(btok) != token_to_id_.end()) {
				dst.push_back(std::move(btok));
			} else {
				std::string raw(1, static_cast<char>(b));
				if (token_to_id_.find(raw) != token_to_id_.end())
					dst.push_back(std::move(raw));
				else if (has_unk)
					dst.emplace_back("<unk>");
			}
		}
	};

	std::vector<std::string> syms;
	size_t pos = 0;
	while (pos < norm.size()) {
		uint32_t cp = 0;
		size_t clen = decode_utf8(norm, pos, cp);
		if (clen > 0) {
			std::string piece = norm.substr(pos, clen);
			if (token_to_id_.find(piece) != token_to_id_.end()) {
				syms.push_back(std::move(piece));
			} else {
				push_byte_fallbacks(piece, syms);
			}
			pos += clen;
		} else {
			push_byte_fallbacks(norm.substr(pos, 1), syms);
			pos += 1;
		}
	}

	if (!merge_ranks_.empty()) {
		apply_rank_merges(syms, merge_ranks_);
	} else if (syms.size() >= 2) {
		const size_t n = syms.size();
		std::vector<MergeNode> nodes(n);
		for (size_t i = 0; i < n; i++) {
			nodes[i].text = std::move(syms[i]);
			nodes[i].prev = (i > 0) ? static_cast<int>(i - 1) : -1;
			nodes[i].next = (i + 1 < n) ? static_cast<int>(i + 1) : -1;
		}

		struct ScoreCand {
			float    score;
			int      left;
			int      right;
			uint32_t left_ver;
			uint32_t right_ver;
			bool operator<(const ScoreCand &o) const
			{
				if (score != o.score)
					return score < o.score;
				return left > o.left;
			}
		};

		std::priority_queue<ScoreCand> pq;
		auto try_push = [&](int l, int r) {
			if (l < 0 || r < 0)
				return;
			std::string cand = nodes[l].text + nodes[r].text;
			auto it = token_to_id_.find(cand);
			if (it == token_to_id_.end())
				return;
			int32_t id = it->second;
			float sc = (static_cast<size_t>(id) < scores_.size())
				? scores_[static_cast<size_t>(id)]
				: -static_cast<float>(id);
			pq.push(ScoreCand{sc, l, r, nodes[l].version, nodes[r].version});
		};

		for (size_t i = 0; i + 1 < n; i++)
			try_push(static_cast<int>(i), static_cast<int>(i + 1));

		while (!pq.empty()) {
			ScoreCand c = pq.top();
			pq.pop();

			MergeNode &ln = nodes[c.left];
			MergeNode &rn = nodes[c.right];
			if (!ln.alive || !rn.alive || ln.next != c.right ||
			    ln.version != c.left_ver || rn.version != c.right_ver) {
				continue;
			}

			ln.text += rn.text;
			ln.version++;
			rn.alive = false;

			int nxt = rn.next;
			ln.next = nxt;
			if (nxt >= 0)
				nodes[nxt].prev = c.left;

			if (ln.prev >= 0)
				try_push(ln.prev, c.left);
			if (ln.next >= 0)
				try_push(c.left, ln.next);
		}

		syms.clear();
		for (int cur = 0; cur >= 0; cur = nodes[cur].next) {
			if (nodes[cur].alive)
				syms.push_back(std::move(nodes[cur].text));
		}
	}

	int32_t unk_id = -1;
	if (auto it = token_to_id_.find("<unk>"); it != token_to_id_.end())
		unk_id = it->second;

	for (const std::string &sym : syms) {
		auto it = token_to_id_.find(sym);
		if (it != token_to_id_.end()) {
			ids.push_back(it->second);
			continue;
		}
		bool emitted = false;
		for (unsigned char b : sym) {
			auto bit = token_to_id_.find(format_spm_byte_token(b));
			if (bit != token_to_id_.end()) {
				ids.push_back(bit->second);
				emitted = true;
			}
		}
		if (!emitted && unk_id >= 0)
			ids.push_back(unk_id);
	}

	return ids;
}

namespace
{

bool wp_decode_utf8(const std::string &s, size_t &i, uint32_t &cp)
{
	if (i >= s.size())
		return false;
	const unsigned char b0 = static_cast<unsigned char>(s[i]);
	if (b0 < 0x80u) {
		cp = b0;
		i += 1u;
		return true;
	}
	if ((b0 & 0xE0u) == 0xC0u && i + 1u < s.size()) {
		const unsigned char b1 = static_cast<unsigned char>(s[i + 1u]);
		if ((b1 & 0xC0u) == 0x80u) {
			cp = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
			i += 2u;
			return true;
		}
	} else if ((b0 & 0xF0u) == 0xE0u && i + 2u < s.size()) {
		const unsigned char b1 = static_cast<unsigned char>(s[i + 1u]);
		const unsigned char b2 = static_cast<unsigned char>(s[i + 2u]);
		if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
			cp = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
			i += 3u;
			return true;
		}
	} else if ((b0 & 0xF8u) == 0xF0u && i + 3u < s.size()) {
		const unsigned char b1 = static_cast<unsigned char>(s[i + 1u]);
		const unsigned char b2 = static_cast<unsigned char>(s[i + 2u]);
		const unsigned char b3 = static_cast<unsigned char>(s[i + 3u]);
		if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
			cp = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) |
			     (b3 & 0x3Fu);
			i += 4u;
			return true;
		}
	}
	cp = b0;
	i += 1u;
	return true;
}

void wp_append_utf8(std::string &out, uint32_t cp)
{
	if (cp < 0x80u) {
		out.push_back(static_cast<char>(cp));
	} else if (cp < 0x800u) {
		out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
		out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
	} else if (cp < 0x10000u) {
		out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
		out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
		out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
	} else {
		out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
		out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
		out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
		out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
	}
}

bool wp_is_combining_mark(uint32_t cp)
{
	return (cp >= 0x0300u && cp <= 0x036Fu) || (cp >= 0x1AB0u && cp <= 0x1AFFu) ||
	       (cp >= 0x1DC0u && cp <= 0x1DFFu) || (cp >= 0x20D0u && cp <= 0x20FFu) ||
	       (cp >= 0xFE20u && cp <= 0xFE2Fu);
}

uint32_t wp_strip_latin_accent(uint32_t cp)
{
	/* Fold common precomposed Latin-1 Supplement accented letters (U+00C0..U+00FF). */
	if (cp >= 0x00C0u && cp <= 0x00C5u)
		return 'A';
	if (cp == 0x00C7u)
		return 'C';
	if (cp >= 0x00C8u && cp <= 0x00CBu)
		return 'E';
	if (cp >= 0x00CCu && cp <= 0x00CFu)
		return 'I';
	if (cp == 0x00D1u)
		return 'N';
	if ((cp >= 0x00D2u && cp <= 0x00D6u) || cp == 0x00D8u)
		return 'O';
	if (cp >= 0x00D9u && cp <= 0x00DCu)
		return 'U';
	if (cp == 0x00DDu)
		return 'Y';
	if (cp >= 0x00E0u && cp <= 0x00E5u)
		return 'a';
	if (cp == 0x00E7u)
		return 'c';
	if (cp >= 0x00E8u && cp <= 0x00EBu)
		return 'e';
	if (cp >= 0x00ECu && cp <= 0x00EFu)
		return 'i';
	if (cp == 0x00F1u)
		return 'n';
	if ((cp >= 0x00F2u && cp <= 0x00F6u) || cp == 0x00F8u)
		return 'o';
	if (cp >= 0x00F9u && cp <= 0x00FCu)
		return 'u';
	if (cp == 0x00FDu || cp == 0x00FFu)
		return 'y';
	/* Latin Extended-A (U+0100..U+017F) */
	if (cp >= 0x0100u && cp <= 0x0105u)
		return (cp & 1u) ? 'a' : 'A';
	if (cp >= 0x0106u && cp <= 0x010Du)
		return (cp & 1u) ? 'c' : 'C';
	if (cp == 0x010Eu || cp == 0x010Fu)
		return (cp & 1u) ? 'd' : 'D';
	if (cp >= 0x0112u && cp <= 0x011Bu)
		return (cp & 1u) ? 'e' : 'E';
	if (cp >= 0x011Cu && cp <= 0x0123u)
		return (cp & 1u) ? 'g' : 'G';
	if (cp == 0x0124u || cp == 0x0125u)
		return (cp & 1u) ? 'h' : 'H';
	if (cp >= 0x0128u && cp <= 0x0130u)
		return (cp == 0x0130u) ? 'I' : ((cp & 1u) ? 'i' : 'I');
	if (cp == 0x0134u || cp == 0x0135u)
		return (cp & 1u) ? 'j' : 'J';
	if (cp == 0x0136u || cp == 0x0137u)
		return (cp & 1u) ? 'k' : 'K';
	if (cp >= 0x0139u && cp <= 0x0140u)
		return (cp & 1u) ? 'L' : 'l';
	if (cp >= 0x0143u && cp <= 0x0148u)
		return (cp & 1u) ? 'N' : 'n';
	if (cp >= 0x014Cu && cp <= 0x0151u)
		return (cp & 1u) ? 'o' : 'O';
	if (cp >= 0x0154u && cp <= 0x0159u)
		return (cp & 1u) ? 'r' : 'R';
	if (cp >= 0x015Au && cp <= 0x0161u)
		return (cp & 1u) ? 's' : 'S';
	if (cp >= 0x0162u && cp <= 0x0167u)
		return (cp & 1u) ? 't' : 'T';
	if (cp >= 0x0168u && cp <= 0x0173u)
		return (cp & 1u) ? 'u' : 'U';
	if (cp == 0x0174u || cp == 0x0175u)
		return (cp & 1u) ? 'w' : 'W';
	if (cp == 0x0176u || cp == 0x0177u)
		return (cp & 1u) ? 'y' : 'Y';
	if (cp == 0x0178u)
		return 'Y';
	if (cp >= 0x0179u && cp <= 0x017Eu)
		return (cp & 1u) ? 'Z' : 'z';
	/* Vietnamese / Latin Extended Additional (U+1EA0..U+1EF9) */
	if (cp >= 0x1EA0u && cp <= 0x1EB7u)
		return (cp & 1u) ? 'a' : 'A';
	if (cp >= 0x1EB8u && cp <= 0x1EC7u)
		return (cp & 1u) ? 'e' : 'E';
	if (cp >= 0x1EC8u && cp <= 0x1ECBu)
		return (cp & 1u) ? 'i' : 'I';
	if (cp >= 0x1ECCu && cp <= 0x1EE3u)
		return (cp & 1u) ? 'o' : 'O';
	if (cp >= 0x1EE4u && cp <= 0x1EF1u)
		return (cp & 1u) ? 'u' : 'U';
	if (cp >= 0x1EF2u && cp <= 0x1EF9u)
		return (cp & 1u) ? 'y' : 'Y';
	return cp;
}

uint32_t wp_to_lower(uint32_t cp)
{
	if (cp >= 'A' && cp <= 'Z')
		return cp - 'A' + 'a';
	if ((cp >= 0x00C0u && cp <= 0x00D6u) || (cp >= 0x00D8u && cp <= 0x00DEu))
		return cp + 0x20u;
	/* Latin Extended-A alternating upper/lower pairs (U+0130 İ -> 'i') */
	if (cp == 0x0130u)
		return 'i';
	if (cp >= 0x0100u && cp <= 0x0136u && (cp & 1u) == 0u)
		return cp + 1u;
	if (cp >= 0x0139u && cp <= 0x0147u && (cp & 1u) == 1u)
		return cp + 1u;
	if (cp >= 0x014Au && cp <= 0x0176u && (cp & 1u) == 0u)
		return cp + 1u;
	if (cp == 0x0178u)
		return 0x00FFu;
	if (cp >= 0x0179u && cp <= 0x017Du && (cp & 1u) == 1u)
		return cp + 1u;
	/* Greek */
	if ((cp >= 0x0391u && cp <= 0x03A1u) || (cp >= 0x03A3u && cp <= 0x03ABu))
		return cp + 0x20u;
	/* Cyrillic */
	if (cp >= 0x0410u && cp <= 0x042Fu)
		return cp + 0x20u;
	if (cp >= 0x0400u && cp <= 0x040Fu)
		return cp + 0x50u;
	return cp;
}

bool wp_is_whitespace(uint32_t cp)
{
	return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == 0x00A0u ||
	       (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x3000u;
}

bool wp_is_control(uint32_t cp)
{
	if (cp == '\t' || cp == '\n' || cp == '\r')
		return false;
	/* Control (Cc) + Unicode Format (Cf) characters removed by HF BertNormalizer */
	return cp == 0u || cp == 0xFFFDu || (cp < 0x20u) || (cp >= 0x7Fu && cp <= 0x9Fu) ||
	       cp == 0x00ADu || (cp >= 0x0600u && cp <= 0x0605u) ||
	       (cp >= 0x200Bu && cp <= 0x200Fu) || (cp >= 0x202Au && cp <= 0x202Eu) ||
	       (cp >= 0x2060u && cp <= 0x206Fu) || cp == 0xFEFFu;
}

bool wp_is_cjk(uint32_t cp)
{
	return (cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0x3400u && cp <= 0x4DBFu) ||
	       (cp >= 0x20000u && cp <= 0x2A6DFu) || (cp >= 0x2A700u && cp <= 0x2B73Fu) ||
	       (cp >= 0x2B740u && cp <= 0x2B81Fu) || (cp >= 0x2B820u && cp <= 0x2CEAFu) ||
	       (cp >= 0xF900u && cp <= 0xFAFFu) || (cp >= 0x2F800u && cp <= 0x2FA1Fu);
}

bool wp_is_punctuation(uint32_t cp)
{
	if ((cp >= 33u && cp <= 47u) || (cp >= 58u && cp <= 64u) || (cp >= 91u && cp <= 96u) ||
	    (cp >= 123u && cp <= 126u))
		return true;
	return cp == 0x00A1u || cp == 0x00ABu || cp == 0x00B7u || cp == 0x00BBu || cp == 0x00BFu ||
	       (cp >= 0x2010u && cp <= 0x2027u) || (cp >= 0x2030u && cp <= 0x205Eu) ||
	       (cp >= 0x3001u && cp <= 0x303Fu) || (cp >= 0xFF01u && cp <= 0xFF0Fu) ||
	       (cp >= 0xFF1Au && cp <= 0xFF20u) || (cp >= 0xFF3Bu && cp <= 0xFF40u) ||
	       (cp >= 0xFF5Bu && cp <= 0xFF65u);
}
} /* namespace */

std::vector<int32_t> Tokenizer::encode_segment_wordpiece(const std::string &seg) const
{
	std::vector<int32_t> ids;
	if (seg.empty())
		return ids;

	/* 1. BERT normalize + basic pre-tokenize into words/punctuation/CJK pieces. */
	std::vector<std::string> words;
	std::string cur;
	auto flush_cur = [&]() {
		if (!cur.empty()) {
			words.push_back(std::move(cur));
			cur.clear();
		}
	};

	size_t idx = 0u;
	uint32_t cp = 0u;
	while (wp_decode_utf8(seg, idx, cp)) {
		if (wp_is_control(cp))
			continue;
		if (wp_is_whitespace(cp)) {
			flush_cur();
			continue;
		}
		if (wp_strip_accents_) {
			if (wp_is_combining_mark(cp))
				continue;
			cp = wp_strip_latin_accent(cp);
		}
		if (wp_lowercase_)
			cp = wp_to_lower(cp);
		if ((wp_handle_chinese_ && wp_is_cjk(cp)) || wp_is_punctuation(cp)) {
			flush_cur();
			std::string single;
			wp_append_utf8(single, cp);
			words.push_back(std::move(single));
			continue;
		}
		wp_append_utf8(cur, cp);
	}
	flush_cur();

	/* 2. Greedy longest-match WordPiece subword splitting per word. */
	const int32_t fallback_unk = (unk_id_ >= 0) ? unk_id_ : 0;
	for (const std::string &w : words) {
		/* Count UTF-8 codepoints for max_input_chars_per_word check. */
		uint32_t n_chars = 0u;
		std::vector<size_t> char_offsets;
		size_t p = 0u;
		uint32_t dummy = 0u;
		while (p < w.size()) {
			char_offsets.push_back(p);
			wp_decode_utf8(w, p, dummy);
			n_chars++;
		}
		char_offsets.push_back(w.size());

		if (n_chars == 0u)
			continue;
		if (wp_max_word_chars_ > 0u && n_chars > wp_max_word_chars_) {
			ids.push_back(fallback_unk);
			continue;
		}

		bool is_bad = false;
		size_t start_ch = 0u;
		std::vector<int32_t> sub_ids;
		while (start_ch < n_chars) {
			size_t end_ch = n_chars;
			int32_t found = -1;
			while (start_ch < end_ch) {
				const size_t b0 = char_offsets[start_ch];
				const size_t b1 = char_offsets[end_ch];
				std::string cand;
				if (start_ch == 0u && wp_gguf_phantom_space_)
					cand = "\xE2\x96\x81";
				else if (start_ch > 0u)
					cand = wp_prefix_;
				cand.append(w, b0, b1 - b0);
				auto it = token_to_id_.find(cand);
				if (it != token_to_id_.end()) {
					found = it->second;
					break;
				}
				end_ch--;
			}
			if (found < 0) {
				is_bad = true;
				break;
			}
			sub_ids.push_back(found);
			start_ch = end_ch;
		}
		if (is_bad)
			ids.push_back(fallback_unk);
		else
			ids.insert(ids.end(), sub_ids.begin(), sub_ids.end());
	}
	return ids;
}

std::vector<int32_t> Tokenizer::encode(const std::string &text,
				       bool add_bos,
				       bool parse_special) const
{
	std::vector<int32_t> out;
	if (add_bos && bos_id_ >= 0)
		out.push_back(bos_id_);

	if (text.empty())
		return out;

	auto encode_seg = [&](const std::string &seg) {
		if (seg.empty())
			return;
		std::vector<int32_t> part = is_wordpiece_ ? encode_segment_wordpiece(seg)
		                                          : (is_gpt2_ ? encode_segment_gpt2(seg)
		                                                      : encode_segment_spm(seg));
		out.insert(out.end(), part.begin(), part.end());
	};

	if (!parse_special || special_list_.empty()) {
		encode_seg(text);
		return out;
	}

	size_t seg_start = 0;
	size_t i = 0;
	while (i < text.size()) {
		int32_t id = -1;
		const size_t n = match_special(text, i, id);
		if (n == 0u) {
			i++;
			continue;
		}
		if (i > seg_start)
			encode_seg(text.substr(seg_start, i - seg_start));
		out.push_back(id);
		i += n;
		seg_start = i;
	}

	if (seg_start < text.size())
		encode_seg(text.substr(seg_start));

	return out;
}

std::string Tokenizer::decode_token(int32_t token_id) const
{
	if (token_id < 0 || static_cast<size_t>(token_id) >= vocab_.size())
		return "";

	const std::string &tok = vocab_[static_cast<size_t>(token_id)];
	if (special_tokens_.find(tok) != special_tokens_.end())
		return tok;

	if (is_gpt2_) {
		const Gpt2ByteMap &bmap = gpt2_byte_map();
		std::string out;
		out.reserve(tok.size());
		size_t pos = 0;
		while (pos < tok.size()) {
			uint32_t cp = 0;
			size_t clen = decode_utf8(tok, pos, cp);
			if (clen == 0) {
				out.push_back(tok[pos]);
				pos += 1;
				continue;
			}
			auto it = bmap.cp_to_byte.find(cp);
			if (it != bmap.cp_to_byte.end()) {
				out.push_back(static_cast<char>(it->second));
			} else {
				out.append(tok, pos, clen);
			}
			pos += clen;
		}
		return out;
	}

	/* SentencePiece decode */
	uint8_t raw_byte = 0;
	if (parse_spm_byte_token(tok, raw_byte))
		return std::string(1, static_cast<char>(raw_byte));

	std::string out;
	out.reserve(tok.size());
	size_t pos = 0;
	while (pos < tok.size()) {
		if (pos + kSpmSpaceLen <= tok.size() &&
		    tok.compare(pos, kSpmSpaceLen, kSpmSpace) == 0) {
			out.push_back(' ');
			pos += kSpmSpaceLen;
		} else {
			out.push_back(tok[pos]);
			pos += 1;
		}
	}
	return out;
}

std::string Tokenizer::decode(const std::vector<int32_t> &ids) const
{
	std::string out;
	bool at_seg_start = true;

	for (int32_t id : ids) {
		if (id < 0 || static_cast<size_t>(id) >= vocab_.size())
			continue;

		const std::string &raw_tok = vocab_[static_cast<size_t>(id)];
		bool is_sp = (special_tokens_.find(raw_tok) != special_tokens_.end());
		std::string piece = decode_token(id);

		if (is_sp) {
			out.append(piece);
			at_seg_start = true;
			continue;
		}

		if (!is_gpt2_ && at_seg_start &&
		    raw_tok.size() >= kSpmSpaceLen &&
		    raw_tok.compare(0, kSpmSpaceLen, kSpmSpace) == 0 &&
		    !piece.empty() && piece[0] == ' ') {
			piece.erase(0, 1);
		}
		out.append(piece);
		at_seg_start = false;
	}

	return out;
}

std::string Tokenizer::format_chat_prompt(ArchKind arch,
					  const std::string &user_prompt,
					  const std::string &system_prompt) const
{
	if (compiled_template_.valid()) {
		std::vector<ChatMessage> msgs;
		if (!system_prompt.empty())
			msgs.push_back(ChatMessage{"system", system_prompt});
		msgs.push_back(ChatMessage{"user", user_prompt});
		std::vector<ChatSegment> segs;
		std::string              rerr;
		if (render_messages_jinja(msgs, true, true, nullptr, nullptr, segs, &rerr) == 0) {
			std::string joined;
			for (const ChatSegment &s : segs) {
				if (s.token >= 0 && static_cast<size_t>(s.token) < vocab_.size())
					joined += vocab_[static_cast<size_t>(s.token)];
				else
					joined += s.text;
			}
			return joined;
		}
	}
	switch (arch) {
	case ArchKind::Qwen2:
	case ArchKind::Qwen3:
	case ArchKind::Qwen35:
	case ArchKind::Qwen35Moe:
	case ArchKind::Qwen4Exp: {
		std::string out;
		if (!system_prompt.empty()) {
			out += "<|im_start|>system\n";
			out += system_prompt;
			out += "<|im_end|>\n";
		}
		out += "<|im_start|>user\n";
		out += user_prompt;
		out += "<|im_end|>\n<|im_start|>assistant\n";
		return out;
	}
	case ArchKind::Llama4: {
		if (token_to_id_.find("<|header_start|>") != token_to_id_.end() &&
		    token_to_id_.find("<|header_end|>") != token_to_id_.end() &&
		    token_to_id_.find("<|eot|>") != token_to_id_.end()) {
			std::string out =
				(token_to_id_.find("<|begin_of_text|>") != token_to_id_.end())
					? "<|begin_of_text|>"
					: "";
			if (!system_prompt.empty()) {
				out += "<|header_start|>system<|header_end|>\n\n";
				out += system_prompt;
				out += "<|eot|>";
			}
			out += "<|header_start|>user<|header_end|>\n\n";
			out += user_prompt;
			out += "<|eot|><|header_start|>assistant<|header_end|>\n\n";
			return out;
		}
		[[fallthrough]];
	}
	case ArchKind::Llama: {
		if (token_to_id_.find("<|begin_of_text|>") != token_to_id_.end() &&
		    token_to_id_.find("<|start_header_id|>") != token_to_id_.end()) {
			std::string out = "<|begin_of_text|>";
			if (!system_prompt.empty()) {
				out += "<|start_header_id|>system<|end_header_id|>\n\n";
				out += system_prompt;
				out += "<|eot_id|>";
			}
			out += "<|start_header_id|>user<|end_header_id|>\n\n";
			out += user_prompt;
			out += "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
			return out;
		}
		return user_prompt;
	}
	case ArchKind::Mistral: {
		std::string out = "[INST] ";
		if (!system_prompt.empty()) {
			out += system_prompt;
			out += "\n\n";
		}
		out += user_prompt;
		out += " [/INST]";
		return out;
	}
	case ArchKind::Inkling2Loop: {
		std::string out;
		if (!system_prompt.empty()) {
			out += "<|message_system|><|content_text|>";
			out += system_prompt;
			out += "<|end_message|>";
		}
		out += "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>";
		out += "<|message_user|><|content_text|>";
		out += user_prompt;
		out += "<|end_message|>";
		return out;
	}
	case ArchKind::DeepSeekMla:
	case ArchKind::Glm5Next:
	case ArchKind::Bert:
	case ArchKind::ModernBert:
	case ArchKind::Gemma3:
	case ArchKind::NemotronH:
	case ArchKind::Lfm2:
	case ArchKind::GraniteHybrid:
	case ArchKind::Bamba:
		/*
		 * DeepSeek-V3, GLM-4.7, GLM-5.3 and Kimi-K2 ship different chat templates under
		 * their architectures: callers render the checkpoint's own template, the raw
		 * prompt is the neutral default.
		 */
		break;
	case ArchKind::Gemma:
	case ArchKind::Gemma3n: {
		std::string out = "<start_of_turn>user\n";
		if (!system_prompt.empty()) {
			out += system_prompt;
			out += "\n\n";
		}
		out += user_prompt;
		out += "<end_of_turn>\n<start_of_turn>model\n";
		return out;
	}
	case ArchKind::Gemma4: {
		std::string out;
		if (!system_prompt.empty()) {
			out += "<|turn>system\n";
			out += system_prompt;
			out += "<turn|>\n";
		}
		out += "<|turn>user\n";
		out += user_prompt;
		out += "<turn|>\n<|turn>model\n";
		return out;
	}
	case ArchKind::Phi3: {
		std::string out;
		if (!system_prompt.empty()) {
			out += "<|system|>\n";
			out += system_prompt;
			out += "<|end|>\n";
		}
		out += "<|user|>\n";
		out += user_prompt;
		out += "<|end|>\n<|assistant|>\n";
		return out;
	}
	case ArchKind::GptOss: {
		std::string out;
		if (!system_prompt.empty()) {
			out += "<|start|>system<|message|>";
			out += system_prompt;
			out += "<|end|>";
		}
		out += "<|start|>user<|message|>";
		out += user_prompt;
		out += "<|end|><|start|>assistant";
		return out;
	}
	case ArchKind::MiniMaxM2:
		return user_prompt;
	case ArchKind::Cohere: {
		std::string out;
		if (!system_prompt.empty()) {
			out += "<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>";
			out += system_prompt;
			out += "<|END_OF_TURN_TOKEN|>";
		}
		out += "<|START_OF_TURN_TOKEN|><|USER_TOKEN|>";
		out += user_prompt;
		out += "<|END_OF_TURN_TOKEN|><|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>";
		return out;
	}
	case ArchKind::Whisper:
	case ArchKind::Parakeet:
	case ArchKind::Qwen3Tts:
	case ArchKind::Kokoro:
	case ArchKind::OrpheusTts:
		return user_prompt;
	}
	return user_prompt;
}

namespace {

bool read_text_file(const std::string &path, std::string &out)
{
	std::ifstream f(path, std::ios::binary);
	if (!f.is_open())
		return false;
	std::ostringstream ss;
	ss << f.rdbuf();
	out = ss.str();
	return true;
}

std::string join_path(const std::string &dir, const std::string &name)
{
	if (dir.empty())
		return name;
	if (dir.back() == '/')
		return dir + name;
	return dir + "/" + name;
}

} /* namespace */

int Tokenizer::load_from_hf_json(const std::string &dir_path, std::string *err)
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
	is_gpt2_ = true;
	add_bos_default_ = false;
	special_start_.fill(false);
	set_chat_template(std::string());

	JsonValue root;
	std::string tok_raw;
	std::string tok_path = join_path(dir_path, "tokenizer.json");
	if (read_text_file(tok_path, tok_raw)) {
		int rc = json_parse(tok_raw, root, err);
		if (rc != 0 || !root.is_object()) {
			if (err && err->empty())
				set_err(err, "invalid tokenizer.json root object");
			return -EINVAL;
		}
	} else {
		/* Fallback for HF / MLX GPT-2 ByteLevel BPE checkpoints (e.g. Whisper) shipping
		 * vocab.json + merges.txt + optional added_tokens.json without tokenizer.json. */
		std::string vocab_raw;
		if (!read_text_file(join_path(dir_path, "vocab.json"), vocab_raw)) {
			set_err(err, "failed to read " + tok_path);
			return -ENOENT;
		}
		JsonValue vocab_obj;
		if (json_parse(vocab_raw, vocab_obj, err) != 0 || !vocab_obj.is_object()) {
			if (err && err->empty())
				set_err(err, "invalid vocab.json root object");
			return -EINVAL;
		}
		JsonValue merges_arr = JsonValue::make_array();
		std::string merges_raw;
		if (read_text_file(join_path(dir_path, "merges.txt"), merges_raw)) {
			std::istringstream mss(merges_raw);
			std::string mline;
			bool seen_non_empty = false;
			while (std::getline(mss, mline)) {
				if (!mline.empty() && mline.back() == '\r')
					mline.pop_back();
				if (mline.empty())
					continue;
				if (!seen_non_empty) {
					seen_non_empty = true;
					if (mline.rfind("#version", 0u) == 0u)
						continue;
				}
				if (mline.find(' ') != std::string::npos)
					merges_arr.push_back(JsonValue(mline));
			}
		}
		JsonValue added_arr = JsonValue::make_array();
		std::unordered_map<int64_t, bool> seen_added;
		std::string tc_raw;
		if (read_text_file(join_path(dir_path, "tokenizer_config.json"), tc_raw)) {
			JsonValue tcobj;
			if (json_parse(tc_raw, tcobj, nullptr) == 0 && tcobj.is_object()) {
				if (const JsonValue *atd = tcobj.find("added_tokens_decoder");
				    atd && atd->is_object()) {
					for (const auto &kv : atd->as_object()) {
						if (!kv.second.is_object())
							continue;
						char *endp = nullptr;
						long long id =
							std::strtoll(kv.first.c_str(), &endp, 10);
						if (!endp || *endp != '\0' || id < 0 ||
						    seen_added.count(id))
							continue;
						const JsonValue *cv = kv.second.find("content");
						if (!cv || !cv->is_string())
							continue;
						JsonValue e = JsonValue::make_object();
						e["id"] = static_cast<int64_t>(id);
						e["content"] = cv->as_string();
						const JsonValue *sp = kv.second.find("special");
						e["special"] = (sp && sp->is_bool()) ? sp->as_bool()
						                                     : true;
						added_arr.push_back(std::move(e));
						seen_added[id] = true;
					}
				}
			}
		}
		std::string added_raw;
		if (read_text_file(join_path(dir_path, "added_tokens.json"), added_raw)) {
			JsonValue aobj;
			if (json_parse(added_raw, aobj, nullptr) == 0 && aobj.is_object()) {
				for (const auto &kv : aobj.as_object()) {
					if (!kv.second.is_number())
						continue;
					const int64_t id = kv.second.as_int(-1);
					if (id < 0 || seen_added.count(id))
						continue;
					JsonValue e = JsonValue::make_object();
					e["id"] = id;
					e["content"] = kv.first;
					e["special"] = true;
					added_arr.push_back(std::move(e));
					seen_added[id] = true;
				}
			}
		}
		JsonValue model_obj = JsonValue::make_object();
		model_obj["type"] = "BPE";
		model_obj["vocab"] = std::move(vocab_obj);
		model_obj["merges"] = std::move(merges_arr);
		JsonValue pt_obj = JsonValue::make_object();
		pt_obj["type"] = "ByteLevel";
		root = JsonValue::make_object();
		root["model"] = std::move(model_obj);
		root["pre_tokenizer"] = std::move(pt_obj);
		root["added_tokens"] = std::move(added_arr);
	}

	const JsonValue *model = root.find("model");
	if (!model || !model->is_object()) {
		set_err(err, "tokenizer.json missing model object");
		return -EINVAL;
	}

	std::string model_type;
	if (const JsonValue *mt = model->find("type"); mt && mt->is_string())
		model_type = mt->as_string();
	is_wordpiece_ = (model_type == "WordPiece");
	is_gpt2_ = (!is_wordpiece_ && model_type != "Unigram");
	if (is_wordpiece_) {
		if (const JsonValue *pfx = model->find("continuing_subword_prefix");
		    pfx && pfx->is_string())
			wp_prefix_ = pfx->as_string();
		if (const JsonValue *mc = model->find("max_input_chars_per_word");
		    mc && mc->is_number()) {
			int64_t v = mc->as_int(100);
			if (v > 0 && v <= 4096)
				wp_max_word_chars_ = static_cast<uint32_t>(v);
		}
		wp_lowercase_ = false;
		wp_strip_accents_ = false;
		wp_handle_chinese_ = true;
		std::function<void(const JsonValue *)> scan_norm = [&](const JsonValue *n) {
			if (!n || !n->is_object())
				return;
			if (const JsonValue *nt = n->find("type"); nt && nt->is_string()) {
				const std::string &t = nt->as_string();
				if (t == "BertNormalizer") {
					if (const JsonValue *v = n->find("lowercase");
					    v && v->is_bool())
						wp_lowercase_ = v->as_bool(false);
					if (const JsonValue *v = n->find("strip_accents");
					    v && v->is_bool())
						wp_strip_accents_ = v->as_bool(false);
					else if (wp_lowercase_)
						wp_strip_accents_ = true;
					if (const JsonValue *v = n->find("handle_chinese_chars");
					    v && v->is_bool())
						wp_handle_chinese_ = v->as_bool(true);
				} else if (t == "Lowercase") {
					wp_lowercase_ = true;
				} else if (t == "StripAccents" || t == "NFD") {
					wp_strip_accents_ = true;
				} else if (t == "Sequence") {
					if (const JsonValue *arr = n->find("normalizers");
					    arr && arr->is_array()) {
						for (const JsonValue &sub : arr->as_array())
							scan_norm(&sub);
					}
				}
			}
		};
		scan_norm(root.find("normalizer"));
	}

	/* Detect GPT-2 ByteLevel vs SentencePiece Metaspace/ByteFallback (including Sequence nodes) */
	std::function<void(const JsonValue *)> detect_kind = [&](const JsonValue *node) {
		if (!node || !node->is_object())
			return;
		if (const JsonValue *tv = node->find("type"); tv && tv->is_string()) {
			const std::string &t = tv->as_string();
			if (t == "ByteLevel") {
				is_gpt2_ = true;
			} else if (t == "Metaspace" || t == "ByteFallback") {
				is_gpt2_ = false;
			} else if (t == "Replace") {
				if (const JsonValue *pat = node->find("pattern"); pat && pat->is_object()) {
					if (const JsonValue *ps = pat->find("String");
					    ps && ps->is_string() && ps->as_string() == kSpmSpace) {
						is_gpt2_ = false;
					}
				}
			} else if (t == "Sequence") {
				if (const JsonValue *arr = node->find("pretokenizers"); arr && arr->is_array()) {
					for (const JsonValue &sub : arr->as_array())
						detect_kind(&sub);
				}
				if (const JsonValue *arr = node->find("decoders"); arr && arr->is_array()) {
					for (const JsonValue &sub : arr->as_array())
						detect_kind(&sub);
				}
			}
		}
	};
	detect_kind(root.find("pre_tokenizer"));
	detect_kind(root.find("decoder"));

	int64_t max_id = -1;
	const JsonValue *vocab = model->find("vocab");
	if (!vocab) {
		set_err(err, "tokenizer.json missing model.vocab");
		return -EINVAL;
	}
	if (vocab->is_object()) {
		for (const auto &kv : vocab->as_object()) {
			if (kv.second.is_number())
				max_id = std::max(max_id, kv.second.as_int(-1));
		}
	} else if (vocab->is_array()) {
		max_id = static_cast<int64_t>(vocab->as_array().size()) - 1;
	} else {
		set_err(err, "tokenizer.json model.vocab must be object or array");
		return -EINVAL;
	}

	const JsonValue *added = root.find("added_tokens");
	if (added && added->is_array()) {
		for (const JsonValue &entry : added->as_array()) {
			if (!entry.is_object())
				continue;
			if (const JsonValue *idv = entry.find("id"); idv && idv->is_number())
				max_id = std::max(max_id, idv->as_int(-1));
		}
	}

	if (max_id < 0 || max_id > 4000000) {
		set_err(err, "invalid tokenizer.json vocabulary size");
		return -EINVAL;
	}

	size_t n_vocab = static_cast<size_t>(max_id) + 1u;
	vocab_.assign(n_vocab, "");
	scores_.assign(n_vocab, 0.0f);
	token_types_.assign(n_vocab, 1);

	if (vocab->is_object()) {
		for (const auto &kv : vocab->as_object()) {
			if (!kv.second.is_number())
				continue;
			int64_t id = kv.second.as_int(-1);
			if (id < 0 || static_cast<size_t>(id) >= n_vocab)
				continue;
			vocab_[static_cast<size_t>(id)] = kv.first;
			token_to_id_[kv.first] = static_cast<int32_t>(id);
		}
	} else {
		const auto &arr = vocab->as_array();
		for (size_t i = 0; i < arr.size(); i++) {
			if (!arr[i].is_array() || arr[i].as_array().empty())
				continue;
			const auto &pair = arr[i].as_array();
			if (!pair[0].is_string())
				continue;
			vocab_[i] = pair[0].as_string();
			token_to_id_[vocab_[i]] = static_cast<int32_t>(i);
			if (pair.size() >= 2 && pair[1].is_number())
				scores_[i] = static_cast<float>(pair[1].as_double(0.0));
		}
	}

	if (added && added->is_array()) {
		for (const JsonValue &entry : added->as_array()) {
			if (!entry.is_object())
				continue;
			const JsonValue *idv = entry.find("id");
			const JsonValue *cv = entry.find("content");
			if (!idv || !idv->is_number() || !cv || !cv->is_string())
				continue;
			int64_t id = idv->as_int(-1);
			if (id < 0 || static_cast<size_t>(id) >= n_vocab)
				continue;
			const std::string &content = cv->as_string();
			vocab_[static_cast<size_t>(id)] = content;
			token_to_id_[content] = static_cast<int32_t>(id);
			bool is_sp = false;
			if (const JsonValue *sp = entry.find("special"); sp && sp->is_bool())
				is_sp = sp->as_bool(false);
			if (!content.empty()) {
				/*
				 * HuggingFace added_tokens are always matched atomically prior to
				 * BPE/Unigram regardless of "special": false (e.g. Qwen3/3.5/3.6
				 * <think> and </think> tokens).
				 */
				token_types_[static_cast<size_t>(id)] =
					(is_sp || is_special_pattern(content)) ? 3 : 4;
				special_tokens_[content] = static_cast<int32_t>(id);
			}
		}
	}

	/* Also capture any special-looking tokens present in base vocab */
	for (size_t i = 0; i < vocab_.size(); i++) {
		if (!vocab_[i].empty() && is_special_pattern(vocab_[i]) &&
		    special_tokens_.find(vocab_[i]) == special_tokens_.end()) {
			special_tokens_[vocab_[i]] = static_cast<int32_t>(i);
		}
	}

	/* Load BPE merges (handles both "a b" strings and ["a", "b"] 2-element arrays). */
	if (const JsonValue *merges = model->find("merges"); merges && merges->is_array()) {
		const auto &marr = merges->as_array();
		merge_ranks_.reserve(marr.size() * 2u + 16u);
		uint32_t rank = 0;
		for (const JsonValue &m : marr) {
			if (m.is_string()) {
				const std::string &s = m.as_string();
				size_t sp = s.find(' ');
				if (sp != std::string::npos && sp > 0 && sp + 1 < s.size()) {
					merge_ranks_.emplace(
						make_merge_key(s.substr(0, sp), s.substr(sp + 1)),
						rank);
				}
			} else if (m.is_array() && m.as_array().size() == 2u &&
				   m.as_array()[0].is_string() && m.as_array()[1].is_string()) {
				merge_ranks_.emplace(
					make_merge_key(m.as_array()[0].as_string(),
						       m.as_array()[1].as_string()),
					rank);
			}
			rank++;
		}
	}

	/* Optional tokenizer_config.json + config.json for BOS/EOS token IDs */
	auto register_eos_by_str = [&](const std::string &s) {
		auto it = token_to_id_.find(s);
		if (it != token_to_id_.end()) {
			if (eos_id_ < 0)
				eos_id_ = it->second;
			eos_ids_.insert(it->second);
		}
	};

	/* Hugging Face keeps the chat template in chat_template.jinja (preferred) or tokenizer_config.json. */
	std::string chat_tmpl;
	read_text_file(join_path(dir_path, "chat_template.jinja"), chat_tmpl);

	std::string tc_raw;
	if (read_text_file(join_path(dir_path, "tokenizer_config.json"), tc_raw)) {
		JsonValue tc;
		if (json_parse(tc_raw, tc, nullptr) == 0 && tc.is_object()) {
			if (const JsonValue *add_bos = tc.find("add_bos_token");
			    add_bos && add_bos->is_bool())
				add_bos_default_ = add_bos->as_bool(false);

			if (chat_tmpl.empty()) {
				if (const JsonValue *ct = tc.find("chat_template"); ct && ct->is_string())
					chat_tmpl = ct->as_string();
			}

			auto extract_tok_str = [](const JsonValue *v, std::string &out) -> bool {
				if (!v)
					return false;
				if (v->is_string()) {
					out = v->as_string();
					return !out.empty();
				}
				if (v->is_object()) {
					if (const JsonValue *c = v->find("content"); c && c->is_string()) {
						out = c->as_string();
						return !out.empty();
					}
				}
				return false;
			};

			std::string bos_str, eos_str;
			if (extract_tok_str(tc.find("bos_token"), bos_str)) {
				auto it = token_to_id_.find(bos_str);
				if (it != token_to_id_.end())
					bos_id_ = it->second;
			}
			if (extract_tok_str(tc.find("eos_token"), eos_str))
				register_eos_by_str(eos_str);
			auto bind_tok = [&](const char *key, int32_t &dst) {
				std::string s;
				if (extract_tok_str(tc.find(key), s)) {
					auto it = token_to_id_.find(s);
					if (it != token_to_id_.end())
						dst = it->second;
				}
			};
			bind_tok("cls_token", cls_id_);
			bind_tok("sep_token", sep_id_);
			bind_tok("pad_token", pad_id_);
			bind_tok("unk_token", unk_id_);
		}
	}

	set_chat_template(std::move(chat_tmpl));

	auto scan_eos = [&](const JsonValue &obj) {
		auto valid_id = [&](const JsonValue &v, int32_t &out_id) -> bool {
			if (!v.is_number())
				return false;
			int64_t raw = v.as_int(-1);
			if (raw < 0 || static_cast<uint64_t>(raw) >= n_vocab)
				return false;
			out_id = static_cast<int32_t>(raw);
			return true;
		};
		if (const JsonValue *ev = obj.find("eos_token_id")) {
			int32_t id = -1;
			if (valid_id(*ev, id)) {
				if (eos_id_ < 0)
					eos_id_ = id;
				eos_ids_.insert(id);
			} else if (ev->is_array()) {
				for (const JsonValue &e : ev->as_array()) {
					if (valid_id(e, id)) {
						if (eos_id_ < 0)
							eos_id_ = id;
						eos_ids_.insert(id);
					}
				}
			}
		}
		if (bos_id_ < 0) {
			if (const JsonValue *bv = obj.find("bos_token_id")) {
				int32_t id = -1;
				if (valid_id(*bv, id))
					bos_id_ = id;
			}
		}
		if (pad_id_ < 0) {
			if (const JsonValue *pv = obj.find("pad_token_id")) {
				int32_t id = -1;
				if (valid_id(*pv, id))
					pad_id_ = id;
			}
		}
	};

	std::string cfg_raw;
	if (read_text_file(join_path(dir_path, "config.json"), cfg_raw)) {
		JsonValue cfg;
		JsonParseOptions cfg_opts{};
		cfg_opts.allow_nonfinite = true;
		if (json_parse(cfg_raw, cfg, nullptr, cfg_opts) == 0 && cfg.is_object()) {
			scan_eos(cfg);
			if (const JsonValue *tc = cfg.find("text_config"); tc && tc->is_object())
				scan_eos(*tc);
		}
	}

	std::string gcfg_raw;
	if (read_text_file(join_path(dir_path, "generation_config.json"), gcfg_raw)) {
		JsonValue gcfg;
		if (json_parse(gcfg_raw, gcfg, nullptr) == 0 && gcfg.is_object())
			scan_eos(gcfg);
	}

	/* Standard stop tokens */
	const bool has_harmony_return =
		(token_to_id_.find("<|return|>") != token_to_id_.end() ||
	         special_tokens_.find("<|return|>") != special_tokens_.end());
	const char *kCommonEos[] = {
		"<|im_end|>",      "<|endoftext|>", "<|eot_id|>",    "<|eot|>", "<|eom|>",
		"<|end_of_text|>", "</s>",          "<end_of_turn>", "<turn|>", "<|return|>",
	};
	for (const char *s : kCommonEos)
		register_eos_by_str(s);
	if (!has_harmony_return)
		register_eos_by_str("<|end|>");
	if (const JsonValue *ut = model->find("unk_token"); unk_id_ < 0 && ut && ut->is_string()) {
		auto it = token_to_id_.find(ut->as_string());
		if (it != token_to_id_.end())
			unk_id_ = it->second;
	}
	auto fallback_tok = [&](const char *s, int32_t &dst) {
		if (dst >= 0)
			return;
		auto it = token_to_id_.find(s);
		if (it != token_to_id_.end())
			dst = it->second;
	};
	fallback_tok("[CLS]", cls_id_);
	fallback_tok("[SEP]", sep_id_);
	fallback_tok("[PAD]", pad_id_);
	fallback_tok("[UNK]", unk_id_);
	if (cls_id_ < 0 && bos_id_ >= 0)
		cls_id_ = bos_id_;
	if (sep_id_ < 0 && eos_id_ >= 0)
		sep_id_ = eos_id_;

	special_list_.reserve(special_tokens_.size());
	for (const auto &kv : special_tokens_)
		special_list_.push_back(kv.first);
	index_special_tokens();

	return 0;
}

ToolCallFormat tool_call_format_for(ArchKind arch, bool llama3_chat_tokens)
{
	switch (arch) {
	case ArchKind::Qwen2:
	case ArchKind::Qwen3:
		return ToolCallFormat::Hermes;
	case ArchKind::Qwen35:
	case ArchKind::Qwen35Moe:
	case ArchKind::Qwen4Exp:
		return ToolCallFormat::QwenXml;
	case ArchKind::Llama:
	case ArchKind::Llama4:
		return llama3_chat_tokens ? ToolCallFormat::Llama3Json : ToolCallFormat::None;
	case ArchKind::Inkling2Loop:
		return ToolCallFormat::Inkling2;
	case ArchKind::Glm5Next:
		return ToolCallFormat::GlmXml;
	case ArchKind::DeepSeekMla: /* tool-call format depends on checkpoint template/vocab */
		return ToolCallFormat::None;
	case ArchKind::Mistral:
		return ToolCallFormat::Mistral;
	case ArchKind::Gemma:
	case ArchKind::Gemma3n:
		return ToolCallFormat::Gemma;
	case ArchKind::MiniMaxM2:
		return ToolCallFormat::MiniMax;
	case ArchKind::Bert:
	case ArchKind::ModernBert:
	case ArchKind::Gemma3:
	case ArchKind::Gemma4:
	case ArchKind::Cohere:
	case ArchKind::Phi3:
	case ArchKind::GptOss:
	case ArchKind::Whisper:
	case ArchKind::Parakeet:
	case ArchKind::Qwen3Tts:
	case ArchKind::Kokoro:
	case ArchKind::OrpheusTts:
	case ArchKind::NemotronH:
	case ArchKind::Lfm2:
	case ArchKind::GraniteHybrid:
	case ArchKind::Bamba:
		return ToolCallFormat::None;
	}
	return ToolCallFormat::None;
}

const char *tool_call_format_name(ToolCallFormat fmt)
{
	switch (fmt) {
	case ToolCallFormat::Hermes:     return "hermes";
	case ToolCallFormat::QwenXml:    return "qwen-xml";
	case ToolCallFormat::Llama3Json: return "llama3-json";
	case ToolCallFormat::Inkling2:   return "inkling2-json";
	case ToolCallFormat::GlmXml:     return "glm-xml";
	case ToolCallFormat::KimiK2:     return "kimi-k2";
	case ToolCallFormat::Mistral:    return "mistral";
	case ToolCallFormat::DeepSeek:   return "deepseek";
	case ToolCallFormat::Gemma:      return "gemma";
	case ToolCallFormat::MiniMax:    return "minimax";
	case ToolCallFormat::None:       break;
	}
	return "none";
}

const char *chat_template_source_name(ChatTemplateSource src)
{
	switch (src) {
	case ChatTemplateSource::Builtin:  return "builtin";
	case ChatTemplateSource::Embedded: return "embedded";
	case ChatTemplateSource::File:     return "file";
	}
	return "builtin";
}

bool Tokenizer::has_special_token(std::string_view tok) const
{
	const std::string key(tok);
	return special_tokens_.find(key) != special_tokens_.end() ||
	       token_to_id_.find(key) != token_to_id_.end();
}

int32_t Tokenizer::find_special_token_id(std::string_view piece) const
{
	const std::string key(piece);
	auto it = special_tokens_.find(key);
	if (it != special_tokens_.end())
		return it->second;
	auto jt = token_to_id_.find(key);
	return jt != token_to_id_.end() ? static_cast<int32_t>(jt->second) : -1;
}

int Tokenizer::expand_multimodal_prompt(const VisionConfig &vcfg,
					const std::vector<VisionGridGeometry> &geoms,
					const std::vector<int32_t> &raw_ids,
					std::vector<int32_t> &out_ids,
					std::vector<VisionImageSpan> &out_spans,
					std::string *err) const
{
	return expand_multimodal_prompt(vcfg, geoms, {}, raw_ids, out_ids, out_spans, err);
}

int Tokenizer::expand_multimodal_prompt(const VisionConfig &vcfg,
                                        const std::vector<VisionGridGeometry> &image_geoms,
                                        const std::vector<VideoPromptSpec> &video_specs,
                                        const std::vector<int32_t> &raw_ids,
                                        std::vector<int32_t> &out_ids,
                                        std::vector<VisionImageSpan> &out_spans,
                                        std::string *err) const
{
	auto fail = [&](const std::string &msg) {
		if (err)
			*err = msg;
		return -EINVAL;
	};
	auto first_of = [&](std::initializer_list<const char *> names) {
		for (const char *n : names) {
			const int32_t id = find_special_token_id(n);
			if (id >= 0)
				return id;
		}
		return static_cast<int32_t>(-1);
	};

	int32_t image_id = vcfg.image_token_id;
	if (image_id < 0) {
		switch (vcfg.arch) {
		case VisionArch::Qwen3Vl:
			image_id = first_of({"<|image_pad|>", "<|vision_pad|>"});
			break;
		case VisionArch::Pixtral:
			image_id = first_of({"[IMG]"});
			break;
		case VisionArch::SigLip:
			image_id = first_of({"<image_soft_token>", "<start_of_image>"});
			break;
		case VisionArch::Gemma4:
			image_id =
				first_of({"<|image|>", "<image_soft_token>", "<start_of_image>"});
			break;
		case VisionArch::Llama4:
			image_id = first_of({"<|image|>"});
			break;
		default:
			break;
		}
		if (image_id < 0)
			image_id = first_of({"<image>"});
	}
	if (!image_geoms.empty() && image_id < 0)
		return fail("vision: image placeholder token not found in vocabulary");

	int32_t video_id = vcfg.video_token_id;
	if (video_id < 0 && vcfg.arch == VisionArch::Qwen3Vl)
		video_id = first_of({"<|video_pad|>"});
	if (!video_specs.empty()) {
		if (vcfg.arch != VisionArch::Qwen3Vl)
			return fail("vision: native video expansion requires Qwen3-VL vision "
			            "architecture");
		if (video_id < 0)
			return fail("vision: video placeholder token not found in vocabulary");
		if (video_id == image_id)
			return fail("vision: video placeholder token collides with image "
			            "placeholder token");
	}

	int32_t break_id = -1;
	int32_t end_id   = -1;
	if (vcfg.arch == VisionArch::Pixtral) {
		break_id = vcfg.image_break_token_id >= 0 ? vcfg.image_break_token_id : first_of({"[IMG_BREAK]"});
		end_id   = vcfg.image_end_token_id >= 0 ? vcfg.image_end_token_id : first_of({"[IMG_END]"});
	}

	const int32_t vis_start_id = vcfg.vision_start_token_id >= 0
	                                     ? vcfg.vision_start_token_id
	                                     : find_special_token_id("<|vision_start|>");
	const int32_t vis_end_id = vcfg.vision_end_token_id >= 0
	                                   ? vcfg.vision_end_token_id
	                                   : find_special_token_id("<|vision_end|>");

	/*
	 * Gemma 3 chat templates emit a bare <start_of_image>, while Gemma 4 chat templates emit a bare <|image|>
	 * that expands to <|image> + N * <|image|> + <image|> (without duplicating delimiters already present).
	 */
	int32_t siglip_start_id = -1;
	if (vcfg.arch == VisionArch::SigLip) {
		siglip_start_id = vcfg.vision_start_token_id >= 0 ? vcfg.vision_start_token_id
								  : find_special_token_id("<start_of_image>");
		end_id          = vcfg.vision_end_token_id >= 0 ? vcfg.vision_end_token_id
								: find_special_token_id("<end_of_image>");
		if (siglip_start_id == image_id)
			siglip_start_id = -1;
	} else if (vcfg.arch == VisionArch::Gemma4) {
		siglip_start_id = vcfg.vision_start_token_id >= 0
		                          ? vcfg.vision_start_token_id
		                          : first_of({"<|image>", "<start_of_image>"});
		end_id = vcfg.vision_end_token_id >= 0 ? vcfg.vision_end_token_id
		                                       : first_of({"<image|>", "<end_of_image>"});
		if (siglip_start_id == image_id)
			siglip_start_id = -1;
		if (end_id == image_id)
			end_id = -1;
	}

	int32_t llama4_start_id = -1;
	int32_t llama4_end_id = -1;
	int32_t llama4_patch_id = -1;
	int32_t llama4_tile_x_id = -1;
	int32_t llama4_tile_y_id = -1;
	if (vcfg.arch == VisionArch::Llama4) {
		llama4_start_id = vcfg.vision_start_token_id >= 0 ? vcfg.vision_start_token_id
		                                                  : first_of({"<|image_start|>"});
		llama4_end_id = vcfg.vision_end_token_id >= 0 ? vcfg.vision_end_token_id
		                                              : first_of({"<|image_end|>"});
		llama4_patch_id =
			vcfg.patch_token_id >= 0 ? vcfg.patch_token_id : first_of({"<|patch|>"});
		if (llama4_patch_id < 0)
			llama4_patch_id = image_id;
		llama4_tile_x_id = vcfg.tile_x_sep_token_id >= 0
		                           ? vcfg.tile_x_sep_token_id
		                           : first_of({"<|tile_x_separator|>"});
		llama4_tile_y_id = vcfg.tile_y_sep_token_id >= 0
		                           ? vcfg.tile_y_sep_token_id
		                           : first_of({"<|tile_y_separator|>"});
	}

	auto is_bare_start = [&](size_t i) {
		return siglip_start_id >= 0 && raw_ids[i] == siglip_start_id &&
		       (i + 1u >= raw_ids.size() || raw_ids[i + 1u] != image_id);
	};

	size_t n_img_placeholders = 0u;
	size_t n_vid_placeholders = 0u;
	for (size_t i = 0u; i < raw_ids.size(); i++) {
		if (image_id >= 0 && (raw_ids[i] == image_id || is_bare_start(i)))
			n_img_placeholders++;
		else if (video_id >= 0 && raw_ids[i] == video_id)
			n_vid_placeholders++;
	}
	if (n_img_placeholders != image_geoms.size())
		return fail("vision: prompt has " + std::to_string(n_img_placeholders) +
		            " image placeholders but " + std::to_string(image_geoms.size()) +
		            " images supplied");
	if (n_vid_placeholders != video_specs.size())
		return fail("vision: prompt has " + std::to_string(n_vid_placeholders) +
		            " video placeholders but " + std::to_string(video_specs.size()) +
		            " videos supplied");
	for (const VideoPromptSpec &vs : video_specs) {
		if (vs.geom.grid_t == 0u || vs.geom.merged_h == 0u || vs.geom.merged_w == 0u)
			return fail("vision: video spec has empty grid");
		const uint64_t slice_toks =
			static_cast<uint64_t>(vs.geom.merged_h) * vs.geom.merged_w;
		if (slice_toks > 0xffffffffull ||
		    static_cast<uint64_t>(vs.geom.grid_t) * slice_toks > 0xffffffffull)
			return fail("vision: video grid token count overflow");
		if (vs.slice_timestamps_sec.size() != vs.geom.grid_t)
			return fail("vision: video slice timestamp count does not match grid_t");
	}

	out_ids.clear();
	out_spans.clear();
	out_spans.reserve(image_geoms.size() + video_specs.size());
	out_ids.reserve(raw_ids.size());
	size_t img_idx = 0u;
	size_t vid_idx = 0u;
	for (size_t i = 0u; i < raw_ids.size(); i++) {
		const int32_t t          = raw_ids[i];
		const bool    bare_start = is_bare_start(i);
		const bool is_img = (image_id >= 0) && (t == image_id || bare_start);
		const bool is_vid = (!is_img && video_id >= 0 && t == video_id);
		if (!is_img && !is_vid) {
			out_ids.push_back(t);
			continue;
		}
		if (is_img) {
			const VisionGridGeometry &g = image_geoms[img_idx];
			VisionImageSpan span;
			span.grid_t = g.grid_t;
			span.grid_h = g.merged_h;
			span.grid_w = g.merged_w;
			span.image_index = static_cast<uint32_t>(img_idx);
			if (vcfg.arch == VisionArch::Llama4) {
				/* Collapse any pre-existing <|image_start|><|image|><|image_end|> wrapper. */
				bool skip_trailing_end = false;
				if (llama4_start_id >= 0 && !out_ids.empty() &&
				    out_ids.back() == llama4_start_id) {
					out_ids.pop_back();
					if (llama4_end_id >= 0 && i + 1u < raw_ids.size() &&
					    raw_ids[i + 1u] == llama4_end_id)
						skip_trailing_end = true;
				}
				const uint32_t rh = g.tile_rows ? g.tile_rows : 1u;
				const uint32_t rw = g.tile_cols ? g.tile_cols : 1u;
				const uint64_t n_local_u64 = static_cast<uint64_t>(rh) * rw;
				const uint64_t expected_tiles =
					(n_local_u64 > 1u) ? (n_local_u64 + 1u) : 1u;
				const uint64_t tpt_u64 =
					static_cast<uint64_t>(g.merged_h) * g.merged_w;
				if (tpt_u64 == 0u || g.grid_t != expected_tiles ||
				    tpt_u64 > 0xffffffffull / expected_tiles ||
				    g.n_visual_tokens != expected_tiles * tpt_u64)
					return fail("vision: malformed Llama 4 tile geometry");
				const uint32_t tpt = static_cast<uint32_t>(tpt_u64);
				const uint64_t worst_add =
					static_cast<uint64_t>(g.n_visual_tokens) +
					n_local_u64 * 2u + 4u;
				if (out_ids.size() > 0xffffffffull - worst_add)
					return fail("vision: expanded prompt exceeds token offset "
					            "limit");

				if (llama4_start_id >= 0)
					out_ids.push_back(llama4_start_id);
				span.n_tokens = g.n_visual_tokens;
				span.explicit_token_offsets.reserve(span.n_tokens);
				if (n_local_u64 > 1u) {
					for (uint32_t r = 0u; r < rh; ++r) {
						for (uint32_t c = 0u; c < rw; ++c) {
							for (uint32_t k = 0u; k < tpt; ++k) {
								span.explicit_token_offsets
									.push_back(static_cast<
										   uint32_t>(
										out_ids.size()));
								out_ids.push_back(llama4_patch_id);
							}
							if (c + 1u < rw && llama4_tile_x_id >= 0)
								out_ids.push_back(llama4_tile_x_id);
						}
						if (llama4_tile_y_id >= 0)
							out_ids.push_back(llama4_tile_y_id);
					}
				}
				/* Global / single-tile section: <|image|> followed by tpt <|patch|> tokens. */
				out_ids.push_back(image_id);
				for (uint32_t k = 0u; k < tpt; ++k) {
					span.explicit_token_offsets.push_back(
						static_cast<uint32_t>(out_ids.size()));
					out_ids.push_back(llama4_patch_id);
				}
				if (llama4_end_id >= 0)
					out_ids.push_back(llama4_end_id);
				span.token_offset = span.explicit_token_offsets.front();
				if (skip_trailing_end)
					i++;
			} else {
				const bool need_gemma4_wrap =
					(vcfg.arch == VisionArch::Gemma4 && !bare_start);
				if (bare_start)
					out_ids.push_back(t);
				else if (need_gemma4_wrap && siglip_start_id >= 0 &&
				         (out_ids.empty() || out_ids.back() != siglip_start_id))
					out_ids.push_back(siglip_start_id);
				if (out_ids.size() >
				    0xffffffffull - std::max(g.n_visual_tokens, 1u) - 4u)
					return fail("vision: expanded prompt exceeds token offset "
					            "limit");
				span.token_offset = static_cast<uint32_t>(out_ids.size());
				if (vcfg.arch == VisionArch::Pixtral && break_id >= 0) {
					span.n_tokens = g.merged_h * g.merged_w;
					span.explicit_token_offsets.reserve(span.n_tokens);
					for (uint32_t r = 0u; r < g.merged_h; r++) {
						for (uint32_t col = 0u; col < g.merged_w; col++) {
							span.explicit_token_offsets.push_back(
								static_cast<uint32_t>(
									out_ids.size()));
							out_ids.push_back(image_id);
						}
						const bool last = (r + 1u == g.merged_h);
						out_ids.push_back(
							last ? (end_id >= 0 ? end_id : break_id)
							     : break_id);
					}
					if (!span.explicit_token_offsets.empty())
						span.token_offset =
							span.explicit_token_offsets.front();
				} else {
					span.n_tokens = g.n_visual_tokens;
					out_ids.insert(out_ids.end(), g.n_visual_tokens, image_id);
				}
				if ((bare_start || need_gemma4_wrap) && end_id >= 0 &&
				    (i + 1u >= raw_ids.size() || raw_ids[i + 1u] != end_id))
					out_ids.push_back(end_id);
			}
			out_spans.push_back(std::move(span));
			img_idx++;
		} else {
			const VideoPromptSpec &vs = video_specs[vid_idx];
			const VisionGridGeometry &g = vs.geom;
			const uint32_t frame_seqlen = g.merged_h * g.merged_w;
			/* Collapse chat template's outer `<|vision_start|><|video_pad|><|vision_end|>` wrapper. */
			bool skip_trailing_end = false;
			if (vis_start_id >= 0 && vis_end_id >= 0 && !out_ids.empty() &&
			    out_ids.back() == vis_start_id && i + 1u < raw_ids.size() &&
			    raw_ids[i + 1u] == vis_end_id) {
				out_ids.pop_back();
				skip_trailing_end = true;
			}
			for (uint32_t ti = 0u; ti < g.grid_t; ti++) {
				const double raw_ts = vs.slice_timestamps_sec[ti];
				const double ts = (std::isfinite(raw_ts) && raw_ts > 0.0)
				                          ? std::min(raw_ts, 1e9)
				                          : 0.0;
				char ts_buf[64];
				std::snprintf(ts_buf, sizeof(ts_buf), "<%.1f seconds>", ts);
				const std::vector<int32_t> ts_ids =
					encode(ts_buf, /*add_bos=*/false, /*parse_special=*/false);
				out_ids.insert(out_ids.end(), ts_ids.begin(), ts_ids.end());
				if (vis_start_id >= 0)
					out_ids.push_back(vis_start_id);
				if (out_ids.size() > 0xffffffffull - frame_seqlen)
					return fail("vision: expanded prompt exceeds token offset "
					            "limit");
				VisionImageSpan span;
				span.token_offset = static_cast<uint32_t>(out_ids.size());
				span.n_tokens = frame_seqlen;
				span.grid_t = 1u;
				span.grid_h = g.merged_h;
				span.grid_w = g.merged_w;
				span.is_video = true;
				span.video_index = static_cast<uint32_t>(vid_idx);
				span.slice_offset = ti * frame_seqlen;
				out_ids.insert(out_ids.end(), frame_seqlen, video_id);
				if (vis_end_id >= 0)
					out_ids.push_back(vis_end_id);
				out_spans.push_back(std::move(span));
			}
			if (skip_trailing_end)
				i++;
			vid_idx++;
		}
	}
	return 0;
}

int Tokenizer::expand_audio_prompt(const AudioVlmConfig &acfg,
                                   const std::vector<uint32_t> &soft_token_counts,
                                   const std::vector<int32_t> &raw_ids,
                                   std::vector<int32_t> &out_ids,
                                   std::vector<AudioVlmSpan> &out_spans,
                                   std::vector<VisionImageSpan> *existing_vision_spans,
                                   std::string *err) const
{
	auto fail = [&](const std::string &msg) {
		if (err)
			*err = msg;
		return -EINVAL;
	};
	if (soft_token_counts.empty()) {
		out_ids = raw_ids;
		out_spans.clear();
		return 0;
	}
	auto first_of = [&](std::initializer_list<const char *> names) -> int32_t {
		for (const char *n : names) {
			const int32_t id = find_special_token_id(n);
			if (id >= 0)
				return id;
		}
		return -1;
	};
	int32_t audio_id = acfg.audio_token_id;
	if (audio_id < 0)
		audio_id =
			first_of({"<|audio|>", "<|AUDIO|>", "<|audio_pad|>", "<audio_soft_token>"});
	if (audio_id < 0)
		return fail(
			"audio_vlm: audio placeholder token id is not configured or in vocabulary");

	int32_t boa_id = acfg.boa_token_id;
	if (boa_id < 0)
		boa_id = first_of({"<|audio_bos|>", "<|audio_start|>", "<start_of_audio>"});
	if (boa_id == audio_id)
		boa_id = -1;

	int32_t eoa_id = acfg.eoa_token_id;
	if (eoa_id < 0)
		eoa_id = first_of({"<|audio_eos|>", "<|audio_end|>", "<end_of_audio>"});
	if (eoa_id == audio_id)
		eoa_id = -1;

	auto is_bare_boa = [&](size_t i) -> bool {
		return boa_id >= 0 && raw_ids[i] == boa_id &&
		       (i + 1u >= raw_ids.size() || raw_ids[i + 1u] != audio_id);
	};

	size_t n_placeholders = 0u;
	for (size_t i = 0u; i < raw_ids.size(); ++i) {
		if (raw_ids[i] == audio_id || is_bare_boa(i))
			++n_placeholders;
	}
	if (n_placeholders != soft_token_counts.size()) {
		return fail("audio_vlm: prompt has " + std::to_string(n_placeholders) +
		            " audio placeholders but " + std::to_string(soft_token_counts.size()) +
		            " audio clips supplied");
	}
	for (uint32_t cnt : soft_token_counts) {
		if (cnt == 0u)
			return fail("audio_vlm: audio clip has zero soft tokens");
	}

	out_ids.clear();
	out_spans.clear();
	out_spans.reserve(soft_token_counts.size());
	out_ids.reserve(raw_ids.size());
	std::vector<uint32_t> pos_map(raw_ids.size(), 0u);

	size_t audio_idx = 0u;
	for (size_t i = 0u; i < raw_ids.size(); ++i) {
		pos_map[i] = static_cast<uint32_t>(out_ids.size());
		const int32_t t = raw_ids[i];
		const bool bare_boa = is_bare_boa(i);
		if (t != audio_id && !bare_boa) {
			out_ids.push_back(t);
			continue;
		}
		const uint32_t n_tok = soft_token_counts[audio_idx];
		if (bare_boa)
			out_ids.push_back(boa_id);
		AudioVlmSpan sp;
		sp.prompt_offset = static_cast<uint32_t>(out_ids.size());
		sp.n_tokens = n_tok;
		sp.audio_index = static_cast<uint32_t>(audio_idx);
		out_ids.insert(out_ids.end(), n_tok, audio_id);
		if (bare_boa && eoa_id >= 0)
			out_ids.push_back(eoa_id);
		out_spans.push_back(sp);
		++audio_idx;
	}

	if (existing_vision_spans) {
		for (VisionImageSpan &vsp : *existing_vision_spans) {
			if (!vsp.explicit_token_offsets.empty()) {
				for (uint32_t &off : vsp.explicit_token_offsets) {
					if (off < pos_map.size())
						off = pos_map[off];
				}
				vsp.token_offset = vsp.explicit_token_offsets.front();
			} else if (vsp.token_offset < pos_map.size()) {
				vsp.token_offset = pos_map[vsp.token_offset];
			}
		}
	}
	return 0;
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

namespace {

/*
 * Inkling 2 frames every message with single tokens, and its tool-call grammar spells three of them out. To a grammar
 * <|message_model|>, <|content_invoke_tool_json|> and <|end_message|> are plain text (like Qwen's <tool_call>); the other
 * chat markers are control tokens that grammars never emit.
 */
bool is_tool_framing_token(const std::string &t)
{
	return t == "<|message_model|>" ||
	       t == "<|content_invoke_tool_json|>" ||
	       t == "<|end_message|>" ||
	       t == "<|tool_calls_section_begin|>" ||
	       t == "<|tool_call_begin|>" ||
	       t == "<|tool_call_argument_begin|>" ||
	       t == "<|tool_call_end|>" ||
	       t == "<|tool_calls_section_end|>" ||
	       t == "[TOOL_CALLS]" ||
	       t == "[ARGS]" ||
	       t == "<\xef\xbd\x9c" "tool\xe2\x96\x81" "calls\xe2\x96\x81" "begin\xef\xbd\x9c>" ||
	       t == "<\xef\xbd\x9c" "tool\xe2\x96\x81" "call\xe2\x96\x81" "begin\xef\xbd\x9c>" ||
	       t == "<\xef\xbd\x9c" "tool\xe2\x96\x81" "sep\xef\xbd\x9c>" ||
	       t == "<\xef\xbd\x9c" "tool\xe2\x96\x81" "call\xe2\x96\x81" "end\xef\xbd\x9c>" ||
	       t == "<\xef\xbd\x9c" "tool\xe2\x96\x81" "calls\xe2\x96\x81" "end\xef\xbd\x9c>" ||
	       t == "<start_function_call>" ||
	       t == "<end_function_call>" ||
	       t == "<escape>";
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
	if (static_cast<size_t>(id) < token_types_.size() && token_types_[static_cast<size_t>(id)] == 3)
		return true;
	return special_tokens_.find(t) != special_tokens_.end() && is_special_pattern(t);
}

namespace {

std::string trim_copy(std::string_view s)
{
	size_t a = 0, b = s.size();
	while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r'))
		a++;
	while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r'))
		b--;
	return std::string(s.substr(a, b - a));
}

std::string strip_char(std::string_view s, char c, bool left, bool right)
{
	size_t a = 0, b = s.size();
	while (left && a < b && s[a] == c)
		a++;
	while (right && b > a && s[b - 1] == c)
		b--;
	return std::string(s.substr(a, b - a));
}

bool tc_is_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

std::string_view trim_view(std::string_view s)
{
	size_t a = 0, b = s.size();
	while (a < b && tc_is_ws(s[a]))
		a++;
	while (b > a && tc_is_ws(s[b - 1]))
		b--;
	return s.substr(a, b - a);
}

std::string dumps(const JsonValue &v) { return json_dumps_python(v); }

bool parse_ordered(std::string_view text, JsonValue &out)
{
	JsonParseOptions po;
	po.preserve_key_order = true;
	return json_parse(text, out, nullptr, po) == 0;
}

/*
 * Qwen XML tool-call history parameter value: strings verbatim, containers as JSON, other scalars as
 * JSON (Qwen3.6+ `| tojson`) or Python str() (Qwen3.5 `| string`: True/False/None).
 */
std::string xml_param_value(const JsonValue &v, bool json_scalars)
{
	if (v.is_string())
		return v.as_string();
	if (!json_scalars) {
		if (v.is_bool())
			return v.as_bool() ? "True" : "False";
		if (v.is_null())
			return "None";
	}
	return dumps(v);
}

constexpr std::string_view kQwenXmlInstructions =
	"\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
	"<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
	"<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
	"</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
	"- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested "
	"within <tool_call></tool_call> XML tags\n"
	"- Required parameters MUST be specified\n"
	"- You may provide optional reasoning for your function call in natural language BEFORE the function call, "
	"but NOT after\n"
	"- If there is no function call available, answer the question like normal with your current knowledge and do "
	"not tell the user about function calls\n</IMPORTANT>";

/* ------------------------------------------------------------------------ */
/* Chat-template pieces                                                     */
/* ------------------------------------------------------------------------ */

/*
 * Body of the tools system turn. system_text is messages[0] when that is a system message (nullptr
 * otherwise); default_system selects the Qwen2.5 template's built-in persona for that case.
 */
void append_tools_system_body(ToolCallFormat fmt, const JsonValue &tools, const std::string *system_text,
			      bool default_system, std::vector<ChatSegment> &out)
{
	auto lit = [&](std::string s) { out.push_back(ChatSegment{std::move(s), true}); };
	auto usr = [&](std::string s) {
		if (!s.empty())
			out.push_back(ChatSegment{std::move(s), false});
	};
	const JsonValue::Array empty;
	const JsonValue::Array &arr = tools.is_array() ? tools.as_array() : empty;

	if (fmt == ToolCallFormat::Hermes) {
		if (system_text) {
			usr(*system_text);
			lit("\n\n");
		} else if (default_system) {
			lit("You are Qwen, created by Alibaba Cloud. You are a helpful assistant.\n\n");
		}
		lit("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
		    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>");
		for (const JsonValue &t : arr) {
			lit("\n");
			usr(dumps(t));
		}
		lit("\n</tools>\n\nFor each function call, return a json object with function name and arguments "
		    "within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, "
		    "\"arguments\": <args-json-object>}\n</tool_call>");
		return;
	}
	/* ToolCallFormat::QwenXml */
	lit("# Tools\n\nYou have access to the following functions:\n\n<tools>");
	for (const JsonValue &t : arr) {
		lit("\n");
		usr(dumps(t));
	}
	lit("\n</tools>" + std::string(kQwenXmlInstructions));
	if (system_text) {
		const std::string_view sys = trim_view(*system_text);
		if (!sys.empty()) {
			lit("\n\n");
			usr(std::string(sys));
		}
	}
}

void append_llama3_tools_user_prefix(const JsonValue &tools, std::vector<ChatSegment> &out)
{
	out.push_back(ChatSegment{
		"Given the following functions, please respond with a JSON for a function call with its proper "
		"arguments that best answers the given prompt.\n\nRespond in the format {\"name\": function name, "
		"\"parameters\": dictionary of argument name and its value}.Do not use variables.\n\n",
		true});
	if (!tools.is_array())
		return;
	JsonDumpsOptions o;
	o.indent = 4;
	for (const JsonValue &t : tools.as_array()) {
		out.push_back(ChatSegment{json_dumps_python(t, o), false});
		out.push_back(ChatSegment{"\n\n", true});
	}
}

void append_assistant_tool_calls(ToolCallFormat fmt, const std::vector<ChatToolCall> &calls,
				 bool content_nonempty, bool json_scalars, std::vector<ChatSegment> &out)
{
	auto lit = [&](std::string s) { out.push_back(ChatSegment{std::move(s), true}); };
	auto usr = [&](std::string s) {
		if (!s.empty())
			out.push_back(ChatSegment{std::move(s), false});
	};
	for (size_t i = 0; i < calls.size(); i++) {
		const ChatToolCall &c = calls[i];
		JsonValue args;
		const bool args_obj = parse_ordered(c.arguments, args) && args.is_object();
		switch (fmt) {
		case ToolCallFormat::Hermes:
			if (i > 0u || content_nonempty)
				lit("\n");
			lit("<tool_call>\n{\"name\": \"");
			usr(c.name);
			lit("\", \"arguments\": ");
			usr(args_obj ? dumps(args) : c.arguments);
			lit("}\n</tool_call>");
			break;
		case ToolCallFormat::QwenXml:
			if (i == 0u)
				lit(content_nonempty ? "\n\n<tool_call>\n<function=" : "<tool_call>\n<function=");
			else
				lit("\n<tool_call>\n<function=");
			usr(c.name);
			lit(">\n");
			if (args_obj) {
				for (const std::string *k : args.ordered_keys()) {
					const JsonValue &v = *args.find(*k);
					lit("<parameter=");
					usr(*k);
					lit(">\n");
					usr(xml_param_value(v, json_scalars));
					lit("\n</parameter>\n");
				}
			}
			lit("</function>\n</tool_call>");
			break;
		case ToolCallFormat::Llama3Json:
			if (i > 0u)
				lit("\n");
			lit("{\"name\": \"");
			usr(c.name);
			lit("\", \"parameters\": ");
			usr(args_obj ? dumps(args) : c.arguments);
			lit("}");
			break;
		case ToolCallFormat::Inkling2: /* rendered by render_inkling2() */
		case ToolCallFormat::None:
		default:
			break;
		}
	}
}

/* ------------------------------------------------------------------------ */
/* Inkling 2 chat template                                                  */
/* ------------------------------------------------------------------------ */

/* Compact JSON with Python's `separators=(",", ":")`. */
std::string dumps_compact(const JsonValue &v)
{
	JsonDumpsOptions o;
	o.compact = true;
	return json_dumps_python(v, o);
}

/* Copy of v with every object's keys in sorted order, as `json.dumps(sort_keys=True)` writes them. */
JsonValue sorted_keys_copy(const JsonValue &v)
{
	if (v.is_object()) {
		JsonValue o = JsonValue::make_object();
		for (const auto &kv : v.as_object()) /* map order: byte order, which is code point order for UTF-8 */
			o[kv.first] = sorted_keys_copy(kv.second);
		return o;
	}
	if (v.is_array()) {
		JsonValue a = JsonValue::make_array();
		for (const JsonValue &e : v.as_array())
			a.push_back(sorted_keys_copy(e));
		return a;
	}
	return v;
}

/* tool_declare payload: [{"description","name","parameters","type"}, ...], keys sorted at every level, compact. */
std::string inkling2_tool_specs_json(const JsonValue &tools)
{
	auto text_or = [](const JsonValue *v, const char *fallback) {
		return v && v->is_string() && !v->as_string().empty() ? v->as_string() : std::string(fallback);
	};
	JsonValue specs = JsonValue::make_array();
	for (const JsonValue &t : tools.as_array()) {
		const JsonValue *fn = t.find("function");
		if (!fn || !fn->is_object())
			fn = &t;
		const JsonValue *name   = fn->find("name");
		const JsonValue *params = fn->find("parameters");
		JsonValue spec          = JsonValue::make_object();
		spec["description"]     = text_or(fn->find("description"), "");
		spec["name"]            = name ? *name : JsonValue("");
		spec["parameters"]      = params && params->is_object() ? *params : JsonValue::make_object();
		spec["type"]            = text_or(t.find("type"), "function");
		specs.push_back(std::move(spec));
	}
	return dumps_compact(sorted_keys_copy(specs));
}

/* A tool call as the template writes it: {"name":NAME,"args":{...}} with the top-level arguments sorted by key. */
std::string inkling2_call_json(const ChatToolCall &c)
{
	std::string out = "{\"name\":" + dumps_compact(JsonValue(c.name)) + ",\"args\":";
	JsonValue args;
	if (parse_ordered(c.arguments, args) && args.is_object()) {
		std::vector<const std::string *> keys = args.ordered_keys();
		std::sort(keys.begin(), keys.end(), [](const std::string *a, const std::string *b) { return *a < *b; });
		out += '{';
		for (size_t i = 0; i < keys.size(); i++) {
			if (i > 0u)
				out += ',';
			out += dumps_compact(JsonValue(*keys[i])) + ':' + dumps_compact(*args.find(*keys[i]));
		}
		out += '}';
	} else {
		out += c.arguments; /* not a JSON object: nothing to normalize, keep the client's text */
	}
	return out + '}';
}

/* Function name in a tool message's header: its own name, else that of every assistant tool call carrying its id. */
std::string inkling2_tool_header_name(const std::vector<ChatMessage> &messages, const ChatMessage &m)
{
	if (!m.name.empty())
		return m.name;
	std::string names;
	if (m.tool_call_id.empty())
		return names;
	for (const ChatMessage &other : messages) { /* the template scans every message, not only the earlier ones */
		if (other.role != "assistant")
			continue;
		for (const ChatToolCall &c : other.tool_calls) {
			if (c.id == m.tool_call_id)
				names += c.name;
		}
	}
	return names;
}

/*
 * Inkling 2 chat template: every message is <role marker>[name]<content marker>text<|end_message|>, assistant turns are
 * followed by <|content_model_end_sampling|>, tool declarations come first as one system message, and the thinking-effort
 * system message follows the leading system messages. No BOS and no generation prompt: the model starts its own turn.
 * decl is the OpenAI `tools` array to declare (nullptr: none).
 */
void render_inkling2(const std::vector<ChatMessage> &messages, bool enable_thinking, const JsonValue *decl,
		     std::vector<ChatSegment> &out, size_t *out_system_prefix_segments)
{
	auto lit = [&](std::string s) { out.push_back(ChatSegment{std::move(s), true, -1}); };
	auto usr = [&](std::string s) {
		if (!s.empty())
			out.push_back(ChatSegment{std::move(s), false, -1});
	};
	auto message = [&](const char *role_marker, const std::string &name, const char *content_marker, const std::string &text) {
		lit(role_marker);
		usr(name);
		lit(content_marker);
		usr(text);
		lit("<|end_message|>");
	};

	if (decl) {
		lit("<|message_system|>tool_declare<|content_xml|>");
		usr(inkling2_tool_specs_json(*decl));
		lit("<|end_message|>");
	}
	size_t lead = 0;
	while (lead < messages.size() && messages[lead].role == "system")
		lead++;
	for (size_t i = 0; i < lead; i++)
		message("<|message_system|>", "", "<|content_text|>", messages[i].content);
	if ((lead > 0u || decl) && out_system_prefix_segments)
		*out_system_prefix_segments = out.size();
	message("<|message_system|>", "", "<|content_text|>",
		enable_thinking ? "Thinking effort level: 0.9" : "Thinking effort level: 0");

	for (size_t i = lead; i < messages.size(); i++) {
		const ChatMessage &m = messages[i];
		if (m.role == "assistant") {
			const bool has_reasoning = !m.reasoning_content.empty();
			if (has_reasoning)
				message("<|message_model|>", m.name, "<|content_thinking|>", m.reasoning_content);
			/* The text message is left out when an empty answer only accompanies reasoning or tool calls. */
			if (!m.content.empty() || !(has_reasoning || !m.tool_calls.empty()))
				message("<|message_model|>", m.name, "<|content_text|>", m.content);
			for (const ChatToolCall &c : m.tool_calls) {
				lit("<|message_model|>");
				usr(c.name);
				lit("<|content_invoke_tool_json|>");
				usr(inkling2_call_json(c));
				lit("<|end_message|>");
			}
			lit("<|content_model_end_sampling|>");
		} else if (m.role == "tool") {
			message("<|message_tool|>", inkling2_tool_header_name(messages, m), "<|content_text|>", m.content);
		} else if (m.role == "system") {
			message("<|message_system|>", "", "<|content_text|>", m.content);
		} else {
			message("<|message_user|>", "", "<|content_text|>", m.content);
		}
	}
}


} /* namespace */

std::vector<ChatSegment> Tokenizer::render_messages_builtin(ArchKind arch,
							    const std::vector<ChatMessage> &messages,
							    bool add_generation_prompt,
							    bool enable_thinking,
							    const JsonValue *tools,
							    size_t *out_system_prefix_segments) const
{
	std::vector<ChatSegment> out;
	if (out_system_prefix_segments)
		*out_system_prefix_segments = 0u;

	const bool is_qwen = (arch == ArchKind::Qwen2 || arch == ArchKind::Qwen3 ||
			      arch == ArchKind::Qwen35 || arch == ArchKind::Qwen35Moe ||
			      arch == ArchKind::Qwen4Exp);
	const bool is_qwen_thinking_arch = (arch == ArchKind::Qwen3 || arch == ArchKind::Qwen35 ||
					    arch == ArchKind::Qwen35Moe || arch == ArchKind::Qwen4Exp);
	const bool has_llama4_tokens =
		(has_special_token("<|header_start|>") && has_special_token("<|header_end|>") &&
	         has_special_token("<|eot|>"));
	const bool is_llama4 = (arch == ArchKind::Llama4 && has_llama4_tokens);
	const bool is_llama3 = ((arch == ArchKind::Llama || arch == ArchKind::OrpheusTts ||
	                         (arch == ArchKind::Llama4 && !is_llama4)) &&
	                        has_llama3_chat_tokens());
	const bool is_phi3 = (arch == ArchKind::Phi3);
	const bool is_gptoss = (arch == ArchKind::GptOss);
	const bool is_cohere = (arch == ArchKind::Cohere);
	const bool has_gemma3n_tokens =
		(has_special_token("<start_of_turn>") && has_special_token("<end_of_turn>"));
	const bool is_gemma3n = (arch == ArchKind::Gemma3n && has_gemma3n_tokens);
	const bool has_gemma4_tokens =
		(has_special_token("<|turn>") && has_special_token("<turn|>"));
	const bool is_gemma4 = (arch == ArchKind::Gemma4 && has_gemma4_tokens);
	const ToolCallFormat fmt = tool_call_format_for(arch, is_llama3);
	const bool has_tools = tools && tools->is_array() && !tools->as_array().empty() &&
			       fmt != ToolCallFormat::None;

	auto lit = [&](std::string s) { out.push_back(ChatSegment{std::move(s), true, -1}); };
	auto usr = [&](std::string s) {
		if (!s.empty())
			out.push_back(ChatSegment{std::move(s), false, -1});
	};

	if (arch == ArchKind::Inkling2Loop) {
		render_inkling2(messages, enable_thinking, has_tools ? tools : nullptr, out, out_system_prefix_segments);
		return out;
	}

	/* Multimodal parts: text as client text, images as the family's canonical marker. */
	auto image_marker = [&]() -> std::string {
		if (has_special_token("<|vision_start|>") && has_special_token("<|image_pad|>") &&
		    has_special_token("<|vision_end|>"))
			return "<|vision_start|><|image_pad|><|vision_end|>";
		if (has_special_token("[IMG]"))
			return "[IMG]";
		if (has_special_token("<|image>") && has_special_token("<|image|>") &&
		    has_special_token("<image|>"))
			return "<|image><|image|><image|>";
		if (has_special_token("<|image|>"))
			return "<|image|>";
		if (has_special_token("<start_of_image>") && has_special_token("<image_soft_token>") &&
		    has_special_token("<end_of_image>"))
			return "<start_of_image><image_soft_token><end_of_image>";
		if (has_special_token("<image>"))
			return "<image>";
		return std::string();
	};
	auto video_marker = [&]() -> std::string {
		if (has_special_token("<|vision_start|>") && has_special_token("<|video_pad|>") &&
		    has_special_token("<|vision_end|>"))
			return "<|vision_start|><|video_pad|><|vision_end|>";
		if (has_special_token("<|video_pad|>"))
			return "<|video_pad|>";
		return image_marker();
	};
	auto audio_marker = [&]() -> std::string {
		if (has_special_token("<|audio_bos|>") && has_special_token("<|AUDIO|>") &&
		    has_special_token("<|audio_eos|>"))
			return "<|audio_bos|><|AUDIO|><|audio_eos|>";
		if (has_special_token("<|audio_start|>") && has_special_token("<|audio|>") &&
		    has_special_token("<|audio_end|>"))
			return "<|audio_start|><|audio|><|audio_end|>";
		if (has_special_token("<start_of_audio>") && has_special_token("<end_of_audio>")) {
			if (has_special_token("<|audio|>"))
				return "<start_of_audio><|audio|><end_of_audio>";
			return "<start_of_audio>";
		}
		if (has_special_token("<|audio|>"))
			return "<|audio|>";
		if (has_special_token("<|AUDIO|>"))
			return "<|AUDIO|>";
		if (has_special_token("<|audio_pad|>"))
			return "<|audio_pad|>";
		return "<|audio|>";
	};
	auto emit_content = [&](const ChatMessage &m) {
		if (m.parts.empty()) {
			usr(m.content);
			return;
		}
		for (const ChatContentPart &p : m.parts) {
			if (p.kind == ChatContentPart::Kind::Image)
				lit(image_marker());
			else if (p.kind == ChatContentPart::Kind::Video)
				lit(video_marker());
			else if (p.kind == ChatContentPart::Kind::Audio)
				lit(audio_marker());
			else
				usr(p.text);
		}
	};

	auto append_msg = [&](const ChatMessage &m) {
		const std::string role = m.role.empty() ? "user" : m.role;
		if (is_qwen) {
			lit("<|im_start|>");
			usr(role + "\n");
			emit_content(m);
			lit("<|im_end|>\n");
		} else if (is_llama4) {
			lit("<|header_start|>");
			usr(role);
			lit("<|header_end|>\n\n");
			emit_content(m);
			lit("<|eot|>");
		} else if (is_llama3) {
			lit("<|start_header_id|>");
			usr(role);
			lit("<|end_header_id|>\n\n");
			emit_content(m);
			lit("<|eot_id|>");
		} else if (is_phi3) {
			lit("<|" + role + "|>\n");
			emit_content(m);
			lit("<|end|>\n");
		} else if (is_gptoss) {
			lit("<|start|>");
			usr(role);
			lit("<|message|>");
			emit_content(m);
			lit("<|end|>");
		} else if (is_gemma3n) {
			const std::string g_role = (role == "assistant")
			                                   ? "model"
			                                   : (role == "system" ? "user" : role);
			lit("<start_of_turn>");
			usr(g_role + "\n");
			emit_content(m);
			lit("<end_of_turn>\n");
		} else if (is_gemma4) {
			const std::string g_role = (role == "assistant") ? "model" : role;
			lit("<|turn>");
			usr(g_role + "\n");
			emit_content(m);
			lit("<turn|>\n");
		} else if (is_cohere) {
			const char *role_tok = "<|USER_TOKEN|>";
			if (role == "system")
				role_tok = "<|SYSTEM_TOKEN|>";
			else if (role == "assistant" || role == "chatbot")
				role_tok = "<|CHATBOT_TOKEN|>";
			lit(std::string("<|START_OF_TURN_TOKEN|>") + role_tok);
			emit_content(m);
			lit("<|END_OF_TURN_TOKEN|>");
		} else if (!m.parts.empty()) {
			if (!m.role.empty())
				usr(m.role + ": ");
			emit_content(m);
			usr("\n");
		} else {
			std::string plain;
			if (!m.role.empty()) {
				plain += m.role;
				plain += ": ";
			}
			plain += m.content;
			plain += "\n";
			usr(plain);
		}
	};

	/* Assistant turn in the Qwen templates: reasoning wrapping after the last user query + tool calls. */
	auto append_qwen_assistant = [&](const ChatMessage &m, bool after_last_query, bool is_last) {
		std::string content   = m.content;
		std::string reasoning = m.reasoning_content;
		/* Only the thinking templates split </think> history; Qwen2.5 renders content as-is. */
		if (is_qwen_thinking_arch && reasoning.empty()) {
			const size_t e = content.find("</think>");
			if (e != std::string::npos) {
				std::string before = content.substr(0, e);
				const size_t s = before.rfind("<think>");
				reasoning = strip_char(s == std::string::npos ? before : before.substr(s + 7u), '\n', true, true);
				content   = strip_char(std::string_view(content).substr(e + 8u), '\n', true, false);
			}
		}
		bool wrap = false;
		if (fmt == ToolCallFormat::QwenXml) {
			content   = trim_copy(content);
			reasoning = trim_copy(reasoning);
			wrap      = after_last_query;
		} else if (is_qwen_thinking_arch) {
			reasoning = strip_char(reasoning, '\n', true, true);
			wrap      = after_last_query && (is_last || !reasoning.empty());
			if (wrap)
				content = strip_char(content, '\n', true, false);
		}
		lit("<|im_start|>");
		usr("assistant\n");
		if (wrap) {
			lit("<think>\n");
			usr(reasoning);
			lit("\n</think>\n\n");
		}
		usr(content);
		if (!m.tool_calls.empty()) {
			const bool nonempty = (fmt == ToolCallFormat::QwenXml) ? !trim_copy(content).empty() : !content.empty();
			append_assistant_tool_calls(fmt, m.tool_calls, nonempty, qwen_xml_json_scalars_, out);
		}
		lit("<|im_end|>\n");
	};

	if (is_llama3 || (is_llama4 && has_special_token("<|begin_of_text|>")))
		lit("<|begin_of_text|>");
	else if (add_bos_default_ && bos_id_ >= 0)
		out.push_back(ChatSegment{std::string(), true, bos_id_});

	size_t sys_end = 0;
	while (sys_end < messages.size() && messages[sys_end].role == "system")
		sys_end++;

	size_t first = sys_end;
	if (has_tools && is_qwen) {
		/* The Qwen templates fold only messages[0] into the tools turn; later system messages stay separate turns. */
		lit("<|im_start|>");
		usr("system\n");
		append_tools_system_body(fmt, *tools, sys_end > 0u ? &messages[0].content : nullptr,
					 arch == ArchKind::Qwen2, out);
		lit("<|im_end|>\n");
		for (size_t i = 1; i < sys_end; i++)
			append_msg(messages[i]);
	} else if (has_tools && is_llama3) {
		lit("<|start_header_id|>");
		usr("system");
		lit("<|end_header_id|>\n\n");
		lit("Environment: ipython\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n");
		if (sys_end > 0u)
			usr(trim_copy(messages[0].content));
		lit("<|eot_id|>");
		first = sys_end > 0u ? 1u : 0u;
		for (size_t i = first; i < sys_end; i++)
			append_msg(messages[i]);
		first = sys_end;
	} else if (is_gemma3n && sys_end > 0u) {
		/* Gemma 3n has no system turn role; fold leading system text (+ "\n\n") into the
		 * first non-system turn (or a standalone user turn if only system messages exist). */
		std::string sys_text;
		for (size_t i = 0; i < sys_end; i++) {
			std::string piece = messages[i].content;
			if (piece.empty() && !messages[i].parts.empty()) {
				for (const ChatContentPart &p : messages[i].parts) {
					if (p.kind == ChatContentPart::Kind::Text)
						piece += p.text;
				}
			}
			if (piece.empty())
				continue;
			if (!sys_text.empty())
				sys_text += "\n\n";
			sys_text += piece;
		}
		if (first < messages.size()) {
			const ChatMessage &m = messages[first];
			const std::string role = m.role.empty() ? "user" : m.role;
			const std::string g_role = (role == "assistant")
			                                   ? "model"
			                                   : (role == "system" ? "user" : role);
			lit("<start_of_turn>");
			usr(g_role + "\n");
			if (!sys_text.empty())
				usr(sys_text + "\n\n");
			if (out_system_prefix_segments)
				*out_system_prefix_segments = out.size();
			emit_content(m);
			lit("<end_of_turn>\n");
			first++;
		} else if (!sys_text.empty()) {
			lit("<start_of_turn>");
			usr("user\n");
			usr(sys_text);
			lit("<end_of_turn>\n");
			if (out_system_prefix_segments)
				*out_system_prefix_segments = out.size();
		}
	} else {
		for (size_t i = 0; i < sys_end; i++)
			append_msg(messages[i]);
	}
	if (!is_gemma3n && (sys_end > 0u || has_tools) && out_system_prefix_segments)
		*out_system_prefix_segments = out.size();

	if (has_tools && is_llama3 && first < messages.size()) {
		lit("<|start_header_id|>");
		usr("user");
		lit("<|end_header_id|>\n\n");
		append_llama3_tools_user_prefix(*tools, out);
		usr(trim_copy(messages[first].content));
		lit("<|eot_id|>");
		first++;
	}

	/* Qwen templates: index of the last real user query (tool responses do not count). */
	size_t last_query = 0u;
	bool   have_query = false;
	for (size_t i = messages.size(); i-- > 0;) {
		if (messages[i].role != "user")
			continue;
		const std::string c = trim_copy(messages[i].content);
		if (c.rfind("<tool_response>", 0) == 0 && c.size() >= 16u &&
		    c.compare(c.size() - 16u, 16u, "</tool_response>") == 0)
			continue;
		last_query = i;
		have_query = true;
		break;
	}

	for (size_t i = first; i < messages.size(); i++) {
		const ChatMessage &m = messages[i];
		const bool is_last = (i + 1u == messages.size());
		if (is_qwen && m.role == "assistant") {
			append_qwen_assistant(m, have_query && i > last_query, is_last);
		} else if (is_qwen && m.role == "tool") {
			if (i == first || messages[i - 1u].role != "tool") {
				lit("<|im_start|>");
				usr("user");
			}
			lit("\n<tool_response>\n");
			usr(fmt == ToolCallFormat::QwenXml ? trim_copy(m.content) : m.content);
			lit("\n</tool_response>");
			if (is_last || messages[i + 1u].role != "tool")
				lit("<|im_end|>\n");
		} else if (is_llama3 && m.role == "assistant" && !m.tool_calls.empty()) {
			lit("<|start_header_id|>");
			usr("assistant");
			lit("<|end_header_id|>\n\n");
			append_assistant_tool_calls(fmt, m.tool_calls, false, false, out);
			lit("<|eot_id|>");
		} else if (is_llama3 && (m.role == "tool" || m.role == "ipython")) {
			lit("<|start_header_id|>");
			usr("ipython");
			lit("<|end_header_id|>\n\n");
			/* Llama 3.1 template quirk: string content counts as iterable and is rendered via tojson. */
			usr(dumps(JsonValue(m.content)));
			lit("<|eot_id|>");
		} else {
			append_msg(m);
		}
	}

	if (add_generation_prompt) {
		if (is_qwen) {
			lit("<|im_start|>assistant\n");
			if (is_qwen_thinking_arch && !enable_thinking)
				lit("<think>\n\n</think>\n\n");
		} else if (is_llama4) {
			lit("<|header_start|>assistant<|header_end|>\n\n");
		} else if (is_llama3) {
			lit("<|start_header_id|>assistant<|end_header_id|>\n\n");
		} else if (is_phi3) {
			lit("<|assistant|>\n");
		} else if (is_gptoss) {
			lit("<|start|>assistant");
		} else if (is_gemma3n) {
			lit("<start_of_turn>model\n");
		} else if (is_gemma4) {
			lit("<|turn>model\n");
		} else if (is_cohere) {
			lit("<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>");
		}
	}
	return out;
}

int Tokenizer::render_messages_jinja(const std::vector<ChatMessage> &messages,
				     bool add_generation_prompt,
				     bool enable_thinking,
				     const JsonValue *tools,
				     const JsonValue *extra_kwargs,
				     std::vector<ChatSegment> &out,
				     std::string *err,
				     bool *out_raised) const
{
	JinjaContext ctx;
	ctx.add_generation_prompt = add_generation_prompt;
	ctx.enable_thinking       = enable_thinking;
	if (bos_id_ >= 0 && static_cast<size_t>(bos_id_) < vocab_.size())
		ctx.bos_token = vocab_[static_cast<size_t>(bos_id_)];
	if (eos_id_ >= 0 && static_cast<size_t>(eos_id_) < vocab_.size())
		ctx.eos_token = vocab_[static_cast<size_t>(eos_id_)];

	ctx.messages = JsonValue::make_array();
	for (const ChatMessage &m : messages) {
		JsonValue jm = JsonValue::make_object();
		jm["role"]   = m.role.empty() ? std::string("user") : m.role;
		if (!m.parts.empty()) {
			JsonValue arr = JsonValue::make_array();
			for (const ChatContentPart &p : m.parts) {
				JsonValue o = JsonValue::make_object();
				if (p.kind == ChatContentPart::Kind::Image) {
					o["type"] = std::string("image");
				} else if (p.kind == ChatContentPart::Kind::Video) {
					o["type"] = std::string("video");
				} else if (p.kind == ChatContentPart::Kind::Audio) {
					o["type"] = std::string("audio");
				} else {
					o["type"] = std::string("text");
					o["text"] = p.text;
				}
				arr.push_back(std::move(o));
			}
			jm["content"] = std::move(arr);
		} else if (m.content.empty() && !m.tool_calls.empty())
			jm["content"] = JsonValue(nullptr);
		else
			jm["content"] = m.content;
		if (!m.reasoning_content.empty())
			jm["reasoning_content"] = m.reasoning_content;
		if (!m.name.empty())
			jm["name"] = m.name;
		if (!m.tool_call_id.empty())
			jm["tool_call_id"] = m.tool_call_id;
		if (!m.tool_calls.empty()) {
			JsonValue tcs = JsonValue::make_array();
			for (const ChatToolCall &c : m.tool_calls) {
				JsonValue fn = JsonValue::make_object();
				fn["name"]   = c.name;
				JsonValue        parsed_args;
				JsonParseOptions po;
				po.preserve_key_order = true;
				if (json_parse(c.arguments, parsed_args, nullptr, po) == 0 && parsed_args.is_object())
					fn["arguments"] = std::move(parsed_args);
				else
					fn["arguments"] = c.arguments;
				JsonValue tc   = JsonValue::make_object();
				tc["id"]       = c.id;
				tc["type"]     = "function";
				tc["function"] = std::move(fn);
				tcs.push_back(std::move(tc));
			}
			jm["tool_calls"] = std::move(tcs);
		}
		ctx.messages.push_back(std::move(jm));
	}

	if (tools && tools->is_array() && !tools->as_array().empty())
		ctx.tools = *tools;
	if (extra_kwargs && extra_kwargs->is_object())
		ctx.extra_kwargs = *extra_kwargs;

	bool raised = false;
	int rc = compiled_template_.render(ctx, out, err, &raised);
	if (out_raised)
		*out_raised = raised;
	if (rc != 0)
		return rc;

	/* BOS deduplication: prepend bos_id_ once when add_bos_default_ is active and template omitted bos_token.
	 * Only trusted (special == true) segments or bos_id_ can satisfy the leading BOS check. */
	if (add_bos_default_ && bos_id_ >= 0 && static_cast<size_t>(bos_id_) < vocab_.size()) {
		const std::string &bos_tok = vocab_[static_cast<size_t>(bos_id_)];
		std::string        prefix;
		for (const ChatSegment &s : out) {
			if (s.token == bos_id_) {
				prefix = bos_tok;
				break;
			}
			if (s.token >= 0)
				break;
			if (!s.special) {
				if (!s.text.empty())
					break;
				continue;
			}
			prefix += s.text;
			if (prefix.size() >= bos_tok.size())
				break;
		}
		if (bos_tok.empty() || prefix.size() < bos_tok.size() ||
		    prefix.compare(0u, bos_tok.size(), bos_tok) != 0) {
			out.insert(out.begin(), ChatSegment{std::string(), true, bos_id_});
		}
	}
	return 0;
}

std::vector<ChatSegment> Tokenizer::render_messages(ArchKind arch,
						    const std::vector<ChatMessage> &messages,
						    bool add_generation_prompt,
						    bool enable_thinking,
						    const JsonValue *tools,
						    size_t *out_system_prefix_segments,
						    const JsonValue *extra_kwargs) const
{
	if (out_system_prefix_segments)
		*out_system_prefix_segments = 0u;
	if (compiled_template_.valid()) {
		std::vector<ChatSegment> out;
		std::string              rerr;
		if (render_messages_jinja(messages, add_generation_prompt, enable_thinking,
					  tools, extra_kwargs, out, &rerr) == 0) {
			return out;
		}
		if (template_source_ == ChatTemplateSource::Embedded && runtime_fallback_warned_ &&
		    !runtime_fallback_warned_->exchange(true, std::memory_order_relaxed)) {
			CINDER_LOG_WARN("tokenizer",
			                "embedded chat_template runtime error (%s); falling back "
			                "to built-in renderer",
			                rerr.c_str());
		}
	}
	return render_messages_builtin(arch, messages, add_generation_prompt, enable_thinking,
				       tools, out_system_prefix_segments);
}

void Tokenizer::encode_segments(const std::vector<ChatSegment> &segs,
				size_t sys_segments,
				std::vector<int32_t> &out_ids,
				uint32_t *out_system_prefix_len,
				std::vector<size_t> *out_special_boundaries) const
{
	out_ids.clear();
	if (out_system_prefix_len)
		*out_system_prefix_len = 0u;
	if (out_special_boundaries)
		out_special_boundaries->clear();

	/*
	 * Plain text is encoded in maximal runs between special tokens, so BPE pre-tokenization sees the
	 * same text encode() sees for the joined prompt. Adjacent trusted segments are scanned for
	 * special/added tokens as one text; client text joins the pending run but is never scanned.
	 */
	std::string trusted;
	std::string run;
	auto flush_run = [&]() {
		if (run.empty())
			return;
		const std::vector<int32_t> part = encode(run, false, false);
		out_ids.insert(out_ids.end(), part.begin(), part.end());
		run.clear();
	};
	auto flush_trusted = [&]() {
		size_t start = 0;
		for (size_t p = 0; p < trusted.size();) {
			int32_t id = -1;
			const size_t n = match_special(trusted, p, id);
			if (n == 0u) {
				p++;
				continue;
			}
			run.append(trusted, start, p - start);
			flush_run();
			out_ids.push_back(id);
			if (out_special_boundaries)
				out_special_boundaries->push_back(out_ids.size());
			p += n;
			start = p;
		}
		run.append(trusted, start, std::string::npos);
		trusted.clear();
	};

	for (size_t i = 0; i < segs.size(); i++) {
		const ChatSegment &s = segs[i];
		if (i == sys_segments && sys_segments > 0u) {
			/* The system prefix always ends on a run boundary so a PrefixCache checkpoint there stays valid. */
			flush_trusted();
			flush_run();
			if (out_system_prefix_len)
				*out_system_prefix_len = static_cast<uint32_t>(out_ids.size());
		}
		if (s.token >= 0) {
			flush_trusted();
			flush_run();
			out_ids.push_back(s.token);
			if (out_special_boundaries)
				out_special_boundaries->push_back(out_ids.size());
		} else if (s.special) {
			trusted += s.text;
		} else {
			flush_trusted();
			run += s.text;
		}
	}
	flush_trusted();
	flush_run();
	if (sys_segments > 0u && sys_segments == segs.size() && out_system_prefix_len)
		*out_system_prefix_len = static_cast<uint32_t>(out_ids.size());
}

int Tokenizer::format_messages(ArchKind arch,
			       const std::vector<ChatMessage> &messages,
			       bool add_generation_prompt,
			       bool enable_thinking,
			       std::vector<int32_t> &out_ids,
			       uint32_t *out_system_prefix_len,
			       const JsonValue *tools,
			       const JsonValue *extra_kwargs,
			       std::string *err) const
{
	out_ids.clear();
	if (out_system_prefix_len)
		*out_system_prefix_len = 0u;

	if (compiled_template_.valid()) {
		std::vector<ChatSegment> segs;
		std::string              rerr;
		bool                     raised = false;
		int rc = render_messages_jinja(messages, add_generation_prompt, enable_thinking,
					       tools, extra_kwargs, segs, &rerr, &raised);
		if (rc == 0) {
			std::vector<size_t> boundaries;
			encode_segments(segs, 0u, out_ids, nullptr,
					out_system_prefix_len ? &boundaries : nullptr);
			if (out_system_prefix_len) {
				size_t sys_end = 0u;
				while (sys_end < messages.size() && messages[sys_end].role == "system")
					sys_end++;
				const bool has_tools = tools && tools->is_array() && !tools->as_array().empty();
				if (sys_end == messages.size() && !add_generation_prompt && (sys_end > 0u || has_tools)) {
					*out_system_prefix_len = static_cast<uint32_t>(out_ids.size());
				} else if (sys_end > 0u || has_tools) {
					std::vector<ChatMessage> probe_msgs(messages.begin(),
									    messages.begin() + static_cast<ptrdiff_t>(sys_end));
					std::string sentinel = "\x01__cinder_prefix_probe_A__\x01";
					if (sys_end < messages.size() &&
					    messages[sys_end].content.rfind(sentinel, 0u) == 0u) {
						sentinel = "\x01__cinder_prefix_probe_B__\x01";
					}
					probe_msgs.push_back(ChatMessage{"user", std::move(sentinel)});
					std::vector<ChatSegment> probe_segs;
					if (render_messages_jinja(probe_msgs, false, enable_thinking,
								  tools, extra_kwargs, probe_segs, nullptr) == 0) {
						std::vector<int32_t> probe_ids;
						encode_segments(probe_segs, 0u, probe_ids, nullptr, nullptr);
						size_t lcp = 0u;
						const size_t n = std::min(out_ids.size(), probe_ids.size());
						while (lcp < n && out_ids[lcp] == probe_ids[lcp])
							lcp++;
						/* Clamp down to nearest special-token boundary <= lcp. */
						size_t clamped = 0u;
						for (size_t b : boundaries) {
							if (b <= lcp)
								clamped = b;
							else
								break;
						}
						*out_system_prefix_len = static_cast<uint32_t>(clamped);
					}
				}
			}
			return 0;
		}
		if (template_source_ == ChatTemplateSource::File || raised || rc == -E2BIG) {
			if (err)
				*err = rerr;
			return rc;
		}
		if (runtime_fallback_warned_ &&
		    !runtime_fallback_warned_->exchange(true, std::memory_order_relaxed)) {
			CINDER_LOG_WARN("tokenizer",
			                "embedded chat_template runtime error (%s); falling back "
			                "to built-in renderer",
			                rerr.c_str());
		}
	}

	size_t sys_segments = 0u;
	const std::vector<ChatSegment> segs =
		render_messages_builtin(arch, messages, add_generation_prompt, enable_thinking,
					tools, &sys_segments);
	encode_segments(segs, sys_segments, out_ids, out_system_prefix_len, nullptr);
	return 0;
}
} /* namespace cinder */
