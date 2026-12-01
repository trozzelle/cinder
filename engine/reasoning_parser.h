/*
 * Cinder Stage 2b.3a: engine/reasoning_parser.h
 *
 * Header-only incremental <think>...</think> streaming splitter and
 * stop-sequence holdback filter for OpenAI chat/completions streaming.
 */
#ifndef CINDER_ENGINE_REASONING_PARSER_H
#define CINDER_ENGINE_REASONING_PARSER_H

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace cinder {

struct ReasoningDelta {
	std::string reasoning;
	std::string content;
};

/*
 * Incremental parser separating <think>...</think> blocks from normal content
 * even when tag boundaries are split across arbitrary token or byte chunks.
 *
 * If initial_in_think == true (e.g., prompt already ended with "<think>\n"),
 * starts directly inside the thinking block until "</think>" is encountered.
 */
class ReasoningStreamParser {
public:
	explicit ReasoningStreamParser(bool enabled = true, bool initial_in_think = false)
		: enabled_(enabled),
		  state_(initial_in_think ? State::InThink : State::Init) {}

	ReasoningDelta feed(std::string_view chunk)
	{
		ReasoningDelta out;
		if (!enabled_) {
			out.content.assign(chunk);
			return out;
		}
		pending_.append(chunk);
		drain(out, false);
		return out;
	}

	ReasoningDelta finish()
	{
		ReasoningDelta out;
		if (!enabled_)
			return out;
		drain(out, true);
		return out;
	}

private:
	enum class State {
		Init,
		InThink,
		AfterThink,
	};

	static constexpr std::string_view kOpenTag  = "<think>";
	static constexpr std::string_view kCloseTag = "</think>";

	bool        enabled_            = true;
	State       state_              = State::Init;
	bool        strip_post_think_nl_ = false;
	std::string pending_;

	static size_t trailing_prefix_len(std::string_view buf, std::string_view tag)
	{
		size_t max_k = std::min(buf.size(), tag.size() - 1u);
		for (size_t k = max_k; k > 0u; k--) {
			if (buf.compare(buf.size() - k, k, tag.substr(0, k)) == 0)
				return k;
		}
		return 0u;
	}

	void drain(ReasoningDelta &out, bool eof)
	{
		for (;;) {
			if (pending_.empty())
				return;

			if (state_ == State::Init) {
				/* Skip leading whitespace only while deciding whether <think> starts. */
				size_t ws = 0;
				while (ws < pending_.size() &&
				       (pending_[ws] == ' ' || pending_[ws] == '\t' ||
				        pending_[ws] == '\r' || pending_[ws] == '\n'))
					ws++;

				if (ws == pending_.size()) {
					if (eof) {
						out.content.append(pending_);
						pending_.clear();
					}
					return;
				}

				std::string_view rem(pending_.data() + ws, pending_.size() - ws);
				if (rem.size() >= kOpenTag.size()) {
					if (rem.substr(0, kOpenTag.size()) == kOpenTag) {
						pending_.erase(0, ws + kOpenTag.size());
						state_ = State::InThink;
						continue;
					}
					/* Definitely not a <think> block; emit everything as content. */
					out.content.append(pending_);
					pending_.clear();
					state_ = State::AfterThink;
					return;
				}
				/* rem is shorter than "<think>": check if it is a valid prefix. */
				if (!eof && kOpenTag.substr(0, rem.size()) == rem)
					return;
				out.content.append(pending_);
				pending_.clear();
				state_ = State::AfterThink;
				return;
			}

			if (state_ == State::InThink) {
				size_t pos = pending_.find(kCloseTag);
				if (pos != std::string::npos) {
					out.reasoning.append(pending_, 0, pos);
					pending_.erase(0, pos + kCloseTag.size());
					strip_post_think_nl_ = true;
					state_ = State::AfterThink;
					continue;
				}
				if (eof) {
					out.reasoning.append(pending_);
					pending_.clear();
					return;
				}
				size_t keep = trailing_prefix_len(pending_, kCloseTag);
				size_t emit = pending_.size() - keep;
				if (emit > 0u) {
					out.reasoning.append(pending_, 0, emit);
					pending_.erase(0, emit);
				}
				return;
			}

			/* State::AfterThink */
			if (strip_post_think_nl_) {
				if (pending_[0] == '\n')
					pending_.erase(0, 1);
				strip_post_think_nl_ = false;
				if (pending_.empty())
					return;
			}
			out.content.append(pending_);
			pending_.clear();
			return;
		}
	}
};

/*
 * Return the largest prefix length <= max_len of `s` that does not split a
 * multibyte UTF-8 codepoint or end with a truncated UTF-8 lead/continuation
 * sequence. Invalid/stray bytes followed by non-continuation bytes pass
 * through without stalling.
 */
inline size_t utf8_safe_prefix_len(std::string_view s, size_t max_len)
{
	if (max_len == 0u)
		return 0u;
	if (max_len > s.size())
		max_len = s.size();

	/* Back up if max_len lands inside a multibyte UTF-8 sequence. */
	size_t n = max_len;
	while (n > 0u && n < s.size() &&
	       (static_cast<unsigned char>(s[n]) & 0xC0u) == 0x80u) {
		n--;
	}
	if (n == 0u)
		return 0u;

	/* Also check if s[0..n) ends with a truncated UTF-8 lead/continuation sequence. */
	size_t back = 0u;
	while (back < 3u && back < n &&
	       (static_cast<unsigned char>(s[n - 1u - back]) & 0xC0u) == 0x80u) {
		back++;
	}
	if (back < n) {
		unsigned char lead = static_cast<unsigned char>(s[n - 1u - back]);
		size_t expected = 1u;
		if ((lead & 0xE0u) == 0xC0u)
			expected = 2u;
		else if ((lead & 0xF0u) == 0xE0u)
			expected = 3u;
		else if ((lead & 0xF8u) == 0xF0u)
			expected = 4u;
		if (expected > 1u && (back + 1u) < expected)
			n -= (back + 1u);
	}
	return n;
}

/*
 * Buffers trailing incomplete UTF-8 byte sequences across streaming token
 * boundaries (e.g. ByteLevel BPE CJK/emoji split across 2-3 tokens) so every
 * emitted SSE JSON chunk contains complete UTF-8 codepoints.
 */
class Utf8StreamBuffer {
public:
	std::string feed(std::string_view chunk)
	{
		if (chunk.empty())
			return {};
		buf_.append(chunk);
		size_t emit_len = utf8_safe_prefix_len(buf_, buf_.size());
		if (emit_len == 0u)
			return {};
		if (emit_len == buf_.size()) {
			std::string emit = std::move(buf_);
			buf_.clear();
			return emit;
		}
		std::string emit = buf_.substr(0u, emit_len);
		buf_.erase(0u, emit_len);
		return emit;
	}

	std::string finish()
	{
		if (buf_.empty())
			return {};
		std::string emit = std::move(buf_);
		buf_.clear();
		return emit;
	}

private:
	std::string buf_;
};

/*
 * Holds back only bytes that match a trailing prefix of any configured stop
 * sequence (plus any trailing incomplete UTF-8 sequence) so stop sequences
 * are trimmed cleanly without leaking bytes or splitting multibyte UTF-8.
 */
class StopSequenceFilter {
public:
	explicit StopSequenceFilter(std::vector<std::string> stops = {})
	{
		for (auto &s : stops) {
			if (!s.empty())
				stops_.push_back(std::move(s));
		}
	}

	bool active() const { return !stops_.empty(); }
	bool stopped() const { return stopped_; }
	const std::string &matched_stop() const { return matched_stop_; }

	std::string feed(std::string_view chunk)
	{
		if (stopped_)
			return {};
		if (stops_.empty())
			return std::string(chunk);

		buf_.append(chunk);
		size_t best_pos = std::string::npos;
		size_t best_idx = 0;
		for (size_t i = 0; i < stops_.size(); i++) {
			size_t pos = buf_.find(stops_[i]);
			if (pos != std::string::npos && pos < best_pos) {
				best_pos = pos;
				best_idx = i;
			}
		}
		if (best_pos != std::string::npos) {
			std::string emit = buf_.substr(0, best_pos);
			matched_stop_ = stops_[best_idx];
			buf_.clear();
			stopped_ = true;
			return emit;
		}

		size_t hold = 0u;
		for (const std::string &st : stops_) {
			const size_t max_k = std::min(buf_.size(), st.size() - 1u);
			for (size_t k = max_k; k > hold; k--) {
				if (buf_.compare(buf_.size() - k, k, st, 0u, k) == 0) {
					hold = k;
					break;
				}
			}
		}

		if (buf_.size() <= hold)
			return {};
		size_t emit_len = utf8_safe_prefix_len(buf_, buf_.size() - hold);
		if (emit_len == 0u)
			return {};
		std::string emit = buf_.substr(0, emit_len);
		buf_.erase(0, emit_len);
		return emit;
	}

	std::string finish()
	{
		if (stopped_ || buf_.empty())
			return {};
		std::string emit = std::move(buf_);
		buf_.clear();
		return emit;
	}

private:
	std::vector<std::string> stops_;
	std::string              buf_;
	bool                     stopped_ = false;
	std::string              matched_stop_;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_REASONING_PARSER_H */
