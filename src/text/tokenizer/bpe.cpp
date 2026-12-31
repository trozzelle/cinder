/*
 * Cinder: text/tokenizer/bpe.cpp
 */

#include "text/tokenizer/internal/tokenizer_internal.h"
#include <queue>

namespace cinder
{
using namespace cinder::tok_detail;

namespace tok_detail
{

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
		int left;
		int right;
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
		if (!ln.alive || !rn.alive || ln.next != c.right || ln.version != c.left_ver ||
		    rn.version != c.right_ver) {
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

} /* namespace tok_detail */

std::vector<int32_t> Tokenizer::encode_segment_gpt2(const std::string &seg) const
{
	std::vector<int32_t> ids;
	if (seg.empty())
		return ids;

	const Gpt2ByteMap &bmap = gpt2_byte_map();
	std::vector<std::string> chunks =
		pre_o200k_ ? pretokenize_o200k(seg) : pretokenize_gpt2(seg);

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
			float score;
			int left;
			int right;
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

std::vector<int32_t> Tokenizer::encode(const std::string &text, bool add_bos,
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

		if (!is_gpt2_ && at_seg_start && raw_tok.size() >= kSpmSpaceLen &&
		    raw_tok.compare(0, kSpmSpaceLen, kSpmSpace) == 0 && !piece.empty() &&
		    piece[0] == ' ') {
			piece.erase(0, 1);
		}
		out.append(piece);
		at_seg_start = false;
	}

	return out;
}

} /* namespace cinder */
