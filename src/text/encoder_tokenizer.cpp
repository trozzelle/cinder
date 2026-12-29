/*
 * Cinder: engine/encoder_tokenizer.cpp
 *
 * Tokenizer framing helpers for embedding models and rerankers.
 */
#include "text/encoder_tokenizer.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <utility>

namespace cinder
{

int encode_embedding_sequence(const Tokenizer &tok, const ModelConfig &cfg, const std::string &text,
                              uint32_t max_len, std::vector<int32_t> &out_ids,
                              std::vector<int32_t> &out_type_ids, bool truncate)
{
	out_ids.clear();
	out_type_ids.clear();

	std::vector<int32_t> body = tok.encode(text, /*add_bos=*/false, /*parse_special=*/false);
	const uint32_t cap = (max_len > 0u) ? max_len : cfg.max_seq_len;

	if (cfg.is_bert() || cfg.is_modernbert()) {
		const int32_t cls_tok = (tok.cls_id() >= 0) ? tok.cls_id() : tok.bos_id();
		const int32_t sep_tok = (tok.sep_id() >= 0) ? tok.sep_id() : tok.eos_id();
		const size_t overhead = (cls_tok >= 0 ? 1u : 0u) + (sep_tok >= 0 ? 1u : 0u);
		if (truncate && cap > overhead && body.size() > cap - overhead)
			body.resize(cap - overhead);
		if (cls_tok >= 0)
			out_ids.push_back(cls_tok);
		out_ids.insert(out_ids.end(), body.begin(), body.end());
		if (sep_tok >= 0)
			out_ids.push_back(sep_tok);
		out_type_ids.assign(out_ids.size(), 0);
		return 0;
	}

	if (cfg.is_gemma3() && cfg.is_bidirectional()) {
		const int32_t bos_tok = tok.bos_id();
		const int32_t eos_tok = tok.eos_id();
		const size_t overhead = (bos_tok >= 0 ? 1u : 0u) + (eos_tok >= 0 ? 1u : 0u);
		if (truncate && cap > overhead && body.size() > cap - overhead)
			body.resize(cap - overhead);
		if (bos_tok >= 0)
			out_ids.push_back(bos_tok);
		out_ids.insert(out_ids.end(), body.begin(), body.end());
		if (eos_tok >= 0)
			out_ids.push_back(eos_tok);
		return 0;
	}

	if (cfg.encoder.append_eos_for_embed) {
		int32_t eos_tok = -1;
		{
			std::vector<int32_t> eot = tok.encode("<|endoftext|>", /*add_bos=*/false,
			                                      /*parse_special=*/true);
			if (eot.size() == 1u && eot[0] >= 0)
				eos_tok = eot[0];
		}
		if (eos_tok < 0 && tok.pad_id() >= 0)
			eos_tok = tok.pad_id();
		if (eos_tok < 0)
			eos_tok = tok.eos_id();
		const bool need_eos = (eos_tok >= 0 && (body.empty() || body.back() != eos_tok));
		const size_t overhead = need_eos ? 1u : 0u;
		if (truncate && cap > overhead && body.size() > cap - overhead)
			body.resize(cap - overhead);
		out_ids = std::move(body);
		if (need_eos)
			out_ids.push_back(eos_tok);
		return 0;
	}

	if (truncate && cap > 0u && body.size() > cap)
		body.resize(cap);
	out_ids = std::move(body);
	return 0;
}

int encode_rerank_pair(const Tokenizer &tok, const ModelConfig &cfg, const std::string &query,
                       const std::string &doc, uint32_t max_len, std::vector<int32_t> &out_ids,
                       std::vector<int32_t> &out_type_ids)
{
	out_ids.clear();
	out_type_ids.clear();
	const uint32_t cap = (max_len > 0u) ? max_len : cfg.max_seq_len;
	const int32_t cls_tok = (tok.cls_id() >= 0) ? tok.cls_id() : tok.bos_id();
	const int32_t sep_tok = (tok.sep_id() >= 0) ? tok.sep_id() : tok.eos_id();
	const bool double_sep = cfg.encoder.is_roberta_framing;

	const size_t specials =
		(cls_tok >= 0 ? 1u : 0u) + (sep_tok >= 0 ? (double_sep ? 3u : 2u) : 0u);
	if (cap <= specials)
		return -EINVAL;

	std::vector<int32_t> q_ids = tok.encode(query, /*add_bos=*/false, /*parse_special=*/false);
	std::vector<int32_t> d_ids = tok.encode(doc, /*add_bos=*/false, /*parse_special=*/false);

	const size_t budget = cap - specials;
	if (q_ids.size() + d_ids.size() > budget) {
		/* Preserve query up to half-budget first; then trim longest-first. */
		const size_t q_keep_cap = std::max<size_t>(1u, budget / 2u);
		if (q_ids.size() <= q_keep_cap) {
			d_ids.resize(budget - q_ids.size());
		} else {
			while (q_ids.size() + d_ids.size() > budget) {
				if (d_ids.size() >= q_ids.size() && !d_ids.empty())
					d_ids.pop_back();
				else if (!q_ids.empty())
					q_ids.pop_back();
				else
					break;
			}
		}
	}

	const bool use_seg1 = (cfg.is_bert() && !double_sep && cfg.encoder.type_vocab_size >= 2u);
	if (cls_tok >= 0) {
		out_ids.push_back(cls_tok);
		out_type_ids.push_back(0);
	}
	for (int32_t id : q_ids) {
		out_ids.push_back(id);
		out_type_ids.push_back(0);
	}
	if (sep_tok >= 0) {
		out_ids.push_back(sep_tok);
		out_type_ids.push_back(0);
		if (double_sep) {
			out_ids.push_back(sep_tok);
			out_type_ids.push_back(0);
		}
	}
	for (int32_t id : d_ids) {
		out_ids.push_back(id);
		out_type_ids.push_back(use_seg1 ? 1 : 0);
	}
	if (sep_tok >= 0) {
		out_ids.push_back(sep_tok);
		out_type_ids.push_back(use_seg1 ? 1 : 0);
	}
	return 0;
}

int encode_causal_rerank_prompt(const Tokenizer &tok, const ModelConfig &cfg,
                                const std::string &instruction, const std::string &query,
                                const std::string &doc, uint32_t max_len,
                                std::vector<int32_t> &out_prefix_ids,
                                std::vector<int32_t> &out_suffix_ids)
{
	out_prefix_ids.clear();
	out_suffix_ids.clear();

	const std::string eff_inst =
		instruction.empty() ? std::string("Given a web search query, retrieve relevant "
	                                          "passages that answer the query")
				    : instruction;

	const uint32_t cap = (max_len > 0u) ? max_len : cfg.max_seq_len;

	/* Build query-invariant prefix and document-dependent suffix using trusted special tokens. */
	const std::string sys_hdr =
		"<|im_start|>system\n"
		"Judge whether the Document meets the requirements based on the Query and the "
		"Instruct provided. "
		"Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
		"<|im_start|>user\n";
	const std::string doc_prefix = "<Document>: ";
	const std::string tail_tpl = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

	std::vector<int32_t> hdr_ids =
		tok.encode(sys_hdr, /*add_bos=*/false, /*parse_special=*/true);
	std::vector<int32_t> iq_ids =
		tok.encode("<Instruct>: " + eff_inst + "\n<Query>: " + query + "\n",
	                   /*add_bos=*/false, /*parse_special=*/false);
	std::vector<int32_t> doc_p_ids =
		tok.encode(doc_prefix, /*add_bos=*/false, /*parse_special=*/false);
	std::vector<int32_t> doc_ids = tok.encode(doc, /*add_bos=*/false, /*parse_special=*/false);
	std::vector<int32_t> tail_ids =
		tok.encode(tail_tpl, /*add_bos=*/false, /*parse_special=*/true);

	const size_t fixed_min = hdr_ids.size() + doc_p_ids.size() + tail_ids.size();
	if (cap <= fixed_min)
		return -EINVAL;

	const size_t budget = cap - fixed_min;
	if (iq_ids.size() + doc_ids.size() > budget) {
		const size_t half = std::max<size_t>(1u, budget / 2u);
		const size_t doc_keep = std::min(doc_ids.size(), budget - half);
		const size_t iq_keep = std::max(half, budget - doc_keep);
		if (iq_ids.size() > iq_keep)
			iq_ids.resize(iq_keep);
		if (doc_ids.size() > budget - iq_ids.size())
			doc_ids.resize(budget - iq_ids.size());
	}

	out_prefix_ids.reserve(hdr_ids.size() + iq_ids.size());
	out_prefix_ids.insert(out_prefix_ids.end(), hdr_ids.begin(), hdr_ids.end());
	out_prefix_ids.insert(out_prefix_ids.end(), iq_ids.begin(), iq_ids.end());

	out_suffix_ids.reserve(doc_p_ids.size() + doc_ids.size() + tail_ids.size());
	out_suffix_ids.insert(out_suffix_ids.end(), doc_p_ids.begin(), doc_p_ids.end());
	out_suffix_ids.insert(out_suffix_ids.end(), doc_ids.begin(), doc_ids.end());
	out_suffix_ids.insert(out_suffix_ids.end(), tail_ids.begin(), tail_ids.end());
	return 0;
}

bool encoder_resolve_yes_no_tokens(const Tokenizer &tok, int32_t &yes_id, int32_t &no_id)
{
	yes_id = -1;
	no_id = -1;
	for (const char *y : {"yes", "Yes"}) {
		std::vector<int32_t> v = tok.encode(y, /*add_bos=*/false, /*parse_special=*/false);
		if (v.size() == 1u && v[0] >= 0) {
			yes_id = v[0];
			break;
		}
	}
	for (const char *n : {"no", "No"}) {
		std::vector<int32_t> v = tok.encode(n, /*add_bos=*/false, /*parse_special=*/false);
		if (v.size() == 1u && v[0] >= 0) {
			no_id = v[0];
			break;
		}
	}
	return yes_id >= 0 && no_id >= 0 && yes_id != no_id;
}

} /* namespace cinder */
