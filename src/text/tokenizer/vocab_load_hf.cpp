/*
 * Cinder: text/tokenizer/vocab_load_hf.cpp
 */

#include "text/tokenizer/internal/tokenizer_internal.h"
#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace cinder
{
using namespace cinder::tok_detail;

namespace
{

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
				if (const JsonValue *pat = node->find("pattern");
				    pat && pat->is_object()) {
					if (const JsonValue *ps = pat->find("String");
					    ps && ps->is_string() && ps->as_string() == kSpmSpace) {
						is_gpt2_ = false;
					}
				}
			} else if (t == "Sequence") {
				if (const JsonValue *arr = node->find("pretokenizers");
				    arr && arr->is_array()) {
					for (const JsonValue &sub : arr->as_array())
						detect_kind(&sub);
				}
				if (const JsonValue *arr = node->find("decoders");
				    arr && arr->is_array()) {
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
				merge_ranks_.emplace(make_merge_key(m.as_array()[0].as_string(),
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
				if (const JsonValue *ct = tc.find("chat_template");
				    ct && ct->is_string())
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
					if (const JsonValue *c = v->find("content");
					    c && c->is_string()) {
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

} /* namespace cinder */
