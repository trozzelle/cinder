/*
 * Cinder Track C: engine/grammar.h
 *
 * Zero-dependency grammar-constrained decoding for cinder-serve structured
 * outputs and forced tool calls:
 *
 *   - Grammar / GrammarBuilder: byte-level context-free grammar IR (byte sets,
 *     counted byte-set repetition, "text until pattern", rule references) with a
 *     build-time check that rejects left recursion through nullable prefixes.
 *   - GrammarMatcher: persistent-stack (graph-structured) recognizer with tail
 *     call elimination, so repetitions never grow the stack. All per-token work
 *     reuses preallocated buffers; no heap allocation in steady state.
 *   - TokenTrie: per-tokenizer byte trie shared by all requests, with cached
 *     per-byte-set tables used by the token-mask fast path inside strings.
 *   - JsonSchemaCompiler: JSON Schema subset -> grammar rules.
 *   - GrammarConstraint: TokenConstraint implementation driving the decode loop
 *     (optionally activating only after a trigger such as "</think>").
 */
#ifndef CINDER_ENGINE_GRAMMAR_H
#define CINDER_ENGINE_GRAMMAR_H

#include "base/json.h"
#include "text/token_constraint.h"

#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cinder {

class Tokenizer;

/* 256-bit set of byte values. */
struct ByteSet {
	std::array<uint64_t, 4> w{};

	bool test(uint8_t b) const { return ((w[b >> 6] >> (b & 63u)) & 1u) != 0u; }
	void set(uint8_t b) { w[b >> 6] |= (uint64_t{1} << (b & 63u)); }
	void set_range(uint8_t lo, uint8_t hi)
	{
		for (unsigned c = lo; c <= hi; c++)
			set(static_cast<uint8_t>(c));
	}
	ByteSet complement() const
	{
		ByteSet r;
		for (size_t i = 0; i < 4u; i++)
			r.w[i] = ~w[i];
		return r;
	}
	bool empty() const { return (w[0] | w[1] | w[2] | w[3]) == 0u; }
	bool operator==(const ByteSet &o) const { return w == o.w; }

	static ByteSet of(uint8_t b)
	{
		ByteSet s;
		s.set(b);
		return s;
	}
};

struct ByteSetHash {
	size_t operator()(const ByteSet &s) const
	{
		uint64_t h = 0x9E3779B97F4A7C15ull;
		for (uint64_t x : s.w)
			h = (h ^ x) * 0x100000001B3ull;
		return static_cast<size_t>(h ^ (h >> 29));
	}
};

constexpr uint32_t kGrammarRepInf = 0xFFFFFFFFu;

enum class GElemKind : uint8_t {
	End   = 0, /* terminates an alternative */
	Chars = 1, /* one byte from sets[arg] */
	Rep   = 2, /* min..max bytes from sets[arg] (max == kGrammarRepInf: unbounded) */
	Until = 3, /* any bytes up to and including the first occurrence of patterns[arg] */
	Ref   = 4, /* rule arg */
};

struct GElem {
	GElemKind kind = GElemKind::End;
	uint32_t  arg  = 0u;
	uint32_t  min  = 0u;
	uint32_t  max  = 0u;
};

/* Compiled immutable grammar. */
struct Grammar {
	struct UntilPattern {
		std::string           pat;
		std::vector<uint16_t> dfa; /* KMP automaton: dfa[k * 256 + byte] -> next matched length */
		uint32_t              first_excl_set = 0u; /* sets[] index: all bytes except pat[0] */
	};

	std::vector<GElem>                 elems;     /* flattened alternatives, each ends with End */
	std::vector<uint32_t>              alt_begin; /* rule r alternatives: alt_starts[alt_begin[r] .. alt_begin[r+1]) */
	std::vector<uint32_t>              alt_starts;
	std::vector<ByteSet>               sets;
	std::vector<UntilPattern>          patterns;
	std::vector<uint8_t>               nullable; /* per rule: derives the empty string */
	uint32_t                           root = 0u;
};

class GrammarBuilder {
public:
	using Seq = std::vector<GElem>;

	/* Element budget across all alternatives (bounded repetition expansions count). */
	static constexpr size_t kMaxElems = size_t{1} << 18;
	static constexpr size_t kMaxRules = size_t{1} << 16;

	uint32_t add_rule();
	void     add_alt(uint32_t rule, Seq seq);

	GElem chars(const ByteSet &s);
	GElem byte(uint8_t b) { return chars(ByteSet::of(b)); }
	GElem rep(const ByteSet &s, uint32_t min, uint32_t max);
	GElem until(std::string_view pattern);
	static GElem ref(uint32_t rule) { return GElem{GElemKind::Ref, rule, 0u, 0u}; }

	static void append(Seq &dst, const Seq &src) { dst.insert(dst.end(), src.begin(), src.end()); }
	void        append_literal(Seq &dst, std::string_view lit);
	Seq         literal(std::string_view lit)
	{
		Seq s;
		append_literal(s, lit);
		return s;
	}

	/* Rule matching exactly one of the given sequences. */
	uint32_t alt_rule(std::vector<Seq> alts);
	/*
	 * Mark rule as a union whose alternatives can run in parallel (schema anyOf).
	 * finish() rejects a union whose branches' worst fan-outs sum past the matcher's
	 * per-state cap, since such a grammar could only be matched inexactly.
	 */
	void     mark_union(uint32_t rule) { union_rules_.push_back(rule); }

	/*
	 * Rule matching min..max (kGrammarRepInf = unbounded) repetitions of item,
	 * separated by sep (may be empty). Uses tail-recursive helper rules.
	 */
	uint32_t repeat_rule(const Seq &item, const Seq &sep, uint32_t min, uint32_t max);

	bool   over_budget() const { return overflow_ || n_elems_ > kMaxElems || rules_.size() > kMaxRules; }
	size_t n_elems() const { return n_elems_; }
	struct Snapshot {
		size_t   n_rules          = 0u;
		size_t   n_sets           = 0u;
		size_t   n_patterns       = 0u;
		size_t   n_elems          = 0u;
		bool     overflow         = false;
		size_t   n_union_rules    = 0u;
		uint32_t ws_rule          = UINT32_MAX;
		uint32_t string_rule      = UINT32_MAX;
		uint32_t number_rule      = UINT32_MAX;
		uint32_t esc_rule         = UINT32_MAX;
		uint32_t string_tail_rule = UINT32_MAX;
		uint32_t opt_frac_rule    = UINT32_MAX;
		uint32_t char_unit_rule   = UINT32_MAX;
		uint32_t integer_rule     = UINT32_MAX;
		uint32_t value_rule       = UINT32_MAX;
		uint32_t object_rule      = UINT32_MAX;
		uint32_t array_rule       = UINT32_MAX;
	};
	Snapshot snapshot() const;
	void     restore(const Snapshot &s);

	/* Validate (no left recursion through nullable prefixes, refs in range) and flatten. */
	int finish(uint32_t root, Grammar &out, std::string *err) const;

	/* Commonly used JSON building blocks (built on first use, then cached). */
	GElem    json_ws();               /* JSON gap inside values: eps | ' ' | '\n' [ \t]{0,20} */
	GElem    json_lead_ws();          /* leading whitespace before a top-level value: [ \t\r\n]{0,20} */
	uint32_t json_string_rule();      /* any JSON string */
	uint32_t json_number_rule();      /* JSON number with bounded digit counts */
	uint32_t json_integer_rule();     /* JSON integer with bounded digit counts */
	uint32_t json_value_rule();       /* any JSON value, at most kJsonMaxDepth containers deep */
	uint32_t json_object_rule();      /* any JSON object */
	uint32_t json_array_rule();       /* any JSON array */
	uint32_t json_opt_frac_rule();    /* optional '.' digits */
	uint32_t json_string_tail_rule(); /* string body continuation after unbounded safe bytes */
	uint32_t json_char_unit_rule();   /* one string code point (UTF-8 sequence or escape) */

	/* Exactly one of the given byte strings, as a prefix-shared rule tree (fan-out <= 256 per state). */
	uint32_t literal_set_rule(std::vector<std::string> lits);
	/* Any JSON string whose unescaped spelling is none of names (escaped spellings are always accepted). */
	uint32_t json_string_excluding_rule(std::vector<std::string> names);

	static constexpr uint32_t kJsonMaxWs    = 20u;
	static constexpr uint32_t kJsonMaxDepth = 32u;

private:
	std::vector<std::vector<Seq>> rules_;
	std::vector<ByteSet>          sets_;
	std::unordered_map<ByteSet, uint32_t, ByteSetHash> set_ids_;
	std::vector<std::string>      patterns_;
	size_t                        n_elems_ = 0u;
	bool                          overflow_ = false;
	std::vector<uint32_t>         union_rules_;

	uint32_t ws_rule_ = UINT32_MAX;
	uint32_t string_rule_ = UINT32_MAX, number_rule_ = UINT32_MAX;
	uint32_t esc_rule_ = UINT32_MAX, string_tail_rule_ = UINT32_MAX, opt_frac_rule_ = UINT32_MAX;
	uint32_t char_unit_rule_ = UINT32_MAX;
	uint32_t integer_rule_ = UINT32_MAX, value_rule_ = UINT32_MAX, object_rule_ = UINT32_MAX;
	uint32_t array_rule_ = UINT32_MAX;

	uint32_t set_id(const ByteSet &s);
	void     build_json_value_rules();
};

/*
 * Byte trie over the tokenizer vocabulary. Control tokens, EOS tokens and tokens
 * with empty text are excluded from the trie (EOS is handled by the matcher's
 * accept state). Immutable after build except for the internal byte-set table
 * cache, which is mutex-protected.
 */
class TokenTrie {
public:
	struct Node {
		uint32_t edge_begin = 0u;
		uint32_t tok_begin  = 0u;
		uint16_t n_edges    = 0u;
		uint16_t n_toks     = 0u;
	};

	/*
	 * Tokens whose bytes all lie in a byte set S (they keep a single unbounded
	 * repetition of S in place), plus the (child node, byte) trie edges that leave
	 * S from S*-paths: the only places the mask DFS has to resume from.
	 */
	struct SetTable {
		std::vector<uint64_t> allin;     /* bitset over vocab */
		std::vector<uint32_t> exit_node; /* child trie node reached by the leaving byte */
		std::vector<uint8_t>  exit_byte;
	};

	/* excluded[i] != 0 or empty text => token i never allowed by grammars (EOS is handled separately). */
	static std::shared_ptr<const TokenTrie> build(const std::vector<std::string> &token_texts,
						      const std::vector<uint8_t> &excluded,
						      const std::vector<int32_t> &eos_ids);
	static std::shared_ptr<const TokenTrie> build(const Tokenizer &tok);

	uint32_t vocab_size() const { return vocab_size_; }
	uint32_t mask_words() const { return (vocab_size_ + 63u) / 64u; }
	const std::vector<int32_t> &eos_ids() const { return eos_ids_; }
	bool     is_eos(int32_t id) const;
	bool     is_included(int32_t id) const
	{
		return id >= 0 && static_cast<uint32_t>(id) < vocab_size_ && included_[static_cast<size_t>(id)] != 0u;
	}
	/* Decoded text of any token (including excluded ones; used for trigger detection). */
	std::string_view token_text(int32_t id) const;
	size_t   max_token_len() const { return max_len_; }
	size_t   node_count() const { return nodes_.size(); }

	const Node &node(uint32_t i) const { return nodes_[i]; }
	uint8_t     edge_byte(uint32_t e) const { return edge_byte_[e]; }
	uint32_t    edge_child(uint32_t e) const { return edge_child_[e]; }
	int32_t     node_token(uint32_t t) const { return node_toks_[t]; }

	std::shared_ptr<const SetTable> set_table(const ByteSet &s) const;

private:
	uint32_t                 vocab_size_ = 0u;
	size_t                   max_len_    = 0u;
	std::vector<Node>        nodes_;
	std::vector<uint8_t>     edge_byte_;
	std::vector<uint32_t>    edge_child_;
	std::vector<int32_t>     node_toks_;
	std::vector<std::string> tok_text_;
	std::vector<uint8_t>     included_;
	std::vector<int32_t>     eos_ids_;

	mutable std::mutex       cache_mu_;
	mutable std::unordered_map<ByteSet, std::shared_ptr<const SetTable>, ByteSetHash> cache_;
};

/* Incremental recognizer for one Grammar. Not thread-safe; one instance per request. */
class GrammarMatcher {
public:
	explicit GrammarMatcher(std::shared_ptr<const Grammar> g);

	void reset();

	/* Advance by bytes; returns false (state unchanged) if any byte is rejected. */
	bool advance(std::string_view bytes);

	/* True when the input so far is a complete sentence of the grammar. */
	bool can_end() const;
	/* True when at least one more byte can be accepted. */
	bool can_continue() const { return !tops_.empty(); }
	/*
	 * A state-size or expansion-depth cap was hit: some parse states were
	 * dropped, so the matcher is no longer exact. Callers must stop trusting it.
	 */
	bool overflowed() const { return overflow_; }

	/*
	 * Bitset (trie.mask_words() words) of tokens whose bytes can come next. EOS
	 * tokens are not set here (allow them iff can_end()). set_tables[i] may hold
	 * the trie's SetTable for grammar byte set i (used by the fast path).
	 */
	void fill_token_mask(const TokenTrie &trie,
			     const std::vector<std::shared_ptr<const TokenTrie::SetTable>> &set_tables,
			     uint64_t *mask);

	/*
	 * Speculative rollback. restore_checkpoint() returns the matcher to the state of the last
	 * save_checkpoint() (overflowed() included), undoing every advance() since, and consumes the
	 * checkpoint; without one it does nothing. Neither call allocates: the saved stack tops live
	 * in a preallocated buffer and the append-only node arena is rewound rather than copied, so
	 * arena compaction is deferred while a checkpoint is held.
	 */
	void save_checkpoint();
	void restore_checkpoint();

	/* Test helper: true if the whole byte string can be consumed from the current state. */
	bool accepts_prefix(std::string_view bytes);

	const Grammar &grammar() const { return *g_; }
	size_t arena_size() const { return arena_.size(); }

private:
	struct Node {
		uint32_t pos;
		uint32_t parent;
		uint32_t count;
	};
	static constexpr uint32_t kNone = 0xFFFFFFFFu;

	std::shared_ptr<const Grammar> g_;
	std::vector<Node>     arena_;
	std::vector<uint32_t> tops_;
	bool                  accept_ = false;
	bool                  overflow_ = false;

	/* Scratch buffers (preallocated, reused). */
	std::vector<uint32_t> buf_;        /* DFS / step output tops, segmented by depth */
	std::vector<uint32_t> next_tops_;
	std::vector<Node>     compact_arena_;
	std::vector<uint32_t> remap_;
	uint64_t             *mask_ = nullptr;
	const TokenTrie      *trie_ = nullptr;
	uint32_t              fast_node_ = kNone; /* cached fast-path exactness verdict for this top */
	bool                  fast_ok_   = false;

	/* Checkpoint: the buffer is preallocated in the constructor, the arena is rewound to its saved length. */
	std::vector<uint32_t> saved_tops_;
	size_t                saved_arena_size_ = 0u;
	uint32_t              saved_fast_node_  = kNone;
	bool                  saved_fast_ok_    = false;
	bool                  saved_accept_     = false;
	bool                  saved_overflow_   = false;
	bool                  checkpoint_held_  = false; /* arena compaction would invalidate saved_arena_size_ */

	uint32_t new_node(uint32_t pos, uint32_t parent, uint32_t count);
	bool     same_chain(uint32_t a, uint32_t b) const;
	void     add_top(std::vector<uint32_t> &out, size_t seg_begin, uint32_t pos, uint32_t parent, uint32_t count);
	void     add_existing_top(std::vector<uint32_t> &out, size_t seg_begin, uint32_t node);
	void     expand(uint32_t pos, uint32_t parent, int c, std::vector<uint32_t> &out, size_t seg_begin,
			bool &accept, uint32_t depth);
	void     step_top(uint32_t node, uint8_t c, std::vector<uint32_t> &out, size_t seg_begin, bool &accept);
	bool     nullable_to_end(uint32_t pos, uint32_t parent) const;
	bool     fast_path_ok(uint32_t top, const ByteSet &s);
	void     mark_tokens(uint32_t tnode);
	void     dfs(uint32_t tnode, size_t tb, size_t te);
	void     maybe_compact();
};

/*
 * JSON Schema (subset) -> grammar rules. Supported: type (incl. arrays),
 * properties / required / additionalProperties (absent with `properties` or
 * `patternProperties` present means no extra keys; extra keys never repeat a
 * declared name), propertyNames, patternProperties (up to 8 regex-keyed
 * schemas), minProperties / maxProperties (0..32), dependentRequired (up to 16
 * participating properties), items / prefixItems / minItems / maxItems /
 * contains / minContains / maxContains (0..16), enum / const, anyOf / oneOf
 * (as anyOf; sibling keywords apply to every branch), allOf (merged: types
 * intersected, bounds tightened, shared properties combined), discriminated
 * if / then / else (object property const/enum or required key check), local
 * $ref (#/$defs/..., #/definitions/..., recursion), nullable, string minLength /
 * maxLength (code points) and bounded ECMA-262 regular-subset pattern,
 * integer and number minimum / maximum / exclusiveMinimum / exclusiveMaximum
 * within +-9e15 (up to 12 fractional digits on number), and bounded rational/
 * decimal multipleOf (p / 10^s, p <= 1000, s <= 6). format and annotations are
 * ignored. Assertions that cannot be enforced (uniqueItems: true, arbitrary
 * not, non-discriminable if, $dynamicRef / $recursiveRef, backreferences,
 * lookarounds, ...) fail with -ENOTSUP.
 */
struct RegexDfa;

class JsonSchemaCompiler {
public:
	JsonSchemaCompiler(GrammarBuilder &b, const JsonValue &root)
		: b_(b), root_(root),
		  internal_prefix_(std::string(1u, '\x01') +
				   std::to_string(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(this))) + "_")
	{}

	/* Rule matching one JSON value valid for schema (a subschema of root). */
	int compile(const JsonValue &schema, uint32_t &out_rule);

	/* Follow $ref chains; nullptr + error on unresolvable refs. */
	const JsonValue *resolve(const JsonValue &schema);
	/*
	 * Merge $ref / allOf parts into one schema. When unsatisfiable is non-null, a
	 * contradiction (disjoint types, false schema) sets it and returns -EINVAL
	 * without recording an error, so anyOf branches can be skipped.
	 */
	int merge_all_of(const JsonValue &schema, const JsonValue *&merged, bool *unsatisfiable = nullptr);

	/* Most branches accepted in one anyOf/oneOf, longest run of optional properties, and max schema nesting depth. */
	static constexpr size_t   kMaxSchemaAlternatives = 256u;
	static constexpr uint32_t kMaxSchemaDepth        = 96u;

	const std::string &error() const { return err_; }

private:
	GrammarBuilder  &b_;
	const JsonValue &root_;
	std::string      err_;
	int              err_rc_ = -EINVAL; /* code of the first recorded error */
	bool             last_fail_unsat_ = false;
	std::map<std::string, uint32_t> ref_rules_;
	std::vector<std::unique_ptr<JsonValue>> owned_; /* merged allOf schemas */
	uint32_t         depth_ = 0u;
	uint32_t         str_dfa_depth_ = 0u;
	uint32_t         merge_depth_ = 0u;
	uint32_t         merge_count_ = 0u; /* total merges (bounded: shared definitions can fan out exponentially) */
	std::unordered_map<const JsonValue *, const JsonValue *> merge_memo_; /* schema -> merged result */
	std::string      internal_prefix_; /* unforgeable per-instance prefix for synthesized constraints */

	std::string ikey(const char *suffix) const { return internal_prefix_ + suffix; }

	int fail(int rc, const std::string &msg);
	int fail_unsat(const std::string &msg);
	int try_compile_unsat(const JsonValue &schema, uint32_t &out_rule, bool &unsat);
	int extract_const_enum_literals(const JsonValue &s, std::vector<JsonValue> &out_vals);
	int compile_string_subschema_to_dfa(const JsonValue &schema, uint32_t max_states,
					    RegexDfa &out, bool &is_empty, std::string *err = nullptr);
	int compile_inner(const JsonValue &schema, uint32_t &out_rule);
	int compile_if_then_else(const JsonValue &schema, uint32_t &out_rule);
	int compile_typed(const JsonValue &schema, const std::string &type, GrammarBuilder::Seq &out);
	int compile_object(const JsonValue &schema, GrammarBuilder::Seq &out);
	int compile_array(const JsonValue &schema, GrammarBuilder::Seq &out);
	int compile_string(const JsonValue &schema, GrammarBuilder::Seq &out);
	int compile_integer(const JsonValue &schema, GrammarBuilder::Seq &out);
	int compile_number(const JsonValue &schema, GrammarBuilder::Seq &out);
	int compile_literals(const std::vector<const JsonValue *> &vals, uint32_t &out_rule);
	int negate_const_enum(const JsonValue *base_prop, const std::vector<const JsonValue *> &excluded,
			      const JsonValue *&out_schema, bool &unsatisfiable);
	int negate_contains_item(const JsonValue *item_schema, const JsonValue &contains_schema,
				 const JsonValue *&out_schema, bool &unsatisfiable);
	const JsonValue *lookup_pointer(const std::string &ref);
};

/*
 * Options for compiling a bounded ECMA-262 regular-subset pattern into CFG rules.
 * json_string == true emits a valid JSON string body (without outer quotes),
 * translating ", \, and control bytes < 0x20 into JSON escape sequences;
 * json_string == false emits raw UTF-8/ASCII bytes (reused by raw XML schemas).
 * Note: '.' matches any valid Unicode scalar value except '\n' (U+000A).
 */
struct RegexCompileOptions {
	bool        json_string      = true;
	bool        anchored         = false; /* false: JSON Schema unanchored semantics unless ^/$ present */
	uint32_t    max_nfa_states   = 512u;
	uint32_t    max_dfa_states   = 256u;
	uint32_t    max_repeat       = 256u;
	int64_t     min_length       = 0;     /* optional code point minLength (>= 0) */
	int64_t     max_length       = -1;    /* optional code point maxLength (< 0: unbounded) */
	std::string forbid_substring;         /* optional forbidden literal substring */
};

/*
 * Compile a bounded ECMA-262 regular-subset regex into a GrammarBuilder rule.
 * Returns 0 on success, -EINVAL on syntax error or unsatisfiable pattern,
 * -ENOTSUP on unsupported constructs (backreferences, lookarounds, \b/\B),
 * or -E2BIG on NFA/DFA/repetition cap overflow.
 */
int compile_regex_rule(GrammarBuilder &b, std::string_view pattern, const RegexCompileOptions &opts,
		       uint32_t &out_rule, std::string *err = nullptr);

/*
 * Resolve schema (a subschema of root) through local $ref chains and
 * single-entry allOf wrappers. Returns schema itself when nothing applies and
 * nullptr when a reference cannot be resolved.
 */
const JsonValue *json_schema_resolve(const JsonValue &root, const JsonValue &schema);

/*
 * Root shape shared by the response_format and tool-call grammars. With
 * optional_block_open/close set (e.g. "<think>" / "</think>"), the answer may be
 * preceded by one free-text block: root ::= ws open Until(close) answer | answer.
 * The answer is then constrained whether or not the model opens the block.
 */
struct GrammarRootOptions {
	std::string optional_block_open;
	std::string optional_block_close;
};

/* Finish b with root ::= [optional block] json_lead_ws answer. */
int finish_grammar_root(GrammarBuilder &b, uint32_t answer, const GrammarRootOptions &opts, Grammar &out,
			std::string *err);

/* Grammar for response_format json_object: optional leading whitespace + one JSON object. */
int build_json_object_grammar(Grammar &out, std::string *err, const GrammarRootOptions &opts = {});
/* Grammar for response_format json_schema: optional leading whitespace + one value valid for schema. */
int build_json_schema_grammar(const JsonValue &schema, Grammar &out, std::string *err,
			      const GrammarRootOptions &opts = {});

struct GrammarConstraintOptions {
	/*
	 * If non-empty, the constraint stays inactive until the generated text contains
	 * this trigger (use when the prompt itself already opened a reasoning block).
	 */
	std::string activate_after;
};

class GrammarConstraint final : public TokenConstraint {
public:
	GrammarConstraint(std::shared_ptr<const Grammar> g,
			  std::shared_ptr<const TokenTrie> trie,
			  GrammarConstraintOptions opts = {});

	void mask_logits(float *logits, uint32_t vocab_size) override;
	bool accept_token(int32_t token_id) override;
	void save_checkpoint() override;
	void restore_checkpoint() override;

	bool active() const { return active_; }
	/* Grammar reached a state where no token (not even EOS) was allowed. */
	bool failed() const { return failed_; }
	bool can_end() const { return active_ && matcher_.can_end(); }
	/* The matcher hit its state cap: the failure is a grammar-size limit, not a dead state. */
	bool overflowed() const { return matcher_.overflowed(); }

	/* Test/diagnostic access: mask bitset after mask_logits(). */
	const std::vector<uint64_t> &last_mask() const { return mask_; }

private:
	std::shared_ptr<const TokenTrie> trie_;
	GrammarMatcher                   matcher_;
	GrammarConstraintOptions         opts_;
	std::vector<std::shared_ptr<const TokenTrie::SetTable>> set_tables_;
	std::vector<uint64_t>            mask_;
	std::string                      pending_; /* text seen while inactive (trigger search window) */
	bool                             active_ = true;
	bool                             failed_ = false;
	bool                             eos_allowed_ = false;
	std::vector<float>               eos_saved_;

	/* Checkpoint: the matcher keeps its own; saved_pending_ is reserved to the trigger length. */
	std::string                      saved_pending_;
	bool                             saved_active_    = true;
	bool                             saved_failed_    = false;
	bool                             checkpoint_held_ = false;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_GRAMMAR_H */
