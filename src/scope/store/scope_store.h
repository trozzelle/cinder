/*
 * Cinder Scope: engine/scope_store.h
 *
 * Native SQLite3 WAL persistence, bounded background writer, binary routing
 * slabs, expert tally/lift analytics, Accelerate spectral 2D expert grids,
 * checkpoint linking, and read-only ~/.metalscope/ artifact importer.
 */
#ifndef CINDER_ENGINE_SCOPE_STORE_H
#define CINDER_ENGINE_SCOPE_STORE_H

#include "base/json.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

struct sqlite3;

namespace cinder::scope {
struct ScopeTensor;


/* Resolve default scope storage root: $CINDER_SCOPE_DIR or ~/.cache/cinder/scope. */
std::string default_scope_dir();

/* Standard RFC 4648 base64 encoder (used for binary routing slabs). */
std::string base64_encode(const uint8_t *data, size_t len);

struct ScopeModelRecord {
	std::string model_id;
	std::string checkpoint_id;
	uint32_t    n_layers         = 0u;
	uint32_t    d_model          = 0u;
	uint32_t    n_experts        = 0u;
	uint32_t    top_k            = 0u;
	uint32_t    hc_mult          = 1u;
	bool        has_ple          = false;
	std::string linked_to;
	std::string active_lens;
	int32_t     active_lens_step = 0;
	bool        steer_enabled    = false;
	int64_t     updated_at       = 0;
};

struct ScopeTraceWrite {
	std::string           trace_id;
	std::string           rid;
	std::string           client_id;
	std::string           model_id;
	std::string           checkpoint_id;
	std::vector<int32_t>  prompt_tokens;
	std::vector<int32_t>  reply_tokens;
	int32_t               capped_at    = 0;
	std::string           steer_label;
	std::string           edit_of;
	int32_t               edit_at      = -1;
	uint32_t              n_moe_layers = 0u;
	uint32_t              expert_k     = 0u;
	int32_t               lens_step    = -1;
	double                decode_tps   = 0.0;

	/* Optional flattened routing for reply tokens: [reply_tokens.size() * n_moe_layers * expert_k]. */
	std::vector<uint16_t> routing_ids;
	std::vector<uint8_t>  routing_shares;
};

struct ScopeTraceRecord {
	std::string          trace_id;
	std::string          rid;
	std::string          client_id;
	std::string          model_id;
	std::string          checkpoint_id;
	int64_t              created_at   = 0;
	std::vector<int32_t> prompt_tokens;
	std::vector<int32_t> reply_tokens;
	uint32_t             prompt_count = 0u;
	uint32_t             reply_count  = 0u;
	int32_t              capped_at    = 0;
	std::string          steer_label;
	std::string          edit_of;
	int32_t              edit_at      = -1;
	std::string          routing_file;
	uint32_t             n_moe_layers = 0u;
	uint32_t             expert_k     = 0u;
	int32_t              lens_step    = -1;
	double               decode_tps   = 0.0;
};

struct TraceRoutingSlice {
	uint32_t              start = 0u;
	uint32_t              n     = 0u;
	uint32_t              L     = 0u;
	uint32_t              k     = 0u;
	std::vector<uint16_t> ids;
	std::vector<uint8_t>  shares;
};

struct LensStepTiming {
	int32_t  step    = 0;
	double   tps     = 0.0;
	uint32_t replies = 0u;
};

struct ExpertSpecialistEntry {
	uint32_t                 e = 0u;
	std::vector<std::string> top;
};

struct ExpertSpecialistsResult {
	std::string                        against; /* "tally", "session", or "" */
	std::vector<ExpertSpecialistEntry> experts;
};

struct ExpertTopToken {
	std::string text;
	double      lift  = 0.0;
	uint64_t    count = 0u;
};

struct ExpertOverlapEntry {
	uint32_t                 e    = 0u;
	double                   lift = 0.0;
	uint64_t                 co   = 0u;
	std::vector<std::string> top;
};

struct ExpertDetailResult {
	uint64_t                        tokens  = 0u;
	std::string                     against; /* "tally", "session", or "" */
	uint32_t                        ranked  = 0u;
	uint32_t                        e       = 0u;
	uint64_t                        n       = 0u;
	double                          share   = 0.0;
	int32_t                         rank    = -1; /* 1-based, or -1 if under evidence floor */
	std::vector<ExpertTopToken>     top;
	std::vector<ExpertOverlapEntry> overlaps;
};

struct ExpertGridResult {
	uint32_t              cols          = 0u;
	uint32_t              rows          = 0u;
	std::vector<uint32_t> pos; /* length == num_experts, pos[e] = r * cols + c */
	uint32_t              num_experts   = 0u;
	uint32_t              n_layers      = 0u;
	uint64_t              sample_tokens = 0u;
};

struct LensCandidateInfo {
	std::string name;
	std::string dir;
	std::string source;
	std::string hf_model;
	uint32_t    n_prompts     = 0u;
	float       hit10         = -1.0f;
	uint32_t    fitted_layers = 0u;
	bool        has_edit_band = false;
	uint32_t    edit_band_lo  = 0u;
	uint32_t    edit_band_hi  = 0u;
};

struct MetalscopeImportReport {
	uint32_t                 lenses_imported   = 0u;
	uint32_t                 concepts_imported = 0u;
	uint32_t                 skipped           = 0u;
	std::vector<std::string> warnings;
};

struct ScopeConceptSummary {
	std::string name;
	std::string title;
	std::string description;
	std::string model;
	std::string texts;
	std::string error;
	std::string profile_json;
	std::string calibration_json;
	std::string chats_json;
	bool        has_vectors     = false;
	bool        has_layer_norms = false;
};
struct ScopeJobRecord {
	std::string job_id;
	std::string kind;       /* "learn" | "calibrate" | "lens-learn" */
	std::string name;
	std::string model_id;
	std::string origin;     /* "pi" | "cli" */
	std::string state_json; /* serialized LearnState JSON */
	int64_t     started_at  = 0;
	int64_t     updated_at  = 0;
	int64_t     finished_at = 0;
	std::string outcome;    /* "" while running, else "done" | "failed" | "interrupted" */
};


class ScopeStore {
public:
	static constexpr size_t kMaxPendingWrites = 64u;

	ScopeStore() = default;
	~ScopeStore();

	ScopeStore(const ScopeStore &)            = delete;
	ScopeStore &operator=(const ScopeStore &) = delete;

	int  open(const std::string &root_dir, std::string *err = nullptr);
	void close();
	bool is_open() const;
	void flush();

	std::string root_dir() const;

	/* Model registry & checkpoint linking */
	int                           upsert_model(const ScopeModelRecord &rec, std::string *err = nullptr);
	int                           get_model(const std::string &model_id, ScopeModelRecord &out) const;
	std::string                   resolve_canonical_checkpoint(const std::string &model_or_ckpt_id) const;
	int                           set_model_link(const std::string &model_id,
						     const std::string &target_model_or_ckpt,
						     std::string *err = nullptr);
	std::vector<ScopeModelRecord> list_link_candidates(const std::string &model_id) const;
	int                           set_active_lens(const std::string &model_id,
						      const std::string &lens_name,
						      int32_t lens_step);
	int                           set_steer_enabled(const std::string &model_id, bool enabled);

	/* Traces & routing slabs */
	bool                          enqueue_trace(ScopeTraceWrite trace);
	int                           write_trace_sync(const ScopeTraceWrite &trace, std::string *err = nullptr);
	int                           get_trace(const std::string &trace_id_or_rid, ScopeTraceRecord &out) const;
	std::vector<ScopeTraceRecord> list_traces(const std::string &model_id = "", uint32_t limit = 50u) const;
	int                           read_trace_routing(const std::string &trace_id_or_rid,
							 uint32_t max_tokens,
							 TraceRoutingSlice &out) const;
	int                           delete_trace(const std::string &trace_id_or_rid,
						   std::string *err = nullptr);
	std::vector<LensStepTiming>   recent_lens_timings(const std::string &model_id, uint32_t window = 10u) const;

	/* Expert analytics & spectral 2D grid */
	int query_expert_specialists(const std::string &checkpoint_or_model,
				     const std::string &session_id,
				     uint32_t layer,
				     const std::function<std::string(int32_t)> &decode_tok,
				     ExpertSpecialistsResult &out,
				     uint32_t min_tokens = 0u) const;

	int query_expert_detail(const std::string &checkpoint_or_model,
				const std::string &session_id,
				uint32_t layer,
				uint32_t expert_id,
				const std::function<std::string(int32_t)> &decode_tok,
				ExpertDetailResult &out,
				uint32_t min_tokens = 0u) const;

	int recompute_expert_grid(const std::string &checkpoint_or_model,
				  uint32_t layer,
				  uint32_t num_experts,
				  ExpertGridResult &out,
				  std::string *err = nullptr);

	int get_expert_grid(const std::string &checkpoint_or_model,
			    uint32_t layer,
			    uint32_t num_experts,
			    uint32_t n_layers,
			    ExpertGridResult &out) const;

	/* Checkpoint artifacts (lenses & read-only ~/.metalscope/ import) */
	std::vector<LensCandidateInfo> list_lenses(const std::string &model_or_ckpt,
						   uint32_t n_layers,
						   uint32_t d_model) const;
	std::string                    lenses_dir_for_model(const std::string &model_or_ckpt) const;
	uint32_t                       count_concepts(const std::string &model_or_ckpt) const;

	/* Concepts, synthesized word vectors & lookup cache (Wave 3) */
	std::vector<ScopeConceptSummary> list_concepts(const std::string &model_or_ckpt,
						       bool *missing_norms_out = nullptr) const;
	int                              get_concept_chats_json(const std::string &model_or_ckpt,
								const std::string &name,
								std::string &chats_json_out,
								std::string *err = nullptr) const;
	int                              delete_concept(const std::string &model_or_ckpt,
							const std::string &name,
							std::string *canonical_ckpt_out = nullptr,
							std::string *err = nullptr);
	int                              save_word_vectors(const std::string &model_or_ckpt,
							   const std::string &name,
							   const std::string &word,
							   int32_t token_id,
							   uint32_t band_lo,
							   uint32_t band_hi,
							   const std::map<std::string, ScopeTensor> &tensors,
							   std::string *err = nullptr);
	int                              load_steer_vectors(const std::string &model_or_ckpt,
							    const std::string &name,
							    std::map<std::string, ScopeTensor> &out_tensors,
							    bool &is_word_vector_out,
							    std::string *err = nullptr) const;
	int                              get_lookup_cache(const std::string &trace_id,
							  uint32_t &ngram_out,
							  std::string &payload_json_out) const;
	int                              put_lookup_cache(const std::string &trace_id,
							  uint32_t ngram,
							  const std::string &payload_json);

	/* Offline training/calibration jobs & artifact writers (Wave 4) */
	int                         upsert_job(const ScopeJobRecord &rec, std::string *err = nullptr);
	int                         get_job(const std::string &job_id, ScopeJobRecord &out) const;
	std::vector<ScopeJobRecord> list_recent_jobs(uint32_t limit = 10u) const;
	int                         mark_job_seen(const std::string &job_id, std::string *err = nullptr);
	int                         recover_stale_jobs(int64_t self_pid, std::string *err = nullptr);
	int                         save_concept_artifacts(const std::string &model_or_ckpt,
							   const std::string &name,
							   const std::map<std::string, ScopeTensor> &vectors,
							   const std::string &profile_json,
							   const std::string &corpus_json,
							   std::string *err = nullptr);
	int                         save_concept_calibration(const std::string &model_or_ckpt,
							     const std::string &name,
							     const std::string &calibration_json,
							     const std::string &chats_json,
							     std::string *err = nullptr);
	int                         save_learned_lens(const std::string &model_or_ckpt,
						      const std::string &lens_name,
						      const std::map<std::string, ScopeTensor> &tensors,
						      const std::string &meta_json,
						      std::string *err = nullptr);
	std::string                 checkpoint_dir(const std::string &model_or_ckpt) const;
	bool                        has_word_vectors(const std::string &model_or_ckpt,
						     const std::string &name) const;

	int import_from_metalscope(const std::string &metalscope_home,
				   const std::string &target_model_or_ckpt,
				   uint32_t expected_n_layers,
				   uint32_t expected_d_model,
				   MetalscopeImportReport &report,
				   std::string *err = nullptr);

private:
	void writer_loop();
	int  persist_trace_locked(const ScopeTraceWrite &trace, std::string *err);
	int  recompute_expert_grid_locked(const std::string &canon_ckpt,
					  uint32_t layer,
					  uint32_t num_experts,
					  ExpertGridResult &out,
					  std::string *err);
	std::string resolve_canonical_locked(const std::string &model_or_ckpt_id) const;

	std::string              root_dir_;
	sqlite3                 *db_ = nullptr;
	mutable std::mutex       db_mu_;

	std::mutex               q_mu_;
	std::condition_variable  q_cv_;
	std::condition_variable  q_drained_cv_;
	std::deque<ScopeTraceWrite> write_q_;
	bool                     writer_stop_   = false;
	bool                     writer_busy_   = false;
	std::thread              writer_thread_;
};

/*
 * Shared /scope/api/concepts JSON projection used by both ScopeRequestRouter
 * and `cinder scope concept list` local fallback so outputs are byte-identical.
 */
inline std::string format_scope_concepts_json(const std::string &target_model, bool steer_enabled,
                                              bool missing_norms,
                                              const std::vector<ScopeConceptSummary> &summaries)
{
	JsonValue arr = JsonValue::make_array();
	for (const auto &s : summaries) {
		JsonValue item = JsonValue::make_object();
		item["name"] = JsonValue(s.name);
		item["title"] = JsonValue(s.title);
		item["description"] = JsonValue(s.description);
		item["model"] = JsonValue(s.model);
		item["reader"] = JsonValue(nullptr);
		item["generation"] = JsonValue(nullptr);
		item["steer"] = JsonValue(nullptr);
		item["calibration"] = JsonValue(nullptr);
		item["texts"] = s.texts.empty() ? JsonValue(nullptr) : JsonValue(s.texts);
		if (!s.error.empty())
			item["error"] = JsonValue(s.error);

		if (!s.profile_json.empty()) {
			JsonValue pj;
			if (json_parse(s.profile_json, pj) == 0 && pj.is_object()) {
				for (const char *k :
				     {"reader", "generation", "steer", "calibration"}) {
					if (const JsonValue *v = pj.find(k))
						item[k] = *v;
				}
			}
		}
		if (!s.calibration_json.empty()) {
			JsonValue cj;
			if (json_parse(s.calibration_json, cj) == 0 && cj.is_object())
				item["calibration"] = std::move(cj);
		}
		arr.push_back(std::move(item));
	}

	JsonValue root = JsonValue::make_object();
	root["model"] = JsonValue(target_model);
	root["steer_enabled"] = JsonValue(steer_enabled);
	root["norms_note"] =
		missing_norms
			? JsonValue(std::string(
				  "some concepts lack layer_norms; doses use raw vector scale"))
			: JsonValue(nullptr);
	root["concepts"] = std::move(arr);
	root["library"] = JsonValue::make_array();
	return json_stringify(root);
}

} /* namespace cinder::scope */

#endif /* CINDER_ENGINE_SCOPE_STORE_H */
