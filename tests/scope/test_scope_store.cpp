/*
 * Cinder Scope: tests/test_scope_store.cpp
 *
 * Offline unit & ASan tests for engine/scope_store.{h,cpp}:
 *   - SQLite3 WAL initialization, model registry, and (n_layers, d_model) checkpoint linking
 *   - Async background writer, trace persistence, routing slab binary layout & tail slicing
 *   - Rolling per-lens-step decode_tps timing aggregation
 *   - Expert specialists, expert detail (lift, rank, co-occurrence overlaps), and session vs all scopes
 *   - Accelerate dsyevr_ spectral 2D expert grid computation and persistence across reopen
 *   - Read-only ~/.metalscope/ J-lens + concept importer with shape validation
 */
#include "base/json.h"
#include "scope/store/scope_lens.h"
#include "scope/store/scope_store.h"

#include <sqlite3.h>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;
using namespace cinder::scope;

namespace {

int g_fails = 0;

#define CHECK(cond, msg) do {                                             \
	if (!(cond)) {                                                    \
		std::fprintf(stderr, "[FAIL] %s:%d: %s\n",                \
			     __FILE__, __LINE__, std::string(msg).c_str()); \
		g_fails++;                                                \
		return;                                                   \
	}                                                                 \
} while (0)

class ScopedTempDir {
public:
	explicit ScopedTempDir(const std::string &prefix)
	{
		static uint64_t seq = 0u;
		path_ = fs::temp_directory_path() /
			(prefix + "_" + std::to_string(::getpid()) + "_" + std::to_string(++seq));
		std::error_code ec;
		fs::remove_all(path_, ec);
		fs::create_directories(path_, ec);
	}
	~ScopedTempDir()
	{
		std::error_code ec;
		fs::remove_all(path_, ec);
	}
	const fs::path &path() const { return path_; }

private:
	fs::path path_;
};

void test_base64_and_models_linking()
{
	const uint8_t sample[5] = {'h', 'e', 'l', 'l', 'o'};
	CHECK(base64_encode(sample, 5u) == "aGVsbG8=", "base64_encode mismatch");
	CHECK(base64_encode(nullptr, 0u).empty(), "empty base64 must return empty string");

	ScopedTempDir dir("cinder_scope_store_models");
	ScopeStore store;
	std::string err;
	CHECK(store.open(dir.path().string(), &err) == 0, "ScopeStore::open failed: " + err);
	CHECK(store.is_open(), "store must report open");

	ScopeModelRecord m_q4;
	m_q4.model_id      = "qwen-30b-q4";
	m_q4.checkpoint_id = "ckpt-q4";
	m_q4.n_layers      = 24u;
	m_q4.d_model       = 2048u;
	m_q4.n_experts     = 64u;
	m_q4.top_k         = 4u;
	CHECK(store.upsert_model(m_q4, &err) == 0, "upsert m_q4 failed: " + err);

	ScopeModelRecord m_fp8 = m_q4;
	m_fp8.model_id         = "qwen-30b-fp8";
	m_fp8.checkpoint_id    = "ckpt-fp8";
	CHECK(store.upsert_model(m_fp8, &err) == 0, "upsert m_fp8 failed: " + err);

	ScopeModelRecord m_other = m_q4;
	m_other.model_id         = "llama-8b";
	m_other.checkpoint_id    = "ckpt-llama";
	m_other.n_layers         = 32u;
	m_other.d_model          = 4096u;
	CHECK(store.upsert_model(m_other, &err) == 0, "upsert m_other failed: " + err);

	auto cands = store.list_link_candidates("qwen-30b-q4");
	CHECK(cands.size() == 1u && cands[0].model_id == "qwen-30b-fp8",
	      "only same-(n_layers, d_model) model must be listed as link candidate");

	CHECK(store.set_model_link("qwen-30b-q4", "llama-8b", &err) == -EINVAL,
	      "linking mismatched shape must fail with -EINVAL");
	CHECK(store.set_model_link("qwen-30b-q4", "qwen-30b-fp8", &err) == 0,
	      "linking matching shape must succeed: " + err);
	CHECK(store.resolve_canonical_checkpoint("qwen-30b-q4") == "ckpt-fp8",
	      "canonical checkpoint must follow linked_to");

	CHECK(store.set_active_lens("qwen-30b-q4", "jlens-v1", 1) == 0, "set_active_lens failed");
	CHECK(store.set_steer_enabled("qwen-30b-q4", true) == 0, "set_steer_enabled failed");

	ScopeModelRecord fetched;
	CHECK(store.get_model("qwen-30b-q4", fetched) == 0, "get_model failed");
	CHECK(fetched.active_lens == "jlens-v1" && fetched.active_lens_step == 1 && fetched.steer_enabled,
	      "model active_lens/step/steer must persist");

	/* Unlink */
	CHECK(store.set_model_link("qwen-30b-q4", "", &err) == 0, "unlink must succeed");
	CHECK(store.resolve_canonical_checkpoint("qwen-30b-q4") == "ckpt-q4",
	      "unlinked model must resolve to own checkpoint");
}

void test_async_traces_routing_analytics_and_grid()
{
	ScopedTempDir dir("cinder_scope_store_traces");
	const uint32_t E = 8u;
	const uint32_t L = 2u;
	const uint32_t K = 2u;

	{
		ScopeStore store;
		std::string err;
		CHECK(store.open(dir.path().string(), &err) == 0, "open failed: " + err);

		ScopeModelRecord m1;
		m1.model_id      = "moe-base";
		m1.checkpoint_id = "ckpt-moe";
		m1.n_layers      = L;
		m1.d_model       = 32u;
		m1.n_experts     = E;
		m1.top_k         = K;
		CHECK(store.upsert_model(m1, &err) == 0, "upsert m1 failed");

		ScopeModelRecord m2 = m1;
		m2.model_id         = "moe-quant";
		m2.checkpoint_id    = "ckpt-moe-q4";
		CHECK(store.upsert_model(m2, &err) == 0, "upsert m2 failed");
		CHECK(store.set_model_link("moe-quant", "moe-base", &err) == 0, "link m2->m1 failed");

		/*
		 * Build a synthetic trace of 24 reply tokens:
		 *  - Token 10 (12 occurrences): routes to experts (0, 2) with shares (200, 55) on layer 0
		 *  - Token 20 (12 occurrences): routes to experts (1, 3) with shares (210, 45) on layer 0
		 *  - Layer 1 rotates through (4, 5) and (6, 7)
		 */
		ScopeTraceWrite tr;
		tr.trace_id      = "tr-001";
		tr.rid           = "rid-001";
		tr.client_id     = "sess-alpha";
		tr.model_id      = "moe-base";
		tr.checkpoint_id = "ckpt-moe";
		tr.prompt_tokens = {1, 2, 3};
		tr.n_moe_layers  = L;
		tr.expert_k      = K;
		tr.lens_step     = 1;
		tr.decode_tps    = 42.5;

		for (uint32_t t = 0u; t < 24u; t++) {
			const bool group_a = (t % 2u == 0u);
			tr.reply_tokens.push_back(group_a ? 10 : 20);
			/* Layer 0 */
			tr.routing_ids.push_back(group_a ? 0u : 1u);
			tr.routing_ids.push_back(group_a ? 2u : 3u);
			tr.routing_shares.push_back(group_a ? 200u : 210u);
			tr.routing_shares.push_back(group_a ? 55u : 45u);
			/* Layer 1 */
			tr.routing_ids.push_back(group_a ? 4u : 6u);
			tr.routing_ids.push_back(group_a ? 5u : 7u);
			tr.routing_shares.push_back(180u);
			tr.routing_shares.push_back(75u);
		}

		CHECK(store.enqueue_trace(std::move(tr)), "enqueue_trace failed");
		store.flush();

		ScopeTraceRecord rec;
		CHECK(store.get_trace("rid-001", rec) == 0, "get_trace by rid failed");
		CHECK(rec.trace_id == "tr-001" && rec.reply_count == 24u && rec.prompt_tokens.size() == 3u,
		      "trace metadata/tokens mismatch");

		auto listed = store.list_traces("moe-base", 10u);
		CHECK(listed.size() == 1u && listed[0].trace_id == "tr-001", "list_traces mismatch");

		auto timings = store.recent_lens_timings("moe-base");
		CHECK(timings.size() == 1u && timings[0].step == 1 &&
			      std::fabs(timings[0].tps - 42.5) < 1e-6 && timings[0].replies == 1u,
		      "recent_lens_timings mismatch");

		/* Routing slab tail slice */
		TraceRoutingSlice slice;
		CHECK(store.read_trace_routing("tr-001", 6u, slice) == 0, "read_trace_routing failed");
		CHECK(slice.start == 18u && slice.n == 6u && slice.L == L && slice.k == K,
		      "routing slice geometry mismatch");
		CHECK(slice.ids.size() == 6u * L * K && slice.shares.size() == 6u * L * K,
		      "routing slice buffer sizes mismatch");
		/* Token 18 is even -> group_a -> layer 0 experts (0, 2) with shares (200, 55) */
		CHECK(slice.ids[0] == 0u && slice.ids[1] == 2u &&
			      slice.shares[0] == 200u && slice.shares[1] == 55u,
		      "routing slice values mismatch");

		auto decode = [](int32_t tid) -> std::string {
			if (tid == 10) return "alpha";
			if (tid == 20) return "beta";
			return "?";
		};

		/* Specialists on global tally AND via linked model moe-quant */
		ExpertSpecialistsResult specs;
		CHECK(store.query_expert_specialists("moe-quant", "", 0u, decode, specs) == 0,
		      "query_expert_specialists failed");
		CHECK(specs.against == "tally", "expected against=='tally', got " + specs.against);
		CHECK(specs.experts.size() == 4u, "expected 4 specialist experts on layer 0");
		bool found_e0 = false;
		for (const auto &sp : specs.experts) {
			if (sp.e == 0u) {
				found_e0 = true;
				CHECK(!sp.top.empty() && sp.top[0] == "alpha",
				      "expert 0 top token must be 'alpha'");
			}
		}
		CHECK(found_e0, "expert 0 missing from specialists");

		/* Session-scoped specialists */
		ExpertSpecialistsResult sess_specs;
		CHECK(store.query_expert_specialists("moe-base", "sess-alpha", 0u, decode, sess_specs) == 0,
		      "session query_expert_specialists failed");
		CHECK(sess_specs.against == "session", "expected against=='session'");

		/* Expert detail: expert 0 must overlap strongly with expert 2 and lift 'alpha' by 2.0 */
		ExpertDetailResult detail;
		CHECK(store.query_expert_detail("moe-base", "", 0u, 0u, decode, detail) == 0,
		      "query_expert_detail failed");
		CHECK(detail.tokens == 24u && detail.n == 12u && detail.rank >= 1,
		      "expert 0 counts/rank mismatch");
		CHECK(std::fabs(detail.share - 0.5) < 1e-6, "expert 0 share must be 0.5");
		CHECK(!detail.top.empty() && detail.top[0].text == "alpha" &&
			      std::fabs(detail.top[0].lift - 2.0) < 1e-5,
		      "expert 0 top token lift must be ~2.0");
		CHECK(!detail.overlaps.empty() && detail.overlaps[0].e == 2u && detail.overlaps[0].co == 12u &&
			      std::fabs(detail.overlaps[0].lift - 2.0) < 1e-5,
		      "expert 0 must co-occur with expert 2 at lift 2.0");

		/* 2D spectral grid via Accelerate dsyevr_ */
		ExpertGridResult grid;
		CHECK(store.recompute_expert_grid("moe-base", 0u, E, grid, &err) == 0,
		      "recompute_expert_grid failed: " + err);
		CHECK(grid.pos.size() == E && grid.cols * grid.rows >= E, "grid dimensions invalid");
		std::set<uint32_t> cells;
		for (uint32_t c : grid.pos) {
			CHECK(c < grid.cols * grid.rows, "grid cell out of range");
			cells.insert(c);
		}
		CHECK(cells.size() == E, "grid pos must be a bijection onto unique cells");
	}

	/* Reopen store and verify SQLite WAL persistence of grid & traces */
	{
		ScopeStore store2;
		std::string err;
		CHECK(store2.open(dir.path().string(), &err) == 0, "reopen failed: " + err);
		ExpertGridResult grid2;
		CHECK(store2.get_expert_grid("moe-quant", 0u, E, L, grid2) == 0, "get_expert_grid after reopen failed");
		CHECK(grid2.pos.size() == E && grid2.sample_tokens == 24u,
		      "cached spectral grid must persist across reopen and linked checkpoint");
	}
}

void test_metalscope_readonly_import()
{
	ScopedTempDir store_dir("cinder_scope_store_imp");
	ScopedTempDir ms_dir("cinder_mock_metalscope");

	const uint32_t L = 4u;
	const uint32_t D = 8u;

	/* 1. Valid J-lens in mock ~/.metalscope/ */
	const fs::path good_lens_dir = ms_dir.path() / "models" / "test" / "lenses" / "good_jlens";
	fs::create_directories(good_lens_dir);
	{
		std::map<std::string, ScopeTensor> tensors;
		ScopeTensor j0;
		j0.shape = {D, D};
		j0.data.assign(D * D, 0.0f);
		for (uint32_t i = 0u; i < D; i++)
			j0.data[i * D + i] = 1.0f;
		tensors["J_0"] = j0;
		tensors["J_2"] = j0;
		std::string err;
		CHECK(write_scope_safetensors((good_lens_dir / "jlens.safetensors").string(), tensors, &err) == 0,
		      "write good jlens failed: " + err);
		std::ofstream mf(good_lens_dir / "meta.json");
		mf << R"({"name":"good_jlens","source":"metalscope","n_prompts":128,"hit10":0.82,"edit_band":[1,3]})";
	}

	/* 2. Mismatched-shape J-lens (wrong d_model) */
	const fs::path bad_lens_dir = ms_dir.path() / "models" / "test" / "lenses" / "bad_jlens";
	fs::create_directories(bad_lens_dir);
	{
		std::map<std::string, ScopeTensor> tensors;
		ScopeTensor jb;
		jb.shape = {4u, 4u};
		jb.data.assign(16u, 1.0f);
		tensors["J_0"] = jb;
		CHECK(write_scope_safetensors((bad_lens_dir / "jlens.safetensors").string(), tensors) == 0,
		      "write bad jlens failed");
	}

	/* 3. Valid concept */
	const fs::path good_concept_dir = ms_dir.path() / "models" / "test" / "concepts" / "politeness";
	fs::create_directories(good_concept_dir);
	{
		std::map<std::string, ScopeTensor> tensors;
		ScopeTensor v1;
		v1.shape = {D};
		v1.data.assign(D, 0.25f);
		ScopeTensor norms;
		norms.shape = {L};
		norms.data  = {1.0f, 1.2f, 1.4f, 1.6f};
		tensors["layer_1"]     = v1;
		tensors["layer_norms"] = norms;
		CHECK(write_scope_safetensors((good_concept_dir / "vectors.safetensors").string(), tensors) == 0,
		      "write good concept failed");
		std::ofstream pf(good_concept_dir / "profile.json");
		pf << R"({"title":"Politeness","description":"Polite tone"})";
	}

	/* 4. Mismatched concept */
	const fs::path bad_concept_dir = ms_dir.path() / "models" / "test" / "concepts" / "wrong_dim";
	fs::create_directories(bad_concept_dir);
	{
		std::map<std::string, ScopeTensor> tensors;
		ScopeTensor vb;
		vb.shape = {D + 2u};
		vb.data.assign(D + 2u, 1.0f);
		tensors["layer_0"] = vb;
		CHECK(write_scope_safetensors((bad_concept_dir / "vectors.safetensors").string(), tensors) == 0,
		      "write bad concept failed");
	}

	ScopeStore store;
	std::string err;
	CHECK(store.open(store_dir.path().string(), &err) == 0, "open failed: " + err);

	MetalscopeImportReport rep;
	CHECK(store.import_from_metalscope(ms_dir.path().string(), "ckpt-test", L, D, rep, &err) == 0,
	      "import_from_metalscope failed: " + err);
	CHECK(rep.lenses_imported == 1u, "expected 1 valid lens imported, got " + std::to_string(rep.lenses_imported));
	CHECK(rep.concepts_imported == 1u, "expected 1 valid concept imported, got " + std::to_string(rep.concepts_imported));
	CHECK(rep.skipped == 2u && rep.warnings.size() == 2u, "expected 2 mismatched artifacts skipped");

	auto lenses = store.list_lenses("ckpt-test", L, D);
	CHECK(lenses.size() == 1u && lenses[0].name == "good_jlens" &&
		      lenses[0].fitted_layers == 2u && lenses[0].has_edit_band &&
		      lenses[0].edit_band_lo == 1u && lenses[0].edit_band_hi == 3u,
	      "imported J-lens metadata/validation mismatch");
	CHECK(fs::exists(store_dir.path() / "checkpoints" / "ckpt-test" / "concepts" / "politeness" / "profile.json"),
	      "imported concept profile.json missing");
	/* Verify source directory remained intact */
	CHECK(fs::exists(good_lens_dir / "jlens.safetensors") && fs::exists(good_concept_dir / "vectors.safetensors"),
	      "source ~/.metalscope/ artifacts must remain untouched");
}

void test_store_hardening_regressions()
{
	ScopedTempDir dir("hardening");
	ScopeStore store;
	std::string err;
	CHECK(store.open(dir.path().string(), &err) == 0, "open failed: " + err);
	CHECK(store.root_dir() == dir.path().string(), "root_dir() must return opened path by value");

	/* 1) Colliding trace IDs (req:1, req/1, req_1) must not clobber each other's slabs */
	auto make_trace = [](const std::string &tid, const std::string &rid, uint16_t e0, uint16_t e1) {
		ScopeTraceWrite tw;
		tw.trace_id      = tid;
		tw.rid           = rid;
		tw.client_id     = "sess-h";
		tw.model_id      = "moe-h";
		tw.checkpoint_id = "ckpt-h";
		tw.reply_tokens  = {10, 11};
		tw.n_moe_layers  = 1u;
		tw.expert_k      = 2u;
		tw.routing_ids   = {e0, e1, e0, e1};
		tw.routing_shares = {200u, 55u, 180u, 75u};
		return tw;
	};
	CHECK(store.write_trace_sync(make_trace("req:1", "rid-1", 0u, 1u), &err) == 0, "write req:1 failed");
	CHECK(store.write_trace_sync(make_trace("req/1", "rid-2", 2u, 3u), &err) == 0, "write req/1 failed");
	CHECK(store.write_trace_sync(make_trace("req_1", "rid-3", 4u, 5u), &err) == 0, "write req_1 failed");

	TraceRoutingSlice sl1, sl2, sl3;
	CHECK(store.read_trace_routing("req:1", 0u, sl1) == 0 && sl1.ids[0] == 0u && sl1.ids[1] == 1u,
	      "req:1 routing slab corrupted by colliding ID");
	CHECK(store.read_trace_routing("req/1", 0u, sl2) == 0 && sl2.ids[0] == 2u && sl2.ids[1] == 3u,
	      "req/1 routing slab corrupted by colliding ID");
	CHECK(store.read_trace_routing("req_1", 0u, sl3) == 0 && sl3.ids[0] == 4u && sl3.ids[1] == 5u,
	      "req_1 routing slab corrupted by colliding ID");

	/* 2) Duplicate trace_id or rid must return -EEXIST without clobbering slab or double-counting */
	CHECK(store.write_trace_sync(make_trace("req:1", "rid-dup-1", 6u, 7u), &err) == -EEXIST,
	      "duplicate trace_id must return -EEXIST");
	CHECK(store.write_trace_sync(make_trace("req-new", "rid-1", 6u, 7u), &err) == -EEXIST,
	      "duplicate rid must return -EEXIST");
	TraceRoutingSlice sl1_after;
	CHECK(store.read_trace_routing("req:1", 0u, sl1_after) == 0 && sl1_after.ids[0] == 0u,
	      "rejected duplicate must not clobber existing routing slab");
	ExpertDetailResult det;
	CHECK(store.query_expert_detail("ckpt-h", "", 0u, 0u,
					[](int32_t t) { return "t" + std::to_string(t); }, det, 1u) == 0,
	      "query_expert_detail failed");
	CHECK(det.n == 2u && det.tokens == 6u,
	      "rejected duplicate writes must not double-count expert_totals/token_totals");

	/* 3) Auto-grid before upsert_model must not violate pos.size() == num_experts */
	for (int i = 0; i < 8; i++) {
		ScopeTraceWrite tw = make_trace("grid-pre-" + std::to_string(i),
						"grid-rid-" + std::to_string(i), 0u, 2u);
		CHECK(store.write_trace_sync(tw, &err) == 0, "grid pre-model trace failed");
	}
	ExpertGridResult g_grow;
	CHECK(store.get_expert_grid("ckpt-h", 0u, 8u, 1u, g_grow) == 0, "get_expert_grid(8) failed");
	CHECK(g_grow.pos.size() == 8u && g_grow.num_experts == 8u,
	      "get_expert_grid must never return mismatched pos.size() != num_experts");

	/* Register model with 8 experts and write one more trace: cached grid should update to 8 experts */
	ScopeModelRecord mh;
	mh.model_id      = "moe-h";
	mh.checkpoint_id = "ckpt-h";
	mh.n_layers      = 1u;
	mh.d_model       = 16u;
	mh.n_experts     = 8u;
	mh.top_k         = 2u;
	CHECK(store.upsert_model(mh, &err) == 0, "upsert moe-h failed");
	CHECK(store.write_trace_sync(make_trace("grid-post-0", "grid-post-rid-0", 1u, 3u), &err) == 0,
	      "grid post-model trace failed");
	ExpertGridResult g_after;
	CHECK(store.get_expert_grid("ckpt-h", 0u, 8u, 1u, g_after) == 0 &&
		      g_after.pos.size() == 8u && g_after.sample_tokens >= 16u,
	      "cached grid must refresh to 8 experts after model registration");

	/* 4) Transitive linking keeps links flat (<= 1 hop) & acyclic; unknown updates return -ENOENT */
	ScopeModelRecord mA, mB, mC;
	mA.model_id = "mA"; mA.checkpoint_id = "cA"; mA.n_layers = 4u; mA.d_model = 32u;
	mB.model_id = "mB"; mB.checkpoint_id = "cB"; mB.n_layers = 4u; mB.d_model = 32u;
	mC.model_id = "mC"; mC.checkpoint_id = "cC"; mC.n_layers = 4u; mC.d_model = 32u;
	CHECK(store.upsert_model(mA) == 0 && store.upsert_model(mB) == 0 && store.upsert_model(mC) == 0,
	      "upsert mA/mB/mC failed");
	CHECK(store.set_model_link("mA", "mB", &err) == 0, "link mA->mB failed");
	CHECK(store.set_model_link("mB", "mC", &err) == 0, "link mB->mC failed");
	CHECK(store.resolve_canonical_checkpoint("mA") == "cC" &&
		      store.resolve_canonical_checkpoint("mB") == "cC" &&
		      store.resolve_canonical_checkpoint("mC") == "cC",
	      "transitive link mA->mB then mB->mC must repoint mA to cC");
	CHECK(store.set_model_link("mC", "mA", &err) == 0, "link mC->mA cycle guard failed");
	CHECK(store.resolve_canonical_checkpoint("mC") == "cC",
	      "linking canonical target to its follower must not form a cycle");

	CHECK(store.set_active_lens("no-such-model", "jlens", 1) == -ENOENT,
	      "set_active_lens on unknown model must return -ENOENT");
	CHECK(store.set_steer_enabled("no-such-model", true) == -ENOENT,
	      "set_steer_enabled on unknown model must return -ENOENT");

	/* 5) Tampered routing_file path traversal and negative reply_count rejected safely */
	store.close();
	{
		sqlite3 *raw_db = nullptr;
		const fs::path db_path = dir.path() / "scope.sqlite3";
		CHECK(sqlite3_open(db_path.c_str(), &raw_db) == SQLITE_OK, "raw sqlite3_open failed");
		const char *sql =
			"UPDATE traces SET routing_file='../escape.bin' WHERE trace_id='req:1';"
			"UPDATE traces SET routing_file='/etc/passwd' WHERE trace_id='req/1';"
			"UPDATE traces SET reply_count=-5 WHERE trace_id='req_1';";
		CHECK(sqlite3_exec(raw_db, sql, nullptr, nullptr, nullptr) == SQLITE_OK,
		      "tamper SQL update failed");
		sqlite3_close(raw_db);
	}
	CHECK(store.open(dir.path().string(), &err) == 0, "reopen after tamper failed");
	TraceRoutingSlice bad_sl;
	CHECK(store.read_trace_routing("req:1", 0u, bad_sl) == -EINVAL,
	      "path traversal routing_file must return -EINVAL");
	CHECK(store.read_trace_routing("req/1", 0u, bad_sl) == -EINVAL,
	      "absolute routing_file must return -EINVAL");
	CHECK(store.read_trace_routing("req_1", 0u, bad_sl) == -ENOENT,
	      "negative reply_count clamped to 0 must return -ENOENT");
}

void test_delete_trace_and_checkpoint_artifacts()
{
	ScopedTempDir dir("cinder_scope_store_del");
	ScopedTempDir outside("cinder_scope_store_outside");
	ScopeStore store;
	std::string err;
	CHECK(store.open(dir.path().string(), &err) == 0, "open failed: " + err);

	ScopeModelRecord base;
	base.model_id = "base-m";
	base.checkpoint_id = "ckpt-base";
	base.n_layers = 2u;
	base.d_model = 4u;
	CHECK(store.upsert_model(base, &err) == 0, "upsert base failed");

	ScopeModelRecord linked = base;
	linked.model_id = "linked-m";
	linked.checkpoint_id = "ckpt-linked";
	CHECK(store.upsert_model(linked, &err) == 0, "upsert linked failed");
	CHECK(store.set_model_link("linked-m", "base-m", &err) == 0, "link failed");

	/* lenses_dir_for_model resolves canonical link */
	CHECK(store.lenses_dir_for_model("linked-m") == store.lenses_dir_for_model("base-m"),
	      "lenses_dir_for_model must resolve canonical linked checkpoint");
	CHECK(store.count_concepts("linked-m") == 0u, "initial concept count must be 0");
	fs::create_directories(dir.path() / "checkpoints" / "ckpt-base" / "concepts" / "c1");
	{
		std::ofstream ofs(dir.path() / "checkpoints" / "ckpt-base" / "concepts" / "c1" / "vectors.safetensors", std::ios::binary);
		ofs << "stub";
	}
	CHECK(store.count_concepts("linked-m") == 1u, "count_concepts must follow canonical link");

	/* delete_trace removes DB row + routing slab, and returns -ENOENT on unknown id */
	CHECK(store.delete_trace("missing-id", &err) == -ENOENT, "unknown id must return -ENOENT");

	ScopeTraceWrite tw;
	tw.trace_id = "tr-del-1";
	tw.rid = "rid-del-1";
	tw.model_id = "base-m";
	tw.prompt_tokens = {1};
	tw.reply_tokens = {2, 3};
	tw.n_moe_layers = 1u;
	tw.expert_k = 1u;
	tw.routing_ids = {0u, 1u};
	tw.routing_shares = {255u, 255u};
	CHECK(store.write_trace_sync(tw, &err) == 0, "write_trace_sync failed");

	ScopeTraceRecord rec;
	CHECK(store.get_trace("tr-del-1", rec) == 0, "get_trace before delete failed");
	CHECK(rec.prompt_count == 1u, "get_trace prompt_count mismatch");
	auto listed = store.list_traces("base-m", 10u);
	CHECK(listed.size() == 1u && listed[0].prompt_count == 1u, "list_traces prompt_count mismatch");
	const fs::path slab_path = dir.path() / rec.routing_file;
	CHECK(fs::exists(slab_path), "routing slab must exist before delete");
	CHECK(store.delete_trace("tr-del-1", &err) == 0, "delete_trace failed: " + err);
	CHECK(store.get_trace("tr-del-1", rec) == -ENOENT, "get_trace after delete must return -ENOENT");
	CHECK(!fs::exists(slab_path), "routing slab must be removed by delete_trace");

	/* Symlink slab must NOT delete external target */
	ScopeTraceWrite tw2;
	tw2.trace_id = "tr-del-sym";
	tw2.rid = "rid-del-sym";
	tw2.model_id = "base-m";
	tw2.prompt_tokens = {1};
	tw2.reply_tokens = {2};
	tw2.n_moe_layers = 1u;
	tw2.expert_k = 1u;
	tw2.routing_ids = {0u};
	tw2.routing_shares = {255u};
	CHECK(store.write_trace_sync(tw2, &err) == 0, "write_trace_sync tw2 failed");
	CHECK(store.get_trace("tr-del-sym", rec) == 0, "get_trace tw2 failed");

	const fs::path sym_slab = dir.path() / rec.routing_file;
	const fs::path target_file = outside.path() / "precious.bin";
	{
		std::ofstream ofs(target_file, std::ios::binary);
		ofs << "keep";
	}
	fs::remove(sym_slab);
	fs::create_symlink(target_file, sym_slab);
	CHECK(store.delete_trace("tr-del-sym", &err) == 0, "delete_trace with symlink slab should succeed");
	CHECK(fs::exists(target_file), "symlink target outside store must NOT be deleted");
}

void test_default_dir_and_tmp_hardening()
{
	/* Verify UID-scoped fallback when CINDER_SCOPE_DIR and HOME are unset. */
	struct EnvGuard {
		const char *name;
		bool        had = false;
		std::string old;
		explicit EnvGuard(const char *n) : name(n)
		{
			if (const char *v = std::getenv(n)) {
				had = true;
				old = v;
			}
		}
		~EnvGuard()
		{
			if (had)
				::setenv(name, old.c_str(), 1);
			else
				::unsetenv(name);
		}
	};
	{
		EnvGuard g_scope("CINDER_SCOPE_DIR");
		EnvGuard g_home("HOME");
		::unsetenv("CINDER_SCOPE_DIR");
		::unsetenv("HOME");
		const std::string expected =
			"/tmp/cinder-scope-" + std::to_string(static_cast<unsigned long>(::geteuid()));
		CHECK(default_scope_dir() == expected, "UID-scoped fallback mismatch: " + default_scope_dir());
	}

	/* Direct shared temp roots (including unnormalized / dot-segment spellings) must be rejected. */
	{
		ScopeStore store;
		std::string err;
		for (const char *bad_root : {"/tmp", "/private/tmp", "/var/tmp", "/private/var/tmp",
					     "//tmp", "//private/tmp", "/private//tmp", "/tmp/.",
					     "/private/tmp/.", "/tmp/foo/..", "/var/../tmp"}) {
			CHECK(store.open(bad_root, &err) == -EACCES,
			      std::string("opening shared temp root '") + bad_root + "' must fail with -EACCES");
		}
	}

	/* Under /tmp, ScopeStore::open creates with 0700 and tightens overly broad permissions. */
	const fs::path tmp_root = fs::path("/tmp") / ("cinder-scope-test-" + std::to_string(::getpid()));
	struct Cleanup {
		fs::path p;
		~Cleanup()
		{
			std::error_code ec;
			fs::remove_all(p, ec);
		}
	} cleanup{tmp_root};
	{
		std::error_code ec;
		fs::remove_all(tmp_root, ec);
	}

	{
		ScopeStore store;
		std::string err;
		CHECK(store.open(tmp_root.string(), &err) == 0, "open in /tmp failed: " + err);
		struct stat st{};
		CHECK(::lstat(tmp_root.c_str(), &st) == 0 && (st.st_mode & 0777) == 0700,
		      "new /tmp scope dir must have 0700 permissions");
		CHECK(::lstat((tmp_root / "traces").c_str(), &st) == 0 && (st.st_mode & 0777) == 0700,
		      "new /tmp traces dir must have 0700 permissions");
		store.close();

		CHECK(::chmod(tmp_root.c_str(), 0755) == 0, "chmod 0755 failed");
		CHECK(store.open(tmp_root.string(), &err) == 0, "reopen after chmod failed: " + err);
		CHECK(::lstat(tmp_root.c_str(), &st) == 0 && (st.st_mode & 0777) == 0700,
		      "reopen in /tmp must tighten mode back to 0700");
		store.close();
	}

	/* Unnormalized paths resolving into /tmp must still receive 0700 hardening. */
	{
		const std::string sub = "cinder-scope-norm-" + std::to_string(::getpid());
		const fs::path norm_real = fs::path("/tmp") / sub;
		Cleanup norm_cleanup{norm_real};
		std::error_code ec;
		fs::remove_all(norm_real, ec);

		ScopeStore store;
		std::string err;
		CHECK(store.open("//tmp/" + sub, &err) == 0, "open //tmp/<sub> failed: " + err);
		struct stat st{};
		CHECK(::lstat(norm_real.c_str(), &st) == 0 && (st.st_mode & 0777) == 0700,
		      "//tmp/<sub> must have 0700 permissions");
		store.close();

		CHECK(::chmod(norm_real.c_str(), 0755) == 0, "chmod 0755 failed");
		CHECK(store.open("/var/../tmp/" + sub, &err) == 0, "open /var/../tmp/<sub> failed: " + err);
		CHECK(::lstat(norm_real.c_str(), &st) == 0 && (st.st_mode & 0777) == 0700,
		      "/var/../tmp/<sub> must tighten back to 0700");
		store.close();

		CHECK(::chmod(norm_real.c_str(), 0755) == 0, "chmod 0755 failed");
		CHECK(store.open("/private//tmp/" + sub, &err) == 0, "open /private//tmp/<sub> failed: " + err);
		CHECK(::lstat(norm_real.c_str(), &st) == 0 && (st.st_mode & 0777) == 0700,
		      "/private//tmp/<sub> must tighten back to 0700");
		store.close();
	}

	/* Symlink root (with and without trailing slash), nested symlink in /tmp, and symlink db must be rejected. */
	{
		ScopedTempDir target("cinder_scope_sym_target");
		const fs::path sym_root = fs::path("/tmp") / ("cinder-scope-sym-" + std::to_string(::getpid()));
		Cleanup sym_cleanup{sym_root};
		std::error_code ec;
		fs::remove_all(sym_root, ec);
		fs::create_symlink(target.path(), sym_root);

		ScopeStore store;
		std::string err;
		CHECK(store.open(sym_root.string(), &err) == -EACCES, "symlink root_dir must be rejected");
		CHECK(store.open(sym_root.string() + "/", &err) == -EACCES,
		      "symlink root_dir with trailing slash must be rejected");
		CHECK(store.open((sym_root / "nested").string(), &err) == -EACCES,
		      "nested path through symlink in /tmp must be rejected");
	}
	{
		ScopedTempDir base("cinder_scope_sym_child");
		ScopedTempDir outside("cinder_scope_sym_out");
		fs::create_symlink(outside.path(), base.path() / "traces");
		ScopeStore store;
		std::string err;
		CHECK(store.open(base.path().string(), &err) == -EACCES, "symlink traces dir must be rejected");
	}
	{
		ScopedTempDir base("cinder_scope_sym_db");
		ScopedTempDir outside("cinder_scope_sym_db_out");
		const fs::path ext_db = outside.path() / "ext.sqlite3";
		{
			std::ofstream ofs(ext_db);
			ofs << "";
		}
		fs::create_symlink(ext_db, base.path() / "scope.sqlite3");
		ScopeStore store;
		std::string err;
		CHECK(store.open(base.path().string(), &err) == -EACCES, "symlink scope.sqlite3 must be rejected");
	}
	for (const char *sidecar : {"scope.sqlite3-wal", "scope.sqlite3-shm"}) {
		ScopedTempDir base("cinder_scope_sym_sidecar");
		ScopedTempDir outside("cinder_scope_sym_sidecar_out");
		const fs::path ext_file = outside.path() / "ext.bin";
		{
			std::ofstream ofs(ext_file);
			ofs << "";
		}
		fs::create_symlink(ext_file, base.path() / sidecar);
		ScopeStore store;
		std::string err;
		CHECK(store.open(base.path().string(), &err) == -EACCES,
		      std::string("symlink ") + sidecar + " must be rejected");
	}
}

} /* namespace */

int main()
{
	test_base64_and_models_linking();
	test_async_traces_routing_analytics_and_grid();
	test_metalscope_readonly_import();
	test_store_hardening_regressions();
	test_delete_trace_and_checkpoint_artifacts();
	test_default_dir_and_tmp_hardening();
	if (g_fails != 0) {
		std::fprintf(stderr, "test_scope_store: %d failure(s)\n", g_fails);
		return 1;
	}
	std::printf("test_scope_store: PASS\n");
	return 0;
}
