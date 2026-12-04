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
#include "json.h"
#include "scope_lens.h"
#include "scope_store.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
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

} /* namespace */

int main()
{
	test_base64_and_models_linking();
	test_async_traces_routing_analytics_and_grid();
	test_metalscope_readonly_import();
	if (g_fails != 0) {
		std::fprintf(stderr, "test_scope_store: %d failure(s)\n", g_fails);
		return 1;
	}
	std::printf("test_scope_store: PASS\n");
	return 0;
}
