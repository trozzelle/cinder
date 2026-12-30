#include "server/serve/serve_http_helpers.h"
#include "server/serve/serve_suites.h"
#include "server/serve/serve_test_harness.h"
#include "backend/common/backend.h"
#include "formats/model_store.h"
#include "harness/inkling2_synth.h"
#include "quant/quant_format.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace cinder::serve_test
{

namespace fs = std::filesystem;

void test_embed_sequence_inkling2(const fs::path &tmp_root, bool cpu_only)
{
	namespace ik = ink2_synth;
	const std::string path = (tmp_root / "ink2_embed.gguf").string();
	/* The same non-default RMS epsilon as the Metal parity checkpoints: a head that used the wrong norm diverges. */
	CHECK(!ik::write_model(path, 53u, false, ik::kPasses, false, 1e-2f).empty(),
	      "write the synthetic Inkling 2 checkpoint");
	const std::vector<int32_t> ids = {3, 17, 5, 29, 11, 2, 38, 7, 21};
	const uint32_t T = static_cast<uint32_t>(ids.size()), D = ik::kD, V = ik::kVocab;
	std::string err;

	auto unit_of = [](std::vector<float> v) {
		const double n = vec_l2(v);
		for (float &x : v)
			x = static_cast<float>(static_cast<double>(x) / n);
		return v;
	};
	auto cosine = [](const std::vector<float> &a, const std::vector<float> &b) {
		double dot = 0.0, na = 0.0, nb = 0.0;
		for (size_t i = 0u; i < a.size() && i < b.size(); i++) {
			dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
			na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
			nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
		}
		return (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
	};

	/* 1. Backend contract on the standalone Inkling 2 CPU backend. */
	std::vector<float> rows(static_cast<size_t>(T) * D);
	{
		std::unique_ptr<ModelStore> store;
		ModelConfig cfg;
		CHECK(open_model_store(path, store, &err) == 0 &&
		              store->parse_model_config(cfg, &err) == 0,
		      "open: " + err);
		auto be = create_inkling2_cpu_backend();
		CHECK(be->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0,
		      "load the Inkling 2 CPU backend");
		KvPoolConfig kv{};
		kv.max_seq_len = 64u;
		kv.max_slots = 1u;
		CHECK(be->alloc_state_paged(kv) == 0, "allocate paged state");
		CHECK(be->extract_last_hidden(T, rows.data()) == -EINVAL,
		      "before any forward pass there is nothing to extract");
		CHECK(be->embed_tokens(ids.data(), T) == 0 &&
		              be->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, T) == 0,
		      "prefill the sequence");
		CHECK(be->extract_last_hidden(T, rows.data()) == 0, "extract_last_hidden");
		CHECK(be->extract_last_hidden(0u, rows.data()) == -EINVAL &&
		              be->extract_last_hidden(T + 1u, rows.data()) == -EINVAL &&
		              be->extract_last_hidden(T, nullptr) == -EINVAL,
		      "zero rows, rows beyond what ran, and a null buffer are refused");

		std::vector<float> first_row(rows.begin(), rows.begin() + D),
			last_row(rows.end() - D, rows.end());
		CHECK(max_abs_diff(first_row, last_row) > 1e-3f,
		      "rows of different positions differ (non-degenerate stack)");

		std::vector<float> logits(static_cast<size_t>(T) * V), again(rows.size());
		CHECK(be->final_norm_and_lm_head(T, false, logits.data()) == 0,
		      "lm_head over every row");
		CHECK(be->extract_last_hidden(T, again.data()) == 0 && again == rows,
		      "extraction is repeatable and leaves the finished stack intact");
		std::vector<float> logits2(logits.size());
		CHECK(be->final_norm_and_lm_head(T, false, logits2.data()) == 0 &&
		              logits2 == logits,
		      "extraction does not disturb the logits path");

		/* Softcapped lm_head applied to the extracted rows reproduces the backend's logits exactly. */
		std::vector<float> head;
		CHECK(load_weight_f32(store->find_tensor("output.weight"), head) == 0 &&
		              head.size() >= static_cast<size_t>(V) * D,
		      "output.weight dequantizes");
		const double cap = cfg.inkling2.final_logit_softcap;
		CHECK(cap > 0.0, "the synthetic checkpoint softcaps its logits");
		double worst = 0.0;
		for (uint32_t t = 0u; t < T; t++) {
			for (uint32_t v = 0u; v < V; v++) {
				double z = 0.0;
				for (uint32_t d = 0u; d < D; d++)
					z += static_cast<double>(
						     head[static_cast<size_t>(v) * D + d]) *
					     static_cast<double>(
						     rows[static_cast<size_t>(t) * D + d]);
				const double want = std::tanh(z / cap) * cap;
				worst = std::max(
					worst,
					std::fabs(want -
				                  static_cast<double>(
							  logits[static_cast<size_t>(t) * V + v])));
			}
		}
		CHECK(worst < 1e-4,
		      "softcap(lm_head . extracted row) must equal the logits; worst diff " +
		              std::to_string(worst));
	}

	std::vector<float> want_mean(D, 0.0f), want_last(rows.end() - D, rows.end());
	{
		std::vector<double> acc(D, 0.0);
		for (uint32_t t = 0u; t < T; t++)
			for (uint32_t d = 0u; d < D; d++)
				acc[d] += static_cast<double>(rows[static_cast<size_t>(t) * D + d]);
		for (uint32_t d = 0u; d < D; d++)
			want_mean[d] = static_cast<float>(acc[d] / static_cast<double>(T));
	}
	CHECK(max_abs_diff(want_mean, want_last) > 1e-3f,
	      "mean and last-token pooling differ on this model");

	auto make_opts = [&](ExecMode mode) {
		EngineOptions o;
		o.model_path = path;
		o.mode = mode;
		o.context_len = 48u;
		o.prefill_chunk = 4u; /* nine tokens run as 4 + 4 + 1 */
		o.prefix_cache_slots = 0u;
		o.max_batch_size = 2u;
		o.temperature = 0.0f;
		o.matmul_path = MatmulPath::Scalar;
		return o;
	};
	struct Pooled {
		std::vector<float> mean, last, unit_mean;
		std::vector<int32_t>
			gen_after; /* greedy decode of the same prompt after the embeddings */
	};
	auto embed_all = [&](const EngineOptions &o, Pooled &p, std::string &why) -> bool {
		DualGpuEngine e;
		if (e.init(o, &why) != 0)
			return false;
		if (e.embed_sequence(ids, EmbedPoolMode::Mean, false, p.mean, &why) != 0 ||
		    e.embed_sequence(ids, EmbedPoolMode::LastToken, false, p.last, &why) != 0 ||
		    e.embed_sequence(ids, EmbedPoolMode::Mean, true, p.unit_mean, &why) != 0) {
			e.shutdown();
			return false;
		}
		GenerateRequest r;
		r.prompt_ids = ids;
		r.max_tokens = 4u;
		RunCapture g;
		const bool ok = run_captured(e, r, g);
		why = g.err;
		p.gen_after = g.stats.generated_ids;
		e.shutdown();
		return ok;
	};
	std::vector<int32_t> gen_plain;
	{
		DualGpuEngine e;
		CHECK(e.init(make_opts(ExecMode::SingleCpu), &err) == 0, err.c_str());
		GenerateRequest r;
		r.prompt_ids = ids;
		r.max_tokens = 4u;
		RunCapture g;
		CHECK(run_captured(e, r, g) && !g.stats.generated_ids.empty(),
		      "plain Inkling 2 decode: " + g.err);
		gen_plain = g.stats.generated_ids;
		e.shutdown();
	}

	/* 2. Engine pooling over chunked prefill equals the pooled backend rows, and generation afterwards is unchanged. */
	Pooled cpu;
	CHECK(embed_all(make_opts(ExecMode::SingleCpu), cpu, err),
	      "single-cpu engine embeddings: " + err);
	CHECK(max_abs_diff(cpu.mean, want_mean) < 1e-4f &&
	              max_abs_diff(cpu.last, want_last) < 1e-4f,
	      "engine mean/last pooling equals the pooled backend rows: mean " +
	              std::to_string(max_abs_diff(cpu.mean, want_mean)) + " last " +
	              std::to_string(max_abs_diff(cpu.last, want_last)));
	CHECK(std::fabs(vec_l2(cpu.unit_mean) - 1.0) < 1e-5 &&
	              max_abs_diff(cpu.unit_mean, unit_of(want_mean)) < 1e-4f,
	      "L2 normalization is applied to the mean-pooled vector");
	CHECK(cpu.gen_after == gen_plain,
	      "Inkling 2 decode after embeddings equals a decode on a fresh engine");

	/* 3. CPU+CPU topologies hand the rows back from whichever device owns the head. */
	struct Topo {
		const char *name;
		ExecMode mode;
		uint32_t split_layer;
	};
	const Topo topos[] = {
		{"layer-split at 0 (head owner holds every layer)", ExecMode::LayerSplit, 0u},
		{"layer-split at loop start", ExecMode::LayerSplit, ik::kLoopStart},
		{"layer-split mid-core (n_bank > 0 boundary)", ExecMode::LayerSplit,
	         ik::kLoopStart + 1u},
		{"layer-split after the loop", ExecMode::LayerSplit, ik::kLoopEnd},
		{"expert-split", ExecMode::ExpertSplit, 0u},
	};
	for (const Topo &tp : topos) {
		EngineOptions o = make_opts(tp.mode);
		o.first_gpu = GpuChoice::Cpu;
		o.second_gpu = GpuChoice::Cpu;
		o.wire_f32 = true;
		o.split_layer = tp.split_layer;
		o.expert_ratio = 0.5f;
		Pooled p;
		CHECK(embed_all(o, p, err), std::string("cpu+cpu ") + tp.name + ": " + err);
		CHECK(max_abs_diff(p.mean, cpu.mean) < 1e-4f &&
		              max_abs_diff(p.last, cpu.last) < 1e-4f &&
		              max_abs_diff(p.unit_mean, cpu.unit_mean) < 1e-4f,
		      std::string("cpu+cpu ") + tp.name + " embeddings equal single-cpu: mean " +
		              std::to_string(max_abs_diff(p.mean, cpu.mean)) + " last " +
		              std::to_string(max_abs_diff(p.last, cpu.last)));
		CHECK(p.gen_after == gen_plain,
		      std::string("cpu+cpu ") + tp.name + ": decode after embeddings is unchanged");
	}

	/* 4. Metal 4: the depth head runs on the GPU for single-Metal and for either layer-split owner. */
	char metal_note[192] = "";
	if (!cpu_only) {
		struct MetalCase {
			const char *name;
			ExecMode mode;
			GpuChoice first, second;
			uint32_t split_layer;
		};
		const MetalCase mcases[] = {
			{"single-metal", ExecMode::SingleMetal, GpuChoice::Metal, GpuChoice::Cpu,
		         0u},
			{"Metal+CPU layer-split mid-core", ExecMode::LayerSplit, GpuChoice::Metal,
		         GpuChoice::Cpu, ik::kLoopStart + 1u},
			{"CPU+Metal layer-split mid-core", ExecMode::LayerSplit, GpuChoice::Cpu,
		         GpuChoice::Metal, ik::kLoopStart + 1u},
			{"CPU+Metal layer-split at loop start", ExecMode::LayerSplit,
		         GpuChoice::Cpu, GpuChoice::Metal, ik::kLoopStart},
		};
		double worst_raw = 0.0, worst_cos_gap = 0.0;
		for (const MetalCase &mc : mcases) {
			EngineOptions o = make_opts(mc.mode);
			o.first_gpu = mc.first;
			o.second_gpu = mc.second;
			o.wire_f32 = true;
			o.split_layer = mc.split_layer;
			Pooled p;
			CHECK(embed_all(o, p, err), std::string(mc.name) + ": " + err);
			const double dm = max_abs_diff(p.mean, cpu.mean),
				     dl = max_abs_diff(p.last, cpu.last);
			const double cm = cosine(p.mean, cpu.mean), cl = cosine(p.last, cpu.last);
			worst_raw = std::max({worst_raw, dm, dl});
			worst_cos_gap = std::max({worst_cos_gap, 1.0 - cm, 1.0 - cl});
			CHECK(dm < 5e-3 && dl < 5e-3 && cm > 0.9999 && cl > 0.9999,
			      std::string(mc.name) + " vs CPU: mean max_abs " + std::to_string(dm) +
			              " last " + std::to_string(dl) + " cosine " +
			              std::to_string(cm) + "/" + std::to_string(cl));
			CHECK(std::fabs(vec_l2(p.unit_mean) - 1.0) < 1e-5,
			      std::string(mc.name) + ": unit-length mean embedding");
			CHECK(!p.gen_after.empty(),
			      std::string(mc.name) + ": decode after embeddings runs");
		}
		std::snprintf(metal_note, sizeof(metal_note),
		              ", Metal parity worst max_abs %.2e (cosine gap %.1e)", worst_raw,
		              worst_cos_gap);
	}
	fs::remove(path);
	std::printf("[PASS] embed_sequence_inkling2 (%s): rows == lm_head input, pooling, "
	            "single/layer-split/expert-split%s\n",
	            cpu_only ? "cpu" : "cpu+metal", metal_note);
}

namespace
{

bool base64_decode(const std::string &s, std::vector<uint8_t> &out)
{
	static const std::string tbl =
		"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	out.clear();
	uint32_t acc = 0u;
	int bits = 0;
	for (char c : s) {
		if (c == '=')
			break;
		const size_t p = tbl.find(c);
		if (p == std::string::npos)
			return false;
		acc = (acc << 6) | static_cast<uint32_t>(p);
		bits += 6;
		if (bits >= 8) {
			bits -= 8;
			out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
		}
	}
	return true;
}

/* data[i].embedding as floats, from either encoding_format. */
bool embedding_of(const JsonValue &resp, size_t index, std::vector<float> &out)
{
	out.clear();
	const JsonValue *data = resp.find("data");
	if (!data || !data->is_array() || index >= data->as_array().size())
		return false;
	const JsonValue *e = data->as_array()[index].find("embedding");
	if (!e)
		return false;
	if (e->is_string()) {
		std::vector<uint8_t> bytes;
		if (!base64_decode(e->as_string(), bytes) || bytes.size() % 4u != 0u)
			return false;
		for (size_t i = 0; i < bytes.size(); i += 4u) {
			const uint32_t u = static_cast<uint32_t>(bytes[i]) |
			                   (static_cast<uint32_t>(bytes[i + 1u]) << 8) |
			                   (static_cast<uint32_t>(bytes[i + 2u]) << 16) |
			                   (static_cast<uint32_t>(bytes[i + 3u]) << 24);
			float f = 0.0f;
			std::memcpy(&f, &u, 4);
			out.push_back(f);
		}
		return true;
	}
	if (!e->is_array())
		return false;
	for (const JsonValue &v : e->as_array()) {
		if (!v.is_number() || !std::isfinite(v.as_double()))
			return false;
		out.push_back(static_cast<float>(v.as_double()));
	}
	return true;
}

} /* namespace */

void test_serve_embeddings(const fs::path &dir, bool cpu_only)
{
	ServerOptions so = constrained_server_opts(dir, "q35-embed");
	so.engine.prefill_chunk = 4u;
	so.engine.max_batch_size = 2u;
	CinderServer srv;
	std::string err;
	CHECK(srv.start(so, &err) == 0, err.c_str());
	CHECK(srv.wait_ready(15000u, &err) == 0, err.c_str());
	const uint16_t port = srv.bound_port();
	const uint32_t D = 64u;
	auto embed = [&](const std::string &body) {
		return post_path(port, "/v1/embeddings", body);
	};
	auto parsed = [&](const std::string &body, JsonValue &j) {
		const std::string r = embed(body);
		j = parse_resp_json(r);
		return r.find("200 OK") != std::string::npos && j.is_object();
	};

	/* 1. A string input: the OpenAI list shape, unit-norm d_model floats, usage counts. */
	JsonValue single;
	std::vector<float> single_vec;
	{
		CHECK(parsed(R"({"model":"x","input":"abcdef"})", single),
		      "string input must succeed");
		CHECK(single.find("object") && single.find("object")->as_string() == "list" &&
		              single.find("model") &&
		              single.find("model")->as_string() == "q35-embed",
		      "list envelope: " + json_stringify(single).substr(0, 120));
		const JsonValue *data = single.find("data");
		CHECK(data && data->as_array().size() == 1u &&
		              data->as_array()[0].find("object")->as_string() == "embedding" &&
		              data->as_array()[0].find("index")->as_int() == 0,
		      "data[0] shape");
		CHECK(embedding_of(single, 0u, single_vec) && single_vec.size() == D,
		      "embedding has d_model floats");
		CHECK(std::fabs(vec_l2(single_vec) - 1.0) < 1e-4, "embeddings are unit length");
		const JsonValue *usage = single.find("usage");
		CHECK(usage && usage->find("prompt_tokens")->as_int() == 6 &&
		              usage->find("total_tokens")->as_int() == 6,
		      "usage counts the six prompt tokens");
	}
	/* 2. An array of strings is a batch; equal text gives an equal vector. */
	{
		JsonValue j;
		CHECK(parsed(R"({"input":["abc","def","abcdef"]})", j),
		      "string array must succeed");
		CHECK(j.find("data")->as_array().size() == 3u, "one embedding per input");
		std::vector<float> a, b, c;
		CHECK(embedding_of(j, 0u, a) && embedding_of(j, 1u, b) && embedding_of(j, 2u, c),
		      "all three decode");
		for (size_t i = 0; i < 3u; i++)
			CHECK(j.find("data")->as_array()[i].find("index")->as_int() ==
			              static_cast<int64_t>(i),
			      "indices count up");
		CHECK(max_abs_diff(c, single_vec) < 1e-6f,
		      "the same text embeds identically in a batch");
		CHECK(max_abs_diff(a, b) > 1e-4f && max_abs_diff(a, c) > 1e-4f,
		      "different texts embed differently");
		CHECK(j.find("usage")->find("prompt_tokens")->as_int() == 12,
		      "usage sums every input (3 + 3 + 6)");
	}
	/* 3. Token-id inputs: one flat array is one input, an array of arrays is a batch. */
	{
		JsonValue j;
		std::vector<float> v;
		CHECK(parsed(R"({"input":[0,1,2,3,4,5]})", j) &&
		              j.find("data")->as_array().size() == 1u,
		      "token-id array");
		CHECK(embedding_of(j, 0u, v) && max_abs_diff(v, single_vec) < 1e-6f,
		      "ids 0..5 are the tokens of \"abcdef\" and give the same vector");
		CHECK(parsed(R"({"input":[[0,1,2],[3,4,5]]})", j) &&
		              j.find("data")->as_array().size() == 2u,
		      "array of token-id arrays");
		CHECK(j.find("usage")->find("prompt_tokens")->as_int() == 6,
		      "usage counts token ids");
	}
	/* 4. base64: little-endian IEEE-754 float32, identical values to the float encoding. */
	{
		JsonValue j;
		std::vector<float> v;
		CHECK(parsed(R"({"input":"abcdef","encoding_format":"base64"})", j),
		      "base64 request");
		CHECK(j.find("data")->as_array()[0].find("embedding")->is_string(),
		      "embedding is a base64 string");
		CHECK(embedding_of(j, 0u, v) && v.size() == D &&
		              max_abs_diff(v, single_vec) < 1e-7f,
		      "base64 decodes to the float embedding");
		CHECK(parsed(R"({"input":"abcdef","encoding_format":"float"})", j) &&
		              j.find("data")->as_array()[0].find("embedding")->is_array(),
		      "explicit float format");
	}
	/* 5. Matryoshka dimensions: a re-normalized prefix. */
	{
		JsonValue j;
		std::vector<float> v;
		CHECK(parsed(R"({"input":"abcdef","dimensions":16})", j), "dimensions request");
		CHECK(embedding_of(j, 0u, v) && v.size() == 16u &&
		              std::fabs(vec_l2(v) - 1.0) < 1e-4,
		      "16 dimensions, unit norm");
		std::vector<float> prefix(single_vec.begin(), single_vec.begin() + 16);
		const double n = vec_l2(prefix);
		for (float &x : prefix)
			x = static_cast<float>(static_cast<double>(x) / n);
		CHECK(max_abs_diff(v, prefix) < 1e-5f,
		      "the truncated vector is the re-normalized prefix");
		CHECK(parsed(R"({"input":"abcdef","dimensions":64})", j) &&
		              embedding_of(j, 0u, v) && max_abs_diff(v, single_vec) < 1e-6f,
		      "dimensions == d_model changes nothing");
	}
	/* 6. Pooling mode. */
	{
		JsonValue j;
		std::vector<float> last, mean;
		CHECK(parsed(R"({"input":"abcdef","pooling":"last"})", j) &&
		              embedding_of(j, 0u, last) && std::fabs(vec_l2(last) - 1.0) < 1e-4,
		      "last-token pooling");
		CHECK(max_abs_diff(last, single_vec) > 1e-4f,
		      "last-token pooling differs from the default mean pooling");
		CHECK(parsed(R"({"input":"abcdef","pooling":"mean"})", j) &&
		              embedding_of(j, 0u, mean) && max_abs_diff(mean, single_vec) < 1e-6f,
		      "explicit mean pooling is the default");
		CHECK(parsed(R"({"input":"x","pooling":"last"})", j),
		      "single-token input with last pooling");
	}
	/* 7. Rejected requests are HTTP 400. */
	{
		std::string many = R"({"input":[)";
		for (int i = 0; i < 65; i++)
			many += (i ? ",\"a\"" : "\"a\"");
		many += "]}";
		std::string sixty_four = R"({"input":[)";
		for (int i = 0; i < 64; i++)
			sixty_four += (i ? ",\"a\"" : "\"a\"");
		sixty_four += "]}";
		JsonValue j;
		CHECK(parsed(sixty_four, j) && j.find("data")->as_array().size() == 64u,
		      "exactly 64 inputs are accepted");
		const std::string long_text =
			std::string(R"({"input":")") + std::string(5000u, 'a') + "\"}";
		const std::vector<std::pair<std::string, const char *>> bad = {
			{R"({"model":"x"})", "input"},
			{R"({"input":""})", "input"},
			{R"({"input":null})", "input"},
			{R"({"input":[]})", "input"},
			{R"({"input":[""]})", "input"},
			{R"({"input":[[]]})", "input"},
			{R"({"input":5})", "input"},
			{R"({"input":[1,"a"]})", "input"},
			{R"({"input":[-1]})", "token"},
			{R"({"input":[999999]})", "token"},
			{R"({"input":[1.5]})", "input"},
			{many, "64"},
			{R"({"input":"abc","dimensions":0})", "dimensions"},
			{R"({"input":"abc","dimensions":-1})", "dimensions"},
			{R"({"input":"abc","dimensions":65})", "dimensions"},
			{R"({"input":"abc","dimensions":1.5})", "dimensions"},
			{R"({"input":"abc","dimensions":"16"})", "dimensions"},
			{R"({"input":"abc","encoding_format":"int8"})", "encoding_format"},
			{R"({"input":"abc","encoding_format":5})", "encoding_format"},
			{R"({"input":"abc","pooling":"max"})", "pooling"},
			{long_text, "context"},
		};
		for (const auto &b : bad) {
			const std::string r = embed(b.first);
			CHECK(r.find("400 Bad Request") != std::string::npos &&
			              http_body(r).find(b.second) != std::string::npos,
			      "must reject " + b.first.substr(0, 80) + ": " + http_body(r));
		}
		const std::string rg = http_request(
			port, "GET /v1/embeddings HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(rg.find("405 Method Not Allowed") != std::string::npos, "GET is a 405");
		JsonValue ok;
		CHECK(parsed(R"({"input":"abc","dimensions":null,"encoding_format":null,"pooling":null,"user":"u"})",
		             ok),
		      "null optional fields and user are accepted");
	}
	/* 8. Embeddings interleave with generation: neither corrupts the other, in both directions. */
	{
		const std::string chat_body =
			R"({"model":"q35-embed","messages":[{"role":"user","content":"abcabc"}],"max_tokens":24,"temperature":0})";
		const std::string want_chat =
			first_content(parse_resp_json(post_chat(port, chat_body)));
		CHECK(!want_chat.empty(), "baseline chat content");
		std::atomic<int> chat_bad{0}, embed_bad{0};
		std::atomic<bool> stop_chat{false};
		std::vector<std::thread> chats;
		for (int t = 0; t < 2; t++) {
			chats.emplace_back([&]() {
				while (!stop_chat.load(std::memory_order_relaxed)) {
					const std::string r = post_chat(port, chat_body);
					if (r.find("200 OK") == std::string::npos ||
					    first_content(parse_resp_json(r)) != want_chat)
						chat_bad.fetch_add(1);
				}
			});
		}
		std::thread embedder([&]() {
			for (int i = 0; i < 12; i++) {
				JsonValue j;
				std::vector<float> v;
				if (!parsed(R"({"input":"abcdef"})", j) ||
				    !embedding_of(j, 0u, v) || max_abs_diff(v, single_vec) > 1e-6f)
					embed_bad.fetch_add(1);
			}
		});
		embedder.join();
		stop_chat.store(true, std::memory_order_relaxed);
		for (auto &t : chats)
			t.join();
		CHECK(embed_bad.load() == 0,
		      "embeddings under concurrent generation must equal the idle embedding");
		CHECK(chat_bad.load() == 0,
		      "generation under concurrent embeddings must equal the idle generation");

		/* 8b. A flood of embeddings cannot starve generation: after every embedding generation gets a turn.
		 * Each flood request is a 24-input batch, so the worker holds an embedding for far longer than a client
		 * needs to send the next one and the embedding queue is never empty while the flood runs. */
		std::string flood_body = R"({"input":[)";
		for (int i = 0; i < 24; i++)
			flood_body += std::string(i ? "," : "") +
			              R"("abcdefghijklmnopqrstuvwxyzabcdefghijklmn")";
		flood_body += "]}";
		std::vector<float> flood_ref;
		{
			JsonValue j;
			CHECK(parsed(flood_body, j) && embedding_of(j, 0u, flood_ref) &&
			              flood_ref.size() == D,
			      "idle flood-batch embedding");
		}
		std::atomic<bool> flood_stop{false};
		std::atomic<int> flood_bad{0};
		std::vector<std::thread> flood;
		for (int t = 0; t < 4; t++) {
			flood.emplace_back([&]() {
				const auto deadline =
					std::chrono::steady_clock::now() + std::chrono::seconds(8);
				while (!flood_stop.load(std::memory_order_relaxed) &&
				       std::chrono::steady_clock::now() < deadline) {
					JsonValue j;
					std::vector<float> v;
					if (!parsed(flood_body, j) ||
					    j.find("data")->as_array().size() != 24u ||
					    !embedding_of(j, 23u, v) ||
					    max_abs_diff(v, flood_ref) > 1e-6f)
						flood_bad.fetch_add(1);
				}
			});
		}
		/* Let the flood saturate the embedding queue before the first chat arrives. */
		std::this_thread::sleep_for(std::chrono::milliseconds(100));
		const auto chat_t0 = std::chrono::steady_clock::now();
		int chats_ok = 0;
		for (int i = 0; i < 3; i++)
			chats_ok += (first_content(parse_resp_json(post_chat(port, chat_body))) ==
			             want_chat)
			                    ? 1
			                    : 0;
		const double chat_s =
			std::chrono::duration<double>(std::chrono::steady_clock::now() - chat_t0)
				.count();
		flood_stop.store(true, std::memory_order_relaxed);
		for (auto &t : flood)
			t.join();
		CHECK(flood_bad.load() == 0,
		      "embeddings during a flood still equal the idle embedding");
		CHECK(chats_ok == 3,
		      "chat requests during an embedding flood succeed with the idle output");
		CHECK(chat_s < 4.0, "three chat requests took " + std::to_string(chat_s) +
		                            " s under an embedding flood: generation starved");
	}
	/* 9. Telemetry. */
	CHECK(metric_u64(port, "cinder_serve_embedding_requests_total") >= 10u,
	      "embedding request counter");
	srv.stop();

	/* 10. Metal 4 server vs CPU server: the same pooled vectors. */
	if (!cpu_only) {
		ServerOptions mo = so;
		mo.engine.mode = ExecMode::SingleMetal;
		CinderServer msrv;
		CHECK(msrv.start(mo, &err) == 0 && msrv.wait_ready(30000u, &err) == 0, err.c_str());
		const uint16_t mport = msrv.bound_port();
		for (const char *body : {R"({"input":"abcdef","pooling":"last"})",
		                         R"({"input":["abc","fedcba"],"dimensions":16})"}) {
			const std::string mr = post_path(mport, "/v1/embeddings", body);
			CHECK(mr.find("200 OK") != std::string::npos,
			      "Metal embeddings: " + http_body(mr));
		}
		std::vector<float> mv;
		const JsonValue mj = parse_resp_json(
			post_path(mport, "/v1/embeddings", R"({"input":"abcdef"})"));
		CHECK(embedding_of(mj, 0u, mv) && max_abs_diff(mv, single_vec) < 1e-3f,
		      "Metal server embedding matches the CPU server: " +
		              std::to_string(max_abs_diff(mv, single_vec)));
		msrv.stop();
	}
	std::printf("[PASS] serve_embeddings (%s): string/array/token-id inputs, base64, "
	            "dimensions, pooling, 400s, "
	            "interleaved generation%s\n",
	            cpu_only ? "cpu" : "cpu+metal", cpu_only ? "" : ", Metal parity");
}

/*
 * An embedding occupies the engine like any request: /v1/status and /metrics report the server busy for the whole job and
 * idle again by the time the response arrives. A single-slot speculative server reports speculation only for work that can
 * speculate: never for an embedding, nor for a request with penalties, bias or logprobs.
 */

} /* namespace cinder::serve_test */
