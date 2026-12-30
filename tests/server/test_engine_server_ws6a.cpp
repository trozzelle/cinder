/*
 * Cinder: tests/test_engine_server_ws6a.cpp
 *
 * End-to-end HTTP integration tests for WS-6A (PR 6A-3):
 *   1. Raw GBNF `grammar` on /v1/chat/completions, /v1/completions, /v1/responses + conflict checks.
 *   2. Multi-choice `n > 1` (non-streaming and SSE streaming) on /v1/chat/completions & /v1/completions.
 *   3. OpenAI `prediction` (Predicted Outputs) on /v1/chat/completions + completion_tokens_details.
 *   4. `prompt_cache_key` prefix isolation over HTTP.
 *   5. Snapshot-backed `/slots` (GET /slots, POST /slots/{id}?action=save|restore|erase, 501 without
 *      --slot-save-path, 400 path traversal rejection, id_slot affinity).
 *   6. Stateful `/v1/responses` (`store` default true, `store: false`, `previous_response_id` chaining,
 *      GET /v1/responses/{id}, GET /v1/responses/{id}/input_items, DELETE /v1/responses/{id}).
 */

#include "base/json.h"
#include "harness/mini_gguf.h"
#include "server/server.h"

#include <arpa/inet.h>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <netinet/in.h>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));     \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

std::vector<float> rvec(std::mt19937 &rng, size_t n, float scale)
{
	std::uniform_real_distribution<float> dist(-scale, scale);
	std::vector<float> out(n);
	for (size_t i = 0u; i < n; i++)
		out[i] = dist(rng);
	return out;
}

std::string write_ws6a_test_gguf()
{
	std::mt19937 rng(2026u);
	constexpr uint32_t V = 64u, D = 32u, NH = 2u, NKV = 1u, HD = 16u, DFF = 64u, NL = 2u;
	cinder::test_synth::MiniGgufWriter w;
	w.add_str("general.architecture", "llama");
	w.add_str("tokenizer.ggml.model", "gpt2");
	w.add_u32("llama.vocab_size", V);
	w.add_u32("llama.context_length", 256u);
	w.add_u32("llama.embedding_length", D);
	w.add_u32("llama.block_count", NL);
	w.add_u32("llama.feed_forward_length", DFF);
	w.add_u32("llama.attention.head_count", NH);
	w.add_u32("llama.attention.head_count_kv", NKV);
	w.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32("llama.rope.freq_base", 10000.0f);
	w.add_u32("llama.rope.dimension_count", HD);

	std::vector<std::string> vocab(V);
	vocab[0] = "<unk>";
	vocab[1] = "</s>";
	vocab[2] = "<s>";
	vocab[3] = " ";
	vocab[4] = "\n";
	vocab[5] = "A";
	vocab[6] = "B";
	vocab[7] = "C";
	vocab[8] = "D";
	vocab[9] = "E";
	vocab[10] = "F";
	vocab[11] = "ALPHA";
	vocab[12] = "BETA";
	vocab[13] = "hello";
	vocab[14] = "world";
	vocab[15] = "user";
	vocab[16] = "assistant";
	vocab[17] = "system";
	vocab[18] = ":";
	vocab[19] = "T";
	vocab[20] = "L";
	vocab[21] = "P";
	vocab[22] = "H";
	for (uint32_t i = 23u; i < V; i++)
		vocab[i] = std::string(1u, static_cast<char>('a' + (i - 23u) % 26u));
	w.add_str_arr("tokenizer.ggml.tokens", vocab);
	w.add_u32("tokenizer.ggml.bos_token_id", 2u);
	w.add_u32("tokenizer.ggml.eos_token_id", 1u);

	/* Deterministic cycle 5->6->7->8->9->10->5 for strong greedy prediction testing. */
	std::vector<float> emb = rvec(rng, V * D, 0.05f);
	std::vector<float> out = rvec(rng, V * D, 0.05f);
	for (uint32_t t = 0u; t < V; t++) {
		const uint32_t c = (t >= 5u && t <= 10u) ? (t - 5u) : 0u;
		emb[t * D + c] = 2.0f;
	}
	for (uint32_t k = 0u; k < 6u; k++)
		out[(5u + (k + 1u) % 6u) * D + k] = 5.0f;

	w.add_f32_tensor("token_embd.weight", {D, V}, emb);
	w.add_f32_tensor("output_norm.weight", {D}, std::vector<float>(D, 1.0f));
	w.add_f32_tensor("output.weight", {D, V}, out);
	const float s = 0.02f;
	for (uint32_t l = 0u; l < NL; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(p + "attn_norm.weight", {D}, std::vector<float>(D, 1.0f));
		w.add_f32_tensor(p + "ffn_norm.weight", {D}, std::vector<float>(D, 1.0f));
		w.add_f32_tensor(p + "attn_q.weight", {D, NH * HD}, rvec(rng, D * NH * HD, s));
		w.add_f32_tensor(p + "attn_k.weight", {D, NKV * HD}, rvec(rng, D * NKV * HD, s));
		w.add_f32_tensor(p + "attn_v.weight", {D, NKV * HD}, rvec(rng, D * NKV * HD, s));
		w.add_f32_tensor(p + "attn_output.weight", {NH * HD, D}, rvec(rng, NH * HD * D, s));
		w.add_f32_tensor(p + "ffn_gate.weight", {D, DFF}, rvec(rng, D * DFF, s));
		w.add_f32_tensor(p + "ffn_up.weight", {D, DFF}, rvec(rng, D * DFF, s));
		w.add_f32_tensor(p + "ffn_down.weight", {DFF, D}, rvec(rng, DFF * D, s));
	}

	char tmpl[] = "/tmp/cinder_srv_ws6a_XXXXXX";
	int fd = ::mkstemp(tmpl);
	CHECK(fd >= 0, "mkstemp failed");
	::close(fd);
	std::string path = std::string(tmpl) + ".gguf";
	::unlink(tmpl);
	CHECK(w.write(path), "MiniGgufWriter write failed");
	return path;
}

struct HttpRes {
	int         status = 0;
	std::string body;
};

std::string decode_chunked(const std::string &raw)
{
	std::string out;
	size_t pos = 0u;
	while (pos < raw.size()) {
		size_t crlf = raw.find("\r\n", pos);
		if (crlf == std::string::npos)
			break;
		size_t len = std::strtoul(raw.substr(pos, crlf - pos).c_str(), nullptr, 16);
		pos = crlf + 2u;
		if (len == 0u)
			break;
		if (pos + len > raw.size())
			break;
		out.append(raw, pos, len);
		pos += len + 2u;
	}
	return out;
}

HttpRes http_call(uint16_t port, const std::string &method, const std::string &target,
                  const std::string &body = "", const std::string &extra_headers = "")
{
	HttpRes res;
	int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return res;
	sockaddr_in sa{};
	sa.sin_family = AF_INET;
	sa.sin_port   = htons(port);
	::inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
	if (::connect(fd, reinterpret_cast<sockaddr *>(&sa), sizeof(sa)) != 0) {
		::close(fd);
		return res;
	}
	std::ostringstream req;
	req << method << " " << target << " HTTP/1.1\r\n"
	    << "Host: 127.0.0.1:" << port << "\r\n"
	    << extra_headers
	    << "Connection: close\r\n";
	if (!body.empty() || method == "POST") {
		req << "Content-Type: application/json\r\n"
		    << "Content-Length: " << body.size() << "\r\n";
	}
	req << "\r\n" << body;
	const std::string wire = req.str();
	size_t off = 0u;
	while (off < wire.size()) {
		ssize_t n = ::send(fd, wire.data() + off, wire.size() - off, 0);
		if (n <= 0)
			break;
		off += static_cast<size_t>(n);
	}
	std::string raw;
	char buf[4096];
	for (;;) {
		ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		if (n <= 0)
			break;
		raw.append(buf, static_cast<size_t>(n));
	}
	::close(fd);

	size_t hdr_end = raw.find("\r\n\r\n");
	if (hdr_end == std::string::npos)
		return res;
	std::string hdrs = raw.substr(0u, hdr_end);
	size_t sp1 = hdrs.find(' ');
	if (sp1 != std::string::npos)
		res.status = std::atoi(hdrs.c_str() + sp1 + 1u);
	std::string payload = raw.substr(hdr_end + 4u);
	if (hdrs.find("Transfer-Encoding: chunked") != std::string::npos ||
	    hdrs.find("transfer-encoding: chunked") != std::string::npos) {
		res.body = decode_chunked(payload);
	} else {
		res.body = std::move(payload);
	}
	return res;
}

cinder::JsonValue must_json(const std::string &s)
{
	cinder::JsonValue v;
	std::string err;
	CHECK(cinder::json_parse(s, v, &err) == 0, ("invalid JSON: " + err + " body=" + s).c_str());
	return v;
}

void run_suite(const std::string &gguf, cinder::ExecMode mode)
{
	char slot_dir_tmpl[] = "/tmp/cinder_srv_slots_XXXXXX";
	char *slot_dir_p = ::mkdtemp(slot_dir_tmpl);
	CHECK(slot_dir_p != nullptr, "mkdtemp slot dir");
	const std::string slot_dir(slot_dir_p);
	/* Intentionally widen to 0755 so startup must enforce 0700 on pre-existing directories */
	CHECK(::chmod(slot_dir.c_str(), 0755) == 0, "chmod 0755 slot_dir");

	cinder::ServerOptions sopts;
	sopts.host                    = "127.0.0.1";
	sopts.port                    = 0u;
	sopts.model_alias             = "ws6a-test";
	sopts.max_queue               = 32u;
	sopts.slot_save_path          = slot_dir + "/";
	sopts.responses_store_max     = 64u;
	sopts.responses_store_mb      = 8u;
	sopts.responses_store_ttl_sec = 3600u;
	sopts.engine.model_path       = gguf;
	sopts.engine.mode             = mode;
	sopts.engine.context_len      = 256u;
	sopts.engine.max_batch_size   = 4u;
	sopts.engine.temperature      = 0.0f;
	sopts.engine.prefix_cache_slots = 8u;
	sopts.engine.prefix_cache_mb    = 64u;

	cinder::CinderServer srv;
	std::string err;
	CHECK(srv.start(sopts, &err) == 0, ("server start failed: " + err).c_str());
	CHECK(srv.wait_ready(15000u, &err) == 0, ("server wait_ready failed: " + err).c_str());
	{
		struct stat st{};
		CHECK(::lstat(slot_dir.c_str(), &st) == 0 && (st.st_mode & 0777) == 0700,
		      "startup tightens pre-existing --slot-save-path to 0700");
	}
	const uint16_t port = srv.bound_port();

	/* 1. Raw GBNF grammar on /v1/chat/completions, /v1/completions, /v1/responses + conflict */
	{
		auto r = http_call(port, "POST", "/v1/chat/completions",
		                   R"({"model":"ws6a-test","messages":[{"role":"user","content":"hello"}],"max_tokens":8,"temperature":0,"grammar":"root ::= \"ALPHA\" | \"BETA\""})");
		CHECK(r.status == 200, ("chat GBNF status: " + r.body).c_str());
		auto j = must_json(r.body);
		const std::string c = j["choices"].as_array()[0]["message"]["content"].as_string();
		CHECK(c == "ALPHA" || c == "BETA", ("chat GBNF output=" + c).c_str());

		auto rc = http_call(port, "POST", "/v1/completions",
		                    R"({"model":"ws6a-test","prompt":"hello","max_tokens":8,"temperature":0,"grammar":"root ::= \"ALPHA\" | \"BETA\""})");
		CHECK(rc.status == 200, ("completions GBNF status: " + rc.body).c_str());
		const std::string ct = must_json(rc.body)["choices"].as_array()[0]["text"].as_string();
		CHECK(ct == "ALPHA" || ct == "BETA", ("completions GBNF output=" + ct).c_str());

		auto rr = http_call(port, "POST", "/v1/responses",
		                    R"({"model":"ws6a-test","input":"hello","max_output_tokens":8,"temperature":0,"grammar":"root ::= \"ALPHA\" | \"BETA\""})");
		CHECK(rr.status == 200, ("responses GBNF status: " + rr.body).c_str());
		const std::string rt = must_json(rr.body)["output"].as_array()[0]["content"].as_array()[0]["text"].as_string();
		CHECK(rt == "ALPHA" || rt == "BETA", ("responses GBNF output=" + rt).c_str());

		auto rbad = http_call(port, "POST", "/v1/chat/completions",
		                      R"({"model":"ws6a-test","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_object"},"grammar":"root ::= \"ALPHA\""})");
		CHECK(rbad.status == 400, "grammar + response_format must return 400");
	}

	/* 2. Multi-choice n > 1 (non-streaming and SSE streaming) */
	{
		auto r = http_call(port, "POST", "/v1/chat/completions",
		                   R"({"model":"ws6a-test","messages":[{"role":"user","content":"hello world"}],"max_tokens":6,"temperature":0.8,"seed":7,"n":3})");
		CHECK(r.status == 200, ("chat n=3 status: " + r.body).c_str());
		auto j = must_json(r.body);
		CHECK(j["choices"].is_array() && j["choices"].as_array().size() == 3u, "3 choices returned");
		for (size_t i = 0; i < 3u; i++)
			CHECK(j["choices"].as_array()[i]["index"].as_int(-1) == static_cast<int64_t>(i),
			      "choice index matches");
		CHECK(j["usage"]["completion_tokens"].as_int(0) >= 3, "aggregated completion_tokens");

		auto rs = http_call(port, "POST", "/v1/chat/completions",
		                    R"({"model":"ws6a-test","messages":[{"role":"user","content":"hello world"}],"max_tokens":5,"temperature":0.8,"seed":11,"n":2,"stream":true,"stream_options":{"include_usage":true}})");
		CHECK(rs.status == 200, "chat n=2 stream status 200");
		CHECK(rs.body.find("[DONE]") != std::string::npos, "chat n=2 stream ends with [DONE]");
		std::set<int64_t> seen_idx;
		std::istringstream iss(rs.body);
		std::string line;
		while (std::getline(iss, line)) {
			if (line.rfind("data: ", 0u) == 0u && line != "data: [DONE]") {
				cinder::JsonValue ev;
				if (cinder::json_parse(line.substr(6u), ev) == 0 && ev.is_object()) {
					if (const auto *chs = ev.find("choices"); chs && chs->is_array()) {
						for (const auto &ch : chs->as_array()) {
							if (const auto *iv = ch.find("index"); iv && iv->is_int())
								seen_idx.insert(iv->as_int());
						}
					}
				}
			}
		}
		CHECK(seen_idx.count(0) == 1u && seen_idx.count(1) == 1u, "streamed both choice indices 0 and 1");

		auto rc = http_call(port, "POST", "/v1/completions",
		                    R"({"model":"ws6a-test","prompt":"hello","max_tokens":4,"temperature":0.8,"seed":5,"n":2})");
		CHECK(rc.status == 200 && must_json(rc.body)["choices"].as_array().size() == 2u,
		      "completions n=2 returns 2 choices");

		CHECK(http_call(port, "POST", "/v1/chat/completions",
		                R"({"model":"ws6a-test","messages":[{"role":"user","content":"hi"}],"n":0})")
		              .status == 400,
		      "n=0 rejected with 400");
		CHECK(http_call(port, "POST", "/v1/chat/completions",
		                R"({"model":"ws6a-test","messages":[{"role":"user","content":"hi"}],"n":17})")
		              .status == 400,
		      "n=17 rejected with 400");
	}

	/* 3. OpenAI prediction (Predicted Outputs) */
	{
		auto base = http_call(port, "POST", "/v1/chat/completions",
		                      R"({"model":"ws6a-test","messages":[{"role":"user","content":"A B C D E F"}],"max_tokens":12,"temperature":0})");
		CHECK(base.status == 200, "prediction baseline 200");
		const std::string base_text = must_json(base.body)["choices"].as_array()[0]["message"]["content"].as_string();

		cinder::JsonValue pred_body = cinder::JsonValue::make_object();
		pred_body["model"]       = "ws6a-test";
		pred_body["max_tokens"]  = 12;
		pred_body["temperature"] = 0;
		cinder::JsonValue msgs = cinder::JsonValue::make_array();
		cinder::JsonValue um = cinder::JsonValue::make_object();
		um["role"]    = "user";
		um["content"] = "A B C D E F";
		msgs.push_back(std::move(um));
		pred_body["messages"] = std::move(msgs);
		cinder::JsonValue pred = cinder::JsonValue::make_object();
		pred["type"]    = "content";
		pred["content"] = base_text;
		pred_body["prediction"] = std::move(pred);

		auto pr = http_call(port, "POST", "/v1/chat/completions", cinder::json_stringify(pred_body));
		CHECK(pr.status == 200, ("prediction status: " + pr.body).c_str());
		auto pj = must_json(pr.body);
		CHECK(pj["choices"].as_array()[0]["message"]["content"].as_string() == base_text,
		      "prediction output matches baseline exactly");
		CHECK(pj["usage"].find("completion_tokens_details") != nullptr,
		      "prediction includes completion_tokens_details");
		CHECK(pj["usage"]["completion_tokens_details"]["accepted_prediction_tokens"].as_int(0) > 0,
		      "exact prediction reports accepted_prediction_tokens > 0");

		CHECK(http_call(port, "POST", "/v1/chat/completions",
		                R"({"model":"ws6a-test","messages":[{"role":"user","content":"hi"}],"prediction":{"type":"bad","content":"x"}})")
		              .status == 400,
		      "invalid prediction.type rejected with 400");
	}

	/* 4. prompt_cache_key prefix isolation over HTTP */
	{
		const std::string long_p = "hello world A B C D E F A B C D E F hello world A B C D E F";
		auto pck_req = [&](const std::string &key, const std::string &tail) {
			return http_call(port, "POST", "/v1/completions",
			                 std::string(R"({"model":"ws6a-test","prompt":")") + long_p + tail +
			                         R"(","max_tokens":3,"temperature":0,"prompt_cache_key":")" +
			                         key + R"("})");
		};
		auto r1 = pck_req("key-one", " A");
		CHECK(r1.status == 200, "pck turn 1");
		auto r2 = pck_req("key-one", " B");
		CHECK(r2.status == 200, "pck turn 2");
		auto j2 = must_json(r2.body);
		CHECK(j2["usage"].find("prompt_tokens_details") != nullptr &&
		              j2["usage"]["prompt_tokens_details"]["cached_tokens"].as_int(0) > 0,
		      "same prompt_cache_key hits prefix cache");

		auto r3 = pck_req("key-two", " B");
		CHECK(r3.status == 200, "pck different key");
		auto j3 = must_json(r3.body);
		const int64_t c3 =
			(j3["usage"].find("prompt_tokens_details") != nullptr)
				? j3["usage"]["prompt_tokens_details"]["cached_tokens"].as_int(0)
				: 0;
		CHECK(c3 == 0, "different prompt_cache_key must not cross-hit");
	}

	/* 5. Snapshot-backed /slots + id_slot */
	{
		auto sl0 = http_call(port, "GET", "/slots");
		CHECK(sl0.status == 200 && must_json(sl0.body).as_array().size() == 4u,
		      "GET /slots returns 4 batch slots");

		auto run1 = http_call(port, "POST", "/v1/completions",
		                      R"({"model":"ws6a-test","prompt":"A B C D E F A B C D E F A B C D","max_tokens":4,"temperature":0,"id_slot":1})");
		CHECK(run1.status == 200, "id_slot=1 completion");

		auto sv = http_call(port, "POST", "/slots/1?action=save", R"({"filename":"turn1.cpx"})");
		CHECK(sv.status == 200 && must_json(sv.body)["n_saved"].as_int(0) > 0,
		      ("slot save: " + sv.body).c_str());

		struct stat st{};
		const std::string saved_file = slot_dir + "/turn1.cpx";
		CHECK(::stat(saved_file.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600,
		      "saved slot file exists with 0600 permissions");

		/* Path traversal rejected */
		CHECK(http_call(port, "POST", "/slots/1?action=save", R"({"filename":"../evil.cpx"})")
		              .status == 400,
		      "path traversal filename rejected with 400");

		auto er = http_call(port, "POST", "/slots/1?action=erase");
		CHECK(er.status == 200 && must_json(er.body)["n_erased"].as_int(0) > 0, "slot erase 200");

		auto rs = http_call(port, "POST", "/slots/2?action=restore", R"({"filename":"turn1.cpx"})");
		CHECK(rs.status == 200 && must_json(rs.body)["n_restored"].as_int(0) > 0,
		      ("slot restore: " + rs.body).c_str());
		::unlink(saved_file.c_str());
	}

	/* 6. Stateful /v1/responses (store default true, previous_response_id, GET/DELETE/input_items) */
	{
		auto r1 = http_call(port, "POST", "/v1/responses",
		                    R"({"model":"ws6a-test","instructions":"sys prompt","input":"hello world","max_output_tokens":4,"temperature":0})");
		CHECK(r1.status == 200, ("responses turn 1: " + r1.body).c_str());
		auto j1 = must_json(r1.body);
		const std::string id1 = j1["id"].as_string();
		CHECK(id1.rfind("resp_", 0u) == 0u && j1["store"].as_bool(false), "stored by default");
		const int64_t in1 = j1["usage"]["input_tokens"].as_int(0);

		/* GET /v1/responses/{id} */
		auto g1 = http_call(port, "GET", "/v1/responses/" + id1);
		CHECK(g1.status == 200 && must_json(g1.body)["id"].as_string() == id1,
		      "GET /v1/responses/{id} returns stored response");

		/* GET /v1/responses/{id}/input_items + strict param validation */
		auto ii = http_call(port, "GET", "/v1/responses/" + id1 + "/input_items?limit=10&order=asc");
		CHECK(ii.status == 200 && must_json(ii.body)["data"].as_array().size() == 1u,
		      ("GET input_items: " + ii.body).c_str());
		CHECK(http_call(port, "GET", "/v1/responses/" + id1 + "/input_items?limit=").status == 400,
		      "empty limit rejected with 400");
		CHECK(http_call(port, "GET", "/v1/responses/" + id1 + "/input_items?limit=+1").status == 400,
		      "signed limit rejected with 400");
		CHECK(http_call(port, "GET", "/v1/responses/" + id1 + "/input_items?order=").status == 400,
		      "empty order rejected with 400");

		/* Multi-item input_items cursor pagination (after / before) */
		auto rm = http_call(
			port, "POST", "/v1/responses",
			R"({"model":"ws6a-test","input":[{"role":"user","content":"m1"},{"role":"user","content":"m2"},{"role":"user","content":"m3"}],"max_output_tokens":3,"temperature":0})");
		CHECK(rm.status == 200, ("multi-item responses: " + rm.body).c_str());
		const std::string idm = must_json(rm.body)["id"].as_string();
		auto p1 = http_call(port, "GET", "/v1/responses/" + idm + "/input_items?limit=1&order=asc");
		CHECK(p1.status == 200, "page 1 200");
		auto jp1 = must_json(p1.body);
		CHECK(jp1["has_more"].as_bool(false) && jp1["data"].as_array().size() == 1u,
		      "page 1 has_more=true len=1");
		const std::string cursor1 = jp1["last_id"].as_string();
		auto p2 = http_call(port, "GET",
		                    "/v1/responses/" + idm + "/input_items?limit=1&order=asc&after=" + cursor1);
		CHECK(p2.status == 200, ("page 2 200: " + p2.body).c_str());
		auto jp2 = must_json(p2.body);
		const std::string cursor2 = jp2["last_id"].as_string();
		CHECK(jp2["has_more"].as_bool(false) && jp2["data"].as_array().size() == 1u &&
		              cursor2 != cursor1,
		      "page 2 advances past after cursor");
		auto p3 = http_call(port, "GET",
		                    "/v1/responses/" + idm + "/input_items?limit=5&order=asc&after=" + cursor2);
		CHECK(p3.status == 200 && !must_json(p3.body)["has_more"].as_bool(true) &&
		              must_json(p3.body)["data"].as_array().size() == 1u,
		      "page 3 terminates with has_more=false");
		auto pb = http_call(port, "GET",
		                    "/v1/responses/" + idm + "/input_items?limit=5&order=asc&before=" + cursor2);
		CHECK(pb.status == 200 && must_json(pb.body)["data"].as_array().size() == 1u &&
		              must_json(pb.body)["first_id"].as_string() == cursor1,
		      "before cursor slices preceding items");
		CHECK(http_call(port, "GET", "/v1/responses/" + idm + "/input_items?after=bad_id").status == 400,
		      "unknown after cursor rejected with 400");

		/* Active Scope headers with n > 1 must be rejected with 400 (not silently dropped) */
		CHECK(http_call(port, "POST", "/v1/chat/completions",
		                R"({"model":"ws6a-test","messages":[{"role":"user","content":"hi"}],"n":2,"max_tokens":3})",
		                "X-Scope-Trace: 1\r\n")
			      .status == 400,
		      "chat n>1 with X-Scope-Trace returns 400");
		CHECK(http_call(port, "POST", "/v1/completions",
		                R"({"model":"ws6a-test","prompt":"hi","n":2,"max_tokens":3})",
		                "X-Scope-Trace: 1\r\n")
			      .status == 400,
		      "completions n>1 with X-Scope-Trace returns 400");

		/* Streaming POST /v1/responses persists before response.completed */
		auto rs_sse = http_call(
			port, "POST", "/v1/responses",
			R"({"model":"ws6a-test","input":"stream persist","stream":true,"max_output_tokens":8,"temperature":0,"grammar":"root ::= \"ALPHA\""})");
		CHECK(rs_sse.status == 200 && rs_sse.body.find("event: response.completed") != std::string::npos,
		      "streaming /v1/responses emits response.completed");
		const size_t id_pos = rs_sse.body.find("\"resp_");
		CHECK(id_pos != std::string::npos, "streaming /v1/responses contains resp_ id");
		if (id_pos != std::string::npos) {
			const size_t id_end = rs_sse.body.find('"', id_pos + 1u);
			const std::string stream_id = rs_sse.body.substr(id_pos + 1u, id_end - id_pos - 1u);
			CHECK(http_call(port, "GET", "/v1/responses/" + stream_id).status == 200,
			      "GET immediately after streaming response.completed returns 200");
		}

		/* Turn 2 with previous_response_id */
		auto r2 = http_call(port, "POST", "/v1/responses",
		                    std::string(R"({"model":"ws6a-test","previous_response_id":")") + id1 +
		                            R"(","input":"A B C","max_output_tokens":4,"temperature":0})");
		CHECK(r2.status == 200, ("responses turn 2: " + r2.body).c_str());
		auto j2 = must_json(r2.body);
		CHECK(j2["previous_response_id"].as_string() == id1, "echoes previous_response_id");
		CHECK(j2["usage"]["input_tokens"].as_int(0) > in1,
		      "chained turn 2 carries prior conversation tokens");

		/* store: false skips persistence */
		auto rns = http_call(port, "POST", "/v1/responses",
		                     R"({"model":"ws6a-test","input":"hello","store":false,"max_output_tokens":3,"temperature":0})");
		CHECK(rns.status == 200, "store:false 200");
		auto jns = must_json(rns.body);
		CHECK(jns["store"].as_bool(true) == false, "store:false echoed");
		CHECK(http_call(port, "GET", "/v1/responses/" + jns["id"].as_string()).status == 404,
		      "store:false response is not retrievable");

		/* DELETE /v1/responses/{id} */
		auto d1 = http_call(port, "DELETE", "/v1/responses/" + id1);
		auto jd1 = must_json(d1.body);
		CHECK(d1.status == 200 && jd1["deleted"].as_bool(false) &&
		              jd1["object"].as_string() == "response.deleted",
		      "DELETE returns object:response.deleted and deleted:true");
		auto g_after = http_call(port, "GET", "/v1/responses/" + id1);
		CHECK(g_after.status == 404 &&
		              must_json(g_after.body)["error"]["code"].as_string() == "response_not_found",
		      "GET after DELETE returns 404 response_not_found");
		auto prev_after = http_call(port, "POST", "/v1/responses",
		                            std::string(R"({"model":"ws6a-test","previous_response_id":")") + id1 +
		                                    R"(","input":"hi"})");
		CHECK(prev_after.status == 404 &&
		              must_json(prev_after.body)["error"]["code"].as_string() == "response_not_found",
		      "previous_response_id after DELETE returns 404 response_not_found");
	}

	srv.stop();

	/* Verify trailing-slash symlink is rejected at startup */
	{
		const std::string sym_path = slot_dir + "_link";
		::unlink(sym_path.c_str());
		CHECK(::symlink(slot_dir.c_str(), sym_path.c_str()) == 0, "create symlink for slot_dir");
		cinder::ServerOptions sym_opts = sopts;
		sym_opts.slot_save_path = sym_path + "/";
		cinder::CinderServer srv_sym;
		std::string sym_err;
		CHECK(srv_sym.start(sym_opts, &sym_err) == -ELOOP,
		      ("trailing-slash symlink --slot-save-path must fail with -ELOOP: " + sym_err).c_str());
		::unlink(sym_path.c_str());
	}
	::rmdir(slot_dir.c_str());

	/* Verify 501 when --slot-save-path is not configured */
	{
		sopts.slot_save_path.clear();
		cinder::CinderServer srv2;
		CHECK(srv2.start(sopts, &err) == 0 && srv2.wait_ready(15000u, &err) == 0, "srv2 ready");
		auto sv = http_call(srv2.bound_port(), "POST", "/slots/0?action=save",
		                    R"({"filename":"x.cpx"})");
		CHECK(sv.status == 501, "slot save without --slot-save-path returns 501");
		srv2.stop();
	}
}

} /* namespace */

int main(int argc, char **argv)
{
	bool cpu_only = false;
	for (int i = 1; i < argc; i++) {
		if (std::strcmp(argv[i], "--cpu-only") == 0)
			cpu_only = true;
	}

	const std::string gguf = write_ws6a_test_gguf();
	run_suite(gguf, cinder::ExecMode::SingleCpu);
	if (!cpu_only)
		run_suite(gguf, cinder::ExecMode::SingleMetal);
	::unlink(gguf.c_str());

	if (g_failures != 0) {
		std::fprintf(stderr, "FAIL: test_engine_server_ws6a (%d failures)\n", g_failures);
		return 1;
	}
	std::printf("PASS: test_engine_server_ws6a (%s)\n", cpu_only ? "CPU" : "CPU + Metal");
	return 0;
}
