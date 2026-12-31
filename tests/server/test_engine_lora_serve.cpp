/*
 * Cinder: tests/test_engine_lora_serve.cpp
 *
 * End-to-end integration test for WS-2D PR 3:
 *   1. DualGpuEngine multi-adapter registry, concurrent mixed-adapter sub-batching,
 *      PrefixCache & CoW KV isolation across adapters, and active-slot drain on unload.
 *   2. CinderServer HTTP /v1/loras management (GET/POST/DELETE), /v1/models named
 *      adapter advertising, and per-request selection via model "<alias>:<adapter>",
 *      "lora", "adapters", and explicit base-only ("lora": null) across OpenAI
 *      /v1/chat/completions, /v1/completions, Anthropic /v1/messages, and /v1/responses.
 */

#include "base/json.h"
#include "formats/lora.h"
#include "runtime/scheduler/scheduler.h"
#include "server/server.h"

#include <arpa/inet.h>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <netinet/in.h>
#include <random>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace
{

using namespace cinder;

int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));     \
			g_fails++;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

struct TempDir {
	fs::path path;
	explicit TempDir(const char *tag)
	{
		static uint64_t seq = 0u;
		path = fs::temp_directory_path() /
		       ("cinder_lora_serve_" + std::string(tag) + "_" +
		        std::to_string(static_cast<unsigned long>(::getpid())) + "_" +
		        std::to_string(++seq));
		fs::create_directories(path);
	}
	~TempDir()
	{
		std::error_code ec;
		fs::remove_all(path, ec);
	}
};

struct SfTensor {
	std::string name;
	std::string dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> bytes;
};

void write_text(const fs::path &p, const std::string &s)
{
	std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
	ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void add_f32(std::vector<SfTensor> &v, const std::string &name, const std::vector<uint64_t> &shape,
             const std::vector<float> &vals)
{
	SfTensor t{name, "F32", shape, std::vector<uint8_t>(vals.size() * 4u)};
	std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
	v.push_back(std::move(t));
}

std::vector<float> transpose_2d(const std::vector<float> &src, uint32_t rows, uint32_t cols)
{
	std::vector<float> dst(static_cast<size_t>(rows) * cols);
	for (uint32_t r = 0u; r < rows; r++) {
		for (uint32_t c = 0u; c < cols; c++)
			dst[static_cast<size_t>(c) * rows + r] =
				src[static_cast<size_t>(r) * cols + c];
	}
	return dst;
}

void write_safetensors(const fs::path &p, const std::vector<SfTensor> &ts)
{
	JsonValue hdr = JsonValue::make_object();
	size_t off = 0u;
	for (const auto &t : ts) {
		JsonValue e = JsonValue::make_object();
		e["dtype"] = t.dtype;
		JsonValue sh = JsonValue::make_array();
		for (uint64_t d : t.shape)
			sh.push_back(static_cast<int64_t>(d));
		e["shape"] = std::move(sh);
		JsonValue offs = JsonValue::make_array();
		offs.push_back(static_cast<int64_t>(off));
		offs.push_back(static_cast<int64_t>(off + t.bytes.size()));
		e["data_offsets"] = std::move(offs);
		hdr[t.name] = std::move(e);
		off += t.bytes.size();
	}
	std::string hs = json_stringify(hdr);
	while ((hs.size() % 8u) != 0u)
		hs.push_back(' ');
	std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
	const uint64_t hlen = hs.size();
	ofs.write(reinterpret_cast<const char *>(&hlen), 8);
	ofs.write(hs.data(), static_cast<std::streamsize>(hs.size()));
	for (const auto &t : ts) {
		ofs.write(reinterpret_cast<const char *>(t.bytes.data()),
		          static_cast<std::streamsize>(t.bytes.size()));
	}
}

std::string gpt2_spell(std::string_view s)
{
	auto printable = [](uint32_t x) {
		return (x >= 33u && x <= 126u) || (x >= 161u && x <= 172u) || x >= 174u;
	};
	std::string out;
	for (unsigned char b : s) {
		uint32_t cp = b;
		if (!printable(b)) {
			uint32_t n = 0u;
			for (uint32_t x = 0u; x < b; x++)
				n += printable(x) ? 0u : 1u;
			cp = 256u + n;
		}
		if (cp < 0x80u) {
			out.push_back(static_cast<char>(cp));
		} else {
			out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
			out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
		}
	}
	return out;
}

void write_ascii_tokenizer(const fs::path &dir, uint32_t &out_vocab_size)
{
	std::vector<std::string> pieces;
	for (int c = 0x20; c < 0x7F; c++)
		pieces.emplace_back(1, static_cast<char>(c));
	pieces.emplace_back("\n");

	JsonValue vocab = JsonValue::make_object();
	for (size_t i = 0u; i < pieces.size(); i++)
		vocab[gpt2_spell(pieces[i])] = static_cast<int64_t>(i);
	JsonValue added = JsonValue::make_array();
	int64_t id = static_cast<int64_t>(pieces.size());
	for (const char *tok : {"<|im_start|>", "<|im_end|>", "<think>", "</think>"}) {
		JsonValue a = JsonValue::make_object();
		a["id"] = id++;
		a["content"] = tok;
		a["special"] = true;
		added.push_back(std::move(a));
	}
	out_vocab_size = static_cast<uint32_t>(id);

	JsonValue model = JsonValue::make_object();
	model["type"] = "BPE";
	model["vocab"] = std::move(vocab);
	model["merges"] = JsonValue::make_array();
	JsonValue tj = JsonValue::make_object();
	tj["version"] = "1.0";
	tj["added_tokens"] = std::move(added);
	tj["model"] = std::move(model);
	write_text(dir / "tokenizer.json", json_stringify(tj));
}

struct SynthFixture {
	TempDir base_dir{"base"};
	TempDir lora_a_dir{"lora_a"};
	TempDir lora_b_dir{"lora_b"};
	uint32_t V = 0u;
	uint32_t D = 64u;
	uint32_t FF = 64u;
	uint32_t NH = 4u;
	uint32_t NKV = 2u;
	uint32_t HD = 16u;

	SynthFixture()
	{
		write_ascii_tokenizer(base_dir.path, V);
		JsonValue cfg = JsonValue::make_object();
		cfg["model_type"] = "qwen3";
		cfg["vocab_size"] = static_cast<int64_t>(V);
		cfg["num_hidden_layers"] = 2;
		cfg["hidden_size"] = static_cast<int64_t>(D);
		cfg["intermediate_size"] = static_cast<int64_t>(FF);
		cfg["num_attention_heads"] = static_cast<int64_t>(NH);
		cfg["num_key_value_heads"] = static_cast<int64_t>(NKV);
		cfg["head_dim"] = static_cast<int64_t>(HD);
		cfg["rms_norm_eps"] = 1e-6;
		cfg["rope_theta"] = 10000.0;
		cfg["tie_word_embeddings"] = false;
		write_text(base_dir.path / "config.json", json_stringify(cfg));

		std::mt19937 rng(20261214u);
		std::normal_distribution<float> dist(0.0f, 0.08f);
		auto rvec = [&](size_t n, float scale = 1.0f) {
			std::vector<float> v(n);
			for (float &x : v)
				x = dist(rng) * scale;
			return v;
		};

		std::vector<SfTensor> bts;
		add_f32(bts, "model.embed_tokens.weight", {V, D}, rvec(V * D));
		add_f32(bts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f));
		auto lm_w = rvec(V * D);
		/* Keep special tokens (EOS / im_end) inactive so synthetic greedy runs never stop early. */
		for (uint32_t row = V - 4u; row < V; row++)
			std::fill(lm_w.begin() + row * D, lm_w.begin() + (row + 1u) * D, 0.0f);
		add_f32(bts, "lm_head.weight", {V, D}, lm_w);
		for (uint32_t l = 0u; l < 2u; l++) {
			const std::string lp = "model.layers." + std::to_string(l) + ".";
			add_f32(bts, lp + "input_layernorm.weight", {D},
			        std::vector<float>(D, 1.0f));
			add_f32(bts, lp + "post_attention_layernorm.weight", {D},
			        std::vector<float>(D, 1.0f));
			add_f32(bts, lp + "self_attn.q_norm.weight", {HD},
			        std::vector<float>(HD, 1.0f));
			add_f32(bts, lp + "self_attn.k_norm.weight", {HD},
			        std::vector<float>(HD, 1.0f));
			add_f32(bts, lp + "self_attn.q_proj.weight", {NH * HD, D},
			        rvec(NH * HD * D));
			add_f32(bts, lp + "self_attn.k_proj.weight", {NKV * HD, D},
			        rvec(NKV * HD * D));
			add_f32(bts, lp + "self_attn.v_proj.weight", {NKV * HD, D},
			        rvec(NKV * HD * D));
			add_f32(bts, lp + "self_attn.o_proj.weight", {D, NH * HD},
			        rvec(D * NH * HD));
			add_f32(bts, lp + "mlp.gate_proj.weight", {FF, D}, rvec(FF * D));
			add_f32(bts, lp + "mlp.up_proj.weight", {FF, D}, rvec(FF * D));
			add_f32(bts, lp + "mlp.down_proj.weight", {D, FF}, rvec(D * FF));
		}
		write_safetensors(base_dir.path / "model.safetensors", bts);

		/* Adapter A (HF PEFT): strong deterministic perturbations on q_proj + lm_head */
		write_text(lora_a_dir.path / "adapter_config.json",
		           R"({"peft_type":"LORA","r":4,"lora_alpha":16})");
		{
			std::vector<SfTensor> ats;
			add_f32(ats, "model.layers.0.self_attn.q_proj.lora_A.weight", {4, D},
			        rvec(4u * D, 3.0f));
			add_f32(ats, "model.layers.0.self_attn.q_proj.lora_B.weight", {NH * HD, 4},
			        rvec(NH * HD * 4u, 3.0f));
			auto lb_a = rvec(V * 4u, 4.0f);
			for (uint32_t row = V - 4u; row < V; row++)
				std::fill(lb_a.begin() + row * 4u, lb_a.begin() + (row + 1u) * 4u,
				          0.0f);
			add_f32(ats, "lm_head.lora_A.weight", {4, D}, rvec(4u * D, 4.0f));
			add_f32(ats, "lm_head.lora_B.weight", {V, 4}, lb_a);
			write_safetensors(lora_a_dir.path / "adapter_model.safetensors", ats);
		}

		/* Adapter B (MLX-LM): distinct strong perturbations on gate_proj + lm_head */
		write_text(lora_b_dir.path / "adapter_config.json",
		           R"({"lora_parameters":{"rank":4,"scale":3.0}})");
		{
			auto Ag = rvec(4u * D, 3.0f);
			auto Bg = rvec(FF * 4u, 3.0f);
			auto Al = rvec(4u * D, 4.0f);
			auto Bl = rvec(V * 4u, 4.0f);
			for (uint32_t row = V - 4u; row < V; row++)
				std::fill(Bl.begin() + row * 4u, Bl.begin() + (row + 1u) * 4u,
				          0.0f);
			std::vector<SfTensor> bts2;
			add_f32(bts2, "model.layers.1.mlp.gate_proj.lora_a", {D, 4},
			        transpose_2d(Ag, 4u, D));
			add_f32(bts2, "model.layers.1.mlp.gate_proj.lora_b", {4, FF},
			        transpose_2d(Bg, FF, 4u));
			add_f32(bts2, "lm_head.lora_a", {D, 4}, transpose_2d(Al, 4u, D));
			add_f32(bts2, "lm_head.lora_b", {4, V}, transpose_2d(Bl, V, 4u));
			write_safetensors(lora_b_dir.path / "adapters.safetensors", bts2);
		}
	}
};

struct HttpResp {
	int status = 0;
	std::string headers;
	std::string body;
};

HttpResp http_call(uint16_t port, const std::string &method, const std::string &path,
                   const std::string &body = "",
                   const std::vector<std::pair<std::string, std::string>> &extra_headers = {})
{
	HttpResp out;
	int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return out;
	struct sockaddr_in addr = {};
	addr.sin_family = AF_INET;
	addr.sin_port = htons(port);
	::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
	if (::connect(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0) {
		::close(fd);
		return out;
	}
	std::ostringstream req;
	req << method << " " << path << " HTTP/1.1\r\n"
	    << "Host: 127.0.0.1:" << port << "\r\n"
	    << "Connection: close\r\n";
	for (const auto &kv : extra_headers)
		req << kv.first << ": " << kv.second << "\r\n";
	if (!body.empty()) {
		req << "Content-Type: application/json\r\n"
		    << "Content-Length: " << body.size() << "\r\n";
	}
	req << "\r\n" << body;
	const std::string raw = req.str();
	size_t sent = 0u;
	while (sent < raw.size()) {
		ssize_t n = ::send(fd, raw.data() + sent, raw.size() - sent, 0);
		if (n <= 0)
			break;
		sent += static_cast<size_t>(n);
	}
	std::string resp;
	char buf[4096];
	for (;;) {
		ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		if (n <= 0)
			break;
		resp.append(buf, static_cast<size_t>(n));
	}
	::close(fd);
	const size_t sep = resp.find("\r\n\r\n");
	if (sep == std::string::npos)
		return out;
	const size_t sp1 = resp.find(' ');
	if (sp1 != std::string::npos && sp1 + 4u <= sep)
		out.status = std::atoi(resp.c_str() + sp1 + 1u);
	out.headers = resp.substr(0u, sep);
	out.body = resp.substr(sep + 4u);
	return out;
}

void test_engine_subbatching_and_kv_isolation(const SynthFixture &fx)
{
	EngineOptions opts;
	opts.mode = ExecMode::SingleCpu;
	opts.model_path = fx.base_dir.path.string();
	opts.context_len = 128u;
	opts.max_batch_size = 4u;
	opts.prefix_cache_slots = 8u;
	opts.temperature = 0.0f;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, err.c_str());

	CHECK(eng.load_lora("a", fx.lora_a_dir.path.string(), 1.0f, false, &err) == 0, err.c_str());
	CHECK(eng.load_lora("b", fx.lora_b_dir.path.string(), 1.0f, false, &err) == 0, err.c_str());
	CHECK(eng.load_lora("a", fx.lora_a_dir.path.string(), 1.0f, false, &err) == -EEXIST,
	      "duplicate adapter name must fail with -EEXIST");
	CHECK(eng.list_loras().size() == 2u, "2 adapters registered");

	/* Prompt > kKvBlockSize (16) so both CoW KV blocks and PrefixCache are exercised. */
	std::vector<int32_t> prompt(24u);
	for (uint32_t i = 0u; i < 24u; i++)
		prompt[i] = static_cast<int32_t>((i * 7u + 3u) % 64u);

	auto run_solo = [&](const std::vector<LoraRequestItem> &loras, bool explicit_flag,
	                    RunStats &st) -> std::vector<int32_t> {
		GenerateRequest req;
		req.prompt_ids = prompt;
		req.max_tokens = 8u;
		req.temperature = 0.0f;
		req.loras = loras;
		req.has_explicit_loras = explicit_flag;
		std::vector<int32_t> toks;
		int rc = eng.generate(
			req, st, [&](int32_t id, const std::string &) { toks.push_back(id); },
			&err);
		if (rc != 0)
			g_fails++;
		return toks;
	};

	RunStats st_base, st_a, st_b, st_ab;
	const auto ref_base = run_solo({}, true, st_base);
	const auto ref_a = run_solo({{"a", 1.0f, false}}, true, st_a);
	const auto ref_b = run_solo({{"b", 1.0f, false}}, true, st_b);
	const auto ref_ab = run_solo({{"a", 0.8f, true}, {"b", 1.2f, true}}, true, st_ab);
	CHECK(ref_base.size() == 8u && ref_a.size() == 8u && ref_b.size() == 8u &&
	              ref_ab.size() == 8u,
	      "all 4 solo generations produced 8 tokens");
	CHECK(ref_base != ref_a && ref_base != ref_b && ref_a != ref_b,
	      "distinct adapters must produce distinct greedy token sequences");

	/* Second solo run with adapter "a" MUST hit prefix cache / CoW KV blocks from first run */
	RunStats st_a2;
	const auto ref_a2 = run_solo({{"a", 1.0f, false}}, true, st_a2);
	CHECK(ref_a2 == ref_a, "second adapter 'a' run must match first bit-for-bit");
	CHECK(st_a2.cached_prompt_tokens > 0u,
	      "same-adapter repeated prompt must hit prefix cache / CoW KV");

	/*
	 * Concurrent mixed-adapter batching: submit Base, A, B, and Stacked(A:0.8+B:1.2)
	 * simultaneously on the exact same 24-token prompt and verify every slot matches its
	 * solo reference bit-for-bit (sub-batching + CoW KV isolation).
	 */
	eng.clear_prefix_cache();
	std::vector<int32_t> out_toks[4];
	int out_rc[4] = {-99, -99, -99, -99};
	bool out_done[4] = {false, false, false, false};

	const std::vector<LoraRequestItem> req_loras[4] = {
		{},
		{{"a", 1.0f, false}},
		{{"b", 1.0f, false}},
		{{"a", 0.8f, true}, {"b", 1.2f, true}},
	};
	for (int i = 0; i < 4; i++) {
		BatchSubmitItem item;
		item.req.prompt_ids = prompt;
		item.req.max_tokens = 8u;
		item.req.temperature = 0.0f;
		item.req.has_explicit_loras = true;
		item.req.loras = req_loras[i];
		item.on_token = [&, i](int32_t id, const std::string &) {
			out_toks[i].push_back(id);
		};
		item.on_done = [&, i](int rc, const RunStats &, const std::string &) {
			out_rc[i] = rc;
			out_done[i] = true;
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0, "submit mixed batch item");
	}
	int guard = 0;
	while (eng.step_batch(&err) && ++guard < 256) {}
	for (int i = 0; i < 4; i++)
		CHECK(out_done[i] && out_rc[i] == 0, "mixed batch slot completed cleanly");
	CHECK(out_toks[0] == ref_base, "concurrent slot 0 (base) matches solo reference");
	CHECK(out_toks[1] == ref_a, "concurrent slot 1 (adapter a) matches solo reference");
	CHECK(out_toks[2] == ref_b, "concurrent slot 2 (adapter b) matches solo reference");
	CHECK(out_toks[3] == ref_ab, "concurrent slot 3 (stacked a+b) matches solo reference");

	/* Active-slot drain on unload_lora("a"): submit slot using "a", call unload_lora("a"),
	 * verify new requests for "a" fail with -ENOENT, in-flight slot finishes, then "a" disappears. */
	{
		std::vector<int32_t> drain_toks;
		int drain_rc = -99;
		BatchSubmitItem item;
		item.req.prompt_ids = prompt;
		item.req.max_tokens = 6u;
		item.req.temperature = 0.0f;
		item.req.has_explicit_loras = true;
		item.req.loras = {{"a", 1.0f, false}};
		item.on_token = [&](int32_t id, const std::string &) { drain_toks.push_back(id); };
		item.on_done = [&](int rc, const RunStats &, const std::string &) {
			drain_rc = rc;
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0, "submit drain item");
		CHECK(eng.unload_lora("a", &err) == 0, "unload draining adapter succeeds");

		/* While draining, a new request targeting "a" must fail with -ENOENT */
		BatchSubmitItem reject_item;
		reject_item.req.prompt_ids = prompt;
		reject_item.req.max_tokens = 2u;
		reject_item.req.has_explicit_loras = true;
		reject_item.req.loras = {{"a", 1.0f, false}};
		CHECK(eng.submit_batch_request(std::move(reject_item)) == -ENOENT,
		      "draining adapter must reject new requests with -ENOENT");

		while (eng.step_batch(&err)) {}
		CHECK(drain_rc == 0 && drain_toks.size() == 6u,
		      "in-flight slot completes cleanly during unload drain");
		for (size_t k = 0u; k < 6u; k++)
			CHECK(drain_toks[k] == ref_a[k], "drained slot tokens match adapter a");
		CHECK(eng.list_loras().size() == 1u && eng.list_loras()[0].name == "b",
		      "adapter a removed after drain");
	}

	eng.shutdown();
	std::printf("[PASS] engine_subbatching_and_kv_isolation\n");
}

void test_server_http_lora_api_and_selection(const SynthFixture &fx)
{
	ServerOptions sopts;
	sopts.host = "127.0.0.1";
	sopts.port = 0u;
	sopts.model_alias = "test-model";
	sopts.engine.mode = ExecMode::SingleCpu;
	sopts.engine.model_path = fx.base_dir.path.string();
	sopts.engine.context_len = 128u;
	sopts.engine.max_batch_size = 4u;
	sopts.engine.prefix_cache_slots = 4u;
	sopts.engine.temperature = 0.0f;
	sopts.engine.loras.push_back(LoraSpec{"a", fx.lora_a_dir.path.string(), 1.0f, false});

	CinderServer srv;
	std::string err;
	CHECK(srv.start(sopts, &err) == 0, err.c_str());
	CHECK(srv.wait_ready(15000u, &err) == 0, err.c_str());
	const uint16_t port = srv.bound_port();

	/* 1. GET /v1/models lists test-model and test-model:a */
	{
		const HttpResp r = http_call(port, "GET", "/v1/models");
		CHECK(r.status == 200, "GET /v1/models returns 200");
		CHECK(r.body.find("\"test-model\"") != std::string::npos &&
		              r.body.find("\"test-model:a\"") != std::string::npos,
		      "/v1/models advertises base model and named startup adapter");
	}

	/* 2. GET /v1/loras lists startup adapter 'a' */
	{
		const HttpResp r = http_call(port, "GET", "/v1/loras");
		CHECK(r.status == 200, "GET /v1/loras returns 200");
		JsonValue j;
		CHECK(json_parse(r.body, j) == 0 && j.find("data") &&
		              j["data"].as_array().size() == 1u &&
		              j["data"].as_array()[0]["name"].as_string() == "a",
		      "GET /v1/loras contains adapter 'a'");
	}

	/* 3. POST /v1/loras hot-loads adapter 'b' and rejects duplicate with 409 */
	{
		JsonValue req = JsonValue::make_object();
		req["name"] = "b";
		req["path"] = fx.lora_b_dir.path.string();
		req["scale"] = 1.0;
		req["default_active"] = false;
		const std::string payload = json_stringify(req);
		const HttpResp r = http_call(port, "POST", "/v1/loras", payload);
		CHECK(r.status == 200, "POST /v1/loras loads adapter 'b'");
		CHECK(r.body.find("\"mlx_lm\"") != std::string::npos,
		      "loaded adapter 'b' reports format mlx_lm");

		const HttpResp r_dup = http_call(port, "POST", "/v1/loras", payload);
		CHECK(r_dup.status == 409, "duplicate POST /v1/loras returns 409");

		const HttpResp r_models = http_call(port, "GET", "/v1/models");
		CHECK(r_models.body.find("\"test-model:b\"") != std::string::npos,
		      "/v1/models advertises hot-loaded adapter 'b'");
	}

	/* 4. Per-request completion selection: base vs model:a vs lora:b vs stacked adapters */
	auto complete_text = [&](const std::string &req_json, int &out_status) -> std::string {
		const HttpResp r = http_call(port, "POST", "/v1/completions", req_json);
		out_status = r.status;
		if (r.status != 200)
			return r.body;
		JsonValue j;
		if (json_parse(r.body, j) != 0 || !j.find("choices"))
			return "";
		return j["choices"].as_array()[0]["text"].as_string();
	};

	int st = 0;
	const std::string t_base = complete_text(
		R"({"model":"test-model","prompt":"hello world","max_tokens":6,"temperature":0})",
		st);
	CHECK(st == 200, "base completion 200");
	const std::string t_a = complete_text(
		R"({"model":"test-model:a","prompt":"hello world","max_tokens":6,"temperature":0})",
		st);
	CHECK(st == 200, "model:a completion 200");
	const std::string t_b = complete_text(
		R"({"model":"test-model","lora":"b","prompt":"hello world","max_tokens":6,"temperature":0})",
		st);
	CHECK(st == 200, "lora=b completion 200");
	const std::string t_ab = complete_text(
		R"({"model":"test-model","adapters":[{"name":"a","scale":0.8},{"name":"b","scale":1.2}],"prompt":"hello world","max_tokens":6,"temperature":0})",
		st);
	CHECK(st == 200, "stacked adapters completion 200");
	const std::string t_base_explicit = complete_text(
		R"({"model":"test-model","lora":null,"prompt":"hello world","max_tokens":6,"temperature":0})",
		st);
	CHECK(st == 200 && t_base_explicit == t_base,
	      "explicit lora:null matches base-only completion");
	CHECK(t_base != t_a && t_base != t_b && t_a != t_b,
	      "base, adapter a, and adapter b produce distinct HTTP outputs");

	/* Validation errors: unknown adapter -> 404, both lora and adapters -> 400 */
	(void)complete_text(
		R"({"model":"test-model","lora":"missing","prompt":"hi","max_tokens":2})", st);
	CHECK(st == 404, "unknown lora returns 404");
	(void)complete_text(
		R"({"model":"test-model","lora":"a","adapters":["b"],"prompt":"hi","max_tokens":2})",
		st);
	CHECK(st == 400, "specifying both lora and adapters returns 400");

	/* Anthropic /v1/messages, OpenAI /v1/responses, and Ollama /api/chat + /api/generate + /api/tags */
	{
		const HttpResp ra = http_call(
			port, "POST", "/v1/messages",
			R"({"model":"test-model:a","max_tokens":4,"temperature":0,"messages":[{"role":"user","content":"hi"}]})");
		CHECK(ra.status == 200, "Anthropic /v1/messages with model:a returns 200");
		const HttpResp rr = http_call(
			port, "POST", "/v1/responses",
			R"({"model":"test-model","lora":"b","max_output_tokens":4,"temperature":0,"input":"hi"})");
		CHECK(rr.status == 200, "OpenAI /v1/responses with lora:b returns 200");

		const HttpResp r_tags = http_call(port, "GET", "/api/tags");
		CHECK(r_tags.status == 200 &&
		              r_tags.body.find("\"test-model:a\"") != std::string::npos &&
		              r_tags.body.find("\"test-model:b\"") != std::string::npos,
		      "GET /api/tags advertises named LoRA tags");

		auto ollama_chat_text = [&](const std::string &req_json,
		                            int &out_status) -> std::string {
			const HttpResp r = http_call(port, "POST", "/api/chat", req_json);
			out_status = r.status;
			if (r.status != 200)
				return r.body;
			JsonValue j;
			if (json_parse(r.body, j) != 0 || !j.find("message"))
				return "";
			return j["message"]["content"].as_string();
		};
		auto ollama_gen_text = [&](const std::string &req_json,
		                           int &out_status) -> std::string {
			const HttpResp r = http_call(port, "POST", "/api/generate", req_json);
			out_status = r.status;
			if (r.status != 200)
				return r.body;
			JsonValue j;
			if (json_parse(r.body, j) != 0 || !j.find("response"))
				return "";
			return j["response"].as_string();
		};
		int ost = 0;
		const std::string oc_base = ollama_chat_text(
			R"({"model":"test-model","stream":false,"options":{"num_predict":6,"temperature":0},"messages":[{"role":"user","content":"hello"}]})",
			ost);
		CHECK(ost == 200, "Ollama /api/chat base 200");
		const std::string oc_a = ollama_chat_text(
			R"({"model":"test-model:a","stream":false,"options":{"num_predict":6,"temperature":0},"messages":[{"role":"user","content":"hello"}]})",
			ost);
		CHECK(ost == 200 && oc_a != oc_base, "Ollama /api/chat model:a diverges from base");
		const std::string oc_b = ollama_chat_text(
			R"({"model":"test-model","lora":"b","stream":false,"options":{"num_predict":6,"temperature":0},"messages":[{"role":"user","content":"hello"}]})",
			ost);
		CHECK(ost == 200 && oc_b != oc_base && oc_b != oc_a,
		      "Ollama /api/chat lora=b diverges from base and a");
		(void)ollama_chat_text(
			R"({"model":"test-model:missing","stream":false,"messages":[{"role":"user","content":"hello"}]})",
			ost);
		CHECK(ost == 404, "Ollama /api/chat unknown adapter returns 404");

		const std::string og_base = ollama_gen_text(
			R"({"model":"test-model","raw":true,"stream":false,"options":{"num_predict":6,"temperature":0},"prompt":"hello"})",
			ost);
		CHECK(ost == 200, "Ollama /api/generate base 200");
		const std::string og_a = ollama_gen_text(
			R"({"model":"test-model:a","raw":true,"stream":false,"options":{"num_predict":6,"temperature":0},"prompt":"hello"})",
			ost);
		CHECK(ost == 200 && og_a != og_base,
		      "Ollama /api/generate model:a diverges from base");
		(void)ollama_gen_text(
			R"({"model":"test-model:missing","raw":true,"stream":false,"prompt":"hello"})",
			ost);
		CHECK(ost == 404, "Ollama /api/generate unknown adapter returns 404");

		/* Embeddings and rerank reject explicit LoRA selection with 400 */
		CHECK(http_call(port, "POST", "/v1/embeddings",
		                R"({"model":"test-model:a","input":"hello"})")
		                      .status == 400,
		      "/v1/embeddings with model:a returns 400");
		CHECK(http_call(
			      port, "POST", "/v1/rerank",
			      R"({"model":"test-model","lora":"a","query":"q","documents":["a"]})")
		                      .status == 400,
		      "/v1/rerank with lora returns 400");
		CHECK(http_call(port, "POST", "/api/embed",
		                R"({"model":"test-model:a","input":"hello"})")
		                      .status == 400,
		      "/api/embed with model:a returns 400");
		CHECK(http_call(port, "POST", "/api/embeddings",
		                R"({"model":"test-model","lora":"a","prompt":"hello"})")
		                      .status == 400,
		      "/api/embeddings with lora returns 400");
	}

	/* Reject '.' / '..' / percent-encoded adapter names on POST and DELETE /v1/loras */
	{
		for (const char *bad_name : {".", ".."}) {
			JsonValue bad = JsonValue::make_object();
			bad["name"] = bad_name;
			bad["path"] = fx.lora_b_dir.path.string();
			CHECK(http_call(port, "POST", "/v1/loras", json_stringify(bad)).status ==
			              400,
			      "POST /v1/loras rejects '.' and '..'");
		}
		CHECK(http_call(port, "DELETE", "/v1/loras/.").status == 400,
		      "DELETE /v1/loras/. returns 400");
		CHECK(http_call(port, "DELETE", "/v1/loras/..").status == 400,
		      "DELETE /v1/loras/.. returns 400");
		CHECK(http_call(port, "DELETE", "/v1/loras/%2e%2e").status == 400,
		      "DELETE /v1/loras/%2e%2e returns 400");
	}

	/* 5. DELETE /v1/loras/b unloads 'b' cleanly and returns 404 on repeat */
	{
		const HttpResp r_del = http_call(port, "DELETE", "/v1/loras/b");
		CHECK(r_del.status == 200 &&
		              r_del.body.find("\"deleted\":true") != std::string::npos,
		      "DELETE /v1/loras/b returns 200 deleted:true");
		const HttpResp r_del2 = http_call(port, "DELETE", "/v1/loras/b");
		CHECK(r_del2.status == 404, "second DELETE /v1/loras/b returns 404");
		const HttpResp r_models = http_call(port, "GET", "/v1/models");
		CHECK(r_models.body.find("\"test-model:b\"") == std::string::npos,
		      "unloaded adapter 'b' removed from /v1/models");
	}

	srv.stop();
	std::printf("[PASS] server_http_lora_api_and_selection\n");
}

void test_engine_score_and_project_loras(const SynthFixture &fx)
{
	EngineOptions opts;
	opts.mode = ExecMode::SingleCpu;
	opts.model_path = fx.base_dir.path.string();
	opts.context_len = 128u;
	opts.max_batch_size = 2u;
	opts.temperature = 0.0f;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, err.c_str());

	/* Reject '.' and '..' adapter names at engine layer too. */
	CHECK(eng.load_lora(".", fx.lora_a_dir.path.string(), 1.0f, false, &err) == -EINVAL,
	      "load_lora('.') must fail with -EINVAL");
	CHECK(eng.load_lora("..", fx.lora_a_dir.path.string(), 1.0f, false, &err) == -EINVAL,
	      "load_lora('..') must fail with -EINVAL");

	CHECK(eng.load_lora("a", fx.lora_a_dir.path.string(), 1.0f, false, &err) == 0, err.c_str());

	std::vector<int32_t> tokens = {5, 6, 7, 8};
	ScoreSequenceOptions sopts;
	sopts.score_start_pos = 0u;
	ScoreSequenceResult res_base;
	CHECK(eng.score_sequence(tokens, sopts, res_base, &err) == 0, err.c_str());

	std::vector<float> hidden(fx.D, 0.25f);
	std::vector<float> proj_base(fx.V, 0.0f);
	CHECK(eng.project_hidden_to_logits(hidden.data(), 1u, proj_base.data(), &err) == 0,
	      err.c_str());

	/* Activate adapter 'a' via a generation request so the backend holds non-default LoRA state. */
	{
		std::atomic<bool> done{false};
		int jrc = -1;
		BatchSubmitItem item;
		item.req.prompt_ids = tokens;
		item.req.max_tokens = 2u;
		item.req.temperature = 0.0f;
		item.req.loras = {{"a", 1.0f, false}};
		item.req.has_explicit_loras = true;
		item.on_done = [&](int rc, const RunStats &, const std::string &) {
			jrc = rc;
			done.store(true);
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0, "submit_batch_request");
		while (!done.load() && eng.step_batch(&err)) {}
		CHECK(jrc == 0, "per-request LoRA generation succeeded");
	}

	/* score_sequence and project_hidden_to_logits MUST reset active LoRAs back to default_active_loras() (base). */
	ScoreSequenceResult res_after;
	CHECK(eng.score_sequence(tokens, sopts, res_after, &err) == 0, err.c_str());
	CHECK(res_after.target_logprobs.size() == res_base.target_logprobs.size(),
	      "score logprobs size matches");
	for (size_t i = 0u; i < res_base.target_logprobs.size(); ++i) {
		CHECK(std::fabs(res_after.target_logprobs[i] - res_base.target_logprobs[i]) < 1e-4f,
		      "score_sequence must reset stale per-request LoRA");
	}
	std::vector<float> proj_after(fx.V, 0.0f);
	CHECK(eng.project_hidden_to_logits(hidden.data(), 1u, proj_after.data(), &err) == 0,
	      err.c_str());
	for (size_t i = 0u; i < proj_base.size(); ++i) {
		CHECK(std::fabs(proj_after[i] - proj_base[i]) < 1e-4f,
		      "project_hidden_to_logits must reset stale per-request LoRA");
	}

	/* Load default-active adapter 'd' and verify score_sequence + project_hidden_to_logits apply it. */
	CHECK(eng.load_lora("d", fx.lora_b_dir.path.string(), 1.0f, true, &err) == 0, err.c_str());
	ScoreSequenceResult res_def;
	CHECK(eng.score_sequence(tokens, sopts, res_def, &err) == 0, err.c_str());
	std::vector<float> proj_def(fx.V, 0.0f);
	CHECK(eng.project_hidden_to_logits(hidden.data(), 1u, proj_def.data(), &err) == 0,
	      err.c_str());
	double max_score_diff = 0.0;
	for (size_t i = 0u; i < res_base.target_logprobs.size(); ++i)
		max_score_diff =
			std::max(max_score_diff,
		                 static_cast<double>(std::fabs(res_def.target_logprobs[i] -
		                                               res_base.target_logprobs[i])));
	double max_proj_diff = 0.0;
	for (size_t i = 0u; i < proj_base.size(); ++i)
		max_proj_diff = std::max(
			max_proj_diff, static_cast<double>(std::fabs(proj_def[i] - proj_base[i])));
	CHECK(max_score_diff > 1e-2, "score_sequence must apply default-active LoRA");
	CHECK(max_proj_diff > 1e-2, "project_hidden_to_logits must apply default-active LoRA");

	std::printf("[PASS] engine_score_and_project_loras\n");
}

void test_server_dormancy_cors_and_queue_errors(const SynthFixture &fx)
{
	/* 1. Default loopback CORS rejects cross-site / cross-origin DELETE and advertises DELETE in preflight. */
	{
		ServerOptions sopts;
		sopts.host = "127.0.0.1";
		sopts.port = 0u;
		sopts.model_alias = "test-model";
		sopts.engine.mode = ExecMode::SingleCpu;
		sopts.engine.model_path = fx.base_dir.path.string();
		sopts.engine.context_len = 128u;
		sopts.engine.loras = {
			LoraSpec{"startup", fx.lora_a_dir.path.string(), 1.0f, false}};

		CinderServer srv;
		std::string err;
		CHECK(srv.start(sopts, &err) == 0, err.c_str());
		CHECK(srv.wait_ready(15000u, &err) == 0, err.c_str());
		const uint16_t port = srv.bound_port();

		const HttpResp opt = http_call(port, "OPTIONS", "/v1/loras/startup", "",
		                               {{"Origin", "http://127.0.0.1:3000"}});
		CHECK(opt.status == 204 && opt.headers.find("DELETE") != std::string::npos,
		      "CORS preflight includes DELETE in Access-Control-Allow-Methods");
		CHECK(http_call(port, "DELETE", "/v1/loras/startup", "",
		                {{"Sec-Fetch-Site", "cross-site"}})
		                      .status == 403,
		      "cross-site DELETE rejected with 403");
		CHECK(http_call(port, "DELETE", "/v1/loras/startup", "",
		                {{"Origin", "https://evil.example"}})
		                      .status == 403,
		      "cross-origin DELETE rejected with 403");
		srv.stop();
	}

	/* 2. Unauthenticated --cors-origin * guard + dormancy persistence + queue-time -ENOENT -> 404. */
	{
		ServerOptions sopts;
		sopts.host = "127.0.0.1";
		sopts.port = 0u;
		sopts.model_alias = "test-model";
		sopts.cors_origin = "*";
		sopts.engine.mode = ExecMode::SingleCpu;
		sopts.engine.model_path = fx.base_dir.path.string();
		sopts.engine.context_len = 4096u;
		sopts.engine.max_batch_size = 1u;
		sopts.engine.loras = {
			LoraSpec{"startup", fx.lora_a_dir.path.string(), 1.0f, false},
			LoraSpec{"gone", fx.lora_b_dir.path.string(), 1.0f, false},
		};

		CinderServer srv;
		std::string err;
		CHECK(srv.start(sopts, &err) == 0, err.c_str());
		CHECK(srv.wait_ready(15000u, &err) == 0, err.c_str());
		const uint16_t port = srv.bound_port();

		/* Even with --cors-origin *, unauthenticated /v1/loras mutations reject cross-origin/cross-site headers. */
		{
			JsonValue req = JsonValue::make_object();
			req["name"] = "hot";
			req["path"] = fx.lora_b_dir.path.string();
			CHECK(http_call(port, "POST", "/v1/loras", json_stringify(req),
			                {{"Origin", "https://evil.example"}})
			                      .status == 403,
			      "POST /v1/loras rejects cross-origin tab even with --cors-origin *");
			CHECK(http_call(port, "DELETE", "/v1/loras/startup", "",
			                {{"Sec-Fetch-Site", "cross-site"}})
			                      .status == 403,
			      "DELETE /v1/loras rejects cross-site tab even with --cors-origin *");
		}

		/* Delete startup adapter 'gone' and hot-load 'hot'. */
		CHECK(http_call(port, "DELETE", "/v1/loras/gone").status == 200,
		      "DELETE /v1/loras/gone succeeds");
		{
			JsonValue req = JsonValue::make_object();
			req["name"] = "hot";
			req["path"] = fx.lora_b_dir.path.string();
			CHECK(http_call(port, "POST", "/v1/loras", json_stringify(req)).status ==
			              200,
			      "POST /v1/loras hot-loads 'hot'");
		}

		/* Enter Phase::Dormant and verify /v1/models, /v1/loras, and /api/tags stay consistent. */
		CHECK(http_call(port, "POST", "/v1/memory/release", "{}").status == 200,
		      "POST /v1/memory/release enters dormant state");
		{
			const HttpResp rm = http_call(port, "GET", "/v1/models");
			CHECK(rm.status == 200 &&
			              rm.body.find("\"test-model:startup\"") != std::string::npos &&
			              rm.body.find("\"test-model:hot\"") != std::string::npos &&
			              rm.body.find("\"test-model:gone\"") == std::string::npos,
			      "dormant /v1/models preserves startup+hot and hides deleted gone");
			const HttpResp rl = http_call(port, "GET", "/v1/loras");
			CHECK(rl.status == 200 &&
			              rl.body.find("\"startup\"") != std::string::npos &&
			              rl.body.find("\"hot\"") != std::string::npos &&
			              rl.body.find("\"gone\"") == std::string::npos,
			      "dormant /v1/loras preserves startup+hot and hides deleted gone");
			const HttpResp rt = http_call(port, "GET", "/api/tags");
			CHECK(rt.status == 200 &&
			              rt.body.find("\"test-model:startup\"") != std::string::npos &&
			              rt.body.find("\"test-model:hot\"") != std::string::npos &&
			              rt.body.find("\"test-model:gone\"") == std::string::npos,
			      "dormant /api/tags preserves startup+hot and hides deleted gone");
		}

		/* Wake via completion: 'hot' and 'startup' must reload, 'gone' must stay unloaded (404). */
		CHECK(http_call(
			      port, "POST", "/v1/completions",
			      R"({"model":"test-model:hot","prompt":"hello","max_tokens":4,"temperature":0})")
		                      .status == 200,
		      "hot-loaded adapter 'hot' survives dormancy wake");
		CHECK(http_call(
			      port, "POST", "/v1/completions",
			      R"({"model":"test-model:startup","prompt":"hello","max_tokens":4,"temperature":0})")
		                      .status == 200,
		      "startup adapter 'startup' survives dormancy wake");
		CHECK(http_call(
			      port, "POST", "/v1/completions",
			      R"({"model":"test-model:gone","prompt":"hello","max_tokens":4,"temperature":0})")
		                      .status == 404,
		      "deleted startup adapter 'gone' stays unloaded after dormancy wake");

		/* Queue-time unload -ENOENT -> 404 on /v1/messages and /v1/responses. */
		auto run_queued_unload_test = [&](const std::string &path,
		                                  const std::string &req_body,
		                                  int &out_status) -> void {
			out_status = 0;
			const std::string long_prompt(800u, 'a');
			const std::string blocker_body =
				std::string(R"({"model":"test-model","prompt":")") + long_prompt +
				R"(","max_tokens":3000,"temperature":0})";
			HttpResp blocker_resp;
			std::thread t_blocker([&]() {
				blocker_resp =
					http_call(port, "POST", "/v1/completions", blocker_body);
			});
			bool saw_active = false;
			for (int i = 0; i < 1000; ++i) {
				const HttpResp st = http_call(port, "GET", "/v1/status");
				if (st.status == 200 &&
				    st.body.find("\"active_requests\":1") != std::string::npos) {
					saw_active = true;
					break;
				}
				std::this_thread::sleep_for(std::chrono::milliseconds(1));
			}
			CHECK(saw_active, "blocker request became active in /v1/status");
			HttpResp target_resp;
			std::thread t_target(
				[&]() { target_resp = http_call(port, "POST", path, req_body); });
			bool saw_queued = false;
			for (int i = 0; i < 1000; ++i) {
				const HttpResp st = http_call(port, "GET", "/v1/status");
				if (st.status == 200 &&
				    st.body.find("\"queued_requests\":1") != std::string::npos) {
					saw_queued = true;
					break;
				}
				std::this_thread::sleep_for(std::chrono::milliseconds(1));
			}
			CHECK(saw_queued, "target request entered queue_ in /v1/status");
			const HttpResp del_resp = http_call(port, "DELETE", "/v1/loras/hot");
			t_target.join();
			t_blocker.join();
			CHECK(del_resp.status == 200, "DELETE /v1/loras/hot during queue race");
			CHECK(blocker_resp.status == 200, "blocker completion finished");
			out_status = target_resp.status;
		};

		int msg_rc = 0;
		run_queued_unload_test(
			"/v1/messages",
			R"({"model":"test-model:hot","max_tokens":4,"temperature":0,"messages":[{"role":"user","content":"hi"}]})",
			msg_rc);
		CHECK(msg_rc == 404, "/v1/messages queued before DELETE /v1/loras/hot returns 404");

		/* Re-load 'hot' and repeat for /v1/responses. */
		{
			JsonValue req = JsonValue::make_object();
			req["name"] = "hot";
			req["path"] = fx.lora_b_dir.path.string();
			CHECK(http_call(port, "POST", "/v1/loras", json_stringify(req)).status ==
			              200,
			      "re-load 'hot' for /v1/responses queue race");
		}
		int resp_rc = 0;
		run_queued_unload_test(
			"/v1/responses",
			R"({"model":"test-model:hot","max_output_tokens":4,"temperature":0,"input":"hi"})",
			resp_rc);
		CHECK(resp_rc == 404,
		      "/v1/responses queued before DELETE /v1/loras/hot returns 404");

		srv.stop();
	}

	std::printf("[PASS] server_dormancy_cors_and_queue_errors\n");
}

void test_engine_lora_drain_and_preempt_cleanup(const SynthFixture &fx)
{
	/* 1. Pre-cancelled queued LoRA request + unload_lora must be reaped on step_once's count_active_slots()==0 early return. */
	{
		EngineOptions opts;
		opts.mode = ExecMode::SingleCpu;
		opts.model_path = fx.base_dir.path.string();
		opts.context_len = 64u;
		opts.max_batch_size = 2u;
		opts.temperature = 0.0f;

		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(opts, &err) == 0, err.c_str());
		CHECK(eng.load_lora("a", fx.lora_a_dir.path.string(), 1.0f, false, &err) == 0,
		      err.c_str());

		std::atomic<bool> cancel_flag{true};
		int done_rc = -1;
		bool done_cancelled = false;
		BatchSubmitItem item;
		item.req.prompt_ids = {5, 6, 7};
		item.req.max_tokens = 4u;
		item.req.temperature = 0.0f;
		item.req.cancel_flag = &cancel_flag;
		item.req.loras = {{"a", 1.0f, false}};
		item.req.has_explicit_loras = true;
		item.on_done = [&](int rc, const RunStats &st, const std::string &) {
			done_rc = rc;
			done_cancelled = st.cancelled;
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0, "submit cancelled LoRA item");
		/* Adapter has active_refs==1 while queued -> unload_lora marks it draining. */
		CHECK(eng.unload_lora("a", &err) == 0, err.c_str());
		CHECK(eng.list_loras().size() == 1u && eng.list_loras()[0].draining,
		      "queued LoRA request holds adapter draining until swept");
		/* step_batch() sweeps cancelled item and hits count_active_slots()==0 early return. */
		(void)eng.step_batch(&err);
		CHECK(done_rc == 0 && done_cancelled,
		      "cancelled LoRA item swept cleanly with stats.cancelled==true");
		CHECK(eng.list_loras().empty(),
		      "draining LoRA swept on step_once early return after cancel sweep");
		CHECK(eng.load_lora("a", fx.lora_a_dir.path.string(), 1.0f, false, &err) == 0,
		      "re-loading swept adapter name succeeds without -EEXIST");
	}

	/* 2. Preemption under tight kv_pool_tokens with in-flight unload_lora must release all refcounts cleanly. */
	{
		EngineOptions opts;
		opts.mode = ExecMode::SingleCpu;
		opts.model_path = fx.base_dir.path.string();
		opts.context_len = 64u;
		opts.kv_pool_tokens = 32u;
		opts.max_batch_size = 2u;
		opts.temperature = 0.0f;

		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(opts, &err) == 0, err.c_str());
		CHECK(eng.load_lora("p", fx.lora_a_dir.path.string(), 1.0f, false, &err) == 0,
		      err.c_str());

		int done_count = 0;
		for (int i = 0; i < 2; ++i) {
			BatchSubmitItem item;
			item.req.prompt_ids.assign(15u, 4 + i);
			item.req.max_tokens = 20u;
			item.req.temperature = 0.0f;
			item.req.loras = {{"p", 1.0f, false}};
			item.req.has_explicit_loras = true;
			item.on_done = [&](int, const RunStats &, const std::string &) {
				done_count++;
			};
			CHECK(eng.submit_batch_request(std::move(item)) == 0,
			      "submit tight-KV LoRA item");
		}
		CHECK(eng.unload_lora("p", &err) == 0, "mark 'p' draining while 2 items queued");
		int guard = 0;
		while (eng.step_batch(&err) && ++guard < 256) {}
		CHECK(done_count == 2, "both tight-KV LoRA items completed");
		CHECK(eng.list_loras().empty(),
		      "draining LoRA 'p' fully released after preemption/completion");
		CHECK(eng.load_lora("p", fx.lora_a_dir.path.string(), 1.0f, false, &err) == 0,
		      "re-loading 'p' after tight-KV preemption drain succeeds");
	}

	std::printf("[PASS] engine_lora_drain_and_preempt_cleanup\n");
}

} /* namespace */

int main()
{
	SynthFixture fx;
	test_engine_subbatching_and_kv_isolation(fx);
	test_engine_score_and_project_loras(fx);
	test_engine_lora_drain_and_preempt_cleanup(fx);
	test_server_http_lora_api_and_selection(fx);
	test_server_dormancy_cors_and_queue_errors(fx);

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_lora_serve: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_engine_lora_serve: ALL TESTS PASSED\n");
	return 0;
}
