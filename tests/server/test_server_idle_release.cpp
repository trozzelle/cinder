/*
 * Cinder Tier 1A: tests/test_server_idle_release.cpp
 *
 * Loopback integration tests for standalone cinder-serve idle memory release, on a tiny synthetic Qwen3.5
 * checkpoint running on the CPU backend (--metal runs the same scenarios on the Metal backend; needs a GPU):
 *   - --port-file: the bound port is published atomically (0600, replaced rather than rewritten) as soon as the
 *     socket listens, left alone by a server that failed to start, and removed by stop()
 *   - POST /v1/memory/release: API-key gated, idempotent, refused with 409 while a request is generating
 *   - Phase::Dormant as seen on /health, /v1/status, /v1/models: the model stays advertised and reloads on demand
 *   - transparent reload from every inference endpoint, coalesced across concurrent requests, with a rebuilt engine
 *   - --idle-release: releases after inactivity, never while traffic keeps arriving, wakes on the next request
 *   - stop() while dormant or mid-wake, requests and status polling racing a loop of releases, a failed reload
 *   - --idle-release duration syntax
 */
#include "base/json.h"
#include "base/keep_awake.h"
#include "formats/model_store.h"
#include "runtime/scheduler/scheduler.h"
#include "server/server.h"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <initializer_list>
#include <iterator>
#include <libproc.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <random>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;

namespace {

int      g_fails = 0;
fs::path g_scope_dir;
ExecMode g_exec_mode = ExecMode::SingleCpu; /* --metal: run the same scenarios on the Metal backend (needs a GPU) */

#define CHECK(cond, msg) do {                                             \
	if (!(cond)) {                                                    \
		std::fprintf(stderr, "[FAIL] %s:%d: %s\n",                \
			     __FILE__, __LINE__, std::string(msg).c_str()); \
		g_fails++;                                                \
		return;                                                   \
	}                                                                 \
} while (0)

/* ---- tiny synthetic checkpoint: 2-layer Qwen3.5 (one linear-attention + one full-attention layer) ---- */

uint16_t f32_to_bf16(float f)
{
	uint32_t u = 0;
	std::memcpy(&u, &f, 4);
	return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

void write_text(const fs::path &p, const std::string &s)
{
	std::ofstream f(p, std::ios::binary);
	f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

std::string read_file(const fs::path &p)
{
	std::ifstream f(p, std::ios::binary);
	return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

/*
 * True while this process has `file` mapped. The engine mmaps its weights and unmaps them on shutdown, so this is
 * how the tests see that a dormant engine really gave its memory back, whatever the allocator or ASan retains.
 */
bool file_is_mapped(const fs::path &file)
{
	std::error_code ec;
	const std::string want = fs::canonical(file, ec).string(); /* the kernel reports the resolved path */
	if (ec)
		return false;
	mach_vm_address_t addr = 0;
	for (;;) {
		mach_vm_size_t size = 0;
		natural_t depth = 0;
		vm_region_submap_short_info_data_64_t info{};
		mach_msg_type_number_t count = VM_REGION_SUBMAP_SHORT_INFO_COUNT_64;
		if (mach_vm_region_recurse(mach_task_self(), &addr, &size, &depth,
		                           reinterpret_cast<vm_region_recurse_info_t>(&info),
		                           &count) != KERN_SUCCESS)
			return false;
		/* Only file-backed (external-pager) top-level regions can match an mmap'd weight file; skipping
		 * anonymous regions avoids thousands of proc_regionfilename syscalls across ASan's shadow map. */
		if (!info.is_submap && info.external_pager) {
			char path[PROC_PIDPATHINFO_MAXSIZE];
			if (proc_regionfilename(getpid(), addr, path, sizeof(path)) > 0 &&
			    want == path)
				return true;
		}
		if (size == 0 || addr > UINT64_MAX - size)
			return false;
		addr += size;
	}
}

struct SfT {
	std::string           name, dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t>  bytes;
};

void add_bf16(std::vector<SfT> &v, const std::string &name,
	      const std::vector<uint64_t> &shape, const std::vector<float> &vals)
{
	SfT t{name, "BF16", shape, std::vector<uint8_t>(vals.size() * 2u)};
	for (size_t i = 0; i < vals.size(); i++) {
		uint16_t b = f32_to_bf16(vals[i]);
		std::memcpy(t.bytes.data() + i * 2u, &b, 2u);
	}
	v.push_back(std::move(t));
}

void add_f32(std::vector<SfT> &v, const std::string &name,
	     const std::vector<uint64_t> &shape, const std::vector<float> &vals)
{
	SfT t{name, "F32", shape, std::vector<uint8_t>(vals.size() * 4u)};
	std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
	v.push_back(std::move(t));
}

void write_sf(const fs::path &p, const std::vector<SfT> &ts)
{
	JsonValue hdr = JsonValue::make_object();
	size_t    off = 0;
	for (const auto &t : ts) {
		JsonValue e = JsonValue::make_object();
		e["dtype"]  = t.dtype;
		JsonValue sh = JsonValue::make_array();
		for (uint64_t d : t.shape)
			sh.push_back(static_cast<int64_t>(d));
		e["shape"] = std::move(sh);
		JsonValue offs = JsonValue::make_array();
		offs.push_back(static_cast<int64_t>(off));
		offs.push_back(static_cast<int64_t>(off + t.bytes.size()));
		e["data_offsets"] = std::move(offs);
		hdr[t.name]       = std::move(e);
		off += t.bytes.size();
	}
	std::string hs = json_stringify(hdr);
	while ((hs.size() % 8u) != 0u)
		hs.push_back(' ');
	std::ofstream f(p, std::ios::binary);
	uint64_t      hlen = hs.size();
	f.write(reinterpret_cast<const char *>(&hlen), 8);
	f.write(hs.data(), static_cast<std::streamsize>(hs.size()));
	for (const auto &t : ts)
		f.write(reinterpret_cast<const char *>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
}

void create_tiny_qwen35_dir(const fs::path &dir)
{
	fs::create_directories(dir);
	const uint32_t V = 48u, D = 64u, FF = 64u, NH = 2u, NKV = 1u, HD = 32u;
	const uint32_t SKH = 2u, SVH = 2u, SKD = 16u, SVD = 16u;
	const uint32_t SQKV = 2u * SKH * SKD + SVH * SVD; /* 96 */
	const uint32_t SINN = SVH * SVD;                  /* 32 */

	std::mt19937                          rng(777u);
	std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
	auto rvec = [&](size_t n) {
		std::vector<float> r(n);
		for (float &x : r)
			x = dist(rng);
		return r;
	};

	JsonValue cfg                  = JsonValue::make_object();
	cfg["model_type"]              = "qwen3_5";
	cfg["vocab_size"]              = static_cast<int64_t>(V);
	cfg["num_hidden_layers"]       = 2;
	cfg["hidden_size"]             = static_cast<int64_t>(D);
	cfg["intermediate_size"]       = static_cast<int64_t>(FF);
	cfg["num_attention_heads"]     = static_cast<int64_t>(NH);
	cfg["num_key_value_heads"]     = static_cast<int64_t>(NKV);
	cfg["head_dim"]                = static_cast<int64_t>(HD);
	cfg["rms_norm_eps"]            = 1e-6;
	cfg["rope_theta"]              = 10000.0;
	cfg["tie_word_embeddings"]     = true;
	cfg["attn_output_gate"]        = true;
	cfg["full_attention_interval"] = 2;
	cfg["linear_conv_kernel_dim"]  = 4;
	cfg["linear_num_key_heads"]    = static_cast<int64_t>(SKH);
	cfg["linear_num_value_heads"]  = static_cast<int64_t>(SVH);
	cfg["linear_key_head_dim"]     = static_cast<int64_t>(SKD);
	cfg["linear_value_head_dim"]   = static_cast<int64_t>(SVD);
	write_text(dir / "config.json", json_stringify(cfg));

	JsonValue vocab = JsonValue::make_object();
	for (uint32_t i = 0; i < V - 4u; i++) {
		std::string s = (i < 26u) ? std::string(1, static_cast<char>('a' + i)) : ("w" + std::to_string(i));
		vocab[s]      = static_cast<int64_t>(i);
	}
	JsonValue added = JsonValue::make_array();
	auto      sp    = [&](uint32_t id, const char *s) {
		JsonValue a  = JsonValue::make_object();
		a["id"]      = static_cast<int64_t>(id);
		a["content"] = s;
		a["special"] = true;
		added.push_back(std::move(a));
	};
	sp(V - 4u, "<|im_start|>");
	sp(V - 3u, "<|im_end|>");
	sp(V - 2u, "<think>");
	sp(V - 1u, "</think>");
	JsonValue m   = JsonValue::make_object();
	m["type"]     = "BPE";
	m["vocab"]    = std::move(vocab);
	m["merges"]   = JsonValue::make_array();
	JsonValue dec = JsonValue::make_object();
	dec["type"]   = "ByteLevel";
	JsonValue tj  = JsonValue::make_object();
	tj["model"]        = std::move(m);
	tj["added_tokens"] = std::move(added);
	tj["decoder"]      = std::move(dec);
	write_text(dir / "tokenizer.json", json_stringify(tj));

	std::vector<SfT> ts;
	add_bf16(ts, "model.embed_tokens.weight", {V, D}, rvec(V * D));
	add_bf16(ts, "model.norm.weight", {D}, std::vector<float>(D, 0.0f));

	/* Layer 0: LinearAttention */
	const std::string p0 = "model.layers.0.";
	add_bf16(ts, p0 + "input_layernorm.weight", {D}, std::vector<float>(D, 0.0f));
	add_bf16(ts, p0 + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 0.0f));
	add_bf16(ts, p0 + "linear_attn.in_proj_qkv.weight", {SQKV, D}, rvec(SQKV * D));
	add_bf16(ts, p0 + "linear_attn.in_proj_z.weight", {SINN, D}, rvec(SINN * D));
	add_bf16(ts, p0 + "linear_attn.in_proj_a.weight", {SVH, D}, rvec(SVH * D));
	add_bf16(ts, p0 + "linear_attn.in_proj_b.weight", {SVH, D}, rvec(SVH * D));
	add_bf16(ts, p0 + "linear_attn.out_proj.weight", {D, SINN}, rvec(D * SINN));
	add_bf16(ts, p0 + "linear_attn.conv1d.weight", {SQKV, 4u, 1u}, std::vector<float>(SQKV * 4u, 0.1f));
	add_f32(ts, p0 + "linear_attn.A_log", {SVH}, std::vector<float>(SVH, -1.0f));
	add_bf16(ts, p0 + "linear_attn.dt_bias", {SVH}, std::vector<float>(SVH, 0.05f));
	add_bf16(ts, p0 + "linear_attn.norm.weight", {SVD}, std::vector<float>(SVD, 1.0f));
	add_bf16(ts, p0 + "mlp.gate_proj.weight", {FF, D}, rvec(FF * D));
	add_bf16(ts, p0 + "mlp.up_proj.weight", {FF, D}, rvec(FF * D));
	add_bf16(ts, p0 + "mlp.down_proj.weight", {D, FF}, rvec(D * FF));

	/* Layer 1: FullAttention */
	const std::string p1 = "model.layers.1.";
	add_bf16(ts, p1 + "input_layernorm.weight", {D}, std::vector<float>(D, 0.0f));
	add_bf16(ts, p1 + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 0.0f));
	add_bf16(ts, p1 + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 0.0f));
	add_bf16(ts, p1 + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 0.0f));
	add_bf16(ts, p1 + "self_attn.q_proj.weight", {2u * NH * HD, D}, rvec(2u * NH * HD * D));
	add_bf16(ts, p1 + "self_attn.k_proj.weight", {NKV * HD, D}, rvec(NKV * HD * D));
	add_bf16(ts, p1 + "self_attn.v_proj.weight", {NKV * HD, D}, rvec(NKV * HD * D));
	add_bf16(ts, p1 + "self_attn.o_proj.weight", {D, NH * HD}, rvec(D * NH * HD));
	add_bf16(ts, p1 + "mlp.gate_proj.weight", {FF, D}, rvec(FF * D));
	add_bf16(ts, p1 + "mlp.up_proj.weight", {FF, D}, rvec(FF * D));
	add_bf16(ts, p1 + "mlp.down_proj.weight", {D, FF}, rvec(D * FF));

	write_sf(dir / "model.safetensors", ts);
}

/* ---- loopback HTTP client ---- */

/* Sends raw_req on the connected fd, reads to EOF and closes it. */
std::string raw_exchange(int fd, const std::string &raw_req)
{
	/* A wedged server fails the test instead of hanging the whole run. */
	struct timeval tv{};
	tv.tv_sec = 60;
	(void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
	(void)::send(fd, raw_req.data(), raw_req.size(), 0);
	std::string resp;
	char        buf[4096];
	for (;;) {
		ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		if (n <= 0)
			break;
		resp.append(buf, static_cast<size_t>(n));
	}
	::close(fd);
	return resp;
}

std::string raw_request(uint16_t port, const std::string &raw_req)
{
	int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return "";
	struct sockaddr_in sa = {};
	sa.sin_family = AF_INET;
	sa.sin_port = htons(port);
	inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
	if (::connect(fd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) != 0) {
		::close(fd);
		return "";
	}
	return raw_exchange(fd, raw_req);
}

std::string raw_request_unix(const std::string &path, const std::string &raw_req)
{
	struct sockaddr_un sa = {};
	if (path.size() >= sizeof(sa.sun_path))
		return "";
	int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
	if (fd < 0)
		return "";
	sa.sun_family = AF_UNIX;
	std::memcpy(sa.sun_path, path.c_str(), path.size() + 1u);
	if (::connect(fd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) != 0) {
		::close(fd);
		return "";
	}
	return raw_exchange(fd, raw_req);
}

struct HttpResult {
	int         status = 0; /* 0 = no (or garbled) response */
	std::string head;
	std::string body;
};

std::string build_request(const std::string &method, const std::string &path,
                          const std::string &body, const std::string &extra_headers)
{
	std::string raw = method + " " + path + " HTTP/1.1\r\nHost: localhost\r\n" + extra_headers;
	if (method == "POST")
		raw += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
	raw += "\r\n" + body;
	return raw;
}

HttpResult parse_response(const std::string &resp)
{
	HttpResult        r;
	if (resp.rfind("HTTP/1.1 ", 0u) == 0u && resp.size() >= 12u)
		r.status = std::atoi(resp.c_str() + 9);
	const size_t p = resp.find("\r\n\r\n");
	if (p != std::string::npos) {
		r.head = resp.substr(0u, p);
		r.body = resp.substr(p + 4u);
	}
	return r;
}

HttpResult call(uint16_t port, const std::string &method, const std::string &path,
                const std::string &body = "", const std::string &extra_headers = "")
{
	return parse_response(raw_request(port, build_request(method, path, body, extra_headers)));
}

HttpResult call_unix(const std::string &sock, const std::string &method, const std::string &path,
                     const std::string &body = "", const std::string &extra_headers = "")
{
	return parse_response(
		raw_request_unix(sock, build_request(method, path, body, extra_headers)));
}

JsonValue parse_json(const std::string &text)
{
	JsonValue j;
	if (json_parse(text, j) != 0)
		return JsonValue(nullptr);
	return j;
}

const JsonValue *dig(const JsonValue &root, std::initializer_list<const char *> path)
{
	const JsonValue *cur = &root;
	for (const char *key : path) {
		cur = cur->find(key);
		if (!cur)
			return nullptr;
	}
	return cur;
}

std::string json_str(const JsonValue *v)
{
	return (v && v->is_string()) ? v->as_string() : std::string();
}

struct Health {
	int         code = 0;
	std::string status;
	std::string model;
};

Health health(uint16_t port, const char *path = "/health")
{
	const HttpResult r = call(port, "GET", path);
	const JsonValue  j = parse_json(r.body);
	Health           h;
	h.code   = r.status;
	h.status = json_str(j.find("status"));
	h.model  = json_str(j.find("model"));
	return h;
}

/* data[0].cinder.status.<key> of GET /v1/status. */
const JsonValue *status_field(const JsonValue &root, const char *key)
{
	const JsonValue *data = root.find("data");
	if (!data || !data->is_array() || data->as_array().empty())
		return nullptr;
	return dig(data->as_array()[0], {"cinder", "status", key});
}

std::string status_phase(uint16_t port, const std::string &headers = "")
{
	const JsonValue j = parse_json(call(port, "GET", "/v1/status", "", headers).body);
	return json_str(status_field(j, "phase"));
}

template <typename Pred>
bool wait_until(int timeout_ms, Pred pred)
{
	const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
	for (;;) {
		if (pred())
			return true;
		if (std::chrono::steady_clock::now() >= deadline)
			return false;
		usleep(20000);
	}
}

bool wait_for_health(uint16_t port, const char *want, int timeout_ms)
{
	return wait_until(timeout_ms, [&]() { return health(port).status == want; });
}

HttpResult release(uint16_t port, const std::string &headers = "")
{
	return call(port, "POST", "/v1/memory/release", "", headers);
}

const char *const kChatBody =
	R"({"model":"idle-q35","messages":[{"role":"system","content":"abc"},{"role":"user","content":"def"}],"max_tokens":6,"temperature":0})";

HttpResult chat(uint16_t port, const std::string &headers = "", const std::string &body = kChatBody)
{
	return call(port, "POST", "/v1/chat/completions", body, headers);
}

std::string chat_text(const HttpResult &r)
{
	const JsonValue  j       = parse_json(r.body);
	const JsonValue *choices = j.find("choices");
	if (!choices || !choices->is_array() || choices->as_array().empty())
		return "";
	return json_str(dig(choices->as_array()[0], {"message", "content"}));
}

int64_t cached_tokens(const HttpResult &r)
{
	const JsonValue  j  = parse_json(r.body);
	const JsonValue *ct = dig(j, {"usage", "prompt_tokens_details", "cached_tokens"});
	return ct ? ct->as_int() : 0;
}

ServerOptions base_opts(const fs::path &model)
{
	ServerOptions s;
	s.host                  = "127.0.0.1";
	s.port                  = 0u;
	s.model_alias           = "idle-q35";
	s.scope_dir             = g_scope_dir.string();
	s.engine.model_path     = model.string();
	s.engine.mode           = g_exec_mode;
	s.engine.context_len    = 1024u;
	s.engine.max_tokens     = 8u;
	s.engine.max_batch_size = 2u;
	s.engine.prefill_chunk  = 64u;
	s.engine.temperature    = 0.0f;
	return s;
}

bool start_ready(CinderServer &srv, const ServerOptions &so, std::string &err)
{
	return srv.start(so, &err) == 0 && srv.wait_ready(20000u, &err) == 0;
}

/* A deadlocked stop() must fail the run, not wedge it: the stuck thread cannot be joined, so exit. */
void stop_or_exit(CinderServer &srv, const char *what)
{
	auto done = std::make_shared<std::promise<void>>();
	auto fut  = done->get_future();
	std::thread([&srv, done]() {
		srv.stop();
		done->set_value();
	}).detach();
	if (fut.wait_for(std::chrono::seconds(30)) != std::future_status::ready) {
		std::fprintf(stderr, "[FAIL] stop() did not return within 30 s (%s)\n", what);
		std::fflush(stderr);
		std::_Exit(1);
	}
}

/* ---- tests ---- */

void test_idle_release_duration_syntax()
{
	struct Case {
		const char *text;
		bool        ok;
		uint32_t    secs;
	};
	static const Case cases[] = {
		{"off", true, 0u},      {"OFF", true, 0u},     {"0", true, 0u},         {"0s", true, 0u},
		{"600", true, 600u},    {"90s", true, 90u},    {"10m", true, 600u},     {"1.5h", true, 5400u},
		{"0.5m", true, 30u},    {"2H", true, 7200u},   {"", false, 0u},         {"-5", false, 0u},
		{"abc", false, 0u},     {"10x", false, 0u},    {"m", false, 0u},        {"1e3", false, 0u},
		{"nan", false, 0u},     {"inf", false, 0u},    {"0.2s", false, 0u},     {"1..5s", false, 0u},
		{"1.", false, 0u},      {".5s", false, 0u},    {"10 m", false, 0u},     {"99999999999", false, 0u},
		{"2000000h", false, 0u},
	};
	for (const Case &c : cases) {
		uint32_t   secs = 777u;
		const bool ok   = parse_idle_release_duration(c.text, secs);
		CHECK(ok == c.ok, std::string("--idle-release '") + c.text + "' accepted=" + (ok ? "yes" : "no"));
		CHECK(!ok || secs == c.secs,
		      std::string("--idle-release '") + c.text + "' parsed as " + std::to_string(secs) + " s");
		CHECK(ok || secs == 777u, std::string("a rejected value must not touch the output: '") + c.text + "'");
	}
	std::printf("[PASS] idle_release_duration_syntax (off / seconds / s / m / h, malformed and overflowing values rejected)\n");
}

void test_port_file(const fs::path &model, const fs::path &scratch)
{
	const fs::path dir = scratch / "ports";
	fs::create_directories(dir);
	const fs::path    port_file = dir / "child.port";
	const std::string tmp_file  = port_file.string() + ".tmp";

	/* A stale file from a crashed predecessor is replaced, never rewritten in place. */
	write_text(port_file, "stale\n");
	struct stat before{};
	CHECK(::stat(port_file.c_str(), &before) == 0, "stat of the stale port file");

	ServerOptions so = base_opts(model);
	so.port_file     = port_file.string();
	CinderServer srv;
	std::string  err;
	CHECK(srv.start(so, &err) == 0, err);
	const uint16_t port = srv.bound_port();
	CHECK(port > 0u, "ephemeral bound_port must be > 0");

	/* Published as soon as the socket listens, i.e. before the model finishes loading. */
	CHECK(fs::exists(port_file), "the port file must exist once start() returns");
	CHECK(read_file(port_file) == std::to_string(port) + "\n", "port file content: '" + read_file(port_file) + "'");
	struct stat after{};
	CHECK(::stat(port_file.c_str(), &after) == 0, "stat of the port file");
	CHECK((after.st_mode & 0777) == 0600, "port file must be owner-only (0600)");
	CHECK(after.st_ino != before.st_ino, "the port file must be swapped in by rename, not rewritten in place");
	CHECK(!fs::exists(tmp_file), "no temp file may be left behind");

	/* A supervisor that only knows the file reaches the server through it. */
	CHECK(srv.wait_ready(20000u, &err) == 0, err);
	const int advertised = std::atoi(read_file(port_file).c_str());
	CHECK(advertised == static_cast<int>(port) && health(static_cast<uint16_t>(advertised)).status == "ok",
	      "the advertised port must serve /health");

	/* A second server that fails to bind must not delete the first one's port file. */
	{
		ServerOptions clash = so;
		clash.port          = port;
		CinderServer second;
		std::string  err2;
		CHECK(second.start(clash, &err2) != 0, "binding an address that is already listening must fail");
		CHECK(read_file(port_file) == std::to_string(port) + "\n",
		      "a server that never started must not touch the port file: '" + read_file(port_file) + "'");
	}

	srv.stop();
	CHECK(!fs::exists(port_file), "stop() must remove the port file");
	CHECK(!fs::exists(tmp_file), "stop() must leave no temp file");

	/* A successor handed the same --port-file may swap in its own before this server stops: stop() leaves it alone. */
	{
		CinderServer predecessor;
		std::string  err4;
		CHECK(start_ready(predecessor, so, err4), err4);
		CHECK(fs::exists(port_file), "the predecessor publishes its port file");
		const fs::path successor_file = dir / "successor.port";
		write_text(successor_file, "4242\n");
		fs::rename(successor_file, port_file);
		stop_or_exit(predecessor, "port file replaced by a successor");
		CHECK(read_file(port_file) == "4242\n",
		      "stop() must not remove a port file another server swapped in: '" + read_file(port_file) + "'");
		fs::remove(port_file);
	}

	/* A port file that cannot be written fails start(): a supervisor would otherwise wait on it forever. */
	ServerOptions bad = base_opts(model);
	bad.port_file     = (scratch / "no-such-dir" / "child.port").string();
	CinderServer unwritable;
	std::string  err3;
	CHECK(unwritable.start(bad, &err3) != 0, "an unwritable --port-file must fail start()");
	CHECK(err3.find("port file") != std::string::npos, "the error must name the port file: '" + err3 + "'");
	std::printf("[PASS] port_file (atomic 0600 publish after listen, untouched by a failed start, removed on stop, "
		    "a successor's file kept, unwritable path fails)\n");
}

void test_unix_socket_server(const fs::path &model)
{
	/* sun_path is ~104 bytes: keep the socket under /tmp instead of the long per-user temp directory. */
	char tmpl[] = "/tmp/cinder_srv_XXXXXX";
	char *dir = ::mkdtemp(tmpl);
	CHECK(dir != nullptr, "mkdtemp for the unix socket directory");
	struct DirGuard {
		std::string d;
		~DirGuard()
		{
			std::error_code ec;
			fs::remove_all(d, ec);
		}
	} guard{dir};
	const std::string sock = std::string(dir) + "/serve.sock";

	/* --port-file publishes a TCP port: it has no meaning for a unix: listener and is rejected up front. */
	{
		ServerOptions bad = base_opts(model);
		bad.host = "unix:" + sock;
		bad.port_file = std::string(dir) + "/serve.port";
		CinderServer rejected;
		std::string err0;
		CHECK(rejected.start(bad, &err0) == -EINVAL,
		      "unix: + --port-file must fail with -EINVAL: " + err0);
		CHECK(err0.find("--port-file") != std::string::npos,
		      "the error must name --port-file: '" + err0 + "'");
		CHECK(!fs::exists(sock) && !fs::exists(bad.port_file),
		      "a rejected start must create no socket or port file");
	}

	ServerOptions so = base_opts(model);
	so.host = "unix:" + sock;
	CinderServer srv;
	std::string err;
	CHECK(start_ready(srv, so, err), err);
	CHECK(srv.bound_port() == 0u, "an AF_UNIX listener has no TCP port");
	CHECK(srv.bound_unix_path() == sock, "bound_unix_path() must report the socket path");
	struct stat st = {};
	CHECK(::lstat(sock.c_str(), &st) == 0 && S_ISSOCK(st.st_mode),
	      "the socket file must exist");
	CHECK((st.st_mode & 0777) == 0600, "the unix socket must be owner-only (0600)");

	const HttpResult h = call_unix(sock, "GET", "/health");
	CHECK(h.status == 200 && h.body.find("\"status\":\"ok\"") != std::string::npos,
	      "/health over AF_UNIX: " + h.head + " " + h.body.substr(0u, 200u));
	const HttpResult m = call_unix(sock, "GET", "/v1/models");
	CHECK(m.status == 200 && m.body.find("idle-q35") != std::string::npos,
	      "/v1/models over AF_UNIX: " + m.head + " " + m.body.substr(0u, 200u));
	const HttpResult c = call_unix(sock, "POST", "/v1/chat/completions", kChatBody);
	CHECK(c.status == 200 && c.body.find("\"object\":\"chat.completion\"") != std::string::npos,
	      "/v1/chat/completions over AF_UNIX: " + c.head + " " + c.body.substr(0u, 200u));

	/* A second server must not steal a live socket, nor unlink it when its own start() fails. */
	{
		CinderServer second;
		std::string err2;
		CHECK(second.start(so, &err2) != 0, "binding a live unix socket must fail");
		CHECK(call_unix(sock, "GET", "/health").status == 200,
		      "the live server must survive a clashing start");
	}

	srv.stop();
	CHECK(::lstat(sock.c_str(), &st) != 0 && errno == ENOENT,
	      "stop() must unlink the unix socket");
	CHECK(srv.bound_unix_path().empty(), "bound_unix_path() must be empty after stop()");
	std::printf("[PASS] unix_socket_server (0600 AF_UNIX listener serves health/models/chat, "
	            "--port-file rejected, "
	            "live socket protected, unlinked on stop)\n");
}

void test_memory_release_lifecycle(const fs::path &model, const fs::path &scratch)
{
	const std::string key       = "idle-release-key-01";
	const std::string auth      = "Authorization: Bearer " + key + "\r\n";
	const fs::path    port_file = scratch / "lifecycle.port";

	ServerOptions so = base_opts(model);
	so.api_key       = key;
	so.port_file     = port_file.string();
	CinderServer srv;
	std::string  err;
	CHECK(start_ready(srv, so, err), err);
	const uint16_t port = srv.bound_port();
	const fs::path weights = model / "model.safetensors";
	CHECK(json_str(parse_json(call(port, "GET", "/health").body).find("mode")) == exec_mode_name(g_exec_mode),
	      "the scenarios must run on the backend that was asked for");

	/* 1. Resident: a generation, and the same request again is served from the prefix cache. */
	const HttpResult cold = chat(port, auth);
	CHECK(cold.status == 200, "chat while resident: " + cold.head);
	const std::string cold_text = chat_text(cold);
	CHECK(cached_tokens(cold) == 0, "the first request cannot hit the prefix cache");
	const HttpResult warm = chat(port, auth);
	CHECK(warm.status == 200 && cached_tokens(warm) > 0, "the repeated request must hit the prefix cache");
	CHECK(chat_text(warm) == cold_text, "a prefix-cache hit must not change the answer");
	CHECK(file_is_mapped(weights), "a resident engine has its weights mapped");

	/* 2. The release endpoint is behind the API key; a refused call leaves the engine resident. */
	CHECK(release(port).status == 401, "release without a key must be 401");
	CHECK(release(port, "Authorization: Bearer wrong-key\r\n").status == 401, "release with a wrong key must be 401");
	CHECK(health(port).status == "ok", "an unauthenticated release must not release anything");
	CHECK(call(port, "GET", "/v1/memory/release", "", auth).status == 405, "GET /v1/memory/release must be 405");

	/* 3. With the key it releases. */
	const HttpResult rel = release(port, auth);
	CHECK(rel.status == 200, "authorized release: " + rel.head + " " + rel.body);
	CHECK(rel.head.find("application/json") != std::string::npos, "release replies with JSON");
	CHECK(json_str(parse_json(rel.body).find("status")) == "released", "release body: " + rel.body);

	/* 4. Dormant, as seen from the outside. /health stays public; the model stays advertised. */
	const Health h = health(port);
	CHECK(h.code == 200 && h.status == "dormant" && h.model == "idle-q35",
	      "/health while dormant: " + std::to_string(h.code) + " '" + h.status + "' '" + h.model + "'");
	CHECK(health(port, "/v1/health").status == "dormant", "/v1/health while dormant");
	CHECK(status_phase(port, auth) == "dormant", "/v1/status phase while dormant: " + status_phase(port, auth));
	const HttpResult models = call(port, "GET", "/v1/models", "", auth);
	CHECK(models.status == 200 && models.body.find("idle-q35") != std::string::npos,
	      "a dormant model must stay advertised, it reloads on demand: " + models.body);
	CHECK(call(port, "GET", "/metrics", "", auth).status == 200, "/metrics while dormant");
	CHECK(health(port).status == "dormant", "read-only endpoints must not wake the engine");
	CHECK(!file_is_mapped(weights), "a dormant engine must have released its weights: the model file is still mapped");

	/* 5. Releasing a dormant server is idempotent. */
	const HttpResult again = release(port, auth);
	CHECK(again.status == 200 && json_str(parse_json(again.body).find("status")) == "released",
	      "release while dormant: " + again.head + " " + again.body);

	/* 6. The next request reloads transparently, into a rebuilt engine: same answer, empty prefix cache. */
	const HttpResult reloaded = chat(port, auth);
	CHECK(reloaded.status == 200, "chat while dormant: " + reloaded.head + " " + reloaded.body);
	CHECK(chat_text(reloaded) == cold_text, "the reloaded engine must answer exactly as before");
	CHECK(cached_tokens(reloaded) == 0, "a reloaded engine starts with an empty prefix cache");
	CHECK(health(port).status == "ok", "/health after the wake: " + health(port).status);
	CHECK(file_is_mapped(weights), "a reloaded engine maps its weights again");
	CHECK(wait_until(5000, [&]() { return status_phase(port, auth) == "idle"; }),
	      "/v1/status phase after the wake: " + status_phase(port, auth));
	const HttpResult rewarmed = chat(port, auth);
	CHECK(rewarmed.status == 200 && cached_tokens(rewarmed) > 0, "the prefix cache works again after a reload");

	/* 7. stop() while dormant is clean and removes the port file. */
	CHECK(release(port, auth).status == 200, "release before stop");
	CHECK(fs::exists(port_file), "the port file stays while the server is dormant");
	stop_or_exit(srv, "dormant");
	CHECK(!fs::exists(port_file), "stop() while dormant must remove the port file");
	std::printf("[PASS] memory_release_lifecycle (401/405, 200 released, dormant health/status/models, idempotent, "
		    "reload with a rebuilt engine, stop while dormant)\n");
}

/* Fake power backend with a clock that only moves when the test advances it: the keep-awake grace window is
 * deterministic and a held assertion survives until the clock passes the release deadline. */
struct FakePower {
	std::atomic<int> acquires{0};
	std::atomic<int> releases{0};
	std::atomic<int64_t> clock{1000};
	std::mutex mu;
	std::string last_reason;

	KeepAwakeOps ops()
	{
		KeepAwakeOps o;
		o.acquire = [this](std::string_view reason, uint32_t &out_id, std::string *) {
			{
				std::lock_guard<std::mutex> lk(mu);
				last_reason.assign(reason);
			}
			out_id = 700u + static_cast<uint32_t>(++acquires);
			return true;
		};
		o.release = [this](uint32_t) { ++releases; };
		o.now_ms = [this] { return clock.load(); };
		return o;
	}
};

/* data[0].cinder.status.keep_awake_active of GET /v1/status: -1 when absent or not a bool. */
int status_keep_awake(uint16_t port)
{
	const JsonValue j = parse_json(call(port, "GET", "/v1/status").body);
	const JsonValue *v = status_field(j, "keep_awake_active");
	return (v && v->is_bool()) ? (v->as_bool() ? 1 : 0) : -1;
}

/* cinder_serve_keep_awake_active of GET /metrics: -1 when the gauge is missing. */
int metrics_keep_awake(uint16_t port)
{
	const std::string body = call(port, "GET", "/metrics").body;
	if (body.find("# TYPE cinder_serve_keep_awake_active gauge\n") == std::string::npos)
		return -1;
	if (body.find("\ncinder_serve_keep_awake_active 1\n") != std::string::npos)
		return 1;
	if (body.find("\ncinder_serve_keep_awake_active 0\n") != std::string::npos)
		return 0;
	return -1;
}

void test_keep_awake_lifecycle(const fs::path &model)
{
	/* Enabled: nothing idle or dormant holds the assertion; requests do, through the grace window. */
	{
		FakePower power;
		ServerOptions so = base_opts(model);
		so.keep_awake = true;
		so.keep_awake_grace_ms = 60u;
		so.keep_awake_ops = power.ops();
		CinderServer srv;
		std::string err;
		CHECK(start_ready(srv, so, err), err);
		const uint16_t port = srv.bound_port();

		CHECK(status_keep_awake(port) == 0,
		      "an idle server reports keep_awake_active=false");
		CHECK(metrics_keep_awake(port) == 0,
		      "an idle server exports cinder_serve_keep_awake_active 0");
		CHECK(call(port, "GET", "/health").status == 200 &&
		              call(port, "GET", "/v1/models").status == 200,
		      "read-only endpoints answer");
		CHECK(power.acquires == 0,
		      "health, models, status and metrics never take the assertion");

		CHECK(release(port).status == 200 && health(port).status == "dormant",
		      "release into dormant");
		CHECK(status_keep_awake(port) == 0 && metrics_keep_awake(port) == 0,
		      "a dormant server holds nothing");
		CHECK(power.acquires == 0,
		      "dormant status and metrics polling never take the assertion");

		/* A request wakes the engine, generates, and leaves the assertion held during the grace window. */
		const HttpResult c = chat(port);
		CHECK(c.status == 200, "chat after the wake: " + c.head);
		CHECK(power.acquires == 1, "one active request takes one assertion");
		CHECK(status_keep_awake(port) == 1,
		      "status reports keep_awake_active=true right after a request");
		CHECK(metrics_keep_awake(port) == 1,
		      "metrics export cinder_serve_keep_awake_active 1 during grace");
		{
			std::lock_guard<std::mutex> lk(power.mu);
			CHECK(power.last_reason == "Cinder inference server (idle-q35)",
			      "assertion reason: " + power.last_reason);
		}

		/* A second kind of request inside the grace window reuses the same assertion. */
		const HttpResult e = call(port, "POST", "/v1/embeddings",
		                          R"({"model":"idle-q35","input":"abcdef"})");
		CHECK(e.status == 200, "embeddings: " + e.head);
		CHECK(power.acquires == 1 && power.releases == 0,
		      "back-to-back requests do not churn the assertion");

		power.clock += 61;
		CHECK(wait_until(5000, [&]() { return power.releases == 1; }),
		      "the assertion is released after grace expiry");
		CHECK(status_keep_awake(port) == 0, "status false after grace expiry");
		CHECK(metrics_keep_awake(port) == 0, "metric 0 after grace expiry");

		/* A later request takes a fresh assertion. */
		CHECK(chat(port).status == 200, "chat after expiry");
		CHECK(power.acquires == 2 && status_keep_awake(port) == 1,
		      "a new active request re-acquires");
		stop_or_exit(srv, "keep-awake enabled");
		CHECK(power.releases == 2, "stop() releases a held assertion immediately");
	}

	/* --no-keep-awake: never acquires, still reports false. */
	{
		FakePower power;
		ServerOptions so = base_opts(model);
		so.keep_awake = false;
		so.keep_awake_grace_ms = 60u;
		so.keep_awake_ops = power.ops();
		CinderServer srv;
		std::string err;
		CHECK(start_ready(srv, so, err), err);
		const uint16_t port = srv.bound_port();
		CHECK(chat(port).status == 200, "chat with keep-awake disabled");
		CHECK(power.acquires == 0, "a disabled server never takes the assertion");
		CHECK(status_keep_awake(port) == 0 && metrics_keep_awake(port) == 0,
		      "a disabled server reports false / 0");
		srv.stop();
	}
	std::printf("[PASS] keep_awake_lifecycle (idle/dormant hold nothing, request holds through "
	            "grace, expiry releases, "
	            "disabled never acquires)\n");
}

void test_wake_on_every_inference_endpoint(const fs::path &model)
{
	CinderServer srv;
	std::string  err;
	CHECK(start_ready(srv, base_opts(model), err), err);
	const uint16_t port = srv.bound_port();

	struct Endpoint {
		const char *path;
		std::string body;
		const char *needle;
	};
	const Endpoint endpoints[] = {
		{"/v1/chat/completions", kChatBody, "\"object\":\"chat.completion\""},
		{"/v1/completions", R"({"model":"idle-q35","prompt":"abc","max_tokens":3,"temperature":0})", "\"object\":\"text_completion\""},
		{"/v1/embeddings", R"({"model":"idle-q35","input":"abcdef"})", "\"object\":\"embedding\""},
		{"/v1/messages", R"({"model":"idle-q35","max_tokens":4,"messages":[{"role":"user","content":"abc"}]})", "\"type\":\"message\""},
		{"/v1/responses", R"({"model":"idle-q35","max_output_tokens":8,"temperature":0,"input":"abc"})", "\"object\":\"response\""},
	};
	for (const Endpoint &e : endpoints) {
		CHECK(release(port).status == 200, std::string("release before ") + e.path);
		CHECK(health(port).status == "dormant", std::string("dormant before ") + e.path);
		const HttpResult r = call(port, "POST", e.path, e.body);
		CHECK(r.status == 200 && r.body.find(e.needle) != std::string::npos,
		      std::string(e.path) + " must reload the engine and be served: " + r.head + " " + r.body.substr(0u, 200u));
		CHECK(health(port).status == "ok", std::string(e.path) + " must leave the engine resident");
	}
	srv.stop();
	std::printf("[PASS] wake_on_every_inference_endpoint (chat, completions, embeddings, messages, responses reload a dormant engine)\n");
}

/* A dispatch silent for longer than --gpu-watchdog-sec degrades the server: /health, /v1/status and /metrics say so,
 * inference is refused rather than queued behind the wedged worker, and --gpu-watchdog-exit asks for exit status 75. */
void test_gpu_watchdog_degraded_and_exit(const fs::path &model)
{
	std::atomic<int> exit_calls{0};
	std::atomic<int> exit_code{-1};
	ServerOptions so = base_opts(model);
	so.idle_release_sec = 1u;
	so.gpu_watchdog_sec = 1u;
	so.gpu_watchdog_poll_ms = 25u;
	so.gpu_watchdog_exit = true;
	so.gpu_watchdog_exit_fn = [&](int code) {
		exit_code.store(code);
		exit_calls.fetch_add(1);
	};

	CinderServer srv;
	std::string err;
	CHECK(start_ready(srv, so, err), err);
	const uint16_t port = srv.bound_port();

	{
		const JsonValue j = parse_json(call(port, "GET", "/v1/status").body);
		const JsonValue *en = status_field(j, "watchdog_enabled");
		const JsonValue *to = status_field(j, "watchdog_timeout_sec");
		const JsonValue *tr = status_field(j, "watchdog_tripped");
		CHECK(en && en->is_bool() && en->as_bool(),
		      "the watchdog must be reported enabled");
		CHECK(to && to->as_int() == 1, "the configured timeout must be reported");
		CHECK(tr && tr->is_bool() && !tr->as_bool(),
		      "a healthy server must not report a trip");
	}
	CHECK(chat(port).status == 200, "a healthy server must serve inference");
	CHECK(exit_calls.load() == 0, "no trip while dispatches keep making progress");

	/* Park the worker inside an exclusive engine task, well past the 1 s timeout, until the checks are done. */
	std::atomic<bool> stall_release{false};
	std::thread staller([&]() {
		std::string terr;
		(void)srv.run_engine_task(
			[&](DualGpuEngine &, std::string *) -> int {
				for (int i = 0; i < 300 && !stall_release.load(); ++i)
					usleep(50000);
				return 0;
			},
			&terr);
	});
	struct StallGuard {
		std::atomic<bool> &release;
		std::thread &t;
		~StallGuard()
		{
			release.store(true);
			if (t.joinable())
				t.join();
		}
	} stall_guard{stall_release, staller};

	CHECK(wait_until(10000, [&]() { return exit_calls.load() > 0; }),
	      "the watchdog must trip on a stalled dispatch");
	CHECK(exit_code.load() == 75, "--gpu-watchdog-exit must exit with status 75");

	{
		const HttpResult r = call(port, "GET", "/health");
		const JsonValue j = parse_json(r.body);
		CHECK(r.status == 503, "/health must be 503 while degraded: " + r.head);
		CHECK(json_str(j.find("status")) == "degraded", "/health status: " + r.body);
		CHECK(json_str(j.find("model")) == "idle-q35",
		      "/health names the model: " + r.body);
		CHECK(json_str(j.find("error")).find("gpu watchdog tripped") != std::string::npos,
		      "/health explains the trip: " + r.body);
	}
	{
		const JsonValue j = parse_json(call(port, "GET", "/v1/status").body);
		CHECK(json_str(status_field(j, "phase")) == "degraded", "/v1/status phase");
		const JsonValue *tr = status_field(j, "watchdog_tripped");
		const JsonValue *tt = status_field(j, "watchdog_trips_total");
		const JsonValue *st = status_field(j, "watchdog_stall_ms");
		CHECK(tr && tr->is_bool() && tr->as_bool(), "/v1/status must report the trip");
		CHECK(tt && tt->as_int() == 1, "exactly one trip per stalled dispatch");
		CHECK(st && st->as_int() >= 1000, "the stall must be at least the timeout");
		CHECK(json_str(status_field(j, "watchdog_op")) == "exclusive",
		      "the stalled op must be named");
	}
	{
		const HttpResult r = call(port, "GET", "/metrics");
		CHECK(r.body.find("# TYPE cinder_serve_watchdog_trips_total counter") !=
		              std::string::npos,
		      "trips TYPE line");
		CHECK(r.body.find("cinder_serve_watchdog_trips_total 1\n") != std::string::npos,
		      "trips counter value");
		CHECK(r.body.find("# TYPE cinder_serve_watchdog_tripped gauge") !=
		              std::string::npos,
		      "tripped TYPE line");
		CHECK(r.body.find("cinder_serve_watchdog_tripped 1\n") != std::string::npos,
		      "tripped gauge value");
	}
	{
		/* Refused outright, not queued behind the wedged worker. */
		const HttpResult r = chat(port);
		CHECK(r.status == 503 && r.body.find("server degraded") != std::string::npos,
		      "inference must be refused while degraded: " + r.head + " " +
		              r.body.substr(0u, 200u));
		CHECK(call(port, "POST", "/v1/embeddings", R"({"model":"idle-q35","input":"abc"})")
		                      .status == 503,
		      "embeddings must be refused while degraded");
		CHECK(release(port).status == 503, "a degraded server must not be released");
	}

	/* The dispatch comes back: let the 1 s idle_release_sec window elapse while degraded to
	 * confirm the server stays sticky degraded without unloading or counting the trip twice. */
	stall_release.store(true);
	staller.join();
	usleep(1500000);
	CHECK(health(port).status == "degraded" && health(port).code == 503,
	      "degraded is sticky until restart");
	CHECK(chat(port).status == 503,
	      "inference stays refused after the stalled dispatch returns");
	CHECK(exit_calls.load() == 1, "the exit hook runs once per trip");
	{
		const JsonValue j = parse_json(call(port, "GET", "/v1/status").body);
		const JsonValue *tt = status_field(j, "watchdog_trips_total");
		CHECK(tt && tt->as_int() == 1, "trip counter is monotonic");
	}
	stop_or_exit(srv, "gpu watchdog degraded");
	std::printf("[PASS] gpu_watchdog_degraded_and_exit (503 degraded health, status, metrics, "
	            "refused inference, exit 75)\n");
}

void test_concurrent_requests_share_one_wake(const fs::path &model)
{
	CinderServer srv;
	std::string  err;
	CHECK(start_ready(srv, base_opts(model), err), err);
	const uint16_t port = srv.bound_port();
	const std::string expected = chat_text(chat(port));
	CHECK(!expected.empty() || chat(port).status == 200, "baseline chat");

	for (int round = 0; round < 3; round++) {
		CHECK(release(port).status == 200, "release before the concurrent wake");
		constexpr size_t        kN = 6u;
		std::vector<HttpResult> results(kN);
		std::vector<std::thread> ths;
		for (size_t i = 0u; i < kN; i++)
			ths.emplace_back([&, i]() { results[i] = chat(port); });
		for (auto &t : ths)
			t.join();
		for (size_t i = 0u; i < kN; i++) {
			CHECK(results[i].status == 200,
			      "request " + std::to_string(i) + " racing the wake: " + results[i].head + " " + results[i].body);
			CHECK(chat_text(results[i]) == expected, "request " + std::to_string(i) + " answered differently after the wake");
		}
		CHECK(health(port).status == "ok", "resident after the concurrent wake");
	}
	srv.stop();
	std::printf("[PASS] concurrent_requests_share_one_wake (6 requests racing a reload are all served, 3 rounds)\n");
}

/* Sends raw_req on a fresh connection and returns the socket, whose reads time out after 60 s; -1 if it cannot connect. */
int open_request(uint16_t port, const std::string &raw_req)
{
	int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return -1;
	struct sockaddr_in sa{};
	sa.sin_family = AF_INET;
	sa.sin_port   = htons(port);
	inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
	if (::connect(fd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) != 0) {
		::close(fd);
		return -1;
	}
	struct timeval tv{};
	tv.tv_sec = 60;
	(void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
	(void)::send(fd, raw_req.data(), raw_req.size(), 0);
	return fd;
}

int open_stream(uint16_t port, const std::string &body)
{
	return open_request(port, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
				  "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
}

bool recv_until(int fd, std::string &acc, const char *needle)
{
	char buf[4096];
	while (acc.find(needle) == std::string::npos) {
		ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		if (n <= 0)
			return false;
		acc.append(buf, static_cast<size_t>(n));
	}
	return true;
}

void test_release_refused_while_generating(const fs::path &model)
{
	ServerOptions so      = base_opts(model);
	so.engine.context_len = 2048u;
	CinderServer srv;
	std::string  err;
	CHECK(start_ready(srv, so, err), err);
	const uint16_t port = srv.bound_port();

	/* A generation that is still streaming must refuse the release (409) and run to completion unharmed. If the
	 * stream finishes before the release lands (the release then succeeds), retry with a longer generation. */
	bool refused = false;
	for (uint32_t max_tokens : {600u, 1200u, 1900u}) {
		const std::string body =
			R"({"model":"idle-q35","messages":[{"role":"user","content":"abc"}],"max_tokens":)" +
			std::to_string(max_tokens) + R"(,"temperature":0,"stream":true})";
		const int fd = open_stream(port, body);
		CHECK(fd >= 0, "connect for the streaming request");
		std::string acc;
		CHECK(recv_until(fd, acc, "chat.completion.chunk"), "the stream must start: " + acc.substr(0u, 200u));
		const HttpResult rel = release(port);
		if (rel.status == 409) {
			refused = true;
			CHECK(rel.body.find("requests are active") != std::string::npos, "409 body: " + rel.body);
			CHECK(rel.head.find("application/json") != std::string::npos, "409 replies with JSON");
			CHECK(health(port).status == "ok", "a refused release must leave the engine resident");
			CHECK(recv_until(fd, acc, "data: [DONE]"), "the in-flight stream must finish after a refused release");
			::close(fd);
			break;
		}
		::close(fd);
		CHECK(rel.status == 200, "release against a finished stream: " + rel.head);
	}
	CHECK(refused, "could not keep a generation running long enough to observe the 409");

	/* Once nothing is generating, the release goes through. */
	CHECK(wait_until(10000, [&]() { return status_phase(port) == "idle"; }), "idle after the stream: " + status_phase(port));
	const HttpResult rel = release(port);
	CHECK(rel.status == 200 && health(port).status == "dormant", "release when idle: " + rel.head + " " + rel.body);
	srv.stop();
	std::printf("[PASS] release_refused_while_generating (409 mid-stream, stream completes, release succeeds once idle)\n");
}

/*
 * Scope across a release cycle. Engine-reading Scope routes refuse while dormant, without waking the engine, and serve
 * again once it is back. The live stream connects while dormant, sees the traced request that wakes the engine, and
 * never pins it: the engine is released again with the subscriber still attached.
 */
void test_scope_across_dormant_cycle(const fs::path &model)
{
	CinderServer srv;
	std::string  err;
	CHECK(start_ready(srv, base_opts(model), err), err);
	const uint16_t port = srv.bound_port();
	CHECK(call(port, "GET", "/scope/api/status").status == 200, "/scope/api/status while resident");

	CHECK(release(port).status == 200, "release before the dormant scope checks");
	const HttpResult dormant_status = call(port, "GET", "/scope/api/status");
	CHECK(dormant_status.status == 503, "/scope/api/status while dormant: " + dormant_status.head);
	CHECK(health(port).status == "dormant", "an engine-reading scope route must not wake the engine");

	const int   live = open_request(port, "GET /scope/api/live?client=wake-watch HTTP/1.1\r\nHost: localhost\r\n\r\n");
	std::string acc;
	CHECK(live >= 0 && recv_until(live, acc, "text/event-stream") && acc.rfind("HTTP/1.1 200", 0u) == 0u,
	      "the live stream must open while dormant: " + acc.substr(0u, 200u));
	CHECK(health(port).status == "dormant", "a live subscriber must not wake the engine");

	const HttpResult woke = chat(port, "X-Scope-Trace: on\r\nX-Scope-Trace-Client: wake-watch\r\n");
	CHECK(woke.status == 200, "the traced chat must wake the engine: " + woke.head + " " + woke.body);
	CHECK(recv_until(live, acc, "\"type\":\"start\"") && recv_until(live, acc, "\"type\":\"end\""),
	      "the live subscriber must see the request that woke the engine: " + acc.substr(0u, 400u));
	CHECK(call(port, "GET", "/scope/api/status").status == 200, "/scope/api/status after the wake");

	const HttpResult again = release(port);
	CHECK(again.status == 200 && health(port).status == "dormant",
	      "an attached live subscriber must not keep the engine from being released: " + again.head);
	stop_or_exit(srv, "live scope subscriber attached while dormant");
	::close(live);
	std::printf("[PASS] scope_across_dormant_cycle (status 503 while dormant without waking, live stream opens while "
		    "dormant and sees the waking request, never pins the engine)\n");
}

/* outcome of job_id in GET /scope/api/jobs ("" while it runs or when it is not listed). */
std::string scope_job_outcome(uint16_t port, const std::string &job_id)
{
	const JsonValue  j    = parse_json(call(port, "GET", "/scope/api/jobs").body);
	const JsonValue *jobs = j.find("jobs");
	if (!jobs || !jobs->is_array())
		return "";
	for (const JsonValue &b : jobs->as_array()) {
		if (json_str(b.find("job")) == job_id)
			return json_str(b.find("outcome"));
	}
	return "";
}

/*
 * A multi-step Scope job holds no engine lease between its steps (tokenizing, saving), yet releasing the engine would
 * cancel it. While it runs POST /v1/memory/release is refused with 409; the job then finishes untouched.
 */
void test_scope_job_blocks_release(const fs::path &model, const fs::path &scratch)
{
	const fs::path corpus = scratch / "lens-corpus.txt";
	std::string    text;
	for (int i = 0; i < 20000; i++)
		text += "the quick brown fox jumps over the lazy dog " + std::to_string(i) + "\n";
	write_text(corpus, text);

	CinderServer srv;
	std::string  err;
	CHECK(start_ready(srv, base_opts(model), err), err);
	const uint16_t port = srv.bound_port();

	const HttpResult started = call(port, "POST", "/scope/api/lens/learn",
					R"({"source":")" + corpus.string() +
						R"(","windows":8,"window_tokens":64,"fresh":true})");
	CHECK(started.status == 202, "lens learn must start: " + started.head + " " + started.body);
	const std::string job_id = json_str(parse_json(started.body).find("job"));

	/* Releases are refused while the job runs; the first one that goes through marks its end. */
	int         refused  = 0;
	std::string refusal;
	const bool  released = wait_until(120000, [&]() {
		const HttpResult rel = release(port);
		if (rel.status == 409 && refused++ == 0)
			refusal = rel.body;
		return rel.status == 200;
	});
	CHECK(released, "the release must go through once the scope job is over");
	CHECK(refused > 0, "a release issued while the scope job runs must be refused (409)");
	CHECK(refusal.find("requests are active") != std::string::npos, "409 body: " + refusal);

	/* /scope/api/jobs reads the engine: bring it back to read the job's outcome. */
	CHECK(chat(port).status == 200, "wake after the scope job");
	const std::string outcome = scope_job_outcome(port, job_id);
	CHECK(outcome == "done", "the scope job must run to completion, not be cancelled by a release: '" + outcome + "'");
	srv.stop();
	std::printf("[PASS] scope_job_blocks_release (409 while a lens learn job runs, the job completes, release after)\n");
}

void test_idle_release_timer(const fs::path &model)
{
	/* The documented example: --idle-release 1, then no traffic. */
	{
		ServerOptions so    = base_opts(model);
		so.idle_release_sec = 1u;
		CinderServer srv;
		std::string  err;
		CHECK(start_ready(srv, so, err), err);
		const uint16_t port = srv.bound_port();
		const fs::path weights = model / "model.safetensors";

		const HttpResult first = chat(port);
		CHECK(first.status == 200, "chat before the idle limit: " + first.head);
		const std::string answer = chat_text(first);
		const auto        quiet_from = std::chrono::steady_clock::now();
		/* Monitoring is not activity: polling /v1/status and /metrics all the while must not keep the engine awake. */
		const bool released = wait_until(20000, [&]() {
			(void)call(port, "GET", "/v1/status");
			(void)call(port, "GET", "/metrics");
			return health(port).status == "dormant";
		});
		CHECK(released, "an idle server must release its engine even while monitoring polls it; /health: " +
				health(port).status);
		const auto released_after = std::chrono::duration_cast<std::chrono::milliseconds>(
						    std::chrono::steady_clock::now() - quiet_from).count();
		CHECK(released_after >= 700, "the engine must not be released before the idle limit; released after " +
					     std::to_string(released_after) + " ms");
		CHECK(status_phase(port) == "dormant", "/v1/status phase after the idle release");
		CHECK(!file_is_mapped(weights), "an idle-released engine must have unmapped its weights");

		const HttpResult woken = chat(port);
		CHECK(woken.status == 200 && chat_text(woken) == answer, "the request after an idle release is served: " + woken.head);
		CHECK(health(port).status == "ok", "resident after the wake");
		CHECK(file_is_mapped(weights), "a woken engine maps its weights again");
		CHECK(wait_for_health(port, "dormant", 20000), "the woken engine is released again once idle");
		srv.stop();
	}

	/* Traffic keeps the engine resident: requests more often than the limit never let it go dormant. */
	{
		ServerOptions so    = base_opts(model);
		so.idle_release_sec = 3u;
		CinderServer srv;
		std::string  err;
		CHECK(start_ready(srv, so, err), err);
		const uint16_t port = srv.bound_port();
		for (int i = 0; i < 9; i++) { /* ~4.5 s of traffic, well past the 3 s limit */
			CHECK(chat(port).status == 200, "chat under steady traffic");
			CHECK(health(port).status == "ok", "the engine must stay resident while requests keep arriving (round " +
							   std::to_string(i) + ")");
			usleep(500000);
		}
		CHECK(wait_for_health(port, "dormant", 20000), "release once the traffic stops");
		srv.stop();
	}
	std::printf("[PASS] idle_release_timer (--idle-release 1 releases and wakes; steady traffic never releases)\n");
}

/* Ollama keep_alive: lifecycle requests, idle-limit overrides and /api/ps expires_at. */
void test_ollama_keep_alive(const fs::path &model)
{
	const auto ps_expires = [](uint16_t port, bool &listed) {
		const JsonValue  j = parse_json(call(port, "GET", "/api/ps").body);
		const JsonValue *m = j.find("models");
		listed             = m && m->is_array() && !m->as_array().empty();
		return listed ? json_str(m->as_array()[0].find("expires_at")) : std::string();
	};
	const auto post = [](uint16_t port, const char *path, const std::string &body) {
		return call(port, "POST", path, body);
	};

	{
		ServerOptions so = base_opts(model);
		CinderServer  srv;
		std::string   err;
		CHECK(start_ready(srv, so, err), err);
		const uint16_t port = srv.bound_port();
		const fs::path weights = model / "model.safetensors";

		/* (a) empty generate with keep_alive 0 unloads a resident engine. */
		CHECK(health(port).status == "ok", "resident before the unload request");
		HttpResult r = post(port, "/api/generate", R"({"model":"idle-q35","keep_alive":0,"stream":false})");
		CHECK(r.status == 200, "empty generate keep_alive 0: " + r.head);
		CHECK(json_str(parse_json(r.body).find("done_reason")) == "unload", "done_reason unload: " + r.body);
		CHECK(wait_for_health(port, "dormant", 20000), "keep_alive 0 must release the engine");
		CHECK(!file_is_mapped(weights), "unloaded engine has unmapped its weights");

		/* (b) the same request while dormant answers without reloading. */
		r = post(port, "/api/generate", R"({"model":"idle-q35","keep_alive":0,"stream":false})");
		CHECK(r.status == 200 && json_str(parse_json(r.body).find("done_reason")) == "unload",
		      "unload while dormant: " + r.head + r.body);
		usleep(300000);
		CHECK(health(port).status == "dormant", "unloading a dormant engine must not wake it");

		/* (c) empty chat with keep_alive 10m wakes it and /api/ps reports an expiry. */
		r = post(port, "/api/chat", R"({"model":"idle-q35","keep_alive":"10m","stream":false})");
		CHECK(r.status == 200 && json_str(parse_json(r.body).find("done_reason")) == "load",
		      "preload with keep_alive 10m: " + r.head + r.body);
		CHECK(health(port).status == "ok", "resident after the preload");
		bool listed = false;
		std::string exp = ps_expires(port, listed);
		CHECK(listed && exp.size() >= 20u && exp[4] == '-' && exp[10] == 'T',
		      "/api/ps expires_at must be RFC 3339: '" + exp + "'");

		/* (f) a malformed keep_alive is a 400. */
		r = post(port, "/api/chat", R"({"model":"idle-q35","keep_alive":"bogus","stream":false})");
		CHECK(r.status == 400, "malformed keep_alive on empty chat: " + r.head);
		r = post(port, "/api/generate", R"({"model":"idle-q35","prompt":"hi","keep_alive":"bogus","stream":false})");
		CHECK(r.status == 400, "malformed keep_alive on generate: " + r.head);
		srv.stop();
	}

	/* (d) keep_alive -1 outlives --idle-release and has no expiry. */
	{
		ServerOptions so    = base_opts(model);
		so.idle_release_sec = 1u;
		CinderServer srv;
		std::string  err;
		CHECK(start_ready(srv, so, err), err);
		const uint16_t port = srv.bound_port();
		HttpResult     r = post(port, "/api/chat", R"({"model":"idle-q35","keep_alive":-1,"stream":false})");
		CHECK(r.status == 200, "preload keep_alive -1: " + r.head);
		usleep(2500000);
		CHECK(health(port).status == "ok", "keep_alive -1 must suppress the idle release");
		bool        listed = false;
		std::string exp    = ps_expires(port, listed);
		CHECK(listed && exp.empty(), "indefinite residency has no expires_at: '" + exp + "'");
		srv.stop();
	}

	/* (e) an ordinary chat with keep_alive 0 answers, then the engine goes dormant. */
	{
		CinderServer srv;
		std::string  err;
		CHECK(start_ready(srv, base_opts(model), err), err);
		const uint16_t port = srv.bound_port();
		const HttpResult r = post(port, "/api/chat",
		                          R"({"model":"idle-q35","messages":[{"role":"user","content":"def"}],"stream":false,"keep_alive":0,"options":{"num_predict":4,"temperature":0}})");
		CHECK(r.status == 200, "chat with keep_alive 0: " + r.head + r.body);
		const JsonValue  j   = parse_json(r.body);
		const JsonValue *msg = dig(j, {"message", "content"});
		CHECK(msg && msg->is_string() && json_str(j.find("done_reason")) != "unload", "the reply is still produced: " + r.body);
		CHECK(wait_for_health(port, "dormant", 20000), "engine goes dormant after the keep_alive 0 reply");
		srv.stop();
	}
	std::printf("[PASS] ollama_keep_alive (unload/preload lifecycle, -1 and duration overrides, expires_at, 400 on malformed)\n");
}

void test_status_polling_races_release_cycle(const fs::path &model)
{
	CinderServer srv;
	std::string  err;
	CHECK(start_ready(srv, base_opts(model), err), err);
	const uint16_t port = srv.bound_port();

	std::atomic<bool>     stop_pollers{false};
	std::atomic<uint32_t> bad{0u};
	std::mutex            bad_mu;
	std::string           first_bad;
	auto poller = [&](const char *path) {
		const bool is_health = std::strcmp(path, "/health") == 0;
		while (!stop_pollers.load(std::memory_order_acquire)) {
			const HttpResult r = call(port, "GET", path);
			/* /health is 503 for the instants the engine is unloading or reloading; the rest never fail. */
			if (r.status == 200 || (is_health && r.status == 503))
				continue;
			bad.fetch_add(1u, std::memory_order_relaxed);
			std::lock_guard<std::mutex> lk(bad_mu);
			if (first_bad.empty())
				first_bad = std::string(path) + " -> " + std::to_string(r.status);
		}
	};
	std::vector<std::thread> pollers;
	for (const char *path : {"/v1/status", "/metrics", "/health", "/v1/models"})
		pollers.emplace_back(poller, path);

	uint32_t    released = 0u;
	bool        served   = true;
	std::string first_failure;
	for (int cycle = 0; cycle < 6; cycle++) {
		HttpResult rel;
		for (int attempt = 0; attempt < 100; attempt++) { /* a poll mid-flight can refuse a release; retry */
			rel = release(port);
			if (rel.status == 200)
				break;
			usleep(10000);
		}
		if (rel.status == 200)
			released++;
		const HttpResult c = chat(port);
		if (c.status != 200 && served) {
			served        = false;
			first_failure = c.head + " " + c.body;
		}
	}
	stop_pollers.store(true, std::memory_order_release);
	for (auto &t : pollers)
		t.join();

	CHECK(served, "every request must be served across the release / reload cycles: " + first_failure);
	CHECK(bad.load() == 0u, "status endpoints must never fail while the engine is released and reloaded: " + first_bad);
	CHECK(released >= 3u, "the cycles must actually release the engine, released " + std::to_string(released) + " of 6");
	srv.stop();
	std::printf("[PASS] status_polling_races_release_cycle (/v1/status, /metrics, /health, /v1/models polled through 6 release + reload cycles)\n");
}

void test_stop_during_wake(const fs::path &model)
{
	for (int i = 0; i < 4; i++) {
		CinderServer srv;
		std::string  err;
		CHECK(start_ready(srv, base_opts(model), err), err);
		const uint16_t port = srv.bound_port();
		CHECK(release(port).status == 200, "release before the wake");

		std::atomic<int> status{-1};
		std::thread      client([&]() { status.store(chat(port).status); });
		usleep(static_cast<useconds_t>(i) * 4000u); /* stop before, during and after the reload */
		stop_or_exit(srv, "while a request wakes the engine");
		client.join();
		const int s = status.load();
		CHECK(s == 200 || s == 503 || s == 0, "the request racing stop() ended with status " + std::to_string(s));
	}
	std::printf("[PASS] stop_during_wake (stop() never hangs while a request is reloading the engine)\n");
}

void test_requests_race_release_loop(const fs::path &model)
{
	CinderServer srv;
	std::string  err;
	CHECK(start_ready(srv, base_opts(model), err), err);
	const uint16_t port = srv.bound_port();

	std::atomic<bool>     done{false};
	std::atomic<uint32_t> chats_ok{0u}, chats_bad{0u}, releases_ok{0u}, other_bad{0u};
	std::mutex            note_mu;
	std::string           first_bad;
	auto note = [&](const std::string &what) {
		std::lock_guard<std::mutex> lk(note_mu);
		if (first_bad.empty())
			first_bad = what;
	};

	/* Two clients chat with short idle gaps while one thread releases in a tight loop and one polls the status
	 * endpoints: requests keep landing on an engine that is unloading, dormant, or reloading. */
	std::vector<std::thread> ths;
	for (uint32_t t = 0u; t < 2u; t++) {
		ths.emplace_back([&, t]() {
			std::mt19937 rng(100u + t);
			while (!done.load(std::memory_order_acquire)) {
				const HttpResult r = chat(port);
				if (r.status == 200) {
					chats_ok.fetch_add(1u);
				} else {
					chats_bad.fetch_add(1u);
					note("chat -> " + std::to_string(r.status) + " " + r.body.substr(0u, 120u));
				}
				usleep(rng() % 15000u);
			}
		});
	}
	ths.emplace_back([&]() {
		while (!done.load(std::memory_order_acquire)) {
			const HttpResult r = release(port);
			if (r.status == 200) {
				releases_ok.fetch_add(1u);
			} else if (r.status != 409) {
				other_bad.fetch_add(1u);
				note("release -> " + std::to_string(r.status) + " " + r.body.substr(0u, 120u));
			}
			usleep(3000);
		}
	});
	ths.emplace_back([&]() {
		while (!done.load(std::memory_order_acquire)) {
			for (const char *path : {"/v1/status", "/metrics", "/health", "/v1/models"}) {
				const HttpResult r = call(port, "GET", path);
				if (r.status != 200 && !(r.status == 503 && std::strcmp(path, "/health") == 0)) {
					other_bad.fetch_add(1u);
					note(std::string(path) + " -> " + std::to_string(r.status));
				}
			}
			usleep(1000);
		}
	});
	std::this_thread::sleep_for(std::chrono::seconds(4));
	done.store(true, std::memory_order_release);
	for (auto &t : ths)
		t.join();

	CHECK(chats_bad.load() == 0u, "every request racing a release must be served: " + first_bad);
	CHECK(other_bad.load() == 0u, "a release answers 200 or 409 and the status endpoints never fail: " + first_bad);
	CHECK(releases_ok.load() >= 2u, "the loop must actually release the engine, it did " + std::to_string(releases_ok.load()) + " times");
	CHECK(chats_ok.load() >= 10u, "the loop must actually serve requests, it served " + std::to_string(chats_ok.load()));
	stop_or_exit(srv, "after requests raced releases");
	std::printf("[PASS] requests_race_release_loop (%u requests served across %u releases, no failures)\n",
		    chats_ok.load(), releases_ok.load());
}

void test_failed_reload_is_reported(const fs::path &model, const fs::path &scratch)
{
	const fs::path  doomed = scratch / "doomed-model";
	std::error_code ec;
	fs::remove_all(doomed, ec);
	fs::copy(model, doomed, fs::copy_options::recursive, ec);
	CHECK(!ec, "copy of the tiny model: " + ec.message());

	CinderServer srv;
	std::string  err;
	CHECK(start_ready(srv, base_opts(doomed), err), err);
	const uint16_t port = srv.bound_port();
	CHECK(release(port).status == 200, "release before the weights vanish");
	fs::remove(doomed / "model.safetensors", ec); /* the weights vanish while the engine is dormant */
	CHECK(!ec, "removing the weights: " + ec.message());

	const HttpResult r = chat(port);
	CHECK(r.status == 503 && r.body.find("server not ready: ") != std::string::npos,
	      "a request whose reload fails is refused with the load error: " + r.head + " " + r.body);
	const Health h = health(port);
	CHECK(h.code == 500 && h.status == "error", "/health after a failed reload: " + std::to_string(h.code) + " '" + h.status + "'");
	CHECK(chat(port).status == 503, "a server whose reload failed keeps refusing requests");
	CHECK(release(port).status == 503, "a failed server has nothing to release");
	/* cinder-serve watches for exactly this to exit, so a supervisor restarts it. */
	std::string werr;
	CHECK(srv.wait_ready(1u, &werr) == -EIO && !werr.empty(), "wait_ready after a failed reload: '" + werr + "'");
	stop_or_exit(srv, "after a failed reload");
	std::printf("[PASS] failed_reload (the waiting request gets the load error, /health reports it, wait_ready fails)\n");
}

void test_persistent_prefix_cache_across_dormant_and_restart(const fs::path &model, const fs::path &scratch)
{
	const fs::path cpx_dir = scratch / "prefix_cache_ssd";
	std::error_code ec;
	fs::remove_all(cpx_dir, ec);

	auto make_chat_body = [](const char *user_msg) {
		return std::string("{\"model\":\"idle-q35\",\"max_tokens\":4,\"temperature\":0,\"messages\":["
				   "{\"role\":\"system\",\"content\":\"a b c d e f g h i j k l\"},"
				   "{\"role\":\"user\",\"content\":\"") +
		       user_msg + "\"}]}";
	};

	ServerOptions so = base_opts(model);
	so.engine.prefix_cache_disk_mb = 32u;
	so.engine.prefix_cache_dir     = cpx_dir.string();
	/* Keep default cache_history_spacing (512): hybrid exact-boundary anchor must still persist! */
	CinderServer srv1;
	std::string err;
	CHECK(start_ready(srv1, so, err), err);
	const uint16_t port1 = srv1.bound_port();

	const HttpResult r1 = call(port1, "POST", "/v1/chat/completions", make_chat_body("m n"));
	CHECK(r1.status == 200, "initial chat failed: " + r1.head + " " + r1.body);
	auto status_pc_field = [&](uint16_t p, const char *key) -> JsonValue {
		const HttpResult st = call(p, "GET", "/v1/status");
		if (st.status != 200)
			return JsonValue();
		const JsonValue  j    = parse_json(st.body);
		const JsonValue *data = j.find("data");
		if (!data || !data->is_array() || data->as_array().empty())
			return JsonValue();
		const JsonValue *v = dig(data->as_array()[0], {"cinder", "prefix_cache", key});
		return v ? *v : JsonValue();
	};
	auto reply_text = [&](const HttpResult &r) -> std::string {
		const JsonValue  j       = parse_json(r.body);
		const JsonValue *choices = j.find("choices");
		if (!choices || !choices->is_array() || choices->as_array().empty())
			return {};
		const JsonValue *c = dig(choices->as_array()[0], {"message", "content"});
		return (c && c->is_string()) ? c->as_string() : std::string();
	};

	{
		const JsonValue de = status_pc_field(port1, "disk_enabled");
		const JsonValue dw = status_pc_field(port1, "disk_writes");
		CHECK(de.is_bool() && de.as_bool(), "disk_enabled should be true");
		CHECK(dw.is_number() && dw.as_int() == 0, "spill-on-evict must do zero active-turn disk writes");
	}

	/* Release to dormant -> flushes dirty RAM checkpoints to SSD. */
	CHECK(release(port1).status == 200, "release failed");
	size_t cpx_files = 0u;
	for (const auto &entry : fs::recursive_directory_iterator(cpx_dir, ec)) {
		if (entry.is_regular_file() && entry.path().extension() == ".cpx")
			++cpx_files;
	}
	CHECK(cpx_files >= 1u, "expected flushed .cpx file(s) after entering dormant");

	/* 2. Wake from dormant with shared system prompt -> must hit SSD prefix cache! */
	const HttpResult r2 = call(port1, "POST", "/v1/chat/completions", make_chat_body("o p"));
	CHECK(r2.status == 200, "post-dormant chat failed: " + r2.head + " " + r2.body);
	CHECK(cached_tokens(r2) > 0, "expected cached_tokens > 0 after waking from dormant with SSD cache");
	{
		const JsonValue dh = status_pc_field(port1, "disk_hits");
		CHECK(dh.is_number() && dh.as_int() >= 1, "expected disk_hits >= 1 after dormant wake");

		const HttpResult met = call(port1, "GET", "/metrics");
		CHECK(met.status == 200, "/metrics failed");
		CHECK(met.body.find("cinder_serve_prefix_cache_disk_hits_total 1") != std::string::npos,
		      "missing cinder_serve_prefix_cache_disk_hits_total in /metrics: " + met.body);
		CHECK(met.body.find("cinder_serve_prefix_cache_disk_bytes ") != std::string::npos,
		      "missing cinder_serve_prefix_cache_disk_bytes in /metrics");
	}
	stop_or_exit(srv1, "after persistent cache dormant wake");

	/* 3. Fresh server restart on same cache dir -> must still hit SSD prefix cache! */
	CinderServer srv2;
	CHECK(start_ready(srv2, so, err), err);
	const uint16_t port2 = srv2.bound_port();
	const HttpResult r3 = call(port2, "POST", "/v1/chat/completions", make_chat_body("q r"));
	CHECK(r3.status == 200, "post-restart chat failed: " + r3.head + " " + r3.body);
	CHECK(cached_tokens(r3) > 0, "expected cached_tokens > 0 after full server restart");
	{
		const JsonValue dh = status_pc_field(port2, "disk_hits");
		CHECK(dh.is_number() && dh.as_int() >= 1, "expected disk_hits >= 1 after full server restart");
	}
	stop_or_exit(srv2, "after persistent cache restart");

	/* 4. Greedy output parity against a fresh disk-disabled server on the same prompt. */
	ServerOptions ref_so = base_opts(model);
	ref_so.engine.prefix_cache_slots   = 0u;
	ref_so.engine.prefix_cache_disk_mb = 0u;
	CinderServer srv_ref;
	CHECK(start_ready(srv_ref, ref_so, err), err);
	const HttpResult r_ref = call(srv_ref.bound_port(), "POST", "/v1/chat/completions", make_chat_body("q r"));
	CHECK(r_ref.status == 200, "reference chat failed");
	CHECK(reply_text(r3) == reply_text(r_ref),
	      "SSD-restored greedy output diverged from uncached reference");
	stop_or_exit(srv_ref, "after persistent cache parity ref");
	std::printf("[PASS] persistent_prefix_cache_across_dormant_and_restart (dormant flush, wake hit, restart hit, parity)\n");
}

void create_tiny_pure_qwen3_dir(const fs::path &dir)
{
	fs::create_directories(dir);
	const uint32_t V = 48u, D = 64u, FF = 64u, NH = 2u, NKV = 1u, HD = 32u;
	std::mt19937 rng(9001u);
	std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
	auto rvec = [&](size_t n) {
		std::vector<float> r(n);
		for (float &x : r)
			x = dist(rng);
		return r;
	};

	JsonValue cfg              = JsonValue::make_object();
	cfg["model_type"]          = "qwen3";
	cfg["vocab_size"]          = static_cast<int64_t>(V);
	cfg["num_hidden_layers"]   = 2;
	cfg["hidden_size"]         = static_cast<int64_t>(D);
	cfg["intermediate_size"]   = static_cast<int64_t>(FF);
	cfg["num_attention_heads"] = static_cast<int64_t>(NH);
	cfg["num_key_value_heads"] = static_cast<int64_t>(NKV);
	cfg["head_dim"]            = static_cast<int64_t>(HD);
	cfg["rms_norm_eps"]        = 1e-6;
	cfg["rope_theta"]          = 10000.0;
	cfg["tie_word_embeddings"] = true;
	write_text(dir / "config.json", json_stringify(cfg));

	JsonValue vocab = JsonValue::make_object();
	for (uint32_t i = 0u; i < V; ++i)
		vocab["t" + std::to_string(i)] = static_cast<int64_t>(i);
	JsonValue m   = JsonValue::make_object();
	m["type"]     = "BPE";
	m["vocab"]    = std::move(vocab);
	m["merges"]   = JsonValue::make_array();
	JsonValue dec = JsonValue::make_object();
	dec["type"]   = "ByteLevel";
	JsonValue tj  = JsonValue::make_object();
	tj["model"]        = std::move(m);
	tj["added_tokens"] = JsonValue::make_array();
	tj["decoder"]      = std::move(dec);
	write_text(dir / "tokenizer.json", json_stringify(tj));

	std::vector<SfT> ts;
	add_bf16(ts, "model.embed_tokens.weight", {V, D}, rvec(V * D));
	add_bf16(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f));
	for (uint32_t l = 0u; l < 2u; ++l) {
		const std::string p = "model.layers." + std::to_string(l) + ".";
		add_bf16(ts, p + "input_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
		add_bf16(ts, p + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
		add_bf16(ts, p + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
		add_bf16(ts, p + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
		add_bf16(ts, p + "self_attn.q_proj.weight", {NH * HD, D}, rvec(NH * HD * D));
		add_bf16(ts, p + "self_attn.k_proj.weight", {NKV * HD, D}, rvec(NKV * HD * D));
		add_bf16(ts, p + "self_attn.v_proj.weight", {NKV * HD, D}, rvec(NKV * HD * D));
		add_bf16(ts, p + "self_attn.o_proj.weight", {D, NH * HD}, rvec(D * NH * HD));
		add_bf16(ts, p + "mlp.gate_proj.weight", {FF, D}, rvec(FF * D));
		add_bf16(ts, p + "mlp.up_proj.weight", {FF, D}, rvec(FF * D));
		add_bf16(ts, p + "mlp.down_proj.weight", {D, FF}, rvec(D * FF));
	}
	write_sf(dir / "model.safetensors", ts);
}

void test_longer_ssd_prefix_upgrades_short_vram_match(const fs::path &scratch)
{
	const fs::path pure_dir = scratch / "q3_pure";
	const fs::path cpx_dir  = scratch / "q3_cpx";
	std::error_code ec;
	fs::remove_all(pure_dir, ec);
	fs::remove_all(cpx_dir, ec);
	create_tiny_pure_qwen3_dir(pure_dir);

	EngineOptions opts;
	opts.model_path            = pure_dir.string();
	opts.mode                  = g_exec_mode;
	opts.context_len           = 96u; /* 6 KV blocks total: lets filler prompts evict conv_a's unique blocks */
	opts.max_tokens            = 2u;
	opts.max_batch_size        = 1u;
	opts.prefill_chunk         = 64u;
	opts.temperature           = 0.0f;
	opts.prefix_cache_slots    = 1u; /* force eviction to SSD when conv B runs */
	opts.prefix_cache_mb       = 64u;
	opts.prefix_cache_disk_mb  = 32u;
	opts.prefix_cache_dir      = cpx_dir.string();
	opts.cache_history_spacing = 0u;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, "pure engine init failed: " + err);

	/* Shared 16-token system prompt + divergent conversation A (52 tokens) & B (24 tokens) */
	std::vector<int32_t> sys(16u);
	for (size_t i = 0u; i < 16u; ++i)
		sys[i] = static_cast<int32_t>(1u + i);

	std::vector<int32_t> conv_a = sys;
	for (size_t i = 0u; i < 36u; ++i)
		conv_a.push_back(static_cast<int32_t>(20u + (i % 10u)));

	std::vector<int32_t> conv_b = sys;
	for (size_t i = 0u; i < 8u; ++i)
		conv_b.push_back(static_cast<int32_t>(35u + i));

	RunStats st{};
	CHECK(eng.generate(conv_a, 1u, st, nullptr, &err) == 0, "conv_a failed: " + err);
	/* Running conv_b evicts conv_a from RAM to SSD while VRAM still holds conv_a's 3 sealed blocks (48 tokens) */
	CHECK(eng.generate(conv_b, 1u, st, nullptr, &err) == 0, "conv_b failed: " + err);
	CHECK(eng.prefix_cache_stats().disk_writes >= 1u, "expected conv_a to spill to SSD on RAM eviction");

	/* Sub-block delta (VRAM 48 vs SSD 52, +4 < kKvBlockSize=16): keep VRAM CoW match without a cold disk load */
	std::vector<int32_t> conv_a_sub = conv_a;
	conv_a_sub.push_back(41);
	RunStats st_vram{};
	CHECK(eng.generate(conv_a_sub, 1u, st_vram, nullptr, &err) == 0, "conv_a_sub failed: " + err);
	CHECK(st_vram.prefix_cache_hit, "expected VRAM prefix cache hit on conv_a_sub");
	CHECK(st_vram.cached_prompt_tokens == 48u,
	      "expected sub-block delta to stay on 48-token VRAM hit, got " +
		      std::to_string(st_vram.cached_prompt_tokens));
	CHECK(eng.prefix_cache_stats().disk_hits == 0u,
	      "expected zero disk_hits when SSD gain is below one KV block");

	/* Evict conv_a's unique blocks from the 6-block VRAM pool while keeping the shared 16-token sys block hot */
	std::vector<int32_t> conv_c = sys;
	for (size_t i = 0u; i < 48u; ++i)
		conv_c.push_back(static_cast<int32_t>(30u + (i % 7u)));
	std::vector<int32_t> conv_d = sys;
	for (size_t i = 0u; i < 48u; ++i)
		conv_d.push_back(static_cast<int32_t>(38u + (i % 7u)));
	CHECK(eng.generate(conv_c, 1u, st, nullptr, &err) == 0, "conv_c failed: " + err);
	CHECK(eng.generate(conv_d, 1u, st, nullptr, &err) == 0, "conv_d failed: " + err);

	/* Extending conv_a: VRAM now matches only 16 tokens (sys), SSD matches >= 52 (+36 >= 16) -> must upgrade! */
	std::vector<int32_t> conv_a_next = conv_a;
	conv_a_next.push_back(42);
	RunStats st_hit{};
	CHECK(eng.generate(conv_a_next, 2u, st_hit, nullptr, &err) == 0, "conv_a_next failed: " + err);
	CHECK(st_hit.prefix_cache_hit, "expected prefix cache hit on conv_a_next");
	CHECK(st_hit.cached_prompt_tokens >= conv_a.size(),
	      "expected SSD upgrade cached_prompt_tokens >= " + std::to_string(conv_a.size()) +
	      ", got " + std::to_string(st_hit.cached_prompt_tokens));
	CHECK(eng.prefix_cache_stats().disk_hits >= 1u, "expected disk_hits >= 1 on VRAM->SSD upgrade");

	/* Reference greedy tokens with no prefix cache */
	eng.shutdown();
	EngineOptions ref_opts = opts;
	ref_opts.prefix_cache_slots   = 0u;
	ref_opts.prefix_cache_disk_mb = 0u;
	DualGpuEngine ref_eng;
	CHECK(ref_eng.init(ref_opts, &err) == 0, "ref engine init failed: " + err);
	RunStats st_ref{};
	CHECK(ref_eng.generate(conv_a_next, 2u, st_ref, nullptr, &err) == 0, "ref generate failed: " + err);
	CHECK(st_hit.generated_ids == st_ref.generated_ids,
	      "VRAM->SSD upgraded greedy tokens diverged from uncached reference");
	ref_eng.shutdown();

	std::printf("[PASS] longer_ssd_prefix_upgrades_short_vram_match (sub-block kept VRAM=48, upgraded SSD=%u tokens, bit-exact greedy parity)\n",
		    st_hit.cached_prompt_tokens);
}

void test_late_layer_weight_divergence_and_path_independence(const fs::path &scratch)
{
	const fs::path model_a = scratch / "q3_base";
	const fs::path model_b = scratch / "q3_late_lora";
	const fs::path model_c = scratch / "q3_moved_copy";
	const fs::path cpx_dir = scratch / "q3_fp_cpx";
	std::error_code ec;
	fs::remove_all(model_a, ec);
	fs::remove_all(model_b, ec);
	fs::remove_all(model_c, ec);
	fs::remove_all(cpx_dir, ec);

	create_tiny_pure_qwen3_dir(model_a);
	fs::copy(model_a, model_b, fs::copy_options::recursive, ec);
	CHECK(!ec, "copy model_a -> model_b failed");
	fs::copy(model_a, model_c, fs::copy_options::recursive, ec);
	CHECK(!ec, "copy model_a -> model_c failed");
	/* Verify zero-copy fingerprinting enumerates raw safetensors tensors directly (same mmap
	 * addresses across repeated calls, without materializing stacked/transformed scratch). */
	{
		std::unique_ptr<ModelStore> st;
		std::string serr;
		CHECK(open_model_store(model_a.string(), st, &serr) == 0 && st, "open_model_store(model_a): " + serr);
		std::vector<std::pair<std::string, const uint8_t *>> pass1, pass2;
		st->for_each_fingerprint_source([&](const std::string &name, const uint8_t *p, size_t n) {
			if (p && n > 0u)
				pass1.emplace_back(name, p);
		});
		st->for_each_fingerprint_source([&](const std::string &name, const uint8_t *p, size_t n) {
			if (p && n > 0u)
				pass2.emplace_back(name, p);
		});
		std::sort(pass1.begin(), pass1.end());
		std::sort(pass2.begin(), pass2.end());
		CHECK(!pass1.empty() && pass1 == pass2,
		      "for_each_fingerprint_source must return stable zero-copy pointers");
	}

	/* Mutate bytes near the tail of model_b's safetensors file (layer 1 weights, keeping
	 * identical tensor names, shapes, layer 0 weights, and exact file size). */
	{
		const fs::path sf = model_b / "model.safetensors";
		const uint64_t fsz = fs::file_size(sf, ec);
		CHECK(!ec && fsz > 256u, "unexpected model_b safetensors size");
		std::fstream f(sf, std::ios::in | std::ios::out | std::ios::binary);
		CHECK(f.good(), "failed to open model_b safetensors for late-layer edit");
		f.seekg(static_cast<std::streamoff>(fsz - 16u));
		char buf[16]{};
		f.read(buf, sizeof(buf));
		for (char &ch : buf)
			ch ^= static_cast<char>(0x3Cu);
		f.seekp(static_cast<std::streamoff>(fsz - 16u));
		f.write(buf, sizeof(buf));
		f.flush();
	}

	auto make_opts = [&](const fs::path &mpath) {
		EngineOptions o;
		o.model_path           = mpath.string();
		o.mode                 = g_exec_mode;
		o.context_len          = 128u;
		o.max_tokens           = 2u;
		o.max_batch_size       = 1u;
		o.prefill_chunk        = 64u;
		o.temperature          = 0.0f;
		o.prefix_cache_slots   = 4u;
		o.prefix_cache_mb      = 64u;
		o.prefix_cache_disk_mb = 32u;
		o.prefix_cache_dir     = cpx_dir.string();
		return o;
	};

	std::vector<int32_t> prompt(24u);
	for (size_t i = 0u; i < prompt.size(); ++i)
		prompt[i] = static_cast<int32_t>(1u + i);
	std::vector<int32_t> prompt_ext = prompt;
	prompt_ext.push_back(30);

	/* 1. Warm & flush model_a */
	std::string err;
	{
		DualGpuEngine eng_a;
		CHECK(eng_a.init(make_opts(model_a), &err) == 0, "eng_a init: " + err);
		RunStats st{};
		CHECK(eng_a.generate(prompt, 1u, st, nullptr, &err) == 0, "eng_a gen: " + err);
		eng_a.shutdown();
	}

	/* 2. model_b (differing ONLY in late layer 1 weights) MUST NOT hit model_a's SSD cache! */
	{
		DualGpuEngine eng_b;
		CHECK(eng_b.init(make_opts(model_b), &err) == 0, "eng_b init: " + err);
		RunStats st{};
		CHECK(eng_b.generate(prompt_ext, 1u, st, nullptr, &err) == 0, "eng_b gen: " + err);
		CHECK(eng_b.prefix_cache_stats().disk_hits == 0u,
		      "late-layer modified model must NOT share namespace with base model");
		eng_b.shutdown();
	}

	/* 3. model_c (identical weights at a different path) MUST share model_a's SSD namespace! */
	{
		DualGpuEngine eng_c;
		CHECK(eng_c.init(make_opts(model_c), &err) == 0, "eng_c init: " + err);
		RunStats st{};
		CHECK(eng_c.generate(prompt_ext, 1u, st, nullptr, &err) == 0, "eng_c gen: " + err);
		CHECK(eng_c.prefix_cache_stats().disk_hits >= 1u && st.cached_prompt_tokens >= prompt.size(),
		      "identical model at moved path must hit SSD prefix cache");
		eng_c.shutdown();
	}

	std::printf("[PASS] late_layer_weight_divergence_and_path_independence (late-layer isolated, moved copy hit)\n");
}

} /* namespace */

int main(int argc, char **argv)
{
	for (int i = 1; i < argc; i++) {
		if (std::strcmp(argv[i], "--metal") == 0)
			g_exec_mode = ExecMode::SingleMetal;
	}
	std::signal(SIGPIPE, SIG_IGN);

	const fs::path tmp_dir = fs::temp_directory_path() / ("cinder_idle_release_test_" + std::to_string(getpid()));
	fs::remove_all(tmp_dir);
	struct TmpDirGuard {
		const fs::path &dir;
		~TmpDirGuard()
		{
			std::error_code ec;
			fs::remove_all(dir, ec);
		}
	} tmp_guard{tmp_dir};

	/* Keep every server off the user's live scope store. */
	g_scope_dir = tmp_dir / "scope";
	fs::create_directories(g_scope_dir);
	::setenv("CINDER_SCOPE_DIR", g_scope_dir.c_str(), 1);

	const fs::path model = tmp_dir / "q35";
	create_tiny_qwen35_dir(model);

	test_idle_release_duration_syntax();
	test_port_file(model, tmp_dir);
	test_unix_socket_server(model);
	test_memory_release_lifecycle(model, tmp_dir);
	test_wake_on_every_inference_endpoint(model);
	test_keep_awake_lifecycle(model);
	test_gpu_watchdog_degraded_and_exit(model);
	test_concurrent_requests_share_one_wake(model);
	test_release_refused_while_generating(model);
	test_scope_across_dormant_cycle(model);
	test_scope_job_blocks_release(model, tmp_dir);
	test_idle_release_timer(model);
	test_ollama_keep_alive(model);
	test_status_polling_races_release_cycle(model);
	test_stop_during_wake(model);
	test_requests_race_release_loop(model);
	test_failed_reload_is_reported(model, tmp_dir);
	test_persistent_prefix_cache_across_dormant_and_restart(model, tmp_dir);
	test_longer_ssd_prefix_upgrades_short_vram_match(tmp_dir);
	test_late_layer_weight_divergence_and_path_independence(tmp_dir);

	if (g_fails != 0) {
		std::fprintf(stderr, "test_server_idle_release: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_server_idle_release: ALL TESTS PASSED\n");
	return 0;
}
