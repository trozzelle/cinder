#include "server/serve/serve_http_helpers.h"
#include "server/serve/serve_suites.h"
#include "server/serve/serve_test_harness.h"
#include <atomic>
#include <chrono>
#include <thread>
#include <unistd.h>

namespace cinder::serve_test
{

namespace fs = std::filesystem;

void test_embedding_telemetry_single_slot(const fs::path &tmp_root)
{
	fs::path mtp_dir = tmp_root / "q35_mtp_telemetry";
	create_tiny_qwen35_mtp_dir(mtp_dir);
	ServerOptions so = constrained_server_opts(mtp_dir, "q35-spec-telemetry");
	so.engine.mode = ExecMode::Speculative;
	so.engine.draft_mode = DraftMode::Mtp;
	so.engine.target_gpu = GpuChoice::Cpu;
	so.engine.draft_gpu = GpuChoice::Cpu;
	so.engine.draft_tokens = 2u;
	so.engine.wire_f32 = true;
	so.engine.max_batch_size = 1u;
	CinderServer srv;
	std::string err;
	CHECK(srv.start(so, &err) == 0, err.c_str());
	CHECK(srv.wait_ready(15000u, &err) == 0, err.c_str());
	const uint16_t port = srv.bound_port();

	struct Snap {
		int64_t active = -1; /* -1: the sample could not be read */
		int64_t spec = -1;
		bool busy_phase = false;
		bool from_status = false;
	};
	/* One telemetry snapshot, from /v1/status (JSON) or /metrics (text): both are fed by the same counters. */
	auto sample = [&](bool use_status) {
		Snap s;
		s.from_status = use_status;
		if (use_status) {
			const std::string r = http_request(
				port, "GET /v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
			JsonValue root;
			if (json_parse(http_body(r), root) != 0 || !root.is_object() ||
			    !root.find("data") || root.find("data")->as_array().empty())
				return s;
			const JsonValue *c = root.find("data")->as_array()[0].find("cinder");
			const JsonValue *st = c ? c->find("status") : nullptr;
			const JsonValue *bo = c ? c->find("batch") : nullptr;
			if (!st || !bo || !st->find("active_requests") || !st->find("phase") ||
			    !bo->find("spec_mode_active"))
				return s;
			s.active = st->find("active_requests")->as_int(-1);
			s.busy_phase = st->find("phase")->as_string() == "active";
			s.spec = bo->find("spec_mode_active")->as_bool(false) ? 1 : 0;
		} else {
			const std::string m = http_request(
				port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
			auto value = [&](const char *name) -> int64_t {
				const std::string key = std::string("\n") + name + " ";
				const size_t p = m.find(key);
				if (p == std::string::npos)
					return -1;
				return static_cast<int64_t>(
					std::strtoll(m.c_str() + p + key.size(), nullptr, 10));
			};
			s.active = value("cinder_serve_active_requests");
			s.spec = value("cinder_serve_spec_mode_active");
			s.busy_phase = s.active > 0;
		}
		return s;
	};
	/* Samples /v1/status and /metrics in turn while `work` runs on another thread. */
	auto observe = [&](auto &&work) {
		std::vector<Snap> snaps;
		std::atomic<bool> finished{false};
		std::thread runner([&]() {
			work();
			finished.store(true, std::memory_order_release);
		});
		for (bool use_status = false; !finished.load(std::memory_order_acquire);
		     use_status = !use_status) {
			snaps.push_back(sample(use_status));
			/* Pace polling so parallel loopback tests do not exhaust macOS ephemeral ports. */
			usleep(2000);
		}
		runner.join();
		return snaps;
	};
	struct Seen {
		size_t busy = 0u;           /* samples with the request in flight */
		size_t busy_with_spec = 0u; /* ... that also reported speculation */
		size_t inconsistent = 0u;
	};
	auto summarize = [](const std::vector<Snap> &snaps) {
		Seen s;
		for (const Snap &x : snaps) {
			if (x.active < 0)
				continue;
			if (x.active == 1) {
				s.busy++;
				if (x.spec == 1)
					s.busy_with_spec++;
			} else if (x.active != 0) {
				s.inconsistent++; /* a single-slot server never has more than one request in flight */
			}
			if (x.from_status && x.busy_phase != (x.active > 0))
				s.inconsistent++; /* the phase must agree with the count it was derived from */
		}
		return s;
	};
	auto idle_now = [&]() {
		const Snap s = sample(true), m = sample(false);
		return s.active == 0 && !s.busy_phase && s.spec == 0 && m.active == 0 &&
		       m.spec == 0;
	};

	CHECK(idle_now(), "an idle single-slot speculative server reports 0 active requests and no "
	                  "speculation");

	/* 1. A long embedding batch: busy for the whole job, never speculative, idle the moment the response is out. */
	{
		std::string embed_body = R"({"input":[)";
		for (int i = 0; i < 32; i++) {
			std::string text;
			for (int k = 0; k < 500; k++)
				text.push_back(static_cast<char>('a' + (i + 7 * k) % 26));
			embed_body += std::string(i ? "," : "") + "\"" + text + "\"";
		}
		embed_body += "]}";
		std::string resp;
		const std::vector<Snap> snaps =
			observe([&]() { resp = post_path(port, "/v1/embeddings", embed_body); });
		CHECK(resp.find("200 OK") != std::string::npos,
		      "the long embedding batch succeeds: " + http_body(resp).substr(0, 200));
		const Seen seen = summarize(snaps);
		CHECK(seen.busy >= 5u,
		      "the embedding must be reported in flight: " + std::to_string(seen.busy) +
		              " busy samples of " + std::to_string(snaps.size()));
		CHECK(seen.busy_with_spec == 0u,
		      "spec_mode_active must stay 0 while an embedding runs (" +
		              std::to_string(seen.busy_with_spec) + " of " +
		              std::to_string(seen.busy) + " busy samples)");
		CHECK(seen.inconsistent == 0u,
		      "phase and active_requests must agree while an embedding runs");
		CHECK(idle_now(), "idle again as soon as the embedding response arrives");
	}

	/* 2. Penalties, bias and logprobs decode exactly through the batched path: no speculation is reported. */
	{
		const std::string body =
			R"({"model":"x","messages":[{"role":"user","content":"abcabc"}],"max_tokens":800,"temperature":0,)"
			R"("frequency_penalty":0.2,"logit_bias":{"45":-100,"46":-100,"47":-100},"logprobs":true,"top_logprobs":2,)"
			R"("chat_template_kwargs":{"enable_thinking":false}})";
		std::string resp;
		const std::vector<Snap> snaps = observe([&]() { resp = post_chat(port, body); });
		CHECK(resp.find("200 OK") != std::string::npos &&
		              resp.find("\"top_logprobs\"") != std::string::npos,
		      "the penalized logprob request succeeds with logprobs: " +
		              http_body(resp).substr(0, 200));
		const Seen seen = summarize(snaps);
		CHECK(seen.busy >= 5u, "the penalized request must be reported in flight: " +
		                               std::to_string(seen.busy) + " busy samples of " +
		                               std::to_string(snaps.size()));
		CHECK(seen.busy_with_spec == 0u,
		      "spec_mode_active must stay 0 for a penalized / logprob request (" +
		              std::to_string(seen.busy_with_spec) + " of " +
		              std::to_string(seen.busy) + " busy samples)");
		CHECK(seen.inconsistent == 0u,
		      "phase and active_requests must agree during a penalized request");
		CHECK(idle_now(), "idle again after the penalized request");
	}

	/* 3. Control: a plain greedy request in the same server does report speculation, so the zeros above are meaningful. */
	{
		bool saw_spec = false;
		for (int attempt = 0; attempt < 6 && !saw_spec; attempt++) {
			std::string prompt;
			for (int k = 0; k < 3000; k++)
				prompt.push_back(static_cast<char>('a' + (attempt + 5 * k) % 26));
			const std::string body = R"({"model":"x","prompt":")" + prompt +
			                         R"(","max_tokens":8,"temperature":0})";
			std::string resp;
			const std::vector<Snap> snaps =
				observe([&]() { resp = post_path(port, "/v1/completions", body); });
			CHECK(resp.find("200 OK") != std::string::npos,
			      "plain long-prompt request: " + http_body(resp).substr(0, 200));
			saw_spec = summarize(snaps).busy_with_spec > 0u;
		}
		CHECK(saw_spec, "a plain greedy request in a single-slot speculative server must "
		                "report spec_mode_active");
		CHECK(idle_now(), "idle again after the plain request");
	}
	srv.stop();
	std::printf("[PASS] embedding_telemetry_single_slot: active_requests tracks embeddings, "
	            "spec_mode_active stays 0 for "
	            "embeddings and penalized/logprob decode, plain requests still report "
	            "speculation\n");
}

/* ---- Anthropic Messages API: POST /v1/messages ---- */

/* Headers a standard Anthropic SDK client sends; the server accepts them and needs neither. */

} /* namespace cinder::serve_test */
