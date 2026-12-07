/*
 * Cinder Scope: engine/scope_live.cpp
 *
 * Thread-safe loopback SSE fan-out hub for live mechanistic interpretability
 * telemetry.
 */
#include "scope_live.h"

#include "json.h"
#include "scope_lens.h"
#include "tokenizer.h"

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace cinder::scope {

namespace {

bool write_all_fd(int fd, const char *data, size_t len)
{
	size_t off = 0u;
	while (off < len) {
		ssize_t n = ::send(fd, data + off, len - off, 0);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			return false;
		}
		if (n == 0)
			return false;
		off += static_cast<size_t>(n);
	}
	return true;
}

bool send_sse_chunk(int fd, const std::string &payload)
{
	char hdr[32];
	int  hlen = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", payload.size());
	if (hlen <= 0)
		return false;
	if (!write_all_fd(fd, hdr, static_cast<size_t>(hlen)))
		return false;
	if (!payload.empty() && !write_all_fd(fd, payload.data(), payload.size()))
		return false;
	return write_all_fd(fd, "\r\n", 2u);
}

bool send_sse_headers(int fd, const std::string &cors_origin)
{
	std::string hdr =
	    "HTTP/1.1 200 OK\r\n"
	    "Content-Type: text/event-stream; charset=utf-8\r\n"
	    "Cache-Control: no-cache\r\n"
	    "Connection: close\r\n"
	    "Transfer-Encoding: chunked\r\n";
	if (!cors_origin.empty() &&
	    cors_origin.find('\r') == std::string::npos &&
	    cors_origin.find('\n') == std::string::npos) {
		hdr += "Access-Control-Allow-Origin: " + cors_origin + "\r\n";
		hdr += "Vary: Origin\r\n";
	}
	hdr += "\r\n";
	return write_all_fd(fd, hdr.data(), hdr.size());
}
} /* namespace */

bool is_fd_disconnected(int fd)
{
	struct pollfd pfd {};
	pfd.fd     = fd;
	pfd.events = POLLIN | POLLERR | POLLHUP;
	int prc    = ::poll(&pfd, 1, 0);
	if (prc < 0)
		return errno != EINTR;
	if (prc == 0)
		return false;
	if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))
		return true;
	if (pfd.revents & POLLIN) {
		char    buf[1];
		ssize_t n = ::recv(fd, buf, 1u, MSG_PEEK | MSG_DONTWAIT);
		if (n == 0)
			return true;
		if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)
			return true;
	}
	return false;
}

std::string format_start_event(const std::string &rid,
                               const std::string &model,
                               const std::string &edit_of,
                               int32_t            edit_at)
{
	JsonValue obj = JsonValue::make_object();
	obj["type"]   = JsonValue(std::string("start"));
	obj["rid"]    = JsonValue(rid);
	obj["model"]  = JsonValue(model);
	if (!edit_of.empty() && edit_at >= 0) {
		JsonValue ed = JsonValue::make_object();
		ed["of"]     = JsonValue(edit_of);
		ed["at"]     = JsonValue(static_cast<int64_t>(edit_at));
		obj["edit"]  = std::move(ed);
	}
	return json_stringify(obj);
}

std::string format_prefill_event(const std::string &rid, uint32_t read)
{
	JsonValue obj = JsonValue::make_object();
	obj["type"]   = JsonValue(std::string("prefill"));
	obj["rid"]    = JsonValue(rid);
	obj["read"]   = JsonValue(static_cast<int64_t>(read));
	return json_stringify(obj);
}

std::string format_token_event(const std::string     &rid,
                               const ScopeTokenEvent &ev,
                               const Tokenizer       &tok,
                               bool                   include_experts,
                               bool                   include_lens,
                               bool                   include_writes)
{
	JsonValue obj  = JsonValue::make_object();
	obj["type"]    = JsonValue(std::string("token"));
	obj["rid"]     = JsonValue(rid);
	obj["i"]       = JsonValue(static_cast<int64_t>(ev.index));
	obj["id"]      = JsonValue(static_cast<int64_t>(ev.token_id));
	obj["text"]    = JsonValue(ev.text);
	obj["p"]       = JsonValue(static_cast<double>(ev.prob));
	obj["entropy"] = JsonValue(static_cast<double>(ev.entropy));

	JsonValue alts = JsonValue::make_array();
	for (const auto &[alt_id, alt_p] : ev.alts) {
		JsonValue pair = JsonValue::make_array();
		pair.push_back(JsonValue(tok.decode_token(alt_id)));
		pair.push_back(JsonValue(static_cast<double>(alt_p)));
		alts.push_back(std::move(pair));
	}
	obj["alts"]     = std::move(alts);
	obj["n_layers"] = JsonValue(static_cast<int64_t>(ev.n_layers));

	if (!ev.lens_active.empty()) {
		JsonValue lens_top1;
		const bool has_top1 = pack_lens_top1(ev.lens_active, tok, lens_top1);
		bool has_lens10 = false;
		if (has_top1)
			obj["lens"] = std::move(lens_top1);
		if (include_lens) {
			JsonValue lens10_val;
			has_lens10 = pack_lens10(ev.lens_active, tok, lens10_val);
			if (has_lens10)
				obj["lens10"] = std::move(lens10_val);
		}
		if (has_top1 || has_lens10)
			obj["lens_by"] = JsonValue(std::string(ev.lens_is_jlens ? "jlens" : "logit"));
		if (ev.lens_is_jlens && !ev.lens_logit.empty()) {
			JsonValue logit_top1;
			if (pack_lens_top1(ev.lens_logit, tok, logit_top1))
				obj["lens_logit"] = std::move(logit_top1);
			if (include_lens) {
				JsonValue logit10_val;
				if (pack_lens10(ev.lens_logit, tok, logit10_val))
					obj["lens10_logit"] = std::move(logit10_val);
			}
		}
	}

	if (include_experts && ev.step.expert_k > 0u && !ev.step.expert_ids.empty() &&
	    ev.step.expert_ids.size() == ev.step.expert_shares.size()) {
		JsonValue exp_ids = JsonValue::make_array();
		exp_ids.as_array().reserve(ev.step.expert_ids.size());
		for (uint16_t eid : ev.step.expert_ids)
			exp_ids.push_back(JsonValue(static_cast<int64_t>(eid)));
		JsonValue exp_w = JsonValue::make_array();
		exp_w.as_array().reserve(ev.step.expert_shares.size());
		for (uint8_t w : ev.step.expert_shares)
			exp_w.push_back(JsonValue(static_cast<int64_t>(w)));
		obj["experts"]  = std::move(exp_ids);
		obj["expert_w"] = std::move(exp_w);
		obj["expert_k"] = JsonValue(static_cast<int64_t>(ev.step.expert_k));
	}

	if (include_writes) {
		if (ev.step.write_k > 0u && !ev.step.writes.empty()) {
			JsonValue wr = JsonValue::make_array();
			wr.as_array().reserve(ev.step.writes.size());
			for (float v : ev.step.writes)
				wr.push_back(JsonValue(static_cast<double>(v)));
			obj["writes"]  = std::move(wr);
			obj["write_k"] = JsonValue(static_cast<int64_t>(ev.step.write_k));
		}
		if (!ev.step.shares.empty()) {
			JsonValue sh = JsonValue::make_array();
			sh.as_array().reserve(ev.step.shares.size());
			for (float v : ev.step.shares)
				sh.push_back(JsonValue(static_cast<double>(v)));
			obj["shares"] = std::move(sh);
		}
		if (ev.step.read_k > 0u && !ev.step.reads.empty()) {
			JsonValue rd = JsonValue::make_array();
			rd.as_array().reserve(ev.step.reads.size());
			for (float v : ev.step.reads)
				rd.push_back(JsonValue(static_cast<double>(v)));
			obj["reads"]  = std::move(rd);
			obj["read_k"] = JsonValue(static_cast<int64_t>(ev.step.read_k));
		}
	}

	return json_stringify(obj);
}

std::string format_end_event(const std::string &rid, uint32_t n_tokens, const std::string &trace_id)
{
	JsonValue obj   = JsonValue::make_object();
	obj["type"]     = JsonValue(std::string("end"));
	obj["rid"]      = JsonValue(rid);
	obj["n_tokens"] = JsonValue(static_cast<int64_t>(n_tokens));
	obj["trace_id"] = JsonValue(trace_id);
	return json_stringify(obj);
}

std::string format_capped_event(const std::string &rid, uint32_t tokens)
{
	JsonValue obj = JsonValue::make_object();
	obj["type"]   = JsonValue(std::string("capped"));
	obj["rid"]    = JsonValue(rid);
	obj["tokens"] = JsonValue(static_cast<int64_t>(tokens));
	return json_stringify(obj);
}

std::string format_lookup_event(const std::string &ask,
                                uint32_t           reading,
                                double             done,
                                double             next,
                                double             elapsed,
                                double             expect)
{
	JsonValue obj  = JsonValue::make_object();
	obj["type"]    = JsonValue(std::string("lookup"));
	obj["ask"]     = JsonValue(ask);
	obj["reading"] = JsonValue(static_cast<int64_t>(reading));
	obj["done"]    = JsonValue(done);
	obj["next"]    = JsonValue(next);
	obj["elapsed"] = JsonValue(elapsed);
	obj["expect"]  = JsonValue(expect);
	return json_stringify(obj);
}

ScopeLiveHub::ScopeLiveHub(uint32_t heartbeat_ms)
    : heartbeat_ms_(heartbeat_ms > 0u ? heartbeat_ms : 15000u)
{
}

ScopeLiveHub::~ScopeLiveHub()
{
	shutdown();
}

uint64_t ScopeLiveHub::subscribe(const std::string &client_id,
                                 bool               want_experts,
                                 bool               want_lens,
                                 bool               want_writes,
                                 int                fd)
{
	auto sub          = std::make_shared<Subscriber>();
	sub->client_id    = client_id;
	sub->want_experts = want_experts;
	sub->want_lens    = want_lens;
	sub->want_writes  = want_writes;
	sub->fd           = fd;

	std::lock_guard<std::mutex> lk(mu_);
	if (subscribers_.size() >= kMaxSubscribers)
		return 0u;
	uint64_t                    id = next_sub_id_++;
	sub->id                        = id;
	if (stop_requested_.load(std::memory_order_acquire))
		sub->closed = true;
	subscribers_.emplace(id, std::move(sub));
	return id;
}

void ScopeLiveHub::serve_sse_loop(uint64_t sub_id, std::atomic<bool> &server_stop, const std::string &cors_origin)
{
	std::shared_ptr<Subscriber> sub;
	{
		std::lock_guard<std::mutex> lk(mu_);
		auto                        it = subscribers_.find(sub_id);
		if (it == subscribers_.end())
			return;
		sub = it->second;
	}

	if (!send_sse_headers(sub->fd, cors_origin)) {
		unsubscribe(sub_id);
		return;
	}

	const auto hb_dur   = std::chrono::milliseconds(heartbeat_ms_);
	const auto poll_dur = std::chrono::milliseconds(std::min<uint32_t>(heartbeat_ms_, 250u));
	auto       last_activity = std::chrono::steady_clock::now();
	while (!stop_requested_.load(std::memory_order_acquire) && !server_stop.load(std::memory_order_acquire)) {
		std::deque<PendingFrame> batch;
		bool                     timed_out = false;

		{
			std::unique_lock<std::mutex> lk(sub->mu);
			if (sub->queue.empty() && !sub->closed) {
				sub->cv.wait_for(lk, poll_dur, [&] {
					return !sub->queue.empty() || sub->closed ||
					       stop_requested_.load(std::memory_order_acquire) ||
					       server_stop.load(std::memory_order_acquire);
				});
			}
			if (sub->closed || stop_requested_.load(std::memory_order_acquire) ||
			    server_stop.load(std::memory_order_acquire)) {
				break;
			}
			if (sub->queue.empty())
				timed_out = true;
			else
				batch.swap(sub->queue);
		}

		if (is_fd_disconnected(sub->fd))
			break;

		if (timed_out) {
			const auto now = std::chrono::steady_clock::now();
			if (now - last_activity >= hb_dur) {
				if (!send_sse_chunk(sub->fd, ": ping\n\n"))
					break;
				last_activity = now;
			}
			continue;
		}

		bool send_ok = true;
		for (const auto &frame : batch) {
			std::string line = "data: " + frame.json + "\n\n";
			if (!send_sse_chunk(sub->fd, line)) {
				send_ok = false;
				break;
			}
		}
		if (!send_ok)
			break;
		last_activity = std::chrono::steady_clock::now();
	}

	/* Best-effort terminal chunk if socket is still writable. */
	(void)write_all_fd(sub->fd, "0\r\n\r\n", 5u);
	unsubscribe(sub_id);
}

void ScopeLiveHub::unsubscribe(uint64_t sub_id)
{
	std::shared_ptr<Subscriber> sub;
	{
		std::lock_guard<std::mutex> lk(mu_);
		auto                        it = subscribers_.find(sub_id);
		if (it == subscribers_.end())
			return;
		sub = std::move(it->second);
		subscribers_.erase(it);
	}
	if (sub) {
		{
			std::lock_guard<std::mutex> slk(sub->mu);
			sub->closed = true;
		}
		sub->cv.notify_all();
	}
}

void ScopeLiveHub::enqueue_to_subscriber(const std::shared_ptr<Subscriber> &sub, std::string json, bool lifecycle)
{
	{
		std::lock_guard<std::mutex> slk(sub->mu);
		if (sub->closed)
			return;
		if (sub->queue.size() >= kMaxPendingFrames) {
			bool dropped = false;
			for (auto it = sub->queue.begin(); it != sub->queue.end(); ++it) {
				if (!it->lifecycle) {
					sub->queue.erase(it);
					dropped = true;
					break;
				}
			}
			if (!dropped && !lifecycle)
				return;
			if (!dropped && lifecycle && !sub->queue.empty())
				sub->queue.pop_front();
		}
		sub->queue.push_back(PendingFrame{std::move(json), lifecycle});
	}
	sub->cv.notify_one();
}

void ScopeLiveHub::enqueue_to_client(const std::string &client_id, const std::string &json, bool lifecycle)
{
	std::vector<std::shared_ptr<Subscriber>> targets;
	{
		std::lock_guard<std::mutex> lk(mu_);
		for (const auto &[id, sub] : subscribers_) {
			(void)id;
			if (sub->client_id == client_id)
				targets.push_back(sub);
		}
	}

	for (const auto &sub : targets)
		enqueue_to_subscriber(sub, json, lifecycle);
}

void ScopeLiveHub::broadcast_start(const std::string &client_id,
                                   const std::string &rid,
                                   const std::string &model,
                                   const std::string &edit_of,
                                   int32_t            edit_at)
{
	enqueue_to_client(client_id, format_start_event(rid, model, edit_of, edit_at), true);
}

void ScopeLiveHub::broadcast_prefill(const std::string &client_id, const std::string &rid, uint32_t read)
{
	enqueue_to_client(client_id, format_prefill_event(rid, read), false);
}

void ScopeLiveHub::broadcast_token(const std::string     &client_id,
                                   const std::string     &rid,
                                   const ScopeTokenEvent &ev,
                                   const Tokenizer       &tok)
{
	std::vector<std::shared_ptr<Subscriber>> targets;
	{
		std::lock_guard<std::mutex> lk(mu_);
		for (const auto &[id, sub] : subscribers_) {
			(void)id;
			if (sub->client_id == client_id)
				targets.push_back(sub);
		}
	}
	if (targets.empty())
		return;

	std::string cache[8];
	bool        cached[8]{};
	for (const auto &sub : targets) {
		const uint8_t mask = (sub->want_experts ? 1u : 0u) |
		                     (sub->want_lens    ? 2u : 0u) |
		                     (sub->want_writes  ? 4u : 0u);
		if (!cached[mask]) {
			cache[mask]  = format_token_event(rid, ev, tok, sub->want_experts, sub->want_lens, sub->want_writes);
			cached[mask] = true;
		}
		enqueue_to_subscriber(sub, cache[mask], false);
	}
}

void ScopeLiveHub::broadcast_end(const std::string &client_id,
                                 const std::string &rid,
                                 uint32_t           n_tokens,
                                 const std::string &trace_id)
{
	enqueue_to_client(client_id, format_end_event(rid, n_tokens, trace_id), true);
}

void ScopeLiveHub::broadcast_capped(const std::string &client_id, const std::string &rid, uint32_t tokens)
{
	enqueue_to_client(client_id, format_capped_event(rid, tokens), true);
}

void ScopeLiveHub::broadcast_lookup(const std::string &client_id,
                                    const std::string &ask,
                                    uint32_t           reading,
                                    double             done,
                                    double             next,
                                    double             elapsed,
                                    double             expect)
{
	enqueue_to_client(client_id, format_lookup_event(ask, reading, done, next, elapsed, expect), false);
}

void ScopeLiveHub::shutdown()
{
	stop_requested_.store(true, std::memory_order_release);
	std::vector<std::shared_ptr<Subscriber>> subs;
	{
		std::lock_guard<std::mutex> lk(mu_);
		subs.reserve(subscribers_.size());
		for (const auto &[id, sub] : subscribers_) {
			(void)id;
			subs.push_back(sub);
		}
	}
	for (const auto &sub : subs) {
		{
			std::lock_guard<std::mutex> slk(sub->mu);
			sub->closed = true;
		}
		sub->cv.notify_all();
	}
}

size_t ScopeLiveHub::active_subscriber_count() const
{
	std::lock_guard<std::mutex> lk(mu_);
	return subscribers_.size();
}

uint32_t ScopeLiveHub::client_capture_flags(const std::string &client_id) const
{
	if (stop_requested_.load(std::memory_order_acquire))
		return kScopeCaptureNone;
	uint32_t flags = kScopeCaptureNone;
	std::lock_guard<std::mutex> lk(mu_);
	for (const auto &[id, sub] : subscribers_) {
		(void)id;
		if (sub->client_id != client_id)
			continue;
		if (sub->want_experts)
			flags |= kScopeCaptureRouting;
		if (sub->want_lens)
			flags |= kScopeCaptureLens;
		if (sub->want_writes)
			flags |= kScopeCaptureWrites;
	}
	return flags;
}

} /* namespace cinder::scope */
