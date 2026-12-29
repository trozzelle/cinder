/*
 * Cinder WS-6A: engine/responses_store.cpp
 *
 * Thread-safe O(1) LRU + TTL in-memory store for /v1/responses history.
 */
#include "server/responses_store.h"

#include <iterator>
#include <limits>
#include <utility>

namespace cinder {

namespace {

size_t estimate_json_bytes(const JsonValue &v)
{
	size_t n = sizeof(JsonValue);
	switch (v.type()) {
	case JsonValue::Type::String:
		n += v.as_string().size();
		break;
	case JsonValue::Type::Array:
		for (const auto &elem : v.as_array())
			n += estimate_json_bytes(elem);
		break;
	case JsonValue::Type::Object:
		for (const auto &kv : v.as_object())
			n += kv.first.size() + estimate_json_bytes(kv.second);
		break;
	default:
		break;
	}
	return n;
}

size_t compute_record_approx_bytes(const StoredResponseRecord &rec)
{
	size_t n = sizeof(StoredResponseRecord);
	n += rec.id.size();
	n += rec.previous_response_id.size();
	n += rec.model.size();
	n += rec.response_json.size();

	for (const auto &msg : rec.conversation_messages) {
		n += sizeof(ChatMessage);
		n += msg.role.size();
		n += msg.content.size();
		n += msg.reasoning_content.size();
		n += msg.tool_call_id.size();
		n += msg.name.size();
		for (const auto &tc : msg.tool_calls) {
			n += sizeof(ChatToolCall);
			n += tc.id.size();
			n += tc.name.size();
			n += tc.arguments.size();
		}
		for (const auto &part : msg.parts) {
			n += sizeof(ChatContentPart);
			n += part.text.size();
		}
	}

	for (const auto &item : rec.input_items)
		n += estimate_json_bytes(item);

	return n;
}

int64_t compute_expires_at(int64_t now_sec, uint32_t ttl_sec)
{
	if (ttl_sec == 0u)
		return 0;
	const int64_t ttl = static_cast<int64_t>(ttl_sec);
	if (now_sec > std::numeric_limits<int64_t>::max() - ttl)
		return std::numeric_limits<int64_t>::max();
	return now_sec + ttl;
}

bool is_expired(const StoredResponseRecord &rec, int64_t now_sec)
{
	return rec.expires_at > 0 && now_sec >= rec.expires_at;
}

} /* namespace */

ResponsesStore::ResponsesStore(ResponsesStoreConfig cfg)
	: cfg_(cfg)
{
}

bool ResponsesStore::enabled() const
{
	return cfg_.max_entries > 0u && cfg_.max_bytes > 0u;
}

bool ResponsesStore::put(StoredResponseRecord rec, int64_t now_sec)
{
	if (!enabled() || rec.id.empty())
		return false;

	if (rec.approx_bytes == 0u)
		rec.approx_bytes = compute_record_approx_bytes(rec);

	if (rec.approx_bytes > cfg_.max_bytes)
		return false;

	rec.expires_at = compute_expires_at(now_sec, cfg_.ttl_sec);

	std::lock_guard<std::mutex> lock(mu_);

	if (auto existing = index_.find(rec.id); existing != index_.end()) {
		cur_bytes_ -= (*existing->second)->approx_bytes;
		lru_.erase(existing->second);
		index_.erase(existing);
	}

	if (lru_.size() >= cfg_.max_entries || rec.approx_bytes > cfg_.max_bytes - cur_bytes_) {
		for (auto it = lru_.begin(); it != lru_.end(); ) {
			if (is_expired(**it, now_sec)) {
				cur_bytes_ -= (*it)->approx_bytes;
				index_.erase((*it)->id);
				it = lru_.erase(it);
			} else {
				++it;
			}
		}

		while (!lru_.empty() &&
		       (lru_.size() >= cfg_.max_entries || rec.approx_bytes > cfg_.max_bytes - cur_bytes_)) {
			auto tail = std::prev(lru_.end());
			cur_bytes_ -= (*tail)->approx_bytes;
			index_.erase((*tail)->id);
			lru_.erase(tail);
		}
	}

	RecordPtr sp = std::make_shared<const StoredResponseRecord>(std::move(rec));
	lru_.push_front(sp);
	index_.emplace(sp->id, lru_.begin());
	cur_bytes_ += sp->approx_bytes;
	return true;
}

std::shared_ptr<const StoredResponseRecord> ResponsesStore::get(std::string_view id, int64_t now_sec)
{
	if (!enabled() || id.empty())
		return nullptr;

	std::lock_guard<std::mutex> lock(mu_);

	auto it = index_.find(id);
	if (it == index_.end())
		return nullptr;

	ListIt list_it = it->second;
	RecordPtr sp   = *list_it;
	if (is_expired(*sp, now_sec)) {
		cur_bytes_ -= sp->approx_bytes;
		lru_.erase(list_it);
		index_.erase(it);
		return nullptr;
	}

	if (list_it != lru_.begin())
		lru_.splice(lru_.begin(), lru_, list_it);

	return sp;
}

bool ResponsesStore::erase(std::string_view id)
{
	if (id.empty())
		return false;

	std::lock_guard<std::mutex> lock(mu_);

	auto it = index_.find(id);
	if (it == index_.end())
		return false;

	cur_bytes_ -= (*it->second)->approx_bytes;
	lru_.erase(it->second);
	index_.erase(it);
	return true;
}

void ResponsesStore::clear()
{
	std::lock_guard<std::mutex> lock(mu_);
	index_.clear();
	lru_.clear();
	cur_bytes_ = 0u;
}

size_t ResponsesStore::size() const
{
	std::lock_guard<std::mutex> lock(mu_);
	return lru_.size();
}

size_t ResponsesStore::bytes() const
{
	std::lock_guard<std::mutex> lock(mu_);
	return cur_bytes_;
}

} /* namespace cinder */
