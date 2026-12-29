/*
 * Cinder WS-6A: engine/responses_store.h
 *
 * Thread-safe in-memory LRU + TTL response history store for OpenAI
 * /v1/responses stateful continuation (`store=true` / `previous_response_id`).
 */
#ifndef CINDER_ENGINE_RESPONSES_STORE_H
#define CINDER_ENGINE_RESPONSES_STORE_H

#include "base/json.h"
#include "text/tokenizer.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cinder {

struct ResponsesStoreConfig {
	size_t   max_entries = 1000u;
	size_t   max_bytes   = 64ull * 1024ull * 1024ull;
	uint32_t ttl_sec     = 86400u;
};

struct StoredResponseRecord {
	std::string              id;
	std::string              previous_response_id;
	std::string              model;
	int64_t                  created_at = 0;
	int64_t                  expires_at = 0;
	std::string              response_json;
	std::vector<ChatMessage> conversation_messages;
	std::vector<JsonValue>   input_items;
	size_t                   approx_bytes = 0u;
};

class ResponsesStore {
public:
	explicit ResponsesStore(ResponsesStoreConfig cfg = {});
	ResponsesStore(const ResponsesStore &)            = delete;
	ResponsesStore &operator=(const ResponsesStore &) = delete;

	bool enabled() const;
	bool put(StoredResponseRecord rec, int64_t now_sec);
	std::shared_ptr<const StoredResponseRecord> get(std::string_view id, int64_t now_sec);
	bool erase(std::string_view id);
	void clear();
	size_t size() const;
	size_t bytes() const;

private:
	using RecordPtr = std::shared_ptr<const StoredResponseRecord>;
	using ListType  = std::list<RecordPtr>;
	using ListIt    = ListType::iterator;

	struct StringViewHash {
		using is_transparent = void;
		size_t operator()(std::string_view sv) const noexcept
		{
			return std::hash<std::string_view>{}(sv);
		}
	};

	ResponsesStoreConfig cfg_;
	mutable std::mutex   mu_;
	ListType             lru_; /* front = MRU, back = LRU */
	std::unordered_map<std::string, ListIt, StringViewHash, std::equal_to<>> index_;
	size_t               cur_bytes_ = 0u;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_RESPONSES_STORE_H */
