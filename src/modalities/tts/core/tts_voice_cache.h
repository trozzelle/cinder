/*
 * Cinder: engine/tts_voice_cache.h
 *
 * Thread-safe SHA-256 content-addressed LRU cache for extracted Qwen3-TTS Base
 * voice-cloning profiles (speaker_embedding + optional ICL reference) and named
 * registered voice profiles (used by POST /v1/audio/voices and /v1/audio/speech).
 */
#ifndef CINDER_ENGINE_TTS_VOICE_CACHE_H
#define CINDER_ENGINE_TTS_VOICE_CACHE_H

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cinder
{

struct TtsIclRef {
	std::vector<int32_t> ref_text_ids;
	std::vector<int32_t> ref_codec_frames; /* [n_ref_frames * num_code_groups] */
	uint32_t n_ref_frames = 0u;
};

struct TtsVoiceProfile {
	std::string name; /* empty for anonymous content-hashed cache entries */
	std::vector<float> speaker_embedding;
	std::optional<TtsIclRef> icl_ref;
	std::string ref_text;
	bool x_vector_only = true;
	double ref_duration_sec = 0.0;

	size_t byte_size() const
	{
		size_t total =
			name.size() + ref_text.size() + speaker_embedding.size() * sizeof(float);
		if (icl_ref.has_value()) {
			total += icl_ref->ref_text_ids.size() * sizeof(int32_t) +
			         icl_ref->ref_codec_frames.size() * sizeof(int32_t);
		}
		return total;
	}
};

struct TtsVoiceCacheStats {
	uint64_t hits = 0u;
	uint64_t misses = 0u;
	uint64_t evictions = 0u;
	size_t lru_entries = 0u;
	size_t named_entries = 0u;
	size_t lru_bytes = 0u;
	size_t max_bytes = 0u;
};

/* Compute a deterministic 64-hex-char SHA-256 cache key for a cloning reference. */
std::string tts_voice_cache_key(const float *pcm_24k, size_t n_samples, std::string_view ref_text,
                                bool x_vector_only);

/* Validate a user-supplied named voice identifier (`[a-zA-Z0-9_-]{1,64}`). */
bool tts_valid_voice_profile_name(std::string_view name);

class TtsVoiceCache
{
public:
	explicit TtsVoiceCache(size_t max_bytes = 64u * 1024u * 1024u);

	void set_max_bytes(size_t max_bytes);

	std::shared_ptr<const TtsVoiceProfile> lookup_lru(const std::string &key);
	void insert_lru(const std::string &key, std::shared_ptr<const TtsVoiceProfile> profile);

	int register_named(const std::string &name, std::shared_ptr<const TtsVoiceProfile> profile,
	                   std::string *err = nullptr);
	std::shared_ptr<const TtsVoiceProfile> lookup_named(std::string_view name) const;
	bool remove_named(std::string_view name);
	std::vector<std::shared_ptr<const TtsVoiceProfile>> list_named() const;

	void clear();
	TtsVoiceCacheStats stats() const;

private:
	void evict_locked();

	mutable std::mutex mu_;
	size_t max_bytes_ = 64u * 1024u * 1024u;
	size_t lru_bytes_ = 0u;
	uint64_t hits_ = 0u;
	uint64_t misses_ = 0u;
	uint64_t evictions_ = 0u;

	struct LruNode {
		std::string key;
		std::shared_ptr<const TtsVoiceProfile> profile;
		size_t bytes = 0u;
	};
	std::list<LruNode> lru_list_;
	std::unordered_map<std::string, std::list<LruNode>::iterator> lru_map_;
	std::unordered_map<std::string, std::shared_ptr<const TtsVoiceProfile>> named_;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_TTS_VOICE_CACHE_H */
