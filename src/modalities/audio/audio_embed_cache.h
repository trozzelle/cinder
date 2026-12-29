/*
 * Cinder: engine/audio_embed_cache.h
 *
 * Thread-safe content-addressed LRU cache for Audio-in-VLM encoded embeddings
 * (mirroring VisionEmbedCache), preventing redundant audio encoder runs across
 * multi-turn conversations referencing the same audio clip.
 */
#ifndef CINDER_ENGINE_AUDIO_EMBED_CACHE_H
#define CINDER_ENGINE_AUDIO_EMBED_CACHE_H

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace cinder
{

struct AudioVlmOutput {
	uint32_t n_tokens = 0u;
	uint32_t d_model = 0u;
	std::vector<float> embeddings; /* [n_tokens, d_model] FP32 */

	size_t byte_size() const
	{
		return embeddings.size() * sizeof(float);
	}
};

struct AudioEmbedCacheStats {
	uint64_t hits = 0u;
	uint64_t misses = 0u;
	uint64_t evictions = 0u;
	size_t entries = 0u;
	size_t used_bytes = 0u;
	size_t max_bytes = 0u;
};

/* Deterministic FNV-1a/Sip-style 64-bit hash of decoded PCM for PrefixCache & LRU keys. */
uint64_t audio_vlm_pcm_hash(const float *pcm, size_t n_samples, uint32_t sample_rate);

class AudioEmbedCache
{
public:
	explicit AudioEmbedCache(size_t max_bytes = 256u * 1024u * 1024u);

	void set_max_bytes(size_t max_bytes);
	std::shared_ptr<const AudioVlmOutput> get(uint64_t key);
	void put(uint64_t key, std::shared_ptr<const AudioVlmOutput> value);
	void clear();
	AudioEmbedCacheStats stats() const;

private:
	void evict_locked();

	mutable std::mutex mu_;
	size_t max_bytes_ = 256u * 1024u * 1024u;
	size_t used_bytes_ = 0u;
	uint64_t hits_ = 0u;
	uint64_t misses_ = 0u;
	uint64_t evictions_ = 0u;

	struct Entry {
		uint64_t key = 0u;
		std::shared_ptr<const AudioVlmOutput> value;
		size_t bytes = 0u;
	};
	std::list<Entry> lru_;
	std::unordered_map<uint64_t, std::list<Entry>::iterator> map_;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_AUDIO_EMBED_CACHE_H */
