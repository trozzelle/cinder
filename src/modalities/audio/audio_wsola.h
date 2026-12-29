/*
 * Cinder: engine/audio_wsola.h
 *
 * Stateful pitch-preserving WSOLA (Waveform Similarity Overlap-Add) time-scaler
 * for streaming and batch 24 kHz mono FP32 speech synthesis output.
 */
#ifndef CINDER_ENGINE_AUDIO_WSOLA_H
#define CINDER_ENGINE_AUDIO_WSOLA_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cinder
{

class AudioWsola
{
public:
	AudioWsola() = default;

	/* Reset internal buffers and configure WSOLA window/hops for `sample_rate` and `speed`. */
	void reset(uint32_t sample_rate, float speed);

	/* Process `n_in` mono FP32 samples; `out` is cleared and filled with available output samples. */
	void process(const float *in, size_t n_in, std::vector<float> &out);

	/* Flush remaining overlap-add tail at end-of-stream; `out` is cleared and filled. */
	void flush(std::vector<float> &out);

private:
	void run_step(uint64_t lo, uint64_t hi, uint64_t nominal_clamped, std::vector<float> &out);

	uint32_t sample_rate_ = 24000u;
	float speed_ = 1.0f;
	bool bypass_ = true;

	uint32_t win_len_ = 480u;
	uint32_t hs_ = 240u;
	uint32_t ha_ = 240u;
	uint32_t search_radius_ = 240u;

	std::vector<float> hann_;
	std::vector<float> in_buf_;
	std::vector<float> ola_buf_;
	std::vector<float> prev_tail_;

	uint64_t buf_start_idx_ = 0u;
	uint64_t nominal_pos_ = 0u;
	bool started_ = false;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_AUDIO_WSOLA_H */
