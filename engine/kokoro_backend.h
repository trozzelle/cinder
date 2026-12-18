/*
 * Cinder: engine/kokoro_backend.h
 *
 * Format-agnostic Kokoro-82M compute backend seam and voicepack loader
 * (voices/<name>.safetensors with .pt ZIP fallback).
 */
#ifndef CINDER_ENGINE_KOKORO_BACKEND_H
#define CINDER_ENGINE_KOKORO_BACKEND_H

#include "kokoro_config.h"
#include "model_store.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace cinder
{

class MetalRuntime;
class HipRuntime;
struct HipRuntimeConfig;

struct KokoroVoicePack {
	uint32_t rows = 0u;
	uint32_t cols = kKokoroStyleVecCols;
	std::vector<float> data; /* [rows * cols] row-major FP32 */

	const float *row_for_phoneme_count(size_t n_phonemes) const
	{
		if (rows == 0u || data.size() < static_cast<size_t>(cols))
			return nullptr;
		const size_t idx =
			(n_phonemes == 0u) ? 0u : std::min<size_t>(n_phonemes - 1u, rows - 1u);
		return data.data() + idx * cols;
	}
};

/*
 * Load one voice or weighted blend (`"af_bella:0.6,af_heart:0.4"`) from
 * `<model_dir>/voices/<name>.safetensors` (or `.pt` ZIP fallback).
 */
int kokoro_load_voicepack(const std::string &model_dir, std::string_view voice_spec,
                          KokoroVoicePack &out, std::string &resolved_voice,
                          std::string *err = nullptr, uint32_t expected_cols = kKokoroStyleVecCols);

class KokoroBackend
{
public:
	virtual ~KokoroBackend() = default;

	virtual const char *name() const = 0;
	virtual bool is_ready() const = 0;
	virtual size_t memory_bytes() const = 0;

	/* Load weights from `store` via ModelStore::materialize_bundle() + dequant_weight_row(). */
	virtual int init(const ModelStore &store, const KokoroConfig &cfg,
	                 std::string *err = nullptr) = 0;
	virtual void unload() = 0;

	/*
	 * Synthesize one Kokoro chunk (`input_ids`: `[0, *phonemes, 0]` of length `n_tokens`,
	 * `ref_style_256`: `256` floats `[decoder_style(128), predictor_style(128)]`) into
	 * mono 24 kHz FP32 PCM samples in `[-1, 1]`. Source noise is drawn from a PRNG seeded by
	 * `noise_seed` (0 selects the fixed default seed); `zero_noise` disables it (parity tests).
	 */
	virtual int synthesize_chunk(const int32_t *input_ids, uint32_t n_tokens,
	                             const float *ref_style_256, float speed, bool zero_noise,
	                             uint64_t noise_seed, std::vector<float> &out_pcm_24k,
	                             std::string *err = nullptr) = 0;
};

std::unique_ptr<KokoroBackend> create_cpu_kokoro_backend();
std::unique_ptr<KokoroBackend> create_metal_kokoro_backend(MetalRuntime *shared_rt = nullptr);
std::unique_ptr<KokoroBackend> create_hip_kokoro_backend(HipRuntime *shared_rt = nullptr,
                                                         const HipRuntimeConfig *rt_cfg = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_KOKORO_BACKEND_H */
