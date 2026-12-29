/*
 * Cinder: engine/orpheus_tts_model.h
 *
 * Orpheus-3B TTS engine implementing polymorphic TtsEngine:
 * Llama-3.2 3B backbone (DualGpuEngine or synthetic token stream) ->
 * 7-token SNAC frame unpacker -> sliding-window SNAC 24 kHz vocoder + WSOLA.
 */
#ifndef CINDER_ENGINE_ORPHEUS_TTS_MODEL_H
#define CINDER_ENGINE_ORPHEUS_TTS_MODEL_H

#include "core/orpheus_config.h"
#include "scheduler.h"
#include "snac_decoder_backend.h"
#include "text/tokenizer.h"
#include "tts_engine.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace cinder
{

struct OrpheusGenParams {
	std::vector<int32_t> prompt_ids;
	uint32_t max_tokens = 16384u;
	float temperature = 0.6f;
	float top_p = 0.9f;
	float repeat_penalty = 1.1f;
	uint64_t seed = 0u;
	bool has_seed = false;
	std::atomic<bool> *cancel_flag = nullptr;
};

using OrpheusTokenStreamFn = std::function<int(const OrpheusGenParams &params,
                                               const std::function<void(int32_t)> &on_token,
                                               bool &out_cancelled, std::string *err)>;

class OrpheusTtsEngine final : public TtsEngine
{
public:
	OrpheusTtsEngine() = default;

	/* Initialize with a live DualGpuEngine (inline so CPU-only test binaries need not link scheduler.o). */
	int init(DualGpuEngine *llm, const OrpheusTtsConfig &cfg,
	         std::unique_ptr<SnacDecoderBackend> snac, std::string *err = nullptr)
	{
		if (!llm) {
			if (err)
				*err = "OrpheusTtsEngine: null DualGpuEngine";
			return -EINVAL;
		}
		const std::string blabel = std::string(exec_mode_name(llm->options().mode)) + "+" +
		                           (snac ? snac->name() : "none");
		OrpheusTokenStreamFn fn = [llm](const OrpheusGenParams &gp,
		                                const std::function<void(int32_t)> &on_tok,
		                                bool &out_cancelled, std::string *gerr) -> int {
			GenerateRequest greq;
			greq.prompt_ids = gp.prompt_ids;
			greq.max_tokens = gp.max_tokens;
			greq.temperature = gp.temperature;
			greq.top_p = gp.top_p;
			greq.repeat_penalty = gp.repeat_penalty;
			greq.seed = gp.seed;
			greq.has_seed = gp.has_seed;
			greq.cancel_flag = gp.cancel_flag;
			RunStats stats;
			const int rc = llm->generate(
				greq, stats,
				[&on_tok](int32_t tid, const std::string &) { on_tok(tid); }, gerr);
			out_cancelled = stats.cancelled;
			return rc;
		};
		return init_with_token_stream(llm->tokenizer(), cfg, std::move(snac), std::move(fn),
		                              blabel, err);
	}

	/* Initialize with a custom token stream (used by offline unit tests). */
	int init_with_token_stream(const Tokenizer &tok, const OrpheusTtsConfig &cfg,
	                           std::unique_ptr<SnacDecoderBackend> snac,
	                           OrpheusTokenStreamFn stream_fn, std::string backend_label,
	                           std::string *err = nullptr);

	const char *arch_name() const override
	{
		return "orpheus_tts";
	}
	const char *mode_name() const override
	{
		return "orpheus";
	}
	const char *backend_name() const override
	{
		return backend_label_.c_str();
	}
	bool is_ready() const override
	{
		return ready_;
	}
	uint32_t output_sample_rate() const override
	{
		return cfg_.output_sample_rate;
	}
	std::vector<std::string> supported_voices() const override
	{
		return cfg_.supported_voices();
	}

	int build_prompt_tokens(std::string_view text, std::string_view voice,
	                        std::string &out_resolved_voice,
	                        std::vector<int32_t> &out_prompt_ids,
	                        std::string *err = nullptr) const;

	int synthesize(const TtsRequest &req, TtsResult &out, std::string *err = nullptr) override;

private:
	bool ready_ = false;
	OrpheusTtsConfig cfg_;
	Tokenizer tok_;
	std::unique_ptr<SnacDecoderBackend> snac_;
	OrpheusTokenStreamFn stream_fn_;
	std::string backend_label_ = "none";
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_ORPHEUS_TTS_MODEL_H */
