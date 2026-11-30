/*
 * Cinder Stage 2b.1: engine/scheduler.h
 *
 * DualGpuEngine orchestrating all 5 execution modes (single-metal, single-hip,
 * layer-split, speculative, prefill-decode) plus single-cpu reference over
 * ComputeBackend + Stage 2a libcinder_metal / cinder_metal_ring.
 */
#ifndef CINDER_ENGINE_SCHEDULER_H
#define CINDER_ENGINE_SCHEDULER_H

#include "backend.h"
#include "cinder_metal.h"
#include "cinder_metal_ring.h"
#include "gguf.h"
#include "model_config.h"
#include "tokenizer.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace cinder {

enum class ExecMode : uint32_t {
	SingleCpu     = 0,
	SingleMetal   = 1,
	SingleHip     = 2,
	LayerSplit    = 3,
	Speculative   = 4,
	PrefillDecode = 5,
};

using GpuChoice = BackendKind;

struct EngineOptions {
	ExecMode    mode          = ExecMode::SingleMetal;
	std::string model_path;
	std::string draft_model_path;

	/* Layer-split options */
	uint32_t  split_layer = 0; /* 0 = auto n_layers / 2 */
	GpuChoice first_gpu   = GpuChoice::Hip;
	GpuChoice second_gpu  = GpuChoice::Metal;

	/* Prefill-decode options */
	GpuChoice prefill_gpu = GpuChoice::Hip;
	GpuChoice decode_gpu  = GpuChoice::Metal;

	/* Speculative decoding options */
	GpuChoice draft_gpu    = GpuChoice::Hip;
	GpuChoice target_gpu   = GpuChoice::Metal;
	uint32_t  draft_tokens = 4;

	/* Runtime & sampling */
	uint32_t    context_len   = 2048;
	uint32_t    max_tokens    = 64;
	uint32_t    prefill_chunk = 128;
	float       temperature   = 0.0f; /* 0 = greedy */
	float       top_p         = 0.95f;
	uint32_t    top_k         = 40;
	uint64_t    seed          = 42;
	bool        wire_f32      = false; /* false = compact FP16 over TB5 */
	bool        force_staged  = false; /* CINDER_METAL_FLAG_FORCE_STAGED A/B */
	bool        dump_logits   = false;

	/* HIP paths */
	std::string hip_lib_path;
	std::string hsaco_path;
};

struct RunStats {
	uint32_t prompt_tokens      = 0;
	uint32_t generated_tokens   = 0;
	double   prefill_ms         = 0.0;
	double   decode_ms          = 0.0;
	double   handoff_total_us   = 0.0;
	uint64_t handoff_count      = 0;
	double   state_transfer_ms  = 0.0;
	size_t   state_transfer_bytes = 0;

	/* Speculative stats */
	uint64_t spec_drafted       = 0;
	uint64_t spec_accepted      = 0;
	uint64_t spec_rounds        = 0;

	bool     shared_zero_copy   = false;
	std::vector<int32_t> generated_ids;
	std::vector<float>   last_logits; /* populated when dump_logits == true */

	double prefill_tok_s() const
	{
		return prefill_ms > 0.0 ? (static_cast<double>(prompt_tokens) * 1e3 / prefill_ms) : 0.0;
	}
	double decode_tok_s() const
	{
		return (decode_ms > 0.0 && generated_tokens > 1u)
			       ? (static_cast<double>(generated_tokens - 1u) * 1e3 / decode_ms)
			       : 0.0;
	}
	double mean_handoff_us() const
	{
		return handoff_count > 0 ? (handoff_total_us / static_cast<double>(handoff_count)) : 0.0;
	}
	double spec_accept_rate() const
	{
		return spec_drafted > 0 ? (static_cast<double>(spec_accepted) / static_cast<double>(spec_drafted)) : 0.0;
	}
};

using TokenCallback = std::function<void(int32_t token_id, const std::string &piece)>;

class DualGpuEngine {
public:
	DualGpuEngine() = default;
	~DualGpuEngine();

	DualGpuEngine(const DualGpuEngine &) = delete;
	DualGpuEngine &operator=(const DualGpuEngine &) = delete;

	int  init(const EngineOptions &opts, std::string *err = nullptr);
	void shutdown();

	const ModelConfig &config() const { return cfg_; }
	const Tokenizer   &tokenizer() const { return tok_; }

	int generate(const std::vector<int32_t> &prompt_ids,
		     uint32_t max_tokens,
		     RunStats &stats,
		     const TokenCallback &on_token = nullptr,
		     std::string *err = nullptr);

private:
	EngineOptions opts_;
	GgufFile      gguf_;
	GgufFile      draft_gguf_;
	ModelConfig   cfg_;
	ModelConfig   draft_cfg_;
	Tokenizer     tok_;

	cinder_metal_ctx_t  *mctx_      = nullptr;
	cinder_metal_buf_t  *shared_    = nullptr;
	cinder_metal_ring_t *ring_      = nullptr;

	std::unique_ptr<ComputeBackend> primary_;   /* single / first / prefill / target */
	std::unique_ptr<ComputeBackend> secondary_; /* second / decode / draft */

	std::unique_ptr<ComputeBackend> make_backend(GpuChoice choice, std::string *err);
	void sync_backends();
	int alloc_shared_arena(size_t arena_bytes,
			       uint32_t slot_count,
			       size_t slot_stride,
			       std::string *err);
	int prefill_chunks(ComputeBackend *backend,
			   const std::vector<int32_t> &prompt_ids,
			   uint32_t layer_start,
			   uint32_t layer_end,
			   uint32_t &last_n_out);
	bool emit_token(int32_t tok,
			uint32_t max_tokens,
			RunStats &stats,
			const TokenCallback &on_token);
	int decode_single_backend(ComputeBackend *backend,
				  const ModelConfig &cfg,
				  int32_t cur_tok,
				  uint32_t pos,
				  uint32_t max_tokens,
				  std::vector<float> &logits,
				  std::mt19937_64 &rng,
				  RunStats &stats,
				  const TokenCallback &on_token,
				  std::string *err,
				  const char *err_prefix);

	int run_single(const std::vector<int32_t> &prompt_ids,
		       uint32_t max_tokens,
		       RunStats &stats,
		       const TokenCallback &on_token,
		       std::string *err);
	int run_layer_split(const std::vector<int32_t> &prompt_ids,
			    uint32_t max_tokens,
			    RunStats &stats,
			    const TokenCallback &on_token,
			    std::string *err);
	int run_speculative(const std::vector<int32_t> &prompt_ids,
			    uint32_t max_tokens,
			    RunStats &stats,
			    const TokenCallback &on_token,
			    std::string *err);
	int run_prefill_decode(const std::vector<int32_t> &prompt_ids,
			       uint32_t max_tokens,
			       RunStats &stats,
			       const TokenCallback &on_token,
			       std::string *err);
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_SCHEDULER_H */
