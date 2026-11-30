/*
 * Cinder Stage 2b.1: engine/backend.h
 *
 * Symmetric ComputeBackend interface implemented identically by:
 *   - CpuRefBackend  (FP32 offline reference oracle)
 *   - MetalBackend   (Apple Silicon Metal 4 over libcinder_metal.dylib)
 *   - HipBackend     (AMD R9700 gfx1201 via dlopen libamdhip64.dylib)
 */
#ifndef CINDER_ENGINE_BACKEND_H
#define CINDER_ENGINE_BACKEND_H

#include "cinder_metal.h"
#include "cinder_metal_hip.h"
#include "gguf.h"
#include "model_config.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace cinder {

enum class BackendKind : uint32_t {
	Cpu   = 0,
	Metal = 1,
	Hip   = 2,
};

class ComputeBackend {
public:
	virtual ~ComputeBackend() = default;

	virtual BackendKind kind() const = 0;
	virtual std::string device_name() const = 0;

	/*
	 * Upload weights for layers [layer_start, layer_end), plus token_embd if
	 * load_embed == true and output_norm + lm_head if load_head == true.
	 *
	 * Lifetime note: MetalBackend and HipBackend copy weights into GPU memory,
	 * whereas CpuRefBackend retains non-owning TensorView pointers into gguf's
	 * mmap'd region; callers must keep gguf open for the lifetime of a loaded
	 * CpuRefBackend.
	 */
	virtual int load_model(const GgufFile &gguf,
			       const ModelConfig &cfg,
			       uint32_t layer_start,
			       uint32_t layer_end,
			       bool load_embed,
			       bool load_head) = 0;

	/* Allocate FP16 KV cache (full-attn) and recurrent conv/DeltaNet states (linear). */
	virtual int  alloc_state(uint32_t max_seq_len) = 0;
	virtual void reset_state() = 0;

	/* Snapshot / restore recurrent conv1d + DeltaNet states for speculative rollback. */
	virtual int snapshot_recurrent_state() = 0;
	virtual int rollback_recurrent_state() = 0;

	/* Forward primitives on internal backend-owned FP32 hidden buffer [n_tokens, d_model]. */
	virtual int embed_tokens(const int32_t *token_ids, uint32_t n_tokens) = 0;
	virtual int run_layer_range(uint32_t layer_start,
				    uint32_t layer_end,
				    uint32_t pos,
				    uint32_t n_tokens) = 0;
	virtual int final_norm_and_lm_head(uint32_t n_tokens,
					   bool last_token_only,
					   float *logits_out) = 0;

	/*
	 * Zero-copy hidden-state transfer against a Stage 2a cinder_metal_buf_t slot.
	 * wire_f32 == false converts FP32 <-> FP16 (2 B/elem); true transfers raw FP32.
	 */
	virtual int write_hidden_to_shared(cinder_metal_buf_t *shared,
					   size_t byte_offset,
					   uint32_t n_tokens,
					   bool wire_f32) = 0;
	virtual int read_hidden_from_shared(cinder_metal_buf_t *shared,
					    size_t byte_offset,
					    uint32_t n_tokens,
					    bool wire_f32) = 0;

	/*
	 * Per-layer state export/import for prefill-decode mode:
	 *   - FullAttention:   FP16 K + V for [pos_start, pos_start + n_tokens)
	 *   - LinearAttention: fixed-size FP32 conv1d rolling state + DeltaNet S matrix
	 */
	virtual size_t layer_state_bytes(uint32_t layer, uint32_t n_tokens) const = 0;
	virtual int    export_layer_state(uint32_t layer,
					  uint32_t pos_start,
					  uint32_t n_tokens,
					  cinder_metal_buf_t *shared,
					  size_t byte_offset) = 0;
	virtual int    import_layer_state(uint32_t layer,
					  uint32_t pos_start,
					  uint32_t n_tokens,
					  cinder_metal_buf_t *shared,
					  size_t byte_offset) = 0;

	/* Ensure current thread has this backend's device context bound (e.g. hipSetDevice). */
	virtual int bind_thread() { return 0; }

	/* Synchronize pending GPU work on this backend. */
	virtual int sync() = 0;

	/*
	 * Optional HIP host-mapped allocator callbacks exposed by HipBackend so
	 * DualGpuEngine allocates zero-copy shared arenas via cinder_metal_hip_alloc()
	 * without opening a second dlopen/HIP context.
	 */
	virtual const struct cinder_metal_hip_fns *hip_alloc_fns() const { return nullptr; }
};

std::unique_ptr<ComputeBackend> create_cpu_backend();
std::unique_ptr<ComputeBackend> create_metal_backend(cinder_metal_ctx_t *mctx);
std::unique_ptr<ComputeBackend> create_hip_backend(const std::string &hip_lib_path,
						   const std::string &hsaco_path);

} /* namespace cinder */

#endif /* CINDER_ENGINE_BACKEND_H */
