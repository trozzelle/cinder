/*
 * Cinder: engine/lora.h
 *
 * Canonical LoRA adapter IR, zero-dependency multi-format loader
 * (HF PEFT safetensors, MLX-LM adapters.safetensors, GGUF LoRA),
 * CLI spec parser, fused-projection target resolver, and CPU residual kernel.
 */
#ifndef CINDER_ENGINE_LORA_H
#define CINDER_ENGINE_LORA_H

#include "model_config.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cinder
{

enum class LoraFormat : uint8_t {
	Unknown = 0,
	HfPeft = 1,   /* Hugging Face PEFT: adapter_config.json + adapter_model.safetensors */
	MlxLm = 2,    /* MLX-LM: adapter_config.json (lora_parameters) + adapters.safetensors */
	GgufLora = 3, /* llama.cpp GGUF LoRA: general.type="adapter", adapter.type="lora" */
};

const char *lora_format_name(LoraFormat fmt);

enum class LoraTarget : uint8_t {
	Unknown = 0,
	AttnQ = 1,
	AttnK = 2,
	AttnV = 3,
	AttnO = 4,
	AttnQkv = 5,
	AttnGate = 6,
	AttnQA = 7,
	AttnQB = 8,
	AttnKvAMqa = 9,
	AttnKvB = 10,
	FfnGate = 11,
	FfnUp = 12,
	FfnDown = 13,
	FfnGateUp = 14,
	SsmOut = 15,
	LmHead = 16,
};

const char *lora_target_name(LoraTarget target);

struct LoraSlotKey {
	int32_t layer_idx = -1; /* -1 for non-layer targets (LmHead), >= 0 for blk.<L>.* */
	LoraTarget target = LoraTarget::Unknown;

	bool valid() const
	{
		return target != LoraTarget::Unknown &&
		       (target == LoraTarget::LmHead ? layer_idx == -1 : layer_idx >= 0);
	}
	bool operator==(const LoraSlotKey &o) const
	{
		return layer_idx == o.layer_idx && target == o.target;
	}
	bool operator<(const LoraSlotKey &o) const
	{
		if (layer_idx != o.layer_idx)
			return layer_idx < o.layer_idx;
		return static_cast<uint8_t>(target) < static_cast<uint8_t>(o.target);
	}
};

struct LoraSlotKeyHash {
	size_t operator()(const LoraSlotKey &k) const noexcept
	{
		return (static_cast<size_t>(static_cast<uint32_t>(k.layer_idx + 1)) << 8) ^
		       static_cast<size_t>(k.target);
	}
};

/* Parse a canonical Cinder tensor name (e.g. "blk.0.attn_q.weight", "output.weight") into LoraSlotKey. */
LoraSlotKey lora_slot_key_from_canonical(std::string_view canon_name);

struct LoraTensor {
	LoraSlotKey key{};
	std::string canonical_name; /* e.g. "blk.0.attn_q.weight" or "output.weight" */
	uint32_t in_dim = 0u;
	uint32_t out_dim = 0u;
	uint32_t rank = 0u;
	float base_scale = 1.0f;     /* alpha/r, alpha/sqrt(r) (rsLoRA), or MLX scale */
	std::vector<uint16_t> a_f16; /* [rank, in_dim] row-major IEEE-754 FP16 */
	std::vector<uint16_t> b_f16; /* [out_dim, rank] row-major IEEE-754 FP16 */

	size_t payload_bytes() const
	{
		return (a_f16.size() + b_f16.size()) * sizeof(uint16_t);
	}
};

struct LoraAdapter {
	std::string name;
	std::string path;
	LoraFormat format = LoraFormat::Unknown;
	uint32_t max_rank = 0u;
	std::array<uint8_t, 16> content_fingerprint{};
	std::vector<LoraTensor> tensors; /* sorted by LoraSlotKey */

	size_t memory_bytes() const
	{
		size_t total = 0u;
		for (const LoraTensor &t : tensors)
			total += t.payload_bytes();
		return total;
	}

	const LoraTensor *find_tensor(LoraSlotKey key) const;
};

/* CLI / router LoRA specification: "[<name>=]<path>[:<scale>]" */
struct LoraSpec {
	std::string name;
	std::string path;
	float scale = 1.0f;
	bool default_active = true; /* true for unnamed specs, false for named specs */
};

/* Parse "[<name>=]<path>[:<scale>]"; validates name charset and finite scale. */
bool parse_lora_spec(std::string_view s, LoraSpec &out, std::string *err = nullptr);

/* Active runtime adapter binding handed to LoraCapability::set_active_loras(). */
struct ActiveLoraBinding {
	uint32_t adapter_id = 0u;
	float scale = 1.0f;
};

/*
 * Mapping from a LoRA tensor onto the base projection tensor loaded by a backend.
 * When a base model uses fused attn_qkv (Phi-3/4, ModernBERT), fused ffn_gate_up, or
 * fused LinearAttention attn_qkvz, split adapter tensors (AttnQ/AttnK/AttnV,
 * FfnGate/FfnUp, or AttnQkv/AttnGate) accumulate into the corresponding
 * [out_offset, out_offset + out_dim) slice of the fused output.
 */
struct ResolvedLoraTarget {
	LoraSlotKey base_key{};
	uint32_t out_offset = 0u;
	uint32_t out_dim = 0u;
};

bool resolve_lora_target_for_model(const LoraTensor &t, const ModelConfig &cfg,
                                   bool layer_has_fused_qkv, bool layer_has_fused_gate_up,
                                   ResolvedLoraTarget &out, std::string *err = nullptr,
                                   bool layer_has_fused_qkvz = false);

/*
 * Load and validate a LoRA adapter from a local path (directory or .safetensors / .gguf file).
 * Auto-detects HF PEFT, MLX-LM, and GGUF LoRA formats. When `cfg != nullptr`, validates
 * layer bounds and canonical tensor mapping against the target model architecture.
 */
int load_lora_adapter(const std::string &path, const ModelConfig *cfg, LoraAdapter &out,
                      std::string *err = nullptr);

/*
 * CPU FP32 reference residual:
 *   tmp[t, r] = sum_k x[t, k] * a_f32[r, k]
 *   y[t, out_offset + o] += eff_scale * sum_r tmp[t, r] * b_f32[o, r]
 */
void lora_add_residual_cpu(const float *x, uint32_t n_tokens, uint32_t in_dim, const float *a_f32,
                           const float *b_f32, uint32_t rank, uint32_t out_dim, uint32_t out_stride,
                           uint32_t out_offset, float eff_scale, float *y);

} /* namespace cinder */

#endif /* CINDER_ENGINE_LORA_H */
