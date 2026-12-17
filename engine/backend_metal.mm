/*
 * Cinder Stage 2b.1 / 2b.2: engine/backend_metal.mm
 *
 * Apple Silicon Metal 4 ComputeBackend implementation (-fno-objc-arc, explicit
 * @autoreleasepool, manual retain/release) matching CpuRefBackend across:
 *   - Llama, Qwen2, Qwen3 (full GQA attention)
 *   - Qwen3.5 / Qwen3.6 (hybrid Gated DeltaNet linear + gated full attention)
 *   - Qwen3.5 / Qwen3.6 MoE (qwen35moe: top-K routed experts + gated shared expert + expert-split)
 *   - Qwen3.8-Flash-Next (qwen4exp: mHC + QSA sparse indexer + lazy-mmap PLE + GDN sigmoid + MoE + MTP)
 *   - GLM-5.3-Flash (glm5_next: generalized mHC + Kimi Delta Attention + DSA sparse MLA + noaux_tc MoE + MTP)
 *   - GGML types: F32, F16, BF16, Q4_0, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL
 *   - Zero-replay per-token recurrent state ring (DeltaNet + PLE)
 *   - Zero-copy Stage 2a macrdna_metal_buf_t hidden, state, expert-split & MTP transfers
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "artifact_paths.h"
#include "backend.h"
#include "backend_state_coordinator.h"
#include "dflash2_model.h"
#include "eagle3_model.h"
#include "encoder_model.h"
#include "ggml_dequant.h"
#include "glm5_model.h"
#include "head_screen.h"
#include "metal_quant_ops.h"
#include "metal_residency.h"
#include "model_weight_manifest.h"
#include "mla_model.h"
#include "moe_cold_cpu.h"
#include "moe_expert_cache.h"
#include "quant_format.h"
#include "rope_math.h"
#include "moe_grouping.h"
#include "prefill_kernels.h"
#include "scope_types.h"
#include "kernels/metal_params.h"
#include "vision_preprocess.h"
#include <unordered_map>
#include "metal_ops_embedded.inc"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unistd.h>
#include <unordered_set>
#include <vector>

namespace cinder {
namespace {

inline size_t align16(size_t n)
{
	return (n + 15u) & ~size_t{15u};
}

/* Threadgroup bytes of mla_prefill_flash (layout documented in mla_ops.metal). */
inline size_t mla_flash_tg_bytes(uint32_t dq, uint32_t dv)
{
	const size_t dqp = (dq + 7u) & ~size_t{7u};
	const size_t dvp = (dv + 7u) & ~size_t{7u};
	const size_t dmax = std::max(dqp, dvp);
	size_t b = 0u;
	b += 32u * (dqp + 8u) * 2u;   /* sh_Q: 32 query rows, half */
	b += 16u * (dmax + 8u) * 2u;  /* sh_KV: one 16-position K / V tile, half */
	b += 32u * 16u * 4u;          /* sh_S */
	b += 32u * 16u * 2u;          /* sh_P */
	b += 4u * 64u * 4u;           /* o_fix: one 8x8 tile per simdgroup */
	b += 3u * 32u * 4u;           /* sh_m, sh_l, sh_alpha */
	return align16(b);
}

inline void release_buf(id<MTLBuffer> &buf)
{
	if (buf != nil) {
		[buf release];
		buf = nil;
	}
}

inline void release_pso(id<MTLComputePipelineState> &pso)
{
	if (pso != nil) {
		[pso release];
		pso = nil;
	}
}

inline uint8_t *slot_ptr(id<MTLBuffer> buf, uint32_t slot_id, size_t slot_bytes)
{
	return (buf != nil)
	       ? (static_cast<uint8_t *>([buf contents]) + static_cast<size_t>(slot_id) * slot_bytes)
	       : nullptr;
}

inline void zero_buf_slot(id<MTLBuffer> buf, uint32_t slot_id, size_t slot_bytes)
{
	if (buf != nil && slot_bytes > 0u)
		std::memset(slot_ptr(buf, slot_id, slot_bytes), 0, slot_bytes);
}

inline void unpack_batch_items(const BatchItem *items,
			       uint32_t n_items,
			       uint32_t *slot_ids,
			       uint32_t *positions)
{
	for (uint32_t i = 0u; i < n_items; i++) {
		slot_ids[i]  = items[i].slot_id;
		positions[i] = items[i].pos;
	}
}

/*
 * Which part of a layer's FFN sublayer to encode. A cached MoE layer is split around the routed
 * experts, which the host runs between two command buffers: Pre ends after the router, Post
 * resumes with the expert output in proj_buf_.
 */
enum class MoeStage { Full, Pre, Post };

struct SlotBatchSpec {
	uint32_t        slot_id         = 0u;
	uint32_t        pos             = 0u;
	uint32_t        n_tokens        = 0u;
	const uint32_t *batch_slot_ids  = nullptr;
	const uint32_t *batch_positions = nullptr;

	bool is_batched() const { return batch_slot_ids != nullptr; }

	static SlotBatchSpec single(uint32_t slot_id, uint32_t pos, uint32_t n_tokens)
	{
		return SlotBatchSpec{slot_id, pos, n_tokens, nullptr, nullptr};
	}

	static SlotBatchSpec batched(const uint32_t *slot_ids,
				     const uint32_t *positions,
				     uint32_t n_items)
	{
		return SlotBatchSpec{0u, 0u, n_items, slot_ids, positions};
	}
};

bool read_file_to_string(const std::string &path, std::string &out)
{
	std::ifstream ifs(path, std::ios::in | std::ios::binary);
	if (!ifs.is_open())
		return false;
	std::ostringstream oss;
	oss << ifs.rdbuf();
	out = oss.str();
	return !out.empty();
}

bool canonical_path_within_dir(const std::string &canonical_path,
			       const std::string &canonical_root)
{
	if (canonical_root.empty() || canonical_path.empty())
		return false;
	if (canonical_root == "/")
		return canonical_path[0] == '/';
	return canonical_path.size() > canonical_root.size() &&
	       canonical_path.compare(0u, canonical_root.size(), canonical_root) == 0 &&
	       canonical_path[canonical_root.size()] == '/';
}

int inline_local_metal_includes_impl(const std::string &src,
				     const std::string &canonical_file,
				     const std::string &canonical_root,
				     std::unordered_set<std::string> &active,
				     std::string &out,
				     uint32_t depth)
{
	if (depth >= 16u) {
		std::fprintf(stderr,
			     "MetalBackend: local #include nesting depth exceeded in '%s'\n",
			     canonical_file.c_str());
		return -ELOOP;
	}
	const size_t slash = canonical_file.find_last_of('/');
	const std::string dir = (slash != std::string::npos)
				? canonical_file.substr(0u, slash + 1u)
				: std::string{};
	out.clear();
	out.reserve(src.size());

	size_t pos = 0u;
	while (pos < src.size()) {
		const size_t nl = src.find('\n', pos);
		const size_t line_end = (nl == std::string::npos) ? src.size() : nl;
		const std::string line = src.substr(pos, line_end - pos);

		size_t i = 0u;
		while (i < line.size() && (line[i] == ' ' || line[i] == '\t'))
			i++;
		bool inlined = false;
		static constexpr const char kInc[] = "#include";
		if (line.compare(i, sizeof(kInc) - 1u, kInc) == 0) {
			size_t j = i + sizeof(kInc) - 1u;
			while (j < line.size() && (line[j] == ' ' || line[j] == '\t'))
				j++;
			if (j < line.size() && line[j] == '"') {
				const size_t q_end = line.find('"', j + 1u);
				if (q_end == std::string::npos) {
					std::fprintf(stderr,
						     "MetalBackend: malformed #include directive in '%s'\n",
						     canonical_file.c_str());
					return -EINVAL;
				}
				const std::string rel = line.substr(j + 1u, q_end - j - 1u);
				if (rel.empty() || rel[0] == '/') {
					std::fprintf(stderr,
						     "MetalBackend: rejected empty or absolute #include \"%s\" in '%s'\n",
						     rel.c_str(), canonical_file.c_str());
					return -EACCES;
				}
				const std::string candidate = dir + rel;
				char resolved[PATH_MAX];
				if (::realpath(candidate.c_str(), resolved) == nullptr) {
					std::fprintf(stderr,
						     "MetalBackend: cannot resolve local #include \"%s\" from '%s'\n",
						     rel.c_str(), canonical_file.c_str());
					return -ENOENT;
				}
				const std::string canonical_inc(resolved);
				if (!canonical_path_within_dir(canonical_inc, canonical_root)) {
					std::fprintf(stderr,
						     "MetalBackend: local #include \"%s\" escapes kernel root '%s'\n",
						     rel.c_str(), canonical_root.c_str());
					return -EACCES;
				}
				if (active.find(canonical_inc) != active.end()) {
					std::fprintf(stderr,
						     "MetalBackend: cyclic local #include \"%s\" in '%s'\n",
						     rel.c_str(), canonical_file.c_str());
					return -ELOOP;
				}
				std::string inc_src;
				if (!read_file_to_string(canonical_inc, inc_src)) {
					std::fprintf(stderr,
						     "MetalBackend: failed reading local #include '%s'\n",
						     canonical_inc.c_str());
					return -ENOENT;
				}
				active.insert(canonical_inc);
				std::string inc_expanded;
				int rc = inline_local_metal_includes_impl(inc_src, canonical_inc,
									  canonical_root, active,
									  inc_expanded, depth + 1u);
				active.erase(canonical_inc);
				if (rc != 0)
					return rc;
				out.append(inc_expanded);
				if (!out.empty() && out.back() != '\n')
					out.push_back('\n');
				inlined = true;
			}
		}
		if (!inlined) {
			out.append(line);
			if (nl != std::string::npos)
				out.push_back('\n');
		}
		if (nl == std::string::npos)
			break;
		pos = nl + 1u;
	}
	return 0;
}

int inline_local_metal_includes(const std::string &src,
				const std::string &source_path,
				std::string &out)
{
	char resolved[PATH_MAX];
	if (::realpath(source_path.c_str(), resolved) == nullptr) {
		std::fprintf(stderr,
			     "MetalBackend: cannot resolve kernel source path '%s'\n",
			     source_path.c_str());
		return -ENOENT;
	}
	const std::string canonical_src(resolved);
	const size_t slash = canonical_src.find_last_of('/');
	const std::string canonical_root =
		(slash == std::string::npos) ? std::string{}
		: (slash == 0u) ? std::string("/")
		: canonical_src.substr(0u, slash);
	if (canonical_root.empty())
		return -EINVAL;
	std::unordered_set<std::string> active;
	active.insert(canonical_src);
	return inline_local_metal_includes_impl(src, canonical_src, canonical_root, active, out, 0u);
}

bool ends_with(const std::string &s, const char *suffix)
{
	const size_t n = std::strlen(suffix);
	return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

/* -------------------------------------------------------------------------- */
/* Metal weight & state structs                                               */
/* -------------------------------------------------------------------------- */

struct MetalMhcWeights {
	id<MTLBuffer> norm_w   = nil;
	MetalWeight   down_inject;
	MetalWeight   down;
	MetalWeight   up;
	MetalWeight   inject;
	uint32_t      low_rank = 0u;
	bool          is_fused = false;
	bool          valid    = false;
};

/*
 * DeepSeek-family Multi-head Latent Attention projections of one layer (cfg.arch == DeepSeekMla).
 * Every matrix goes through the quantization registry, so any checkpoint format works; kv_b alone
 * is dequantized once into the FP16 absorbed-weight cache w_kvb [n_heads * (qk_nope + v_head)]
 * [kv_lora] that both the absorbed decode kernels and the prefill decompression GEMM read.
 */
struct MetalMlaWeights {
	bool          present      = false;
	bool          has_q_lora   = false;
	MetalWeight   q;            /* direct Q (q_lora_rank == 0) */
	MetalWeight   q_a;
	MetalWeight   q_b;
	MetalWeight   kv_a;
	id<MTLBuffer> q_bias       = nil;
	id<MTLBuffer> q_a_bias     = nil;
	id<MTLBuffer> kv_a_bias    = nil;
	id<MTLBuffer> q_a_norm_w   = nil;
	id<MTLBuffer> kv_a_norm_w  = nil;
	id<MTLBuffer> w_kvb        = nil;
};

/*
 * GLM-5.3 generalized mHC parameters of one sub-layer site (the attention or the FFN side of a layer). fn / base stay FP32
 * and the three scales host-side: glm5_mhc_pre runs the flat-stream projection and the Sinkhorn mix in FP32 on every matmul
 * path, so the residual mixing never sees an FP16 operand rounding.
 */
struct MetalGlm5Hc {
	id<MTLBuffer> fn       = nil; /* [(2 + hc) * hc][hc * d_model] */
	id<MTLBuffer> base     = nil; /* [(2 + hc) * hc] */
	float         scale[3] = {1.0f, 1.0f, 1.0f};
	bool          valid    = false;
};

/* Kimi Delta Attention of one layer; its q / k / v / output projections are the layer's attn_q / attn_k / attn_v / attn_output. */
struct MetalKdaWeights {
	bool          present  = false;
	MetalWeight   f_a;            /* decay gate: [d_model, head_dim] */
	MetalWeight   f_b;            /* [head_dim, width] */
	MetalWeight   g_a;            /* output gate: [d_model, head_dim] */
	MetalWeight   g_b;            /* [head_dim, width] */
	MetalWeight   b;              /* [d_model, num_heads] */
	id<MTLBuffer> conv_w   = nil; /* FP32 [3 * width][conv_kernel]: q, k, v channels */
	id<MTLBuffer> a_log    = nil; /* FP32 [num_heads] */
	id<MTLBuffer> dt_bias  = nil; /* FP32 [width] */
	id<MTLBuffer> o_norm_w = nil; /* FP32 [head_dim] */
};

/* DSA indexer of one MLA layer (the attention projections are lw.mla). The key-pool gate and bias exist only for kpool > 1. */
struct MetalDsaWeights {
	bool          present  = false;
	MetalWeight   wq_b;           /* indexer queries from the normalized q_a latent */
	MetalWeight   wk;             /* indexer key from the layer input */
	MetalWeight   weights_proj;   /* per-head score weights */
	MetalWeight   pool_gate;      /* key-pool gate (kpool > 1) */
	id<MTLBuffer> k_norm_w = nil; /* FP32 LayerNorm weight [head_dim] */
	id<MTLBuffer> k_norm_b = nil; /* FP32 LayerNorm bias [head_dim]; nil: none */
	id<MTLBuffer> ape      = nil; /* FP32 key-pool position bias [kpool][head_dim] (kpool > 1) */
};

struct MetalLayerWeights {
	LayerKind kind = LayerKind::FullAttention;

	id<MTLBuffer>   attn_norm_w = nil;
	id<MTLBuffer>   ffn_norm_w  = nil;
	MetalMhcWeights hc_attn;
	MetalMhcWeights hc_ffn;

	/* DeepSeek-family MLA attention; its output projection is attn_output below */
	MetalMlaWeights mla;

	/* GLM-5.3 (Glm5Next): generalized mHC at the attention / FFN sites (the norms above stay in use), KDA, DSA indexer */
	MetalGlm5Hc     glm5_hc_attn;
	MetalGlm5Hc     glm5_hc_ffn;
	MetalKdaWeights kda;
	MetalDsaWeights dsa;

	/* FullAttention */
	MetalWeight   attn_q;
	MetalWeight   attn_k;
	MetalWeight   attn_v;
	MetalWeight   attn_output;
	id<MTLBuffer> attn_q_bias      = nil;
	id<MTLBuffer> attn_k_bias      = nil;
	id<MTLBuffer> attn_v_bias      = nil;
	id<MTLBuffer> attn_output_bias = nil;
	bool has_fused_qkv = false;
	bool split_fused_qkv = false;
	MetalWeight attn_qkv_full;
	id<MTLBuffer> attn_qkv_bias = nil;
	id<MTLBuffer> attn_q_norm_w    = nil;
	id<MTLBuffer> attn_k_norm_w    = nil;
	id<MTLBuffer> attn_sinks = nil;
	bool has_output_gate = false;
	bool use_rope = true;
	bool use_weightless_qk_norm = false;
	bool use_attn_temp = false;
	uint32_t n_kv_heads = 0u;
	uint32_t head_dim = 0u;
	int32_t kv_source_layer = -1;
	bool k_eq_v = false;
	bool has_v_norm_weightless = false;

	/* Bidirectional encoder: LayerNorm biases and post-sublayer norms */
	id<MTLBuffer> attn_norm_b = nil;
	id<MTLBuffer> ffn_norm_b = nil;
	id<MTLBuffer> attn_post_norm_w = nil;
	id<MTLBuffer> attn_post_norm_b = nil;
	id<MTLBuffer> ffn_post_norm_w = nil;
	id<MTLBuffer> ffn_post_norm_b = nil;

	/* QSA Sparse Indexer (qwen4exp FullAttention layers) */
	bool          has_qsa      = false;
	uint32_t      qsa_kpool    = 0u;
	MetalWeight   idx_q;
	MetalWeight   idx_k;
	id<MTLBuffer> idx_q_norm_w = nil;
	id<MTLBuffer> idx_k_norm_w = nil;

	/* LinearAttention (Qwen3.5 / Qwen3.6 / Qwen4Exp Gated DeltaNet) */
	MetalWeight   attn_qkv;
	MetalWeight   attn_gate;
	MetalWeight   ssm_alpha;
	MetalWeight   ssm_beta;
	MetalWeight   ssm_out;
	id<MTLBuffer> ssm_dt_bias  = nil;
	id<MTLBuffer> ssm_a        = nil;
	id<MTLBuffer> ssm_conv1d_w = nil;
	id<MTLBuffer> ssm_norm_w   = nil;

	/*
	 * Mamba-2 (Nemotron-H, Granite 4.0 Hybrid, Bamba) and ShortConv (LFM2): ssm_in is the fused input
	 * projection; ssm_conv1d_w ([channel][k]), ssm_norm_w and ssm_out are shared with the DeltaNet fields.
	 */
	MetalWeight ssm_in;
	id<MTLBuffer> ssm_in_bias = nil;
	id<MTLBuffer> ssm_conv1d_bias = nil;
	id<MTLBuffer> ssm_out_bias = nil;
	id<MTLBuffer> ssm_d = nil;

	/* Non-gated ReLU^2 experts / shared expert and the Nemotron-H latent MoE bottleneck */
	bool moe_non_gated = false;
	bool shared_non_gated = false;
	uint32_t moe_latent_dim = 0u;
	MetalWeight moe_latent_down;
	MetalWeight moe_latent_up;
	id<MTLBuffer> moe_latent_down_bias = nil;
	id<MTLBuffer> moe_latent_up_bias = nil;

	/* PLE Per-Layer N-Gram Hash Embeddings (qwen4exp) */
	bool          has_ple               = false;
	uint32_t      ple_layer_idx         = 0u;
	MetalWeight   ple_key;
	MetalWeight   ple_value;
	id<MTLBuffer> ple_key_norm_w        = nil;
	id<MTLBuffer> ple_hidden_norm_w     = nil;
	id<MTLBuffer> ple_conv_norm_w       = nil;
	id<MTLBuffer> ple_conv1d_w          = nil;
	uint32_t      ple_n_groups          = 1u;
	uint32_t      ple_key_streams       = 1u;
	uint32_t      ple_conv_streams      = 1u;
	bool          ple_k_norm_per_stream = false;
	bool          ple_h_norm_per_stream = false;
	bool          ple_c_norm_per_stream = false;

	/* Dense SwiGLU FFN */
	MetalWeight ffn_gate;
	MetalWeight ffn_up;
	MetalWeight ffn_down;

	/* Bidirectional encoder FFN: fused gate | up projection and optional biases (a 2-matrix GELU FFN leaves ffn_gate empty) */
	bool has_ffn_gate_up = false;
	MetalWeight ffn_gate_up;
	id<MTLBuffer> ffn_gate_up_bias = nil;
	id<MTLBuffer> ffn_gate_bias = nil;
	id<MTLBuffer> ffn_up_bias = nil;
	id<MTLBuffer> ffn_down_bias = nil;

	/* MoE FFN (qwen35moe / qwen4exp) */
	bool              is_moe            = false;
	bool              moe_fused_gate_up = false;
	uint32_t          exp_start         = 0u;
	uint32_t          exp_end           = 0u;
	MetalWeight       ffn_gate_inp;
	MetalExpertWeight ffn_gate_exps;
	MetalExpertWeight ffn_up_exps;
	MetalExpertWeight ffn_gate_up_exps;
	MetalExpertWeight ffn_down_exps;
	id<MTLBuffer> moe_router_bias = nil;       /* [n_experts] (noaux_tc or pre-gate bias) */
	id<MTLBuffer> moe_gate_up_exps_bias = nil; /* [n_local, 2 * d_ff_exp] FP32 */
	id<MTLBuffer> moe_gate_exps_bias = nil;    /* [n_local, d_ff_exp] FP32 */
	id<MTLBuffer> moe_up_exps_bias = nil;      /* [n_local, d_ff_exp] FP32 */
	id<MTLBuffer> moe_down_exps_bias = nil;    /* [n_local, d_model] FP32 */

	/*
	 * Cached MoE layer: the GPU holds `moe_cache_slots` expert slots (and [slots, row] bias rows)
	 * instead of [exp_start, exp_end); misses stream from the ModelStore via tv_moe_* metadata.
	 */
	bool moe_cached = false;
	uint32_t moe_cache_slots = 0u;
	TensorView tv_moe_gate_up;
	TensorView tv_moe_gate;
	TensorView tv_moe_up;
	TensorView tv_moe_down;
	TensorView tv_moe_gate_up_bias;
	TensorView tv_moe_gate_bias;
	TensorView tv_moe_up_bias;
	TensorView tv_moe_down_bias;
	id<MTLBuffer> moe_gate_f16 =
		nil; /* swiglu_limit layers: FP16 [n_local][d_ff_exp][d_model] */
	id<MTLBuffer> moe_up_f16 = nil;
	id<MTLBuffer> moe_router_scale = nil;     /* [d_model] (Gemma 4 router.scale) */
	id<MTLBuffer> moe_per_expert_scale = nil; /* [n_experts] (Gemma 4 per_expert_scale) */
	id<MTLBuffer> ffn_pre_norm_2_w = nil;     /* [d_model] (Gemma 4 pre_ffw_norm_2) */
	id<MTLBuffer> ffn_post_norm_1_w = nil;    /* [d_model] (Gemma 4 post_ffw_norm_1) */
	id<MTLBuffer> ffn_post_norm_2_w = nil;    /* [d_model] (Gemma 4 post_ffw_norm_2) */

	bool has_gemma4_ple = false;
	MetalWeight gemma4_ple_inp_gate;
	MetalWeight gemma4_ple_proj;
	id<MTLBuffer> gemma4_ple_post_norm_w = nil;
	float layer_output_scale = 1.0f;

	/* Gemma 3n AltUp / Laurel / Gaussian Top-K sparsity */
	bool has_altup = false;
	id<MTLBuffer> altup_correct_coef = nil; /* FP32 [p * p] */
	id<MTLBuffer> altup_predict_coef = nil; /* FP32 [p * p * p] */
	id<MTLBuffer> altup_correct_scale =
		nil; /* FP32 [d_model] (nil when cfg.altup_correct_scale is false) */
	id<MTLBuffer> altup_router_norm_w = nil; /* FP32 [d_model] */
	MetalWeight altup_router;                /* [d_model, p] */
	bool has_laurel = false;
	MetalWeight laurel_l;                   /* [d_model, laurel_rank] */
	MetalWeight laurel_r;                   /* [laurel_rank, d_model] */
	id<MTLBuffer> laurel_post_norm_w = nil; /* FP32 [d_model] */
	float ffn_sparsity_std_mul = -std::numeric_limits<float>::infinity();

	bool          has_shared_expert  = false;
	id<MTLBuffer> ffn_gate_inp_shexp = nil;
	MetalWeight   ffn_gate_shexp;
	MetalWeight   ffn_up_shexp;
	MetalWeight   ffn_down_shexp;
};

struct MetalMtpWeights {
	bool              loaded      = false;
	id<MTLBuffer>     enorm_w     = nil;
	id<MTLBuffer>     hnorm_w     = nil;
	id<MTLBuffer>     head_norm_w = nil;
	uint32_t          enorm_dim   = 0u;
	uint32_t          hnorm_dim   = 0u;
	MetalWeight       eh_proj;
	MetalMhcWeights   hc_head;
	MetalLayerWeights layer;
};

struct MetalDflash2Layer {
	id<MTLBuffer> input_ln_w = nil;
	id<MTLBuffer> post_ln_w = nil;
	MetalWeight q_proj;
	MetalWeight k_proj;
	MetalWeight v_proj;
	MetalWeight o_proj;
	id<MTLBuffer> q_bias = nil;
	id<MTLBuffer> k_bias = nil;
	id<MTLBuffer> v_bias = nil;
	id<MTLBuffer> o_bias = nil;
	id<MTLBuffer> q_norm_w = nil;
	id<MTLBuffer> k_norm_w = nil;
	MetalWeight attn_conv_proj;
	id<MTLBuffer> attn_conv_base = nil;
	MetalWeight mlp_conv_proj;
	id<MTLBuffer> mlp_conv_base = nil;
	MetalWeight gate_proj;
	MetalWeight up_proj;
	MetalWeight down_proj;
	id<MTLBuffer> ring_k = nil;
	id<MTLBuffer> ring_v = nil;
};

struct MetalDflash2 {
	bool loaded = false;
	DFlash2Config cfg;
	uint32_t H = 0u, I = 0u, n_head = 0u, n_kv = 0u, head_dim = 0u;
	uint32_t q_dim = 0u, kv_dim = 0u, B = 0u, V = 0u, kv_cap = 0u, n_taps = 0u;
	uint32_t R = 0u, topk = 1u, ks = 0u, group_size = 0u;
	bool has_selector = false;
	bool own_embed = false;
	bool own_head = false;
	bool head_2b = false;
	MetalWeight fc;
	id<MTLBuffer> fc_b = nil;
	id<MTLBuffer> hidden_norm_w = nil;
	id<MTLBuffer> norm_w = nil;
	std::vector<MetalDflash2Layer> layers;
	MetalWeight embed;
	MetalWeight head;
	id<MTLBuffer> head_codes2 = nil;
	id<MTLBuffer> head_scales2 = nil;
	MetalWeight sel_proj;
	id<MTLBuffer> pred_cb = nil;
	id<MTLBuffer> succ_cb = nil;
	id<MTLBuffer> x = nil, xn = nil, xc = nil, q = nil, k = nil, v = nil, attn = nil;
	id<MTLBuffer> proj = nil, conv = nil, craw = nil, gate = nil, up = nil, out_h = nil;
	id<MTLBuffer> logits = nil, proj_h = nil, topk_ids = nil, topk_unary = nil;
	id<MTLBuffer> out_tok = nil, tok_ids = nil;
	id<MTLBuffer> ctx_raw = nil, ctx_proj = nil, ctx_k = nil, ctx_v = nil;
	std::vector<int32_t> host_tok_ids;
	std::vector<int32_t> host_out_tok;
};

struct LoraProjectAParams {
	uint64_t x_byte_offset;
	uint32_t in_dim;
	uint32_t rank;
	uint32_t n_tokens;
	uint32_t pad0;
	uint32_t pad1;
	uint32_t pad2;
};
static_assert(sizeof(LoraProjectAParams) == 32u, "LoraProjectAParams must be 32 bytes");

struct LoraProjectBParams {
	uint64_t y_byte_offset;
	uint32_t out_stride;
	uint32_t out_offset;
	uint32_t out_dim;
	uint32_t rank;
	uint32_t n_tokens;
	float eff_scale;
};
static_assert(sizeof(LoraProjectBParams) == 32u, "LoraProjectBParams must be 32 bytes");

struct MetalLoraTarget {
	LoraSlotKey base_key{};
	uint32_t in_dim = 0u;
	uint32_t out_dim = 0u;
	uint32_t out_offset = 0u;
	uint32_t rank = 0u;
	float base_scale = 1.0f;
	id<MTLBuffer> a_buf = nil;
	id<MTLBuffer> b_buf = nil;

	MetalLoraTarget() = default;
	MetalLoraTarget(const MetalLoraTarget &) = delete;
	MetalLoraTarget &operator=(const MetalLoraTarget &) = delete;
	MetalLoraTarget(MetalLoraTarget &&o) noexcept
	    : base_key(o.base_key), in_dim(o.in_dim), out_dim(o.out_dim), out_offset(o.out_offset),
	      rank(o.rank), base_scale(o.base_scale), a_buf(o.a_buf), b_buf(o.b_buf)
	{
		o.a_buf = nil;
		o.b_buf = nil;
	}
	MetalLoraTarget &operator=(MetalLoraTarget &&o) noexcept
	{
		if (this != &o) {
			release();
			base_key = o.base_key;
			in_dim = o.in_dim;
			out_dim = o.out_dim;
			out_offset = o.out_offset;
			rank = o.rank;
			base_scale = o.base_scale;
			a_buf = o.a_buf;
			b_buf = o.b_buf;
			o.a_buf = nil;
			o.b_buf = nil;
		}
		return *this;
	}
	~MetalLoraTarget()
	{
		release();
	}

	void release()
	{
		release_buf(a_buf);
		release_buf(b_buf);
	}
};

struct MetalLoraAdapter {
	std::vector<MetalLoraTarget> targets;
};

struct ActiveMetalLoraEntry {
	const MetalLoraTarget *target = nullptr;
	float eff_scale = 1.0f;
};

inline constexpr uint32_t kEagle3MaxHeadDim = 256u;
inline constexpr uint32_t kEagle3IngestChunk = 128u;
inline constexpr uint32_t kEagle3DefaultDraftSteps = 16u;

struct MetalEagle3Layer {
	uint32_t attn_in_dim =
		0u; /* 2 * hidden_size on layer 0 (standard EAGLE-3) or hidden_size */
	id<MTLBuffer> input_ln_w = nil;
	id<MTLBuffer> hidden_norm_w = nil; /* optional */
	id<MTLBuffer> post_ln_w = nil;
	MetalWeight q_proj;
	MetalWeight k_proj;
	MetalWeight v_proj;
	MetalWeight o_proj;
	id<MTLBuffer> q_bias = nil;
	id<MTLBuffer> k_bias = nil;
	id<MTLBuffer> v_bias = nil;
	id<MTLBuffer> o_bias = nil;
	id<MTLBuffer> q_norm_w = nil;
	id<MTLBuffer> k_norm_w = nil;
	MetalWeight gate_proj;
	MetalWeight up_proj;
	MetalWeight down_proj;
	id<MTLBuffer> k_cache = nil;
	id<MTLBuffer> v_cache = nil;
};

struct MetalEagle3 {
	bool loaded = false;
	Eagle3Config cfg;
	uint32_t H = 0u;
	uint32_t I = 0u;
	uint32_t n_head = 0u;
	uint32_t n_kv = 0u;
	uint32_t head_dim = 0u;
	uint32_t q_dim = 0u;
	uint32_t kv_dim = 0u;
	uint32_t V = 0u;
	uint32_t DV = 0u;
	uint32_t n_taps = 0u;
	uint32_t kv_cap = 0u;
	uint32_t kv_len = 0u;
	uint64_t origin = 0u;
	uint64_t next_pos = 0u;
	uint32_t draft_cap = 0u;
	bool has_seed_hidden = false;
	bool own_embed = false;
	bool own_head = false;
	MetalWeight fc;
	id<MTLBuffer> fc_b = nil;
	id<MTLBuffer> norm_w = nil;
	id<MTLBuffer> d2t_dev = nil;
	std::vector<int32_t> host_d2t;
	std::vector<MetalEagle3Layer> layers;
	MetalWeight embed;
	MetalWeight head;
	/* scratch */
	id<MTLBuffer> x = nil;
	id<MTLBuffer> xn = nil;
	id<MTLBuffer> cat_in = nil;
	id<MTLBuffer> q = nil;
	id<MTLBuffer> k = nil;
	id<MTLBuffer> v = nil;
	id<MTLBuffer> attn = nil;
	id<MTLBuffer> proj = nil;
	id<MTLBuffer> gate = nil;
	id<MTLBuffer> up = nil;
	id<MTLBuffer> ctx_fused = nil;
	id<MTLBuffer> ctx_emb = nil;
	id<MTLBuffer> ctx_hid = nil;
	id<MTLBuffer> seed_hidden = nil;
	id<MTLBuffer> seed_bak = nil;
	id<MTLBuffer> cur_tok = nil;
	id<MTLBuffer> out_tok = nil;
	id<MTLBuffer> logits_step = nil;
	id<MTLBuffer> logits_steps = nil;
	std::vector<int32_t> host_tok_ids;
	std::vector<int32_t> host_out_tok;
	std::vector<float> host_logits_dv;
};

struct MetalLayerState {
	/* FullAttention head-major paged KV pools: [num_blocks, n_kv_heads, 16, row_bytes] */
	id<MTLBuffer> k_pool       = nil;
	id<MTLBuffer> v_pool       = nil;
	size_t        k_pool_bytes = 0u;
	size_t        v_pool_bytes = 0u;
	uint32_t ring_blocks =
		0u; /* > 0: bounded per-slot SWA ring (k_pool / v_pool hold only ring blocks) */
	uint32_t kv_cap_blocks = 0u; /* > 0: capacity (blocks) of paged k_pool / v_pool */
	uint32_t sliding_window =
		0u; /* > 0: attention restricted to the last sliding_window positions */
	bool rope_local = false; /* Layer uses the unscaled local rope_theta_local table */

	/* Contiguous FP16 KV cache (used ONLY by slot-0-only mtp_state_) */
	id<MTLBuffer> k_cache  = nil;
	id<MTLBuffer> v_cache  = nil;
	size_t        kv_bytes = 0u;

	/* QSA Sparse Indexer FP32 caches */
	id<MTLBuffer> idx_k_raw        = nil;
	id<MTLBuffer> idx_k_pool       = nil;
	size_t        idx_k_raw_bytes  = 0u;
	size_t        idx_k_pool_bytes = 0u;

	/* DSA indexer FP32 caches (per slot): per-token [key | pool gate] rows and the pooled block keys */
	id<MTLBuffer> dsa_idx        = nil;
	id<MTLBuffer> dsa_pool       = nil;
	size_t        dsa_idx_bytes  = 0u;
	size_t        dsa_pool_bytes = 0u;

	/* LinearAttention / KDA FP32 recurrent states + 1-slot snapshot + K+1 history ring */
	id<MTLBuffer> conv_state      = nil;
	id<MTLBuffer> delta_s         = nil;
	id<MTLBuffer> snap_conv_state = nil;
	id<MTLBuffer> snap_delta_s    = nil;
	id<MTLBuffer> hist_conv       = nil;
	id<MTLBuffer> hist_s          = nil;
	size_t        conv_bytes      = 0u;
	size_t        s_bytes         = 0u;
	uint32_t      hist_ssm_cursor = 0u;

	/* PLE dilated conv1d FP32 rolling state + snapshot + history ring */
	id<MTLBuffer> ple_conv_state      = nil;
	id<MTLBuffer> snap_ple_conv_state = nil;
	id<MTLBuffer> hist_ple_conv       = nil;
	size_t        ple_conv_bytes      = 0u;
	uint32_t      hist_ple_cursor     = 0u;
};

/* -------------------------------------------------------------------------- */
/* MetalBackend implementation                                                */
/* -------------------------------------------------------------------------- */

class MetalBackend final : public ComputeBackend, private DeviceStateAdapter {
public:
	MetalBackend() = default;

	~MetalBackend() override
	{
		(void)sync();
		@autoreleasepool {
			clear_state();
			clear_scratch();
			clear_weights();
			free_buf(dummy_buf_);
			residency_.shutdown();
			release_pipelines();
			if (library_ != nil) {
				[library_ release];
				library_ = nil;
			}
			if (metal4_library_ != nil) {
				[metal4_library_ release];
				metal4_library_ = nil;
			}
			if (queue_ != nil) {
				[queue_ release];
				queue_ = nil;
			}
			if (device_ != nil) {
				[device_ release];
				device_ = nil;
			}
		}
		if (owns_mctx_ && mctx_) {
			macrdna_metal_ctx_destroy(mctx_);
			mctx_ = nullptr;
		}
	}

	int init(macrdna_metal_ctx_t *mctx)
	{
		if (mctx) {
			mctx_      = mctx;
			owns_mctx_ = false;
		} else {
			int rc = macrdna_metal_ctx_create(&mctx_);
			if (rc != 0 || !mctx_)
				return rc != 0 ? rc : -ENODEV;
			owns_mctx_ = true;
		}

		struct macrdna_metal_device_info dinfo;
		std::memset(&dinfo, 0, sizeof(dinfo));
		if (macrdna_metal_get_device_info(mctx_, &dinfo) == 0) {
			recommended_working_set_bytes_ = dinfo.recommended_max_working_set_bytes;
			max_buffer_length_             = dinfo.max_buffer_length;
		}
		if (dinfo.name[0] != '\0')
			device_name_ = dinfo.name;
		else
			device_name_ = "Apple Silicon Metal";

		void *raw_dev   = macrdna_metal_ctx_mtl_device(mctx_);
		void *raw_queue = macrdna_metal_ctx_mtl_queue(mctx_);
		if (!raw_dev || !raw_queue)
			return -ENODEV;

		int rc = 0;
		@autoreleasepool {
			device_ = [static_cast<id<MTLDevice>>(raw_dev) retain];
			queue_  = [static_cast<id<MTLCommandQueue>>(raw_queue) retain];
			residency_.init(device_, queue_, "cinder.metal");

			dummy_buf_ = alloc_zero_buf(64u);
			if (dummy_buf_ == nil)
				return -ENOMEM;

			rc = compile_pipelines();
		}
		return rc;
	}

	void set_head_screen_mode(HeadScreenMode mode) override
	{
		head_screen_mode_ = mode;
	}

	BackendKind kind() const override { return BackendKind::Metal; }
	std::string device_name() const override { return device_name_; }
	uint64_t recommended_working_set_bytes() const override { return recommended_working_set_bytes_; }
	uint64_t max_buffer_length() const override { return max_buffer_length_; }
	MoeCacheStats moe_cache_stats() const override
	{
		return moe_cache_.stats();
	}

	/*
	 * Smallest per-layer bound of the quantized handlers' fixed grouped-MoE scratch, in tokens: above it a
	 * layer's grouped encode returns -ENOTSUP and that layer runs token by token
	 * (MetalQuantOps::max_grouped_moe_rows).
	 */
	uint32_t max_grouped_moe_prefill_tokens() const override
	{
		if (!moe_group_scratch_wanted())
			return 0u;
		uint32_t rows = 0u;
		auto bound = [&](const MetalLayerWeights &lw) {
			if (!lw.is_moe || lw.exp_end <= lw.exp_start || !lw.ffn_down_exps.valid() ||
			    lw.moe_gate_f16 != nil)
				return;
			const MetalExpertWeight &gate_w = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps : lw.ffn_gate_exps;
			const MetalExpertWeight &up_w   = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps : lw.ffn_up_exps;
			const uint32_t r = quant_reg_.max_grouped_moe_rows(
				gate_w, up_w, lw.moe_fused_gate_up, lw.ffn_down_exps, cfg_.d_model, cfg_.d_ff_expert);
			if (r != 0u)
				rows = (rows == 0u) ? r : std::min(rows, r);
		};
		for (const auto &layer : layers_)
			bound(layer);
		if (mtp_.loaded)
			bound(mtp_.layer);
		return (rows == 0u) ? 0u : std::max<uint32_t>(1u, rows / std::max<uint32_t>(1u, cfg_.n_experts_used));
	}

	/*
	 * Auto / Scalar / Wmma are always accepted. Mpp needs the Metal 4 companion library on an
	 * Apple10-class GPU (macOS 26+); without it the request fails with -ENOTSUP.
	 */
	int set_matmul_path(MatmulPath path) override
	{
		switch (path) {
		case MatmulPath::Auto:
		case MatmulPath::Scalar:
		case MatmulPath::Wmma:
			break;
		case MatmulPath::Mpp:
			if (!quant_reg_.has_metal4_mpp()) {
				std::fprintf(stderr, "MetalBackend: --matmul-path mpp unavailable: %s\n",
					     metal4_status_.empty() ? "Metal 4 companion library not loaded"
								    : metal4_status_.c_str());
				return -ENOTSUP;
			}
			break;
		default:
			return -EINVAL;
		}
		matmul_path_ = path;
		return 0;
	}

	/* Auto resolves to the fastest loaded path: Mpp with the Metal 4 library, else Wmma. */
	MatmulPath active_matmul_path() const override
	{
		if (matmul_path_ == MatmulPath::Auto)
			return quant_reg_.has_metal4_mpp() ? MatmulPath::Mpp : MatmulPath::Wmma;
		return matmul_path_;
	}

	int load_model(const ModelStore &gguf,
		       const ModelConfig &cfg,
		       uint32_t layer_start,
		       uint32_t layer_end,
		       bool load_embed,
		       bool load_head,
		       const ExpertSlice &slice = {}) override
	{
		if (!slice.experts_only) {
			for (uint32_t l = layer_start; l < layer_end && l < cfg.n_layers; l++) {
				if (cfg.qsa_compress_ratio(l) > 0u &&
				    cfg.layer_sliding_window(l) > 0u) {
					std::fprintf(
						stderr,
						"MetalBackend: combined QSA sparse attention and "
						"sliding-window layer %u is not supported\n",
						l);
					return -ENOTSUP;
				}
				const int32_t kv_src = cfg.kv_source_layer(l);
				if (kv_src >= 0 && (static_cast<uint32_t>(kv_src) < layer_start ||
				                    static_cast<uint32_t>(kv_src) >= layer_end)) {
					std::fprintf(stderr,
					             "MetalBackend: KV-shared layer %u references "
					             "producer %d outside partition [%u, %u)\n",
					             l, kv_src, layer_start, layer_end);
					return -EINVAL;
				}
			}
		}
		ModelWeightManifest manifest;
		WeightLoadPlan plan{layer_start, layer_end, load_embed, load_head, slice};
		int rc = resolve_model_weights(gguf, cfg, plan, manifest);
		if (rc != 0)
			return rc;
		if ((cfg.attn_logit_softcap > 0.0f || cfg.attn_scale_override > 0.0f) &&
		    (manifest.has_any_qsa || manifest.mtp.present)) {
			std::fprintf(
				stderr,
				"MetalBackend: attention logit softcap / scale override is not "
				"supported with QSA sparse attention or MTP\n");
			return -ENOTSUP;
		}
		if (manifest.has_any_mamba2) {
			/* Per-lane register state holds d_state <= 256; conv history lives in kernel registers. */
			if (cfg.ssm_key_dim == 0u || cfg.ssm_key_dim > 256u ||
			    cfg.ssm_conv_kernel == 0u || cfg.ssm_conv_kernel > 16u ||
			    cfg.ssm_key_heads == 0u ||
			    (cfg.ssm_val_heads % cfg.ssm_key_heads) != 0u ||
			    (cfg.effective_ssm_norm_groups() > 0u &&
			     (cfg.ssm_inner_dim % cfg.effective_ssm_norm_groups()) != 0u)) {
				std::fprintf(stderr,
				             "MetalBackend: unsupported Mamba-2 geometry "
				             "(d_state=%u conv_k=%u "
				             "heads=%u groups=%u)\n",
				             cfg.ssm_key_dim, cfg.ssm_conv_kernel,
				             cfg.ssm_val_heads, cfg.ssm_key_heads);
				return -ENOTSUP;
			}
		}
		if (manifest.has_any_shortconv &&
		    (cfg.shortconv_l_cache == 0u || cfg.shortconv_l_cache > 16u)) {
			std::fprintf(stderr,
			             "MetalBackend: unsupported ShortConv kernel length %u\n",
			             cfg.shortconv_l_cache);
			return -ENOTSUP;
		}
		if (manifest.has_any_moe && ffn_activation_is_non_gated(cfg.moe_ffn_act) &&
		    cfg.moe_ffn_act != FfnActivation::ReLU2) {
			std::fprintf(stderr, "MetalBackend: non-gated MoE experts support only "
			                     "ReLU^2 on Metal\n");
			return -ENOTSUP;
		}
		if (cfg.moe_latent_size > 0u && manifest.has_any_moe &&
		    !ffn_activation_is_non_gated(cfg.moe_ffn_act)) {
			std::fprintf(
				stderr,
				"MetalBackend: latent MoE requires non-gated ReLU^2 experts\n");
			return -ENOTSUP;
		}
		if (ffn_activation_is_non_gated(cfg.ffn_act) && !cfg.is_bidirectional() &&
		    cfg.ffn_act != FfnActivation::ReLU2) {
			std::fprintf(stderr, "MetalBackend: non-gated decoder FFN supports only "
			                     "ReLU^2 on Metal\n");
			return -ENOTSUP;
		}

		(void)sync();

		active_store_ = &gguf;
		struct StoreGuard {
			const ModelStore *&s;
			std::vector<uint8_t> &sc;
			std::vector<std::vector<uint8_t>> &psc;
			~StoreGuard()
			{
				s = nullptr;
				sc.clear();
				sc.shrink_to_fit();
				psc.clear();
				psc.shrink_to_fit();
			}
		} store_guard{active_store_, upload_scratch_, plane_scratch_};

		@autoreleasepool {
			clear_state();
			clear_scratch();
			clear_weights();

			cfg_             = cfg;
			layer_start_     = layer_start;
			layer_end_       = layer_end;
			experts_only_    = manifest.experts_only;
			exp_start_       = manifest.exp_start;
			exp_end_         = manifest.exp_end;
			has_embed_       = manifest.has_embed;
			has_head_        = manifest.has_head;
			max_seq_len_     = 0u;
			has_any_full_    = manifest.has_any_full;
			has_any_linear_  = manifest.has_any_linear;
			has_any_mamba2_ = manifest.has_any_mamba2;
			has_any_shortconv_ = manifest.has_any_shortconv;
			has_any_gate_    = manifest.has_any_gate;
			has_any_moe_     = manifest.has_any_moe;
			has_any_shexp_   = manifest.has_any_shexp;
			has_any_qsa_     = manifest.has_any_qsa;
			has_any_ple_     = manifest.has_any_ple;
			has_any_mla_     = manifest.has_any_mla;
			has_any_kda_     = manifest.has_any_kda;
			has_any_dsa_     = manifest.has_any_dsa;
			max_hc_low_rank_ = manifest.max_hc_low_rank;
			min_qsa_kpool_   = manifest.min_qsa_kpool;
			max_d_ff_        = manifest.max_d_ff;
			max_d_ff_shared_ = manifest.max_d_ff_shared;

			if (slice.cache_slots > 0u) {
				cached_store_ = &gguf;
				moe_cache_slots_req_ = slice.cache_slots;
				moe_cache_.init(cfg_.n_layers, slice.cold_tier,
				                slice.promote_threshold);
			}

			if (cfg_.uses_mla()) {
				rc = prepare_mla_backend();
				if (rc != 0)
					goto fail;
			} else if (cfg_.uses_noaux_tc_router()) {
				rc = ensure_noaux_router_pipeline();
				if (rc != 0)
					goto fail;
			}

			if (cfg_.is_glm5() && !experts_only_) {
				rc = prepare_glm5_backend();
				if (rc != 0)
					goto fail;
			}

			if (manifest.has_embed) {
				rc = upload_matrix_weight(*manifest.token_embd, token_embd_);
				if (rc != 0)
					goto fail;

				if (manifest.position_embd) {
					rc = upload_f32_tensor(
						manifest.position_embd,
						static_cast<size_t>(
							manifest.position_embd->nelements()),
						position_embd_buf_);
					if (rc != 0)
						goto fail;
					position_embd_rows_ = manifest.position_embd->dims[1];
				}
				if (manifest.token_type_embd) {
					rc = upload_f32_tensor(
						manifest.token_type_embd,
						static_cast<size_t>(
							manifest.token_type_embd->nelements()),
						token_type_embd_buf_);
					if (rc != 0)
						goto fail;
					token_type_rows_ = manifest.token_type_embd->dims[1];
				}
				if (manifest.token_embd_norm) {
					rc = upload_f32_tensor(manifest.token_embd_norm,
					                       cfg_.d_model, token_embd_norm_w_);
					if (rc != 0)
						goto fail;
				}
				if (manifest.token_embd_norm_bias) {
					rc = upload_f32_tensor(manifest.token_embd_norm_bias,
					                       cfg_.d_model, token_embd_norm_b_);
					if (rc != 0)
						goto fail;
				}
			}

			if (manifest.has_head) {
				if (manifest.hc_head.valid) {
					rc = upload_mhc_block(manifest.hc_head, hc_head_);
					if (rc != 0)
						goto fail;
				} else if (manifest.output_norm) {
					rc = upload_f32_tensor(manifest.output_norm, cfg_.d_model, output_norm_w_);
					if (rc != 0)
						goto fail;
					if (manifest.output_norm_bias) {
						rc = upload_f32_tensor(manifest.output_norm_bias,
						                       cfg_.d_model,
						                       output_norm_b_);
						if (rc != 0)
							goto fail;
					}
				}

				if (manifest.tied_lm_head && token_embd_.valid()) {
					lm_head_ = token_embd_;
					lm_head_.retain_buffers();
					residency_.track_weight(lm_head_);
				} else if (manifest.has_lm_head && manifest.lm_head) {
					rc = upload_matrix_weight(*manifest.lm_head, lm_head_);
					if (rc != 0)
						goto fail;
				} else {
					lm_head_ = {};
				}
			}

			/* Lazy mmap-backed PLE table on host (NEVER uploaded to Metal VRAM; single or sharded WeightBundle) */
			if (manifest.has_ple_table) {
				rc = load_ple_sharded_table_from_store(gguf, manifest, cfg_.ple_head_dim,
								       ple_table_, ple_table_shard_scratch_);
				if (rc != 0)
					goto fail;
				ple_table_scale_ = manifest.ple_table_scale;
			}

			if (manifest.gemma4_ple.present) {
				rc = load_gemma4_ple_weights(gguf, manifest.gemma4_ple);
				if (rc != 0)
					goto fail;
			}

			if (manifest.altup.present) {
				rc = upload_altup_stack(manifest.altup.proj_3d,
				                        manifest.altup.proj_list, altup_proj_);
				if (rc == 0)
					rc = upload_altup_stack(manifest.altup.unembd_proj_3d,
					                        manifest.altup.unembd_proj_list,
					                        altup_unembd_proj_);
				if (rc != 0)
					goto fail;
			}

			layers_.resize(manifest.layers.size());
			for (size_t i = 0u; i < manifest.layers.size(); i++) {
				rc = upload_layer(manifest.layers[i], layers_[i]);
				if (rc != 0)
					goto fail;
			}
			if (moe_cache_.enabled())
				moe_cache_.set_vram_bytes(moe_cache_vram_bytes_);

			if (manifest.mtp.present) {
				rc = upload_mtp_block(manifest.mtp);
				if (rc != 0)
					goto fail;
			}

			{
				const NSUInteger max_tg_mem = [device_ maxThreadgroupMemoryLength];
				if (cfg_.is_bidirectional()) {
					if (cfg_.head_dim > 512u || cfg_.n_kv_heads == 0u ||
					    (cfg_.n_heads % cfg_.n_kv_heads) != 0u ||
					    [pso_bidir_attn_ maxTotalThreadsPerThreadgroup] <
					            128u) {
						std::fprintf(stderr,
						             "MetalBackend: unsupported "
						             "bidirectional attention geometry "
						             "(heads=%u kv_heads=%u head_dim=%u)\n",
						             cfg_.n_heads, cfg_.n_kv_heads,
						             cfg_.head_dim);
						rc = -EINVAL;
						goto fail;
					}
				}
				if (has_any_full_ && !cfg_.uses_mla()) {
					const uint32_t max_hd = cfg_.max_head_dim();
					const size_t attn_dyn = align16(
						4u * static_cast<size_t>(max_hd) * sizeof(float));
					size_t attn_static = std::max({
						static_cast<size_t>([pso_gqa_attn_ staticThreadgroupMemoryLength]),
						static_cast<size_t>([pso_gqa_paged_ staticThreadgroupMemoryLength]),
						static_cast<size_t>([pso_gqa_paged_splitk_ staticThreadgroupMemoryLength]),
					});
					if (has_any_qsa_ && pso_gqa_attn_sparse_ != nil) {
						attn_static = std::max(
							attn_static,
							static_cast<size_t>([pso_gqa_attn_sparse_ staticThreadgroupMemoryLength]));
					}
					if (has_any_qsa_ && pso_gqa_attn_sparse_splitk_ != nil) {
						attn_static = std::max(
							attn_static,
							static_cast<size_t>([pso_gqa_attn_sparse_splitk_ staticThreadgroupMemoryLength]));
					}
					const size_t attn_tg = attn_dyn + attn_static;
					if (attn_tg > static_cast<size_t>(max_tg_mem)) {
						std::fprintf(
							stderr,
							"MetalBackend: head_dim=%u requires %zu B "
							"threadgroup memory (max %zu B)\n",
							max_hd, attn_tg,
							static_cast<size_t>(max_tg_mem));
						rc = -EINVAL;
						goto fail;
					}
				}
				if (has_any_linear_) {
					const size_t dn_dyn = align16(
						(2u * static_cast<size_t>(cfg_.ssm_key_dim) +
						 static_cast<size_t>(cfg_.ssm_val_dim)) * sizeof(float));
					const size_t dn_static = std::max(
						static_cast<size_t>([pso_deltanet_ staticThreadgroupMemoryLength]),
						static_cast<size_t>([pso_deltanet_batched_ staticThreadgroupMemoryLength]));
					const size_t dn_tg = dn_dyn + dn_static;
					if (dn_tg > static_cast<size_t>(max_tg_mem)) {
						std::fprintf(stderr,
							     "MetalBackend: DeltaNet requires %zu B threadgroup memory (max %zu B)\n",
							     dn_tg, static_cast<size_t>(max_tg_mem));
						rc = -EINVAL;
						goto fail;
					}
				}
			}

			if (!cfg_.uses_mla() && !cfg_.is_inkling2() && cfg_.encoder.use_rope) {
				const uint32_t rdim =
					(cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : cfg_.head_dim;
				if (rdim >= 2u) {
					std::vector<float> tbl;
					rc = compute_rope_inv_freq(rdim, cfg_.rope_theta,
					                           cfg_.rope_scaling, tbl,
					                           rope_mscale_);
					if (rc != 0)
						goto fail;
					rc = upload_rope_table(tbl, rope_inv_freq_buf_);
					if (rc != 0)
						goto fail;
					if (cfg_.rope_theta_local > 0.0f) {
						float local_ms = 1.0f;
						uint32_t local_rdim = rdim;
						if (!cfg_.layer_head_dims.empty()) {
							for (uint32_t l = 0u; l < cfg_.n_layers;
							     l++) {
								if (cfg_.is_swa_layer(l)) {
									local_rdim =
										cfg_.head_dim_for_layer(
											l);
									break;
								}
							}
						}
						rc = compute_rope_inv_freq(
							local_rdim, cfg_.rope_theta_local,
							RopeScalingParams{}, tbl, local_ms);
						if (rc != 0)
							goto fail;
						rc = upload_rope_table(tbl,
						                       rope_inv_freq_local_buf_);
						if (rc != 0)
							goto fail;
					}
				}
				/* 3D MRoPE: per-rotary-pair axis LUT (0 = T, 1 = H, 2 = W). */
				if (cfg_.has_mrope() && rdim >= 2u) {
					std::vector<uint8_t> lut;
					vision_build_mrope_axis_lut(cfg_.mrope, rdim, lut);
					if (lut.size() != static_cast<size_t>(rdim / 2u)) {
						rc = -EINVAL;
						goto fail;
					}
					release_buf(mrope_axis_lut_buf_);
					mrope_axis_lut_buf_ = upload_raw_buf(lut.data(), lut.size());
					if (mrope_axis_lut_buf_ == nil) {
						rc = -ENOMEM;
						goto fail;
					}
				}
				bool any_qsa = false;
				for (const auto &lw : layers_)
					any_qsa = any_qsa || (lw.has_qsa && lw.qsa_kpool > 0u);
				if (any_qsa && cfg_.indexer_head_dim >= 2u) {
					const uint32_t idx_hd = cfg_.indexer_head_dim;
					const uint32_t idx_rdim =
						(cfg_.rotary_dim > 0u && cfg_.rotary_dim < idx_hd)
							? cfg_.rotary_dim
							: idx_hd;
					float qsa_ms = 1.0f;
					std::vector<float> tbl;
					rc = compute_rope_inv_freq(idx_rdim, cfg_.rope_theta,
					                           RopeScalingParams{}, tbl,
					                           qsa_ms);
					if (rc != 0)
						goto fail;
					rc = upload_rope_table(tbl, qsa_rope_inv_freq_buf_);
					if (rc != 0)
						goto fail;
				}
			}

			rebuild_weight_slot_keys();

			{
				BackendStateGeometry geom{};
				geom.magic              = kSnapMagicMetal;
				geom.layer_start        = layer_start_;
				geom.layer_end          = layer_end_;
				geom.n_kv_heads         = cfg_.uses_mla() ? 1u : cfg_.n_kv_heads;
				/* An MLA cache row is the compressed [c_kv | k_pe] latent: one "KV head", no V. */
				geom.head_dim           = cfg_.uses_mla() ? cfg_.mla.kv_row_elems() : cfg_.head_dim;
				geom.latent_kv          = cfg_.uses_mla();
				geom.indexer_head_dim   = cfg_.indexer_head_dim;
				geom.experts_only       = experts_only_;
				geom.has_mtp            = mtp_.loaded;
				geom.mtp_dsa_idx_dim    = (mtp_.loaded && cfg_.is_glm5()) ? cfg_.glm5.dsa.head_dim : 0u;
				geom.has_ple            = cfg_.has_ple();
				geom.require_4b_align   = true;
				geom.require_mtl_buffer = true;
				geom.supports_swa_ring = true;
				geom.bidirectional = cfg_.is_bidirectional();
				if (!experts_only_) {
					const size_t conv_hist = (cfg_.ssm_conv_kernel > 1u)
									 ? static_cast<size_t>(cfg_.ssm_conv_kernel - 1u)
									 : 0u;
					const size_t conv_b = static_cast<size_t>(cfg_.ssm_qkv_dim) * conv_hist * sizeof(float);
					const size_t s_b    = static_cast<size_t>(cfg_.ssm_val_heads) *
							      cfg_.ssm_key_dim * cfg_.ssm_val_dim * sizeof(float);
					const size_t dil    = std::max<uint32_t>(1u, cfg_.ple_ngram_size);
					const size_t ple_h  = (cfg_.ple_conv_kernel > 1u)
									      ? static_cast<size_t>(cfg_.ple_conv_kernel - 1u) * dil
									      : 0u;
					const size_t ple_b  = static_cast<size_t>(cfg_.residual_dim()) * ple_h * sizeof(float);
					geom.layers.reserve(layers_.size());
					for (const auto &lw : layers_) {
						const uint32_t gl =
							layer_start_ +
							static_cast<uint32_t>(&lw - layers_.data());
						StateLayerDesc ld{};
						ld.kind = lw.kind;
						ld.has_qsa = (lw.has_qsa && lw.qsa_kpool > 0u);
						ld.sliding_window = cfg_.layer_sliding_window(gl);
						ld.qsa_kpool = lw.qsa_kpool;
						ld.n_kv_heads = cfg_.n_kv_heads_for_layer(gl);
						ld.head_dim = cfg_.uses_mla()
						                      ? cfg_.mla.kv_row_elems()
						                      : cfg_.head_dim_for_layer(gl);
						ld.kv_source_layer = cfg_.kv_source_layer(gl);
						if (lw.kind == LayerKind::LinearAttention ||
						    lw.kind == LayerKind::Mamba2) {
							ld.conv_bytes = conv_b;
							ld.s_elems    = s_b / sizeof(float);
						}
						if (lw.kind == LayerKind::ShortConv) {
							const size_t sc_hist =
								(cfg_.shortconv_l_cache > 1u)
									? static_cast<size_t>(
										  cfg_.shortconv_l_cache -
										  1u)
									: 0u;
							ld.conv_bytes =
								static_cast<size_t>(cfg_.d_model) *
								sc_hist * sizeof(float);
							ld.s_elems = 0u;
						}
						if (lw.kind == LayerKind::KdaLinearAttention) {
							ld.conv_bytes = cfg_.glm5.kda.conv_state_elems() * sizeof(float);
							ld.s_elems    = cfg_.glm5.kda.delta_state_elems();
						}
						if (lw.kind == LayerKind::DsaMla)
							ld.dsa_idx_dim = cfg_.glm5.dsa.head_dim;
						if (lw.has_ple)
							ld.ple_conv_bytes = ple_b;
						geom.layers.push_back(ld);
					}
				}
				state_coord_.configure(std::move(geom));
			}

			stage_head_screen(manifest, gguf);
			residency_.commit_if_dirty();
			return 0;

		fail:
			clear_weights();
			return rc;
		}
	}

	int alloc_state_paged(const KvPoolConfig &cfg) override
	{
		id<MTLBuffer> new_rope_buf = nil;
		float new_rope_mscale = rope_mscale_;
		bool update_longrope = false;
		if ((!layers_.empty() || mtp_.loaded) && cfg.max_seq_len > 0u &&
		    cfg_.rope_scaling.type == RopeScalingType::LongRope && !cfg_.uses_mla() &&
		    !cfg_.is_inkling2() && (!cfg_.is_bidirectional() || cfg_.encoder.use_rope)) {
			const uint32_t rdim =
				(cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : cfg_.head_dim;
			if (rdim >= 2u) {
				std::vector<float> tbl;
				const int rrc = compute_rope_inv_freq(
					rdim, cfg_.rope_theta, cfg_.rope_scaling, tbl,
					new_rope_mscale, cfg.max_seq_len);
				if (rrc != 0)
					return rrc;
				new_rope_buf = alloc_shared_buf(tbl.size() * sizeof(float));
				if (new_rope_buf == nil)
					return -ENOMEM;
				std::memcpy([new_rope_buf contents], tbl.data(),
				            tbl.size() * sizeof(float));
				update_longrope = true;
			}
		}
		const int rc = state_coord_.alloc_state_paged(cfg, *this);
		if (rc != 0) {
			release_buf(new_rope_buf);
			return rc;
		}
		if (update_longrope) {
			const int sync_rc = sync();
			release_buf(rope_inv_freq_buf_);
			rope_inv_freq_buf_ = new_rope_buf;
			rope_mscale_ = new_rope_mscale;
			if (sync_rc != 0)
				return sync_rc;
		}
		residency_.commit_if_dirty();
		return 0;
	}

	int grow_kv_pool(uint32_t new_num_blocks) override
	{
		return state_coord_.grow_kv_pool(new_num_blocks, *this);
	}

	bool can_reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) const override
	{
		return state_coord_.can_reserve_batch_kv_blocks(items, n_items);
	}

	int reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) override
	{
		return state_coord_.reserve_batch_kv_blocks(items, n_items);
	}

	uint32_t count_matching_prefix_blocks(const int32_t *token_ids, uint32_t n_tokens) const override
	{
		return state_coord_.count_matching_prefix_blocks(token_ids, n_tokens);
	}

	int match_and_pin_prefix_blocks(uint32_t slot_id,
					const int32_t *token_ids,
					uint32_t n_tokens,
					uint32_t &matched_tokens_out) override
	{
		return state_coord_.match_and_pin_prefix_blocks(slot_id, token_ids, n_tokens,
								matched_tokens_out);
	}

	int commit_full_kv_blocks(uint32_t slot_id,
				  const int32_t *all_token_ids,
				  uint32_t pos_start,
				  uint32_t n_tokens) override
	{
		return state_coord_.commit_full_kv_blocks(slot_id, all_token_ids, pos_start, n_tokens);
	}

	void truncate_slot_kv_blocks(uint32_t slot_id, uint32_t keep_blocks) override
	{
		state_coord_.truncate_slot_kv_blocks(slot_id, keep_blocks);
	}

	KvPoolStats kv_pool_stats() const override
	{
		return state_coord_.kv_pool_stats();
	}

	bool is_portable_pure_kv() const override { return state_coord_.is_portable_pure_kv(); }

	uint32_t max_slots() const override { return state_coord_.max_slots(); }

	void reset_slot(uint32_t slot_id) override
	{
		state_coord_.reset_slot(slot_id, *this);
	}

	void reset_state() override
	{
		clear_pending_multimodal();
		state_coord_.reset_state(*this);
	}

	int snapshot_recurrent_state() override
	{
		return copy_recurrent_states(true);
	}

	int rollback_recurrent_state() override
	{
		return copy_recurrent_states(false);
	}

	int set_recurrent_history_mode(bool enabled, uint32_t max_slots) override
	{
		int rc = sync();
		if (rc != 0)
			return rc;

		if (!enabled) {
			rec_history_enabled_   = false;
			rec_history_max_slots_ = 0u;
			for (auto &st : states_) {
				st.hist_ssm_cursor = 0u;
				st.hist_ple_cursor = 0u;
			}
			return 0;
		}
		if (max_slots == 0u)
			return -EINVAL;
		if (states_.size() != layers_.size())
			return -EINVAL;

		for (auto &st : states_) {
			st.hist_ssm_cursor = 0u;
			st.hist_ple_cursor = 0u;
		}

		if (max_slots > hist_alloc_slots_) {
			@autoreleasepool {
				bool oom = false;
				for (size_t idx = 0; idx < layers_.size(); idx++) {
					auto &st = states_[idx];
					release_buf(st.hist_conv);
					release_buf(st.hist_s);
					release_buf(st.hist_ple_conv);

					if (st.conv_bytes > 0u) {
						st.hist_conv = alloc_zero_buf(static_cast<size_t>(max_slots) * st.conv_bytes);
						if (st.hist_conv == nil) {
							oom = true;
							break;
						}
					}
					if (st.s_bytes > 0u) {
						st.hist_s = alloc_zero_buf(static_cast<size_t>(max_slots) * st.s_bytes);
						if (st.hist_s == nil) {
							oom = true;
							break;
						}
					}
					if (st.ple_conv_bytes > 0u) {
						st.hist_ple_conv = alloc_zero_buf(static_cast<size_t>(max_slots) * st.ple_conv_bytes);
						if (st.hist_ple_conv == nil) {
							oom = true;
							break;
						}
					}
				}
				if (oom) {
					for (auto &st : states_) {
						release_buf(st.hist_conv);
						release_buf(st.hist_s);
						release_buf(st.hist_ple_conv);
					}
					hist_alloc_slots_      = 0u;
					rec_history_enabled_   = false;
					rec_history_max_slots_ = 0u;
					return -ENOMEM;
				}
				hist_alloc_slots_ = max_slots;
			}
		}

		rec_history_enabled_   = true;
		rec_history_max_slots_ = max_slots;
		return 0;
	}

	int commit_recurrent_slot(uint32_t slot_idx) override
	{
		if (states_.size() != layers_.size())
			return -EINVAL;
		if (!rec_history_enabled_ || slot_idx >= rec_history_max_slots_)
			return -EINVAL;
		if (!has_any_recurrent_state() && !has_any_kda_ && !has_any_ple_)
			return 0;
		if (slot_idx >= hist_alloc_slots_)
			return -EINVAL;

		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;
			id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
			if (blit == nil)
				return -ENOMEM;

			for (size_t idx = 0; idx < layers_.size(); idx++) {
				auto &st = states_[idx];
				if (st.conv_bytes > 0u && st.hist_conv != nil && st.conv_state != nil &&
				    slot_idx < st.hist_ssm_cursor) {
					[blit copyFromBuffer:st.hist_conv
						sourceOffset:static_cast<NSUInteger>(static_cast<size_t>(slot_idx) * st.conv_bytes)
						    toBuffer:st.conv_state
					   destinationOffset:0u
							size:static_cast<NSUInteger>(st.conv_bytes)];
				}
				if (st.s_bytes > 0u && st.hist_s != nil && st.delta_s != nil &&
				    slot_idx < st.hist_ssm_cursor) {
					[blit copyFromBuffer:st.hist_s
						sourceOffset:static_cast<NSUInteger>(static_cast<size_t>(slot_idx) * st.s_bytes)
						    toBuffer:st.delta_s
					   destinationOffset:0u
							size:static_cast<NSUInteger>(st.s_bytes)];
				}
				if (st.ple_conv_bytes > 0u && st.hist_ple_conv != nil && st.ple_conv_state != nil &&
				    slot_idx < st.hist_ple_cursor) {
					[blit copyFromBuffer:st.hist_ple_conv
						sourceOffset:static_cast<NSUInteger>(static_cast<size_t>(slot_idx) * st.ple_conv_bytes)
						    toBuffer:st.ple_conv_state
					   destinationOffset:0u
							size:static_cast<NSUInteger>(st.ple_conv_bytes)];
				}
				st.hist_ssm_cursor = 0u;
				st.hist_ple_cursor = 0u;
			}

			[blit endEncoding];
			commit_cb(cb);
		}
		return 0;
	}

	int compute_gemma4_ple_tokens_metal(const int32_t *token_ids, uint32_t n_tokens,
	                                    bool batched)
	{
		if (!has_gemma4_ple_)
			return -EINVAL;
		const uint32_t d = cfg_.d_model;
		const uint32_t ple_d = cfg_.gemma4_ple_dim;
		const uint32_t n_local = static_cast<uint32_t>(layers_.size());
		const uint64_t ple_vocab = (cfg_.gemma4_ple_vocab_size > 0u)
		                                   ? cfg_.gemma4_ple_vocab_size
		                                   : cfg_.vocab_size;
		const uint64_t total_ple_cols = static_cast<uint64_t>(cfg_.n_layers) * ple_d;
		for (uint32_t t = 0u; t < n_tokens; t++) {
			if (batched && scope_disable_lookup_item(t))
				continue;
			const int32_t tid = token_ids[t];
			if (tid < 0 || static_cast<uint64_t>(tid) >= cfg_.vocab_size)
				return -EINVAL;
		}

		int rc = ensure_scratch(n_tokens);
		if (rc != 0)
			return rc;
		rc = sync();
		if (rc != 0)
			return rc;
		if (gemma4_ple_inp_buf_ == nil || gemma4_ple_cur_buf_ == nil ||
		    gemma4_ple_gate_buf_ == nil)
			return -ENOMEM;

		const float emb_scale = cfg_.embed_scale;
		const float tok_ple_scale = std::sqrt(static_cast<float>(ple_d));
		const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));
		const float inv_sqrt_2 = 1.0f / std::sqrt(2.0f);

		auto *inp_ptr = static_cast<float *>([gemma4_ple_inp_buf_ contents]);
		auto *cur_ptr = static_cast<float *>([gemma4_ple_cur_buf_ contents]);
		std::vector<float> tok_row;
		if (gemma4_ple_tok_ndims_ != 3u)
			tok_row.resize(static_cast<size_t>(total_ple_cols), 0.0f);

		for (uint32_t t = 0u; t < n_tokens; t++) {
			float *erow = inp_ptr + static_cast<size_t>(t) * d;
			if (batched && scope_disable_lookup_item(t)) {
				std::memset(erow, 0, static_cast<size_t>(d) * sizeof(float));
				for (uint32_t i = 0u; i < n_local; i++) {
					float *dst = cur_ptr +
					             (static_cast<size_t>(i) * scratch_tokens_ +
					              t) * ple_d;
					std::memset(dst, 0,
					            static_cast<size_t>(ple_d) * sizeof(float));
				}
				continue;
			}
			const uint64_t tid = static_cast<uint64_t>(token_ids[t]);
			dequant_weight_row(gemma4_ple_emb_bundle_, tid, d, erow);
			for (uint32_t j = 0u; j < d; j++)
				erow[j] *= emb_scale;

			if (tid < ple_vocab) {
				if (gemma4_ple_tok_ndims_ == 3u) {
					TensorView tok_2d{};
					if (slice_weight_expert_2d(gemma4_ple_tok_view_,
					                           static_cast<uint32_t>(tid), 0u,
					                           0u, tok_2d) != 0)
						return -EINVAL;
					const WeightBundle tok_b =
						weight_bundle_from_tensor_view(tok_2d);
					for (uint32_t i = 0u; i < n_local; i++) {
						const uint32_t gl = layer_start_ + i;
						float *dst = cur_ptr + (static_cast<size_t>(i) *
						                                scratch_tokens_ +
						                        t) * ple_d;
						dequant_weight_row(tok_b, gl, ple_d, dst);
						for (uint32_t j = 0u; j < ple_d; j++)
							dst[j] *= tok_ple_scale;
					}
				} else {
					dequant_weight_row(gemma4_ple_tok_bundle_, tid,
					                   total_ple_cols, tok_row.data());
					for (uint32_t i = 0u; i < n_local; i++) {
						const uint32_t gl = layer_start_ + i;
						const float *src = tok_row.data() +
						                   static_cast<size_t>(gl) * ple_d;
						float *dst = cur_ptr + (static_cast<size_t>(i) *
						                                scratch_tokens_ +
						                        t) * ple_d;
						for (uint32_t j = 0u; j < ple_d; j++)
							dst[j] = src[j] * tok_ple_scale;
					}
				}
			} else {
				for (uint32_t i = 0u; i < n_local; i++) {
					float *dst = cur_ptr +
					             (static_cast<size_t>(i) * scratch_tokens_ +
					              t) * ple_d;
					std::memset(dst, 0,
					            static_cast<size_t>(ple_d) * sizeof(float));
				}
			}
		}

		if (n_local > 0u) {
			@autoreleasepool {
				id<MTLCommandBuffer> cb = [queue_ commandBuffer];
				if (cb == nil)
					return -ENOMEM;
				id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
				if (enc == nil)
					return -ENOMEM;

				for (uint32_t i = 0u; i < n_local; i++) {
					const NSUInteger layer_byte_off =
						static_cast<NSUInteger>(i) * scratch_tokens_ *
						ple_d * sizeof(float);
					encode_matmul(enc, gemma4_ple_inp_buf_, n_tokens,
					              gemma4_ple_model_proj_layers_[i], nil,
					              gemma4_ple_gate_buf_);
					encode_vec_scale(enc, gemma4_ple_gate_buf_,
					                 n_tokens * ple_d, inv_sqrt_d);
					encode_rmsnorm(enc, gemma4_ple_gate_buf_, 0u,
					               gemma4_ple_proj_norm_w_,
					               gemma4_ple_gate_buf_, n_tokens, ple_d,
					               cfg_.rms_eps);
					encode_add_residual(enc, gemma4_ple_cur_buf_,
					                    gemma4_ple_gate_buf_, n_tokens * ple_d,
					                    layer_byte_off);
					encode_vec_scale(enc, gemma4_ple_cur_buf_, n_tokens * ple_d,
					                 inv_sqrt_2, layer_byte_off);
				}

				[enc endEncoding];
				commit_cb(cb);
			}
		}
		gemma4_ple_cur_tokens_ = n_tokens;
		return 0;
	}

	int set_ple_tokens_slot(uint32_t slot_id,
				const int32_t *token_ids,
				uint32_t pos,
				uint32_t n_tokens) override
	{
		if (n_tokens == 0u)
			return 0;
		if (!token_ids)
			return -EINVAL;
		if (!cfg_.needs_ple_tokens() || experts_only_)
			return 0;
		if (cfg_.has_gemma4_ple()) {
			if (slot_id >= max_slots_ || max_seq_len_ == 0u || pos > max_seq_len_ ||
			    n_tokens > max_seq_len_ - pos)
				return -EINVAL;
			if (scope_disable_lookup_slot()) {
				gemma4_ple_cur_tokens_ = 0u;
				return 0;
			}
			return compute_gemma4_ple_tokens_metal(token_ids, n_tokens, false);
		}
		if (!has_any_ple_)
			return 0;
		if (slot_id >= max_slots_ || max_seq_len_ == 0u ||
		    pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;
		if (scope_disable_lookup_slot())
			return 0;
		if (n_tokens <= kMaxBatchSlots) {
			BatchItem stack_items[kMaxBatchSlots];
			for (uint32_t t = 0u; t < n_tokens; t++)
				stack_items[t] = BatchItem{slot_id, pos + t};
			return set_ple_tokens_batched(stack_items, token_ids, n_tokens);
		}
		std::vector<BatchItem> items(n_tokens);
		for (uint32_t t = 0u; t < n_tokens; t++)
			items[t] = BatchItem{slot_id, pos + t};
		return set_ple_tokens_batched(items.data(), token_ids, n_tokens);
	}

	int set_ple_tokens_batched(const BatchItem *items,
				   const int32_t *token_ids,
				   uint32_t n_items) override
	{
		if (n_items == 0u)
			return 0;
		if (!items || !token_ids)
			return -EINVAL;
		if (!cfg_.needs_ple_tokens() || experts_only_)
			return 0;
		if (max_slots_ == 0u || max_seq_len_ == 0u)
			return -EINVAL;
		int vrc = validate_batch_items(items, n_items, max_slots(), max_seq_len_,
					       /*require_unique_slots=*/false);
		if (vrc != 0)
			return vrc;
		if (cfg_.has_gemma4_ple()) {
			bool any_enabled = false;
			for (uint32_t t = 0u; t < n_items; t++) {
				if (!scope_disable_lookup_item(t)) {
					any_enabled = true;
					break;
				}
			}
			if (!any_enabled) {
				gemma4_ple_cur_tokens_ = 0u;
				return 0;
			}
			return compute_gemma4_ple_tokens_metal(token_ids, n_items, true);
		}
		if (!has_any_ple_)
			return 0;

		bool any_enabled = false;
		for (uint32_t t = 0u; t < n_items; t++) {
			if (!scope_disable_lookup_item(t)) {
				any_enabled = true;
				break;
			}
		}
		if (!any_enabled)
			return 0;

		const bool has_eos = (cfg_.ple_eos_token_id >= 0);
		const int32_t eos  = has_eos ? cfg_.ple_eos_token_id : 0;
		if (ple_token_history_slots_.size() < max_slots_)
			ple_token_history_slots_.resize(max_slots_);

		int rc = ensure_scratch(n_items);
		if (rc != 0)
			return rc;
		rc = sync();
		if (rc != 0)
			return rc;

		for (uint32_t t = 0u; t < n_items; t++) {
			if (scope_disable_lookup_item(t))
				continue;
			auto &hist = ple_token_history_slots_[items[t].slot_id];
			if (hist.size() <= items[t].pos)
				hist.resize(static_cast<size_t>(items[t].pos) + 1u, eos);
			hist[items[t].pos] = token_ids[t];
		}

		const size_t n_ple_layers = std::max<size_t>(1u, cfg_.ple_layers.size());
		const uint32_t n_heads = cfg_.ple_n_heads;
		const uint32_t hdim    = cfg_.ple_head_dim;
		const uint32_t emb_dim = n_heads * hdim;
		const uint32_t ngram   = cfg_.ple_ngram_size;
		const size_t total_floats = n_ple_layers * static_cast<size_t>(scratch_tokens_) * emb_dim;
		if (ple_emb_buf_ == nil || emb_dim == 0u || ngram < 2u)
			return 0;

		float *dst_all = static_cast<float *>([ple_emb_buf_ contents]);
		if (!ple_table_.valid()) {
			std::memset(dst_all, 0, total_floats * sizeof(float));
			return 0;
		}

		for (size_t pl_idx = 0; pl_idx < n_ple_layers; pl_idx++) {
			float *layer_dst = dst_all + pl_idx * static_cast<size_t>(scratch_tokens_) * emb_dim;
			for (uint32_t t = 0; t < n_items; t++) {
				if (scope_disable_lookup_item(t))
					continue;
				const auto &hist = ple_token_history_slots_[items[t].slot_id];
				const uint32_t p = items[t].pos;
				float *tok_dst = layer_dst + static_cast<size_t>(t) * emb_dim;
				rc = gather_ple_ngram_embeddings_table(cfg_, hist, p, 1u,
								       pl_idx,
								       ple_table_,
								       ple_table_scale_,
								       tok_dst);
				if (rc != 0)
					return rc;
			}
		}

		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Multimodal hooks: visual-row injection, DeepStack, 3D MRoPE         */
	/* ------------------------------------------------------------------ */

	/* Row indices must be in range and unique (a duplicate would race in the scatter kernels). */
	static bool rows_valid_unique(const uint32_t *rows, uint32_t n_rows, uint32_t n_tokens)
	{
		std::vector<uint8_t> seen(n_tokens, 0u);
		for (uint32_t i = 0u; i < n_rows; i++) {
			if (rows[i] >= n_tokens || seen[rows[i]])
				return false;
			seen[rows[i]] = 1u;
		}
		return true;
	}

	int inject_token_embeddings(uint32_t n_tokens,
				    const uint32_t *row_indices,
				    const float *embeddings,
				    uint32_t n_rows) override
	{
		if (n_rows == 0u)
			return 0;
		if (!has_embed_ || !row_indices || !embeddings || n_tokens == 0u ||
		    scratch_tokens_ < n_tokens || hidden_buf_ == nil || pso_inject_rows_ == nil)
			return -EINVAL;
		if (!rows_valid_unique(row_indices, n_rows, n_tokens))
			return -EINVAL;
		int rc = 0;
		@autoreleasepool {
			id<MTLBuffer> rb = upload_transient_buf(
				row_indices, static_cast<size_t>(n_rows) * sizeof(uint32_t));
			id<MTLBuffer> eb = upload_transient_buf(
				embeddings,
				static_cast<size_t>(n_rows) * cfg_.d_model * sizeof(float));
			if (rb == nil || eb == nil) {
				rc = -ENOMEM;
			} else {
				id<MTLCommandBuffer> cb = [queue_ commandBuffer];
				id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
				if (enc == nil) {
					rc = -ENOMEM;
				} else {
					if (cfg_.has_altup())
						encode_altup_expand(enc, eb, n_rows, rb);
					else
						encode_rows_kernel(enc, pso_inject_rows_, n_tokens,
						                   rb, eb, n_rows);
					[enc endEncoding];
					commit_cb(cb);
				}
			}
			cinder::release_buf(rb);
			cinder::release_buf(eb);
		}
		return rc;
	}

	int set_deepstack_embeddings(uint32_t layer,
				     uint32_t n_tokens,
				     const uint32_t *row_indices,
				     const float *embeddings,
				     uint32_t n_rows) override
	{
		auto it = pending_deepstack_.find(layer);
		if (it != pending_deepstack_.end()) {
			cinder::release_buf(it->second.rows);
			cinder::release_buf(it->second.emb);
			pending_deepstack_.erase(it);
		}
		if (n_rows == 0u)
			return 0;
		if (!has_embed_ || !row_indices || !embeddings || n_tokens == 0u || pso_add_rows_ == nil)
			return -EINVAL;
		if (!rows_valid_unique(row_indices, n_rows, n_tokens))
			return -EINVAL;
		PendingDeepStack e;
		e.rows = upload_transient_buf(row_indices,
		                              static_cast<size_t>(n_rows) * sizeof(uint32_t));
		e.emb = upload_transient_buf(embeddings, static_cast<size_t>(n_rows) *
		                                                 cfg_.d_model * sizeof(float));
		if (e.rows == nil || e.emb == nil) {
			cinder::release_buf(e.rows);
			cinder::release_buf(e.emb);
			return -ENOMEM;
		}
		e.n_rows                = n_rows;
		pending_deepstack_[layer] = e;
		return 0;
	}

	int set_mrope_positions(const int32_t *pos_3d, uint32_t n_tokens) override
	{
		cinder::release_buf(pending_mrope_buf_);
		pending_mrope_tokens_ = 0u;
		if (n_tokens == 0u)
			return 0;
		if (!pos_3d || !cfg_.has_mrope() || mrope_axis_lut_buf_ == nil || pso_rope_mrope_ == nil)
			return -EINVAL;
		pending_mrope_buf_ = upload_transient_buf(pos_3d, static_cast<size_t>(n_tokens) *
		                                                          3u * sizeof(int32_t));
		if (pending_mrope_buf_ == nil)
			return -ENOMEM;
		pending_mrope_tokens_ = n_tokens;
		return 0;
	}

	int set_bidir_attention_spans(const uint32_t *max_k_pos, uint32_t n_tokens) override
	{
		cinder::release_buf(pending_bidir_buf_);
		pending_bidir_tokens_ = 0u;
		if (!max_k_pos || n_tokens == 0u)
			return 0;
		pending_bidir_buf_ = upload_transient_buf(max_k_pos, static_cast<size_t>(n_tokens) *
		                                                             sizeof(uint32_t));
		if (pending_bidir_buf_ == nil)
			return -ENOMEM;
		pending_bidir_tokens_ = n_tokens;
		return 0;
	}

	void set_slot_mrope_delta(uint32_t slot_id, int32_t delta) override
	{
		if (slot_id < slot_mrope_delta_.size())
			slot_mrope_delta_[slot_id] = delta;
	}

	int32_t slot_mrope_delta(uint32_t slot_id) const override
	{
		return slot_id < slot_mrope_delta_.size() ? slot_mrope_delta_[slot_id] : 0;
	}

	/* RoPE position of the token stored at KV index kv_pos: max(0, kv_pos + mrope_delta). KV storage stays linear. */
	uint32_t rope_position(uint32_t slot_id, uint32_t kv_pos) const
	{
		const int64_t delta = slot_id < slot_mrope_delta_.size() ? slot_mrope_delta_[slot_id] : 0;
		return static_cast<uint32_t>(std::max<int64_t>(0, static_cast<int64_t>(kv_pos) + delta));
	}

	/* Transient per-chunk multimodal inputs never outlive the run_layer_range_slot() call that consumes them. */
	void clear_pending_multimodal()
	{
		for (auto &kv : pending_deepstack_) {
			cinder::release_buf(kv.second.rows);
			cinder::release_buf(kv.second.emb);
		}
		pending_deepstack_.clear();
		cinder::release_buf(pending_mrope_buf_);
		pending_mrope_tokens_ = 0u;
		cinder::release_buf(pending_bidir_buf_);
		pending_bidir_tokens_ = 0u;
	}

	void encode_rows_kernel(id<MTLComputeCommandEncoder> enc,
				id<MTLComputePipelineState> pso,
				uint32_t n_tokens,
				id<MTLBuffer> rows,
				id<MTLBuffer> emb,
				uint32_t n_rows) const
	{
		InjectRowsParams ip{n_rows, cfg_.hc_mult, cfg_.d_model, n_tokens};
		[enc setComputePipelineState:pso];
		[enc setBuffer:hidden_buf_ offset:0 atIndex:0];
		[enc setBuffer:rows offset:0 atIndex:1];
		[enc setBuffer:emb offset:0 atIndex:2];
		[enc setBytes:&ip length:sizeof(ip) atIndex:3];
		dispatch_1d(enc, pso, n_rows * cfg_.hc_mult * cfg_.d_model);
	}

	/* DeepStack residual of `layer`, added to the matching visual rows after the layer completes. */
	void encode_deepstack_for_layer(id<MTLComputeCommandEncoder> enc, uint32_t layer, uint32_t n_tokens) const
	{
		if (pending_deepstack_.empty())
			return;
		auto it = pending_deepstack_.find(layer);
		if (it == pending_deepstack_.end())
			return;
		encode_rows_kernel(enc, pso_add_rows_, n_tokens, it->second.rows, it->second.emb, it->second.n_rows);
	}

	int embed_tokens(const int32_t *token_ids, uint32_t n_tokens) override
	{
		return embed_tokens_impl(token_ids, nullptr, n_tokens);
	}

	int embed_tokens_with_types(const int32_t *token_ids, const int32_t *token_type_ids,
	                            uint32_t n_tokens) override
	{
		if (token_type_ids && !cfg_.is_bidirectional())
			return -ENOTSUP;
		return embed_tokens_impl(token_ids, token_type_ids, n_tokens);
	}

	/* Embedding lookup; a bidirectional encoder then adds position / token-type rows, scales, and applies the embedding LayerNorm. */
	int embed_tokens_impl(const int32_t *token_ids, const int32_t *token_type_ids,
	                      uint32_t n_tokens)
	{
		if (!has_embed_ || !token_ids || n_tokens == 0u || !token_embd_.valid())
			return -EINVAL;

		for (uint32_t t = 0; t < n_tokens; t++) {
			int32_t id = token_ids[t];
			if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size)
				return -EINVAL;
		}

		std::vector<int32_t> type_ids;
		if (cfg_.is_bidirectional()) {
			if (cfg_.has_mhc())
				return -EINVAL;
			if (position_embd_buf_ != nil &&
			    static_cast<uint64_t>(cfg_.encoder.pos_embd_offset) + n_tokens >
			            position_embd_rows_)
				return -EINVAL;
			if (token_type_embd_buf_ != nil) {
				type_ids.assign(n_tokens, 0);
				for (uint32_t t = 0; token_type_ids && t < n_tokens; t++) {
					if (token_type_ids[t] < 0 ||
					    static_cast<uint64_t>(token_type_ids[t]) >=
					            token_type_rows_)
						return -EINVAL;
					type_ids[t] = token_type_ids[t];
				}
			}
		}

		int rc = ensure_scratch(n_tokens);
		if (rc != 0)
			return rc;

		const size_t ids_bytes = static_cast<size_t>(n_tokens) * sizeof(int32_t);
		const bool use_inline_bytes = (ids_bytes <= 4096u);
		if (!use_inline_bytes) {
			rc = sync();
			if (rc != 0)
				return rc;
		}

		@autoreleasepool {
			const bool has_pos = cfg_.is_bidirectional() && (position_embd_buf_ != nil);
			const bool has_type =
				cfg_.is_bidirectional() && (token_type_embd_buf_ != nil);
			if (!use_inline_bytes) {
				std::memcpy([token_ids_buf_ contents], token_ids, ids_bytes);
				if (has_type) {
					if (token_type_ids_buf_ == nil)
						return -ENOMEM;
					std::memcpy([token_type_ids_buf_ contents], type_ids.data(),
					            ids_bytes);
				}
			}

			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;

			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			id<MTLBuffer> embed_dst =
				(cfg_.has_mhc() || cfg_.has_altup()) ? x_norm_buf_ : hidden_buf_;

			rc = quant_reg_.encode_embed(enc, token_embd_,
						     use_inline_bytes ? token_ids : nullptr,
						     use_inline_bytes ? nil : token_ids_buf_,
						     embed_dst, n_tokens, cfg_.d_model);
			if (rc != 0) {
				[enc endEncoding];
				return rc;
			}

			if (cfg_.is_bidirectional()) {
				if (has_pos || has_type || cfg_.encoder.embed_scale != 1.0f) {
					MetalPosTypeEmbedParams ep{};
					ep.n_tokens = n_tokens;
					ep.d_model = cfg_.d_model;
					ep.embed_scale = cfg_.encoder.embed_scale;
					ep.pos_offset = cfg_.encoder.pos_embd_offset;
					ep.has_pos = has_pos ? 1u : 0u;
					ep.has_type = has_type ? 1u : 0u;
					[enc setComputePipelineState:pso_pos_type_embed_];
					[enc setBuffer:hidden_buf_ offset:0 atIndex:0];
					[enc setBuffer:(has_pos ? position_embd_buf_ : dummy_buf_)
						 offset:0
						atIndex:1];
					[enc setBuffer:(has_type ? token_type_embd_buf_
					                         : dummy_buf_)
						 offset:0
						atIndex:2];
					if (!has_type) {
						[enc setBuffer:dummy_buf_ offset:0 atIndex:3];
					} else if (use_inline_bytes) {
						[enc setBytes:type_ids.data()
							 length:ids_bytes
							atIndex:3];
					} else {
						[enc setBuffer:token_type_ids_buf_
							 offset:0
							atIndex:3];
					}
					[enc setBytes:&ep length:sizeof(ep) atIndex:4];
					dispatch_1d(enc, pso_pos_type_embed_,
					            n_tokens * cfg_.d_model);
				}
				if (token_embd_norm_w_ != nil) {
					encode_layernorm(enc, hidden_buf_, token_embd_norm_w_,
					                 token_embd_norm_b_, hidden_buf_, n_tokens,
					                 cfg_.d_model);
				}
			} else if (cfg_.embed_scale != 1.0f) {
				encode_vec_scale(enc, embed_dst, n_tokens * cfg_.d_model,
				                 cfg_.embed_scale);
			}

			if (cfg_.has_altup())
				encode_altup_expand(enc, x_norm_buf_, n_tokens, nil);

			if (cfg_.has_mhc()) {
				MhcBroadcastParams bp{n_tokens, cfg_.hc_mult, cfg_.d_model};
				[enc setComputePipelineState:pso_mhc_broadcast_];
				[enc setBuffer:embed_dst offset:0 atIndex:0];
				[enc setBuffer:hidden_buf_ offset:0 atIndex:1];
				[enc setBytes:&bp length:sizeof(bp) atIndex:2];
				dispatch_1d(enc, pso_mhc_broadcast_, n_tokens * cfg_.residual_dim());
			}

			[enc endEncoding];
			commit_cb(cb);
		}
		last_hidden_tokens_ = n_tokens;
		h_nextn_tokens_ = 0u;
		return 0;
	}

	int run_layer_range_slot(uint32_t layer_start,
				 uint32_t layer_end,
				 uint32_t slot_id,
				 uint32_t pos,
				 uint32_t n_tokens) override
	{
		/* Transient multimodal inputs only apply to this chunk (cleared on every exit). */
		struct PendingGuard {
			MetalBackend *self;
			~PendingGuard() { self->clear_pending_multimodal(); }
		} pending_guard{this};
		if (pending_mrope_tokens_ != 0u && pending_mrope_tokens_ != n_tokens)
			return -EINVAL;
		if (pending_bidir_tokens_ != 0u && pending_bidir_tokens_ != n_tokens)
			return -EINVAL;
		if (experts_only_ || slot_id >= max_slots_)
			return -EINVAL;
		if (n_tokens == 0u || pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;
		if (static_cast<uint64_t>(n_tokens) * cfg_.d_model >
		            std::numeric_limits<uint32_t>::max() ||
		    static_cast<uint64_t>(n_tokens) * cfg_.max_d_ff() >
		            std::numeric_limits<uint32_t>::max() ||
		    static_cast<uint64_t>(n_tokens) * cfg_.n_heads * cfg_.max_head_dim() >
		            std::numeric_limits<uint32_t>::max())
			return -EINVAL;

		if (cfg_.is_bidirectional()) {
			if (pos != 0u)
				return -EINVAL;
			return run_bidir_layers_metal(layer_start, layer_end, n_tokens);
		}

		return run_layer_range_impl(layer_start, layer_end,
					    SlotBatchSpec::single(slot_id, pos, n_tokens));
	}

	int run_layer_range_batched(uint32_t layer_start,
				    uint32_t layer_end,
				    const BatchItem *items,
				    uint32_t n_items) override
	{
		clear_pending_multimodal();
		if (n_items == 0u)
			return 0;
		if (cfg_.is_bidirectional())
			return -ENOTSUP;
		if (experts_only_ || max_slots_ == 0u || max_seq_len_ == 0u)
			return -EINVAL;
		int vrc = validate_batch_items(items, n_items, max_slots(), max_seq_len_,
					       /*require_unique_slots=*/true);
		if (vrc != 0)
			return vrc;

		uint32_t slot_ids[kMaxBatchSlots]{};
		uint32_t positions[kMaxBatchSlots]{};
		unpack_batch_items(items, n_items, slot_ids, positions);

		return run_layer_range_impl(layer_start, layer_end,
					    SlotBatchSpec::batched(slot_ids, positions, n_items));
	}

	int run_layer_range_verify_batched(uint32_t layer_start,
					   uint32_t layer_end,
					   const BatchItem *items,
					   uint32_t n_items) override
	{
		clear_pending_multimodal();
		if (n_items == 0u)
			return 0;
		if (cfg_.is_bidirectional())
			return -ENOTSUP;
		if (experts_only_ || max_slots_ == 0u || max_seq_len_ == 0u)
			return -EINVAL;
		bool has_repeated = false;
		int vrc = validate_verify_batch_items(items, n_items, max_slots(), max_seq_len_,
						      &has_repeated);
		if (vrc != 0)
			return vrc;
		if (has_repeated && !model_supports_verify_batched(cfg_))
			return -ENOTSUP;
		if (scratch_tokens_ < n_items || hidden_buf_ == nil)
			return -EINVAL;

		std::vector<uint32_t> slot_ids(n_items);
		std::vector<uint32_t> positions(n_items);
		unpack_batch_items(items, n_items, slot_ids.data(), positions.data());

		return run_layer_range_impl(
			layer_start, layer_end,
			SlotBatchSpec::batched(slot_ids.data(), positions.data(), n_items));
	}

	int run_layer_range_impl(uint32_t layer_start,
				 uint32_t layer_end,
				 const SlotBatchSpec &spec)
	{
		if (layer_start < layer_start_ || layer_end > layer_end_ ||
		    layer_start > layer_end || spec.n_tokens == 0u)
			return -EINVAL;
		if (states_.size() != layers_.size())
			return -EINVAL;
		if (scratch_tokens_ < spec.n_tokens || hidden_buf_ == nil)
			return -EINVAL;
		if (layer_start == layer_end)
			return 0;
		if (has_gemma4_ple_ && !scope_ple_all_disabled(spec) &&
		    gemma4_ple_cur_tokens_ != spec.n_tokens)
			return -EINVAL;

		if (int swa_rc = validate_swa_ring_chunk(layer_start, layer_end,
		                                         batched_n_tokens_for_guard(spec));
		    swa_rc != 0)
			return swa_rc;

		if (state_coord_.has_paged_kv() && range_has_full_attn(layer_start, layer_end)) {
			int erc = ensure_writable_spec_kv_blocks(spec);
			if (erc != 0)
				return erc;
			int brc = sync_block_tables();
			if (brc != 0)
				return brc;
		}

		/* DeepSeek MLA: K / V decompression scratch for a multi-token matrix-core call (grown between calls) */
		int mrc = ensure_mla_kvb(spec);
		if (mrc != 0)
			return mrc;

		const bool batched      = spec.is_batched();
		const bool want_capture = scope_active_for_step(spec.n_tokens, batched);
		bool d2_tap_capture = false;
		bool e3_tap_capture = false;
		if (int trc = d2_tap_begin(layer_start, layer_end, spec, d2_tap_capture); trc != 0)
			return trc;
		if (int trc = e3_tap_begin(layer_start, layer_end, spec, e3_tap_capture); trc != 0)
			return trc;
		const bool tap_capture = d2_tap_capture || e3_tap_capture;
		PackedSteerMap packed_steer;
		if (!want_capture) {
			int rc = prepare_steer_staging(layer_start, layer_end, spec, packed_steer);
			if (rc != 0)
				return rc;
			@autoreleasepool {
				id<MTLCommandBuffer> cb = [queue_ commandBuffer];
				if (cb == nil)
					return -ENOMEM;

				id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
				if (enc == nil)
					return -ENOMEM;

				const bool skip_g4_ple = scope_ple_all_disabled(spec);
				for (uint32_t l = layer_start; l < layer_end; l++) {
					const size_t idx = l - layer_start_;
					if (layers_[idx].moe_cached) {
						/* The host picks and streams experts between router and experts. */
						encode_full_layer_impl(
							enc, layers_[idx], states_[idx],
							static_cast<uint32_t>(idx), spec,
							skip_g4_ple, l, tap_capture, MoeStage::Pre);
						[enc endEncoding];
						commit_cb(cb);
						rc = run_moe_cached_experts(
							layers_[idx], l, spec.n_tokens, proj_buf_);
						if (rc != 0)
							return rc;
						cb = [queue_ commandBuffer];
						enc = (cb != nil) ? [cb computeCommandEncoder]
						                  : nil;
						if (enc == nil)
							return -ENOMEM;
						encode_full_layer_impl(enc, layers_[idx],
						                       states_[idx],
						                       static_cast<uint32_t>(idx),
						                       spec, skip_g4_ple, l,
						                       tap_capture, MoeStage::Post);
					} else {
						encode_full_layer_impl(
							enc, layers_[idx], states_[idx],
							static_cast<uint32_t>(idx), spec,
							skip_g4_ple, l, tap_capture);
					}
					encode_deepstack_for_layer(enc, l, spec.n_tokens);
					if (!packed_steer.empty())
						encode_scope_steering(enc, l, spec, packed_steer);
					if (d2_tap_capture && !cfg_.has_mhc())
						encode_d2_capture_taps(enc, l, spec.n_tokens);
					if (e3_tap_capture && !cfg_.has_mhc())
						encode_e3_capture_taps(enc, l, spec.n_tokens);
				}

				[enc endEncoding];
				commit_cb(cb);
			}

			if (d2_tap_capture)
				d2_stage_rows_ = spec.n_tokens;
			if (e3_tap_capture)
				e3_stage_rows_ = spec.n_tokens;
			h_nextn_tokens_ = 0u;
			return 0;
		}

		int rc = sync();
		if (rc != 0)
			return rc;
		rc = prepare_steer_staging(layer_start, layer_end, spec, packed_steer);
		if (rc != 0)
			return rc;
		scope_prepare_step(spec.n_tokens, batched);
		const bool want_writes  = scope_wants_writes(spec.n_tokens, batched);
		const bool want_routing = scope_wants_routing(spec.n_tokens, batched);
		const size_t h_elems    = static_cast<size_t>(spec.n_tokens) * cfg_.residual_dim();
		std::vector<float> h_before;

		for (uint32_t l = layer_start; l < layer_end; l++) {
			const size_t idx = l - layer_start_;
			const auto &lw = layers_[idx];
			auto &st = states_[idx];

			if (want_writes) {
				const float *h_cur = static_cast<const float *>([hidden_buf_ contents]);
				h_before.assign(h_cur, h_cur + h_elems);
			}

			if (want_writes && lw.hc_attn.valid) {
				@autoreleasepool {
					id<MTLCommandBuffer> cb = [queue_ commandBuffer];
					id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
					if (enc == nil)
						return -ENOMEM;
					if (lw.has_ple)
						encode_ple_block_impl(enc, lw, st, spec);
					encode_attention_sublayer_impl(enc, lw, st, spec, l,
					                               tap_capture);
					[enc endEncoding];
					rc = commit_and_wait(cb);
					if (rc != 0)
						return rc;
				}
				scope_capture_mhc_reads(l, spec.n_tokens, batched);

				@autoreleasepool {
					id<MTLCommandBuffer> cb = [queue_ commandBuffer];
					id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
					if (enc == nil)
						return -ENOMEM;
					encode_ffn_sublayer_impl(enc, lw,
					                         static_cast<uint32_t>(idx), spec,
					                         scope_ple_all_disabled(spec));
					encode_deepstack_for_layer(enc, l, spec.n_tokens);
					if (!packed_steer.empty())
						encode_scope_steering(enc, l, spec, packed_steer);
					[enc endEncoding];
					rc = commit_and_wait(cb);
					if (rc != 0)
						return rc;
				}
			} else if (want_writes && lw.glm5_hc_attn.valid) {
				if (lw.has_ple && !scope_ple_all_disabled(spec)) {
					@autoreleasepool {
						id<MTLCommandBuffer> cb = [queue_ commandBuffer];
						id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
						if (enc == nil)
							return -ENOMEM;
						encode_ple_block_impl(enc, lw, st, spec);
						[enc endEncoding];
						rc = commit_and_wait(cb);
						if (rc != 0)
							return rc;
					}
				}
				scope_capture_glm5_reads(l, lw.glm5_hc_attn,
							 static_cast<const float *>([hidden_buf_ contents]),
							 spec.n_tokens, batched);
				@autoreleasepool {
					id<MTLCommandBuffer> cb = [queue_ commandBuffer];
					id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
					if (enc == nil)
						return -ENOMEM;
					encode_attention_sublayer_impl(enc, lw, st, spec, l,
					                               tap_capture);
					encode_ffn_sublayer_impl(enc, lw,
					                         static_cast<uint32_t>(idx), spec,
					                         scope_ple_all_disabled(spec));
					encode_deepstack_for_layer(enc, l, spec.n_tokens);
					if (!packed_steer.empty())
						encode_scope_steering(enc, l, spec, packed_steer);
					[enc endEncoding];
					rc = commit_and_wait(cb);
					if (rc != 0)
						return rc;
				}
			} else {
				@autoreleasepool {
					id<MTLCommandBuffer> cb = [queue_ commandBuffer];
					id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
					if (enc == nil)
						return -ENOMEM;
					if (lw.moe_cached) {
						encode_full_layer_impl(
							enc, lw, st, static_cast<uint32_t>(idx),
							spec, scope_ple_all_disabled(spec), l,
							tap_capture, MoeStage::Pre);
						[enc endEncoding];
						rc = commit_and_wait(cb);
						if (rc != 0)
							return rc;
						rc = run_moe_cached_experts(lw, l, spec.n_tokens,
						                            proj_buf_);
						if (rc != 0)
							return rc;
						cb = [queue_ commandBuffer];
						enc = (cb != nil) ? [cb computeCommandEncoder]
						                  : nil;
						if (enc == nil)
							return -ENOMEM;
						encode_full_layer_impl(
							enc, lw, st, static_cast<uint32_t>(idx),
							spec, scope_ple_all_disabled(spec), l,
							tap_capture, MoeStage::Post);
					} else {
						encode_full_layer_impl(
							enc, lw, st, static_cast<uint32_t>(idx),
							spec, scope_ple_all_disabled(spec), l,
							tap_capture);
					}
					encode_deepstack_for_layer(enc, l, spec.n_tokens);
					if (!packed_steer.empty())
						encode_scope_steering(enc, l, spec, packed_steer);
					if (d2_tap_capture && !cfg_.has_mhc())
						encode_d2_capture_taps(enc, l, spec.n_tokens);
					if (e3_tap_capture && !cfg_.has_mhc())
						encode_e3_capture_taps(enc, l, spec.n_tokens);
					[enc endEncoding];
					rc = commit_and_wait(cb);
					if (rc != 0)
						return rc;
				}
			}

			if (want_routing && lw.is_moe) {
				const auto *eids = static_cast<const int32_t *>([moe_exp_ids_buf_ contents]);
				const auto *ewts = static_cast<const float *>([moe_exp_weights_buf_ contents]);
				scope_record_routing(l, eids, ewts, spec.n_tokens, batched);
			}
			scope_record_writes_and_lens(l, h_before,
						     static_cast<const float *>([hidden_buf_ contents]),
						     spec.n_tokens, batched);
		}

		if (d2_tap_capture)
			d2_stage_rows_ = spec.n_tokens;
		if (e3_tap_capture)
			e3_stage_rows_ = spec.n_tokens;
		h_nextn_tokens_ = 0u;
		return 0;
	}

	int final_norm_and_lm_head(uint32_t n_tokens,
				   bool last_token_only,
				   float *logits_out) override
	{
		if (!has_head_ || !logits_out || n_tokens == 0u)
			return -EINVAL;
		if (!lm_head_.valid())
			return -ENOTSUP;
		if (!hc_head_.valid && output_norm_w_ == nil)
			return -EINVAL;
		if (scratch_tokens_ < n_tokens || hidden_buf_ == nil)
			return -EINVAL;

		const uint32_t first_t    = last_token_only ? (n_tokens - 1u) : 0u;
		const uint32_t out_tokens = last_token_only ? 1u : n_tokens;
		const uint64_t x_off64    = static_cast<uint64_t>(first_t) * cfg_.residual_dim();
		if (x_off64 > std::numeric_limits<uint32_t>::max())
			return -EINVAL;
		if (static_cast<uint64_t>(out_tokens) * cfg_.vocab_size >
		    std::numeric_limits<uint32_t>::max())
			return -EINVAL;
		const size_t logits_bytes = static_cast<size_t>(out_tokens) *
					    cfg_.vocab_size * sizeof(float);

		int rc = ensure_logits_buf(logits_bytes);
		if (rc != 0)
			return rc;
		if (!active_lora_by_key_.empty()) {
			rc = ensure_lora_tmp_buf(out_tokens);
			if (rc != 0)
				return rc;
		}

		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;

			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			if (hc_head_.valid) {
				encode_mhc_pre_mix(enc, hidden_buf_,
						   static_cast<uint32_t>(x_off64),
						   hc_head_, out_tokens, x_norm_buf_, nil);
			} else if (cfg_.is_glm5()) {
				encode_glm5_head_norm(enc, first_t, out_tokens, x_norm_buf_);
			} else if (cfg_.has_altup()) {
				encode_altup_unembed_norm(enc, first_t, out_tokens);
			} else if (cfg_.use_layer_norm || cfg_.encoder.use_layer_norm) {
				encode_layernorm(enc, hidden_buf_, output_norm_w_, output_norm_b_,
				                 x_norm_buf_, out_tokens, cfg_.d_model,
				                 static_cast<size_t>(x_off64) * sizeof(float));
			} else {
				encode_rmsnorm(enc,
					       hidden_buf_,
					       static_cast<uint32_t>(x_off64),
					       output_norm_w_,
					       x_norm_buf_,
					       out_tokens,
					       cfg_.d_model,
					       cfg_.rms_eps);
			}

			encode_matmul(enc, x_norm_buf_, out_tokens, lm_head_, nil, logits_buf_);
			if (cfg_.has_logit_scale())
				encode_vec_scale(enc, logits_buf_, out_tokens * cfg_.vocab_size,
				                 cfg_.logit_scale);
			if (cfg_.final_logit_softcap > 0.0f)
				encode_logit_softcap(enc, logits_buf_, out_tokens * cfg_.vocab_size,
				                     cfg_.final_logit_softcap);

			[enc endEncoding];
			rc = commit_and_wait(cb);
			if (rc == 0) {
				std::memcpy(logits_out, [logits_buf_ contents], logits_bytes);
				h_nextn_first_t_ = first_t;
				h_nextn_tokens_  = out_tokens;
			}
		}
		return rc;
	}

	int final_norm_and_lm_head_topk(uint32_t n_tokens,
					bool last_token_only,
					uint32_t top_k,
					CompactLogitRow *out_rows) override
	{
		const int rc = head_screen_topk(n_tokens, last_token_only, top_k, out_rows);
		if (rc == 0 || rc == -ENOTSUP || rc == -EINVAL)
			return rc;
		std::fprintf(stderr, "cinder: HeadScreen top-k failed (%d); using the dense LM head from now on\n", rc);
		(void)sync();
		clear_head_screen_weights();
		clear_head_screen_scratch();
		return -ENOTSUP;
	}

	int head_screen_topk(uint32_t n_tokens,
			     bool last_token_only,
			     uint32_t top_k,
			     CompactLogitRow *out_rows)
	{
		static_assert(sizeof(CompactLogitRow) == (1u + 256u + 256u) * sizeof(uint32_t));
		static_assert(offsetof(CompactLogitRow, count) == 0u);
		static_assert(offsetof(CompactLogitRow, ids) == sizeof(uint32_t));
		static_assert(offsetof(CompactLogitRow, logits) ==
			      sizeof(uint32_t) + 256u * sizeof(int32_t));

		if (head_screen_mode_ == HeadScreenMode::Off || !head_screen_ready_ ||
		    has_active_lora_for_key(LoraSlotKey{-1, LoraTarget::LmHead}) ||
		    !quant_reg_.supports_matmul_blocks(lm_head_.format) || top_k == 0u ||
		    top_k > kCompactLogitMaxK)
			return -ENOTSUP;
		if (!has_head_ || !out_rows || n_tokens == 0u || !lm_head_.valid())
			return -EINVAL;
		if (!hc_head_.valid && output_norm_w_ == nil)
			return -EINVAL;
		if (scratch_tokens_ < n_tokens || hidden_buf_ == nil || x_norm_buf_ == nil)
			return -EINVAL;
		if (pso_head_screen_4b_ == nil || pso_head_screen_mark_topk_ == nil ||
		    pso_head_screen_refine_2b_ == nil || pso_head_screen_gather_topk_ == nil)
			return -ENOTSUP;

		const uint32_t first_t    = last_token_only ? (n_tokens - 1u) : 0u;
		const uint32_t out_tokens = last_token_only ? 1u : n_tokens;
		const uint64_t x_off64    = static_cast<uint64_t>(first_t) * cfg_.residual_dim();
		if (x_off64 > std::numeric_limits<uint32_t>::max())
			return -EINVAL;
		if (static_cast<uint64_t>(out_tokens) * cfg_.vocab_size >
		    std::numeric_limits<uint32_t>::max())
			return -EINVAL;

		const uint32_t V = cfg_.vocab_size;
		const uint32_t K = cfg_.d_model;
		if (V == 0u || K == 0u || (K % kHeadScreenGroupSize) != 0u)
			return -ENOTSUP;
		const uint32_t B = (V + kHeadScreenBlockRows - 1u) / kHeadScreenBlockRows;
		const uint32_t H = std::min<uint32_t>(kHeadScreenHotBlocks, B);

		const size_t logits_bytes = static_cast<size_t>(out_tokens) *
					    static_cast<size_t>(V) * sizeof(float);
		int rc = ensure_logits_buf(logits_bytes);
		if (rc != 0)
			return rc;
		rc = ensure_head_screen_scratch(out_tokens, B, H);
		if (rc != 0)
			return rc;

		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;

			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			if (hc_head_.valid) {
				encode_mhc_pre_mix(enc, hidden_buf_,
						   static_cast<uint32_t>(x_off64),
						   hc_head_, out_tokens, x_norm_buf_, nil);
			} else if (cfg_.is_glm5()) {
				encode_glm5_head_norm(enc, first_t, out_tokens, x_norm_buf_);
			} else if (cfg_.has_altup()) {
				encode_altup_unembed_norm(enc, first_t, out_tokens);
			} else if (cfg_.use_layer_norm || cfg_.encoder.use_layer_norm) {
				encode_layernorm(enc, hidden_buf_, output_norm_w_, output_norm_b_,
						 x_norm_buf_, out_tokens, cfg_.d_model,
						 static_cast<size_t>(x_off64) * sizeof(float));
			} else {
				encode_rmsnorm(enc,
					       hidden_buf_,
					       static_cast<uint32_t>(x_off64),
					       output_norm_w_,
					       x_norm_buf_,
					       out_tokens,
					       cfg_.d_model,
					       cfg_.rms_eps);
			}

			{
				HeadScreen4bParams p4{V, K, 0u, 0u};
				[enc setComputePipelineState:pso_head_screen_4b_];
				[enc setBuffer:x_norm_buf_ offset:0 atIndex:0];
				[enc setBuffer:hs_codes4_buf_ offset:0 atIndex:1];
				[enc setBuffer:hs_scales4_buf_ offset:0 atIndex:2];
				[enc setBuffer:hs_enorm4_buf_ offset:0 atIndex:3];
				[enc setBuffer:hs_bmax_buf_ offset:0 atIndex:4];
				[enc setBuffer:hs_bub4_buf_ offset:0 atIndex:5];
				[enc setBytes:&p4 length:sizeof(p4) atIndex:6];
				[enc dispatchThreadgroups:MTLSizeMake(B, out_tokens, 1u)
				    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
			}

			{
				HeadScreenMarkParams pm{B, H, 0u, 0u};
				[enc setComputePipelineState:pso_head_screen_mark_topk_];
				[enc setBuffer:hs_bmax_buf_ offset:0 atIndex:0];
				[enc setBuffer:hs_hot_flags_buf_ offset:0 atIndex:1];
				[enc setBuffer:hs_hot_ids_buf_ offset:0 atIndex:2];
				[enc setBuffer:hs_hot_cnt_buf_ offset:0 atIndex:3];
				[enc setBytes:&pm length:sizeof(pm) atIndex:4];
				[enc dispatchThreadgroups:MTLSizeMake(out_tokens, 1u, 1u)
				    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
			}

			rc = quant_reg_.encode_matmul_blocks(
				enc, x_norm_buf_, out_tokens, lm_head_, dummy_buf_,
				hs_hot_logits_buf_, H * 128u, B, hs_hot_flags_buf_,
				hs_hot_ids_buf_, hs_hot_cnt_buf_, H, true);
			if (rc != 0) {
				[enc endEncoding];
				return rc;
			}

			{
				HeadScreenRefineParams pr{V, K, B, H, top_k, 0u, 0u, 0u};
				[enc setComputePipelineState:pso_head_screen_refine_2b_];
				[enc setBuffer:x_norm_buf_ offset:0 atIndex:0];
				[enc setBuffer:hs_codes4_buf_ offset:0 atIndex:1];
				[enc setBuffer:hs_scales4_buf_ offset:0 atIndex:2];
				[enc setBuffer:hs_codes2_buf_ offset:0 atIndex:3];
				[enc setBuffer:hs_scales2_buf_ offset:0 atIndex:4];
				[enc setBuffer:hs_enorm6_buf_ offset:0 atIndex:5];
				[enc setBuffer:hs_bub4_buf_ offset:0 atIndex:6];
				[enc setBuffer:hs_hot_flags_buf_ offset:0 atIndex:7];
				[enc setBuffer:hs_hot_logits_buf_ offset:0 atIndex:8];
				[enc setBuffer:hs_hot_cnt_buf_ offset:0 atIndex:9];
				[enc setBuffer:hs_surv_flags_buf_ offset:0 atIndex:10];
				[enc setBytes:&pr length:sizeof(pr) atIndex:11];
				[enc dispatchThreadgroups:MTLSizeMake(B, out_tokens, 1u)
				    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
			}

			rc = quant_reg_.encode_matmul_blocks(
				enc, x_norm_buf_, out_tokens, lm_head_, dummy_buf_,
				logits_buf_, V, B, hs_surv_flags_buf_,
				hs_hot_ids_buf_, hs_hot_cnt_buf_, H, false);
			if (rc != 0) {
				[enc endEncoding];
				return rc;
			}

			{
				HeadScreenGatherParams pg{V, B, H, top_k};
				[enc setComputePipelineState:pso_head_screen_gather_topk_];
				[enc setBuffer:logits_buf_ offset:0 atIndex:0];
				[enc setBuffer:hs_hot_logits_buf_ offset:0 atIndex:1];
				[enc setBuffer:hs_hot_ids_buf_ offset:0 atIndex:2];
				[enc setBuffer:hs_hot_cnt_buf_ offset:0 atIndex:3];
				[enc setBuffer:hs_surv_flags_buf_ offset:0 atIndex:4];
				[enc setBuffer:hs_compact_out_buf_ offset:0 atIndex:5];
				[enc setBytes:&pg length:sizeof(pg) atIndex:6];
				[enc dispatchThreadgroups:MTLSizeMake(out_tokens, 1u, 1u)
				    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
			}

			[enc endEncoding];
			rc = commit_and_wait(cb);
			if (rc != 0)
				return rc;

			const size_t compact_bytes =
				static_cast<size_t>(out_tokens) * sizeof(CompactLogitRow);
			std::memcpy(out_rows, [hs_compact_out_buf_ contents], compact_bytes);
			h_nextn_first_t_ = first_t;
			h_nextn_tokens_  = out_tokens;
		}

		/* Positive logit_scale and tanh are monotonic, so the screen's top-k order is unchanged. */
		if (cfg_.has_logit_scale()) {
			const float sc = cfg_.logit_scale;
			for (uint32_t row = 0u; row < out_tokens; row++) {
				CompactLogitRow &r = out_rows[row];
				for (uint32_t i = 0u; i < r.count && i < kCompactLogitMaxK; i++)
					r.logits[i] *= sc;
			}
		}
		if (cfg_.final_logit_softcap > 0.0f) {
			const float cap = cfg_.final_logit_softcap;
			for (uint32_t row = 0u; row < out_tokens; row++) {
				CompactLogitRow &r = out_rows[row];
				for (uint32_t i = 0u; i < r.count && i < kCompactLogitMaxK; i++)
					r.logits[i] = cap * std::tanh(r.logits[i] / cap);
			}
		}
		return 0;
	}

	int extract_last_hidden(uint32_t n_tokens, float *out_hidden) override
	{
		if (!has_head_ || !out_hidden || n_tokens == 0u)
			return -EINVAL;
		if (!hc_head_.valid && output_norm_w_ == nil && !cfg_.is_bidirectional())
			return -EINVAL;
		if (scratch_tokens_ < n_tokens || hidden_buf_ == nil || x_norm_buf_ == nil)
			return -EINVAL;

		if (!hc_head_.valid && output_norm_w_ == nil) {
			/* BERT / XLM-R: the post-LayerNorm hidden state is the output. */
			int src = sync();
			if (src != 0)
				return src;
			std::memcpy(out_hidden, [hidden_buf_ contents],
			            static_cast<size_t>(n_tokens) * cfg_.d_model * sizeof(float));
			h_nextn_tokens_ = 0u;
			return 0;
		}

		int rc = 0;
		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;

			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			if (hc_head_.valid) {
				encode_mhc_pre_mix(enc, hidden_buf_, 0u, hc_head_, n_tokens, x_norm_buf_, nil);
			} else if (cfg_.is_glm5()) {
				encode_glm5_head_norm(enc, 0u, n_tokens, x_norm_buf_);
			} else if (cfg_.has_altup()) {
				encode_altup_unembed_norm(enc, 0u, n_tokens);
			} else if (cfg_.use_layer_norm || cfg_.encoder.use_layer_norm) {
				encode_layernorm(enc, hidden_buf_, output_norm_w_, output_norm_b_,
				                 x_norm_buf_, n_tokens, cfg_.d_model);
			} else {
				encode_rmsnorm(enc, hidden_buf_, 0u, output_norm_w_, x_norm_buf_,
					       n_tokens, cfg_.d_model, cfg_.rms_eps);
			}

			[enc endEncoding];
			rc = commit_and_wait(cb);
			if (rc == 0) {
				std::memcpy(out_hidden, [x_norm_buf_ contents],
					    static_cast<size_t>(n_tokens) * cfg_.d_model * sizeof(float));
				/* x_norm_buf_ now holds this head output, so any recorded MTP boundary state is stale. */
				h_nextn_tokens_ = 0u;
			}
		}
		return rc;
	}

	/* ------------------------------------------------------------------ */
	/* EAGLE-3 multi-layer feature-fusion drafter (slot 0)                */
	/* ------------------------------------------------------------------ */

	int load_eagle3_drafter(const std::string &dir, std::string *err) override
	{
		auto fail = [&](int rc, const std::string &msg) {
			if (err)
				*err = msg;
			return rc;
		};
		if (device_ == nil || queue_ == nil || pso_e3_capture_tap_ == nil ||
		    pso_e3_head_norm_rope_ == nil || pso_e3_concat_norm_ == nil ||
		    pso_e3_kv_append_ == nil || pso_e3_causal_gqa_ == nil ||
		    pso_e3_argmax_d2t_ == nil) {
			return fail(-ENOTSUP, "Metal EAGLE-3 drafter kernels are not compiled");
		}
		if (experts_only_ || layers_.empty())
			return fail(-EINVAL,
			            "EAGLE-3 needs a backend that owns the target trunk layers");
		if (d2_.loaded)
			return fail(-EBUSY,
			            "cannot load EAGLE-3 while a DFlash2 drafter is loaded");

		Eagle3ModelStore store;
		std::string sub_err;
		int rc = store.open(dir, cfg_.n_layers, &sub_err);
		if (rc != 0)
			return fail(rc, "EAGLE-3 checkpoint '" + dir + "': " + sub_err);

		MetalEagle3 fresh;
		rc = build_eagle3(store, fresh, &sub_err);
		if (rc != 0) {
			release_eagle3(fresh);
			return fail(rc, sub_err);
		}
		release_eagle3(e3_);
		e3_ = std::move(fresh);
		fresh = MetalEagle3{};
		e3_tap_layers_ = e3_.cfg.target_layer_ids;
		e3_stage_rows_ = 0u;
		d2_tap_layers_.clear();
		d2_stage_rows_ = 0u;
		return 0;
	}

	int set_hidden_tap_layers(const std::vector<uint32_t> &layer_ids) override
	{
		e3_stage_rows_ = 0u;
		d2_stage_rows_ = 0u;
		if (d2_.loaded && e3_.loaded)
			return -EBUSY;
		if (layer_ids.empty()) {
			e3_tap_layers_.clear();
			d2_tap_layers_.clear();
			return 0;
		}
		if (experts_only_ || layers_.empty())
			return -ENOTSUP;
		for (size_t i = 0u; i < layer_ids.size(); i++) {
			if (layer_ids[i] < layer_start_ || layer_ids[i] >= layer_end_)
				return -EINVAL;
			for (size_t j = 0u; j < i; j++) {
				if (layer_ids[j] == layer_ids[i])
					return -EINVAL;
			}
		}
		if (int src = d2_tap_layers_supported(layer_ids); src != 0)
			return src;
		if (d2_.loaded && layer_ids != d2_.cfg.target_layer_ids)
			return -EINVAL;
		if (e3_.loaded && layer_ids != e3_.cfg.target_layer_ids)
			return -EINVAL;
		if (d2_.loaded) {
			d2_tap_layers_ = layer_ids;
			e3_tap_layers_.clear();
		} else if (e3_.loaded) {
			e3_tap_layers_ = layer_ids;
			d2_tap_layers_.clear();
		} else {
			d2_tap_layers_ = layer_ids;
			e3_tap_layers_ = layer_ids;
		}
		return 0;
	}

	int commit_eagle3_taps(const int32_t *accepted_tokens, uint32_t n_accepted_tokens) override
	{
		if (n_accepted_tokens > e3_stage_rows_)
			return -EINVAL;
		if (n_accepted_tokens == 0u) {
			e3_stage_rows_ = 0u;
			return 0;
		}
		if (!e3_.loaded)
			return -ENOTSUP;
		if (!accepted_tokens)
			return -EINVAL;
		if (device_ == nil || queue_ == nil)
			return -ENODEV;

		for (uint32_t i = 0u; i < n_accepted_tokens; i++) {
			if (accepted_tokens[i] < 0 ||
			    static_cast<uint32_t>(accepted_tokens[i]) >= e3_.V)
				return -EINVAL;
		}

		const uint32_t pos_base = e3_stage_pos_;
		if (static_cast<uint64_t>(pos_base) + n_accepted_tokens >
		    std::numeric_limits<uint32_t>::max())
			return -EINVAL;

		const bool restart = (static_cast<uint64_t>(pos_base) != e3_.next_pos);
		const uint32_t base_kv = restart ? 0u : e3_.kv_len;
		const bool had_seed = restart ? false : e3_.has_seed_hidden;
		const uint64_t next_origin = restart ? static_cast<uint64_t>(pos_base) : e3_.origin;
		const bool use_prev = had_seed && pos_base > 0u;
		const uint32_t n_adv = (use_prev ? 1u : 0u) + (n_accepted_tokens - 1u);
		if (static_cast<uint64_t>(base_kv) + n_adv > e3_.cfg.max_position_embeddings)
			return -ERANGE;

		if (n_adv > 0u) {
			const int cap_rc = ensure_e3_kv_cap(base_kv + n_adv);
			if (cap_rc != 0)
				return cap_rc;
		}

		MetalEagle3 &m = e3_;
		const uint32_t H = m.H;
		const size_t row_floats = static_cast<size_t>(m.n_taps) * cfg_.d_model;
		const bool bak_seed = m.has_seed_hidden;
		uint32_t cur_kv = base_kv;
		int rc = 0;

		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			if (bak_seed)
				encode_copy_f32(enc, m.seed_hidden, m.seed_bak, H);

			for (uint32_t off = 0u; rc == 0 && off < n_accepted_tokens;
			     off += kEagle3IngestChunk) {
				const uint32_t cnt =
					std::min(kEagle3IngestChunk, n_accepted_tokens - off);
				const uint32_t chunk_pos = pos_base + off;
				const bool chunk_use_prev = (off == 0u) ? use_prev : true;
				const uint32_t chunk_adv = (chunk_use_prev ? 1u : 0u) + (cnt - 1u);
				const size_t taps_bytes =
					static_cast<size_t>(off) * row_floats * sizeof(float);

				/* Raw target residuals can exceed FP16 range: fc stays on the FP32 scalar kernel. */
				rc = quant_reg_.encode_matmul(enc, e3_stage_buf_, taps_bytes, cnt,
				                              m.fc, m.fc_b, dummy_buf_, m.ctx_fused,
				                              MatmulPath::Scalar);

				if (rc == 0 && chunk_adv > 0u) {
					m.host_tok_ids.clear();
					m.host_tok_ids.reserve(chunk_adv);
					if (chunk_use_prev)
						m.host_tok_ids.push_back(accepted_tokens[off]);
					for (uint32_t i = 0u; i + 1u < cnt; i++)
						m.host_tok_ids.push_back(
							accepted_tokens[off + i + 1u]);

					rc = quant_reg_.encode_embed(
						enc, m.own_embed ? m.embed : token_embd_,
						m.host_tok_ids.data(), nil, m.ctx_emb, chunk_adv,
						H);
					if (rc == 0 && chunk_use_prev) {
						encode_copy_f32(enc, m.seed_hidden, m.ctx_hid, H);
						if (cnt > 1u) {
							encode_copy_f32(enc, m.ctx_fused, m.ctx_hid,
							                (cnt - 1u) * H, 0u,
							                static_cast<NSUInteger>(H) *
							                        sizeof(float));
						}
					}
					if (rc == 0) {
						id<MTLBuffer> hid_src =
							chunk_use_prev ? m.ctx_hid : m.ctx_fused;
						const uint32_t adv_pos = chunk_use_prev
						                                 ? (chunk_pos - 1u)
						                                 : chunk_pos;
						rc = e3_encode_forward_steps(enc, m.ctx_emb,
						                             hid_src, chunk_adv,
						                             adv_pos, cur_kv, nil);
					}
					if (rc == 0)
						cur_kv += chunk_adv;
				}
				if (rc == 0) {
					encode_copy_f32(enc, m.ctx_fused, m.seed_hidden, H,
					                static_cast<NSUInteger>(cnt - 1u) * H *
					                        sizeof(float),
					                0u);
				}
			}

			[enc endEncoding];
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			const int src = commit_and_wait(cb);
			if (src != 0) {
				if (bak_seed) {
					std::memcpy([m.seed_hidden contents], [m.seed_bak contents],
					            static_cast<size_t>(H) * sizeof(float));
				}
				return src;
			}
		}

		m.kv_len = cur_kv;
		m.has_seed_hidden = true;
		m.origin = next_origin;
		m.next_pos = static_cast<uint64_t>(pos_base) + n_accepted_tokens;
		e3_stage_rows_ = 0u;
		return 0;
	}

	int run_eagle3_draft_chain(int32_t anchor_token, uint32_t pos, uint32_t n_steps,
	                           std::vector<int32_t> &out_tokens, std::vector<float> *out_logits,
	                           std::string *err) override
	{
		out_tokens.clear();
		if (out_logits)
			out_logits->clear();
		auto fail = [&](int rc, const char *msg) {
			if (err)
				*err = msg;
			return rc;
		};
		if (!e3_.loaded)
			return fail(-ENOTSUP, "no EAGLE-3 drafter is loaded");
		if (anchor_token < 0 || static_cast<uint32_t>(anchor_token) >= e3_.V)
			return fail(-EINVAL, "anchor_token out of range for EAGLE-3 vocab_size");
		if (n_steps == 0u)
			return 0;
		if (pos == 0u)
			return fail(-EINVAL, "EAGLE-3 draft_chain requires pos >= 1");
		if (!e3_.has_seed_hidden)
			return fail(
				-EINVAL,
				"EAGLE-3 has no committed target hidden state to seed draft_chain");
		if (static_cast<uint64_t>(pos) != e3_.next_pos) {
			e3_.kv_len = 0u;
			e3_.has_seed_hidden = false;
			e3_.origin = pos;
			e3_.next_pos = pos;
			return fail(-EINVAL,
			            "EAGLE-3 draft position does not match committed tap context");
		}
		if (static_cast<uint64_t>(pos) + n_steps > std::numeric_limits<uint32_t>::max())
			return fail(-EINVAL, "EAGLE-3 draft position exceeds 32-bit range");
		if (static_cast<uint64_t>(e3_.kv_len) + n_steps > e3_.cfg.max_position_embeddings)
			return fail(-ERANGE, "EAGLE-3 draft chain exceeds max_position_embeddings");
		if (device_ == nil || queue_ == nil)
			return fail(-ENODEV, "Metal backend is not initialized");

		int rc = ensure_e3_kv_cap(e3_.kv_len + n_steps);
		if (rc != 0)
			return fail(rc, "EAGLE-3: failed to grow KV cache for draft chain");
		rc = ensure_e3_draft_cap(n_steps);
		if (rc != 0)
			return fail(rc, "EAGLE-3: failed to grow draft step scratch");

		rc = e3_enqueue_draft_chain(anchor_token, pos, n_steps, out_logits != nullptr);
		if (rc != 0)
			return fail(rc, "EAGLE-3 draft chain failed on the device");

		for (uint32_t i = 0u; i < n_steps; i++) {
			if (e3_.host_out_tok[i] < 0 ||
			    static_cast<uint32_t>(e3_.host_out_tok[i]) >= e3_.V) {
				if (out_logits)
					out_logits->clear();
				return fail(-ERANGE, "EAGLE-3 drafter produced non-finite or "
				                     "out-of-range logits");
			}
		}

		out_tokens = e3_.host_out_tok;
		if (out_logits) {
			if (e3_.host_d2t.empty()) {
				*out_logits = e3_.host_logits_dv;
			} else {
				const uint32_t DV = e3_.DV;
				const uint32_t V = e3_.V;
				out_logits->assign(static_cast<size_t>(n_steps) * V,
				                   -std::numeric_limits<float>::infinity());
				for (uint32_t s = 0u; s < n_steps; s++) {
					const float *src_row = e3_.host_logits_dv.data() +
					                       static_cast<size_t>(s) * DV;
					float *dst_row =
						out_logits->data() + static_cast<size_t>(s) * V;
					for (uint32_t i = 0u; i < DV; i++)
						dst_row[e3_.host_d2t[i]] = src_row[i];
				}
			}
		}
		return 0;
	}

	int rollback_eagle3_kv(size_t new_kv_len, std::string *err) override
	{
		e3_stage_rows_ = 0u;
		if (!e3_.loaded)
			return 0;
		if (new_kv_len > e3_.kv_len) {
			if (err)
				*err = "cannot roll EAGLE-3 KV cache forward past kv_len";
			return -ERANGE;
		}
		const uint32_t old_kv_len = e3_.kv_len;
		if (new_kv_len < old_kv_len)
			e3_.has_seed_hidden = false;
		e3_.kv_len = static_cast<uint32_t>(new_kv_len);
		if (new_kv_len == 0u) {
			e3_.has_seed_hidden = false;
			e3_.origin = 0u;
			e3_.next_pos = 0u;
		} else if (new_kv_len < old_kv_len) {
			e3_.next_pos = e3_.origin + new_kv_len;
		}
		return 0;
	}

	int reset_eagle3_state() override
	{
		e3_stage_rows_ = 0u;
		if (e3_.loaded) {
			e3_.kv_len = 0u;
			e3_.has_seed_hidden = false;
			e3_.origin = 0u;
			e3_.next_pos = 0u;
		}
		return 0;
	}

	bool has_eagle3_drafter() const override
	{
		return e3_.loaded;
	}

	void set_scope_context(const scope::ScopePlan *plan,
			       scope::ScopeStepCapture *capture) override
	{
		scope_plan_    = plan;
		scope_capture_ = capture;
		scope_batch_plans_.clear();
		scope_batch_captures_.clear();
	}

	/* ------------------------------------------------------------------ */
	/* DFlash2 block-diffusion speculative drafter                        */
	/* ------------------------------------------------------------------ */

	int load_dflash2_drafter(const std::string &dir, std::string *err) override
	{
		auto fail = [&](int rc, const std::string &msg) {
			if (err)
				*err = msg;
			return rc;
		};
		if (device_ == nil || queue_ == nil || pso_d2_capture_tap_ == nil ||
		    pso_d2_head_norm_rope_ == nil || pso_d2_ring_store_ == nil ||
		    pso_d2_causal_conv_ == nil || pso_d2_attn_ == nil || pso_d2_topk_ == nil ||
		    pso_d2_greedy_ == nil) {
			return fail(-ENOTSUP, "Metal DFlash2 drafter kernels are not compiled");
		}
		if (experts_only_ || layers_.empty())
			return fail(-EINVAL,
			            "DFlash2 needs a backend that owns the target trunk layers");
		if (e3_.loaded)
			return fail(-EBUSY,
			            "cannot load DFlash2 while an EAGLE-3 drafter is loaded");

		DFlash2ModelStore store;
		std::string sub_err;
		int rc = store.open(dir, &sub_err);
		if (rc != 0)
			return fail(rc, "DFlash2 checkpoint '" + dir + "': " + sub_err);

		MetalDflash2 fresh;
		rc = build_dflash2(store, fresh, &sub_err);
		if (rc != 0) {
			release_dflash2(fresh);
			return fail(rc, sub_err);
		}
		release_dflash2(d2_);
		d2_ = std::move(fresh);
		d2_tap_layers_ = d2_.cfg.target_layer_ids;
		d2_stage_rows_ = 0u;
		e3_tap_layers_.clear();
		e3_stage_rows_ = 0u;
		d2_restart(0u);
		residency_.commit_if_dirty();
		return 0;
	}

	int commit_dflash2_taps(uint32_t n_accepted_tokens) override
	{
		if (n_accepted_tokens > d2_stage_rows_)
			return -EINVAL;
		const uint32_t n = n_accepted_tokens;
		if (n == 0u) {
			d2_stage_rows_ = 0u;
			return 0;
		}
		if (!d2_.loaded)
			return -ENOTSUP;

		const uint64_t first_pos = d2_stage_pos_;
		if (first_pos != d2_next_pos_)
			d2_restart(first_pos);
		const uint32_t skip = (n > d2_.kv_cap) ? (n - d2_.kv_cap) : 0u;
		int rc = d2_ingest(skip, n - skip, first_pos + skip);
		if (rc != 0) {
			(void)sync();
			d2_restart(first_pos);
			return rc;
		}
		d2_next_pos_ = first_pos + n;
		d2_ring_lo_ = std::max<uint64_t>(d2_ring_lo_, (d2_next_pos_ > d2_.kv_cap)
		                                                      ? (d2_next_pos_ - d2_.kv_cap)
		                                                      : 0u);
		d2_stage_rows_ = 0u;
		return 0;
	}

	int run_dflash2_draft_block(int32_t anchor_token, uint32_t pos, uint32_t max_drafts,
	                            std::vector<int32_t> &out_tokens,
	                            std::vector<float> *out_logits, std::string *err) override
	{
		out_tokens.clear();
		if (out_logits)
			out_logits->clear();
		auto fail = [&](int rc, const char *msg) {
			if (err)
				*err = msg;
			return rc;
		};
		if (!d2_.loaded)
			return fail(-ENOTSUP, "no DFlash2 drafter is loaded");
		if (anchor_token < 0 || static_cast<uint32_t>(anchor_token) >= d2_.V)
			return fail(-EINVAL, "anchor_token out of range for DFlash2 vocab_size");
		if (static_cast<uint64_t>(pos) + d2_.B > std::numeric_limits<uint32_t>::max())
			return fail(-EINVAL, "DFlash2 draft position exceeds 32-bit range");
		if (max_drafts == 0u)
			return 0;
		if (pos != d2_next_pos_)
			d2_restart(pos);

		const uint32_t n_draft = d2_.B - 1u;
		const uint32_t n_out = std::min(max_drafts, n_draft);
		int rc = d2_draft_pass(anchor_token, pos, out_logits);
		if (rc != 0)
			return fail(rc, "DFlash2 draft pass failed on the device");
		for (uint32_t i = 0u; i < n_out; i++) {
			if (d2_.host_out_tok[i] < 0 ||
			    static_cast<uint32_t>(d2_.host_out_tok[i]) >= d2_.V) {
				if (out_logits)
					out_logits->clear();
				return fail(-ERANGE, "DFlash2 drafter produced non-finite logits");
			}
		}
		out_tokens.assign(d2_.host_out_tok.begin(), d2_.host_out_tok.begin() + n_out);
		if (out_logits)
			out_logits->resize(static_cast<size_t>(n_out) * d2_.V);
		return 0;
	}

	int rollback_dflash2_kv(size_t new_kv_len, std::string *err) override
	{
		if (!d2_.loaded)
			return 0;
		if (new_kv_len > d2_next_pos_) {
			if (err)
				*err = "cannot roll the DFlash2 context forward past its committed "
				       "end";
			return -ERANGE;
		}
		if (new_kv_len <= d2_ring_lo_)
			d2_restart(new_kv_len);
		else
			d2_next_pos_ = new_kv_len;
		d2_stage_rows_ = 0u;
		return 0;
	}

	int reset_dflash2_state() override
	{
		d2_restart(0u);
		d2_stage_rows_ = 0u;
		return 0;
	}

	uint32_t dflash2_block_size() const override
	{
		return d2_.loaded ? d2_.B : 0u;
	}

	int load_lora_adapter(uint32_t adapter_id, const LoraAdapter &adapter,
	                      std::string *err = nullptr) override
	{
		if (device_ == nil) {
			if (err)
				*err = "Metal device not initialized";
			return -ENODEV;
		}
		if (layers_.empty() && !has_head_ && !has_embed_) {
			if (err)
				*err = "cannot load LoRA adapter before loading a base model";
			return -EINVAL;
		}

		MetalLoraAdapter loaded;
		loaded.targets.reserve(adapter.tensors.size());
		struct LoraGuard {
			MetalBackend     *self;
			MetalLoraAdapter &ad;
			bool              active = true;
			~LoraGuard()
			{
				if (active)
					self->free_lora_adapter(ad);
			}
		} lora_guard{this, loaded};
		@autoreleasepool {
			for (const LoraTensor &t : adapter.tensors) {
				if (experts_only_)
					continue;
				if (t.key.target == LoraTarget::LmHead) {
					if (!has_head_ || !lm_head_.valid())
						continue;
				} else {
					if (t.key.layer_idx < 0 ||
					    static_cast<uint32_t>(t.key.layer_idx) < layer_start_ ||
					    static_cast<uint32_t>(t.key.layer_idx) >= layer_end_) {
						continue;
					}
				}
				if (t.rank == 0u || t.in_dim == 0u || t.out_dim == 0u ||
				    !std::isfinite(t.base_scale) ||
				    t.a_f16.size() != static_cast<size_t>(t.rank) * t.in_dim ||
				    t.b_f16.size() != static_cast<size_t>(t.out_dim) * t.rank) {
					if (err) {
						*err = "invalid LoRA tensor dimensions or payload "
						       "for '" +
						       t.canonical_name + "'";
					}
					return -EINVAL;
				}

				bool fused_qkv = false;
				bool fused_gu = false;
				bool split_qkv = false;
				if (t.key.layer_idx >= 0) {
					const size_t local_idx =
						static_cast<size_t>(t.key.layer_idx) - layer_start_;
					if (local_idx >= layers_.size())
						continue;
					const MetalLayerWeights &lw = layers_[local_idx];
					fused_qkv = lw.has_fused_qkv && lw.attn_qkv_full.valid();
					fused_gu = lw.has_ffn_gate_up && lw.ffn_gate_up.valid();
					split_qkv = lw.split_fused_qkv;
				}

				ResolvedLoraTarget resolved{};
				if (!resolve_lora_target_for_model(t, cfg_, fused_qkv, fused_gu,
				                                   resolved, err))
					return -EINVAL;

				if (t.key.target == LoraTarget::AttnQkv && split_qkv) {
					const MetalLayerWeights &lw =
						layers_[static_cast<size_t>(t.key.layer_idx) -
					                layer_start_];
					if (!lw.attn_q.valid() || !lw.attn_k.valid() ||
					    !lw.attn_v.valid()) {
						if (err) {
							*err = "LoRA target '" + t.canonical_name +
							       "' does not match a loaded "
							       "projection on Metal backend";
						}
						return -EINVAL;
					}
					const uint64_t expected_out =
						static_cast<uint64_t>(lw.attn_q.R) + lw.attn_k.R +
						lw.attn_v.R;
					if (lw.attn_q.K != t.in_dim || lw.attn_k.K != t.in_dim ||
					    lw.attn_v.K != t.in_dim || expected_out != t.out_dim) {
						if (err) {
							*err = "LoRA shape mismatch for '" +
							       t.canonical_name + "' (adapter in=" +
							       std::to_string(t.in_dim) +
							       " out=" + std::to_string(t.out_dim) +
							       ", base in=" +
							       std::to_string(lw.attn_q.K) +
							       " out=" +
							       std::to_string(expected_out) + ")";
						}
						return -EINVAL;
					}
					id<MTLBuffer> shared_a = upload_raw_buf(
						t.a_f16.data(), t.a_f16.size() * sizeof(uint16_t));
					if (shared_a == nil) {
						if (err)
							*err = "failed to allocate Metal buffer "
							       "for LoRA adapter";
						return -ENOMEM;
					}
					struct SplitSlice {
						LoraTarget target;
						uint32_t row_off;
						uint32_t out_dim;
					};
					const SplitSlice slices[3] = {
						{LoraTarget::AttnQ, 0u, lw.attn_q.R},
						{LoraTarget::AttnK, lw.attn_q.R, lw.attn_k.R},
						{LoraTarget::AttnV, lw.attn_q.R + lw.attn_k.R,
					         lw.attn_v.R},
					};
					for (const SplitSlice &sl : slices) {
						MetalLoraTarget mt;
						mt.base_key =
							LoraSlotKey{t.key.layer_idx, sl.target};
						mt.in_dim = t.in_dim;
						mt.out_dim = sl.out_dim;
						mt.out_offset = 0u;
						mt.rank = t.rank;
						mt.base_scale = t.base_scale;
						mt.a_buf = [shared_a retain];
						residency_.track(mt.a_buf);
						mt.b_buf = upload_raw_buf(
							t.b_f16.data() +
								static_cast<size_t>(sl.row_off) *
									t.rank,
							static_cast<size_t>(sl.out_dim) * t.rank *
								sizeof(uint16_t));
						if (mt.b_buf == nil) {
							free_buf(mt.a_buf);
							free_buf(shared_a);
							if (err)
								*err = "failed to allocate Metal "
								       "buffer for LoRA adapter";
							return -ENOMEM;
						}
						loaded.targets.push_back(std::move(mt));
					}
					free_buf(shared_a);
					continue;
				}

				const MetalWeight *base =
					find_loaded_base_weight(resolved.base_key);
				if (!base || !base->valid()) {
					if (err) {
						*err = "LoRA target '" + t.canonical_name +
						       "' does not match a loaded projection on "
						       "Metal backend";
					}
					return -EINVAL;
				}
				if (base->K != t.in_dim ||
				    static_cast<uint64_t>(resolved.out_offset) + resolved.out_dim >
				            base->R) {
					if (err) {
						*err = "LoRA shape mismatch for '" +
						       t.canonical_name +
						       "' (adapter in=" + std::to_string(t.in_dim) +
						       " out=" + std::to_string(t.out_dim) +
						       " off=" +
						       std::to_string(resolved.out_offset) +
						       ", base in=" + std::to_string(base->K) +
						       " out=" + std::to_string(base->R) + ")";
					}
					return -EINVAL;
				}

				MetalLoraTarget mt;
				mt.base_key = resolved.base_key;
				mt.in_dim = t.in_dim;
				mt.out_dim = resolved.out_dim;
				mt.out_offset = resolved.out_offset;
				mt.rank = t.rank;
				mt.base_scale = t.base_scale;
				mt.a_buf = upload_raw_buf(t.a_f16.data(),
				                          t.a_f16.size() * sizeof(uint16_t));
				mt.b_buf = upload_raw_buf(t.b_f16.data(),
				                          t.b_f16.size() * sizeof(uint16_t));
				if (mt.a_buf == nil || mt.b_buf == nil) {
					free_buf(mt.a_buf);
					free_buf(mt.b_buf);
					if (err)
						*err = "failed to allocate Metal buffer for LoRA "
						       "adapter";
					return -ENOMEM;
				}
				loaded.targets.push_back(std::move(mt));
			}
		}

		auto old_it = lora_adapters_.find(adapter_id);
		if (old_it != lora_adapters_.end()) {
			free_lora_adapter(old_it->second);
			lora_adapters_.erase(old_it);
		}
		lora_adapters_[adapter_id] = std::move(loaded);
		lora_guard.active = false;
		rebuild_active_lora_map();
		if (!active_lora_by_key_.empty()) {
			const uint32_t cap = std::max<uint32_t>(scratch_tokens_, 128u);
			int rc = ensure_lora_tmp_buf(cap);
			if (rc != 0)
				return rc;
		}
		residency_.commit_if_dirty();
		return 0;
	}

	void unload_lora_adapter(uint32_t adapter_id) override
	{
		auto it = lora_adapters_.find(adapter_id);
		if (it != lora_adapters_.end()) {
			free_lora_adapter(it->second);
			lora_adapters_.erase(it);
		}
		active_lora_bindings_.erase(
			std::remove_if(active_lora_bindings_.begin(), active_lora_bindings_.end(),
		                       [adapter_id](const ActiveLoraBinding &b) {
					       return b.adapter_id == adapter_id;
				       }),
			active_lora_bindings_.end());
		rebuild_active_lora_map();
	}

	int set_active_loras(const ActiveLoraBinding *bindings, size_t count) override
	{
		if (count > 0u && !bindings)
			return -EINVAL;
		std::vector<ActiveLoraBinding> next;
		next.reserve(count);
		for (size_t i = 0u; i < count; i++) {
			if (!std::isfinite(bindings[i].scale))
				return -EINVAL;
			if (lora_adapters_.find(bindings[i].adapter_id) == lora_adapters_.end())
				return -ENOENT;
			next.push_back(bindings[i]);
		}
		active_lora_bindings_ = std::move(next);
		rebuild_active_lora_map();
		if (!active_lora_by_key_.empty()) {
			const uint32_t cap = std::max<uint32_t>(scratch_tokens_, 128u);
			int rc = ensure_lora_tmp_buf(cap);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	void set_scope_context_batched(const scope::ScopePlan *const *plans,
				       scope::ScopeStepCapture *const *captures,
				       uint32_t n_items) override
	{
		scope_plan_    = nullptr;
		scope_capture_ = nullptr;
		scope_batch_plans_.clear();
		scope_batch_captures_.clear();
		if (plans && n_items > 0u) {
			scope_batch_plans_.assign(plans, plans + n_items);
			if (captures)
				scope_batch_captures_.assign(captures, captures + n_items);
			else
				scope_batch_captures_.assign(n_items, nullptr);
		}
	}

	int collapse_hc_hidden(const float *res_rows,
			       uint32_t n_rows,
			       float *d_model_out) override
	{
		if (!has_head_ || experts_only_)
			return -ENOTSUP;
		if (!res_rows || !d_model_out || n_rows == 0u)
			return -EINVAL;
		const uint32_t d = cfg_.d_model;
		if (cfg_.is_glm5()) {
			const uint32_t hc = cfg_.hc_mult;
			for (uint32_t t = 0u; t < n_rows; t++) {
				const float *src = res_rows + static_cast<size_t>(t) * hc * d;
				float *dst       = d_model_out + static_cast<size_t>(t) * d;
				for (uint32_t i = 0u; i < d; i++) {
					float s = 0.0f;
					for (uint32_t c = 0u; c < hc; c++)
						s += src[static_cast<size_t>(c) * d + i];
					dst[i] = s / static_cast<float>(hc);
				}
			}
			return 0;
		}
		if (cfg_.has_altup()) {
			if (altup_unembd_proj_.size() != cfg_.altup_num_inputs - 1u)
				return -EINVAL;
			if (scratch_tokens_ == 0u || altup_active_buf_ == nil) {
				int rc = ensure_scratch(std::min<uint32_t>(n_rows, 128u));
				if (rc != 0)
					return rc;
			}
			int rc = sync();
			if (rc != 0)
				return rc;
			const uint32_t chunk_cap = std::max<uint32_t>(1u, scratch_tokens_);
			const uint32_t res_dim = cfg_.residual_dim();
			const uint32_t first_m = std::min(n_rows, chunk_cap);
			@autoreleasepool {
				id<MTLBuffer> in_buf = alloc_shared_buf(
					static_cast<size_t>(first_m) * res_dim * sizeof(float));
				id<MTLBuffer> out_buf = alloc_shared_buf(
					static_cast<size_t>(first_m) * d * sizeof(float));
				if (in_buf == nil || out_buf == nil) {
					release_buf(in_buf);
					release_buf(out_buf);
					return -ENOMEM;
				}
				for (uint32_t row0 = 0u; row0 < n_rows && rc == 0;
				     row0 += chunk_cap) {
					const uint32_t m = std::min(chunk_cap, n_rows - row0);
					std::memcpy([in_buf contents],
					            res_rows + static_cast<size_t>(row0) * res_dim,
					            static_cast<size_t>(m) * res_dim *
					                    sizeof(float));
					id<MTLCommandBuffer> cb = [queue_ commandBuffer];
					id<MTLComputeCommandEncoder> enc =
						(cb != nil) ? [cb computeCommandEncoder] : nil;
					if (enc == nil) {
						rc = -ENOMEM;
						break;
					}
					encode_altup_collapse(enc, in_buf, 0u, m, out_buf);
					[enc endEncoding];
					rc = commit_and_wait(cb);
					if (rc == 0) {
						std::memcpy(
							d_model_out + static_cast<size_t>(row0) * d,
							[out_buf contents],
							static_cast<size_t>(m) * d * sizeof(float));
					}
				}
				release_buf(in_buf);
				release_buf(out_buf);
			}
			return rc;
		}
		if (cfg_.has_mhc()) {
			if (!hc_head_.valid)
				return -EINVAL;
			if (scratch_tokens_ == 0u || mhc_xn_buf_ == nil) {
				int rc = ensure_scratch(std::min<uint32_t>(n_rows, 128u));
				if (rc != 0)
					return rc;
			}
			int rc = sync();
			if (rc != 0)
				return rc;
			const uint32_t chunk_cap = std::max<uint32_t>(1u, scratch_tokens_);
			const uint32_t res_dim   = cfg_.residual_dim();
			const uint32_t first_m   = std::min(n_rows, chunk_cap);
			@autoreleasepool {
				id<MTLBuffer> in_buf  = alloc_shared_buf(static_cast<size_t>(first_m) * res_dim * sizeof(float));
				id<MTLBuffer> out_buf = alloc_shared_buf(static_cast<size_t>(first_m) * d * sizeof(float));
				if (in_buf == nil || out_buf == nil) {
					release_buf(in_buf);
					release_buf(out_buf);
					return -ENOMEM;
				}
				for (uint32_t row0 = 0u; row0 < n_rows && rc == 0; row0 += chunk_cap) {
					const uint32_t m = std::min(chunk_cap, n_rows - row0);
					std::memcpy([in_buf contents],
						    res_rows + static_cast<size_t>(row0) * res_dim,
						    static_cast<size_t>(m) * res_dim * sizeof(float));
					id<MTLCommandBuffer> cb = [queue_ commandBuffer];
					id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
					if (enc == nil) {
						rc = -ENOMEM;
						break;
					}
					encode_mhc_pre_mix(enc, in_buf, 0u, hc_head_, m, out_buf, nil);
					[enc endEncoding];
					rc = commit_and_wait(cb);
					if (rc == 0) {
						std::memcpy(d_model_out + static_cast<size_t>(row0) * d,
							    [out_buf contents],
							    static_cast<size_t>(m) * d * sizeof(float));
					}
				}
				release_buf(in_buf);
				release_buf(out_buf);
			}
			return rc;
		}
		std::memcpy(d_model_out, res_rows, static_cast<size_t>(n_rows) * d * sizeof(float));
		return 0;
	}

	int project_hidden_to_logits(const float *d_model_rows,
				     uint32_t n_rows,
				     float *logits_out) override
	{
		if (!has_head_ || experts_only_)
			return -ENOTSUP;
		if (!d_model_rows || !logits_out || n_rows == 0u || !lm_head_.valid())
			return -EINVAL;
		const bool need_norm = !(cfg_.has_mhc() && !cfg_.is_glm5());
		if (need_norm && output_norm_w_ == nil)
			return -EINVAL;

		const uint32_t d         = cfg_.d_model;
		const uint32_t vocab     = cfg_.vocab_size;
		const uint32_t out_cols  = std::max(vocab, lm_head_.R);
		const uint32_t chunk_cap = std::min<uint32_t>(n_rows, 64u);
		int rc = 0;
		if (!active_lora_by_key_.empty()) {
			rc = ensure_lora_tmp_buf(chunk_cap);
			if (rc != 0)
				return rc;
		}
		@autoreleasepool {
			id<MTLBuffer> in_buf   = alloc_shared_buf(static_cast<size_t>(chunk_cap) * d * sizeof(float));
			id<MTLBuffer> norm_buf = need_norm
							 ? alloc_shared_buf(static_cast<size_t>(chunk_cap) * d * sizeof(float))
							 : nil;
			id<MTLBuffer> out_buf  = alloc_shared_buf(static_cast<size_t>(chunk_cap) * out_cols * sizeof(float));
			if (in_buf == nil || (need_norm && norm_buf == nil) || out_buf == nil) {
				release_buf(in_buf);
				release_buf(norm_buf);
				release_buf(out_buf);
				return -ENOMEM;
			}
			for (uint32_t row0 = 0u; row0 < n_rows && rc == 0; row0 += chunk_cap) {
				const uint32_t m = std::min(chunk_cap, n_rows - row0);
				std::memcpy([in_buf contents],
					    d_model_rows + static_cast<size_t>(row0) * d,
					    static_cast<size_t>(m) * d * sizeof(float));
				id<MTLCommandBuffer> cb = [queue_ commandBuffer];
				id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
				if (enc == nil) {
					rc = -ENOMEM;
					break;
				}
				id<MTLBuffer> mm_in = in_buf;
				if (need_norm) {
					if (cfg_.use_layer_norm || cfg_.encoder.use_layer_norm) {
						encode_layernorm(enc, in_buf, output_norm_w_,
						                 output_norm_b_, norm_buf, m, d);
					} else {
						encode_rmsnorm(enc, in_buf, 0u, output_norm_w_,
						               norm_buf, m, d, cfg_.rms_eps);
					}
					mm_in = norm_buf;
				}
				encode_matmul(enc, mm_in, m, lm_head_, nil, out_buf);
				if (cfg_.has_logit_scale())
					encode_vec_scale(enc, out_buf, m * out_cols,
					                 cfg_.logit_scale);
				if (cfg_.final_logit_softcap > 0.0f)
					encode_logit_softcap(enc, out_buf, m * out_cols,
					                     cfg_.final_logit_softcap);
				[enc endEncoding];
				rc = commit_and_wait(cb);
				if (rc == 0) {
					const float *src = static_cast<const float *>([out_buf contents]);
					float       *dst = logits_out + static_cast<size_t>(row0) * vocab;
					if (out_cols == vocab) {
						std::memcpy(dst, src, static_cast<size_t>(m) * vocab * sizeof(float));
					} else {
						for (uint32_t r = 0u; r < m; r++) {
							std::memcpy(dst + static_cast<size_t>(r) * vocab,
								    src + static_cast<size_t>(r) * out_cols,
								    static_cast<size_t>(vocab) * sizeof(float));
						}
					}
				}
			}
			release_buf(in_buf);
			release_buf(norm_buf);
			release_buf(out_buf);
		}
		return rc;
	}

	int write_hidden_to_shared(macrdna_metal_buf_t *shared,
				   size_t byte_offset,
				   uint32_t n_tokens,
				   bool wire_f32) override
	{
		if (!shared || n_tokens == 0u || cfg_.residual_dim() == 0u)
			return -EINVAL;
		if (scratch_tokens_ < n_tokens || hidden_buf_ == nil)
			return -EINVAL;

		return export_f32_buf_to_shared(hidden_buf_,
						static_cast<size_t>(n_tokens) * cfg_.residual_dim(),
						shared, byte_offset, wire_f32);
	}

	int read_hidden_from_shared(macrdna_metal_buf_t *shared,
				    size_t byte_offset,
				    uint32_t n_tokens,
				    bool wire_f32) override
	{
		if (!shared || n_tokens == 0u || cfg_.residual_dim() == 0u)
			return -EINVAL;

		int rc = ensure_scratch(n_tokens);
		if (rc != 0)
			return rc;

		rc = import_f32_buf_from_shared(shared, byte_offset,
						hidden_buf_,
						static_cast<size_t>(n_tokens) * cfg_.residual_dim(),
						wire_f32);
		if (rc == 0) {
			last_hidden_tokens_ = n_tokens;
			h_nextn_tokens_ = 0u;
		}
		return rc;
	}

	size_t layer_state_bytes(uint32_t layer, uint32_t n_tokens) const override
	{
		return state_coord_.layer_state_bytes(cfg_, layer, n_tokens);
	}

	int export_layer_state_slot(uint32_t slot_id, uint32_t layer, uint32_t pos_start,
	                            uint32_t n_tokens, macrdna_metal_buf_t *shared,
	                            size_t byte_offset) override
	{
		return state_coord_.transfer_layer_state(cfg_, slot_id, layer, pos_start, n_tokens,
		                                         shared, byte_offset, true, *this);
	}

	int import_layer_state_slot(uint32_t slot_id, uint32_t layer, uint32_t pos_start,
	                            uint32_t n_tokens, macrdna_metal_buf_t *shared,
	                            size_t byte_offset) override
	{
		return state_coord_.transfer_layer_state(cfg_, slot_id, layer, pos_start, n_tokens,
		                                         shared, byte_offset, false, *this);
	}

	int capture_state_snapshot_slot(uint32_t slot_id,
					uint32_t seq_len,
					uint32_t mtp_seq_len,
					StateSnapshot &out) override
	{
		const int rc = state_coord_.capture_state_snapshot_slot(slot_id, seq_len, mtp_seq_len, out, *this);
		if (rc == 0)
			out.mrope_delta = slot_mrope_delta(slot_id);
		return rc;
	}

	int restore_state_snapshot_slot(uint32_t slot_id,
					const StateSnapshot &snap,
					uint32_t restore_seq_len = 0u,
					uint32_t skip_kv_blocks = 0u) override
	{
		const int rc = state_coord_.restore_state_snapshot_slot(
			slot_id, snap, restore_seq_len, skip_kv_blocks, *this);
		if (rc == 0)
			set_slot_mrope_delta(slot_id, snap.mrope_delta);
		return rc;
	}

	int restore_state_snapshot_prefix_slot(uint32_t slot_id, const StateSnapshot &snap,
	                                       uint32_t restore_seq_len = 0u,
	                                       uint32_t skip_kv_blocks = 0u) override
	{
		const int rc = state_coord_.restore_state_snapshot_prefix_slot(
			slot_id, snap, restore_seq_len, skip_kv_blocks, *this);
		if (rc == 0)
			set_slot_mrope_delta(slot_id, snap.mrope_delta);
		return rc;
	}

	/* ------------------------------------------------------------------ */
	/* Stage 2b.2 Heterogeneous MoE expert-split primitives               */
	/* ------------------------------------------------------------------ */

	int run_layer_split_moe_begin_slot(uint32_t layer,
					   uint32_t slot_id,
					   uint32_t pos,
					   uint32_t n_tokens,
					   uint32_t remote_exp_start,
					   uint32_t remote_exp_end,
					   macrdna_metal_buf_t *shared,
					   size_t in_offset,
					   size_t route_offset,
					   bool wire_f32,
					   uint32_t *out_remote_active) override
	{
		if (out_remote_active)
			*out_remote_active = 0u;
		if ((pending_mrope_tokens_ != 0u && pending_mrope_tokens_ != n_tokens) ||
		    (pending_bidir_tokens_ != 0u && pending_bidir_tokens_ != n_tokens)) {
			clear_pending_multimodal();
			return -EINVAL;
		}
		if (slot_id >= max_slots_ || pos > max_seq_len_ || n_tokens > max_seq_len_ - pos) {
			clear_pending_multimodal();
			return -EINVAL;
		}
		const int rc = run_layer_split_moe_begin_impl(layer, SlotBatchSpec::single(slot_id, pos, n_tokens),
							      remote_exp_start, remote_exp_end,
							      shared, in_offset, route_offset,
							      wire_f32, out_remote_active);
		if (rc != 0)
			clear_pending_multimodal();
		return rc;
	}

	int run_layer_split_moe_begin_batched(uint32_t layer,
					      const BatchItem *items,
					      uint32_t n_items,
					      uint32_t remote_exp_start,
					      uint32_t remote_exp_end,
					      macrdna_metal_buf_t *shared,
					      size_t in_offset,
					      size_t route_offset,
					      bool wire_f32,
					      uint32_t *out_remote_active) override
	{
		if (out_remote_active)
			*out_remote_active = 0u;
		clear_pending_multimodal();
		if (n_items == 0u)
			return 0;
		if (experts_only_ || max_slots_ == 0u || max_seq_len_ == 0u)
			return -EINVAL;
		int vrc = validate_batch_items(items, n_items, max_slots(), max_seq_len_,
					       /*require_unique_slots=*/true);
		if (vrc != 0)
			return vrc;
		uint32_t slot_ids[kMaxBatchSlots]{};
		uint32_t positions[kMaxBatchSlots]{};
		unpack_batch_items(items, n_items, slot_ids, positions);
		return run_layer_split_moe_begin_impl(layer, SlotBatchSpec::batched(slot_ids, positions, n_items),
						      remote_exp_start, remote_exp_end,
						      shared, in_offset, route_offset,
						      wire_f32, out_remote_active);
	}

	int run_layer_split_moe_begin_impl(uint32_t layer,
					   const SlotBatchSpec &spec,
					   uint32_t remote_exp_start,
					   uint32_t remote_exp_end,
					   macrdna_metal_buf_t *shared,
					   size_t in_offset,
					   size_t route_offset,
					   bool wire_f32,
					   uint32_t *out_remote_active)
	{
		const uint32_t n_tokens = spec.n_tokens;
		if (experts_only_ || !shared || !out_remote_active || n_tokens == 0u)
			return -EINVAL;
		if (layer < layer_start_ || layer >= layer_end_)
			return -EINVAL;
		if (states_.size() != layers_.size() || scratch_tokens_ < n_tokens || hidden_buf_ == nil)
			return -EINVAL;
		if (has_gemma4_ple_ && !scope_ple_all_disabled(spec) &&
		    gemma4_ple_cur_tokens_ != n_tokens)
			return -EINVAL;

		struct macrdna_metal_buf_info info;
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.mtl_buffer || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;

		const size_t x_elems = static_cast<size_t>(n_tokens) * cfg_.d_model;
		const size_t x_bytes = x_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		const size_t top_k   = cfg_.n_experts_used;
		const size_t route_bytes = sizeof(MoeRouteHeader) +
					   static_cast<size_t>(n_tokens) * top_k *
					   (sizeof(int32_t) + sizeof(float));
		if (in_offset > info.size || x_bytes > info.size - in_offset)
			return -EINVAL;
		if (route_offset > info.size || route_bytes > info.size - route_offset)
			return -EINVAL;
		if (wire_f32 && (in_offset & 3u) != 0u)
			return -EINVAL;
		if (!wire_f32 && (in_offset & 1u) != 0u)
			return -EINVAL;

		const size_t idx = layer - layer_start_;
		const auto &lw = layers_[idx];
		auto &st = states_[idx];

		*out_remote_active = 0u;

		if (int swa_rc = validate_swa_ring_chunk(layer, layer + 1u,
		                                         batched_n_tokens_for_guard(spec));
		    swa_rc != 0)
			return swa_rc;

		if (state_coord_.has_paged_kv()) {
			int erc = ensure_writable_spec_kv_blocks(spec);
			if (erc != 0)
				return erc;
			if (layer_kind_has_kv(lw.kind)) {
				int brc = sync_block_tables();
				if (brc != 0)
					return brc;
			}
		}

		rc = ensure_mla_kvb(spec);
		if (rc != 0)
			return rc;

		const bool batched     = spec.is_batched();
		const bool want_scope  = scope_active_for_step(n_tokens, batched);
		const bool want_writes = want_scope && scope_wants_writes(n_tokens, batched);
		split_batched_ = batched;
		split_pre_hidden_.clear();
		split_pos_ = batched ? 0u : spec.pos;
		if (batched) {
			split_batch_items_.resize(n_tokens);
			for (uint32_t i = 0u; i < n_tokens; i++)
				split_batch_items_[i] = BatchItem{spec.batch_slot_ids[i], spec.batch_positions[i]};
		} else {
			split_batch_items_.clear();
		}
		if (want_scope) {
			rc = sync();
			if (rc != 0)
				return rc;
			scope_prepare_step(n_tokens, batched);
			if (want_writes) {
				const float *h_cur = static_cast<const float *>([hidden_buf_ contents]);
				split_pre_hidden_.assign(
					h_cur, h_cur + static_cast<size_t>(n_tokens) * cfg_.residual_dim());
			}
		}

		if (want_writes && lw.hc_attn.valid) {
			@autoreleasepool {
				id<MTLCommandBuffer> cb = [queue_ commandBuffer];
				id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
				if (enc == nil)
					return -ENOMEM;
				if (lw.has_ple)
					encode_ple_block_impl(enc, lw, st, spec);
				encode_attention_sublayer_impl(enc, lw, st, spec);
				[enc endEncoding];
				rc = commit_and_wait(cb);
				if (rc != 0)
					return rc;
			}
			scope_capture_mhc_reads(layer, n_tokens, batched);
		} else if (want_writes && lw.glm5_hc_attn.valid) {
			if (lw.has_ple && !scope_ple_all_disabled(spec)) {
				@autoreleasepool {
					id<MTLCommandBuffer> cb = [queue_ commandBuffer];
					id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
					if (enc == nil)
						return -ENOMEM;
					encode_ple_block_impl(enc, lw, st, spec);
					[enc endEncoding];
					rc = commit_and_wait(cb);
					if (rc != 0)
						return rc;
				}
			}
			scope_capture_glm5_reads(layer, lw.glm5_hc_attn,
						 static_cast<const float *>([hidden_buf_ contents]),
						 n_tokens, batched);
		}

		@autoreleasepool {
			id<MTLBuffer> shared_mtl = static_cast<id<MTLBuffer>>(info.mtl_buffer);
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;

			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			if (!(want_writes && lw.hc_attn.valid)) {
				/* 1. Optional PLE + Attention / DeltaNet + Residual/mHC combine */
				if (lw.has_ple && !(want_writes && lw.glm5_hc_attn.valid))
					encode_ple_block_impl(enc, lw, st, spec);
				encode_attention_sublayer_impl(enc, lw, st, spec);
			}

			/* 2. Pre-FFN Norm (or parallel-MoE router + pre_norm_2) -> x_norm_buf_ */
			if (cfg_.moe_parallel_dense && lw.is_moe) {
				if (cfg_.moe_router_rms_scale) {
					encode_moe_route(enc, lw, n_tokens);
					encode_rmsnorm(enc, hidden_buf_, 0u, lw.ffn_pre_norm_2_w,
					               x_norm_buf_, n_tokens, cfg_.d_model,
					               cfg_.rms_eps);
				} else {
					encode_rmsnorm(enc, hidden_buf_, 0u, lw.ffn_pre_norm_2_w,
					               x_norm_buf_, n_tokens, cfg_.d_model,
					               cfg_.rms_eps);
					encode_moe_route(enc, lw, n_tokens);
				}
			} else if (lw.is_moe && cfg_.moe_router_rms_scale) {
				encode_moe_route(enc, lw, n_tokens);
				encode_pre_ffn_norm(enc, lw, n_tokens);
			} else {
				encode_pre_ffn_norm(enc, lw, n_tokens);
				if (lw.is_moe && cfg_.parallel_attn_ffn)
					encode_copy_f32(enc, par_norm_buf_, x_norm_buf_,
					                n_tokens * cfg_.d_model);
				if (lw.is_moe)
					encode_moe_route(enc, lw, n_tokens);
			}

			/* 4. Pack x_norm_buf_ -> shared@in_offset in same command buffer */
			if (!wire_f32 && lw.is_moe) {
				CastWireParams cp{};
				cp.half_offset = static_cast<uint64_t>(in_offset >> 1);
				cp.count       = static_cast<uint32_t>(x_elems);
				cp.pad         = 0u;
				[enc setComputePipelineState:pso_pack_f16_];
				[enc setBuffer:x_norm_buf_ offset:0 atIndex:0];
				[enc setBuffer:shared_mtl offset:0 atIndex:1];
				[enc setBytes:&cp length:sizeof(cp) atIndex:2];
				dispatch_1d(enc, pso_pack_f16_, static_cast<uint32_t>(x_elems));
			}

			[enc endEncoding];

			if (wire_f32 && lw.is_moe) {
				id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
				if (blit == nil)
					return -ENOMEM;
				[blit copyFromBuffer:x_norm_buf_
					sourceOffset:0u
					    toBuffer:shared_mtl
				   destinationOffset:static_cast<NSUInteger>(in_offset)
						size:static_cast<NSUInteger>(x_bytes)];
				[blit endEncoding];
			}

			rc = commit_and_wait(cb);
			if (rc != 0)
				return rc;
		}

		h_nextn_tokens_ = 0u;
		if (!lw.is_moe)
			return 0;

		const auto *eids = static_cast<const int32_t *>([moe_exp_ids_buf_ contents]);
		const auto *ewts = static_cast<const float *>([moe_exp_weights_buf_ contents]);
		const size_t total_tk = static_cast<size_t>(n_tokens) * top_k;

		if (want_scope && scope_wants_routing(n_tokens, batched))
			scope_record_routing(layer, eids, ewts, n_tokens, batched);

		uint32_t n_remote = 0u;
		for (size_t i = 0; i < total_tk; i++) {
			const int32_t eid = eids[i];
			if (eid >= 0 &&
			    static_cast<uint32_t>(eid) >= remote_exp_start &&
			    static_cast<uint32_t>(eid) < remote_exp_end) {
				n_remote++;
			}
		}

		*out_remote_active = n_remote;
		if (n_remote > 0u) {
			uint8_t *rp = static_cast<uint8_t *>(info.cpu_ptr) + route_offset;
			MoeRouteHeader hdr{};
			hdr.n_tokens        = n_tokens;
			hdr.top_k           = static_cast<uint32_t>(top_k);
			hdr.n_active_remote = n_remote;
			hdr.reserved        = 0u;
			std::memcpy(rp, &hdr, sizeof(hdr));
			rp += sizeof(hdr);
			std::memcpy(rp, eids, total_tk * sizeof(int32_t));
			rp += total_tk * sizeof(int32_t);
			std::memcpy(rp, ewts, total_tk * sizeof(float));
		}

		return 0;
	}

	int run_layer_split_moe_local(uint32_t layer, uint32_t n_tokens) override
	{
		if (experts_only_ || n_tokens == 0u)
			return -EINVAL;
		if (layer < layer_start_ || layer >= layer_end_)
			return -EINVAL;
		if (scratch_tokens_ < n_tokens || x_norm_buf_ == nil)
			return -EINVAL;
		if (!active_lora_by_key_.empty()) {
			int rc = ensure_lora_tmp_buf(n_tokens);
			if (rc != 0)
				return rc;
		}

		const auto &lw = layers_[layer - layer_start_];

		if (lw.is_moe && lw.moe_cached) {
			int rc = run_moe_cached_experts(lw, layer, n_tokens, proj_buf_);
			if (rc != 0 || !lw.has_shared_expert)
				return rc;
			@autoreleasepool {
				id<MTLCommandBuffer> cb = [queue_ commandBuffer];
				id<MTLComputeCommandEncoder> enc =
					(cb != nil) ? [cb computeCommandEncoder] : nil;
				if (enc == nil)
					return -ENOMEM;
				encode_shared_expert_add(enc, lw, n_tokens, proj_buf_);
				[enc endEncoding];
				commit_cb(cb);
			}
			return 0;
		}

		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			if (!layer_runs_ffn(lw)) {
				/* mixer-only block: nothing to compute, finish skips the residual */
			} else if (lw.is_moe) {
				encode_moe_local_experts(enc, lw, n_tokens, proj_buf_);
				if (lw.has_shared_expert)
					encode_shared_expert_add(enc, lw, n_tokens, proj_buf_);
			} else {
				encode_dense_swiglu_body(enc, lw, n_tokens, proj_buf_,
				                         cfg_.parallel_attn_ffn ? par_norm_buf_
				                                                : x_norm_buf_);
			}

			[enc endEncoding];
			commit_cb(cb);
		}
		return 0;
	}

	int run_layer_split_moe_finish(uint32_t layer,
				       uint32_t n_tokens,
				       macrdna_metal_buf_t *shared,
				       size_t out_offset,
				       bool has_remote,
				       bool wire_f32) override
	{
		const int rc = run_layer_split_moe_finish_impl(layer, n_tokens, shared, out_offset,
							       has_remote, wire_f32);
		if (rc != 0 || layer + 1u >= layer_end_)
			clear_pending_multimodal();
		return rc;
	}

	int run_layer_split_moe_finish_impl(uint32_t layer,
				       uint32_t n_tokens,
				       macrdna_metal_buf_t *shared,
				       size_t out_offset,
				       bool has_remote,
				       bool wire_f32)
	{
		if (experts_only_ || n_tokens == 0u)
			return -EINVAL;
		if (layer < layer_start_ || layer >= layer_end_)
			return -EINVAL;
		if (scratch_tokens_ < n_tokens || hidden_buf_ == nil || proj_buf_ == nil)
			return -EINVAL;

		id<MTLBuffer> shared_mtl = nil;
		const size_t out_elems = static_cast<size_t>(n_tokens) * cfg_.d_model;
		if (has_remote) {
			if (!shared)
				return -EINVAL;
			struct macrdna_metal_buf_info info;
			int rc = macrdna_metal_buf_get_info(shared, &info);
			if (rc != 0 || !info.mtl_buffer)
				return rc != 0 ? rc : -EIO;
			const size_t out_bytes = out_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
			if (out_offset > info.size || out_bytes > info.size - out_offset)
				return -EINVAL;
			if (!wire_f32 && (out_offset & 1u) != 0u)
				return -EINVAL;
			if (wire_f32 && (out_offset & 3u) != 0u)
				return -EINVAL;
			shared_mtl = static_cast<id<MTLBuffer>>(info.mtl_buffer);
		}

		const auto &lw = layers_[layer - layer_start_];
		std::vector<uint32_t> split_slot_ids;
		std::vector<uint32_t> split_positions;
		SlotBatchSpec split_spec = SlotBatchSpec::single(0u, split_pos_, n_tokens);
		if (split_batched_) {
			const size_t lim = std::min<size_t>(n_tokens, split_batch_items_.size());
			split_slot_ids.resize(n_tokens, 0u);
			split_positions.resize(n_tokens, 0u);
			for (size_t i = 0u; i < lim; i++) {
				split_slot_ids[i]  = split_batch_items_[i].slot_id;
				split_positions[i] = split_batch_items_[i].pos;
			}
			split_spec = SlotBatchSpec::batched(split_slot_ids.data(), split_positions.data(), n_tokens);
		}
		PackedSteerMap packed_steer;
		{
			const int s_rc = prepare_steer_staging(layer, layer + 1u, split_spec, packed_steer);
			if (s_rc != 0)
				return s_rc;
		}

		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			if (has_remote && shared_mtl != nil) {
				if (wire_f32) {
					ElemParams ep{static_cast<uint32_t>(out_elems)};
					[enc setComputePipelineState:pso_add_res_];
					[enc setBuffer:proj_buf_ offset:0 atIndex:0];
					[enc setBuffer:shared_mtl offset:static_cast<NSUInteger>(out_offset) atIndex:1];
					[enc setBytes:&ep length:sizeof(ep) atIndex:2];
					dispatch_1d(enc, pso_add_res_, static_cast<uint32_t>(out_elems));
				} else {
					CastWireParams cp{};
					cp.half_offset = static_cast<uint64_t>(out_offset >> 1);
					cp.count       = static_cast<uint32_t>(out_elems);
					cp.pad         = 0u;
					[enc setComputePipelineState:pso_add_f16_];
					[enc setBuffer:shared_mtl offset:0 atIndex:0];
					[enc setBuffer:proj_buf_ offset:0 atIndex:1];
					[enc setBytes:&cp length:sizeof(cp) atIndex:2];
					dispatch_1d(enc, pso_add_f16_, static_cast<uint32_t>(out_elems));
				}
			}

			if (cfg_.moe_parallel_dense && lw.is_moe) {
				encode_rmsnorm(enc, proj_buf_, 0u, lw.ffn_post_norm_2_w, proj_buf_,
				               n_tokens, cfg_.d_model, cfg_.rms_eps);
				encode_rmsnorm(enc, hidden_buf_, 0u, lw.ffn_norm_w, x_norm_buf_,
				               n_tokens, cfg_.d_model, cfg_.rms_eps);
				encode_dense_swiglu_body(enc, lw, n_tokens, ffn_parallel_buf_);
				encode_rmsnorm(enc, ffn_parallel_buf_, 0u, lw.ffn_post_norm_1_w,
				               ffn_parallel_buf_, n_tokens, cfg_.d_model,
				               cfg_.rms_eps);
				encode_add_residual(enc, proj_buf_, ffn_parallel_buf_,
				                    n_tokens * cfg_.d_model);
			}
			if (layer_runs_ffn(lw))
				encode_post_ffn_residual(enc, lw, n_tokens, proj_buf_);
			if (lw.has_gemma4_ple && !scope_ple_all_disabled(split_spec))
				encode_gemma4_ple_layer(enc,
				                        static_cast<uint32_t>(layer - layer_start_),
				                        lw, split_spec);
			if (lw.layer_output_scale != 1.0f)
				encode_vec_scale(enc, hidden_buf_, n_tokens * cfg_.residual_dim(),
				                 lw.layer_output_scale);
			if (!split_batched_)
				encode_deepstack_for_layer(enc, layer, n_tokens);
			if (!packed_steer.empty())
				encode_scope_steering(enc, layer, split_spec, packed_steer);

			[enc endEncoding];
			if (scope_wants_writes(n_tokens, split_batched_) ||
			    scope_wants_lens(n_tokens, split_batched_)) {
				const int rc = commit_and_wait(cb);
				if (rc != 0)
					return rc;
				scope_record_writes_and_lens(layer, split_pre_hidden_,
							     static_cast<const float *>([hidden_buf_ contents]),
							     n_tokens, split_batched_);
			} else {
				commit_cb(cb);
			}
		}
		split_pre_hidden_.clear();
		split_pos_ = 0u;
		split_batch_items_.clear();
		h_nextn_tokens_ = 0u;
		return 0;
	}

	int run_moe_experts_from_shared(uint32_t layer,
					uint32_t n_tokens,
					macrdna_metal_buf_t *shared,
					size_t in_offset,
					size_t route_offset,
					size_t out_offset,
					bool wire_f32) override
	{
		if (!shared || n_tokens == 0u || !cfg_.is_moe())
			return -EINVAL;
		if (layer < layer_start_ || layer >= layer_end_)
			return -EINVAL;
		const auto &lw = layers_[layer - layer_start_];
		if (!lw.is_moe)
			return -EINVAL;

		struct macrdna_metal_buf_info info;
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.mtl_buffer || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;

		const size_t top_k = cfg_.n_experts_used;
		const size_t x_elems = static_cast<size_t>(n_tokens) * cfg_.d_model;
		const size_t x_bytes = x_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		const size_t total_tk = static_cast<size_t>(n_tokens) * top_k;
		const size_t route_bytes = sizeof(MoeRouteHeader) +
					   total_tk * (sizeof(int32_t) + sizeof(float));

		if (in_offset > info.size || x_bytes > info.size - in_offset)
			return -EINVAL;
		if (out_offset > info.size || x_bytes > info.size - out_offset)
			return -EINVAL;
		if (route_offset > info.size || route_bytes > info.size - route_offset)
			return -EINVAL;
		if (wire_f32 && ((in_offset & 3u) != 0u || (out_offset & 3u) != 0u))
			return -EINVAL;
		if (!wire_f32 && ((in_offset & 1u) != 0u || (out_offset & 1u) != 0u))
			return -EINVAL;

		MoeRouteHeader hdr{};
		const uint8_t *rp = static_cast<const uint8_t *>(info.cpu_ptr) + route_offset;
		std::memcpy(&hdr, rp, sizeof(hdr));
		if (hdr.n_tokens != n_tokens || hdr.top_k != top_k)
			return -EINVAL;

		rc = ensure_scratch(n_tokens);
		if (rc != 0)
			return rc;
		rc = sync();
		if (rc != 0)
			return rc;

		std::memcpy([moe_exp_ids_buf_ contents],
			    rp + sizeof(MoeRouteHeader),
			    total_tk * sizeof(int32_t));
		std::memcpy([moe_exp_weights_buf_ contents],
			    rp + sizeof(MoeRouteHeader) + total_tk * sizeof(int32_t),
			    total_tk * sizeof(float));

		@autoreleasepool {
			id<MTLBuffer> shared_mtl = static_cast<id<MTLBuffer>>(info.mtl_buffer);
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;

			if (wire_f32) {
				id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
				if (blit == nil)
					return -ENOMEM;
				[blit copyFromBuffer:shared_mtl
					sourceOffset:static_cast<NSUInteger>(in_offset)
					    toBuffer:x_norm_buf_
				   destinationOffset:0u
						size:static_cast<NSUInteger>(x_bytes)];
				[blit endEncoding];
			}

			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			if (!wire_f32) {
				CastWireParams cp{};
				cp.half_offset = static_cast<uint64_t>(in_offset >> 1);
				cp.count       = static_cast<uint32_t>(x_elems);
				cp.pad         = 0u;
				[enc setComputePipelineState:pso_unpack_f16_];
				[enc setBuffer:shared_mtl offset:0 atIndex:0];
				[enc setBuffer:x_norm_buf_ offset:0 atIndex:1];
				[enc setBytes:&cp length:sizeof(cp) atIndex:2];
				dispatch_1d(enc, pso_unpack_f16_, static_cast<uint32_t>(x_elems));
			}

			if (lw.moe_cached) {
				/* Host-side routing and expert streaming run between two command buffers. */
				[enc endEncoding];
				rc = commit_and_wait(cb);
				if (rc != 0)
					return rc;
				rc = run_moe_cached_experts(lw, layer, n_tokens, proj_buf_);
				if (rc != 0)
					return rc;
				cb = [queue_ commandBuffer];
				if (cb == nil)
					return -ENOMEM;
				enc = [cb computeCommandEncoder];
				if (enc == nil)
					return -ENOMEM;
			} else {
				encode_moe_local_experts(enc, lw, n_tokens, proj_buf_);
			}

			if (!wire_f32) {
				CastWireParams cp{};
				cp.half_offset = static_cast<uint64_t>(out_offset >> 1);
				cp.count       = static_cast<uint32_t>(x_elems);
				cp.pad         = 0u;
				[enc setComputePipelineState:pso_pack_f16_];
				[enc setBuffer:proj_buf_ offset:0 atIndex:0];
				[enc setBuffer:shared_mtl offset:0 atIndex:1];
				[enc setBytes:&cp length:sizeof(cp) atIndex:2];
				dispatch_1d(enc, pso_pack_f16_, static_cast<uint32_t>(x_elems));
			}

			[enc endEncoding];

			if (wire_f32) {
				id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
				if (blit == nil)
					return -ENOMEM;
				[blit copyFromBuffer:proj_buf_
					sourceOffset:0u
					    toBuffer:shared_mtl
				   destinationOffset:static_cast<NSUInteger>(out_offset)
						size:static_cast<NSUInteger>(x_bytes)];
				[blit endEncoding];
			}

			rc = commit_and_wait(cb);
		}
		return rc;
	}

	/* ------------------------------------------------------------------ */
	/* Stage 2b.2 Native MTP (nextn) draft primitives                     */
	/* ------------------------------------------------------------------ */

	int export_mtp_hidden(macrdna_metal_buf_t *shared,
			      size_t byte_offset,
			      uint32_t n_tokens,
			      bool wire_f32) override
	{
		if (!shared || experts_only_ || n_tokens == 0u || cfg_.residual_dim() == 0u)
			return -EINVAL;
		if (scratch_tokens_ < n_tokens || hidden_buf_ == nil)
			return -EINVAL;

		/* GLM-5.3 hands the MTP block the head-normed d_model hidden (as CpuRefBackend does), not its hc streams. */
		if (cfg_.is_glm5()) {
			const size_t d  = cfg_.d_model;
			const size_t ne = static_cast<size_t>(n_tokens) * d;
			if (h_nextn_tokens_ >= n_tokens && x_norm_buf_ != nil)
				return export_f32_buf_to_shared(x_norm_buf_, ne, shared, byte_offset, wire_f32,
								static_cast<size_t>(h_nextn_tokens_ - n_tokens) * d);
			if (output_norm_w_ == nil || x_norm_buf_ == nil || last_hidden_tokens_ < n_tokens)
				return -EINVAL;
			@autoreleasepool {
				id<MTLCommandBuffer> cb = [queue_ commandBuffer];
				if (cb == nil)
					return -ENOMEM;
				id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
				if (enc == nil)
					return -ENOMEM;
				encode_glm5_head_norm(enc, last_hidden_tokens_ - n_tokens, n_tokens, x_norm_buf_);
				[enc endEncoding];
				commit_cb(cb);
			}
			/* x_norm_buf_ now holds exactly these rows, so they are the window any narrower export is served from. */
			h_nextn_first_t_ = last_hidden_tokens_ - n_tokens;
			h_nextn_tokens_  = n_tokens;
			return export_f32_buf_to_shared(x_norm_buf_, ne, shared, byte_offset, wire_f32, 0u);
		}

		const size_t h_dim   = cfg_.residual_dim();
		const size_t n_elems = static_cast<size_t>(n_tokens) * h_dim;

		/*
		 * Exact match with CpuRefBackend:
		 *   - qwen4exp (mHC): export pre-head hidden [n_tokens, hc_mult * d_model]
		 *   - qwen35 / qwen35moe: export post-output_norm [n_tokens, d_model]
		 */
		if (cfg_.has_mhc()) {
			uint32_t row_off = 0u;
			if (h_nextn_tokens_ >= n_tokens)
				row_off = h_nextn_first_t_ + (h_nextn_tokens_ - n_tokens);
			else if (last_hidden_tokens_ >= n_tokens)
				row_off = last_hidden_tokens_ - n_tokens;
			return export_f32_buf_to_shared(hidden_buf_, n_elems, shared, byte_offset, wire_f32,
							static_cast<size_t>(row_off) * h_dim);
		}

		if (h_nextn_tokens_ >= n_tokens && x_norm_buf_ != nil) {
			const size_t elem_off = static_cast<size_t>(h_nextn_tokens_ - n_tokens) * h_dim;
			return export_f32_buf_to_shared(x_norm_buf_, n_elems, shared, byte_offset, wire_f32, elem_off);
		}

		if (output_norm_w_ == nil)
			return -EINVAL;
		const uint32_t row_off = (last_hidden_tokens_ >= n_tokens)
					 ? (last_hidden_tokens_ - n_tokens) : 0u;
		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;
			if (cfg_.use_layer_norm || cfg_.encoder.use_layer_norm) {
				encode_layernorm(enc, hidden_buf_, output_norm_w_, output_norm_b_,
				                 x_norm_buf_, n_tokens, cfg_.d_model,
				                 static_cast<size_t>(row_off) * cfg_.d_model *
				                         sizeof(float));
			} else {
				encode_rmsnorm(enc, hidden_buf_, row_off * cfg_.d_model,
				               output_norm_w_, x_norm_buf_, n_tokens, cfg_.d_model,
				               cfg_.rms_eps);
			}
			[enc endEncoding];
			commit_cb(cb);
		}
		return export_f32_buf_to_shared(x_norm_buf_, n_elems, shared, byte_offset, wire_f32, 0u);
	}

	int run_mtp_step(const int32_t *token_ids,
			 uint32_t pos,
			 uint32_t n_tokens,
			 macrdna_metal_buf_t *h_shared,
			 size_t h_offset,
			 bool wire_f32,
			 float *logits_out) override
	{
		if (!mtp_.loaded || !token_ids || n_tokens == 0u || !token_embd_.valid())
			return -EINVAL;
		if (logits_out != nullptr && !lm_head_.valid())
			return -EINVAL;
		if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;
		if (cfg_.is_glm5())
			return run_mtp_step_glm5(token_ids, pos, n_tokens, h_shared, h_offset, wire_f32, logits_out);

		const bool mtp_uses_mhc = mtp_.layer.hc_attn.valid;
		id<MTLBuffer> fallback_hn_buf = nil;
		if (!mtp_.hc_head.valid && !(mtp_uses_mhc && hc_head_.valid)) {
			fallback_hn_buf = (mtp_.head_norm_w != nil) ? mtp_.head_norm_w : output_norm_w_;
			if (fallback_hn_buf == nil)
				return -EINVAL;
		}

		for (uint32_t t = 0; t < n_tokens; t++) {
			int32_t id = token_ids[t];
			if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size)
				return -EINVAL;
		}

		const size_t res_d = cfg_.residual_dim();
		const size_t res_elems = static_cast<size_t>(n_tokens) * res_d;
		if (h_shared == nullptr) {
			if (mtp_h_tokens_ < n_tokens || mtp_h_buf_ == nil)
				return -EINVAL;
		}

		int rc = ensure_scratch(n_tokens);
		if (rc != 0)
			return rc;

		const size_t logits_bytes = static_cast<size_t>(n_tokens) *
					    cfg_.vocab_size * sizeof(float);
		if (logits_out != nullptr) {
			rc = ensure_logits_buf(logits_bytes);
			if (rc != 0)
				return rc;
		}

		size_t h_read_byte_off = 0u;
		if (h_shared != nullptr) {
			rc = ensure_mtp_h_buf(n_tokens, false);
			if (rc != 0)
				return rc;
			rc = import_f32_buf_from_shared(h_shared, h_offset, mtp_h_buf_, res_elems, wire_f32);
			if (rc != 0)
				return rc;
			mtp_h_tokens_ = n_tokens;
			h_read_byte_off = 0u;
		} else {
			h_read_byte_off = static_cast<size_t>(mtp_h_tokens_ - n_tokens) * res_d * sizeof(float);
		}

		const size_t ids_bytes = static_cast<size_t>(n_tokens) * sizeof(int32_t);
		const bool use_inline_bytes = (ids_bytes <= 4096u);
		if (!use_inline_bytes) {
			rc = sync();
			if (rc != 0)
				return rc;
			std::memcpy([token_ids_buf_ contents], token_ids, ids_bytes);
		}

		rc = ensure_mla_kvb(SlotBatchSpec::single(0u, pos, n_tokens));
		if (rc != 0)
			return rc;

		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;

			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			/* 1. Embed token_ids -> mtp_e_buf_ [n_tokens, d_model] */
			rc = quant_reg_.encode_embed(enc, token_embd_,
						     use_inline_bytes ? token_ids : nullptr,
						     use_inline_bytes ? nil : token_ids_buf_,
						     mtp_e_buf_, n_tokens, cfg_.d_model);
			if (rc != 0) {
				[enc endEncoding];
				return rc;
			}

			/* 2. enorm(e) and hnorm(h_prev) */
			const uint32_t e_dim = mtp_.enorm_dim;
			const uint32_t h_dim = mtp_.hnorm_dim;
			const uint32_t eh_in_dim = mtp_.eh_proj.K;
			id<MTLBuffer> e_src = mtp_e_buf_;
			if (mtp_.enorm_w != nil) {
				if (e_dim == cfg_.residual_dim() && cfg_.has_mhc()) {
					MhcBroadcastParams bp{n_tokens, cfg_.hc_mult, cfg_.d_model};
					[enc setComputePipelineState:pso_mhc_broadcast_];
					[enc setBuffer:mtp_e_buf_ offset:0 atIndex:0];
					[enc setBuffer:mtp_hidden_buf_ offset:0 atIndex:1];
					[enc setBytes:&bp length:sizeof(bp) atIndex:2];
					dispatch_1d(enc, pso_mhc_broadcast_, n_tokens * cfg_.residual_dim());

					MhcRmsNormParams np{};
					np.n_tokens      = n_tokens;
					np.hc_mult       = cfg_.hc_mult;
					np.d_model       = cfg_.d_model;
					np.eps           = cfg_.rms_eps;
					np.x_elem_offset = 0u;
					[enc setComputePipelineState:pso_mhc_rmsnorm_];
					[enc setBuffer:mtp_hidden_buf_ offset:0 atIndex:0];
					[enc setBuffer:mtp_.enorm_w offset:0 atIndex:1];
					[enc setBuffer:mtp_e_buf_ offset:0 atIndex:2];
					[enc setBytes:&np length:sizeof(np) atIndex:3];
					const NSUInteger tg = (cfg_.d_model <= 128u) ? 128u : 256u;
					[enc dispatchThreadgroups:MTLSizeMake(n_tokens * cfg_.hc_mult, 1u, 1u)
					    threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
				} else {
					encode_rmsnorm(enc, mtp_e_buf_, 0u, mtp_.enorm_w, mtp_e_buf_,
						       n_tokens, cfg_.d_model, cfg_.rms_eps);
				}
			}

			uint32_t e_cat_dim = e_dim;
			const bool per_stream_eh = (cfg_.has_mhc() && mtp_uses_mhc &&
						    e_dim == cfg_.d_model &&
						    h_dim == cfg_.residual_dim() &&
						    eh_in_dim == 2u * cfg_.d_model &&
						    mtp_.eh_proj.R == cfg_.d_model);
			if (cfg_.has_mhc() && e_dim == cfg_.d_model && h_dim == cfg_.residual_dim() &&
			    (eh_in_dim == 2u * cfg_.residual_dim() || per_stream_eh)) {
				MhcBroadcastParams bp{n_tokens, cfg_.hc_mult, cfg_.d_model};
				[enc setComputePipelineState:pso_mhc_broadcast_];
				[enc setBuffer:mtp_e_buf_ offset:0 atIndex:0];
				[enc setBuffer:mtp_hidden_buf_ offset:0 atIndex:1];
				[enc setBytes:&bp length:sizeof(bp) atIndex:2];
				dispatch_1d(enc, pso_mhc_broadcast_, n_tokens * cfg_.residual_dim());
				e_src = mtp_hidden_buf_;
				e_cat_dim = cfg_.residual_dim();
			}

			if (mtp_.hnorm_w != nil) {
				if (cfg_.has_mhc() && h_dim == cfg_.residual_dim()) {
					MhcRmsNormParams np{};
					np.n_tokens      = n_tokens;
					np.hc_mult       = cfg_.hc_mult;
					np.d_model       = cfg_.d_model;
					np.eps           = cfg_.rms_eps;
					np.x_elem_offset = 0u;
					[enc setComputePipelineState:pso_mhc_rmsnorm_];
					[enc setBuffer:mtp_h_buf_ offset:static_cast<NSUInteger>(h_read_byte_off) atIndex:0];
					[enc setBuffer:mtp_.hnorm_w offset:0 atIndex:1];
					[enc setBuffer:mtp_h_norm_buf_ offset:0 atIndex:2];
					[enc setBytes:&np length:sizeof(np) atIndex:3];
					const NSUInteger tg = (cfg_.d_model <= 128u) ? 128u : 256u;
					[enc dispatchThreadgroups:MTLSizeMake(n_tokens * cfg_.hc_mult, 1u, 1u)
					    threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
				} else if (cfg_.has_mhc() && h_dim == cfg_.d_model) {
					MhcBroadcastParams mp{n_tokens, cfg_.hc_mult, cfg_.d_model};
					[enc setComputePipelineState:pso_mhc_mean_collapse_];
					[enc setBuffer:mtp_h_buf_ offset:static_cast<NSUInteger>(h_read_byte_off) atIndex:0];
					[enc setBuffer:x_norm_buf_ offset:0 atIndex:1];
					[enc setBytes:&mp length:sizeof(mp) atIndex:2];
					dispatch_1d(enc, pso_mhc_mean_collapse_, n_tokens * cfg_.d_model);
					encode_rmsnorm(enc, x_norm_buf_, 0u, mtp_.hnorm_w, mtp_h_norm_buf_,
						       n_tokens, cfg_.d_model, cfg_.rms_eps);
				} else {
					encode_rmsnorm(enc, mtp_h_buf_,
						       static_cast<uint32_t>(h_read_byte_off / sizeof(float)),
						       mtp_.hnorm_w, mtp_h_norm_buf_,
						       n_tokens, h_dim, cfg_.rms_eps);
				}
			}

			/* 3. Concat [e_norm, h_norm] -> mtp_eh_buf_ and project via eh_proj */
			id<MTLBuffer> h_src = (mtp_.hnorm_w != nil) ? mtp_h_norm_buf_ : mtp_h_buf_;
			const NSUInteger h_src_off = (mtp_.hnorm_w != nil)
						     ? 0u
						     : static_cast<NSUInteger>(h_read_byte_off);
			if (per_stream_eh) {
				/* Real qwen4exp MTP: per hc stream concat [enorm(e), hnorm(h)_s] -> eh_proj */
				const uint32_t n_rows = n_tokens * cfg_.hc_mult;
				Concat2dParams cp{n_rows, cfg_.d_model, cfg_.d_model};
				[enc setComputePipelineState:pso_concat_2d_];
				[enc setBuffer:e_src offset:0 atIndex:0];
				[enc setBuffer:h_src offset:h_src_off atIndex:1];
				[enc setBuffer:mtp_eh_buf_ offset:0 atIndex:2];
				[enc setBytes:&cp length:sizeof(cp) atIndex:3];
				dispatch_1d(enc, pso_concat_2d_, n_rows * 2u * cfg_.d_model);
				encode_matmul(enc, mtp_eh_buf_, n_rows, mtp_.eh_proj, nil, mtp_hidden_buf_);
			} else {
				Concat2dParams cp{n_tokens, e_cat_dim, h_dim};
				[enc setComputePipelineState:pso_concat_2d_];
				[enc setBuffer:e_src offset:0 atIndex:0];
				[enc setBuffer:h_src offset:h_src_off atIndex:1];
				[enc setBuffer:mtp_eh_buf_ offset:0 atIndex:2];
				[enc setBytes:&cp length:sizeof(cp) atIndex:3];
				dispatch_1d(enc, pso_concat_2d_, n_tokens * (e_cat_dim + h_dim));

				id<MTLBuffer> proj_dst = (mtp_uses_mhc && mtp_.eh_proj.R == cfg_.d_model)
							 ? x_norm_buf_ : mtp_hidden_buf_;
				encode_matmul(enc, mtp_eh_buf_, n_tokens, mtp_.eh_proj, nil, proj_dst);

				if (mtp_uses_mhc && mtp_.eh_proj.R == cfg_.d_model) {
					MhcBroadcastParams bp{n_tokens, cfg_.hc_mult, cfg_.d_model};
					[enc setComputePipelineState:pso_mhc_broadcast_];
					[enc setBuffer:proj_dst offset:0 atIndex:0];
					[enc setBuffer:mtp_hidden_buf_ offset:0 atIndex:1];
					[enc setBytes:&bp length:sizeof(bp) atIndex:2];
					dispatch_1d(enc, pso_mhc_broadcast_, n_tokens * cfg_.residual_dim());
				}
			}

			/* 4. Run 1-layer MTP decoder block using mtp_hidden_buf_ without touching trunk hidden_buf_ */
			id<MTLBuffer> saved_hidden = hidden_buf_;
			hidden_buf_ = mtp_hidden_buf_;
			encode_full_layer(enc, mtp_.layer, mtp_state_, pos, n_tokens);
			hidden_buf_ = saved_hidden;

			/* 5. Norm + optional LM head -> logits_buf_ + save next MTP hidden state */
			id<MTLBuffer> next_h_src = mtp_hidden_buf_;
			bool next_h_needs_broadcast = false;
			if (mtp_.hc_head.valid) {
				if (logits_out != nullptr) {
					encode_mhc_pre_mix(enc, mtp_hidden_buf_, 0u,
							   mtp_.hc_head, n_tokens, x_norm_buf_, nil);
				}
				next_h_src = mtp_hidden_buf_;
			} else if (mtp_uses_mhc && hc_head_.valid) {
				if (logits_out != nullptr) {
					encode_mhc_pre_mix(enc, mtp_hidden_buf_, 0u,
							   hc_head_, n_tokens, x_norm_buf_, nil);
				}
				next_h_src = mtp_hidden_buf_;
			} else {
				encode_rmsnorm(enc, mtp_hidden_buf_, 0u, fallback_hn_buf, x_norm_buf_,
					       n_tokens, cfg_.d_model, cfg_.rms_eps);
				next_h_src = x_norm_buf_;
				next_h_needs_broadcast = cfg_.has_mhc();
			}

			if (logits_out != nullptr)
				encode_matmul(enc, x_norm_buf_, n_tokens, lm_head_, nil, logits_buf_);

			if (next_h_needs_broadcast) {
				MhcBroadcastParams bp{n_tokens, cfg_.hc_mult, cfg_.d_model};
				[enc setComputePipelineState:pso_mhc_broadcast_];
				[enc setBuffer:x_norm_buf_ offset:0 atIndex:0];
				[enc setBuffer:mtp_h_buf_ offset:0 atIndex:1];
				[enc setBytes:&bp length:sizeof(bp) atIndex:2];
				dispatch_1d(enc, pso_mhc_broadcast_, n_tokens * cfg_.residual_dim());
			}
			[enc endEncoding];

			/* 6. Save post-MTP hidden into mtp_h_buf_ for chained multi-step drafting */
			if (!next_h_needs_broadcast) {
				id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
				if (blit == nil)
					return -ENOMEM;
				[blit copyFromBuffer:next_h_src
					sourceOffset:0u
					    toBuffer:mtp_h_buf_
				   destinationOffset:0u
						size:static_cast<NSUInteger>(res_elems * sizeof(float))];
				[blit endEncoding];
			}

			rc = commit_and_wait(cb);
			if (rc == 0) {
				h_nextn_tokens_ = 0u;
				mtp_h_tokens_ = n_tokens;
				if (logits_out != nullptr)
					std::memcpy(logits_out, [logits_buf_ contents], logits_bytes);
			}
		}
		return rc;
	}

	/*
	 * GLM-5.3 embedded MTP block (mirrors CpuRefBackend::run_mtp_step_glm5): [RMSNorm(embed; enorm) | RMSNorm(h; hnorm)] ->
	 * eh_proj -> one plain-residual DSA + MoE block over its own contiguous latent / indexer caches -> shared_head.norm ->
	 * lm_head. The first draft's h is the trunk's head-normed hidden; chained drafts feed the block output from before
	 * shared_head.norm. Every row is d_model wide: the block has no hc streams.
	 */
	int run_mtp_step_glm5(const int32_t *token_ids,
			      uint32_t pos,
			      uint32_t n_tokens,
			      macrdna_metal_buf_t *h_shared,
			      size_t h_offset,
			      bool wire_f32,
			      float *logits_out)
	{
		const uint32_t d = cfg_.d_model;
		id<MTLBuffer> head_norm = (mtp_.head_norm_w != nil) ? mtp_.head_norm_w : output_norm_w_;
		if (mtp_.layer.kind != LayerKind::DsaMla || !mtp_.layer.dsa.present || mtp_.enorm_w == nil || mtp_.hnorm_w == nil ||
		    (logits_out != nullptr && head_norm == nil))
			return -EINVAL;
		for (uint32_t t = 0u; t < n_tokens; t++) {
			const int32_t id = token_ids[t];
			if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size)
				return -EINVAL;
		}
		if (h_shared == nullptr && (mtp_h_tokens_ < n_tokens || mtp_h_buf_ == nil))
			return -EINVAL;

		int rc = ensure_scratch(n_tokens);
		if (rc != 0)
			return rc;
		const size_t logits_bytes = static_cast<size_t>(n_tokens) * cfg_.vocab_size * sizeof(float);
		if (logits_out != nullptr) {
			rc = ensure_logits_buf(logits_bytes);
			if (rc != 0)
				return rc;
		}

		const size_t h_elems = static_cast<size_t>(n_tokens) * d;
		uint32_t h_read_elem_off = 0u;
		if (h_shared != nullptr) {
			rc = ensure_mtp_h_buf(n_tokens, false);
			if (rc != 0)
				return rc;
			rc = import_f32_buf_from_shared(h_shared, h_offset, mtp_h_buf_, h_elems, wire_f32);
			if (rc != 0)
				return rc;
			mtp_h_tokens_ = n_tokens;
		} else {
			h_read_elem_off = (mtp_h_tokens_ - n_tokens) * d;
		}

		const size_t ids_bytes = static_cast<size_t>(n_tokens) * sizeof(int32_t);
		const bool use_inline_bytes = (ids_bytes <= 4096u);
		if (!use_inline_bytes) {
			rc = sync();
			if (rc != 0)
				return rc;
			std::memcpy([token_ids_buf_ contents], token_ids, ids_bytes);
		}

		rc = ensure_mla_kvb(SlotBatchSpec::single(0u, pos, n_tokens));
		if (rc != 0)
			return rc;

		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			rc = quant_reg_.encode_embed(enc, token_embd_,
						     use_inline_bytes ? token_ids : nullptr,
						     use_inline_bytes ? nil : token_ids_buf_,
						     mtp_e_buf_, n_tokens, d);
			if (rc != 0) {
				[enc endEncoding];
				return rc;
			}
			encode_rmsnorm(enc, mtp_e_buf_, 0u, mtp_.enorm_w, mtp_e_buf_, n_tokens, d, cfg_.rms_eps);
			encode_rmsnorm(enc, mtp_h_buf_, h_read_elem_off, mtp_.hnorm_w, mtp_h_norm_buf_, n_tokens, d, cfg_.rms_eps);

			Concat2dParams cp{n_tokens, d, d};
			[enc setComputePipelineState:pso_concat_2d_];
			[enc setBuffer:mtp_e_buf_ offset:0 atIndex:0];
			[enc setBuffer:mtp_h_norm_buf_ offset:0 atIndex:1];
			[enc setBuffer:mtp_eh_buf_ offset:0 atIndex:2];
			[enc setBytes:&cp length:sizeof(cp) atIndex:3];
			dispatch_1d(enc, pso_concat_2d_, n_tokens * 2u * d);
			encode_matmul(enc, mtp_eh_buf_, n_tokens, mtp_.eh_proj, nil, mtp_hidden_buf_);

			/* The block runs over mtp_hidden_buf_ without touching the trunk's hidden_buf_. */
			id<MTLBuffer> saved_hidden = hidden_buf_;
			hidden_buf_ = mtp_hidden_buf_;
			encode_full_layer(enc, mtp_.layer, mtp_state_, pos, n_tokens);
			hidden_buf_ = saved_hidden;

			if (logits_out != nullptr) {
				encode_rmsnorm(enc, mtp_hidden_buf_, 0u, head_norm, x_norm_buf_, n_tokens, d, cfg_.rms_eps);
				encode_matmul(enc, x_norm_buf_, n_tokens, lm_head_, nil, logits_buf_);
			}
			[enc endEncoding];

			/* The pre-norm block output feeds the next chained draft. */
			id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
			if (blit == nil)
				return -ENOMEM;
			[blit copyFromBuffer:mtp_hidden_buf_
				sourceOffset:0u
				    toBuffer:mtp_h_buf_
			   destinationOffset:0u
					size:static_cast<NSUInteger>(h_elems * sizeof(float))];
			[blit endEncoding];

			rc = commit_and_wait(cb);
			if (rc == 0) {
				h_nextn_tokens_ = 0u;
				mtp_h_tokens_ = n_tokens;
				if (logits_out != nullptr)
					std::memcpy(logits_out, [logits_buf_ contents], logits_bytes);
			}
		}
		return rc;
	}

	int sync() override
	{
		int rc = pending_error_ ? -EIO : 0;
		pending_error_ = false;
		@autoreleasepool {
			for (id<MTLCommandBuffer> cb : pending_cbs_) {
				if (cb == nil)
					continue;
				[cb waitUntilCompleted];
				if ([cb status] != MTLCommandBufferStatusCompleted) {
					NSError *cb_err = [cb error];
					const char *desc = cb_err != nil
						? [[cb_err localizedDescription] UTF8String]
						: "unknown Metal command buffer error";
					std::fprintf(stderr,
						     "MetalBackend: command buffer failed (status=%lu): %s\n",
						     static_cast<unsigned long>([cb status]), desc);
					rc = -EIO;
				}
				[cb release];
			}
			pending_cbs_.clear();
		}
		return rc;
	}

private:
	/* ------------------------------------------------------------------ */
	/* Pipeline compilation & teardown                                    */
	/* ------------------------------------------------------------------ */

	struct PsoSpec {
		const char *name;
		id<MTLComputePipelineState> MetalBackend::*slot;
	};

	static const std::vector<PsoSpec> &pso_table()
	{
		static const std::vector<PsoSpec> kTable = {
			{"rmsnorm", &MetalBackend::pso_rmsnorm_},
			{"rmsnorm_unit", &MetalBackend::pso_rmsnorm_unit_},
			{"split_q_gate", &MetalBackend::pso_split_q_},
			{"split_qkv_rows", &MetalBackend::pso_split_qkv_},
			{"rope_apply", &MetalBackend::pso_rope_},
			{"rope_apply_mrope", &MetalBackend::pso_rope_mrope_},
			{"q_attn_temp_scale", &MetalBackend::pso_q_attn_temp_},
			{"inject_hidden_rows", &MetalBackend::pso_inject_rows_},
			{"add_hidden_rows", &MetalBackend::pso_add_rows_},
			{"kv_cache_write", &MetalBackend::pso_kv_write_},
			{"gqa_attention", &MetalBackend::pso_gqa_attn_},
			{"swiglu_mul", &MetalBackend::pso_swiglu_},
			{"geglu_mul", &MetalBackend::pso_geglu_mul_},
			{"altup_extract_stream_f32", &MetalBackend::pso_altup_extract_},
			{"altup_mag_norm_store_f32", &MetalBackend::pso_altup_mag_norm_},
			{"altup_predict_mix_f32", &MetalBackend::pso_altup_predict_},
			{"altup_correct_mix_f32", &MetalBackend::pso_altup_correct_},
			{"altup_ple_add_inactive_f32", &MetalBackend::pso_altup_ple_add_},
			{"laurel_combine_f32", &MetalBackend::pso_laurel_combine_},
			{"gaussian_topk_geglu_tanh_f32", &MetalBackend::pso_gaussian_geglu_},
			{"vec_scale", &MetalBackend::pso_vec_scale_},
			{"logit_softcap", &MetalBackend::pso_logit_softcap_},
			{"add_residual", &MetalBackend::pso_add_res_},
			{"zero_f32", &MetalBackend::pso_zero_f32_},
			{"copy_f32", &MetalBackend::pso_copy_f32_},
			{"concat_2d", &MetalBackend::pso_concat_2d_},
			{"deltanet_conv1d_silu", &MetalBackend::pso_conv1d_},
			{"deltanet_recurrence_norm", &MetalBackend::pso_deltanet_},
			{"pack_fp32_to_fp16", &MetalBackend::pso_pack_f16_},
			{"unpack_fp16_to_fp32", &MetalBackend::pso_unpack_f16_},
			{"add_fp16_to_fp32", &MetalBackend::pso_add_f16_},
			{"moe_router_topk", &MetalBackend::pso_moe_router_},
			{"shared_expert_gate_add", &MetalBackend::pso_shexp_gate_add_},
			{"mhc_broadcast_embed", &MetalBackend::pso_mhc_broadcast_},
			{"mhc_rmsnorm", &MetalBackend::pso_mhc_rmsnorm_},
			{"mhc_split_scale_silu", &MetalBackend::pso_mhc_split_silu_},
			{"mhc_mix_gated", &MetalBackend::pso_mhc_mix_gated_},
			{"mhc_post_combine", &MetalBackend::pso_mhc_combine_},
			{"mhc_mean_collapse", &MetalBackend::pso_mhc_mean_collapse_},
			{"qsa_write_raw_k", &MetalBackend::pso_qsa_write_raw_},
			{"qsa_pool_keys", &MetalBackend::pso_qsa_pool_},
			{"qsa_select_blocks", &MetalBackend::pso_qsa_select_},
			{"gqa_attention_sparse", &MetalBackend::pso_gqa_attn_sparse_},
			{"gqa_attention_sparse_splitk", &MetalBackend::pso_gqa_attn_sparse_splitk_},
			{"ple_gate_value", &MetalBackend::pso_ple_gate_value_},
			{"ple_dilated_conv1d_silu", &MetalBackend::pso_ple_conv1d_},
			{"ple_add_residual", &MetalBackend::pso_ple_add_res_},
			{"rope_apply_batched", &MetalBackend::pso_rope_batched_},
			{"deltanet_conv1d_silu_batched", &MetalBackend::pso_conv1d_batched_},
			{"deltanet_recurrence_norm_batched", &MetalBackend::pso_deltanet_batched_},
			{"kv_cache_write_paged", &MetalBackend::pso_kv_write_paged_},
			{"gqa_attention_paged", &MetalBackend::pso_gqa_paged_},
			{"gqa_attention_paged_splitk", &MetalBackend::pso_gqa_paged_splitk_},
			{"gqa_splitk_reduce", &MetalBackend::pso_gqa_splitk_reduce_},
			{"gqa_attention_paged_flash_d64", &MetalBackend::pso_gqa_paged_flash_d64_},
			{"gqa_attention_paged_flash_d128",
		         &MetalBackend::pso_gqa_paged_flash_d128_},
			{"gqa_attention_paged_flash_d256",
		         &MetalBackend::pso_gqa_paged_flash_d256_},
			{"deltanet_chunk_wy_prep", &MetalBackend::pso_dn_chunk_wy_prep_},
			{"deltanet_chunk_state_out_k64",
		         &MetalBackend::pso_dn_chunk_state_out_k64_},
			{"deltanet_chunk_state_out_k128",
		         &MetalBackend::pso_dn_chunk_state_out_k128_},
			{"deltanet_rms_norm_gate", &MetalBackend::pso_dn_rms_norm_gate_},
			{"mamba2_conv1d_silu_f32", &MetalBackend::pso_mamba2_conv_},
			{"mamba2_decode_ssm_f32", &MetalBackend::pso_mamba2_decode_f32_},
			{"mamba2_decode_ssm_bf16", &MetalBackend::pso_mamba2_decode_bf16_},
			{"mamba2_prefill_ssd_chunk_f32", &MetalBackend::pso_mamba2_ssd_f32_},
			{"mamba2_prefill_ssd_chunk_bf16", &MetalBackend::pso_mamba2_ssd_bf16_},
			{"mamba2_gated_rmsnorm_f32", &MetalBackend::pso_mamba2_norm_},
			{"shortconv_fused_f32", &MetalBackend::pso_shortconv_},
			{"relu2_f32", &MetalBackend::pso_relu2_},
			{"moe_expert_bias_relu2_f32", &MetalBackend::pso_moe_relu2_},
			{"residual_add_scaled_f32", &MetalBackend::pso_add_res_scaled_},
			{"moe_group_tokens", &MetalBackend::pso_moe_group_},
			{"moe_gather_sorted_x", &MetalBackend::pso_moe_gather_},
			{"moe_ungroup_weighted_reduce", &MetalBackend::pso_moe_ungroup_},
			{"moe_ungroup_weighted_reduce_bias", &MetalBackend::pso_moe_ungroup_bias_},
			{"moe_repeat_x_topk", &MetalBackend::pso_moe_repeat_x_},
			{"moe_scatter_sorted_weights", &MetalBackend::pso_moe_scatter_weights_},
			{"moe_set_indirect_gu_args", &MetalBackend::pso_moe_set_gu_indirect_},
			{"moe_gptoss_swiglu_decode", &MetalBackend::pso_moe_gptoss_swiglu_dec_},
			{"moe_gptoss_swiglu_grouped", &MetalBackend::pso_moe_gptoss_swiglu_grp_},
			{"moe_add_weighted_down_bias", &MetalBackend::pso_moe_add_down_bias_},
			{"scope_steer_apply_row", &MetalBackend::pso_scope_steer_},
			{"layernorm_rows_f32", &MetalBackend::pso_layernorm_},
			{"layernorm_heads_2d_f32", &MetalBackend::pso_layernorm_heads_2d_},
			{"gelu_rows_f32", &MetalBackend::pso_gelu_},
			{"geglu_mul_rows_f32", &MetalBackend::pso_geglu_},
			{"add_pos_type_embed_f32", &MetalBackend::pso_pos_type_embed_},
			{"bidir_gqa_attention_f32", &MetalBackend::pso_bidir_attn_},
			{"lora_project_a_f16", &MetalBackend::pso_lora_proj_a_},
			{"lora_project_b_add_f16", &MetalBackend::pso_lora_proj_b_},
			{"head_screen_4b", &MetalBackend::pso_head_screen_4b_},
			{"head_screen_mark_topk", &MetalBackend::pso_head_screen_mark_topk_},
			{"head_screen_refine_2b", &MetalBackend::pso_head_screen_refine_2b_},
			{"head_screen_gather_topk", &MetalBackend::pso_head_screen_gather_topk_},
			{"head_screen_draft_2b", &MetalBackend::pso_head_screen_draft_2b_},
			{"dflash2_capture_tap", &MetalBackend::pso_d2_capture_tap_},
			{"dflash2_head_norm_rope", &MetalBackend::pso_d2_head_norm_rope_},
			{"dflash2_ring_store", &MetalBackend::pso_d2_ring_store_},
			{"dflash2_causal_conv", &MetalBackend::pso_d2_causal_conv_},
			{"dflash2_sw_gqa_attn", &MetalBackend::pso_d2_attn_},
			{"dflash2_selector_topk", &MetalBackend::pso_d2_topk_},
			{"dflash2_selector_greedy", &MetalBackend::pso_d2_greedy_},
			{"eagle3_capture_tap", &MetalBackend::pso_e3_capture_tap_},
			{"eagle3_head_norm_rope", &MetalBackend::pso_e3_head_norm_rope_},
			{"eagle3_concat_norm", &MetalBackend::pso_e3_concat_norm_},
			{"eagle3_kv_append", &MetalBackend::pso_e3_kv_append_},
			{"eagle3_causal_gqa", &MetalBackend::pso_e3_causal_gqa_},
			{"eagle3_argmax_d2t", &MetalBackend::pso_e3_argmax_d2t_},
		};
		return kTable;
	}

	id<MTLComputePipelineState> make_pso_from(id<MTLLibrary> lib, const char *fn_name,
	                                          bool quiet = false)
	{
		if (lib == nil)
			return nil;
		NSString *name = [NSString stringWithUTF8String:fn_name];
		id<MTLFunction> fn = [lib newFunctionWithName:name];
		if (fn == nil) {
			if (!quiet)
				std::fprintf(stderr,
				             "MetalBackend: kernel function '%s' not found\n",
				             fn_name);
			return nil;
		}
		NSError *err = nil;
		id<MTLComputePipelineState> pso =
			[device_ newComputePipelineStateWithFunction:fn error:&err];
		[fn release];
		if (pso == nil && !quiet) {
			const char *desc = err != nil ? [[err localizedDescription] UTF8String]
						      : "unknown error";
			std::fprintf(stderr, "MetalBackend: PSO '%s' failed: %s\n", fn_name, desc);
		}
		return pso;
	}

	id<MTLComputePipelineState> make_pso(const char *fn_name)
	{
		return make_pso_from(library_, fn_name, false);
	}

	static const std::vector<PsoSpec> &metal4_flash_pso_table()
	{
		static const std::vector<PsoSpec> kTable = {
			{"gqa_attention_paged_flash_mpp_d64",
		         &MetalBackend::pso_gqa_paged_flash_mpp_d64_},
			{"gqa_attention_paged_flash_mpp_d128",
		         &MetalBackend::pso_gqa_paged_flash_mpp_d128_},
			{"gqa_attention_paged_flash_mpp_d256",
		         &MetalBackend::pso_gqa_paged_flash_mpp_d256_},
			{"gqa_attention_paged_flash_mpp_br64_d64",
		         &MetalBackend::pso_gqa_paged_flash_mpp_br64_d64_},
			{"gqa_attention_paged_flash_mpp_br64_d128",
		         &MetalBackend::pso_gqa_paged_flash_mpp_br64_d128_},
			{"gqa_attention_paged_flash_mpp_splitk_d64",
		         &MetalBackend::pso_gqa_paged_flash_mpp_splitk_d64_},
			{"gqa_attention_paged_flash_mpp_splitk_d128",
		         &MetalBackend::pso_gqa_paged_flash_mpp_splitk_d128_},
			{"gqa_attention_paged_flash_mpp_splitk_d256",
		         &MetalBackend::pso_gqa_paged_flash_mpp_splitk_d256_},
		};
		return kTable;
	}

	void release_metal4_flash_pipelines()
	{
		for (const auto &spec : metal4_flash_pso_table())
			release_pso(this->*(spec.slot));
		has_metal4_flash_attn_ = false;
	}

	bool load_metal4_flash_pipelines()
	{
		release_metal4_flash_pipelines();
		if (metal4_library_ == nil)
			return false;
		for (const auto &spec : metal4_flash_pso_table()) {
			id<MTLComputePipelineState> pso =
				make_pso_from(metal4_library_, spec.name, true);
			if (pso == nil) {
				release_metal4_flash_pipelines();
				return false;
			}
			this->*(spec.slot) = pso;
		}
		has_metal4_flash_attn_ = true;
		return true;
	}

	int load_metallib_file(const std::string &path)
	{
		NSString *ns_path = [NSString stringWithUTF8String:path.c_str()];
		if (ns_path == nil)
			return -EINVAL;
		NSURL *url = [NSURL fileURLWithPath:ns_path];
		if (url == nil)
			return -EINVAL;
		NSError *err = nil;
		library_ = [device_ newLibraryWithURL:url error:&err];
		if (library_ == nil) {
			const char *desc = err != nil ? [[err localizedDescription] UTF8String]
						      : "metallib load failed";
			std::fprintf(stderr, "MetalBackend: loading %s failed: %s\n",
				     path.c_str(), desc);
			return -EINVAL;
		}
		return 0;
	}

	int compile_msl_source(const std::string &src, const std::string &label)
	{
		NSString *ns_src = [NSString stringWithUTF8String:src.c_str()];
		if (ns_src == nil)
			return -EINVAL;
		NSError *err = nil;
		MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
		opts.languageVersion = MTLLanguageVersion3_1;
		library_ = [device_ newLibraryWithSource:ns_src options:opts error:&err];
		[opts release];
		if (library_ == nil) {
			const char *desc = err != nil ? [[err localizedDescription] UTF8String]
						      : "Metal library compile failed";
			std::fprintf(stderr, "MetalBackend: compiling %s failed:\n%s\n",
				     label.c_str(), desc);
			return -EINVAL;
		}
		return 0;
	}

	int compile_pipelines()
	{
		int rc = -ENOENT;
		const char *env_path = std::getenv("CINDER_METAL_KERNELS_PATH");
		if (env_path && env_path[0] != '\0') {
			std::string p(env_path);
			if (ends_with(p, ".metallib")) {
				rc = load_metallib_file(p);
			} else {
				std::string src;
				if (!read_file_to_string(p, src)) {
					std::fprintf(stderr,
						     "MetalBackend: failed reading CINDER_METAL_KERNELS_PATH '%s'\n",
						     p.c_str());
					return -ENOENT;
				}
				std::string expanded;
				rc = inline_local_metal_includes(src, p, expanded);
				if (rc == 0)
					rc = compile_msl_source(expanded, p);
			}
			if (rc != 0)
				return rc;
		} else {
			/* 1. Try precompiled .metallib relative to executable */
			for (const auto &p : engine::metallib_candidates(engine::executable_dir(),
									"metal_ops.metallib")) {
				if (access(p.c_str(), R_OK) == 0 && load_metallib_file(p) == 0) {
					rc = 0;
					break;
				}
			}
			/* 2. Fallback to compiled-in MSL source (CWD-independent) */
			if (rc != 0) {
				std::string embedded(
					reinterpret_cast<const char *>(kEmbeddedMetalOpsSource),
					sizeof(kEmbeddedMetalOpsSource) - 1u);
				rc = compile_msl_source(embedded, "<embedded metal_ops.metal>");
				if (rc != 0)
					return rc;
			}
		}

		for (const auto &spec : pso_table()) {
			this->*(spec.slot) = make_pso(spec.name);
			if (this->*(spec.slot) == nil) {
				release_pipelines();
				return -EINVAL;
			}
		}

		load_metal4_library();
		rc = quant_reg_.init_pipelines(device_, library_, metal4_library_);
		if (rc == 0 && metal4_library_ != nil && !load_metal4_flash_pipelines())
			rc = -EINVAL;
		if (rc != 0 && metal4_library_ != nil) {
			/* A companion library that does not match this build must not disable the backend. */
			release_metal4_flash_pipelines();
			metal4_status_ = "companion library rejected (incomplete or mismatched kernels)";
			[metal4_library_ release];
			metal4_library_ = nil;
			rc = quant_reg_.init_pipelines(device_, library_, nil);
		}
		if (rc != 0) {
			release_pipelines();
			return rc;
		}

		return 0;
	}

	/*
	 * Optional Metal 4 companion library (metal4_ops.metallib, -std=metal4.0) with the
	 * MetalPerformancePrimitives matmul2d kernels. Only attempted on macOS 26+ with an
	 * Apple10-class GPU; uses CINDER_METAL4_METALLIB exclusively when set, otherwise
	 * probes locations derived from the executable directory (never the working
	 * directory). A missing or unloadable library is not an error: the registry falls
	 * back to Metal 3.1 simdgroup_matrix kernels and set_matmul_path(Mpp) reports
	 * -ENOTSUP with metal4_status_.
	 */
	void load_metal4_library()
	{
		metal4_library_ = nil;
		metal4_status_.clear();
#if defined(__MAC_26_0)
		if (@available(macOS 26.0, *)) {
			if (![device_ supportsFamily:MTLGPUFamilyApple10]) {
				metal4_status_ = "GPU does not support MTLGPUFamilyApple10";
				return;
			}
		} else {
			metal4_status_ = "requires macOS 26 or newer";
			return;
		}
#else
		metal4_status_ = "built with macOS SDK older than 26.0";
		return;
#endif

		/* An explicit CINDER_METAL4_METALLIB is the only candidate: a bad path is reported, never
		 * silently replaced by a library found elsewhere. */
		std::vector<std::string> candidates;
		const char *env_path = std::getenv("CINDER_METAL4_METALLIB");
		const bool explicit_path = env_path && env_path[0] != '\0';
		if (explicit_path)
			candidates.emplace_back(env_path);
		else
			candidates = engine::metallib_candidates(engine::executable_dir(),
								 "metal4_ops.metallib");

		for (const std::string &path : candidates) {
			if (access(path.c_str(), R_OK) != 0) {
				if (explicit_path)
					metal4_status_ = "CINDER_METAL4_METALLIB '" + path + "' is not readable";
				continue;
			}
			NSString *ns_path = [NSString stringWithUTF8String:path.c_str()];
			NSURL *url = (ns_path != nil) ? [NSURL fileURLWithPath:ns_path] : nil;
			if (url == nil)
				continue;
			NSError *err = nil;
			id<MTLLibrary> lib = [device_ newLibraryWithURL:url error:&err];
			if (lib != nil) {
				metal4_library_ = lib;
				return;
			}
			metal4_status_ = "loading " + path + " failed: " +
					 (err != nil ? [[err localizedDescription] UTF8String] : "unknown error");
		}
		if (metal4_status_.empty())
			metal4_status_ = "metal4_ops.metallib not found";
	}

	void release_pipelines()
	{
		release_metal4_flash_pipelines();
		quant_reg_.release_pipelines();
		for (const auto &spec : pso_table())
			release_pso(this->*(spec.slot));
		release_mla_pipelines();
		release_glm5_pipelines();
	}

	/* ------------------------------------------------------------------ */
	/* Buffer allocation & cleanup helpers                                */
	/* ------------------------------------------------------------------ */

	id<MTLBuffer> alloc_shared_buf(size_t bytes)
	{
		if (bytes == 0u)
			bytes = 16u;
		id<MTLBuffer> buf = [device_ newBufferWithLength:static_cast<NSUInteger>(bytes)
							options:MTLResourceStorageModeShared];
		if (buf != nil)
			residency_.track(buf);
		return buf;
	}

	id<MTLBuffer> alloc_zero_buf(size_t bytes)
	{
		id<MTLBuffer> b = alloc_shared_buf(bytes);
		if (b != nil && bytes > 0u)
			std::memset([b contents], 0, bytes);
		return b;
	}

	/* Single-command-buffer staging upload; retained by command encoders rather than MTLResidencySet. */
	id<MTLBuffer> upload_transient_buf(const void *data, size_t bytes)
	{
		if (!data || bytes == 0u)
			return nil;
		return [device_ newBufferWithBytes:data
					    length:static_cast<NSUInteger>(bytes)
					   options:MTLResourceStorageModeShared];
	}

	id<MTLBuffer> upload_raw_buf(const void *data, size_t bytes)
	{
		id<MTLBuffer> buf = upload_transient_buf(data, bytes);
		if (buf != nil)
			residency_.track(buf);
		return buf;
	}

	int upload_matrix_weight(const TensorView &tv, MetalWeight &out)
	{
		free_weight(out);
		if (tv.ndims < 2u || tv.dims[0] == 0u || tv.dims[1] == 0u ||
		    tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
		    tv.dims[1] > std::numeric_limits<uint32_t>::max())
			return -EINVAL;

		WeightBundle wb{};
		int rc = active_store_->materialize_bundle(tv, plane_scratch_, wb, nullptr);
		if (rc != 0)
			return rc;
		if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes)
			return -EINVAL;
		rc = quant_reg_.validate_bundle(wb, static_cast<uint32_t>(tv.dims[0]),
						static_cast<uint32_t>(tv.dims[1]), false);
		if (rc != 0)
			return rc;

		out.format         = wb.format;
		out.type           = (wb.ggml_type != GgmlType::Unknown) ? wb.ggml_type : tv.type;
		out.n_planes       = wb.n_planes;
		out.bits           = wb.bits;
		out.group_size     = wb.group_size;
		out.format_flags   = wb.format_flags;
		out.format_meta[0] = wb.format_meta[0];
		out.format_meta[1] = wb.format_meta[1];
		out.K              = static_cast<uint32_t>(tv.dims[0]);
		out.R              = static_cast<uint32_t>(tv.dims[1]);

		for (uint32_t p = 0u; p < wb.n_planes; p++) {
			const WeightPlane &pl = wb.planes[p];
			uint64_t total_bytes = 0u;
			if (!pl.data ||
			    weight_plane_byte_span(pl, tv.dims[1], false, total_bytes) != 0 ||
			    total_bytes == 0u ||
			    total_bytes > std::numeric_limits<size_t>::max()) {
				free_weight(out);
				return -EINVAL;
			}
			id<MTLBuffer> buf = upload_raw_buf(pl.data, static_cast<size_t>(total_bytes));
			if (buf == nil) {
				free_weight(out);
				return -ENOMEM;
			}
			out.bufs[p]           = buf;
			out.plane_dtypes[p]   = pl.dtype;
			out.plane_layouts[p]  = pl.layout;
			out.row_bytes[p]      = pl.row_bytes;
			out.plane_bytes[p]    = static_cast<size_t>(total_bytes);
			out.tile_r[p]         = pl.tile_r;
			out.tile_k[p]         = pl.tile_k;
			out.tile_row_phase[p] = pl.tile_row_phase;
		}

		if (!quant_reg_.supports_weight(out)) {
			free_weight(out);
			return -ENOTSUP;
		}
		return 0;
	}

	/*
	 * Materializes a [K, R] matrix bundle once and slices contiguous row ranges of sizes
	 * rows[0..n_slices-1], sharing PlaneLayout::InputVec buffers across slices.
	 */
	int upload_matrix_row_ranges(const TensorView &tv, const uint32_t *rows, uint32_t n_slices,
	                             MetalWeight *const *outs, uint64_t start_row = 0u)
	{
		if (n_slices == 0u || !rows || !outs)
			return -EINVAL;
		auto release_all = [&]() {
			for (uint32_t s = 0u; s < n_slices; s++) {
				if (outs[s])
					free_weight(*outs[s]);
			}
		};
		release_all();
		if (tv.ndims < 2u || tv.dims[0] == 0u ||
		    tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
		    tv.dims[1] > std::numeric_limits<uint32_t>::max())
			return -EINVAL;
		uint64_t total_rows = 0u;
		for (uint32_t s = 0u; s < n_slices; s++) {
			if (!outs[s] || rows[s] == 0u)
				return -EINVAL;
			total_rows += rows[s];
		}
		if (start_row > tv.dims[1] || total_rows > tv.dims[1] - start_row)
			return -EINVAL;

		WeightBundle wb{};
		int rc = active_store_->materialize_bundle(tv, plane_scratch_, wb, nullptr);
		if (rc != 0)
			return rc;
		if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes)
			return -EINVAL;
		rc = quant_reg_.validate_bundle(wb, static_cast<uint32_t>(tv.dims[0]),
						static_cast<uint32_t>(tv.dims[1]), false);
		if (rc != 0)
			return rc;

		for (uint32_t s = 0u; s < n_slices; s++) {
			MetalWeight &dst = *outs[s];
			dst.format         = wb.format;
			dst.type           = (wb.ggml_type != GgmlType::Unknown) ? wb.ggml_type : tv.type;
			dst.n_planes       = wb.n_planes;
			dst.bits           = wb.bits;
			dst.group_size     = wb.group_size;
			dst.format_flags   = wb.format_flags;
			dst.format_meta[0] = wb.format_meta[0];
			dst.format_meta[1] = wb.format_meta[1];
			dst.K              = static_cast<uint32_t>(tv.dims[0]);
			dst.R = rows[s];
		}

		for (uint32_t p = 0u; p < wb.n_planes; p++) {
			const WeightPlane &pl = wb.planes[p];
			uint64_t row_begin = start_row;
			id<MTLBuffer> shared_in = nil;
			size_t shared_off = 0u, shared_bytes = 0u;
			for (uint32_t s = 0u; s < n_slices; s++) {
				size_t off = 0u;
				size_t bytes = 0u;
				uint16_t phase = 0u;
				rc = weight_plane_row_slice_span(pl, tv.dims[1], row_begin, rows[s],
				                                 off, bytes, &phase);
				if (!pl.data || rc != 0) {
					release_all();
					return (rc != 0) ? rc : -EINVAL;
				}
				id<MTLBuffer> buf = nil;
				if (pl.layout == PlaneLayout::InputVec && shared_in != nil &&
				    off == shared_off && bytes == shared_bytes) {
					/* Share auxiliary input vector (e.g., EXL3 suh [K]) with balanced retain. */
					buf = [shared_in retain];
					residency_.track(buf);
				} else {
					buf = upload_raw_buf(pl.data + off, bytes);
					if (buf == nil) {
						release_all();
						return -ENOMEM;
					}
					if (s == 0u && pl.layout == PlaneLayout::InputVec) {
						shared_in = buf;
						shared_off = off;
						shared_bytes = bytes;
					}
				}
				MetalWeight &dst = *outs[s];
				dst.bufs[p] = buf;
				dst.plane_dtypes[p] = pl.dtype;
				dst.plane_layouts[p] = pl.layout;
				dst.row_bytes[p] = pl.row_bytes;
				dst.plane_bytes[p] = bytes;
				dst.tile_r[p] = pl.tile_r;
				dst.tile_k[p] = pl.tile_k;
				dst.tile_row_phase[p] = phase;
				row_begin += rows[s];
			}
		}

		for (uint32_t s = 0u; s < n_slices; s++) {
			if (!quant_reg_.supports_weight(*outs[s])) {
				release_all();
				return -ENOTSUP;
			}
		}
		return 0;
	}

	int upload_matrix_split_rows(const TensorView &tv, uint32_t rows_a, uint32_t rows_b,
	                             MetalWeight &out_a, MetalWeight &out_b)
	{
		const uint32_t rows[2] = {rows_a, rows_b};
		MetalWeight *const outs[2] = {&out_a, &out_b};
		return upload_matrix_row_ranges(tv, rows, 2u, outs);
	}

	/* Splits a fused [d_model, q_dim + 2 * kv_dim] QKV projection (and its bias) into the separate q / k / v weights. */
	int upload_fused_qkv(const FullAttnWeightManifest &a, MetalLayerWeights &lw)
	{
		const uint32_t q_rows = cfg_.n_heads * lw.head_dim;
		const uint32_t kv_rows = lw.n_kv_heads * lw.head_dim;
		if (a.qkv->ndims < 2u ||
		    a.qkv->dims[1] != static_cast<uint64_t>(q_rows) + 2u * kv_rows)
			return -EINVAL;

		const uint32_t rows[3] = {q_rows, kv_rows, kv_rows};
		MetalWeight *const outs[3] = {&lw.attn_q, &lw.attn_k, &lw.attn_v};
		int rc = upload_matrix_row_ranges(*a.qkv, rows, 3u, outs);
		if (rc != 0 || !a.qkv_bias)
			return rc;

		std::vector<float> bias;
		rc = load_tensor_f32_from_store(active_store_, a.qkv_bias, upload_scratch_, bias);
		if (rc != 0)
			return rc;
		if (bias.size() != static_cast<size_t>(q_rows) + 2u * kv_rows)
			return -EINVAL;
		lw.attn_q_bias =
			upload_raw_buf(bias.data(), static_cast<size_t>(q_rows) * sizeof(float));
		lw.attn_k_bias = upload_raw_buf(bias.data() + q_rows,
		                                static_cast<size_t>(kv_rows) * sizeof(float));
		lw.attn_v_bias = upload_raw_buf(bias.data() + q_rows + kv_rows,
		                                static_cast<size_t>(kv_rows) * sizeof(float));
		return (lw.attn_q_bias && lw.attn_k_bias && lw.attn_v_bias) ? 0 : -ENOMEM;
	}

	int upload_encoder_norms(const LayerWeightManifest &m, MetalLayerWeights &lw)
	{
		struct Item {
			const TensorView *tv;
			id<MTLBuffer> *dst;
		};
		const Item items[] = {
			{m.attn_norm_bias, &lw.attn_norm_b},
			{m.ffn_norm_bias, &lw.ffn_norm_b},
			{m.attn_post_norm, &lw.attn_post_norm_w},
			{m.attn_post_norm_bias, &lw.attn_post_norm_b},
			{m.ffn_post_norm, &lw.ffn_post_norm_w},
			{m.ffn_post_norm_bias, &lw.ffn_post_norm_b},
		};
		for (const Item &it : items) {
			if (!it.tv)
				continue;
			int rc = upload_f32_tensor(it.tv, cfg_.d_model, *it.dst);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	int upload_expert_slice(const TensorView &tv,
				uint32_t exp_start,
				uint32_t exp_end,
				MetalExpertWeight &out)
	{
		free_expert_weight(out);
		if (tv.ndims < 3u || tv.dims[0] == 0u || tv.dims[1] == 0u ||
		    tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
		    tv.dims[1] > std::numeric_limits<uint32_t>::max() ||
		    tv.dims[2] > std::numeric_limits<uint32_t>::max())
			return -EINVAL;

		const uint32_t total_exps = static_cast<uint32_t>(tv.dims[2]);
		if (exp_start > exp_end || exp_end > total_exps)
			return -EINVAL;

		const uint32_t n_local = exp_end - exp_start;
		if (n_local == 0u) {
			const WeightBundle meta = weight_bundle_from_tensor_view(tv);
			int rc = quant_reg_.validate_bundle(meta, static_cast<uint32_t>(tv.dims[0]),
							    static_cast<uint32_t>(tv.dims[1]), true);
			if (rc != 0)
				return rc;
			out.format         = meta.format;
			out.type           = (meta.ggml_type != GgmlType::Unknown) ? meta.ggml_type : tv.type;
			out.n_planes       = meta.n_planes;
			out.bits           = meta.bits;
			out.group_size     = meta.group_size;
			out.format_flags   = meta.format_flags;
			out.format_meta[0] = meta.format_meta[0];
			out.format_meta[1] = meta.format_meta[1];
			out.K              = static_cast<uint32_t>(tv.dims[0]);
			out.R              = static_cast<uint32_t>(tv.dims[1]);
			out.n_experts      = 0u;
			for (uint32_t p = 0u; p < meta.n_planes && p < kMaxWeightPlanes; p++) {
				uint64_t derived_stride = meta.planes[p].expert_stride;
				size_t dummy_off = 0u, dummy_len = 0u;
				if (weight_plane_expert_slice_span(meta.planes[p], tv.dims[1], exp_start, 0u,
								   derived_stride, dummy_off, dummy_len) != 0) {
					free_expert_weight(out);
					return -EINVAL;
				}
				out.plane_dtypes[p]  = meta.planes[p].dtype;
				out.plane_layouts[p] = meta.planes[p].layout;
				out.row_bytes[p]     = meta.planes[p].row_bytes;
				out.tile_r[p]        = meta.planes[p].tile_r;
				out.tile_k[p]        = meta.planes[p].tile_k;
				out.expert_stride[p] = derived_stride;
			}
			if (!quant_reg_.supports_expert_weight(out)) {
				free_expert_weight(out);
				return -ENOTSUP;
			}
			return 0;
		}

		WeightBundle wb{};
		int rc = active_store_->materialize_bundle(tv, plane_scratch_, wb, nullptr);
		if (rc != 0)
			return rc;
		if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes)
			return -EINVAL;
		rc = quant_reg_.validate_bundle(wb, static_cast<uint32_t>(tv.dims[0]),
						static_cast<uint32_t>(tv.dims[1]), true);
		if (rc != 0)
			return rc;

		out.format         = wb.format;
		out.type           = (wb.ggml_type != GgmlType::Unknown) ? wb.ggml_type : tv.type;
		out.n_planes       = wb.n_planes;
		out.bits           = wb.bits;
		out.group_size     = wb.group_size;
		out.format_flags   = wb.format_flags;
		out.format_meta[0] = wb.format_meta[0];
		out.format_meta[1] = wb.format_meta[1];
		out.K              = static_cast<uint32_t>(tv.dims[0]);
		out.R              = static_cast<uint32_t>(tv.dims[1]);
		out.n_experts      = n_local;

		for (uint32_t p = 0u; p < wb.n_planes; p++) {
			const WeightPlane &pl = wb.planes[p];
			uint64_t exp_stride = 0u;
			size_t byte_off = 0u, slice_bytes = 0u;
			if (!pl.data ||
			    weight_plane_expert_slice_span(pl, tv.dims[1], exp_start, n_local,
							   exp_stride, byte_off, slice_bytes) != 0 ||
			    slice_bytes == 0u) {
				free_expert_weight(out);
				return -EINVAL;
			}
			id<MTLBuffer> buf = upload_raw_buf(pl.data + byte_off, slice_bytes);
			if (buf == nil) {
				free_expert_weight(out);
				return -ENOMEM;
			}
			out.bufs[p]          = buf;
			out.plane_dtypes[p]  = pl.dtype;
			out.plane_layouts[p] = pl.layout;
			out.row_bytes[p]     = pl.row_bytes;
			out.plane_bytes[p]   = slice_bytes;
			out.tile_r[p]        = pl.tile_r;
			out.tile_k[p]        = pl.tile_k;
			out.expert_stride[p] = exp_stride;
		}

		if (!quant_reg_.supports_expert_weight(out)) {
			free_expert_weight(out);
			return -ENOTSUP;
		}
		return 0;
	}

	int upload_f32_tensor(const TensorView *tv, size_t expected_elems, id<MTLBuffer> &out_buf)
	{
		std::vector<float> tmp;
		int rc = load_tensor_f32_from_store(active_store_, tv, upload_scratch_, tmp);
		if (rc != 0)
			return rc;
		if (expected_elems > 0u && tmp.size() != expected_elems)
			return -EINVAL;
		id<MTLBuffer> buf = upload_raw_buf(tmp.data(), tmp.size() * sizeof(float));
		if (buf == nil)
			return -ENOMEM;
		out_buf = buf;
		return 0;
	}

	int upload_expert_bias_slice(const TensorView *tv, uint32_t exp_start, uint32_t exp_end,
	                             uint32_t rows_per_exp, id<MTLBuffer> &out_buf)
	{
		if (!tv || exp_end <= exp_start || rows_per_exp == 0u)
			return 0;
		if (exp_end > cfg_.n_experts)
			return -EINVAL;
		std::vector<float> tmp;
		int rc = load_tensor_f32_from_store(active_store_, tv, upload_scratch_, tmp);
		if (rc != 0)
			return rc;
		const size_t expected = static_cast<size_t>(cfg_.n_experts) * rows_per_exp;
		if (tmp.size() != expected)
			return -EINVAL;
		const size_t n_local = exp_end - exp_start;
		const size_t off = static_cast<size_t>(exp_start) * rows_per_exp;
		const size_t count = n_local * rows_per_exp;
		id<MTLBuffer> buf = upload_raw_buf(tmp.data() + off, count * sizeof(float));
		if (buf == nil)
			return -ENOMEM;
		out_buf = buf;
		return 0;
	}

	void free_buf(id<MTLBuffer> &buf)
	{
		residency_.untrack(buf);
		cinder::release_buf(buf);
	}

	void free_weight(MetalWeight &w)
	{
		residency_.untrack_weight(w);
		w.release();
	}

	void free_expert_weight(MetalExpertWeight &w)
	{
		residency_.untrack_expert_weight(w);
		w.release();
	}

	void release_buf(id<MTLBuffer> &buf)
	{
		free_buf(buf);
	}

	void release_weight(MetalWeight &w)
	{
		free_weight(w);
	}

	void release_expert_weight(MetalExpertWeight &w)
	{
		free_expert_weight(w);
	}

	void release_mhc_weights(MetalMhcWeights &m)
	{
		release_buf(m.norm_w);
		release_weight(m.down_inject);
		release_weight(m.down);
		release_weight(m.up);
		release_weight(m.inject);
		m.low_rank = 0u;
		m.is_fused = false;
		m.valid    = false;
	}

	void release_glm5_hc(MetalGlm5Hc &h)
	{
		release_buf(h.fn);
		release_buf(h.base);
		h.valid = false;
	}

	void release_layer_weights(MetalLayerWeights &lw)
	{
		release_buf(lw.attn_norm_w);
		release_buf(lw.ffn_norm_w);
		release_mhc_weights(lw.hc_attn);
		release_mhc_weights(lw.hc_ffn);

		release_weight(lw.attn_q);
		release_weight(lw.attn_k);
		release_weight(lw.attn_v);
		release_weight(lw.attn_output);
		release_buf(lw.attn_q_bias);
		release_buf(lw.attn_k_bias);
		release_buf(lw.attn_v_bias);
		release_buf(lw.attn_output_bias);
		release_weight(lw.attn_qkv_full);
		release_buf(lw.attn_qkv_bias);
		lw.has_fused_qkv = false;
		lw.split_fused_qkv = false;
		release_buf(lw.attn_q_norm_w);
		release_buf(lw.attn_k_norm_w);
		release_buf(lw.attn_sinks);
		lw.has_output_gate = false;
		lw.use_rope = true;
		lw.use_weightless_qk_norm = false;
		lw.use_attn_temp = false;
		lw.n_kv_heads = 0u;
		lw.head_dim = 0u;
		lw.kv_source_layer = -1;
		lw.k_eq_v = false;
		lw.has_v_norm_weightless = false;

		release_weight(lw.idx_q);
		release_weight(lw.idx_k);
		release_buf(lw.idx_q_norm_w);
		release_buf(lw.idx_k_norm_w);
		lw.has_qsa = false;
		lw.qsa_kpool = 0u;

		release_weight(lw.attn_qkv);
		release_weight(lw.attn_gate);
		release_weight(lw.ssm_alpha);
		release_weight(lw.ssm_beta);
		release_weight(lw.ssm_out);
		release_buf(lw.ssm_dt_bias);
		release_buf(lw.ssm_a);
		release_buf(lw.ssm_conv1d_w);
		release_buf(lw.ssm_norm_w);
		release_weight(lw.ssm_in);
		release_buf(lw.ssm_in_bias);
		release_buf(lw.ssm_conv1d_bias);
		release_buf(lw.ssm_out_bias);
		release_buf(lw.ssm_d);
		release_weight(lw.moe_latent_down);
		release_weight(lw.moe_latent_up);
		release_buf(lw.moe_latent_down_bias);
		release_buf(lw.moe_latent_up_bias);
		lw.moe_non_gated = false;
		lw.shared_non_gated = false;
		lw.moe_latent_dim = 0u;

		release_weight(lw.ple_key);
		release_weight(lw.ple_value);
		release_buf(lw.ple_key_norm_w);
		release_buf(lw.ple_hidden_norm_w);
		release_buf(lw.ple_conv_norm_w);
		release_buf(lw.ple_conv1d_w);
		lw.has_ple = false;

		release_weight(lw.ffn_gate);
		release_weight(lw.ffn_up);
		release_weight(lw.ffn_down);
		release_buf(lw.attn_norm_b);
		release_buf(lw.ffn_norm_b);
		release_buf(lw.attn_post_norm_w);
		release_buf(lw.attn_post_norm_b);
		release_buf(lw.ffn_post_norm_w);
		release_buf(lw.ffn_post_norm_b);
		release_weight(lw.ffn_gate_up);
		release_buf(lw.ffn_gate_up_bias);
		release_buf(lw.ffn_gate_bias);
		release_buf(lw.ffn_up_bias);
		release_buf(lw.ffn_down_bias);
		lw.has_ffn_gate_up = false;

		release_weight(lw.ffn_gate_inp);
		release_expert_weight(lw.ffn_gate_exps);
		release_expert_weight(lw.ffn_up_exps);
		release_expert_weight(lw.ffn_gate_up_exps);
		release_expert_weight(lw.ffn_down_exps);

		release_buf(lw.ffn_gate_inp_shexp);
		release_weight(lw.ffn_gate_shexp);
		release_weight(lw.ffn_up_shexp);
		release_weight(lw.ffn_down_shexp);

		release_weight(lw.mla.q);
		release_weight(lw.mla.q_a);
		release_weight(lw.mla.q_b);
		release_weight(lw.mla.kv_a);
		release_buf(lw.mla.q_bias);
		release_buf(lw.mla.q_a_bias);
		release_buf(lw.mla.kv_a_bias);
		release_buf(lw.mla.q_a_norm_w);
		release_buf(lw.mla.kv_a_norm_w);
		release_buf(lw.mla.w_kvb);
		lw.mla.present    = false;
		lw.mla.has_q_lora = false;
		release_buf(lw.moe_router_bias);
		release_buf(lw.moe_gate_up_exps_bias);
		release_buf(lw.moe_gate_exps_bias);
		release_buf(lw.moe_up_exps_bias);
		release_buf(lw.moe_down_exps_bias);
		lw.moe_cached = false;
		lw.moe_cache_slots = 0u;
		release_buf(lw.moe_gate_f16);
		release_buf(lw.moe_up_f16);
		release_buf(lw.moe_router_scale);
		release_buf(lw.moe_per_expert_scale);
		release_buf(lw.ffn_pre_norm_2_w);
		release_buf(lw.ffn_post_norm_1_w);
		release_buf(lw.ffn_post_norm_2_w);
		release_weight(lw.gemma4_ple_inp_gate);
		release_weight(lw.gemma4_ple_proj);
		release_buf(lw.gemma4_ple_post_norm_w);
		lw.has_gemma4_ple = false;
		lw.layer_output_scale = 1.0f;
		release_buf(lw.altup_correct_coef);
		release_buf(lw.altup_predict_coef);
		release_buf(lw.altup_correct_scale);
		release_buf(lw.altup_router_norm_w);
		release_weight(lw.altup_router);
		lw.has_altup = false;
		release_weight(lw.laurel_l);
		release_weight(lw.laurel_r);
		release_buf(lw.laurel_post_norm_w);
		lw.has_laurel = false;
		lw.ffn_sparsity_std_mul = -std::numeric_limits<float>::infinity();

		release_glm5_hc(lw.glm5_hc_attn);
		release_glm5_hc(lw.glm5_hc_ffn);
		release_weight(lw.kda.f_a);
		release_weight(lw.kda.f_b);
		release_weight(lw.kda.g_a);
		release_weight(lw.kda.g_b);
		release_weight(lw.kda.b);
		release_buf(lw.kda.conv_w);
		release_buf(lw.kda.a_log);
		release_buf(lw.kda.dt_bias);
		release_buf(lw.kda.o_norm_w);
		lw.kda.present = false;
		release_weight(lw.dsa.wq_b);
		release_weight(lw.dsa.wk);
		release_weight(lw.dsa.weights_proj);
		release_weight(lw.dsa.pool_gate);
		release_buf(lw.dsa.k_norm_w);
		release_buf(lw.dsa.k_norm_b);
		release_buf(lw.dsa.ape);
		lw.dsa.present = false;
	}

	void release_layer_state(MetalLayerState &st)
	{
		release_buf(st.k_pool);
		release_buf(st.v_pool);
		release_buf(st.k_cache);
		release_buf(st.v_cache);
		release_buf(st.idx_k_raw);
		release_buf(st.idx_k_pool);
		release_buf(st.dsa_idx);
		release_buf(st.dsa_pool);
		release_buf(st.conv_state);
		release_buf(st.delta_s);
		release_buf(st.snap_conv_state);
		release_buf(st.snap_delta_s);
		release_buf(st.hist_conv);
		release_buf(st.hist_s);
		release_buf(st.ple_conv_state);
		release_buf(st.snap_ple_conv_state);
		release_buf(st.hist_ple_conv);
		st.k_pool_bytes = 0u;
		st.v_pool_bytes = 0u;
		st.kv_bytes = 0u;
		st.idx_k_raw_bytes = 0u;
		st.idx_k_pool_bytes = 0u;
		st.dsa_idx_bytes = 0u;
		st.dsa_pool_bytes = 0u;
		st.conv_bytes = 0u;
		st.s_bytes = 0u;
		st.ple_conv_bytes = 0u;
		st.ring_blocks = 0u;
		st.kv_cap_blocks = 0u;
		st.sliding_window = 0u;
		st.rope_local = false;
	}

	void zero_layer_state_slot(MetalLayerState &st, uint32_t slot_id)
	{
		zero_buf_slot(st.k_cache,        slot_id, st.kv_bytes);
		zero_buf_slot(st.v_cache,        slot_id, st.kv_bytes);
		zero_buf_slot(st.idx_k_raw,      slot_id, st.idx_k_raw_bytes);
		zero_buf_slot(st.idx_k_pool,     slot_id, st.idx_k_pool_bytes);
		zero_buf_slot(st.dsa_idx,        slot_id, st.dsa_idx_bytes);
		zero_buf_slot(st.dsa_pool,       slot_id, st.dsa_pool_bytes);
		zero_buf_slot(st.conv_state,     slot_id, st.conv_bytes);
		zero_buf_slot(st.delta_s,        slot_id, st.s_bytes);
		zero_buf_slot(st.ple_conv_state, slot_id, st.ple_conv_bytes);
		if (slot_id == 0u) {
			zero_buf_slot(st.snap_conv_state,     0u, st.conv_bytes);
			zero_buf_slot(st.snap_delta_s,        0u, st.s_bytes);
			zero_buf_slot(st.snap_ple_conv_state, 0u, st.ple_conv_bytes);
			st.hist_ssm_cursor = 0u;
			st.hist_ple_cursor = 0u;
		}
	}

	void reset_slot_locked(uint32_t slot_id)
	{
		if (slot_id < max_slots_) {
			if (slot_id < slot_mrope_delta_.size())
				slot_mrope_delta_[slot_id] = 0;
			for (auto &st : states_)
				zero_layer_state_slot(st, slot_id);
			if (slot_id < ple_token_history_slots_.size() && !ple_token_history_slots_[slot_id].empty()) {
				const int32_t fill_tok = (cfg_.ple_eos_token_id >= 0) ? cfg_.ple_eos_token_id : 0;
				std::fill(ple_token_history_slots_[slot_id].begin(),
					  ple_token_history_slots_[slot_id].end(), fill_tok);
			}
		}
		if (slot_id == 0u) {
			if (mtp_.loaded)
				zero_layer_state_slot(mtp_state_, 0u);
			h_nextn_first_t_    = 0u;
			h_nextn_tokens_     = 0u;
			last_hidden_tokens_ = 0u;
			mtp_h_tokens_       = 0u;
		}
	}

	int upload_rope_table(const std::vector<float> &tbl, id<MTLBuffer> &out)
	{
		release_buf(out);
		out = alloc_shared_buf(tbl.size() * sizeof(float));
		if (out == nil)
			return -ENOMEM;
		std::memcpy([out contents], tbl.data(), tbl.size() * sizeof(float));
		return 0;
	}

	void clear_weights()
	{
		release_buf(rope_inv_freq_buf_);
		release_buf(mrope_axis_lut_buf_);
		clear_pending_multimodal();
		slot_mrope_delta_.clear();
		release_buf(rope_inv_freq_local_buf_);
		release_buf(qsa_rope_inv_freq_buf_);
		rope_mscale_ = 1.0f;
		free_weight(token_embd_);
		free_weight(lm_head_);
		clear_head_screen_weights();
		free_buf(output_norm_w_);
		release_buf(output_norm_b_);
		release_buf(position_embd_buf_);
		release_buf(token_type_embd_buf_);
		release_buf(token_embd_norm_w_);
		release_buf(token_embd_norm_b_);
		position_embd_rows_ = 0u;
		token_type_rows_ = 0u;
		any_fused_qkv_ = false;
		any_fused_gate_up_ = false;
		release_mhc_weights(hc_head_);

		for (auto &lw : layers_)
			release_layer_weights(lw);
		layers_.clear();
		cached_store_ = nullptr;
		moe_cache_.reset();
		moe_cache_slots_req_ = 0u;
		moe_cache_vram_bytes_ = 0u;
		moe_wave_plan_.clear();
		moe_host_ids_.clear();
		moe_host_weights_.clear();
		moe_slice_scratch_.clear();
		moe_cpu_act_scratch_.clear();
		moe_bias_scratch_.clear();
		free_buf(moe_wave_tmp_buf_);
		moe_wave_tmp_cap_ = 0u;
		layer_start_        = 0u;
		layer_end_          = 0u;
		exp_start_          = 0u;
		exp_end_            = 0u;
		max_hc_low_rank_    = 0u;
		has_embed_          = false;
		has_head_           = false;
		has_any_full_       = false;
		has_any_linear_     = false;
		has_any_mamba2_ = false;
		has_any_shortconv_ = false;
		has_any_gate_       = false;
		has_any_moe_        = false;
		has_any_moe_gu_bias_ = false;
		has_any_moe_non_gated_ = false;
		has_any_shexp_      = false;
		has_any_qsa_        = false;
		has_any_ple_        = false;
		has_any_mla_        = false;
		has_any_kda_        = false;
		has_any_dsa_        = false;
		mla_flash_ok_       = false;
		release_buf(mla_inv_freq_buf_);
		experts_only_       = false;
		min_qsa_kpool_      = 0u;
		max_d_ff_           = 0u;
		max_d_ff_shared_    = 0u;
		mtp_h_tokens_       = 0u;
		h_nextn_tokens_     = 0u;
		h_nextn_first_t_    = 0u;
		last_hidden_tokens_ = 0u;
		split_pre_hidden_.clear();
		split_batched_      = false;
		release_buf(mtp_h_buf_);
		mtp_h_cap_          = 0u;

		release_buf(mtp_.enorm_w);
		release_buf(mtp_.hnorm_w);
		release_buf(mtp_.head_norm_w);
		release_weight(mtp_.eh_proj);
		release_mhc_weights(mtp_.hc_head);
		release_layer_weights(mtp_.layer);
		mtp_.loaded    = false;
		mtp_.enorm_dim = 0u;
		mtp_.hnorm_dim = 0u;

		clear_dflash2();
		clear_eagle3();
		clear_lora_adapters();
		ple_table_.clear();
		ple_table_shard_scratch_.clear();
		ple_table_scale_ = 1.0f;
		for (auto &w : gemma4_ple_model_proj_layers_)
			free_weight(w);
		gemma4_ple_model_proj_layers_.clear();
		release_buf(gemma4_ple_proj_norm_w_);
		gemma4_ple_tok_view_ = TensorView{};
		gemma4_ple_tok_bundle_ = WeightBundle{};
		gemma4_ple_emb_bundle_ = WeightBundle{};
		gemma4_ple_tok_scratch_.clear();
		gemma4_ple_emb_scratch_.clear();
		gemma4_ple_tok_ndims_ = 0u;
		gemma4_ple_cur_tokens_ = 0u;
		has_gemma4_ple_ = false;
		for (auto &w : altup_proj_)
			free_weight(w);
		altup_proj_.clear();
		for (auto &w : altup_unembd_proj_)
			free_weight(w);
		altup_unembd_proj_.clear();
		state_coord_.reset_all_metadata();
	}

	void clear_state()
	{
		for (auto &st : states_)
			release_layer_state(st);
		states_.clear();
		release_layer_state(mtp_state_);
		release_buf(block_table_buf_);
		release_buf(splitk_o_buf_);
		release_buf(splitk_ml_buf_);
		splitk_cap_items_      = 0u;
		mla_splitk_cap_hs_     = 0u;
		ple_token_history_slots_.clear();
		gemma4_ple_cur_tokens_ = 0u;
		max_seq_len_           = 0u;
		max_slots_             = 0u;
		rec_history_enabled_   = false;
		rec_history_max_slots_ = 0u;
		hist_alloc_slots_      = 0u;
		mtp_h_tokens_          = 0u;
		h_nextn_first_t_       = 0u;
		h_nextn_tokens_        = 0u;
		last_hidden_tokens_    = 0u;
	}

	void clear_token_scratch()
	{
		release_buf(token_ids_buf_);
		release_buf(token_type_ids_buf_);
		release_buf(hidden_buf_);
		release_buf(x_norm_buf_);
		release_buf(proj_buf_);
		release_buf(fused_qkv_buf_);
		release_buf(q_raw_buf_);
		release_buf(q_buf_);
		release_buf(gate_buf_);
		release_buf(k_buf_);
		release_buf(v_buf_);
		release_buf(attn_out_buf_);
		release_buf(lin_qkv_buf_);
		release_buf(lin_qkv_conv_buf_);
		release_buf(lin_z_buf_);
		release_buf(lin_a_buf_);
		release_buf(lin_b_buf_);
		release_buf(lin_y_buf_);
		release_buf(mamba_proj_buf_);
		release_buf(mamba_xbc_buf_);
		release_buf(mamba_y_buf_);
		release_buf(moe_lat_in_buf_);
		release_buf(moe_lat_out_buf_);
		release_buf(dn_q_norm_buf_);
		release_buf(dn_k_norm_buf_);
		release_buf(dn_w_buf_);
		release_buf(dn_u_buf_);
		release_buf(dn_g_cum_buf_);
		release_buf(dn_y_raw_buf_);
		release_buf(ffn_gate_buf_);
		release_buf(ffn_up_buf_);
		release_buf(fused_gate_up_buf_);
		release_buf(moe_logits_buf_);
		release_buf(moe_exp_ids_buf_);
		release_buf(moe_exp_weights_buf_);
		release_buf(moe_act_buf_);
		release_buf(moe_expert_offsets_buf_);
		release_buf(moe_tile_offsets_buf_);
		release_buf(moe_sorted_idx_buf_);
		release_buf(moe_tok_slot_buf_);
		release_buf(moe_tile_map_buf_);
		release_buf(moe_indirect_buf_);
		release_buf(moe_indirect_gu_buf_);
		release_buf(moe_sorted_x_buf_);
		release_buf(moe_sorted_weights_buf_);
		release_buf(moe_raw_gu_buf_);
		release_buf(moe_ones_buf_);
		moe_group_experts_cap_ = 0u;
		release_buf(shexp_gate_buf_);
		release_buf(shexp_up_buf_);
		release_buf(shexp_out_buf_);
		release_buf(mhc_xn_buf_);
		release_buf(mhc_di_buf_);
		release_buf(mhc_lo_buf_);
		release_buf(mhc_inject_buf_);
		release_buf(mhc_gate_buf_);
		release_buf(qsa_q_buf_);
		release_buf(qsa_k_buf_);
		release_buf(qsa_scores_buf_);
		release_buf(qsa_sel_blocks_buf_);
		release_buf(qsa_sel_counts_buf_);
		release_buf(glm5_inject_buf_);
		release_buf(kda_q_buf_);
		release_buf(kda_k_buf_);
		release_buf(kda_v_buf_);
		release_buf(kda_f_buf_);
		release_buf(kda_g_buf_);
		release_buf(kda_y_buf_);
		release_buf(kda_low_buf_);
		release_buf(kda_b_buf_);
		release_buf(kda_gc_buf_);
		release_buf(kda_w_buf_);
		release_buf(kda_u_buf_);
		release_buf(kda_qt_buf_);
		release_buf(kda_kh_buf_);
		release_buf(kda_aq_buf_);
		release_buf(kda_dend_buf_);
		release_buf(dsa_k_buf_);
		release_buf(dsa_g_buf_);
		release_buf(dsa_q_buf_);
		release_buf(dsa_w_buf_);
		release_buf(dsa_scores_buf_);
		release_buf(dsa_sel_buf_);
		release_buf(dsa_cnt_buf_);
		release_buf(ple_emb_buf_);
		release_buf(ple_key_buf_);
		release_buf(ple_val_buf_);
		release_buf(ple_gated_buf_);
		release_buf(ple_conv_out_buf_);
		release_buf(flash_splitk_o_buf_);
		release_buf(flash_splitk_ml_buf_);
		flash_splitk_cap_item_splits_ = 0u;
		flash_splitk_head_dim_ = 0u;
		release_buf(gemma4_ple_inp_buf_);
		release_buf(gemma4_ple_cur_buf_);
		release_buf(gemma4_ple_gate_buf_);
		release_buf(altup_pred_buf_);
		release_buf(altup_active_buf_);
		release_buf(altup_routed_buf_);
		release_buf(laurel_mid_buf_);
		release_buf(laurel_out_buf_);
		release_buf(ffn_parallel_buf_);
		release_buf(par_norm_buf_);
		gemma4_ple_cur_tokens_ = 0u;
		release_buf(mtp_e_buf_);
		release_buf(mtp_h_norm_buf_);
		release_buf(mtp_eh_buf_);
		release_buf(mtp_hidden_buf_);
		release_buf(mla_q_a_buf_);
		release_buf(mla_kv_raw_buf_);
		release_buf(mla_stage_buf_);
		release_buf(mla_qabs_buf_);
		release_buf(mla_olat_buf_);
		release_buf(mla_kvb_buf_);
		mla_kvb_cap_bytes_  = 0u;
		mla_absorb_cap_     = 0u;
		scratch_tokens_     = 0u;
		qsa_scores_max_blk_ = 0u;
		qsa_sel_max_blk_    = 0u;
		dsa_scores_max_blk_ = 0u;
	}

	void clear_scratch()
	{
		clear_token_scratch();
		clear_head_screen_scratch();
		free_buf(lora_tmp_buf_);
		lora_tmp_cap_bytes_ = 0u;
		free_buf(mtp_h_buf_);
		mtp_h_cap_    = 0u;
		mtp_h_tokens_ = 0u;
		free_buf(logits_buf_);
		logits_cap_ = 0u;
		free_buf(steer_staging_buf_);
		steer_staging_cap_ = 0u;
	}

	int ensure_mtp_h_buf(uint32_t n_tokens, bool preserve)
	{
		const size_t need_bytes = static_cast<size_t>(n_tokens) * cfg_.residual_dim() * sizeof(float);
		if (need_bytes <= mtp_h_cap_ && mtp_h_buf_ != nil)
			return 0;

		int rc = sync();
		if (rc != 0)
			return rc;

		const uint32_t cap = std::max<uint32_t>(128u, n_tokens);
		const size_t new_bytes = static_cast<size_t>(cap) * cfg_.residual_dim() * sizeof(float);
		id<MTLBuffer> new_buf = alloc_zero_buf(new_bytes);
		if (new_buf == nil)
			return -ENOMEM;

		if (preserve && mtp_h_buf_ != nil && mtp_h_tokens_ > 0u) {
			const size_t copy_bytes = std::min(
				static_cast<size_t>(mtp_h_tokens_) * cfg_.residual_dim() * sizeof(float),
				std::min(mtp_h_cap_, new_bytes));
			if (copy_bytes > 0u)
				std::memcpy([new_buf contents], [mtp_h_buf_ contents], copy_bytes);
		}
		release_buf(mtp_h_buf_);
		mtp_h_buf_ = new_buf;
		mtp_h_cap_ = new_bytes;
		return 0;
	}

	int alloc_layer_state(const MetalLayerWeights &lw,
			      MetalLayerState &st,
			      uint32_t max_seq_len,
			      uint32_t n_slots = 1u,
			      bool is_paged = true,
			      size_t k_pool_bytes = 0u,
			      size_t v_pool_bytes = 0u,
			      RecurrentStateFormat live_state_format = RecurrentStateFormat::Fp32)
	{
		const size_t ns = static_cast<size_t>(n_slots);
		if (layer_kind_has_kv(lw.kind)) {
			if (is_paged) {
				st.k_pool_bytes = k_pool_bytes;
				st.v_pool_bytes = v_pool_bytes;
				if (k_pool_bytes > 0u) {
					st.k_pool = alloc_zero_buf(k_pool_bytes);
					if (st.k_pool == nil)
						return -ENOMEM;
				}
				if (v_pool_bytes > 0u) {
					st.v_pool = alloc_zero_buf(v_pool_bytes);
					if (st.v_pool == nil)
						return -ENOMEM;
				}
			} else if (cfg_.uses_mla()) {
				/* Contiguous FP16 latent cache [pos][kv_row_elems] of the slot-0-only MTP block (no V). */
				const size_t kv_bytes = static_cast<size_t>(max_seq_len) * cfg_.mla.kv_row_elems() * sizeof(uint16_t);
				st.kv_bytes = kv_bytes;
				if (kv_bytes > 0u) {
					st.k_cache = alloc_zero_buf(ns * kv_bytes);
					if (st.k_cache == nil)
						return -ENOMEM;
				}
			} else {
				const size_t kv_bytes = static_cast<size_t>(max_seq_len) *
							cfg_.n_kv_heads * cfg_.head_dim * sizeof(uint16_t);
				st.kv_bytes = kv_bytes;
				if (kv_bytes > 0u) {
					st.k_cache = alloc_zero_buf(ns * kv_bytes);
					st.v_cache = alloc_zero_buf(ns * kv_bytes);
					if (st.k_cache == nil || st.v_cache == nil)
						return -ENOMEM;
				}
			}
			if (lw.has_qsa && cfg_.indexer_head_dim > 0u && lw.qsa_kpool > 0u) {
				const size_t raw_bytes = static_cast<size_t>(max_seq_len) *
							 cfg_.indexer_head_dim * sizeof(float);
				const size_t max_blocks = std::max<size_t>(1u, max_seq_len / lw.qsa_kpool);
				const size_t pool_bytes = max_blocks * cfg_.indexer_head_dim * sizeof(float);
				st.idx_k_raw_bytes  = raw_bytes;
				st.idx_k_pool_bytes = pool_bytes;
				st.idx_k_raw  = alloc_zero_buf(ns * raw_bytes);
				st.idx_k_pool = alloc_zero_buf(ns * pool_bytes);
				if (st.idx_k_raw == nil || st.idx_k_pool == nil)
					return -ENOMEM;
			}
			if (lw.dsa.present) {
				const DsaIndexerParams &dp = cfg_.glm5.dsa;
				const size_t idx_bytes  = static_cast<size_t>(max_seq_len) * 2u * dp.head_dim * sizeof(float);
				const size_t pool_bytes = (static_cast<size_t>(max_seq_len) / dp.kpool + 1u) * dp.head_dim * sizeof(float);
				st.dsa_idx_bytes  = idx_bytes;
				st.dsa_pool_bytes = pool_bytes;
				st.dsa_idx  = alloc_zero_buf(ns * idx_bytes);
				st.dsa_pool = alloc_zero_buf(ns * pool_bytes);
				if (st.dsa_idx == nil || st.dsa_pool == nil)
					return -ENOMEM;
			}
		} else if (!layer_kind_is_ffn_only(lw.kind)) {
			const bool kda = (lw.kind == LayerKind::KdaLinearAttention);
			const bool shortconv = (lw.kind == LayerKind::ShortConv);
			const size_t conv_hist =
				shortconv
					? ((cfg_.shortconv_l_cache > 1u)
			                           ? static_cast<size_t>(cfg_.shortconv_l_cache -
			                                                 1u)
			                           : 0u)
					: ((cfg_.ssm_conv_kernel > 1u)
			                           ? static_cast<size_t>(cfg_.ssm_conv_kernel - 1u)
			                           : 0u);
			const size_t conv_bytes =
				kda ? cfg_.glm5.kda.conv_state_elems() * sizeof(float)
				    : (shortconv ? static_cast<size_t>(cfg_.d_model) * conv_hist *
			                                   sizeof(float)
			                         : static_cast<size_t>(cfg_.ssm_qkv_dim) *
			                                   conv_hist * sizeof(float));
			const size_t s_elems =
				kda ? cfg_.glm5.kda.delta_state_elems()
				    : (shortconv ? 0u
			                         : static_cast<size_t>(cfg_.ssm_val_heads) *
			                                   cfg_.ssm_key_dim * cfg_.ssm_val_dim);
			const size_t s_bytes = recurrent_state_bytes(live_state_format, s_elems);
			st.conv_bytes = conv_bytes;
			st.s_bytes    = s_bytes;
			if (conv_bytes > 0u) {
				st.conv_state      = alloc_zero_buf(ns * conv_bytes);
				st.snap_conv_state = alloc_zero_buf(conv_bytes);
				if (st.conv_state == nil || st.snap_conv_state == nil)
					return -ENOMEM;
			}
			if (s_bytes > 0u) {
				st.delta_s      = alloc_zero_buf(ns * s_bytes);
				st.snap_delta_s = alloc_zero_buf(s_bytes);
				if (st.delta_s == nil || st.snap_delta_s == nil)
					return -ENOMEM;
			}
		}

		if (lw.has_ple && cfg_.ple_conv_kernel > 1u) {
			const size_t dil      = std::max<uint32_t>(1u, cfg_.ple_ngram_size);
			const size_t hist_len = static_cast<size_t>(cfg_.ple_conv_kernel - 1u) * dil;
			const size_t channels = static_cast<size_t>(lw.ple_conv_streams) * cfg_.d_model;
			const size_t pbytes   = channels * hist_len * sizeof(float);
			st.ple_conv_bytes = pbytes;
			if (pbytes > 0u) {
				st.ple_conv_state      = alloc_zero_buf(ns * pbytes);
				st.snap_ple_conv_state = alloc_zero_buf(pbytes);
				if (st.ple_conv_state == nil || st.snap_ple_conv_state == nil)
					return -ENOMEM;
			}
		}

		return 0;
	}

	/* Grouped MoE prefill scratch is only needed while a matrix-core path can be selected. */
	bool moe_group_scratch_wanted() const
	{
		return (has_any_moe_ || cfg_.is_moe()) && cfg_.n_experts > 0u &&
		       cfg_.n_experts_used > 0u && active_matmul_path() != MatmulPath::Scalar;
	}

	bool custom_moe_scratch_wanted() const
	{
		if (!(has_any_moe_ || cfg_.is_moe()) || cfg_.n_experts == 0u ||
		    cfg_.n_experts_used == 0u)
			return false;
		return cfg_.ffn_act == FfnActivation::GptOssSwiGlu ||
		       cfg_.moe_ffn_act == FfnActivation::GeGluTanh ||
		       cfg_.moe_gate_up_interleaved || cfg_.moe_scale_input ||
		       (!cfg_.uses_mla() && cfg_.swiglu_limit > 0.0f) || has_any_moe_gu_bias_ ||
		       has_any_moe_non_gated_;
	}

	bool mamba_scratch_wanted() const
	{
		return !experts_only_ && (has_any_mamba2_ || has_any_shortconv_);
	}

	bool moe_latent_scratch_wanted() const
	{
		return (has_any_moe_ || cfg_.is_moe()) && cfg_.moe_latent_size > 0u;
	}

	/* Widest per-row expert input: d_model, or the latent width when a latent bottleneck feeds the experts. */
	size_t moe_expert_in_max() const
	{
		return std::max<size_t>(cfg_.d_model, cfg_.moe_latent_size);
	}

	/* Chunked DeltaNet prefill scratch is only needed while a matrix-core path can be selected. */
	bool dn_chunk_scratch_wanted() const
	{
		return !experts_only_ && active_matmul_path() != MatmulPath::Scalar && has_any_linear_ &&
		       cfg_.ssm_val_heads > 0u &&
		       deltanet_chunk_dims_eligible(cfg_.ssm_key_dim, cfg_.ssm_val_dim);
	}

	/* ------------------------------------------------------------------ */
	/* DeepSeek-family MLA: pipelines, geometry limits, RoPE table, scratch */
	/* ------------------------------------------------------------------ */

	static const std::vector<PsoSpec> &mla_pso_table()
	{
		static const std::vector<PsoSpec> kTable = {
			{"mla_rope_interleaved",  &MetalBackend::pso_mla_rope_},
			{"mla_kv_commit",         &MetalBackend::pso_mla_commit_},
			{"mla_absorb_q_proj",     &MetalBackend::pso_mla_absorb_q_},
			{"mla_absorb_o_proj",     &MetalBackend::pso_mla_absorb_o_},
			{"mla_decode_splitk_p1",  &MetalBackend::pso_mla_decode_p1_},
			{"mla_decode_splitk_p2",  &MetalBackend::pso_mla_decode_p2_},
			{"mla_decompress_kv",     &MetalBackend::pso_mla_decompress_},
			{"mla_prefill_flash",     &MetalBackend::pso_mla_flash_},
			{"moe_router_noaux_tc",   &MetalBackend::pso_mla_router_},
			{"swiglu_limit",          &MetalBackend::pso_swiglu_limit_},
			{"mla_moe_gate_up_limit", &MetalBackend::pso_mla_moe_limit_},
		};
		return kTable;
	}

	/* The MLA pipelines are only compiled for checkpoints that need them. */
	int ensure_mla_pipelines()
	{
		for (const auto &spec : mla_pso_table()) {
			if (this->*(spec.slot) != nil)
				continue;
			this->*(spec.slot) = make_pso(spec.name);
			if (this->*(spec.slot) == nil) {
				release_mla_pipelines();
				return -EINVAL;
			}
		}
		return 0;
	}

	void release_mla_pipelines()
	{
		for (const auto &spec : mla_pso_table())
			release_pso(this->*(spec.slot));
	}

	/*
	 * Lazily compiles moe_router_noaux_tc when a non-MLA model (e.g. MiniMax-M2) uses the
	 * sigmoid + score-correction bias router, without compiling the rest of the MLA pipelines.
	 */
	int ensure_noaux_router_pipeline()
	{
		if (cfg_.is_moe() && cfg_.n_experts_used > 32u) {
			std::fprintf(
				stderr,
				"MetalBackend: unsupported noaux_tc router (%u experts, top-%u)\n",
				cfg_.n_experts, cfg_.n_experts_used);
			return -ENOTSUP;
		}
		if (pso_mla_router_ == nil) {
			pso_mla_router_ = make_pso("moe_router_noaux_tc");
			if (pso_mla_router_ == nil)
				return -EINVAL;
		}
		const size_t max_tg_mem = static_cast<size_t>([device_ maxThreadgroupMemoryLength]);
		const size_t groups = std::max<size_t>(1u, cfg_.n_group);
		const size_t tg_dyn = align16(
			(2u * static_cast<size_t>(cfg_.n_experts) + 2u * groups) * sizeof(float));
		const size_t tg_total =
			tg_dyn +
			static_cast<size_t>([pso_mla_router_ staticThreadgroupMemoryLength]);
		if (tg_total > max_tg_mem ||
		    [pso_mla_router_ maxTotalThreadsPerThreadgroup] < 128u) {
			std::fprintf(stderr,
			             "MetalBackend: moe_router_noaux_tc requires %zu B threadgroup "
			             "memory for %u experts (device max %zu B)\n",
			             tg_total, cfg_.n_experts, max_tg_mem);
			return -ENOTSUP;
		}
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* GLM-5.3 (Glm5Next): pipelines and geometry limits                   */
	/* ------------------------------------------------------------------ */

	static const std::vector<PsoSpec> &glm5_pso_table()
	{
		static const std::vector<PsoSpec> kTable = {
			{"glm5_mhc_pre",                &MetalBackend::pso_glm5_mhc_pre_},
			{"glm5_mhc_post",               &MetalBackend::pso_glm5_mhc_post_},
			{"kda_gate_prep",               &MetalBackend::pso_kda_gate_},
			{"kda_conv_silu",               &MetalBackend::pso_kda_conv_},
			{"kda_conv_silu_batched",       &MetalBackend::pso_kda_conv_batched_},
			{"kda_l2norm_qk",               &MetalBackend::pso_kda_l2norm_},
			{"kda_output_gate",             &MetalBackend::pso_kda_out_gate_},
			{"kda_decode_step",             &MetalBackend::pso_kda_step_},
			{"kda_chunk_wy_prep",           &MetalBackend::pso_kda_chunk_prep_},
			{"kda_chunk_wy_state_out",      &MetalBackend::pso_kda_chunk_out_},
			{"dsa_idx_prep",                &MetalBackend::pso_dsa_idx_prep_},
			{"dsa_pool_blocks",             &MetalBackend::pso_dsa_pool_},
			{"dsa_select_blocks",           &MetalBackend::pso_dsa_select_},
			{"mla_decode_sparse_splitk_p1", &MetalBackend::pso_dsa_sparse_p1_},
		};
		return kTable;
	}

	/* The GLM-5.3 pipelines are only compiled for checkpoints that need them. */
	int ensure_glm5_pipelines()
	{
		for (const auto &spec : glm5_pso_table()) {
			if (this->*(spec.slot) != nil)
				continue;
			this->*(spec.slot) = make_pso(spec.name);
			if (this->*(spec.slot) == nil) {
				release_glm5_pipelines();
				return -EINVAL;
			}
		}
		return 0;
	}

	void release_glm5_pipelines()
	{
		for (const auto &spec : glm5_pso_table())
			release_pso(this->*(spec.slot));
	}

	/*
	 * GLM-5.3 setup for a load_model(): the compiled pipelines and the geometry limits of their register tiles. Runs after
	 * prepare_mla_backend(), whose MLA pipelines, router and clamped-SwiGLU kernels the DSA layers and the MoE share.
	 */
	int prepare_glm5_backend()
	{
		const Glm5Params &g = cfg_.glm5;
		const size_t max_tg_mem = static_cast<size_t>([device_ maxThreadgroupMemoryLength]);
		if (cfg_.hc_mult > 16u || (has_any_kda_ && g.kda.head_dim > 256u) || (has_any_dsa_ && g.dsa.head_dim > 512u)) {
			std::fprintf(stderr,
				     "MetalBackend: unsupported GLM-5.3 geometry (hc_mult=%u, KDA head_dim=%u, indexer head_dim=%u)\n",
				     cfg_.hc_mult, g.kda.head_dim, g.dsa.head_dim);
			return -ENOTSUP;
		}
		int rc = ensure_glm5_pipelines();
		if (rc != 0)
			return rc;

		/* The widest threadgroup each kernel is dispatched with; the sparse decode also stages 4 latent rows. */
		struct Need {
			id<MTLComputePipelineState> pso;
			uint32_t                    threads;
			const char                 *name;
		};
		const Need needs[] = {
			{pso_glm5_mhc_pre_,   256u, "glm5_mhc_pre"},
			{pso_kda_l2norm_,     128u, "kda_l2norm_qk"},
			{pso_kda_out_gate_,   128u, "kda_output_gate"},
			{pso_kda_step_,       128u, "kda_decode_step"},
			{pso_kda_chunk_prep_, 128u, "kda_chunk_wy_prep"},
			{pso_kda_chunk_out_,  128u, "kda_chunk_wy_state_out"},
			{pso_dsa_idx_prep_,   128u, "dsa_idx_prep"},
			{pso_dsa_pool_,       128u, "dsa_pool_blocks"},
			{pso_dsa_select_,     256u, "dsa_select_blocks"},
			{pso_dsa_sparse_p1_,  128u, "mla_decode_sparse_splitk_p1"},
		};
		for (const Need &n : needs) {
			if (static_cast<uint32_t>([n.pso maxTotalThreadsPerThreadgroup]) < n.threads) {
				std::fprintf(stderr, "MetalBackend: GLM-5.3 kernel '%s' cannot run %u-thread groups on this device\n",
					     n.name, n.threads);
				return -ENOTSUP;
			}
		}
		const size_t sparse_tg = align16(4u * static_cast<size_t>(cfg_.mla.kv_lora_rank) * sizeof(float)) +
					 static_cast<size_t>([pso_dsa_sparse_p1_ staticThreadgroupMemoryLength]);
		if (sparse_tg > max_tg_mem) {
			std::fprintf(stderr,
				     "MetalBackend: the sparse MLA decode needs %zu B threadgroup memory (device offers %zu B): kv_lora_rank=%u\n",
				     sparse_tg, max_tg_mem, cfg_.mla.kv_lora_rank);
			return -ENOTSUP;
		}
		return 0;
	}

	/*
	 * MLA setup for a load_model(): geometry limits of the kernels' register tiles, the lazily
	 * compiled pipelines, whether the FlashAttention prefill tiles fit this device, and the
	 * RoPE inverse-frequency table (YaRN included).
	 */
	int prepare_mla_backend()
	{
		const MlaParams &mp = cfg_.mla;
		const uint32_t rope = mp.rope_dim();
		const uint32_t dq   = mp.qk_head_dim();
		const uint32_t dv   = mp.v_head_dim;
		const size_t max_tg_mem = static_cast<size_t>([device_ maxThreadgroupMemoryLength]);

		/* 16 latent values and 4 rope values per lane bound the decode kernels' registers. */
		if (cfg_.n_heads == 0u || mp.kv_lora_rank == 0u || mp.kv_lora_rank > 512u || rope > 128u ||
		    (rope & 1u) != 0u || mp.qk_nope_head_dim == 0u || dv == 0u) {
			std::fprintf(stderr,
				     "MetalBackend: unsupported MLA geometry (kv_lora_rank=%u, qk_nope=%u, rope=%u, v_head=%u)\n",
				     mp.kv_lora_rank, mp.qk_nope_head_dim, rope, dv);
			return -ENOTSUP;
		}
		if (cfg_.is_moe() && cfg_.n_experts_used > 32u) {
			std::fprintf(stderr, "MetalBackend: unsupported MLA router (%u experts, top-%u)\n",
				     cfg_.n_experts, cfg_.n_experts_used);
			return -ENOTSUP;
		}

		int rc = ensure_mla_pipelines();
		if (rc != 0)
			return rc;

		/*
		 * Kernels that stage rows in threadgroup memory: the dynamic length the encoders request plus
		 * the pipeline's own static allocation must fit what the device grants a threadgroup.
		 */
		auto tg_fits = [&](id<MTLComputePipelineState> pso, size_t dynamic_bytes) -> bool {
			return align16(dynamic_bytes) + static_cast<size_t>([pso staticThreadgroupMemoryLength]) <= max_tg_mem;
		};
		const size_t kvl_bytes = static_cast<size_t>(mp.kv_lora_rank) * sizeof(float);
		bool tg_ok = tg_fits(pso_mla_absorb_q_, static_cast<size_t>(mp.qk_nope_head_dim) * sizeof(float)) &&
			     tg_fits(pso_mla_decode_p1_, 4u * kvl_bytes) && tg_fits(pso_mla_absorb_o_, kvl_bytes);
		if (cfg_.is_moe()) {
			const size_t groups = std::max<size_t>(1u, cfg_.n_group);
			tg_ok = tg_ok && tg_fits(pso_mla_router_,
						 (2u * static_cast<size_t>(cfg_.n_experts) + 2u * groups) * sizeof(float));
		}
		if (!tg_ok) {
			std::fprintf(stderr,
				     "MetalBackend: MLA kernels need more threadgroup memory than the device offers (%zu B): "
				     "qk_nope=%u, kv_lora_rank=%u, %u experts\n",
				     max_tg_mem, mp.qk_nope_head_dim, mp.kv_lora_rank, cfg_.n_experts);
			return -ENOTSUP;
		}
		for (const auto &spec : mla_pso_table()) {
			const bool flash_tile = (this->*(spec.slot) == pso_mla_flash_) ||
						(this->*(spec.slot) == pso_mla_decompress_);
			if (!flash_tile && [this->*(spec.slot) maxTotalThreadsPerThreadgroup] < 128u) {
				std::fprintf(stderr, "MetalBackend: MLA kernel '%s' cannot run 128-thread groups on this device\n",
					     spec.name);
				return -ENOTSUP;
			}
		}
		mla_flash_ok_ = dq <= 256u && dv <= 256u &&
				mla_flash_tg_bytes(dq, dv) + static_cast<size_t>([pso_mla_flash_ staticThreadgroupMemoryLength]) <= max_tg_mem &&
				[pso_mla_flash_ maxTotalThreadsPerThreadgroup] >= 128u &&
				[pso_mla_decompress_ maxTotalThreadsPerThreadgroup] >= 128u;

		release_buf(mla_inv_freq_buf_);
		if (rope >= 2u) {
			std::vector<float> inv;
			mla_rope_inv_freq(mp, cfg_.rope_theta, inv);
			mla_inv_freq_buf_ = upload_raw_buf(inv.data(), inv.size() * sizeof(float));
			if (mla_inv_freq_buf_ == nil)
				return -ENOMEM;
		}
		return 0;
	}

	/* Decompressing the prefix is worth its K / V scratch on the matrix-core paths for multi-token single-sequence calls. */
	bool mla_wants_decompress(const SlotBatchSpec &spec) const
	{
		return mla_flash_ok_ && matmul_path_ != MatmulPath::Scalar && !spec.is_batched() &&
		       spec.n_tokens >= kMlaDecompressMinTokens;
	}

	size_t mla_kvb_bytes(const SlotBatchSpec &spec) const
	{
		const size_t cols = static_cast<size_t>(cfg_.n_heads) * (cfg_.mla.qk_nope_head_dim + cfg_.mla.v_head_dim);
		return (static_cast<size_t>(spec.pos) + spec.n_tokens) * cols * sizeof(uint16_t);
	}

	bool mla_use_decompress(const SlotBatchSpec &spec) const
	{
		return mla_wants_decompress(spec) && mla_kvb_buf_ != nil && mla_kvb_bytes(spec) <= mla_kvb_cap_bytes_;
	}

	/*
	 * Grows the decompressed K / V scratch for a call that will use it (outside any encoder: growing
	 * drains in-flight work). A call that does not fit the budget, or whose allocation fails, simply
	 * runs the absorbed kernels, which need no scratch beyond the fixed chunk buffers.
	 */
	int ensure_mla_kvb(const SlotBatchSpec &spec)
	{
		if (!cfg_.uses_mla() || !mla_wants_decompress(spec))
			return 0;
		/* A DSA layer decompresses the prefix only while it attends every key. */
		if (cfg_.is_glm5() && !dsa_call_dense(spec))
			return 0;
		const size_t need = mla_kvb_bytes(spec);
		if (need == 0u || need > kMlaKvbBudgetBytes || need > static_cast<size_t>([device_ maxBufferLength]))
			return 0;
		if (mla_kvb_buf_ != nil && need <= mla_kvb_cap_bytes_)
			return 0;

		int rc = sync();
		if (rc != 0)
			return rc;
		const size_t grown = std::min(kMlaKvbBudgetBytes, std::max(need, 2u * mla_kvb_cap_bytes_));
		@autoreleasepool {
			release_buf(mla_kvb_buf_);
			mla_kvb_cap_bytes_ = 0u;
			mla_kvb_buf_ = alloc_shared_buf(grown);
			if (mla_kvb_buf_ != nil) {
				mla_kvb_cap_bytes_ = grown;
			} else {
				mla_kvb_buf_ = alloc_shared_buf(need);
				if (mla_kvb_buf_ != nil)
					mla_kvb_cap_bytes_ = need;
			}
		}
		return 0;
	}

	uint32_t flash_splitk_head_dim() const
	{
		uint32_t best = 0u;
		for (const auto &lw : layers_) {
			if (lw.head_dim == 64u || lw.head_dim == 128u || lw.head_dim == 256u)
				best = std::max(best, lw.head_dim);
		}
		if (mtp_.loaded && (mtp_.layer.head_dim == 64u || mtp_.layer.head_dim == 128u ||
		                    mtp_.layer.head_dim == 256u))
			best = std::max(best, mtp_.layer.head_dim);
		return best;
	}

	uint32_t flash_splitk_wanted_item_splits(uint32_t cap) const
	{
		if (!has_metal4_flash_attn_ || experts_only_ || cfg_.uses_mla() ||
		    cap < kFlashAttnMinTokens || cfg_.n_heads == 0u)
			return 0u;
		const uint32_t fsk_hd = flash_splitk_head_dim();
		if (fsk_hd == 0u)
			return 0u;
		auto slots_for = [&](uint32_t n) -> uint32_t {
			const uint64_t q_tiles = (static_cast<uint64_t>(n) + 31ull) / 32ull;
			const uint64_t base_wg = static_cast<uint64_t>(cfg_.n_heads) * q_tiles;
			if (base_wg >= kMetalTargetWg)
				return 0u;
			const uint32_t want =
				static_cast<uint32_t>((kMetalTargetWg + base_wg - 1ull) / base_wg);
			const uint32_t cap_splits = flash_splitk_max_splits_for_bytes(
				kMaxFlashSplitKBytes, n, cfg_.n_heads, fsk_hd, kMaxSplitK);
			const uint32_t splits = std::min(want, cap_splits);
			if (splits < 2u)
				return 0u;
			uint64_t prod = 0u;
			if (__builtin_mul_overflow(static_cast<uint64_t>(n),
			                           static_cast<uint64_t>(splits), &prod) ||
			    prod > std::numeric_limits<uint32_t>::max())
				return 0u;
			return static_cast<uint32_t>(prod);
		};
		/* Budget for both full chunks of `cap` and smaller partial tail chunks (e.g. 32..128 tokens). */
		uint32_t need = slots_for(cap);
		for (uint32_t probe : {32u, 64u, 128u}) {
			if (probe < cap)
				need = std::max(need, slots_for(probe));
		}
		return need;
	}

	int ensure_scratch(uint32_t n_tokens)
	{
		const uint32_t cap_preview = std::max<uint32_t>(128u, n_tokens);
		const uint32_t need_fsk = flash_splitk_wanted_item_splits(cap_preview);
		const uint32_t need_fsk_hd = (need_fsk > 0u) ? flash_splitk_head_dim() : 0u;
		const size_t qsa_kpool = (min_qsa_kpool_ > 0u) ? min_qsa_kpool_ : cfg_.indexer_kpool;
		const size_t need_qsa_blk = (has_any_qsa_ && qsa_kpool > 0u)
					    ? std::max<size_t>(1u, std::max<size_t>(max_seq_len_, cfg_.max_seq_len) / qsa_kpool)
					    : 0u;
		const size_t need_qsa_sel = (has_any_qsa_ && qsa_kpool > 0u)
					    ? std::max<size_t>(1u, cfg_.indexer_top_k / qsa_kpool)
					    : 0u;
		const size_t need_dsa_blk = has_any_dsa_
					    ? std::max<size_t>(1u, std::max<size_t>(max_seq_len_, cfg_.max_seq_len) / cfg_.glm5.dsa.kpool + 1u)
					    : 0u;
		if (n_tokens <= scratch_tokens_ && x_norm_buf_ != nil &&
		    qsa_scores_max_blk_ >= need_qsa_blk && qsa_sel_max_blk_ >= need_qsa_sel &&
		    dsa_scores_max_blk_ >= need_dsa_blk &&
		    (!moe_group_scratch_wanted() || moe_indirect_buf_ != nil) &&
		    (!custom_moe_scratch_wanted() ||
		     (moe_raw_gu_buf_ != nil && moe_sorted_x_buf_ != nil && moe_ones_buf_ != nil &&
		      moe_indirect_gu_buf_ != nil &&
		      (!cfg_.moe_scale_input || moe_sorted_weights_buf_ != nil))) &&
		    (!dn_chunk_scratch_wanted() || dn_q_norm_buf_ != nil) &&
		    (!mamba_scratch_wanted() || mamba_proj_buf_ != nil) &&
		    (!moe_latent_scratch_wanted() || moe_lat_in_buf_ != nil) &&
		    (!has_gemma4_ple_ || experts_only_ || gemma4_ple_cur_buf_ != nil) &&
		    (!cfg_.has_altup() || experts_only_ || altup_pred_buf_ != nil) &&
		    (!cfg_.moe_parallel_dense || experts_only_ || ffn_parallel_buf_ != nil) &&
		    (need_fsk == 0u || (flash_splitk_cap_item_splits_ >= need_fsk &&
		                        flash_splitk_head_dim_ >= need_fsk_hd)) &&
		    (!cfg_.parallel_attn_ffn || (experts_only_ && !mtp_.loaded) ||
		     par_norm_buf_ != nil)) {
			if (!active_lora_by_key_.empty())
				return ensure_lora_tmp_buf(n_tokens);
			return 0;
		}

		int rc = sync();
		if (rc != 0)
			return rc;

		const uint32_t cap     = std::max<uint32_t>(128u, n_tokens);
		const size_t d         = cfg_.d_model;
		const size_t res_d     = cfg_.residual_dim();
		const size_t d_ff = std::max<size_t>(max_d_ff_, cfg_.max_d_ff());
		const size_t d_ff_sh   = (max_d_ff_shared_ > 0u) ? max_d_ff_shared_ : cfg_.d_ff_shared;
		const size_t max_hd = cfg_.max_head_dim();
		const size_t max_nkvh = cfg_.max_n_kv_heads();
		const size_t q_dim = static_cast<size_t>(cfg_.n_heads) * max_hd;
		const size_t attn_out_dim = cfg_.uses_mla()
						    ? std::max<size_t>(q_dim, static_cast<size_t>(cfg_.n_heads) * cfg_.mla.v_head_dim)
						    : q_dim;
		const size_t kv_dim = max_nkvh * max_hd;
		const bool need_trunk  = (!experts_only_ || mtp_.loaded);

		@autoreleasepool {
			clear_token_scratch();

			token_ids_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * sizeof(int32_t));
			if (token_type_embd_buf_ != nil) {
				token_type_ids_buf_ = alloc_shared_buf(static_cast<size_t>(cap) *
				                                       sizeof(int32_t));
				if (!token_type_ids_buf_)
					goto oom;
			}
			hidden_buf_    = alloc_shared_buf(static_cast<size_t>(cap) * res_d * sizeof(float));
			x_norm_buf_    = alloc_shared_buf(static_cast<size_t>(cap) * d * sizeof(float));
			proj_buf_      = alloc_shared_buf(static_cast<size_t>(cap) * d * sizeof(float));
			if (!token_ids_buf_ || !hidden_buf_ || !x_norm_buf_ || !proj_buf_)
				goto oom;

			if (need_trunk && d_ff > 0u && (!layers_.empty() || mtp_.loaded)) {
				ffn_gate_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * d_ff * sizeof(float));
				ffn_up_buf_   = alloc_shared_buf(static_cast<size_t>(cap) * d_ff * sizeof(float));
				if (!ffn_gate_buf_ || !ffn_up_buf_)
					goto oom;
				if (any_fused_gate_up_) {
					fused_gate_up_buf_ =
						alloc_shared_buf(static_cast<size_t>(cap) * 2u *
					                         d_ff * sizeof(float));
					if (!fused_gate_up_buf_)
						goto oom;
				}
			}

			if (has_any_moe_ || cfg_.is_moe()) {
				const size_t n_exp    = std::max<size_t>(1u, cfg_.n_experts);
				const size_t top_k    = std::max<size_t>(1u, cfg_.n_experts_used);
				const size_t d_ff_exp = std::max<size_t>(1u, cfg_.d_ff_expert);
				moe_logits_buf_      = alloc_shared_buf(static_cast<size_t>(cap) * n_exp * sizeof(float));
				moe_exp_ids_buf_     = alloc_shared_buf(static_cast<size_t>(cap) * top_k * sizeof(int32_t));
				moe_exp_weights_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * top_k * sizeof(float));
				moe_act_buf_         = alloc_shared_buf(static_cast<size_t>(cap) * top_k * d_ff_exp * sizeof(float));
				if (!moe_logits_buf_ || !moe_exp_ids_buf_ || !moe_exp_weights_buf_ || !moe_act_buf_)
					goto oom;

				if (has_any_shexp_ && d_ff_sh > 0u) {
					shexp_gate_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * d_ff_sh * sizeof(float));
					shexp_up_buf_   = alloc_shared_buf(static_cast<size_t>(cap) * d_ff_sh * sizeof(float));
					shexp_out_buf_  = alloc_shared_buf(static_cast<size_t>(cap) * d * sizeof(float));
					if (!shexp_gate_buf_ || !shexp_up_buf_ || !shexp_out_buf_)
						goto oom;
				}

				if (moe_group_scratch_wanted()) {
					const size_t cap_exp = std::min<size_t>(n_exp, METAL_MOE_GROUP_MAX_LOCAL_EXPERTS);
					const size_t rows    = static_cast<size_t>(cap) * top_k;
					const size_t tiles   = std::max<size_t>(
						1u, moe_max_group_tiles(cap, static_cast<uint32_t>(top_k),
									static_cast<uint32_t>(cap_exp),
									METAL_MATMUL_BM_MMA));
					moe_expert_offsets_buf_ = alloc_shared_buf((cap_exp + 1u) * sizeof(uint32_t));
					moe_tile_offsets_buf_   = alloc_shared_buf((cap_exp + 1u) * sizeof(uint32_t));
					moe_sorted_idx_buf_     = alloc_shared_buf(rows * sizeof(uint32_t));
					moe_tok_slot_buf_       = alloc_shared_buf(rows * sizeof(uint32_t));
					moe_tile_map_buf_       = alloc_shared_buf(tiles * sizeof(MetalMoeTileDesc));
					moe_indirect_buf_       = alloc_shared_buf(sizeof(MetalMoeIndirectArgs));
					moe_sorted_x_buf_ = alloc_shared_buf(
						rows * moe_expert_in_max() * sizeof(float));
					if (!moe_expert_offsets_buf_ || !moe_tile_offsets_buf_ || !moe_sorted_idx_buf_ ||
					    !moe_tok_slot_buf_ || !moe_tile_map_buf_ || !moe_indirect_buf_ ||
					    !moe_sorted_x_buf_)
						goto oom;
					moe_group_experts_cap_ = static_cast<uint32_t>(cap_exp);
				}
				if (custom_moe_scratch_wanted()) {
					const size_t rows = static_cast<size_t>(cap) * top_k;
					if (moe_sorted_x_buf_ == nil)
						moe_sorted_x_buf_ = alloc_shared_buf(
							rows * moe_expert_in_max() * sizeof(float));
					moe_raw_gu_buf_ = alloc_shared_buf(rows * 2u * d_ff_exp *
					                                   sizeof(float));
					moe_ones_buf_ = alloc_shared_buf(rows * sizeof(float));
					moe_indirect_gu_buf_ =
						alloc_shared_buf(sizeof(MetalMoeIndirectArgs));
					if (cfg_.moe_scale_input) {
						moe_sorted_weights_buf_ =
							alloc_shared_buf(rows * sizeof(float));
						if (!moe_sorted_weights_buf_)
							goto oom;
					}
					if (!moe_sorted_x_buf_ || !moe_raw_gu_buf_ ||
					    !moe_ones_buf_ || !moe_indirect_gu_buf_)
						goto oom;
					float *ones =
						static_cast<float *>([moe_ones_buf_ contents]);
					for (size_t i = 0u; i < rows; i++)
						ones[i] = 1.0f;
				}
			}

			if (moe_latent_scratch_wanted()) {
				const size_t lat = cfg_.moe_latent_size;
				moe_lat_in_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * lat *
				                                   sizeof(float));
				moe_lat_out_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * lat *
				                                    sizeof(float));
				if (!moe_lat_in_buf_ || !moe_lat_out_buf_)
					goto oom;
			}

			if (mamba_scratch_wanted()) {
				const size_t conv_d = cfg_.ssm_qkv_dim;
				const size_t inner_d = cfg_.ssm_inner_dim;
				const size_t proj_d = std::max<size_t>(
					inner_d + conv_d + cfg_.ssm_val_heads, 3u * d);
				mamba_proj_buf_ = alloc_shared_buf(static_cast<size_t>(cap) *
				                                   proj_d * sizeof(float));
				mamba_xbc_buf_ = alloc_shared_buf(static_cast<size_t>(cap) *
				                                  std::max<size_t>(conv_d, 1u) *
				                                  sizeof(float));
				mamba_y_buf_ = alloc_shared_buf(static_cast<size_t>(cap) *
				                                std::max<size_t>(inner_d, d) *
				                                sizeof(float));
				if (!mamba_proj_buf_ || !mamba_xbc_buf_ || !mamba_y_buf_)
					goto oom;
			}

			if (need_trunk && cfg_.has_mhc() && !cfg_.is_glm5()) {
				const size_t lr = std::max<size_t>(1u, max_hc_low_rank_);
				mhc_xn_buf_     = alloc_shared_buf(static_cast<size_t>(cap) * res_d * sizeof(float));
				mhc_di_buf_     = alloc_shared_buf(static_cast<size_t>(cap) * (lr + cfg_.hc_mult) * sizeof(float));
				mhc_lo_buf_     = alloc_shared_buf(static_cast<size_t>(cap) * lr * sizeof(float));
				mhc_inject_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * cfg_.hc_mult * sizeof(float));
				mhc_gate_buf_   = alloc_shared_buf(static_cast<size_t>(cap) * res_d * sizeof(float));
				if (!mhc_xn_buf_ || !mhc_di_buf_ || !mhc_lo_buf_ ||
				    !mhc_inject_buf_ || !mhc_gate_buf_)
					goto oom;
			}

			if (need_trunk && has_any_full_) {
				const size_t q_raw_dim = has_any_gate_ ? (2u * q_dim) : q_dim;
				q_raw_buf_    = alloc_shared_buf(static_cast<size_t>(cap) * q_raw_dim * sizeof(float));
				k_buf_        = alloc_shared_buf(static_cast<size_t>(cap) * kv_dim * sizeof(float));
				v_buf_        = alloc_shared_buf(static_cast<size_t>(cap) * kv_dim * sizeof(float));
				attn_out_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * attn_out_dim * sizeof(float));
				if (!q_raw_buf_ || !k_buf_ || !v_buf_ || !attn_out_buf_)
					goto oom;
				if (any_fused_qkv_) {
					fused_qkv_buf_ = alloc_shared_buf(
						static_cast<size_t>(cap) *
						(q_raw_dim + 2u * kv_dim) * sizeof(float));
					if (!fused_qkv_buf_)
						goto oom;
				}
				if (has_any_gate_) {
					q_buf_    = alloc_shared_buf(static_cast<size_t>(cap) * q_dim * sizeof(float));
					gate_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * q_dim * sizeof(float));
					if (!q_buf_ || !gate_buf_)
						goto oom;
				}
				if (has_any_qsa_ && cfg_.indexer_n_heads > 0u && cfg_.indexer_head_dim > 0u) {
					const size_t idx_q_dim = static_cast<size_t>(cfg_.indexer_n_heads) * cfg_.indexer_head_dim;
					const size_t max_blk = std::max<size_t>(1u, need_qsa_blk);
					const size_t n_sel   = std::max<size_t>(1u, need_qsa_sel);
					qsa_q_buf_          = alloc_shared_buf(static_cast<size_t>(cap) * idx_q_dim * sizeof(float));
					qsa_k_buf_          = alloc_shared_buf(static_cast<size_t>(cap) * cfg_.indexer_head_dim * sizeof(float));
					qsa_scores_buf_     = alloc_shared_buf(static_cast<size_t>(cap) * max_blk * sizeof(float));
					qsa_sel_blocks_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * n_sel * sizeof(uint32_t));
					qsa_sel_counts_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * sizeof(uint32_t));
					if (!qsa_q_buf_ || !qsa_k_buf_ || !qsa_scores_buf_ ||
					    !qsa_sel_blocks_buf_ || !qsa_sel_counts_buf_)
						goto oom;
					qsa_scores_max_blk_ = max_blk;
					qsa_sel_max_blk_    = n_sel;
				}
			}

			if (need_trunk && has_any_mla_) {
				const MlaParams &mp = cfg_.mla;
				const size_t row     = mp.kv_row_elems();
				const size_t chunk   = std::min<size_t>(cap, kMlaAbsorbChunk);
				const size_t lat_f   = chunk * cfg_.n_heads * mp.kv_lora_rank;
				mla_kv_raw_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * row * sizeof(float));
				mla_stage_buf_  = alloc_shared_buf(static_cast<size_t>(cap) * row * sizeof(float));
				mla_qabs_buf_   = alloc_shared_buf(lat_f * sizeof(float));
				mla_olat_buf_   = alloc_shared_buf(lat_f * sizeof(float));
				if (mp.q_lora_rank > 0u)
					mla_q_a_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * mp.q_lora_rank * sizeof(float));
				if (!mla_kv_raw_buf_ || !mla_stage_buf_ || !mla_qabs_buf_ || !mla_olat_buf_ ||
				    (mp.q_lora_rank > 0u && !mla_q_a_buf_))
					goto oom;
				mla_absorb_cap_ = static_cast<uint32_t>(chunk);
			}

			if (!experts_only_ && !layers_.empty() && cfg_.is_glm5() && cfg_.has_mhc()) {
				glm5_inject_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * glm5_mhc_inject_width(cfg_.hc_mult) * sizeof(float));
				if (!glm5_inject_buf_)
					goto oom;
			}

			if (!experts_only_ && has_any_kda_) {
				const KdaParams &kp = cfg_.glm5.kda;
				const size_t W      = kp.width();
				const size_t win    = std::min<size_t>(cap, kKdaChunkWindow);
				const size_t n_chk  = (win + kKdaChunkSize - 1u) / kKdaChunkSize;
				kda_q_buf_   = alloc_shared_buf(static_cast<size_t>(cap) * W * sizeof(float));
				kda_k_buf_   = alloc_shared_buf(static_cast<size_t>(cap) * W * sizeof(float));
				kda_v_buf_   = alloc_shared_buf(static_cast<size_t>(cap) * W * sizeof(float));
				kda_f_buf_   = alloc_shared_buf(static_cast<size_t>(cap) * W * sizeof(float));
				kda_g_buf_   = alloc_shared_buf(static_cast<size_t>(cap) * W * sizeof(float));
				kda_y_buf_   = alloc_shared_buf(static_cast<size_t>(cap) * W * sizeof(float));
				kda_low_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * kp.head_dim * sizeof(float));
				kda_b_buf_   = alloc_shared_buf(static_cast<size_t>(cap) * kp.num_heads * sizeof(float));
				kda_gc_buf_  = alloc_shared_buf(win * W * sizeof(float));
				kda_w_buf_   = alloc_shared_buf(win * W * sizeof(float));
				kda_u_buf_   = alloc_shared_buf(win * W * sizeof(float));
				kda_qt_buf_  = alloc_shared_buf(win * W * sizeof(float));
				kda_kh_buf_  = alloc_shared_buf(win * W * sizeof(float));
				kda_aq_buf_  = alloc_shared_buf(n_chk * kp.num_heads * kKdaChunkSize * kKdaChunkSize * sizeof(float));
				kda_dend_buf_ = alloc_shared_buf(n_chk * W * sizeof(float));
				if (!kda_q_buf_ || !kda_k_buf_ || !kda_v_buf_ || !kda_f_buf_ || !kda_g_buf_ || !kda_y_buf_ ||
				    !kda_low_buf_ || !kda_b_buf_ || !kda_gc_buf_ || !kda_w_buf_ || !kda_u_buf_ || !kda_qt_buf_ ||
				    !kda_kh_buf_ || !kda_aq_buf_ || !kda_dend_buf_)
					goto oom;
			}

			if (need_trunk && has_any_dsa_) {
				const DsaIndexerParams &dp = cfg_.glm5.dsa;
				const size_t idim  = dp.head_dim;
				const size_t keep  = std::max<size_t>(1u, dp.topk / dp.kpool);
				const size_t chunk = std::max<size_t>(1u, mla_absorb_cap_);
				dsa_k_buf_      = alloc_shared_buf(static_cast<size_t>(cap) * idim * sizeof(float));
				dsa_q_buf_      = alloc_shared_buf(static_cast<size_t>(cap) * dp.n_heads * idim * sizeof(float));
				dsa_w_buf_      = alloc_shared_buf(static_cast<size_t>(cap) * dp.n_heads * sizeof(float));
				dsa_scores_buf_ = alloc_shared_buf(chunk * need_dsa_blk * sizeof(float));
				dsa_sel_buf_    = alloc_shared_buf(chunk * keep * sizeof(uint32_t));
				dsa_cnt_buf_    = alloc_shared_buf(chunk * sizeof(uint32_t));
				if (!dsa_k_buf_ || !dsa_q_buf_ || !dsa_w_buf_ || !dsa_scores_buf_ || !dsa_sel_buf_ || !dsa_cnt_buf_)
					goto oom;
				if (dp.kpool > 1u) {
					dsa_g_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * idim * sizeof(float));
					if (!dsa_g_buf_)
						goto oom;
				}
				dsa_scores_max_blk_ = need_dsa_blk;
			}

			if (!experts_only_ && has_any_linear_) {
				const size_t qkv_d   = cfg_.ssm_qkv_dim;
				const size_t inner_d = cfg_.ssm_inner_dim;
				const size_t vh      = cfg_.ssm_val_heads;
				lin_qkv_buf_      = alloc_shared_buf(static_cast<size_t>(cap) * qkv_d * sizeof(float));
				lin_qkv_conv_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * qkv_d * sizeof(float));
				lin_z_buf_        = alloc_shared_buf(static_cast<size_t>(cap) * inner_d * sizeof(float));
				lin_a_buf_        = alloc_shared_buf(static_cast<size_t>(cap) * vh * sizeof(float));
				lin_b_buf_        = alloc_shared_buf(static_cast<size_t>(cap) * vh * sizeof(float));
				lin_y_buf_        = alloc_shared_buf(static_cast<size_t>(cap) * inner_d * sizeof(float));
				if (!lin_qkv_buf_ || !lin_qkv_conv_buf_ || !lin_z_buf_ ||
				    !lin_a_buf_ || !lin_b_buf_ || !lin_y_buf_)
					goto oom;
				if (dn_chunk_scratch_wanted()) {
					const size_t kd = cfg_.ssm_key_dim;
					const size_t vd = cfg_.ssm_val_dim;
					const size_t hc = static_cast<size_t>(cap) * vh;
					dn_q_norm_buf_ = alloc_shared_buf(hc * kd * sizeof(float));
					dn_k_norm_buf_ = alloc_shared_buf(hc * kd * sizeof(float));
					dn_w_buf_      = alloc_shared_buf(hc * kd * sizeof(float));
					dn_u_buf_      = alloc_shared_buf(hc * vd * sizeof(float));
					dn_y_raw_buf_  = alloc_shared_buf(hc * vd * sizeof(float));
					dn_g_cum_buf_  = alloc_shared_buf(hc * sizeof(float));
					if (!dn_q_norm_buf_ || !dn_k_norm_buf_ || !dn_w_buf_ ||
					    !dn_u_buf_ || !dn_y_raw_buf_ || !dn_g_cum_buf_)
						goto oom;
				}
			}

			if (!experts_only_ && has_any_ple_ && cfg_.has_ple()) {
				const size_t emb_dim = static_cast<size_t>(cfg_.ple_n_heads) * cfg_.ple_head_dim;
				const size_t n_pl    = std::max<size_t>(1u, cfg_.ple_layers.size());
				ple_emb_buf_      = alloc_zero_buf(n_pl * static_cast<size_t>(cap) * emb_dim * sizeof(float));
				ple_key_buf_      = alloc_shared_buf(static_cast<size_t>(cap) * res_d * sizeof(float));
				ple_val_buf_      = alloc_shared_buf(static_cast<size_t>(cap) * d * sizeof(float));
				ple_gated_buf_    = alloc_shared_buf(static_cast<size_t>(cap) * res_d * sizeof(float));
				ple_conv_out_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * res_d * sizeof(float));
				if (!ple_emb_buf_ || !ple_key_buf_ || !ple_val_buf_ ||
				    !ple_gated_buf_ || !ple_conv_out_buf_)
					goto oom;
			}

			if (need_trunk && has_gemma4_ple_) {
				const size_t n_local = std::max<size_t>(1u, layers_.size());
				gemma4_ple_inp_buf_ = alloc_shared_buf(static_cast<size_t>(cap) *
				                                       d * sizeof(float));
				gemma4_ple_cur_buf_ =
					alloc_zero_buf(n_local * static_cast<size_t>(cap) *
				                       cfg_.gemma4_ple_dim * sizeof(float));
				gemma4_ple_gate_buf_ =
					alloc_shared_buf(static_cast<size_t>(cap) *
				                         cfg_.gemma4_ple_dim * sizeof(float));
				if (!gemma4_ple_inp_buf_ || !gemma4_ple_cur_buf_ ||
				    !gemma4_ple_gate_buf_)
					goto oom;
			}

			if (need_trunk && cfg_.has_altup()) {
				const size_t np = cfg_.altup_num_inputs;
				altup_pred_buf_ = alloc_shared_buf(static_cast<size_t>(cap) *
				                                   res_d * sizeof(float));
				altup_active_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * d *
				                                     sizeof(float));
				altup_routed_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * np *
				                                     sizeof(float));
				laurel_mid_buf_ = alloc_shared_buf(
					static_cast<size_t>(cap) *
					std::max<size_t>(1u, cfg_.laurel_rank) * sizeof(float));
				laurel_out_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * d *
				                                   sizeof(float));
				if (!altup_pred_buf_ || !altup_active_buf_ || !altup_routed_buf_ ||
				    !laurel_mid_buf_ || !laurel_out_buf_)
					goto oom;
			}

			if (need_trunk && cfg_.moe_parallel_dense) {
				ffn_parallel_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * d *
				                                     sizeof(float));
				if (!ffn_parallel_buf_)
					goto oom;
			}
			if (need_trunk && cfg_.parallel_attn_ffn) {
				par_norm_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * d *
				                                 sizeof(float));
				if (!par_norm_buf_)
					goto oom;
			}

			if (need_fsk > 0u && need_fsk_hd > 0u) {
				const size_t fsk_hd = static_cast<size_t>(need_fsk_hd);
				const size_t fsk_head_slots = static_cast<size_t>(need_fsk) *
				                              static_cast<size_t>(cfg_.n_heads);
				const size_t fsk_o_bytes = fsk_head_slots * fsk_hd * sizeof(float);
				const size_t fsk_ml_bytes = fsk_head_slots * 2u * sizeof(float);
				flash_splitk_o_buf_ = alloc_zero_buf(fsk_o_bytes);
				flash_splitk_ml_buf_ = alloc_zero_buf(fsk_ml_bytes);
				if (!flash_splitk_o_buf_ || !flash_splitk_ml_buf_)
					goto oom;
				flash_splitk_cap_item_splits_ = need_fsk;
				flash_splitk_head_dim_ = need_fsk_hd;
			}

			if (mtp_.loaded) {
				const size_t eh_in = std::max<size_t>({
					static_cast<size_t>(mtp_.eh_proj.K),
					static_cast<size_t>(cfg_.d_model) + mtp_.hnorm_dim,
					2u * res_d,
				});
				if (ensure_mtp_h_buf(cap, true) != 0)
					goto oom;
				mtp_e_buf_      = alloc_shared_buf(static_cast<size_t>(cap) * res_d * sizeof(float));
				mtp_h_norm_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * res_d * sizeof(float));
				mtp_eh_buf_     = alloc_shared_buf(static_cast<size_t>(cap) * eh_in * sizeof(float));
				mtp_hidden_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * res_d * sizeof(float));
				if (!mtp_h_buf_ || !mtp_e_buf_ || !mtp_h_norm_buf_ ||
				    !mtp_eh_buf_ || !mtp_hidden_buf_)
					goto oom;
			}

			if (!active_lora_by_key_.empty() && ensure_lora_tmp_buf(cap) != 0)
				goto oom;

			scratch_tokens_ = cap;
			return 0;

		oom:
			clear_token_scratch();
			return -ENOMEM;
		}
	}

	int ensure_lora_tmp_buf(uint32_t n_tokens)
	{
		if (active_lora_by_key_.empty() || max_active_lora_rank_ == 0u || n_tokens == 0u)
			return 0;
		const uint64_t elems64 = static_cast<uint64_t>(n_tokens) *
		                         static_cast<uint64_t>(max_active_lora_rank_);
		if (elems64 > std::numeric_limits<size_t>::max() / sizeof(float))
			return -EINVAL;
		const size_t need_bytes = static_cast<size_t>(elems64) * sizeof(float);
		if (need_bytes <= lora_tmp_cap_bytes_ && lora_tmp_buf_ != nil)
			return 0;

		int rc = sync();
		if (rc != 0)
			return rc;

		const uint32_t cap = std::max<uint32_t>(128u, n_tokens);
		const uint64_t cap_elems64 =
			static_cast<uint64_t>(cap) * static_cast<uint64_t>(max_active_lora_rank_);
		const size_t alloc_bytes =
			(cap_elems64 <= std::numeric_limits<size_t>::max() / sizeof(float))
				? static_cast<size_t>(cap_elems64) * sizeof(float)
				: need_bytes;
		@autoreleasepool {
			release_buf(lora_tmp_buf_);
			lora_tmp_cap_bytes_ = 0u;
			lora_tmp_buf_ = alloc_shared_buf(alloc_bytes);
			if (lora_tmp_buf_ == nil)
				return -ENOMEM;
			lora_tmp_cap_bytes_ = alloc_bytes;
		}
		return 0;
	}

	const MetalWeight *find_loaded_base_weight(LoraSlotKey key) const
	{
		if (experts_only_)
			return nullptr;
		if (key.target == LoraTarget::LmHead)
			return (has_head_ && lm_head_.valid()) ? &lm_head_ : nullptr;
		if (key.layer_idx < 0 || static_cast<uint32_t>(key.layer_idx) < layer_start_ ||
		    static_cast<uint32_t>(key.layer_idx) >= layer_end_) {
			return nullptr;
		}
		const size_t local_idx = static_cast<size_t>(key.layer_idx) - layer_start_;
		if (local_idx >= layers_.size())
			return nullptr;
		const MetalLayerWeights &lw = layers_[local_idx];
		switch (key.target) {
		case LoraTarget::AttnQ:
			if (lw.mla.present)
				return (!lw.mla.has_q_lora && lw.mla.q.valid()) ? &lw.mla.q
				                                                : nullptr;
			return lw.attn_q.valid() ? &lw.attn_q : nullptr;
		case LoraTarget::AttnK:
			return lw.attn_k.valid() ? &lw.attn_k : nullptr;
		case LoraTarget::AttnV:
			return lw.attn_v.valid() ? &lw.attn_v : nullptr;
		case LoraTarget::AttnO:
			return lw.attn_output.valid() ? &lw.attn_output : nullptr;
		case LoraTarget::AttnQkv:
			if (lw.has_fused_qkv && lw.attn_qkv_full.valid())
				return &lw.attn_qkv_full;
			return lw.attn_qkv.valid() ? &lw.attn_qkv : nullptr;
		case LoraTarget::AttnGate:
			return lw.attn_gate.valid() ? &lw.attn_gate : nullptr;
		case LoraTarget::AttnQA:
			return (lw.mla.present && lw.mla.has_q_lora && lw.mla.q_a.valid())
			               ? &lw.mla.q_a
			               : nullptr;
		case LoraTarget::AttnQB:
			return (lw.mla.present && lw.mla.has_q_lora && lw.mla.q_b.valid())
			               ? &lw.mla.q_b
			               : nullptr;
		case LoraTarget::AttnKvAMqa:
			return (lw.mla.present && lw.mla.kv_a.valid()) ? &lw.mla.kv_a : nullptr;
		case LoraTarget::FfnGate:
			return lw.ffn_gate.valid() ? &lw.ffn_gate : nullptr;
		case LoraTarget::FfnUp:
			return lw.ffn_up.valid() ? &lw.ffn_up : nullptr;
		case LoraTarget::FfnDown:
			return lw.ffn_down.valid() ? &lw.ffn_down : nullptr;
		case LoraTarget::FfnGateUp:
			return (lw.has_ffn_gate_up && lw.ffn_gate_up.valid()) ? &lw.ffn_gate_up
			                                                      : nullptr;
		case LoraTarget::SsmOut:
			return lw.ssm_out.valid() ? &lw.ssm_out : nullptr;
		case LoraTarget::AttnKvB:
		case LoraTarget::LmHead:
		case LoraTarget::Unknown:
			break;
		}
		return nullptr;
	}

	void rebuild_weight_slot_keys()
	{
		weight_slot_keys_.clear();
		if (experts_only_)
			return;
		static constexpr LoraTarget kLayerTargets[] = {
			LoraTarget::AttnQ,     LoraTarget::AttnK,   LoraTarget::AttnV,
			LoraTarget::AttnO,     LoraTarget::AttnQkv, LoraTarget::AttnGate,
			LoraTarget::AttnQA,    LoraTarget::AttnQB,  LoraTarget::AttnKvAMqa,
			LoraTarget::FfnGate,   LoraTarget::FfnUp,   LoraTarget::FfnDown,
			LoraTarget::FfnGateUp, LoraTarget::SsmOut,
		};
		if (has_head_ && lm_head_.valid())
			weight_slot_keys_[&lm_head_] = LoraSlotKey{-1, LoraTarget::LmHead};
		for (size_t i = 0u; i < layers_.size(); i++) {
			const int32_t lid = static_cast<int32_t>(layer_start_ + i);
			for (LoraTarget t : kLayerTargets) {
				const LoraSlotKey key{lid, t};
				const MetalWeight *w = find_loaded_base_weight(key);
				if (w != nullptr)
					weight_slot_keys_[w] = key;
			}
		}
	}

	void rebuild_active_lora_map()
	{
		active_lora_by_key_.clear();
		max_active_lora_rank_ = 0u;
		for (const ActiveLoraBinding &b : active_lora_bindings_) {
			if (b.scale == 0.0f)
				continue;
			auto it = lora_adapters_.find(b.adapter_id);
			if (it == lora_adapters_.end())
				continue;
			for (const MetalLoraTarget &mt : it->second.targets) {
				const float eff = mt.base_scale * b.scale;
				if (eff == 0.0f)
					continue;
				active_lora_by_key_[mt.base_key].push_back({&mt, eff});
				max_active_lora_rank_ = std::max(max_active_lora_rank_, mt.rank);
			}
		}
	}

	bool has_active_lora_for_key(const LoraSlotKey &key) const
	{
		const auto it = active_lora_by_key_.find(key);
		return it != active_lora_by_key_.end() && !it->second.empty();
	}

	void free_lora_adapter(MetalLoraAdapter &ad)
	{
		for (MetalLoraTarget &mt : ad.targets) {
			residency_.untrack(mt.a_buf);
			residency_.untrack(mt.b_buf);
			mt.release();
		}
		ad.targets.clear();
	}

	void clear_lora_adapters()
	{
		for (auto &kv : lora_adapters_)
			free_lora_adapter(kv.second);
		lora_adapters_.clear();
		active_lora_bindings_.clear();
		active_lora_by_key_.clear();
		weight_slot_keys_.clear();
		max_active_lora_rank_ = 0u;
	}

	int ensure_logits_buf(size_t needed_bytes)
	{
		if (needed_bytes <= logits_cap_ && logits_buf_ != nil)
			return 0;

		int rc = sync();
		if (rc != 0)
			return rc;

		@autoreleasepool {
			release_buf(logits_buf_);
			logits_cap_ = 0u;
			logits_buf_ = alloc_shared_buf(needed_bytes);
			if (logits_buf_ == nil)
				return -ENOMEM;
			logits_cap_ = needed_bytes;
		}
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Per-layer, mHC, QSA, PLE, MoE & MTP weight loaders                 */
	/* ------------------------------------------------------------------ */

	int upload_mhc_block(const MhcWeightManifest &m, MetalMhcWeights &out)
	{
		release_mhc_weights(out);
		int rc = upload_f32_tensor(m.norm, cfg_.residual_dim(), out.norm_w);
		if (rc != 0)
			goto fail;
		if (m.is_fused) {
			if ((rc = upload_matrix_weight(*m.down_inject, out.down_inject)) != 0)
				goto fail;
			out.is_fused = true;
		} else {
			if ((rc = upload_matrix_weight(*m.down, out.down)) != 0)
				goto fail;
			if (m.has_inject && (rc = upload_matrix_weight(*m.inject, out.inject)) != 0)
				goto fail;
			out.is_fused = false;
		}
		if ((rc = upload_matrix_weight(*m.up, out.up)) != 0)
			goto fail;
		out.low_rank = m.low_rank;
		out.valid    = true;
		return 0;
	fail:
		release_mhc_weights(out);
		return rc;
	}

	int upload_conv1d_transposed(const TensorView *conv,
				     uint32_t channels,
				     uint32_t conv_k,
				     id<MTLBuffer> &out_buf)
	{
		std::vector<float> conv_ordered;
		int rc = load_conv1d_f32_from_store(active_store_, conv, conv_k, channels,
						    upload_scratch_, conv_ordered);
		if (rc != 0)
			return rc;
		out_buf = upload_raw_buf(conv_ordered.data(), conv_ordered.size() * sizeof(float));
		return (out_buf != nil) ? 0 : -ENOMEM;
	}

	/*
	 * MLA projections: q_a / q_b / q / kv_a / output through the quantization registry, and the
	 * FP16 absorbed-weight cache of kv_b (or of the pre-split k_b / v_b GGUF tensors).
	 */
	int upload_mla_attention(const MlaAttnWeightManifest &a, MetalLayerWeights &lw)
	{
		const MlaParams &mp = cfg_.mla;
		MetalMlaWeights &m  = lw.mla;
		const size_t H    = cfg_.n_heads;
		const size_t nope = mp.qk_nope_head_dim;
		const size_t dv   = mp.v_head_dim;
		const size_t kvl  = mp.kv_lora_rank;
		int rc = 0;

		m.has_q_lora = a.has_q_lora;
		if (a.has_q_lora) {
			if ((rc = upload_matrix_weight(*a.q_a, m.q_a)) != 0 ||
			    (rc = upload_matrix_weight(*a.q_b, m.q_b)) != 0 ||
			    (rc = upload_f32_tensor(a.q_a_norm, mp.q_lora_rank, m.q_a_norm_w)) != 0)
				return rc;
			if (a.q_a_bias && (rc = upload_f32_tensor(a.q_a_bias, mp.q_lora_rank, m.q_a_bias)) != 0)
				return rc;
		} else {
			if ((rc = upload_matrix_weight(*a.q, m.q)) != 0)
				return rc;
			if (a.q_bias && (rc = upload_f32_tensor(a.q_bias, H * mp.qk_head_dim(), m.q_bias)) != 0)
				return rc;
		}
		if ((rc = upload_matrix_weight(*a.kv_a, m.kv_a)) != 0 ||
		    (rc = upload_f32_tensor(a.kv_a_norm, kvl, m.kv_a_norm_w)) != 0 ||
		    (rc = upload_matrix_weight(*a.output, lw.attn_output)) != 0)
			return rc;
		if (a.kv_a_bias && (rc = upload_f32_tensor(a.kv_a_bias, mp.kv_row_elems(), m.kv_a_bias)) != 0)
			return rc;
		if (a.output_bias && (rc = upload_f32_tensor(a.output_bias, cfg_.d_model, lw.attn_output_bias)) != 0)
			return rc;

		/* W_kvb [H * (nope + v)][kv_lora]: per head, W_UK rows then W_UV rows (the HF kv_b layout). */
		std::vector<float> raw;
		std::vector<uint16_t> half(H * (nope + dv) * kvl);
		if (!a.split_kv_b) {
			if ((rc = load_tensor_f32_from_store(active_store_, a.kv_b, upload_scratch_, raw)) != 0)
				return rc;
			if (raw.size() != half.size())
				return -EINVAL;
			for (size_t i = 0u; i < half.size(); i++)
				half[i] = f32_to_f16(raw[i]);
		} else {
			/* attn_k_b is [H][kv_lora][nope] (the transpose of W_UK); attn_v_b is [H][v][kv_lora] (W_UV). */
			std::vector<float> v_raw;
			if ((rc = load_tensor_f32_from_store(active_store_, a.k_b, upload_scratch_, raw)) != 0 ||
			    (rc = load_tensor_f32_from_store(active_store_, a.v_b, upload_scratch_, v_raw)) != 0)
				return rc;
			if (raw.size() != H * kvl * nope || v_raw.size() != H * dv * kvl)
				return -EINVAL;
			for (size_t h = 0u; h < H; h++) {
				uint16_t *dst = half.data() + h * (nope + dv) * kvl;
				for (size_t j = 0u; j < kvl; j++)
					for (size_t i = 0u; i < nope; i++)
						dst[i * kvl + j] = f32_to_f16(raw[(h * kvl + j) * nope + i]);
				for (size_t i = 0u; i < dv * kvl; i++)
					dst[nope * kvl + i] = f32_to_f16(v_raw[h * dv * kvl + i]);
			}
		}
		m.w_kvb = upload_raw_buf(half.data(), half.size() * sizeof(uint16_t));
		if (m.w_kvb == nil)
			return -ENOMEM;
		m.present = true;
		return 0;
	}

	/* One generalized-mHC site: fn / base as FP32 buffers, the three scales host-side. */
	int upload_glm5_hc(const Glm5HcWeightManifest &m, MetalGlm5Hc &out)
	{
		release_glm5_hc(out);
		const size_t hc   = cfg_.hc_mult;
		const size_t rows = (2u + hc) * hc;
		std::vector<float> scale;
		int rc = upload_f32_tensor(m.fn, rows * hc * cfg_.d_model, out.fn);
		if (rc == 0)
			rc = upload_f32_tensor(m.base, rows, out.base);
		if (rc == 0)
			rc = load_tensor_f32_from_store(active_store_, m.scale, upload_scratch_, scale);
		if (rc == 0 && scale.size() != 3u)
			rc = -EINVAL;
		if (rc != 0) {
			release_glm5_hc(out);
			return rc;
		}
		for (size_t i = 0u; i < 3u; i++)
			out.scale[i] = scale[i];
		out.valid = true;
		return 0;
	}

	/*
	 * Kimi Delta Attention: the projections through the registry, the gate / norm vectors and the q | k | v convolution
	 * taps [3 * width][conv_kernel] (a checkpoint ships them fused or as three tensors) as FP32.
	 */
	int upload_kda_attention(const KdaAttnWeightManifest &a, MetalLayerWeights &lw)
	{
		const KdaParams &kp = cfg_.glm5.kda;
		const uint32_t   W  = kp.width();
		const uint32_t   K  = kp.conv_kernel;
		MetalKdaWeights &k  = lw.kda;
		int rc = 0;
		if ((rc = upload_matrix_weight(*a.q, lw.attn_q)) != 0 || (rc = upload_matrix_weight(*a.k, lw.attn_k)) != 0 ||
		    (rc = upload_matrix_weight(*a.v, lw.attn_v)) != 0 ||
		    (rc = upload_matrix_weight(*a.output, lw.attn_output)) != 0 ||
		    (rc = upload_matrix_weight(*a.f_a, k.f_a)) != 0 || (rc = upload_matrix_weight(*a.f_b, k.f_b)) != 0 ||
		    (rc = upload_matrix_weight(*a.g_a, k.g_a)) != 0 || (rc = upload_matrix_weight(*a.g_b, k.g_b)) != 0 ||
		    (rc = upload_matrix_weight(*a.b, k.b)) != 0)
			return rc;
		if ((rc = upload_f32_tensor(a.a_log, kp.num_heads, k.a_log)) != 0 ||
		    (rc = upload_f32_tensor(a.dt_bias, W, k.dt_bias)) != 0 ||
		    (rc = upload_f32_tensor(a.o_norm, kp.head_dim, k.o_norm_w)) != 0)
			return rc;

		std::vector<float> conv, part;
		if (a.fused_conv) {
			if ((rc = load_conv1d_f32_from_store(active_store_, a.conv, K, 3u * W, upload_scratch_, conv)) != 0)
				return rc;
		} else {
			const TensorView *convs[3] = {a.q_conv, a.k_conv, a.v_conv};
			for (const TensorView *cv : convs) {
				if ((rc = load_conv1d_f32_from_store(active_store_, cv, K, W, upload_scratch_, part)) != 0)
					return rc;
				conv.insert(conv.end(), part.begin(), part.end());
			}
		}
		if (conv.size() != static_cast<size_t>(3u) * W * K)
			return -EINVAL;
		k.conv_w = upload_raw_buf(conv.data(), conv.size() * sizeof(float));
		if (k.conv_w == nil)
			return -ENOMEM;
		k.present = true;
		return 0;
	}

	/*
	 * DSA indexer: the projections through the registry, the key LayerNorm vectors as FP32 and, with key compression
	 * (index_kpool > 1), the pool gate and position bias. A one-key block is its own pooled key (softmax over one element
	 * is 1), so such a checkpoint needs neither.
	 */
	int upload_dsa_indexer(const DsaIndexerWeightManifest &d, MetalLayerWeights &lw)
	{
		const DsaIndexerParams &dp = cfg_.glm5.dsa;
		MetalDsaWeights        &x  = lw.dsa;
		int rc = 0;
		if ((rc = upload_matrix_weight(*d.wq_b, x.wq_b)) != 0 || (rc = upload_matrix_weight(*d.wk, x.wk)) != 0 ||
		    (rc = upload_matrix_weight(*d.weights_proj, x.weights_proj)) != 0 ||
		    (rc = upload_f32_tensor(d.k_norm, dp.head_dim, x.k_norm_w)) != 0)
			return rc;
		if (d.k_norm_bias && (rc = upload_f32_tensor(d.k_norm_bias, dp.head_dim, x.k_norm_b)) != 0)
			return rc;
		if (dp.kpool > 1u) {
			if (!d.pool_gate || !d.pool_ape)
				return -EINVAL;
			if ((rc = upload_matrix_weight(*d.pool_gate, x.pool_gate)) != 0 ||
			    (rc = upload_f32_tensor(d.pool_ape, static_cast<size_t>(dp.kpool) * dp.head_dim, x.ape)) != 0)
				return rc;
		}
		x.present = true;
		return 0;
	}

	/*
	 * Routed experts of a layer whose activation is clamped (swiglu_limit > 0). The registry's fused
	 * gate / up kernels cannot apply the limit, so these layers keep their gate and up projections as
	 * FP16 [n_local][d_ff_exp][d_model] (dequantized once through the format-agnostic loader) and run
	 * mla_moe_gate_up_limit; the down projection stays in the registry. This costs VRAM against the
	 * checkpoint's own encoding; per-format limited-SwiGLU kernels would remove it.
	 */
	int upload_moe_limit_experts(const MoeWeightManifest &m, MetalLayerWeights &lw)
	{
		const uint32_t n_local = m.exp_end - m.exp_start;
		if (n_local == 0u)
			return 0;
		const size_t F    = m.d_ff_expert;
		const size_t D    = cfg_.d_model;
		const size_t per  = F * D;
		const size_t rows = m.fused_gate_up ? 2u * F : F; /* output rows per expert of the loaded tensor */
		std::vector<float> raw;
		std::vector<uint16_t> half(static_cast<size_t>(n_local) * per);

		auto to_half = [&](size_t row_off, id<MTLBuffer> &out) -> int {
			for (size_t e = 0u; e < n_local; e++) {
				const float *src = raw.data() + ((static_cast<size_t>(m.exp_start) + e) * rows + row_off) * D;
				uint16_t *dst = half.data() + e * per;
				for (size_t i = 0u; i < per; i++)
					dst[i] = f32_to_f16(src[i]);
			}
			out = upload_raw_buf(half.data(), half.size() * sizeof(uint16_t));
			return (out != nil) ? 0 : -ENOMEM;
		};
		auto load = [&](const TensorView *tv) -> int {
			int rc = load_tensor_f32_from_store(active_store_, tv, upload_scratch_, raw);
			if (rc != 0)
				return rc;
			return (raw.size() == static_cast<size_t>(cfg_.n_experts) * rows * D) ? 0 : -EINVAL;
		};

		int rc = 0;
		if (m.fused_gate_up) {
			if ((rc = load(m.gate_up_exps)) != 0 || (rc = to_half(0u, lw.moe_gate_f16)) != 0 ||
			    (rc = to_half(F, lw.moe_up_f16)) != 0)
				return rc;
		} else {
			if ((rc = load(m.gate_exps)) != 0 || (rc = to_half(0u, lw.moe_gate_f16)) != 0 ||
			    (rc = load(m.up_exps)) != 0 || (rc = to_half(0u, lw.moe_up_f16)) != 0)
				return rc;
		}
		return 0;
	}

	/*
	 * Gemma 3n altup_proj / altup_unembd_proj: either one stacked 3D [d_model, d_model, p - 1] tensor
	 * (GGUF) sliced per expert plane, or p - 1 separate 2D matrices (HF). Empty inputs leave `out` empty.
	 */
	int upload_altup_stack(const TensorView *t3d, const std::vector<const TensorView *> &list,
	                       std::vector<MetalWeight> &out)
	{
		for (auto &w : out)
			free_weight(w);
		out.clear();
		if (!t3d && list.empty())
			return 0;
		const uint32_t n_extra = cfg_.altup_num_inputs - 1u;
		out.resize(n_extra);
		if (!t3d) {
			if (list.size() != n_extra)
				return -EINVAL;
			for (uint32_t k = 0u; k < n_extra; k++) {
				if (!list[k])
					return -EIO;
				int rc = upload_matrix_weight(*list[k], out[k]);
				if (rc != 0)
					return rc;
			}
			return 0;
		}
		if (t3d->ndims != 3u || t3d->dims[2] != n_extra || t3d->dims[0] != cfg_.d_model ||
		    t3d->dims[1] != cfg_.d_model)
			return -EINVAL;
		WeightBundle wb{};
		int rc = active_store_->materialize_bundle(*t3d, plane_scratch_, wb, nullptr);
		if (rc != 0)
			return rc;
		if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes)
			return -EINVAL;
		rc = quant_reg_.validate_bundle(wb, static_cast<uint32_t>(t3d->dims[0]),
		                                static_cast<uint32_t>(t3d->dims[1]), true);
		if (rc != 0)
			return rc;
		for (uint32_t k = 0u; k < n_extra; k++) {
			MetalWeight &dst = out[k];
			dst.format = wb.format;
			dst.type = (wb.ggml_type != GgmlType::Unknown) ? wb.ggml_type : t3d->type;
			dst.n_planes = wb.n_planes;
			dst.bits = wb.bits;
			dst.group_size = wb.group_size;
			dst.format_flags = wb.format_flags;
			dst.format_meta[0] = wb.format_meta[0];
			dst.format_meta[1] = wb.format_meta[1];
			dst.K = static_cast<uint32_t>(t3d->dims[0]);
			dst.R = static_cast<uint32_t>(t3d->dims[1]);
			for (uint32_t pl_i = 0u; pl_i < wb.n_planes; pl_i++) {
				const WeightPlane &pl = wb.planes[pl_i];
				uint64_t exp_stride = 0u;
				size_t byte_off = 0u, slice_bytes = 0u;
				if (!pl.data ||
				    weight_plane_expert_slice_span(pl, t3d->dims[1], k, 1u,
				                                   exp_stride, byte_off,
				                                   slice_bytes) != 0 ||
				    slice_bytes == 0u) {
					free_weight(dst);
					return -EINVAL;
				}
				id<MTLBuffer> buf = upload_raw_buf(pl.data + byte_off, slice_bytes);
				if (buf == nil) {
					free_weight(dst);
					return -ENOMEM;
				}
				dst.bufs[pl_i] = buf;
				dst.plane_dtypes[pl_i] = pl.dtype;
				dst.plane_layouts[pl_i] = pl.layout;
				dst.row_bytes[pl_i] = pl.row_bytes;
				dst.plane_bytes[pl_i] = slice_bytes;
				dst.tile_r[pl_i] = pl.tile_r;
				dst.tile_k[pl_i] = pl.tile_k;
				dst.tile_row_phase[pl_i] = pl.tile_row_phase;
			}
			if (!quant_reg_.supports_weight(dst)) {
				free_weight(dst);
				return -ENOTSUP;
			}
		}
		return 0;
	}

	int load_gemma4_ple_weights(const ModelStore &store, const Gemma4PleWeightManifest &gp)
	{
		const uint64_t ple_vocab = (cfg_.gemma4_ple_vocab_size > 0u)
		                                   ? cfg_.gemma4_ple_vocab_size
		                                   : cfg_.vocab_size;
		const uint64_t total_ple_cols =
			static_cast<uint64_t>(cfg_.n_layers) * cfg_.gemma4_ple_dim;
		int rc = store.materialize_bundle(*gp.host_embed, gemma4_ple_emb_scratch_,
		                                  gemma4_ple_emb_bundle_, nullptr);
		if (rc != 0)
			return rc;
		rc = validate_materialized_weight_bundle(gemma4_ple_emb_bundle_, cfg_.d_model,
		                                         cfg_.vocab_size);
		if (rc != 0)
			return rc;

		rc = store.materialize_bundle(*gp.token_embd, gemma4_ple_tok_scratch_,
		                              gemma4_ple_tok_bundle_, nullptr);
		if (rc != 0)
			return rc;
		gemma4_ple_tok_view_ = *gp.token_embd;
		gemma4_ple_tok_view_.bundle = gemma4_ple_tok_bundle_;
		gemma4_ple_tok_ndims_ = gp.token_embd->ndims;
		if (gemma4_ple_tok_ndims_ == 2u) {
			rc = validate_materialized_weight_bundle(gemma4_ple_tok_bundle_,
			                                         total_ple_cols, ple_vocab);
			if (rc != 0)
				return rc;
		} else if (!gemma4_ple_tok_bundle_.materialized ||
		           gemma4_ple_tok_bundle_.n_planes == 0u) {
			return -EINVAL;
		}

		rc = upload_f32_tensor(gp.proj_norm, cfg_.gemma4_ple_dim, gemma4_ple_proj_norm_w_);
		if (rc != 0)
			return rc;

		const uint32_t n_local = layer_end_ - layer_start_;
		gemma4_ple_model_proj_layers_.resize(n_local);
		if (n_local > 0u) {
			const TensorView &mp = *gp.model_proj;
			if (mp.ndims == 2u) {
				std::vector<uint32_t> slice_rows(n_local, cfg_.gemma4_ple_dim);
				std::vector<MetalWeight *> slice_outs(n_local);
				for (uint32_t i = 0u; i < n_local; i++)
					slice_outs[i] = &gemma4_ple_model_proj_layers_[i];
				rc = upload_matrix_row_ranges(
					mp, slice_rows.data(), n_local, slice_outs.data(),
					static_cast<uint64_t>(layer_start_) * cfg_.gemma4_ple_dim);
				if (rc != 0)
					return rc;
			} else if (mp.ndims == 3u) {
				WeightBundle wb{};
				rc = store.materialize_bundle(mp, plane_scratch_, wb, nullptr);
				if (rc != 0)
					return rc;
				if (!wb.materialized || wb.n_planes == 0u ||
				    wb.n_planes > kMaxWeightPlanes)
					return -EINVAL;
				rc = quant_reg_.validate_bundle(
					wb, static_cast<uint32_t>(mp.dims[0]),
					static_cast<uint32_t>(mp.dims[1]), true);
				if (rc != 0)
					return rc;
				for (uint32_t i = 0u; i < n_local; i++) {
					const uint32_t gl = layer_start_ + i;
					MetalWeight &dst = gemma4_ple_model_proj_layers_[i];
					dst.format = wb.format;
					dst.type = (wb.ggml_type != GgmlType::Unknown)
					                   ? wb.ggml_type
					                   : mp.type;
					dst.n_planes = wb.n_planes;
					dst.bits = wb.bits;
					dst.group_size = wb.group_size;
					dst.format_flags = wb.format_flags;
					dst.format_meta[0] = wb.format_meta[0];
					dst.format_meta[1] = wb.format_meta[1];
					dst.K = static_cast<uint32_t>(mp.dims[0]);
					dst.R = static_cast<uint32_t>(mp.dims[1]);
					for (uint32_t p = 0u; p < wb.n_planes; p++) {
						const WeightPlane &pl = wb.planes[p];
						uint64_t exp_stride = 0u;
						size_t byte_off = 0u, slice_bytes = 0u;
						if (!pl.data ||
						    weight_plane_expert_slice_span(
							    pl, mp.dims[1], gl, 1u, exp_stride,
							    byte_off, slice_bytes) != 0 ||
						    slice_bytes == 0u)
							return -EINVAL;
						id<MTLBuffer> buf = upload_raw_buf(
							pl.data + byte_off, slice_bytes);
						if (buf == nil)
							return -ENOMEM;
						dst.bufs[p] = buf;
						dst.plane_dtypes[p] = pl.dtype;
						dst.plane_layouts[p] = pl.layout;
						dst.row_bytes[p] = pl.row_bytes;
						dst.plane_bytes[p] = slice_bytes;
						dst.tile_r[p] = pl.tile_r;
						dst.tile_k[p] = pl.tile_k;
						dst.tile_row_phase[p] = pl.tile_row_phase;
					}
					if (!quant_reg_.supports_weight(dst))
						return -ENOTSUP;
				}
			} else {
				return -EINVAL;
			}
		}

		has_gemma4_ple_ = true;
		return 0;
	}

	/*
	 * Allocate `n_slots` expert slots for one projection of a cached MoE layer. Per-expert planes
	 * (expert_stride > 0) get n_slots * stride bytes filled on demand; shared planes
	 * (expert_stride == 0) are uploaded once. The layout is read off expert 0's slice.
	 */
	int alloc_expert_cache_slots(const TensorView &tv, uint32_t n_slots, MetalExpertWeight &out)
	{
		free_expert_weight(out);
		if (n_slots == 0u || tv.ndims < 3u || tv.dims[0] == 0u || tv.dims[1] == 0u ||
		    tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
		    tv.dims[1] > std::numeric_limits<uint32_t>::max())
			return -EINVAL;

		WeightBundle wb{};
		int rc = active_store_->materialize_expert_slice(tv, 0u, plane_scratch_, wb,
		                                                 nullptr);
		if (rc != 0)
			return rc;
		if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes)
			return -EINVAL;
		rc = quant_reg_.validate_bundle(wb, static_cast<uint32_t>(tv.dims[0]),
		                                static_cast<uint32_t>(tv.dims[1]), true);
		if (rc != 0)
			return rc;

		out.format = wb.format;
		out.type = (wb.ggml_type != GgmlType::Unknown) ? wb.ggml_type : tv.type;
		out.n_planes = wb.n_planes;
		out.bits = wb.bits;
		out.group_size = wb.group_size;
		out.format_flags = wb.format_flags;
		out.format_meta[0] = wb.format_meta[0];
		out.format_meta[1] = wb.format_meta[1];
		out.K = static_cast<uint32_t>(tv.dims[0]);
		out.R = static_cast<uint32_t>(tv.dims[1]);
		out.n_experts = n_slots;

		for (uint32_t p = 0u; p < wb.n_planes; p++) {
			const WeightPlane &pl = wb.planes[p];
			uint64_t exp_stride = 0u;
			size_t byte_off = 0u, slice_bytes = 0u;
			if (!pl.data ||
			    weight_plane_expert_slice_span(pl, tv.dims[1], 0u, 1u, exp_stride,
			                                   byte_off, slice_bytes) != 0 ||
			    slice_bytes == 0u) {
				free_expert_weight(out);
				return -EINVAL;
			}
			uint64_t buf_bytes = slice_bytes;
			id<MTLBuffer> buf = nil;
			if (exp_stride == 0u) {
				buf = upload_raw_buf(pl.data + byte_off, slice_bytes);
			} else if (__builtin_mul_overflow(static_cast<uint64_t>(n_slots),
			                                  exp_stride, &buf_bytes) ||
			           buf_bytes > std::numeric_limits<size_t>::max()) {
				free_expert_weight(out);
				return -EOVERFLOW;
			} else {
				buf = alloc_zero_buf(static_cast<size_t>(buf_bytes));
			}
			if (buf == nil) {
				free_expert_weight(out);
				return -ENOMEM;
			}
			out.bufs[p] = buf;
			out.plane_dtypes[p] = pl.dtype;
			out.plane_layouts[p] = pl.layout;
			out.row_bytes[p] = pl.row_bytes;
			out.plane_bytes[p] = static_cast<size_t>(buf_bytes);
			out.tile_r[p] = pl.tile_r;
			out.tile_k[p] = pl.tile_k;
			out.expert_stride[p] = exp_stride;
			moe_cache_vram_bytes_ += buf_bytes;
		}

		if (!quant_reg_.supports_expert_weight(out)) {
			free_expert_weight(out);
			return -ENOTSUP;
		}
		return 0;
	}

	/* [n_slots, rows_per_exp] FP32 bias slots of a cached MoE layer, filled per expert on demand. */
	int alloc_expert_bias_cache(const TensorView &tv, uint32_t rows_per_exp, uint32_t n_slots,
	                            id<MTLBuffer> &out_buf)
	{
		if (rows_per_exp == 0u || n_slots == 0u ||
		    tv.nelements() != static_cast<uint64_t>(cfg_.n_experts) * rows_per_exp)
			return -EINVAL;
		if (tv.type != GgmlType::F32 && tv.type != GgmlType::F16 &&
		    tv.type != GgmlType::BF16)
			return -ENOTSUP;
		const size_t bytes = static_cast<size_t>(n_slots) * rows_per_exp * sizeof(float);
		id<MTLBuffer> buf = alloc_zero_buf(bytes);
		if (buf == nil)
			return -ENOMEM;
		free_buf(out_buf);
		out_buf = buf;
		moe_cache_vram_bytes_ += bytes;
		return 0;
	}

	/* Copy expert `global_expert` of one projection into slot `slot` of a cached layer's buffers. */
	int stream_expert_projection(const TensorView &tv, const MetalExpertWeight &ew,
	                             uint32_t global_expert, uint32_t slot, uint64_t &copied)
	{
		if (slot >= ew.n_experts)
			return -EINVAL;
		WeightBundle wb{};
		int rc = cached_store_->materialize_expert_slice(tv, global_expert,
		                                                 moe_slice_scratch_, wb, nullptr);
		if (rc != 0)
			return rc;
		if (!wb.materialized || wb.n_planes != ew.n_planes)
			return -EINVAL;
		for (uint32_t p = 0u; p < ew.n_planes; p++) {
			const uint64_t stride = ew.expert_stride[p];
			if (stride == 0u)
				continue; /* shared plane, uploaded once at load */
			const WeightPlane &pl = wb.planes[p];
			uint64_t exp_stride = 0u;
			size_t byte_off = 0u, len = 0u;
			if (!pl.data ||
			    weight_plane_expert_slice_span(pl, tv.dims[1], 0u, 1u, exp_stride,
			                                   byte_off, len) != 0 ||
			    exp_stride != stride || len > stride)
				return -EINVAL;
			std::memcpy(static_cast<uint8_t *>([ew.bufs[p] contents]) +
			                    static_cast<size_t>(slot) * stride,
			            pl.data + byte_off, len);
			copied += len;
		}
		return 0;
	}

	/* Copy expert `global_expert`'s bias row [rows] (F32/F16/BF16 source) into FP32 slot `slot`. */
	int stream_expert_bias_row(const TensorView &tv, uint32_t global_expert, uint32_t rows,
	                           id<MTLBuffer> dst, uint32_t slot, uint64_t &copied)
	{
		const uint8_t *ptr = nullptr;
		size_t nbytes = 0u;
		int rc = cached_store_->materialize_tensor(tv, moe_bias_scratch_, &ptr, &nbytes,
		                                           nullptr);
		if (rc != 0 || ptr == nullptr)
			return (rc != 0) ? rc : -EINVAL;
		const size_t row_bytes = ggml_row_nbytes(tv.type, rows);
		const size_t byte_off = static_cast<size_t>(global_expert) * row_bytes;
		if (row_bytes == 0u || byte_off > nbytes || row_bytes > nbytes - byte_off)
			return -EINVAL;
		float *out =
			static_cast<float *>([dst contents]) + static_cast<size_t>(slot) * rows;
		if (tv.type == GgmlType::F32)
			std::memcpy(out, ptr + byte_off, row_bytes);
		else if (tv.type == GgmlType::F16 || tv.type == GgmlType::BF16)
			dequantize_row(tv.type, ptr + byte_off, rows, out);
		else
			return -ENOTSUP;
		copied += static_cast<uint64_t>(rows) * sizeof(float);
		return 0;
	}

	/* Stream every projection and bias row of one upload into the layer's slot buffers. */
	int stream_moe_cached_slot(const MetalLayerWeights &lw, const MoeSlotUpload &up,
	                           uint64_t &copied)
	{
		const uint32_t d_ff = cfg_.d_ff_expert;
		int rc = 0;
		if (lw.moe_fused_gate_up) {
			rc = stream_expert_projection(lw.tv_moe_gate_up, lw.ffn_gate_up_exps,
			                              up.global_expert, up.slot_id, copied);
		} else {
			rc = stream_expert_projection(lw.tv_moe_gate, lw.ffn_gate_exps,
			                              up.global_expert, up.slot_id, copied);
			if (rc == 0)
				rc = stream_expert_projection(lw.tv_moe_up, lw.ffn_up_exps,
				                              up.global_expert, up.slot_id, copied);
		}
		if (rc == 0)
			rc = stream_expert_projection(lw.tv_moe_down, lw.ffn_down_exps,
			                              up.global_expert, up.slot_id, copied);
		if (rc == 0 && lw.moe_gate_up_exps_bias != nil)
			rc = stream_expert_bias_row(lw.tv_moe_gate_up_bias, up.global_expert,
			                            2u * d_ff, lw.moe_gate_up_exps_bias, up.slot_id,
			                            copied);
		if (rc == 0 && lw.moe_gate_exps_bias != nil)
			rc = stream_expert_bias_row(lw.tv_moe_gate_bias, up.global_expert, d_ff,
			                            lw.moe_gate_exps_bias, up.slot_id, copied);
		if (rc == 0 && lw.moe_up_exps_bias != nil)
			rc = stream_expert_bias_row(lw.tv_moe_up_bias, up.global_expert, d_ff,
			                            lw.moe_up_exps_bias, up.slot_id, copied);
		if (rc == 0 && lw.moe_down_exps_bias != nil)
			rc = stream_expert_bias_row(lw.tv_moe_down_bias, up.global_expert,
			                            cfg_.d_model, lw.moe_down_exps_bias, up.slot_id,
			                            copied);
		return rc;
	}

	MoeColdLayerViews make_moe_cold_views(const MetalLayerWeights &lw) const
	{
		auto view = [](const TensorView &tv) { return tv.ndims != 0u ? &tv : nullptr; };
		MoeColdLayerViews v{};
		v.gate_up = view(lw.tv_moe_gate_up);
		v.gate = view(lw.tv_moe_gate);
		v.up = view(lw.tv_moe_up);
		v.down = view(lw.tv_moe_down);
		v.gate_up_bias = view(lw.tv_moe_gate_up_bias);
		v.gate_bias = view(lw.tv_moe_gate_bias);
		v.up_bias = view(lw.tv_moe_up_bias);
		v.down_bias = view(lw.tv_moe_down_bias);
		v.d_ff_expert = cfg_.d_ff_expert;
		v.fused_gate_up = lw.moe_fused_gate_up;
		return v;
	}

	int ensure_moe_wave_tmp(uint32_t n_tokens)
	{
		if (moe_wave_tmp_buf_ != nil && moe_wave_tmp_cap_ >= n_tokens)
			return 0;
		const uint32_t cap = std::max(n_tokens, scratch_tokens_);
		free_buf(moe_wave_tmp_buf_);
		moe_wave_tmp_cap_ = 0u;
		moe_wave_tmp_buf_ =
			alloc_shared_buf(static_cast<size_t>(cap) * cfg_.d_model * sizeof(float));
		if (moe_wave_tmp_buf_ == nil)
			return -ENOMEM;
		moe_wave_tmp_cap_ = cap;
		return 0;
	}

	/*
	 * Routed experts of a cached MoE layer for the tokens whose router output sits in
	 * moe_exp_ids_buf_ / moe_exp_weights_buf_ and whose expert input is x_norm_buf_. Plans waves
	 * over the slot cache, streams missing experts into slots, runs each wave through the usual
	 * MoE kernels against the window [0, slots), and accumulates into out_buf; with the CPU cold
	 * tier, misses are evaluated on the host and added to out_buf. Returns fully synchronized,
	 * with the original router ids restored for later readers.
	 */
	int run_moe_cached_experts(const MetalLayerWeights &lw, uint32_t layer, uint32_t n_tokens,
	                           id<MTLBuffer> out_buf)
	{
		int rc = sync();
		if (rc != 0)
			return rc;
		if (!lw.moe_cached || cached_store_ == nullptr || !moe_cache_.layer_cached(layer))
			return -EINVAL;

		const uint32_t top_k = cfg_.n_experts_used;
		const size_t total_tk = static_cast<size_t>(n_tokens) * top_k;
		const size_t elems = static_cast<size_t>(n_tokens) * cfg_.d_model;
		const auto *ids = static_cast<const int32_t *>([moe_exp_ids_buf_ contents]);
		const auto *wts = static_cast<const float *>([moe_exp_weights_buf_ contents]);
		moe_host_ids_.assign(ids, ids + total_tk);
		moe_host_weights_.assign(wts, wts + total_tk);

		rc = moe_cache_.plan_layer_waves(layer, moe_host_ids_.data(),
		                                 moe_host_weights_.data(), n_tokens, top_k,
		                                 /*is_discrete=*/false, moe_wave_plan_);
		if (rc != 0)
			return rc;

		const MoeWavePlan &plan = moe_wave_plan_;
		if (plan.gpu_waves.empty()) {
			std::memset([out_buf contents], 0, elems * sizeof(float));
		} else if (plan.gpu_waves.size() > 1u &&
		           (rc = ensure_moe_wave_tmp(n_tokens)) != 0) {
			return rc;
		}

		for (size_t w = 0u; w < plan.gpu_waves.size(); w++) {
			const MoeGpuWave &wave = plan.gpu_waves[w];
			/* Every wave is waited on below, so slots and the ids buffer are idle here. */
			for (const MoeSlotUpload &up : wave.uploads) {
				uint64_t copied = 0u;
				rc = stream_moe_cached_slot(lw, up, copied);
				if (rc != 0) {
					moe_cache_.invalidate_slot(layer, up.slot_id);
					return rc;
				}
				moe_cache_.commit_slot(layer, up.slot_id, up.local_expert, copied);
			}
			std::memcpy([moe_exp_ids_buf_ contents], wave.remapped_ids.data(),
			            total_tk * sizeof(int32_t));

			@autoreleasepool {
				id<MTLCommandBuffer> cb = [queue_ commandBuffer];
				id<MTLComputeCommandEncoder> enc =
					(cb != nil) ? [cb computeCommandEncoder] : nil;
				if (enc == nil)
					return -ENOMEM;
				encode_moe_local_experts(enc, lw, n_tokens,
				                         w == 0u ? out_buf : moe_wave_tmp_buf_);
				if (w > 0u)
					encode_add_residual(enc, out_buf, moe_wave_tmp_buf_,
					                    static_cast<uint32_t>(elems));
				[enc endEncoding];
				rc = commit_and_wait(cb);
			}
			if (rc != 0)
				return rc;
		}

		if (!plan.cpu_cold_entries.empty()) {
			const MoeColdLayerViews views = make_moe_cold_views(lw);
			rc = eval_moe_cold_cpu(*cached_store_, cfg_, views,
			                       static_cast<const float *>([x_norm_buf_ contents]),
			                       n_tokens, plan.cpu_cold_entries.data(),
			                       plan.cpu_cold_entries.size(),
			                       static_cast<float *>([out_buf contents]),
			                       moe_slice_scratch_, moe_cpu_act_scratch_);
			if (rc != 0)
				return rc;
		}

		std::memcpy([moe_exp_ids_buf_ contents], moe_host_ids_.data(),
		            total_tk * sizeof(int32_t));
		return 0;
	}

	int upload_moe_cached_experts(const MoeWeightManifest &m, MetalLayerWeights &lw,
	                              uint32_t layer_index)
	{
		const uint32_t slots = moe_cache_slots_req_;
		int rc = 0;
		if (m.fused_gate_up) {
			if (!m.gate_up_exps)
				return -EINVAL;
			if ((rc = alloc_expert_cache_slots(*m.gate_up_exps, slots,
			                                   lw.ffn_gate_up_exps)) != 0)
				return rc;
			lw.moe_fused_gate_up = true;
			lw.tv_moe_gate_up = *m.gate_up_exps;
		} else {
			if (!m.gate_exps || !m.up_exps)
				return -EINVAL;
			if ((rc = alloc_expert_cache_slots(*m.gate_exps, slots,
			                                   lw.ffn_gate_exps)) != 0 ||
			    (rc = alloc_expert_cache_slots(*m.up_exps, slots, lw.ffn_up_exps)) != 0)
				return rc;
			if (lw.ffn_gate_exps.format != lw.ffn_up_exps.format)
				return -ENOTSUP;
			lw.moe_fused_gate_up = false;
			lw.tv_moe_gate = *m.gate_exps;
			lw.tv_moe_up = *m.up_exps;
		}
		if (!m.down_exps ||
		    (rc = alloc_expert_cache_slots(*m.down_exps, slots, lw.ffn_down_exps)) != 0)
			return m.down_exps ? rc : -EINVAL;
		lw.tv_moe_down = *m.down_exps;

		if (m.fused_gate_up && m.gate_up_exps_bias) {
			if ((rc = alloc_expert_bias_cache(*m.gate_up_exps_bias, 2u * m.d_ff_expert,
			                                  slots, lw.moe_gate_up_exps_bias)) != 0)
				return rc;
			lw.tv_moe_gate_up_bias = *m.gate_up_exps_bias;
			has_any_moe_gu_bias_ = true;
		} else {
			if (m.gate_exps_bias) {
				if ((rc = alloc_expert_bias_cache(*m.gate_exps_bias, m.d_ff_expert,
				                                  slots, lw.moe_gate_exps_bias)) !=
				    0)
					return rc;
				lw.tv_moe_gate_bias = *m.gate_exps_bias;
				has_any_moe_gu_bias_ = true;
			}
			if (m.up_exps_bias) {
				if ((rc = alloc_expert_bias_cache(*m.up_exps_bias, m.d_ff_expert,
				                                  slots, lw.moe_up_exps_bias)) != 0)
					return rc;
				lw.tv_moe_up_bias = *m.up_exps_bias;
				has_any_moe_gu_bias_ = true;
			}
		}
		if (m.down_exps_bias) {
			if ((rc = alloc_expert_bias_cache(*m.down_exps_bias, cfg_.d_model, slots,
			                                  lw.moe_down_exps_bias)) != 0)
				return rc;
			lw.tv_moe_down_bias = *m.down_exps_bias;
		}

		if ((rc = moe_cache_.configure_layer(layer_index, m.exp_start, m.exp_end, slots)) !=
		    0)
			return rc;
		lw.moe_cached = true;
		lw.moe_cache_slots = slots;
		return 0;
	}

	/* True when this layer's routed experts go through the GPU slot cache. */
	bool moe_layer_wants_cache(const MoeWeightManifest &m, bool is_mtp) const
	{
		return !is_mtp && moe_cache_slots_req_ > 0u && m.exp_end > m.exp_start &&
		       moe_cache_slots_req_ < m.exp_end - m.exp_start;
	}

	bool moe_cache_layer_supported() const
	{
		return !cfg_.is_inkling2() && !cfg_.has_mhc() && !cfg_.is_glm5() &&
		       !(cfg_.uses_mla() && cfg_.swiglu_limit > 0.0f);
	}

	int upload_moe_weights(const MoeWeightManifest &m, MetalLayerWeights &lw,
	                       uint32_t layer_index, bool is_mtp)
	{
		lw.is_moe    = true;
		lw.exp_start = m.exp_start;
		lw.exp_end   = m.exp_end;

		const bool use_cache = moe_layer_wants_cache(m, is_mtp);
		if (use_cache && !moe_cache_layer_supported()) {
			std::fprintf(stderr, "MetalBackend: MoE expert cache is not supported for "
			                     "this architecture "
			                     "(Inkling 2, mHC, GLM-5, or MLA swiglu_limit)\n");
			return -ENOTSUP;
		}

		int rc = 0;
		if (m.router && (rc = upload_matrix_weight(*m.router, lw.ffn_gate_inp)) != 0)
			return rc;
		if (m.router_bias &&
		    (rc = upload_f32_tensor(m.router_bias, cfg_.n_experts, lw.moe_router_bias)) != 0)
			return rc;
		if (m.router_scale && (rc = upload_f32_tensor(m.router_scale, cfg_.d_model,
		                                              lw.moe_router_scale)) != 0)
			return rc;
		if (m.per_expert_scale &&
		    (rc = upload_f32_tensor(m.per_expert_scale, cfg_.n_experts,
		                            lw.moe_per_expert_scale)) != 0)
			return rc;
		if (m.ffn_pre_norm_2 && (rc = upload_f32_tensor(m.ffn_pre_norm_2, cfg_.d_model,
		                                                lw.ffn_pre_norm_2_w)) != 0)
			return rc;
		if (m.ffn_post_norm_1 && (rc = upload_f32_tensor(m.ffn_post_norm_1, cfg_.d_model,
		                                                 lw.ffn_post_norm_1_w)) != 0)
			return rc;
		if (m.ffn_post_norm_2 && (rc = upload_f32_tensor(m.ffn_post_norm_2, cfg_.d_model,
		                                                 lw.ffn_post_norm_2_w)) != 0)
			return rc;

		const uint32_t exp_in_dim = (m.latent_dim > 0u) ? m.latent_dim : cfg_.d_model;
		lw.moe_non_gated = m.non_gated;
		lw.moe_latent_dim = m.latent_dim;
		if (use_cache) {
			if (m.non_gated || m.latent_dim > 0u) {
				std::fprintf(stderr,
				             "MetalBackend: MoE expert cache is not supported on "
				             "non-gated or latent MoE layers\n");
				return -ENOTSUP;
			}
			if ((rc = upload_moe_cached_experts(m, lw, layer_index)) != 0)
				return rc;
			return upload_moe_shared_expert(m, lw);
		}
		if (m.latent_dim > 0u) {
			if (!m.latent_down || !m.latent_up)
				return -EINVAL;
			if ((rc = upload_matrix_weight(*m.latent_down, lw.moe_latent_down)) != 0 ||
			    (rc = upload_matrix_weight(*m.latent_up, lw.moe_latent_up)) != 0)
				return rc;
			if (m.latent_down_bias &&
			    (rc = upload_f32_tensor(m.latent_down_bias, m.latent_dim,
			                            lw.moe_latent_down_bias)) != 0)
				return rc;
			/* The primary adds the up-projection bias once; an experts_only secondary must not. */
			if (!experts_only_ && m.latent_up_bias &&
			    (rc = upload_f32_tensor(m.latent_up_bias, cfg_.d_model,
			                            lw.moe_latent_up_bias)) != 0)
				return rc;
		}

		if (m.non_gated) {
			if ((rc = upload_expert_slice(*m.up_exps, m.exp_start, m.exp_end,
			                              lw.ffn_up_exps)) != 0)
				return rc;
			lw.moe_fused_gate_up = false;
			has_any_moe_non_gated_ = true;
		} else if (cfg_.uses_mla() && cfg_.swiglu_limit > 0.0f) {
			if ((rc = upload_moe_limit_experts(m, lw)) != 0)
				return rc;
		} else if (m.fused_gate_up) {
			if ((rc = upload_expert_slice(*m.gate_up_exps, m.exp_start, m.exp_end,
						      lw.ffn_gate_up_exps)) != 0)
				return rc;
			lw.moe_fused_gate_up = true;
		} else {
			if ((rc = upload_expert_slice(*m.gate_exps, m.exp_start, m.exp_end, lw.ffn_gate_exps)) != 0 ||
			    (rc = upload_expert_slice(*m.up_exps, m.exp_start, m.exp_end, lw.ffn_up_exps)) != 0)
				return rc;
			if (m.exp_end > m.exp_start && lw.ffn_gate_exps.format != lw.ffn_up_exps.format)
				return -ENOTSUP;
			lw.moe_fused_gate_up = false;
		}
		if ((rc = upload_expert_slice(*m.down_exps, m.exp_start, m.exp_end, lw.ffn_down_exps)) != 0)
			return rc;

		if (m.fused_gate_up && m.gate_up_exps_bias) {
			if ((rc = upload_expert_bias_slice(m.gate_up_exps_bias, m.exp_start,
			                                   m.exp_end, 2u * m.d_ff_expert,
			                                   lw.moe_gate_up_exps_bias)) != 0)
				return rc;
			has_any_moe_gu_bias_ = true;
		} else {
			if (m.gate_exps_bias) {
				if ((rc = upload_expert_bias_slice(m.gate_exps_bias, m.exp_start,
				                                   m.exp_end, m.d_ff_expert,
				                                   lw.moe_gate_exps_bias)) != 0)
					return rc;
				has_any_moe_gu_bias_ = true;
			}
			if (m.up_exps_bias) {
				if ((rc = upload_expert_bias_slice(m.up_exps_bias, m.exp_start,
				                                   m.exp_end, m.d_ff_expert,
				                                   lw.moe_up_exps_bias)) != 0)
					return rc;
				has_any_moe_gu_bias_ = true;
			}
		}
		if (m.down_exps_bias &&
		    (rc = upload_expert_bias_slice(m.down_exps_bias, m.exp_start, m.exp_end,
		                                   exp_in_dim, lw.moe_down_exps_bias)) != 0)
			return rc;

		return upload_moe_shared_expert(m, lw);
	}

	int upload_moe_shared_expert(const MoeWeightManifest &m, MetalLayerWeights &lw)
	{
		int rc = 0;
		if (m.has_shared_expert) {
			lw.shared_non_gated = m.shared_non_gated;
			if (m.shared_non_gated) {
				if ((rc = upload_matrix_weight(*m.shared_up, lw.ffn_up_shexp)) != 0)
					return rc;
			} else if (m.shared_fused_gate_up) {
				if ((rc = upload_matrix_split_rows(*m.shared_gate_up, m.d_ff_shared, m.d_ff_shared,
								   lw.ffn_gate_shexp, lw.ffn_up_shexp)) != 0)
					return rc;
			} else {
				if ((rc = upload_matrix_weight(*m.shared_gate, lw.ffn_gate_shexp)) != 0 ||
				    (rc = upload_matrix_weight(*m.shared_up, lw.ffn_up_shexp)) != 0)
					return rc;
			}
			if ((rc = upload_matrix_weight(*m.shared_down, lw.ffn_down_shexp)) != 0)
				return rc;
			if (m.shared_gate_inp &&
			    (rc = upload_f32_tensor(m.shared_gate_inp, cfg_.d_model, lw.ffn_gate_inp_shexp)) != 0)
				return rc;
			lw.has_shared_expert = true;
		}
		return 0;
	}

	int upload_layer(const LayerWeightManifest &m, MetalLayerWeights &lw, bool is_mtp = false)
	{
		lw.kind = m.kind;
		if (m.experts_only) {
			/* non-MoE layers (leading or interleaved) hold no experts for a worker to serve */
			return m.moe.present ? upload_moe_weights(m.moe, lw, m.layer_index, is_mtp)
			                     : 0;
		}
		lw.use_rope = is_mtp ? true : cfg_.layer_uses_rope(m.layer_index);
		lw.use_weightless_qk_norm =
			is_mtp ? false : cfg_.layer_uses_weightless_qk_norm(m.layer_index);
		lw.use_attn_temp = is_mtp ? false : cfg_.layer_uses_attn_temp(m.layer_index);
		lw.n_kv_heads = is_mtp ? cfg_.n_kv_heads : cfg_.n_kv_heads_for_layer(m.layer_index);
		lw.head_dim = is_mtp ? cfg_.head_dim : cfg_.head_dim_for_layer(m.layer_index);
		lw.kv_source_layer = is_mtp ? -1 : cfg_.kv_source_layer(m.layer_index);
		lw.k_eq_v = is_mtp ? false : cfg_.layer_k_eq_v(m.layer_index);
		lw.has_v_norm_weightless = is_mtp ? false : cfg_.has_v_norm_weightless;

		int rc = 0;
		if (m.hc_attn.valid) {
			if ((rc = upload_mhc_block(m.hc_attn, lw.hc_attn)) != 0)
				return rc;
		} else {
			if (m.attn_norm && (rc = upload_f32_tensor(m.attn_norm, cfg_.d_model,
			                                           lw.attn_norm_w)) != 0)
				return rc;
		}
		if (m.hc_ffn.valid) {
			if ((rc = upload_mhc_block(m.hc_ffn, lw.hc_ffn)) != 0)
				return rc;
		} else {
			if (m.ffn_norm &&
			    (rc = upload_f32_tensor(m.ffn_norm, cfg_.d_model, lw.ffn_norm_w)) != 0)
				return rc;
		}
		if ((rc = upload_encoder_norms(m, lw)) != 0)
			return rc;
		if (m.glm5_hc_attn.valid) {
			if ((rc = upload_glm5_hc(m.glm5_hc_attn, lw.glm5_hc_attn)) != 0 ||
			    (rc = upload_glm5_hc(m.glm5_hc_ffn, lw.glm5_hc_ffn)) != 0)
				return rc;
		}

		if (m.ple.present) {
			if ((rc = upload_matrix_weight(*m.ple.key, lw.ple_key)) != 0 ||
			    (rc = upload_matrix_weight(*m.ple.value, lw.ple_value)) != 0)
				return rc;
			lw.ple_key_streams       = m.ple.key_streams;
			lw.ple_conv_streams      = m.ple.conv_streams;
			lw.ple_k_norm_per_stream = m.ple.key_norm_per_stream;
			lw.ple_h_norm_per_stream = m.ple.hidden_norm_per_stream;
			lw.ple_c_norm_per_stream = m.ple.conv_norm_per_stream;
			lw.ple_layer_idx         = m.ple.ple_layer_idx;
			if (m.ple.key_norm &&
			    (rc = upload_f32_tensor(m.ple.key_norm, static_cast<size_t>(m.ple.key_norm->nelements()),
						    lw.ple_key_norm_w)) != 0)
				return rc;
			if (m.ple.hidden_norm &&
			    (rc = upload_f32_tensor(m.ple.hidden_norm, static_cast<size_t>(m.ple.hidden_norm->nelements()),
						    lw.ple_hidden_norm_w)) != 0)
				return rc;
			if (m.ple.conv_norm &&
			    (rc = upload_f32_tensor(m.ple.conv_norm, static_cast<size_t>(m.ple.conv_norm->nelements()),
						    lw.ple_conv_norm_w)) != 0)
				return rc;
			if (m.ple.conv1d &&
			    (rc = upload_conv1d_transposed(m.ple.conv1d, m.ple.conv_streams * cfg_.d_model,
							   cfg_.ple_conv_kernel, lw.ple_conv1d_w)) != 0)
				return rc;
			lw.has_ple = true;
		}

		if (m.kda_attn.present) {
			if ((rc = upload_kda_attention(m.kda_attn, lw)) != 0)
				return rc;
		} else if (m.mla_attn.present) {
			if ((rc = upload_mla_attention(m.mla_attn, lw)) != 0)
				return rc;
			if (m.dsa_indexer.present && (rc = upload_dsa_indexer(m.dsa_indexer, lw)) != 0)
				return rc;
		} else if (m.kind == LayerKind::FullAttention) {
			const bool owns_kv = (lw.kv_source_layer < 0);
			lw.has_output_gate = m.full_attn.has_output_gate;
			if (m.full_attn.qkv) {
				if (cfg_.is_bidirectional()) {
					if ((rc = upload_fused_qkv(m.full_attn, lw)) != 0)
						return rc;
					lw.split_fused_qkv = true;
				} else {
					if ((rc = upload_matrix_weight(*m.full_attn.qkv,
					                               lw.attn_qkv_full)) != 0)
						return rc;
					const uint64_t q_out = (lw.has_output_gate ? 2u : 1u) *
					                       static_cast<uint64_t>(cfg_.n_heads) *
					                       lw.head_dim;
					const uint64_t kv_out =
						static_cast<uint64_t>(lw.n_kv_heads) * lw.head_dim;
					if (m.full_attn.qkv_bias &&
					    (rc = upload_f32_tensor(
						     m.full_attn.qkv_bias,
						     static_cast<size_t>(q_out + 2u * kv_out),
						     lw.attn_qkv_bias)) != 0)
						return rc;
					lw.has_fused_qkv = true;
					any_fused_qkv_ = true;
				}
			} else {
				if ((rc = upload_matrix_weight(*m.full_attn.q, lw.attn_q)) != 0)
					return rc;
				if (owns_kv) {
					if ((rc = upload_matrix_weight(*m.full_attn.k,
					                               lw.attn_k)) != 0)
						return rc;
					if (!lw.k_eq_v && (rc = upload_matrix_weight(
								   *m.full_attn.v, lw.attn_v)) != 0)
						return rc;
				}
			}
			if ((rc = upload_matrix_weight(*m.full_attn.output, lw.attn_output)) != 0)
				return rc;
			if (m.full_attn.q_bias &&
			    (rc = upload_f32_tensor(m.full_attn.q_bias, static_cast<size_t>(m.full_attn.q_bias->nelements()),
						    lw.attn_q_bias)) != 0)
				return rc;
			if (owns_kv && m.full_attn.k_bias &&
			    (rc = upload_f32_tensor(
				     m.full_attn.k_bias,
				     static_cast<size_t>(m.full_attn.k_bias->nelements()),
				     lw.attn_k_bias)) != 0)
				return rc;
			if (owns_kv && !lw.k_eq_v && m.full_attn.v_bias &&
			    (rc = upload_f32_tensor(
				     m.full_attn.v_bias,
				     static_cast<size_t>(m.full_attn.v_bias->nelements()),
				     lw.attn_v_bias)) != 0)
				return rc;
			if (m.full_attn.output_bias &&
			    (rc = upload_f32_tensor(m.full_attn.output_bias, cfg_.d_model, lw.attn_output_bias)) != 0)
				return rc;
			const size_t q_norm_elems =
				(cfg_.qk_norm_full_dim || cfg_.qk_norm_per_head_layernorm)
					? static_cast<size_t>(cfg_.n_heads) * lw.head_dim
					: static_cast<size_t>(lw.head_dim);
			const size_t k_norm_elems =
				(cfg_.qk_norm_full_dim || cfg_.qk_norm_per_head_layernorm)
					? static_cast<size_t>(lw.n_kv_heads) * lw.head_dim
					: static_cast<size_t>(lw.head_dim);
			if (m.full_attn.q_norm &&
			    (rc = upload_f32_tensor(m.full_attn.q_norm, q_norm_elems,
			                            lw.attn_q_norm_w)) != 0)
				return rc;
			if (owns_kv && m.full_attn.k_norm &&
			    (rc = upload_f32_tensor(m.full_attn.k_norm, k_norm_elems,
			                            lw.attn_k_norm_w)) != 0)
				return rc;
			if (m.full_attn.sinks &&
			    (rc = upload_f32_tensor(m.full_attn.sinks, cfg_.n_heads,
			                            lw.attn_sinks)) != 0)
				return rc;
			if (m.full_attn.qsa.present) {
				if (m.full_attn.qsa.fused_qk) {
					const uint64_t idx_q_out = static_cast<uint64_t>(cfg_.indexer_n_heads) *
								   cfg_.indexer_head_dim;
					if (idx_q_out > std::numeric_limits<uint32_t>::max())
						return -EINVAL;
					if ((rc = upload_matrix_split_rows(*m.full_attn.qsa.idx_qk,
									   static_cast<uint32_t>(idx_q_out),
									   cfg_.indexer_head_dim, lw.idx_q, lw.idx_k)) != 0)
						return rc;
				} else {
					if ((rc = upload_matrix_weight(*m.full_attn.qsa.idx_q, lw.idx_q)) != 0 ||
					    (rc = upload_matrix_weight(*m.full_attn.qsa.idx_k, lw.idx_k)) != 0)
						return rc;
				}
				if (m.full_attn.qsa.idx_q_norm &&
				    (rc = upload_f32_tensor(m.full_attn.qsa.idx_q_norm, cfg_.indexer_head_dim,
							    lw.idx_q_norm_w)) != 0)
					return rc;
				if (m.full_attn.qsa.idx_k_norm &&
				    (rc = upload_f32_tensor(m.full_attn.qsa.idx_k_norm, cfg_.indexer_head_dim,
							    lw.idx_k_norm_w)) != 0)
					return rc;
				lw.has_qsa   = true;
				lw.qsa_kpool = m.full_attn.qsa.kpool;
			}
		} else if (m.mamba2.present) {
			if ((rc = upload_mamba2_layer(m.mamba2, lw)) != 0)
				return rc;
		} else if (m.shortconv.present) {
			if ((rc = upload_shortconv_layer(m.shortconv, lw)) != 0)
				return rc;
		} else if (layer_kind_is_ffn_only(m.kind)) {
			/* Nemotron-H MlpOnly / MoeOnly: norm -> FFN only, no mixer weights. */
		} else {
			if (m.linear_attn.fused_qkvz) {
				if ((rc = upload_matrix_split_rows(*m.linear_attn.qkvz, cfg_.ssm_qkv_dim,
								   cfg_.ssm_inner_dim, lw.attn_qkv, lw.attn_gate)) != 0)
					return rc;
			} else {
				if ((rc = upload_matrix_weight(*m.linear_attn.qkv, lw.attn_qkv)) != 0 ||
				    (rc = upload_matrix_weight(*m.linear_attn.gate, lw.attn_gate)) != 0)
					return rc;
			}
			if (m.linear_attn.fused_ba) {
				if ((rc = upload_matrix_split_rows(*m.linear_attn.ba, cfg_.ssm_val_heads,
								   cfg_.ssm_val_heads, lw.ssm_beta, lw.ssm_alpha)) != 0)
					return rc;
			} else {
				if ((rc = upload_matrix_weight(*m.linear_attn.alpha, lw.ssm_alpha)) != 0 ||
				    (rc = upload_matrix_weight(*m.linear_attn.beta, lw.ssm_beta)) != 0)
					return rc;
			}
			if ((rc = upload_matrix_weight(*m.linear_attn.out, lw.ssm_out)) != 0 ||
			    (rc = upload_f32_tensor(m.linear_attn.dt_bias, cfg_.ssm_val_heads, lw.ssm_dt_bias)) != 0 ||
			    (rc = upload_f32_tensor(m.linear_attn.ssm_a, cfg_.ssm_val_heads, lw.ssm_a)) != 0 ||
			    (rc = upload_f32_tensor(m.linear_attn.norm, cfg_.ssm_val_dim, lw.ssm_norm_w)) != 0 ||
			    (rc = upload_conv1d_transposed(m.linear_attn.conv1d, cfg_.ssm_qkv_dim,
							   cfg_.ssm_conv_kernel, lw.ssm_conv1d_w)) != 0)
				return rc;
		}

		if (m.moe.present) {
			if ((rc = upload_moe_weights(m.moe, lw, m.layer_index, is_mtp)) != 0)
				return rc;
		}

		const bool mixer_only_block =
			cfg_.single_sublayer_blocks && !layer_kind_is_ffn_only(m.kind);
		if (!mixer_only_block && (!m.moe.present || cfg_.moe_parallel_dense)) {
			if (m.dense_ffn.gate_up) {
				if ((rc = upload_matrix_weight(*m.dense_ffn.gate_up,
				                               lw.ffn_gate_up)) != 0)
					return rc;
				lw.has_ffn_gate_up = true;
				any_fused_gate_up_ = true;
				if (m.dense_ffn.gate_up_bias &&
				    (rc = upload_f32_tensor(
					     m.dense_ffn.gate_up_bias,
					     2u * static_cast<size_t>(m.dense_ffn.d_ff),
					     lw.ffn_gate_up_bias)) != 0)
					return rc;
			} else {
				if (m.dense_ffn.gate &&
				    (rc = upload_matrix_weight(*m.dense_ffn.gate, lw.ffn_gate)) !=
				            0)
					return rc;
				if ((rc = upload_matrix_weight(*m.dense_ffn.up, lw.ffn_up)) != 0)
					return rc;
			}
			if ((rc = upload_matrix_weight(*m.dense_ffn.down, lw.ffn_down)) != 0)
				return rc;
			if (m.dense_ffn.gate_bias &&
			    (rc = upload_f32_tensor(m.dense_ffn.gate_bias, m.dense_ffn.d_ff,
			                            lw.ffn_gate_bias)) != 0)
				return rc;
			if (m.dense_ffn.up_bias &&
			    (rc = upload_f32_tensor(m.dense_ffn.up_bias, m.dense_ffn.d_ff,
			                            lw.ffn_up_bias)) != 0)
				return rc;
			if (m.dense_ffn.down_bias &&
			    (rc = upload_f32_tensor(m.dense_ffn.down_bias, cfg_.d_model,
			                            lw.ffn_down_bias)) != 0)
				return rc;
		}

		if (m.gemma4_ple.present) {
			if ((rc = upload_matrix_weight(*m.gemma4_ple.inp_gate,
			                               lw.gemma4_ple_inp_gate)) != 0 ||
			    (rc = upload_matrix_weight(*m.gemma4_ple.proj, lw.gemma4_ple_proj)) !=
			            0 ||
			    (rc = upload_f32_tensor(m.gemma4_ple.post_norm, cfg_.d_model,
			                            lw.gemma4_ple_post_norm_w)) != 0)
				return rc;
			lw.has_gemma4_ple = true;
		}

		if (m.altup.present) {
			const uint32_t np = cfg_.altup_num_inputs;
			if ((rc = upload_f32_tensor(m.altup.correct_coef,
			                            static_cast<size_t>(np) * np,
			                            lw.altup_correct_coef)) != 0 ||
			    (rc = upload_f32_tensor(m.altup.predict_coef,
			                            static_cast<size_t>(np) * np * np,
			                            lw.altup_predict_coef)) != 0 ||
			    (rc = upload_f32_tensor(m.altup.router_norm, cfg_.d_model,
			                            lw.altup_router_norm_w)) != 0 ||
			    (rc = upload_matrix_weight(*m.altup.router, lw.altup_router)) != 0)
				return rc;
			if (m.altup.correct_scale &&
			    (rc = upload_f32_tensor(m.altup.correct_scale, cfg_.d_model,
			                            lw.altup_correct_scale)) != 0)
				return rc;
			lw.has_altup = true;
		}
		if (m.laurel.present) {
			if ((rc = upload_matrix_weight(*m.laurel.linear_left, lw.laurel_l)) != 0 ||
			    (rc = upload_matrix_weight(*m.laurel.linear_right, lw.laurel_r)) != 0 ||
			    (rc = upload_f32_tensor(m.laurel.post_norm, cfg_.d_model,
			                            lw.laurel_post_norm_w)) != 0)
				return rc;
			lw.has_laurel = true;
		}
		lw.ffn_sparsity_std_mul = cfg_.layer_activation_sparsity_mul(m.layer_index);

		if (m.layer_output_scale) {
			std::vector<float> ls;
			rc = load_tensor_f32_from_store(active_store_, m.layer_output_scale,
			                                upload_scratch_, ls);
			if (rc != 0 || ls.size() != 1u)
				return (rc != 0) ? rc : -EINVAL;
			lw.layer_output_scale = ls[0];
		}
		return 0;
	}

	int upload_mamba2_layer(const Mamba2WeightManifest &a, MetalLayerWeights &lw)
	{
		const size_t n_heads = cfg_.ssm_val_heads;
		const size_t d_inner = cfg_.ssm_inner_dim;
		const size_t conv_d = cfg_.ssm_qkv_dim;
		const size_t in_proj_d = d_inner + conv_d + n_heads;
		int rc = 0;
		if (!a.in_proj || !a.out || !a.conv1d || !a.dt_bias || !a.ssm_a || !a.ssm_d ||
		    !a.norm)
			return -EINVAL;
		if ((rc = upload_matrix_weight(*a.in_proj, lw.ssm_in)) != 0 ||
		    (rc = upload_matrix_weight(*a.out, lw.ssm_out)) != 0 ||
		    (rc = upload_f32_tensor(a.dt_bias, n_heads, lw.ssm_dt_bias)) != 0 ||
		    (rc = upload_f32_tensor(a.ssm_a, n_heads, lw.ssm_a)) != 0 ||
		    (rc = upload_f32_tensor(a.ssm_d, n_heads, lw.ssm_d)) != 0 ||
		    (rc = upload_f32_tensor(a.norm, d_inner, lw.ssm_norm_w)) != 0 ||
		    (rc = upload_conv1d_transposed(a.conv1d, cfg_.ssm_qkv_dim, cfg_.ssm_conv_kernel,
		                                   lw.ssm_conv1d_w)) != 0)
			return rc;
		if (a.in_proj_bias &&
		    (rc = upload_f32_tensor(a.in_proj_bias, in_proj_d, lw.ssm_in_bias)) != 0)
			return rc;
		if (a.conv1d_bias &&
		    (rc = upload_f32_tensor(a.conv1d_bias, conv_d, lw.ssm_conv1d_bias)) != 0)
			return rc;
		if (a.out_bias &&
		    (rc = upload_f32_tensor(a.out_bias, cfg_.d_model, lw.ssm_out_bias)) != 0)
			return rc;
		return 0;
	}

	int upload_shortconv_layer(const ShortConvWeightManifest &a, MetalLayerWeights &lw)
	{
		int rc = 0;
		if (!a.in_proj || !a.out || !a.conv)
			return -EINVAL;
		if ((rc = upload_matrix_weight(*a.in_proj, lw.ssm_in)) != 0 ||
		    (rc = upload_matrix_weight(*a.out, lw.ssm_out)) != 0 ||
		    (rc = upload_conv1d_transposed(a.conv, cfg_.d_model, cfg_.shortconv_l_cache,
		                                   lw.ssm_conv1d_w)) != 0)
			return rc;
		if (a.in_proj_bias &&
		    (rc = upload_f32_tensor(a.in_proj_bias, 3u * static_cast<size_t>(cfg_.d_model),
		                            lw.ssm_in_bias)) != 0)
			return rc;
		if (a.conv_bias &&
		    (rc = upload_f32_tensor(a.conv_bias, cfg_.d_model, lw.ssm_conv1d_bias)) != 0)
			return rc;
		if (a.out_bias &&
		    (rc = upload_f32_tensor(a.out_bias, cfg_.d_model, lw.ssm_out_bias)) != 0)
			return rc;
		return 0;
	}

	int upload_mtp_block(const MtpWeightManifest &m)
	{
		int rc = 0;
		if (m.enorm && (rc = upload_f32_tensor(m.enorm, m.enorm_dim, mtp_.enorm_w)) != 0)
			return rc;
		if (m.hnorm && (rc = upload_f32_tensor(m.hnorm, m.hnorm_dim, mtp_.hnorm_w)) != 0)
			return rc;
		if (m.shared_head_norm &&
		    (rc = upload_f32_tensor(m.shared_head_norm, cfg_.d_model, mtp_.head_norm_w)) != 0)
			return rc;
		if (m.hc_head.valid && (rc = upload_mhc_block(m.hc_head, mtp_.hc_head)) != 0)
			return rc;
		if ((rc = upload_layer(m.layer, mtp_.layer, /*is_mtp=*/true)) != 0)
			return rc;
		if ((rc = upload_matrix_weight(*m.eh_proj, mtp_.eh_proj)) != 0)
			return rc;
		mtp_.enorm_dim = m.enorm_dim;
		mtp_.hnorm_dim = m.hnorm_dim;
		mtp_.loaded    = true;
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Command buffer tracking helpers                                    */
	/* ------------------------------------------------------------------ */

	void prune_completed_cbs()
	{
		size_t write_idx = 0u;
		for (size_t i = 0; i < pending_cbs_.size(); i++) {
			id<MTLCommandBuffer> cb = pending_cbs_[i];
			if (cb == nil)
				continue;
			const MTLCommandBufferStatus st = [cb status];
			if (st == MTLCommandBufferStatusCompleted ||
			    st == MTLCommandBufferStatusError) {
				if (st == MTLCommandBufferStatusError) {
					@autoreleasepool {
						NSError *cb_err = [cb error];
						const char *desc = cb_err != nil
							? [[cb_err localizedDescription] UTF8String]
							: "unknown Metal command buffer error";
						std::fprintf(stderr,
							     "MetalBackend: async command buffer error: %s\n",
							     desc);
					}
					pending_error_ = true;
				}
				[cb release];
			} else {
				pending_cbs_[write_idx++] = cb;
			}
		}
		pending_cbs_.resize(write_idx);
	}

	void track_cb(id<MTLCommandBuffer> cb)
	{
		prune_completed_cbs();
		if (cb != nil)
			pending_cbs_.push_back([cb retain]);
	}

	void commit_cb(id<MTLCommandBuffer> cb)
	{
		residency_.commit_if_dirty();
		[cb commit];
		track_cb(cb);
	}

	int commit_and_wait(id<MTLCommandBuffer> cb)
	{
		commit_cb(cb);
		return sync();
	}

	/* ------------------------------------------------------------------ */
	/* Kernel encoding primitives (all append to active compute encoder)  */
	/* ------------------------------------------------------------------ */

	static void dispatch_1d(id<MTLComputeCommandEncoder> enc,
				id<MTLComputePipelineState> pso,
				uint32_t count)
	{
		if (count == 0u)
			return;
		NSUInteger max_tg = [pso maxTotalThreadsPerThreadgroup];
		if (max_tg == 0u)
			max_tg = 1u;
		NSUInteger tg = std::min<NSUInteger>(256u, max_tg);
		NSUInteger tc = static_cast<NSUInteger>(count);
		if (tg > tc)
			tg = tc;
		[enc dispatchThreads:MTLSizeMake(tc, 1u, 1u)
	       threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
	}

	void encode_vec_scale(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, uint32_t count,
	                      float scale, NSUInteger byte_offset = 0u) const
	{
		ScaleParams sp{count, scale};
		[enc setComputePipelineState:pso_vec_scale_];
		[enc setBuffer:x offset:byte_offset atIndex:0];
		[enc setBytes:&sp length:sizeof(sp) atIndex:1];
		dispatch_1d(enc, pso_vec_scale_, count);
	}

	void encode_logit_softcap(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, uint32_t count,
	                          float cap) const
	{
		ScaleParams sp{count, cap};
		[enc setComputePipelineState:pso_logit_softcap_];
		[enc setBuffer:x offset:0 atIndex:0];
		[enc setBytes:&sp length:sizeof(sp) atIndex:1];
		dispatch_1d(enc, pso_logit_softcap_, count);
	}

	void encode_rmsnorm(id<MTLComputeCommandEncoder> enc,
			    id<MTLBuffer> x,
			    uint32_t x_elem_offset,
			    id<MTLBuffer> w,
			    id<MTLBuffer> out,
			    uint32_t n_rows,
			    uint32_t dim,
			    float eps) const
	{
		if (n_rows == 0u || dim == 0u)
			return;
		RmsNormParams p{};
		p.n_rows        = n_rows;
		p.dim           = dim;
		p.eps           = eps;
		p.x_elem_offset = x_elem_offset;

		[enc setComputePipelineState:pso_rmsnorm_];
		[enc setBuffer:x offset:0 atIndex:0];
		[enc setBuffer:w offset:0 atIndex:1];
		[enc setBuffer:out offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];

		const NSUInteger tg = (dim <= 128u) ? 128u : 256u;
		[enc dispatchThreadgroups:MTLSizeMake(n_rows, 1u, 1u)
		    threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
	}

	void encode_rmsnorm_unit(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> buf,
	                         uint32_t n_rows, uint32_t dim, float eps) const
	{
		if (n_rows == 0u || dim == 0u)
			return;
		RmsNormParams p{};
		p.n_rows = n_rows;
		p.dim = dim;
		p.eps = eps;
		p.x_elem_offset = 0u;

		[enc setComputePipelineState:pso_rmsnorm_unit_];
		[enc setBuffer:buf offset:0 atIndex:0];
		[enc setBuffer:buf offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];

		const NSUInteger tg = (dim <= 128u) ? 128u : 256u;
		[enc dispatchThreadgroups:MTLSizeMake(n_rows, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
	}

	void encode_q_attn_temp_scale(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> q_buf,
	                              uint32_t n_tokens, uint32_t n_heads, uint32_t head_dim,
	                              uint32_t pos_base, const uint32_t *batch_positions) const
	{
		const uint32_t total = n_tokens * n_heads * head_dim;
		if (total == 0u || cfg_.attn_temp_scale <= 0.0f ||
		    cfg_.attn_temp_floor_scale <= 0.0f)
			return;
		QAttnTempParams qp{};
		qp.n_tokens = n_tokens;
		qp.n_heads = n_heads;
		qp.head_dim = head_dim;
		qp.pos_base = batch_positions ? 0u : pos_base;
		qp.attn_temp_scale = cfg_.attn_temp_scale;
		qp.attn_temp_floor_scale = cfg_.attn_temp_floor_scale;
		qp.is_batched = batch_positions ? 1u : 0u;
		qp.attn_temp_pos_offset = cfg_.attn_temp_pos_offset;

		[enc setComputePipelineState:pso_q_attn_temp_];
		[enc setBuffer:q_buf offset:0 atIndex:0];
		if (batch_positions) {
			[enc setBytes:batch_positions
				 length:static_cast<NSUInteger>(n_tokens) * sizeof(uint32_t)
				atIndex:1];
		} else {
			[enc setBuffer:dummy_buf_ offset:0 atIndex:1];
		}
		[enc setBytes:&qp length:sizeof(qp) atIndex:2];
		dispatch_1d(enc, pso_q_attn_temp_, total);
	}

	void encode_lora_for_weight(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
	                            size_t x_byte_offset, uint32_t n_tokens, const MetalWeight &w,
	                            id<MTLBuffer> y, size_t y_byte_offset = 0u) const
	{
		const auto sit = weight_slot_keys_.find(&w);
		if (sit == weight_slot_keys_.end())
			return;
		const auto lit = active_lora_by_key_.find(sit->second);
		if (lit == active_lora_by_key_.end() || lit->second.empty())
			return;

		if (pso_lora_proj_a_ == nil || pso_lora_proj_b_ == nil) {
			pending_error_ = true;
			return;
		}

		const uint32_t tok_tgs = (n_tokens + 3u) / 4u;
		for (const ActiveMetalLoraEntry &e : lit->second) {
			const MetalLoraTarget *t = e.target;
			if (!t || t->rank == 0u || t->in_dim == 0u || t->out_dim == 0u ||
			    e.eff_scale == 0.0f) {
				continue;
			}
			const size_t need_tmp =
				static_cast<size_t>(n_tokens) * t->rank * sizeof(float);
			if (lora_tmp_buf_ == nil || lora_tmp_cap_bytes_ < need_tmp) {
				std::fprintf(
					stderr,
					"MetalBackend: lora_tmp_buf_ under-allocated (%zu < %zu)\n",
					lora_tmp_cap_bytes_, need_tmp);
				pending_error_ = true;
				return;
			}

			LoraProjectAParams pa{};
			pa.x_byte_offset = static_cast<uint64_t>(x_byte_offset);
			pa.in_dim = t->in_dim;
			pa.rank = t->rank;
			pa.n_tokens = n_tokens;

			[enc setComputePipelineState:pso_lora_proj_a_];
			[enc setBuffer:x offset:0 atIndex:0];
			[enc setBuffer:t->a_buf offset:0 atIndex:1];
			[enc setBuffer:lora_tmp_buf_ offset:0 atIndex:2];
			[enc setBytes:&pa length:sizeof(pa) atIndex:3];
			[enc dispatchThreadgroups:MTLSizeMake((t->rank + 3u) / 4u, tok_tgs, 1u)
				threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

			LoraProjectBParams pb{};
			pb.y_byte_offset = static_cast<uint64_t>(y_byte_offset);
			pb.out_stride = w.R;
			pb.out_offset = t->out_offset;
			pb.out_dim = t->out_dim;
			pb.rank = t->rank;
			pb.n_tokens = n_tokens;
			pb.eff_scale = e.eff_scale;

			[enc setComputePipelineState:pso_lora_proj_b_];
			[enc setBuffer:lora_tmp_buf_ offset:0 atIndex:0];
			[enc setBuffer:t->b_buf offset:0 atIndex:1];
			[enc setBuffer:y offset:0 atIndex:2];
			[enc setBytes:&pb length:sizeof(pb) atIndex:3];
			[enc dispatchThreadgroups:MTLSizeMake((t->out_dim + 3u) / 4u, tok_tgs, 1u)
				threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		}
	}

	void encode_matmul(id<MTLComputeCommandEncoder> enc,
			   id<MTLBuffer> x,
			   uint32_t n_tokens,
			   const MetalWeight &w,
			   id<MTLBuffer> bias,
			   id<MTLBuffer> y,
			   size_t x_byte_offset = 0u) const
	{
		int rc = quant_reg_.encode_matmul(enc, x, x_byte_offset, n_tokens, w,
						  bias, dummy_buf_, y, matmul_path_);
		if (rc != 0) {
			std::fprintf(stderr,
				     "MetalBackend: encode_matmul failed (rc=%d, fmt=%u, type=%u)\n",
				     rc, static_cast<unsigned>(w.format), static_cast<unsigned>(w.type));
			pending_error_ = true;
			return;
		}
		if (!active_lora_by_key_.empty() && n_tokens > 0u)
			encode_lora_for_weight(enc, x, x_byte_offset, n_tokens, w, y);
	}

	void encode_add_residual(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> h,
	                         id<MTLBuffer> delta, uint32_t count,
	                         NSUInteger h_byte_offset = 0u) const
	{
		ElemParams p{count};
		[enc setComputePipelineState:pso_add_res_];
		[enc setBuffer:h offset:h_byte_offset atIndex:0];
		[enc setBuffer:delta offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		dispatch_1d(enc, pso_add_res_, count);
	}

	void encode_copy_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, id<MTLBuffer> dst,
	                     uint32_t count, NSUInteger src_byte_offset = 0u,
	                     NSUInteger dst_byte_offset = 0u) const
	{
		if (count == 0u)
			return;
		ElemParams p{count};
		[enc setComputePipelineState:pso_copy_f32_];
		[enc setBuffer:src offset:src_byte_offset atIndex:0];
		[enc setBuffer:dst offset:dst_byte_offset atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		dispatch_1d(enc, pso_copy_f32_, count);
	}

	void encode_zero_f32(id<MTLComputeCommandEncoder> enc,
			     id<MTLBuffer> dst,
			     uint32_t count) const
	{
		ElemParams p{count};
		[enc setComputePipelineState:pso_zero_f32_];
		[enc setBuffer:dst offset:0 atIndex:0];
		[enc setBytes:&p length:sizeof(p) atIndex:1];
		dispatch_1d(enc, pso_zero_f32_, count);
	}

	/* ------------------------------------------------------------------ */
	/* mHC encoding helpers                                               */
	/* ------------------------------------------------------------------ */

	void encode_mhc_pre_mix(id<MTLComputeCommandEncoder> enc,
				id<MTLBuffer> res_hc,
				uint32_t x_elem_offset,
				const MetalMhcWeights &hc,
				uint32_t n_tokens,
				id<MTLBuffer> mixed_out,
				id<MTLBuffer> inject_out) const
	{
		/* 1. Per-stream RMSNorm -> mhc_xn_buf_ [n_tokens, hc_mult, d_model] */
		{
			MhcRmsNormParams np{};
			np.n_tokens      = n_tokens;
			np.hc_mult       = cfg_.hc_mult;
			np.d_model       = cfg_.d_model;
			np.eps           = cfg_.rms_eps;
			np.x_elem_offset = x_elem_offset;

			[enc setComputePipelineState:pso_mhc_rmsnorm_];
			[enc setBuffer:res_hc offset:0 atIndex:0];
			[enc setBuffer:hc.norm_w offset:0 atIndex:1];
			[enc setBuffer:mhc_xn_buf_ offset:0 atIndex:2];
			[enc setBytes:&np length:sizeof(np) atIndex:3];
			const NSUInteger tg = (cfg_.d_model <= 128u) ? 128u : 256u;
			[enc dispatchThreadgroups:MTLSizeMake(n_tokens * cfg_.hc_mult, 1u, 1u)
			    threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
		}

		/* 2. Low-rank down (+ optional inject) projection -> scale 1/hc -> SiLU */
		if (hc.is_fused) {
			encode_matmul(enc, mhc_xn_buf_, n_tokens, hc.down_inject, nil, mhc_di_buf_);
			MhcScaleSiluParams sp{};
			sp.n_tokens   = n_tokens;
			sp.low_rank   = hc.low_rank;
			sp.hc_mult    = cfg_.hc_mult;
			sp.is_fused   = 1u;
			sp.has_inject = (inject_out != nil) ? 1u : 0u;

			[enc setComputePipelineState:pso_mhc_split_silu_];
			[enc setBuffer:mhc_di_buf_ offset:0 atIndex:0];
			[enc setBuffer:mhc_lo_buf_ offset:0 atIndex:1];
			[enc setBuffer:(inject_out != nil ? inject_out : mhc_inject_buf_) offset:0 atIndex:2];
			[enc setBytes:&sp length:sizeof(sp) atIndex:3];
			dispatch_1d(enc, pso_mhc_split_silu_, n_tokens * (hc.low_rank + cfg_.hc_mult));
		} else {
			encode_matmul(enc, mhc_xn_buf_, n_tokens, hc.down, nil, mhc_lo_buf_);
			const bool has_inj = (inject_out != nil && hc.inject.valid());
			if (has_inj)
				encode_matmul(enc, mhc_xn_buf_, n_tokens, hc.inject, nil, inject_out);

			MhcScaleSiluParams sp{};
			sp.n_tokens   = n_tokens;
			sp.low_rank   = hc.low_rank;
			sp.hc_mult    = cfg_.hc_mult;
			sp.is_fused   = 0u;
			sp.has_inject = has_inj ? 1u : 0u;

			[enc setComputePipelineState:pso_mhc_split_silu_];
			[enc setBuffer:dummy_buf_ offset:0 atIndex:0];
			[enc setBuffer:mhc_lo_buf_ offset:0 atIndex:1];
			[enc setBuffer:(has_inj ? inject_out : dummy_buf_) offset:0 atIndex:2];
			[enc setBytes:&sp length:sizeof(sp) atIndex:3];
			dispatch_1d(enc, pso_mhc_split_silu_,
				    n_tokens * (hc.low_rank + (has_inj ? cfg_.hc_mult : 0u)));
		}

		/* 3. Up projection -> mhc_gate_buf_ [n_tokens, hc_mult, d_model] */
		encode_matmul(enc, mhc_lo_buf_, n_tokens, hc.up, nil, mhc_gate_buf_);

		/* 4. Gated stream mix -> mixed_out [n_tokens, d_model] */
		{
			MhcMixGatedParams mp{n_tokens, cfg_.hc_mult, cfg_.d_model};
			[enc setComputePipelineState:pso_mhc_mix_gated_];
			[enc setBuffer:mhc_xn_buf_ offset:0 atIndex:0];
			[enc setBuffer:mhc_gate_buf_ offset:0 atIndex:1];
			[enc setBuffer:mixed_out offset:0 atIndex:2];
			[enc setBytes:&mp length:sizeof(mp) atIndex:3];
			dispatch_1d(enc, pso_mhc_mix_gated_, n_tokens * cfg_.d_model);
		}
	}

	void encode_mhc_post_combine(id<MTLComputeCommandEncoder> enc,
				     id<MTLBuffer> res_hc,
				     id<MTLBuffer> block_out,
				     id<MTLBuffer> inject,
				     uint32_t n_tokens) const
	{
		MhcCombineParams cp{n_tokens, cfg_.hc_mult, cfg_.d_model};
		[enc setComputePipelineState:pso_mhc_combine_];
		[enc setBuffer:res_hc offset:0 atIndex:0];
		[enc setBuffer:block_out offset:0 atIndex:1];
		[enc setBuffer:inject offset:0 atIndex:2];
		[enc setBytes:&cp length:sizeof(cp) atIndex:3];
		dispatch_1d(enc, pso_mhc_combine_, n_tokens * cfg_.residual_dim());
	}

	/*
	 * GLM-5.3 generalized mHC pre-mix of one sub-layer site: the branch input x_norm_buf_ [n][d_model] (stream collapse by the
	 * pre gates, then the layer's RMSNorm) and the post / comb record in glm5_inject_buf_ for the matching post-mix.
	 */
	void encode_glm5_mhc_pre(id<MTLComputeCommandEncoder> enc,
				 const MetalGlm5Hc &hc,
				 id<MTLBuffer> norm_w,
				 uint32_t n_tokens) const
	{
		Glm5MhcPreParams p{};
		p.n_tokens       = n_tokens;
		p.hc             = cfg_.hc_mult;
		p.dim            = cfg_.d_model;
		p.sinkhorn_iters = cfg_.glm5.sinkhorn_iters;
		p.eps            = cfg_.glm5.hc_eps;
		p.rms_eps        = cfg_.rms_eps;
		p.scale_pre      = hc.scale[0];
		p.scale_post     = hc.scale[1];
		p.scale_comb     = hc.scale[2];
		[enc setComputePipelineState:pso_glm5_mhc_pre_];
		[enc setBuffer:hidden_buf_ offset:0 atIndex:0];
		[enc setBuffer:hc.fn offset:0 atIndex:1];
		[enc setBuffer:hc.base offset:0 atIndex:2];
		[enc setBuffer:norm_w offset:0 atIndex:3];
		[enc setBuffer:x_norm_buf_ offset:0 atIndex:4];
		[enc setBuffer:glm5_inject_buf_ offset:0 atIndex:5];
		[enc setBytes:&p length:sizeof(p) atIndex:6];
		[enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1u, 1u)
		    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	/* hidden[t][s] = post[s] * branch[t] + sum_j comb[j][s] * hidden[t][j], in place, from the record of the matching pre-mix. */
	void encode_glm5_mhc_post(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> branch, uint32_t n_tokens) const
	{
		Glm5MhcPostParams p{};
		p.n_tokens = n_tokens;
		p.hc       = cfg_.hc_mult;
		p.dim      = cfg_.d_model;
		[enc setComputePipelineState:pso_glm5_mhc_post_];
		[enc setBuffer:hidden_buf_ offset:0 atIndex:0];
		[enc setBuffer:branch offset:0 atIndex:1];
		[enc setBuffer:glm5_inject_buf_ offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];
		dispatch_1d(enc, pso_glm5_mhc_post_, n_tokens * cfg_.d_model);
	}

	/* GLM-5.3 output head: the mean of the hc streams of n_rows rows starting at stream row x_row, RMS-normalized into out. */
	void encode_glm5_head_norm(id<MTLComputeCommandEncoder> enc, uint32_t x_row, uint32_t n_rows, id<MTLBuffer> out) const
	{
		MhcBroadcastParams mp{n_rows, cfg_.hc_mult, cfg_.d_model};
		[enc setComputePipelineState:pso_mhc_mean_collapse_];
		[enc setBuffer:hidden_buf_ offset:static_cast<NSUInteger>(x_row) * cfg_.residual_dim() * sizeof(float) atIndex:0];
		[enc setBuffer:out offset:0 atIndex:1];
		[enc setBytes:&mp length:sizeof(mp) atIndex:2];
		dispatch_1d(enc, pso_mhc_mean_collapse_, n_rows * cfg_.d_model);
		encode_rmsnorm(enc, out, 0u, output_norm_w_, out, n_rows, cfg_.d_model, cfg_.rms_eps);
	}

	/* ------------------------------------------------------------------ */
	/* PLE encoding helper                                                */
	/* ------------------------------------------------------------------ */

	void encode_ple_block_slice(id<MTLComputeCommandEncoder> enc,
				    const MetalLayerWeights &lw,
				    MetalLayerState &st,
				    const SlotBatchSpec &spec,
				    uint32_t n_tokens,
				    uint32_t emb_tok_off,
				    uint32_t hidden_tok_off,
				    uint32_t batch_item_idx) const
	{
		const size_t emb_dim = static_cast<size_t>(cfg_.ple_n_heads) * cfg_.ple_head_dim;
		const size_t layer_byte_off = (static_cast<size_t>(lw.ple_layer_idx) *
					       static_cast<size_t>(scratch_tokens_) +
					       static_cast<size_t>(emb_tok_off)) *
					      emb_dim * sizeof(float);
		const NSUInteger hid_byte_off =
			static_cast<NSUInteger>(hidden_tok_off) * cfg_.residual_dim() * sizeof(float);

		encode_matmul(enc, ple_emb_buf_, n_tokens, lw.ple_key,   nil, ple_key_buf_, layer_byte_off);
		encode_matmul(enc, ple_emb_buf_, n_tokens, lw.ple_value, nil, ple_val_buf_, layer_byte_off);

		/* Grouped RMSNorm + signed-sqrt sigmoid gate * ple_value -> ple_gated_buf_ */
		{
			PleGateValueParams gp{};
			gp.n_tokens          = n_tokens;
			gp.hc_mult           = cfg_.hc_mult;
			gp.d_model           = cfg_.d_model;
			gp.n_groups          = lw.ple_n_groups;
			gp.key_streams       = lw.ple_key_streams;
			gp.has_k_norm        = (lw.ple_key_norm_w != nil) ? 1u : 0u;
			gp.has_h_norm        = (lw.ple_hidden_norm_w != nil) ? 1u : 0u;
			gp.k_norm_per_stream = lw.ple_k_norm_per_stream ? 1u : 0u;
			gp.h_norm_per_stream = lw.ple_h_norm_per_stream ? 1u : 0u;
			gp.eps               = cfg_.rms_eps;

			[enc setComputePipelineState:pso_ple_gate_value_];
			[enc setBuffer:ple_key_buf_ offset:0 atIndex:0];
			[enc setBuffer:ple_val_buf_ offset:0 atIndex:1];
			[enc setBuffer:hidden_buf_ offset:hid_byte_off atIndex:2];
			[enc setBuffer:(lw.ple_key_norm_w != nil ? lw.ple_key_norm_w : dummy_buf_) offset:0 atIndex:3];
			[enc setBuffer:(lw.ple_hidden_norm_w != nil ? lw.ple_hidden_norm_w : dummy_buf_) offset:0 atIndex:4];
			[enc setBuffer:ple_gated_buf_ offset:0 atIndex:5];
			[enc setBytes:&gp length:sizeof(gp) atIndex:6];

			const uint32_t gdim = cfg_.d_model / lw.ple_n_groups;
			const NSUInteger tg = (gdim <= 128u) ? 128u : 256u;
			[enc dispatchThreadgroups:MTLSizeMake(cfg_.hc_mult * lw.ple_n_groups, n_tokens, 1u)
			    threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
		}

		if (lw.ple_conv1d_w != nil && cfg_.ple_conv_kernel > 0u) {
			const uint32_t conv_ch = lw.ple_conv_streams * cfg_.d_model;
			id<MTLBuffer> conv_in = ple_gated_buf_;
			if (lw.ple_conv_streams == 1u && cfg_.hc_mult > 1u) {
				MhcBroadcastParams mp{n_tokens, cfg_.hc_mult, cfg_.d_model};
				[enc setComputePipelineState:pso_mhc_mean_collapse_];
				[enc setBuffer:ple_gated_buf_ offset:0 atIndex:0];
				[enc setBuffer:ple_val_buf_ offset:0 atIndex:1];
				[enc setBytes:&mp length:sizeof(mp) atIndex:2];
				dispatch_1d(enc, pso_mhc_mean_collapse_, n_tokens * cfg_.d_model);
				conv_in = ple_val_buf_;
			}
			if (lw.ple_conv_norm_w != nil) {
				if (lw.ple_c_norm_per_stream && lw.ple_conv_streams > 1u) {
					MhcRmsNormParams np{};
					np.n_tokens      = n_tokens;
					np.hc_mult       = cfg_.hc_mult;
					np.d_model       = cfg_.d_model;
					np.eps           = cfg_.rms_eps;
					np.x_elem_offset = 0u;
					[enc setComputePipelineState:pso_mhc_rmsnorm_];
					[enc setBuffer:conv_in offset:0 atIndex:0];
					[enc setBuffer:lw.ple_conv_norm_w offset:0 atIndex:1];
					[enc setBuffer:ple_key_buf_ offset:0 atIndex:2];
					[enc setBytes:&np length:sizeof(np) atIndex:3];
					const NSUInteger tg = (cfg_.d_model <= 128u) ? 128u : 256u;
					[enc dispatchThreadgroups:MTLSizeMake(n_tokens * cfg_.hc_mult, 1u, 1u)
					    threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
				} else {
					encode_rmsnorm(enc, conv_in, 0u, lw.ple_conv_norm_w, ple_key_buf_,
						       n_tokens * lw.ple_conv_streams, cfg_.d_model, cfg_.rms_eps);
				}
				conv_in = ple_key_buf_;
			}

			auto dispatch_ple_conv = [&](NSUInteger io_off, uint32_t sid, uint32_t nt, bool rec_hist) {
				const NSUInteger st_off = static_cast<NSUInteger>(sid) * st.ple_conv_bytes;
				PleConvParams cp{};
				cp.n_tokens         = nt;
				cp.channels         = conv_ch;
				cp.conv_k           = cfg_.ple_conv_kernel;
				cp.dilation         = std::max<uint32_t>(1u, cfg_.ple_ngram_size);
				cp.record_history   = rec_hist ? 1u : 0u;
				cp.max_hist_slots   = rec_hist ? rec_history_max_slots_ : 0u;
				cp.hist_slot_offset = rec_hist ? st.hist_ple_cursor : 0u;

				[enc setComputePipelineState:pso_ple_conv1d_];
				[enc setBuffer:conv_in offset:io_off atIndex:0];
				[enc setBuffer:lw.ple_conv1d_w offset:0 atIndex:1];
				[enc setBuffer:(st.ple_conv_state != nil ? st.ple_conv_state : dummy_buf_)
					offset:(st.ple_conv_state != nil ? st_off : 0u) atIndex:2];
				[enc setBuffer:ple_conv_out_buf_ offset:io_off atIndex:3];
				[enc setBytes:&cp length:sizeof(cp) atIndex:4];
				[enc setBuffer:(rec_hist ? st.hist_ple_conv : dummy_buf_) offset:0 atIndex:5];
				dispatch_1d(enc, pso_ple_conv1d_, conv_ch);
			};

			if (spec.is_batched()) {
				if (n_tokens == 1u) {
					dispatch_ple_conv(0u, spec.batch_slot_ids[batch_item_idx], 1u, false);
				} else {
					for (uint32_t i = 0u; i < n_tokens; i++) {
						const NSUInteger io_off = static_cast<NSUInteger>(i) * conv_ch * sizeof(float);
						dispatch_ple_conv(io_off, spec.batch_slot_ids[i], 1u, false);
					}
				}
			} else {
				const bool rec_hist = (spec.slot_id == 0u && rec_history_enabled_ && st.hist_ple_conv != nil);
				dispatch_ple_conv(0u, spec.slot_id, n_tokens, rec_hist);
				if (rec_hist)
					st.hist_ple_cursor += n_tokens;
			}

			PleAddParams ap{n_tokens, cfg_.hc_mult, cfg_.d_model, lw.ple_conv_streams};
			[enc setComputePipelineState:pso_ple_add_res_];
			[enc setBuffer:hidden_buf_ offset:hid_byte_off atIndex:0];
			[enc setBuffer:ple_gated_buf_ offset:0 atIndex:1];
			[enc setBuffer:ple_conv_out_buf_ offset:0 atIndex:2];
			[enc setBytes:&ap length:sizeof(ap) atIndex:3];
			dispatch_1d(enc, pso_ple_add_res_, n_tokens * cfg_.residual_dim());
		} else {
			const uint32_t count = n_tokens * cfg_.residual_dim();
			ElemParams ep{count};
			[enc setComputePipelineState:pso_add_res_];
			[enc setBuffer:hidden_buf_ offset:hid_byte_off atIndex:0];
			[enc setBuffer:ple_gated_buf_ offset:0 atIndex:1];
			[enc setBytes:&ep length:sizeof(ep) atIndex:2];
			dispatch_1d(enc, pso_add_res_, count);
		}
	}

	void encode_ple_block_impl(id<MTLComputeCommandEncoder> enc,
				   const MetalLayerWeights &lw,
				   MetalLayerState &st,
				   const SlotBatchSpec &spec) const
	{
		if (!spec.is_batched()) {
			if (scope_disable_lookup_slot())
				return;
			encode_ple_block_slice(enc, lw, st, spec, spec.n_tokens, 0u, 0u, 0u);
			return;
		}
		bool any_disabled = false;
		bool any_enabled  = false;
		for (uint32_t i = 0u; i < spec.n_tokens; i++) {
			if (scope_disable_lookup_item(i))
				any_disabled = true;
			else
				any_enabled = true;
		}
		if (!any_enabled)
			return;
		if (!any_disabled) {
			encode_ple_block_slice(enc, lw, st, spec, spec.n_tokens, 0u, 0u, 0u);
			return;
		}
		for (uint32_t i = 0u; i < spec.n_tokens; i++) {
			if (!scope_disable_lookup_item(i))
				encode_ple_block_slice(enc, lw, st, spec, 1u, i, i, i);
		}
	}

	/* ------------------------------------------------------------------ */
	/* FullAttention (+ QSA) & LinearAttention sublayers                  */
	/* ------------------------------------------------------------------ */

	void encode_qsa_pool_range(id<MTLComputeCommandEncoder> enc,
				   const MetalLayerWeights &lw,
				   MetalLayerState &st,
				   uint32_t b_start,
				   uint32_t b_end,
				   uint32_t slot_id = 0u) const
	{
		if (b_end <= b_start || !lw.has_qsa)
			return;
		const uint32_t idx_hd = cfg_.indexer_head_dim;
		const uint32_t idx_rdim = (cfg_.rotary_dim > 0u && cfg_.rotary_dim < idx_hd)
					  ? cfg_.rotary_dim : idx_hd;
		QsaPoolParams pp{};
		pp.b_start    = b_start;
		pp.n_blocks   = b_end - b_start;
		pp.kpool      = lw.qsa_kpool;
		pp.idx_dim    = idx_hd;
		pp.idx_rdim   = idx_rdim;
		pp.has_norm   = (lw.idx_k_norm_w != nil) ? 1u : 0u;
		pp.eps        = cfg_.rms_eps;
		pp.rope_theta = cfg_.rope_theta;

		[enc setComputePipelineState:pso_qsa_pool_];
		[enc setBuffer:st.idx_k_raw offset:static_cast<NSUInteger>(slot_id) * st.idx_k_raw_bytes atIndex:0];
		[enc setBuffer:(lw.idx_k_norm_w != nil ? lw.idx_k_norm_w : dummy_buf_) offset:0 atIndex:1];
		[enc setBuffer:st.idx_k_pool offset:static_cast<NSUInteger>(slot_id) * st.idx_k_pool_bytes atIndex:2];
		[enc setBytes:&pp length:sizeof(pp) atIndex:3];
		const size_t tg_bytes = align16(static_cast<size_t>(cfg_.indexer_head_dim) * sizeof(float));
		[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(tg_bytes) atIndex:0];
		const NSUInteger tg = (cfg_.indexer_head_dim <= 128u) ? 128u : 256u;
		[enc dispatchThreadgroups:MTLSizeMake(pp.n_blocks, 1u, 1u)
		    threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
	}

	bool should_run_qsa_sparse(const MetalLayerWeights &lw, uint32_t end_pos) const
	{
		return cfg_.indexer_top_k > 0u && lw.qsa_kpool > 0u &&
		       cfg_.indexer_top_k >= lw.qsa_kpool &&
		       end_pos > cfg_.indexer_top_k;
	}

	/* 3D MRoPE for an explicit prefill chunk: pair i rotates by pending_mrope_buf_[t * 3 + axis_lut[i]]. */
	void encode_rope_mrope(id<MTLComputeCommandEncoder> enc,
			       id<MTLBuffer> vec,
			       uint32_t n_tokens,
			       uint32_t n_heads,
			       uint32_t head_dim,
			       uint32_t rotary_dim,
			       id<MTLBuffer> inv_freq,
			       float mscale) const
	{
		if (rotary_dim < 2u || inv_freq == nil)
			return;
		RopeMropeParams rp{};
		rp.n_tokens   = n_tokens;
		rp.n_heads    = n_heads;
		rp.head_dim   = head_dim;
		rp.rotary_dim = rotary_dim;
		rp.mscale     = mscale;
		rp.rope_neox  = cfg_.rope_neox ? 1u : 0u;
		[enc setComputePipelineState:pso_rope_mrope_];
		[enc setBuffer:vec offset:0 atIndex:0];
		[enc setBuffer:inv_freq offset:0 atIndex:1];
		[enc setBuffer:pending_mrope_buf_ offset:0 atIndex:2];
		[enc setBuffer:mrope_axis_lut_buf_ offset:0 atIndex:3];
		[enc setBytes:&rp length:sizeof(rp) atIndex:4];
		dispatch_1d(enc, pso_rope_mrope_, n_tokens * n_heads * (rotary_dim >> 1));
	}

	void encode_rope(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> vec, uint32_t n_tokens,
	                 uint32_t n_heads, uint32_t head_dim, uint32_t rotary_dim, uint32_t pos,
	                 const uint32_t *batch_positions, bool rope_neox, id<MTLBuffer> inv_freq,
	                 float mscale) const
	{
		if (rotary_dim < 2u || inv_freq == nil)
			return;
		const uint32_t total = n_tokens * n_heads * (rotary_dim >> 1);
		RopeParams rp{};
		rp.n_tokens   = n_tokens;
		rp.n_heads    = n_heads;
		rp.head_dim   = head_dim;
		rp.rotary_dim = rotary_dim;
		rp.pos        = batch_positions ? 0u : pos;
		rp.mscale = mscale;
		rp.rope_neox  = rope_neox ? 1u : 0u;

		if (batch_positions) {
			/* setBytes is capped at 4 KiB: dispatch 1024-token chunks over offset views of vec. */
			constexpr uint32_t kChunk = 1024u;
			[enc setComputePipelineState:pso_rope_batched_];
			[enc setBuffer:inv_freq offset:0 atIndex:2];
			for (uint32_t t0 = 0u; t0 < n_tokens; t0 += kChunk) {
				const uint32_t m = std::min(kChunk, n_tokens - t0);
				RopeParams crp = rp;
				crp.n_tokens   = m;
				[enc setBuffer:vec
					offset:static_cast<NSUInteger>(t0) * n_heads * head_dim * sizeof(float)
					atIndex:0];
				[enc setBytes:batch_positions + t0
					length:static_cast<NSUInteger>(m) * sizeof(uint32_t)
					atIndex:1];
				[enc setBytes:&crp length:sizeof(crp) atIndex:3];
				dispatch_1d(enc, pso_rope_batched_, m * n_heads * (rotary_dim >> 1));
			}
		} else {
			[enc setComputePipelineState:pso_rope_];
			[enc setBuffer:vec offset:0 atIndex:0];
			[enc setBuffer:inv_freq offset:0 atIndex:1];
			[enc setBytes:&rp length:sizeof(rp) atIndex:2];
			dispatch_1d(enc, pso_rope_, total);
		}
	}

	bool range_has_full_attn(uint32_t layer_start, uint32_t layer_end) const
	{
		if (!state_coord_.has_paged_kv())
			return false;
		for (uint32_t l = layer_start; l < layer_end; l++) {
			const size_t idx = l - layer_start_;
			if (layer_kind_has_kv(layers_[idx].kind) && cfg_.layer_owns_kv(l) &&
			    state_coord_.layer_swa_ring_blocks(idx) == 0u)
				return true;
		}
		return false;
	}

	static uint32_t batched_n_tokens_for_guard(const SlotBatchSpec &spec)
	{
		if (!spec.is_batched())
			return spec.n_tokens;
		if (spec.n_tokens == 0u)
			return 0u;
		uint32_t max_run = 1u;
		uint32_t cur_run = 1u;
		for (uint32_t i = 1u; i < spec.n_tokens; i++) {
			if (spec.batch_slot_ids[i] == spec.batch_slot_ids[i - 1u]) {
				cur_run++;
				if (cur_run > max_run)
					max_run = cur_run;
			} else {
				cur_run = 1u;
			}
		}
		return max_run;
	}

	/* Block table binding; pure-SWA models own no paged pool, so ring layers bind the dummy buffer. */
	id<MTLBuffer> bt_buf() const
	{
		return (block_table_buf_ != nil) ? block_table_buf_ : dummy_buf_;
	}

	/* Rejects a prefill chunk whose span exceeds an owned SWA ring (checked before any KV write). */
	int validate_swa_ring_chunk(uint32_t layer_start, uint32_t layer_end,
	                            uint32_t n_tokens) const
	{
		if (!state_coord_.has_swa_ring() || n_tokens == 0u || max_seq_len_ == 0u)
			return 0;
		const uint32_t max_blocks = KvBlockPool::blocks_for_tokens(max_seq_len_);
		for (uint32_t l = layer_start; l < layer_end; l++) {
			const size_t idx = l - layer_start_;
			if (idx >= states_.size())
				continue;
			const auto &st = states_[idx];
			if (st.ring_blocks == 0u || st.sliding_window == 0u ||
			    st.ring_blocks >= max_blocks)
				continue;
			if (KvBlockPool::swa_ring_blocks_for(st.sliding_window, max_seq_len_,
			                                     n_tokens) > st.ring_blocks)
				return -EINVAL;
		}
		return 0;
	}

	int ensure_writable_spec_kv_blocks(const SlotBatchSpec &spec)
	{
		if (!state_coord_.has_paged_kv() || spec.n_tokens == 0u)
			return 0;
		if (!spec.is_batched())
			return state_coord_.ensure_writable_slot_blocks(spec.slot_id, spec.pos, spec.n_tokens);
		std::vector<BatchItem> items(spec.n_tokens);
		for (uint32_t i = 0u; i < spec.n_tokens; i++) {
			items[i].slot_id = spec.batch_slot_ids[i];
			items[i].pos     = spec.batch_positions[i];
		}
		return state_coord_.ensure_writable_batch_blocks(items.data(), spec.n_tokens);
	}

	int sync_block_tables()
	{
		auto &pool = state_coord_.kv_pool();
		if (!state_coord_.has_paged_kv() || !pool.any_dirty())
			return 0;
		if (block_table_buf_ == nil)
			return -EINVAL;
		int rc = sync();
		if (rc != 0)
			return rc;
		auto *dst = static_cast<uint32_t *>([block_table_buf_ contents]);
		const uint32_t *src = pool.block_table_data();
		const uint32_t stride = pool.max_blocks_per_slot();
		for (uint32_t s = 0u; s < pool.max_slots(); s++) {
			uint32_t lo = 0u, hi = 0u;
			if (pool.slot_dirty_range(s, lo, hi)) {
				const size_t off = static_cast<size_t>(s) * stride + lo;
				std::memcpy(dst + off, src + off,
					    static_cast<size_t>(hi - lo) * sizeof(uint32_t));
			}
		}
		pool.clear_dirty();
		return 0;
	}

	uint32_t choose_split_k(uint32_t max_seq, uint32_t n_heads, uint32_t n_items) const
	{
		if (max_seq < kSplitKMinSeq || n_heads == 0u || n_items == 0u)
			return 1u;
		if (splitk_o_buf_ == nil || splitk_ml_buf_ == nil || n_items > splitk_cap_items_)
			return 1u;
		const uint64_t wg = static_cast<uint64_t>(n_heads) * n_items;
		if (wg >= kMetalTargetWg)
			return 1u;
		const uint32_t want   = static_cast<uint32_t>((kMetalTargetWg + wg - 1u) / wg);
		const uint32_t by_seq = max_seq / 256u;
		const uint32_t raw    = std::min(want, by_seq);
		return std::clamp(raw, 2u, kMaxSplitK);
	}

	void encode_gqa_dense_attn(id<MTLComputeCommandEncoder> enc,
				   const MetalLayerWeights &lw,
				   const MetalLayerState &st,
				   id<MTLBuffer> q_active,
				   NSUInteger q_off,
				   uint32_t n_tokens,
				   uint32_t pos,
				   uint32_t slot_id) const
	{
		const uint32_t nh   = cfg_.n_heads;
		const uint32_t nkvh = lw.n_kv_heads;
		const uint32_t hd = lw.head_dim;
		const NSUInteger kv_off = static_cast<NSUInteger>(slot_id) * st.kv_bytes;

		AttnParams ap{};
		ap.n_tokens        = n_tokens;
		ap.n_heads         = nh;
		ap.n_kv_heads      = nkvh;
		ap.head_dim        = hd;
		ap.pos             = pos;
		ap.has_output_gate = lw.has_output_gate ? 1u : 0u;
		ap.scale = cfg_.effective_attn_scale();

		[enc setComputePipelineState:pso_gqa_attn_];
		[enc setBuffer:q_active offset:q_off atIndex:0];
		[enc setBuffer:st.k_cache offset:kv_off atIndex:1];
		[enc setBuffer:st.v_cache offset:kv_off atIndex:2];
		[enc setBuffer:(lw.has_output_gate ? gate_buf_ : dummy_buf_)
			offset:(lw.has_output_gate ? q_off : 0u) atIndex:3];
		[enc setBuffer:attn_out_buf_ offset:q_off atIndex:4];
		[enc setBytes:&ap length:sizeof(ap) atIndex:5];
		const size_t tg_bytes = align16(4u * static_cast<size_t>(hd) * sizeof(float));
		[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(tg_bytes) atIndex:0];
		[enc dispatchThreadgroups:MTLSizeMake(nh, n_tokens, 1u)
		    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	void encode_gqa_paged_attn(id<MTLComputeCommandEncoder> enc,
				   const MetalLayerWeights &lw,
				   const MetalLayerState &st,
				   id<MTLBuffer> q_active,
				   NSUInteger q_off,
				   const SlotBatchSpec &spec) const
	{
		const uint32_t nh       = cfg_.n_heads;
		const uint32_t nkvh = lw.n_kv_heads;
		const uint32_t hd = lw.head_dim;
		const uint32_t n_items  = spec.n_tokens;
		const bool     batched  = spec.is_batched();
		const NSUInteger meta_bytes = static_cast<NSUInteger>(n_items) * sizeof(uint32_t);

		uint32_t max_seq = 0u;
		if (batched) {
			for (uint32_t i = 0u; i < n_items; i++)
				max_seq = std::max(max_seq, spec.batch_positions[i] + 1u);
		} else {
			max_seq = spec.pos + n_items;
		}
		const uint32_t eff_seq =
			(st.sliding_window > 0u) ? std::min(max_seq, st.sliding_window) : max_seq;
		const uint32_t n_splits = choose_split_k(eff_seq, nh, n_items);

		AttnPagedParams ap{};
		ap.n_items             = n_items;
		ap.n_heads             = nh;
		ap.n_kv_heads          = nkvh;
		ap.head_dim            = hd;
		ap.slot_id             = batched ? 0u : spec.slot_id;
		ap.pos_base            = batched ? 0u : spec.pos;
		ap.max_blocks_per_slot = state_coord_.kv_pool().max_blocks_per_slot();
		ap.kv_type_k           = static_cast<uint32_t>(state_coord_.kv_type_k());
		ap.kv_type_v           = static_cast<uint32_t>(state_coord_.kv_type_v());
		ap.k_row_bytes = static_cast<uint32_t>(kv_row_bytes(state_coord_.kv_type_k(), hd));
		ap.v_row_bytes = static_cast<uint32_t>(kv_row_bytes(state_coord_.kv_type_v(), hd));
		ap.has_output_gate     = lw.has_output_gate ? 1u : 0u;
		ap.is_batched          = batched ? 1u : 0u;
		ap.n_splits            = n_splits;
		ap.scale = cfg_.effective_attn_scale();
		ap.attn_logit_softcap = cfg_.attn_logit_softcap;
		ap.sliding_window = st.sliding_window;
		ap.ring_blocks = st.ring_blocks;
		ap.has_attn_sinks = (lw.attn_sinks != nil) ? 1u : 0u;
		ap.swa_is_chunked = cfg_.swa_is_chunked ? 1u : 0u;
		const bool use_bidir = !batched && st.sliding_window > 0u &&
		                       pending_bidir_tokens_ == n_items &&
		                       pending_bidir_buf_ != nil;
		ap.has_bidir_mask = use_bidir ? 1u : 0u;
		id<MTLBuffer> sinks_buf = (lw.attn_sinks != nil) ? lw.attn_sinks : dummy_buf_;
		id<MTLBuffer> bidir_buf = use_bidir ? pending_bidir_buf_ : dummy_buf_;

		const size_t tg_bytes = align16(4u * static_cast<size_t>(hd) * sizeof(float));

		/* Tiled paged FlashAttention (Metal 4 MPP on Apple10 or Metal 3.1 MMA) for single-sequence
		 * prefill. Static threadgroup memory only: no setThreadgroupMemoryLength. */
		if (matmul_path_ != MatmulPath::Scalar && flash_attn_prefill_eligible(n_items, hd, batched)) {
			const bool use_mpp =
				has_metal4_flash_attn_ && (matmul_path_ == MatmulPath::Mpp ||
			                                   matmul_path_ == MatmulPath::Auto);
			if (use_mpp) {
				id<MTLBuffer> sk_o = nil;
				id<MTLBuffer> sk_ml = nil;
				uint64_t sk_cap_item_splits = 0u;
				const uint64_t decode_cap =
					(splitk_o_buf_ != nil && splitk_ml_buf_ != nil)
						? (static_cast<uint64_t>(splitk_cap_items_) *
				                   static_cast<uint64_t>(kMaxSplitK))
						: 0ull;
				const uint64_t flash_cap =
					(flash_splitk_o_buf_ != nil &&
				         flash_splitk_ml_buf_ != nil &&
				         flash_splitk_head_dim_ >= hd)
						? static_cast<uint64_t>(
							  flash_splitk_cap_item_splits_)
						: 0ull;
				if (flash_cap > 0ull && flash_cap >= decode_cap) {
					sk_o = flash_splitk_o_buf_;
					sk_ml = flash_splitk_ml_buf_;
					sk_cap_item_splits = flash_cap;
				} else if (decode_cap > 0ull) {
					sk_o = splitk_o_buf_;
					sk_ml = splitk_ml_buf_;
					sk_cap_item_splits = decode_cap;
				}
				const uint32_t max_splits_by_buf =
					(sk_o != nil && sk_ml != nil && n_items > 0u)
						? static_cast<uint32_t>(std::min<uint64_t>(
							  sk_cap_item_splits /
								  static_cast<uint64_t>(n_items),
							  static_cast<uint64_t>(kMaxSplitK)))
						: 0u;
				const uint32_t flash_splits = choose_flash_split_k(
					eff_seq, nh, n_items, 32u, kMetalTargetWg,
					max_splits_by_buf, kMaxSplitK);
				if (flash_splits >= 2u) {
					ap.n_splits = flash_splits;
					id<MTLComputePipelineState> splitk_pso =
						(hd == 64u) ? pso_gqa_paged_flash_mpp_splitk_d64_
						: (hd == 128u)
							? pso_gqa_paged_flash_mpp_splitk_d128_
							: pso_gqa_paged_flash_mpp_splitk_d256_;
					[enc setComputePipelineState:splitk_pso];
					[enc setBuffer:q_active offset:q_off atIndex:0];
					[enc setBuffer:st.k_pool offset:0 atIndex:1];
					[enc setBuffer:st.v_pool offset:0 atIndex:2];
					[enc setBuffer:bt_buf() offset:0 atIndex:3];
					[enc setBuffer:sk_o offset:0 atIndex:4];
					[enc setBuffer:sk_ml offset:0 atIndex:5];
					[enc setBytes:&ap length:sizeof(ap) atIndex:6];
					[enc setBuffer:bidir_buf offset:0 atIndex:7];
					[enc dispatchThreadgroups:MTLSizeMake(nh,
					                                      (n_items + 31u) / 32u,
					                                      flash_splits)
						threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

					AttnSplitKReduceParams rp{};
					rp.n_items = n_items;
					rp.n_heads = nh;
					rp.head_dim = hd;
					rp.n_splits = flash_splits;
					rp.has_output_gate = lw.has_output_gate ? 1u : 0u;
					rp.kv_type_v =
						static_cast<uint32_t>(state_coord_.kv_type_v());
					rp.has_attn_sinks = (lw.attn_sinks != nil) ? 1u : 0u;

					[enc setComputePipelineState:pso_gqa_splitk_reduce_];
					[enc setBuffer:sk_o offset:0 atIndex:0];
					[enc setBuffer:sk_ml offset:0 atIndex:1];
					[enc setBuffer:(lw.has_output_gate ? gate_buf_ : dummy_buf_)
						offset:(lw.has_output_gate ? q_off : 0u)atIndex:2];
					[enc setBuffer:attn_out_buf_ offset:q_off atIndex:3];
					[enc setBytes:&rp length:sizeof(rp) atIndex:4];
					[enc setBuffer:sinks_buf offset:0 atIndex:5];
					[enc dispatchThreadgroups:MTLSizeMake(nh, n_items, 1u)
						threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
					return;
				}

				const bool use_br64 = flash_attn_mpp_use_br64(hd, nh, n_items);
				const uint32_t tile_br = use_br64 ? 64u : 32u;
				id<MTLComputePipelineState> flash_pso =
					use_br64
						? ((hd == 64u) ? pso_gqa_paged_flash_mpp_br64_d64_
				                               : pso_gqa_paged_flash_mpp_br64_d128_)
						: ((hd == 64u)    ? pso_gqa_paged_flash_mpp_d64_
				                   : (hd == 128u) ? pso_gqa_paged_flash_mpp_d128_
				                                  : pso_gqa_paged_flash_mpp_d256_);
				[enc setComputePipelineState:flash_pso];
				[enc setBuffer:q_active offset:q_off atIndex:0];
				[enc setBuffer:st.k_pool offset:0 atIndex:1];
				[enc setBuffer:st.v_pool offset:0 atIndex:2];
				[enc setBuffer:(lw.has_output_gate ? gate_buf_ : dummy_buf_)
					offset:(lw.has_output_gate ? q_off : 0u)atIndex:3];
				[enc setBuffer:attn_out_buf_ offset:q_off atIndex:4];
				[enc setBuffer:bt_buf() offset:0 atIndex:5];
				[enc setBytes:&ap length:sizeof(ap) atIndex:6];
				[enc setBuffer:sinks_buf offset:0 atIndex:7];
				[enc setBuffer:bidir_buf offset:0 atIndex:8];
				[enc dispatchThreadgroups:MTLSizeMake(nh,
				                                      (n_items + tile_br - 1u) /
				                                              tile_br,
				                                      1u)
					threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
				return;
			}

			id<MTLComputePipelineState> flash_pso =
				(hd == 64u) ? pso_gqa_paged_flash_d64_ :
				(hd == 128u) ? pso_gqa_paged_flash_d128_ : pso_gqa_paged_flash_d256_;
			[enc setComputePipelineState:flash_pso];
			[enc setBuffer:q_active offset:q_off atIndex:0];
			[enc setBuffer:st.k_pool offset:0 atIndex:1];
			[enc setBuffer:st.v_pool offset:0 atIndex:2];
			[enc setBuffer:(lw.has_output_gate ? gate_buf_ : dummy_buf_)
				offset:(lw.has_output_gate ? q_off : 0u) atIndex:3];
			[enc setBuffer:attn_out_buf_ offset:q_off atIndex:4];
			[enc setBuffer:bt_buf() offset:0 atIndex:5];
			[enc setBytes:&ap length:sizeof(ap) atIndex:6];
			[enc setBuffer:sinks_buf offset:0 atIndex:7];
			[enc setBuffer:bidir_buf offset:0 atIndex:8];
			[enc dispatchThreadgroups:MTLSizeMake(nh, (n_items + 31u) / 32u, 1u)
			    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
			return;
		}

		if (n_splits <= 1u) {
			[enc setComputePipelineState:pso_gqa_paged_];
			[enc setBuffer:q_active offset:q_off atIndex:0];
			[enc setBuffer:st.k_pool offset:0 atIndex:1];
			[enc setBuffer:st.v_pool offset:0 atIndex:2];
			[enc setBuffer:(lw.has_output_gate ? gate_buf_ : dummy_buf_)
				offset:(lw.has_output_gate ? q_off : 0u) atIndex:3];
			[enc setBuffer:attn_out_buf_ offset:q_off atIndex:4];
			[enc setBuffer:bt_buf() offset:0 atIndex:5];
			if (batched) {
				[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:6];
				[enc setBytes:spec.batch_positions length:meta_bytes atIndex:7];
			} else {
				[enc setBuffer:dummy_buf_ offset:0 atIndex:6];
				[enc setBuffer:dummy_buf_ offset:0 atIndex:7];
			}
			[enc setBytes:&ap length:sizeof(ap) atIndex:8];
			[enc setBuffer:sinks_buf offset:0 atIndex:9];
			[enc setBuffer:bidir_buf offset:0 atIndex:10];
			[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(tg_bytes) atIndex:0];
			[enc dispatchThreadgroups:MTLSizeMake(nh, n_items, 1u)
			    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
			return;
		}

		/* Pass 1: Split-K FlashDecoding partial softmax */
		[enc setComputePipelineState:pso_gqa_paged_splitk_];
		[enc setBuffer:q_active offset:q_off atIndex:0];
		[enc setBuffer:st.k_pool offset:0 atIndex:1];
		[enc setBuffer:st.v_pool offset:0 atIndex:2];
		[enc setBuffer:bt_buf() offset:0 atIndex:3];
		if (batched) {
			[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:4];
			[enc setBytes:spec.batch_positions length:meta_bytes atIndex:5];
		} else {
			[enc setBuffer:dummy_buf_ offset:0 atIndex:4];
			[enc setBuffer:dummy_buf_ offset:0 atIndex:5];
		}
		[enc setBuffer:splitk_o_buf_ offset:0 atIndex:6];
		[enc setBuffer:splitk_ml_buf_ offset:0 atIndex:7];
		[enc setBytes:&ap length:sizeof(ap) atIndex:8];
		[enc setBuffer:bidir_buf offset:0 atIndex:9];
		[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(tg_bytes) atIndex:0];
		[enc dispatchThreadgroups:MTLSizeMake(nh, n_items, n_splits)
		    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

		/* Pass 2: Log-sum-exp reduction across splits + optional sigmoid(gate) */
		AttnSplitKReduceParams rp{};
		rp.n_items         = n_items;
		rp.n_heads         = nh;
		rp.head_dim        = hd;
		rp.n_splits        = n_splits;
		rp.has_output_gate = lw.has_output_gate ? 1u : 0u;
		rp.kv_type_v       = static_cast<uint32_t>(state_coord_.kv_type_v());
		rp.has_attn_sinks = (lw.attn_sinks != nil) ? 1u : 0u;

		[enc setComputePipelineState:pso_gqa_splitk_reduce_];
		[enc setBuffer:splitk_o_buf_ offset:0 atIndex:0];
		[enc setBuffer:splitk_ml_buf_ offset:0 atIndex:1];
		[enc setBuffer:(lw.has_output_gate ? gate_buf_ : dummy_buf_)
			offset:(lw.has_output_gate ? q_off : 0u) atIndex:2];
		[enc setBuffer:attn_out_buf_ offset:q_off atIndex:3];
		[enc setBytes:&rp length:sizeof(rp) atIndex:4];
		[enc setBuffer:sinks_buf offset:0 atIndex:5];
		[enc dispatchThreadgroups:MTLSizeMake(nh, n_items, 1u)
		    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	void encode_qsa_sparse_attn(id<MTLComputeCommandEncoder> enc,
				    const MetalLayerWeights &lw,
				    const MetalLayerState &st,
				    id<MTLBuffer> q_active,
				    NSUInteger q_off,
				    NSUInteger qsa_q_off,
				    uint32_t n_tokens,
				    uint32_t pos,
				    uint32_t slot_id) const
	{
		const uint32_t nh     = cfg_.n_heads;
		const uint32_t nkvh   = cfg_.n_kv_heads;
		const uint32_t hd     = cfg_.head_dim;
		const uint32_t idx_nh = cfg_.indexer_n_heads;
		const uint32_t idx_hd = cfg_.indexer_head_dim;
		const uint32_t max_blk = std::max<uint32_t>(1u, max_seq_len_ / lw.qsa_kpool);
		const uint32_t n_sel   = std::max<uint32_t>(1u, cfg_.indexer_top_k / lw.qsa_kpool);
		const NSUInteger pool_off = static_cast<NSUInteger>(slot_id) * st.idx_k_pool_bytes;

		QsaSelectParams sp{};
		sp.n_tokens        = n_tokens;
		sp.pos             = pos;
		sp.kpool           = lw.qsa_kpool;
		sp.top_k_tok       = cfg_.indexer_top_k;
		sp.n_select_blocks = n_sel;
		sp.max_blocks      = max_blk;
		sp.idx_n_heads     = idx_nh;
		sp.idx_dim         = idx_hd;
		sp.scale           = 1.0f / std::sqrtf(static_cast<float>(idx_hd));

		[enc setComputePipelineState:pso_qsa_select_];
		[enc setBuffer:qsa_q_buf_ offset:qsa_q_off atIndex:0];
		[enc setBuffer:st.idx_k_pool offset:pool_off atIndex:1];
		[enc setBuffer:qsa_scores_buf_ offset:0 atIndex:2];
		[enc setBuffer:qsa_sel_blocks_buf_ offset:0 atIndex:3];
		[enc setBuffer:qsa_sel_counts_buf_ offset:0 atIndex:4];
		[enc setBytes:&sp length:sizeof(sp) atIndex:5];
		[enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1u, 1u)
		    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

		const uint32_t eff_attend = std::min<uint32_t>(pos + n_tokens, cfg_.indexer_top_k + lw.qsa_kpool);
		const uint32_t n_splits = (pso_gqa_attn_sparse_splitk_ != nil)
					  ? choose_split_k(eff_attend, nh, n_tokens)
					  : 1u;

		QsaSparseAttnParams sap{};
		sap.n_tokens            = n_tokens;
		sap.n_heads             = nh;
		sap.n_kv_heads          = nkvh;
		sap.head_dim            = hd;
		sap.pos                 = pos;
		sap.has_output_gate     = lw.has_output_gate ? 1u : 0u;
		sap.kpool               = lw.qsa_kpool;
		sap.max_select_blocks   = n_sel;
		sap.scale               = 1.0f / std::sqrtf(static_cast<float>(hd));
		sap.slot_id             = slot_id;
		sap.max_blocks_per_slot = state_coord_.kv_pool().max_blocks_per_slot();
		sap.kv_type_k           = static_cast<uint32_t>(state_coord_.kv_type_k());
		sap.kv_type_v           = static_cast<uint32_t>(state_coord_.kv_type_v());
		sap.k_row_bytes         = static_cast<uint32_t>(state_coord_.k_row_bytes());
		sap.v_row_bytes         = static_cast<uint32_t>(state_coord_.v_row_bytes());
		sap.n_splits            = n_splits;

		const size_t tg_bytes = align16(4u * static_cast<size_t>(hd) * sizeof(float));
		if (n_splits <= 1u) {
			[enc setComputePipelineState:pso_gqa_attn_sparse_];
			[enc setBuffer:q_active offset:q_off atIndex:0];
			[enc setBuffer:st.k_pool offset:0 atIndex:1];
			[enc setBuffer:st.v_pool offset:0 atIndex:2];
			[enc setBuffer:(lw.has_output_gate ? gate_buf_ : dummy_buf_)
				offset:(lw.has_output_gate ? q_off : 0u) atIndex:3];
			[enc setBuffer:qsa_sel_blocks_buf_ offset:0 atIndex:4];
			[enc setBuffer:qsa_sel_counts_buf_ offset:0 atIndex:5];
			[enc setBuffer:block_table_buf_ offset:0 atIndex:6];
			[enc setBuffer:attn_out_buf_ offset:q_off atIndex:7];
			[enc setBytes:&sap length:sizeof(sap) atIndex:8];
			[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(tg_bytes) atIndex:0];
			[enc dispatchThreadgroups:MTLSizeMake(nh, n_tokens, 1u)
			    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
			return;
		}

		/* Pass 1: Split-K sparse FlashDecoding partial softmax */
		[enc setComputePipelineState:pso_gqa_attn_sparse_splitk_];
		[enc setBuffer:q_active offset:q_off atIndex:0];
		[enc setBuffer:st.k_pool offset:0 atIndex:1];
		[enc setBuffer:st.v_pool offset:0 atIndex:2];
		[enc setBuffer:qsa_sel_blocks_buf_ offset:0 atIndex:3];
		[enc setBuffer:qsa_sel_counts_buf_ offset:0 atIndex:4];
		[enc setBuffer:block_table_buf_ offset:0 atIndex:5];
		[enc setBuffer:splitk_o_buf_ offset:0 atIndex:6];
		[enc setBuffer:splitk_ml_buf_ offset:0 atIndex:7];
		[enc setBytes:&sap length:sizeof(sap) atIndex:8];
		[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(tg_bytes) atIndex:0];
		[enc dispatchThreadgroups:MTLSizeMake(nh, n_tokens, n_splits)
		    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

		/* Pass 2: Log-sum-exp reduction across splits + optional sigmoid(gate) */
		AttnSplitKReduceParams rp{};
		rp.n_items         = n_tokens;
		rp.n_heads         = nh;
		rp.head_dim        = hd;
		rp.n_splits        = n_splits;
		rp.has_output_gate = lw.has_output_gate ? 1u : 0u;
		rp.kv_type_v       = static_cast<uint32_t>(state_coord_.kv_type_v());

		[enc setComputePipelineState:pso_gqa_splitk_reduce_];
		[enc setBuffer:splitk_o_buf_ offset:0 atIndex:0];
		[enc setBuffer:splitk_ml_buf_ offset:0 atIndex:1];
		[enc setBuffer:(lw.has_output_gate ? gate_buf_ : dummy_buf_)
			offset:(lw.has_output_gate ? q_off : 0u) atIndex:2];
		[enc setBuffer:attn_out_buf_ offset:q_off atIndex:3];
		[enc setBytes:&rp length:sizeof(rp) atIndex:4];
		[enc setBuffer:dummy_buf_ offset:0 atIndex:5];
		[enc dispatchThreadgroups:MTLSizeMake(nh, n_tokens, 1u)
		    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	void encode_full_attention_impl(id<MTLComputeCommandEncoder> enc,
	                                const MetalLayerWeights &lw, MetalLayerState &st,
	                                const SlotBatchSpec &spec,
	                                id<MTLBuffer> attn_in = nil) const
	{
		id<MTLBuffer> x_in = (attn_in != nil) ? attn_in : x_norm_buf_;
		const uint32_t nh       = cfg_.n_heads;
		const uint32_t nkvh = lw.n_kv_heads;
		const uint32_t hd = lw.head_dim;
		const uint32_t rdim = !cfg_.layer_head_dims.empty()
		                              ? hd
		                              : ((cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : hd);
		const uint32_t n_tokens = spec.n_tokens;
		const bool     batched  = spec.is_batched();
		const bool owns_kv = (lw.kv_source_layer < 0);
		if (!owns_kv && (static_cast<uint32_t>(lw.kv_source_layer) < layer_start_ ||
		                 static_cast<uint32_t>(lw.kv_source_layer) >= layer_end_)) {
			pending_error_ = true;
			return;
		}
		const MetalLayerState &kv_st =
			owns_kv ? st
				: states_[static_cast<uint32_t>(lw.kv_source_layer) - layer_start_];
		const bool is_paged = (kv_st.k_pool != nil);

		if (lw.has_fused_qkv) {
			const uint32_t q_raw_dim = lw.has_output_gate ? (2u * nh * hd) : (nh * hd);
			const uint32_t kv_dim = nkvh * hd;
			encode_matmul(enc, x_in, n_tokens, lw.attn_qkv_full, lw.attn_qkv_bias,
			              fused_qkv_buf_);
			SplitQkvParams sqp{n_tokens, q_raw_dim, kv_dim, 0u};
			[enc setComputePipelineState:pso_split_qkv_];
			[enc setBuffer:fused_qkv_buf_ offset:0 atIndex:0];
			[enc setBuffer:q_raw_buf_ offset:0 atIndex:1];
			[enc setBuffer:k_buf_ offset:0 atIndex:2];
			[enc setBuffer:v_buf_ offset:0 atIndex:3];
			[enc setBytes:&sqp length:sizeof(sqp) atIndex:4];
			dispatch_1d(enc, pso_split_qkv_, n_tokens * (q_raw_dim + 2u * kv_dim));
		} else {
			encode_matmul(enc, x_in, n_tokens, lw.attn_q, lw.attn_q_bias, q_raw_buf_);
			if (owns_kv) {
				encode_matmul(enc, x_in, n_tokens, lw.attn_k, lw.attn_k_bias,
				              k_buf_);
				if (lw.k_eq_v) {
					encode_copy_f32(enc, k_buf_, v_buf_, n_tokens * nkvh * hd);
				} else {
					encode_matmul(enc, x_in, n_tokens, lw.attn_v,
					              lw.attn_v_bias, v_buf_);
				}
			}
		}

		id<MTLBuffer> q_active = q_raw_buf_;
		if (lw.has_output_gate) {
			SplitQGateParams sp{n_tokens, nh, hd};
			[enc setComputePipelineState:pso_split_q_];
			[enc setBuffer:q_raw_buf_ offset:0 atIndex:0];
			[enc setBuffer:q_buf_ offset:0 atIndex:1];
			[enc setBuffer:gate_buf_ offset:0 atIndex:2];
			[enc setBytes:&sp length:sizeof(sp) atIndex:3];
			dispatch_1d(enc, pso_split_q_, n_tokens * nh * hd);
			q_active = q_buf_;
		}

		if (lw.attn_q_norm_w != nil) {
			if (cfg_.qk_norm_full_dim) {
				encode_rmsnorm(enc, q_active, 0u, lw.attn_q_norm_w, q_active,
				               n_tokens, nh * hd, cfg_.rms_eps);
			} else if (cfg_.qk_norm_per_head_layernorm) {
				encode_layernorm_heads_2d(enc, q_active, lw.attn_q_norm_w, n_tokens,
				                          nh, hd);
			} else {
				encode_rmsnorm(enc, q_active, 0u, lw.attn_q_norm_w, q_active,
				               n_tokens * nh, hd, cfg_.rms_eps);
			}
		}
		if (owns_kv && lw.attn_k_norm_w != nil) {
			if (cfg_.qk_norm_full_dim) {
				encode_rmsnorm(enc, k_buf_, 0u, lw.attn_k_norm_w, k_buf_, n_tokens,
				               nkvh * hd, cfg_.rms_eps);
			} else if (cfg_.qk_norm_per_head_layernorm) {
				encode_layernorm_heads_2d(enc, k_buf_, lw.attn_k_norm_w, n_tokens,
				                          nkvh, hd);
			} else {
				encode_rmsnorm(enc, k_buf_, 0u, lw.attn_k_norm_w, k_buf_,
				               n_tokens * nkvh, hd, cfg_.rms_eps);
			}
		}

		if (lw.use_rope && rdim >= 2u) {
			const bool use_local = st.rope_local && rope_inv_freq_local_buf_ != nil;
			id<MTLBuffer> rope_tbl = use_local ? rope_inv_freq_local_buf_ : rope_inv_freq_buf_;
			const float   rope_ms  = use_local ? 1.0f : rope_mscale_;
			const bool use_mrope = !batched && pending_mrope_tokens_ == n_tokens &&
					       pending_mrope_buf_ != nil && mrope_axis_lut_buf_ != nil;
			if (use_mrope) {
				encode_rope_mrope(enc, q_active, n_tokens, nh, hd, rdim, rope_tbl, rope_ms);
				if (owns_kv)
					encode_rope_mrope(enc, k_buf_, n_tokens, nkvh, hd, rdim,
					                  rope_tbl, rope_ms);
			} else {
				/* RoPE position = max(0, kv_pos + mrope_delta); KV writes / lengths keep spec.pos. */
				uint32_t        rope_pos = spec.pos;
				std::vector<uint32_t> rope_tok;
				const uint32_t *rope_bp  = nullptr;
				if (batched) {
					rope_tok.resize(n_tokens);
					for (uint32_t i = 0u; i < n_tokens; i++)
						rope_tok[i] = rope_position(spec.batch_slot_ids[i], spec.batch_positions[i]);
					rope_bp = rope_tok.data();
				} else {
					const int64_t delta = spec.slot_id < slot_mrope_delta_.size() ? slot_mrope_delta_[spec.slot_id] : 0;
					if (n_tokens > 1u && delta < 0 && static_cast<int64_t>(spec.pos) + delta < 0) {
						/* Chunk crosses zero: clamp each token like CpuRefBackend. */
						rope_tok.resize(n_tokens);
						for (uint32_t t = 0u; t < n_tokens; t++)
							rope_tok[t] = static_cast<uint32_t>(std::max<int64_t>(0, static_cast<int64_t>(spec.pos) + t + delta));
						rope_bp = rope_tok.data();
					} else {
						rope_pos = rope_position(spec.slot_id, spec.pos);
					}
				}
				encode_rope(enc, q_active, n_tokens, nh, hd, rdim,
					    rope_pos, rope_bp, cfg_.rope_neox, rope_tbl, rope_ms);
				if (owns_kv) {
					encode_rope(enc, k_buf_, n_tokens, nkvh, hd, rdim, rope_pos,
					            rope_bp, cfg_.rope_neox, rope_tbl, rope_ms);
				}
			}
		}
		if (lw.use_weightless_qk_norm) {
			encode_rmsnorm_unit(enc, q_active, n_tokens * nh, hd, cfg_.rms_eps);
			if (owns_kv)
				encode_rmsnorm_unit(enc, k_buf_, n_tokens * nkvh, hd, cfg_.rms_eps);
		}
		if (owns_kv && lw.has_v_norm_weightless) {
			encode_rmsnorm_unit(enc, v_buf_, n_tokens * nkvh, hd, cfg_.rms_eps);
		}
		if (lw.use_attn_temp && cfg_.attn_temp_floor_scale > 0.0f) {
			encode_q_attn_temp_scale(enc, q_active, n_tokens, nh, hd,
			                         batched ? 0u : spec.pos,
			                         batched ? spec.batch_positions : nullptr);
		}

		const NSUInteger meta_bytes = static_cast<NSUInteger>(n_tokens) * sizeof(uint32_t);
		if (owns_kv) {
			if (is_paged) {
				const bool use_group32 =
					kv_type_uses_group32(state_coord_.kv_type_k()) ||
					kv_type_uses_group32(state_coord_.kv_type_v());
				KvWritePagedParams kp{};
				kp.n_tokens = n_tokens;
				kp.n_kv_heads = nkvh;
				kp.head_dim = hd;
				kp.slot_id = batched ? 0u : spec.slot_id;
				kp.pos_base = batched ? 0u : spec.pos;
				kp.max_blocks_per_slot =
					state_coord_.kv_pool().max_blocks_per_slot();
				kp.kv_type_k = static_cast<uint32_t>(state_coord_.kv_type_k());
				kp.kv_type_v = static_cast<uint32_t>(state_coord_.kv_type_v());
				kp.k_row_bytes = static_cast<uint32_t>(
					kv_row_bytes(state_coord_.kv_type_k(), hd));
				kp.v_row_bytes = static_cast<uint32_t>(
					kv_row_bytes(state_coord_.kv_type_v(), hd));
				kp.is_batched = batched ? 1u : 0u;
				kp.use_group32 = use_group32 ? 1u : 0u;
				kp.ring_blocks = st.ring_blocks;

				[enc setComputePipelineState:pso_kv_write_paged_];
				[enc setBuffer:k_buf_ offset:0 atIndex:0];
				[enc setBuffer:v_buf_ offset:0 atIndex:1];
				[enc setBuffer:st.k_pool offset:0 atIndex:2];
				[enc setBuffer:st.v_pool offset:0 atIndex:3];
				[enc setBuffer:bt_buf() offset:0 atIndex:4];
				if (batched) {
					[enc setBytes:spec.batch_slot_ids
						 length:meta_bytes
						atIndex:5];
					[enc setBytes:spec.batch_positions
						 length:meta_bytes
						atIndex:6];
				} else {
					[enc setBuffer:dummy_buf_ offset:0 atIndex:5];
					[enc setBuffer:dummy_buf_ offset:0 atIndex:6];
				}
				[enc setBytes:&kp length:sizeof(kp) atIndex:7];
				const uint32_t work = use_group32 ? (n_tokens * nkvh * (hd >> 5))
				                                  : (n_tokens * nkvh * hd);
				dispatch_1d(enc, pso_kv_write_paged_, work);
			} else {
				/* Contiguous slot-0-only FP16 MTP cache */
				const NSUInteger kv_off =
					static_cast<NSUInteger>(spec.slot_id) * st.kv_bytes;
				KvWriteParams kp{n_tokens, nkvh, hd, spec.pos};
				[enc setComputePipelineState:pso_kv_write_];
				[enc setBuffer:k_buf_ offset:0 atIndex:0];
				[enc setBuffer:v_buf_ offset:0 atIndex:1];
				[enc setBuffer:st.k_cache offset:kv_off atIndex:2];
				[enc setBuffer:st.v_cache offset:kv_off atIndex:3];
				[enc setBytes:&kp length:sizeof(kp) atIndex:4];
				dispatch_1d(enc, pso_kv_write_, n_tokens * nkvh * hd);
			}
		}

		bool handled_attn = false;
		if (lw.has_qsa && is_paged) {
			const uint32_t idx_nh = cfg_.indexer_n_heads;
			const uint32_t idx_hd = cfg_.indexer_head_dim;

			encode_matmul(enc, x_in, n_tokens, lw.idx_k, nil, qsa_k_buf_);
			bool any_sparse = false;
			auto update_qsa_k = [&](uint32_t tok_idx, uint32_t sid, uint32_t pos_i, uint32_t count) {
				QsaWriteRawParams wp{count, idx_hd, pos_i};
				[enc setComputePipelineState:pso_qsa_write_raw_];
				[enc setBuffer:qsa_k_buf_
					offset:static_cast<NSUInteger>(tok_idx) * idx_hd * sizeof(float) atIndex:0];
				[enc setBuffer:st.idx_k_raw
					offset:static_cast<NSUInteger>(sid) * st.idx_k_raw_bytes atIndex:1];
				[enc setBytes:&wp length:sizeof(wp) atIndex:2];
				dispatch_1d(enc, pso_qsa_write_raw_, count * idx_hd);

				const uint32_t b_start = pos_i / lw.qsa_kpool;
				const uint32_t b_end   = (pos_i + count) / lw.qsa_kpool;
				if (b_end > b_start)
					encode_qsa_pool_range(enc, lw, st, b_start, b_end, sid);
				if (should_run_qsa_sparse(lw, pos_i + count))
					any_sparse = true;
			};
			if (batched) {
				for (uint32_t i = 0u; i < n_tokens; i++)
					update_qsa_k(i, spec.batch_slot_ids[i], spec.batch_positions[i], 1u);
			} else {
				update_qsa_k(0u, spec.slot_id, spec.pos, n_tokens);
			}

			if (any_sparse) {
				handled_attn = true;
				encode_matmul(enc, x_in, n_tokens, lw.idx_q, nil, qsa_q_buf_);
				if (lw.idx_q_norm_w != nil) {
					encode_rmsnorm(enc, qsa_q_buf_, 0u, lw.idx_q_norm_w, qsa_q_buf_,
						       n_tokens * idx_nh, idx_hd, cfg_.rms_eps);
				}
				const uint32_t idx_rdim = (cfg_.rotary_dim > 0u && cfg_.rotary_dim < idx_hd)
							  ? cfg_.rotary_dim : idx_hd;
				if (idx_rdim >= 2u) {
					encode_rope(enc, qsa_q_buf_, n_tokens, idx_nh, idx_hd,
					            idx_rdim, spec.pos, spec.batch_positions, true,
					            qsa_rope_inv_freq_buf_, 1.0f);
				}

				if (batched) {
					for (uint32_t i = 0u; i < n_tokens; i++) {
						const uint32_t sid   = spec.batch_slot_ids[i];
						const uint32_t pos_i = spec.batch_positions[i];
						const NSUInteger q_off =
							static_cast<NSUInteger>(i) * nh * hd * sizeof(float);
						const NSUInteger qsa_q_off =
							static_cast<NSUInteger>(i) * idx_nh * idx_hd * sizeof(float);
						if (should_run_qsa_sparse(lw, pos_i + 1u)) {
							encode_qsa_sparse_attn(enc, lw, st, q_active, q_off,
									       qsa_q_off, 1u, pos_i, sid);
						} else {
							encode_gqa_paged_attn(enc, lw, st, q_active, q_off,
									      SlotBatchSpec::single(sid, pos_i, 1u));
						}
					}
				} else {
					encode_qsa_sparse_attn(enc, lw, st, q_active, 0u, 0u,
							       n_tokens, spec.pos, spec.slot_id);
				}
			}
		}

		if (!handled_attn) {
			if (is_paged) {
				encode_gqa_paged_attn(enc, lw, kv_st, q_active, 0u, spec);
			} else {
				encode_gqa_dense_attn(enc, lw, kv_st, q_active, 0u, n_tokens,
				                      spec.pos, spec.slot_id);
			}
		}

		encode_matmul(enc, attn_out_buf_, n_tokens, lw.attn_output, lw.attn_output_bias, proj_buf_);
	}

	void encode_linear_attention_impl(id<MTLComputeCommandEncoder> enc,
					  const MetalLayerWeights &lw,
					  MetalLayerState &st,
					  const SlotBatchSpec &spec) const
	{
		const uint32_t   n_tokens     = spec.n_tokens;
		const bool       batched      = spec.is_batched();
		const NSUInteger meta_bytes   = static_cast<NSUInteger>(n_tokens) * sizeof(uint32_t);
		const NSUInteger conv_off     = batched ? 0u : static_cast<NSUInteger>(spec.slot_id) * st.conv_bytes;
		const NSUInteger s_off        = batched ? 0u : static_cast<NSUInteger>(spec.slot_id) * st.s_bytes;
		const bool       rec_hist     = (!batched && spec.slot_id == 0u && rec_history_enabled_);
		const uint32_t   ssm_hist_off = st.hist_ssm_cursor;

		encode_matmul(enc, x_norm_buf_, n_tokens, lw.attn_qkv,  nil, lin_qkv_buf_);
		encode_matmul(enc, x_norm_buf_, n_tokens, lw.attn_gate, nil, lin_z_buf_);
		encode_matmul(enc, x_norm_buf_, n_tokens, lw.ssm_alpha, nil, lin_a_buf_);
		encode_matmul(enc, x_norm_buf_, n_tokens, lw.ssm_beta,  nil, lin_b_buf_);

		{
			Conv1dParams cp{};
			cp.n_tokens         = n_tokens;
			cp.qkv_dim          = cfg_.ssm_qkv_dim;
			cp.conv_k           = cfg_.ssm_conv_kernel;
			cp.record_history   = (rec_hist && st.hist_conv != nil) ? 1u : 0u;
			cp.max_hist_slots   = rec_hist ? rec_history_max_slots_ : 0u;
			cp.hist_slot_offset = rec_hist ? ssm_hist_off : 0u;

			[enc setComputePipelineState:(batched ? pso_conv1d_batched_ : pso_conv1d_)];
			[enc setBuffer:lin_qkv_buf_ offset:0 atIndex:0];
			[enc setBuffer:lw.ssm_conv1d_w offset:0 atIndex:1];
			[enc setBuffer:(st.conv_state != nil ? st.conv_state : dummy_buf_)
				offset:(st.conv_state != nil ? conv_off : 0u) atIndex:2];
			[enc setBuffer:lin_qkv_conv_buf_ offset:0 atIndex:3];
			[enc setBytes:&cp length:sizeof(cp) atIndex:4];
			if (batched) {
				[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:5];
				const NSUInteger max_tg = std::max<NSUInteger>(
					1u, [pso_conv1d_batched_ maxTotalThreadsPerThreadgroup]);
				const NSUInteger tg_x = std::min<NSUInteger>(
					std::min<NSUInteger>(256u, max_tg),
					std::max<NSUInteger>(1u, cfg_.ssm_qkv_dim));
				[enc dispatchThreads:MTLSizeMake(cfg_.ssm_qkv_dim, n_tokens, 1u)
				threadsPerThreadgroup:MTLSizeMake(tg_x, 1u, 1u)];
			} else {
				[enc setBuffer:(st.hist_conv != nil ? st.hist_conv : dummy_buf_) offset:0 atIndex:5];
				dispatch_1d(enc, pso_conv1d_, cfg_.ssm_qkv_dim);
			}
		}

		const bool dn_chunk_ok =
			matmul_path_ != MatmulPath::Scalar &&
			dn_q_norm_buf_ != nil && dn_k_norm_buf_ != nil && dn_w_buf_ != nil &&
			dn_u_buf_ != nil && dn_g_cum_buf_ != nil && dn_y_raw_buf_ != nil &&
			deltanet_chunk_prefill_eligible(n_tokens, cfg_.ssm_key_dim, cfg_.ssm_val_dim,
							batched, rec_hist && st.hist_s != nil);

		if (dn_chunk_ok) {
			const uint32_t n_chunks = (n_tokens + kDeltaNetChunkSize - 1u) / kDeltaNetChunkSize;
			DeltaNetChunkParams cp{};
			cp.n_tokens     = n_tokens;
			cp.qkv_dim      = cfg_.ssm_qkv_dim;
			cp.inner_dim    = cfg_.ssm_inner_dim;
			cp.k_heads      = cfg_.ssm_key_heads;
			cp.v_heads      = cfg_.ssm_val_heads;
			cp.k_dim        = cfg_.ssm_key_dim;
			cp.v_dim        = cfg_.ssm_val_dim;
			cp.rms_eps      = cfg_.rms_eps;
			cp.gate_sigmoid = cfg_.ssm_gate_sigmoid ? 1u : 0u;
			cp.n_chunks     = n_chunks;
			cp.v_head_interleaved = cfg_.ssm_v_head_interleaved ? 1u : 0u;
			cp.state_is_bf16 =
				(state_coord_.live_state_format() == RecurrentStateFormat::Bf16) ? 1u : 0u;
			const MTLSize tg128 = MTLSizeMake(128u, 1u, 1u);

			/* 1. L2-norm Q/K, cumulative decay, exact WY factors W and U */
			[enc setComputePipelineState:pso_dn_chunk_wy_prep_];
			[enc setBuffer:lin_qkv_conv_buf_ offset:0 atIndex:0];
			[enc setBuffer:lin_a_buf_ offset:0 atIndex:1];
			[enc setBuffer:lin_b_buf_ offset:0 atIndex:2];
			[enc setBuffer:lw.ssm_dt_bias offset:0 atIndex:3];
			[enc setBuffer:lw.ssm_a offset:0 atIndex:4];
			[enc setBuffer:dn_q_norm_buf_ offset:0 atIndex:5];
			[enc setBuffer:dn_k_norm_buf_ offset:0 atIndex:6];
			[enc setBuffer:dn_w_buf_ offset:0 atIndex:7];
			[enc setBuffer:dn_u_buf_ offset:0 atIndex:8];
			[enc setBuffer:dn_g_cum_buf_ offset:0 atIndex:9];
			[enc setBytes:&cp length:sizeof(cp) atIndex:10];
			[enc dispatchThreadgroups:MTLSizeMake(cfg_.ssm_val_heads, n_chunks, 1u)
			    threadsPerThreadgroup:tg128];

			/* 2. On-chip recurrent state across chunks + raw (un-normalized) outputs */
			[enc setComputePipelineState:(cfg_.ssm_key_dim == 64u ? pso_dn_chunk_state_out_k64_
									      : pso_dn_chunk_state_out_k128_)];
			[enc setBuffer:dn_q_norm_buf_ offset:0 atIndex:0];
			[enc setBuffer:dn_k_norm_buf_ offset:0 atIndex:1];
			[enc setBuffer:dn_w_buf_ offset:0 atIndex:2];
			[enc setBuffer:dn_u_buf_ offset:0 atIndex:3];
			[enc setBuffer:dn_g_cum_buf_ offset:0 atIndex:4];
			[enc setBuffer:st.delta_s offset:s_off atIndex:5];
			[enc setBuffer:dn_y_raw_buf_ offset:0 atIndex:6];
			[enc setBytes:&cp length:sizeof(cp) atIndex:7];
			[enc dispatchThreadgroups:MTLSizeMake(cfg_.ssm_val_heads,
							      (cfg_.ssm_val_dim + kDeltaNetTileV - 1u) / kDeltaNetTileV, 1u)
			    threadsPerThreadgroup:tg128];

			/* 3. Per-head RMSNorm + SiLU / sigmoid output gate */
			[enc setComputePipelineState:pso_dn_rms_norm_gate_];
			[enc setBuffer:dn_y_raw_buf_ offset:0 atIndex:0];
			[enc setBuffer:lin_z_buf_ offset:0 atIndex:1];
			[enc setBuffer:lw.ssm_norm_w offset:0 atIndex:2];
			[enc setBuffer:lin_y_buf_ offset:0 atIndex:3];
			[enc setBytes:&cp length:sizeof(cp) atIndex:4];
			[enc dispatchThreadgroups:MTLSizeMake(cfg_.ssm_val_heads, n_tokens, 1u)
			    threadsPerThreadgroup:tg128];
		} else {
			DeltaNetParams dp{};
			dp.n_tokens         = n_tokens;
			dp.qkv_dim          = cfg_.ssm_qkv_dim;
			dp.inner_dim        = cfg_.ssm_inner_dim;
			dp.k_heads          = cfg_.ssm_key_heads;
			dp.v_heads          = cfg_.ssm_val_heads;
			dp.k_dim            = cfg_.ssm_key_dim;
			dp.v_dim            = cfg_.ssm_val_dim;
			dp.rms_eps          = cfg_.rms_eps;
			dp.gate_sigmoid     = cfg_.ssm_gate_sigmoid ? 1u : 0u;
			dp.record_history   = (rec_hist && st.hist_s != nil) ? 1u : 0u;
			dp.max_hist_slots   = rec_hist ? rec_history_max_slots_ : 0u;
			dp.hist_slot_offset = rec_hist ? ssm_hist_off : 0u;
			dp.v_head_interleaved = cfg_.ssm_v_head_interleaved ? 1u : 0u;
			dp.state_is_bf16 =
				(state_coord_.live_state_format() == RecurrentStateFormat::Bf16) ? 1u : 0u;

			[enc setComputePipelineState:(batched ? pso_deltanet_batched_ : pso_deltanet_)];
			[enc setBuffer:lin_qkv_conv_buf_ offset:0 atIndex:0];
			[enc setBuffer:lin_z_buf_ offset:0 atIndex:1];
			[enc setBuffer:lin_a_buf_ offset:0 atIndex:2];
			[enc setBuffer:lin_b_buf_ offset:0 atIndex:3];
			[enc setBuffer:lw.ssm_dt_bias offset:0 atIndex:4];
			[enc setBuffer:lw.ssm_a offset:0 atIndex:5];
			[enc setBuffer:lw.ssm_norm_w offset:0 atIndex:6];
			[enc setBuffer:st.delta_s offset:s_off atIndex:7];
			[enc setBuffer:lin_y_buf_ offset:0 atIndex:8];
			[enc setBytes:&dp length:sizeof(dp) atIndex:9];
			if (batched)
				[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:10];
			else
				[enc setBuffer:(st.hist_s != nil ? st.hist_s : dummy_buf_) offset:0 atIndex:10];

			const size_t tg_bytes = align16(
				(2u * static_cast<size_t>(cfg_.ssm_key_dim) +
				 static_cast<size_t>(cfg_.ssm_val_dim)) * sizeof(float));
			[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(tg_bytes) atIndex:0];
			[enc dispatchThreadgroups:MTLSizeMake(cfg_.ssm_val_heads, batched ? n_tokens : 1u, 1u)
			    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		}

		if (rec_hist && (st.hist_conv != nil || st.hist_s != nil))
			st.hist_ssm_cursor += n_tokens;

		encode_matmul(enc, lin_y_buf_, n_tokens, lw.ssm_out, nil, proj_buf_);
	}

	/*
	 * Mamba-2 sublayer, x_norm_buf_ -> proj_buf_ (Nemotron-H, Granite 4.0 Hybrid, Bamba): fused in_proj
	 * [z | xBC | dt], causal conv1d + SiLU of xBC, the scalar-decay SSM recurrence, the post-gate grouped RMSNorm
	 * and out_proj. State and history use the CpuRefBackend layouts: conv_state [channel][k - 1], S [head][row][d_state].
	 */
	void encode_mamba2_impl(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                        MetalLayerState &st, const SlotBatchSpec &spec) const
	{
		const uint32_t n = spec.n_tokens;
		const bool batched = spec.is_batched();
		const uint32_t d_inner = cfg_.ssm_inner_dim;
		const uint32_t conv_d = cfg_.ssm_qkv_dim;
		const uint32_t n_heads = cfg_.ssm_val_heads;
		const uint32_t in_dim = d_inner + conv_d + n_heads;
		const uint32_t groups = cfg_.effective_ssm_norm_groups();
		const NSUInteger meta_bytes = static_cast<NSUInteger>(n) * sizeof(uint32_t);
		const NSUInteger conv_off =
			batched ? 0u : static_cast<NSUInteger>(spec.slot_id) * st.conv_bytes;
		const NSUInteger s_off =
			batched ? 0u : static_cast<NSUInteger>(spec.slot_id) * st.s_bytes;
		const bool rec_hist = (!batched && spec.slot_id == 0u && rec_history_enabled_);
		const bool rec_conv = rec_hist && st.hist_conv != nil;
		const bool rec_s = rec_hist && st.hist_s != nil;
		const bool bf16 = (state_coord_.live_state_format() == RecurrentStateFormat::Bf16);

		encode_matmul(enc, x_norm_buf_, n, lw.ssm_in, lw.ssm_in_bias, mamba_proj_buf_);

		{
			Mamba2ConvParams cp{};
			cp.n_tokens = batched ? 1u : n;
			cp.n_items = batched ? n : 1u;
			cp.conv_dim = conv_d;
			cp.conv_k = cfg_.ssm_conv_kernel;
			cp.in_stride = in_dim;
			cp.out_stride = conv_d;
			cp.has_bias = (lw.ssm_conv1d_bias != nil) ? 1u : 0u;
			cp.batched = batched ? 1u : 0u;
			cp.record_history = rec_conv ? 1u : 0u;
			cp.max_hist_slots = rec_hist ? rec_history_max_slots_ : 0u;
			cp.hist_slot_offset = rec_hist ? st.hist_ssm_cursor : 0u;
			[enc setComputePipelineState:pso_mamba2_conv_];
			[enc setBuffer:mamba_proj_buf_
				 offset:static_cast<NSUInteger>(d_inner) * sizeof(float)
				atIndex:0];
			[enc setBuffer:lw.ssm_conv1d_w offset:0 atIndex:1];
			[enc setBuffer:(lw.ssm_conv1d_bias != nil ? lw.ssm_conv1d_bias : dummy_buf_)
				 offset:0
				atIndex:2];
			[enc setBuffer:(st.conv_state != nil ? st.conv_state : dummy_buf_)
				 offset:(st.conv_state != nil ? conv_off : 0u)
				atIndex:3];
			[enc setBuffer:mamba_xbc_buf_ offset:0 atIndex:4];
			[enc setBytes:&cp length:sizeof(cp) atIndex:5];
			if (batched)
				[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:6];
			else
				[enc setBuffer:dummy_buf_ offset:0 atIndex:6];
			[enc setBuffer:(rec_conv ? st.hist_conv : dummy_buf_) offset:0 atIndex:7];
			const NSUInteger tg_x = std::min<NSUInteger>(
				std::min<NSUInteger>(
					256u,
					std::max<NSUInteger>(
						1u,
						[pso_mamba2_conv_ maxTotalThreadsPerThreadgroup])),
				std::max<NSUInteger>(1u, conv_d));
			[enc dispatchThreads:MTLSizeMake(conv_d, cp.n_items, 1u)
				threadsPerThreadgroup:MTLSizeMake(tg_x, 1u, 1u)];
		}

		{
			Mamba2SsmParams sp{};
			sp.n_tokens = batched ? 1u : n;
			sp.n_items = batched ? n : 1u;
			sp.n_heads = n_heads;
			sp.head_dim = cfg_.ssm_val_dim;
			sp.d_state = cfg_.ssm_key_dim;
			sp.n_groups = cfg_.ssm_key_heads;
			sp.d_inner = d_inner;
			sp.conv_dim = conv_d;
			sp.dt_stride = in_dim;
			sp.batched = batched ? 1u : 0u;
			sp.state_is_bf16 = bf16 ? 1u : 0u;
			sp.record_history = rec_s ? 1u : 0u;
			sp.max_hist_slots = rec_hist ? rec_history_max_slots_ : 0u;
			sp.hist_slot_offset = rec_hist ? st.hist_ssm_cursor : 0u;
			sp.dt_min = cfg_.ssm_dt_min;
			sp.dt_max = cfg_.ssm_dt_max;
			id<MTLComputePipelineState> pso =
				(sp.n_tokens == 1u)
					? (bf16 ? pso_mamba2_decode_bf16_ : pso_mamba2_decode_f32_)
					: (bf16 ? pso_mamba2_ssd_bf16_ : pso_mamba2_ssd_f32_);
			[enc setComputePipelineState:pso];
			[enc setBuffer:mamba_xbc_buf_ offset:0 atIndex:0];
			[enc setBuffer:mamba_proj_buf_
				 offset:static_cast<NSUInteger>(d_inner + conv_d) * sizeof(float)
				atIndex:1];
			[enc setBuffer:lw.ssm_dt_bias offset:0 atIndex:2];
			[enc setBuffer:lw.ssm_a offset:0 atIndex:3];
			[enc setBuffer:lw.ssm_d offset:0 atIndex:4];
			[enc setBuffer:st.delta_s offset:s_off atIndex:5];
			[enc setBuffer:mamba_y_buf_ offset:0 atIndex:6];
			[enc setBytes:&sp length:sizeof(sp) atIndex:7];
			if (batched)
				[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:8];
			else
				[enc setBuffer:dummy_buf_ offset:0 atIndex:8];
			[enc setBuffer:(rec_s ? st.hist_s : dummy_buf_) offset:0 atIndex:9];
			[enc dispatchThreadgroups:MTLSizeMake(n_heads, (sp.head_dim + 7u) / 8u,
			                                      sp.n_items)
				threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
		}

		{
			Mamba2NormParams np{};
			np.n_rows = n;
			np.d_inner = d_inner;
			np.norm_groups = groups;
			np.z_stride = in_dim;
			np.eps = cfg_.effective_ssm_norm_eps();
			[enc setComputePipelineState:pso_mamba2_norm_];
			[enc setBuffer:mamba_y_buf_ offset:0 atIndex:0];
			[enc setBuffer:mamba_proj_buf_ offset:0 atIndex:1];
			[enc setBuffer:lw.ssm_norm_w offset:0 atIndex:2];
			[enc setBuffer:mamba_y_buf_ offset:0 atIndex:3];
			[enc setBytes:&np length:sizeof(np) atIndex:4];
			[enc dispatchThreadgroups:MTLSizeMake(groups, n, 1u)
				threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
		}

		if (rec_conv || rec_s)
			st.hist_ssm_cursor += n;

		encode_matmul(enc, mamba_y_buf_, n, lw.ssm_out, lw.ssm_out_bias, proj_buf_);
	}

	/* LFM2 ShortConv sublayer, x_norm_buf_ -> proj_buf_: in_proj [B | C | x], C * conv1d(B * x), out_proj (conv-only state). */
	void encode_shortconv_impl(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                           MetalLayerState &st, const SlotBatchSpec &spec) const
	{
		const uint32_t n = spec.n_tokens;
		const bool batched = spec.is_batched();
		const NSUInteger meta_bytes = static_cast<NSUInteger>(n) * sizeof(uint32_t);
		const NSUInteger conv_off =
			batched ? 0u : static_cast<NSUInteger>(spec.slot_id) * st.conv_bytes;
		const bool rec_hist = (!batched && spec.slot_id == 0u && rec_history_enabled_);
		const bool rec_conv = rec_hist && st.hist_conv != nil;

		encode_matmul(enc, x_norm_buf_, n, lw.ssm_in, lw.ssm_in_bias, mamba_proj_buf_);

		ShortConvParams cp{};
		cp.n_tokens = batched ? 1u : n;
		cp.n_items = batched ? n : 1u;
		cp.d_model = cfg_.d_model;
		cp.conv_k = cfg_.shortconv_l_cache;
		cp.has_bias = (lw.ssm_conv1d_bias != nil) ? 1u : 0u;
		cp.batched = batched ? 1u : 0u;
		cp.record_history = rec_conv ? 1u : 0u;
		cp.max_hist_slots = rec_hist ? rec_history_max_slots_ : 0u;
		cp.hist_slot_offset = rec_hist ? st.hist_ssm_cursor : 0u;
		[enc setComputePipelineState:pso_shortconv_];
		[enc setBuffer:mamba_proj_buf_ offset:0 atIndex:0];
		[enc setBuffer:lw.ssm_conv1d_w offset:0 atIndex:1];
		[enc setBuffer:(lw.ssm_conv1d_bias != nil ? lw.ssm_conv1d_bias : dummy_buf_)
			 offset:0
			atIndex:2];
		[enc setBuffer:(st.conv_state != nil ? st.conv_state : dummy_buf_)
			 offset:(st.conv_state != nil ? conv_off : 0u)
			atIndex:3];
		[enc setBuffer:mamba_y_buf_ offset:0 atIndex:4];
		[enc setBytes:&cp length:sizeof(cp) atIndex:5];
		if (batched)
			[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:6];
		else
			[enc setBuffer:dummy_buf_ offset:0 atIndex:6];
		[enc setBuffer:(rec_conv ? st.hist_conv : dummy_buf_) offset:0 atIndex:7];
		const NSUInteger tg_x = std::min<NSUInteger>(
			std::min<NSUInteger>(
				256u, std::max<NSUInteger>(
					      1u, [pso_shortconv_ maxTotalThreadsPerThreadgroup])),
			std::max<NSUInteger>(1u, cfg_.d_model));
		[enc dispatchThreads:MTLSizeMake(cfg_.d_model, cp.n_items, 1u)
			threadsPerThreadgroup:MTLSizeMake(tg_x, 1u, 1u)];

		if (rec_conv)
			st.hist_ssm_cursor += n;

		encode_matmul(enc, mamba_y_buf_, n, lw.ssm_out, lw.ssm_out_bias, proj_buf_);
	}

	/* h += residual_scale * delta (Granite 4.0 Hybrid); a plain add when the scale is 1. */
	void encode_block_residual(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> h,
	                           id<MTLBuffer> delta, uint32_t count) const
	{
		if (!cfg_.has_residual_scale()) {
			encode_add_residual(enc, h, delta, count);
			return;
		}
		ScaleAddParams p{count, cfg_.residual_scale, 0u, 0u};
		[enc setComputePipelineState:pso_add_res_scaled_];
		[enc setBuffer:h offset:0 atIndex:0];
		[enc setBuffer:delta offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		dispatch_1d(enc, pso_add_res_scaled_, count);
	}

	/* Whether the layer carries an FFN / MoE sublayer after its mixer (Nemotron-H mixer blocks do not). */
	bool layer_runs_ffn(const MetalLayerWeights &lw) const
	{
		return !cfg_.single_sublayer_blocks || layer_kind_is_ffn_only(lw.kind);
	}

	/*
	 * Kimi Delta Attention sublayer, x_norm_buf_ -> proj_buf_: the q / k / v projections and the low-rank decay / output
	 * gates, the causal convolution + SiLU of q | k | v, L2 normalization, the delta-rule recurrence (the chunked WY form
	 * for multi-token single-sequence calls, token by token otherwise and while the history ring records), the per-head
	 * gated RMSNorm and the output projection. State and history use the CpuRefBackend layouts.
	 */
	void encode_kda_attention_impl(id<MTLComputeCommandEncoder> enc,
				       const MetalLayerWeights &lw,
				       MetalLayerState &st,
				       const SlotBatchSpec &spec) const
	{
		const KdaParams &kp  = cfg_.glm5.kda;
		const MetalKdaWeights &a = lw.kda;
		const uint32_t n       = spec.n_tokens;
		const uint32_t H       = kp.num_heads;
		const uint32_t hd      = kp.head_dim;
		const uint32_t W       = kp.width();
		const bool     batched = spec.is_batched();
		const NSUInteger conv_off = batched ? 0u : static_cast<NSUInteger>(spec.slot_id) * st.conv_bytes;
		const NSUInteger s_off    = batched ? 0u : static_cast<NSUInteger>(spec.slot_id) * st.s_bytes;
		const bool     rec_hist = (!batched && spec.slot_id == 0u && rec_history_enabled_);
		const bool     rec_conv = rec_hist && st.hist_conv != nil;
		const bool     rec_s    = rec_hist && st.hist_s != nil;
		const NSUInteger meta_bytes = static_cast<NSUInteger>(n) * sizeof(uint32_t);

		encode_matmul(enc, x_norm_buf_, n, lw.attn_q, nil, kda_q_buf_);
		encode_matmul(enc, x_norm_buf_, n, lw.attn_k, nil, kda_k_buf_);
		encode_matmul(enc, x_norm_buf_, n, lw.attn_v, nil, kda_v_buf_);
		encode_matmul(enc, x_norm_buf_, n, a.f_a, nil, kda_low_buf_);
		encode_matmul(enc, kda_low_buf_, n, a.f_b, nil, kda_f_buf_);
		encode_matmul(enc, x_norm_buf_, n, a.g_a, nil, kda_low_buf_);
		encode_matmul(enc, kda_low_buf_, n, a.g_b, nil, kda_g_buf_);
		encode_matmul(enc, x_norm_buf_, n, a.b, nil, kda_b_buf_);

		/* f_raw -> g_log and b_raw -> beta, in place */
		{
			Glm5KdaGateParams gp{};
			gp.n_tokens    = n;
			gp.n_heads     = H;
			gp.head_dim    = hd;
			gp.lower_bound = kp.gate_lower_bound;
			[enc setComputePipelineState:pso_kda_gate_];
			[enc setBuffer:kda_f_buf_ offset:0 atIndex:0];
			[enc setBuffer:a.dt_bias offset:0 atIndex:1];
			[enc setBuffer:a.a_log offset:0 atIndex:2];
			[enc setBuffer:kda_b_buf_ offset:0 atIndex:3];
			[enc setBytes:&gp length:sizeof(gp) atIndex:4];
			dispatch_1d(enc, pso_kda_gate_, n * (W + H));
		}

		/* causal convolution + SiLU of q | k | v, in place */
		{
			Glm5KdaConvParams cp{};
			cp.n_tokens         = n;
			cp.width            = W;
			cp.conv_k           = kp.conv_kernel;
			cp.record_history   = rec_conv ? 1u : 0u;
			cp.max_hist_slots   = rec_hist ? rec_history_max_slots_ : 0u;
			cp.hist_slot_offset = rec_hist ? st.hist_ssm_cursor : 0u;
			[enc setComputePipelineState:(batched ? pso_kda_conv_batched_ : pso_kda_conv_)];
			[enc setBuffer:kda_q_buf_ offset:0 atIndex:0];
			[enc setBuffer:kda_k_buf_ offset:0 atIndex:1];
			[enc setBuffer:kda_v_buf_ offset:0 atIndex:2];
			[enc setBuffer:a.conv_w offset:0 atIndex:3];
			[enc setBuffer:(st.conv_state != nil ? st.conv_state : dummy_buf_)
				offset:(st.conv_state != nil ? conv_off : 0u) atIndex:4];
			if (batched) {
				[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:5];
				[enc setBytes:&cp length:sizeof(cp) atIndex:6];
				const NSUInteger tg_x = std::min<NSUInteger>(
					std::min<NSUInteger>(256u, std::max<NSUInteger>(1u, [pso_kda_conv_batched_ maxTotalThreadsPerThreadgroup])),
					3u * W);
				[enc dispatchThreads:MTLSizeMake(3u * W, n, 1u) threadsPerThreadgroup:MTLSizeMake(tg_x, 1u, 1u)];
			} else {
				[enc setBuffer:(rec_conv ? st.hist_conv : dummy_buf_) offset:0 atIndex:5];
				[enc setBytes:&cp length:sizeof(cp) atIndex:6];
				dispatch_1d(enc, pso_kda_conv_, 3u * W);
			}
		}

		/* q *= q_scale / ||q||, k /= ||k|| per head */
		{
			Glm5KdaNormParams np{};
			np.n_tokens = n;
			np.n_heads  = H;
			np.head_dim = hd;
			np.q_scale  = 1.0f / std::sqrt(static_cast<float>(hd));
			np.eps      = 1e-6f;
			[enc setComputePipelineState:pso_kda_l2norm_];
			[enc setBuffer:kda_q_buf_ offset:0 atIndex:0];
			[enc setBuffer:kda_k_buf_ offset:0 atIndex:1];
			[enc setBytes:&np length:sizeof(np) atIndex:2];
			[enc dispatchThreadgroups:MTLSizeMake(H, n, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		}

		const bool chunked = !batched && n >= kKdaChunkMinTokens && !rec_hist;
		if (chunked) {
			/* Windows of kKdaChunkWindow tokens bound the chunk factors' scratch; the state carries across them. */
			for (uint32_t w0 = 0u; w0 < n; w0 += kKdaChunkWindow) {
				const uint32_t wn = std::min<uint32_t>(kKdaChunkWindow, n - w0);
				Glm5KdaChunkParams kc{};
				kc.n_tokens = wn;
				kc.n_heads  = H;
				kc.head_dim = hd;
				kc.n_chunks      = (wn + kKdaChunkSize - 1u) / kKdaChunkSize;
				kc.state_is_bf16 =
					(state_coord_.live_state_format() == RecurrentStateFormat::Bf16) ? 1u : 0u;
				const NSUInteger w_off = static_cast<NSUInteger>(w0) * W * sizeof(float);
				const NSUInteger b_off = static_cast<NSUInteger>(w0) * H * sizeof(float);

				[enc setComputePipelineState:pso_kda_chunk_prep_];
				[enc setBuffer:kda_q_buf_ offset:w_off atIndex:0];
				[enc setBuffer:kda_k_buf_ offset:w_off atIndex:1];
				[enc setBuffer:kda_v_buf_ offset:w_off atIndex:2];
				[enc setBuffer:kda_f_buf_ offset:w_off atIndex:3];
				[enc setBuffer:kda_b_buf_ offset:b_off atIndex:4];
				[enc setBuffer:kda_gc_buf_ offset:0 atIndex:5];
				[enc setBuffer:kda_w_buf_ offset:0 atIndex:6];
				[enc setBuffer:kda_u_buf_ offset:0 atIndex:7];
				[enc setBuffer:kda_qt_buf_ offset:0 atIndex:8];
				[enc setBuffer:kda_kh_buf_ offset:0 atIndex:9];
				[enc setBuffer:kda_aq_buf_ offset:0 atIndex:10];
				[enc setBuffer:kda_dend_buf_ offset:0 atIndex:11];
				[enc setBytes:&kc length:sizeof(kc) atIndex:12];
				[enc dispatchThreadgroups:MTLSizeMake(kc.n_chunks, H, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

				[enc setComputePipelineState:pso_kda_chunk_out_];
				[enc setBuffer:kda_w_buf_ offset:0 atIndex:0];
				[enc setBuffer:kda_u_buf_ offset:0 atIndex:1];
				[enc setBuffer:kda_qt_buf_ offset:0 atIndex:2];
				[enc setBuffer:kda_kh_buf_ offset:0 atIndex:3];
				[enc setBuffer:kda_aq_buf_ offset:0 atIndex:4];
				[enc setBuffer:kda_dend_buf_ offset:0 atIndex:5];
				[enc setBuffer:st.delta_s offset:s_off atIndex:6];
				[enc setBuffer:kda_y_buf_ offset:w_off atIndex:7];
				[enc setBytes:&kc length:sizeof(kc) atIndex:8];
				[enc dispatchThreadgroups:MTLSizeMake((hd + 3u) / 4u, H, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
			}
		} else {
			Glm5KdaStepParams sp{};
			sp.n_tokens         = batched ? 1u : n;
			sp.n_items          = batched ? n : 1u;
			sp.n_heads          = H;
			sp.head_dim         = hd;
			sp.is_batched       = batched ? 1u : 0u;
			sp.record_history   = rec_s ? 1u : 0u;
			sp.max_hist_slots   = rec_hist ? rec_history_max_slots_ : 0u;
			sp.hist_slot_offset = rec_hist ? st.hist_ssm_cursor : 0u;
			sp.state_is_bf16    =
				(state_coord_.live_state_format() == RecurrentStateFormat::Bf16) ? 1u : 0u;
			[enc setComputePipelineState:pso_kda_step_];
			[enc setBuffer:kda_q_buf_ offset:0 atIndex:0];
			[enc setBuffer:kda_k_buf_ offset:0 atIndex:1];
			[enc setBuffer:kda_v_buf_ offset:0 atIndex:2];
			[enc setBuffer:kda_f_buf_ offset:0 atIndex:3];
			[enc setBuffer:kda_b_buf_ offset:0 atIndex:4];
			[enc setBuffer:st.delta_s offset:s_off atIndex:5];
			[enc setBuffer:kda_y_buf_ offset:0 atIndex:6];
			[enc setBuffer:(rec_s ? st.hist_s : dummy_buf_) offset:0 atIndex:7];
			if (batched)
				[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:8];
			else
				[enc setBuffer:dummy_buf_ offset:0 atIndex:8];
			[enc setBytes:&sp length:sizeof(sp) atIndex:9];
			[enc dispatchThreadgroups:MTLSizeMake((hd + 3u) / 4u, H, sp.n_items) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		}

		/* rmsnorm(y; o_norm) * sigmoid(g_raw) per head, in place */
		{
			Glm5KdaOutGateParams op{};
			op.n_tokens = n;
			op.n_heads  = H;
			op.head_dim = hd;
			op.eps      = cfg_.rms_eps;
			[enc setComputePipelineState:pso_kda_out_gate_];
			[enc setBuffer:kda_y_buf_ offset:0 atIndex:0];
			[enc setBuffer:kda_g_buf_ offset:0 atIndex:1];
			[enc setBuffer:a.o_norm_w offset:0 atIndex:2];
			[enc setBytes:&op length:sizeof(op) atIndex:3];
			[enc dispatchThreadgroups:MTLSizeMake(H, n, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		}

		if (rec_hist && (rec_conv || rec_s))
			st.hist_ssm_cursor += n;

		encode_matmul(enc, kda_y_buf_, n, lw.attn_output, nil, proj_buf_);
	}

	void encode_attention_sublayer_impl(id<MTLComputeCommandEncoder> enc,
	                                    const MetalLayerWeights &lw, MetalLayerState &st,
	                                    const SlotBatchSpec &spec, uint32_t global_layer = 0u,
	                                    bool tap_capture = false) const
	{
		const uint32_t n_tokens = spec.n_tokens;
		id<MTLBuffer> norm_dst = cfg_.parallel_attn_ffn ? par_norm_buf_ : x_norm_buf_;
		if (lw.hc_attn.valid) {
			encode_mhc_pre_mix(enc, hidden_buf_, 0u, lw.hc_attn,
					   n_tokens, x_norm_buf_, mhc_inject_buf_);
			if (tap_capture && global_layer > 0u) {
				if (!d2_tap_layers_.empty())
					encode_d2_capture_mhc_taps(enc, global_layer, n_tokens);
				if (!e3_tap_layers_.empty())
					encode_e3_capture_mhc_taps(enc, global_layer, n_tokens);
			}
		} else if (lw.glm5_hc_attn.valid) {
			encode_glm5_mhc_pre(enc, lw.glm5_hc_attn, lw.attn_norm_w, n_tokens);
		} else if (cfg_.use_layer_norm) {
			encode_layernorm(enc, hidden_buf_, lw.attn_norm_w, lw.attn_norm_b, norm_dst,
			                 n_tokens, cfg_.d_model);
		} else {
			encode_rmsnorm(enc, hidden_buf_, 0u, lw.attn_norm_w, norm_dst, n_tokens,
			               cfg_.d_model, cfg_.rms_eps);
		}

		/* Nemotron-H MlpOnly / MoeOnly: the single pre-norm above is the whole attention-side work. */
		if (layer_kind_is_ffn_only(lw.kind))
			return;

		const bool is_standard_full = !lw.kda.present && !lw.dsa.present &&
		                              !lw.mla.present &&
		                              lw.kind == LayerKind::FullAttention;
		if (cfg_.parallel_attn_ffn && !is_standard_full)
			encode_copy_f32(enc, par_norm_buf_, x_norm_buf_, n_tokens * cfg_.d_model);

		if (lw.kda.present)
			encode_kda_attention_impl(enc, lw, st, spec);
		else if (lw.dsa.present)
			encode_dsa_attention_impl(enc, lw, st, spec);
		else if (lw.mla.present)
			encode_mla_attention_impl(enc, lw, st, spec);
		else if (lw.kind == LayerKind::FullAttention)
			encode_full_attention_impl(enc, lw, st, spec, norm_dst);
		else if (lw.kind == LayerKind::Mamba2)
			encode_mamba2_impl(enc, lw, st, spec);
		else if (lw.kind == LayerKind::ShortConv)
			encode_shortconv_impl(enc, lw, st, spec);
		else
			encode_linear_attention_impl(enc, lw, st, spec);

		if (lw.hc_attn.valid)
			encode_mhc_post_combine(enc, hidden_buf_, proj_buf_, mhc_inject_buf_, n_tokens);
		else if (lw.glm5_hc_attn.valid)
			encode_glm5_mhc_post(enc, proj_buf_, n_tokens);
		else {
			if (lw.attn_post_norm_w != nil)
				encode_rmsnorm(enc, proj_buf_, 0u, lw.attn_post_norm_w, proj_buf_,
				               n_tokens, cfg_.d_model, cfg_.rms_eps);
			encode_block_residual(enc, hidden_buf_, proj_buf_, n_tokens * cfg_.d_model);
		}
	}

	/* ------------------------------------------------------------------ */
	/* FFN / MoE encoding helpers                                         */
	/* ------------------------------------------------------------------ */

	void encode_pre_ffn_norm(id<MTLComputeCommandEncoder> enc,
				 const MetalLayerWeights &lw,
				 uint32_t n_tokens) const
	{
		if (cfg_.parallel_attn_ffn)
			return;
		/* Nemotron-H FFN-only blocks reuse the single pre-norm already in x_norm_buf_; mixer blocks have no FFN. */
		if (cfg_.single_sublayer_blocks)
			return;
		if (lw.hc_ffn.valid) {
			encode_mhc_pre_mix(enc, hidden_buf_, 0u, lw.hc_ffn,
					   n_tokens, x_norm_buf_, mhc_inject_buf_);
		} else if (lw.glm5_hc_ffn.valid) {
			encode_glm5_mhc_pre(enc, lw.glm5_hc_ffn, lw.ffn_norm_w, n_tokens);
		} else if (cfg_.use_layer_norm) {
			encode_layernorm(enc, hidden_buf_, lw.ffn_norm_w, lw.ffn_norm_b,
			                 x_norm_buf_, n_tokens, cfg_.d_model);
		} else {
			encode_rmsnorm(enc, hidden_buf_, 0u, lw.ffn_norm_w, x_norm_buf_,
				       n_tokens, cfg_.d_model, cfg_.rms_eps);
		}
	}

	void encode_post_ffn_residual(id<MTLComputeCommandEncoder> enc,
				      const MetalLayerWeights &lw,
				      uint32_t n_tokens,
				      id<MTLBuffer> ffn_out) const
	{
		if (lw.hc_ffn.valid)
			encode_mhc_post_combine(enc, hidden_buf_, ffn_out, mhc_inject_buf_, n_tokens);
		else if (lw.glm5_hc_ffn.valid)
			encode_glm5_mhc_post(enc, ffn_out, n_tokens);
		else {
			if (lw.ffn_post_norm_w != nil)
				encode_rmsnorm(enc, ffn_out, 0u, lw.ffn_post_norm_w, ffn_out,
				               n_tokens, cfg_.d_model, cfg_.rms_eps);
			encode_block_residual(enc, hidden_buf_, ffn_out, n_tokens * cfg_.d_model);
		}
	}

	void encode_dense_swiglu_body(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                              uint32_t n_tokens, id<MTLBuffer> out_buf,
	                              id<MTLBuffer> ffn_in = nil) const
	{
		id<MTLBuffer> x_in = (ffn_in != nil) ? ffn_in : x_norm_buf_;
		if (!lw.has_ffn_gate_up && !lw.ffn_gate.valid()) {
			/* 2-matrix non-gated FFN (Nemotron-H): up -> ReLU^2 -> down */
			const uint32_t n_up = n_tokens * lw.ffn_up.R;
			encode_matmul(enc, x_in, n_tokens, lw.ffn_up, lw.ffn_up_bias, ffn_up_buf_);
			ElemParams ep{n_up};
			[enc setComputePipelineState:pso_relu2_];
			[enc setBuffer:ffn_up_buf_ offset:0 atIndex:0];
			[enc setBytes:&ep length:sizeof(ep) atIndex:1];
			dispatch_1d(enc, pso_relu2_, n_up);
			encode_matmul(enc, ffn_up_buf_, n_tokens, lw.ffn_down, lw.ffn_down_bias,
			              out_buf);
			return;
		}
		if (lw.has_ffn_gate_up) {
			const uint32_t d_ff = lw.ffn_down.K;
			const uint32_t n_ff = n_tokens * d_ff;

			encode_matmul(enc, x_in, n_tokens, lw.ffn_gate_up, lw.ffn_gate_up_bias,
			              fused_gate_up_buf_);

			if (cfg_.ffn_act != FfnActivation::GeGluTanh &&
			    cfg_.ffn_act != FfnActivation::GeGluExact && cfg_.is_glm5() &&
			    cfg_.swiglu_limit > 0.0f) {
				SwigluLimitParams sp{};
				sp.count = n_ff;
				sp.limit = cfg_.swiglu_limit;
				sp.d_ff = d_ff;
				sp.fused = 1u;
				[enc setComputePipelineState:pso_swiglu_limit_];
				[enc setBuffer:fused_gate_up_buf_ offset:0 atIndex:0];
				[enc setBuffer:dummy_buf_ offset:0 atIndex:1];
				[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:2];
				[enc setBytes:&sp length:sizeof(sp) atIndex:3];
				dispatch_1d(enc, pso_swiglu_limit_, n_ff);
			} else {
				MetalGeGluParams gp{};
				gp.n_rows = n_tokens;
				gp.d_ff = d_ff;
				gp.mode =
					(cfg_.ffn_act == FfnActivation::GeGluExact)
						? 0u
						: ((cfg_.ffn_act == FfnActivation::GeGluTanh) ? 1u
				                                                              : 2u);
				gp.fused = 1u;
				[enc setComputePipelineState:pso_geglu_];
				[enc setBuffer:fused_gate_up_buf_ offset:0 atIndex:0];
				[enc setBuffer:dummy_buf_ offset:0 atIndex:1];
				[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:2];
				[enc setBytes:&gp length:sizeof(gp) atIndex:3];
				dispatch_1d(enc, pso_geglu_, n_ff);
			}

			encode_matmul(enc, ffn_gate_buf_, n_tokens, lw.ffn_down, lw.ffn_down_bias,
			              out_buf);
			return;
		}

		const uint32_t d_ff = lw.ffn_gate.R;
		const uint32_t n_ff = n_tokens * d_ff;

		encode_matmul(enc, x_in, n_tokens, lw.ffn_gate, lw.ffn_gate_bias, ffn_gate_buf_);
		encode_matmul(enc, x_in, n_tokens, lw.ffn_up, lw.ffn_up_bias, ffn_up_buf_);

		if (cfg_.is_glm5() && cfg_.swiglu_limit > 0.0f) {
			SwigluLimitParams sp{};
			sp.count = n_ff;
			sp.limit = cfg_.swiglu_limit;
			[enc setComputePipelineState:pso_swiglu_limit_];
			[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:0];
			[enc setBuffer:ffn_up_buf_ offset:0 atIndex:1];
			[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:2];
			[enc setBytes:&sp length:sizeof(sp) atIndex:3];
			dispatch_1d(enc, pso_swiglu_limit_, n_ff);
		} else if (cfg_.ffn_act == FfnActivation::GeGluTanh &&
		           std::isfinite(lw.ffn_sparsity_std_mul)) {
			GaussianTopkGegluParams gp{n_tokens, d_ff, lw.ffn_sparsity_std_mul, 0u};
			[enc setComputePipelineState:pso_gaussian_geglu_];
			[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:0];
			[enc setBuffer:ffn_up_buf_ offset:0 atIndex:1];
			[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:2];
			[enc setBytes:&gp length:sizeof(gp) atIndex:3];
			[enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1u, 1u)
				threadsPerThreadgroup:
					MTLSizeMake(std::min<NSUInteger>(
							    (d_ff <= 128u) ? 128u : 256u,
							    [pso_gaussian_geglu_
								    maxTotalThreadsPerThreadgroup]),
			                            1u, 1u)];
		} else {
			ElemParams ep{n_ff};
			id<MTLComputePipelineState> act_pso =
				(cfg_.ffn_act == FfnActivation::GeGluTanh) ? pso_geglu_mul_
									   : pso_swiglu_;
			[enc setComputePipelineState:act_pso];
			[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:0];
			[enc setBuffer:ffn_up_buf_ offset:0 atIndex:1];
			[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:2];
			[enc setBytes:&ep length:sizeof(ep) atIndex:3];
			dispatch_1d(enc, act_pso, n_ff);
		}

		encode_matmul(enc, ffn_gate_buf_, n_tokens, lw.ffn_down, lw.ffn_down_bias, out_buf);
	}

	/* ------------------------------------------------------------------ */
	/* Bidirectional encoder (BERT / XLM-R / ModernBERT / EmbeddingGemma)  */
	/* ------------------------------------------------------------------ */

	void encode_layernorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> w,
	                      id<MTLBuffer> b, id<MTLBuffer> out, uint32_t n_rows, uint32_t dim,
	                      size_t x_byte_offset = 0u) const
	{
		if (n_rows == 0u || dim == 0u)
			return;
		MetalLayerNormParams p{};
		p.n_rows = n_rows;
		p.dim = dim;
		p.eps = cfg_.rms_eps;
		p.has_bias = (b != nil) ? 1u : 0u;

		[enc setComputePipelineState:pso_layernorm_];
		[enc setBuffer:x offset:static_cast<NSUInteger>(x_byte_offset) atIndex:0];
		[enc setBuffer:w offset:0 atIndex:1];
		[enc setBuffer:(b != nil ? b : dummy_buf_) offset:0 atIndex:2];
		[enc setBuffer:out offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];

		const NSUInteger tg = (dim <= 128u) ? 128u : 256u;
		[enc dispatchThreadgroups:MTLSizeMake(n_rows, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
	}

	void encode_layernorm_heads_2d(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
	                               id<MTLBuffer> w, uint32_t n_tokens, uint32_t n_heads,
	                               uint32_t head_dim) const
	{
		if (n_tokens == 0u || n_heads == 0u || head_dim == 0u)
			return;
		MetalLayerNormHeads2DParams p{};
		p.n_tokens = n_tokens;
		p.n_heads = n_heads;
		p.head_dim = head_dim;
		p.eps = cfg_.rms_eps;

		[enc setComputePipelineState:pso_layernorm_heads_2d_];
		[enc setBuffer:x offset:0 atIndex:0];
		[enc setBuffer:w offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];

		const NSUInteger tg = (head_dim <= 128u) ? 128u : 256u;
		[enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_tokens) * n_heads,
		                                      1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
	}

	/* Pre-sublayer norm: LayerNorm (ModernBERT) or RMSNorm (Gemma 3 / Qwen3-style). */
	void encode_encoder_norm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> w,
	                         id<MTLBuffer> b, id<MTLBuffer> out, uint32_t n_rows) const
	{
		if (cfg_.encoder.use_layer_norm)
			encode_layernorm(enc, x, w, b, out, n_rows, cfg_.d_model);
		else
			encode_rmsnorm(enc, x, 0u, w, out, n_rows, cfg_.d_model, cfg_.rms_eps);
	}

	/* Adds the sublayer output (proj_buf_) into the residual stream per the checkpoint's norm placement. */
	void encode_encoder_residual(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> post_w,
	                             id<MTLBuffer> post_b, uint32_t n_tokens) const
	{
		const uint32_t d = cfg_.d_model;
		if (cfg_.encoder.post_norm) {
			encode_add_residual(enc, hidden_buf_, proj_buf_, n_tokens * d);
			encode_layernorm(enc, hidden_buf_, post_w, post_b, hidden_buf_, n_tokens,
			                 d);
			return;
		}
		if (cfg_.encoder.has_post_sublayer_norm)
			encode_rmsnorm(enc, proj_buf_, 0u, post_w, proj_buf_, n_tokens, d,
			               cfg_.rms_eps);
		encode_add_residual(enc, hidden_buf_, proj_buf_, n_tokens * d);
	}

	void encode_bidir_layer(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                        uint32_t layer, uint32_t n_tokens) const
	{
		const uint32_t nh = cfg_.n_heads;
		const uint32_t nkvh = cfg_.n_kv_heads;
		const uint32_t hd = cfg_.head_dim;
		const bool pre_norm = !cfg_.encoder.post_norm;

		/* Attention sublayer */
		id<MTLBuffer> attn_in = hidden_buf_;
		if (pre_norm && lw.attn_norm_w != nil) {
			encode_encoder_norm(enc, hidden_buf_, lw.attn_norm_w, lw.attn_norm_b,
			                    x_norm_buf_, n_tokens);
			attn_in = x_norm_buf_;
		}

		encode_matmul(enc, attn_in, n_tokens, lw.attn_q, lw.attn_q_bias, q_raw_buf_);
		encode_matmul(enc, attn_in, n_tokens, lw.attn_k, lw.attn_k_bias, k_buf_);
		encode_matmul(enc, attn_in, n_tokens, lw.attn_v, lw.attn_v_bias, v_buf_);

		if (lw.attn_q_norm_w != nil)
			encode_rmsnorm(enc, q_raw_buf_, 0u, lw.attn_q_norm_w, q_raw_buf_,
			               n_tokens * nh, hd, cfg_.rms_eps);
		if (lw.attn_k_norm_w != nil)
			encode_rmsnorm(enc, k_buf_, 0u, lw.attn_k_norm_w, k_buf_, n_tokens * nkvh,
			               hd, cfg_.rms_eps);

		if (cfg_.encoder.use_rope) {
			const uint32_t rdim = (cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : hd;
			if (rdim >= 2u) {
				const bool use_local = rope_uses_local_table(cfg_, layer) &&
				                       rope_inv_freq_local_buf_ != nil;
				id<MTLBuffer> rope_tbl =
					use_local ? rope_inv_freq_local_buf_ : rope_inv_freq_buf_;
				const float rope_ms = use_local ? 1.0f : rope_mscale_;
				encode_rope(enc, q_raw_buf_, n_tokens, nh, hd, rdim, 0u, nullptr,
				            cfg_.rope_neox, rope_tbl, rope_ms);
				encode_rope(enc, k_buf_, n_tokens, nkvh, hd, rdim, 0u, nullptr,
				            cfg_.rope_neox, rope_tbl, rope_ms);
			}
		}

		MetalBidirAttnParams ap{};
		ap.n_tokens = n_tokens;
		ap.n_heads = nh;
		ap.n_kv_heads = nkvh;
		ap.head_dim = hd;
		ap.swa_radius = encoder_swa_radius(cfg_, layer);
		ap.scale = (cfg_.encoder.attn_scale_override > 0.0f)
		                   ? cfg_.encoder.attn_scale_override
		                   : (1.0f / std::sqrtf(static_cast<float>(hd)));
		[enc setComputePipelineState:pso_bidir_attn_];
		[enc setBuffer:q_raw_buf_ offset:0 atIndex:0];
		[enc setBuffer:k_buf_ offset:0 atIndex:1];
		[enc setBuffer:v_buf_ offset:0 atIndex:2];
		[enc setBuffer:attn_out_buf_ offset:0 atIndex:3];
		[enc setBytes:&ap length:sizeof(ap) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake(nh, n_tokens, 1u)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

		encode_matmul(enc, attn_out_buf_, n_tokens, lw.attn_output, lw.attn_output_bias,
		              proj_buf_);
		encode_encoder_residual(enc, lw.attn_post_norm_w, lw.attn_post_norm_b, n_tokens);

		/* FFN sublayer */
		id<MTLBuffer> ffn_in = hidden_buf_;
		if (pre_norm && lw.ffn_norm_w != nil) {
			encode_encoder_norm(enc, hidden_buf_, lw.ffn_norm_w, lw.ffn_norm_b,
			                    x_norm_buf_, n_tokens);
			ffn_in = x_norm_buf_;
		}

		const FfnActivation act = cfg_.encoder.ffn_act;
		const uint32_t act_mode = (act == FfnActivation::SwiGlu)
		                                  ? 2u
		                                  : ((act == FfnActivation::GeluTanh ||
		                                      act == FfnActivation::GeGluTanh)
		                                             ? 1u
		                                             : 0u);
		const uint32_t d_ff = lw.ffn_down.K;
		const uint32_t n_ff = n_tokens * d_ff;
		id<MTLBuffer> act_buf = ffn_gate_buf_;

		if (lw.has_ffn_gate_up) {
			encode_matmul(enc, ffn_in, n_tokens, lw.ffn_gate_up, lw.ffn_gate_up_bias,
			              fused_gate_up_buf_);
			MetalGeGluParams gp{};
			gp.n_rows = n_tokens;
			gp.d_ff = d_ff;
			gp.mode = act_mode;
			gp.fused = 1u;
			[enc setComputePipelineState:pso_geglu_];
			[enc setBuffer:fused_gate_up_buf_ offset:0 atIndex:0];
			[enc setBuffer:dummy_buf_ offset:0 atIndex:1];
			[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:2];
			[enc setBytes:&gp length:sizeof(gp) atIndex:3];
			dispatch_1d(enc, pso_geglu_, n_ff);
		} else if (!lw.ffn_gate.valid()) {
			encode_matmul(enc, ffn_in, n_tokens, lw.ffn_up, lw.ffn_up_bias,
			              ffn_up_buf_);
			MetalGeluParams gp{};
			gp.count = n_ff;
			gp.mode = act_mode;
			[enc setComputePipelineState:pso_gelu_];
			[enc setBuffer:ffn_up_buf_ offset:0 atIndex:0];
			[enc setBytes:&gp length:sizeof(gp) atIndex:1];
			dispatch_1d(enc, pso_gelu_, n_ff);
			act_buf = ffn_up_buf_;
		} else {
			encode_matmul(enc, ffn_in, n_tokens, lw.ffn_gate, lw.ffn_gate_bias,
			              ffn_gate_buf_);
			encode_matmul(enc, ffn_in, n_tokens, lw.ffn_up, lw.ffn_up_bias,
			              ffn_up_buf_);
			if (act == FfnActivation::SwiGlu) {
				ElemParams ep{n_ff};
				[enc setComputePipelineState:pso_swiglu_];
				[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:0];
				[enc setBuffer:ffn_up_buf_ offset:0 atIndex:1];
				[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:2];
				[enc setBytes:&ep length:sizeof(ep) atIndex:3];
				dispatch_1d(enc, pso_swiglu_, n_ff);
			} else {
				MetalGeGluParams gp{};
				gp.n_rows = n_tokens;
				gp.d_ff = d_ff;
				gp.mode = act_mode;
				gp.fused = 0u;
				[enc setComputePipelineState:pso_geglu_];
				[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:0];
				[enc setBuffer:ffn_up_buf_ offset:0 atIndex:1];
				[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:2];
				[enc setBytes:&gp length:sizeof(gp) atIndex:3];
				dispatch_1d(enc, pso_geglu_, n_ff);
			}
		}

		encode_matmul(enc, act_buf, n_tokens, lw.ffn_down, lw.ffn_down_bias, proj_buf_);
		encode_encoder_residual(enc, lw.ffn_post_norm_w, lw.ffn_post_norm_b, n_tokens);
	}

	int run_bidir_layers_metal(uint32_t layer_start, uint32_t layer_end, uint32_t n_tokens)
	{
		if (layer_start < layer_start_ || layer_end > layer_end_ ||
		    layer_start > layer_end || n_tokens == 0u)
			return -EINVAL;
		if (scratch_tokens_ < n_tokens || hidden_buf_ == nil)
			return -EINVAL;
		if (layer_start == layer_end)
			return 0;
		if (!active_lora_by_key_.empty()) {
			int rc = ensure_lora_tmp_buf(n_tokens);
			if (rc != 0)
				return rc;
		}

		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			for (uint32_t l = layer_start; l < layer_end; l++)
				encode_bidir_layer(enc, layers_[l - layer_start_], l, n_tokens);

			[enc endEncoding];
			commit_cb(cb);
		}
		h_nextn_tokens_ = 0u;
		return 0;
	}

	void encode_moe_router_topk(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                            uint32_t n_tokens) const
	{
		MoeRouterParams rp{};
		rp.n_tokens = n_tokens;
		rp.n_experts = cfg_.n_experts;
		rp.top_k = cfg_.n_experts_used;
		rp.norm_weights =
			(cfg_.moe_router_sigmoid ? cfg_.norm_topk_prob : cfg_.expert_weights_norm)
				? 1u
				: 0u;
		rp.weights_scale = cfg_.expert_weights_scale;
		rp.softmax_after_topk = cfg_.moe_softmax_after_topk ? 1u : 0u;
		rp.sigmoid = cfg_.moe_router_sigmoid ? 1u : 0u;
		rp.has_per_expert_scale = (lw.moe_per_expert_scale != nil) ? 1u : 0u;

		[enc setComputePipelineState:pso_moe_router_];
		[enc setBuffer:moe_logits_buf_ offset:0 atIndex:0];
		[enc setBuffer:moe_exp_ids_buf_ offset:0 atIndex:1];
		[enc setBuffer:moe_exp_weights_buf_ offset:0 atIndex:2];
		[enc setBytes:&rp length:sizeof(rp) atIndex:3];
		[enc setBuffer:(lw.moe_per_expert_scale != nil ? lw.moe_per_expert_scale
		                                               : dummy_buf_)
			 offset:0
			atIndex:4];
		const size_t tg_bytes = align16(static_cast<size_t>(cfg_.n_experts) *
		                                (sizeof(float) + sizeof(uint8_t)));
		[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(tg_bytes) atIndex:0];
		[enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1u, 1u)
		    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	/*
	 * Router logits + expert selection. DeepSeek-family MLA checkpoints route with moe_router_noaux_tc
	 * (sigmoid + score-correction bias or softmax, group-limited top-k); every other architecture keeps
	 * the softmax top-k of moe_router_topk.
	 */
	void encode_moe_route(id<MTLComputeCommandEncoder> enc,
			      const MetalLayerWeights &lw,
			      uint32_t n_tokens) const
	{
		id<MTLBuffer> pre_gate_bias =
			(cfg_.moe_router_bias_pre_gate && lw.moe_router_bias != nil)
				? lw.moe_router_bias
				: nil;
		if (cfg_.moe_router_rms_scale) {
			if (lw.moe_router_scale == nil) {
				pending_error_ = true;
				return;
			}
			const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(cfg_.d_model));
			encode_rmsnorm(enc, hidden_buf_, 0u, lw.moe_router_scale, x_norm_buf_,
			               n_tokens, cfg_.d_model, cfg_.rms_eps);
			encode_vec_scale(enc, x_norm_buf_, n_tokens * cfg_.d_model, inv_sqrt_d);
		}
		encode_matmul(enc, x_norm_buf_, n_tokens, lw.ffn_gate_inp, pre_gate_bias,
		              moe_logits_buf_);
		if (!cfg_.uses_noaux_tc_router()) {
			encode_moe_router_topk(enc, lw, n_tokens);
			return;
		}

		MlaRouterParams rp{};
		rp.n_tokens     = n_tokens;
		rp.n_experts    = cfg_.n_experts;
		rp.top_k        = cfg_.n_experts_used;
		rp.n_group      = cfg_.n_group;
		rp.topk_group   = cfg_.topk_group;
		rp.norm_topk    = cfg_.norm_topk_prob ? 1u : 0u;
		rp.sigmoid      = cfg_.moe_router_sigmoid ? 1u : 0u;
		rp.has_bias     = (lw.moe_router_bias != nil) ? 1u : 0u;
		rp.routed_scale = cfg_.routed_scaling_factor;

		[enc setComputePipelineState:pso_mla_router_];
		[enc setBuffer:moe_logits_buf_ offset:0 atIndex:0];
		[enc setBuffer:(lw.moe_router_bias != nil ? lw.moe_router_bias : dummy_buf_) offset:0 atIndex:1];
		[enc setBuffer:moe_exp_ids_buf_ offset:0 atIndex:2];
		[enc setBuffer:moe_exp_weights_buf_ offset:0 atIndex:3];
		[enc setBytes:&rp length:sizeof(rp) atIndex:4];
		const size_t groups   = std::max<size_t>(1u, cfg_.n_group);
		const size_t tg_bytes = align16((2u * static_cast<size_t>(cfg_.n_experts) + 2u * groups) * sizeof(float));
		[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(tg_bytes) atIndex:0];
		[enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1u, 1u)
		    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	/*
	 * Expert-id window the MoE kernels see: [exp_start, exp_end) for a resident layer, or the slot
	 * range [0, moe_cache_slots) of a cached layer (router ids are remapped to slot ids per wave).
	 */
	static uint32_t moe_window_start(const MetalLayerWeights &lw)
	{
		return lw.moe_cached ? 0u : lw.exp_start;
	}

	static uint32_t moe_window_end(const MetalLayerWeights &lw)
	{
		return lw.moe_cached ? lw.moe_cache_slots : lw.exp_end;
	}

	/*
	 * Token-grouped MoE prefill: moe_group_tokens (on-chip counting sort of the routed
	 * (token, k-slot) pairs by local expert, plus the indirect dispatch records) ->
	 * moe_gather_sorted_x -> grouped gate/up SwiGLU GEMM -> grouped down GEMM ->
	 * moe_ungroup_weighted_reduce. Everything stays in the current command buffer (no CPU
	 * readback, no device atomics). Returns true when `out_buf` was produced by the grouped
	 * path; false sends the caller to the per-token kernels (small batches, the Scalar
	 * path, more than 512 local experts, formats without grouped kernels, mixed
	 * gate/up quantization).
	 */
	bool layer_uses_custom_moe_gu(const MetalLayerWeights &lw) const
	{
		return (cfg_.ffn_act == FfnActivation::GptOssSwiGlu) ||
		       (cfg_.moe_ffn_act == FfnActivation::GeGluTanh) ||
		       (lw.moe_fused_gate_up && cfg_.moe_gate_up_interleaved) ||
		       cfg_.moe_scale_input || (!cfg_.uses_mla() && cfg_.swiglu_limit > 0.0f) ||
		       lw.moe_gate_up_exps_bias != nil || lw.moe_gate_exps_bias != nil ||
		       lw.moe_up_exps_bias != nil;
	}

	MoeGptOssSwiGluParams make_moe_swiglu_params(const MetalLayerWeights &lw,
	                                             uint32_t n_rows) const
	{
		MoeGptOssSwiGluParams sp{};
		sp.n_rows = n_rows;
		sp.top_k = cfg_.n_experts_used;
		sp.d_ff_exp = cfg_.d_ff_expert;
		sp.exp_start = moe_window_start(lw);
		sp.exp_end = moe_window_end(lw);
		sp.is_fused = lw.moe_fused_gate_up ? 1u : 0u;
		sp.is_interleaved =
			(lw.moe_fused_gate_up && cfg_.moe_gate_up_interleaved) ? 1u : 0u;
		sp.use_gptoss_act = (cfg_.ffn_act == FfnActivation::GptOssSwiGlu) ? 1u : 0u;
		sp.has_gu_bias =
			(lw.moe_fused_gate_up && lw.moe_gate_up_exps_bias != nil) ? 1u : 0u;
		sp.has_g_bias = (!lw.moe_fused_gate_up && lw.moe_gate_exps_bias != nil) ? 1u : 0u;
		sp.has_u_bias = (!lw.moe_fused_gate_up && lw.moe_up_exps_bias != nil) ? 1u : 0u;
		sp.scale_input = cfg_.moe_scale_input ? 1u : 0u;
		sp.limit = cfg_.swiglu_limit;
		sp.alpha = cfg_.swiglu_alpha;
		sp.up_bias = cfg_.swiglu_up_bias;
		sp.use_geglu_tanh = (cfg_.moe_ffn_act == FfnActivation::GeGluTanh) ? 1u : 0u;
		return sp;
	}

	bool encode_moe_grouped_experts(id<MTLComputeCommandEncoder> enc,
					const MetalLayerWeights &lw,
					uint32_t n_tokens,
					id<MTLBuffer> out_buf) const
	{
		const MatmulPath path = active_matmul_path();
		const uint32_t n_local = moe_window_end(lw) - moe_window_start(lw);
		const uint32_t top_k = cfg_.n_experts_used;
		const uint32_t d_ff_exp = cfg_.d_ff_expert;
		const uint32_t d_model = cfg_.d_model;
		const bool custom_gu = layer_uses_custom_moe_gu(lw);
		if (n_tokens < kMoeGroupMinTokens || path == MatmulPath::Scalar || top_k == 0u ||
		    n_local == 0u || n_local > METAL_MOE_GROUP_MAX_LOCAL_EXPERTS ||
		    n_local > moe_group_experts_cap_ ||
		    moe_sorted_x_buf_ == nil || n_tokens > scratch_tokens_)
			return false;
		if (custom_gu && (moe_raw_gu_buf_ == nil || moe_indirect_gu_buf_ == nil ||
		                  (cfg_.moe_scale_input && moe_sorted_weights_buf_ == nil)))
			return false;
		/* Under Auto, stay on per-token MoE until experts average >= 4 routed rows
		 * (engages grouped MoE at default M=128 prefill chunks on 256-expert models
		 * while keeping small M=8..32 batches on per-token GEMV).
		 * Explicit Wmma/Mpp keep the kMoeGroupMinTokens (8) contract for exact/perf gates. */
		if (matmul_path_ == MatmulPath::Auto &&
		    static_cast<uint64_t>(n_tokens) * top_k < 4ULL * n_local)
			return false;
		const MetalExpertWeight &gate_w = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps : lw.ffn_gate_exps;
		const MetalExpertWeight &up_w   = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps : lw.ffn_up_exps;
		const MetalExpertWeight &down_w = lw.ffn_down_exps;
		const uint32_t tile_m = (path == MatmulPath::Mpp) ? METAL_MATMUL_BM_MPP : METAL_MATMUL_BM_MMA;
		const uint32_t n_rows = n_tokens * top_k;
		if (!quant_reg_.supports_grouped_moe_layer(gate_w, up_w, lw.moe_fused_gate_up,
							   down_w, n_rows))
			return false;

		MetalMoeGroupParams gp{};
		gp.n_tokens     = n_tokens;
		gp.top_k        = top_k;
		gp.exp_start = moe_window_start(lw);
		gp.exp_end = moe_window_end(lw);
		gp.tile_m       = tile_m;
		gp.gate_up_cols = d_ff_exp;
		gp.down_cols    = d_model;
		gp.col_tile     = METAL_MATMUL_BN;
		[enc setComputePipelineState:pso_moe_group_];
		[enc setBuffer:moe_exp_ids_buf_ offset:0 atIndex:0];
		[enc setBuffer:moe_expert_offsets_buf_ offset:0 atIndex:1];
		[enc setBuffer:moe_tile_offsets_buf_ offset:0 atIndex:2];
		[enc setBuffer:moe_sorted_idx_buf_ offset:0 atIndex:3];
		[enc setBuffer:moe_tok_slot_buf_ offset:0 atIndex:4];
		[enc setBuffer:moe_tile_map_buf_ offset:0 atIndex:5];
		[enc setBuffer:moe_indirect_buf_ offset:0 atIndex:6];
		[enc setBytes:&gp length:sizeof(gp) atIndex:7];
		[enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
		    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

		if (cfg_.moe_scale_input) {
			[enc setComputePipelineState:pso_moe_scatter_weights_];
			[enc setBuffer:moe_tok_slot_buf_ offset:0 atIndex:0];
			[enc setBuffer:moe_exp_weights_buf_ offset:0 atIndex:1];
			[enc setBuffer:moe_sorted_weights_buf_ offset:0 atIndex:2];
			[enc setBytes:&n_rows length:sizeof(n_rows) atIndex:3];
			dispatch_1d(enc, pso_moe_scatter_weights_, n_rows);
		}

		MetalMoeGatherParams ga{};
		ga.d_model  = d_model;
		ga.n_local  = n_local;
		ga.max_rows = n_rows;
		[enc setComputePipelineState:pso_moe_gather_];
		[enc setBuffer:x_norm_buf_ offset:0 atIndex:0];
		[enc setBuffer:moe_sorted_idx_buf_ offset:0 atIndex:1];
		[enc setBuffer:moe_expert_offsets_buf_ offset:0 atIndex:2];
		[enc setBuffer:moe_sorted_x_buf_ offset:0 atIndex:3];
		[enc setBytes:&ga length:sizeof(ga) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake((d_model + 255u) / 256u, n_rows, 1u)
		    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

		int rc = 0;
		if (custom_gu) {
			const uint32_t gu_cols = lw.moe_fused_gate_up ? (2u * d_ff_exp) : d_ff_exp;
			[enc setComputePipelineState:pso_moe_set_gu_indirect_];
			[enc setBuffer:moe_indirect_buf_ offset:0 atIndex:0];
			[enc setBuffer:moe_indirect_gu_buf_ offset:0 atIndex:1];
			[enc setBytes:&gu_cols length:sizeof(gu_cols) atIndex:2];
			[enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
				threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

			if (lw.moe_fused_gate_up) {
				rc = quant_reg_.encode_moe_grouped_down(
					enc, moe_sorted_x_buf_, lw.ffn_gate_up_exps,
					moe_tile_map_buf_, moe_indirect_gu_buf_, moe_raw_gu_buf_,
					d_model, 2u * d_ff_exp, path, n_rows);
			} else {
				rc = quant_reg_.encode_moe_grouped_down(
					enc, moe_sorted_x_buf_, lw.ffn_gate_exps, moe_tile_map_buf_,
					moe_indirect_gu_buf_, moe_act_buf_, d_model, d_ff_exp, path,
					n_rows);
				if (rc == 0) {
					rc = quant_reg_.encode_moe_grouped_down(
						enc, moe_sorted_x_buf_, lw.ffn_up_exps,
						moe_tile_map_buf_, moe_indirect_gu_buf_,
						moe_raw_gu_buf_, d_model, d_ff_exp, path, n_rows);
				}
			}
			if (rc == -ENOTSUP)
				return false;
			if (rc == 0) {
				const MoeGptOssSwiGluParams sp = make_moe_swiglu_params(lw, n_rows);
				[enc setComputePipelineState:pso_moe_gptoss_swiglu_grp_];
				[enc setBuffer:moe_raw_gu_buf_ offset:0 atIndex:0];
				[enc setBuffer:(lw.moe_gate_up_exps_bias != nil
				                        ? lw.moe_gate_up_exps_bias
				                        : dummy_buf_)
					 offset:0
					atIndex:1];
				[enc setBuffer:(lw.moe_gate_exps_bias != nil ? lw.moe_gate_exps_bias
				                                             : dummy_buf_)
					 offset:0
					atIndex:2];
				[enc setBuffer:(lw.moe_up_exps_bias != nil ? lw.moe_up_exps_bias
				                                           : dummy_buf_)
					 offset:0
					atIndex:3];
				[enc setBuffer:moe_tile_map_buf_ offset:0 atIndex:4];
				[enc setBuffer:moe_act_buf_ offset:0 atIndex:5];
				[enc setBytes:&sp length:sizeof(sp) atIndex:6];
				[enc setBuffer:(cfg_.moe_scale_input ? moe_sorted_weights_buf_
				                                     : dummy_buf_)
					 offset:0
					atIndex:7];
				[enc dispatchThreadgroupsWithIndirectBuffer:moe_indirect_buf_
						       indirectBufferOffset:0
						      threadsPerThreadgroup:MTLSizeMake(64u, 1u,
				                                                        1u)];
			}
		} else {
			/* sorted_act reuses moe_act_buf_; sorted_out reuses moe_sorted_x_buf_ (dead after gate/up) */
			rc = quant_reg_.encode_moe_grouped_gate_up(
				enc, moe_sorted_x_buf_, gate_w, up_w, lw.moe_fused_gate_up,
				moe_tile_map_buf_, moe_indirect_buf_, moe_act_buf_, d_model,
				d_ff_exp, path, n_rows);
			if (rc == -ENOTSUP)
				return false;
		}
		if (rc == 0) {
			rc = quant_reg_.encode_moe_grouped_down(enc, moe_act_buf_, down_w,
								moe_tile_map_buf_, moe_indirect_buf_,
								moe_sorted_x_buf_, d_ff_exp, d_model, path, n_rows);
			if (rc == -ENOTSUP)
				return false;
		}
		if (rc != 0) {
			std::fprintf(stderr,
				     "MetalBackend: grouped MoE experts failed (rc=%d, fmt=%u)\n",
				     rc, static_cast<unsigned>(gate_w.format));
			pending_error_ = true;
			return true;
		}

		id<MTLBuffer> reduce_weights =
			cfg_.moe_scale_input ? moe_ones_buf_ : moe_exp_weights_buf_;
		if (lw.moe_down_exps_bias != nil) {
			MoeDownBiasParams db{};
			db.n_tokens = n_tokens;
			db.top_k = top_k;
			db.d_model = d_model;
			db.exp_start = moe_window_start(lw);
			db.exp_end = moe_window_end(lw);
			[enc setComputePipelineState:pso_moe_ungroup_bias_];
			[enc setBuffer:moe_sorted_x_buf_ offset:0 atIndex:0];
			[enc setBuffer:moe_tok_slot_buf_ offset:0 atIndex:1];
			[enc setBuffer:reduce_weights offset:0 atIndex:2];
			[enc setBuffer:moe_exp_ids_buf_ offset:0 atIndex:3];
			[enc setBuffer:lw.moe_down_exps_bias offset:0 atIndex:4];
			[enc setBuffer:out_buf offset:0 atIndex:5];
			[enc setBytes:&db length:sizeof(db) atIndex:6];
			[enc dispatchThreadgroups:MTLSizeMake((d_model + 255u) / 256u, n_tokens, 1u)
				threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
		} else {
			MetalMoeUngroupParams ug{};
			ug.n_tokens = n_tokens;
			ug.top_k = top_k;
			ug.d_model = d_model;
			[enc setComputePipelineState:pso_moe_ungroup_];
			[enc setBuffer:moe_sorted_x_buf_ offset:0 atIndex:0];
			[enc setBuffer:moe_tok_slot_buf_ offset:0 atIndex:1];
			[enc setBuffer:reduce_weights offset:0 atIndex:2];
			[enc setBuffer:out_buf offset:0 atIndex:3];
			[enc setBytes:&ug length:sizeof(ug) atIndex:4];
			[enc dispatchThreadgroups:MTLSizeMake((d_model + 255u) / 256u, n_tokens, 1u)
				threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
		}
		return true;
	}

	/*
	 * Routed experts of the local range, x_norm_buf_ [n_tokens, d_model] -> out_buf [n_tokens, d_model]. A latent
	 * MoE (Nemotron-H) runs the experts in the latent space: latent_down, experts, latent_up. The up-projection
	 * bias exists only on a primary backend, so an experts_only secondary returns the bias-free partial.
	 */
	void encode_moe_local_experts(id<MTLComputeCommandEncoder> enc,
				      const MetalLayerWeights &lw,
				      uint32_t n_tokens,
				      id<MTLBuffer> out_buf) const
	{
		if (lw.moe_latent_dim == 0u) {
			encode_moe_experts_in(enc, lw, n_tokens, x_norm_buf_, cfg_.d_model,
			                      out_buf);
			return;
		}
		if (moe_lat_in_buf_ == nil || moe_lat_out_buf_ == nil) {
			pending_error_ = true;
			return;
		}
		encode_matmul(enc, x_norm_buf_, n_tokens, lw.moe_latent_down,
		              lw.moe_latent_down_bias, moe_lat_in_buf_);
		encode_moe_experts_in(enc, lw, n_tokens, moe_lat_in_buf_, lw.moe_latent_dim,
		                      moe_lat_out_buf_);
		encode_matmul(enc, moe_lat_out_buf_, n_tokens, lw.moe_latent_up,
		              lw.moe_latent_up_bias, out_buf);
	}

	/* Non-gated ReLU^2 routed experts: up -> (bias, ReLU^2) -> down over x_in [n_tokens, d_in] into out_buf [n_tokens, d_in]. */
	void encode_moe_nongated_experts(id<MTLComputeCommandEncoder> enc,
	                                 const MetalLayerWeights &lw, uint32_t n_tokens,
	                                 id<MTLBuffer> x_in, uint32_t d_in,
	                                 id<MTLBuffer> out_buf) const
	{
		const uint32_t top_k = cfg_.n_experts_used;
		const uint32_t d_ff_exp = cfg_.d_ff_expert;
		const uint32_t n_rows = n_tokens * top_k;
		if (moe_sorted_x_buf_ == nil || moe_ones_buf_ == nil || moe_act_buf_ == nil) {
			pending_error_ = true;
			return;
		}

		MoeRepeatXParams rxp{n_tokens, top_k, d_in, 0u};
		[enc setComputePipelineState:pso_moe_repeat_x_];
		[enc setBuffer:x_in offset:0 atIndex:0];
		[enc setBuffer:moe_sorted_x_buf_ offset:0 atIndex:1];
		[enc setBytes:&rxp length:sizeof(rxp) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake((d_in + 255u) / 256u, n_rows, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

		int rc = quant_reg_.encode_moe_down(
			enc, moe_sorted_x_buf_, lw.ffn_up_exps, moe_exp_ids_buf_, moe_ones_buf_,
			moe_act_buf_, n_rows, 1u, d_in, d_ff_exp, lw.exp_start, lw.exp_end);
		if (rc != 0) {
			std::fprintf(stderr,
			             "MetalBackend: non-gated expert up projection failed (rc=%d, "
			             "fmt=%u)\n",
			             rc, static_cast<unsigned>(lw.ffn_up_exps.format));
			pending_error_ = true;
			return;
		}

		MoeExpertRelu2Params rp{};
		rp.n_rows = n_rows;
		rp.d_ff = d_ff_exp;
		rp.exp_start = lw.exp_start;
		rp.exp_end = lw.exp_end;
		rp.has_bias = (lw.moe_up_exps_bias != nil) ? 1u : 0u;
		[enc setComputePipelineState:pso_moe_relu2_];
		[enc setBuffer:moe_act_buf_ offset:0 atIndex:0];
		[enc setBuffer:(lw.moe_up_exps_bias != nil ? lw.moe_up_exps_bias : dummy_buf_)
			 offset:0
			atIndex:1];
		[enc setBuffer:moe_exp_ids_buf_ offset:0 atIndex:2];
		[enc setBytes:&rp length:sizeof(rp) atIndex:3];
		[enc dispatchThreads:MTLSizeMake(d_ff_exp, n_rows, 1u)
			threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(256u, d_ff_exp), 1u,
		                                          1u)];

		rc = quant_reg_.encode_moe_down(
			enc, moe_act_buf_, lw.ffn_down_exps, moe_exp_ids_buf_, moe_exp_weights_buf_,
			out_buf, n_tokens, top_k, d_ff_exp, d_in, lw.exp_start, lw.exp_end);
		if (rc != 0) {
			std::fprintf(stderr,
			             "MetalBackend: non-gated expert down projection failed "
			             "(rc=%d, fmt=%u)\n",
			             rc, static_cast<unsigned>(lw.ffn_down_exps.format));
			pending_error_ = true;
			return;
		}
		if (lw.moe_down_exps_bias != nil) {
			MoeDownBiasParams db{};
			db.n_tokens = n_tokens;
			db.top_k = top_k;
			db.d_model = d_in;
			db.exp_start = lw.exp_start;
			db.exp_end = lw.exp_end;
			[enc setComputePipelineState:pso_moe_add_down_bias_];
			[enc setBuffer:lw.moe_down_exps_bias offset:0 atIndex:0];
			[enc setBuffer:moe_exp_ids_buf_ offset:0 atIndex:1];
			[enc setBuffer:moe_exp_weights_buf_ offset:0 atIndex:2];
			[enc setBuffer:out_buf offset:0 atIndex:3];
			[enc setBytes:&db length:sizeof(db) atIndex:4];
			[enc dispatchThreadgroups:MTLSizeMake((d_in + 255u) / 256u, n_tokens, 1u)
				threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
		}
	}

	void encode_moe_experts_in(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                           uint32_t n_tokens, id<MTLBuffer> x_in, uint32_t d_in,
	                           id<MTLBuffer> out_buf) const
	{
		if (lw.moe_non_gated && lw.exp_end > lw.exp_start && lw.ffn_down_exps.valid()) {
			encode_moe_nongated_experts(enc, lw, n_tokens, x_in, d_in, out_buf);
			return;
		}
		if (lw.exp_end <= lw.exp_start || !lw.ffn_down_exps.valid()) {
			encode_zero_f32(enc, out_buf, n_tokens * d_in);
			return;
		}
		if (lw.moe_gate_f16 != nil && lw.moe_up_f16 != nil) {
			encode_mla_limit_experts(enc, lw, n_tokens, out_buf);
			return;
		}
		if (x_in == x_norm_buf_ && encode_moe_grouped_experts(enc, lw, n_tokens, out_buf))
			return;

		const uint32_t top_k    = cfg_.n_experts_used;
		const uint32_t d_ff_exp = cfg_.d_ff_expert;

		/* 1. Gate + up + activation for active local experts */
		const MetalExpertWeight &gate_w = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps : lw.ffn_gate_exps;
		const MetalExpertWeight &up_w   = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps : lw.ffn_up_exps;
		int rc = 0;
		if (layer_uses_custom_moe_gu(lw)) {
			if (moe_sorted_x_buf_ == nil || moe_raw_gu_buf_ == nil ||
			    moe_ones_buf_ == nil) {
				pending_error_ = true;
				return;
			}
			const uint32_t n_rows = n_tokens * top_k;
			MoeRepeatXParams rxp{n_tokens, top_k, d_in, 0u};
			[enc setComputePipelineState:pso_moe_repeat_x_];
			[enc setBuffer:x_in offset:0 atIndex:0];
			[enc setBuffer:moe_sorted_x_buf_ offset:0 atIndex:1];
			[enc setBytes:&rxp length:sizeof(rxp) atIndex:2];
			[enc dispatchThreadgroups:MTLSizeMake((d_in + 255u) / 256u, n_rows, 1u)
				threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

			if (lw.moe_fused_gate_up) {
				rc = quant_reg_.encode_moe_down(
					enc, moe_sorted_x_buf_, lw.ffn_gate_up_exps,
					moe_exp_ids_buf_, moe_ones_buf_, moe_raw_gu_buf_, n_rows,
					1u, d_in, 2u * d_ff_exp, moe_window_start(lw),
					moe_window_end(lw));
			} else {
				rc = quant_reg_.encode_moe_down(
					enc, moe_sorted_x_buf_, lw.ffn_gate_exps, moe_exp_ids_buf_,
					moe_ones_buf_, moe_act_buf_, n_rows, 1u, d_in, d_ff_exp,
					moe_window_start(lw), moe_window_end(lw));
				if (rc == 0) {
					rc = quant_reg_.encode_moe_down(
						enc, moe_sorted_x_buf_, lw.ffn_up_exps,
						moe_exp_ids_buf_, moe_ones_buf_, moe_raw_gu_buf_,
						n_rows, 1u, d_in, d_ff_exp, moe_window_start(lw),
						moe_window_end(lw));
				}
			}
			if (rc == 0) {
				const MoeGptOssSwiGluParams sp = make_moe_swiglu_params(lw, n_rows);
				[enc setComputePipelineState:pso_moe_gptoss_swiglu_dec_];
				[enc setBuffer:moe_raw_gu_buf_ offset:0 atIndex:0];
				[enc setBuffer:(lw.moe_gate_up_exps_bias != nil
				                        ? lw.moe_gate_up_exps_bias
				                        : dummy_buf_)
					 offset:0
					atIndex:1];
				[enc setBuffer:(lw.moe_gate_exps_bias != nil ? lw.moe_gate_exps_bias
				                                             : dummy_buf_)
					 offset:0
					atIndex:2];
				[enc setBuffer:(lw.moe_up_exps_bias != nil ? lw.moe_up_exps_bias
				                                           : dummy_buf_)
					 offset:0
					atIndex:3];
				[enc setBuffer:moe_exp_ids_buf_ offset:0 atIndex:4];
				[enc setBuffer:moe_act_buf_ offset:0 atIndex:5];
				[enc setBytes:&sp length:sizeof(sp) atIndex:6];
				[enc setBuffer:(cfg_.moe_scale_input ? moe_exp_weights_buf_
				                                     : dummy_buf_)
					 offset:0
					atIndex:7];
				[enc dispatchThreadgroups:MTLSizeMake((d_ff_exp + 255u) / 256u,
				                                      n_rows, 1u)
					threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
			}
		} else {
			rc = quant_reg_.encode_moe_gate_up(
				enc, x_in, gate_w, up_w, lw.moe_fused_gate_up, moe_exp_ids_buf_,
				moe_act_buf_, n_tokens, top_k, d_in, d_ff_exp, moe_window_start(lw),
				moe_window_end(lw));
		}
		if (rc != 0) {
			std::fprintf(stderr,
				     "MetalBackend: encode_moe_gate_up failed (rc=%d, fmt=%u)\n",
				     rc, static_cast<unsigned>(gate_w.format));
			pending_error_ = true;
			return;
		}

		/* 2. Single-pass down projection + weighted reduction over active local experts */
		id<MTLBuffer> down_weights =
			cfg_.moe_scale_input ? moe_ones_buf_ : moe_exp_weights_buf_;
		rc = quant_reg_.encode_moe_down(enc, moe_act_buf_, lw.ffn_down_exps,
		                                moe_exp_ids_buf_, down_weights, out_buf, n_tokens,
		                                top_k, d_ff_exp, d_in, moe_window_start(lw),
		                                moe_window_end(lw));
		if (rc != 0) {
			std::fprintf(stderr,
				     "MetalBackend: encode_moe_down failed (rc=%d, fmt=%u)\n",
				     rc, static_cast<unsigned>(lw.ffn_down_exps.format));
			pending_error_ = true;
			return;
		}
		if (lw.moe_down_exps_bias != nil) {
			MoeDownBiasParams db{};
			db.n_tokens = n_tokens;
			db.top_k = top_k;
			db.d_model = d_in;
			db.exp_start = moe_window_start(lw);
			db.exp_end = moe_window_end(lw);
			[enc setComputePipelineState:pso_moe_add_down_bias_];
			[enc setBuffer:lw.moe_down_exps_bias offset:0 atIndex:0];
			[enc setBuffer:moe_exp_ids_buf_ offset:0 atIndex:1];
			[enc setBuffer:down_weights offset:0 atIndex:2];
			[enc setBuffer:out_buf offset:0 atIndex:3];
			[enc setBytes:&db length:sizeof(db) atIndex:4];
			[enc dispatchThreadgroups:MTLSizeMake((d_in + 255u) / 256u, n_tokens, 1u)
				threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
		}
	}

	void encode_shared_expert_add(id<MTLComputeCommandEncoder> enc,
				      const MetalLayerWeights &lw,
				      uint32_t n_tokens,
				      id<MTLBuffer> moe_out_buf) const
	{
		const uint32_t d_sh = lw.shared_non_gated ? lw.ffn_up_shexp.R : lw.ffn_gate_shexp.R;
		const uint32_t n_sh = n_tokens * d_sh;

		if (lw.shared_non_gated) {
			encode_matmul(enc, x_norm_buf_, n_tokens, lw.ffn_up_shexp, nil,
			              shexp_gate_buf_);
			ElemParams ep{n_sh};
			[enc setComputePipelineState:pso_relu2_];
			[enc setBuffer:shexp_gate_buf_ offset:0 atIndex:0];
			[enc setBytes:&ep length:sizeof(ep) atIndex:1];
			dispatch_1d(enc, pso_relu2_, n_sh);
		} else {
			encode_matmul(enc, x_norm_buf_, n_tokens, lw.ffn_gate_shexp, nil,
			              shexp_gate_buf_);
			encode_matmul(enc, x_norm_buf_, n_tokens, lw.ffn_up_shexp, nil,
			              shexp_up_buf_);
		}
		if (lw.shared_non_gated) {
			/* activation applied above */
		} else if (cfg_.uses_mla() && cfg_.swiglu_limit > 0.0f) {
			SwigluLimitParams sp{};
			sp.count = n_sh;
			sp.limit = cfg_.swiglu_limit;
			[enc setComputePipelineState:pso_swiglu_limit_];
			[enc setBuffer:shexp_gate_buf_ offset:0 atIndex:0];
			[enc setBuffer:shexp_up_buf_ offset:0 atIndex:1];
			[enc setBuffer:shexp_gate_buf_ offset:0 atIndex:2];
			[enc setBytes:&sp length:sizeof(sp) atIndex:3];
			dispatch_1d(enc, pso_swiglu_limit_, n_sh);
		} else {
			ElemParams ep{n_sh};
			[enc setComputePipelineState:pso_swiglu_];
			[enc setBuffer:shexp_gate_buf_ offset:0 atIndex:0];
			[enc setBuffer:shexp_up_buf_ offset:0 atIndex:1];
			[enc setBuffer:shexp_gate_buf_ offset:0 atIndex:2];
			[enc setBytes:&ep length:sizeof(ep) atIndex:3];
			dispatch_1d(enc, pso_swiglu_, n_sh);
		}
		encode_matmul(enc, shexp_gate_buf_, n_tokens, lw.ffn_down_shexp, nil, shexp_out_buf_);

		SharedExpGateParams gp{};
		gp.n_tokens = n_tokens;
		gp.d_model  = cfg_.d_model;
		gp.has_gate = (lw.ffn_gate_inp_shexp != nil) ? 1u : 0u;

		[enc setComputePipelineState:pso_shexp_gate_add_];
		[enc setBuffer:x_norm_buf_ offset:0 atIndex:0];
		[enc setBuffer:(lw.ffn_gate_inp_shexp != nil ? lw.ffn_gate_inp_shexp : dummy_buf_) offset:0 atIndex:1];
		[enc setBuffer:shexp_out_buf_ offset:0 atIndex:2];
		[enc setBuffer:moe_out_buf offset:0 atIndex:3];
		[enc setBytes:&gp length:sizeof(gp) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1u, 1u)
		    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void encode_gemma4_ple_layer(id<MTLComputeCommandEncoder> enc, uint32_t local_idx,
	                             const MetalLayerWeights &lw, const SlotBatchSpec &spec) const
	{
		if (scope_ple_all_disabled(spec))
			return;
		if (!lw.has_gemma4_ple || gemma4_ple_cur_buf_ == nil ||
		    gemma4_ple_gate_buf_ == nil) {
			pending_error_ = true;
			return;
		}
		const uint32_t n_tokens = spec.n_tokens;
		const uint32_t d = cfg_.d_model;
		const uint32_t ple_d = cfg_.gemma4_ple_dim;
		const NSUInteger layer_byte_off = static_cast<NSUInteger>(local_idx) *
		                                  scratch_tokens_ * ple_d * sizeof(float);
		bool has_disabled_item = false;
		if (spec.is_batched()) {
			for (uint32_t t = 0u; t < n_tokens; t++) {
				if (scope_disable_lookup_item(t)) {
					has_disabled_item = true;
					break;
				}
			}
		}
		if (!has_disabled_item) {
			encode_matmul(enc, hidden_buf_, n_tokens, lw.gemma4_ple_inp_gate, nil,
			              gemma4_ple_gate_buf_);
			ElemParams ep{n_tokens * ple_d};
			[enc setComputePipelineState:pso_geglu_mul_];
			[enc setBuffer:gemma4_ple_gate_buf_ offset:0 atIndex:0];
			[enc setBuffer:gemma4_ple_cur_buf_ offset:layer_byte_off atIndex:1];
			[enc setBuffer:gemma4_ple_gate_buf_ offset:0 atIndex:2];
			[enc setBytes:&ep length:sizeof(ep) atIndex:3];
			dispatch_1d(enc, pso_geglu_mul_, n_tokens * ple_d);
			encode_matmul(enc, gemma4_ple_gate_buf_, n_tokens, lw.gemma4_ple_proj, nil,
			              proj_buf_);
			encode_rmsnorm(enc, proj_buf_, 0u, lw.gemma4_ple_post_norm_w, proj_buf_,
			               n_tokens, d, cfg_.rms_eps);
			encode_add_residual(enc, hidden_buf_, proj_buf_, n_tokens * d);
			return;
		}
		for (uint32_t t = 0u; t < n_tokens; t++) {
			if (scope_disable_lookup_item(t))
				continue;
			const size_t h_off = static_cast<size_t>(t) * d * sizeof(float);
			const NSUInteger cur_off =
				layer_byte_off + static_cast<NSUInteger>(t) * ple_d * sizeof(float);
			encode_matmul(enc, hidden_buf_, 1u, lw.gemma4_ple_inp_gate, nil,
			              gemma4_ple_gate_buf_, h_off);
			ElemParams ep{ple_d};
			[enc setComputePipelineState:pso_geglu_mul_];
			[enc setBuffer:gemma4_ple_gate_buf_ offset:0 atIndex:0];
			[enc setBuffer:gemma4_ple_cur_buf_ offset:cur_off atIndex:1];
			[enc setBuffer:gemma4_ple_gate_buf_ offset:0 atIndex:2];
			[enc setBytes:&ep length:sizeof(ep) atIndex:3];
			dispatch_1d(enc, pso_geglu_mul_, ple_d);
			encode_matmul(enc, gemma4_ple_gate_buf_, 1u, lw.gemma4_ple_proj, nil,
			              proj_buf_);
			encode_rmsnorm(enc, proj_buf_, 0u, lw.gemma4_ple_post_norm_w, proj_buf_, 1u,
			               d, cfg_.rms_eps);
			encode_add_residual(enc, hidden_buf_, proj_buf_, d,
			                    static_cast<NSUInteger>(h_off));
		}
	}

	void encode_full_layer(id<MTLComputeCommandEncoder> enc,
			       const MetalLayerWeights &lw,
			       MetalLayerState &st,
			       uint32_t pos,
			       uint32_t n_tokens,
			       uint32_t slot_id = 0u) const
	{
		encode_full_layer_impl(enc, lw, st, 0u,
		                       SlotBatchSpec::single(slot_id, pos, n_tokens), true);
	}

	void encode_ffn_sublayer_impl(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                              uint32_t local_idx, const SlotBatchSpec &spec,
	                              bool skip_gemma4_ple = false,
	                              MoeStage stage = MoeStage::Full) const
	{
		const uint32_t n_tokens = spec.n_tokens;
		const bool run_pre = stage != MoeStage::Post;
		const bool run_experts = stage == MoeStage::Full;
		const bool run_post = stage != MoeStage::Pre;
		if (!layer_runs_ffn(lw)) {
			/* Nemotron-H mixer block: no FFN sublayer (its residual was added by the mixer). */
		} else if (cfg_.moe_parallel_dense && lw.is_moe) {
			if (run_pre) {
				if (cfg_.moe_router_rms_scale) {
					encode_moe_route(enc, lw, n_tokens);
					encode_rmsnorm(enc, hidden_buf_, 0u, lw.ffn_pre_norm_2_w,
					               x_norm_buf_, n_tokens, cfg_.d_model,
					               cfg_.rms_eps);
				} else {
					encode_rmsnorm(enc, hidden_buf_, 0u, lw.ffn_pre_norm_2_w,
					               x_norm_buf_, n_tokens, cfg_.d_model,
					               cfg_.rms_eps);
					encode_moe_route(enc, lw, n_tokens);
				}
			}
			if (run_experts)
				encode_moe_local_experts(enc, lw, n_tokens, proj_buf_);
			if (run_post) {
				encode_rmsnorm(enc, proj_buf_, 0u, lw.ffn_post_norm_2_w, proj_buf_,
				               n_tokens, cfg_.d_model, cfg_.rms_eps);

				encode_rmsnorm(enc, hidden_buf_, 0u, lw.ffn_norm_w, x_norm_buf_,
				               n_tokens, cfg_.d_model, cfg_.rms_eps);
				encode_dense_swiglu_body(enc, lw, n_tokens, ffn_parallel_buf_);
				encode_rmsnorm(enc, ffn_parallel_buf_, 0u, lw.ffn_post_norm_1_w,
				               ffn_parallel_buf_, n_tokens, cfg_.d_model,
				               cfg_.rms_eps);
				encode_add_residual(enc, proj_buf_, ffn_parallel_buf_,
				                    n_tokens * cfg_.d_model);
				encode_post_ffn_residual(enc, lw, n_tokens, proj_buf_);
			}
		} else {
			if (run_pre) {
				if (lw.is_moe && cfg_.moe_router_rms_scale) {
					encode_moe_route(enc, lw, n_tokens);
					encode_pre_ffn_norm(enc, lw, n_tokens);
				} else {
					encode_pre_ffn_norm(enc, lw, n_tokens);
					if (lw.is_moe && cfg_.parallel_attn_ffn)
						encode_copy_f32(enc, par_norm_buf_, x_norm_buf_,
						                n_tokens * cfg_.d_model);
					if (lw.is_moe)
						encode_moe_route(enc, lw, n_tokens);
				}
			}
			if (lw.is_moe) {
				if (run_experts)
					encode_moe_local_experts(enc, lw, n_tokens, proj_buf_);
				if (run_post && lw.has_shared_expert)
					encode_shared_expert_add(enc, lw, n_tokens, proj_buf_);
			} else {
				encode_dense_swiglu_body(enc, lw, n_tokens, proj_buf_,
				                         cfg_.parallel_attn_ffn ? par_norm_buf_
				                                                : x_norm_buf_);
			}
			if (run_post)
				encode_post_ffn_residual(enc, lw, n_tokens, proj_buf_);
		}

		if (!run_post)
			return;
		if (lw.has_gemma4_ple && !skip_gemma4_ple)
			encode_gemma4_ple_layer(enc, local_idx, lw, spec);
		if (lw.layer_output_scale != 1.0f)
			encode_vec_scale(enc, hidden_buf_, n_tokens * cfg_.residual_dim(),
			                 lw.layer_output_scale);
	}

	void encode_full_layer_impl(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                            MetalLayerState &st, uint32_t local_idx,
	                            const SlotBatchSpec &spec, bool skip_gemma4_ple = false,
	                            uint32_t global_layer = 0u, bool tap_capture = false,
	                            MoeStage stage = MoeStage::Full) const
	{
		if (lw.has_altup) {
			encode_gemma3n_layer(enc, lw, st, local_idx, spec, skip_gemma4_ple);
			return;
		}
		if (stage != MoeStage::Post) {
			if (lw.has_ple)
				encode_ple_block_impl(enc, lw, st, spec);
			encode_attention_sublayer_impl(enc, lw, st, spec, global_layer,
			                               tap_capture);
		}
		encode_ffn_sublayer_impl(enc, lw, local_idx, spec, skip_gemma4_ple, stage);
	}

	/* ------------------------------------------------------------------ */
	/* Gemma 3n: AltUp + Laurel + Gaussian Top-K MLP                      */
	/* ------------------------------------------------------------------ */

	/* dst[row(t) * dst_stride + dst_off + i] = src[t * src_stride + src_off + i] (row(t) = rows[t] when `rows` is set). */
	void encode_altup_copy(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
	                       NSUInteger src_byte_off, id<MTLBuffer> dst, NSUInteger dst_byte_off,
	                       uint32_t n_tokens, uint32_t src_stride, uint32_t src_off,
	                       uint32_t dst_stride, uint32_t dst_off,
	                       id<MTLBuffer> rows = nil) const
	{
		if (n_tokens == 0u)
			return;
		AltUpCopyParams cp{n_tokens, cfg_.d_model,          src_stride, src_off, dst_stride,
		                   dst_off,  rows != nil ? 1u : 0u, 0u};
		[enc setComputePipelineState:pso_altup_extract_];
		[enc setBuffer:src offset:src_byte_off atIndex:0];
		[enc setBuffer:dst offset:dst_byte_off atIndex:1];
		[enc setBuffer:(rows != nil ? rows : dummy_buf_) offset:0 atIndex:2];
		[enc setBytes:&cp length:sizeof(cp) atIndex:3];
		dispatch_1d(enc, pso_altup_extract_, n_tokens * cfg_.d_model);
	}

	/* dst (+)= proj * sqrt(mean(ref^2)) / sqrt(max(mean(proj^2), 1e-5)) per token. */
	void encode_altup_mag_norm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> ref,
	                           NSUInteger ref_byte_off, uint32_t ref_stride, id<MTLBuffer> proj,
	                           id<MTLBuffer> dst, NSUInteger dst_byte_off, uint32_t dst_stride,
	                           uint32_t dst_off, bool accumulate, uint32_t n_tokens,
	                           id<MTLBuffer> rows = nil) const
	{
		if (n_tokens == 0u)
			return;
		AltUpMagNormParams mp{n_tokens,
		                      cfg_.d_model,
		                      ref_stride,
		                      dst_stride,
		                      dst_off,
		                      accumulate ? 1u : 0u,
		                      rows != nil ? 1u : 0u,
		                      0u};
		[enc setComputePipelineState:pso_altup_mag_norm_];
		[enc setBuffer:ref offset:ref_byte_off atIndex:0];
		[enc setBuffer:proj offset:0 atIndex:1];
		[enc setBuffer:dst offset:dst_byte_off atIndex:2];
		[enc setBuffer:(rows != nil ? rows : dummy_buf_) offset:0 atIndex:3];
		[enc setBytes:&mp length:sizeof(mp) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1u, 1u)
			threadsPerThreadgroup:
				MTLSizeMake(std::min<NSUInteger>(
						    (cfg_.d_model <= 128u) ? 128u : 256u,
						    [pso_altup_mag_norm_
							    maxTotalThreadsPerThreadgroup]),
		                            1u, 1u)];
	}

	/*
	 * Input expansion: h0 [n, d] becomes stream 0 of hidden_buf_ rows (row(t) = rows[t] when `rows` is set) and
	 * streams 1..p-1 are magnitude-matched altup_proj[s - 1] projections of h0.
	 */
	void encode_altup_expand(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> h0, uint32_t n,
	                         id<MTLBuffer> rows) const
	{
		const uint32_t d = cfg_.d_model;
		const uint32_t np = cfg_.altup_num_inputs;
		const uint32_t res = np * d;
		if (altup_proj_.size() != np - 1u || proj_buf_ == nil) {
			pending_error_ = true;
			return;
		}
		encode_altup_copy(enc, h0, 0u, hidden_buf_, 0u, n, d, 0u, res, 0u, rows);
		for (uint32_t k = 1u; k < np; k++) {
			encode_matmul(enc, h0, n, altup_proj_[k - 1u], nil, proj_buf_);
			encode_altup_mag_norm(enc, h0, 0u, d, proj_buf_, hidden_buf_, 0u, res,
			                      k * d, false, n, rows);
		}
	}

	/*
	 * Output unembed: out [n, d] = (src[0] + sum_s magnitude_matched(altup_unembd_proj[s - 1] @ src[s])) / p,
	 * with `src` holding n contiguous [p * d] rows starting at `src_byte_off`.
	 */
	void encode_altup_collapse(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
	                           NSUInteger src_byte_off, uint32_t n, id<MTLBuffer> out) const
	{
		const uint32_t d = cfg_.d_model;
		const uint32_t np = cfg_.altup_num_inputs;
		const uint32_t res = np * d;
		if (altup_unembd_proj_.size() != np - 1u || laurel_out_buf_ == nil ||
		    proj_buf_ == nil) {
			pending_error_ = true;
			return;
		}
		encode_altup_copy(enc, src, src_byte_off, out, 0u, n, res, 0u, d, 0u);
		for (uint32_t k = 1u; k < np; k++) {
			encode_altup_copy(enc, src, src_byte_off, laurel_out_buf_, 0u, n, res,
			                  k * d, d, 0u);
			encode_matmul(enc, laurel_out_buf_, n, altup_unembd_proj_[k - 1u], nil,
			              proj_buf_);
			encode_altup_mag_norm(enc, src, src_byte_off, res, proj_buf_, out, 0u, d,
			                      0u, true, n);
		}
		encode_vec_scale(enc, out, n * d, 1.0f / static_cast<float>(np));
	}

	/* Final hidden -> x_norm_buf_ for AltUp trunks: unembed the p streams, then the output RMSNorm. */
	void encode_altup_unembed_norm(id<MTLComputeCommandEncoder> enc, uint32_t first_t,
	                               uint32_t out_tokens) const
	{
		const NSUInteger off =
			static_cast<NSUInteger>(first_t) * cfg_.residual_dim() * sizeof(float);
		encode_altup_collapse(enc, hidden_buf_, off, out_tokens, altup_active_buf_);
		encode_rmsnorm(enc, altup_active_buf_, 0u, output_norm_w_, x_norm_buf_, out_tokens,
		               cfg_.d_model, cfg_.rms_eps);
	}

	/* modalities pre-tanh: routed = router(rmsnorm(x, router_norm) * (1 / d)) -> altup_routed_buf_ */
	void encode_altup_route(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                        id<MTLBuffer> x, uint32_t n) const
	{
		const uint32_t d = cfg_.d_model;
		encode_rmsnorm(enc, x, 0u, lw.altup_router_norm_w, x_norm_buf_, n, d, cfg_.rms_eps);
		encode_vec_scale(enc, x_norm_buf_, n * d, 1.0f / static_cast<float>(d));
		encode_matmul(enc, x_norm_buf_, n, lw.altup_router, nil, altup_routed_buf_);
	}

	void encode_gemma3n_layer(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                          MetalLayerState &st, uint32_t local_idx,
	                          const SlotBatchSpec &spec, bool skip_ple) const
	{
		if (altup_pred_buf_ == nil || altup_active_buf_ == nil ||
		    altup_routed_buf_ == nil || laurel_out_buf_ == nil ||
		    (lw.has_laurel && laurel_mid_buf_ == nil) || lw.altup_predict_coef == nil ||
		    lw.altup_correct_coef == nil || lw.altup_router_norm_w == nil) {
			pending_error_ = true;
			return;
		}
		const uint32_t n = spec.n_tokens;
		const uint32_t d = cfg_.d_model;
		const uint32_t np = cfg_.altup_num_inputs;
		const uint32_t act = cfg_.altup_active_idx;
		const uint32_t res = np * d;
		const NSUInteger tg_d = (d <= 128u) ? 128u : 256u;

		/* 1. AltUp predict */
		encode_altup_copy(enc, hidden_buf_, 0u, altup_active_buf_, 0u, n, res, act * d, d,
		                  0u);
		encode_altup_route(enc, lw, altup_active_buf_, n);
		{
			AltUpPredictParams pp{n, d, np, act};
			[enc setComputePipelineState:pso_altup_predict_];
			[enc setBuffer:hidden_buf_ offset:0 atIndex:0];
			[enc setBuffer:altup_routed_buf_ offset:0 atIndex:1];
			[enc setBuffer:lw.altup_predict_coef offset:0 atIndex:2];
			[enc setBuffer:altup_pred_buf_ offset:0 atIndex:3];
			[enc setBuffer:altup_active_buf_ offset:0 atIndex:4];
			[enc setBytes:&pp length:sizeof(pp) atIndex:5];
			[enc dispatchThreadgroups:MTLSizeMake(n, 1u, 1u)
				threadsPerThreadgroup:
					MTLSizeMake(std::min<NSUInteger>(
							    tg_d,
							    [pso_altup_predict_
								    maxTotalThreadsPerThreadgroup]),
			                            1u, 1u)];
		}

		/* 2. Input RMSNorm of the active prediction + Laurel branch */
		encode_rmsnorm(enc, altup_active_buf_, 0u, lw.attn_norm_w, x_norm_buf_, n, d,
		               cfg_.rms_eps);
		if (lw.has_laurel) {
			encode_matmul(enc, x_norm_buf_, n, lw.laurel_l, nil, laurel_mid_buf_);
			encode_matmul(enc, laurel_mid_buf_, n, lw.laurel_r, nil, laurel_out_buf_);
			encode_rmsnorm(enc, laurel_out_buf_, 0u, lw.laurel_post_norm_w,
			               laurel_out_buf_, n, d, cfg_.rms_eps);
			encode_add_residual(enc, laurel_out_buf_, x_norm_buf_, n * d);
		}

		/* 3. Self-attention (own or shared KV) -> proj_buf_, post-norm, Laurel combine */
		encode_full_attention_impl(enc, lw, st, spec, x_norm_buf_);
		if (lw.attn_post_norm_w != nil)
			encode_rmsnorm(enc, proj_buf_, 0u, lw.attn_post_norm_w, proj_buf_, n, d,
			               cfg_.rms_eps);
		if (lw.has_laurel) {
			LaurelCombineParams lp{n * d, 1.0f / std::sqrt(2.0f), 0u, 0u};
			[enc setComputePipelineState:pso_laurel_combine_];
			[enc setBuffer:altup_active_buf_ offset:0 atIndex:0];
			[enc setBuffer:proj_buf_ offset:0 atIndex:1];
			[enc setBuffer:laurel_out_buf_ offset:0 atIndex:2];
			[enc setBuffer:laurel_out_buf_ offset:0 atIndex:3];
			[enc setBytes:&lp length:sizeof(lp) atIndex:4];
			dispatch_1d(enc, pso_laurel_combine_, n * d);
		} else {
			encode_copy_f32(enc, altup_active_buf_, laurel_out_buf_, n * d);
			encode_add_residual(enc, laurel_out_buf_, proj_buf_, n * d);
		}

		/* 4. MLP (Gaussian Top-K on sparse layers) on attn_laurel; activated = attn_laurel + ffn_out */
		encode_rmsnorm(enc, laurel_out_buf_, 0u, lw.ffn_norm_w, x_norm_buf_, n, d,
		               cfg_.rms_eps);
		encode_dense_swiglu_body(enc, lw, n, proj_buf_);
		if (lw.ffn_post_norm_w != nil)
			encode_rmsnorm(enc, proj_buf_, 0u, lw.ffn_post_norm_w, proj_buf_, n, d,
			               cfg_.rms_eps);
		encode_add_residual(enc, laurel_out_buf_, proj_buf_, n * d);

		/* 5. AltUp correct -> hidden_buf_, first_pred -> altup_active_buf_ */
		encode_altup_route(enc, lw, laurel_out_buf_, n);
		{
			AltUpCorrectParams cp{
				n, d, np, act, lw.altup_correct_scale != nil ? 1u : 0u, 0u, 0u, 0u};
			[enc setComputePipelineState:pso_altup_correct_];
			[enc setBuffer:altup_pred_buf_ offset:0 atIndex:0];
			[enc setBuffer:laurel_out_buf_ offset:0 atIndex:1];
			[enc setBuffer:altup_routed_buf_ offset:0 atIndex:2];
			[enc setBuffer:lw.altup_correct_coef offset:0 atIndex:3];
			[enc setBuffer:(lw.altup_correct_scale != nil ? lw.altup_correct_scale
			                                              : dummy_buf_)
				 offset:0
				atIndex:4];
			[enc setBuffer:hidden_buf_ offset:0 atIndex:5];
			[enc setBuffer:altup_active_buf_ offset:0 atIndex:6];
			[enc setBytes:&cp length:sizeof(cp) atIndex:7];
			[enc dispatchThreadgroups:MTLSizeMake(n, 1u, 1u)
				threadsPerThreadgroup:
					MTLSizeMake(std::min<NSUInteger>(
							    tg_d,
							    [pso_altup_correct_
								    maxTotalThreadsPerThreadgroup]),
			                            1u, 1u)];
		}

		/* 6. Stateless token PLE injected into the inactive streams 1..p-1 */
		if (!lw.has_gemma4_ple || skip_ple || scope_ple_all_disabled(spec))
			return;
		if (gemma4_ple_cur_buf_ == nil || gemma4_ple_gate_buf_ == nil) {
			pending_error_ = true;
			return;
		}
		const uint32_t ple_d = cfg_.gemma4_ple_dim;
		const NSUInteger layer_byte_off = static_cast<NSUInteger>(local_idx) *
		                                  scratch_tokens_ * ple_d * sizeof(float);
		bool has_mask = false;
		if (spec.is_batched()) {
			for (uint32_t t = 0u; t < n; t++) {
				if (scope_disable_lookup_item(t)) {
					has_mask = true;
					break;
				}
			}
		}
		std::vector<uint32_t> mask;
		if (has_mask) {
			/* Metal setBytes inline limit is 4 KiB. */
			if (n * sizeof(uint32_t) > 4096u) {
				pending_error_ = true;
				return;
			}
			mask.assign(n, 1u);
			for (uint32_t t = 0u; t < n; t++)
				mask[t] = scope_disable_lookup_item(t) ? 0u : 1u;
		}
		encode_matmul(enc, altup_active_buf_, n, lw.gemma4_ple_inp_gate, nil,
		              gemma4_ple_gate_buf_);
		{
			ElemParams ep{n * ple_d};
			[enc setComputePipelineState:pso_geglu_mul_];
			[enc setBuffer:gemma4_ple_gate_buf_ offset:0 atIndex:0];
			[enc setBuffer:gemma4_ple_cur_buf_ offset:layer_byte_off atIndex:1];
			[enc setBuffer:gemma4_ple_gate_buf_ offset:0 atIndex:2];
			[enc setBytes:&ep length:sizeof(ep) atIndex:3];
			dispatch_1d(enc, pso_geglu_mul_, n * ple_d);
		}
		encode_matmul(enc, gemma4_ple_gate_buf_, n, lw.gemma4_ple_proj, nil, proj_buf_);
		encode_rmsnorm(enc, proj_buf_, 0u, lw.gemma4_ple_post_norm_w, proj_buf_, n, d,
		               cfg_.rms_eps);
		{
			AltUpPleAddParams ap{n, d, np, has_mask ? 1u : 0u};
			[enc setComputePipelineState:pso_altup_ple_add_];
			[enc setBuffer:hidden_buf_ offset:0 atIndex:0];
			[enc setBuffer:proj_buf_ offset:0 atIndex:1];
			if (has_mask)
				[enc setBytes:mask.data()
					 length:mask.size() * sizeof(uint32_t)
					atIndex:2];
			else
				[enc setBuffer:dummy_buf_ offset:0 atIndex:2];
			[enc setBytes:&ap length:sizeof(ap) atIndex:3];
			dispatch_1d(enc, pso_altup_ple_add_, n * (np - 1u) * d);
		}
	}

	/* ------------------------------------------------------------------ */
	/* DeepSeek-family MLA attention encoding                             */
	/* ------------------------------------------------------------------ */

	/* Where the latent rows of this layer live: the paged K pool, or the contiguous FP16 MTP cache. */
	struct MlaCacheView {
		id<MTLBuffer> pool       = nil;
		id<MTLBuffer> bt         = nil;
		NSUInteger    pool_off   = 0u;
		uint32_t      kv_type    = 0u;
		uint32_t      row_bytes  = 0u;
		uint32_t      max_blocks = 0u;
		uint32_t      is_paged   = 0u;
	};

	MlaCacheView mla_cache_view(const MetalLayerState &st, const SlotBatchSpec &spec) const
	{
		MlaCacheView v;
		if (st.k_pool != nil) {
			v.pool       = st.k_pool;
			v.bt         = block_table_buf_;
			v.kv_type    = static_cast<uint32_t>(state_coord_.kv_type_k());
			v.row_bytes  = static_cast<uint32_t>(state_coord_.k_row_bytes());
			v.max_blocks = state_coord_.kv_pool().max_blocks_per_slot();
			v.is_paged   = 1u;
		} else {
			v.pool      = st.k_cache;
			v.bt        = dummy_buf_;
			v.pool_off  = static_cast<NSUInteger>(spec.slot_id) * st.kv_bytes;
			v.kv_type   = 0u; /* KV_TYPE_F16 */
			v.row_bytes = cfg_.mla.kv_row_elems() * static_cast<uint32_t>(sizeof(uint16_t));
		}
		return v;
	}

	/* In-place RoPE of the slice [col_off, col_off + rope_dim) of every row (interleaved or NeoX pairs, cos / sin scaled by mscale). */
	void encode_mla_rope(id<MTLComputeCommandEncoder> enc,
			     id<MTLBuffer> vec,
			     uint32_t n_rows,
			     uint32_t row_stride,
			     uint32_t col_off,
			     const SlotBatchSpec &spec,
			     bool interleave,
			     float mscale) const
	{
		const uint32_t rope = cfg_.mla.rope_dim();
		if (rope < 2u)
			return;
		const uint32_t n       = spec.n_tokens;
		const bool     batched = spec.is_batched();

		MlaRopeParams rp{};
		rp.n_tokens   = n;
		rp.n_rows     = n_rows;
		rp.row_stride = row_stride;
		rp.col_off    = col_off;
		rp.rope_dim   = rope;
		rp.pos_base   = batched ? 0u : spec.pos;
		rp.is_batched = batched ? 1u : 0u;
		rp.neox       = interleave ? 0u : 1u;
		rp.mscale     = mscale;

		[enc setComputePipelineState:pso_mla_rope_];
		[enc setBuffer:vec offset:0 atIndex:0];
		if (batched)
			[enc setBytes:spec.batch_positions length:static_cast<NSUInteger>(n) * sizeof(uint32_t) atIndex:1];
		else
			[enc setBuffer:dummy_buf_ offset:0 atIndex:1];
		[enc setBuffer:mla_inv_freq_buf_ offset:0 atIndex:2];
		[enc setBytes:&rp length:sizeof(rp) atIndex:3];
		dispatch_1d(enc, pso_mla_rope_, n * n_rows * (rope >> 1));
	}

	/* Split-K width of an absorbed decode call: fill ~kMetalTargetWg groups, as choose_split_k. */
	uint32_t choose_mla_split_k(uint32_t max_seq, uint32_t n_items) const
	{
		if (max_seq < kSplitKMinSeq || n_items == 0u || splitk_o_buf_ == nil || splitk_ml_buf_ == nil)
			return 1u;
		const uint64_t wg = static_cast<uint64_t>(cfg_.n_heads) * n_items;
		if (wg >= kMetalTargetWg)
			return 1u;
		const uint32_t want   = static_cast<uint32_t>((kMetalTargetWg + wg - 1u) / wg);
		const uint32_t by_seq = max_seq / 256u;
		const uint32_t by_cap = static_cast<uint32_t>(mla_splitk_cap_hs_ / wg);
		const uint32_t n      = std::min({want, by_seq, by_cap, kMaxSplitK});
		return (n >= 2u) ? n : 1u;
	}

	/*
	 * Absorbed attention over the latent cache (decode, batched decode, and the Scalar path's
	 * prefill): q_nope @ W_UK -> split-K softmax over [c_kv | k_pe] -> o_lat @ W_UV. Items run in
	 * chunks that bound the q_abs / o_lat scratch; every chunk attends to the cache rows the
	 * commit step of this call already wrote.
	 */
	void encode_mla_absorbed_attn(id<MTLComputeCommandEncoder> enc,
				      const MetalLayerWeights &lw,
				      const MetalLayerState &st,
				      const SlotBatchSpec &spec,
				      bool dsa_sparse = false) const
	{
		const MlaParams &mp = cfg_.mla;
		const uint32_t H    = cfg_.n_heads;
		const uint32_t nope = mp.qk_nope_head_dim;
		const uint32_t dq   = mp.qk_head_dim();
		const uint32_t dv   = mp.v_head_dim;
		const uint32_t kvl  = mp.kv_lora_rank;
		const uint32_t n    = spec.n_tokens;
		const bool batched  = spec.is_batched();
		const MlaCacheView cv = mla_cache_view(st, spec);
		const uint32_t chunk_cap = std::max<uint32_t>(1u, mla_absorb_cap_);

		for (uint32_t c0 = 0u; c0 < n; c0 += chunk_cap) {
			const uint32_t m = std::min(chunk_cap, n - c0);
			uint32_t max_seq = 0u;
			if (batched) {
				for (uint32_t i = 0u; i < m; i++)
					max_seq = std::max(max_seq, spec.batch_positions[c0 + i] + 1u);
			} else {
				max_seq = spec.pos + c0 + m;
			}
			/* A sparse DSA query attends at most index_topk + kpool - 1 keys, however long its prefix. */
			const uint32_t keys_max = dsa_sparse ? std::min(max_seq, cfg_.glm5.dsa.topk + cfg_.glm5.dsa.kpool) : max_seq;
			const uint32_t n_splits = choose_mla_split_k(keys_max, m);
			const NSUInteger q_off  = static_cast<NSUInteger>(c0) * H * dq * sizeof(float);
			const NSUInteger o_off  = static_cast<NSUInteger>(c0) * H * dv * sizeof(float);
			const NSUInteger meta_bytes = static_cast<NSUInteger>(m) * sizeof(uint32_t);

			MlaAbsorbParams ap{};
			ap.n_items  = m;
			ap.n_heads  = H;
			ap.kv_lora  = kvl;
			ap.qk_nope  = nope;
			ap.v_head   = dv;
			ap.q_stride = dq;

			[enc setComputePipelineState:pso_mla_absorb_q_];
			[enc setBuffer:q_raw_buf_ offset:q_off atIndex:0];
			[enc setBuffer:lw.mla.w_kvb offset:0 atIndex:1];
			[enc setBuffer:mla_qabs_buf_ offset:0 atIndex:2];
			[enc setBytes:&ap length:sizeof(ap) atIndex:3];
			[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(align16(static_cast<size_t>(nope) * sizeof(float))) atIndex:0];
			[enc dispatchThreadgroups:MTLSizeMake((kvl + 127u) / 128u, H, m)
			    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

			if (dsa_sparse) {
				encode_dsa_select(enc, st, spec, c0, m);

				Glm5DsaSparseDecodeParams sp{};
				sp.n_items             = m;
				sp.n_heads             = H;
				sp.kv_lora             = kvl;
				sp.rope_dim            = mp.rope_dim();
				sp.slot_id             = batched ? 0u : spec.slot_id;
				sp.pos_base            = batched ? 0u : (spec.pos + c0);
				sp.max_blocks_per_slot = cv.max_blocks;
				sp.kv_type             = cv.kv_type;
				sp.row_bytes           = cv.row_bytes;
				sp.is_batched          = batched ? 1u : 0u;
				sp.is_paged            = cv.is_paged;
				sp.n_splits            = n_splits;
				sp.q_stride            = dq;
				sp.q_pe_off            = nope;
				sp.kpool               = cfg_.glm5.dsa.kpool;
				sp.keep_blocks         = cfg_.glm5.dsa.topk / cfg_.glm5.dsa.kpool;
				sp.scale               = mp.attn_scale;

				[enc setComputePipelineState:pso_dsa_sparse_p1_];
				[enc setBuffer:mla_qabs_buf_ offset:0 atIndex:0];
				[enc setBuffer:q_raw_buf_ offset:q_off atIndex:1];
				[enc setBuffer:cv.pool offset:cv.pool_off atIndex:2];
				[enc setBuffer:cv.bt offset:0 atIndex:3];
				if (batched) {
					[enc setBytes:spec.batch_slot_ids + c0 length:meta_bytes atIndex:4];
					[enc setBytes:spec.batch_positions + c0 length:meta_bytes atIndex:5];
				} else {
					[enc setBuffer:dummy_buf_ offset:0 atIndex:4];
					[enc setBuffer:dummy_buf_ offset:0 atIndex:5];
				}
				[enc setBuffer:dsa_sel_buf_ offset:0 atIndex:6];
				[enc setBuffer:dsa_cnt_buf_ offset:0 atIndex:7];
				[enc setBuffer:splitk_o_buf_ offset:0 atIndex:8];
				[enc setBuffer:splitk_ml_buf_ offset:0 atIndex:9];
				[enc setBytes:&sp length:sizeof(sp) atIndex:10];
				[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(align16(4u * static_cast<size_t>(kvl) * sizeof(float))) atIndex:0];
				[enc dispatchThreadgroups:MTLSizeMake(H, m, n_splits)
				    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
			} else {
				MlaDecodeParams dp{};
				dp.n_items             = m;
				dp.n_heads             = H;
				dp.kv_lora             = kvl;
				dp.rope_dim            = mp.rope_dim();
				dp.slot_id             = batched ? 0u : spec.slot_id;
				dp.pos_base            = batched ? 0u : (spec.pos + c0);
				dp.max_blocks_per_slot = cv.max_blocks;
				dp.kv_type             = cv.kv_type;
				dp.row_bytes           = cv.row_bytes;
				dp.is_batched          = batched ? 1u : 0u;
				dp.is_paged            = cv.is_paged;
				dp.n_splits            = n_splits;
				dp.q_stride            = dq;
				dp.q_pe_off            = nope;
				dp.scale               = mp.attn_scale;

				[enc setComputePipelineState:pso_mla_decode_p1_];
				[enc setBuffer:mla_qabs_buf_ offset:0 atIndex:0];
				[enc setBuffer:q_raw_buf_ offset:q_off atIndex:1];
				[enc setBuffer:cv.pool offset:cv.pool_off atIndex:2];
				[enc setBuffer:cv.bt offset:0 atIndex:3];
				if (batched) {
					[enc setBytes:spec.batch_slot_ids + c0 length:meta_bytes atIndex:4];
					[enc setBytes:spec.batch_positions + c0 length:meta_bytes atIndex:5];
				} else {
					[enc setBuffer:dummy_buf_ offset:0 atIndex:4];
					[enc setBuffer:dummy_buf_ offset:0 atIndex:5];
				}
				[enc setBuffer:splitk_o_buf_ offset:0 atIndex:6];
				[enc setBuffer:splitk_ml_buf_ offset:0 atIndex:7];
				[enc setBytes:&dp length:sizeof(dp) atIndex:8];
				[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(align16(4u * static_cast<size_t>(kvl) * sizeof(float))) atIndex:0];
				[enc dispatchThreadgroups:MTLSizeMake(H, m, n_splits)
				    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
			}

			MlaDecodeReduceParams rp{};
			rp.n_items  = m;
			rp.n_heads  = H;
			rp.kv_lora  = kvl;
			rp.n_splits = n_splits;
			rp.kv_type  = cv.kv_type;
			[enc setComputePipelineState:pso_mla_decode_p2_];
			[enc setBuffer:splitk_o_buf_ offset:0 atIndex:0];
			[enc setBuffer:splitk_ml_buf_ offset:0 atIndex:1];
			[enc setBuffer:mla_olat_buf_ offset:0 atIndex:2];
			[enc setBytes:&rp length:sizeof(rp) atIndex:3];
			[enc dispatchThreadgroups:MTLSizeMake(H, m, 1u)
			    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

			[enc setComputePipelineState:pso_mla_absorb_o_];
			[enc setBuffer:mla_olat_buf_ offset:0 atIndex:0];
			[enc setBuffer:lw.mla.w_kvb offset:0 atIndex:1];
			[enc setBuffer:attn_out_buf_ offset:o_off atIndex:2];
			[enc setBytes:&ap length:sizeof(ap) atIndex:3];
			[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(align16(static_cast<size_t>(kvl) * sizeof(float))) atIndex:0];
			[enc dispatchThreadgroups:MTLSizeMake((dv + 3u) / 4u, H, m)
			    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		}
	}

	/*
	 * Decompressed attention (multi-token single-sequence calls on the matrix-core paths): the whole
	 * prefix [0, pos + n) is expanded to per-head K_nope / V by one GEMM against W_kvb, then a causal
	 * FlashAttention over [K_nope | k_pe] / V reads each cache block once per 32 query tokens.
	 */
	void encode_mla_decompressed_attn(id<MTLComputeCommandEncoder> enc,
					  const MetalLayerWeights &lw,
					  const MetalLayerState &st,
					  const SlotBatchSpec &spec) const
	{
		const MlaParams &mp = cfg_.mla;
		const uint32_t H    = cfg_.n_heads;
		const uint32_t nope = mp.qk_nope_head_dim;
		const uint32_t dq   = mp.qk_head_dim();
		const uint32_t dv   = mp.v_head_dim;
		const uint32_t kvl  = mp.kv_lora_rank;
		const uint32_t n    = spec.n_tokens;
		const uint32_t total = spec.pos + n;
		const uint32_t ncols = H * (nope + dv);
		const MlaCacheView cv = mla_cache_view(st, spec);

		MlaDecompressParams dp{};
		dp.total               = total;
		dp.kv_lora             = kvl;
		dp.out_cols            = ncols;
		dp.slot_id             = spec.slot_id;
		dp.max_blocks_per_slot = cv.max_blocks;
		dp.kv_type             = cv.kv_type;
		dp.row_bytes           = cv.row_bytes;
		dp.is_paged            = cv.is_paged;
		[enc setComputePipelineState:pso_mla_decompress_];
		[enc setBuffer:cv.pool offset:cv.pool_off atIndex:0];
		[enc setBuffer:lw.mla.w_kvb offset:0 atIndex:1];
		[enc setBuffer:mla_kvb_buf_ offset:0 atIndex:2];
		[enc setBuffer:cv.bt offset:0 atIndex:3];
		[enc setBytes:&dp length:sizeof(dp) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake((ncols + 63u) / 64u, (total + 31u) / 32u, 1u)
		    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

		MlaFlashParams fp{};
		fp.n_tokens            = n;
		fp.n_heads             = H;
		fp.qk_nope             = nope;
		fp.rope_dim            = mp.rope_dim();
		fp.v_head              = dv;
		fp.kv_lora             = kvl;
		fp.pos_base            = spec.pos;
		fp.slot_id             = spec.slot_id;
		fp.max_blocks_per_slot = cv.max_blocks;
		fp.kv_type             = cv.kv_type;
		fp.row_bytes           = cv.row_bytes;
		fp.is_paged            = cv.is_paged;
		fp.scale               = mp.attn_scale;
		[enc setComputePipelineState:pso_mla_flash_];
		[enc setBuffer:q_raw_buf_ offset:0 atIndex:0];
		[enc setBuffer:mla_kvb_buf_ offset:0 atIndex:1];
		[enc setBuffer:cv.pool offset:cv.pool_off atIndex:2];
		[enc setBuffer:cv.bt offset:0 atIndex:3];
		[enc setBuffer:attn_out_buf_ offset:0 atIndex:4];
		[enc setBytes:&fp length:sizeof(fp) atIndex:5];
		[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(mla_flash_tg_bytes(dq, dv)) atIndex:0];
		[enc dispatchThreadgroups:MTLSizeMake(H, (n + 31u) / 32u, 1u)
		    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	/*
	 * The front half of an MLA attention sublayer, x_norm_buf_ -> the latent cache: Q (LoRA-factored or direct), the
	 * compressed kv_a projection, RoPE of q_pe / k_pe, and the RMSNorm + commit of the latent row of every token. Leaves
	 * q_raw_buf_ and, for LoRA-factored Q, mla_q_a_buf_ (the normalized q_a latent) for the attention that follows.
	 */
	void encode_mla_front(id<MTLComputeCommandEncoder> enc,
			      const MetalLayerWeights &lw,
			      MetalLayerState &st,
			      const SlotBatchSpec &spec) const
	{
		const MlaParams &mp = cfg_.mla;
		const MetalMlaWeights &a = lw.mla;
		const uint32_t H    = cfg_.n_heads;
		const uint32_t nope = mp.qk_nope_head_dim;
		const uint32_t rope = mp.rope_dim();
		const uint32_t dq   = nope + rope;
		const uint32_t kvl  = mp.kv_lora_rank;
		const uint32_t row  = mp.kv_row_elems();
		const uint32_t n    = spec.n_tokens;
		const bool batched  = spec.is_batched();
		const MlaCacheView cv = mla_cache_view(st, spec);
		const NSUInteger meta_bytes = static_cast<NSUInteger>(n) * sizeof(uint32_t);

		/* Queries [n][H * dq]: q_a -> RMSNorm -> q_b, or one direct projection */
		if (a.has_q_lora) {
			encode_matmul(enc, x_norm_buf_, n, a.q_a, a.q_a_bias, mla_q_a_buf_);
			encode_rmsnorm(enc, mla_q_a_buf_, 0u, a.q_a_norm_w, mla_q_a_buf_, n, mp.q_lora_rank, cfg_.rms_eps);
			encode_matmul(enc, mla_q_a_buf_, n, a.q_b, nil, q_raw_buf_);
		} else {
			encode_matmul(enc, x_norm_buf_, n, a.q, a.q_bias, q_raw_buf_);
		}
		/* Compressed keys / values [n][kv_lora | rope] */
		encode_matmul(enc, x_norm_buf_, n, a.kv_a, a.kv_a_bias, mla_kv_raw_buf_);

		encode_mla_rope(enc, q_raw_buf_, H, dq, nope, spec, mp.rope_interleave, mp.rope_yarn_mscale);
		encode_mla_rope(enc, mla_kv_raw_buf_, 1u, row, kvl, spec, mp.rope_interleave, mp.rope_yarn_mscale);

		/* RMSNorm(c_kv), k_pe -> the latent row of every token, in the cache's element type */
		MlaCommitParams cp{};
		cp.n_tokens            = n;
		cp.kv_lora             = kvl;
		cp.rope_dim            = rope;
		cp.row_elems           = row;
		cp.slot_id             = batched ? 0u : spec.slot_id;
		cp.pos_base            = batched ? 0u : spec.pos;
		cp.max_blocks_per_slot = cv.max_blocks;
		cp.kv_type             = cv.kv_type;
		cp.row_bytes           = cv.row_bytes;
		cp.is_batched          = batched ? 1u : 0u;
		cp.is_paged            = cv.is_paged;
		cp.eps                 = cfg_.rms_eps;
		[enc setComputePipelineState:pso_mla_commit_];
		[enc setBuffer:mla_kv_raw_buf_ offset:0 atIndex:0];
		[enc setBuffer:a.kv_a_norm_w offset:0 atIndex:1];
		[enc setBuffer:mla_stage_buf_ offset:0 atIndex:2];
		[enc setBuffer:cv.pool offset:cv.pool_off atIndex:3];
		[enc setBuffer:cv.bt offset:0 atIndex:4];
		if (batched) {
			[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:5];
			[enc setBytes:spec.batch_positions length:meta_bytes atIndex:6];
		} else {
			[enc setBuffer:dummy_buf_ offset:0 atIndex:5];
			[enc setBuffer:dummy_buf_ offset:0 atIndex:6];
		}
		[enc setBytes:&cp length:sizeof(cp) atIndex:7];
		[enc dispatchThreadgroups:MTLSizeMake(n, 1u, 1u)
		    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	/*
	 * One MLA attention sublayer, x_norm_buf_ -> proj_buf_: the front half, attention over the latent cache
	 * (decompressed or absorbed) and the output projection.
	 */
	void encode_mla_attention_impl(id<MTLComputeCommandEncoder> enc,
				       const MetalLayerWeights &lw,
				       MetalLayerState &st,
				       const SlotBatchSpec &spec) const
	{
		encode_mla_front(enc, lw, st, spec);
		if (mla_use_decompress(spec))
			encode_mla_decompressed_attn(enc, lw, st, spec);
		else
			encode_mla_absorbed_attn(enc, lw, st, spec);
		encode_matmul(enc, attn_out_buf_, spec.n_tokens, lw.attn_output, lw.attn_output_bias, proj_buf_);
	}

	/* The longest sequence any query of the call attends: a query at position p sees p + 1 keys. */
	static uint32_t spec_max_seq(const SlotBatchSpec &spec)
	{
		if (!spec.is_batched())
			return spec.pos + spec.n_tokens;
		uint32_t m = 0u;
		for (uint32_t i = 0u; i < spec.n_tokens; i++)
			m = std::max(m, spec.batch_positions[i] + 1u);
		return m;
	}

	/*
	 * True when every query of the call attends all of its keys (index_topk covers the longest sequence): the indexer's
	 * selection is the identity then and a DSA layer runs plain MLA attention.
	 */
	bool dsa_call_dense(const SlotBatchSpec &spec) const
	{
		return spec_max_seq(spec) <= cfg_.glm5.dsa.topk;
	}

	/*
	 * Pooled keys of the blocks completed by the index rows a call with `spec` wrote: a single-slot call completes
	 * [pos / kpool, (pos + n) / kpool); a batched item (one token) at most one block.
	 */
	void encode_dsa_pool(id<MTLComputeCommandEncoder> enc,
			     const MetalDsaWeights &ix,
			     const MetalLayerState &st,
			     const SlotBatchSpec &spec) const
	{
		const DsaIndexerParams &dp = cfg_.glm5.dsa;
		const bool     batched = spec.is_batched();
		const uint32_t n_items = batched ? spec.n_tokens : 1u;
		const uint32_t per     = batched ? 1u : spec.n_tokens;
		const uint32_t blocks  = batched ? 1u : ((spec.pos + per) / dp.kpool - spec.pos / dp.kpool);
		if (blocks == 0u)
			return;

		Glm5DsaPoolParams pp{};
		pp.n_items          = n_items;
		pp.n_per_item       = per;
		pp.max_blocks       = blocks;
		pp.kpool            = dp.kpool;
		pp.head_dim         = dp.head_dim;
		pp.slot_id          = batched ? 0u : spec.slot_id;
		pp.pos_base         = batched ? 0u : spec.pos;
		pp.is_batched       = batched ? 1u : 0u;
		pp.idx_slot_stride  = static_cast<uint32_t>(st.dsa_idx_bytes / sizeof(float));
		pp.pool_slot_stride = static_cast<uint32_t>(st.dsa_pool_bytes / sizeof(float));
		const NSUInteger meta_bytes = static_cast<NSUInteger>(n_items) * sizeof(uint32_t);
		[enc setComputePipelineState:pso_dsa_pool_];
		[enc setBuffer:st.dsa_idx offset:0 atIndex:0];
		[enc setBuffer:(ix.ape != nil ? ix.ape : dummy_buf_) offset:0 atIndex:1];
		[enc setBuffer:st.dsa_pool offset:0 atIndex:2];
		if (batched) {
			[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:3];
			[enc setBytes:spec.batch_positions length:meta_bytes atIndex:4];
		} else {
			[enc setBuffer:dummy_buf_ offset:0 atIndex:3];
			[enc setBuffer:dummy_buf_ offset:0 atIndex:4];
		}
		[enc setBytes:&pp length:sizeof(pp) atIndex:5];
		[enc dispatchThreadgroups:MTLSizeMake(blocks, n_items, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	/*
	 * The indexer's per-token state of a DSA call, kept current on every call (also when the call itself runs dense) so a
	 * later sparse call finds the rows and pooled blocks of the whole prefix: the key / gate projections, LayerNorm + RoPE
	 * into the [key | gate] rows, and the pooled keys of the blocks the call completed.
	 */
	void encode_dsa_index_update(id<MTLComputeCommandEncoder> enc,
				     const MetalLayerWeights &lw,
				     MetalLayerState &st,
				     const SlotBatchSpec &spec) const
	{
		const DsaIndexerParams &dp = cfg_.glm5.dsa;
		const MetalDsaWeights  &ix = lw.dsa;
		const uint32_t n       = spec.n_tokens;
		const bool     batched = spec.is_batched();
		const bool     gated   = dp.kpool > 1u; /* a one-key block is its own pooled key: no pool gate */
		const NSUInteger meta_bytes = static_cast<NSUInteger>(n) * sizeof(uint32_t);

		encode_matmul(enc, x_norm_buf_, n, ix.wk, nil, dsa_k_buf_);
		if (gated)
			encode_matmul(enc, x_norm_buf_, n, ix.pool_gate, nil, dsa_g_buf_);

		Glm5DsaIdxParams ip{};
		ip.n_tokens    = n;
		ip.head_dim    = dp.head_dim;
		ip.rope_dim    = cfg_.mla.rope_dim();
		ip.slot_id     = batched ? 0u : spec.slot_id;
		ip.pos_base    = batched ? 0u : spec.pos;
		ip.is_batched  = batched ? 1u : 0u;
		ip.rope_neox   = dp.rope_interleave ? 0u : 1u;
		ip.has_bias    = (ix.k_norm_b != nil) ? 1u : 0u;
		ip.slot_stride = static_cast<uint32_t>(st.dsa_idx_bytes / sizeof(float));
		ip.eps         = 1e-6f;
		ip.has_gate    = gated ? 1u : 0u;
		[enc setComputePipelineState:pso_dsa_idx_prep_];
		[enc setBuffer:dsa_k_buf_ offset:0 atIndex:0];
		[enc setBuffer:(gated ? dsa_g_buf_ : dummy_buf_) offset:0 atIndex:1];
		[enc setBuffer:ix.k_norm_w offset:0 atIndex:2];
		[enc setBuffer:(ix.k_norm_b != nil ? ix.k_norm_b : dummy_buf_) offset:0 atIndex:3];
		[enc setBuffer:(mla_inv_freq_buf_ != nil ? mla_inv_freq_buf_ : dummy_buf_) offset:0 atIndex:4];
		[enc setBuffer:st.dsa_idx offset:0 atIndex:5];
		if (batched) {
			[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:6];
			[enc setBytes:spec.batch_positions length:meta_bytes atIndex:7];
		} else {
			[enc setBuffer:dummy_buf_ offset:0 atIndex:6];
			[enc setBuffer:dummy_buf_ offset:0 atIndex:7];
		}
		[enc setBytes:&ip length:sizeof(ip) atIndex:8];
		[enc dispatchThreadgroups:MTLSizeMake(n, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

		encode_dsa_pool(enc, ix, st, spec);
	}

	/*
	 * Indexer queries and head weights of the n queries of a sparse DSA call: dsa_q_buf_ [n][heads][head_dim] from the
	 * normalized q_a latent, with the leading rope_dim elements of every head rotated, and dsa_w_buf_ [n][heads].
	 */
	void encode_dsa_queries(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw, const SlotBatchSpec &spec) const
	{
		const DsaIndexerParams &dp = cfg_.glm5.dsa;
		const uint32_t n = spec.n_tokens;
		encode_matmul(enc, mla_q_a_buf_, n, lw.dsa.wq_b, nil, dsa_q_buf_);
		encode_matmul(enc, x_norm_buf_, n, lw.dsa.weights_proj, nil, dsa_w_buf_);
		encode_mla_rope(enc, dsa_q_buf_, dp.n_heads, dp.head_dim, 0u, spec, dp.rope_interleave, 1.0f);
	}

	/*
	 * Block selection of the m queries [c0, c0 + m) of a sparse DSA call: block scores over the pooled keys and the top
	 * index_topk / kpool blocks (or the dense sentinel for a query whose prefix fits), into dsa_sel_buf_ / dsa_cnt_buf_.
	 */
	void encode_dsa_select(id<MTLComputeCommandEncoder> enc,
			       const MetalLayerState &st,
			       const SlotBatchSpec &spec,
			       uint32_t c0,
			       uint32_t m) const
	{
		const DsaIndexerParams &dp = cfg_.glm5.dsa;
		const bool batched = spec.is_batched();
		Glm5DsaSelectParams p{};
		p.n_items          = m;
		p.kpool            = dp.kpool;
		p.keep_blocks      = dp.topk / dp.kpool;
		p.n_heads          = dp.n_heads;
		p.head_dim         = dp.head_dim;
		p.max_blocks       = static_cast<uint32_t>(dsa_scores_max_blk_);
		p.slot_id          = batched ? 0u : spec.slot_id;
		p.pos_base         = batched ? 0u : (spec.pos + c0);
		p.is_batched       = batched ? 1u : 0u;
		p.pool_slot_stride = static_cast<uint32_t>(st.dsa_pool_bytes / sizeof(float));
		p.w_scale          = 1.0f / std::sqrt(static_cast<float>(dp.n_heads) * static_cast<float>(dp.head_dim));
		const NSUInteger meta_bytes = static_cast<NSUInteger>(m) * sizeof(uint32_t);
		[enc setComputePipelineState:pso_dsa_select_];
		[enc setBuffer:dsa_q_buf_ offset:static_cast<NSUInteger>(c0) * dp.n_heads * dp.head_dim * sizeof(float) atIndex:0];
		[enc setBuffer:dsa_w_buf_ offset:static_cast<NSUInteger>(c0) * dp.n_heads * sizeof(float) atIndex:1];
		[enc setBuffer:st.dsa_pool offset:0 atIndex:2];
		[enc setBuffer:dsa_scores_buf_ offset:0 atIndex:3];
		[enc setBuffer:dsa_sel_buf_ offset:0 atIndex:4];
		[enc setBuffer:dsa_cnt_buf_ offset:0 atIndex:5];
		if (batched) {
			[enc setBytes:spec.batch_slot_ids + c0 length:meta_bytes atIndex:6];
			[enc setBytes:spec.batch_positions + c0 length:meta_bytes atIndex:7];
		} else {
			[enc setBuffer:dummy_buf_ offset:0 atIndex:6];
			[enc setBuffer:dummy_buf_ offset:0 atIndex:7];
		}
		[enc setBytes:&p length:sizeof(p) atIndex:8];
		[enc dispatchThreadgroups:MTLSizeMake(m, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	/*
	 * GLM-5.3 DSA sublayer, x_norm_buf_ -> proj_buf_: the MLA front half over the latent cache, the indexer's rows and
	 * pooled keys, then absorbed attention over the blocks the indexer selects (plain MLA attention while every query
	 * attends all of its keys), and the output projection.
	 */
	void encode_dsa_attention_impl(id<MTLComputeCommandEncoder> enc,
				       const MetalLayerWeights &lw,
				       MetalLayerState &st,
				       const SlotBatchSpec &spec) const
	{
		encode_mla_front(enc, lw, st, spec);
		encode_dsa_index_update(enc, lw, st, spec);
		if (dsa_call_dense(spec)) {
			if (mla_use_decompress(spec))
				encode_mla_decompressed_attn(enc, lw, st, spec);
			else
				encode_mla_absorbed_attn(enc, lw, st, spec);
		} else {
			encode_dsa_queries(enc, lw, spec);
			encode_mla_absorbed_attn(enc, lw, st, spec, true);
		}
		encode_matmul(enc, attn_out_buf_, spec.n_tokens, lw.attn_output, lw.attn_output_bias, proj_buf_);
	}

	/*
	 * Routed experts of a swiglu_limit layer: clamped gate / up from the FP16 expert copies, then the
	 * registry's weighted down projection over the experts this backend owns.
	 */
	void encode_mla_limit_experts(id<MTLComputeCommandEncoder> enc,
				      const MetalLayerWeights &lw,
				      uint32_t n_tokens,
				      id<MTLBuffer> out_buf) const
	{
		const uint32_t top_k    = cfg_.n_experts_used;
		const uint32_t d_ff_exp = cfg_.d_ff_expert;

		MlaMoeLimitParams p{};
		p.n_tokens  = n_tokens;
		p.top_k     = top_k;
		p.d_model   = cfg_.d_model;
		p.d_ff_exp  = d_ff_exp;
		p.exp_start = lw.exp_start;
		p.exp_end   = lw.exp_end;
		p.limit     = cfg_.swiglu_limit;
		[enc setComputePipelineState:pso_mla_moe_limit_];
		[enc setBuffer:x_norm_buf_ offset:0 atIndex:0];
		[enc setBuffer:lw.moe_gate_f16 offset:0 atIndex:1];
		[enc setBuffer:lw.moe_up_f16 offset:0 atIndex:2];
		[enc setBuffer:moe_exp_ids_buf_ offset:0 atIndex:3];
		[enc setBuffer:moe_act_buf_ offset:0 atIndex:4];
		[enc setBytes:&p length:sizeof(p) atIndex:5];
		[enc dispatchThreadgroups:MTLSizeMake((d_ff_exp + 3u) / 4u, n_tokens * top_k, 1u)
		    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

		int rc = quant_reg_.encode_moe_down(enc, moe_act_buf_, lw.ffn_down_exps,
						    moe_exp_ids_buf_, moe_exp_weights_buf_, out_buf,
						    n_tokens, top_k, d_ff_exp, cfg_.d_model,
						    lw.exp_start, lw.exp_end);
		if (rc != 0) {
			std::fprintf(stderr,
				     "MetalBackend: encode_moe_down failed (rc=%d, fmt=%u)\n",
				     rc, static_cast<unsigned>(lw.ffn_down_exps.format));
			pending_error_ = true;
		}
	}

	/* ------------------------------------------------------------------ */
	/* Blit & wire transfer helpers                                       */
	/* ------------------------------------------------------------------ */

	int export_f32_buf_to_shared(id<MTLBuffer> src_buf,
				     size_t n_elems,
				     macrdna_metal_buf_t *shared,
				     size_t byte_offset,
				     bool wire_f32,
				     size_t src_elem_offset = 0u)
	{
		struct macrdna_metal_buf_info info;
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.mtl_buffer)
			return rc != 0 ? rc : -EIO;

		const size_t n_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		const size_t src_byte_off = src_elem_offset * sizeof(float);
		if (n_elems > std::numeric_limits<uint32_t>::max())
			return -EINVAL;
		if (byte_offset > info.size || n_bytes > info.size - byte_offset)
			return -EINVAL;
		if (wire_f32 && ((byte_offset & 3u) != 0u || (n_bytes & 3u) != 0u))
			return -EINVAL;
		if (!wire_f32 && (byte_offset & 1u) != 0u)
			return -EINVAL;

		@autoreleasepool {
			id<MTLBuffer> shared_mtl = static_cast<id<MTLBuffer>>(info.mtl_buffer);
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;

			if (wire_f32) {
				id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
				if (blit == nil)
					return -ENOMEM;
				[blit copyFromBuffer:src_buf
					sourceOffset:static_cast<NSUInteger>(src_byte_off)
					    toBuffer:shared_mtl
				   destinationOffset:static_cast<NSUInteger>(byte_offset)
						size:static_cast<NSUInteger>(n_bytes)];
				[blit endEncoding];
			} else {
				id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
				if (enc == nil)
					return -ENOMEM;
				CastWireParams p{};
				p.half_offset = static_cast<uint64_t>(byte_offset >> 1);
				p.count       = static_cast<uint32_t>(n_elems);
				p.pad         = 0u;
				[enc setComputePipelineState:pso_pack_f16_];
				[enc setBuffer:src_buf offset:static_cast<NSUInteger>(src_byte_off) atIndex:0];
				[enc setBuffer:shared_mtl offset:0 atIndex:1];
				[enc setBytes:&p length:sizeof(p) atIndex:2];
				dispatch_1d(enc, pso_pack_f16_, static_cast<uint32_t>(n_elems));
				[enc endEncoding];
			}

			rc = commit_and_wait(cb);
		}
		return rc;
	}

	int import_f32_buf_from_shared(macrdna_metal_buf_t *shared,
				       size_t byte_offset,
				       id<MTLBuffer> dst_buf,
				       size_t n_elems,
				       bool wire_f32)
	{
		struct macrdna_metal_buf_info info;
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.mtl_buffer)
			return rc != 0 ? rc : -EIO;

		const size_t n_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		if (n_elems > std::numeric_limits<uint32_t>::max())
			return -EINVAL;
		if (byte_offset > info.size || n_bytes > info.size - byte_offset)
			return -EINVAL;
		if (wire_f32 && ((byte_offset & 3u) != 0u || (n_bytes & 3u) != 0u))
			return -EINVAL;
		if (!wire_f32 && (byte_offset & 1u) != 0u)
			return -EINVAL;

		@autoreleasepool {
			id<MTLBuffer> shared_mtl = static_cast<id<MTLBuffer>>(info.mtl_buffer);
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;

			if (wire_f32) {
				id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
				if (blit == nil)
					return -ENOMEM;
				[blit copyFromBuffer:shared_mtl
					sourceOffset:static_cast<NSUInteger>(byte_offset)
					    toBuffer:dst_buf
				   destinationOffset:0u
						size:static_cast<NSUInteger>(n_bytes)];
				[blit endEncoding];
			} else {
				id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
				if (enc == nil)
					return -ENOMEM;
				CastWireParams p{};
				p.half_offset = static_cast<uint64_t>(byte_offset >> 1);
				p.count       = static_cast<uint32_t>(n_elems);
				p.pad         = 0u;
				[enc setComputePipelineState:pso_unpack_f16_];
				[enc setBuffer:shared_mtl offset:0 atIndex:0];
				[enc setBuffer:dst_buf offset:0 atIndex:1];
				[enc setBytes:&p length:sizeof(p) atIndex:2];
				dispatch_1d(enc, pso_unpack_f16_, static_cast<uint32_t>(n_elems));
				[enc endEncoding];
			}

			rc = commit_and_wait(cb);
		}
		return rc;
	}

	bool has_any_recurrent_state() const
	{
		return has_any_linear_ || has_any_mamba2_ || has_any_shortconv_;
	}

	int copy_recurrent_states(bool to_snapshot)
	{
		if (states_.size() != layers_.size())
			return -EINVAL;
		if (!has_any_recurrent_state() && !has_any_kda_ && !has_any_ple_)
			return 0;

		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;
			id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
			if (blit == nil)
				return -ENOMEM;

			for (size_t idx = 0; idx < layers_.size(); idx++) {
				auto &st = states_[idx];
				if (st.conv_bytes > 0u && st.conv_state != nil && st.snap_conv_state != nil) {
					id<MTLBuffer> src = to_snapshot ? st.conv_state : st.snap_conv_state;
					id<MTLBuffer> dst = to_snapshot ? st.snap_conv_state : st.conv_state;
					[blit copyFromBuffer:src
						sourceOffset:0u
						    toBuffer:dst
					   destinationOffset:0u
							size:static_cast<NSUInteger>(st.conv_bytes)];
				}
				if (st.s_bytes > 0u && st.delta_s != nil && st.snap_delta_s != nil) {
					id<MTLBuffer> src = to_snapshot ? st.delta_s : st.snap_delta_s;
					id<MTLBuffer> dst = to_snapshot ? st.snap_delta_s : st.delta_s;
					[blit copyFromBuffer:src
						sourceOffset:0u
						    toBuffer:dst
					   destinationOffset:0u
							size:static_cast<NSUInteger>(st.s_bytes)];
				}
				if (st.ple_conv_bytes > 0u && st.ple_conv_state != nil && st.snap_ple_conv_state != nil) {
					id<MTLBuffer> src = to_snapshot ? st.ple_conv_state : st.snap_ple_conv_state;
					id<MTLBuffer> dst = to_snapshot ? st.snap_ple_conv_state : st.ple_conv_state;
					[blit copyFromBuffer:src
						sourceOffset:0u
						    toBuffer:dst
					   destinationOffset:0u
							size:static_cast<NSUInteger>(st.ple_conv_bytes)];
				}
				if (!to_snapshot) {
					st.hist_ssm_cursor = 0u;
					st.hist_ple_cursor = 0u;
				}
			}

			[blit endEncoding];
			commit_cb(cb);
		}
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* DeviceStateAdapter overrides                                       */
	/* ------------------------------------------------------------------ */

	int alloc_device_state(const DeviceStateAllocPlan &plan,
			       const KvBlockPool &initial_pool) override
	{
		if (cfg_.uses_mla() && !experts_only_ && kv_type_is_rotated(plan.kv_type_k) &&
		    ((cfg_.mla.kv_lora_rank % 32u) != 0u || (cfg_.mla.rope_dim() % 32u) != 0u))
			return -ENOTSUP;
		uint32_t splitk_cap_items = 0u;
		size_t   splitk_o_bytes   = 0u;
		size_t   splitk_ml_bytes  = 0u;
		uint32_t mla_splitk_cap_hs = 0u;
		/*
		 * Absorbed MLA attention needs split-K partial scratch wherever it runs: over the paged trunk cache
		 * and, for the embedded MTP block, over its contiguous cache. A standalone MTP-only slice owns no
		 * trunk layers (so no paged cache) and still allocates it.
		 */
		const bool mla_scratch = cfg_.uses_mla() && (plan.has_paged_kv || mtp_.loaded);
		if (mla_scratch) {
			/* One kv_lora row per (item, head, split): a full chunk of items unsplit, or ~2 * kMetalTargetWg splits. */
			uint64_t hs = 0u, sk_o = 0u, sk_ml = 0u;
			if (__builtin_mul_overflow(static_cast<uint64_t>(kMlaAbsorbChunk),
						   static_cast<uint64_t>(cfg_.n_heads), &hs))
				return -EINVAL;
			hs = std::max<uint64_t>(hs, 2ULL * kMetalTargetWg);
			if (hs > std::numeric_limits<uint32_t>::max() ||
			    __builtin_mul_overflow(hs, static_cast<uint64_t>(cfg_.mla.kv_lora_rank) * sizeof(float), &sk_o) ||
			    __builtin_mul_overflow(hs, 2ULL * sizeof(float), &sk_ml) ||
			    sk_o > std::numeric_limits<size_t>::max() ||
			    sk_ml > std::numeric_limits<size_t>::max())
				return -EINVAL;
			mla_splitk_cap_hs = static_cast<uint32_t>(hs);
			splitk_o_bytes    = static_cast<size_t>(sk_o);
			splitk_ml_bytes   = static_cast<size_t>(sk_ml);
		} else if (plan.has_paged_kv || plan.has_swa_ring) {
			const uint32_t nh_safe = std::max<uint32_t>(1u, cfg_.n_heads);
			splitk_cap_items = std::max(
				plan.max_slots, (kMetalTargetWg + nh_safe - 1u) / nh_safe);
			uint64_t sk_base = 0u, sk_o = 0u, sk_ml = 0u;
			if (__builtin_mul_overflow(static_cast<uint64_t>(splitk_cap_items),
			                           static_cast<uint64_t>(cfg_.n_heads), &sk_base) ||
			    __builtin_mul_overflow(sk_base, static_cast<uint64_t>(kMaxSplitK),
			                           &sk_base) ||
			    __builtin_mul_overflow(sk_base,
			                           static_cast<uint64_t>(cfg_.max_head_dim()) *
			                                   sizeof(float),
			                           &sk_o) ||
			    __builtin_mul_overflow(sk_base, 2ULL * sizeof(float), &sk_ml) ||
			    sk_o > std::numeric_limits<size_t>::max() ||
			    sk_ml > std::numeric_limits<size_t>::max())
				return -EINVAL;
			splitk_o_bytes  = static_cast<size_t>(sk_o);
			splitk_ml_bytes = static_cast<size_t>(sk_ml);
		}

		(void)sync();

		const bool     prev_rec_hist  = rec_history_enabled_;
		const uint32_t prev_rec_slots = rec_history_max_slots_;

		@autoreleasepool {
			clear_state();
			max_seq_len_ = plan.max_seq_len;
			max_slots_   = plan.max_slots;
			slot_mrope_delta_.assign(plan.max_slots, 0);

			if (plan.has_paged_kv) {
				const size_t bt_bytes = initial_pool.block_table_count() * sizeof(uint32_t);
				block_table_buf_ = alloc_shared_buf(bt_bytes);
				if (block_table_buf_ == nil) {
					clear_state();
					return -ENOMEM;
				}
				if (bt_bytes > 0u) {
					std::memcpy([block_table_buf_ contents],
						    initial_pool.block_table_data(), bt_bytes);
				}
			}
			if (plan.has_paged_kv || plan.has_swa_ring || mla_scratch) {
				splitk_o_buf_  = alloc_zero_buf(splitk_o_bytes);
				splitk_ml_buf_ = alloc_zero_buf(splitk_ml_bytes);
				if (splitk_o_buf_ == nil || splitk_ml_buf_ == nil) {
					clear_state();
					return -ENOMEM;
				}
				splitk_cap_items_  = splitk_cap_items;
				mla_splitk_cap_hs_ = mla_splitk_cap_hs;
			}

			if (cfg_.has_ple() && !experts_only_) {
				const int32_t fill_tok = (cfg_.ple_eos_token_id >= 0) ? cfg_.ple_eos_token_id : 0;
				ple_token_history_slots_.assign(max_slots_,
								std::vector<int32_t>(max_seq_len_, fill_tok));
			}

			states_.resize(layers_.size());
			if (!experts_only_) {
				for (size_t idx = 0; idx < layers_.size(); idx++) {
					const uint32_t gl =
						layer_start_ + static_cast<uint32_t>(idx);
					const bool owns_kv = cfg_.layer_owns_kv(gl);
					const uint32_t ring_blocks =
						(owns_kv && idx < plan.layer_swa_ring_blocks.size())
							? plan.layer_swa_ring_blocks[idx]
							: 0u;
					const bool ring = ring_blocks > 0u &&
					                  layer_kind_has_kv(layers_[idx].kind);
					const size_t k_bytes =
						owns_kv ? (ring ? plan.layer_swa_k_bytes[idx]
					                        : plan.k_pool_bytes)
							: 0u;
					const size_t v_bytes =
						owns_kv ? (ring ? plan.layer_swa_v_bytes[idx]
					                        : plan.v_pool_bytes)
							: 0u;
					int rc = alloc_layer_state(layers_[idx], states_[idx],
					                           max_seq_len_, max_slots_,
					                           /*is_paged=*/true, k_bytes,
					                           v_bytes, plan.live_state_format);
					if (rc != 0) {
						clear_state();
						return rc;
					}
					states_[idx].ring_blocks = ring_blocks;
					states_[idx].kv_cap_blocks =
						(owns_kv && !ring && plan.has_paged_kv &&
					         layer_kind_has_kv(layers_[idx].kind))
							? plan.num_blocks
							: 0u;
					states_[idx].sliding_window =
						ring ? cfg_.layer_sliding_window(gl) : 0u;
					states_[idx].rope_local = rope_uses_local_table(cfg_, gl);
				}
			}

			if (mtp_.loaded) {
				int rc = alloc_layer_state(mtp_.layer, mtp_state_,
							   max_seq_len_, 1u,
							   /*is_paged=*/false, 0u, 0u,
							   plan.live_state_format);
				if (rc != 0) {
					clear_state();
					return rc;
				}
			}
		}

		if (prev_rec_hist && prev_rec_slots > 0u) {
			int hrc = set_recurrent_history_mode(true, prev_rec_slots);
			if (hrc != 0) {
				clear_state();
				return hrc;
			}
		}

		return 0;
	}

	int grow_kv_pool(uint32_t new_num_blocks, size_t new_k_pool_bytes,
	                 size_t new_v_pool_bytes) override
	{
		if (experts_only_)
			return 0;
		const uint64_t max_buf = max_buffer_length();
		if (max_buf > 0u && (new_k_pool_bytes > max_buf || new_v_pool_bytes > max_buf))
			return -ENOMEM;

		int rc = sync();
		if (rc != 0)
			return rc;

		@autoreleasepool {
			for (auto &st : states_) {
				if (st.ring_blocks > 0u || st.k_pool == nil ||
				    st.kv_cap_blocks >= new_num_blocks)
					continue;
				if (new_k_pool_bytes < st.k_pool_bytes ||
				    (new_v_pool_bytes == 0u
				             ? (st.v_pool != nil)
				             : (new_v_pool_bytes < st.v_pool_bytes))) {
					residency_.commit_if_dirty();
					return -EINVAL;
				}

				id<MTLBuffer> new_k = alloc_shared_buf(new_k_pool_bytes);
				id<MTLBuffer> new_v = (new_v_pool_bytes > 0u)
				                              ? alloc_shared_buf(new_v_pool_bytes)
				                              : nil;
				if (new_k == nil || (new_v_pool_bytes > 0u && new_v == nil)) {
					free_buf(new_k);
					free_buf(new_v);
					residency_.commit_if_dirty();
					return -ENOMEM;
				}

				if (st.k_pool_bytes > 0u) {
					std::memcpy([new_k contents], [st.k_pool contents],
					            st.k_pool_bytes);
				}
				if (new_k_pool_bytes > st.k_pool_bytes) {
					std::memset(static_cast<uint8_t *>([new_k contents]) +
					                    st.k_pool_bytes,
					            0, new_k_pool_bytes - st.k_pool_bytes);
				}
				if (new_v != nil) {
					if (st.v_pool_bytes > 0u && st.v_pool != nil) {
						std::memcpy([new_v contents], [st.v_pool contents],
						            st.v_pool_bytes);
					}
					if (new_v_pool_bytes > st.v_pool_bytes) {
						std::memset(
							static_cast<uint8_t *>([new_v contents]) +
								st.v_pool_bytes,
							0, new_v_pool_bytes - st.v_pool_bytes);
					}
				}

				free_buf(st.k_pool);
				st.k_pool = new_k;
				st.k_pool_bytes = new_k_pool_bytes;
				if (new_v != nil) {
					free_buf(st.v_pool);
					st.v_pool = new_v;
					st.v_pool_bytes = new_v_pool_bytes;
				}
				st.kv_cap_blocks = new_num_blocks;
			}
			residency_.commit_if_dirty();
		}
		return 0;
	}

	void reset_slot_non_kv(uint32_t slot_id, bool /*do_sync*/) override
	{
		(void)sync();
		@autoreleasepool {
			reset_slot_locked(slot_id);
		}
	}

	void reset_all_non_kv() override
	{
		(void)sync();
		@autoreleasepool {
			for (uint32_t s = 0u; s < max_slots(); s++)
				reset_slot_locked(s);
		}
	}

	int transfer_batch(const StateTransferBatch &batch) override
	{
		int rc = sync();
		if (rc != 0)
			return rc;
		if (batch.ops.empty())
			return 0;

		@autoreleasepool {
			bool has_qsa_repool = false;
			struct DsaRepool {
				size_t   layer;
				bool     mtp;
				uint32_t slot, t0, t1;
			};
			std::vector<DsaRepool> dsa_repool;
			for (const auto &op : batch.ops) {
				if (op.kind == StateTransferKind::KvRange) {
					if (op.layer_idx >= states_.size())
						return -EINVAL;
					auto &st = states_[op.layer_idx];
					const uint32_t op_nkvh = (op.n_kv_heads > 0u)
					                                 ? op.n_kv_heads
					                                 : batch.n_kv_heads;
					const size_t op_k_rb = (op.k_row_bytes > 0u)
					                               ? op.k_row_bytes
					                               : batch.k_row_bytes;
					const size_t op_v_rb = (op.k_row_bytes > 0u)
					                               ? op.v_row_bytes
					                               : batch.v_row_bytes;
					/* a latent (MLA) cache has no V pool: op_v_rb == 0 */
					if (st.k_pool == nil || (op_v_rb > 0u && st.v_pool == nil))
						return -EINVAL;
					auto *k_base = static_cast<uint8_t *>([st.k_pool contents]);
					auto *v_base = (st.v_pool != nil)
					                       ? static_cast<uint8_t *>(
									 [st.v_pool contents])
					                       : nullptr;
					if (!k_base || (op_v_rb > 0u && !v_base))
						return -EIO;
					if (op.shared_info && op.shared_info->mtl_buffer) {
						id<MTLBuffer> sh = static_cast<id<MTLBuffer>>(op.shared_info->mtl_buffer);
						void *sb = [sh contents];
						if (!sb)
							return -EIO;
						const size_t k_bytes =
							static_cast<size_t>(op.n_tokens) * op_nkvh *
							op_k_rb;
						StateTransferOp mop = op;
						mop.host_k = static_cast<uint8_t *>(sb) + op.shared_byte_offset;
						mop.host_v = mop.host_k + k_bytes;
						transfer_kv_range_direct(batch, mop, k_base, v_base);
					} else {
						transfer_kv_range_direct(batch, op, k_base, v_base);
					}
				} else if (op.kind == StateTransferKind::AuxSlice) {
					if (op.bytes == 0u)
						continue;
					uint8_t *host_p = op.host_ptr;
					if (op.shared_info && op.shared_info->mtl_buffer) {
						id<MTLBuffer> sh = static_cast<id<MTLBuffer>>(op.shared_info->mtl_buffer);
						void *sb = [sh contents];
						if (!sb)
							return -EIO;
						host_p = static_cast<uint8_t *>(sb) + op.shared_byte_offset;
					}
					if (!host_p)
						return -EIO;

					uint8_t *dev_p = nullptr;
					if (op.aux_kind == StateAuxKind::MtpK) {
						if (mtp_state_.k_cache == nil)
							return -EINVAL;
						dev_p = static_cast<uint8_t *>([mtp_state_.k_cache contents]);
					} else if (op.aux_kind == StateAuxKind::MtpV) {
						if (mtp_state_.v_cache == nil)
							return -EINVAL;
						dev_p = static_cast<uint8_t *>([mtp_state_.v_cache contents]);
					} else if (op.aux_kind == StateAuxKind::MtpDsaIdx) {
						if (mtp_state_.dsa_idx == nil)
							return -EINVAL;
						dev_p = static_cast<uint8_t *>([mtp_state_.dsa_idx contents]);
					} else {
						if (op.layer_idx >= states_.size())
							return -EINVAL;
						auto &st = states_[op.layer_idx];
						switch (op.aux_kind) {
						case StateAuxKind::QsaIdxK:
							if (st.idx_k_raw == nil)
								continue;
							dev_p = static_cast<uint8_t *>(
								slot_ptr(st.idx_k_raw, op.slot_id, st.idx_k_raw_bytes));
							break;
						case StateAuxKind::ConvState:
							if (st.conv_state == nil)
								continue;
							dev_p = static_cast<uint8_t *>(
								slot_ptr(st.conv_state, op.slot_id, st.conv_bytes));
							break;
						case StateAuxKind::DeltaS:
							if (st.delta_s == nil)
								continue;
							dev_p = static_cast<uint8_t *>(
								slot_ptr(st.delta_s, op.slot_id, st.s_bytes));
							break;
						case StateAuxKind::PleConv:
							if (st.ple_conv_state == nil)
								continue;
							dev_p = static_cast<uint8_t *>(
								slot_ptr(st.ple_conv_state, op.slot_id, st.ple_conv_bytes));
							break;
						case StateAuxKind::DsaIdx:
							if (st.dsa_idx == nil)
								continue;
							dev_p = static_cast<uint8_t *>(
								slot_ptr(st.dsa_idx, op.slot_id, st.dsa_idx_bytes));
							break;
						default:
							return -EINVAL;
						}
					}
					if (!dev_p)
						return -EIO;
					if (batch.is_read) {
						std::memcpy(host_p, dev_p + op.dev_byte_offset, op.bytes);
					} else {
						std::memcpy(dev_p + op.dev_byte_offset, host_p, op.bytes);
						/* Rewritten indexer rows invalidate the pooled keys derived from them. */
						if (op.aux_kind == StateAuxKind::DsaIdx || op.aux_kind == StateAuxKind::MtpDsaIdx) {
							const size_t row_bytes = static_cast<size_t>(2u) * cfg_.glm5.dsa.head_dim * sizeof(float);
							dsa_repool.push_back({op.layer_idx, op.aux_kind == StateAuxKind::MtpDsaIdx, op.slot_id,
									      static_cast<uint32_t>(op.dev_byte_offset / row_bytes),
									      static_cast<uint32_t>((op.dev_byte_offset + op.bytes) / row_bytes)});
						}
					}
				} else if (op.kind == StateTransferKind::QsaRepool) {
					has_qsa_repool = true;
				}
			}

			if (has_qsa_repool) {
				id<MTLCommandBuffer> cb = [queue_ commandBuffer];
				if (cb == nil)
					return -ENOMEM;
				id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
				if (enc == nil)
					return -ENOMEM;
				for (const auto &op : batch.ops) {
					if (op.kind != StateTransferKind::QsaRepool)
						continue;
					if (op.layer_idx >= layers_.size() || op.layer_idx >= states_.size()) {
						[enc endEncoding];
						return -EINVAL;
					}
					if (op.pool_end > op.pool_start) {
						encode_qsa_pool_range(enc, layers_[op.layer_idx], states_[op.layer_idx],
								      op.pool_start, op.pool_end, op.slot_id);
					}
				}
				[enc endEncoding];
				rc = commit_and_wait(cb);
				if (rc != 0)
					return rc;
			}

			if (!dsa_repool.empty()) {
				id<MTLCommandBuffer> cb = [queue_ commandBuffer];
				if (cb == nil)
					return -ENOMEM;
				id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
				if (enc == nil)
					return -ENOMEM;
				for (const DsaRepool &r : dsa_repool) {
					const MetalLayerWeights &lw = r.mtp ? mtp_.layer : layers_[r.layer];
					const MetalLayerState   &st = r.mtp ? mtp_state_ : states_[r.layer];
					if (r.t1 > r.t0)
						encode_dsa_pool(enc, lw.dsa, st, SlotBatchSpec::single(r.slot, r.t0, r.t1 - r.t0));
				}
				[enc endEncoding];
				rc = commit_and_wait(cb);
				if (rc != 0)
					return rc;
			}
		}
		return 0;
	}

	void capture_ple_history(uint32_t slot_id, uint32_t seq_len,
				 std::vector<int32_t> &out) const override
	{
		if (slot_id < ple_token_history_slots_.size() &&
		    seq_len <= ple_token_history_slots_[slot_id].size()) {
			const auto &hist = ple_token_history_slots_[slot_id];
			out.assign(hist.begin(), hist.begin() + seq_len);
		}
	}

	void restore_ple_history(uint32_t slot_id, uint32_t copy_seq,
				 const std::vector<int32_t> &tokens) override
	{
		if (slot_id >= ple_token_history_slots_.size())
			return;
		auto &hist = ple_token_history_slots_[slot_id];
		size_t n = std::min<size_t>(copy_seq, tokens.size());
		if (n <= hist.size())
			std::memcpy(hist.data(), tokens.data(), n * sizeof(int32_t));
	}

	/* ------------------------------------------------------------------ */
	/* Cinder Scope capture helpers                                       */
	/* ------------------------------------------------------------------ */

	static constexpr uint32_t kMetalScopeCaptureMask =
		scope::kScopeCaptureWrites | scope::kScopeCaptureRouting | scope::kScopeCaptureLens;

	bool scope_active_for_step(uint32_t n_tokens, bool batched) const
	{
		if (!batched)
			return scope_plan_ != nullptr && scope_capture_ != nullptr &&
			       (scope_plan_->flags & kMetalScopeCaptureMask) != 0u && n_tokens > 0u;
		const size_t n = std::min<size_t>(
			n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
		for (size_t i = 0u; i < n; i++) {
			if (scope_batch_plans_[i] && scope_batch_captures_[i] &&
			    (scope_batch_plans_[i]->flags & kMetalScopeCaptureMask) != 0u)
				return true;
		}
		return false;
	}

	bool scope_wants_flag(uint32_t n_tokens, bool batched, uint32_t flag) const
	{
		if (!batched)
			return scope_plan_ && scope_capture_ && (scope_plan_->flags & flag) != 0u;
		const size_t n = std::min<size_t>(
			n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
		for (size_t i = 0u; i < n; i++) {
			if (scope_batch_plans_[i] && scope_batch_captures_[i] &&
			    (scope_batch_plans_[i]->flags & flag) != 0u)
				return true;
		}
		return false;
	}

	bool scope_wants_writes(uint32_t n_tokens, bool batched) const
	{
		return scope_wants_flag(n_tokens, batched, scope::kScopeCaptureWrites);
	}

	bool scope_wants_lens(uint32_t n_tokens, bool batched) const
	{
		return scope_wants_flag(n_tokens, batched, scope::kScopeCaptureLens);
	}

	bool scope_wants_routing(uint32_t n_tokens, bool batched) const
	{
		if (!cfg_.is_moe() || cfg_.n_experts_used == 0u)
			return false;
		return scope_wants_flag(n_tokens, batched, scope::kScopeCaptureRouting);
	}

	bool scope_disable_lookup_slot() const
	{
		return scope_plan_ != nullptr && scope_plan_->disable_lookup;
	}

	bool scope_disable_lookup_item(uint32_t item_idx) const
	{
		return item_idx < scope_batch_plans_.size() &&
		       scope_batch_plans_[item_idx] != nullptr &&
		       scope_batch_plans_[item_idx]->disable_lookup;
	}

	bool scope_ple_all_disabled(const SlotBatchSpec &spec) const
	{
		if (!spec.is_batched())
			return scope_disable_lookup_slot();
		for (uint32_t i = 0u; i < spec.n_tokens; i++) {
			if (!scope_disable_lookup_item(i))
				return false;
		}
		return true;
	}

	struct PackedSteerOp {
		size_t   byte_offset = 0u;
		uint32_t n_remove    = 0u;
		uint32_t has_add     = 0u;
	};
	using PackedSteerMap = std::unordered_map<const scope::SteerOp *, PackedSteerOp>;

	int ensure_steer_staging_buf(size_t needed_bytes)
	{
		int rc = sync();
		if (rc != 0)
			return rc;
		if (needed_bytes <= steer_staging_cap_ && steer_staging_buf_ != nil)
			return 0;
		const size_t new_cap = std::max<size_t>(needed_bytes, std::max<size_t>(4096u, steer_staging_cap_ * 2u));
		@autoreleasepool {
			release_buf(steer_staging_buf_);
			steer_staging_cap_ = 0u;
			steer_staging_buf_ = alloc_shared_buf(new_cap);
			if (steer_staging_buf_ == nil)
				return -ENOMEM;
			steer_staging_cap_ = new_cap;
		}
		return 0;
	}

	int prepare_steer_staging(uint32_t layer_start,
				  uint32_t layer_end,
				  const SlotBatchSpec &spec,
				  PackedSteerMap &out_map)
	{
		out_map.clear();
		if (spec.n_tokens == 0u || layer_start >= layer_end || cfg_.d_model == 0u)
			return 0;
		const uint32_t d = cfg_.d_model;
		size_t total_bytes = 0u;
		std::vector<std::pair<const scope::SteerOp *, PackedSteerOp>> ordered;

		auto consider_plan = [&](const scope::ScopePlan *plan, int64_t pos_lo, int64_t pos_hi) {
			if (!plan || plan->steer_ops.empty())
				return;
			for (const auto &op : plan->steer_ops) {
				if (op.layer < layer_start || op.layer >= layer_end)
					continue;
				if (op.only_at_pos >= 0 && (op.only_at_pos < pos_lo || op.only_at_pos > pos_hi))
					continue;
				if (out_map.find(&op) != out_map.end())
					continue;
				uint32_t n_rem = 0u;
				for (const auto &u : op.remove_basis) {
					if (u.size() == d)
						n_rem++;
				}
				const uint32_t has_add = (op.add_vec.size() == d) ? 1u : 0u;
				if (n_rem == 0u && has_add == 0u)
					continue;
				const size_t vec_floats = (static_cast<size_t>(n_rem) + has_add) * d;
				const size_t op_bytes   = (vec_floats * sizeof(float) + 15u) & ~size_t(15u);
				PackedSteerOp p{total_bytes, n_rem, has_add};
				total_bytes += op_bytes;
				out_map.emplace(&op, p);
				ordered.emplace_back(&op, p);
			}
		};

		if (!spec.is_batched()) {
			const int64_t lo = static_cast<int64_t>(spec.pos);
			const int64_t hi = lo + static_cast<int64_t>(spec.n_tokens) - 1;
			consider_plan(scope_plan_, lo, hi);
		} else {
			const size_t n = std::min<size_t>(spec.n_tokens, scope_batch_plans_.size());
			for (size_t i = 0u; i < n; i++) {
				const int64_t p = static_cast<int64_t>(spec.batch_positions[i]);
				consider_plan(scope_batch_plans_[i], p, p);
			}
		}

		if (ordered.empty())
			return 0;
		int rc = ensure_steer_staging_buf(total_bytes);
		if (rc != 0) {
			out_map.clear();
			return rc;
		}
		auto *dst_base = static_cast<uint8_t *>([steer_staging_buf_ contents]);
		for (const auto &kv : ordered) {
			const scope::SteerOp &op = *kv.first;
			const PackedSteerOp  &p  = kv.second;
			float *dst = reinterpret_cast<float *>(dst_base + p.byte_offset);
			for (const auto &u : op.remove_basis) {
				if (u.size() != d)
					continue;
				std::memcpy(dst, u.data(), static_cast<size_t>(d) * sizeof(float));
				dst += d;
			}
			if (p.has_add != 0u)
				std::memcpy(dst, op.add_vec.data(), static_cast<size_t>(d) * sizeof(float));
		}
		return 0;
	}

	void encode_scope_steering(id<MTLComputeCommandEncoder> enc,
				   uint32_t layer,
				   const SlotBatchSpec &spec,
				   const PackedSteerMap &packed_ops) const
	{
		if (packed_ops.empty() || spec.n_tokens == 0u || layer >= cfg_.n_layers)
			return;
		const uint32_t   d    = cfg_.d_model;
		const uint32_t   mult = std::max<uint32_t>(1u, cfg_.hc_mult);
		const NSUInteger tg   = std::min<NSUInteger>(
			256u, std::max<NSUInteger>(1u, [pso_scope_steer_ maxTotalThreadsPerThreadgroup]));

		auto apply_row = [&](uint32_t row_off, int64_t seq_pos, const scope::ScopePlan *plan) {
			if (!plan || plan->steer_ops.empty())
				return;
			for (const auto &op : plan->steer_ops) {
				if (op.layer != layer)
					continue;
				if (op.only_at_pos >= 0 && op.only_at_pos != seq_pos)
					continue;
				auto it = packed_ops.find(&op);
				if (it == packed_ops.end())
					continue;
				const PackedSteerOp &p = it->second;
				ScopeSteerParams sp{};
				sp.d_model    = d;
				sp.hc_mult    = mult;
				sp.n_remove   = p.n_remove;
				sp.has_add    = p.has_add;
				sp.row_offset = (cfg_.has_altup() && mult == 1u)
				                        ? (row_off * cfg_.residual_streams())
				                        : row_off;
				[enc setComputePipelineState:pso_scope_steer_];
				[enc setBuffer:hidden_buf_ offset:0 atIndex:0];
				[enc setBuffer:steer_staging_buf_ offset:static_cast<NSUInteger>(p.byte_offset) atIndex:1];
				[enc setBytes:&sp length:sizeof(sp) atIndex:2];
				[enc dispatchThreadgroups:MTLSizeMake(mult, 1u, 1u)
				    threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
			}
		};

		if (!spec.is_batched()) {
			for (uint32_t t = 0u; t < spec.n_tokens; t++)
				apply_row(t, static_cast<int64_t>(spec.pos) + static_cast<int64_t>(t), scope_plan_);
			return;
		}
		const size_t n = std::min<size_t>(spec.n_tokens, scope_batch_plans_.size());
		for (size_t i = 0u; i < n; i++) {
			apply_row(static_cast<uint32_t>(i),
				  static_cast<int64_t>(spec.batch_positions[i]),
				  scope_batch_plans_[i]);
		}
	}

	void scope_prepare_capture(const scope::ScopePlan &plan, scope::ScopeStepCapture &cap) const
	{
		const uint32_t L = cfg_.n_layers;
		if ((plan.flags & scope::kScopeCaptureWrites) != 0u) {
			const uint32_t wk = std::max<uint32_t>(1u, cfg_.hc_mult);
			cap.write_k = wk;
			if (cap.writes.size() != static_cast<size_t>(L) * wk)
				cap.writes.assign(static_cast<size_t>(L) * wk, 0.0f);
			if (cap.shares.size() != L)
				cap.shares.assign(L, 0.0f);
			if (cfg_.has_mhc()) {
				cap.read_k = cfg_.hc_mult;
				if (cap.reads.size() != static_cast<size_t>(L) * cfg_.hc_mult)
					cap.reads.assign(static_cast<size_t>(L) * cfg_.hc_mult, 0.0f);
			} else {
				cap.read_k = 0u;
				cap.reads.clear();
			}
		}
		if ((plan.flags & scope::kScopeCaptureRouting) != 0u && cfg_.is_moe() && cfg_.n_experts_used > 0u) {
			const uint32_t l_moe = cfg_.moe_layer_count(L);
			const uint32_t k     = cfg_.n_experts_used;
			cap.n_moe_layers     = l_moe;
			cap.expert_k         = k;
			const size_t tot     = static_cast<size_t>(l_moe) * k;
			if (cap.expert_ids.size() != tot)
				cap.expert_ids.assign(tot, 0u);
			if (cap.expert_shares.size() != tot)
				cap.expert_shares.assign(tot, 0u);
		}
		if ((plan.flags & scope::kScopeCaptureLens) != 0u && !plan.lens_layers.empty()) {
			const size_t n_lens = plan.lens_layers.size();
			const size_t rdim   = cfg_.residual_dim();
			if (cap.lens_hidden.size() != n_lens * rdim)
				cap.lens_hidden.assign(n_lens * rdim, 0.0f);
			if (cap.lens_captured.size() != n_lens)
				cap.lens_captured.assign(n_lens, 0u);
		}
	}

	void scope_prepare_step(uint32_t n_tokens, bool batched) const
	{
		if (!batched) {
			if (scope_plan_ && scope_capture_)
				scope_prepare_capture(*scope_plan_, *scope_capture_);
			return;
		}
		const size_t n = std::min<size_t>(
			n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
		for (size_t i = 0u; i < n; i++) {
			if (scope_batch_plans_[i] && scope_batch_captures_[i])
				scope_prepare_capture(*scope_batch_plans_[i], *scope_batch_captures_[i]);
		}
	}

	template <typename Fn>
	void for_each_scope_token(uint32_t n_tokens, bool batched, Fn &&fn) const
	{
		if (n_tokens == 0u)
			return;
		if (!batched) {
			if (scope_plan_ && scope_capture_)
				fn(n_tokens - 1u, *scope_plan_, *scope_capture_);
			return;
		}
		const size_t n = std::min<size_t>(
			n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
		for (size_t i = 0u; i < n; i++) {
			if (scope_batch_plans_[i] && scope_batch_captures_[i])
				fn(static_cast<uint32_t>(i), *scope_batch_plans_[i], *scope_batch_captures_[i]);
		}
	}

	void scope_capture_mhc_reads(uint32_t layer, uint32_t n_tokens, bool batched) const
	{
		if (!cfg_.has_mhc() || mhc_gate_buf_ == nil || layer >= cfg_.n_layers)
			return;
		const uint32_t d     = cfg_.d_model;
		const uint32_t mult  = cfg_.hc_mult;
		const float    inv_h = 1.0f / static_cast<float>(mult);
		const float   *gates = static_cast<const float *>([mhc_gate_buf_ contents]);
		for_each_scope_token(n_tokens, batched,
				     [&](uint32_t t, const scope::ScopePlan &plan, scope::ScopeStepCapture &cap) {
			if ((plan.flags & scope::kScopeCaptureWrites) == 0u || cap.read_k != mult)
				return;
			const size_t dst_off = static_cast<size_t>(layer) * mult;
			if (dst_off + mult > cap.reads.size())
				return;
			float read_sum = 0.0f;
			for (uint32_t c = 0u; c < mult; c++) {
				const float *gc = gates + (static_cast<size_t>(t) * mult + c) * d;
				float g_sum = 0.0f;
				for (uint32_t i = 0u; i < d; i++)
					g_sum += 1.0f / (1.0f + std::exp(-gc[i]));
				const float gm = g_sum / static_cast<float>(d);
				cap.reads[dst_off + c] = gm;
				read_sum += gm;
			}
			if (read_sum > 0.0f) {
				for (uint32_t c = 0u; c < mult; c++)
					cap.reads[dst_off + c] /= read_sum;
			} else {
				for (uint32_t c = 0u; c < mult; c++)
					cap.reads[dst_off + c] = inv_h;
			}
		});
	}

	void scope_capture_glm5_reads(uint32_t layer,
				      const MetalGlm5Hc &hc,
				      const float *hidden_ptr,
				      uint32_t n_tokens,
				      bool batched) const
	{
		if (!cfg_.has_mhc() || !hc.valid || !hidden_ptr || layer >= cfg_.n_layers)
			return;
		const uint32_t H = cfg_.hc_mult;
		const uint32_t D = cfg_.d_model;
		Glm5MhcParams p{};
		p.hc             = H;
		p.dim            = D;
		p.sinkhorn_iters = cfg_.glm5.sinkhorn_iters;
		p.eps            = cfg_.glm5.hc_eps;
		p.rms_eps        = cfg_.rms_eps;
		const float *fn_p   = static_cast<const float *>([hc.fn contents]);
		const float *base_p = static_cast<const float *>([hc.base contents]);
		std::vector<float> pre(H), post(H), comb(static_cast<size_t>(H) * H);
		for_each_scope_token(n_tokens, batched,
				     [&](uint32_t t, const scope::ScopePlan &plan, scope::ScopeStepCapture &cap) {
			if ((plan.flags & scope::kScopeCaptureWrites) == 0u || cap.read_k != H)
				return;
			const size_t dst_off = static_cast<size_t>(layer) * H;
			if (dst_off + H > cap.reads.size())
				return;
			const float *x = hidden_ptr + static_cast<size_t>(t) * H * D;
			glm5_mhc_mix_cpu(x, fn_p, base_p, hc.scale, p, pre.data(), post.data(), comb.data());
			float sum = 0.0f;
			for (uint32_t c = 0u; c < H; c++)
				sum += std::max(0.0f, pre[c]);
			if (sum > 0.0f) {
				for (uint32_t c = 0u; c < H; c++)
					cap.reads[dst_off + c] = std::max(0.0f, pre[c]) / sum;
			} else {
				for (uint32_t c = 0u; c < H; c++)
					cap.reads[dst_off + c] = 1.0f / static_cast<float>(H);
			}
		});
	}

	void scope_record_routing(uint32_t layer,
				  const int32_t *exp_ids,
				  const float *exp_weights,
				  uint32_t n_tokens,
				  bool batched) const
	{
		const uint32_t moe_idx = cfg_.moe_layer_index(layer);
		if (moe_idx == 0xFFFFFFFFu)
			return;
		const uint32_t top_k   = cfg_.n_experts_used;
		for_each_scope_token(n_tokens, batched,
				     [&](uint32_t t, const scope::ScopePlan &plan, scope::ScopeStepCapture &cap) {
			if ((plan.flags & scope::kScopeCaptureRouting) == 0u ||
			    moe_idx >= cap.n_moe_layers || cap.expert_k != top_k)
				return;
			const size_t src_off = static_cast<size_t>(t) * top_k;
			const size_t dst_off = static_cast<size_t>(moe_idx) * top_k;
			if (dst_off + top_k > cap.expert_ids.size() || dst_off + top_k > cap.expert_shares.size())
				return;
			double sum_w = 0.0;
			for (uint32_t k = 0u; k < top_k; k++) {
				const float w = exp_weights[src_off + k];
				if (std::isfinite(w) && w > 0.0f)
					sum_w += static_cast<double>(w);
			}
			for (uint32_t k = 0u; k < top_k; k++) {
				const int32_t eid = exp_ids[src_off + k];
				cap.expert_ids[dst_off + k] = (eid >= 0 && eid <= 0xFFFF) ? static_cast<uint16_t>(eid) : 0u;
				const float w = exp_weights[src_off + k];
				if (sum_w > 0.0 && std::isfinite(w) && w > 0.0f) {
					const long q = std::lround((static_cast<double>(w) / sum_w) * 255.0);
					cap.expert_shares[dst_off + k] = static_cast<uint8_t>(std::clamp<long>(q, 0L, 255L));
				} else {
					cap.expert_shares[dst_off + k] = 0u;
				}
			}
		});
	}

	void scope_record_writes_and_lens(uint32_t layer,
					  const std::vector<float> &h_before,
					  const float *h_after_all,
					  uint32_t n_tokens,
					  bool batched) const
	{
		if (layer >= cfg_.n_layers || !h_after_all)
			return;
		const uint32_t d       = cfg_.d_model;
		const uint32_t mult    = std::max<uint32_t>(1u, cfg_.hc_mult);
		const uint32_t res_dim = cfg_.residual_dim();
		for_each_scope_token(n_tokens, batched,
				     [&](uint32_t t, const scope::ScopePlan &plan, scope::ScopeStepCapture &cap) {
			const float *after = h_after_all + static_cast<size_t>(t) * res_dim;
			if ((plan.flags & scope::kScopeCaptureWrites) != 0u &&
			    h_before.size() >= static_cast<size_t>(t + 1u) * res_dim &&
			    cap.write_k == mult &&
			    static_cast<size_t>(layer + 1u) * mult <= cap.writes.size() &&
			    layer < cap.shares.size()) {
				const float *before = h_before.data() + static_cast<size_t>(t) * res_dim;
				double total_delta_sq = 0.0;
				double total_base_sq  = 0.0;
				for (uint32_t s = 0u; s < mult; s++) {
					double s_delta_sq = 0.0;
					const size_t s_off = static_cast<size_t>(s) * d;
					for (uint32_t i = 0u; i < d; i++) {
						const double b = static_cast<double>(before[s_off + i]);
						const double diff = static_cast<double>(after[s_off + i]) - b;
						s_delta_sq    += diff * diff;
						total_base_sq += b * b;
					}
					total_delta_sq += s_delta_sq;
					cap.writes[static_cast<size_t>(layer) * mult + s] =
						static_cast<float>(std::sqrt(s_delta_sq));
				}
				if (layer == 0u) {
					cap.shares[layer] = 0.0f;
				} else {
					const double denom = std::max(std::sqrt(total_base_sq), 1e-12);
					cap.shares[layer]  = static_cast<float>(std::sqrt(total_delta_sq) / denom);
				}
			}
			if ((plan.flags & scope::kScopeCaptureLens) != 0u && !plan.lens_layers.empty()) {
				auto it = std::lower_bound(plan.lens_layers.begin(), plan.lens_layers.end(), layer);
				if (it != plan.lens_layers.end() && *it == layer) {
					const size_t slot_idx = static_cast<size_t>(it - plan.lens_layers.begin());
					if (slot_idx < cap.lens_captured.size() &&
					    (slot_idx + 1u) * res_dim <= cap.lens_hidden.size()) {
						std::memcpy(cap.lens_hidden.data() + slot_idx * res_dim,
							    after, static_cast<size_t>(res_dim) * sizeof(float));
						cap.lens_captured[slot_idx] = 1u;
					}
				}
			}
		});
	}

	/* ------------------------------------------------------------------ */
	/* Member fields                                                      */
	/* ------------------------------------------------------------------ */

	macrdna_metal_ctx_t               *mctx_         = nullptr;
	bool                              owns_mctx_    = false;
	std::string                       device_name_;
	uint64_t                          recommended_working_set_bytes_ = 0u;
	uint64_t                          max_buffer_length_             = 0u;
	const ModelStore                 *active_store_ = nullptr;
	std::vector<uint8_t>              upload_scratch_;
	std::vector<std::vector<uint8_t>> plane_scratch_;

	id<MTLDevice>                     device_        = nil;
	id<MTLCommandQueue>               queue_         = nil;
	id<MTLLibrary>                    library_       = nil;
	id<MTLLibrary>                    metal4_library_ = nil;
	std::string                       metal4_status_;
	std::vector<id<MTLCommandBuffer>> pending_cbs_;
	mutable bool                      pending_error_ = false;
	id<MTLBuffer>                     dummy_buf_     = nil;

	/* Quantization operator registry (GGML 1-plane + MLX Affine 3-plane) */
	MetalQuantRegistry                quant_reg_;

	/*
	 * Requested matmul path (Auto resolves through active_matmul_path()). A freshly created
	 * backend stays on the scalar kernels so direct users and unit tests keep their legacy
	 * numerics; DualGpuEngine and the kernel gate opt in through set_matmul_path().
	 */
	MatmulPath                        matmul_path_   = MatmulPath::Scalar;

	/* Format-agnostic core compute pipelines */
	id<MTLComputePipelineState> pso_rmsnorm_          = nil;
	id<MTLComputePipelineState> pso_rmsnorm_unit_ = nil;
	id<MTLComputePipelineState> pso_split_q_          = nil;
	id<MTLComputePipelineState> pso_split_qkv_ = nil;
	id<MTLComputePipelineState> pso_rope_             = nil;
	id<MTLComputePipelineState> pso_rope_mrope_       = nil;
	id<MTLComputePipelineState> pso_q_attn_temp_ = nil;
	id<MTLComputePipelineState> pso_inject_rows_      = nil;
	id<MTLComputePipelineState> pso_add_rows_         = nil;
	id<MTLComputePipelineState> pso_kv_write_         = nil;
	id<MTLComputePipelineState> pso_gqa_attn_         = nil;
	id<MTLComputePipelineState> pso_swiglu_           = nil;
	id<MTLComputePipelineState> pso_geglu_mul_ = nil;
	id<MTLComputePipelineState> pso_altup_extract_ = nil;
	id<MTLComputePipelineState> pso_altup_mag_norm_ = nil;
	id<MTLComputePipelineState> pso_altup_predict_ = nil;
	id<MTLComputePipelineState> pso_altup_correct_ = nil;
	id<MTLComputePipelineState> pso_altup_ple_add_ = nil;
	id<MTLComputePipelineState> pso_laurel_combine_ = nil;
	id<MTLComputePipelineState> pso_gaussian_geglu_ = nil;
	id<MTLComputePipelineState> pso_vec_scale_ = nil;
	id<MTLComputePipelineState> pso_logit_softcap_ = nil;
	id<MTLComputePipelineState> pso_add_res_          = nil;
	id<MTLComputePipelineState> pso_zero_f32_         = nil;
	id<MTLComputePipelineState> pso_copy_f32_ = nil;
	id<MTLComputePipelineState> pso_concat_2d_        = nil;
	id<MTLComputePipelineState> pso_conv1d_           = nil;
	id<MTLComputePipelineState> pso_deltanet_         = nil;
	id<MTLComputePipelineState> pso_pack_f16_         = nil;
	id<MTLComputePipelineState> pso_unpack_f16_       = nil;
	id<MTLComputePipelineState> pso_add_f16_          = nil;
	id<MTLComputePipelineState> pso_moe_router_       = nil;
	id<MTLComputePipelineState> pso_shexp_gate_add_   = nil;
	id<MTLComputePipelineState> pso_moe_group_ = nil;
	id<MTLComputePipelineState> pso_moe_gather_ = nil;
	id<MTLComputePipelineState> pso_moe_ungroup_ = nil;
	id<MTLComputePipelineState> pso_moe_ungroup_bias_ = nil;
	id<MTLComputePipelineState> pso_moe_repeat_x_ = nil;
	id<MTLComputePipelineState> pso_moe_scatter_weights_ = nil;
	id<MTLComputePipelineState> pso_moe_set_gu_indirect_ = nil;
	id<MTLComputePipelineState> pso_moe_gptoss_swiglu_dec_ = nil;
	id<MTLComputePipelineState> pso_moe_gptoss_swiglu_grp_ = nil;
	id<MTLComputePipelineState> pso_moe_add_down_bias_ = nil;

	id<MTLComputePipelineState> pso_mhc_broadcast_      = nil;
	id<MTLComputePipelineState> pso_mhc_rmsnorm_        = nil;
	id<MTLComputePipelineState> pso_mhc_split_silu_     = nil;
	id<MTLComputePipelineState> pso_mhc_mix_gated_      = nil;
	id<MTLComputePipelineState> pso_mhc_combine_        = nil;
	id<MTLComputePipelineState> pso_mhc_mean_collapse_  = nil;

	id<MTLComputePipelineState> pso_qsa_write_raw_    = nil;
	id<MTLComputePipelineState> pso_qsa_pool_         = nil;
	id<MTLComputePipelineState> pso_qsa_select_       = nil;
	id<MTLComputePipelineState> pso_gqa_attn_sparse_        = nil;
	id<MTLComputePipelineState> pso_gqa_attn_sparse_splitk_ = nil;

	id<MTLComputePipelineState> pso_ple_gate_value_   = nil;
	id<MTLComputePipelineState> pso_ple_conv1d_       = nil;
	id<MTLComputePipelineState> pso_ple_add_res_      = nil;

	id<MTLComputePipelineState> pso_scope_steer_      = nil;
	id<MTLComputePipelineState> pso_layernorm_ = nil;
	id<MTLComputePipelineState> pso_layernorm_heads_2d_ = nil;
	id<MTLComputePipelineState> pso_gelu_ = nil;
	id<MTLComputePipelineState> pso_geglu_ = nil;
	id<MTLComputePipelineState> pso_pos_type_embed_ = nil;
	id<MTLComputePipelineState> pso_bidir_attn_ = nil;
	id<MTLComputePipelineState> pso_e3_capture_tap_ = nil;
	id<MTLComputePipelineState> pso_e3_head_norm_rope_ = nil;
	id<MTLComputePipelineState> pso_e3_concat_norm_ = nil;
	id<MTLComputePipelineState> pso_e3_kv_append_ = nil;
	id<MTLComputePipelineState> pso_e3_causal_gqa_ = nil;
	id<MTLComputePipelineState> pso_e3_argmax_d2t_ = nil;
	id<MTLComputePipelineState> pso_rope_batched_     = nil;
	id<MTLComputePipelineState> pso_conv1d_batched_   = nil;
	id<MTLComputePipelineState> pso_deltanet_batched_ = nil;

	id<MTLComputePipelineState> pso_kv_write_paged_     = nil;
	id<MTLComputePipelineState> pso_gqa_paged_          = nil;
	id<MTLComputePipelineState> pso_gqa_paged_splitk_   = nil;
	id<MTLComputePipelineState> pso_gqa_splitk_reduce_  = nil;

	/* Stage 1B tiled paged FlashAttention + Chunked WY DeltaNet prefill pipelines */
	id<MTLComputePipelineState> pso_gqa_paged_flash_d64_  = nil;
	id<MTLComputePipelineState> pso_gqa_paged_flash_d128_ = nil;
	id<MTLComputePipelineState> pso_gqa_paged_flash_d256_ = nil;
	/* Metal 4 MPP companion FlashAttention pipelines (single-pass + 2-pass Split-K) */
	id<MTLComputePipelineState> pso_gqa_paged_flash_mpp_d64_ = nil;
	id<MTLComputePipelineState> pso_gqa_paged_flash_mpp_d128_ = nil;
	id<MTLComputePipelineState> pso_gqa_paged_flash_mpp_d256_ = nil;
	id<MTLComputePipelineState> pso_gqa_paged_flash_mpp_br64_d64_ = nil;
	id<MTLComputePipelineState> pso_gqa_paged_flash_mpp_br64_d128_ = nil;
	id<MTLComputePipelineState> pso_gqa_paged_flash_mpp_splitk_d64_ = nil;
	id<MTLComputePipelineState> pso_gqa_paged_flash_mpp_splitk_d128_ = nil;
	id<MTLComputePipelineState> pso_gqa_paged_flash_mpp_splitk_d256_ = nil;
	bool has_metal4_flash_attn_ = false;
	id<MTLComputePipelineState> pso_dn_chunk_wy_prep_        = nil;
	id<MTLComputePipelineState> pso_dn_chunk_state_out_k64_  = nil;
	id<MTLComputePipelineState> pso_dn_chunk_state_out_k128_ = nil;
	id<MTLComputePipelineState> pso_dn_rms_norm_gate_        = nil;
	/* Mamba-2 / ShortConv hybrids, ReLU^2 and scaled residual (mamba2_ops.metal) */
	id<MTLComputePipelineState> pso_mamba2_conv_ = nil;
	id<MTLComputePipelineState> pso_mamba2_decode_f32_ = nil;
	id<MTLComputePipelineState> pso_mamba2_decode_bf16_ = nil;
	id<MTLComputePipelineState> pso_mamba2_ssd_f32_ = nil;
	id<MTLComputePipelineState> pso_mamba2_ssd_bf16_ = nil;
	id<MTLComputePipelineState> pso_mamba2_norm_ = nil;
	id<MTLComputePipelineState> pso_shortconv_ = nil;
	id<MTLComputePipelineState> pso_relu2_ = nil;
	id<MTLComputePipelineState> pso_moe_relu2_ = nil;
	id<MTLComputePipelineState> pso_add_res_scaled_ = nil;

	/* DeepSeek-family MLA pipelines (compiled by the first MLA load_model) */
	id<MTLComputePipelineState> pso_mla_rope_       = nil;
	id<MTLComputePipelineState> pso_mla_commit_     = nil;
	id<MTLComputePipelineState> pso_mla_absorb_q_   = nil;
	id<MTLComputePipelineState> pso_mla_absorb_o_   = nil;
	id<MTLComputePipelineState> pso_mla_decode_p1_  = nil;
	id<MTLComputePipelineState> pso_mla_decode_p2_  = nil;
	id<MTLComputePipelineState> pso_mla_decompress_ = nil;
	id<MTLComputePipelineState> pso_mla_flash_      = nil;
	id<MTLComputePipelineState> pso_mla_router_     = nil;
	id<MTLComputePipelineState> pso_swiglu_limit_   = nil;
	id<MTLComputePipelineState> pso_mla_moe_limit_  = nil;

	/* GLM-5.3 pipelines (compiled by the first Glm5Next load_model) */
	id<MTLComputePipelineState> pso_glm5_mhc_pre_      = nil;
	id<MTLComputePipelineState> pso_glm5_mhc_post_     = nil;
	id<MTLComputePipelineState> pso_kda_gate_          = nil;
	id<MTLComputePipelineState> pso_kda_conv_          = nil;
	id<MTLComputePipelineState> pso_kda_conv_batched_  = nil;
	id<MTLComputePipelineState> pso_kda_l2norm_        = nil;
	id<MTLComputePipelineState> pso_kda_out_gate_      = nil;
	id<MTLComputePipelineState> pso_kda_step_          = nil;
	id<MTLComputePipelineState> pso_kda_chunk_prep_    = nil;
	id<MTLComputePipelineState> pso_kda_chunk_out_     = nil;
	id<MTLComputePipelineState> pso_dsa_idx_prep_      = nil;
	id<MTLComputePipelineState> pso_dsa_pool_          = nil;
	id<MTLComputePipelineState> pso_dsa_select_        = nil;
	id<MTLComputePipelineState> pso_dsa_sparse_p1_     = nil;
	id<MTLComputePipelineState> pso_lora_proj_a_ = nil;
	id<MTLComputePipelineState> pso_lora_proj_b_ = nil;
	id<MTLComputePipelineState> pso_head_screen_4b_          = nil;
	id<MTLComputePipelineState> pso_head_screen_mark_topk_   = nil;
	id<MTLComputePipelineState> pso_head_screen_refine_2b_   = nil;
	id<MTLComputePipelineState> pso_head_screen_gather_topk_ = nil;
	id<MTLComputePipelineState> pso_head_screen_draft_2b_    = nil;
	id<MTLComputePipelineState> pso_d2_capture_tap_ = nil;
	id<MTLComputePipelineState> pso_d2_head_norm_rope_ = nil;
	id<MTLComputePipelineState> pso_d2_ring_store_ = nil;
	id<MTLComputePipelineState> pso_d2_causal_conv_ = nil;
	id<MTLComputePipelineState> pso_d2_attn_ = nil;
	id<MTLComputePipelineState> pso_d2_topk_ = nil;
	id<MTLComputePipelineState> pso_d2_greedy_ = nil;

	static constexpr uint32_t kDflash2MaxKeys = 8208u;
	static constexpr uint32_t kDflash2MaxBlock = 16u;
	static constexpr uint32_t kDflash2MaxTopK = 32u;
	static constexpr uint32_t kDflash2MaxHeadDim = 256u;
	static constexpr uint32_t kDflash2IngestChunk = 128u;

	MetalDflash2 d2_;
	std::vector<uint32_t> d2_tap_layers_;
	id<MTLBuffer> d2_stage_buf_ = nil;
	size_t d2_stage_cap_bytes_ = 0u;
	uint32_t d2_stage_rows_ = 0u;
	uint32_t d2_stage_pos_ = 0u;
	uint64_t d2_ring_lo_ = 0u;
	uint64_t d2_next_pos_ = 0u;

	/* Stage 2b.4 paged KV pool & Split-K FlashDecoding state */
	static constexpr uint32_t kMaxSplitK     = 32u;
	static constexpr uint32_t kSplitKMinSeq  = 512u;
	static constexpr uint32_t kMetalTargetWg = 160u;

	/* DeepSeek MLA: absorbed-attention items per chunk, decompressed K / V scratch ceiling */
	static constexpr uint32_t kMlaAbsorbChunk    = 32u;
	static constexpr size_t   kMlaKvbBudgetBytes = size_t{1} << 30;

	/* GLM-5.3 KDA: single-sequence calls of >= kKdaChunkMinTokens tokens take the chunked WY form, in windows of kKdaChunkWindow */
	static constexpr uint32_t kKdaChunkMinTokens = 8u;
	static constexpr uint32_t kKdaChunkWindow    = 512u;
	static_assert(kKdaChunkWindow % kKdaChunkSize == 0u, "a chunk window holds whole WY chunks");
	static_assert(kKdaChunkSize == 32u, "the kda_chunk_wy kernels process 32-token chunks (one token per simdgroup lane)");

	BackendStateCoordinator state_coord_;
	id<MTLBuffer> block_table_buf_  = nil;

	/* Generalized RoPE inv_freq tables [rotary_dim / 2] (global, optional SWA-local, QSA indexer) */
	id<MTLBuffer> rope_inv_freq_buf_ = nil;
	id<MTLBuffer> rope_inv_freq_local_buf_ = nil;
	id<MTLBuffer> qsa_rope_inv_freq_buf_ = nil;
	float         rope_mscale_           = 1.0f;

	/* Multimodal text-decoder state: 3D MRoPE axis LUT, per-slot decode offsets, per-chunk transients */
	struct PendingDeepStack {
		id<MTLBuffer> rows   = nil;
		id<MTLBuffer> emb    = nil;
		uint32_t      n_rows = 0u;
	};
	id<MTLBuffer>                                   mrope_axis_lut_buf_   = nil;
	std::vector<int32_t>                            slot_mrope_delta_;
	id<MTLBuffer>                                   pending_mrope_buf_    = nil;
	uint32_t                                        pending_mrope_tokens_ = 0u;
	id<MTLBuffer> pending_bidir_buf_ = nil;
	uint32_t pending_bidir_tokens_ = 0u;
	std::unordered_map<uint32_t, PendingDeepStack>  pending_deepstack_;
	id<MTLBuffer> splitk_o_buf_     = nil;
	id<MTLBuffer> splitk_ml_buf_    = nil;
	uint32_t      splitk_cap_items_ = 0u;
	id<MTLBuffer> flash_splitk_o_buf_ = nil;
	id<MTLBuffer> flash_splitk_ml_buf_ = nil;
	uint32_t flash_splitk_cap_item_splits_ = 0u;
	uint32_t flash_splitk_head_dim_ = 0u;

	/* Model metadata, slice & feature flags */
	ModelConfig cfg_;
	uint32_t    layer_start_           = 0u;
	uint32_t    layer_end_             = 0u;
	uint32_t    exp_start_             = 0u;
	uint32_t    exp_end_               = 0u;
	uint32_t    max_seq_len_           = 0u;
	uint32_t    max_slots_             = 0u;
	uint32_t    max_hc_low_rank_       = 0u;
	uint32_t    min_qsa_kpool_         = 0u;
	uint32_t    max_d_ff_              = 0u;
	uint32_t    max_d_ff_shared_       = 0u;
	bool        experts_only_          = false;
	bool        has_embed_             = false;
	bool        has_head_              = false;
	bool        has_any_full_          = false;
	bool        has_any_linear_        = false;
	bool has_any_mamba2_ = false;
	bool has_any_shortconv_ = false;
	bool        has_any_gate_          = false;
	bool        has_any_moe_           = false;
	bool has_any_moe_gu_bias_ = false;
	bool has_any_moe_non_gated_ = false;
	bool        has_any_shexp_         = false;
	bool        has_any_qsa_           = false;
	bool        has_any_ple_           = false;
	bool        has_any_mla_           = false;
	bool        has_any_kda_           = false;
	bool        has_any_dsa_           = false;
	bool        rec_history_enabled_   = false;
	uint32_t    rec_history_max_slots_ = 0u;
	uint32_t    hist_alloc_slots_      = 0u;
	uint32_t    h_nextn_first_t_       = 0u;
	uint32_t    h_nextn_tokens_        = 0u;
	uint32_t    last_hidden_tokens_    = 0u;
	uint32_t    mtp_h_tokens_          = 0u;
	size_t      mtp_h_cap_             = 0u;

	/* Lazy host-mmap PLE table view (single or sharded, pre-validated, NEVER uploaded to Metal) */
	PleShardedTable                                ple_table_;
	std::vector<std::vector<std::vector<uint8_t>>> ple_table_shard_scratch_;
	float                                          ple_table_scale_ = 1.0f;
	std::vector<std::vector<int32_t>> ple_token_history_slots_;

	/* Gemma 4 stateless host-mmap token PLE state & projections */
	bool has_gemma4_ple_ = false;
	TensorView gemma4_ple_tok_view_{};
	WeightBundle gemma4_ple_tok_bundle_{};
	WeightBundle gemma4_ple_emb_bundle_{};
	std::vector<std::vector<uint8_t>> gemma4_ple_tok_scratch_;
	std::vector<std::vector<uint8_t>> gemma4_ple_emb_scratch_;
	uint32_t gemma4_ple_tok_ndims_ = 0u;
	std::vector<MetalWeight> gemma4_ple_model_proj_layers_;
	id<MTLBuffer> gemma4_ple_proj_norm_w_ = nil;

	/* Gemma 3n AltUp global projections: [p - 1] matrices of [d_model, d_model] each */
	std::vector<MetalWeight> altup_proj_;
	std::vector<MetalWeight> altup_unembd_proj_;
	uint32_t gemma4_ple_cur_tokens_ = 0u;

	/* Weights & state */
	MetalWeight                    token_embd_;
	MetalWeight                    lm_head_;
	id<MTLBuffer>                  output_norm_w_ = nil;
	id<MTLBuffer> output_norm_b_ = nil;
	id<MTLBuffer> position_embd_buf_ = nil;
	id<MTLBuffer> token_type_embd_buf_ = nil;
	id<MTLBuffer> token_embd_norm_w_ = nil;
	id<MTLBuffer> token_embd_norm_b_ = nil;
	uint64_t position_embd_rows_ = 0u;
	uint64_t token_type_rows_ = 0u;
	bool any_fused_qkv_ = false;
	bool any_fused_gate_up_ = false;
	MetalMhcWeights                hc_head_;
	std::vector<MetalLayerWeights> layers_;
	std::vector<MetalLayerState>   states_;
	MetalMtpWeights                mtp_;
	MetalLayerState                mtp_state_;

	/* Dynamic scratch buffers */
	uint32_t      scratch_tokens_      = 0u;
	size_t        logits_cap_          = 0u;
	size_t        qsa_scores_max_blk_  = 0u;
	size_t        qsa_sel_max_blk_     = 0u;
	id<MTLBuffer> token_ids_buf_       = nil;
	id<MTLBuffer> token_type_ids_buf_ = nil;
	id<MTLBuffer> hidden_buf_          = nil;
	id<MTLBuffer> x_norm_buf_          = nil;
	id<MTLBuffer> proj_buf_            = nil;
	id<MTLBuffer> fused_qkv_buf_ = nil;
	id<MTLBuffer> q_raw_buf_           = nil;
	id<MTLBuffer> q_buf_               = nil;
	id<MTLBuffer> gate_buf_            = nil;
	id<MTLBuffer> k_buf_               = nil;
	id<MTLBuffer> v_buf_               = nil;
	id<MTLBuffer> attn_out_buf_        = nil;
	id<MTLBuffer> lin_qkv_buf_         = nil;
	id<MTLBuffer> lin_qkv_conv_buf_    = nil;
	id<MTLBuffer> lin_z_buf_           = nil;
	id<MTLBuffer> lin_a_buf_           = nil;
	id<MTLBuffer> lin_b_buf_           = nil;
	id<MTLBuffer> lin_y_buf_           = nil;
	/* Mamba-2 / ShortConv scratch: fused projection rows, convolved [x | B | C] rows, mixer output rows */
	id<MTLBuffer> mamba_proj_buf_ = nil;
	id<MTLBuffer> mamba_xbc_buf_ = nil;
	id<MTLBuffer> mamba_y_buf_ = nil;
	/* Nemotron-H latent MoE: [n_tokens, latent] expert input and accumulated expert output */
	id<MTLBuffer> moe_lat_in_buf_ = nil;
	id<MTLBuffer> moe_lat_out_buf_ = nil;
	/* Chunked WY DeltaNet prefill scratch, head-major [v_heads, cap, ...] (prefill_kernels.h) */
	id<MTLBuffer> dn_q_norm_buf_       = nil;
	id<MTLBuffer> dn_k_norm_buf_       = nil;
	id<MTLBuffer> dn_w_buf_            = nil;
	id<MTLBuffer> dn_u_buf_            = nil;
	id<MTLBuffer> dn_g_cum_buf_        = nil;
	id<MTLBuffer> dn_y_raw_buf_        = nil;
	id<MTLBuffer> ffn_gate_buf_        = nil;
	id<MTLBuffer> ffn_up_buf_          = nil;
	id<MTLBuffer> fused_gate_up_buf_ = nil;
	id<MTLBuffer> moe_logits_buf_      = nil;
	id<MTLBuffer> moe_exp_ids_buf_     = nil;
	id<MTLBuffer> moe_exp_weights_buf_ = nil;

	/* MoE expert slot cache (ExpertSlice::cache_slots): per-layer LRU state and host-side scratch. */
	MoeExpertCache moe_cache_;
	const ModelStore *cached_store_ = nullptr;
	uint32_t moe_cache_slots_req_ = 0u;
	uint64_t moe_cache_vram_bytes_ = 0u;
	MoeWavePlan moe_wave_plan_;
	std::vector<int32_t> moe_host_ids_;
	std::vector<float> moe_host_weights_;
	std::vector<std::vector<uint8_t>> moe_slice_scratch_;
	std::vector<uint8_t> moe_bias_scratch_;
	std::vector<float> moe_cpu_act_scratch_;
	id<MTLBuffer> moe_wave_tmp_buf_ = nil;
	uint32_t moe_wave_tmp_cap_ = 0u;
	id<MTLBuffer> moe_act_buf_         = nil;

	/* Token-grouped MoE prefill scratch (moe_group_tokens -> grouped GEMMs -> ungroup) */
	uint32_t      moe_group_experts_cap_  = 0u; /* max local experts the buffers below cover */
	id<MTLBuffer> moe_expert_offsets_buf_ = nil; /* uint32 [n_local + 1] */
	id<MTLBuffer> moe_tile_offsets_buf_   = nil; /* uint32 [n_local + 1] */
	id<MTLBuffer> moe_sorted_idx_buf_     = nil; /* uint32 [n_tokens * top_k] */
	id<MTLBuffer> moe_tok_slot_buf_       = nil; /* uint32 [n_tokens * top_k] */
	id<MTLBuffer> moe_tile_map_buf_       = nil; /* MetalMoeTileDesc [max tiles at BM = 32] */
	id<MTLBuffer> moe_indirect_buf_       = nil; /* MetalMoeIndirectArgs (gate_up + down records) */
	id<MTLBuffer> moe_indirect_gu_buf_ =
		nil; /* MetalMoeIndirectArgs (custom gate/up linear dispatch) */
	id<MTLBuffer> moe_sorted_x_buf_       = nil; /* float [n_tokens * top_k, d_model]; reused as sorted_out */
	id<MTLBuffer> moe_sorted_weights_buf_ = nil; /* float [n_tokens * top_k] */
	id<MTLBuffer> moe_raw_gu_buf_ = nil;         /* float [n_tokens * top_k, 2 * d_ff_exp] */
	id<MTLBuffer> moe_ones_buf_ = nil;           /* float [n_tokens * top_k] of 1.0f */
	id<MTLBuffer> shexp_gate_buf_      = nil;
	id<MTLBuffer> shexp_up_buf_        = nil;
	id<MTLBuffer> shexp_out_buf_       = nil;
	id<MTLBuffer> mhc_xn_buf_          = nil;
	id<MTLBuffer> mhc_di_buf_          = nil;
	id<MTLBuffer> mhc_lo_buf_          = nil;
	id<MTLBuffer> mhc_inject_buf_      = nil;
	id<MTLBuffer> mhc_gate_buf_        = nil;
	id<MTLBuffer> qsa_q_buf_           = nil;
	id<MTLBuffer> qsa_k_buf_           = nil;
	id<MTLBuffer> qsa_scores_buf_      = nil;
	id<MTLBuffer> qsa_sel_blocks_buf_  = nil;
	id<MTLBuffer> qsa_sel_counts_buf_  = nil;
	id<MTLBuffer> ple_emb_buf_         = nil;
	id<MTLBuffer> ple_key_buf_         = nil;
	id<MTLBuffer> ple_val_buf_         = nil;
	id<MTLBuffer> ple_gated_buf_       = nil;
	id<MTLBuffer> ple_conv_out_buf_    = nil;
	id<MTLBuffer> gemma4_ple_inp_buf_ = nil;
	id<MTLBuffer> gemma4_ple_cur_buf_ = nil;
	id<MTLBuffer> gemma4_ple_gate_buf_ = nil;
	id<MTLBuffer> altup_pred_buf_ = nil; /* [T, p * d] AltUp predictions */
	id<MTLBuffer> altup_active_buf_ =
		nil; /* [T, d] active prediction / router input / first_pred / collapse accumulator */
	id<MTLBuffer> altup_routed_buf_ = nil; /* [T, p] pre-tanh router logits */
	id<MTLBuffer> laurel_mid_buf_ = nil;   /* [T, laurel_rank] */
	id<MTLBuffer> laurel_out_buf_ =
		nil; /* [T, d] Laurel branch, then attn_laurel, then activated */
	id<MTLBuffer> ffn_parallel_buf_ = nil;
	id<MTLBuffer> par_norm_buf_ = nil;
	id<MTLBuffer> mtp_h_buf_           = nil;
	id<MTLBuffer> mtp_e_buf_           = nil;
	id<MTLBuffer> mtp_h_norm_buf_      = nil;
	id<MTLBuffer> mtp_eh_buf_          = nil;
	id<MTLBuffer> mtp_hidden_buf_      = nil;

	/* DeepSeek MLA scratch: q_a, kv_a output, commit staging, absorbed q / o_lat chunks, decompressed K / V */
	id<MTLBuffer> mla_q_a_buf_         = nil;
	id<MTLBuffer> mla_kv_raw_buf_      = nil;
	id<MTLBuffer> mla_stage_buf_       = nil;
	id<MTLBuffer> mla_qabs_buf_        = nil;
	id<MTLBuffer> mla_olat_buf_        = nil;
	id<MTLBuffer> mla_kvb_buf_         = nil;
	size_t        mla_kvb_cap_bytes_   = 0u;
	uint32_t      mla_absorb_cap_      = 0u;
	uint32_t      mla_splitk_cap_hs_   = 0u;
	id<MTLBuffer> mla_inv_freq_buf_    = nil;

	/* GLM-5.3 scratch: mHC record, KDA projections / gates / chunk factors, DSA indexer projections / block selection */
	id<MTLBuffer> glm5_inject_buf_     = nil;
	id<MTLBuffer> kda_q_buf_           = nil;
	id<MTLBuffer> kda_k_buf_           = nil;
	id<MTLBuffer> kda_v_buf_           = nil;
	id<MTLBuffer> kda_f_buf_           = nil;
	id<MTLBuffer> kda_g_buf_           = nil;
	id<MTLBuffer> kda_y_buf_           = nil;
	id<MTLBuffer> kda_low_buf_         = nil;
	id<MTLBuffer> kda_b_buf_           = nil;
	id<MTLBuffer> kda_gc_buf_          = nil;
	id<MTLBuffer> kda_w_buf_           = nil;
	id<MTLBuffer> kda_u_buf_           = nil;
	id<MTLBuffer> kda_qt_buf_          = nil;
	id<MTLBuffer> kda_kh_buf_          = nil;
	id<MTLBuffer> kda_aq_buf_          = nil;
	id<MTLBuffer> kda_dend_buf_        = nil;
	id<MTLBuffer> dsa_k_buf_           = nil;
	id<MTLBuffer> dsa_g_buf_           = nil;
	id<MTLBuffer> dsa_q_buf_           = nil;
	id<MTLBuffer> dsa_w_buf_           = nil;
	id<MTLBuffer> dsa_scores_buf_      = nil;
	id<MTLBuffer> dsa_sel_buf_         = nil;
	id<MTLBuffer> dsa_cnt_buf_         = nil;
	size_t        dsa_scores_max_blk_  = 0u;
	bool          mla_flash_ok_        = false;
	id<MTLBuffer> logits_buf_          = nil;
	id<MTLBuffer> steer_staging_buf_   = nil;
	size_t        steer_staging_cap_   = 0u;

	/* Runtime LoRA adapters, active slot map, and reusable FP32 intermediate buffer */
	std::unordered_map<uint32_t, MetalLoraAdapter> lora_adapters_;
	std::vector<ActiveLoraBinding> active_lora_bindings_;
	std::unordered_map<LoraSlotKey, std::vector<ActiveMetalLoraEntry>, LoraSlotKeyHash>
		active_lora_by_key_;
	std::unordered_map<const MetalWeight *, LoraSlotKey> weight_slot_keys_;
	uint32_t max_active_lora_rank_ = 0u;
	id<MTLBuffer> lora_tmp_buf_ = nil;
	size_t lora_tmp_cap_bytes_ = 0u;

	/* EAGLE-3 speculative drafter state & tap staging */
	MetalEagle3 e3_;
	std::vector<uint32_t> e3_tap_layers_;
	id<MTLBuffer> e3_stage_buf_ = nil;
	size_t e3_stage_cap_bytes_ = 0u;
	uint32_t e3_stage_rows_ = 0u;
	uint32_t e3_stage_pos_ = 0u;

	/* EAGLE-3 drafter internals */
	int e3_upload_f32(const std::vector<float> &v, size_t expected_elems,
	                  id<MTLBuffer> &out_buf)
	{
		if (v.empty()) {
			out_buf = nil;
			return 0;
		}
		if (expected_elems > 0u && v.size() != expected_elems)
			return -EINVAL;
		size_t bytes = 0u;
		if (__builtin_mul_overflow(v.size(), sizeof(float), &bytes))
			return -EINVAL;
		if (max_buffer_length_ > 0u && bytes > max_buffer_length_)
			return -ENOMEM;
		id<MTLBuffer> buf = upload_raw_buf(v.data(), bytes);
		if (buf == nil)
			return -ENOMEM;
		out_buf = buf;
		return 0;
	}

	int e3_upload_f16_buf(const float *src, size_t rows, size_t cols, id<MTLBuffer> &out_buf)
	{
		if (!src || rows == 0u || cols == 0u)
			return -EINVAL;
		size_t elems = 0u, bytes = 0u;
		if (__builtin_mul_overflow(rows, cols, &elems) ||
		    __builtin_mul_overflow(elems, sizeof(uint16_t), &bytes))
			return -EINVAL;
		if (max_buffer_length_ > 0u && bytes > max_buffer_length_)
			return -ENOMEM;
		id<MTLBuffer> buf = alloc_shared_buf(bytes);
		if (buf == nil)
			return -ENOMEM;
		uint16_t *dst = static_cast<uint16_t *>([buf contents]);
		for (size_t i = 0u; i < elems; i++)
			dst[i] = f32_to_f16(src[i]);
		out_buf = buf;
		return 0;
	}

	int e3_upload_f16_matrix(const std::vector<float> &w, uint32_t K, uint32_t R,
	                         MetalWeight &out)
	{
		out.release();
		if (K == 0u || R == 0u || w.size() != static_cast<size_t>(K) * R)
			return -EINVAL;
		const uint64_t row_bytes64 = static_cast<uint64_t>(K) * sizeof(uint16_t);
		uint64_t plane_bytes64 = 0u;
		if (row_bytes64 > std::numeric_limits<uint32_t>::max() ||
		    __builtin_mul_overflow(static_cast<uint64_t>(R), row_bytes64, &plane_bytes64) ||
		    plane_bytes64 > std::numeric_limits<size_t>::max())
			return -EINVAL;
		id<MTLBuffer> buf = nil;
		int rc = e3_upload_f16_buf(w.data(), R, K, buf);
		if (rc != 0)
			return rc;
		const WeightBundle default_wb{};
		out.format = default_wb.format;
		out.type = GgmlType::F16;
		out.n_planes = 1u;
		out.plane_dtypes[0] = PlaneDtype::RawBlock;
		out.plane_layouts[0] = PlaneLayout::RowMajor;
		out.bufs[0] = buf;
		out.row_bytes[0] = static_cast<uint32_t>(row_bytes64);
		out.plane_bytes[0] = static_cast<size_t>(plane_bytes64);
		out.K = K;
		out.R = R;
		if (!quant_reg_.supports_weight(out)) {
			out.release();
			return -ENOTSUP;
		}
		return 0;
	}

	void release_eagle3(MetalEagle3 &m)
	{
		if (queue_ != nil)
			(void)sync();
		release_weight(m.fc);
		release_buf(m.fc_b);
		release_buf(m.norm_w);
		release_buf(m.d2t_dev);
		for (MetalEagle3Layer &el : m.layers) {
			release_buf(el.input_ln_w);
			release_buf(el.hidden_norm_w);
			release_buf(el.post_ln_w);
			release_weight(el.q_proj);
			release_weight(el.k_proj);
			release_weight(el.v_proj);
			release_weight(el.o_proj);
			release_buf(el.q_bias);
			release_buf(el.k_bias);
			release_buf(el.v_bias);
			release_buf(el.o_bias);
			release_buf(el.q_norm_w);
			release_buf(el.k_norm_w);
			release_weight(el.gate_proj);
			release_weight(el.up_proj);
			release_weight(el.down_proj);
			release_buf(el.k_cache);
			release_buf(el.v_cache);
		}
		m.layers.clear();
		release_weight(m.embed);
		release_weight(m.head);
		id<MTLBuffer> *scratch_ptrs[] = {
			&m.x,       &m.xn,          &m.cat_in,       &m.q,
			&m.k,       &m.v,           &m.attn,         &m.proj,
			&m.gate,    &m.up,          &m.ctx_fused,    &m.ctx_emb,
			&m.ctx_hid, &m.seed_hidden, &m.seed_bak,     &m.cur_tok,
			&m.out_tok, &m.logits_step, &m.logits_steps,
		};
		for (id<MTLBuffer> *p : scratch_ptrs)
			release_buf(*p);
		m = MetalEagle3{};
	}

	void clear_eagle3()
	{
		release_eagle3(e3_);
		release_buf(e3_stage_buf_);
		e3_stage_cap_bytes_ = 0u;
		e3_stage_rows_ = 0u;
		e3_stage_pos_ = 0u;
		e3_tap_layers_.clear();
	}

	int ensure_e3_kv_cap(uint32_t need_len)
	{
		if (need_len <= e3_.kv_cap)
			return 0;
		if (need_len > e3_.cfg.max_position_embeddings)
			return -ERANGE;
		uint32_t new_cap = std::max<uint32_t>(256u, e3_.kv_cap);
		while (new_cap < need_len) {
			if (new_cap > e3_.cfg.max_position_embeddings / 2u) {
				new_cap = e3_.cfg.max_position_embeddings;
				break;
			}
			new_cap *= 2u;
		}
		new_cap = std::min(new_cap, e3_.cfg.max_position_embeddings);
		if (new_cap < need_len)
			return -ERANGE;

		const size_t new_bytes = static_cast<size_t>(new_cap) * e3_.kv_dim * sizeof(float);
		if (max_buffer_length_ > 0u && new_bytes > max_buffer_length_)
			return -ENOMEM;
		const size_t L = e3_.layers.size();
		std::vector<id<MTLBuffer>> new_k(L, nil);
		std::vector<id<MTLBuffer>> new_v(L, nil);
		auto free_tmp = [&]() {
			for (size_t l = 0u; l < L; l++) {
				release_buf(new_k[l]);
				release_buf(new_v[l]);
			}
		};
		for (size_t l = 0u; l < L; l++) {
			new_k[l] = alloc_shared_buf(new_bytes);
			new_v[l] = alloc_shared_buf(new_bytes);
			if (new_k[l] == nil || new_v[l] == nil) {
				free_tmp();
				return -ENOMEM;
			}
		}
		if (e3_.kv_len > 0u) {
			const int src = sync();
			if (src != 0) {
				free_tmp();
				return src;
			}
			const size_t copy_bytes =
				static_cast<size_t>(e3_.kv_len) * e3_.kv_dim * sizeof(float);
			for (size_t l = 0u; l < L; l++) {
				std::memcpy([new_k[l] contents], [e3_.layers[l].k_cache contents],
				            copy_bytes);
				std::memcpy([new_v[l] contents], [e3_.layers[l].v_cache contents],
				            copy_bytes);
			}
		}
		for (size_t l = 0u; l < L; l++) {
			release_buf(e3_.layers[l].k_cache);
			release_buf(e3_.layers[l].v_cache);
			e3_.layers[l].k_cache = new_k[l];
			e3_.layers[l].v_cache = new_v[l];
		}
		e3_.kv_cap = new_cap;
		return 0;
	}

	int ensure_e3_draft_cap(uint32_t need_steps)
	{
		if (need_steps <= e3_.draft_cap)
			return 0;
		uint32_t new_cap = std::max<uint32_t>(kEagle3DefaultDraftSteps, e3_.draft_cap);
		while (new_cap < need_steps) {
			if (new_cap > std::numeric_limits<uint32_t>::max() / 2u) {
				new_cap = need_steps;
				break;
			}
			new_cap *= 2u;
		}
		const size_t tok_bytes = static_cast<size_t>(new_cap) * sizeof(int32_t);
		const size_t lg_bytes = static_cast<size_t>(new_cap) * e3_.DV * sizeof(float);
		if (max_buffer_length_ > 0u &&
		    (tok_bytes > max_buffer_length_ || lg_bytes > max_buffer_length_))
			return -ENOMEM;
		id<MTLBuffer> new_out_tok = alloc_shared_buf(tok_bytes);
		id<MTLBuffer> new_logits = alloc_shared_buf(lg_bytes);
		if (new_out_tok == nil || new_logits == nil) {
			release_buf(new_out_tok);
			release_buf(new_logits);
			return -ENOMEM;
		}
		(void)sync();
		release_buf(e3_.out_tok);
		release_buf(e3_.logits_steps);
		e3_.out_tok = new_out_tok;
		e3_.logits_steps = new_logits;
		e3_.draft_cap = new_cap;
		return 0;
	}

	int ensure_e3_stage(uint32_t rows)
	{
		const size_t need = static_cast<size_t>(rows) * e3_tap_layers_.size() *
		                    cfg_.d_model * sizeof(float);
		if (e3_stage_buf_ != nil && need <= e3_stage_cap_bytes_)
			return 0;
		if (max_buffer_length_ > 0u && need > max_buffer_length_)
			return -ENOMEM;
		int rc = sync();
		if (rc != 0)
			return rc;
		release_buf(e3_stage_buf_);
		e3_stage_cap_bytes_ = 0u;
		e3_stage_buf_ = alloc_shared_buf(need);
		if (e3_stage_buf_ == nil)
			return -ENOMEM;
		e3_stage_cap_bytes_ = need;
		return 0;
	}

	int e3_tap_layers_supported(const std::vector<uint32_t> &ids,
	                            std::string *why = nullptr) const
	{
		if (cfg_.is_glm5() || cfg_.has_altup() ||
		    (cfg_.has_mhc() && cfg_.mhc_variant != MhcVariant::Qwen4Exp)) {
			if (why)
				*why = "EAGLE-3 taps are only defined for plain trunks and the "
				       "Qwen4Exp mHC variant";
			return -ENOTSUP;
		}
		if (!cfg_.has_mhc())
			return 0;
		for (uint32_t id : ids) {
			if (id + 1u >= layer_end_ ||
			    !layers_[id + 1u - layer_start_].hc_attn.valid) {
				if (why) {
					*why = "an mHC EAGLE-3 tap L reads the hc_attn readout at "
					       "the entry of layer L + 1, "
					       "which this backend does not own for L = " +
					       std::to_string(id);
				}
				return -ENOTSUP;
			}
		}
		return 0;
	}

	int e3_tap_begin(uint32_t layer_start, uint32_t layer_end, const SlotBatchSpec &spec,
	                 bool &capture)
	{
		capture = false;
		e3_stage_rows_ = 0u;
		if (e3_tap_layers_.empty() || spec.is_batched() || spec.slot_id != 0u)
			return 0;
		const uint32_t tap_reach = cfg_.has_mhc() ? 1u : 0u;
		for (uint32_t id : e3_tap_layers_) {
			if (id < layer_start || id + tap_reach >= layer_end)
				return 0;
		}
		int rc = ensure_e3_stage(spec.n_tokens);
		if (rc != 0)
			return rc;
		e3_stage_pos_ = spec.pos;
		capture = true;
		return 0;
	}

	void encode_e3_capture_rows(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
	                            uint32_t n_tokens, uint32_t tap_layer) const
	{
		const uint32_t d = cfg_.d_model;
		const uint32_t n_taps = static_cast<uint32_t>(e3_tap_layers_.size());
		for (uint32_t k = 0u; k < n_taps; k++) {
			if (e3_tap_layers_[k] != tap_layer)
				continue;
			Eagle3CaptureTapParams p{};
			p.n_tokens = n_tokens;
			p.d_model = d;
			p.row_stride = n_taps * d;
			p.col_offset = k * d;
			[enc setComputePipelineState:pso_e3_capture_tap_];
			[enc setBuffer:src offset:0 atIndex:0];
			[enc setBuffer:e3_stage_buf_ offset:0 atIndex:1];
			[enc setBytes:&p length:sizeof(p) atIndex:2];
			dispatch_1d(enc, pso_e3_capture_tap_, n_tokens * d);
		}
	}

	void encode_e3_capture_taps(id<MTLComputeCommandEncoder> enc, uint32_t layer,
	                            uint32_t n_tokens) const
	{
		encode_e3_capture_rows(enc, hidden_buf_, n_tokens, layer);
	}

	void encode_e3_capture_mhc_taps(id<MTLComputeCommandEncoder> enc, uint32_t layer,
	                                uint32_t n_tokens) const
	{
		if (layer == 0u)
			return;
		encode_e3_capture_rows(enc, x_norm_buf_, n_tokens, layer - 1u);
	}

	void e3_encode_head_norm_rope(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
	                              id<MTLBuffer> norm_w, uint32_t n_rows, uint32_t n_heads,
	                              uint32_t pos0) const
	{
		Eagle3HeadNormRopeParams p{};
		p.n_heads = n_heads;
		p.head_dim = e3_.head_dim;
		p.eps = e3_.cfg.rms_eps;
		p.pos0 = pos0;
		p.rope_theta = e3_.cfg.rope_theta;
		p.has_norm = (norm_w != nil) ? 1u : 0u;
		p.rope_neox = e3_.cfg.rope_neox ? 1u : 0u;
		[enc setComputePipelineState:pso_e3_head_norm_rope_];
		[enc setBuffer:x offset:0 atIndex:0];
		[enc setBuffer:(norm_w != nil ? norm_w : dummy_buf_) offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake(n_heads, n_rows, 1u)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	int e3_encode_forward_steps(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> emb_buf,
	                            id<MTLBuffer> hid_buf, uint32_t n_rows, uint32_t pos_base,
	                            uint32_t kv_start, id<MTLBuffer> out_buf) const
	{
		const MetalEagle3 &m = e3_;
		const uint32_t H = m.H;
		const uint32_t I = m.I;
		const float eps = m.cfg.rms_eps;
		int rc = 0;

		if (hid_buf != m.x)
			encode_copy_f32(enc, hid_buf, m.x, n_rows * H);

		for (size_t l = 0u; rc == 0 && l < m.layers.size(); l++) {
			const MetalEagle3Layer &el = m.layers[l];
			id<MTLBuffer> attn_in = nil;
			if (l == 0u && el.attn_in_dim == 2u * H) {
				Eagle3ConcatNormParams cp{};
				cp.n_rows = n_rows;
				cp.H = H;
				cp.eps = eps;
				cp.has_input_ln_w = (el.input_ln_w != nil) ? 1u : 0u;
				cp.has_hidden_norm_w = (el.hidden_norm_w != nil) ? 1u : 0u;
				[enc setComputePipelineState:pso_e3_concat_norm_];
				[enc setBuffer:emb_buf offset:0 atIndex:0];
				[enc setBuffer:m.x offset:0 atIndex:1];
				[enc setBuffer:(el.input_ln_w != nil ? el.input_ln_w : dummy_buf_)
					 offset:0
					atIndex:2];
				[enc setBuffer:(el.hidden_norm_w != nil ? el.hidden_norm_w
				                                        : dummy_buf_)
					 offset:0
					atIndex:3];
				[enc setBuffer:m.cat_in offset:0 atIndex:4];
				[enc setBytes:&cp length:sizeof(cp) atIndex:5];
				[enc dispatchThreadgroups:MTLSizeMake(n_rows, 2u, 1u)
					threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
				attn_in = m.cat_in;
			} else {
				encode_rmsnorm(enc, m.x, 0u, el.input_ln_w, m.xn, n_rows, H, eps);
				attn_in = m.xn;
			}

			rc = quant_reg_.encode_matmul(enc, attn_in, 0u, n_rows, el.q_proj,
			                              el.q_bias, dummy_buf_, m.q, matmul_path_);
			if (rc == 0) {
				rc = quant_reg_.encode_matmul(enc, attn_in, 0u, n_rows, el.k_proj,
				                              el.k_bias, dummy_buf_, m.k,
				                              matmul_path_);
			}
			if (rc == 0) {
				rc = quant_reg_.encode_matmul(enc, attn_in, 0u, n_rows, el.v_proj,
				                              el.v_bias, dummy_buf_, m.v,
				                              matmul_path_);
			}
			if (rc != 0)
				break;

			e3_encode_head_norm_rope(enc, m.q, el.q_norm_w, n_rows, m.n_head, pos_base);
			e3_encode_head_norm_rope(enc, m.k, el.k_norm_w, n_rows, m.n_kv, pos_base);

			{
				Eagle3KvAppendParams kp{};
				kp.n_rows = n_rows;
				kp.kv_dim = m.kv_dim;
				kp.kv_start = kv_start;
				[enc setComputePipelineState:pso_e3_kv_append_];
				[enc setBuffer:m.k offset:0 atIndex:0];
				[enc setBuffer:m.v offset:0 atIndex:1];
				[enc setBuffer:el.k_cache offset:0 atIndex:2];
				[enc setBuffer:el.v_cache offset:0 atIndex:3];
				[enc setBytes:&kp length:sizeof(kp) atIndex:4];
				dispatch_1d(enc, pso_e3_kv_append_, n_rows * m.kv_dim);
			}
			{
				Eagle3CausalGqaParams gp{};
				gp.n_rows = n_rows;
				gp.n_head = m.n_head;
				gp.n_kv = m.n_kv;
				gp.head_dim = m.head_dim;
				gp.kv_start = kv_start;
				[enc setComputePipelineState:pso_e3_causal_gqa_];
				[enc setBuffer:m.q offset:0 atIndex:0];
				[enc setBuffer:el.k_cache offset:0 atIndex:1];
				[enc setBuffer:el.v_cache offset:0 atIndex:2];
				[enc setBuffer:m.attn offset:0 atIndex:3];
				[enc setBytes:&gp length:sizeof(gp) atIndex:4];
				[enc dispatchThreadgroups:MTLSizeMake(m.n_head, n_rows, 1u)
					threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
			}

			rc = quant_reg_.encode_matmul(enc, m.attn, 0u, n_rows, el.o_proj, el.o_bias,
			                              dummy_buf_, m.proj, matmul_path_);
			if (rc != 0)
				break;
			encode_add_residual(enc, m.x, m.proj, n_rows * H);
			encode_rmsnorm(enc, m.x, 0u, el.post_ln_w, m.xn, n_rows, H, eps);

			rc = quant_reg_.encode_matmul(enc, m.xn, 0u, n_rows, el.gate_proj, nil,
			                              dummy_buf_, m.gate, matmul_path_);
			if (rc == 0) {
				rc = quant_reg_.encode_matmul(enc, m.xn, 0u, n_rows, el.up_proj,
				                              nil, dummy_buf_, m.up, matmul_path_);
			}
			if (rc != 0)
				break;
			{
				ElemParams ep{n_rows * I};
				[enc setComputePipelineState:pso_swiglu_];
				[enc setBuffer:m.gate offset:0 atIndex:0];
				[enc setBuffer:m.up offset:0 atIndex:1];
				[enc setBuffer:m.gate offset:0 atIndex:2];
				[enc setBytes:&ep length:sizeof(ep) atIndex:3];
				dispatch_1d(enc, pso_swiglu_, n_rows * I);
			}
			rc = quant_reg_.encode_matmul(enc, m.gate, 0u, n_rows, el.down_proj, nil,
			                              dummy_buf_, m.proj, matmul_path_);
			if (rc != 0)
				break;
			encode_add_residual(enc, m.x, m.proj, n_rows * H);
		}

		if (rc == 0 && out_buf != nil && out_buf != m.x)
			encode_copy_f32(enc, m.x, out_buf, n_rows * H);
		return rc;
	}

	int e3_enqueue_draft_chain(int32_t anchor_token, uint32_t pos, uint32_t n_steps,
	                           bool want_logits)
	{
		MetalEagle3 &m = e3_;
		const uint32_t H = m.H;
		const uint32_t DV = m.DV;
		const float eps = m.cfg.rms_eps;
		const uint32_t saved_kv = m.kv_len;
		int rc = 0;

		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			encode_copy_f32(enc, m.seed_hidden, m.x, H);

			const MetalWeight &emb_w = m.own_embed ? m.embed : token_embd_;
			const MetalWeight &head_w = m.own_head ? m.head : lm_head_;

			for (uint32_t s = 0u; rc == 0 && s < n_steps; s++) {
				if (s == 0u) {
					rc = quant_reg_.encode_embed(enc, emb_w, &anchor_token, nil,
					                             m.ctx_emb, 1u, H);
				} else {
					rc = quant_reg_.encode_embed(enc, emb_w, nullptr, m.cur_tok,
					                             m.ctx_emb, 1u, H);
				}
				if (rc == 0) {
					rc = e3_encode_forward_steps(enc, m.ctx_emb, m.x, 1u,
					                             (pos - 1u) + s, saved_kv + s,
					                             nil);
				}
				if (rc == 0)
					encode_rmsnorm(enc, m.x, 0u, m.norm_w, m.xn, 1u, H, eps);
				if (rc == 0) {
					rc = quant_reg_.encode_matmul(enc, m.xn, 0u, 1u, head_w,
					                              nil, dummy_buf_,
					                              m.logits_step, matmul_path_);
				}
				if (rc == 0) {
					Eagle3ArgmaxD2tParams ap{};
					ap.draft_vocab_size = DV;
					ap.vocab_size = m.V;
					ap.has_d2t = (m.d2t_dev != nil) ? 1u : 0u;
					ap.step_idx = s;
					ap.copy_logits = want_logits ? 1u : 0u;
					[enc setComputePipelineState:pso_e3_argmax_d2t_];
					[enc setBuffer:m.logits_step offset:0 atIndex:0];
					[enc setBuffer:(m.d2t_dev != nil ? m.d2t_dev : dummy_buf_)
						 offset:0
						atIndex:1];
					[enc setBuffer:m.out_tok offset:0 atIndex:2];
					[enc setBuffer:m.cur_tok offset:0 atIndex:3];
					[enc setBuffer:(want_logits ? m.logits_steps : dummy_buf_)
						 offset:0
						atIndex:4];
					[enc setBytes:&ap length:sizeof(ap) atIndex:5];
					[enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
						threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
				}
			}

			[enc endEncoding];
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			rc = commit_and_wait(cb);
			if (rc != 0)
				return rc;
		}

		m.host_out_tok.assign(n_steps, 0);
		std::memcpy(m.host_out_tok.data(), [m.out_tok contents],
		            static_cast<size_t>(n_steps) * sizeof(int32_t));
		if (want_logits) {
			m.host_logits_dv.assign(static_cast<size_t>(n_steps) * DV, 0.0f);
			std::memcpy(m.host_logits_dv.data(), [m.logits_steps contents],
			            m.host_logits_dv.size() * sizeof(float));
		}
		return 0;
	}

	int build_eagle3(const Eagle3ModelStore &store, MetalEagle3 &m, std::string *err)
	{
		const Eagle3Config &c = store.config();
		const Eagle3Weights &w = store.weights();
		auto fail = [&](int rc, const std::string &msg) {
			if (err)
				*err = msg;
			return rc;
		};

		const uint32_t V = cfg_.vocab_size;
		const uint32_t H = c.hidden_size;
		const uint32_t DV = (c.draft_vocab_size > 0u) ? c.draft_vocab_size : V;
		const uint32_t n_taps = static_cast<uint32_t>(c.target_layer_ids.size());
		if (V == 0u || H == 0u || c.intermediate_size == 0u || c.num_hidden_layers == 0u ||
		    c.num_attn_heads == 0u || c.num_kv_heads == 0u ||
		    (c.num_attn_heads % c.num_kv_heads) != 0u || c.head_dim == 0u ||
		    (c.head_dim & 1u) != 0u || c.head_dim > kEagle3MaxHeadDim || n_taps == 0u ||
		    c.max_position_embeddings == 0u || !std::isfinite(c.rms_eps) ||
		    c.rms_eps <= 0.0f || !std::isfinite(c.rope_theta) || c.rope_theta <= 0.0f) {
			return fail(
				-EINVAL,
				"EAGLE-3 config is invalid or outside the Metal drafter limits");
		}
		if ([pso_e3_causal_gqa_ maxTotalThreadsPerThreadgroup] < 256u ||
		    [pso_e3_concat_norm_ maxTotalThreadsPerThreadgroup] < 256u ||
		    [pso_e3_argmax_d2t_ maxTotalThreadsPerThreadgroup] < 256u ||
		    [pso_e3_head_norm_rope_ maxTotalThreadsPerThreadgroup] < 128u) {
			return fail(
				-ENOTSUP,
				"Metal GPU threadgroup capacity insufficient for EAGLE-3 kernels");
		}
		if (c.vocab_size != 0u && c.vocab_size != V) {
			return fail(-EINVAL, "EAGLE-3 vocab_size " + std::to_string(c.vocab_size) +
			                             " != target vocab_size " + std::to_string(V));
		}
		if (DV == 0u || DV > V)
			return fail(-EINVAL, "EAGLE-3 draft_vocab_size out of range");
		if (w.target_hidden_size != cfg_.d_model) {
			return fail(-EINVAL, "EAGLE-3 target_hidden_size " +
			                             std::to_string(w.target_hidden_size) +
			                             " != target d_model " +
			                             std::to_string(cfg_.d_model));
		}
		if (c.target_layer_ids.size() != w.n_taps)
			return fail(-EINVAL, "EAGLE-3 target_layer_ids count does not match "
			                     "fc.weight tap count");
		for (uint32_t id : c.target_layer_ids) {
			if (id < layer_start_ || id >= layer_end_) {
				return fail(-EINVAL, "EAGLE-3 target layer " + std::to_string(id) +
				                             " is not an owned trunk layer [" +
				                             std::to_string(layer_start_) + ", " +
				                             std::to_string(layer_end_) + ")");
			}
		}
		if (std::string why; e3_tap_layers_supported(c.target_layer_ids, &why) != 0)
			return fail(-ENOTSUP, "EAGLE-3 target_layer_ids: " + why);

		const uint64_t q_dim64 = static_cast<uint64_t>(c.num_attn_heads) * c.head_dim;
		const uint64_t kv_dim64 = static_cast<uint64_t>(c.num_kv_heads) * c.head_dim;
		const uint64_t fc_in64 = static_cast<uint64_t>(n_taps) * w.target_hidden_size;
		const uint64_t lim = std::numeric_limits<uint32_t>::max();
		if (q_dim64 > lim || kv_dim64 > lim || fc_in64 > lim ||
		    static_cast<uint64_t>(V) * H > lim * 8ull ||
		    static_cast<uint64_t>(DV) * H > lim * 8ull) {
			return fail(-EINVAL, "EAGLE-3 dimensions overflow 32-bit kernel indexing");
		}
		if (w.layers.size() != c.num_hidden_layers || w.fc_w.empty() || w.norm_w.empty())
			return fail(-EINVAL, "incomplete EAGLE-3 weights");

		if (DV < V && w.d2t_target_ids.size() != DV)
			return fail(
				-EINVAL,
				"compressed EAGLE-3 draft_vocab_size requires d2t mapping table");
		if (!w.d2t_target_ids.empty()) {
			if (w.d2t_target_ids.size() != DV)
				return fail(-EINVAL,
				            "EAGLE-3 d2t table length != draft_vocab_size");
			for (int32_t tid : w.d2t_target_ids) {
				if (tid < 0 || static_cast<uint32_t>(tid) >= V)
					return fail(
						-EINVAL,
						"EAGLE-3 d2t target token ID out of vocab bounds");
			}
		}
		if (!w.t2d_mask.empty() && w.t2d_mask.size() != V)
			return fail(-EINVAL, "EAGLE-3 t2d_mask length != vocab_size");

		const bool same_width = (H == cfg_.d_model);
		const bool own_embed = !w.embed_tokens_w.empty();
		const bool own_head = !w.lm_head_w.empty();
		if (!own_embed &&
		    !(has_embed_ && same_width && token_embd_.valid() && token_embd_.K == H))
			return fail(-EINVAL, "EAGLE-3 checkpoint has no embed_tokens and no target "
			                     "embedding of its width");
		if (!own_head) {
			if (DV != V)
				return fail(-EINVAL, "EAGLE-3 compressed draft_vocab_size requires "
				                     "its own lm_head.weight");
			if (!(has_head_ && same_width && lm_head_.valid() && lm_head_.K == H &&
			      lm_head_.R == V))
				return fail(-EINVAL, "EAGLE-3 checkpoint has no lm_head and no "
				                     "target lm_head of its width");
		}
		if ((own_embed && w.embed_tokens_w.size() != static_cast<size_t>(V) * H) ||
		    (own_head && w.lm_head_w.size() != static_cast<size_t>(DV) * H)) {
			return fail(-EINVAL, "EAGLE-3 embed_tokens / lm_head size mismatch");
		}

		for (uint32_t l = 0u; l < c.num_hidden_layers; l++) {
			const Eagle3LayerWeights &lw = w.layers[l];
			const bool valid_in =
				(l == 0u) ? (lw.attn_in_dim == 2u * H || lw.attn_in_dim == H)
					  : (lw.attn_in_dim == H);
			if (!valid_in)
				return fail(-EINVAL,
				            "EAGLE-3 invalid self_attn input width on layer " +
				                    std::to_string(l));
		}

		m.cfg = c;
		m.cfg.target_hidden_size = w.target_hidden_size;
		m.cfg.vocab_size = V;
		m.cfg.draft_vocab_size = DV;
		m.H = H;
		m.I = c.intermediate_size;
		m.n_head = c.num_attn_heads;
		m.n_kv = c.num_kv_heads;
		m.head_dim = c.head_dim;
		m.q_dim = static_cast<uint32_t>(q_dim64);
		m.kv_dim = static_cast<uint32_t>(kv_dim64);
		m.V = V;
		m.DV = DV;
		m.n_taps = n_taps;
		m.kv_cap = std::min<uint32_t>(c.max_position_embeddings,
		                              std::max<uint32_t>(max_seq_len_, 256u));
		m.kv_len = 0u;
		m.origin = 0u;
		m.next_pos = 0u;
		m.draft_cap = kEagle3DefaultDraftSteps;
		m.has_seed_hidden = false;
		m.own_embed = own_embed;
		m.own_head = own_head;
		m.host_d2t = w.d2t_target_ids;

		int rc = e3_upload_f16_matrix(w.fc_w, static_cast<uint32_t>(fc_in64), H, m.fc);
		if (rc == 0)
			rc = e3_upload_f32(w.fc_b, H, m.fc_b);
		if (rc == 0)
			rc = e3_upload_f32(w.norm_w, H, m.norm_w);
		if (rc == 0 && !w.d2t_target_ids.empty()) {
			const size_t d2t_bytes = w.d2t_target_ids.size() * sizeof(int32_t);
			if (max_buffer_length_ > 0u && d2t_bytes > max_buffer_length_)
				rc = -ENOMEM;
			else {
				m.d2t_dev = upload_raw_buf(w.d2t_target_ids.data(), d2t_bytes);
				if (m.d2t_dev == nil)
					rc = -ENOMEM;
			}
		}
		if (rc != 0)
			return fail(rc, "EAGLE-3: uploading fc / norm / d2t weights failed");

		const size_t kv_bytes = static_cast<size_t>(m.kv_cap) * m.kv_dim * sizeof(float);
		if (max_buffer_length_ > 0u && kv_bytes > max_buffer_length_)
			return fail(-ENOMEM, "EAGLE-3 KV cache exceeds max_buffer_length");

		m.layers.resize(c.num_hidden_layers);
		for (uint32_t l = 0u; l < c.num_hidden_layers && rc == 0; l++) {
			const Eagle3LayerWeights &lw = w.layers[l];
			MetalEagle3Layer &el = m.layers[l];
			el.attn_in_dim = lw.attn_in_dim;
			rc = e3_upload_f32(lw.input_layernorm_w, H, el.input_ln_w);
			if (rc == 0)
				rc = e3_upload_f32(lw.hidden_norm_w, H, el.hidden_norm_w);
			if (rc == 0)
				rc = e3_upload_f32(lw.post_attention_layernorm_w, H, el.post_ln_w);
			if (rc == 0)
				rc = e3_upload_f16_matrix(lw.q_proj_w, lw.attn_in_dim, m.q_dim,
				                          el.q_proj);
			if (rc == 0)
				rc = e3_upload_f16_matrix(lw.k_proj_w, lw.attn_in_dim, m.kv_dim,
				                          el.k_proj);
			if (rc == 0)
				rc = e3_upload_f16_matrix(lw.v_proj_w, lw.attn_in_dim, m.kv_dim,
				                          el.v_proj);
			if (rc == 0)
				rc = e3_upload_f16_matrix(lw.o_proj_w, m.q_dim, H, el.o_proj);
			if (rc == 0)
				rc = e3_upload_f32(lw.q_bias, m.q_dim, el.q_bias);
			if (rc == 0)
				rc = e3_upload_f32(lw.k_bias, m.kv_dim, el.k_bias);
			if (rc == 0)
				rc = e3_upload_f32(lw.v_bias, m.kv_dim, el.v_bias);
			if (rc == 0)
				rc = e3_upload_f32(lw.o_bias, H, el.o_bias);
			if (rc == 0)
				rc = e3_upload_f32(lw.q_norm_w, m.head_dim, el.q_norm_w);
			if (rc == 0)
				rc = e3_upload_f32(lw.k_norm_w, m.head_dim, el.k_norm_w);
			if (rc == 0)
				rc = e3_upload_f16_matrix(lw.gate_proj_w, H, m.I, el.gate_proj);
			if (rc == 0)
				rc = e3_upload_f16_matrix(lw.up_proj_w, H, m.I, el.up_proj);
			if (rc == 0)
				rc = e3_upload_f16_matrix(lw.down_proj_w, m.I, H, el.down_proj);
			if (rc == 0) {
				el.k_cache = alloc_shared_buf(kv_bytes);
				el.v_cache = alloc_shared_buf(kv_bytes);
				if (el.k_cache == nil || el.v_cache == nil)
					rc = -ENOMEM;
			}
		}
		if (rc != 0)
			return fail(rc, "EAGLE-3: uploading layer weights failed (device memory?)");

		if (own_embed) {
			rc = e3_upload_f16_matrix(w.embed_tokens_w, H, V, m.embed);
			if (rc != 0)
				return fail(rc, "EAGLE-3: uploading embed_tokens failed");
		}
		if (own_head) {
			rc = e3_upload_f16_matrix(w.lm_head_w, H, DV, m.head);
			if (rc != 0)
				return fail(rc, "EAGLE-3: uploading lm_head failed");
		}

		const size_t C = kEagle3IngestChunk;
		const size_t fsz = sizeof(float);
		struct Scratch {
			id<MTLBuffer> *slot;
			size_t bytes;
		};
		const Scratch scratch[] = {
			{&m.x, C * H * fsz},
			{&m.xn, C * H * fsz},
			{&m.cat_in, C * 2u * H * fsz},
			{&m.q, C * m.q_dim * fsz},
			{&m.k, C * m.kv_dim * fsz},
			{&m.v, C * m.kv_dim * fsz},
			{&m.attn, C * m.q_dim * fsz},
			{&m.proj, C * H * fsz},
			{&m.gate, C * m.I * fsz},
			{&m.up, C * m.I * fsz},
			{&m.ctx_fused, C * H * fsz},
			{&m.ctx_emb, C * H * fsz},
			{&m.ctx_hid, C * H * fsz},
			{&m.seed_hidden, H * fsz},
			{&m.seed_bak, H * fsz},
			{&m.cur_tok, sizeof(int32_t)},
			{&m.out_tok, static_cast<size_t>(m.draft_cap) * sizeof(int32_t)},
			{&m.logits_step, static_cast<size_t>(DV) * fsz},
			{&m.logits_steps, static_cast<size_t>(m.draft_cap) * DV * fsz},
		};
		for (const Scratch &s : scratch) {
			if (max_buffer_length_ > 0u && s.bytes > max_buffer_length_)
				return fail(-ENOMEM, "EAGLE-3 scratch exceeds max_buffer_length");
			*s.slot = alloc_shared_buf(s.bytes);
			if (*s.slot == nil)
				return fail(-ENOMEM,
				            "EAGLE-3: out of device memory for drafter scratch");
		}
		m.loaded = true;
		return 0;
	}

	/* MTLResidencySet tracker and exact HeadScreen state & scratch */
	MetalResidencyTracker residency_;
	static constexpr uint32_t kHeadScreenHotBlocks = 16u;
	static constexpr uint32_t kHeadScreenMinVocab  = 65536u;
	HeadScreenMode head_screen_mode_  = HeadScreenMode::Auto;
	bool           head_screen_ready_ = false;
	bool           hs_staged_         = false;
	HeadScreenData staged_hs_;
	id<MTLBuffer>  hs_codes4_buf_      = nil;
	id<MTLBuffer>  hs_scales4_buf_     = nil;
	id<MTLBuffer>  hs_enorm4_buf_      = nil;
	id<MTLBuffer>  hs_codes2_buf_      = nil;
	id<MTLBuffer>  hs_scales2_buf_     = nil;
	id<MTLBuffer>  hs_enorm6_buf_      = nil;
	id<MTLBuffer>  hs_bmax_buf_        = nil;
	id<MTLBuffer>  hs_bub4_buf_        = nil;
	id<MTLBuffer>  hs_hot_flags_buf_   = nil;
	id<MTLBuffer>  hs_surv_flags_buf_  = nil;
	id<MTLBuffer>  hs_hot_ids_buf_     = nil;
	id<MTLBuffer>  hs_hot_cnt_buf_     = nil;
	id<MTLBuffer>  hs_hot_logits_buf_  = nil;
	id<MTLBuffer>  hs_compact_out_buf_ = nil;
	uint32_t       hs_scratch_tokens_  = 0u;
	uint32_t       hs_scratch_blocks_  = 0u;
	uint32_t       hs_scratch_hot_     = 0u;

	void clear_head_screen_weights()
	{
		head_screen_ready_ = false;
		hs_staged_         = false;
		staged_hs_         = {};
		free_buf(hs_codes4_buf_);
		free_buf(hs_scales4_buf_);
		free_buf(hs_enorm4_buf_);
		free_buf(hs_codes2_buf_);
		free_buf(hs_scales2_buf_);
		free_buf(hs_enorm6_buf_);
	}

	void clear_head_screen_scratch()
	{
		free_buf(hs_bmax_buf_);
		free_buf(hs_bub4_buf_);
		free_buf(hs_hot_flags_buf_);
		free_buf(hs_surv_flags_buf_);
		free_buf(hs_hot_ids_buf_);
		free_buf(hs_hot_cnt_buf_);
		free_buf(hs_hot_logits_buf_);
		free_buf(hs_compact_out_buf_);
		hs_scratch_tokens_ = 0u;
		hs_scratch_blocks_ = 0u;
		hs_scratch_hot_    = 0u;
	}

	int ensure_head_screen_scratch(uint32_t out_tokens, uint32_t B, uint32_t H)
	{
		if (hs_bmax_buf_ != nil &&
		    out_tokens <= hs_scratch_tokens_ &&
		    B == hs_scratch_blocks_ &&
		    H == hs_scratch_hot_)
			return 0;

		int rc = sync();
		if (rc != 0)
			return rc;
		clear_head_screen_scratch();

		const size_t mb    = static_cast<size_t>(out_tokens) * static_cast<size_t>(B);
		const size_t mh    = static_cast<size_t>(out_tokens) * static_cast<size_t>(H);
		hs_bmax_buf_       = alloc_shared_buf(mb * sizeof(float));
		hs_bub4_buf_       = alloc_shared_buf(mb * sizeof(float));
		hs_hot_flags_buf_  = alloc_shared_buf(mb * sizeof(uint8_t));
		hs_surv_flags_buf_ = alloc_shared_buf(mb * sizeof(uint8_t));
		hs_hot_ids_buf_    = alloc_shared_buf(mh * sizeof(uint32_t));
		hs_hot_cnt_buf_    = alloc_shared_buf(static_cast<size_t>(out_tokens) * sizeof(uint32_t));
		hs_hot_logits_buf_ = alloc_shared_buf(mh * 128u * sizeof(float));
		hs_compact_out_buf_ = alloc_shared_buf(static_cast<size_t>(out_tokens) * sizeof(CompactLogitRow));
		if (hs_bmax_buf_ == nil || hs_bub4_buf_ == nil || hs_hot_flags_buf_ == nil ||
		    hs_surv_flags_buf_ == nil || hs_hot_ids_buf_ == nil || hs_hot_cnt_buf_ == nil ||
		    hs_hot_logits_buf_ == nil || hs_compact_out_buf_ == nil) {
			clear_head_screen_scratch();
			return -ENOMEM;
		}
		hs_scratch_tokens_ = out_tokens;
		hs_scratch_blocks_ = B;
		hs_scratch_hot_    = H;
		return 0;
	}

	/*
	 * Build host HeadScreenData during load_model() while ModelStore is alive (no dangling
	 * store pointer); prepare_head_screen() uploads it after weights & KV pool if working-set
	 * headroom permits, and always drops the host staging vectors.
	 */
	void stage_head_screen(const ModelWeightManifest &manifest, const ModelStore &store)
	{
		clear_head_screen_weights();
		if (head_screen_mode_ == HeadScreenMode::Off || experts_only_ || !has_head_ || !lm_head_.valid())
			return;
		if (layers_.empty() && mtp_.loaded)
			return;
		if (cfg_.vocab_size == 0u || (cfg_.d_model % kHeadScreenGroupSize) != 0u)
			return;
		if (head_screen_mode_ == HeadScreenMode::Auto && cfg_.vocab_size < kHeadScreenMinVocab)
			return;
		if (!quant_reg_.supports_matmul_blocks(lm_head_.format))
			return;

		const TensorView *head_tv = (manifest.tied_lm_head && manifest.token_embd)
					    ? manifest.token_embd
					    : manifest.lm_head;
		if (!head_tv)
			return;

		WeightBundle head_wb{};
		int rc = store.materialize_bundle(*head_tv, plane_scratch_, head_wb, nullptr);
		if (rc != 0) {
			plane_scratch_.clear();
			return;
		}

		HeadScreenData hs;
		rc = build_head_screen(head_wb, cfg_.vocab_size, cfg_.d_model, hs);
		plane_scratch_.clear();
		plane_scratch_.shrink_to_fit();
		if (rc != 0) {
			std::fprintf(stderr, "MetalBackend: HeadScreen build failed (rc=%d); using dense lm_head\n", rc);
			return;
		}
		staged_hs_ = std::move(hs);
		hs_staged_ = true;
	}

	void prepare_head_screen(uint64_t reserve_bytes) override
	{
		HeadScreenData hs = std::move(staged_hs_);
		staged_hs_ = {};
		const bool was_staged = hs_staged_;
		hs_staged_ = false;
		if (!was_staged || head_screen_ready_ || head_screen_mode_ == HeadScreenMode::Off)
			return;

		const uint64_t est_bytes = static_cast<uint64_t>(hs.total_device_bytes());
		const uint64_t total_b   = recommended_working_set_bytes_;
		const bool     have_info = (total_b > 0u);
		if (!have_info && head_screen_mode_ != HeadScreenMode::On)
			return;
		if (have_info) {
			const uint64_t used_b = static_cast<uint64_t>([device_ currentAllocatedSize]);
			const uint64_t free_b = (total_b > used_b) ? (total_b - used_b) : 0u;
			const uint64_t slack  = std::min<uint64_t>(total_b / 4u, 2048ull << 20);
			if (reserve_bytes > free_b || est_bytes + slack > free_b - reserve_bytes) {
				std::fprintf(stderr,
					     "MetalBackend: skipping HeadScreen index (%llu MiB) due to working-set headroom (%llu MiB free)\n",
					     static_cast<unsigned long long>(est_bytes >> 20),
					     static_cast<unsigned long long>(free_b >> 20));
				return;
			}
		}

		@autoreleasepool {
			auto upload_hs = [&](const auto &vec, id<MTLBuffer> &dst) -> bool {
				const size_t nb = vec.size() * sizeof(vec[0]);
				dst = upload_raw_buf(vec.data(), nb);
				return dst != nil;
			};
			if (!upload_hs(hs.codes4, hs_codes4_buf_) ||
			    !upload_hs(hs.scales4, hs_scales4_buf_) ||
			    !upload_hs(hs.enorm4, hs_enorm4_buf_) ||
			    !upload_hs(hs.codes2, hs_codes2_buf_) ||
			    !upload_hs(hs.scales2, hs_scales2_buf_) ||
			    !upload_hs(hs.enorm6, hs_enorm6_buf_)) {
				clear_head_screen_weights();
				std::fprintf(stderr, "MetalBackend: HeadScreen buffer upload failed; using dense lm_head\n");
				return;
			}
			head_screen_ready_ = true;
			residency_.commit_if_dirty();
		}
	}

	/* ------------------------------------------------------------------ */
	/* DFlash2 drafter internals                                          */
	/* ------------------------------------------------------------------ */

	void d2_restart(uint64_t at)
	{
		d2_ring_lo_ = at;
		d2_next_pos_ = at;
	}

	int d2_upload_f32(const std::vector<float> &v, size_t expected, id<MTLBuffer> &out)
	{
		out = nil;
		if (v.empty())
			return 0;
		if (v.size() != expected)
			return -EINVAL;
		id<MTLBuffer> buf = upload_raw_buf(v.data(), v.size() * sizeof(float));
		if (buf == nil)
			return -ENOMEM;
		out = buf;
		return 0;
	}

	int d2_upload_f16_buf(const float *src, size_t rows, size_t cols, id<MTLBuffer> &out_buf)
	{
		out_buf = nil;
		if (!src || rows == 0u || cols == 0u)
			return -EINVAL;
		size_t elems = 0u, bytes = 0u;
		if (__builtin_mul_overflow(rows, cols, &elems) ||
		    __builtin_mul_overflow(elems, sizeof(uint16_t), &bytes))
			return -EINVAL;
		if (max_buffer_length_ > 0u && bytes > max_buffer_length_)
			return -ENOMEM;
		id<MTLBuffer> buf = alloc_shared_buf(bytes);
		if (buf == nil)
			return -ENOMEM;
		uint16_t *dst = static_cast<uint16_t *>([buf contents]);
		for (size_t i = 0u; i < elems; i++)
			dst[i] = f32_to_f16(src[i]);
		out_buf = buf;
		return 0;
	}

	int d2_upload_f16_matrix(const std::vector<float> &w, uint32_t K, uint32_t R,
	                         MetalWeight &out)
	{
		if (K == 0u || R == 0u || w.size() != static_cast<size_t>(K) * R)
			return -EINVAL;
		id<MTLBuffer> buf = nil;
		int rc = d2_upload_f16_buf(w.data(), R, K, buf);
		if (rc != 0)
			return rc;
		rc = make_f16_metal_weight(buf, K, R, out);
		if (rc != 0) {
			free_buf(buf);
			return rc;
		}
		if (!quant_reg_.supports_weight(out)) {
			free_weight(out);
			return -ENOTSUP;
		}
		return 0;
	}

	void release_dflash2(MetalDflash2 &m)
	{
		if (queue_ != nil)
			(void)sync();
		free_weight(m.fc);
		free_buf(m.fc_b);
		free_buf(m.hidden_norm_w);
		free_buf(m.norm_w);
		for (MetalDflash2Layer &dl : m.layers) {
			free_buf(dl.input_ln_w);
			free_buf(dl.post_ln_w);
			free_weight(dl.q_proj);
			free_weight(dl.k_proj);
			free_weight(dl.v_proj);
			free_weight(dl.o_proj);
			free_buf(dl.q_bias);
			free_buf(dl.k_bias);
			free_buf(dl.v_bias);
			free_buf(dl.o_bias);
			free_buf(dl.q_norm_w);
			free_buf(dl.k_norm_w);
			free_weight(dl.attn_conv_proj);
			free_buf(dl.attn_conv_base);
			free_weight(dl.mlp_conv_proj);
			free_buf(dl.mlp_conv_base);
			free_weight(dl.gate_proj);
			free_weight(dl.up_proj);
			free_weight(dl.down_proj);
			free_buf(dl.ring_k);
			free_buf(dl.ring_v);
		}
		m.layers.clear();
		free_weight(m.embed);
		free_weight(m.head);
		free_buf(m.head_codes2);
		free_buf(m.head_scales2);
		free_weight(m.sel_proj);
		free_buf(m.pred_cb);
		free_buf(m.succ_cb);
		id<MTLBuffer> *scratch_ptrs[] = {
			&m.x,       &m.xn,      &m.xc,       &m.q,        &m.k,          &m.v,
			&m.attn,    &m.proj,    &m.conv,     &m.craw,     &m.gate,       &m.up,
			&m.out_h,   &m.logits,  &m.proj_h,   &m.topk_ids, &m.topk_unary, &m.out_tok,
			&m.tok_ids, &m.ctx_raw, &m.ctx_proj, &m.ctx_k,    &m.ctx_v,
		};
		for (id<MTLBuffer> *p : scratch_ptrs)
			free_buf(*p);
		m = MetalDflash2{};
		residency_.commit_if_dirty();
	}

	void clear_dflash2()
	{
		release_dflash2(d2_);
		free_buf(d2_stage_buf_);
		d2_stage_cap_bytes_ = 0u;
		d2_stage_rows_ = 0u;
		d2_stage_pos_ = 0u;
		d2_tap_layers_.clear();
		d2_restart(0u);
		residency_.commit_if_dirty();
	}

	int build_dflash2_head(const std::vector<float> &lm_head, uint32_t V, uint32_t H,
	                       MetalDflash2 &m)
	{
		const bool want_2b =
			head_screen_mode_ != HeadScreenMode::Off &&
			pso_head_screen_draft_2b_ != nil && (H % kHeadScreenGroupSize) == 0u &&
			(head_screen_mode_ == HeadScreenMode::On || V >= kHeadScreenMinVocab);
		if (want_2b) {
			HeadScreenData hs;
			if (build_head_screen_draft2b_f32(lm_head.data(), lm_head.size(), V, H,
			                                  hs) == 0 &&
			    hs.valid_draft2b()) {
				m.head_codes2 = upload_raw_buf(hs.codes2.data(),
				                               hs.codes2.size() * sizeof(uint32_t));
				m.head_scales2 = upload_raw_buf(
					hs.scales2.data(), hs.scales2.size() * sizeof(uint16_t));
				if (m.head_codes2 == nil || m.head_scales2 == nil) {
					free_buf(m.head_codes2);
					free_buf(m.head_scales2);
					return -ENOMEM;
				}
				m.head_2b = true;
				return 0;
			}
		}
		return d2_upload_f16_matrix(lm_head, H, V, m.head);
	}

	int build_dflash2(const DFlash2ModelStore &store, MetalDflash2 &m, std::string *err)
	{
		const DFlash2Config &c = store.config();
		const DFlash2Weights &w = store.weights();
		auto fail = [&](int rc, const std::string &msg) {
			if (err)
				*err = msg;
			return rc;
		};

		const uint32_t V = cfg_.vocab_size;
		const uint32_t H = c.hidden_size;
		const uint32_t n_taps = static_cast<uint32_t>(c.target_layer_ids.size());
		if (V == 0u || H == 0u || c.intermediate_size == 0u || c.num_hidden_layers == 0u ||
		    c.num_attn_heads == 0u || c.num_kv_heads == 0u ||
		    (c.num_attn_heads % c.num_kv_heads) != 0u || c.head_dim == 0u ||
		    (c.head_dim & 1u) != 0u || c.head_dim > kDflash2MaxHeadDim ||
		    c.sliding_window == 0u || c.block_size < 2u ||
		    c.block_size > kDflash2MaxBlock || n_taps == 0u || c.mask_token_id < 0 ||
		    static_cast<uint32_t>(c.mask_token_id) >= V || !std::isfinite(c.rms_eps) ||
		    c.rms_eps <= 0.0f || !std::isfinite(c.rope_theta) || c.rope_theta <= 0.0f) {
			return fail(
				-EINVAL,
				"DFlash2 config is invalid or outside the Metal drafter limits");
		}
		if (static_cast<uint64_t>(c.sliding_window) + c.block_size > kDflash2MaxKeys) {
			return fail(-ENOTSUP, "DFlash2 sliding_window + block_size exceeds the "
			                      "Metal attention limit (" +
			                              std::to_string(kDflash2MaxKeys) + ")");
		}
		const size_t attn_tg = align16(
			(static_cast<size_t>(c.sliding_window) + c.block_size) * sizeof(float));
		const size_t fixed_tg =
			static_cast<size_t>(kDflash2MaxHeadDim + 32u) * sizeof(float);
		const size_t dev_max_tg = static_cast<size_t>([device_ maxThreadgroupMemoryLength]);
		if (dev_max_tg > 0u && attn_tg + fixed_tg > dev_max_tg) {
			return fail(-ENOTSUP, "DFlash2 sliding_window + block_size exceeds device "
			                      "threadgroup memory");
		}
		if (w.target_hidden_size != cfg_.d_model) {
			return fail(-EINVAL, "DFlash2 target_hidden_size " +
			                             std::to_string(w.target_hidden_size) +
			                             " != target d_model " +
			                             std::to_string(cfg_.d_model));
		}
		for (uint32_t id : c.target_layer_ids) {
			if (id < layer_start_ || id >= layer_end_) {
				return fail(-EINVAL, "DFlash2 target layer " + std::to_string(id) +
				                             " is not an owned trunk layer [" +
				                             std::to_string(layer_start_) + ", " +
				                             std::to_string(layer_end_) + ")");
			}
		}
		if (std::string why; d2_tap_layers_supported(c.target_layer_ids, &why) != 0)
			return fail(-ENOTSUP, "DFlash2 target_layer_ids: " + why);
		if (c.vocab_size != 0u && c.vocab_size != V) {
			return fail(-EINVAL, "DFlash2 vocab_size " + std::to_string(c.vocab_size) +
			                             " != target vocab_size " + std::to_string(V));
		}
		const uint64_t q_dim64 = static_cast<uint64_t>(c.num_attn_heads) * c.head_dim;
		const uint64_t kv_dim64 = static_cast<uint64_t>(c.num_kv_heads) * c.head_dim;
		const uint64_t fc_in64 = static_cast<uint64_t>(n_taps) * w.target_hidden_size;
		const uint64_t lim = std::numeric_limits<uint32_t>::max();
		if (q_dim64 > lim || kv_dim64 > lim || fc_in64 > lim ||
		    static_cast<uint64_t>(V) * H > lim * 8ull)
			return fail(-EINVAL, "DFlash2 dimensions overflow 32-bit kernel indexing");
		if (w.layers.size() != c.num_hidden_layers)
			return fail(-EINVAL, "DFlash2 layer count does not match its weights");

		bool any_conv = false;
		for (const DFlash2LayerWeights &lw : w.layers) {
			if (lw.attn_conv_kernel_proj_w.empty() !=
			            lw.attn_conv_base_kernel.empty() ||
			    lw.mlp_conv_kernel_proj_w.empty() != lw.mlp_conv_base_kernel.empty())
				return fail(-EINVAL, "DFlash2 conv base_kernel and "
				                     "kernel_projection must come as a pair");
			any_conv = any_conv || !lw.attn_conv_kernel_proj_w.empty() ||
			           !lw.mlp_conv_kernel_proj_w.empty();
		}
		uint32_t conv_rows = 0u;
		if (any_conv) {
			const uint64_t rows64 = 2ull * c.conv_kernel_size * c.conv_groups();
			if (c.conv_kernel_size == 0u || c.conv_kernel_size > c.block_size ||
			    c.conv_group_size == 0u || rows64 > lim) {
				return fail(-EINVAL, "DFlash2 conv_kernel_size / conv_group_size "
				                     "is invalid or outside the Metal "
				                     "drafter limits");
			}
			conv_rows = static_cast<uint32_t>(rows64);
		}

		uint32_t sel_vocab = 0u;
		if (w.has_selector) {
			const size_t cb = w.selector.predecessor_codebook.size();
			if (c.selector_rank == 0u || c.selector_top_k == 0u ||
			    c.selector_top_k > kDflash2MaxTopK || cb == 0u ||
			    cb != w.selector.successor_codebook.size() ||
			    (cb % c.selector_rank) != 0u ||
			    w.selector.hidden_projection_w.size() !=
			            static_cast<size_t>(c.selector_rank) * H)
				return fail(-EINVAL, "DFlash2 selector is invalid or outside the "
				                     "Metal drafter limits");
			sel_vocab = static_cast<uint32_t>(cb / c.selector_rank);
			if (sel_vocab < V)
				return fail(
					-EINVAL,
					"DFlash2 selector codebook is smaller than the vocabulary");
		}

		const bool same_width = (H == cfg_.d_model);
		const bool own_embed = !w.embed_tokens_w.empty();
		const bool own_head = !w.lm_head_w.empty();
		if (!own_embed &&
		    !(has_embed_ && same_width && token_embd_.valid() && token_embd_.K == H))
			return fail(-EINVAL, "DFlash2 checkpoint has no embed_tokens and no target "
			                     "embedding of its width");
		if (!own_head && !(has_head_ && same_width && lm_head_.valid() && lm_head_.K == H &&
		                   lm_head_.R == V))
			return fail(-EINVAL, "DFlash2 checkpoint has no lm_head and no target "
			                     "lm_head of its width");
		if ((own_embed && w.embed_tokens_w.size() != static_cast<size_t>(V) * H) ||
		    (own_head && w.lm_head_w.size() != static_cast<size_t>(V) * H))
			return fail(-EINVAL, "DFlash2 embed_tokens / lm_head size does not match "
			                     "vocab_size * hidden_size");

		m.cfg = c;
		m.cfg.target_hidden_size = w.target_hidden_size;
		m.cfg.vocab_size = V;
		m.H = H;
		m.I = c.intermediate_size;
		m.n_head = c.num_attn_heads;
		m.n_kv = c.num_kv_heads;
		m.head_dim = c.head_dim;
		m.q_dim = static_cast<uint32_t>(q_dim64);
		m.kv_dim = static_cast<uint32_t>(kv_dim64);
		m.B = c.block_size;
		m.V = V;
		m.kv_cap = c.sliding_window + std::max<uint32_t>(c.block_size, 32u);
		m.n_taps = n_taps;
		m.ks = any_conv ? c.conv_kernel_size : 0u;
		m.group_size = c.conv_group_size;
		m.has_selector = w.has_selector;
		m.R = w.has_selector ? c.selector_rank : 0u;
		m.topk = w.has_selector ? std::min<uint32_t>(c.selector_top_k, V) : 1u;
		m.own_embed = own_embed;
		m.own_head = own_head;

		int rc = d2_upload_f16_matrix(w.fc_w, static_cast<uint32_t>(fc_in64), H, m.fc);
		if (rc == 0)
			rc = d2_upload_f32(w.fc_b, H, m.fc_b);
		if (rc == 0)
			rc = d2_upload_f32(w.hidden_norm_w, H, m.hidden_norm_w);
		if (rc == 0)
			rc = d2_upload_f32(w.norm_w, H, m.norm_w);
		if (rc != 0)
			return fail(rc, "DFlash2: uploading the fc / norm weights failed");

		const size_t ring_bytes = static_cast<size_t>(m.kv_cap) * m.kv_dim * sizeof(float);
		m.layers.resize(c.num_hidden_layers);
		for (uint32_t l = 0u; l < c.num_hidden_layers && rc == 0; l++) {
			const DFlash2LayerWeights &lw = w.layers[l];
			MetalDflash2Layer &dl = m.layers[l];
			rc = d2_upload_f32(lw.input_layernorm_w, H, dl.input_ln_w);
			if (rc == 0)
				rc = d2_upload_f32(lw.post_attention_layernorm_w, H, dl.post_ln_w);
			if (rc == 0)
				rc = d2_upload_f16_matrix(lw.q_proj_w, H, m.q_dim, dl.q_proj);
			if (rc == 0)
				rc = d2_upload_f16_matrix(lw.k_proj_w, H, m.kv_dim, dl.k_proj);
			if (rc == 0)
				rc = d2_upload_f16_matrix(lw.v_proj_w, H, m.kv_dim, dl.v_proj);
			if (rc == 0)
				rc = d2_upload_f16_matrix(lw.o_proj_w, m.q_dim, H, dl.o_proj);
			if (rc == 0)
				rc = d2_upload_f32(lw.q_bias, m.q_dim, dl.q_bias);
			if (rc == 0)
				rc = d2_upload_f32(lw.k_bias, m.kv_dim, dl.k_bias);
			if (rc == 0)
				rc = d2_upload_f32(lw.v_bias, m.kv_dim, dl.v_bias);
			if (rc == 0)
				rc = d2_upload_f32(lw.o_bias, H, dl.o_bias);
			if (rc == 0)
				rc = d2_upload_f32(lw.q_norm_w, m.head_dim, dl.q_norm_w);
			if (rc == 0)
				rc = d2_upload_f32(lw.k_norm_w, m.head_dim, dl.k_norm_w);
			if (rc == 0 && !lw.attn_conv_kernel_proj_w.empty()) {
				rc = d2_upload_f16_matrix(lw.attn_conv_kernel_proj_w, H, conv_rows,
				                          dl.attn_conv_proj);
				if (rc == 0)
					rc = d2_upload_f32(lw.attn_conv_base_kernel,
					                   static_cast<size_t>(2u) *
					                           c.conv_kernel_size * H,
					                   dl.attn_conv_base);
			}
			if (rc == 0 && !lw.mlp_conv_kernel_proj_w.empty()) {
				rc = d2_upload_f16_matrix(lw.mlp_conv_kernel_proj_w, H, conv_rows,
				                          dl.mlp_conv_proj);
				if (rc == 0)
					rc = d2_upload_f32(lw.mlp_conv_base_kernel,
					                   static_cast<size_t>(2u) *
					                           c.conv_kernel_size * H,
					                   dl.mlp_conv_base);
			}
			if (rc == 0)
				rc = d2_upload_f16_matrix(lw.gate_proj_w, H, m.I, dl.gate_proj);
			if (rc == 0)
				rc = d2_upload_f16_matrix(lw.up_proj_w, H, m.I, dl.up_proj);
			if (rc == 0)
				rc = d2_upload_f16_matrix(lw.down_proj_w, m.I, H, dl.down_proj);
			if (rc == 0) {
				dl.ring_k = alloc_shared_buf(ring_bytes);
				dl.ring_v = alloc_shared_buf(ring_bytes);
				if (dl.ring_k == nil || dl.ring_v == nil)
					rc = -ENOMEM;
			}
		}
		if (rc != 0)
			return fail(rc, "DFlash2: uploading the layer weights failed");

		if (w.has_selector) {
			rc = d2_upload_f16_matrix(w.selector.hidden_projection_w, H, m.R,
			                          m.sel_proj);
			if (rc == 0)
				rc = d2_upload_f16_buf(w.selector.predecessor_codebook.data(),
				                       sel_vocab, m.R, m.pred_cb);
			if (rc == 0)
				rc = d2_upload_f16_buf(w.selector.successor_codebook.data(),
				                       sel_vocab, m.R, m.succ_cb);
			if (rc != 0)
				return fail(rc, "DFlash2: uploading the selector failed");
		}
		if (own_embed) {
			rc = d2_upload_f16_matrix(w.embed_tokens_w, H, V, m.embed);
			if (rc != 0)
				return fail(rc, "DFlash2: uploading embed_tokens failed");
		}
		if (own_head) {
			rc = build_dflash2_head(w.lm_head_w, V, H, m);
			if (rc != 0)
				return fail(rc, "DFlash2: uploading lm_head failed");
		}

		const size_t B = m.B;
		const size_t nd = static_cast<size_t>(m.B) - 1u;
		const size_t fsz = sizeof(float);
		struct Scratch {
			id<MTLBuffer> *slot;
			size_t bytes;
		};
		const Scratch scratch[] = {
			{&m.x, B * H * fsz},
			{&m.xn, B * H * fsz},
			{&m.xc, B * H * fsz},
			{&m.proj, B * H * fsz},
			{&m.conv, B * H * fsz},
			{&m.out_h, B * H * fsz},
			{&m.q, B * m.q_dim * fsz},
			{&m.attn, B * m.q_dim * fsz},
			{&m.k, B * m.kv_dim * fsz},
			{&m.v, B * m.kv_dim * fsz},
			{&m.craw, B * std::max<size_t>(conv_rows, 1u) * fsz},
			{&m.gate, B * m.I * fsz},
			{&m.up, B * m.I * fsz},
			{&m.logits, nd * V * fsz},
			{&m.proj_h, nd * std::max<size_t>(m.R, 1u) * fsz},
			{&m.topk_ids, nd * m.topk * sizeof(int32_t)},
			{&m.topk_unary, nd * m.topk * fsz},
			{&m.out_tok, B * sizeof(int32_t)},
			{&m.tok_ids, B * sizeof(int32_t)},
			{&m.ctx_raw, static_cast<size_t>(kDflash2IngestChunk) * H * fsz},
			{&m.ctx_proj, static_cast<size_t>(kDflash2IngestChunk) * H * fsz},
			{&m.ctx_k, static_cast<size_t>(kDflash2IngestChunk) * m.kv_dim * fsz},
			{&m.ctx_v, static_cast<size_t>(kDflash2IngestChunk) * m.kv_dim * fsz},
		};
		for (const Scratch &s : scratch) {
			*s.slot = alloc_shared_buf(s.bytes);
			if (*s.slot == nil)
				return fail(
					-ENOMEM,
					"DFlash2: out of device memory for the drafter scratch");
		}
		m.loaded = true;
		return 0;
	}

	int ensure_dflash2_stage(uint32_t rows)
	{
		const size_t need = static_cast<size_t>(rows) * d2_tap_layers_.size() *
		                    cfg_.d_model * sizeof(float);
		if (d2_stage_buf_ != nil && need <= d2_stage_cap_bytes_)
			return 0;
		int rc = sync();
		if (rc != 0)
			return rc;
		free_buf(d2_stage_buf_);
		d2_stage_cap_bytes_ = 0u;
		d2_stage_buf_ = alloc_shared_buf(need);
		if (d2_stage_buf_ == nil)
			return -ENOMEM;
		d2_stage_cap_bytes_ = need;
		residency_.commit_if_dirty();
		return 0;
	}

	int d2_tap_layers_supported(const std::vector<uint32_t> &ids,
	                            std::string *why = nullptr) const
	{
		if (cfg_.is_glm5() || cfg_.has_altup() ||
		    (cfg_.has_mhc() && cfg_.mhc_variant != MhcVariant::Qwen4Exp)) {
			if (why)
				*why = "DFlash2 taps are only defined for plain trunks and the "
				       "Qwen4Exp mHC variant";
			return -ENOTSUP;
		}
		if (!cfg_.has_mhc())
			return 0;
		for (uint32_t id : ids) {
			if (id + 1u >= layer_end_ ||
			    !layers_[id + 1u - layer_start_].hc_attn.valid) {
				if (why)
					*why = "an mHC DFlash2 tap L reads the hc_attn readout at "
					       "the entry of layer L + 1, "
					       "which this backend does not own for L = " +
					       std::to_string(id);
				return -ENOTSUP;
			}
		}
		return 0;
	}

	int d2_tap_begin(uint32_t layer_start, uint32_t layer_end, const SlotBatchSpec &spec,
	                 bool &capture)
	{
		capture = false;
		d2_stage_rows_ = 0u;
		if (d2_tap_layers_.empty() || spec.is_batched() || spec.slot_id != 0u)
			return 0;
		const uint32_t tap_reach = cfg_.has_mhc() ? 1u : 0u;
		for (uint32_t id : d2_tap_layers_) {
			if (id < layer_start || id + tap_reach >= layer_end)
				return 0;
		}
		int rc = ensure_dflash2_stage(spec.n_tokens);
		if (rc != 0)
			return rc;
		d2_stage_pos_ = spec.pos;
		capture = true;
		return 0;
	}

	void encode_d2_capture_rows(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
	                            uint32_t n_tokens, uint32_t tap_layer) const
	{
		const uint32_t d = cfg_.d_model;
		const uint32_t n_taps = static_cast<uint32_t>(d2_tap_layers_.size());
		for (uint32_t k = 0u; k < n_taps; k++) {
			if (d2_tap_layers_[k] != tap_layer)
				continue;
			Dflash2CaptureTapParams p{};
			p.n_tokens = n_tokens;
			p.d_model = d;
			p.row_stride = n_taps * d;
			p.col_offset = k * d;
			[enc setComputePipelineState:pso_d2_capture_tap_];
			[enc setBuffer:src offset:0 atIndex:0];
			[enc setBuffer:d2_stage_buf_ offset:0 atIndex:1];
			[enc setBytes:&p length:sizeof(p) atIndex:2];
			dispatch_1d(enc, pso_d2_capture_tap_, n_tokens * d);
		}
	}

	void encode_d2_capture_taps(id<MTLComputeCommandEncoder> enc, uint32_t layer,
	                            uint32_t n_tokens) const
	{
		encode_d2_capture_rows(enc, hidden_buf_, n_tokens, layer);
	}

	void encode_d2_capture_mhc_taps(id<MTLComputeCommandEncoder> enc, uint32_t layer,
	                                uint32_t n_tokens) const
	{
		if (layer == 0u)
			return;
		encode_d2_capture_rows(enc, x_norm_buf_, n_tokens, layer - 1u);
	}

	void encode_d2_head_norm_rope(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
	                              id<MTLBuffer> norm_w, uint32_t n_rows, uint32_t n_heads,
	                              uint32_t pos0) const
	{
		Dflash2HeadNormRopeParams p{};
		p.n_heads = n_heads;
		p.head_dim = d2_.head_dim;
		p.eps = d2_.cfg.rms_eps;
		p.pos0 = pos0;
		p.rope_theta = d2_.cfg.rope_theta;
		p.has_norm = (norm_w != nil) ? 1u : 0u;
		[enc setComputePipelineState:pso_d2_head_norm_rope_];
		[enc setBuffer:x offset:0 atIndex:0];
		[enc setBuffer:(norm_w != nil ? norm_w : dummy_buf_) offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake(n_heads, n_rows, 1u)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	void encode_d2_ring_store(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> k_src,
	                          id<MTLBuffer> v_src, id<MTLBuffer> ring_k, id<MTLBuffer> ring_v,
	                          uint32_t n_rows, uint32_t first_pos) const
	{
		Dflash2RingStoreParams p{};
		p.n_rows = n_rows;
		p.kv_dim = d2_.kv_dim;
		p.first_pos = first_pos;
		p.kv_cap = d2_.kv_cap;
		[enc setComputePipelineState:pso_d2_ring_store_];
		[enc setBuffer:k_src offset:0 atIndex:0];
		[enc setBuffer:v_src offset:0 atIndex:1];
		[enc setBuffer:ring_k offset:0 atIndex:2];
		[enc setBuffer:ring_v offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		dispatch_1d(enc, pso_d2_ring_store_, n_rows * d2_.kv_dim);
	}

	void encode_d2_causal_conv(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
	                           id<MTLBuffer> base, uint32_t side, id<MTLBuffer> out) const
	{
		Dflash2CausalConvParams p{};
		p.hidden = d2_.H;
		p.group_size = d2_.group_size;
		p.taps = d2_.ks;
		p.side = side;
		[enc setComputePipelineState:pso_d2_causal_conv_];
		[enc setBuffer:src offset:0 atIndex:0];
		[enc setBuffer:d2_.craw offset:0 atIndex:1];
		[enc setBuffer:base offset:0 atIndex:2];
		[enc setBuffer:out offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake((d2_.H + 255u) / 256u, d2_.B, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	int d2_ingest(uint32_t row0, uint32_t count, uint64_t abs_first)
	{
		if (count == 0u)
			return 0;
		const MetalDflash2 &m = d2_;
		const size_t row_floats = static_cast<size_t>(m.n_taps) * cfg_.d_model;
		int rc = 0;
		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			for (uint32_t off = 0u; rc == 0 && off < count;
			     off += kDflash2IngestChunk) {
				const uint32_t cnt = std::min(kDflash2IngestChunk, count - off);
				const uint32_t first = static_cast<uint32_t>(abs_first + off);
				const size_t taps_bytes = (static_cast<size_t>(row0) + off) *
				                          row_floats * sizeof(float);
				/* Raw target residuals can exceed FP16 range: fc stays on the FP32 scalar kernel. */
				rc = quant_reg_.encode_matmul(enc, d2_stage_buf_, taps_bytes, cnt,
				                              m.fc, m.fc_b, dummy_buf_, m.ctx_raw,
				                              MatmulPath::Scalar);
				if (rc != 0)
					break;
				encode_rmsnorm(enc, m.ctx_raw, 0u, m.hidden_norm_w, m.ctx_proj, cnt,
				               m.H, m.cfg.rms_eps);
				for (size_t l = 0u; l < m.layers.size(); l++) {
					const MetalDflash2Layer &dl = m.layers[l];
					rc = quant_reg_.encode_matmul(
						enc, m.ctx_proj, 0u, cnt, dl.k_proj, dl.k_bias,
						dummy_buf_, m.ctx_k, matmul_path_);
					if (rc == 0) {
						rc = quant_reg_.encode_matmul(
							enc, m.ctx_proj, 0u, cnt, dl.v_proj,
							dl.v_bias, dummy_buf_, m.ctx_v,
							matmul_path_);
					}
					if (rc != 0)
						break;
					encode_d2_head_norm_rope(enc, m.ctx_k, dl.k_norm_w, cnt,
					                         m.n_kv, first);
					encode_d2_ring_store(enc, m.ctx_k, m.ctx_v, dl.ring_k,
					                     dl.ring_v, cnt, first);
				}
			}

			[enc endEncoding];
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			commit_cb(cb);
		}
		return 0;
	}

	int d2_draft_pass(int32_t anchor_token, uint32_t pos, std::vector<float> *logits_out)
	{
		MetalDflash2 &m = d2_;
		const uint32_t B = m.B;
		const uint32_t H = m.H;
		const uint32_t nd = B - 1u;
		const uint32_t V = m.V;
		const uint32_t sw = m.cfg.sliding_window;
		const float eps = m.cfg.rms_eps;

		const uint64_t win_lo =
			std::max<uint64_t>(d2_ring_lo_, (pos > sw) ? (pos - sw) : 0u);
		const uint32_t win_start = static_cast<uint32_t>(win_lo);
		const uint32_t win_len = pos - win_start;

		m.host_tok_ids.assign(B, m.cfg.mask_token_id);
		m.host_tok_ids[0] = anchor_token;
		std::memcpy([m.tok_ids contents], m.host_tok_ids.data(),
		            static_cast<size_t>(B) * sizeof(int32_t));

		int rc = 0;
		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			rc = quant_reg_.encode_embed(enc, m.own_embed ? m.embed : token_embd_,
			                             nullptr, m.tok_ids, m.x, B, H);
			const uint32_t is_causal = m.cfg.is_causal ? 1u : 0u;
			for (size_t l = 0u; rc == 0 && l < m.layers.size(); l++) {
				const MetalDflash2Layer &dl = m.layers[l];
				encode_rmsnorm(enc, m.x, 0u, dl.input_ln_w, m.xn, B, H, eps);
				id<MTLBuffer> attn_in = m.xn;
				if (dl.attn_conv_proj.valid()) {
					rc = quant_reg_.encode_matmul(
						enc, m.xn, 0u, B, dl.attn_conv_proj, nil,
						dummy_buf_, m.craw, matmul_path_);
					if (rc == 0)
						encode_d2_causal_conv(enc, m.xn, dl.attn_conv_base,
						                      0u, m.xc);
					attn_in = m.xc;
				}
				if (rc == 0)
					rc = quant_reg_.encode_matmul(
						enc, attn_in, 0u, B, dl.q_proj, dl.q_bias,
						dummy_buf_, m.q, matmul_path_);
				if (rc == 0)
					rc = quant_reg_.encode_matmul(
						enc, attn_in, 0u, B, dl.k_proj, dl.k_bias,
						dummy_buf_, m.k, matmul_path_);
				if (rc == 0)
					rc = quant_reg_.encode_matmul(
						enc, attn_in, 0u, B, dl.v_proj, dl.v_bias,
						dummy_buf_, m.v, matmul_path_);
				if (rc != 0)
					break;
				encode_d2_head_norm_rope(enc, m.q, dl.q_norm_w, B, m.n_head, pos);
				encode_d2_head_norm_rope(enc, m.k, dl.k_norm_w, B, m.n_kv, pos);

				Dflash2SwGqaAttnParams ap{};
				ap.block_rows = B;
				ap.n_head = m.n_head;
				ap.n_kv = m.n_kv;
				ap.head_dim = m.head_dim;
				ap.win_start = win_start;
				ap.win_len = win_len;
				ap.kv_cap = m.kv_cap;
				ap.sliding_window = sw;
				ap.is_causal = is_causal;
				const NSUInteger tg_bytes = static_cast<NSUInteger>(
					align16(static_cast<size_t>(win_len + B) * sizeof(float)));
				[enc setComputePipelineState:pso_d2_attn_];
				[enc setBuffer:m.q offset:0 atIndex:0];
				[enc setBuffer:m.k offset:0 atIndex:1];
				[enc setBuffer:m.v offset:0 atIndex:2];
				[enc setBuffer:dl.ring_k offset:0 atIndex:3];
				[enc setBuffer:dl.ring_v offset:0 atIndex:4];
				[enc setBuffer:m.attn offset:0 atIndex:5];
				[enc setBytes:&ap length:sizeof(ap) atIndex:6];
				[enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
				[enc dispatchThreadgroups:MTLSizeMake(m.n_head, B, 1u)
					threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

				rc = quant_reg_.encode_matmul(enc, m.attn, 0u, B, dl.o_proj,
				                              dl.o_bias, dummy_buf_, m.proj,
				                              matmul_path_);
				if (rc != 0)
					break;
				id<MTLBuffer> delta = m.proj;
				if (dl.attn_conv_proj.valid()) {
					encode_d2_causal_conv(enc, m.proj, dl.attn_conv_base, 1u,
					                      m.conv);
					delta = m.conv;
				}
				encode_add_residual(enc, m.x, delta, B * H);

				encode_rmsnorm(enc, m.x, 0u, dl.post_ln_w, m.xn, B, H, eps);
				id<MTLBuffer> mlp_in = m.xn;
				if (dl.mlp_conv_proj.valid()) {
					rc = quant_reg_.encode_matmul(
						enc, m.xn, 0u, B, dl.mlp_conv_proj, nil, dummy_buf_,
						m.craw, matmul_path_);
					if (rc == 0)
						encode_d2_causal_conv(enc, m.xn, dl.mlp_conv_base,
						                      0u, m.xc);
					mlp_in = m.xc;
				}
				if (rc == 0)
					rc = quant_reg_.encode_matmul(enc, mlp_in, 0u, B,
					                              dl.gate_proj, nil, dummy_buf_,
					                              m.gate, matmul_path_);
				if (rc == 0)
					rc = quant_reg_.encode_matmul(enc, mlp_in, 0u, B,
					                              dl.up_proj, nil, dummy_buf_,
					                              m.up, matmul_path_);
				if (rc != 0)
					break;
				{
					ElemParams ep{B * m.I};
					[enc setComputePipelineState:pso_swiglu_];
					[enc setBuffer:m.gate offset:0 atIndex:0];
					[enc setBuffer:m.up offset:0 atIndex:1];
					[enc setBuffer:m.gate offset:0 atIndex:2];
					[enc setBytes:&ep length:sizeof(ep) atIndex:3];
					dispatch_1d(enc, pso_swiglu_, B * m.I);
				}
				rc = quant_reg_.encode_matmul(enc, m.gate, 0u, B, dl.down_proj, nil,
				                              dummy_buf_, m.proj, matmul_path_);
				if (rc != 0)
					break;
				delta = m.proj;
				if (dl.mlp_conv_proj.valid()) {
					encode_d2_causal_conv(enc, m.proj, dl.mlp_conv_base, 1u,
					                      m.conv);
					delta = m.conv;
				}
				encode_add_residual(enc, m.x, delta, B * H);
			}

			if (rc == 0) {
				encode_rmsnorm(enc, m.x, 0u, m.norm_w, m.out_h, B, H, eps);
				const size_t draft_off = static_cast<size_t>(H) * sizeof(float);
				if (m.head_2b) {
					HeadScreenDraft2bParams hp{};
					hp.V = V;
					hp.K = H;
					[enc setComputePipelineState:pso_head_screen_draft_2b_];
					[enc setBuffer:m.out_h
						 offset:static_cast<NSUInteger>(draft_off)
						atIndex:0];
					[enc setBuffer:m.head_codes2 offset:0 atIndex:1];
					[enc setBuffer:m.head_scales2 offset:0 atIndex:2];
					[enc setBuffer:m.logits offset:0 atIndex:3];
					[enc setBytes:&hp length:sizeof(hp) atIndex:4];
					[enc dispatchThreadgroups:
							MTLSizeMake((V + kHeadScreenBlockRows -
					                             1u) / kHeadScreenBlockRows,
					                            nd, 1u)
						threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
				} else {
					rc = quant_reg_.encode_matmul(
						enc, m.out_h, draft_off, nd,
						m.own_head ? m.head : lm_head_, nil, dummy_buf_,
						m.logits, matmul_path_);
				}
				if (rc == 0 && m.has_selector) {
					rc = quant_reg_.encode_matmul(enc, m.out_h, draft_off, nd,
					                              m.sel_proj, nil, dummy_buf_,
					                              m.proj_h, matmul_path_);
				}
				if (rc == 0) {
					Dflash2SelectorTopkParams tp{};
					tp.V = V;
					tp.K = m.topk;
					[enc setComputePipelineState:pso_d2_topk_];
					[enc setBuffer:m.logits offset:0 atIndex:0];
					[enc setBuffer:m.topk_ids offset:0 atIndex:1];
					[enc setBuffer:m.topk_unary offset:0 atIndex:2];
					[enc setBuffer:m.out_tok offset:0 atIndex:3];
					[enc setBytes:&tp length:sizeof(tp) atIndex:4];
					[enc dispatchThreadgroups:MTLSizeMake(nd, 1u, 1u)
						threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
				}
				if (rc == 0 && m.has_selector) {
					Dflash2SelectorGreedyParams gp{};
					gp.anchor_token = static_cast<uint32_t>(anchor_token);
					gp.n_draft = nd;
					gp.K = m.topk;
					gp.R = m.R;
					[enc setComputePipelineState:pso_d2_greedy_];
					[enc setBuffer:m.topk_ids offset:0 atIndex:0];
					[enc setBuffer:m.topk_unary offset:0 atIndex:1];
					[enc setBuffer:m.proj_h offset:0 atIndex:2];
					[enc setBuffer:m.pred_cb offset:0 atIndex:3];
					[enc setBuffer:m.succ_cb offset:0 atIndex:4];
					[enc setBuffer:m.out_tok offset:0 atIndex:5];
					[enc setBytes:&gp length:sizeof(gp) atIndex:6];
					[enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
						threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
				}
			}

			[enc endEncoding];
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			rc = commit_and_wait(cb);
			if (rc != 0)
				return rc;
		}

		m.host_out_tok.assign(nd, 0);
		std::memcpy(m.host_out_tok.data(), [m.out_tok contents],
		            static_cast<size_t>(nd) * sizeof(int32_t));
		if (logits_out != nullptr) {
			const size_t n_floats = static_cast<size_t>(nd) * V;
			logits_out->assign(n_floats, 0.0f);
			std::memcpy(logits_out->data(), [m.logits contents],
			            n_floats * sizeof(float));
		}
		return 0;
	}

	/* Cinder Scope capture context & transient split-MoE pre-hidden state */
	const scope::ScopePlan                *scope_plan_    = nullptr;
	scope::ScopeStepCapture               *scope_capture_ = nullptr;
	std::vector<const scope::ScopePlan *>  scope_batch_plans_;
	std::vector<scope::ScopeStepCapture *> scope_batch_captures_;
	bool                                   split_batched_ = false;
	uint32_t                               split_pos_     = 0u;
	std::vector<BatchItem>                 split_batch_items_;
	std::vector<float>                     split_pre_hidden_;
};

} /* anonymous namespace */

std::unique_ptr<ComputeBackend> create_metal_backend(macrdna_metal_ctx_t *mctx)
{
	auto backend = std::make_unique<MetalBackend>();
	if (backend->init(mctx) != 0)
		return nullptr;
	return backend;
}

} /* namespace cinder */
