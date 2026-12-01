/*
 * Cinder Stage 2b.1 / 2b.2: engine/backend_metal.mm
 *
 * Apple Silicon Metal 4 ComputeBackend implementation (-fno-objc-arc, explicit
 * @autoreleasepool, manual retain/release) matching CpuRefBackend across:
 *   - Llama, Qwen2, Qwen3 (full GQA attention)
 *   - Qwen3.5 / Qwen3.6 (hybrid Gated DeltaNet linear + gated full attention)
 *   - Qwen3.5 / Qwen3.6 MoE (qwen35moe: top-K routed experts + gated shared expert + expert-split)
 *   - Qwen3.8-Flash-Next (qwen4exp: mHC + QSA sparse indexer + lazy-mmap PLE + GDN sigmoid + MoE + MTP)
 *   - GGML types: F32, F16, BF16, Q4_0, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL
 *   - Zero-replay per-token recurrent state ring (DeltaNet + PLE)
 *   - Zero-copy Stage 2a cinder_metal_buf_t hidden, state, expert-split & MTP transfers
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend.h"
#include "ggml_dequant.h"
#include "kernels/metal_params.h"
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
#include <mach-o/dyld.h>
#include <memory>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace cinder {
namespace {

const TensorView *find_tensor_any(const ModelStore &gguf,
				  const std::string &prefix,
				  std::initializer_list<const char *> suffixes)
{
	for (const char *sfx : suffixes) {
		if (const TensorView *tv = gguf.find_tensor(prefix + sfx))
			return tv;
	}
	return nullptr;
}

inline size_t align16(size_t n)
{
	return (n + 15u) & ~size_t{15u};
}

inline uint64_t kv_pool_row_offset(uint32_t phys_blk,
				   uint32_t kvh,
				   uint32_t off_in_blk,
				   uint32_t n_kv_heads,
				   size_t row_bytes)
{
	return (static_cast<uint64_t>(phys_blk) * n_kv_heads + kvh) *
		       (static_cast<uint64_t>(kKvBlockSize) * row_bytes) +
	       static_cast<uint64_t>(off_in_blk) * row_bytes;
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

std::string executable_dir()
{
	uint32_t sz = 0u;
	(void)_NSGetExecutablePath(nullptr, &sz);
	if (sz == 0u)
		return {};
	std::string buf(sz, '\0');
	if (_NSGetExecutablePath(buf.data(), &sz) != 0)
		return {};
	buf.resize(std::strlen(buf.c_str()));
	char resolved[PATH_MAX];
	if (::realpath(buf.c_str(), resolved) != nullptr)
		buf = resolved;
	const size_t slash = buf.find_last_of('/');
	return (slash != std::string::npos) ? buf.substr(0, slash) : std::string{};
}

std::string inline_metal_params_if_needed(const std::string &src, const std::string &source_path)
{
	const std::string needle = "#include \"metal_params.h\"";
	const size_t pos = src.find(needle);
	if (pos == std::string::npos)
		return src;
	const size_t slash = source_path.find_last_of('/');
	const std::string params_path =
		(slash != std::string::npos)
			? (source_path.substr(0, slash) + "/metal_params.h")
			: std::string("metal_params.h");
	std::string hdr;
	if (!read_file_to_string(params_path, hdr))
		return src;
	std::string merged;
	merged.reserve(src.size() + hdr.size());
	merged.append(src, 0, pos);
	merged.append(hdr);
	merged.append(src, pos + needle.size(), std::string::npos);
	return merged;
}

bool ends_with(const std::string &s, const char *suffix)
{
	const size_t n = std::strlen(suffix);
	return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

/* -------------------------------------------------------------------------- */
/* Metal weight & state structs                                               */
/* -------------------------------------------------------------------------- */

struct MetalWeight {
	id<MTLBuffer> buf       = nil;
	GgmlType      type      = GgmlType::Unknown;
	uint32_t      K         = 0u;
	uint32_t      R         = 0u;
	uint32_t      row_bytes = 0u;
};

struct MetalExpertWeight {
	id<MTLBuffer> buf           = nil;
	GgmlType      type          = GgmlType::Unknown;
	uint32_t      K             = 0u;
	uint32_t      R             = 0u;
	uint32_t      row_bytes     = 0u;
	uint32_t      n_experts     = 0u;
	uint64_t      expert_stride = 0u;
};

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

struct MetalLayerWeights {
	LayerKind kind = LayerKind::FullAttention;

	id<MTLBuffer>   attn_norm_w = nil;
	id<MTLBuffer>   ffn_norm_w  = nil;
	MetalMhcWeights hc_attn;
	MetalMhcWeights hc_ffn;

	/* FullAttention */
	MetalWeight   attn_q;
	MetalWeight   attn_k;
	MetalWeight   attn_v;
	MetalWeight   attn_output;
	id<MTLBuffer> attn_q_bias      = nil;
	id<MTLBuffer> attn_k_bias      = nil;
	id<MTLBuffer> attn_v_bias      = nil;
	id<MTLBuffer> attn_output_bias = nil;
	id<MTLBuffer> attn_q_norm_w    = nil;
	id<MTLBuffer> attn_k_norm_w    = nil;
	bool          has_output_gate  = false;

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

struct MetalLayerState {
	/* FullAttention head-major paged KV pools: [num_blocks, n_kv_heads, 16, row_bytes] */
	id<MTLBuffer> k_pool       = nil;
	id<MTLBuffer> v_pool       = nil;
	size_t        k_pool_bytes = 0u;
	size_t        v_pool_bytes = 0u;

	/* Contiguous FP16 KV cache (used ONLY by slot-0-only mtp_state_) */
	id<MTLBuffer> k_cache  = nil;
	id<MTLBuffer> v_cache  = nil;
	size_t        kv_bytes = 0u;

	/* QSA Sparse Indexer FP32 caches */
	id<MTLBuffer> idx_k_raw        = nil;
	id<MTLBuffer> idx_k_pool       = nil;
	size_t        idx_k_raw_bytes  = 0u;
	size_t        idx_k_pool_bytes = 0u;

	/* LinearAttention FP32 recurrent states + 1-slot snapshot + K+1 history ring */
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

class MetalBackend final : public ComputeBackend {
public:
	MetalBackend() = default;

	~MetalBackend() override
	{
		(void)sync();
		@autoreleasepool {
			clear_state();
			clear_scratch();
			clear_weights();
			release_buf(dummy_buf_);
			release_pipelines();
			if (library_ != nil) {
				[library_ release];
				library_ = nil;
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
			cinder_metal_ctx_destroy(mctx_);
			mctx_ = nullptr;
		}
	}

	int init(cinder_metal_ctx_t *mctx)
	{
		if (mctx) {
			mctx_      = mctx;
			owns_mctx_ = false;
		} else {
			int rc = cinder_metal_ctx_create(&mctx_);
			if (rc != 0 || !mctx_)
				return rc != 0 ? rc : -ENODEV;
			owns_mctx_ = true;
		}

		struct cinder_metal_device_info dinfo;
		std::memset(&dinfo, 0, sizeof(dinfo));
		if (cinder_metal_get_device_info(mctx_, &dinfo) == 0 && dinfo.name[0] != '\0')
			device_name_ = dinfo.name;
		else
			device_name_ = "Apple Silicon Metal";

		void *raw_dev   = cinder_metal_ctx_mtl_device(mctx_);
		void *raw_queue = cinder_metal_ctx_mtl_queue(mctx_);
		if (!raw_dev || !raw_queue)
			return -ENODEV;

		int rc = 0;
		@autoreleasepool {
			device_ = [static_cast<id<MTLDevice>>(raw_dev) retain];
			queue_  = [static_cast<id<MTLCommandQueue>>(raw_queue) retain];

			dummy_buf_ = [device_ newBufferWithLength:64u
							  options:MTLResourceStorageModeShared];
			if (dummy_buf_ == nil)
				return -ENOMEM;
			std::memset([dummy_buf_ contents], 0, 64u);

			rc = compile_pipelines();
		}
		return rc;
	}

	BackendKind kind() const override { return BackendKind::Metal; }
	std::string device_name() const override { return device_name_; }

	int load_model(const ModelStore &gguf,
		       const ModelConfig &cfg,
		       uint32_t layer_start,
		       uint32_t layer_end,
		       bool load_embed,
		       bool load_head,
		       const ExpertSlice &slice = {}) override
	{
		if (layer_start > layer_end || layer_end > cfg.n_layers)
			return -EINVAL;
		if (cfg.d_model == 0u || cfg.vocab_size == 0u)
			return -EINVAL;
		if (slice.experts_only && !cfg.is_moe())
			return -EINVAL;
		const uint32_t req_exp_start = cfg.is_moe() ? std::min(slice.exp_start, cfg.n_experts) : 0u;
		const uint32_t req_exp_end   = cfg.is_moe() ? std::min(slice.exp_end, cfg.n_experts) : 0u;
		if (req_exp_end < req_exp_start)
			return -EINVAL;

		(void)sync();

		active_store_ = &gguf;
		struct StoreGuard {
			const ModelStore *&s;
			std::vector<uint8_t> &sc;
			~StoreGuard() { s = nullptr; sc.clear(); sc.shrink_to_fit(); }
		} store_guard{active_store_, upload_scratch_};

		int rc = 0;
		@autoreleasepool {
			clear_state();
			clear_scratch();
			clear_weights();

			cfg_             = cfg;
			layer_start_     = layer_start;
			layer_end_       = layer_end;
			experts_only_    = slice.experts_only;
			exp_start_       = req_exp_start;
			exp_end_         = req_exp_end;

			const bool need_embed = (!experts_only_ && load_embed) || slice.load_mtp;
			const bool need_head  = (!experts_only_ && load_head)  || slice.load_mtp;
			has_embed_       = need_embed;
			has_head_        = need_head;
			max_seq_len_     = 0u;
			has_any_full_    = false;
			has_any_linear_  = false;
			has_any_gate_    = false;
			has_any_moe_     = false;
			has_any_shexp_   = false;
			has_any_qsa_     = false;
			has_any_ple_     = false;
			max_hc_low_rank_ = cfg_.hc_low_rank;
			min_qsa_kpool_   = 0u;
			max_d_ff_        = 0u;
			max_d_ff_shared_ = 0u;

			if (need_embed) {
				const TensorView *emb = gguf.find_tensor("token_embd.weight");
				rc = validate_matrix_tensor(emb, cfg_.d_model, cfg_.vocab_size);
				if (rc != 0) {
					rc = emb ? rc : -ENOENT;
					goto fail;
				}
				rc = upload_matrix_weight(*emb, token_embd_);
				if (rc != 0)
					goto fail;
			}

			if (need_head) {
				bool loaded_head_norm = false;
				if (cfg_.has_mhc()) {
					rc = load_mhc_block(gguf, "", "output_hc_", false, hc_head_);
					if (rc == -ENOENT)
						rc = load_mhc_block(gguf, "", "hc_head_", false, hc_head_);
					if (rc == 0 && hc_head_.valid) {
						loaded_head_norm = true;
						if (hc_head_.low_rank > max_hc_low_rank_)
							max_hc_low_rank_ = hc_head_.low_rank;
					} else if (rc != -ENOENT) {
						goto fail;
					}
				}
				if (!loaded_head_norm) {
					const TensorView *onorm = gguf.find_tensor("output_norm.weight");
					if (!onorm && !slice.load_mtp) {
						rc = -ENOENT;
						goto fail;
					}
					if (onorm) {
						rc = upload_f32_tensor(onorm, cfg_.d_model, output_norm_w_);
						if (rc != 0)
							goto fail;
					}
				}

				const TensorView *head = gguf.find_tensor("output.weight");
				bool tied_to_embed = false;
				if (!head && cfg_.tied_embeddings) {
					head = gguf.find_tensor("token_embd.weight");
					tied_to_embed = (head != nullptr && need_embed &&
							 token_embd_.buf != nil);
				}
				if (!head) {
					rc = -ENOENT;
					goto fail;
				}
				rc = validate_matrix_tensor(head, cfg_.d_model, cfg_.vocab_size);
				if (rc != 0)
					goto fail;

				if (tied_to_embed) {
					lm_head_ = token_embd_;
					[lm_head_.buf retain];
				} else {
					rc = upload_matrix_weight(*head, lm_head_);
					if (rc != 0)
						goto fail;
				}
			}

			/* Lazy mmap-backed PLE table on host (NEVER uploaded to Metal VRAM) */
			if (!experts_only_ && cfg_.has_ple()) {
				bool owns_ple = false;
				for (uint32_t l = layer_start_; l < layer_end_; l++) {
					if (cfg_.is_ple_layer(l)) {
						owns_ple = true;
						break;
					}
				}
				if (owns_ple) {
					const TensorView *ple_t = find_tensor_any(gguf, "", {
						"per_layer_token_embd.weight",
						"per_layer_tok_embd.weight",
					});
					if (!ple_t || !ple_t->data || ple_t->ndims < 2u ||
					    !ggml_type_supported(ple_t->type) ||
					    ple_t->dims[0] != cfg_.ple_head_dim) {
						rc = ple_t ? -EINVAL : -ENOENT;
						goto fail;
					}
					const size_t rb = ggml_row_nbytes(ple_t->type, ple_t->dims[0]);
					const uint64_t rows = ple_t->dims[1];
					uint64_t total_b = 0u;
					if (rb == 0u ||
					    __builtin_mul_overflow(rows, static_cast<uint64_t>(rb), &total_b) ||
					    total_b > ple_t->nbytes) {
						rc = -EINVAL;
						goto fail;
					}
					ple_table_data_      = ple_t->data;
					ple_table_type_      = ple_t->type;
					ple_table_row_bytes_ = static_cast<uint32_t>(rb);
					ple_table_rows_      = rows;

					ple_table_scale_ = 1.0f;
					if (const TensorView *ps = find_tensor_any(gguf, "", {
						"per_layer_token_embd.scale",
						"per_layer_tok_embd.scale",
					})) {
						std::vector<float> sv;
						if (load_tensor_f32_store(ps, sv) != 0 || sv.empty()) {
							rc = -EINVAL;
							goto fail;
						}
						ple_table_scale_ = sv[0];
					}
				}
			}

			layers_.resize(layer_end_ - layer_start_);
			for (uint32_t l = layer_start_; l < layer_end_; l++) {
				rc = load_layer(gguf, l, "blk." + std::to_string(l) + ".",
						experts_only_, exp_start_, exp_end_,
						layers_[l - layer_start_]);
				if (rc != 0)
					goto fail;
			}

			if (slice.load_mtp) {
				rc = load_mtp_block(gguf);
				if (rc != 0)
					goto fail;
			}

			{
				const NSUInteger max_tg_mem = [device_ maxThreadgroupMemoryLength];
				if (has_any_full_) {
					const size_t attn_dyn = align16(4u * static_cast<size_t>(cfg_.head_dim) * sizeof(float));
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
					const size_t attn_tg = attn_dyn + attn_static;
					if (attn_tg > static_cast<size_t>(max_tg_mem)) {
						std::fprintf(stderr,
							     "MetalBackend: head_dim=%u requires %zu B threadgroup memory (max %zu B)\n",
							     cfg_.head_dim, attn_tg, static_cast<size_t>(max_tg_mem));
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

			return 0;

		fail:
			clear_weights();
			return rc;
		}
	}

	int alloc_state(uint32_t max_seq_len) override
	{
		return alloc_state_slots(max_seq_len, 1u);
	}

	int alloc_state_slots(uint32_t max_seq_len, uint32_t max_slots) override
	{
		KvPoolConfig cfg{};
		cfg.max_seq_len    = max_seq_len;
		cfg.max_slots      = max_slots;
		cfg.kv_pool_tokens = 0u;
		cfg.kv_type_k      = KvCacheType::F16;
		cfg.kv_type_v      = KvCacheType::F16;
		return alloc_state_paged(cfg);
	}

	int alloc_state_paged(const KvPoolConfig &cfg) override
	{
		if (cfg.max_seq_len == 0u || cfg.max_slots == 0u || cfg.max_slots > kMaxBatchSlots)
			return -EINVAL;
		if (!kv_type_is_valid(cfg.kv_type_k) || !kv_type_is_valid(cfg.kv_type_v))
			return -EINVAL;

		bool owns_full_attn = false;
		if (!experts_only_) {
			for (const auto &lw : layers_) {
				if (lw.kind == LayerKind::FullAttention) {
					owns_full_attn = true;
					break;
				}
			}
		}

		if (!experts_only_ && (owns_full_attn || cfg_.head_dim > 0u)) {
			if (!kv_type_valid_for_head_dim(cfg.kv_type_k, cfg_.head_dim) ||
			    !kv_type_valid_for_head_dim(cfg.kv_type_v, cfg_.head_dim))
				return -EINVAL;
		}

		const size_t k_rb = (cfg_.head_dim > 0u) ? kv_row_bytes(cfg.kv_type_k, cfg_.head_dim) : 0u;
		const size_t v_rb = (cfg_.head_dim > 0u) ? kv_row_bytes(cfg.kv_type_v, cfg_.head_dim) : 0u;

		KvBlockPool new_pool;
		size_t k_pool_bytes = 0u;
		size_t v_pool_bytes = 0u;
		uint32_t splitk_cap_items = 0u;
		size_t splitk_o_bytes = 0u;
		size_t splitk_ml_bytes = 0u;
		if (owns_full_attn) {
			const uint32_t num_blocks = KvBlockPool::default_pool_blocks(
				cfg.max_slots, cfg.max_seq_len, cfg.kv_pool_tokens);
			if (num_blocks == 0u)
				return -EINVAL;

			uint64_t bh = 0u, bht = 0u, kb = 0u, vb = 0u;
			if (__builtin_mul_overflow(static_cast<uint64_t>(num_blocks),
						   static_cast<uint64_t>(cfg_.n_kv_heads), &bh) ||
			    __builtin_mul_overflow(bh, static_cast<uint64_t>(kKvBlockSize), &bht) ||
			    __builtin_mul_overflow(bht, static_cast<uint64_t>(k_rb), &kb) ||
			    __builtin_mul_overflow(bht, static_cast<uint64_t>(v_rb), &vb) ||
			    kb > std::numeric_limits<size_t>::max() ||
			    vb > std::numeric_limits<size_t>::max())
				return -EINVAL;
			k_pool_bytes = static_cast<size_t>(kb);
			v_pool_bytes = static_cast<size_t>(vb);

			int prc = new_pool.init(cfg.max_slots, cfg.max_seq_len, num_blocks,
						cfg.kv_type_k, cfg.kv_type_v);
			if (prc != 0)
				return prc;

			const uint32_t nh_safe = std::max<uint32_t>(1u, cfg_.n_heads);
			splitk_cap_items = std::max(
				cfg.max_slots, (kMetalTargetWg + nh_safe - 1u) / nh_safe);
			uint64_t sk_base = 0u, sk_o = 0u, sk_ml = 0u;
			if (__builtin_mul_overflow(static_cast<uint64_t>(splitk_cap_items),
						   static_cast<uint64_t>(cfg_.n_heads), &sk_base) ||
			    __builtin_mul_overflow(sk_base, static_cast<uint64_t>(kMaxSplitK), &sk_base) ||
			    __builtin_mul_overflow(sk_base,
						   static_cast<uint64_t>(cfg_.head_dim) * sizeof(float), &sk_o) ||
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
			max_seq_len_   = cfg.max_seq_len;
			max_slots_     = cfg.max_slots;
			has_paged_kv_  = owns_full_attn;
			kv_type_k_     = cfg.kv_type_k;
			kv_type_v_     = cfg.kv_type_v;
			k_row_bytes_   = k_rb;
			v_row_bytes_   = v_rb;
			kv_pool_       = std::move(new_pool);

			if (has_paged_kv_) {
				const size_t bt_bytes = kv_pool_.block_table_count() * sizeof(uint32_t);
				block_table_buf_ = alloc_shared_buf(bt_bytes);
				if (block_table_buf_ == nil) {
					clear_state();
					return -ENOMEM;
				}
				if (bt_bytes > 0u) {
					std::memcpy([block_table_buf_ contents],
						    kv_pool_.block_table_data(), bt_bytes);
				}
				splitk_o_buf_  = alloc_zero_buf(splitk_o_bytes);
				splitk_ml_buf_ = alloc_zero_buf(splitk_ml_bytes);
				if (splitk_o_buf_ == nil || splitk_ml_buf_ == nil) {
					clear_state();
					return -ENOMEM;
				}
				splitk_cap_items_ = splitk_cap_items;
			}

			if (cfg_.has_ple() && !experts_only_) {
				const int32_t fill_tok = (cfg_.ple_eos_token_id >= 0) ? cfg_.ple_eos_token_id : 0;
				ple_token_history_slots_.assign(max_slots_,
								std::vector<int32_t>(max_seq_len_, fill_tok));
			}

			states_.resize(layers_.size());
			if (!experts_only_) {
				for (size_t idx = 0; idx < layers_.size(); idx++) {
					int rc = alloc_layer_state(layers_[idx], states_[idx],
								   max_seq_len_, max_slots_,
								   /*is_paged=*/true,
								   k_pool_bytes, v_pool_bytes);
					if (rc != 0) {
						clear_state();
						return rc;
					}
				}
			}

			if (mtp_.loaded) {
				int rc = alloc_layer_state(mtp_.layer, mtp_state_,
							   max_seq_len_, 1u,
							   /*is_paged=*/false, 0u, 0u);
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

	bool can_reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) const override
	{
		if (n_items == 0u || experts_only_ || !has_paged_kv_)
			return true;
		return kv_pool_.can_ensure_batch_blocks(items, n_items);
	}

	int reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) override
	{
		if (n_items == 0u)
			return 0;
		if (experts_only_ || !has_paged_kv_)
			return 0;
		return kv_pool_.ensure_batch_blocks(items, n_items);
	}

	uint32_t count_matching_prefix_blocks(const int32_t *token_ids, uint32_t n_tokens) const override
	{
		if (experts_only_ || !has_paged_kv_ || !token_ids || n_tokens == 0u)
			return 0u;
		return kv_pool_.count_matching_prefix_blocks(token_ids, n_tokens);
	}

	int match_and_pin_prefix_blocks(uint32_t slot_id,
					const int32_t *token_ids,
					uint32_t n_tokens,
					uint32_t &matched_tokens_out) override
	{
		matched_tokens_out = 0u;
		if (slot_id >= max_slots_)
			return -EINVAL;
		if (n_tokens > 0u && !token_ids)
			return -EINVAL;
		if (experts_only_ || !has_paged_kv_)
			return 0;
		matched_tokens_out = kv_pool_.match_and_pin_prefix(slot_id, token_ids, n_tokens);
		return 0;
	}

	int commit_full_kv_blocks(uint32_t slot_id,
				  const int32_t *all_token_ids,
				  uint32_t pos_start,
				  uint32_t n_tokens) override
	{
		if (slot_id >= max_slots_)
			return -EINVAL;
		if (n_tokens == 0u || experts_only_ || !has_paged_kv_)
			return 0;
		if (!all_token_ids || pos_start > max_seq_len_ || n_tokens > max_seq_len_ - pos_start)
			return -EINVAL;
		kv_pool_.commit_full_blocks(slot_id, all_token_ids, pos_start, n_tokens);
		return 0;
	}

	void truncate_slot_kv_blocks(uint32_t slot_id, uint32_t keep_blocks) override
	{
		if (experts_only_ || !has_paged_kv_ || slot_id >= max_slots_)
			return;
		kv_pool_.truncate_slot(slot_id, keep_blocks);
	}

	KvPoolStats kv_pool_stats() const override
	{
		if (experts_only_ || !has_paged_kv_)
			return KvPoolStats{};
		return kv_pool_.stats();
	}

	uint32_t max_slots() const override { return max_slots_ > 0u ? max_slots_ : 1u; }

	void reset_slot(uint32_t slot_id) override
	{
		if (slot_id >= max_slots_)
			return;
		(void)sync();
		if (has_paged_kv_)
			kv_pool_.free_slot(slot_id);
		@autoreleasepool {
			reset_slot_locked(slot_id);
		}
	}

	void reset_state() override
	{
		(void)sync();
		if (has_paged_kv_)
			kv_pool_.reset_all();
		@autoreleasepool {
			for (uint32_t s = 0u; s < max_slots(); s++)
				reset_slot_locked(s);
		}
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
		if (!has_any_linear_ && !has_any_ple_)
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
			[cb commit];
			track_cb(cb);
		}
		return 0;
	}

	int set_ple_tokens(const int32_t *token_ids, uint32_t pos, uint32_t n_tokens) override
	{
		return set_ple_tokens_slot(0u, token_ids, pos, n_tokens);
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
		if (!cfg_.has_ple() || experts_only_ || !has_any_ple_)
			return 0;
		if (slot_id >= max_slots_ || max_seq_len_ == 0u ||
		    pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;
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
		if (!cfg_.has_ple() || experts_only_ || !has_any_ple_)
			return 0;
		if (max_slots_ == 0u || max_seq_len_ == 0u)
			return -EINVAL;
		int vrc = validate_batch_items(items, n_items, max_slots(), max_seq_len_,
					       /*require_unique_slots=*/false);
		if (vrc != 0)
			return vrc;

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
		if (!ple_table_data_ || ple_table_rows_ == 0u) {
			std::memset(dst_all, 0, total_floats * sizeof(float));
			return 0;
		}

		for (size_t pl_idx = 0; pl_idx < n_ple_layers; pl_idx++) {
			float *layer_dst = dst_all + pl_idx * static_cast<size_t>(scratch_tokens_) * emb_dim;
			for (uint32_t t = 0; t < n_items; t++) {
				const auto &hist = ple_token_history_slots_[items[t].slot_id];
				const uint32_t p = items[t].pos;
				float *tok_dst = layer_dst + static_cast<size_t>(t) * emb_dim;
				rc = gather_ple_ngram_embeddings(cfg_, hist, p, 1u,
								 pl_idx, ple_table_type_, ple_table_data_,
								 ple_table_rows_, ple_table_row_bytes_,
								 ple_table_scale_, tok_dst);
				if (rc != 0)
					return rc;
			}
		}

		return 0;
	}

	int embed_tokens(const int32_t *token_ids, uint32_t n_tokens) override
	{
		if (!has_embed_ || !token_ids || n_tokens == 0u || token_embd_.buf == nil)
			return -EINVAL;

		for (uint32_t t = 0; t < n_tokens; t++) {
			int32_t id = token_ids[t];
			if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size)
				return -EINVAL;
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
			if (!use_inline_bytes)
				std::memcpy([token_ids_buf_ contents], token_ids, ids_bytes);

			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;

			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			EmbedParams p{};
			p.n_tokens  = n_tokens;
			p.d_model   = cfg_.d_model;
			p.row_bytes = token_embd_.row_bytes;
			p.ggml_type = static_cast<uint32_t>(token_embd_.type);

			id<MTLBuffer> embed_dst = cfg_.has_mhc() ? x_norm_buf_ : hidden_buf_;

			[enc setComputePipelineState:pso_embed_];
			[enc setBuffer:token_embd_.buf offset:0 atIndex:0];
			if (use_inline_bytes)
				[enc setBytes:token_ids length:static_cast<NSUInteger>(ids_bytes) atIndex:1];
			else
				[enc setBuffer:token_ids_buf_ offset:0 atIndex:1];
			[enc setBuffer:embed_dst offset:0 atIndex:2];
			[enc setBytes:&p length:sizeof(p) atIndex:3];

			[enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1u, 1u)
			    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

			if (cfg_.has_mhc()) {
				MhcBroadcastParams bp{n_tokens, cfg_.hc_mult, cfg_.d_model};
				[enc setComputePipelineState:pso_mhc_broadcast_];
				[enc setBuffer:embed_dst offset:0 atIndex:0];
				[enc setBuffer:hidden_buf_ offset:0 atIndex:1];
				[enc setBytes:&bp length:sizeof(bp) atIndex:2];
				dispatch_1d(enc, pso_mhc_broadcast_, n_tokens * cfg_.residual_dim());
			}

			[enc endEncoding];
			[cb commit];
			track_cb(cb);
		}
		last_hidden_tokens_ = n_tokens;
		h_nextn_tokens_ = 0u;
		return 0;
	}

	int run_layer_range(uint32_t layer_start,
			    uint32_t layer_end,
			    uint32_t pos,
			    uint32_t n_tokens) override
	{
		return run_layer_range_slot(layer_start, layer_end, 0u, pos, n_tokens);
	}

	int run_layer_range_slot(uint32_t layer_start,
				 uint32_t layer_end,
				 uint32_t slot_id,
				 uint32_t pos,
				 uint32_t n_tokens) override
	{
		if (experts_only_ || slot_id >= max_slots_)
			return -EINVAL;
		if (n_tokens == 0u || pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;
		if (static_cast<uint64_t>(n_tokens) * cfg_.d_model > std::numeric_limits<uint32_t>::max() ||
		    static_cast<uint64_t>(n_tokens) * cfg_.d_ff > std::numeric_limits<uint32_t>::max() ||
		    static_cast<uint64_t>(n_tokens) * cfg_.n_heads * cfg_.head_dim >
			    std::numeric_limits<uint32_t>::max())
			return -EINVAL;

		return run_layer_range_impl(layer_start, layer_end,
					    SlotBatchSpec::single(slot_id, pos, n_tokens));
	}

	int run_layer_range_batched(uint32_t layer_start,
				    uint32_t layer_end,
				    const BatchItem *items,
				    uint32_t n_items) override
	{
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

		return run_layer_range_impl(layer_start, layer_end,
					    SlotBatchSpec::batched(slot_ids, positions, n_items));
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

		if (has_paged_kv_ && range_has_full_attn(layer_start, layer_end)) {
			if (!spec_kv_writable(spec))
				return -EINVAL;
			int erc = ensure_spec_kv_blocks(spec);
			if (erc != 0)
				return erc;
			int brc = sync_block_tables();
			if (brc != 0)
				return brc;
		}

		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;

			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			for (uint32_t l = layer_start; l < layer_end; l++) {
				const size_t idx = l - layer_start_;
				encode_full_layer_impl(enc, layers_[idx], states_[idx], spec);
			}

			[enc endEncoding];
			[cb commit];
			track_cb(cb);
		}

		h_nextn_tokens_ = 0u;
		return 0;
	}

	int final_norm_and_lm_head(uint32_t n_tokens,
				   bool last_token_only,
				   float *logits_out) override
	{
		if (!has_head_ || !logits_out || n_tokens == 0u || lm_head_.buf == nil)
			return -EINVAL;
		if (!hc_head_.valid && output_norm_w_ == nil)
			return -EINVAL;
		if (scratch_tokens_ < n_tokens || hidden_buf_ == nil)
			return -EINVAL;

		const uint32_t first_t    = last_token_only ? (n_tokens - 1u) : 0u;
		const uint32_t out_tokens = last_token_only ? 1u : n_tokens;
		const uint64_t x_off64    = static_cast<uint64_t>(first_t) * cfg_.residual_dim();
		if (x_off64 > std::numeric_limits<uint32_t>::max())
			return -EINVAL;
		const size_t logits_bytes = static_cast<size_t>(out_tokens) *
					    cfg_.vocab_size * sizeof(float);

		int rc = ensure_logits_buf(logits_bytes);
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

	int write_hidden_to_shared(cinder_metal_buf_t *shared,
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

	int read_hidden_from_shared(cinder_metal_buf_t *shared,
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
		if (layer >= cfg_.n_layers)
			return 0u;
		size_t bytes = 0u;
		if (cfg_.layer_kind(layer) == LayerKind::FullAttention) {
			const size_t k_rb = (k_row_bytes_ > 0u)
						    ? k_row_bytes_
						    : kv_row_bytes(kv_type_k_, cfg_.head_dim);
			const size_t v_rb = (v_row_bytes_ > 0u)
						    ? v_row_bytes_
						    : kv_row_bytes(kv_type_v_, cfg_.head_dim);
			bytes += static_cast<size_t>(n_tokens) * cfg_.n_kv_heads * (k_rb + v_rb);
			if (cfg_.qsa_compress_ratio(layer) > 0u && cfg_.indexer_head_dim > 0u) {
				bytes += static_cast<size_t>(n_tokens) *
					 cfg_.indexer_head_dim * sizeof(float);
			}
		} else {
			const size_t conv_hist = (cfg_.ssm_conv_kernel > 1u)
						 ? static_cast<size_t>(cfg_.ssm_conv_kernel - 1u)
						 : 0u;
			const size_t conv_elems = static_cast<size_t>(cfg_.ssm_qkv_dim) * conv_hist;
			const size_t s_elems = static_cast<size_t>(cfg_.ssm_val_heads) *
					       cfg_.ssm_key_dim * cfg_.ssm_val_dim;
			bytes += (conv_elems + s_elems) * sizeof(float);
		}
		if (cfg_.is_ple_layer(layer) && cfg_.ple_conv_kernel > 1u) {
			const size_t idx = (layer >= layer_start_ && layer < layer_end_)
					   ? (layer - layer_start_) : SIZE_MAX;
			if (idx < states_.size() && states_[idx].ple_conv_bytes > 0u) {
				bytes += states_[idx].ple_conv_bytes;
			} else {
				const size_t dil = std::max<uint32_t>(1u, cfg_.ple_ngram_size);
				const size_t hist_len = static_cast<size_t>(cfg_.ple_conv_kernel - 1u) * dil;
				bytes += static_cast<size_t>(cfg_.residual_dim()) * hist_len * sizeof(float);
			}
		}
		return bytes;
	}

	int export_layer_state(uint32_t layer,
			       uint32_t pos_start,
			       uint32_t n_tokens,
			       cinder_metal_buf_t *shared,
			       size_t byte_offset) override
	{
		return transfer_layer_state(layer, pos_start, n_tokens, shared, byte_offset, true);
	}

	int import_layer_state(uint32_t layer,
			       uint32_t pos_start,
			       uint32_t n_tokens,
			       cinder_metal_buf_t *shared,
			       size_t byte_offset) override
	{
		return transfer_layer_state(layer, pos_start, n_tokens, shared, byte_offset, false);
	}

	int capture_state_snapshot(uint32_t seq_len,
				   uint32_t mtp_seq_len,
				   StateSnapshot &out) override
	{
		return capture_state_snapshot_slot(0u, seq_len, mtp_seq_len, out);
	}

	int capture_state_snapshot_slot(uint32_t slot_id,
					uint32_t seq_len,
					uint32_t mtp_seq_len,
					StateSnapshot &out) override
	{
		if (slot_id >= max_slots_ || seq_len > max_seq_len_ ||
		    (slot_id == 0u && mtp_seq_len > max_seq_len_))
			return -EINVAL;
		if (!experts_only_ && states_.size() != layers_.size())
			return -EINVAL;
		if (!experts_only_ && has_paged_kv_ && seq_len > 0u) {
			const uint32_t need_blks = KvBlockPool::blocks_for_tokens(seq_len);
			if (kv_pool_.slot_num_blocks(slot_id) < need_blks)
				return -EINVAL;
		}
		int rc = sync();
		if (rc != 0)
			return rc;

		const uint32_t eff_mtp = (slot_id == 0u && mtp_.loaded) ? mtp_seq_len : 0u;
		out = StateSnapshot{};
		out.seq_len     = seq_len;
		out.mtp_seq_len = eff_mtp;

		StateSnapshotHeader hdr{kSnapMagicMetal, 2u, layer_start_, layer_end_,
					seq_len, out.mtp_seq_len, mtp_.loaded ? 1u : 0u,
					experts_only_ ? 1u : 0u,
					static_cast<uint32_t>(kv_type_k_),
					static_cast<uint32_t>(kv_type_v_)};

		auto append_bytes = [&](const void *p, size_t n) {
			if (n == 0u || !p)
				return;
			size_t cur = out.payload.size();
			out.payload.resize(cur + n);
			std::memcpy(out.payload.data() + cur, p, n);
		};

		append_bytes(&hdr, sizeof(hdr));

		if (!experts_only_) {
			const uint32_t nkvh = cfg_.n_kv_heads;
			const size_t kv_stride_f16 = static_cast<size_t>(nkvh) * cfg_.head_dim;
			for (size_t i = 0; i < layers_.size(); i++) {
				const auto &lw = layers_[i];
				const auto &st = states_[i];
				if (lw.kind == LayerKind::FullAttention) {
					const size_t k_bytes = static_cast<size_t>(seq_len) * nkvh * k_row_bytes_;
					const size_t v_bytes = static_cast<size_t>(seq_len) * nkvh * v_row_bytes_;
					if (seq_len > 0u) {
						const auto *k_base = static_cast<const uint8_t *>([st.k_pool contents]);
						const auto *v_base = static_cast<const uint8_t *>([st.v_pool contents]);
						if (!k_base || !v_base)
							return -EIO;
						const size_t pay_base = out.payload.size();
						out.payload.resize(pay_base + k_bytes + v_bytes);
						uint8_t *dst_k = out.payload.data() + pay_base;
						uint8_t *dst_v = dst_k + k_bytes;
						for (uint32_t t = 0u; t < seq_len; t++) {
							const uint32_t phys = kv_pool_.lookup_block(
								slot_id, t >> kKvBlockShift);
							if (phys == kInvalidKvBlock)
								return -EINVAL;
							const uint32_t off_in_blk = t & (kKvBlockSize - 1u);
							for (uint32_t kvh = 0u; kvh < nkvh; kvh++) {
								const uint64_t k_off = kv_pool_row_offset(
									phys, kvh, off_in_blk, nkvh, k_row_bytes_);
								const uint64_t v_off = kv_pool_row_offset(
									phys, kvh, off_in_blk, nkvh, v_row_bytes_);
								std::memcpy(dst_k + (static_cast<size_t>(t) * nkvh + kvh) * k_row_bytes_,
									    k_base + k_off, k_row_bytes_);
								std::memcpy(dst_v + (static_cast<size_t>(t) * nkvh + kvh) * v_row_bytes_,
									    v_base + v_off, v_row_bytes_);
							}
						}
					}
					if (lw.has_qsa && st.idx_k_raw != nil && seq_len > 0u) {
						const size_t idx_bytes = static_cast<size_t>(seq_len) *
									 cfg_.indexer_head_dim * sizeof(float);
						append_bytes(slot_ptr(st.idx_k_raw, slot_id, st.idx_k_raw_bytes), idx_bytes);
					}
				} else {
					if (st.conv_bytes > 0u && st.conv_state != nil)
						append_bytes(slot_ptr(st.conv_state, slot_id, st.conv_bytes), st.conv_bytes);
					if (st.s_bytes > 0u && st.delta_s != nil)
						append_bytes(slot_ptr(st.delta_s, slot_id, st.s_bytes), st.s_bytes);
				}
				if (st.ple_conv_bytes > 0u && st.ple_conv_state != nil)
					append_bytes(slot_ptr(st.ple_conv_state, slot_id, st.ple_conv_bytes), st.ple_conv_bytes);
			}

			if (eff_mtp > 0u) {
				const size_t mtp_kv_bytes = static_cast<size_t>(eff_mtp) * kv_stride_f16 * sizeof(uint16_t);
				append_bytes([mtp_state_.k_cache contents], mtp_kv_bytes);
				append_bytes([mtp_state_.v_cache contents], mtp_kv_bytes);
			}

			if (cfg_.has_ple() && slot_id < ple_token_history_slots_.size() &&
			    seq_len > 0u && seq_len <= ple_token_history_slots_[slot_id].size()) {
				const auto &hist = ple_token_history_slots_[slot_id];
				out.ple_tail_tokens.assign(hist.begin(), hist.begin() + seq_len);
			}
		}
		return 0;
	}

	int restore_state_snapshot(const StateSnapshot &snap,
				   uint32_t restore_seq_len = 0u) override
	{
		return restore_state_snapshot_slot(0u, snap, restore_seq_len, 0u);
	}

	int restore_state_snapshot_slot(uint32_t slot_id,
					const StateSnapshot &snap,
					uint32_t restore_seq_len = 0u,
					uint32_t skip_kv_blocks = 0u) override
	{
		if (slot_id >= max_slots_)
			return -EINVAL;
		if (!experts_only_ && states_.size() != layers_.size())
			return -EINVAL;

		bool has_owned_recurrent = false;
		for (size_t i = 0; i < layers_.size(); i++) {
			if (layers_[i].kind == LayerKind::LinearAttention ||
			    states_[i].ple_conv_bytes > 0u) {
				has_owned_recurrent = true;
				break;
			}
		}

		StateSnapshotHeader hdr{};
		uint32_t copy_seq = 0u;
		uint32_t mtp_copy = 0u;
		int vrc = validate_state_snapshot_header(
			snap, kSnapMagicMetal, layer_start_, layer_end_, mtp_.loaded, experts_only_,
			has_owned_recurrent, max_seq_len_, restore_seq_len, hdr, copy_seq, mtp_copy,
			slot_id == 0u, kv_type_k_, kv_type_v_);
		if (vrc != 0)
			return vrc;
		if (experts_only_) {
			if (skip_kv_blocks > 0u)
				return -EINVAL;
			reset_slot(slot_id);
			return 0;
		}

		if (skip_kv_blocks > 0u) {
			if (!has_paged_kv_ || skip_kv_blocks > kv_pool_.slot_num_blocks(slot_id))
				return -EINVAL;
			if (static_cast<uint64_t>(skip_kv_blocks) * kKvBlockSize > copy_seq)
				return -EINVAL;
		}

		const uint32_t nkvh = cfg_.n_kv_heads;
		const size_t kv_stride_f16 = static_cast<size_t>(nkvh) * cfg_.head_dim;
		const uint32_t start_tok = skip_kv_blocks * kKvBlockSize;

		bool need_qsa_repool = false;
		auto traverse_payload = [&](bool apply) -> bool {
			size_t off = sizeof(hdr);
			auto step = [&](void *dst, size_t copy_bytes, size_t stored_bytes) -> bool {
				if (stored_bytes > snap.payload.size() - off)
					return false;
				if (apply && copy_bytes > 0u && dst)
					std::memcpy(dst, snap.payload.data() + off, copy_bytes);
				off += stored_bytes;
				return true;
			};

			for (size_t i = 0; i < layers_.size(); i++) {
				const auto &lw = layers_[i];
				auto &st = states_[i];
				if (lw.kind == LayerKind::FullAttention) {
					const size_t stored_k = static_cast<size_t>(hdr.seq_len) * nkvh * k_row_bytes_;
					const size_t stored_v = static_cast<size_t>(hdr.seq_len) * nkvh * v_row_bytes_;
					if (stored_k > snap.payload.size() - off)
						return false;
					const uint8_t *src_k = snap.payload.data() + off;
					off += stored_k;
					if (stored_v > snap.payload.size() - off)
						return false;
					const uint8_t *src_v = snap.payload.data() + off;
					off += stored_v;

					if (apply && copy_seq > start_tok) {
						auto *k_base = static_cast<uint8_t *>([st.k_pool contents]);
						auto *v_base = static_cast<uint8_t *>([st.v_pool contents]);
						if (!k_base || !v_base)
							return false;
						for (uint32_t t = start_tok; t < copy_seq; t++) {
							const uint32_t blk = t >> kKvBlockShift;
							if (!kv_pool_.is_block_writable(slot_id, blk))
								return false;
							const uint32_t phys = kv_pool_.lookup_block(
								slot_id, blk);
							if (phys == kInvalidKvBlock)
								return false;
							const uint32_t off_in_blk = t & (kKvBlockSize - 1u);
							for (uint32_t kvh = 0u; kvh < nkvh; kvh++) {
								const uint64_t k_off = kv_pool_row_offset(
									phys, kvh, off_in_blk, nkvh, k_row_bytes_);
								const uint64_t v_off = kv_pool_row_offset(
									phys, kvh, off_in_blk, nkvh, v_row_bytes_);
								std::memcpy(k_base + k_off,
									    src_k + (static_cast<size_t>(t) * nkvh + kvh) * k_row_bytes_,
									    k_row_bytes_);
								std::memcpy(v_base + v_off,
									    src_v + (static_cast<size_t>(t) * nkvh + kvh) * v_row_bytes_,
									    v_row_bytes_);
							}
						}
					}
					if (lw.has_qsa && st.idx_k_raw != nil && hdr.seq_len > 0u) {
						const size_t stored_idx = static_cast<size_t>(hdr.seq_len) *
									  cfg_.indexer_head_dim * sizeof(float);
						const size_t copy_idx   = static_cast<size_t>(copy_seq) *
									  cfg_.indexer_head_dim * sizeof(float);
						if (!step(apply ? slot_ptr(st.idx_k_raw, slot_id, st.idx_k_raw_bytes) : nullptr,
							  copy_idx, stored_idx))
							return false;
						if (apply && copy_seq >= lw.qsa_kpool && lw.qsa_kpool > 0u)
							need_qsa_repool = true;
					}
				} else {
					if (!step(apply ? slot_ptr(st.conv_state, slot_id, st.conv_bytes) : nullptr,
						  st.conv_bytes, st.conv_bytes) ||
					    !step(apply ? slot_ptr(st.delta_s, slot_id, st.s_bytes) : nullptr,
						  st.s_bytes, st.s_bytes))
						return false;
				}
				if (st.ple_conv_bytes > 0u && st.ple_conv_state != nil) {
					if (!step(apply ? slot_ptr(st.ple_conv_state, slot_id, st.ple_conv_bytes) : nullptr,
						  st.ple_conv_bytes, st.ple_conv_bytes))
						return false;
				}
			}

			if (mtp_.loaded && hdr.mtp_seq_len > 0u) {
				const uint32_t eff_mtp_copy = (slot_id == 0u) ? mtp_copy : 0u;
				const size_t stored_kv = static_cast<size_t>(hdr.mtp_seq_len) * kv_stride_f16 * sizeof(uint16_t);
				const size_t copy_kv   = static_cast<size_t>(eff_mtp_copy) * kv_stride_f16 * sizeof(uint16_t);
				if (!step((apply && slot_id == 0u && mtp_state_.k_cache) ? [mtp_state_.k_cache contents] : nullptr,
					  copy_kv, stored_kv) ||
				    !step((apply && slot_id == 0u && mtp_state_.v_cache) ? [mtp_state_.v_cache contents] : nullptr,
					  copy_kv, stored_kv))
					return false;
			}
			return true;
		};

		/* Pre-validate exact required payload byte length before mutating slot state */
		if (!traverse_payload(false))
			return -EINVAL;

		int rc = sync();
		if (rc != 0)
			return rc;

		if (has_paged_kv_) {
			/*
			 * Atomically validate capacity & prepare [skip_kv_blocks .. need_blks) as
			 * fresh private unhashed refcount==1 blocks BEFORE mutating any non-KV
			 * state. Preserves pinned CoW blocks [0 .. skip_kv_blocks) and guarantees
			 * zero mutation on -ENOSPC or -EINVAL.
			 */
			int erc = kv_pool_.prepare_restore_blocks(slot_id, skip_kv_blocks, copy_seq);
			if (erc != 0)
				return erc;
		}
		@autoreleasepool {
			reset_slot_locked(slot_id);
		}

		if (!traverse_payload(true))
			return -EINVAL;

		if (cfg_.has_ple() && slot_id < ple_token_history_slots_.size() && !snap.ple_tail_tokens.empty()) {
			auto &hist = ple_token_history_slots_[slot_id];
			size_t n = std::min<size_t>(copy_seq, snap.ple_tail_tokens.size());
			if (n <= hist.size())
				std::memcpy(hist.data(), snap.ple_tail_tokens.data(),
					    n * sizeof(int32_t));
		}

		if (need_qsa_repool) {
			@autoreleasepool {
				id<MTLCommandBuffer> cb = [queue_ commandBuffer];
				if (cb == nil)
					return -ENOMEM;
				id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
				if (enc == nil)
					return -ENOMEM;
				for (size_t i = 0; i < layers_.size(); i++) {
					const auto &lw = layers_[i];
					auto &st = states_[i];
					if (lw.kind == LayerKind::FullAttention && lw.has_qsa && lw.qsa_kpool > 0u) {
						uint32_t b_end = copy_seq / lw.qsa_kpool;
						if (b_end > 0u)
							encode_qsa_pool_range(enc, lw, st, 0u, b_end, slot_id);
					}
				}
				[enc endEncoding];
				int rc = commit_and_wait(cb);
				if (rc != 0)
					return rc;
			}
		}
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Stage 2b.2 Heterogeneous MoE expert-split primitives               */
	/* ------------------------------------------------------------------ */

	int run_layer_split_moe_begin(uint32_t layer,
				      uint32_t pos,
				      uint32_t n_tokens,
				      uint32_t remote_exp_start,
				      uint32_t remote_exp_end,
				      cinder_metal_buf_t *shared,
				      size_t in_offset,
				      size_t route_offset,
				      bool wire_f32,
				      uint32_t *out_remote_active) override
	{
		return run_layer_split_moe_begin_slot(layer, 0u, pos, n_tokens,
						      remote_exp_start, remote_exp_end,
						      shared, in_offset, route_offset,
						      wire_f32, out_remote_active);
	}

	int run_layer_split_moe_begin_slot(uint32_t layer,
					   uint32_t slot_id,
					   uint32_t pos,
					   uint32_t n_tokens,
					   uint32_t remote_exp_start,
					   uint32_t remote_exp_end,
					   cinder_metal_buf_t *shared,
					   size_t in_offset,
					   size_t route_offset,
					   bool wire_f32,
					   uint32_t *out_remote_active) override
	{
		if (out_remote_active)
			*out_remote_active = 0u;
		if (slot_id >= max_slots_ || pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;
		return run_layer_split_moe_begin_impl(layer, SlotBatchSpec::single(slot_id, pos, n_tokens),
						      remote_exp_start, remote_exp_end,
						      shared, in_offset, route_offset,
						      wire_f32, out_remote_active);
	}

	int run_layer_split_moe_begin_batched(uint32_t layer,
					      const BatchItem *items,
					      uint32_t n_items,
					      uint32_t remote_exp_start,
					      uint32_t remote_exp_end,
					      cinder_metal_buf_t *shared,
					      size_t in_offset,
					      size_t route_offset,
					      bool wire_f32,
					      uint32_t *out_remote_active) override
	{
		if (out_remote_active)
			*out_remote_active = 0u;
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
					   cinder_metal_buf_t *shared,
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

		struct cinder_metal_buf_info info;
		int rc = cinder_metal_buf_get_info(shared, &info);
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

		if (has_paged_kv_) {
			if (!spec_kv_writable(spec))
				return -EINVAL;
			int erc = ensure_spec_kv_blocks(spec);
			if (erc != 0)
				return erc;
			if (lw.kind == LayerKind::FullAttention) {
				int brc = sync_block_tables();
				if (brc != 0)
					return brc;
			}
		}

		@autoreleasepool {
			id<MTLBuffer> shared_mtl = static_cast<id<MTLBuffer>>(info.mtl_buffer);
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;

			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			/* 1. Optional PLE + Attention / DeltaNet + Residual/mHC combine */
			if (lw.has_ple)
				encode_ple_block_impl(enc, lw, st, spec);
			encode_attention_sublayer_impl(enc, lw, st, spec);

			/* 2. Pre-FFN Norm or mHC mix -> x_norm_buf_ (and mhc_inject_buf_) */
			encode_pre_ffn_norm(enc, lw, n_tokens);

			/* 3. Router logits + Top-K selection (if MoE layer) */
			if (lw.is_moe) {
				encode_matmul(enc, x_norm_buf_, n_tokens, lw.ffn_gate_inp, nil, moe_logits_buf_);
				encode_moe_router_topk(enc, n_tokens);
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

		const auto &lw = layers_[layer - layer_start_];

		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			if (lw.is_moe) {
				encode_moe_local_experts(enc, lw, n_tokens, proj_buf_);
				if (lw.has_shared_expert)
					encode_shared_expert_add(enc, lw, n_tokens, proj_buf_);
			} else {
				encode_dense_swiglu_body(enc, lw, n_tokens, proj_buf_);
			}

			[enc endEncoding];
			[cb commit];
			track_cb(cb);
		}
		return 0;
	}

	int run_layer_split_moe_finish(uint32_t layer,
				       uint32_t n_tokens,
				       cinder_metal_buf_t *shared,
				       size_t out_offset,
				       bool has_remote,
				       bool wire_f32) override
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
			struct cinder_metal_buf_info info;
			int rc = cinder_metal_buf_get_info(shared, &info);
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

			encode_post_ffn_residual(enc, lw, n_tokens, proj_buf_);

			[enc endEncoding];
			[cb commit];
			track_cb(cb);
		}
		h_nextn_tokens_ = 0u;
		return 0;
	}

	int run_moe_experts_from_shared(uint32_t layer,
					uint32_t n_tokens,
					cinder_metal_buf_t *shared,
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

		struct cinder_metal_buf_info info;
		int rc = cinder_metal_buf_get_info(shared, &info);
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

			encode_moe_local_experts(enc, lw, n_tokens, proj_buf_);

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

	int export_mtp_hidden(cinder_metal_buf_t *shared,
			      size_t byte_offset,
			      uint32_t n_tokens,
			      bool wire_f32) override
	{
		if (!shared || experts_only_ || n_tokens == 0u || cfg_.residual_dim() == 0u)
			return -EINVAL;
		if (scratch_tokens_ < n_tokens || hidden_buf_ == nil)
			return -EINVAL;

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
			encode_rmsnorm(enc, hidden_buf_, row_off * cfg_.d_model,
				       output_norm_w_, x_norm_buf_, n_tokens, cfg_.d_model, cfg_.rms_eps);
			[enc endEncoding];
			[cb commit];
			track_cb(cb);
		}
		return export_f32_buf_to_shared(x_norm_buf_, n_elems, shared, byte_offset, wire_f32, 0u);
	}

	int run_mtp_step(const int32_t *token_ids,
			 uint32_t pos,
			 uint32_t n_tokens,
			 cinder_metal_buf_t *h_shared,
			 size_t h_offset,
			 bool wire_f32,
			 float *logits_out) override
	{
		if (!mtp_.loaded || !token_ids || n_tokens == 0u || token_embd_.buf == nil)
			return -EINVAL;
		if (logits_out != nullptr && lm_head_.buf == nil)
			return -EINVAL;
		if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;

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

		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;

			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			/* 1. Embed token_ids -> mtp_e_buf_ [n_tokens, d_model] */
			EmbedParams ep{};
			ep.n_tokens  = n_tokens;
			ep.d_model   = cfg_.d_model;
			ep.row_bytes = token_embd_.row_bytes;
			ep.ggml_type = static_cast<uint32_t>(token_embd_.type);

			[enc setComputePipelineState:pso_embed_];
			[enc setBuffer:token_embd_.buf offset:0 atIndex:0];
			if (use_inline_bytes)
				[enc setBytes:token_ids length:static_cast<NSUInteger>(ids_bytes) atIndex:1];
			else
				[enc setBuffer:token_ids_buf_ offset:0 atIndex:1];
			[enc setBuffer:mtp_e_buf_ offset:0 atIndex:2];
			[enc setBytes:&ep length:sizeof(ep) atIndex:3];
			[enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1u, 1u)
			    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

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
			{"embed_lookup",                  &MetalBackend::pso_embed_},
			{"rmsnorm",                       &MetalBackend::pso_rmsnorm_},
			{"matmul_f32",                    &MetalBackend::pso_matmul_f32_},
			{"matmul_f16",                    &MetalBackend::pso_matmul_f16_},
			{"matmul_bf16",                   &MetalBackend::pso_matmul_bf16_},
			{"matmul_q4_0",                   &MetalBackend::pso_matmul_q4_0_},
			{"matmul_q5_0",                   &MetalBackend::pso_matmul_q5_0_},
			{"matmul_q5_1",                   &MetalBackend::pso_matmul_q5_1_},
			{"matmul_q8_0",                   &MetalBackend::pso_matmul_q8_0_},
			{"matmul_q4_k",                   &MetalBackend::pso_matmul_q4_k_},
			{"matmul_q5_k",                   &MetalBackend::pso_matmul_q5_k_},
			{"matmul_q6_k",                   &MetalBackend::pso_matmul_q6_k_},
			{"matmul_iq4_nl",                 &MetalBackend::pso_matmul_iq4_nl_},
			{"matmul_mlx_q4_g32",             &MetalBackend::pso_matmul_mlx_q4_g32_},
			{"matmul_mlx_q4_g64",             &MetalBackend::pso_matmul_mlx_q4_g64_},
			{"matmul_mlx_q4_g128",            &MetalBackend::pso_matmul_mlx_q4_g128_},
			{"matmul_mlx_q8_g32",             &MetalBackend::pso_matmul_mlx_q8_g32_},
			{"matmul_mlx_q8_g64",             &MetalBackend::pso_matmul_mlx_q8_g64_},
			{"matmul_mlx_q8_g128",            &MetalBackend::pso_matmul_mlx_q8_g128_},
			{"split_q_gate",                  &MetalBackend::pso_split_q_},
			{"rope_apply",                    &MetalBackend::pso_rope_},
			{"kv_cache_write",                &MetalBackend::pso_kv_write_},
			{"gqa_attention",                 &MetalBackend::pso_gqa_attn_},
			{"swiglu_mul",                    &MetalBackend::pso_swiglu_},
			{"add_residual",                  &MetalBackend::pso_add_res_},
			{"zero_f32",                      &MetalBackend::pso_zero_f32_},
			{"concat_2d",                     &MetalBackend::pso_concat_2d_},
			{"deltanet_conv1d_silu",          &MetalBackend::pso_conv1d_},
			{"deltanet_recurrence_norm",      &MetalBackend::pso_deltanet_},
			{"pack_fp32_to_fp16",             &MetalBackend::pso_pack_f16_},
			{"unpack_fp16_to_fp32",           &MetalBackend::pso_unpack_f16_},
			{"add_fp16_to_fp32",              &MetalBackend::pso_add_f16_},
			{"moe_router_topk",               &MetalBackend::pso_moe_router_},
			{"moe_gate_up_swiglu_f32",        &MetalBackend::pso_moe_gu_f32_},
			{"moe_gate_up_swiglu_f16",        &MetalBackend::pso_moe_gu_f16_},
			{"moe_gate_up_swiglu_bf16",       &MetalBackend::pso_moe_gu_bf16_},
			{"moe_gate_up_swiglu_q4_0",       &MetalBackend::pso_moe_gu_q4_0_},
			{"moe_gate_up_swiglu_q5_0",       &MetalBackend::pso_moe_gu_q5_0_},
			{"moe_gate_up_swiglu_q5_1",       &MetalBackend::pso_moe_gu_q5_1_},
			{"moe_gate_up_swiglu_q8_0",       &MetalBackend::pso_moe_gu_q8_0_},
			{"moe_gate_up_swiglu_q4_k",       &MetalBackend::pso_moe_gu_q4_k_},
			{"moe_gate_up_swiglu_q5_k",       &MetalBackend::pso_moe_gu_q5_k_},
			{"moe_gate_up_swiglu_q6_k",       &MetalBackend::pso_moe_gu_q6_k_},
			{"moe_gate_up_swiglu_iq4_nl",     &MetalBackend::pso_moe_gu_iq4_nl_},
			{"moe_gate_up_swiglu_mlx_q4_g32", &MetalBackend::pso_moe_gu_mlx_q4_g32_},
			{"moe_gate_up_swiglu_mlx_q4_g64", &MetalBackend::pso_moe_gu_mlx_q4_g64_},
			{"moe_gate_up_swiglu_mlx_q4_g128",&MetalBackend::pso_moe_gu_mlx_q4_g128_},
			{"moe_gate_up_swiglu_mlx_q8_g32", &MetalBackend::pso_moe_gu_mlx_q8_g32_},
			{"moe_gate_up_swiglu_mlx_q8_g64", &MetalBackend::pso_moe_gu_mlx_q8_g64_},
			{"moe_gate_up_swiglu_mlx_q8_g128",&MetalBackend::pso_moe_gu_mlx_q8_g128_},
			{"moe_gate_up_swiglu_generic",    &MetalBackend::pso_moe_gu_generic_},
			{"moe_down_weighted_reduce_f32",  &MetalBackend::pso_moe_down_f32_},
			{"moe_down_weighted_reduce_f16",  &MetalBackend::pso_moe_down_f16_},
			{"moe_down_weighted_reduce_bf16", &MetalBackend::pso_moe_down_bf16_},
			{"moe_down_weighted_reduce_q4_0", &MetalBackend::pso_moe_down_q4_0_},
			{"moe_down_weighted_reduce_q5_0", &MetalBackend::pso_moe_down_q5_0_},
			{"moe_down_weighted_reduce_q5_1", &MetalBackend::pso_moe_down_q5_1_},
			{"moe_down_weighted_reduce_q8_0", &MetalBackend::pso_moe_down_q8_0_},
			{"moe_down_weighted_reduce_q4_k", &MetalBackend::pso_moe_down_q4_k_},
			{"moe_down_weighted_reduce_q5_k", &MetalBackend::pso_moe_down_q5_k_},
			{"moe_down_weighted_reduce_q6_k", &MetalBackend::pso_moe_down_q6_k_},
			{"moe_down_weighted_reduce_iq4_nl", &MetalBackend::pso_moe_down_iq4_nl_},
			{"moe_down_weighted_reduce_mlx_q4_g32",  &MetalBackend::pso_moe_down_mlx_q4_g32_},
			{"moe_down_weighted_reduce_mlx_q4_g64",  &MetalBackend::pso_moe_down_mlx_q4_g64_},
			{"moe_down_weighted_reduce_mlx_q4_g128", &MetalBackend::pso_moe_down_mlx_q4_g128_},
			{"moe_down_weighted_reduce_mlx_q8_g32",  &MetalBackend::pso_moe_down_mlx_q8_g32_},
			{"moe_down_weighted_reduce_mlx_q8_g64",  &MetalBackend::pso_moe_down_mlx_q8_g64_},
			{"moe_down_weighted_reduce_mlx_q8_g128", &MetalBackend::pso_moe_down_mlx_q8_g128_},
			{"shared_expert_gate_add",        &MetalBackend::pso_shexp_gate_add_},
			{"mhc_broadcast_embed",           &MetalBackend::pso_mhc_broadcast_},
			{"mhc_rmsnorm",                   &MetalBackend::pso_mhc_rmsnorm_},
			{"mhc_split_scale_silu",          &MetalBackend::pso_mhc_split_silu_},
			{"mhc_mix_gated",                 &MetalBackend::pso_mhc_mix_gated_},
			{"mhc_post_combine",              &MetalBackend::pso_mhc_combine_},
			{"mhc_mean_collapse",             &MetalBackend::pso_mhc_mean_collapse_},
			{"qsa_write_raw_k",               &MetalBackend::pso_qsa_write_raw_},
			{"qsa_pool_keys",                 &MetalBackend::pso_qsa_pool_},
			{"qsa_select_blocks",             &MetalBackend::pso_qsa_select_},
			{"gqa_attention_sparse",          &MetalBackend::pso_gqa_attn_sparse_},
			{"ple_gate_value",                &MetalBackend::pso_ple_gate_value_},
			{"ple_dilated_conv1d_silu",       &MetalBackend::pso_ple_conv1d_},
			{"ple_add_residual",              &MetalBackend::pso_ple_add_res_},
			{"rope_apply_batched",            &MetalBackend::pso_rope_batched_},
			{"deltanet_conv1d_silu_batched",  &MetalBackend::pso_conv1d_batched_},
			{"deltanet_recurrence_norm_batched", &MetalBackend::pso_deltanet_batched_},
			{"kv_cache_write_paged",          &MetalBackend::pso_kv_write_paged_},
			{"gqa_attention_paged",           &MetalBackend::pso_gqa_paged_},
			{"gqa_attention_paged_splitk",    &MetalBackend::pso_gqa_paged_splitk_},
			{"gqa_splitk_reduce",             &MetalBackend::pso_gqa_splitk_reduce_},
		};
		return kTable;
	}

	id<MTLComputePipelineState> make_pso(const char *fn_name)
	{
		NSString *name = [NSString stringWithUTF8String:fn_name];
		id<MTLFunction> fn = [library_ newFunctionWithName:name];
		if (fn == nil) {
			std::fprintf(stderr, "MetalBackend: kernel function '%s' not found\n", fn_name);
			return nil;
		}
		NSError *err = nil;
		id<MTLComputePipelineState> pso =
			[device_ newComputePipelineStateWithFunction:fn error:&err];
		[fn release];
		if (pso == nil) {
			const char *desc = err != nil ? [[err localizedDescription] UTF8String]
						      : "unknown error";
			std::fprintf(stderr, "MetalBackend: PSO '%s' failed: %s\n", fn_name, desc);
		}
		return pso;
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
		library_ = [device_ newLibraryWithSource:ns_src options:nil error:&err];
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
				src = inline_metal_params_if_needed(src, p);
				rc = compile_msl_source(src, p);
			}
			if (rc != 0)
				return rc;
		} else {
			/* 1. Try precompiled .metallib relative to executable */
			const std::string exe_dir = executable_dir();
			if (!exe_dir.empty()) {
				const std::string lib_candidates[] = {
					exe_dir + "/engine/metal_ops.metallib",
					exe_dir + "/metal_ops.metallib",
				};
				for (const auto &p : lib_candidates) {
					if (access(p.c_str(), R_OK) == 0 &&
					    load_metallib_file(p) == 0) {
						rc = 0;
						break;
					}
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

		return 0;
	}

	void release_pipelines()
	{
		for (const auto &spec : pso_table())
			release_pso(this->*(spec.slot));
	}

	/* ------------------------------------------------------------------ */
	/* Buffer allocation & cleanup helpers                                */
	/* ------------------------------------------------------------------ */

	id<MTLBuffer> alloc_shared_buf(size_t bytes)
	{
		if (bytes == 0u)
			bytes = 16u;
		return [device_ newBufferWithLength:static_cast<NSUInteger>(bytes)
					    options:MTLResourceStorageModeShared];
	}

	id<MTLBuffer> alloc_zero_buf(size_t bytes)
	{
		id<MTLBuffer> b = alloc_shared_buf(bytes);
		if (b != nil && bytes > 0u)
			std::memset([b contents], 0, bytes);
		return b;
	}

	id<MTLBuffer> upload_raw_buf(const void *data, size_t bytes)
	{
		if (!data || bytes == 0u)
			return nil;
		return [device_ newBufferWithBytes:data
					    length:static_cast<NSUInteger>(bytes)
					   options:MTLResourceStorageModeShared];
	}

	int upload_matrix_weight(const TensorView &tv, MetalWeight &out)
	{
		const size_t row_bytes = ggml_row_nbytes(tv.type, tv.dims[0]);
		const size_t total_bytes = static_cast<size_t>(tv.dims[1]) * row_bytes;
		if (row_bytes == 0u || total_bytes == 0u)
			return -EINVAL;
		const uint8_t *src_ptr = nullptr;
		size_t src_bytes = 0u;
		int rc = materialize_tensor_view(active_store_, tv, upload_scratch_, &src_ptr, &src_bytes);
		if (rc != 0)
			return rc;
		if (!src_ptr || total_bytes > src_bytes)
			return -EINVAL;
		id<MTLBuffer> buf = upload_raw_buf(src_ptr, total_bytes);
		if (buf == nil)
			return -ENOMEM;
		out.buf       = buf;
		out.type      = tv.type;
		out.K         = static_cast<uint32_t>(tv.dims[0]);
		out.R         = static_cast<uint32_t>(tv.dims[1]);
		out.row_bytes = static_cast<uint32_t>(row_bytes);
		return 0;
	}

	int upload_matrix_split_rows(const TensorView &tv,
				     uint32_t rows_a,
				     uint32_t rows_b,
				     MetalWeight &out_a,
				     MetalWeight &out_b)
	{
		const size_t row_bytes = ggml_row_nbytes(tv.type, tv.dims[0]);
		const size_t bytes_a = static_cast<size_t>(rows_a) * row_bytes;
		const size_t bytes_b = static_cast<size_t>(rows_b) * row_bytes;
		if (row_bytes == 0u || bytes_a == 0u || bytes_b == 0u)
			return -EINVAL;
		const uint8_t *src_ptr = nullptr;
		size_t src_bytes = 0u;
		int rc = materialize_tensor_view(active_store_, tv, upload_scratch_, &src_ptr, &src_bytes);
		if (rc != 0)
			return rc;
		if (!src_ptr || bytes_a + bytes_b > src_bytes)
			return -EINVAL;
		id<MTLBuffer> buf_a = upload_raw_buf(src_ptr, bytes_a);
		if (buf_a == nil)
			return -ENOMEM;
		id<MTLBuffer> buf_b = upload_raw_buf(src_ptr + bytes_a, bytes_b);
		if (buf_b == nil) {
			[buf_a release];
			return -ENOMEM;
		}
		out_a.buf       = buf_a;
		out_a.type      = tv.type;
		out_a.K         = static_cast<uint32_t>(tv.dims[0]);
		out_a.R         = rows_a;
		out_a.row_bytes = static_cast<uint32_t>(row_bytes);

		out_b.buf       = buf_b;
		out_b.type      = tv.type;
		out_b.K         = static_cast<uint32_t>(tv.dims[0]);
		out_b.R         = rows_b;
		out_b.row_bytes = static_cast<uint32_t>(row_bytes);
		return 0;
	}

	int upload_expert_slice(const TensorView &tv,
				uint32_t exp_start,
				uint32_t exp_end,
				MetalExpertWeight &out)
	{
		const size_t row_bytes = ggml_row_nbytes(tv.type, tv.dims[0]);
		if (row_bytes == 0u)
			return -EINVAL;
		const size_t exp_bytes = static_cast<size_t>(tv.dims[1]) * row_bytes;
		const uint32_t total_exps = static_cast<uint32_t>(tv.dims[2]);
		if (exp_start > exp_end || exp_end > total_exps || exp_bytes == 0u)
			return -EINVAL;

		out.type          = tv.type;
		out.K             = static_cast<uint32_t>(tv.dims[0]);
		out.R             = static_cast<uint32_t>(tv.dims[1]);
		out.row_bytes     = static_cast<uint32_t>(row_bytes);
		out.n_experts     = exp_end - exp_start;
		out.expert_stride = static_cast<uint64_t>(exp_bytes);

		if (out.n_experts == 0u) {
			out.buf = nil;
			return 0;
		}
		const uint8_t *src_ptr = nullptr;
		size_t src_bytes = 0u;
		int rc = materialize_tensor_view(active_store_, tv, upload_scratch_, &src_ptr, &src_bytes);
		if (rc != 0)
			return rc;
		const size_t slice_bytes = static_cast<size_t>(out.n_experts) * exp_bytes;
		const size_t byte_off    = static_cast<size_t>(exp_start) * exp_bytes;
		if (!src_ptr || byte_off > src_bytes || slice_bytes > src_bytes - byte_off)
			return -EINVAL;

		id<MTLBuffer> buf = upload_raw_buf(src_ptr + byte_off, slice_bytes);
		if (buf == nil)
			return -ENOMEM;
		out.buf = buf;
		return 0;
	}

	int load_tensor_f32_store(const TensorView *tv, std::vector<float> &out)
	{
		if (!tv)
			return -EINVAL;
		TensorView mv = *tv;
		int rc = materialize_tensor_view(active_store_, *tv, upload_scratch_, &mv.data, &mv.nbytes);
		if (rc != 0)
			return rc;
		return load_tensor_f32(&mv, out);
	}

	int upload_f32_tensor(const TensorView *tv, size_t expected_elems, id<MTLBuffer> &out_buf)
	{
		std::vector<float> tmp;
		int rc = load_tensor_f32_store(tv, tmp);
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

	void release_weight(MetalWeight &w)
	{
		release_buf(w.buf);
		w.type      = GgmlType::Unknown;
		w.K         = 0u;
		w.R         = 0u;
		w.row_bytes = 0u;
	}

	void release_expert_weight(MetalExpertWeight &w)
	{
		release_buf(w.buf);
		w.type          = GgmlType::Unknown;
		w.K             = 0u;
		w.R             = 0u;
		w.row_bytes     = 0u;
		w.n_experts     = 0u;
		w.expert_stride = 0u;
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
		release_buf(lw.attn_q_norm_w);
		release_buf(lw.attn_k_norm_w);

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

		release_weight(lw.ffn_gate_inp);
		release_expert_weight(lw.ffn_gate_exps);
		release_expert_weight(lw.ffn_up_exps);
		release_expert_weight(lw.ffn_gate_up_exps);
		release_expert_weight(lw.ffn_down_exps);

		release_buf(lw.ffn_gate_inp_shexp);
		release_weight(lw.ffn_gate_shexp);
		release_weight(lw.ffn_up_shexp);
		release_weight(lw.ffn_down_shexp);
	}

	void release_layer_state(MetalLayerState &st)
	{
		release_buf(st.k_pool);
		release_buf(st.v_pool);
		release_buf(st.k_cache);
		release_buf(st.v_cache);
		release_buf(st.idx_k_raw);
		release_buf(st.idx_k_pool);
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
		st.conv_bytes = 0u;
		st.s_bytes = 0u;
		st.ple_conv_bytes = 0u;
	}

	void zero_layer_state_slot(MetalLayerState &st, uint32_t slot_id)
	{
		zero_buf_slot(st.k_cache,        slot_id, st.kv_bytes);
		zero_buf_slot(st.v_cache,        slot_id, st.kv_bytes);
		zero_buf_slot(st.idx_k_raw,      slot_id, st.idx_k_raw_bytes);
		zero_buf_slot(st.idx_k_pool,     slot_id, st.idx_k_pool_bytes);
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

	void clear_weights()
	{
		release_weight(token_embd_);
		release_weight(lm_head_);
		release_buf(output_norm_w_);
		release_mhc_weights(hc_head_);

		for (auto &lw : layers_)
			release_layer_weights(lw);
		layers_.clear();
		layer_start_        = 0u;
		layer_end_          = 0u;
		exp_start_          = 0u;
		exp_end_            = 0u;
		max_hc_low_rank_    = 0u;
		has_embed_          = false;
		has_head_           = false;
		has_any_full_       = false;
		has_any_linear_     = false;
		has_any_gate_       = false;
		has_any_moe_        = false;
		has_any_shexp_      = false;
		has_any_qsa_        = false;
		has_any_ple_        = false;
		experts_only_       = false;
		min_qsa_kpool_      = 0u;
		max_d_ff_           = 0u;
		max_d_ff_shared_    = 0u;
		mtp_h_tokens_       = 0u;
		h_nextn_tokens_     = 0u;
		h_nextn_first_t_    = 0u;
		last_hidden_tokens_ = 0u;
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

		ple_table_data_      = nullptr;
		ple_table_type_      = GgmlType::Unknown;
		ple_table_row_bytes_ = 0u;
		ple_table_rows_      = 0u;
		ple_table_scale_     = 1.0f;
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
		has_paged_kv_          = false;
		kv_pool_               = KvBlockPool{};
		kv_type_k_             = KvCacheType::F16;
		kv_type_v_             = KvCacheType::F16;
		k_row_bytes_           = 0u;
		v_row_bytes_           = 0u;
		ple_token_history_slots_.clear();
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
		release_buf(hidden_buf_);
		release_buf(x_norm_buf_);
		release_buf(proj_buf_);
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
		release_buf(ffn_gate_buf_);
		release_buf(ffn_up_buf_);
		release_buf(moe_logits_buf_);
		release_buf(moe_exp_ids_buf_);
		release_buf(moe_exp_weights_buf_);
		release_buf(moe_act_buf_);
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
		release_buf(ple_emb_buf_);
		release_buf(ple_key_buf_);
		release_buf(ple_val_buf_);
		release_buf(ple_gated_buf_);
		release_buf(ple_conv_out_buf_);
		release_buf(mtp_e_buf_);
		release_buf(mtp_h_norm_buf_);
		release_buf(mtp_eh_buf_);
		release_buf(mtp_hidden_buf_);
		scratch_tokens_     = 0u;
		qsa_scores_max_blk_ = 0u;
		qsa_sel_max_blk_    = 0u;
	}

	void clear_scratch()
	{
		clear_token_scratch();
		release_buf(mtp_h_buf_);
		mtp_h_cap_    = 0u;
		mtp_h_tokens_ = 0u;
		release_buf(logits_buf_);
		logits_cap_ = 0u;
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
			      size_t v_pool_bytes = 0u)
	{
		const size_t ns = static_cast<size_t>(n_slots);
		if (lw.kind == LayerKind::FullAttention) {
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
		} else {
			const size_t conv_hist = (cfg_.ssm_conv_kernel > 1u)
						 ? static_cast<size_t>(cfg_.ssm_conv_kernel - 1u)
						 : 0u;
			const size_t conv_bytes = static_cast<size_t>(cfg_.ssm_qkv_dim) *
						  conv_hist * sizeof(float);
			const size_t s_bytes = static_cast<size_t>(cfg_.ssm_val_heads) *
					       cfg_.ssm_key_dim * cfg_.ssm_val_dim * sizeof(float);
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

	int ensure_scratch(uint32_t n_tokens)
	{
		const size_t qsa_kpool = (min_qsa_kpool_ > 0u) ? min_qsa_kpool_ : cfg_.indexer_kpool;
		const size_t need_qsa_blk = (has_any_qsa_ && qsa_kpool > 0u)
					    ? std::max<size_t>(1u, std::max<size_t>(max_seq_len_, cfg_.max_seq_len) / qsa_kpool)
					    : 0u;
		const size_t need_qsa_sel = (has_any_qsa_ && qsa_kpool > 0u)
					    ? std::max<size_t>(1u, cfg_.indexer_top_k / qsa_kpool)
					    : 0u;
		if (n_tokens <= scratch_tokens_ && x_norm_buf_ != nil &&
		    qsa_scores_max_blk_ >= need_qsa_blk &&
		    qsa_sel_max_blk_ >= need_qsa_sel)
			return 0;

		int rc = sync();
		if (rc != 0)
			return rc;

		const uint32_t cap     = std::max<uint32_t>(128u, n_tokens);
		const size_t d         = cfg_.d_model;
		const size_t res_d     = cfg_.residual_dim();
		const size_t d_ff      = (max_d_ff_ > 0u) ? max_d_ff_ : cfg_.d_ff;
		const size_t d_ff_sh   = (max_d_ff_shared_ > 0u) ? max_d_ff_shared_ : cfg_.d_ff_shared;
		const size_t q_dim     = static_cast<size_t>(cfg_.n_heads) * cfg_.head_dim;
		const size_t kv_dim    = static_cast<size_t>(cfg_.n_kv_heads) * cfg_.head_dim;
		const bool need_trunk  = (!experts_only_ || mtp_.loaded);

		@autoreleasepool {
			clear_token_scratch();

			token_ids_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * sizeof(int32_t));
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
			}

			if (need_trunk && cfg_.has_mhc()) {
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
				attn_out_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * q_dim * sizeof(float));
				if (!q_raw_buf_ || !k_buf_ || !v_buf_ || !attn_out_buf_)
					goto oom;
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

			scratch_tokens_ = cap;
			return 0;

		oom:
			clear_token_scratch();
			return -ENOMEM;
		}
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

	int load_mhc_block(const ModelStore &gguf,
			   const std::string &blk_pfx,
			   const std::string &hc_pfx,
			   bool require_inject,
			   MetalMhcWeights &out)
	{
		const std::string p = blk_pfx + hc_pfx;
		const TensorView *norm_tv = gguf.find_tensor(p + "norm.weight");
		const TensorView *di_tv   = gguf.find_tensor(p + "down_inject.weight");
		const TensorView *dn_tv   = gguf.find_tensor(p + "down.weight");
		const TensorView *up_tv   = gguf.find_tensor(p + "up.weight");
		const TensorView *in_tv   = gguf.find_tensor(p + "inject.weight");

		if (!norm_tv || !up_tv || (!di_tv && !dn_tv))
			return -ENOENT;
		if (!di_tv && !in_tv && require_inject)
			return -ENOENT;

		const size_t res_d = cfg_.residual_dim();
		uint32_t lr = cfg_.hc_low_rank;
		if (di_tv) {
			if (di_tv->ndims < 2u || di_tv->dims[0] != res_d || di_tv->dims[1] <= cfg_.hc_mult)
				return -EINVAL;
			if (lr == 0u)
				lr = static_cast<uint32_t>(di_tv->dims[1] - cfg_.hc_mult);
			if (validate_matrix_tensor(di_tv, res_d, static_cast<uint64_t>(lr) + cfg_.hc_mult) != 0)
				return -EINVAL;
		} else {
			if (dn_tv->ndims < 2u || dn_tv->dims[0] != res_d)
				return -EINVAL;
			if (lr == 0u)
				lr = static_cast<uint32_t>(dn_tv->dims[1]);
			if (validate_matrix_tensor(dn_tv, res_d, lr) != 0)
				return -EINVAL;
			if (in_tv && validate_matrix_tensor(in_tv, res_d, cfg_.hc_mult) != 0)
				return -EINVAL;
		}
		if (validate_matrix_tensor(up_tv, lr, res_d) != 0)
			return -EINVAL;

		release_mhc_weights(out);

		int rc = upload_f32_tensor(norm_tv, res_d, out.norm_w);
		if (rc != 0)
			goto fail;

		if (di_tv) {
			if ((rc = upload_matrix_weight(*di_tv, out.down_inject)) != 0)
				goto fail;
			out.is_fused = true;
		} else {
			if ((rc = upload_matrix_weight(*dn_tv, out.down)) != 0)
				goto fail;
			if (in_tv) {
				if ((rc = upload_matrix_weight(*in_tv, out.inject)) != 0)
					goto fail;
			}
			out.is_fused = false;
		}

		if ((rc = upload_matrix_weight(*up_tv, out.up)) != 0)
			goto fail;

		out.low_rank = lr;
		out.valid    = true;
		return 0;

	fail:
		release_mhc_weights(out);
		return rc;
	}

	int load_conv1d_transposed(const TensorView *conv,
				   uint32_t channels,
				   uint32_t conv_k,
				   id<MTLBuffer> &out_buf)
	{
		if (!conv)
			return -EINVAL;
		TensorView mv = *conv;
		int rc = materialize_tensor_view(active_store_, *conv, upload_scratch_, &mv.data, &mv.nbytes);
		if (rc != 0)
			return rc;
		std::vector<float> conv_ordered;
		rc = load_conv1d_weight_f32(&mv, conv_k, channels, conv_ordered);
		if (rc != 0)
			return rc;

		out_buf = upload_raw_buf(conv_ordered.data(), conv_ordered.size() * sizeof(float));
		return (out_buf != nil) ? 0 : -ENOMEM;
	}

	int load_moe_weights(const ModelStore &gguf,
			     const std::string &pfx,
			     bool experts_only,
			     uint32_t exp_start,
			     uint32_t exp_end,
			     MetalLayerWeights &lw)
	{
		lw.is_moe    = true;
		lw.exp_start = exp_start;
		lw.exp_end   = exp_end;
		has_any_moe_ = true;

		int rc = 0;
		if (!experts_only) {
			const TensorView *router = gguf.find_tensor(pfx + "ffn_gate_inp.weight");
			if (!router)
				return -ENOENT;
			if (validate_matrix_tensor(router, cfg_.d_model, cfg_.n_experts) != 0)
				return -EINVAL;
			if ((rc = upload_matrix_weight(*router, lw.ffn_gate_inp)) != 0)
				return rc;
		}

		const TensorView *gu_exps = gguf.find_tensor(pfx + "ffn_gate_up_exps.weight");
		const TensorView *g_exps  = gguf.find_tensor(pfx + "ffn_gate_exps.weight");
		const TensorView *u_exps  = gguf.find_tensor(pfx + "ffn_up_exps.weight");
		const TensorView *d_exps  = gguf.find_tensor(pfx + "ffn_down_exps.weight");
		if (!d_exps || (!gu_exps && (!g_exps || !u_exps)))
			return -ENOENT;

		if (gu_exps) {
			if (validate_expert_tensor(gu_exps, cfg_.d_model, 2u * cfg_.d_ff_expert, cfg_.n_experts) != 0)
				return -EINVAL;
			if ((rc = upload_expert_slice(*gu_exps, exp_start, exp_end, lw.ffn_gate_up_exps)) != 0)
				return rc;
			lw.moe_fused_gate_up = true;
		} else {
			if (validate_expert_tensor(g_exps, cfg_.d_model, cfg_.d_ff_expert, cfg_.n_experts) != 0 ||
			    validate_expert_tensor(u_exps, cfg_.d_model, cfg_.d_ff_expert, cfg_.n_experts) != 0)
				return -EINVAL;
			if ((rc = upload_expert_slice(*g_exps, exp_start, exp_end, lw.ffn_gate_exps)) != 0 ||
			    (rc = upload_expert_slice(*u_exps, exp_start, exp_end, lw.ffn_up_exps)) != 0)
				return rc;
			lw.moe_fused_gate_up = false;
		}

		if (validate_expert_tensor(d_exps, cfg_.d_ff_expert, cfg_.d_model, cfg_.n_experts) != 0)
			return -EINVAL;
		if ((rc = upload_expert_slice(*d_exps, exp_start, exp_end, lw.ffn_down_exps)) != 0)
			return rc;

		if (!experts_only) {
			const TensorView *sg  = gguf.find_tensor(pfx + "ffn_gate_shexp.weight");
			const TensorView *su  = gguf.find_tensor(pfx + "ffn_up_shexp.weight");
			const TensorView *sgu = gguf.find_tensor(pfx + "ffn_gate_up_shexp.weight");
			const TensorView *sd  = gguf.find_tensor(pfx + "ffn_down_shexp.weight");
			if (sd && ((sg && su) || sgu)) {
				const uint32_t d_sh = (cfg_.d_ff_shared > 0u)
						      ? cfg_.d_ff_shared
						      : static_cast<uint32_t>(sd->dims[0]);
				if (sgu && (!sg || !su)) {
					if (validate_matrix_tensor(sgu, cfg_.d_model, 2u * d_sh) != 0)
						return -EINVAL;
					if ((rc = upload_matrix_split_rows(*sgu, d_sh, d_sh,
									   lw.ffn_gate_shexp,
									   lw.ffn_up_shexp)) != 0)
						return rc;
				} else {
					if (validate_matrix_tensor(sg, cfg_.d_model, d_sh) != 0 ||
					    validate_matrix_tensor(su, cfg_.d_model, d_sh) != 0)
						return -EINVAL;
					if ((rc = upload_matrix_weight(*sg, lw.ffn_gate_shexp)) != 0 ||
					    (rc = upload_matrix_weight(*su, lw.ffn_up_shexp)) != 0)
						return rc;
				}
				if (validate_matrix_tensor(sd, d_sh, cfg_.d_model) != 0)
					return -EINVAL;
				if ((rc = upload_matrix_weight(*sd, lw.ffn_down_shexp)) != 0)
					return rc;
				if (const TensorView *sginp = gguf.find_tensor(pfx + "ffn_gate_inp_shexp.weight")) {
					if ((rc = upload_f32_tensor(sginp, cfg_.d_model, lw.ffn_gate_inp_shexp)) != 0)
						return rc;
				}
				lw.has_shared_expert = true;
				has_any_shexp_ = true;
				if (d_sh > max_d_ff_shared_)
					max_d_ff_shared_ = d_sh;
			}
		}

		return 0;
	}

	int load_layer(const ModelStore &gguf,
		       uint32_t l,
		       const std::string &pfx,
		       bool experts_only,
		       uint32_t exp_start,
		       uint32_t exp_end,
		       MetalLayerWeights &lw)
	{
		const bool is_mtp_layer = (l >= cfg_.n_layers);
		lw.kind = is_mtp_layer ? LayerKind::FullAttention : cfg_.layer_kind(l);

		if (experts_only) {
			if (!cfg_.is_moe())
				return -EINVAL;
			return load_moe_weights(gguf, pfx, true, exp_start, exp_end, lw);
		}

		int rc = 0;

		/* Pre-attention and pre-FFN norms (or mHC blocks on qwen4exp) */
		if (cfg_.has_mhc()) {
			rc = load_mhc_block(gguf, pfx, "hc_attn_", true, lw.hc_attn);
			if (rc == 0 && lw.hc_attn.valid) {
				if (lw.hc_attn.low_rank > max_hc_low_rank_)
					max_hc_low_rank_ = lw.hc_attn.low_rank;
			} else if (rc != -ENOENT) {
				return rc;
			}
			rc = load_mhc_block(gguf, pfx, "hc_ffn_", true, lw.hc_ffn);
			if (rc == 0 && lw.hc_ffn.valid) {
				if (lw.hc_ffn.low_rank > max_hc_low_rank_)
					max_hc_low_rank_ = lw.hc_ffn.low_rank;
			} else if (rc != -ENOENT) {
				return rc;
			}
		}

		if (!lw.hc_attn.valid) {
			const TensorView *anorm = gguf.find_tensor(pfx + "attn_norm.weight");
			if (!anorm)
				return -ENOENT;
			if ((rc = upload_f32_tensor(anorm, cfg_.d_model, lw.attn_norm_w)) != 0)
				return rc;
		}
		if (!lw.hc_ffn.valid) {
			const TensorView *fnorm = gguf.find_tensor(pfx + "ffn_norm.weight");
			if (!fnorm)
				fnorm = gguf.find_tensor(pfx + "post_attention_norm.weight");
			if (!fnorm)
				return -ENOENT;
			if ((rc = upload_f32_tensor(fnorm, cfg_.d_model, lw.ffn_norm_w)) != 0)
				return rc;
		}

		/* Optional PLE per-layer weights */
		if (!is_mtp_layer && cfg_.is_ple_layer(l)) {
			const TensorView *pk = find_tensor_any(gguf, pfx, {
				"ple_key.weight", "ple_k.weight", "ple_key_proj.weight",
			});
			const TensorView *pv = find_tensor_any(gguf, pfx, {
				"ple_value.weight", "ple_v.weight", "ple_value_proj.weight",
			});
			const TensorView *pc = find_tensor_any(gguf, pfx, {
				"ple_conv1d.weight", "ple_conv.weight",
			});
			if (pk && pv) {
				const uint64_t emb_dim = static_cast<uint64_t>(cfg_.ple_n_heads) * cfg_.ple_head_dim;
				const uint32_t k_streams = (pk->dims[1] == cfg_.residual_dim()) ? cfg_.hc_mult : 1u;
				if (validate_matrix_tensor(pk, emb_dim, static_cast<uint64_t>(k_streams) * cfg_.d_model) != 0 ||
				    validate_matrix_tensor(pv, emb_dim, cfg_.d_model) != 0)
					return -EINVAL;
				if ((rc = upload_matrix_weight(*pk, lw.ple_key)) != 0 ||
				    (rc = upload_matrix_weight(*pv, lw.ple_value)) != 0)
					return rc;
				lw.ple_key_streams = k_streams;

				if (const TensorView *pkn = find_tensor_any(gguf, pfx, {
					"ple_norm_key.weight", "ple_key_norm.weight", "ple_k_norm.weight",
				})) {
					const uint64_t ne = pkn->nelements();
					if (ne != cfg_.d_model && ne != cfg_.residual_dim())
						return -EINVAL;
					if ((rc = upload_f32_tensor(pkn, static_cast<size_t>(ne), lw.ple_key_norm_w)) != 0)
						return rc;
					lw.ple_k_norm_per_stream = (ne == cfg_.residual_dim() && cfg_.hc_mult > 1u);
				}
				if (const TensorView *phn = find_tensor_any(gguf, pfx, {
					"ple_norm_query.weight", "ple_hidden_norm.weight",
					"ple_q_norm.weight", "ple_query_norm.weight", "ple_norm.weight",
				})) {
					const uint64_t ne = phn->nelements();
					if (ne != cfg_.d_model && ne != cfg_.residual_dim())
						return -EINVAL;
					if ((rc = upload_f32_tensor(phn, static_cast<size_t>(ne), lw.ple_hidden_norm_w)) != 0)
						return rc;
					lw.ple_h_norm_per_stream = (ne == cfg_.residual_dim() && cfg_.hc_mult > 1u);
				}
				if (const TensorView *pcn = find_tensor_any(gguf, pfx, {
					"ple_norm_conv.weight", "ple_conv_norm.weight",
				})) {
					const uint64_t ne = pcn->nelements();
					if (ne != cfg_.d_model && ne != cfg_.residual_dim())
						return -EINVAL;
					if ((rc = upload_f32_tensor(pcn, static_cast<size_t>(ne), lw.ple_conv_norm_w)) != 0)
						return rc;
					lw.ple_c_norm_per_stream = (ne == cfg_.residual_dim() && cfg_.hc_mult > 1u);
				}
				if (pc && cfg_.ple_conv_kernel > 0u) {
					const uint64_t ne = pc->nelements();
					const uint32_t ch = static_cast<uint32_t>(ne / cfg_.ple_conv_kernel);
					lw.ple_conv_streams = (ch == cfg_.residual_dim()) ? cfg_.hc_mult : 1u;
					if ((rc = load_conv1d_transposed(pc,
									 lw.ple_conv_streams * cfg_.d_model,
									 cfg_.ple_conv_kernel,
									 lw.ple_conv1d_w)) != 0)
						return rc;
				}
				for (size_t pi = 0; pi < cfg_.ple_layers.size(); pi++) {
					if (cfg_.ple_layers[pi] == l) {
						lw.ple_layer_idx = static_cast<uint32_t>(pi);
						break;
					}
				}
				lw.has_ple = true;
				has_any_ple_ = true;
			}
		}

		/* Attention or LinearAttention (Gated DeltaNet) */
		if (lw.kind == LayerKind::FullAttention) {
			has_any_full_ = true;
			if (cfg_.n_heads == 0u || cfg_.n_kv_heads == 0u || cfg_.head_dim == 0u)
				return -EINVAL;
			const uint64_t q_dim  = static_cast<uint64_t>(cfg_.n_heads) * cfg_.head_dim;
			const uint64_t kv_dim = static_cast<uint64_t>(cfg_.n_kv_heads) * cfg_.head_dim;

			const TensorView *wq = gguf.find_tensor(pfx + "attn_q.weight");
			const TensorView *wk = gguf.find_tensor(pfx + "attn_k.weight");
			const TensorView *wv = gguf.find_tensor(pfx + "attn_v.weight");
			const TensorView *wo = gguf.find_tensor(pfx + "attn_output.weight");
			if (!wq || !wk || !wv || !wo)
				return -ENOENT;

			lw.has_output_gate = (wq->dims[1] == 2u * q_dim);
			if (lw.has_output_gate)
				has_any_gate_ = true;
			const uint64_t expected_q_out = lw.has_output_gate ? (2u * q_dim) : q_dim;
			if (validate_matrix_tensor(wq, cfg_.d_model, expected_q_out) != 0 ||
			    validate_matrix_tensor(wk, cfg_.d_model, kv_dim) != 0 ||
			    validate_matrix_tensor(wv, cfg_.d_model, kv_dim) != 0 ||
			    validate_matrix_tensor(wo, q_dim, cfg_.d_model) != 0)
				return -EINVAL;

			if ((rc = upload_matrix_weight(*wq, lw.attn_q)) != 0 ||
			    (rc = upload_matrix_weight(*wk, lw.attn_k)) != 0 ||
			    (rc = upload_matrix_weight(*wv, lw.attn_v)) != 0 ||
			    (rc = upload_matrix_weight(*wo, lw.attn_output)) != 0)
				return rc;

			if (const TensorView *bq = gguf.find_tensor(pfx + "attn_q.bias")) {
				if ((rc = upload_f32_tensor(bq, static_cast<size_t>(expected_q_out),
							    lw.attn_q_bias)) != 0)
					return rc;
			}
			if (const TensorView *bk = gguf.find_tensor(pfx + "attn_k.bias")) {
				if ((rc = upload_f32_tensor(bk, static_cast<size_t>(kv_dim),
							    lw.attn_k_bias)) != 0)
					return rc;
			}
			if (const TensorView *bv = gguf.find_tensor(pfx + "attn_v.bias")) {
				if ((rc = upload_f32_tensor(bv, static_cast<size_t>(kv_dim),
							    lw.attn_v_bias)) != 0)
					return rc;
			}
			if (const TensorView *bo = gguf.find_tensor(pfx + "attn_output.bias")) {
				if ((rc = upload_f32_tensor(bo, cfg_.d_model,
							    lw.attn_output_bias)) != 0)
					return rc;
			}
			if (const TensorView *qn = gguf.find_tensor(pfx + "attn_q_norm.weight")) {
				if ((rc = upload_f32_tensor(qn, cfg_.head_dim,
							    lw.attn_q_norm_w)) != 0)
					return rc;
			}
			if (const TensorView *kn = gguf.find_tensor(pfx + "attn_k_norm.weight")) {
				if ((rc = upload_f32_tensor(kn, cfg_.head_dim,
							    lw.attn_k_norm_w)) != 0)
					return rc;
			}

			/* Optional QSA Sparse Indexer weights (qwen4exp) */
			const uint32_t kpool = is_mtp_layer ? 0u : cfg_.qsa_compress_ratio(l);
			if (kpool > 0u && cfg_.indexer_n_heads > 0u && cfg_.indexer_head_dim > 0u) {
				const TensorView *iq = find_tensor_any(gguf, pfx, {
					"indexer.q_proj.weight", "index_q.weight", "indexer_q.weight",
					"attn_index_q.weight", "attn_indexer_q.weight", "qsa_index_q.weight",
				});
				const TensorView *ik = find_tensor_any(gguf, pfx, {
					"indexer.k_proj.weight", "index_k.weight", "indexer_k.weight",
					"attn_index_k.weight", "attn_indexer_k.weight", "qsa_index_k.weight",
				});
				if (iq || ik) {
					if (!iq || !ik)
						return -ENOENT;
					const uint64_t idx_q_out = static_cast<uint64_t>(cfg_.indexer_n_heads) *
								   cfg_.indexer_head_dim;
					if (validate_matrix_tensor(iq, cfg_.d_model, idx_q_out) != 0 ||
					    validate_matrix_tensor(ik, cfg_.d_model, cfg_.indexer_head_dim) != 0)
						return -EINVAL;
					if ((rc = upload_matrix_weight(*iq, lw.idx_q)) != 0 ||
					    (rc = upload_matrix_weight(*ik, lw.idx_k)) != 0)
						return rc;
					if (const TensorView *iqn = find_tensor_any(gguf, pfx, {
						"indexer.q_norm.weight", "index_q_norm.weight", "indexer_q_norm.weight",
						"attn_index_q_norm.weight", "attn_indexer_q_norm.weight", "qsa_index_q_norm.weight",
					})) {
						if ((rc = upload_f32_tensor(iqn, cfg_.indexer_head_dim,
									    lw.idx_q_norm_w)) != 0)
							return rc;
					}
					if (const TensorView *ikn = find_tensor_any(gguf, pfx, {
						"indexer.k_norm.weight", "index_k_norm.weight", "indexer_k_norm.weight",
						"attn_index_k_norm.weight", "attn_indexer_k_norm.weight", "qsa_index_k_norm.weight",
					})) {
						if ((rc = upload_f32_tensor(ikn, cfg_.indexer_head_dim,
									    lw.idx_k_norm_w)) != 0)
							return rc;
					}
					lw.has_qsa   = true;
					lw.qsa_kpool = kpool;
					has_any_qsa_ = true;
					if (min_qsa_kpool_ == 0u || kpool < min_qsa_kpool_)
						min_qsa_kpool_ = kpool;
				}
			}
		} else {
			has_any_linear_ = true;
			if (cfg_.ssm_key_heads == 0u || cfg_.ssm_val_heads == 0u ||
			    cfg_.ssm_key_dim == 0u || cfg_.ssm_val_dim == 0u ||
			    cfg_.ssm_conv_kernel == 0u)
				return -EINVAL;
			const uint64_t expect_qkv =
				2u * static_cast<uint64_t>(cfg_.ssm_key_heads) * cfg_.ssm_key_dim +
				static_cast<uint64_t>(cfg_.ssm_val_heads) * cfg_.ssm_val_dim;
			const uint64_t expect_inner =
				static_cast<uint64_t>(cfg_.ssm_val_heads) * cfg_.ssm_val_dim;
			if (cfg_.ssm_qkv_dim != expect_qkv || cfg_.ssm_inner_dim != expect_inner)
				return -EINVAL;

			const TensorView *qkvz  = gguf.find_tensor(pfx + "attn_qkvz.weight");
			const TensorView *qkv   = gguf.find_tensor(pfx + "attn_qkv.weight");
			const TensorView *gate  = gguf.find_tensor(pfx + "attn_gate.weight");
			const TensorView *ba    = gguf.find_tensor(pfx + "ssm_ba.weight");
			const TensorView *alpha = gguf.find_tensor(pfx + "ssm_alpha.weight");
			const TensorView *beta  = gguf.find_tensor(pfx + "ssm_beta.weight");
			const TensorView *dt_b  = gguf.find_tensor(pfx + "ssm_dt.bias");
			const TensorView *ssm_a = gguf.find_tensor(pfx + "ssm_a");
			const TensorView *conv  = gguf.find_tensor(pfx + "ssm_conv1d.weight");
			const TensorView *snorm = gguf.find_tensor(pfx + "ssm_norm.weight");
			const TensorView *sout  = gguf.find_tensor(pfx + "ssm_out.weight");

			if ((!qkvz && (!qkv || !gate)) || (!ba && (!alpha || !beta)) ||
			    !dt_b || !ssm_a || !conv || !snorm || !sout)
				return -ENOENT;

			if (qkvz) {
				if (validate_matrix_tensor(qkvz, cfg_.d_model,
							   static_cast<uint64_t>(cfg_.ssm_qkv_dim) + cfg_.ssm_inner_dim) != 0)
					return -EINVAL;
				if ((rc = upload_matrix_split_rows(*qkvz, cfg_.ssm_qkv_dim, cfg_.ssm_inner_dim,
								   lw.attn_qkv, lw.attn_gate)) != 0)
					return rc;
			} else {
				if (validate_matrix_tensor(qkv, cfg_.d_model, cfg_.ssm_qkv_dim) != 0 ||
				    validate_matrix_tensor(gate, cfg_.d_model, cfg_.ssm_inner_dim) != 0)
					return -EINVAL;
				if ((rc = upload_matrix_weight(*qkv, lw.attn_qkv)) != 0 ||
				    (rc = upload_matrix_weight(*gate, lw.attn_gate)) != 0)
					return rc;
			}

			if (ba) {
				if (validate_matrix_tensor(ba, cfg_.d_model, 2u * cfg_.ssm_val_heads) != 0)
					return -EINVAL;
				if ((rc = upload_matrix_split_rows(*ba, cfg_.ssm_val_heads, cfg_.ssm_val_heads,
								   lw.ssm_beta, lw.ssm_alpha)) != 0)
					return rc;
			} else {
				if (validate_matrix_tensor(alpha, cfg_.d_model, cfg_.ssm_val_heads) != 0 ||
				    validate_matrix_tensor(beta, cfg_.d_model, cfg_.ssm_val_heads) != 0)
					return -EINVAL;
				if ((rc = upload_matrix_weight(*alpha, lw.ssm_alpha)) != 0 ||
				    (rc = upload_matrix_weight(*beta, lw.ssm_beta)) != 0)
					return rc;
			}

			if (validate_matrix_tensor(sout, cfg_.ssm_inner_dim, cfg_.d_model) != 0)
				return -EINVAL;
			if ((rc = upload_matrix_weight(*sout, lw.ssm_out)) != 0)
				return rc;

			if ((rc = upload_f32_tensor(dt_b, cfg_.ssm_val_heads, lw.ssm_dt_bias)) != 0 ||
			    (rc = upload_f32_tensor(ssm_a, cfg_.ssm_val_heads, lw.ssm_a)) != 0 ||
			    (rc = upload_f32_tensor(snorm, cfg_.ssm_val_dim, lw.ssm_norm_w)) != 0)
				return rc;

			if ((rc = load_conv1d_transposed(conv, cfg_.ssm_qkv_dim, cfg_.ssm_conv_kernel,
							 lw.ssm_conv1d_w)) != 0)
				return rc;
		}

		/* FFN: MoE vs Dense SwiGLU */
		const bool layer_has_moe = cfg_.is_moe() &&
					   (gguf.find_tensor(pfx + "ffn_gate_inp.weight") != nullptr);
		if (layer_has_moe) {
			return load_moe_weights(gguf, pfx, false, exp_start, exp_end, lw);
		}

		const TensorView *fg = gguf.find_tensor(pfx + "ffn_gate.weight");
		const TensorView *fu = gguf.find_tensor(pfx + "ffn_up.weight");
		const TensorView *fd = gguf.find_tensor(pfx + "ffn_down.weight");
		if (!fg || !fu || !fd)
			return -ENOENT;
		const uint32_t d_ff = (cfg_.d_ff > 0u) ? cfg_.d_ff : static_cast<uint32_t>(fg->dims[1]);
		if (validate_matrix_tensor(fg, cfg_.d_model, d_ff) != 0 ||
		    validate_matrix_tensor(fu, cfg_.d_model, d_ff) != 0 ||
		    validate_matrix_tensor(fd, d_ff, cfg_.d_model) != 0)
			return -EINVAL;

		if ((rc = upload_matrix_weight(*fg, lw.ffn_gate)) != 0 ||
		    (rc = upload_matrix_weight(*fu, lw.ffn_up)) != 0 ||
		    (rc = upload_matrix_weight(*fd, lw.ffn_down)) != 0)
			return rc;
		if (d_ff > max_d_ff_)
			max_d_ff_ = d_ff;

		return 0;
	}

	int load_mtp_block(const ModelStore &gguf)
	{
		uint32_t mtp_l = cfg_.mtp_layer_idx();
		if (!gguf.find_tensor("blk." + std::to_string(mtp_l) + ".nextn.eh_proj.weight") &&
		    gguf.find_tensor("blk.0.nextn.eh_proj.weight")) {
			mtp_l = 0u;
		}
		const std::string blk_pfx = "blk." + std::to_string(mtp_l) + ".";

		const TensorView *eh = gguf.find_tensor(blk_pfx + "nextn.eh_proj.weight");
		if (!eh)
			eh = gguf.find_tensor("nextn.eh_proj.weight");
		if (!eh)
			eh = gguf.find_tensor("mtp.eh_proj.weight");
		if (!eh || eh->ndims < 2u)
			return -ENOENT;

		const TensorView *en = gguf.find_tensor(blk_pfx + "nextn.enorm.weight");
		if (!en) en = gguf.find_tensor("nextn.enorm.weight");
		if (!en) en = gguf.find_tensor("mtp.enorm.weight");

		const TensorView *hn = gguf.find_tensor(blk_pfx + "nextn.hnorm.weight");
		if (!hn) hn = gguf.find_tensor("nextn.hnorm.weight");
		if (!hn) hn = gguf.find_tensor("mtp.hnorm.weight");

		int rc = 0;
		uint32_t e_dim = cfg_.d_model;
		if (en) {
			const uint64_t ne = en->nelements();
			if (ne != cfg_.d_model && ne != cfg_.residual_dim())
				return -EINVAL;
			e_dim = static_cast<uint32_t>(ne);
			if ((rc = upload_f32_tensor(en, e_dim, mtp_.enorm_w)) != 0)
				return rc;
		}

		uint32_t h_dim = (eh->dims[0] > e_dim) ? static_cast<uint32_t>(eh->dims[0] - e_dim) : cfg_.d_model;
		if (hn) {
			const uint64_t ne = hn->nelements();
			if (ne != cfg_.d_model && ne != cfg_.residual_dim())
				return -EINVAL;
			h_dim = static_cast<uint32_t>(ne);
			if ((rc = upload_f32_tensor(hn, h_dim, mtp_.hnorm_w)) != 0)
				return rc;
		}

		const TensorView *shn = gguf.find_tensor(blk_pfx + "nextn.shared_head_norm.weight");
		if (!shn) shn = gguf.find_tensor("nextn.shared_head_norm.weight");
		if (!shn) shn = gguf.find_tensor("mtp.shared_head_norm.weight");
		if (shn) {
			if ((rc = upload_f32_tensor(shn, cfg_.d_model, mtp_.head_norm_w)) != 0)
				return rc;
		}
		if (cfg_.has_mhc()) {
			rc = load_mhc_block(gguf, blk_pfx, "nextn.hc_head_", false, mtp_.hc_head);
			if (rc == -ENOENT)
				rc = load_mhc_block(gguf, "nextn.", "hc_head_", false, mtp_.hc_head);
			if (rc == 0 && mtp_.hc_head.valid) {
				if (mtp_.hc_head.low_rank > max_hc_low_rank_)
					max_hc_low_rank_ = mtp_.hc_head.low_rank;
			} else if (rc != -ENOENT) {
				return rc;
			}
		}

		/* Load MTP's single decoder layer from blk.<mtp_l>. or nextn. with full expert range */
		const std::string layer_pfx = (gguf.find_tensor(blk_pfx + "attn_q.weight") != nullptr)
					      ? blk_pfx : std::string("nextn.");
		rc = load_layer(gguf, cfg_.mtp_layer_idx(), layer_pfx, false,
				0u, cfg_.n_experts, mtp_.layer);
		if (rc != 0)
			return rc;

		const bool mtp_uses_mhc = cfg_.has_mhc() && mtp_.layer.hc_attn.valid;
		const bool per_stream_eh = (mtp_uses_mhc &&
					    e_dim == cfg_.d_model &&
					    h_dim == cfg_.residual_dim() &&
					    eh->dims[0] == 2u * static_cast<uint64_t>(cfg_.d_model) &&
					    eh->dims[1] == cfg_.d_model);
		if ((!per_stream_eh &&
		     eh->dims[0] != static_cast<uint64_t>(e_dim) + h_dim &&
		     eh->dims[0] != 2u * static_cast<uint64_t>(cfg_.residual_dim())) ||
		    (eh->dims[1] != cfg_.d_model && eh->dims[1] != cfg_.residual_dim()))
			return -EINVAL;
		if ((rc = upload_matrix_weight(*eh, mtp_.eh_proj)) != 0)
			return rc;
		mtp_.enorm_dim = e_dim;
		mtp_.hnorm_dim = h_dim;

		mtp_.loaded = true;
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

	int commit_and_wait(id<MTLCommandBuffer> cb)
	{
		[cb commit];
		track_cb(cb);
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

	id<MTLComputePipelineState> matmul_pso_for(GgmlType type) const
	{
		switch (type) {
		case GgmlType::F32:    return pso_matmul_f32_;
		case GgmlType::F16:    return pso_matmul_f16_;
		case GgmlType::BF16:   return pso_matmul_bf16_;
		case GgmlType::Q4_0:   return pso_matmul_q4_0_;
		case GgmlType::Q5_0:   return pso_matmul_q5_0_;
		case GgmlType::Q5_1:   return pso_matmul_q5_1_;
		case GgmlType::Q8_0:   return pso_matmul_q8_0_;
		case GgmlType::Q4_K:   return pso_matmul_q4_k_;
		case GgmlType::Q5_K:   return pso_matmul_q5_k_;
		case GgmlType::Q6_K:   return pso_matmul_q6_k_;
		case GgmlType::IQ4_NL:      return pso_matmul_iq4_nl_;
		case GgmlType::MLX_Q4_G32:  return pso_matmul_mlx_q4_g32_;
		case GgmlType::MLX_Q4_G64:  return pso_matmul_mlx_q4_g64_;
		case GgmlType::MLX_Q4_G128: return pso_matmul_mlx_q4_g128_;
		case GgmlType::MLX_Q8_G32:  return pso_matmul_mlx_q8_g32_;
		case GgmlType::MLX_Q8_G64:  return pso_matmul_mlx_q8_g64_;
		case GgmlType::MLX_Q8_G128: return pso_matmul_mlx_q8_g128_;
		default:                    return nil;
		}
	}

	id<MTLComputePipelineState> moe_gate_up_pso_for(GgmlType type) const
	{
		switch (type) {
		case GgmlType::F32:         return pso_moe_gu_f32_;
		case GgmlType::F16:         return pso_moe_gu_f16_;
		case GgmlType::BF16:        return pso_moe_gu_bf16_;
		case GgmlType::Q4_0:        return pso_moe_gu_q4_0_;
		case GgmlType::Q5_0:        return pso_moe_gu_q5_0_;
		case GgmlType::Q5_1:        return pso_moe_gu_q5_1_;
		case GgmlType::Q8_0:        return pso_moe_gu_q8_0_;
		case GgmlType::Q4_K:        return pso_moe_gu_q4_k_;
		case GgmlType::Q5_K:        return pso_moe_gu_q5_k_;
		case GgmlType::Q6_K:        return pso_moe_gu_q6_k_;
		case GgmlType::IQ4_NL:      return pso_moe_gu_iq4_nl_;
		case GgmlType::MLX_Q4_G32:  return pso_moe_gu_mlx_q4_g32_;
		case GgmlType::MLX_Q4_G64:  return pso_moe_gu_mlx_q4_g64_;
		case GgmlType::MLX_Q4_G128: return pso_moe_gu_mlx_q4_g128_;
		case GgmlType::MLX_Q8_G32:  return pso_moe_gu_mlx_q8_g32_;
		case GgmlType::MLX_Q8_G64:  return pso_moe_gu_mlx_q8_g64_;
		case GgmlType::MLX_Q8_G128: return pso_moe_gu_mlx_q8_g128_;
		default:                    return nil;
		}
	}

	id<MTLComputePipelineState> moe_down_pso_for(GgmlType type) const
	{
		switch (type) {
		case GgmlType::F32:         return pso_moe_down_f32_;
		case GgmlType::F16:         return pso_moe_down_f16_;
		case GgmlType::BF16:        return pso_moe_down_bf16_;
		case GgmlType::Q4_0:        return pso_moe_down_q4_0_;
		case GgmlType::Q5_0:        return pso_moe_down_q5_0_;
		case GgmlType::Q5_1:        return pso_moe_down_q5_1_;
		case GgmlType::Q8_0:        return pso_moe_down_q8_0_;
		case GgmlType::Q4_K:        return pso_moe_down_q4_k_;
		case GgmlType::Q5_K:        return pso_moe_down_q5_k_;
		case GgmlType::Q6_K:        return pso_moe_down_q6_k_;
		case GgmlType::IQ4_NL:      return pso_moe_down_iq4_nl_;
		case GgmlType::MLX_Q4_G32:  return pso_moe_down_mlx_q4_g32_;
		case GgmlType::MLX_Q4_G64:  return pso_moe_down_mlx_q4_g64_;
		case GgmlType::MLX_Q4_G128: return pso_moe_down_mlx_q4_g128_;
		case GgmlType::MLX_Q8_G32:  return pso_moe_down_mlx_q8_g32_;
		case GgmlType::MLX_Q8_G64:  return pso_moe_down_mlx_q8_g64_;
		case GgmlType::MLX_Q8_G128: return pso_moe_down_mlx_q8_g128_;
		default:                    return nil;
		}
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

	void encode_matmul(id<MTLComputeCommandEncoder> enc,
			   id<MTLBuffer> x,
			   uint32_t n_tokens,
			   const MetalWeight &w,
			   id<MTLBuffer> bias,
			   id<MTLBuffer> y,
			   size_t x_byte_offset = 0u) const
	{
		if (n_tokens == 0u || w.R == 0u || w.K == 0u)
			return;
		id<MTLComputePipelineState> pso = matmul_pso_for(w.type);
		MatmulParams p{};
		p.n_tokens  = n_tokens;
		p.K         = w.K;
		p.R         = w.R;
		p.row_bytes = w.row_bytes;
		p.has_bias  = (bias != nil) ? 1u : 0u;

		[enc setComputePipelineState:pso];
		[enc setBuffer:x offset:static_cast<NSUInteger>(x_byte_offset) atIndex:0];
		[enc setBuffer:w.buf offset:0 atIndex:1];
		[enc setBuffer:(bias != nil ? bias : dummy_buf_) offset:0 atIndex:2];
		[enc setBuffer:y offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];

		const uint32_t row_tgs = (w.R + 3u) / 4u;
		const uint32_t tok_tgs = (n_tokens + 3u) / 4u;
		[enc dispatchThreadgroups:MTLSizeMake(row_tgs, tok_tgs, 1u)
		    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	void encode_add_residual(id<MTLComputeCommandEncoder> enc,
				 id<MTLBuffer> h,
				 id<MTLBuffer> delta,
				 uint32_t count) const
	{
		ElemParams p{count};
		[enc setComputePipelineState:pso_add_res_];
		[enc setBuffer:h offset:0 atIndex:0];
		[enc setBuffer:delta offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		dispatch_1d(enc, pso_add_res_, count);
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
			const bool has_inj = (inject_out != nil && hc.inject.buf != nil);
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

	/* ------------------------------------------------------------------ */
	/* PLE encoding helper                                                */
	/* ------------------------------------------------------------------ */

	void encode_ple_block_impl(id<MTLComputeCommandEncoder> enc,
				   const MetalLayerWeights &lw,
				   MetalLayerState &st,
				   const SlotBatchSpec &spec) const
	{
		const uint32_t n_tokens = spec.n_tokens;
		const size_t emb_dim = static_cast<size_t>(cfg_.ple_n_heads) * cfg_.ple_head_dim;
		const size_t layer_byte_off = static_cast<size_t>(lw.ple_layer_idx) *
					      static_cast<size_t>(scratch_tokens_) *
					      emb_dim * sizeof(float);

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
			[enc setBuffer:hidden_buf_ offset:0 atIndex:2];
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
				for (uint32_t i = 0u; i < n_tokens; i++) {
					const NSUInteger io_off = static_cast<NSUInteger>(i) * conv_ch * sizeof(float);
					dispatch_ple_conv(io_off, spec.batch_slot_ids[i], 1u, false);
				}
			} else {
				const bool rec_hist = (spec.slot_id == 0u && rec_history_enabled_ && st.hist_ple_conv != nil);
				dispatch_ple_conv(0u, spec.slot_id, n_tokens, rec_hist);
				if (rec_hist)
					st.hist_ple_cursor += n_tokens;
			}

			PleAddParams ap{n_tokens, cfg_.hc_mult, cfg_.d_model, lw.ple_conv_streams};
			[enc setComputePipelineState:pso_ple_add_res_];
			[enc setBuffer:hidden_buf_ offset:0 atIndex:0];
			[enc setBuffer:ple_gated_buf_ offset:0 atIndex:1];
			[enc setBuffer:ple_conv_out_buf_ offset:0 atIndex:2];
			[enc setBytes:&ap length:sizeof(ap) atIndex:3];
			dispatch_1d(enc, pso_ple_add_res_, n_tokens * cfg_.residual_dim());
		} else {
			encode_add_residual(enc, hidden_buf_, ple_gated_buf_, n_tokens * cfg_.residual_dim());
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

	void encode_rope(id<MTLComputeCommandEncoder> enc,
			 id<MTLBuffer> vec,
			 uint32_t n_tokens,
			 uint32_t n_heads,
			 uint32_t head_dim,
			 uint32_t rotary_dim,
			 uint32_t pos,
			 const uint32_t *batch_positions,
			 bool rope_neox) const
	{
		if (rotary_dim < 2u)
			return;
		const uint32_t total = n_tokens * n_heads * (rotary_dim >> 1);
		RopeParams rp{};
		rp.n_tokens   = n_tokens;
		rp.n_heads    = n_heads;
		rp.head_dim   = head_dim;
		rp.rotary_dim = rotary_dim;
		rp.pos        = batch_positions ? 0u : pos;
		rp.rope_theta = cfg_.rope_theta;
		rp.rope_neox  = rope_neox ? 1u : 0u;

		if (batch_positions) {
			const NSUInteger meta_bytes = static_cast<NSUInteger>(n_tokens) * sizeof(uint32_t);
			[enc setComputePipelineState:pso_rope_batched_];
			[enc setBuffer:vec offset:0 atIndex:0];
			[enc setBytes:batch_positions length:meta_bytes atIndex:1];
			[enc setBytes:&rp length:sizeof(rp) atIndex:2];
			dispatch_1d(enc, pso_rope_batched_, total);
		} else {
			[enc setComputePipelineState:pso_rope_];
			[enc setBuffer:vec offset:0 atIndex:0];
			[enc setBytes:&rp length:sizeof(rp) atIndex:1];
			dispatch_1d(enc, pso_rope_, total);
		}
	}

	bool range_has_full_attn(uint32_t layer_start, uint32_t layer_end) const
	{
		if (!has_paged_kv_)
			return false;
		for (uint32_t l = layer_start; l < layer_end; l++) {
			if (layers_[l - layer_start_].kind == LayerKind::FullAttention)
				return true;
		}
		return false;
	}

	bool kv_range_writable(uint32_t slot_id, uint32_t pos, uint32_t n_tokens) const
	{
		if (!has_paged_kv_ || n_tokens == 0u)
			return true;
		const uint32_t cur_blks = kv_pool_.slot_num_blocks(slot_id);
		const uint32_t b_first  = pos >> kKvBlockShift;
		const uint32_t b_last   = (pos + n_tokens - 1u) >> kKvBlockShift;
		for (uint32_t b = b_first; b <= b_last && b < cur_blks; b++) {
			if (!kv_pool_.is_block_writable(slot_id, b))
				return false;
		}
		return true;
	}

	bool spec_kv_writable(const SlotBatchSpec &spec) const
	{
		if (!has_paged_kv_ || spec.n_tokens == 0u)
			return true;
		if (!spec.is_batched())
			return kv_range_writable(spec.slot_id, spec.pos, spec.n_tokens);
		for (uint32_t i = 0u; i < spec.n_tokens; i++) {
			if (!kv_range_writable(spec.batch_slot_ids[i], spec.batch_positions[i], 1u))
				return false;
		}
		return true;
	}

	int ensure_spec_kv_blocks(const SlotBatchSpec &spec)
	{
		if (!has_paged_kv_ || spec.n_tokens == 0u)
			return 0;
		if (!spec.is_batched())
			return kv_pool_.ensure_slot_blocks(spec.slot_id, spec.pos + spec.n_tokens);
		BatchItem items[kMaxBatchSlots];
		for (uint32_t i = 0u; i < spec.n_tokens; i++) {
			items[i].slot_id = spec.batch_slot_ids[i];
			items[i].pos     = spec.batch_positions[i];
		}
		return kv_pool_.ensure_batch_blocks(items, spec.n_tokens);
	}

	int sync_block_tables()
	{
		if (!has_paged_kv_ || !kv_pool_.any_dirty())
			return 0;
		if (block_table_buf_ == nil)
			return -EINVAL;
		int rc = sync();
		if (rc != 0)
			return rc;
		auto *dst = static_cast<uint32_t *>([block_table_buf_ contents]);
		const uint32_t *src = kv_pool_.block_table_data();
		const uint32_t stride = kv_pool_.max_blocks_per_slot();
		for (uint32_t s = 0u; s < kv_pool_.max_slots(); s++) {
			uint32_t lo = 0u, hi = 0u;
			if (kv_pool_.slot_dirty_range(s, lo, hi)) {
				const size_t off = static_cast<size_t>(s) * stride + lo;
				std::memcpy(dst + off, src + off,
					    static_cast<size_t>(hi - lo) * sizeof(uint32_t));
			}
		}
		kv_pool_.clear_dirty();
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
		const uint32_t nkvh = cfg_.n_kv_heads;
		const uint32_t hd   = cfg_.head_dim;
		const NSUInteger kv_off = static_cast<NSUInteger>(slot_id) * st.kv_bytes;

		AttnParams ap{};
		ap.n_tokens        = n_tokens;
		ap.n_heads         = nh;
		ap.n_kv_heads      = nkvh;
		ap.head_dim        = hd;
		ap.pos             = pos;
		ap.has_output_gate = lw.has_output_gate ? 1u : 0u;
		ap.scale           = 1.0f / std::sqrtf(static_cast<float>(hd));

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
		const uint32_t nkvh     = cfg_.n_kv_heads;
		const uint32_t hd       = cfg_.head_dim;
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
		const uint32_t n_splits = choose_split_k(max_seq, nh, n_items);

		AttnPagedParams ap{};
		ap.n_items             = n_items;
		ap.n_heads             = nh;
		ap.n_kv_heads          = nkvh;
		ap.head_dim            = hd;
		ap.slot_id             = batched ? 0u : spec.slot_id;
		ap.pos_base            = batched ? 0u : spec.pos;
		ap.max_blocks_per_slot = kv_pool_.max_blocks_per_slot();
		ap.kv_type_k           = static_cast<uint32_t>(kv_type_k_);
		ap.kv_type_v           = static_cast<uint32_t>(kv_type_v_);
		ap.k_row_bytes         = static_cast<uint32_t>(k_row_bytes_);
		ap.v_row_bytes         = static_cast<uint32_t>(v_row_bytes_);
		ap.has_output_gate     = lw.has_output_gate ? 1u : 0u;
		ap.is_batched          = batched ? 1u : 0u;
		ap.n_splits            = n_splits;
		ap.scale               = 1.0f / std::sqrtf(static_cast<float>(hd));
		ap.pad                 = 0u;

		const size_t tg_bytes = align16(4u * static_cast<size_t>(hd) * sizeof(float));

		if (n_splits <= 1u) {
			[enc setComputePipelineState:pso_gqa_paged_];
			[enc setBuffer:q_active offset:q_off atIndex:0];
			[enc setBuffer:st.k_pool offset:0 atIndex:1];
			[enc setBuffer:st.v_pool offset:0 atIndex:2];
			[enc setBuffer:(lw.has_output_gate ? gate_buf_ : dummy_buf_)
				offset:(lw.has_output_gate ? q_off : 0u) atIndex:3];
			[enc setBuffer:attn_out_buf_ offset:q_off atIndex:4];
			[enc setBuffer:block_table_buf_ offset:0 atIndex:5];
			if (batched) {
				[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:6];
				[enc setBytes:spec.batch_positions length:meta_bytes atIndex:7];
			} else {
				[enc setBuffer:dummy_buf_ offset:0 atIndex:6];
				[enc setBuffer:dummy_buf_ offset:0 atIndex:7];
			}
			[enc setBytes:&ap length:sizeof(ap) atIndex:8];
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
		[enc setBuffer:block_table_buf_ offset:0 atIndex:3];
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
		rp.pad             = 0u;

		[enc setComputePipelineState:pso_gqa_splitk_reduce_];
		[enc setBuffer:splitk_o_buf_ offset:0 atIndex:0];
		[enc setBuffer:splitk_ml_buf_ offset:0 atIndex:1];
		[enc setBuffer:(lw.has_output_gate ? gate_buf_ : dummy_buf_)
			offset:(lw.has_output_gate ? q_off : 0u) atIndex:2];
		[enc setBuffer:attn_out_buf_ offset:q_off atIndex:3];
		[enc setBytes:&rp length:sizeof(rp) atIndex:4];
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
		sap.max_blocks_per_slot = kv_pool_.max_blocks_per_slot();
		sap.kv_type_k           = static_cast<uint32_t>(kv_type_k_);
		sap.kv_type_v           = static_cast<uint32_t>(kv_type_v_);
		sap.k_row_bytes         = static_cast<uint32_t>(k_row_bytes_);
		sap.v_row_bytes         = static_cast<uint32_t>(v_row_bytes_);
		sap.pad                 = 0u;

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
		const size_t tg_bytes = align16(4u * static_cast<size_t>(hd) * sizeof(float));
		[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(tg_bytes) atIndex:0];
		[enc dispatchThreadgroups:MTLSizeMake(nh, n_tokens, 1u)
		    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	void encode_full_attention_impl(id<MTLComputeCommandEncoder> enc,
					const MetalLayerWeights &lw,
					MetalLayerState &st,
					const SlotBatchSpec &spec) const
	{
		const uint32_t nh       = cfg_.n_heads;
		const uint32_t nkvh     = cfg_.n_kv_heads;
		const uint32_t hd       = cfg_.head_dim;
		const uint32_t rdim     = (cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : hd;
		const uint32_t n_tokens = spec.n_tokens;
		const bool     batched  = spec.is_batched();
		const bool     is_paged = (st.k_pool != nil);

		encode_matmul(enc, x_norm_buf_, n_tokens, lw.attn_q, lw.attn_q_bias, q_raw_buf_);
		encode_matmul(enc, x_norm_buf_, n_tokens, lw.attn_k, lw.attn_k_bias, k_buf_);
		encode_matmul(enc, x_norm_buf_, n_tokens, lw.attn_v, lw.attn_v_bias, v_buf_);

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
			encode_rmsnorm(enc, q_active, 0u, lw.attn_q_norm_w, q_active,
				       n_tokens * nh, hd, cfg_.rms_eps);
		}
		if (lw.attn_k_norm_w != nil) {
			encode_rmsnorm(enc, k_buf_, 0u, lw.attn_k_norm_w, k_buf_,
				       n_tokens * nkvh, hd, cfg_.rms_eps);
		}

		if (rdim >= 2u) {
			encode_rope(enc, q_active, n_tokens, nh, hd, rdim,
				    spec.pos, spec.batch_positions, cfg_.rope_neox);
			encode_rope(enc, k_buf_, n_tokens, nkvh, hd, rdim,
				    spec.pos, spec.batch_positions, cfg_.rope_neox);
		}

		const NSUInteger meta_bytes = static_cast<NSUInteger>(n_tokens) * sizeof(uint32_t);
		if (is_paged) {
			const bool use_group32 = ((hd % 32u) == 0u);
			KvWritePagedParams kp{};
			kp.n_tokens            = n_tokens;
			kp.n_kv_heads          = nkvh;
			kp.head_dim            = hd;
			kp.slot_id             = batched ? 0u : spec.slot_id;
			kp.pos_base            = batched ? 0u : spec.pos;
			kp.max_blocks_per_slot = kv_pool_.max_blocks_per_slot();
			kp.kv_type_k           = static_cast<uint32_t>(kv_type_k_);
			kp.kv_type_v           = static_cast<uint32_t>(kv_type_v_);
			kp.k_row_bytes         = static_cast<uint32_t>(k_row_bytes_);
			kp.v_row_bytes         = static_cast<uint32_t>(v_row_bytes_);
			kp.is_batched          = batched ? 1u : 0u;
			kp.use_group32         = use_group32 ? 1u : 0u;

			[enc setComputePipelineState:pso_kv_write_paged_];
			[enc setBuffer:k_buf_ offset:0 atIndex:0];
			[enc setBuffer:v_buf_ offset:0 atIndex:1];
			[enc setBuffer:st.k_pool offset:0 atIndex:2];
			[enc setBuffer:st.v_pool offset:0 atIndex:3];
			[enc setBuffer:block_table_buf_ offset:0 atIndex:4];
			if (batched) {
				[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:5];
				[enc setBytes:spec.batch_positions length:meta_bytes atIndex:6];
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
			const NSUInteger kv_off = static_cast<NSUInteger>(spec.slot_id) * st.kv_bytes;
			KvWriteParams kp{n_tokens, nkvh, hd, spec.pos};
			[enc setComputePipelineState:pso_kv_write_];
			[enc setBuffer:k_buf_ offset:0 atIndex:0];
			[enc setBuffer:v_buf_ offset:0 atIndex:1];
			[enc setBuffer:st.k_cache offset:kv_off atIndex:2];
			[enc setBuffer:st.v_cache offset:kv_off atIndex:3];
			[enc setBytes:&kp length:sizeof(kp) atIndex:4];
			dispatch_1d(enc, pso_kv_write_, n_tokens * nkvh * hd);
		}

		bool handled_attn = false;
		if (lw.has_qsa && is_paged) {
			const uint32_t idx_nh = cfg_.indexer_n_heads;
			const uint32_t idx_hd = cfg_.indexer_head_dim;

			encode_matmul(enc, x_norm_buf_, n_tokens, lw.idx_k, nil, qsa_k_buf_);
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
				encode_matmul(enc, x_norm_buf_, n_tokens, lw.idx_q, nil, qsa_q_buf_);
				if (lw.idx_q_norm_w != nil) {
					encode_rmsnorm(enc, qsa_q_buf_, 0u, lw.idx_q_norm_w, qsa_q_buf_,
						       n_tokens * idx_nh, idx_hd, cfg_.rms_eps);
				}
				const uint32_t idx_rdim = (cfg_.rotary_dim > 0u && cfg_.rotary_dim < idx_hd)
							  ? cfg_.rotary_dim : idx_hd;
				if (idx_rdim >= 2u) {
					encode_rope(enc, qsa_q_buf_, n_tokens, idx_nh, idx_hd, idx_rdim,
						    spec.pos, spec.batch_positions, true);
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
				encode_gqa_paged_attn(enc, lw, st, q_active, 0u, spec);
			} else {
				encode_gqa_dense_attn(enc, lw, st, q_active, 0u, n_tokens, spec.pos, spec.slot_id);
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

		{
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

	void encode_attention_sublayer_impl(id<MTLComputeCommandEncoder> enc,
					    const MetalLayerWeights &lw,
					    MetalLayerState &st,
					    const SlotBatchSpec &spec) const
	{
		const uint32_t n_tokens = spec.n_tokens;
		if (lw.hc_attn.valid) {
			encode_mhc_pre_mix(enc, hidden_buf_, 0u, lw.hc_attn,
					   n_tokens, x_norm_buf_, mhc_inject_buf_);
		} else {
			encode_rmsnorm(enc, hidden_buf_, 0u, lw.attn_norm_w, x_norm_buf_,
				       n_tokens, cfg_.d_model, cfg_.rms_eps);
		}

		if (lw.kind == LayerKind::FullAttention)
			encode_full_attention_impl(enc, lw, st, spec);
		else
			encode_linear_attention_impl(enc, lw, st, spec);

		if (lw.hc_attn.valid)
			encode_mhc_post_combine(enc, hidden_buf_, proj_buf_, mhc_inject_buf_, n_tokens);
		else
			encode_add_residual(enc, hidden_buf_, proj_buf_, n_tokens * cfg_.d_model);
	}

	/* ------------------------------------------------------------------ */
	/* FFN / MoE encoding helpers                                         */
	/* ------------------------------------------------------------------ */

	void encode_pre_ffn_norm(id<MTLComputeCommandEncoder> enc,
				 const MetalLayerWeights &lw,
				 uint32_t n_tokens) const
	{
		if (lw.hc_ffn.valid) {
			encode_mhc_pre_mix(enc, hidden_buf_, 0u, lw.hc_ffn,
					   n_tokens, x_norm_buf_, mhc_inject_buf_);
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
		else
			encode_add_residual(enc, hidden_buf_, ffn_out, n_tokens * cfg_.d_model);
	}

	void encode_dense_swiglu_body(id<MTLComputeCommandEncoder> enc,
				      const MetalLayerWeights &lw,
				      uint32_t n_tokens,
				      id<MTLBuffer> out_buf) const
	{
		const uint32_t d_ff = lw.ffn_gate.R;
		const uint32_t n_ff = n_tokens * d_ff;

		encode_matmul(enc, x_norm_buf_, n_tokens, lw.ffn_gate, nil, ffn_gate_buf_);
		encode_matmul(enc, x_norm_buf_, n_tokens, lw.ffn_up,   nil, ffn_up_buf_);

		{
			ElemParams ep{n_ff};
			[enc setComputePipelineState:pso_swiglu_];
			[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:0];
			[enc setBuffer:ffn_up_buf_ offset:0 atIndex:1];
			[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:2];
			[enc setBytes:&ep length:sizeof(ep) atIndex:3];
			dispatch_1d(enc, pso_swiglu_, n_ff);
		}

		encode_matmul(enc, ffn_gate_buf_, n_tokens, lw.ffn_down, nil, out_buf);
	}

	void encode_moe_router_topk(id<MTLComputeCommandEncoder> enc, uint32_t n_tokens) const
	{
		MoeRouterParams rp{};
		rp.n_tokens      = n_tokens;
		rp.n_experts     = cfg_.n_experts;
		rp.top_k         = cfg_.n_experts_used;
		rp.norm_weights  = cfg_.expert_weights_norm ? 1u : 0u;
		rp.weights_scale = cfg_.expert_weights_scale;

		[enc setComputePipelineState:pso_moe_router_];
		[enc setBuffer:moe_logits_buf_ offset:0 atIndex:0];
		[enc setBuffer:moe_exp_ids_buf_ offset:0 atIndex:1];
		[enc setBuffer:moe_exp_weights_buf_ offset:0 atIndex:2];
		[enc setBytes:&rp length:sizeof(rp) atIndex:3];
		const size_t tg_bytes = align16(static_cast<size_t>(cfg_.n_experts) * sizeof(float));
		[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(tg_bytes) atIndex:0];
		[enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1u, 1u)
		    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	void encode_moe_local_experts(id<MTLComputeCommandEncoder> enc,
				      const MetalLayerWeights &lw,
				      uint32_t n_tokens,
				      id<MTLBuffer> out_buf) const
	{
		if (lw.exp_end <= lw.exp_start || lw.ffn_down_exps.buf == nil) {
			encode_zero_f32(enc, out_buf, n_tokens * cfg_.d_model);
			return;
		}

		const uint32_t top_k    = cfg_.n_experts_used;
		const uint32_t d_ff_exp = cfg_.d_ff_expert;

		/* 1. Fused gate + up + SwiGLU for active local experts */
		{
			id<MTLBuffer> g_buf = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps.buf : lw.ffn_gate_exps.buf;
			id<MTLBuffer> u_buf = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps.buf : lw.ffn_up_exps.buf;
			const GgmlType g_type = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps.type : lw.ffn_gate_exps.type;
			const GgmlType u_type = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps.type : lw.ffn_up_exps.type;

			MoeGateUpParams gp{};
			gp.gate_exp_stride = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps.expert_stride
								  : lw.ffn_gate_exps.expert_stride;
			gp.up_exp_stride   = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps.expert_stride
								  : lw.ffn_up_exps.expert_stride;
			gp.up_base_offset  = lw.moe_fused_gate_up
					     ? (static_cast<uint64_t>(d_ff_exp) * lw.ffn_gate_up_exps.row_bytes)
					     : 0u;
			gp.n_tokens        = n_tokens;
			gp.top_k           = top_k;
			gp.d_model         = cfg_.d_model;
			gp.d_ff_exp        = d_ff_exp;
			gp.gate_row_bytes  = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps.row_bytes
								  : lw.ffn_gate_exps.row_bytes;
			gp.up_row_bytes    = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps.row_bytes
								  : lw.ffn_up_exps.row_bytes;
			gp.exp_start       = lw.exp_start;
			gp.exp_end         = lw.exp_end;
			gp.gate_type       = static_cast<uint32_t>(g_type);
			gp.up_type         = static_cast<uint32_t>(u_type);

			id<MTLComputePipelineState> pso = (g_type == u_type)
							  ? moe_gate_up_pso_for(g_type)
							  : pso_moe_gu_generic_;
			[enc setComputePipelineState:pso];
			[enc setBuffer:x_norm_buf_ offset:0 atIndex:0];
			[enc setBuffer:g_buf offset:0 atIndex:1];
			[enc setBuffer:u_buf offset:0 atIndex:2];
			[enc setBuffer:moe_exp_ids_buf_ offset:0 atIndex:3];
			[enc setBuffer:moe_act_buf_ offset:0 atIndex:4];
			[enc setBytes:&gp length:sizeof(gp) atIndex:5];

			const uint32_t row_tgs = (d_ff_exp + 3u) / 4u;
			[enc dispatchThreadgroups:MTLSizeMake(row_tgs, n_tokens * top_k, 1u)
			    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		}

		/* 2. Single-pass down projection + weighted reduction over active local experts */
		{
			MoeDownParams dp{};
			dp.down_exp_stride = lw.ffn_down_exps.expert_stride;
			dp.n_tokens        = n_tokens;
			dp.top_k           = top_k;
			dp.d_ff_exp        = d_ff_exp;
			dp.d_model         = cfg_.d_model;
			dp.down_row_bytes  = lw.ffn_down_exps.row_bytes;
			dp.exp_start       = lw.exp_start;
			dp.exp_end         = lw.exp_end;
			dp.pad             = 0u;

			id<MTLComputePipelineState> pso = moe_down_pso_for(lw.ffn_down_exps.type);
			[enc setComputePipelineState:pso];
			[enc setBuffer:moe_act_buf_ offset:0 atIndex:0];
			[enc setBuffer:lw.ffn_down_exps.buf offset:0 atIndex:1];
			[enc setBuffer:moe_exp_ids_buf_ offset:0 atIndex:2];
			[enc setBuffer:moe_exp_weights_buf_ offset:0 atIndex:3];
			[enc setBuffer:out_buf offset:0 atIndex:4];
			[enc setBytes:&dp length:sizeof(dp) atIndex:5];

			const uint32_t row_tgs = (cfg_.d_model + 3u) / 4u;
			[enc dispatchThreadgroups:MTLSizeMake(row_tgs, n_tokens, 1u)
			    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		}
	}

	void encode_shared_expert_add(id<MTLComputeCommandEncoder> enc,
				      const MetalLayerWeights &lw,
				      uint32_t n_tokens,
				      id<MTLBuffer> moe_out_buf) const
	{
		const uint32_t d_sh = lw.ffn_gate_shexp.R;
		const uint32_t n_sh = n_tokens * d_sh;

		encode_matmul(enc, x_norm_buf_, n_tokens, lw.ffn_gate_shexp, nil, shexp_gate_buf_);
		encode_matmul(enc, x_norm_buf_, n_tokens, lw.ffn_up_shexp,   nil, shexp_up_buf_);
		{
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

	void encode_full_layer(id<MTLComputeCommandEncoder> enc,
			       const MetalLayerWeights &lw,
			       MetalLayerState &st,
			       uint32_t pos,
			       uint32_t n_tokens,
			       uint32_t slot_id = 0u) const
	{
		encode_full_layer_impl(enc, lw, st, SlotBatchSpec::single(slot_id, pos, n_tokens));
	}

	void encode_full_layer_impl(id<MTLComputeCommandEncoder> enc,
				    const MetalLayerWeights &lw,
				    MetalLayerState &st,
				    const SlotBatchSpec &spec) const
	{
		const uint32_t n_tokens = spec.n_tokens;
		if (lw.has_ple)
			encode_ple_block_impl(enc, lw, st, spec);

		encode_attention_sublayer_impl(enc, lw, st, spec);

		encode_pre_ffn_norm(enc, lw, n_tokens);
		if (lw.is_moe) {
			encode_matmul(enc, x_norm_buf_, n_tokens, lw.ffn_gate_inp, nil, moe_logits_buf_);
			encode_moe_router_topk(enc, n_tokens);
			encode_moe_local_experts(enc, lw, n_tokens, proj_buf_);
			if (lw.has_shared_expert)
				encode_shared_expert_add(enc, lw, n_tokens, proj_buf_);
		} else {
			encode_dense_swiglu_body(enc, lw, n_tokens, proj_buf_);
		}
		encode_post_ffn_residual(enc, lw, n_tokens, proj_buf_);
	}

	/* ------------------------------------------------------------------ */
	/* Blit & wire transfer helpers                                       */
	/* ------------------------------------------------------------------ */

	int export_f32_buf_to_shared(id<MTLBuffer> src_buf,
				     size_t n_elems,
				     cinder_metal_buf_t *shared,
				     size_t byte_offset,
				     bool wire_f32,
				     size_t src_elem_offset = 0u)
	{
		struct cinder_metal_buf_info info;
		int rc = cinder_metal_buf_get_info(shared, &info);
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

	int import_f32_buf_from_shared(cinder_metal_buf_t *shared,
				       size_t byte_offset,
				       id<MTLBuffer> dst_buf,
				       size_t n_elems,
				       bool wire_f32)
	{
		struct cinder_metal_buf_info info;
		int rc = cinder_metal_buf_get_info(shared, &info);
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

	int copy_recurrent_states(bool to_snapshot)
	{
		if (states_.size() != layers_.size())
			return -EINVAL;
		if (!has_any_linear_ && !has_any_ple_)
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
			[cb commit];
			track_cb(cb);
		}
		return 0;
	}

	int transfer_layer_state(uint32_t layer,
				 uint32_t pos_start,
				 uint32_t n_tokens,
				 cinder_metal_buf_t *shared,
				 size_t byte_offset,
				 bool is_export)
	{
		if (experts_only_ || !shared || layer < layer_start_ || layer >= layer_end_)
			return -EINVAL;
		if (states_.size() != layers_.size())
			return -EINVAL;

		struct cinder_metal_buf_info info;
		int rc = cinder_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.mtl_buffer)
			return rc != 0 ? rc : -EIO;

		const size_t idx  = layer - layer_start_;
		const auto &lw    = layers_[idx];
		auto &st          = states_[idx];
		const size_t need = layer_state_bytes(layer, n_tokens);
		if (byte_offset > info.size || need > info.size - byte_offset)
			return -EINVAL;
		if ((byte_offset & 3u) != 0u)
			return -EINVAL;

		if (lw.kind == LayerKind::FullAttention) {
			if (pos_start > max_seq_len_ || n_tokens > max_seq_len_ - pos_start)
				return -EINVAL;
			if (!has_paged_kv_ || st.k_pool == nil || st.v_pool == nil)
				return -EINVAL;
			if (n_tokens == 0u && st.ple_conv_bytes == 0u)
				return sync();

			rc = sync();
			if (rc != 0)
				return rc;

			if (is_export && n_tokens > 0u) {
				if (kv_pool_.slot_num_blocks(0u) <
				    KvBlockPool::blocks_for_tokens(pos_start + n_tokens))
					return -EINVAL;
			}
			if (!is_export && n_tokens > 0u) {
				if (!kv_range_writable(0u, pos_start, n_tokens))
					return -EINVAL;
				int erc = kv_pool_.ensure_slot_blocks(0u, pos_start + n_tokens);
				if (erc != 0)
					return erc;
				const uint32_t b_first = pos_start >> kKvBlockShift;
				const uint32_t b_end   = KvBlockPool::blocks_for_tokens(pos_start + n_tokens);
				for (uint32_t b = b_first; b < b_end; b++) {
					if (!kv_pool_.is_block_writable(0u, b))
						return -EINVAL;
				}
			}

			const uint32_t nkvh    = cfg_.n_kv_heads;
			const size_t   k_bytes = static_cast<size_t>(n_tokens) * nkvh * k_row_bytes_;
			const size_t   v_bytes = static_cast<size_t>(n_tokens) * nkvh * v_row_bytes_;

			@autoreleasepool {
				id<MTLBuffer> shared_mtl = static_cast<id<MTLBuffer>>(info.mtl_buffer);
				void *shared_base = [shared_mtl contents];
				void *k_base_v    = [st.k_pool contents];
				void *v_base_v    = [st.v_pool contents];
				if (!shared_base || !k_base_v || !v_base_v)
					return -EIO;
				auto *shared_p = static_cast<uint8_t *>(shared_base) + byte_offset;
				auto *k_base   = static_cast<uint8_t *>(k_base_v);
				auto *v_base   = static_cast<uint8_t *>(v_base_v);

				if (n_tokens > 0u) {
					uint8_t *sh_k = shared_p;
					uint8_t *sh_v = shared_p + k_bytes;
					for (uint32_t t = 0u; t < n_tokens; t++) {
						const uint32_t p = pos_start + t;
						const uint32_t phys = kv_pool_.lookup_block(0u, p >> kKvBlockShift);
						if (phys == kInvalidKvBlock)
							return -EINVAL;
						const uint32_t off_in_blk = p & (kKvBlockSize - 1u);
						for (uint32_t kvh = 0u; kvh < nkvh; kvh++) {
							const uint64_t k_off = kv_pool_row_offset(
								phys, kvh, off_in_blk, nkvh, k_row_bytes_);
							const uint64_t v_off = kv_pool_row_offset(
								phys, kvh, off_in_blk, nkvh, v_row_bytes_);
							const size_t sk_off = (static_cast<size_t>(t) * nkvh + kvh) * k_row_bytes_;
							const size_t sv_off = (static_cast<size_t>(t) * nkvh + kvh) * v_row_bytes_;
							if (is_export) {
								std::memcpy(sh_k + sk_off, k_base + k_off, k_row_bytes_);
								std::memcpy(sh_v + sv_off, v_base + v_off, v_row_bytes_);
							} else {
								std::memcpy(k_base + k_off, sh_k + sk_off, k_row_bytes_);
								std::memcpy(v_base + v_off, sh_v + sv_off, v_row_bytes_);
							}
						}
					}
				}

				size_t cur_rel = k_bytes + v_bytes;
				if (lw.has_qsa && st.idx_k_raw != nil && n_tokens > 0u) {
					const size_t qsa_off   = static_cast<size_t>(pos_start) * cfg_.indexer_head_dim * sizeof(float);
					const size_t qsa_bytes = static_cast<size_t>(n_tokens) * cfg_.indexer_head_dim * sizeof(float);
					void *qsa_base = [st.idx_k_raw contents];
					if (!qsa_base)
						return -EIO;
					auto *qsa_p = static_cast<uint8_t *>(qsa_base) + qsa_off;
					if (is_export)
						std::memcpy(shared_p + cur_rel, qsa_p, qsa_bytes);
					else
						std::memcpy(qsa_p, shared_p + cur_rel, qsa_bytes);
					cur_rel += qsa_bytes;
				}
				if (st.ple_conv_bytes > 0u && st.ple_conv_state != nil) {
					void *ple_base = [st.ple_conv_state contents];
					if (!ple_base)
						return -EIO;
					if (is_export)
						std::memcpy(shared_p + cur_rel, ple_base, st.ple_conv_bytes);
					else
						std::memcpy(ple_base, shared_p + cur_rel, st.ple_conv_bytes);
				}
				if (!is_export && lw.has_qsa && n_tokens > 0u) {
					const uint32_t b_start = pos_start / lw.qsa_kpool;
					const uint32_t b_end   = (pos_start + n_tokens) / lw.qsa_kpool;
					if (b_end > b_start) {
						id<MTLCommandBuffer> cb = [queue_ commandBuffer];
						if (cb == nil)
							return -ENOMEM;
						id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
						if (enc == nil)
							return -ENOMEM;
						encode_qsa_pool_range(enc, lw, st, b_start, b_end);
						[enc endEncoding];
						rc = commit_and_wait(cb);
						if (rc != 0)
							return rc;
					}
				}
			}
			return 0;
		}

		@autoreleasepool {
			id<MTLBuffer> shared_mtl = static_cast<id<MTLBuffer>>(info.mtl_buffer);
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;
			id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
			if (blit == nil)
				return -ENOMEM;

			size_t cur_off = byte_offset;
			{
				if (st.conv_bytes > 0u && st.conv_state != nil) {
					if (is_export) {
						[blit copyFromBuffer:st.conv_state
							sourceOffset:0u
							    toBuffer:shared_mtl
						   destinationOffset:static_cast<NSUInteger>(cur_off)
								size:static_cast<NSUInteger>(st.conv_bytes)];
					} else {
						[blit copyFromBuffer:shared_mtl
							sourceOffset:static_cast<NSUInteger>(cur_off)
							    toBuffer:st.conv_state
						   destinationOffset:0u
								size:static_cast<NSUInteger>(st.conv_bytes)];
					}
					cur_off += st.conv_bytes;
				}
				if (st.s_bytes > 0u && st.delta_s != nil) {
					if (is_export) {
						[blit copyFromBuffer:st.delta_s
							sourceOffset:0u
							    toBuffer:shared_mtl
						   destinationOffset:static_cast<NSUInteger>(cur_off)
								size:static_cast<NSUInteger>(st.s_bytes)];
					} else {
						[blit copyFromBuffer:shared_mtl
							sourceOffset:static_cast<NSUInteger>(cur_off)
							    toBuffer:st.delta_s
						   destinationOffset:0u
								size:static_cast<NSUInteger>(st.s_bytes)];
					}
					cur_off += st.s_bytes;
				}
			}

			if (st.ple_conv_bytes > 0u && st.ple_conv_state != nil) {
				if (is_export) {
					[blit copyFromBuffer:st.ple_conv_state
						sourceOffset:0u
						    toBuffer:shared_mtl
					   destinationOffset:static_cast<NSUInteger>(cur_off)
							size:static_cast<NSUInteger>(st.ple_conv_bytes)];
				} else {
					[blit copyFromBuffer:shared_mtl
						sourceOffset:static_cast<NSUInteger>(cur_off)
						    toBuffer:st.ple_conv_state
					   destinationOffset:0u
							size:static_cast<NSUInteger>(st.ple_conv_bytes)];
				}
			}

			[blit endEncoding];
			rc = commit_and_wait(cb);
		}
		return rc;
	}

	/* ------------------------------------------------------------------ */
	/* Member fields                                                      */
	/* ------------------------------------------------------------------ */

	cinder_metal_ctx_t  *mctx_         = nullptr;
	bool                 owns_mctx_    = false;
	std::string          device_name_;
	const ModelStore    *active_store_ = nullptr;
	std::vector<uint8_t> upload_scratch_;

	id<MTLDevice>                     device_        = nil;
	id<MTLCommandQueue>               queue_         = nil;
	id<MTLLibrary>                    library_       = nil;
	std::vector<id<MTLCommandBuffer>> pending_cbs_;
	bool                              pending_error_ = false;
	id<MTLBuffer>                     dummy_buf_     = nil;

	/* Compiled compute pipelines */
	id<MTLComputePipelineState> pso_embed_         = nil;
	id<MTLComputePipelineState> pso_rmsnorm_       = nil;
	id<MTLComputePipelineState> pso_matmul_f32_    = nil;
	id<MTLComputePipelineState> pso_matmul_f16_    = nil;
	id<MTLComputePipelineState> pso_matmul_bf16_   = nil;
	id<MTLComputePipelineState> pso_matmul_q4_0_   = nil;
	id<MTLComputePipelineState> pso_matmul_q5_0_   = nil;
	id<MTLComputePipelineState> pso_matmul_q5_1_   = nil;
	id<MTLComputePipelineState> pso_matmul_q8_0_   = nil;
	id<MTLComputePipelineState> pso_matmul_q4_k_   = nil;
	id<MTLComputePipelineState> pso_matmul_q5_k_   = nil;
	id<MTLComputePipelineState> pso_matmul_q6_k_   = nil;
	id<MTLComputePipelineState> pso_matmul_iq4_nl_      = nil;
	id<MTLComputePipelineState> pso_matmul_mlx_q4_g32_  = nil;
	id<MTLComputePipelineState> pso_matmul_mlx_q4_g64_  = nil;
	id<MTLComputePipelineState> pso_matmul_mlx_q4_g128_ = nil;
	id<MTLComputePipelineState> pso_matmul_mlx_q8_g32_  = nil;
	id<MTLComputePipelineState> pso_matmul_mlx_q8_g64_  = nil;
	id<MTLComputePipelineState> pso_matmul_mlx_q8_g128_ = nil;
	id<MTLComputePipelineState> pso_split_q_       = nil;
	id<MTLComputePipelineState> pso_rope_          = nil;
	id<MTLComputePipelineState> pso_kv_write_      = nil;
	id<MTLComputePipelineState> pso_gqa_attn_      = nil;
	id<MTLComputePipelineState> pso_swiglu_        = nil;
	id<MTLComputePipelineState> pso_add_res_       = nil;
	id<MTLComputePipelineState> pso_zero_f32_      = nil;
	id<MTLComputePipelineState> pso_concat_2d_     = nil;
	id<MTLComputePipelineState> pso_conv1d_        = nil;
	id<MTLComputePipelineState> pso_deltanet_      = nil;
	id<MTLComputePipelineState> pso_pack_f16_      = nil;
	id<MTLComputePipelineState> pso_unpack_f16_    = nil;
	id<MTLComputePipelineState> pso_add_f16_       = nil;

	id<MTLComputePipelineState> pso_moe_router_       = nil;
	id<MTLComputePipelineState> pso_moe_gu_f32_       = nil;
	id<MTLComputePipelineState> pso_moe_gu_f16_       = nil;
	id<MTLComputePipelineState> pso_moe_gu_bf16_      = nil;
	id<MTLComputePipelineState> pso_moe_gu_q4_0_      = nil;
	id<MTLComputePipelineState> pso_moe_gu_q5_0_      = nil;
	id<MTLComputePipelineState> pso_moe_gu_q5_1_      = nil;
	id<MTLComputePipelineState> pso_moe_gu_q8_0_      = nil;
	id<MTLComputePipelineState> pso_moe_gu_q4_k_      = nil;
	id<MTLComputePipelineState> pso_moe_gu_q5_k_      = nil;
	id<MTLComputePipelineState> pso_moe_gu_q6_k_      = nil;
	id<MTLComputePipelineState> pso_moe_gu_iq4_nl_       = nil;
	id<MTLComputePipelineState> pso_moe_gu_mlx_q4_g32_   = nil;
	id<MTLComputePipelineState> pso_moe_gu_mlx_q4_g64_   = nil;
	id<MTLComputePipelineState> pso_moe_gu_mlx_q4_g128_  = nil;
	id<MTLComputePipelineState> pso_moe_gu_mlx_q8_g32_   = nil;
	id<MTLComputePipelineState> pso_moe_gu_mlx_q8_g64_   = nil;
	id<MTLComputePipelineState> pso_moe_gu_mlx_q8_g128_  = nil;
	id<MTLComputePipelineState> pso_moe_gu_generic_      = nil;
	id<MTLComputePipelineState> pso_moe_down_f32_     = nil;
	id<MTLComputePipelineState> pso_moe_down_f16_     = nil;
	id<MTLComputePipelineState> pso_moe_down_bf16_    = nil;
	id<MTLComputePipelineState> pso_moe_down_q4_0_    = nil;
	id<MTLComputePipelineState> pso_moe_down_q5_0_    = nil;
	id<MTLComputePipelineState> pso_moe_down_q5_1_    = nil;
	id<MTLComputePipelineState> pso_moe_down_q8_0_    = nil;
	id<MTLComputePipelineState> pso_moe_down_q4_k_    = nil;
	id<MTLComputePipelineState> pso_moe_down_q5_k_    = nil;
	id<MTLComputePipelineState> pso_moe_down_q6_k_    = nil;
	id<MTLComputePipelineState> pso_moe_down_iq4_nl_      = nil;
	id<MTLComputePipelineState> pso_moe_down_mlx_q4_g32_  = nil;
	id<MTLComputePipelineState> pso_moe_down_mlx_q4_g64_  = nil;
	id<MTLComputePipelineState> pso_moe_down_mlx_q4_g128_ = nil;
	id<MTLComputePipelineState> pso_moe_down_mlx_q8_g32_  = nil;
	id<MTLComputePipelineState> pso_moe_down_mlx_q8_g64_  = nil;
	id<MTLComputePipelineState> pso_moe_down_mlx_q8_g128_ = nil;
	id<MTLComputePipelineState> pso_shexp_gate_add_   = nil;

	id<MTLComputePipelineState> pso_mhc_broadcast_      = nil;
	id<MTLComputePipelineState> pso_mhc_rmsnorm_        = nil;
	id<MTLComputePipelineState> pso_mhc_split_silu_     = nil;
	id<MTLComputePipelineState> pso_mhc_mix_gated_      = nil;
	id<MTLComputePipelineState> pso_mhc_combine_        = nil;
	id<MTLComputePipelineState> pso_mhc_mean_collapse_  = nil;

	id<MTLComputePipelineState> pso_qsa_write_raw_    = nil;
	id<MTLComputePipelineState> pso_qsa_pool_         = nil;
	id<MTLComputePipelineState> pso_qsa_select_       = nil;
	id<MTLComputePipelineState> pso_gqa_attn_sparse_  = nil;

	id<MTLComputePipelineState> pso_ple_gate_value_   = nil;
	id<MTLComputePipelineState> pso_ple_conv1d_       = nil;
	id<MTLComputePipelineState> pso_ple_add_res_      = nil;

	id<MTLComputePipelineState> pso_rope_batched_     = nil;
	id<MTLComputePipelineState> pso_conv1d_batched_   = nil;
	id<MTLComputePipelineState> pso_deltanet_batched_ = nil;

	id<MTLComputePipelineState> pso_kv_write_paged_     = nil;
	id<MTLComputePipelineState> pso_gqa_paged_          = nil;
	id<MTLComputePipelineState> pso_gqa_paged_splitk_   = nil;
	id<MTLComputePipelineState> pso_gqa_splitk_reduce_  = nil;

	/* Stage 2b.4 paged KV pool & Split-K FlashDecoding state */
	static constexpr uint32_t kMaxSplitK     = 32u;
	static constexpr uint32_t kSplitKMinSeq  = 512u;
	static constexpr uint32_t kMetalTargetWg = 160u;

	KvBlockPool   kv_pool_;
	KvCacheType   kv_type_k_        = KvCacheType::F16;
	KvCacheType   kv_type_v_        = KvCacheType::F16;
	size_t        k_row_bytes_      = 0u;
	size_t        v_row_bytes_      = 0u;
	bool          has_paged_kv_     = false;
	id<MTLBuffer> block_table_buf_  = nil;
	id<MTLBuffer> splitk_o_buf_     = nil;
	id<MTLBuffer> splitk_ml_buf_    = nil;
	uint32_t      splitk_cap_items_ = 0u;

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
	bool        has_any_gate_          = false;
	bool        has_any_moe_           = false;
	bool        has_any_shexp_         = false;
	bool        has_any_qsa_           = false;
	bool        has_any_ple_           = false;
	bool        rec_history_enabled_   = false;
	uint32_t    rec_history_max_slots_ = 0u;
	uint32_t    hist_alloc_slots_      = 0u;
	uint32_t    h_nextn_first_t_       = 0u;
	uint32_t    h_nextn_tokens_        = 0u;
	uint32_t    last_hidden_tokens_    = 0u;
	uint32_t    mtp_h_tokens_          = 0u;
	size_t      mtp_h_cap_             = 0u;

	/* Lazy host-mmap PLE table view (NEVER uploaded to Metal) */
	const uint8_t     *ple_table_data_      = nullptr;
	GgmlType           ple_table_type_      = GgmlType::Unknown;
	uint32_t           ple_table_row_bytes_ = 0u;
	uint64_t           ple_table_rows_      = 0u;
	float              ple_table_scale_     = 1.0f;
	std::vector<std::vector<int32_t>> ple_token_history_slots_;

	/* Weights & state */
	MetalWeight                    token_embd_;
	MetalWeight                    lm_head_;
	id<MTLBuffer>                  output_norm_w_ = nil;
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
	id<MTLBuffer> hidden_buf_          = nil;
	id<MTLBuffer> x_norm_buf_          = nil;
	id<MTLBuffer> proj_buf_            = nil;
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
	id<MTLBuffer> ffn_gate_buf_        = nil;
	id<MTLBuffer> ffn_up_buf_          = nil;
	id<MTLBuffer> moe_logits_buf_      = nil;
	id<MTLBuffer> moe_exp_ids_buf_     = nil;
	id<MTLBuffer> moe_exp_weights_buf_ = nil;
	id<MTLBuffer> moe_act_buf_         = nil;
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
	id<MTLBuffer> mtp_h_buf_           = nil;
	id<MTLBuffer> mtp_e_buf_           = nil;
	id<MTLBuffer> mtp_h_norm_buf_      = nil;
	id<MTLBuffer> mtp_eh_buf_          = nil;
	id<MTLBuffer> mtp_hidden_buf_      = nil;
	id<MTLBuffer> logits_buf_          = nil;
};

} /* anonymous namespace */

std::unique_ptr<ComputeBackend> create_metal_backend(cinder_metal_ctx_t *mctx)
{
	auto backend = std::make_unique<MetalBackend>();
	if (backend->init(mctx) != 0)
		return nullptr;
	return backend;
}

} /* namespace cinder */
