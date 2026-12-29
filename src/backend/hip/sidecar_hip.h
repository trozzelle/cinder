/*
 * Cinder: engine/sidecar_hip.h
 *
 * Standalone AMD HIP 7 / NVIDIA CUDA sidecar speculative drafter host
 * (DFlash2 parallel block-diffusion and EAGLE-3 autoregressive chain),
 * consuming HipRuntime, HipQuantRegistry, and HipSidecarTargetBridge
 * without duplicating GPU runtime bring-up (ADR 0003).
 */
#ifndef CINDER_ENGINE_SIDECAR_HIP_H
#define CINDER_ENGINE_SIDECAR_HIP_H

#include "backend/common/backend.h"
#include "formats/dflash2_model.h"
#include "formats/eagle3_model.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "backend/hip/hip_runtime.h"
#include "backend/common/sidecar_host.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cinder
{

/*
 * One DFlash2 drafter layer on the target's GPU: F32 norms / biases, dense F16 matrices,
 * and the F32 context KV ring (absolute position p lives in slot p % kv_cap).
 */
struct HipDflash2Layer {
	void *input_ln_w = nullptr;
	void *post_ln_w = nullptr;
	HipWeight q_proj;
	HipWeight k_proj;
	HipWeight v_proj;
	HipWeight o_proj;
	void *q_bias = nullptr;
	void *k_bias = nullptr;
	void *v_bias = nullptr;
	void *o_bias = nullptr;
	void *q_norm_w = nullptr; /* float [head_dim] (absent: no per-head Q norm) */
	void *k_norm_w = nullptr;
	/*
	 * DFlashGroupedConv around attention / the MLP (absent: no convolution): the F16 kernel projection
	 * [2 * taps * groups, H] and the F32 base kernel [2, taps, H].
	 */
	HipWeight attn_conv_proj;
	void *attn_conv_base = nullptr;
	HipWeight mlp_conv_proj;
	void *mlp_conv_base = nullptr;
	HipWeight gate_proj;
	HipWeight up_proj;
	HipWeight down_proj;
	void *ring_k = nullptr; /* float [kv_cap, n_kv * head_dim] */
	void *ring_v = nullptr;
};

/*
 * A resident DFlash2 drafter: weights, KV rings and scratch. Every device allocation it owns is recorded in
 * allocs, so a failed load or a reload frees exactly what it made.
 */
struct HipDflash2 {
	bool loaded = false;
	DFlash2Config cfg;
	uint32_t H = 0u, I = 0u, n_head = 0u, n_kv = 0u, head_dim = 0u, q_dim = 0u, kv_dim = 0u;
	uint32_t B = 0u, V = 0u, kv_cap = 0u, n_taps = 0u;
	uint32_t R = 0u;    /* selector rank */
	uint32_t topk = 1u; /* candidates per draft position (1 = plain argmax, no selector) */
	uint32_t ks = 0u;   /* DFlashGroupedConv taps (0 = no conv) */
	uint32_t group_size = 0u;
	bool has_selector = false;
	bool own_embed = false; /* the checkpoint ships embed_tokens; else the target's embedding */
	bool own_head = false;  /* the checkpoint ships lm_head; else the target's */
	bool head_2b = false;   /* own lm_head scored through the 2-bit draft plane */
	HipWeight fc;           /* [H, n_taps * d_model] */
	void *fc_b = nullptr;
	void *hidden_norm_w = nullptr;
	void *norm_w = nullptr;
	std::vector<HipDflash2Layer> layers;
	HipWeight embed;              /* own embedding table [V rows, H] */
	HipWeight head;               /* own dense lm_head [V rows, H] (own_head && !head_2b) */
	void *head_codes2 = nullptr;  /* uint32 [H / 16, V] 2-bit draft plane */
	void *head_scales2 = nullptr; /* fp16 [H / 128, V] */
	HipWeight sel_proj;           /* [R, H] */
	void *pred_cb = nullptr;      /* fp16 [selector vocab, R] */
	void *succ_cb = nullptr;
	/* scratch (one draft block / one ingest chunk) */
	void *x = nullptr, *xn = nullptr, *xc = nullptr, *q = nullptr, *k = nullptr, *v = nullptr,
	     *attn = nullptr;
	void *proj = nullptr, *conv = nullptr, *craw = nullptr, *gate = nullptr, *up = nullptr,
	     *out_h = nullptr;
	void *logits = nullptr, *proj_h = nullptr, *topk_ids = nullptr, *topk_unary = nullptr;
	void *out_tok = nullptr, *tok_ids = nullptr;
	void *ctx_raw = nullptr, *ctx_proj = nullptr, *ctx_k = nullptr, *ctx_v = nullptr;
	std::vector<void *> allocs;
	std::vector<int32_t> host_tok_ids;
	std::vector<int32_t> host_out_tok;
};

/*
 * One EAGLE-3 drafter layer on the target's GPU: F32 norms / biases, dense F16 projections, and linear F32
 * KV cache ([kv_cap, n_kv * head_dim]). Every device allocation belongs to HipEagle3::allocs.
 */
struct HipEagle3Layer {
	uint32_t attn_in_dim =
		0u; /* 2 * hidden_size on layer 0 (standard EAGLE-3) or hidden_size */
	void *input_ln_w = nullptr;
	void *hidden_norm_w = nullptr; /* optional */
	void *post_ln_w = nullptr;
	HipWeight q_proj;
	HipWeight k_proj;
	HipWeight v_proj;
	HipWeight o_proj;
	void *q_bias = nullptr;
	void *k_bias = nullptr;
	void *v_bias = nullptr;
	void *o_bias = nullptr;
	void *q_norm_w = nullptr;
	void *k_norm_w = nullptr;
	HipWeight gate_proj;
	HipWeight up_proj;
	HipWeight down_proj;
	void *k_cache = nullptr;
	void *v_cache = nullptr;
};

/*
 * Resident EAGLE-3 speculative drafter: weights, KV cache, and step scratch.
 */
struct HipEagle3 {
	bool loaded = false;
	Eagle3Config cfg;
	uint32_t H = 0u, I = 0u, n_head = 0u, n_kv = 0u, head_dim = 0u, q_dim = 0u, kv_dim = 0u;
	uint32_t V = 0u, DV = 0u, n_taps = 0u;
	uint32_t kv_cap = 0u;
	uint32_t kv_len = 0u;
	uint64_t origin = 0u;
	uint64_t next_pos = 0u;
	uint32_t draft_cap = 0u;
	bool has_seed_hidden = false;
	bool own_embed = false;
	bool own_head = false;
	bool head_2b = false;
	HipWeight fc;
	void *fc_b = nullptr;
	void *norm_w = nullptr;
	void *d2t_dev = nullptr;
	std::vector<int32_t> host_d2t;
	std::vector<HipEagle3Layer> layers;
	HipWeight embed;
	HipWeight head;
	void *head_codes2 = nullptr;
	void *head_scales2 = nullptr;
	/* scratch */
	void *x = nullptr, *xn = nullptr, *cat_in = nullptr;
	void *q = nullptr, *k = nullptr, *v = nullptr, *attn = nullptr, *proj = nullptr;
	void *gate = nullptr, *up = nullptr;
	void *ctx_fused = nullptr, *ctx_emb = nullptr, *ctx_hid = nullptr;
	void *seed_hidden = nullptr, *seed_bak = nullptr;
	void *cur_tok = nullptr, *tok_ids = nullptr, *out_tok = nullptr, *logits_steps = nullptr;
	std::vector<void *> allocs;
	std::vector<int32_t> host_tok_ids;
	std::vector<int32_t> host_out_tok;
	std::vector<float> host_logits_dv;
};

struct HipSidecarCoreKernels {
	hipFunction_t rmsnorm = nullptr;
	hipFunction_t swiglu = nullptr;
	hipFunction_t add_residual = nullptr;
	hipFunction_t head_screen_draft_2b = nullptr; /* optional */
};

/*
 * HIP target-trunk adapter bridge connecting HipBackend to SidecarHipHost.
 * Composes per-operation SidecarTargetBridge snapshots with HIP runtime
 * stream/kernel coordination hooks.
 */
struct HipSidecarTargetBridge {
	void *ctx = nullptr;

	void (*snapshot_bridge)(void *ctx, SidecarTargetBridge &out_bridge,
	                        HipSidecarCoreKernels &out_kernels, void *&out_dummy_buf,
	                        MatmulPath &out_matmul_path, uint32_t &out_fast_prefill_min_tokens,
	                        HeadScreenMode &out_head_screen_mode,
	                        bool &out_tap_capture_ready) = nullptr;

	int (*validate_tap_layers)(void *ctx, const std::vector<uint32_t> &ids,
	                           std::string *why) = nullptr;

	void (*on_drafter_loaded)(void *ctx, const std::vector<uint32_t> &tap_layers) = nullptr;
	void (*on_tap_capture_resolved)(void *ctx, hipFunction_t tap_fn) = nullptr;
	void (*clear_tap_stage_rows)(void *ctx) = nullptr;
	void (*mark_stream_dirty)(void *ctx) = nullptr;
	int (*sync_stream)(void *ctx) = nullptr;
	int (*apply_target_lm_head_lora)(void *ctx, const void *x, uint32_t n_tokens,
	                                 void *y) = nullptr;
};

class SidecarHipHost final : public SidecarDrafterHost
{
public:
	SidecarHipHost(HipRuntime &rt, HipQuantRegistry &qreg, HipSidecarTargetBridge bridge);
	~SidecarHipHost() override;

	SidecarHipHost(const SidecarHipHost &) = delete;
	SidecarHipHost &operator=(const SidecarHipHost &) = delete;

	bool resolve_dflash2_kernels(std::string *err = nullptr);
	bool dflash2_kernels_ready() const
	{
		return d2_kernels_ready_;
	}
	int validate_tap_layers_for_loaded(const std::vector<uint32_t> &layer_ids) const;
	void unload();

	int load(SidecarDrafterKind kind, const std::string &dir,
	         std::string *err = nullptr) override;
	bool has_loaded(SidecarDrafterKind kind) const override;
	uint32_t max_draft_tokens() const override;
	uint32_t block_size() const override;
	int propose(int32_t anchor_token, uint32_t pos, uint32_t max_drafts,
	            SidecarDraftResult &out, bool want_logits = false,
	            std::string *err = nullptr) override;
	int commit_taps(const int32_t *accepted_tokens, uint32_t n_accepted) override;
	int rollback_kv(size_t new_kv_len, std::string *err = nullptr) override;
	int reset_state() override;

private:
	struct TargetView {
		SidecarTargetBridge bridge;
		HipSidecarCoreKernels kernels;
		void *dummy_buf = nullptr;
		MatmulPath matmul_path = MatmulPath::Auto;
		uint32_t fast_prefill_min_tokens = 0u;
		HeadScreenMode head_screen_mode = HeadScreenMode::Auto;
		bool tap_capture_ready = false;
	};

	TargetView snapshot_target() const;
	void mark_stream_dirty() const;
	int sync() const;
	void clear_tap_stage_rows() const;

	void *alloc_dev(size_t bytes) const;
	void free_dev(void *&ptr) const;
	int memcpy_async(void *dst, const void *src, size_t bytes, int kind) const;
	int upload_raw_dev_rc(const void *data, size_t bytes, void *&out_ptr) const;

	static int launch_kernel_thunk(void *ctx, hipFunction_t fn, unsigned int gx,
	                               unsigned int gy, unsigned int gz, unsigned int bx,
	                               unsigned int by, unsigned int bz, unsigned int shared_bytes,
	                               void **params);
	int launch_kernel(hipFunction_t fn, unsigned int gx, unsigned int gy, unsigned int gz,
	                  unsigned int bx, unsigned int by, unsigned int bz,
	                  unsigned int shared_bytes, void **params) const;

	template <typename... Args>
	int launch(hipFunction_t fn, unsigned int gx, unsigned int gy, unsigned int bx,
	           unsigned int shared_bytes, Args... args) const
	{
		if constexpr (sizeof...(Args) == 0) {
			return launch_kernel(fn, gx, gy, 1u, bx, 1u, 1u, shared_bytes, nullptr);
		} else {
			static_assert((is_hip_kernel_arg_v<Args> && ...),
			              "HIP kernel arguments must be trivially copyable");
			void *params[] = {const_cast<void *>(static_cast<const void *>(&args))...};
			return launch_kernel(fn, gx, gy, 1u, bx, 1u, 1u, shared_bytes, params);
		}
	}

	HipQuantLaunchCtx make_quant_launch_ctx(const TargetView &tv,
	                                        MatmulPath path_override) const;
	int launch_rmsnorm(const TargetView &tv, void *x, uint32_t x_elem_offset, void *w,
	                   void *out, uint32_t n_rows, uint32_t dim, float eps) const;
	int launch_matmul(const TargetView &tv, void *x, uint32_t n_tokens, const HipWeight &w,
	                  void *bias, void *y) const;
	int launch_matmul_fp32(const TargetView &tv, void *x, uint32_t n_tokens, const HipWeight &w,
	                       void *bias, void *y) const;
	int launch_head_matmul(const TargetView &tv, bool own_head, void *x, uint32_t n_tokens,
	                       const HipWeight &w, void *y) const;
	int launch_add_residual(const TargetView &tv, void *h, void *delta, uint32_t count) const;
	int resolve_core_kernels(const HipSidecarCoreKernels &bridge_kernels, std::string *err);
	int resolve_tap_capture_kernel(bool tap_capture_ready, std::string *err);
	int resolve_head_norm_rope_kernel(std::string *err);
	int ensure_dummy_buf(void *bridge_dummy_buf, std::string *err);

	void *drafter_alloc(std::vector<void *> &allocs, size_t bytes) const;
	int drafter_upload_f32(std::vector<void *> &allocs, const std::vector<float> &v,
	                       size_t expected, void *&out) const;
	int drafter_upload_f16_buf(std::vector<void *> &allocs, const float *src, size_t rows,
	                           size_t cols, void *&out_buf) const;
	int drafter_upload_f16_matrix(std::vector<void *> &allocs, const std::vector<float> &w,
	                              uint32_t K, uint32_t R, HipWeight &out) const;
	int drafter_build_head(const TargetView &tv, std::vector<void *> &allocs,
	                       const std::vector<float> &lm_head, uint32_t V, uint32_t H,
	                       HipWeight &out_head, void *&out_codes2, void *&out_scales2,
	                       bool &out_head_2b) const;
	int drafter_head_norm_rope(void *x, void *norm_w, uint32_t n_rows, uint32_t n_heads,
	                           uint32_t head_dim, float rms_eps, uint32_t pos0,
	                           float rope_theta) const;

	/* DFlash2 */
	void d2_restart(uint64_t at);
	void release_dflash2(HipDflash2 &m);
	int build_dflash2(const TargetView &tv, const DFlash2ModelStore &store, HipDflash2 &m,
	                  std::string *err) const;
	int load_dflash2_drafter(const std::string &dir, std::string *err);
	int commit_dflash2_taps(const TargetView &tv, uint32_t n_accepted_tokens);
	int run_dflash2_draft_block(const TargetView &tv, int32_t anchor_token, uint32_t pos,
	                            uint32_t max_drafts, std::vector<int32_t> &out_tokens,
	                            std::vector<float> *out_logits, std::string *err);
	int rollback_dflash2_kv(size_t new_kv_len, std::string *err);
	int reset_dflash2_state();
	int d2_head_norm_rope(void *x, void *norm_w, uint32_t n_rows, uint32_t n_heads,
	                      uint32_t pos0) const;
	int d2_ingest(const TargetView &tv, uint32_t row0, uint32_t count,
	              uint64_t abs_first) const;
	int d2_conv_side(void *rows, void *base, uint32_t side, void *out) const;
	int d2_enqueue_draft(const TargetView &tv, int32_t anchor_token, uint32_t pos,
	                     std::vector<float> *logits_out);
	int d2_draft_pass(const TargetView &tv, int32_t anchor_token, uint32_t pos,
	                  std::vector<float> *logits_out);

	/* EAGLE-3 */
	int resolve_eagle3_kernels(bool tap_capture_ready, std::string *err);
	void release_eagle3(HipEagle3 &m);
	void e3_replace_alloc(HipEagle3 &m, void *old_ptr, void *new_ptr) const;
	int ensure_eagle3_kv_cap(uint32_t need_len);
	int ensure_eagle3_draft_cap(uint32_t need_steps);
	int build_eagle3(const TargetView &tv, const Eagle3ModelStore &store, HipEagle3 &m,
	                 std::string *err) const;
	int load_eagle3_drafter(const std::string &dir, std::string *err);
	int commit_eagle3_taps(const TargetView &tv, const int32_t *accepted_tokens,
	                       uint32_t n_accepted_tokens);
	int run_eagle3_draft_chain(const TargetView &tv, int32_t anchor_token, uint32_t pos,
	                           uint32_t n_steps, std::vector<int32_t> &out_tokens,
	                           std::vector<float> *out_logits, std::string *err);
	int rollback_eagle3_kv(size_t new_kv_len, std::string *err);
	int reset_eagle3_state();
	int e3_forward_steps(const TargetView &tv, void *emb_buf, void *hid_buf, uint32_t n_rows,
	                     uint32_t pos_base, uint32_t kv_start, void *out_buf,
	                     bool *kv_written = nullptr) const;
	int e3_enqueue_draft_chain(const TargetView &tv, int32_t anchor_token, uint32_t pos,
	                           uint32_t n_steps, std::vector<float> *logits_out);

	HipRuntime &rt_;
	HipQuantRegistry &qreg_;
	HipSidecarTargetBridge bridge_{};

	bool core_kernels_ready_ = false;
	bool core_head_screen_checked_ = false;
	bool tap_capture_resolved_ = false;
	bool d2_kernels_probed_ = false;
	bool d2_kernels_ready_ = false;
	std::string d2_kernels_err_;
	void *dummy_buf_ = nullptr;
	hipFunction_t fn_core_rmsnorm_ = nullptr;
	hipFunction_t fn_core_swiglu_ = nullptr;
	hipFunction_t fn_core_add_res_ = nullptr;
	hipFunction_t fn_core_head_screen_2b_ = nullptr;
	hipFunction_t fn_tap_capture_ = nullptr;
	hipFunction_t fn_d2_head_norm_rope_ = nullptr;
	hipFunction_t fn_d2_ring_store_ = nullptr;
	hipFunction_t fn_d2_causal_conv_ = nullptr;
	hipFunction_t fn_d2_attn_ = nullptr;
	hipFunction_t fn_d2_topk_ = nullptr;
	hipFunction_t fn_d2_greedy_ = nullptr;
	hipFunction_t fn_e3_concat_norm_ = nullptr;
	hipFunction_t fn_e3_kv_append_ = nullptr;
	hipFunction_t fn_e3_causal_gqa_ = nullptr;
	hipFunction_t fn_e3_argmax_d2t_ = nullptr;

	HipDflash2 d2_;
	HipEagle3 e3_;
	uint64_t d2_ring_lo_ = 0u;  /* oldest position still valid in the rings */
	uint64_t d2_next_pos_ = 0u; /* the rings hold [d2_ring_lo_, d2_next_pos_) */
};

std::unique_ptr<SidecarDrafterHost>
make_hip_sidecar_drafter_host(HipRuntime &rt, HipQuantRegistry &qreg,
                              const HipSidecarTargetBridge &bridge);

} /* namespace cinder */

#endif /* CINDER_ENGINE_SIDECAR_HIP_H */
