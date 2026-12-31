#include "backend/hip_mock/hip_mock_dflash2_helpers.h"

#include <cstring>

namespace cinder::hip_mock_test
{

/*
 * Synthetic DFlash2DraftModel checkpoint in the layout of RadixArk/Qwen4-35B-A3B-Dflash2: 2 layers, hidden 32, block 8,
 * sliding window 8, a linear two-sided DFlashGroupedConv around every attention and MLP (attention_conv / mlp_conv:
 * base_kernel [2, taps, H] + kernel_projection [2 * taps * groups, H], BF16), a rank-16 candidate_selector and mask token
 * 15, cut for a target of residual width `target_d` and vocabulary `vocab` (>= 16) that taps `layer_ids` (`n_taps` of them).
 */
void write_dflash2_checkpoint(const fs::path &dir, uint32_t target_d, uint32_t vocab,
                              const std::string &layer_ids, uint32_t n_taps,
                              const Dflash2CkptSpec &spec)
{
	const uint32_t H = 32u, I = 64u, L = 2u, n_heads = 4u, n_kv = 2u, hd = 8u;
	const uint32_t conv_k = 2u, conv_g = 8u, sel_r = 16u, sel_k = 4u, B = 8u, sw = 8u;
	const uint32_t q_dim = n_heads * hd, kv_dim = n_kv * hd, cg = H / conv_g;
	write_mlx_text(dir / "config.json",
	               "{\n"
	               "  \"architectures\": [\"DFlash2DraftModel\"],\n"
	               "  \"model_type\": \"dflash2\",\n" +
	                       std::string(spec.is_causal ? "  \"is_causal\": true,\n" : "") +
	                       (spec.sidecar
	                                ? std::string()
	                                : "  \"vocab_size\": " + std::to_string(vocab) + ",\n") +
	                       "  \"hidden_size\": " + std::to_string(H) +
	                       ",\n"
	                       "  \"intermediate_size\": " +
	                       std::to_string(I) +
	                       ",\n"
	                       "  \"num_hidden_layers\": " +
	                       std::to_string(L) +
	                       ",\n"
	                       "  \"num_attention_heads\": " +
	                       std::to_string(n_heads) +
	                       ",\n"
	                       "  \"num_key_value_heads\": " +
	                       std::to_string(n_kv) +
	                       ",\n"
	                       "  \"head_dim\": " +
	                       std::to_string(hd) +
	                       ",\n"
	                       "  \"sliding_window\": " +
	                       std::to_string(sw) +
	                       ",\n"
	                       "  \"block_size\": " +
	                       std::to_string(B) +
	                       ",\n"
	                       "  \"rms_norm_eps\": 1e-6,\n"
	                       "  \"rope_theta\": 10000.0,\n"
	                       "  \"dflash_config\": {\n"
	                       "    \"target_layer_ids\": " +
	                       layer_ids +
	                       ",\n"
	                       "    \"target_hidden_size\": " +
	                       std::to_string(target_d) +
	                       ",\n"
	                       "    \"mask_token_id\": 15,\n"
	                       "    \"conv_kernel_size\": " +
	                       std::to_string(conv_k) +
	                       ",\n"
	                       "    \"conv_group_size\": " +
	                       std::to_string(conv_g) +
	                       ",\n"
	                       "    \"selector_rank\": " +
	                       std::to_string(sel_r) +
	                       ",\n"
	                       "    \"selector_top_k\": " +
	                       std::to_string(sel_k) +
	                       "\n"
	                       "  }\n"
	                       "}\n");

	auto det = [](size_t n, uint32_t seed, float scale) {
		std::vector<float> out(n);
		uint64_t s = 0x9E3779B97F4A7C15ull ^ seed;
		for (size_t i = 0u; i < n; i++) {
			s = s * 6364136223846793005ull + 1442695040888963407ull;
			out[i] = static_cast<float>(static_cast<int32_t>((s >> 40) & 0xFFu) - 128) *
			         (scale / 128.0f);
		}
		return out;
	};
	std::vector<MlxSfTensor> ts;
	/* `bare` names a tensor the published checkpoint stores without the "model." prefix (lm_head, candidate_selector). */
	auto add = [&](const std::string &stem, std::vector<uint64_t> shape,
	               const std::vector<float> &v, const std::string &dtype = "F32",
	               bool bare = false) {
		const std::string name = (bare ? std::string() : spec.prefix) + stem;
		if (name != spec.omit)
			add_mlx_float_tensor(ts, name, shape, v, dtype);
	};
	add("fc.weight", {H, static_cast<uint64_t>(n_taps) * target_d},
	    det(static_cast<size_t>(H) * n_taps * target_d, 1u, 0.2f), "BF16");
	add("hidden_norm.weight", {H}, std::vector<float>(H, 1.0f));
	add("norm.weight", {H}, std::vector<float>(H, 1.0f));
	if (!spec.sidecar) {
		add("embed_tokens.weight", {vocab, H},
		    det(static_cast<size_t>(vocab) * H, 2u, 0.4f));
		add("lm_head.weight", {vocab, H}, det(static_cast<size_t>(vocab) * H, 3u, 0.3f),
		    "F32", true);
	}
	for (uint32_t l = 0u; l < L; l++) {
		const std::string pfx = "layers." + std::to_string(l) + ".";
		const uint32_t base = 100u * (l + 1u);
		add(pfx + "input_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
		add(pfx + "post_attention_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
		add(pfx + "self_attn.q_proj.weight", {q_dim, H},
		    det(static_cast<size_t>(q_dim) * H, base + 1u, 0.2f));
		add(pfx + "self_attn.k_proj.weight", {kv_dim, H},
		    det(static_cast<size_t>(kv_dim) * H, base + 2u, 0.2f));
		add(pfx + "self_attn.v_proj.weight", {kv_dim, H},
		    det(static_cast<size_t>(kv_dim) * H, base + 3u, 0.2f));
		add(pfx + "self_attn.o_proj.weight", {H, q_dim},
		    det(static_cast<size_t>(H) * q_dim, base + 4u, 0.2f));
		add(pfx + "self_attn.q_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
		add(pfx + "self_attn.k_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
		add(pfx + "mlp.gate_proj.weight", {I, H},
		    det(static_cast<size_t>(I) * H, base + 6u, 0.2f));
		add(pfx + "mlp.up_proj.weight", {I, H},
		    det(static_cast<size_t>(I) * H, base + 7u, 0.2f));
		add(pfx + "mlp.down_proj.weight", {H, I},
		    det(static_cast<size_t>(H) * I, base + 8u, 0.2f));
		for (const char *conv : {"attention_conv", "mlp_conv"}) {
			const bool attn = (conv[0] == 'a');
			std::vector<float> base_kernel = det(static_cast<size_t>(2u) * conv_k * H,
			                                     base + (attn ? 10u : 11u), 0.2f);
			for (uint32_t side = 0u; side < 2u; side++) {
				for (uint32_t c = 0u; c < H; c++)
					base_kernel[(static_cast<size_t>(side) * conv_k) * H + c] +=
						1.0f; /* identity at tap 0 */
			}
			add(pfx + conv + ".base_kernel", {2u, conv_k, H}, base_kernel, "BF16");
			add(pfx + conv + ".kernel_projection.weight",
			    {static_cast<uint64_t>(2u) * conv_k * cg, H},
			    det(static_cast<size_t>(2u) * conv_k * cg * H, base + (attn ? 5u : 9u),
			        0.2f),
			    "BF16");
		}
	}
	if (!spec.sidecar) {
		add("candidate_selector.hidden_projection.weight", {sel_r, H},
		    det(static_cast<size_t>(sel_r) * H, 501u, 0.2f), "BF16", true);
		add("candidate_selector.predecessor_codebook", {vocab, sel_r},
		    det(static_cast<size_t>(vocab) * sel_r, 502u, 0.3f), "BF16", true);
		add("candidate_selector.successor_codebook", {vocab, sel_r},
		    det(static_cast<size_t>(vocab) * sel_r, 503u, 0.3f), "BF16", true);
	}
	write_mlx_safetensors(dir / "model.safetensors", ts);
}

/* Parameter lists of the seven DFlash2 kernels, in order: p pointer, u uint32_t, i int32_t, f float. */
const Dflash2KernelSig kDflash2Sigs[7] = {
	/* hidden, taps, n_tokens, d_model, row_stride, col_offset */
	{"dflash2_capture_tap", "ppuuuu"},
	/* x, norm_w, n_heads, head_dim, eps, pos0, rope_theta */
	{"dflash2_head_norm_rope", "ppuufuf"},
	/* k_src, v_src, ring_k, ring_v, n_rows, kv_dim, first_pos, kv_cap */
	{"dflash2_ring_store", "ppppuuuu"},
	/* src, coeffs, base, out, hidden, group_size, taps, side */
	{"dflash2_causal_conv", "ppppuuuu"},
	/* q, k_blk, v_blk, ring_k, ring_v, out, block_rows, n_head, n_kv, head_dim, win_start, win_len, kv_cap, sliding_window, is_causal */
	{"dflash2_sw_gqa_attn", "ppppppuuuuuuuuu"},
	/* logits, topk_ids, topk_unary, out_tokens, V, K */
	{"dflash2_selector_topk", "ppppuu"},
	/* topk_ids, topk_unary, proj_h, pred_cb, succ_cb, out_tokens, anchor_token, n_draft, K, R */
	{"dflash2_selector_greedy", "ppppppiuuu"},
};

/* Registers all seven signatures: every DFlash2 launch of the mock log then decodes its arguments. */
bool register_dflash2_signatures(int (*set_sig)(const char *, const char *))
{
	for (const Dflash2KernelSig &k : kDflash2Sigs) {
		if (set_sig(k.name, k.sig) != 0)
			return false;
	}
	return true;
}

/* True when the log holds DFlash2 launches and every one of them decoded through its registered signature. */
bool dflash2_launches_decode(const mock_hip_state *st)
{
	int seen = 0;
	for (int i = 0; i < st->launch_log_count; i++) {
		const mock_hip_launch_record &r = st->launch_log[i];
		if (std::strncmp(r.name, "dflash2_", 8u) != 0)
			continue;
		int want = -1;
		for (const Dflash2KernelSig &k : kDflash2Sigs) {
			if (std::strcmp(k.name, r.name) == 0)
				want = static_cast<int>(std::strlen(k.sig));
		}
		if (want < 0 || r.n_args != want)
			return false;
		seen++;
	}
	return seen > 0;
}

/* Launch records of one kernel, in launch order. */
std::vector<mock_hip_launch_record> launches_of(const mock_hip_state *st, const char *name)
{
	std::vector<mock_hip_launch_record> out;
	for (int i = 0; i < st->launch_log_count; i++) {
		if (std::strcmp(st->launch_log[i].name, name) == 0)
			out.push_back(st->launch_log[i]);
	}
	return out;
}

/* Index of the first launch named `name` in the log, -1 when there is none. */
int first_launch(const mock_hip_state *st, const char *name)
{
	for (int i = 0; i < st->launch_log_count; i++) {
		if (std::strcmp(st->launch_log[i].name, name) == 0)
			return i;
	}
	return -1;
}

/* Requested size of the newest device allocation at `ptr` (a pointer launch argument), 0 when the log has none. */
size_t alloc_bytes_of(const mock_hip_state *st, unsigned long long ptr)
{
	for (int i = st->alloc_log_count - 1; i >= 0; i--) {
		if (reinterpret_cast<uintptr_t>(st->alloc_log[i].ptr) ==
		    static_cast<uintptr_t>(ptr))
			return st->alloc_log[i].bytes;
	}
	return 0u;
}

/* The bit pattern the mock records for a float launch argument. */
unsigned long long f32_arg_bits(float f)
{
	uint32_t u = 0u;
	std::memcpy(&u, &f, sizeof(u));
	return u;
}

} /* namespace cinder::hip_mock_test */
