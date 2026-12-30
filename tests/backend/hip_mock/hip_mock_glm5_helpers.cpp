#include "backend/hip_mock/hip_mock_glm5_helpers.h"

#include <cmath>

namespace cinder::hip_mock_test
{

JsonValue glm5_hip_config_json(const Glm5HipSpec &s)
{
	JsonValue t = JsonValue::make_object();
	t["model_type"] = "glm5_next_text";
	t["vocab_size"] = static_cast<int64_t>(s.vocab);
	t["hidden_size"] = static_cast<int64_t>(s.D);
	t["intermediate_size"] = static_cast<int64_t>(s.dense_ff);
	t["moe_intermediate_size"] = static_cast<int64_t>(s.d_ff_exp);
	t["num_hidden_layers"] = static_cast<int64_t>(s.layers);
	t["num_attention_heads"] = static_cast<int64_t>(s.H);
	t["num_key_value_heads"] = static_cast<int64_t>(s.H);
	t["head_dim"] = 0;
	t["n_routed_experts"] = static_cast<int64_t>(s.n_exp);
	t["n_shared_experts"] = static_cast<int64_t>(s.n_shared);
	t["num_experts_per_tok"] = static_cast<int64_t>(s.top_k);
	t["first_k_dense_replace"] = static_cast<int64_t>(s.first_dense);
	t["n_group"] = 1;
	t["topk_group"] = 1;
	t["routed_scaling_factor"] = 1.7;
	t["norm_topk_prob"] = true;
	t["scoring_func"] = "sigmoid";
	t["topk_method"] = "noaux_tc";
	t["swiglu_limit"] = static_cast<double>(s.swiglu_limit);
	t["q_lora_rank"] = static_cast<int64_t>(s.qlora);
	t["kv_lora_rank"] = static_cast<int64_t>(s.kvl);
	t["qk_nope_head_dim"] = static_cast<int64_t>(s.nope);
	t["v_head_dim"] = static_cast<int64_t>(s.v);
	t["qk_rope_head_dim"] = static_cast<int64_t>(s.rope);
	if (s.rope == 0u)
		t["mla_use_nope"] = true;
	t["rope_theta"] = 10000.0;
	t["index_n_heads"] = static_cast<int64_t>(s.ih);
	t["index_head_dim"] = static_cast<int64_t>(s.id);
	t["index_topk"] = static_cast<int64_t>(s.topk);
	t["index_kpool"] = static_cast<int64_t>(s.kpool);
	t["index_kpool_compress"] = s.compress;
	t["index_kpool_always_select_tail"] = true;
	t["index_share_for_mtp_iteration"] = true;
	t["indexer_rope_interleave"] = true;
	t["mhc"] = true;
	t["hc_mult"] = static_cast<int64_t>(s.hc);
	t["hc_eps"] = 1e-6;
	t["hc_sinkhorn_iters"] = static_cast<int64_t>(s.sinkhorn);
	t["rms_norm_eps"] = 1e-6;
	t["max_position_embeddings"] = 256;
	t["tie_word_embeddings"] = false;
	t["num_nextn_predict_layers"] = 1;

	JsonValue lac = JsonValue::make_object();
	lac["num_heads"] = static_cast<int64_t>(s.kh);
	lac["head_dim"] = static_cast<int64_t>(s.kd);
	lac["short_conv_kernel_size"] = static_cast<int64_t>(s.conv);
	lac["gate_lower_bound"] = -5.0;
	JsonValue full = JsonValue::make_array(), kda = JsonValue::make_array();
	JsonValue types = JsonValue::make_array(), mlp = JsonValue::make_array(),
		  indexer = JsonValue::make_array();
	for (uint32_t l = 0u; l < s.layers; l++) {
		(s.is_dsa(l) ? full : kda).push_back(static_cast<int64_t>(l));
		types.push_back(s.is_dsa(l) ? "deepseek_sparse_attention" : "linear_attention");
		mlp.push_back(l < s.first_dense ? "dense" : "sparse");
		indexer.push_back("full");
	}
	lac["full_attn_layers"] = std::move(full);
	lac["kda_layers"] = std::move(kda);
	t["linear_attn_config"] = std::move(lac);
	t["layer_types"] = std::move(types);
	t["mlp_layer_types"] = std::move(mlp);
	t["indexer_types"] = std::move(indexer);
	return t;
}

/* The HF-layout checkpoint of the spec: BF16 matrices with deterministic pseudo-random values (kernels never run). */
void write_glm5_hip_checkpoint(const fs::path &dir, const Glm5HipSpec &s)
{
	std::mt19937 rng(20260511u);
	std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
	std::vector<MlxSfTensor> ts;
	auto tensor = [&](const std::string &name, const std::vector<uint64_t> &shape, float amp,
	                  float base, const char *dtype) {
		size_t n = 1u;
		for (uint64_t d : shape)
			n *= static_cast<size_t>(d);
		std::vector<float> vals(n);
		for (float &x : vals)
			x = base + amp * uni(rng);
		add_mlx_float_tensor(ts, name, shape, vals, dtype);
	};
	auto mat = [&](const std::string &stem, uint64_t rows, uint64_t cols) {
		tensor(stem + ".weight", {rows, cols}, 1.7f / std::sqrt(static_cast<float>(cols)),
		       0.0f, "BF16");
	};
	auto vec = [&](const std::string &name, uint64_t n, float amp, float base) {
		tensor(name, {n}, amp, base, "BF16");
	};

	const uint64_t D = s.D;
	const std::string root = "model.language_model.";
	auto hc_params = [&](const std::string &p, const char *site) {
		const uint64_t rows = static_cast<uint64_t>(2u + s.hc) * s.hc;
		const std::string b = p + "hc_" + site + "_";
		tensor(b + "fn", {rows, static_cast<uint64_t>(s.hc) * D}, 1.0f / 16.0f, 0.0f,
		       "BF16");
		vec(b + "base", rows, 1.0f, 0.0f);
		tensor(b + "scale", {3u}, 0.4f, 0.8f, "BF16");
	};
	auto attn_kda = [&](const std::string &a) {
		const uint64_t W = s.kw();
		mat(a + "q_proj", W, D);
		mat(a + "k_proj", W, D);
		mat(a + "v_proj", W, D);
		mat(a + "o_proj", D, W);
		mat(a + "g_a_proj", s.kd, D);
		mat(a + "g_b_proj", W, s.kd);
		mat(a + "b_proj", s.kh, D);
		vec(a + "o_norm.weight", s.kd, 0.2f, 1.0f);
		mat(a + "f_a_proj", s.kd, D);
		mat(a + "f_b_proj", W, s.kd);
		tensor(a + "A_log", {1u, 1u, static_cast<uint64_t>(s.kh), 1u}, 0.7f, 0.0f, "F32");
		vec(a + "dt_bias", W, 1.0f, 0.0f);
		for (const char *conv : {"q_conv1d", "k_conv1d", "v_conv1d"})
			tensor(a + conv + ".weight", {W, 1u, static_cast<uint64_t>(s.conv)}, 0.8f,
			       0.0f, "BF16");
	};
	auto attn_dsa = [&](const std::string &a) {
		mat(a + "q_a_proj", s.qlora, D);
		vec(a + "q_a_layernorm.weight", s.qlora, 0.2f, 1.0f);
		mat(a + "q_b_proj", static_cast<uint64_t>(s.H) * s.dq(), s.qlora);
		mat(a + "kv_a_proj_with_mqa", s.row(), D);
		vec(a + "kv_a_layernorm.weight", s.kvl, 0.2f, 1.0f);
		mat(a + "kv_b_proj", static_cast<uint64_t>(s.H) * (s.nope + s.v), s.kvl);
		mat(a + "o_proj", D, static_cast<uint64_t>(s.H) * s.v);
		const std::string ix = a + "indexer.";
		mat(ix + "wq_b", static_cast<uint64_t>(s.ih) * s.id, s.qlora);
		mat(ix + "wk", s.id, D);
		mat(ix + "weights_proj", s.ih, D);
		vec(ix + "k_norm.weight", s.id, 0.2f, 1.0f);
		vec(ix + "k_norm.bias", s.id, 0.3f, 0.0f);
		tensor(ix + "index_kpool_compress_ape",
		       {static_cast<uint64_t>(s.kpool), static_cast<uint64_t>(s.id)}, 1.0f, 0.0f,
		       "BF16");
		tensor(ix + "index_kpool_compress_gate", {static_cast<uint64_t>(s.id), D}, 0.3f,
		       0.0f, "BF16");
	};
	auto ffn = [&](const std::string &p, bool moe) {
		if (!moe) {
			mat(p + "mlp.gate_proj", s.dense_ff, D);
			mat(p + "mlp.up_proj", s.dense_ff, D);
			mat(p + "mlp.down_proj", D, s.dense_ff);
			return;
		}
		mat(p + "mlp.gate", s.n_exp, D);
		vec(p + "mlp.gate.e_score_correction_bias", s.n_exp, 0.4f, 0.0f);
		for (uint32_t e = 0u; e < s.n_exp; e++) {
			const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
			mat(ep + "gate_proj", s.d_ff_exp, D);
			mat(ep + "up_proj", s.d_ff_exp, D);
			mat(ep + "down_proj", D, s.d_ff_exp);
		}
		const uint64_t sh = static_cast<uint64_t>(s.d_ff_exp) * s.n_shared;
		mat(p + "mlp.shared_experts.gate_proj", sh, D);
		mat(p + "mlp.shared_experts.up_proj", sh, D);
		mat(p + "mlp.shared_experts.down_proj", D, sh);
	};

	mat(root + "embed_tokens", s.vocab, D);
	vec(root + "norm.weight", D, 0.2f, 1.0f);
	mat("lm_head", s.vocab, D);
	for (uint32_t l = 0u; l < s.layers; l++) {
		const std::string p = root + "layers." + std::to_string(l) + ".";
		vec(p + "input_layernorm.weight", D, 0.2f, 1.0f);
		vec(p + "post_attention_layernorm.weight", D, 0.2f, 1.0f);
		hc_params(p, "attn");
		hc_params(p, "ffn");
		if (s.is_dsa(l))
			attn_dsa(p + "self_attn.");
		else
			attn_kda(p + "self_attn.");
		ffn(p, l >= s.first_dense);
	}
	/* the multi-token-prediction block follows the trunk: a DSA + MoE layer without hyper-connections */
	const std::string mp = root + "layers." + std::to_string(s.layers) + ".";
	vec(mp + "input_layernorm.weight", D, 0.2f, 1.0f);
	vec(mp + "post_attention_layernorm.weight", D, 0.2f, 1.0f);
	attn_dsa(mp + "self_attn.");
	ffn(mp, true);
	mat(mp + "eh_proj", D, 2u * D);
	vec(mp + "enorm.weight", D, 0.2f, 1.0f);
	vec(mp + "hnorm.weight", D, 0.2f, 1.0f);
	vec(mp + "shared_head.norm.weight", D, 0.2f, 1.0f);
	mat(mp + "embed_tokens", s.vocab, D);
	mat(mp + "shared_head.head", s.vocab, D);

	write_mlx_safetensors(dir / "model.safetensors", ts);
	write_mlx_text(dir / "config.json", json_stringify(glm5_hip_config_json(s)));
}

} /* namespace cinder::hip_mock_test */
