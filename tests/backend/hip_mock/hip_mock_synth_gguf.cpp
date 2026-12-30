#include "backend/hip_mock/hip_mock_synth_gguf.h"

#include "harness/mini_gguf.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace cinder::hip_mock_test
{

/* Minimal valid 2-layer Qwen3 GGUF builder with configurable head_dim for HipBackend tests; dense_type is the
 * GGML type of the attention / FFN projection weights and embd_type that of the token embedding (norms stay F32).
 * Block formats need d and d_ff to be whole multiples of their block (256 for the K-/I-quants). */
void write_minimal_qwen3_gguf(const TempFile &tf, uint32_t hd, GgmlType dense_type, uint32_t d,
                              uint32_t d_ff, GgmlType embd_type, uint32_t vocab, uint32_t nh,
                              uint32_t nkv, uint32_t gemma_norms)
{
	std::vector<uint8_t> out;
	auto push_pod = [&](auto v) {
		uint8_t b[sizeof(v)];
		std::memcpy(b, &v, sizeof(v));
		out.insert(out.end(), b, b + sizeof(v));
	};
	auto push_str = [&](const std::string &s) {
		push_pod(static_cast<uint64_t>(s.size()));
		out.insert(out.end(), s.begin(), s.end());
	};
	auto add_kv_str = [&](const std::string &k, const std::string &v) {
		push_str(k);
		push_pod(static_cast<uint32_t>(GgufValType::String));
		push_str(v);
	};
	auto add_kv_u32 = [&](const std::string &k, uint32_t v) {
		push_str(k);
		push_pod(static_cast<uint32_t>(GgufValType::Uint32));
		push_pod(v);
	};
	const uint32_t n_layers = 2;

	struct TSpec {
		std::string name;
		std::vector<uint64_t> dims;
		size_t nbytes;
		GgmlType type;
	};
	std::vector<TSpec> tensors;
	auto add_t = [&](const std::string &name, std::vector<uint64_t> dims,
	                 GgmlType type = GgmlType::F32) {
		size_t n = 1;
		for (uint64_t v : dims)
			n *= static_cast<size_t>(v);
		const size_t nbytes =
			(n / static_cast<size_t>(dims[0])) * ggml_row_nbytes(type, dims[0]);
		tensors.push_back(TSpec{name, std::move(dims), nbytes, type});
	};
	add_t("token_embd.weight", {d, vocab}, embd_type);
	add_t("output_norm.weight", {d});
	for (uint32_t l = 0; l < n_layers; l++) {
		std::string p = "blk." + std::to_string(l) + ".";
		add_t(p + "attn_norm.weight", {d});
		add_t(p + "ffn_norm.weight", {d});
		add_t(p + "attn_q.weight", {d, nh * hd}, dense_type);
		add_t(p + "attn_k.weight", {d, nkv * hd}, dense_type);
		add_t(p + "attn_v.weight", {d, nkv * hd}, dense_type);
		add_t(p + "attn_output.weight", {nh * hd, d}, dense_type);
		add_t(p + "ffn_gate.weight", {d, d_ff}, dense_type);
		add_t(p + "ffn_up.weight", {d, d_ff}, dense_type);
		add_t(p + "ffn_down.weight", {d_ff, d}, dense_type);
		if ((gemma_norms & 1u) != 0u) { /* Gemma 2/3 post-attention and post-FFN norms */
			add_t(p + "attn_post_norm.weight", {d});
			add_t(p + "ffn_post_norm.weight", {d});
		}
		if ((gemma_norms & 2u) != 0u) { /* Gemma 3 QK-norm */
			add_t(p + "attn_q_norm.weight", {hd});
			add_t(p + "attn_k_norm.weight", {hd});
		}
	}

	push_pod(static_cast<uint32_t>(0x46554747u));
	push_pod(static_cast<uint32_t>(3u));
	push_pod(static_cast<uint64_t>(tensors.size()));
	push_pod(static_cast<uint64_t>(7u));
	add_kv_str("general.architecture", "qwen3");
	add_kv_u32("qwen3.block_count", n_layers);
	add_kv_u32("qwen3.embedding_length", d);
	add_kv_u32("qwen3.feed_forward_length", d_ff);
	add_kv_u32("qwen3.attention.head_count", nh);
	add_kv_u32("qwen3.attention.head_count_kv", nkv);
	add_kv_u32("qwen3.attention.key_length", hd);

	size_t rel = 0;
	for (const auto &t : tensors) {
		push_str(t.name);
		push_pod(static_cast<uint32_t>(t.dims.size()));
		for (uint64_t dim : t.dims)
			push_pod(dim);
		push_pod(static_cast<uint32_t>(t.type));
		push_pod(static_cast<uint64_t>(rel));
		rel = (rel + t.nbytes + 31u) & ~size_t{31u};
	}
	while ((out.size() % 32u) != 0u)
		out.push_back(0);
	out.resize(out.size() + rel, 0);
	(void)tf.write_bytes(out.data(), out.size());
}

/* Minimal valid 2-layer Qwen3.5 hybrid (1 LinearAttention + 1 FullAttention) GGUF */
void write_minimal_qwen35_gguf(const TempFile &tf, uint32_t hd, uint32_t kd, uint32_t vd)
{
	std::vector<uint8_t> out;
	auto push_pod = [&](auto v) {
		uint8_t b[sizeof(v)];
		std::memcpy(b, &v, sizeof(v));
		out.insert(out.end(), b, b + sizeof(v));
	};
	auto push_str = [&](const std::string &s) {
		push_pod(static_cast<uint64_t>(s.size()));
		out.insert(out.end(), s.begin(), s.end());
	};
	auto add_kv_str = [&](const std::string &k, const std::string &v) {
		push_str(k);
		push_pod(static_cast<uint32_t>(GgufValType::String));
		push_str(v);
	};
	auto add_kv_u32 = [&](const std::string &k, uint32_t v) {
		push_str(k);
		push_pod(static_cast<uint32_t>(GgufValType::Uint32));
		push_pod(v);
	};

	const uint32_t d = 32, d_ff = 64, nh = 2, nkv = 2, vocab = 16, n_layers = 2;
	const uint32_t kh = 2, vh = 4, conv_k = 4;
	const uint32_t inner = vh * vd;
	const uint32_t qkv_dim = 2u * kh * kd + inner;

	struct TSpec {
		std::string name;
		std::vector<uint64_t> dims;
		size_t nbytes;
	};
	std::vector<TSpec> tensors;
	auto add_t = [&](const std::string &name, std::vector<uint64_t> dims) {
		size_t n = 1;
		for (uint64_t v : dims)
			n *= static_cast<size_t>(v);
		tensors.push_back(TSpec{name, std::move(dims), n * sizeof(float)});
	};
	add_t("token_embd.weight", {d, vocab});
	add_t("output_norm.weight", {d});

	/* Layer 0: LinearAttention */
	add_t("blk.0.attn_norm.weight", {d});
	add_t("blk.0.post_attention_norm.weight", {d});
	add_t("blk.0.attn_qkv.weight", {d, qkv_dim});
	add_t("blk.0.attn_gate.weight", {d, inner});
	add_t("blk.0.ssm_alpha.weight", {d, vh});
	add_t("blk.0.ssm_beta.weight", {d, vh});
	add_t("blk.0.ssm_dt.bias", {vh});
	add_t("blk.0.ssm_a", {vh});
	add_t("blk.0.ssm_conv1d.weight", {conv_k, qkv_dim});
	add_t("blk.0.ssm_norm.weight", {vd});
	add_t("blk.0.ssm_out.weight", {inner, d});
	add_t("blk.0.ffn_gate.weight", {d, d_ff});
	add_t("blk.0.ffn_up.weight", {d, d_ff});
	add_t("blk.0.ffn_down.weight", {d_ff, d});

	/* Layer 1: FullAttention */
	add_t("blk.1.attn_norm.weight", {d});
	add_t("blk.1.post_attention_norm.weight", {d});
	add_t("blk.1.attn_q.weight", {d, 2u * nh * hd});
	add_t("blk.1.attn_k.weight", {d, nkv * hd});
	add_t("blk.1.attn_v.weight", {d, nkv * hd});
	add_t("blk.1.attn_output.weight", {nh * hd, d});
	add_t("blk.1.attn_q_norm.weight", {hd});
	add_t("blk.1.attn_k_norm.weight", {hd});
	add_t("blk.1.ffn_gate.weight", {d, d_ff});
	add_t("blk.1.ffn_up.weight", {d, d_ff});
	add_t("blk.1.ffn_down.weight", {d_ff, d});

	push_pod(static_cast<uint32_t>(0x46554747u));
	push_pod(static_cast<uint32_t>(3u));
	push_pod(static_cast<uint64_t>(tensors.size()));
	push_pod(static_cast<uint64_t>(13u));

	add_kv_str("general.architecture", "qwen35");
	add_kv_u32("qwen35.block_count", n_layers);
	add_kv_u32("qwen35.embedding_length", d);
	add_kv_u32("qwen35.feed_forward_length", d_ff);
	add_kv_u32("qwen35.attention.head_count", nh);
	add_kv_u32("qwen35.attention.head_count_kv", nkv);
	add_kv_u32("qwen35.attention.key_length", hd);
	add_kv_u32("qwen35.full_attention_interval", 2u);
	add_kv_u32("qwen35.ssm.conv_kernel", conv_k);
	add_kv_u32("qwen35.ssm.state_size", kd);
	add_kv_u32("qwen35.ssm.group_count", kh);
	add_kv_u32("qwen35.ssm.time_step_rank", vh);
	add_kv_u32("qwen35.ssm.inner_size", inner);

	size_t rel = 0;
	for (const auto &t : tensors) {
		push_str(t.name);
		push_pod(static_cast<uint32_t>(t.dims.size()));
		for (uint64_t dim : t.dims)
			push_pod(dim);
		push_pod(static_cast<uint32_t>(GgmlType::F32));
		push_pod(static_cast<uint64_t>(rel));
		rel = (rel + t.nbytes + 31u) & ~size_t{31u};
	}
	while ((out.size() % 32u) != 0u)
		out.push_back(0);
	out.resize(out.size() + rel, 0);
	(void)tf.write_bytes(out.data(), out.size());
}

/* Minimal valid 1-layer Qwen3.5 MoE + embedded blk.1.nextn MTP GGUF for Stage 2b.2 mock-HIP tests.
 * n_exp / up_exps_type are test knobs: expert count, and the dtype of ffn_up_exps (F16 makes gate / up types differ). */
void write_minimal_qwen35moe_gguf(const TempFile &tf, uint32_t n_exp, GgmlType up_exps_type)
{
	std::vector<uint8_t> out;
	auto push_pod = [&](auto v) {
		uint8_t b[sizeof(v)];
		std::memcpy(b, &v, sizeof(v));
		out.insert(out.end(), b, b + sizeof(v));
	};
	auto push_str = [&](const std::string &s) {
		push_pod(static_cast<uint64_t>(s.size()));
		out.insert(out.end(), s.begin(), s.end());
	};
	auto add_kv_str = [&](const std::string &k, const std::string &v) {
		push_str(k);
		push_pod(static_cast<uint32_t>(GgufValType::String));
		push_str(v);
	};
	auto add_kv_u32 = [&](const std::string &k, uint32_t v) {
		push_str(k);
		push_pod(static_cast<uint32_t>(GgufValType::Uint32));
		push_pod(v);
	};

	const uint32_t d = 32, nh = 2, nkv = 2, hd = 16, vocab = 16;
	const uint32_t n_layers = 1, top_k = 2, d_ff_exp = 32, d_ff_sh = 32;

	struct TSpec {
		std::string name;
		std::vector<uint64_t> dims;
		size_t nbytes;
		GgmlType type;
	};
	std::vector<TSpec> tensors;
	auto add_t = [&](const std::string &name, std::vector<uint64_t> dims,
	                 GgmlType type = GgmlType::F32) {
		size_t n = 1;
		for (uint64_t v : dims)
			n *= static_cast<size_t>(v);
		tensors.push_back(TSpec{name, std::move(dims), n * ggml_type_size(type), type});
	};
	auto add_moe_layer = [&](const std::string &p) {
		add_t(p + "attn_norm.weight", {d});
		add_t(p + "post_attention_norm.weight", {d});
		add_t(p + "attn_q.weight", {d, nh * hd});
		add_t(p + "attn_k.weight", {d, nkv * hd});
		add_t(p + "attn_v.weight", {d, nkv * hd});
		add_t(p + "attn_output.weight", {nh * hd, d});
		add_t(p + "ffn_gate_inp.weight", {d, n_exp});
		add_t(p + "ffn_gate_exps.weight", {d, d_ff_exp, n_exp});
		add_t(p + "ffn_up_exps.weight", {d, d_ff_exp, n_exp}, up_exps_type);
		add_t(p + "ffn_down_exps.weight", {d_ff_exp, d, n_exp});
		add_t(p + "ffn_gate_shexp.weight", {d, d_ff_sh});
		add_t(p + "ffn_up_shexp.weight", {d, d_ff_sh});
		add_t(p + "ffn_down_shexp.weight", {d_ff_sh, d});
	};

	add_t("token_embd.weight", {d, vocab});
	add_t("output_norm.weight", {d});
	add_t("output.weight", {d, vocab});
	add_moe_layer("blk.0.");

	/* Embedded MTP at blk.1. */
	add_t("blk.1.nextn.enorm.weight", {d});
	add_t("blk.1.nextn.hnorm.weight", {d});
	add_t("blk.1.nextn.eh_proj.weight", {2u * d, d});
	add_t("blk.1.nextn.shared_head_norm.weight", {d});
	add_moe_layer("blk.1.");

	push_pod(static_cast<uint32_t>(0x46554747u));
	push_pod(static_cast<uint32_t>(3u));
	push_pod(static_cast<uint64_t>(tensors.size()));
	push_pod(static_cast<uint64_t>(12u));

	add_kv_str("general.architecture", "qwen35moe");
	add_kv_u32("qwen35moe.block_count", n_layers);
	add_kv_u32("qwen35moe.nextn_predict_layers", 1u);
	add_kv_u32("qwen35moe.embedding_length", d);
	add_kv_u32("qwen35moe.attention.head_count", nh);
	add_kv_u32("qwen35moe.attention.head_count_kv", nkv);
	add_kv_u32("qwen35moe.attention.key_length", hd);
	add_kv_u32("qwen35moe.full_attention_interval", 1u);
	add_kv_u32("qwen35moe.expert_count", n_exp);
	add_kv_u32("qwen35moe.expert_used_count", top_k);
	add_kv_u32("qwen35moe.expert_feed_forward_length", d_ff_exp);
	add_kv_u32("qwen35moe.expert_shared_feed_forward_length", d_ff_sh);

	size_t rel = 0;
	for (const auto &t : tensors) {
		push_str(t.name);
		push_pod(static_cast<uint32_t>(t.dims.size()));
		for (uint64_t dim : t.dims)
			push_pod(dim);
		push_pod(static_cast<uint32_t>(t.type));
		push_pod(static_cast<uint64_t>(rel));
		rel = (rel + t.nbytes + 31u) & ~size_t{31u};
	}
	while ((out.size() % 32u) != 0u)
		out.push_back(0);
	out.resize(out.size() + rel, 0);
	(void)tf.write_bytes(out.data(), out.size());
}

/* Minimal standalone qwen4exp MTP GGUF (optional malformed output_hc_norm or oversized head_dim) */
void write_minimal_qwen4exp_mtp_gguf(const TempFile &tf, bool bad_hc_head_norm, uint32_t hd)
{
	std::vector<uint8_t> out;
	auto push_pod = [&](auto v) {
		uint8_t b[sizeof(v)];
		std::memcpy(b, &v, sizeof(v));
		out.insert(out.end(), b, b + sizeof(v));
	};
	auto push_str = [&](const std::string &s) {
		push_pod(static_cast<uint64_t>(s.size()));
		out.insert(out.end(), s.begin(), s.end());
	};
	auto add_kv_str = [&](const std::string &k, const std::string &v) {
		push_str(k);
		push_pod(static_cast<uint32_t>(GgufValType::String));
		push_str(v);
	};
	auto add_kv_u32 = [&](const std::string &k, uint32_t v) {
		push_str(k);
		push_pod(static_cast<uint32_t>(GgufValType::Uint32));
		push_pod(v);
	};

	const uint32_t d = 32, nh = 1, nkv = 1, vocab = 16, hc = 4, d_ff = 64;
	const uint32_t res_d = d * hc;

	struct TSpec {
		std::string name;
		std::vector<uint64_t> dims;
		size_t nbytes;
	};
	std::vector<TSpec> tensors;
	auto add_t = [&](const std::string &name, std::vector<uint64_t> dims) {
		size_t n = 1;
		for (uint64_t v : dims)
			n *= static_cast<size_t>(v);
		tensors.push_back(TSpec{name, std::move(dims), n * sizeof(float)});
	};

	add_t("token_embd.weight", {d, vocab});
	add_t("output.weight", {d, vocab});
	add_t("output_norm.weight", {d});
	if (bad_hc_head_norm) {
		/* Present complete output_hc_* set with wrong norm length (d instead of res_d) to trigger -EINVAL */
		add_t("output_hc_norm.weight", {d});
		add_t("output_hc_down.weight", {res_d, 4u});
		add_t("output_hc_up.weight", {4u, res_d});
	}
	add_t("blk.0.nextn.enorm.weight", {d});
	add_t("blk.0.nextn.hnorm.weight", {res_d});
	add_t("blk.0.nextn.eh_proj.weight", {d + res_d, d});
	add_t("blk.0.attn_norm.weight", {d});
	add_t("blk.0.post_attention_norm.weight", {d});
	add_t("blk.0.attn_q.weight", {d, nh * hd});
	add_t("blk.0.attn_k.weight", {d, nkv * hd});
	add_t("blk.0.attn_v.weight", {d, nkv * hd});
	add_t("blk.0.attn_output.weight", {nh * hd, d});
	add_t("blk.0.ffn_gate.weight", {d, d_ff});
	add_t("blk.0.ffn_up.weight", {d, d_ff});
	add_t("blk.0.ffn_down.weight", {d_ff, d});

	push_pod(static_cast<uint32_t>(0x46554747u));
	push_pod(static_cast<uint32_t>(3u));
	push_pod(static_cast<uint64_t>(tensors.size()));
	push_pod(static_cast<uint64_t>(13u));

	add_kv_str("general.architecture", "qwen4exp");
	add_kv_u32("qwen4exp.block_count", 1u);
	add_kv_u32("qwen4exp.nextn_predict_layers", 1u);
	add_kv_u32("qwen4exp.embedding_length", d);
	add_kv_u32("qwen4exp.feed_forward_length", d_ff);
	add_kv_u32("qwen4exp.attention.head_count", nh);
	add_kv_u32("qwen4exp.attention.head_count_kv", nkv);
	add_kv_u32("qwen4exp.attention.key_length", hd);
	add_kv_u32("qwen4exp.full_attention_interval", 1u);
	add_kv_u32("qwen4exp.hyper_connection.count", hc);
	add_kv_u32("qwen4exp.expert_count", 4u);
	add_kv_u32("qwen4exp.expert_used_count", 2u);
	add_kv_u32("qwen4exp.expert_feed_forward_length", 32u);

	size_t rel = 0;
	for (const auto &t : tensors) {
		push_str(t.name);
		push_pod(static_cast<uint32_t>(t.dims.size()));
		for (uint64_t dim : t.dims)
			push_pod(dim);
		push_pod(static_cast<uint32_t>(GgmlType::F32));
		push_pod(static_cast<uint64_t>(rel));
		rel = (rel + t.nbytes + 31u) & ~size_t{31u};
	}
	while ((out.size() % 32u) != 0u)
		out.push_back(0);
	out.resize(out.size() + rel, 0);
	(void)tf.write_bytes(out.data(), out.size());
}

/* Minimal 1-layer qwen4exp GGUF with mHC (hc_mult=2), single-stream PLE conv1d, and QSA indexer */
void write_minimal_qwen4exp_ple_qsa_gguf(const TempFile &tf, uint32_t hd, uint32_t ple_hd)
{
	std::vector<uint8_t> out;
	auto push_pod = [&](auto v) {
		uint8_t b[sizeof(v)];
		std::memcpy(b, &v, sizeof(v));
		out.insert(out.end(), b, b + sizeof(v));
	};
	auto push_str = [&](const std::string &s) {
		push_pod(static_cast<uint64_t>(s.size()));
		out.insert(out.end(), s.begin(), s.end());
	};
	auto add_kv_str = [&](const std::string &k, const std::string &v) {
		push_str(k);
		push_pod(static_cast<uint32_t>(GgufValType::String));
		push_str(v);
	};
	auto add_kv_u32 = [&](const std::string &k, uint32_t v) {
		push_str(k);
		push_pod(static_cast<uint32_t>(GgufValType::Uint32));
		push_pod(v);
	};
	auto add_kv_u32_arr = [&](const std::string &k, const std::vector<uint32_t> &vals) {
		push_str(k);
		push_pod(static_cast<uint32_t>(GgufValType::Array));
		push_pod(static_cast<uint32_t>(GgufValType::Uint32));
		push_pod(static_cast<uint64_t>(vals.size()));
		for (uint32_t v : vals)
			push_pod(v);
	};
	auto add_kv_u64_arr = [&](const std::string &k, const std::vector<uint64_t> &vals) {
		push_str(k);
		push_pod(static_cast<uint32_t>(GgufValType::Array));
		push_pod(static_cast<uint32_t>(GgufValType::Uint64));
		push_pod(static_cast<uint64_t>(vals.size()));
		for (uint64_t v : vals)
			push_pod(v);
	};

	const uint32_t d = 32u, nh = 2u, nkv = 2u, vocab = 16u;
	const uint32_t hc = 2u, hc_lr = 16u, hc_dim = d * hc;
	const uint32_t idx_nh = 2u, idx_hd = 16u, idx_topk = 2u, idx_kpool = 2u;
	const uint32_t ple_ng = 3u, ple_hpg = 2u, ple_nh = 4u, ple_in = ple_nh * ple_hd;
	const uint32_t ple_ck = 4u, ple_rows = 128u;
	const uint32_t n_exp = 4u, top_k = 2u, d_ff_exp = 32u, d_ff_sh = 32u;

	struct TSpec {
		std::string name;
		std::vector<uint64_t> dims;
		size_t nbytes;
	};
	std::vector<TSpec> tensors;
	auto add_t = [&](const std::string &name, std::vector<uint64_t> dims) {
		size_t n = 1;
		for (uint64_t v : dims)
			n *= static_cast<size_t>(v);
		tensors.push_back(TSpec{name, std::move(dims), n * sizeof(float)});
	};

	add_t("token_embd.weight", {d, vocab});
	add_t("output.weight", {d, vocab});
	add_t("output_hc_norm.weight", {hc_dim});
	add_t("output_hc_down.weight", {hc_dim, hc_lr});
	add_t("output_hc_up.weight", {hc_lr, hc_dim});
	add_t("per_layer_token_embd.weight", {ple_hd, ple_rows});

	/* Layer 0: FullAttention + QSA + mHC + single-stream PLE conv1d + MoE */
	const std::string p = "blk.0.";
	add_t(p + "hc_attn_norm.weight", {hc_dim});
	add_t(p + "hc_attn_down.weight", {hc_dim, hc_lr});
	add_t(p + "hc_attn_up.weight", {hc_lr, hc_dim});
	add_t(p + "hc_attn_inject.weight", {hc_dim, hc});
	add_t(p + "hc_ffn_norm.weight", {hc_dim});
	add_t(p + "hc_ffn_down.weight", {hc_dim, hc_lr});
	add_t(p + "hc_ffn_up.weight", {hc_lr, hc_dim});
	add_t(p + "hc_ffn_inject.weight", {hc_dim, hc});
	/* Single-stream PLE conv1d ({ple_ck, d} -> ple_conv_streams=1 with hc_mult=2) */
	add_t(p + "ple_key.weight", {ple_in, hc_dim});
	add_t(p + "ple_value.weight", {ple_in, d});
	add_t(p + "ple_norm_key.weight", {hc_dim});
	add_t(p + "ple_norm_query.weight", {hc_dim});
	add_t(p + "ple_norm_conv.weight", {d});
	add_t(p + "ple_conv1d.weight", {ple_ck, d});
	add_t(p + "attn_q_norm.weight", {hd});
	add_t(p + "attn_k_norm.weight", {hd});
	add_t(p + "attn_q.weight", {d, 2u * nh * hd});
	add_t(p + "attn_k.weight", {d, nkv * hd});
	add_t(p + "attn_v.weight", {d, nkv * hd});
	add_t(p + "attn_output.weight", {nh * hd, d});
	add_t(p + "indexer.q_proj.weight", {d, idx_nh * idx_hd});
	add_t(p + "indexer.k_proj.weight", {d, idx_hd});
	add_t(p + "indexer.q_norm.weight", {idx_hd});
	add_t(p + "indexer.k_norm.weight", {idx_hd});
	add_t(p + "ffn_gate_inp.weight", {d, n_exp});
	add_t(p + "ffn_gate_exps.weight", {d, d_ff_exp, n_exp});
	add_t(p + "ffn_up_exps.weight", {d, d_ff_exp, n_exp});
	add_t(p + "ffn_down_exps.weight", {d_ff_exp, d, n_exp});
	add_t(p + "ffn_gate_inp_shexp.weight", {d});
	add_t(p + "ffn_gate_shexp.weight", {d, d_ff_sh});
	add_t(p + "ffn_up_shexp.weight", {d, d_ff_sh});
	add_t(p + "ffn_down_shexp.weight", {d_ff_sh, d});

	push_pod(static_cast<uint32_t>(0x46554747u));
	push_pod(static_cast<uint32_t>(3u));
	push_pod(static_cast<uint64_t>(tensors.size()));
	push_pod(static_cast<uint64_t>(27u));

	add_kv_str("general.architecture", "qwen4exp");
	add_kv_u32("qwen4exp.block_count", 1u);
	add_kv_u32("qwen4exp.embedding_length", d);
	add_kv_u32("qwen4exp.attention.head_count", nh);
	add_kv_u32("qwen4exp.attention.head_count_kv", nkv);
	add_kv_u32("qwen4exp.attention.key_length", hd);
	add_kv_u32("qwen4exp.full_attention_interval", 1u);
	add_kv_u32("qwen4exp.hyper_connection.count", hc);
	add_kv_u32("qwen4exp.hyper_connection.low_rank", hc_lr);
	add_kv_u32("qwen4exp.expert_count", n_exp);
	add_kv_u32("qwen4exp.expert_used_count", top_k);
	add_kv_u32("qwen4exp.expert_feed_forward_length", d_ff_exp);
	add_kv_u32("qwen4exp.expert_shared_feed_forward_length", d_ff_sh);
	add_kv_u32("qwen4exp.attention.indexer.head_count", idx_nh);
	add_kv_u32("qwen4exp.attention.indexer.key_length", idx_hd);
	add_kv_u32("qwen4exp.attention.indexer.top_k", idx_topk);
	add_kv_u32_arr("qwen4exp.attention.compress_ratios", {idx_kpool});
	add_kv_u32_arr("qwen4exp.ple.layers", {0u});
	add_kv_u32("qwen4exp.ple.ngram_size", ple_ng);
	add_kv_u32("qwen4exp.ple.heads_per_ngram", ple_hpg);
	add_kv_u32("qwen4exp.ple.conv_kernel", ple_ck);
	add_kv_u32("qwen4exp.ple.eos_token_id", 1u);
	add_kv_u32("qwen4exp.ple.image_token_id", 2u);
	add_kv_u32("qwen4exp.embedding_length_per_layer_input", ple_hd);
	add_kv_u64_arr("qwen4exp.ple.layer_multipliers",
	               {23703573157769ull, 20109073645365ull, 8052911324071ull});
	add_kv_u64_arr("qwen4exp.ple.head_offsets", {0ull, 31ull, 61ull, 91ull});
	add_kv_u64_arr("qwen4exp.ple.head_vocab_sizes", {31ull, 29ull, 29ull, 31ull});

	size_t rel = 0;
	for (const auto &t : tensors) {
		push_str(t.name);
		push_pod(static_cast<uint32_t>(t.dims.size()));
		for (uint64_t dim : t.dims)
			push_pod(dim);
		push_pod(static_cast<uint32_t>(GgmlType::F32));
		push_pod(static_cast<uint64_t>(rel));
		rel = (rel + t.nbytes + 31u) & ~size_t{31u};
	}
	while ((out.size() % 32u) != 0u)
		out.push_back(0);
	out.resize(out.size() + rel, 0);
	(void)tf.write_bytes(out.data(), out.size());
}

/*
 * Minimal qwen4exp trunk with mHC (`hc` residual streams): n_layers full-attention layers, each with hyper-connection mixes
 * and a routed + shared MoE FFN, d_model 32, vocabulary 16, no PLE and no QSA indexer.
 */
void write_minimal_qwen4exp_mhc_trunk_gguf(const TempFile &tf, uint32_t hc, uint32_t n_layers)
{
	std::vector<uint8_t> out;
	auto push_pod = [&](auto v) {
		uint8_t b[sizeof(v)];
		std::memcpy(b, &v, sizeof(v));
		out.insert(out.end(), b, b + sizeof(v));
	};
	auto push_str = [&](const std::string &s) {
		push_pod(static_cast<uint64_t>(s.size()));
		out.insert(out.end(), s.begin(), s.end());
	};
	auto add_kv_str = [&](const std::string &k, const std::string &v) {
		push_str(k);
		push_pod(static_cast<uint32_t>(GgufValType::String));
		push_str(v);
	};
	auto add_kv_u32 = [&](const std::string &k, uint32_t v) {
		push_str(k);
		push_pod(static_cast<uint32_t>(GgufValType::Uint32));
		push_pod(v);
	};

	const uint32_t d = 32u, nh = 2u, nkv = 2u, hd = 16u, vocab = 16u;
	const uint32_t hc_lr = 16u, hc_dim = d * hc;
	const uint32_t n_exp = 4u, top_k = 2u, d_ff_exp = 32u, d_ff_sh = 32u;

	struct TSpec {
		std::string name;
		std::vector<uint64_t> dims;
		size_t nbytes;
	};
	std::vector<TSpec> tensors;
	auto add_t = [&](const std::string &name, std::vector<uint64_t> dims) {
		size_t n = 1;
		for (uint64_t v : dims)
			n *= static_cast<size_t>(v);
		tensors.push_back(TSpec{name, std::move(dims), n * sizeof(float)});
	};

	add_t("token_embd.weight", {d, vocab});
	add_t("output.weight", {d, vocab});
	add_t("output_hc_norm.weight", {hc_dim});
	add_t("output_hc_down.weight", {hc_dim, hc_lr});
	add_t("output_hc_up.weight", {hc_lr, hc_dim});
	for (uint32_t l = 0u; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		for (const char *site : {"hc_attn", "hc_ffn"}) {
			const std::string h = p + site;
			add_t(h + "_norm.weight", {hc_dim});
			add_t(h + "_down.weight", {hc_dim, hc_lr});
			add_t(h + "_up.weight", {hc_lr, hc_dim});
			add_t(h + "_inject.weight", {hc_dim, hc});
		}
		add_t(p + "attn_q_norm.weight", {hd});
		add_t(p + "attn_k_norm.weight", {hd});
		add_t(p + "attn_q.weight", {d, 2u * nh * hd});
		add_t(p + "attn_k.weight", {d, nkv * hd});
		add_t(p + "attn_v.weight", {d, nkv * hd});
		add_t(p + "attn_output.weight", {nh * hd, d});
		add_t(p + "ffn_gate_inp.weight", {d, n_exp});
		add_t(p + "ffn_gate_exps.weight", {d, d_ff_exp, n_exp});
		add_t(p + "ffn_up_exps.weight", {d, d_ff_exp, n_exp});
		add_t(p + "ffn_down_exps.weight", {d_ff_exp, d, n_exp});
		add_t(p + "ffn_gate_inp_shexp.weight", {d});
		add_t(p + "ffn_gate_shexp.weight", {d, d_ff_sh});
		add_t(p + "ffn_up_shexp.weight", {d, d_ff_sh});
		add_t(p + "ffn_down_shexp.weight", {d_ff_sh, d});
	}

	push_pod(static_cast<uint32_t>(0x46554747u));
	push_pod(static_cast<uint32_t>(3u));
	push_pod(static_cast<uint64_t>(tensors.size()));
	push_pod(static_cast<uint64_t>(13u));

	add_kv_str("general.architecture", "qwen4exp");
	add_kv_u32("qwen4exp.block_count", n_layers);
	add_kv_u32("qwen4exp.embedding_length", d);
	add_kv_u32("qwen4exp.attention.head_count", nh);
	add_kv_u32("qwen4exp.attention.head_count_kv", nkv);
	add_kv_u32("qwen4exp.attention.key_length", hd);
	add_kv_u32("qwen4exp.full_attention_interval", 1u);
	add_kv_u32("qwen4exp.hyper_connection.count", hc);
	add_kv_u32("qwen4exp.hyper_connection.low_rank", hc_lr);
	add_kv_u32("qwen4exp.expert_count", n_exp);
	add_kv_u32("qwen4exp.expert_used_count", top_k);
	add_kv_u32("qwen4exp.expert_feed_forward_length", d_ff_exp);
	add_kv_u32("qwen4exp.expert_shared_feed_forward_length", d_ff_sh);

	size_t rel = 0;
	for (const auto &t : tensors) {
		push_str(t.name);
		push_pod(static_cast<uint32_t>(t.dims.size()));
		for (uint64_t dim : t.dims)
			push_pod(dim);
		push_pod(static_cast<uint32_t>(GgmlType::F32));
		push_pod(static_cast<uint64_t>(rel));
		rel = (rel + t.nbytes + 31u) & ~size_t{31u};
	}
	while ((out.size() % 32u) != 0u)
		out.push_back(0);
	out.resize(out.size() + rel, 0);
	(void)tf.write_bytes(out.data(), out.size());
}

/* -------------------------------------------------------------------------- */
/* Helpers for synthetic MLX Safetensors checkpoints & HipQuantRegistry tests */

} /* namespace cinder::hip_mock_test */
