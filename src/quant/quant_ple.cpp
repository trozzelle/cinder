/*
 * Cinder: quant/quant_ple.cpp
 *
 * Format-agnostic PLE n-gram sharded embedding table and gather helpers.
 */

#include "core/model_config.h"
#include "quant/internal/quant_format_internal.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace cinder
{

using quant_detail::checked_add_u64;
using quant_detail::checked_mul_u64;

void PleShardedTable::clear()
{
	shards_.clear();
	shard_ends_.clear();
	shard_ops_.clear();
	head_dim_ = 0u;
	total_rows_ = 0u;
}

int PleShardedTable::init(std::vector<WeightBundle> &&in_shards, const uint64_t *shard_rows,
                          uint64_t expected_head_dim)
{
	clear();
	const size_t n_shards = in_shards.size();
	if (n_shards == 0u || !shard_rows || expected_head_dim == 0u)
		return -EINVAL;

	std::vector<uint64_t> ends(n_shards);
	std::vector<const QuantCpuOps *> ops_vec(n_shards, nullptr);
	uint64_t tot = 0u;
	for (size_t s = 0u; s < n_shards; s++) {
		if (shard_rows[s] == 0u || !checked_add_u64(tot, shard_rows[s], tot))
			return -EINVAL;
		const int vrc = validate_materialized_weight_bundle(in_shards[s], expected_head_dim,
		                                                    shard_rows[s]);
		if (vrc != 0)
			return vrc;
		const QuantCpuOps *ops = find_quant_cpu_ops(in_shards[s].format);
		if (!ops || !ops->dequant_row)
			return -ENOTSUP;
		ends[s] = tot;
		ops_vec[s] = ops;
	}
	shards_ = std::move(in_shards);
	shard_ends_ = std::move(ends);
	shard_ops_ = std::move(ops_vec);
	head_dim_ = expected_head_dim;
	total_rows_ = tot;
	return 0;
}

int gather_ple_ngram_embeddings_table(const ModelConfig &cfg, const std::vector<int32_t> &tok_hist,
                                      uint32_t pos, uint32_t n_tokens, size_t ple_layer_idx,
                                      const PleShardedTable &table, float table_scale,
                                      float *dst_out)
{
	if (!table.valid() || !dst_out)
		return -EINVAL;
	if (table.shards_.size() != table.shard_ends_.size() ||
	    table.shards_.size() != table.shard_ops_.size())
		return -EINVAL;
	if (pos > tok_hist.size() || n_tokens > tok_hist.size() - pos)
		return -EINVAL;

	const uint32_t ngram = cfg.ple_ngram_size;
	const uint32_t h_per_n = cfg.ple_heads_per_ngram;
	const uint32_t n_heads = cfg.ple_n_heads;
	const uint32_t hdim = cfg.ple_head_dim;
	if (ngram < 2u || h_per_n == 0u || n_heads == 0u || hdim == 0u ||
	    static_cast<uint64_t>(hdim) != table.head_dim_)
		return -EINVAL;

	const size_t n_pl = cfg.ple_layers.empty() ? 1u : cfg.ple_layers.size();
	if (ple_layer_idx >= n_pl)
		return -EINVAL;

	uint64_t emb_dim_u64 = 0u;
	uint64_t total_floats = 0u;
	uint64_t total_bytes_u64 = 0u;
	if (!checked_mul_u64(static_cast<uint64_t>(n_heads), static_cast<uint64_t>(hdim),
	                     emb_dim_u64) ||
	    !checked_mul_u64(static_cast<uint64_t>(n_tokens), emb_dim_u64, total_floats) ||
	    !checked_mul_u64(total_floats, sizeof(float), total_bytes_u64) ||
	    emb_dim_u64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
	    total_bytes_u64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
		return -EINVAL;

	const size_t n_shards = table.shards_.size();
	const uint64_t total_rows = table.total_rows_;
	const bool has_eos = (cfg.ple_eos_token_id >= 0);
	const int32_t eos = has_eos ? cfg.ple_eos_token_id : 0;
	const int32_t img_id = cfg.ple_image_token_id;
	const size_t emb_dim = static_cast<size_t>(emb_dim_u64);

	if (total_bytes_u64 > 0u)
		std::memset(dst_out, 0, static_cast<size_t>(total_bytes_u64));

	int32_t ctx_stack[64];
	std::vector<int32_t> ctx_heap;
	int32_t *ctx = ctx_stack;
	if (ngram > 64u) {
		ctx_heap.resize(ngram);
		ctx = ctx_heap.data();
	}

	for (uint32_t t = 0u; t < n_tokens; t++) {
		const uint32_t p = pos + t;
		ctx[0] = tok_hist[p];
		bool cut = false;
		for (uint32_t s = 1u; s < ngram; s++) {
			if (cut || p < s) {
				cut = true;
				ctx[s] = eos;
			} else {
				const int32_t prev = tok_hist[p - s];
				if ((has_eos && prev == eos) || (img_id >= 0 && prev == img_id)) {
					cut = true;
					ctx[s] = eos;
				} else {
					ctx[s] = prev;
				}
			}
		}

		float *tok_dst = dst_out + static_cast<size_t>(t) * emb_dim;
		for (uint32_t n = 2u; n <= ngram; n++) {
			const uint64_t head_base =
				static_cast<uint64_t>(n - 2u) * static_cast<uint64_t>(h_per_n);
			if (head_base >= static_cast<uint64_t>(n_heads))
				break;
			for (uint32_t k = 0u; k < h_per_n; k++) {
				const uint64_t h_i64 = head_base + static_cast<uint64_t>(k);
				if (h_i64 >= static_cast<uint64_t>(n_heads))
					break;
				const uint32_t h_i = static_cast<uint32_t>(h_i64);

				size_t m_base = 0u;
				if (cfg.ple_layer_multipliers.size() == n_pl * n_heads * ngram)
					m_base = (ple_layer_idx * n_heads + h_i) * ngram;
				else if (cfg.ple_layer_multipliers.size() == n_pl * ngram)
					m_base = ple_layer_idx * ngram;
				else if (cfg.ple_layer_multipliers.size() ==
				         static_cast<size_t>(n_heads) * ngram)
					m_base = static_cast<size_t>(h_i) * ngram;

				uint64_t mixed = 0u;
				for (uint32_t j = 0u; j < n; j++) {
					const uint64_t mult_j =
						(m_base + j < cfg.ple_layer_multipliers.size())
					                ? cfg.ple_layer_multipliers[m_base + j]
					                : 1u;
					mixed ^= static_cast<uint64_t>(
							 static_cast<int64_t>(ctx[j])) *
					         mult_j;
				}

				uint32_t hv = 1u;
				if (cfg.ple_head_vocab_sizes.size() == n_pl * n_heads)
					hv = cfg.ple_head_vocab_sizes[ple_layer_idx * n_heads +
					                              h_i];
				else if (h_i < cfg.ple_head_vocab_sizes.size())
					hv = cfg.ple_head_vocab_sizes[h_i];
				if (hv == 0u)
					hv = 1u;

				uint32_t ho = 0u;
				if (cfg.ple_head_offsets.size() == n_pl * n_heads)
					ho = cfg.ple_head_offsets[ple_layer_idx * n_heads + h_i];
				else if (h_i < cfg.ple_head_offsets.size())
					ho = cfg.ple_head_offsets[h_i];

				const uint64_t row = (mixed % static_cast<uint64_t>(hv)) +
				                     static_cast<uint64_t>(ho);
				if (row >= total_rows)
					return -EINVAL;

				size_t s_idx = 0u;
				uint64_t local_row = row;
				if (n_shards > 1u) {
					auto it = std::upper_bound(table.shard_ends_.begin(),
					                           table.shard_ends_.end(), row);
					s_idx = static_cast<size_t>(it - table.shard_ends_.begin());
					if (s_idx >= n_shards)
						return -EINVAL;
					const uint64_t s_base =
						(s_idx > 0u) ? table.shard_ends_[s_idx - 1u] : 0u;
					local_row = row - s_base;
				}
				if (!table.shard_ops_[s_idx])
					return -EINVAL;

				float *h_dst = tok_dst + static_cast<size_t>(h_i) * hdim;
				table.shard_ops_[s_idx]->dequant_row(table.shards_[s_idx],
				                                     local_row, hdim, h_dst);
				if (table_scale != 1.0f) {
					for (uint32_t d = 0u; d < hdim; d++)
						h_dst[d] *= table_scale;
				}
			}
		}
	}
	return 0;
}

int gather_ple_ngram_embeddings_sharded(const ModelConfig &cfg,
                                        const std::vector<int32_t> &tok_hist, uint32_t pos,
                                        uint32_t n_tokens, size_t ple_layer_idx,
                                        const WeightBundle *shard_bundles,
                                        const uint64_t *shard_rows, size_t n_shards,
                                        float table_scale, float *dst_out)
{
	if (!shard_bundles || !shard_rows || n_shards == 0u || !dst_out)
		return -EINVAL;
	PleShardedTable tbl;
	std::vector<WeightBundle> copy(shard_bundles, shard_bundles + n_shards);
	const int irc = tbl.init(std::move(copy), shard_rows, cfg.ple_head_dim);
	if (irc != 0)
		return irc;
	return gather_ple_ngram_embeddings_table(cfg, tok_hist, pos, n_tokens, ple_layer_idx, tbl,
	                                         table_scale, dst_out);
}

int gather_ple_ngram_embeddings_bundle(const ModelConfig &cfg, const std::vector<int32_t> &tok_hist,
                                       uint32_t pos, uint32_t n_tokens, size_t ple_layer_idx,
                                       const WeightBundle &table_bundle, uint64_t table_rows,
                                       float table_scale, float *dst_out)
{
	return gather_ple_ngram_embeddings_sharded(cfg, tok_hist, pos, n_tokens, ple_layer_idx,
	                                           &table_bundle, &table_rows, 1u, table_scale,
	                                           dst_out);
}

} /* namespace cinder */
