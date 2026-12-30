/*
 * Cinder Stage 2b.1 / 2b.2: tests/test_engine_gguf.cpp
 *
 * Offline unit & ASan/UBSan test suite for engine/gguf.cpp and
 * engine/tokenizer.cpp using an in-process synthetic GGUF v2/v3 writer.
 */
#include "backend/common/backend.h"
#include "quant/ggml_dequant.h"
#include "formats/gguf.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "quant/quant_format.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                          \
	do {                                                                                 \
		if (!(cond)) {                                                               \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
			g_failures++;                                                        \
			return;                                                              \
		}                                                                            \
	} while (0)

#define CHECK_EQ(a, b)                                                                       \
	do {                                                                                 \
		auto _a = (a);                                                               \
		auto _b = (b);                                                               \
		if (!(_a == _b)) {                                                           \
			std::fprintf(stderr, "FAIL %s:%d: %s != %s\n", __FILE__, __LINE__,   \
				     #a, #b);                                                \
			g_failures++;                                                        \
			return;                                                              \
		}                                                                            \
	} while (0)

struct TempFile {
	std::string path;

	TempFile()
	{
		char tmpl[] = "/tmp/cinder_test_gguf_XXXXXX";
		int fd = ::mkstemp(tmpl);
		if (fd >= 0) {
			::close(fd);
			path = tmpl;
		}
	}

	~TempFile()
	{
		if (!path.empty())
			::unlink(path.c_str());
	}

	bool write_all(const std::vector<uint8_t> &buf) const
	{
		int fd = ::open(path.c_str(), O_WRONLY | O_TRUNC);
		if (fd < 0)
			return false;
		size_t off = 0;
		while (off < buf.size()) {
			ssize_t w = ::write(fd, buf.data() + off, buf.size() - off);
			if (w <= 0) {
				::close(fd);
				return false;
			}
			off += static_cast<size_t>(w);
		}
		::close(fd);
		return true;
	}
};

struct TempDir {
	std::string dir;
	std::vector<std::string> files;

	TempDir()
	{
		char tmpl[] = "/tmp/cinder_test_gguf_dir_XXXXXX";
		char *res = ::mkdtemp(tmpl);
		if (res)
			dir = res;
	}

	~TempDir()
	{
		for (const auto &f : files)
			::unlink(f.c_str());
		if (!dir.empty())
			::rmdir(dir.c_str());
	}

	std::string path_for(const std::string &name) const
	{
		return dir + "/" + name;
	}

	bool write_file(const std::string &name, const std::vector<uint8_t> &buf)
	{
		std::string full = path_for(name);
		int fd = ::open(full.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
		if (fd < 0)
			return false;
		size_t off = 0;
		while (off < buf.size()) {
			ssize_t w = ::write(fd, buf.data() + off, buf.size() - off);
			if (w <= 0) {
				::close(fd);
				return false;
			}
			off += static_cast<size_t>(w);
		}
		::close(fd);
		files.push_back(full);
		return true;
	}

	void remove_file(const std::string &name)
	{
		::unlink(path_for(name).c_str());
	}
};

/* Minimal in-memory GGUF v2/v3 serializer for synthetic test models. */
class GgufBuilder {
public:
	explicit GgufBuilder(uint32_t version = 3, uint32_t alignment = 32)
		: version_(version), alignment_(alignment) {}

	void add_u8(const std::string &k, uint8_t v)
	{
		KvEntry e{k, cinder::GgufValType::Uint8, {}};
		append_pod(e.payload, v);
		kvs_.push_back(std::move(e));
	}
	void add_i8(const std::string &k, int8_t v)
	{
		KvEntry e{k, cinder::GgufValType::Int8, {}};
		append_pod(e.payload, v);
		kvs_.push_back(std::move(e));
	}
	void add_u16(const std::string &k, uint16_t v)
	{
		KvEntry e{k, cinder::GgufValType::Uint16, {}};
		append_pod(e.payload, v);
		kvs_.push_back(std::move(e));
	}
	void add_i16(const std::string &k, int16_t v)
	{
		KvEntry e{k, cinder::GgufValType::Int16, {}};
		append_pod(e.payload, v);
		kvs_.push_back(std::move(e));
	}
	void add_u32(const std::string &k, uint32_t v)
	{
		KvEntry e{k, cinder::GgufValType::Uint32, {}};
		append_pod(e.payload, v);
		kvs_.push_back(std::move(e));
	}
	void add_i32(const std::string &k, int32_t v)
	{
		KvEntry e{k, cinder::GgufValType::Int32, {}};
		append_pod(e.payload, v);
		kvs_.push_back(std::move(e));
	}
	void add_u64(const std::string &k, uint64_t v)
	{
		KvEntry e{k, cinder::GgufValType::Uint64, {}};
		append_pod(e.payload, v);
		kvs_.push_back(std::move(e));
	}
	void add_i64(const std::string &k, int64_t v)
	{
		KvEntry e{k, cinder::GgufValType::Int64, {}};
		append_pod(e.payload, v);
		kvs_.push_back(std::move(e));
	}
	void add_f32(const std::string &k, float v)
	{
		KvEntry e{k, cinder::GgufValType::Float32, {}};
		append_pod(e.payload, v);
		kvs_.push_back(std::move(e));
	}
	void add_f64(const std::string &k, double v)
	{
		KvEntry e{k, cinder::GgufValType::Float64, {}};
		append_pod(e.payload, v);
		kvs_.push_back(std::move(e));
	}
	void add_bool(const std::string &k, bool v)
	{
		KvEntry e{k, cinder::GgufValType::Bool, {}};
		uint8_t b = v ? 1u : 0u;
		append_pod(e.payload, b);
		kvs_.push_back(std::move(e));
	}
	void add_string(const std::string &k, const std::string &v)
	{
		KvEntry e{k, cinder::GgufValType::String, {}};
		append_str(e.payload, v);
		kvs_.push_back(std::move(e));
	}
	void add_string_array(const std::string &k, const std::vector<std::string> &arr)
	{
		KvEntry e{k, cinder::GgufValType::Array, {}};
		append_pod(e.payload, static_cast<uint32_t>(cinder::GgufValType::String));
		append_pod(e.payload, static_cast<uint64_t>(arr.size()));
		for (const auto &s : arr)
			append_str(e.payload, s);
		kvs_.push_back(std::move(e));
	}
	void add_f32_array(const std::string &k, const std::vector<float> &arr)
	{
		KvEntry e{k, cinder::GgufValType::Array, {}};
		append_pod(e.payload, static_cast<uint32_t>(cinder::GgufValType::Float32));
		append_pod(e.payload, static_cast<uint64_t>(arr.size()));
		for (float v : arr)
			append_pod(e.payload, v);
		kvs_.push_back(std::move(e));
	}
	void add_i32_array(const std::string &k, const std::vector<int32_t> &arr)
	{
		KvEntry e{k, cinder::GgufValType::Array, {}};
		append_pod(e.payload, static_cast<uint32_t>(cinder::GgufValType::Int32));
		append_pod(e.payload, static_cast<uint64_t>(arr.size()));
		for (int32_t v : arr)
			append_pod(e.payload, v);
		kvs_.push_back(std::move(e));
	}
	void add_u32_array(const std::string &k, const std::vector<uint32_t> &arr)
	{
		KvEntry e{k, cinder::GgufValType::Array, {}};
		append_pod(e.payload, static_cast<uint32_t>(cinder::GgufValType::Uint32));
		append_pod(e.payload, static_cast<uint64_t>(arr.size()));
		for (uint32_t v : arr)
			append_pod(e.payload, v);
		kvs_.push_back(std::move(e));
	}
	void add_u64_array(const std::string &k, const std::vector<uint64_t> &arr)
	{
		KvEntry e{k, cinder::GgufValType::Array, {}};
		append_pod(e.payload, static_cast<uint32_t>(cinder::GgufValType::Uint64));
		append_pod(e.payload, static_cast<uint64_t>(arr.size()));
		for (uint64_t v : arr)
			append_pod(e.payload, v);
		kvs_.push_back(std::move(e));
	}
	void add_i64_array(const std::string &k, const std::vector<int64_t> &arr)
	{
		KvEntry e{k, cinder::GgufValType::Array, {}};
		append_pod(e.payload, static_cast<uint32_t>(cinder::GgufValType::Int64));
		append_pod(e.payload, static_cast<uint64_t>(arr.size()));
		for (int64_t v : arr)
			append_pod(e.payload, v);
		kvs_.push_back(std::move(e));
	}
	void add_bool_array(const std::string &k, const std::vector<bool> &arr)
	{
		KvEntry e{k, cinder::GgufValType::Array, {}};
		append_pod(e.payload, static_cast<uint32_t>(cinder::GgufValType::Bool));
		append_pod(e.payload, static_cast<uint64_t>(arr.size()));
		for (bool v : arr) {
			uint8_t b = v ? 1u : 0u;
			append_pod(e.payload, b);
		}
		kvs_.push_back(std::move(e));
	}
	void add_nested_array(const std::string &k)
	{
		KvEntry e{k, cinder::GgufValType::Array, {}};
		append_pod(e.payload, static_cast<uint32_t>(cinder::GgufValType::Array));
		append_pod(e.payload, static_cast<uint64_t>(2));
		for (int sub = 0; sub < 2; sub++) {
			append_pod(e.payload, static_cast<uint32_t>(cinder::GgufValType::Uint32));
			append_pod(e.payload, static_cast<uint64_t>(2));
			append_pod(e.payload, static_cast<uint32_t>(sub * 10 + 1));
			append_pod(e.payload, static_cast<uint32_t>(sub * 10 + 2));
		}
		kvs_.push_back(std::move(e));
	}

	void add_tensor(const std::string &name,
			cinder::GgmlType type,
			const std::vector<uint64_t> &dims,
			uint8_t fill_byte = 0xA5)
	{
		size_t row = cinder::ggml_row_nbytes(type, dims[0]);
		add_raw_tensor(name, static_cast<uint32_t>(type), dims, row, fill_byte);
	}

	void add_raw_tensor(const std::string &name,
			    uint32_t raw_type,
			    const std::vector<uint64_t> &dims,
			    size_t row_bytes,
			    uint8_t fill_byte = 0xA5)
	{
		uint64_t rows = 1;
		for (size_t i = 1; i < dims.size(); i++)
			rows *= dims[i];
		TensorEntry te;
		te.name = name;
		te.raw_type = raw_type;
		te.dims = dims;
		te.data.assign(row_bytes * static_cast<size_t>(rows), fill_byte);
		if (!te.data.empty()) {
			te.data.front() = static_cast<uint8_t>(fill_byte ^ 0x11u);
			te.data.back()  = static_cast<uint8_t>(fill_byte ^ 0x22u);
		}
		tensors_.push_back(std::move(te));
	}

	void add_tensor_bytes(const std::string &name,
			      cinder::GgmlType type,
			      const std::vector<uint64_t> &dims,
			      std::vector<uint8_t> bytes)
	{
		TensorEntry te;
		te.name     = name;
		te.raw_type = static_cast<uint32_t>(type);
		te.dims     = dims;
		te.data     = std::move(bytes);
		tensors_.push_back(std::move(te));
	}

	std::vector<uint8_t> build() const
	{
		std::vector<uint8_t> out;
		append_pod(out, static_cast<uint32_t>(0x46554747u));
		append_pod(out, version_);
		append_pod(out, static_cast<uint64_t>(tensors_.size()));
		append_pod(out, static_cast<uint64_t>(kvs_.size()));

		for (const auto &kv : kvs_) {
			append_str(out, kv.key);
			append_pod(out, static_cast<uint32_t>(kv.type));
			out.insert(out.end(), kv.payload.begin(), kv.payload.end());
		}

		std::vector<uint64_t> rel_offsets(tensors_.size(), 0);
		uint64_t cursor = 0;
		for (size_t i = 0; i < tensors_.size(); i++) {
			cursor = align_up(cursor, alignment_);
			rel_offsets[i] = cursor;
			cursor += tensors_[i].data.size();
		}

		for (size_t i = 0; i < tensors_.size(); i++) {
			const auto &t = tensors_[i];
			append_str(out, t.name);
			append_pod(out, static_cast<uint32_t>(t.dims.size()));
			for (uint64_t d : t.dims)
				append_pod(out, d);
			append_pod(out, t.raw_type);
			append_pod(out, rel_offsets[i]);
		}

		if (!tensors_.empty()) {
			size_t base = static_cast<size_t>(align_up(out.size(), alignment_));
			out.resize(base, 0);
			for (size_t i = 0; i < tensors_.size(); i++) {
				size_t target = base + static_cast<size_t>(rel_offsets[i]);
				if (out.size() < target)
					out.resize(target, 0);
				out.insert(out.end(), tensors_[i].data.begin(), tensors_[i].data.end());
			}
		}
		return out;
	}

private:
	struct KvEntry {
		std::string key;
		cinder::GgufValType type;
		std::vector<uint8_t> payload;
	};
	struct TensorEntry {
		std::string name;
		uint32_t raw_type = 0;
		std::vector<uint64_t> dims;
		std::vector<uint8_t> data;
	};

	template <typename T>
	static void append_pod(std::vector<uint8_t> &dst, T v)
	{
		uint8_t buf[sizeof(T)];
		std::memcpy(buf, &v, sizeof(T));
		dst.insert(dst.end(), buf, buf + sizeof(T));
	}

	static void append_str(std::vector<uint8_t> &dst, const std::string &s)
	{
		append_pod(dst, static_cast<uint64_t>(s.size()));
		dst.insert(dst.end(), s.begin(), s.end());
	}

	static uint64_t align_up(uint64_t v, uint32_t align)
	{
		uint64_t mask = static_cast<uint64_t>(align) - 1;
		return (v + mask) & ~mask;
	}

	uint32_t version_;
	uint32_t alignment_;
	std::vector<KvEntry> kvs_;
	std::vector<TensorEntry> tensors_;
};

std::string gpt2_encode_byte(uint8_t b)
{
	uint32_t cp = 0;
	bool direct = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE);
	if (direct) {
		cp = b;
	} else {
		uint32_t idx = 0;
		for (uint32_t x = 0; x < b; x++) {
			bool d = (x >= '!' && x <= '~') || (x >= 0xA1 && x <= 0xAC) || (x >= 0xAE);
			if (!d)
				idx++;
		}
		cp = 256u + idx;
	}
	std::string out;
	if (cp <= 0x7Fu) {
		out.push_back(static_cast<char>(cp));
	} else {
		out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
		out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
	}
	return out;
}

void test_qwen3_gguf_and_all_quants()
{
	GgufBuilder b(/*version=*/3, /*alignment=*/64);
	b.add_u32("general.alignment", 64);
	b.add_string("general.architecture", "qwen3");
	b.add_u32("qwen3.block_count", 2);
	b.add_u32("qwen3.embedding_length", 256);
	b.add_u32("qwen3.feed_forward_length", 512);
	b.add_u32("qwen3.attention.head_count", 8);
	b.add_u32("qwen3.attention.head_count_kv", 2);
	b.add_u32("qwen3.attention.key_length", 32);
	b.add_u32("qwen3.context_length", 8192);
	b.add_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
	b.add_f32("qwen3.rope.freq_base", 1000000.0f);

	/* Exercise every GgufValType scalar + array type */
	b.add_u8("test.u8", 200);
	b.add_i8("test.i8", -42);
	b.add_u16("test.u16", 60000);
	b.add_i16("test.i16", -12345);
	b.add_i32("test.i32", -999999);
	b.add_u64("test.u64", 42000);
	b.add_i64("test.i64", -42000);
	b.add_f64("test.f64", 3.1415926535);
	b.add_bool("test.bool_t", true);
	b.add_bool("test.bool_f", false);
	b.add_string_array("test.sarr", {"alpha", "beta"});
	b.add_f32_array("test.farr", {1.5f, -2.25f});
	b.add_i32_array("test.iarr", {-5, 0, 7});
	b.add_nested_array("test.nested");

	/* All 7 supported quant types (including Q5_K) */
	b.add_tensor("token_embd.weight", cinder::GgmlType::Q6_K, {256, 128}, 0x10);
	b.add_tensor("output_norm.weight", cinder::GgmlType::F32, {256}, 0x20);
	b.add_tensor("output.weight", cinder::GgmlType::Q8_0, {256, 128}, 0x30);

	b.add_tensor("blk.0.attn_norm.weight", cinder::GgmlType::F32, {256}, 0x40);
	b.add_tensor("blk.0.attn_q.weight", cinder::GgmlType::Q4_K, {256, 256}, 0x41);
	b.add_tensor("blk.0.attn_k.weight", cinder::GgmlType::F16, {256, 64}, 0x42);
	b.add_tensor("blk.0.attn_v.weight", cinder::GgmlType::BF16, {256, 64}, 0x43);
	b.add_tensor("blk.0.attn_output.weight", cinder::GgmlType::Q5_K, {256, 256}, 0x44);
	b.add_tensor("blk.0.attn_q_norm.weight", cinder::GgmlType::F32, {32}, 0x45);
	b.add_tensor("blk.0.attn_k_norm.weight", cinder::GgmlType::F32, {32}, 0x46);
	b.add_tensor("blk.0.ffn_gate.weight", cinder::GgmlType::Q4_K, {256, 512}, 0x47);
	b.add_tensor("blk.0.ffn_up.weight", cinder::GgmlType::Q6_K, {256, 512}, 0x48);
	b.add_tensor("blk.0.ffn_down.weight", cinder::GgmlType::Q4_K, {512, 256}, 0x49);

	TempFile tf;
	CHECK(!tf.path.empty());
	CHECK(tf.write_all(b.build()));

	cinder::GgufFile gguf;
	std::string err;
	CHECK_EQ(gguf.open(tf.path, &err), 0);
	CHECK(gguf.is_open());
	CHECK_EQ(gguf.version(), 3u);
	CHECK_EQ(gguf.tensor_count(), 13u);

	/* Metadata accessor checks */
	uint32_t u32 = 0;
	int32_t i32 = 0;
	float f32 = 0.0f;
	bool bv = false;
	std::vector<std::string> sarr;
	std::vector<float> farr;
	std::vector<int32_t> iarr;

	CHECK(gguf.get_u32("test.u8", u32) && u32 == 200u);
	CHECK(gguf.get_i32("test.i8", i32) && i32 == -42);
	CHECK(!gguf.get_u32("test.i8", u32));
	CHECK(gguf.get_u32("test.u16", u32) && u32 == 60000u);
	CHECK(gguf.get_i32("test.i16", i32) && i32 == -12345);
	CHECK(gguf.get_i32("test.i32", i32) && i32 == -999999);
	CHECK(gguf.get_u32("test.u64", u32) && u32 == 42000u);
	CHECK(gguf.get_i32("test.i64", i32) && i32 == -42000);
	CHECK(gguf.get_f32("test.f64", f32) && std::fabs(f32 - 3.14159265f) < 1e-5f);
	CHECK(gguf.get_bool("test.bool_t", bv) && bv == true);
	CHECK(gguf.get_bool("test.bool_f", bv) && bv == false);
	CHECK(gguf.get_string_array("test.sarr", sarr) && sarr.size() == 2 && sarr[1] == "beta");
	CHECK(gguf.get_f32_array("test.farr", farr) && farr.size() == 2 && farr[0] == 1.5f);
	CHECK(gguf.get_i32_array("test.iarr", iarr) && iarr.size() == 3 && iarr[2] == 7);
	CHECK(gguf.find_meta("test.nested") != nullptr);

	/* Verify tensor byte sizes and alignment across all 7 quant types */
	struct Expect {
		const char *name;
		cinder::GgmlType type;
		size_t nbytes;
		uint8_t fill;
	};
	const Expect expects[] = {
		{"output_norm.weight",      cinder::GgmlType::F32,  256 * 4,        0x20},
		{"blk.0.attn_k.weight",     cinder::GgmlType::F16,  256 * 2 * 64,   0x42},
		{"blk.0.attn_v.weight",     cinder::GgmlType::BF16, 256 * 2 * 64,   0x43},
		{"output.weight",           cinder::GgmlType::Q8_0, (256 / 32) * 34 * 128, 0x30},
		{"blk.0.attn_q.weight",     cinder::GgmlType::Q4_K, (256 / 256) * 144 * 256, 0x41},
		{"blk.0.attn_output.weight",cinder::GgmlType::Q5_K, (256 / 256) * 176 * 256, 0x44},
		{"token_embd.weight",       cinder::GgmlType::Q6_K, (256 / 256) * 210 * 128, 0x10},
	};
	for (const auto &e : expects) {
		const cinder::TensorView *tv = gguf.find_tensor(e.name);
		CHECK(tv != nullptr);
		CHECK_EQ(static_cast<uint32_t>(tv->type), static_cast<uint32_t>(e.type));
		CHECK_EQ(tv->nbytes, e.nbytes);
		CHECK(tv->data != nullptr);
		CHECK_EQ(tv->data[0], static_cast<uint8_t>(e.fill ^ 0x11u));
		CHECK_EQ(tv->data[tv->nbytes - 1], static_cast<uint8_t>(e.fill ^ 0x22u));
	}

	cinder::ModelConfig cfg;
	CHECK_EQ(gguf.parse_model_config(cfg, &err), 0);
	CHECK_EQ(static_cast<uint32_t>(cfg.arch), static_cast<uint32_t>(cinder::ArchKind::Qwen3));
	CHECK_EQ(cfg.arch_name, std::string("qwen3"));
	CHECK_EQ(cfg.vocab_size, 128u);
	CHECK_EQ(cfg.n_layers, 2u);
	CHECK_EQ(cfg.d_model, 256u);
	CHECK_EQ(cfg.d_ff, 512u);
	CHECK_EQ(cfg.n_heads, 8u);
	CHECK_EQ(cfg.n_kv_heads, 2u);
	CHECK_EQ(cfg.head_dim, 32u);
	CHECK_EQ(cfg.rotary_dim, 32u);
	CHECK_EQ(cfg.max_seq_len, 8192u);
	CHECK(cfg.rope_neox);
	CHECK(cfg.has_qk_norm);
	CHECK(!cfg.has_qkv_bias);
	CHECK(!cfg.has_attn_output_gate);
	CHECK(!cfg.tied_embeddings);
	CHECK_EQ(cfg.layer_kinds.size(), 2u);
	CHECK_EQ(static_cast<uint32_t>(cfg.layer_kind(0)),
		 static_cast<uint32_t>(cinder::LayerKind::FullAttention));
	CHECK_EQ(static_cast<uint32_t>(cfg.layer_kind(1)),
		 static_cast<uint32_t>(cinder::LayerKind::FullAttention));
}

void test_qwen35_hybrid_config()
{
	/* 4-layer Qwen3.5 hybrid: layers 0,1,2 LinearAttention, layer 3 FullAttention */
	GgufBuilder b(/*version=*/3, /*alignment=*/32);
	b.add_string("general.architecture", "qwen35");
	b.add_u32("qwen35.block_count", 4);
	b.add_u32("qwen35.embedding_length", 64);
	b.add_u32("qwen35.feed_forward_length", 128);
	b.add_u32("qwen35.attention.head_count", 4);
	b.add_u32("qwen35.attention.head_count_kv", 2);
	b.add_u32("qwen35.attention.key_length", 16);
	b.add_u32("qwen35.rope.dimension_count", 8);
	b.add_u32("qwen35.full_attention_interval", 4);
	b.add_u32("qwen35.ssm.conv_kernel", 4);
	b.add_u32("qwen35.ssm.state_size", 16);
	b.add_u32("qwen35.ssm.group_count", 2);
	b.add_u32("qwen35.ssm.time_step_rank", 4);
	b.add_u32("qwen35.ssm.inner_size", 64);

	/* Tied embeddings: no output.weight */
	b.add_tensor("token_embd.weight", cinder::GgmlType::F16, {64, 96}, 0x01);
	b.add_tensor("output_norm.weight", cinder::GgmlType::F32, {64}, 0x02);

	/* ssm_qkv_dim = 2 * 2 * 16 + 64 = 128 */
	for (uint32_t l = 0; l < 3; l++) {
		std::string p = "blk." + std::to_string(l) + ".";
		b.add_tensor(p + "attn_norm.weight", cinder::GgmlType::F32, {64});
		b.add_tensor(p + "attn_qkv.weight", cinder::GgmlType::Q8_0, {64, 128});
		b.add_tensor(p + "attn_gate.weight", cinder::GgmlType::Q8_0, {64, 64});
		b.add_tensor(p + "ssm_conv1d.weight", cinder::GgmlType::F32, {4, 128});
		b.add_tensor(p + "ssm_dt.bias", cinder::GgmlType::F32, {4});
		b.add_tensor(p + "ssm_a", cinder::GgmlType::F32, {4});
		b.add_tensor(p + "ssm_alpha.weight", cinder::GgmlType::F16, {64, 4});
		b.add_tensor(p + "ssm_beta.weight", cinder::GgmlType::F16, {64, 4});
		b.add_tensor(p + "ssm_norm.weight", cinder::GgmlType::F32, {16});
		b.add_tensor(p + "ssm_out.weight", cinder::GgmlType::Q8_0, {64, 64});
		b.add_tensor(p + "post_attention_norm.weight", cinder::GgmlType::F32, {64});
		b.add_tensor(p + "ffn_gate.weight", cinder::GgmlType::F16, {64, 128});
		b.add_tensor(p + "ffn_up.weight", cinder::GgmlType::F16, {64, 128});
		b.add_tensor(p + "ffn_down.weight", cinder::GgmlType::F16, {128, 64});
	}

	/* Layer 3: FullAttention with gated Q projection (2 * 4 * 16 = 128) */
	{
		std::string p = "blk.3.";
		b.add_tensor(p + "attn_norm.weight", cinder::GgmlType::F32, {64});
		b.add_tensor(p + "attn_q.weight", cinder::GgmlType::F16, {64, 128});
		b.add_tensor(p + "attn_k.weight", cinder::GgmlType::F16, {64, 32});
		b.add_tensor(p + "attn_v.weight", cinder::GgmlType::F16, {64, 32});
		b.add_tensor(p + "attn_output.weight", cinder::GgmlType::F16, {64, 64});
		b.add_tensor(p + "attn_q_norm.weight", cinder::GgmlType::F32, {16});
		b.add_tensor(p + "attn_k_norm.weight", cinder::GgmlType::F32, {16});
		b.add_tensor(p + "post_attention_norm.weight", cinder::GgmlType::F32, {64});
		b.add_tensor(p + "ffn_gate.weight", cinder::GgmlType::F16, {64, 128});
		b.add_tensor(p + "ffn_up.weight", cinder::GgmlType::F16, {64, 128});
		b.add_tensor(p + "ffn_down.weight", cinder::GgmlType::F16, {128, 64});
	}

	TempFile tf;
	CHECK(tf.write_all(b.build()));

	cinder::GgufFile gguf;
	std::string err;
	CHECK_EQ(gguf.open(tf.path, &err), 0);

	cinder::ModelConfig cfg;
	CHECK_EQ(gguf.parse_model_config(cfg, &err), 0);
	CHECK_EQ(static_cast<uint32_t>(cfg.arch), static_cast<uint32_t>(cinder::ArchKind::Qwen35));
	CHECK_EQ(cfg.vocab_size, 96u);
	CHECK_EQ(cfg.n_layers, 4u);
	CHECK_EQ(cfg.head_dim, 16u);
	CHECK_EQ(cfg.rotary_dim, 8u);
	CHECK(cfg.rope_neox);
	CHECK(cfg.has_qk_norm);
	CHECK(cfg.has_attn_output_gate);
	CHECK(cfg.tied_embeddings);
	CHECK_EQ(cfg.full_attention_interval, 4u);
	CHECK_EQ(static_cast<uint32_t>(cfg.layer_kind(0)),
		 static_cast<uint32_t>(cinder::LayerKind::LinearAttention));
	CHECK_EQ(static_cast<uint32_t>(cfg.layer_kind(1)),
		 static_cast<uint32_t>(cinder::LayerKind::LinearAttention));
	CHECK_EQ(static_cast<uint32_t>(cfg.layer_kind(2)),
		 static_cast<uint32_t>(cinder::LayerKind::LinearAttention));
	CHECK_EQ(static_cast<uint32_t>(cfg.layer_kind(3)),
		 static_cast<uint32_t>(cinder::LayerKind::FullAttention));
	CHECK_EQ(cfg.ssm_conv_kernel, 4u);
	CHECK_EQ(cfg.ssm_key_heads, 2u);
	CHECK_EQ(cfg.ssm_val_heads, 4u);
	CHECK_EQ(cfg.ssm_key_dim, 16u);
	CHECK_EQ(cfg.ssm_val_dim, 16u);
	CHECK_EQ(cfg.ssm_inner_dim, 64u);
	CHECK_EQ(cfg.ssm_qkv_dim, 128u);
	CHECK(!cfg.ssm_v_head_interleaved);
	CHECK(gguf.find_tensor("blk.0.post_attention_norm.weight") != nullptr);

	/* Also verify fallback inference when optional SSM metadata keys are omitted. */
	GgufBuilder b2(3, 32);
	b2.add_string("general.architecture", "qwen35");
	b2.add_u32("qwen35.block_count", 2);
	b2.add_u32("qwen35.embedding_length", 64);
	b2.add_u32("qwen35.feed_forward_length", 128);
	b2.add_u32("qwen35.attention.head_count", 4);
	b2.add_u32("qwen35.ssm.group_count", 2);
	b2.add_tensor("token_embd.weight", cinder::GgmlType::F16, {64, 32});
	b2.add_tensor("blk.0.attn_qkv.weight", cinder::GgmlType::F16, {64, 128});
	b2.add_tensor("blk.0.ssm_conv1d.weight", cinder::GgmlType::F32, {4, 128});
	b2.add_tensor("blk.0.ssm_a", cinder::GgmlType::F32, {4});
	b2.add_tensor("blk.0.ssm_out.weight", cinder::GgmlType::F16, {64, 64});
	b2.add_tensor("blk.1.attn_q.weight", cinder::GgmlType::F16, {64, 64});

	TempFile tf2;
	CHECK(tf2.write_all(b2.build()));
	cinder::GgufFile gguf2;
	CHECK_EQ(gguf2.open(tf2.path, &err), 0);
	cinder::ModelConfig cfg2;
	CHECK_EQ(gguf2.parse_model_config(cfg2, &err), 0);
	CHECK_EQ(cfg2.ssm_val_heads, 4u);
	CHECK_EQ(cfg2.ssm_inner_dim, 64u);
	CHECK_EQ(cfg2.ssm_val_dim, 16u);
	CHECK_EQ(cfg2.ssm_key_dim, 16u);
	CHECK_EQ(cfg2.ssm_qkv_dim, 128u);
	CHECK(!cfg2.has_attn_output_gate);
}

void test_corrupt_and_truncated_gguf()
{
	cinder::GgufFile gguf;
	std::string err;

	/* 1. Missing file */
	CHECK_EQ(gguf.open("/tmp/cinder_nonexistent_gguf_file_99999.gguf", &err), -ENOENT);
	CHECK(!err.empty());

	/* 2. Too small file */
	{
		TempFile tf;
		CHECK(tf.write_all({0x47, 0x47, 0x55, 0x46, 0x03, 0x00}));
		CHECK(gguf.open(tf.path, &err) < 0);
		CHECK(!gguf.is_open());
	}

	/* 3. Bad magic */
	{
		std::vector<uint8_t> buf(64, 0);
		buf[0] = 'B'; buf[1] = 'A'; buf[2] = 'D'; buf[3] = '!';
		TempFile tf;
		CHECK(tf.write_all(buf));
		CHECK_EQ(gguf.open(tf.path, &err), -EINVAL);
	}

	/* 4. Unsupported version (4) */
	{
		GgufBuilder b(/*version=*/4);
		TempFile tf;
		CHECK(tf.write_all(b.build()));
		CHECK_EQ(gguf.open(tf.path, &err), -EINVAL);
	}

	/* 5. Invalid non-power-of-two alignment */
	{
		GgufBuilder b(3, 32);
		b.add_u32("general.alignment", 48);
		TempFile tf;
		CHECK(tf.write_all(b.build()));
		CHECK_EQ(gguf.open(tf.path, &err), -EINVAL);
	}

	/* 6. Truncated valid GGUF (chop off 1 byte from tensor payload & mid-header) */
	{
		GgufBuilder b(3, 32);
		b.add_string("general.architecture", "llama");
		b.add_tensor("token_embd.weight", cinder::GgmlType::F32, {16, 8});
		std::vector<uint8_t> valid = b.build();

		/* Chop 1 byte off end -> tensor data exceeds EOF */
		std::vector<uint8_t> trunc_tail(valid.begin(), valid.end() - 1);
		TempFile tf1;
		CHECK(tf1.write_all(trunc_tail));
		CHECK_EQ(gguf.open(tf1.path, &err), -EOVERFLOW);

		/* Chop mid-header */
		std::vector<uint8_t> trunc_hdr(valid.begin(), valid.begin() + 36);
		TempFile tf2;
		CHECK(tf2.write_all(trunc_hdr));
		CHECK(gguf.open(tf2.path, &err) < 0);
	}

	/* 7. Overflowing tensor rel_offset (UINT64_MAX - 16) */
	{
		GgufBuilder b(3, 32);
		b.add_tensor("w", cinder::GgmlType::F32, {4});
		std::vector<uint8_t> raw = b.build();
		/* Header(24) + name_len(8) + "w"(1) + ndims(4) + dim0(8) + type(4) = 49, rel_offset at 49..56 */
		uint64_t bad_off = 0xFFFFFFFFFFFFFFF0ull;
		std::memcpy(raw.data() + 49, &bad_off, sizeof(bad_off));
		TempFile tf;
		CHECK(tf.write_all(raw));
		CHECK_EQ(gguf.open(tf.path, &err), -EOVERFLOW);
	}

	/* 8. Huge KV array count */
	{
		std::vector<uint8_t> raw;
		auto push = [&](auto v) {
			uint8_t tmp[sizeof(v)];
			std::memcpy(tmp, &v, sizeof(v));
			raw.insert(raw.end(), tmp, tmp + sizeof(v));
		};
		push(static_cast<uint32_t>(0x46554747u));
		push(static_cast<uint32_t>(3));
		push(static_cast<uint64_t>(0)); /* n_tensors */
		push(static_cast<uint64_t>(1)); /* n_kv */
		push(static_cast<uint64_t>(1)); /* key len */
		raw.push_back('k');
		push(static_cast<uint32_t>(cinder::GgufValType::Array));
		push(static_cast<uint32_t>(cinder::GgufValType::Uint32));
		push(static_cast<uint64_t>(0xFFFFFFFFFFFFFFFFull));
		TempFile tf;
		CHECK(tf.write_all(raw));
		CHECK_EQ(gguf.open(tf.path, &err), -EOVERFLOW);
	}

	/* 9. Unsupported model quant type (Q4_1 = 3) caught in parse_model_config */
	{
		GgufBuilder b(3, 32);
		b.add_string("general.architecture", "llama");
		b.add_u32("llama.block_count", 1);
		b.add_u32("llama.embedding_length", 256);
		b.add_u32("llama.feed_forward_length", 512);
		b.add_u32("llama.attention.head_count", 4);
		b.add_tensor("token_embd.weight", cinder::GgmlType::F16, {256, 16});
		/* Q8_1 (raw_type=9): block_size=32, type_size=36 -> 8 blocks per 256-wide row */
		b.add_raw_tensor("blk.0.attn_q.weight", 9u, {256, 256}, 288u, 0x77);
		TempFile tf;
		CHECK(tf.write_all(b.build()));
		CHECK_EQ(gguf.open(tf.path, &err), 0);
		cinder::ModelConfig cfg;
		CHECK_EQ(gguf.parse_model_config(cfg, &err), -ENOTSUP);
	}

	/* 10. Crafted 0x80000000 SSM group_count/state_size (must not div-by-zero / wrap 32-bit) */
	{
		GgufBuilder b(3, 32);
		b.add_string("general.architecture", "qwen35");
		b.add_u32("qwen35.block_count", 1);
		b.add_u32("qwen35.embedding_length", 32);
		b.add_u32("qwen35.feed_forward_length", 64);
		b.add_u32("qwen35.attention.head_count", 2);
		b.add_u32("qwen35.attention.key_length", 16);
		b.add_u32("qwen35.ssm.group_count", 0x80000000u);
		b.add_u32("qwen35.ssm.time_step_rank", 2);
		b.add_u32("qwen35.ssm.inner_size", 16);
		b.add_tensor("token_embd.weight", cinder::GgmlType::F32, {32, 16});
		b.add_tensor("blk.0.ssm_conv1d.weight", cinder::GgmlType::F32, {4, 48});
		TempFile tf;
		CHECK(tf.write_all(b.build()));
		CHECK_EQ(gguf.open(tf.path, &err), 0);
		cinder::ModelConfig cfg;
		CHECK(gguf.parse_model_config(cfg, &err) < 0);
	}

	/* 11. Unbounded block_count DoS rejected cleanly without huge allocation */
	{
		GgufBuilder b(3, 32);
		b.add_string("general.architecture", "llama");
		b.add_u32("llama.block_count", 0xFFFFFFFFu);
		b.add_u32("llama.embedding_length", 32);
		b.add_u32("llama.feed_forward_length", 64);
		b.add_u32("llama.attention.head_count", 2);
		TempFile tf;
		CHECK(tf.write_all(b.build()));
		CHECK_EQ(gguf.open(tf.path, &err), 0);
		cinder::ModelConfig cfg;
		CHECK_EQ(gguf.parse_model_config(cfg, &err), -EINVAL);
	}

	/* 12. Misaligned tensor rel_offset rejected cleanly */
	{
		GgufBuilder b(3, 32);
		b.add_tensor("w", cinder::GgmlType::F32, {4});
		std::vector<uint8_t> raw = b.build();
		raw.resize(raw.size() + 32, 0); /* extra slack so range check passes */
		uint64_t misaligned_off = 3ull; /* not divisible by alignment=32 */
		std::memcpy(raw.data() + 49, &misaligned_off, sizeof(misaligned_off));
		TempFile tf;
		CHECK(tf.write_all(raw));
		CHECK_EQ(gguf.open(tf.path, &err), -EINVAL);
	}

	/* 13. Non-positive and NaN rms_eps / rope_theta rejected cleanly */
	{
		const float bad_vals[] = {0.0f, -1e-5f, std::numeric_limits<float>::quiet_NaN()};
		for (float bad : bad_vals) {
			for (int which = 0; which < 2; which++) {
				GgufBuilder b(3, 32);
				b.add_string("general.architecture", "qwen3");
				b.add_u32("qwen3.block_count", 1);
				b.add_u32("qwen3.embedding_length", 32);
				b.add_u32("qwen3.feed_forward_length", 64);
				b.add_u32("qwen3.attention.head_count", 2);
				b.add_u32("qwen3.attention.head_count_kv", 2);
				b.add_u32("qwen3.attention.key_length", 16);
				b.add_u32("qwen3.vocab_size", 16);
				if (which == 0)
					b.add_f32("qwen3.attention.layer_norm_rms_epsilon", bad);
				else
					b.add_f32("qwen3.rope.freq_base", bad);
				TempFile tf;
				CHECK(tf.write_all(b.build()));
				CHECK_EQ(gguf.open(tf.path, &err), 0);
				cinder::ModelConfig cfg;
				CHECK_EQ(gguf.parse_model_config(cfg, &err), -EINVAL);
			}
		}
	}

	/* 14. Completely unknown GGML type (raw_type=99) rejected in open() */
	{
		GgufBuilder b(3, 32);
		b.add_raw_tensor("w", 99u, {32}, 16u, 0x55);
		TempFile tf;
		CHECK(tf.write_all(b.build()));
		CHECK_EQ(gguf.open(tf.path, &err), -EINVAL);
		CHECK(!gguf.is_open());
	}
}

void test_gpt2_bpe_tokenizer()
{
	std::vector<std::string> tokens;
	std::vector<int32_t> types;

	/* First 256 tokens: GPT-2 byte alphabet */
	for (uint32_t b = 0; b < 256; b++) {
		tokens.push_back(gpt2_encode_byte(static_cast<uint8_t>(b)));
		types.push_back(1);
	}

	const std::string sp = gpt2_encode_byte(' ');  /* Ġ */
	const std::string nl = gpt2_encode_byte('\n'); /* Ċ */

	auto add_tok = [&](const std::string &t, int32_t ty = 1) -> int32_t {
		int32_t id = static_cast<int32_t>(tokens.size());
		tokens.push_back(t);
		types.push_back(ty);
		return id;
	};

	add_tok("He");
	add_tok("Hel");
	add_tok("Hell");
	int32_t id_hello = add_tok("Hello");
	add_tok(sp + "w");
	add_tok(sp + "wo");
	add_tok(sp + "wor");
	add_tok(sp + "worl");
	int32_t id_world = add_tok(sp + "world");
	int32_t id_cont_s = add_tok("'s");
	int32_t id_dbl_nl = add_tok(nl + nl);
	int32_t id_im_start = add_tok("<|im_start|>", 3);
	int32_t id_im_end   = add_tok("<|im_end|>", 3);
	int32_t id_eot      = add_tok("<|endoftext|>", 3);

	std::vector<std::string> merges = {
		"H e",
		"He l",
		"Hel l",
		"Hell o",
		sp + " w",
		sp + "w o",
		sp + "wo r",
		sp + "wor l",
		sp + "worl d",
		"' s",
		nl + " " + nl,
	};

	GgufBuilder b(3, 32);
	b.add_string("general.architecture", "qwen35");
	b.add_string("tokenizer.ggml.model", "gpt2");
	b.add_string("tokenizer.ggml.pre", "qwen2");
	b.add_string_array("tokenizer.ggml.tokens", tokens);
	b.add_i32_array("tokenizer.ggml.token_type", types);
	b.add_string_array("tokenizer.ggml.merges", merges);
	b.add_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(id_im_end));
	const std::string chat_tmpl =
		"{%- set args_value = args_value | string if args_value is string else args_value | tojson | safe %}\n";
	b.add_string("tokenizer.chat_template", chat_tmpl);

	TempFile tf;
	CHECK(tf.write_all(b.build()));

	cinder::GgufFile gguf;
	std::string err;
	CHECK_EQ(gguf.open(tf.path, &err), 0);

	cinder::Tokenizer tok;
	CHECK_EQ(tok.load_from_gguf(gguf, &err), 0);
	CHECK(tok.is_gpt2_bpe());
	CHECK_EQ(tok.chat_template(), chat_tmpl);
	{
		/* A Qwen3.6-style tool-call argument rule in the template renders JSON scalars (true), not Python (True). */
		cinder::ChatMessage call;
		call.role = "assistant";
		call.tool_calls.push_back(cinder::ChatToolCall{"call_1", "f", "{\"flag\":true}"});
		std::string rendered;
		for (const cinder::ChatSegment &seg :
		     tok.render_messages(cinder::ArchKind::Qwen35, {call}, false, false))
			rendered += seg.text;
		CHECK(rendered.find("<parameter=flag>\ntrue\n</parameter>") != std::string::npos);
	}
	CHECK_EQ(tok.eos_id(), id_im_end);
	CHECK(tok.is_eos(id_im_end));
	CHECK(tok.is_eos(id_eot));
	CHECK(!tok.is_eos(id_im_start));

	/* Verify ChatML prompt formatting and exact round-trip */
	std::string chat = tok.format_chat_prompt(cinder::ArchKind::Qwen35,
						  "Hello world!\n\nIt's a test.",
						  "Be brief.");
	CHECK_EQ(chat, std::string("<|im_start|>system\nBe brief.<|im_end|>\n"
				   "<|im_start|>user\nHello world!\n\nIt's a test.<|im_end|>\n"
				   "<|im_start|>assistant\n"));

	std::vector<int32_t> ids = tok.encode(chat, false);
	CHECK(!ids.empty());
	CHECK_EQ(ids.front(), id_im_start);

	bool saw_im_end = false;
	bool saw_hello = false;
	bool saw_world = false;
	bool saw_cont_s = false;
	bool saw_dbl_nl = false;
	for (int32_t id : ids) {
		if (id == id_im_end)  saw_im_end = true;
		if (id == id_hello)   saw_hello = true;
		if (id == id_world)   saw_world = true;
		if (id == id_cont_s)  saw_cont_s = true;
		if (id == id_dbl_nl)  saw_dbl_nl = true;
	}
	CHECK(saw_im_end);
	CHECK(saw_hello);
	CHECK(saw_world);
	CHECK(saw_cont_s);
	CHECK(saw_dbl_nl);

	CHECK_EQ(tok.decode(ids), chat);
	CHECK_EQ(tok.decode_token(id_world), std::string(" world"));
	CHECK_EQ(tok.decode_token(id_im_start), std::string("<|im_start|>"));
	CHECK_EQ(tok.decode_token(-1), std::string(""));
	CHECK_EQ(tok.decode_token(999999), std::string(""));

	/* Multi-byte UTF-8 and whitespace round-trip */
	std::string utf8_text = "caf\xc3\xa9  123\t\nHello world";
	CHECK_EQ(tok.decode(tok.encode(utf8_text, false)), utf8_text);
}

void test_sentencepiece_tokenizer()
{
	std::vector<std::string> tokens;
	std::vector<float> scores;
	std::vector<int32_t> types;

	auto add_tok = [&](const std::string &t, float sc, int32_t ty = 1) -> int32_t {
		int32_t id = static_cast<int32_t>(tokens.size());
		tokens.push_back(t);
		scores.push_back(sc);
		types.push_back(ty);
		return id;
	};

	add_tok("<unk>", 0.0f, 2);
	int32_t id_bos = add_tok("<s>", 0.0f, 3);
	int32_t id_eos = add_tok("</s>", 0.0f, 3);

	/* 256 byte fallback tokens <0x00>..<0xFF> */
	for (uint32_t b = 0; b < 256; b++) {
		char buf[8];
		std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
		add_tok(buf, -100.0f, 6);
	}

	const std::string sp = "\xe2\x96\x81";
	add_tok(sp, -10.0f);
	for (char c = 'A'; c <= 'Z'; c++)
		add_tok(std::string(1, c), -10.0f);
	for (char c = 'a'; c <= 'z'; c++)
		add_tok(std::string(1, c), -10.0f);
	add_tok("!", -10.0f);

	/* Merged pieces with descending/ordered scores */
	add_tok(sp + "H", -5.0f);
	add_tok(sp + "He", -4.0f);
	add_tok(sp + "Hel", -3.0f);
	add_tok(sp + "Hell", -2.0f);
	int32_t id_hello = add_tok(sp + "Hello", -1.0f);

	add_tok(sp + "w", -5.0f);
	add_tok(sp + "wo", -4.0f);
	add_tok(sp + "wor", -3.0f);
	add_tok(sp + "worl", -2.0f);
	int32_t id_world = add_tok(sp + "world", -1.0f);

	GgufBuilder b(/*version=*/2, /*alignment=*/32);
	b.add_string("general.architecture", "llama");
	b.add_string("tokenizer.ggml.model", "llama");
	b.add_string_array("tokenizer.ggml.tokens", tokens);
	b.add_f32_array("tokenizer.ggml.scores", scores);
	b.add_i32_array("tokenizer.ggml.token_type", types);
	b.add_u32("tokenizer.ggml.bos_token_id", static_cast<uint32_t>(id_bos));
	b.add_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(id_eos));
	b.add_bool("tokenizer.ggml.add_bos_token", true);

	TempFile tf;
	CHECK(tf.write_all(b.build()));

	cinder::GgufFile gguf;
	std::string err;
	CHECK_EQ(gguf.open(tf.path, &err), 0);
	CHECK_EQ(gguf.version(), 2u);

	cinder::Tokenizer tok;
	CHECK_EQ(tok.load_from_gguf(gguf, &err), 0);
	CHECK(!tok.is_gpt2_bpe());
	CHECK_EQ(tok.bos_id(), id_bos);
	CHECK_EQ(tok.eos_id(), id_eos);
	CHECK(tok.is_eos(id_eos));

	/* Score-driven merge check */
	std::vector<int32_t> ids = tok.encode("Hello world", false);
	CHECK_EQ(ids.size(), 2u);
	CHECK_EQ(ids[0], id_hello);
	CHECK_EQ(ids[1], id_world);
	CHECK_EQ(tok.decode(ids), std::string("Hello world"));
	CHECK_EQ(tok.decode_token(id_world), std::string(" world"));

	/* BOS prepend */
	std::vector<int32_t> ids_bos = tok.encode("Hello world", true);
	CHECK_EQ(ids_bos.size(), 3u);
	CHECK_EQ(ids_bos[0], id_bos);
	CHECK_EQ(tok.decode(ids_bos), std::string("<s>Hello world"));

	/* Byte fallback (<0x0A>, UTF-8 'é', invalid raw byte 0xFE) */
	std::string tricky = "Hello\ncaf\xc3\xa9\xfe!";
	std::vector<int32_t> tricky_ids = tok.encode(tricky, false);
	CHECK(!tricky_ids.empty());
	CHECK_EQ(tok.decode(tricky_ids), tricky);

	/* Llama chat passthrough when Llama-3 header tokens are absent */
	CHECK_EQ(tok.format_chat_prompt(cinder::ArchKind::Llama, "Hi", "Sys"),
		 std::string("Hi"));

	/* BOS policy: Llama-2 SPM adds BOS unless text already starts with <s> */
	CHECK(tok.add_bos_default());
	CHECK(tok.should_add_bos("Hi"));
	CHECK(!tok.should_add_bos("<s>Hi"));

	/* Long-string SPM priority-queue merge stress test */
	std::string long_spm;
	for (int i = 0; i < 300; i++)
		long_spm += (i > 0 ? " " : "") + std::string("Hello world");
	std::vector<int32_t> long_ids = tok.encode(long_spm, false);
	CHECK_EQ(long_ids.size(), 600u);
	CHECK_EQ(tok.decode(long_ids), long_spm);
}

void test_tokenizer_bos_and_unk_and_long_bpe()
{
	/* 1. SPM without byte fallbacks must emit <unk> rather than silently dropping chars */
	{
		std::vector<std::string> tokens = {"<unk>", "<s>", "</s>", "\xe2\x96\x81", "a", "b"};
		std::vector<float> scores       = {0.0f, 0.0f, 0.0f, -1.0f, -1.0f, -1.0f};
		std::vector<int32_t> types      = {2, 3, 3, 1, 1, 1};

		GgufBuilder b(3, 32);
		b.add_string("general.architecture", "llama");
		b.add_string("tokenizer.ggml.model", "llama");
		b.add_string_array("tokenizer.ggml.tokens", tokens);
		b.add_f32_array("tokenizer.ggml.scores", scores);
		b.add_i32_array("tokenizer.ggml.token_type", types);
		b.add_u32("tokenizer.ggml.bos_token_id", 1);
		b.add_u32("tokenizer.ggml.eos_token_id", 2);

		TempFile tf;
		CHECK(tf.write_all(b.build()));
		cinder::GgufFile gguf;
		cinder::Tokenizer tok;
		CHECK_EQ(gguf.open(tf.path), 0);
		CHECK_EQ(tok.load_from_gguf(gguf), 0);

		/* 'Z' is absent and no <0x5A> byte fallback -> must emit <unk> (id=0) */
		std::vector<int32_t> ids = tok.encode("aZb", false);
		bool saw_unk = false;
		for (int32_t id : ids) {
			if (id == 0)
				saw_unk = true;
		}
		CHECK(saw_unk);
	}

	/* 2. Llama-3 GPT-2 BPE with add_bos_token=true: adds BOS on --raw, avoids double BOS on --chat */
	{
		std::vector<std::string> tokens;
		std::vector<int32_t> types;
		for (uint32_t b = 0; b < 256; b++) {
			tokens.push_back(gpt2_encode_byte(static_cast<uint8_t>(b)));
			types.push_back(1);
		}
		int32_t id_bos = static_cast<int32_t>(tokens.size());
		tokens.push_back("<|begin_of_text|>"); types.push_back(3);
		tokens.push_back("<|start_header_id|>"); types.push_back(3);
		tokens.push_back("<|end_header_id|>"); types.push_back(3);
		tokens.push_back("<|eot_id|>"); types.push_back(3);
		tokens.push_back("aa"); types.push_back(1);
		tokens.push_back("aaaa"); types.push_back(1);

		std::vector<std::string> merges = {"a a", "aa aa"};

		GgufBuilder b(3, 32);
		b.add_string("general.architecture", "llama");
		b.add_string("tokenizer.ggml.model", "gpt2");
		b.add_string("tokenizer.ggml.pre", "llama-bpe");
		b.add_string_array("tokenizer.ggml.tokens", tokens);
		b.add_i32_array("tokenizer.ggml.token_type", types);
		b.add_string_array("tokenizer.ggml.merges", merges);
		b.add_u32("tokenizer.ggml.bos_token_id", static_cast<uint32_t>(id_bos));
		b.add_bool("tokenizer.ggml.add_bos_token", true);

		TempFile tf;
		CHECK(tf.write_all(b.build()));
		cinder::GgufFile gguf;
		cinder::Tokenizer tok;
		CHECK_EQ(gguf.open(tf.path), 0);
		CHECK_EQ(tok.load_from_gguf(gguf), 0);

		CHECK(tok.add_bos_default());
		CHECK(tok.should_add_bos("raw prompt"));
		std::string l3_chat = tok.format_chat_prompt(cinder::ArchKind::Llama, "Hi", "");
		CHECK(!tok.should_add_bos(l3_chat)); /* already starts with <|begin_of_text|> */

		/* Long-string BPE priority-queue merge check: 2048 'a's -> 512 "aaaa" tokens */
		std::string big(2048, 'a');
		std::vector<int32_t> big_ids = tok.encode(big, false);
		CHECK_EQ(big_ids.size(), 512u);
		CHECK_EQ(tok.decode(big_ids), big);

		/* PQ leftmost tie-break & staleness cascade: "aaa" -> ["aa", "a"] */
		std::vector<int32_t> aaa_ids = tok.encode("aaa", false);
		CHECK_EQ(aaa_ids.size(), 2u);
		CHECK_EQ(tok.decode_token(aaa_ids[0]), std::string("aa"));
		CHECK_EQ(tok.decode_token(aaa_ids[1]), std::string("a"));
	}

	/* 3. SPM PQ equal-score tie-breaking, staleness cascade, and NaN score sanitization */
	{
		const float nan_val = std::numeric_limits<float>::quiet_NaN();
		std::vector<std::string> tokens = {
			"<unk>", "<s>", "</s>",
			"\xe2\x96\x81", "a", "b", "aa", "ab", "ba"
		};
		/* "aa" has finite score -1.0; "ab" has NaN (must be sanitized to -inf); "ba" ties at -1.0 */
		std::vector<float> scores = {
			0.0f, 0.0f, 0.0f,
			-5.0f, -5.0f, -5.0f, -1.0f, nan_val, -1.0f
		};
		std::vector<int32_t> types = {2, 3, 3, 1, 1, 1, 1, 1, 1};

		GgufBuilder b(3, 32);
		b.add_string("general.architecture", "llama");
		b.add_string("tokenizer.ggml.model", "llama");
		b.add_string_array("tokenizer.ggml.tokens", tokens);
		b.add_f32_array("tokenizer.ggml.scores", scores);
		b.add_i32_array("tokenizer.ggml.token_type", types);
		b.add_u32("tokenizer.ggml.bos_token_id", 1);
		b.add_u32("tokenizer.ggml.eos_token_id", 2);

		TempFile tf;
		CHECK(tf.write_all(b.build()));
		cinder::GgufFile gguf;
		cinder::Tokenizer tok;
		CHECK_EQ(gguf.open(tf.path), 0);
		CHECK_EQ(tok.load_from_gguf(gguf), 0);

		/* "aaa" -> ["▁", "aa", "a"] (leftmost tie-break on equal-score "aa" candidates) */
		std::vector<int32_t> spm_aaa = tok.encode("aaa", false);
		CHECK_EQ(spm_aaa.size(), 3u);
		CHECK_EQ(spm_aaa[0], 3); /* "▁" */
		CHECK_EQ(spm_aaa[1], 6); /* "aa" */
		CHECK_EQ(spm_aaa[2], 4); /* "a" */

		/* "aba": "ab" has sanitized -inf (was NaN), "ba" has -1.0 -> merges "ba" cleanly without UB */
		std::vector<int32_t> spm_aba = tok.encode("aba", false);
		CHECK_EQ(spm_aba.size(), 3u);
		CHECK_EQ(spm_aba[0], 3); /* "▁" */
		CHECK_EQ(spm_aba[1], 4); /* "a" */
		CHECK_EQ(spm_aba[2], 8); /* "ba" */
		CHECK_EQ(tok.decode(spm_aba), std::string("aba"));
	}
}

void test_multi_shard_gguf()
{
	TempDir td;
	CHECK(!td.dir.empty());

	const std::string s1 = "testmodel-00001-of-00003.gguf";
	const std::string s2 = "testmodel-00002-of-00003.gguf";
	const std::string s3 = "testmodel-00003-of-00003.gguf";

	/* Shard 1: metadata only (0 tensors), matching real Qwen3.8-Flash-Next layout */
	GgufBuilder b1(3, 32);
	b1.add_u16("split.no", 0);
	b1.add_u16("split.count", 3);
	b1.add_i32("split.tensors.count", 4);
	b1.add_string("general.architecture", "llama");
	b1.add_u32("llama.block_count", 1);
	b1.add_u32("llama.embedding_length", 64);
	b1.add_u32("llama.feed_forward_length", 128);
	b1.add_u32("llama.attention.head_count", 2);

	/* Shard 2: holds 2 tensors with custom alignment=64 */
	GgufBuilder b2(3, 64);
	b2.add_u32("general.alignment", 64);
	b2.add_u16("split.no", 1);
	b2.add_u16("split.count", 3);
	b2.add_tensor("token_embd.weight", cinder::GgmlType::F16, {64, 32}, 0x21);
	b2.add_tensor("blk.0.attn_q.weight", cinder::GgmlType::Q4_0, {64, 64}, 0x22);

	/* Shard 3: holds 2 tensors with default alignment=32 */
	GgufBuilder b3(3, 32);
	b3.add_u16("split.no", 2);
	b3.add_u16("split.count", 3);
	b3.add_tensor("blk.0.ffn_gate.weight", cinder::GgmlType::Q5_0, {64, 128}, 0x31);
	b3.add_tensor("output_norm.weight", cinder::GgmlType::F32, {64}, 0x32);

	std::vector<uint8_t> d1 = b1.build();
	std::vector<uint8_t> d2 = b2.build();
	std::vector<uint8_t> d3 = b3.build();
	CHECK(td.write_file(s1, d1));
	CHECK(td.write_file(s2, d2));
	CHECK(td.write_file(s3, d3));

	/* 1. Open from shard 1 */
	{
		cinder::GgufFile gguf;
		std::string err;
		CHECK_EQ(gguf.open(td.path_for(s1), &err), 0);
		CHECK(gguf.is_open());
		CHECK(gguf.is_multi_shard());
		CHECK_EQ(gguf.shard_count(), 3u);
		CHECK_EQ(gguf.tensor_count(), 4u);
		CHECK_EQ(gguf.file_size(), d1.size() + d2.size() + d3.size());

		const cinder::TensorView *t_emb = gguf.find_tensor("token_embd.weight");
		const cinder::TensorView *t_q   = gguf.find_tensor("blk.0.attn_q.weight");
		const cinder::TensorView *t_ffn = gguf.find_tensor("blk.0.ffn_gate.weight");
		const cinder::TensorView *t_nrm = gguf.find_tensor("output_norm.weight");
		CHECK(t_emb != nullptr && t_q != nullptr && t_ffn != nullptr && t_nrm != nullptr);
		CHECK_EQ(t_emb->data[0], static_cast<uint8_t>(0x21u ^ 0x11u));
		CHECK_EQ(t_q->data[t_q->nbytes - 1], static_cast<uint8_t>(0x22u ^ 0x22u));
		CHECK_EQ(t_ffn->data[0], static_cast<uint8_t>(0x31u ^ 0x11u));
		CHECK_EQ(t_nrm->data[t_nrm->nbytes - 1], static_cast<uint8_t>(0x32u ^ 0x22u));

		cinder::ModelConfig cfg;
		CHECK_EQ(gguf.parse_model_config(cfg, &err), 0);
		CHECK_EQ(cfg.vocab_size, 32u);
		CHECK_EQ(cfg.d_model, 64u);
	}

	/* 2. Open starting from shard 2 directly (must reload metadata from shard 1) */
	{
		cinder::GgufFile gguf;
		std::string err;
		CHECK_EQ(gguf.open(td.path_for(s2), &err), 0);
		CHECK(gguf.is_multi_shard());
		CHECK_EQ(gguf.shard_count(), 3u);
		CHECK_EQ(gguf.tensor_count(), 4u);
		std::string arch;
		CHECK(gguf.get_string("general.architecture", arch) && arch == "llama");
		CHECK(gguf.find_tensor("output_norm.weight") != nullptr);
	}

	/* 3. Duplicate tensor name across shards rejected cleanly */
	{
		GgufBuilder b3_dup(3, 32);
		b3_dup.add_u16("split.no", 2);
		b3_dup.add_u16("split.count", 3);
		b3_dup.add_tensor("blk.0.attn_q.weight", cinder::GgmlType::Q4_0, {64, 64}, 0x99);
		b3_dup.add_tensor("output_norm.weight", cinder::GgmlType::F32, {64}, 0x32);
		CHECK(td.write_file(s3, b3_dup.build()));

		cinder::GgufFile gguf;
		std::string err;
		CHECK_EQ(gguf.open(td.path_for(s1), &err), -EINVAL);
		CHECK(!gguf.is_open());
		CHECK_EQ(gguf.shard_count(), 0u);
	}

	/* 4. split.tensors.count mismatch rejected cleanly */
	{
		GgufBuilder b3_short(3, 32);
		b3_short.add_u16("split.no", 2);
		b3_short.add_u16("split.count", 3);
		b3_short.add_tensor("output_norm.weight", cinder::GgmlType::F32, {64}, 0x32);
		CHECK(td.write_file(s3, b3_short.build()));

		cinder::GgufFile gguf;
		std::string err;
		CHECK_EQ(gguf.open(td.path_for(s1), &err), -EINVAL);
		CHECK(!gguf.is_open());
	}

	/* 5. Truncated shard 3 rejected cleanly */
	{
		std::vector<uint8_t> d3_trunc(d3.begin(), d3.end() - 1);
		CHECK(td.write_file(s3, d3_trunc));

		cinder::GgufFile gguf;
		std::string err;
		CHECK_EQ(gguf.open(td.path_for(s1), &err), -EOVERFLOW);
		CHECK(!gguf.is_open());
		CHECK_EQ(gguf.shard_count(), 0u);
	}

	/* 6. Missing shard 3 rejected cleanly */
	{
		td.remove_file(s3);
		cinder::GgufFile gguf;
		std::string err;
		CHECK_EQ(gguf.open(td.path_for(s1), &err), -ENOENT);
		CHECK(!gguf.is_open());
		CHECK_EQ(gguf.shard_count(), 0u);
	}
}

void test_all_11_quant_types()
{
	GgufBuilder b(/*version=*/3, /*alignment=*/32);
	b.add_string("general.architecture", "llama");
	b.add_u32("llama.block_count", 1);
	b.add_u32("llama.embedding_length", 256);
	b.add_u32("llama.feed_forward_length", 256);
	b.add_u32("llama.attention.head_count", 4);

	/* Test u32/u64 array accessors including type conversions & error rejections */
	b.add_u32_array("arr.u32", {10u, 20u, 30u});
	b.add_u64_array("arr.u64_small", {100ull, 200ull});
	b.add_u64_array("arr.u64_big", {0x100000001ull, 0x9E3779B97F4A7C15ull});
	b.add_i32_array("arr.i32_pos", {1, 2, 3});
	b.add_i32_array("arr.i32_neg", {1, -2, 3});
	b.add_i64_array("arr.i64_neg", {5, -1});
	b.add_bool_array("arr.bool", {true, false, true});

	/* All 11 supported GgmlTypes */
	struct QuantCase {
		const char *name;
		cinder::GgmlType type;
		uint64_t ne0;
		uint64_t ne1;
		size_t expected_nbytes;
		uint8_t fill;
	};
	const QuantCase cases[] = {
		{"token_embd.weight",      cinder::GgmlType::F32,    256, 8,  256 * 4 * 8,             0x11},
		{"output_norm.weight",     cinder::GgmlType::F16,    256, 1,  256 * 2,                 0x12},
		{"output.weight",          cinder::GgmlType::BF16,   256, 8,  256 * 2 * 8,             0x13},
		{"blk.0.attn_q.weight",    cinder::GgmlType::Q4_0,   256, 4,  (256 / 32) * 18 * 4,     0x14},
		{"blk.0.attn_k.weight",    cinder::GgmlType::Q5_0,   256, 4,  (256 / 32) * 22 * 4,     0x15},
		{"blk.0.attn_v.weight",    cinder::GgmlType::Q5_1,   256, 4,  (256 / 32) * 24 * 4,     0x16},
		{"blk.0.attn_output.weight", cinder::GgmlType::Q8_0, 256, 4,  (256 / 32) * 34 * 4,     0x17},
		{"blk.0.ffn_gate.weight",  cinder::GgmlType::Q4_K,   256, 4,  (256 / 256) * 144 * 4,   0x18},
		{"blk.0.ffn_up.weight",    cinder::GgmlType::Q5_K,   256, 4,  (256 / 256) * 176 * 4,   0x19},
		{"blk.0.ffn_down.weight",  cinder::GgmlType::Q6_K,   256, 4,  (256 / 256) * 210 * 4,   0x1A},
		{"per_layer_token_embd.weight", cinder::GgmlType::IQ4_NL, 256, 4, (256 / 32) * 18 * 4, 0x1B},
	};

	for (const auto &c : cases) {
		if (c.ne1 == 1)
			b.add_tensor(c.name, c.type, {c.ne0}, c.fill);
		else
			b.add_tensor(c.name, c.type, {c.ne0, c.ne1}, c.fill);
	}

	TempFile tf;
	CHECK(tf.write_all(b.build()));

	cinder::GgufFile gguf;
	std::string err;
	CHECK_EQ(gguf.open(tf.path, &err), 0);
	CHECK(!gguf.is_multi_shard());
	CHECK_EQ(gguf.shard_count(), 1u);
	CHECK_EQ(gguf.tensor_count(), 11u);

	/* Verify get_u32_array & get_u64_array */
	std::vector<uint32_t> u32v;
	std::vector<uint64_t> u64v;
	CHECK(gguf.get_u32_array("arr.u32", u32v) && u32v.size() == 3u && u32v[2] == 30u);
	CHECK(gguf.get_u32_array("arr.u64_small", u32v) && u32v.size() == 2u && u32v[1] == 200u);
	CHECK(!gguf.get_u32_array("arr.u64_big", u32v));
	CHECK(gguf.get_u64_array("arr.u64_big", u64v) && u64v.size() == 2u &&
	      u64v[1] == 0x9E3779B97F4A7C15ull);
	CHECK(gguf.get_u32_array("arr.i32_pos", u32v) && u32v.size() == 3u && u32v[0] == 1u);
	CHECK(!gguf.get_u32_array("arr.i32_neg", u32v));
	CHECK(!gguf.get_u64_array("arr.i64_neg", u64v));
	CHECK(gguf.get_u32_array("arr.bool", u32v) && u32v.size() == 3u &&
	      u32v[0] == 1u && u32v[1] == 0u && u32v[2] == 1u);

	const uint8_t *prev_end = nullptr;
	for (const auto &c : cases) {
		const cinder::TensorView *tv = gguf.find_tensor(c.name);
		CHECK(tv != nullptr);
		CHECK_EQ(static_cast<uint32_t>(tv->type), static_cast<uint32_t>(c.type));
		CHECK_EQ(tv->nbytes, c.expected_nbytes);
		CHECK(tv->data != nullptr);
		if (prev_end != nullptr)
			CHECK(tv->data >= prev_end);
		CHECK_EQ(tv->data[0], static_cast<uint8_t>(c.fill ^ 0x11u));
		CHECK_EQ(tv->data[tv->nbytes - 1], static_cast<uint8_t>(c.fill ^ 0x22u));
		prev_end = tv->data + tv->nbytes;
	}

	cinder::ModelConfig cfg;
	CHECK_EQ(gguf.parse_model_config(cfg, &err), 0);
	CHECK_EQ(cfg.vocab_size, 8u);
}

void test_qwen35moe_with_mtp()
{
	/* Convention A (matches real Qwen3.6-35B-A3B): block_count=5 includes 1 MTP layer at blk.4 */
	GgufBuilder b(3, 32);
	b.add_string("general.architecture", "qwen35moe");
	b.add_u32("qwen35moe.block_count", 5);
	b.add_u32("qwen35moe.nextn_predict_layers", 1);
	b.add_u32("qwen35moe.embedding_length", 64);
	/* Intentionally omit qwen35moe.feed_forward_length (absent on real MoE checkpoints) */
	b.add_u32("qwen35moe.expert_count", 8);
	b.add_u32("qwen35moe.expert_used_count", 2);
	b.add_u32_array("qwen35moe.expert_feed_forward_length", {32u, 32u, 32u, 32u});
	b.add_u32("qwen35moe.expert_shared_feed_forward_length", 48);
	b.add_f32("qwen35moe.expert_weights_scale", 0.5f);
	b.add_bool("qwen35moe.expert_weights_norm", false);
	b.add_u32("qwen35moe.attention.head_count", 4);
	b.add_u32("qwen35moe.attention.head_count_kv", 2);
	b.add_u32("qwen35moe.attention.key_length", 16);
	b.add_u32("qwen35moe.rope.dimension_count", 8);
	b.add_u32("qwen35moe.full_attention_interval", 4);
	b.add_u32("qwen35moe.ssm.conv_kernel", 4);
	b.add_u32("qwen35moe.ssm.state_size", 16);
	b.add_u32("qwen35moe.ssm.group_count", 2);
	b.add_u32("qwen35moe.ssm.time_step_rank", 4);
	b.add_u32("qwen35moe.ssm.inner_size", 64);

	b.add_tensor("token_embd.weight", cinder::GgmlType::Q8_0, {64, 64});
	b.add_tensor("output_norm.weight", cinder::GgmlType::F32, {64});
	b.add_tensor("output.weight", cinder::GgmlType::Q8_0, {64, 64});

	/* blk.0..2: LinearAttention + MoE */
	for (uint32_t l = 0; l < 3; l++) {
		std::string p = "blk." + std::to_string(l) + ".";
		b.add_tensor(p + "attn_qkv.weight", cinder::GgmlType::Q8_0, {64, 128});
		b.add_tensor(p + "ssm_conv1d.weight", cinder::GgmlType::F32, {4, 128});
		b.add_tensor(p + "ssm_a", cinder::GgmlType::F32, {4});
		b.add_tensor(p + "ssm_out.weight", cinder::GgmlType::Q8_0, {64, 64});
		b.add_tensor(p + "ffn_gate_exps.weight", cinder::GgmlType::Q4_0, {64, 32, 8});
		b.add_tensor(p + "ffn_gate_shexp.weight", cinder::GgmlType::Q4_0, {64, 48});
	}
	/* blk.3: FullAttention (gated Q) + MoE */
	b.add_tensor("blk.3.attn_q.weight", cinder::GgmlType::Q8_0, {64, 128});
	b.add_tensor("blk.3.attn_q_norm.weight", cinder::GgmlType::F32, {16});
	b.add_tensor("blk.3.ffn_gate_exps.weight", cinder::GgmlType::Q4_0, {64, 32, 8});
	b.add_tensor("blk.3.ffn_gate_shexp.weight", cinder::GgmlType::Q4_0, {64, 48});

	/* blk.4: MTP nextn layer */
	b.add_tensor("blk.4.nextn.eh_proj.weight", cinder::GgmlType::Q8_0, {128, 64});
	b.add_tensor("blk.4.nextn.enorm.weight", cinder::GgmlType::F32, {64});
	b.add_tensor("blk.4.nextn.hnorm.weight", cinder::GgmlType::F32, {64});

	TempFile tf;
	CHECK(tf.write_all(b.build()));

	cinder::GgufFile gguf;
	std::string err;
	CHECK_EQ(gguf.open(tf.path, &err), 0);

	cinder::ModelConfig cfg;
	CHECK_EQ(gguf.parse_model_config(cfg, &err), 0);
	CHECK_EQ(static_cast<uint32_t>(cfg.arch), static_cast<uint32_t>(cinder::ArchKind::Qwen35Moe));
	CHECK_EQ(cfg.n_layers, 4u);
	CHECK_EQ(cfg.n_mtp_layers, 1u);
	CHECK(cfg.has_mtp());
	CHECK_EQ(cfg.mtp_layer_idx(), 4u);
	CHECK(cfg.is_moe());
	CHECK_EQ(cfg.n_experts, 8u);
	CHECK_EQ(cfg.n_experts_used, 2u);
	CHECK_EQ(cfg.d_ff_expert, 32u);
	CHECK_EQ(cfg.d_ff_shared, 48u);
	CHECK_EQ(cfg.d_ff, 48u);
	CHECK(cfg.has_shared_expert);
	CHECK(!cfg.expert_weights_norm);
	CHECK(std::fabs(cfg.expert_weights_scale - 0.5f) < 1e-6f);
	CHECK(cfg.rope_neox);
	CHECK(!cfg.ssm_gate_sigmoid);
	CHECK(cfg.has_attn_output_gate);
	CHECK(cfg.has_qk_norm);
	CHECK(!cfg.has_mhc());
	CHECK_EQ(cfg.hc_mult, 1u);
	CHECK_EQ(static_cast<uint32_t>(cfg.layer_kind(0)),
		 static_cast<uint32_t>(cinder::LayerKind::LinearAttention));
	CHECK_EQ(static_cast<uint32_t>(cfg.layer_kind(2)),
		 static_cast<uint32_t>(cinder::LayerKind::LinearAttention));
	CHECK_EQ(static_cast<uint32_t>(cfg.layer_kind(3)),
		 static_cast<uint32_t>(cinder::LayerKind::FullAttention));

	/* Convention B: block_count=4 already excludes MTP (blk.4.nextn.eh_proj.weight),
	 * and omit expert_feed_forward_length / expert_shared_feed_forward_length to test tensor fallbacks. */
	GgufBuilder b2(3, 32);
	b2.add_string("general.architecture", "qwen35moe");
	b2.add_u32("qwen35moe.block_count", 4);
	b2.add_u32("qwen35moe.nextn_predict_layers", 1);
	b2.add_u32("qwen35moe.embedding_length", 64);
	b2.add_u32("qwen35moe.expert_count", 8);
	b2.add_u32("qwen35moe.expert_used_count", 2);
	b2.add_u32("qwen35moe.attention.head_count", 4);
	b2.add_u32("qwen35moe.attention.head_count_kv", 2);
	b2.add_u32("qwen35moe.attention.key_length", 16);
	b2.add_u32("qwen35moe.ssm.group_count", 2);
	b2.add_tensor("token_embd.weight", cinder::GgmlType::F16, {64, 32});
	b2.add_tensor("blk.0.attn_qkv.weight", cinder::GgmlType::F16, {64, 128});
	b2.add_tensor("blk.0.ssm_conv1d.weight", cinder::GgmlType::F32, {4, 128});
	b2.add_tensor("blk.0.ssm_a", cinder::GgmlType::F32, {4});
	b2.add_tensor("blk.0.ssm_out.weight", cinder::GgmlType::F16, {64, 64});
	b2.add_tensor("blk.0.ffn_gate_exps.weight", cinder::GgmlType::Q4_0, {64, 32, 8});
	b2.add_tensor("blk.0.ffn_gate_shexp.weight", cinder::GgmlType::Q4_0, {64, 48});
	b2.add_tensor("blk.3.attn_q.weight", cinder::GgmlType::F16, {64, 64});
	b2.add_tensor("blk.4.nextn.eh_proj.weight", cinder::GgmlType::F16, {128, 64});

	TempFile tf2;
	CHECK(tf2.write_all(b2.build()));
	cinder::GgufFile gguf2;
	CHECK_EQ(gguf2.open(tf2.path, &err), 0);
	cinder::ModelConfig cfg2;
	CHECK_EQ(gguf2.parse_model_config(cfg2, &err), 0);
	CHECK_EQ(cfg2.n_layers, 4u);
	CHECK_EQ(cfg2.n_mtp_layers, 1u);
	CHECK_EQ(cfg2.d_ff_expert, 32u);
	CHECK_EQ(cfg2.d_ff_shared, 48u);
	CHECK(cfg2.has_shared_expert);
	CHECK(cfg2.expert_weights_norm);
	CHECK(std::fabs(cfg2.expert_weights_scale - 1.0f) < 1e-6f);
}

void test_qwen4exp_multishard_config()
{
	TempDir td;
	CHECK(!td.dir.empty());

	const std::string s1 = "Qwen3.8-Flash-Next-00001-of-00003.gguf";
	const std::string s2 = "Qwen3.8-Flash-Next-00002-of-00003.gguf";
	const std::string s3 = "Qwen3.8-Flash-Next-00003-of-00003.gguf";

	/* Shard 1: metadata only (0 tensors) */
	GgufBuilder b1(3, 32);
	b1.add_u16("split.no", 0);
	b1.add_u16("split.count", 3);
	b1.add_u32("split.tensors.count", 15);
	b1.add_string("general.architecture", "qwen4exp");
	b1.add_u32("qwen4exp.block_count", 4);
	b1.add_u32("qwen4exp.embedding_length", 64);
	b1.add_u32("qwen4exp.attention.head_count", 4);
	b1.add_u32("qwen4exp.attention.head_count_kv", 2);
	b1.add_u32("qwen4exp.attention.key_length", 16);
	b1.add_u32("qwen4exp.rope.dimension_count", 8);
	b1.add_bool_array("qwen4exp.attention.recurrent_layers", {true, true, true, false});
	b1.add_u32("qwen4exp.ssm.conv_kernel", 4);
	b1.add_u32("qwen4exp.ssm.state_size", 16);
	b1.add_u32("qwen4exp.ssm.group_count", 2);
	b1.add_u32("qwen4exp.ssm.time_step_rank", 4);
	b1.add_u32("qwen4exp.ssm.inner_size", 64);

	/* MoE */
	b1.add_u32("qwen4exp.expert_count", 8);
	b1.add_u32("qwen4exp.expert_used_count", 2);
	b1.add_u32("qwen4exp.expert_feed_forward_length", 32);
	b1.add_u32("qwen4exp.expert_shared_feed_forward_length", 48);

	/* mHC */
	b1.add_u32("qwen4exp.hyper_connection.count", 4);
	b1.add_u32("qwen4exp.hyper_connection.low_rank", 64);

	/* QSA */
	b1.add_u32("qwen4exp.attention.indexer.head_count", 4);
	b1.add_u32("qwen4exp.attention.indexer.key_length", 16);
	b1.add_u32("qwen4exp.attention.indexer.top_k", 128);
	b1.add_i32_array("qwen4exp.attention.compress_ratios", {0, 0, 0, 16});

	/* PLE (with u64 multipliers, offsets, and vocab sizes) */
	b1.add_u32_array("qwen4exp.ple.layers", {1u});
	b1.add_u32("qwen4exp.ple.ngram_size", 3);
	b1.add_u32("qwen4exp.ple.heads_per_ngram", 4);
	b1.add_u32("qwen4exp.embedding_length_per_layer_input", 32);
	b1.add_u32("qwen4exp.ple.conv_kernel", 4);
	b1.add_u32("qwen4exp.ple.eos_token_id", 151645);
	b1.add_u64_array("qwen4exp.ple.layer_multipliers",
			 {0x9E3779B97F4A7C15ull, 0xBF58476D1CE4E5B9ull});
	b1.add_u64_array("qwen4exp.ple.head_offsets",
			 {0ull, 1024ull, 2048ull, 3072ull, 4096ull, 5120ull, 6144ull, 7168ull});
	b1.add_u64_array("qwen4exp.ple.head_vocab_sizes",
			 {1024ull, 1024ull, 1024ull, 1024ull, 1024ull, 1024ull, 1024ull, 1024ull});

	/* Shard 2: embeddings + PLE IQ4_NL table + GDN layers 0..1 (with fused attn_qkvz) */
	GgufBuilder b2(3, 32);
	b2.add_u16("split.no", 1);
	b2.add_u16("split.count", 3);
	b2.add_tensor("token_embd.weight", cinder::GgmlType::Q8_0, {64, 128}, 0x51);
	b2.add_tensor("per_layer_token_embd.weight", cinder::GgmlType::IQ4_NL, {32, 8192}, 0x52);
	b2.add_tensor("blk.0.attn_qkvz.weight", cinder::GgmlType::Q4_0, {64, 192}, 0x53);
	b2.add_tensor("blk.0.ssm_conv1d.weight", cinder::GgmlType::F32, {4, 128}, 0x54);
	b2.add_tensor("blk.0.ssm_a", cinder::GgmlType::F32, {4}, 0x55);
	b2.add_tensor("blk.0.ssm_out.weight", cinder::GgmlType::Q5_0, {64, 64}, 0x56);
	b2.add_tensor("blk.0.ffn_gate_exps.weight", cinder::GgmlType::Q4_0, {64, 32, 8}, 0x57);
	b2.add_tensor("blk.0.ffn_gate_shexp.weight", cinder::GgmlType::Q5_1, {64, 48}, 0x58);

	/* Shard 3: QSA FullAttention layer 3 + mHC output head (NO output_norm.weight!) */
	GgufBuilder b3(3, 32);
	b3.add_u16("split.no", 2);
	b3.add_u16("split.count", 3);
	b3.add_tensor("blk.1.ssm_conv1d.weight", cinder::GgmlType::F32, {4, 128}, 0x61);
	b3.add_tensor("blk.2.ssm_conv1d.weight", cinder::GgmlType::F32, {4, 128}, 0x62);
	b3.add_tensor("blk.3.attn_q.weight", cinder::GgmlType::Q8_0, {64, 128}, 0x63);
	b3.add_tensor("output_hc_norm.weight", cinder::GgmlType::F32, {64, 4}, 0x64);
	b3.add_tensor("output_hc_down.weight", cinder::GgmlType::F32, {256, 64}, 0x65);
	b3.add_tensor("output_hc_up.weight", cinder::GgmlType::F32, {64, 256}, 0x66);
	b3.add_tensor("output.weight", cinder::GgmlType::Q8_0, {64, 128}, 0x67);

	CHECK(td.write_file(s1, b1.build()));
	CHECK(td.write_file(s2, b2.build()));
	CHECK(td.write_file(s3, b3.build()));

	cinder::GgufFile gguf;
	std::string err;
	CHECK_EQ(gguf.open(td.path_for(s1), &err), 0);
	CHECK(gguf.is_multi_shard());
	CHECK_EQ(gguf.shard_count(), 3u);
	CHECK_EQ(gguf.tensor_count(), 15u);
	CHECK(gguf.find_tensor("output_norm.weight") == nullptr);

	const cinder::TensorView *ple_tbl = gguf.find_tensor("per_layer_token_embd.weight");
	CHECK(ple_tbl != nullptr);
	CHECK_EQ(static_cast<uint32_t>(ple_tbl->type),
		 static_cast<uint32_t>(cinder::GgmlType::IQ4_NL));
	CHECK_EQ(ple_tbl->nbytes, static_cast<size_t>(18u * 8192u));

	cinder::ModelConfig cfg;
	CHECK_EQ(gguf.parse_model_config(cfg, &err), 0);
	CHECK_EQ(static_cast<uint32_t>(cfg.arch), static_cast<uint32_t>(cinder::ArchKind::Qwen4Exp));
	CHECK_EQ(cfg.n_layers, 4u);
	CHECK_EQ(cfg.vocab_size, 128u);
	CHECK(cfg.rope_neox);
	CHECK(cfg.ssm_gate_sigmoid);
	CHECK(cfg.has_attn_output_gate);
	CHECK(cfg.is_moe());
	CHECK(cfg.has_shared_expert);

	/* mHC */
	CHECK(cfg.has_mhc());
	CHECK_EQ(cfg.hc_mult, 4u);
	CHECK_EQ(cfg.hc_low_rank, 64u);
	CHECK_EQ(cfg.residual_dim(), 256u);

	/* QSA */
	CHECK_EQ(cfg.indexer_n_heads, 4u);
	CHECK_EQ(cfg.indexer_head_dim, 16u);
	CHECK_EQ(cfg.indexer_top_k, 128u);
	CHECK_EQ(cfg.indexer_kpool, 16u);
	CHECK_EQ(cfg.qsa_compress_ratio(0), 0u);
	CHECK_EQ(cfg.qsa_compress_ratio(3), 16u);

	/* PLE */
	CHECK(cfg.has_ple());
	CHECK(!cfg.is_ple_layer(0));
	CHECK(cfg.is_ple_layer(1));
	CHECK(!cfg.is_ple_layer(3));
	CHECK_EQ(cfg.ple_ngram_size, 3u);
	CHECK_EQ(cfg.ple_heads_per_ngram, 4u);
	CHECK_EQ(cfg.ple_n_heads, 8u);
	CHECK_EQ(cfg.ple_head_dim, 32u);
	CHECK_EQ(cfg.ple_conv_kernel, 4u);
	CHECK_EQ(cfg.ple_eos_token_id, 151645);
	CHECK_EQ(cfg.ple_image_token_id, 151645);
	CHECK_EQ(cfg.ple_layer_multipliers.size(), 2u);
	CHECK_EQ(cfg.ple_layer_multipliers[0], 0x9E3779B97F4A7C15ull);
	CHECK_EQ(cfg.ple_layer_multipliers[1], 0xBF58476D1CE4E5B9ull);
	CHECK_EQ(cfg.ple_head_offsets.size(), 8u);
	CHECK_EQ(cfg.ple_head_offsets[7], 7168u);
	CHECK_EQ(cfg.ple_head_vocab_sizes.size(), 8u);
	CHECK_EQ(cfg.ple_head_vocab_sizes[0], 1024u);

	/* Layer kinds from recurrent_layers bool array */
	CHECK_EQ(static_cast<uint32_t>(cfg.layer_kind(0)),
		 static_cast<uint32_t>(cinder::LayerKind::LinearAttention));
	CHECK_EQ(static_cast<uint32_t>(cfg.layer_kind(1)),
		 static_cast<uint32_t>(cinder::LayerKind::LinearAttention));
	CHECK_EQ(static_cast<uint32_t>(cfg.layer_kind(2)),
		 static_cast<uint32_t>(cinder::LayerKind::LinearAttention));
	CHECK_EQ(static_cast<uint32_t>(cfg.layer_kind(3)),
		 static_cast<uint32_t>(cinder::LayerKind::FullAttention));
}

void test_multi_shard_mixed_alignment()
{
	/* Case 1: Decreasing alignment (shard 1 = 64, shard 2 = 32) with offset 32 in shard 2. */
	{
		TempDir td;
		const std::string s1 = "mix-00001-of-00002.gguf";
		const std::string s2 = "mix-00002-of-00002.gguf";

		GgufBuilder b1(3, 64);
		b1.add_u32("general.alignment", 64);
		b1.add_string("general.architecture", "qwen3");
		b1.add_u16("split.no", 0);
		b1.add_u16("split.count", 2);
		b1.add_tensor("t0", cinder::GgmlType::F32, {8}, 0x11);

		GgufBuilder b2(3, 32);
		b2.add_u32("general.alignment", 32);
		b2.add_u16("split.no", 1);
		b2.add_u16("split.count", 2);
		b2.add_tensor("t1", cinder::GgmlType::F32, {8}, 0x22); /* rel offset 0 */
		b2.add_tensor("t2", cinder::GgmlType::F32, {8}, 0x33); /* rel offset 32 (not 64-aligned!) */

		CHECK(td.write_file(s1, b1.build()));
		CHECK(td.write_file(s2, b2.build()));

		cinder::GgufFile gguf;
		std::string err;
		CHECK_EQ(gguf.open(td.path_for(s1), &err), 0);
		CHECK_EQ(gguf.tensor_count(), 3u);
		const cinder::TensorView *t2 = gguf.find_tensor("t2");
		CHECK(t2 != nullptr);
		CHECK_EQ(t2->nbytes, 32u);
		CHECK_EQ(static_cast<const uint8_t *>(t2->data)[0], static_cast<uint8_t>(0x33u ^ 0x11u));
	}

	/* Case 2: Increasing alignment (shard 1 = 32, shard 2 claims 64) with offset 32 -> rejected. */
	{
		TempDir td;
		const std::string s1 = "bad-00001-of-00002.gguf";
		const std::string s2 = "bad-00002-of-00002.gguf";

		GgufBuilder b1(3, 32);
		b1.add_u32("general.alignment", 32);
		b1.add_string("general.architecture", "qwen3");
		b1.add_u16("split.no", 0);
		b1.add_u16("split.count", 2);
		b1.add_tensor("t0", cinder::GgmlType::F32, {8}, 0x11);

		/* Builder lays out tensors at 32-byte stride, but KV declares alignment = 64. */
		GgufBuilder b2(3, 32);
		b2.add_u32("general.alignment", 64);
		b2.add_u16("split.no", 1);
		b2.add_u16("split.count", 2);
		b2.add_tensor("t1", cinder::GgmlType::F32, {8}, 0x22);
		b2.add_tensor("t2", cinder::GgmlType::F32, {8}, 0x33);

		CHECK(td.write_file(s1, b1.build()));
		CHECK(td.write_file(s2, b2.build()));

		cinder::GgufFile gguf;
		std::string err;
		CHECK(gguf.open(td.path_for(s1), &err) != 0);
	}
}

void test_stage2b2_dequant_known_vectors()
{
	std::vector<float> out(32, 0.0f);

	/* 1. Q4_0: d = 1.0 (0x3C00), qs[j] packs lo at j and hi at j+16, signed (q - 8) * d */
	{
		uint8_t blk[18]{};
		blk[0] = 0x00; blk[1] = 0x3C; /* fp16 1.0 */
		for (int j = 0; j < 16; j++) {
			uint8_t lo = static_cast<uint8_t>(j);          /* 0..15 -> -8..+7 */
			uint8_t hi = static_cast<uint8_t>(15 - j);     /* 15..0 -> +7..-8 */
			blk[2 + j] = static_cast<uint8_t>(lo | (hi << 4));
		}
		cinder::dequantize_row(cinder::GgmlType::Q4_0, blk, 32, out.data());
		for (int j = 0; j < 16; j++) {
			CHECK(std::fabs(out[j] - static_cast<float>(j - 8)) < 1e-6f);
			CHECK(std::fabs(out[j + 16] - static_cast<float>((15 - j) - 8)) < 1e-6f);
		}
	}

	/* 2. Q5_0: d = 2.0 (0x4000), qh sets bit4 for indices, signed (q - 16) * d */
	{
		uint8_t blk[22]{};
		blk[0] = 0x00; blk[1] = 0x40; /* fp16 2.0 */
		uint32_t qh = 0xAAAA5555u;
		std::memcpy(blk + 2, &qh, sizeof(qh));
		for (int j = 0; j < 16; j++) {
			uint8_t lo = static_cast<uint8_t>((j * 3) & 0x0Fu);
			uint8_t hi = static_cast<uint8_t>((j * 5 + 1) & 0x0Fu);
			blk[6 + j] = static_cast<uint8_t>(lo | (hi << 4));
		}
		cinder::dequantize_row(cinder::GgmlType::Q5_0, blk, 32, out.data());
		for (int j = 0; j < 16; j++) {
			int q0 = ((j * 3) & 0x0F) | (((qh >> j) & 1u) << 4);
			int q1 = ((j * 5 + 1) & 0x0F) | (((qh >> (j + 16)) & 1u) << 4);
			CHECK(std::fabs(out[j] - static_cast<float>(q0 - 16) * 2.0f) < 1e-6f);
			CHECK(std::fabs(out[j + 16] - static_cast<float>(q1 - 16) * 2.0f) < 1e-6f);
		}
	}

	/* 3. Q5_1: d = 0.5 (0x3800), m = -1.0 (0xBC00), unsigned q * d + m */
	{
		uint8_t blk[24]{};
		blk[0] = 0x00; blk[1] = 0x38; /* fp16 0.5 */
		blk[2] = 0x00; blk[3] = 0xBC; /* fp16 -1.0 */
		uint32_t qh = 0xF0F00F0Fu;
		std::memcpy(blk + 4, &qh, sizeof(qh));
		for (int j = 0; j < 16; j++) {
			uint8_t lo = static_cast<uint8_t>(j);
			uint8_t hi = static_cast<uint8_t>(15 - j);
			blk[8 + j] = static_cast<uint8_t>(lo | (hi << 4));
		}
		cinder::dequantize_row(cinder::GgmlType::Q5_1, blk, 32, out.data());
		for (int j = 0; j < 16; j++) {
			int q0 = j | (((qh >> j) & 1u) << 4);
			int q1 = (15 - j) | (((qh >> (j + 16)) & 1u) << 4);
			CHECK(std::fabs(out[j] - (static_cast<float>(q0) * 0.5f - 1.0f)) < 1e-6f);
			CHECK(std::fabs(out[j + 16] - (static_cast<float>(q1) * 0.5f - 1.0f)) < 1e-6f);
		}
	}

	/* 4. IQ4_NL: d = 1.0 (0x3C00), exact kvalues_iq4nl[16] lookup */
	{
		static constexpr int8_t kExpected[16] = {
			-127, -104, -83, -65, -49, -35, -22, -10,
			   1,   13,  25,  38,  53,  69,  89, 113
		};
		uint8_t blk[18]{};
		blk[0] = 0x00; blk[1] = 0x3C; /* fp16 1.0 */
		for (int j = 0; j < 16; j++) {
			uint8_t lo = static_cast<uint8_t>(j);
			uint8_t hi = static_cast<uint8_t>(15 - j);
			blk[2 + j] = static_cast<uint8_t>(lo | (hi << 4));
		}
		cinder::dequantize_row(cinder::GgmlType::IQ4_NL, blk, 32, out.data());
		for (int j = 0; j < 16; j++) {
			CHECK(std::fabs(out[j] - static_cast<float>(kExpected[j])) < 1e-6f);
			CHECK(std::fabs(out[j + 16] - static_cast<float>(kExpected[15 - j])) < 1e-6f);
		}
	}
}

void test_metadata_overflow_bounds()
{
	auto make_base = [](const std::string &arch, uint32_t hc_mult = 4u) {
		GgufBuilder b(3, 32);
		b.add_string("general.architecture", arch);
		b.add_u32(arch + ".block_count", 2);
		b.add_u32(arch + ".embedding_length", 64);
		b.add_u32(arch + ".feed_forward_length", 128);
		b.add_u32(arch + ".attention.head_count", 4);
		b.add_u32(arch + ".attention.head_count_kv", 2);
		b.add_u32(arch + ".attention.key_length", 16);
		b.add_u32(arch + ".context_length", 128);
		b.add_u32(arch + ".full_attention_interval", 1);
		if (arch == "qwen35moe" || arch == "qwen4exp") {
			b.add_u32(arch + ".expert_count", 8);
			b.add_u32(arch + ".expert_used_count", 2);
			b.add_u32(arch + ".expert_feed_forward_length", 32);
		}
		if (arch == "qwen4exp") {
			b.add_u32(arch + ".hyper_connection.count", hc_mult);
		}
		b.add_string_array("tokenizer.ggml.tokens", {"a", "b", "c", "d"});
		return b;
	};

	/* 0. Sanity: valid qwen4exp baseline parses cleanly (prevents false-positive failures below) */
	{
		auto b = make_base("qwen4exp", 4u);
		TempFile tf;
		CHECK(tf.write_all(b.build()));
		cinder::GgufFile g;
		std::string err;
		CHECK_EQ(g.open(tf.path, &err), 0);
		cinder::ModelConfig cfg;
		CHECK_EQ(g.parse_model_config(cfg, &err), 0);
	}

	/* 1. Overflowing hc_mult (d_model * hc_mult wraps uint32_t and exceeds bound) */
	{
		auto b = make_base("qwen4exp", 0x04000001u);
		TempFile tf;
		CHECK(tf.write_all(b.build()));
		cinder::GgufFile g;
		std::string err;
		CHECK_EQ(g.open(tf.path, &err), 0);
		cinder::ModelConfig cfg;
		CHECK_EQ(g.parse_model_config(cfg, &err), -EINVAL);
		CHECK(err.find("hyper_connection.count") != std::string::npos);
	}

	/* 2. Excessive hc_mult (> 64) */
	{
		auto b = make_base("qwen4exp", 128u);
		TempFile tf;
		CHECK(tf.write_all(b.build()));
		cinder::GgufFile g;
		std::string err;
		CHECK_EQ(g.open(tf.path, &err), 0);
		cinder::ModelConfig cfg;
		CHECK_EQ(g.parse_model_config(cfg, &err), -EINVAL);
		CHECK(err.find("hyper_connection.count") != std::string::npos);
	}

	/* 3. Excessive nextn_predict_layers (> 64) */
	{
		auto b = make_base("qwen35moe");
		b.add_u32("qwen35moe.nextn_predict_layers", 100u);
		TempFile tf;
		CHECK(tf.write_all(b.build()));
		cinder::GgufFile g;
		std::string err;
		CHECK_EQ(g.open(tf.path, &err), 0);
		cinder::ModelConfig cfg;
		CHECK_EQ(g.parse_model_config(cfg, &err), -EINVAL);
		CHECK(err.find("nextn_predict_layers") != std::string::npos);
	}

	/* 4. Excessive ple.ngram_size (> 64) */
	{
		auto b = make_base("qwen4exp", 4u);
		b.add_u32_array("qwen4exp.ple.layers", {0u});
		b.add_u32("qwen4exp.ple.ngram_size", 100u);
		b.add_u32("qwen4exp.ple.heads_per_ngram", 2u);
		b.add_u32("qwen4exp.embedding_length_per_layer_input", 16u);
		TempFile tf;
		CHECK(tf.write_all(b.build()));
		cinder::GgufFile g;
		std::string err;
		CHECK_EQ(g.open(tf.path, &err), 0);
		cinder::ModelConfig cfg;
		CHECK_EQ(g.parse_model_config(cfg, &err), -EINVAL);
		CHECK(err.find("PLE ngram_size") != std::string::npos);
	}
}

/* ------------------------------------------------------------------------- */
/* NVFP4 (upstream ggml type 40)                                              */
/* ------------------------------------------------------------------------- */

/* Reference E2M1 table (values doubled) from upstream ggml; the UE4M3 scale
 * already carries the compensating 0.5 factor. */
const int kNvfp4Table[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

/* Fill one 36-byte block: scales[4] then 32 nibble bytes where the byte at
 * qs[s*8+j] packs element (s*16+j) in the low nibble and (s*16+j+8) in the
 * high nibble. */
void fill_nvfp4_block(uint8_t *blk, const uint8_t scales[4], uint32_t salt)
{
	std::memcpy(blk, scales, 4);
	for (int i = 0; i < 32; i++) {
		const uint8_t lo = static_cast<uint8_t>((i * 3 + salt) & 0x0Fu);
		const uint8_t hi = static_cast<uint8_t>((15 - i + salt * 5) & 0x0Fu);
		blk[4 + i] = static_cast<uint8_t>(lo | (hi << 4));
	}
}

void expect_nvfp4_block(const uint8_t *blk, const float scale_vals[4], const float *out, bool &ok)
{
	for (int s = 0; s < 4; s++) {
		for (int j = 0; j < 8; j++) {
			const uint8_t q = blk[4 + s * 8 + j];
			const float lo = static_cast<float>(kNvfp4Table[q & 0x0F]) * scale_vals[s];
			const float hi = static_cast<float>(kNvfp4Table[q >> 4]) * scale_vals[s];
			/* All products are exactly representable: compare bit-exact. */
			if (out[s * 16 + j] != lo || out[s * 16 + j + 8] != hi)
				ok = false;
		}
	}
}

void test_nvfp4_type_contract()
{
	CHECK_EQ(static_cast<uint32_t>(cinder::GgmlType::NVFP4), 40u);
	CHECK_EQ(cinder::ggml_block_size(cinder::GgmlType::NVFP4), 64u);
	CHECK_EQ(cinder::ggml_type_size(cinder::GgmlType::NVFP4), static_cast<size_t>(36));
	CHECK(cinder::ggml_type_supported(cinder::GgmlType::NVFP4));
	CHECK_EQ(cinder::ggml_row_nbytes(cinder::GgmlType::NVFP4, 128), static_cast<size_t>(72));
	CHECK_EQ(cinder::ggml_row_nbytes(cinder::GgmlType::NVFP4, 64), static_cast<size_t>(36));
	CHECK_EQ(cinder::ggml_row_nbytes(cinder::GgmlType::NVFP4, 100), static_cast<size_t>(0));
}

void test_nvfp4_ue4m3_scale_decode()
{
	/* 0x00 and the NaN encoding 0x7F decode to 0. */
	CHECK_EQ(cinder::ue4m3_to_f32(0x00), 0.0f);
	CHECK_EQ(cinder::ue4m3_to_f32(0x7F), 0.0f);
	/* exp=7, man=0 -> raw 1.0, halved. */
	CHECK_EQ(cinder::ue4m3_to_f32(0x38), 0.5f);
	/* Subnormal exp=0: raw = man * 2^-9, halved. */
	CHECK_EQ(cinder::ue4m3_to_f32(0x01), 0.0009765625f);  /* 2^-10 */
	CHECK_EQ(cinder::ue4m3_to_f32(0x07), 7.0f / 1024.0f);
	/* exp=8, man=4 -> raw 1.5 * 2 = 3.0, halved. */
	CHECK_EQ(cinder::ue4m3_to_f32(0x44), 1.5f);
	/* Largest finite: exp=15, man=6 -> raw 1.75 * 256 = 448, halved. */
	CHECK_EQ(cinder::ue4m3_to_f32(0x7E), 224.0f);
	/* Smallest normal: exp=1, man=0 -> raw 2^-6, halved. */
	CHECK_EQ(cinder::ue4m3_to_f32(0x08), 0.0078125f);
	CHECK_EQ(cinder::ue4m3_to_f32(0x0F), 1.875f / 128.0f);
}

void test_nvfp4_dequant_exact_values()
{
	/* Two blocks covering normal, subnormal, zero and NaN scales. */
	const uint8_t scales0[4] = {0x38, 0x01, 0x00, 0x7F};
	const float   sv0[4]     = {0.5f, 0.0009765625f, 0.0f, 0.0f};
	const uint8_t scales1[4] = {0x44, 0x7E, 0x0F, 0x08};
	const float   sv1[4]     = {1.5f, 224.0f, 1.875f / 128.0f, 0.0078125f};

	uint8_t row[72];
	fill_nvfp4_block(row, scales0, 0u);
	fill_nvfp4_block(row + 36, scales1, 3u);

	std::vector<float> out(128, -777.0f);
	cinder::dequantize_row(cinder::GgmlType::NVFP4, row, 128, out.data());

	bool ok = true;
	expect_nvfp4_block(row, sv0, out.data(), ok);
	expect_nvfp4_block(row + 36, sv1, out.data() + 64, ok);
	CHECK(ok);

	/* Hand-computed spot checks, block 0 (salt 0). Byte i packs
	 * lo = (3i & 15), hi = (15 - i) & 15; sub-block 0 scale is 0.5. */
	CHECK_EQ(out[0], 0.0f);                  /* lo 0 -> 0 */
	CHECK_EQ(out[8], -6.0f);                 /* hi 15 -> -12 * 0.5 */
	CHECK_EQ(out[1], 1.5f);                  /* lo 3 -> 3 * 0.5 */
	CHECK_EQ(out[9], -4.0f);                 /* hi 14 -> -8 * 0.5 */
	CHECK_EQ(out[2], 4.0f);                  /* lo 6 -> 8 * 0.5 */
	CHECK_EQ(out[10], -3.0f);                /* hi 13 -> -6 * 0.5 */
	CHECK_EQ(out[3], -0.5f);                 /* lo 9 -> -1 * 0.5 */
	CHECK_EQ(out[11], -2.0f);                /* hi 12 -> -4 * 0.5 */
	/* Sub-block 1 uses the subnormal scale 2^-10. Byte 8: lo 8 -> 0, hi 7 -> 12. */
	CHECK_EQ(out[16], 0.0f);
	CHECK_EQ(out[24], 12.0f * 0.0009765625f);
	/* Byte 9: lo 11 -> -3, hi 6 -> 8. */
	CHECK_EQ(out[17], -3.0f * 0.0009765625f);
	CHECK_EQ(out[25], 8.0f * 0.0009765625f);
	/* Zero and NaN scales zero the whole sub-block regardless of nibbles. */
	for (int i = 32; i < 64; i++)
		CHECK_EQ(out[i], 0.0f);
}

void test_nvfp4_quant_format_matrix()
{
	const uint8_t scales_a[4] = {0x38, 0x44, 0x01, 0x08};
	const uint8_t scales_b[4] = {0x7E, 0x00, 0x0F, 0x38};
	const float   sv_a[4]     = {0.5f, 1.5f, 0.0009765625f, 0.0078125f};
	const float   sv_b[4]     = {224.0f, 0.0f, 1.875f / 128.0f, 0.5f};

	/* 2 rows x 128 columns, row stride 72 bytes. */
	std::vector<uint8_t> data(144);
	fill_nvfp4_block(data.data(), scales_a, 1u);
	fill_nvfp4_block(data.data() + 36, scales_b, 2u);
	fill_nvfp4_block(data.data() + 72, scales_b, 4u);
	fill_nvfp4_block(data.data() + 108, scales_a, 6u);

	cinder::TensorView tv{};
	tv.name   = "w";
	tv.format = cinder::WeightFormat::GgmlBlock;
	tv.type   = cinder::GgmlType::NVFP4;
	tv.ndims  = 2;
	tv.dims[0] = 128;
	tv.dims[1] = 2;
	tv.data   = data.data();
	tv.nbytes = data.size();
	CHECK_EQ(cinder::validate_weight_matrix(&tv, 128, 2), 0);
	CHECK(cinder::validate_weight_matrix(&tv, 127, 2) != 0);
	cinder::TensorView short_tv = tv;
	short_tv.nbytes = 143;
	CHECK(cinder::validate_weight_matrix(&short_tv, 128, 2) != 0);

	cinder::WeightBundle wb{};
	wb.format    = cinder::WeightFormat::GgmlBlock;
	wb.ggml_type = cinder::GgmlType::NVFP4;
	wb.n_planes  = 1;
	wb.planes[0].data      = data.data();
	wb.planes[0].nbytes    = data.size();
	wb.planes[0].row_bytes = 72;

	std::vector<float> x(128);
	for (int i = 0; i < 128; i++)
		x[i] = static_cast<float>((i % 7) - 3) * 0.25f;

	for (uint64_t r = 0; r < 2; r++) {
		std::vector<float> ref(128), got(128, -1.0f);
		cinder::dequantize_row(cinder::GgmlType::NVFP4, data.data() + r * 72, 128, ref.data());
		cinder::dequant_weight_row(wb, r, 128, got.data());
		for (int i = 0; i < 128; i++)
			CHECK_EQ(got[i], ref[i]);

		/* Row 0 is (a, b) and row 1 is (b, a) in terms of scale sets. */
		bool ok = true;
		const uint8_t *b0 = data.data() + r * 72;
		expect_nvfp4_block(b0, r == 0 ? sv_a : sv_b, got.data(), ok);
		expect_nvfp4_block(b0 + 36, r == 0 ? sv_b : sv_a, got.data() + 64, ok);
		CHECK(ok);

		double expect = 0.0;
		for (int i = 0; i < 128; i++)
			expect += static_cast<double>(x[i]) * static_cast<double>(ref[i]);
		const float dot = cinder::dot_weight_row(wb, r, x.data(), 128);
		CHECK(std::fabs(static_cast<double>(dot) - expect) <= 1e-3 * (1.0 + std::fabs(expect)));
	}

	/* Out-of-range row and misaligned width yield zeros, not stray reads. */
	std::vector<float> z(128, 5.0f);
	cinder::dequant_weight_row(wb, 2, 128, z.data());
	for (float v : z)
		CHECK_EQ(v, 0.0f);
	CHECK_EQ(cinder::dot_weight_row(wb, 0, x.data(), 100), 0.0f);
}

void test_nvfp4_gguf_tensor_parse()
{
	GgufBuilder b(/*version=*/3, /*alignment=*/32);
	b.add_string("general.architecture", "llama");
	b.add_u32("llama.block_count", 1u);
	b.add_u32("llama.embedding_length", 64u);
	b.add_u32("llama.feed_forward_length", 3u);
	b.add_u32("llama.attention.head_count", 1u);
	b.add_u32("llama.vocab_size", 8u);
	b.add_tensor("blk.0.ffn_gate_exps.weight", cinder::GgmlType::NVFP4, {128, 4, 2}, 0x21);
	b.add_tensor("blk.0.ffn_up.weight", cinder::GgmlType::NVFP4, {64, 3}, 0x22);

	TempFile tf;
	CHECK(tf.write_all(b.build()));

	cinder::GgufFile gguf;
	std::string err;
	CHECK_EQ(gguf.open(tf.path, &err), 0);
	CHECK_EQ(gguf.tensor_count(), 2u);

	const cinder::TensorView *exps = gguf.find_tensor("blk.0.ffn_gate_exps.weight");
	CHECK(exps != nullptr);
	CHECK_EQ(static_cast<uint32_t>(exps->type), 40u);
	CHECK_EQ(exps->nbytes, static_cast<size_t>(72 * 4 * 2));
	CHECK_EQ(cinder::validate_weight_expert(exps, 128, 4, 2), 0);

	const cinder::TensorView *up = gguf.find_tensor("blk.0.ffn_up.weight");
	CHECK(up != nullptr);
	CHECK_EQ(static_cast<uint32_t>(up->type), 40u);
	CHECK_EQ(up->nbytes, static_cast<size_t>(36 * 3));

	/* General GGUF NVFP4 (without unhandled companions) is now accepted on all architectures. */
	cinder::ModelConfig cfg;
	CHECK_EQ(gguf.parse_model_config(cfg, &err), 0);
}

/* ------------------------------------------------------------------------- */
/* K-/I-quants: Q2_K (10), Q3_K (11), IQ3_XXS (18), IQ3_S (21), IQ4_XS (23)     */
/*                                                                           */
/* The golden blocks were produced with upstream ggml's reference            */
/* dequantizers; every other check compares against element-wise formulas    */
/* written from the upstream block layouts (independent of the engine code). */
/* ------------------------------------------------------------------------- */

constexpr size_t   kKIqNoOffset   = SIZE_MAX;
constexpr uint32_t kKIqBlockElems = 256u;

struct KIqType {
	cinder::GgmlType type;
	const char      *name;
	uint32_t         id;          /* upstream ggml_type value */
	size_t           block_bytes; /* bytes per 256-element super-block */
	size_t           d_off;       /* fp16 super-block scale */
	size_t           dmin_off;    /* fp16 super-block min scale (Q2_K only) */
};

const KIqType kKIqTypes[] = {
	{cinder::GgmlType::Q2_K,    "Q2_K",    10u,  84u,  80u, 82u},
	{cinder::GgmlType::Q3_K,    "Q3_K",    11u, 110u, 108u, kKIqNoOffset},
	{cinder::GgmlType::IQ3_XXS, "IQ3_XXS", 18u,  98u,   0u, kKIqNoOffset},
	{cinder::GgmlType::IQ3_S,   "IQ3_S",   21u, 110u,   0u, kKIqNoOffset},
	{cinder::GgmlType::IQ4_XS,  "IQ4_XS",  23u, 136u,   0u, kKIqNoOffset},
};

const int kKIqIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

uint64_t kiq_fnv1a64(const uint8_t *p, size_t n)
{
	uint64_t h = 0xcbf29ce484222325ull;
	for (size_t i = 0; i < n; i++) {
		h ^= p[i];
		h *= 0x100000001b3ull;
	}
	return h;
}

/* xorshift64*: deterministic across platforms (unlike std distributions). */
class KIqRng {
public:
	explicit KIqRng(uint64_t seed) : s_(seed | 1u) {}
	uint32_t next()
	{
		s_ ^= s_ >> 12;
		s_ ^= s_ << 25;
		s_ ^= s_ >> 27;
		return static_cast<uint32_t>((s_ * 0x2545F4914F6CDD1Dull) >> 32);
	}
	uint8_t byte() { return static_cast<uint8_t>(next() >> 24); }
	/* Uniform in [-1, 1) with 24-bit resolution. */
	float sym() { return static_cast<float>(next() >> 8) * (1.0f / 8388608.0f) - 1.0f; }

private:
	uint64_t s_;
};

/* Every bit pattern is a valid K-/I-quant block, so payloads are random bytes
 * with the fp16 scale fields replaced by finite values of mixed sign. */
void kiq_random_block(KIqRng &rng, const KIqType &t, uint8_t *blk)
{
	static const float kScales[] = {0.0123f, -0.0123f, 0.5f, -0.75f, 3.25f, 1.0f / 64.0f,
					6.5e-5f, -2.5e-4f, 0.0f};
	constexpr uint32_t kN = sizeof(kScales) / sizeof(kScales[0]);
	for (size_t i = 0; i < t.block_bytes; i++)
		blk[i] = rng.byte();
	cinder::write_u16_le(blk + t.d_off, cinder::f32_to_f16(kScales[rng.next() % kN]));
	if (t.dmin_off != kKIqNoOffset)
		cinder::write_u16_le(blk + t.dmin_off, cinder::f32_to_f16(kScales[rng.next() % kN]));
}

uint32_t kiq_le16(const uint8_t *p)
{
	return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
}

uint32_t kiq_le32(const uint8_t *p)
{
	return kiq_le16(p) | (kiq_le16(p + 2) << 16);
}

float kiq_half(const uint8_t *p)
{
	return cinder::f16_to_f32(static_cast<uint16_t>(kiq_le16(p)));
}

/* ksigns_iq2xs[i]: seven sign bits plus an even-parity bit in bit 7. */
uint32_t kiq_sign_byte(uint32_t i)
{
	uint32_t parity = 0u;
	for (uint32_t v = i & 127u; v != 0u; v >>= 1)
		parity ^= v & 1u;
	return (i & 127u) | (parity << 7);
}

/*
 * Element-wise references. `e` is the element index inside one 256-element
 * block; the arithmetic order matches upstream's dequantize_row_* so results
 * agree bit-for-bit up to FMA contraction.
 */

/* scales[16] (low nibble: scale, high nibble: min) | qs[64] | d | dmin */
float kiq_ref_q2_k(const uint8_t *b, int e)
{
	const int half = e / 128, grp = (e % 128) / 32, hi = (e % 32) / 16, lane = e % 16;
	const uint8_t sc = b[e / 16];
	const int q = (b[16 + 32 * half + 16 * hi + lane] >> (2 * grp)) & 3;
	return kiq_half(b + 80) * static_cast<float>(sc & 15) * static_cast<float>(q) -
	       kiq_half(b + 82) * static_cast<float>(sc >> 4);
}

/* hmask[32] | qs[64] | scales[12] (16 x 6-bit) | d */
float kiq_ref_q3_k(const uint8_t *b, int e)
{
	const int half = e / 128, grp = (e % 128) / 32, hi = (e % 32) / 16, lane = e % 16;
	const int sidx = e / 16;
	const int g = sidx / 4, j = sidx % 4;
	const int low4 = (b[96 + 4 * (g % 2) + j] >> (4 * (g / 2))) & 15;
	const int high2 = (b[96 + 8 + j] >> (2 * g)) & 3;
	const int scale = low4 | (high2 << 4);
	const int q2 = (b[32 + 32 * half + 16 * hi + lane] >> (2 * grp)) & 3;
	const int hbit = (b[16 * hi + lane] >> (4 * half + grp)) & 1;
	return kiq_half(b + 108) * static_cast<float>(scale - 32) *
	       static_cast<float>(q2 - (hbit ? 0 : 4));
}

/* d | qs[64] (grid indices) | 8 x u32 {4 x 7-bit sign index, 4-bit scale} */
float kiq_ref_iq3_xxs(const uint8_t *b, int e, const uint32_t *grid)
{
	const int ib32 = e / 32, l = (e % 32) / 8, sub = (e % 8) / 4, j = e % 4;
	const uint32_t aux = kiq_le32(b + 2 + 64 + 4 * ib32);
	const float db = kiq_half(b) * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
	const uint32_t gv = grid[b[2 + 8 * ib32 + 2 * l + sub]];
	const bool neg = ((kiq_sign_byte((aux >> (7 * l)) & 127u) >> (4 * sub + j)) & 1u) != 0u;
	return db * static_cast<float>((gv >> (8 * j)) & 0xFFu) * (neg ? -1.0f : 1.0f);
}

/* d | qs[64] | qh[8] (9th grid-index bits) | signs[32] | scales[4] (8 x 4-bit) */
float kiq_ref_iq3_s(const uint8_t *b, int e, const uint32_t *grid)
{
	const int h = e / 32, l = (e % 32) / 8, sub = (e % 8) / 4, j = e % 4;
	const int idx = b[2 + 8 * h + 2 * l + sub] | (((b[66 + h] >> (2 * l + sub)) & 1) << 8);
	const int nib = (h % 2) ? (b[106 + h / 2] >> 4) : (b[106 + h / 2] & 15);
	const float db = kiq_half(b) * static_cast<float>(1 + 2 * nib);
	const bool neg = ((b[74 + e / 8] >> (e % 8)) & 1) != 0;
	return db * static_cast<float>((grid[idx] >> (8 * j)) & 0xFFu) * (neg ? -1.0f : 1.0f);
}

/* d | scales_h (u16) | scales_l[4] | qs[128] (4-bit LUT indices) */
float kiq_ref_iq4_xs(const uint8_t *b, int e)
{
	const int ib = e / 32, k = e % 32;
	const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 15) |
		       (static_cast<int>((kiq_le16(b + 2) >> (2 * ib)) & 3u) << 4);
	const uint8_t q = b[8 + 16 * ib + (k % 16)];
	const int nib = (k < 16) ? (q & 15) : (q >> 4);
	return kiq_half(b) * static_cast<float>(ls - 32) * static_cast<float>(kKIqIq4nl[nib]);
}

/*
 * The IQ3 codebooks are read back through the public dequantizer: a block
 * that selects entry i with unit scale and positive signs decodes to the four
 * bytes of grid[i]. test_kiq_codebooks_match_upstream pins their fingerprints
 * to upstream before the references below trust them.
 */
struct KIqGrids {
	uint32_t iq3xxs[256];
	uint32_t iq3s[512];
	bool     ok;
};

bool kiq_read_grid(const float *out, size_t entries, uint32_t *grid)
{
	for (size_t i = 0; i < entries; i++) {
		uint32_t v = 0u;
		for (int j = 0; j < 4; j++) {
			const float f = out[4 * i + static_cast<size_t>(j)];
			if (!(f >= 0.0f && f <= 255.0f) || f != std::floor(f))
				return false;
			v |= static_cast<uint32_t>(f) << (8 * j);
		}
		grid[i] = v;
	}
	return true;
}

const KIqGrids &kiq_grids()
{
	static const KIqGrids grids = [] {
		KIqGrids g{};
		/* IQ3_XXS: d = 4 and sub-block scale 0 give db = 1; sign index 0 is all-positive. */
		std::vector<uint8_t> row_xxs(4u * 98u, 0u);
		std::vector<float>   out_xxs(4u * 256u, 0.0f);
		for (size_t k = 0; k < 4u; k++) {
			uint8_t *blk = row_xxs.data() + k * 98u;
			blk[1] = 0x44; /* fp16 4.0 */
			for (size_t m = 0; m < 64u; m++)
				blk[2 + m] = static_cast<uint8_t>(64u * k + m);
		}
		cinder::dequantize_row(cinder::GgmlType::IQ3_XXS, row_xxs.data(), 1024, out_xxs.data());
		const bool ok_xxs = kiq_read_grid(out_xxs.data(), 256u, g.iq3xxs);

		/* IQ3_S: d = 1 and scale nibble 0 give db = 1; qh supplies bit 8 of the index. */
		std::vector<uint8_t> row_s(8u * 110u, 0u);
		std::vector<float>   out_s(8u * 256u, 0.0f);
		for (size_t k = 0; k < 8u; k++) {
			uint8_t *blk = row_s.data() + k * 110u;
			blk[1] = 0x3C; /* fp16 1.0 */
			for (size_t m = 0; m < 64u; m++)
				blk[2 + m] = static_cast<uint8_t>((64u * k + m) & 0xFFu);
			for (size_t m = 0; m < 8u; m++)
				blk[66 + m] = (k >= 4u) ? 0xFFu : 0x00u;
		}
		cinder::dequantize_row(cinder::GgmlType::IQ3_S, row_s.data(), 2048, out_s.data());
		const bool ok_s = kiq_read_grid(out_s.data(), 512u, g.iq3s);
		g.ok = ok_xxs && ok_s;
		return g;
	}();
	return grids;
}

float kiq_ref_elem(const KIqType &t, const uint8_t *blk, int e, const KIqGrids &g)
{
	switch (t.type) {
	case cinder::GgmlType::Q2_K:    return kiq_ref_q2_k(blk, e);
	case cinder::GgmlType::Q3_K:    return kiq_ref_q3_k(blk, e);
	case cinder::GgmlType::IQ3_XXS: return kiq_ref_iq3_xxs(blk, e, g.iq3xxs);
	case cinder::GgmlType::IQ3_S:   return kiq_ref_iq3_s(blk, e, g.iq3s);
	case cinder::GgmlType::IQ4_XS:  return kiq_ref_iq4_xs(blk, e);
	default:                        return 0.0f;
	}
}

void kiq_reference_row(const KIqType &t, const uint8_t *row, size_t n_blocks, std::vector<float> &out)
{
	const KIqGrids &g = kiq_grids();
	out.assign(n_blocks * kKIqBlockElems, 0.0f);
	for (size_t b = 0; b < n_blocks; b++)
		for (int e = 0; e < static_cast<int>(kKIqBlockElems); e++)
			out[b * kKIqBlockElems + static_cast<size_t>(e)] =
				kiq_ref_elem(t, row + b * t.block_bytes, e, g);
}

bool kiq_close(float got, float want)
{
	return std::isfinite(got) && std::fabs(got - want) <= 1e-6f * std::max(1.0f, std::fabs(want));
}

struct KIqGolden {
	cinder::GgmlType type;
	const char      *tag;
	float            scale;        /* expected value = scaled_expected[i] * scale (exact) */
	uint8_t          block[136];
	int16_t          scaled_expected[256];
};

/* Block bytes and expected outputs come from upstream ggml's dequantize_row_*.
 * Scale fields use exactly representable fp16 values, so every expected value
 * is exact and independent of FMA contraction. "random" blocks are arbitrary
 * bytes; "boundary" blocks pin extreme grid / sign indices, scale and min
 * nibbles, and high bits. */
const KIqGolden kKIqGolden[] = {
	{cinder::GgmlType::Q2_K, "random", 0.5f,
	 {
		0xB4, 0xC0, 0x23, 0x86, 0xCE, 0x6F, 0x49, 0x43, 0x5B, 0x60, 0x62, 0x5E, 0xF6, 0xDA, 0x68, 0xB5,
		0x90, 0xC4, 0x9C, 0x6F, 0x58, 0xDD, 0x83, 0xE1, 0xBB, 0x13, 0x57, 0x37, 0xD7, 0xEE, 0x19, 0x30,
		0x28, 0x02, 0xB7, 0x5D, 0x3D, 0x31, 0xD1, 0xED, 0x43, 0x02, 0xF4, 0xB5, 0xAB, 0xA8, 0x60, 0x1E,
		0x37, 0xBE, 0x3C, 0x23, 0x3D, 0xB2, 0x19, 0xAD, 0x63, 0xE1, 0x38, 0x07, 0x56, 0xC8, 0xBB, 0x98,
		0xCD, 0x45, 0x5F, 0x64, 0x6B, 0xBB, 0x4D, 0xB9, 0x8A, 0x58, 0x57, 0x8F, 0x4B, 0x93, 0x84, 0xF8,
		0x00, 0x40, 0x00, 0x38,
	 },
	 {
		-11, -11, -11, 37, -11, 5, 37, 5, 37, 37, 37, 37, 37, 21, 5, -11,
		-12, -12, -12, -12, -12, -12, -12, -12, -12, -12, -12, -12, -12, -12, -12, -12,
		-2, 10, 34, 34, 22, 34, -2, -2, 22, -2, 10, 10, 10, 34, 22, -2,
		40, -8, 16, 64, 64, -8, -8, 64, -8, -8, 16, 16, 40, 40, -8, 64,
		44, -12, 44, 100, 44, 44, -12, 100, 156, 44, 44, 156, 44, 100, 44, 156,
		114, -6, 174, 54, 174, 174, 54, 114, -6, -6, 174, 174, 114, 114, 114, 54,
		68, 104, 68, 32, 32, 104, 68, 104, 68, -4, 32, -4, 104, 104, -4, -4,
		-4, -4, 20, 8, -4, -4, 32, 32, 8, -4, 32, 20, 20, 20, 8, -4,
		127, 83, -5, 127, 39, 83, 39, 39, 127, 39, -5, 127, 83, -5, 127, -5,
		-6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6,
		2, 18, 18, -6, 18, -6, 10, 18, -6, -6, 10, 2, 2, 10, 10, 10,
		163, 51, 163, 51, 107, 107, 163, 107, 107, 107, 51, 163, 107, -5, 51, 107,
		57, 57, 57, 33, 57, 57, 9, 33, 33, 33, 57, -15, 9, -15, 57, 9,
		-13, -13, 27, 67, 67, 107, -13, 107, -13, 27, 27, -13, -13, 27, -13, 107,
		-6, 58, -6, -6, -6, 58, -6, 58, 26, 90, -6, -6, 26, 90, 58, 58,
		49, 9, 9, 9, 9, 29, 9, 29, 29, 9, 9, 29, 9, 29, 29, 49,
	 }},
	{cinder::GgmlType::Q2_K, "boundary", 0.25f,
	 {
		0x00, 0xFF, 0xF0, 0x0F, 0x01, 0x10, 0x8F, 0xF8, 0x55, 0xAA, 0x37, 0x73, 0xC3, 0x3C, 0x0A, 0xA0,
		0x00, 0xFF, 0x1B, 0xE4, 0x00, 0xFF, 0x1B, 0xE4, 0x00, 0xFF, 0x1B, 0xE4, 0x00, 0xFF, 0x1B, 0xE4,
		0x00, 0xFF, 0x1B, 0xE4, 0x00, 0xFF, 0x1B, 0xE4, 0x00, 0xFF, 0x1B, 0xE4, 0x00, 0xFF, 0x1B, 0xE4,
		0x00, 0xFF, 0x1B, 0xE4, 0x00, 0xFF, 0x1B, 0xE4, 0x00, 0xFF, 0x1B, 0xE4, 0x00, 0xFF, 0x1B, 0xE4,
		0x00, 0xFF, 0x1B, 0xE4, 0x00, 0xFF, 0x1B, 0xE4, 0x00, 0xFF, 0x1B, 0xE4, 0x00, 0xFF, 0x1B, 0xE4,
		0x00, 0x34, 0x00, 0x3E,
	 },
	 {
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
		-90, -45, -45, -90, -90, -45, -45, -90, -90, -45, -45, -90, -90, -45, -45, -90,
		-90, -90, -90, -90, -90, -90, -90, -90, -90, -90, -90, -90, -90, -90, -90, -90,
		0, 45, 30, 15, 0, 45, 30, 15, 0, 45, 30, 15, 0, 45, 30, 15,
		0, 3, 1, 2, 0, 3, 1, 2, 0, 3, 1, 2, 0, 3, 1, 2,
		-6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6,
		-48, -3, -48, -3, -48, -3, -48, -3, -48, -3, -48, -3, -48, -3, -48, -3,
		-90, -66, -90, -66, -90, -66, -90, -66, -90, -66, -90, -66, -90, -66, -90, -66,
		-30, -15, -15, -30, -30, -15, -15, -30, -30, -15, -15, -30, -30, -15, -15, -30,
		-60, -30, -30, -60, -60, -30, -30, -60, -60, -30, -30, -60, -60, -30, -30, -60,
		-18, 3, -4, -11, -18, 3, -4, -11, -18, 3, -4, -11, -18, 3, -4, -11,
		-42, -33, -36, -39, -42, -33, -36, -39, -42, -33, -36, -39, -42, -33, -36, -39,
		-72, -63, -69, -66, -72, -63, -69, -66, -72, -63, -69, -66, -72, -63, -69, -66,
		-18, 18, -6, 6, -18, 18, -6, 6, -18, 18, -6, 6, -18, 18, -6, 6,
		0, 30, 0, 30, 0, 30, 0, 30, 0, 30, 0, 30, 0, 30, 0, 30,
		-60, -60, -60, -60, -60, -60, -60, -60, -60, -60, -60, -60, -60, -60, -60, -60,
	 }},
	{cinder::GgmlType::Q3_K, "random", 0.5f,
	 {
		0xA9, 0x1D, 0xD3, 0x88, 0x9F, 0x29, 0x79, 0xA1, 0x30, 0x1C, 0xD3, 0xA7, 0xFF, 0xBF, 0xBF, 0xC3,
		0x82, 0xA7, 0x79, 0x75, 0xD9, 0x22, 0xE5, 0xC9, 0xE4, 0x01, 0x0D, 0x56, 0xA6, 0xE6, 0xFC, 0x3D,
		0x22, 0xC4, 0xFB, 0xE4, 0xB3, 0x64, 0xCA, 0x69, 0x8C, 0x8C, 0xFE, 0x0C, 0xF0, 0xE4, 0x4F, 0xA0,
		0x27, 0x47, 0x6B, 0xAA, 0x93, 0x9E, 0xB8, 0x74, 0xB8, 0x8E, 0x76, 0xAF, 0x8C, 0x4B, 0xD5, 0x75,
		0x27, 0x7B, 0xEF, 0x6B, 0x79, 0x64, 0x12, 0x58, 0xC2, 0x29, 0xCF, 0x37, 0xCE, 0xE4, 0x50, 0x0E,
		0x8A, 0x7B, 0x12, 0x09, 0x2E, 0xD7, 0x0D, 0xC3, 0x27, 0x9B, 0xDE, 0xB9, 0xEE, 0x3C, 0x36, 0xFC,
		0x94, 0x8B, 0xF9, 0x9E, 0x2A, 0x0A, 0x28, 0x76, 0x20, 0xF6, 0x5A, 0x42, 0x00, 0x38,
	 },
	 {
		-56, 0, -84, 112, -84, 0, -56, -28, 112, 112, -56, 0, 0, 0, -84, 0,
		-11, 33, 33, 22, 33, -22, 0, 0, -44, 22, 22, -11, -44, -11, -33, 11,
		-36, -27, 18, -27, 0, -27, -18, -18, -9, -9, 27, 27, 0, 9, 27, 0,
		14, 14, -28, -28, -56, 42, -28, -42, -28, -14, -42, 42, 42, 28, -42, -42,
		44, 0, 22, 44, -66, 44, 88, 44, 88, 0, 22, 0, -66, -44, 0, 44,
		12, 0, 12, -12, 18, 18, -18, 6, -18, 24, -18, -12, 0, 0, -6, -18,
		0, 24, -8, 24, 16, 8, 24, -24, -16, 16, -8, -32, 24, 24, 8, -16,
		104, 78, -26, 52, -52, 52, 52, -26, 52, 52, -26, 52, 52, 78, -78, -26,
		-9, 27, 27, -9, 9, -36, 18, -36, 18, 9, 27, -9, 18, 0, 0, -18,
		-48, -24, 48, 24, 48, -24, -72, -24, -24, -24, -48, 24, -48, -96, 48, 0,
		-1, 2, 1, 2, 2, -1, 0, -2, 0, 2, 1, -1, -3, -1, 0, 1,
		46, -46, 0, -46, 23, -23, -69, 92, -23, 46, 23, 46, -69, -69, -23, -69,
		60, 30, -60, 60, 30, 60, -30, 90, 120, 60, 0, 30, 0, 60, 90, 0,
		-64, -16, 16, 0, 32, -48, 0, 0, 32, -48, -48, 48, -32, 48, 48, -16,
		0, 42, -42, -14, -14, 42, 56, -14, 14, 56, -42, 0, -42, -42, -14, 0,
		-18, -9, 36, 36, 0, 9, 0, -27, 0, 18, 9, 18, -27, 0, 0, 9,
	 }},
	{cinder::GgmlType::Q3_K, "boundary", 1.0f,
	 {
		0x00, 0xFF, 0xAA, 0x55, 0x00, 0xFF, 0xAA, 0x55, 0x00, 0xFF, 0xAA, 0x55, 0x00, 0xFF, 0xAA, 0x55,
		0x00, 0xFF, 0xAA, 0x55, 0x00, 0xFF, 0xAA, 0x55, 0x00, 0xFF, 0xAA, 0x55, 0x00, 0xFF, 0xAA, 0x55,
		0x00, 0xFF, 0x1B, 0xE4, 0x00, 0xFF, 0x1B, 0xE4, 0x00, 0xFF, 0x1B, 0xE4, 0x00, 0xFF, 0x1B, 0xE4,
		0x00, 0xFF, 0x1B, 0xE4, 0x00, 0xFF, 0x1B, 0xE4, 0x00, 0xFF, 0x1B, 0xE4, 0x00, 0xFF, 0x1B, 0xE4,
		0x00, 0xFF, 0x1B, 0xE4, 0x00, 0xFF, 0x1B, 0xE4, 0x00, 0xFF, 0x1B, 0xE4, 0x00, 0xFF, 0x1B, 0xE4,
		0x00, 0xFF, 0x1B, 0xE4, 0x00, 0xFF, 0x1B, 0xE4, 0x00, 0xFF, 0x1B, 0xE4, 0x00, 0xFF, 0x1B, 0xE4,
		0x00, 0xFF, 0x0F, 0xF0, 0x21, 0x84, 0xC3, 0x3C, 0xE4, 0x1B, 0x55, 0xAA, 0x00, 0x3C,
	 },
	 {
		128, -96, 32, 0, 128, -96, 32, 0, 128, -96, 32, 0, 128, -96, 32, 0,
		-124, 93, -31, 0, -124, 93, -31, 0, -124, 93, -31, 0, -124, 93, -31, 0,
		4, -3, -2, 3, 4, -3, -2, 3, 4, -3, -2, 3, 4, -3, -2, 3,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
		60, -45, 45, -30, 60, -45, 45, -30, 60, -45, 45, -30, 60, -45, 45, -30,
		-16, 12, -12, 8, -16, 12, -12, 8, -16, 12, -12, 8, -16, 12, -12, 8,
		52, -39, 0, 13, 52, -39, 0, 13, 52, -39, 0, 13, 52, -39, 0, 13,
		-48, 36, 0, -12, -48, 36, 0, -12, -48, 36, 0, -12, -48, 36, 0, -12,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
		4, -3, 1, 0, 4, -3, 1, 0, 4, -3, 1, 0, 4, -3, 1, 0,
		64, -48, -32, 48, 64, -48, -32, 48, 64, -48, -32, 48, 64, -48, -32, 48,
		-60, 45, 30, -45, -60, 45, 30, -45, -60, 45, 30, -45, -60, 45, 30, -45,
		-72, 54, -54, 36, -72, 54, -54, 36, -72, 54, -54, 36, -72, 54, -54, 36,
		96, -72, 72, -48, 96, -72, 72, -48, 96, -72, 72, -48, 96, -72, 72, -48,
		16, -12, 0, 4, 16, -12, 0, 4, 16, -12, 0, 4, 16, -12, 0, 4,
		-12, 9, 0, -3, -12, 9, 0, -3, -12, 9, 0, -3, -12, 9, 0, -3,
	 }},
	{cinder::GgmlType::IQ3_XXS, "random", 2.0f,
	 {
		0x00, 0x44, 0xC1, 0x94, 0xDA, 0x9E, 0x1C, 0x78, 0xF6, 0x98, 0x63, 0x3C, 0xD8, 0x70, 0xF7, 0xF3,
		0xBF, 0xCF, 0x6A, 0x27, 0xDF, 0x0B, 0xEA, 0x85, 0xD2, 0x3C, 0x64, 0x8B, 0x69, 0x0C, 0x6C, 0x94,
		0x75, 0x7C, 0x85, 0xE2, 0xF6, 0x5F, 0xE9, 0xEF, 0xE0, 0xA3, 0x2F, 0xDE, 0x3C, 0x2C, 0xA5, 0xBD,
		0xD1, 0x6F, 0x05, 0xB6, 0x0A, 0xF5, 0x9B, 0xEC, 0xF6, 0xE5, 0x29, 0x0E, 0x12, 0x31, 0x5C, 0x22,
		0x3A, 0x7E, 0xB7, 0x85, 0x03, 0xFF, 0xFB, 0x16, 0xD7, 0x3D, 0xBE, 0xE3, 0xD4, 0xC7, 0xBE, 0x35,
		0x7F, 0x08, 0xC6, 0x12, 0x9D, 0xD5, 0x1D, 0x36, 0x2A, 0x8A, 0xE1, 0xB6, 0x2C, 0xA3, 0x1B, 0xF6,
		0x69, 0x15,
	 },
	 {
		-62, -961, -682, 558, -62, -62, 186, -434, -310, -558, 961, -682, 310, 682, 310, -434,
		310, -310, -310, -62, 62, 310, 310, -310, 62, 62, 434, -961, -558, -558, -186, 434,
		-42, -42, 14, -70, -14, -42, -14, 42, -14, 154, -182, -154, 14, -98, 42, 70,
		154, 42, -98, -217, -70, 42, -70, 217, 154, -70, -154, -126, 70, -217, -70, -154,
		150, -50, -150, -250, -550, -250, 350, -50, -150, -250, -150, 650, 550, 775, -50, 50,
		-150, -250, 775, 650, -775, 250, -550, 250, 50, -150, -450, -550, -50, -150, 50, -150,
		14, -6, -2, -10, -22, -18, 31, -10, -10, -18, 2, -10, 6, -2, -6, -2,
		22, 2, -6, -10, -2, -2, -6, -14, -10, -2, 10, 10, 22, 22, -10, -10,
		837, -270, -594, 270, 486, 702, -270, -702, -54, 54, -378, 837, 270, -270, 837, -162,
		378, 54, -837, 702, -270, -378, -54, 837, 162, 702, -162, -702, 837, -486, 486, -378,
		-102, 34, -374, -34, -306, 442, 34, 442, 34, 102, -34, -102, 527, -374, -306, 34,
		34, 34, 374, -238, 102, -374, 306, 306, -238, 374, 238, 374, -102, 170, -102, -170,
		-651, 126, 42, 42, 651, -294, -210, -378, -294, 651, -42, -42, 210, -462, -210, -651,
		294, -42, 210, 294, -462, -42, 42, -651, -42, 42, 294, -651, -378, 378, 378, -546,
		-42, -18, 54, -6, -6, 18, 18, 6, 6, 42, -18, -6, 30, -42, -66, 6,
		-78, -54, -66, 18, 66, -93, 30, 6, -18, -6, 6, -18, 6, -18, 42, 30,
	 }},
	{cinder::GgmlType::IQ3_XXS, "boundary", 2.0f,
	 {
		0x00, 0x44, 0x00, 0xFF, 0x7F, 0x80, 0x01, 0xFE, 0x40, 0xBF, 0x00, 0xFF, 0x7F, 0x80, 0x01, 0xFE,
		0x40, 0xBF, 0x00, 0xFF, 0x7F, 0x80, 0x01, 0xFE, 0x40, 0xBF, 0x00, 0xFF, 0x7F, 0x80, 0x01, 0xFE,
		0x40, 0xBF, 0x00, 0xFF, 0x7F, 0x80, 0x01, 0xFE, 0x40, 0xBF, 0x00, 0xFF, 0x7F, 0x80, 0x01, 0xFE,
		0x40, 0xBF, 0x00, 0xFF, 0x7F, 0x80, 0x01, 0xFE, 0x40, 0xBF, 0x00, 0xFF, 0x7F, 0x80, 0x01, 0xFE,
		0x40, 0xBF, 0x80, 0x7F, 0xC0, 0x0F, 0xC0, 0x9F, 0xA0, 0xFF, 0x7F, 0x40, 0x55, 0x75, 0x01, 0x01,
		0x01, 0x81, 0x10, 0x10, 0x18, 0x1F, 0x05, 0x05, 0x05, 0xE5, 0xE4, 0xB2, 0xF9, 0x3C, 0xFF, 0x3F,
		0x00, 0xC0,
	 },
	 {
		2, 2, 2, 2, 2, 14, 26, 31, -18, -6, -14, -10, -2, -31, -14, -10,
		-10, 2, 2, 2, 18, 10, 22, -31, 2, -14, -2, -6, -22, -10, -22, 18,
		62, 62, 62, 62, 62, 434, -806, -961, -558, -186, -434, -310, -62, -961, 434, 310,
		310, -62, 62, 62, 558, 310, 682, -961, -62, 434, -62, -186, -682, -310, -682, 558,
		-30, -30, -30, -30, -30, -210, -390, -465, 270, 90, 210, 150, 30, 465, 210, 150,
		-150, 30, -30, 30, -270, 150, -330, 465, 30, -210, 30, -90, 330, -150, 330, -270,
		-34, 34, 34, 34, 34, 238, 442, -527, 306, -102, 238, 170, 34, 527, 238, -170,
		170, 34, -34, 34, 306, 170, 374, -527, 34, 238, 34, -102, 374, 170, 374, -306,
		6, 6, 6, 6, -6, 42, 78, -93, 54, 18, 42, 30, 6, -93, 42, -30,
		30, 6, 6, 6, 54, -30, -66, 93, 6, 42, 6, -18, -66, -30, -66, 54,
		-58, 58, -58, 58, 58, 406, 754, 899, 522, -174, 406, -290, 58, 899, 406, 290,
		290, 58, -58, 58, -522, 290, 638, 899, 58, 406, 58, -174, 638, -290, 638, 522,
		14, 14, -14, 14, 14, -98, -182, -217, -126, 42, -98, 70, 14, -217, -98, 70,
		70, -14, -14, 14, 126, -70, -154, 217, -14, -98, -14, 42, 154, -70, -154, -126,
		-50, -50, -50, -50, -50, -350, -650, -775, -450, -150, -350, -250, -50, -775, -350, -250,
		250, 50, 50, 50, 450, 250, 550, 775, 50, 350, 50, 150, 550, 250, 550, 450,
	 }},
	{cinder::GgmlType::IQ3_S, "random", 1.0f,
	 {
		0x00, 0x3C, 0xC9, 0x92, 0x27, 0x55, 0x45, 0xCD, 0x11, 0x27, 0x26, 0x0C, 0x4B, 0x58, 0x65, 0x0A,
		0x8E, 0xC5, 0xC9, 0xD1, 0xF1, 0x0A, 0x11, 0x19, 0x9D, 0x4F, 0x6A, 0xE7, 0x4D, 0xC2, 0x31, 0xCC,
		0x37, 0x9B, 0x54, 0x9F, 0x0C, 0x36, 0x49, 0x98, 0x93, 0xB8, 0x69, 0x50, 0x9A, 0xB9, 0x89, 0x92,
		0xEB, 0x5F, 0xDE, 0xB9, 0x56, 0xBE, 0x82, 0x95, 0x5D, 0x53, 0xBC, 0xBE, 0x76, 0xB2, 0x45, 0xCA,
		0x7E, 0x9F, 0xBB, 0xFA, 0x3E, 0xCC, 0x56, 0x78, 0x68, 0xE1, 0x29, 0x14, 0x11, 0x5B, 0xE8, 0x39,
		0x72, 0xC5, 0x8A, 0x4A, 0x3B, 0x07, 0x50, 0xC9, 0x43, 0xF8, 0xE3, 0xA2, 0xF8, 0xD5, 0xA4, 0x18,
		0x8A, 0x8D, 0x18, 0xF8, 0x13, 0xCA, 0xA2, 0xB5, 0x14, 0x11, 0xCC, 0x6E, 0x40, 0x4F,
	 },
	 {
		-225, 175, 125, -325, 125, -25, 25, 275, 275, 325, -75, 25, -75, 225, 325, 175,
		-75, 75, 225, 175, -25, 375, 125, 325, -375, -225, 25, -25, -75, 375, -25, 175,
		75, 325, 75, -25, 25, -375, -275, -125, -375, 75, 225, -25, -25, -125, 375, 175,
		125, -25, 75, 225, -25, -225, -275, 125, -275, 75, -375, 225, 25, 125, -75, -325,
		29, -87, 29, -145, 29, 261, 203, -377, 87, -319, 145, -435, 29, 261, -319, 145,
		-319, -319, 377, -145, -145, -29, 29, 203, -203, -87, -203, 87, 29, 261, 261, 29,
		91, 91, 195, 13, -117, 13, -65, 65, -13, 39, 143, -91, 91, 91, -13, -169,
		-143, -65, 65, 13, 169, 39, -13, 65, 13, 143, 65, -91, -117, -195, -13, -143,
		-9, -1, 11, 1, 5, -3, -3, -11, 1, -15, 11, 5, 15, -9, 5, -1,
		5, 11, 9, -7, -5, -15, -5, -3, -1, 3, -1, 11, -15, 5, -13, -3,
		117, 45, -135, 9, 63, -81, 81, -9, 81, 9, 63, -27, -63, 99, 99, 99,
		45, -117, 99, -81, 45, 9, 9, -99, -27, 9, -45, -135, 27, 27, 117, -9,
		217, 93, 93, -155, -279, 279, 403, 93, 155, 155, 341, -31, -93, -93, -31, -403,
		-403, -31, 93, 93, -155, 155, 31, 341, 155, -93, 31, -279, 155, 31, -341, -31,
		81, -9, 135, 99, 45, -27, 135, -27, -9, 45, -9, 27, -27, -45, 99, -27,
		45, 99, -63, 9, -45, 81, 45, 117, -27, 63, 63, 81, -45, 27, 27, 99,
	 }},
	{cinder::GgmlType::IQ3_S, "boundary", 1.0f,
	 {
		0x00, 0x3C, 0x00, 0xFF, 0x7F, 0x80, 0x01, 0xFE, 0x40, 0xBF, 0x00, 0xFF, 0x7F, 0x80, 0x01, 0xFE,
		0x40, 0xBF, 0x00, 0xFF, 0x7F, 0x80, 0x01, 0xFE, 0x40, 0xBF, 0x00, 0xFF, 0x7F, 0x80, 0x01, 0xFE,
		0x40, 0xBF, 0x00, 0xFF, 0x7F, 0x80, 0x01, 0xFE, 0x40, 0xBF, 0x00, 0xFF, 0x7F, 0x80, 0x01, 0xFE,
		0x40, 0xBF, 0x00, 0xFF, 0x7F, 0x80, 0x01, 0xFE, 0x40, 0xBF, 0x00, 0xFF, 0x7F, 0x80, 0x01, 0xFE,
		0x40, 0xBF, 0x00, 0xFF, 0xAA, 0x55, 0x81, 0x7E, 0x01, 0x80, 0x00, 0xFF, 0xA5, 0x5A, 0x01, 0x80,
		0x7F, 0xFE, 0x00, 0xFF, 0xA5, 0x5A, 0x01, 0x80, 0x7F, 0xFE, 0x00, 0xFF, 0xA5, 0x5A, 0x01, 0x80,
		0x7F, 0xFE, 0x00, 0xFF, 0xA5, 0x5A, 0x01, 0x80, 0x7F, 0xFE, 0x00, 0xFF, 0x1F, 0xF1,
	 },
	 {
		1, 1, 1, 1, 1, 5, 9, 5, -1, -1, -3, -3, -3, -1, -3, -3,
		-3, 1, -1, 1, 15, -1, 9, -5, 3, -7, 7, -1, -3, 5, -15, 3,
		-7, 5, 9, 5, 1, 1, 15, 15, 11, 7, 7, 9, 1, 1, 9, -9,
		-5, -7, -9, -5, -3, -7, -13, 15, 7, -9, -7, -7, -7, -3, -1, -13,
		31, 31, 31, 31, 31, 31, 465, 465, -31, -31, -93, -93, -31, -31, -279, -279,
		-93, 31, -31, 31, 93, -217, 403, -465, 93, -217, 217, -31, -217, 93, -31, 403,
		-217, 155, 279, 155, 31, 155, 279, 155, 341, 217, 217, 279, 93, 31, 93, -93,
		-155, -217, -279, -155, -465, -31, -279, 155, 217, -279, -217, -217, -93, -155, -465, -93,
		217, 155, 279, 155, 31, 155, 279, 155, -31, -31, -93, -93, -93, -31, -93, -93,
		-93, 31, -31, 31, 465, -31, 279, -155, 93, -217, 217, -31, -217, 93, -31, 403,
		-3, 3, 3, 3, 3, 3, 45, 45, 33, 21, 21, 27, 3, 3, 27, -27,
		-15, -21, -27, -15, -9, -21, -39, 45, 21, -27, -21, -21, -9, -15, -45, -9,
		21, 15, 27, 15, 3, 15, 27, 15, -3, -3, -9, -9, -9, -3, -9, -9,
		-9, 3, -3, 3, 45, -3, 27, -15, 9, -21, 21, -3, -9, 15, -45, 9,
		-31, 31, 31, 31, 31, 155, 279, 155, 31, 31, 93, 93, 93, 31, 93, -93,
		-93, -31, -31, -31, -465, -31, -279, 155, 93, -217, -217, -31, -217, -93, -31, -403,
	 }},
	{cinder::GgmlType::IQ4_XS, "random", 0.5f,
	 {
		0x00, 0x38, 0x0A, 0xF3, 0xAD, 0x40, 0x1B, 0x7F, 0x40, 0x6B, 0xD4, 0x5E, 0xF8, 0xCC, 0x33, 0x8F,
		0x6E, 0x19, 0x7F, 0x47, 0xA5, 0xDA, 0xA0, 0x5E, 0x3A, 0x23, 0xFA, 0xB6, 0x2A, 0x1C, 0x51, 0xB7,
		0x54, 0x22, 0x07, 0x1F, 0x16, 0xEB, 0xBB, 0x85, 0x7A, 0xAE, 0x5A, 0xE3, 0x5F, 0xEA, 0xCC, 0xEB,
		0x7D, 0x5B, 0xF5, 0x55, 0xF6, 0x9E, 0xA0, 0x3B, 0x33, 0xA3, 0xAE, 0x94, 0xBB, 0x3E, 0x67, 0x58,
		0x14, 0xFD, 0x00, 0x77, 0x93, 0x7A, 0x53, 0x90, 0xE4, 0x22, 0xF6, 0xA3, 0xB3, 0x3E, 0x0A, 0xF8,
		0x86, 0x95, 0x4C, 0x70, 0x94, 0x38, 0xA4, 0xF8, 0x61, 0x4F, 0xE9, 0xB3, 0x30, 0x1D, 0x9B, 0x5E,
		0x36, 0x54, 0x97, 0x16, 0x4E, 0x79, 0xF0, 0x6E, 0x0D, 0x07, 0x08, 0x6A, 0x57, 0xA1, 0x59, 0x74,
		0x72, 0x69, 0xEB, 0x88, 0x88, 0x3C, 0x08, 0x0B, 0x2C, 0x4B, 0x80, 0x01, 0x3C, 0xF2, 0x4E, 0x46,
		0xFA, 0xD7, 0xFD, 0xEF, 0x18, 0xFD, 0xC8, 0x44,
	 },
	 {
		-1651, 494, -637, 1157, 13, 689, -845, 1469, 1157, 169, 1469, -130, -455, 325, -1651, 1157,
		-637, -286, 897, -455, 1469, 689, -845, 13, -286, -1352, -130, -637, 325, 897, 325, -455,
		250, -650, 250, -220, 250, 530, -1040, -100, -490, -830, -100, 1130, -220, 380, 380, -350,
		-650, -830, 1130, 380, -830, -1040, -350, 380, -350, -830, -1270, -1040, -1040, 890, 380, 10,
		-800, -2848, -800, 2080, -3616, -800, -1696, -1216, -2208, -1216, 1120, 1120, 704, -2848, 4064, -1216,
		320, -800, 1120, -2848, 1120, -2848, -1696, -2848, 320, 1120, -3616, 1120, -3616, -416, -800, 2080,
		1820, 1820, -2492, 1372, -1064, -2492, 280, -28, 1372, -1932, 3556, 280, 1820, -700, 1820, 3556,
		1820, -700, -700, -364, -1064, 1820, 616, 980, 2912, -3164, 3556, 280, -364, 280, 980, -364,
		-1323, -2241, -594, -1755, -1755, 2403, 675, 27, -594, -945, 1431, -3429, -1323, 27, -1323, 27,
		2403, -2241, 3051, 675, 1026, -1755, -3429, 3051, 27, 351, -1323, -270, 351, -1755, 675, 3051,
		3224, -3503, -403, 2015, 3937, -2139, -1178, -2759, 682, 1519, 310, 682, -2759, -403, 3937, -2759,
		682, 1519, -2759, -1178, 2015, 3224, -403, 1085, 2015, 1085, -403, 3224, 1519, 310, -3503, 682,
		2139, -310, 31, 775, -310, -3224, 403, -1519, -2573, 403, 1178, 31, 31, 1643, 31, 1178,
		-3937, -3937, -3937, -682, -1085, 775, -1085, -310, -310, -682, 2759, 31, 31, -2015, -3937, -3937,
		1219, 874, -2921, -2392, 1219, -1909, 2047, -506, 575, -230, 1587, 2599, 23, 1587, 23, -1127,
		-1909, -1127, 23, -2921, -1495, 2599, -1127, -1127, 2599, 1587, 2599, 2047, -2392, 2599, 1219, -1127,
	 }},
	{cinder::GgmlType::IQ4_XS, "boundary", 0.5f,
	 {
		0x00, 0x38, 0xC3, 0xA5, 0x00, 0xFF, 0x1E, 0xE1, 0x00, 0xFF, 0xF0, 0x0F, 0x80, 0x08, 0x76, 0x89,
		0x00, 0xFF, 0xF0, 0x0F, 0x80, 0x08, 0x76, 0x89, 0x00, 0xFF, 0xF0, 0x0F, 0x80, 0x08, 0x76, 0x89,
		0x00, 0xFF, 0xF0, 0x0F, 0x80, 0x08, 0x76, 0x89, 0x00, 0xFF, 0xF0, 0x0F, 0x80, 0x08, 0x76, 0x89,
		0x00, 0xFF, 0xF0, 0x0F, 0x80, 0x08, 0x76, 0x89, 0x00, 0xFF, 0xF0, 0x0F, 0x80, 0x08, 0x76, 0x89,
		0x00, 0xFF, 0xF0, 0x0F, 0x80, 0x08, 0x76, 0x89, 0x00, 0xFF, 0xF0, 0x0F, 0x80, 0x08, 0x76, 0x89,
		0x00, 0xFF, 0xF0, 0x0F, 0x80, 0x08, 0x76, 0x89, 0x00, 0xFF, 0xF0, 0x0F, 0x80, 0x08, 0x76, 0x89,
		0x00, 0xFF, 0xF0, 0x0F, 0x80, 0x08, 0x76, 0x89, 0x00, 0xFF, 0xF0, 0x0F, 0x80, 0x08, 0x76, 0x89,
		0x00, 0xFF, 0xF0, 0x0F, 0x80, 0x08, 0x76, 0x89, 0x00, 0xFF, 0xF0, 0x0F, 0x80, 0x08, 0x76, 0x89,
		0x00, 0xFF, 0xF0, 0x0F, 0x80, 0x08, 0x76, 0x89,
	 },
	 {
		-2032, 1808, -2032, 1808, -2032, 16, -352, 208, -2032, 1808, -2032, 1808, -2032, 16, -352, 208,
		-2032, 1808, 1808, -2032, 16, -2032, -160, 16, -2032, 1808, 1808, -2032, 16, -2032, -160, 16,
		4064, -3616, 4064, -3616, 4064, -32, 704, -416, 4064, -3616, 4064, -3616, 4064, -32, 704, -416,
		4064, -3616, -3616, 4064, -32, 4064, 320, -32, 4064, -3616, -3616, 4064, -32, 4064, 320, -32,
		2159, -1921, 2159, -1921, 2159, -17, 374, -221, 2159, -1921, 2159, -1921, 2159, -17, 374, -221,
		2159, -1921, -1921, 2159, -17, 2159, 170, -17, 2159, -1921, -1921, 2159, -17, 2159, 170, -17,
		-3937, 3503, -3937, 3503, -3937, 31, -682, 403, -3937, 3503, -3937, 3503, -3937, 31, -682, 403,
		-3937, 3503, 3503, -3937, 31, -3937, -310, 31, -3937, 3503, 3503, -3937, 31, -3937, -310, 31,
		254, -226, 254, -226, 254, -2, 44, -26, 254, -226, 254, -226, 254, -2, 44, -26,
		254, -226, -226, 254, -2, 254, 20, -2, 254, -226, -226, 254, -2, 254, 20, -2,
		1905, -1695, 1905, -1695, 1905, -15, 330, -195, 1905, -1695, 1905, -1695, 1905, -15, 330, -195,
		1905, -1695, -1695, 1905, -15, 1905, 150, -15, 1905, -1695, -1695, 1905, -15, 1905, 150, -15,
		-127, 113, -127, 113, -127, 1, -22, 13, -127, 113, -127, 113, -127, 1, -22, 13,
		-127, 113, 113, -127, 1, -127, -10, 1, -127, 113, 113, -127, 1, -127, -10, 1,
		-1778, 1582, -1778, 1582, -1778, 14, -308, 182, -1778, 1582, -1778, 1582, -1778, 14, -308, 182,
		-1778, 1582, 1582, -1778, 14, -1778, -140, 14, -1778, 1582, 1582, -1778, 14, -1778, -140, 14,
	 }},
};

void test_kiq_type_contract()
{
	for (const KIqType &t : kKIqTypes) {
		CHECK_EQ(static_cast<uint32_t>(t.type), t.id);
		CHECK_EQ(cinder::ggml_block_size(t.type), kKIqBlockElems);
		CHECK_EQ(cinder::ggml_type_size(t.type), t.block_bytes);
		CHECK(cinder::ggml_type_supported(t.type));
		CHECK_EQ(cinder::ggml_row_nbytes(t.type, 256), t.block_bytes);
		CHECK_EQ(cinder::ggml_row_nbytes(t.type, 512), 2u * t.block_bytes);
		CHECK_EQ(cinder::ggml_row_nbytes(t.type, 4096), 16u * t.block_bytes);
		CHECK_EQ(cinder::ggml_row_nbytes(t.type, 100), static_cast<size_t>(0));
		CHECK_EQ(cinder::ggml_row_nbytes(t.type, 384), static_cast<size_t>(0));
	}

	/* Neighbouring upstream IDs without a codec must stay unsupported: Q8_1 (9), Q8_K (15). */
	const uint32_t unsupported[] = {9u, 15u};
	for (uint32_t raw : unsupported)
		CHECK(!cinder::ggml_type_supported(static_cast<cinder::GgmlType>(raw)));
}

void test_kiq_codebooks_match_upstream()
{
	const KIqGrids &g = kiq_grids();
	CHECK(g.ok);

	/* FNV-1a over the little-endian entry bytes of upstream's iq3xxs_grid / iq3s_grid. */
	uint8_t bytes_xxs[256 * 4];
	uint8_t bytes_s[512 * 4];
	for (size_t i = 0; i < 256u; i++)
		for (size_t j = 0; j < 4u; j++)
			bytes_xxs[4u * i + j] = static_cast<uint8_t>(g.iq3xxs[i] >> (8u * j));
	for (size_t i = 0; i < 512u; i++)
		for (size_t j = 0; j < 4u; j++)
			bytes_s[4u * i + j] = static_cast<uint8_t>(g.iq3s[i] >> (8u * j));
	CHECK_EQ(kiq_fnv1a64(bytes_xxs, sizeof(bytes_xxs)), 0xdfa5dc83d6a155d5ull);
	CHECK_EQ(kiq_fnv1a64(bytes_s, sizeof(bytes_s)), 0xfa37020c25b44829ull);

	/* Spot entries, including both ends of each index range and the 9th-bit boundary. */
	CHECK_EQ(g.iq3xxs[0], 0x04040404u);
	CHECK_EQ(g.iq3xxs[1], 0x04040414u);
	CHECK_EQ(g.iq3xxs[127], 0x141c0c24u);
	CHECK_EQ(g.iq3xxs[128], 0x141c3e04u);
	CHECK_EQ(g.iq3xxs[255], 0x3e341c04u);
	CHECK_EQ(g.iq3s[0], 0x01010101u);
	CHECK_EQ(g.iq3s[1], 0x01010103u);
	CHECK_EQ(g.iq3s[255], 0x05090501u);
	CHECK_EQ(g.iq3s[256], 0x05090507u);
	CHECK_EQ(g.iq3s[511], 0x0f0f0101u);

	/* All 128 IQ3_XXS sign indices: sign pattern == 7 index bits + even-parity bit.
	 * Entry 0 of the codebook is 4,4,4,4 and db == 1, so each element is +-4. */
	std::vector<uint8_t> row(4u * 98u, 0u);
	for (size_t blk = 0; blk < 4u; blk++) {
		uint8_t *p = row.data() + blk * 98u;
		p[1] = 0x44; /* fp16 4.0 */
		for (size_t ib32 = 0; ib32 < 8u; ib32++) {
			uint32_t aux = 0u;
			for (uint32_t l = 0; l < 4u; l++)
				aux |= static_cast<uint32_t>(32u * blk + 4u * ib32 + l) << (7u * l);
			for (size_t k = 0; k < 4u; k++)
				p[66 + 4u * ib32 + k] = static_cast<uint8_t>(aux >> (8u * k));
		}
	}
	std::vector<float> out(1024, 0.0f);
	cinder::dequantize_row(cinder::GgmlType::IQ3_XXS, row.data(), 1024, out.data());
	for (uint32_t s = 0; s < 128u; s++) {
		const uint32_t sign_byte = kiq_sign_byte(s);
		for (uint32_t bit = 0; bit < 8u; bit++) {
			const float want = ((sign_byte >> bit) & 1u) ? -4.0f : 4.0f;
			CHECK_EQ(out[8u * s + bit], want);
		}
	}
}

void test_kiq_golden_blocks()
{
	for (const KIqGolden &gb : kKIqGolden) {
		CHECK(cinder::ggml_type_size(gb.type) != 0u);
		float out[256];
		for (float &v : out)
			v = -777.0f;
		cinder::dequantize_row(gb.type, gb.block, 256, out);
		for (int i = 0; i < 256; i++) {
			const float want = static_cast<float>(gb.scaled_expected[i]) * gb.scale;
			if (out[i] != want) {
				std::fprintf(stderr,
					     "FAIL golden type %u/%s: element %d got %.9g want %.9g\n",
					     static_cast<uint32_t>(gb.type), gb.tag, i,
					     static_cast<double>(out[i]), static_cast<double>(want));
				g_failures++;
				return;
			}
		}
	}
}

void test_kiq_matches_reference_formulas()
{
	const KIqGrids &g = kiq_grids();
	CHECK(g.ok);
	constexpr size_t kBlocks = 24u;
	for (const KIqType &t : kKIqTypes) {
		KIqRng rng(0x1000u + t.id);
		std::vector<uint8_t> row(kBlocks * t.block_bytes);
		for (size_t b = 0; b < kBlocks; b++)
			kiq_random_block(rng, t, row.data() + b * t.block_bytes);

		std::vector<float> got(kBlocks * kKIqBlockElems, -777.0f);
		cinder::dequantize_row(t.type, row.data(), kBlocks * kKIqBlockElems, got.data());
		for (size_t b = 0; b < kBlocks; b++) {
			for (int e = 0; e < static_cast<int>(kKIqBlockElems); e++) {
				const float want = kiq_ref_elem(t, row.data() + b * t.block_bytes, e, g);
				const float have = got[b * kKIqBlockElems + static_cast<size_t>(e)];
				if (!kiq_close(have, want)) {
					std::fprintf(stderr,
						     "FAIL %s block %zu element %d: got %.9g want %.9g\n",
						     t.name, b, e, static_cast<double>(have),
						     static_cast<double>(want));
					g_failures++;
					return;
				}
			}
		}
	}
}

void test_kiq_quant_format_matrix()
{
	constexpr uint64_t K = 512u; /* two super-blocks per row */
	constexpr uint64_t R = 3u;
	for (const KIqType &t : kKIqTypes) {
		const size_t rb = cinder::ggml_row_nbytes(t.type, K);
		CHECK_EQ(rb, 2u * t.block_bytes);

		KIqRng rng(0x2000u + t.id);
		std::vector<uint8_t> data(rb * R);
		for (size_t b = 0; b < data.size() / t.block_bytes; b++)
			kiq_random_block(rng, t, data.data() + b * t.block_bytes);

		cinder::TensorView tv{};
		tv.name    = "w";
		tv.format  = cinder::WeightFormat::GgmlBlock;
		tv.type    = t.type;
		tv.ndims   = 2;
		tv.dims[0] = K;
		tv.dims[1] = R;
		tv.data    = data.data();
		tv.nbytes  = data.size();
		CHECK_EQ(cinder::validate_weight_matrix(&tv, K, R), 0);
		CHECK(cinder::validate_weight_matrix(&tv, K / 2u, R) != 0);
		cinder::TensorView short_tv = tv;
		short_tv.nbytes = data.size() - 1u;
		CHECK(cinder::validate_weight_matrix(&short_tv, K, R) != 0);

		cinder::WeightBundle wb{};
		wb.format    = cinder::WeightFormat::GgmlBlock;
		wb.ggml_type = t.type;
		wb.n_planes  = 1;
		wb.planes[0].data      = data.data();
		wb.planes[0].nbytes    = data.size();
		wb.planes[0].row_bytes = static_cast<uint32_t>(rb);

		std::vector<float> x(K);
		for (float &v : x)
			v = rng.sym();

		std::vector<std::vector<float>> ref(R);
		for (uint64_t r = 0; r < R; r++)
			kiq_reference_row(t, data.data() + r * rb, 2, ref[r]);

		for (uint64_t r = 0; r < R; r++) {
			std::vector<float> got(K, -1.0f);
			cinder::dequant_weight_row(wb, r, K, got.data());
			for (uint64_t i = 0; i < K; i++)
				CHECK(kiq_close(got[i], ref[r][i]));

			double expect = 0.0, abs_sum = 0.0;
			for (uint64_t i = 0; i < K; i++) {
				expect  += static_cast<double>(x[i]) * static_cast<double>(ref[r][i]);
				abs_sum += std::fabs(static_cast<double>(x[i]) * static_cast<double>(ref[r][i]));
			}
			const float dot = cinder::dot_weight_row(wb, r, x.data(), K);
			CHECK(std::fabs(static_cast<double>(dot) - expect) <= 1e-5 * (1.0 + abs_sum));

			/* A single block decoded on its own equals the matching slice of the row. */
			for (size_t blk = 0; blk < 2u; blk++) {
				float one[256];
				cinder::dequantize_row(t.type, data.data() + r * rb + blk * t.block_bytes, 256, one);
				for (size_t e = 0; e < 256u; e++)
					CHECK_EQ(one[e], got[blk * 256u + e]);
			}
		}

		/* Out-of-range row and misaligned width yield zeros, not stray reads. */
		std::vector<float> z(K, 5.0f);
		cinder::dequant_weight_row(wb, R, K, z.data());
		for (float v : z)
			CHECK_EQ(v, 0.0f);
		std::vector<float> z300(300, 5.0f);
		cinder::dequant_weight_row(wb, 0, 300, z300.data());
		for (float v : z300)
			CHECK_EQ(v, 0.0f);
		CHECK_EQ(cinder::dot_weight_row(wb, 0, x.data(), 300), 0.0f);
		CHECK_EQ(cinder::dot_weight_row(wb, R, x.data(), K), 0.0f);

		/* Zero-copy row slice [1, 3) keeps the block layout and dequantizes to rows 1 and 2. */
		cinder::TensorView sl{};
		CHECK_EQ(cinder::slice_weight_rows(tv, 1, 2, sl), 0);
		CHECK(sl.data == data.data() + rb);
		CHECK_EQ(sl.nbytes, 2u * rb);
		for (uint64_t rr = 0; rr < 2u; rr++) {
			std::vector<float> got(K, -1.0f);
			cinder::dequant_weight_row(sl.bundle, rr, K, got.data());
			for (uint64_t i = 0; i < K; i++)
				CHECK(kiq_close(got[i], ref[1u + rr][i]));
		}
		cinder::TensorView past_end{};
		CHECK(cinder::slice_weight_rows(tv, 2, 2, past_end) != 0);

		/* 3D expert tensor [K, R, 2]: slice rows [1, 3) of expert 1. */
		std::vector<uint8_t> edata(rb * R * 2u);
		for (size_t b = 0; b < edata.size() / t.block_bytes; b++)
			kiq_random_block(rng, t, edata.data() + b * t.block_bytes);
		cinder::TensorView t3d{};
		t3d.name    = "experts";
		t3d.format  = cinder::WeightFormat::GgmlBlock;
		t3d.type    = t.type;
		t3d.ndims   = 3;
		t3d.dims[0] = K;
		t3d.dims[1] = R;
		t3d.dims[2] = 2;
		t3d.data    = edata.data();
		t3d.nbytes  = edata.size();
		CHECK_EQ(cinder::validate_weight_expert(&t3d, K, R, 2), 0);
		CHECK(cinder::validate_weight_expert(&t3d, K, R, 3) != 0);
		cinder::TensorView ex{};
		CHECK_EQ(cinder::slice_weight_expert_2d(t3d, 1, 1, 2, ex), 0);
		CHECK(ex.data == edata.data() + (R + 1u) * rb);
		for (uint64_t rr = 0; rr < 2u; rr++) {
			std::vector<float> want, got(K, -1.0f);
			kiq_reference_row(t, edata.data() + (R + 1u + rr) * rb, 2, want);
			cinder::dequant_weight_row(ex.bundle, rr, K, got.data());
			for (uint64_t i = 0; i < K; i++)
				CHECK(kiq_close(got[i], want[i]));
		}
	}
}

void test_kiq_gguf_tensor_parse()
{
	GgufBuilder b(/*version=*/3, /*alignment=*/32);
	b.add_string("general.architecture", "llama");
	b.add_u32("llama.block_count", 1u);
	b.add_u32("llama.embedding_length", 256u);
	b.add_u32("llama.feed_forward_length", 256u);
	b.add_u32("llama.attention.head_count", 4u);
	b.add_tensor("token_embd.weight", cinder::GgmlType::F16, {256, 16});
	const char *names[5] = {"blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight",
				"blk.0.attn_output.weight", "blk.0.ffn_gate.weight"};
	for (size_t i = 0; i < 5u; i++)
		b.add_tensor(names[i], kKIqTypes[i].type, {512, 3}, static_cast<uint8_t>(0x21 + i));

	TempFile tf;
	CHECK(tf.write_all(b.build()));
	cinder::GgufFile gguf;
	std::string err;
	CHECK_EQ(gguf.open(tf.path, &err), 0);
	CHECK_EQ(gguf.tensor_count(), 6u);
	for (size_t i = 0; i < 5u; i++) {
		const cinder::TensorView *tv = gguf.find_tensor(names[i]);
		CHECK(tv != nullptr);
		CHECK_EQ(static_cast<uint32_t>(tv->type), kKIqTypes[i].id);
		CHECK_EQ(tv->nbytes, 3u * 2u * kKIqTypes[i].block_bytes);
		CHECK_EQ(cinder::validate_weight_matrix(tv, 512, 3), 0);
	}

	/* The new types are accepted as model tensors (Q4_1 stays rejected in the
	 * corrupt-GGUF test above). */
	cinder::ModelConfig cfg;
	CHECK_EQ(gguf.parse_model_config(cfg, &err), 0);

	/* Expert tensors and rejection of row widths that are not super-block multiples. */
	for (const KIqType &t : kKIqTypes) {
		GgufBuilder e(/*version=*/3, /*alignment=*/32);
		e.add_string("general.architecture", "llama");
		e.add_tensor("exps", t.type, {256, 4, 2}, 0x31);
		TempFile etf;
		CHECK(etf.write_all(e.build()));
		cinder::GgufFile eg;
		CHECK_EQ(eg.open(etf.path, &err), 0);
		const cinder::TensorView *tv = eg.find_tensor("exps");
		CHECK(tv != nullptr);
		CHECK_EQ(tv->nbytes, 4u * 2u * t.block_bytes);
		CHECK_EQ(cinder::validate_weight_expert(tv, 256, 4, 2), 0);

		GgufBuilder bad(/*version=*/3, /*alignment=*/32);
		bad.add_string("general.architecture", "llama");
		bad.add_raw_tensor("w", t.id, {100, 2}, t.block_bytes, 0x44);
		TempFile btf;
		CHECK(btf.write_all(bad.build()));
		cinder::GgufFile bg;
		CHECK(bg.open(btf.path, &err) != 0);
	}
}

/* ------------------------------------------------------------------------- */
/* CpuRefBackend end to end: a 2-layer qwen3 GGUF per K-/I-quant type against */
/* the same model stored as F32 weights decoded by the reference formulas.    */
/* ------------------------------------------------------------------------- */

struct KIqTensor {
	std::string           name;
	std::vector<uint64_t> dims;
	bool                  quantized = false;
	std::vector<uint8_t>  qbytes;  /* quantized payload (matrices only) */
	std::vector<float>    values;  /* F32 values: the norm, or the decoded matrix */
};

/* A rows x cols matrix of random super-blocks whose fp16 scales are tuned so the
 * decoded weights have a root-mean-square close to `target_rms`. */
KIqTensor kiq_random_matrix(KIqRng &rng, const KIqType &t, const std::string &name,
			    uint32_t cols, uint32_t rows, float target_rms)
{
	KIqTensor m;
	m.name      = name;
	m.dims      = {cols, rows};
	m.quantized = true;
	const size_t row_blocks = cols / kKIqBlockElems;
	const size_t n_blocks   = row_blocks * rows;
	m.qbytes.resize(n_blocks * t.block_bytes);
	for (uint8_t &b : m.qbytes)
		b = rng.byte();

	/* Q2_K's min scale tracks 1.5 x its scale so the decoded weights stay centred. */
	auto set_scales = [&](float d) {
		const uint16_t scale_h = cinder::f32_to_f16(d);
		const uint16_t min_h   = cinder::f32_to_f16(1.5f * d);
		for (size_t b = 0; b < n_blocks; b++) {
			uint8_t *blk = m.qbytes.data() + b * t.block_bytes;
			cinder::write_u16_le(blk + t.d_off, scale_h);
			if (t.dmin_off != kKIqNoOffset)
				cinder::write_u16_le(blk + t.dmin_off, min_h);
		}
	};
	auto decode = [&]() {
		m.values.clear();
		for (uint32_t r = 0; r < rows; r++) {
			std::vector<float> row;
			kiq_reference_row(t, m.qbytes.data() + r * row_blocks * t.block_bytes, row_blocks, row);
			m.values.insert(m.values.end(), row.begin(), row.end());
		}
	};

	constexpr float kProbeScale = 1.0f / 64.0f;
	set_scales(kProbeScale);
	decode();
	double sum_sq = 0.0;
	for (float v : m.values)
		sum_sq += static_cast<double>(v) * static_cast<double>(v);
	const double rms = std::sqrt(sum_sq / static_cast<double>(m.values.size()));
	set_scales(static_cast<float>(static_cast<double>(kProbeScale) * target_rms / rms));
	decode();
	return m;
}

KIqTensor kiq_random_norm(KIqRng &rng, const std::string &name, uint32_t n)
{
	KIqTensor v;
	v.name = name;
	v.dims = {n};
	v.values.resize(n);
	for (float &x : v.values)
		x = 1.0f + 0.15f * rng.sym();
	return v;
}

std::vector<uint8_t> kiq_f32_bytes(const std::vector<float> &v)
{
	std::vector<uint8_t> out(v.size() * sizeof(float));
	std::memcpy(out.data(), v.data(), out.size());
	return out;
}

/* qwen3 geometry of the e2e models. Every matrix row is exactly one super-block
 * (K = 256), so quantized and F32 dots accumulate in the same order and the
 * logits are expected to agree to float rounding; multi-block rows are covered
 * by test_kiq_quant_format_matrix. */
constexpr uint32_t kKIqD = 256u, kKIqFF = 256u, kKIqNH = 8u, kKIqNKV = 2u;
constexpr uint32_t kKIqHD = 32u, kKIqV = 64u, kKIqL = 2u;

/* quantized == true stores matrices as `matrix_type`; false stores every tensor as F32. */
std::vector<uint8_t> kiq_build_qwen3_gguf(const std::vector<KIqTensor> &tensors,
					  cinder::GgmlType matrix_type,
					  bool quantized)
{
	GgufBuilder b(/*version=*/3, /*alignment=*/32);
	b.add_string("general.architecture", "qwen3");
	b.add_u32("qwen3.block_count", kKIqL);
	b.add_u32("qwen3.embedding_length", kKIqD);
	b.add_u32("qwen3.feed_forward_length", kKIqFF);
	b.add_u32("qwen3.attention.head_count", kKIqNH);
	b.add_u32("qwen3.attention.head_count_kv", kKIqNKV);
	b.add_u32("qwen3.attention.key_length", kKIqHD);
	b.add_u32("qwen3.context_length", 128u);
	b.add_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
	b.add_f32("qwen3.rope.freq_base", 10000.0f);
	for (const KIqTensor &t : tensors) {
		if (quantized && t.quantized)
			b.add_tensor_bytes(t.name, matrix_type, t.dims, t.qbytes);
		else
			b.add_tensor_bytes(t.name, cinder::GgmlType::F32, t.dims, kiq_f32_bytes(t.values));
	}
	return b.build();
}

/* Prefill four tokens, then decode one more, on both models and compare the logits. */
bool kiq_cpu_e2e(const KIqType &t, std::string &why, float &prefill_diff, float &decode_diff)
{
	constexpr uint32_t D = kKIqD, FF = kKIqFF, NH = kKIqNH, NKV = kKIqNKV;
	constexpr uint32_t HD = kKIqHD, V = kKIqV, L = kKIqL;
	KIqRng rng(0x3000u + t.id);

	std::vector<KIqTensor> tensors;
	tensors.push_back(kiq_random_matrix(rng, t, "token_embd.weight", D, V, 0.06f));
	tensors.push_back(kiq_random_norm(rng, "output_norm.weight", D));
	tensors.push_back(kiq_random_matrix(rng, t, "output.weight", D, V, 0.06f));
	for (uint32_t l = 0; l < L; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		tensors.push_back(kiq_random_norm(rng, p + "attn_norm.weight", D));
		tensors.push_back(kiq_random_norm(rng, p + "ffn_norm.weight", D));
		tensors.push_back(kiq_random_norm(rng, p + "attn_q_norm.weight", HD));
		tensors.push_back(kiq_random_norm(rng, p + "attn_k_norm.weight", HD));
		tensors.push_back(kiq_random_matrix(rng, t, p + "attn_q.weight", D, NH * HD, 0.06f));
		tensors.push_back(kiq_random_matrix(rng, t, p + "attn_k.weight", D, NKV * HD, 0.06f));
		tensors.push_back(kiq_random_matrix(rng, t, p + "attn_v.weight", D, NKV * HD, 0.06f));
		tensors.push_back(kiq_random_matrix(rng, t, p + "attn_output.weight", NH * HD, D, 0.06f));
		tensors.push_back(kiq_random_matrix(rng, t, p + "ffn_gate.weight", D, FF, 0.06f));
		tensors.push_back(kiq_random_matrix(rng, t, p + "ffn_up.weight", D, FF, 0.06f));
		tensors.push_back(kiq_random_matrix(rng, t, p + "ffn_down.weight", FF, D, 0.06f));
	}

	TempFile file_q, file_ref;
	if (file_q.path.empty() || file_ref.path.empty() ||
	    !file_q.write_all(kiq_build_qwen3_gguf(tensors, t.type, true)) ||
	    !file_ref.write_all(kiq_build_qwen3_gguf(tensors, t.type, false))) {
		why = "cannot write the synthetic GGUF files";
		return false;
	}

	std::unique_ptr<cinder::ModelStore> store_q, store_ref;
	std::string err;
	if (cinder::open_model_store(file_q.path, store_q, &err) != 0 ||
	    cinder::open_model_store(file_ref.path, store_ref, &err) != 0) {
		why = "open_model_store: " + err;
		return false;
	}
	const cinder::TensorView *down = store_q->find_tensor("blk.1.ffn_down.weight");
	if (!down || down->type != t.type) {
		why = "quantized GGUF did not keep the tensor type";
		return false;
	}

	cinder::ModelConfig cfg_q, cfg_ref;
	if (store_q->parse_model_config(cfg_q, &err) != 0 ||
	    store_ref->parse_model_config(cfg_ref, &err) != 0) {
		why = "parse_model_config: " + err;
		return false;
	}

	auto be_q   = cinder::create_cpu_backend();
	auto be_ref = cinder::create_cpu_backend();
	if (be_q->load_model(*store_q, cfg_q, 0u, L, true, true) != 0 ||
	    be_ref->load_model(*store_ref, cfg_ref, 0u, L, true, true) != 0) {
		why = "CpuRefBackend::load_model failed";
		return false;
	}
	if (be_q->alloc_state(32u) != 0 || be_ref->alloc_state(32u) != 0) {
		why = "alloc_state failed";
		return false;
	}

	auto step = [&](cinder::ComputeBackend &be, const int32_t *tokens, uint32_t n, uint32_t pos,
			std::vector<float> &logits) {
		return be.embed_tokens(tokens, n) == 0 && be.run_layer_range(0u, L, pos, n) == 0 &&
		       be.final_norm_and_lm_head(n, true, logits.data()) == 0 && be.sync() == 0;
	};
	auto max_abs_diff = [&](const std::vector<float> &a, const std::vector<float> &b, float &diff) {
		diff = 0.0f;
		for (uint32_t i = 0; i < V; i++) {
			if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
				return false;
			diff = std::max(diff, std::fabs(a[i] - b[i]));
		}
		return true;
	};

	std::vector<float> logits_q(V, 0.0f), logits_ref(V, 0.0f);
	const int32_t prompt[4] = {3, 17, 42, 9};
	if (!step(*be_q, prompt, 4u, 0u, logits_q) || !step(*be_ref, prompt, 4u, 0u, logits_ref)) {
		why = "prefill failed";
		return false;
	}
	if (!max_abs_diff(logits_q, logits_ref, prefill_diff)) {
		why = "non-finite prefill logits";
		return false;
	}
	const auto [lo, hi] = std::minmax_element(logits_q.begin(), logits_q.end());
	if (!(*hi - *lo > 0.1f)) {
		why = "degenerate prefill logits (no spread)";
		return false;
	}

	const int32_t next_tok = 21;
	if (!step(*be_q, &next_tok, 1u, 4u, logits_q) || !step(*be_ref, &next_tok, 1u, 4u, logits_ref)) {
		why = "decode failed";
		return false;
	}
	if (!max_abs_diff(logits_q, logits_ref, decode_diff)) {
		why = "non-finite decode logits";
		return false;
	}
	if (!(prefill_diff < 1e-4f && decode_diff < 1e-4f)) {
		why = "logits differ from the F32-decoded reference by >= 1e-4";
		return false;
	}
	return true;
}

void test_kiq_cpu_e2e_parity()
{
	for (const KIqType &t : kKIqTypes) {
		std::string why;
		float prefill_diff = 0.0f, decode_diff = 0.0f;
		if (!kiq_cpu_e2e(t, why, prefill_diff, decode_diff)) {
			std::fprintf(stderr,
				     "FAIL CpuRefBackend e2e %s: %s (prefill %.3e, decode %.3e)\n",
				     t.name, why.c_str(), static_cast<double>(prefill_diff),
				     static_cast<double>(decode_diff));
			g_failures++;
			continue;
		}
		std::printf("kiq_cpu_e2e %-7s prefill max_abs=%.3e decode max_abs=%.3e\n", t.name,
			    static_cast<double>(prefill_diff), static_cast<double>(decode_diff));
	}
}

/* ------------------------------------------------------------------------- */
/* Inkling 2 tokenizer: o200k pre-tokenizer, ignore_merges, chat format      */
/* ------------------------------------------------------------------------- */

std::string join_chunks(const std::vector<std::string> &v)
{
	std::string out;
	for (const std::string &c : v) {
		out += "[";
		for (unsigned char ch : c) {
			char buf[8];
			if (ch >= 0x20 && ch < 0x7F)
				std::snprintf(buf, sizeof(buf), "%c", ch);
			else
				std::snprintf(buf, sizeof(buf), "\\x%02X", ch);
			out += buf;
		}
		out += "]";
	}
	return out;
}

#define CHECK_CHUNKS(text, ...)                                                              \
	do {                                                                                 \
		const std::vector<std::string> _got = cinder::pretokenize_o200k(text);       \
		const std::vector<std::string> _want = {__VA_ARGS__};                        \
		if (_got != _want) {                                                         \
			std::fprintf(stderr, "FAIL %s:%d: pretokenize_o200k(%s)\n  got  %s\n  want %s\n", \
				     __FILE__, __LINE__, #text, join_chunks(_got).c_str(),   \
				     join_chunks(_want).c_str());                            \
			g_failures++;                                                        \
			return;                                                              \
		}                                                                            \
	} while (0)

void test_o200k_pretokenizer_ascii()
{
	/* The reference sentence. Walking the pattern left to right:
	 *  - " It's": optional space prefix + word "It", then the contraction "'s".
	 *  - " 2026": the space cannot prefix a digit, so a lone " " (alt 7) is
	 *    emitted, then digits split in runs of at most three: "202","6".
	 *  - " HelloWorld": alt 1 takes U* L+, so "Hello" stops before the next
	 *    uppercase letter; "World" starts a new word.
	 *  - "foo/bar": "/" is not a letter, digit or newline, so alt 1 takes it as
	 *    the optional one-character prefix of "bar" ("/bar"); alt 4 only sees
	 *    a "/" that no word follows.
	 *  - "\n\n  x": alt 5 stops after the last newline of the whitespace run;
	 *    of the remaining two spaces, alt 6 leaves the last one for " x". */
	CHECK_CHUNKS("Hello world! It's 2026, isn't it? HelloWorld 12345 foo/bar\n\n  x",
		     "Hello", " world", "!", " It's", " ", "202", "6", ",", " isn't", " it", "?",
		     " Hello", "World", " ", "123", "45", " foo", "/bar", "\n\n", " ", " x");

	/* Uppercase run followed by lowercase stays together (U* L+). */
	CHECK_CHUNKS("ABCdef", "ABCdef");
	/* No lowercase at all: alt 2 takes the whole uppercase run. */
	CHECK_CHUNKS("ABC DEF", "ABC", " DEF");
	CHECK_CHUNKS("HTTPServer", "HTTPServer");
	CHECK_CHUNKS("x1y22z333w4444", "x", "1", "y", "22", "z", "333", "w", "444", "4");
	/* Tab is a valid word prefix. */
	CHECK_CHUNKS("\tfoo", "\tfoo");
}

void test_o200k_pretokenizer_contractions_and_whitespace()
{
	/* Contractions are case-insensitive and attach to the preceding word. */
	CHECK_CHUNKS("I'LL You'RE he'S we'VE they'D I'M don't",
		     "I'LL", " You'RE", " he'S", " we'VE", " they'D", " I'M", " don't");
	/* A quote with no word before it is punctuation; the word after is separate
	 * from a preceding space-quote pair. */
	CHECK_CHUNKS(" 'LL x", " '", "LL", " x");
	/* Punctuation absorbs trailing CR/LF and '/'. */
	CHECK_CHUNKS("!?\n\nx", "!?\n\n", "x");
	CHECK_CHUNKS("a//b", "a", "//", "b");
	CHECK_CHUNKS("a// b", "a", "//", " b");
	CHECK_CHUNKS("a/", "a", "/");
	CHECK_CHUNKS("ok.\r\nnext", "ok", ".\r\n", "next");
	/* Whitespace runs. */
	CHECK_CHUNKS("a \r\n b", "a", " \r\n", " b");
	CHECK_CHUNKS("a   b", "a", "  ", " b");
	CHECK_CHUNKS("a   ", "a", "   ");
	CHECK_CHUNKS("a \n", "a", " \n");
	CHECK_CHUNKS("\n\n\n", "\n\n\n");
	CHECK_CHUNKS("", );
}

void test_o200k_pretokenizer_non_ascii()
{
	/* Non-ASCII codepoints are letters in both case classes. */
	CHECK_CHUNKS("caf\xc3\xa9 na\xc3\xafve", "caf\xc3\xa9", " na\xc3\xafve");
	CHECK_CHUNKS("\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e x", "\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e", " x");
	/* U* backs off to the last non-ASCII letter, which L+ takes alone; the
	 * trailing uppercase ASCII letter starts a fresh word. */
	CHECK_CHUNKS("\xc3\xa9" "A", "\xc3\xa9", "A");
	CHECK_CHUNKS("A\xc3\xa9" "B", "A\xc3\xa9", "B");
	/* An invalid UTF-8 byte is a plain non-letter: like any punctuation it can
	 * be the optional one-character prefix of the following word. */
	CHECK_CHUNKS("a\xff" "b", "a", "\xff" "b");
}

/* Token layout shared by the inkling2 tokenizer tests: ids 0..255 are the
 * GPT-2 byte alphabet (id == byte value), followed by the entries below. */
struct Inkling2Vocab {
	std::vector<std::string> tokens;
	std::vector<int32_t>     types;
	std::vector<std::string> merges;
	int32_t id_hello = -1;
	int32_t id_wo    = -1;
	int32_t id_eot = -1, id_user = -1, id_model = -1, id_system = -1, id_tool = -1;
	int32_t id_text = -1, id_sampling_end = -1, id_end = -1;

	Inkling2Vocab()
	{
		for (uint32_t b = 0; b < 256; b++) {
			tokens.push_back(gpt2_encode_byte(static_cast<uint8_t>(b)));
			types.push_back(1);
		}
		auto add = [&](const std::string &t, int32_t ty) {
			tokens.push_back(t);
			types.push_back(ty);
			return static_cast<int32_t>(tokens.size() - 1);
		};
		id_hello = add("Hello", 1);   /* whole word, deliberately without merges */
		id_wo    = add("wo", 1);
		merges   = {"w o"};
		id_eot   = add("<|endoftext|>", 3);
		id_user  = add("<|message_user|>", 3);
		id_model = add("<|message_model|>", 3);
		id_system = add("<|message_system|>", 3);
		id_tool  = add("<|message_tool|>", 3);
		id_text  = add("<|content_text|>", 3);
		id_sampling_end = add("<|content_model_end_sampling|>", 3);
		id_end   = add("<|end_message|>", 3);
	}

	std::vector<uint8_t> build_gguf(const char *pre) const
	{
		GgufBuilder b(3, 32);
		b.add_string("general.architecture", "inkling2_loop");
		b.add_string("tokenizer.ggml.model", "gpt2");
		b.add_string("tokenizer.ggml.pre", pre);
		b.add_string_array("tokenizer.ggml.tokens", tokens);
		b.add_i32_array("tokenizer.ggml.token_type", types);
		b.add_string_array("tokenizer.ggml.merges", merges);
		b.add_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(id_sampling_end));
		b.add_bool("tokenizer.ggml.add_bos_token", false);
		return b.build();
	}
};

std::vector<int32_t> byte_ids(const std::string &s)
{
	std::vector<int32_t> ids;
	for (unsigned char c : s)
		ids.push_back(static_cast<int32_t>(c));
	return ids;
}

void append_ids(std::vector<int32_t> &dst, const std::vector<int32_t> &src)
{
	dst.insert(dst.end(), src.begin(), src.end());
}

void test_inkling2_ignore_merges()
{
	Inkling2Vocab v;
	std::string err;

	{
		TempFile tf;
		CHECK(tf.write_all(v.build_gguf("inkling2")));
		cinder::GgufFile gguf;
		CHECK_EQ(gguf.open(tf.path, &err), 0);
		cinder::Tokenizer tok;
		CHECK_EQ(tok.load_from_gguf(gguf, &err), 0);

		/* Whole pre-token present in the vocab: emitted directly even though no
		 * merge sequence reaches it. */
		CHECK_EQ(tok.encode("Hello", false, false), (std::vector<int32_t>{v.id_hello}));
		/* Not a whole vocab entry: normal BPE ("w o" -> "wo"; "r" stays). */
		CHECK_EQ(tok.encode("wor", false, false), (std::vector<int32_t>{v.id_wo, 'r'}));
		/* The decision is per pre-token, not per string. */
		CHECK_EQ(tok.encode("Hello x", false, false),
			 (std::vector<int32_t>{v.id_hello, ' ', 'x'}));
		CHECK_EQ(tok.decode(tok.encode("Hello wor", false, false)), std::string("Hello wor"));
	}
	{
		/* Same vocab, qwen-style pre: merges alone decide, so "Hello" falls apart. */
		TempFile tf;
		CHECK(tf.write_all(v.build_gguf("qwen2")));
		cinder::GgufFile gguf;
		CHECK_EQ(gguf.open(tf.path, &err), 0);
		cinder::Tokenizer tok;
		CHECK_EQ(tok.load_from_gguf(gguf, &err), 0);
		CHECK_EQ(tok.encode("Hello", false, false), byte_ids("Hello"));
	}
	/* Accepted aliases of the same pre-tokenizer. */
	for (const char *alias : {"gpt-4o", "o200k"}) {
		TempFile tf;
		CHECK(tf.write_all(v.build_gguf(alias)));
		cinder::GgufFile gguf;
		CHECK_EQ(gguf.open(tf.path, &err), 0);
		cinder::Tokenizer tok;
		CHECK_EQ(tok.load_from_gguf(gguf, &err), 0);
		CHECK_EQ(tok.encode("Hello", false, false), (std::vector<int32_t>{v.id_hello}));
	}
}

void test_inkling2_chat_format()
{
	Inkling2Vocab v;
	std::string err;
	TempFile tf;
	CHECK(tf.write_all(v.build_gguf("inkling2")));
	cinder::GgufFile gguf;
	CHECK_EQ(gguf.open(tf.path, &err), 0);
	cinder::Tokenizer tok;
	CHECK_EQ(tok.load_from_gguf(gguf, &err), 0);
	CHECK_EQ(tok.eos_id(), v.id_sampling_end);
	CHECK(tok.is_eos(v.id_sampling_end));
	CHECK(!tok.add_bos_default());

	const cinder::ArchKind arch = cinder::ArchKind::Inkling2Loop;

	/* format_chat_prompt: text form, then its token sequence. */
	const std::string with_sys = tok.format_chat_prompt(arch, "u", "s");
	CHECK_EQ(with_sys,
		 std::string("<|message_system|><|content_text|>s<|end_message|>"
			     "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
			     "<|message_user|><|content_text|>u<|end_message|>"));
	const std::string no_sys = tok.format_chat_prompt(arch, "u");
	CHECK_EQ(no_sys,
		 std::string("<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
			     "<|message_user|><|content_text|>u<|end_message|>"));

	auto msg = [&](int32_t role, const std::string &content) {
		std::vector<int32_t> ids{role, v.id_text};
		append_ids(ids, byte_ids(content));
		ids.push_back(v.id_end);
		return ids;
	};
	const std::string eff09 = "Thinking effort level: 0.9";
	const std::string eff0  = "Thinking effort level: 0";

	std::vector<int32_t> want_prompt;
	append_ids(want_prompt, msg(v.id_system, "s"));
	append_ids(want_prompt, msg(v.id_system, eff09));
	append_ids(want_prompt, msg(v.id_user, "u"));
	CHECK_EQ(tok.encode(with_sys, false, true), want_prompt);

	/* format_messages: system + user + assistant + user, thinking off. */
	const std::vector<cinder::ChatMessage> convo = {
		{"system", "s"}, {"user", "u"}, {"assistant", "a"}, {"user", "v"},
	};
	std::vector<int32_t> want;
	append_ids(want, msg(v.id_system, "s"));
	const uint32_t want_prefix = static_cast<uint32_t>(want.size());
	append_ids(want, msg(v.id_system, eff0));
	append_ids(want, msg(v.id_user, "u"));
	append_ids(want, msg(v.id_model, "a"));
	want.push_back(v.id_sampling_end);
	append_ids(want, msg(v.id_user, "v"));

	for (bool gen_prompt : {false, true}) {
		std::vector<int32_t> ids{12345};
		uint32_t prefix = 99u;
		tok.format_messages(arch, convo, gen_prompt, /*enable_thinking=*/false, ids, &prefix);
		CHECK_EQ(ids, want);
		CHECK_EQ(prefix, want_prefix);
	}

	/* Thinking on switches the effort value only; tool role is rendered. */
	{
		const std::vector<cinder::ChatMessage> m2 = {
			{"user", "u"}, {"tool", "t"},
		};
		std::vector<int32_t> ids;
		uint32_t prefix = 99u;
		tok.format_messages(arch, m2, true, /*enable_thinking=*/true, ids, &prefix);
		std::vector<int32_t> w;
		append_ids(w, msg(v.id_system, eff09));
		append_ids(w, msg(v.id_user, "u"));
		append_ids(w, msg(v.id_tool, "t"));
		CHECK_EQ(ids, w);
		CHECK_EQ(prefix, 0u); /* no leading system message */
	}

	/* Only system messages: the effort message goes last. */
	{
		const std::vector<cinder::ChatMessage> m3 = {{"system", "s"}};
		std::vector<int32_t> ids;
		uint32_t prefix = 99u;
		tok.format_messages(arch, m3, true, /*enable_thinking=*/false, ids, &prefix);
		std::vector<int32_t> w = msg(v.id_system, "s");
		const uint32_t p = static_cast<uint32_t>(w.size());
		append_ids(w, msg(v.id_system, eff0));
		CHECK_EQ(ids, w);
		CHECK_EQ(prefix, p);
	}
}

void test_gguf_9_new_quants_and_golden_hashes()
{
	struct Case {
		cinder::GgmlType type;
		uint32_t         raw_id;
		uint32_t         bs;
		size_t           ts;
		uint64_t         expected_hash;
	};
	const Case cases[] = {
		{cinder::GgmlType::Q4_1,    3u,  32u,  20u, 0xa2feec3b5b38cfe6ull},
		{cinder::GgmlType::MXFP4,   39u, 32u,  17u, 0x2829363bb845d969ull},
		{cinder::GgmlType::IQ2_XXS, 16u, 256u, 66u, 0x918ec303b5a67638ull},
		{cinder::GgmlType::IQ2_XS,  17u, 256u, 74u, 0x336dd9e975184d00ull},
		{cinder::GgmlType::IQ2_S,   22u, 256u, 82u, 0x3527c9acc42aacf6ull},
		{cinder::GgmlType::IQ1_S,   19u, 256u, 50u, 0xfac83b79e3380e33ull},
		{cinder::GgmlType::IQ1_M,   29u, 256u, 56u, 0x0c49c81bfbef1bb5ull},
		{cinder::GgmlType::TQ1_0,   34u, 256u, 54u, 0x7b280de4a1ad15c8ull},
		{cinder::GgmlType::TQ2_0,   35u, 256u, 66u, 0x351d4afb5ef90625ull},
	};

	/* Verify E8M0 half-scale helper boundaries. */
	CHECK(cinder::ggml_e8m0_to_fp32_half(0u) == std::ldexp(1.0f, -128));
	CHECK(cinder::ggml_e8m0_to_fp32_half(1u) == std::ldexp(1.0f, -127));
	CHECK(cinder::ggml_e8m0_to_fp32_half(2u) == std::ldexp(1.0f, -126));
	CHECK(cinder::ggml_e8m0_to_fp32_half(127u) == 0.5f);
	CHECK(cinder::ggml_e8m0_to_fp32_half(128u) == 1.0f);

	const uint16_t kScales[] = {0x3800u, 0xbc00u, 0x3555u, 0x3c00u, 0xb200u, 0x3e00u, 0x2c00u, 0x3a00u};
	constexpr uint32_t kNe0 = 512u;
	std::vector<float> x(kNe0);
	for (uint32_t i = 0u; i < kNe0; i++)
		x[i] = 0.01f * static_cast<float>(static_cast<int>(i % 19u) - 9);

	for (size_t ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
		const Case &c = cases[ci];
		CHECK_EQ(static_cast<uint32_t>(c.type), c.raw_id);
		CHECK(cinder::ggml_type_supported(c.type));
		CHECK_EQ(cinder::ggml_block_size(c.type), c.bs);
		CHECK_EQ(cinder::ggml_type_size(c.type), c.ts);
		CHECK_EQ(cinder::ggml_row_nbytes(c.type, kNe0), (kNe0 / c.bs) * c.ts);
		CHECK_EQ(cinder::ggml_row_nbytes(c.type, c.bs + 1u), 0u);

		const uint32_t nb = kNe0 / c.bs;
		std::vector<uint8_t> bytes(nb * c.ts);
		uint64_t rng = (0xC1D300u + static_cast<uint64_t>(c.type)) ^ 0x9e3779b97f4a7c15ull;
		for (size_t i = 0u; i < bytes.size(); i++) {
			rng ^= rng >> 12;
			rng ^= rng << 25;
			rng ^= rng >> 27;
			bytes[i] = static_cast<uint8_t>((rng * 0x2545f4914f6cdd1dull) >> 56);
		}
		for (uint32_t b = 0u; b < nb; b++) {
			uint8_t *blk = bytes.data() + b * c.ts;
			const uint16_t d = kScales[(b + ci) % 8u];
			const uint16_t m = kScales[(b + ci + 3u) % 8u];
			if (c.type == cinder::GgmlType::Q4_1) {
				cinder::write_u16_le(blk + 0u, d);
				cinder::write_u16_le(blk + 2u, m);
			} else if (c.type == cinder::GgmlType::MXFP4) {
				static const uint8_t exps[8] = {0u, 1u, 2u, 120u, 127u, 128u, 132u, 200u};
				blk[0] = exps[b % 8u];
			} else if (c.type == cinder::GgmlType::TQ1_0) {
				cinder::write_u16_le(blk + 52u, d);
			} else if (c.type == cinder::GgmlType::TQ2_0) {
				cinder::write_u16_le(blk + 64u, d);
			} else if (c.type == cinder::GgmlType::IQ1_M) {
				for (int k = 0; k < 4; k++) {
					uint16_t sw = cinder::read_u16_le(blk + 48u + 2u * k);
					sw = static_cast<uint16_t>((sw & 0x0FFFu) | (((d >> (4 * k)) & 0xFu) << 12));
					cinder::write_u16_le(blk + 48u + 2u * k, sw);
				}
			} else {
				cinder::write_u16_le(blk + 0u, d);
			}
		}

		std::vector<float> out(kNe0, 0.0f);
		cinder::dequantize_row(c.type, bytes.data(), kNe0, out.data());
		const uint64_t got_hash = kiq_fnv1a64(reinterpret_cast<const uint8_t *>(out.data()),
						      out.size() * sizeof(float));
		CHECK_EQ(got_hash, c.expected_hash);

		/* Verify dot_weight_row matches dot(dequant_weight_row, x), unscaled and scaled. */
		cinder::TensorView tv{};
		tv.name   = "w";
		tv.format = cinder::WeightFormat::GgmlBlock;
		tv.type   = c.type;
		tv.ndims  = 2u;
		tv.dims[0] = kNe0;
		tv.dims[1] = 1u;
		tv.data   = bytes.data();
		tv.nbytes = bytes.size();
		cinder::WeightBundle wb = cinder::weight_bundle_from_tensor_view(tv);
		float ref_dot = 0.0f;
		for (uint32_t i = 0u; i < kNe0; i++)
			ref_dot += out[i] * x[i];
		const float got_dot = cinder::dot_weight_row(wb, 0u, x.data(), kNe0);
		const float tol = 1e-4f * std::max(1.0f, std::fabs(ref_dot));
		CHECK(std::fabs(got_dot - ref_dot) <= tol);

		/* Attach 2-plane global scale and verify both dequant_weight_row and dot_weight_row. */
		const float gscale = 0.000125f;
		uint8_t sbytes[4];
		std::memcpy(sbytes, &gscale, 4u);
		wb.n_planes     = 2u;
		wb.format_flags = cinder::kGgmlFlagHasGlobalScale;
		wb.planes[1].data          = sbytes;
		wb.planes[1].nbytes        = 4u;
		wb.planes[1].dtype         = cinder::PlaneDtype::F32;
		wb.planes[1].layout        = cinder::PlaneLayout::InputVec;
		wb.planes[1].row_bytes     = 0u;
		wb.planes[1].expert_stride = 0u;
		tv.bundle = wb;
		CHECK_EQ(cinder::validate_weight_matrix(&tv, kNe0, 1u), 0);
		std::vector<float> sout(kNe0, 0.0f);
		cinder::dequant_weight_row(wb, 0u, kNe0, sout.data());
		for (uint32_t i = 0u; i < kNe0; i++)
			CHECK(std::fabs(sout[i] - out[i] * gscale) <= 1e-6f * std::max(1.0f, std::fabs(out[i] * gscale)));
		const float sdot = cinder::dot_weight_row(wb, 0u, x.data(), kNe0);
		CHECK(std::fabs(sdot - ref_dot * gscale) <= 1e-4f * std::max(1e-6f, std::fabs(ref_dot * gscale)));
	}
}

void test_gguf_companion_scale_and_input_scale()
{
	/* 1. 2-plane GgmlBlock validation, row slicing, and 3D expert slicing (per-expert + shared). */
	{
		constexpr uint64_t K = 64u, R = 4u, E = 3u;
		const size_t rb = cinder::ggml_row_nbytes(cinder::GgmlType::NVFP4, K);
		std::vector<uint8_t> raw(rb * R * E, 0u);
		for (size_t i = 0u; i < raw.size(); i++)
			raw[i] = static_cast<uint8_t>((i * 17u + 3u) & 0x3Fu);
		const float escales[E] = {0.25f, -0.5f, 0.00025f};

		cinder::TensorView t3d{};
		t3d.name   = "blk.0.ffn_gate_exps.weight";
		t3d.format = cinder::WeightFormat::GgmlBlock;
		t3d.type   = cinder::GgmlType::NVFP4;
		t3d.ndims  = 3u;
		t3d.dims[0] = K;
		t3d.dims[1] = R;
		t3d.dims[2] = E;
		t3d.data   = raw.data();
		t3d.nbytes = raw.size();
		t3d.bundle = cinder::weight_bundle_from_tensor_view(t3d);
		t3d.bundle.n_planes                = 2u;
		t3d.bundle.format_flags            = cinder::kGgmlFlagHasGlobalScale;
		t3d.bundle.planes[1].data          = reinterpret_cast<const uint8_t *>(escales);
		t3d.bundle.planes[1].nbytes        = sizeof(escales);
		t3d.bundle.planes[1].dtype         = cinder::PlaneDtype::F32;
		t3d.bundle.planes[1].layout        = cinder::PlaneLayout::InputVec;
		t3d.bundle.planes[1].expert_stride = 4u;

		CHECK_EQ(cinder::validate_weight_expert(&t3d, K, R, E), 0);
		CHECK_EQ(t3d.total_nbytes(), static_cast<uint64_t>(raw.size() + sizeof(escales)));

		/* Malformed plane 1 variants must fail validation. */
		cinder::TensorView bad = t3d;
		bad.bundle.format_flags = 0u; /* n_planes==2 without flag */
		CHECK_EQ(cinder::validate_weight_expert(&bad, K, R, E), -EINVAL);
		bad = t3d;
		bad.bundle.format_flags = 1u << 7; /* unknown flag */
		CHECK_EQ(cinder::validate_weight_expert(&bad, K, R, E), -EINVAL);
		bad = t3d;
		bad.bundle.planes[1].layout = cinder::PlaneLayout::RowMajor;
		CHECK_EQ(cinder::validate_weight_expert(&bad, K, R, E), -EINVAL);
		const float nan_s[E] = {1.0f, std::numeric_limits<float>::quiet_NaN(), 1.0f};
		bad = t3d;
		bad.bundle.planes[1].data = reinterpret_cast<const uint8_t *>(nan_s);
		CHECK_EQ(cinder::validate_weight_expert(&bad, K, R, E), -EINVAL);

		/* Expert slice + row slice preserve exact per-expert scale. */
		cinder::TensorView exp1{};
		CHECK_EQ(cinder::slice_weight_expert_2d(t3d, 1u, 1u, 2u, exp1), 0);
		CHECK_EQ(exp1.bundle.n_planes, 2u);
		CHECK_EQ(exp1.bundle.planes[1].nbytes, 4u);
		CHECK_EQ(exp1.bundle.planes[1].expert_stride, 0u);
		float got_s = 0.0f;
		std::memcpy(&got_s, exp1.bundle.planes[1].data, 4u);
		CHECK(got_s == escales[1]);

		cinder::TensorView sub{};
		CHECK_EQ(cinder::slice_weight_rows(exp1, 1u, 1u, sub), 0);
		CHECK_EQ(sub.bundle.n_planes, 2u);
		std::memcpy(&got_s, sub.bundle.planes[1].data, 4u);
		CHECK(got_s == escales[1]);

		/* load_weight_f32 on scaled 3D expert stack applies each expert's distinct scale. */
		std::vector<float> full_f32;
		CHECK_EQ(cinder::load_weight_f32(&t3d, full_f32), 0);
		CHECK_EQ(full_f32.size(), static_cast<size_t>(K * R * E));
		std::vector<float> row_ref(K, 0.0f);
		cinder::dequant_weight_row(exp1.bundle, 0u, K, row_ref.data());
		for (uint64_t i = 0u; i < K; i++)
			CHECK(full_f32[(1u * R + 1u) * K + i] == row_ref[i]);
	}

	/* 2. Synthetic Llama GGUF with NVFP4 + F32 .scale + F16 .scale + valid .input_scale. */
	{
		GgufBuilder b;
		b.add_string("general.architecture", "llama");
		b.add_u32("llama.block_count", 1u);
		b.add_u32("llama.embedding_length", 64u);
		b.add_u32("llama.feed_forward_length", 64u);
		b.add_u32("llama.attention.head_count", 2u);
		b.add_u32("llama.attention.head_count_kv", 2u);
		b.add_u32("llama.context_length", 32u);
		b.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);

		std::vector<uint8_t> nv_w(36u * 64u, 0x24u);
		for (size_t i = 0u; i < 64u; i++) {
			nv_w[i * 36u + 0u] = 0x38u;
			nv_w[i * 36u + 1u] = 0x38u;
			nv_w[i * 36u + 2u] = 0x38u;
			nv_w[i * 36u + 3u] = 0x38u;
		}
		const float f32_scale = 0.25f;
		std::vector<uint8_t> f32_scale_bytes(4u);
		std::memcpy(f32_scale_bytes.data(), &f32_scale, 4u);

		const uint16_t f16_scale = cinder::f32_to_f16(0.5f);
		std::vector<uint8_t> f16_scale_bytes(2u);
		cinder::write_u16_le(f16_scale_bytes.data(), f16_scale);

		const float in_scale = 12.5f;
		std::vector<uint8_t> in_scale_bytes(4u);
		std::memcpy(in_scale_bytes.data(), &in_scale, 4u);

		b.add_tensor_bytes("token_embd.weight", cinder::GgmlType::F32, {64u, 8u},
				   std::vector<uint8_t>(64u * 8u * 4u, 0u));
		b.add_tensor_bytes("blk.0.attn_q.weight", cinder::GgmlType::NVFP4, {64u, 64u}, nv_w);
		b.add_tensor_bytes("blk.0.attn_q.scale", cinder::GgmlType::F32, {1u}, f32_scale_bytes);
		b.add_tensor_bytes("blk.0.attn_q.input_scale", cinder::GgmlType::F32, {1u}, in_scale_bytes);
		b.add_tensor_bytes("blk.0.attn_k.weight", cinder::GgmlType::NVFP4, {64u, 64u}, nv_w);
		b.add_tensor_bytes("blk.0.attn_k.scale", cinder::GgmlType::F16, {1u}, f16_scale_bytes);

		/* Also verify per_layer_token_embd.weight keeps its architectural scale unattached. */
		b.add_tensor_bytes("per_layer_token_embd.weight", cinder::GgmlType::NVFP4, {64u, 8u},
				   std::vector<uint8_t>(36u * 8u, 0x24u));
		b.add_tensor_bytes("per_layer_token_embd.scale", cinder::GgmlType::F32, {1u}, f32_scale_bytes);

		TempFile tf;
		CHECK(tf.write_all(b.build()));
		cinder::GgufFile gguf;
		std::string err;
		CHECK_EQ(gguf.open(tf.path, &err), 0);
		cinder::ModelConfig cfg;
		CHECK_EQ(gguf.parse_model_config(cfg, &err), 0);

		const cinder::TensorView *wq = gguf.find_tensor("blk.0.attn_q.weight");
		CHECK(wq != nullptr);
		CHECK_EQ(wq->bundle.n_planes, 2u);
		CHECK(cinder::ggml_has_global_scale(wq->bundle.format_flags));
		CHECK(wq->bundle.materialized);

		/* ADR-0002 Invariant 3: materialize_tensor() fails fast with -ENOTSUP on 2-plane tensors. */
		std::vector<uint8_t> sc;
		const uint8_t *ptr = nullptr;
		size_t nb = 0u;
		CHECK_EQ(gguf.materialize_tensor(*wq, sc, &ptr, &nb, &err), -ENOTSUP);

		std::vector<std::vector<uint8_t>> pscratch;
		cinder::WeightBundle wqb{};
		CHECK_EQ(gguf.materialize_bundle(*wq, pscratch, wqb, &err), 0);
		CHECK(wqb.materialized);
		CHECK(pscratch.empty()); /* F32 scale is zero-copy */
		float s0 = 0.0f;
		std::memcpy(&s0, wqb.planes[1].data, 4u);
		CHECK(s0 == 0.25f);

		/* F16 scale companion materializes via scratch conversion to F32. */
		const cinder::TensorView *wk = gguf.find_tensor("blk.0.attn_k.weight");
		CHECK(wk != nullptr);
		CHECK_EQ(wk->bundle.n_planes, 2u);
		CHECK(!wk->bundle.materialized);
		cinder::WeightBundle wkb{};
		CHECK_EQ(gguf.materialize_bundle(*wk, pscratch, wkb, &err), 0);
		CHECK(wkb.materialized);
		CHECK_EQ(pscratch.size(), 1u);
		std::memcpy(&s0, wkb.planes[1].data, 4u);
		CHECK(s0 == 0.5f);

		/* PLE table excludes architectural .scale from plane 1 attachment. */
		const cinder::TensorView *ple = gguf.find_tensor("per_layer_token_embd.weight");
		CHECK(ple != nullptr);
		CHECK_EQ(ple->bundle.n_planes, 0u);
	}

	/* 3. Negative checks: non-positive input_scale and orphan output.scale rejected. */
	{
		GgufBuilder b;
		b.add_string("general.architecture", "llama");
		b.add_u32("llama.block_count", 1u);
		b.add_u32("llama.embedding_length", 64u);
		b.add_u32("llama.feed_forward_length", 64u);
		b.add_u32("llama.attention.head_count", 2u);
		b.add_u32("llama.attention.head_count_kv", 2u);
		b.add_u32("llama.context_length", 32u);
		b.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
		const float bad_in = 0.0f;
		std::vector<uint8_t> bad_in_bytes(4u);
		std::memcpy(bad_in_bytes.data(), &bad_in, 4u);
		b.add_tensor_bytes("blk.0.attn_q.weight", cinder::GgmlType::NVFP4, {64u, 64u},
				   std::vector<uint8_t>(36u * 64u, 0x10u));
		b.add_tensor_bytes("blk.0.attn_q.input_scale", cinder::GgmlType::F32, {1u}, bad_in_bytes);
		TempFile tf;
		CHECK(tf.write_all(b.build()));
		cinder::GgufFile gguf;
		std::string err;
		CHECK_EQ(gguf.open(tf.path, &err), -EINVAL);
	}
	{
		GgufBuilder b;
		b.add_string("general.architecture", "llama");
		b.add_u32("llama.block_count", 1u);
		b.add_u32("llama.embedding_length", 64u);
		b.add_u32("llama.feed_forward_length", 64u);
		b.add_u32("llama.attention.head_count", 2u);
		b.add_u32("llama.attention.head_count_kv", 2u);
		b.add_u32("llama.context_length", 32u);
		b.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
		const float s = 0.5f;
		std::vector<uint8_t> sb(4u);
		std::memcpy(sb.data(), &s, 4u);
		/* Orphan output.scale without output.weight (tied LM head) must be rejected. */
		b.add_tensor_bytes("token_embd.weight", cinder::GgmlType::F32, {64u, 8u},
				   std::vector<uint8_t>(64u * 8u * 4u, 0u));
		b.add_tensor_bytes("output.scale", cinder::GgmlType::F32, {1u}, sb);
		TempFile tf;
		CHECK(tf.write_all(b.build()));
		cinder::GgufFile gguf;
		std::string err;
		CHECK_EQ(gguf.open(tf.path, &err), 0);
		cinder::ModelConfig cfg;
		CHECK_EQ(gguf.parse_model_config(cfg, &err), -ENOTSUP);
	}
	/* Round 1 regressions:
	 * (1) load_tensor_f32 / load_conv1d_weight_f32 apply 2-plane companion .scale and reject unmaterialized scales.
	 * (2) Unhandled top-level 1D .scale (e.g., token_embd_norm.scale) and PLE .input_scale are rejected (-ENOTSUP).
	 * (3) Inkling 2 expert .scale with NaN fails fast in GgufFile::open() (-EINVAL). */
	{
		GgufBuilder b;
		b.add_string("general.architecture", "llama");
		const float conv_vals[8] = {1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f, 7.0f, -8.0f};
		std::vector<uint8_t> cb(sizeof(conv_vals));
		std::memcpy(cb.data(), conv_vals, sizeof(conv_vals));
		const float s = 0.25f;
		std::vector<uint8_t> sb(4u);
		std::memcpy(sb.data(), &s, 4u);
		b.add_tensor_bytes("blk.0.ssm_conv1d.weight", cinder::GgmlType::F32, {4u, 2u}, cb);
		b.add_tensor_bytes("blk.0.ssm_conv1d.scale", cinder::GgmlType::F32, {1u}, sb);
		std::vector<uint8_t> s_f16(2u);
		cinder::write_u16_le(s_f16.data(), cinder::f32_to_f16(0.5f));
		b.add_tensor_bytes("blk.0.ple_conv1d.weight", cinder::GgmlType::F32, {4u, 2u}, cb);
		b.add_tensor_bytes("blk.0.ple_conv1d.scale", cinder::GgmlType::F16, {1u}, s_f16);
		TempFile tf;
		CHECK(tf.write_all(b.build()));
		cinder::GgufFile gguf;
		std::string err;
		CHECK_EQ(gguf.open(tf.path, &err), 0);
		const cinder::TensorView *c0 = gguf.find_tensor("blk.0.ssm_conv1d.weight");
		CHECK(c0 != nullptr && c0->bundle.n_planes == 2u);
		std::vector<float> loaded;
		CHECK_EQ(cinder::load_conv1d_weight_f32(c0, 4u, 2u, loaded), 0);
		CHECK_EQ(loaded.size(), 8u);
		for (size_t i = 0u; i < 8u; i++)
			CHECK(std::fabs(loaded[i] - conv_vals[i] * s) < 1e-6f);
		const cinder::TensorView *c1 = gguf.find_tensor("blk.0.ple_conv1d.weight");
		CHECK(c1 != nullptr && !c1->bundle.materialized);
		CHECK_EQ(cinder::load_tensor_f32(c1, loaded), -EINVAL);
	}
	{
		GgufBuilder b;
		b.add_string("general.architecture", "llama");
		b.add_u32("llama.block_count", 1u);
		b.add_u32("llama.embedding_length", 64u);
		b.add_u32("llama.feed_forward_length", 64u);
		b.add_u32("llama.attention.head_count", 2u);
		b.add_u32("llama.attention.head_count_kv", 2u);
		b.add_u32("llama.context_length", 32u);
		b.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
		const float s = 0.5f;
		std::vector<uint8_t> sb(4u);
		std::memcpy(sb.data(), &s, 4u);
		b.add_tensor_bytes("token_embd.weight", cinder::GgmlType::F32, {64u, 8u},
				   std::vector<uint8_t>(64u * 8u * 4u, 0u));
		b.add_tensor_bytes("token_embd_norm.weight", cinder::GgmlType::F32, {64u},
				   std::vector<uint8_t>(64u * 4u, 0u));
		b.add_tensor_bytes("token_embd_norm.scale", cinder::GgmlType::F32, {1u}, sb);
		TempFile tf;
		CHECK(tf.write_all(b.build()));
		cinder::GgufFile gguf;
		std::string err;
		CHECK_EQ(gguf.open(tf.path, &err), 0);
		cinder::ModelConfig cfg;
		CHECK_EQ(gguf.parse_model_config(cfg, &err), -ENOTSUP);
	}
	{
		GgufBuilder b;
		b.add_string("general.architecture", "llama");
		b.add_u32("llama.block_count", 1u);
		b.add_u32("llama.embedding_length", 64u);
		b.add_u32("llama.feed_forward_length", 64u);
		b.add_u32("llama.attention.head_count", 2u);
		b.add_u32("llama.attention.head_count_kv", 2u);
		b.add_u32("llama.context_length", 32u);
		b.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
		const float s = 0.5f;
		std::vector<uint8_t> sb(4u);
		std::memcpy(sb.data(), &s, 4u);
		b.add_tensor_bytes("token_embd.weight", cinder::GgmlType::F32, {64u, 8u},
				   std::vector<uint8_t>(64u * 8u * 4u, 0u));
		b.add_tensor_bytes("per_layer_token_embd.weight", cinder::GgmlType::F32, {64u, 8u},
				   std::vector<uint8_t>(64u * 8u * 4u, 0u));
		b.add_tensor_bytes("per_layer_token_embd.input_scale", cinder::GgmlType::F32, {1u}, sb);
		TempFile tf;
		CHECK(tf.write_all(b.build()));
		cinder::GgufFile gguf;
		std::string err;
		CHECK_EQ(gguf.open(tf.path, &err), 0);
		cinder::ModelConfig cfg;
		CHECK_EQ(gguf.parse_model_config(cfg, &err), -ENOTSUP);
	}
	{
		GgufBuilder b;
		b.add_string("general.architecture", "inkling2_loop");
		const float bad_scales[2] = {1.0f, std::numeric_limits<float>::quiet_NaN()};
		std::vector<uint8_t> sb(sizeof(bad_scales));
		std::memcpy(sb.data(), bad_scales, sizeof(bad_scales));
		b.add_tensor_bytes("blk.0.ffn_gate_up_exps.weight", cinder::GgmlType::F32, {32u, 16u, 2u},
				   std::vector<uint8_t>(32u * 16u * 2u * 4u, 0u));
		b.add_tensor_bytes("blk.0.ffn_gate_up_exps.scale", cinder::GgmlType::F32, {2u}, sb);
		TempFile tf;
		CHECK(tf.write_all(b.build()));
		cinder::GgufFile gguf;
		std::string err;
		CHECK_EQ(gguf.open(tf.path, &err), -EINVAL);
	}
}

} /* namespace */

int main()
{
	test_qwen3_gguf_and_all_quants();
	test_qwen35_hybrid_config();
	test_corrupt_and_truncated_gguf();
	test_gpt2_bpe_tokenizer();
	test_sentencepiece_tokenizer();
	test_tokenizer_bos_and_unk_and_long_bpe();
	test_multi_shard_gguf();
	test_all_11_quant_types();
	test_qwen35moe_with_mtp();
	test_qwen4exp_multishard_config();
	test_multi_shard_mixed_alignment();
	test_stage2b2_dequant_known_vectors();
	test_metadata_overflow_bounds();
	test_nvfp4_type_contract();
	test_nvfp4_ue4m3_scale_decode();
	test_nvfp4_dequant_exact_values();
	test_nvfp4_quant_format_matrix();
	test_nvfp4_gguf_tensor_parse();
	test_kiq_type_contract();
	test_kiq_codebooks_match_upstream();
	test_kiq_golden_blocks();
	test_kiq_matches_reference_formulas();
	test_kiq_quant_format_matrix();
	test_kiq_gguf_tensor_parse();
	test_kiq_cpu_e2e_parity();
	test_o200k_pretokenizer_ascii();
	test_o200k_pretokenizer_contractions_and_whitespace();
	test_o200k_pretokenizer_non_ascii();
	test_inkling2_ignore_merges();
	test_inkling2_chat_format();
	test_gguf_9_new_quants_and_golden_hashes();
	test_gguf_companion_scale_and_input_scale();

	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_gguf: %d FAILED\n", g_failures);
		return 1;
	}
	std::printf("test_engine_gguf: ALL TESTS PASSED\n");
	return 0;
}
