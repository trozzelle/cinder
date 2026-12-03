/*
 * Cinder Stage 2b.1 / 2b.2: tests/test_engine_gguf.cpp
 *
 * Offline unit & ASan/UBSan test suite for engine/gguf.cpp and
 * engine/tokenizer.cpp using an in-process synthetic GGUF v2/v3 writer.
 */
#include "ggml_dequant.h"
#include "gguf.h"
#include "model_config.h"
#include "quant_format.h"
#include "tokenizer.h"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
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

	/* 9. Unsupported model quant type (Q2_K = 10) caught in parse_model_config */
	{
		GgufBuilder b(3, 32);
		b.add_string("general.architecture", "llama");
		b.add_u32("llama.block_count", 1);
		b.add_u32("llama.embedding_length", 256);
		b.add_u32("llama.feed_forward_length", 512);
		b.add_u32("llama.attention.head_count", 4);
		b.add_tensor("token_embd.weight", cinder::GgmlType::F16, {256, 16});
		/* Q2_K (raw_type=10): block_size=256, type_size=84 */
		b.add_raw_tensor("blk.0.attn_q.weight", 10u, {256, 256}, 84u, 0x77);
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

	/* NVFP4 scale companions are only applied by the inkling2_loop loader. */
	cinder::ModelConfig cfg;
	CHECK_EQ(gguf.parse_model_config(cfg, &err), -ENOTSUP);
	CHECK(err.find("NVFP4") != std::string::npos);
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
	test_o200k_pretokenizer_ascii();
	test_o200k_pretokenizer_contractions_and_whitespace();
	test_o200k_pretokenizer_non_ascii();
	test_inkling2_ignore_merges();
	test_inkling2_chat_format();

	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_gguf: %d FAILED\n", g_failures);
		return 1;
	}
	std::printf("test_engine_gguf: ALL TESTS PASSED\n");
	return 0;
}
