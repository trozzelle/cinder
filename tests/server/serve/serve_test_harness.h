#pragma once

#include "base/json.h"
#include "core/model_config.h"
#include "runtime/scheduler/scheduler.h"
#include "server/server.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cinder::serve_test
{

extern int g_fails;

struct SfT {
	std::string name, dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> bytes;
};

struct RunCapture {
	RunStats stats;
	std::vector<std::pair<int32_t, std::string>> pieces;
	std::vector<TokenLogprob> lps;
	std::vector<int32_t> lp_tokens;
	std::string text;
	std::vector<int> order;
	bool done = false;
	int rc = -1;
	std::string err;
};

struct ScriptedServer {
	CinderServer srv;
	uint16_t port = 0u;
};

uint16_t f32_to_bf16(float f);
void write_text(const std::filesystem::path &p, const std::string &s);
void add_bf16(std::vector<SfT> &v, const std::string &name, const std::vector<uint64_t> &shape,
              const std::vector<float> &vals);
void add_f32(std::vector<SfT> &v, const std::string &name, const std::vector<uint64_t> &shape,
             const std::vector<float> &vals);
void write_sf(const std::filesystem::path &p, const std::vector<SfT> &ts);

std::string gpt2_spell(std::string_view s);
const std::vector<std::string> &json_vocab_pieces();
uint32_t json_vocab_size();
void write_json_tokenizer(const std::filesystem::path &dir,
                          const std::vector<std::string> &pieces = json_vocab_pieces());

void create_tiny_qwen35_dir(const std::filesystem::path &dir, bool json_vocab = false);
void create_tiny_qwen3_dir(const std::filesystem::path &dir, bool force_eos_on_second_step = false,
                           bool json_vocab = false);
void create_tiny_qwen35_mtp_dir(const std::filesystem::path &dir, bool json_vocab = false);
bool create_scripted_qwen3_dir(const std::filesystem::path &dir,
                               const std::vector<std::string> &script,
                               const std::vector<std::string> &extra_pieces = {});
bool start_scripted_server(ScriptedServer &s, const std::filesystem::path &dir, const char *alias,
                           const std::vector<std::string> &script,
                           const std::vector<std::string> &extra_pieces = {});

ServerOptions constrained_server_opts(const std::filesystem::path &dir, const char *alias);
EngineOptions constrained_mtp_options(const std::filesystem::path &mtp_dir);
bool is_valid_utf8(std::string_view s);

bool submit_captured(DualGpuEngine &eng, GenerateRequest req, RunCapture &cap);
bool drive_captured(DualGpuEngine &eng, std::initializer_list<RunCapture *> caps);
bool run_captured(DualGpuEngine &eng, GenerateRequest req, RunCapture &cap);
EngineOptions sampling_engine_opts(const std::filesystem::path &dir, ExecMode mode);

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b);
double vec_l2(const std::vector<float> &v);
float bf16_to_f32(uint16_t b);

} /* namespace cinder::serve_test */

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__,             \
			             std::string(msg).c_str());                                    \
			::cinder::serve_test::g_fails++;                                           \
			return;                                                                    \
		}                                                                                  \
	} while (0)
