/*
 * Cinder CLI unit tests: tests/test_cinder_models_chat.cpp
 *
 * Offline, zero-GPU verification of Hugging Face tree JSON parsing,
 * MLX / single-GGUF / multi-shard GGUF file selection, local model cache
 * listing/resolution/removal (with path-traversal and symlink guards),
 * chat CLI argument parsing, SSE streaming parser, and loopback POSIX-socket
 * HTTP/1.1 + chunked SSE client helpers, FP4/FP8/EXL3/CT weight-format
 * detection for pulled safetensors repos, and chat --json-schema / --tools /
 * --tool-choice / --stats request wiring.
 */

#include "cli/cinder_chat.h"
#include "cli/cinder_models.h"
#include "base/json.h"

#include <arpa/inet.h>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <netinet/in.h>
#include <poll.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <vector>

/* Defined in src/cli/cinder_models.cpp; not part of the public CLI header. */
namespace cinder::cli {
std::string resolve_hf_token(const std::string &cli_token);
}

using namespace cinder::cli;

namespace {

std::string make_temp_dir(const char *tag)
{
	std::string tmpl = std::string("/tmp/cinder_mc_test_") + tag + "_XXXXXX";
	std::vector<char> buf(tmpl.begin(), tmpl.end());
	buf.push_back('\0');
	char *res = ::mkdtemp(buf.data());
	assert(res != nullptr);
	return std::string(res);
}

void rm_rf(const std::string &path)
{
	if (path.empty() || path == "/" || path.rfind("/tmp/cinder_mc_test_", 0u) != 0u)
		return;
	std::string cmd = "rm -rf '" + path + "'";
	int rc = std::system(cmd.c_str());
	(void)rc;
}

void write_file_str(const std::string &path, const std::string &content)
{
	std::ofstream ofs(path, std::ios::out | std::ios::trunc);
	assert(ofs.is_open());
	ofs << content;
	assert(ofs.good());
}

void test_parse_hf_tree_json()
{
	const std::string valid_json = R"([
		{"type":"file","path":"config.json","size":1234},
		{"type":"directory","path":"Q4_K_M","size":0},
		{"type":"file","path":"model.safetensors","size":100,"lfs":{"oid":"ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef0123456789","size":987654321}}
	])";

	std::vector<HfTreeEntry> entries;
	std::string err;
	assert(parse_hf_tree_json(valid_json, entries, &err) == 0);
	assert(entries.size() == 3u);
	assert(entries[0].path == "config.json" && entries[0].type == "file" && entries[0].size == 1234u);
	assert(entries[1].path == "Q4_K_M" && entries[1].type == "directory");
	assert(entries[2].path == "model.safetensors");
	assert(entries[2].lfs_oid == "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789");
	assert(entries[2].size == 100u);

	/* Fallback to lfs.size when top-level size is omitted */
	const std::string lfs_only_size = R"([
		{"type":"file","path":"weights.gguf","lfs":{"oid":"001122","size":4096}}
	])";
	assert(parse_hf_tree_json(lfs_only_size, entries, &err) == 0);
	assert(entries.size() == 1u && entries[0].size == 4096u);

	/* Invalid JSON, non-array root, and path traversal entries must be rejected */
	assert(parse_hf_tree_json("{not valid", entries, &err) == -EINVAL);
	assert(parse_hf_tree_json(R"({"error":"not found"})", entries, &err) == -EINVAL);
	assert(parse_hf_tree_json(R"([{"type":"file","path":"../escape.gguf"}])", entries, &err) == -EINVAL);
	assert(parse_hf_tree_json(R"([{"type":"file","path":"/etc/passwd"}])", entries, &err) == -EINVAL);

	std::printf("  [PASS] HF tree JSON parsing & safety validation\n");
}

void test_select_hf_download_files()
{
	std::string fmt;
	std::vector<HfTreeEntry> files;
	std::vector<std::string> choices;
	std::string err;

	/* 1. MLX / safetensors repository */
	std::vector<HfTreeEntry> mlx_tree = {
		{"README.md", "file", 500, ""},
		{".gitattributes", "file", 100, ""},
		{"config.json", "file", 1200, ""},
		{"generation_config.json", "file", 300, ""},
		{"tokenizer.json", "file", 4000, ""},
		{"tokenizer_config.json", "file", 800, ""},
		{"chat_template.jinja", "file", 600, ""},
		{"model.safetensors.index.json", "file", 900, ""},
		{"model-00002-of-00002.safetensors", "file", 200000, "sha2"},
		{"model-00001-of-00002.safetensors", "file", 200000, "sha1"},
		{"original/consolidated.00.pth", "file", 999999, "sha_ignored"},
	};
	assert(select_hf_download_files(mlx_tree, "", fmt, files, choices, &err) == 0);
	assert(fmt == "mlx");
	assert(choices.empty());
	assert(files.size() == 8u);
	for (const auto &f : files) {
		assert(f.path != "README.md");
		assert(f.path != ".gitattributes");
		assert(f.path.find("original/") == std::string::npos);
	}

	/* 2. Single-file GGUF repo (unambiguous without --file) */
	std::vector<HfTreeEntry> single_gguf = {
		{"README.md", "file", 100, ""},
		{"qwen-0.8b-q4_k_m.gguf", "file", 500000, "sha_gguf"},
	};
	assert(select_hf_download_files(single_gguf, "", fmt, files, choices, &err) == 0);
	assert(fmt == "gguf");
	assert(files.size() == 1u && files[0].path == "qwen-0.8b-q4_k_m.gguf");

	/* 3. Single multi-shard GGUF repo (unambiguous without --file, sorted by shard) */
	std::vector<HfTreeEntry> split_single = {
		{"model-Q4_K_M-00003-of-00003.gguf", "file", 300, "s3"},
		{"model-Q4_K_M-00001-of-00003.gguf", "file", 100, "s1"},
		{"model-Q4_K_M-00002-of-00003.gguf", "file", 200, "s2"},
	};
	assert(select_hf_download_files(split_single, "", fmt, files, choices, &err) == 0);
	assert(fmt == "gguf");
	assert(files.size() == 3u);
	assert(files[0].path == "model-Q4_K_M-00001-of-00003.gguf");
	assert(files[1].path == "model-Q4_K_M-00002-of-00003.gguf");
	assert(files[2].path == "model-Q4_K_M-00003-of-00003.gguf");

	/* 4. Multi-quant GGUF repo: omitted --file returns -EAGAIN with choices */
	std::vector<HfTreeEntry> multi_gguf = {
		{"model-IQ4_K_M.gguf", "file", 111, "siq4"},
		{"model-Q8_0.gguf", "file", 888, "sq8"},
		{"Q4_K_M/model-Q4_K_M-00002-of-00003.gguf", "file", 200, "sq4_2"},
		{"Q4_K_M/model-Q4_K_M-00001-of-00003.gguf", "file", 100, "sq4_1"},
		{"Q4_K_M/model-Q4_K_M-00003-of-00003.gguf", "file", 300, "sq4_3"},
	};
	assert(select_hf_download_files(multi_gguf, "", fmt, files, choices, &err) == -EAGAIN);
	assert(choices.size() == 3u);

	/* 5. Token-delimited --file Q4_K_M picks the 3-shard Q4_K_M bundle without colliding with IQ4_K_M */
	assert(select_hf_download_files(multi_gguf, "Q4_K_M", fmt, files, choices, &err) == 0);
	assert(fmt == "gguf");
	assert(files.size() == 3u);
	assert(files[0].path == "Q4_K_M/model-Q4_K_M-00001-of-00003.gguf");
	assert(files[1].path == "Q4_K_M/model-Q4_K_M-00002-of-00003.gguf");
	assert(files[2].path == "Q4_K_M/model-Q4_K_M-00003-of-00003.gguf");

	/* 6. --file matching shard 1 or stem pulls all shards of that split GGUF */
	assert(select_hf_download_files(multi_gguf, "Q4_K_M/model-Q4_K_M-00001-of-00003.gguf",
					fmt, files, choices, &err) == 0);
	assert(files.size() == 3u);
	assert(select_hf_download_files(multi_gguf, "Q4_K_M/model-Q4_K_M",
					fmt, files, choices, &err) == 0);
	assert(files.size() == 3u);

	/* 7. Glob pattern matching Q8_0 */
	assert(select_hf_download_files(multi_gguf, "*Q8_0*", fmt, files, choices, &err) == 0);
	assert(files.size() == 1u && files[0].path == "model-Q8_0.gguf");

	/* 8. Missing pattern returns -ENOENT */
	assert(select_hf_download_files(multi_gguf, "Q2_K", fmt, files, choices, &err) == -ENOENT);

	/* 9. Unsupported repo returns -ENOENT */
	std::vector<HfTreeEntry> empty_repo = {{"README.md", "file", 50, ""}};
	assert(select_hf_download_files(empty_repo, "", fmt, files, choices, &err) == -ENOENT);

	std::printf("  [PASS] HF download file selection (MLX, single/split/multi-quant GGUF)\n");
}

void test_model_cache_list_resolve_remove()
{
	const std::string tmp = make_temp_dir("cache");
	const std::string models_dir = tmp + "/models";
	const std::string outside_dir = tmp + "/outside_secret";
	assert(::mkdir(models_dir.c_str(), 0755) == 0);
	assert(::mkdir(outside_dir.c_str(), 0755) == 0);
	write_file_str(outside_dir + "/keep.txt", "do not delete");

	/* Local file for direct path resolution */
	const std::string local_gguf = tmp + "/local.gguf";
	write_file_str(local_gguf, "GGUF");

	/* Cached MLX model */
	const std::string mlx_dir = models_dir + "/mlx-community--Qwen3.5-0.8B-4bit";
	assert(::mkdir(mlx_dir.c_str(), 0755) == 0);
	write_file_str(mlx_dir + "/config.json", "{}");
	write_file_str(mlx_dir + "/cinder-model.json",
		       R"({"id":"mlx-community/Qwen3.5-0.8B-4bit","format":"mlx","entry":".","revision":"main","total_bytes":512000,"pulled_at":"2026-12-01T00:00:00Z"})");

	/* Cached GGUF model (nested shard dir) */
	const std::string gguf_dir = models_dir + "/bartowski--Llama-3.2-1B-GGUF--Q4_K_M";
	assert(::mkdir(gguf_dir.c_str(), 0755) == 0);
	assert(::mkdir((gguf_dir + "/Q4_K_M").c_str(), 0755) == 0);
	write_file_str(gguf_dir + "/Q4_K_M/llama-Q4_K_M-00001-of-00002.gguf", "GGUF1");
	write_file_str(gguf_dir + "/cinder-model.json",
		       R"({"id":"bartowski/Llama-3.2-1B-GGUF:Q4_K_M","format":"gguf","entry":"Q4_K_M/llama-Q4_K_M-00001-of-00002.gguf","revision":"main","total_bytes":1024000,"pulled_at":"2026-12-01T00:00:00Z"})");

	/* Partial/incomplete directory without cinder-model.json must be ignored */
	const std::string partial_dir = models_dir + "/incomplete--download";
	assert(::mkdir(partial_dir.c_str(), 0755) == 0);
	write_file_str(partial_dir + "/weights.gguf.part", "partial");

	/* Symlink pointing outside models_dir must not be listed or deleted */
	assert(::symlink(outside_dir.c_str(), (models_dir + "/evil_link").c_str()) == 0);

	/* list_cached_models returns only complete entries, sorted by id */
	const auto listed = list_cached_models(models_dir);
	assert(listed.size() == 2u);
	assert(listed[0].id == "bartowski/Llama-3.2-1B-GGUF:Q4_K_M");
	assert(listed[0].format == "gguf");
	assert(listed[0].entry_path == gguf_dir + "/Q4_K_M/llama-Q4_K_M-00001-of-00002.gguf");
	assert(listed[0].total_bytes == 1024000u);
	assert(listed[1].id == "mlx-community/Qwen3.5-0.8B-4bit");
	assert(listed[1].format == "mlx");
	assert(listed[1].entry_path == mlx_dir);

	/* resolve_model_arg checks local path, exact ID, case-insensitive ID, unambiguous repo prefix */
	assert(resolve_model_arg(local_gguf, models_dir) == local_gguf);
	assert(resolve_model_arg("mlx-community/Qwen3.5-0.8B-4bit", models_dir) == mlx_dir);
	assert(resolve_model_arg("MLX-COMMUNITY/qwen3.5-0.8b-4bit", models_dir) == mlx_dir);
	assert(resolve_model_arg("bartowski/Llama-3.2-1B-GGUF:Q4_K_M", models_dir) == listed[0].entry_path);
	assert(resolve_model_arg("bartowski/Llama-3.2-1B-GGUF", models_dir) == listed[0].entry_path);
	assert(resolve_model_arg("nonexistent/model", models_dir).empty());

	/* Path-traversal and symlink removal attempts must fail safely */
	std::string err;
	assert(remove_cached_model(models_dir, "../outside_secret", &err) == -EINVAL);
	assert(remove_cached_model(models_dir, "..", &err) == -EINVAL);
	assert(remove_cached_model(models_dir, "/tmp", &err) == -EINVAL);
	assert(remove_cached_model(models_dir, "foo/../bar", &err) == -EINVAL);
	assert(remove_cached_model(models_dir, "evil_link", &err) == -ENOENT);
	struct stat st{};
	assert(::stat((outside_dir + "/keep.txt").c_str(), &st) == 0);

	/* Valid removal deletes target and keeps sibling intact */
	assert(remove_cached_model(models_dir, "bartowski/Llama-3.2-1B-GGUF:Q4_K_M", &err) == 0);
	assert(::stat(gguf_dir.c_str(), &st) != 0);
	assert(::stat(mlx_dir.c_str(), &st) == 0);
	assert(list_cached_models(models_dir).size() == 1u);
	assert(remove_cached_model(models_dir, "bartowski/Llama-3.2-1B-GGUF:Q4_K_M", &err) == -ENOENT);

	rm_rf(tmp);
	std::printf("  [PASS] cached model listing, resolution, removal & traversal guards\n");
}

void test_resolve_hf_token_precedence()
{
	const char *const kVars[] = {"HF_TOKEN", "HF_TOKEN_PATH", "HF_HOME", "XDG_CACHE_HOME", "HOME"};
	std::vector<std::pair<std::string, std::string>> saved;
	for (const char *v : kVars) {
		const char *cur = std::getenv(v);
		saved.emplace_back(v, cur ? std::string("1") + cur : std::string("0"));
		::unsetenv(v);
	}

	const std::string tmp = make_temp_dir("hftok");
	auto mk = [&](const std::string &rel) {
		std::string cur = tmp;
		size_t pos = 0u;
		while (true) {
			size_t slash = rel.find('/', pos);
			if (slash == std::string::npos)
				break;
			cur += "/" + rel.substr(pos, slash - pos);
			(void)::mkdir(cur.c_str(), 0755);
			pos = slash + 1u;
		}
		return tmp + "/" + rel;
	};
	write_file_str(mk("home/.cache/huggingface/token"), "tok-home\n");
	write_file_str(mk("xdg/huggingface/token"), "tok-xdg\n");
	write_file_str(mk("hfhome/token"), "  tok-hfhome  \n");
	write_file_str(mk("custom/tokenfile"), "tok-path\n");
	write_file_str(mk("empty/token"), "\n");

	::setenv("HOME", (tmp + "/home").c_str(), 1);
	assert(resolve_hf_token("") == "tok-home");

	::setenv("XDG_CACHE_HOME", (tmp + "/xdg").c_str(), 1);
	assert(resolve_hf_token("") == "tok-xdg");

	::setenv("HF_HOME", (tmp + "/hfhome").c_str(), 1);
	assert(resolve_hf_token("") == "tok-hfhome");

	::setenv("HF_TOKEN_PATH", (tmp + "/custom/tokenfile").c_str(), 1);
	assert(resolve_hf_token("") == "tok-path");

	/* An empty token file falls through to the next location. */
	::setenv("HF_TOKEN_PATH", (tmp + "/empty/token").c_str(), 1);
	assert(resolve_hf_token("") == "tok-hfhome");

	::setenv("HF_TOKEN", "tok-env", 1);
	assert(resolve_hf_token("") == "tok-env");
	assert(resolve_hf_token("  tok-cli ") == "tok-cli");

	for (const auto &kv : saved) {
		if (kv.second[0] == '1')
			::setenv(kv.first.c_str(), kv.second.c_str() + 1, 1);
		else
			::unsetenv(kv.first.c_str());
	}
	rm_rf(tmp);
	std::printf("  [PASS] resolve_hf_token honors HF_TOKEN_PATH, HF_HOME and XDG_CACHE_HOME\n");
}

void test_parse_chat_args()
{
	ChatOptions opts;
	std::string err;

	/* Positional model + flags + serve pass-through after -- */
	assert(parse_chat_args({"mlx-community/Qwen3.5-0.8B-4bit",
				"--system", "Be concise.",
				"--temperature", "0.3",
				"--max-tokens", "256",
				"--show-thinking",
				"--startup-timeout", "45",
				"--",
				"--mode", "layer-split",
				"--split-layer", "20"},
			       opts, err) == 0);
	assert(opts.model == "mlx-community/Qwen3.5-0.8B-4bit");
	assert(opts.url.empty());
	assert(opts.system_prompt == "Be concise.");
	assert(opts.temperature_set && opts.temperature > 0.29f && opts.temperature < 0.31f);
	assert(opts.max_tokens == 256u);
	assert(opts.show_thinking && !opts.no_thinking);
	assert(opts.startup_timeout == 45u);
	assert(opts.serve_args.size() == 4u);
	assert(opts.serve_args[0] == "--mode" && opts.serve_args[3] == "20");

	/* --url attach mode without MODEL + --prompt + --no-thinking */
	assert(parse_chat_args({"--url", "http://127.0.0.1:18080",
				"-p", "Say hello",
				"--no-thinking"},
			       opts, err) == 0);
	assert(opts.url == "http://127.0.0.1:18080");
	assert(opts.model.empty());
	assert(opts.single_prompt == "Say hello");
	assert(opts.no_thinking);

	/* --help succeeds without model/url */
	assert(parse_chat_args({"--help"}, opts, err) == 0);
	assert(opts.help);

	/* Invalid argument combinations */
	assert(parse_chat_args({}, opts, err) == -EINVAL);
	assert(parse_chat_args({"m", "--show-thinking", "--no-thinking"}, opts, err) == -EINVAL);
	assert(parse_chat_args({"m", "--temperature", "2.5"}, opts, err) == -EINVAL);
	assert(parse_chat_args({"m", "--temperature", "-0.1"}, opts, err) == -EINVAL);
	assert(parse_chat_args({"m", "--temperature", "abc"}, opts, err) == -EINVAL);
	assert(parse_chat_args({"m", "--max-tokens", "0"}, opts, err) == -EINVAL);
	assert(parse_chat_args({"m", "--startup-timeout", "0"}, opts, err) == -EINVAL);
	assert(parse_chat_args({"--url", "https://example.com"}, opts, err) == -EINVAL);
	assert(parse_chat_args({"--url", "http://127.0.0.1:99999"}, opts, err) == -EINVAL);
	assert(parse_chat_args({"m", "--bogus-flag"}, opts, err) == -EINVAL);
	assert(parse_chat_args({"m1", "m2"}, opts, err) == -EINVAL);

	std::printf("  [PASS] chat CLI argument parsing & validation\n");
}

void test_sse_stream_parser()
{
	std::string content_acc;
	std::string reasoning_acc;
	SseStreamParser parser;
	parser.on_delta = [&](const std::string &c, const std::string &r) {
		content_acc.append(c);
		reasoning_acc.append(r);
	};

	const std::string full_stream =
		": keep-alive comment\r\n"
		"\r\n"
		"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"reasoning_content\":\"Let me \"}}]}\r\n"
		"\r\n"
		"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think.\"}}]}\n\n"
		"data: {\"choices\":[{\"delta\":{\"content\":\"Hello, \"}}]}\n\n"
		"data: {\"choices\":[{\"delta\":{\"content\":\"world!\"}}]}\n\n"
		"data: [DONE]\n\n"
		"data: {\"choices\":[{\"delta\":{\"content\":\"ignored after done\"}}]}\n\n";

	/* Feed in adversarial 3-byte chunks to stress line reassembly */
	for (size_t i = 0u; i < full_stream.size(); i += 3u) {
		size_t n = std::min<size_t>(3u, full_stream.size() - i);
		parser.feed(std::string_view(full_stream.data() + i, n));
	}

	assert(parser.done);
	assert(reasoning_acc == "Let me think.");
	assert(content_acc == "Hello, world!");

	std::printf("  [PASS] SSE stream parser (content + reasoning_content + split chunks + [DONE])\n");
}

bool send_all_raw(int fd, const std::string &s)
{
	size_t off = 0u;
	while (off < s.size()) {
		ssize_t n = ::send(fd, s.data() + off, s.size() - off, 0);
		if (n <= 0) {
			if (n < 0 && errno == EINTR)
				continue;
			return false;
		}
		off += static_cast<size_t>(n);
	}
	return true;
}

std::string chunk_wrap(const std::string &payload)
{
	char hdr[32];
	std::snprintf(hdr, sizeof(hdr), "%zx\r\n", payload.size());
	return std::string(hdr) + payload + "\r\n";
}

void test_loopback_http_client()
{
	int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
	assert(listen_fd >= 0);
	int one = 1;
	(void)::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

	struct sockaddr_in addr{};
	addr.sin_family      = AF_INET;
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	addr.sin_port        = htons(0);
	assert(::bind(listen_fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0);
	assert(::listen(listen_fd, 8) == 0);

	socklen_t alen = sizeof(addr);
	assert(::getsockname(listen_fd, reinterpret_cast<struct sockaddr *>(&addr), &alen) == 0);
	const uint16_t port = ntohs(addr.sin_port);
	const std::string base = "http://127.0.0.1:" + std::to_string(port);

	std::atomic<bool> stop_server{false};
	std::atomic<int> handled{0};
	std::string captured_post_body;

	std::thread srv([&]() {
		while (!stop_server.load() && handled.load() < 5) {
			int cfd = ::accept(listen_fd, nullptr, nullptr);
			if (cfd < 0) {
				if (errno == EINTR)
					continue;
				break;
			}
			handled.fetch_add(1);

			/* Read HTTP request */
			std::string req;
			char buf[4096];
			size_t header_end = std::string::npos;
			size_t content_len = 0u;
			while (true) {
				ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
				if (n <= 0)
					break;
				req.append(buf, static_cast<size_t>(n));
				if (header_end == std::string::npos) {
					header_end = req.find("\r\n\r\n");
					if (header_end != std::string::npos) {
						std::string hdrs = req.substr(0u, header_end);
						size_t cl = hdrs.find("Content-Length:");
						if (cl != std::string::npos)
							content_len = static_cast<size_t>(std::strtoull(hdrs.c_str() + cl + 15u, nullptr, 10));
					}
				}
				if (header_end != std::string::npos &&
				    req.size() >= header_end + 4u + content_len) {
					break;
				}
			}

			if (req.rfind("GET /health ", 0u) == 0u) {
				const std::string body = R"({"status":"ok"})";
				std::string resp =
					"HTTP/1.1 200 OK\r\n"
					"Content-Type: application/json\r\n"
					"Content-Length: " + std::to_string(body.size()) + "\r\n"
					"Connection: close\r\n\r\n" + body;
				(void)send_all_raw(cfd, resp);
			} else if (req.rfind("GET /v1/models ", 0u) == 0u) {
				const std::string p1 = R"({"object":"list","data":[)";
				const std::string p2 = R"({"id":"test-qwen-0.8b","object":"model"}]})";
				std::string resp =
					"HTTP/1.1 200 OK\r\n"
					"Content-Type: application/json\r\n"
					"Transfer-Encoding: chunked\r\n"
					"Connection: close\r\n\r\n" +
					chunk_wrap(p1) + chunk_wrap(p2) + "0\r\n\r\n";
				(void)send_all_raw(cfd, resp);
			} else if (req.rfind("POST /v1/chat/completions ", 0u) == 0u) {
				captured_post_body = req.substr(header_end + 4u, content_len);
				std::string hdr =
					"HTTP/1.1 200 OK\r\n"
					"Content-Type: text/event-stream\r\n"
					"Transfer-Encoding: chunked\r\n"
					"Connection: close\r\n\r\n";
				(void)send_all_raw(cfd, hdr);
				const std::string sse1 =
					"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"plan\"}}]}\n\n";
				const std::string sse2 =
					"data: {\"choices\":[{\"delta\":{\"content\":\"Hi \"}}]}\n\n";
				const std::string sse3 =
					"data: {\"choices\":[{\"delta\":{\"content\":\"there!\"}}]}\n\ndata: [DONE]\n\n";
				/* Split sse2 mid-line across two HTTP chunks to test incremental chunked + SSE decoding */
				(void)send_all_raw(cfd, chunk_wrap(sse1));
				(void)send_all_raw(cfd, chunk_wrap(sse2.substr(0u, 17u)));
				(void)send_all_raw(cfd, chunk_wrap(sse2.substr(17u)));
				(void)send_all_raw(cfd, chunk_wrap(sse3));
				(void)send_all_raw(cfd, "0\r\n\r\n");
			} else if (req.rfind("POST /v1/error ", 0u) == 0u) {
				const std::string body = R"({"error":{"message":"bad model"}})";
				std::string resp =
					"HTTP/1.1 400 Bad Request\r\n"
					"Content-Type: application/json\r\n"
					"Content-Length: " + std::to_string(body.size()) + "\r\n"
					"Connection: close\r\n\r\n" + body;
				(void)send_all_raw(cfd, resp);
			} else if (req.rfind("POST /v1/slow ", 0u) == 0u) {
				std::string hdr =
					"HTTP/1.1 200 OK\r\n"
					"Content-Type: text/event-stream\r\n"
					"Transfer-Encoding: chunked\r\n"
					"Connection: close\r\n\r\n";
				(void)send_all_raw(cfd, hdr);
				(void)send_all_raw(cfd, chunk_wrap("data: {\"choices\":[{\"delta\":{\"content\":\"part\"}}]}\n\n"));
				/* Hold open briefly so client cancel_flag fires cleanly */
				::usleep(400000);
			}
			::close(cfd);
		}
	});

	/* 1. GET /health (Content-Length) */
	int status = 0;
	std::string body;
	std::string err;
	assert(http_get_json(base + "/health", status, body, &err) == 0);
	assert(status == 200);
	assert(body == R"({"status":"ok"})");

	/* 2. GET /v1/models (Transfer-Encoding: chunked) */
	assert(http_get_json(base + "/v1/models", status, body, &err) == 0);
	assert(status == 200);
	cinder::JsonValue parsed_models;
	assert(cinder::json_parse(body, parsed_models) == 0);
	assert(parsed_models.find("data")->as_array()[0].find("id")->as_string() == "test-qwen-0.8b");

	/* 3. POST /v1/chat/completions (chunked SSE stream) */
	std::string got_content;
	std::string got_reasoning;
	SseStreamParser parser;
	parser.on_delta = [&](const std::string &c, const std::string &r) {
		got_content.append(c);
		got_reasoning.append(r);
	};
	const std::string req_body = R"({"model":"test-qwen-0.8b","messages":[{"role":"user","content":"hi"}],"stream":true})";
	volatile sig_atomic_t cancel = 0;
	assert(http_post_chat_stream(base + "/v1/chat/completions", req_body, parser, &cancel, &err) == 0);
	assert(parser.done);
	assert(got_reasoning == "plan");
	assert(got_content == "Hi there!");

	/* 4. POST /v1/error (HTTP 400 error propagation) */
	SseStreamParser err_parser;
	int erc = http_post_chat_stream(base + "/v1/error", "{}", err_parser, &cancel, &err);
	assert(erc == -EPROTO);
	assert(err.find("400") != std::string::npos);
	assert(err.find("bad model") != std::string::npos);

	/* 5. POST /v1/slow with cancel_flag set from callback */
	volatile sig_atomic_t cancel_slow = 0;
	std::string slow_content;
	SseStreamParser slow_parser;
	slow_parser.on_delta = [&](const std::string &c, const std::string &) {
		slow_content.append(c);
		cancel_slow = 1;
	};
	int crc = http_post_chat_stream(base + "/v1/slow", "{}", slow_parser, &cancel_slow, &err);
	assert(crc == -ECANCELED);
	assert(slow_content == "part");

	stop_server.store(true);
	srv.join();
	::close(listen_fd);

	assert(captured_post_body == req_body);

	/* Malformed negative chunk size (-1) must fail with -EPROTO rather than wrapping ULLONG_MAX */
	{
		int srv_fd = ::socket(AF_INET, SOCK_STREAM, 0);
		assert(srv_fd >= 0);
		int one = 1;
		(void)::setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
		struct sockaddr_in addr{};
		addr.sin_family = AF_INET;
		addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
		addr.sin_port = htons(0);
		assert(::bind(srv_fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0);
		assert(::listen(srv_fd, 4) == 0);
		socklen_t slen = sizeof(addr);
		assert(::getsockname(srv_fd, reinterpret_cast<struct sockaddr *>(&addr), &slen) == 0);
		uint16_t bad_port = ntohs(addr.sin_port);

		std::thread bad_srv([srv_fd]() {
			int cfd = ::accept(srv_fd, nullptr, nullptr);
			if (cfd >= 0) {
				char req[1024];
				(void)::recv(cfd, req, sizeof(req), 0);
				const char *resp = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n-1\r\nabc\r\n0\r\n\r\n";
				(void)::send(cfd, resp, std::strlen(resp), 0);
				::close(cfd);
			}
			::close(srv_fd);
		});

		SseStreamParser bad_parser;
		std::string bad_err;
		int brc = http_post_chat_stream("http://127.0.0.1:" + std::to_string(bad_port) + "/v1/chat/completions",
						"{}", bad_parser, nullptr, &bad_err);
		bad_srv.join();
		assert(brc == -EPROTO);
	}

	std::printf("  [PASS] loopback POSIX-socket HTTP GET/POST chunked SSE client & cancel\n");
}

std::string read_file_str(const std::string &path)
{
	std::ifstream ifs(path);
	std::ostringstream oss;
	oss << ifs.rdbuf();
	return oss.str();
}

/* Run fn with stdout/stderr redirected to temp files; returns fn's result. */
int run_captured(const std::function<int()> &fn, std::string &out, std::string &errs)
{
	const std::string tmp = make_temp_dir("cap");
	std::fflush(stdout);
	std::fflush(stderr);
	int so = ::dup(STDOUT_FILENO);
	int se = ::dup(STDERR_FILENO);
	int fo = ::open((tmp + "/out").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
	int fe = ::open((tmp + "/err").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
	assert(so >= 0 && se >= 0 && fo >= 0 && fe >= 0);
	::dup2(fo, STDOUT_FILENO);
	::dup2(fe, STDERR_FILENO);
	::close(fo);
	::close(fe);
	int rc = fn();
	std::fflush(stdout);
	std::fflush(stderr);
	::dup2(so, STDOUT_FILENO);
	::dup2(se, STDERR_FILENO);
	::close(so);
	::close(se);
	out  = read_file_str(tmp + "/out");
	errs = read_file_str(tmp + "/err");
	rm_rf(tmp);
	return rc;
}

void test_chat_unix_socket_client()
{
	/* --url unix:/path normalizes to http+unix://<pct-encoded path> (no trailing slash). */
	ChatOptions opts;
	std::string err;
	assert(parse_chat_args({"--url", "unix:/tmp/cinder.sock", "-p", "hi"}, opts, err) == 0);
	assert(opts.url == "http+unix://%2Ftmp%2Fcinder.sock");
	assert(parse_chat_args({"--url", "http+unix://%2Ftmp%2Fcinder.sock/", "-p", "hi"}, opts,
	                       err) == 0);
	assert(opts.url == "http+unix://%2Ftmp%2Fcinder.sock");
	assert(parse_chat_args({"--url", "unix:", "-p", "hi"}, opts, err) == -EINVAL);
	assert(parse_chat_args({"--url", "unix:/tmp/a b.sock", "-p", "hi"}, opts, err) == -EINVAL);

	char tmpl[] = "/tmp/cndr_chat_XXXXXX";
	const char *dir = ::mkdtemp(tmpl);
	assert(dir != nullptr);
	const std::string sock_dir = dir;
	const std::string sock_path = sock_dir + "/s.sock";

	int listen_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
	assert(listen_fd >= 0);
	struct sockaddr_un addr = {};
	addr.sun_family = AF_UNIX;
	assert(sock_path.size() < sizeof(addr.sun_path));
	std::strcpy(addr.sun_path, sock_path.c_str());
	assert(::bind(listen_fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0);
	assert(::listen(listen_fd, 4) == 0);

	std::string captured_get;
	std::string captured_post;
	std::thread srv([&]() {
		for (int i = 0; i < 2; ++i) {
			const int cfd = ::accept(listen_fd, nullptr, nullptr);
			if (cfd < 0)
				return;
			std::string req;
			char buf[4096];
			size_t header_end = std::string::npos;
			size_t content_len = 0u;
			while (true) {
				const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
				if (n <= 0)
					break;
				req.append(buf, static_cast<size_t>(n));
				if (header_end == std::string::npos) {
					header_end = req.find("\r\n\r\n");
					if (header_end != std::string::npos) {
						const size_t cl = req.find("Content-Length:");
						if (cl != std::string::npos && cl < header_end)
							content_len =
								static_cast<size_t>(std::strtoull(
									req.c_str() + cl + 15u,
									nullptr, 10));
					}
				}
				if (header_end != std::string::npos &&
				    req.size() >= header_end + 4u + content_len)
					break;
			}
			if (i == 0) {
				captured_get = req;
				const std::string body = R"({"status":"ok"})";
				(void)send_all_raw(cfd, "HTTP/1.1 200 OK\r\nContent-Length: " +
				                                std::to_string(body.size()) +
				                                "\r\nConnection: close\r\n\r\n" +
				                                body);
			} else {
				captured_post = req;
				(void)send_all_raw(
					cfd,
					"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
					"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n");
				(void)send_all_raw(cfd, chunk_wrap("data: "
				                                   "{\"choices\":[{\"delta\":{"
				                                   "\"content\":\"unix ok\"}}]}\n\n"
				                                   "data: [DONE]\n\n"));
				(void)send_all_raw(cfd, "0\r\n\r\n");
			}
			::close(cfd);
		}
	});

	std::string base;
	assert(parse_chat_args({"--url", "unix:" + sock_path, "-p", "hi"}, opts, err) == 0);
	base = opts.url;

	int status = 0;
	std::string body;
	assert(http_get_json(base + "/health", status, body, &err) == 0);
	assert(status == 200);
	assert(body == R"({"status":"ok"})");
	assert(captured_get.rfind("GET /health HTTP/1.1\r\n", 0u) == 0u);
	assert(captured_get.find("Host: localhost\r\n") != std::string::npos);

	std::string content;
	SseStreamParser parser;
	parser.on_delta = [&](const std::string &c, const std::string &) { content.append(c); };
	volatile sig_atomic_t cancel = 0;
	assert(http_post_chat_stream(base + "/v1/chat/completions", R"({"stream":true})", parser,
	                             &cancel, &err) == 0);
	assert(parser.done);
	assert(content == "unix ok");
	assert(captured_post.rfind("POST /v1/chat/completions HTTP/1.1\r\n", 0u) == 0u);

	srv.join();
	::close(listen_fd);
	(void)::unlink(sock_path.c_str());
	(void)::rmdir(sock_dir.c_str());

	/* Nothing listening: connect failure is reported, not hung or crashed. */
	assert(http_get_json(base + "/health", status, body, &err) != 0);
	assert(!err.empty());

	std::printf("  [PASS] chat HTTP client over AF_UNIX (unix:/path normalization)\n");
}

void test_pull_selects_hf_quant_config_and_detects_weight_format()
{
	std::string fmt;
	std::vector<HfTreeEntry> files;
	std::vector<std::string> choices;
	std::string err;

	/* ModelOpt NVFP4 repo: hf_quant_config.json must be downloaded alongside the shards. */
	std::vector<HfTreeEntry> fp4_tree = {
		{"README.md", "file", 500, ""},
		{"config.json", "file", 1200, ""},
		{"hf_quant_config.json", "file", 300, ""},
		{"nested/hf_quant_config.json", "file", 300, ""},
		{"model.safetensors.index.json", "file", 900, ""},
		{"model-00001-of-00002.safetensors", "file", 200000, "sha1"},
		{"model-00002-of-00002.safetensors", "file", 200000, "sha2"},
		{"tokenizer.json", "file", 4000, ""},
	};
	assert(select_hf_download_files(fp4_tree, "", fmt, files, choices, &err) == 0);
	assert(fmt == "mlx");
	bool has_quant_cfg = false;
	for (const auto &f : files) {
		assert(f.path != "nested/hf_quant_config.json");
		if (f.path == "hf_quant_config.json")
			has_quant_cfg = true;
	}
	assert(has_quant_cfg);
	assert(files.size() == 6u);

	/* Standalone quantization_config.json (ExLlamaV3 / ModelOpt) is selected at top level only. */
	std::vector<HfTreeEntry> qcfg_tree = {
		{"config.json", "file", 1200, ""},
		{"quantization_config.json", "file", 200, ""},
		{"nested/quantization_config.json", "file", 200, ""},
		{"model.safetensors", "file", 200000, "sha1"},
	};
	assert(select_hf_download_files(qcfg_tree, "", fmt, files, choices, &err) == 0);
	assert(fmt == "mlx");
	assert(files.size() == 3u);
	bool has_qcfg = false;
	for (const auto &f : files) {
		assert(f.path != "nested/quantization_config.json");
		has_qcfg = has_qcfg || f.path == "quantization_config.json";
	}
	assert(has_qcfg);

	/* Weight-format detection from config.json + hf_quant_config.json. */
	const std::string tmp = make_temp_dir("fmt");
	auto make_model = [&](const char *name, const char *cfg, const char *hfq) {
		const std::string d = tmp + "/" + name;
		assert(::mkdir(d.c_str(), 0755) == 0);
		if (cfg)
			write_file_str(d + "/config.json", cfg);
		if (hfq)
			write_file_str(d + "/hf_quant_config.json", hfq);
		return d;
	};

	const std::string d_nvfp4 = make_model("nvfp4", R"({"model_type":"qwen3"})",
		R"({"producer":{"name":"modelopt","version":"0.33"},"quantization":{"quant_algo":"NVFP4","group_size":16}})");
	const std::string d_modelopt_fp8 = make_model("mofp8", R"({"model_type":"qwen3"})",
		R"({"producer":{"name":"modelopt"},"quantization":{"quant_algo":"FP8"}})");
	const std::string d_modelopt_cfg = make_model("mocfg",
		R"({"quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4"}})", nullptr);
	const std::string d_mxfp4 = make_model("mxfp4",
		R"({"quantization_config":{"quant_method":"mxfp4"}})", nullptr);
	const std::string d_nvfp4_cfg = make_model("nvfp4cfg",
		R"({"quantization_config":{"quant_method":"NVFP4"}})", nullptr);
	const std::string d_fp8 = make_model("fp8",
		R"({"quantization_config":{"quant_method":"fp8","activation_scheme":"dynamic"}})", nullptr);
	const std::string d_exl3 = make_model("exl3",
		R"({"quantization_config":{"quant_method":"exl3","bits":4.0}})", nullptr);
	const std::string d_ct = make_model("ct",
		R"({"quantization_config":{"quant_method":"compressed-tensors","format":"pack-quantized"}})", nullptr);
	const std::string d_mlx = make_model("mlx", R"({"quantization":{"group_size":64,"bits":4}})", nullptr);
	const std::string d_plain = make_model("plain", R"({"model_type":"qwen3"})", nullptr);
	const std::string d_badjson = make_model("badjson", "{not json", "also not json");

	/* Standalone quantization_config.json: top-level method, nested ModelOpt algo, and
	 * a config.json that carries no quantization info. */
	const std::string d_qcfg_exl3 = make_model("qcfgexl3", R"({"model_type":"llama"})", nullptr);
	write_file_str(d_qcfg_exl3 + "/quantization_config.json", R"({"quant_method":"exl3","bits":4.0})");
	const std::string d_qcfg_mo = make_model("qcfgmo", R"({"model_type":"llama"})", nullptr);
	write_file_str(d_qcfg_mo + "/quantization_config.json",
		       R"({"quant_method":"modelopt","quantization":{"quant_algo":"NVFP4"}})");
	const std::string d_qcfg_wrapped = make_model("qcfgwrap", R"({"model_type":"llama"})", nullptr);
	write_file_str(d_qcfg_wrapped + "/quantization_config.json",
		       R"({"quantization_config":{"quant_method":"mxfp4"}})");
	/* text_config.quantization_config, even when root quantization_config names no format. */
	const std::string d_text_cfg = make_model("textcfg",
		R"({"quantization_config":{"modules_to_not_convert":["lm_head"]},)"
		R"("text_config":{"quantization_config":{"quant_method":"fp8"}}})", nullptr);
	const std::string d_text_cfg_q = make_model("textcfgq",
		R"({"text_config":{"quantization":{"quant_method":"nvfp4"}}})", nullptr);
	/* Root "quantization" with quant_method; MLX-style group_size/bits stays MLX. */
	const std::string d_root_quant = make_model("rootquant",
		R"({"quantization":{"quant_method":"mxfp4","group_size":32}})", nullptr);
	/* ModelOpt nested quantization.quant_algo inside config.json's quantization_config. */
	const std::string d_nested_algo = make_model("nestedalgo",
		R"({"quantization_config":{"quant_method":"modelopt","quantization":{"quant_algo":"FP8"}}})", nullptr);
	assert(detect_cached_model_format(d_qcfg_exl3, "mlx") == "EXL3");
	assert(detect_cached_model_format(d_qcfg_mo, "mlx") == "FP4");
	assert(detect_cached_model_format(d_qcfg_wrapped, "mlx") == "FP4");
	assert(detect_cached_model_format(d_text_cfg, "mlx") == "FP8");
	assert(detect_cached_model_format(d_text_cfg_q, "mlx") == "FP4");
	assert(detect_cached_model_format(d_root_quant, "mlx") == "FP4");
	assert(detect_cached_model_format(d_nested_algo, "mlx") == "FP8");

	assert(detect_cached_model_format(d_nvfp4, "mlx") == "FP4");
	assert(detect_cached_model_format(d_modelopt_fp8, "mlx") == "FP8");
	assert(detect_cached_model_format(d_modelopt_cfg, "mlx") == "FP4");
	assert(detect_cached_model_format(d_mxfp4, "mlx") == "FP4");
	assert(detect_cached_model_format(d_nvfp4_cfg, "mlx") == "FP4");
	assert(detect_cached_model_format(d_fp8, "mlx") == "FP8");
	assert(detect_cached_model_format(d_exl3, "mlx") == "EXL3");
	assert(detect_cached_model_format(d_ct, "mlx") == "CT");
	assert(detect_cached_model_format(d_mlx, "mlx") == "MLX");
	assert(detect_cached_model_format(d_plain, "mlx") == "MLX");
	assert(detect_cached_model_format(d_badjson, "mlx") == "MLX");
	assert(detect_cached_model_format(tmp + "/does-not-exist", "mlx") == "MLX");
	assert(detect_cached_model_format(d_nvfp4, "gguf") == "GGUF");

	/* cinder models list: manifest format stays gguf|mlx, display label reflects weights. */
	const std::string models_dir = tmp + "/models";
	assert(::mkdir(models_dir.c_str(), 0755) == 0);
	auto cache_model = [&](const char *dir, const char *id, const char *cfg, const char *hfq) {
		const std::string d = models_dir + "/" + dir;
		assert(::mkdir(d.c_str(), 0755) == 0);
		if (cfg)
			write_file_str(d + "/config.json", cfg);
		if (hfq)
			write_file_str(d + "/hf_quant_config.json", hfq);
		write_file_str(d + "/cinder-model.json",
			       std::string(R"({"id":")") + id +
			       R"(","format":"mlx","entry":".","revision":"main","total_bytes":1000,"pulled_at":"2026-12-01T00:00:00Z"})");
	};
	cache_model("nvidia--Qwen3-NVFP4", "nvidia/Qwen3-NVFP4", R"({"model_type":"qwen3"})",
		    R"({"producer":{"name":"modelopt"},"quantization":{"quant_algo":"NVFP4"}})");
	cache_model("neuralmagic--Qwen3-CT", "neuralmagic/Qwen3-CT",
		    R"({"quantization_config":{"quant_method":"compressed-tensors"}})", nullptr);
	cache_model("mlx-community--Qwen3-4bit", "mlx-community/Qwen3-4bit",
		    R"({"quantization":{"group_size":64,"bits":4}})", nullptr);
	{
		const std::string d = models_dir + "/bartowski--Llama-GGUF";
		assert(::mkdir(d.c_str(), 0755) == 0);
		write_file_str(d + "/m.gguf", "GGUF");
		write_file_str(d + "/cinder-model.json",
			       R"({"id":"bartowski/Llama-GGUF","format":"gguf","entry":"m.gguf","revision":"main","total_bytes":4,"pulled_at":"2026-12-01T00:00:00Z"})");
	}

	const auto listed = list_cached_models(models_dir);
	assert(listed.size() == 4u);
	assert(listed[0].id == "bartowski/Llama-GGUF" && listed[0].format == "gguf" && listed[0].weight_format == "GGUF");
	assert(listed[1].id == "mlx-community/Qwen3-4bit" && listed[1].format == "mlx" && listed[1].weight_format == "MLX");
	assert(listed[2].id == "neuralmagic/Qwen3-CT" && listed[2].format == "mlx" && listed[2].weight_format == "CT");
	assert(listed[3].id == "nvidia/Qwen3-NVFP4" && listed[3].format == "mlx" && listed[3].weight_format == "FP4");

	std::string out, errs;
	assert(run_captured([&]() {
		return cmd_models(InstallPaths{}, {"list", "--dir", models_dir});
	}, out, errs) == 0);
	assert(out.find("nvidia/Qwen3-NVFP4") != std::string::npos);
	{
		std::istringstream is(out);
		std::string line;
		bool saw_fp4 = false, saw_ct = false, saw_mlx = false, saw_gguf = false;
		while (std::getline(is, line)) {
			if (line.rfind("nvidia/Qwen3-NVFP4", 0u) == 0u)
				saw_fp4 = line.find("  FP4 ") != std::string::npos;
			if (line.rfind("neuralmagic/Qwen3-CT", 0u) == 0u)
				saw_ct = line.find("  CT ") != std::string::npos;
			if (line.rfind("mlx-community/Qwen3-4bit", 0u) == 0u)
				saw_mlx = line.find("  MLX ") != std::string::npos;
			if (line.rfind("bartowski/Llama-GGUF", 0u) == 0u)
				saw_gguf = line.find("  GGUF ") != std::string::npos;
		}
		assert(saw_fp4 && saw_ct && saw_mlx && saw_gguf);
	}

	assert(run_captured([&]() {
		return cmd_models(InstallPaths{}, {"list", "--json", "--dir", models_dir});
	}, out, errs) == 0);
	cinder::JsonValue jroot;
	assert(cinder::json_parse(out, jroot) == 0);
	bool json_fp4 = false;
	for (const auto &m : jroot.find("models")->as_array()) {
		if (m.find("id")->as_string() == "nvidia/Qwen3-NVFP4") {
			assert(m.find("format")->as_string() == "mlx");
			json_fp4 = m.find("weight_format")->as_string() == "FP4";
		}
	}
	assert(json_fp4);

	rm_rf(tmp);
	std::printf("  [PASS] pull selects hf_quant_config.json; models list detects FP4/FP8/EXL3/CT/MLX/GGUF\n");
}

void test_parse_chat_structured_tool_stats_flags()
{
	const std::string tmp = make_temp_dir("chatflags");
	const std::string schema_path = tmp + "/schema.json";
	const std::string tools_path  = tmp + "/tools.json";
	write_file_str(schema_path, R"({"type":"object","properties":{"a":{"type":"string"}}})");
	write_file_str(tools_path,
		       R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}},)"
		       R"({"type":"function","function":{"name":"lookup"}}])");
	write_file_str(tmp + "/bad.json", "{oops");
	write_file_str(tmp + "/empty_tools.json", "[]");
	write_file_str(tmp + "/obj_tools.json", R"({"tools":[]})");
	write_file_str(tmp + "/nameless_tools.json", R"([{"type":"function","function":{}}])");

	ChatOptions o;
	std::string err;

	/* Defaults */
	assert(parse_chat_args({"m"}, o, err) == 0);
	assert(o.json_schema_raw.empty() && !o.json_object && o.tools_json_raw.empty() &&
	       o.tool_choice.empty() && !o.show_stats);

	/* Schema from file */
	assert(parse_chat_args({"m", "--json-schema", schema_path}, o, err) == 0);
	assert(o.json_schema_raw.find("\"properties\"") != std::string::npos);
	/* Schema inline (separate and = forms) */
	assert(parse_chat_args({"m", "--json-schema", R"({"type":"object"})"}, o, err) == 0);
	assert(o.json_schema_raw == R"({"type":"object"})");
	assert(parse_chat_args({"m", std::string("--json-schema=") + R"({"type":"string"})"}, o, err) == 0);
	assert(o.json_schema_raw == R"({"type":"string"})");

	/* json-object, stats */
	assert(parse_chat_args({"m", "--json-object", "--stats"}, o, err) == 0);
	assert(o.json_object && o.show_stats && o.json_schema_raw.empty());

	/* Tools + each tool-choice flavor */
	assert(parse_chat_args({"m", "--tools", tools_path}, o, err) == 0);
	assert(o.tools_json_raw.find("get_weather") != std::string::npos);
	assert(o.tool_choice.empty());
	for (const char *tc : {"auto", "required", "none", "lookup", "get_weather"}) {
		assert(parse_chat_args({"m", "--tools", tools_path, "--tool-choice", tc}, o, err) == 0);
		assert(o.tool_choice == tc);
	}
	assert(parse_chat_args({"m", "--tools", tools_path, "--tool-choice=required"}, o, err) == 0);
	assert(o.tool_choice == "required");

	/* Mutually exclusive */
	assert(parse_chat_args({"m", "--json-schema", schema_path, "--json-object"}, o, err) == -EINVAL);
	assert(err.find("--json-schema") != std::string::npos && err.find("--json-object") != std::string::npos);
	assert(parse_chat_args({"m", "--json-object", "--json-schema", schema_path}, o, err) == -EINVAL);

	/* Invalid JSON / unreadable / wrong shape */
	assert(parse_chat_args({"m", "--json-schema", "{oops"}, o, err) == -EINVAL);
	assert(err.find("--json-schema") != std::string::npos);
	assert(parse_chat_args({"m", "--json-schema", tmp + "/bad.json"}, o, err) == -EINVAL);
	assert(parse_chat_args({"m", "--json-schema", tmp + "/missing.json"}, o, err) == -EINVAL);
	assert(err.find("missing.json") != std::string::npos);
	assert(parse_chat_args({"m", "--json-schema", "[1,2]"}, o, err) == -EINVAL);
	assert(parse_chat_args({"m", "--tools", tmp + "/bad.json"}, o, err) == -EINVAL);
	assert(err.find("--tools") != std::string::npos);
	assert(parse_chat_args({"m", "--tools", tmp + "/missing.json"}, o, err) == -EINVAL);
	assert(parse_chat_args({"m", "--tools", tmp + "/empty_tools.json"}, o, err) == -EINVAL);
	assert(parse_chat_args({"m", "--tools", tmp + "/obj_tools.json"}, o, err) == -EINVAL);
	assert(parse_chat_args({"m", "--tools", tmp + "/nameless_tools.json"}, o, err) == -EINVAL);

	/* Invalid tool-choice: unknown function, empty, or no tools to choose from */
	assert(parse_chat_args({"m", "--tools", tools_path, "--tool-choice", "nope"}, o, err) == -EINVAL);
	assert(err.find("nope") != std::string::npos);
	assert(parse_chat_args({"m", "--tools", tools_path, "--tool-choice", ""}, o, err) == -EINVAL);
	assert(parse_chat_args({"m", "--tool-choice", "required"}, o, err) == -EINVAL);
	assert(err.find("--tools") != std::string::npos);
	assert(parse_chat_args({"m", "--tools"}, o, err) == -EINVAL);
	assert(parse_chat_args({"m", "--json-schema"}, o, err) == -EINVAL);

	rm_rf(tmp);
	std::printf("  [PASS] chat --json-schema/--json-object/--tools/--tool-choice/--stats parsing & validation\n");
}

void test_chat_stats_footer_format()
{
	ChatStats st;
	st.has_usage         = true;
	st.prompt_tokens     = 7u;
	st.completion_tokens = 5u;
	st.prefill_seconds   = 0.5;
	st.decode_seconds    = 2.0;
	assert(format_chat_stats(st) == "[prefill 14.0 tok/s | decode 2.0 tok/s | 7 prompt + 5 completion tokens]");

	/* Single completion token or zero elapsed time: rate unknown, never inf/nan. */
	st.completion_tokens = 1u;
	st.decode_seconds    = 0.0;
	assert(format_chat_stats(st) == "[prefill 14.0 tok/s | decode - tok/s | 7 prompt + 1 completion tokens]");
	st.prefill_seconds = 0.0;
	assert(format_chat_stats(st).find("prefill - tok/s") != std::string::npos);

	ChatStats none;
	assert(format_chat_stats(none) == "[stats unavailable: server reported no token usage]");

	/* SSE parser captures the usage-only chunk (empty choices) and tool-call deltas. */
	SseStreamParser p;
	assert(!p.first_output_seen);
	p.feed("data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n");
	assert(!p.has_usage && p.first_output_seen);
	p.feed("data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\","
	       "\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\"}}]}}]}\n\n");
	p.feed("data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,"
	       "\"function\":{\"arguments\":\"\\\"Oslo\\\"}\"}}]}}]}\n\n");
	p.feed("data: {\"choices\":[],\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":3,\"total_tokens\":14}}\n\n");
	p.feed("data: [DONE]\n\n");
	assert(p.done && p.has_usage && p.prompt_tokens == 11u && p.completion_tokens == 3u);
	assert(p.first_output_seen);
	assert(p.tool_calls.size() == 1u);
	assert(p.tool_calls[0].name == "get_weather");
	assert(p.tool_calls[0].arguments == "{\"city\":\"Oslo\"}");

	std::printf("  [PASS] chat --stats footer formatting, usage and tool-call SSE capture\n");
}

struct ChatLoopbackResult {
	int         rc = -1;
	std::string post_body;
	std::string out;
	std::string errs;
};

/* Serve exactly one POST /v1/chat/completions on loopback and run `cinder chat --url` against it. */
ChatLoopbackResult run_chat_against_loopback(const std::vector<std::string> &extra_args,
					     const std::vector<std::string> &sse_chunks)
{
	int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
	assert(listen_fd >= 0);
	int one = 1;
	(void)::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
	struct sockaddr_in addr{};
	addr.sin_family      = AF_INET;
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	addr.sin_port        = htons(0);
	assert(::bind(listen_fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0);
	assert(::listen(listen_fd, 4) == 0);
	socklen_t alen = sizeof(addr);
	assert(::getsockname(listen_fd, reinterpret_cast<struct sockaddr *>(&addr), &alen) == 0);
	const std::string base = "http://127.0.0.1:" + std::to_string(ntohs(addr.sin_port));

	ChatLoopbackResult res;
	std::thread srv([&]() {
		int cfd = ::accept(listen_fd, nullptr, nullptr);
		if (cfd < 0)
			return;
		std::string req;
		char buf[4096];
		size_t header_end = std::string::npos;
		size_t content_len = 0u;
		while (true) {
			ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
			if (n <= 0)
				break;
			req.append(buf, static_cast<size_t>(n));
			if (header_end == std::string::npos) {
				header_end = req.find("\r\n\r\n");
				if (header_end != std::string::npos) {
					size_t cl = req.find("Content-Length:");
					if (cl != std::string::npos)
						content_len = static_cast<size_t>(std::strtoull(req.c_str() + cl + 15u, nullptr, 10));
				}
			}
			if (header_end != std::string::npos && req.size() >= header_end + 4u + content_len)
				break;
		}
		assert(req.rfind("POST /v1/chat/completions ", 0u) == 0u);
		res.post_body = req.substr(header_end + 4u, content_len);
		(void)send_all_raw(cfd,
				   "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
				   "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n");
		for (const auto &c : sse_chunks)
			(void)send_all_raw(cfd, chunk_wrap(c));
		(void)send_all_raw(cfd, "0\r\n\r\n");
		::close(cfd);
	});

	std::vector<std::string> args = {"--url", base, "--model", "test-model", "-p", "hi"};
	args.insert(args.end(), extra_args.begin(), extra_args.end());
	res.rc = run_captured([&]() { return cmd_chat(InstallPaths{}, args); }, res.out, res.errs);

	srv.join();
	::close(listen_fd);
	return res;
}

void test_chat_loopback_structured_tools_stats()
{
	const std::string tmp = make_temp_dir("chatwire");
	write_file_str(tmp + "/schema.json",
		       R"({"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}},"required":["zeta"]})");
	write_file_str(tmp + "/tools.json",
		       R"([{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}])");

	const std::vector<std::string> sse = {
		"data: {\"choices\":[{\"delta\":{\"content\":\"{\\\"zeta\\\":\\\"ok\\\"}\"}}]}\n\n",
		"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\","
		"\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Oslo\\\"}\"}}]}}]}\n\n",
		"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
		"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":5,\"total_tokens\":12}}\n\n"
		"data: [DONE]\n\n",
	};

	/* A: json_schema + tools + required + --stats */
	{
		auto r = run_chat_against_loopback(
			{"--json-schema", tmp + "/schema.json", "--tools", tmp + "/tools.json",
			 "--tool-choice", "required", "--stats"}, sse);
		assert(r.rc == 0);
		cinder::JsonValue body;
		assert(cinder::json_parse(r.post_body, body) == 0);
		const auto *rf = body.find("response_format");
		assert(rf && rf->find("type")->as_string() == "json_schema");
		const auto *js = rf->find("json_schema");
		assert(js && js->find("name") && js->find("name")->is_string());
		assert(js->find("schema")->find("type")->as_string() == "object");
		/* Property order is significant for grammar construction: must not be re-sorted. */
		assert(r.post_body.find("\"zeta\"") < r.post_body.find("\"alpha\""));
		const auto *tools = body.find("tools");
		assert(tools && tools->is_array() && tools->as_array().size() == 1u);
		assert(tools->as_array()[0].find("function")->find("name")->as_string() == "get_weather");
		assert(body.find("tool_choice")->is_string() && body.find("tool_choice")->as_string() == "required");
		const auto *so = body.find("stream_options");
		assert(so && so->find("include_usage")->as_bool(false));
		assert(body.find("stream")->as_bool(false));

		assert(r.out.find("{\"zeta\":\"ok\"}") != std::string::npos);
		assert(r.out.find("[tool_call] get_weather {\"city\":\"Oslo\"}") != std::string::npos);
		/* Footer goes to stderr so stdout stays machine-readable. */
		assert(r.out.find("tok/s") == std::string::npos);
		assert(r.errs.find("[prefill ") != std::string::npos);
		assert(r.errs.find(" tok/s | decode ") != std::string::npos);
		assert(r.errs.find("7 prompt + 5 completion tokens]") != std::string::npos);
	}

	/* B: json_object + named tool choice, no --stats => no stream_options and no footer */
	{
		auto r = run_chat_against_loopback(
			{"--json-object", "--tools", tmp + "/tools.json", "--tool-choice", "get_weather"}, sse);
		assert(r.rc == 0);
		cinder::JsonValue body;
		assert(cinder::json_parse(r.post_body, body) == 0);
		const auto *rf = body.find("response_format");
		assert(rf && rf->find("type")->as_string() == "json_object");
		assert(!rf->find("json_schema"));
		const auto *tc = body.find("tool_choice");
		assert(tc && tc->is_object() && tc->find("type")->as_string() == "function");
		assert(tc->find("function")->find("name")->as_string() == "get_weather");
		assert(!body.find("stream_options"));
		assert(r.errs.find("tok/s") == std::string::npos);
	}

	/* C: plain chat sends none of the new fields */
	{
		auto r = run_chat_against_loopback({}, sse);
		assert(r.rc == 0);
		cinder::JsonValue body;
		assert(cinder::json_parse(r.post_body, body) == 0);
		assert(!body.find("response_format") && !body.find("tools") &&
		       !body.find("tool_choice") && !body.find("stream_options"));
	}

	/* D: --stats against a server that omits usage degrades to a clear notice */
	{
		const std::vector<std::string> no_usage = {
			"data: {\"choices\":[{\"delta\":{\"content\":\"hey\"}}]}\n\ndata: [DONE]\n\n"};
		auto r = run_chat_against_loopback({"--stats"}, no_usage);
		assert(r.rc == 0);
		assert(r.out.find("hey") != std::string::npos);
		assert(r.errs.find("[stats unavailable: server reported no token usage]") != std::string::npos);
	}

	rm_rf(tmp);
	std::printf("  [PASS] chat loopback wires response_format, tools, tool_choice and --stats footer\n");
}

/* Sets (or unsets, when value == nullptr) an environment variable for one scope. */
struct ScopedEnv {
	std::string name;
	std::string old_value;
	bool        had_old = false;
	ScopedEnv(const char *n, const char *value) : name(n)
	{
		if (const char *cur = std::getenv(n)) {
			had_old   = true;
			old_value = cur;
		}
		if (value)
			::setenv(n, value, 1);
		else
			::unsetenv(n);
	}
	~ScopedEnv()
	{
		if (had_old)
			::setenv(name.c_str(), old_value.c_str(), 1);
		else
			::unsetenv(name.c_str());
	}
};

/* Minimal loopback Hugging Face Hub: serves fixed routes (path incl. query -> body), 404 otherwise,
 * and records every request path. Endpoint is injected through $HF_ENDPOINT. */
class MockHfServer {
public:
	MockHfServer()
	{
		listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
		assert(listen_fd_ >= 0);
		int one = 1;
		(void)::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
		struct sockaddr_in addr{};
		addr.sin_family      = AF_INET;
		addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
		addr.sin_port        = htons(0);
		assert(::bind(listen_fd_, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0);
		assert(::listen(listen_fd_, 16) == 0);
		socklen_t alen = sizeof(addr);
		assert(::getsockname(listen_fd_, reinterpret_cast<struct sockaddr *>(&addr), &alen) == 0);
		endpoint_ = "http://127.0.0.1:" + std::to_string(ntohs(addr.sin_port));
		thread_   = std::thread([this]() { serve(); });
	}
	~MockHfServer()
	{
		stop_.store(true);
		thread_.join();
		::close(listen_fd_);
	}
	MockHfServer(const MockHfServer &)            = delete;
	MockHfServer &operator=(const MockHfServer &) = delete;

	const std::string &endpoint() const { return endpoint_; }
	void add_route(const std::string &path, const std::string &body)
	{
		std::lock_guard<std::mutex> lk(mu_);
		routes_[path] = body;
	}
	std::vector<std::string> requests()
	{
		std::lock_guard<std::mutex> lk(mu_);
		return requests_;
	}
	size_t request_count() { return requests().size(); }

private:
	void serve()
	{
		while (!stop_.load()) {
			struct pollfd pfd{listen_fd_, POLLIN, 0};
			if (::poll(&pfd, 1, 50) <= 0)
				continue;
			int cfd = ::accept(listen_fd_, nullptr, nullptr);
			if (cfd < 0)
				continue;
			/* A client that connects but never sends a full request must not wedge the server. */
			struct timeval rcv_to{};
			rcv_to.tv_sec = 2;
			(void)::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rcv_to, sizeof(rcv_to));
			handle(cfd);
			::close(cfd);
		}
	}
	void handle(int cfd)
	{
		std::string req;
		char buf[4096];
		while (req.find("\r\n\r\n") == std::string::npos) {
			ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
			if (n <= 0)
				return;
			req.append(buf, static_cast<size_t>(n));
		}
		const size_t sp1 = req.find(' ');
		const size_t sp2 = req.find(' ', sp1 + 1u);
		if (sp1 == std::string::npos || sp2 == std::string::npos)
			return;
		const std::string path = req.substr(sp1 + 1u, sp2 - sp1 - 1u);
		std::string body;
		bool found = false;
		{
			std::lock_guard<std::mutex> lk(mu_);
			requests_.push_back(path);
			if (auto it = routes_.find(path); it != routes_.end()) {
				body  = it->second;
				found = true;
			}
		}
		const std::string head = found ? "HTTP/1.1 200 OK\r\n" : "HTTP/1.1 404 Not Found\r\n";
		const std::string resp = head + "Content-Type: application/octet-stream\r\nContent-Length: " +
					 std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
		(void)send_all_raw(cfd, resp);
	}

	int                                listen_fd_ = -1;
	std::string                        endpoint_;
	std::atomic<bool>                  stop_{false};
	std::thread                        thread_;
	std::mutex                         mu_;
	std::map<std::string, std::string> routes_;
	std::vector<std::string>           requests_;
};

void add_mock_mlx_repo(MockHfServer &srv, const std::string &repo, const std::string &rev)
{
	srv.add_route("/api/models/" + repo + "/tree/" + rev + "?recursive=1",
		      R"([{"type":"file","path":"config.json","size":2},)"
		      R"({"type":"file","path":"model.safetensors","size":8},)"
		      R"({"type":"file","path":"tokenizer.json","size":2}])");
	srv.add_route("/" + repo + "/resolve/" + rev + "/config.json", "{}");
	srv.add_route("/" + repo + "/resolve/" + rev + "/model.safetensors", "12345678");
	srv.add_route("/" + repo + "/resolve/" + rev + "/tokenizer.json", "{}");
}

void add_mock_multi_gguf_repo(MockHfServer &srv, const std::string &repo, const std::string &rev)
{
	srv.add_route("/api/models/" + repo + "/tree/" + rev + "?recursive=1",
		      R"([{"type":"file","path":"m-Q4_K_M.gguf","size":4},)"
		      R"({"type":"file","path":"m-Q8_0.gguf","size":4}])");
	srv.add_route("/" + repo + "/resolve/" + rev + "/m-Q4_K_M.gguf", "Q4Q4");
	srv.add_route("/" + repo + "/resolve/" + rev + "/m-Q8_0.gguf", "Q8Q8");
}

void test_parse_hf_model_ref()
{
	std::string repo;
	std::string rev;
	std::string quant;

	assert(parse_hf_model_ref("owner/repo", repo, rev, quant));
	assert(repo == "owner/repo" && rev.empty() && quant.empty());

	assert(parse_hf_model_ref("mlx-community/Qwen3.5-0.8B-4bit@abc123", repo, rev, quant));
	assert(repo == "mlx-community/Qwen3.5-0.8B-4bit" && rev == "abc123" && quant.empty());

	assert(parse_hf_model_ref("bartowski/Llama-3.2-1B-GGUF:Q4_K_M", repo, rev, quant));
	assert(repo == "bartowski/Llama-3.2-1B-GGUF" && rev.empty() && quant == "Q4_K_M");

	assert(parse_hf_model_ref("owner/repo@refs/pr/7:UD-Q4_K_XL", repo, rev, quant));
	assert(repo == "owner/repo" && rev == "refs/pr/7" && quant == "UD-Q4_K_XL");

	/* Outputs are cleared when parsing fails. */
	repo = "stale";
	rev = "stale";
	quant = "stale";
	assert(!parse_hf_model_ref("./owner/repo", repo, rev, quant));
	assert(repo.empty() && rev.empty() && quant.empty());

	const char *const bad[] = {
		"",                                   /* empty */
		"repo",                               /* no owner */
		"owner/repo/extra",                   /* too many segments */
		"/owner/repo",                        /* absolute path */
		"./owner/repo",                       /* relative path */
		"../owner/repo",                      /* parent traversal */
		"~/owner/repo",                       /* home */
		"~owner/repo",
		"-owner/repo",                        /* looks like a flag */
		"owner/../repo",                      /* embedded .. */
		"owner/repo@..",                      /* bad revision */
		"owner/repo@",                        /* empty revision */
		"owner/repo@a@b",                     /* multiple @ */
		"owner/repo:",                        /* empty quant */
		"owner/repo:Q4:K",                    /* multiple : */
		"owner/repo:Q4/K",                    /* slash in quant */
		"owner/repo:-Q4",                     /* flag-like quant */
		"owner/repo:Q4*",                     /* glob in quant */
		"owner/repo:.",                       /* dot quant */
		"owner/repo:.gguf",                   /* bare .gguf suffix */
		"owner/repo:.GGUF",
		"owner\\repo",                        /* backslash */
		"owner/re po",                        /* whitespace */
		"owner/repo\n",                       /* control char */
		"https://huggingface.co/owner/repo",  /* URL */
		"owner/model.gguf",                   /* file, not repo */
		"owner/model.GGUF:Q4_K_M",
		"owner/weights.safetensors",
		"owner/pytorch_model.bin",
		"models/llama.gguf",
	};
	for (const char *b : bad) {
		assert(!parse_hf_model_ref(b, repo, rev, quant));
		assert(repo.empty() && rev.empty() && quant.empty());
	}

	std::printf("  [PASS] parse_hf_model_ref accepts owner/repo[@rev][:quant] and rejects path look-alikes\n");
}

void test_chat_no_pull_flag_parsing()
{
	ChatOptions opts;
	std::string err;
	assert(parse_chat_args({"owner/repo:Q4_K_M"}, opts, err) == 0);
	assert(!opts.no_pull);
	assert(parse_chat_args({"owner/repo", "--no-pull"}, opts, err) == 0);
	assert(opts.no_pull && opts.model == "owner/repo");
	/* After `--` the flag belongs to cinder-serve, not chat. */
	assert(parse_chat_args({"m", "--", "--no-pull"}, opts, err) == 0);
	assert(!opts.no_pull && opts.serve_args.size() == 1u);
	std::printf("  [PASS] chat --no-pull flag parsing\n");
}

void test_resolve_or_pull_model_arg()
{
	const std::string tmp = make_temp_dir("autopull");
	const std::string models_dir = tmp + "/models";
	assert(::mkdir(models_dir.c_str(), 0755) == 0);

	MockHfServer srv;
	ScopedEnv e_endpoint("HF_ENDPOINT", srv.endpoint().c_str());
	ScopedEnv e_np1("NO_PROXY", "*");
	ScopedEnv e_np2("no_proxy", "*");
	ScopedEnv e_tok("HF_TOKEN", nullptr);
	ScopedEnv e_optout("CINDER_NO_AUTO_PULL", nullptr);
	add_mock_mlx_repo(srv, "acme/tiny-mlx", "main");
	add_mock_mlx_repo(srv, "acme/pinned-mlx", "v1");
	add_mock_multi_gguf_repo(srv, "acme/multi-GGUF", "dev");

	const InstallPaths paths{};
	bool attempted = true;
	std::string err = "stale";

	/* 1. Existing local path: returned as-is, never pulled. */
	const std::string local = tmp + "/local.gguf";
	write_file_str(local, "GGUF");
	assert(resolve_or_pull_model_arg(paths, local, models_dir, true, &attempted, &err) == local);
	assert(!attempted && err.empty());

	/* 2. Not-a-HF-reference arguments are never pulled even when auto-pull is allowed. */
	for (const char *arg : {"./missing/model", "/no/such/model", "missing-model.gguf", "owner/model.gguf", "plainname"}) {
		assert(resolve_or_pull_model_arg(paths, arg, models_dir, true, &attempted, &err).empty());
		assert(!attempted);
	}
	assert(srv.request_count() == 0u);

	/* 3. Opt-outs: allow_auto_pull=false (--no-pull) and CINDER_NO_AUTO_PULL=1/true/yes. */
	assert(resolve_or_pull_model_arg(paths, "acme/tiny-mlx", models_dir, false, &attempted, &err).empty());
	assert(!attempted);
	for (const char *v : {"1", "true", "YES"}) {
		ScopedEnv e(("CINDER_NO_AUTO_PULL"), v);
		assert(resolve_or_pull_model_arg(paths, "acme/tiny-mlx", models_dir, true, &attempted, &err).empty());
		assert(!attempted);
	}
	assert(srv.request_count() == 0u);
	assert(list_cached_models(models_dir).empty());

	/* 4. Uncached MLX repo is pulled; CINDER_NO_AUTO_PULL=0 does not disable it. Pull summary goes to
	 *    stderr so stdout stays clean for the caller. */
	std::string mlx_path;
	std::string out;
	std::string errs;
	{
		ScopedEnv e("CINDER_NO_AUTO_PULL", "0");
		run_captured([&]() {
			mlx_path = resolve_or_pull_model_arg(paths, "acme/tiny-mlx", models_dir, true, &attempted, &err);
			return 0;
		}, out, errs);
	}
	assert(attempted && err.empty());
	assert(mlx_path == models_dir + "/acme--tiny-mlx");
	assert(read_file_str(mlx_path + "/model.safetensors") == "12345678");
	assert(out.empty());
	assert(errs.find("acme/tiny-mlx") != std::string::npos);
	assert(errs.find("--no-pull") != std::string::npos);
	const size_t after_first = srv.request_count();
	assert(after_first >= 4u); /* tree + 3 files */

	/* 5. Now cached: resolves without any network request or pull attempt. */
	assert(resolve_or_pull_model_arg(paths, "acme/tiny-mlx", models_dir, true, &attempted, &err) == mlx_path);
	assert(!attempted && err.empty());
	assert(srv.request_count() == after_first);

	/* 6. @rev is honoured and resolves through the base repo id. */
	const std::string pinned = resolve_or_pull_model_arg(paths, "acme/pinned-mlx@v1", models_dir, true, &attempted, &err);
	assert(attempted && err.empty());
	assert(pinned == models_dir + "/acme--pinned-mlx");
	{
		const auto reqs = srv.requests();
		bool saw_tree_v1 = false;
		for (const auto &r : reqs)
			saw_tree_v1 = saw_tree_v1 || r == "/api/models/acme/pinned-mlx/tree/v1?recursive=1";
		assert(saw_tree_v1);
	}

	/* 6b. A repeated pinned ref is a zero-network cache hit, and still works under --no-pull. */
	{
		const size_t before = srv.request_count();
		assert(resolve_or_pull_model_arg(paths, "acme/pinned-mlx@v1", models_dir, true, &attempted, &err) == pinned);
		assert(!attempted && err.empty());
		assert(srv.request_count() == before);
		assert(resolve_or_pull_model_arg(paths, "acme/pinned-mlx@v1", models_dir, false, &attempted, &err) == pinned);
		assert(!attempted && err.empty());
		assert(srv.request_count() == before);

		/* 6c. A different revision is never served from the @v1 copy: --no-pull yields nothing,
		 *     auto-pull re-pulls @v2 (new content, different sizes). */
		srv.add_route("/api/models/acme/pinned-mlx/tree/v2?recursive=1",
			      R"([{"type":"file","path":"config.json","size":2},)"
			      R"({"type":"file","path":"model.safetensors","size":10},)"
			      R"({"type":"file","path":"tokenizer.json","size":2}])");
		srv.add_route("/acme/pinned-mlx/resolve/v2/config.json", "{}");
		srv.add_route("/acme/pinned-mlx/resolve/v2/model.safetensors", "ABCDEFGHIJ");
		srv.add_route("/acme/pinned-mlx/resolve/v2/tokenizer.json", "{}");
		assert(resolve_or_pull_model_arg(paths, "acme/pinned-mlx@v2", models_dir, false, &attempted, &err).empty());
		assert(!attempted && srv.request_count() == before);

		const std::string v2 = resolve_or_pull_model_arg(paths, "acme/pinned-mlx@v2", models_dir, true, &attempted, &err);
		assert(attempted && err.empty());
		assert(v2 == pinned);
		assert(read_file_str(v2 + "/model.safetensors") == "ABCDEFGHIJ");
		bool saw_tree_v2 = false;
		for (const auto &r : srv.requests())
			saw_tree_v2 = saw_tree_v2 || r == "/api/models/acme/pinned-mlx/tree/v2?recursive=1";
		assert(saw_tree_v2);

		/* The cache now holds @v2, so @v1 is no longer a hit while @v2 is. */
		const size_t after_v2 = srv.request_count();
		assert(resolve_or_pull_model_arg(paths, "acme/pinned-mlx@v2", models_dir, false, &attempted, &err) == v2);
		assert(!attempted && srv.request_count() == after_v2);
		assert(resolve_or_pull_model_arg(paths, "acme/pinned-mlx@v1", models_dir, false, &attempted, &err).empty());
		assert(!attempted && srv.request_count() == after_v2);
	}

	/* 7. :quant selects one GGUF from a multi-quant repo (with @rev). */
	const std::string q4 = resolve_or_pull_model_arg(paths, "acme/multi-GGUF@dev:Q4_K_M", models_dir, true, &attempted, &err);
	assert(attempted && err.empty());
	assert(q4 == models_dir + "/acme--multi-GGUF--Q4_K_M/m-Q4_K_M.gguf");
	assert(read_file_str(q4) == "Q4Q4");
	{
		const auto reqs = srv.requests();
		for (const auto &r : reqs)
			assert(r.find("m-Q8_0.gguf") == std::string::npos);
	}
	/* The cached quant now resolves by its plain id without another pull. */
	const size_t after_q4 = srv.request_count();
	assert(resolve_or_pull_model_arg(paths, "acme/multi-GGUF:Q4_K_M", models_dir, true, &attempted, &err) == q4);
	assert(!attempted && srv.request_count() == after_q4);
	/* Single-quant repo pinned at the matching @rev also resolves unambiguously (zero network). */
	assert(resolve_or_pull_model_arg(paths, "acme/multi-GGUF@dev", models_dir, false, &attempted, &err) == q4);
	assert(!attempted && srv.request_count() == after_q4);
	assert(resolve_or_pull_model_arg(paths, "acme/multi-GGUF@other", models_dir, false, &attempted, &err).empty());
	assert(!attempted && srv.request_count() == after_q4);

	/* 7b. A ":quant" carrying the .gguf filename resolves to the cached tag-id entry, both right
	 *     after the pull and on every later run (no network). */
	add_mock_multi_gguf_repo(srv, "owner/repo", "main");
	const std::string fq = resolve_or_pull_model_arg(paths, "owner/repo:m-Q4_K_M.gguf", models_dir, true, &attempted, &err);
	assert(attempted && err.empty());
	assert(fq == models_dir + "/owner--repo--m-Q4_K_M/m-Q4_K_M.gguf");
	assert(read_file_str(fq) == "Q4Q4");
	const size_t after_fq = srv.request_count();
	assert(resolve_or_pull_model_arg(paths, "owner/repo:M-q4_k_m.GGUF", models_dir, false, &attempted, &err) == fq);
	assert(!attempted && srv.request_count() == after_fq);

	/* 8. Failures: unknown repo (404) and ambiguous multi-quant repo without :quant. */
	assert(resolve_or_pull_model_arg(paths, "acme/ghost", models_dir, true, &attempted, &err).empty());
	assert(attempted && !err.empty());
	assert(err.find("acme/ghost") != std::string::npos);
	err.clear();
	add_mock_multi_gguf_repo(srv, "acme/other-GGUF", "main");
	assert(resolve_or_pull_model_arg(paths, "acme/other-GGUF", models_dir, true, &attempted, &err).empty());
	assert(attempted && !err.empty());
	assert(list_cached_models(models_dir).size() == 4u);

	rm_rf(tmp);
	std::printf("  [PASS] resolve_or_pull_model_arg: cache hit, opt-outs, loopback auto-pull (MLX, @rev, :quant) and failures\n");
}

void test_chat_auto_pull_managed_mode()
{
	const std::string tmp = make_temp_dir("chatpull");
	const std::string models_dir = tmp + "/models";
	assert(::mkdir(models_dir.c_str(), 0755) == 0);

	MockHfServer srv;
	ScopedEnv e_models("CINDER_MODELS_DIR", models_dir.c_str());
	ScopedEnv e_endpoint("HF_ENDPOINT", srv.endpoint().c_str());
	ScopedEnv e_np1("NO_PROXY", "*");
	ScopedEnv e_np2("no_proxy", "*");
	ScopedEnv e_tok("HF_TOKEN", nullptr);
	ScopedEnv e_optout("CINDER_NO_AUTO_PULL", nullptr);
	add_mock_mlx_repo(srv, "acme/chat-mlx", "main");

	std::string out;
	std::string errs;

	/* --no-pull: model-not-found, no network. */
	int rc = run_captured([&]() { return cmd_chat(InstallPaths{}, {"acme/chat-mlx", "--no-pull"}); }, out, errs);
	assert(rc == 1);
	assert(errs.find("model not found: acme/chat-mlx") != std::string::npos);
	assert(srv.request_count() == 0u);

	/* CINDER_NO_AUTO_PULL=1: same. */
	{
		ScopedEnv e("CINDER_NO_AUTO_PULL", "1");
		rc = run_captured([&]() { return cmd_chat(InstallPaths{}, {"acme/chat-mlx"}); }, out, errs);
		assert(rc == 1);
		assert(errs.find("model not found: acme/chat-mlx") != std::string::npos);
		assert(srv.request_count() == 0u);
	}

	/* Failed pull is reported as such (not as a generic not-found hint). */
	rc = run_captured([&]() { return cmd_chat(InstallPaths{}, {"acme/ghost"}); }, out, errs);
	assert(rc == 1);
	assert(errs.find("failed to pull 'acme/ghost'") != std::string::npos);

	/* Default: the model is pulled, then chat proceeds to launch cinder-serve (absent here). */
	rc = run_captured([&]() { return cmd_chat(InstallPaths{}, {"acme/chat-mlx"}); }, out, errs);
	assert(rc != 0);
	assert(errs.find("model not found") == std::string::npos);
	assert(srv.request_count() >= 4u);
	assert(resolve_model_arg("acme/chat-mlx", models_dir) == models_dir + "/acme--chat-mlx");
	assert(out.find("Pulled") == std::string::npos);

	rm_rf(tmp);
	std::printf("  [PASS] chat managed mode auto-pulls uncached model; --no-pull and CINDER_NO_AUTO_PULL=1 opt out\n");
}


static void dummy_sighup_sentinel(int) {}

static void test_pull_hf_model_validation_and_cancel()
{
	assert(cinder::cli::normalize_hf_pull_key("Owner/Repo", "Q4_K_M.gguf") == "owner/repo:q4_k_m");
	assert(cinder::cli::normalize_hf_pull_key("owner/repo", "Q4_K_M") == "owner/repo:q4_k_m");
	assert(cinder::cli::normalize_hf_pull_key("Owner/Repo", "") == "owner/repo");

	cinder::cli::PullModelOptions o;
	assert(!o.install_signal_handlers);
	o.models_dir = "/tmp/cinder-pull-hf-unused";
	for (const char *bad : {"../etc/passwd", ""}) {
		o.repo_spec = bad;
		std::string err;
		bool called = false;
		int rc = cinder::cli::pull_hf_model(o, [&](const cinder::cli::PullProgressEvent &) {
			called = true;
			return true;
		}, nullptr, nullptr, &err);
		assert(rc == -EINVAL);
		assert(!called);
	}
	/* Library pull_hf_model with a token must not clobber process signal handlers. */
	struct sigaction sa{};
	struct sigaction prev{};
	sa.sa_handler = dummy_sighup_sentinel;
	sigemptyset(&sa.sa_mask);
	assert(::sigaction(SIGHUP, &sa, &prev) == 0);
	o.repo_spec = "owner/repo";
	o.token     = "hf_sentinel_token_no_sighup_clobber";
	std::string first;
	int rc = cinder::cli::pull_hf_model(o, [&](const cinder::cli::PullProgressEvent &ev) {
		struct sigaction during{};
		assert(::sigaction(SIGHUP, nullptr, &during) == 0);
		assert(during.sa_handler == dummy_sighup_sentinel);
		first = ev.status;
		return false;
	});
	struct sigaction after{};
	assert(::sigaction(SIGHUP, nullptr, &after) == 0);
	assert(after.sa_handler == dummy_sighup_sentinel);
	::sigaction(SIGHUP, &prev, nullptr);
	assert(rc == -ECANCELED);
	assert(first == "pulling manifest");

	/* should_cancel stops pull before emitting progress. */
	bool saw_progress = false;
	o.should_cancel = []() { return true; };
	rc = cinder::cli::pull_hf_model(o, [&](const cinder::cli::PullProgressEvent &) {
		saw_progress = true;
		return true;
	});
	assert(rc == -ECANCELED);
	assert(!saw_progress);
	std::printf("  [PASS] pull_hf_model rejects invalid refs, keeps signal handlers, and honors cancellation\n");
}

void test_chat_bearer_auth_premature_eof_and_multiline_sse()
{
	/* 1. --api-key flag parsing and validation. */
	{
		ChatOptions opts;
		std::string err;
		assert(parse_chat_args({"--url", "http://127.0.0.1:18080", "--api-key", "key-123"},
		                       opts, err) == 0);
		assert(opts.api_key == "key-123");
		assert(parse_chat_args({"--url", "http://127.0.0.1:18080", "--api-key=key-456"},
		                       opts, err) == 0);
		assert(opts.api_key == "key-456");
		assert(parse_chat_args(
			       {"--url", "http://127.0.0.1:18080", "--api-key", "bad\r\nkey"}, opts,
			       err) == -EINVAL);
	}

	/* 2. SseStreamParser::feed_event handles multi-line data: event assembled by http::SseFrameParser. */
	{
		std::string got;
		SseStreamParser parser;
		parser.on_delta = [&](const std::string &c, const std::string &) { got.append(c); };
		assert(parser.feed_event("{\"choices\":[{\"delta\":{\n\"content\":\"multi\"}}]}"));
		assert(got == "multi");
		assert(!parser.feed_event("[DONE]"));
		assert(parser.done);
	}

	/* 3. Bearer-protected mock server accepts $CINDER_API_KEY and explicit bearer_token,
	 *    and premature EOF (without [DONE]) returns -ECONNRESET rather than 0. */
	int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
	assert(listen_fd >= 0);
	int one = 1;
	(void)::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
	struct sockaddr_in addr{};
	addr.sin_family = AF_INET;
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	addr.sin_port = htons(0);
	assert(::bind(listen_fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0);
	assert(::listen(listen_fd, 8) == 0);
	socklen_t alen = sizeof(addr);
	assert(::getsockname(listen_fd, reinterpret_cast<struct sockaddr *>(&addr), &alen) == 0);
	const uint16_t port = ntohs(addr.sin_port);
	const std::string base = "http://127.0.0.1:" + std::to_string(port);

	std::thread srv([&]() {
		for (int i = 0; i < 4; ++i) {
			const int cfd = ::accept(listen_fd, nullptr, nullptr);
			if (cfd < 0)
				break;
			std::string req;
			char buf[4096];
			size_t header_end = std::string::npos;
			size_t content_len = 0u;
			while (true) {
				const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
				if (n <= 0)
					break;
				req.append(buf, static_cast<size_t>(n));
				if (header_end == std::string::npos) {
					header_end = req.find("\r\n\r\n");
					if (header_end != std::string::npos) {
						const size_t cl = req.find("Content-Length:");
						if (cl != std::string::npos && cl < header_end)
							content_len =
								static_cast<size_t>(std::strtoull(
									req.c_str() + cl + 15u,
									nullptr, 10));
					}
				}
				if (header_end != std::string::npos &&
				    req.size() >= header_end + 4u + content_len)
					break;
			}
			const bool authed = req.find("Authorization: Bearer chat-secret-key\r\n") !=
			                    std::string::npos;
			if (!authed) {
				const std::string eb = R"({"error":"missing auth"})";
				(void)send_all_raw(cfd,
				                   "HTTP/1.1 401 Unauthorized\r\nContent-Length: " +
				                           std::to_string(eb.size()) +
				                           "\r\nConnection: close\r\n\r\n" + eb);
			} else if (req.rfind("POST /v1/trunc ", 0u) == 0u) {
				const std::string sse =
					"data: "
					"{\"choices\":[{\"delta\":{\"content\":\"half\"}}]}\n\n";
				(void)send_all_raw(
					cfd,
					"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
					"Content-Length: " +
						std::to_string(sse.size()) +
						"\r\nConnection: close\r\n\r\n" + sse);
			} else {
				const std::string sse = "data: {\"choices\":[{\"delta\":\n"
							"data: {\"content\":\"authed\"}}]}\n\n"
							"data: [DONE]\n\n";
				(void)send_all_raw(
					cfd,
					"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
					"Content-Length: " +
						std::to_string(sse.size()) +
						"\r\nConnection: close\r\n\r\n" + sse);
			}
			::close(cfd);
		}
	});

	std::string err;
	volatile sig_atomic_t cancel = 0;

	/* Unauthenticated -> -EPROTO (HTTP 401). */
	{
		ScopedEnv e("CINDER_API_KEY", nullptr);
		SseStreamParser p;
		assert(http_post_chat_stream(base + "/v1/chat/completions", "{}", p, &cancel,
		                             &err) == -EPROTO);
		assert(err.find("401") != std::string::npos);
	}

	/* Authenticated via $CINDER_API_KEY with two-line data: SSE event. */
	{
		ScopedEnv e("CINDER_API_KEY", "chat-secret-key");
		std::string got;
		SseStreamParser p;
		p.on_delta = [&](const std::string &c, const std::string &) { got.append(c); };
		assert(http_post_chat_stream(base + "/v1/chat/completions", "{}", p, &cancel,
		                             &err) == 0);
		assert(p.done);
		assert(got == "authed");
	}

	/* Authenticated via explicit bearer_token arg. */
	{
		ScopedEnv e("CINDER_API_KEY", nullptr);
		std::string got;
		SseStreamParser p;
		p.on_delta = [&](const std::string &c, const std::string &) { got.append(c); };
		assert(http_post_chat_stream(base + "/v1/chat/completions", "{}", p, &cancel, &err,
		                             "chat-secret-key") == 0);
		assert(p.done);
		assert(got == "authed");
	}

	/* Premature SSE EOF without [DONE] -> -ECONNRESET (not 0). */
	{
		std::string got;
		SseStreamParser p;
		p.on_delta = [&](const std::string &c, const std::string &) { got.append(c); };
		assert(http_post_chat_stream(base + "/v1/trunc", "{}", p, &cancel, &err,
		                             "chat-secret-key") == -ECONNRESET);
		assert(got == "half");
	}

	srv.join();
	::close(listen_fd);
	std::printf("  [PASS] chat Bearer auth, multiline SSE feed_event, and premature EOF "
	            "-ECONNRESET\n");
}

void test_chat_sse_error_envelope_and_auth_isolation()
{
	/* 1. SseStreamParser::feed_event surfaces {"error":...} envelopes and allows {"error":null}. */
	{
		SseStreamParser p;
		assert(!p.feed_event(
			R"({"error":{"message":"context length exceeded","type":"invalid_request_error"}})"));
		assert(p.error_message == "context length exceeded");

		SseStreamParser p_ok;
		std::string got;
		p_ok.on_delta = [&](const std::string &c, const std::string &) { got.append(c); };
		assert(p_ok.feed_event(R"({"error":null,"choices":[{"delta":{"content":"ok"}}]})"));
		assert(p_ok.error_message.empty());
		assert(got == "ok");
	}

	/* 2. http_post_chat_stream propagates SSE {"error":...} instead of missing-[DONE]. */
	{
		int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
		assert(lfd >= 0);
		int one = 1;
		(void)::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
		sockaddr_in addr{};
		addr.sin_family = AF_INET;
		addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
		assert(::bind(lfd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0);
		assert(::listen(lfd, 4) == 0);
		socklen_t alen = sizeof(addr);
		assert(::getsockname(lfd, reinterpret_cast<sockaddr *>(&addr), &alen) == 0);
		const uint16_t port = ntohs(addr.sin_port);
		const std::string base = "http://127.0.0.1:" + std::to_string(port);

		std::thread srv([&]() {
			for (int i = 0; i < 2; ++i) {
				const int cfd = ::accept(lfd, nullptr, nullptr);
				if (cfd < 0)
					break;
				char rbuf[2048];
				(void)::recv(cfd, rbuf, sizeof(rbuf), 0);
				const std::string sse =
					(i == 0) ? "data: {\"error\":{\"message\":\"context "
						   "overflow\"}}\n\n"
						 : "data: {\"error\":{\"message\":\"context "
						   "overflow\"}}\n\ndata: [DONE]\n\n";
				(void)send_all_raw(
					cfd,
					"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
					"Content-Length: " +
						std::to_string(sse.size()) +
						"\r\nConnection: close\r\n\r\n" + sse);
				::close(cfd);
			}
		});

		for (int i = 0; i < 2; ++i) {
			SseStreamParser p;
			std::string err;
			volatile sig_atomic_t cancel = 0;
			const int rc = http_post_chat_stream(base + "/v1/chat/completions", "{}", p,
			                                     &cancel, &err, std::string{});
			assert(rc == -EPROTO);
			assert(err.find("context overflow") != std::string::npos);
		}
		srv.join();
		::close(lfd);
	}

	/* 3. Managed chat must NOT leak $CINDER_API_KEY, attach mode resolves it once, and missing cinder-serve returns 127. */
	{
		const std::string tmp = make_temp_dir("chatauth");
		const std::string fake_gguf = tmp + "/fake.gguf";
		write_file_str(fake_gguf, "GGUF");

		/* Missing cinder-serve -> exit code 127. */
		{
			InstallPaths empty_paths;
			empty_paths.libexec_dir = tmp + "/missing_libexec";
			std::string out, errs;
			const int rc = run_captured(
				[&]() {
					return cmd_chat(empty_paths,
				                        {fake_gguf, "-p", "hi", "--no-pull"});
				},
				out, errs);
			assert(rc == 127);
		}

		/* Managed vs attach requests with CINDER_API_KEY set in environment. */
		int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
		assert(lfd >= 0);
		int one = 1;
		(void)::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
		sockaddr_in addr{};
		addr.sin_family = AF_INET;
		addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
		assert(::bind(lfd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0);
		assert(::listen(lfd, 8) == 0);
		socklen_t alen = sizeof(addr);
		assert(::getsockname(lfd, reinterpret_cast<sockaddr *>(&addr), &alen) == 0);
		const uint16_t port = ntohs(addr.sin_port);

		std::vector<std::string> seen_reqs;
		std::mutex mu;
		std::atomic<bool> stop_srv{false};
		std::thread srv([&]() {
			while (!stop_srv.load()) {
				pollfd pfd{lfd, POLLIN, 0};
				if (::poll(&pfd, 1, 50) <= 0)
					continue;
				const int cfd = ::accept(lfd, nullptr, nullptr);
				if (cfd < 0)
					continue;
				std::string req;
				char buf[4096];
				size_t header_end = std::string::npos;
				size_t content_len = 0u;
				while (true) {
					const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
					if (n <= 0)
						break;
					req.append(buf, static_cast<size_t>(n));
					if (header_end == std::string::npos) {
						header_end = req.find("\r\n\r\n");
						if (header_end != std::string::npos) {
							const size_t cl =
								req.find("Content-Length:");
							if (cl != std::string::npos &&
							    cl < header_end) {
								content_len = static_cast<size_t>(
									std::strtoull(req.c_str() +
								                              cl +
								                              15u,
								                      nullptr, 10));
							}
						}
					}
					if (header_end != std::string::npos &&
					    req.size() >= header_end + 4u + content_len)
						break;
				}
				{
					std::lock_guard<std::mutex> lk(mu);
					seen_reqs.push_back(req);
				}
				if (req.rfind("GET /health ", 0u) == 0u) {
					const std::string b = R"({"status":"ok"})";
					(void)send_all_raw(
						cfd, "HTTP/1.1 200 OK\r\nContent-Length: " +
							     std::to_string(b.size()) +
							     "\r\nConnection: close\r\n\r\n" + b);
				} else {
					const std::string sse = "data: "
								"{\"choices\":[{\"delta\":{"
								"\"content\":\"ok\"}}]}\n\n"
								"data: [DONE]\n\n";
					(void)send_all_raw(
						cfd, "HTTP/1.1 200 OK\r\nContent-Type: "
						     "text/event-stream\r\nContent-Length: " +
							     std::to_string(sse.size()) +
							     "\r\nConnection: close\r\n\r\n" + sse);
				}
				::close(cfd);
			}
		});

		const std::string fake_srv_bin = tmp + "/cinder-serve";
		{
			std::ostringstream sh;
			sh << "#!/bin/sh\n"
			   << "PORT_FILE=''\n"
			   << "while [ $# -gt 0 ]; do\n"
			   << "  case \"$1\" in\n"
			   << "    --port-file) PORT_FILE=\"$2\"; shift 2 ;;\n"
			   << "    *) shift ;;\n"
			   << "  esac\n"
			   << "done\n"
			   << "printf '%s\\n' '" << port << "' > \"$PORT_FILE.tmp\"\n"
			   << "mv \"$PORT_FILE.tmp\" \"$PORT_FILE\"\n"
			   << "exec sleep 30\n";
			write_file_str(fake_srv_bin, sh.str());
			assert(::chmod(fake_srv_bin.c_str(), 0755) == 0);
		}

		InstallPaths paths;
		paths.libexec_dir = tmp;
		ScopedEnv env_key("CINDER_API_KEY", "top-secret-remote-key");

		/* Managed mode: must NOT send Authorization: Bearer even with CINDER_API_KEY set. */
		{
			std::string out, errs;
			const int rc = run_captured(
				[&]() {
					return cmd_chat(paths,
				                        {fake_gguf, "-p", "hello", "--no-pull"});
				},
				out, errs);
			assert(rc == 0);
			assert(out.find("ok") != std::string::npos);
		}
		{
			std::lock_guard<std::mutex> lk(mu);
			assert(seen_reqs.size() >= 2u);
			for (const auto &r : seen_reqs) {
				assert(r.find("Authorization:") == std::string::npos);
				assert(r.find("top-secret-remote-key") == std::string::npos);
			}
			seen_reqs.clear();
		}

		/* Attach mode: MUST send $CINDER_API_KEY resolved from environment. */
		{
			std::string out, errs;
			const std::string url = "http://127.0.0.1:" + std::to_string(port);
			const int rc = run_captured(
				[&]() {
					return cmd_chat(paths, {"--url", url, "--model", "m", "-p",
				                                "hello"});
				},
				out, errs);
			assert(rc == 0);
			assert(out.find("ok") != std::string::npos);
		}
		{
			std::lock_guard<std::mutex> lk(mu);
			assert(seen_reqs.size() == 1u);
			assert(seen_reqs[0].find(
				       "Authorization: Bearer top-secret-remote-key\r\n") !=
			       std::string::npos);
		}

		stop_srv.store(true);
		srv.join();
		::close(lfd);
		rm_rf(tmp);
	}

	std::printf("  [PASS] chat SSE error envelope, managed/attach API key isolation, and exit "
	            "127\n");
}

} /* namespace */

int main()
{
	std::signal(SIGPIPE, SIG_IGN);
	std::printf("Running Cinder CLI models & chat unit tests...\n");
	test_parse_hf_tree_json();
	test_select_hf_download_files();
	test_model_cache_list_resolve_remove();
	test_parse_chat_args();
	test_sse_stream_parser();
	test_loopback_http_client();
	test_chat_unix_socket_client();
	test_pull_selects_hf_quant_config_and_detects_weight_format();
	test_resolve_hf_token_precedence();
	test_parse_chat_structured_tool_stats_flags();
	test_chat_stats_footer_format();
	test_chat_loopback_structured_tools_stats();
	test_parse_hf_model_ref();
	test_chat_no_pull_flag_parsing();
	test_resolve_or_pull_model_arg();
	test_chat_auto_pull_managed_mode();
	test_pull_hf_model_validation_and_cancel();
	test_chat_bearer_auth_premature_eof_and_multiline_sse();
	test_chat_sse_error_envelope_and_auth_isolation();
	std::printf("All Cinder CLI models & chat tests PASSED.\n");
	return 0;
}
