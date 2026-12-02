/*
 * Cinder CLI unit tests: tests/test_cinder_models_chat.cpp
 *
 * Offline, zero-GPU verification of Hugging Face tree JSON parsing,
 * MLX / single-GGUF / multi-shard GGUF file selection, local model cache
 * listing/resolution/removal (with path-traversal and symlink guards),
 * chat CLI argument parsing, SSE streaming parser, and loopback POSIX-socket
 * HTTP/1.1 + chunked SSE client helpers.
 */

#include "cli/cinder_chat.h"
#include "cli/cinder_models.h"
#include "json.h"

#include <arpa/inet.h>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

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
	std::printf("All Cinder CLI models & chat tests PASSED.\n");
	return 0;
}
