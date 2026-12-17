/* Cinder: tests/test_ollama_store.cpp */
#include "cli/cinder_ollama_store.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

using namespace cinder;
using namespace cinder::cli;

static int g_fail = 0;
#define CHECK(c)                                                                                  \
	do {                                                                                      \
		if (!(c)) {                                                                       \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);        \
			++g_fail;                                                                 \
		}                                                                                 \
	} while (0)

static std::string make_tmp()
{
	char t[] = "/tmp/cinder_ostore_XXXXXX";
	char *p  = ::mkdtemp(t);
	return p ? p : "";
}

static void rm_rf(const std::string &d)
{
	std::string cmd = "rm -rf '" + d + "'";
	(void)!std::system(cmd.c_str());
}

static CustomOllamaModel make_model(const std::string &name, const std::string &from)
{
	CustomOllamaModel m;
	m.name          = name;
	m.from          = from;
	m.created_at    = "2026-01-02T03:04:05Z";
	m.modified_at   = "2026-01-02T03:04:06Z";
	m.system_prompt = "Be \"brief\"\n.";
	m.template_text = "{{ .Prompt }}";
	m.adapters      = {"lora-a", "lora-b"};
	m.profile.enable_thinking = false;
	m.profile.temperature = 0.5;
	m.profile.top_p = 0.25;
	m.profile.top_k = 40;
	m.profile.min_p = 0.125;
	m.profile.typical_p = 0.75;
	m.profile.repeat_penalty = 1.5;
	m.profile.repeat_last_n = -1;
	m.profile.max_tokens = 256;
	m.profile.presence_penalty = 0.5;
	m.profile.frequency_penalty = -0.5;
	m.profile.reasoning_effort = "low";
	return m;
}

static void test_names()
{
	for (const char *ok : {"a", "my-model", "m.1_x", "qwen:fast", "A9:1.5b-q4"})
		CHECK(is_valid_custom_ollama_model_name(ok));
	CHECK(is_valid_custom_ollama_model_name(std::string(128, 'a')));
	for (const char *bad : {"", "-a", ".a", "a..b", "a/b", "a\\b", "a b", "a\tb", "a:b:c", ":tag", "name:",
				"caf\xc3\xa9", "a\x01"})
		CHECK(!is_valid_custom_ollama_model_name(bad));
	CHECK(!is_valid_custom_ollama_model_name(std::string(129, 'a')));
	CHECK(!is_valid_custom_ollama_model_name(std::string("a\0b", 3)));
}

static void test_options()
{
	OllamaOptions o;
	RouterProfile p;
	apply_ollama_options_to_profile(o, std::nullopt, "", p);
	CHECK(!p.temperature && !p.max_tokens && !p.presence_penalty && !p.repeat_last_n && !p.enable_thinking);
	o.temperature = 0.5f;
	o.top_k = 0;
	o.num_predict = 99;
	o.repeat_last_n = -1;
	o.frequency_penalty = 0.25f;
	apply_ollama_options_to_profile(o, true, "high", p);
	CHECK(p.temperature && *p.temperature == 0.5);
	CHECK(p.top_k && *p.top_k == 0u);
	CHECK(p.max_tokens && *p.max_tokens == 99u);
	CHECK(p.repeat_last_n && *p.repeat_last_n == -1);
	CHECK(p.frequency_penalty && *p.frequency_penalty == 0.25);
	CHECK(!p.presence_penalty && !p.top_p);
	CHECK(p.enable_thinking && *p.enable_thinking && p.reasoning_effort == "high");
}

static void test_roundtrip_and_perms()
{
	std::string dir = make_tmp() + "/models"; /* created by save */
	std::string root = dir.substr(0, dir.rfind('/'));
	{
		OllamaModelStore s(dir);
		std::string err;
		CHECK(s.load(&err) == 0 && s.list().empty());
		CHECK(s.upsert(make_model("zeta", "base-1"), &err) == 0);
		CHECK(s.upsert(make_model("alpha:v2", "base-2"), &err) == 0);
		struct stat st;
		CHECK(::stat(s.manifest_path().c_str(), &st) == 0 && (st.st_mode & 0777) == 0600);
		CHECK(::stat(dir.c_str(), &st) == 0 && (st.st_mode & 0777) == 0700);
	}
	OllamaModelStore s2(dir);
	CHECK(s2.load() == 0);
	auto l = s2.list();
	CHECK(l.size() == 2 && l[0].name == "alpha:v2" && l[1].name == "zeta");
	auto m = s2.find("zeta");
	CHECK(m.has_value());
	if (m) {
		CustomOllamaModel e = make_model("zeta", "base-1");
		CHECK(m->from == e.from && m->created_at == e.created_at && m->modified_at == e.modified_at);
		CHECK(m->system_prompt == e.system_prompt && m->template_text == e.template_text);
		CHECK(m->adapters == e.adapters);
		const RouterProfile &p = m->profile;
		CHECK(p.name == "zeta" && p.system_prompt == e.system_prompt);
		CHECK(p.enable_thinking && !*p.enable_thinking);
		CHECK(p.temperature && *p.temperature == 0.5 && p.top_p && *p.top_p == 0.25);
		CHECK(p.top_k && *p.top_k == 40u && p.min_p && *p.min_p == 0.125);
		CHECK(p.typical_p && *p.typical_p == 0.75 && p.repeat_penalty && *p.repeat_penalty == 1.5);
		CHECK(p.repeat_last_n && *p.repeat_last_n == -1 && p.max_tokens && *p.max_tokens == 256u);
		CHECK(p.presence_penalty && *p.presence_penalty == 0.5);
		CHECK(p.frequency_penalty && *p.frequency_penalty == -0.5);
		CHECK(!p.thinking_token_budget && p.reasoning_effort == "low");
	}
	CHECK(!s2.find("missing"));
	std::string err;
	CHECK(s2.upsert(make_model("bad name", "x"), &err) == -EINVAL);
	rm_rf(root);
}

static void test_dependents_and_erase()
{
	std::string root = make_tmp();
	OllamaModelStore s(root);
	CHECK(s.upsert(make_model("b", "base")) == 0);
	CHECK(s.upsert(make_model("a", "base")) == 0);
	CHECK(s.upsert(make_model("c", "other")) == 0);
	auto d = s.dependents_of("base");
	CHECK(d.size() == 2 && d[0] == "a" && d[1] == "b");
	CHECK(s.dependents_of("nope").empty());
	bool removed = true;
	CHECK(s.erase("zzz", &removed) == 0 && !removed);
	CHECK(s.erase("a", &removed) == 0 && removed);
	CHECK(s.dependents_of("base").size() == 1);
	OllamaModelStore r(root);
	CHECK(r.load() == 0 && r.list().size() == 2 && !r.find("a"));
	rm_rf(root);
}

static void test_symlinks_and_rollback()
{
	std::string root = make_tmp();
	/* symlinked manifest */
	std::string target = root + "/target.json";
	{
		FILE *f = std::fopen(target.c_str(), "w");
		std::fputs("{\"version\":1,\"models\":[]}", f);
		std::fclose(f);
	}
	std::string dir = root + "/d";
	::mkdir(dir.c_str(), 0700);
	OllamaModelStore s(dir);
	CHECK(::symlink(target.c_str(), s.manifest_path().c_str()) == 0);
	CHECK(s.load() == -ELOOP);
	CHECK(s.upsert(make_model("m", "b")) == -ELOOP);
	CHECK(!s.find("m")); /* rolled back */
	CHECK(s.save() == -ELOOP);

	/* seed a good state, then make save fail: erase must roll back */
	::unlink(s.manifest_path().c_str());
	CHECK(s.upsert(make_model("keep", "b")) == 0);
	::unlink(s.manifest_path().c_str());
	CHECK(::symlink(target.c_str(), s.manifest_path().c_str()) == 0);
	bool removed = true;
	CHECK(s.erase("keep", &removed) == -ELOOP && !removed);
	CHECK(s.find("keep").has_value());
	/* replace rolls back to previous value */
	CustomOllamaModel changed = make_model("keep", "other");
	CHECK(s.upsert(changed) == -ELOOP);
	CHECK(s.find("keep")->from == "b");

	/* symlinked models_dir is allowed (e.g. ~/.cache/cinder/models -> /Volumes/SSD/models),
	 * while a symlinked manifest inside it is still refused with -ELOOP. */
	std::string link = root + "/dlink";
	CHECK(::symlink(dir.c_str(), link.c_str()) == 0);
	OllamaModelStore s2(link);
	CHECK(s2.load() == -ELOOP);
	CHECK(s2.save() == -ELOOP);
	::unlink(s.manifest_path().c_str());
	CHECK(s2.load() == 0);
	CHECK(s2.upsert(make_model("via-link", "b")) == 0);
	OllamaModelStore s3(dir);
	CHECK(s3.load() == 0 && s3.find("via-link").has_value());

	/* Explicit 0 presence/frequency penalty overrides an inherited non-zero value. */
	RouterProfile p;
	p.presence_penalty  = 0.7f;
	p.frequency_penalty = 0.5f;
	OllamaOptions zero_pen;
	zero_pen.presence_penalty      = 0.0f;
	zero_pen.has_presence_penalty  = true;
	zero_pen.frequency_penalty     = 0.0f;
	zero_pen.has_frequency_penalty = true;
	apply_ollama_options_to_profile(zero_pen, std::nullopt, "", p);
	CHECK(p.presence_penalty.has_value() && *p.presence_penalty == 0.0f);
	CHECK(p.frequency_penalty.has_value() && *p.frequency_penalty == 0.0f);
	rm_rf(root);
}

int main()
{
	test_names();
	test_options();
	test_roundtrip_and_perms();
	test_dependents_and_erase();
	test_symlinks_and_rollback();
	if (g_fail) {
		std::fprintf(stderr, "%d failure(s)\n", g_fail);
		return 1;
	}
	std::puts("test_ollama_store: ok");
	return 0;
}
