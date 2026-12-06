/*
 * Cinder CLI unit tests: tests/test_cinder_power_cli.cpp
 *
 * Offline verification of `cinder power`: preset math, fan-curve and argument
 * parsing, human/JSON state rendering, and end-to-end cmd_power runs against a
 * mock-hardware cinderd_power served over a temporary AF_UNIX socket.
 */

#include "cli/cinder_daemon_check.h"
#include "cli/cinder_paths.h"
#include "cli/cinder_power.h"
#include "cinder_power_config.h"
#include "cinder_wire.h"
#include "cinderd_power.h"
#include "json.h"

#include <atomic>
#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace cinder;
using namespace cinder::cli;

namespace {

bool contains(const std::string &hay, const char *needle)
{
	return hay.find(needle) != std::string::npos;
}

std::string slurp(const std::string &path)
{
	std::string out;
	int fd = ::open(path.c_str(), O_RDONLY);
	if (fd < 0)
		return out;
	char buf[1024];
	ssize_t n;
	while ((n = ::read(fd, buf, sizeof(buf))) > 0)
		out.append(buf, static_cast<size_t>(n));
	::close(fd);
	return out;
}

bool file_exists(const std::string &path)
{
	struct stat st;
	return ::lstat(path.c_str(), &st) == 0;
}

std::string make_temp_dir()
{
	char tmpl[] = "/tmp/cinder_pwrcli_XXXXXX";
	char *res = ::mkdtemp(tmpl);
	assert(res != nullptr);
	return std::string(res);
}

void rm_rf(const std::string &path)
{
	if (path.rfind("/tmp/cinder_pwrcli_", 0u) != 0u)
		return;
	/* The tree is flat plus one chmod'ed subdir; restore access before removing. */
	std::string cmd = "chmod -R u+rwx '" + path + "' 2>/dev/null; rm -rf '" + path + "'";
	int rc = std::system(cmd.c_str());
	(void)rc;
}

/* ------------------------------------------------------------------------- */
/* Pure helpers                                                              */
/* ------------------------------------------------------------------------- */

void test_preset_math()
{
	assert(compute_power_preset_watts(PowerPreset::Quiet, 210u, 300u) == 210u);
	assert(compute_power_preset_watts(PowerPreset::Balanced, 210u, 300u) == 240u);
	assert(compute_power_preset_watts(PowerPreset::Full, 210u, 300u) == 300u);

	/* 70% of 250 W is 175 W, below the 200 W floor. */
	assert(compute_power_preset_watts(PowerPreset::Quiet, 200u, 250u) == 200u);
	assert(compute_power_preset_watts(PowerPreset::Balanced, 200u, 250u) == 200u);
	assert(compute_power_preset_watts(PowerPreset::Full, 200u, 250u) == 250u);

	/* Round to the nearest 5 W: 70% of 275 W = 192.5 -> 193 -> 195; 80% of 273 W = 218.4 -> 218 -> 220. */
	assert(compute_power_preset_watts(PowerPreset::Quiet, 100u, 275u) == 195u);
	assert(compute_power_preset_watts(PowerPreset::Balanced, 100u, 273u) == 220u);

	assert(compute_power_preset_watts(PowerPreset::None, 210u, 300u) == 0u);
}

void test_fan_curve_parser()
{
	struct cinder_power_fan_curve_point pts[CINDER_POWER_MAX_FAN_CURVE_POINTS] = {};
	uint32_t n = 0u;
	std::string err;

	assert(parse_fan_curve_spec("50:30,65:45,80:70", pts, &n, err) == 0);
	assert(n == 3u);
	assert(pts[0].temp_c == 50u && pts[0].pwm_pct == 30u);
	assert(pts[1].temp_c == 65u && pts[1].pwm_pct == 45u);
	assert(pts[2].temp_c == 80u && pts[2].pwm_pct == 70u);

	assert(parse_fan_curve_spec("40:0", pts, &n, err) == 0 && n == 1u);
	assert(parse_fan_curve_spec("40:10,40:20,50:100,60:100,65535:100", pts, &n, err) == 0 && n == 5u);
	assert(pts[4].temp_c == 65535u);

	/* Failures leave the outputs untouched. */
	n = 99u;
	pts[0].temp_c = 1234u;
	assert(parse_fan_curve_spec("", pts, &n, err) == -EINVAL && !err.empty());
	assert(parse_fan_curve_spec("10:10,20:10,30:10,40:10,50:10,60:10", pts, &n, err) == -EINVAL);
	assert(parse_fan_curve_spec("50", pts, &n, err) == -EINVAL);
	assert(parse_fan_curve_spec("50:30:1", pts, &n, err) == -EINVAL);
	assert(parse_fan_curve_spec("-5:30", pts, &n, err) == -EINVAL);
	assert(parse_fan_curve_spec("50:-3", pts, &n, err) == -EINVAL);
	assert(parse_fan_curve_spec("a:30", pts, &n, err) == -EINVAL);
	assert(parse_fan_curve_spec("50:3x", pts, &n, err) == -EINVAL);
	assert(parse_fan_curve_spec("50: 30", pts, &n, err) == -EINVAL);
	assert(parse_fan_curve_spec("+50:30", pts, &n, err) == -EINVAL);
	assert(parse_fan_curve_spec("50:30,", pts, &n, err) == -EINVAL);
	assert(parse_fan_curve_spec(",50:30", pts, &n, err) == -EINVAL);
	assert(parse_fan_curve_spec("50:101", pts, &n, err) == -EINVAL);
	assert(parse_fan_curve_spec("65536:10", pts, &n, err) == -EINVAL);
	assert(parse_fan_curve_spec("99999999999:10", pts, &n, err) == -EINVAL);
	assert(parse_fan_curve_spec("70:40,60:50", pts, &n, err) == -EINVAL);
	assert(n == 99u && pts[0].temp_c == 1234u);
}

int parse(std::vector<std::string> args, PowerCliParsed &p)
{
	std::string err;
	return parse_power_cli_args(args, p, err);
}

void test_parse_power_cli_args()
{
	PowerCliParsed p;
	std::string err;

	/* show forms */
	assert(parse({}, p) == 0 && p.action == PowerCliParsed::Action::Show && !p.json_out);
	assert(parse({"show"}, p) == 0 && p.action == PowerCliParsed::Action::Show);
	assert(parse({"--json", "--socket", "/tmp/x.sock"}, p) == 0);
	assert(p.action == PowerCliParsed::Action::Show && p.json_out && p.socket_path == "/tmp/x.sock");
	assert(parse({"show", "--socket=/tmp/y.sock"}, p) == 0 && p.socket_path == "/tmp/y.sock");

	/* help forms */
	assert(parse({"-h"}, p) == 0 && p.action == PowerCliParsed::Action::Help);
	assert(parse({"--help"}, p) == 0 && p.action == PowerCliParsed::Action::Help);
	assert(parse({"set", "--help"}, p) == 0 && p.action == PowerCliParsed::Action::Help);
	assert(parse({"reset", "-h"}, p) == 0 && p.action == PowerCliParsed::Action::Help);

	/* set <watts> persists by default */
	assert(parse({"set", "230"}, p) == 0 && p.action == PowerCliParsed::Action::Set);
	assert(p.req.set_mask == CINDER_POWER_FIELD_POWER_LIMIT && p.req.power_limit_w == 230u);
	assert(p.req.flags == CINDER_POWER_SET_FLAG_PERSIST && p.preset == PowerPreset::None);
	assert(p.req.reset_mask == 0u);

	/* --watts form, both spellings */
	assert(parse({"set", "--watts", "225"}, p) == 0 && p.req.power_limit_w == 225u);
	assert(parse({"set", "--watts=226"}, p) == 0 && p.req.power_limit_w == 226u);

	/* presets; the watts are resolved against the live card later */
	assert(parse({"set", "quiet", "--no-save"}, p) == 0);
	assert(p.preset == PowerPreset::Quiet && p.req.set_mask == 0u);
	assert((p.req.flags & CINDER_POWER_SET_FLAG_PERSIST) == 0u);
	assert(parse({"set", "balanced"}, p) == 0 && p.preset == PowerPreset::Balanced);
	assert(parse({"set", "full"}, p) == 0 && p.preset == PowerPreset::Full);
	assert((p.req.flags & CINDER_POWER_SET_FLAG_PERSIST) != 0u);

	/* power + fan knobs */
	assert(parse({"set", "240", "--acoustic-limit", "1800", "--fan-target-temp", "80",
		      "--zero-rpm", "off"}, p) == 0);
	assert(p.req.set_mask == (CINDER_POWER_FIELD_POWER_LIMIT | CINDER_POWER_FIELD_ACOUSTIC_LIMIT |
				  CINDER_POWER_FIELD_FAN_TARGET_TEMP | CINDER_POWER_FIELD_ZERO_RPM));
	assert(p.req.power_limit_w == 240u && p.req.acoustic_limit_rpm == 1800u);
	assert(p.req.fan_target_temp_c == 80u && p.req.zero_rpm_enable == 0u);

	assert(parse({"set", "--acoustic-target=1500", "--fan-min-pwm", "25", "--zero-rpm", "on"}, p) == 0);
	assert(p.req.acoustic_target_rpm == 1500u && p.req.fan_min_pwm_pct == 25u && p.req.zero_rpm_enable == 1u);
	assert(parse({"set", "--zero-rpm", "1"}, p) == 0 && p.req.zero_rpm_enable == 1u);
	assert(parse({"set", "--zero-rpm", "0"}, p) == 0 && p.req.zero_rpm_enable == 0u);

	assert(parse({"set", "--fan-curve", "50:30,75:55,90:85"}, p) == 0);
	assert(p.req.set_mask == CINDER_POWER_FIELD_FAN_CURVE && p.req.fan_curve_count == 3u);
	assert(p.req.fan_curve[2].temp_c == 90u && p.req.fan_curve[2].pwm_pct == 85u);

	assert(parse({"set", "320", "--allow-over-default"}, p) == 0);
	assert(p.req.power_limit_w == 320u);
	assert(p.req.flags == (CINDER_POWER_SET_FLAG_PERSIST | CINDER_POWER_SET_FLAG_ALLOW_OVER_DEFAULT));

	assert(parse({"set", "230", "--json", "--socket", "/tmp/z.sock"}, p) == 0);
	assert(p.json_out && p.socket_path == "/tmp/z.sock");

	/* reset */
	assert(parse({"reset"}, p) == 0 && p.action == PowerCliParsed::Action::Reset);
	assert(p.req.reset_mask == CINDER_POWER_FIELD_ALL && p.req.set_mask == 0u);
	assert(p.req.flags == CINDER_POWER_SET_FLAG_PERSIST);
	assert(parse({"reset", "all"}, p) == 0 && p.req.reset_mask == CINDER_POWER_FIELD_ALL);
	assert(parse({"reset", "fan", "--no-save"}, p) == 0);
	assert(p.req.reset_mask == CINDER_POWER_FIELD_ALL_FAN && p.req.flags == 0u);
	assert(parse({"reset", "acoustic-limit"}, p) == 0 && p.req.reset_mask == CINDER_POWER_FIELD_ACOUSTIC_LIMIT);
	assert(parse({"reset", "watts"}, p) == 0 && p.req.reset_mask == CINDER_POWER_FIELD_POWER_LIMIT);
	assert(parse({"reset", "acoustic-target"}, p) == 0 && p.req.reset_mask == CINDER_POWER_FIELD_ACOUSTIC_TARGET);
	assert(parse({"reset", "fan-target-temp"}, p) == 0 && p.req.reset_mask == CINDER_POWER_FIELD_FAN_TARGET_TEMP);
	assert(parse({"reset", "fan-min-pwm"}, p) == 0 && p.req.reset_mask == CINDER_POWER_FIELD_FAN_MIN_PWM);
	assert(parse({"reset", "zero-rpm"}, p) == 0 && p.req.reset_mask == CINDER_POWER_FIELD_ZERO_RPM);
	assert(parse({"reset", "fan-curve", "--json"}, p) == 0 && p.req.reset_mask == CINDER_POWER_FIELD_FAN_CURVE);

	/* invalid */
	assert(parse_power_cli_args({"set"}, p, err) == -EINVAL && !err.empty());
	assert(parse({"set", "--no-save"}, p) == -EINVAL);
	assert(parse({"set", "230", "--watts", "240"}, p) == -EINVAL);
	assert(parse({"set", "--watts", "240", "230"}, p) == -EINVAL);
	assert(parse({"set", "--watts", "240", "--watts", "230"}, p) == -EINVAL);
	assert(parse({"set", "quiet", "--watts", "240"}, p) == -EINVAL);
	assert(parse({"set", "quiet", "full"}, p) == -EINVAL);
	assert(parse({"set", "loud"}, p) == -EINVAL);
	assert(parse({"set", "-5"}, p) == -EINVAL);
	assert(parse({"set", "23x"}, p) == -EINVAL);
	assert(parse({"set", "--zero-rpm", "maybe"}, p) == -EINVAL);
	assert(parse({"set", "--zero-rpm"}, p) == -EINVAL);
	assert(parse({"set", "--acoustic-limit", "abc"}, p) == -EINVAL);
	assert(parse({"set", "--acoustic-limit", "-1"}, p) == -EINVAL);
	assert(parse({"set", "--fan-target-temp", "80", "--fan-target-temp", "81"}, p) == -EINVAL);
	assert(parse({"set", "--fan-curve", "70:40,60:50"}, p) == -EINVAL);
	assert(parse({"set", "--no-save=1", "230"}, p) == -EINVAL);
	assert(parse({"set", "--bogus", "1"}, p) == -EINVAL);
	assert(parse({"reset", "bogus"}, p) == -EINVAL);
	assert(parse({"reset", "fan", "watts"}, p) == -EINVAL);
	assert(parse({"reset", "--allow-over-default"}, p) == -EINVAL);
	assert(parse({"reset", "--watts", "230"}, p) == -EINVAL);
	assert(parse({"show", "--no-save"}, p) == -EINVAL);
	assert(parse({"show", "230"}, p) == -EINVAL);
	assert(parse({"frobnicate"}, p) == -EINVAL);
	assert(parse({"--socket"}, p) == -EINVAL);
	assert(parse({"--json=1"}, p) == -EINVAL);
}

struct cinder_power_state_resp make_full_state()
{
	struct cinder_power_state_resp st{};
	st.caps_mask = CINDER_POWER_CAP_POWER_LIMIT | CINDER_POWER_CAP_POWER_NOW | CINDER_POWER_CAP_FAN_RPM |
		       CINDER_POWER_CAP_FAN_PWM | CINDER_POWER_CAP_OVERDRIVE | CINDER_POWER_CAP_ACOUSTIC_LIMIT |
		       CINDER_POWER_CAP_ACOUSTIC_TARGET | CINDER_POWER_CAP_FAN_TARGET_TEMP |
		       CINDER_POWER_CAP_FAN_MIN_PWM | CINDER_POWER_CAP_ZERO_RPM | CINDER_POWER_CAP_FAN_CURVE;
	st.source_mask = CINDER_POWER_SRC_SAVED_CONFIG | CINDER_POWER_SRC_LIVE_RPC;
	st.persisted_mask = CINDER_POWER_FIELD_POWER_LIMIT | CINDER_POWER_FIELD_FAN_TARGET_TEMP;
	st.power_now_w = 187u;
	st.power_limit_current_w = 230u;
	st.power_limit_default_w = 300u;
	st.power_limit_min_w = 210u;
	st.power_limit_max_w = 330u;
	st.fan_rpm = 1234u;
	st.fan_pwm_pct = 50u;
	st.fan_pwm_raw = 128u;
	st.acoustic_limit_rpm = { 1800u, 500u, 3500u };
	st.acoustic_target_rpm = { 1500u, 500u, 3500u };
	st.fan_target_temp_c = { 80u, 25u, 100u };
	st.fan_min_pwm_pct = { 20u, 10u, 100u };
	st.zero_rpm_enable = { 0u, 0u, 1u };
	st.fan_curve_count = 3u;
	st.fan_curve_temp_min = 25u;
	st.fan_curve_temp_max = 100u;
	st.fan_curve_pwm_min = 0u;
	st.fan_curve_pwm_max = 100u;
	st.fan_curve[0] = { 50u, 30u };
	st.fan_curve[1] = { 65u, 45u };
	st.fan_curve[2] = { 80u, 70u };
	std::snprintf(st.config_path, sizeof(st.config_path), "/tmp/x/power.json");
	return st;
}

void test_format_human_and_json()
{
	struct cinder_power_state_resp st = make_full_state();

	const std::string h = format_power_state_human(st);
	assert(contains(h, "187 W"));
	assert(contains(h, "230 W"));
	assert(contains(h, "default 300 W"));
	assert(contains(h, "210..330 W"));
	assert(contains(h, "1234 RPM"));
	assert(contains(h, "50% PWM"));
	assert(contains(h, "saved-config, live"));
	assert(contains(h, "/tmp/x/power.json"));
	assert(contains(h, "watts, fan-target-temp"));
	assert(contains(h, "1800 RPM"));
	assert(contains(h, "[500..3500]"));
	assert(contains(h, "80 C"));
	assert(contains(h, "[25..100]"));
	assert(contains(h, "50C:30% 65C:45% 80C:70%"));
	assert(!contains(h, "unsupported by VBIOS"));

	/* OverDrive on, but the VBIOS lacks two knobs. */
	struct cinder_power_state_resp part = st;
	part.caps_mask &= ~(CINDER_POWER_CAP_ACOUSTIC_LIMIT | CINDER_POWER_CAP_FAN_CURVE);
	part.config_path[0] = '\0';
	part.persisted_mask = 0u;
	const std::string hp = format_power_state_human(part);
	assert(contains(hp, "unsupported by VBIOS"));
	assert(contains(hp, "1500 RPM"));
	assert(!contains(hp, "1800 RPM"));
	assert(contains(hp, "persistence disabled"));

	/* OverDrive disabled. */
	struct cinder_power_state_resp nod = st;
	nod.caps_mask = CINDER_POWER_CAP_POWER_LIMIT | CINDER_POWER_CAP_POWER_NOW;
	const std::string hn = format_power_state_human(nod);
	assert(contains(hn, "OverDrive"));
	assert(contains(hn, "disabled or unsupported"));
	assert(!contains(hn, "acoustic limit"));

	/* JSON */
	JsonValue j;
	std::string perr;
	assert(json_parse(format_power_state_json(st), j, &perr) == 0);
	assert(j.is_object());
	assert(j.find("ok")->as_bool() == true);
	assert(j.find("overdrive_supported")->as_bool() == true);
	assert(j.find("power_now_w")->as_int() == 187);
	const JsonValue *pl = j.find("power_limit");
	assert(pl && pl->find("current_w")->as_int() == 230 && pl->find("default_w")->as_int() == 300);
	assert(pl->find("min_w")->as_int() == 210 && pl->find("max_w")->as_int() == 330);
	const JsonValue *fan = j.find("fan");
	assert(fan && fan->find("rpm")->as_int() == 1234 && fan->find("pwm_pct")->as_int() == 50);
	assert(fan->find("pwm_raw")->as_int() == 128);
	assert(j.find("acoustic_limit_rpm")->find("current")->as_int() == 1800);
	assert(j.find("acoustic_limit_rpm")->find("max")->as_int() == 3500);
	assert(j.find("acoustic_target_rpm")->find("current")->as_int() == 1500);
	assert(j.find("fan_target_temp_c")->find("current")->as_int() == 80);
	assert(j.find("fan_min_pwm_pct")->find("min")->as_int() == 10);
	assert(j.find("zero_rpm_enable")->find("current")->as_int() == 0);
	const JsonValue *fc = j.find("fan_curve");
	assert(fc && fc->find("points")->as_array().size() == 3u);
	assert(fc->find("points")->as_array()[1].as_array()[0].as_int() == 65);
	assert(fc->find("points")->as_array()[1].as_array()[1].as_int() == 45);
	assert(fc->find("temp_min")->as_int() == 25 && fc->find("temp_max")->as_int() == 100);
	assert(fc->find("pwm_min")->as_int() == 0 && fc->find("pwm_max")->as_int() == 100);
	const auto &src = j.find("sources")->as_array();
	assert(src.size() == 2u && src[0].as_string() == "saved-config" && src[1].as_string() == "live");
	const auto &pf = j.find("persisted_fields")->as_array();
	assert(pf.size() == 2u && pf[0].as_string() == "watts" && pf[1].as_string() == "fan-target-temp");
	assert(j.find("config_path")->as_string() == "/tmp/x/power.json");
	assert(j.find("persist_err")->as_int() == 0);

	/* Missing capabilities and persistence failure. */
	JsonValue jp;
	part.persist_err = -CINDER_LX_EIO;
	assert(json_parse(format_power_state_json(part), jp, &perr) == 0);
	assert(jp.find("ok")->as_bool() == false);
	assert(jp.find("persist_err")->as_int() == -CINDER_LX_EIO);
	assert(jp.find("acoustic_limit_rpm")->is_null());
	assert(jp.find("fan_curve")->is_null());
	assert(jp.find("config_path")->is_null());
	assert(!jp.find("acoustic_target_rpm")->is_null());

	JsonValue jn;
	assert(json_parse(format_power_state_json(nod), jn, &perr) == 0);
	assert(jn.find("overdrive_supported")->as_bool() == false);
	assert(jn.find("fan")->is_null());
	assert(jn.find("zero_rpm_enable")->is_null());
}

/* ------------------------------------------------------------------------- */
/* Mock hardware + cinderd socket                                            */
/* ------------------------------------------------------------------------- */

struct OdVals {
	uint32_t al, at, ftt, mpwm, zr;
	struct cinder_power_fan_curve_point curve[CINDER_POWER_MAX_FAN_CURVE_POINTS];
};

struct MockHw {
	bool     od_on = true;
	uint32_t cur = 300u, def = 300u, min = 210u, max_od = 330u, max_plain = 300u;
	uint32_t fan_rpm = 1234u, fan_pwm_raw = 128u, power_now = 187u;
	OdVals   live{}, stage{}, boot{};

	MockHw()
	{
		boot.al = 2100u;
		boot.at = 1500u;
		boot.ftt = 83u;
		boot.mpwm = 20u;
		boot.zr = 1u;
		const struct cinder_power_fan_curve_point c[5] = {
			{ 25u, 0u }, { 40u, 15u }, { 55u, 35u }, { 70u, 60u }, { 85u, 100u },
		};
		std::memcpy(boot.curve, c, sizeof(c));
		live = stage = boot;
	}
};

constexpr uint32_t k_al_min = 500u, k_al_max = 3500u, k_ftt_min = 25u, k_ftt_max = 100u;
constexpr uint32_t k_mpwm_min = 10u, k_mpwm_max = 100u;
constexpr uint32_t k_curve_tmin = 25u, k_curve_tmax = 100u, k_curve_pmin = 0u, k_curve_pmax = 100u;

bool in_range(long v, uint32_t lo, uint32_t hi)
{
	return v >= static_cast<long>(lo) && v <= static_cast<long>(hi);
}

int m_get_power_limit(void *ctx, int level, uint32_t *w)
{
	auto *h = static_cast<MockHw *>(ctx);
	switch (level) {
	case CINDER_PWR_LIMIT_MIN:     *w = h->min; return 0;
	case CINDER_PWR_LIMIT_CURRENT: *w = h->cur; return 0;
	case CINDER_PWR_LIMIT_DEFAULT: *w = h->def; return 0;
	case CINDER_PWR_LIMIT_MAX:     *w = h->od_on ? h->max_od : h->max_plain; return 0;
	default:                       return -CINDER_LX_EINVAL;
	}
}

int m_set_power_limit(void *ctx, uint32_t w)
{
	auto *h = static_cast<MockHw *>(ctx);
	if (w < h->min || w > (h->od_on ? h->max_od : h->max_plain))
		return -CINDER_LX_EINVAL;
	h->cur = w;
	return 0;
}

int m_get_power_now(void *ctx, uint32_t *w) { *w = static_cast<MockHw *>(ctx)->power_now; return 0; }
int m_get_fan_rpm(void *ctx, uint32_t *v) { *v = static_cast<MockHw *>(ctx)->fan_rpm; return 0; }
int m_get_fan_pwm(void *ctx, uint32_t *v) { *v = static_cast<MockHw *>(ctx)->fan_pwm_raw; return 0; }
bool m_is_od(void *ctx) { return static_cast<MockHw *>(ctx)->od_on; }

int m_emit_od_text(void *ctx, int clk, char *buf, size_t sz)
{
	auto *h = static_cast<MockHw *>(ctx);
	const OdVals &v = h->live;
	buf[0] = '\0';
	if (!h->od_on)
		return 0;
	switch (clk) {
	case CINDER_OD_FAN_CURVE: {
		int n = std::snprintf(buf, sz, "OD_FAN_CURVE:\n");
		for (int i = 0; i < 5; i++)
			n += std::snprintf(buf + n, sz - static_cast<size_t>(n), "%d: %dC %d%%\n", i,
					   static_cast<int>(v.curve[i].temp_c), static_cast<int>(v.curve[i].pwm_pct));
		n += std::snprintf(buf + n, sz - static_cast<size_t>(n),
				   "OD_RANGE:\nFAN_CURVE(hotspot temp): %uC %uC\nFAN_CURVE(fan speed): %u%% %u%%\n",
				   k_curve_tmin, k_curve_tmax, k_curve_pmin, k_curve_pmax);
		return n;
	}
	case CINDER_OD_ACOUSTIC_LIMIT:
		return std::snprintf(buf, sz, "OD_ACOUSTIC_LIMIT:\n%u\nOD_RANGE:\nACOUSTIC_LIMIT: %u %u\n",
				     v.al, k_al_min, k_al_max);
	case CINDER_OD_ACOUSTIC_TARGET:
		return std::snprintf(buf, sz, "OD_ACOUSTIC_TARGET:\n%u\nOD_RANGE:\nACOUSTIC_TARGET: %u %u\n",
				     v.at, k_al_min, k_al_max);
	case CINDER_OD_FAN_TARGET_TEMPERATURE:
		return std::snprintf(buf, sz, "FAN_TARGET_TEMPERATURE:\n%u\nOD_RANGE:\nTARGET_TEMPERATURE: %u %u\n",
				     v.ftt, k_ftt_min, k_ftt_max);
	case CINDER_OD_FAN_MINIMUM_PWM:
		return std::snprintf(buf, sz, "FAN_MINIMUM_PWM:\n%u\nOD_RANGE:\nMINIMUM_PWM: %u %u\n",
				     v.mpwm, k_mpwm_min, k_mpwm_max);
	case CINDER_OD_FAN_ZERO_RPM_ENABLE:
		return std::snprintf(buf, sz, "FAN_ZERO_RPM_ENABLE:\n%u\nOD_RANGE:\nZERO_RPM_ENABLE: 0 1\n", v.zr);
	default:
		return -CINDER_LX_EINVAL;
	}
}

int m_od_edit(void *ctx, uint32_t cmd, long *in, uint32_t count)
{
	auto *h = static_cast<MockHw *>(ctx);
	OdVals *s = &h->stage;

	if (!h->od_on)
		return -CINDER_LX_EOPNOTSUPP;

	switch (cmd) {
	case CINDER_OD_CMD_COMMIT:
		h->live = h->stage;
		return 0;
	case CINDER_OD_CMD_RESTORE_DEFAULT:
		if (count == 0u) {
			h->stage = h->boot;
		} else {
			assert(count == 1u && in != nullptr);
			switch (in[0]) {
			case CINDER_OD_CMD_FAN_CURVE: std::memcpy(s->curve, h->boot.curve, sizeof(s->curve)); break;
			case CINDER_OD_CMD_ACOUSTIC_LIMIT: s->al = h->boot.al; break;
			case CINDER_OD_CMD_ACOUSTIC_TARGET: s->at = h->boot.at; break;
			case CINDER_OD_CMD_FAN_TARGET_TEMP: s->ftt = h->boot.ftt; break;
			case CINDER_OD_CMD_FAN_MINIMUM_PWM: s->mpwm = h->boot.mpwm; break;
			case CINDER_OD_CMD_FAN_ZERO_RPM_ENABLE: s->zr = h->boot.zr; break;
			default: return -CINDER_LX_EINVAL;
			}
		}
		h->live = h->stage;
		return 0;
	default:
		break;
	}

	switch (cmd) {
	case CINDER_OD_CMD_FAN_CURVE:
		if (count != 3u || in[0] < 0 || in[0] >= 5 || !in_range(in[1], k_curve_tmin, k_curve_tmax) ||
		    !in_range(in[2], k_curve_pmin, k_curve_pmax))
			return -CINDER_LX_EINVAL;
		s->curve[in[0]].temp_c = static_cast<uint16_t>(in[1]);
		s->curve[in[0]].pwm_pct = static_cast<uint16_t>(in[2]);
		return 0;
	case CINDER_OD_CMD_ACOUSTIC_LIMIT:
		if (count != 1u || !in_range(in[0], k_al_min, k_al_max))
			return -CINDER_LX_EINVAL;
		s->al = static_cast<uint32_t>(in[0]);
		return 0;
	case CINDER_OD_CMD_ACOUSTIC_TARGET:
		if (count != 1u || !in_range(in[0], k_al_min, k_al_max))
			return -CINDER_LX_EINVAL;
		s->at = static_cast<uint32_t>(in[0]);
		return 0;
	case CINDER_OD_CMD_FAN_TARGET_TEMP:
		if (count != 1u || !in_range(in[0], k_ftt_min, k_ftt_max))
			return -CINDER_LX_EINVAL;
		s->ftt = static_cast<uint32_t>(in[0]);
		return 0;
	case CINDER_OD_CMD_FAN_MINIMUM_PWM:
		if (count != 1u || !in_range(in[0], k_mpwm_min, k_mpwm_max))
			return -CINDER_LX_EINVAL;
		s->mpwm = static_cast<uint32_t>(in[0]);
		return 0;
	case CINDER_OD_CMD_FAN_ZERO_RPM_ENABLE:
		if (count != 1u || !in_range(in[0], 0u, 1u))
			return -CINDER_LX_EINVAL;
		s->zr = static_cast<uint32_t>(in[0]);
		return 0;
	default:
		return -CINDER_LX_ENOSYS;
	}
}

const struct cinder_power_hw_ops k_mock_ops = {
	m_get_power_limit, m_set_power_limit, m_get_power_now, m_get_fan_rpm,
	m_get_fan_pwm, m_is_od, m_emit_od_text, m_od_edit,
};

void on_request(struct cinder_peer *peer, const struct cinder_msg_hdr *hdr,
		const uint8_t *payload, void *user)
{
	auto *m = static_cast<struct cinderd_power *>(user);
	struct cinder_power_state_resp st{};
	int32_t r;

	switch (hdr->op) {
	case CINDER_OP_POWER_GET:
		r = cinderd_power_get(m, &st);
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r,
					       r == 0 ? &st : nullptr, r == 0 ? sizeof(st) : 0u);
		return;
	case CINDER_OP_POWER_SET: {
		struct cinder_power_set_req rq;
		if (hdr->payload_len != sizeof(rq)) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, nullptr, 0u);
			return;
		}
		std::memcpy(&rq, payload, sizeof(rq));
		r = cinderd_power_apply(m, &rq, &st);
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r,
					       r == 0 ? &st : nullptr, r == 0 ? sizeof(st) : 0u);
		return;
	}
	case CINDER_OP_TELEMETRY: {
		struct cinder_telemetry_resp t{};
		struct cinder_power_telemetry pt;
		cinderd_power_telemetry_snapshot(m, &pt);
		if (pt.power_cap_valid) {
			t.power_cap_w = pt.power_cap_w;
			t.power_cap_default_w = pt.power_cap_default_w;
			t.sensor_valid_mask |= CINDER_SENSOR_POWER_CAP_VALID;
		}
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, 0, &t, sizeof(t));
		return;
	}
	default:
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_ENOTTY, nullptr, 0u);
		return;
	}
}

/* Serves connections one at a time: cmd_power's RPC helpers connect, call, and close. */
struct MockDaemon {
	std::string          dir;
	std::string          sock;
	std::string          cfg;
	MockHw               hw;
	struct cinderd_power *mgr = nullptr;
	int                  lfd = -1;
	std::atomic<bool>    stop{false};
	std::thread          th;

	void start(const std::string &root, const std::string &cfg_path)
	{
		dir = root;
		sock = root + "/d.sock";
		cfg = cfg_path;
		mgr = cinderd_power_create(&k_mock_ops, &hw, cfg.c_str(), true);
		assert(mgr != nullptr);

		lfd = ::socket(AF_UNIX, SOCK_STREAM, 0);
		assert(lfd >= 0);
		struct sockaddr_un addr;
		std::memset(&addr, 0, sizeof(addr));
		addr.sun_family = AF_UNIX;
		assert(sock.size() < sizeof(addr.sun_path));
		std::memcpy(addr.sun_path, sock.c_str(), sock.size() + 1u);
		assert(::bind(lfd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0);
		assert(::listen(lfd, 8) == 0);

		th = std::thread([this] {
			static const struct cinder_peer_callbacks cb = { nullptr, on_request, nullptr };
			while (!stop.load()) {
				struct pollfd pfd = { lfd, POLLIN, 0 };
				if (::poll(&pfd, 1, 20) <= 0)
					continue;
				int fd = ::accept(lfd, nullptr, nullptr);
				if (fd < 0)
					continue;
				(void)cinder_peer_serve(fd, nullptr, &cb, mgr);
			}
		});
	}

	void shutdown()
	{
		stop.store(true);
		if (th.joinable())
			th.join();
		if (lfd >= 0)
			::close(lfd);
		lfd = -1;
		cinderd_power_destroy(mgr);
		mgr = nullptr;
	}
};

struct Run {
	int         rc = -1;
	std::string out;
	std::string err;
};

Run run_power(const std::string &sock, std::vector<std::string> args)
{
	args.push_back("--socket");
	args.push_back(sock);

	char otmpl[] = "/tmp/cinder_pwrcli_out_XXXXXX";
	char etmpl[] = "/tmp/cinder_pwrcli_err_XXXXXX";
	int ofd = ::mkstemp(otmpl);
	int efd = ::mkstemp(etmpl);
	assert(ofd >= 0 && efd >= 0);

	std::fflush(stdout);
	std::fflush(stderr);
	int so = ::dup(1), se = ::dup(2);
	::dup2(ofd, 1);
	::dup2(efd, 2);

	Run r;
	r.rc = cmd_power(InstallPaths{}, args);

	std::fflush(stdout);
	std::fflush(stderr);
	::dup2(so, 1);
	::dup2(se, 2);
	::close(so);
	::close(se);
	::close(ofd);
	::close(efd);
	r.out = slurp(otmpl);
	r.err = slurp(etmpl);
	::unlink(otmpl);
	::unlink(etmpl);
	return r;
}

void test_cmd_power_mock_daemon()
{
	const std::string dir = make_temp_dir();
	const std::string cfg = dir + "/power.json";
	MockDaemon d;
	d.start(dir, cfg);

	/* show */
	Run r = run_power(d.sock, {});
	assert(r.rc == 0);
	assert(contains(r.out, "300 W") && contains(r.out, "default 300 W") && contains(r.out, "210..330 W"));
	assert(contains(r.out, "1234 RPM") && contains(r.out, "boot-default"));
	assert(contains(r.out, cfg.c_str()));
	assert(!file_exists(cfg));

	r = run_power(d.sock, {"show", "--json"});
	assert(r.rc == 0);
	JsonValue j;
	assert(json_parse(r.out, j, nullptr) == 0);
	assert(j.find("power_limit")->find("current_w")->as_int() == 300);
	assert(j.find("fan")->find("pwm_pct")->as_int() == 50);

	/* set 230: applied and persisted */
	r = run_power(d.sock, {"set", "230"});
	assert(r.rc == 0);
	assert(d.hw.cur == 230u);
	assert(contains(r.out, "230 W") && contains(r.out, "live"));
	assert(contains(slurp(cfg), "\"power_limit_w\": 230"));

	/* set quiet --no-save: live only, file untouched */
	r = run_power(d.sock, {"set", "quiet", "--no-save"});
	assert(r.rc == 0);
	assert(d.hw.cur == 210u);
	assert(contains(slurp(cfg), "\"power_limit_w\": 230"));

	/* above the VBIOS default requires --allow-over-default */
	r = run_power(d.sock, {"set", "320"});
	assert(r.rc == 1);
	assert(d.hw.cur == 210u);
	assert(contains(r.err, "--allow-over-default") && contains(r.err, "300 W"));

	r = run_power(d.sock, {"set", "320", "--allow-over-default"});
	assert(r.rc == 0);
	assert(d.hw.cur == 320u);
	{
		const std::string f = slurp(cfg);
		assert(contains(f, "\"power_limit_w\": 320") && contains(f, "\"allow_over_default\": true"));
	}

	/* out of range */
	r = run_power(d.sock, {"set", "500"});
	assert(r.rc == 1 && d.hw.cur == 320u);
	assert(contains(r.err, "cinder power") && contains(r.err, "210..330"));

	/* automatic fan-mode knobs */
	r = run_power(d.sock, {"set", "--acoustic-limit", "1800", "--fan-target-temp", "80"});
	assert(r.rc == 0);
	assert(d.hw.live.al == 1800u && d.hw.live.ftt == 80u);
	assert(contains(r.out, "1800 RPM") && contains(r.out, "80 C"));
	{
		const std::string f = slurp(cfg);
		assert(contains(f, "\"acoustic_limit_rpm\": 1800") && contains(f, "\"fan_target_temp_c\": 80"));
		assert(contains(f, "\"power_limit_w\": 320"));
	}

	/* manual fan curve replaces the automatic group on disk */
	r = run_power(d.sock, {"set", "--fan-curve", "30:10,60:40", "--zero-rpm", "off"});
	assert(r.rc == 0);
	assert(d.hw.live.curve[0].temp_c == 30u && d.hw.live.curve[1].pwm_pct == 40u && d.hw.live.zr == 0u);
	assert(contains(r.out, "30C:10% 60C:40%"));
	{
		const std::string f = slurp(cfg);
		assert(contains(f, "\"fan_curve\": [[30, 10], [60, 40]]") && contains(f, "\"zero_rpm_enable\": 0"));
		assert(!contains(f, "acoustic_limit_rpm"));
	}

	/* conflicting fan modes in one request */
	r = run_power(d.sock, {"set", "--fan-curve", "30:10,60:40", "--fan-min-pwm", "20"});
	assert(r.rc == 1);
	assert(contains(r.err, "conflicting fan modes"));

	/* curve outside the card's range */
	r = run_power(d.sock, {"set", "--fan-curve", "10:10,60:40"});
	assert(r.rc == 1 && contains(r.err, "cinder power"));

	/* --json set */
	r = run_power(d.sock, {"set", "250", "--json"});
	assert(r.rc == 0);
	assert(json_parse(r.out, j, nullptr) == 0);
	assert(j.find("ok")->as_bool() && j.find("power_limit")->find("current_w")->as_int() == 250);
	assert(j.find("persist_err")->as_int() == 0);

	/* error surfaced as JSON too */
	r = run_power(d.sock, {"set", "500", "--json"});
	assert(r.rc == 1);
	assert(json_parse(r.out, j, nullptr) == 0);
	assert(j.find("ok")->as_bool() == false && !j.find("error")->as_string().empty());

	/* OverDrive unavailable */
	d.hw.od_on = false;
	r = run_power(d.sock, {"set", "--acoustic-limit", "1800"});
	assert(r.rc == 1);
	assert(contains(r.err, "acoustic-limit") && contains(r.err, "OverDrive"));
	r = run_power(d.sock, {});
	assert(r.rc == 0 && contains(r.out, "disabled or unsupported"));
	d.hw.od_on = true;

	/* reset everything: defaults restored, saved file removed */
	r = run_power(d.sock, {"reset"});
	assert(r.rc == 0);
	assert(d.hw.cur == 300u);
	assert(d.hw.live.al == d.hw.boot.al && d.hw.live.ftt == d.hw.boot.ftt && d.hw.live.zr == d.hw.boot.zr);
	assert(!file_exists(cfg));
	assert(contains(r.out, "300 W") && contains(r.out, "none"));

	/* targeted reset keeps other saved fields */
	r = run_power(d.sock, {"set", "240", "--fan-min-pwm", "30"});
	assert(r.rc == 0 && d.hw.cur == 240u && d.hw.live.mpwm == 30u);
	r = run_power(d.sock, {"reset", "fan-min-pwm"});
	assert(r.rc == 0 && d.hw.live.mpwm == d.hw.boot.mpwm && d.hw.cur == 240u);
	{
		const std::string f = slurp(cfg);
		assert(contains(f, "\"power_limit_w\": 240") && !contains(f, "fan_min_pwm_pct"));
	}

	/* help needs no daemon */
	r = run_power("/nonexistent/sock", {"set", "--help"});
	assert(r.rc == 0 && contains(r.out, "Usage: cinder power"));

	/* usage errors exit 2 without touching the daemon */
	r = run_power(d.sock, {"set"});
	assert(r.rc == 2 && contains(r.err, "cinder power:"));

	d.shutdown();

	/* daemon unavailable */
	r = run_power(dir + "/gone.sock", {});
	assert(r.rc == 1 && contains(r.err, "cinderd is not running"));
	r = run_power(dir + "/gone.sock", {"set", "230"});
	assert(r.rc == 1 && contains(r.err, "cinderd is not running"));

	rm_rf(dir);
}

void test_cmd_power_persist_failure()
{
	const std::string dir = make_temp_dir();
	/* A regular file where the config's parent directory should be makes every save fail. */
	{
		int fd = ::open((dir + "/blocker").c_str(), O_WRONLY | O_CREAT, 0600);
		assert(fd >= 0);
		::close(fd);
	}
	MockDaemon d;
	d.start(dir, dir + "/blocker/power.json");

	Run r = run_power(d.sock, {"set", "230"});
	assert(r.rc == 1);
	assert(d.hw.cur == 230u);
	assert(contains(r.out, "230 W"));
	assert(contains(r.err, "applied live to GPU, but failed to persist config"));

	r = run_power(d.sock, {"set", "230", "--json"});
	assert(r.rc == 1);
	JsonValue j;
	assert(json_parse(r.out, j, nullptr) == 0);
	assert(j.find("ok")->as_bool() == false && j.find("persist_err")->as_int() != 0);

	/* --no-save never attempts the write. */
	r = run_power(d.sock, {"set", "225", "--no-save"});
	assert(r.rc == 0 && d.hw.cur == 225u);

	d.shutdown();
	rm_rf(dir);
}

} /* namespace */

int main()
{
	test_preset_math();
	test_fan_curve_parser();
	test_parse_power_cli_args();
	test_format_human_and_json();
	test_cmd_power_mock_daemon();
	test_cmd_power_persist_failure();
	std::printf("test_cinder_power_cli: all tests passed\n");
	return 0;
}
