/*
 * Cinder CLI: src/cli/cinder_power.cpp
 *
 * `cinder power [show|set|reset]` argument parsing, presets, state rendering
 * (human and JSON), and the cinderd POWER_GET / POWER_SET client.
 */

#include "cli/cinder_power.h"

#include "cli/cinder_daemon_check.h"
#include "json.h"

#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <limits>

namespace cinder::cli {
namespace {

struct FieldInfo {
	uint32_t    field; /* CINDER_POWER_FIELD_* */
	uint32_t    cap;   /* CINDER_POWER_CAP_* required to control the field */
	const char *name;  /* reset target / persisted-field name */
};

const FieldInfo k_fields[] = {
	{ CINDER_POWER_FIELD_POWER_LIMIT,     CINDER_POWER_CAP_POWER_LIMIT,     "watts" },
	{ CINDER_POWER_FIELD_ACOUSTIC_LIMIT,  CINDER_POWER_CAP_ACOUSTIC_LIMIT,  "acoustic-limit" },
	{ CINDER_POWER_FIELD_ACOUSTIC_TARGET, CINDER_POWER_CAP_ACOUSTIC_TARGET, "acoustic-target" },
	{ CINDER_POWER_FIELD_FAN_TARGET_TEMP, CINDER_POWER_CAP_FAN_TARGET_TEMP, "fan-target-temp" },
	{ CINDER_POWER_FIELD_FAN_MIN_PWM,     CINDER_POWER_CAP_FAN_MIN_PWM,     "fan-min-pwm" },
	{ CINDER_POWER_FIELD_ZERO_RPM,        CINDER_POWER_CAP_ZERO_RPM,        "zero-rpm" },
	{ CINDER_POWER_FIELD_FAN_CURVE,       CINDER_POWER_CAP_FAN_CURVE,       "fan-curve" },
};

/* Fan modes the SMU treats as mutually exclusive within one request. */
constexpr uint32_t k_group_curve  = CINDER_POWER_FIELD_FAN_CURVE;
constexpr uint32_t k_group_legacy = CINDER_POWER_FIELD_FAN_MIN_PWM;
constexpr uint32_t k_group_auto   = CINDER_POWER_FIELD_ACOUSTIC_LIMIT |
				    CINDER_POWER_FIELD_ACOUSTIC_TARGET |
				    CINDER_POWER_FIELD_FAN_TARGET_TEMP;

#if defined(__GNUC__)
__attribute__((format(printf, 1, 2)))
#endif
std::string strf(const char *fmt, ...)
{
	char buf[512];
	va_list ap;
	va_start(ap, fmt);
	int n = std::vsnprintf(buf, sizeof(buf), fmt, ap);
	va_end(ap);
	if (n < 0)
		return std::string();
	if (static_cast<size_t>(n) < sizeof(buf))
		return std::string(buf, static_cast<size_t>(n));
	std::string big(static_cast<size_t>(n) + 1u, '\0');
	va_start(ap, fmt);
	std::vsnprintf(big.data(), big.size(), fmt, ap);
	va_end(ap);
	big.resize(static_cast<size_t>(n));
	return big;
}

/* Strict unsigned base-10: digits only, no sign/space/prefix, value <= max. */
bool parse_u32(std::string_view s, uint32_t max, uint32_t &out)
{
	if (s.empty())
		return false;
	uint64_t v = 0u;
	for (char c : s) {
		if (c < '0' || c > '9')
			return false;
		v = v * 10u + static_cast<uint64_t>(c - '0');
		if (v > max)
			return false;
	}
	out = static_cast<uint32_t>(v);
	return true;
}

uint32_t round_to_5(uint32_t raw)
{
	return ((raw + 2u) / 5u) * 5u;
}

uint32_t clamp_u32(uint32_t v, uint32_t lo, uint32_t hi)
{
	if (v < lo)
		v = lo;
	if (v > hi)
		v = hi;
	return v;
}

std::string usage_text()
{
	return
		"Usage: cinder power [show] [--json] [--socket PATH]\n"
		"       cinder power set [WATTS|quiet|balanced|full] [options]\n"
		"       cinder power reset [TARGET] [--no-save] [--json] [--socket PATH]\n"
		"\n"
		"View or set the R9700 power cap and OverDrive fan/acoustic controls via cinderd.\n"
		"\n"
		"show                      Print live power draw, cap, fan, and OverDrive knobs (default)\n"
		"set                       Apply a power cap and/or fan controls; saved to power.json unless --no-save\n"
		"reset                     Restore VBIOS defaults and drop the saved setting\n"
		"\n"
		"Power limit (set):\n"
		"  WATTS | --watts W       Power cap in watts (within the card's supported range)\n"
		"  quiet                   70% of the default cap (rounded to 5 W)\n"
		"  balanced                80% of the default cap (rounded to 5 W)\n"
		"  full                    The default (stock VBIOS) cap\n"
		"  --allow-over-default    Permit a cap above the VBIOS default\n"
		"\n"
		"Fan controls (set; one fan mode per request):\n"
		"  --acoustic-limit RPM    Acoustic limit    \\\n"
		"  --acoustic-target RPM   Acoustic target    } automatic fan mode\n"
		"  --fan-target-temp C     Fan target temp   /\n"
		"  --fan-min-pwm PCT       Minimum fan PWM (legacy automatic fan mode)\n"
		"  --fan-curve T:P,...     Manual fan curve, 1-5 points of TEMP_C:PWM_PCT with rising temps\n"
		"  --zero-rpm on|off       Allow the fans to stop at idle (combines with any fan mode)\n"
		"\n"
		"Reset TARGET: all (default) | watts | fan | acoustic-limit | acoustic-target |\n"
		"              fan-target-temp | fan-min-pwm | zero-rpm | fan-curve\n"
		"\n"
		"Common options:\n"
		"  --no-save               Apply to the GPU without writing power.json\n"
		"  --json                  Machine-readable output\n"
		"  --socket PATH           cinderd socket (default: $CINDER_SOCKET or the standard path)\n"
		"  -h, --help              Show this help\n"
		"\n"
		"Examples:\n"
		"  cinder power\n"
		"  cinder power set 230\n"
		"  cinder power set quiet --no-save\n"
		"  cinder power set --acoustic-limit 1800 --fan-target-temp 80\n"
		"  cinder power set --fan-curve 50:30,65:45,80:70 --zero-rpm off\n"
		"  cinder power reset fan\n";
}

std::string join_names(uint32_t mask)
{
	std::string out;
	for (const auto &f : k_fields) {
		if (!(mask & f.field))
			continue;
		if (!out.empty())
			out += ", ";
		out += f.name;
	}
	return out;
}

/* ------------------------------------------------------------------------- */
/* Rendering                                                                 */
/* ------------------------------------------------------------------------- */

std::string source_list(uint32_t mask)
{
	static const struct { uint32_t bit; const char *name; } k_src[] = {
		{ CINDER_POWER_SRC_BOOT_DEFAULT, "boot-default" },
		{ CINDER_POWER_SRC_SAVED_CONFIG, "saved-config" },
		{ CINDER_POWER_SRC_CLI_OVERRIDE, "cli-override" },
		{ CINDER_POWER_SRC_LIVE_RPC,     "live" },
	};
	std::string out;
	for (const auto &s : k_src) {
		if (!(mask & s.bit))
			continue;
		if (!out.empty())
			out += ", ";
		out += s.name;
	}
	return out;
}

void append_knob(std::string &out, const char *label, uint32_t caps, uint32_t cap_bit,
		 const struct cinder_power_range_u32 &r, const char *unit)
{
	if (!(caps & cap_bit)) {
		out += strf("  %-17s unsupported by VBIOS\n", label);
		return;
	}
	out += strf("  %-17s %u%s%s  [%u..%u]\n", label, r.current, unit[0] ? " " : "", unit, r.min, r.max);
}

JsonValue range_json(const struct cinder_power_range_u32 &r)
{
	JsonValue o = JsonValue::make_object();
	o["current"] = static_cast<uint32_t>(r.current);
	o["min"]     = static_cast<uint32_t>(r.min);
	o["max"]     = static_cast<uint32_t>(r.max);
	return o;
}

JsonValue knob_json(uint32_t caps, uint32_t cap_bit, const struct cinder_power_range_u32 &r)
{
	if (!(caps & cap_bit))
		return JsonValue(nullptr);
	return range_json(r);
}

/* ------------------------------------------------------------------------- */
/* Daemon I/O                                                                */
/* ------------------------------------------------------------------------- */

int32_t power_get(const std::string &sock, struct cinder_power_state_resp &st)
{
	st = cinder_power_state_resp{};
	int32_t rc = cinder_rpc_once(sock.c_str(), 5000u, CINDER_OP_POWER_GET,
				     nullptr, 0u, &st, sizeof(st));
	st.config_path[sizeof(st.config_path) - 1u] = '\0';
	return rc;
}

int32_t power_set(const std::string &sock, const struct cinder_power_set_req &req,
		  struct cinder_power_state_resp &st)
{
	st = cinder_power_state_resp{};
	int32_t rc = cinder_rpc_once(sock.c_str(), 5000u, CINDER_OP_POWER_SET,
				     &req, sizeof(req), &st, sizeof(st));
	st.config_path[sizeof(st.config_path) - 1u] = '\0';
	return rc;
}

std::string describe_wire_errno(int32_t rc)
{
	switch (-rc) {
	case CINDER_LX_ENODEV:
		return "cinderd has no GPU power manager (no R9700 attached, or GPU initialization failed)";
	case CINDER_LX_ETIMEDOUT:
		return "timed out waiting for cinderd";
	default:
		break;
	}
	int32_t host = cinder_wire_errno(rc, CINDER_ERRNO_WIRE_TO_HOST);
	return std::strerror(host < 0 ? -host : host);
}

const struct cinder_power_range_u32 *range_for(const struct cinder_power_state_resp &st, uint32_t field)
{
	switch (field) {
	case CINDER_POWER_FIELD_ACOUSTIC_LIMIT:  return &st.acoustic_limit_rpm;
	case CINDER_POWER_FIELD_ACOUSTIC_TARGET: return &st.acoustic_target_rpm;
	case CINDER_POWER_FIELD_FAN_TARGET_TEMP: return &st.fan_target_temp_c;
	case CINDER_POWER_FIELD_FAN_MIN_PWM:     return &st.fan_min_pwm_pct;
	case CINDER_POWER_FIELD_ZERO_RPM:        return &st.zero_rpm_enable;
	default:                                 return nullptr;
	}
}

uint32_t value_for(const struct cinder_power_set_req &req, uint32_t field)
{
	switch (field) {
	case CINDER_POWER_FIELD_ACOUSTIC_LIMIT:  return req.acoustic_limit_rpm;
	case CINDER_POWER_FIELD_ACOUSTIC_TARGET: return req.acoustic_target_rpm;
	case CINDER_POWER_FIELD_FAN_TARGET_TEMP: return req.fan_target_temp_c;
	case CINDER_POWER_FIELD_FAN_MIN_PWM:     return req.fan_min_pwm_pct;
	case CINDER_POWER_FIELD_ZERO_RPM:        return req.zero_rpm_enable;
	default:                                 return 0u;
	}
}

/* Turn a daemon rejection of a POWER_SET into an actionable message. */
std::string explain_set_error(const std::string &sock, const struct cinder_power_set_req &req, int32_t rc)
{
	struct cinder_power_state_resp st{};
	const bool have = power_get(sock, st) == 0;
	const uint32_t touched = req.set_mask | req.reset_mask;

	switch (-rc) {
	case CINDER_LX_EPERM: {
		std::string m = strf("a %u W power cap is above this card's default", req.power_limit_w);
		if (have)
			m = strf("a %u W power cap is above this card's default of %u W",
				 req.power_limit_w, st.power_limit_default_w);
		m += "; pass --allow-over-default if that is intentional";
		return m;
	}
	case CINDER_LX_EOPNOTSUPP: {
		uint32_t missing = 0u;
		if (have) {
			for (const auto &f : k_fields)
				if ((touched & f.field) && !(st.caps_mask & f.cap))
					missing |= f.field;
		}
		std::string m;
		if (missing != 0u)
			m = strf("this GPU's VBIOS does not support: %s", join_names(missing).c_str());
		else
			m = "a requested control is not supported by this GPU's VBIOS or by the current OverDrive state";
		if (have && !(st.caps_mask & CINDER_POWER_CAP_OVERDRIVE))
			m += "; OverDrive is disabled (run cinderd without --no-overdrive)";
		else
			m += "; run `cinder power` to see the controls this card exposes";
		return m;
	}
	case CINDER_LX_ERANGE: {
		std::string m;
		if (have) {
			if ((req.set_mask & CINDER_POWER_FIELD_POWER_LIMIT) &&
			    (req.power_limit_w < st.power_limit_min_w || req.power_limit_w > st.power_limit_max_w))
				m += strf("%u W is outside this card's power range %u..%u W; ",
					  req.power_limit_w, st.power_limit_min_w, st.power_limit_max_w);
			for (const auto &f : k_fields) {
				const struct cinder_power_range_u32 *r = range_for(st, f.field);
				if (!r || !(req.set_mask & f.field))
					continue;
				const uint32_t v = value_for(req, f.field);
				if (v < r->min || v > r->max)
					m += strf("%s %u is outside %u..%u; ", f.name, v, r->min, r->max);
			}
		}
		if (m.empty())
			m = "a requested value is outside the range this GPU supports; ";
		m += "run `cinder power` to see the valid ranges";
		return m;
	}
	case CINDER_LX_EINVAL: {
		const int groups = ((req.set_mask & k_group_curve) != 0u) +
				   ((req.set_mask & k_group_legacy) != 0u) +
				   ((req.set_mask & k_group_auto) != 0u);
		if (groups > 1)
			return "conflicting fan modes: --fan-curve, --fan-min-pwm, and "
			       "--acoustic-limit/--acoustic-target/--fan-target-temp cannot be combined "
			       "in one request";
		return "cinderd rejected the request as invalid (check the fan curve points and option values)";
	}
	default:
		return describe_wire_errno(rc);
	}
}

void emit_error(const std::string &msg, int32_t rc, bool json_out)
{
	std::fprintf(stderr, "cinder power: %s\n", msg.c_str());
	if (json_out) {
		JsonValue j = JsonValue::make_object();
		j["ok"]    = false;
		j["error"] = msg;
		j["errno"] = rc;
		std::string s = json_stringify(j) + "\n";
		std::fwrite(s.data(), 1u, s.size(), stdout);
	}
}

} /* namespace */

/* ------------------------------------------------------------------------- */
/* Pure helpers                                                              */
/* ------------------------------------------------------------------------- */

uint32_t compute_power_preset_watts(PowerPreset preset, uint32_t min_w, uint32_t default_w)
{
	uint32_t pct;
	switch (preset) {
	case PowerPreset::Quiet:    pct = 70u; break;
	case PowerPreset::Balanced: pct = 80u; break;
	case PowerPreset::Full:     return default_w;
	default:                    return 0u;
	}
	const uint64_t raw64 = (static_cast<uint64_t>(default_w) * pct + 50u) / 100u;
	const uint32_t raw = raw64 > std::numeric_limits<uint32_t>::max() - 2u
				     ? std::numeric_limits<uint32_t>::max() - 2u
				     : static_cast<uint32_t>(raw64);
	/* min_w > default_w is nonsensical; the default cap wins. */
	return clamp_u32(round_to_5(raw), min_w < default_w ? min_w : default_w, default_w);
}

int parse_fan_curve_spec(std::string_view spec,
			 struct cinder_power_fan_curve_point *out_pts,
			 uint32_t *out_count,
			 std::string &err)
{
	struct cinder_power_fan_curve_point pts[CINDER_POWER_MAX_FAN_CURVE_POINTS] = {};
	uint32_t count = 0u;

	if (spec.empty()) {
		err = "fan curve is empty (expected TEMP:PWM[,TEMP:PWM...])";
		return -EINVAL;
	}
	size_t pos = 0u;
	while (true) {
		const size_t comma = spec.find(',', pos);
		const std::string_view item = spec.substr(pos, comma == std::string_view::npos
							       ? std::string_view::npos : comma - pos);
		if (count >= CINDER_POWER_MAX_FAN_CURVE_POINTS) {
			err = strf("fan curve has more than %u points", CINDER_POWER_MAX_FAN_CURVE_POINTS);
			return -EINVAL;
		}
		const size_t colon = item.find(':');
		uint32_t t = 0u, p = 0u;
		if (colon == std::string_view::npos || item.find(':', colon + 1u) != std::string_view::npos) {
			err = strf("invalid fan curve point '%.*s' (expected TEMP:PWM)",
				   static_cast<int>(item.size()), item.data());
			return -EINVAL;
		}
		if (!parse_u32(item.substr(0u, colon), 65535u, t)) {
			err = strf("invalid temperature in fan curve point '%.*s' (expected 0..65535)",
				   static_cast<int>(item.size()), item.data());
			return -EINVAL;
		}
		if (!parse_u32(item.substr(colon + 1u), 100u, p)) {
			err = strf("invalid PWM in fan curve point '%.*s' (expected 0..100)",
				   static_cast<int>(item.size()), item.data());
			return -EINVAL;
		}
		if (count > 0u && t < pts[count - 1u].temp_c) {
			err = strf("fan curve temperatures must not decrease (%u after %u)",
				   t, static_cast<uint32_t>(pts[count - 1u].temp_c));
			return -EINVAL;
		}
		pts[count].temp_c  = static_cast<uint16_t>(t);
		pts[count].pwm_pct = static_cast<uint16_t>(p);
		++count;
		if (comma == std::string_view::npos)
			break;
		pos = comma + 1u;
	}
	std::memcpy(out_pts, pts, sizeof(pts));
	*out_count = count;
	return 0;
}

int parse_power_cli_args(const std::vector<std::string> &args,
			 PowerCliParsed &out,
			 std::string &err)
{
	out = PowerCliParsed{};
	err.clear();

	size_t i = 0u;
	PowerCliParsed::Action action = PowerCliParsed::Action::Show;
	if (!args.empty() && !args[0].empty() && args[0][0] != '-') {
		const std::string &sub = args[0];
		if (sub == "show") {
			action = PowerCliParsed::Action::Show;
		} else if (sub == "set") {
			action = PowerCliParsed::Action::Set;
		} else if (sub == "reset") {
			action = PowerCliParsed::Action::Reset;
		} else if (sub == "help") {
			out.action = PowerCliParsed::Action::Help;
			return 0;
		} else {
			err = "unknown subcommand '" + sub + "' (expected show, set, or reset)";
			return -EINVAL;
		}
		i = 1u;
	}
	out.action = action;
	const bool is_set   = action == PowerCliParsed::Action::Set;
	const bool is_reset = action == PowerCliParsed::Action::Reset;

	bool no_save = false, allow_over = false, power_specified = false, have_target = false;

	for (; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "-h" || a == "--help") {
			out = PowerCliParsed{};
			out.action = PowerCliParsed::Action::Help;
			return 0;
		}

		if (a.empty() || a[0] != '-') {
			/* Positional */
			if (is_set) {
				if (power_specified) {
					err = "power limit specified more than once "
					      "(WATTS/preset and --watts are mutually exclusive)";
					return -EINVAL;
				}
				if (a == "quiet") {
					out.preset = PowerPreset::Quiet;
				} else if (a == "balanced") {
					out.preset = PowerPreset::Balanced;
				} else if (a == "full") {
					out.preset = PowerPreset::Full;
				} else {
					uint32_t w = 0u;
					if (!parse_u32(a, std::numeric_limits<uint32_t>::max(), w)) {
						err = "invalid power limit '" + a +
						      "' (expected watts or quiet|balanced|full)";
						return -EINVAL;
					}
					out.req.power_limit_w = w;
					out.req.set_mask |= CINDER_POWER_FIELD_POWER_LIMIT;
				}
				power_specified = true;
			} else if (is_reset) {
				if (have_target) {
					err = "reset takes a single target";
					return -EINVAL;
				}
				have_target = true;
				if (a == "all")
					out.req.reset_mask = CINDER_POWER_FIELD_ALL;
				else if (a == "fan")
					out.req.reset_mask = CINDER_POWER_FIELD_ALL_FAN;
				else {
					uint32_t mask = 0u;
					for (const auto &f : k_fields)
						if (a == f.name)
							mask = f.field;
					if (mask == 0u) {
						err = "unknown reset target '" + a +
						      "' (expected all, watts, fan, acoustic-limit, acoustic-target, "
						      "fan-target-temp, fan-min-pwm, zero-rpm, or fan-curve)";
						return -EINVAL;
					}
					out.req.reset_mask = mask;
				}
			} else {
				err = "unexpected argument '" + a + "'";
				return -EINVAL;
			}
			continue;
		}

		if (a.size() < 3u || a[1] != '-') {
			err = "unknown option '" + a + "'";
			return -EINVAL;
		}

		std::string name = a, inline_val;
		bool has_inline = false;
		if (const size_t eq = a.find('='); eq != std::string::npos) {
			name       = a.substr(0u, eq);
			inline_val = a.substr(eq + 1u);
			has_inline = true;
		}
		auto take = [&](std::string &v) -> bool {
			if (has_inline) {
				v = inline_val;
				return true;
			}
			if (i + 1u < args.size()) {
				v = args[++i];
				return true;
			}
			err = name + " requires a value";
			return false;
		};
		auto flag_only = [&]() -> bool {
			if (has_inline) {
				err = name + " does not take a value";
				return false;
			}
			return true;
		};
		auto knob = [&](uint32_t field, uint32_t &dest) -> bool {
			std::string v;
			if (!take(v))
				return false;
			if (out.req.set_mask & field) {
				err = name + " specified more than once";
				return false;
			}
			uint32_t n = 0u;
			if (!parse_u32(v, std::numeric_limits<uint32_t>::max(), n)) {
				err = "invalid value '" + v + "' for " + name + " (expected a non-negative integer)";
				return false;
			}
			dest = n;
			out.req.set_mask |= field;
			return true;
		};

		if (name == "--json") {
			if (!flag_only())
				return -EINVAL;
			out.json_out = true;
		} else if (name == "--socket") {
			if (!take(out.socket_path))
				return -EINVAL;
			if (out.socket_path.empty()) {
				err = "--socket requires a non-empty path";
				return -EINVAL;
			}
		} else if ((is_set || is_reset) && name == "--no-save") {
			if (!flag_only())
				return -EINVAL;
			no_save = true;
		} else if (is_set && name == "--allow-over-default") {
			if (!flag_only())
				return -EINVAL;
			allow_over = true;
		} else if (is_set && name == "--watts") {
			if (power_specified) {
				err = "power limit specified more than once "
				      "(WATTS/preset and --watts are mutually exclusive)";
				return -EINVAL;
			}
			if (!knob(CINDER_POWER_FIELD_POWER_LIMIT, out.req.power_limit_w))
				return -EINVAL;
			power_specified = true;
		} else if (is_set && name == "--acoustic-limit") {
			if (!knob(CINDER_POWER_FIELD_ACOUSTIC_LIMIT, out.req.acoustic_limit_rpm))
				return -EINVAL;
		} else if (is_set && name == "--acoustic-target") {
			if (!knob(CINDER_POWER_FIELD_ACOUSTIC_TARGET, out.req.acoustic_target_rpm))
				return -EINVAL;
		} else if (is_set && name == "--fan-target-temp") {
			if (!knob(CINDER_POWER_FIELD_FAN_TARGET_TEMP, out.req.fan_target_temp_c))
				return -EINVAL;
		} else if (is_set && name == "--fan-min-pwm") {
			if (!knob(CINDER_POWER_FIELD_FAN_MIN_PWM, out.req.fan_min_pwm_pct))
				return -EINVAL;
		} else if (is_set && name == "--zero-rpm") {
			std::string v;
			if (!take(v))
				return -EINVAL;
			if (out.req.set_mask & CINDER_POWER_FIELD_ZERO_RPM) {
				err = "--zero-rpm specified more than once";
				return -EINVAL;
			}
			if (v == "on" || v == "1") {
				out.req.zero_rpm_enable = 1u;
			} else if (v == "off" || v == "0") {
				out.req.zero_rpm_enable = 0u;
			} else {
				err = "invalid value '" + v + "' for --zero-rpm (expected on, off, 1, or 0)";
				return -EINVAL;
			}
			out.req.set_mask |= CINDER_POWER_FIELD_ZERO_RPM;
		} else if (is_set && name == "--fan-curve") {
			std::string v;
			if (!take(v))
				return -EINVAL;
			if (out.req.set_mask & CINDER_POWER_FIELD_FAN_CURVE) {
				err = "--fan-curve specified more than once";
				return -EINVAL;
			}
			if (parse_fan_curve_spec(v, out.req.fan_curve, &out.req.fan_curve_count, err) != 0)
				return -EINVAL;
			out.req.set_mask |= CINDER_POWER_FIELD_FAN_CURVE;
		} else {
			err = "unknown option '" + name + "'";
			return -EINVAL;
		}
	}

	if (is_set && !power_specified && out.req.set_mask == 0u) {
		err = "set needs a power limit (WATTS, quiet, balanced, full) or at least one fan option";
		return -EINVAL;
	}
	if (is_reset && !have_target)
		out.req.reset_mask = CINDER_POWER_FIELD_ALL;
	if (is_set || is_reset) {
		out.req.flags = no_save ? 0u : CINDER_POWER_SET_FLAG_PERSIST;
		if (allow_over)
			out.req.flags |= CINDER_POWER_SET_FLAG_ALLOW_OVER_DEFAULT;
	}
	return 0;
}

/* ------------------------------------------------------------------------- */
/* State rendering                                                           */
/* ------------------------------------------------------------------------- */

std::string format_power_state_human(const struct cinder_power_state_resp &st)
{
	std::string out;
	const uint32_t caps = st.caps_mask;

	out += "Power\n";
	if (caps & CINDER_POWER_CAP_POWER_NOW)
		out += strf("  %-17s %u W\n", "draw", st.power_now_w);
	if (caps & CINDER_POWER_CAP_POWER_LIMIT)
		out += strf("  %-17s %u W  (default %u W, range %u..%u W)\n", "cap",
			    st.power_limit_current_w, st.power_limit_default_w,
			    st.power_limit_min_w, st.power_limit_max_w);
	else
		out += strf("  %-17s unsupported by this GPU\n", "cap");

	if ((caps & CINDER_POWER_CAP_FAN_RPM) && (caps & CINDER_POWER_CAP_FAN_PWM))
		out += strf("  %-17s %u RPM (%u%% PWM)\n", "fan", st.fan_rpm, st.fan_pwm_pct);
	else if (caps & CINDER_POWER_CAP_FAN_RPM)
		out += strf("  %-17s %u RPM\n", "fan", st.fan_rpm);
	else if (caps & CINDER_POWER_CAP_FAN_PWM)
		out += strf("  %-17s %u%% PWM\n", "fan", st.fan_pwm_pct);

	const std::string src = source_list(st.source_mask);
	out += strf("  %-17s %s\n", "source", src.empty() ? "none" : src.c_str());

	if (st.config_path[0] != '\0') {
		const std::string saved = join_names(st.persisted_mask);
		out += strf("  %-17s %s\n", "config", st.config_path);
		out += strf("  %-17s %s\n", "saved", saved.empty() ? "none" : saved.c_str());
	} else {
		out += strf("  %-17s persistence disabled\n", "config");
	}

	out += "OverDrive\n";
	if (!(caps & CINDER_POWER_CAP_OVERDRIVE)) {
		out += "  disabled or unsupported (fan and acoustic controls unavailable)\n";
		return out;
	}
	append_knob(out, "acoustic limit", caps, CINDER_POWER_CAP_ACOUSTIC_LIMIT, st.acoustic_limit_rpm, "RPM");
	append_knob(out, "acoustic target", caps, CINDER_POWER_CAP_ACOUSTIC_TARGET, st.acoustic_target_rpm, "RPM");
	append_knob(out, "fan target temp", caps, CINDER_POWER_CAP_FAN_TARGET_TEMP, st.fan_target_temp_c, "C");
	append_knob(out, "fan min PWM", caps, CINDER_POWER_CAP_FAN_MIN_PWM, st.fan_min_pwm_pct, "%");
	if (caps & CINDER_POWER_CAP_ZERO_RPM)
		out += strf("  %-17s %s  [%u..%u]\n", "zero RPM",
			    st.zero_rpm_enable.current ? "on" : "off",
			    st.zero_rpm_enable.min, st.zero_rpm_enable.max);
	else
		out += strf("  %-17s unsupported by VBIOS\n", "zero RPM");

	if (caps & CINDER_POWER_CAP_FAN_CURVE) {
		std::string pts;
		const uint32_t n = st.fan_curve_count < CINDER_POWER_MAX_FAN_CURVE_POINTS
					   ? st.fan_curve_count : CINDER_POWER_MAX_FAN_CURVE_POINTS;
		for (uint32_t i = 0u; i < n; ++i) {
			if (i)
				pts += ' ';
			pts += strf("%uC:%u%%", static_cast<unsigned>(st.fan_curve[i].temp_c),
				    static_cast<unsigned>(st.fan_curve[i].pwm_pct));
		}
		if (pts.empty())
			pts = "no points reported";
		out += strf("  %-17s %s  [temp %u..%u C, pwm %u..%u %%]\n", "fan curve", pts.c_str(),
			    st.fan_curve_temp_min, st.fan_curve_temp_max,
			    st.fan_curve_pwm_min, st.fan_curve_pwm_max);
	} else {
		out += strf("  %-17s unsupported by VBIOS\n", "fan curve");
	}
	return out;
}

std::string format_power_state_json(const struct cinder_power_state_resp &st)
{
	const uint32_t caps = st.caps_mask;
	JsonValue root = JsonValue::make_object();

	root["ok"]                 = (st.persist_err == 0);
	root["overdrive_supported"] = ((caps & CINDER_POWER_CAP_OVERDRIVE) != 0u);
	root["power_now_w"] = (caps & CINDER_POWER_CAP_POWER_NOW)
				      ? JsonValue(static_cast<uint32_t>(st.power_now_w))
				      : JsonValue(nullptr);

	if (caps & CINDER_POWER_CAP_POWER_LIMIT) {
		JsonValue pl = JsonValue::make_object();
		pl["current_w"] = static_cast<uint32_t>(st.power_limit_current_w);
		pl["default_w"] = static_cast<uint32_t>(st.power_limit_default_w);
		pl["min_w"]     = static_cast<uint32_t>(st.power_limit_min_w);
		pl["max_w"]     = static_cast<uint32_t>(st.power_limit_max_w);
		root["power_limit"] = std::move(pl);
	} else {
		root["power_limit"] = JsonValue(nullptr);
	}

	if (caps & (CINDER_POWER_CAP_FAN_RPM | CINDER_POWER_CAP_FAN_PWM)) {
		JsonValue fan = JsonValue::make_object();
		fan["rpm"]     = (caps & CINDER_POWER_CAP_FAN_RPM)
					 ? JsonValue(static_cast<uint32_t>(st.fan_rpm)) : JsonValue(nullptr);
		fan["pwm_pct"] = (caps & CINDER_POWER_CAP_FAN_PWM)
					 ? JsonValue(static_cast<uint32_t>(st.fan_pwm_pct)) : JsonValue(nullptr);
		fan["pwm_raw"] = (caps & CINDER_POWER_CAP_FAN_PWM)
					 ? JsonValue(static_cast<uint32_t>(st.fan_pwm_raw)) : JsonValue(nullptr);
		root["fan"] = std::move(fan);
	} else {
		root["fan"] = JsonValue(nullptr);
	}

	root["acoustic_limit_rpm"]  = knob_json(caps, CINDER_POWER_CAP_ACOUSTIC_LIMIT, st.acoustic_limit_rpm);
	root["acoustic_target_rpm"] = knob_json(caps, CINDER_POWER_CAP_ACOUSTIC_TARGET, st.acoustic_target_rpm);
	root["fan_target_temp_c"]   = knob_json(caps, CINDER_POWER_CAP_FAN_TARGET_TEMP, st.fan_target_temp_c);
	root["fan_min_pwm_pct"]     = knob_json(caps, CINDER_POWER_CAP_FAN_MIN_PWM, st.fan_min_pwm_pct);
	root["zero_rpm_enable"]     = knob_json(caps, CINDER_POWER_CAP_ZERO_RPM, st.zero_rpm_enable);

	if (caps & CINDER_POWER_CAP_FAN_CURVE) {
		JsonValue curve = JsonValue::make_object();
		JsonValue pts   = JsonValue::make_array();
		const uint32_t n = st.fan_curve_count < CINDER_POWER_MAX_FAN_CURVE_POINTS
					   ? st.fan_curve_count : CINDER_POWER_MAX_FAN_CURVE_POINTS;
		for (uint32_t i = 0u; i < n; ++i) {
			JsonValue pt = JsonValue::make_array();
			pt.push_back(JsonValue(static_cast<uint32_t>(st.fan_curve[i].temp_c)));
			pt.push_back(JsonValue(static_cast<uint32_t>(st.fan_curve[i].pwm_pct)));
			pts.push_back(std::move(pt));
		}
		curve["points"]   = std::move(pts);
		curve["temp_min"] = static_cast<uint32_t>(st.fan_curve_temp_min);
		curve["temp_max"] = static_cast<uint32_t>(st.fan_curve_temp_max);
		curve["pwm_min"]  = static_cast<uint32_t>(st.fan_curve_pwm_min);
		curve["pwm_max"]  = static_cast<uint32_t>(st.fan_curve_pwm_max);
		root["fan_curve"] = std::move(curve);
	} else {
		root["fan_curve"] = JsonValue(nullptr);
	}

	JsonValue sources = JsonValue::make_array();
	static const struct { uint32_t bit; const char *name; } k_src[] = {
		{ CINDER_POWER_SRC_BOOT_DEFAULT, "boot-default" },
		{ CINDER_POWER_SRC_SAVED_CONFIG, "saved-config" },
		{ CINDER_POWER_SRC_CLI_OVERRIDE, "cli-override" },
		{ CINDER_POWER_SRC_LIVE_RPC,     "live" },
	};
	for (const auto &s : k_src)
		if (st.source_mask & s.bit)
			sources.push_back(JsonValue(s.name));
	root["sources"] = std::move(sources);

	JsonValue persisted = JsonValue::make_array();
	for (const auto &f : k_fields)
		if (st.persisted_mask & f.field)
			persisted.push_back(JsonValue(f.name));
	root["persisted_fields"] = std::move(persisted);

	root["config_path"] = st.config_path[0] != '\0' ? JsonValue(std::string(st.config_path))
							: JsonValue(nullptr);
	root["persist_err"] = static_cast<int32_t>(st.persist_err);

	return json_stringify(root) + "\n";
}

/* ------------------------------------------------------------------------- */
/* Command                                                                   */
/* ------------------------------------------------------------------------- */

int cmd_power(const InstallPaths &paths, const std::vector<std::string> &args)
{
	(void)paths;
	PowerCliParsed p;
	std::string err;
	if (parse_power_cli_args(args, p, err) != 0) {
		std::fprintf(stderr, "cinder power: %s\nRun 'cinder power --help' for usage.\n", err.c_str());
		return 2;
	}
	if (p.action == PowerCliParsed::Action::Help) {
		const std::string u = usage_text();
		std::fwrite(u.data(), 1u, u.size(), stdout);
		return 0;
	}

	const std::string sock = p.socket_path.empty() ? default_socket_path() : p.socket_path;
	const int probe = probe_cinderd(sock);
	if (probe != 0) {
		const std::string msg = format_daemon_unavailable_error(sock, probe);
		std::fwrite(msg.data(), 1u, msg.size(), stderr);
		return 1;
	}

	struct cinder_power_state_resp st{};
	int32_t rc;

	if (p.action == PowerCliParsed::Action::Show) {
		rc = power_get(sock, st);
		if (rc != 0) {
			emit_error("failed to read power state: " + describe_wire_errno(rc), rc, p.json_out);
			return 1;
		}
	} else {
		if (p.preset != PowerPreset::None) {
			struct cinder_power_state_resp live;
			rc = power_get(sock, live);
			if (rc != 0) {
				emit_error("failed to read power limits: " + describe_wire_errno(rc), rc, p.json_out);
				return 1;
			}
			if (!(live.caps_mask & CINDER_POWER_CAP_POWER_LIMIT) || live.power_limit_default_w == 0u) {
				emit_error("this GPU does not expose a power limit", -CINDER_LX_EOPNOTSUPP, p.json_out);
				return 1;
			}
			p.req.power_limit_w = compute_power_preset_watts(p.preset, live.power_limit_min_w,
									  live.power_limit_default_w);
			p.req.set_mask |= CINDER_POWER_FIELD_POWER_LIMIT;
		}
		rc = power_set(sock, p.req, st);
		if (rc != 0) {
			emit_error(explain_set_error(sock, p.req, rc), rc, p.json_out);
			return 1;
		}
	}

	const std::string text = p.json_out ? format_power_state_json(st) : format_power_state_human(st);
	std::fwrite(text.data(), 1u, text.size(), stdout);
	std::fflush(stdout);

	if (st.persist_err != 0) {
		std::fprintf(stderr,
			     "cinder power: applied live to GPU, but failed to persist config: %s\n",
			     describe_wire_errno(st.persist_err).c_str());
		return 1;
	}
	return 0;
}

} /* namespace cinder::cli */
