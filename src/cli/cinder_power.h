/*
 * Cinder CLI: src/cli/cinder_power.h
 *
 * `cinder power [show|set|reset]`: view and change the R9700 power cap and
 * OverDrive fan/acoustic knobs through cinderd (CINDER_OP_POWER_GET/SET).
 */
#ifndef CINDER_CLI_POWER_H
#define CINDER_CLI_POWER_H

#include "cinder_wire.h"
#include "cli/cinder_paths.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cinder::cli {

enum class PowerPreset : uint8_t {
	None     = 0,
	Quiet    = 1,
	Balanced = 2,
	Full     = 3,
};

struct PowerCliParsed {
	enum class Action : uint8_t { Show, Set, Reset, Help };
	Action                      action = Action::Show;
	std::string                 socket_path;
	bool                        json_out = false;
	PowerPreset                 preset = PowerPreset::None;
	struct cinder_power_set_req req{};
};

/* quiet = 70%, balanced = 80% of default_w rounded to 5 W and clamped to
 * [min_w, default_w]; full = default_w. None returns 0. */
uint32_t compute_power_preset_watts(PowerPreset preset,
				    uint32_t min_w,
				    uint32_t default_w);

/* Parse "<temp>:<pwm>,..." (1..5 points, temp <= 65535, pwm <= 100, temps
 * non-decreasing). Returns 0 or -EINVAL with a message in err; out_pts must
 * hold CINDER_POWER_MAX_FAN_CURVE_POINTS entries and is written only on success. */
int parse_fan_curve_spec(std::string_view spec,
			 struct cinder_power_fan_curve_point *out_pts,
			 uint32_t *out_count,
			 std::string &err);

/* Parse the arguments following `cinder power`. Returns 0 or -EINVAL with a message in err. */
int parse_power_cli_args(const std::vector<std::string> &args,
			 PowerCliParsed &out,
			 std::string &err);

std::string format_power_state_human(const struct cinder_power_state_resp &st);
std::string format_power_state_json(const struct cinder_power_state_resp &st);

int cmd_power(const InstallPaths &paths, const std::vector<std::string> &args);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_POWER_H */
