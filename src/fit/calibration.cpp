/*
 * Cinder: engine/calibration.cpp
 *
 * Zero-GPU per-host and per-model calibration profile schema (v1), JSON I/O,
 * atomic 0600 persistence, hardware fingerprint matching, deterministic tuning
 * solvers, and override resolution.
 */
#include "fit/calibration.h"
#include "fit/model_fit.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

namespace cinder
{
namespace
{

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool is_valid_matmul_path_str(const std::string &s)
{
	return s == "auto" || s == "wmma" || s == "mpp";
}

uint32_t clamp_pow2(uint32_t v, uint32_t lo, uint32_t hi)
{
	if (v == 0u)
		return 0u;
	if (v <= lo)
		return lo;
	if (v >= hi)
		return hi;
	uint32_t p = lo;
	while (p < v && p < hi) {
		if (p > hi / 2u)
			break;
		p <<= 1u;
	}
	return std::clamp(p, lo, hi);
}

uint32_t clamp_u32_nonzero(uint32_t v, uint32_t lo, uint32_t hi)
{
	if (v == 0u)
		return 0u;
	return std::clamp(v, lo, hi);
}

float clamp_split_ratio_double(double r)
{
	if (!std::isfinite(r) || r <= 0.0)
		return 0.0f;
	return static_cast<float>(std::clamp(r, static_cast<double>(kCalMinSplitRatio),
	                                     static_cast<double>(kCalMaxSplitRatio)));
}

float clamp_split_ratio(float r)
{
	return clamp_split_ratio_double(static_cast<double>(r));
}

float clamp_hold_cost_ms(double ms)
{
	constexpr double kMinHoldMs = 1.0e-4;
	constexpr double kMaxHoldMs = 1.0e6;
	if (!std::isfinite(ms) || ms <= 0.0)
		return 0.0f;
	return static_cast<float>(std::clamp(ms, kMinHoldMs, kMaxHoldMs));
}

bool tb5_should_prefer_staged(const CalibrationTb5Measurements &tb5)
{
	if (!tb5.measured)
		return false;
	if (!tb5.zero_copy_supported)
		return true;
	const double zc_bw = std::min(tb5.zero_copy_h2d_gbps, tb5.zero_copy_d2h_gbps);
	const double st_bw = std::min(tb5.staged_h2d_gbps, tb5.staged_d2h_gbps);
	return std::isfinite(zc_bw) && zc_bw > 0.0 && std::isfinite(st_bw) && st_bw >= 1.15 * zc_bw;
}

uint32_t round_up_mult64(double v)
{
	if (!std::isfinite(v) || v <= 0.0)
		return kCalMinPdPromptTokens;
	const double clamped = std::clamp(v, static_cast<double>(kCalMinPdPromptTokens),
	                                  static_cast<double>(kCalMaxPdPromptTokens));
	const uint32_t raw = static_cast<uint32_t>(std::ceil(clamped / 64.0)) * 64u;
	return std::clamp(raw, kCalMinPdPromptTokens, kCalMaxPdPromptTokens);
}

std::string normalize_basename(const std::string &path)
{
	if (path.empty())
		return "unknown";
	size_t end = path.size();
	while (end > 0u && path[end - 1u] == '/')
		--end;
	if (end == 0u)
		return "unknown";
	const size_t slash = path.rfind('/', end - 1u);
	std::string base = (slash == std::string::npos) ? path.substr(0u, end)
	                                                : path.substr(slash + 1u, end - slash - 1u);
	for (char &c : base) {
		if (c == '|' || c == '\r' || c == '\n')
			c = '_';
	}
	return base.empty() ? std::string("unknown") : base;
}

std::string sanitize_key_field(std::string s)
{
	for (char &c : s) {
		if (c == '|' || c == '\r' || c == '\n')
			c = '_';
	}
	return s.empty() ? std::string("unknown") : s;
}

#ifdef __APPLE__
std::string sysctl_string(const char *name)
{
	size_t len = 0u;
	if (::sysctlbyname(name, nullptr, &len, nullptr, 0u) != 0 || len == 0u)
		return {};
	std::string out(len, '\0');
	if (::sysctlbyname(name, out.data(), &len, nullptr, 0u) != 0)
		return {};
	while (!out.empty() && out.back() == '\0')
		out.pop_back();
	return out;
}

uint64_t sysctl_u64(const char *name)
{
	uint64_t val = 0u;
	size_t len = sizeof(val);
	if (::sysctlbyname(name, &val, &len, nullptr, 0u) != 0)
		return 0u;
	return val;
}
#endif

std::string parent_dir_of(const std::string &path)
{
	if (path.empty())
		return {};
	size_t end = path.size();
	while (end > 1u && path[end - 1u] == '/')
		--end;
	const size_t slash = path.rfind('/', end - 1u);
	if (slash == std::string::npos)
		return ".";
	if (slash == 0u)
		return "/";
	return path.substr(0u, slash);
}

int mkdir_p_mode(const std::string &dir, mode_t leaf_mode)
{
	if (dir.empty() || dir == ".")
		return 0;
	struct stat st = {};
	if (::lstat(dir.c_str(), &st) == 0) {
		if (S_ISLNK(st.st_mode))
			return -ELOOP;
		/* Pre-existing directory: never mutate its permissions. */
		return S_ISDIR(st.st_mode) ? 0 : -ENOTDIR;
	}
	std::string cur;
	size_t pos = 0u;
	if (dir[0] == '/') {
		cur = "/";
		pos = 1u;
	}
	while (pos <= dir.size()) {
		const size_t next = dir.find('/', pos);
		const std::string part =
			(next == std::string::npos) ? dir.substr(pos) : dir.substr(pos, next - pos);
		if (!part.empty()) {
			if (!cur.empty() && cur.back() != '/')
				cur.push_back('/');
			cur += part;
			struct stat cst = {};
			if (::lstat(cur.c_str(), &cst) != 0) {
				const bool is_leaf = (next == std::string::npos);
				const mode_t mode = is_leaf ? leaf_mode : 0755;
				if (::mkdir(cur.c_str(), mode) != 0 && errno != EEXIST)
					return -errno;
				if (is_leaf)
					(void)::chmod(cur.c_str(), leaf_mode);
			} else if (S_ISLNK(cst.st_mode) && next == std::string::npos) {
				return -ELOOP;
			} else if (!S_ISDIR(cst.st_mode) && !S_ISLNK(cst.st_mode)) {
				return -ENOTDIR;
			}
		}
		if (next == std::string::npos)
			break;
		pos = next + 1u;
	}
	return 0;
}

uint32_t pick_plateau_chunk_from_gemm(const std::vector<CalibrationGemmPoint> &pts, uint32_t min_m,
                                      uint32_t max_m)
{
	double peak = 0.0;
	for (const auto &pt : pts) {
		if (pt.m >= min_m && pt.m <= max_m && std::isfinite(pt.gflops) && pt.gflops > peak)
			peak = pt.gflops;
	}
	if (peak <= 0.0)
		return 0u;
	const double threshold = 0.97 * peak;
	uint32_t best_m = 0u;
	for (const auto &pt : pts) {
		if (pt.m < min_m || pt.m > max_m || !std::isfinite(pt.gflops))
			continue;
		if (pt.gflops >= threshold) {
			if (best_m == 0u || pt.m < best_m)
				best_m = pt.m;
		}
	}
	return (best_m > 0u) ? clamp_pow2(best_m, min_m, max_m) : 0u;
}

uint32_t pick_plateau_chunk_from_tps(const std::vector<CalibrationChunkSample> &samples,
                                     uint32_t min_chunk, uint32_t max_chunk)
{
	double peak = 0.0;
	for (const auto &s : samples) {
		if (s.chunk_size >= min_chunk && s.chunk_size <= max_chunk &&
		    std::isfinite(s.prefill_tps) && s.prefill_tps > peak) {
			peak = s.prefill_tps;
		}
	}
	if (peak <= 0.0)
		return 0u;
	const double threshold = 0.97 * peak;
	uint32_t best = 0u;
	for (const auto &s : samples) {
		if (s.chunk_size < min_chunk || s.chunk_size > max_chunk ||
		    !std::isfinite(s.prefill_tps))
			continue;
		if (s.prefill_tps >= threshold) {
			if (best == 0u || s.chunk_size < best)
				best = s.chunk_size;
		}
	}
	return (best > 0u) ? clamp_pow2(best, min_chunk, max_chunk) : 0u;
}

double gemm_gflops_near_m(const std::vector<CalibrationGemmPoint> &pts, uint32_t target_m)
{
	double best_gflops = 0.0;
	uint32_t best_dist = UINT32_MAX;
	for (const auto &pt : pts) {
		if (pt.m == 0u || !std::isfinite(pt.gflops) || pt.gflops <= 0.0)
			continue;
		const uint32_t d = (pt.m >= target_m) ? (pt.m - target_m) : (target_m - pt.m);
		if (d < best_dist || (d == best_dist && pt.gflops > best_gflops)) {
			best_dist = d;
			best_gflops = pt.gflops;
		}
	}
	return best_gflops;
}

JsonValue gemm_points_to_json(const std::vector<CalibrationGemmPoint> &pts)
{
	JsonValue arr = JsonValue::make_array();
	for (const auto &pt : pts) {
		if (pt.m == 0u || !std::isfinite(pt.gflops) || pt.gflops <= 0.0)
			continue;
		JsonValue obj = JsonValue::make_object();
		obj["m"] = pt.m;
		obj["gflops"] = pt.gflops;
		arr.push_back(std::move(obj));
	}
	return arr;
}

void parse_gemm_points(const JsonValue *arr, std::vector<CalibrationGemmPoint> &out)
{
	out.clear();
	if (!arr || !arr->is_array())
		return;
	for (const auto &item : arr->as_array()) {
		if (!item.is_object())
			continue;
		const JsonValue *jm = item.find("m");
		const JsonValue *jg = item.find("gflops");
		if (!jm || !jm->is_number() || !jg || !jg->is_number())
			continue;
		const int64_t m = jm->as_int(0);
		const double g = jg->as_double(0.0);
		if (m <= 0 || m > 65536 || !std::isfinite(g) || g <= 0.0)
			continue;
		out.push_back({static_cast<uint32_t>(m), g});
	}
}

uint64_t json_u64(const JsonValue &obj, const std::string &key, uint64_t def = 0u)
{
	const JsonValue *v = obj.find(key);
	if (!v || !v->is_number())
		return def;
	const int64_t i = v->as_int(-1);
	return (i >= 0) ? static_cast<uint64_t>(i) : def;
}

uint32_t json_u32(const JsonValue &obj, const std::string &key, uint32_t def = 0u)
{
	const JsonValue *v = obj.find(key);
	if (!v || !v->is_number())
		return def;
	const int64_t i = v->as_int(-1);
	if (i < 0)
		return def;
	if (static_cast<uint64_t>(i) > 0xFFFFFFFFull)
		return 0xFFFFFFFFu;
	return static_cast<uint32_t>(i);
}

double json_pos_double(const JsonValue &obj, const std::string &key, double def = 0.0)
{
	const JsonValue *v = obj.find(key);
	if (!v || !v->is_number())
		return def;
	const double d = v->as_double(def);
	return (std::isfinite(d) && d >= 0.0) ? d : def;
}

std::string json_str(const JsonValue &obj, const std::string &key)
{
	const JsonValue *v = obj.find(key);
	return (v && v->is_string()) ? v->as_string() : std::string{};
}

bool json_bool(const JsonValue &obj, const std::string &key, bool def = false)
{
	const JsonValue *v = obj.find(key);
	return (v && v->is_bool()) ? v->as_bool(def) : def;
}

} /* namespace */

std::string default_calibration_path()
{
	if (const char *env = std::getenv("CINDER_CALIBRATION_PATH"); env && env[0] != '\0')
		return std::string(env);
	if (const char *home = std::getenv("HOME"); home && home[0] != '\0')
		return std::string(home) + "/.config/cinder/calibration.json";
	return {};
}

std::string calibration_utc_timestamp()
{
	const std::time_t now = std::time(nullptr);
	std::tm utc{};
	::gmtime_r(&now, &utc);
	char buf[32];
	if (std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &utc) == 0u)
		return "1970-01-01T00:00:00Z";
	return std::string(buf);
}

CalibrationHostFingerprint detect_local_host_fingerprint(bool hip_present,
                                                         const std::string &hip_device_name,
                                                         uint64_t hip_vram_total_bytes,
                                                         uint64_t hip_dart_pool_bytes,
                                                         const std::string &macrdna_version)
{
	CalibrationHostFingerprint fp;
#ifdef __APPLE__
	fp.apple_chip = sysctl_string("machdep.cpu.brand_string");
	fp.host_ram_bytes = sysctl_u64("hw.memsize");
	fp.macos_version = sysctl_string("kern.osproductversion");
#endif
	fp.metal_probed = false;
	fp.hip_present = hip_present;
	fp.hip_device_name = hip_device_name;
	fp.hip_vram_total_bytes = hip_vram_total_bytes;
	fp.hip_dart_pool_bytes = hip_dart_pool_bytes;
	fp.macrdna_version = macrdna_version;
	return fp;
}

std::string make_calibration_model_key(ArchKind arch, const std::string &weight_format_label,
                                       uint32_t n_layers, uint32_t d_model,
                                       uint64_t total_weight_bytes, const std::string &model_path)
{
	std::ostringstream oss;
	oss << sanitize_key_field(fit_arch_name(arch)) << '|'
	    << sanitize_key_field(weight_format_label) << '|' << n_layers << '|' << d_model << '|'
	    << total_weight_bytes << '|' << normalize_basename(model_path);
	return oss.str();
}

CalibrationMatchResult match_calibration_hardware(const CalibrationHostFingerprint &saved,
                                                  const CalibrationHostFingerprint &live)
{
	CalibrationMatchResult res;
	if (saved.apple_chip.empty() || live.apple_chip.empty()) {
		res.reason = "missing Apple chip fingerprint";
		return res;
	}
	if (saved.apple_chip != live.apple_chip) {
		res.reason = "host chip changed (saved='" + saved.apple_chip + "', live='" +
		             live.apple_chip + "')";
		return res;
	}
	if (saved.host_ram_bytes == 0u || live.host_ram_bytes == 0u ||
	    saved.host_ram_bytes != live.host_ram_bytes) {
		res.reason = "host memory changed";
		return res;
	}
	if (live.metal_probed && saved.metal_probed) {
		if (!saved.metal_device.empty() && !live.metal_device.empty() &&
		    saved.metal_device != live.metal_device) {
			res.reason = "Metal device changed (saved='" + saved.metal_device +
			             "', live='" + live.metal_device + "')";
			return res;
		}
		if (saved.supports_metal4 != live.supports_metal4) {
			res.reason = "Metal 4 capability changed";
			return res;
		}
	}

	res.metal_matches = true;

	if (!saved.hip_present && !live.hip_present) {
		res.hip_matches = false;
		res.reason = "Metal host matches (no eGPU configured)";
		return res;
	}
	if (!saved.hip_present && live.hip_present) {
		res.hip_matches = false;
		res.reason =
			"Metal matches; eGPU attached since calibration (re-run cinder calibrate)";
		return res;
	}
	if (saved.hip_present && !live.hip_present) {
		res.hip_matches = false;
		res.reason = "Metal matches; calibrated eGPU is not currently attached";
		return res;
	}
	if (saved.hip_vram_total_bytes == 0u || live.hip_vram_total_bytes == 0u ||
	    saved.hip_vram_total_bytes != live.hip_vram_total_bytes) {
		res.hip_matches = false;
		res.reason = "Metal matches; eGPU VRAM changed";
		return res;
	}
	if (!saved.hip_device_name.empty() && !live.hip_device_name.empty() &&
	    saved.hip_device_name != live.hip_device_name) {
		res.hip_matches = false;
		res.reason = "Metal matches; eGPU model changed (saved='" + saved.hip_device_name +
		             "', live='" + live.hip_device_name + "')";
		return res;
	}

	res.hip_matches = true;
	res.reason = "Metal and eGPU hardware match";
	return res;
}

CalibrationHostDefaults derive_host_calibration(const CalibrationHostMeasurements &m,
                                                const CalibrationHostFingerprint &host)
{
	CalibrationHostDefaults d;

	/* 1. Metal matmul path (MPP vs WMMA across common M >= 128). */
	if (host.supports_metal4 && !m.metal.wmma_gflops.empty() && !m.metal.mpp_gflops.empty()) {
		double log_sum = 0.0;
		size_t n_pairs = 0u;
		for (const auto &mp : m.metal.mpp_gflops) {
			if (mp.m < 128u || !std::isfinite(mp.gflops) || mp.gflops <= 0.0)
				continue;
			for (const auto &wp : m.metal.wmma_gflops) {
				if (wp.m == mp.m && std::isfinite(wp.gflops) && wp.gflops > 0.0) {
					log_sum += std::log(mp.gflops / wp.gflops);
					++n_pairs;
					break;
				}
			}
		}
		if (n_pairs > 0u) {
			const double geomean = std::exp(log_sum / static_cast<double>(n_pairs));
			if (geomean >= 1.05)
				d.metal_matmul_path = "mpp";
			else if (geomean <= 0.95)
				d.metal_matmul_path = "wmma";
			else
				d.metal_matmul_path = "auto";
		}
	}

	/* 2. Metal prefill chunk ceilings (3%-of-peak plateau rule). */
	const auto &metal_curve = (d.metal_matmul_path == "mpp" && !m.metal.mpp_gflops.empty())
	                                  ? m.metal.mpp_gflops
	                                  : m.metal.wmma_gflops;
	const uint32_t metal_win = pick_plateau_chunk_from_gemm(metal_curve, kCalMinPrefillChunk,
	                                                        kCalMaxMetalDenseChunk);
	if (metal_win > 0u) {
		d.metal_prefill_chunk_dense = metal_win;
		d.metal_prefill_chunk_moe = clamp_pow2(std::max<uint32_t>(metal_win * 2u, 512u),
		                                       kCalMinPrefillChunk, kCalMaxMetalMoeChunk);
	}

	/* 3. HIP prefill chunk ceilings. */
	if (m.has_hip && !m.hip.gemm_gflops.empty()) {
		const uint32_t hip_win = pick_plateau_chunk_from_gemm(
			m.hip.gemm_gflops, kCalMinPrefillChunk, kCalMaxHipDenseChunk);
		if (hip_win > 0u) {
			d.hip_prefill_chunk_dense = hip_win;
			d.hip_prefill_chunk_moe = clamp_pow2(
				std::max<uint32_t>(hip_win * 2u, 1024u), 256u, kCalMaxHipMoeChunk);
		}
	}

	/* 4. TB5 direct vs staged preference. */
	d.prefer_staged_tb5 = tb5_should_prefer_staged(m.tb5);

	/* 5. Bandwidth-weighted HIP split ratio. */
	if (m.has_hip && std::isfinite(m.metal.mem_bw_gbps) && m.metal.mem_bw_gbps > 0.0 &&
	    std::isfinite(m.hip.vram_bw_gbps) && m.hip.vram_bw_gbps > 0.0) {
		double tb5_eff = 0.90;
		if (m.tb5.measured) {
			const double rtt_us =
				d.prefer_staged_tb5 ? m.tb5.staged_rtt_us : m.tb5.zero_copy_rtt_us;
			const double bw_gbps =
				d.prefer_staged_tb5
					? std::min(m.tb5.staged_h2d_gbps, m.tb5.staged_d2h_gbps)
					: std::min(m.tb5.zero_copy_h2d_gbps,
			                           m.tb5.zero_copy_d2h_gbps);
			if ((std::isfinite(rtt_us) && rtt_us > 250.0) ||
			    (std::isfinite(bw_gbps) && bw_gbps > 0.0 && bw_gbps < 2.0)) {
				tb5_eff = 0.80;
			}
		}
		const double eff_hip_bw = m.hip.vram_bw_gbps * tb5_eff;
		const double raw_ratio = eff_hip_bw / (eff_hip_bw + m.metal.mem_bw_gbps);
		const double snapped = std::round(raw_ratio * 20.0) / 20.0; /* 0.05 increments */
		d.hip_split_ratio = clamp_split_ratio(static_cast<float>(snapped));
	}

	/* 6. Disaggregated prefill-decode crossover (`pd_min_prompt_tokens`). */
	if (m.has_hip && m.tb5.measured) {
		const double metal_gflops = gemm_gflops_near_m(metal_curve, 512u);
		const double hip_gflops = gemm_gflops_near_m(m.hip.gemm_gflops, 512u);
		const double rtt_us =
			d.prefer_staged_tb5 ? m.tb5.staged_rtt_us : m.tb5.zero_copy_rtt_us;
		const double d2h_gbps =
			d.prefer_staged_tb5 ? m.tb5.staged_d2h_gbps : m.tb5.zero_copy_d2h_gbps;
		if (metal_gflops > 0.0 && hip_gflops > 0.0) {
			if (hip_gflops <= metal_gflops * 1.10) {
				d.pd_min_prompt_tokens = 1024u;
			} else if (std::isfinite(rtt_us) && rtt_us > 0.0 &&
			           std::isfinite(d2h_gbps) && d2h_gbps > 0.0) {
				/* Reference 14B active-parameter FLOPs/tok (28e9) and 128 KiB/tok F16 KV. */
				constexpr double kRefFlopsPerTok = 28.0e9;
				constexpr double kRefKvBytesPerTok = 131072.0;
				const double t_metal_per_tok =
					kRefFlopsPerTok / (metal_gflops * 1.0e9);
				const double t_hip_per_tok = kRefFlopsPerTok / (hip_gflops * 1.0e9);
				const double t_kv_per_tok = kRefKvBytesPerTok / (d2h_gbps * 1.0e9);
				const double dt_saved =
					t_metal_per_tok - (t_hip_per_tok + t_kv_per_tok);
				if (dt_saved <= 0.0) {
					d.pd_min_prompt_tokens = kCalMaxPdPromptTokens;
				} else {
					const double rtt_s = rtt_us * 1.0e-6;
					d.pd_min_prompt_tokens = round_up_mult64(rtt_s / dt_saved);
				}
			}
		}
	}

	return d;
}

CalibrationModelEntry derive_model_calibration(const CalibrationModelProbeRaw &raw,
                                               const CalibrationHostMeasurements *host_meas)
{
	CalibrationModelEntry e;
	e.calibrated_at = calibration_utc_timestamp();
	e.display_name = raw.display_name;
	e.device = raw.device;

	e.prefill_chunk_metal = pick_plateau_chunk_from_tps(
		raw.metal_chunk_samples, kCalMinPrefillChunk, kCalMaxMetalMoeChunk);
	e.prefill_chunk_hip = pick_plateau_chunk_from_tps(raw.hip_chunk_samples,
	                                                  kCalMinPrefillChunk, kCalMaxHipMoeChunk);

	if (std::isfinite(raw.metal_wmma_tps) && raw.metal_wmma_tps > 0.0 &&
	    std::isfinite(raw.metal_mpp_tps) && raw.metal_mpp_tps > 0.0) {
		if (raw.metal_mpp_tps >= 1.05 * raw.metal_wmma_tps)
			e.matmul_path = "mpp";
		else if (raw.metal_wmma_tps >= 1.05 * raw.metal_mpp_tps)
			e.matmul_path = "wmma";
	}

	/* Monotone envelope & piecewise-linear interpolation into hold_costs_ms[0..15]. */
	std::vector<CalibrationHoldSample> valid;
	for (const auto &hs : raw.hold_samples) {
		if (hs.m_rows >= 1u && hs.m_rows <= kCalHoldCostsLen &&
		    std::isfinite(hs.median_ms) && hs.median_ms > 0.0) {
			valid.push_back(hs);
		}
	}
	if (!valid.empty()) {
		std::sort(valid.begin(), valid.end(),
		          [](const CalibrationHoldSample &a, const CalibrationHoldSample &b) {
				  return a.m_rows < b.m_rows;
			  });
		/* Deduplicate keeping minimum median for identical m_rows, then enforce monotonicity. */
		std::vector<CalibrationHoldSample> mono;
		for (const auto &s : valid) {
			if (!mono.empty() && mono.back().m_rows == s.m_rows) {
				mono.back().median_ms =
					std::min(mono.back().median_ms, s.median_ms);
			} else {
				mono.push_back(s);
			}
		}
		for (size_t i = 1u; i < mono.size(); ++i) {
			if (mono[i].median_ms < mono[i - 1u].median_ms)
				mono[i].median_ms = mono[i - 1u].median_ms;
		}

		for (uint32_t m = 1u; m <= kCalHoldCostsLen; ++m) {
			double val = 0.0;
			if (m <= mono.front().m_rows) {
				val = mono.front().median_ms;
			} else if (m >= mono.back().m_rows) {
				if (mono.size() >= 2u) {
					const auto &p0 = mono[mono.size() - 2u];
					const auto &p1 = mono.back();
					const double slope =
						(p1.median_ms - p0.median_ms) /
						static_cast<double>(p1.m_rows - p0.m_rows);
					val = p1.median_ms +
					      std::max(0.0, slope) *
					              static_cast<double>(m - p1.m_rows);
				} else {
					val = mono.back().median_ms;
				}
			} else {
				for (size_t i = 1u; i < mono.size(); ++i) {
					if (m <= mono[i].m_rows) {
						const auto &p0 = mono[i - 1u];
						const auto &p1 = mono[i];
						const double frac =
							static_cast<double>(m - p0.m_rows) /
							static_cast<double>(p1.m_rows - p0.m_rows);
						val = p0.median_ms +
						      frac * (p1.median_ms - p0.median_ms);
						break;
					}
				}
			}
			e.hold_costs_ms[m - 1u] = clamp_hold_cost_ms(val);
		}
		for (uint32_t i = 1u; i < kCalHoldCostsLen; ++i) {
			if (e.hold_costs_ms[i] < e.hold_costs_ms[i - 1u])
				e.hold_costs_ms[i] = e.hold_costs_ms[i - 1u];
		}

		const float t1 = e.hold_costs_ms[0];
		if (t1 > 0.0f) {
			uint32_t cutoff = kCalMaxSpecConcurrency;
			for (uint32_t c = kCalMinSpecConcurrency; c <= kCalMaxSpecConcurrency;
			     ++c) {
				if (e.hold_costs_ms[c - 1u] >= 1.85f * t1) {
					cutoff = c;
					break;
				}
			}
			e.max_spec_concurrency =
				std::clamp(cutoff, kCalMinSpecConcurrency, kCalMaxSpecConcurrency);
		}
	}

	/* Direct dual-GPU pd_min_prompt_tokens sweep, or analytical derivation. */
	if (!raw.pd_samples.empty()) {
		std::vector<CalibrationPdSample> sorted = raw.pd_samples;
		std::sort(sorted.begin(), sorted.end(),
		          [](const CalibrationPdSample &a, const CalibrationPdSample &b) {
				  return a.prompt_tokens < b.prompt_tokens;
			  });
		uint32_t found = 0u;
		bool any_valid = false;
		for (const auto &ps : sorted) {
			if (ps.prompt_tokens == 0u || !std::isfinite(ps.metal_local_ms) ||
			    ps.metal_local_ms <= 0.0 || !std::isfinite(ps.hip_offload_ms) ||
			    ps.hip_offload_ms <= 0.0) {
				continue;
			}
			any_valid = true;
			if (ps.hip_offload_ms < ps.metal_local_ms * 0.95) {
				found = ps.prompt_tokens;
				break;
			}
		}
		if (any_valid) {
			e.pd_min_prompt_tokens =
				(found > 0u) ? clamp_u32_nonzero(found, kCalMinPdPromptTokens,
			                                         kCalMaxPdPromptTokens)
					     : kCalMaxPdPromptTokens;
		}
	} else if (host_meas && host_meas->tb5.measured && raw.kv_bytes_per_token > 0u &&
	           !raw.metal_chunk_samples.empty() && !raw.hip_chunk_samples.empty()) {
		double best_metal_tps = 0.0;
		double best_hip_tps = 0.0;
		for (const auto &s : raw.metal_chunk_samples)
			if (std::isfinite(s.prefill_tps))
				best_metal_tps = std::max(best_metal_tps, s.prefill_tps);
		for (const auto &s : raw.hip_chunk_samples)
			if (std::isfinite(s.prefill_tps))
				best_hip_tps = std::max(best_hip_tps, s.prefill_tps);
		const bool prefer_staged = tb5_should_prefer_staged(host_meas->tb5);
		const double d2h_gbps = prefer_staged ? host_meas->tb5.staged_d2h_gbps
		                                      : host_meas->tb5.zero_copy_d2h_gbps;
		const double rtt_us = prefer_staged ? host_meas->tb5.staged_rtt_us
		                                    : host_meas->tb5.zero_copy_rtt_us;
		if (std::isfinite(best_metal_tps) && best_metal_tps > 0.0 &&
		    std::isfinite(best_hip_tps) && best_hip_tps > 0.0 && std::isfinite(d2h_gbps) &&
		    d2h_gbps > 0.0 && std::isfinite(rtt_us) && rtt_us > 0.0) {
			const double dt_saved =
				(1.0 / best_metal_tps) -
				((1.0 / best_hip_tps) +
			         static_cast<double>(raw.kv_bytes_per_token) / (d2h_gbps * 1.0e9));
			e.pd_min_prompt_tokens =
				(dt_saved <= 0.0) ? kCalMaxPdPromptTokens
						  : round_up_mult64((rtt_us * 1.0e-6) / dt_saved);
		}
	}

	return e;
}

FitCalibrationHint build_fit_calibration_hint(const CalibrationProfile &prof,
                                              const CalibrationMatchResult &match,
                                              const std::string &model_key)
{
	FitCalibrationHint h;
	if (!match.metal_matches || !match.hip_matches || !prof.measurements.has_hip)
		return h;

	double metal_peak = 0.0;
	for (const auto &pt : prof.measurements.metal.wmma_gflops) {
		if (std::isfinite(pt.gflops) && pt.gflops > metal_peak)
			metal_peak = pt.gflops;
	}
	for (const auto &pt : prof.measurements.metal.mpp_gflops) {
		if (std::isfinite(pt.gflops) && pt.gflops > metal_peak)
			metal_peak = pt.gflops;
	}
	double hip_peak = 0.0;
	for (const auto &pt : prof.measurements.hip.gemm_gflops) {
		if (std::isfinite(pt.gflops) && pt.gflops > hip_peak)
			hip_peak = pt.gflops;
	}
	if (metal_peak <= 0.0 || hip_peak <= 0.0)
		return h;

	h.valid = true;
	h.metal_peak_gflops = metal_peak;
	h.hip_peak_gflops = hip_peak;
	if (std::isfinite(prof.measurements.metal.mem_bw_gbps) &&
	    prof.measurements.metal.mem_bw_gbps > 0.0)
		h.metal_mem_bw_gbps = prof.measurements.metal.mem_bw_gbps;
	if (std::isfinite(prof.measurements.hip.vram_bw_gbps) &&
	    prof.measurements.hip.vram_bw_gbps > 0.0)
		h.hip_vram_bw_gbps = prof.measurements.hip.vram_bw_gbps;
	if (prof.measurements.tb5.measured) {
		const bool use_zc = prof.measurements.tb5.zero_copy_supported &&
		                    !prof.defaults.prefer_staged_tb5 &&
		                    std::isfinite(prof.measurements.tb5.zero_copy_rtt_us) &&
		                    prof.measurements.tb5.zero_copy_rtt_us > 0.0;
		const double rtt = use_zc ? prof.measurements.tb5.zero_copy_rtt_us
		                          : prof.measurements.tb5.staged_rtt_us;
		if (std::isfinite(rtt) && rtt > 0.0)
			h.tb5_rtt_us = rtt;
	}

	uint32_t pd_min = 0u;
	if (prof.defaults.pd_min_prompt_tokens > 0u) {
		pd_min = clamp_u32_nonzero(prof.defaults.pd_min_prompt_tokens,
		                           kCalMinPdPromptTokens, kCalMaxPdPromptTokens);
	}
	if (!model_key.empty()) {
		auto it = prof.models.find(model_key);
		if (it != prof.models.end() && it->second.pd_min_prompt_tokens > 0u) {
			pd_min = clamp_u32_nonzero(it->second.pd_min_prompt_tokens,
			                           kCalMinPdPromptTokens, kCalMaxPdPromptTokens);
		}
	}
	h.pd_min_prompt_tokens = pd_min;
	return h;
}

CalibratedEngineOverrides
resolve_calibrated_overrides(const CalibrationProfile &prof, const CalibrationMatchResult &match,
                             const std::string &model_key,
                             const CalibrationExplicitFlags &explicit_flags)
{
	CalibratedEngineOverrides ov;
	if (!match.metal_matches)
		return ov;

	ov.active = true;
	ov.metal_active = true;
	ov.hip_active = match.hip_matches;

	/* Layer 1: Host defaults (gated by metal_matches / hip_matches). */
	if (!explicit_flags.prefill_chunk_set) {
		ov.metal_prefill_chunk_dense =
			clamp_pow2(prof.defaults.metal_prefill_chunk_dense, kCalMinPrefillChunk,
		                   kCalMaxMetalDenseChunk);
		ov.metal_prefill_chunk_moe = clamp_pow2(prof.defaults.metal_prefill_chunk_moe,
		                                        kCalMinPrefillChunk, kCalMaxMetalMoeChunk);
		if (match.hip_matches) {
			ov.hip_prefill_chunk_dense =
				clamp_pow2(prof.defaults.hip_prefill_chunk_dense,
			                   kCalMinPrefillChunk, kCalMaxHipDenseChunk);
			ov.hip_prefill_chunk_moe =
				clamp_pow2(prof.defaults.hip_prefill_chunk_moe, kCalMinPrefillChunk,
			                   kCalMaxHipMoeChunk);
		}
	}

	if (!explicit_flags.matmul_path_set &&
	    is_valid_matmul_path_str(prof.defaults.metal_matmul_path)) {
		ov.has_matmul_path = true;
		ov.matmul_path = prof.defaults.metal_matmul_path;
	}

	if (match.hip_matches) {
		if (!explicit_flags.split_layer_set && !explicit_flags.expert_ratio_set)
			ov.hip_split_ratio = clamp_split_ratio(prof.defaults.hip_split_ratio);

		if (!explicit_flags.pd_min_prompt_tokens_set &&
		    prof.defaults.pd_min_prompt_tokens > 0u) {
			ov.has_pd_min_prompt_tokens = true;
			ov.pd_min_prompt_tokens =
				clamp_u32_nonzero(prof.defaults.pd_min_prompt_tokens,
			                          kCalMinPdPromptTokens, kCalMaxPdPromptTokens);
		}

		if (!explicit_flags.force_staged_set && prof.defaults.prefer_staged_tb5) {
			ov.has_prefer_staged_tb5 = true;
			ov.prefer_staged_tb5 = true;
		}
	}

	/* Layer 2: Per-model overrides (beat host defaults when present). */
	if (!model_key.empty()) {
		auto it = prof.models.find(model_key);
		if (it != prof.models.end()) {
			const CalibrationModelEntry &me = it->second;
			if (!explicit_flags.prefill_chunk_set) {
				if (me.prefill_chunk_metal > 0u) {
					const uint32_t cm = clamp_pow2(me.prefill_chunk_metal,
					                               kCalMinPrefillChunk,
					                               kCalMaxMetalMoeChunk);
					ov.metal_prefill_chunk_dense = cm;
					ov.metal_prefill_chunk_moe = cm;
				}
				if (match.hip_matches && me.prefill_chunk_hip > 0u) {
					const uint32_t ch =
						clamp_pow2(me.prefill_chunk_hip,
					                   kCalMinPrefillChunk, kCalMaxHipMoeChunk);
					ov.hip_prefill_chunk_dense = ch;
					ov.hip_prefill_chunk_moe = ch;
				}
			}
			if (!explicit_flags.matmul_path_set &&
			    is_valid_matmul_path_str(me.matmul_path)) {
				ov.has_matmul_path = true;
				ov.matmul_path = me.matmul_path;
			}
			if (match.hip_matches && !explicit_flags.pd_min_prompt_tokens_set &&
			    me.pd_min_prompt_tokens > 0u) {
				ov.has_pd_min_prompt_tokens = true;
				ov.pd_min_prompt_tokens = clamp_u32_nonzero(me.pd_min_prompt_tokens,
				                                            kCalMinPdPromptTokens,
				                                            kCalMaxPdPromptTokens);
			}
			const bool model_device_ok =
				(me.device != "hip" && me.device != "both") || match.hip_matches;
			if (model_device_ok) {
				if (me.max_spec_concurrency > 0u) {
					ov.max_spec_concurrency = clamp_u32_nonzero(
						me.max_spec_concurrency, kCalMinSpecConcurrency,
						kCalMaxSpecConcurrency);
				}
				if (me.hold_costs_ms[0] > 0.0f)
					ov.hold_costs_ms = me.hold_costs_ms;
			}
		}
	}

	ov.fit_hint = build_fit_calibration_hint(prof, match, model_key);
	return ov;
}

JsonValue calibration_profile_to_json(const CalibrationProfile &p)
{
	JsonValue root = JsonValue::make_object();
	root["schema_version"] = kCalibrationSchemaVersion;
	root["calibrated_at"] = p.calibrated_at;
	root["cinder_version"] = p.cinder_version;

	JsonValue host = JsonValue::make_object();
	host["apple_chip"] = p.host.apple_chip;
	host["metal_device"] = p.host.metal_device;
	host["host_ram_bytes"] = static_cast<int64_t>(p.host.host_ram_bytes);
	host["metal_ws_bytes"] = static_cast<int64_t>(p.host.metal_ws_bytes);
	host["supports_metal4"] = p.host.supports_metal4;
	host["macos_version"] = p.host.macos_version;

	JsonValue hip_host = JsonValue::make_object();
	hip_host["present"] = p.host.hip_present;
	hip_host["device_name"] = p.host.hip_device_name;
	hip_host["vram_total_bytes"] = static_cast<int64_t>(p.host.hip_vram_total_bytes);
	hip_host["dart_pool_bytes"] = static_cast<int64_t>(p.host.hip_dart_pool_bytes);
	hip_host["macrdna_version"] = p.host.macrdna_version;
	host["hip"] = std::move(hip_host);
	root["host"] = std::move(host);

	JsonValue meas = JsonValue::make_object();
	JsonValue m_metal = JsonValue::make_object();
	m_metal["mem_bw_gbps"] = p.measurements.metal.mem_bw_gbps;
	m_metal["wmma_gflops"] = gemm_points_to_json(p.measurements.metal.wmma_gflops);
	m_metal["mpp_gflops"] = gemm_points_to_json(p.measurements.metal.mpp_gflops);
	meas["metal"] = std::move(m_metal);

	if (p.measurements.has_hip) {
		JsonValue m_hip = JsonValue::make_object();
		m_hip["vram_bw_gbps"] = p.measurements.hip.vram_bw_gbps;
		m_hip["gemm_gflops"] = gemm_points_to_json(p.measurements.hip.gemm_gflops);
		meas["hip"] = std::move(m_hip);
	}
	if (p.measurements.tb5.measured) {
		JsonValue m_tb5 = JsonValue::make_object();
		m_tb5["zero_copy_supported"] = p.measurements.tb5.zero_copy_supported;
		m_tb5["zero_copy_h2d_gbps"] = p.measurements.tb5.zero_copy_h2d_gbps;
		m_tb5["zero_copy_d2h_gbps"] = p.measurements.tb5.zero_copy_d2h_gbps;
		m_tb5["zero_copy_rtt_us"] = p.measurements.tb5.zero_copy_rtt_us;
		m_tb5["staged_h2d_gbps"] = p.measurements.tb5.staged_h2d_gbps;
		m_tb5["staged_d2h_gbps"] = p.measurements.tb5.staged_d2h_gbps;
		m_tb5["staged_rtt_us"] = p.measurements.tb5.staged_rtt_us;
		meas["tb5"] = std::move(m_tb5);
	}
	root["measurements"] = std::move(meas);

	JsonValue defs = JsonValue::make_object();
	defs["metal_prefill_chunk_dense"] = p.defaults.metal_prefill_chunk_dense;
	defs["metal_prefill_chunk_moe"] = p.defaults.metal_prefill_chunk_moe;
	defs["hip_prefill_chunk_dense"] = p.defaults.hip_prefill_chunk_dense;
	defs["hip_prefill_chunk_moe"] = p.defaults.hip_prefill_chunk_moe;
	defs["metal_matmul_path"] = p.defaults.metal_matmul_path;
	defs["hip_split_ratio"] = static_cast<double>(p.defaults.hip_split_ratio);
	defs["pd_min_prompt_tokens"] = p.defaults.pd_min_prompt_tokens;
	defs["prefer_staged_tb5"] = p.defaults.prefer_staged_tb5;
	root["defaults"] = std::move(defs);

	JsonValue models = JsonValue::make_object();
	for (const auto &[key, me] : p.models) {
		JsonValue mj = JsonValue::make_object();
		mj["calibrated_at"] = me.calibrated_at;
		mj["display_name"] = me.display_name;
		mj["device"] = me.device;
		mj["prefill_chunk_metal"] = me.prefill_chunk_metal;
		mj["prefill_chunk_hip"] = me.prefill_chunk_hip;
		mj["matmul_path"] = me.matmul_path;
		mj["pd_min_prompt_tokens"] = me.pd_min_prompt_tokens;
		mj["max_spec_concurrency"] = me.max_spec_concurrency;
		JsonValue hc = JsonValue::make_array();
		if (me.hold_costs_ms[0] > 0.0f) {
			for (uint32_t i = 0u; i < kCalHoldCostsLen; ++i)
				hc.push_back(static_cast<double>(me.hold_costs_ms[i]));
		}
		mj["hold_costs_ms"] = std::move(hc);
		models[key] = std::move(mj);
	}
	root["models"] = std::move(models);
	return root;
}

int calibration_profile_from_json(const JsonValue &root, CalibrationProfile &out, std::string *err)
{
	if (!root.is_object()) {
		set_err(err, "calibration root must be a JSON object");
		return -EINVAL;
	}
	const JsonValue *sv = root.find("schema_version");
	if (!sv || !sv->is_number()) {
		set_err(err, "missing calibration schema_version");
		return -EINVAL;
	}
	const int64_t ver = sv->as_int(0);
	if (ver != static_cast<int64_t>(kCalibrationSchemaVersion)) {
		set_err(err, "unsupported calibration schema_version " + std::to_string(ver));
		return -ENOTSUP;
	}

	CalibrationProfile p;
	p.schema_version = kCalibrationSchemaVersion;
	p.calibrated_at = json_str(root, "calibrated_at");
	p.cinder_version = json_str(root, "cinder_version");

	const JsonValue *jhost = root.find("host");
	if (!jhost || !jhost->is_object()) {
		set_err(err, "missing calibration host object");
		return -EINVAL;
	}
	p.host.apple_chip = json_str(*jhost, "apple_chip");
	p.host.metal_device = json_str(*jhost, "metal_device");
	p.host.host_ram_bytes = json_u64(*jhost, "host_ram_bytes");
	p.host.metal_ws_bytes = json_u64(*jhost, "metal_ws_bytes");
	p.host.supports_metal4 = json_bool(*jhost, "supports_metal4", false);
	p.host.metal_probed = !p.host.metal_device.empty();
	p.host.macos_version = json_str(*jhost, "macos_version");
	if (const JsonValue *jhip = jhost->find("hip"); jhip && jhip->is_object()) {
		p.host.hip_present = json_bool(*jhip, "present", false);
		p.host.hip_device_name = json_str(*jhip, "device_name");
		p.host.hip_vram_total_bytes = json_u64(*jhip, "vram_total_bytes");
		p.host.hip_dart_pool_bytes = json_u64(*jhip, "dart_pool_bytes");
		p.host.macrdna_version = json_str(*jhip, "macrdna_version");
	}

	if (const JsonValue *jmeas = root.find("measurements"); jmeas && jmeas->is_object()) {
		if (const JsonValue *jm = jmeas->find("metal"); jm && jm->is_object()) {
			p.measurements.metal.mem_bw_gbps = json_pos_double(*jm, "mem_bw_gbps");
			parse_gemm_points(jm->find("wmma_gflops"),
			                  p.measurements.metal.wmma_gflops);
			parse_gemm_points(jm->find("mpp_gflops"), p.measurements.metal.mpp_gflops);
		}
		if (const JsonValue *jh = jmeas->find("hip"); jh && jh->is_object()) {
			p.measurements.has_hip = true;
			p.measurements.hip.vram_bw_gbps = json_pos_double(*jh, "vram_bw_gbps");
			parse_gemm_points(jh->find("gemm_gflops"), p.measurements.hip.gemm_gflops);
		}
		if (const JsonValue *jt = jmeas->find("tb5"); jt && jt->is_object()) {
			p.measurements.tb5.measured = true;
			p.measurements.tb5.zero_copy_supported =
				json_bool(*jt, "zero_copy_supported", false);
			p.measurements.tb5.zero_copy_h2d_gbps =
				json_pos_double(*jt, "zero_copy_h2d_gbps");
			p.measurements.tb5.zero_copy_d2h_gbps =
				json_pos_double(*jt, "zero_copy_d2h_gbps");
			p.measurements.tb5.zero_copy_rtt_us =
				json_pos_double(*jt, "zero_copy_rtt_us");
			p.measurements.tb5.staged_h2d_gbps =
				json_pos_double(*jt, "staged_h2d_gbps");
			p.measurements.tb5.staged_d2h_gbps =
				json_pos_double(*jt, "staged_d2h_gbps");
			p.measurements.tb5.staged_rtt_us = json_pos_double(*jt, "staged_rtt_us");
		}
	}

	if (const JsonValue *jdefs = root.find("defaults"); jdefs && jdefs->is_object()) {
		p.defaults.metal_prefill_chunk_dense =
			clamp_pow2(json_u32(*jdefs, "metal_prefill_chunk_dense"),
		                   kCalMinPrefillChunk, kCalMaxMetalDenseChunk);
		p.defaults.metal_prefill_chunk_moe =
			clamp_pow2(json_u32(*jdefs, "metal_prefill_chunk_moe"), kCalMinPrefillChunk,
		                   kCalMaxMetalMoeChunk);
		p.defaults.hip_prefill_chunk_dense =
			clamp_pow2(json_u32(*jdefs, "hip_prefill_chunk_dense"), kCalMinPrefillChunk,
		                   kCalMaxHipDenseChunk);
		p.defaults.hip_prefill_chunk_moe =
			clamp_pow2(json_u32(*jdefs, "hip_prefill_chunk_moe"), kCalMinPrefillChunk,
		                   kCalMaxHipMoeChunk);
		const std::string mp = json_str(*jdefs, "metal_matmul_path");
		if (is_valid_matmul_path_str(mp))
			p.defaults.metal_matmul_path = mp;
		p.defaults.hip_split_ratio =
			clamp_split_ratio_double(json_pos_double(*jdefs, "hip_split_ratio"));
		p.defaults.pd_min_prompt_tokens =
			clamp_u32_nonzero(json_u32(*jdefs, "pd_min_prompt_tokens"),
		                          kCalMinPdPromptTokens, kCalMaxPdPromptTokens);
		p.defaults.prefer_staged_tb5 = json_bool(*jdefs, "prefer_staged_tb5", false);
	}

	if (const JsonValue *jmodels = root.find("models"); jmodels && jmodels->is_object()) {
		for (const auto &[key, mv] : jmodels->as_object()) {
			if (!mv.is_object() || key.empty())
				continue;
			CalibrationModelEntry me;
			me.calibrated_at = json_str(mv, "calibrated_at");
			me.display_name = json_str(mv, "display_name");
			me.device = json_str(mv, "device");
			me.prefill_chunk_metal =
				clamp_pow2(json_u32(mv, "prefill_chunk_metal"), kCalMinPrefillChunk,
			                   kCalMaxMetalMoeChunk);
			me.prefill_chunk_hip = clamp_pow2(json_u32(mv, "prefill_chunk_hip"),
			                                  kCalMinPrefillChunk, kCalMaxHipMoeChunk);
			const std::string mp = json_str(mv, "matmul_path");
			if (is_valid_matmul_path_str(mp))
				me.matmul_path = mp;
			me.pd_min_prompt_tokens =
				clamp_u32_nonzero(json_u32(mv, "pd_min_prompt_tokens"),
			                          kCalMinPdPromptTokens, kCalMaxPdPromptTokens);
			me.max_spec_concurrency =
				clamp_u32_nonzero(json_u32(mv, "max_spec_concurrency"),
			                          kCalMinSpecConcurrency, kCalMaxSpecConcurrency);
			if (const JsonValue *jhc = mv.find("hold_costs_ms");
			    jhc && jhc->is_array() && jhc->as_array().size() == kCalHoldCostsLen) {
				bool ok = true;
				std::array<float, kCalHoldCostsLen> hc{};
				for (uint32_t i = 0u; i < kCalHoldCostsLen; ++i) {
					const auto &elem = jhc->as_array()[i];
					if (!elem.is_number()) {
						ok = false;
						break;
					}
					const double d = elem.as_double(0.0);
					if (!std::isfinite(d) || d <= 0.0) {
						ok = false;
						break;
					}
					hc[i] = clamp_hold_cost_ms(d);
				}
				if (ok) {
					for (uint32_t i = 1u; i < kCalHoldCostsLen; ++i) {
						if (hc[i] < hc[i - 1u])
							hc[i] = hc[i - 1u];
					}
					me.hold_costs_ms = hc;
				}
			}
			p.models[key] = std::move(me);
		}
	}

	out = std::move(p);
	return 0;
}

int load_calibration_profile(const std::string &path, CalibrationProfile &out, std::string *err)
{
	constexpr size_t kMaxCalFileBytes = 4u * 1024u * 1024u;
	if (path.empty()) {
		set_err(err, "empty calibration path");
		return -EINVAL;
	}
	const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
	if (fd < 0) {
		const int e = errno ? errno : ENOENT;
		set_err(err, "failed to open calibration file '" + path + "': " + std::strerror(e));
		return -e;
	}
	struct stat st = {};
	if (::fstat(fd, &st) != 0) {
		const int e = errno ? errno : EIO;
		::close(fd);
		set_err(err, "failed to stat calibration file '" + path + "': " + std::strerror(e));
		return -e;
	}
	if (!S_ISREG(st.st_mode)) {
		::close(fd);
		set_err(err, "calibration path '" + path + "' is not a regular file");
		return -EINVAL;
	}
	if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) > kMaxCalFileBytes) {
		::close(fd);
		set_err(err, "calibration file '" + path + "' exceeds maximum allowed size");
		return -EFBIG;
	}
	std::string raw;
	raw.reserve(static_cast<size_t>(st.st_size));
	char buf[8192];
	for (;;) {
		const ssize_t n = ::read(fd, buf, sizeof(buf));
		if (n < 0) {
			if (errno == EINTR)
				continue;
			const int e = errno ? errno : EIO;
			::close(fd);
			set_err(err, "failed to read calibration file '" + path +
			                     "': " + std::strerror(e));
			return -e;
		}
		if (n == 0)
			break;
		if (raw.size() + static_cast<size_t>(n) > kMaxCalFileBytes) {
			::close(fd);
			set_err(err,
			        "calibration file '" + path + "' exceeds maximum allowed size");
			return -EFBIG;
		}
		raw.append(buf, static_cast<size_t>(n));
	}
	::close(fd);

	JsonValue root;
	std::string jerr;
	const int prc = json_parse(raw, root, &jerr);
	if (prc != 0) {
		set_err(err, "invalid JSON in calibration file '" + path + "': " + jerr);
		return -EINVAL;
	}
	return calibration_profile_from_json(root, out, err);
}

int save_calibration_profile(const std::string &path, const CalibrationProfile &profile,
                             std::string *err)
{
	if (path.empty()) {
		set_err(err, "empty calibration path");
		return -EINVAL;
	}
	struct stat dst_st = {};
	if (::lstat(path.c_str(), &dst_st) == 0) {
		if (S_ISLNK(dst_st.st_mode)) {
			set_err(err,
			        "refusing to overwrite symlink calibration path '" + path + "'");
			return -ELOOP;
		}
		if (!S_ISREG(dst_st.st_mode)) {
			set_err(err, "calibration path '" + path + "' is not a regular file");
			return -EISDIR;
		}
	}
	const std::string dir = parent_dir_of(path);
	const int drc = mkdir_p_mode(dir, 0700);
	if (drc != 0) {
		set_err(err, "failed to create directory '" + dir + "': " + std::strerror(-drc));
		return drc;
	}

	JsonDumpsOptions jopts;
	jopts.indent = 2;
	const std::string payload =
		json_dumps_python(calibration_profile_to_json(profile), jopts) + "\n";

	static std::atomic<uint64_t> s_tmp_seq{0u};
	const uint64_t seq = s_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
	const std::string tmp =
		path + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(seq);

	const int fd =
		::open(tmp.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC, 0600);
	if (fd < 0) {
		const int e = errno;
		set_err(err, "failed to create temp file '" + tmp + "': " + std::strerror(e));
		return -e;
	}
	(void)::fchmod(fd, 0600);

	size_t off = 0u;
	while (off < payload.size()) {
		const ssize_t n = ::write(fd, payload.data() + off, payload.size() - off);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			const int e = errno;
			::close(fd);
			::unlink(tmp.c_str());
			set_err(err, "failed to write '" + tmp + "': " + std::strerror(e));
			return -e;
		}
		off += static_cast<size_t>(n);
	}
	if (::fsync(fd) != 0) {
		const int e = errno;
		::close(fd);
		::unlink(tmp.c_str());
		set_err(err, "failed to fsync '" + tmp + "': " + std::strerror(e));
		return -e;
	}
	if (::close(fd) != 0) {
		const int e = errno;
		::unlink(tmp.c_str());
		set_err(err, "failed to close '" + tmp + "': " + std::strerror(e));
		return -e;
	}
	if (::rename(tmp.c_str(), path.c_str()) != 0) {
		const int e = errno;
		::unlink(tmp.c_str());
		set_err(err,
		        "failed to rename '" + tmp + "' to '" + path + "': " + std::strerror(e));
		return -e;
	}
	return 0;
}

} /* namespace cinder */
