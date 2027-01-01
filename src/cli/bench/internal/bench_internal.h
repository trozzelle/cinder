/*
 * Cinder CLI: src/cli/bench/internal/bench_internal.h
 *
 * Private shared helpers for src/cli/bench/. Never include outside src/cli/.
 */
#ifndef CINDER_CLI_BENCH_INTERNAL_H
#define CINDER_CLI_BENCH_INTERNAL_H

#include "cli/cinder_bench.h"

#include <cstddef>
#include <iomanip>
#include <sstream>
#include <string>
#include <string_view>

namespace cinder::cli::bench_detail
{

inline void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

inline std::string trim_ws(std::string_view s)
{
	size_t lo = 0u;
	while (lo < s.size() && (s[lo] == ' ' || s[lo] == '\t' || s[lo] == '\r' || s[lo] == '\n'))
		++lo;
	size_t hi = s.size();
	while (hi > lo && (s[hi - 1u] == ' ' || s[hi - 1u] == '\t' || s[hi - 1u] == '\r' ||
	                   s[hi - 1u] == '\n'))
		--hi;
	return std::string(s.substr(lo, hi - lo));
}

inline std::string fmt_fixed(double v, int prec)
{
	std::ostringstream oss;
	oss << std::fixed << std::setprecision(prec) << v;
	return oss.str();
}

inline const char *driver_kind_name(BenchDriverKind k)
{
	return (k == BenchDriverKind::Infer) ? "infer" : "serve";
}

/* True for AF_UNIX endpoints and TCP endpoints bound to a loopback host. */
bool is_local_http_url(const std::string &url);

} /* namespace cinder::cli::bench_detail */

#endif /* CINDER_CLI_BENCH_INTERNAL_H */
