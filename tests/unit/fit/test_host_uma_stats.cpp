/*
 * Cinder: tests/unit/fit/test_host_uma_stats.cpp
 *
 * Zero-GPU unit tests for macOS host UMA memory telemetry probing
 * (`probe_host_uma_stats`) and Web UI server/router option schema arities.
 */

#include "core/engine_options.h"
#include "fit/model_fit.h"

#include <cassert>
#include <cstdio>

namespace
{

void test_host_uma_stats_probe()
{
#if defined(__APPLE__)
	cinder::HostUmaStats uma;
	assert(cinder::probe_host_uma_stats(uma));
	assert(uma.total_bytes > 0u);
	assert(uma.used_bytes > 0u && uma.used_bytes <= uma.total_bytes);
	assert(uma.metal_wired_limit_bytes > 0u && uma.metal_wired_limit_bytes <= uma.total_bytes);

	/* Tight loop exercises mach_host_self() / mach_port_deallocate() discipline. */
	for (int i = 0; i < 200; ++i) {
		cinder::HostUmaStats iter;
		assert(cinder::probe_host_uma_stats(iter));
		assert(iter.total_bytes == uma.total_bytes);
	}
	std::printf("  [PASS] host UMA memory telemetry probe (200 iterations clean)\n");
#endif
}

void test_webui_option_schema_arity()
{
	assert(cinder::engine_serve_flag_value_arity("--ui-dir") == 1u);
	assert(cinder::engine_serve_flag_value_arity("--no-ui") == 0u);
	std::printf("  [PASS] Web UI option schema arities (--ui-dir=1, --no-ui=0)\n");
}

} /* namespace */

int main()
{
	test_host_uma_stats_probe();
	test_webui_option_schema_arity();
	std::printf("[PASS] test_host_uma_stats: all checks passed\n");
	return 0;
}
