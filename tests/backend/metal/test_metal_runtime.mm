/*
 * Cinder: tests/test_metal_runtime.mm
 *
 * Live Metal 4 unit test for MetalRuntime, MetalResidencyTracker buffer tracking,
 * MetalCmdBatch execution, and create_or_borrow_metal_ctx().
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "shared/metal_params.h"
#include "backend/metal/metal_runtime.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace cinder;

namespace
{

int g_failures = 0;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			g_failures++;                                                              \
			return;                                                                    \
		}                                                                                  \
	} while (0)

#define CHECK_EQ(actual, expected)                                                                 \
	do {                                                                                       \
		const long long a_ = static_cast<long long>(actual);                               \
		const long long e_ = static_cast<long long>(expected);                             \
		if (a_ != e_) {                                                                    \
			std::fprintf(stderr,                                                       \
			             "FAIL %s:%d: %s == %s (actual %lld, expected %lld)\n",        \
			             __FILE__, __LINE__, #actual, #expected, a_, e_);              \
			g_failures++;                                                              \
			return;                                                                    \
		}                                                                                  \
	} while (0)

void test_metal_runtime_owned_and_borrowed_ctx()
{
	MetalRuntime primary;
	std::string err;
	CHECK_EQ(primary.init({}, &err), 0);
	CHECK(primary.ready());
	CHECK(primary.mctx() != nullptr);
	CHECK(primary.recommended_max_working_set_bytes() > 0u);
	CHECK(primary.device() != nil);
	CHECK(primary.queue() != nil);
	CHECK(primary.library() != nil);

	{
		MetalRuntime borrowed;
		MetalRuntimeConfig bcfg{};
		bcfg.borrowed_mctx = primary.mctx();
		bcfg.residency_label = "cinder-test-borrowed";
		CHECK_EQ(borrowed.init(bcfg, &err), 0);
		CHECK(borrowed.ready());
		CHECK(borrowed.mctx() == primary.mctx());
		CHECK(borrowed.device() == primary.device());
		CHECK(borrowed.library() == primary.library());

		const std::vector<float> init_vals(16u, 3.25f);
		id<MTLBuffer> buf = borrowed.alloc_shared_buffer(init_vals.size() * sizeof(float),
		                                                 init_vals.data(), &err);
		CHECK(buf != nil);
		if (borrowed.residency().enabled())
			CHECK_EQ(borrowed.residency().tracked_count(), 1u);

		id<MTLComputePipelineState> pso = borrowed.new_pso("zero_f32", &err);
		CHECK(pso != nil);

		{
			MetalCmdBatch batch(borrowed);
			id<MTLComputeCommandEncoder> enc = batch.encoder();
			CHECK(enc != nil);
			ElemParams ep{16u};
			[enc setComputePipelineState:pso];
			[enc setBuffer:buf offset:0 atIndex:0];
			[enc setBytes:&ep length:sizeof(ep) atIndex:1];
			[enc dispatchThreads:MTLSizeMake(16u, 1u, 1u)
				threadsPerThreadgroup:MTLSizeMake(16u, 1u, 1u)];
			CHECK_EQ(batch.flush(&err), 0);
		}

		const auto *got = static_cast<const float *>([buf contents]);
		for (size_t i = 0u; i < 16u; ++i)
			CHECK(got[i] == 0.0f);

		[pso release];
		borrowed.release_buffer(buf);
		CHECK(buf == nil);
		if (borrowed.residency().enabled()) {
			CHECK_EQ(borrowed.residency().tracked_count(), 0u);
			const uint64_t commits_before = borrowed.residency().commit_count();
			borrowed.flush_residency();
			CHECK_EQ(borrowed.residency().commit_count(), commits_before + 1u);
			/* Second flush when clean is a no-op. */
			borrowed.flush_residency();
			CHECK_EQ(borrowed.residency().commit_count(), commits_before + 1u);
		} else {
			borrowed.flush_residency();
		}
	}

	/* Destroying the borrowing MetalRuntime leaves the owning MetalRuntime valid */
	CHECK(primary.ready());
	CHECK(primary.mctx() != nullptr);
	{
		id<MTLBuffer> buf = primary.alloc_shared_buffer(4u * sizeof(float), nullptr, &err);
		CHECK(buf != nil);
		id<MTLComputePipelineState> pso = primary.new_pso("zero_f32", &err);
		CHECK(pso != nil);
		MetalCmdBatch batch(primary);
		id<MTLComputeCommandEncoder> enc = batch.encoder();
		CHECK(enc != nil);
		ElemParams ep{4u};
		[enc setComputePipelineState:pso];
		[enc setBuffer:buf offset:0 atIndex:0];
		[enc setBytes:&ep length:sizeof(ep) atIndex:1];
		[enc dispatchThreads:MTLSizeMake(4u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(4u, 1u, 1u)];
		CHECK_EQ(batch.flush(&err), 0);
		[pso release];
		primary.release_buffer(buf);
	}
}

void test_create_or_borrow_metal_ctx_helper()
{
	macrdna_metal_ctx_t *mctx = nullptr;
	bool owned = false;
	std::string err;
	CHECK_EQ(create_or_borrow_metal_ctx(nullptr, &mctx, &owned, &err), 0);
	CHECK(mctx != nullptr);
	CHECK(owned);

	macrdna_metal_ctx_t *borrowed = nullptr;
	bool owned2 = true;
	CHECK_EQ(create_or_borrow_metal_ctx(mctx, &borrowed, &owned2, &err), 0);
	CHECK(borrowed == mctx);
	CHECK(!owned2);

	macrdna_metal_ctx_destroy(mctx);

	/* flush_residency() on an uninitialized/shut-down MetalRuntime is a safe no-op. */
	MetalRuntime uninit_rt;
	uninit_rt.flush_residency();
	CHECK(!uninit_rt.ready());
}

} /* namespace */

int main()
{
	@autoreleasepool {
		test_metal_runtime_owned_and_borrowed_ctx();
		test_create_or_borrow_metal_ctx_helper();
	}
	if (g_failures > 0) {
		std::fprintf(stderr, "test_metal_runtime: %d FAILED\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_metal_runtime: MetalRuntime, residency, MetalCmdBatch, "
	            "and create_or_borrow_metal_ctx verified\n");
	return 0;
}
