// TDD — host-side routed-expert pool sizing (no CUDA, no weights).
//
// WHY THIS EXISTS. The hybrid backend sizes its thread pool from the PHYSICAL
// core count, and on the box this tree is developed on that is 80. The pool is
// bandwidth-bound, not core-bound: every participant streams NVFP4 expert planes
// from host RAM, so past the point where the memory subsystem saturates the extra
// threads only add contention. Measured on this machine over a real `layer_10`
// expert directory: 210 GB/s at 64 threads
// (docs/open-tasks/live/models/gigachat4-708b-a41b.md §G6), and the shipped 708B
// host-FFN layer ran at 108 GB/s effective — 51% of that ceiling, with nothing
// gained from the threads above the knee.
//
// So the target is the SMALLER of "one per physical core" and "enough threads to
// reach the measured bandwidth ceiling". The second term is what this file pins:
// a thread needs `kPerThreadGbs` of stream bandwidth to keep its AVX-512 pipeline
// fed, so N* = host_gbs / kPerThreadGbs, clamped.
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/cpu_thread_pool.h"

using lsxcommon::cpu::HybridThreadTarget;
using lsxcommon::cpu::kHybridMaxThreads;

TEST_CASE("hybrid pool never exceeds the 64-thread memory ceiling",
          "[cpu][moe][threads]")
{
    // The directive, as a number: 80 physical cores must NOT produce an
    // 80-thread pool. The cap is the measured saturation point, not a guess.
    CHECK(kHybridMaxThreads == 64);
    CHECK(HybridThreadTarget(80, 210.0) == 64);
    CHECK(HybridThreadTarget(160, 210.0) == 64);
    CHECK(HybridThreadTarget(64, 210.0) == 64);
}

TEST_CASE("hybrid pool is still one thread per core below the ceiling",
          "[cpu][moe][threads]")
{
    // A small box keeps every core: at 8 cores and 210 GB/s the bandwidth term
    // (210 / 3.3 = 63) is not the binding one.
    CHECK(HybridThreadTarget(4, 210.0) == 4);
    CHECK(HybridThreadTarget(8, 210.0) == 8);
    // ... and so does a 32-core box.
    CHECK(HybridThreadTarget(32, 210.0) == 32);
}

TEST_CASE("hybrid pool is bounded by memory bandwidth, not by cores",
          "[cpu][moe][threads]")
{
    // A slow memory subsystem with many cores: the bandwidth term wins. This is
    // the case the directive is about — extra threads cannot read faster than
    // the bus.
    const int n = HybridThreadTarget(80, 105.0);   // half the ceiling
    CHECK(n == 32);
    CHECK(n < 80);
    // Monotone in bandwidth, never above the cap, never below one.
    int prev = 0;
    for (double gbs = 10.0; gbs <= 400.0; gbs += 10.0) {
        const int got = HybridThreadTarget(80, gbs);
        CHECK(got >= 1);
        CHECK(got <= kHybridMaxThreads);
        CHECK(got >= prev);
        prev = got;
    }
}

TEST_CASE("hybrid pool degrades safely when bandwidth is unknown",
          "[cpu][moe][threads]")
{
    // A probe that failed (0) or a nonsense negative must not produce a pool
    // that cannot run: fall back to the cap, which is still a legal pool.
    CHECK(HybridThreadTarget(80, 0.0) == kHybridMaxThreads);
    CHECK(HybridThreadTarget(80, -1.0) == kHybridMaxThreads);
    // An absent machine (0 cores) still yields a runnable pool of one.
    CHECK(HybridThreadTarget(0, 210.0) == 1);
    CHECK(HybridThreadTarget(1, 210.0) == 1);
}
