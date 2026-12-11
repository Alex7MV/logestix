// TDD — host-side routed-expert pool sizing (no CUDA, no weights).
//
// The pool size must come from a measurement that represents the reads it will
// actually do. The old policy inferred a 64-thread ceiling from a SEQUENTIAL
// probe over one 708B expert directory, then applied it to GATHERED top-k reads
// on every hybrid model. The first model measured under that policy went
// backwards: GigaChat3.5-Omni host placement 5.69 -> 4.82 t/s at 2048 tokens
// when the 80-thread pool became 64 (open tasks G11/O5).
//
// Until there is a per-host, gathered-read probe, the honest policy is the one
// the tree shipped before that unvalidated constant: physical cores, bounded
// only by the pool's hard safety ceiling. `LSX_CPU_MOE_THREADS` remains the
// explicit operator/test cap.
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/cpu_thread_pool.h"
#include "lsxcommon/hybrid_policy.h"

using lsxcommon::cpu::HybridThreadTarget;
using lsxcommon::cpu::kHybridMaxThreads;

namespace {
using lsxcommon::hybrid::Mode;
using lsxcommon::hybrid::ParseMode;
using lsxcommon::hybrid::ShouldStartHybrid;
using lsxcommon::hybrid::ShouldUseHostExpertPath;
}  // namespace

TEST_CASE("hybrid policy separates auto veto from explicit placements",
          "[cpu][moe][threads][policy]")
{
    CHECK(ParseMode(nullptr) == Mode::kAuto);
    CHECK(ParseMode("") == Mode::kAuto);
    CHECK(ParseMode("off") == Mode::kOff);
    CHECK(ParseMode("all-gpu") == Mode::kAllGpu);
    CHECK(ParseMode("all-cpu") == Mode::kAllCpu);
    CHECK(ParseMode("garbage") == Mode::kAuto);

    CHECK(ShouldStartHybrid(Mode::kAuto, true, true));
    CHECK_FALSE(ShouldStartHybrid(Mode::kAuto, false, true));
    CHECK_FALSE(ShouldStartHybrid(Mode::kAuto, true, false));
    CHECK_FALSE(ShouldStartHybrid(Mode::kOff, true, true));
    CHECK(ShouldStartHybrid(Mode::kAllGpu, false, true));
    CHECK(ShouldStartHybrid(Mode::kAllCpu, false, true));

    CHECK(ShouldUseHostExpertPath(Mode::kAuto, true, true));
    CHECK_FALSE(ShouldUseHostExpertPath(Mode::kAuto, false, true));
    CHECK_FALSE(ShouldUseHostExpertPath(Mode::kAllGpu, true, true));
    CHECK(ShouldUseHostExpertPath(Mode::kAllCpu, false, true));
    CHECK_FALSE(ShouldUseHostExpertPath(Mode::kAllCpu, false, false));
}

TEST_CASE("hybrid pool uses every physical core up to the hard safety ceiling",
          "[cpu][moe][threads]")
{
    CHECK(kHybridMaxThreads >= 80);
    CHECK(kHybridMaxThreads <= 256);
    CHECK(HybridThreadTarget(80, 210.0) == 80);
    CHECK(HybridThreadTarget(64, 210.0) == 64);
    CHECK(HybridThreadTarget(160, 210.0) == 160);
    CHECK(HybridThreadTarget(kHybridMaxThreads + 1, 210.0) ==
          kHybridMaxThreads);
}

TEST_CASE("an uncalibrated bandwidth number does not set the pool size",
          "[cpu][moe][threads]")
{
    // A sequential-read constant is not evidence about gathered expert reads.
    // Zero/negative means "unknown" and keeps the physical-core answer; it must
    // not revive the old 64-thread cap through a division.
    CHECK(HybridThreadTarget(80, 210.0) == 80);
    CHECK(HybridThreadTarget(80, 0.0) == 80);
    CHECK(HybridThreadTarget(80, -1.0) == 80);
}

TEST_CASE("hybrid pool degrades safely when topology is unknown",
          "[cpu][moe][threads]")
{
    CHECK(HybridThreadTarget(0, 210.0) == 1);
    CHECK(HybridThreadTarget(1, 210.0) == 1);
    CHECK(HybridThreadTarget(-8, 0.0) == 1);
}
