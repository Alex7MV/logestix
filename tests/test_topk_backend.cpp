// TopKBackendEligible — the pure-host gate over (target, cudart, cccl).
//
// Host-only, no GPU, no CUDA headers: that is what lets the whole matrix run on
// the authoring host and on the Orin. Mirrors tests/test_hardware_target.cpp.
//
// MEASURED FACT this table encodes (2026-12-05, CUDA 13.5.37 / CCCL 3.5.0):
// `cub::DeviceBatchedTopK` ships in CCCL 3.5.0 but implements ONLY
// `(determinism::not_guaranteed, tie_break::unspecified,
// output_ordering::unsorted)`. The deterministic, `prefer_smaller_index`,
// `sorted` configuration this tree requires is `static_assert`-rejected by the
// shipped header, and the supported mode selected {0,2} for a 3-way tie with
// k=2 instead of the frozen {0,1} — a different SET, which canonicalization
// cannot repair. So CCCL 3005000 must answer kLegacyKernel even on sm_120.
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/hardware_target.h"
#include "lsxcommon/topk_backend.h"

using namespace lsxcommon;
using namespace lsxcommon::hw;

namespace {

HardwareTarget Target(const char *id)
{
    bool ok = false;
    const auto t = TargetFromId(id, &ok);
    REQUIRE(ok);
    return t;
}

} // namespace

TEST_CASE("TargetFromComputeCapability(8,7) really yields nvidia:sm_87",
          "[topk_backend]") {
    // Anchors the gate to the hardware table: if the table drifts (say sm_87
    // becomes something else), this test fails before the gate can silently
    // start answering for the wrong device.
    const auto t = TargetFromComputeCapability(8, 7);
    INFO(t.Id());
    REQUIRE(t.Id() == "nvidia:sm_87");
    REQUIRE_FALSE(IsHopperOrNewer(t));
}

TEST_CASE("IsHopperOrNewer is the one place that knows CC >= 9.0",
          "[topk_backend]") {
    CHECK(IsHopperOrNewer(Target("nvidia:sm_120")));
    CHECK(IsHopperOrNewer(Target("nvidia:sm_121")));
    CHECK_FALSE(IsHopperOrNewer(Target("nvidia:sm_86")));
    CHECK_FALSE(IsHopperOrNewer(Target("nvidia:sm_87")));
    CHECK_FALSE(IsHopperOrNewer(Target("cpu:avx512+bf16+fp16+vnni")));
    CHECK_FALSE(IsHopperOrNewer(HardwareTarget{})); // unknown fails closed
}

TEST_CASE("the eligibility table",
          "[topk_backend]") {
    const auto sm120 = Target("nvidia:sm_120");
    const auto sm121 = Target("nvidia:sm_121");
    const auto sm87  = Target("nvidia:sm_87");
    const auto sm86  = Target("nvidia:sm_86");

    struct Row {
        HardwareTarget target;
        int cudart;
        int cccl;
        TopKBackend expected;
        const char *why;
    };
    const Row rows[] = {
        // CCCL 3.5.0 is the release that ships the symbol, but it does NOT
        // implement the deterministic configuration. Measured; see header.
        {sm120, 13050, 3005000, TopKBackend::kLegacyKernel,
         "3.5.0 implements only (not_guaranteed, unspecified, unsorted)"},
        // The first release that could carry the deterministic mode. The
        // constant is the single edit when such a release is measured.
        {sm120, 13050, 3006000, TopKBackend::kCubBatched,
         "documented future release with the deterministic mode"},
        {sm121, 13050, 3006000, TopKBackend::kCubBatched, "sm_121 is CC 12.1"},
        {sm87, 13050, 3006000, TopKBackend::kLegacyKernel,
         "CC 8.7 < 9.0: support matrix forbids the deterministic mode"},
        {sm86, 13050, 3006000, TopKBackend::kLegacyKernel, "CC 8.6 < 9.0"},
        {sm120, 13040, 3004003, TopKBackend::kLegacyKernel,
         "no DeviceBatchedTopK symbol in 13.4 headers"},
        {sm120, 12060, 2005000, TopKBackend::kLegacyKernel, "Jetson Orin"},
    };
    for (const auto &r : rows) {
        INFO(r.why);
        INFO(r.target.Id());
        INFO(r.cudart);
        INFO(r.cccl);
        CHECK(TopKBackendEligible(r.target, r.cudart, r.cccl) == r.expected);
    }
}

TEST_CASE("each conjunct is individually necessary",
          "[topk_backend]") {
    const auto sm120 = Target("nvidia:sm_120");

    // cudart boundary: the symbol is absent below 13050 (host-13.4 build).
    CHECK(TopKBackendEligible(sm120, 13049, 3006000) ==
          TopKBackend::kLegacyKernel);
    CHECK(TopKBackendEligible(sm120, 13050, 3006000) ==
          TopKBackend::kCubBatched);

    // cccl boundary: the deterministic mode is what the third conjunct asks
    // for, so below the constant the answer is legacy even on 13.5 + sm_120.
    CHECK(TopKBackendEligible(sm120, 13050,
                              kFirstCcclWithDeterministicBatchedTopK - 1) ==
          TopKBackend::kLegacyKernel);
    CHECK(TopKBackendEligible(sm120, 13050,
                              kFirstCcclWithDeterministicBatchedTopK) ==
          TopKBackend::kCubBatched);

    // architecture: the highest cudart/cccl cannot rescue an Ampere target.
    CHECK(TopKBackendEligible(Target("nvidia:sm_87"), 13050, 9999999) ==
          TopKBackend::kLegacyKernel);

    // non-NVIDIA and unknown targets fail closed.
    CHECK(TopKBackendEligible(Target("cpu:avx512"), 13050, 9999999) ==
          TopKBackend::kLegacyKernel);
    CHECK(TopKBackendEligible(HardwareTarget{}, 13050, 9999999) ==
          TopKBackend::kLegacyKernel);
}

TEST_CASE("the shipped CCCL cannot claim the CUB arm",
          "[topk_backend]") {
    // Regression guard for the measurement above: if someone lowers the
    // constant to 3005000 without re-measuring, the gate starts claiming a
    // capability the header does not have — the exact "gate that cannot fail"
    // the design warns about.
    CHECK(kFirstCcclWithDeterministicBatchedTopK > 3005000);
}
