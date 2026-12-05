#pragma once

// Rules shared between tests/test_cuda_toolkit_guard.cu (which needs a real
// toolkit) and tests/test_cuda_toolkit_rules.cpp (which can run anywhere).
//
// WHY THIS SPLIT EXISTS
//
// The guard could not be verified where it was written. Its four toolchain
// assumptions live in a `.cu` file, so proving "it now accepts CUDA 12.6" needs a
// 12.6 toolkit and a JetPack machine — neither of which a change to the guard can
// assume. What CAN be proven on any host is the arithmetic: given a CUDART number,
// is it above the floor and inside the supported band? That is the whole content
// of the threshold, so it is a pure function here, tested on the build host, and
// called by the `.cu` case.
//
// Deliberately no CUDA includes: this header is usable from the host test, from a
// .cu TU and from a future CMake probe without dragging a runtime in.

#include <string>

namespace cuda_toolkit {

// The library floor: CUDA 12.6, which is JetPack 6.2.1 on Orin (CUDA 12.6) — the
// oldest toolkit this tree builds for. Below it the tree does not build at all
// (kind::mxf4nvf4 PTX needs 12.8 for the Blackwell path, but that object is only
// built for 12x archs, so the LIBRARY floor stays at the JetPack release).
inline constexpr int kMinCudaRuntime = 12060;

// Where `cuda_fp4.h` first appears. The e2m1 cases are gated on
// `__has_include(<cuda_fp4.h>)` rather than on this number — the header's
// presence is the fact, and a version constant would have to be right about
// NVIDIA's packaging as well as its versioning. Kept for the message a SKIP
// prints, so an operator reading the log learns WHY the cases did not run.
inline constexpr int kFp4HeaderRuntime = 12080;

// "" when `cudartVersion` (CUDART_VERSION's shape, e.g. 13050) is at or above the
// floor; otherwise a message naming both numbers.
//
// No upper bound and no major equality: this tree builds under 12.6 (Orin) and
// 13.5 (x86), and the check exists to catch "the toolkit is older than the code
// requires", not to pin a vendor release. Pinning the major is what made the
// guard fail on JetPack; the version compatibility rules (minor-version
// compatibility, driver skew) are DriverCompatibility's job, not this one's.
inline std::string RuntimeFloorProblem(int cudartVersion)
{
    if (cudartVersion >= kMinCudaRuntime) return {};
    const int major = cudartVersion / 1000;
    const int minor = (cudartVersion % 1000) / 10;
    const int f_major = kMinCudaRuntime / 1000;
    const int f_minor = (kMinCudaRuntime % 1000) / 10;
    return "CUDA runtime " + std::to_string(major) + "." + std::to_string(minor) +
           " is older than the floor " + std::to_string(f_major) + "." +
           std::to_string(f_minor) +
           " (JetPack 6.2.1 / CUDA 12.6 is the oldest supported toolkit)";
}

// True when the e2m1/F2 cases can run in this translation unit. The .cu calls
// this through `__has_include`; a host test cannot answer it, so it is not a
// function there. See the note above for why the constant is not the gate.
inline constexpr bool kFp4HeaderExpectedAt(int cudartVersion)
{
    return cudartVersion >= kFp4HeaderRuntime;
}

// The CCCL band, mirrored from LSX_CCCL_BAND_MIN / LSX_CCCL_BAND_MAX in the root
// CMakeLists.txt (CMake cannot read a C++ header, so the guard has two halves;
// `toolkit rules: the CCCL band spans both supported toolkit families` compares
// them and fails the moment they diverge).
//
// The floor is CCCL 2.5.0 because that is what JetPack 6.2.1's CUDA 12.6 bundles
// — the same board that sets the CUDA-runtime floor above. The ceiling is the
// first unvalidated minor, so a toolkit that jumps past it needs a deliberate
// re-validation (fast suite + a device selfcheck) before the band widens.
inline constexpr int kCcclFloor = 2005000;
inline constexpr int kCcclCeiling = 3006000;

// "" when `ccclVersion` (CCCL_VERSION's shape, e.g. 3005000) is inside the band;
// otherwise a message naming the version and both bounds.
inline std::string CcclBandProblem(int ccclVersion)
{
    if (ccclVersion >= kCcclFloor && ccclVersion < kCcclCeiling) return {};
    return "CCCL " + std::to_string(ccclVersion) +
           " is outside the validated band [" + std::to_string(kCcclFloor) +
           ", " + std::to_string(kCcclCeiling) +
           ") — re-validate on this toolkit (fast suite + a device selfcheck) "
           "before widening it";
}

// ── CUDA 13.5 surfaces: availability, which is NOT eligibility ─────────────
//
// Two separate questions, deliberately kept in two places:
//
//   * "does this runtime ship the surface?"  — the functions below. A fact
//     about the toolkit, answerable without a device.
//   * "may this target run it with our semantics?" — TopKBackendEligible in
//     lsxcommon/topk_backend.h. A fact about the silicon AND the measured
//     implementation, and NOT implied by the answer here.
//
// Why this is a separate question from TopKBackendEligible at all: "the toolkit
// ships the symbol" and "this device may use it with our semantics" are facts about
// different things, and the second is the one that can fault.
//
// Neither rule has an upper bound: this answers "is the toolkit new enough", which
// is exactly what RuntimeFloorProblem does for the floor.
// MEASURED 2026-12-05 across every toolkit installed here (13.1, 13.2, 13.3,
// 13.5), and the two surfaces do NOT arrive together — a first draft of this rule
// asserted that they did and was wrong:
//
//   cudaMemcpyBatchAsync   present in 13.1, 13.2, 13.3 and 13.5, always EIGHT
//                          parameters. Below 13.1 there is no installed header to
//                          measure, so 13010 is the lowest MEASURED presence and
//                          anything older (the Orin's 12.6) takes the fallback.
//                          The driver-API typedef `PFN_cuMemcpyBatchAsync_v12080`
//                          says the family dates to 12.8, and `_v13000` shows the
//                          form that removed `failIdx` — i.e. the docs corpus's
//                          "13.5 inserts failIdx" is backwards.
//   device_batched_topk    ABSENT in 13.1, 13.2, 13.3 and PRESENT in 13.5, which
//                          matches its CCCL 3.5.0 introduction exactly.
inline constexpr int kFirstBatchedCopyRuntime = 13010;
inline constexpr int kFirstBatchedTopKSurfaceRuntime = 13050;

inline constexpr bool RuntimeSupportsBatchedCopies(int cudartVersion)
{
    return cudartVersion >= kFirstBatchedCopyRuntime;
}

inline constexpr bool RuntimeSupportsBatchedTopK(int cudartVersion)
{
    return cudartVersion >= kFirstBatchedTopKSurfaceRuntime;
}

} // namespace cuda_toolkit
