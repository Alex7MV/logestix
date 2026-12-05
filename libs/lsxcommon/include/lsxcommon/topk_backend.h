#pragma once

// ── CUDA 13.5 top-k backend gate ───────────────────────────────────────────
//
// One pure host function answers "may this target run `cub::DeviceBatchedTopK`
// with the semantics this tree requires?" The two layers of the design stay
// separate and neither is re-invented here:
//
//   * compilability  — `#if CUDART_VERSION >= 13050` at the call site, because
//                      the symbol is absent from 13.4 headers;
//   * dispatch       — this function, over data we already own.
//
// No CUDA headers are included: the whole matrix is a host-only unit test that
// runs on the authoring workstation and on the Orin, exactly like
// `tests/test_cuda_toolkit_rules.cpp` and `hardware_target.h`.
//
// ── The measured fact this table encodes (2026-12-05, CUDA 13.5.37) ────────
//
// `cub::DeviceBatchedTopK` first ships in CCCL 3.5.0 (CUDA 13.5), but that
// release implements ONLY the fully opted-out configuration:
//
//   require(determinism::not_guaranteed, tie_break::unspecified,
//           output_ordering::unsorted)
//
// The header `static_assert`s on every other environment — including the
// `(gpu_to_gpu, prefer_smaller_index, sorted)` triple this tree's frozen
// tie-break contract needs (`tests/test_topk_backend.cpp` records the probe).
// Worse for the bit-exact gate: the one implemented mode gives no tie-break, so
// on a 3-way tie at the K-th boundary it selected `{0, 2}` where the legacy
// kernel selects `{0, 1}` — a different SET, which canonicalization cannot fix.
//
// Constraint 3 of the design (bit-exact, FastMathMode::kOff) therefore forbids
// the CUB arm on CCCL 3.5.0 outright. The CCCL conjunct below is the first
// release that *could* implement the deterministic mode; as of the measurement
// no released CCCL does, and 3.6.0 is also outside the validated CCCL band
// `[2005000, 3006000)`, so adopting it needs a deliberate re-validation of both
// facts before this constant moves.
//
// `sm_86` / `sm_87` (CC < 9.0) take the legacy arm by contract, not by runtime
// fallback: the support matrix forbids the deterministic mode there, so a
// device the tree claims to support must never be handed a path that faults.

#include <cstdint>

#include "lsxcommon/hardware_target.h"

namespace lsxcommon {

enum class TopKBackend {
    kLegacyKernel, // the family's in-block scan; the oracle and the fallback
    kCubBatched    // cub::DeviceBatchedTopK + K-element canonicalization
};

// CCCL 3.5.0 introduces the symbol; it does not implement the deterministic
// configuration (see the header comment). This is the first release that could,
// and the single edit if such a release is measured: flip it *with* the
// corresponding table row in tests/test_topk_backend.cpp, never alone.
inline constexpr int kFirstCcclWithDeterministicBatchedTopK = 3006000;

// The conjuncts, each a documented and independently falsifiable fact:
//   1. `cudart_version >= 13050` — `cub/device/device_batched_topk.cuh` does
//      not exist in the 13.4 headers (measured by their absence).
//   2. `cccl_version >= kFirstCcclWithDeterministicBatchedTopK` — the
//      deterministic + tie-break + sorted mode must be implemented, not merely
//      specified.
//   3. the target is Hopper or newer — CC >= 9.0, asked of the hardware table
//      (`hw::IsHopperOrNewer`) so the threshold lives in exactly one place.
//
// Defined inline: it is pure, allocation-free, and depends on nothing but its
// arguments, so any TU (host or device-side host code) can ask without a link
// dependency on lsxcommon.
inline TopKBackend TopKBackendEligible(const hw::HardwareTarget &target,
                                       int cudart_version, int cccl_version)
{
    const bool symbol_and_mode =
        cudart_version >= 13050 &&
        cccl_version >= kFirstCcclWithDeterministicBatchedTopK;
    return (symbol_and_mode && hw::IsHopperOrNewer(target))
               ? TopKBackend::kCubBatched
               : TopKBackend::kLegacyKernel;
}

} // namespace lsxcommon
