#pragma once

// ── Hybrid routed-expert placement policy ─────────────────────────────────
//
// One pure decision table for the two places that must agree: whether the
// hybrid context starts at all, and whether loading should treat the host
// expert store as the primary reader (which changes pinning). Keeping these
// decisions together prevents the failure mode where the pipeline starts a
// 64-thread host backend the loader did not warm/pin for, or where an explicit
// test-only `all-cpu` request is blocked by a model's automatic policy.
//
// `auto_host_experts` is a model-level measured policy, not an operator speed
// knob: a model that measured the host path slower can veto only the AUTOMATIC
// choice. `all-cpu` / `all-gpu` remain available to the parity gates. The host
// capability is an input so the table stays pure and testable without CPUID.

namespace lsxcommon::hybrid {

enum class Mode {
    kAuto,
    kOff,
    kAllGpu,
    kAllCpu,
};

// null / empty / unknown -> kAuto, matching the historical getenv semantics.
Mode ParseMode(const char *value) noexcept;

// Whether the family should build the hybrid context and its thread pool.
// Explicit all-gpu/all-cpu requests still need the context for their measured
// placement; off and an auto-veto do not.
bool ShouldStartHybrid(Mode mode, bool auto_host_experts,
                       bool host_avx512) noexcept;

// Whether the host is the primary routed-expert reader. This controls the
// loader's pinning/warming choice; all-gpu and auto-veto keep the device path
// primary, all-cpu keeps the host path primary.
bool ShouldUseHostExpertPath(Mode mode, bool auto_host_experts,
                            bool host_avx512) noexcept;

// Short stable spelling for logs ("auto"/"off"/"all-gpu"/"all-cpu").
const char *ModeName(Mode mode) noexcept;

}  // namespace lsxcommon::hybrid