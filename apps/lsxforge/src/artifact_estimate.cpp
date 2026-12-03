#include "artifact_estimate.h"

#include <limits>

namespace lsxforge {

namespace {

struct RatioRow {
    CodecProfile profile;
    bool keeps_fp8;    // PipelineKeepsFp8(); deepseek-pro/41 only
    double ratio;      // artifact_bytes / source_bytes, measured
    const char *basis; // the model that produced the measurement
};

// Measured 2026-12-03 from manifests' artifact.tree_bytes over each source
// tree's *.safetensors bytes; every row that has both on this host (12 rows).
// One row per profile holding the WORST ratio observed, because the space gate
// must not under-book.
//
// A dense/MoE key was the first draft and the measurements refuted it: dense
// nvfp4 is 0.262..0.593, MoE nvfp4 is 0.279..0.579 — overlapping, so either
// class number under-estimates part of its own class by up to 2.3x.
constexpr RatioRow kRatios[] = {
    {CodecProfile::kNvFp4, false, 0.593, "phi-4"},
    {CodecProfile::kNvFp4, true, 1.007, "deepseek-v4-pro-0813"},
    {CodecProfile::kBf16, false, 1.001, "dory-1.0-4b"},
    {CodecProfile::kInt8W8A16, false, 0.570, "qwen3.5-9b"},
};

// No measurement for a profile is a real state (a new profile, a new host), and
// returning 0 would silently disable the gate. Fall back to the largest ratio
// any profile has produced, and name the fallback so the plan can print it.
constexpr double kUnmeasuredRatio = 1.007;
constexpr const char *kUnmeasuredBasis =
    "unmeasured profile: worst observed (deepseek-v4-pro-0813)";

// 5% on top of the worst measurement: these ratios come from a dozen rows, and
// the next model may sit slightly above the current maximum.
constexpr double kHeadroom = 1.05;

} // namespace

ArtifactEstimate EstimateArtifactBytes(uint64_t source_bytes,
                                       CodecProfile profile, bool keeps_fp8)
{
    // kDefault means "the flag was absent", and every consumer resolves it to
    // nvfp4 first (ResolveCodecProfile), so it must not read as "unmeasured".
    const CodecProfile resolved = ResolveCodecProfile(profile);

    const RatioRow *row = nullptr;
    for (const auto &candidate : kRatios) {
        if (candidate.profile == resolved &&
            candidate.keeps_fp8 == keeps_fp8) {
            row = &candidate;
            break;
        }
    }

    ArtifactEstimate estimate;
    estimate.ratio = row != nullptr ? row->ratio : kUnmeasuredRatio;
    estimate.basis = row != nullptr ? row->basis : kUnmeasuredBasis;

    const double bytes = static_cast<double>(source_bytes) * estimate.ratio *
                         kHeadroom;
    estimate.bytes = bytes >=
                             static_cast<double>(
                                 std::numeric_limits<uint64_t>::max())
                         ? std::numeric_limits<uint64_t>::max()
                         : static_cast<uint64_t>(bytes);
    return estimate;
}

SpaceVerdict DecideSpace(uint64_t free_bytes, const ArtifactEstimate &estimated,
                         uint64_t measured_tree)
{
    if (free_bytes >= estimated.bytes) return SpaceVerdict::kOk;
    // The worst-case number does not fit, but this model's own history does. The
    // estimate deliberately over-books a sparse quantizer (qwen3.5-9b: 0.262
    // measured against phi-4's 0.593), so a bare refusal here would refuse a
    // conversion that has already succeeded in less space.
    if (measured_tree > 0 && free_bytes >= measured_tree)
        return SpaceVerdict::kWarnConservative;
    return SpaceVerdict::kRefuse;
}

} // namespace lsxforge
