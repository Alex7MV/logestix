#pragma once

// ── Artifact size estimate: measured ratios, not a constant ────────────────
//
// The disk gate used to compare `fs::space` against a hard-coded 8 GiB, which
// cannot refuse any real artifact: measured 2026-12-03, the artifacts on this
// host are 4.7 GiB (qwen3.5-9b nvfp4) to 1.0× source (deepseek-v4-pro), so a
// constant is either far too small to block anything or wrong for the model in
// front of it.
//
// The estimate is `source_bytes × ratio(profile) × headroom`, where `ratio` is
// the WORST measured `artifact.tree_bytes / source bytes` for that profile. One
// row per profile, not per dense/MoE class: the measurements overlap (nvfp4
// dense 0.262..0.593, nvfp4 MoE 0.279..0.579), so a class key under-estimates
// part of its own class.
//
// The estimate is a guard rail, not an oracle: qwen3.5-9b's real artifact is
// 0.262× its source, so booking phi-4's 0.593× over-estimates it ~2.4×. That is
// why the space decision takes the row's own measured tree as a second number —
// a shortfall the model's own history explains is a warning, not a refusal.

#include <cstdint>
#include <string>

#include "codec_profiles.h"

namespace lsxforge {

// The estimate and the evidence for it. `basis` names the model whose measured
// ratio produced the number, because "needs 11.2 GiB" without "at phi-4's 0.593"
// is not auditable.
struct ArtifactEstimate {
    uint64_t bytes = 0;
    double ratio = 0;      // artifact_bytes / source_bytes, before headroom
    const char *basis = "";
};

// `keeps_fp8` is a PIPELINE property (PipelineKeepsFp8), not a profile: two
// pipelines can write the same profile and differ by more than 2x in size
// because one passes F8_E4M3 planes through verbatim (deepseek-v4-pro measures
// 1.007 of its source at nvfp4).
ArtifactEstimate EstimateArtifactBytes(uint64_t source_bytes,
                                       CodecProfile profile, bool keeps_fp8);

enum class SpaceVerdict {
    kOk,               // the conservative estimate fits
    kWarnConservative, // it does not, but this model's own tree does
    kRefuse,           // neither fits: the run cannot finish
};

// `measured_tree` is the row's own artifact.tree_bytes for this profile; 0 when
// the row has never been built. A row with no history has nothing to appeal to,
// so a shortfall against the estimate is a real refusal.
SpaceVerdict DecideSpace(uint64_t free_bytes, const ArtifactEstimate &estimated,
                         uint64_t measured_tree);

} // namespace lsxforge
