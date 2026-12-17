#pragma once
#include "lsxcommon/verification_kind.h"

// Frozen Feynman-0-Flash geometry (compile-time passport).
//
// Source of truth: <source root>/benchflow/Feynman-0-Flash/config.json
// (text_config, model_type glm5_next, architectures Glm5NextForConditionalGeneration).
// Stage 0 triage (2026-12-14) compared the checkpoint field by field against
// zai-org/GLM-5.3-Flash: text_config and vision_config are identical (the only
// top-level delta is the absent quantization_config — Feynman ships BF16
// weights carrying the merged rank-32 LoRA adapter). So this is a SIBLING
// VARIANT of glm-5.3-flash: same geometry, same 45-layer KDA+DSA hybrid, same
// 288-expert top-8 MoE, same MTP layer 45 (stored-not-applied).
//
// The independence invariant requires one namespace per REGISTERED model, which
// is why these constants are re-declared here instead of shared with the
// parent's `lsxcommon::glm_moe_flash::frozen` (same reason the DeepSeek-V4.1-
// 1017 and MedGemma-2-26B siblings re-declare). The two passports are pinned
// against each other with static_asserts in `glm_moe_flash_model.h` and by
// `tests/test_glm_moe_feynman_convert.cpp`, so a source drift fails to compile
// rather than silently validating the sibling against foreign geometry.

#include <cstdint>
#include <string>
#include <vector>

namespace lsxcommon {
namespace glm_moe_feynman {

// Registry id (`detect_model_type` normalization of the card name below).
inline constexpr char kType[] = "feynman-0-flash";

// The CARD name, i.e. the vault directory name. The converter stamps it as the
// index `model` field, and `gpu::detect_model_type` normalizes it into exactly
// `kType`.
inline constexpr char kModelName[] = "Feynman-0-Flash";

namespace frozen {

inline constexpr int kHidden = 4096;
inline constexpr int kLayers = 45;      // main layers 0..44
inline constexpr int kMtpLayer = 45;    // nextn: stored, not applied
inline constexpr int kVocab = 154880;
inline constexpr int kHeads = 64;
inline constexpr int kHeadDim = 128;    // KDA head dim
inline constexpr int kQkHeadDim = 256;  // DSA MLA qk/v head dim
inline constexpr int kQLora = 1536;
inline constexpr int kKvLora = 512;
inline constexpr int kConvKernel = 4;
inline constexpr int kGateLowrank = 128;
inline constexpr int kFirstKDense = 3;  // dense MLP layers 0..2
inline constexpr int kNumExperts = 288;
inline constexpr int kTopK = 8;
inline constexpr int kMoeIntermediate = 2048;
inline constexpr int kDenseIntermediate = 12288;
inline constexpr int kHcCount = 4;
inline constexpr int kHcFnRows = 24;    // hc_attn_fn/ffn_fn rows [24, hc*H]
inline constexpr int kIndexerHeads = 32;
inline constexpr int kIndexerHeadDim = 128;
inline constexpr int kIndexerTopk = 2048;
inline constexpr int kIndexerKpool = 4;
inline constexpr int kMoeFirstLayer = 3;

// routed_scaling_factor 2.5 — exact rational to avoid fp parsing drift.
inline constexpr int kRoutedScalingNum = 25;
inline constexpr int kRoutedScalingDen = 10;

// Layer-type tables (config layer_types / linear_attn_config).
inline constexpr int kKdaLayerIds[34] = {
    0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24,
    25, 26, 28, 29, 30, 32, 33, 34, 36, 37, 38, 40, 41, 42, 44};
inline constexpr int kDsaLayerIds[11] = {
    3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43};

inline constexpr int kKdaLayerCount = 34;
inline constexpr int kDsaLayerCount = 11;

// Frozen-geometry passport invariants (MODEL INGEST INVARIANT step 3).
static_assert(kKdaLayerCount + kDsaLayerCount == kLayers,
              "KDA + DSA layer tables must cover all main layers");
static_assert(kKdaLayerCount == sizeof(kKdaLayerIds) / sizeof(kKdaLayerIds[0]),
              "KDA layer table length mismatch");
static_assert(kDsaLayerCount == sizeof(kDsaLayerIds) / sizeof(kDsaLayerIds[0]),
              "DSA layer table length mismatch");
static_assert(kMtpLayer == kLayers, "MTP layer follows the last main layer");
static_assert(kMoeFirstLayer == kFirstKDense,
              "MoE starts where the dense MLP prefix ends");
static_assert(kTopK <= kNumExperts, "top-k exceeds expert count");
static_assert(kMoeIntermediate > 0 && kDenseIntermediate > 0,
              "bad MoE/MLP geometry");
static_assert(kRoutedScalingDen != 0, "routed scaling denominator");
static_assert(kHidden % 128 == 0, "hidden must tile by 128");

inline constexpr bool IsKdaLayer(int l)
{
    for (int i = 0; i < kKdaLayerCount; ++i)
        if (kKdaLayerIds[i] == l) return true;
    return false;
}

inline constexpr bool IsDsaLayer(int l)
{
    for (int i = 0; i < kDsaLayerCount; ++i)
        if (kDsaLayerIds[i] == l) return true;
    return false;
}

inline constexpr bool IsMoeLayer(int l)
{
    return l >= kMoeFirstLayer && l <= kMtpLayer;
}

} // namespace frozen
} // namespace glm_moe_feynman
} // namespace lsxcommon

// Verification class (Model Ingestion Protocol): mirrors the manifest
// `verification_class`; the unified SelfCheck driver dispatches on it.
namespace lsxcommon::glm_moe_feynman::frozen {
inline constexpr VerificationKind kVerificationKind =
    VerificationKind::kGenerativeLlm;
} // namespace lsxcommon::glm_moe_feynman::frozen
