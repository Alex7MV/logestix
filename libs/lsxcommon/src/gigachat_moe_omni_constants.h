#pragma once
#include "lsxcommon/verification_kind.h"

// Frozen GigaChat3.5-Omni-432B-A28B (text tower) geometry — compile-time
// passport.
//
// Source of truth (read-only references, not vendored):
//   /mnt/fast_storage/lsx_model/ai-sage/GigaChat3.5-Omni-432B-A28B/config.json
//     (`text_config`, plus the root `architectures`)
//   .../model.safetensors.index.json (59 387 tensors: 58 218 under
//     `language_model.`, the rest the vision/audio towers and their projectors)
//
// The Omni checkpoint's text tower IS the GigaChat3.5-432B-A28B-Reasoning tower:
// 40 decoder layers (3 dense FFN + 37 MoE) of which 10 are gated MLA
// full-attention (3, 7, …, 39) and 30 are GatedDeltaNet, ZeroCenteredGatedNorm
// everywhere (gate rank 16, offset 1+w), 256 routed experts top-8 plus one shared
// expert, three MTP layers (40-42) that are stored and never applied.
//
// Three values are NOT the sibling's and are pinned here:
//   * `rope_scaling.factor` 4.0 (the Reasoning checkpoint trained at 8.0). A
//     wrong YaRN factor does not error; it degrades every long-range answer.
//   * `max_position_embeddings` 131072 (the Reasoning checkpoint's 262144).
//   * `<think>` / `</think>` are `special: true` in this checkpoint's tokenizer,
//     while the sibling leaves them non-special — the tool/reasoning bridge must
//     scan ids for them, not decoded text.
//
// This header is a leaf: it must never include another model's passport.

#include <cstdint>

namespace lsxcommon::gigachat_omni {
namespace frozen {

inline constexpr const char *kType = "gigachat3.5-432b-a28b-omni";
inline constexpr const char *kModelName = "GigaChat3.5-Omni-432B-A28B";

inline constexpr int kHidden = 7168;
inline constexpr int kLayers = 40;
inline constexpr int kVocab = 128256;
inline constexpr int kFirstKDense = 3;
inline constexpr float kRmsEps = 1e-6f;
inline constexpr float kNormGatingWeight = 2.0f;
inline constexpr int kGateRank = 16;

inline constexpr int kFullAttnLayers[10] = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39};
inline constexpr int kNumFullAttn = 10;
inline constexpr int kMtpLayers[3] = {40, 41, 42};

// MLA.
inline constexpr int kHeads = 64;
inline constexpr int kKVHeads = 64;
inline constexpr int kQkNopeHeadDim = 128;
inline constexpr int kQkRopeHeadDim = 64;
inline constexpr int kQkHeadDim = kQkNopeHeadDim + kQkRopeHeadDim;  // 192
inline constexpr int kVHeadDim = 128;
inline constexpr int kQLoraRank = 1536;
inline constexpr int kKvLoraRank = 512;
inline constexpr float kRopeTheta = 100000.0f;

// YaRN — the Omni value, NOT the sibling's 8.0.
inline constexpr double kYarnFactor = 4.0;
inline constexpr double kYarnOrig = 32768.0;
inline constexpr double kYarnBetaFast = 32.0;
inline constexpr double kYarnBetaSlow = 1.0;
inline constexpr double kYarnMscale = 1.0;
inline constexpr double kYarnMscaleAllDim = 1.0;
inline constexpr int kMaxPosition = 131072;

// GatedDeltaNet.
inline constexpr int kLinearNumKeyHeads = 32;
inline constexpr int kLinearNumValueHeads = 64;
inline constexpr int kLinearKvRepeat = kLinearNumValueHeads / kLinearNumKeyHeads;
inline constexpr int kLinearKeyHeadDim = 128;
inline constexpr int kLinearValueHeadDim = 128;
inline constexpr int kLinearConvKernel = 4;
inline constexpr int kLinearKeyDim = kLinearNumKeyHeads * kLinearKeyHeadDim;       // 4096
inline constexpr int kLinearValueDim = kLinearNumValueHeads * kLinearValueHeadDim; // 8192
inline constexpr int kLinearConvDim = 2 * kLinearKeyDim + kLinearValueDim;         // 16384
inline constexpr int kLinearQkvzDim = 2 * kLinearKeyDim + 2 * kLinearValueDim;     // 24576
inline constexpr int kLinearBaDim = 2 * kLinearNumValueHeads;                      // 128
inline constexpr float kLinearSigmoidGateScale = 2.0f;
inline constexpr float kLinearONormEps = 1e-6f;

// MoE / MLP.
inline constexpr int kNumRouted = 256;
inline constexpr int kTopK = 8;
inline constexpr int kMoeIntermediate = 2048;
inline constexpr int kSharedExperts = 1;
inline constexpr int kSharedIntermediate = kMoeIntermediate * kSharedExperts;
inline constexpr int kDenseIntermediate = 18432;
inline constexpr float kRoutedScale = 2.5f;
inline constexpr float kSwigluLimit = 10.0f;

// Tokens.
inline constexpr int kBosId = 1;
inline constexpr int kEosId = 2;
inline constexpr int kPadId = 2;
inline constexpr int kRoleSepId = 128000;
inline constexpr int kMessageSepId = 128001;
// `special: true` in THIS checkpoint (the sibling leaves them non-special).
inline constexpr int kThinkId = 128014;
inline constexpr int kThinkEndId = 128015;

// Frozen-geometry invariants (compile-time).
static_assert(kQkHeadDim == 192, "MLA qk head dim");
static_assert(kLinearKvRepeat * kLinearNumKeyHeads == kLinearNumValueHeads,
              "GDN head repeat");
static_assert(kLinearQkvzDim == 2 * kLinearKeyDim + 2 * kLinearValueDim,
              "fused qkvz width");
static_assert(kSharedIntermediate == 2048, "shared expert width");
static_assert(kNumFullAttn == 10, "full-attention layer count");
static_assert(kTopK <= kNumRouted, "top-k exceeds expert count");
static_assert(kHidden % 128 == 0, "hidden must tile by 128");
static_assert(kYarnFactor == 4.0, "the omni tower trained at 4x yarn");

} // namespace frozen
} // namespace lsxcommon::gigachat_omni

// Verification class (Model Ingestion Protocol): mirrors the manifest
// `verification_class`; the unified SelfCheck driver dispatches on it.
namespace lsxcommon::gigachat_omni::frozen {
inline constexpr VerificationKind kVerificationKind =
    VerificationKind::kGenerativeLlm;
} // namespace lsxcommon::gigachat_omni::frozen
